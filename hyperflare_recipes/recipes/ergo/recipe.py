# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo checkpoint declarations and Pure-TP / EP4 / EP8 preparation entry points."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from types import MappingProxyType

from ignition.preparation import checkpoint as _ignition_checkpoint

_ignition_checkpoint._DTYPE_BYTES.setdefault("F16", 2)
_ignition_checkpoint._DTYPE_BYTES.setdefault("I16", 2)

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import PromptLogprobsParameters, RecipeParameters, SpeculationParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters, StreamOverlapParameters

DSPARK_WEIGHT_BYTES = 6_476_228_114

# Amazon-FMR/Ergo's Hugging Face model card and AWS Bedrock model card publish no
# sampling parameters or ranges. Defaults follow Amazon-FMR/Ergo
# generation_config.json (revision 5700ec7df58ec686f71aff5705e640c03aa530f9) and
# the SGLang Ergo cookbook (https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo);
# unspecified filters are disabled and penalties are neutral.
SAMPLING_DEFAULTS = SamplingDefaults(temperature=1.0, top_p=0.99, top_k=-1)


@dataclass(frozen=True)
class ErgoParameters(RecipeParameters):
    """Preparation parameters for Amazon-FMR/Ergo checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank
    from .dspark_config import DRAFT_DIRECTORY, DSPARK_REPOSITORY, DSPARK_REVISION

    draft_checkpoint = None
    if plan.speculation is not None:
        env_draft = os.environ.get("FLARE_ERGO_DRAFT_SNAPSHOT", "").strip()
        local_draft = Path(snapshot) / DRAFT_DIRECTORY
        sibling_draft = Path(snapshot).resolve().parent / "Ergo-dspark"
        if env_draft and Path(env_draft).is_dir():
            draft_checkpoint = str(Path(env_draft).resolve())
        elif local_draft.is_dir() and (
            (local_draft / "model.safetensors").is_file()
            or (local_draft / "model.safetensors.index.json").is_file()
        ):
            draft_checkpoint = str(local_draft)
        elif sibling_draft.is_dir() and (
            (sibling_draft / "model.safetensors").is_file()
            or (sibling_draft / "model.safetensors.index.json").is_file()
        ):
            draft_checkpoint = str(sibling_draft)
        else:
            from huggingface_hub import snapshot_download

            draft_checkpoint = snapshot_download(
                DSPARK_REPOSITORY,
                revision=DSPARK_REVISION,
                cache_dir=plan.hub_cache,
                allow_patterns=("config.json", "model.safetensors"),
            )

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        draft_checkpoint=draft_checkpoint,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


# FP8 E4M3 hybrid KV rank costs (1-plane kv_packed):
# - 48 sliding layers (512 tokens, local KV heads, head_dim=128, K+V FP8)
# - 16 global layers (128-token pages, local KV heads, head_dim=128, K+V FP8)
#   plus one partial page per slot, 16 KiB last_hidden, and 8 B consumed_tokens, page-aligned.
_ERGO_PLAIN_RANKS = MappingProxyType({
    4: RankCosts(13_664_256, 1_048_576, 3 << 30),
    8: RankCosts(6_848_512, 524_288, 3 << 30),
    16: RankCosts(6_848_512, 524_288, 3 << 30),
})

# With Amazon-FMR/Ergo-dspark: adds 5 BF16 paged layers (128 tokens, local KV heads, head_dim=128, K+V BF16)
# to each physical KV page and its partial-page slot in continuation rows (+655,360 B at TP4, +327,680 B at TP8/16).
_ERGO_DSPARK_RANKS = MappingProxyType({
    4: RankCosts(14_319_616, 1_703_936, 3 << 30),
    8: RankCosts(7_176_192, 851_968, 3 << 30),
    16: RankCosts(7_176_192, 851_968, 3 << 30),
})


def _inspect_exl3_mcg_replacement(
    metadata: Path,
    replacement: Checkpoint,
    *,
    world_size: int | None = None,
) -> Checkpoint:
    """Compute world-size-aware storage & VRAM floor estimates for Mia-AiLab EXL3 (EP4 / EP8)."""
    from .exl3_loader import resolve_exl3_elastic_slots
    from .weights import (
        is_dense_mxfp8_enabled,
        is_host_embedding_enabled,
        is_host_markov_embedding_enabled,
        is_mxfp8_head_enabled,
    )

    cfg = json.loads((metadata / "config.json").read_text())
    num_layers = int(cfg["num_hidden_layers"])
    num_dense = int(cfg.get("num_dense_blocks", 1))
    num_moe = max(0, num_layers - num_dense)
    num_experts = int(cfg["num_experts"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["moe_intermediate_size"])
    shared_inter = int(cfg["shared_intermediate_size"])
    first_dense_inter = int(cfg.get("first_dense_intermediate_size", 32768))
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    vocab = int(cfg["vocab_size"])

    quant = cfg.get("quantization_config") or {}
    bpp = quant.get("bits_per_projection") or {}
    bits_up = int(bpp.get("up_proj", 2))
    bits_dn = int(bpp.get("down_proj", 3))

    if world_size is None:
        raw_ws = os.environ.get("FLARE_ERGO_WORLD_SIZE", "").strip()
        eff_ws = int(raw_ws) if raw_ws else 4
    else:
        eff_ws = int(world_size)
    if eff_ws < 2 or num_experts % eff_ws != 0:
        eff_ws = 4 if num_experts % 4 == 0 else 8

    e_local = num_experts // eff_ws
    up_slot_bytes = (inter * hidden * bits_up) // 8
    down_slot_bytes = (hidden * inter * bits_dn) // 8
    slot_bytes = up_slot_bytes + down_slot_bytes
    _max_slots, min_slots = resolve_exl3_elastic_slots(
        num_local_experts=e_local,
        up_slot_bytes=up_slot_bytes,
        down_slot_bytes=down_slot_bytes,
    )

    use_dense_mxfp8 = is_dense_mxfp8_enabled(default=True)
    use_mxfp8_head = is_mxfp8_head_enabled(default=False)
    use_host_emb = is_host_embedding_enabled(default=True)
    use_host_markov = is_host_markov_embedding_enabled(default=True)

    # Native SM120 MXFP8 uses 33 bytes per 32 params (1.03125 B/param); BF16 uses 2 B/param.
    def _lin_bytes(elems: int, mxfp8: bool) -> int:
        return (elems * 33) // 32 if mxfp8 else elems * 2

    q_total = heads * head_dim
    kv_total = kv_heads * head_dim
    attn_params = num_layers * ((q_total + 2 * kv_total) * hidden + hidden * q_total)
    dense0_params = num_dense * 2 * first_dense_inter * hidden
    shared_params = num_moe * 2 * shared_inter * hidden
    head_params = vocab * hidden
    router_bytes = num_moe * eff_ws * num_experts * hidden * 2  # replicated BF16 per rank
    emb_fp32_bytes = vocab * hidden * 4

    total_routed = num_moe * num_experts * slot_bytes
    vram_routed_floor = num_moe * eff_ws * min_slots * slot_bytes
    # Per-layer F16 side vectors (replicated suh_in + EP-sharded svh_up/suh_dn/svh_dn) + EP-sharded F32 out_norm
    side_bytes = num_moe * (eff_ws * hidden * 2 + num_experts * (inter * 4 + hidden * 2 + hidden * 4))

    dense_vram_bytes = (
        _lin_bytes(attn_params + dense0_params + shared_params, use_dense_mxfp8)
        + _lin_bytes(head_params, use_mxfp8_head)
        + router_bytes
        + (0 if use_host_emb else emb_fp32_bytes)
    )
    markov_emb_bytes = vocab * 256 * 2  # markov_w1 BF16 (256-rank)
    mapped_host_bytes = (
        total_routed
        + (emb_fp32_bytes if use_host_emb else 0)
        + (markov_emb_bytes if use_host_markov else 0)
    )
    # DSpark VRAM: MXFP8 projections + FP8 markov_w2 + optional MappedHost markov_w1
    if use_dense_mxfp8:
        draft_vram_bytes = (DSPARK_WEIGHT_BYTES - (markov_emb_bytes if use_host_markov else 0)) // 2 + (1 << 28)
    else:
        draft_vram_bytes = DSPARK_WEIGHT_BYTES - (markov_emb_bytes if use_host_markov else 0)

    return replace(
        replacement,
        stored_bytes=dense_vram_bytes + total_routed + side_bytes,
        device_bytes=dense_vram_bytes + vram_routed_floor + side_bytes + draft_vram_bytes,
        mapped_host_bytes=mapped_host_bytes,
        expansion_bytes=4 << 30,
        draft_bytes=draft_vram_bytes,
        scale_compressed_device_bytes={},
    )


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    from .exl3_loader import is_exl3_mcg_snapshot

    if is_exl3_mcg_snapshot(metadata):
        return _inspect_exl3_mcg_replacement(metadata, replacement)
    return None


RECIPE = Recipe(
    name="ergo",
    served_model_name="Amazon-Ergo",
    sampling_defaults=SAMPLING_DEFAULTS,
    prepare=prepare,
    usage=usage,
    checkpoints=(
        Checkpoint(
            alias="ergo",
            repository="Amazon-FMR/Ergo",
            revision="5700ec7df58ec686f71aff5705e640c03aa530f9",
            architecture="ErgoForCausalLM",
            stored_bytes=625_993_710_592,
            device_bytes=625_993_710_592 + DSPARK_WEIGHT_BYTES,
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES,
        ),
        Checkpoint(
            alias="ergo-mxfp8",
            repository="Amazon-FMR/Ergo-mxfp8",
            revision="badd2eca7a6b08fac13d11766c3b207084f7737c",
            architecture="ErgoForCausalLM",
            stored_bytes=1_171_460_423_680,
            device_bytes=1_171_460_423_680 + DSPARK_WEIGHT_BYTES,
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES,
        ),
        Checkpoint(
            alias="ergo-exl3-mia",
            repository="Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks",
            revision="main",
            architecture="ErgoForCausalLM",
            stored_bytes=356_000_000_000,
            device_bytes=148_000_000_000 + DSPARK_WEIGHT_BYTES // 2,
            mapped_host_bytes=348_000_000_000,
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES // 2,
        ),
    ),
    context=1048576,
    page_tokens=128,
    verification_rows=0,
    parameters=ErgoParameters(
        max_concurrency=8,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=8,
            max_draft_tokens=8,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
        ),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    ranks=_ERGO_DSPARK_RANKS,
    plain_ranks=_ERGO_PLAIN_RANKS,
    inspect_replacement=_inspect_replacement,
)
