# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo checkpoint declarations and Pure-TP preparation entry points."""

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from types import MappingProxyType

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
        local_draft = Path(snapshot) / DRAFT_DIRECTORY
        if local_draft.is_dir():
            draft_checkpoint = str(local_draft)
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


# FP8 E4M3 hybrid KV rank costs:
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




def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    from .tfq5_weights import BLK_WORDS, is_tfq5_snapshot

    if not is_tfq5_snapshot(metadata):
        return None
    cfg = json.loads((metadata / "config.json").read_text())
    num_layers = int(cfg["num_hidden_layers"])
    num_dense = int(cfg.get("num_dense_blocks", 0))
    num_moe = max(0, num_layers - num_dense)
    num_experts = int(cfg["num_experts"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["moe_intermediate_size"])
    # Each expert across all ranks has up + down blocks of 128x128 at 3.0 bpw (BLK_WORDS * 4 bytes each).
    expert_bytes = 2 * (inter // 128) * (hidden // 128) * BLK_WORDS * 4
    total_moe_bytes = num_moe * num_experts * expert_bytes
    meta_bytes = num_moe * num_experts * (
        2 * (inter // 128) * (hidden // 128) * 2 + 2 * (hidden + inter) * 2
    )
    from .row_fp8_sm89 import is_row_fp8_dense_enabled
    from .tfq5_weights import (
        is_ep2tp4_enabled,
        is_ep8_enabled,
        is_mxfp8_dense_enabled,
        prefer_elastic_tfq5_min_slots,
        resolve_ep2tp4_slots,
    )

    if is_ep2tp4_enabled(8) and num_experts % 2 == 0:
        e_local = num_experts // 2
        r, d = resolve_ep2tp4_slots(num_local_experts=e_local, num_moe_layers=num_moe)
        elastic_floor = (
            prefer_elastic_tfq5_min_slots(num_experts=e_local, max_slots=r + d, is_ep2tp4=True)
            if r == 0 and (r + d) < e_local
            else None
        )
        # Per-GPU VRAM non-KV floor: elastic bands convert directly into KV pages under memory pressure.
        effective_slots = elastic_floor if elastic_floor is not None else (r + d)
        vram_moe_bytes = num_moe * effective_slots * 2 * expert_bytes
        mapped_host_bytes = num_moe * max(0, e_local - r) * 2 * expert_bytes
        meta_bytes = meta_bytes // 2
        nonmoe_bytes = (
            int(replacement.stored_bytes * 0.60)
            if (is_row_fp8_dense_enabled() or is_mxfp8_dense_enabled(8))
            else replacement.stored_bytes
        )
    elif is_ep8_enabled(8) and num_experts % 8 == 0:
        e_local = num_experts // 8
        env_r = os.environ.get("FLARE_ERGO_EP8_STATIC_HOT", "").strip()
        env_d = os.environ.get("FLARE_ERGO_EP8_DECODE_LRU", "").strip()
        if env_r or env_d:
            r = int(env_r) if env_r else e_local
            d = int(env_d) if env_d else (0 if r >= e_local else 2)
        elif num_moe <= 4:
            r, d = e_local, 0
        else:
            r, d = min(e_local, 20), 2
        slots = (r + d) * 8
        vram_moe_bytes = num_moe * slots * expert_bytes
        mapped_host_bytes = num_moe * max(0, e_local - r) * 8 * expert_bytes
        meta_bytes = meta_bytes // 8
        nonmoe_bytes = (
            int(replacement.stored_bytes * 0.60)
            if (is_row_fp8_dense_enabled() or is_mxfp8_dense_enabled(8))
            else replacement.stored_bytes
        )
    else:
        env_slots = os.environ.get("FLARE_ERGO_TFQ5_VRAM_SLOTS")
        if env_slots and env_slots.strip():
            slots = max(1, min(num_experts, int(env_slots.strip())))
        elif num_moe <= 4:
            slots = num_experts
        else:
            slots = min(num_experts, 160)
        vram_moe_bytes = num_moe * slots * expert_bytes
        mapped_host_bytes = total_moe_bytes if slots < num_experts else 0
        nonmoe_bytes = replacement.stored_bytes
    return replace(
        replacement,
        stored_bytes=nonmoe_bytes + total_moe_bytes + meta_bytes,
        device_bytes=nonmoe_bytes + vram_moe_bytes + meta_bytes + DSPARK_WEIGHT_BYTES,
        mapped_host_bytes=mapped_host_bytes,
        expansion_bytes=4 << 30,
        draft_bytes=DSPARK_WEIGHT_BYTES,
    )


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
            alias="ergo-tfq",
            repository="TensorFold/Ergo-TFQ-Balanced",
            revision="b0216c7e58790f32e7d213788f59328027bd6e36",
            architecture="ErgoForCausalLM",
            stored_bytes=457_843_000_000,
            device_bytes=315_500_000_000 + DSPARK_WEIGHT_BYTES,
            mapped_host_bytes=405_874_409_472,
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
