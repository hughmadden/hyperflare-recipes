# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3.1 Pro preparation parameters and serving defaults."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults, SpeculativeMethod
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    PromptLogprobsParameters,
    SpeculationParameters,
    VisionParameters,
)

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    HybridContextParallelParameters,
    OnlineMXFP8Parameters,
)
from hyperflare_recipes.recipes.kimi3.recipe import (
    Kimi3Parameters,
    RECIPE as KIMI3,
    _inspect_exl3_replacement,
    prepare as prepare_kimi,
    usage,
)
from .dspark_config import DSPARK_REPOSITORY, DSPARK_REVISION, WINDOW_REPOSITORY, WINDOW_REVISION


# Per-rank continuation rows include the local KDA state and DSA page tails.
# The back stage also stores the sliding-window draft after verification.
_EXLR8_ROWS = {
    "front": (30_408_960, 30_408_960), "back": (30_408_960, 35_338_496),
    "probe": (2_547_456, 2_547_456),
    "probe-front": (2_547_456, 2_547_456), "probe-back": (2_547_456, 2_547_456),
    "probe-full": (5_080_320, 5_080_320), "full": (58_361_088, 68_055_296),
}


# Two TP4 groups can exercise separate pipeline stages on one eight-GPU host.
# Keep production snapshots at TP8, where the full layer ranges fit.
_TP4_ROWS = {"probe": 4_989_696, "probe-front": 4_989_696, "probe-back": 4_989_696, "probe-full": 9_964_800}


def _inspect_replacement(metadata, checkpoint):
    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("checkpoint configuration must be an object")
    text = raw.get("text_config")
    quant = text.get("quantization_config") if isinstance(text, dict) else None
    if not isinstance(quant, dict) or quant.get("quant_method") != "exlr8":
        if (metadata / "manifests/exlr8-manifest-k1p5.json").exists():
            raise ValueError("convert the EXLR8 bundle with kimi31.exlr8_snapshot before preparation")
        return _inspect_exl3_replacement(metadata, checkpoint)
    from hyperflare_recipes.recipes.kimi3.config import ModelConfig

    config = ModelConfig.from_dict(raw)
    stage = quant["stage"]
    sizes = json.loads((metadata / "exlr8-size.json").read_text())
    if (sizes.get("stage") != stage or any(type(sizes.get(key)) is not int or sizes[key] <= 0
                                          for key in ("dense_bytes", "packed_bytes"))):
        raise ValueError("the packed expert inventory must match this stage")
    dsa = len(config.dsa.layers)
    page = 128 * (576 + 132) * dsa
    plain, drafting = _EXLR8_ROWS[stage]
    rank = RankCosts(state_row_bytes=plain, page_bytes=page, graph_bytes=3 << 29, page_tokens=1024)
    plain_ranks = {8: rank}
    if stage in _TP4_ROWS:
        plain_ranks[4] = replace(rank, state_row_bytes=_TP4_ROWS[stage], page_tokens=512)
    raw_bytes = sizes["dense_bytes"] + sizes["packed_bytes"]
    # DSA index projections are replicated across ranks. Count the seven
    # additional copies even though the checkpoint holds a single copy.
    heads, width = config.dsa.heads, config.dsa.head_dim
    hidden = config.text["hidden_size"]
    index = 2 * (heads * width * config.text["q_lora_rank"] + width * hidden + heads * hidden + 2 * width)
    draft = 7_625_920_512 if stage in ("full", "back") else 0
    return replace(checkpoint, stored_bytes=raw_bytes, device_bytes=raw_bytes + dsa * 7 * index + draft,
                   draft_bytes=draft, expansion_bytes=0, mapped_host_bytes=0, scale_compressed_device_bytes={},
                   ranks={**plain_ranks, 8: replace(rank, state_row_bytes=drafting)}, plain_ranks=plain_ranks,
                   served_model_name=f"Kimi-K3.1-Pro-EXLR8-K1.5-{stage}")


_PACKED_NAME = "Kimi-K3.1-Pro-EXLR8-K1.5-"


def _packed_checkpoint(checkpoint):
    return checkpoint is not None and (checkpoint.served_model_name or "").startswith(_PACKED_NAME)


@dataclass(frozen=True)
class Kimi31Parameters(Kimi3Parameters):
    """Preparation parameters for Kimi K3.1 Pro."""

    context_parallel: HybridContextParallelParameters = HybridContextParallelParameters(
        supported_sizes=(4, 8, 16),
        hybrid_topologies=((16, 4), (16, 8)),
        # The DCP-only reduction shrinks from 14 MiB to 512 KiB at C4/W8. Two staging slots with
        # 30 shards release 849,346,560 bytes; let the planner consume at most 64 pages and retain the rest.
        graph_credits=(((16, 8), (849_346_560, 64)),),
    )
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        default_scope="kda-input",
        supported_scopes=("all", "kda-input", "kda-all"),
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("mxfp8", "nvfp4"),
        draft_body_choices=("mxfp8",),
        draft_body_methods=("dflash2", "dspark"),
        markov_head_choices=("fp8",),
    )

    def resolve(self, args, configuration, alias, context: ParameterContext):
        params = super().resolve(args, configuration, alias, context)
        if not _packed_checkpoint(context.checkpoint) or params.speculation is None:
            return params
        if self.explicit_speculation_flags(args, replace(context, root=self, defaults=self)):
            return params
        # The paired executor transfers one committed sample per slot. Only
        # the complete checkpoint can propose a block with its local draft.
        if context.checkpoint.served_model_name == _PACKED_NAME + "full" and context.checkpoint.draft_bytes:
            return replace(params, speculation=replace(params.speculation, method="dspark"))
        return params.without_speculation()

    def capacity_relief_options(self, attempt, context):
        if not _packed_checkpoint(context.checkpoint):
            return super().capacity_relief_options(attempt, context)

        def supported(candidate, **kwargs):
            if candidate.vision is None or candidate.vision.language_model_only:
                return None
            if candidate.tiered_moe_offload.enabled:
                return None
            return attempt(candidate, **kwargs)

        return super().capacity_relief_options(supported, context)

    def adjust_rank_costs(self, costs, context: ParameterContext):
        if _packed_checkpoint(context.checkpoint) and context.world_size in context.checkpoint.plain_ranks:
            mapping = context.checkpoint.ranks if self.speculation is not None else context.checkpoint.plain_ranks
            costs = mapping[context.world_size]
        return super().adjust_rank_costs(costs, context)

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if _packed_checkpoint(context.checkpoint):
            world = context.world_size
            if (not self.context_parallel.enabled or (world is not None and (
                    world not in context.checkpoint.plain_ranks or self.context_parallel.effective_size(world) != world))):
                raise UsageError("Kimi K3.1 PMUL1X requires TP8/DCP8 or TP4/DCP4 for reduced probes")
            if self.vision is None or self.vision.language_model_only:
                raise UsageError("Kimi K3.1 PMUL1X requires the original vision tower")
            if self.tiered_moe_offload.enabled:
                raise UsageError("PMUL1X does not use the MXFP4 expert offload format")
            from .exlr8_snapshot import RECEIVE_STAGES, SEND_STAGES

            stage = context.checkpoint.served_model_name.removeprefix(_PACKED_NAME)
            if stage in SEND_STAGES | RECEIVE_STAGES:
                if self.speculation is not None:
                    raise UsageError("paired Kimi stages require --no-mtp on both hosts")
                if (self.row_shard_prefill or (self.prompt_logprobs and self.prompt_logprobs.enabled)
                        or (self.mixed_prefill and self.mixed_prefill.enabled)):
                    raise UsageError("paired Kimi stages require plain, full-row prefill")
            if self.speculation is not None and (self.speculation.method != "dspark" or not context.checkpoint.draft_bytes):
                raise UsageError("only the final Kimi PMUL1X stage can use the bundled window DSpark draft")
            if any(gpu.capability != (8, 9) for gpu in context.gpus):
                raise UsageError("the packed PMUL1X implementation requires SM89")
        elif context.checkpoint is not None and any(gpu.capability == (8, 9) for gpu in context.gpus):
            raise UsageError("Kimi K3.1 preparation on SM89 requires the PMUL1X snapshot")
        if self.speculation is not None:
            method = self.speculation.method
            dq = self.draft_quantization
            if method == "dflash2":
                if dq.markov_head_quantization is not None:
                    raise UsageError("DFlash2 has no Markov transition head")
            elif method != "dspark":
                if dq.markov_head_quantization is not None:
                    raise UsageError("Kimi Markov head conversion requires --speculative-method dspark")
                if dq.draft_head_quantization is not None or dq.draft_body_quantization is not None:
                    raise UsageError("Kimi draft conversion requires --speculative-method dspark or dflash2")


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    params = plan.parameters
    if _packed_checkpoint(getattr(plan, "checkpoint", None)) and plan.speculation is not None:
        folder = Path(snapshot) / "dspark"
        if not all((folder / key).is_file() for key in ("config.json", "model.safetensors")):
            raise ValueError("missing the local PMUL1X window draft")
    if not params.context_parallel.enabled:
        raise ValueError("Kimi K3.1 preparation requires context parallelism")
    eff_cp = params.context_parallel.effective_size(plan.world_size)
    if eff_cp not in (4, 8, 16) or eff_cp > plan.world_size:
        raise ValueError("Kimi K3.1 supports DCP4, DCP8 or DCP16 within its tensor-parallel size")
    if plan.speculation is not None and plan.speculation.method == "dflash2":
        from .dflash_config import REPOSITORY, REVISION

        return prepare_kimi(
            snapshot, plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache,
            progress=progress, retain_graphs=retain_graphs, core_storage=core_storage, ranks=ranks,
            recipe=RECIPE, draft_source=(REPOSITORY, REVISION), draft_directory="dflash2",
        )
    if plan.speculation is not None and plan.speculation.method == "dspark":
        return prepare_kimi(
            snapshot, plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache,
            progress=progress, retain_graphs=retain_graphs, core_storage=core_storage, ranks=ranks,
            recipe=RECIPE, draft_source=(WINDOW_REPOSITORY, WINDOW_REVISION),
        )
    return prepare_kimi(
        snapshot, plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache,
        progress=progress, retain_graphs=retain_graphs, core_storage=core_storage, ranks=ranks,
        recipe=RECIPE, draft_source=(DSPARK_REPOSITORY, DSPARK_REVISION),
    )


RECIPE = Recipe(
    name="kimi31",
    served_model_name="Kimi-K3.1-Pro",
    prepare=prepare,
    usage=usage,
    # https://huggingface.co/moonshotai/Kimi-K3.1-Pro#3-evaluation-results
    sampling_defaults=SamplingDefaults(temperature=1., top_p=.95, top_k=-1),
    checkpoints=(
        Checkpoint(
            alias="kimi-k3.1-pro",
            repository="moonshotai/Kimi-K3.1-Pro",
            revision="d9e99b0792a5e93b78ea9bea62a68167e36ddd9e",
            architecture="KimiK31ForConditionalGeneration",
            stored_bytes=1_561_217_377_280,
            # K3's matching target layout plus 357,052,416 BF16 indexer bytes replicated on sixteen ranks.
            device_bytes=1_491_026_420_236 + 16 * 357_052_416 + 8_558_149_632,
            draft_bytes=8_558_149_632,
            scale_compressed_device_bytes={"csf": 1_491_026_420_236 + 16 * 357_052_416 + 8_558_149_632},
        ),
    ),
    context=1048576,
    page_tokens=128,
    parameters=Kimi31Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
            supported_methods=("dspark", "dflash2"),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    inspect_replacement=_inspect_replacement,
    preparation_capabilities=((8, 7), (8, 9), (10, 3), (11, 0), (12, 0), (12, 1)),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(MappingProxyType({
            8: RankCosts(state_row_bytes=68_710_400, page_bytes=2_174_976, graph_bytes=3 << 29, page_tokens=128 * 8),
            16: RankCosts(state_row_bytes=35_450_112, page_bytes=2_174_976, graph_bytes=9 << 29, page_tokens=128 * 16),
        }), draft_bytes=5_569_622_016, label="DFlash2", mixed_prefill=False),
        "dspark": SpeculativeMethod(MappingProxyType({
            8: RankCosts(state_row_bytes=68_055_296, page_bytes=2_174_976, graph_bytes=3 << 29, page_tokens=128 * 8),
            16: RankCosts(state_row_bytes=35_122_432, page_bytes=2_174_976, graph_bytes=9 << 29, page_tokens=128 * 16),
        }), draft_bytes=7_625_920_512),
    }),
    benchmark_world_sizes=(8, 16),
    b12x_environment=KIMI3.b12x_environment,
    # Graph storage is a planning allowance; actual graph memory is reported after preparation.
    ranks=MappingProxyType({
        8: RankCosts(state_row_bytes=63_181_056, page_bytes=2_912_256, graph_bytes=3 << 29, page_tokens=128 * 8),
        16: RankCosts(state_row_bytes=33_238_272, page_bytes=2_912_256, graph_bytes=9 << 29, page_tokens=128 * 16),
    }),
    plain_ranks=MappingProxyType({
        8: RankCosts(state_row_bytes=58_361_088, page_bytes=2_174_976, graph_bytes=3 << 29, page_tokens=128 * 8),
        16: RankCosts(state_row_bytes=30_275_328, page_bytes=2_174_976, graph_bytes=9 << 29, page_tokens=128 * 16),
    }),
)
