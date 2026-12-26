# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, parameters, serving range, and memory costs for Ling-3.3-Flash."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
    SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.components.packed_prefill import has_terminal_prefill_op
from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    PackedPrefillParameters,
    StreamOverlapParameters,
)

# 9 CSA sparse MLA layers: each 256-token page stores 4x64x656B latent + 64x132B C4 index = 176,384 B/layer.
_CSA_PAGE_LAYER_BYTES = 4 * 64 * 656 + 64 * 132
_TARGET_CSA_LAYERS = 9
_GRAPH_BYTES = 6656 << 20
_VOCAB_SIZE = 157_184
_HIDDEN_SIZE = 4_096
# Online-MXFP8 DSpark weights on SM12x: ~6.15 GB sharded (3L x 128E MoE + attn + shared) + ~0.27 GB replicated.
_DSPARK_DRAFT_SHARDED_BYTES = 6_250_000_000
_DSPARK_DRAFT_REPLICATED_BYTES = 270_000_000
_DSPARK_DRAFT_BYTES = _DSPARK_DRAFT_SHARDED_BYTES + _DSPARK_DRAFT_REPLICATED_BYTES

# Non-sharded replicated weights per rank (beyond uniform total / world_size):
# - word_embeddings: 157,184 x 4,096 BF16 = 1,287,651,328 B
# - vision tower (27L qwen3_moe_vit + linear_proj): 840,000,000 B (omitted if language_model_only)
# - routers (68 MoE layers x 512 x 4,096 BF16): 285,212,672 B
# - CSA indexers (9 layers replicated): 134,500,000 B
# - CSA q_a_proj + kv_a_proj_with_mqa (9 layers replicated): 99,100,000 B
_REPLICATED_TEXT_BYTES = (
    _VOCAB_SIZE * _HIDDEN_SIZE * 2
    + 285_212_672
    + 134_500_000
    + 99_100_000
)
_VISION_TOWER_BYTES = 840_000_000
# At TP4/TP8, shared experts (1280 // world_size = 320 / 160, not 128-aligned) dequantize
# from Block-FP8 to BF16 (+1 byte/elem across 68 layers x 3 x 1280 x 4096, sharded across world_size).
_SHARED_EXPERT_BF16_EXPANSION_BYTES = 68 * 3 * 1280 * 4096


def _costs(state_row_bytes: int, graph_bytes: int = _GRAPH_BYTES) -> RankCosts:
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=_TARGET_CSA_LAYERS * _CSA_PAGE_LAYER_BYTES,
        graph_bytes=graph_bytes,
        page_tokens=256,
    )


@dataclass(frozen=True)
class Bailing33Parameters(RecipeParameters):
    """Preparation parameters for Ling-3.3-Flash (Vision ALWAYS ON; SM121 CSF default)."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(
        encoding="csf",
        implicit_default=True,
    )
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    vocabulary_parallel_sampling: bool = param(
        True,
        flag="--vocabulary-parallel-sampling",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="on",
        help="keep speculative draft and target sampling distributed across tensor-parallel ranks when TP > 1",
        status_label=lambda v: "vocabulary-parallel sampling" if v else "gathered sampling",
    )
    copy_drafting: bool = param(
        False,
        flag="--copy-drafting",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="override eligible greedy speculative drafts with device-guarded prompt-copied tokens",
        status_label=lambda v: "copy drafting" if v else None,
    )

    def __post_init__(self) -> None:
        if type(self.vocabulary_parallel_sampling) is not bool:
            raise TypeError("vocabulary_parallel_sampling must be a boolean")
        if type(self.copy_drafting) is not bool:
            raise TypeError("copy_drafting must be a boolean")

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.packed_prefill.enabled and not has_terminal_prefill_op():
            raise UsageError(
                "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
            )
        if self.copy_drafting and (self.speculation is None or self.speculation.draft_tokens < 1):
            raise UsageError("--copy-drafting requires positive speculative draft depth")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if context.world_size is not None and context.world_size > 1:
            vision_disabled = bool(self.vision is not None and self.vision.language_model_only)
            replicated = _REPLICATED_TEXT_BYTES + (0 if vision_disabled else _VISION_TOWER_BYTES)
            if self.speculation is not None and self.speculation.draft_tokens > 0:
                replicated += _DSPARK_DRAFT_REPLICATED_BYTES
            weights_bytes += replicated - replicated // context.world_size
            is_sm12x = bool(context.gpus) and all(g.capability in ((12, 0), (12, 1)) for g in context.gpus)
            if context.world_size >= 4 and not is_sm12x:
                weights_bytes += _SHARED_EXPERT_BF16_EXPANSION_BYTES // context.world_size
        return weights_bytes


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
    """Prepare Ling-3.3-Flash on TP1/TP2/TP4/TP8 GPUs (Vision ALWAYS ON unless explicitly disabled)."""
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare_rank
    from .frontend import chat_template_asset

    prep_kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    encoding = plan.parameters.expert_scale_compression.encoding
    scale_compression = "csf" if encoding == "csf" else None
    draft_checkpoint = None
    if plan.speculation is not None:
        local_draft = Path(snapshot) / "dspark"
        if (local_draft / "draft_model.safetensors").is_file() and (local_draft / "config.json").is_file():
            draft_checkpoint = str(local_draft)
        else:
            from huggingface_hub import snapshot_download
            from .dspark_config import DSPARK_REPOSITORY

            draft_checkpoint = snapshot_download(
                DSPARK_REPOSITORY,
                cache_dir=plan.hub_cache,
                allow_patterns=("config.json", "draft_model.safetensors*"),
            )
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        expert_activation="auto",
        scale_compression=scale_compression,
        draft_checkpoint=draft_checkpoint,
    )
    config = replace(config, chat_template=chat_template_asset(snapshot))
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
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


# Exact continuation_layout(EXPECTED_LAYER_TYPES, world_size, speculative=False/True).row_bytes.
_BASE_RANKS = MappingProxyType({
    1: _costs(275_147_776, _GRAPH_BYTES),
    2: _costs(138_382_336, _GRAPH_BYTES),
    4: _costs(69_999_616, _GRAPH_BYTES),
    8: _costs(35_808_256, _GRAPH_BYTES),
})
_DSPARK_RANKS = MappingProxyType({
    1: _costs(300_625_920, _GRAPH_BYTES),
    2: _costs(153_022_464, _GRAPH_BYTES),
    4: _costs(79_220_736, _GRAPH_BYTES),
    8: _costs(42_319_872, _GRAPH_BYTES),
})

RECIPE = Recipe(
    name="bailing33",
    served_model_name="Ling-3.3-Flash",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        ranges={"temperature": SamplingRange(0.0, 2.0), "top_p": SamplingRange(0.5, 1.0)},
    ),
    checkpoints=(
        Checkpoint(
            alias="ling-3.3-flash-mxfp4",
            repository="/data/models/Ling-3.3-flash-MXFP4",
            revision="local",
            architecture="BailingMoeV3VLForConditionalGeneration",
            stored_bytes=309_829_402_720,
            device_bytes=309_829_402_720,
            scale_compressed_device_bytes=MappingProxyType({"csf": 295_000_000_000}),
        ),
        Checkpoint(
            alias="ling-3.3-flash-nvfp4",
            repository="/data/models/Ling-3.3-flash-NVFP4",
            revision="local",
            architecture="BailingMoeV3VLForConditionalGeneration",
            stored_bytes=326_942_580_832,
            device_bytes=326_942_580_832,
            scale_compressed_device_bytes=MappingProxyType({"csf": 298_000_000_000}),
        ),
        Checkpoint(
            alias="ling-3.3-flash-mxfp8",
            repository="/data/models/Ling-3.3-flash-MXFP8",
            revision="local",
            architecture="BailingMoeV3VLForConditionalGeneration",
            stored_bytes=583_633_567_840,
            device_bytes=583_633_567_840,
        ),
    ),
    context=1048576,
    page_tokens=256,
    parameters=Bailing33Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=5,
            token_capacity=64,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=32,
            method="dspark",
            supported_methods=("dspark",),
        ),
        vision=VisionParameters(separable_encoder=True),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    ranks=_DSPARK_RANKS,
    plain_ranks=_BASE_RANKS,
    speculative_methods=MappingProxyType({
        "dspark": SpeculativeMethod(
            ranks=_DSPARK_RANKS,
            draft_bytes=_DSPARK_DRAFT_BYTES,
            label="DSpark 3L SWA-2048 MLA + 128E MoE (block_size=5)",
            mixed_prefill=False,
        ),
    }),
)
