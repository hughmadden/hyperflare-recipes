# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Flash checkpoint and tensor-parallel memory geometry."""

import os
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, Speculation
from hyperflare_recipes.components.runtime_overlay import DEFAULT_POOL_VECTORS
from .config import replicated_attention_bytes


def parse_max_overlays(value) -> int:
    """Parse and validate runtime overlay slot count (0 disables; 1..16 enables)."""
    if value is None:
        return 0
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ("off", "none"):
            return 0
        try:
            value = int(text)
        except ValueError as error:
            raise ValueError("max_overlays must be an integer in [0, 16]") from error
    if type(value) is not int or not 0 <= value <= 16:
        raise ValueError("max_overlays must be an integer in [0, 16]")
    return value


def parse_overlay_pool_vectors(value) -> int:
    """Parse and validate shared 5120-d FP32 direction vector pool capacity (1..4096)."""
    if value is None:
        return DEFAULT_POOL_VECTORS
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return DEFAULT_POOL_VECTORS
        try:
            value = int(text)
        except ValueError as error:
            raise ValueError("overlay_pool_vectors must be an integer in [1, 4096]") from error
    if type(value) is not int or not 1 <= value <= 4096:
        raise ValueError("overlay_pool_vectors must be an integer in [1, 4096]")
    return value


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, parse_copy_verify_shapes, prepare_rank

    if any(gpu.capability == (8, 9) for gpu in plan.gpus):
        # Prevent RTX 4090 D 4-stream copy-engine parking deadlocks before worker processes
        # initialize CUDA. Recipe.b12x_environment accepts only B12X_* variables.
        os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")

    speculation = plan.speculation
    copy_verify_shapes = (
        () if speculation is None else (
            getattr(speculation, "copy_verify_shapes", ())
            or parse_copy_verify_shapes(os.environ.get("FLARE_COPY_VERIFY_SHAPES"))
        )
    )
    drafting = {} if speculation is None else {
        "speculative_widths": speculation.widths, "speculative_token_capacity": plan.speculative_token_capacity,
        "speculative_graph_budget": speculation.graph_budget,
        "speculative_fixed_width": speculation.fixed_width, "packed_verification": speculation.packed_verification,
        "draft_prefix_selection": speculation.draft_prefix_selection,
        "draft_head_quantization": speculation.draft_head_quantization,
        "markov_head_quantization": speculation.markov_head_quantization,
        "vocabulary_parallel_sampling": speculation.vocabulary_parallel_sampling,
        "copy_verify_shapes": copy_verify_shapes}
    plan_max_overlays = getattr(plan, "max_overlays", None)
    max_overlays = parse_max_overlays(
        plan_max_overlays
        if plan_max_overlays is not None and not (type(plan_max_overlays) is int and plan_max_overlays == 0)
        else os.environ.get("FLARE_MAX_OVERLAYS")
    )
    plan_pool_vectors = getattr(plan, "overlay_pool_vectors", None)
    overlay_pool_vectors = parse_overlay_pool_vectors(
        plan_pool_vectors
        if plan_pool_vectors is not None
        and not (type(plan_pool_vectors) is int and plan_pool_vectors == DEFAULT_POOL_VECTORS)
        else os.environ.get("FLARE_OVERLAY_POOL_VECTORS")
    )
    config = PreparationConfig(mtp_only=plan.speculation is not None and plan.speculation.mtp_only,
        prompt_logprobs=plan.prompt_logprobs,
        compile_workers=plan.compile_workers, autotune_effort=plan.autotune_effort, tuning_replica=plan.tuning_replica,
        native_dense_activations=plan.native_dense_activations,
        joint_tuning=plan.joint_tuning,
        lock_gpu_clocks=plan.lock_gpu_clocks and plan.autotune_effort != "off",
        image_concurrency=plan.image_concurrency,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts, roce_ring=plan.roce_ring, roce_chain=plan.roce_chain, compile_decoder=compile_forwards,
        retain_graphs=retain_graphs, max_active=plan.concurrency, context=plan.recipe.context,
        prefill_chunk_size=plan.prefill_chunk, minimum_pages=plan.minimum_pages,
        snapshot_budget_bytes=plan.snapshots * plan.costs.state_row_bytes,
        headroom_bytes=plan.headroom_bytes + plan.reserve_bytes, kernel_cache=kernel_cache,
        dspark=speculation is not None,
        stream_overlap=plan.stream_overlap, expert_scale_compression=plan.expert_scale_compression,
        mla_compute_mode=plan.mla_compute_mode,
        row_shard_prefill=plan.row_shard_prefill,
        row_shard_attention=getattr(plan, "row_shard_attention", False),
        max_overlays=max_overlays,
        overlay_pool_vectors=overlay_pool_vectors, **drafting)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def usage(prepared):
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in prepared.memory_report["ranks"])


RECIPE = Recipe(
    name="deepseek41", served_model_name="DeepSeek-V4.1-Flash", prepare=prepare, usage=usage,
    mla_compute_modes=("auto", "bf16", "fp8"), mla_compute_mode="bf16", expert_scale_compression="csf",
    draft_head_quantizations=("nvfp4", "mxfp8"), markov_head_quantizations=("nvfp4", "fp8"),
    # Recommended sampling, including top-p 1.0: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference.
    # Repetition-penalty bounds enable measured use over prompt + output, matching vLLM/HF semantics.
    sampling_defaults=SamplingDefaults(temperature=1., top_p=1., top_k=-1,
        ranges={"repetition_penalty": SamplingRange(1., 1.1)}),
    checkpoints=(Checkpoint(alias="deepseek-v4.1-flash", repository="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        revision="1bae0e1088993b9b82de08f59de5be5a34e42170", architecture="DeepseekV41ForCausalLM",
        stored_bytes=510_286_023_000, device_bytes=306_557_453_640, draft_bytes=7_932_874_632,
        # Estimate half of backbone scale bytes saved; retain the full draft budget.
        scale_compressed_device_bytes={"csf": 298_063_988_040}),),
    context=1048576, page_tokens=128, concurrency=32, max_concurrency=64, prefill_chunk=4096,
    speculation=Speculation(draft_tokens=7, token_capacity=128, packed_verification=True,
                            draft_prefix_selection="gpu", graph_budget=64),
    max_draft_tokens=7, max_images=4, image_bytes=32 << 20,
    # Single-row decode runs the shared expert on an auxiliary stream.
    stream_overlap=True,
    joint_tuning=True, vocabulary_parallel_world_sizes=(4, 6, 8),
    row_shard_prefill_world_sizes=(4, 8),
    **({"row_shard_attention_world_sizes": (4, 8)}
       if "row_shard_attention_world_sizes" in Recipe.__dataclass_fields__ else {}),
    **({"replicated_attention_bytes": replicated_attention_bytes}
       if "replicated_attention_bytes" in Recipe.__dataclass_fields__ else {}),
    ranks=MappingProxyType({
        **{world: RankCosts(3_043_840, 113_920, 8 << 30) for world in (3, 4, 6)},
        # TP8 targets 48 GB cards (44.988 GiB usable); Lean TP8 keeps graph/runtime overhead <= 4.0 GiB.
        8: RankCosts(3_043_840, 113_920, 4 << 30),
    }),
    plain_ranks=MappingProxyType({
        **{world: RankCosts(2_841_088, 113_920, 8 << 30) for world in (3, 4, 6)},
        8: RankCosts(2_841_088, 113_920, 7 << 29),
    }),
)
if not hasattr(RECIPE, "replicated_attention_bytes"):
    object.__setattr__(RECIPE, "replicated_attention_bytes", replicated_attention_bytes)
