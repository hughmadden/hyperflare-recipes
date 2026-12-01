# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Step-5 Preview NVFP4 text, causal MTP, and perception-encoder preparation."""

import os
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    Speculation,
)


# Phase 1 intra-socket DCP2 (K/V-only, replicated 32-group index per 256-token logical page)
# costs at TP8: 1.857x lossless KV dedup in one 4096-byte-aligned packed plane (1,318,912 B).
DCP2_RANK_COSTS = MappingProxyType({
    True: RankCosts(15_762_176, 1_318_912, 1_536 << 20, page_tokens=256),
    False: RankCosts(15_081_728, 1_318_912, 1_536 << 20, page_tokens=256),
})


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare_rank
    from .weights import prefer_elastic_expert_cache

    if ranks is not None:
        raise ValueError("Step-5 preparation requires GPUs on one host")
    if any(gpu.capability == (8, 9) for gpu in plan.gpus):
        # Prevent RTX 4090 D 4-stream copy-engine parking deadlocks before worker processes
        # initialize CUDA.
        os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    env_dcp = os.environ.get("FLARE_STEP5_DCP_SIZE", "").strip()
    if plan.context_parallel_size is not None:
        dcp_size = plan.context_parallel_size
    elif env_dcp:
        dcp_size = int(env_dcp)
    elif plan.context_parallel and plan.costs.page_tokens is not None and plan.world_size == 8:
        dcp_size = plan.costs.page_tokens // plan.recipe.page_tokens
    else:
        dcp_size = 1
    elastic_min_slots = prefer_elastic_expert_cache()
    env_cache_slots = os.environ.get("FLARE_STEP5_EXPERT_CACHE_SLOTS", "").strip()
    if elastic_min_slots is not None:
        if env_cache_slots and int(env_cache_slots) != 352:
            raise ValueError(
                "FLARE_STEP5_ELASTIC_LRU=1 cannot be combined with static "
                f"FLARE_STEP5_EXPERT_CACHE_SLOTS={env_cache_slots}"
            )
        expert_cache_slots = 352
    else:
        expert_cache_slots = int(env_cache_slots) if env_cache_slots else None
    speculation = plan.speculation
    row_bytes = (
        max(plan.costs.state_row_bytes, DCP2_RANK_COSTS[speculation is not None].state_row_bytes)
        if dcp_size == 2 else plan.costs.state_row_bytes
    )
    config = PreparationConfig(mtp_only=plan.speculation is not None and plan.speculation.mtp_only,
        prompt_logprobs=plan.prompt_logprobs,
        compile_workers=plan.compile_workers, autotune_effort=plan.autotune_effort, tuning_replica=plan.tuning_replica,
        native_dense_activations=plan.native_dense_activations,
        lock_gpu_clocks=plan.lock_gpu_clocks and plan.autotune_effort != "off",
        devices=tuple(range(plan.world_size)), context=plan.recipe.context,
        max_active=plan.concurrency, image_concurrency=plan.image_concurrency, prefill_chunk_size=plan.prefill_chunk,
        snapshot_budget_bytes=plan.snapshots * row_bytes,
        headroom_bytes=plan.headroom_bytes + plan.reserve_bytes, compile_decoder=compile_forwards,
        retain_graphs=retain_graphs, kernel_cache=kernel_cache, mtp=speculation is not None,
        speculative_widths=(1,) if speculation is None else speculation.widths,
        speculative_fixed_width=None if speculation is None else speculation.fixed_width,
        speculative_token_capacity=None if speculation is None else plan.speculative_token_capacity,
        stream_overlap=plan.stream_overlap, expert_scale_compression=plan.expert_scale_compression,
        expert_cache_slots=expert_cache_slots, elastic_min_slots=elastic_min_slots,
        dcp_size=dcp_size, context_parallel=dcp_size > 1, context_parallel_size=dcp_size)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         checkpoint=plan.checkpoint)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(name="step5", served_model_name="Step-5-Preview", prepare=prepare, usage=usage,
    # Recommended sampling: https://huggingface.co/stepfun-ai/Step-5-Preview-NVFP4#evaluation-notes.
    # The card's top_k=0 and Flare's top_k=-1 both disable the filter.
    sampling_defaults=SamplingDefaults(temperature=1., top_p=.95, top_k=-1),
    checkpoints=(Checkpoint(alias="step5-preview-nvfp4", repository="stepfun-ai/Step-5-Preview-NVFP4",
        revision="bc246cc2848e17b37f377eda8fd825c5b3018d1f", architecture="Step5ForConditionalGeneration",
        # W4A16 experts and MXFP8 gate/up include maximum scale padding across TP4/8/16.
        stored_bytes=394_164_831_232, device_bytes=367_482_051_584, draft_bytes=4_713_730_560,
        # Planning assumes measured TP8 CSF + SM89 online-MXFP8 resident allocation (~39.69 GiB/GPU).
        scale_compressed_device_bytes={"csf": 335_000_000_000},
        # Replicated MTP projections add up to fifteen copies of three BF16 4096x8192 matrices.
        expansion_bytes=(2 << 30) + 3 * (4096 * 8192 * 2) * 15),),
    context=1048576, page_tokens=128, concurrency=32, max_concurrency=64, prefill_chunk=4096,
    speculation=Speculation(draft_tokens=3, token_capacity=128), max_draft_tokens=3, max_images=4, image_bytes=32 << 20,
    verification_rows=0, stream_overlap=True,
    hybrid_context_parallel=((8, 2),),
    ranks=MappingProxyType({
        **{world: RankCosts(15_667_968, 1_224_704, 8 << 30) for world in (4, 16)},
        # TP8 targets 48 GB cards (44.47 GiB usable) with CSF + online-MXFP8 (~39.7 GiB weights)
        # and functional compilation (zero retained graph/private buffer pools).
        8: RankCosts(15_667_968, 1_224_704, 1_536 << 20),
    }),
    plain_ranks=MappingProxyType({
        **{world: RankCosts(14_987_520, 1_224_704, 8 << 30) for world in (4, 16)},
        8: RankCosts(14_987_520, 1_224_704, 1_536 << 20),
    }))
