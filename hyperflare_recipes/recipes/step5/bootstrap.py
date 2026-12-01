# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare Step-5 text, MTP, and image graphs for the shared native runtime."""

import contextlib
import gc
import hashlib
import json
import os
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_modes,
)

from ignition.components.capacity import (
    serving_modes,
    batch_capacities,
    prefill_capacities,
    request_capacity,
    speculative_shapes,
    speculative_token_capacity,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from hyperflare_recipes.components.speculation import SpeculativeRngState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import (
    CollectivePreparation,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.progress import phase

from .config import PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .frontend import prepare_frontend
from .mtp import PreparedFeedback
from .pool import ContinuationPool, continuation_layout, page_bytes
from .speculative import PreparedRound
from .vision import (
    FEATURES,
    PATCH_CAPACITIES,
    SECOND_CHUNK,
    VISION_CHUNK,
    PreparedVision,
    VisionInputs,
    VisionScratch,
)
from .vision_state import PreparedVisionGeneration
from .weights import ModelWeights, prefer_online_mxfp8
from ignition.preparation.bootstrap import BasePreparationConfig


def _apply_graph_instantiation_flags(graphs, *, stream_overlap: bool) -> None:
    """Preserve per-node stream priority attributes when Helios instantiates exported graphs."""
    if not stream_overlap:
        return
    for graph in graphs.values():
        if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
            graph._flare_instantiation_flags = 9


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    prompt_logprobs: bool = False
    image_concurrency: int | None = None
    devices: tuple[int, ...] = tuple(range(8))
    context: int = 1048576
    mtp: bool = True
    speculative_widths: tuple[int, ...] = (1, 2, 3, 4)
    stream_overlap: bool = True
    expert_scale_compression: str | None = None

    def __post_init__(self):
        if self.mtp_only and (not self.mtp
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        from ignition.components.capacity import image_capacity

        object.__setattr__(self, "image_concurrency", image_capacity(self.max_active, self.image_concurrency))
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("Step-5 expert scale compression must be None or 'csf'")
        if len(self.devices) not in (4, 8, 16) or len(set(self.devices)) != len(self.devices) or any(d < 0 for d in self.devices):
            raise ValueError("Step-5 preparation requires four, eight, or sixteen distinct GPUs")
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("Step-5 context must be 128-aligned in [128,1048576]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("Step-5 prefill chunk must be 128-aligned and fit the context")
        speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
        if max(self.speculative_widths) > 4:
            raise ValueError("Step-5 MTP supports at most three draft tokens")
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared catalog")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


    @property
    def speculative_shapes(self):
        return (speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
                if self.mtp else ())

    @property
    def completion_token_capacity(self):
        return max((width for _, width in self.speculative_shapes), default=1)


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        headers = [s.header_sha256 for s in manifest.shards]
    weights = ModelWeights.load(manifest, device, shard=shard, progress=progress, mtp=config.mtp,
        expert_scale_compression=config.expert_scale_compression, core_storage=core_storage)
    del manifest
    release_unused()
    torch.cuda.empty_cache()
    if progress is not None and rank == 0:
        progress(f"after weights: {torch.cuda.memory_allocated(device) >> 20} MiB torch_alloc, "
                 f"{torch.cuda.memory_reserved(device) >> 20} MiB torch_reserved, "
                 f"{weights.allocated_bytes >> 20} MiB weights, "
                 f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
    layout = continuation_layout(weights.config, shard, mtp=config.mtp)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold one complete Step-5 continuation")
    slots, blocks = request_capacity(config.max_active), config.context // PAGE_TOKENS
    shapes = config.speculative_shapes
    decode_tokens = max((b * w for b, w in shapes), default=slots)
    draft_tokens = max((b * (weights.config.text["num_nextn_predict_layers"] + w) for b, w in shapes), default=slots)
    tokens = max(config.prefill_chunk_size, decode_tokens)
    state_rows, pages = slots + snapshots, config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(weights.config, shard, state_rows + 1, pages, device, mtp=config.mtp,
            storage=core_storage, maximum_pages=total_memory // page_bytes(weights.config, shard),
            maximum_rows=total_memory // layout.row_bytes, backed_slots=min(state_rows + 1, 1 + slots))
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        coordinator = CollectivePreparation(group)
        collective = create_all_reduce_runtime(group, device, max_tokens=max(decode_tokens, draft_tokens),
            hidden_size=weights.config.hidden, element_bytes=4, ipc=core_storage.peer_storage)
        dma_bytes = max(
            tokens * weights.config.hidden * 4,
            min(PATCH_CAPACITIES[-1], VISION_CHUNK) * 1536 * 2,
            min(PATCH_CAPACITIES[-1] // 16, SECOND_CHUNK) * 6144 * 2,
        )
        prefill_collective = vision_collective = create_dma_all_reduce_runtime(
            group, device, max_tokens=dma_bytes // 4, hidden_size=1, element_bytes=4,
            ipc=core_storage.peer_storage)
        vocabulary_collective = create_all_gather_runtime(group, device, max_rows=decode_tokens,
            columns=weights.config.vocabulary_partition(shard)[2] * shard.world_size, ipc=core_storage.peer_storage)
        embedding_collective = create_all_gather_runtime(group, device, max_rows=tokens,
            columns=weights.config.hidden, ipc=core_storage.peer_storage)
        identity = hashlib.sha256(json.dumps({"config": weights.config.text, "vision": weights.config.vision,
            "quantization": weights.config.quantization, "headers": headers, "world_size": shard.world_size,
            "online_mxfp8": prefer_online_mxfp8(device, shard.world_size),
            "vision_chunk": VISION_CHUNK, "second_chunk": SECOND_CHUNK,
            "dma_pieces": os.environ.get("B12X_PCIE_DMA_PIECES", "1"),
            "contract": "step5.graph-inputs.v3"}, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=identity, workload_schema="step5",
            numerical_policy="default", coordinator=coordinator, headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage)
        session.__enter__()
        register_benchmark_state(session, pool.reserved_backing, storage=pool.reserved_backing,
                                 restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
        feature_pool = core_storage.scratch_pool()
        # Uploads and published image features are unused by tuning fixtures.
        # Keep addresses while releasing their physical backing during tuning.
        with feature_pool:
            vision_inputs = VisionInputs.allocate(device)
            vision_state = VisionState(inputs, vision_prefill, requests, image_slots=config.image_concurrency,
                                       image_token=128001, features=FEATURES,
                                       hidden=weights.config.hidden // shard.world_size)
        buffers = dict(inputs.buffers(), **vision_inputs.buffers(), **vision_prefill.buffers(), **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity, request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame, submission_sequence=sequence, **completion.buffers())
        collectives = {"runtime": collective, "embedding_runtime": embedding_collective,
                           "vocabulary_runtime": vocabulary_collective, "coordinator": coordinator}
        spec_rng = spec_offset = spec_generation = None
        if config.mtp:
            spec_rng = SpeculativeRngState.allocate(device, capacity=slots)
            spec_offset = torch.zeros(slots, dtype=torch.int64, device=device)
            spec_generation = torch.zeros(slots, dtype=torch.int64, device=device)
    scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group,
        ipc=core_storage.peer_storage, runtime=collective, coordinator=coordinator)
    # Keep disposable declaration storage separate from persistent serving buffers
    # so transient pool segments return cleanly to CUDA before tuning and capture.
    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient())
    # Preparation examples share one byte-aliased role pool (disjoint per operator)
    # and are fully released before capture once every forward has entered functional mode.
    examples = {}
    a0 = weights.config.attention(0)
    _, groups0 = a0.local(shard)
    vision_chunk = min(PATCH_CAPACITIES[-1], VISION_CHUNK)
    max_a = max(
        min(PATCH_CAPACITIES[-1] // 4, 4096) * 1536 * 9 * 2,
        vision_chunk * 1536 * 2,
        config.prefill_chunk_size * groups0 * (weights.config.sparse["topk"] + 1) * 8 * 4,
    )
    max_b = max(vision_chunk * 1536 * 2, config.prefill_chunk_size * weights.config.hidden * 4)
    max_c = max(config.prefill_chunk_size * weights.config.hidden * 4, PATCH_CAPACITIES[-1] * (16 // shard.world_size) * 96 * 2)
    max_d = max(config.prefill_chunk_size * weights.config.hidden * 2, PATCH_CAPACITIES[-1] * (16 // shard.world_size) * 96 * 2)
    max_e = config.prefill_chunk_size * weights.config.hidden * 2
    max_f = max(PATCH_CAPACITIES[-1] * (16 // shard.world_size) * 96 * 2, config.prefill_chunk_size * a0.local(shard)[0] * a0.dimension * 2)
    for role, nbytes in (("a", max_a), ("b", max_b), ("c", max_c), ("d", max_d), ("e", max_e), ("f", max_f)):
        examples[("bytes", role, device)] = torch.zeros(nbytes, dtype=torch.uint8, device=device)
    vision_storage = VisionScratch.allocate(PATCH_CAPACITIES[-1], shard, device, examples=examples)
    prefill_storage = Scratch.allocate(weights.config, shard, config.prefill_chunk_size, 1, config.context,
                                       device, examples=examples)
    decode_storage = Scratch.allocate(weights.config, shard, decode_tokens, decode_tokens, config.context,
                                      device, examples=examples)
    draft_storage = (Scratch.allocate(weights.config, shard, draft_tokens, draft_tokens, config.context,
                                     device, examples=examples) if config.mtp else None)
    joined_nbytes = max(tokens, draft_tokens) * 2 * weights.config.hidden * 2
    joined_pool = (examples[("bytes", "a", device)][:joined_nbytes].view(torch.bfloat16)
                   .view(max(tokens, draft_tokens), 2 * weights.config.hidden) if config.mtp else None)
    speculation = None
    if config.mtp:
        speculation = SimpleNamespace(weights=weights, pool=pool, inputs=inputs, requests=requests, scratch=decode_storage,
            draft_scratch=draft_storage,
            session=session, workspace=arena, collectives=collectives, overlap=config.stream_overlap,
            completion=completion, frame=frame, sequence=sequence, rng=spec_rng,
            offset=spec_offset, generation=spec_generation)
    forwards, signatures, metadata = {}, {}, {}
    prefills, batches = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    modes = serving_modes(config.mtp, config.mtp_only)
    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, tokens, fields, enabled=None):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, sizes in prefill_modes(prefills, () if enabled else reversed(batches), scoring):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    name = f"{kind}{capacity}" + (suffix if mode == "prefill" else "")
                    m = metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                    scratch = (prefill_storage if mode == "prefill" else decode_storage).rows(capacity, rows)
                    execution_collectives = dict(collectives, runtime=prefill_collective if mode == "prefill" else collective)
                    decoder = PreparedDecoder(mode_weights, scratch, m, pool, mode=mode,
                        scoring=scoring if kind == "scored_prefill" else None, vision=vision_state,
                        session=session, name=name, workspace=arena, overlap=config.stream_overlap, **execution_collectives)
                    batch = PreparedBatch(inputs, requests, m, mode=mode, shard=shard, pool=pool,
                        validate_prefill=vision_state.validate_prefill if mode == "prefill" else None)
                    context = partial(PreparedFeedback, scratch=scratch, vision=vision_state,
                                      joined_pool=joined_pool, flush_runtime=collective, **execution_collectives)
                    forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                        coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                        context_factory=context if enabled else None)
                    add(name, forward, kind, rows, capacity if mode == "prefill" else 1,
                        (*forward_inputs, *(vision_prefill.buffers() if mode == "prefill" else ())), enabled)
        if speculation is not None:
            for batch, width in shapes:
                name = f"speculative{batch}x{width}"
                forward = PreparedRound(speculation, batch, width, name, joined_pool=joined_pool)
                forward.prepare()
                add(name, forward, "speculative", batch, width, forward_inputs, True)
        for capacity in reversed(PATCH_CAPACITIES):
            name = f"vision{capacity}"
            encoder = PreparedVision(weights.vision, vision_storage.rows(capacity), vision_inputs, runtime=vision_collective,
                coordinator=coordinator, session=session, workspace=arena, name=name)
            add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in reversed(batches):
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence, rows=capacity,
                    runtime=collective, vocabulary_runtime=vocabulary_collective, coordinator=coordinator,
                    session=session, name=name)
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name, capacity=capacity,
                        admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled)
    feature_pool_materialized = True

    def _materialize_feature_pool():
        nonlocal feature_pool_materialized
        if not feature_pool_materialized:
            feature_pool.materialize()
            vision_inputs.vision_slot.fill_(-1)
            vision_state.generation.zero_()
            vision_state.count.zero_()
            feature_pool_materialized = True

    def materialize():
        _materialize_feature_pool()
        pool.clear_for_preparation()

    transient.close()
    feature_pool.release_backing()
    feature_pool_materialized = False
    release_unused()
    gc.collect()
    torch.cuda.empty_cache()
    if progress is not None and rank == 0:
        ex_mib = sum(t.nbytes for t in examples.values()) >> 20
        progress(f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB torch_alloc, "
                 f"{torch.cuda.memory_reserved(device) >> 20} MiB torch_reserved, "
                 f"{ex_mib} MiB examples, "
                 f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
    try:
        with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
            tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        if speculation is not None:
            speculation.scratch = speculation.draft_scratch = None
        metadata.clear()
        vision_storage = prefill_storage = decode_storage = draft_storage = joined_pool = scratch = m = None
        examples.clear()
        arena.release_preparation()
        release_unused()
        gc.collect()
        torch.cuda.empty_cache()
        vision_names = tuple(f"vision{capacity}" for capacity in reversed(PATCH_CAPACITIES))
        catalog = {name: forwards[name] for name in (*vision_names, *(name for name in forwards if name not in vision_names))}
        graphs, compiled = capture_forwards(catalog, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=collective, coordinator=coordinator, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs, materialize=materialize,
            warmup_storage=core_storage, compile_kinds=("prefill", "scored_prefill", "decode", "resume", "speculative", "vision"))
        _apply_graph_instantiation_flags(graphs, stream_overlap=config.stream_overlap)
    finally:
        _materialize_feature_pool()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()
    from .frontend import runtime_assets
    assets = runtime_assets(snapshot)
    frontend = prepare_frontend(snapshot, eos_token_ids=weights.config.text["eos_token_id"])
    frontend["image"] = {"step": {}}
    server_config = {"identity": identity, "model_id": snapshot.name, "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size, "pages": pages, "state_rows": state_rows, "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS, "frontend": frontend, "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool, image_slots=config.image_concurrency, vocabulary=vocabulary, mtp=config.mtp)}
    if config.mtp:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_fixed_width=config.speculative_fixed_width,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity))
    free, total = torch.cuda.mem_get_info(device)
    memory = {"rank": rank, "world_size": shard.world_size, "device": config.devices[rank], "weights_bytes": weights.allocated_bytes,
        "expert_scale_compression": config.expert_scale_compression,
        "mapped_host_bytes": 0, "offloaded_bytes": 0, "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "pages": pages, "page_bytes": page_bytes(weights.config, shard), "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * page_bytes(weights.config, shard), "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": arena.nbytes, "graphs": len(graphs),
        "graph_buffer_bytes": 0, "private_buffer_bytes": 0,
        "kv_dtype": "float8_e4m3fn",
        "prefill_capacities": prefills, "free_device_bytes": free, "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes, "tuning": tuning, "compiled_decoder": config.compile_decoder,
        "speculative_shapes": shapes,
        "speculative_token_capacity": server_config.get("speculative_token_capacity", 0)}
    if scoring is not None:
        memory.update(scoring.memory_report())
    channels = (collective, prefill_collective, vocabulary_collective, embedding_collective)
    disposable = [arena.tensor, vision_state.arena, weights.scale_scratch]
    return PreparedModel(rebuild_weights=declare_weights(weights, components=('embedding', 'norm', 'head', 'draft', 'vision')), device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges(disposable), *completion.zero_ranges()),
        resources=(scoring, weights, pool, requests, inputs, admission, commands, arena, forwards,
                   compiled, stream, graph_pool, session, coordinator, *channels,
                   vision_inputs, vision_prefill, vision_state, feature_pool, speculation),
        close_resources=(*channels, *((scoring,) if scoring is not None else ())))
