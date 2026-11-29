# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare DeepSeek text weights, file-backed Engram tables, and native graph catalogs."""

import contextlib
import gc
import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
)

from ignition.components.capacity import (
    speculative_token_capacity, batch_capacities, prefill_capacities,
    request_capacity, serving_modes,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from .contract import prepare as prepare_contract, PATCH_CAPACITIES, INPUT_VOCABULARY
from hyperflare_recipes.components.deepseek_vision import (PreparedVision, VisionInputs, VisionScratch,
    PrefillVisionInputs, PreparedVisionGeneration, VisionState)
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import (CollectivePreparation, create_all_gather_runtime,
    create_all_reduce_runtime, create_dma_all_reduce_runtime, create_result_broadcast_runtime, create_roce_runtime)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import virtual_device_memory, release_unused
from ignition.preparation.frontend import PromptEncoder, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.progress import phase

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.runtime_overlay import (
    DEFAULT_POOL_VECTORS,
    OVERLAY_SLOT_PARAMETER,
    RuntimeOverlayState,
)
from hyperflare_recipes.components.sm89 import is_sm89
from .recipe import RECIPE
from .attention import INDEXER_QUERY_ROWS
from .decoder import PreparedDecoder, Scratch, DraftScratch
from hyperflare_recipes.components.dspark import PreparedContext, PreparedMarkov
from .dspark import PreparedDraft
from .engram import Tables
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from .pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
from hyperflare_recipes.components.paged_resume import PreparedResume
from .weights import ModelWeights
from ignition.preparation.bootstrap import BasePreparationConfig


_CONTEXT = partial(PreparedContext, compact_prefill=True)


def _context_gather_runtime(config, group, device, *, coordinator, core_storage, collective=None):
    """Allocate a BF16 column-gather channel for output-sharded ``mtp.0.main_proj``."""
    world = len(config.devices)
    if not config.dspark or world < 2 or 5120 % (world * 64) != 0:
        return None
    if coordinator.spans_hosts:
        return collective
    return create_all_gather_runtime(
        group, device, max_rows=max(128, config.decode_tokens), columns=5120,
        ipc=core_storage.peer_storage)


def _apply_graph_instantiation_flags(graphs, *, stream_overlap: bool) -> None:
    """Preserve per-node stream priority attributes when Helios instantiates exported graphs.

    CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH (1)
    | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY (8) = 9.
    """
    if not stream_overlap:
        return
    for graph in graphs.values():
        if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
            graph._flare_instantiation_flags = 9


def _prepare_draft(*args, draft_vocabulary_runtime, vocabulary_runtime=None, **kwargs):
    # Fixed-width PCIe channels distinguish FP32 target words from BF16 proposals.
    runtime = vocabulary_runtime if draft_vocabulary_runtime is None else draft_vocabulary_runtime
    return PreparedDraft(*args, vocabulary_runtime=runtime, **kwargs)


def _forward_factories(mla_compute_mode, *, vision,
                       draft_vocabulary_runtime=None, kv_runtime=None, embedding_runtime=None,
                       examples=None, row_shard_prefill=False, row_shard_attention=False,
                       overlay_state=None):
    """Bind attention arithmetic and the proposal head's BF16 gather channel."""
    return (partial(PreparedDecoder, vision=vision, mla_compute_mode=mla_compute_mode,
                    kv_runtime=kv_runtime, embedding_runtime=embedding_runtime, examples=examples,
                    row_shard_prefill=row_shard_prefill, row_shard_attention=row_shard_attention,
                    overlay_state=overlay_state),
            partial(_prepare_draft, draft_vocabulary_runtime=draft_vocabulary_runtime,
                    embedding_runtime=embedding_runtime, mla_compute_mode=mla_compute_mode,
                    examples=examples))


def _can_race_contextual_plans(config, signatures, device):
    if not config.joint_tuning:
        return False
    if config.autotune_effort == "off":
        raise ValueError("--joint-tuning requires --autotune-effort default or audit")
    from b12x.quantization import mla_norm_mxfp8

    if not mla_norm_mxfp8.is_supported(device):
        raise ValueError("--joint-tuning requires fused MXFP8 query normalization on the selected device")
    if not any(signature.kind in ("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative")
               for signature in signatures.values()):
        raise ValueError("--joint-tuning requires prepared text graphs")
    return True


def parse_copy_verify_shapes(spec) -> tuple[tuple[int, int], ...]:
    """Parse comma-separated ``BxW`` wide copy-verify shapes (e.g. ``1x16,1x24,2x16,4x16``)."""
    if spec is None:
        return ()
    if isinstance(spec, (tuple, list)):
        shapes = tuple(tuple(shape) for shape in spec)
        if any(len(shape) != 2 or any(type(v) is not int or v < 1 for v in shape) for shape in shapes):
            raise ValueError("copy_verify_shapes must be a tuple of distinct (batch, width) integer pairs")
        if len(set(shapes)) != len(shapes):
            raise ValueError("copy_verify_shapes must be a tuple of distinct (batch, width) integer pairs")
        return shapes
    if not isinstance(spec, str):
        raise ValueError("copy_verify_shapes must be a string or tuple of (batch, width) pairs")
    text = spec.strip()
    if not text or text.lower() in ("off", "none"):
        return ()
    parsed = []
    for raw in text.split(","):
        token = raw.strip().lower()
        if not token:
            raise ValueError(f"empty entry in copy_verify_shapes: {spec!r}")
        parts = token.split("x")
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            raise ValueError(f"invalid copy_verify_shapes entry {raw!r}; expected BxW such as 1x16,1x24,2x16,4x16")
        batch, width = int(parts[0]), int(parts[1])
        if batch < 1 or width < 2:
            raise ValueError(f"invalid copy_verify_shapes entry {raw!r}; batch >= 1 and width >= 2 required")
        parsed.append((batch, width))
    shapes = tuple(parsed)
    if len(set(shapes)) != len(shapes):
        raise ValueError("copy_verify_shapes must be a tuple of distinct (batch, width) integer pairs")
    return shapes


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    prompt_logprobs: bool = False
    image_concurrency: int | None = None
    joint_tuning: bool = False
    devices: tuple[int, ...] = (0, 1, 2, 3)
    # Device ordinals are host-local when each rank runs on its own Spark.
    hosts: tuple[str, ...] | None = None
    roce_ring: bool = False
    roce_chain: bool = False
    context: int = 1048576
    max_active: int = 32
    minimum_pages: int = 8
    # An explicit cache capacity makes memory comparisons independent of automatic sizing.
    kv_pages: int | None = None
    dspark: bool = True
    draft_head_quantization: str | None = None
    markov_head_quantization: str | None = None
    vocabulary_parallel_sampling: bool = False
    speculative_token_capacity: int | None = 128
    speculative_graph_budget: int = 64
    # Overlap shared and routed experts within each eligible text graph.
    stream_overlap: bool = True
    expert_scale_compression: str | None = None
    mla_compute_mode: str = "auto"
    row_shard_prefill: bool = False
    row_shard_attention: bool = False
    packed_verification: bool | None = None
    draft_prefix_selection: str | None = None
    speculation_reference_graphs: bool = False
    copy_verify_shapes: tuple[tuple[int, int], ...] = ()
    max_overlays: int = 0
    overlay_pool_vectors: int = DEFAULT_POOL_VECTORS

    def __post_init__(self):
        if self.mtp_only and (not self.dspark
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.speculative_widths and max(self.speculative_widths) > 8:
            raise ValueError("DeepSeek V4.1 draft model supports at most seven draft tokens")
        from ignition.components.capacity import image_capacity
        from hyperflare_recipes.components.compressed_mla import validate_mla_compute_mode

        validate_mla_compute_mode(self.mla_compute_mode)
        from ignition.declaration import Speculation
        Speculation(self.draft_tokens, draft_head_quantization=self.draft_head_quantization,
                    markov_head_quantization=self.markov_head_quantization,
                    vocabulary_parallel_sampling=self.vocabulary_parallel_sampling)
        self.speculative_shapes
        self.packed_speculative_shapes
        drafting = self.dspark and self.draft_tokens > 0
        for name in ("packed_verification",):
            value = getattr(self, name)
            if value is None:
                object.__setattr__(self, name, drafting)
            elif type(value) is not bool:
                raise TypeError(f"{name} must be a boolean")
        if self.draft_prefix_selection is None:
            object.__setattr__(self, "draft_prefix_selection", "gpu" if drafting else "cpu")
        if self.draft_prefix_selection not in ("cpu", "gpu"):
            raise ValueError("draft prefix selection must be cpu or gpu")
        if drafting:
            if not self.packed_verification or self.draft_prefix_selection != "gpu":
                raise ValueError("DeepSeek V4.1 DSpark requires packed GPU draft prefix selection")
            if self.speculative_fixed_width is not None or self.speculation_reference_graphs:
                raise ValueError("DeepSeek V4.1 DSpark requires adaptive packed GPU rounds")
        elif self.packed_verification or self.draft_prefix_selection != "cpu" or self.speculation_reference_graphs:
            raise ValueError("packed GPU speculation requires positive DSpark draft depth")
        object.__setattr__(self, "image_concurrency", image_capacity(self.max_active, self.image_concurrency))
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("DeepSeek V4.1 expert scale compression must be None or 'csf'")
        if type(self.stream_overlap) is not bool:
            raise TypeError("stream_overlap must be a boolean")
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise ValueError("row_shard_attention requires row_shard_prefill")
        if type(self.max_overlays) is not int or not 0 <= self.max_overlays <= 16:
            raise ValueError("max_overlays must be an integer in [0, 16]")
        if type(self.overlay_pool_vectors) is not int or not 1 <= self.overlay_pool_vectors <= 4096:
            raise ValueError("overlay_pool_vectors must be an integer in [1, 4096]")
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if (not isinstance(self.devices, tuple) or len(self.devices) not in (3, 4, 6, 8)
                or len(set(placements)) != len(self.devices)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or any(type(d) is not int or d < 0 for d in self.devices)):
            raise ValueError("DeepSeek V4.1 Flash preparation requires three, four, six, or eight distinct GPUs")
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("DeepSeek context must be 128-aligned in [128,1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        request_capacity(self.max_active)
        self.speculative_shapes
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared widths")
        if (not isinstance(self.copy_verify_shapes, tuple)
                or any(not isinstance(shape, tuple) or len(shape) != 2
                       or any(type(v) is not int for v in shape)
                       for shape in self.copy_verify_shapes)
                or len(set(self.copy_verify_shapes)) != len(self.copy_verify_shapes)):
            raise ValueError("copy_verify_shapes must be a tuple of distinct (batch, width) integer pairs")
        if self.copy_verify_shapes:
            if not drafting:
                raise ValueError("wide copy-verify shapes require enabled DSpark speculation")
            allowed_batches = set(batch_capacities(self.max_active))
            base_width = max(self.speculative_widths)
            max_width = max(width for _, width in self.copy_verify_shapes)
            token_cap = speculative_token_capacity(
                self.max_active, max(base_width, max_width), self.speculative_token_capacity)
            for batch, width in self.copy_verify_shapes:
                if batch not in allowed_batches:
                    raise ValueError(f"copy_verify_shapes batch {batch} exceeds prepared batch capacities")
                if not base_width < width <= 64:
                    raise ValueError("copy_verify_shapes width must exceed base MTP width and stay within 64")
                if batch * width > token_cap:
                    raise ValueError("copy_verify_shapes batch * width exceeds speculative_token_capacity")
        if self.minimum_pages <= 0 or self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("page and snapshot budgets must be positive and headroom nonnegative")
        if self.kv_pages is not None and (type(self.kv_pages) is not int or self.kv_pages < self.minimum_pages):
            raise ValueError("kv_pages must cover the minimum page capacity")

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self):
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self):
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def speculative_shapes(self):
        from ignition.components.capacity import speculative_shapes

        return tuple((batch, width) for batch, width in
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if width == 1) if self.dspark else ()

    @property
    def packed_speculative_shapes(self):
        from ignition.components.capacity import packed_speculative_shapes

        return packed_speculative_shapes(self.max_active, max(self.speculative_widths),
            self.speculative_token_capacity, self.speculative_graph_budget) if self.draft_tokens else ()

    @property
    def decode_tokens(self):
        return max(
            self.request_capacity,
            max((tokens for _, tokens in self.packed_speculative_shapes), default=0),
            max((batch * width for batch, width in self.copy_verify_shapes), default=0),
        )

    @property
    def draft_tokens(self):
        return max(self.speculative_widths) - 1 if self.dspark else 0

    @property
    def max_copy_drafts(self):
        return max((width - 1 for _, width in self.copy_verify_shapes), default=0)

    @property
    def all_speculative_widths(self):
        if not self.dspark:
            return ()
        return tuple(sorted({*self.speculative_widths, *(width for _, width in self.copy_verify_shapes)}))

    @property
    def all_reduce_tokens(self):
        return max(self.decode_tokens, self.request_capacity * self.draft_tokens,
                   *(capacity for capacity in self.prefill_capacities if capacity < 512))

    @property
    def pcie_all_reduce_tokens(self):
        # Cover [5 * decode_tokens, 5120] BF16 Engram reductions in one PCIe all-reduce.
        return max(self.all_reduce_tokens, 5 * self.decode_tokens)

    @property
    def completion_token_capacity(self):
        return max(self.all_speculative_widths) if self.dspark else 1


def _prepare_speculation_catalog(config, speculation, *, add, buffers,
                                 forward_inputs, host_allocate, device, prefix_limits=None):
    if speculation is None:
        return None
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    confidence = None
    if config.draft_tokens:
        from ignition.components.capacity import proposal_shapes
        from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound

        slots = config.request_capacity
        confidence = host_allocate("proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
        buffers["proposal_confidence"] = confidence.device_view
        if prefix_limits is None:
            prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)
        buffers["speculative_prefix_limits"] = prefix_limits
        if hasattr(speculation, "buffers"):
            buffers.update(speculation.buffers())
        packed_inputs = tuple(field for field in forward_inputs if field != "query_lengths")
        packed_inputs += (
            "speculative_prefix_limits",
            "copy_token_ids",
            "copy_token_count",
            "copy_expected_consumed",
            "copy_generation",
        )
        packed_batches = {batch for batch, _ in config.packed_speculative_shapes}
        proposals = {}
        for batch, depth in sorted(proposal_shapes(config.max_active, config.draft_tokens), reverse=True):
            if batch not in packed_batches:
                continue
            name = f"proposal{batch}x{depth + 1}"
            source = PreparedParallelDraftRound(speculation, batch, depth + 1, name,
                proposal_only=True)
            source.prepare()
            proposals[batch] = source
    for batch, _ in reversed(config.speculative_shapes):
        name = f"speculative{batch}x1"
        forward = PreparedParallelDraftRound(speculation, batch, 1, name)
        forward.prepare()
        add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
    for batch, packed_tokens in sorted(config.packed_speculative_shapes,
            key=lambda shape: (shape[1], shape[0]), reverse=True):
        logical_width = max(config.speculative_widths)
        target_name = f"verification{batch}x{logical_width}-tokens{packed_tokens}"
        target = PreparedParallelDraftRound(speculation, batch, logical_width, target_name,
            generate_proposals=False, target_token_capacity=packed_tokens)
        target.prepare()
        name = f"packed-speculative{batch}x{logical_width}-drafts{config.draft_tokens}-tokens{packed_tokens}"
        forward = PreparedPackedSpeculativeRound(proposals[batch], target, prefix_limits, confidence.device_view,
            name=name)
        add(name, forward, "speculative", batch, logical_width, packed_inputs,
            enabled=True, packed_tokens=packed_tokens, draft_tokens=config.draft_tokens)
    if config.copy_verify_shapes:
        from hyperflare_recipes.components.parallel_draft import PreparedCopyOnlySpeculativeRound

        if hasattr(speculation, "buffers"):
            buffers.update(speculation.buffers())
        copy_inputs = (
            *forward_inputs,
            "copy_token_ids",
            "copy_token_count",
            "copy_expected_consumed",
            "copy_generation",
        )
        for batch, width in sorted(
            config.copy_verify_shapes,
            key=lambda shape: (shape[0] * shape[1], shape[0], shape[1]),
            reverse=True,
        ):
            packed_tokens = batch * width
            target_name = f"copy-verification{batch}x{width}"
            target = PreparedParallelDraftRound(speculation, batch, width, target_name,
                generate_proposals=False, target_token_capacity=packed_tokens)
            target.prepare()
            name = f"copy-speculative{batch}x{width}"
            forward = PreparedCopyOnlySpeculativeRound(target, name=name)
            add(name, forward, "speculative", batch, width, copy_inputs,
                enabled=True, packed_tokens=packed_tokens, draft_tokens=width - 1, draft_source=2)
    return confidence


def _collective_runtimes(config, group, device, *, coordinator, core_storage, verification_samples):
    """Share one RoCE channel across ordered graph collectives on separate hosts."""
    tokens = max(config.prefill_chunk_size, config.decode_tokens, config.request_capacity * config.draft_tokens)
    sample_rows = max(verification_samples, config.request_capacity * config.draft_tokens)
    layouts = ()
    if config.dspark:
        from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        batch = max(config.batch_capacities)
        layouts = (SpeculativeAcceptance.broadcast_layout(batch, max(config.speculative_widths)),)
        if config.copy_verify_shapes:
            for copy_batch, copy_width in sorted(config.copy_verify_shapes):
                layouts += (SpeculativeAcceptance.broadcast_layout(copy_batch, copy_width),)
        if config.draft_tokens:
            layouts += (PreparedDraftBlockBroadcast.broadcast_layout(batch, config.draft_tokens),)
    if coordinator.spans_hosts:
        from ignition.components.collectives import packed_broadcast_layout

        # Vocabulary partitions and packed sampling results use the same serial gather channel.
        result_bytes = max((packed_broadcast_layout(layout.values())[1] for layout in layouts), default=0)
        _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
        context_gather_bytes = (
            max(128, config.decode_tokens) * (5120 // len(config.devices)) * 2
            if config.dspark and 5120 % (len(config.devices) * 64) == 0 else 0
        )
        gather_bytes = max(sample_rows * local_vocab * 4,
                           context_gather_bytes,
                           (result_bytes + 15) // 16 * 16)
        decode_tokens = config.all_reduce_tokens
        runtime = create_roce_runtime(group, device, max_tokens=decode_tokens, pipe_tokens=tokens,
            hidden_size=5120, gather_bytes=gather_bytes, ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage)
        return runtime, runtime, runtime, runtime if layouts else None, runtime if config.dspark else None
    ipc = core_storage.peer_storage
    collective = create_all_reduce_runtime(group, device, max_tokens=config.pcie_all_reduce_tokens, hidden_size=5120, ipc=ipc)
    dma_tokens = ((config.prefill_chunk_size * 6 + 4) // 5 + 63) // 64 * 64
    prefill = create_dma_all_reduce_runtime(group, device,
        max_tokens=dma_tokens, hidden_size=5120, ipc=ipc)
    _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
    # Under vocabulary-parallel sampling, speculative verification and draft proposals stay
    # rank-local via sampling/logprob collectives. Only resume, terminal prefill, and non-MTP
    # decode gather full logits, requiring at most request_capacity rows, and draft_vocabulary
    # has no callers.
    vocab_rows = min(sample_rows, config.request_capacity) if config.vocabulary_parallel_sampling else sample_rows
    vocabulary = create_all_gather_runtime(group, device, max_rows=vocab_rows,
        columns=local_vocab * len(config.devices) * 2, ipc=ipc)
    draft_vocabulary = (create_all_gather_runtime(group, device, max_rows=sample_rows,
        columns=local_vocab * len(config.devices), ipc=ipc)
        if config.dspark and not config.vocabulary_parallel_sampling else None)
    result = create_result_broadcast_runtime(group, device, layouts=layouts, ipc=ipc) if layouts else None
    return collective, prefill, vocabulary, result, draft_vocabulary


def _embedding_gather_runtime(config, group, device, *, coordinator, core_storage, collective, sharded_embedding):
    """Allocate a column all-gather channel when token embeddings are sharded across ranks."""
    if not sharded_embedding or len(config.devices) < 2:
        return None
    if coordinator.spans_hosts:
        return collective
    max_tokens = max(config.prefill_chunk_size, config.decode_tokens, config.request_capacity * config.draft_tokens)
    embed_rows = max(min(max_tokens, 512), config.decode_tokens)
    return create_all_gather_runtime(
        group, device, max_rows=embed_rows, columns=5120, ipc=core_storage.peer_storage)


def _kv_gather_runtime(config, group, device, *, coordinator, core_storage):
    """Allocate a peer-to-peer KV gather channel for single-host row-sharded attention.

    Sizes batch rows to 5x the per-rank shard rows with 512 columns per rank so one
    DcpAllToAll channel covers both full layers ([st, 512]) and mla_wo layers
    ([st, 2560] viewed as [5*st, 512]) without extra IPC handles.
    """
    world = len(config.devices)
    if (coordinator.spans_hosts
            or not config.row_shard_attention
            or world < 2
            or config.prefill_chunk_size < 256 * world):
        return None
    from b12x.comm.pcie.pcie_dcp_a2a import (
        DCP_A2A_REQUIRED_SMS, SUPPORTED_WORLD_SIZES as _DCP_WORLD_SIZES,
    )

    max_kv_shard_rows = config.prefill_chunk_size // (2 * world)
    if (world not in _DCP_WORLD_SIZES
            or max_kv_shard_rows <= 0
            or torch.cuda.get_device_properties(device).multi_processor_count < DCP_A2A_REQUIRED_SMS):
        return None
    return create_all_gather_runtime(
        group, device, max_rows=5 * max_kv_shard_rows,
        columns=512 * world, ipc=core_storage.peer_storage)


def _prefill_graph_collectives(mode, capacity, *, collective, prefill_collective,
                               world_size, sm89, spans_hosts):
    """Select AllReduce runtimes for a prefill/decode graph and its decoder suffix.

    On single-host SM89 TP8, PCIeAllReduce's hierarchical 4x2 path tops out at 640 KiB
    while a 128-token BF16 hidden payload is 1.25 MiB (128 * 5120 * 2 B). Routing
    128/256-token prefills or the 128-token terminal_prefill decoder suffix through
    ``collective`` falls into slow flat TwoShotBf16 (~1.25-1.8 ms/call vs ~100 us on
    DmaAllReduce) and causes linear C4-C32 short-prompt TTFT blowup. Route all
    single-host SM89 TP8 prefill graphs and their decoder suffixes through
    ``prefill_collective``.
    """
    if mode != "prefill":
        return collective, None
    if sm89 and world_size == 8 and not spans_hosts and capacity >= 128:
        return prefill_collective, None
    if capacity >= 512:
        return prefill_collective, collective
    return collective, None


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    metadata_path = manifest.metadata_path
    coordinator = CollectivePreparation(group)
    sm89 = is_sm89(device)
    load_engram_full = (
        shard.world_size > 1
        and shard.world_size < 8
        and not coordinator.spans_hosts
        and max(config.prefill_capacities, default=0) >= 512
    )
    sharded_embedding = shard.world_size == 8 and sm89
    with core_storage.transient():
        weights = ModelWeights.load(manifest, device, shard=shard, progress=progress, dspark=config.dspark,
                                    confidence=config.draft_tokens > 0,
                                    expert_scale_compression=config.expert_scale_compression,
                                    draft_head_quantization=config.draft_head_quantization,
                                    markov_head_quantization=config.markov_head_quantization,
                                    vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
                                    engram_full_projection=load_engram_full,
                                    row_shard_attention=config.row_shard_attention,
                                    sharded_embedding=sharded_embedding)
        release_unused()
    if progress is not None:
        progress("Target head: BF16 checkpoint weights with FP32 accumulation and logits")
    if progress is not None:
        progress(f"Resident model tensors: {weights.allocated_bytes / (1 << 30):.3f} GiB per rank")
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    tables = Tables.prepare(manifest, weights.config, tokens=max(config.prefill_chunk_size, config.decode_tokens),
        device=device, sequence=sequence, frame=frame, host_allocator=core_storage.host_allocate, progress=progress, shard=shard)
    with phase(progress, "Allocate model state and collectives"):
        layout = continuation_layout(weights.config, dspark=config.dspark)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots * (max(config.speculative_widths) if config.dspark else 1)
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = page_bytes(weights.config)
        total_memory = virtual_device_memory(device, group, tuning_replica=config.tuning_replica)
        pool = ContinuationPool.allocate(weights.config, state_rows + 1, pages, device,
            storage=core_storage, maximum_pages=total_memory // bytes_per_page,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots), dspark=config.dspark)
        requests = DeviceRequestState.allocate(device, vocab_size=129280, capacity=slots)
        inputs = BatchInputs.allocate(config.prefill_chunk_size, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=129280, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        verification_samples = max(
            slots * max(config.speculative_widths)
            if config.packed_verification else config.decode_tokens,
            max((batch * width for batch, width in config.copy_verify_shapes), default=0),
        )
        collective, prefill_collective, vocabulary_collective, result_collective, draft_vocabulary_collective = _collective_runtimes(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            verification_samples=verification_samples)
        kv_collective = _kv_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage)
        context_collective = _context_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            collective=collective)
        embedding_collective = _embedding_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            collective=collective, sharded_embedding=sharded_embedding)
        sampling_collective = logprob_collective = None
        if config.vocabulary_parallel_sampling and shard.world_size > 1:
            sampling_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=64 * shard.world_size,
                ipc=core_storage.peer_storage))
            logprob_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=512 * shard.world_size,
                ipc=core_storage.peer_storage))
        tables = replace(tables, readiness_runtime=collective)
        identity_payload = {"config": json.loads((metadata_path / "config.json").read_text()),
            "headers": [s.header_sha256 for s in manifest.shards], "world_size": shard.world_size,
            "contract": "deepseek41.graph-inputs.v1"}
        if config.max_overlays > 0:
            identity_payload["max_overlays"] = config.max_overlays
            identity_payload["overlay_pool_vectors"] = config.overlay_pool_vectors
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=identity,
            workload_schema="deepseek41-text", numerical_policy="default", coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        vision_state = vision_inputs = vision_prefill = vision_max = vision_storage = feature_pool = None
        if weights.vision is not None:
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            # Uploads and published image features are unused by tuning fixtures.
            # Keep addresses while releasing their physical backing during tuning.
            with feature_pool:
                vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
                feature_arena = torch.zeros((config.image_concurrency, 4096,
                    weights.vision["image_start"].numel()), dtype=torch.bfloat16, device=device)
            vision_state = VisionState(weights.vision, inputs, vision_prefill, requests, features=4096,
                token_base=129280, sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)
            vision_storage = {}
        overlay_state = (
            RuntimeOverlayState.allocate(
                max_overlays=config.max_overlays,
                num_layers=len(weights.layers),
                hidden_size=5120,
                request_capacity=slots,
                device=device,
                pool_vectors=config.overlay_pool_vectors,
            )
            if config.max_overlays > 0 else None
        )
        buffers = dict(inputs.buffers(), **tables.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        if overlay_state is not None:
            buffers.update(overlay_state.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        spec_rng = spec_generation = spec_offset = prefix_limits = None
        spec_copy_ids = spec_copy_count = spec_copy_expected = spec_copy_generation = None
        if config.dspark:
            from hyperflare_recipes.components.speculation import SpeculativeRngState

            spec_rng = SpeculativeRngState.allocate(device, capacity=slots)
            spec_generation = torch.zeros_like(requests.generation)
            spec_offset = torch.zeros_like(requests.generation)
            copy_width = max(7, config.draft_tokens, config.max_copy_drafts)
            spec_copy_ids = torch.full((slots, copy_width), -1, dtype=torch.int64, device=device)
            spec_copy_count = torch.zeros(slots, dtype=torch.int32, device=device)
            spec_copy_expected = torch.full((slots,), -1, dtype=torch.int64, device=device)
            spec_copy_generation = torch.zeros(slots, dtype=torch.int64, device=device)
            if config.draft_tokens:
                prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)

    scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group,
        ipc=core_storage.peer_storage, runtime=collective, coordinator=coordinator)

    # Keep disposable declaration storage separate from persistent serving buffers
    # so transient pool segments return cleanly to CUDA before graph capture.
    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient())
    examples = {}
    candidate_tokens = config.prefill_chunk_size
    if (weights.config.decoder_start is not None
            and weights.config.text["candidate_source_layer_id"] >= weights.config.decoder_start):
        candidate_tokens = min(candidate_tokens, 128)
    prefill_storage = Scratch.allocate(config.prefill_chunk_size, 1, shard.world_size, device,
        candidate_tokens=candidate_tokens, examples=examples)
    scored_storage = (Scratch.allocate(config.prefill_chunk_size, 1, shard.world_size, device,
        candidate_tokens=config.prefill_chunk_size, examples=examples)
        if config.prompt_logprobs else None)
    decoder_storage = Scratch.allocate(config.decode_tokens, verification_samples, shard.world_size, device,
        examples=examples)
    decoder_factory, draft_factory = _forward_factories(config.mla_compute_mode,
        vision=vision_state,
        draft_vocabulary_runtime=draft_vocabulary_collective,
        kv_runtime=kv_collective, embedding_runtime=embedding_collective, examples=examples,
        row_shard_prefill=config.row_shard_prefill,
        row_shard_attention=config.row_shard_attention,
        overlay_state=overlay_state)
    context_factory = (
        partial(_CONTEXT, runtime=context_collective, coordinator=coordinator)
        if context_collective is not None else _CONTEXT
    )
    scored_context_factory = (
        partial(PreparedContext, runtime=context_collective, coordinator=coordinator)
        if context_collective is not None else PreparedContext
    )
    forwards, signatures, metadata, scratch = {}, {}, {}, {}
    speculation = None
    if config.dspark:
        from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation

        speculation = SpeculativePreparation(weights, tables, pool, requests, inputs, decoder_storage,
            draft_tokens=config.draft_tokens, copy_draft_tokens=config.max_copy_drafts,
            completion=completion, frame=frame, sequence=sequence,
            session=session, workspace=arena,
            runtime=collective, vocabulary_runtime=vocabulary_collective,
            markov_runtime=None, coordinator=coordinator, result_runtime=result_collective,
            block_proposal_broadcast=True,
            vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
            sampling_runtime=sampling_collective, logprob_runtime=logprob_collective,
            forwards=DSparkForwards(decoder_factory, DraftScratch, context_factory,
                draft_factory, PreparedMarkov),
            examples=examples, rng=spec_rng, generation=spec_generation, offset=spec_offset,
            copy_ids=spec_copy_ids, copy_count=spec_copy_count,
            copy_expected=spec_copy_expected, copy_generation=spec_copy_generation)

    del manifest
    from ignition.preparation import runtime_core_pb2 as _pb2

    modes = serving_modes(config.dspark, config.mtp_only)
    has_terminal_prefill = hasattr(_pb2, "TERMINAL_PREFILL") and weights.config.decoder_start is not None
    terminal_prefill_count = sum(1 for capacity in config.prefill_capacities if capacity > 128) if has_terminal_prefill else 0
    count = (len(modes) * (prefill_graph_count(config.prefill_capacities, scoring)
                           + terminal_prefill_count
                           + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + len(config.packed_speculative_shapes)
             + len(config.copy_verify_shapes)
             + (len(config.batch_capacities) if False in modes else 0))
    count += len(PATCH_CAPACITIES) if vision_state is not None else 0
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None,
                draft_source=1):
            nonlocal catalog_previous
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            source_kwargs = {"draft_source": draft_source} if draft_source != 1 else {}
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                                              packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
                **source_kwargs)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (
            (*inputs.buffers(), "sampling_grammar_mask", OVERLAY_SLOT_PARAMETER)
            if overlay_state is not None else (*inputs.buffers(), "sampling_grammar_mask")
        )
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, scoring):
                for capacity in capacities:
                    variants = (
                        (("prefill", True, False), ("terminal_prefill", False, True))
                        if has_terminal_prefill and kind == "prefill" and capacity > 128
                        else ((kind, False, True),)
                    )
                    for graph_kind, encoder_only, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                        storage = prefill_storage if mode == "prefill" else decoder_storage
                        if graph_kind == "scored_prefill":
                            storage = scored_storage
                        scratch[name] = storage.rows(capacity, rows)
                        graph_runtime, graph_suffix_runtime = _prefill_graph_collectives(
                            mode, capacity,
                            collective=collective,
                            prefill_collective=prefill_collective,
                            world_size=shard.world_size,
                            sm89=sm89,
                            spans_hosts=coordinator.spans_hosts,
                        )
                        decoder = decoder_factory(mode_weights, tables, scratch[name], metadata[name], pool,
                            mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            runtime=graph_runtime,
                            suffix_runtime=graph_suffix_runtime,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator, session=session, name=name, workspace=arena,
                            encoder_only=encoder_only)
                        batch = PreparedBatch(inputs, requests, metadata[name], mode=mode, shard=shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill if vision_state is not None and mode == "prefill" else None,
                            )
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=scored_context_factory if graph_kind == "scored_prefill" else context_factory,
                            sample=sample)
                        fields = (*forward_inputs, "vision_token_indices", "vision_feature_slot") if mode == "prefill" and vision_state is not None else forward_inputs
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)
        confidence = _prepare_speculation_catalog(config, speculation, add=add, buffers=buffers,
            forward_inputs=forward_inputs,
            host_allocate=core_storage.host_allocate, device=device, prefix_limits=prefix_limits)
        if vision_state is not None:
            vision_max = VisionScratch.allocate(max(PATCH_CAPACITIES), device, hidden=5120, examples=examples)
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                vision_storage[capacity] = vision_max.rows(capacity)
                encoder = PreparedVision(weights.vision, vision_storage[capacity], vision_inputs,
                    session=session, workspace=arena, name=name)
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, logits_dtype=torch.float32,
                    workspace=arena)
                resume_fields = (
                    (*row_inputs, "sampling_grammar_mask", OVERLAY_SLOT_PARAMETER)
                    if overlay_state is not None else (*row_inputs, "sampling_grammar_mask")
                )
                add(name, forward, "resume", capacity, 1, resume_fields, enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)
    transient.close()
    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        progress(f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
                 f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
                 f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        progress(f"Graph operand allocation by operation: {catalog_bytes}")

    def _materialize_feature_pool():
        if feature_pool is not None and feature_pool.unbacked:
            feature_pool.materialize()
            if vision_inputs is not None:
                vision_inputs.vision_slot.fill_(-1)

    def materialize():
        _materialize_feature_pool()
        pool.clear_for_preparation()

    if feature_pool is not None:
        feature_pool.release_backing()
    try:
        contextual = None
        if _can_race_contextual_plans(config, signatures, device):
            from .contextual_selection import CatalogContextualSelection

            contextual = CatalogContextualSelection(forwards, signatures,
                coordinator=coordinator, collective=collective, device=device,
                graph_pool=core_storage.graph_pool.id, cache_root=config.kernel_cache,
                compile_decoder=config.compile_decoder, warmup_storage=core_storage,
                progress=progress)
        with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
            tuning = session.tune(show_progress=progress is not None and rank == 0,
                                  console=stage.console, contextual=contextual)
        if contextual is not None and progress is not None:
            from .contextual_selection import contextual_summary

            summary = contextual_summary(tuning["contextual_tuning"])
            if hasattr(progress, "console"):
                progress.console.print(summary, markup=False)
            else:
                progress(summary)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        if speculation is not None:
            speculation.release_examples()
        metadata.clear()
        scratch.clear()
        examples.clear()
        vision_max = vision_storage = None
        prefill_storage = decoder_storage = scored_storage = storage = decoder = batch = None
        arena.release_preparation()
        release_unused()
        gc.collect()
        torch.cuda.empty_cache()
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=collective, coordinator=coordinator, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision"))
        _apply_graph_instantiation_flags(graphs, stream_overlap=config.stream_overlap)
    finally:
        _materialize_feature_pool()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)
    free, total = torch.cuda.mem_get_info(device)
    assets = {role: {"path": str(path)}
        for role, path in (("tokenizer", metadata_path / "tokenizer.json"),)}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot.name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_profile="deepseek_row_major" if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool, image_slots=config.image_concurrency,
            page_tokens=PAGE_TOKENS, draft_lag=0 if config.dspark else None,
            rows=max(config.speculative_widths) if (config.dspark and config.copy_verify_shapes) else None,
            embedding_tables=range(len(tables.sources)), overlay_state=overlay_state)}
    memory = {"rank": rank, "world_size": shard.world_size, "device": config.devices[rank],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights.allocated_bytes, "mapped_host_bytes": 0,
        "expert_scale_compression": config.expert_scale_compression,
        "mla_compute_mode": config.mla_compute_mode,
        "row_shard_prefill": config.row_shard_prefill,
        "row_shard_attention": config.row_shard_attention,
        "engram_full_projection": load_engram_full,
        "sharded_embedding": sharded_embedding,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": config.vocabulary_parallel_sampling,
        "target_logits_dtype": "float32",
        "draft_logits_dtype": "bfloat16" if config.dspark else None,
        "offloaded_bytes": sum(tables.partition(ordinal, shard.rank).rows * 264
                               for ordinal in range(len(tables.sources))),
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "indexer_query_rows": INDEXER_QUERY_ROWS,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder}
    if scoring is not None:
        memory.update(scoring.memory_report())
    memory["draft_prefix_selection"] = config.draft_prefix_selection
    if config.dspark:
        server_config.update(speculative_widths=config.all_speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.all_speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(config.packed_speculative_shapes))
        if config.copy_verify_shapes:
            memory["copy_verify_shapes"] = config.copy_verify_shapes
    disposable = [tables.buffers()]
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
    weight_components = ("embedding", "norm", "head", "vision", "draft")
    if weights.replicated_attention is not None:
        weight_components += ("replicated_attention",)
    model = PreparedModel(rebuild_weights=declare_weights(weights, components=weight_components), device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *(() if overlay_state is None else overlay_state.zero_ranges()),
                           *storage_ranges(disposable), *completion.zero_ranges()),
        export_events=tables.events(),
        embedding_catalog=tables.resident_catalog(),
        core_data=tables if rank == 0 else None,
        resources=(scoring, overlay_state, weights, tables, pool, requests, inputs, admission, commands, forwards,
            compiled, stream, graph_pool, session,
            collective, prefill_collective, vocabulary_collective, draft_vocabulary_collective, result_collective, sampling_collective, logprob_collective, kv_collective, context_collective, embedding_collective, coordinator, speculation, confidence,
            vision_state, vision_inputs, vision_prefill, feature_pool),
        close_resources=tuple(dict.fromkeys(c for c in
            (scoring, sampling_collective, logprob_collective, result_collective, prefill_collective, kv_collective, context_collective, embedding_collective, vocabulary_collective, draft_vocabulary_collective, collective) if c is not None)))
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    return model
