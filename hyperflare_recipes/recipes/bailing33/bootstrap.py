# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a Ling-3.3-Flash tensor-parallel rank (TP1/2/4/8, SM121 RoCEv2 first, Vision ALWAYS ON)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path

import torch

from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    create_result_broadcast_runtime,
    packed_broadcast_layout,
)
from hyperflare_recipes.components.copy_draft import COPY_INPUT_NAMES, CopyDraftInputs
from hyperflare_recipes.components.vocabulary_sampling import (
    SUMMARY_WORDS,
    sampling_policy_uses_filters,
    verification_summary_words,
)
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.image_specs import BAILING_IMAGE_SPEC
from hyperflare_recipes.components.packed_prefill import (
    packed_prefill_graph_name,
    packed_prefill_max_batch,
    packed_prefill_max_tokens,
    packed_prefill_shapes as _packed_prefill_shapes,
    require_packed_prefill_support,
)
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prefill_capacity import aligned_prefill_capacities
from hyperflare_recipes.components.prompt_logprobs import (
    prefill_graph_count,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from hyperflare_recipes.components.weights import transient_storage_context
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import (
    batch_capacities,
    packed_speculative_shapes as _packed_speculative_shapes,
    parallel_speculative_shapes,
    request_capacity,
    serving_modes,
    speculative_shapes as _speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.deferred import deferred_mode
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .batch import BatchInputs, PreparedBatch
from .config import Bailing33Config, SUPPORTED_WORLD_SIZES
from .contract import (
    CSA_INDEX_RECORD_BYTES,
    CSA_LATENT_RECORD_BYTES,
    IMAGE_TOKEN_ID,
    VOCABULARY,
    mla_history_regions,
    prepare as prepare_contract,
)
from .decoder import DecoderScratch, PreparedBailingDecoder
from .frontend import chat_template_asset
from .generation import PreparedGeneration
from .maintenance import PreparedMaintenance
from .pool import ContinuationPool, continuation_layout
from .recipe import Bailing33Parameters, RECIPE
from .state import DecoderMetadata
from .vision import PreparedBailingVision, VisionMetadata, VisionScratch
from .vision_state import FEATURES, PATCH_CAPACITIES, PreparedVisionGeneration, VisionInputs
from .weights import Bailing33Weights

_COMPILED_KINDS = (
    "prefill",
    "terminal_prefill",
    "decode",
    "speculative",
    "resume",
    "vision",
    "init",
    "restore",
    "snapshot",
)
# Allocator granularity and fragmentation slack beyond the headroom kept after final KV allocation.
_KV_ALLOCATION_MARGIN = 64 << 20
_DMA_PREFILL_TOKENS = 2048


def _capture_trial_graphs(
    forwards,
    signatures,
    *,
    session,
    device,
    stream,
    graph_pool,
    collective,
    coordinator,
    progress,
    core_storage,
):
    """Capture uncompiled trial graphs only when sizing KV pages from live device free memory."""
    if core_storage is not None:
        return {}
    trials, _ = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=collective,
        coordinator=coordinator,
        compile_decoder=False,
        progress=progress,
        label="Measure graph memory",
        warmup_storage=None,
    )
    return trials


def _default_parameters() -> Bailing33Parameters:
    return replace(RECIPE.parameters, max_concurrency=4, speculation=None)


def compute_roce_gather_bytes(
    world_size: int,
    sample_rows: int,
    *,
    context_parallel: bool = False,
    decode_tokens: int | None = None,
    result_bytes: int = 0,
    vp_summary_bytes: int = 0,
    logprob_gather_bytes: int = 0,
) -> int:
    """Compute per-rank RoCEv2 gather staging bytes for multi-host SM121 (DGX Spark GB10) Orbit."""
    vocab_gather = sample_rows * (VOCABULARY // world_size) * 2
    base = max(vocab_gather, (result_bytes + 15) // 16 * 16, vp_summary_bytes, logprob_gather_bytes)
    if not context_parallel:
        return base
    rows = sample_rows if decode_tokens is None else max(sample_rows, decode_tokens)
    head_gather = rows * (64 // world_size) * 576 * 2
    cand_gather = rows * 2048 * 2
    return max(base, head_gather, cand_gather)


def build_graph_input_fields(
    base_inputs: tuple[str, ...],
    *,
    kind: str,
    vision_enabled: bool,
    admission_fields: tuple[str, ...] = (),
    command_fields: tuple[str, ...] = (),
    vision_input_fields: tuple[str, ...] = (),
    packed_speculative: bool = False,
    copy_drafting: bool = False,
) -> tuple[str, ...]:
    """Build exact per-graph-kind semantic upload field tuples for ``GraphSignature``.

    - ``prefill`` / ``terminal_prefill``: include ``prefill_positions`` (from ``base_inputs``),
      ``sampling_grammar_mask``, and (when vision is enabled) ``vision_token_indices`` +
      ``vision_feature_slot`` (packed multi-request prefill sets ``vision_enabled=False``).
    - ``decode``: exclude ``token_ids``, ``query_lengths``, and ``prefill_positions``.
    - ``speculative``: exclude ``token_ids`` and ``prefill_positions``; when ``packed_speculative``
      is True, replace ``query_lengths`` with ``speculative_prefix_limits`` (never both); append
      ``COPY_INPUT_NAMES`` when ``copy_drafting`` is True.
    - ``vision``: ``(*vision_input_fields, "vision_feature_slot")``.
    - ``resume``: row identity inputs + ``sampling_grammar_mask``.
    - ``init`` / ``restore`` / ``snapshot``: maintenance + admission/row + ``page_tables`` + commands.
    """
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    if kind == "vision":
        return (*vision_input_fields, "vision_feature_slot")
    if kind in ("prefill", "terminal_prefill"):
        if vision_enabled:
            return (*base_inputs, "vision_token_indices", "vision_feature_slot")
        return tuple(base_inputs)
    if kind == "decode":
        return tuple(
            field_name
            for field_name in base_inputs
            if field_name not in ("token_ids", "query_lengths", "prefill_positions")
        )
    if kind == "speculative":
        excluded = {"token_ids", "prefill_positions"}
        if packed_speculative:
            excluded.add("query_lengths")
        fields = tuple(field_name for field_name in base_inputs if field_name not in excluded)
        if packed_speculative:
            fields = (*fields, "speculative_prefix_limits")
        if copy_drafting:
            fields = (*fields, *COPY_INPUT_NAMES)
        return fields
    if kind == "resume":
        return (*row_inputs, "sampling_grammar_mask")
    if kind in ("init", "restore", "snapshot"):
        lead = row_inputs if kind == "snapshot" else ("request_state_rows", *admission_fields)
        return (*lead, "page_tables", *command_fields)
    raise ValueError(f"unsupported Ling-3.3-Flash graph kind: {kind!r}")


def _packed_proposal_depth(batch: int, packed_tokens: int, max_drafts: int) -> int:
    if batch < 1 or packed_tokens <= batch or max_drafts < 1:
        raise ValueError("packed proposal depth requires batch >= 1, packed_tokens > batch, and max_drafts >= 1")
    return min(max_drafts, packed_tokens - 1)


def _tensor_bytes(*owners) -> int:
    """Bytes of distinct CUDA storages referenced by ``owners`` and their nested fields."""
    storages, visited, pending = {}, set(), list(owners)
    while pending:
        item = pending.pop()
        if id(item) in visited:
            continue
        visited.add(id(item))
        if isinstance(item, torch.Tensor):
            if item.device.type == "cuda":
                storage = item.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif hasattr(item, "__dataclass_fields__"):
            pending.extend(vars(item).values())
    return sum(storages.values())


def _memory_breakdown(
    device,
    *,
    weights: int,
    continuation: int,
    kv: int,
    operator_scratch: int,
    decoder_scratch: int,
    collective,
    headroom: int,
    compiled_reservation: int,
) -> dict[str, int]:
    import resource

    from ignition.preparation.host_memory import device_memory_info

    allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    region = getattr(collective, "_region", None)
    named = weights + continuation + kv + operator_scratch + decoder_scratch
    return {
        "weights": weights,
        "continuation": continuation,
        "kv": kv,
        "operator_scratch": operator_scratch,
        "decoder_scratch": decoder_scratch,
        "other_allocated": allocated - named,
        "cached_unallocated": reserved - allocated,
        "collective_pinned_host": 0 if region is None else region.numel() * region.element_size(),
        "compiled_forward_reservation": compiled_reservation,
        "headroom": headroom,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10,
        "available": device_memory_info(device)[0],
        "cuda_free": torch.cuda.mem_get_info(device)[0],
    }


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Bailing33Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1, 2, 3)
    hosts: tuple[str, ...] | None = None
    pages: int | None = None
    minimum_pages: int | None = None
    chat_template: dict | None = None
    expert_activation: str = "auto"
    scale_compression: str | None = "auto"
    draft_checkpoint: str | None = None

    @property
    def drafting(self) -> bool:
        return self.parameters.speculation is not None and self.draft_checkpoint is not None

    @property
    def copy_drafting(self) -> bool:
        return self.parameters.copy_drafting

    @property
    def vocabulary_parallel_sampling(self) -> bool:
        return self.parameters.vocabulary_parallel_sampling

    @property
    def use_vocabulary_parallel_sampling(self) -> bool:
        return bool(self.drafting and self.vocabulary_parallel_sampling and len(self.devices) > 1)

    @property
    def copy_draft_widths(self) -> tuple[int, ...]:
        if not (self.use_vocabulary_parallel_sampling and self.copy_drafting):
            return ()
        return (8,)

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill.enabled

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=self.request_capacity,
            prefill_chunk_size=self.prefill_chunk_size,
        )

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def draft_prefix_selection(self) -> str:
        if not self.drafting or self.parameters.speculation is None:
            return "cpu"
        return self.parameters.speculation.draft_prefix_selection

    @property
    def packed_verification(self) -> bool:
        return bool(
            self.drafting
            and self.parameters.speculation is not None
            and self.parameters.speculation.packed_verification
            and self.draft_tokens > 0
            and self.speculative_fixed_width is None
        )

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.drafting:
            return ()
        return tuple(
            (batch, width)
            for batch, width in _speculative_shapes(
                self.max_active, self.speculative_widths, self.speculative_token_capacity
            )
            if width == 1
        )

    @property
    def packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.packed_verification:
            return ()
        max_width = max(self.speculative_widths)
        shapes = _packed_speculative_shapes(
            self.max_active,
            max_width,
            self.speculative_token_capacity,
            self.speculative_graph_budget,
        )
        # Parallel 5-token DSpark always drafts all 5 positions in one forward, and at B=1 on SM121
        # target verify costs identically for packed=4..6 (0.0 ms savings). Keep only full width
        # (1, max_width) for B=1 so B=1 never prunes drafts 4..5 or pays 4 extra learning probes (W3-P1-2).
        return tuple((b, p) for (b, p) in shapes if b > 1 or p == max_width)

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        if not self.drafting:
            return ()
        return parallel_speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
            self.speculative_graph_budget,
            fixed_width=self.speculative_fixed_width,
        )

    @property
    def draft_tokens(self) -> int:
        return max(self.speculative_widths) - 1 if self.drafting else 0

    @property
    def decode_tokens(self) -> int:
        return max(
            (
                self.request_capacity,
                *(p for _, p in self.packed_speculative_shapes),
                *(p for _, _, p in self.speculative_round_shapes),
                *self.copy_draft_widths,
            )
        )

    @property
    def decode_samples(self) -> int:
        return max(
            (
                self.request_capacity,
                *(
                    b * (_packed_proposal_depth(b, p, self.draft_tokens) + 1)
                    for b, p in self.packed_speculative_shapes
                ),
                *(b * w for b, w, _ in self.speculative_round_shapes),
                *self.copy_draft_widths,
            )
        )

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def completion_token_capacity(self) -> int:
        return max((*self.speculative_widths, *self.copy_draft_widths)) if self.drafting else 1

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Bailing33Parameters):
            raise TypeError("Ling-3.3-Flash PreparationConfig requires Bailing33Parameters")
        if len(self.devices) not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"Ling-3.3-Flash requires TP world size in {SUPPORTED_WORLD_SIZES}, got {len(self.devices)}"
            )
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if len(set(placements)) != len(self.devices) or (
            self.hosts is not None and len(self.hosts) != len(self.devices)
        ):
            raise ValueError("Ling-3.3-Flash requires distinct (host, device) placements for every TP rank")
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if self.expert_activation not in ("auto", "a4", "a8", "a16"):
            raise ValueError(f"unsupported Ling-3.3-Flash expert_activation: {self.expert_activation!r}")
        if self.scale_compression not in (None, "auto", "csf", "none"):
            raise ValueError("Ling-3.3-Flash scale_compression must be None, 'auto', 'csf', or 'none'")
        if not self.page_tokens <= self.context <= 1048576 or self.context % self.page_tokens:
            raise ValueError(f"Ling-3.3-Flash context must be {self.page_tokens}-aligned in [256, 1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("Ling-3.3-Flash prefill_chunk_size must be 64-aligned in [64, context]")
        require_packed_prefill_support(self.packed_prefill)
        if type(self.copy_drafting) is not bool:
            raise TypeError("copy_drafting must be a boolean")
        if self.copy_drafting and (
            self.parameters.speculation is None or self.parameters.speculation.draft_tokens < 1
        ):
            raise ValueError("--copy-drafting requires enabled speculation with positive draft depth")
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared widths")
        request_capacity(self.max_active)
        if not self.language_model_only:
            from ignition.components.capacity import image_capacity

            image_capacity(self.max_active, self.image_concurrency)
        if self.pages is not None and (type(self.pages) is not int or not 0 < self.pages <= 2147483647):
            raise ValueError("page capacity must be a positive signed 32-bit integer")
        if self.minimum_pages is not None and (
            type(self.minimum_pages) is not int
            or self.minimum_pages <= 0
            or (self.pages is not None and self.minimum_pages > self.pages)
        ):
            raise ValueError("minimum page capacity must be positive and at most fixed page capacity")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")

    @property
    def token_capacity(self) -> int:
        return max(self.prefill_chunk_size, self.request_capacity)

    @property
    def page_tokens(self) -> int:
        return 256

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        return aligned_prefill_capacities(self.prefill_chunk_size, alignment=64)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def page_capacity(self) -> int:
        if self.pages is not None:
            return self.pages
        return self.minimum_pages or (self.context // self.page_tokens) * self.max_active

    @property
    def preparation_pages(self) -> int:
        return min(self.page_capacity, 2 * self.request_capacity)


@torch.no_grad()
@with_autotune_effort
def prepare_rank(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    rank: int,
    group=None,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Load, tune, and capture Ling-3.3-Flash vision + text graphs on one supervised TP rank."""

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    def memory(stage: str) -> None:
        free = torch.cuda.mem_get_info(device)[0]
        statm_path = Path("/proc/self/statm")
        if statm_path.is_file() and hasattr(os, "sysconf"):
            rss = int(statm_path.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        else:
            rss = 0
        report(
            f"{stage}: free={free >> 20} MiB, allocated={torch.cuda.memory_allocated(device) >> 20} MiB, "
            f"reserved={torch.cuda.memory_reserved(device) >> 20} MiB, rss={rss >> 20} MiB"
        )

    snapshot = Path(snapshot).resolve()
    template = None
    if rank == 0 or config.hosts is None:
        template = config.chat_template or chat_template_asset(snapshot)

    world_size = len(config.devices)
    shard = TensorParallelShard(rank, world_size)
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("a Ling-3.3-Flash rank group exists exactly when more than one rank prepares")
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        if config.drafting:
            from .dspark_weights import inspect_dspark_checkpoint

            draft_manifest = inspect_dspark_checkpoint(Path(config.draft_checkpoint).resolve())
        else:
            draft_manifest = None
    from hyperflare_recipes.components.model import validate_max_position_embeddings

    validate_max_position_embeddings(manifest.metadata_path, config.context, recipe="Ling-3.3-Flash")
    model_config = Bailing33Config.load(snapshot)
    model_config.validate_shard(shard)

    use_vp_sampling = config.use_vocabulary_parallel_sampling
    with transient_storage_context(core_storage):
        weights = Bailing33Weights.load(
            manifest,
            device,
            shard=shard,
            progress=progress,
            language_model_only=config.language_model_only,
            expert_activation=config.expert_activation,
            scale_compression=config.scale_compression,
            dspark_manifest=draft_manifest,
            vocabulary_parallel_sampling=use_vp_sampling,
        )
    model_config = weights.config
    torch.cuda.empty_cache()
    # On DGX Spark GB10 (SM121 UMA), drop OS page cache after weight staging to reclaim ~40+ GiB/rank for KV.
    if torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
        if draft_manifest is not None:
            release_page_cache(draft_manifest.shard_paths)
    memory("after weights")

    with phase(progress, "Allocate model state and collectives"):
        layer_types = model_config.layer_types
        layout = continuation_layout(layer_types, shard.world_size, speculative=config.drafting)
        snapshots = 1 if core_storage is not None else layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("Ling-3.3-Flash snapshot budget must hold at least one continuation row")
        pages, blocks = config.preparation_pages, config.context // config.page_tokens
        slots = config.request_capacity
        # Floor state_rows >= 5 (pool_slots >= 6) so b12x kda_prefill's fast segment backend stays
        # eligible even on low-concurrency (--max-concurrency 1..2) exports (W2-P2-3).
        state_rows = max(snapshots + slots, 5)
        page_bytes = layer_types.count("indexed_attention") * (
            4 * 64 * CSA_LATENT_RECORD_BYTES + 64 * CSA_INDEX_RECORD_BYTES
        )
        max_cache_pages = minimum_across_ranks(torch.cuda.mem_get_info(device)[1] // page_bytes, group)

        virtual_pages = None
        if core_storage is None:
            from ignition.preparation.virtual_storage import VirtualStorage

            virtual_pages = VirtualStorage(device)
        pool = ContinuationPool.allocate(
            layer_types,
            shard.world_size,
            state_rows + 1,
            pages,
            device,
            speculative=config.drafting,
            storage=core_storage,
            maximum_pages=max_cache_pages,
            virtual=virtual_pages,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        vision_enabled = weights.vision is not None
        inputs = BatchInputs.allocate(
            config.prefill_chunk_size,
            blocks,
            device,
            capacity=slots,
            vision=vision_enabled,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
            device=device,
        )
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)

        coordinator = CollectivePreparation(group) if group is not None else None
        ipc = None if core_storage is None else core_storage.peer_storage
        collective = prefill_collective = vocabulary_collective = None
        sampling_collective = logprob_collective = result_collective = None
        verification_sampling_collectives: dict[int, object] = {}
        verification_samples = max(slots, config.decode_samples)
        result_layouts = ()
        if config.drafting:
            from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
            from hyperflare_recipes.components.speculation import SpeculativeAcceptance

            max_batch = max(config.batch_capacities)
            max_width = max((*config.speculative_widths, *config.copy_draft_widths))
            result_layouts = (SpeculativeAcceptance.broadcast_layout(max_batch, max_width),)
            if config.draft_tokens > 0:
                result_layouts += (PreparedDraftBlockBroadcast.broadcast_layout(max_batch, config.draft_tokens),)
        if coordinator is not None and coordinator.spans_hosts:
            # Multi-host DGX Spark (SM121) 4x TP4 RoCEv2 Orbit: share one ordered RoCE channel.
            draft_rows = slots * weights.config.draft.block_size if config.drafting else 0
            decode_cap = max(slots, config.decode_tokens, draft_rows)
            gather_rows = (
                max(slots, config.packed_prefill_max_batch)
                if use_vp_sampling
                else max(slots, config.decode_samples, draft_rows, config.packed_prefill_max_batch)
            )
            result_bytes = max(
                (packed_broadcast_layout(layout.values())[1] for layout in result_layouts),
                default=0,
            )
            if config.drafting and config.packed_verification and config.draft_tokens > 0:
                conf_bytes = packed_broadcast_layout(
                    (
                        ((slots, config.draft_tokens), torch.float32),
                        ((slots,), torch.int64),
                        ((slots,), torch.int32),
                        ((slots,), torch.bool),
                        ((slots,), torch.bool),
                    )
                )[1]
                result_bytes = max(result_bytes, conf_bytes)
            vp_summary_bytes = 0
            logprob_gather_bytes = 0
            if use_vp_sampling:
                vp_widths = (*config.speculative_widths, *config.copy_draft_widths)
                vp_summary_bytes = max(
                    verification_samples * SUMMARY_WORDS * 4,
                    *(w * verification_summary_words(w) * 4 for w in vp_widths),
                )
                logprob_gather_bytes = verification_samples * 512 * 2
            gather_bytes = compute_roce_gather_bytes(
                world_size,
                gather_rows,
                context_parallel=False,
                decode_tokens=decode_cap,
                result_bytes=result_bytes,
                vp_summary_bytes=vp_summary_bytes,
                logprob_gather_bytes=logprob_gather_bytes,
            )
            collective = prefill_collective = vocabulary_collective = create_roce_runtime(
                group,
                device,
                max_tokens=decode_cap,
                pipe_tokens=max(config.token_capacity, decode_cap),
                hidden_size=model_config.hidden_size,
                gather_bytes=gather_bytes,
                ring=config.roce_ring,
                ring_open=config.roce_chain,
                core_storage=core_storage,
                varlen_bytes=0,
            )
            if config.drafting:
                result_collective = collective
            if use_vp_sampling:
                sampling_collective = collective
                logprob_collective = collective
                for words in sorted(
                    {
                        verification_summary_words(w)
                        for w in config.copy_draft_widths
                        if verification_summary_words(w) > SUMMARY_WORDS
                    }
                ):
                    verification_sampling_collectives[words] = collective
        elif group is not None:
            draft_rows = slots * weights.config.draft.block_size if config.drafting else 0
            ar_tokens = max(
                slots,
                config.decode_tokens,
                draft_rows,
                max((c for c in config.prefill_capacities if c < _DMA_PREFILL_TOKENS), default=1),
                max((p for _, _, p in config.packed_prefill_shapes if p < _DMA_PREFILL_TOKENS), default=1),
            )
            collective = create_all_reduce_runtime(
                group,
                device,
                max_tokens=ar_tokens,
                hidden_size=model_config.hidden_size,
                ipc=ipc,
            )
            prefill_collective = create_dma_all_reduce_runtime(
                group,
                device,
                max_tokens=max(config.prefill_chunk_size, 4096),
                hidden_size=model_config.hidden_size,
                ipc=ipc,
            )
            vocab_rows = (
                max(slots, config.packed_prefill_max_batch)
                if use_vp_sampling
                else max(slots, config.decode_samples, draft_rows, config.packed_prefill_max_batch)
            )
            vocabulary_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=vocab_rows,
                columns=VOCABULARY,
                ipc=ipc,
            )
            if result_layouts:
                result_collective = create_result_broadcast_runtime(
                    group,
                    device,
                    layouts=result_layouts,
                    ipc=ipc,
                )
            if use_vp_sampling:
                sampling_collective = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=verification_samples,
                    columns=64 * world_size,
                    ipc=ipc,
                )
                logprob_collective = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=verification_samples,
                    columns=512 * world_size,
                    ipc=ipc,
                )
                for words in sorted(
                    {
                        verification_summary_words(w)
                        for w in config.copy_draft_widths
                        if verification_summary_words(w) > SUMMARY_WORDS
                    }
                ):
                    max_w = max(w for w in config.copy_draft_widths if verification_summary_words(w) == words)
                    verification_sampling_collectives[words] = create_all_gather_runtime(
                        group,
                        device,
                        max_rows=max(verification_samples, max_w),
                        columns=words * 2 * world_size,
                        ipc=ipc,
                    )

        tuning_payload = {
            "config": json.loads((snapshot / "config.json").read_text()),
            "headers": [s.header_sha256 for s in manifest.shards],
            "draft_headers": [] if draft_manifest is None else [s.header_sha256 for s in draft_manifest.shards],
            "world_size": shard.world_size,
            "contract": "bailing33.graph-inputs.v2",
            "vision": vision_enabled,
            "dspark": config.drafting,
            "packed_verification": config.packed_verification,
            "vocabulary_parallel_sampling": use_vp_sampling,
            "copy_drafting": bool(config.drafting and config.copy_drafting),
            "copy_draft_widths": list(config.copy_draft_widths),
            "packed_prefill": config.packed_prefill,
        }
        forward_namespace: dict[str, object] = {}
        tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
        identity = hashlib.sha256(
            json.dumps({**tuning_payload, **forward_namespace}, sort_keys=True).encode()
        ).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=tuning_identity,
            forward_namespace=forward_namespace,
            workload_schema="bailing33-text-stack-tp-v1",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        first_recurrent = next(layer.recurrent for layer in pool.decoder.layers if hasattr(layer, "recurrent"))
        register_benchmark_state(
            session,
            first_recurrent,
            storage=pool.backing,
            restore=pool.clear_for_preparation,
        )
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)

        forwards: dict[str, object] = {}
        signatures: dict[str, GraphSignature] = {}
        decoders: dict[str, object] = {}
        scratch: dict[str, object] = {}
        metadata: dict[str, object] = {}

        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask,
            request_pending_token=requests.pending_token,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        vision_state = vision_inputs = vision_prefill = vision_storage = None
        vision_owners: list[object] = []
        if vision_enabled:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=IMAGE_TOKEN_ID,
                features=FEATURES,
                hidden=model_config.hidden_size,
                image_slots=config.image_concurrency,
            )
            vision_storage = VisionScratch.allocate(max(PATCH_CAPACITIES), device)
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        csa_proj = next(
            layer.attention["csa_input_proj"]
            for layer in weights.layers
            if layer.kind == "indexed_attention"
        )
        csa_input_width = (
            int(csa_proj.shape[0]) if isinstance(csa_proj, torch.Tensor) else int(csa_proj.out_features)
        )
        prefill_storage = DecoderScratch.allocate(
            config.prefill_chunk_size,
            blocks,
            "prefill",
            device,
            shard=shard,
            sample_rows=max(1, config.packed_prefill_max_batch),
            csa_input_width=csa_input_width,
        )
        decoder_storage = DecoderScratch.allocate(
            max(slots, config.decode_tokens),
            blocks,
            "decode",
            device,
            shard=shard,
            sample_rows=max(slots, config.decode_samples),
            csa_input_width=csa_input_width,
        )
        speculation = None
        copy_inputs = None
        confidence = None
        if config.drafting:
            from .dspark import SpeculativePreparation

            max_copy_drafts = max(
                (config.draft_tokens, *(w - 1 for w in config.copy_draft_widths)),
                default=0,
            )
            if config.copy_drafting and max_copy_drafts > 0:
                copy_inputs = CopyDraftInputs.allocate(
                    slots,
                    max_drafts=max_copy_drafts,
                    device=device,
                    persistent=True,
                )
                buffers.update(copy_inputs.buffers())
            speculation = SpeculativePreparation(
                weights,
                pool,
                requests,
                inputs,
                decoder_storage,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                workspace=arena,
                collectives={
                    "runtime": collective,
                    "vocabulary_runtime": vocabulary_collective,
                    "coordinator": coordinator,
                },
                draft_tokens=config.draft_tokens,
                max_cache_pages=max_cache_pages,
                page_tokens=config.page_tokens,
                copy_inputs=copy_inputs,
                vocabulary_parallel_sampling=use_vp_sampling,
                vocabulary_filter_targets=sampling_policy_uses_filters(RECIPE.sampling_defaults),
                sampling_runtime=sampling_collective,
                logprob_runtime=logprob_collective,
                result_runtime=result_collective,
                verification_sampling_runtimes=verification_sampling_collectives,
                share_vocabulary_columns=True,
                stage_markov_rows=use_vp_sampling,
                logprob_single_exchange=True,
            )

    modes = serving_modes(config.drafting, config.mtp_only)
    terminal_capacities = set(
        terminal_prefill_capacities(
            config.prefill_capacities,
            has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
        )
    )
    spec_graph_count = (
        len(config.speculative_shapes) + len(config.packed_speculative_shapes)
        if config.packed_verification
        else len(config.speculative_round_shapes)
    ) + len(config.copy_draft_widths)
    graph_count = (
        len(modes)
        * (
            prefill_graph_count(config.prefill_capacities, None, terminal=terminal_capacities)
            + len(config.packed_prefill_shapes)
        )
        + spec_graph_count
        + (len(modes) * 4 + (1 if (not config.drafting or False in modes) else 0)) * len(config.batch_capacities)
        + (len(PATCH_CAPACITIES) if vision_state is not None else 0)
    )
    memory(f"after model state (continuation {pool.backing.nbytes >> 20} MiB, {state_rows} rows)")

    with phase(progress, "Construct graph catalog", total=graph_count) as stage:
        def add(
            name: str,
            function,
            kind: str,
            rows: int,
            tokens: int,
            fields: tuple[str, ...],
            *,
            enabled=None,
            packed_tokens: int = 0,
            draft_tokens: int | None = None,
            copy_proposals_supported: bool = False,
            copy_only: bool = False,
            stochastic_copy_exact: bool = False,
            maintains_draft_cursor: bool | None = None,
        ):
            forwards[name] = function
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
                draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
                copy_proposals_supported=copy_proposals_supported,
                copy_only=copy_only,
                stochastic_copy_exact=stochastic_copy_exact,
                maintains_draft_cursor=maintains_draft_cursor,
            )
            stage.update(advance=1)

        if vision_state is not None:
            vision_field_names = tuple(vision_inputs.buffers())
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                storage = vision_storage.rows(capacity)
                vision_metadata = VisionMetadata.allocate(capacity, 1, device)
                encoder = PreparedBailingVision(
                    model_config,
                    storage,
                    vision_metadata,
                    weights.vision,
                    session=session,
                    name=name,
                    attention_workspace=arena,
                ).functional(session=session)
                forward = PreparedVisionGeneration(
                    encoder,
                    vision_inputs,
                    vision_state,
                    completion,
                    frame,
                    sequence,
                )
                fields = build_graph_input_fields(
                    forward_inputs,
                    kind="vision",
                    vision_enabled=True,
                    vision_input_fields=vision_field_names,
                )
                add(name, forward, "vision", 1, capacity, fields)
                vision_owners.extend((vision_metadata, encoder, forward))

        for enabled in modes:
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            decode_caps = () if enabled else config.batch_capacities
            for kind, mode, capacities in prefill_modes(config.prefill_capacities, decode_caps, None):
                for capacity in capacities:
                    rows = 1 if mode == "prefill" else capacity
                    for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = DecoderMetadata.allocate(capacity, rows, blocks, device, samples=rows)
                        storage = prefill_storage if mode == "prefill" else decoder_storage
                        scratch[name] = storage.rows(capacity, mode, sample_rows=rows)
                        taps = (
                            weights.dspark.config.target_layer_ids
                            if (enabled and mode == "prefill" and weights.dspark is not None)
                            else ()
                        )
                        decoders[name] = PreparedBailingDecoder(
                            weights,
                            scratch[name],
                            pool.decoder,
                            metadata[name],
                            mode=mode,
                            runtime=(
                                prefill_collective
                                if mode == "prefill" and capacity >= _DMA_PREFILL_TOKENS
                                else collective
                            ),
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator,
                            session=session,
                            name=name,
                            workspace=arena,
                            max_cache_pages=max_cache_pages,
                            vision=vision_state if mode == "prefill" else None,
                            sample=sample,
                            tap_layers=taps,
                        )
                        batch = PreparedBatch(
                            inputs,
                            requests,
                            metadata[name],
                            mode=mode,
                            shard=shard,
                            pages=pool.memory_capacity[1:],
                            page_tokens=config.page_tokens,
                            mrope_position_delta=pool.mrope_position_delta,
                            validate_prefill=(
                                vision_state.validate_prefill
                                if vision_state is not None and mode == "prefill"
                                else None
                            ),
                        )
                        forward = PreparedGeneration(
                            decoders[name],
                            batch,
                            completion,
                            frame,
                            sequence,
                            pool=pool,
                            runtime=collective,
                            coordinator=coordinator,
                            session=session,
                            name=f"{name}.generation",
                            sample=sample,
                            workspace=arena,
                            context_factory=(
                                speculation.forwards.context
                                if (enabled and mode == "prefill" and speculation is not None)
                                else None
                            ),
                            absorb_context=bool(enabled and mode == "prefill" and speculation is not None),
                        )
                        fields = build_graph_input_fields(
                            forward_inputs,
                            kind=graph_kind,
                            vision_enabled=vision_state is not None,
                        )
                        add(
                            name,
                            forward,
                            graph_kind,
                            rows,
                            capacity if mode == "prefill" else 1,
                            fields,
                            enabled=enabled,
                        )
            for batch_rows, req_tokens, packed_tokens in config.packed_prefill_shapes:
                name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                metadata[name] = DecoderMetadata.allocate(
                    packed_tokens, batch_rows, blocks, device, samples=batch_rows
                )
                scratch[name] = prefill_storage.rows(packed_tokens, "prefill", sample_rows=batch_rows)
                taps = (
                    weights.dspark.config.target_layer_ids
                    if (enabled and weights.dspark is not None)
                    else ()
                )
                decoders[name] = PreparedBailingDecoder(
                    weights,
                    scratch[name],
                    pool.decoder,
                    metadata[name],
                    mode="prefill",
                    runtime=(prefill_collective if packed_tokens >= _DMA_PREFILL_TOKENS else collective),
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    workspace=arena,
                    max_cache_pages=max_cache_pages,
                    vision=None,
                    sample=True,
                    tap_layers=taps,
                )
                batch = PreparedBatch(
                    inputs,
                    requests,
                    metadata[name],
                    mode="prefill",
                    shard=shard,
                    pages=pool.memory_capacity[1:],
                    page_tokens=config.page_tokens,
                    mrope_position_delta=pool.mrope_position_delta,
                    validate_prefill=None,
                    max_query_tokens=req_tokens,
                )
                forward = PreparedGeneration(
                    decoders[name],
                    batch,
                    completion,
                    frame,
                    sequence,
                    pool=pool,
                    runtime=collective,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.generation",
                    sample=True,
                    workspace=arena,
                    context_factory=(
                        speculation.forwards.context
                        if (enabled and speculation is not None)
                        else None
                    ),
                    absorb_context=bool(enabled and speculation is not None),
                )
                # Packed multi-request prefill graphs are strictly text-only (no vision inputs).
                packed_pf_fields = build_graph_input_fields(
                    forward_inputs,
                    kind="terminal_prefill",
                    vision_enabled=False,
                )
                add(
                    name,
                    forward,
                    "terminal_prefill",
                    batch_rows,
                    req_tokens,
                    packed_pf_fields,
                    enabled=enabled,
                    packed_tokens=packed_tokens,
                )

        if speculation is not None:
            from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
            from .dspark import BailingCopyTargetRound

            if config.packed_verification:
                from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound

                if core_storage is not None:
                    confidence = core_storage.host_allocate(
                        "proposal_confidence", (2, slots, config.draft_tokens), torch.float32
                    )
                    confidence_device = confidence.device_view
                else:
                    confidence_device = persistent_zeros((2, slots, config.draft_tokens), torch.float32, device)
                buffers["proposal_confidence"] = confidence_device
                prefix_limits = persistent_zeros(slots, torch.int32, device)
                buffers["speculative_prefix_limits"] = prefix_limits

                width1_fields = build_graph_input_fields(
                    forward_inputs,
                    kind="speculative",
                    vision_enabled=vision_enabled,
                    packed_speculative=False,
                    copy_drafting=False,
                )
                packed_batches = {batch_cap for batch_cap, _ in config.packed_speculative_shapes}
                proposals: dict[tuple[int, int], PreparedParallelDraftRound] = {}
                for batch_cap in sorted(packed_batches, reverse=True):
                    depths = sorted(
                        {
                            _packed_proposal_depth(batch_cap, packed_tokens, config.draft_tokens)
                            for b, packed_tokens in config.packed_speculative_shapes
                            if b == batch_cap
                        },
                        reverse=True,
                    )
                    widest = depths[0]
                    widest_name = f"proposal{batch_cap}x{widest + 1}"
                    source = PreparedParallelDraftRound(
                        speculation,
                        batch_cap,
                        widest + 1,
                        widest_name,
                        proposal_only=True,
                        fuse_decode_prologue=True,
                    )
                    source.prepare()
                    proposals[(batch_cap, widest)] = source
                    backbone = getattr(source, "draft", None)
                    for eff_drafts in depths[1:]:
                        prop_name = f"proposal{batch_cap}x{eff_drafts + 1}"
                        narrower = PreparedParallelDraftRound(
                            speculation,
                            batch_cap,
                            eff_drafts + 1,
                            prop_name,
                            proposal_only=True,
                            draft_backbone=backbone,
                            fuse_decode_prologue=True,
                        )
                        narrower.prepare()
                        proposals[(batch_cap, eff_drafts)] = narrower

                logical_width = max(config.speculative_widths)
                packed_rounds = []
                for batch_cap, packed_tokens in sorted(
                    config.packed_speculative_shapes, key=lambda shape: (shape[1], shape[0]), reverse=True
                ):
                    eff_drafts = _packed_proposal_depth(batch_cap, packed_tokens, config.draft_tokens)
                    eff_width = eff_drafts + 1
                    copy_active = bool(config.copy_drafting and eff_drafts >= 1)
                    target_name = f"verification{batch_cap}x{eff_width}-tokens{packed_tokens}"
                    # Under VP sampling, PreparedVocabularyBlockVerification handles copy_offered_mask natively.
                    target_cls = (
                        PreparedParallelDraftRound
                        if (use_vp_sampling or not copy_active)
                        else BailingCopyTargetRound
                    )
                    target = target_cls(
                        speculation,
                        batch_cap,
                        eff_width,
                        target_name,
                        generate_proposals=False,
                        target_token_capacity=packed_tokens,
                        reported_verification_width=logical_width,
                        fuse_decode_prologue=True,
                        copy_drafting=copy_active,
                    )
                    target.prepare()
                    name = f"packed-speculative{batch_cap}x{logical_width}-drafts{eff_drafts}-tokens{packed_tokens}"
                    forward = PreparedPackedSpeculativeRound(
                        proposals[(batch_cap, eff_drafts)],
                        target,
                        prefix_limits,
                        confidence_device,
                        name=name,
                        fuse_decode_prologue=True,
                        copy_drafting=copy_active,
                    )
                    packed_rounds.append(
                        (name, forward, batch_cap, logical_width, packed_tokens, eff_drafts, copy_active)
                    )

                for batch_cap, _ in reversed(config.speculative_shapes):
                    name = f"speculative{batch_cap}x1"
                    forward = PreparedParallelDraftRound(
                        speculation,
                        batch_cap,
                        1,
                        name,
                        fuse_decode_prologue=True,
                    )
                    forward.prepare()
                    add(
                        name,
                        forward,
                        "speculative",
                        batch_cap,
                        1,
                        width1_fields,
                        enabled=True,
                        draft_tokens=0,
                    )

                for (
                    name,
                    forward,
                    batch_cap,
                    logical_width,
                    packed_tokens,
                    eff_drafts,
                    copy_active,
                ) in packed_rounds:
                    packed_spec_fields = build_graph_input_fields(
                        forward_inputs,
                        kind="speculative",
                        vision_enabled=vision_enabled,
                        packed_speculative=True,
                        copy_drafting=copy_active,
                    )
                    add(
                        name,
                        forward,
                        "speculative",
                        batch_cap,
                        logical_width,
                        packed_spec_fields,
                        enabled=True,
                        packed_tokens=packed_tokens,
                        draft_tokens=eff_drafts,
                        copy_proposals_supported=copy_active,
                        copy_only=False,
                        stochastic_copy_exact=False,
                    )
            else:
                for batch_cap, width, packed in sorted(
                    config.speculative_round_shapes, key=lambda x: (x[2], x[0]), reverse=True
                ):
                    copy_active = bool(config.copy_drafting and width > 1)
                    spec_fields = build_graph_input_fields(
                        forward_inputs,
                        kind="speculative",
                        vision_enabled=vision_enabled,
                        packed_speculative=False,
                        copy_drafting=copy_active,
                    )
                    name = f"speculative{batch_cap}x{width}-tokens{packed}"
                    round_cls = (
                        PreparedParallelDraftRound
                        if (use_vp_sampling or not copy_active)
                        else BailingCopyTargetRound
                    )
                    forward = round_cls(
                        speculation,
                        batch_cap,
                        width,
                        name,
                        target_token_capacity=packed,
                        fuse_decode_prologue=True,
                        copy_drafting=copy_active,
                    )
                    forward.prepare()
                    add(
                        name,
                        forward,
                        "speculative",
                        batch_cap,
                        width,
                        spec_fields,
                        enabled=True,
                        packed_tokens=packed,
                        draft_tokens=width - 1,
                        copy_proposals_supported=copy_active,
                        copy_only=False,
                        stochastic_copy_exact=False,
                    )

            for copy_width in sorted(config.copy_draft_widths, reverse=True):
                name = f"copy-speculative1x{copy_width}"
                forward = PreparedParallelDraftRound(
                    speculation,
                    1,
                    copy_width,
                    name,
                    generate_proposals=False,
                    point_mass_proposal=True,
                    copy_drafting=True,
                    copy_only=True,
                    target_token_capacity=copy_width,
                    reported_verification_width=copy_width,
                    fuse_decode_prologue=True,
                )
                forward.prepare()
                copy_fields = build_graph_input_fields(
                    forward_inputs,
                    kind="speculative",
                    vision_enabled=vision_enabled,
                    packed_speculative=False,
                    copy_drafting=True,
                )
                copy_only_exact = bool(
                    getattr(forward, "point_mass_proposal", use_vp_sampling)
                    and getattr(forward, "vocabulary_parallel", use_vp_sampling)
                )
                add(
                    name,
                    forward,
                    "speculative",
                    1,
                    copy_width,
                    copy_fields,
                    enabled=True,
                    packed_tokens=copy_width,
                    draft_tokens=copy_width - 1,
                    copy_proposals_supported=True,
                    copy_only=True,
                    stochastic_copy_exact=copy_only_exact,
                    maintains_draft_cursor=True,
                )

        admission_fields = tuple(admission.__dataclass_fields__)
        command_fields = tuple(commands.buffers())
        for enabled in modes:
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            for capacity in config.batch_capacities:
                resume_name = f"resume{capacity}{suffix}"
                resume = PreparedResume(
                    weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=capacity,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=resume_name,
                    workspace=arena,
                )
                add(
                    resume_name,
                    resume,
                    "resume",
                    capacity,
                    1,
                    build_graph_input_fields(forward_inputs, kind="resume", vision_enabled=vision_enabled),
                    enabled=enabled,
                )
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}{suffix}"
                    operation = PreparedMaintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                        page_tokens=config.page_tokens,
                    )
                    fields = build_graph_input_fields(
                        forward_inputs,
                        kind=mode,
                        vision_enabled=vision_enabled,
                        admission_fields=admission_fields,
                        command_fields=command_fields,
                    )
                    add(name, operation, mode, capacity, 1, fields, enabled=enabled)

    scratch.clear()
    metadata.clear()
    if speculation is not None:
        speculation.release_examples()
    decoder_storage = prefill_storage = vision_storage = None
    storage = vision_metadata = None
    torch.cuda.empty_cache()
    memory(f"after graph catalog (operator scratch {arena.nbytes >> 20} MiB)")

    with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage):
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    torch.cuda.empty_cache()
    report(f"selected kernels: {tuning['selection_counts']}")
    arena.release_preparation()

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    trials = _capture_trial_graphs(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        graph_pool=graph_pool,
        collective=collective,
        coordinator=coordinator,
        progress=progress,
        core_storage=core_storage,
    )
    torch.cuda.empty_cache()
    from ignition.preparation.host_memory import COMPILED_FORWARD_BYTES, device_memory_info

    integrated = torch.cuda.get_device_properties(device).is_integrated
    binds_pages = core_storage is None and virtual_pages is None
    if core_storage is not None:
        pages = config.preparation_pages
        memory(f"after preparation release (the core backs {pages} preparation KV pages)")
    else:
        free = device_memory_info(device)[0]
        if integrated and config.compile_decoder:
            free -= sum(sig.kind in _COMPILED_KINDS for sig in signatures.values()) * COMPILED_FORWARD_BYTES
        if virtual_pages is not None:
            free += virtual_pages.nbytes - len(virtual_pages.dynamic_regions) * virtual_pages.granularity
        available = minimum_across_ranks(free - config.headroom_bytes - _KV_ALLOCATION_MARGIN, group)
        pages = available // page_bytes if config.pages is None else config.pages
        if integrated and binds_pages and config.pages is None and pages > 0:
            step = 1 << max(0, (pages // 8).bit_length() - 1)
            pages = pages // step * step
        memory(
            f"after graph measurement (KV may use {max(0, available) >> 20} MiB on every rank, {max(0, pages)} pages)"
        )
        if pages < (config.minimum_pages or config.preparation_pages) or pages * page_bytes > available:
            raise MemoryError("prepared graph catalog leaves insufficient memory for requested KV pages and headroom")

    def rebind_pages() -> None:
        for forward in forwards.values():
            if hasattr(forward, "rebind_pages"):
                forward.rebind_pages(pages)

    if config.compile_decoder and binds_pages:
        from b12x.preparation import compile_only_launches

        with compile_only_launches():
            pool.replace_pages(pages, metadata_mode=deferred_mode())
            for name, forward in forwards.items():
                if signatures[name].kind in _COMPILED_KINDS and hasattr(forward, "rebind_pages"):
                    forward.rebind_pages(pages)

    def materialize_cache() -> None:
        with phase(progress, "Allocate KV cache") as stage:
            if core_storage is not None:
                core_storage.grow("KV_PAGES", pages)
            elif virtual_pages is not None:
                virtual_pages.grow("KV_PAGES", pages)
            else:
                pool.replace_pages(pages)
                rebind_pages()
            pool.memory_capacity[1] = pages
            stage.update(f"{pages * page_bytes / (1 << 30):.2f} GiB per GPU · {pages * config.page_tokens:,} tokens")
            for graph in trials.values():
                graph.reset()
            trials.clear()
            torch.cuda.empty_cache()
        memory("after KV allocation")

    from hyperflare_recipes.components.pdl_compile import pdl_compile_options

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=collective,
        coordinator=coordinator,
        compile_decoder=config.compile_decoder,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize_cache,
        warmup_storage=core_storage,
        compile_options=pdl_compile_options(device),
        compile_kinds=_COMPILED_KINDS,
        retain_forwards=True,
    )
    if core_storage is not None and config.stream_overlap and config.retain_graphs:
        for graph in graphs.values():
            if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
                graph._flare_instantiation_flags = 9

    kv_bytes = pages * page_bytes
    breakdown = _memory_breakdown(
        device,
        weights=weights.allocated_bytes,
        continuation=pool.backing.nbytes,
        kv=kv_bytes,
        operator_scratch=arena.nbytes,
        decoder_scratch=_tensor_bytes(prefill_storage, decoder_storage),
        collective=collective,
        headroom=config.headroom_bytes,
        compiled_reservation=(
            sum(sig.kind in _COMPILED_KINDS for sig in signatures.values()) * COMPILED_FORWARD_BYTES
            if integrated and config.compile_decoder and core_storage is None
            else 0
        ),
    )
    report("memory breakdown (MiB): " + ", ".join(f"{k}={v >> 20}" for k, v in breakdown.items()))
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    free, total = torch.cuda.mem_get_info(device)
    memory_report = {
        "rank": rank,
        "world_size": shard.world_size,
        "device": config.devices[rank],
        "weights_bytes": weights.allocated_bytes,
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "pages": pages,
        "page_bytes": kv_bytes // pages,
        "kv_bytes": kv_bytes,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs),
        "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "page_tokens": config.page_tokens,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning,
        "compiled_decoder": config.compile_decoder,
        "breakdown": breakdown,
        "state_row_bytes": pool.backing.nbytes // max(1, state_rows + 1),
        "packed_prefill": config.packed_prefill,
        "packed_prefill_shapes": config.packed_prefill_shapes,
    }

    assets = {"tokenizer": verified_file_asset(snapshot / "tokenizer.json")}
    if template is not None:
        assets["chat_template"] = template
    generation = json.loads((snapshot / "generation_config.json").read_text())
    eos_raw = generation["eos_token_id"]
    eos_token_ids = [eos_raw] if isinstance(eos_raw, int) else list(eos_raw)
    cache_regions = mla_history_regions(
        buffers,
        pool.decoder.layers,
        page_tokens=config.page_tokens,
        replicated=True,
    )
    server_config = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": config.page_tokens,
        "frontend": prepare_frontend(
            snapshot,
            eos_token_ids=eos_token_ids,
            image_spec=BAILING_IMAGE_SPEC if vision_state is not None else None,
            preprocessor=snapshot / "preprocessor_config.json",
        ),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": prepare_contract(
            signatures,
            buffers,
            pool,
            page_tokens=config.page_tokens,
            draft_lag=0 if config.drafting else None,
            regions=cache_regions,
            image_slots=config.image_concurrency,
            copy_drafting=bool(config.drafting and config.copy_drafting),
        ),
    }
    if config.drafting:
        copy_widths = config.copy_draft_widths
        exported_spec_widths = (
            tuple(sorted({*config.speculative_widths, *copy_widths}))
            if copy_widths
            else config.speculative_widths
        )
        exported_spec_cap = max(
            speculative_token_capacity(
                config.max_active,
                max(config.speculative_widths),
                config.speculative_token_capacity,
            ),
            max(copy_widths, default=0),
        )
        server_config.update(
            speculative_widths=exported_spec_widths,
            speculative_token_capacity=exported_spec_cap,
            speculative_fixed_width=config.speculative_fixed_width,
        )
        memory_report.update(
            draft_prefix_selection=config.draft_prefix_selection,
            speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            packed_speculative_graphs=len(config.packed_speculative_shapes),
            speculative_round_shapes=config.speculative_round_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            vocabulary_parallel_sampling=use_vp_sampling,
            copy_drafting=config.copy_drafting,
            copy_draft_widths=copy_widths,
        )
    resources = (
        weights,
        pool,
        requests,
        inputs,
        admission,
        commands,
        arena,
        forwards,
        decoders,
        decoder_storage,
        prefill_storage,
        scratch,
        metadata,
        compiled,
        stream,
        graph_pool,
        session,
        collective,
        prefill_collective,
        vocabulary_collective,
        sampling_collective,
        logprob_collective,
        result_collective,
        *verification_sampling_collectives.values(),
        coordinator,
        speculation,
        copy_inputs,
        confidence,
        vision_state,
        vision_inputs,
        vision_prefill,
        vision_storage,
        vision_owners,
    )
    rebuild_components = {
        "embedding": "embedding",
        "norm": "norm",
        "head": "head",
        "vision": "vision",
        "dspark": "dspark",
    }
    close_resources = tuple(
        dict.fromkeys(
            item
            for item in (
                virtual_pages,
                sampling_collective,
                logprob_collective,
                *verification_sampling_collectives.values(),
                result_collective,
                prefill_collective,
                vocabulary_collective,
                collective,
            )
            if item is not None
        )
    )
    model = PreparedModel(
        rebuild_weights=declare_weights(weights, components=rebuild_components),
        device=config.devices[rank],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        resources=resources,
        session=session,
        forwards={name: compiled.get(name, forward) for name, forward in forwards.items()},
        export_zero_ranges=completion.zero_ranges(),
        close_resources=close_resources,
        server_config=server_config,
        memory_report=memory_report,
    )
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    return model
