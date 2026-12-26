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
)
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.image_specs import BAILING_IMAGE_SPEC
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
    parallel_speculative_shapes,
    request_capacity,
    serving_modes,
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
) -> int:
    """Compute per-rank RoCEv2 gather staging bytes for multi-host SM121 (DGX Spark GB10) Orbit."""
    vocab_gather = sample_rows * (VOCABULARY // world_size) * 2
    if not context_parallel:
        return vocab_gather
    rows = sample_rows if decode_tokens is None else max(sample_rows, decode_tokens)
    head_gather = rows * (64 // world_size) * 576 * 2
    cand_gather = rows * 2048 * 2
    return max(vocab_gather, head_gather, cand_gather)


def build_graph_input_fields(
    base_inputs: tuple[str, ...],
    *,
    kind: str,
    vision_enabled: bool,
    admission_fields: tuple[str, ...] = (),
    command_fields: tuple[str, ...] = (),
    vision_input_fields: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Build exact per-graph-kind semantic upload field tuples for ``GraphSignature``.

    - ``prefill`` / ``terminal_prefill``: include ``prefill_positions`` (from ``base_inputs``),
      ``sampling_grammar_mask``, and (when vision is enabled) ``vision_token_indices`` +
      ``vision_feature_slot``.
    - ``decode``: exclude ``token_ids``, ``query_lengths``, and ``prefill_positions``.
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
        return tuple(
            field_name
            for field_name in base_inputs
            if field_name not in ("token_ids", "prefill_positions")
        )
    if kind == "resume":
        return (*row_inputs, "sampling_grammar_mask")
    if kind in ("init", "restore", "snapshot"):
        lead = row_inputs if kind == "snapshot" else ("request_state_rows", *admission_fields)
        return (*lead, "page_tables", *command_fields)
    raise ValueError(f"unsupported Ling-3.3-Flash graph kind: {kind!r}")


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
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        if not self.drafting:
            return ()
        return parallel_speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
            self.speculative_graph_budget or 32,
            fixed_width=self.speculative_fixed_width,
        )

    @property
    def draft_tokens(self) -> int:
        return max(self.speculative_widths) - 1 if self.drafting else 0

    @property
    def decode_tokens(self) -> int:
        return max((p for _, _, p in self.speculative_round_shapes), default=self.request_capacity)

    @property
    def decode_samples(self) -> int:
        return max((b * w for b, w, _ in self.speculative_round_shapes), default=self.request_capacity)

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w, _ in self.speculative_round_shapes), default=1)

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
        state_rows = snapshots + slots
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
        if coordinator is not None and coordinator.spans_hosts:
            # Multi-host DGX Spark (SM121) 4x TP4 RoCEv2 Orbit.
            decode_cap = max(slots, config.decode_tokens)
            draft_rows = slots * weights.config.draft.block_size if config.drafting else 0
            gather_rows = max(slots, config.decode_samples, draft_rows)
            gather_bytes = compute_roce_gather_bytes(
                world_size,
                gather_rows,
                context_parallel=False,
                decode_tokens=decode_cap,
            )
            collective = prefill_collective = vocabulary_collective = create_roce_runtime(
                group,
                device,
                max_tokens=decode_cap,
                pipe_tokens=config.token_capacity,
                hidden_size=model_config.hidden_size,
                gather_bytes=gather_bytes,
                ring=config.roce_ring,
                ring_open=config.roce_chain,
                core_storage=core_storage,
                varlen_bytes=0,
            )
        elif group is not None:
            ar_tokens = max(
                slots,
                config.decode_tokens,
                max((c for c in config.prefill_capacities if c < _DMA_PREFILL_TOKENS), default=1),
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
            draft_rows = slots * weights.config.draft.block_size if config.drafting else 0
            vocabulary_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=max(slots, config.decode_samples, draft_rows),
                columns=VOCABULARY,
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
        prefill_storage = DecoderScratch.allocate(
            config.prefill_chunk_size,
            blocks,
            "prefill",
            device,
            shard=shard,
            sample_rows=1,
        )
        decoder_storage = DecoderScratch.allocate(
            max(slots, config.decode_tokens),
            blocks,
            "decode",
            device,
            shard=shard,
            sample_rows=max(slots, config.decode_samples),
        )
        speculation = None
        if config.drafting:
            from .dspark import SpeculativePreparation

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
            )

    modes = serving_modes(config.drafting, config.mtp_only)
    terminal_capacities = set(
        terminal_prefill_capacities(
            config.prefill_capacities,
            has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
        )
    )
    graph_count = (
        len(modes) * prefill_graph_count(config.prefill_capacities, None, terminal=terminal_capacities)
        + len(config.speculative_round_shapes)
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
            packed: int = 0,
        ):
            forwards[name] = function
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed,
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

        if speculation is not None:
            from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

            spec_fields = build_graph_input_fields(
                forward_inputs,
                kind="speculative",
                vision_enabled=vision_enabled,
            )
            for batch_cap, width, packed in sorted(
                config.speculative_round_shapes, key=lambda x: (x[2], x[0]), reverse=True
            ):
                name = f"speculative{batch_cap}x{width}-tokens{packed}"
                forward = PreparedParallelDraftRound(
                    speculation,
                    batch_cap,
                    width,
                    name,
                    target_token_capacity=packed,
                    fuse_decode_prologue=True,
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
                    packed=packed,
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
        ),
    }
    if config.drafting:
        server_config.update(
            speculative_widths=tuple(sorted({w for _, w, _ in config.speculative_round_shapes})),
            speculative_token_capacity=speculative_token_capacity(
                config.max_active,
                max(config.speculative_widths),
                config.speculative_token_capacity,
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )
        memory_report.update(
            speculative_round_shapes=config.speculative_round_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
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
        coordinator,
        speculation,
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
    close_resources = (
        *(() if virtual_pages is None else (virtual_pages,)),
        *(
            runtime
            for runtime in (prefill_collective, vocabulary_collective, collective)
            if runtime is not None
        ),
    )
    return PreparedModel(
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
