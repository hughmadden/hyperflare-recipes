# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a single-GPU dense Qwen text and image graph catalog with device-resident state."""

import contextlib
from dataclasses import dataclass, field, fields as dataclass_fields, replace
from functools import partial
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
    scored_prefill_capacities,
    terminal_prefill_capacities as _terminal_prefill_capacities,
)

from ignition.components.capacity import (
    parallel_speculative_shapes, batch_capacities, prefill_capacities,
    request_capacity, speculative_token_capacity, serving_modes,
)
from hyperflare_recipes.components.mixed_batch import (
    MixedInitPartitions,
    PreparedMixedBatch,
    PreparedMixedGeneration,
    mixed_catalog_shapes,
    mixed_forward_inputs,
    mixed_graph_name,
    mixed_sample_rows,
    mixed_token_capacity,
    non_mixed_forward_inputs,
)
from hyperflare_recipes.components.packed_prefill import (
    packed_prefill_graph_name,
    packed_prefill_max_batch,
    packed_prefill_max_tokens,
    packed_prefill_shapes as _packed_prefill_shapes,
    require_packed_prefill_support,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, RotaryBatchInputs, prepare_batch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_result_broadcast_runtime,
)
from hyperflare_recipes.components.image_specs import QWEN38_DENSE_IMAGE_SPEC, QUOKKA_IMAGE_SPEC
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import annotated_template_asset, prepare_frontend
from ignition.preparation import runtime_core_pb2 as contract_proto
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.selection import BenchmarkSelection
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.progress import phase

from ignition.components.vision_state import PrefillVisionInputs, VisionState
from hyperflare_recipes.recipes.qwen38.vision import PreparedVision, VisionMetadata, VisionScratch

from hyperflare_recipes.components.parallel import TensorParallelShard
from .config import (
    PAGE_TOKENS,
    QUOKKA_ARCHITECTURE,
    QUOKKA_ARCHITECTURES,
    QWEN38_DENSE_ARCHITECTURE,
)
from .contract import PATCH_CAPACITIES, prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch, make_trellis_workspace
from .pool import (
    ContinuationPool,
    continuation_layout,
    normalize_kv_cache_dtype,
    page_bytes,
)
from .vision_state import (
    FEATURES, IMAGE_TOKEN_ID, PreparedVisionGeneration, VisionInputs, vision_math_mode,
)
from .weights import ModelWeights
from .recipe import (
    QUOKKA_RECIPE,
    QUOKKA_VALID_VOCABULARY,
    QuokkaParameters,
    Qwen38DenseParameters,
    RECIPE,
)
from ignition.parameters import VisionParameters
from ignition.preparation.bootstrap import BasePreparationConfig


def _default_parameters() -> Qwen38DenseParameters:
    return replace(
        RECIPE.parameters,
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
    )


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Qwen38DenseParameters | QuokkaParameters = field(default_factory=_default_parameters)
    device: int = 0
    devices: tuple[int, ...] | None = None
    hosts: tuple[str, ...] | None = None
    benchmark_selection: BenchmarkSelection | None = None
    draft_snapshot: Path | None = None
    checkpoint_architecture: str | None = None

    @property
    def is_quokka(self) -> bool:
        return isinstance(self.parameters, QuokkaParameters)

    @property
    def world_size(self) -> int:
        return 1 if self.devices is None else len(self.devices)

    @property
    def architecture(self) -> str:
        if self.is_quokka:
            architecture = self.checkpoint_architecture or QUOKKA_ARCHITECTURE
            if architecture not in QUOKKA_ARCHITECTURES:
                raise ValueError(f"unsupported Matilda Quokka architecture: {architecture!r}")
            return architecture
        if self.checkpoint_architecture not in (None, QWEN38_DENSE_ARCHITECTURE):
            raise ValueError(
                f"Qwen dense preparation requires {QWEN38_DENSE_ARCHITECTURE}, got {self.checkpoint_architecture!r}"
            )
        return QWEN38_DENSE_ARCHITECTURE

    @property
    def kv_cache_dtype(self) -> str:
        if isinstance(self.parameters, QuokkaParameters):
            return normalize_kv_cache_dtype(self.parameters.kv_cache_dtype)
        return "fp8_e4m3"

    @property
    def trellis_compute_dtype(self) -> str:
        if isinstance(self.parameters, QuokkaParameters):
            return self.parameters.trellis_compute_dtype
        return "bfloat16"

    @property
    def trellis_fused_siblings(self) -> bool:
        if isinstance(self.parameters, QuokkaParameters):
            return bool(self.parameters.trellis_fused_siblings)
        return True

    @property
    def row_buckets(self) -> tuple[int, ...]:
        """Activation row capacities of every captured graph with linear projections."""
        buckets = {self.prefill_chunk_size, self.decode_tokens, self.decode_samples,
                   request_capacity(self.max_active), 1}
        buckets.update(batch_capacities(self.max_active))
        buckets.update(prefill_capacities(self.prefill_chunk_size))
        if self.benchmark_selection is not None:
            buckets.update(self.benchmark_selection.batches)
            buckets.update(self.benchmark_selection.prefill_capacities(self.prefill_chunk_size))
        if self.prompt_logprobs:
            buckets.update(scored_prefill_capacities(self.prefill_chunk_size))
        for _, _, packed_tokens in self.packed_prefill_shapes:
            buckets.add(packed_tokens)
        for _, batch_rows, width, prefill_tokens in self.mixed_shapes:
            buckets.add(mixed_token_capacity(batch_rows, width, prefill_tokens))
        for batch, width, packed in self.speculative_round_shapes:
            buckets.update((batch, width, batch * width, packed))
        return tuple(sorted(value for value in buckets if type(value) is int and value > 0))

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    @property
    def draft_head_quantization(self) -> str | None:
        group = getattr(self.parameters, "draft_quantization", None)
        return None if group is None else group.draft_head_quantization

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill.enabled

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        if self.benchmark_selection is not None:
            return ()
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=request_capacity(self.max_active),
            prefill_chunk_size=self.prefill_chunk_size,
        )

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def mixed_prefill(self) -> bool:
        return self.parameters.mixed_prefill is not None and self.parameters.mixed_prefill.enabled

    @property
    def mixed_shapes(self) -> tuple[tuple[bool, int, int, int], ...]:
        if self.benchmark_selection is not None:
            return ()
        return mixed_catalog_shapes(
            self.parameters.mixed_prefill,
            max_concurrency=self.max_active,
            prefill_chunk=self.prefill_chunk_size,
            speculation=self.parameters.speculation,
        )

    @property
    def mixed_max_tokens(self) -> int:
        return max((mixed_token_capacity(b, w, p) for _, b, w, p in self.mixed_shapes), default=0)

    @property
    def mixed_max_samples(self) -> int:
        return max((mixed_sample_rows(b, w) for _, b, w, _ in self.mixed_shapes), default=0)

    def __post_init__(self):
        if not isinstance(self.parameters, (Qwen38DenseParameters, QuokkaParameters)):
            raise TypeError("Qwen 3.8 Dense PreparationConfig requires Qwen38DenseParameters or QuokkaParameters")
        if self.is_quokka:
            if self.draft_head_quantization is not None:
                raise ValueError("Matilda Quokka does not support draft head quantization")
            if self.mtp and self.draft_snapshot is None:
                raise ValueError("Matilda Quokka DFlash2 requires an explicit draft_snapshot directory")
            if not self.mtp and self.draft_snapshot is not None:
                raise ValueError("draft_snapshot requires enabled DFlash2 speculation")
            self.architecture
            self.kv_cache_dtype
            if self.architecture == QUOKKA_ARCHITECTURE and self.image_concurrency == 0:
                raise ValueError("Matilda Quokka Vision-ON preparation requires positive image slots")
        if self.devices is not None:
            if (not isinstance(self.devices, tuple)
                    or len(self.devices) not in (1, 2, 4)
                    or any(type(device) is not int or device < 0 for device in self.devices)):
                raise ValueError("dense preparation devices must be one, two, or four CUDA device ordinals")
            if self.hosts is not None:
                if (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices)
                        or any(not isinstance(host, str) for host in self.hosts)):
                    raise ValueError("dense preparation hosts must name one host per device")
                placements = tuple(zip(self.hosts, self.devices))
            else:
                placements = tuple(("", device) for device in self.devices)
            if len(set(placements)) != len(placements):
                raise ValueError("dense preparation devices must name distinct placements")
            if not self.is_quokka and len(self.devices) != 1:
                raise ValueError("Qwen dense preparation supports one local GPU")
        elif self.hosts is not None:
            raise ValueError("dense preparation hosts require matching devices")
        if self.benchmark_selection is not None and self.is_quokka:
            raise ValueError("Matilda Quokka preparation does not support benchmark selection")
        if self.mtp_only and (not self.mtp
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.speculative_widths and max(self.speculative_widths) > 16:
            raise ValueError("Qwen dense supports at most fifteen draft tokens")
        request_capacity(self.max_active)
        selection = self.benchmark_selection
        if type(self.image_concurrency) is not int or self.image_concurrency < 0:
            raise ValueError("image concurrency must be a non-negative integer")
        if selection is not None and self.image_concurrency:
            raise ValueError("benchmark preparation prepares text graphs only and takes no image slots")
        if self.image_concurrency:
            from ignition.components.capacity import image_capacity

            image_capacity(self.max_active, self.image_concurrency)
        if selection is not None:
            if (not self.mtp and not selection.prefill_chunk) or self.prompt_logprobs:
                raise ValueError("benchmark preparation requires speculative unscored text graphs")
            if selection.max_batch > self.max_active or (not selection.prefill_chunk and not selection.speculation_study
                    and not set(selection.selected_verification_widths) <= set(self.speculative_widths)):
                raise ValueError("benchmark shapes exceed the configured request or width capacities")
            if selection.required_context > self.context:
                raise ValueError("benchmark workload and output allowance must fit the context")
            if selection.prefill_chunk and selection.prefill_chunk != self.prefill_chunk_size:
                raise ValueError("benchmark chunk must match the prepared prefill chunk")
            if (not selection.prefill_chunk and self.speculative_token_capacity is not None
                    and selection.max_batch * selection.width > self.speculative_token_capacity):
                raise ValueError("benchmark shapes exceed the speculative token capacity")
        if not PAGE_TOKENS <= self.context <= 262144 or self.context % PAGE_TOKENS:
            raise ValueError("Qwen dense context must be 128-aligned in [128,262144]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("Qwen dense prefill chunk must be 128-aligned and fit the context")
        require_packed_prefill_support(self.packed_prefill)
        if self.mixed_prefill and self.mtp:
            raise ValueError("--mixed-prefill on qwen38_dense requires --no-speculation")
        if self.mixed_prefill and self.benchmark_selection is not None:
            raise ValueError("benchmark preparation does not support --mixed-prefill")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if type(self.mtp) is not bool:
            raise TypeError("MTP selection must be a boolean")
        if type(self.online_mxfp8) is not bool:
            raise TypeError("online MXFP8 selection must be a boolean")
        if self.draft_head_quantization not in (None, "mxfp8", "nvfp4"):
            raise ValueError("draft head quantization must be mxfp8 or nvfp4")
        if self.draft_head_quantization is not None and not self.mtp:
            raise ValueError("draft head quantization requires DFlash2")
        if self.mtp and self.draft_snapshot is None:
            raise ValueError("Qwen DFlash2 preparation requires a draft checkpoint")
        parallel_speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity,
            self.speculative_graph_budget or 64, fixed_width=self.speculative_fixed_width)
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared catalog")

    @property
    def speculative_round_shapes(self):
        if self.benchmark_selection is not None:
            if self.benchmark_selection.speculation_study:
                return ((1, 8, 8),)
            return self.benchmark_selection.speculative_round_shapes
        return (parallel_speculative_shapes(self.max_active, self.speculative_widths,
            self.speculative_token_capacity, self.speculative_graph_budget or 64,
            fixed_width=self.speculative_fixed_width) if self.mtp else ())

    @property
    def speculative_shapes(self):
        return tuple(sorted({(b, w) for b, w, _ in self.speculative_round_shapes}))

    @property
    def verification_width(self):
        return max(self.speculative_widths) if self.mtp else 1

    @property
    def decode_tokens(self):
        if self.benchmark_selection is not None and self.benchmark_selection.speculation_study:
            return self.benchmark_selection.width
        return max((p for _, _, p in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def decode_samples(self):
        samples = max((b * w for b, w, _ in self.speculative_round_shapes), default=request_capacity(self.max_active))
        if self.benchmark_selection is not None and self.benchmark_selection.speculation_study:
            return max(samples, self.benchmark_selection.width)
        return samples

    @property
    def completion_token_capacity(self):
        return max((width for _, width, _ in self.speculative_round_shapes), default=1)


def session_identity(*, config, headers, draft, draft_headers, draft_block_size, study_widths,
                     online_mxfp8, draft_head_quantization, vision=None,
                     architecture=None, relay_after_layer=None, kv_cache_dtype=None,
                     trellis_compute_dtype=None, trellis_fused_siblings=None):
    """Tuning identity of one preparation.

    ``vision`` is the prepared image declaration, or ``None`` for a text-only
    preparation. A text-only identity has no ``vision`` entry and names the
    version-1 graph inputs; an image identity records its slots and patch
    capacities and names the version-2 graph inputs, which add prompt positions
    and vision graphs.
    """
    is_quokka = architecture in QUOKKA_ARCHITECTURES
    contract_name = (
        "quokka.graph-inputs.v1" if is_quokka
        else "qwen38-dense.graph-inputs.v1" if vision is None
        else "qwen38-dense.graph-inputs.v2"
    )
    return hashlib.sha256(json.dumps({
        "config": config, "headers": headers,
        "draft": draft,
        "draft_headers": draft_headers,
        "draft_block_size": draft_block_size,
        **({} if not study_widths else {"speculation_study_blocks": study_widths}),
        "online_mxfp8": online_mxfp8,
        "draft_head_quantization": draft_head_quantization,
        **({} if vision is None else {"vision": vision}),
        **({} if architecture is None else {"architecture": architecture}),
        **({} if relay_after_layer is None else {"relay_after_layer": relay_after_layer}),
        **({} if kv_cache_dtype is None else {"kv_cache_dtype": kv_cache_dtype}),
        **({} if trellis_compute_dtype is None else {"trellis_compute_dtype": trellis_compute_dtype}),
        **({} if trellis_fused_siblings is None else {"trellis_fused_siblings": bool(trellis_fused_siblings)}),
        "contract": contract_name}, sort_keys=True).encode()).hexdigest()


def _declared_weight_roots(weights):
    """One semantic root per decoder layer: its canonical module and prepared projections.

    A single `projections` payload would hold every layer's packed projections,
    so one layer's change would rename the whole model. Each layer's prepared
    projections are grouped with that layer instead; keys are matched by their
    declared `layers.N.` prefix here, never by native path inference.
    """
    roots = {'embedding': weights.tree.embed_tokens, 'norm': weights.tree.norm,
             'head': weights.head, 'draft': weights.draft, 'draft_head': weights.draft_head}
    relay = getattr(weights, 'relay', None)
    if relay is not None:
        roots['relay'] = relay
    vision = getattr(weights, 'vision', None)
    if vision is not None:
        roots['vision'] = vision
    components = {name: name for name in roots}
    prepared = dict(weights.projections)
    for index, layer in enumerate(weights.tree.layers):
        prefix = f'layers.{index}.'
        owned = {name: value for name, value in prepared.items() if name.startswith(prefix)}
        for name in owned:
            del prepared[name]
        group = f'layer-{index:03d}'
        roots[group] = (layer, owned)
        components[group] = group
    if prepared:
        raise ValueError(f"unassigned prepared projections: {sorted(prepared)}")
    return roots, components


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank=0, group=None, progress=None, core_storage=None):
    active_recipe = QUOKKA_RECIPE if config.is_quokka else RECIPE
    PreparedContext = SpeculativePreparation = None
    if config.mtp:
        from hyperflare_recipes.components.dflash2 import PreparedContext
        from .dflash import SpeculativePreparation

    snapshot = Path(snapshot).resolve()
    devices = config.devices
    world_size = 1 if devices is None else len(devices)
    shard = TensorParallelShard(rank, world_size)
    if rank != shard.rank or not 0 <= rank < world_size:
        raise ValueError(f"tensor-parallel rank {rank} lies outside world size {world_size}")
    if (world_size > 1) != (group is not None):
        raise ValueError("Qwen dense tensor-parallel preparation requires an established control group exactly when more than one rank prepares")
    device_id = config.device if devices is None else devices[rank]
    device = torch.device("cuda", device_id)
    torch.cuda.set_device(device)
    if (config.is_quokka and config.kv_cache_dtype == "nvfp4_4o6kv"
            and tuple(torch.cuda.get_device_capability(device)) not in ((12, 0), (12, 1))):
        raise ValueError("Matilda Quokka --kv-cache-dtype nvfp4_4o6kv requires SM120 or SM121 GPUs")
    draft_snapshot = Path(config.draft_snapshot).resolve() if config.mtp else None
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        if config.mtp:
            from hyperflare_recipes.components.model import validate_max_position_embeddings

            validate_max_position_embeddings(draft_snapshot, config.context, recipe="Qwen3.8 Dense DFlash2")
        draft_headers = ([s.header_sha256 for s in inspect_indexed_checkpoint(draft_snapshot).shards]
                         if config.mtp else [])
    transient = (contextlib.nullcontext() if core_storage is None else core_storage.transient())
    with transient:
        weights = ModelWeights.load(manifest, device, progress=progress, mtp=config.mtp,
            draft_snapshot=draft_snapshot, online_mxfp8=config.online_mxfp8,
            draft_head_quantization=config.draft_head_quantization,
            vision=config.image_concurrency > 0, architecture=config.architecture,
            shard=shard, trellis_compute_dtype=config.trellis_compute_dtype,
            trellis_fused_siblings=config.trellis_fused_siblings)
    release_unused()
    valid_vocabulary = (
        getattr(weights.config, "valid_vocabulary", QUOKKA_VALID_VOCABULARY)
        if config.is_quokka else None
    )
    study_widths = (() if config.benchmark_selection is None
                    else config.benchmark_selection.selected_study_widths)
    verification_width = max((config.verification_width, *study_widths))
    patches = PATCH_CAPACITIES if config.image_concurrency else ()
    kv_cache_dtype = config.kv_cache_dtype
    layout = continuation_layout(weights.config, mtp=config.mtp,
        verification_width=verification_width, rotary_offset=bool(patches),
        kv_cache_dtype=kv_cache_dtype, world_size=shard.world_size)
    bytes_per_page = page_bytes(weights.config, mtp=config.mtp, kv_cache_dtype=kv_cache_dtype)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete Qwen dense continuation")
    slots, blocks = request_capacity(config.max_active), config.context // PAGE_TOKENS
    shapes = config.speculative_shapes
    decode_tokens = config.decode_tokens
    state_rows = slots + snapshots
    pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    coordinator = CollectivePreparation(group) if group is not None else None
    ipc = None if core_storage is None else core_storage.peer_storage
    collective = vocabulary_collective = hidden_gather = shortlist_gather = result_runtime = None
    if group is not None:
        if coordinator.spans_hosts:
            raise ValueError("Qwen dense tensor-parallel preparation supports single-host ranks")
        draft_rows = slots * verification_width if config.mtp else 0
        collective = create_all_reduce_runtime(
            group, device, max_tokens=max(*config.row_buckets, draft_rows), hidden_size=weights.config.hidden, ipc=ipc,
        )
        sample_rows = max(slots, config.decode_samples, config.mixed_max_samples, draft_rows, 1)
        vocabulary_collective = create_all_gather_runtime(
            group, device, max_rows=sample_rows,
            columns=weights.config.local_vocabulary * shard.world_size, ipc=ipc,
        )
        if config.mtp:
            from hyperflare_recipes.components.draft_sampling import (
                PreparedDraftBlockBroadcast,
                PreparedDraftDistribution,
            )
            from hyperflare_recipes.components.speculation import SpeculativeAcceptance

            hidden_rows = max(
                sample_rows,
                draft_rows,
                min(config.prefill_chunk_size, weights.config.draft.attention.window),
            )
            hidden_gather = create_all_gather_runtime(
                group, device, max_rows=hidden_rows, columns=weights.config.hidden, ipc=ipc,
            )
            shortlist_top_k = weights.config.draft.text["dflash_config"]["selector_top_k"]
            shortlist_cols = ((shortlist_top_k * 4 + 63) // 64) * 64
            shortlist_gather = create_all_gather_runtime(
                group, device, max_rows=draft_rows, columns=shortlist_cols * shard.world_size, ipc=ipc,
            )
            result_layouts = (
                dict(
                    sampled=((slots,), torch.int64),
                    valid=((slots,), torch.bool),
                    maximum=((slots,), torch.float32),
                    mass=((slots, 1), torch.float32),
                ),
                SpeculativeAcceptance.broadcast_layout(slots, verification_width),
            )
            if verification_width > 1:
                result_layouts += (
                    PreparedDraftDistribution.broadcast_layout(slots),
                    PreparedDraftBlockBroadcast.broadcast_layout(slots, verification_width - 1),
                )
            result_runtime = create_result_broadcast_runtime(group, device, layouts=result_layouts, ipc=ipc)
    row_buckets = config.row_buckets
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(weights.config, state_rows + 1, pages, device,
            mtp=config.mtp, verification_width=verification_width, rotary_offset=bool(patches),
            kv_cache_dtype=kv_cache_dtype, world_size=shard.world_size,
            storage=core_storage, maximum_pages=total_memory // bytes_per_page,
            maximum_rows=total_memory // layout.row_bytes, backed_slots=min(state_rows + 1, 1 + 2 * slots))
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = (RotaryBatchInputs if patches else BatchInputs).allocate(
            max(config.prefill_chunk_size, decode_tokens, config.mixed_max_tokens, slots),
            blocks,
            device,
            capacity=slots,
            mixed=config.mixed_prefill,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        mixed_completions = (completion.private(), completion.private()) if config.mixed_shapes else None
        identity = session_identity(config=weights.config.text,
            headers=[s.header_sha256 for s in manifest.shards],
            draft=None if weights.config.draft is None else weights.config.draft.text,
            draft_headers=draft_headers,
            draft_block_size=config.verification_width if config.mtp else None,
            study_widths=study_widths, online_mxfp8=config.online_mxfp8,
            draft_head_quantization=config.draft_head_quantization,
            vision=(None if not patches else {"image_slots": config.image_concurrency,
                                              "patch_capacities": patches}),
            **({"architecture": weights.config.architecture,
                "relay_after_layer": weights.config.relay_after_layer,
                "kv_cache_dtype": kv_cache_dtype,
                "trellis_compute_dtype": config.trellis_compute_dtype,
                "trellis_fused_siblings": config.trellis_fused_siblings} if config.is_quokka else {}))
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=identity,
            workload_schema="quokka" if config.is_quokka else "qwen38-dense",
            numerical_policy="default", coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        register_benchmark_state(session, pool.reserved_backing, storage=pool.reserved_backing,
                                 restore=pool.clear_for_preparation)
        arena = ScratchArena(device)
        session.register_scratch(arena)
        trellis_workspace = make_trellis_workspace(weights, row_buckets, device=device)
        trellis_cache = {}
        prefill_storage = Scratch.allocate(
            config.prefill_chunk_size, max(1, config.packed_prefill_max_batch), weights.config, device
        )
        decode_storage = Scratch.allocate(decode_tokens, config.decode_samples, weights.config, device)
        vision_state = vision_inputs = vision_prefill = None
        if patches:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(
                max(config.prefill_chunk_size, config.mixed_max_tokens), device
            )
            vision_state = VisionState(inputs, vision_prefill, requests, image_token=IMAGE_TOKEN_ID,
                features=FEATURES, hidden=weights.config.hidden, image_slots=config.image_concurrency)
        buffers = dict(inputs.buffers(), **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers(),
            **({} if not patches else {**vision_inputs.buffers(), **vision_prefill.buffers()}))
        speculation = None
        if config.mtp and config.speculative_round_shapes:
            speculation = SpeculativePreparation(weights, pool, requests, inputs, decode_storage,
                completion=completion, frame=frame, sequence=sequence, session=session, workspace=arena,
                verification_width=config.verification_width,
                row_buckets=row_buckets, trellis_cache=trellis_cache, trellis_workspace=trellis_workspace,
                valid_vocabulary=valid_vocabulary, runtime=collective,
                vocabulary_runtime=vocabulary_collective, coordinator=coordinator,
                gather_runtime=hidden_gather, result_runtime=result_runtime,
                shortlist_runtime=shortlist_gather)
        study_owners = {}
        for study_width in study_widths:
            study_owners[study_width] = SpeculativePreparation(weights, pool, requests, inputs, decode_storage,
                completion=completion, frame=frame, sequence=sequence, session=session, workspace=arena,
                study_width=study_width,
                row_buckets=row_buckets, trellis_cache=trellis_cache, trellis_workspace=trellis_workspace,
                valid_vocabulary=valid_vocabulary, runtime=collective,
                vocabulary_runtime=vocabulary_collective, coordinator=coordinator,
                gather_runtime=hidden_gather, result_runtime=result_runtime,
                shortlist_runtime=shortlist_gather)
    scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group,
        ipc=ipc, runtime=collective, coordinator=coordinator)
    forwards, signatures = {}, {}
    prefill_sizes, batch_sizes = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    if config.benchmark_selection is not None:
        prefill_sizes = config.benchmark_selection.prefill_capacities(config.prefill_chunk_size)
        batch_sizes = config.benchmark_selection.batches
    terminal_capacities = _terminal_prefill_capacities(
        prefill_sizes, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
    )
    modes = (config.mtp,) if config.benchmark_selection is not None else serving_modes(config.mtp, config.mtp_only)
    prefill_only = config.benchmark_selection is not None and config.benchmark_selection.prefill_chunk
    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, tokens, fields, enabled, packed=0, prefill=0):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                prefill_capacity=prefill,
                packed_token_capacity=packed,
            )

        forward_inputs = non_mixed_forward_inputs(inputs)
        decode_inputs = non_mixed_forward_inputs(inputs, exclude=("prefill_positions",))
        mixed_inputs = mixed_forward_inputs(inputs)
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, sizes in prefill_modes(prefill_sizes, () if enabled or prefill_only else reversed(batch_sizes), scoring):
                for capacity in sizes:
                    variants = (
                        (("prefill", False), ("terminal_prefill", True))
                        if kind == "prefill" and capacity in terminal_capacities
                        else ((kind, True),)
                    )
                    for graph_kind, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        m = Metadata.allocate(capacity, rows, blocks, device)
                        scratch = (prefill_storage if mode == "prefill" else decode_storage).rows(capacity, rows)
                        prefill_vision = vision_state if mode == "prefill" else None
                        decoder = PreparedDecoder(mode_weights, scratch, m, pool, mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            vocabulary_runtime=vocabulary_collective, coordinator=coordinator,
                            runtime=collective, row_buckets=row_buckets, session=session, name=name, workspace=arena,
                            vision_state=prefill_vision, sample=sample,
                            trellis_cache=trellis_cache, trellis_workspace=trellis_workspace)
                        batch = prepare_batch(inputs, requests, m, mode=mode, shard=weights.shard, pool=pool,
                            input_vocabulary=valid_vocabulary,
                            validate_prefill=None if prefill_vision is None else prefill_vision.validate_prefill)
                        context = (partial(PreparedContext, runtime=hidden_gather, coordinator=coordinator,
                            compact_prefill=mode == "prefill") if enabled else None)
                        # Retain DFlash2 prefill absorption on non-terminal chunks so draft KV rings
                        # remain complete at any dynamically selected prefix checkpoint cut.
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=context, sample=sample, absorb_context=enabled,
                            valid_vocabulary=valid_vocabulary)
                        fields = forward_inputs if mode == "prefill" else decode_inputs
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1,
                            (*fields, *(vision_prefill.buffers() if prefill_vision is not None else ())), enabled)
            for batch_rows, req_tokens, packed_tokens in config.packed_prefill_shapes:
                name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                m = Metadata.allocate(
                    packed_tokens,
                    batch_rows,
                    blocks,
                    device,
                    samples=batch_rows,
                    max_query_tokens=req_tokens,
                )
                scratch = prefill_storage.rows(packed_tokens, batch_rows)
                decoder = PreparedDecoder(
                    mode_weights,
                    scratch,
                    m,
                    pool,
                    mode="prefill",
                    scoring=None,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    runtime=collective,
                    row_buckets=row_buckets,
                    session=session,
                    name=name,
                    workspace=arena,
                    vision_state=None,
                    sample=True,
                    trellis_cache=trellis_cache,
                    trellis_workspace=trellis_workspace,
                )
                batch = prepare_batch(
                    inputs,
                    requests,
                    m,
                    mode="prefill",
                    shard=weights.shard,
                    pool=pool,
                    input_vocabulary=valid_vocabulary,
                    validate_prefill=None,
                )
                context = partial(PreparedContext, runtime=hidden_gather, coordinator=coordinator, compact_prefill=False) if enabled else None
                forward = PreparedGeneration(
                    decoder,
                    batch,
                    completion,
                    frame,
                    sequence,
                    runtime=collective,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".generation",
                    workspace=arena,
                    context_factory=context,
                    sample=True,
                    absorb_context=enabled,
                    valid_vocabulary=valid_vocabulary,
                )
                add(name, forward, "terminal_prefill", batch_rows, req_tokens, forward_inputs, enabled, packed=packed_tokens)
        mixed_storage = None
        if config.mixed_shapes:
            max_mixed_tokens = max(
                mixed_token_capacity(batch_rows, width, prefill_tokens)
                for _, batch_rows, width, prefill_tokens in config.mixed_shapes
            )
            max_mixed_samples = max(
                mixed_sample_rows(batch_rows, width)
                for _, batch_rows, width, _ in config.mixed_shapes
            )
            mixed_storage = Scratch.allocate(max_mixed_tokens, max_mixed_samples, weights.config, device)
        for enabled, batch_rows, width, prefill_tokens in sorted(
            config.mixed_shapes,
            key=lambda shape: (mixed_token_capacity(shape[1], shape[2], shape[3]), shape[1], shape[2]),
            reverse=True,
        ):
            if width != 1:
                raise ValueError("Qwen 3.8 Dense MIXED graphs support width 1 only")
            name = mixed_graph_name(batch_rows, width, prefill_tokens)
            mixed_tokens = mixed_token_capacity(batch_rows, width, prefill_tokens)
            sample_count = mixed_sample_rows(batch_rows, width)
            m = Metadata.allocate(
                mixed_tokens,
                batch_rows,
                blocks,
                device,
                samples=sample_count,
                max_query_tokens=prefill_tokens,
            )
            scratch = mixed_storage.rows(mixed_tokens, sample_count)
            gdn_partitions = MixedInitPartitions.for_gdn(
                prompt_tokens=prefill_tokens,
                decode_rows=batch_rows,
                decode_tokens=batch_rows,
                prompt_scratch=prefill_storage.gdn,
                decode_scratch=decode_storage.gdn,
                device=device,
            )
            decoder = PreparedDecoder(
                replace(weights, draft=None),
                scratch,
                m,
                pool,
                mode="extend",
                scoring=None,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                runtime=collective,
                row_buckets=row_buckets,
                session=session,
                name=name,
                workspace=arena,
                vision_state=vision_state,
                sample=True,
                partitions=gdn_partitions,
                trellis_cache=trellis_cache,
                trellis_workspace=trellis_workspace,
            )
            mixed_batch = PreparedMixedBatch(
                inputs,
                requests,
                batch=batch_rows,
                width=1,
                prefill=prefill_tokens,
                blocks=blocks,
                shard=weights.shard,
                pool=pool,
                vision_state=vision_state,
                build_partitions=True,
            )
            prompt_completion, decode_completion = mixed_completions
            forward = PreparedMixedGeneration(
                decoder,
                mixed_batch,
                completion,
                prompt_completion,
                decode_completion,
                frame,
                sequence,
                runtime=collective,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                session=session,
                name=name + ".generation",
                save_last_hidden=True,
                pass_partitions=True,
                valid_vocabulary=valid_vocabulary,
            )
            fields = (*mixed_inputs, *(vision_prefill.buffers() if vision_prefill is not None else ()))
            add(name, forward, "mixed", batch_rows, 1, fields, enabled, prefill=prefill_tokens)
        vision_owners = ()
        if patches:
            vision_fields = (*vision_inputs.buffers(), "vision_feature_slot")
            from transformers import Qwen3_5VisionConfig, Qwen3_5VisionModel

            owners = []
            vision_config = {**weights.config.vision, "model_type": "qwen3_5_vision"}
            for capacity in reversed(patches):
                s = VisionScratch.allocate(capacity, device, weights.config.vision["out_hidden_size"])
                with torch.device("meta"):
                    module = Qwen3_5VisionModel(Qwen3_5VisionConfig.from_dict(vision_config))
                module.eval().requires_grad_(False)
                encoder = PreparedVision(module, s, VisionMetadata.allocate(capacity, 1, device), weights.vision,
                    session=session, name=f"vision{capacity}", projection_workspace=arena, attention_workspace=arena,
                    math_mode=vision_math_mode(device))
                encoder.functional(session=session)
                add(f"vision{capacity}", PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion,
                    frame, sequence), "vision", 1, capacity, vision_fields, None)
                owners.append(encoder)
            del s
            vision_owners = tuple(owners)
        if speculation is not None:
            for batch, width, packed in sorted(config.speculative_round_shapes,
                    key=lambda shape: (shape[2], shape[0]), reverse=True):
                name = f"speculative{batch}x{width}p{packed}"
                forward = speculation.round(batch, width, name, target_token_capacity=packed)
                add(name, forward, "speculative", batch, width, decode_inputs, True, packed)
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in reversed(batch_sizes):
                if not prefill_only:
                    name = f"resume{capacity}" + suffix
                    forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                        rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator, session=session, name=name, activation_mode="auto", workspace=arena,
                        valid_vocabulary=valid_vocabulary)
                    add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled)
                for mode in (("init",) if prefill_only else ("init", "restore", "snapshot")):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name, capacity=capacity,
                        admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1,
                        (*fields, "page_tables", *commands.buffers()), enabled)
    studies = {}
    if study_owners:
        from ignition.bench.study import SpeculationStudy

        studies = {width: SpeculationStudy(owner, width)
                   for width, owner in study_owners.items()}
    for owner in (() if speculation is None else (speculation,)) + tuple(study_owners.values()):
        owner.release_examples()
    del prefill_storage, decode_storage, mixed_storage, m, scratch
    tune_transient = (contextlib.nullcontext() if core_storage is None else core_storage.transient())
    with phase(progress, "Prepare and tune kernels") as stage, tune_transient:
        tuning = session.tune(show_progress=progress is not None, console=stage.console)
    arena.release_preparation()
    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device,
        stream=stream, pool=graph_pool, collective=collective, coordinator=coordinator,
        compile_decoder=config.compile_decoder, progress=progress, cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs, materialize=pool.clear_for_preparation, warmup_storage=core_storage,
        compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "mixed", "init", "restore", "snapshot", "vision"))
    for study in studies.values():
        study.capture(session=session, device=device, stream=stream, pool=graph_pool,
            compile_decoder=config.compile_decoder, progress=progress, cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs, materialize=pool.clear_for_preparation, warmup_storage=core_storage)
    observers = None
    if config.benchmark_selection is not None:
        from ignition.bench.observations import capture_observers

        selected = {name: forward for name, forward in forwards.items()
                    if signatures[name].kind in ("prefill", "terminal_prefill", "speculative")}
        observers = capture_observers(selected, signatures, session=session, device=device,
            stream=stream, pool=graph_pool, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=pool.clear_for_preparation, warmup_storage=core_storage)
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()
    assets = {"tokenizer": verified_file_asset(snapshot / "tokenizer.json")}
    assets["chat_template"] = annotated_template_asset(
        (snapshot / "chat_template.jinja").read_bytes(), Path(__file__).parents[1] / "qwen38" / "assets" / "chat_template.patch.json")
    eos = weights.config.text["eos_token_id"]
    tokenizer = json.loads((snapshot / "tokenizer_config.json").read_text())
    eos_text = tokenizer["eos_token"]
    if isinstance(eos_text, dict):
        eos_text = eos_text["content"]
    from tokenizers import Tokenizer
    tokenizer_eos = Tokenizer.from_file(str(snapshot / "tokenizer.json")).token_to_id(eos_text)
    if tokenizer_eos is None:
        raise ValueError(f"tokenizer.json does not define eos_token {eos_text!r}")
    eos_ids = list(dict.fromkeys([*(eos if isinstance(eos, list) else [eos]), tokenizer_eos]))
    image_spec = (QUOKKA_IMAGE_SPEC if config.is_quokka else QWEN38_DENSE_IMAGE_SPEC) if patches else None
    frontend = prepare_frontend(snapshot, eos_token_ids=eos_ids, image_spec=image_spec)
    server_config = dict(identity=identity, model_id=snapshot.name, max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size, pages=pages, state_rows=state_rows, snapshots=snapshots,
        page_tokens=PAGE_TOKENS, frontend=frontend,
        sampling_defaults=active_recipe.sampling_defaults.as_dict(), assets=assets,
        model_contract=prepare_contract(signatures, buffers, pool, vocabulary=vocabulary,
            image_slots=config.image_concurrency, world_size=shard.world_size,
            kv_cache_dtype=kv_cache_dtype))
    if config.mtp and config.speculative_round_shapes:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_fixed_width=config.speculative_fixed_width,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity))
    if config.benchmark_selection is not None:
        pages = max(pages, config.benchmark_selection.physical_pages(PAGE_TOKENS))
        if core_storage is not None:
            core_storage.grow("KV_PAGES", pages)
        pool.memory_capacity[1] = pages
        pool.clear_for_preparation()
        server_config["pages"] = pages
        torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(rank=rank, world_size=shard.world_size, device=device_id, weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0, offloaded_bytes=0, continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages, page_bytes=bytes_per_page, page_tokens=PAGE_TOKENS,
        kv_bytes=pages * bytes_per_page, completion_output_bytes=completion.nbytes, operator_scratch_bytes=arena.nbytes,
        trellis_workspace_bytes=0 if trellis_workspace is None else trellis_workspace.nbytes, graphs=len(graphs),
        prefill_capacities=prefill_sizes, free_device_bytes=free, total_device_bytes=total,
        headroom_bytes=config.headroom_bytes, tuning=tuning, compiled_decoder=config.compile_decoder,
        speculative_shapes=shapes, speculative_round_shapes=config.speculative_round_shapes,
        speculative_graph_budget=config.speculative_graph_budget,
        graph_buffer_bytes=0, private_buffer_bytes=0,
        **({} if vision_state is None else {"vision_feature_bytes": vision_state.arena.nbytes}))
    if scoring is not None:
        memory.update(scoring.memory_report())
    state = None
    if config.benchmark_selection is not None:
        state = {name: tensor for name, tensor in buffers.items() if name != "state_pool"}
        state["state_pool"] = pool.backing[:int(pool.memory_capacity[0].item())]
        state.update((f"cache.{name}", tensor[:pages]) for name, tensor in pool.pages.items())
        state.update((f"request.{field.name}", getattr(requests, field.name)) for field in dataclass_fields(requests))
        if speculation is not None:
            state.update((f"speculation.rng.{field.name}", getattr(speculation.rng, field.name))
                         for field in dataclass_fields(speculation.rng))
            state.update({"speculation.generation": speculation.generation, "speculation.offset": speculation.offset})
    for width, study_owner in study_owners.items():
        state.update((f"study{width}.rng.{field.name}", getattr(study_owner.rng, field.name))
                     for field in dataclass_fields(study_owner.rng))
        state.update({f"study{width}.generation": study_owner.generation, f"study{width}.offset": study_owner.offset})
    roots, components = _declared_weight_roots(weights)
    prepared = PreparedModel(rebuild_weights=declare_weights(roots, components=components, layers=()), device=device_id, graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        benchmark_state=state, benchmark_pool=pool if state is not None else None,
        benchmark_requests=requests if state is not None else None,
        benchmark_observers=None if observers is None else observers.observers,
        benchmark_rounds=None if state is None else {name: forward for name, forward in forwards.items()
            if signatures[name].kind == "speculative"},
        close_resources=(*(() if scoring is None else (scoring,)),
                         *(runtime for runtime in (
                             vocabulary_collective, collective, hidden_gather, shortlist_gather, result_runtime,
                         ) if runtime is not None)),
        graph_resources=(() if observers is None else (observers,)),
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges([arena.tensor,
                                            [f.scratch_tensors() for f in forwards.values() if hasattr(f, "scratch_tensors")],
                                            *(() if trellis_workspace is None
                                              else tuple(tensor for tensor in (
                                                  trellis_workspace.buffer,
                                                  trellis_workspace.c_tmp,
                                              ) if tensor is not None)),
                                            *(() if vision_state is None else (vision_state.arena,))]),
                           *completion.zero_ranges()),
        resources=(scoring, weights, pool, requests, inputs, admission, commands, arena, trellis_workspace,
                   forwards, compiled, stream, graph_pool, session, coordinator,
                   collective, vocabulary_collective, hidden_gather, shortlist_gather, result_runtime,
                   speculation, studies, observers, vision_state, vision_inputs, vision_prefill, vision_owners))

    if studies:
        from ignition.bench.study import StudyModel

        return StudyModel(prepared, studies)
    return prepared


def prepare(snapshot, config, *, progress=None, core_storage=None):
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
