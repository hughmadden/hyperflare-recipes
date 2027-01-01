# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare DeepSeek text weights, file-backed Engram tables, and native graph catalogs."""

from collections.abc import Callable, Mapping, Sequence
import contextlib
import ctypes
import hashlib
import inspect
import json
import math
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components._l2_prefetch_cute import (
    L2PrefetchCloser,
    close_session_l2_prefetches,
    collect_l2_prefetch_resources,
)
from hyperflare_recipes.components.prefill_capacity import (
    aligned_prefill_capacities,
    row_shard_prefill_alignment,
)
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
    terminal_prefill_capacities,
)

from ignition.components.capacity import (
    speculative_token_capacity, batch_capacities,
    request_capacity, serving_modes,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.errors import UsageError
from ignition.parameters import (
    PromptLogprobsParameters,
    SpeculationParameters,
    VisionParameters,
)
from ignition.preparation.capture import capture_forwards
from hyperflare_recipes.components.capture_cleanup import reset_failed_preparation_graphs
from hyperflare_recipes.components.stream_fork import (
    check_cuda_work,
    cuda_work_quarantined,
    guard_cuda_backing,
    quarantine_cuda_work,
)
from ignition.preparation.tuning_replicas import TuningComplete
from ignition.preparation.rebuild_manifest import declare_weights
from .contract import prepare as prepare_contract, PATCH_CAPACITIES, INPUT_VOCABULARY
from hyperflare_recipes.components.deepseek_vision import (PreparedVision, VisionInputs, VisionScratch,
    PrefillVisionInputs, PreparedVisionGeneration, VisionState)
from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    TieredMoeOffloadParameters,
)
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import create_all_gather_runtime, create_all_reduce_runtime, create_dma_all_reduce_runtime, create_result_broadcast_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation import core_snapshot
from ignition.preparation.compile_pool import worker_device_bytes_override
try:
    from ignition.preparation.examples import set_declaration_pool
except ImportError:
    set_declaration_pool = None
try:
    from ignition.preparation.examples import flush_declaration_pool, retire_declaration_pools
except ImportError:
    flush_declaration_pool = retire_declaration_pools = None
try:
    from ignition.preparation.examples import declaration_summary
except ImportError:
    declaration_summary = None
from ignition.preparation.execution import (
    GraphSignature,
    TunedBinding,
    TuningGraph,
    set_graph_instantiation_flags,
)
from ignition.preparation.host_memory import (
    device_memory_info,
    release_unused,
    tuning_growth_bytes_override,
    virtual_device_memory,
)
from hyperflare_recipes.components.image_specs import DEEPSEEK41_IMAGE_SPEC
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import PromptEncoder, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.runtime_core import record_export_graph
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_recipes.components.packed_prefill import (
    MEDIUM_PACKED_PREFILL_CANDIDATES,
    NON_AR_PACKED_PREFILL_MAX_TOKENS,
    has_terminal_prefill_op,
    packed_prefill_graph_name,
    packed_prefill_max_batch,
    packed_prefill_max_tokens,
    packed_prefill_shapes as _packed_prefill_shapes,
)
from hyperflare_recipes.components.copy_draft import (
    COPY_INPUT_NAMES,
    DEFAULT_COPY_DRAFT_WIDTHS,
    CopyDraftInputs,
)
from hyperflare_recipes.components.dynamic_steering import (
    STEER_INPUT_NAMES,
    DynamicSteeringBuffers,
)
from hyperflare_recipes.components.lexotomy import LexotomyBuffers, apply_lexotomy
from hyperflare_recipes.components.lora_overlay import (
    LORA_INPUT_NAMES,
    LoraOverlayBuffers,
    LoraOverlayConfig,
)
from hyperflare_recipes.components.observatory import (
    ObservatoryBuffers,
    obs_proj_capture_logits,
    obs_proj_override_hidden,
)
from hyperflare_recipes.components.router_bias import (
    ROUTER_BIAS_INPUT_NAMES,
    RouterBiasBuffers,
)
from hyperflare_recipes.components.untrusted_spans import UntrustedSpansBuffers
from hyperflare_recipes.components.moe import (
    FusedRouterCloser,
    close_session_fused_routers,
    collect_fused_router_resources,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.vocabulary_sampling import sampling_policy_uses_filters
from hyperflare_recipes.components.mhc_overlap import FusedMhcPreparation
from hyperflare_recipes.components.sm89 import is_sm89, sm89_env_raw
from .recipe import DeepSeek41Parameters, RECIPE
from .tp3_policy import (
    DeepSeek41TP3Policy,
    compute_row_shard_splits,
    is_dcp_roce_topology,
    is_sm121_topology,
    load_dcp_b12x_module,
    validate_dcp_topology,
)
from .attention import HIERARCHICAL_INDEXER_QUERY_ROWS, INDEXER_QUERY_ROWS
from .config import DFly2Config, row_shard_attention_encoder_layers
from .dcp import (
    DCPContext,
    DCPShards,
    DCP_BLOCK_TOPK,
    DCP_GATHER_MAX_ROWS,
    DCP_IQ_GATHER_MAX_SHARD_ROWS,
    DCP_RECON_MAX_CHUNK_BYTES,
    DCP_TOPK,
    NVFP4_LATENT_RECORD_BYTES,
    align_dcp_context,
    enter_runtime_capture,
    page_tokens_for_dcp,
)
from .decoder import (
    PreparedDecoder,
    Scratch,
    DraftScratch,
    _is_dma_runtime,
    _p2p_kv_gather_enabled,
    _p2p_kv_gather_max_factor,
    _row_shard_dma_alignment,
    _row_shard_min_shard_align,
)
from .decoder_prefill import encoder_capacities
from .dfly2 import PreparedDFly2Context, PreparedDFly2Draft
from .dfly2_weights import DFly2Weights
from hyperflare_recipes.components.dspark import PreparedContext, PreparedMarkov
from .dspark import GlobalKVIndexState, PreparedDraft
from .solospec_weights import (
    GLOBAL_KV_TAP_PCIE_SYNC_COLS_PER_RANK,
    inspect_global_kv_tap_checkpoint,
    pcie_dcp_staging_bytes,
)
from .engram import LookaheadInputs, Tables, engram_allgather_min_tokens
from hyperflare_recipes.components.grammar_delivery import (
    attach_recipe_grammar_delivery,
    grammar_delivery_enabled,
)
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from .pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
from hyperflare_recipes.components.paged_resume import PreparedResume
from .weights import (
    ModelWeights,
    annotate_deepseek41_weights,
    effective_backbone_scale_compression,
    vision_host_parked,
)
from .sm103 import SM103Config, packed_speculative_depth_shapes as _packed_speculative_depth_shapes
from ignition.preparation.bootstrap import BasePreparationConfig


_CONTEXT = partial(PreparedContext, compact_prefill=True)
_CONTEXT_DFLY2 = partial(PreparedDFly2Context, compact_prefill=True)
ENGRAM_SINGLE_CHUNK_DECODE_TOKENS = 320
FORWARD_NAMESPACE_KEYS = ("steering",)


def build_forward_namespace(weights, policy: DeepSeek41TP3Policy | None, *, config=None) -> dict[str, object]:
    """Return forward-only compilation namespace keys isolated from b12x kernel tuning."""
    ns: dict[str, object] = {}
    steering = getattr(weights, "steering", None)
    if steering is not None:
        ns["steering"] = (tuple(sorted(steering.layers)), steering.sha256.hex())
    if config is not None:
        hs_peers = int(getattr(getattr(config, "parameters", None), "hub_spoke_peers", 0) or 0)
        if hs_peers > 0:
            ns["topology_kind"] = "hub_spoke"
            ns["hub_spoke_peers"] = hs_peers
            ns["expert_tp"] = int(getattr(config, "hub_spoke_expert_tp", None) or hs_peers)
            ns["hub_spoke_role"] = getattr(config, "hub_spoke_role", None) or "RANK_ROLE_COORDINATOR"
            ns["roce_shape"] = "star"
            ns["roce_proxy_abi"] = 16
            ns["hub_spoke_wire_dtype"] = getattr(config, "hub_spoke_wire_dtype", "bf16")
        if getattr(config, "effective_dynamic_overlays", False):
            ns["dynamic_overlays"] = True
        steering_profiles = getattr(config, "steering_profiles", 1)
        if steering_profiles > 1:
            ns["steering_profiles"] = steering_profiles
        router_bias_profiles = getattr(config, "router_bias_profiles", 0)
        if router_bias_profiles > 0:
            ns["router_bias_profiles"] = router_bias_profiles
        if getattr(config, "observatory", False):
            ns["observatory"] = True
        lora_cfg = getattr(config, "lora_config", None)
        if lora_cfg is not None:
            ns["lora_overlay"] = (
                lora_cfg.slots,
                lora_cfg.max_rank,
                lora_cfg.layer_start,
                lora_cfg.layer_end,
            )
    return ns


def forward_namespace_exclude_for(
    kind: str,
    *,
    encoder_only: bool = False,
    weights=None,
    config=None,
) -> tuple[str, ...]:
    """Return ``compilation_namespace_exclude`` keys for a DS41 forward of ``kind``."""
    has_dyn = config is not None and getattr(config, "effective_dynamic_overlays", False)
    has_sp = config is not None and getattr(config, "steering_profiles", 1) > 1
    has_rb = config is not None and getattr(config, "router_bias_profiles", 0) > 0
    has_obs = config is not None and getattr(config, "observatory", False)
    has_lora = config is not None and getattr(config, "lora_config", None) is not None
    if kind in ("vision", "init", "restore", "snapshot"):
        if not has_dyn and not has_sp and not has_rb and not has_obs and not has_lora:
            return FORWARD_NAMESPACE_KEYS
        keys = list(FORWARD_NAMESPACE_KEYS)
        if has_dyn:
            keys.append("dynamic_overlays")
        if has_sp:
            keys.append("steering_profiles")
        if has_rb:
            keys.append("router_bias_profiles")
        if has_obs:
            keys.append("observatory")
        if has_lora:
            keys.append("lora_overlay")
        return tuple(keys)
    if kind == "resume":
        if not has_lora and not has_sp and not has_rb:
            return FORWARD_NAMESPACE_KEYS
        keys = list(FORWARD_NAMESPACE_KEYS)
        if has_sp:
            keys.append("steering_profiles")
        if has_rb:
            keys.append("router_bias_profiles")
        if has_lora:
            keys.append("lora_overlay")
        return tuple(keys)
    if kind in ("prefill", "terminal_prefill", "scored_prefill"):
        exclude: list[str] = []
        decoder_start = (
            None
            if weights is None
            else getattr(getattr(weights, "config", None), "decoder_start", None)
        )
        if encoder_only:
            if decoder_start is not None:
                steering = getattr(weights, "steering", None)
                if steering is None or all(layer >= decoder_start for layer in steering.layers):
                    exclude.append("steering")
            if has_obs:
                exclude.append("observatory")
        return tuple(sorted(exclude))
    return ()


def _has_terminal_prefill_op() -> bool:
    return has_terminal_prefill_op()


def _sm89_shared_mxfp8_head_enabled(*, sm89: bool, world_size: int) -> bool:
    """Resolve opt-in FLARE_SM89_SHARED_MXFP8_HEAD toggle (default False on SM89 TP8)."""
    if not (sm89 and world_size == 8):
        return False
    raw = sm89_env_raw("FLARE_SM89_SHARED_MXFP8_HEAD")
    if not raw or raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    raise ValueError(
        f"FLARE_SM89_SHARED_MXFP8_HEAD must be '0' or '1', got {raw!r}"
    )


_DEFAULT_CREATE_DMA_ALL_REDUCE = create_dma_all_reduce_runtime


def _dma_all_reduce_capable_target():
    """Return ('wrapper', fn) or ('direct', cls) if ``all_reduce_capable=False`` is supported."""
    try:
        sig = inspect.signature(create_dma_all_reduce_runtime)
        if "all_reduce_capable" in sig.parameters:
            return "wrapper", create_dma_all_reduce_runtime
        if create_dma_all_reduce_runtime is not _DEFAULT_CREATE_DMA_ALL_REDUCE:
            has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            return ("wrapper", create_dma_all_reduce_runtime) if has_var_kw else (None, None)
    except (TypeError, ValueError):
        pass
    try:
        from b12x.comm.pcie import DmaAllReduce

        if "all_reduce_capable" in inspect.signature(DmaAllReduce.__init__).parameters:
            return "direct", DmaAllReduce
    except (ImportError, TypeError, ValueError):
        pass
    return None, None


def _dma_runtime_kwargs(target, *, use_memop_sync: bool, sym_ag_fast_mode: int = 1) -> dict[str, object]:
    """Return ``use_memop_sync`` / ``sym_ag_fast_mode`` kwargs accepted by ``target``."""
    kwargs: dict[str, object] = {}
    try:
        callable_obj = target.__init__ if isinstance(target, type) else target
        params = inspect.signature(callable_obj).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "use_memop_sync" in params or has_var_kw:
            kwargs["use_memop_sync"] = bool(use_memop_sync)
        if "sym_ag_fast_mode" in params or has_var_kw:
            kwargs["sym_ag_fast_mode"] = int(sym_ag_fast_mode)
    except (TypeError, ValueError):
        pass
    return kwargs


def _dma_memop_sync_kwargs(target, use_memop_sync: bool) -> dict[str, bool]:
    """Return ``{"use_memop_sync": bool}`` when accepted by ``target``."""
    kw = _dma_runtime_kwargs(target, use_memop_sync=use_memop_sync)
    return {"use_memop_sync": bool(kw["use_memop_sync"])} if "use_memop_sync" in kw else {}


def prefill_collective_all_reduce_capable(config, *, dma_ar_mode=None) -> bool:
    """Return False when single-host PCIe allocates ``prefill_collective`` with ``all_reduce_capable=False``."""
    world = len(config.devices)
    hosts = getattr(config, "hosts", None)
    if world <= 1 or (hosts is not None and len(set(hosts)) > 1):
        return True
    if getattr(config, "tiered_moe_offload", None) is not None and config.tiered_moe_offload.enabled:
        return True
    policy = getattr(config, "policy", None)
    if policy is None or not policy.prefill.rs_only_dma:
        return True
    if 5120 % world and not policy.prefill.prefill_dma:
        return True
    if dma_ar_mode is None:
        dma_ar_mode, _ = _dma_all_reduce_capable_target()
    rs_only_prefill = bool(
        dma_ar_mode is not None
        and config.row_shard_prefill
        and config.stream_overlap
        and not config.prompt_logprobs
        and world > 1
    )
    return not rs_only_prefill


def _pack_dataclass_persistent(obj, *, host_allocator=None, host_fields=()):
    """Move a frozen dataclass's device tensor fields into packed persistent storage (or MAPPED_HOST)."""
    updates = {}
    host_regions = []
    host_field_set = set(host_fields)
    for field_name in obj.__dataclass_fields__:
        value = getattr(obj, field_name)
        if not isinstance(value, torch.Tensor):
            continue
        if field_name in host_field_set and host_allocator is not None:
            region = host_allocator(field_name, tuple(value.shape), value.dtype)
            region.host_view.zero_()
            updates[field_name] = region.device_view
            host_regions.append(region)
        else:
            updates[field_name] = persistent_copy(value)
    return (replace(obj, **updates) if updates else obj), tuple(host_regions)


def packed_shapes(max_active, width, token_capacity, graph_budget, policy: DeepSeek41TP3Policy | None):
    from ignition.components.capacity import packed_speculative_shapes

    prune_p64 = bool(policy is not None and policy.decode.prune_wide_p64)
    cap = token_capacity
    if prune_p64:
        eff_cap = cap if cap is not None else max(request_capacity(max_active), width)
        cap = min(eff_cap, 64)
    shapes = packed_speculative_shapes(max_active, width, cap, graph_budget)
    if prune_p64:
        shapes = tuple(sorted(s for s in shapes if s[1] <= 64))
    return shapes


def vocabulary_channels(config, sample_rows):
    policy = getattr(config, "policy", None)
    parallel = config.vocabulary_parallel_sampling
    if len(getattr(config, "devices", ())) == 8 and parallel:
        return config.request_capacity, False
    rows = sample_rows
    if parallel and (policy is None or policy.memory.trim_vocab_gather):
        if policy is not None and policy.memory.trim_vocab_gather:
            # Under vocabulary-parallel sampling, decode/verify/prefill heads never gather logits
            # (gather=False), and PreparedResume chunks its gather by runtime.max_batch_size,
            # so a 1-row channel packs cleanly inside small_peer_slab (-16 MiB PeerStorage).
            rows = 1
        else:
            rows = min(sample_rows, max(1, *config.batch_capacities))
    skip_draft = bool(policy is not None and policy.memory.skip_draft_vocab_gather and parallel)
    return rows, bool(config.dspark and not config.is_dfly2) and not (parallel or skip_draft)


def _materialize_unbacked_pools(pools, *, primary_exc: BaseException | None = None) -> None:
    """Re-materialize every ScratchPool with unbacked VMM segments independently."""
    first_error: Exception | None = None
    for sp in pools:
        try:
            if sp is not None and sp.unbacked:
                sp.materialize()
        except Exception as cleanup_exc:
            if primary_exc is not None:
                primary_exc.add_note(f"ScratchPool materialize cleanup failed: {cleanup_exc!r}")
            elif first_error is None:
                first_error = cleanup_exc
            else:
                first_error.add_note(f"Additional ScratchPool materialize cleanup failed: {cleanup_exc!r}")
    if first_error is not None:
        raise first_error


def _default_parameters() -> DeepSeek41Parameters:
    return DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        mla_compute_mode="auto",
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    )


def _context_gather_runtime(config, group, device, *, coordinator, core_storage, collective=None, small_ipc=None):
    """Allocate a BF16 column-gather channel for output-sharded ``mtp.0.main_proj``."""
    from .weights import main_projection_partition

    world = len(config.devices)
    if not config.dspark or world < 2 or coordinator is None:
        return None
    part = main_projection_partition(5120, TensorParallelShard(0, world))
    if part is None:
        return None
    columns = (part[1] - part[0]) * world
    if coordinator.spans_hosts:
        return collective
    ipc = core_storage.peer_storage if small_ipc is None else small_ipc
    return create_all_gather_runtime(
        group, device, max_rows=max(128, config.decode_tokens, config.packed_prefill_max_tokens), columns=columns,
        ipc=ipc)


def _prepare_draft(*args, draft_vocabulary_runtime, vocabulary_runtime=None,
                   logit_slice=None, backbone=None, draft_block=None,
                   use_global_kv_tap=None, global_kv_index_state=None, **kwargs):
    # Fixed-width PCIe channels distinguish FP32 target words from BF16 proposals.
    runtime = vocabulary_runtime if draft_vocabulary_runtime is None else draft_vocabulary_runtime
    if use_global_kv_tap is None:
        metadata = args[2] if len(args) >= 3 else kwargs.get("metadata")
        batch = int(metadata.starts.numel()) if metadata is not None else 0
        use_global_kv_tap = global_kv_index_state is not None and 0 < batch < 16
    return PreparedDraft(*args, vocabulary_runtime=runtime,
                         logit_slice=logit_slice, backbone=backbone,
                         draft_block=draft_block,
                         use_global_kv_tap=bool(use_global_kv_tap),
                         global_kv_index_state=global_kv_index_state, **kwargs)


def _forward_factories(mla_compute_mode, *, vision,
                       draft_vocabulary_runtime=None, kv_runtime=None, embedding_runtime=None,
                       engram_gather_runtime=None, engram_runtime=None,
                       examples=None, row_shard_prefill=False, row_shard_attention=False, dfly2=False,
                       policy: DeepSeek41TP3Policy | None = None,
                       dcp_context=None,
                       global_kv_index_state=None,
                       global_kv_sync_runtime=None,
                       lora_overlay=None,
                       dynamic_steering=None,
                       lexotomy=None,
                       observatory=None,
                       router_bias=None,
                       untrusted_spans=None,
                       submission_sequence=None,
                       rank_role=None,
                       remote_moe_transport=None,
                       hub_spoke_topology=None,
                       hub_spoke_quant_format="exl3",
                       hub_spoke_full_rotation=False,
                       hub_spoke_sequence_id=0,
                       hub_spoke_overlap_schedule=None):
    """Bind attention arithmetic, the proposal head's BF16 gather channel, and typed TP3/TP4 policy."""
    resolved_engram_gather = engram_gather_runtime if engram_gather_runtime is not None else engram_runtime
    draft_factory = (
        partial(
            PreparedDFly2Draft,
            mla_compute_mode=mla_compute_mode,
            rank_role=rank_role,
            examples=examples,
        )
        if dfly2 else
        partial(_prepare_draft, draft_vocabulary_runtime=draft_vocabulary_runtime,
                embedding_runtime=embedding_runtime,
                mla_compute_mode=mla_compute_mode, examples=examples, policy=policy,
                global_kv_index_state=global_kv_index_state)
    )
    decoder_kwargs = dict(
        vision=vision,
        mla_compute_mode=mla_compute_mode,
        kv_runtime=kv_runtime,
        embedding_runtime=embedding_runtime,
        engram_gather_runtime=resolved_engram_gather,
        examples=examples,
        row_shard_prefill=row_shard_prefill,
        row_shard_attention=row_shard_attention,
        policy=policy,
        global_kv_index_state=global_kv_index_state,
        global_kv_sync_runtime=global_kv_sync_runtime,
        lora_overlay=lora_overlay,
        dynamic_steering=dynamic_steering,
        lexotomy=lexotomy,
        observatory=observatory,
        router_bias=router_bias,
        untrusted_spans=untrusted_spans,
        submission_sequence=submission_sequence,
        remote_moe_transport=remote_moe_transport,
        hub_spoke_topology=hub_spoke_topology,
        hub_spoke_quant_format=hub_spoke_quant_format,
        hub_spoke_full_rotation=hub_spoke_full_rotation,
        hub_spoke_sequence_id=hub_spoke_sequence_id,
        hub_spoke_overlap_schedule=hub_spoke_overlap_schedule,
    )
    if dcp_context is not None:
        decoder_kwargs["dcp_context"] = dcp_context
    return (partial(PreparedDecoder, **decoder_kwargs), draft_factory)


class _ObservatoryResume(PreparedResume):
    """PreparedResume subclass supporting observatory residual-to-logit projection and Lexotomy."""

    def __init__(
        self,
        weights,
        *args,
        lexotomy: LexotomyBuffers | None = None,
        observatory: ObservatoryBuffers | None = None,
        **kwargs,
    ):
        super().__init__(weights, *args, **kwargs)
        self.lexotomy = lexotomy
        self.observatory = observatory
        if observatory is not None:
            self.norm_weight = weights.norm
            record_numeric_tensor(self.norm_weight)
            self.rms_norm_eps = float(weights.config.text["rms_norm_eps"])
        else:
            self.norm_weight = None
            self.rms_norm_eps = 1e-6

    def forward(self):
        from ignition.components.grammar_delivery import publish_single_token_grammar_proposals

        validation, present = self.state.validate()
        totals = self.validation(validation)
        hidden = self.state.gather(totals, present=present)
        if self.observatory is not None:
            obs_proj_override_hidden(
                hidden,
                self.observatory.obs_proj_enable,
                self.observatory.obs_proj_in[: self._rows],
                self.norm_weight,
                self.rms_norm_eps,
            )
        if self.grammar_delivery is not None:
            publish_single_token_grammar_proposals(
                self.requests,
                self.inputs.row_slot_ids[: self._rows],
                self.inputs.row_generations[: self._rows],
                self.inputs.live_rows,
                self.sequence,
                grammar_delivery=self.grammar_delivery,
            )
        logits = self.projection(hidden)
        if self.observatory is not None:
            obs_proj_capture_logits(
                logits,
                self.observatory.obs_proj_enable,
                self.observatory.obs_proj_logits[: self._rows],
            )
        if self.lexotomy is not None:
            apply_lexotomy(logits, self.lexotomy, vocab_offset=0, vocab_size=129280)
        self.completion.run(logits)
        return hidden, logits


_OverlayResume = _ObservatoryResume


class _MaintenanceWithGlobalKVReset:
    """Wrap init/restore PreparedMaintenance to clear admitted/restored slots in GlobalKVIndexState."""

    def __init__(self, forward, global_kv_index_state, *, admission_buffers, commands, inputs, capacity: int):
        self.forward = forward
        self.global_kv_index_state = global_kv_index_state
        self.admission_buffers = admission_buffers
        self.commands = commands
        self.inputs = inputs
        self.capacity = int(capacity)

    def __call__(self):
        validation, admission_errors = self.forward.state.validate()
        totals = self.forward.validation(validation)
        self.forward.state.apply(totals, admission_errors=admission_errors)
        self.global_kv_index_state.clear_admitted_rows(
            self.admission_buffers.admission_slots,
            self.admission_buffers.admission_count,
            self.inputs.request_state_rows,
            self.commands.errors,
            admission_errors,
            capacity=self.capacity,
        )


def _devices_are_sm121(devices: tuple[int, ...]) -> bool:
    """Return True when any local device ordinal in ``devices`` reports SM121 capability."""
    if not devices or not torch.cuda.is_available():
        return False
    count = torch.cuda.device_count()
    if count <= 0:
        return False
    try:
        caps = tuple(
            torch.cuda.get_device_capability(int(dev))
            for dev in devices
            if 0 <= int(dev) < count
        )
    except Exception:
        return False
    return is_sm121_topology(caps)


def _devices_are_sm89(devices: tuple[int, ...]) -> bool:
    """Return True when all valid local device ordinals in ``devices`` report SM89 capability."""
    if not devices or not torch.cuda.is_available():
        return False
    count = torch.cuda.device_count()
    if count <= 0:
        return False
    try:
        caps = tuple(
            torch.cuda.get_device_capability(int(dev))
            for dev in devices
            if 0 <= int(dev) < count
        )
    except Exception:
        return False
    return bool(caps) and all(cap == (8, 9) for cap in caps)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: DeepSeek41Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1, 2, 3)
    # Device ordinals are host-local when each rank runs on its own Spark.
    hosts: tuple[str, ...] | None = None
    context: int = 1048576
    minimum_pages: int = 8
    # An explicit cache capacity makes memory comparisons independent of automatic sizing.
    kv_pages: int | None = None
    draft_checkpoint: str | None = None
    draft_is_embedded: bool = False
    speculation_reference_graphs: bool = False
    sm103: SM103Config | None = None
    is_sm121: bool | None = None
    is_sm89: bool | None = None
    lcm_shards: int | None = None
    trellismx_sidecar_sha256: str | None = None
    trellismx_source: object | None = None
    is_exl3: bool = False
    policy: DeepSeek41TP3Policy | None = None
    hub_spoke_role: str | None = None
    hub_spoke_rank: int | None = None
    hub_spoke_expert_rank: int | None = None
    hub_spoke_expert_tp: int | None = None
    physical_world_size: int | None = None
    remote_moe_transport: object | None = None
    hub_spoke_overlap_schedule: str | None = None

    @property
    def hub_spoke_wire_dtype(self) -> str:
        return getattr(self.parameters, "hub_spoke_wire_dtype", "bf16")

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def dspark(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str | None:
        return None if self.parameters.speculation is None else self.parameters.speculation.method

    @property
    def draft_body_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_body_quantization

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def markov_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.markov_head_quantization

    @property
    def vocabulary_parallel_sampling(self) -> bool:
        return self.parameters.vocabulary_parallel_sampling

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def steering_sidecar(self) -> str | None:
        return self.parameters.steering_sidecar

    @property
    def dcp(self) -> bool:
        if hasattr(self.parameters, "dcp_enabled"):
            return bool(self.parameters.dcp_enabled)
        return bool(getattr(self.parameters, "dcp", False))

    @property
    def dcp_enabled(self) -> bool:
        return self.dcp

    @property
    def dcp_degree(self) -> int:
        if not self.dcp:
            return 1
        if hasattr(self.parameters, "effective_dcp_degree"):
            return int(self.parameters.effective_dcp_degree(len(self.devices), error_cls=ValueError))
        return len(self.devices)

    @property
    def page_tokens(self) -> int:
        return page_tokens_for_dcp(self.dcp_degree)

    @property
    def lora_slots(self) -> int:
        return self.parameters.lora_slots

    @property
    def lora_max_rank(self) -> int:
        return self.parameters.lora_max_rank

    @property
    def lora_layers(self) -> str:
        return self.parameters.lora_layers

    @property
    def dynamic_overlays(self) -> bool:
        return self.parameters.dynamic_overlays

    @property
    def effective_dynamic_overlays(self) -> bool:
        return self.parameters.effective_dynamic_overlays

    @property
    def steering_profiles(self) -> int:
        return self.parameters.steering_profiles

    @property
    def effective_steering_profiles(self) -> int:
        return self.parameters.effective_steering_profiles

    @property
    def router_bias_profiles(self) -> int:
        return self.parameters.router_bias_profiles

    @property
    def needs_untrusted_spans(self) -> bool:
        return self.parameters.needs_untrusted_spans

    @property
    def observatory(self) -> bool:
        return self.parameters.observatory

    @property
    def prompt_logprobs(self) -> bool:
        return super().prompt_logprobs or self.observatory

    @property
    def lora_config(self) -> LoraOverlayConfig | None:
        return self.parameters.lora_config

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def mla_compute_mode(self) -> str:
        return self.parameters.mla_compute_mode

    @property
    def row_shard_prefill(self) -> bool:
        return self.parameters.row_shard_prefill

    @property
    def row_shard_attention(self) -> bool:
        return self.parameters.row_shard_attention

    @property
    def tiered_moe_offload(self):
        return self.parameters.tiered_moe_offload

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill

    @property
    def copy_drafting(self) -> bool:
        return self.parameters.copy_drafting

    @property
    def copy_draft_widths(self) -> tuple[int, ...]:
        return DEFAULT_COPY_DRAFT_WIDTHS if self.copy_drafting else ()

    @property
    def global_kv_tap_checkpoint(self) -> str | None:
        return self.parameters.global_kv_tap_checkpoint

    def packed_prefill_shapes_for(self, *, all_reduce_capable: bool | None = None) -> tuple[tuple[int, int, int], ...]:
        """Compact text-only multi-request ``terminal_prefill`` `(B, W_req, P)` shapes."""
        ar_capable = (
            prefill_collective_all_reduce_capable(self)
            if all_reduce_capable is None
            else bool(all_reduce_capable)
        )
        policy = getattr(self, "policy", None)
        policy_cap = None if policy is None else policy.prefill.packed_prefill_max_tokens
        if ar_capable:
            max_tokens = policy_cap
        else:
            non_ar_cap = min(
                NON_AR_PACKED_PREFILL_MAX_TOKENS,
                policy.prefill.non_ar_packed_prefill_max_tokens
                if policy is not None
                else NON_AR_PACKED_PREFILL_MAX_TOKENS,
            )
            max_tokens = non_ar_cap if policy_cap is None else min(non_ar_cap, policy_cap)
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=self.request_capacity,
            prefill_chunk_size=self.prefill_chunk_size,
            max_tokens=max_tokens,
            candidates=MEDIUM_PACKED_PREFILL_CANDIDATES,
        )

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        """Compact text-only multi-request ``terminal_prefill`` `(B, W_req, P)` shapes."""
        return self.packed_prefill_shapes_for()

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def packed_verification(self) -> bool:
        return bool(self.parameters.speculation and self.parameters.speculation.packed_verification)

    @property
    def draft_prefix_selection(self) -> str:
        if self.parameters.speculation is None:
            return "cpu"
        return self.parameters.speculation.draft_prefix_selection

    def __post_init__(self):
        if not isinstance(self.parameters, DeepSeek41Parameters):
            raise TypeError("DeepSeek V4.1 PreparationConfig requires DeepSeek41Parameters")
        if type(self.copy_drafting) is not bool:
            raise TypeError("copy_drafting must be a boolean")
        if self.hub_spoke_role is not None and self.hub_spoke_role not in (
            "RANK_ROLE_COORDINATOR",
            "RANK_ROLE_COMPUTE_PEER",
        ):
            raise ValueError(f"unsupported hub_spoke_role {self.hub_spoke_role!r}")
        is_hs_peer = self.hub_spoke_role == "RANK_ROLE_COMPUTE_PEER"
        is_hs_coord = (
            self.parameters.hub_spoke_peers > 0 and not is_hs_peer
        )
        if is_hs_peer:
            exp_tp = self.hub_spoke_expert_tp or self.parameters.hub_spoke_peers
            if exp_tp < 1:
                raise ValueError("hub-spoke compute peer requires hub_spoke_expert_tp >= 1")
            if self.hub_spoke_expert_rank is None or not 0 <= self.hub_spoke_expert_rank < exp_tp:
                raise ValueError(
                    f"hub-spoke compute peer requires hub_spoke_expert_rank in 0..{exp_tp - 1}, "
                    f"got {self.hub_spoke_expert_rank!r}"
                )
        if is_hs_coord and (self.language_model_only or not self.image_concurrency):
            raise ValueError(
                "hub-spoke coordinator requires MoonViT vision enabled with positive image_concurrency"
            )
        if self.is_exl3 and not is_hs_peer and not is_hs_coord and len(self.devices) == 2:
            if self.language_model_only or not self.image_concurrency:
                raise ValueError(
                    "DeepSeek V4.1 EXL3 TP2 serving deployment requires MoonViT vision enabled "
                    "with positive image_concurrency"
                )
        if self.copy_drafting and not is_hs_peer:
            if self.sm103 is not None or (
                bool(self.preparation_capabilities)
                and all(cap == (10, 3) for cap in self.preparation_capabilities)
            ):
                raise ValueError(
                    "reference SM103 preparation does not support --copy-drafting"
                )
            if not self.dspark or self.draft_tokens < 1:
                raise ValueError(
                    "--copy-drafting requires positive learned draft depth"
                )
            if not self.vocabulary_parallel_sampling:
                raise ValueError(
                    "--copy-drafting requires --vocabulary-parallel-sampling"
                )
            if len(self.devices) <= 1 and not is_hs_coord:
                raise ValueError(
                    "--copy-drafting requires tensor parallelism (TP >= 2)"
                )
        if self.speculative_method not in (None, "dspark", "dfly2"):
            raise ValueError("DeepSeek V4.1 speculative method must be None, 'dspark', or 'dfly2'")
        if self.mtp_only and (not self.dspark
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if (self.draft_head_quantization is not None or self.markov_head_quantization is not None
                or self.draft_body_quantization is not None) and (not self.dspark or self.draft_tokens < 1):
            raise ValueError("draft precision overrides require positive learned draft depth")
        if self.is_dfly2:
            if not self.draft_tokens:
                raise ValueError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if max(self.speculative_widths) > 6:
                raise ValueError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.draft_checkpoint:
                raise ValueError("DeepSeek V4.1 DFly2 requires a resolved draft checkpoint")
            if not self.vocabulary_parallel_sampling:
                raise ValueError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.markov_head_quantization is not None:
                raise ValueError("DeepSeek V4.1 DFly2 has no Markov transition head")
            if self.draft_body_quantization not in (None, "mxfp8"):
                raise ValueError("DeepSeek V4.1 DFly2 draft body quantization must be None or 'mxfp8'")
        else:
            if self.speculative_widths and max(self.speculative_widths) > 8:
                raise ValueError("DeepSeek V4.1 draft model supports at most seven draft tokens")
            if self.draft_body_quantization is not None:
                raise ValueError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        from hyperflare_recipes.components.compressed_mla import validate_mla_compute_mode

        validate_mla_compute_mode(self.mla_compute_mode)
        self.speculative_shapes
        self.packed_speculative_shapes
        drafting = self.dspark and self.draft_tokens > 0
        if drafting:
            if not self.packed_verification or self.draft_prefix_selection != "gpu":
                raise ValueError("DeepSeek V4.1 DSpark requires packed GPU draft prefix selection")
            if self.speculative_fixed_width is not None or self.speculation_reference_graphs:
                raise ValueError("DeepSeek V4.1 DSpark requires adaptive packed GPU rounds")
        elif self.packed_verification or self.draft_prefix_selection != "cpu" or self.speculation_reference_graphs:
            raise ValueError("packed GPU speculation requires positive DSpark draft depth")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("DeepSeek V4.1 expert scale compression must be None or 'csf'")
        if self.global_kv_tap_checkpoint is not None:
            if self.dcp_enabled:
                raise ValueError(
                    "--global-kv-tap-checkpoint is not yet supported with --dcp"
                )
            if self.sm103 is not None or (
                bool(self.preparation_capabilities)
                and all(cap == (10, 3) for cap in self.preparation_capabilities)
            ):
                raise ValueError(
                    "reference SM103 preparation does not support --global-kv-tap-checkpoint"
                )
            if not self.dspark or self.is_dfly2 or self.draft_tokens < 1:
                raise ValueError(
                    "--global-kv-tap-checkpoint requires positive DSpark draft depth "
                    "and does not support DFly2"
                )
            try:
                inspect_global_kv_tap_checkpoint(
                    Path(self.global_kv_tap_checkpoint).expanduser(), verify_sha256=True
                )
            except (ValueError, OSError, TypeError, KeyError) as exc:
                raise ValueError(f"--global-kv-tap-checkpoint: {exc}") from exc
        if type(self.stream_overlap) is not bool:
            raise TypeError("stream_overlap must be a boolean")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise ValueError("row_shard_attention requires row_shard_prefill")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill:
            raise ValueError("tiered_moe_offload cannot accompany row_shard_prefill")
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if self.sm103 is not None and (not isinstance(self.sm103, SM103Config)
                or self.hosts is not None or self.kernel_cache is None):
            raise ValueError("SM103 preparation requires explicit placement and kernel cache on one local GPU")
        if self.sm103 is not None and self.expert_scale_compression is not None:
            raise ValueError("SM103 MegaMoE requires expanded native expert scales; CSF checkpoint loading remains lossless")
        if self.sm103 is not None:
            if self.prompt_logprobs:
                raise ValueError("reference SM103 preparation does not support --prompt-logprobs")
            if self.row_shard_prefill:
                raise ValueError("reference SM103 preparation does not support --row-shard-prefill")
            if self.packed_prefill:
                raise ValueError("reference SM103 preparation does not support --packed-prefill")
            if self.vocabulary_parallel_sampling:
                raise ValueError("reference SM103 preparation does not support vocabulary-parallel sampling on one GPU")
            if self.is_dfly2:
                raise ValueError("reference SM103 preparation does not support --speculative-method dfly2")
            if self.steering_sidecar is not None:
                raise ValueError("reference SM103 preparation does not support --steering-sidecar")
            if (
                self.effective_dynamic_overlays
                or self.lora_slots > 0
                or self.observatory
                or self.router_bias_profiles > 0
            ):
                raise ValueError(
                    "reference SM103 preparation does not support --dynamic-overlays, --lora-slots, "
                    "--steering-profiles, --router-bias-profiles, or --observatory"
                )
            if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
                raise ValueError("reference SM103 draft head quantization must be None, 'nvfp4', or 'mxfp8'")
            if self.markov_head_quantization not in (None, "fp8"):
                raise ValueError("reference SM103 Markov head quantization must be None or 'fp8'")
        if self.lcm_shards is not None:
            if type(self.lcm_shards) is not int or self.lcm_shards <= 0:
                raise ValueError("lcm_shards must be a positive integer")
            from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

            if isinstance(self.devices, tuple) and len(self.devices) > 0:
                EmbeddingHeadPartition.resolve_lcm_shards(24, len(self.devices), self.lcm_shards)
        if self.is_exl3:
            if self.tiered_moe_offload.uses_shared_extents:
                raise ValueError(
                    "DeepSeek V4.1 EXL3 checkpoints do not support tiered MoE offload or --offload-extents-dir"
                )
            if self.sm103 is not None:
                raise ValueError("DeepSeek V4.1 EXL3 checkpoints do not support SM103 preparation")
            if self.trellismx_source is not None or self.trellismx_sidecar_sha256 is not None:
                raise ValueError("DeepSeek V4.1 EXL3 checkpoints do not support TrellisMX sidecars")
        worlds = (
            (1,) if self.sm103 is not None or self.parameters.hub_spoke_peers > 0
            else (
                (1, 2, 3, 6) if self.is_exl3
                else (
                    (1, 2, 3, 4, 6) if self.tiered_moe_offload.enabled
                    else ((2, 3, 4, 6) if self.trellismx_sidecar_sha256 is not None else (3, 4, 6, 8))
                )
            )
        )
        if (not isinstance(self.devices, tuple) or len(self.devices) not in worlds
                or len(set(placements)) != len(self.devices)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or any(type(d) is not int or d < 0 for d in self.devices)):
            if self.parameters.hub_spoke_peers > 0 and isinstance(self.devices, tuple) and len(self.devices) > 1:
                raise ValueError(
                    "hub-spoke per-rank PreparationConfig takes one device (devices=(d,)); "
                    "use afd.build_hub_spoke_rank_assignments(...) to prepare coordinator and peers"
                )
            raise ValueError(
                "DeepSeek V4.1 Flash preparation requires three, four, six, or eight distinct GPUs, "
                "TP1/TP2 with --enable-offload, TP2 with TrellisMX sidecars, TP1/TP2/TP3/TP6 with EXL3, "
                "or explicit SM103 TP1 preparation"
            )
        if self.is_dfly2 and len(self.devices) < 2 and not is_hs_coord and not is_hs_peer:
            raise ValueError("DeepSeek V4.1 DFly2 requires tensor parallelism with at least two GPUs")
        spans_hosts = self.hosts is not None and len(set(self.hosts)) > 1
        resolved_sm121: bool | None = None
        if self.dcp or self.policy is None:
            resolved_sm121 = (
                _devices_are_sm121(self.devices)
                if self.is_sm121 is None
                else bool(self.is_sm121)
            )
        if self.dcp:
            assert resolved_sm121 is not None
            validate_dcp_topology(
                dcp=True,
                dcp_degree=self.dcp_degree,
                world_size=len(self.devices),
                is_dfly2=self.is_dfly2,
                is_sm103=self.sm103 is not None,
                is_sm121=resolved_sm121,
                is_roce=is_dcp_roce_topology(
                    spans_hosts=spans_hosts,
                    roce_ring=self.roce_ring,
                    roce_chain=self.roce_chain,
                ),
                error_cls=ValueError,
            )
        if len(self.devices) == 3 and not spans_hosts and (
            self.vocabulary_parallel_sampling or self.row_shard_prefill
        ):
            if not self.parameters._pcie_dcp_supports_tp3():
                raise ValueError(
                    "TP3 vocabulary-parallel sampling and row-sharded prefill require cross-host RoCE ranks"
                    " or TP3 support in b12x DcpAllToAll"
                )
        if len(self.devices) == 8:
            if self.language_model_only or not self.image_concurrency:
                raise ValueError("DeepSeek V4.1 TP8 requires MoonViT vision slots")
            if spans_hosts or self.roce_ring or self.roce_chain:
                raise ValueError("DeepSeek V4.1 TP8 requires single-host PCIe collectives")
            if (self.is_dfly2 or self.tiered_moe_offload.uses_shared_extents
                    or self.trellismx_sidecar_sha256 is not None or self.trellismx_source is not None):
                raise ValueError("DeepSeek V4.1 TP8 requires resident experts without DFly2 or TrellisMX")
        caps = self.preparation_capabilities
        resolved_sm89 = (
            bool(self.is_sm89)
            if self.is_sm89 is not None
            else (
                (bool(caps) and all(cap == (8, 9) for cap in caps))
                or ((caps is None or (8, 9) in caps) and _devices_are_sm89(self.devices))
            )
        )
        sm89_tp8_strict = resolved_sm89 or (
            len(self.devices) == 8
            and self.is_sm89 is None
            and caps is None
            and not torch.cuda.is_available()
        )
        if sm89_tp8_strict and (self.mla_compute_mode != "auto"
                or self.draft_head_quantization not in (None, "mxfp8")
                or self.markov_head_quantization not in (None, "fp8")):
            raise ValueError("SM89 TP8 requires auto MLA, a BF16 or MXFP8 draft head and BF16 or FP8 Markov weights")
        from ignition.planning import host_shape_error

        if self.policy is None:
            assert resolved_sm121 is not None
            resolved = DeepSeek41TP3Policy.resolve(
                world_size=len(self.devices),
                prefill_chunk_size=self.prefill_chunk_size,
                row_shard_prefill=self.row_shard_prefill,
                row_shard_attention=self.row_shard_attention,
                packed_prefill=self.packed_prefill,
                vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
                stream_overlap=self.stream_overlap,
                dspark=self.dspark,
                mtp_only=self.mtp_only,
                is_dfly2=self.is_dfly2,
                is_sm103=self.sm103 is not None,
                is_sm121=resolved_sm121,
                is_sm89=resolved_sm89,
                is_roce=is_dcp_roce_topology(
                    spans_hosts=spans_hosts,
                    roce_ring=self.roce_ring,
                    roce_chain=self.roce_chain,
                ),
                tiered_offload=self.tiered_moe_offload.enabled,
                trellismx=self.trellismx_sidecar_sha256 is not None,
                dcp=self.dcp,
                dcp_degree=self.dcp_degree if self.dcp else None,
                speculative_graph_budget=int(
                    self.parameters.speculation.graph_budget
                    if (self.parameters.speculation is not None and self.parameters.speculation.graph_budget is not None)
                    else 64
                ),
                hub_spoke=self.parameters.hub_spoke_peers > 0,
            )
            object.__setattr__(self, "policy", resolved)

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        pt = self.page_tokens
        max_context = align_dcp_context(1048576, pt)
        if not pt <= self.context <= max_context or self.context % pt:
            raise ValueError(f"DeepSeek context must be {pt}-aligned in [{pt},{max_context}]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        if (self.sm103 is not None and self.sm103.prefill_staging is not None
                and self.sm103.prefill_staging.min_rows > self.prefill_chunk_size):
            raise ValueError("prefill staging row threshold exceeds the prepared prefill capacity")
        if self.packed_prefill and not _has_terminal_prefill_op():
            raise ValueError(
                "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
            )
        request_capacity(self.max_active)
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared widths")
        if (
            self.minimum_pages < 0
            or (not is_hs_peer and self.minimum_pages == 0)
            or self.snapshot_budget_bytes <= 0
            or self.headroom_bytes < 0
        ):
            raise ValueError("page and snapshot budgets must be positive and headroom nonnegative")
        if self.kv_pages is not None and (type(self.kv_pages) is not int or self.kv_pages < self.minimum_pages):
            raise ValueError("kv_pages must cover the minimum page capacity")

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self):
        world = len(self.devices)
        supported = self.parameters.row_shard_prefill_world_sizes
        min_shard_align = None
        if world == 8:
            min_shard_align = _row_shard_min_shard_align()
            if supported is not None and len(supported) > 0 and 8 not in supported:
                supported = (*supported, 8)
        alignment = row_shard_prefill_alignment(
            row_shard_prefill=self.row_shard_prefill,
            world_size=world,
            stream_overlap=self.stream_overlap,
            supported_world_sizes=supported,
            min_shard_align=min_shard_align,
        )
        ladder = aligned_prefill_capacities(self.prefill_chunk_size, alignment=alignment)
        policy = getattr(self, "policy", None)
        kept = None if policy is None else policy.prefill.prefill_graphs
        if kept is None:
            return ladder
        allowed = set(ladder)
        allowed.update((16, 64, 128))
        if self.prefill_chunk_size % 768 == 0:
            allowed.update(range(768, self.prefill_chunk_size + 1, 768))
        if self.prefill_chunk_size % 512 == 0:
            allowed.update(range(512, self.prefill_chunk_size + 1, 512))
        if not set(kept) <= allowed or kept[-1] != self.prefill_chunk_size:
            raise ValueError(
                f"policy.prefill.prefill_graphs {','.join(map(str, kept))}: must be a subset of the prefill "
                f"ladder {','.join(map(str, ladder))} ending at the chunk {self.prefill_chunk_size}"
            )
        return kept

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
        if self.sm103 is not None:
            return tuple(sorted({(batch, tokens) for batch, _, tokens in self.packed_speculative_depth_shapes}))
        if not self.draft_tokens:
            return ()
        return packed_shapes(
            self.max_active,
            max(self.speculative_widths),
            self.speculative_token_capacity,
            self.speculative_graph_budget,
            getattr(self, "policy", None),
        )

    @property
    def packed_speculative_depth_shapes(self):
        return _packed_speculative_depth_shapes(self.max_active, self.speculative_widths,
            self.speculative_token_capacity, self.speculative_graph_budget) if self.draft_tokens else ()

    @property
    def decode_tokens(self):
        return max(
            self.request_capacity,
            max((tokens for _, tokens in self.packed_speculative_shapes), default=0),
            max(self.copy_draft_widths, default=0),
        )

    @property
    def is_dfly2(self):
        return self.dspark and self.speculative_method == "dfly2"

    @property
    def draft_tokens(self):
        return max(self.speculative_widths) - 1 if self.dspark else 0

    @property
    def draft_block_size(self):
        return (self.draft_tokens + 1) if self.is_dfly2 else self.draft_tokens

    @property
    def all_reduce_tokens(self):
        return max(self.decode_tokens, self.request_capacity * self.draft_block_size,
                   *(capacity for capacity in self.prefill_capacities if capacity < 512))

    @property
    def pcie_all_reduce_tokens(self):
        # Cover [5 * decode_tokens, 5120] BF16 Engram reductions and any prefill
        # capacities that cannot satisfy DmaAllReduce native shard alignment (e.g.
        # 512 / 1024 on TP=3/6 where 5120 % world != 0) in one PCIe all-reduce.
        world = len(self.devices)
        fallback_prefill = [
            capacity
            for capacity in self.prefill_capacities
            if not _prefill_uses_dma(capacity, world, stream_overlap=self.stream_overlap)
        ]
        fallback_prefill.extend(
            packed
            for _, _, packed in self.packed_prefill_shapes
            if not _prefill_uses_dma(packed, world, stream_overlap=self.stream_overlap)
        )
        return max(self.all_reduce_tokens, 5 * self.decode_tokens, *fallback_prefill)

    @property
    def completion_token_capacity(self):
        return max((*self.speculative_widths, *self.copy_draft_widths)) if self.dspark else 1


def _sm89_packed_proposal_cap_enabled(device=None) -> bool:
    raw = sm89_env_raw("FLARE_SM89_PACKED_PROPOSAL_CAP", "auto")
    if raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("", "auto"):
        if device is None:
            return False
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return False
        return tuple(torch.cuda.get_device_capability(dev)) == (8, 9)
    raise ValueError(f"unsupported FLARE_SM89_PACKED_PROPOSAL_CAP={raw!r}")


def _packed_proposal_depth(batch: int, packed_tokens: int, max_drafts: int, *, device=None) -> int:
    if batch < 1 or packed_tokens <= batch or max_drafts < 1:
        raise ValueError("packed proposal depth requires batch >= 1, packed_tokens > batch, and max_drafts >= 1")
    full = min(max_drafts, packed_tokens - 1)
    if batch >= 8 and _sm89_packed_proposal_cap_enabled(device):
        # Match proposal depth to ceil((packed_tokens - batch) / batch) + 1 skew headroom
        # (floor 2) so batch * (1 + eff_drafts) >= packed_tokens without running wasted
        # 7-step DSpark + lm_head loops on B=8/16/32 packed verification shapes.
        min_uniform = (packed_tokens - 1) // batch
        return min(full, max(2, min_uniform + 1))
    return full


@dataclass(frozen=True)
class _DecodePolicy:
    """Decode prologue fusion policy passed to SpeculativePreparation.

    ``fuse_decode_prologue=True`` also sets the default for
    ``early_engram_publish`` in ``PreparedPackedSpeculativeRound``.
    """

    fuse_decode_prologue: bool = True


@dataclass(frozen=True)
class _SpeculationPolicy:
    """Speculation policy container read by parallel draft and packed speculation."""

    decode: _DecodePolicy = _DecodePolicy()


_SPECULATION_POLICY = _SpeculationPolicy()


def _prepare_speculation_catalog(config, speculation, *, add, buffers,
                                 forward_inputs, host_allocate, device):
    if speculation is None:
        return None
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    policy = getattr(config, "policy", None)
    glue_pass2 = bool(policy is not None and policy.decode.glue_pass2)
    copy_drafting = bool(getattr(config, "copy_drafting", False))
    copy_draft_widths = (
        tuple(getattr(config, "copy_draft_widths", ()) or ()) if copy_drafting else ()
    )

    def glue(round_):
        if glue_pass2 and hasattr(round_, "validator"):
            round_.validator.functional_validation = True
        return round_

    confidence = None
    if config.draft_tokens:
        from ignition.components.capacity import proposal_shapes
        from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound

        slots = config.request_capacity
        confidence = host_allocate("proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
        buffers["proposal_confidence"] = confidence.device_view
        prefix_limits = persistent_zeros(slots, torch.int32, device)
        buffers["speculative_prefix_limits"] = prefix_limits
        packed_inputs = (
            *(field for field in forward_inputs if field != "query_lengths"),
            "speculative_prefix_limits",
        )
        if copy_drafting:
            packed_inputs = (*packed_inputs, *COPY_INPUT_NAMES)
        packed_batches = {batch for batch, _ in config.packed_speculative_shapes}
        proposals = {}
        if config.is_dfly2:
            for batch, depth in sorted(proposal_shapes(config.max_active, config.draft_tokens), reverse=True):
                if batch not in packed_batches:
                    continue
                name = f"proposal{batch}x{depth + 1}"
                source = glue(PreparedParallelDraftRound(speculation, batch, depth + 1, name,
                    proposal_only=True))
                source.prepare()
                proposals[(batch, depth)] = source
        else:
            sm89_cap = _sm89_packed_proposal_cap_enabled(device)
            for batch in sorted(packed_batches, reverse=True):
                depths = sorted(
                    {
                        _packed_proposal_depth(batch, packed_tokens, config.draft_tokens, device=device)
                        for b, packed_tokens in config.packed_speculative_shapes
                        if b == batch
                    },
                    reverse=True,
                )
                if batch >= 8 and sm89_cap:
                    # Truncated-block DSpark: size the 3-layer draft backbone to B * eff_drafts
                    # instead of running B * max_drafts (224 at B=32) and discarding future slots.
                    for eff_drafts in depths:
                        name = f"proposal{batch}x{eff_drafts + 1}"
                        proposal_kwargs = {"proposal_only": True}
                        if eff_drafts < config.draft_tokens:
                            proposal_kwargs["draft_block"] = eff_drafts
                        source = glue(PreparedParallelDraftRound(speculation, batch, eff_drafts + 1, name,
                            **proposal_kwargs))
                        source.prepare()
                        proposals[(batch, eff_drafts)] = source
                else:
                    widest = depths[0]
                    widest_name = f"proposal{batch}x{widest + 1}"
                    source = glue(PreparedParallelDraftRound(speculation, batch, widest + 1, widest_name,
                        proposal_only=True))
                    source.prepare()
                    proposals[(batch, widest)] = source
                    backbone = getattr(source, "draft", None)
                    for eff_drafts in depths[1:]:
                        name = f"proposal{batch}x{eff_drafts + 1}"
                        narrower = glue(PreparedParallelDraftRound(speculation, batch, eff_drafts + 1, name,
                            proposal_only=True, draft_backbone=backbone))
                        narrower.prepare()
                        proposals[(batch, eff_drafts)] = narrower
    packed = []
    for batch, packed_tokens in sorted(config.packed_speculative_shapes,
            key=lambda shape: (shape[1], shape[0]), reverse=True):
        logical_width = max(config.speculative_widths)
        eff_drafts = (
            config.draft_tokens
            if config.is_dfly2
            else _packed_proposal_depth(batch, packed_tokens, config.draft_tokens, device=device)
        )
        eff_width = eff_drafts + 1
        copy_active = bool(copy_drafting and eff_drafts >= 1)
        target_name = f"verification{batch}x{eff_width}-tokens{packed_tokens}"
        target_kwargs = {"copy_drafting": True} if copy_active else {}
        target = glue(PreparedParallelDraftRound(speculation, batch, eff_width, target_name,
            generate_proposals=False, target_token_capacity=packed_tokens,
            reported_verification_width=logical_width, **target_kwargs))
        target.prepare()
        name = f"packed-speculative{batch}x{logical_width}-drafts{eff_drafts}-tokens{packed_tokens}"
        forward_kwargs = dict(
            fuse_decode_prologue=bool(policy is not None and policy.decode.fuse_decode_prologue),
        )
        if copy_active:
            forward_kwargs["copy_drafting"] = True
        forward = PreparedPackedSpeculativeRound(proposals[(batch, eff_drafts)], target, prefix_limits,
            confidence.device_view, name=name, **forward_kwargs)
        packed.append((name, forward, batch, logical_width, packed_tokens, eff_drafts, copy_active))
    for batch, _ in reversed(config.speculative_shapes):
        name = f"speculative{batch}x1"
        forward = glue(PreparedParallelDraftRound(speculation, batch, 1, name))
        forward.prepare()
        add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
    for name, forward, batch, logical_width, packed_tokens, eff_drafts, copy_active in packed:
        if copy_active:
            add(name, forward, "speculative", batch, logical_width, packed_inputs,
                enabled=True, packed_tokens=packed_tokens, draft_tokens=eff_drafts,
                copy_proposals_supported=True, copy_only=False,
                stochastic_copy_exact=False)
        else:
            add(name, forward, "speculative", batch, logical_width, packed_inputs,
                enabled=True, packed_tokens=packed_tokens, draft_tokens=eff_drafts)
    if copy_drafting:
        spec_vp = bool(getattr(speculation, "vocabulary_parallel_sampling", False))
        for copy_width in sorted(copy_draft_widths, reverse=True):
            name = f"copy-speculative1x{copy_width}"
            forward = glue(PreparedParallelDraftRound(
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
            ))
            forward.prepare()
            copy_fields = (*forward_inputs, *COPY_INPUT_NAMES)
            # Match PreparedParallelDraftRound.propose_copy() fail-closed ownership:
            # copy-only rounds verify point-mass proposals under Sun-et-al. Leviathan
            # block verification (exact in real arithmetic, realized at standard FP32 /
            # 32-bit Philox precision matching neural verification) whenever vocabulary-
            # parallel point-mass verification is active on the prepared round.
            copy_only_exact = bool(
                getattr(forward, "point_mass_proposal", spec_vp)
                and getattr(forward, "vocabulary_parallel", spec_vp)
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
    return confidence


def _prefill_uses_dma(capacity: int, world: int, *, stream_overlap: bool) -> bool:
    """Return whether a prefill capacity satisfies DmaAllReduce shard alignment."""
    if capacity < 512 or world <= 1:
        return False
    align = world * 8
    if (capacity * 5120) % align != 0:
        return False
    if stream_overlap and capacity >= 1024 and capacity % 2 == 0:
        if ((capacity // 2) * 5120) % align != 0:
            return False
    return True


def _prefill_dma_tokens(config) -> int:
    """Compute the DmaAllReduce token capacity needed across all prepared prefill graphs."""
    def _full_tokens(cap: int) -> int:
        return ((cap * 6 + 4) // 5 + 63) // 64 * 64

    world = len(config.devices)
    dma_caps = tuple(
        cap
        for cap in config.prefill_capacities
        if _prefill_uses_dma(cap, world, stream_overlap=config.stream_overlap)
    )
    if not dma_caps:
        return _full_tokens(config.prefill_chunk_size)
    if (
        not config.row_shard_prefill
        or not config.stream_overlap
        or config.prompt_logprobs
        or world <= 1
    ):
        return _full_tokens(max(dma_caps))

    policy = getattr(config, "policy", None)
    weights = None if policy is None else policy.prefill.row_shard_weights
    align = _row_shard_dma_alignment(world)
    needed = 0
    for cap in dma_caps:
        if cap >= 768 and cap % align == 0:
            splits, _ = compute_row_shard_splits(cap // 2, world, weights)
            needed = max(needed, world * max(splits))
        else:
            needed = max(needed, _full_tokens(cap))
    for _, _, packed in getattr(config, "packed_prefill_shapes", ()):
        if _prefill_uses_dma(packed, world, stream_overlap=config.stream_overlap):
            needed = max(needed, _full_tokens(packed))
    return needed or _full_tokens(max(dma_caps))


def _small_peer_slab_bytes(config, verification_samples: int, world: int) -> int:
    """Compute exact 2 MiB-aligned PeerSlab capacity packing small collectives.

    Uses ``b12x.comm.pcie.pcie_dcp_a2a._staging_layout`` (including WordExchange chunk banks and
    per-entry 256-byte PeerSlab alignment) so small collectives never overflow the slab into an
    extra 16 MiB VMM chunk.
    """
    from .weights import main_projection_partition

    def _align256(nbytes: int) -> int:
        return ((int(nbytes) + 255) // 256) * 256

    try:
        from b12x.comm.pcie import pcie_dcp_a2a as _dcp_mod
    except ImportError:
        _dcp_mod = None

    def _dcp_bytes(rows: int, cols: int) -> int:
        if _dcp_mod is not None and hasattr(_dcp_mod, "_staging_layout") and cols % (world * 64) == 0:
            signal_bytes = int(getattr(_dcp_mod, "_SIGNAL_BYTES", 266240))
            try:
                from b12x.comm.pcie import pcie_oneshot as _oneshot_mod

                loader = getattr(_oneshot_mod, "_load_extension", None)
                if callable(loader):
                    mod = loader()
                    if mod is not None and hasattr(mod, "meta_size"):
                        signal_bytes = max(signal_bytes, int(mod.meta_size()))
            except Exception:
                pass
            layout = _dcp_mod._staging_layout(
                signal_bytes=signal_bytes,
                world_size=world,
                max_batch_size=rows,
                total_heads=cols // 64,
                head_dim=64,
            )
            return _align256(int(layout.slab_bytes))
        per_bank = rows * cols * 2 + rows * (cols // 64) * 4 + 4096
        local_elems = cols // world
        ex_words = min(8192 if world == 8 else 4096, rows * local_elems // 2) if world in (2, 3, 4, 8) else 0
        ex_chunks = (ex_words + 63) // 64
        per_bank += ex_chunks * world * 64 * 8
        counter_bytes = _align256(ex_chunks * 4) if ex_chunks else 0
        return _align256(2 * per_bank + counter_bytes + (288 << 10))

    sample_rows = max(verification_samples, config.request_capacity * config.draft_block_size)
    vocab_rows, _ = vocabulary_channels(config, sample_rows)
    _, local_vocab = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
    policy = getattr(config, "policy", None)
    total = 0
    if vocab_rows == 1:
        total += _dcp_bytes(1, local_vocab * world * 2)
    if config.dspark:
        total += _align256(320 << 10)  # result_collective
        part = main_projection_partition(5120, TensorParallelShard(0, world))
        if part is not None:
            total += _dcp_bytes(
                max(128, config.decode_tokens, config.packed_prefill_max_tokens),
                (part[1] - part[0]) * world,
            )
    if config.vocabulary_parallel_sampling:
        total += _dcp_bytes(verification_samples, 64 * world)
        total += _dcp_bytes(verification_samples, 512 * world)
        if getattr(config, "copy_drafting", False) and getattr(config, "copy_draft_widths", ()):
            from hyperflare_recipes.components.vocabulary_sampling import (
                SUMMARY_WORDS,
                verification_summary_words,
            )

            for words in sorted({
                verification_summary_words(w)
                for w in config.copy_draft_widths
                if verification_summary_words(w) > SUMMARY_WORDS
            }):
                max_w = max(
                    w for w in config.copy_draft_widths
                    if verification_summary_words(w) == words
                )
                total += _dcp_bytes(
                    max(verification_samples, max_w), words * 2 * world
                )
    if getattr(config, "dcp", False):
        dcp_deg = int(getattr(config, "dcp_degree", world))
        dcp_subgroup = 1 < dcp_deg < world
        if not dcp_subgroup:
            dcp_rows = max(config.decode_tokens, 64)
            dcp_owner_rows = (dcp_rows + dcp_deg - 1) // dcp_deg
            _dcp_topk_mod = load_dcp_b12x_module(
                "b12x.comm.pcie.pcie_dcp_topk",
                "_candidate_staging_layout",
                "_SIGNAL_BYTES",
                context="DeepSeek V4.1 DCP peer-slab sizing",
            )
            sig_bytes = int(_dcp_topk_mod._SIGNAL_BYTES)

            def _dcp_topk_slab_bytes(topk_k: int) -> int:
                return _align256(
                    int(
                        _dcp_topk_mod._candidate_staging_layout(
                            signal_bytes=sig_bytes,
                            max_rows=dcp_rows,
                            topk=topk_k,
                            world_size=dcp_deg,
                            counted=True,
                        ).slab_bytes
                    )
                )

            _sm_ag_mod = load_dcp_b12x_module(
                "b12x.comm.pcie.pcie_sm_allgather",
                "_sm_allgather_layout",
                context="DeepSeek V4.1 DCP peer-slab sizing",
            )
            ag_max_bytes = dcp_deg * dcp_owner_rows * DCP_BLOCK_TOPK * 4
            dcp_topk_ag_slab = _align256(
                int(_sm_ag_mod._sm_allgather_layout(max_bytes=ag_max_bytes, world_size=dcp_deg).slab_bytes)
            )
            total += _dcp_topk_slab_bytes(DCP_TOPK) + _dcp_topk_slab_bytes(DCP_BLOCK_TOPK) + dcp_topk_ag_slab
        if (
            not getattr(getattr(config, "tiered_moe_offload", None), "enabled", False)
            and getattr(config, "row_shard_attention", False)
            and getattr(config, "prefill_chunk_size", 0) >= 768
            and world > 1
            and _dma_all_reduce_capable_target()[0] is not None
        ):
            max_iq_shard = min(
                DCP_IQ_GATHER_MAX_SHARD_ROWS,
                max(1, config.prefill_chunk_size // (2 * world)),
            )
            iq_shard_bytes = _align256(max_iq_shard * 1152 * 2)
            total += _align256((world - 1) * iq_shard_bytes + 272 * 128 + 4096)
    if (
        policy is not None
        and policy.prefill.defer_cr_mlp1_mode == "512"
        and getattr(config, "row_shard_attention", False)
        and getattr(config, "prefill_chunk_size", 0) >= 768
        and world > 1
        and _dma_all_reduce_capable_target()[0] is not None
    ):
        weights = policy.prefill.row_shard_weights
        if config.prefill_chunk_size % (2 * world * 128) == 0:
            splits, _ = compute_row_shard_splits(config.prefill_chunk_size // 2, world, weights)
            max_kv_shard_rows = max(splits)
        else:
            max_kv_shard_rows = config.prefill_chunk_size // (2 * world)
        if max_kv_shard_rows > 0:
            shard_bytes = _align256(max_kv_shard_rows * 512 * 2)
            total += _align256((world - 1) * shard_bytes + 272 * 128 + 4096)
    if config.dspark and getattr(config, "global_kv_tap_checkpoint", None) is not None:
        total += pcie_dcp_staging_bytes(
            rows=max(16, config.request_capacity),
            cols=GLOBAL_KV_TAP_PCIE_SYNC_COLS_PER_RANK * world,
            world_size=world,
        )
    if total <= 0:
        return 2 << 20
    gran = 2 << 20
    return ((total + gran - 1) // gran) * gran


def _global_kv_index_sync_runtime(
    config, group, device, *, coordinator, core_storage, collective, small_ipc=None
):
    """Allocate a compact 2048 B/req (1024 BF16 cols/rank) PCIe sync channel for GlobalKVTap."""
    if (
        getattr(config, "global_kv_tap_checkpoint", None) is None
        or not config.dspark
        or len(config.devices) < 2
    ):
        return None
    if coordinator is not None and coordinator.spans_hosts:
        return collective
    world = len(config.devices)
    sync_rows = max(16, config.request_capacity)
    ipc = core_storage.peer_storage if small_ipc is None else small_ipc
    return create_all_gather_runtime(
        group,
        device,
        max_rows=sync_rows,
        columns=GLOBAL_KV_TAP_PCIE_SYNC_COLS_PER_RANK * world,
        ipc=ipc,
    )


def _collective_runtimes(config, group, device, *, coordinator, core_storage, verification_samples,
                         load_engram_full=False, small_ipc=None):
    """Share one RoCE channel across ordered graph collectives on separate hosts."""
    if len(config.devices) == 1:
        return None, None, None, None, None
    tokens = max(config.prefill_chunk_size, config.decode_tokens, config.request_capacity * config.draft_block_size)
    sample_rows = max(verification_samples, config.request_capacity * config.draft_block_size)
    layouts = ()
    if config.dspark:
        from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        batch = max(config.batch_capacities)
        layouts = (SpeculativeAcceptance.broadcast_layout(batch, max(config.speculative_widths)),)
        if config.draft_tokens:
            layouts += (PreparedDraftBlockBroadcast.broadcast_layout(batch, config.draft_tokens),)
    if coordinator.spans_hosts:
        from hyperflare_recipes.components.collectives import packed_broadcast_layout
        from .weights import main_projection_partition

        result_bytes = max((packed_broadcast_layout(layout.values())[1] for layout in layouts), default=0)
        _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
        main_part = (
            main_projection_partition(5120, TensorParallelShard(0, len(config.devices)))
            if config.dspark else None
        )
        context_gather_bytes = (
            max(128, config.decode_tokens, config.packed_prefill_max_tokens) * (main_part[1] - main_part[0]) * 2
            if main_part is not None else 0
        )
        from hyperflare_recipes.components.vocabulary_sampling import verification_summary_words

        copy_gather_bytes = max(
            (w * verification_summary_words(w) * 4 for w in getattr(config, "copy_draft_widths", ())),
            default=0,
        )
        gather_bytes = max(sample_rows * local_vocab * 4,
                           context_gather_bytes,
                           (result_bytes + 15) // 16 * 16,
                           copy_gather_bytes)
        decode_tokens = max(config.all_reduce_tokens, config.decode_tokens * 5)
        runtime = create_roce_runtime(group, device, max_tokens=decode_tokens, pipe_tokens=tokens,
            hidden_size=5120, gather_bytes=gather_bytes, ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage)
        return runtime, runtime, runtime, runtime if layouts else None, runtime if config.dspark else None
    ipc = core_storage.peer_storage
    world = len(config.devices)
    policy = getattr(config, "policy", None)
    if config.tiered_moe_offload.enabled:
        # Helios rejects combining peer DMA copy nodes with AsyncTransfer channels.
        collective = create_all_reduce_runtime(
            group,
            device,
            max_tokens=max(config.pcie_all_reduce_tokens, config.prefill_chunk_size),
            hidden_size=5120,
            ipc=ipc,
        )
        prefill = None
    else:
        dma_ar_mode, dma_ar_target = _dma_all_reduce_capable_target()
        rs_only_prefill = bool(
            policy is not None
            and policy.prefill.rs_only_dma
            and dma_ar_mode is not None
            and config.row_shard_prefill
            and config.stream_overlap
            and not config.prompt_logprobs
            and world > 1
        )
        has_dma_prefill = any(
            _prefill_uses_dma(cap, world, stream_overlap=config.stream_overlap)
            for cap in (
                *config.prefill_capacities,
                *(packed for _, _, packed in getattr(config, "packed_prefill_shapes", ())),
            )
        )
        compact_oneshot = bool(
            policy is not None
            and policy.memory.compact_oneshot
            and config.row_shard_prefill
            and config.stream_overlap
            and not config.prompt_logprobs
            and world > 1
            and (rs_only_prefill or has_dma_prefill)
        )
        if compact_oneshot:
            small_prefill_floor = 128 if any(cap < 512 for cap in config.prefill_capacities) else 0
            collective_tokens = max(
                config.decode_tokens,
                config.request_capacity * config.draft_block_size,
                small_prefill_floor,
            )
        else:
            collective_tokens = config.pcie_all_reduce_tokens
        if policy is not None and policy.memory.engram_single_chunk_decode:
            collective_tokens = max(collective_tokens, ENGRAM_SINGLE_CHUNK_DECODE_TOKENS)
        if getattr(config, "dcp", False):
            collective_tokens = max(collective_tokens, 128)
        collective = create_all_reduce_runtime(group, device, max_tokens=collective_tokens, hidden_size=5120, ipc=ipc)
        if has_dma_prefill:
            row_align = world // math.gcd(world, 5120 // 8)
            row_pad = row_align if row_align > 1 else 0
            if not load_engram_full and not config.row_shard_prefill:
                dma_tokens = ((config.prefill_chunk_size + 63) // 64) * 64 + row_pad
            else:
                dma_tokens = _prefill_dma_tokens(config) + row_pad
            use_memop_sync = bool(policy is not None and getattr(policy.prefill, "use_memop_sync", False))
            sym_ag_fast_mode = 1 if policy is None else int(getattr(policy.prefill, "sym_ag_fast_mode", 1))
            if rs_only_prefill and dma_ar_mode == "wrapper":
                prefill = dma_ar_target(group, device,
                    max_tokens=dma_tokens, hidden_size=5120, ipc=ipc, all_reduce_capable=False,
                    **_dma_runtime_kwargs(dma_ar_target, use_memop_sync=use_memop_sync, sym_ag_fast_mode=sym_ag_fast_mode))
            elif rs_only_prefill and dma_ar_mode == "direct":
                prefill = dma_ar_target(exchange_group=group, device=device,
                    max_bytes=dma_tokens * 5120 * 2, ipc=ipc, all_reduce_capable=False,
                    **_dma_runtime_kwargs(dma_ar_target, use_memop_sync=use_memop_sync, sym_ag_fast_mode=sym_ag_fast_mode))
            else:
                prefill = create_dma_all_reduce_runtime(group, device,
                    max_tokens=dma_tokens, hidden_size=5120, ipc=ipc,
                    **_dma_runtime_kwargs(create_dma_all_reduce_runtime, use_memop_sync=use_memop_sync, sym_ag_fast_mode=sym_ag_fast_mode))
        else:
            prefill = None
    _, local_vocab = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
    vocabulary_rows, draft_vocabulary_channel = vocabulary_channels(config, sample_rows)
    vocab_ipc = small_ipc if (small_ipc is not None and vocabulary_rows == 1) else ipc
    vocabulary = create_all_gather_runtime(group, device, max_rows=vocabulary_rows,
        columns=local_vocab * world * 2, ipc=vocab_ipc)
    draft_vocabulary = (
        create_all_gather_runtime(group, device, max_rows=sample_rows,
            columns=local_vocab * world, ipc=ipc)
        if draft_vocabulary_channel
        else None
    )
    result_ipc = ipc if small_ipc is None else small_ipc
    result = create_result_broadcast_runtime(group, device, layouts=layouts, ipc=result_ipc) if layouts else None
    return collective, prefill, vocabulary, result, draft_vocabulary


def _embedding_gather_runtime(config, group, device, *, coordinator, core_storage, collective, sharded_embedding):
    """Allocate a column all-gather channel when token embeddings are sharded across ranks."""
    if not sharded_embedding or len(config.devices) < 2:
        return None
    if coordinator.spans_hosts:
        return collective
    max_tokens = max(config.prefill_chunk_size, config.decode_tokens,
                     config.request_capacity * config.draft_block_size)
    embed_rows = max(min(max_tokens, 512), config.decode_tokens)
    return create_all_gather_runtime(
        group, device, max_rows=embed_rows, columns=5120, ipc=core_storage.peer_storage)


def _prefill_graph_collectives(mode, capacity, *, collective, prefill_collective,
                               world_size, sm89, spans_hosts, stream_overlap=True):
    """Select DMA only for aligned prefills, including the 128-row suffix on Ada TP8."""
    from b12x.comm import pcie

    if mode != "prefill" or prefill_collective is None:
        return collective, None
    if sm89 and world_size == 8 and not spans_hosts and capacity >= 128:
        return prefill_collective, None
    if capacity >= 512 and (
        not isinstance(prefill_collective, pcie.DmaAllReduce)
        or _prefill_uses_dma(capacity, world_size, stream_overlap=stream_overlap)
    ):
        return prefill_collective, collective
    return collective, None


class _CaptureCollectives:
    """Combine multiple collective runtimes into one capture and warmup handle."""

    def __init__(self, *collectives):
        seen: set[int] = set()
        items = []
        for item in collectives:
            if item is not None and id(item) not in seen:
                seen.add(id(item))
                items.append(item)
        self._items = tuple(items)
        self._saved_spin_limits: list[tuple[object, list[tuple[object, object]]]] = []

    @property
    def spin_limit(self):
        limits = [
            limit
            for item in self._items
            if (limit := getattr(item, "spin_limit", None)) is not None
        ]
        return min(limits) if limits else None

    @spin_limit.setter
    def spin_limit(self, value) -> None:
        if self._saved_spin_limits and value == self._saved_spin_limits[-1][0]:
            _, saved = self._saved_spin_limits.pop()
            for item, prev in saved:
                item.spin_limit = prev
            return
        targets = [
            (item, getattr(item, "spin_limit"))
            for item in self._items
            if hasattr(item, "spin_limit")
        ]
        if value is None:
            self._saved_spin_limits.clear()
        elif targets:
            non_none = [limit for _, limit in targets if limit is not None]
            prev_key = min(non_none) if non_none else None
            self._saved_spin_limits.append((prev_key, targets))
        for item, _ in targets:
            item.spin_limit = value

    @contextlib.contextmanager
    def capture(self, stream=None):
        with contextlib.ExitStack() as stack:
            for item in self._items:
                stack.enter_context(enter_runtime_capture(item, stream=stream))
            yield


def _capture_collective_target(*collectives):
    """Return a single collective handle suitable for ``capture_forwards(collective=...)``."""
    seen: set[int] = set()
    unique = []
    for item in collectives:
        if item is not None and id(item) not in seen:
            seen.add(id(item))
            unique.append(item)
    if not unique:
        return None
    if len(unique) == 1:
        return unique[0]
    return _CaptureCollectives(*unique)


def _admission_host_allocator(policy, host_allocator):
    """Return ``host_allocator`` when policy places admission histograms in mapped host memory."""
    if policy is not None and policy.memory.admission_histogram_host:
        return host_allocator
    return None


def _release_preparation_session_owners(session, *, tight_tp3_resident: bool) -> None:
    """Release tuning, example, and compiled-program owners before retiring scratch pools."""
    if tight_tp3_resident:
        clear_tuning_owners = getattr(session, "clear_tuning_owners", None)
        if callable(clear_tuning_owners):
            clear_tuning_owners()
        else:
            clear_private_tuning_owners = getattr(session, "_clear_tuning_owners", None)
            if callable(clear_private_tuning_owners):
                clear_private_tuning_owners()
    if hasattr(session, "release_example_owners"):
        session.release_example_owners()
    if hasattr(session, "reclaim_programs"):
        session.reclaim_programs()


class _ProcessGroupCloser:
    """Destroy recipe-created torch.distributed subgroup ProcessGroups on teardown."""

    def __init__(self, groups=()):
        self._groups: list[object] = [g for g in groups if g is not None]
        self._closed = False

    def add(self, pg) -> None:
        if pg is not None:
            self._groups.append(pg)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        import logging
        import torch.distributed as _dist

        destroy = getattr(_dist, "destroy_process_group", None)
        if not callable(destroy):
            return
        logger = logging.getLogger(__name__)
        for pg in self._groups:
            try:
                destroy(pg)
            except Exception as exc:
                logger.warning("Failed to destroy DCP subgroup ProcessGroup during teardown: %s", exc)


def _close_dcp_cleanup(resources: list[object]) -> None:
    """Close partially/fully allocated DCP resources before ProcessGroup teardown on failure."""
    import logging

    logger = logging.getLogger(__name__)
    seen: list[object] = []
    deferred_pg: list[_ProcessGroupCloser] = []
    for res in resources:
        if res is None or any(res is existing for existing in seen):
            continue
        seen.append(res)
        if isinstance(res, _ProcessGroupCloser):
            deferred_pg.append(res)
            continue
        close_fn = getattr(res, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:
                logger.warning("Failed to close DCP resource %r during teardown: %s", res, exc)
    for closer in deferred_pg:
        try:
            closer.close()
        except Exception as exc:
            logger.warning("Failed to close DCP subgroup ProcessGroup closer during teardown: %s", exc)


def _validate_dcp_subgroup_support(core_storage, coordinator) -> None:
    """Fail closed when subgroup DCP lacks PeerStorage.for_group or register_group hooks."""
    peer_storage = None if core_storage is None else getattr(core_storage, "peer_storage", None)
    if peer_storage is None or not hasattr(peer_storage, "for_group"):
        raise RuntimeError(
            "DeepSeek V4.1 subgroup DCP requires PeerStorage.for_group on core_storage.peer_storage"
        )
    if coordinator is None or not hasattr(coordinator, "register_group"):
        raise RuntimeError(
            "DeepSeek V4.1 subgroup DCP requires CollectivePreparation.register_group on coordinator"
        )


# Side-stream purposes in DeepSeek-V4.1 that may invoke cuBLAS during warmup/capture:
# - `ds41-index`: IndexSideChain runs `UnquantizedProjection` (`project_gates`, `index_weight`).
# - `dspark-context`: PreparedContext side stream runs MXFP8 projections with `activation_mode="auto"`.
# All other DS41 side streams (`ds41-engram`, `ds41-prefill-shared`, `ds41-decode-shared`,
# `ds41-l2-prefetch`, `mhc`, `ds41-logprobs`, `ds41-host-embed`, `ds41-csf-decode`,
# `ds41-wgather-unpack`, `ds41-kv-p2p`) never invoke cuBLAS; excluding them avoids allocating
# dead 8 MiB workspace blocks per stream in `_cublas_workspace_pool`.
_CUBLAS_AUX_SIDE_STREAM_PURPOSES: tuple[str, ...] = ("ds41-index", "dspark-context")


def _register_cublas_auxiliary_streams(session, device, *, policy) -> None:
    """Register only cuBLAS-using DS41 side streams and skip unused arena aux cuBLAS seeding."""
    from hyperflare_recipes.components import side_streams as _side_streams

    session.add_auxiliary_streams(
        _side_streams.streams_on(device, _CUBLAS_AUX_SIDE_STREAM_PURPOSES)
    )
    if policy is not None and policy.decode.index_side_stream:
        # When `index_side_stream` is active, `ConcurrentAttentionAux` omits `index_weight`
        # from `arena._auxiliary_stream`, leaving no cuBLAS callers on the arena aux stream.
        if hasattr(session, "set_skip_arena_aux_cublas_seed"):
            session.set_skip_arena_aux_cublas_seed(True)
        else:
            session._skip_arena_aux_cublas_seed = True


def _flush_examples_declaration_pools(
    examples: dict,
    examples_pools: list,
    *,
    next_pool_factory=None,
) -> None:
    """Flush declaration example pools across both new and unmodified flare 0.7.4 ABIs."""
    if not examples_pools:
        return
    if flush_declaration_pool is not None:
        if next_pool_factory is not None:
            flush_declaration_pool(examples, next_pool=next_pool_factory())
            for _ep in examples_pools[:-1]:
                if _ep.pool is not None and not _ep.unbacked:
                    _ep.release_backing()
        else:
            flush_declaration_pool(examples)
            for _ep in examples_pools:
                if _ep.pool is not None and not _ep.unbacked:
                    _ep.release_backing()
    else:
        for _stale_key in examples.pop(("declaration_tensor.pool_keys",), ()):
            examples.pop(_stale_key, None)
        examples.pop(("declaration_tensor.pool",), None)
        if next_pool_factory is None:
            examples.pop(("declaration_tensor.pool_factory",), None)
        examples[("declaration_tensor.pool_bytes",)] = 0
        for _ep in examples_pools:
            if _ep.pool is not None and not _ep.unbacked:
                _ep.release_backing()
        if next_pool_factory is not None:
            examples[("declaration_tensor.pool",)] = next_pool_factory()


def _release_core_storage_preparation_caches(
    core_storage, device, *, tight_tp3_resident: bool
) -> None:
    """Release idle cached segments held by ``core_storage`` before graph capture.

    Drops an idle retained pool unconditionally when no retained storage scope is active.
    On tight TP=3 resident exports, also rotates ``core_storage.pool`` to a fresh
    ``torch.cuda.MemPool`` backed by the same allocator so PyTorch 2.x returns ~1 GiB of
    0-allocated cached segments to CUDA while keeping live allocations intact.
    """
    if core_storage is None:
        return
    if (
        getattr(core_storage, "_retained_storage_depth", 0) == 0
        and getattr(core_storage, "_retained_pool", None) is not None
    ):
        core_storage._retained_pool = None
    if (
        not tight_tp3_resident
        or getattr(core_storage, "_scope", None) is None
        or getattr(core_storage, "_allocator", None) is None
    ):
        return
    import gc

    gc.collect()
    torch.cuda.synchronize(device)
    old_scope = core_storage._scope
    old_pool = core_storage.pool
    old_scope.__exit__(None, None, None)
    new_pool = torch.cuda.MemPool(core_storage._allocator.allocator())
    core_storage._preparation_pools.add(new_pool.id)
    core_storage.pool = new_pool
    core_storage._scope = torch.cuda.use_mem_pool(new_pool, device=core_storage.device)
    core_storage._scope.__enter__()
    del old_scope, old_pool
    gc.collect()
    torch.cuda.empty_cache()


def _release_dynamic_regions(core_storage, unbacked_dynamic):
    """Unmap VMM backing for dynamic KV/state regions while preserving their virtual reservations."""
    for region in core_storage.dynamic_regions:
        if region.nbytes <= 0:
            continue
        unbacked_dynamic.append((region, region.nbytes))
        while region.mappings:
            addr, sz = region.mappings[-1]
            region.cuda.call("cuMemUnmap", ctypes.c_uint64(addr), ctypes.c_size_t(sz))
            region.mappings.pop()
            region.nbytes -= sz


def _restore_dynamic_regions(unbacked_dynamic):
    """Restore VMM backing for previously unmapped dynamic KV/state regions."""
    while unbacked_dynamic:
        region, saved_nbytes = unbacked_dynamic[-1]
        region.grow(saved_nbytes)
        unbacked_dynamic.pop()


def _bind_reference_draft_heads(model, config, *, shared_mxfp8_head=None):
    if shared_mxfp8_head is None:
        shared_mxfp8_head = getattr(config, "shared_mxfp8_head", None)
    if shared_mxfp8_head is None:
        cfg_sm89 = getattr(config, "is_sm89", None)
        if cfg_sm89 is None:
            caps = getattr(config, "preparation_capabilities", None) or ()
            devices = getattr(config, "devices", None) or ()
            cfg_sm89 = (bool(caps) and all(cap == (8, 9) for cap in caps)) or (
                (8, 9) in caps and _devices_are_sm89(devices)
            )
        shared_mxfp8_head = _sm89_shared_mxfp8_head_enabled(
            sm89=bool(cfg_sm89),
            world_size=len(getattr(config, "devices", None) or ()),
        )
    if model.draft is None or (
            not shared_mxfp8_head
            and config.draft_head_quantization is None
            and config.markov_head_quantization is None):
        return
    if model.draft_head is not None or model.target_head is not None or model.markov_head is not None:
        return
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

    draft_head = target_head = None
    if shared_mxfp8_head:
        target_head = draft_head = mxfp8_draft_head(model.lm_head.weight)
    elif config.draft_head_quantization == "nvfp4":
        draft_head = nvfp4_draft_head(model.lm_head.weight)
    elif config.draft_head_quantization == "mxfp8":
        draft_head = mxfp8_draft_head(model.lm_head.weight)
        target_head = draft_head
    markov_head = (fp8_markov_head(model.draft.markov_w2.weight)
                   if config.markov_head_quantization == "fp8" else None)
    model.bind_draft_heads(draft_head=draft_head, target_head=target_head, markov_head=markov_head)


def _prepare_reference_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    if getattr(config, "dcp_degree", 1) != 1:
        raise ValueError("reference SM103 model does not support DCP")
    import gc
    from deepinfer.model_executor.execution_settings import ExecutionSettings
    from deepinfer.model_executor.parallel_utils.parallel_state import LocalProcessGroup, PG
    from ignition.preparation.persistent import allocated_tensor_bytes
    from .config import ModelConfig
    from .reference_checkpoint import ReferenceCheckpoint
    from .reference_engram import ReferenceEngramDelivery
    from .reference_model import (
        ReferenceExpertPreparation, ReferenceModel, reference_yoco_keep_tokens,
    )
    from .reference_parameters import ReferenceParameters

    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    if config.sm103 is not None and config.sm103.dynamic_mover is not None:
        bind_worker = getattr(core_storage, "bind_worker_sm_count", None)
        if callable(bind_worker):
            bind_worker(config.sm103.dynamic_mover.worker_sm_count)
    if rank != 0 or group is not None or len(config.devices) != 1:
        raise ValueError("reference SM103 preparation requires one local GPU rank")
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("reference SM103 preparation requires an SM103 GPU")
    if torch.distributed.is_initialized():
        raise ValueError("reference SM103 preparation requires single-device process geometry")
    if PG.world is None:
        PG.initialize_local()
    if not isinstance(PG.world, LocalProcessGroup):
        raise ValueError("reference SM103 preparation requires LocalProcessGroup")

    with phase(progress, "Inspect checkpoint"):
        checkpoint = ReferenceCheckpoint(snapshot)
        metadata_path = checkpoint.source.metadata_path
        model_config = ModelConfig.load(metadata_path)
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")
    dspark_loaded = config.dspark and config.draft_tokens > 0
    config.sm103.validate_model(model_config, dspark=dspark_loaded)
    modes = serving_modes(config.dspark, config.mtp_only)
    verification_width = max(config.speculative_widths) if dspark_loaded else 1
    yoco_keep_tokens = reference_yoco_keep_tokens(
        model_config.decoder_start if model_config.decoder_start is not None else model_config.layers,
        model_config.layers, model_config.text["sliding_window"], verification_width,
        config.prefill_chunk_size)
    target_row_set = set(config.prefill_capacities)
    if yoco_keep_tokens is not None:
        target_row_set.add(yoco_keep_tokens)
    if False in modes:
        target_row_set.update(config.batch_capacities)
    if True in modes:
        target_row_set.update(batch for batch, _ in config.speculative_shapes)
        target_row_set.update(tokens for _, _, tokens in config.packed_speculative_depth_shapes)
    target_rows = tuple(sorted(target_row_set))
    draft_rows = tuple(sorted({batch * (width - 1) for batch, width, _ in config.packed_speculative_depth_shapes}))

    identity = hashlib.sha256(json.dumps({"config": json.loads((metadata_path / "config.json").read_text()),
        "headers": [s.header_sha256 for s in checkpoint.source.shards], "world_size": 1,
        "contract": "deepseek41.reference-sm103.v2",
        "sm103": config.sm103.to_dict()}, sort_keys=True).encode()).hexdigest()
    session = RecordedPreparationSession(
        compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
        tuning_replica=config.tuning_replica, native_dense_activations=config.native_dense_activations,
        lock_gpu_clocks=config.lock_gpu_clocks, device=device, checkpoint=identity,
        workload_schema="deepseek41-reference-sm103", numerical_policy="reference-checkpoint",
        coordinator=None, headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
    session.__enter__()

    before_weights = allocated_tensor_bytes(device)
    with phase(progress, "Load reference model and tiered experts"):
        compute_sm_count = 0
        if config.sm103.dynamic_mover is not None:
            import deep_gemm
            from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms

            _, compute_sm_count = query_green_context_compute_sms(
                device.index, config.sm103.dynamic_mover.worker_sm_count
            )
            deep_gemm.set_num_sms(compute_sm_count)
        with core_storage.transient(allow_pinned=True):
            parameters = ReferenceParameters(checkpoint)
            parameters.load_ordinary(device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        delivery = ReferenceEngramDelivery.from_checkpoint(checkpoint, parameters.config.gpt,
            capacity=max(config.prefill_chunk_size, config.decode_tokens),
            sequence=sequence, frame=frame, host_allocator=core_storage.host_allocate)
        verification_samples = (config.request_capacity * max(config.speculative_widths)
                                if config.packed_verification else config.decode_tokens)
        execution = ExecutionSettings(draft_tokens=config.draft_tokens, batch_invariant=False,
            yoco_prefill_truncation="compact" if yoco_keep_tokens is not None else "off",
            index_memory_limit=max(256 << 20, config.context * 1024),
            sampler_topk=0, confidence_temperature=1.)
        model = ReferenceModel(parameters, None, delivery, execution=execution,
            context=config.context, request_capacity=config.request_capacity,
            prefill_tokens=config.prefill_chunk_size, verification_tokens=verification_samples,
            yoco_keep_tokens=yoco_keep_tokens)
        del parameters
        gc.collect()
        release_unused()
        with core_storage.transient():
            _bind_reference_draft_heads(model, config)
            if config.sm103.host_embed_tokens:
                from .reference_model import relocate_embed_tokens_to_host

                relocate_embed_tokens_to_host(model, core_storage)
        gc.collect()
        release_unused()
        torch.cuda.empty_cache()
        with core_storage.transient(allow_pinned=True):
            experts = ReferenceExpertPreparation.load(checkpoint, dict(config.sm103.placements),
                target_rows=target_rows, draft_rows=draft_rows, storage=core_storage,
                kernel_cache=config.kernel_cache, session=session,
                host_lane_clusters=config.sm103.host_lane_clusters, dspark=dspark_loaded,
                dynamic_mover=config.sm103.dynamic_mover, compute_sm_count=compute_sm_count,
                inline_csf=config.sm103.inline_csf)
            model.attach_experts(experts)
        gc.collect()
        release_unused()
        torch.cuda.empty_cache()
    weights_bytes = max(0, allocated_tensor_bytes(device) - before_weights)

    if progress is not None:
        progress(f"Resident reference tensors: {weights_bytes / (1 << 30):.3f} GiB")
    tier_bytes = config.sm103.expert_bytes(model_config, dspark=dspark_loaded)
    return _assemble_reference_prepared_model(model, config=config, metadata_path=metadata_path,
        snapshot_name=snapshot.name, identity=identity, session=session, core_storage=core_storage,
        sequence=sequence, frame=frame, weights_bytes=weights_bytes, tier_bytes=tier_bytes,
        has_vision=model_config.vision is not None, progress=progress,
        compute_sm_count=compute_sm_count)


def _assemble_reference_prepared_model(model, *, config, metadata_path, snapshot_name, identity,
                                       session, core_storage, sequence, frame, weights_bytes,
                                       tier_bytes, has_vision=True, progress=None,
                                       compute_sm_count=0):
    if getattr(config, "dcp_degree", 1) != 1:
        raise ValueError("reference SM103 model does not support DCP")
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from ignition.preparation.tensor_metadata import record_numeric_tensor
    from .reference_cache import ReferenceCacheLayout, ReferenceCacheStorage, ReferenceCacheTransaction
    from .reference_engram import ReferenceEngramHistory
    from .reference_generation import ReferenceGeneration, ReferencePrefill
    from .reference_model import _restore_reference_process_globals, declare_reference_weights
    from .reference_resume import ReferenceResume
    from .reference_speculation import ReferenceSpeculation
    from .reference_vision import ReferenceVision

    device = torch.device("cuda", config.devices[0])
    shard = TensorParallelShard(0, 1)
    experts, delivery = model.experts, model.delivery
    if compute_sm_count == 0 and experts.mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms

        _, compute_sm_count = query_green_context_compute_sms(
            device.index, experts.mover.worker_sm_count
        )
    dspark_loaded = config.dspark and config.draft_tokens > 0
    modes = serving_modes(config.dspark, config.mtp_only)

    with core_storage.transient():
        _bind_reference_draft_heads(model, config)
    from hyperflare_recipes.components.sm103_projection import LOW_LATENCY_FP8_MAX_ROWS

    target_small_rows = sorted({
        *(r for r in config.batch_capacities if r <= LOW_LATENCY_FP8_MAX_ROWS),
        *(b for b, _ in config.speculative_shapes if b <= LOW_LATENCY_FP8_MAX_ROWS),
        *(t for _, _, t in config.packed_speculative_depth_shapes if t <= LOW_LATENCY_FP8_MAX_ROWS),
    })
    draft_small_rows = sorted({
        b * (w - 1) for b, w, _ in config.packed_speculative_depth_shapes
        if 1 <= b * (w - 1) <= LOW_LATENCY_FP8_MAX_ROWS
    })
    _restore_reference_process_globals(compute_sm_count)
    model.bind_low_latency_fp8_projections(
        target_rows=target_small_rows, draft_rows=draft_small_rows,
        session=session, kernel_cache=config.kernel_cache)
    sm103_decode_resources = model.bind_sm103_decode_optimizations(
        target_rows=target_small_rows, draft_rows=draft_small_rows,
        kernel_cache=config.kernel_cache, session=session,
        stream_overlap=config.stream_overlap, compute_sm_count=compute_sm_count)
    with phase(progress, "Allocate reference model state"):
        verification_width = max(config.speculative_widths) if dspark_loaded else 1
        geometry = ReferenceCacheLayout.from_config(model.cfg, verification_width=verification_width,
            page_tokens=PAGE_TOKENS, dspark=dspark_loaded)
        snapshots = geometry.continuation.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = sum(shape[0] for _, shape in geometry.pages)
        total_memory = virtual_device_memory(device, None, tuning_replica=config.tuning_replica)
        max_row_bytes = min(total_memory, 64 << 30)
        max_page_bytes = min(total_memory, 160 << 30)
        pool = ReferenceCacheStorage.allocate(geometry, state_rows + 1, pages, device,
            storage=core_storage,
            maximum_pages=max(pages, max_page_bytes // bytes_per_page),
            maximum_rows=max(state_rows + 1, max_row_bytes // geometry.continuation.row_bytes),
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots))
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        history = ReferenceEngramHistory.from_config(pool.reserved_region("engram_history"), model.cfg)
        requests = DeviceRequestState.allocate(device, vocab_size=model.cfg.vocab_size, capacity=slots)
        inputs = BatchInputs.allocate(max(config.prefill_chunk_size, slots), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=model.cfg.vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)

        vision_state = vision_inputs = vision_prefill = feature_pool = None
        if has_vision and config.image_concurrency:
            tuner = model.vision_language_tuner
            vision_weights = {name: getattr(tuner.params, name)
                              for name in ("image_start", "image_end", "image_newline")}
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            with feature_pool:
                feature_arena = torch.zeros((config.image_concurrency, 4096,
                    vision_weights["image_start"].numel()), dtype=torch.bfloat16, device=device)
            vision_state = VisionState(vision_weights, inputs, vision_prefill, requests, features=4096,
                token_base=model.cfg.vocab_size,
                sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)

        buffers = dict(inputs.buffers(), **delivery.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        expert_stagers = {}
        staging = None if config.sm103 is None else config.sm103.prefill_staging
        if staging is not None:
            from hyperflare_recipes.components.megamoe_staging import PreparedExpertStage

            streams = ([torch.cuda.Stream(device=device, priority=-1) for _ in range(2)]
                       if config.stream_overlap else [None, None])
            placements = dict(config.sm103.placements)
            stage_limit = (model.model.yoco_boundary_layer_idx
                           if model.yoco_keep_tokens is not None and model.yoco_keep_tokens < staging.min_rows
                           else len(model.model.layers))
            mover_layer_indices = (
                {tier: idx for idx, (tier, _) in enumerate(experts.mover.layers)}
                if experts.mover is not None else {}
            )
            for index in range(stage_limit):
                expert = experts.weights[f"layers.{index}.ffn"]
                placement = placements[f"layers.{index}.ffn"]
                host_experts = placement.host
                is_indir = bool(expert.host_tier is not None and getattr(expert.host_tier, "indirection", False))
                cold_budget = (placement.experts - len(placement.hbm)) if is_indir else (
                    0 if expert.host_tier is None else expert.host_tier.rows
                )
                if expert.host_tier is not None and cold_budget >= staging.min_cold_experts:
                    worker_mover = None
                    mover_layer_idx = None
                    if is_indir:
                        stage_map = expert.host_tier.live_slot_map
                        stage_ids = range(expert.host_tier.rows)
                        max_cold_rows = cold_budget
                        if expert.host_tier in mover_layer_indices:
                            worker_mover = experts.mover
                            mover_layer_idx = mover_layer_indices[expert.host_tier]
                    else:
                        stage_map = expert.expert_map
                        stage_ids = host_experts
                        max_cold_rows = None
                    expert_stagers[index] = PreparedExpertStage(
                        expert.host_tier, streams[len(expert_stagers) % 2],
                        stage_map, stage_ids, session=session, workspace=arena,
                        name=f"prefill-stage-{index}", min_cold=staging.min_cold_experts,
                        worker_mover=worker_mover, layer_idx=mover_layer_idx,
                        max_cold_rows=max_cold_rows)
            if not expert_stagers:
                raise ValueError("prefill staging requires eligible target host experts")
        model.bind_prefill_staging(expert_stagers, min_rows=1024 if staging is None else staging.min_rows)

    from ignition.preparation import runtime_core_pb2 as _pb2

    reference_terminal_window = 256
    has_terminal_prefill = (
        hasattr(_pb2, "TERMINAL_PREFILL")
        and model.yoco_keep_tokens is not None
        and config.prefill_chunk_size > reference_terminal_window
    )
    terminal_prefill_count = (
        sum(1 for capacity in config.prefill_capacities if capacity > reference_terminal_window)
        if has_terminal_prefill else 0
    )
    forwards, signatures = {}, {}
    count = (len(modes) * (len(config.prefill_capacities) + terminal_prefill_count + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + len(config.packed_speculative_depth_shapes)
             + (len(config.batch_capacities) if False in modes else 0)
             + (len(PATCH_CAPACITIES) if vision_state is not None else 0))
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    confidence = rng = proposal_generation = proposal_offset = None
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            nonlocal catalog_previous
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields),
                speculation_enabled=enabled, packed_token_capacity=packed_tokens,
                draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, None):
                for capacity in capacities:
                    variants = (
                        (("prefill", False), ("terminal_prefill", True))
                        if has_terminal_prefill and kind == "prefill" and capacity > reference_terminal_window
                        else ((kind, True),)
                    )
                    for graph_kind, terminal in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        batch_op = PreparedBatch(inputs, requests, Metadata.allocate(capacity, rows, blocks, device),
                            mode=mode, shard=shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill
                                if vision_state is not None and mode == "prefill" else None)
                        if terminal:
                            forward = ReferenceGeneration(model, batch_op, history, completion, frame, sequence,
                                session=session, vision=vision_state if mode == "prefill" else None,
                                speculation_enabled=enabled, workspace=arena, name=name)
                        else:
                            forward = ReferencePrefill(model, batch_op, history, completion, frame, sequence,
                                vision=vision_state)
                        fields = ((*forward_inputs, "vision_token_indices", "vision_feature_slot")
                                  if mode == "prefill" and vision_state is not None else forward_inputs)
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)

        if config.dspark:
            rng = SpeculativeRngState.allocate(device, capacity=slots)
            proposal_generation = torch.zeros(slots, dtype=torch.int64, device=device)
            proposal_offset = torch.zeros(slots, dtype=torch.int64, device=device)
            for tensor in (rng.generation, rng.target_offset, proposal_generation, proposal_offset):
                record_numeric_tensor(tensor)
            shared_transaction = ReferenceCacheTransaction(pool) if config.draft_tokens else None
            if config.draft_tokens:
                confidence = core_storage.host_allocate(
                    "proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
                confidence.host_view.zero_()
                buffers["proposal_confidence"] = confidence.device_view
                prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)
                buffers["speculative_prefix_limits"] = prefix_limits
                packed_inputs = tuple(field for field in forward_inputs if field != "query_lengths")
                packed_inputs += ("speculative_prefix_limits",)
            for batch, _ in reversed(config.speculative_shapes):
                name = f"speculative{batch}x1"
                batch_op = PreparedBatch(inputs, requests, Metadata.allocate(batch, batch, blocks, device),
                    mode="decode", shard=shard, pool=pool, verification_width=1)
                forward = ReferenceSpeculation(model, batch_op, history, completion, frame, sequence,
                    rng=rng, proposal_generation=proposal_generation, proposal_offset=proposal_offset,
                    session=session, workspace=arena)
                add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
            for batch, logical_width, packed_tokens in sorted(config.packed_speculative_depth_shapes,
                    key=lambda shape: (shape[2], shape[0], shape[1]), reverse=True):
                depth = logical_width - 1
                name = f"packed-speculative{batch}x{logical_width}-drafts{depth}-tokens{packed_tokens}"
                batch_op = PreparedBatch(inputs, requests, Metadata.allocate(batch, batch, blocks, device),
                    mode="decode", shard=shard, pool=pool, verification_width=logical_width)
                forward = ReferenceSpeculation(model, batch_op, history, completion, frame, sequence,
                    rng=rng, proposal_generation=proposal_generation, proposal_offset=proposal_offset,
                    session=session, prefix_limits=prefix_limits, confidence_output=confidence.device_view,
                    target_token_capacity=packed_tokens, transaction=shared_transaction, workspace=arena)
                add(name, forward, "speculative", batch, logical_width, packed_inputs,
                    enabled=True, packed_tokens=packed_tokens, draft_tokens=depth)

        if vision_state is not None:
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                encoder = ReferenceVision(
                    model.vision_language_tuner, vision_inputs, capacity=capacity, compute_sm_count=compute_sm_count
                )
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        draft_excluded = (tuple(f"layer{model.cfg.num_hidden_layers + i}.window"
                                for i in range(len(model.draft.layers)))
                          if model.draft is not None else ())
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = ReferenceResume(model, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, session=session, speculation_enabled=enabled, workspace=arena, name=name)
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=None, coordinator=None, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled,
                        page_tokens=PAGE_TOKENS,
                        excluded_regions=() if enabled else draft_excluded)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

    h24_split_arrive = None
    try:
        from b12x.attention._shared.mla.h24_decode import shared_split_arrive as _h24_split_arrive
    except ImportError:
        _h24_split_arrive = None
    if _h24_split_arrive is not None and device.type == "cuda":
        h24_split_arrive = _h24_split_arrive(device)
    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        msg = (f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
               f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
               f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        progress(msg)
        progress(f"Graph operand allocation by operation: {catalog_bytes}")

    unbacked_dynamic = []

    def release_dynamic_regions():
        # Dynamic KV and state regions are unbacked while CompilePool workers run because
        # materialize() restores them before warmup and CUDA graph capture.
        if not config.compile_decoder:
            return
        torch.cuda.synchronize(device)
        _release_dynamic_regions(core_storage, unbacked_dynamic)

    def restore_dynamic_regions():
        _restore_dynamic_regions(unbacked_dynamic)

    def materialize():
        restore_dynamic_regions()
        if feature_pool is not None:
            feature_pool.materialize()
        pool.clear_for_preparation()

    if feature_pool is not None:
        torch.cuda.synchronize(device)
        feature_pool.release_backing()
    try:
        with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        arena.release_preparation()
        release_unused()
        # Prefill cold-expert staging forks large staging planes onto auxiliary
        # streams; disabling Inductor peak-memory reordering keeps the fork ahead
        # of smaller main-stream work while retaining storage reuse.
        from hyperflare_recipes.components.pdl_compile import pdl_compile_options

        compile_options = pdl_compile_options(
            device,
            {"reorder_for_peak_memory": False} if expert_stagers else None,
        )
        # DeepGEMM lazily allocates per-stream barrier/workspace tensors on first use and
        # asserts CaptureStatus::None. Because capture_forwards warms on a separate stream,
        # seed the capture stream once here in persistent storage before graph capture.
        import deep_gemm as _dg
        _h = int(model.cfg.hidden_size)
        _hc = int(getattr(model.cfg, "hc_mult", 4))
        _e = 64
        _k = 1
        with core_storage.transient(allow_pinned=True):
            _x = torch.zeros((1, _h), dtype=torch.bfloat16, device=device)
            _res = torch.zeros((1, _hc, _h), dtype=torch.bfloat16, device=device)
            _pm = torch.zeros((1, _hc, 1), dtype=torch.float32, device=device)
            _cm = torch.zeros((1, _hc, _hc), dtype=torch.float32, device=device)
            _fn = torch.zeros((_hc * (_hc + 2), _hc * _h), dtype=torch.float32, device=device)
            _ms = torch.zeros((3,), dtype=torch.float32, device=device)
            _mb = torch.zeros((_hc * (_hc + 2),), dtype=torch.float32, device=device)
            _nw = torch.ones((_h,), dtype=torch.bfloat16, device=device)
            _nres = torch.empty_like(_res)
            _npm = torch.empty_like(_pm)
            _ncm = torch.empty_like(_cm)
            _y = torch.empty_like(_x)
            _gw = torch.zeros((_e, _h), dtype=torch.bfloat16, device=device)
            _gids = torch.empty((1, _k), dtype=torch.int64, device=device)
            _gprob = torch.empty((1, _k), dtype=torch.float32, device=device)
            _ks = torch.zeros((1,), dtype=torch.int32, device=device)
            _ke = torch.zeros((1,), dtype=torch.int32, device=device)
            _sblk = torch.zeros((1, 4), dtype=torch.int32, device=device)
            _cb = torch.zeros((32, _h), dtype=torch.bfloat16, device=device)
            _cd = torch.empty((1, 32), dtype=torch.bfloat16, device=device)
        from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_pools, _warmup_stream

        warm_stream = _warmup_stream(device)
        _seed_warmup_workspaces(warm_stream, device)
        warm_pool = _warmup_pools[torch.cuda.current_device() if device.index is None else device.index]
        mhc_streams = tuple(
            s for s in (stream, getattr(model, "_sm103_aux_stream", None)) if s is not None
        )
        cublaslt_streams = tuple(
            s for s in (getattr(model, "_sm103_aux_kv_stream", None),) if s is not None
        )
        for _seed_stream in (*mhc_streams, warm_stream):
            pool_ctx = (
                torch.cuda.use_mem_pool(warm_pool, device=device)
                if _seed_stream is warm_stream
                else contextlib.nullcontext()
            )
            with pool_ctx, torch.cuda.stream(_seed_stream):
                if hasattr(_dg, "mega_mhc"):
                    _dg.mega_mhc(
                        _x, _res, None, _pm, _cm,
                        fn=_fn, mix_scales=_ms, mix_bases=_mb, hc_mult=_hc,
                        hc_norm_eps=1e-20, hc_pre_eps=1e-6, hc_post_scale=2.0,
                        sinkhorn_eps=1e-6, num_sinkhorn_iters=20,
                        rmsnorm_weight=_nw, rmsnorm_eps=1e-20, rmsnorm_scale=1.0,
                        new_residual=_nres, new_prev_mix=None, new_post_mix=_npm,
                        new_comb_res_mix=_ncm, y_bf16=_y,
                    )
                if _seed_stream in (stream, warm_stream):
                    if hasattr(_dg, "bf16_mega_gate"):
                        _dg.bf16_mega_gate(
                            _x, _gw, num_topk=_k, use_shared_as_routed=False,
                            num_shared_experts=0, routed_scaling_factor=1.0,
                            ep_rank=0, scoring_func="sqrtsoftplus", out=(_gids, _gprob),
                        )
                    if hasattr(_dg, "get_sparse_mqa_logits_metadata"):
                        _dg.get_sparse_mqa_logits_metadata(
                            _ks, _ke, 0, _sblk, torch.float8_e4m3fn, 16,
                        )
            _seed_stream.synchronize()
        for _seed_stream in cublaslt_streams:
            with torch.cuda.stream(_seed_stream):
                if hasattr(_dg, "cublaslt_gemm_nt"):
                    _dg.cublaslt_gemm_nt(_x, _cb, _cd)
            _seed_stream.synchronize()
        del (_x, _res, _pm, _cm, _fn, _ms, _mb, _nw, _nres, _npm, _ncm, _y,
             _gw, _gids, _gprob, _ks, _ke, _sblk, _cb, _cd)
        torch.cuda.empty_cache()
        release_dynamic_regions()
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=None, coordinator=None, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage,
            compile_options=compile_options,
            compile_kinds=("prefill", "terminal_prefill", "decode", "resume", "speculative", "vision"))
        persistent_worker = None
        if experts.mover is not None:
            persistent_worker = experts.mover.capture_worker_graph(
                name="sm103_expert_mover", retain_graphs=config.retain_graphs, stream=stream
            )
            buffers[experts.mover.control_buffer_name] = experts.mover.control_region.device_view
    finally:
        restore_dynamic_regions()
        if feature_pool is not None:
            feature_pool.materialize()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    for stager in expert_stagers.values():
        stager.decision.zero_()
    if experts.mover is not None:
        experts.mover.reset_runtime_state()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    free, total = device_memory_info(device)
    assets = {"tokenizer": verified_file_asset(metadata_path / "tokenizer.json")}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot_name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool,
            image_slots=config.image_concurrency if vision_state is not None else 0,
            page_tokens=PAGE_TOKENS, draft_lag=0 if config.dspark else None, rows=1,
            embedding_tables=range(delivery.num_tables),
            copy_drafting=getattr(config, "copy_drafting", False))}
    staging_estimate = 0
    if config.sm103 is not None and config.sm103.prefill_staging is not None:
        from types import SimpleNamespace
        geom = experts.weights["layers.0.ffn"].workspace.geometry
        staging_model = SimpleNamespace(
            text={"hidden_size": geom.hidden, "moe_intermediate_size": geom.intermediate}
        )
        staging_estimate = config.sm103.staging_bytes(staging_model)
    workspace_bytes = sum(workspace.buffer.nbytes for workspace in {
        id(w.workspace): w.workspace for w in experts.weights.values()}.values())
    expert_host_bytes = sum(region.extent for w in experts.weights.values()
                            if w.host_tier is not None for region in w.host_tier.regions)
    offloaded_bytes = sum(weight_src.nbytes + scale_src.nbytes
                          for weight_src, scale_src in delivery.sources.values())
    memory = {"rank": 0, "world_size": 1, "device": config.devices[0],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights_bytes, "mapped_host_bytes": expert_host_bytes,
        "expert_tier_bytes": tier_bytes,
        "expert_staging_scratch_estimate": staging_estimate,
        "megamoe_workspace_bytes": workspace_bytes,
        "expert_scale_compression": None,
        "sm103": config.sm103.to_dict(),
        "mla_compute_mode": config.mla_compute_mode,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": False,
        "target_logits_dtype": "bfloat16" if getattr(model, "target_head", None) is not None else "float32",
        "draft_logits_dtype": ("bfloat16" if config.draft_head_quantization is not None else "float32") if config.dspark else None,
        "offloaded_bytes": offloaded_bytes,
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * geometry.continuation.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder,
        "draft_prefix_selection": config.draft_prefix_selection}
    if config.dspark:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            packed_speculative_depth_shapes=config.packed_speculative_depth_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(config.packed_speculative_depth_shapes))
    disposable = [delivery.buffers()]
    if vision_state is not None:
        disposable.append(vision_state.arena)
    worker_kwargs = {"persistent_workers": (persistent_worker,)} if persistent_worker is not None else {}
    prepared = PreparedModel(rebuild_weights=declare_reference_weights(model),
        device=config.devices[0], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges(),
            *(storage_ranges((h24_split_arrive,)) if h24_split_arrive is not None else ())),
        export_events=delivery.export_events(),
        embedding_catalog=delivery.resident_catalog(),
        core_data=delivery,
        resources=(model, experts, experts.mover, delivery, history, pool, requests, inputs, admission, commands,
            forwards, compiled, stream, graph_pool, session, h24_split_arrive, rng, proposal_generation, proposal_offset,
            confidence, vision_state, vision_inputs, vision_prefill, feature_pool,
            *sm103_decode_resources),
        close_resources=(),
        **worker_kwargs)
    if experts.mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import attach_worker_metrics_to_export_manifest

        attach_worker_metrics_to_export_manifest(
            prepared, core_storage, control_buffer_name=experts.mover.control_buffer_name
        )
    if confidence is not None:
        prepared.proposal_confidence = confidence.host_view
    return prepared


def _kv_gather_runtime(config, group, device, *, coordinator, core_storage, prefill_collective=None, small_ipc=None):
    """Allocate a peer-to-peer or AG-only DMA KV gather channel for single-host row-sharded attention."""
    if (len(config.devices) < 2
            or coordinator is None
            or coordinator.spans_hosts
            or not config.row_shard_attention
            or config.prefill_chunk_size < 768):
        return None
    world = len(config.devices)
    policy = getattr(config, "policy", None)
    weights = None if policy is None else policy.prefill.row_shard_weights
    if config.prefill_chunk_size % _row_shard_dma_alignment(world) == 0:
        splits, _ = compute_row_shard_splits(config.prefill_chunk_size // 2, world, weights)
        max_kv_shard_rows = max(splits)
    else:
        max_kv_shard_rows = config.prefill_chunk_size // (2 * world)
    if max_kv_shard_rows <= 0:
        return None
    defer_mode = "off" if policy is None else policy.prefill.defer_cr_mlp1_mode
    if prefill_collective is not None and defer_mode != "off":
        use_memop_sync = bool(policy is not None and getattr(policy.prefill, "use_memop_sync", False))
        dma_ar_mode, dma_ar_target = _dma_all_reduce_capable_target()
        kv_hidden = 1024 if defer_mode == "all" else 512
        kv_ipc = small_ipc if (small_ipc is not None and kv_hidden == 512) else core_storage.peer_storage
        if dma_ar_mode == "wrapper":
            return dma_ar_target(
                group, device,
                max_tokens=world * max_kv_shard_rows, hidden_size=kv_hidden,
                ipc=kv_ipc, all_reduce_capable=False,
                **_dma_memop_sync_kwargs(dma_ar_target, use_memop_sync),
            )
        if dma_ar_mode == "direct":
            return dma_ar_target(
                exchange_group=group, device=device,
                max_bytes=world * max_kv_shard_rows * kv_hidden * 2,
                ipc=kv_ipc, all_reduce_capable=False,
                **_dma_memop_sync_kwargs(dma_ar_target, use_memop_sync),
            )
    if prefill_collective is not None and policy is not None and policy.prefill.share_kv_on_prefill:
        return None
    if not _p2p_kv_gather_enabled(device=device):
        return None
    from b12x.comm.pcie.pcie_dcp_a2a import (
        DCP_A2A_REQUIRED_SMS, SUPPORTED_WORLD_SIZES as _DCP_WORLD_SIZES,
    )

    if (world not in _DCP_WORLD_SIZES
            or torch.cuda.get_device_properties(device).multi_processor_count < DCP_A2A_REQUIRED_SMS):
        return None
    kv_max_factor = min(5, _p2p_kv_gather_max_factor(device=device))
    return create_all_gather_runtime(
        group, device, max_rows=kv_max_factor * max_kv_shard_rows,
        columns=512 * world, ipc=core_storage.peer_storage)


def _graph_instantiation_flags_for_kind(kind: str | None) -> int:
    """Return CUDA graph instantiation flags for ``kind``.

    All stream-overlapped graphs preserve per-node stream priority attributes
    (``AUTO_FREE_ON_LAUNCH (1) | USE_NODE_PRIORITY (8) = 9``): prefill uses
    high-priority weight-gather/Engram lookup1 and low-priority shared-down/
    host-embed-B, while decode/speculative graphs rely on ``low_priority=True``
    on ``ds41-engram`` so Engram projection yields SMs to main-stream attention
    and mHC kernels.
    """
    del kind
    return 9


def _w4a8_resident_repack_chunk_experts(world_size: int) -> int:
    """Use a 2-expert repack scratch chunk (7.5 MiB) on tight-VRAM TP=3, 16 experts elsewhere."""
    return 2 if world_size == 3 else 16


def _resolve_resident_canonical_offload_params(
    offload_params: TieredMoeOffloadParameters,
    *,
    lcm_shards: int | None,
    lcm_atom_dir: Path | None,
    tmx_source: object | None,
    device_capability: tuple[int, int] | Callable[[], tuple[int, int]] | None,
    is_exl3: bool = False,
    tuning_replica: object | None = None,
) -> TieredMoeOffloadParameters:
    """Enable canonical LCM MXFP4 atom sharing under ignition's ``lcm_atom_dir`` for pure-resident multi-TP exports.

    Pure-resident multi-TP exports (e.g. ``ignition export deepseek41 --tp 3,4``) do not route
    through ``--offload-extents-dir`` or override ``unified_export_entries()``; instead they share
    2-tensor logical FP4 atoms under ignition's internal ``--_lcm-atom-dir`` staging directory on
    SM120/SM121 without mutating ``config.parameters`` or leaking into ``reproduction_args()``.
    """
    if (
        (tuning_replica is not None and getattr(tuning_replica, "index", 0) > 0)
        or offload_params.enabled
        or offload_params.extents_dir is not None
        or is_exl3
        or tmx_source is not None
        or lcm_shards is None
        or int(lcm_shards) <= 1
        or lcm_atom_dir is None
    ):
        return offload_params
    capability = device_capability() if callable(device_capability) else device_capability
    if capability not in TieredMoeOffloadParameters.SUPPORTED_GPU_CAPABILITIES:
        return offload_params
    return replace(
        offload_params,
        extents_dir=str(Path(lcm_atom_dir) / "canonical-mxfp4-extents"),
        auto_extents_dir=True,
    )


def _preparation_identity_payload(
    config_json: Mapping[str, object],
    headers: Sequence[str],
    *,
    world_size: int,
    expert_scale_compression: str | None = None,
    trellismx_manifest_sha256: str | None = None,
    dfly_identity: Mapping[str, object] | None = None,
    steering_sidecar_sha256: str | None = None,
    copy_drafting: bool | None = None,
    global_kv_tap_sha256: str | None = None,
    dynamic_overlays: bool | None = None,
    lora_config: LoraOverlayConfig | None = None,
    steering_profiles: int | None = None,
    router_bias_profiles: int | None = None,
    topology_kind: str | None = None,
    rank_role: str | None = None,
    hub_spoke_peers: int | None = None,
    expert_tp: int | None = None,
    rank_architectures: Sequence[Sequence[int]] | None = None,
    roce_shape: str | None = None,
    roce_proxy_abi: int | None = None,
    hub_spoke_wire_dtype: str | None = None,
) -> dict[str, object]:
    """Build the deterministic tuning/forward-identity payload for DeepSeek V4.1 preparation."""
    payload: dict[str, object] = {
        "config": config_json,
        "headers": list(headers),
        "world_size": world_size,
        "contract": "deepseek41.graph-inputs.v1",
    }
    if topology_kind is not None:
        payload["topology_kind"] = topology_kind
    if rank_role is not None:
        payload["rank_role"] = rank_role
    if hub_spoke_peers is not None and hub_spoke_peers > 0:
        payload["hub_spoke_peers"] = int(hub_spoke_peers)
    if expert_tp is not None and expert_tp > 0:
        payload["expert_tp"] = int(expert_tp)
    if rank_architectures is not None:
        payload["rank_architectures"] = [list(a) for a in rank_architectures]
    if roce_shape is not None:
        payload["roce_shape"] = roce_shape
    if roce_proxy_abi is not None:
        payload["roce_proxy_abi"] = int(roce_proxy_abi)
    if hub_spoke_wire_dtype is not None:
        payload["hub_spoke_wire_dtype"] = hub_spoke_wire_dtype
    if expert_scale_compression is not None:
        payload["expert_scale_compression"] = expert_scale_compression
    if trellismx_manifest_sha256 is not None:
        payload["trellismx_manifest_sha256"] = trellismx_manifest_sha256
    if dfly_identity is not None:
        payload["speculative_method"] = "dfly2"
        payload["dfly2"] = dfly_identity
    if steering_sidecar_sha256 is not None:
        payload["steering_sidecar_sha256"] = steering_sidecar_sha256
    if copy_drafting:
        payload["copy_drafting"] = True
    if global_kv_tap_sha256 is not None:
        payload["global_kv_tap_sha256"] = global_kv_tap_sha256
    if dynamic_overlays:
        payload["dynamic_overlays"] = True
    if steering_profiles is not None and steering_profiles > 1:
        payload["steering_profiles"] = int(steering_profiles)
    if router_bias_profiles is not None and router_bias_profiles > 0:
        payload["router_bias_profiles"] = int(router_bias_profiles)
    if lora_config is not None:
        payload["lora_overlay"] = {
            "slots": lora_config.slots,
            "max_rank": lora_config.max_rank,
            "layer_start": lora_config.layer_start,
            "layer_end": lora_config.layer_end,
        }
    return payload


def _capture_w4a8_resident_repack(
    layers,
    *,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    stream: torch.cuda.Stream,
    graph_pool,
    core_storage,
    serving_graph_names,
    chunk_experts: int = 16,
    kernel_cache: Path | str | None = None,
):
    """Capture an idempotent startup tuning graph that repacks logical MXFP4 resident experts to W4A8.

    Repacking is gated inside the GPU kernels on ``w4a8_repack_needed[0] != 0`` and cleared to ``0``
    at the end of the graph. Live preparation and ``ignition debug-serve`` keep the flag at ``0`` so
    already-prepared weights stay untouched, while exported cores initialize the flag to ``1`` via a
    4-byte ``StridedInitializerSpec`` alongside the raw logical MXFP4 weight segments.
    """
    import tempfile
    from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel

    if type(chunk_experts) is not int or chunk_experts <= 0:
        raise ValueError("chunk_experts must be a positive integer")
    if hidden_size % 8 != 0 or intermediate_size % 8 != 0:
        raise ValueError("W4A8 resident repack requires hidden_size and intermediate_size divisible by 8")
    w1_rows = 2 * intermediate_size
    w13_q_cols = hidden_size // 8
    w2_q_cols = intermediate_size // 8
    w13_words = w1_rows * w13_q_cols
    w2_words = hidden_size * w2_q_cols

    layer_specs = []
    for layer_idx, layer in enumerate(layers):
        experts = getattr(getattr(layer, "experts", None), "experts", layer)
        impl = getattr(experts, "_impl", None)
        rep = getattr(impl, "representation", None)
        rep_val = getattr(rep, "value", None)
        if impl is None or rep_val is None or not hasattr(rep_val, "w13_rp") or not hasattr(rep_val, "w2_rp"):
            raise ValueError(f"resident layer {layer_idx} does not expose b12x W4A8 repacked weights")
        n64_repack = bool(getattr(rep_val, "n64_repack", False))
        from hyperflare_recipes.components.weights import (
            W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
            normalize_w4a8_weight_pack,
        )

        raw_weight_pack = getattr(rep_val, "weight_pack", "standard")
        try:
            weight_pack = normalize_w4a8_weight_pack(raw_weight_pack)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"resident layer {layer_idx} unsupported W4A8 weight_pack {raw_weight_pack!r}"
            ) from exc
        canonical_presplit = int(weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT)
        w13_layout = str(getattr(getattr(impl, "plan", None), "w13_layout", "w13")).lower()
        if w13_layout != "w13":
            raise ValueError(
                f"resident layer {layer_idx} W4A8 repack requires w13_layout == 'w13', got {w13_layout!r}"
            )
        w13_rp = impl.w1_fp4
        w2_rp = impl.w2_fp4
        if not (w13_rp.is_contiguous() and w2_rp.is_contiguous()):
            raise ValueError(f"resident layer {layer_idx} W4A8 expert weights must be contiguous")
        num_experts = int(w13_rp.shape[0])
        w13_i32 = w13_rp.view(torch.int32).reshape(num_experts, -1)
        w2_i32 = w2_rp.view(torch.int32).reshape(num_experts, -1)
        if int(w13_i32.shape[1]) != w13_words or int(w2_i32.shape[1]) != w2_words:
            raise ValueError(
                f"resident layer {layer_idx} W4A8 word counts ({int(w13_i32.shape[1])}, {int(w2_i32.shape[1])}) "
                f"do not match in-place logical geometry ({w13_words}, {w2_words})"
            )
        if not n64_repack and (
            w1_rows % 256 != 0 or hidden_size % 256 != 0 or intermediate_size % 128 != 0
        ):
            raise ValueError(
                f"resident layer {layer_idx} W4A8 rp repack requires 256/128-aligned geometry without tail padding"
            )
        layer_specs.append((w13_i32, w2_i32, num_experts, n64_repack, canonical_presplit))

    if not layer_specs:
        raise ValueError("W4A8 resident repack requires at least one expert layer")
    max_chunk = max(min(chunk_experts, num_experts) for _, _, num_experts, _, _ in layer_specs)
    max_words = max(w13_words, w2_words)

    cache_dir = (
        Path(kernel_cache)
        if kernel_cache is not None
        else Path(tempfile.gettempdir()) / "flare-tiered-moe-kernel"
    )
    mod = init_tiered_kernel(cache_dir)

    repack_needed = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_status = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_ready = persistent_zeros((1,), dtype=torch.int32, device=device)
    for tensor in (repack_needed, repack_status, repack_ready):
        record_numeric_tensor(tensor)
    scratch_words = max_chunk * max_words

    # Materialize every kernel before graph capture while repack_needed == 0 so live prepared GPU
    # weights stay untouched and stream capture never triggers lazy module loading.
    transient_ctx = transient_storage_context(core_storage)
    with torch.cuda.device(device), transient_ctx:
        caller_stream = torch.cuda.current_stream(device)
        stream.wait_stream(caller_stream)
        with guard_cuda_backing(core_storage, stream, layer_specs), torch.cuda.stream(stream):
            warm_needed = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_ready = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_status = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_scratch = torch.empty((scratch_words,), dtype=torch.int32, device=device)
            first_w13, first_w2, _, first_n64, first_canonical_presplit = layer_specs[0]
            mod.tiered_moe_repack_w4a8_resident(
                first_w13,
                first_w2,
                warm_scratch,
                warm_scratch,
                hidden_size,
                intermediate_size,
                int(first_n64),
                warm_needed,
                int(first_canonical_presplit),
            )
            mod.tiered_moe_finish_w4a8_repack(warm_needed, warm_ready, warm_status)
        with guard_cuda_backing(core_storage, stream, layer_specs, warm_needed, warm_ready, warm_status, warm_scratch):
            stream.synchronize()
        del warm_needed, warm_ready, warm_status, warm_scratch

    # Allocate repack scratch transiently inside graph_pool: this startup tuning graph runs once
    # before serving begins and never overlaps any serving graph. Exact size is
    # max_chunk * intermediate_size * hidden_size (e.g., 7.5 MiB/GPU on TP3 with chunk=2,
    # 45 MiB/GPU on TP4 with chunk=16, 30 MiB/GPU on TP6, 90 MiB/GPU on TP2, 180 MiB on TP1),
    # keeping scratch out of persistent storage and adding 0 B to graph_pool whenever captured
    # serving graphs already own a free block >= scratch_bytes.
    def _record_all():
        repack_scratch = torch.empty((scratch_words,), dtype=torch.int32, device=device)
        for w13_i32, w2_i32, _, n64_repack, canonical_presplit in layer_specs:
            mod.tiered_moe_repack_w4a8_resident(
                w13_i32,
                w2_i32,
                repack_scratch,
                repack_scratch,
                hidden_size,
                intermediate_size,
                int(n64_repack),
                repack_needed,
                int(canonical_presplit),
            )
        mod.tiered_moe_finish_w4a8_repack(repack_needed, repack_ready, repack_status)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with guard_cuda_backing(core_storage, graph, stream, _record_all):
        with torch.cuda.device(device), torch.cuda.graph(graph, pool=graph_pool, stream=stream):
            _record_all()
        stream.synchronize()
    if core_storage is not None:
        record_export_graph(graph, core_storage)
    tuner = TuningGraph(
        graph=graph,
        outputs=("w4a8_repack_ready",),
        status_buffer="w4a8_repack_status",
    )
    binding = TunedBinding(buffer="w4a8_repack_ready", tuning_graph="w4a8_resident_repack")
    bindings = {name: (binding,) for name in serving_graph_names}
    return (
        {"w4a8_resident_repack": tuner},
        bindings,
        {
            "w4a8_repack_needed": repack_needed,
            "w4a8_repack_ready": repack_ready,
            "w4a8_repack_status": repack_status,
        },
        None,
    )


_TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES = 256 << 20


def _is_tight_integrated_preparation(
    device, *, is_exl3: bool, world_size: int, is_trellismx: bool = False
) -> bool:
    """True on unified-memory GPUs whose resident DeepSeek V4.1 shards need tight preparation budgets."""
    return bool(
        torch.cuda.get_device_properties(device).is_integrated
        and (is_exl3 or (is_trellismx and world_size == 2) or world_size == 3)
    )


def _is_resident_trellismx(tmx_source, tiered_moe_offload) -> bool:
    """True when TrellisMX routed experts stay resident in unified or device memory."""
    return tmx_source is not None and not tiered_moe_offload.enabled


def _declaration_scratch_pools(core_storage, *, world_size, total_memory, spans_hosts,
                               offload_params, is_exl3, tmx_source, vision):
    """Defer disposable scratch only for standalone, memory-constrained resident TP3."""
    if (world_size != 3 or total_memory > (100 << 30) or spans_hosts
            or offload_params.uses_shared_extents or is_exl3 or tmx_source is not None):
        return (), None
    decoder_scratch_pools = (core_storage.scratch_pool(), core_storage.scratch_pool())
    vision_scratch_pool = core_storage.scratch_pool() if vision else None
    return decoder_scratch_pools, vision_scratch_pool


def _allocate_vision_scratch(device, vision_scratch_pool, *, shared_slab=False):
    with vision_scratch_pool if vision_scratch_pool is not None else contextlib.nullcontext():
        return VisionScratch.allocate(max(PATCH_CAPACITIES), device, hidden=5120, shared_slab=shared_slab)


@contextlib.contextmanager
def _defer_declaration_scratch(device, decoder_scratch_pools, vision_scratch_pool):
    """Drop backing during tuning, then retire after the declaration owners are gone."""
    pools = decoder_scratch_pools
    if vision_scratch_pool is not None:
        pools = (*pools, vision_scratch_pool)
    try:
        if pools and device.type == "cuda":
            torch.cuda.synchronize(device)
        for pool in pools:
            pool.release_backing()
        yield
        if pools and device.type == "cuda":
            torch.cuda.synchronize(device)
        for pool in pools:
            pool.retire(discard_unbacked=True)
    except BaseException as error:
        _materialize_unbacked_pools(pools, primary_exc=error)
        raise


def _tuning_growth_scope(
    device,
    *,
    is_exl3: bool,
    world_size: int,
    is_trellismx: bool = False,
    tight_tp3_resident=False,
    tuning_growth_mib=None,
):
    if _is_tight_integrated_preparation(
        device, is_exl3=is_exl3, world_size=world_size, is_trellismx=is_trellismx
    ):
        return tuning_growth_bytes_override(0)
    if tuning_growth_mib is not None:
        return tuning_growth_bytes_override(int(tuning_growth_mib) << 20)
    if tight_tp3_resident:
        return tuning_growth_bytes_override(640 << 20)
    return contextlib.nullcontext()


def _compile_worker_scope(
    device, *, is_exl3: bool, world_size: int, is_trellismx: bool = False
):
    if _is_tight_integrated_preparation(
        device, is_exl3=is_exl3, world_size=world_size, is_trellismx=is_trellismx
    ):
        return worker_device_bytes_override(_TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES)
    return contextlib.nullcontext()


def _preflight_exl3_engram_tables(metadata_path: Path, manifest) -> None:
    """Verify external FP8 Engram tables are indexed and readable before loading 40 EXL3 backbone layers."""
    from ignition.preparation.checkpoint_source import source_size

    cfg_file = metadata_path / "config.json"
    if not cfg_file.is_file():
        return
    raw = json.loads(cfg_file.read_text())
    text = raw.get("text_config")
    if not isinstance(text, dict):
        return
    engram_layers = text.get("engram_layer_ids") or ()
    engram_counts = text.get("engram_num_embeddings") or ()
    if len(engram_counts) != len(engram_layers):
        raise ValueError(
            "DeepSeek V4.1 EXL3 config has mismatched engram_layer_ids "
            f"({len(engram_layers)}) and engram_num_embeddings ({len(engram_counts)})"
        )
    if not engram_layers:
        return
    tensors = getattr(manifest, "tensors", None)
    snapshot = getattr(manifest, "snapshot", None)
    if not isinstance(tensors, Mapping):
        return
    missing: list[str] = []
    for layer, raw_rows in zip(engram_layers, engram_counts, strict=True):
        expected_rows = int(raw_rows)
        for suffix, columns, expected_dtype in (("weight", 256, "F8_E4M3"), ("scale", 8, "F8_E8M0")):
            name = f"layers.{layer}.engram.embed.{suffix}"
            entry = tensors.get(name)
            if entry is None:
                missing.append(name)
                continue
            if (
                tuple(entry.shape) != (expected_rows, columns)
                or entry.dtype != expected_dtype
            ):
                raise ValueError(
                    f"{name}: invalid Engram table geometry or dtype "
                    f"(expected {expected_dtype} {(expected_rows, columns)}, "
                    f"got {entry.dtype} {tuple(entry.shape)})"
                )
            if snapshot is not None:
                shard_path = Path(snapshot) / entry.shard
                try:
                    shard_bytes = int(source_size(shard_path))
                except (OSError, KeyError):
                    missing.append(f"{name} (shard {entry.shard})")
                    continue
                offset = getattr(entry, "offset", None)
                needed = expected_rows * columns
                if offset is not None and int(offset) + needed > shard_bytes:
                    raise ValueError(
                        f"{name}: Engram table payload exceeds shard {entry.shard} size "
                        f"({int(offset) + needed} > {shard_bytes})"
                    )
    if missing:
        raise ValueError(
            "DeepSeek V4.1 EXL3 checkpoint is missing required Engram table tensor(s): "
            f"{", ".join(missing)}; merge and index the external FP8 Engram shards "
            "(for example model-00047-of-00048.safetensors and model-00048-of-00048.safetensors "
            "from the matching DeepSeek-V4.1-Flash base checkpoint) into the snapshot before exporting"
        )


def _allocate_dcp_recon_runtime(
    *,
    dcp_group,
    device,
    dcp_ipc,
) -> object:
    """Allocate the dynamic-``end_sp`` zero-DMA CuTe DSL ``PCIeDCPKVReconstruct`` runtime for DCP.

    Fails closed with ``RuntimeError`` when ``b12x.comm.pcie.pcie_dcp_kv_reconstruct`` is absent
    rather than falling back silently.
    """
    recon_mod = load_dcp_b12x_module(
        "b12x.comm.pcie.pcie_dcp_kv_reconstruct",
        "PCIeDCPKVReconstruct",
        context="DeepSeek V4.1 DCP active-KV reconstruction",
    )
    return recon_mod.PCIeDCPKVReconstruct.from_exchange_group(
        exchange_group=dcp_group,
        device=device,
        max_shard_bytes=DCP_RECON_MAX_CHUNK_BYTES,
        ipc=dcp_ipc,
        stream_affine=False,
    )


def _validate_live_device_sm103_flags(config: "PreparationConfig", device: torch.device) -> None:
    """Reject flags unsupported on SM103 when multi-capability configs run on a live SM103 GPU."""
    active = []
    if getattr(config, "copy_drafting", False):
        active.append("--copy-drafting")
    if getattr(config, "global_kv_tap_checkpoint", None) is not None:
        active.append("--global-kv-tap-checkpoint")
    if getattr(config, "lora_slots", 0) > 0:
        active.append("--lora-slots")
    if getattr(config, "effective_dynamic_overlays", False):
        active.append("--dynamic-overlays")
    if getattr(config, "steering_profiles", 1) > 1:
        active.append("--steering-profiles")
    if getattr(config, "router_bias_profiles", 0) > 0:
        active.append("--router-bias-profiles")
    if getattr(config, "observatory", False):
        active.append("--observatory")
    if not active:
        return
    from hyperflare_recipes.components.sm103 import is_sm103

    if not is_sm103(device):
        return
    raise ValueError(
        f"reference SM103 preparation does not support {active[0]}"
    )


class _PreparedL2PrefetchGuard:
    """Release registered L2 prefetch tasks if rank preparation exits before PreparedModel owns them."""

    def __init__(self) -> None:
        self.session = None
        self.forwards = None
        self.extras: list[object] = []
        self.closer: L2PrefetchCloser | None = None
        self._disarmed = False

    def arm_session(self, session) -> None:
        self.session = session

    def arm_forwards(self, forwards) -> None:
        self.forwards = forwards

    def arm_extra(self, extra) -> None:
        if extra is not None:
            self.extras.append(extra)

    def build_closer(self) -> L2PrefetchCloser:
        sources = []
        if isinstance(self.forwards, Mapping):
            sources.extend(self.forwards.values())
        sources.extend(self.extras)
        self.closer = L2PrefetchCloser(
            session=self.session,
            resources=collect_l2_prefetch_resources(*sources),
        )
        return self.closer

    def disarm(self) -> None:
        self._disarmed = True

    def close_on_error(self, exc: BaseException) -> None:
        if self._disarmed or cuda_work_quarantined():
            return
        if self.closer is not None:
            try:
                self.closer.close()
            except BaseException as cleanup:
                exc.add_note(f"l2 prefetch cleanup failed: {cleanup!r}")
            return
        try:
            sources = []
            if isinstance(self.forwards, Mapping):
                sources.extend(self.forwards.values())
            sources.extend(self.extras)
            resources = collect_l2_prefetch_resources(*sources) if sources else ()
            if resources:
                L2PrefetchCloser(session=None, resources=resources).close()
        except BaseException as cleanup:
            exc.add_note(f"l2 prefetch cleanup failed: {cleanup!r}")
        if self.session is not None:
            try:
                close_session_l2_prefetches(self.session)
            except BaseException as cleanup:
                exc.add_note(f"l2 prefetch cleanup failed: {cleanup!r}")

    def __enter__(self) -> "_PreparedL2PrefetchGuard":
        return self

    def __exit__(self, exc_type, exc, _tb) -> bool:
        if exc is not None:
            self.close_on_error(exc)
        return False
def _has_real_moonvit_weights(weights) -> bool:
    """Return True when checkpoint config and loaded weight map include MoonViT weights."""
    vision_cfg = getattr(getattr(weights, "config", None), "vision", None)
    vision = getattr(weights, "vision", None)
    if vision_cfg is None or not isinstance(vision, Mapping) or not vision:
        return False
    return any(
        isinstance(name, str) and name.startswith(("vision.", "aligner."))
        for name in vision
    )


def _vision_is_mandatory(config, *, sm89: bool) -> bool:
    """Return True when Vision weights, slots, and graph contract are required."""
    is_hs_peer = getattr(config, "hub_spoke_role", None) == "RANK_ROLE_COMPUTE_PEER"
    if is_hs_peer:
        return False
    if sm89:
        return True
    if getattr(getattr(config, "parameters", None), "hub_spoke_peers", 0) > 0:
        return True
    if getattr(config, "is_exl3", False) and len(getattr(config, "devices", ())) == 2:
        return True
    return False


def _create_hub_spoke_runtime(
    group,
    device,
    *,
    max_tokens: int,
    hidden_size: int = 5120,
    topk: int = 6,
    rank: int,
    world_size: int,
    wire_dtype: str = "bf16",
    core_storage=None,
):
    """Instantiate Ignition's ABI-16 hub-and-spoke RoCE runtime and register it for export."""
    try:
        from ignition.preparation.collectives import create_hub_spoke_roce_runtime
    except ImportError as exc:
        raise RuntimeError(
            "hub-spoke preparation requires ignition.preparation.collectives."
            "create_hub_spoke_roce_runtime (no silent fallback to local experts)"
        ) from exc
    runtime = create_hub_spoke_roce_runtime(
        group,
        device,
        max_tokens=int(max_tokens),
        hidden_size=int(hidden_size),
        topk=int(topk),
        rank=int(rank),
        world_size=int(world_size),
        wire_dtype=wire_dtype,
        copy_blocks_schedule=((1, 16), (64, 32), (512, 64), (4096, 128)),
        core_storage=core_storage,
    )
    if (
        core_storage is not None
        and hasattr(core_storage, "transports")
        and runtime not in core_storage.transports
        and callable(getattr(runtime, "native_description", None))
    ):
        core_storage.transports.append(runtime)
    return runtime


def _resolve_hub_spoke_overlap_schedule(config, transport) -> str:
    explicit = getattr(config, "hub_spoke_overlap_schedule", None)
    if explicit is not None:
        return explicit
    has_split_phase = (
        callable(getattr(transport, "begin_scatter", None))
        and callable(getattr(transport, "finish_gather", None))
    )
    if has_split_phase:
        return "shared_overlaps_afd_roundtrip"
    return "serial"


def _resolve_hub_spoke_prefill_overlap(config) -> str:
    explicit = getattr(config, "hub_spoke_prefill_overlap", None)
    if explicit is not None:
        return str(explicit)
    overlap_sched = getattr(config, "hub_spoke_overlap_schedule", None)
    if overlap_sched == "serial":
        return "sequential"
    return "two_stream_overlap"


def _resolve_terminal_capacities(config, decoder_start: int | None, *, has_terminal_op: bool) -> frozenset[int]:
    """Compute the terminal-prefill split capacities shared by Coordinator and Compute Peers."""
    if not (has_terminal_op and decoder_start is not None):
        return frozenset()
    policy = getattr(config, "policy", None)
    skip_spec = None if policy is None else policy.prefill.prefill_skip_suffix
    if skip_spec is not None:
        return frozenset(
            encoder_capacities(skip_spec, config.prefill_capacities, chunk=config.prefill_chunk_size)
        )
    return frozenset(
        terminal_prefill_capacities(config.prefill_capacities, has_terminal_op=True)
    )


def _build_hub_spoke_schedule_for_config(
    config,
    *,
    num_layers: int,
    decoder_start: int,
    has_terminal_op: bool,
    packed_shapes: Sequence[tuple[int, int, int]],
    scoring_enabled: bool,
):
    """Build the canonical 1-to-1 MoE graph schedule for Coordinator and Compute Peers."""
    from hyperflare_recipes.components.prompt_logprobs import scored_prefill_capacities
    from .afd import (
        DEEPSEEK41_SLIDING_WINDOW,
        build_hub_spoke_graph_schedule,
        resolve_hub_spoke_prefill_ping_pong_min_cap,
    )

    terminal_caps = _resolve_terminal_capacities(
        config, decoder_start, has_terminal_op=has_terminal_op
    )
    scored_caps = (
        tuple(scored_prefill_capacities(max(config.prefill_capacities)))
        if (scoring_enabled and config.prefill_capacities)
        else ()
    )
    return build_hub_spoke_graph_schedule(
        prefill_capacities=config.prefill_capacities,
        batch_capacities=config.batch_capacities,
        terminal_capacities=tuple(terminal_caps),
        scored_capacities=scored_caps,
        packed_prefill_shapes=packed_shapes,
        speculative_shapes=config.speculative_shapes,
        packed_speculative_shapes=config.packed_speculative_shapes,
        speculative_widths=config.speculative_widths,
        draft_tokens=config.draft_tokens,
        dspark=config.dspark,
        mtp_only=config.mtp_only,
        is_dfly2=config.is_dfly2,
        prompt_logprobs=scoring_enabled,
        copy_drafting=getattr(config, "copy_drafting", False),
        copy_draft_widths=getattr(config, "copy_draft_widths", ()),
        packed_proposal_depth_fn=lambda batch, packed, max_d: _packed_proposal_depth(
            batch, packed, max_d, device=None
        ),
        num_layers=num_layers,
        decoder_start=decoder_start,
        sliding_window=DEEPSEEK41_SLIDING_WINDOW,
        prefill_ping_pong=(_resolve_hub_spoke_prefill_overlap(config) == "two_stream_overlap"),
        ping_pong_min_capacity=resolve_hub_spoke_prefill_ping_pong_min_cap(
            "trellismx" if getattr(config, "trellismx_source", None) is not None else "exl3"
        ),
    )


def _create_dedicated_capture_stream(device):
    """Dedicated capture stream outside PyTorch's round-robin pool."""
    try:
        from weakref import finalize
        from cuda.bindings import driver as cuda

        with torch.cuda.device(device):
            _st, _sh = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
            if _st != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cannot create capture stream: {_st}")
            st = torch.cuda.ExternalStream(int(_sh), device=device)
        finalize(st, cuda.cuStreamDestroy, _sh).atexit = False
        return st
    except Exception:
        return torch.cuda.Stream(device=device)


def _resolve_arch_pair(device, fallback: Sequence[int]) -> list[int]:
    if device.type == "cuda" and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(device)
        return [int(major), int(minor)]
    return [int(fallback[0]), int(fallback[1])]


def _attach_hub_spoke_metadata(
    model,
    server_config: dict,
    memory: dict,
    *,
    topology,
    role: str,
    architecture: Sequence[int],
    roce_desc: dict | None,
    export_id: str,
) -> None:
    cluster_meta = topology.to_cluster_metadata(export_id)
    engram_meta = topology.to_engram_metadata()
    arch_list = [int(architecture[0]), int(architecture[1])]
    # Do not write cluster/role/architecture/engram into server_config because
    # native ServingContract deserialization strictly rejects unknown fields.
    memory["cluster"] = cluster_meta
    memory["role"] = role
    memory["architecture"] = arch_list
    memory["peer_group_size"] = topology.expert_tp
    memory["engram"] = engram_meta
    if roce_desc is not None:
        memory["roce"] = roce_desc
    model.cluster_metadata = cluster_meta
    model.role = role
    model.architecture = arch_list
    model.engram_owner_ranks = list(engram_meta["owner_ranks"])
    model.roce_descriptor = roce_desc
    existing_sidecars = dict(getattr(model, "package_sidecars", None) or {})
    existing_sidecars["hub-spoke-cluster.json"] = {
        "cluster": cluster_meta,
        "role": role,
        "architecture": arch_list,
        "engram": engram_meta,
        **({"roce": roce_desc} if roce_desc is not None else {}),
    }
    model.package_sidecars = existing_sidecars


@dataclass(frozen=True)
class _PeerStageBuffers:
    """Reusable per-capacity device buffers for compute-peer CED graph execution."""

    hidden: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    t_live: torch.Tensor
    out: torch.Tensor


class PreparedPeerMoEGraph:
    """Compute-peer CUDA-graph body looping ``peer_recv -> routed_moe -> peer_gather_send``."""

    def __init__(
        self,
        entry,
        *,
        transport,
        stage_buffers: Mapping[int, _PeerStageBuffers],
        routed_moe,
        fused_p8_plans: Mapping[tuple[int, int], tuple[Any, Any, torch.Tensor, dict[str, Any]]] | None = None,
    ):
        self.entry = entry
        self.transport = transport
        self.stage_buffers = stage_buffers
        self.routed_moe = routed_moe
        self.fused_p8_plans = fused_p8_plans or {}

    def __call__(self) -> None:
        pp_flags = getattr(self.entry, "ping_pong_halves", ()) or (False,) * len(
            self.entry.layer_ranges
        )
        transport_masks = bool(getattr(self.transport, "masks_invalid_routes", False))
        for (start_layer, end_layer), cap, pp in zip(
            self.entry.layer_ranges, self.entry.stage_capacities, pp_flags, strict=True
        ):
            eff_cap = cap // 2 if pp else cap
            bufs = self.stage_buffers[eff_cap]
            microbatches = 2 if pp else 1
            for layer_idx in range(start_layer, end_layer):
                moe = self.routed_moe[(eff_cap, layer_idx)]
                fused = self.fused_p8_plans.get((eff_cap, layer_idx))
                for _mb in range(microbatches):
                    if fused is not None:
                        p8_rt, p8_cfg, p8_scratch, p8_views = fused
                        self.transport.peer_recv_p8_prepack(
                            p8_views["packed_a"],
                            p8_views["scale_flat"],
                            p8_views["gate_up_suh"],
                            bufs.ids,
                            bufs.weights,
                            bufs.t_live,
                            input_mode=p8_views["p8_input_mode"],
                            rp2_stride=p8_views["rp2_stride"],
                            layer_idx=layer_idx,
                            max_tokens=eff_cap,
                        )
                        route_out, fp16_ro = p8_rt.run_routed_fc1_fc2(
                            bufs.weights,
                            bufs.ids,
                            scratch=p8_scratch,
                            config=p8_cfg,
                            reserve_sms=moe.reserve_sms,
                            prepacked_input=True,
                        )
                        self.transport.peer_gather_send_p8_coupled(
                            route_out,
                            bufs.ids,
                            bufs.weights,
                            p8_views["down_svh"],
                            fp16_route_output=fp16_ro,
                            num_experts=p8_rt.experts,
                            num_valid_tokens=bufs.t_live,
                            layer_idx=layer_idx,
                            max_tokens=eff_cap,
                        )
                    else:
                        self.transport.peer_recv(
                            bufs.hidden,
                            bufs.ids,
                            bufs.weights,
                            bufs.t_live,
                            layer_idx=layer_idx,
                            max_tokens=eff_cap,
                        )
                        moe(
                            bufs.hidden,
                            bufs.ids,
                            bufs.weights,
                            output=bufs.out,
                            num_valid_tokens=None if transport_masks else bufs.t_live,
                        )
                        self.transport.peer_gather_send(
                            bufs.out,
                            num_valid_tokens=bufs.t_live,
                            layer_idx=layer_idx,
                        )


_TIGHT_INTEGRATED_TRELLISMX_HEADROOM_BYTES = 2 << 30


@contextlib.contextmanager
def _tuning_headroom_scope(
    device, *, world_size: int, is_trellismx: bool = False
):
    """Cap Ignition's integrated host headroom at 2 GiB during tuning and compile for resident TP=2 TrellisMX."""
    props = torch.cuda.get_device_properties(device)
    if not (
        props.is_integrated
        and getattr(props, "total_memory", 0) > (64 << 30)
        and is_trellismx
        and world_size == 2
    ):
        yield
        return
    from ignition.preparation import host_memory as _host_memory

    prev_headroom = _host_memory._HEADROOM_BYTES
    release_unused()
    torch.cuda.empty_cache()
    _host_memory._HEADROOM_BYTES = min(
        prev_headroom, _TIGHT_INTEGRATED_TRELLISMX_HEADROOM_BYTES
    )
    try:
        yield
    finally:
        _host_memory._HEADROOM_BYTES = prev_headroom


def _close_quietly(resource) -> None:
    if resource is None:
        return
    close = getattr(resource, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


@torch.no_grad()
@with_autotune_effort
def prepare_compute_peer_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    """Prepare one zero-KV, routed-expert-only compute peer rank of a hub-and-spoke cluster."""
    from .afd import (
        DEEPSEEK41_DECODER_START,
        DEEPSEEK41_NUM_LAYERS,
        DeepSeek41AfdPolicy,
        HubSpokeTopology,
        RANK_ROLE_COMPUTE_PEER,
        assert_compute_peer_owns_only_routed_experts,
        build_peer_ced_catalog,
        extract_roce_descriptor,
    )
    from .exl3 import is_exl3_quantization
    from .trellismx import release_integrated_page_cache, resolve_trellismx_source
    from hyperflare_recipes.components.moe import PreparedRoutedExperts

    if core_storage is None:
        raise ValueError("hub-spoke compute peer preparation requires core storage")
    if getattr(config, "hub_spoke_role", None) != RANK_ROLE_COMPUTE_PEER:
        raise ValueError(
            "prepare_compute_peer_rank requires config.hub_spoke_role == 'RANK_ROLE_COMPUTE_PEER'"
        )
    expert_tp = int(getattr(config, "hub_spoke_expert_tp", None) or config.parameters.hub_spoke_peers)
    expert_rank = int(config.hub_spoke_expert_rank)
    if not 0 <= expert_rank < expert_tp:
        raise ValueError(
            f"compute peer expert_rank ({expert_rank}) out of range for expert_tp={expert_tp}"
        )
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    metadata_path = manifest.metadata_path
    is_exl3 = config.is_exl3
    if not is_exl3:
        cfg_file = metadata_path / "config.json"
        if cfg_file.is_file():
            is_exl3 = is_exl3_quantization(json.loads(cfg_file.read_text()).get("quantization_config"))
    if is_exl3:
        from hyperflare_recipes.components.sm103 import is_sm103

        if is_sm103(device):
            raise ValueError(
                "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
            )
    cfg_tmx = config.trellismx_source
    tmx_matches_peer = cfg_tmx is not None and (
        (getattr(cfg_tmx, "needs_tp2_reshard", False) and getattr(cfg_tmx, "target_world_size", None) == expert_tp)
        or (
            not getattr(cfg_tmx, "needs_tp2_reshard", False)
            and getattr(cfg_tmx, "source_tp_size", None) == expert_tp
        )
    )
    tmx_source = (
        None
        if is_exl3
        else (
            cfg_tmx
            if tmx_matches_peer
            else resolve_trellismx_source(manifest.snapshot, world_size=expert_tp)
        )
    )
    expert_shard = TensorParallelShard(expert_rank, expert_tp)
    hub_spoke_topology = HubSpokeTopology(expert_tp=expert_tp)
    coord_arch = getattr(config.parameters, "hub_spoke_coordinator_arch", None) or (12, 0)
    peer_arch = getattr(config.parameters, "hub_spoke_peer_arch", None) or (12, 1)
    quant = "exl3" if is_exl3 else ("trellismx" if tmx_source is not None else "mxfp4")
    afd_policy = DeepSeek41AfdPolicy.resolve(
        expert_tp=expert_tp,
        coordinator_arch=coord_arch,
        peer_arch=peer_arch,
        prefill_chunk_size=config.prefill_chunk_size,
        image_concurrency=4,
        quant_format=quant,
        speculative_method=config.speculative_method,
        draft_tokens=config.draft_tokens or None,
    )
    ced_catalog = build_peer_ced_catalog(
        afd_policy,
        decode_tokens=config.decode_tokens,
        verify_tokens=max((w for _, w in config.speculative_shapes), default=config.decode_tokens),
        prefill_chunk_size=config.prefill_chunk_size,
    )
    packed_shapes = config.packed_prefill_shapes_for(all_reduce_capable=True)
    hs_max_tokens = max(
        config.prefill_chunk_size,
        config.decode_tokens,
        packed_prefill_max_tokens(packed_shapes),
    )
    hs_transport = getattr(config, "remote_moe_transport", None)
    owned_transport = None
    session = None
    stream = None
    graphs = {}
    hs_transport_owned_by_model = False
    try:
        if hs_transport is None:
            hs_transport = _create_hub_spoke_runtime(
                group,
                device,
                max_tokens=hs_max_tokens,
                hidden_size=5120,
                topk=6,
                rank=rank,
                world_size=hub_spoke_topology.physical_world,
                wire_dtype=config.hub_spoke_wire_dtype,
                core_storage=core_storage,
            )
            owned_transport = hs_transport
        if not (
            callable(getattr(hs_transport, "peer_recv", None))
            and callable(getattr(hs_transport, "peer_gather_send", None))
        ):
            raise RuntimeError(
                "hub-spoke compute peer transport must expose peer_recv() and peer_gather_send() "
                "(ABI-16 KIND_HUB_SPOKE_SCATTER/KIND_HUB_SPOKE_GATHER)"
            )
        coordinator = CollectivePreparation(group) if group is not None else None
        with core_storage.transient():
            weights = ModelWeights.load(
                manifest,
                device,
                shard=TensorParallelShard(0, 1),
                progress=progress,
                dspark=False,
                confidence=False,
                expert_scale_compression=config.expert_scale_compression,
                vocabulary_parallel_sampling=False,
                engram_full_projection=False,
                row_shard_attention=False,
                trellismx_source=tmx_source,
                policy=config.policy,
                rank_role=RANK_ROLE_COMPUTE_PEER,
                expert_shard=expert_shard,
            )
            release_unused()
        release_integrated_page_cache(manifest.shard_paths, device=device)
        assert_compute_peer_owns_only_routed_experts(weights)
        hidden_size = int(weights.config.text["hidden_size"])
        topk = int(weights.config.text.get("num_experts_per_tok", 6))
        num_layers = int(getattr(weights.config, "layers", DEEPSEEK41_NUM_LAYERS))
        decoder_start = (
            int(weights.config.decoder_start)
            if weights.config.decoder_start is not None
            else DEEPSEEK41_DECODER_START
        )
        has_terminal_op = _has_terminal_prefill_op()
        if packed_shapes and not has_terminal_op:
            raise ValueError(
                "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
            )
        peer_graph_schedule = _build_hub_spoke_schedule_for_config(
            config,
            num_layers=num_layers,
            decoder_start=decoder_start,
            has_terminal_op=has_terminal_op,
            packed_shapes=packed_shapes,
            scoring_enabled=bool(config.prompt_logprobs),
        )
        tuning_payload = _preparation_identity_payload(
            json.loads((metadata_path / "config.json").read_text()),
            [s.header_sha256 for s in manifest.shards],
            world_size=expert_tp,
            expert_scale_compression=config.expert_scale_compression,
            trellismx_manifest_sha256=None if tmx_source is None else tmx_source.manifest_sha256,
            topology_kind="hub_spoke",
            rank_role=RANK_ROLE_COMPUTE_PEER,
            hub_spoke_peers=expert_tp,
            expert_tp=expert_tp,
            rank_architectures=(coord_arch, *(peer_arch,) * expert_tp),
            roce_shape="star",
            roce_proxy_abi=16,
            hub_spoke_wire_dtype=config.hub_spoke_wire_dtype,
        )
        tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
        forward_ns = build_forward_namespace(weights, config.policy, config=config)
        # CollectivePreparation + RecordedPreparationSession automatically form the
        # homogeneous (1..expert_tp) TuningCohort for 2-way sharded fused_moe tuning
        # while driving cross-cohort (0..expert_tp) collective tuning in lockstep.
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=tuning_identity,
            forward_namespace=forward_ns,
            workload_schema="deepseek41-hub-spoke-peer",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        del manifest

        sequence = persistent_zeros(1, torch.int64, device)
        frame = persistent_zeros(1, torch.int32, device)
        slots = config.request_capacity
        completion, _ = _pack_dataclass_persistent(
            CompletionOutputs.allocate(
                (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
                device=device,
            )
        )
        buffers = {
            "frame_index": frame,
            "submission_sequence": sequence,
            **completion.buffers(),
        }
        if any(entry.kind == "scored_prefill" for entry in peer_graph_schedule):
            buffers["prompt_target_tokens"] = persistent_zeros(1, torch.int64, device)

        distinct_caps = sorted(
            {
                cap
                for entry in peer_graph_schedule
                for cap in (
                    entry.peer_stage_capacities()
                    if hasattr(entry, "peer_stage_capacities")
                    else entry.stage_capacities
                )
            }
        )
        stage_buffers: dict[int, _PeerStageBuffers] = {}
        routed_moe: dict[tuple[int, int], PreparedRoutedExperts] = {}
        for cap in distinct_caps:
            bufs = _PeerStageBuffers(
                hidden=persistent_zeros((cap, hidden_size), torch.bfloat16, device),
                ids=persistent_zeros((cap, topk), torch.int32, device),
                weights=persistent_zeros((cap, topk), torch.float32, device),
                t_live=persistent_copy(torch.tensor([cap], dtype=torch.int32, device=device)),
                out=persistent_zeros((cap, hidden_size), torch.bfloat16, device),
            )
            stage_buffers[cap] = bufs
            for layer_idx in range(num_layers):
                moe = PreparedRoutedExperts(
                    bufs.hidden,
                    weights.layers[layer_idx].experts.experts,
                    bufs.ids,
                    bufs.weights,
                    bufs.out,
                    session=session,
                    name=f"peer.cap{cap}.layer{layer_idx}.experts",
                    workspace=arena,
                    exact_reserve_sms=cap <= 128,
                )
                moe.functional(session=session)
                routed_moe[(cap, layer_idx)] = moe

        forwards = {}
        signatures = {}
        copy_drafting = bool(getattr(config, "copy_drafting", False))
        copy_only_exact = bool(getattr(config, "vocabulary_parallel_sampling", False))
        for entry in peer_graph_schedule:
            forwards[entry.name] = PreparedPeerMoEGraph(
                entry,
                transport=hs_transport,
                stage_buffers=stage_buffers,
                routed_moe=routed_moe,
            )
            sig_inputs = ("prompt_target_tokens",) if entry.kind == "scored_prefill" else ()
            copy_kwargs: dict[str, bool] = {}
            if copy_drafting and entry.kind == "speculative":
                if entry.name.startswith("copy-speculative"):
                    copy_kwargs = {
                        "copy_proposals_supported": True,
                        "copy_only": True,
                        "stochastic_copy_exact": copy_only_exact,
                    }
                elif (
                    entry.name.startswith("packed-speculative")
                    and entry.draft_tokens is not None
                    and entry.draft_tokens >= 1
                ):
                    copy_kwargs = {
                        "copy_proposals_supported": True,
                        "copy_only": False,
                        "stochastic_copy_exact": False,
                    }
            signatures[entry.name] = GraphSignature(
                entry.kind,
                entry.batch_rows,
                entry.token_capacity,
                sig_inputs,
                speculation_enabled=entry.enabled,
                packed_token_capacity=entry.packed_tokens,
                draft_tokens=entry.draft_tokens,
                **copy_kwargs,
            )

        with (
            phase(progress, "Prepare and tune peer MoE kernels") as stage,
            core_storage.transient(),
            _tuning_headroom_scope(
                device,
                world_size=expert_tp,
                is_trellismx=(tmx_source is not None),
            ),
        ):
            tuning = session.tune(
                show_progress=progress is not None and expert_rank == 0,
                console=stage.console,
            )

        # Wire zero-BF16-roundtrip fused peer FP8 RoCE <-> P8 kernels when supported.
        peer_fused_p8_enabled = (
            config.hub_spoke_wire_dtype == "fp8"
            and tmx_source is not None
            and callable(getattr(hs_transport, "peer_recv_p8_prepack", None))
            and callable(getattr(hs_transport, "peer_gather_send_p8_coupled", None))
        )
        peer_p8_scratch: dict[int, torch.Tensor] = {}
        fused_p8_plans: dict[tuple[int, int], tuple[Any, Any, torch.Tensor, dict[str, Any]]] = {}
        if peer_fused_p8_enabled:
            import logging as _logging

            from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment

            _log = _logging.getLogger(__name__)
            for eff_cap in distinct_caps:
                max_ws = max(
                    int(getattr(routed_moe[(eff_cap, l_idx)], "workspace_nbytes", 0))
                    for l_idx in range(num_layers)
                )
                if max_ws <= 0:
                    continue
                arena_cap = persistent_zeros(max_ws, torch.uint8, device)
                peer_p8_scratch[eff_cap] = arena_cap
                for l_idx in range(num_layers):
                    moe = routed_moe[(eff_cap, l_idx)]
                    entry_p8 = trellismx_p8_attachment(moe.experts)
                    p8_rt = getattr(entry_p8, "runtime", None) if entry_p8 is not None else None
                    prepared = getattr(moe.plan, "_prepared", None)
                    state = getattr(prepared, "state", None)
                    if p8_rt is None or state is None or not hasattr(p8_rt, "scratch_views"):
                        continue
                    variant = state.for_tokens(eff_cap) if hasattr(state, "for_tokens") else state
                    p8_cfg = getattr(variant, "config", None)
                    try:
                        views = p8_rt.scratch_views(eff_cap, arena_cap, config=p8_cfg)
                    except Exception as _exc:
                        _log.warning(
                            "fused P8 peer wire disabled for cap=%d layer=%d: %s",
                            eff_cap,
                            l_idx,
                            _exc,
                        )
                        continue
                    if views.get("supports_prepacked_input"):
                        fused_p8_plans[(eff_cap, l_idx)] = (p8_rt, p8_cfg, arena_cap, views)
            for forward in forwards.values():
                forward.fused_p8_plans = fused_p8_plans
            if fused_p8_plans and callable(getattr(hs_transport, "_ensure_p8_fused_launchers", None)):
                hs_transport._ensure_p8_fused_launchers()

        stream = _create_dedicated_capture_stream(device)
        graph_pool = core_storage.graph_pool.id
        arena.release_preparation()
        release_unused()
        torch.cuda.empty_cache()

        def _materialize_peer() -> None:
            for cap, bufs in stage_buffers.items():
                bufs.t_live.fill_(cap)
                bufs.out.zero_()

        if group is not None:
            torch.distributed.barrier(group=group)
        capture_collectives = (
            hs_transport if callable(getattr(hs_transport, "capture", None)) else None
        )
        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=capture_collectives,
            coordinator=coordinator,
            compile_decoder=False,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=_materialize_peer,
            warmup_storage=core_storage,
        )
        session.freeze()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        release_unused()
        if group is not None:
            torch.distributed.barrier(group=group)
        free, total = device_memory_info(device)
        roce_desc = extract_roce_descriptor(hs_transport)
        resolved_peer_arch = _resolve_arch_pair(device, peer_arch)
        model_contract = {
            "page_tokens": config.page_tokens,
            "regions": [],
            "vision": {
                "features_per_request": 0,
                "max_images": 0,
                "patches_per_feature": 0,
                "patch_capacities": [],
            },
            "graphs": [
                {
                    "graph": name,
                    "kind": sig.kind,
                    "batch_capacity": sig.batch_capacity,
                    "token_capacity": sig.token_capacity,
                    "packed_token_capacity": sig.packed_token_capacity,
                }
                for name, sig in signatures.items()
            ],
        }
        server_config = {
            "identity": tuning_identity,
            "model_id": snapshot.name,
            "max_sequence_tokens": config.context,
            "prefill_chunk_size": config.prefill_chunk_size,
            "pages": 0,
            "state_rows": 0,
            "snapshots": 0,
            "page_tokens": config.page_tokens,
            "assets": {},
            "model_contract": model_contract,
        }
        memory = {
            "rank": rank,
            "world_size": hub_spoke_topology.physical_world,
            "expert_rank": expert_rank,
            "expert_tp": expert_tp,
            "device": config.devices[0],
            "weights_bytes": weights.allocated_bytes,
            "pages": 0,
            "state_rows": 0,
            "kv_bytes": 0,
            "zero_kv": True,
            "owns_engram": False,
            "owns_vision": False,
            "owns_lm_head": False,
            "completion_output_bytes": completion.nbytes,
            "operator_scratch_bytes": arena.nbytes,
            "graphs": len(graphs),
            "graph_names": tuple(graphs.keys()),
            "prefill_capacities": config.prefill_capacities,
            "hub_spoke_wire_dtype": config.hub_spoke_wire_dtype,
            "free_device_bytes": free,
            "total_device_bytes": total,
            "headroom_bytes": config.headroom_bytes,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "tuning": tuning,
            "compiled_decoder": False,
        }
        close_res = tuple(
            dict.fromkeys(c for c in (owned_transport,) if c is not None)
        )
        model = PreparedModel(
            rebuild_weights=declare_weights(weights, components=(), layers=("layers",)),
            device=config.devices[0],
            graphs=graphs,
            buffers=buffers,
            signatures=signatures,
            max_active=config.max_active,
            session=session,
            server_config=server_config,
            memory_report=memory,
            export_zero_ranges=(*completion.zero_ranges(),),
            resources=(
                weights,
                forwards,
                compiled,
                stream,
                graph_pool,
                session,
                coordinator,
                completion,
                frame,
                sequence,
                tuple(stage_buffers.values()),
                owned_transport,
            ),
            close_resources=close_res,
        )
        model.zero_kv = True
        model.ced_catalog = ced_catalog
        model.graph_schedule = peer_graph_schedule
        _attach_hub_spoke_metadata(
            model,
            server_config,
            memory,
            topology=hub_spoke_topology,
            role=RANK_ROLE_COMPUTE_PEER,
            architecture=resolved_peer_arch,
            roce_desc=roce_desc,
            export_id=snapshot.name,
        )
        hs_transport_owned_by_model = True
        return model
    except BaseException:
        if not hs_transport_owned_by_model:
            if not cuda_work_quarantined():
                reset_failed_preparation_graphs(
                    graphs.values() if isinstance(graphs, Mapping) else (),
                    device=device,
                    owners=(session, stream, owned_transport),
                )
            _close_quietly(owned_transport)
        raise


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    dcp_cleanup: list[object] = []
    try:
        return _prepare_rank_impl(
            snapshot,
            config,
            rank=rank,
            group=group,
            progress=progress,
            core_storage=core_storage,
            _dcp_cleanup=dcp_cleanup,
        )
    except BaseException:
        if dcp_cleanup:
            devices = getattr(config, "devices", None)
            drain_device = (
                torch.device("cuda", devices[rank])
                if devices is not None and rank < len(devices)
                else None
            )
            reset_failed_preparation_graphs((), device=drain_device, owners=(), outer_cleanup=dcp_cleanup)
            _close_dcp_cleanup(dcp_cleanup)
        raise


def _prepare_rank_impl(
    snapshot,
    config,
    *,
    rank,
    group,
    progress=None,
    core_storage=None,
    _dcp_cleanup: list[object] | None = None,
):
    if config.sm103 is not None:
        return _prepare_reference_rank(snapshot, config, rank=rank, group=group,
                                       progress=progress, core_storage=core_storage)
    with _PreparedL2PrefetchGuard() as l2_prefetch_guard:
        model = _prepare_rank_body(
            snapshot,
            config,
            rank=rank,
            group=group,
            progress=progress,
            core_storage=core_storage,
            _dcp_cleanup=_dcp_cleanup,
            l2_prefetch_guard=l2_prefetch_guard,
        )
        l2_prefetch_guard.disarm()
        return model


def _prepare_rank_body(
    snapshot,
    config,
    *,
    rank,
    group,
    progress=None,
    core_storage=None,
    _dcp_cleanup: list[object] | None = None,
    l2_prefetch_guard=None,
):
    if _dcp_cleanup is None:
        _dcp_cleanup = []
    if l2_prefetch_guard is None:
        l2_prefetch_guard = _PreparedL2PrefetchGuard()
    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    is_hs_peer = getattr(config, "hub_spoke_role", None) == "RANK_ROLE_COMPUTE_PEER"
    is_hs_coordinator = (
        getattr(config.parameters, "hub_spoke_peers", 0) > 0 and not is_hs_peer
    )
    if is_hs_peer:
        return prepare_compute_peer_rank(
            snapshot, config, rank=rank, group=group, progress=progress, core_storage=core_storage
        )
    hub_spoke_topology = None
    hs_transport = getattr(config, "remote_moe_transport", None)
    owned_remote_moe_transport = None
    resolved_hs_overlap_schedule = getattr(config, "hub_spoke_overlap_schedule", None)
    if is_hs_coordinator:
        from .afd import HubSpokeTopology

        hs_expert_tp = int(
            getattr(config, "hub_spoke_expert_tp", None) or config.parameters.hub_spoke_peers
        )
        hub_spoke_topology = HubSpokeTopology(expert_tp=hs_expert_tp)
    if (
        shard.world_size <= 1
        and getattr(config, "copy_drafting", False)
        and not is_hs_coordinator
    ):
        raise UsageError("--copy-drafting requires tensor parallelism (TP >= 2)")
    lcm_shards = config.lcm_shards
    if lcm_shards is None:
        lcm_shards = core_snapshot.current_lcm_shards()
    if lcm_shards is not None:
        from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

        EmbeddingHeadPartition.resolve_lcm_shards(24, shard.world_size, lcm_shards)
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    _validate_live_device_sm103_flags(config, device)
    if is_hs_coordinator:
        if hs_transport is None:
            hs_packed_shapes = config.packed_prefill_shapes_for(all_reduce_capable=True)
            hs_max_tokens = max(
                config.prefill_chunk_size,
                config.decode_tokens,
                packed_prefill_max_tokens(hs_packed_shapes),
            )
            hs_transport = _create_hub_spoke_runtime(
                group,
                device,
                max_tokens=hs_max_tokens,
                hidden_size=5120,
                topk=6,
                rank=0,
                world_size=hub_spoke_topology.physical_world,
                wire_dtype=config.hub_spoke_wire_dtype,
                core_storage=core_storage,
            )
            owned_remote_moe_transport = hs_transport
            _dcp_cleanup.append(owned_remote_moe_transport)
        resolved_hs_overlap_schedule = _resolve_hub_spoke_overlap_schedule(config, hs_transport)
    policy = config.policy
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    metadata_path = manifest.metadata_path
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")
    coordinator = CollectivePreparation(group) if group is not None else None
    sm89 = (8, 9) in (config.preparation_capabilities or ()) and is_sm89(device)
    if sm89 and shard.world_size != 8:
        raise ValueError("DeepSeek V4.1 TP8 requires eight SM89 GPUs on one host")
    sm89_engram_min_tokens = engram_allgather_min_tokens(device, world_size=shard.world_size) if sm89 else 512
    load_engram_full = (
        shard.world_size > 1
        and not config.tiered_moe_offload.enabled
        and (
            max(max(config.prefill_capacities, default=0), config.packed_prefill_max_tokens) >= (sm89_engram_min_tokens if sm89 else 512)
            or (sm89 and config.decode_tokens >= sm89_engram_min_tokens)
        )
        and (coordinator is None or not coordinator.spans_hosts or config.row_shard_prefill)
        and (policy is None or policy.memory.engram_full_projection)
    )
    sharded_embedding = sm89
    shared_mxfp8_head = _sm89_shared_mxfp8_head_enabled(sm89=sm89, world_size=shard.world_size)
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from .exl3 import is_exl3_quantization
    from .trellismx import release_integrated_page_cache, resolve_trellismx_source, trellismx_predictor_model_tag

    is_exl3 = config.is_exl3
    if not is_exl3:
        cfg_file = metadata_path / "config.json"
        if cfg_file.is_file():
            is_exl3 = is_exl3_quantization(json.loads(cfg_file.read_text()).get("quantization_config"))
    if is_exl3:
        from hyperflare_recipes.components.sm103 import is_sm103

        if is_sm103(device):
            raise ValueError(
                "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
            )
        if config.tiered_moe_offload.uses_shared_extents:
            raise ValueError(
                "DeepSeek V4.1 EXL3 checkpoints do not support tiered MoE offload or --offload-extents-dir"
            )
        _preflight_exl3_engram_tables(metadata_path, manifest)
    tmx_source = (
        None
        if is_exl3
        else (
            config.trellismx_source
            if config.trellismx_source is not None
            else resolve_trellismx_source(manifest.snapshot, world_size=shard.world_size)
        )
    )
    if sm89 and tmx_source is not None:
        raise ValueError("DeepSeek V4.1 TP8 requires checkpoint experts without TrellisMX")
    model_tag = trellismx_predictor_model_tag(tmx_source)
    offload_params = config.tiered_moe_offload
    if tmx_source is not None and offload_params.enabled:
        offload_params = replace(
            offload_params,
            default_predictor_model=model_tag,
            default_multi_gpu_predictor="none",
        )
    base_offload_params = offload_params
    export_opts = core_snapshot._OPTIONS.get()
    if config.tuning_replica is None or config.tuning_replica.index == 0:
        offload_params = _resolve_resident_canonical_offload_params(
            offload_params,
            lcm_shards=lcm_shards,
            lcm_atom_dir=None if export_opts is None else getattr(export_opts, "lcm_atom_dir", None),
            tmx_source=tmx_source,
            device_capability=lambda: torch.cuda.get_device_capability(device),
            is_exl3=is_exl3,
            tuning_replica=config.tuning_replica,
        )
    tiered = TieredMoeAttachment.configure(
        offload_params,
        model_tag=model_tag,
        num_layers=40,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=2304 // shard.world_size,
        top_k=6,
        kernel_cache=config.kernel_cache,
        manifest=manifest,
        group=group,
        checkpoint_key_salt=tmx_source.manifest_sha256 if tmx_source is not None else None,
        external_experts=tmx_source is not None,
        s_active_decode=128,
        s_active_prefill=128,
        router_score_mode="sqrtsoftplus",
        k_dma=1,
        k_nvme=4,
        rank=shard.rank,
        world_size=shard.world_size,
        lcm_shards=lcm_shards,
    )
    if offload_params is not base_offload_params and tiered.shares_resident_slabs and progress is not None:
        progress(f"Canonical resident MXFP4 expert atom sharing: LCM={lcm_shards}")
    dfly_identity = None
    dfly_shard_paths = ()
    with core_storage.transient():
        peers = (
            None
            if group is None or coordinator is None or coordinator.spans_hosts or core_storage.peer_storage is None
            else (group, core_storage.peer_storage)
        )
        weights = ModelWeights.load(manifest, device, shard=shard, progress=progress,
                                    dspark=config.dspark and not config.is_dfly2,
                                    confidence=config.draft_tokens > 0 and not config.is_dfly2,
                                    expert_scale_compression=config.expert_scale_compression,
                                    draft_head_quantization=None if config.is_dfly2 else config.draft_head_quantization,
                                    markov_head_quantization=None if config.is_dfly2 else config.markov_head_quantization,
                                    vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
                                    engram_full_projection=load_engram_full,
                                    row_shard_attention=config.row_shard_attention,
                                    tiered_packer=tiered.packer,
                                    sharded_embedding=sharded_embedding,
                                    shared_mxfp8_head=shared_mxfp8_head,
                                    share_expert_slabs=tiered.shares_resident_slabs,
                                    steering_sidecar=config.steering_sidecar,
                                    lcm_shards=lcm_shards,
                                    trellismx_source=tmx_source,
                                    host_allocator=None if core_storage is None else getattr(core_storage, "host_allocate", None),
                                    policy=policy,
                                    peers=peers,
                                    global_kv_tap_checkpoint=getattr(config, "global_kv_tap_checkpoint", None),
                                    rank_role="RANK_ROLE_COORDINATOR" if is_hs_coordinator else None)
        if is_hs_coordinator:
            from .afd import assert_coordinator_has_no_routed_experts

            assert_coordinator_has_no_routed_experts(weights)
        if _vision_is_mandatory(config, sm89=sm89) and (
            not _has_real_moonvit_weights(weights) or not config.image_concurrency
        ):
            raise ValueError("Mandatory MoonViT vision weights and positive image slots are required")
        if config.is_dfly2:
            from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot
            from .config import (
                DFLY2_ALLOW_PATTERNS,
                DFLY2_DRAFT_DIRECTORY,
                DFLY2_REPOSITORY,
                DFLY2_REVISION,
            )

            dfly_snapshot = resolve_draft_snapshot(
                config.draft_checkpoint,
                repository=DFLY2_REPOSITORY,
                revision=DFLY2_REVISION,
                rank=rank,
                hosts=config.hosts,
                allow_patterns=DFLY2_ALLOW_PATTERNS,
                allow_sharded=True,
                local_subdir=snapshot / DFLY2_DRAFT_DIRECTORY,
                expect_local_subdir=config.draft_is_embedded,
            ).resolve()
            dfly_manifest = inspect_indexed_checkpoint(dfly_snapshot)
            dfly_shard_paths = dfly_manifest.shard_paths
            dfly_identity = {
                "config": json.loads((dfly_manifest.metadata_path / "config.json").read_text()),
                "headers": [s.header_sha256 for s in dfly_manifest.shards],
                "body_quantization": config.draft_body_quantization,
                "head_quantization": config.draft_head_quantization,
            }
            del dfly_manifest
            dfly_cfg = DFly2Config.load(dfly_snapshot, weights.config)
            dfly_model_cfg = replace(weights.config, draft_override=dfly_cfg)
            dfly_weights = DFly2Weights.load(
                dfly_snapshot, dfly_model_cfg, device, shard=shard, target_head=weights.head,
                progress=progress, expert_scale_compression=config.expert_scale_compression,
                draft_head_quantization=config.draft_head_quantization,
                draft_body_quantization=config.draft_body_quantization,
            )
            weights = replace(
                weights,
                config=dfly_model_cfg,
                draft=dfly_weights,
                allocated_bytes=weights.allocated_bytes + dfly_weights.allocated_bytes,
            )
            annotate_deepseek41_weights(
                weights,
                lcm_shards=lcm_shards,
                vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
            )
        release_unused()
    release_integrated_page_cache((*manifest.shard_paths, *dfly_shard_paths), device=device)
    tiered.bind_weights(weights, device=device, core_storage=core_storage)
    if progress is not None:
        progress(
            "Target head: shared MXFP8 weights with BF16-widened FP32 target logits"
            if shared_mxfp8_head
            else "Target head: BF16 checkpoint weights with FP32 accumulation and logits"
        )
    prefill_scratch_pools = scored_scratch_pools = ()
    examples_pools: list = []
    feature_pool = vision_scratch_pool = None
    unbacked_dynamic: list = []
    extra_host_regions: list = []
    small_peer_slab = None
    tight_tp3_resident = bool(
        policy is not None
        and policy.memory.tight_vram_export
        and not config.tiered_moe_offload.enabled
    )
    primary_exc: BaseException | None = None
    session = None
    if progress is not None:
        progress(f"Resident model tensors: {weights.allocated_bytes / (1 << 30):.3f} GiB per rank")
        if getattr(weights, "embedding_host_region", None) is not None:
            progress(f"Host-mapped embed_tokens: {weights.embedding_host_region.nbytes / (1 << 30):.3f} GiB per rank")
        if getattr(weights, "vision_host_region", None) is not None:
            progress(f"Host-mapped vision weights: {weights.vision_host_region.nbytes / (1 << 30):.3f} GiB per rank")
    sequence = persistent_zeros(1, torch.int64, device)
    frame = persistent_zeros(1, torch.int32, device)
    tables = Tables.prepare(
        manifest,
        weights.config,
        tokens=max(config.prefill_chunk_size, config.decode_tokens),
        device=device,
        sequence=sequence,
        frame=frame,
        host_allocator=core_storage.host_allocate,
        progress=progress,
        shard=shard,
        lcm_shards=lcm_shards,
        extra_readiness_intervals=1,
        engram_staging_host=bool(policy is not None and policy.memory.engram_staging_host),
    )
    with phase(progress, "Allocate model state and collectives"):
        page_tokens = config.page_tokens
        tap_enabled = (
            getattr(config, "global_kv_tap_checkpoint", None) is not None
            and config.dspark
            and not config.is_dfly2
        )
        layout = continuation_layout(
            weights.config,
            dspark=config.dspark and not config.is_dfly2,
            dfly2=config.is_dfly2,
            global_kv_tap=tap_enabled,
        )
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // page_tokens
        execution_rows = slots * (max(config.speculative_widths) if config.dspark else 1)
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + page_tokens - 1) // page_tokens + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = page_bytes(weights.config)
        total_memory = virtual_device_memory(
            device,
            None if is_hs_coordinator else group,
            tuning_replica=config.tuning_replica,
        )
        max_row_bytes = min(total_memory, 64 << 30)
        pool = ContinuationPool.allocate(weights.config, state_rows + 1, pages, device,
            storage=core_storage, maximum_pages=total_memory // bytes_per_page,
            maximum_rows=max(state_rows + 1, max_row_bytes // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots),
            dspark=config.dspark and not config.is_dfly2, dfly2=config.is_dfly2,
            global_kv_tap=tap_enabled)
        if tight_tp3_resident and policy.memory.unmap_dynamic_during_compile:
            _release_dynamic_regions(core_storage, unbacked_dynamic)
        has_steering = getattr(weights, "steering", None) is not None
        admission_host_alloc = _admission_host_allocator(policy, core_storage.host_allocate)
        requests, requests_host = _pack_dataclass_persistent(
            DeviceRequestState.allocate(device, vocab_size=129280, capacity=slots),
            host_allocator=admission_host_alloc,
            host_fields=("histogram",),
        )
        extra_host_regions.extend(requests_host)
        inputs = BatchInputs.allocate(
            config.prefill_chunk_size, blocks, device, capacity=slots, steering=has_steering, persistent=True,
        )
        copy_inputs = None
        if config.copy_drafting:
            copy_inputs = CopyDraftInputs.allocate(
                config.request_capacity,
                max(config.draft_tokens, max(config.copy_draft_widths) - 1),
                device,
                persistent=True,
            )
        dynamic_steering = None
        lexotomy = None
        lora_overlay = None
        observatory = None
        router_bias = None
        untrusted_spans = None
        if config.needs_untrusted_spans:
            untrusted_spans = UntrustedSpansBuffers.allocate(slots, device, persistent=True)
        if config.effective_dynamic_overlays:
            dynamic_steering = DynamicSteeringBuffers.allocate(
                device,
                num_profiles=config.steering_profiles,
                request_capacity=slots,
                persistent=True,
            )
            lexotomy = LexotomyBuffers.allocate(device, persistent=True)
        if config.router_bias_profiles > 0:
            router_bias = RouterBiasBuffers.allocate(
                config.router_bias_profiles,
                device,
                num_layers=weights.config.text["num_hidden_layers"],
                num_experts=weights.config.text["n_routed_experts"],
                request_capacity=slots,
                persistent=True,
            )
        if config.observatory:
            observatory = ObservatoryBuffers.allocate(slots, device, persistent=True)
        if config.lora_config is not None:
            rsa_layers = (
                row_shard_attention_encoder_layers(weights.config)
                if config.row_shard_attention
                else ()
            )
            lora_overlay = LoraOverlayBuffers.allocate(
                config.lora_config,
                device,
                rank=shard.rank,
                world_size=shard.world_size,
                request_capacity=slots,
                rsa_layers=rsa_layers,
                persistent=True,
            )
        admission, admission_host = _pack_dataclass_persistent(
            AdmissionBuffers.allocate(device, vocab_size=129280, capacity=slots),
            host_allocator=admission_host_alloc,
            host_fields=("admission_histogram",),
        )
        extra_host_regions.extend(admission_host)
        commands, _ = _pack_dataclass_persistent(StateCommands.allocate(device, capacity=slots))
        completion, _ = _pack_dataclass_persistent(
            CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        )
        grammar_delivery = attach_recipe_grammar_delivery(
            requests, config, completion,
            timings=tables.timings,
            readiness_interval=len(tables.geometry.layer_ids),
            shard=shard,
        )
        verification_samples = (
            max(
                slots * max(config.speculative_widths),
                max(config.copy_draft_widths, default=0),
            )
            if config.packed_verification
            else max(config.decode_tokens, max(config.copy_draft_widths, default=0))
        )
        if (
            policy is not None
            and policy.memory.peer_slab
            and coordinator is not None
            and not coordinator.spans_hosts
            and shard.world_size > 1
            and core_storage.peer_storage is not None
        ):
            try:
                from ignition.preparation.peer_storage import PeerSlab
            except ImportError:
                PeerSlab = None
            if PeerSlab is not None:
                small_peer_slab = PeerSlab(
                    core_storage.peer_storage,
                    group=group,
                    capacity_bytes=_small_peer_slab_bytes(config, verification_samples, shard.world_size),
                    alignment=256,
                    fallback=True,
                )
        small_ipc = core_storage.peer_storage if small_peer_slab is None else small_peer_slab
        collective, prefill_collective, vocabulary_collective, result_collective, draft_vocabulary_collective = _collective_runtimes(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            verification_samples=verification_samples, load_engram_full=load_engram_full,
            small_ipc=small_ipc)
        kv_collective = _kv_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            prefill_collective=prefill_collective, small_ipc=small_ipc)
        context_collective = _context_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            collective=collective, small_ipc=small_ipc)
        global_kv_sync_collective = _global_kv_index_sync_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            collective=collective, small_ipc=small_ipc)
        embedding_collective = _embedding_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            collective=collective, sharded_embedding=sharded_embedding)
        prefill_ar_capable = bool(getattr(prefill_collective, "all_reduce_capable", True))
        prefill_half_slot_ar = bool(
            (policy is None or policy.prefill.half_slot_prefill_ar)
            and getattr(prefill_collective, "half_slot_all_reduce", False)
        )
        prefill_ar_max_bytes = int(
            getattr(
                prefill_collective,
                "all_reduce_max_bytes",
                getattr(prefill_collective, "max_bytes", 0),
            )
        )
        packed_shapes = config.packed_prefill_shapes_for(all_reduce_capable=prefill_ar_capable)
        packed_max_tokens = packed_prefill_max_tokens(packed_shapes)
        packed_max_batch = packed_prefill_max_batch(packed_shapes)
        use_vp_sampling = config.vocabulary_parallel_sampling and (
            shard.world_size > 1 or is_hs_coordinator
        )
        sampling_collective = logprob_collective = None
        if use_vp_sampling and shard.world_size > 1:
            sampling_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=64 * shard.world_size,
                ipc=small_ipc))
            logprob_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=512 * shard.world_size,
                ipc=small_ipc))
        verification_sampling_collectives = {}
        if (
            use_vp_sampling
            and shard.world_size > 1
            and getattr(config, "copy_drafting", False)
            and getattr(config, "copy_draft_widths", ())
        ):
            from hyperflare_recipes.components.vocabulary_sampling import (
                SUMMARY_WORDS as _VERIFY_SUMMARY_WORDS,
                verification_summary_words as _verification_summary_words,
            )
            for words in sorted({
                _verification_summary_words(w)
                for w in config.copy_draft_widths
                if _verification_summary_words(w) > _VERIFY_SUMMARY_WORDS
            }):
                max_w = max(w for w in config.copy_draft_widths if _verification_summary_words(w) == words)
                verification_sampling_collectives[words] = (
                    collective
                    if coordinator.spans_hosts
                    else create_all_gather_runtime(
                        group,
                        device,
                        max_rows=max(verification_samples, max_w),
                        columns=words * 2 * shard.world_size,
                        ipc=small_ipc,
                    )
                )
        dcp_context = None
        dcp_subgroup_closer = None
        if config.dcp and group is not None:
            PCIeDCPKVGather = load_dcp_b12x_module(
                "b12x.comm.pcie.pcie_dcp_kv_gather", "PCIeDCPKVGather"
            ).PCIeDCPKVGather
            PCIeDCPTopKOwnerExchange = load_dcp_b12x_module(
                "b12x.comm.pcie.pcie_dcp_topk", "PCIeDCPTopKOwnerExchange"
            ).PCIeDCPTopKOwnerExchange

            dcp_deg = config.dcp_degree
            dcp_subgroup = 1 < dcp_deg < shard.world_size
            if dcp_subgroup:
                import torch.distributed as _dist

                _validate_dcp_subgroup_support(core_storage, coordinator)
                # Collectively build contiguous DCP subgroups (e.g. {0,1} and {2,3} for DCP=2 on TP=4)
                # in identical order across all TP ranks, register each subgroup with the coordinator,
                # and scope PeerStorage descriptors strictly to subgroup members (avoiding world-scoped PeerSlab).
                dcp_group = None
                dcp_subgroup_closer = _ProcessGroupCloser()
                _dcp_cleanup.append(dcp_subgroup_closer)
                my_group_idx = shard.rank // dcp_deg
                pg_backend = _dist.get_backend(group)
                group_ranks = (
                    list(_dist.get_process_group_ranks(group))
                    if hasattr(_dist, "get_process_group_ranks")
                    else list(range(shard.world_size))
                )
                non_member = getattr(getattr(_dist, "GroupMember", None), "NON_GROUP_MEMBER", None)
                for g_idx in range(shard.world_size // dcp_deg):
                    sub_ranks = group_ranks[g_idx * dcp_deg : (g_idx + 1) * dcp_deg]
                    pg = _dist.new_group(ranks=sub_ranks, backend=pg_backend)
                    if g_idx == my_group_idx:
                        if pg is not None and (non_member is None or pg != non_member):
                            dcp_subgroup_closer.add(pg)
                        dcp_group = pg
                        if coordinator is not None:
                            coordinator.register_group(tuple(sub_ranks), pg)
                dcp_rank = shard.rank % dcp_deg
                dcp_ipc = core_storage.peer_storage.for_group(dcp_group)
                dcp_small_ipc = dcp_ipc
            else:
                dcp_group = group
                dcp_rank = shard.rank
                dcp_ipc = core_storage.peer_storage
                dcp_small_ipc = small_ipc

            dcp_topk_max_rows = max(config.decode_tokens, 64)
            dcp_gather_max_rows = max(config.decode_tokens, DCP_GATHER_MAX_ROWS)
            dcp_kv_gather = PCIeDCPKVGather.from_exchange_group(
                exchange_group=dcp_group,
                device=device,
                max_rows=dcp_gather_max_rows,
                topk=DCP_TOPK,
                record_bytes=NVFP4_LATENT_RECORD_BYTES,
                stream_affine=False,
                ipc=dcp_ipc,
            )
            _dcp_cleanup.append(dcp_kv_gather)
            dcp_topk_512 = PCIeDCPTopKOwnerExchange.from_exchange_group(
                exchange_group=dcp_group,
                device=device,
                max_rows=dcp_topk_max_rows,
                topk=DCP_TOPK,
                stream_affine=False,
                ipc=dcp_small_ipc,
            )
            _dcp_cleanup.append(dcp_topk_512)
            dcp_topk_2048 = PCIeDCPTopKOwnerExchange.from_exchange_group(
                exchange_group=dcp_group,
                device=device,
                max_rows=dcp_topk_max_rows,
                topk=DCP_BLOCK_TOPK,
                stream_affine=False,
                ipc=dcp_small_ipc,
            )
            _dcp_cleanup.append(dcp_topk_2048)
            # Persistent [2, max_gather_rows, 512] int32 tile scratch_indices (256 KiB for max_rows=64)
            # written by source layers and read directly by suffix128 follower layers.
            dcp_tile_scratch_indices = persistent_zeros(
                (2, dcp_gather_max_rows, DCP_TOPK),
                torch.int32,
                device,
            )
            record_numeric_tensor(dcp_tile_scratch_indices)
            dcp_owned_extra: list[object] = []
            dcp_topk_allgather = None
            if coordinator is not None and not coordinator.spans_hosts:
                PCIeSmP2PAllGather = load_dcp_b12x_module(
                    "b12x.comm.pcie.pcie_sm_allgather", "PCIeSmP2PAllGather"
                ).PCIeSmP2PAllGather

                dcp_topk_owner_rows = -(-dcp_topk_max_rows // dcp_deg)
                dcp_topk_ag_bytes = dcp_deg * dcp_topk_owner_rows * DCP_BLOCK_TOPK * 4
                dcp_topk_allgather = PCIeSmP2PAllGather.from_exchange_group(
                    exchange_group=dcp_group,
                    device=device,
                    max_bytes=dcp_topk_ag_bytes,
                    ipc=dcp_small_ipc,
                    block_limit=16,
                    stream_affine=False,
                )
                dcp_owned_extra.append(dcp_topk_allgather)
                _dcp_cleanup.append(dcp_topk_allgather)
                dcp_reduction_runtime = None if dcp_subgroup else collective
            else:
                dcp_reduction_runtime = collective
            dcp_recon_runtime = None
            if coordinator is not None and not coordinator.spans_hosts:
                dcp_recon_runtime = _allocate_dcp_recon_runtime(
                    dcp_group=dcp_group,
                    device=device,
                    dcp_ipc=dcp_ipc,
                )
                dcp_owned_extra.append(dcp_recon_runtime)
                _dcp_cleanup.append(dcp_recon_runtime)
            dcp_identity_page_table = persistent_copy(
                torch.arange(blocks * dcp_deg, dtype=torch.int32, device=device).view(
                    1, blocks * dcp_deg
                )
            )
            record_numeric_tensor(dcp_identity_page_table)
            dcp_iq_gather_runtime = None
            if (
                coordinator is not None
                and not coordinator.spans_hosts
                and not config.tiered_moe_offload.enabled
                and config.row_shard_attention
                and config.prefill_chunk_size >= 768
            ):
                dma_ar_mode, dma_ar_target = _dma_all_reduce_capable_target()
                max_iq_shard = min(
                    DCP_IQ_GATHER_MAX_SHARD_ROWS,
                    max(1, config.prefill_chunk_size // (2 * shard.world_size)),
                )
                if dma_ar_mode == "wrapper":
                    dcp_iq_gather_runtime = dma_ar_target(
                        group,
                        device,
                        max_tokens=shard.world_size * max_iq_shard,
                        hidden_size=1152,
                        ipc=small_ipc,
                        all_reduce_capable=False,
                    )
                elif dma_ar_mode == "direct":
                    dcp_iq_gather_runtime = dma_ar_target(
                        exchange_group=group,
                        device=device,
                        max_bytes=shard.world_size * max_iq_shard * 1152 * 2,
                        ipc=small_ipc,
                        all_reduce_capable=False,
                    )
                if dcp_iq_gather_runtime is not None:
                    dcp_owned_extra.append(dcp_iq_gather_runtime)
                    _dcp_cleanup.append(dcp_iq_gather_runtime)
            dcp_context = DCPContext(
                shards=DCPShards.on(
                    dcp_rank,
                    dcp_deg,
                    device,
                    global_rank=shard.rank,
                    tp_world=shard.world_size,
                ),
                kv_gather=dcp_kv_gather,
                topk_512=dcp_topk_512,
                topk_2048=dcp_topk_2048,
                reduction_runtime=dcp_reduction_runtime,
                coordinator=coordinator,
                iq_gather_runtime=dcp_iq_gather_runtime,
                owned_extra_runtimes=tuple(dcp_owned_extra),
                recon_runtime=dcp_recon_runtime,
                identity_page_table=dcp_identity_page_table,
                topk_allgather=dcp_topk_allgather,
                tile_scratch_indices=dcp_tile_scratch_indices,
            )
        engram_readiness = (
            None if (policy is not None and policy.prefill.engram_no_readiness_barrier) else collective
        )
        tables = replace(
            tables,
            readiness_runtime=engram_readiness,
            share_token_map=bool(policy is not None and policy.memory.share_engram_token_map),
        )
        effective_scale_compression = effective_backbone_scale_compression(
            config.expert_scale_compression,
            offload_enabled=tiered.enabled,
            share_expert_slabs=tiered.shares_resident_slabs,
            lcm_shards=lcm_shards,
            trellismx=tmx_source is not None,
        )
        global_kv_tap_sha256 = (
            getattr(getattr(weights, "draft", None), "global_kv_tap_sha256", None)
            if tap_enabled
            else None
        )
        if tap_enabled and (not isinstance(global_kv_tap_sha256, str) or not global_kv_tap_sha256):
            raise RuntimeError(
                "global_kv_tap_checkpoint is configured but weights.draft.global_kv_tap_sha256 is missing"
            )
        hs_peers_id = int(getattr(config.parameters, "hub_spoke_peers", 0) or 0)
        tuning_payload = _preparation_identity_payload(
            json.loads((metadata_path / "config.json").read_text()),
            [s.header_sha256 for s in manifest.shards],
            world_size=shard.world_size,
            expert_scale_compression=effective_scale_compression,
            trellismx_manifest_sha256=None if tmx_source is None else tmx_source.manifest_sha256,
            dfly_identity=dfly_identity,
            steering_sidecar_sha256=None if getattr(weights, "steering", None) is None else weights.steering.sha256.hex(),
            copy_drafting=getattr(config, "copy_drafting", False),
            global_kv_tap_sha256=global_kv_tap_sha256,
            dynamic_overlays=config.effective_dynamic_overlays,
            lora_config=config.lora_config,
            steering_profiles=config.steering_profiles if config.steering_profiles > 1 else None,
            router_bias_profiles=config.router_bias_profiles if config.router_bias_profiles > 0 else None,
            topology_kind="hub_spoke" if hs_peers_id > 0 else None,
            rank_role=(getattr(config, "hub_spoke_role", None) or "RANK_ROLE_COORDINATOR") if hs_peers_id > 0 else None,
            hub_spoke_peers=hs_peers_id if hs_peers_id > 0 else None,
            expert_tp=(int(getattr(config, "hub_spoke_expert_tp", None) or hs_peers_id) if hs_peers_id > 0 else None),
            rank_architectures=(
                (
                    config.parameters.hub_spoke_coordinator_arch,
                    *(config.parameters.hub_spoke_peer_arch,) * hs_peers_id,
                )
                if (
                    hs_peers_id > 0
                    and config.parameters.hub_spoke_coordinator_arch is not None
                    and config.parameters.hub_spoke_peer_arch is not None
                )
                else None
            ),
            roce_shape="star" if hs_peers_id > 0 else None,
            roce_proxy_abi=16 if hs_peers_id > 0 else None,
            hub_spoke_wire_dtype=config.hub_spoke_wire_dtype if hs_peers_id > 0 else None,
        )
        if config.dcp_degree > 1:
            tuning_payload["dcp_degree"] = config.dcp_degree
        if shared_mxfp8_head:
            tuning_payload["shared_mxfp8_head"] = True
        if config.draft_head_quantization is not None:
            tuning_payload["draft_head_quantization"] = config.draft_head_quantization
        if config.markov_head_quantization is not None:
            tuning_payload["markov_head_quantization"] = config.markov_head_quantization
        tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
        identity_payload = {**tuning_payload, **tiered.identity_fields()}
        if getattr(weights, "vision_host_region", None) is not None:
            identity_payload["host_vision_weights"] = True
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        forward_ns = {**tiered.identity_fields(), **build_forward_namespace(weights, policy, config=config)}
        if config.dcp_degree > 1:
            forward_ns["dcp_degree"] = config.dcp_degree
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=tuning_identity, forward_namespace=forward_ns,
            workload_schema="deepseek41-text", numerical_policy="default", coordinator=coordinator,
            race_budget=(1 if tight_tp3_resident else None),
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        l2_prefetch_guard.arm_session(session)
        session.__enter__()
        # Local TP4 split layers must agree on the fused channel before any rank tunes.
        # Hub-spoke compute peers never construct session.fused_mhc, so creating it on
        # the coordinator would deadlock validate()/prepare() on the world control group.
        session.fused_mhc = (
            None
            if coordinator is None or is_hs_coordinator
            else FusedMhcPreparation(
                collective,
                coordinator,
                required=shard.world_size == 4 and not coordinator.spans_hosts and not sm89,
            )
        )
        if policy is not None:
            from hyperflare_recipes.fixtures.mxfp4_indexer import set_benchmark_cache_bytes

            set_benchmark_cache_bytes(session, int(policy.memory.indexer_bench_mib) << 20)
        if not (tight_tp3_resident and policy.memory.unmap_dynamic_during_compile):
            session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples = {}
        examples_flush = 0 if policy is None else int(policy.memory.examples_pool_flush_bytes)
        if set_declaration_pool is not None and examples_flush > 0:
            def _new_examples_pool():
                sp = core_storage.scratch_pool()
                examples_pools.append(sp)
                return sp

            try:
                _decl_params = inspect.signature(set_declaration_pool).parameters
            except (TypeError, ValueError):
                _decl_params = {}
            _decl_kw = {}
            if "pool_factory" in _decl_params:
                _decl_kw["pool_factory"] = _new_examples_pool
                _decl_kw["flush_bytes"] = examples_flush
            set_declaration_pool(
                examples,
                _new_examples_pool(),
                exclude_prefixes=("vision.", "ds41_wgather."),
                **_decl_kw,
            )
        else:
            def _new_examples_pool():
                return contextlib.nullcontext()
        candidate_tokens = config.prefill_chunk_size
        if (weights.config.decoder_start is not None
                and weights.config.text["candidate_source_layer_id"] >= weights.config.decoder_start):
            candidate_tokens = max(min(candidate_tokens, 128), packed_max_tokens)
        engram_chunk_rows = 0 if policy is None else int(policy.prefill.engram_chunk_rows)
        share_engram_residual = bool(policy is not None and policy.memory.share_engram_residual)
        prefill_engram_chunk_rows = 0 if load_engram_full else engram_chunk_rows
        scratch_options = dict(
            engram_chunk_rows=engram_chunk_rows,
            share_engram_residual=share_engram_residual,
        )
        prefill_scratch_options = dict(
            engram_chunk_rows=prefill_engram_chunk_rows,
            share_engram_residual=share_engram_residual,
            engram_full_projection=(
                load_engram_full and _is_dma_runtime(prefill_collective)
            ),
        )
        split_count = 0 if policy is None else int(policy.memory.scratch_pool_split)
        if split_count > 1:
            prefill_scratch_pools = tuple(core_storage.scratch_pool() for _ in range(split_count))
            prefill_storage = Scratch.allocate(
                config.prefill_chunk_size, packed_max_batch, shard.world_size, device,
                candidate_tokens=candidate_tokens, split_pools=prefill_scratch_pools,
                **prefill_scratch_options,
            )
        else:
            prefill_storage = Scratch.allocate(
                config.prefill_chunk_size, packed_max_batch, shard.world_size, device,
                candidate_tokens=candidate_tokens,
                **prefill_scratch_options,
            )
        if config.prompt_logprobs:
            if split_count > 1:
                scored_scratch_pools = tuple(core_storage.scratch_pool() for _ in range(split_count))
                scored_storage = Scratch.allocate(
                    config.prefill_chunk_size, 1, shard.world_size, device,
                    candidate_tokens=config.prefill_chunk_size, split_pools=scored_scratch_pools,
                    **scratch_options,
                )
            else:
                scored_storage = Scratch.allocate(
                    config.prefill_chunk_size, 1, shard.world_size, device,
                    candidate_tokens=config.prefill_chunk_size,
                    **scratch_options,
                )
        else:
            scored_storage = None
        has_vision = _has_real_moonvit_weights(weights) and config.image_concurrency > 0
        if _vision_is_mandatory(config, sm89=sm89) and not has_vision:
            raise ValueError("Mandatory MoonViT vision weights and positive image slots are required")
        decoder_scratch_pools, deferred_vision_pool = _declaration_scratch_pools(
            core_storage, world_size=shard.world_size, total_memory=total_memory,
            spans_hosts=coordinator is not None and coordinator.spans_hosts,
            offload_params=offload_params, is_exl3=weights.config.is_exl3, tmx_source=tmx_source, vision=has_vision,
        )
        decoder_storage = Scratch.allocate(
            config.decode_tokens, verification_samples, shard.world_size, device,
            deferred_pools=decoder_scratch_pools, **scratch_options,
        )
        vision_state = vision_inputs = vision_prefill = vision_max = vision_storage = None
        if has_vision:
            vision_inputs = VisionInputs.allocate(
                device, patches=max(PATCH_CAPACITIES),
                host_allocator=(
                    core_storage.host_allocate
                    if (policy is not None and policy.memory.vision_host) else None
                ),
            )
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            arena_shape = (config.image_concurrency, 4096, weights.vision["image_start"].numel())
            if policy is not None and policy.memory.vision_arena_host:
                vision_arena_region = core_storage.host_allocate(
                    "vision_feature_arena", arena_shape, torch.bfloat16
                )
                extra_host_regions.append(vision_arena_region)
                feature_arena = vision_arena_region.device_view
            else:
                feature_pool = core_storage.scratch_pool()
                with feature_pool:
                    feature_arena = torch.zeros(arena_shape, dtype=torch.bfloat16, device=device)
            vision_state = VisionState(weights.vision, inputs, vision_prefill, requests, features=4096,
                token_base=129280, sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)
            vision_storage = {}
        tap_weights = (
            None
            if (weights.draft is None or not tap_enabled)
            else getattr(weights.draft, "global_kv_tap", None)
        )
        if tap_enabled and tap_weights is None:
            raise RuntimeError(
                "global_kv_tap_checkpoint is configured but weights.draft.global_kv_tap was not loaded"
            )
        global_kv_index_state = (
            GlobalKVIndexState.from_pool(pool, reset=not bool(unbacked_dynamic))
            if tap_weights is not None
            else None
        )
        decoder_factory, draft_factory = _forward_factories(config.mla_compute_mode,
            vision=vision_state,
            draft_vocabulary_runtime=draft_vocabulary_collective,
            kv_runtime=kv_collective,
            embedding_runtime=embedding_collective,
            engram_gather_runtime=prefill_collective,
            examples=examples,
            row_shard_prefill=config.row_shard_prefill,
            row_shard_attention=config.row_shard_attention,
            dfly2=config.is_dfly2,
            policy=policy,
            dcp_context=dcp_context,
            global_kv_index_state=global_kv_index_state,
            global_kv_sync_runtime=global_kv_sync_collective,
            lora_overlay=lora_overlay,
            dynamic_steering=dynamic_steering,
            lexotomy=lexotomy,
            observatory=observatory,
            router_bias=router_bias,
            untrusted_spans=untrusted_spans,
            submission_sequence=sequence,
            rank_role="RANK_ROLE_COORDINATOR" if is_hs_coordinator else getattr(config, "hub_spoke_role", None),
            remote_moe_transport=hs_transport,
            hub_spoke_topology=hub_spoke_topology,
            hub_spoke_quant_format="exl3" if is_exl3 else ("trellismx" if tmx_source is not None else "mxfp4"),
            hub_spoke_overlap_schedule=resolved_hs_overlap_schedule)
        buffers = dict(inputs.buffers(), **tables.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        if copy_inputs is not None:
            buffers.update(copy_inputs.buffers())
        if untrusted_spans is not None:
            buffers.update(untrusted_spans.buffers())
        if dynamic_steering is not None:
            buffers.update(dynamic_steering.buffers())
        if lexotomy is not None:
            buffers.update(lexotomy.buffers())
        if router_bias is not None:
            buffers.update(router_bias.buffers())
        if lora_overlay is not None:
            buffers.update(lora_overlay.buffers())
        if observatory is not None:
            buffers.update(observatory.buffers())
        tiered.register_buffers(buffers)
        lookahead_inputs = (
            LookaheadInputs.allocate(config.prefill_chunk_size, config.request_capacity, device)
            if tables.prefetch_mailboxes else None
        )
        if lookahead_inputs is not None:
            buffers.update(lookahead_inputs.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        base_context_factory = (
            partial(_CONTEXT, side_stream=True)
            if (policy is not None and policy.decode.context_side_stream)
            else _CONTEXT
        )
        context_factory = (
            partial(base_context_factory, runtime=context_collective, coordinator=coordinator, examples=examples)
            if context_collective is not None else partial(base_context_factory, examples=examples)
        )
        scored_context_factory = (
            partial(PreparedContext, runtime=context_collective, coordinator=coordinator, examples=examples)
            if context_collective is not None else partial(PreparedContext, examples=examples)
        )
        forwards, signatures, metadata, scratch = {}, {}, {}, {}
        l2_prefetch_guard.arm_forwards(forwards)
        speculation = None
        if config.dspark:
            from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation

            speculation = SpeculativePreparation(weights, tables, pool, requests, inputs, decoder_storage,
                draft_tokens=config.draft_tokens,
                completion=completion, frame=frame, sequence=sequence,
                session=session, workspace=arena,
                runtime=collective, vocabulary_runtime=vocabulary_collective,
                markov_runtime=None, coordinator=coordinator, result_runtime=result_collective,
                block_proposal_broadcast=True,
                vocabulary_parallel_sampling=use_vp_sampling,
                vocabulary_filter_targets=sampling_policy_uses_filters(RECIPE.sampling_defaults),
                sampling_runtime=sampling_collective, logprob_runtime=logprob_collective,
                verification_sampling_runtimes=verification_sampling_collectives,
                share_vocabulary_columns=bool(policy is not None and policy.memory.share_vocab_columns),
                stage_markov_rows=bool(policy is not None and policy.memory.markov_stage_rows and use_vp_sampling),
                logprob_single_exchange=(
                    True if policy is None else bool(policy.decode.logprob_single_exchange)
                ),
                policy=_SPECULATION_POLICY if policy is None else policy,
                forwards=DSparkForwards(
                    decoder_factory, DraftScratch,
                    _CONTEXT_DFLY2 if config.is_dfly2 else context_factory,
                    draft_factory,
                    None if config.is_dfly2 else PreparedMarkov,
                ),
                block_size=config.draft_block_size if config.is_dfly2 else None,
                logit_offset=1 if config.is_dfly2 else 0,
                page_tokens=page_tokens,
                copy_inputs=copy_inputs)
            l2_prefetch_guard.arm_extra(speculation)

    scoring = PromptScoring.allocate(config, device, buffers, frame=frame,
        group=None if is_hs_coordinator else group,
        ipc=core_storage.peer_storage, runtime=collective, coordinator=coordinator, workspace=arena)
    del manifest
    modes = serving_modes(config.dspark, config.mtp_only)
    has_terminal_op = _has_terminal_prefill_op()
    if packed_shapes and not has_terminal_op:
        raise ValueError(
            "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
        )
    has_terminal_prefill = has_terminal_op and weights.config.decoder_start is not None
    terminal_capacities = _resolve_terminal_capacities(
        config, weights.config.decoder_start, has_terminal_op=has_terminal_op
    )
    count = (len(modes) * (prefill_graph_count(config.prefill_capacities, scoring)
                           + len(terminal_capacities)
                           + len(packed_shapes)
                           + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + len(config.packed_speculative_shapes)
             + len(config.copy_draft_widths)
             + (len(config.batch_capacities) if False in modes else 0))
    count += len(PATCH_CAPACITIES) if vision_state is not None else 0
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    _wrap_staged = None
    if (
        policy is not None
        and policy.prefill.staged_compile
        and global_kv_index_state is None
        and lora_overlay is None
        and dynamic_steering is None
        and lexotomy is None
        and observatory is None
        and router_bias is None
        and untrusted_spans is None
    ):
        from .staged import wrap_staged_forward as _wrap_staged
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0,
                draft_tokens=None, encoder_only=False, copy_proposals_supported=False,
                copy_only=False, stochastic_copy_exact=False, maintains_draft_cursor=None):
            nonlocal catalog_previous
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            exclude = forward_namespace_exclude_for(
                kind, encoder_only=encoder_only, weights=weights, config=config,
            )
            if exclude:
                forward.compilation_namespace_exclude = exclude
            if _wrap_staged is not None:
                forward = _wrap_staged(
                    forward, kind=kind, name=name, encoder_only=encoder_only, policy=policy,
                )
            forwards[name] = forward
            signature_kwargs = {}
            if copy_only and maintains_draft_cursor is not None:
                signature_kwargs["maintains_draft_cursor"] = maintains_draft_cursor
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                                              packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
                copy_proposals_supported=copy_proposals_supported, copy_only=copy_only,
                stochastic_copy_exact=stochastic_copy_exact,
                **signature_kwargs)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (
            *inputs.buffers(),
            *(LORA_INPUT_NAMES if lora_overlay is not None else ()),
            *(STEER_INPUT_NAMES if (dynamic_steering is not None and dynamic_steering.steer_profiles is not None) else ()),
            *(ROUTER_BIAS_INPUT_NAMES if router_bias is not None else ()),
            "sampling_grammar_mask",
        )
        glue_pass2 = bool(policy is not None and policy.decode.glue_pass2)
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, scoring):
                for capacity in capacities:
                    variants = (
                        (("prefill", True, False), ("terminal_prefill", False, True))
                        if kind == "prefill" and capacity in terminal_capacities
                        else ((kind, False, True),)
                    )
                    for graph_kind, encoder_only, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = Metadata.allocate(
                            capacity, rows, blocks, device, steering=has_steering, request_slots=True,
                        )
                        storage = prefill_storage if mode == "prefill" else decoder_storage
                        if graph_kind == "scored_prefill":
                            storage = scored_storage
                        scratch[name] = storage.rows(capacity, rows)
                        if sm89:
                            graph_runtime, graph_suffix_runtime = _prefill_graph_collectives(
                                mode,
                                capacity,
                                collective=collective,
                                prefill_collective=prefill_collective,
                                world_size=shard.world_size,
                                sm89=sm89,
                                spans_hosts=coordinator is not None and coordinator.spans_hosts,
                                stream_overlap=config.stream_overlap,
                            )
                        else:
                            from b12x.comm import pcie
                            cap_pad_bytes = ((capacity + shard.world_size - 1) // shard.world_size * shard.world_size) * 5120 * 2
                            use_prefill_collective = (
                                prefill_collective is not None
                                and mode == "prefill"
                                and (
                                    (
                                        capacity >= 512
                                        if prefill_ar_capable
                                        else (
                                            (capacity >= 768 and capacity % (2 * shard.world_size * 128) == 0)
                                            or (
                                                prefill_half_slot_ar
                                                and capacity >= 512
                                                and cap_pad_bytes <= prefill_ar_max_bytes
                                            )
                                        )
                                    )
                                    and (
                                        not isinstance(prefill_collective, pcie.DmaAllReduce)
                                        or _prefill_uses_dma(capacity, shard.world_size, stream_overlap=config.stream_overlap)
                                    )
                                )
                            )
                            graph_runtime = prefill_collective if use_prefill_collective else collective
                            graph_suffix_runtime = collective if use_prefill_collective else None
                        decoder = decoder_factory(mode_weights, tables, scratch[name], metadata[name], pool,
                            mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            runtime=graph_runtime,
                            suffix_runtime=graph_suffix_runtime,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator, session=session, name=name, workspace=arena,
                            encoder_only=encoder_only,
                            lookahead_inputs=lookahead_inputs if graph_kind == "prefill" else None)
                        batch = PreparedBatch(inputs, requests, metadata[name], mode=mode, shard=shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill if vision_state is not None and mode == "prefill" else None,
                            fuse_decode_prologue=(
                                (mode == "decode")
                                if policy is None
                                else bool(policy.decode.fuse_decode_prologue)
                            ),
                            page_tokens=page_tokens,
                            )
                        if glue_pass2:
                            batch.functional_validation = True
                        ctx_factory = (
                            (PreparedDFly2Context if graph_kind == "scored_prefill" else _CONTEXT_DFLY2)
                            if config.is_dfly2 else
                            (scored_context_factory if graph_kind == "scored_prefill" else context_factory)
                        )
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=ctx_factory,
                            sample=sample)
                        if getattr(decoder, "is_asym_row_shard", False):
                            forward.compilation_variant = f"{forward.compilation_variant}.rank{shard.rank}"
                        fields = (*forward_inputs, "vision_token_indices", "vision_feature_slot") if mode == "prefill" and vision_state is not None else forward_inputs
                        if graph_kind == "prefill" and lookahead_inputs is not None:
                            fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields,
                            enabled=enabled, encoder_only=encoder_only)
            if examples_pools:
                _flush_examples_declaration_pools(
                    examples, examples_pools, next_pool_factory=_new_examples_pool
                )
                release_unused()
                torch.cuda.empty_cache()
            packed_meta_ctx = _new_examples_pool() if (packed_shapes and examples_flush > 0) else contextlib.nullcontext()
            for batch_rows, req_tokens, packed_tokens in packed_shapes:
                name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                with packed_meta_ctx:
                    metadata[name] = Metadata.allocate(
                        packed_tokens, batch_rows, blocks, device, max_query_tokens=req_tokens,
                        steering=has_steering, request_slots=True,
                    )
                scratch[name] = prefill_storage.rows(packed_tokens, batch_rows)
                from b12x.comm import pcie
                packed_pad_bytes = ((packed_tokens + shard.world_size - 1) // shard.world_size * shard.world_size) * 5120 * 2
                use_packed_prefill_collective = (
                    prefill_collective is not None
                    and (
                        prefill_ar_capable
                        or (prefill_half_slot_ar and packed_pad_bytes <= prefill_ar_max_bytes)
                    )
                    and packed_tokens >= 512
                    and (
                        not isinstance(prefill_collective, pcie.DmaAllReduce)
                        or _prefill_uses_dma(packed_tokens, shard.world_size, stream_overlap=config.stream_overlap)
                    )
                )
                decoder = decoder_factory(
                    mode_weights, tables, scratch[name], metadata[name], pool,
                    mode="prefill",
                    scoring=None,
                    runtime=prefill_collective if use_packed_prefill_collective else collective,
                    suffix_runtime=collective if use_packed_prefill_collective else None,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, workspace=arena,
                    encoder_only=False,
                    lookahead_inputs=None,
                    vision=None,
                )
                batch = PreparedBatch(
                    inputs, requests, metadata[name], mode="prefill", shard=shard, pool=pool,
                    input_vocabulary=None,
                    validate_prefill=None,
                    page_tokens=page_tokens,
                )
                if glue_pass2:
                    batch.functional_validation = True
                ctx_factory = _CONTEXT_DFLY2 if config.is_dfly2 else context_factory
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=collective,
                    coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                    context_factory=ctx_factory,
                    sample=True,
                )
                add(
                    name, forward, "terminal_prefill", batch_rows, req_tokens,
                    forward_inputs, enabled=enabled, packed_tokens=packed_tokens,
                )
        examples_released = False
        if examples_pools:
            _flush_examples_declaration_pools(examples, examples_pools)
            examples_released = True
            release_unused()
            torch.cuda.empty_cache()
        confidence = _prepare_speculation_catalog(config, speculation, add=add, buffers=buffers,
            forward_inputs=forward_inputs,
            host_allocate=core_storage.host_allocate, device=device)
        if is_hs_coordinator:
            from .afd import DEEPSEEK41_DECODER_START, verify_hub_spoke_graph_names

            coord_moe_names = [
                g_name
                for g_name, g_sig in signatures.items()
                if g_sig.kind not in ("vision", "resume", "init", "restore", "snapshot")
            ]
            expected_schedule = _build_hub_spoke_schedule_for_config(
                config,
                num_layers=int(weights.config.layers),
                decoder_start=(
                    int(weights.config.decoder_start)
                    if weights.config.decoder_start is not None
                    else DEEPSEEK41_DECODER_START
                ),
                has_terminal_op=has_terminal_op,
                packed_shapes=packed_shapes,
                scoring_enabled=bool(scoring),
            )
            verify_hub_spoke_graph_names(coord_moe_names, [e.name for e in expected_schedule])
            hs_remote_names = tuple(e.name for e in expected_schedule)
        else:
            hs_remote_names = ()
        if vision_state is not None:
            stage_vision = bool(policy is not None and policy.memory.vision_stage)
            if stage_vision and not vision_host_parked(weights.vision, core_storage.host_regions):
                if progress is not None:
                    progress("policy.memory.vision_stage ignored: vision tower is resident")
                stage_vision = False
            use_shared_vision_slab = bool(policy is not None and policy.memory.shared_vision_slab)
            if deferred_vision_pool is None and split_count > 1 and not use_shared_vision_slab:
                vision_scratch_pool = core_storage.scratch_pool()
            # Shared slabs exclude scratch views from the donors for staged weight examples.
            vision_max = _allocate_vision_scratch(
                device, deferred_vision_pool or vision_scratch_pool,
                shared_slab=(use_shared_vision_slab or tight_tp3_resident
                             or (stage_vision and deferred_vision_pool is not None)),
            )
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                vision_storage[capacity] = vision_max.rows(capacity)
                encoder = PreparedVision(weights.vision, vision_storage[capacity], vision_inputs,
                    session=session, workspace=arena, name=name,
                    stage_weights=stage_vision,
                    kernel_copy=(policy is not None and policy.memory.vision_stage_copy == "kernel"),
                    examples=examples)
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        resume_inputs = (
            *row_inputs,
            *(("steering_scales",) if has_steering else ()),
            *(LORA_INPUT_NAMES if lora_overlay is not None else ()),
            *(STEER_INPUT_NAMES if (dynamic_steering is not None and dynamic_steering.steer_profiles is not None) else ()),
            *(ROUTER_BIAS_INPUT_NAMES if router_bias is not None else ()),
            "sampling_grammar_mask",
        )
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                resume_act_mode = (
                    "auto" if (not isinstance(mode_weights.head, torch.Tensor) and sm89) else "a16"
                )
                use_obs_resume = lexotomy is not None or observatory is not None
                resume_cls = _ObservatoryResume if use_obs_resume else PreparedResume
                resume_extra = (
                    {"lexotomy": lexotomy, "observatory": observatory}
                    if use_obs_resume
                    else {}
                )
                forward = resume_cls(mode_weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, activation_mode=resume_act_mode,
                    logits_dtype=torch.float32, workspace=arena, **resume_extra)
                add(name, forward, "resume", capacity, 1, resume_inputs, enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled,
                        page_tokens=page_tokens)
                    if global_kv_index_state is not None and mode in ("init", "restore"):
                        forward = _MaintenanceWithGlobalKVReset(
                            forward,
                            global_kv_index_state,
                            admission_buffers=admission,
                            commands=commands,
                            inputs=inputs,
                            capacity=capacity,
                        )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)
    h24_split_arrive = None
    try:
        from b12x.attention._shared.mla.h24_decode import shared_split_arrive as _h24_split_arrive
    except ImportError:
        _h24_split_arrive = None
    if _h24_split_arrive is not None and device.type == "cuda":
        h24_split_arrive = _h24_split_arrive(device)
    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        progress(f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
                 f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
                 f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free, "
                 f"{device_memory_info(device)[0] >> 20} MiB available")
        progress(f"Graph operand allocation by operation: {catalog_bytes}")

    def release_dynamic_regions():
        if not (tight_tp3_resident and policy.memory.unmap_dynamic_during_compile and config.compile_decoder):
            return
        torch.cuda.synchronize(device)
        _release_dynamic_regions(core_storage, unbacked_dynamic)

    # Capture and tuning borrow rank storage before PreparedModel owns it.
    backing = (core_storage, tiered, feature_pool, pool, session, arena, forwards, buffers)

    def materialize():
        with guard_cuda_backing(*backing):
            if unbacked_dynamic:
                _restore_dynamic_regions(unbacked_dynamic)
            if feature_pool is not None:
                feature_pool.materialize()
            if vision_scratch_pool is not None and vision_scratch_pool.pool is not None:
                vision_scratch_pool.materialize()
            for _sp in (*prefill_scratch_pools, *scored_scratch_pools, *examples_pools):
                if _sp is not None and _sp.pool is not None:
                    _sp.materialize()
            pool.clear_for_preparation()
            if global_kv_index_state is not None:
                global_kv_index_state.reset()

    def _create_capture_stream():
        return _create_dedicated_capture_stream(device)

    graphs = {}
    repack_tuning_graphs = None
    stream = None
    try:
        if feature_pool is not None:
            torch.cuda.synchronize(device)
            feature_pool.release_backing()
        if examples_pools and not examples_released:
            for _ep in examples_pools:
                if _ep.pool is not None and not _ep.unbacked:
                    _ep.release_backing()
            release_unused()
            torch.cuda.empty_cache()
        if session.fused_mhc is not None:
            session.fused_mhc.validate()

        is_trellismx = _is_resident_trellismx(tmx_source, config.tiered_moe_offload)
        growth_scope = _tuning_growth_scope(
            device, is_exl3=getattr(weights.config, "is_exl3", False), world_size=shard.world_size,
            is_trellismx=is_trellismx,
            tight_tp3_resident=bool(decoder_scratch_pools),
            tuning_growth_mib=policy.memory.tuning_growth_mib if tight_tp3_resident else None,
        )
        if tight_tp3_resident and policy.memory.compiler_worker_device_bytes is not None:
            compile_scope = worker_device_bytes_override(int(policy.memory.compiler_worker_device_bytes))
        else:
            compile_scope = _compile_worker_scope(
                device, is_exl3=getattr(weights.config, "is_exl3", False), world_size=shard.world_size,
                is_trellismx=is_trellismx,
            )
        with _defer_declaration_scratch(device, decoder_scratch_pools, deferred_vision_pool):
            with (
                growth_scope,
                phase(progress, "Prepare and tune kernels") as stage,
                core_storage.transient(),
            ):
                tuning = session.tune(
                    show_progress=progress is not None and rank == 0,
                    console=stage.console,
                )
            stream = (
                _create_capture_stream()
                if session.fused_mhc is None
                else session.fused_mhc.prepare(device, _create_capture_stream)
            )
            graph_pool = core_storage.graph_pool.id
            if speculation is not None:
                speculation.release_examples()
            metadata.clear()
            scratch.clear()
            examples.clear()
            vision_max = vision_storage = None
            prefill_storage = decoder_storage = scored_storage = storage = decoder = batch = None
            _release_preparation_session_owners(session, tight_tp3_resident=tight_tp3_resident)
            arena.release_preparation()
            _release_core_storage_preparation_caches(
                core_storage, device, tight_tp3_resident=tight_tp3_resident
            )
            release_unused()
            import gc as _gc

            _gc.collect()
            _clear_ws = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if callable(_clear_ws):
                _clear_ws()
            torch.cuda.empty_cache()
        if retire_declaration_pools is not None:
            retire_declaration_pools(examples)
        for _sp in (*prefill_scratch_pools, *scored_scratch_pools, *examples_pools, vision_scratch_pool):
            if _sp is not None and _sp.pool is not None:
                _sp.retire(discard_unbacked=True)
        release_dynamic_regions()
        _gc.collect()
        torch.cuda.empty_cache()
        if core_storage is not None and hasattr(core_storage, "seal_low_window"):
            core_storage.seal_low_window()
        _register_cublas_auxiliary_streams(session, device, policy=policy)
        _before_run = None
        if tight_tp3_resident or dcp_context is not None:
            def _before_run(_name):
                if dcp_context is not None:
                    dcp_context.reset_slots()
                if tight_tp3_resident:
                    torch.cuda.empty_cache()
                    if (torch.cuda.mem_get_info(device)[0] >> 20) < 768:
                        _gc.collect()
                        torch.cuda.empty_cache()
        capture_collectives = _capture_collective_target(
            collective,
            prefill_collective,
            hs_transport if callable(getattr(hs_transport, "capture", None)) else None,
            *(dcp_context.capture_collectives() if dcp_context is not None else ()),
        )
        from hyperflare_recipes.components.pdl_compile import pdl_compile_options

        with compile_scope:
            if is_hs_coordinator and hs_transport is not None:
                remote_set = set(hs_remote_names)
                missing_remote = [n for n in hs_remote_names if n not in forwards]
                if missing_remote:
                    raise RuntimeError(
                        f"coordinator missing hub-spoke remote graphs: {missing_remote}"
                    )
                local_names = tuple(n for n in forwards if n not in remote_set)
                graphs, compiled = {}, {}
                if local_names:
                    local_graphs, local_compiled = capture_forwards(
                        {n: forwards[n] for n in local_names},
                        {n: signatures[n] for n in local_names},
                        session=session,
                        device=device,
                        stream=stream,
                        pool=graph_pool,
                        collective=None,
                        coordinator=None,
                        compile_decoder=config.compile_decoder,
                        progress=progress,
                        cache_root=config.kernel_cache,
                        retain_graphs=config.retain_graphs,
                        materialize=materialize,
                        warmup_storage=core_storage,
                        before_run=_before_run,
                        compile_options=pdl_compile_options(device),
                        compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision"),
                    )
                    graphs.update(local_graphs)
                    compiled.update(local_compiled)
                if group is not None:
                    torch.distributed.barrier(group=group)
                remote_graphs, remote_compiled = capture_forwards(
                    {n: forwards[n] for n in hs_remote_names},
                    {n: signatures[n] for n in hs_remote_names},
                    session=session,
                    device=device,
                    stream=stream,
                    pool=graph_pool,
                    collective=capture_collectives,
                    coordinator=coordinator,
                    compile_decoder=False,
                    progress=progress,
                    cache_root=config.kernel_cache,
                    retain_graphs=config.retain_graphs,
                    materialize=None if local_names else materialize,
                    warmup_storage=core_storage,
                    before_run=_before_run,
                    compile_options=pdl_compile_options(device),
                    compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision"),
                )
                graphs.update(remote_graphs)
                compiled.update(remote_compiled)
            else:
                graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
                    pool=graph_pool, collective=capture_collectives, coordinator=coordinator, compile_decoder=config.compile_decoder,
                    progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
                    materialize=materialize, warmup_storage=core_storage, before_run=_before_run,
                    compile_options=pdl_compile_options(device),
                    compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision"))
        if core_storage is not None and config.stream_overlap and config.retain_graphs:
            for g_name, graph in graphs.items():
                if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
                    sig = signatures.get(g_name)
                    kind = None if sig is None else getattr(sig, "kind", None)
                    set_graph_instantiation_flags(graph, _graph_instantiation_flags_for_kind(kind))
        repack_tuning_graphs = None
        repack_tuned_bindings = None
        repack_scratch = None
        repack_needed = None
        repack_resources = ()
        if getattr(tiered, "uses_canonical_w4a8_atoms", False) and not config.tiered_moe_offload.enabled:
            repack_tuning_graphs, repack_tuned_bindings, repack_buffers, repack_scratch = _capture_w4a8_resident_repack(
                weights.layers,
                hidden_size=5120,
                intermediate_size=2304 // shard.world_size,
                device=device,
                stream=stream,
                graph_pool=graph_pool,
                core_storage=core_storage,
                serving_graph_names=tuple(graphs.keys()),
                chunk_experts=_w4a8_resident_repack_chunk_experts(shard.world_size),
                kernel_cache=config.kernel_cache,
            )
            repack_needed = repack_buffers["w4a8_repack_needed"]
            buffers.update(repack_buffers)
            repack_resources = (
                *repack_buffers.values(),
                *((repack_scratch,) if repack_scratch is not None else ()),
            )
        # Offload export can launch and fence a tier initialization graph.
        with guard_cuda_backing(*backing, graphs, compiled, repack_resources):
            tiered_export = tiered.export_kwargs(
                stream=stream, graph_pool=graph_pool, core_storage=core_storage,
                serving_graph_names=tuple(graphs.keys()),
                tuning_graphs=repack_tuning_graphs,
                tuned_bindings=repack_tuned_bindings,
                repack_flag=repack_needed,
            )
    except BaseException as exc:
        primary_exc = exc
        if not cuda_work_quarantined():
            if session is not None:
                close_session_fused_routers(session)
            _close_failed_preparation(
                graphs, device=device, grammar_delivery=grammar_delivery, tiered=tiered,
                repack_tuning_graphs=repack_tuning_graphs, dcp_cleanup=_dcp_cleanup, session=session, stream=stream,
            )
        raise
    finally:
        if cuda_work_quarantined():
            quarantine_cuda_work(*backing)
            if primary_exc is None or isinstance(primary_exc, TuningComplete):
                check_cuda_work()
        else:
            try:
                with guard_cuda_backing(*backing):
                    if unbacked_dynamic:
                        _restore_dynamic_regions(unbacked_dynamic)
                    _materialize_unbacked_pools(
                        (feature_pool, vision_scratch_pool, *prefill_scratch_pools, *scored_scratch_pools, *examples_pools),
                        primary_exc=primary_exc,
                    )
            except BaseException as cleanup:
                if primary_exc is None or isinstance(primary_exc, TuningComplete):
                    raise
                primary_exc.add_note(f"scratch restoration failed: {cleanup!r}")
    return _finalize_prepared_rank_model(
        config=config,
        rank=rank,
        shard=shard,
        group=group,
        device=device,
        snapshot=snapshot,
        metadata_path=metadata_path,
        session=session,
        pool=pool,
        graphs=graphs,
        compiled=compiled,
        tiered_export=tiered_export,
        repack_resources=repack_resources,
        repack_scratch=repack_scratch,
        buffers=buffers,
        signatures=signatures,
        forwards=forwards,
        requests=requests,
        identity=identity,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        vision_state=vision_state,
        vision_inputs=vision_inputs,
        vision_prefill=vision_prefill,
        feature_pool=feature_pool,
        extra_host_regions=extra_host_regions,
        tables=tables,
        has_steering=has_steering,
        weights=weights,
        catalog_bytes=catalog_bytes,
        use_vp_sampling=use_vp_sampling,
        layout=layout,
        bytes_per_page=bytes_per_page,
        completion=completion,
        arena=arena,
        tuning=tuning,
        scoring=scoring,
        policy=policy,
        admission=admission,
        commands=commands,
        inputs=inputs,
        collective=collective,
        prefill_collective=prefill_collective,
        vocabulary_collective=vocabulary_collective,
        draft_vocabulary_collective=draft_vocabulary_collective,
        result_collective=result_collective,
        sampling_collective=sampling_collective,
        logprob_collective=logprob_collective,
        kv_collective=kv_collective,
        context_collective=context_collective,
        global_kv_sync_collective=global_kv_sync_collective,
        embedding_collective=embedding_collective,
        small_peer_slab=small_peer_slab,
        coordinator=coordinator,
        speculation=speculation,
        confidence=confidence,
        grammar_delivery=grammar_delivery,
        h24_split_arrive=h24_split_arrive,
        packed_shapes=packed_shapes,
        stream=stream,
        graph_pool=graph_pool,
        tiered=tiered,
        global_kv_tap_sha256=global_kv_tap_sha256,
        global_kv_index_state=global_kv_index_state,
        l2_prefetch_guard=l2_prefetch_guard,
        page_tokens=page_tokens,
        dcp_context=dcp_context,
        dcp_subgroup_closer=dcp_subgroup_closer,
        verification_sampling_collectives=tuple(verification_sampling_collectives.values()),
        load_engram_full=load_engram_full,
        sharded_embedding=sharded_embedding,
        shared_mxfp8_head=shared_mxfp8_head,
        lora_overlay=lora_overlay,
        dynamic_steering=dynamic_steering,
        lexotomy=lexotomy,
        observatory=observatory,
        router_bias=router_bias,
        untrusted_spans=untrusted_spans,
        cuda_backing=backing,
        hub_spoke_topology=hub_spoke_topology,
        remote_moe_transport=hs_transport,
        owned_remote_moe_transport=owned_remote_moe_transport,
        dcp_cleanup=_dcp_cleanup,
    )


def _finalize_prepared_rank_model(
    *,
    config,
    rank,
    shard,
    group,
    device,
    snapshot,
    metadata_path,
    session,
    pool,
    graphs,
    compiled,
    tiered_export,
    repack_resources,
    repack_scratch,
    buffers,
    signatures,
    forwards,
    requests,
    identity,
    pages,
    state_rows,
    snapshots,
    vision_state,
    vision_inputs,
    vision_prefill,
    feature_pool,
    extra_host_regions,
    tables,
    has_steering,
    weights,
    catalog_bytes,
    use_vp_sampling,
    layout,
    bytes_per_page,
    completion,
    arena,
    tuning,
    scoring,
    policy,
    admission,
    commands,
    inputs,
    collective,
    prefill_collective,
    vocabulary_collective,
    draft_vocabulary_collective,
    result_collective,
    sampling_collective,
    logprob_collective,
    kv_collective,
    context_collective,
    embedding_collective=None,
    small_peer_slab,
    coordinator,
    speculation,
    confidence,
    grammar_delivery,
    h24_split_arrive,
    packed_shapes,
    stream,
    graph_pool,
    tiered,
    global_kv_tap_sha256: str | None = None,
    global_kv_index_state=None,
    global_kv_sync_collective=None,
    l2_prefetch_guard=None,
    page_tokens: int = PAGE_TOKENS,
    dcp_context=None,
    dcp_subgroup_closer=None,
    verification_sampling_collectives=(),
    load_engram_full: bool = False,
    sharded_embedding: bool = False,
    shared_mxfp8_head: bool = False,
    lora_overlay=None,
    dynamic_steering=None,
    lexotomy=None,
    observatory=None,
    router_bias=None,
    untrusted_spans=None,
    cuda_backing=None,
    hub_spoke_topology=None,
    remote_moe_transport=None,
    owned_remote_moe_transport=None,
    dcp_cleanup=None,
):
    if cuda_backing is not None:
        with guard_cuda_backing(*cuda_backing, graphs, compiled, tiered_export, repack_resources):
            session.freeze()
            pool.clear_for_preparation()
            if global_kv_index_state is not None:
                global_kv_index_state.reset()
            torch.cuda.synchronize(device)
    else:
        session.freeze()
        pool.clear_for_preparation()
        if global_kv_index_state is not None:
            global_kv_index_state.reset()
        torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)
    free, total = device_memory_info(device)
    assets = {"tokenizer": verified_file_asset(metadata_path / "tokenizer.json")}
    buffers["request_pending_token"] = requests.pending_token
    is_sm89_final = bool(getattr(config, "is_sm89", False)) or (
        (8, 9) in (config.preparation_capabilities or ()) and len(config.devices) == 8
    )
    if _vision_is_mandatory(config, sm89=is_sm89_final) and (
        vision_state is None or not any(sig.kind == "vision" for sig in signatures.values())
    ):
        raise RuntimeError(
            "Mandatory MoonViT vision graph contract is missing from prepared serving deployment"
        )
    server_config = {"identity": identity, "model_id": snapshot.name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": page_tokens,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool,
            image_slots=config.image_concurrency if vision_state is not None else 0,
            page_tokens=page_tokens, draft_lag=0 if config.dspark else None,
            embedding_tables=range(len(tables.sources)),
            steering=has_steering,
            copy_drafting=getattr(config, "copy_drafting", False),
            dcp_degree=getattr(config, "dcp_degree", 1),
            lora_slots=getattr(config, "lora_slots", 0),
            steering_profiles=getattr(config, "effective_steering_profiles", 0),
            router_bias_profiles=getattr(config, "router_bias_profiles", 0))}
    tap_enabled = (
        getattr(config, "global_kv_tap_checkpoint", None) is not None
        and config.dspark
        and not config.is_dfly2
    )
    tap_report_fields: dict[str, object] = {}
    if tap_enabled:
        resolved_tap_sha = (
            global_kv_tap_sha256
            if global_kv_tap_sha256 is not None
            else getattr(getattr(weights, "draft", None), "global_kv_tap_sha256", None)
        )
        tap_weights = getattr(getattr(weights, "draft", None), "global_kv_tap", None)
        if not isinstance(resolved_tap_sha, str) or not resolved_tap_sha or tap_weights is None:
            raise RuntimeError(
                "GlobalKVTap preparation finalized without verified checkpoint digest and tap weights"
            )
        tap_report_fields = {
            "global_kv_tap_sha256": resolved_tap_sha,
            "global_kv_tap": {
                "kv_source_layer": int(tap_weights.kv_source_layer),
                "index_source_layer": int(tap_weights.index_source_layer),
                "k_sel": int(tap_weights.k_sel),
                "num_heads": int(tap_weights.num_heads),
                "head_dim": int(tap_weights.head_dim),
                "q_rank": int(tap_weights.q_rank),
                "o_rank": int(tap_weights.o_rank),
                "parameter_count": int(tap_weights.parameter_count),
            },
        }
    mapped_host_bytes = (
        (weights.embedding_host_region.nbytes if getattr(weights, "embedding_host_region", None) is not None else 0)
        + (weights.vision_host_region.nbytes if getattr(weights, "vision_host_region", None) is not None else 0)
        + sum(r.nbytes for r in extra_host_regions if hasattr(r, "nbytes"))
    )
    memory = {"rank": rank, "world_size": shard.world_size, "device": config.devices[rank],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights.allocated_bytes, "mapped_host_bytes": mapped_host_bytes,
        "host_vision_weights": getattr(weights, "vision_host_region", None) is not None,
        "expert_scale_compression": config.expert_scale_compression,
        "mla_compute_mode": config.mla_compute_mode,
        "row_shard_prefill": config.row_shard_prefill,
        "row_shard_attention": config.row_shard_attention,
        "engram_full_projection": load_engram_full,
        "sharded_embedding": sharded_embedding,
        "packed_prefill": config.packed_prefill,
        "packed_prefill_shapes": packed_shapes,
        "copy_drafting": getattr(config, "copy_drafting", False),
        "copy_draft_widths": getattr(config, "copy_draft_widths", ()),
        **tap_report_fields,
        "speculative_method": config.speculative_method,
        "draft_body_quantization": config.draft_body_quantization,
        "shared_mxfp8_head": shared_mxfp8_head,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": use_vp_sampling,
        "target_logits_dtype": "float32",
        "draft_logits_dtype": "bfloat16" if config.dspark else None,
        "offloaded_bytes": sum(tables.partition(ordinal, shard.rank).rows * 264
                               for ordinal in range(len(tables.sources))),
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": page_tokens,
        **({"dcp_degree": getattr(config, "dcp_degree", 1)} if getattr(config, "dcp_degree", 1) > 1 else {}),
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "indexer_query_rows": INDEXER_QUERY_ROWS,
        "hierarchical_indexer_query_rows": HIERARCHICAL_INDEXER_QUERY_ROWS,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder,
        "tp3_policy": None if policy is None else policy.to_metadata()}
    if scoring is not None:
        memory.update(scoring.memory_report())
    if (
        dynamic_steering is not None
        or lexotomy is not None
        or lora_overlay is not None
        or observatory is not None
        or router_bias is not None
        or untrusted_spans is not None
    ):
        if dynamic_steering is not None or lexotomy is not None:
            memory["dynamic_overlays"] = True
            if dynamic_steering is not None and dynamic_steering.num_profiles > 1:
                memory["steering_profiles"] = dynamic_steering.num_profiles
        if router_bias is not None:
            memory["router_bias_profiles"] = router_bias.num_profiles
            memory["router_bias_bytes"] = router_bias.nbytes
        if untrusted_spans is not None:
            memory["untrusted_spans_bytes"] = untrusted_spans.nbytes
        if observatory is not None:
            memory["observatory"] = True
            memory["observatory_bytes"] = observatory.nbytes
        memory["dynamic_overlay_bytes"] = (
            (0 if dynamic_steering is None else dynamic_steering.nbytes)
            + (0 if lexotomy is None else lexotomy.nbytes)
            + (0 if lora_overlay is None else lora_overlay.nbytes)
            + (0 if observatory is None else observatory.nbytes)
            + (0 if router_bias is None else router_bias.nbytes)
            + (0 if untrusted_spans is None else untrusted_spans.nbytes)
        )
        if lora_overlay is not None:
            memory["lora_overlay"] = {
                "slots": lora_overlay.config.slots,
                "max_rank": lora_overlay.config.max_rank,
                "layer_start": lora_overlay.config.layer_start,
                "layer_end": lora_overlay.config.layer_end,
                "nbytes": lora_overlay.nbytes,
            }
    memory["draft_prefix_selection"] = config.draft_prefix_selection
    if config.dspark:
        copy_widths = (
            tuple(getattr(config, "copy_draft_widths", ()) or ())
            if getattr(config, "copy_drafting", False)
            else ()
        )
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
        memory.update(speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(config.packed_speculative_shapes))
    from hyperflare_recipes.components.mxfp4_indexer import dsa_merge_state_zero_ranges

    disposable = [tables.buffers()]
    if repack_scratch is not None:
        disposable.append(repack_scratch)
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        while hasattr(forward, "forward"):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
    weight_components = ("embedding", "norm", "head", "vision", "draft")
    if getattr(weights, "steering", None) is not None:
        weight_components += ("steering",)
    if weights.replicated_attention is not None:
        weight_components += ("replicated_attention",)
    if l2_prefetch_guard is not None:
        l2_prefetch_closer = l2_prefetch_guard.build_closer()
    else:
        l2_prefetch_closer = L2PrefetchCloser(
            session=session,
            resources=collect_l2_prefetch_resources(forwards, speculation, weights),
        )
    router_closer = FusedRouterCloser(
        session=session,
        resources=collect_fused_router_resources(forwards, compiled, speculation),
    )
    model = PreparedModel(rebuild_weights=declare_weights(weights, components=weight_components), device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        **tiered_export,
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges(disposable), *completion.zero_ranges(),
                           *dsa_merge_state_zero_ranges(device),
                           *(storage_ranges((h24_split_arrive,)) if h24_split_arrive is not None else ()),
                           *tiered.zero_ranges()),
        export_events=tables.events(),
        grammar_delivery=grammar_delivery,
        embedding_catalog=tables.resident_catalog(),
        core_data=tables if rank == 0 else None,
        resources=(l2_prefetch_closer, router_closer, scoring, weights, tables, pool, requests, inputs, admission, commands, forwards,
            compiled, stream, graph_pool, session, h24_split_arrive,
            collective, prefill_collective, vocabulary_collective, draft_vocabulary_collective, result_collective, sampling_collective, logprob_collective, kv_collective, context_collective, global_kv_sync_collective, embedding_collective, small_peer_slab,
            *(dcp_context.close_resources() if dcp_context is not None else ()),
            dcp_subgroup_closer,
            owned_remote_moe_transport,
            coordinator, speculation, confidence,
            *verification_sampling_collectives,
            vision_state, vision_inputs, vision_prefill, feature_pool, tuple(extra_host_regions), global_kv_index_state,
            lora_overlay, dynamic_steering, lexotomy, observatory, router_bias, untrusted_spans, *repack_resources, *tiered.resources()),
        close_resources=tuple(dict.fromkeys(c for c in
            (l2_prefetch_closer, router_closer, scoring, sampling_collective, logprob_collective, *verification_sampling_collectives, result_collective, prefill_collective, kv_collective, context_collective, global_kv_sync_collective, embedding_collective, vocabulary_collective, draft_vocabulary_collective, collective,
             *(dcp_context.close_resources() if dcp_context is not None else ()),
             small_peer_slab, dcp_subgroup_closer, owned_remote_moe_transport,
             getattr(weights, "embedding_host_region", None), getattr(weights, "vision_host_region", None), *tiered.close_resources()) if c is not None)))
    if owned_remote_moe_transport is not None and dcp_cleanup is not None:
        while owned_remote_moe_transport in dcp_cleanup:
            dcp_cleanup.remove(owned_remote_moe_transport)
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    if rank == 0 and policy is not None:
        model.package_sidecars = {"tp3-policy.json": policy.to_metadata()}
    if hub_spoke_topology is not None:
        from .afd import RANK_ROLE_COORDINATOR, extract_roce_descriptor

        coord_arch_fallback = (
            getattr(config.parameters, "hub_spoke_coordinator_arch", None) or (12, 0)
        )
        _attach_hub_spoke_metadata(
            model,
            server_config,
            memory,
            topology=hub_spoke_topology,
            role=RANK_ROLE_COORDINATOR,
            architecture=_resolve_arch_pair(device, coord_arch_fallback),
            roce_desc=extract_roce_descriptor(remote_moe_transport),
            export_id=snapshot.name,
        )
    return model


def _close_failed_preparation(
    graphs, *, device, grammar_delivery, tiered, repack_tuning_graphs=None, dcp_cleanup=None, session=None, stream=None,
):
    if repack_tuning_graphs:
        graphs = (*graphs.values(), *(tuner.graph for tuner in repack_tuning_graphs.values()))
    # The outer rank handler may close only the DCP owners left in its list.
    reset_failed_preparation_graphs(
        graphs, device=device, owners=(grammar_delivery, tiered, session, stream), outer_cleanup=dcp_cleanup,
    )
    if grammar_delivery is not None:
        grammar_delivery.close()
    tiered.close()
