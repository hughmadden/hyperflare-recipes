# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared expert routing and packed expert execution with caller-owned storage."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
import inspect
import itertools
import threading
import weakref

import torch
from b12x.moe import fused_moe
from b12x.moe.fused_moe.workloads import TUNING_WORKLOAD_VERSION
try:
    from b12x.moe import _fused_router_topk
except Exception:
    _fused_router_topk = None
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall, get_active_sm_count

from hyperflare_recipes.fixtures import fused_moe as moe_fixtures
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import RecordedPreparationSession, declare, register_finalizer

_ASYNC_CSF_PERSISTENT_CTAS = 376
_FUSED_ROUTER_TOPK_RUNNERS: dict[int, object] = {}
_FUSED_ROUTER_TOPK_HANDLES = itertools.count(1)
_FUSED_ROUTER_TOPK_LOCK = threading.RLock()
_FUSED_ROUTER_TOPK_COND = threading.Condition(_FUSED_ROUTER_TOPK_LOCK)
_FUSED_ROUTER_TOPK_INFLIGHT: dict[int, int] = {}
_FUSED_ROUTER_TOPK_CLOSING: set[int] = set()
_SESSION_FUSED_ROUTER_HANDLES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_SESSION_FUSED_ROUTER_HANDLES_STRONG: dict[int, tuple[object, set[int]]] = {}


def _session_fused_router_handles_locked(session, *, create: bool):
    """Return the mutable handle set owned by ``session`` while holding the router lock."""
    try:
        handles = _SESSION_FUSED_ROUTER_HANDLES.get(session)
        if handles is None:
            if not create:
                return None
            handles = set()
            _SESSION_FUSED_ROUTER_HANDLES[session] = handles
        return handles
    except TypeError:
        pass
    key = id(session)
    entry = _SESSION_FUSED_ROUTER_HANDLES_STRONG.get(key)
    if entry is None or entry[0] is not session:
        if not create:
            return None
        handles = set()
        _SESSION_FUSED_ROUTER_HANDLES_STRONG[key] = (session, handles)
        return handles
    return entry[1]


def _register_session_fused_router_handle_locked(session, handle: int) -> None:
    handles = _session_fused_router_handles_locked(session, create=True)
    handles.add(int(handle))


def _unregister_session_fused_router_handle_locked(session, handle: int) -> None:
    handles = _session_fused_router_handles_locked(session, create=False)
    if handles is not None:
        handles.discard(int(handle))
        if not handles:
            try:
                _SESSION_FUSED_ROUTER_HANDLES.pop(session, None)
            except TypeError:
                pass
            key = id(session)
            entry = _SESSION_FUSED_ROUTER_HANDLES_STRONG.get(key)
            if entry is not None and entry[0] is session and not entry[1]:
                _SESSION_FUSED_ROUTER_HANDLES_STRONG.pop(key, None)


def _remove_fused_router_handle_from_sessions_locked(handle: int) -> None:
    handle = int(handle)
    empty_weak = []
    for session, handles in list(_SESSION_FUSED_ROUTER_HANDLES.items()):
        handles.discard(handle)
        if not handles:
            empty_weak.append(session)
    for session in empty_weak:
        _SESSION_FUSED_ROUTER_HANDLES.pop(session, None)
    empty_strong = []
    for key, (session, handles) in list(_SESSION_FUSED_ROUTER_HANDLES_STRONG.items()):
        handles.discard(handle)
        if not handles:
            empty_strong.append(key)
    for key in empty_strong:
        _SESSION_FUSED_ROUTER_HANDLES_STRONG.pop(key, None)


def _close_fused_router_handle(handle: int) -> None:
    """Deregister one runner handle after all in-flight invocations complete."""
    handle = int(handle)
    with _FUSED_ROUTER_TOPK_COND:
        _FUSED_ROUTER_TOPK_CLOSING.add(handle)
        try:
            while _FUSED_ROUTER_TOPK_INFLIGHT.get(handle, 0) > 0:
                _FUSED_ROUTER_TOPK_COND.wait()
        finally:
            _FUSED_ROUTER_TOPK_RUNNERS.pop(handle, None)
            _FUSED_ROUTER_TOPK_INFLIGHT.pop(handle, None)
            _FUSED_ROUTER_TOPK_CLOSING.discard(handle)
            _remove_fused_router_handle_from_sessions_locked(handle)


def supports_fused_router_topk(device, max_rows=None, hidden=None, experts=None, top_k=None) -> bool:
    """Return True only for SM120/SM121 CUDA devices within fused router geometry bounds."""
    try:
        dev = torch.device(device)
    except (TypeError, RuntimeError, ValueError):
        return False
    if dev.type != "cuda":
        return False
    try:
        cap = torch.cuda.get_device_capability(dev)
    except Exception:
        return False
    try:
        cap = (int(cap[0]), int(cap[1]))
    except (TypeError, ValueError, IndexError):
        return False
    if cap not in ((12, 0), (12, 1)):
        return False
    if max_rows is not None and not (1 <= int(max_rows) <= 32):
        return False
    if hidden is not None and (int(hidden) < 64 or int(hidden) % 64 != 0):
        return False
    if experts is not None and not (1 <= int(experts) <= 1024):
        return False
    if top_k is not None:
        if not (1 <= int(top_k) <= 32):
            return False
        if experts is not None and int(top_k) > int(experts):
            return False
    return True


@torch.library.custom_op(
    "flare::fused_router_topk",
    mutates_args=("router_logits", "selected_logits", "ids", "weights", "partials", "arrive_counter"),
)
def _fused_router_topk_op(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    router_logits: torch.Tensor,
    selected_logits: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    partials: torch.Tensor,
    arrive_counter: torch.Tensor,
    routed_scaling_factor: float,
    handle: int,
) -> None:
    handle = int(handle)
    with _FUSED_ROUTER_TOPK_COND:
        if handle in _FUSED_ROUTER_TOPK_CLOSING or handle not in _FUSED_ROUTER_TOPK_RUNNERS:
            raise RuntimeError(f"fused router top-k runner handle {handle} is not registered")
        entry = _FUSED_ROUTER_TOPK_RUNNERS[handle]
        if callable(entry):
            runner = entry
        else:
            prepared = getattr(entry, "prepared", None)
            state = None if prepared is None else getattr(prepared, "state", None)
            runner = None if state is None else getattr(state, "runner", None)
            if runner is None:
                raise RuntimeError(
                    f"fused router top-k plan handle {handle} has not been finalized"
                )
            _FUSED_ROUTER_TOPK_RUNNERS[handle] = runner
        _FUSED_ROUTER_TOPK_INFLIGHT[handle] = _FUSED_ROUTER_TOPK_INFLIGHT.get(handle, 0) + 1
    try:
        runner(
            normalized,
            weight,
            partials,
            arrive_counter,
            selected_logits,
            ids,
            weights,
            router_logits=router_logits,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            routed_scaling_factor=float(routed_scaling_factor),
        )
    finally:
        with _FUSED_ROUTER_TOPK_COND:
            remaining = _FUSED_ROUTER_TOPK_INFLIGHT.get(handle, 0) - 1
            if remaining > 0:
                _FUSED_ROUTER_TOPK_INFLIGHT[handle] = remaining
            else:
                _FUSED_ROUTER_TOPK_INFLIGHT.pop(handle, None)
            _FUSED_ROUTER_TOPK_COND.notify_all()


@_fused_router_topk_op.register_fake
def _fused_router_topk_op_fake(
    normalized,
    weight,
    correction_bias,
    image_correction_bias,
    image_mask,
    num_valid_tokens,
    router_logits,
    selected_logits,
    ids,
    weights,
    partials,
    arrive_counter,
    routed_scaling_factor,
    handle,
) -> None:
    del (
        normalized,
        weight,
        correction_bias,
        image_correction_bias,
        image_mask,
        num_valid_tokens,
        router_logits,
        selected_logits,
        ids,
        weights,
        partials,
        arrive_counter,
        routed_scaling_factor,
        handle,
    )


def _probe_csf_decode_cta_cap(decoder_obj) -> tuple[str, int] | None:
    fn = getattr(decoder_obj, "decode_all", None)
    if not callable(fn):
        return None
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    for name in ("max_ctas", "persistent_ctas", "cta_cap"):
        if name in params:
            return (name, _ASYNC_CSF_PERSISTENT_CTAS)
    return None


def _exec_async_csf_w1(
    experts,
    cta_cap_kwarg: tuple[str, int] | None,
    scale_storage: list[torch.Tensor],
) -> None:
    impl = getattr(experts, "_impl", experts)
    decoder = None if impl is None else getattr(impl, "nvfp4_csf", None)
    if decoder is None or not scale_storage:
        return
    from b12x.moe.fused_moe import resolve_scale_buffers, scale_templates

    metadata = scale_templates(experts)
    resolved = resolve_scale_buffers(experts, scale_storage)
    w1_plane = resolved[0].view(metadata.planes[0].dtype).as_strided(
        metadata.planes[0].shape, metadata.planes[0].stride
    )
    w2_plane = resolved[1].view(metadata.planes[1].dtype).as_strided(
        metadata.planes[1].shape, metadata.planes[1].stride
    )
    extra_kw = {cta_cap_kwarg[0]: cta_cap_kwarg[1]} if cta_cap_kwarg is not None else {}
    decoder.decode_all(w1_plane, w2_plane, plane_select=1, active=resolved[2], **extra_kw)


def _b12x_moe_op_supports_skip_w1_csf(op) -> bool:
    fn = getattr(op, "_init_fn", op)
    try:
        return "skip_w1_csf_decode" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _b12x_moe_op_supports_preinit(op) -> bool:
    fn = getattr(op, "_init_fn", op)
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return (
        "skip_zero_scatter" in params
        and "pre_phase2_stream" in params
        and "pre_phase2_event_slot" in params
    )


def _is_trellismx_p8_experts(experts) -> bool:
    """Return True when ``experts`` is a resident TrellisMX P8 bundle."""
    if experts is None:
        return False
    if bool(getattr(experts, "_is_trellis_p8", False)) or getattr(experts, "_trellismx_p8_runtime", None) is not None:
        return True
    try:
        from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment
    except ImportError:
        return False
    return trellismx_p8_attachment(experts) is not None


def _b12x_p8_supports_skip_zero_scatter() -> bool:
    """Feature gate for b12x TrellisMX P8 ``skip_zero_scatter`` / pre-init scatter support."""
    if bool(getattr(fused_moe, "P8_SUPPORTS_SKIP_ZERO_SCATTER", False)):
        return True
    caps_fields = getattr(fused_moe.Caps, "__dataclass_fields__", None)
    return bool(
        isinstance(caps_fields, dict)
        and "skip_zero_scatter" in caps_fields
        and _b12x_moe_op_supports_preinit(fused_moe.prepared_moe_out)
    )


def _b12x_p8_supports_reserve_sms() -> bool:
    """Feature gate for b12x TrellisMX P8 SM reservation support."""
    if bool(getattr(fused_moe, "P8_SUPPORTS_RESERVE_SMS", False)):
        return True
    caps_fields = getattr(fused_moe.Caps, "__dataclass_fields__", None)
    return isinstance(caps_fields, dict) and "reserve_sms" in caps_fields


def _p8_state_supports_skip_zero_scatter(variant, state) -> bool:
    """Return True when a prepared TrellisMX P8 state supports ``skip_zero_scatter``."""
    for obj in (variant, state):
        if obj is None:
            continue
        for attr in ("supports_skip_zero_scatter", "skip_zero_scatter"):
            val = getattr(obj, attr, None)
            if val is not None:
                return bool(val)
        cfg = getattr(obj, "config", None)
        if cfg is not None:
            for attr in ("supports_skip_zero_scatter", "skip_zero_scatter"):
                val = getattr(cfg, attr, None)
                if val is not None:
                    return bool(val)
    return _b12x_p8_supports_skip_zero_scatter()


def record_routed_expert_tensors(experts) -> None:
    """Classify b12x routed-expert weight and CSF scale payloads as numeric checkpoint data."""
    impl = getattr(experts, "_impl", experts)
    if impl is None:
        return
    for field in (
        "w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
        "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale",
    ):
        tensor = getattr(impl, field, None)
        if tensor is not None and not tensor.is_meta:
            record_numeric_tensor(tensor)
    representation = getattr(impl, "representation", None)
    if representation is not None:
        for field in (
            "w13_scale", "w2_scale", "w13_sfb", "w2_sfb",
            "w13_global_scale", "w2_global_scale", "w13_prefill_global", "w2_prefill_global",
            "micro_w13_scale", "micro_w2_scale",
            "micro_w13_global_scale", "micro_w2_global_scale", "gate_suh", "up_suh",
            "intermediate_rotations", "intermediate_sign_table",
            "intermediate_sign_patterns", "down_svh", "fc1_trellis_pair_modes",
            "fc2_trellis_pair_modes",
        ):
            tensor = getattr(representation.value, field, None)
            if tensor is not None and not tensor.is_meta:
                record_numeric_tensor(tensor)
        if getattr(representation.value, "trellis", None) is not None:
            from b12x.quantization import (
                lut_e4m3_direct_table_resident,
                lut_e4m3_value_table_resident,
            )

            device = getattr(experts, "device", None)
            if device is None:
                device = getattr(impl, "device", None)
            if device is None:
                for tensor in (
                    getattr(impl, "w1_fp4", None),
                    getattr(impl, "w2_fp4", None),
                    getattr(representation.value, "w13_scale", None),
                    getattr(representation.value, "w2_scale", None),
                ):
                    if tensor is not None:
                        device = tensor.device
                        break
            if device is not None and torch.device(device).type != "meta":
                for lut in (
                    lut_e4m3_direct_table_resident(device),
                    lut_e4m3_value_table_resident(device),
                ):
                    if lut is not None and not lut.is_meta:
                        record_numeric_tensor(lut)
    decoder = getattr(impl, "nvfp4_csf", None)
    if decoder is not None:
        for plane in (decoder.first, decoder.second):
            for tensor in (plane.fixed, plane.exceptions, plane.task_offsets, plane.value_lut):
                if tensor is not None and not tensor.is_meta:
                    record_numeric_tensor(tensor)
        if decoder.active is not None and not decoder.active.is_meta:
            record_numeric_tensor(decoder.active)
        for plane in decoder.indexed_scales or ():
            if plane.storage is not None and not plane.storage.is_meta:
                record_numeric_tensor(plane.storage)


def release_unused_csf_scale_templates(experts) -> None:
    """Release expanded CSF scale scratch for layers whose b12x MoE execution was skipped."""
    impl = getattr(experts, "_impl", experts)
    if impl is None or getattr(impl, "nvfp4_csf", None) is None:
        return
    from copy import copy
    from b12x.moe.fused_moe import release_weight_views, scale_templates

    release_weight_views(impl)
    if impl.w1_blockscale.is_meta:
        return
    metadata = scale_templates(impl)
    object.__setattr__(impl, "_csf_scale_templates", metadata)
    planes = tuple(layout.placeholder() for layout in metadata.planes)
    object.__setattr__(impl, "w1_blockscale", planes[0])
    object.__setattr__(impl, "w2_blockscale", planes[1])
    if impl.representation is not None:
        payload = copy(impl.representation.value)
        for name, index, offset, layout in metadata.aliases:
            object.__setattr__(
                payload,
                name,
                planes[index]
                .view(layout.dtype)
                .as_strided(layout.shape, layout.stride, offset // layout.dtype.itemsize),
            )
        object.__setattr__(impl, "representation", replace(impl.representation, value=payload))
    object.__setattr__(
        impl,
        "nvfp4_csf",
        replace(impl.nvfp4_csf, active=metadata.active.placeholder()),
    )


def _prepare_scale_expansion(state, *, ids, experts, workspace):
    call = moe_fixtures.scale_expansion_call(state, ids=torch.zeros_like(ids), experts=experts)
    return replace(call, owners=prime_owners(workspace, *call.owners))


@dataclass(frozen=True)
class RouterScratch:
    """Caller-owned selected logits, expert IDs, and FP32 route weights."""

    selected_logits: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, experts: int, top_k: int, buffers=None) -> RouterScratch:
        if (any(type(value) is not int or value <= 0 for value in (tokens, experts, top_k))
                or top_k > experts or experts > 1024):
            raise ValueError("router requires positive integer dimensions and top_k <= experts <= 1024")
        def zeros(dtype):
            return (torch.zeros((tokens, top_k), dtype=dtype, device=device) if buffers is None
                    else buffers.zeros((tokens, top_k), dtype))
        return cls(zeros(torch.float32), zeros(torch.int32), zeros(torch.float32).fill_(1 / top_k))

    def rows(self, tokens: int) -> RouterScratch:
        if type(tokens) is not int or not 0 < tokens <= self.ids.shape[0]:
            raise ValueError("router rows exceed scratch capacity")
        return RouterScratch(*(getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


ROUTE_PACK_BYTES = 16


@dataclass(frozen=True)
class RouteRecord:
    """One row-interleaved record of selected expert IDs and FP32 route-weight bits."""

    words: torch.Tensor

    @classmethod
    def _validate_geometry(cls, rows: int, top_k: int) -> None:
        if type(rows) is not int or type(top_k) is not int or rows <= 0 or top_k <= 0 or 8 * top_k % ROUTE_PACK_BYTES:
            raise ValueError("a route record needs positive rows and a row of whole 16-byte packs")

    @classmethod
    def allocate(cls, rows: int, top_k: int, device, *, buffers=None) -> RouteRecord:
        cls._validate_geometry(rows, top_k)
        def zeros():
            return (torch.zeros((rows, 2 * top_k), dtype=torch.int32, device=device) if buffers is None
                    else buffers.zeros((rows, 2 * top_k), torch.int32))
        return cls(zeros())

    @classmethod
    def empty(cls, rows: int, top_k: int, device) -> RouteRecord:
        cls._validate_geometry(rows, top_k)
        return cls(torch.empty((rows, 2 * top_k), dtype=torch.int32, device=device))

    @property
    def top_k(self) -> int:
        return self.words.shape[1] // 2

    @property
    def packed(self) -> torch.Tensor:
        """The records as the contiguous BF16 rows a shard gather moves."""
        return self.words.view(torch.bfloat16)

    def router_scratch(self, selected_logits: torch.Tensor) -> RouterScratch:
        """The router outputs over this record's ID and weight words."""
        return RouterScratch(selected_logits, self.words[:, :self.top_k],
                             self.words[:, self.top_k:].view(torch.float32))

    def rows(self, count: int) -> RouteRecord:
        if type(count) is not int or not 0 < count <= self.words.shape[0]:
            raise ValueError("route record rows exceed capacity")
        return RouteRecord(self.words[:count])

    def read(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """Copy the records into the contiguous route buffers a consumer reads."""
        ids.copy_(self.words[:, :self.top_k])
        weights.copy_(self.words[:, self.top_k:].view(torch.float32))

    def write(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """Copy the routes a router produced into the records a gather sends."""
        self.words[:, :self.top_k].copy_(ids)
        self.words[:, self.top_k:].view(torch.float32).copy_(weights)


class PreparedRouter:
    """Native top-k routing, FP32 weights, and descending-ID ties.

    Route weights retain the library's FP32 precision without a BF16 roundtrip.
    The fixed route plan has no opaque scratch or mutable binding.
    A prepared image mask can select an image-specific correction bias per row
    within the same routing operation.
    A device-side valid-token count excludes the padded suffix of packed input;
    those rows receive expert ID -1 and zero weights.
    """

    def __init__(self, logits: torch.Tensor, scratch: RouterScratch, *,
                 session: PreparationSession, name: str, score_func="softmax",
                 renormalize=True, routed_scaling_factor=1.0, correction_bias=None,
                 image_correction_bias=None, image_mask=None, num_valid_tokens=None):
        if logits.ndim != 2 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(1) != 1:
            raise ValueError("router logits must be BF16 or FP32 [tokens, experts] with contiguous expert columns")
        tokens, experts = logits.shape
        shape = scratch.ids.shape
        if len(shape) != 2 or shape[0] != tokens or not 0 < shape[1] <= experts <= 1024:
            raise ValueError("router output geometry must match tokens and top_k <= experts <= 1024")
        for tensor, dtype in ((scratch.selected_logits, torch.float32),
                              (scratch.ids, torch.int32), (scratch.weights, torch.float32)):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != logits.device or tensor.stride(1) != 1:
                raise ValueError("router outputs require matched shapes, native dtypes/device, and contiguous top-k columns")
        self.logits = logits
        self.scratch, self.device = scratch, logits.device
        self.dtype = logits.dtype
        self.options = {key: value for key, value in (
            ("correction_bias", correction_bias), ("image_correction_bias", image_correction_bias),
            ("image_mask", image_mask), ("num_valid_tokens", num_valid_tokens)) if value is not None}
        self.shape, self.stride = logits.shape, logits.stride()
        self.plan = fused_moe.plan_route_topk(fused_moe.RouteTopKInvocation(
            num_tokens=tokens, num_experts=experts, top_k=shape[1], logits_dtype=str(logits.dtype).removeprefix("torch."),
            score_func=score_func, renormalize=renormalize, routed_scaling_factor=routed_scaling_factor,
            has_correction_bias=correction_bias is not None,
            has_image_correction_bias=image_correction_bias is not None,
            has_image_mask=image_mask is not None,
            has_valid_tokens=num_valid_tokens is not None,
            logits_row_stride=logits.stride(0), topk_row_stride=scratch.selected_logits.stride(0),
            ids_row_stride=scratch.ids.stride(0), weights_row_stride=scratch.weights.stride(0)))
        options = dict(self.options)
        owners = (logits, scratch) if getattr(session, "prime", True) else ()
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(logits, scratch.selected_logits, scratch.ids, scratch.weights, **options),
            owners=owners)),))

    def functional(self, *, session):
        """Return route destinations allocated within the traced forward."""
        del session
        if self.scratch is not None:
            self.output_layouts = tuple((tuple(t.shape), t.stride(), t.dtype)
                                       for t in (self.scratch.selected_logits, self.scratch.ids, self.scratch.weights))
            self.dynamic_options = tuple(name for name in ("image_mask", "num_valid_tokens") if name in self.options)
            self.options = {name: value for name, value in self.options.items() if name not in self.dynamic_options}
            self.logits = self.scratch = None
        return self

    def empty_routes(self):
        return RouterScratch(*(torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                               for shape, stride, dtype in self.output_layouts))

    def runtime_options(self, *, image_mask=None, num_valid_tokens=None):
        options = dict(self.options)
        for name, value in (("image_mask", image_mask), ("num_valid_tokens", num_valid_tokens)):
            if name in self.dynamic_options:
                if value is None:
                    raise ValueError(f"functional router requires {name}")
                options[name] = value
            elif value is not None:
                raise ValueError(f"router was prepared without {name}")
        return options

    def __call__(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        if (logits.dtype != self.dtype or logits.shape != self.shape
                or logits.stride() != self.stride or logits.device != self.device):
            raise ValueError("router logits must preserve the prepared dtype, shape, strides, and device")
        scratch = self.scratch
        options = self.options
        if scratch is None:
            scratch = self.empty_routes()
            options = self.runtime_options(image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        fused_moe.route_topk(self.plan, logits, scratch.selected_logits,
                             scratch.ids, scratch.weights, **options)
        if self.scratch is None:
            return scratch


def _is_router_scratch_like(value) -> bool:
    return isinstance(value, RouterScratch) or (
        hasattr(value, "selected_logits")
        and hasattr(value, "ids")
        and hasattr(value, "weights")
        and all(
            isinstance(getattr(value, attr, None), torch.Tensor)
            for attr in ("selected_logits", "ids", "weights")
        )
    )


class PreparedFusedRouterTopK:
    """Single-launch SM121 fused BF16 router GEMV and Top-K with caller-owned outputs."""

    def __init__(
        self,
        *args,
        weight=None,
        normalized=None,
        logits=None,
        scratch=None,
        session,
        name,
        score_func="softmax",
        renormalize=True,
        routed_scaling_factor=1.0,
        correction_bias=None,
        image_correction_bias=None,
        image_mask=None,
        num_valid_tokens=None,
        max_rows=None,
        top_k=None,
    ):
        plan_name = name
        positional_tensors = []
        positional_scratch = scratch
        for item in args:
            if item is None:
                continue
            if _is_router_scratch_like(item):
                if positional_scratch is not None:
                    raise TypeError("fused router received more than one RouterScratch")
                positional_scratch = item
            elif isinstance(item, torch.Tensor):
                positional_tensors.append(item)
            else:
                raise TypeError(f"unsupported fused router positional argument {type(item).__name__}")
        float_tensors = [t for t in positional_tensors if t.dtype == torch.float32]
        other_tensors = [t for t in positional_tensors if t.dtype != torch.float32]
        if logits is None and float_tensors:
            if len(float_tensors) != 1:
                raise ValueError("fused router accepts at most one logits template tensor")
            logits = float_tensors[0]
        elif logits is not None and float_tensors:
            raise ValueError("fused router received duplicate logits tensors")
        if weight is None and normalized is None:
            if len(other_tensors) == 2:
                first, second = other_tensors
                scratch_rows = None
                if positional_scratch is not None:
                    scratch_rows = int(positional_scratch.ids.shape[0])
                if (
                    scratch_rows is not None
                    and int(first.shape[0]) == scratch_rows
                    and int(second.shape[0]) != scratch_rows
                ):
                    normalized, weight = first, second
                elif (
                    scratch_rows is not None
                    and int(second.shape[0]) == scratch_rows
                    and int(first.shape[0]) != scratch_rows
                ):
                    normalized, weight = second, first
                else:
                    normalized, weight = first, second
            elif len(other_tensors) == 1:
                weight = other_tensors[0]
            elif len(other_tensors) > 1:
                raise ValueError("fused router received too many tensor arguments")
        elif weight is None:
            if len(other_tensors) > 1:
                raise ValueError("fused router received too many tensor arguments")
            if other_tensors:
                weight = other_tensors[0]
        elif normalized is None:
            if len(other_tensors) > 1:
                raise ValueError("fused router received too many tensor arguments")
            if other_tensors:
                normalized = other_tensors[0]
        elif other_tensors:
            raise ValueError("fused router received unexpected extra tensor arguments")
        if not isinstance(weight, torch.Tensor):
            raise ValueError("fused router top-k requires a BF16 router weight tensor")
        if (
            weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
        ):
            raise ValueError("fused router weight must be contiguous BF16 [experts, hidden]")
        experts, hidden = map(int, weight.shape)
        device = weight.device
        if device.type != "cuda":
            raise ValueError("fused router top-k requires CUDA tensors")
        if positional_scratch is not None and not _is_router_scratch_like(positional_scratch):
            raise ValueError("fused router scratch must provide selected_logits, ids, and weights")
        scratch_obj = positional_scratch
        if scratch_obj is None:
            if top_k is None or type(top_k) is not int:
                raise ValueError("fused router top-k requires top_k when no RouterScratch is supplied")
            top_k_value = top_k
        else:
            scratch_ids = scratch_obj.ids
            if not isinstance(scratch_ids, torch.Tensor) or scratch_ids.ndim != 2:
                raise ValueError("fused router scratch ids must be a 2D int32 tensor")
            top_k_value = int(scratch_ids.shape[1])
            if top_k is not None and int(top_k) != top_k_value:
                raise ValueError("fused router top_k disagrees with RouterScratch")
        token_hints = []
        if normalized is not None:
            if not isinstance(normalized, torch.Tensor) or normalized.ndim != 2:
                raise ValueError("fused router normalized template must be a 2D BF16 tensor")
            if normalized.dtype != torch.bfloat16 or normalized.device != device:
                raise ValueError("fused router normalized template must be BF16 on the weight device")
            if int(normalized.shape[1]) != hidden:
                raise ValueError("fused router normalized template width disagrees with weight")
            token_hints.append(int(normalized.shape[0]))
        if logits is not None:
            if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
                raise ValueError("fused router logits template must be a 2D FP32 tensor")
            if (
                logits.dtype != torch.float32
                or logits.device != device
                or not logits.is_contiguous()
                or int(logits.shape[1]) != experts
            ):
                raise ValueError(
                    "fused router logits template must be contiguous FP32 [tokens, experts] on the weight device"
                )
            token_hints.append(int(logits.shape[0]))
        if max_rows is not None:
            if type(max_rows) is not int or max_rows < 1:
                raise ValueError("fused router max_rows must be a positive integer")
            token_hints.append(int(max_rows))
        if scratch_obj is not None:
            token_hints.append(int(scratch_obj.ids.shape[0]))
        if not token_hints:
            raise ValueError("fused router top-k requires tokens from normalized, logits, scratch, or max_rows")
        tokens = token_hints[0]
        if tokens < 1 or any(hint != tokens for hint in token_hints):
            raise ValueError(f"fused router token geometry must agree and be positive, got {token_hints}")
        if tokens > 32:
            raise ValueError(f"fused router top-k supports at most 32 rows, got {tokens}")
        if not (
            1 <= experts <= 1024
            and hidden >= 64
            and hidden % 64 == 0
            and 1 <= top_k_value <= min(32, experts)
        ):
            raise ValueError(
                f"unsupported fused router geometry hidden={hidden}, experts={experts}, top_k={top_k_value}"
            )
        if not supports_fused_router_topk(device):
            raise ValueError(
                "fused router top-k requires SM120 or SM121 GPUs within supported geometry"
            )
        if normalized is not None and tuple(normalized.shape) != (tokens, hidden):
            raise ValueError("fused router normalized template shape disagrees with tokens/hidden")
        if logits is not None and tuple(logits.shape) != (tokens, experts):
            raise ValueError("fused router logits template shape disagrees with tokens/experts")
        if scratch_obj is None:
            scratch_obj = RouterScratch.allocate(
                tokens, device, experts=experts, top_k=top_k_value
            )
        expected = (tokens, top_k_value)
        for label, tensor, dtype in (
            ("selected_logits", scratch_obj.selected_logits, torch.float32),
            ("ids", scratch_obj.ids, torch.int32),
            ("weights", scratch_obj.weights, torch.float32),
        ):
            if (
                not isinstance(tensor, torch.Tensor)
                or tuple(tensor.shape) != expected
                or tensor.dtype != dtype
                or tensor.device != device
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"fused router scratch {label} must be contiguous {dtype} {expected} on {device}"
                )
        bias_dtype = correction_bias.dtype if correction_bias is not None else torch.float32
        if bias_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                f"fused router correction bias dtype must be float32 or bfloat16, got {bias_dtype}"
            )
        for label, bias in (
            ("correction_bias", correction_bias),
            ("image_correction_bias", image_correction_bias),
        ):
            if bias is None:
                continue
            if not isinstance(bias, torch.Tensor):
                raise ValueError(f"fused router {label} must be a torch.Tensor")
            if bias.device != device or bias.dtype != bias_dtype or not bias.is_contiguous():
                raise ValueError(
                    f"fused router {label} must be contiguous {bias_dtype} on {device}"
                )
            if bias.ndim != 1 or int(bias.shape[0]) < experts:
                raise ValueError(
                    f"fused router {label} must be 1D with at least {experts} elements, got {tuple(bias.shape)}"
                )
        if image_mask is not None:
            if (
                not isinstance(image_mask, torch.Tensor)
                or image_mask.device != device
                or image_mask.dtype not in (torch.bool, torch.uint8)
                or not image_mask.is_contiguous()
                or image_mask.numel() < tokens
            ):
                raise ValueError(
                    "fused router image_mask must be contiguous bool/uint8 on the weight device with at least tokens elements"
                )
        if num_valid_tokens is not None:
            if (
                not isinstance(num_valid_tokens, torch.Tensor)
                or num_valid_tokens.device != device
                or num_valid_tokens.dtype != torch.int32
                or not num_valid_tokens.is_contiguous()
                or num_valid_tokens.numel() < 1
            ):
                raise ValueError(
                    "fused router num_valid_tokens must be contiguous int32 on the weight device"
                )
        if logits is None:
            if device.type == "cuda":
                from ignition.preparation.persistent import persistent_empty

                logits = persistent_empty((tokens, experts), torch.float32, device)
            else:
                logits = torch.empty((tokens, experts), dtype=torch.float32, device=device)
        from b12x.moe import _fused_router_topk as router_module

        if _fused_router_topk is not None:
            router_module = _fused_router_topk
        try:
            ordinal = int(device.index) if device.index is not None else int(torch.cuda.current_device())
        except Exception:
            ordinal = 0 if device.index is None else int(device.index)
        has_image_bias = image_correction_bias is not None and image_mask is not None
        plan_fn = getattr(router_module, "plan_fused_router_topk", None)
        query_cls = getattr(router_module, "FusedRouterTopKQuery", None)
        use_tuning_plan = (
            isinstance(session, (PreparationSession, RecordedPreparationSession))
            and callable(plan_fn)
            and query_cls is not None
        )
        self.plan = None
        if use_tuning_plan:
            query = query_cls(
                hidden=hidden,
                experts=experts,
                top_k=top_k_value,
                max_rows=tokens,
                score_func=str(score_func),
                renormalize=bool(renormalize),
                has_correction_bias=correction_bias is not None,
                has_image_bias=has_image_bias,
                has_valid_tokens=num_valid_tokens is not None,
                bias_dtype="bfloat16" if bias_dtype == torch.bfloat16 else "float32",
                use_pdl=True,
            )
            self.plan = plan_fn(query)
            n_blocks = (experts + 15) // 16
            sm_count = int(get_active_sm_count(device))
            sm_budget_fn = getattr(router_module, "fused_router_topk_sm_budget", None)
            sm_budget = int(sm_budget_fn(experts, sm_count)) if callable(sm_budget_fn) else sm_count
            split_k = max(1, sm_budget // n_blocks)
            runner = None
        else:
            runner = router_module.compile_fused_router_topk(
                ordinal,
                hidden,
                experts,
                top_k_value,
                max_rows=tokens,
                score_func=str(score_func),
                renormalize=bool(renormalize),
                has_correction_bias=correction_bias is not None,
                has_image_bias=has_image_bias,
                has_valid_tokens=num_valid_tokens is not None,
                bias_dtype=bias_dtype,
                use_pdl=True,
            )
            split_k = int(getattr(runner, "split_k", 1))
            n_blocks = int(getattr(runner, "n_blocks", (experts + 15) // 16))
        if split_k < 1 or n_blocks < 1:
            raise ValueError("compiled fused router runner reports invalid split_k/n_blocks")
        partials_shape = (n_blocks, split_k, tokens, 16)
        if device.type == "cuda":
            from ignition.preparation.persistent import persistent_empty, persistent_zeros

            partials = persistent_empty(partials_shape, torch.float32, device)
            arrive_counter = persistent_zeros((n_blocks + 1,), torch.int32, device)
        else:
            partials = torch.empty(partials_shape, dtype=torch.float32, device=device)
            arrive_counter = torch.zeros((n_blocks + 1,), dtype=torch.int32, device=device)
        if use_tuning_plan:
            _plan_x = normalized
            _plan_logits = logits
            _plan_scratch = scratch_obj
            _plan_cb = correction_bias
            _plan_ib = image_correction_bias if has_image_bias else None
            _plan_im = image_mask if has_image_bias else None
            _plan_vt = num_valid_tokens
            _plan_scale = float(routed_scaling_factor)
            _partials_cache: dict[tuple[int, ...], torch.Tensor] = {}

            def _prepare_router_call(state):
                req_shape = tuple(getattr(state, "partials_shape", (0,)))
                req_numel = 1
                for dim in req_shape:
                    req_numel *= int(dim)
                if req_numel > partials.numel():
                    buf = _partials_cache.get(req_shape)
                    if buf is None:
                        buf = torch.empty(req_shape, dtype=torch.float32, device=device)
                        _partials_cache[req_shape] = buf
                else:
                    buf = partials
                x_in = (
                    _plan_x
                    if _plan_x is not None
                    else torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
                )
                arrive_counter.zero_()
                return state.prepare_call(
                    x_in,
                    weight,
                    buf,
                    arrive_counter,
                    _plan_scratch.selected_logits,
                    _plan_scratch.ids,
                    _plan_scratch.weights,
                    router_logits=_plan_logits,
                    correction_bias=_plan_cb,
                    image_correction_bias=_plan_ib,
                    image_mask=_plan_im,
                    num_valid_tokens=_plan_vt,
                    routed_scaling_factor=_plan_scale,
                )

            declare(
                session,
                (self.plan.request(name=plan_name, prepare_call=_prepare_router_call),),
            )
            register_finalizer(session, self._finalize_plan)
        self.weight = weight
        self.logits = logits
        self.scratch = scratch_obj
        self.device = device
        self.tokens = tokens
        self.hidden = hidden
        self.experts = experts
        self.top_k = top_k_value
        self.score_func = str(score_func)
        self.renormalize = bool(renormalize)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.correction_bias = correction_bias
        self.image_correction_bias = image_correction_bias
        self.has_image_bias = bool(has_image_bias)
        self.has_valid_tokens = num_valid_tokens is not None
        self._bound_image_mask = image_mask if has_image_bias else None
        self._bound_num_valid_tokens = num_valid_tokens
        self.partials = partials
        self.arrive_counter = arrive_counter
        self.right_hand_side = runner
        self._handle = None
        self.dynamic_options = ()
        self._functional = False
        self._closed = False
        self._logits_layout = (tuple(logits.shape), logits.stride(), logits.dtype)
        self._scratch_layouts = tuple(
            (tuple(t.shape), t.stride(), t.dtype)
            for t in (
                scratch_obj.selected_logits,
                scratch_obj.ids,
                scratch_obj.weights,
            )
        )
        record_numeric_tensor(weight)
        if correction_bias is not None:
            record_numeric_tensor(correction_bias)
        if image_correction_bias is not None:
            record_numeric_tensor(image_correction_bias)
        registered_entry = runner if runner is not None else self.plan
        with _FUSED_ROUTER_TOPK_LOCK:
            handle = next(_FUSED_ROUTER_TOPK_HANDLES)
            try:
                _FUSED_ROUTER_TOPK_RUNNERS[handle] = registered_entry
                if session is not None:
                    _register_session_fused_router_handle_locked(session, handle)
            except BaseException:
                _FUSED_ROUTER_TOPK_RUNNERS.pop(handle, None)
                if session is not None:
                    try:
                        _unregister_session_fused_router_handle_locked(session, handle)
                    except Exception:
                        pass
                raise
            self._handle = handle

    def _finalize_plan(self) -> None:
        if self._closed or self.plan is None:
            return
        state = self.plan.prepared.state
        req_shape = tuple(getattr(state, "partials_shape", (0,)))
        req_numel = 1
        for dim in req_shape:
            req_numel *= int(dim)
        if req_numel > self.partials.numel():
            if self.device.type == "cuda":
                from ignition.preparation.persistent import persistent_empty

                self.partials = persistent_empty(req_shape, torch.float32, self.device)
            else:
                self.partials = torch.empty(req_shape, dtype=torch.float32, device=self.device)
        runner = state.runner
        self.right_hand_side = runner
        with _FUSED_ROUTER_TOPK_LOCK:
            if not self._closed and self._handle is not None:
                _FUSED_ROUTER_TOPK_RUNNERS[self._handle] = runner

    def close(self) -> None:
        """Deregister the runner handle idempotently after in-flight calls finish."""
        handle = getattr(self, "_handle", None)
        if getattr(self, "_closed", False) and handle is None:
            return
        self._closed = True
        if handle is not None:
            _close_fused_router_handle(int(handle))
        self._handle = None
        self.right_hand_side = None

    def functional(self, *, session):
        """Allocate router logits and route outputs inside each traced forward."""
        del session
        if self._functional:
            return self
        if self._closed:
            raise RuntimeError("fused router top-k has been closed")
        self.dynamic_options = tuple(
            name
            for name, value in (
                ("image_mask", self._bound_image_mask),
                ("num_valid_tokens", self._bound_num_valid_tokens),
            )
            if value is not None
        )
        self._bound_image_mask = None
        self._bound_num_valid_tokens = None
        self.logits = None
        self.scratch = None
        self._functional = True
        return self

    def _allocate_outputs(self):
        logits_shape, logits_stride, logits_dtype = self._logits_layout
        logits = torch.empty_strided(
            logits_shape, logits_stride, dtype=logits_dtype, device=self.device
        )
        scratch_tensors = tuple(
            torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
            for shape, stride, dtype in self._scratch_layouts
        )
        return logits, RouterScratch(*scratch_tensors)

    def _validate_image_mask(self, image_mask) -> torch.Tensor:
        if (
            not isinstance(image_mask, torch.Tensor)
            or image_mask.device != self.device
            or image_mask.dtype not in (torch.bool, torch.uint8)
            or not image_mask.is_contiguous()
            or image_mask.numel() < self.tokens
        ):
            raise ValueError(
                "fused router image_mask must be contiguous bool/uint8 on the device with at least tokens elements"
            )
        return image_mask

    def _validate_num_valid_tokens(self, num_valid_tokens) -> torch.Tensor:
        if (
            not isinstance(num_valid_tokens, torch.Tensor)
            or num_valid_tokens.device != self.device
            or num_valid_tokens.dtype != torch.int32
            or not num_valid_tokens.is_contiguous()
            or num_valid_tokens.numel() < 1
        ):
            raise ValueError("fused router num_valid_tokens must be contiguous int32 on the device")
        return num_valid_tokens

    def runtime_options(self, *, image_mask=None, num_valid_tokens=None):
        options = {}
        for name, value, allowed, bound, dynamic in (
            (
                "image_mask",
                image_mask,
                self.has_image_bias,
                self._bound_image_mask,
                "image_mask" in self.dynamic_options,
            ),
            (
                "num_valid_tokens",
                num_valid_tokens,
                self.has_valid_tokens,
                self._bound_num_valid_tokens,
                "num_valid_tokens" in self.dynamic_options,
            ),
        ):
            if value is not None:
                if not allowed:
                    raise ValueError(f"fused router was prepared without {name}")
                options[name] = (
                    self._validate_image_mask(value)
                    if name == "image_mask"
                    else self._validate_num_valid_tokens(value)
                )
            elif dynamic:
                raise ValueError(f"functional fused router requires {name}")
            elif bound is not None:
                options[name] = bound
            elif allowed:
                raise ValueError(f"fused router requires {name}")
        return options

    def __call__(self, normalized: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        if self._closed or self._handle is None:
            raise RuntimeError("fused router top-k has been closed")
        if (
            not isinstance(normalized, torch.Tensor)
            or normalized.ndim != 2
            or normalized.dtype != torch.bfloat16
            or not normalized.is_contiguous()
            or tuple(normalized.shape) != (self.tokens, self.hidden)
            or normalized.device != self.device
        ):
            raise ValueError(
                f"fused router normalized input must be contiguous BF16 "
                f"{(self.tokens, self.hidden)} on {self.device}"
            )
        options = self.runtime_options(image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        if self._functional:
            logits, route = self._allocate_outputs()
        else:
            logits, route = self.logits, self.scratch
        _fused_router_topk_op(
            normalized,
            self.weight,
            self.correction_bias,
            self.image_correction_bias,
            options.get("image_mask"),
            options.get("num_valid_tokens"),
            logits,
            route.selected_logits,
            route.ids,
            route.weights,
            self.partials,
            self.arrive_counter,
            float(self.routed_scaling_factor),
            int(self._handle),
        )
        return logits, route


def close_session_fused_routers(session) -> None:
    """Close every live fused router top-k runner registered for ``session`` idempotently."""
    if session is None:
        return
    handles = None
    with _FUSED_ROUTER_TOPK_LOCK:
        try:
            handles = _SESSION_FUSED_ROUTER_HANDLES.pop(session, None)
        except TypeError:
            handles = None
        key = id(session)
        entry = _SESSION_FUSED_ROUTER_HANDLES_STRONG.get(key)
        if entry is not None and entry[0] is session:
            strong_handles = _SESSION_FUSED_ROUTER_HANDLES_STRONG.pop(key)[1]
            handles = strong_handles if handles is None else (handles | strong_handles)
    if not handles:
        return
    first_error = None
    for handle in sorted(handles):
        try:
            _close_fused_router_handle(handle)
        except BaseException as error:
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error


_FUSED_ROUTER_TRAVERSAL_ATTRS = (
    "forward",
    "decoder",
    "target",
    "source",
    "draft",
    "layers",
    "layer",
    "attention",
    "experts",
    "router",
    "router_projection",
    "fused_router_topk",
    "router_topk",
    "fused_router",
    "head",
    "module",
    "modules",
)


def collect_fused_router_resources(*roots) -> tuple[PreparedFusedRouterTopK, ...]:
    """Walk prepared graphs and return deduplicated fused router top-k runners."""
    collected: list[PreparedFusedRouterTopK] = []
    seen_objects: set[int] = set()
    seen_resources: set[int] = set()
    queue: deque[object] = deque(roots)
    while queue:
        obj = queue.popleft()
        if obj is None:
            continue
        oid = id(obj)
        if oid in seen_objects:
            continue
        seen_objects.add(oid)
        if isinstance(obj, PreparedFusedRouterTopK):
            if oid not in seen_resources:
                seen_resources.add(oid)
                collected.append(obj)
            continue
        if isinstance(obj, Mapping):
            queue.extend(obj.values())
            continue
        if isinstance(obj, (list, tuple, set, frozenset)):
            queue.extend(obj)
            continue
        if isinstance(obj, (str, bytes, bool, int, float, torch.Tensor)):
            continue
        resolver = getattr(obj, "fused_router_resources", None)
        if callable(resolver):
            try:
                resources = resolver()
            except Exception:
                resources = ()
            if isinstance(resources, PreparedFusedRouterTopK):
                queue.append(resources)
            elif resources is not None:
                try:
                    queue.extend(resources)
                except TypeError:
                    pass
        for attr in _FUSED_ROUTER_TRAVERSAL_ATTRS:
            try:
                value = getattr(obj, attr, None)
            except Exception:
                continue
            if value is not None:
                queue.append(value)
    return tuple(collected)


class FusedRouterCloser:
    """Idempotently close collected fused router runners and session registrations."""

    def __init__(self, session=None, resources=()):
        self._closed = False
        self._session_ref = None
        self._session_strong = None
        if session is not None:
            try:
                self._session_ref = weakref.ref(session)
            except TypeError:
                self._session_strong = session
        dedup: list[PreparedFusedRouterTopK] = []
        seen: set[int] = set()
        for router in resources:
            if router is not None and id(router) not in seen:
                seen.add(id(router))
                dedup.append(router)
        self._resources = tuple(dedup)

    def _resolve_session(self):
        if self._session_ref is not None:
            return self._session_ref()
        return self._session_strong

    def fused_router_resources(self) -> tuple:
        return self._resources

    def close(self) -> None:
        if self._closed:
            return
        resources = self._resources
        session = self._resolve_session()
        remaining = []
        first_error = None
        for router in resources:
            try:
                router.close()
            except BaseException as error:
                remaining.append(router)
                if first_error is None:
                    first_error = error
        try:
            close_session_fused_routers(session)
        except BaseException as error:
            if first_error is None:
                first_error = error
        self._resources = tuple(remaining)
        if first_error is None:
            self._session_ref = None
            self._session_strong = None
            self._closed = True
        else:
            raise first_error


def validate_a4_prefill_terms(a4_prefill_terms: int | None, *, a4_prefill: bool) -> None:
    """Validate optional two-term A4 activation quantization count for routed prefill."""
    if a4_prefill_terms is None:
        return
    if type(a4_prefill_terms) is not int:
        raise TypeError("a4_prefill_terms must be an integer (1 or 2)")
    if a4_prefill_terms not in (1, 2):
        raise ValueError("a4_prefill_terms must be 1 or 2")
    if not a4_prefill:
        raise ValueError("a4_prefill_terms requires a4_prefill=True")


def _supports_prequant_mxfp8_tuning(
    experts,
    source: torch.Tensor,
    *,
    activation_mode: str | None,
    has_route_inputs: bool,
    a4_prefill: bool,
    is_p8: bool,
) -> bool:
    """Return True when caller-supplied MXFP8 activations can feed W4A8 tuning trials."""
    if has_route_inputs or a4_prefill or is_p8:
        return False
    if source.ndim != 2 or source.dtype != torch.bfloat16 or source.shape[1] % 32 != 0:
        return False
    plan = getattr(experts, "plan", None)
    if plan is None:
        return False
    source_spec = getattr(plan, "source", None)
    source_format = getattr(source_spec, "format", None)
    if hasattr(source_format, "value"):
        source_format = source_format.value
    if source_format != "fp4_e8m0_k32":
        return False
    act_spec = getattr(plan, "activation", None)
    mode = activation_mode if activation_mode is not None else getattr(act_spec, "mode", None)
    if hasattr(mode, "value"):
        mode = mode.value
    return mode == "a8"



def resolve_moe_reserve_sms(
    workspace: ScratchArena | torch.Tensor | None,
    reserve_sms: int | None,
    *,
    exact_reserve_sms: bool = False,
    allow_none: bool = False,
) -> int:
    """Resolve cooperative SM reservation for a routed-experts builder.

    By default, inherits ``workspace.reserve_sms_floor`` (both arena-wide
    ``min_reserve_sms`` and prior parallel overlaps). When
    ``exact_reserve_sms=True``, callers with per-layer overlap schedules keep
    their declared reservation above the arena-wide ``min_reserve_sms`` floor
    (probing public ``min_reserve_sms`` before ``_min_reserve_sms``) without
    inheriting unrelated layers' parallel overlaps; ``ScratchArena`` still
    enforces bidirectional per-plan safety on ``register_cooperative_plan`` and
    ``register_parallel``.
    """
    if reserve_sms is None and allow_none:
        reserve_sms = 0
    if isinstance(reserve_sms, bool) or not isinstance(reserve_sms, int) or reserve_sms < 0:
        raise ValueError("reserve_sms must be a non-negative integer")
    if isinstance(workspace, ScratchArena):
        if exact_reserve_sms and workspace.overlap:
            for attr in ("min_reserve_sms", "_min_reserve_sms"):
                if hasattr(workspace, attr):
                    return max(reserve_sms, int(getattr(workspace, attr)))
            raise AttributeError(
                "ScratchArena exposes neither min_reserve_sms nor _min_reserve_sms; "
                "cannot resolve exact_reserve_sms safely"
            )
        return workspace.resolve_reserve_sms(reserve_sms)
    return reserve_sms


def _op_supports_num_valid_tokens(op) -> bool:
    try:
        return "num_valid_tokens" in inspect.signature(op).parameters
    except (TypeError, ValueError):
        return False


def _mask_invalid_routes(
    ids: torch.Tensor,
    weights: torch.Tensor,
    num_valid_tokens: int | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask padded rows >= num_valid_tokens to (ids=-1, weights=0.0) without host sync."""
    rows = int(ids.shape[0])
    if isinstance(num_valid_tokens, torch.Tensor):
        live = num_valid_tokens.reshape(1, 1).to(dtype=torch.int32, device=ids.device)
    else:
        live = int(num_valid_tokens)
        if live >= rows:
            return ids, weights
        if live <= 0:
            return torch.full_like(ids, -1), torch.zeros_like(weights)
    row_idx = torch.arange(rows, device=ids.device, dtype=torch.int32).unsqueeze(1)
    valid = row_idx < live
    return (
        torch.where(valid, ids, torch.full_like(ids, -1)),
        torch.where(valid, weights, torch.zeros_like(weights)),
    )


class PreparedRoutedExperts:
    """Prepared native expert execution with fixed source and route storage.

    Recipes supply expert geometry and enforce their complete model contract.
    Reduction order follows the execution plan selected by b12x.
    """

    def __new__(cls, source=None, experts=None, *args, **kwargs):
        # Experts loaded for SM103 execute through FlashInfer's native kernels, and
        # offloaded NVFP4 scales execute through the shared tiered staging runtime.
        # Unpickling, as compiler workers do with a forward's metadata, creates the
        # instance without arguments.
        from hyperflare_recipes.components.moe_sm103 import Sm103Experts, Sm103RoutedExperts

        if isinstance(experts, Sm103Experts):
            return Sm103RoutedExperts(source, experts, *args, **kwargs)
        if getattr(experts, "_is_offloaded_layer_scales", False):
            from hyperflare_recipes.components.tiered_moe_offload import (
                OffloadedLayerScales,
                OffloadedTrellisLayer,
                PreparedTieredRoutedExperts,
            )

            if isinstance(experts, (OffloadedLayerScales, OffloadedTrellisLayer)):
                return PreparedTieredRoutedExperts.from_offloaded_scales(
                    source, experts, *args, **kwargs,
                )
        return super().__new__(cls)

    def __init__(self, source, experts, ids, weights, output, *, session: PreparationSession, name: str,
                 workspace: ScratchArena | torch.Tensor | None = None, router_plan=None,
                 a4_prefill=False, a4_prefill_terms: int | None = None, routing=None, router=None,
                 route_output=None, activation_mode=None, a_scales=None, reserve_sms: int = 0,
                 exact_reserve_sms: bool = False,
                 skip_zero_scatter: bool = False, async_csf_decode: bool = False,
                 moe_asym_csf: bool = False, prequant_mxfp8: bool = False,
                 weight_pack: str | None = None):
        from b12x.moe.fused_moe import (
            materialize_scale_templates, prepared_moe_mxfp8_out, prepared_moe_out, prepared_moe_prequant_out,
        )

        if prequant_mxfp8 and a_scales is not None:
            raise ValueError("prequant_mxfp8 cannot be combined with prequantized a_scales")

        from hyperflare_recipes.components.sm89 import is_sm89_safe
        from hyperflare_recipes.components.weights import (
            W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
            W4A8_WEIGHT_PACK_STANDARD,
            expert_w4a8_weight_pack,
            normalize_w4a8_weight_pack,
        )

        actual_weight_pack = expert_w4a8_weight_pack(experts)
        sm89_device = is_sm89_safe(source.device, tensor=source)
        if sm89_device and actual_weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT:
            raise ValueError("SM89 routed experts do not support W4A8 canonical_presplit weight packing")
        if weight_pack is not None:
            expected_weight_pack = normalize_w4a8_weight_pack(weight_pack)
            if sm89_device and expected_weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT:
                raise ValueError("SM89 routed experts do not support W4A8 canonical_presplit weight packing")
            if actual_weight_pack is None:
                if expected_weight_pack != W4A8_WEIGHT_PACK_STANDARD:
                    raise ValueError(
                        "PreparedRoutedExperts weight_pack='canonical_presplit' requires "
                        "W4A8 QMMA-repacked prepared experts"
                    )
            elif actual_weight_pack != expected_weight_pack:
                raise ValueError(
                    f"PreparedRoutedExperts weight_pack={expected_weight_pack!r} does not match "
                    f"prepared experts weight_pack={actual_weight_pack!r}"
                )
        self.w4a8_weight_pack = actual_weight_pack

        reserve_sms = resolve_moe_reserve_sms(
            workspace, reserve_sms, exact_reserve_sms=bool(exact_reserve_sms), allow_none=True
        )
        # A16 experts prepared with A4 capability run large prefill calls with quantized activations.
        precision = {} if experts.plan.activation.outer_scale == "token" else {"a4_prefill": a4_prefill}
        validate_a4_prefill_terms(a4_prefill_terms, a4_prefill=bool(precision.get("a4_prefill")))
        self.reserve_sms = reserve_sms
        ec_params = inspect.signature(fused_moe.ExecutionCapacity).parameters
        self._op_accepts_preinit_kwargs = bool(
            _b12x_moe_op_supports_preinit(prepared_moe_mxfp8_out)
            and _b12x_moe_op_supports_preinit(prepared_moe_out)
            and _b12x_moe_op_supports_preinit(prepared_moe_prequant_out)
        )
        self._op_accepts_skip_w1_csf = bool(
            _b12x_moe_op_supports_skip_w1_csf(prepared_moe_mxfp8_out)
            and _b12x_moe_op_supports_skip_w1_csf(prepared_moe_out)
            and _b12x_moe_op_supports_skip_w1_csf(prepared_moe_prequant_out)
        )
        self._op_accepts_num_valid_tokens = bool(
            _op_supports_num_valid_tokens(prepared_moe_mxfp8_out)
            and _op_supports_num_valid_tokens(prepared_moe_out)
            and _op_supports_num_valid_tokens(prepared_moe_prequant_out)
        )
        self._async_csf_enabled = bool(async_csf_decode)
        self._moe_asym_csf_enabled = bool(moe_asym_csf)
        self._skip_zero_scatter_requested = bool(skip_zero_scatter)
        self.supports_preinit_scatter = False
        self.supports_w1_scale_reuse = False
        self.supports_async_csf_decode = False
        self.async_csf_reuses_across_halves = False
        self._async_csf_task = None
        self._async_csf_cta_cap_kwarg = None
        self._async_csf_sync_pending = False
        self._device = source.device
        if (
            self._async_csf_enabled
            and experts.has_csf_blocks
            and routing is None
            and not self._op_accepts_skip_w1_csf
        ):
            raise RuntimeError(
                "async_csf_decode=True requires b12x fused_moe skip_w1_csf_decode support (flashinfer#346)"
            )

        materialize_scale_templates(experts)
        # b12x owns the final weight/scale planes after repacking. Classify those
        # exact tensors, not opaque execution scratch or the discarded source.
        record_routed_expert_tensors(experts)
        self.source = source
        self.a_scales = a_scales
        self.prequantized_input = a_scales is not None
        self.experts = experts
        self.preparation_arena = workspace
        self.num_experts = experts.num_experts
        self.top_k = int(ids.shape[1])
        self.precision = precision
        self.output = output
        self.output_source = output
        self.grouped_output = False
        a16_max_tokens = getattr(experts.plan.activation, "a16_max_tokens", 0)
        if activation_mode is None and a16_max_tokens:
            activation_mode = "a16" if source.shape[0] <= a16_max_tokens else experts.plan.activation.mode.value
        apply_weight_on_input = bool(routing is not None and routing.apply_router_weight_on_input)
        if route_output is not None and fused_moe.supports_route_output(
            experts,
            apply_router_weight_on_input=apply_weight_on_input,
            activation_mode=activation_mode,
        ):
            from hyperflare_recipes.components.collectives import WeightedGroupSource

            output = route_output
            self.output = output
            self.output_source = WeightedGroupSource(output, weights, ids, experts.num_experts)
            self.grouped_output = True
        self.scratch = None
        self.router = router
        self.route_inputs = {}
        if router is not None and not self.prequantized_input:
            query = router.plan.query
            routing = replace(routing or fused_moe.RoutingSpec(),
                logits_dtype=router.dtype, score_func=query.score_func,
                renormalize=query.renormalize, routed_scaling_factor=query.routed_scaling_factor,
                has_correction_bias=query.has_correction_bias,
                has_image_correction_bias=query.has_image_correction_bias,
                has_image_mask=query.has_image_mask, has_valid_tokens=query.has_valid_tokens)
            self.route_inputs = dict(router_logits=router.logits,
                selected_logits=router.scratch.selected_logits, **router.options)
        integrated_query = router.plan.query if self.route_inputs else None
        scale_invocation = FrozenMapping({**precision, "tuning_route_pattern": TUNING_WORKLOAD_VERSION,
            "tuning_route_source": "b12x",
            **({"tuning_execution": "cuda_graph"} if experts.has_csf_blocks else {})})
        self.scale_plan = fused_moe.plan_scale_expansion(
            experts, routes=ids.numel(), ids_dtype=ids.dtype, invocation=scale_invocation,
        ) if experts.has_csf_blocks else None
        is_p8 = _is_trellismx_p8_experts(experts)
        self._is_trellismx_p8 = is_p8
        self.prequant_mxfp8_tuning = bool(
            prequant_mxfp8
            and _supports_prequant_mxfp8_tuning(
                experts,
                source,
                activation_mode=activation_mode,
                has_route_inputs=bool(self.route_inputs),
                a4_prefill=bool(self.precision.get("a4_prefill")),
                is_p8=is_p8,
            )
        )
        invocation_entries = dict(scale_invocation)
        if a4_prefill_terms is not None:
            invocation_entries["a4_prefill_terms"] = a4_prefill_terms
        if self.prequant_mxfp8_tuning:
            invocation_entries["prequant_mxfp8"] = True
        invocation = (
            scale_invocation
            if a4_prefill_terms is None and not self.prequant_mxfp8_tuning
            else FrozenMapping(invocation_entries)
        )
        self.p8_reserve_sms_active = bool(is_p8 and reserve_sms > 0 and _b12x_p8_supports_reserve_sms())
        capacity_kwargs = dict(
            max_tokens=source.shape[0], top_k=ids.shape[1],
            route_num_experts=experts.num_experts if self.route_inputs else 0,
            output_layout="routes" if output.ndim == 3 else "token",
            input_format="mxfp8" if self.prequantized_input else "bf16",
        )
        if "reserve_sms" in ec_params:
            capacity_kwargs["reserve_sms"] = reserve_sms
        if (
            self._skip_zero_scatter_requested
            and not self.grouped_output
            and not self.route_inputs
            and (
                "skip_zero_scatter" not in ec_params
                or not self._op_accepts_preinit_kwargs
                or (is_p8 and not _b12x_p8_supports_skip_zero_scatter())
            )
        ):
            raise RuntimeError(
                "skip_zero_scatter=True requires b12x fused_moe skip_zero_scatter support (flashinfer#346)"
            )
        self._capacity_skip_zero_scatter = bool(
            self._skip_zero_scatter_requested
            and not self.grouped_output
            and not self.route_inputs
        )
        if self._capacity_skip_zero_scatter:
            capacity_kwargs["skip_zero_scatter"] = True
        self.plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(**capacity_kwargs),
            scale_expansion=self.scale_plan, invocation=invocation, routing=routing,
            activation_mode=activation_mode,
        )
        self.supports_a4_prequant = bool(
            isinstance(experts, fused_moe.PreparedExperts)
            and self.precision.get("a4_prefill")
            and not self.grouped_output
            and not self.route_inputs
            and not self.prequantized_input
            and experts.hidden_size % 64 == 0
            and fused_moe.supports_prequant_a4(self.plan, source.shape[0], experts=experts)
        )
        if isinstance(workspace, ScratchArena):
            workspace.register_cooperative_plan(self.plan, reserve_sms=reserve_sms)
        route_input_templates = dict(self.route_inputs)
        scale_input_kwargs = {"a_scales": a_scales} if self.prequantized_input else {}

        prequant_mxfp8_tuning = self.prequant_mxfp8_tuning

        def prepare_call(state):
            scratch = planned_scratch(state.scratch.scratch_specs(), workspace)
            route_inputs = dict(route_input_templates)
            if route_inputs:
                route_inputs["router_logits"] = torch.zeros_like(route_inputs["router_logits"])
                route_inputs["selected_logits"] = torch.zeros_like(route_inputs["selected_logits"])
                if "num_valid_tokens" in route_inputs:
                    route_inputs["num_valid_tokens"] = torch.full_like(route_inputs["num_valid_tokens"], source.shape[0])
            prequant_inputs = {}
            if prequant_mxfp8_tuning and moe_fixtures.state_accepts_prequant_mxfp8_sidecars(
                state,
                source.shape[0],
                has_router_logits="router_logits" in route_inputs,
            ):
                prequant_values, prequant_scales = moe_fixtures.prequant_mxfp8_placeholders(source)
                prequant_inputs = {
                    "prequant_a_values": prequant_values,
                    "prequant_a_scales": prequant_scales,
                }
            binding = state.bind(a=source, topk_ids=torch.zeros_like(ids), topk_weights=torch.full_like(weights, 1 / ids.shape[1]),
                output=output, scratch=scratch, input_scales_static=True, **precision, **route_inputs, **scale_input_kwargs,
                **prequant_inputs)
            return PreparedCall(run=lambda: state.run(binding), owners=prime_owners(workspace, scratch, binding))

        scale_requests = () if self.scale_plan is None else (self.scale_plan.request(
            name=f"{name}/scales",
            prepare_call=partial(_prepare_scale_expansion, ids=ids, experts=experts, workspace=workspace),
            benchmark_call=partial(moe_fixtures.scale_expansion_benchmark_call,
                source=source, experts=experts, top_k=ids.shape[1], session=session, name=name,
                allocate_router=RouterScratch.allocate, router_plan=router_plan,
                integrated_query=integrated_query, output_template=output, a_scales=a_scales,
                prequant_mxfp8=prequant_mxfp8_tuning)),)
        declare(session, (*scale_requests, self.plan.request(name=name, prepare_call=prepare_call,
            dependencies=tuple(request.name for request in scale_requests),
            benchmark_call=partial(moe_fixtures.benchmark_call, source=source, experts=experts,
                top_k=ids.shape[1], session=session, name=name, workspace=workspace,
                allocate_router=RouterScratch.allocate, router_plan=router_plan, precision=precision,
                integrated_query=integrated_query, output_template=output, a_scales=a_scales,
                prequant_mxfp8=prequant_mxfp8_tuning)),))

        def finalize():
            if self.output is not None and self._capacity_skip_zero_scatter and isinstance(session, RecordedPreparationSession):
                raise ValueError(
                    "PreparedRoutedExperts(skip_zero_scatter=True) requires functional mode "
                    "(call .functional(session=...) before finalizing)"
                )
            self.scratch = planned_scratch(self.plan.scratch_specs(), workspace)
            self.binding = fused_moe.bind(self.plan, a=source, topk_ids=ids, topk_weights=weights,
                output=output, scratch=self.scratch, input_scales_static=True, **precision,
                **route_input_templates, **scale_input_kwargs)

        register_finalizer(session, finalize, workspace=workspace)

    def functional(self, *, session):
        """Keep prepared kernels and allocate routed outputs and scratch in the forward."""
        if self.output is not None:
            if self.experts.has_csf_blocks and not isinstance(self.preparation_arena, ScratchArena):
                raise ValueError("functional compressed experts require an arena preparation-release boundary")
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.integrated_routing = bool(self.route_inputs)
            self.output = self.output_source = self.source = self.a_scales = None
            if self.router is not None:
                self.router.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self):
        from b12x.moe.fused_moe import (
            release_scale_templates, scale_buffers, supports_prequant_a4, supports_prequant_mxfp8,
        )

        specs = self.plan.scratch_specs()
        if len(specs) != 1 or specs[0].dtype != torch.uint8:
            raise ValueError("functional experts require one prepared byte workspace")
        self.workspace_nbytes = specs[0].nbytes
        self.scale_inputs, storage = scale_buffers(self.binding)
        self.scale_layouts = tuple((tuple(t.shape), t.stride(), t.dtype) for t in storage)
        self.hidden_size = int(self.output_layout[0][1])
        tokens = int(self.output_layout[0][0])
        self.accepts_prequant_mxfp8 = (
            not self.integrated_routing and supports_prequant_mxfp8(self.plan, tokens)
        )
        self.accepts_prequant_a4 = (
            not self.integrated_routing
            and not self.grouped_output
            and self.hidden_size % 64 == 0
            and bool(supports_prequant_a4(self.plan, tokens))
        )
        self.supports_preinit_scatter = False
        decodes_all_experts = tokens * int(getattr(self, "top_k", 0)) >= 16 * int(self.num_experts)
        plan_uses_asym_p2 = False
        if (
            self.experts.has_csf_blocks
            and getattr(self, "_op_accepts_skip_w1_csf", False)
            and len(self.scale_layouts) >= 1
            and not self.integrated_routing
            and decodes_all_experts
            and getattr(fused_moe, "MOE_SUPPORTS_ASYM_CSF_PHASE2", False)
            and hasattr(fused_moe, "uses_asym_csf_phase2")
            and getattr(self.plan, "_prepared", None) is not None
        ):
            plan_uses_asym_p2 = bool(
                fused_moe.uses_asym_csf_phase2(
                    self.plan,
                    num_tokens=tokens,
                    a4_prefill=self.precision.get("a4_prefill"),
                )
            )
        self.supports_w1_scale_reuse = bool(getattr(self, "_moe_asym_csf_enabled", False) and plan_uses_asym_p2)
        binding_uses_split_csf = bool(not plan_uses_asym_p2 and len(self.scale_layouts) == 2)
        b12x_allows_skip_w1 = bool(
            plan_uses_asym_p2
            or not binding_uses_split_csf
            or getattr(fused_moe, "MOE_SUPPORTS_SPLIT_SKIP_W1_CSF", False)
        )
        decoder_obj = getattr(getattr(self.experts, "_impl", self.experts), "nvfp4_csf", None)
        async_csf_requested = bool(getattr(self, "_async_csf_enabled", False))
        if (
            async_csf_requested
            and self.experts.has_csf_blocks
            and len(self.scale_layouts) >= 1
            and not self.integrated_routing
            and decodes_all_experts
            and (
                not getattr(self, "_op_accepts_skip_w1_csf", False)
                or not b12x_allows_skip_w1
                or decoder_obj is None
                or not callable(getattr(decoder_obj, "decode_all", None))
            )
        ):
            raise RuntimeError(
                "async_csf_decode=True requires b12x fused_moe skip_w1_csf_decode and split CSF decode support (flashinfer#346)"
            )
        self.supports_async_csf_decode = bool(
            async_csf_requested
            and self.experts.has_csf_blocks
            and decoder_obj is not None
            and callable(getattr(decoder_obj, "decode_all", None))
            and getattr(self, "_op_accepts_skip_w1_csf", False)
            and len(self.scale_layouts) >= 1
            and not self.integrated_routing
            and decodes_all_experts
            and b12x_allows_skip_w1
        )
        self.async_csf_reuses_across_halves = bool(
            self.supports_async_csf_decode and (plan_uses_asym_p2 or not binding_uses_split_csf)
        )
        cta_cap_kwarg = _probe_csf_decode_cta_cap(decoder_obj) if self.supports_async_csf_decode else None
        self._async_csf_cta_cap_kwarg = cta_cap_kwarg
        self._async_csf_task = None
        self._async_csf_sync_pending = False
        if self.supports_async_csf_decode:
            experts_ref = self.experts
            device = storage[0].device if storage else getattr(self, "_device", None)
            if device is not None and device.type == "cuda":
                from hyperflare_recipes.components import side_streams as _side_streams

                self._async_csf_task = _side_streams.register(
                    lambda _inputs, outputs: _exec_async_csf_w1(experts_ref, cta_cap_kwarg, outputs),
                    "ds41-csf-decode",
                    device,
                )
        prepared = getattr(self.plan, "_prepared", None)
        state = getattr(prepared, "state", None)
        if state is not None and not self.integrated_routing:
            variant = state.for_tokens(tokens) if hasattr(state, "for_tokens") else state
            scratch_plan = getattr(variant, "scratch", None)
            launch_plan = getattr(scratch_plan, "launch_plan", None)
            caps = getattr(scratch_plan, "caps", None)
            if getattr(self, "_is_trellismx_p8", False):
                if (
                    getattr(self, "_capacity_skip_zero_scatter", False)
                    and not self.grouped_output
                    and _p8_state_supports_skip_zero_scatter(variant, state)
                ):
                    self.supports_preinit_scatter = True
            elif launch_plan is not None and caps is not None:
                is_dynamic = getattr(launch_plan, "implementation", None) == "dynamic"
                qualifies_dynamic = (
                    is_dynamic
                    and not self.grouped_output
                    and not getattr(launch_plan, "deterministic_output", False)
                    and getattr(caps, "output_layout", "token") == "token"
                )
                split_check = getattr(fused_moe, "plan_uses_split_materialized_dynamic", None)
                if (
                    qualifies_dynamic
                    and getattr(self, "_skip_zero_scatter_requested", False)
                    and (not getattr(self, "_capacity_skip_zero_scatter", False) or not callable(split_check))
                ):
                    raise RuntimeError(
                        "skip_zero_scatter=True requires b12x fused_moe.plan_uses_split_materialized_dynamic "
                        "support (flashinfer#346)"
                    )
                is_split_materialized = bool(split_check(launch_plan, caps)) if (qualifies_dynamic and callable(split_check)) else False
                if getattr(self, "_capacity_skip_zero_scatter", False) and is_split_materialized:
                    self.supports_preinit_scatter = True
        self.experts.release_weight_views()
        if self.experts.has_csf_blocks and self.preparation_arena is not None:
            self.preparation_arena.register_preparation_release(
                partial(release_scale_templates, self.experts, self.plan))
        self.scratch = self.binding = None
        self.route_inputs = {}
        self.preparation_arena = None

    def start_async_csf_w1(self, anchor: torch.Tensor):
        """Launch static ``nvfp4_csf_Pair(plane_select=1)`` on side stream ``ds41-csf-decode`` into forward-local ``scale_storage``."""
        if not getattr(self, "supports_async_csf_decode", False):
            return None
        scale_storage = [
            torch.empty_strided(shape, stride, dtype=dtype, device=anchor.device)
            for shape, stride, dtype in self.scale_layouts
        ]
        task = getattr(self, "_async_csf_task", None)
        if anchor.is_cuda and task is not None:
            task.launch(anchor, (), scale_storage)
            return (scale_storage, task)
        if getattr(self, "_async_csf_sync_pending", False):
            raise RuntimeError(
                "async CSF W1 decode launch while a previous synchronous launch is still in flight"
            )
        _exec_async_csf_w1(
            self.experts,
            getattr(self, "_async_csf_cta_cap_kwarg", None),
            scale_storage,
        )
        self._async_csf_sync_pending = True
        return (scale_storage, None)

    def join_async_csf_w1(self, pending, dependency: torch.Tensor) -> list[torch.Tensor]:
        """Join async ``nvfp4_csf_Pair(plane_select=1)`` on main stream before MoE Phase 1."""
        if pending is None:
            raise RuntimeError("async CSF W1 decode join without a preceding launch")
        scale_storage, task = pending
        if task is not None:
            task.join(dependency, (), scale_storage)
            return scale_storage
        if not getattr(self, "_async_csf_sync_pending", False):
            raise RuntimeError("async CSF W1 decode join without a preceding launch")
        self._async_csf_sync_pending = False
        return scale_storage

    def a4_quant_shard(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a BF16 row shard [shard_rows, K] into A4-packed (x_q, x_sf)."""
        from b12x.moe.fused_moe import prepared_moe_a4_quant_out

        if self.output is not None or not getattr(self, "accepts_prequant_a4", False):
            raise RuntimeError("functional experts were not prepared for prequantized A4 prefill")
        if (
            source.ndim != 2
            or source.shape[1] != self.hidden_size
            or source.dtype is not torch.bfloat16
            or not source.is_contiguous()
        ):
            raise ValueError(f"a4_quant_shard requires contiguous BF16 [rows, {self.hidden_size}]")
        rows = int(source.shape[0])
        x_q = torch.empty((rows, self.hidden_size // 8), dtype=torch.int32, device=source.device)
        x_sf = torch.empty((rows, self.hidden_size // 64), dtype=torch.int32, device=source.device)
        prepared_moe_a4_quant_out(source, x_q, x_sf, self.plan.handle)
        return x_q, x_sf

    def call_a4_prequant(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Execute A4 prefill routed experts from pre-quantized (x_q, x_sf)."""
        from b12x.moe.fused_moe import prepared_moe_a4_prequant_out

        if self.output is not None or not getattr(self, "accepts_prequant_a4", False):
            raise RuntimeError("call_a4_prequant requires functional experts prepared for A4 prefill")
        shape, stride, dtype = self.output_layout
        expected_q = (shape[0], self.hidden_size // 8)
        expected_sf = (shape[0], self.hidden_size // 64)
        if x_q.shape != expected_q or x_q.dtype is not torch.int32 or not x_q.is_contiguous():
            raise ValueError(f"call_a4_prequant requires contiguous int32 x_q of shape {expected_q}")
        if (
            x_sf.shape != expected_sf
            or x_sf.dtype is not torch.int32
            or not x_sf.is_contiguous()
            or x_sf.device != x_q.device
        ):
            raise ValueError(
                f"call_a4_prequant requires contiguous int32 x_sf of shape {expected_sf} on {x_q.device}"
            )
        expected_k = getattr(self, "top_k", None)
        if (
            ids.ndim != 2
            or ids.shape[0] != shape[0]
            or (expected_k is not None and ids.shape[1] != expected_k)
            or (expected_k is None and ids.shape[1] <= 0)
            or ids.dtype is not torch.int32
            or not ids.is_contiguous()
            or ids.device != x_q.device
        ):
            raise ValueError(
                f"call_a4_prequant requires contiguous int32 ids of shape ({shape[0]}, "
                f"{expected_k if expected_k is not None else 'top_k'}) on {x_q.device}"
            )
        if (
            weights.shape != ids.shape
            or weights.dtype is not torch.float32
            or not weights.is_contiguous()
            or weights.device != x_q.device
        ):
            raise ValueError(
                f"call_a4_prequant requires contiguous float32 weights of shape {tuple(ids.shape)} on {x_q.device}"
            )
        output = torch.empty_strided(shape, stride, dtype=dtype, device=x_q.device)
        scratch = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=x_q.device)
        storage = [
            torch.empty_strided(s_shape, s_stride, dtype=s_dtype, device=x_q.device)
            for s_shape, s_stride, s_dtype in self.scale_layouts
        ]
        prepared_moe_a4_prequant_out(
            x_q, x_sf, weights, ids, output, scratch, self.scale_inputs, storage,
            self.plan.handle, True, None, None, None, None, None, False,
        )
        return output

    def route(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        if self.output is None:
            if self.integrated_routing:
                return self.router.empty_routes()
            return self.router(logits, image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        if self.route_inputs:
            if logits is not self.router.logits:
                raise ValueError("integrated expert routing requires the prepared logit storage")
        else:
            self.router(logits)

    def __call__(self, source=None, ids=None, weights=None, *, router_logits=None, selected_logits=None,
                 image_mask=None, num_valid_tokens=None, prequant_a_values=None, prequant_a_scales=None,
                 a_scales=None, output=None, skip_zero_scatter: bool = False,
                 pre_phase2_stream: int = 0, pre_phase2_event_slot: int = 0,
                 scale_storage: list[torch.Tensor] | None = None, skip_w1_csf_decode: bool = False,
                 return_scale_storage: bool = False):
        if (prequant_a_values is None) != (prequant_a_scales is None):
            raise ValueError("MXFP8 prequant_a_values and prequant_a_scales must both be provided")
        if prequant_a_values is not None and (
            self.output is not None or not self.accepts_prequant_mxfp8
            or getattr(self, "prequantized_input", False) or a_scales is not None
        ):
            raise ValueError("MXFP8 sidecars require compatible functional experts without a_scales")
        if self.output is None:
            from b12x.moe.fused_moe import (
                prepared_moe_mxfp8_out, prepared_moe_out, prepared_moe_prequant_out, prepared_routed_moe_out,
            )

            if source is None or ids is None or weights is None:
                raise ValueError("functional experts require source, expert IDs, and route weights")
            shape, stride, dtype = self.output_layout
            if output is None:
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            elif (
                tuple(output.shape) != shape
                or output.stride() != stride
                or output.dtype != dtype
                or output.device != source.device
            ):
                raise ValueError("caller-provided expert output must match prepared output_layout and device")
            if skip_zero_scatter and not getattr(self, "supports_preinit_scatter", False):
                raise ValueError(
                    "skip_zero_scatter requires a split-materialized dynamic MoE plan prepared with skip_zero_scatter=True"
                )
            if skip_w1_csf_decode and not (
                getattr(self, "supports_w1_scale_reuse", False)
                or getattr(self, "supports_async_csf_decode", False)
            ):
                raise ValueError(
                    "skip_w1_csf_decode requires b12x asymmetric CSF support or async CSF decode support"
                )
            if skip_w1_csf_decode and scale_storage is None:
                raise ValueError(
                    "skip_w1_csf_decode=True requires caller-provided pre-decoded scale_storage"
                )
            scratch = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            if scale_storage is not None:
                if len(scale_storage) != len(self.scale_layouts):
                    raise ValueError(
                        f"caller scale_storage length {len(scale_storage)} != expected {len(self.scale_layouts)}"
                    )
                for idx, (buf, (s_shape, s_stride, s_dtype)) in enumerate(
                    zip(scale_storage, self.scale_layouts, strict=True)
                ):
                    if (
                        not isinstance(buf, torch.Tensor)
                        or tuple(buf.shape) != s_shape
                        or buf.stride() != s_stride
                        or buf.dtype != s_dtype
                        or buf.device != source.device
                    ):
                        raise ValueError(
                            f"caller scale_storage[{idx}] must match prepared layout "
                            f"(shape={s_shape}, stride={s_stride}, dtype={s_dtype}, device={source.device})"
                        )
                if skip_w1_csf_decode and getattr(self, "supports_w1_scale_reuse", False):
                    call_scale_inputs = list(scale_storage)
                    call_scale_storage = []
                else:
                    call_scale_inputs = self.scale_inputs
                    call_scale_storage = list(scale_storage)
            else:
                call_scale_inputs = self.scale_inputs
                call_scale_storage = [
                    torch.empty_strided(s_shape, s_stride, dtype=s_dtype, device=source.device)
                    for s_shape, s_stride, s_dtype in self.scale_layouts
                ]
            preinit_kw = (
                {
                    "skip_zero_scatter": bool(skip_zero_scatter),
                    "pre_phase2_stream": pre_phase2_stream,
                    "pre_phase2_event_slot": pre_phase2_event_slot,
                }
                if getattr(self, "_op_accepts_preinit_kwargs", False)
                else {}
            )
            asym_csf_kw = (
                {"skip_w1_csf_decode": bool(skip_w1_csf_decode)}
                if getattr(self, "_op_accepts_skip_w1_csf", False)
                else {}
            )
            valid_tok_kw = {}
            call_ids = ids
            call_weights = weights
            if not self.integrated_routing and num_valid_tokens is not None:
                if getattr(self, "_op_accepts_num_valid_tokens", False):
                    valid_tok_kw["num_valid_tokens"] = num_valid_tokens
                else:
                    call_ids, call_weights = _mask_invalid_routes(ids, weights, num_valid_tokens)
            if self.integrated_routing:
                if router_logits is None or selected_logits is None:
                    raise ValueError("integrated experts require router logits and selected-logit destinations")
                options = self.router.runtime_options(image_mask=image_mask, num_valid_tokens=num_valid_tokens)
                prepared_routed_moe_out(source, router_logits, selected_logits, weights, ids, output,
                    scratch, call_scale_inputs, call_scale_storage, self.plan.handle,
                    options.get("correction_bias"), options.get("image_correction_bias"),
                    options.get("image_mask"), options.get("num_valid_tokens"), False)
            elif getattr(self, "prequantized_input", False):
                if a_scales is None:
                    raise ValueError("prequantized functional experts require a_scales")
                prepared_moe_mxfp8_out(source, a_scales, call_weights, call_ids, output, scratch, call_scale_inputs,
                    call_scale_storage, self.plan.handle, True, None, None, None, None, None, False,
                    self.precision.get("a4_prefill"), **preinit_kw, **asym_csf_kw, **valid_tok_kw)
            elif a_scales is not None:
                raise ValueError("a_scales requires prequantized MXFP8 expert preparation")
            elif prequant_a_values is not None:
                prepared_moe_prequant_out(source, prequant_a_values, prequant_a_scales, call_weights, call_ids, output,
                    scratch, call_scale_inputs, call_scale_storage, self.plan.handle, True, None, None, None,
                    None, None, False, self.precision.get("a4_prefill"), **preinit_kw, **asym_csf_kw, **valid_tok_kw)
            else:
                prepared_moe_out(source, call_weights, call_ids, output, scratch, call_scale_inputs, call_scale_storage,
                    self.plan.handle, True, None, None, None, None, None, False,
                    self.precision.get("a4_prefill"), **preinit_kw, **asym_csf_kw, **valid_tok_kw)
            result = output
            if self.grouped_output:
                from hyperflare_recipes.components.collectives import WeightedGroupSource

                result = WeightedGroupSource(output, weights, ids, self.num_experts)
            return (result, call_scale_storage or call_scale_inputs) if return_scale_storage else result
        if getattr(self, "_capacity_skip_zero_scatter", False):
            raise ValueError(
                "bound PreparedRoutedExperts does not support skip_zero_scatter=True; "
                "call .functional(session=...) and supply a pre-initialized output tensor"
            )
        if (
            output is not None
            or skip_zero_scatter
            or skip_w1_csf_decode
            or scale_storage is not None
            or pre_phase2_stream != 0
            or pre_phase2_event_slot != 0
            or return_scale_storage
        ):
            raise ValueError(
                "bound PreparedRoutedExperts does not accept functional-only kwargs "
                "(output, skip_zero_scatter, skip_w1_csf_decode, scale_storage, "
                "pre_phase2_stream, pre_phase2_event_slot, return_scale_storage)"
            )
        fused_moe.run(binding=self.binding)
        return self.output


def supports_fused_moe_combine_norm(
    device=None,
    *,
    hidden_size: int | None = None,
    top_k: int | None = None,
    norm_dtype: str | None = "fp32",
) -> bool:
    """True when b12x exposes SM120 single-launch MoE combine + residual + RMSNorm."""
    try:
        from b12x.moe import combine_norm
    except ImportError:
        return False
    if not getattr(combine_norm, "SUPPORTS_FUSED_MOE_COMBINE_NORM", False):
        return False
    if device is not None:
        from hyperflare_recipes.components import sm103

        dev = torch.device(device)
        if dev.type == "cuda" and sm103.is_sm103(dev):
            return False
        if dev.type == "cuda" and not combine_norm.is_supported(dev):
            return False
    if hidden_size is not None and not (0 < int(hidden_size) <= 16384):
        return False
    if top_k is not None and not (2 <= int(top_k) <= 16):
        return False
    if norm_dtype not in (None, "fp32", "fp64"):
        return False
    return True


class PreparedMoeCombineNorm:
    """Single-launch SM120 MoE weighted unpermute + optional shared expert + residual + RMSNorm.

    Replaces separate expert unpermute/combine, shared-expert add, residual add,
    and post-MoE RMSNorm launches with ``b12x.moe.combine_norm`` (PDL-enabled).
    """

    def __init__(
        self,
        expert_outputs: torch.Tensor,
        unpermute_indices: torch.Tensor,
        expert_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session,
        name: str,
        shared_expert: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_dtype: str | None = "fp32",
        eps: float = 1.0e-6,
        use_pdl: bool = True,
        fast_math: bool = False,
    ) -> None:
        from b12x.moe import combine_norm

        if expert_outputs.ndim != 2 or unpermute_indices.ndim != 2:
            raise ValueError("expert_outputs and unpermute_indices must be 2D tensors")
        if norm_weight is not None:
            record_numeric_tensor(norm_weight)
        self.output = output
        self.output_layout = (tuple(output.shape), output.stride(), output.dtype)
        self.norm_weight = norm_weight
        self.eps = float(eps)
        self.has_shared_expert = shared_expert is not None
        self.has_residual = residual is not None
        self.norm_dtype = norm_dtype
        self._bound_inputs = (
            expert_outputs,
            unpermute_indices,
            expert_weights,
            shared_expert,
            residual,
        )
        self.plan = combine_norm.plan(
            combine_norm.Caps(
                device=expert_outputs.device,
                hidden_size=int(expert_outputs.shape[1]),
                top_k=int(unpermute_indices.shape[1]),
                has_shared_expert=self.has_shared_expert,
                has_residual=self.has_residual,
                norm_dtype=norm_dtype,
                norm_weight_dtype=norm_weight.dtype if norm_weight is not None else torch.bfloat16,
                use_pdl=bool(use_pdl),
                fast_math=bool(fast_math),
            )
        )
        def _prepare_call(state):
            num_rows = max(int(expert_outputs.shape[0]), 1)
            safe_indices = (
                torch.arange(
                    unpermute_indices.numel(),
                    dtype=unpermute_indices.dtype,
                    device=unpermute_indices.device,
                ).reshape(unpermute_indices.shape)
                % num_rows
            )
            return PreparedCall(
                run=lambda: state.run(
                    expert_outputs,
                    safe_indices,
                    expert_weights,
                    output,
                    shared_expert=shared_expert,
                    residual=residual,
                    norm_weight=norm_weight,
                    eps=self.eps,
                ),
                output=output,
                priming_owners=(safe_indices,),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=_prepare_call,
                ),
            ),
        )

    def functional(self):
        """Release declaration buffers and accept inputs/outputs per forward invocation."""
        self.output = None
        self._bound_inputs = None
        return self

    def __call__(
        self,
        expert_outputs: torch.Tensor | None = None,
        unpermute_indices: torch.Tensor | None = None,
        expert_weights: torch.Tensor | None = None,
        *,
        shared_expert: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from b12x.moe import combine_norm

        if self._bound_inputs is not None:
            b_exp, b_idx, b_w, b_shared, b_res = self._bound_inputs
            expert_outputs = b_exp if expert_outputs is None else expert_outputs
            unpermute_indices = b_idx if unpermute_indices is None else unpermute_indices
            expert_weights = b_w if expert_weights is None else expert_weights
            shared_expert = b_shared if shared_expert is None else shared_expert
            residual = b_res if residual is None else residual
            out = self.output if output is None else output
        else:
            if expert_outputs is None or unpermute_indices is None or expert_weights is None:
                raise ValueError(
                    "functional PreparedMoeCombineNorm requires expert_outputs, unpermute_indices, and expert_weights"
                )
            if output is None:
                shape, stride, dtype = self.output_layout
                out = torch.empty_strided(shape, stride, dtype=dtype, device=expert_outputs.device)
            else:
                out = output
        weight = self.norm_weight if norm_weight is None else norm_weight
        return combine_norm.run(
            self.plan,
            expert_outputs,
            unpermute_indices,
            expert_weights,
            out,
            shared_expert=shared_expert,
            residual=residual,
            norm_weight=weight,
            eps=self.eps,
        )


