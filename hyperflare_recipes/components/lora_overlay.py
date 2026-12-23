# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hot-swappable fixed-address GPU LoRA overlay engine and PEFT sharding packer.

All mutable adapter weights and metadata live in fixed-address persistent device
buffers registered in the prepared model buffer table so captured CUDA graphs
read updated weights directly without recapture or restart.

When ``lora_global_active[0] == 0``, or a token's ``lora_slot`` is negative or
out of range, or ``lora_scale == 0.0``, or ``lora_active_mask[slot, layer, proj] == 0``,
no write is performed to any destination tensor, preserving 0-ULP bit-exact
output parity with the unadapted base model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import re
from types import MappingProxyType
from typing import Any

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.overlay_spec import (
    LORA_INPUT_NAMES,
    LORA_MAX_RANK_LIMIT,
    LORA_PROJECTION_COUNT,
    LORA_PROJECTION_NAMES,
    LORA_RANK_ALIGNMENT,
    LORA_SCALE_DEFAULT,
    LORA_SCALE_MAX,
    LORA_SCALE_MIN,
    LORA_SCALE_PARAMETER,
    LORA_SCALES_BUFFER,
    LORA_SLOT_DEFAULT,
    LORA_SLOT_PARAMETER,
    LORA_SLOTS_BUFFER,
    LoraOverlayConfig,
    PEFT_SUFFIX_TO_PROJ,
    PROJ_SHARED_W1,
    PROJ_SHARED_W2,
    PROJ_SHARED_W3,
    PROJ_WKV,
    PROJ_WO_A,
    PROJ_WO_B,
    PROJ_WQ_A,
    PROJ_WQ_B,
    SPAN_LORA_SCALE_PARAMETER,
    SPAN_LORA_SCALES_BUFFER,
    SPAN_LORA_SLOT_PARAMETER,
    SPAN_LORA_SLOTS_BUFFER,
    _DEFAULT_HEAD_DIM,
    _DEFAULT_HIDDEN_SIZE,
    _DEFAULT_KV_DIM,
    _DEFAULT_NUM_HEADS,
    _DEFAULT_NUM_LAYERS,
    _DEFAULT_O_GROUPS,
    _DEFAULT_O_LORA_RANK,
    _DEFAULT_Q_LORA_RANK,
    _DEFAULT_SHARED_INTERMEDIATE,
    _check_nonbool_int,
    parse_lora_layers,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import TEXT_FORWARD_GRAPH_KINDS
from hyperflare_recipes.components.untrusted_spans import (
    UntrustedSpansBuffers,
    compute_untrusted_token_mask,
)

_PEFT_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.([0-9]+)\.(.+?)\.(lora_[AB])(?:\.[^.]+)?\.weight$"
)


def bind_lora_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    slots: int,
) -> tuple[dict, ...]:
    """Attach submission-row primary and span LoRA bindings to text-forward graphs."""
    slot_count = _check_nonbool_int(slots, "slots")
    if slot_count < 0:
        raise ValueError(f"slots must be non-negative, got {slot_count}")
    if slot_count == 0:
        return ()
    slot_binding = c.binding(
        LORA_SLOTS_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=LORA_SLOT_PARAMETER,
    )
    scale_binding = c.binding(
        LORA_SCALES_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=LORA_SCALE_PARAMETER,
    )
    span_slot_binding = c.binding(
        SPAN_LORA_SLOTS_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=SPAN_LORA_SLOT_PARAMETER,
    )
    span_scale_binding = c.binding(
        SPAN_LORA_SCALES_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=SPAN_LORA_SCALE_PARAMETER,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[LORA_SLOTS_BUFFER] = slot_binding
            kind_inputs[LORA_SCALES_BUFFER] = scale_binding
            kind_inputs[SPAN_LORA_SLOTS_BUFFER] = span_slot_binding
            kind_inputs[SPAN_LORA_SCALES_BUFFER] = span_scale_binding
    max_slot = float(slot_count - 1)
    return (
        c.core_parameter(
            LORA_SLOT_PARAMETER,
            LORA_SLOT_DEFAULT,
            minimum=LORA_SLOT_DEFAULT,
            maximum=max_slot,
        ),
        c.core_parameter(
            LORA_SCALE_PARAMETER,
            LORA_SCALE_DEFAULT,
            minimum=LORA_SCALE_MIN,
            maximum=LORA_SCALE_MAX,
        ),
        c.core_parameter(
            SPAN_LORA_SLOT_PARAMETER,
            LORA_SLOT_DEFAULT,
            minimum=LORA_SLOT_DEFAULT,
            maximum=max_slot,
        ),
        c.core_parameter(
            SPAN_LORA_SCALE_PARAMETER,
            LORA_SCALE_DEFAULT,
            minimum=LORA_SCALE_MIN,
            maximum=LORA_SCALE_MAX,
        ),
    )


def gather_token_lora_params(
    lora_slots: torch.Tensor,
    lora_scales: torch.Tensor,
    request_rows: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-token ``(int32 slot, fp32 scale)`` from submission-row FP32 bindings.

    Inactive or out-of-bounds rows receive ``slot = -1`` and ``scale = 0.0``.
    """
    if lora_slots.ndim != 1 or lora_slots.dtype != torch.float32:
        raise ValueError("lora_slots must be a 1D FP32 submission-row tensor")
    if lora_scales.ndim != 1 or lora_scales.dtype != torch.float32:
        raise ValueError("lora_scales must be a 1D FP32 submission-row tensor")
    if lora_slots.shape != lora_scales.shape or lora_slots.device != lora_scales.device:
        raise ValueError("lora_slots and lora_scales must match in shape and device")
    if request_rows.ndim != 1:
        raise ValueError("request_rows must be a 1D token-row tensor")
    if request_rows.device != lora_slots.device:
        raise ValueError("request_rows must reside on the same device as lora_slots")
    if valid_mask is not None and (valid_mask.shape != request_rows.shape or valid_mask.device != lora_slots.device):
        raise ValueError("valid_mask must match request_rows shape and device")
    cap = lora_slots.numel()
    if cap == 0:
        return (
            torch.full((request_rows.numel(),), -1, dtype=torch.int32, device=lora_slots.device),
            torch.zeros((request_rows.numel(),), dtype=torch.float32, device=lora_slots.device),
        )
    in_bounds = (request_rows >= 0) & (request_rows < cap)
    active = in_bounds if valid_mask is None else (in_bounds & valid_mask)
    safe_rows = request_rows.long().clamp(0, cap - 1)
    raw_slot = lora_slots[safe_rows]
    raw_scale = lora_scales[safe_rows]
    slot_ok = active & torch.isfinite(raw_slot) & (raw_slot >= 0.0) & torch.isfinite(raw_scale)
    token_slots = torch.where(
        slot_ok,
        torch.round(raw_slot).to(torch.int32),
        torch.full_like(safe_rows, -1, dtype=torch.int32),
    )
    token_scales = torch.where(
        slot_ok,
        raw_scale.clamp(LORA_SCALE_MIN, LORA_SCALE_MAX),
        torch.zeros_like(raw_scale),
    )
    return token_slots, token_scales


def gather_token_span_lora_params(
    span_lora_slots: torch.Tensor,
    span_lora_scales: torch.Tensor,
    request_rows: torch.Tensor,
    positions: torch.Tensor,
    untrusted_spans: UntrustedSpansBuffers | None = None,
    *,
    untrusted_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-token span LoRA ``(int32 slot, fp32 scale)`` gated by ``untrusted_spans``.

    Tokens outside untrusted spans (or when ``obs_untrusted_active[0] == 0`` or
    ``untrusted_spans`` is absent) receive ``slot = -1`` and ``scale = 0.0``.
    """
    if positions.ndim != 1 or positions.shape != request_rows.shape or positions.device != span_lora_slots.device:
        raise ValueError("positions must match request_rows shape and span_lora_slots device")
    if untrusted_mask is None:
        if untrusted_spans is None:
            return (
                torch.full((request_rows.numel(),), -1, dtype=torch.int32, device=span_lora_slots.device),
                torch.zeros((request_rows.numel(),), dtype=torch.float32, device=span_lora_slots.device),
            )
        untrusted_mask = compute_untrusted_token_mask(untrusted_spans, request_rows, positions)
    if (
        untrusted_mask.ndim != 1
        or untrusted_mask.shape != request_rows.shape
        or untrusted_mask.device != span_lora_slots.device
    ):
        raise ValueError("untrusted_mask must match request_rows shape and span_lora_slots device")
    span_valid = (positions >= 0) & (untrusted_mask != 0)
    if untrusted_spans is not None:
        span_valid = span_valid & (untrusted_spans.obs_untrusted_active[0] != 0)
    if valid_mask is not None:
        span_valid = span_valid & valid_mask
    return gather_token_lora_params(span_lora_slots, span_lora_scales, request_rows, span_valid)


def unpack_lora_params(
    lora_params: tuple[torch.Tensor, ...] | None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Unpack 2-tuple (primary only) or 5-tuple (primary + span + gate) token LoRA params."""
    if lora_params is None:
        return None, None, None, None, None
    n = len(lora_params)
    if n == 2:
        return lora_params[0], lora_params[1], None, None, None
    if n == 5:
        return lora_params[0], lora_params[1], lora_params[2], lora_params[3], lora_params[4]
    raise ValueError(f"lora_params must be a 2-tuple or 5-tuple, got length {n}")


def slice_lora_params(
    lora_params: tuple[torch.Tensor, ...] | None,
    sl: slice,
) -> tuple[torch.Tensor, ...] | None:
    """Slice per-token primary (and optional span) LoRA tensors while preserving scalar gate."""
    if lora_params is None:
        return None
    req_slots, req_scales, span_slots, span_scales, span_active = unpack_lora_params(lora_params)
    assert req_slots is not None and req_scales is not None
    if span_slots is None or span_scales is None:
        return (req_slots[sl], req_scales[sl])
    return (req_slots[sl], req_scales[sl], span_slots[sl], span_scales[sl], span_active)


def index_select_lora_params(
    lora_params: tuple[torch.Tensor, ...] | None,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, ...] | None:
    """Index-select per-token primary (and optional span) LoRA tensors along dim 0."""
    if lora_params is None:
        return None
    req_slots, req_scales, span_slots, span_scales, span_active = unpack_lora_params(lora_params)
    assert req_slots is not None and req_scales is not None
    sel_slots = torch.index_select(req_slots, 0, indices)
    sel_scales = torch.index_select(req_scales, 0, indices)
    if span_slots is None or span_scales is None:
        return (sel_slots, sel_scales)
    return (
        sel_slots,
        sel_scales,
        torch.index_select(span_slots, 0, indices),
        torch.index_select(span_scales, 0, indices),
        span_active,
    )


def _validate_span_gate(
    buffers: LoraOverlayBuffers,
    span_active_flag: torch.Tensor | None,
) -> torch.Tensor:
    """Validate optional ``int32[>=1]`` span gate tensor with zero ATen kernel launches.

    Because every fused Triton kernel checks ``buffers.lora_global_active[0] != 0``
    before inspecting ``SpanGatePtr``, passing ``span_active_flag`` directly
    (whether pre-combined or raw ``obs_untrusted_active``) is exact with zero
    per-layer ATen gate ops.
    """
    if span_active_flag is None:
        return buffers.lora_global_active
    if span_active_flag.ndim != 1 or span_active_flag.numel() < 1 or span_active_flag.dtype != torch.int32:
        raise ValueError(
            f"span_active_flag must be int32[>=1], got {span_active_flag.dtype}{tuple(span_active_flag.shape)}"
        )
    if span_active_flag.device != buffers.lora_global_active.device:
        raise ValueError("span_active_flag must reside on the same device as LoRA buffers")
    return span_active_flag


def _resolve_span_gate(
    buffers: LoraOverlayBuffers,
    span_active_flag: torch.Tensor | None,
) -> torch.Tensor:
    """Return a 1-element int32 gate tensor active iff both LoRA and span gate are non-zero."""
    if span_active_flag is None:
        return buffers.lora_global_active
    _validate_span_gate(buffers, span_active_flag)
    return ((buffers.lora_global_active[:1] != 0) & (span_active_flag[:1] != 0)).to(torch.int32)


@dataclass(frozen=True)
class LoraOverlayBuffers:
    """Fixed-address mutable GPU buffers for hot-swappable LoRA overlays."""

    config: LoraOverlayConfig
    world_size: int
    rank: int
    o_group_start: int
    o_group_end: int
    shared_start: int
    shared_end: int
    rsa_layers: tuple[int, ...]
    hidden_size: int
    q_lora_rank: int
    kv_dim: int
    num_heads: int
    head_dim: int
    o_groups: int
    o_lora_rank: int
    shared_intermediate: int

    lora_global_active: torch.Tensor
    lora_layer_range: torch.Tensor
    lora_active_mask: torch.Tensor
    lora_slot_peft_scale: torch.Tensor

    lora_wq_a_a: torch.Tensor
    lora_wq_a_b: torch.Tensor
    lora_wkv_a: torch.Tensor
    lora_wkv_b: torch.Tensor
    lora_wq_b_a: torch.Tensor
    lora_wq_b_b: torch.Tensor
    lora_wo_a_a: torch.Tensor
    lora_wo_a_b: torch.Tensor
    lora_wo_b_a: torch.Tensor
    lora_wo_b_b: torch.Tensor
    lora_shared_w1_a: torch.Tensor
    lora_shared_w1_b: torch.Tensor
    lora_shared_w3_a: torch.Tensor
    lora_shared_w3_b: torch.Tensor
    lora_shared_w2_a: torch.Tensor
    lora_shared_w2_b: torch.Tensor

    lora_wq_b_full_b: torch.Tensor | None = None
    lora_wo_a_full_a: torch.Tensor | None = None
    lora_wo_a_full_b: torch.Tensor | None = None
    lora_wo_b_full_a: torch.Tensor | None = None
    lora_wo_b_full_b: torch.Tensor | None = None

    lora_slots: torch.Tensor | None = None
    lora_scales: torch.Tensor | None = None
    span_lora_slots: torch.Tensor | None = None
    span_lora_scales: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        config: LoraOverlayConfig,
        device: torch.device | str,
        *,
        world_size: int = 1,
        rank: int = 0,
        rsa_layers: tuple[int, ...] = (),
        request_capacity: int | None = None,
        persistent: bool = False,
        hidden_size: int = _DEFAULT_HIDDEN_SIZE,
        q_lora_rank: int = _DEFAULT_Q_LORA_RANK,
        kv_dim: int = _DEFAULT_KV_DIM,
        num_heads: int = _DEFAULT_NUM_HEADS,
        head_dim: int = _DEFAULT_HEAD_DIM,
        o_groups: int = _DEFAULT_O_GROUPS,
        o_lora_rank: int = _DEFAULT_O_LORA_RANK,
        shared_intermediate: int = _DEFAULT_SHARED_INTERMEDIATE,
    ) -> LoraOverlayBuffers:
        """Allocate zero-initialized fixed-address overlay buffers for one TP rank."""
        if not config.enabled:
            raise ValueError("cannot allocate LoraOverlayBuffers when config.slots == 0")
        ws = _check_nonbool_int(world_size, "world_size")
        rk = _check_nonbool_int(rank, "rank")
        if ws < 1 or not (0 <= rk < ws):
            raise ValueError(f"invalid TP coordinates rank={rk}, world_size={ws}")
        if request_capacity is not None:
            rc = _check_nonbool_int(request_capacity, "request_capacity")
            if rc < 1:
                raise ValueError(f"request_capacity must be positive, got {rc}")
        dev = torch.device(device)

        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return persistent_zeros(shape, dtype, dev)
        else:
            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return torch.zeros(shape, dtype=dtype, device=dev)

        shard = TensorParallelShard(rk, ws)
        g_start, g_end = shard.padded_partition(o_groups)
        local_groups = g_end - g_start
        s_start, s_end = shard.partition(shared_intermediate, alignment=32)
        local_shared = s_end - s_start

        full_q_out = num_heads * head_dim
        group_width = full_q_out // o_groups
        local_q_out = local_groups * group_width
        local_o_in = local_groups * group_width
        local_o_mid = local_groups * o_lora_rank
        full_o_mid = o_groups * o_lora_rank

        filtered_rsa = tuple(sorted({int(i) for i in rsa_layers if config.contains_layer(int(i))}))
        k = config.slots
        layers = config.num_layers
        r = config.max_rank

        lora_wq_b_full_b = None
        lora_wo_a_full_a = None
        lora_wo_a_full_b = None
        lora_wo_b_full_a = None
        lora_wo_b_full_b = None
        if filtered_rsa:
            l_rsa = len(filtered_rsa)
            lora_wq_b_full_b = zeros((k, l_rsa, r, full_q_out), torch.bfloat16)
            lora_wo_a_full_a = zeros((k, l_rsa, full_q_out, r), torch.bfloat16)
            lora_wo_a_full_b = zeros((k, l_rsa, r, full_o_mid), torch.bfloat16)
            lora_wo_b_full_a = zeros((k, l_rsa, full_o_mid, r), torch.bfloat16)
            lora_wo_b_full_b = zeros((k, l_rsa, r, hidden_size), torch.bfloat16)

        lora_slots = None
        lora_scales = None
        span_lora_slots = None
        span_lora_scales = None
        if request_capacity is not None:
            lora_slots = zeros((request_capacity,), torch.float32)
            lora_slots.fill_(LORA_SLOT_DEFAULT)
            lora_scales = zeros((request_capacity,), torch.float32)
            span_lora_slots = zeros((request_capacity,), torch.float32)
            span_lora_slots.fill_(LORA_SLOT_DEFAULT)
            span_lora_scales = zeros((request_capacity,), torch.float32)

        lora_layer_range = zeros((2,), torch.int32)
        lora_layer_range.copy_(
            torch.tensor([config.layer_start, config.layer_end], dtype=torch.int32, device=dev)
        )

        return cls(
            config=config,
            world_size=ws,
            rank=rk,
            o_group_start=g_start,
            o_group_end=g_end,
            shared_start=s_start,
            shared_end=s_end,
            rsa_layers=filtered_rsa,
            hidden_size=hidden_size,
            q_lora_rank=q_lora_rank,
            kv_dim=kv_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            o_groups=o_groups,
            o_lora_rank=o_lora_rank,
            shared_intermediate=shared_intermediate,
            lora_global_active=zeros((1,), torch.int32),
            lora_layer_range=lora_layer_range,
            lora_active_mask=zeros((k, layers, LORA_PROJECTION_COUNT), torch.int32),
            lora_slot_peft_scale=zeros((k, layers, LORA_PROJECTION_COUNT), torch.float32),
            lora_wq_a_a=zeros((k, layers, hidden_size, r), torch.bfloat16),
            lora_wq_a_b=zeros((k, layers, r, q_lora_rank), torch.bfloat16),
            lora_wkv_a=zeros((k, layers, hidden_size, r), torch.bfloat16),
            lora_wkv_b=zeros((k, layers, r, kv_dim), torch.bfloat16),
            lora_wq_b_a=zeros((k, layers, q_lora_rank, r), torch.bfloat16),
            lora_wq_b_b=zeros((k, layers, r, local_q_out), torch.bfloat16),
            lora_wo_a_a=zeros((k, layers, local_o_in, r), torch.bfloat16),
            lora_wo_a_b=zeros((k, layers, r, local_o_mid), torch.bfloat16),
            lora_wo_b_a=zeros((k, layers, local_o_mid, r), torch.bfloat16),
            lora_wo_b_b=zeros((k, layers, r, hidden_size), torch.bfloat16),
            lora_shared_w1_a=zeros((k, layers, hidden_size, r), torch.bfloat16),
            lora_shared_w1_b=zeros((k, layers, r, local_shared), torch.bfloat16),
            lora_shared_w3_a=zeros((k, layers, hidden_size, r), torch.bfloat16),
            lora_shared_w3_b=zeros((k, layers, r, local_shared), torch.bfloat16),
            lora_shared_w2_a=zeros((k, layers, local_shared, r), torch.bfloat16),
            lora_shared_w2_b=zeros((k, layers, r, hidden_size), torch.bfloat16),
            lora_wq_b_full_b=lora_wq_b_full_b,
            lora_wo_a_full_a=lora_wo_a_full_a,
            lora_wo_a_full_b=lora_wo_a_full_b,
            lora_wo_b_full_a=lora_wo_b_full_a,
            lora_wo_b_full_b=lora_wo_b_full_b,
            lora_slots=lora_slots,
            lora_scales=lora_scales,
            span_lora_slots=span_lora_slots,
            span_lora_scales=span_lora_scales,
        )

    def rsa_layer_offset(self, layer_idx: int) -> int:
        try:
            return self.rsa_layers.index(layer_idx)
        except ValueError as exc:
            raise ValueError(
                f"layer {layer_idx} does not have row-sharded replicated LoRA buffers (rsa_layers={self.rsa_layers})"
            ) from exc

    def proj_ab(self, proj_id: int, *, full: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the ``(A, B)`` weight tensors for ``proj_id``."""
        if proj_id == PROJ_WQ_A:
            return self.lora_wq_a_a, self.lora_wq_a_b
        if proj_id == PROJ_WKV:
            return self.lora_wkv_a, self.lora_wkv_b
        if proj_id == PROJ_WQ_B:
            if full:
                if self.lora_wq_b_full_b is None:
                    raise ValueError("row-sharded wq_b_full LoRA buffer is not allocated")
                return self.lora_wq_b_a, self.lora_wq_b_full_b
            return self.lora_wq_b_a, self.lora_wq_b_b
        if proj_id == PROJ_WO_A:
            if full:
                if self.lora_wo_a_full_a is None or self.lora_wo_a_full_b is None:
                    raise ValueError("row-sharded wo_a_full LoRA buffers are not allocated")
                return self.lora_wo_a_full_a, self.lora_wo_a_full_b
            return self.lora_wo_a_a, self.lora_wo_a_b
        if proj_id == PROJ_WO_B:
            if full:
                if self.lora_wo_b_full_a is None or self.lora_wo_b_full_b is None:
                    raise ValueError("row-sharded wo_b_full LoRA buffers are not allocated")
                return self.lora_wo_b_full_a, self.lora_wo_b_full_b
            return self.lora_wo_b_a, self.lora_wo_b_b
        if proj_id == PROJ_SHARED_W1:
            return self.lora_shared_w1_a, self.lora_shared_w1_b
        if proj_id == PROJ_SHARED_W3:
            return self.lora_shared_w3_a, self.lora_shared_w3_b
        if proj_id == PROJ_SHARED_W2:
            return self.lora_shared_w2_a, self.lora_shared_w2_b
        raise ValueError(f"unsupported LoRA projection ID: {proj_id}")

    def buffers(self) -> dict[str, torch.Tensor]:
        """Return all named fixed-address device tensors for prepared-model registration."""
        result: dict[str, torch.Tensor] = {
            "lora_global_active": self.lora_global_active,
            "lora_layer_range": self.lora_layer_range,
            "lora_active_mask": self.lora_active_mask,
            "lora_slot_peft_scale": self.lora_slot_peft_scale,
            "lora_wq_a_a": self.lora_wq_a_a,
            "lora_wq_a_b": self.lora_wq_a_b,
            "lora_wkv_a": self.lora_wkv_a,
            "lora_wkv_b": self.lora_wkv_b,
            "lora_wq_b_a": self.lora_wq_b_a,
            "lora_wq_b_b": self.lora_wq_b_b,
            "lora_wo_a_a": self.lora_wo_a_a,
            "lora_wo_a_b": self.lora_wo_a_b,
            "lora_wo_b_a": self.lora_wo_b_a,
            "lora_wo_b_b": self.lora_wo_b_b,
            "lora_shared_w1_a": self.lora_shared_w1_a,
            "lora_shared_w1_b": self.lora_shared_w1_b,
            "lora_shared_w3_a": self.lora_shared_w3_a,
            "lora_shared_w3_b": self.lora_shared_w3_b,
            "lora_shared_w2_a": self.lora_shared_w2_a,
            "lora_shared_w2_b": self.lora_shared_w2_b,
        }
        for name in (
            "lora_wq_b_full_b",
            "lora_wo_a_full_a",
            "lora_wo_a_full_b",
            "lora_wo_b_full_a",
            "lora_wo_b_full_b",
            LORA_SLOTS_BUFFER,
            LORA_SCALES_BUFFER,
            SPAN_LORA_SLOTS_BUFFER,
            SPAN_LORA_SCALES_BUFFER,
        ):
            tensor = getattr(self, name)
            if tensor is not None:
                result[name] = tensor
        return result

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.buffers().values())


# ---------------------------------------------------------------------------
# Triton kernels (CUDA-graph-capturable, 1-word device gate, 0-ULP when idle)
# ---------------------------------------------------------------------------


@triton.jit
def _ue8m0_to_f32(u8):
    """Exact bit-conversion from IEEE UE8M0 byte (0..254) to FP32 power-of-two scale."""
    u32 = u8.to(tl.uint32)
    normal = (u32 << 23).to(tl.float32, bitcast=True)
    return tl.where(u32 == 0, 5.877471754111438e-39, normal)


@triton.jit
def _lora_stage1_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    XPtr,
    XScalePtr,
    APtr,
    HPtr,
    x_row_stride,
    x_scale_row_stride,
    a_slot_stride,
    a_layer_stride,
    a_k_stride,
    mask_slot_stride,
    h_row_stride,
    layer_offset,
    a_layer_offset,
    proj_id,
    NUM_SLOTS: tl.constexpr,
    K_IN: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_X_SCALE: tl.constexpr,
    SWIZZLED_X_SCALE: tl.constexpr = False,
    X_K_TILES: tl.constexpr = 0,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H2Ptr=None,
    h2_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
):
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
    p_eff_rank = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta, mask=p_valid, other=0).to(tl.int32), 0)
    p_peft = tl.load(PeftScalePtr + p_meta, mask=p_valid, other=0.0).to(tl.float32)
    p_eff_scale = p_scale * p_peft
    p_active = p_valid & (p_eff_rank > 0) & (p_eff_scale != 0.0)

    if HAS_SPAN:
        s_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate, other=0.0).to(tl.float32)
        s_valid = s_gate & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        s_meta = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
        s_eff_rank = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta, mask=s_valid, other=0).to(tl.int32), 0)
        s_peft = tl.load(PeftScalePtr + s_meta, mask=s_valid, other=0.0).to(tl.float32)
        s_eff_scale = s_scale * s_peft
        s_active = s_valid & (s_eff_rank > 0) & (s_eff_scale != 0.0)
        if not p_active and not s_active:
            return
    else:
        if not p_active:
            return

    r_offs = tl.arange(0, BLOCK_R)
    p_r_mask = r_offs < p_eff_rank
    acc_p = tl.zeros((BLOCK_R,), dtype=tl.float32)
    x_base = XPtr + m * x_row_stride
    a_p_base = APtr + p_safe_slot * a_slot_stride + tl.cast(a_layer_offset, tl.int64) * a_layer_stride
    if HAS_SPAN:
        s_r_mask = r_offs < s_eff_rank
        acc_s = tl.zeros((BLOCK_R,), dtype=tl.float32)
        a_s_base = APtr + s_safe_slot * a_slot_stride + tl.cast(a_layer_offset, tl.int64) * a_layer_stride
    if HAS_X_SCALE and SWIZZLED_X_SCALE:
        m_tile = m // 128
        m_inner = m % 128
        r32 = m_inner % 32
        r4 = m_inner // 32
    for k0 in range(0, K_IN, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K_IN
        xv = tl.load(x_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        if HAS_X_SCALE:
            kb = k_offs // 32
            if SWIZZLED_X_SCALE:
                k_tile = kb // 4
                k4 = kb % 4
                sc_idx = ((((m_tile * X_K_TILES + k_tile) * 32 + r32) * 4 + r4) * 4 + k4)
                sc_u8 = tl.load(XScalePtr + sc_idx, mask=k_mask, other=127)
            else:
                sc_u8 = tl.load(
                    XScalePtr + m * x_scale_row_stride + kb,
                    mask=k_mask,
                    other=127,
                )
            xv = xv * _ue8m0_to_f32(sc_u8)
        if p_active:
            av = tl.load(
                a_p_base + k_offs[:, None] * a_k_stride + r_offs[None, :],
                mask=k_mask[:, None] & p_r_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_p += tl.sum(xv[:, None] * av, axis=0)
        if HAS_SPAN:
            if s_active:
                av_s = tl.load(
                    a_s_base + k_offs[:, None] * a_k_stride + r_offs[None, :],
                    mask=k_mask[:, None] & s_r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_s += tl.sum(xv[:, None] * av_s, axis=0)
    if p_active:
        tl.store(HPtr + m * h_row_stride + r_offs, acc_p * p_eff_scale, mask=p_r_mask)
    if HAS_SPAN:
        if s_active:
            tl.store(H2Ptr + m * h2_row_stride + r_offs, acc_s * s_eff_scale, mask=s_r_mask)


@triton.jit
def _lora_dual_stage1_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    XPtr,
    XScalePtr,
    A0Ptr,
    A1Ptr,
    H0Ptr,
    H1Ptr,
    x_row_stride,
    x_scale_row_stride,
    a0_slot_stride,
    a0_layer_stride,
    a0_k_stride,
    a1_slot_stride,
    a1_layer_stride,
    a1_k_stride,
    mask_slot_stride,
    h0_row_stride,
    h1_row_stride,
    layer_offset,
    proj_id_0,
    proj_id_1,
    NUM_SLOTS: tl.constexpr,
    K_IN: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_X_SCALE: tl.constexpr,
    SWIZZLED_X_SCALE: tl.constexpr = False,
    X_K_TILES: tl.constexpr = 0,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H0SPtr=None,
    H1SPtr=None,
    h0s_row_stride=0,
    h1s_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
):
    """Single-launch stage 1 for paired projections sharing input ``x`` (``wq_a+wkv`` or ``shared_w1+w3``)."""
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta_base = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8
    eff_r0 = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta_base + proj_id_0, mask=p_valid, other=0).to(tl.int32), 0)
    eff_r1 = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta_base + proj_id_1, mask=p_valid, other=0).to(tl.int32), 0)
    s0 = p_scale * tl.load(PeftScalePtr + p_meta_base + proj_id_0, mask=p_valid, other=0.0).to(tl.float32)
    s1 = p_scale * tl.load(PeftScalePtr + p_meta_base + proj_id_1, mask=p_valid, other=0.0).to(tl.float32)
    active0 = p_valid & (eff_r0 > 0) & (s0 != 0.0)
    active1 = p_valid & (eff_r1 > 0) & (s1 != 0.0)

    if HAS_SPAN:
        sp_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        sp_slot = tl.load(SpanSlotsPtr + m, mask=sp_gate, other=-1).to(tl.int32)
        sp_scale = tl.load(SpanScalesPtr + m, mask=sp_gate, other=0.0).to(tl.float32)
        sp_valid = sp_gate & (sp_slot >= 0) & (sp_slot < NUM_SLOTS) & (sp_scale != 0.0)
        sp_safe_slot = tl.where(sp_valid, sp_slot, 0).to(tl.int64)
        sp_meta_base = sp_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8
        sp_r0 = tl.where(sp_valid, tl.load(ActiveMaskPtr + sp_meta_base + proj_id_0, mask=sp_valid, other=0).to(tl.int32), 0)
        sp_r1 = tl.where(sp_valid, tl.load(ActiveMaskPtr + sp_meta_base + proj_id_1, mask=sp_valid, other=0).to(tl.int32), 0)
        sp_s0 = sp_scale * tl.load(PeftScalePtr + sp_meta_base + proj_id_0, mask=sp_valid, other=0.0).to(tl.float32)
        sp_s1 = sp_scale * tl.load(PeftScalePtr + sp_meta_base + proj_id_1, mask=sp_valid, other=0.0).to(tl.float32)
        sp_active0 = sp_valid & (sp_r0 > 0) & (sp_s0 != 0.0)
        sp_active1 = sp_valid & (sp_r1 > 0) & (sp_s1 != 0.0)
        if not (active0 or active1 or sp_active0 or sp_active1):
            return
    else:
        if not active0 and not active1:
            return

    r_offs = tl.arange(0, BLOCK_R)
    r0_mask = r_offs < eff_r0
    r1_mask = r_offs < eff_r1
    acc0 = tl.zeros((BLOCK_R,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_R,), dtype=tl.float32)
    x_base = XPtr + m * x_row_stride
    a0_base = A0Ptr + p_safe_slot * a0_slot_stride + tl.cast(layer_offset, tl.int64) * a0_layer_stride
    a1_base = A1Ptr + p_safe_slot * a1_slot_stride + tl.cast(layer_offset, tl.int64) * a1_layer_stride
    if HAS_SPAN:
        sp_r0_mask = r_offs < sp_r0
        sp_r1_mask = r_offs < sp_r1
        sp_acc0 = tl.zeros((BLOCK_R,), dtype=tl.float32)
        sp_acc1 = tl.zeros((BLOCK_R,), dtype=tl.float32)
        sp_a0_base = A0Ptr + sp_safe_slot * a0_slot_stride + tl.cast(layer_offset, tl.int64) * a0_layer_stride
        sp_a1_base = A1Ptr + sp_safe_slot * a1_slot_stride + tl.cast(layer_offset, tl.int64) * a1_layer_stride
    if HAS_X_SCALE and SWIZZLED_X_SCALE:
        m_tile = m // 128
        m_inner = m % 128
        r32 = m_inner % 32
        r4 = m_inner // 32
    for k0 in range(0, K_IN, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K_IN
        xv = tl.load(x_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        if HAS_X_SCALE:
            kb = k_offs // 32
            if SWIZZLED_X_SCALE:
                k_tile = kb // 4
                k4 = kb % 4
                sc_idx = ((((m_tile * X_K_TILES + k_tile) * 32 + r32) * 4 + r4) * 4 + k4)
                sc_u8 = tl.load(XScalePtr + sc_idx, mask=k_mask, other=127)
            else:
                sc_u8 = tl.load(XScalePtr + m * x_scale_row_stride + kb, mask=k_mask, other=127)
            xv = xv * _ue8m0_to_f32(sc_u8)
        if active0:
            a0v = tl.load(
                a0_base + k_offs[:, None] * a0_k_stride + r_offs[None, :],
                mask=k_mask[:, None] & r0_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc0 += tl.sum(xv[:, None] * a0v, axis=0)
        if active1:
            a1v = tl.load(
                a1_base + k_offs[:, None] * a1_k_stride + r_offs[None, :],
                mask=k_mask[:, None] & r1_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc1 += tl.sum(xv[:, None] * a1v, axis=0)
        if HAS_SPAN:
            if sp_active0:
                sp_a0v = tl.load(
                    sp_a0_base + k_offs[:, None] * a0_k_stride + r_offs[None, :],
                    mask=k_mask[:, None] & sp_r0_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sp_acc0 += tl.sum(xv[:, None] * sp_a0v, axis=0)
            if sp_active1:
                sp_a1v = tl.load(
                    sp_a1_base + k_offs[:, None] * a1_k_stride + r_offs[None, :],
                    mask=k_mask[:, None] & sp_r1_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sp_acc1 += tl.sum(xv[:, None] * sp_a1v, axis=0)
    if active0:
        tl.store(H0Ptr + m * h0_row_stride + r_offs, acc0 * s0, mask=r0_mask)
    if active1:
        tl.store(H1Ptr + m * h1_row_stride + r_offs, acc1 * s1, mask=r1_mask)
    if HAS_SPAN:
        if sp_active0:
            tl.store(H0SPtr + m * h0s_row_stride + r_offs, sp_acc0 * sp_s0, mask=sp_r0_mask)
        if sp_active1:
            tl.store(H1SPtr + m * h1s_row_stride + r_offs, sp_acc1 * sp_s1, mask=sp_r1_mask)


@triton.jit
def _lora_dual_stage2_add_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    H0Ptr,
    H1Ptr,
    B0Ptr,
    B1Ptr,
    OutPtr,
    h0_row_stride,
    h1_row_stride,
    b0_slot_stride,
    b0_layer_stride,
    b0_r_stride,
    b1_slot_stride,
    b1_layer_stride,
    b1_r_stride,
    out_row_stride,
    mask_slot_stride,
    layer_offset,
    proj_id_0,
    proj_id_1,
    NUM_SLOTS: tl.constexpr,
    N_OUT_0: tl.constexpr,
    N_OUT_1: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H0SPtr=None,
    H1SPtr=None,
    h0s_row_stride=0,
    h1s_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
):
    """Single-launch stage 2 add for concatenated dual output ``[M, N_OUT_0 + N_OUT_1]``."""
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta_base = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8

    if HAS_SPAN:
        sp_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        sp_slot = tl.load(SpanSlotsPtr + m, mask=sp_gate, other=-1).to(tl.int32)
        sp_scale = tl.load(SpanScalesPtr + m, mask=sp_gate, other=0.0).to(tl.float32)
        sp_valid = sp_gate & (sp_slot >= 0) & (sp_slot < NUM_SLOTS) & (sp_scale != 0.0)
        sp_safe_slot = tl.where(sp_valid, sp_slot, 0).to(tl.int64)
        sp_meta_base = sp_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8

    n_block = tl.program_id(1).to(tl.int64)
    col_start = n_block * BLOCK_N
    r_offs = tl.arange(0, BLOCK_R)
    if col_start < N_OUT_0:
        p_r = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta_base + proj_id_0, mask=p_valid, other=0).to(tl.int32), 0)
        p_s = p_scale * tl.load(PeftScalePtr + p_meta_base + proj_id_0, mask=p_valid, other=0.0).to(tl.float32)
        p_active = p_valid & (p_r > 0) & (p_s != 0.0)
        if HAS_SPAN:
            s_r = tl.where(sp_valid, tl.load(ActiveMaskPtr + sp_meta_base + proj_id_0, mask=sp_valid, other=0).to(tl.int32), 0)
            s_s = sp_scale * tl.load(PeftScalePtr + sp_meta_base + proj_id_0, mask=sp_valid, other=0.0).to(tl.float32)
            s_active = sp_valid & (s_r > 0) & (s_s != 0.0)
            if not p_active and not s_active:
                return
        else:
            if not p_active:
                return
        local_offs = col_start + tl.arange(0, BLOCK_N)
        n_mask = local_offs < N_OUT_0
        delta = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if p_active:
            p_r_mask = r_offs < p_r
            hv = tl.load(H0Ptr + m * h0_row_stride + r_offs, mask=p_r_mask, other=0.0).to(tl.float32)
            b_base = B0Ptr + p_safe_slot * b0_slot_stride + tl.cast(layer_offset, tl.int64) * b0_layer_stride
            bv = tl.load(
                b_base + r_offs[:, None] * b0_r_stride + local_offs[None, :],
                mask=p_r_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            delta += tl.sum(hv[:, None] * bv, axis=0)
        if HAS_SPAN:
            if s_active:
                s_r_mask = r_offs < s_r
                hv_s = tl.load(H0SPtr + m * h0s_row_stride + r_offs, mask=s_r_mask, other=0.0).to(tl.float32)
                b_s_base = B0Ptr + sp_safe_slot * b0_slot_stride + tl.cast(layer_offset, tl.int64) * b0_layer_stride
                bv_s = tl.load(
                    b_s_base + r_offs[:, None] * b0_r_stride + local_offs[None, :],
                    mask=s_r_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                delta += tl.sum(hv_s[:, None] * bv_s, axis=0)
        out_ptrs = OutPtr + m * out_row_stride + local_offs
        cur = tl.load(out_ptrs, mask=n_mask, other=0.0).to(tl.float32)
        tl.store(out_ptrs, (cur + delta).to(OutPtr.dtype.element_ty), mask=n_mask)
    else:
        p_r = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta_base + proj_id_1, mask=p_valid, other=0).to(tl.int32), 0)
        p_s = p_scale * tl.load(PeftScalePtr + p_meta_base + proj_id_1, mask=p_valid, other=0.0).to(tl.float32)
        p_active = p_valid & (p_r > 0) & (p_s != 0.0)
        if HAS_SPAN:
            s_r = tl.where(sp_valid, tl.load(ActiveMaskPtr + sp_meta_base + proj_id_1, mask=sp_valid, other=0).to(tl.int32), 0)
            s_s = sp_scale * tl.load(PeftScalePtr + sp_meta_base + proj_id_1, mask=sp_valid, other=0.0).to(tl.float32)
            s_active = sp_valid & (s_r > 0) & (s_s != 0.0)
            if not p_active and not s_active:
                return
        else:
            if not p_active:
                return
        local_offs = (col_start - N_OUT_0) + tl.arange(0, BLOCK_N)
        n_mask = local_offs < N_OUT_1
        delta = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if p_active:
            p_r_mask = r_offs < p_r
            hv = tl.load(H1Ptr + m * h1_row_stride + r_offs, mask=p_r_mask, other=0.0).to(tl.float32)
            b_base = B1Ptr + p_safe_slot * b1_slot_stride + tl.cast(layer_offset, tl.int64) * b1_layer_stride
            bv = tl.load(
                b_base + r_offs[:, None] * b1_r_stride + local_offs[None, :],
                mask=p_r_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            delta += tl.sum(hv[:, None] * bv, axis=0)
        if HAS_SPAN:
            if s_active:
                s_r_mask = r_offs < s_r
                hv_s = tl.load(H1SPtr + m * h1s_row_stride + r_offs, mask=s_r_mask, other=0.0).to(tl.float32)
                b_s_base = B1Ptr + sp_safe_slot * b1_slot_stride + tl.cast(layer_offset, tl.int64) * b1_layer_stride
                bv_s = tl.load(
                    b_s_base + r_offs[:, None] * b1_r_stride + local_offs[None, :],
                    mask=s_r_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                delta += tl.sum(hv_s[:, None] * bv_s, axis=0)
        out_ptrs = OutPtr + m * out_row_stride + (N_OUT_0 + local_offs)
        cur = tl.load(out_ptrs, mask=n_mask, other=0.0).to(tl.float32)
        tl.store(out_ptrs, (cur + delta).to(OutPtr.dtype.element_ty), mask=n_mask)


@triton.jit
def _lora_wo_a_mxfp8_stage1_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    XPtr,
    XScalePtr,
    APtr,
    HPtr,
    x_m_stride,
    x_k_stride,
    x_g_stride,
    sc_g_stride,
    sc_m_stride,
    a_slot_stride,
    a_layer_stride,
    a_k_stride,
    mask_slot_stride,
    h_row_stride,
    layer_offset,
    a_layer_offset,
    NUM_SLOTS: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_WIDTH: tl.constexpr,
    X_M_TILES: tl.constexpr,
    X_K_TILES: tl.constexpr,
    SWIZZLED_SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ExtraGatePtr=None,
    HAS_EXTRA_GATE: tl.constexpr = False,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H2Ptr=None,
    h2_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
):
    """Stage 1 for ``wo_a`` directly over pre-rotated MXFP8 ``x_q`` (grouped or flat)."""
    if tl.load(GlobalActivePtr) == 0:
        return
    if HAS_EXTRA_GATE:
        if tl.load(ExtraGatePtr) == 0:
            return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + 3  # PROJ_WO_A
    p_eff_rank = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta, mask=p_valid, other=0).to(tl.int32), 0)
    p_peft = tl.load(PeftScalePtr + p_meta, mask=p_valid, other=0.0).to(tl.float32)
    p_eff_scale = p_scale * p_peft
    p_active = p_valid & (p_eff_rank > 0) & (p_eff_scale != 0.0)

    if HAS_SPAN:
        s_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate, other=0.0).to(tl.float32)
        s_valid = s_gate & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        s_meta = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + 3  # PROJ_WO_A
        s_eff_rank = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta, mask=s_valid, other=0).to(tl.int32), 0)
        s_peft = tl.load(PeftScalePtr + s_meta, mask=s_valid, other=0.0).to(tl.float32)
        s_eff_scale = s_scale * s_peft
        s_active = s_valid & (s_eff_rank > 0) & (s_eff_scale != 0.0)
        if not p_active and not s_active:
            return
    else:
        if not p_active:
            return

    r_offs = tl.arange(0, BLOCK_R)
    p_r_mask = r_offs < p_eff_rank
    acc_p = tl.zeros((BLOCK_R,), dtype=tl.float32)
    a_p_base = APtr + p_safe_slot * a_slot_stride + tl.cast(a_layer_offset, tl.int64) * a_layer_stride
    if HAS_SPAN:
        s_r_mask = r_offs < s_eff_rank
        acc_s = tl.zeros((BLOCK_R,), dtype=tl.float32)
        a_s_base = APtr + s_safe_slot * a_slot_stride + tl.cast(a_layer_offset, tl.int64) * a_layer_stride
    if SWIZZLED_SCALE:
        m_tile = m // 128
        m_inner = m % 128
        r32 = m_inner % 32
        r4 = m_inner // 32
    for g in range(0, GROUPS):
        x_g_base = XPtr + m * x_m_stride + g * x_g_stride
        col_g_base = g * GROUP_WIDTH
        for k0 in range(0, GROUP_WIDTH, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < GROUP_WIDTH
            xq = tl.load(x_g_base + k_offs * x_k_stride, mask=k_mask, other=0.0).to(tl.float32)
            kb = k_offs // 32
            if SWIZZLED_SCALE:
                k_tile = kb // 4
                k4 = kb % 4
                sc_idx = (((((g * X_M_TILES + m_tile) * X_K_TILES + k_tile) * 32 + r32) * 4 + r4) * 4 + k4)
                sc_u8 = tl.load(XScalePtr + sc_idx, mask=k_mask, other=127)
            else:
                sc_u8 = tl.load(XScalePtr + g * sc_g_stride + m * sc_m_stride + kb, mask=k_mask, other=127)
            xv = xq * _ue8m0_to_f32(sc_u8)
            if p_active:
                av = tl.load(
                    a_p_base + (col_g_base + k_offs)[:, None] * a_k_stride + r_offs[None, :],
                    mask=k_mask[:, None] & p_r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_p += tl.sum(xv[:, None] * av, axis=0)
            if HAS_SPAN:
                if s_active:
                    av_s = tl.load(
                        a_s_base + (col_g_base + k_offs)[:, None] * a_k_stride + r_offs[None, :],
                        mask=k_mask[:, None] & s_r_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc_s += tl.sum(xv[:, None] * av_s, axis=0)
    if p_active:
        tl.store(HPtr + m * h_row_stride + r_offs, acc_p * p_eff_scale, mask=p_r_mask)
    if HAS_SPAN:
        if s_active:
            tl.store(H2Ptr + m * h2_row_stride + r_offs, acc_s * s_eff_scale, mask=s_r_mask)


@triton.jit
def _lora_stage2_add_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    HPtr,
    BPtr,
    OutPtr,
    h_row_stride,
    b_slot_stride,
    b_layer_stride,
    b_r_stride,
    out_row_stride,
    mask_slot_stride,
    layer_offset,
    b_layer_offset,
    proj_id,
    NUM_SLOTS: tl.constexpr,
    N_OUT: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H2Ptr=None,
    h2_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
):
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
    p_eff_rank = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta, mask=p_valid, other=0).to(tl.int32), 0)
    p_peft = tl.load(PeftScalePtr + p_meta, mask=p_valid, other=0.0).to(tl.float32)
    p_active = p_valid & (p_eff_rank > 0) & ((p_scale * p_peft) != 0.0)

    if HAS_SPAN:
        s_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate, other=0.0).to(tl.float32)
        s_valid = s_gate & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        s_meta = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
        s_eff_rank = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta, mask=s_valid, other=0).to(tl.int32), 0)
        s_peft = tl.load(PeftScalePtr + s_meta, mask=s_valid, other=0.0).to(tl.float32)
        s_active = s_valid & (s_eff_rank > 0) & ((s_scale * s_peft) != 0.0)
        if not p_active and not s_active:
            return
    else:
        if not p_active:
            return

    n_block = tl.program_id(1).to(tl.int64)
    n_offs = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N_OUT
    r_offs = tl.arange(0, BLOCK_R)
    delta = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if p_active:
        p_r_mask = r_offs < p_eff_rank
        hv = tl.load(HPtr + m * h_row_stride + r_offs, mask=p_r_mask, other=0.0).to(tl.float32)
        b_base = BPtr + p_safe_slot * b_slot_stride + tl.cast(b_layer_offset, tl.int64) * b_layer_stride
        bv = tl.load(
            b_base + r_offs[:, None] * b_r_stride + n_offs[None, :],
            mask=p_r_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        delta += tl.sum(hv[:, None] * bv, axis=0)
    if HAS_SPAN:
        if s_active:
            s_r_mask = r_offs < s_eff_rank
            hv_s = tl.load(H2Ptr + m * h2_row_stride + r_offs, mask=s_r_mask, other=0.0).to(tl.float32)
            b_s_base = BPtr + s_safe_slot * b_slot_stride + tl.cast(b_layer_offset, tl.int64) * b_layer_stride
            bv_s = tl.load(
                b_s_base + r_offs[:, None] * b_r_stride + n_offs[None, :],
                mask=s_r_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            delta += tl.sum(hv_s[:, None] * bv_s, axis=0)
    out_ptrs = OutPtr + m * out_row_stride + n_offs
    cur = tl.load(out_ptrs, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(out_ptrs, (cur + delta).to(OutPtr.dtype.element_ty), mask=n_mask)


@triton.jit
def _lora_stage2_rope_add_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    HPtr,
    BPtr,
    AnglesPtr,
    QueryPtr,
    h_row_stride,
    b_slot_stride,
    b_layer_stride,
    b_r_stride,
    angles_row_stride,
    q_row_stride,
    q_head_stride,
    mask_slot_stride,
    layer_offset,
    b_layer_offset,
    proj_id,
    NUM_SLOTS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    SPLIT_ANGLES: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H2Ptr=None,
    h2_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
):
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
    p_eff_rank = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta, mask=p_valid, other=0).to(tl.int32), 0)
    p_peft = tl.load(PeftScalePtr + p_meta, mask=p_valid, other=0.0).to(tl.float32)
    p_active = p_valid & (p_eff_rank > 0) & ((p_scale * p_peft) != 0.0)

    if HAS_SPAN:
        s_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate, other=0.0).to(tl.float32)
        s_valid = s_gate & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        s_meta = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
        s_eff_rank = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta, mask=s_valid, other=0).to(tl.int32), 0)
        s_peft = tl.load(PeftScalePtr + s_meta, mask=s_valid, other=0.0).to(tl.float32)
        s_active = s_valid & (s_eff_rank > 0) & ((s_scale * s_peft) != 0.0)
        if not p_active and not s_active:
            return
    else:
        if not p_active:
            return

    head = tl.program_id(1).to(tl.int64)
    r_offs = tl.arange(0, BLOCK_R)
    p_r_mask = r_offs < p_eff_rank
    hv_p = tl.load(HPtr + m * h_row_stride + r_offs, mask=p_r_mask & p_active, other=0.0).to(tl.float32)
    b_p_head_base = (
        BPtr
        + p_safe_slot * b_slot_stride
        + tl.cast(b_layer_offset, tl.int64) * b_layer_stride
        + head * HEAD_DIM
    )
    if HAS_SPAN:
        s_r_mask = r_offs < s_eff_rank
        hv_s = tl.load(H2Ptr + m * h2_row_stride + r_offs, mask=s_r_mask & s_active, other=0.0).to(tl.float32)
        b_s_head_base = (
            BPtr
            + s_safe_slot * b_slot_stride
            + tl.cast(b_layer_offset, tl.int64) * b_layer_stride
            + head * HEAD_DIM
        )
    q_head_base = QueryPtr + m * q_row_stride + head * q_head_stride

    for c0 in range(0, NOPE_DIM, BLOCK_NOPE):
        c_offs = c0 + tl.arange(0, BLOCK_NOPE)
        c_mask = c_offs < NOPE_DIM
        delta = tl.zeros((BLOCK_NOPE,), dtype=tl.float32)
        if p_active:
            bv = tl.load(
                b_p_head_base + r_offs[:, None] * b_r_stride + c_offs[None, :],
                mask=p_r_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            delta += tl.sum(hv_p[:, None] * bv, axis=0)
        if HAS_SPAN:
            if s_active:
                bv_s = tl.load(
                    b_s_head_base + r_offs[:, None] * b_r_stride + c_offs[None, :],
                    mask=s_r_mask[:, None] & c_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                delta += tl.sum(hv_s[:, None] * bv_s, axis=0)
        q_ptrs = q_head_base + c_offs
        cur = tl.load(q_ptrs, mask=c_mask, other=0.0).to(tl.float32)
        tl.store(q_ptrs, (cur + delta).to(QueryPtr.dtype.element_ty), mask=c_mask)

    pair = tl.arange(0, 32)
    even_col = NOPE_DIM + 2 * pair
    odd_col = even_col + 1
    da = tl.zeros((32,), dtype=tl.float32)
    db = tl.zeros((32,), dtype=tl.float32)
    if p_active:
        b_even = tl.load(
            b_p_head_base + r_offs[:, None] * b_r_stride + even_col[None, :],
            mask=p_r_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        b_odd = tl.load(
            b_p_head_base + r_offs[:, None] * b_r_stride + odd_col[None, :],
            mask=p_r_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        da += tl.sum(hv_p[:, None] * b_even, axis=0)
        db += tl.sum(hv_p[:, None] * b_odd, axis=0)
    if HAS_SPAN:
        if s_active:
            bs_even = tl.load(
                b_s_head_base + r_offs[:, None] * b_r_stride + even_col[None, :],
                mask=s_r_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            bs_odd = tl.load(
                b_s_head_base + r_offs[:, None] * b_r_stride + odd_col[None, :],
                mask=s_r_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            da += tl.sum(hv_s[:, None] * bs_even, axis=0)
            db += tl.sum(hv_s[:, None] * bs_odd, axis=0)
    if SPLIT_ANGLES:
        cos = tl.load(AnglesPtr + m * angles_row_stride + pair).to(tl.float32)
        sin = tl.load(AnglesPtr + m * angles_row_stride + 32 + pair).to(tl.float32)
    else:
        cos = tl.load(AnglesPtr + m * angles_row_stride + 2 * pair).to(tl.float32)
        sin = tl.load(AnglesPtr + m * angles_row_stride + 2 * pair + 1).to(tl.float32)
    rot_a = da * cos - db * sin
    rot_b = da * sin + db * cos
    qa = tl.load(q_head_base + even_col).to(tl.float32)
    qb = tl.load(q_head_base + odd_col).to(tl.float32)
    tl.store(q_head_base + even_col, (qa + rot_a).to(QueryPtr.dtype.element_ty))
    tl.store(q_head_base + odd_col, (qb + rot_b).to(QueryPtr.dtype.element_ty))


@triton.jit
def _lora_swiglu_stage1_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    GateUpPtr,
    APtr,
    HPtr,
    gu_row_stride,
    a_slot_stride,
    a_layer_stride,
    a_k_stride,
    mask_slot_stride,
    h_row_stride,
    layer_offset,
    proj_id,
    swiglu_limit,
    swiglu_alpha,
    swiglu_beta,
    NUM_SLOTS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    ROUND_SILU: tl.constexpr,
    CLAMP_AFTER_SILU: tl.constexpr,
    HAS_ALPHA: tl.constexpr,
    HAS_BETA: tl.constexpr,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H2Ptr=None,
    h2_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
):
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
    p_eff_rank = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta, mask=p_valid, other=0).to(tl.int32), 0)
    p_peft = tl.load(PeftScalePtr + p_meta, mask=p_valid, other=0.0).to(tl.float32)
    p_eff_scale = p_scale * p_peft
    p_active = p_valid & (p_eff_rank > 0) & (p_eff_scale != 0.0)

    if HAS_SPAN:
        s_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate, other=0.0).to(tl.float32)
        s_valid = s_gate & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        s_meta = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
        s_eff_rank = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta, mask=s_valid, other=0).to(tl.int32), 0)
        s_peft = tl.load(PeftScalePtr + s_meta, mask=s_valid, other=0.0).to(tl.float32)
        s_eff_scale = s_scale * s_peft
        s_active = s_valid & (s_eff_rank > 0) & (s_eff_scale != 0.0)
        if not p_active and not s_active:
            return
    else:
        if not p_active:
            return

    r_offs = tl.arange(0, BLOCK_R)
    p_r_mask = r_offs < p_eff_rank
    acc_p = tl.zeros((BLOCK_R,), dtype=tl.float32)
    gate_base = GateUpPtr + m * gu_row_stride
    up_base = gate_base + WIDTH
    a_p_base = APtr + p_safe_slot * a_slot_stride + tl.cast(layer_offset, tl.int64) * a_layer_stride
    if HAS_SPAN:
        s_r_mask = r_offs < s_eff_rank
        acc_s = tl.zeros((BLOCK_R,), dtype=tl.float32)
        a_s_base = APtr + s_safe_slot * a_slot_stride + tl.cast(layer_offset, tl.int64) * a_layer_stride
    for k0 in range(0, WIDTH, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < WIDTH
        gate = tl.load(gate_base + k_offs, mask=k_mask, other=0.0).to(tl.bfloat16).to(tl.float32)
        up = tl.load(up_base + k_offs, mask=k_mask, other=0.0).to(tl.bfloat16).to(tl.float32)
        if HAS_LIMIT:
            if not CLAMP_AFTER_SILU:
                gate = tl.minimum(gate, swiglu_limit)
            up = tl.maximum(tl.minimum(up, swiglu_limit), -swiglu_limit)
        scaled_gate = gate * swiglu_alpha if HAS_ALPHA else gate
        act = gate * tl.sigmoid(scaled_gate)
        if HAS_LIMIT and CLAMP_AFTER_SILU:
            act = tl.minimum(act, swiglu_limit)
        if ROUND_SILU:
            act = act.to(tl.bfloat16).to(tl.float32)
        up_term = (up + swiglu_beta) if HAS_BETA else up
        xv = (act * up_term).to(tl.bfloat16).to(tl.float32)
        if p_active:
            av = tl.load(
                a_p_base + k_offs[:, None] * a_k_stride + r_offs[None, :],
                mask=k_mask[:, None] & p_r_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_p += tl.sum(xv[:, None] * av, axis=0)
        if HAS_SPAN:
            if s_active:
                av_s = tl.load(
                    a_s_base + k_offs[:, None] * a_k_stride + r_offs[None, :],
                    mask=k_mask[:, None] & s_r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_s += tl.sum(xv[:, None] * av_s, axis=0)
    if p_active:
        tl.store(HPtr + m * h_row_stride + r_offs, acc_p * p_eff_scale, mask=p_r_mask)
    if HAS_SPAN:
        if s_active:
            tl.store(H2Ptr + m * h2_row_stride + r_offs, acc_s * s_eff_scale, mask=s_r_mask)


@triton.jit
def _lora_inv_rope_stage1_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    AttendedPtr,
    AnglesPtr,
    APtr,
    HPtr,
    att_row_stride,
    att_head_stride,
    angles_row_stride,
    a_slot_stride,
    a_layer_stride,
    a_k_stride,
    mask_slot_stride,
    h_row_stride,
    layer_offset,
    a_layer_offset,
    proj_id,
    NUM_SLOTS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    SPLIT_ANGLES: tl.constexpr,
    HAS_ANGLES: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H2Ptr=None,
    h2_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
):
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
    p_eff_rank = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta, mask=p_valid, other=0).to(tl.int32), 0)
    p_peft = tl.load(PeftScalePtr + p_meta, mask=p_valid, other=0.0).to(tl.float32)
    p_eff_scale = p_scale * p_peft
    p_active = p_valid & (p_eff_rank > 0) & (p_eff_scale != 0.0)

    if HAS_SPAN:
        s_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate, other=0.0).to(tl.float32)
        s_valid = s_gate & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        s_meta = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
        s_eff_rank = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta, mask=s_valid, other=0).to(tl.int32), 0)
        s_peft = tl.load(PeftScalePtr + s_meta, mask=s_valid, other=0.0).to(tl.float32)
        s_eff_scale = s_scale * s_peft
        s_active = s_valid & (s_eff_rank > 0) & (s_eff_scale != 0.0)
        if not p_active and not s_active:
            return
    else:
        if not p_active:
            return

    r_offs = tl.arange(0, BLOCK_R)
    p_r_mask = r_offs < p_eff_rank
    acc_p = tl.zeros((BLOCK_R,), dtype=tl.float32)
    pair = tl.arange(0, 32)
    if HAS_ANGLES:
        if SPLIT_ANGLES:
            cos = tl.load(AnglesPtr + m * angles_row_stride + pair).to(tl.float32)
            sin = tl.load(AnglesPtr + m * angles_row_stride + 32 + pair).to(tl.float32)
        else:
            cos = tl.load(AnglesPtr + m * angles_row_stride + 2 * pair).to(tl.float32)
            sin = tl.load(AnglesPtr + m * angles_row_stride + 2 * pair + 1).to(tl.float32)
    a_p_base = APtr + p_safe_slot * a_slot_stride + tl.cast(a_layer_offset, tl.int64) * a_layer_stride
    if HAS_SPAN:
        s_r_mask = r_offs < s_eff_rank
        acc_s = tl.zeros((BLOCK_R,), dtype=tl.float32)
        a_s_base = APtr + s_safe_slot * a_slot_stride + tl.cast(a_layer_offset, tl.int64) * a_layer_stride
    att_row = AttendedPtr + m * att_row_stride
    for head in range(0, NUM_HEADS):
        head_ptr = att_row + head * att_head_stride
        k_head = head * HEAD_DIM
        for c0 in range(0, NOPE_DIM, BLOCK_NOPE):
            c_offs = c0 + tl.arange(0, BLOCK_NOPE)
            c_mask = c_offs < NOPE_DIM
            xv = tl.load(head_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            if p_active:
                av = tl.load(
                    a_p_base + (k_head + c_offs)[:, None] * a_k_stride + r_offs[None, :],
                    mask=c_mask[:, None] & p_r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_p += tl.sum(xv[:, None] * av, axis=0)
            if HAS_SPAN:
                if s_active:
                    av_s = tl.load(
                        a_s_base + (k_head + c_offs)[:, None] * a_k_stride + r_offs[None, :],
                        mask=c_mask[:, None] & s_r_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc_s += tl.sum(xv[:, None] * av_s, axis=0)
        even_col = NOPE_DIM + 2 * pair
        odd_col = even_col + 1
        xa = tl.load(head_ptr + even_col).to(tl.float32)
        xb = tl.load(head_ptr + odd_col).to(tl.float32)
        if HAS_ANGLES:
            # Inverse RoPE matches PreparedRotaryAngles.apply(..., inverse=True): sin negated.
            ra = (xa * cos + xb * sin).to(tl.bfloat16).to(tl.float32)
            rb = (-xa * sin + xb * cos).to(tl.bfloat16).to(tl.float32)
        else:
            ra = xa
            rb = xb
        if p_active:
            a_even = tl.load(
                a_p_base + (k_head + even_col)[:, None] * a_k_stride + r_offs[None, :],
                mask=p_r_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            a_odd = tl.load(
                a_p_base + (k_head + odd_col)[:, None] * a_k_stride + r_offs[None, :],
                mask=p_r_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_p += tl.sum(ra[:, None] * a_even + rb[:, None] * a_odd, axis=0)
        if HAS_SPAN:
            if s_active:
                as_even = tl.load(
                    a_s_base + (k_head + even_col)[:, None] * a_k_stride + r_offs[None, :],
                    mask=s_r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                as_odd = tl.load(
                    a_s_base + (k_head + odd_col)[:, None] * a_k_stride + r_offs[None, :],
                    mask=s_r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_s += tl.sum(ra[:, None] * as_even + rb[:, None] * as_odd, axis=0)
    if p_active:
        tl.store(HPtr + m * h_row_stride + r_offs, acc_p * p_eff_scale, mask=p_r_mask)
    if HAS_SPAN:
        if s_active:
            tl.store(H2Ptr + m * h2_row_stride + r_offs, acc_s * s_eff_scale, mask=s_r_mask)


@triton.jit
def _lora_stage2_write_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    HPtr,
    BPtr,
    DeltaPtr,
    h_row_stride,
    b_slot_stride,
    b_layer_stride,
    b_r_stride,
    delta_row_stride,
    mask_slot_stride,
    layer_offset,
    b_layer_offset,
    proj_id,
    NUM_SLOTS: tl.constexpr,
    N_OUT: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H2Ptr=None,
    h2_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
):
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
    p_eff_rank = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta, mask=p_valid, other=0).to(tl.int32), 0)
    p_peft = tl.load(PeftScalePtr + p_meta, mask=p_valid, other=0.0).to(tl.float32)
    p_active = p_valid & (p_eff_rank > 0) & ((p_scale * p_peft) != 0.0)

    if HAS_SPAN:
        s_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate, other=0.0).to(tl.float32)
        s_valid = s_gate & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        s_meta = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
        s_eff_rank = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta, mask=s_valid, other=0).to(tl.int32), 0)
        s_peft = tl.load(PeftScalePtr + s_meta, mask=s_valid, other=0.0).to(tl.float32)
        s_active = s_valid & (s_eff_rank > 0) & ((s_scale * s_peft) != 0.0)
        if not p_active and not s_active:
            return
    else:
        if not p_active:
            return

    n_block = tl.program_id(1).to(tl.int64)
    n_offs = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N_OUT
    r_offs = tl.arange(0, BLOCK_R)
    delta = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if p_active:
        p_r_mask = r_offs < p_eff_rank
        hv = tl.load(HPtr + m * h_row_stride + r_offs, mask=p_r_mask, other=0.0).to(tl.float32)
        b_base = BPtr + p_safe_slot * b_slot_stride + tl.cast(b_layer_offset, tl.int64) * b_layer_stride
        bv = tl.load(
            b_base + r_offs[:, None] * b_r_stride + n_offs[None, :],
            mask=p_r_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        delta += tl.sum(hv[:, None] * bv, axis=0)
    if HAS_SPAN:
        if s_active:
            s_r_mask = r_offs < s_eff_rank
            hv_s = tl.load(H2Ptr + m * h2_row_stride + r_offs, mask=s_r_mask, other=0.0).to(tl.float32)
            b_s_base = BPtr + s_safe_slot * b_slot_stride + tl.cast(b_layer_offset, tl.int64) * b_layer_stride
            bv_s = tl.load(
                b_s_base + r_offs[:, None] * b_r_stride + n_offs[None, :],
                mask=s_r_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            delta += tl.sum(hv_s[:, None] * bv_s, axis=0)
    tl.store(DeltaPtr + m * delta_row_stride + n_offs, delta.to(DeltaPtr.dtype.element_ty), mask=n_mask)


@triton.jit
def _lora_wob_mxfp8_delta_add_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    DeltaMidPtr,
    WbValPtr,
    WbScalePtr,
    OutPtr,
    dm_row_stride,
    wb_n_stride,
    wb_scale_row_stride,
    out_row_stride,
    mask_slot_stride,
    layer_offset,
    proj_id,
    NUM_SLOTS: tl.constexpr,
    HIDDEN: tl.constexpr,
    MID_DIM: tl.constexpr,
    K_TILES: tl.constexpr,
    SWIZZLED_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    HAS_SPAN: tl.constexpr = False,
):
    """Add ``DeltaMid @ W_b^T`` into ``Out`` using exact MXFP8 dequantization, gated on ``wo_a`` activity."""
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
    p_eff_rank = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta, mask=p_valid, other=0).to(tl.int32), 0)
    p_peft = tl.load(PeftScalePtr + p_meta, mask=p_valid, other=0.0).to(tl.float32)
    p_active = p_valid & (p_eff_rank > 0) & ((p_scale * p_peft) != 0.0)

    if HAS_SPAN:
        s_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate, other=0.0).to(tl.float32)
        s_valid = s_gate & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        s_meta = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + proj_id
        s_eff_rank = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta, mask=s_valid, other=0).to(tl.int32), 0)
        s_peft = tl.load(PeftScalePtr + s_meta, mask=s_valid, other=0.0).to(tl.float32)
        s_active = s_valid & (s_eff_rank > 0) & ((s_scale * s_peft) != 0.0)
        if not p_active and not s_active:
            return
    else:
        if not p_active:
            return

    n_block = tl.program_id(1).to(tl.int64)
    n_offs = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < HIDDEN
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    dm_row = DeltaMidPtr + m * dm_row_stride
    for k0 in range(0, MID_DIM, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < MID_DIM
        dm = tl.load(dm_row + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        w_q = tl.load(
            WbValPtr + n_offs[:, None] * wb_n_stride + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        kb = k_offs // 32
        if SWIZZLED_SCALE:
            m_tile = n_offs // 128
            m_inner = n_offs % 128
            r32 = m_inner % 32
            r4 = m_inner // 32
            k_tile = kb // 4
            k4 = kb % 4
            sc_idx = ((((m_tile[:, None] * K_TILES + k_tile[None, :]) * 32 + r32[:, None]) * 4 + r4[:, None]) * 4 + k4[None, :])
            sc_u8 = tl.load(WbScalePtr + sc_idx, mask=n_mask[:, None] & k_mask[None, :], other=127)
        else:
            sc_u8 = tl.load(
                WbScalePtr + n_offs[:, None] * wb_scale_row_stride + kb[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=127,
            )
        w = w_q * _ue8m0_to_f32(sc_u8)
        acc += tl.sum(w * dm[None, :], axis=1)
    out_ptrs = OutPtr + m * out_row_stride + n_offs
    cur = tl.load(out_ptrs, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(out_ptrs, (cur + acc).to(OutPtr.dtype.element_ty), mask=n_mask)


@triton.jit
def _lora_wo_b_stage1_kernel(
    GlobalActivePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    MidPtr,
    MidScalePtr,
    DeltaMidPtr,
    APtr,
    HPtr,
    mid_row_stride,
    mid_col_stride,
    mid_group_stride,
    mid_scale_row_stride,
    dm_row_stride,
    a_slot_stride,
    a_layer_stride,
    a_k_stride,
    mask_slot_stride,
    h_row_stride,
    layer_offset,
    a_layer_offset,
    NUM_SLOTS: tl.constexpr,
    MID_DIM: tl.constexpr,
    GROUP_RANK: tl.constexpr,
    MID_K_TILES: tl.constexpr,
    MID_MODE: tl.constexpr,  # 0: flat BF16 [M, MID_DIM], 1: strided BF16 [M, GROUP_RANK, GROUPS], 2: MXFP8 swizzled, 3: MXFP8 row-major
    HAS_DELTA_MID: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SpanGatePtr=None,
    SpanSlotsPtr=None,
    SpanScalesPtr=None,
    H2Ptr=None,
    h2_row_stride=0,
    HAS_SPAN: tl.constexpr = False,
    HAS_SPAN_WO_A: tl.constexpr = False,
    HAS_PRIMARY_WO_A: tl.constexpr = True,
):
    if tl.load(GlobalActivePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    p_scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    p_valid = (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
    p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
    p_meta_base = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8
    p_eff_rank = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta_base + 4, mask=p_valid, other=0).to(tl.int32), 0)  # PROJ_WO_B
    p_peft = tl.load(PeftScalePtr + p_meta_base + 4, mask=p_valid, other=0.0).to(tl.float32)  # PROJ_WO_B
    p_eff_scale = p_scale * p_peft
    p_active = p_valid & (p_eff_rank > 0) & (p_eff_scale != 0.0)

    if HAS_SPAN:
        s_gate = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate, other=0.0).to(tl.float32)
        s_valid = s_gate & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        s_meta_base = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8
        s_eff_rank = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta_base + 4, mask=s_valid, other=0).to(tl.int32), 0)  # PROJ_WO_B
        s_peft = tl.load(PeftScalePtr + s_meta_base + 4, mask=s_valid, other=0.0).to(tl.float32)  # PROJ_WO_B
        s_eff_scale = s_scale * s_peft
        s_active = s_valid & (s_eff_rank > 0) & (s_eff_scale != 0.0)
        if not p_active and not s_active:
            return
    else:
        if not p_active:
            return

    if HAS_DELTA_MID:
        if HAS_PRIMARY_WO_A:
            p_ra = tl.where(p_valid, tl.load(ActiveMaskPtr + p_meta_base + 3, mask=p_valid, other=0).to(tl.int32), 0)  # PROJ_WO_A
            p_pa = tl.load(PeftScalePtr + p_meta_base + 3, mask=p_valid, other=0.0).to(tl.float32)  # PROJ_WO_A
            wo_a_active = p_valid & (p_ra > 0) & ((p_scale * p_pa) != 0.0)
        if HAS_SPAN and HAS_SPAN_WO_A:
            s_ra = tl.where(s_valid, tl.load(ActiveMaskPtr + s_meta_base + 3, mask=s_valid, other=0).to(tl.int32), 0)  # PROJ_WO_A
            s_pa = tl.load(PeftScalePtr + s_meta_base + 3, mask=s_valid, other=0.0).to(tl.float32)  # PROJ_WO_A
            s_a_active = s_valid & (s_ra > 0) & ((s_scale * s_pa) != 0.0)
            wo_a_active = (wo_a_active | s_a_active) if HAS_PRIMARY_WO_A else s_a_active

    r_offs = tl.arange(0, BLOCK_R)
    p_r_mask = r_offs < p_eff_rank
    acc_p = tl.zeros((BLOCK_R,), dtype=tl.float32)
    a_p_base = APtr + p_safe_slot * a_slot_stride + tl.cast(a_layer_offset, tl.int64) * a_layer_stride
    if HAS_SPAN:
        s_r_mask = r_offs < s_eff_rank
        acc_s = tl.zeros((BLOCK_R,), dtype=tl.float32)
        a_s_base = APtr + s_safe_slot * a_slot_stride + tl.cast(a_layer_offset, tl.int64) * a_layer_stride
    for k0 in range(0, MID_DIM, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < MID_DIM
        if MID_MODE == 0:
            mv = tl.load(MidPtr + m * mid_row_stride + k_offs * mid_col_stride, mask=k_mask, other=0.0).to(tl.float32)
        elif MID_MODE == 1:
            g = k_offs // GROUP_RANK
            c = k_offs % GROUP_RANK
            mv = tl.load(
                MidPtr + m * mid_row_stride + c * mid_col_stride + g * mid_group_stride,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            mq = tl.load(MidPtr + m * mid_row_stride + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            kb = k_offs // 32
            if MID_MODE == 2:
                m_tile = m // 128
                m_inner = m % 128
                r32 = m_inner % 32
                r4 = m_inner // 32
                k_tile = kb // 4
                k4 = kb % 4
                sc_idx = ((((m_tile * MID_K_TILES + k_tile) * 32 + r32) * 4 + r4) * 4 + k4)
                sc_u8 = tl.load(MidScalePtr + sc_idx, mask=k_mask, other=127)
            else:
                sc_u8 = tl.load(MidScalePtr + m * mid_scale_row_stride + kb, mask=k_mask, other=127)
            mv = mq * _ue8m0_to_f32(sc_u8)
        if HAS_DELTA_MID:
            if wo_a_active:
                mv = mv + tl.load(DeltaMidPtr + m * dm_row_stride + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        if p_active:
            av = tl.load(
                a_p_base + k_offs[:, None] * a_k_stride + r_offs[None, :],
                mask=k_mask[:, None] & p_r_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_p += tl.sum(mv[:, None] * av, axis=0)
        if HAS_SPAN:
            if s_active:
                av_s = tl.load(
                    a_s_base + k_offs[:, None] * a_k_stride + r_offs[None, :],
                    mask=k_mask[:, None] & s_r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_s += tl.sum(mv[:, None] * av_s, axis=0)
    if p_active:
        tl.store(HPtr + m * h_row_stride + r_offs, acc_p * p_eff_scale, mask=p_r_mask)
    if HAS_SPAN:
        if s_active:
            tl.store(H2Ptr + m * h2_row_stride + r_offs, acc_s * s_eff_scale, mask=s_r_mask)


@triton.jit
def _lora_wo_b_dual_stage1_kernel(
    GatePtr,
    ActiveMaskPtr,
    PeftScalePtr,
    TokenSlotsPtr,
    TokenScalesPtr,
    PrimaryGatePtr,
    PrimarySlotsPtr,
    PrimaryScalesPtr,
    DeltaMid1Ptr,
    SpanGatePtr,
    SpanSlotsPtr,
    SpanScalesPtr,
    DeltaMid2Ptr,
    MidPtr,
    MidScalePtr,
    APtr,
    HPtr,
    mid_row_stride,
    mid_col_stride,
    mid_group_stride,
    mid_scale_row_stride,
    dm1_row_stride,
    dm2_row_stride,
    a_slot_stride,
    a_layer_stride,
    a_k_stride,
    mask_slot_stride,
    h_row_stride,
    layer_offset,
    a_layer_offset,
    NUM_SLOTS: tl.constexpr,
    MID_DIM: tl.constexpr,
    GROUP_RANK: tl.constexpr,
    MID_K_TILES: tl.constexpr,
    MID_MODE: tl.constexpr,
    HAS_DELTA_MID_1: tl.constexpr,
    HAS_DELTA_MID_2: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Dual-slot ``wo_b`` stage 1 reading ``mid_base + delta_mid_1 + delta_mid_2`` with exact gating."""
    if tl.load(GatePtr) == 0:
        return
    m = tl.program_id(0).to(tl.int64)
    slot = tl.load(TokenSlotsPtr + m).to(tl.int32)
    scale = tl.load(TokenScalesPtr + m).to(tl.float32)
    if slot < 0 or slot >= NUM_SLOTS or scale == 0.0:
        return
    meta_b = slot.to(tl.int64) * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + 4  # PROJ_WO_B
    eff_rank = tl.load(ActiveMaskPtr + meta_b).to(tl.int32)
    if eff_rank <= 0:
        return
    peft_scale = tl.load(PeftScalePtr + meta_b).to(tl.float32)
    eff_scale = scale * peft_scale
    if eff_scale == 0.0:
        return

    if HAS_DELTA_MID_1:
        p_gate_on = tl.load(PrimaryGatePtr).to(tl.int32) != 0
        p_slot = tl.load(PrimarySlotsPtr + m, mask=p_gate_on, other=-1).to(tl.int32)
        p_scale = tl.load(PrimaryScalesPtr + m, mask=p_gate_on, other=0.0).to(tl.float32)
        p_valid = p_gate_on & (p_slot >= 0) & (p_slot < NUM_SLOTS) & (p_scale != 0.0)
        p_safe_slot = tl.where(p_valid, p_slot, 0).to(tl.int64)
        meta_a1 = p_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + 3  # PROJ_WO_A
        p_ra = tl.where(p_valid, tl.load(ActiveMaskPtr + meta_a1, mask=p_valid, other=0).to(tl.int32), 0)
        p_pa = tl.load(PeftScalePtr + meta_a1, mask=p_valid, other=0.0).to(tl.float32)
        wo_a_1_active = p_valid & (p_ra > 0) & ((p_scale * p_pa) != 0.0)

    if HAS_DELTA_MID_2:
        s_gate_on = tl.load(SpanGatePtr).to(tl.int32) != 0
        s_slot = tl.load(SpanSlotsPtr + m, mask=s_gate_on, other=-1).to(tl.int32)
        s_scale = tl.load(SpanScalesPtr + m, mask=s_gate_on, other=0.0).to(tl.float32)
        s_valid = s_gate_on & (s_slot >= 0) & (s_slot < NUM_SLOTS) & (s_scale != 0.0)
        s_safe_slot = tl.where(s_valid, s_slot, 0).to(tl.int64)
        meta_a2 = s_safe_slot * mask_slot_stride + tl.cast(layer_offset, tl.int64) * 8 + 3  # PROJ_WO_A
        s_ra = tl.where(s_valid, tl.load(ActiveMaskPtr + meta_a2, mask=s_valid, other=0).to(tl.int32), 0)
        s_pa = tl.load(PeftScalePtr + meta_a2, mask=s_valid, other=0.0).to(tl.float32)
        wo_a_2_active = s_valid & (s_ra > 0) & ((s_scale * s_pa) != 0.0)

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < eff_rank
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    a_base = APtr + slot.to(tl.int64) * a_slot_stride + tl.cast(a_layer_offset, tl.int64) * a_layer_stride
    for k0 in range(0, MID_DIM, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < MID_DIM
        if MID_MODE == 0:
            mv = tl.load(MidPtr + m * mid_row_stride + k_offs * mid_col_stride, mask=k_mask, other=0.0).to(tl.float32)
        elif MID_MODE == 1:
            g = k_offs // GROUP_RANK
            c = k_offs % GROUP_RANK
            mv = tl.load(
                MidPtr + m * mid_row_stride + c * mid_col_stride + g * mid_group_stride,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            mq = tl.load(MidPtr + m * mid_row_stride + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            kb = k_offs // 32
            if MID_MODE == 2:
                m_tile = m // 128
                m_inner = m % 128
                r32 = m_inner % 32
                r4 = m_inner // 32
                k_tile = kb // 4
                k4 = kb % 4
                sc_idx = ((((m_tile * MID_K_TILES + k_tile) * 32 + r32) * 4 + r4) * 4 + k4)
                sc_u8 = tl.load(MidScalePtr + sc_idx, mask=k_mask, other=127)
            else:
                sc_u8 = tl.load(MidScalePtr + m * mid_scale_row_stride + kb, mask=k_mask, other=127)
            mv = mq * _ue8m0_to_f32(sc_u8)
        if HAS_DELTA_MID_1:
            if wo_a_1_active:
                mv = mv + tl.load(DeltaMid1Ptr + m * dm1_row_stride + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        if HAS_DELTA_MID_2:
            if wo_a_2_active:
                mv = mv + tl.load(DeltaMid2Ptr + m * dm2_row_stride + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        av = tl.load(
            a_base + k_offs[:, None] * a_k_stride + r_offs[None, :],
            mask=k_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(mv[:, None] * av, axis=0)
    tl.store(HPtr + m * h_row_stride + r_offs, acc * eff_scale, mask=r_mask)


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU/reference helpers + public CUDA/CPU dispatch
# ---------------------------------------------------------------------------


def _normalize_mxfp8_scale_mma(
    scale_mma: torch.Tensor,
) -> tuple[torch.Tensor, int, int, int] | None:
    """Normalize CuTe 6D or physical storage 5D/6D MXFP8 ``scale_mma`` to flat swizzled uint8.

    Returns ``(flat_u8, groups, m_tiles, k_tiles)`` in canonical ``(L, M_tiles, K_tiles, 32, 4, 4)``
    contiguous byte order, or ``None`` if ``scale_mma`` is not a swizzled MMA tile layout.
    """
    sc_u8 = scale_mma.view(torch.uint8) if scale_mma.dtype != torch.uint8 else scale_mma
    if sc_u8.ndim == 6 and sc_u8.shape[:2] == (32, 4) and sc_u8.shape[3] == 4:
        # CuTe MMA view: (32, 4, M_tiles, 4, K_tiles, L) -> (L, M_tiles, K_tiles, 32, 4, 4).
        groups = int(sc_u8.shape[5])
        m_tiles = int(sc_u8.shape[2])
        k_tiles = int(sc_u8.shape[4])
        flat = sc_u8.permute(5, 2, 4, 0, 1, 3).contiguous().reshape(-1)
        return flat, groups, m_tiles, k_tiles
    if sc_u8.ndim == 6 and sc_u8.shape[3:] == (32, 4, 4):
        # Physical dense_rows_storage_shapes layout: (L, M_tiles, K_tiles, 32, 4, 4).
        groups = int(sc_u8.shape[0])
        m_tiles = int(sc_u8.shape[1])
        k_tiles = int(sc_u8.shape[2])
        flat = sc_u8.contiguous().reshape(-1)
        return flat, groups, m_tiles, k_tiles
    if sc_u8.ndim == 5 and sc_u8.shape[2:] == (32, 4, 4):
        # Physical 5D layout without leading group dim: (M_tiles, K_tiles, 32, 4, 4).
        m_tiles = int(sc_u8.shape[0])
        k_tiles = int(sc_u8.shape[1])
        flat = sc_u8.contiguous().reshape(-1)
        return flat, 1, m_tiles, k_tiles
    return None


def _dequantize_mxfp8_cpu(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize 2D MXFP8 ``[M, K]`` with row-major ``[1, M, K/32]`` or swizzled ``scale_mma``."""
    v2 = values[:, :, 0] if values.ndim == 3 and values.shape[2] == 1 else values
    if v2.ndim != 2:
        raise ValueError(f"expected 2D MXFP8 values, got shape {tuple(values.shape)}")
    m, k = v2.shape
    sc_u8 = scales.view(torch.uint8) if scales.dtype != torch.uint8 else scales
    norm = _normalize_mxfp8_scale_mma(sc_u8)
    if norm is not None:
        flat, groups, m_tiles, k_tiles = norm
        # (L, M_tiles, K_tiles, r32, r4, k4) -> (L, M_tiles, r4, r32, K_tiles, k4) -> [L, M_tiles*128, K_tiles*4]
        sc_rows = (
            flat.view(groups, m_tiles, k_tiles, 32, 4, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .contiguous()
            .view(groups, m_tiles * 128, k_tiles * 4)[0, :m, : k // 32]
        )
    elif sc_u8.ndim == 3 and sc_u8.shape[0] == 1:
        sc_rows = sc_u8[0, :m, : k // 32]
    elif sc_u8.ndim == 2:
        sc_rows = sc_u8[:m, : k // 32]
    else:
        raise ValueError(f"unsupported MXFP8 scale shape {tuple(scales.shape)}")
    sc_i32 = sc_rows.to(torch.int32)
    scale_f32 = torch.where(
        sc_i32 == 0,
        torch.full_like(sc_i32, 5.877471754111438e-39, dtype=torch.float32),
        (sc_i32 << 23).view(torch.float32),
    )
    return v2.float() * scale_f32.repeat_interleave(32, dim=1)


def _swiglu_cpu(
    gate_up: torch.Tensor,
    *,
    swiglu_limit: float = float("inf"),
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> torch.Tensor:
    width = gate_up.shape[1] // 2
    gate = gate_up[:, :width].to(torch.bfloat16).float()
    up = gate_up[:, width:].to(torch.bfloat16).float()
    has_limit = math.isfinite(swiglu_limit)
    if has_limit:
        if not clamp_after_silu:
            gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    act = gate * torch.sigmoid(gate * swiglu_alpha if swiglu_alpha != 1.0 else gate)
    if has_limit and clamp_after_silu:
        act = act.clamp(max=swiglu_limit)
    if round_silu:
        act = act.to(torch.bfloat16).float()
    if swiglu_beta != 0.0:
        up = up + swiglu_beta
    return (act * up).to(torch.bfloat16).float()


def _rotate_pairs_f32(
    tensor: torch.Tensor,
    layer_angles: torch.Tensor,
    *,
    split_angles: bool = True,
    inverse: bool = False,
    nope_dim: int = 448,
) -> torch.Tensor:
    """Apply exact DeepSeek V4.1 interleaved 64-dim RoPE rotation in FP32."""
    out = tensor.clone()
    if split_angles:
        cos = layer_angles[:, :32].float()
        sin = layer_angles[:, 32:64].float()
    else:
        cos = layer_angles[:, :, 0].float()
        sin = layer_angles[:, :, 1].float()
    if inverse:
        sin = -sin
    if out.ndim == 3:
        cos = cos[:, None, :]
        sin = sin[:, None, :]
    rope = out[..., nope_dim : nope_dim + 64].float()
    a = rope[..., 0::2]
    b = rope[..., 1::2]
    rot = torch.empty_like(rope)
    rot[..., 0::2] = a * cos - b * sin
    rot[..., 1::2] = a * sin + b * cos
    out[..., nope_dim : nope_dim + 64] = rot.to(out.dtype)
    return out


def _validate_lora_call(
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    rows: int,
    device: torch.device,
) -> int:
    layer_offset = buffers.config.layer_offset(layer_idx)
    if token_slots.shape != (rows,) or token_slots.dtype != torch.int32:
        raise ValueError(f"token_slots must be int32[{rows}], got {token_slots.dtype}{tuple(token_slots.shape)}")
    if token_scales.shape != (rows,) or token_scales.dtype != torch.float32:
        raise ValueError(f"token_scales must be float32[{rows}], got {token_scales.dtype}{tuple(token_scales.shape)}")
    if token_slots.device != device or token_scales.device != device:
        raise ValueError("token_slots and token_scales must reside on the output device")
    if buffers.lora_global_active.device != device:
        raise ValueError("LoRA overlay buffers must reside on the output device")
    return layer_offset


def _ab_layer_offsets(
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    proj_id: int,
    *,
    full: bool,
) -> tuple[int, int, int]:
    """Return ``(meta_layer_offset, a_layer_offset, b_layer_offset)``."""
    meta_off = buffers.config.layer_offset(layer_idx)
    if not full:
        return meta_off, meta_off, meta_off
    rsa_off = buffers.rsa_layer_offset(layer_idx)
    if proj_id == PROJ_WQ_B:
        # wq_b_full reuses replicated lora_wq_b_a[K, L, 1280, R] and uses lora_wq_b_full_b[K, L_rsa, R, 32768].
        return meta_off, meta_off, rsa_off
    if proj_id in (PROJ_WO_A, PROJ_WO_B):
        return meta_off, rsa_off, rsa_off
    return meta_off, meta_off, meta_off


def _prepare_mxfp8_x_scale(
    x_scale_rows: torch.Tensor | None,
    x_scale_mma: torch.Tensor | None,
    rows: int,
    dummy: torch.Tensor,
) -> tuple[torch.Tensor, int, int, bool, bool]:
    """Return ``(scale_ptr, scale_row_stride, k_tiles, has_scale, swizzled)`` for 2D MXFP8 ``x``.

    Always prefers ``x_scale_mma`` over ``x_scale_rows`` when both are present, because
    ``b12x`` MXFP8 quantizers frequently run with ``write_scale_rows=False`` and leave a
    minimal ``(1, 1)`` or unwritten placeholder in ``scale_rows``.
    """
    if x_scale_mma is not None:
        norm = _normalize_mxfp8_scale_mma(x_scale_mma)
        if norm is not None:
            sc_flat, _groups, _m_tiles, k_tiles = norm
            return sc_flat, 0, k_tiles, True, True
        sc_u8 = x_scale_mma.view(torch.uint8)
        sc_2d = sc_u8.reshape(rows, -1).contiguous()
        return sc_2d, sc_2d.stride(0), 0, True, False
    if x_scale_rows is not None:
        sc_u8 = x_scale_rows.view(torch.uint8)
        if sc_u8.numel() < rows:
            raise ValueError(
                f"x_scale_rows placeholder shape {tuple(x_scale_rows.shape)} is too small for {rows} rows; pass x_scale_mma"
            )
        sc_2d = sc_u8.reshape(rows, -1).contiguous()
        return sc_2d, sc_2d.stride(0), 0, True, False
    return dummy, 0, 0, False, False


def _dequantize_grouped_mxfp8_cpu(
    values: torch.Tensor,
    scale_rows: torch.Tensor | None,
    scale_mma: torch.Tensor | None,
) -> torch.Tensor:
    """Dequantize grouped ``[M, GW, G]`` (or flat ``[M, G*GW]``) MXFP8 into ``float32[M, G*GW]``."""
    if values.ndim == 2:
        sc = scale_mma if scale_mma is not None else scale_rows
        if sc is None:
            raise ValueError("grouped MXFP8 dequantization requires scale_rows or scale_mma")
        return _dequantize_mxfp8_cpu(values, sc)
    if values.ndim != 3:
        raise ValueError(f"unsupported grouped MXFP8 values shape {tuple(values.shape)}")
    m, gw, groups = values.shape
    kb = gw // 32
    if scale_mma is not None:
        norm = _normalize_mxfp8_scale_mma(scale_mma)
        if norm is not None:
            flat, sc_groups, m_tiles, k_tiles = norm
            sc_gm = (
                flat.view(sc_groups, m_tiles, k_tiles, 32, 4, 4)
                .permute(0, 1, 4, 3, 2, 5)
                .contiguous()
                .view(sc_groups, m_tiles * 128, k_tiles * 4)[:groups, :m, :kb]
            )
        else:
            raise ValueError(f"unsupported grouped MXFP8 scale_mma shape {tuple(scale_mma.shape)}")
    elif scale_rows is not None:
        sc_u8 = scale_rows.view(torch.uint8)
        if sc_u8.ndim == 3 and sc_u8.shape[0] == groups:
            sc_gm = sc_u8[:, :m, :kb]
        elif sc_u8.ndim == 3 and sc_u8.shape[0] == 1 and groups == 1:
            sc_gm = sc_u8[:, :m, :kb]
        else:
            raise ValueError(f"unsupported grouped MXFP8 scale_rows shape {tuple(scale_rows.shape)}")
    else:
        raise ValueError("grouped MXFP8 dequantization requires scale_rows or scale_mma")
    sc_i32 = sc_gm.to(torch.int32)
    scale_f32 = torch.where(
        sc_i32 == 0,
        torch.full_like(sc_i32, 5.877471754111438e-39, dtype=torch.float32),
        (sc_i32 << 23).view(torch.float32),
    )
    # values logical [M, GW, G] -> [G, M, GW] -> scale -> [M, G * GW]
    v_gm = values.permute(2, 0, 1).float()
    deq = v_gm * scale_f32.repeat_interleave(32, dim=2)
    return deq.permute(1, 0, 2).contiguous().reshape(m, groups * gw)


def _apply_lora_linear_cpu(
    out: torch.Tensor,
    x: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    proj_id: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    full: bool = False,
    x_scale_rows: torch.Tensor | None = None,
    x_scale_mma: torch.Tensor | None = None,
    gate_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    if int(buffers.lora_global_active[0].item()) == 0:
        return out
    if gate_flag is not None and int(gate_flag[0].item()) == 0:
        return out
    meta_off, a_off, b_off = _ab_layer_offsets(buffers, layer_idx, proj_id, full=full)
    a_buf, b_buf = buffers.proj_ab(proj_id, full=full)
    x_scale = x_scale_mma if x_scale_mma is not None else x_scale_rows
    x_f32 = _dequantize_mxfp8_cpu(x, x_scale) if x_scale is not None else None
    num_slots = buffers.config.slots
    rows = out.shape[0]
    for m in range(rows):
        slot = int(token_slots[m].item())
        scale = float(token_scales[m].item())
        if slot < 0 or slot >= num_slots or scale == 0.0:
            continue
        eff_rank = int(buffers.lora_active_mask[slot, meta_off, proj_id].item())
        if eff_rank <= 0:
            continue
        peft_scale = float(buffers.lora_slot_peft_scale[slot, meta_off, proj_id].item())
        eff_scale = scale * peft_scale
        if eff_scale == 0.0:
            continue
        xm = x_f32[m] if x_f32 is not None else x[m].float()
        a_mat = a_buf[slot, a_off, :, :eff_rank].float()
        b_mat = b_buf[slot, b_off, :eff_rank, :].float()
        delta = (xm @ a_mat) @ b_mat * eff_scale
        out[m].copy_((out[m].float() + delta).to(out.dtype))
    return out


def _apply_lora_linear_single(
    out: torch.Tensor,
    x: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    proj_id: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    full: bool = False,
    x_scale_rows: torch.Tensor | None = None,
    x_scale_mma: torch.Tensor | None = None,
    gate_ptr: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, n_out = out.shape
    k_in = x.shape[1]
    _validate_lora_call(buffers, layer_idx, token_slots, token_scales, rows, out.device)
    has_span = span_token_slots is not None and span_token_scales is not None
    if has_span:
        assert span_token_slots is not None and span_token_scales is not None
        _validate_lora_call(buffers, layer_idx, span_token_slots, span_token_scales, rows, out.device)
        span_gate = _validate_span_gate(buffers, span_active_flag)
    else:
        span_gate = None
    meta_off, a_off, b_off = _ab_layer_offsets(buffers, layer_idx, proj_id, full=full)
    a_buf, b_buf = buffers.proj_ab(proj_id, full=full)
    if a_buf.shape[2] != k_in or b_buf.shape[3] != n_out:
        raise ValueError(
            f"LoRA projection {LORA_PROJECTION_NAMES[proj_id]} shape mismatch: "
            f"x/out={(k_in, n_out)}, A/B={(a_buf.shape[2], b_buf.shape[3])}"
        )
    if rows == 0:
        return out
    if out.device.type != "cuda":
        _apply_lora_linear_cpu(
            out,
            x,
            buffers,
            layer_idx,
            proj_id,
            token_slots,
            token_scales,
            full=full,
            x_scale_rows=x_scale_rows,
            x_scale_mma=x_scale_mma,
            gate_flag=gate_ptr,
        )
        if has_span:
            assert span_token_slots is not None and span_token_scales is not None
            _apply_lora_linear_cpu(
                out,
                x,
                buffers,
                layer_idx,
                proj_id,
                span_token_slots,
                span_token_scales,
                full=full,
                x_scale_rows=x_scale_rows,
                x_scale_mma=x_scale_mma,
                gate_flag=span_gate,
            )
        return out

    active_gate = buffers.lora_global_active if gate_ptr is None else gate_ptr
    max_rank = buffers.config.max_rank
    block_r = max(16, triton.next_power_of_2(max_rank))
    h_buf = torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
    h2_buf = (
        torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
        if has_span
        else torch.empty((1, 1), dtype=torch.float32, device=out.device)
    )
    x_sc_ptr, x_sc_stride, x_k_tiles, has_x_scale, swizzled_x = _prepare_mxfp8_x_scale(
        x_scale_rows, x_scale_mma, rows, buffers.lora_global_active
    )
    torch.library.wrap_triton(_lora_stage1_kernel)[(rows,)](
        active_gate,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        token_slots,
        token_scales,
        x,
        x_sc_ptr,
        a_buf,
        h_buf,
        x.stride(0),
        x_sc_stride,
        a_buf.stride(0),
        a_buf.stride(1),
        a_buf.stride(2),
        buffers.lora_active_mask.stride(0),
        h_buf.stride(0),
        meta_off,
        a_off,
        proj_id,
        NUM_SLOTS=buffers.config.slots,
        K_IN=k_in,
        BLOCK_K=128,
        BLOCK_R=block_r,
        HAS_X_SCALE=has_x_scale,
        SWIZZLED_X_SCALE=swizzled_x,
        X_K_TILES=x_k_tiles,
        SpanGatePtr=span_gate if has_span else buffers.lora_global_active,
        SpanSlotsPtr=span_token_slots if has_span else token_slots,
        SpanScalesPtr=span_token_scales if has_span else token_scales,
        H2Ptr=h2_buf,
        h2_row_stride=h2_buf.stride(0) if has_span else 0,
        HAS_SPAN=has_span,
        num_warps=4,
    )
    block_n = 64
    torch.library.wrap_triton(_lora_stage2_add_kernel)[(rows, triton.cdiv(n_out, block_n))](
        active_gate,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        token_slots,
        token_scales,
        h_buf,
        b_buf,
        out,
        h_buf.stride(0),
        b_buf.stride(0),
        b_buf.stride(1),
        b_buf.stride(2),
        out.stride(0),
        buffers.lora_active_mask.stride(0),
        meta_off,
        b_off,
        proj_id,
        NUM_SLOTS=buffers.config.slots,
        N_OUT=n_out,
        BLOCK_R=block_r,
        BLOCK_N=block_n,
        SpanGatePtr=span_gate if has_span else buffers.lora_global_active,
        SpanSlotsPtr=span_token_slots if has_span else token_slots,
        SpanScalesPtr=span_token_scales if has_span else token_scales,
        H2Ptr=h2_buf,
        h2_row_stride=h2_buf.stride(0) if has_span else 0,
        HAS_SPAN=has_span,
        num_warps=4,
    )
    return out


def apply_lora_linear(
    out: torch.Tensor,
    x: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    proj_id: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    full: bool = False,
    x_scale_rows: torch.Tensor | None = None,
    x_scale_mma: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place gated LoRA update ``out += scale * peft_scale * ((x @ A) @ B)`` (plus optional span slot)."""
    if out.ndim != 2 or x.ndim != 2 or out.shape[0] != x.shape[0]:
        raise ValueError("apply_lora_linear expects 2D out [M, N] and x [M, K] with matching rows")
    if out.stride(1) != 1 or x.stride(1) != 1:
        raise ValueError("apply_lora_linear requires unit inner stride on out and x")
    return _apply_lora_linear_single(
        out,
        x,
        buffers,
        layer_idx,
        proj_id,
        token_slots,
        token_scales,
        full=full,
        x_scale_rows=x_scale_rows,
        x_scale_mma=x_scale_mma,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_active_flag=span_active_flag,
    )


def _apply_lora_dual_linear_single(
    out: torch.Tensor,
    x: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    proj_id_0: int,
    proj_id_1: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    x_scale_rows: torch.Tensor | None = None,
    x_scale_mma: torch.Tensor | None = None,
    gate_ptr: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, total_out = out.shape
    k_in = x.shape[1]
    meta_off = _validate_lora_call(buffers, layer_idx, token_slots, token_scales, rows, out.device)
    has_span = span_token_slots is not None and span_token_scales is not None
    if has_span:
        assert span_token_slots is not None and span_token_scales is not None
        _validate_lora_call(buffers, layer_idx, span_token_slots, span_token_scales, rows, out.device)
        span_gate = _validate_span_gate(buffers, span_active_flag)
    else:
        span_gate = None
    a0, b0 = buffers.proj_ab(proj_id_0)
    a1, b1 = buffers.proj_ab(proj_id_1)
    n0 = int(b0.shape[3])
    n1 = int(b1.shape[3])
    if a0.shape[2] != k_in or a1.shape[2] != k_in or n0 + n1 != total_out:
        raise ValueError(
            f"dual LoRA shape mismatch for ({LORA_PROJECTION_NAMES[proj_id_0]}, "
            f"{LORA_PROJECTION_NAMES[proj_id_1]}): x/out={(k_in, total_out)}, expected K={a0.shape[2]}, N={n0 + n1}"
        )
    if rows == 0:
        return out
    if out.device.type != "cuda":
        _apply_lora_linear_cpu(
            out[:, :n0],
            x,
            buffers,
            layer_idx,
            proj_id_0,
            token_slots,
            token_scales,
            x_scale_rows=x_scale_rows,
            x_scale_mma=x_scale_mma,
            gate_flag=gate_ptr,
        )
        _apply_lora_linear_cpu(
            out[:, n0:],
            x,
            buffers,
            layer_idx,
            proj_id_1,
            token_slots,
            token_scales,
            x_scale_rows=x_scale_rows,
            x_scale_mma=x_scale_mma,
            gate_flag=gate_ptr,
        )
        if has_span:
            assert span_token_slots is not None and span_token_scales is not None
            _apply_lora_linear_cpu(
                out[:, :n0],
                x,
                buffers,
                layer_idx,
                proj_id_0,
                span_token_slots,
                span_token_scales,
                x_scale_rows=x_scale_rows,
                x_scale_mma=x_scale_mma,
                gate_flag=span_gate,
            )
            _apply_lora_linear_cpu(
                out[:, n0:],
                x,
                buffers,
                layer_idx,
                proj_id_1,
                span_token_slots,
                span_token_scales,
                x_scale_rows=x_scale_rows,
                x_scale_mma=x_scale_mma,
                gate_flag=span_gate,
            )
        return out

    block_n = 64 if (n0 % 64 == 0 and n1 % 64 == 0) else (32 if (n0 % 32 == 0 and n1 % 32 == 0) else 16)
    if n0 % block_n != 0:
        _apply_lora_linear_single(
            out[:, :n0], x, buffers, layer_idx, proj_id_0, token_slots, token_scales,
            x_scale_rows=x_scale_rows, x_scale_mma=x_scale_mma, gate_ptr=gate_ptr,
            span_token_slots=span_token_slots, span_token_scales=span_token_scales,
            span_active_flag=span_active_flag,
        )
        _apply_lora_linear_single(
            out[:, n0:], x, buffers, layer_idx, proj_id_1, token_slots, token_scales,
            x_scale_rows=x_scale_rows, x_scale_mma=x_scale_mma, gate_ptr=gate_ptr,
            span_token_slots=span_token_slots, span_token_scales=span_token_scales,
            span_active_flag=span_active_flag,
        )
        return out

    active_gate = buffers.lora_global_active if gate_ptr is None else gate_ptr
    max_rank = buffers.config.max_rank
    block_r = max(16, triton.next_power_of_2(max_rank))
    h0 = torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
    h1 = torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
    h0_s = (
        torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
        if has_span
        else torch.empty((1, 1), dtype=torch.float32, device=out.device)
    )
    h1_s = (
        torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
        if has_span
        else torch.empty((1, 1), dtype=torch.float32, device=out.device)
    )
    x_sc_ptr, x_sc_stride, x_k_tiles, has_x_scale, swizzled_x = _prepare_mxfp8_x_scale(
        x_scale_rows, x_scale_mma, rows, buffers.lora_global_active
    )
    torch.library.wrap_triton(_lora_dual_stage1_kernel)[(rows,)](
        active_gate,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        token_slots,
        token_scales,
        x,
        x_sc_ptr,
        a0,
        a1,
        h0,
        h1,
        x.stride(0),
        x_sc_stride,
        a0.stride(0),
        a0.stride(1),
        a0.stride(2),
        a1.stride(0),
        a1.stride(1),
        a1.stride(2),
        buffers.lora_active_mask.stride(0),
        h0.stride(0),
        h1.stride(0),
        meta_off,
        proj_id_0,
        proj_id_1,
        NUM_SLOTS=buffers.config.slots,
        K_IN=k_in,
        BLOCK_K=128,
        BLOCK_R=block_r,
        HAS_X_SCALE=has_x_scale,
        SWIZZLED_X_SCALE=swizzled_x,
        X_K_TILES=x_k_tiles,
        SpanGatePtr=span_gate if has_span else buffers.lora_global_active,
        SpanSlotsPtr=span_token_slots if has_span else token_slots,
        SpanScalesPtr=span_token_scales if has_span else token_scales,
        H0SPtr=h0_s,
        H1SPtr=h1_s,
        h0s_row_stride=h0_s.stride(0) if has_span else 0,
        h1s_row_stride=h1_s.stride(0) if has_span else 0,
        HAS_SPAN=has_span,
        num_warps=4,
    )
    torch.library.wrap_triton(_lora_dual_stage2_add_kernel)[(rows, triton.cdiv(total_out, block_n))](
        active_gate,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        token_slots,
        token_scales,
        h0,
        h1,
        b0,
        b1,
        out,
        h0.stride(0),
        h1.stride(0),
        b0.stride(0),
        b0.stride(1),
        b0.stride(2),
        b1.stride(0),
        b1.stride(1),
        b1.stride(2),
        out.stride(0),
        buffers.lora_active_mask.stride(0),
        meta_off,
        proj_id_0,
        proj_id_1,
        NUM_SLOTS=buffers.config.slots,
        N_OUT_0=n0,
        N_OUT_1=n1,
        BLOCK_R=block_r,
        BLOCK_N=block_n,
        SpanGatePtr=span_gate if has_span else buffers.lora_global_active,
        SpanSlotsPtr=span_token_slots if has_span else token_slots,
        SpanScalesPtr=span_token_scales if has_span else token_scales,
        H0SPtr=h0_s,
        H1SPtr=h1_s,
        h0s_row_stride=h0_s.stride(0) if has_span else 0,
        h1s_row_stride=h1_s.stride(0) if has_span else 0,
        HAS_SPAN=has_span,
        num_warps=4,
    )
    return out


def _apply_lora_dual_linear(
    out: torch.Tensor,
    x: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    proj_id_0: int,
    proj_id_1: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    x_scale_rows: torch.Tensor | None = None,
    x_scale_mma: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place single-gate dual-projection LoRA update into concatenated ``out[:, :N0] | out[:, N0:]``."""
    if out.ndim != 2 or x.ndim != 2 or out.shape[0] != x.shape[0]:
        raise ValueError("dual LoRA expects 2D out [M, N0+N1] and x [M, K] with matching rows")
    if out.stride(1) != 1 or x.stride(1) != 1:
        raise ValueError("dual LoRA requires unit inner stride on out and x")
    return _apply_lora_dual_linear_single(
        out,
        x,
        buffers,
        layer_idx,
        proj_id_0,
        proj_id_1,
        token_slots,
        token_scales,
        x_scale_rows=x_scale_rows,
        x_scale_mma=x_scale_mma,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_active_flag=span_active_flag,
    )


def apply_lora_qkv_a(
    projected: torch.Tensor,
    x: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    x_scale_rows: torch.Tensor | None = None,
    x_scale_mma: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place fused ``wq_a`` + ``wkv`` LoRA update into concatenated ``projected[:, :q_lora_rank + kv_dim]``."""
    return _apply_lora_dual_linear(
        projected,
        x,
        buffers,
        layer_idx,
        PROJ_WQ_A,
        PROJ_WKV,
        token_slots,
        token_scales,
        x_scale_rows=x_scale_rows,
        x_scale_mma=x_scale_mma,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_active_flag=span_active_flag,
    )


def apply_lora_shared_w13(
    gate_up: torch.Tensor,
    x: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    x_scale_rows: torch.Tensor | None = None,
    x_scale_mma: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place fused ``shared_w1`` + ``shared_w3`` LoRA update into concatenated ``gate_up``."""
    return _apply_lora_dual_linear(
        gate_up,
        x,
        buffers,
        layer_idx,
        PROJ_SHARED_W1,
        PROJ_SHARED_W3,
        token_slots,
        token_scales,
        x_scale_rows=x_scale_rows,
        x_scale_mma=x_scale_mma,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_active_flag=span_active_flag,
    )


def _apply_lora_q_b_single(
    query: torch.Tensor,
    query_low: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    fused_rope: bool = False,
    layer_angles: torch.Tensor | None = None,
    split_angles: bool = True,
    full: bool = False,
    x_scale_rows: torch.Tensor | None = None,
    x_scale_mma: torch.Tensor | None = None,
    gate_ptr: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, num_heads, head_dim = query.shape
    if not fused_rope:
        _apply_lora_linear_single(
            query.view(rows, num_heads * head_dim),
            query_low,
            buffers,
            layer_idx,
            PROJ_WQ_B,
            token_slots,
            token_scales,
            full=full,
            x_scale_rows=x_scale_rows,
            x_scale_mma=x_scale_mma,
            gate_ptr=gate_ptr,
            span_token_slots=span_token_slots,
            span_token_scales=span_token_scales,
            span_active_flag=span_active_flag,
        )
        return query
    if layer_angles is None:
        raise ValueError("apply_lora_q_b with fused_rope=True requires layer_angles")
    if layer_angles.shape[0] != rows:
        raise ValueError("layer_angles row count must match query rows")
    _validate_lora_call(buffers, layer_idx, token_slots, token_scales, rows, query.device)
    has_span = span_token_slots is not None and span_token_scales is not None
    if has_span:
        assert span_token_slots is not None and span_token_scales is not None
        _validate_lora_call(buffers, layer_idx, span_token_slots, span_token_scales, rows, query.device)
        span_gate = _validate_span_gate(buffers, span_active_flag)
    else:
        span_gate = None
    meta_off, a_off, b_off = _ab_layer_offsets(buffers, layer_idx, PROJ_WQ_B, full=full)
    a_buf, b_buf = buffers.proj_ab(PROJ_WQ_B, full=full)
    if a_buf.shape[2] != query_low.shape[1] or b_buf.shape[3] != num_heads * head_dim:
        raise ValueError("apply_lora_q_b buffer dimensions do not match query_low/query shapes")
    if rows == 0:
        return query

    nope_dim = head_dim - 64
    if query.device.type != "cuda":
        if int(buffers.lora_global_active[0].item()) == 0:
            return query
        if gate_ptr is not None and int(gate_ptr[0].item()) == 0:
            return query
        span_gate_on = has_span and (span_gate is None or int(span_gate[0].item()) != 0)
        x_scale = x_scale_mma if x_scale_mma is not None else x_scale_rows
        ql_f32 = _dequantize_mxfp8_cpu(query_low, x_scale) if x_scale is not None else None
        num_slots = buffers.config.slots
        for m in range(rows):
            delta_total: torch.Tensor | None = None
            passes: list[tuple[torch.Tensor, torch.Tensor]] = [(token_slots, token_scales)]
            if span_gate_on:
                assert span_token_slots is not None and span_token_scales is not None
                passes.append((span_token_slots, span_token_scales))
            ql_row = ql_f32[m] if ql_f32 is not None else query_low[m].float()
            for cur_slots, cur_scales in passes:
                slot = int(cur_slots[m].item())
                scale = float(cur_scales[m].item())
                if slot < 0 or slot >= num_slots or scale == 0.0:
                    continue
                eff_rank = int(buffers.lora_active_mask[slot, meta_off, PROJ_WQ_B].item())
                if eff_rank <= 0:
                    continue
                peft_scale = float(buffers.lora_slot_peft_scale[slot, meta_off, PROJ_WQ_B].item())
                eff_scale = scale * peft_scale
                if eff_scale == 0.0:
                    continue
                a_mat = a_buf[slot, a_off, :, :eff_rank].float()
                b_mat = b_buf[slot, b_off, :eff_rank, :].float()
                delta = ((ql_row @ a_mat) @ b_mat * eff_scale).view(1, num_heads, head_dim)
                delta_total = delta if delta_total is None else (delta_total + delta)
            if delta_total is not None:
                delta_rot = _rotate_pairs_f32(
                    delta_total,
                    layer_angles[m : m + 1],
                    split_angles=split_angles,
                    inverse=False,
                    nope_dim=nope_dim,
                )[0]
                query[m].copy_((query[m].float() + delta_rot).to(query.dtype))
        return query

    active_gate = buffers.lora_global_active if gate_ptr is None else gate_ptr
    max_rank = buffers.config.max_rank
    block_r = max(16, triton.next_power_of_2(max_rank))
    h_buf = torch.empty((rows, max_rank), dtype=torch.float32, device=query.device)
    h2_buf = (
        torch.empty((rows, max_rank), dtype=torch.float32, device=query.device)
        if has_span
        else torch.empty((1, 1), dtype=torch.float32, device=query.device)
    )
    x_sc_ptr, x_sc_stride, x_k_tiles, has_x_scale, swizzled_x = _prepare_mxfp8_x_scale(
        x_scale_rows, x_scale_mma, rows, buffers.lora_global_active
    )
    torch.library.wrap_triton(_lora_stage1_kernel)[(rows,)](
        active_gate,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        token_slots,
        token_scales,
        query_low,
        x_sc_ptr,
        a_buf,
        h_buf,
        query_low.stride(0),
        x_sc_stride,
        a_buf.stride(0),
        a_buf.stride(1),
        a_buf.stride(2),
        buffers.lora_active_mask.stride(0),
        h_buf.stride(0),
        meta_off,
        a_off,
        PROJ_WQ_B,
        NUM_SLOTS=buffers.config.slots,
        K_IN=query_low.shape[1],
        BLOCK_K=128,
        BLOCK_R=block_r,
        HAS_X_SCALE=has_x_scale,
        SWIZZLED_X_SCALE=swizzled_x,
        X_K_TILES=x_k_tiles,
        SpanGatePtr=span_gate if has_span else buffers.lora_global_active,
        SpanSlotsPtr=span_token_slots if has_span else token_slots,
        SpanScalesPtr=span_token_scales if has_span else token_scales,
        H2Ptr=h2_buf,
        h2_row_stride=h2_buf.stride(0) if has_span else 0,
        HAS_SPAN=has_span,
        num_warps=4,
    )
    angles_2d = layer_angles.reshape(rows, 64).contiguous()
    torch.library.wrap_triton(_lora_stage2_rope_add_kernel)[(rows, num_heads)](
        active_gate,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        token_slots,
        token_scales,
        h_buf,
        b_buf,
        angles_2d,
        query,
        h_buf.stride(0),
        b_buf.stride(0),
        b_buf.stride(1),
        b_buf.stride(2),
        angles_2d.stride(0),
        query.stride(0),
        query.stride(1),
        buffers.lora_active_mask.stride(0),
        meta_off,
        b_off,
        PROJ_WQ_B,
        NUM_SLOTS=buffers.config.slots,
        HEAD_DIM=head_dim,
        NOPE_DIM=nope_dim,
        ROPE_DIM=64,
        SPLIT_ANGLES=split_angles,
        BLOCK_R=block_r,
        BLOCK_NOPE=64,
        SpanGatePtr=span_gate if has_span else buffers.lora_global_active,
        SpanSlotsPtr=span_token_slots if has_span else token_slots,
        SpanScalesPtr=span_token_scales if has_span else token_scales,
        H2Ptr=h2_buf,
        h2_row_stride=h2_buf.stride(0) if has_span else 0,
        HAS_SPAN=has_span,
        num_warps=4,
    )
    return query


def apply_lora_q_b(
    query: torch.Tensor,
    query_low: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    fused_rope: bool = False,
    layer_angles: torch.Tensor | None = None,
    split_angles: bool = True,
    full: bool = False,
    x_scale_rows: torch.Tensor | None = None,
    x_scale_mma: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place gated ``wq_b`` LoRA update with exact RoPE linearity when ``fused_rope=True``."""
    if query.ndim != 3 or query.stride(-1) != 1:
        raise ValueError("apply_lora_q_b expects 3D query [M, heads, head_dim] with unit inner stride")
    if query.shape[2] < 64:
        raise ValueError(f"apply_lora_q_b requires head_dim >= 64, got {query.shape[2]}")
    return _apply_lora_q_b_single(
        query,
        query_low,
        buffers,
        layer_idx,
        token_slots,
        token_scales,
        fused_rope=fused_rope,
        layer_angles=layer_angles,
        split_angles=split_angles,
        full=full,
        x_scale_rows=x_scale_rows,
        x_scale_mma=x_scale_mma,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_active_flag=span_active_flag,
    )


def _apply_lora_swiglu_down_single(
    out: torch.Tensor,
    gate_up: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    swiglu_limit: float = float("inf"),
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    gate_ptr: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, hidden = out.shape
    width = gate_up.shape[1] // 2
    meta_off = _validate_lora_call(buffers, layer_idx, token_slots, token_scales, rows, out.device)
    has_span = span_token_slots is not None and span_token_scales is not None
    if has_span:
        assert span_token_slots is not None and span_token_scales is not None
        _validate_lora_call(buffers, layer_idx, span_token_slots, span_token_scales, rows, out.device)
        span_gate = _validate_span_gate(buffers, span_active_flag)
    else:
        span_gate = None
    a_buf, b_buf = buffers.proj_ab(PROJ_SHARED_W2)
    if a_buf.shape[2] != width or b_buf.shape[3] != hidden:
        raise ValueError(
            f"shared_w2 LoRA shape mismatch: gate_up half={width}, hidden={hidden}, "
            f"A/B={(a_buf.shape[2], b_buf.shape[3])}"
        )
    if rows == 0:
        return out
    if out.device.type != "cuda":
        if int(buffers.lora_global_active[0].item()) == 0:
            return out
        if gate_ptr is not None and int(gate_ptr[0].item()) == 0:
            return out
        span_gate_on = has_span and (span_gate is None or int(span_gate[0].item()) != 0)
        num_slots = buffers.config.slots
        for m in range(rows):
            passes: list[tuple[torch.Tensor, torch.Tensor]] = [(token_slots, token_scales)]
            if span_gate_on:
                assert span_token_slots is not None and span_token_scales is not None
                passes.append((span_token_slots, span_token_scales))
            act: torch.Tensor | None = None
            delta_total: torch.Tensor | None = None
            for cur_slots, cur_scales in passes:
                slot = int(cur_slots[m].item())
                scale = float(cur_scales[m].item())
                if slot < 0 or slot >= num_slots or scale == 0.0:
                    continue
                eff_rank = int(buffers.lora_active_mask[slot, meta_off, PROJ_SHARED_W2].item())
                if eff_rank <= 0:
                    continue
                peft_scale = float(buffers.lora_slot_peft_scale[slot, meta_off, PROJ_SHARED_W2].item())
                eff_scale = scale * peft_scale
                if eff_scale == 0.0:
                    continue
                if act is None:
                    act = _swiglu_cpu(
                        gate_up[m : m + 1],
                        swiglu_limit=swiglu_limit,
                        round_silu=round_silu,
                        clamp_after_silu=clamp_after_silu,
                        swiglu_alpha=swiglu_alpha,
                        swiglu_beta=swiglu_beta,
                    )[0]
                a_mat = a_buf[slot, meta_off, :, :eff_rank].float()
                b_mat = b_buf[slot, meta_off, :eff_rank, :].float()
                delta = (act @ a_mat) @ b_mat * eff_scale
                delta_total = delta if delta_total is None else (delta_total + delta)
            if delta_total is not None:
                out[m].copy_((out[m].float() + delta_total).to(out.dtype))
        return out

    active_gate = buffers.lora_global_active if gate_ptr is None else gate_ptr
    max_rank = buffers.config.max_rank
    block_r = max(16, triton.next_power_of_2(max_rank))
    has_limit = math.isfinite(swiglu_limit)
    h_buf = torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
    h2_buf = (
        torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
        if has_span
        else torch.empty((1, 1), dtype=torch.float32, device=out.device)
    )
    torch.library.wrap_triton(_lora_swiglu_stage1_kernel)[(rows,)](
        active_gate,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        token_slots,
        token_scales,
        gate_up,
        a_buf,
        h_buf,
        gate_up.stride(0),
        a_buf.stride(0),
        a_buf.stride(1),
        a_buf.stride(2),
        buffers.lora_active_mask.stride(0),
        h_buf.stride(0),
        meta_off,
        PROJ_SHARED_W2,
        float(swiglu_limit) if has_limit else 0.0,
        float(swiglu_alpha),
        float(swiglu_beta),
        NUM_SLOTS=buffers.config.slots,
        WIDTH=width,
        BLOCK_K=128,
        BLOCK_R=block_r,
        HAS_LIMIT=has_limit,
        ROUND_SILU=bool(round_silu),
        CLAMP_AFTER_SILU=bool(clamp_after_silu),
        HAS_ALPHA=float(swiglu_alpha) != 1.0,
        HAS_BETA=float(swiglu_beta) != 0.0,
        SpanGatePtr=span_gate if has_span else buffers.lora_global_active,
        SpanSlotsPtr=span_token_slots if has_span else token_slots,
        SpanScalesPtr=span_token_scales if has_span else token_scales,
        H2Ptr=h2_buf,
        h2_row_stride=h2_buf.stride(0) if has_span else 0,
        HAS_SPAN=has_span,
        num_warps=4,
    )
    block_n = 64
    torch.library.wrap_triton(_lora_stage2_add_kernel)[(rows, triton.cdiv(hidden, block_n))](
        active_gate,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        token_slots,
        token_scales,
        h_buf,
        b_buf,
        out,
        h_buf.stride(0),
        b_buf.stride(0),
        b_buf.stride(1),
        b_buf.stride(2),
        out.stride(0),
        buffers.lora_active_mask.stride(0),
        meta_off,
        meta_off,
        PROJ_SHARED_W2,
        NUM_SLOTS=buffers.config.slots,
        N_OUT=hidden,
        BLOCK_R=block_r,
        BLOCK_N=block_n,
        SpanGatePtr=span_gate if has_span else buffers.lora_global_active,
        SpanSlotsPtr=span_token_slots if has_span else token_slots,
        SpanScalesPtr=span_token_scales if has_span else token_scales,
        H2Ptr=h2_buf,
        h2_row_stride=h2_buf.stride(0) if has_span else 0,
        HAS_SPAN=has_span,
        num_warps=4,
    )
    return out


def apply_lora_swiglu_down(
    out: torch.Tensor,
    gate_up: torch.Tensor,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    swiglu_limit: float = float("inf"),
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place gated ``shared_w2`` LoRA update directly from fused ``gate_up``."""
    if out.ndim != 2 or gate_up.ndim != 2 or out.shape[0] != gate_up.shape[0]:
        raise ValueError("apply_lora_swiglu_down expects 2D out [M, H] and gate_up [M, 2*I]")
    if gate_up.shape[1] % 2 != 0:
        raise ValueError("gate_up width must be even")
    return _apply_lora_swiglu_down_single(
        out,
        gate_up,
        buffers,
        layer_idx,
        token_slots,
        token_scales,
        swiglu_limit=swiglu_limit,
        round_silu=round_silu,
        clamp_after_silu=clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_active_flag=span_active_flag,
    )


def extract_wo_mid_from_scratch(
    plan,
    scratch: torch.Tensor,
    tokens: int,
) -> tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
    """Extract the post-``wo_a`` intermediate view retained in ``b12x`` WO scratch.

    ``b12x.gemm.wo_projection`` keeps the ``wo_a`` intermediate intact after
    ``wo_b`` completes:
    - A16 TC-GEMV leaves contiguous BF16 ``tmp: [M, groups * rank]`` at byte 0.
    - Ordinary MXFP8 with ``quantize_c=False`` leaves strided BF16
      ``tmp: [M, rank, groups]`` with stride ``(rank, 1, M * rank)``.
    - Ordinary MXFP8 with ``quantize_c=True`` leaves MXFP8
      ``tmp_q: (values[M, groups * rank], scale_mma)``.
    """
    from b12x.preparation.types import require_prepared

    state = require_prepared(plan, "gemm.wo_projection", scratch.device)
    if getattr(state, "a16_wo_a", None) is not None:
        tmp, *_ = state._scratch_state._slice_a16_views(
            scratch, int(tokens), None, allocate_output=False
        )
        return tmp, None
    views = state._scratch_state._views_from_scratch(
        scratch=scratch, tokens=int(tokens), out=None, allocate_output=False
    )
    if views.tmp is not None:
        return views.tmp, None
    return None, (views.tmp_q.values, views.tmp_q.scale_mma)


def _dequantize_mid_bf16_cpu(
    mid_bf16: torch.Tensor | None,
    mid_mxfp8: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    if mid_bf16 is not None:
        if mid_bf16.ndim == 2:
            return mid_bf16.float()
        if mid_bf16.ndim == 3:
            # b12x ordinary WO tmp has logical shape [M, rank, groups] -> flatten as [M, groups * rank].
            return mid_bf16.permute(0, 2, 1).contiguous().reshape(mid_bf16.shape[0], -1).float()
        raise ValueError(f"unsupported mid_bf16 shape {tuple(mid_bf16.shape)}")
    if mid_mxfp8 is not None:
        return _dequantize_mxfp8_cpu(mid_mxfp8[0], mid_mxfp8[1])
    raise ValueError("apply_lora_wo_ab requires mid_bf16 or mid_mxfp8 when wo_b LoRA is active")


def _unpack_wob_weight_parts(wo_b_weight: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return ``(values, scale_tensor_or_None)`` for dense or MXFP8 ``wo_b`` weights."""
    if isinstance(wo_b_weight, torch.Tensor):
        return wo_b_weight, None
    if hasattr(wo_b_weight, "wo_b"):
        wo_b_weight = wo_b_weight.wo_b
    if hasattr(wo_b_weight, "values"):
        scale = (
            wo_b_weight.scale_mma
            if getattr(wo_b_weight, "scale_mma", None) is not None
            else getattr(wo_b_weight, "scale_rows", None)
        )
        return wo_b_weight.values, scale
    raise TypeError(f"unsupported wo_b_weight type {type(wo_b_weight).__name__}")


def _prepare_wo_a_mxfp8_args(
    x_q_values: torch.Tensor,
    x_q_scale_rows: torch.Tensor | None,
    x_q_scale_mma: torch.Tensor | None,
    rows: int,
):
    if x_q_values.ndim == 2:
        groups = 1
        group_width = int(x_q_values.shape[1])
        x_m_stride = x_q_values.stride(0)
        x_k_stride = x_q_values.stride(1)
        x_g_stride = 0
    elif x_q_values.ndim == 3:
        group_width = int(x_q_values.shape[1])
        groups = int(x_q_values.shape[2])
        x_m_stride = x_q_values.stride(0)
        x_k_stride = x_q_values.stride(1)
        x_g_stride = x_q_values.stride(2)
    else:
        raise ValueError(f"unsupported MXFP8 wo_a input shape {tuple(x_q_values.shape)}")

    if x_q_scale_mma is not None:
        norm = _normalize_mxfp8_scale_mma(x_q_scale_mma)
        if norm is not None:
            sc_ptr, _groups, x_m_tiles, x_k_tiles = norm
            sc_g_stride = 0
            sc_m_stride = 0
            swizzled = True
        else:
            sc_3d = x_q_scale_mma.view(torch.uint8).contiguous().reshape(groups, rows, -1)
            sc_ptr = sc_3d
            sc_g_stride = sc_3d.stride(0)
            sc_m_stride = sc_3d.stride(1)
            x_m_tiles = 0
            x_k_tiles = 0
            swizzled = False
    elif x_q_scale_rows is not None:
        sc_u8 = x_q_scale_rows.view(torch.uint8).contiguous()
        if sc_u8.ndim == 2:
            sc_u8 = sc_u8.unsqueeze(0)
        sc_ptr = sc_u8
        sc_g_stride = sc_u8.stride(0)
        sc_m_stride = sc_u8.stride(1)
        x_m_tiles = 0
        x_k_tiles = 0
        swizzled = False
    else:
        raise ValueError("compute_lora_wo_a_mxfp8_hidden requires x_q_scale_rows or x_q_scale_mma")

    return (
        groups,
        group_width,
        x_m_stride,
        x_k_stride,
        x_g_stride,
        sc_ptr,
        sc_g_stride,
        sc_m_stride,
        x_m_tiles,
        x_k_tiles,
        swizzled,
    )


def _launch_lora_wo_a_mxfp8_stage1_cuda(
    x_q_values: torch.Tensor,
    x_q_scale_rows: torch.Tensor | None,
    x_q_scale_mma: torch.Tensor | None,
    lora_global_active: torch.Tensor,
    lora_active_mask: torch.Tensor,
    lora_slot_peft_scale: torch.Tensor,
    wo_a_a: torch.Tensor,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    h_a: torch.Tensor,
    *,
    meta_off: int,
    a_a_off: int,
    num_slots: int,
    max_rank: int,
    extra_gate: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_gate: torch.Tensor | None = None,
    h_a2: torch.Tensor | None = None,
    use_wrap_triton: bool,
) -> None:
    rows = int(x_q_values.shape[0])
    if rows == 0:
        return
    (
        groups,
        group_width,
        x_m_stride,
        x_k_stride,
        x_g_stride,
        sc_ptr,
        sc_g_stride,
        sc_m_stride,
        x_m_tiles,
        x_k_tiles,
        swizzled,
    ) = _prepare_wo_a_mxfp8_args(x_q_values, x_q_scale_rows, x_q_scale_mma, rows)

    has_span = span_token_slots is not None and span_token_scales is not None
    eff_span_gate = span_gate if (has_span and span_gate is not None) else lora_global_active
    eff_span_slots = span_token_slots if has_span else token_slots
    eff_span_scales = span_token_scales if has_span else token_scales
    eff_h2 = h_a2 if (has_span and h_a2 is not None) else h_a
    block_r = max(16, triton.next_power_of_2(max_rank))
    kernel = (
        torch.library.wrap_triton(_lora_wo_a_mxfp8_stage1_kernel)
        if use_wrap_triton
        else _lora_wo_a_mxfp8_stage1_kernel
    )
    kernel[(rows,)](
        lora_global_active,
        lora_active_mask,
        lora_slot_peft_scale,
        token_slots,
        token_scales,
        x_q_values,
        sc_ptr,
        wo_a_a,
        h_a,
        x_m_stride,
        x_k_stride,
        x_g_stride,
        sc_g_stride,
        sc_m_stride,
        wo_a_a.stride(0),
        wo_a_a.stride(1),
        wo_a_a.stride(2),
        lora_active_mask.stride(0),
        h_a.stride(0),
        meta_off,
        a_a_off,
        NUM_SLOTS=num_slots,
        GROUPS=groups,
        GROUP_WIDTH=group_width,
        X_M_TILES=x_m_tiles,
        X_K_TILES=x_k_tiles,
        SWIZZLED_SCALE=swizzled,
        BLOCK_K=128,
        BLOCK_R=block_r,
        ExtraGatePtr=extra_gate if extra_gate is not None else lora_global_active,
        HAS_EXTRA_GATE=extra_gate is not None,
        SpanGatePtr=eff_span_gate,
        SpanSlotsPtr=eff_span_slots,
        SpanScalesPtr=eff_span_scales,
        H2Ptr=eff_h2,
        h2_row_stride=eff_h2.stride(0) if has_span else 0,
        HAS_SPAN=has_span,
        num_warps=4,
    )


def compute_lora_wo_a_mxfp8_hidden(
    x_q_values: torch.Tensor,
    x_q_scale_rows: torch.Tensor | None,
    x_q_scale_mma: torch.Tensor | None,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    full: bool = False,
    gate_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute gated stage-1 hidden ``h_a = (x_q @ A_oa) * eff_scale`` from MXFP8 pre-rotated ``wo_a`` input.

    On CUDA, scratch ``h_a`` is allocated with ``torch.empty`` (zero idle memset)
    because downstream stage-2 kernels read ``h_a[m, :eff_rank]`` strictly under
    the identical active guard that writes it.
    """
    rows = int(x_q_values.shape[0])
    _validate_lora_call(buffers, layer_idx, token_slots, token_scales, rows, x_q_values.device)
    extra_gate = _validate_span_gate(buffers, gate_flag) if gate_flag is not None else None
    meta_off, a_a_off, _ = _ab_layer_offsets(buffers, layer_idx, PROJ_WO_A, full=full)
    wo_a_a, _ = buffers.proj_ab(PROJ_WO_A, full=full)
    max_rank = buffers.config.max_rank
    if x_q_values.device.type != "cuda":
        h_a = torch.zeros((rows, max_rank), dtype=torch.float32, device=x_q_values.device)
        if rows == 0 or int(buffers.lora_global_active[0].item()) == 0:
            return h_a
        if extra_gate is not None and int(extra_gate[0].item()) == 0:
            return h_a
        x_f32 = _dequantize_grouped_mxfp8_cpu(x_q_values, x_q_scale_rows, x_q_scale_mma)
        num_slots = buffers.config.slots
        for m in range(rows):
            slot = int(token_slots[m].item())
            scale = float(token_scales[m].item())
            if slot < 0 or slot >= num_slots or scale == 0.0:
                continue
            eff_rank = int(buffers.lora_active_mask[slot, meta_off, PROJ_WO_A].item())
            if eff_rank <= 0:
                continue
            peft_scale = float(buffers.lora_slot_peft_scale[slot, meta_off, PROJ_WO_A].item())
            eff_scale = scale * peft_scale
            if eff_scale == 0.0:
                continue
            h_a[m, :eff_rank] = (x_f32[m] @ wo_a_a[slot, a_a_off, :, :eff_rank].float()) * eff_scale
        return h_a

    h_a = torch.empty((rows, max_rank), dtype=torch.float32, device=x_q_values.device)
    _launch_lora_wo_a_mxfp8_stage1_cuda(
        x_q_values,
        x_q_scale_rows,
        x_q_scale_mma,
        buffers.lora_global_active,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        wo_a_a,
        token_slots,
        token_scales,
        h_a,
        meta_off=meta_off,
        a_a_off=a_a_off,
        num_slots=buffers.config.slots,
        max_rank=max_rank,
        extra_gate=extra_gate,
        use_wrap_triton=True,
    )
    return h_a


def compute_lora_wo_a_mxfp8_hidden_pair(
    x_q_values: torch.Tensor,
    x_q_scale_rows: torch.Tensor | None,
    x_q_scale_mma: torch.Tensor | None,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    span_token_slots: torch.Tensor,
    span_token_scales: torch.Tensor,
    *,
    full: bool = False,
    span_active_flag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute primary and span ``wo_a`` MXFP8 stage-1 hiddens in ONE gated Triton launch (0 memsets)."""
    rows = int(x_q_values.shape[0])
    _validate_lora_call(buffers, layer_idx, token_slots, token_scales, rows, x_q_values.device)
    _validate_lora_call(buffers, layer_idx, span_token_slots, span_token_scales, rows, x_q_values.device)
    span_gate = _validate_span_gate(buffers, span_active_flag)
    if x_q_values.device.type != "cuda":
        h1 = compute_lora_wo_a_mxfp8_hidden(
            x_q_values, x_q_scale_rows, x_q_scale_mma, buffers, layer_idx, token_slots, token_scales, full=full
        )
        h2 = compute_lora_wo_a_mxfp8_hidden(
            x_q_values,
            x_q_scale_rows,
            x_q_scale_mma,
            buffers,
            layer_idx,
            span_token_slots,
            span_token_scales,
            full=full,
            gate_flag=span_gate,
        )
        return h1, h2

    meta_off, a_a_off, _ = _ab_layer_offsets(buffers, layer_idx, PROJ_WO_A, full=full)
    wo_a_a, _ = buffers.proj_ab(PROJ_WO_A, full=full)
    max_rank = buffers.config.max_rank
    h_a1 = torch.empty((rows, max_rank), dtype=torch.float32, device=x_q_values.device)
    h_a2 = torch.empty((rows, max_rank), dtype=torch.float32, device=x_q_values.device)
    _launch_lora_wo_a_mxfp8_stage1_cuda(
        x_q_values,
        x_q_scale_rows,
        x_q_scale_mma,
        buffers.lora_global_active,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        wo_a_a,
        token_slots,
        token_scales,
        h_a1,
        meta_off=meta_off,
        a_a_off=a_a_off,
        num_slots=buffers.config.slots,
        max_rank=max_rank,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_gate=span_gate,
        h_a2=h_a2,
        use_wrap_triton=True,
    )
    return h_a1, h_a2


@torch.library.custom_op(
    "flare::lora_prequantized_wo_a_from_scratch",
    mutates_args=("h_a", "h_a2"),
)
def _lora_prequantized_wo_a_from_scratch_op(
    scratch: torch.Tensor,
    lora_global_active: torch.Tensor,
    lora_active_mask: torch.Tensor,
    lora_slot_peft_scale: torch.Tensor,
    wo_a_a: torch.Tensor,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    h_a: torch.Tensor,
    h_a2: torch.Tensor,
    extra_gate: torch.Tensor | None,
    span_token_slots: torch.Tensor | None,
    span_token_scales: torch.Tensor | None,
    span_gate: torch.Tensor | None,
    rows: int,
    meta_off: int,
    a_a_off: int,
    num_slots: int,
    max_rank: int,
    plan_handle: int,
) -> None:
    from b12x.gemm import wo_projection
    from b12x.preparation import plan_from_handle

    plan = plan_from_handle(plan_handle)
    x_q_vals, x_q_smma = wo_projection.prequantized_x_q_views(plan, scratch=scratch, tokens=int(rows))
    _launch_lora_wo_a_mxfp8_stage1_cuda(
        x_q_vals,
        None,
        x_q_smma,
        lora_global_active,
        lora_active_mask,
        lora_slot_peft_scale,
        wo_a_a,
        token_slots,
        token_scales,
        h_a,
        meta_off=meta_off,
        a_a_off=a_a_off,
        num_slots=num_slots,
        max_rank=max_rank,
        extra_gate=extra_gate,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_gate=span_gate,
        h_a2=h_a2,
        use_wrap_triton=False,
    )


@_lora_prequantized_wo_a_from_scratch_op.register_fake
def _lora_prequantized_wo_a_from_scratch_op_fake(
    scratch,
    lora_global_active,
    lora_active_mask,
    lora_slot_peft_scale,
    wo_a_a,
    token_slots,
    token_scales,
    h_a,
    h_a2,
    extra_gate,
    span_token_slots,
    span_token_scales,
    span_gate,
    rows,
    meta_off,
    a_a_off,
    num_slots,
    max_rank,
    plan_handle,
) -> None:
    pass


def compute_lora_wo_a_mxfp8_from_scratch(
    scratch: torch.Tensor,
    plan,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    rows: int,
    *,
    full: bool = False,
    gate_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamo-safe ``wo_a`` MXFP8 stage-1 hidden capture directly from ``b12x`` WO scratch."""
    scratch_t = scratch[0] if isinstance(scratch, (tuple, list)) else scratch
    n_rows = int(rows)
    _validate_lora_call(buffers, layer_idx, token_slots, token_scales, n_rows, scratch_t.device)
    extra_gate = _validate_span_gate(buffers, gate_flag) if gate_flag is not None else None
    meta_off, a_a_off, _ = _ab_layer_offsets(buffers, layer_idx, PROJ_WO_A, full=full)
    wo_a_a, _ = buffers.proj_ab(PROJ_WO_A, full=full)
    max_rank = buffers.config.max_rank
    if n_rows == 0:
        return torch.empty((0, max_rank), dtype=torch.float32, device=scratch_t.device)
    if scratch_t.device.type != "cuda":
        from b12x.gemm import wo_projection

        x_q_vals, x_q_smma = wo_projection.prequantized_x_q_views(plan, scratch=scratch_t, tokens=n_rows)
        return compute_lora_wo_a_mxfp8_hidden(
            x_q_vals,
            None,
            x_q_smma,
            buffers,
            layer_idx,
            token_slots,
            token_scales,
            full=full,
            gate_flag=gate_flag,
        )
    h_a = torch.empty((n_rows, max_rank), dtype=torch.float32, device=scratch_t.device)
    h_a2_dummy = torch.empty((1, 1), dtype=torch.float32, device=scratch_t.device)
    _lora_prequantized_wo_a_from_scratch_op(
        scratch_t,
        buffers.lora_global_active,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        wo_a_a,
        token_slots,
        token_scales,
        h_a,
        h_a2_dummy,
        extra_gate,
        None,
        None,
        None,
        n_rows,
        meta_off,
        a_a_off,
        buffers.config.slots,
        max_rank,
        int(plan.handle),
    )
    return h_a


def compute_lora_wo_a_mxfp8_pair_from_scratch(
    scratch: torch.Tensor,
    plan,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    span_token_slots: torch.Tensor,
    span_token_scales: torch.Tensor,
    rows: int,
    *,
    full: bool = False,
    span_active_flag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamo-safe fused dual-slot ``wo_a`` MXFP8 stage-1 capture directly from ``b12x`` WO scratch."""
    scratch_t = scratch[0] if isinstance(scratch, (tuple, list)) else scratch
    n_rows = int(rows)
    _validate_lora_call(buffers, layer_idx, token_slots, token_scales, n_rows, scratch_t.device)
    _validate_lora_call(buffers, layer_idx, span_token_slots, span_token_scales, n_rows, scratch_t.device)
    span_gate = _validate_span_gate(buffers, span_active_flag)
    meta_off, a_a_off, _ = _ab_layer_offsets(buffers, layer_idx, PROJ_WO_A, full=full)
    wo_a_a, _ = buffers.proj_ab(PROJ_WO_A, full=full)
    max_rank = buffers.config.max_rank
    if n_rows == 0:
        return (
            torch.empty((0, max_rank), dtype=torch.float32, device=scratch_t.device),
            torch.empty((0, max_rank), dtype=torch.float32, device=scratch_t.device),
        )
    if scratch_t.device.type != "cuda":
        from b12x.gemm import wo_projection

        x_q_vals, x_q_smma = wo_projection.prequantized_x_q_views(plan, scratch=scratch_t, tokens=n_rows)
        return compute_lora_wo_a_mxfp8_hidden_pair(
            x_q_vals,
            None,
            x_q_smma,
            buffers,
            layer_idx,
            token_slots,
            token_scales,
            span_token_slots,
            span_token_scales,
            full=full,
            span_active_flag=span_active_flag,
        )
    h_a1 = torch.empty((n_rows, max_rank), dtype=torch.float32, device=scratch_t.device)
    h_a2 = torch.empty((n_rows, max_rank), dtype=torch.float32, device=scratch_t.device)
    _lora_prequantized_wo_a_from_scratch_op(
        scratch_t,
        buffers.lora_global_active,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        wo_a_a,
        token_slots,
        token_scales,
        h_a1,
        h_a2,
        None,
        span_token_slots,
        span_token_scales,
        span_gate,
        n_rows,
        meta_off,
        a_a_off,
        buffers.config.slots,
        max_rank,
        int(plan.handle),
    )
    return h_a1, h_a2


def _launch_lora_wo_ab_cuda(
    out: torch.Tensor,
    attended: torch.Tensor | None,
    lora_global_active: torch.Tensor,
    lora_active_mask: torch.Tensor,
    lora_slot_peft_scale: torch.Tensor,
    wo_a_a: torch.Tensor,
    wo_a_b: torch.Tensor,
    wo_b_a: torch.Tensor,
    wo_b_b: torch.Tensor,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    meta_off: int,
    a_a_off: int,
    b_a_off: int,
    a_b_off: int,
    b_b_off: int,
    num_slots: int,
    max_rank: int,
    layer_angles: torch.Tensor | None = None,
    split_angles: bool = True,
    mid_bf16: torch.Tensor | None = None,
    mid_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    wb_val: torch.Tensor | None = None,
    wb_sc: torch.Tensor | None = None,
    attended_mxfp8: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
    precomputed_wo_a_h: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_gate: torch.Tensor | None = None,
    precomputed_span_wo_a_h: torch.Tensor | None = None,
    h_a_buf: torch.Tensor | None = None,
    h_a2_buf: torch.Tensor | None = None,
    delta_mid_buf: torch.Tensor | None = None,
    h_b_buf: torch.Tensor | None = None,
    h_b2_buf: torch.Tensor | None = None,
    use_wrap_triton: bool = True,
) -> None:
    rows, hidden = out.shape
    local_mid = wo_b_a.shape[2]
    block_r = max(16, triton.next_power_of_2(max_rank))
    wrap = torch.library.wrap_triton if use_wrap_triton else (lambda fn: fn)

    has_span = span_token_slots is not None and span_token_scales is not None
    eff_span_gate = span_gate if (has_span and span_gate is not None) else lora_global_active
    eff_span_slots = span_token_slots if has_span else token_slots
    eff_span_scales = span_token_scales if has_span else token_scales

    used_delta_mid: torch.Tensor | None = None
    has_wo_a_p = precomputed_wo_a_h is not None or attended_mxfp8 is not None or attended is not None
    has_wo_a_span = bool(
        has_span and (precomputed_span_wo_a_h is not None or attended_mxfp8 is not None or attended is not None)
    )
    if (has_wo_a_p or has_wo_a_span) and wb_val is not None:
        wb_2d = wb_val[:, :, 0] if wb_val.ndim == 3 and wb_val.shape[2] == 1 else wb_val
        if wb_sc is None:
            raise ValueError("CUDA fused apply_lora_wo_ab expects MXFP8 wo_b_weight; use unfused path for BF16 wo_b")
        wb_norm = _normalize_mxfp8_scale_mma(wb_sc)
        if wb_norm is not None:
            wb_sc_flat, _groups, _m_tiles, k_tiles = wb_norm
            swizzled_wb = True
            wb_sc_row_stride = 0
        else:
            wb_sc_flat = wb_sc.view(torch.uint8).contiguous().reshape(hidden, -1)
            swizzled_wb = False
            k_tiles = 0
            wb_sc_row_stride = wb_sc_flat.stride(0)

        # Stage 1 for wo_a (fused primary + span in a single Triton launch whenever not precomputed).
        if has_wo_a_p and has_wo_a_span:
            assert span_token_slots is not None and span_token_scales is not None
            if precomputed_wo_a_h is not None and precomputed_span_wo_a_h is not None:
                h_a1, h_a2 = precomputed_wo_a_h, precomputed_span_wo_a_h
            elif attended_mxfp8 is not None and precomputed_wo_a_h is None and precomputed_span_wo_a_h is None:
                h_a1 = (
                    h_a_buf
                    if h_a_buf is not None
                    else torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
                )
                h_a2 = (
                    h_a2_buf
                    if h_a2_buf is not None
                    else torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
                )
                _launch_lora_wo_a_mxfp8_stage1_cuda(
                    attended_mxfp8[0],
                    attended_mxfp8[1],
                    attended_mxfp8[2],
                    lora_global_active,
                    lora_active_mask,
                    lora_slot_peft_scale,
                    wo_a_a,
                    token_slots,
                    token_scales,
                    h_a1,
                    meta_off=meta_off,
                    a_a_off=a_a_off,
                    num_slots=num_slots,
                    max_rank=max_rank,
                    span_token_slots=span_token_slots,
                    span_token_scales=span_token_scales,
                    span_gate=eff_span_gate,
                    h_a2=h_a2,
                    use_wrap_triton=use_wrap_triton,
                )
            elif attended is not None and precomputed_wo_a_h is None and precomputed_span_wo_a_h is None:
                if attended.ndim != 3 or attended.shape[0] != rows:
                    raise ValueError("attended must be 3D [M, local_heads, head_dim]")
                local_heads, head_dim = attended.shape[1], attended.shape[2]
                h_a1 = (
                    h_a_buf
                    if h_a_buf is not None
                    else torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
                )
                h_a2 = (
                    h_a2_buf
                    if h_a2_buf is not None
                    else torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
                )
                has_angles = layer_angles is not None
                angles_2d = (
                    layer_angles.reshape(rows, 64).contiguous()
                    if has_angles
                    else lora_global_active
                )
                wrap(_lora_inv_rope_stage1_kernel)[(rows,)](
                    lora_global_active,
                    lora_active_mask,
                    lora_slot_peft_scale,
                    token_slots,
                    token_scales,
                    attended,
                    angles_2d,
                    wo_a_a,
                    h_a1,
                    attended.stride(0),
                    attended.stride(1),
                    angles_2d.stride(0) if has_angles else 0,
                    wo_a_a.stride(0),
                    wo_a_a.stride(1),
                    wo_a_a.stride(2),
                    lora_active_mask.stride(0),
                    h_a1.stride(0),
                    meta_off,
                    a_a_off,
                    PROJ_WO_A,
                    NUM_SLOTS=num_slots,
                    NUM_HEADS=local_heads,
                    HEAD_DIM=head_dim,
                    NOPE_DIM=head_dim - 64,
                    SPLIT_ANGLES=split_angles,
                    HAS_ANGLES=has_angles,
                    BLOCK_R=block_r,
                    BLOCK_NOPE=64,
                    SpanGatePtr=eff_span_gate,
                    SpanSlotsPtr=span_token_slots,
                    SpanScalesPtr=span_token_scales,
                    H2Ptr=h_a2,
                    h2_row_stride=h_a2.stride(0),
                    HAS_SPAN=True,
                    num_warps=4,
                )
            else:
                # Asymmetric precomputed case (one precomputed, one from attended/attended_mxfp8).
                def _single_wo_a_h(slots_t, scales_t, pre_h, extra_gate_t, target_buf):
                    if pre_h is not None:
                        return pre_h
                    h_out = (
                        target_buf
                        if target_buf is not None
                        else torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
                    )
                    if attended_mxfp8 is not None:
                        _launch_lora_wo_a_mxfp8_stage1_cuda(
                            attended_mxfp8[0],
                            attended_mxfp8[1],
                            attended_mxfp8[2],
                            lora_global_active,
                            lora_active_mask,
                            lora_slot_peft_scale,
                            wo_a_a,
                            slots_t,
                            scales_t,
                            h_out,
                            meta_off=meta_off,
                            a_a_off=a_a_off,
                            num_slots=num_slots,
                            max_rank=max_rank,
                            extra_gate=extra_gate_t,
                            use_wrap_triton=use_wrap_triton,
                        )
                        return h_out
                    assert attended is not None
                    if attended.ndim != 3 or attended.shape[0] != rows:
                        raise ValueError("attended must be 3D [M, local_heads, head_dim]")
                    local_heads, head_dim = attended.shape[1], attended.shape[2]
                    has_angles = layer_angles is not None
                    angles_2d = (
                        layer_angles.reshape(rows, 64).contiguous()
                        if has_angles
                        else lora_global_active
                    )
                    if extra_gate_t is None:
                        wrap(_lora_inv_rope_stage1_kernel)[(rows,)](
                            lora_global_active,
                            lora_active_mask,
                            lora_slot_peft_scale,
                            slots_t,
                            scales_t,
                            attended,
                            angles_2d,
                            wo_a_a,
                            h_out,
                            attended.stride(0),
                            attended.stride(1),
                            angles_2d.stride(0) if has_angles else 0,
                            wo_a_a.stride(0),
                            wo_a_a.stride(1),
                            wo_a_a.stride(2),
                            lora_active_mask.stride(0),
                            h_out.stride(0),
                            meta_off,
                            a_a_off,
                            PROJ_WO_A,
                            NUM_SLOTS=num_slots,
                            NUM_HEADS=local_heads,
                            HEAD_DIM=head_dim,
                            NOPE_DIM=head_dim - 64,
                            SPLIT_ANGLES=split_angles,
                            HAS_ANGLES=has_angles,
                            BLOCK_R=block_r,
                            BLOCK_NOPE=64,
                            SpanGatePtr=lora_global_active,
                            SpanSlotsPtr=slots_t,
                            SpanScalesPtr=scales_t,
                            H2Ptr=h_out,
                            h2_row_stride=0,
                            HAS_SPAN=False,
                            num_warps=4,
                        )
                    else:
                        disabled_slots = torch.full((rows,), -1, dtype=torch.int32, device=out.device)
                        wrap(_lora_inv_rope_stage1_kernel)[(rows,)](
                            lora_global_active,
                            lora_active_mask,
                            lora_slot_peft_scale,
                            disabled_slots,
                            scales_t,
                            attended,
                            angles_2d,
                            wo_a_a,
                            h_out,
                            attended.stride(0),
                            attended.stride(1),
                            angles_2d.stride(0) if has_angles else 0,
                            wo_a_a.stride(0),
                            wo_a_a.stride(1),
                            wo_a_a.stride(2),
                            lora_active_mask.stride(0),
                            0,
                            meta_off,
                            a_a_off,
                            PROJ_WO_A,
                            NUM_SLOTS=num_slots,
                            NUM_HEADS=local_heads,
                            HEAD_DIM=head_dim,
                            NOPE_DIM=head_dim - 64,
                            SPLIT_ANGLES=split_angles,
                            HAS_ANGLES=has_angles,
                            BLOCK_R=block_r,
                            BLOCK_NOPE=64,
                            SpanGatePtr=extra_gate_t,
                            SpanSlotsPtr=slots_t,
                            SpanScalesPtr=scales_t,
                            H2Ptr=h_out,
                            h2_row_stride=h_out.stride(0),
                            HAS_SPAN=True,
                            num_warps=4,
                        )
                    return h_out

                h_a1 = _single_wo_a_h(token_slots, token_scales, precomputed_wo_a_h, None, h_a_buf)
                h_a2 = _single_wo_a_h(
                    span_token_slots, span_token_scales, precomputed_span_wo_a_h, eff_span_gate, h_a2_buf
                )
        else:
            # Single-pass wo_a (primary only, or span-only when only precomputed_span_wo_a_h was provided).
            h_a2 = (
                h_a2_buf
                if h_a2_buf is not None
                else torch.empty((1, 1), dtype=torch.float32, device=out.device)
            )
            if precomputed_wo_a_h is not None:
                h_a1 = precomputed_wo_a_h
            elif attended_mxfp8 is not None:
                h_a1 = (
                    h_a_buf
                    if h_a_buf is not None
                    else torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
                )
                _launch_lora_wo_a_mxfp8_stage1_cuda(
                    attended_mxfp8[0],
                    attended_mxfp8[1],
                    attended_mxfp8[2],
                    lora_global_active,
                    lora_active_mask,
                    lora_slot_peft_scale,
                    wo_a_a,
                    token_slots,
                    token_scales,
                    h_a1,
                    meta_off=meta_off,
                    a_a_off=a_a_off,
                    num_slots=num_slots,
                    max_rank=max_rank,
                    use_wrap_triton=use_wrap_triton,
                )
            elif attended is not None:
                if attended.ndim != 3 or attended.shape[0] != rows:
                    raise ValueError("attended must be 3D [M, local_heads, head_dim]")
                local_heads, head_dim = attended.shape[1], attended.shape[2]
                h_a1 = (
                    h_a_buf
                    if h_a_buf is not None
                    else torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
                )
                has_angles = layer_angles is not None
                angles_2d = (
                    layer_angles.reshape(rows, 64).contiguous()
                    if has_angles
                    else lora_global_active
                )
                wrap(_lora_inv_rope_stage1_kernel)[(rows,)](
                    lora_global_active,
                    lora_active_mask,
                    lora_slot_peft_scale,
                    token_slots,
                    token_scales,
                    attended,
                    angles_2d,
                    wo_a_a,
                    h_a1,
                    attended.stride(0),
                    attended.stride(1),
                    angles_2d.stride(0) if has_angles else 0,
                    wo_a_a.stride(0),
                    wo_a_a.stride(1),
                    wo_a_a.stride(2),
                    lora_active_mask.stride(0),
                    h_a1.stride(0),
                    meta_off,
                    a_a_off,
                    PROJ_WO_A,
                    NUM_SLOTS=num_slots,
                    NUM_HEADS=local_heads,
                    HEAD_DIM=head_dim,
                    NOPE_DIM=head_dim - 64,
                    SPLIT_ANGLES=split_angles,
                    HAS_ANGLES=has_angles,
                    BLOCK_R=block_r,
                    BLOCK_NOPE=64,
                    SpanGatePtr=lora_global_active,
                    SpanSlotsPtr=token_slots,
                    SpanScalesPtr=token_scales,
                    H2Ptr=h_a2,
                    h2_row_stride=0,
                    HAS_SPAN=False,
                    num_warps=4,
                )
            else:
                assert precomputed_span_wo_a_h is not None
                h_a1 = (
                    h_a_buf
                    if h_a_buf is not None
                    else torch.empty((1, 1), dtype=torch.float32, device=out.device)
                )
                h_a2 = precomputed_span_wo_a_h

        # Stage 2 of wo_a: ONE combined delta_mid = delta_1a + delta_2a (1 launch!).
        used_delta_mid = (
            delta_mid_buf
            if delta_mid_buf is not None
            else torch.empty((rows, local_mid), dtype=torch.bfloat16, device=out.device)
        )
        p_wo_a_slots = (
            token_slots if has_wo_a_p else torch.full((rows,), -1, dtype=torch.int32, device=out.device)
        )
        block_mid = 64
        wrap(_lora_stage2_write_kernel)[(rows, triton.cdiv(local_mid, block_mid))](
            lora_global_active,
            lora_active_mask,
            lora_slot_peft_scale,
            p_wo_a_slots,
            token_scales,
            h_a1,
            wo_a_b,
            used_delta_mid,
            h_a1.stride(0) if has_wo_a_p else 0,
            wo_a_b.stride(0),
            wo_a_b.stride(1),
            wo_a_b.stride(2),
            used_delta_mid.stride(0),
            lora_active_mask.stride(0),
            meta_off,
            b_a_off,
            PROJ_WO_A,
            NUM_SLOTS=num_slots,
            N_OUT=local_mid,
            BLOCK_R=block_r,
            BLOCK_N=block_mid,
            SpanGatePtr=eff_span_gate,
            SpanSlotsPtr=eff_span_slots,
            SpanScalesPtr=eff_span_scales,
            H2Ptr=h_a2,
            h2_row_stride=h_a2.stride(0) if has_wo_a_span else 0,
            HAS_SPAN=has_wo_a_span,
            num_warps=4,
        )

        # Stage 3 of wo_a: ONE W_b(delta_mid) kernel (1 launch!).
        block_n_wb = 32
        wrap(_lora_wob_mxfp8_delta_add_kernel)[(rows, triton.cdiv(hidden, block_n_wb))](
            lora_global_active,
            lora_active_mask,
            lora_slot_peft_scale,
            p_wo_a_slots,
            token_scales,
            used_delta_mid,
            wb_2d,
            wb_sc_flat,
            out,
            used_delta_mid.stride(0),
            wb_2d.stride(0),
            wb_sc_row_stride,
            out.stride(0),
            lora_active_mask.stride(0),
            meta_off,
            PROJ_WO_A,
            NUM_SLOTS=num_slots,
            HIDDEN=hidden,
            MID_DIM=local_mid,
            K_TILES=k_tiles,
            SWIZZLED_SCALE=swizzled_wb,
            BLOCK_N=block_n_wb,
            BLOCK_K=64,
            SpanGatePtr=eff_span_gate,
            SpanSlotsPtr=eff_span_slots,
            SpanScalesPtr=eff_span_scales,
            HAS_SPAN=has_wo_a_span,
            num_warps=4,
        )

    if mid_bf16 is not None or mid_mxfp8 is not None:
        if mid_bf16 is not None:
            if mid_bf16.ndim == 2:
                mid_mode = 0
                mid_ptr = mid_bf16
                mid_row_stride = mid_bf16.stride(0)
                mid_col_stride = mid_bf16.stride(1)
                mid_group_stride = 0
                group_rank = local_mid
            elif mid_bf16.ndim == 3:
                mid_mode = 1
                mid_ptr = mid_bf16
                mid_row_stride = mid_bf16.stride(0)
                mid_col_stride = mid_bf16.stride(1)
                mid_group_stride = mid_bf16.stride(2)
                group_rank = int(mid_bf16.shape[1])
            else:
                raise ValueError(f"unsupported mid_bf16 shape {tuple(mid_bf16.shape)}")
            mid_sc_flat = lora_global_active
            mid_sc_row_stride = 0
            mid_k_tiles = 0
        else:
            assert mid_mxfp8 is not None
            mq_vals, mq_sc = mid_mxfp8
            mid_ptr = mq_vals[:, :, 0] if mq_vals.ndim == 3 and mq_vals.shape[2] == 1 else mq_vals
            mid_row_stride = mid_ptr.stride(0)
            mid_col_stride = 1
            mid_group_stride = 0
            group_rank = local_mid
            mq_norm = _normalize_mxfp8_scale_mma(mq_sc)
            if mq_norm is not None:
                mid_mode = 2
                mid_sc_flat, _groups, _m_tiles, mid_k_tiles = mq_norm
                mid_sc_row_stride = 0
            else:
                mid_mode = 3
                mid_sc_flat = mq_sc.view(torch.uint8).contiguous().reshape(rows, -1)
                mid_k_tiles = 0
                mid_sc_row_stride = mid_sc_flat.stride(0)

        # Fused wo_b stage 1 + stage 2 (2 launches total for single OR dual slot!).
        block_n = 64
        h_b = (
            h_b_buf
            if h_b_buf is not None
            else torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
        )
        h_b2 = (
            h_b2_buf
            if h_b2_buf is not None
            else torch.empty((rows, max_rank) if has_span else (1, 1), dtype=torch.float32, device=out.device)
        )
        has_dm = used_delta_mid is not None
        dm_ptr = used_delta_mid if has_dm else lora_global_active
        wrap(_lora_wo_b_stage1_kernel)[(rows,)](
            lora_global_active,
            lora_active_mask,
            lora_slot_peft_scale,
            token_slots,
            token_scales,
            mid_ptr,
            mid_sc_flat,
            dm_ptr,
            wo_b_a,
            h_b,
            mid_row_stride,
            mid_col_stride,
            mid_group_stride,
            mid_sc_row_stride,
            used_delta_mid.stride(0) if has_dm else 0,
            wo_b_a.stride(0),
            wo_b_a.stride(1),
            wo_b_a.stride(2),
            lora_active_mask.stride(0),
            h_b.stride(0),
            meta_off,
            a_b_off,
            NUM_SLOTS=num_slots,
            MID_DIM=local_mid,
            GROUP_RANK=group_rank,
            MID_K_TILES=mid_k_tiles,
            MID_MODE=mid_mode,
            HAS_DELTA_MID=has_dm,
            BLOCK_K=128,
            BLOCK_R=block_r,
            SpanGatePtr=eff_span_gate,
            SpanSlotsPtr=eff_span_slots,
            SpanScalesPtr=eff_span_scales,
            H2Ptr=h_b2,
            h2_row_stride=h_b2.stride(0) if has_span else 0,
            HAS_SPAN=has_span,
            HAS_SPAN_WO_A=bool(has_dm and has_wo_a_span),
            HAS_PRIMARY_WO_A=bool(has_dm and has_wo_a_p),
            num_warps=4,
        )
        wrap(_lora_stage2_add_kernel)[(rows, triton.cdiv(hidden, block_n))](
            lora_global_active,
            lora_active_mask,
            lora_slot_peft_scale,
            token_slots,
            token_scales,
            h_b,
            wo_b_b,
            out,
            h_b.stride(0),
            wo_b_b.stride(0),
            wo_b_b.stride(1),
            wo_b_b.stride(2),
            out.stride(0),
            lora_active_mask.stride(0),
            meta_off,
            b_b_off,
            PROJ_WO_B,
            NUM_SLOTS=num_slots,
            N_OUT=hidden,
            BLOCK_R=block_r,
            BLOCK_N=block_n,
            SpanGatePtr=eff_span_gate,
            SpanSlotsPtr=eff_span_slots,
            SpanScalesPtr=eff_span_scales,
            H2Ptr=h_b2,
            h2_row_stride=h_b2.stride(0) if has_span else 0,
            HAS_SPAN=has_span,
            num_warps=4,
        )


def apply_lora_wo_ab(
    out: torch.Tensor,
    attended: torch.Tensor | None,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    layer_angles: torch.Tensor | None = None,
    split_angles: bool = True,
    mid_bf16: torch.Tensor | None = None,
    mid_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    wo_b_weight: Any = None,
    full: bool = False,
    attended_mxfp8: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
    precomputed_wo_a_h: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
    precomputed_span_wo_a_h: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place gated composite ``wo_a`` + ``wo_b`` LoRA update after fused ``wo_projection``.

    Base ``wo_projection`` computes ``out_base = W_b(W_a(x_inv))`` without modification.
    With primary adapters ``(Delta_1a, Delta_1b)`` and optional untrusted-span adapters
    ``(Delta_2a, Delta_2b)``:

        delta_mid = Delta_1a(x_inv) + Delta_2a(x_inv)
        out = (W_b + Delta_1b + Delta_2b)(W_a(x_inv) + delta_mid)
            = out_base + W_b(delta_mid) + (Delta_1b + Delta_2b)(mid_base + delta_mid)

    preserving all composite cross-terms (including ``Delta_1b(Delta_2a(x_inv))`` and
    ``Delta_2b(Delta_1a(x_inv))``) and 0-ULP parity when inactive.
    """
    if out.ndim != 2 or out.stride(1) != 1:
        raise ValueError("apply_lora_wo_ab expects 2D contiguous-inner out [M, hidden]")
    rows, hidden = out.shape
    _validate_lora_call(buffers, layer_idx, token_slots, token_scales, rows, out.device)
    has_span = span_token_slots is not None and span_token_scales is not None
    if has_span:
        assert span_token_slots is not None and span_token_scales is not None
        _validate_lora_call(buffers, layer_idx, span_token_slots, span_token_scales, rows, out.device)
        span_gate = _validate_span_gate(buffers, span_active_flag)
    else:
        span_gate = None
    meta_off, a_a_off, b_a_off = _ab_layer_offsets(buffers, layer_idx, PROJ_WO_A, full=full)
    _, a_b_off, b_b_off = _ab_layer_offsets(buffers, layer_idx, PROJ_WO_B, full=full)
    wo_a_a, wo_a_b = buffers.proj_ab(PROJ_WO_A, full=full)
    wo_b_a, wo_b_b = buffers.proj_ab(PROJ_WO_B, full=full)
    local_mid = wo_b_a.shape[2]
    if wo_a_b.shape[3] != local_mid or wo_b_b.shape[3] != hidden:
        raise ValueError("apply_lora_wo_ab buffer shapes are inconsistent with output hidden size")
    if rows == 0:
        return out

    if out.device.type != "cuda":
        if int(buffers.lora_global_active[0].item()) == 0:
            return out
        span_gate_on = has_span and (span_gate is None or int(span_gate[0].item()) != 0)
        num_slots = buffers.config.slots
        wb_dense = None
        if wo_b_weight is not None:
            wb_val, wb_sc = _unpack_wob_weight_parts(wo_b_weight)
            wb_dense = wb_val.float() if wb_sc is None else _dequantize_mxfp8_cpu(wb_val, wb_sc)
        mid_base_all = None
        x_mxfp8_all = (
            _dequantize_grouped_mxfp8_cpu(attended_mxfp8[0], attended_mxfp8[1], attended_mxfp8[2])
            if attended_mxfp8 is not None
            else None
        )

        def _row_delta_mid(m: int, slot: int, scale: float, r_a: int, ps_a: float, pre_h: torch.Tensor | None) -> torch.Tensor:
            if pre_h is not None:
                return pre_h[m, :r_a].float() @ wo_a_b[slot, b_a_off, :r_a, :].float()
            if x_mxfp8_all is not None:
                return (
                    (x_mxfp8_all[m] @ wo_a_a[slot, a_a_off, :, :r_a].float())
                    @ wo_a_b[slot, b_a_off, :r_a, :].float()
                    * (scale * ps_a)
                )
            if attended is None:
                raise ValueError(
                    "apply_lora_wo_ab requires attended, attended_mxfp8, or precomputed_wo_a_h when wo_a LoRA is active"
                )
            x_row = attended[m : m + 1]
            if layer_angles is not None:
                x_row = _rotate_pairs_f32(
                    x_row,
                    layer_angles[m : m + 1],
                    split_angles=split_angles,
                    inverse=True,
                    nope_dim=x_row.shape[-1] - 64,
                ).to(attended.dtype)
            x_flat = x_row.reshape(-1).float()
            return (
                (x_flat @ wo_a_a[slot, a_a_off, :, :r_a].float())
                @ wo_a_b[slot, b_a_off, :r_a, :].float()
                * (scale * ps_a)
            )

        for m in range(rows):
            p_slot = int(token_slots[m].item())
            p_scale = float(token_scales[m].item())
            p_valid = 0 <= p_slot < num_slots and p_scale != 0.0
            r_a1 = int(buffers.lora_active_mask[p_slot, meta_off, PROJ_WO_A].item()) if p_valid else 0
            ps_a1 = float(buffers.lora_slot_peft_scale[p_slot, meta_off, PROJ_WO_A].item()) if p_valid else 0.0
            r_b1 = int(buffers.lora_active_mask[p_slot, meta_off, PROJ_WO_B].item()) if p_valid else 0
            ps_b1 = float(buffers.lora_slot_peft_scale[p_slot, meta_off, PROJ_WO_B].item()) if p_valid else 0.0
            act_a1 = p_valid and r_a1 > 0 and ps_a1 != 0.0
            act_b1 = p_valid and r_b1 > 0 and ps_b1 != 0.0

            if span_gate_on:
                assert span_token_slots is not None and span_token_scales is not None
                s_slot = int(span_token_slots[m].item())
                s_scale = float(span_token_scales[m].item())
                s_valid = 0 <= s_slot < num_slots and s_scale != 0.0
                r_a2 = int(buffers.lora_active_mask[s_slot, meta_off, PROJ_WO_A].item()) if s_valid else 0
                ps_a2 = float(buffers.lora_slot_peft_scale[s_slot, meta_off, PROJ_WO_A].item()) if s_valid else 0.0
                r_b2 = int(buffers.lora_active_mask[s_slot, meta_off, PROJ_WO_B].item()) if s_valid else 0
                ps_b2 = float(buffers.lora_slot_peft_scale[s_slot, meta_off, PROJ_WO_B].item()) if s_valid else 0.0
                act_a2 = s_valid and r_a2 > 0 and ps_a2 != 0.0
                act_b2 = s_valid and r_b2 > 0 and ps_b2 != 0.0
            else:
                s_slot, s_scale, r_a2, ps_a2, r_b2, ps_b2 = -1, 0.0, 0, 0.0, 0, 0.0
                act_a2 = act_b2 = False

            if not (act_a1 or act_b1 or act_a2 or act_b2):
                continue

            delta_out = torch.zeros((hidden,), dtype=torch.float32, device=out.device)
            delta_mid_total: torch.Tensor | None = None
            if act_a1:
                dm1 = _row_delta_mid(m, p_slot, p_scale, r_a1, ps_a1, precomputed_wo_a_h)
                delta_mid_total = dm1
            if act_a2:
                dm2 = _row_delta_mid(m, s_slot, s_scale, r_a2, ps_a2, precomputed_span_wo_a_h)
                delta_mid_total = dm2 if delta_mid_total is None else (delta_mid_total + dm2)
            if delta_mid_total is not None:
                if wb_dense is None:
                    raise ValueError("apply_lora_wo_ab requires wo_b_weight when wo_a LoRA is active")
                delta_out = delta_out + delta_mid_total @ wb_dense.t()

            if act_b1 or act_b2:
                if mid_base_all is None:
                    mid_base_all = _dequantize_mid_bf16_cpu(mid_bf16, mid_mxfp8)
                mid_row = mid_base_all[m] if delta_mid_total is None else (mid_base_all[m] + delta_mid_total)
                if act_b1:
                    delta_out = delta_out + (
                        (mid_row @ wo_b_a[p_slot, a_b_off, :, :r_b1].float())
                        @ wo_b_b[p_slot, b_b_off, :r_b1, :].float()
                        * (p_scale * ps_b1)
                    )
                if act_b2:
                    delta_out = delta_out + (
                        (mid_row @ wo_b_a[s_slot, a_b_off, :, :r_b2].float())
                        @ wo_b_b[s_slot, b_b_off, :r_b2, :].float()
                        * (s_scale * ps_b2)
                    )
            out[m].copy_((out[m].float() + delta_out).to(out.dtype))
        return out

    wb_val, wb_sc = _unpack_wob_weight_parts(wo_b_weight) if wo_b_weight is not None else (None, None)
    _launch_lora_wo_ab_cuda(
        out,
        attended,
        buffers.lora_global_active,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        wo_a_a,
        wo_a_b,
        wo_b_a,
        wo_b_b,
        token_slots,
        token_scales,
        meta_off=meta_off,
        a_a_off=a_a_off,
        b_a_off=b_a_off,
        a_b_off=a_b_off,
        b_b_off=b_b_off,
        num_slots=buffers.config.slots,
        max_rank=buffers.config.max_rank,
        layer_angles=layer_angles,
        split_angles=split_angles,
        mid_bf16=mid_bf16,
        mid_mxfp8=mid_mxfp8,
        wb_val=wb_val,
        wb_sc=wb_sc,
        attended_mxfp8=attended_mxfp8,
        precomputed_wo_a_h=precomputed_wo_a_h,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_gate=span_gate,
        precomputed_span_wo_a_h=precomputed_span_wo_a_h,
        use_wrap_triton=True,
    )
    return out


@torch.library.custom_op(
    "flare::lora_wo_ab_from_scratch",
    mutates_args=("out", "h_a_buf", "h_a2_buf", "delta_mid_buf", "h_b_buf", "h_b2_buf"),
)
def _lora_wo_ab_from_scratch_op(
    out: torch.Tensor,
    scratch: torch.Tensor,
    lora_global_active: torch.Tensor,
    lora_active_mask: torch.Tensor,
    lora_slot_peft_scale: torch.Tensor,
    wo_a_a: torch.Tensor,
    wo_a_b: torch.Tensor,
    wo_b_a: torch.Tensor,
    wo_b_b: torch.Tensor,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    attended: torch.Tensor | None,
    layer_angles: torch.Tensor | None,
    attended_mxfp8_vals: torch.Tensor | None,
    attended_mxfp8_scale_rows: torch.Tensor | None,
    attended_mxfp8_scale_mma: torch.Tensor | None,
    precomputed_wo_a_h: torch.Tensor | None,
    span_token_slots: torch.Tensor | None,
    span_token_scales: torch.Tensor | None,
    span_gate: torch.Tensor | None,
    precomputed_span_wo_a_h: torch.Tensor | None,
    wb_val: torch.Tensor | None,
    wb_sc_u8: torch.Tensor | None,
    h_a_buf: torch.Tensor,
    h_a2_buf: torch.Tensor,
    delta_mid_buf: torch.Tensor,
    h_b_buf: torch.Tensor,
    h_b2_buf: torch.Tensor,
    rows: int,
    meta_off: int,
    a_a_off: int,
    b_a_off: int,
    a_b_off: int,
    b_b_off: int,
    num_slots: int,
    max_rank: int,
    split_angles: bool,
    plan_handle: int,
) -> None:
    from b12x.preparation import plan_from_handle

    plan = plan_from_handle(plan_handle)
    mid_bf16, mid_mxfp8 = extract_wo_mid_from_scratch(plan, scratch, int(rows))
    attended_mxfp8 = (
        (attended_mxfp8_vals, attended_mxfp8_scale_rows, attended_mxfp8_scale_mma)
        if attended_mxfp8_vals is not None
        else None
    )
    _launch_lora_wo_ab_cuda(
        out,
        attended,
        lora_global_active,
        lora_active_mask,
        lora_slot_peft_scale,
        wo_a_a,
        wo_a_b,
        wo_b_a,
        wo_b_b,
        token_slots,
        token_scales,
        meta_off=meta_off,
        a_a_off=a_a_off,
        b_a_off=b_a_off,
        a_b_off=a_b_off,
        b_b_off=b_b_off,
        num_slots=num_slots,
        max_rank=max_rank,
        layer_angles=layer_angles,
        split_angles=split_angles,
        mid_bf16=mid_bf16,
        mid_mxfp8=mid_mxfp8,
        wb_val=wb_val,
        wb_sc=wb_sc_u8,
        attended_mxfp8=attended_mxfp8,
        precomputed_wo_a_h=precomputed_wo_a_h,
        span_token_slots=span_token_slots,
        span_token_scales=span_token_scales,
        span_gate=span_gate,
        precomputed_span_wo_a_h=precomputed_span_wo_a_h,
        h_a_buf=h_a_buf,
        h_a2_buf=h_a2_buf,
        delta_mid_buf=delta_mid_buf,
        h_b_buf=h_b_buf,
        h_b2_buf=h_b2_buf,
        use_wrap_triton=False,
    )


@_lora_wo_ab_from_scratch_op.register_fake
def _lora_wo_ab_from_scratch_op_fake(
    out,
    scratch,
    lora_global_active,
    lora_active_mask,
    lora_slot_peft_scale,
    wo_a_a,
    wo_a_b,
    wo_b_a,
    wo_b_b,
    token_slots,
    token_scales,
    attended,
    layer_angles,
    attended_mxfp8_vals,
    attended_mxfp8_scale_rows,
    attended_mxfp8_scale_mma,
    precomputed_wo_a_h,
    span_token_slots,
    span_token_scales,
    span_gate,
    precomputed_span_wo_a_h,
    wb_val,
    wb_sc_u8,
    h_a_buf,
    h_a2_buf,
    delta_mid_buf,
    h_b_buf,
    h_b2_buf,
    rows,
    meta_off,
    a_a_off,
    b_a_off,
    a_b_off,
    b_b_off,
    num_slots,
    max_rank,
    split_angles,
    plan_handle,
) -> None:
    pass


def apply_lora_wo_ab_from_scratch(
    out: torch.Tensor,
    attended: torch.Tensor | None,
    scratch: torch.Tensor,
    plan,
    buffers: LoraOverlayBuffers,
    layer_idx: int,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    *,
    layer_angles: torch.Tensor | None = None,
    split_angles: bool = True,
    wo_b_weight: Any = None,
    full: bool = False,
    attended_mxfp8: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
    precomputed_wo_a_h: torch.Tensor | None = None,
    span_token_slots: torch.Tensor | None = None,
    span_token_scales: torch.Tensor | None = None,
    span_active_flag: torch.Tensor | None = None,
    precomputed_span_wo_a_h: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamo-safe composite ``wo_a`` + ``wo_b`` LoRA update reading ``mid`` directly from ``b12x`` WO scratch."""
    if out.ndim != 2 or out.stride(1) != 1:
        raise ValueError("apply_lora_wo_ab_from_scratch expects 2D contiguous-inner out [M, hidden]")
    scratch_t = scratch[0] if isinstance(scratch, (tuple, list)) else scratch
    rows, hidden = out.shape
    _validate_lora_call(buffers, layer_idx, token_slots, token_scales, rows, out.device)
    has_span = span_token_slots is not None and span_token_scales is not None
    if has_span:
        assert span_token_slots is not None and span_token_scales is not None
        _validate_lora_call(buffers, layer_idx, span_token_slots, span_token_scales, rows, out.device)
        span_gate = _validate_span_gate(buffers, span_active_flag)
    else:
        span_gate = None
    meta_off, a_a_off, b_a_off = _ab_layer_offsets(buffers, layer_idx, PROJ_WO_A, full=full)
    _, a_b_off, b_b_off = _ab_layer_offsets(buffers, layer_idx, PROJ_WO_B, full=full)
    wo_a_a, wo_a_b = buffers.proj_ab(PROJ_WO_A, full=full)
    wo_b_a, wo_b_b = buffers.proj_ab(PROJ_WO_B, full=full)
    local_mid = wo_b_a.shape[2]
    if wo_a_b.shape[3] != local_mid or wo_b_b.shape[3] != hidden:
        raise ValueError("apply_lora_wo_ab_from_scratch buffer shapes are inconsistent with output hidden size")
    if rows == 0:
        return out
    if out.device.type != "cuda":
        mid_bf16, mid_mxfp8 = extract_wo_mid_from_scratch(plan, scratch_t, rows)
        return apply_lora_wo_ab(
            out,
            attended,
            buffers,
            layer_idx,
            token_slots,
            token_scales,
            layer_angles=layer_angles,
            split_angles=split_angles,
            mid_bf16=mid_bf16,
            mid_mxfp8=mid_mxfp8,
            wo_b_weight=wo_b_weight,
            full=full,
            attended_mxfp8=attended_mxfp8,
            precomputed_wo_a_h=precomputed_wo_a_h,
            span_token_slots=span_token_slots,
            span_token_scales=span_token_scales,
            span_active_flag=span_active_flag,
            precomputed_span_wo_a_h=precomputed_span_wo_a_h,
        )

    max_rank = buffers.config.max_rank
    has_wo_a_src = attended_mxfp8 is not None or attended is not None
    need_h_a1 = (precomputed_wo_a_h is None) and has_wo_a_src and (wo_b_weight is not None)
    need_h_a2 = has_span and (precomputed_span_wo_a_h is None) and has_wo_a_src and (wo_b_weight is not None)
    need_dm = (
        (precomputed_wo_a_h is not None)
        or (has_span and precomputed_span_wo_a_h is not None)
        or has_wo_a_src
    ) and (wo_b_weight is not None)
    h_a_buf = torch.empty((rows, max_rank) if need_h_a1 else (1, 1), dtype=torch.float32, device=out.device)
    h_a2_buf = torch.empty((rows, max_rank) if need_h_a2 else (1, 1), dtype=torch.float32, device=out.device)
    delta_mid_buf = torch.empty(
        (rows, local_mid) if need_dm else (1, 1), dtype=torch.bfloat16, device=out.device
    )
    h_b_buf = torch.empty((rows, max_rank), dtype=torch.float32, device=out.device)
    h_b2_buf = torch.empty((rows, max_rank) if has_span else (1, 1), dtype=torch.float32, device=out.device)
    wb_val: torch.Tensor | None = None
    wb_sc_u8: torch.Tensor | None = None
    if wo_b_weight is not None:
        wb_val, wb_sc = _unpack_wob_weight_parts(wo_b_weight)
        if wb_sc is not None:
            wb_sc_u8 = wb_sc.view(torch.uint8)
    att_vals: torch.Tensor | None = None
    att_srows: torch.Tensor | None = None
    att_smma: torch.Tensor | None = None
    if attended_mxfp8 is not None:
        att_vals = attended_mxfp8[0]
        att_srows = None if attended_mxfp8[1] is None else attended_mxfp8[1].view(torch.uint8)
        att_smma = None if attended_mxfp8[2] is None else attended_mxfp8[2].view(torch.uint8)
    _lora_wo_ab_from_scratch_op(
        out,
        scratch_t,
        buffers.lora_global_active,
        buffers.lora_active_mask,
        buffers.lora_slot_peft_scale,
        wo_a_a,
        wo_a_b,
        wo_b_a,
        wo_b_b,
        token_slots,
        token_scales,
        attended,
        layer_angles,
        att_vals,
        att_srows,
        att_smma,
        precomputed_wo_a_h,
        span_token_slots if has_span else None,
        span_token_scales if has_span else None,
        span_gate,
        precomputed_span_wo_a_h if has_span else None,
        wb_val,
        wb_sc_u8,
        h_a_buf,
        h_a2_buf,
        delta_mid_buf,
        h_b_buf,
        h_b2_buf,
        rows,
        meta_off,
        a_a_off,
        b_a_off,
        a_b_off,
        b_b_off,
        buffers.config.slots,
        max_rank,
        bool(split_angles),
        int(plan.handle),
    )
    return out


# ---------------------------------------------------------------------------
# Pure-Python PEFT packer (exact binary contract shared with Rust runtime)
# ---------------------------------------------------------------------------


def _peft_pattern_lookup(
    pattern: Mapping[str, Any] | None,
    layer_idx: int,
    suffix: str,
    default: Any,
) -> Any:
    if not pattern:
        return default
    full_name = f"layers.{layer_idx}.{suffix}"
    for key, value in pattern.items():
        if key == full_name or key == suffix or full_name.endswith("." + key) or suffix.endswith("." + key):
            return value
    return default


def _slice_pad_dim0(tensor: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Slice ``tensor[start:end, :]`` with zero-padding when ``end > tensor.shape[0]``."""
    width = end - start
    out = torch.zeros((width, tensor.shape[1]), dtype=tensor.dtype)
    valid_end = min(end, tensor.shape[0])
    if valid_end > start:
        out[: valid_end - start].copy_(tensor[start:valid_end])
    return out


def _slice_pad_dim1(tensor: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Slice ``tensor[:, start:end]`` with zero-padding when ``end > tensor.shape[1]``."""
    width = end - start
    out = torch.zeros((tensor.shape[0], width), dtype=tensor.dtype)
    valid_end = min(end, tensor.shape[1])
    if valid_end > start:
        out[:, : valid_end - start].copy_(tensor[:, start:valid_end])
    return out


def pack_peft_lora_for_rank(
    tensors: Mapping[str, torch.Tensor],
    adapter_config: Mapping[str, Any],
    *,
    config: LoraOverlayConfig,
    rank: int = 0,
    world_size: int = 1,
    rsa_layers: tuple[int, ...] = (),
    hidden_size: int = _DEFAULT_HIDDEN_SIZE,
    q_lora_rank: int = _DEFAULT_Q_LORA_RANK,
    kv_dim: int = _DEFAULT_KV_DIM,
    num_heads: int = _DEFAULT_NUM_HEADS,
    head_dim: int = _DEFAULT_HEAD_DIM,
    o_groups: int = _DEFAULT_O_GROUPS,
    o_lora_rank: int = _DEFAULT_O_LORA_RANK,
    shared_intermediate: int = _DEFAULT_SHARED_INTERMEDIATE,
) -> dict[str, torch.Tensor]:
    """Pack a PEFT safetensors state dict into exact per-rank single-slot binary layout.

    Returns a dictionary keyed by buffer name containing single-slot contiguous CPU
    tensors (matching the slice ``buf[slot]`` of ``LoraOverlayBuffers``):
    - ``lora_active_mask``: ``int32[L, 8]``
    - ``lora_slot_peft_scale``: ``float32[L, 8]``
    - ``lora_<proj>_a`` / ``lora_<proj>_b``: ``bf16[L, in, R]`` / ``bf16[L, R, out]``
    - optional ``lora_*_full_*`` tensors when ``rsa_layers`` is non-empty.
    """
    ws = _check_nonbool_int(world_size, "world_size")
    rk = _check_nonbool_int(rank, "rank")
    if ws < 1 or not (0 <= rk < ws):
        raise ValueError(f"invalid TP coordinates rank={rk}, world_size={ws}")

    raw_default_r = adapter_config.get("r")
    raw_default_alpha = adapter_config.get("lora_alpha")
    use_rslora = bool(adapter_config.get("use_rslora", False))
    rank_pattern = adapter_config.get("rank_pattern") or {}
    alpha_pattern = adapter_config.get("alpha_pattern") or {}

    shard = TensorParallelShard(rk, ws)
    g_start, g_end = shard.padded_partition(o_groups)
    local_groups = g_end - g_start
    s_start, s_end = shard.partition(shared_intermediate, alignment=32)
    local_shared = s_end - s_start

    full_q_out = num_heads * head_dim
    group_width = full_q_out // o_groups
    local_q_out = local_groups * group_width
    local_o_in = local_groups * group_width
    local_o_mid = local_groups * o_lora_rank
    full_o_mid = o_groups * o_lora_rank

    q_start, q_end = g_start * group_width, g_end * group_width
    mid_start, mid_end = g_start * o_lora_rank, g_end * o_lora_rank

    filtered_rsa = tuple(sorted({int(i) for i in rsa_layers if config.contains_layer(int(i))}))
    rsa_index = {layer: idx for idx, layer in enumerate(filtered_rsa)}

    layers = config.num_layers
    max_r = config.max_rank
    packed: dict[str, torch.Tensor] = {
        "lora_active_mask": torch.zeros((layers, LORA_PROJECTION_COUNT), dtype=torch.int32),
        "lora_slot_peft_scale": torch.zeros((layers, LORA_PROJECTION_COUNT), dtype=torch.float32),
        "lora_wq_a_a": torch.zeros((layers, hidden_size, max_r), dtype=torch.bfloat16),
        "lora_wq_a_b": torch.zeros((layers, max_r, q_lora_rank), dtype=torch.bfloat16),
        "lora_wkv_a": torch.zeros((layers, hidden_size, max_r), dtype=torch.bfloat16),
        "lora_wkv_b": torch.zeros((layers, max_r, kv_dim), dtype=torch.bfloat16),
        "lora_wq_b_a": torch.zeros((layers, q_lora_rank, max_r), dtype=torch.bfloat16),
        "lora_wq_b_b": torch.zeros((layers, max_r, local_q_out), dtype=torch.bfloat16),
        "lora_wo_a_a": torch.zeros((layers, local_o_in, max_r), dtype=torch.bfloat16),
        "lora_wo_a_b": torch.zeros((layers, max_r, local_o_mid), dtype=torch.bfloat16),
        "lora_wo_b_a": torch.zeros((layers, local_o_mid, max_r), dtype=torch.bfloat16),
        "lora_wo_b_b": torch.zeros((layers, max_r, hidden_size), dtype=torch.bfloat16),
        "lora_shared_w1_a": torch.zeros((layers, hidden_size, max_r), dtype=torch.bfloat16),
        "lora_shared_w1_b": torch.zeros((layers, max_r, local_shared), dtype=torch.bfloat16),
        "lora_shared_w3_a": torch.zeros((layers, hidden_size, max_r), dtype=torch.bfloat16),
        "lora_shared_w3_b": torch.zeros((layers, max_r, local_shared), dtype=torch.bfloat16),
        "lora_shared_w2_a": torch.zeros((layers, local_shared, max_r), dtype=torch.bfloat16),
        "lora_shared_w2_b": torch.zeros((layers, max_r, hidden_size), dtype=torch.bfloat16),
    }
    if filtered_rsa:
        l_rsa = len(filtered_rsa)
        packed["lora_wq_b_full_b"] = torch.zeros((l_rsa, max_r, full_q_out), dtype=torch.bfloat16)
        packed["lora_wo_a_full_a"] = torch.zeros((l_rsa, full_q_out, max_r), dtype=torch.bfloat16)
        packed["lora_wo_a_full_b"] = torch.zeros((l_rsa, max_r, full_o_mid), dtype=torch.bfloat16)
        packed["lora_wo_b_full_a"] = torch.zeros((l_rsa, full_o_mid, max_r), dtype=torch.bfloat16)
        packed["lora_wo_b_full_b"] = torch.zeros((l_rsa, max_r, hidden_size), dtype=torch.bfloat16)

    expected_dims = {
        PROJ_WQ_A: (hidden_size, q_lora_rank),
        PROJ_WKV: (hidden_size, kv_dim),
        PROJ_WQ_B: (q_lora_rank, full_q_out),
        PROJ_WO_A: (full_q_out, full_o_mid),
        PROJ_WO_B: (full_o_mid, hidden_size),
        PROJ_SHARED_W1: (hidden_size, shared_intermediate),
        PROJ_SHARED_W3: (hidden_size, shared_intermediate),
        PROJ_SHARED_W2: (shared_intermediate, hidden_size),
    }

    grouped: dict[tuple[int, int], dict[str, Any]] = {}
    for key, value in tensors.items():
        match = _PEFT_KEY_RE.match(key)
        if match is None:
            raise ValueError(f"unsupported PEFT LoRA tensor key: {key!r}")
        layer_idx = int(match.group(1))
        suffix = match.group(2)
        side = match.group(3)
        proj_id = PEFT_SUFFIX_TO_PROJ.get(suffix)
        if proj_id is None:
            raise ValueError(f"unsupported PEFT LoRA target module suffix {suffix!r} in key {key!r}")
        if not config.contains_layer(layer_idx):
            raise ValueError(
                f"PEFT LoRA key {key!r} targets layer {layer_idx} outside configured range "
                f"{config.layer_start}..{config.layer_end}"
            )
        entry = grouped.setdefault((layer_idx, proj_id), {"suffix": suffix})
        if side in entry:
            raise ValueError(f"duplicate PEFT tensor for layer {layer_idx} projection {LORA_PROJECTION_NAMES[proj_id]}")
        entry[side] = value

    for (layer_idx, proj_id), entry in sorted(grouped.items()):
        if "lora_A" not in entry or "lora_B" not in entry:
            raise ValueError(
                f"incomplete PEFT LoRA pair for layer {layer_idx} projection {LORA_PROJECTION_NAMES[proj_id]}"
            )
        a_raw = entry["lora_A"].detach().cpu()
        b_raw = entry["lora_B"].detach().cpu()
        if a_raw.ndim != 2 or b_raw.ndim != 2:
            raise ValueError(f"PEFT LoRA tensors for layer {layer_idx} must be 2D")
        in_dim, out_dim = expected_dims[proj_id]
        eff_rank = int(a_raw.shape[0])
        if a_raw.shape[1] != in_dim or b_raw.shape != (out_dim, eff_rank):
            raise ValueError(
                f"PEFT shape mismatch for layer {layer_idx} {LORA_PROJECTION_NAMES[proj_id]}: "
                f"expected A=[r, {in_dim}], B=[{out_dim}, r], got A={tuple(a_raw.shape)}, B={tuple(b_raw.shape)}"
            )
        if eff_rank < 1 or eff_rank > max_r:
            raise ValueError(
                f"PEFT rank {eff_rank} for layer {layer_idx} {LORA_PROJECTION_NAMES[proj_id]} "
                f"exceeds configured max_rank {max_r}"
            )
        if not bool(torch.isfinite(a_raw).all()) or not bool(torch.isfinite(b_raw).all()):
            raise ValueError(
                f"non-finite PEFT LoRA weights for layer {layer_idx} {LORA_PROJECTION_NAMES[proj_id]}"
            )

        suffix = entry["suffix"]
        cfg_r_raw = _peft_pattern_lookup(rank_pattern, layer_idx, suffix, raw_default_r)
        if cfg_r_raw is None:
            cfg_r = eff_rank
        else:
            cfg_r = int(cfg_r_raw)
            if cfg_r != eff_rank:
                raise ValueError(
                    f"PEFT rank mismatch for layer {layer_idx} {LORA_PROJECTION_NAMES[proj_id]}: "
                    f"adapter_config specifies r={cfg_r}, tensor has rank={eff_rank}"
                )
        cfg_alpha_raw = _peft_pattern_lookup(alpha_pattern, layer_idx, suffix, raw_default_alpha)
        cfg_alpha = float(cfg_r) if cfg_alpha_raw is None else float(cfg_alpha_raw)
        if cfg_r <= 0:
            raise ValueError(f"PEFT rank must be positive, got {cfg_r}")
        peft_scale = cfg_alpha / math.sqrt(cfg_r) if use_rslora else cfg_alpha / float(cfg_r)
        if not math.isfinite(peft_scale):
            raise ValueError(f"non-finite PEFT scale for layer {layer_idx} {LORA_PROJECTION_NAMES[proj_id]}")

        # Transpose [r, in] -> [in, r] and [out, r] -> [r, out] into BF16.
        a_t = a_raw.t().contiguous().to(torch.bfloat16)
        b_t = b_raw.t().contiguous().to(torch.bfloat16)
        layer_off = config.layer_offset(layer_idx)
        packed["lora_active_mask"][layer_off, proj_id] = eff_rank
        packed["lora_slot_peft_scale"][layer_off, proj_id] = peft_scale

        if proj_id == PROJ_WQ_A:
            packed["lora_wq_a_a"][layer_off, :, :eff_rank].copy_(a_t)
            packed["lora_wq_a_b"][layer_off, :eff_rank, :].copy_(b_t)
        elif proj_id == PROJ_WKV:
            packed["lora_wkv_a"][layer_off, :, :eff_rank].copy_(a_t)
            packed["lora_wkv_b"][layer_off, :eff_rank, :].copy_(b_t)
        elif proj_id == PROJ_WQ_B:
            packed["lora_wq_b_a"][layer_off, :, :eff_rank].copy_(a_t)
            packed["lora_wq_b_b"][layer_off, :eff_rank, :].copy_(_slice_pad_dim1(b_t, q_start, q_end))
            if layer_idx in rsa_index:
                packed["lora_wq_b_full_b"][rsa_index[layer_idx], :eff_rank, :].copy_(b_t)
        elif proj_id == PROJ_WO_A:
            packed["lora_wo_a_a"][layer_off, :, :eff_rank].copy_(_slice_pad_dim0(a_t, q_start, q_end))
            packed["lora_wo_a_b"][layer_off, :eff_rank, :].copy_(_slice_pad_dim1(b_t, mid_start, mid_end))
            if layer_idx in rsa_index:
                packed["lora_wo_a_full_a"][rsa_index[layer_idx], :, :eff_rank].copy_(a_t)
                packed["lora_wo_a_full_b"][rsa_index[layer_idx], :eff_rank, :].copy_(b_t)
        elif proj_id == PROJ_WO_B:
            packed["lora_wo_b_a"][layer_off, :, :eff_rank].copy_(_slice_pad_dim0(a_t, mid_start, mid_end))
            packed["lora_wo_b_b"][layer_off, :eff_rank, :].copy_(b_t)
            if layer_idx in rsa_index:
                packed["lora_wo_b_full_a"][rsa_index[layer_idx], :, :eff_rank].copy_(a_t)
                packed["lora_wo_b_full_b"][rsa_index[layer_idx], :eff_rank, :].copy_(b_t)
        elif proj_id == PROJ_SHARED_W1:
            packed["lora_shared_w1_a"][layer_off, :, :eff_rank].copy_(a_t)
            packed["lora_shared_w1_b"][layer_off, :eff_rank, :].copy_(_slice_pad_dim1(b_t, s_start, s_end))
        elif proj_id == PROJ_SHARED_W3:
            packed["lora_shared_w3_a"][layer_off, :, :eff_rank].copy_(a_t)
            packed["lora_shared_w3_b"][layer_off, :eff_rank, :].copy_(_slice_pad_dim1(b_t, s_start, s_end))
        elif proj_id == PROJ_SHARED_W2:
            packed["lora_shared_w2_a"][layer_off, :, :eff_rank].copy_(_slice_pad_dim0(a_t, s_start, s_end))
            packed["lora_shared_w2_b"][layer_off, :eff_rank, :].copy_(b_t)

    return packed


def _refresh_global_active(buffers: LoraOverlayBuffers) -> None:
    any_active = bool((buffers.lora_active_mask > 0).any().item())
    buffers.lora_global_active[0] = 1 if any_active else 0


def load_peft_lora_into_slot(
    buffers: LoraOverlayBuffers,
    slot: int,
    tensors: Mapping[str, torch.Tensor],
    adapter_config: Mapping[str, Any],
) -> None:
    """Pack and copy a PEFT adapter into ``buffers`` at ``slot`` and refresh ``lora_global_active``."""
    slot_idx = _check_nonbool_int(slot, "slot")
    if not (0 <= slot_idx < buffers.config.slots):
        raise ValueError(f"slot {slot_idx} out of range 0..{buffers.config.slots - 1}")
    packed = pack_peft_lora_for_rank(
        tensors,
        adapter_config,
        config=buffers.config,
        rank=buffers.rank,
        world_size=buffers.world_size,
        rsa_layers=buffers.rsa_layers,
        hidden_size=buffers.hidden_size,
        q_lora_rank=buffers.q_lora_rank,
        kv_dim=buffers.kv_dim,
        num_heads=buffers.num_heads,
        head_dim=buffers.head_dim,
        o_groups=buffers.o_groups,
        o_lora_rank=buffers.o_lora_rank,
        shared_intermediate=buffers.shared_intermediate,
    )
    target_map = buffers.buffers()
    for name, value in packed.items():
        target = target_map[name]
        target[slot_idx].copy_(value.to(device=target.device, dtype=target.dtype))
    _refresh_global_active(buffers)


def clear_lora_slot(buffers: LoraOverlayBuffers, slot: int) -> None:
    """Zero one LoRA slot in place and refresh ``lora_global_active``."""
    slot_idx = _check_nonbool_int(slot, "slot")
    if not (0 <= slot_idx < buffers.config.slots):
        raise ValueError(f"slot {slot_idx} out of range 0..{buffers.config.slots - 1}")
    for name, tensor in buffers.buffers().items():
        if name in (
            "lora_global_active",
            "lora_layer_range",
            LORA_SLOTS_BUFFER,
            LORA_SCALES_BUFFER,
            SPAN_LORA_SLOTS_BUFFER,
            SPAN_LORA_SCALES_BUFFER,
        ):
            continue
        tensor[slot_idx].zero_()
    _refresh_global_active(buffers)
