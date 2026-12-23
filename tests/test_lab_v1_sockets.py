# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Lab Core v1 GPU sockets and DeepSeek-V4.1 wiring.

Covers:
1. Per-token ``untrusted_spans`` persistent buffers and Triton mask kernel.
2. Dual-slot per-token masked LoRA (``K=8``, ``span_lora_slot`` / ``span_lora_scale``)
   across all 8 projections, including RoPE linearity and composite ``wo_a + wo_b`` cross-terms.
3. Multi-profile 4-stream dynamic steering (``P=8``, ``steer_profile``) and span-masked
   ablation/addition rule flags.
4. Hot MoE router logit bias socket (``P=8 x 40 x 384``, ``router_profile``), Top-K flip,
   and fused-router-topk guard.
5. Exact 0-ULP idle parity, VRAM estimation, contract binding, CLI validation,
   compilation namespace isolation, and staged-compile bypass.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import triton

from ignition.components.capacity import request_capacity
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.components.dynamic_steering import (
    DynamicSteeringBuffers,
    _dynamic_steering_lab_4stream_kernel,
    apply_dynamic_steering,
    bind_dynamic_steering_contract,
    estimate_dynamic_steering_bytes,
)
from hyperflare_recipes.components.lexotomy import estimate_lexotomy_bytes
from hyperflare_recipes.components.lora_overlay import (
    LORA_PROJECTION_COUNT,
    LoraOverlayBuffers,
    LoraOverlayConfig,
    PROJ_SHARED_W1,
    PROJ_SHARED_W2,
    PROJ_SHARED_W3,
    PROJ_WKV,
    PROJ_WO_A,
    PROJ_WO_B,
    PROJ_WQ_A,
    PROJ_WQ_B,
    _lora_wo_b_dual_stage1_kernel,
    _rotate_pairs_f32,
    _swiglu_cpu,
    apply_lora_linear,
    apply_lora_q_b,
    apply_lora_qkv_a,
    apply_lora_shared_w13,
    apply_lora_swiglu_down,
    apply_lora_wo_ab,
    clear_lora_slot,
    compute_lora_wo_a_mxfp8_hidden,
    gather_token_lora_params,
    gather_token_span_lora_params,
    index_select_lora_params,
    load_peft_lora_into_slot,
    slice_lora_params,
)
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.overlay_spec import (
    ABLATE_FLAG_POSITIVE_ONLY,
    ABLATE_FLAG_TRUSTED_ONLY,
    ABLATE_FLAG_UNTRUSTED_ONLY,
    ADD_MASK_PLAIN_BIT,
    ADD_MASK_PLAIN_UNTRUSTED_ONLY,
    ADD_MASK_RMS_BIT,
    ADD_MASK_RMS_UNTRUSTED_ONLY,
    DYNAMIC_STEERING_BUFFER_NAMES,
    DYNAMIC_STEERING_MULTI_PROFILE_BUFFER_NAMES,
    LORA_SCALE_PARAMETER,
    LORA_SLOT_PARAMETER,
    MAX_UNTRUSTED_SPANS,
    ROUTER_BIAS_ACTIVE_BUFFER,
    ROUTER_BIAS_BUFFER_NAMES,
    ROUTER_BIAS_ENABLE_BUFFER,
    ROUTER_BIAS_TABLE_BUFFER,
    ROUTER_PROFILE_DEFAULT,
    ROUTER_PROFILE_PARAMETER,
    ROUTER_PROFILES_BUFFER,
    SPAN_LORA_SCALE_PARAMETER,
    SPAN_LORA_SCALES_BUFFER,
    SPAN_LORA_SLOT_PARAMETER,
    SPAN_LORA_SLOTS_BUFFER,
    STEER_GLOBAL_ACTIVE_BUFFER,
    STEER_PROFILE_DEFAULT,
    STEER_PROFILE_MIN,
    STEER_PROFILE_PARAMETER,
    STEER_PROFILES_BUFFER,
    UNTRUSTED_ACTIVE_BUFFER,
    UNTRUSTED_SPAN_COUNTS_BUFFER,
    UNTRUSTED_SPANS_BUFFER,
    UNTRUSTED_SPANS_BUFFER_NAMES,
    estimate_router_bias_bytes,
    estimate_untrusted_spans_bytes,
)
from hyperflare_recipes.components.router_bias import (
    RouterBiasBuffers,
    _router_bias_add_kernel,
    apply_router_bias,
    bind_router_bias_contract,
)
from hyperflare_recipes.components.untrusted_spans import (
    UntrustedSpansBuffers,
    _untrusted_token_mask_kernel,
    compute_untrusted_token_mask,
    gather_token_profile_ids,
)
from hyperflare_recipes.recipes.deepseek41.attention import (
    PreparedAttention,
    PreparedBF16GroupedOutputProjection,
    ShardAttentionInputs,
)
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _preparation_identity_payload,
    build_forward_namespace,
    forward_namespace_exclude_for,
)
from hyperflare_recipes.recipes.deepseek41.contract import prepare as prepare_ds41_contract
from hyperflare_recipes.recipes.deepseek41.decoder import (
    PreparedLayer,
    _SteeredCarryMHC,
    _SteeredPost,
    _call_hc,
    _call_post,
    _can_use_fused_router_topk,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE
from hyperflare_recipes.recipes.deepseek41.staged import (
    _decoder_has_runtime_overlays,
    wrap_staged_forward,
)


def _bf16_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint16)


def _f32_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint32)


def _small_lora_dims() -> dict[str, int]:
    return dict(
        hidden_size=128,
        q_lora_rank=64,
        kv_dim=64,
        num_heads=4,
        head_dim=128,
        o_groups=4,
        o_lora_rank=32,
        shared_intermediate=128,
    )


def _make_split_angles(rows: int, rope_dim: int, gen: torch.Generator) -> torch.Tensor:
    theta = torch.randn((rows, rope_dim // 2), generator=gen, dtype=torch.float32)
    return torch.cat((torch.cos(theta), torch.sin(theta)), dim=1)


def _make_peft_pair(in_f: int, out_f: int, r: int, gen: torch.Generator, scale: float = 0.08):
    a = torch.randn((r, in_f), generator=gen, dtype=torch.float32) * scale
    b = torch.randn((out_f, r), generator=gen, dtype=torch.float32) * scale
    return a.to(torch.bfloat16), b.to(torch.bfloat16)


def _quantize_mxfp8_rowmajor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    assert k % 32 == 0
    blocks = x.float().view(m, k // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-12)
    raw_exp = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32)
    exp_u8 = (raw_exp + 127).clamp(1, 254).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(amax), exp_u8.to(torch.int32) - 127)
    q = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(m, k)
    return q, exp_u8.view(1, m, k // 32)


def _dequantize_mxfp8_rowmajor(q: torch.Tensor, scale_rows: torch.Tensor) -> torch.Tensor:
    m, k = q.shape
    exp = scale_rows.view(m, k // 32).to(torch.int32) - 127
    scale = torch.ldexp(torch.ones((m, k // 32), dtype=torch.float32), exp)
    return (q.float().view(m, k // 32, 32) * scale.unsqueeze(-1)).view(m, k)


def _inject_bf16_sentinels(t: torch.Tensor) -> torch.Tensor:
    """Place -0.0 and distinct quiet NaN payloads in BF16 tensor to detect any silent write."""
    bits = t.contiguous().view(torch.uint16).clone()
    flat = bits.view(-1)
    if flat.numel() >= 4:
        flat[0] = 0x8000  # -0.0
        flat[1] = 0x7FC1  # qNaN payload 1
        flat[2] = 0x7FD5  # qNaN payload 2
        flat[-1] = 0x8000
    return bits.view(torch.bfloat16)


def _inject_f32_sentinels(t: torch.Tensor) -> torch.Tensor:
    """Place -0.0 and distinct quiet NaN payloads in FP32 tensor to detect any silent write."""
    bits = t.contiguous().view(torch.uint32).clone()
    flat = bits.view(-1)
    if flat.numel() >= 4:
        flat[0] = 0x80000000  # -0.0
        flat[1] = 0x7FC01234  # qNaN payload 1
        flat[2] = 0x7FD05678  # qNaN payload 2
        flat[-1] = 0x80000000
    return bits.view(torch.float32)


# ---------------------------------------------------------------------------
# 1. Per-token untrusted_spans buffers & Triton mask kernel
# ---------------------------------------------------------------------------


def test_untrusted_spans_contract_idle_parity_and_boundary_semantics():
    req_cap = 16
    spans = UntrustedSpansBuffers.allocate(req_cap, "cpu")
    named = spans.buffers()
    assert tuple(named.keys()) == UNTRUSTED_SPANS_BUFFER_NAMES
    assert named[UNTRUSTED_ACTIVE_BUFFER].shape == (1,)
    assert named[UNTRUSTED_ACTIVE_BUFFER].dtype == torch.int32
    assert named[UNTRUSTED_SPAN_COUNTS_BUFFER].shape == (req_cap,)
    assert named[UNTRUSTED_SPAN_COUNTS_BUFFER].dtype == torch.int32
    assert named[UNTRUSTED_SPANS_BUFFER].shape == (req_cap, MAX_UNTRUSTED_SPANS, 2)
    assert named[UNTRUSTED_SPANS_BUFFER].dtype == torch.int32
    assert spans.nbytes == estimate_untrusted_spans_bytes(req_cap)
    assert int(spans.obs_untrusted_active[0].item()) == 0

    # Direct Triton kernel under TRITON_INTERPRET=1: active==0 must perform ZERO writes.
    rows = torch.tensor([0, 0, 1, 2, -1, req_cap], dtype=torch.int64)
    pos = torch.tensor([5, 10, 100, -1, 5, 5], dtype=torch.int64)
    sentinel_out = torch.full((rows.numel(),), 777, dtype=torch.int32)
    _untrusted_token_mask_kernel[(rows.numel(),)](
        spans.obs_untrusted_active,
        spans.obs_untrusted_span_counts,
        spans.obs_untrusted_spans,
        rows,
        pos,
        sentinel_out,
        spans.obs_untrusted_spans.stride(0),
        spans.obs_untrusted_spans.stride(1),
        REQUEST_CAPACITY=req_cap,
        MAX_SPANS=MAX_UNTRUSTED_SPANS,
    )
    assert sentinel_out.tolist() == [777] * rows.numel()
    assert compute_untrusted_token_mask(spans, rows, pos).tolist() == [0] * rows.numel()

    # Populate multiple spans including half-open boundaries, empty/inverted spans, and full 64 spans.
    spans.set_row_spans(0, [(10, 20), (30, 30), (45, 40), (100, 105)])
    spans.set_row_spans(1, [(2 * j, 2 * j + 1) for j in range(MAX_UNTRUSTED_SPANS)])
    # Row 2 deliberately has a negative-start span to verify pos < 0 is still excluded.
    spans.set_row_spans(2, [(-5, 3)])
    assert int(spans.obs_untrusted_active[0].item()) == 1

    # Also test count > MAX_UNTRUSTED_SPANS clamping on row 1.
    spans.obs_untrusted_span_counts[1] = MAX_UNTRUSTED_SPANS + 17

    test_rows = torch.tensor(
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, -1, req_cap],
        dtype=torch.int64,
    )
    test_pos = torch.tensor(
        [9, 10, 19, 20, 30, 42, 100, 105, 0, 1, 126, 127, -1, 0, 3, 10, 10, 10],
        dtype=torch.int64,
    )
    expected = [
        0, 1, 1, 0, 0, 0, 1, 0,  # row 0: [10,20), empty [30,30), inverted [45,40), [100,105)
        1, 0, 1, 0,              # row 1: 64 even positions 0,2,...,126
        0, 1, 0,                 # row 2: pos=-1 excluded, pos=0 included, pos=3 excluded
        0, 0, 0,                 # row 3 (no spans), row=-1 (OOB), row=req_cap (OOB)
    ]
    cpu_mask = compute_untrusted_token_mask(spans, test_rows, test_pos)
    assert cpu_mask.dtype == torch.int32
    assert cpu_mask.tolist() == expected

    triton_mask = torch.zeros((test_rows.numel(),), dtype=torch.int32)
    _untrusted_token_mask_kernel[(test_rows.numel(),)](
        spans.obs_untrusted_active,
        spans.obs_untrusted_span_counts,
        spans.obs_untrusted_spans,
        test_rows,
        test_pos,
        triton_mask,
        spans.obs_untrusted_spans.stride(0),
        spans.obs_untrusted_spans.stride(1),
        REQUEST_CAPACITY=req_cap,
        MAX_SPANS=MAX_UNTRUSTED_SPANS,
    )
    assert triton_mask.tolist() == expected

    # Clearing all populated rows resets obs_untrusted_active to 0.
    spans.set_row_spans(0, [])
    spans.set_row_spans(1, [])
    spans.set_row_spans(2, [])
    assert int(spans.obs_untrusted_active[0].item()) == 0
    spans.set_row_spans(0, [(1, 2)])
    assert int(spans.obs_untrusted_active[0].item()) == 1
    spans.clear()
    assert int(spans.obs_untrusted_active[0].item()) == 0
    assert int(spans.obs_untrusted_span_counts.sum().item()) == 0


def test_gather_token_profile_ids_rounding_bypass_and_edge_cases():
    profiles = torch.tensor([-1.0, 0.0, 2.6, 7.0, float("nan"), float("inf")], dtype=torch.float32)
    rows = torch.tensor([0, 1, 2, 3, 4, 5, -1, 6, 3], dtype=torch.int64)
    valid = torch.tensor([True, True, True, True, True, True, True, True, False], dtype=torch.bool)
    out = gather_token_profile_ids(profiles, rows, valid)
    assert out.dtype == torch.int32
    assert out.tolist() == [-1, 0, 3, 7, -1, -1, -1, -1, -1]


# ---------------------------------------------------------------------------
# 2. Dual-slot per-token masked LoRA (K=8 + span_lora_slot / span_lora_scale)
# ---------------------------------------------------------------------------


def test_k8_lora_allocation_byte_estimation_and_zero_extra_weight_vram():
    cfg_k8 = LoraOverlayConfig(slots=8, max_rank=64, layer_start=0, layer_end=39)
    tp4_k8 = cfg_k8.estimate_device_bytes(world_size=4, request_capacity=32)
    tp8_k8 = cfg_k8.estimate_device_bytes(world_size=8, request_capacity=32)
    assert tp4_k8 > 2_000_000_000
    assert tp8_k8 < tp4_k8

    dims = _small_lora_dims()
    cfg = LoraOverlayConfig(slots=8, max_rank=16, layer_start=0, layer_end=1)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=8, **dims)
    assert bufs.span_lora_slots is not None
    assert bufs.span_lora_scales is not None
    assert bufs.span_lora_slots.shape == (8,)
    assert bufs.span_lora_scales.shape == (8,)
    assert bool((bufs.span_lora_slots == -1.0).all())
    assert bool((bufs.span_lora_scales == 0.0).all())
    assert bufs.lora_wq_a_a.shape[0] == 8  # Shared 8-slot bank, zero duplicate weights.
    assert bufs.nbytes == cfg.estimate_device_bytes(
        world_size=1,
        request_capacity=8,
        hidden_size=dims["hidden_size"],
        q_lora_rank=dims["q_lora_rank"],
        kv_dim=dims["kv_dim"],
        num_heads=dims["num_heads"],
        head_dim=dims["head_dim"],
        o_groups=dims["o_groups"],
        o_lora_rank=dims["o_lora_rank"],
        shared_intermediate=dims["shared_intermediate"],
    )

    # clear_lora_slot keeps lora_layer_range and span_lora_slots / span_lora_scales intact.
    bufs.span_lora_slots[0] = 5.0
    bufs.span_lora_scales[0] = 1.25
    clear_lora_slot(bufs, 0)
    clear_lora_slot(bufs, 5)
    assert bufs.lora_layer_range.tolist() == [0, 1]
    assert float(bufs.span_lora_slots[0].item()) == 5.0
    assert float(bufs.span_lora_scales[0].item()) == 1.25


def test_dual_slot_span_lora_zero_ulp_idle_and_all_8_projections_parity():
    dims = _small_lora_dims()
    cfg = LoraOverlayConfig(slots=8, max_rank=16, layer_start=0, layer_end=0)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=8, **dims)
    spans = UntrustedSpansBuffers.allocate(8, "cpu")
    gen = torch.Generator().manual_seed(20261223)

    r_req, alpha_req = 8, 16.0
    r_span, alpha_span = 4, 12.0
    peft_req = alpha_req / r_req
    peft_span = alpha_span / r_span

    full_q_out = dims["num_heads"] * dims["head_dim"]
    full_o_mid = dims["o_groups"] * dims["o_lora_rank"]
    nope_dim = dims["head_dim"] // 2
    rope_dim = dims["head_dim"] // 2

    def _make_full_adapter(r: int):
        return {
            "wq_a": _make_peft_pair(dims["hidden_size"], dims["q_lora_rank"], r, gen, scale=0.05),
            "wkv": _make_peft_pair(dims["hidden_size"], dims["kv_dim"], r, gen, scale=0.05),
            "wq_b": _make_peft_pair(dims["q_lora_rank"], full_q_out, r, gen, scale=0.05),
            "wo_a": _make_peft_pair(full_q_out, full_o_mid, r, gen, scale=0.05),
            "wo_b": _make_peft_pair(full_o_mid, dims["hidden_size"], r, gen, scale=0.05),
            "w1": _make_peft_pair(dims["hidden_size"], dims["shared_intermediate"], r, gen, scale=0.05),
            "w3": _make_peft_pair(dims["hidden_size"], dims["shared_intermediate"], r, gen, scale=0.05),
            "w2": _make_peft_pair(dims["shared_intermediate"], dims["hidden_size"], r, gen, scale=0.05),
        }

    # Load into high slots (slot 2 for primary request, slot 7 for untrusted span).
    ad_req = _make_full_adapter(r_req)
    ad_span = _make_full_adapter(r_span)

    def _to_state_dict(ad):
        return {
            "layers.0.attn.linears.wq_a.lora_A.weight": ad["wq_a"][0],
            "layers.0.attn.linears.wq_a.lora_B.weight": ad["wq_a"][1],
            "layers.0.attn.linears.wkv.lora_A.weight": ad["wkv"][0],
            "layers.0.attn.linears.wkv.lora_B.weight": ad["wkv"][1],
            "layers.0.attn.linears.wq_b.lora_A.weight": ad["wq_b"][0],
            "layers.0.attn.linears.wq_b.lora_B.weight": ad["wq_b"][1],
            "layers.0.attn.linears.wo_a.lora_A.weight": ad["wo_a"][0],
            "layers.0.attn.linears.wo_a.lora_B.weight": ad["wo_a"][1],
            "layers.0.attn.linears.wo_b.lora_A.weight": ad["wo_b"][0],
            "layers.0.attn.linears.wo_b.lora_B.weight": ad["wo_b"][1],
            "layers.0.ffn.shared_experts.w1.lora_A.weight": ad["w1"][0],
            "layers.0.ffn.shared_experts.w1.lora_B.weight": ad["w1"][1],
            "layers.0.ffn.shared_experts.w3.lora_A.weight": ad["w3"][0],
            "layers.0.ffn.shared_experts.w3.lora_B.weight": ad["w3"][1],
            "layers.0.ffn.shared_experts.w2.lora_A.weight": ad["w2"][0],
            "layers.0.ffn.shared_experts.w2.lora_B.weight": ad["w2"][1],
        }

    load_peft_lora_into_slot(bufs, 2, _to_state_dict(ad_req), {"r": r_req, "lora_alpha": alpha_req})
    load_peft_lora_into_slot(bufs, 7, _to_state_dict(ad_span), {"r": r_span, "lora_alpha": alpha_span})

    # Configure 3 submission rows:
    # - row 0: req_slot=2 (scale=1.0), span_slot=7 (scale=0.75), untrusted span [1, 3)
    # - row 1: req_slot=-1 (none),     span_slot=7 (scale=-0.5), untrusted span [0, 2)
    # - row 2: req_slot=2 (scale=0.5), span_slot=-1 (none),      untrusted span [0, 4)
    bufs.lora_slots[0] = 2.0
    bufs.lora_scales[0] = 1.0
    bufs.span_lora_slots[0] = 7.0
    bufs.span_lora_scales[0] = 0.75

    bufs.lora_slots[1] = -1.0
    bufs.lora_scales[1] = 0.0
    bufs.span_lora_slots[1] = 7.0
    bufs.span_lora_scales[1] = -0.5

    bufs.lora_slots[2] = 2.0
    bufs.lora_scales[2] = 0.5
    bufs.span_lora_slots[2] = -1.0
    bufs.span_lora_scales[2] = 1.0

    # 6 tokens:
    # t=0: row 0, pos 0 -> trusted   (primary=2*1.0, span=off)
    # t=1: row 0, pos 1 -> untrusted (primary=2*1.0 + span=7*0.75)
    # t=2: row 0, pos 3 -> trusted   (end_pos=3 exclusive -> primary=2*1.0, span=off)
    # t=3: row 1, pos 1 -> untrusted (primary=off, span=7*-0.5)
    # t=4: row 1, pos 2 -> trusted   (primary=off, span=off -> BIT-EXACT 0-ULP!)
    # t=5: row 2, pos 1 -> untrusted (primary=2*0.5, span=off because span_slot=-1)
    req_rows = torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.int64)
    positions = torch.tensor([0, 1, 3, 1, 2, 1], dtype=torch.int64)
    live = positions >= 0

    # --- Phase A: 0-ULP idle parity when obs_untrusted_active == 0 ---
    untr_idle = compute_untrusted_token_mask(spans, req_rows, positions)
    assert untr_idle.tolist() == [0, 0, 0, 0, 0, 0]
    req_slots, req_scales = gather_token_lora_params(bufs.lora_slots, bufs.lora_scales, req_rows, live)
    span_slots_idle, span_scales_idle = gather_token_span_lora_params(
        bufs.span_lora_slots, bufs.span_lora_scales, req_rows, positions, spans, untrusted_mask=untr_idle
    )
    assert span_slots_idle.tolist() == [-1] * 6
    assert span_scales_idle.tolist() == [0.0] * 6

    # Even if raw span slots are passed directly, span_active_flag == 0 preserves 0-ULP bit-exact!
    raw_span_slots = torch.tensor([7, 7, 7, 7, 7, 7], dtype=torch.int32)
    raw_span_scales = torch.full((6,), 0.75, dtype=torch.float32)
    zero_gate = torch.zeros((1,), dtype=torch.int32)
    y_sentinel = _inject_bf16_sentinels(torch.randn((6, dims["q_lora_rank"] + dims["kv_dim"]), generator=gen, dtype=torch.bfloat16))
    y_orig_bits = _bf16_bits(y_sentinel).clone()
    x_in = torch.randn((6, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    apply_lora_qkv_a(
        y_sentinel,
        x_in,
        bufs,
        0,
        torch.full((6,), -1, dtype=torch.int32),
        torch.zeros((6,), dtype=torch.float32),
        span_token_slots=raw_span_slots,
        span_token_scales=raw_span_scales,
        span_active_flag=zero_gate,
    )
    assert torch.equal(_bf16_bits(y_sentinel), y_orig_bits)

    # --- Phase B: Enable untrusted spans and verify exact parity across ALL 8 projections ---
    spans.set_row_spans(0, [(1, 3)])
    spans.set_row_spans(1, [(0, 2)])
    spans.set_row_spans(2, [(0, 4)])
    untr_mask = compute_untrusted_token_mask(spans, req_rows, positions)
    assert untr_mask.tolist() == [0, 1, 0, 1, 0, 1]

    span_slots, span_scales = gather_token_span_lora_params(
        bufs.span_lora_slots, bufs.span_lora_scales, req_rows, positions, spans, untrusted_mask=untr_mask
    )
    assert span_slots.tolist() == [-1, 7, -1, 7, -1, -1]
    assert span_scales.tolist() == pytest.approx([0.0, 0.75, 0.0, -0.5, 0.0, 0.0])
    span_gate = ((bufs.lora_global_active[:1] != 0) & (spans.obs_untrusted_active[:1] != 0)).to(torch.int32)
    assert int(span_gate[0].item()) == 1

    def _ref_dual_delta(x_f32: torch.Tensor, key: str) -> torch.Tensor:
        out = torch.zeros((x_f32.shape[0], ad_req[key][1].shape[0]), dtype=torch.float32)
        for t in range(x_f32.shape[0]):
            if int(req_slots[t].item()) == 2 and float(req_scales[t].item()) != 0.0:
                a, b = ad_req[key]
                out[t] += (float(req_scales[t].item()) * peft_req) * ((x_f32[t] @ a.float().t()) @ b.float().t())
            if int(span_slots[t].item()) == 7 and float(span_scales[t].item()) != 0.0:
                a, b = ad_span[key]
                out[t] += (float(span_scales[t].item()) * peft_span) * ((x_f32[t] @ a.float().t()) @ b.float().t())
        return out

    # 1 & 2. wq_a + wkv (dense BF16 AND MXFP8 input)
    qkv_base = torch.randn((6, dims["q_lora_rank"] + dims["kv_dim"]), generator=gen, dtype=torch.bfloat16)
    qkv_base[4] = _inject_bf16_sentinels(qkv_base[4])  # token 4 is completely inactive -> 0-ULP check!
    qkv_t4_bits = _bf16_bits(qkv_base[4]).clone()
    qkv_out = qkv_base.clone()
    apply_lora_qkv_a(
        qkv_out, x_in, bufs, 0, req_slots, req_scales,
        span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=span_gate,
    )
    assert torch.equal(_bf16_bits(qkv_out[4]), qkv_t4_bits)
    ref_qkv = qkv_base.float()
    ref_qkv[:, : dims["q_lora_rank"]] += _ref_dual_delta(x_in.float(), "wq_a")
    ref_qkv[:, dims["q_lora_rank"] :] += _ref_dual_delta(x_in.float(), "wkv")
    torch.testing.assert_close(qkv_out[:4].float(), ref_qkv[:4], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(qkv_out[5:].float(), ref_qkv[5:], atol=2e-2, rtol=2e-2)

    q_x, s_x = _quantize_mxfp8_rowmajor(x_in)
    x_deq = _dequantize_mxfp8_rowmajor(q_x, s_x)
    qkv_mxfp8 = qkv_base.clone()
    apply_lora_qkv_a(
        qkv_mxfp8, q_x, bufs, 0, req_slots, req_scales,
        x_scale_rows=s_x,
        span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=span_gate,
    )
    assert torch.equal(_bf16_bits(qkv_mxfp8[4]), qkv_t4_bits)
    ref_qkv_q = qkv_base.float()
    ref_qkv_q[:, : dims["q_lora_rank"]] += _ref_dual_delta(x_deq, "wq_a")
    ref_qkv_q[:, dims["q_lora_rank"] :] += _ref_dual_delta(x_deq, "wkv")
    torch.testing.assert_close(qkv_mxfp8[:4].float(), ref_qkv_q[:4], atol=2e-2, rtol=2e-2)

    # 3. wq_b with RoPE linearity
    q_low = torch.randn((6, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    angles = _make_split_angles(6, rope_dim, gen)
    q_base = torch.randn((6, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    q_base[4] = _inject_bf16_sentinels(q_base[4])
    q_t4_bits = _bf16_bits(q_base[4]).clone()
    q_out = q_base.clone()
    apply_lora_q_b(
        q_out, q_low, bufs, 0, req_slots, req_scales,
        fused_rope=True, layer_angles=angles, split_angles=True,
        span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=span_gate,
    )
    assert torch.equal(_bf16_bits(q_out[4]), q_t4_bits)
    raw_dq = _ref_dual_delta(q_low.float(), "wq_b").view(6, dims["num_heads"], dims["head_dim"])
    rot_dq = _rotate_pairs_f32(raw_dq, angles, split_angles=True, nope_dim=nope_dim)
    ref_q = q_base.float() + rot_dq
    torch.testing.assert_close(q_out[:4].float(), ref_q[:4], atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(q_out[5:].float(), ref_q[5:], atol=3e-2, rtol=2e-2)

    # 4 & 5. wo_a + wo_b composite cross-terms:
    # Exact algebraic expansion:
    #   mid = x @ W_a + d_req_a(x) + d_span_a(x)
    #   out = mid @ W_b + d_req_b(mid) + d_span_b(mid)
    # Notice token 1 has BOTH primary AND span active, so BOTH cross-terms
    # d_req_b(d_span_a(x)) AND d_span_b(d_req_a(x)) MUST be present!
    gw = full_q_out // dims["o_groups"]
    attn_x = torch.randn((6, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    w_o_a = torch.randn((dims["o_groups"], dims["o_lora_rank"], gw), generator=gen, dtype=torch.bfloat16) * 0.1
    w_o_b = torch.randn((dims["hidden_size"], full_o_mid), generator=gen, dtype=torch.bfloat16) * 0.1
    mid_base = torch.einsum("tgh,goh->tgo", attn_x.float().view(6, dims["o_groups"], gw), w_o_a.float()).reshape(6, full_o_mid).to(torch.bfloat16)
    y_o_base = (mid_base.float() @ w_o_b.float().t()).to(torch.bfloat16)
    y_o_base[4] = _inject_bf16_sentinels(y_o_base[4])
    yo_t4_bits = _bf16_bits(y_o_base[4]).clone()

    # Exact reference with explicit cross-terms
    x_flat = attn_x.float().reshape(6, -1)
    mid_full = mid_base.float() + _ref_dual_delta(x_flat, "wo_a")
    ref_wo = (mid_full @ w_o_b.float().t()) + _ref_dual_delta(mid_full, "wo_b")

    # (a) Fused apply_lora_wo_ab (dense BF16 input)
    yo_fused = y_o_base.clone()
    apply_lora_wo_ab(
        yo_fused, attn_x, bufs, 0, req_slots, req_scales,
        mid_bf16=mid_base, wo_b_weight=w_o_b,
        span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=span_gate,
    )
    assert torch.equal(_bf16_bits(yo_fused[4]), yo_t4_bits)
    torch.testing.assert_close(yo_fused[:4].float(), ref_wo[:4], atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(yo_fused[5:].float(), ref_wo[5:], atol=4e-2, rtol=3e-2)

    # Confirm cross-terms are genuinely non-zero on token 1 (proves test discriminates!).
    cross_1 = (float(req_scales[1]) * peft_req) * (
        (((float(span_scales[1]) * peft_span) * ((x_flat[1] @ ad_span["wo_a"][0].float().t()) @ ad_span["wo_a"][1].float().t()))
         @ ad_req["wo_b"][0].float().t()) @ ad_req["wo_b"][1].float().t()
    )
    assert float(cross_1.abs().max().item()) > 1e-3

    # (b) Precomputed h_a path (used when wo_a scratch aliases x_q)
    qx_o, sx_o = _quantize_mxfp8_rowmajor(attn_x.reshape(6, -1))
    x_o_deq = _dequantize_mxfp8_rowmajor(qx_o, sx_o)
    pre_req_h = compute_lora_wo_a_mxfp8_hidden(qx_o, sx_o, None, bufs, 0, req_slots, req_scales)
    pre_span_h = compute_lora_wo_a_mxfp8_hidden(
        qx_o, sx_o, None, bufs, 0, span_slots, span_scales, gate_flag=span_gate
    )
    yo_pre = y_o_base.clone()
    apply_lora_wo_ab(
        yo_pre, None, bufs, 0, req_slots, req_scales,
        mid_bf16=mid_base, wo_b_weight=w_o_b,
        precomputed_wo_a_h=pre_req_h,
        span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=span_gate,
        precomputed_span_wo_a_h=pre_span_h,
    )
    assert torch.equal(_bf16_bits(yo_pre[4]), yo_t4_bits)
    mid_full_q = mid_base.float() + _ref_dual_delta(x_o_deq, "wo_a")
    ref_wo_q = (mid_full_q @ w_o_b.float().t()) + _ref_dual_delta(mid_full_q, "wo_b")
    torch.testing.assert_close(yo_pre[:4].float(), ref_wo_q[:4], atol=4e-2, rtol=3e-2)

    # (c) Direct Triton _lora_wo_b_dual_stage1_kernel under TRITON_INTERPRET=1
    delta_mid_1 = torch.zeros((6, full_o_mid), dtype=torch.bfloat16)
    delta_mid_2 = torch.zeros((6, full_o_mid), dtype=torch.bfloat16)
    for t in range(6):
        if int(req_slots[t].item()) == 2 and float(req_scales[t].item()) != 0.0:
            a, b = ad_req["wo_a"]
            delta_mid_1[t] = ((float(req_scales[t].item()) * peft_req) * ((x_flat[t] @ a.float().t()) @ b.float().t())).to(torch.bfloat16)
        if int(span_slots[t].item()) == 7 and float(span_scales[t].item()) != 0.0:
            a, b = ad_span["wo_a"]
            delta_mid_2[t] = ((float(span_scales[t].item()) * peft_span) * ((x_flat[t] @ a.float().t()) @ b.float().t())).to(torch.bfloat16)
    h_b_dual = torch.zeros((6, cfg.max_rank), dtype=torch.float32)
    wo_b_a = bufs.lora_wo_b_a
    _lora_wo_b_dual_stage1_kernel[(6,)](
        bufs.lora_global_active,
        bufs.lora_active_mask,
        bufs.lora_slot_peft_scale,
        req_slots,
        req_scales,
        bufs.lora_global_active,
        req_slots,
        req_scales,
        delta_mid_1,
        span_gate,
        span_slots,
        span_scales,
        delta_mid_2,
        mid_base,
        bufs.lora_global_active,
        wo_b_a,
        h_b_dual,
        mid_base.stride(0),
        mid_base.stride(1),
        0,
        0,
        delta_mid_1.stride(0),
        delta_mid_2.stride(0),
        wo_b_a.stride(0),
        wo_b_a.stride(1),
        wo_b_a.stride(2),
        bufs.lora_active_mask.stride(0),
        h_b_dual.stride(0),
        0,
        0,
        NUM_SLOTS=cfg.slots,
        MID_DIM=full_o_mid,
        GROUP_RANK=full_o_mid,
        MID_K_TILES=0,
        MID_MODE=0,
        HAS_DELTA_MID_1=True,
        HAS_DELTA_MID_2=True,
        BLOCK_K=64,
        BLOCK_R=max(16, triton.next_power_of_2(cfg.max_rank)),
    )
    # Token 1 has primary slot 2 active:
    # h_b_dual[1, :r_req] == (mid_base[1] + dm1[1] + dm2[1]) @ A_req_b * (req_scale * peft_req)
    ref_hb_t1 = ((mid_base[1].float() + delta_mid_1[1].float() + delta_mid_2[1].float()) @ wo_b_a[2, 0, :, :r_req].float()) * (float(req_scales[1].item()) * peft_req)
    torch.testing.assert_close(h_b_dual[1, :r_req], ref_hb_t1, atol=2e-2, rtol=2e-2)
    # Token 4 (inactive) stays zero
    assert torch.equal(h_b_dual[4], torch.zeros((cfg.max_rank,), dtype=torch.float32))

    # (d) PreparedBF16GroupedOutputProjection with 5-tuple lora_params
    bf16_wo = object.__new__(PreparedBF16GroupedOutputProjection)
    bf16_wo.groups = dims["o_groups"]
    bf16_wo.angles = None
    bf16_wo.wo_a = lambda grouped: torch.bmm(grouped.float(), w_o_a.transpose(1, 2).float()).to(torch.bfloat16)
    bf16_wo.wo_b = lambda mid: (mid.float() @ w_o_b.float().t()).to(torch.bfloat16)
    yo_bf16 = bf16_wo(
        attn_x, lora_overlay=bufs, lora_layer=0,
        lora_params=(req_slots, req_scales, span_slots, span_scales, span_gate),
    )
    torch.testing.assert_close(yo_bf16[:4].float(), ref_wo[:4], atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(yo_bf16[5:].float(), ref_wo[5:], atol=4e-2, rtol=3e-2)

    # 6 & 7. shared_w1 + shared_w3 via apply_lora_shared_w13
    gu_base = torch.randn((6, 2 * dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16)
    gu_base[4] = _inject_bf16_sentinels(gu_base[4])
    gu_t4_bits = _bf16_bits(gu_base[4]).clone()
    gu_out = gu_base.clone()
    apply_lora_shared_w13(
        gu_out, x_in, bufs, 0, req_slots, req_scales,
        span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=span_gate,
    )
    assert torch.equal(_bf16_bits(gu_out[4]), gu_t4_bits)
    ref_gu = gu_base.float()
    ref_gu[:, : dims["shared_intermediate"]] += _ref_dual_delta(x_in.float(), "w1")
    ref_gu[:, dims["shared_intermediate"] :] += _ref_dual_delta(x_in.float(), "w3")
    torch.testing.assert_close(gu_out[:4].float(), ref_gu[:4], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gu_out[5:].float(), ref_gu[5:], atol=2e-2, rtol=2e-2)

    # 8. shared_w2 via apply_lora_swiglu_down AND PreparedMLP
    down_base = torch.randn((6, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    down_base[4] = _inject_bf16_sentinels(down_base[4])
    down_t4_bits = _bf16_bits(down_base[4]).clone()
    down_out = down_base.clone()
    apply_lora_swiglu_down(
        down_out, gu_out, bufs, 0, req_slots, req_scales,
        span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=span_gate,
    )
    assert torch.equal(_bf16_bits(down_out[4]), down_t4_bits)
    swiglu_act = _swiglu_cpu(gu_out)
    ref_down = down_base.float() + _ref_dual_delta(swiglu_act, "w2")
    torch.testing.assert_close(down_out[:4].float(), ref_down[:4], atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(down_out[5:].float(), ref_down[5:], atol=3e-2, rtol=3e-2)

    # PreparedMLP end-to-end with 5-tuple lora_params
    w1_base = torch.randn((dims["shared_intermediate"], dims["hidden_size"]), generator=gen, dtype=torch.bfloat16) * 0.1
    w3_base = torch.randn((dims["shared_intermediate"], dims["hidden_size"]), generator=gen, dtype=torch.bfloat16) * 0.1
    w2_base = torch.randn((dims["hidden_size"], dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16) * 0.1
    w13_base = torch.cat((w1_base, w3_base), dim=0)
    mlp = object.__new__(PreparedMLP)
    mlp._functional_layout = (None,) * 9
    mlp.swiglu_limit = float("inf")
    mlp.round_silu = False
    mlp.clamp_after_silu = False
    mlp.swiglu_alpha = 1.0
    mlp.swiglu_beta = 0.0
    mlp.up_projection = lambda src: (src.float() @ w13_base.float().t()).to(torch.bfloat16)
    mlp.fused_swiglu_down = lambda gu, residual=None: (
        (_swiglu_cpu(gu, round_silu=False) @ w2_base.float().t()).to(torch.bfloat16)
        + (0 if residual is None else residual)
    )
    mlp.fused_act_down = None
    mlp_out = mlp(
        x_in, lora_overlay=bufs, lora_layer=0,
        lora_params=(req_slots, req_scales, span_slots, span_scales, span_gate),
    )
    ref_mlp_gu = torch.cat((x_in.float() @ w1_base.float().t(), x_in.float() @ w3_base.float().t()), dim=-1)
    ref_mlp_gu[:, : dims["shared_intermediate"]] += _ref_dual_delta(x_in.float(), "w1")
    ref_mlp_gu[:, dims["shared_intermediate"] :] += _ref_dual_delta(x_in.float(), "w3")
    ref_mlp_act = _swiglu_cpu(ref_mlp_gu.to(torch.bfloat16))
    ref_mlp = (ref_mlp_act @ w2_base.float().t()) + _ref_dual_delta(ref_mlp_act, "w2")
    torch.testing.assert_close(mlp_out.float(), ref_mlp, atol=4e-2, rtol=3e-2)


def test_lora_params_slice_index_select_and_shard_attention_inputs():
    req_s = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    req_c = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    sp_s = torch.tensor([4, -1, 6, 7], dtype=torch.int32)
    sp_c = torch.tensor([0.5, 0.0, 0.25, -0.5], dtype=torch.float32)
    gate = torch.tensor([1], dtype=torch.int32)

    p5 = (req_s, req_c, sp_s, sp_c, gate)
    sl = slice_lora_params(p5, slice(1, 3))
    assert len(sl) == 5
    assert sl[0].tolist() == [1, 2]
    assert sl[2].tolist() == [-1, 6]
    assert sl[4] is gate

    idx = torch.tensor([3, 0], dtype=torch.int64)
    sel = index_select_lora_params(p5, idx)
    assert len(sel) == 5
    assert sel[0].tolist() == [3, 0]
    assert sel[2].tolist() == [7, 4]
    assert sel[4] is gate

    # ShardAttentionInputs DMA tuple resolution
    sh_dma = ShardAttentionInputs(
        window_indices=(torch.zeros((2,), dtype=torch.int32), torch.zeros((2,), dtype=torch.int32)),
        window_lengths=(torch.zeros((2,), dtype=torch.int32), torch.zeros((2,), dtype=torch.int32)),
        angles={},
        lora_slots=(req_s[:2], req_s[2:]),
        lora_scales=(req_c[:2], req_c[2:]),
        span_lora_slots=(sp_s[:2], sp_s[2:]),
        span_lora_scales=(sp_c[:2], sp_c[2:]),
        span_lora_active=gate,
    )
    resolved_b = PreparedAttention._resolve_shard_lora_params(None, sh_dma, half_idx=1)
    assert resolved_b is not None and len(resolved_b) == 5
    assert resolved_b[0].tolist() == [2, 3]
    assert resolved_b[2].tolist() == [6, 7]
    assert resolved_b[4] is gate

    # RoCE single-tensor resolution
    sh_roce = ShardAttentionInputs(
        window_indices=torch.zeros((4,), dtype=torch.int32),
        window_lengths=torch.zeros((4,), dtype=torch.int32),
        angles={},
        lora_slots=req_s,
        lora_scales=req_c,
        span_lora_slots=sp_s,
        span_lora_scales=sp_c,
        span_lora_active=gate,
    )
    resolved_r = PreparedAttention._resolve_shard_lora_params(None, sh_roce, half_idx=None)
    assert resolved_r is not None and len(resolved_r) == 5
    assert resolved_r[0].tolist() == [0, 1, 2, 3]
    assert resolved_r[2].tolist() == [4, -1, 6, 7]


# ---------------------------------------------------------------------------
# 3. Multi-profile 4-stream dynamic steering (P=8) + span-masked rules
# ---------------------------------------------------------------------------


def _write_ablate_rule(
    steer: DynamicSteeringBuffers,
    slot: int,
    direction: torch.Tensor,
    layer_start: int,
    layer_end: int,
    betas: tuple[float, float, float, float],
    *,
    stream_mask: int = 0xF,
    flags: int = 0,
    profile: int = 0,
) -> None:
    if steer.num_profiles > 1:
        steer.obs_steer_ablate_dirs[profile, slot].copy_(direction)
        steer.obs_steer_ablate_meta[profile, slot] = torch.tensor(
            [layer_start, layer_end, stream_mask, flags], dtype=torch.int32
        )
        steer.obs_steer_ablate_betas[profile, slot] = torch.tensor(betas, dtype=torch.float32)
        cur = int(steer.obs_steer_flags[profile, 0].item())
        steer.obs_steer_flags[profile, 0] = max(cur, slot + 1)
        steer.obs_steer_global_active[0] = 1
    else:
        steer.obs_steer_ablate_dirs[slot].copy_(direction)
        steer.obs_steer_ablate_meta[slot] = torch.tensor(
            [layer_start, layer_end, stream_mask, flags], dtype=torch.int32
        )
        steer.obs_steer_ablate_betas[slot] = torch.tensor(betas, dtype=torch.float32)
        cur = int(steer.obs_steer_flags[0].item())
        steer.obs_steer_flags[0] = max(cur, slot + 1)


def _write_add_vector(
    steer: DynamicSteeringBuffers,
    layer_idx: int,
    vec: torch.Tensor,
    *,
    mode: str,
    untrusted_only: bool = False,
    profile: int = 0,
) -> None:
    bit = ADD_MASK_PLAIN_BIT if mode == "plain" else ADD_MASK_RMS_BIT
    if untrusted_only:
        bit |= ADD_MASK_PLAIN_UNTRUSTED_ONLY if mode == "plain" else ADD_MASK_RMS_UNTRUSTED_ONLY
    if steer.num_profiles > 1:
        target = steer.obs_steer_add_plain if mode == "plain" else steer.obs_steer_add_rms
        target[profile, layer_idx].copy_(vec)
        steer.obs_steer_add_mask[profile, layer_idx] = int(steer.obs_steer_add_mask[profile, layer_idx].item()) | bit
        steer.obs_steer_flags[profile, 1] = 1
        steer.obs_steer_global_active[0] = 1
    else:
        target = steer.obs_steer_add_plain if mode == "plain" else steer.obs_steer_add_rms
        target[layer_idx].copy_(vec)
        steer.obs_steer_add_mask[layer_idx] = int(steer.obs_steer_add_mask[layer_idx].item()) | bit
        steer.obs_steer_flags[1] = 1


def _ref_dynamic_steering_4stream(
    residual: torch.Tensor,
    steering: DynamicSteeringBuffers,
    layer_idx: int,
    token_profiles: torch.Tensor | None,
    untrusted_mask: torch.Tensor | None,
) -> torch.Tensor:
    out = residual.float().clone()
    T, _, H = out.shape
    multi = steering.num_profiles > 1
    if multi and int(steering.obs_steer_global_active[0].item()) == 0:
        return residual.clone()
    for t in range(T):
        if token_profiles is not None:
            prof = int(token_profiles[t].item())
            if prof < 0 or prof >= steering.num_profiles:
                continue
        else:
            prof = 0
        flags = steering.obs_steer_flags[prof] if multi else steering.obs_steer_flags
        ablate_n = int(flags[0].item())
        add_on = int(flags[1].item())
        if ablate_n == 0 and add_on == 0:
            continue
        is_untr = 1 if (untrusted_mask is not None and int(untrusted_mask[t].item()) != 0) else 0
        x = out[t]  # [4, H]
        if ablate_n > 0:
            dirs = steering.obs_steer_ablate_dirs[prof] if multi else steering.obs_steer_ablate_dirs
            meta = steering.obs_steer_ablate_meta[prof] if multi else steering.obs_steer_ablate_meta
            betas = steering.obs_steer_ablate_betas[prof] if multi else steering.obs_steer_ablate_betas
            for k in range(ablate_n):
                l_start = int(meta[k, 0].item())
                l_end = int(meta[k, 1].item())
                s_mask = int(meta[k, 2].item())
                rflags = int(meta[k, 3].item())
                if not (l_start <= layer_idx <= l_end):
                    continue
                if (rflags & ABLATE_FLAG_UNTRUSTED_ONLY) and is_untr == 0:
                    continue
                if (rflags & ABLATE_FLAG_TRUSTED_ONLY) and is_untr != 0:
                    continue
                u = dirs[k]
                pos_only = bool(rflags & ABLATE_FLAG_POSITIVE_ONLY)
                for s in range(4):
                    if (s_mask & (1 << s)) == 0:
                        continue
                    beta = float(betas[k, s].item())
                    if beta == 0.0:
                        continue
                    hv = x[s]
                    dot = float((hv * u).sum().item())
                    if pos_only:
                        sq = float((hv * hv).sum().item())
                        if sq > 100.0 * H or dot <= 0.0:
                            continue
                    if dot != 0.0:
                        x[s] = (hv - beta * dot * u).to(torch.bfloat16).float()
        if add_on != 0:
            mask_val = int((steering.obs_steer_add_mask[prof, layer_idx] if multi else steering.obs_steer_add_mask[layer_idx]).item())
            if mask_val & ADD_MASK_PLAIN_BIT:
                if not ((mask_val & ADD_MASK_PLAIN_UNTRUSTED_ONLY) and is_untr == 0):
                    v = steering.obs_steer_add_plain[prof, layer_idx] if multi else steering.obs_steer_add_plain[layer_idx]
                    x = (x + v).to(torch.bfloat16).float()
            if mask_val & ADD_MASK_RMS_BIT:
                if not ((mask_val & ADD_MASK_RMS_UNTRUSTED_ONLY) and is_untr == 0):
                    rms = torch.sqrt((x * x).mean(dim=-1) + 1e-6)
                    v = steering.obs_steer_add_rms[prof, layer_idx] if multi else steering.obs_steer_add_rms[layer_idx]
                    scale = torch.where(rms <= 10.0, rms, torch.zeros_like(rms))
                    x = (x + scale.unsqueeze(-1) * v).to(torch.bfloat16).float()
        out[t] = x
    return out.to(torch.bfloat16)


def test_multi_profile_dynamic_steering_buffers_idle_parity_and_span_rules():
    P, L, H, req_cap = 8, 4, 64, 16
    steer = DynamicSteeringBuffers.allocate(
        "cpu", num_layers=L, hidden_size=H, num_profiles=P, request_capacity=req_cap
    )
    named = steer.buffers()
    assert set(DYNAMIC_STEERING_MULTI_PROFILE_BUFFER_NAMES).issubset(named.keys())
    assert STEER_GLOBAL_ACTIVE_BUFFER in named
    assert STEER_PROFILES_BUFFER in named
    assert steer.obs_steer_global_active.shape == (1,)
    assert steer.obs_steer_flags.shape == (P, 2)
    assert steer.obs_steer_ablate_dirs.shape == (P, 16, H)
    assert steer.obs_steer_ablate_meta.shape == (P, 16, 4)
    assert steer.obs_steer_ablate_betas.shape == (P, 16, 4)
    assert steer.obs_steer_add_mask.shape == (P, L)
    assert steer.obs_steer_add_plain.shape == (P, L, 4, H)
    assert steer.obs_steer_add_rms.shape == (P, L, 4, H)
    assert steer.steer_profiles.shape == (req_cap,)
    assert bool((steer.steer_profiles == STEER_PROFILE_DEFAULT).all())
    assert steer.nbytes == estimate_dynamic_steering_bytes(
        num_layers=L, hidden_size=H, num_profiles=P, request_capacity=req_cap
    )

    gen = torch.Generator().manual_seed(4242)
    T = 8
    res_base = torch.randn((T, 4, H), generator=gen, dtype=torch.bfloat16) * 0.5
    # Token 6 triggers BOS-sink guard (rms > 10.0 on stream 0, <= 10.0 on stream 1).
    res_base[6, 0] = 20.0
    res_base[6, 1] = 0.5
    # Token 3 is bypass (-1), token 4 is inactive profile (profile 4), token 7 is OOB profile (profile 9).
    for idle_t in (3, 4, 7):
        res_base[idle_t] = _inject_bf16_sentinels(res_base[idle_t])

    token_profiles = torch.tensor([0, 0, 2, -1, 4, 7, 7, 9], dtype=torch.int32)
    untrusted_mask = torch.tensor([0, 1, 1, 1, 1, 0, 1, 1], dtype=torch.int32)

    def _run_triton_lab(res_tensor: torch.Tensor, layer_idx: int, suppress_flag=None):
        res_out = res_tensor.clone()
        sup_ptr = suppress_flag if suppress_flag is not None else torch.zeros((1,), dtype=torch.int32)
        _dynamic_steering_lab_4stream_kernel[(4, T)](
            steer.obs_steer_global_active,
            steer.obs_steer_flags,
            sup_ptr,
            token_profiles,
            untrusted_mask,
            steer.obs_steer_ablate_dirs,
            steer.obs_steer_ablate_meta,
            steer.obs_steer_ablate_betas,
            steer.obs_steer_add_mask,
            steer.obs_steer_add_plain,
            steer.obs_steer_add_rms,
            res_out,
            steer.obs_steer_flags.stride(0),
            steer.obs_steer_ablate_dirs.stride(0),
            steer.obs_steer_ablate_meta.stride(0),
            steer.obs_steer_ablate_betas.stride(0),
            steer.obs_steer_add_mask.stride(0),
            steer.obs_steer_add_plain.stride(0),
            steer.obs_steer_add_rms.stride(0),
            res_out.stride(0),
            res_out.stride(1),
            layer_idx,
            NUM_PROFILES=P,
            HIDDEN=H,
            MAX_ABLATE=16,
            BLOCK_D=64,
            MULTI_PROFILE=True,
            HAS_SUPPRESS=suppress_flag is not None,
            HAS_TOKEN_PROFILES=True,
            HAS_UNTRUSTED_MASK=True,
        )
        return res_out

    # --- Phase A: 0-ULP idle when global_active == 0 ---
    res_idle_sent = _inject_bf16_sentinels(res_base.clone())
    idle_bits = _bf16_bits(res_idle_sent).clone()
    assert torch.equal(_bf16_bits(_run_triton_lab(res_idle_sent, 1)), idle_bits)
    res_cpu_idle = res_idle_sent.clone()
    apply_dynamic_steering(
        res_cpu_idle, steer, layer_idx=1, token_profiles=token_profiles, untrusted_mask=untrusted_mask
    )
    assert torch.equal(_bf16_bits(res_cpu_idle), idle_bits)

    # --- Phase B: Populate distinct rules across profiles 0, 2, 7 (leave profile 4 inactive) ---
    u0 = torch.randn((H,), generator=gen, dtype=torch.float32)
    u0 = u0 / u0.norm()
    u1 = torch.randn((H,), generator=gen, dtype=torch.float32)
    u1 = u1 / u1.norm()
    u2 = torch.randn((H,), generator=gen, dtype=torch.float32)
    u2 = u2 / u2.norm()

    # Profile 0:
    # - rule 0: UNTRUSTED_ONLY + POSITIVE_ONLY (fires on t=1, skipped on t=0)
    # - rule 1: TRUSTED_ONLY (fires on t=0, skipped on t=1)
    # - rule 2: UNTRUSTED_ONLY | TRUSTED_ONLY (impossible -> skipped on both t=0 and t=1)
    # - plain add: UNTRUSTED_ONLY (fires on t=1 only)
    # - rms add: unconditional (fires on both t=0 and t=1)
    _write_ablate_rule(
        steer, 0, u0, 1, 2, (0.8, 0.4, 0.6, 0.2),
        flags=ABLATE_FLAG_POSITIVE_ONLY | ABLATE_FLAG_UNTRUSTED_ONLY,
        profile=0,
    )
    _write_ablate_rule(
        steer, 1, u1, 0, 3, (0.5, 0.5, 0.5, 0.5),
        flags=ABLATE_FLAG_TRUSTED_ONLY,
        profile=0,
    )
    _write_ablate_rule(
        steer, 2, u2, 0, 3, (1.0, 1.0, 1.0, 1.0),
        flags=ABLATE_FLAG_UNTRUSTED_ONLY | ABLATE_FLAG_TRUSTED_ONLY,
        profile=0,
    )
    v_p0_plain = torch.randn((4, H), generator=gen, dtype=torch.float32) * 0.2
    v_p0_rms = torch.randn((4, H), generator=gen, dtype=torch.float32) * 0.15
    _write_add_vector(steer, 1, v_p0_plain, mode="plain", untrusted_only=True, profile=0)
    _write_add_vector(steer, 1, v_p0_rms, mode="rms", untrusted_only=False, profile=0)

    # Profile 2: unconditional ablation + plain add (t=2)
    _write_ablate_rule(steer, 0, u2, 1, 1, (0.9, 0.1, 0.2, 0.3), flags=0, profile=2)
    v_p2_plain = torch.randn((4, H), generator=gen, dtype=torch.float32) * 0.25
    _write_add_vector(steer, 1, v_p2_plain, mode="plain", profile=2)

    # Profile 7: plain add unconditional + rms add UNTRUSTED_ONLY (tests BOS-sink on t=6 & trusted skip on t=5)
    v_p7_plain = torch.randn((4, H), generator=gen, dtype=torch.float32) * 0.2
    v_p7_rms = torch.randn((4, H), generator=gen, dtype=torch.float32) * 0.3
    _write_add_vector(steer, 1, v_p7_plain, mode="plain", untrusted_only=False, profile=7)
    _write_add_vector(steer, 1, v_p7_rms, mode="rms", untrusted_only=True, profile=7)
    assert int(steer.obs_steer_global_active[0].item()) == 1

    # Verify suppress_flag == 1 preserves 0-ULP bit-exact even when active!
    sup_on = torch.ones((1,), dtype=torch.int32)
    assert torch.equal(_bf16_bits(_run_triton_lab(res_idle_sent, 1, suppress_flag=sup_on)), idle_bits)
    res_sup_cpu = res_idle_sent.clone()
    apply_dynamic_steering(
        res_sup_cpu, steer, layer_idx=1, suppress_flag=sup_on,
        token_profiles=token_profiles, untrusted_mask=untrusted_mask,
    )
    assert torch.equal(_bf16_bits(res_sup_cpu), idle_bits)

    # Active execution: compare CPU wrapper AND direct Triton kernel against PyTorch reference.
    ref = _ref_dynamic_steering_4stream(res_base, steer, 1, token_profiles, untrusted_mask)
    triton_out = _run_triton_lab(res_base, 1)
    cpu_out = res_base.clone()
    apply_dynamic_steering(
        cpu_out, steer, layer_idx=1, token_profiles=token_profiles, untrusted_mask=untrusted_mask
    )

    # Bypass (t=3), inactive profile 4 (t=4), and OOB profile 9 (t=7) MUST be bit-exact 0-ULP!
    for idle_t in (3, 4, 7):
        assert torch.equal(_bf16_bits(triton_out[idle_t]), _bf16_bits(res_base[idle_t]))
        assert torch.equal(_bf16_bits(cpu_out[idle_t]), _bf16_bits(res_base[idle_t]))

    # Active rows match reference closely (BF16 rounding tolerance).
    for act_t in (0, 1, 2, 5, 6):
        torch.testing.assert_close(triton_out[act_t].float(), ref[act_t].float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(cpu_out[act_t].float(), ref[act_t].float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(triton_out[act_t].float(), cpu_out[act_t].float(), atol=1e-2, rtol=1e-2)

    # Confirm BOS-sink guard specifically skipped rms add on t=6 stream 0 while applying plain add.
    expected_t6_s0 = (res_base[6, 0].float() + v_p7_plain[0]).to(torch.bfloat16)
    torch.testing.assert_close(triton_out[6, 0].float(), expected_t6_s0.float(), atol=1e-1, rtol=1e-2)
    # Confirm t=5 (trusted, profile 7) got plain add ONLY, NOT rms add.
    expected_t5 = (res_base[5].float() + v_p7_plain).to(torch.bfloat16)
    torch.testing.assert_close(triton_out[5].float(), expected_t5.float(), atol=1e-2, rtol=1e-2)


def test_single_profile_dynamic_steering_keeps_legacy_shapes_and_supports_span_and_bypass():
    L, H, req_cap = 3, 64, 8
    steer = DynamicSteeringBuffers.allocate("cpu", num_layers=L, hidden_size=H, num_profiles=1, request_capacity=req_cap)
    named = steer.buffers()
    # Exact Wave 1/2 shapes preserved for all 7 core steering tensors, plus steer_profiles input.
    for k in DYNAMIC_STEERING_BUFFER_NAMES:
        assert k in named
    assert STEER_GLOBAL_ACTIVE_BUFFER not in named
    assert steer.obs_steer_flags.shape == (2,)
    assert steer.obs_steer_ablate_dirs.shape == (16, H)
    assert steer.obs_steer_add_mask.shape == (L,)
    assert steer.steer_profiles is not None and steer.steer_profiles.shape == (req_cap,)

    gen = torch.Generator().manual_seed(999)
    u = torch.randn((H,), generator=gen, dtype=torch.float32)
    u = u / u.norm()
    _write_ablate_rule(steer, 0, u, 0, 2, (0.7, 0.7, 0.7, 0.7), flags=ABLATE_FLAG_UNTRUSTED_ONLY)
    v = torch.randn((4, H), generator=gen, dtype=torch.float32) * 0.2
    _write_add_vector(steer, 0, v, mode="plain", untrusted_only=True)

    spans = UntrustedSpansBuffers.allocate(req_cap, "cpu")
    spans.set_row_spans(0, [(1, 2)])
    spans.set_row_spans(1, [(0, 5)])
    # Row 1 bypasses steering via steer_profile=-1.0 even though token is untrusted!
    steer.steer_profiles[0] = 0.0
    steer.steer_profiles[1] = -1.0

    req_rows = torch.tensor([0, 0, 1], dtype=torch.int64)
    positions = torch.tensor([0, 1, 1], dtype=torch.int64)
    res = torch.randn((3, 4, H), generator=gen, dtype=torch.bfloat16) * 0.5
    res[0] = _inject_bf16_sentinels(res[0])  # trusted -> untouched
    res[2] = _inject_bf16_sentinels(res[2])  # profile=-1 bypass -> untouched
    orig_t0 = _bf16_bits(res[0]).clone()
    orig_t2 = _bf16_bits(res[2]).clone()

    out = res.clone()
    apply_dynamic_steering(
        out, steer, layer_idx=0, request_rows=req_rows, positions=positions, untrusted_spans=spans
    )
    assert torch.equal(_bf16_bits(out[0]), orig_t0)
    assert torch.equal(_bf16_bits(out[2]), orig_t2)
    # Token 1 (row 0, pos 1 -> untrusted, profile 0) WAS steered.
    ref_t1 = _ref_dynamic_steering_4stream(
        res[1:2], steer, 0, torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.int32)
    )[0]
    torch.testing.assert_close(out[1].float(), ref_t1.float(), atol=1e-2, rtol=1e-2)

    # Also test _SteeredPost and _SteeredCarryMHC hook propagation with token_indices.
    meta = SimpleNamespace(requests=req_rows, positions=positions)
    raw_post = lambda src, r, p_, c_, out=None: r.clone()
    steered_post = _SteeredPost(raw_post, steer, 0, untrusted_spans=spans)
    sub_idx = torch.tensor([1, 2], dtype=torch.int64)
    post_out = _call_post(
        steered_post, None, res[sub_idx], None, None,
        metadata=meta, token_indices=sub_idx,
    )
    torch.testing.assert_close(post_out[0].float(), ref_t1.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(_bf16_bits(post_out[1]), orig_t2)

    captured_inner = []
    inner_hc = lambda r, **kw: (captured_inner.append(r.clone()) or (r, None, None, r))
    carry = _SteeredCarryMHC(raw_post, inner_hc, steer, 0, untrusted_spans=spans)
    _call_hc(carry, None, res[sub_idx], None, None, pre_mix=None, pre_out=None, metadata=meta, token_indices=sub_idx)
    assert len(captured_inner) == 1
    torch.testing.assert_close(captured_inner[0][0].float(), ref_t1.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(_bf16_bits(captured_inner[0][1]), orig_t2)


# ---------------------------------------------------------------------------
# 4. Hot MoE router logit bias socket (P=8 x 40 x 384)
# ---------------------------------------------------------------------------


def test_router_bias_buffers_zero_ulp_idle_parity_and_topk_flip():
    P, L, E, req_cap = 8, 40, 384, 32
    rb = RouterBiasBuffers.allocate(
        P, "cpu", num_layers=L, num_experts=E, request_capacity=req_cap
    )
    named = rb.buffers()
    assert set(ROUTER_BIAS_BUFFER_NAMES).issubset(named.keys())
    assert named[ROUTER_BIAS_ENABLE_BUFFER].shape == (1,)
    assert named[ROUTER_BIAS_ENABLE_BUFFER].dtype == torch.int32
    assert named[ROUTER_BIAS_ACTIVE_BUFFER].shape == (P, L)
    assert named[ROUTER_BIAS_ACTIVE_BUFFER].dtype == torch.int32
    assert named[ROUTER_BIAS_TABLE_BUFFER].shape == (P, L, E)
    assert named[ROUTER_BIAS_TABLE_BUFFER].dtype == torch.bfloat16
    assert named[ROUTER_BIAS_TABLE_BUFFER].nbytes == 245_760
    assert named[ROUTER_PROFILES_BUFFER].shape == (req_cap,)
    assert named[ROUTER_PROFILES_BUFFER].dtype == torch.float32
    assert bool((named[ROUTER_PROFILES_BUFFER] == ROUTER_PROFILE_DEFAULT).all())
    assert rb.nbytes == estimate_router_bias_bytes(
        num_profiles=P, num_layers=L, num_experts=E, request_capacity=req_cap
    )

    gen = torch.Generator().manual_seed(1337)
    T = 6
    layer_idx = 17
    logits_base = torch.randn((T, E), generator=gen, dtype=torch.float32) * 0.5
    # Inject -0.0 and quiet NaN payloads on rows that should remain untouched.
    logits_sent = _inject_f32_sentinels(logits_base.clone())
    sent_bits = _f32_bits(logits_sent).clone()

    # Token profiles:
    # t=0: profile 0 (active on layer 17)
    # t=1: profile 5 (active on layer 17, boosts experts 376..383 to force Top-8 flip)
    # t=2: profile -1 (bypass -> 0-ULP!)
    # t=3: profile 3 (active on layer 18 ONLY, inactive on layer 17 -> 0-ULP!)
    # t=4: profile 7 (active on layer 17)
    # t=5: profile 9 (OOB >= P -> 0-ULP!)
    token_profiles = torch.tensor([0, 5, -1, 3, 7, 9], dtype=torch.int32)

    def _run_triton_rb(logits: torch.Tensor):
        out = logits.clone()
        block_e = 128
        _router_bias_add_kernel[(T, triton.cdiv(E, block_e))](
            rb.obs_router_bias_enable,
            rb.obs_router_bias_active,
            rb.obs_router_bias_table,
            token_profiles,
            out,
            rb.obs_router_bias_active.stride(0),
            rb.obs_router_bias_table.stride(0),
            rb.obs_router_bias_table.stride(1),
            out.stride(0),
            layer_idx,
            NUM_PROFILES=P,
            NUM_EXPERTS=E,
            BLOCK_E=block_e,
        )
        return out

    # --- Phase A: 0-ULP idle when obs_router_bias_enable == 0 ---
    assert torch.equal(_f32_bits(_run_triton_rb(logits_sent)), sent_bits)
    cpu_idle = logits_sent.clone()
    apply_router_bias(cpu_idle, rb, layer_idx=layer_idx, token_profiles=token_profiles)
    assert torch.equal(_f32_bits(cpu_idle), sent_bits)

    # --- Phase B: Populate biases and verify exact FP32/BF16 addition & Top-K flip ---
    b0 = torch.randn((E,), generator=gen, dtype=torch.float32) * 0.4
    b5 = torch.zeros((E,), dtype=torch.float32)
    b5[376:384] = 8.0
    b5[:16] = -8.0
    b3_other = torch.full((E,), 5.0, dtype=torch.float32)
    b7 = torch.randn((E,), generator=gen, dtype=torch.float32) * 0.3

    rb.set_profile_layer_bias(0, layer_idx, b0)
    rb.set_profile_layer_bias(5, layer_idx, b5)
    rb.set_profile_layer_bias(3, layer_idx + 1, b3_other)  # different layer!
    rb.set_profile_layer_bias(7, layer_idx, b7)
    assert int(rb.obs_router_bias_enable[0].item()) == 1

    # Put sentinels on idle rows (t=2 bypass, t=3 inactive layer, t=5 OOB)
    logits_active = logits_base.clone()
    for idle_t in (2, 3, 5):
        logits_active[idle_t] = _inject_f32_sentinels(logits_active[idle_t])

    triton_out = _run_triton_rb(logits_active)
    cpu_out = logits_active.clone()
    apply_router_bias(cpu_out, rb, layer_idx=layer_idx, token_profiles=token_profiles)

    # Idle rows are bit-exact 0-ULP in both Triton and CPU paths!
    for idle_t in (2, 3, 5):
        assert torch.equal(_f32_bits(triton_out[idle_t]), _f32_bits(logits_active[idle_t]))
        assert torch.equal(_f32_bits(cpu_out[idle_t]), _f32_bits(logits_active[idle_t]))

    # Active rows match exact FP32 + BF16->FP32 reference bit-for-bit!
    for act_t, prof in ((0, 0), (1, 5), (4, 7)):
        ref = logits_active[act_t] + rb.obs_router_bias_table[prof, layer_idx].to(torch.float32)
        assert torch.equal(_f32_bits(triton_out[act_t]), _f32_bits(ref))
        assert torch.equal(_f32_bits(cpu_out[act_t]), _f32_bits(ref))

    # Top-8 expert flip verification on t=1 (profile 5) vs t=2 (bypass).
    top8_before_t1 = set(torch.topk(logits_active[1], k=8).indices.tolist())
    top8_after_t1 = set(torch.topk(triton_out[1], k=8).indices.tolist())
    assert top8_before_t1 != set(range(376, 384))
    assert top8_after_t1 == set(range(376, 384))

    # BF16 router_logits path works cleanly too.
    logits_bf16 = logits_base.to(torch.bfloat16)
    logits_bf16_out = logits_bf16.clone()
    apply_router_bias(logits_bf16_out, rb, layer_idx=layer_idx, token_profiles=token_profiles)
    ref_bf16_t1 = (logits_bf16[1].float() + rb.obs_router_bias_table[5, layer_idx].float()).to(torch.bfloat16)
    torch.testing.assert_close(logits_bf16_out[1].float(), ref_bf16_t1.float(), atol=0.0, rtol=0.0)

    # Fused router+TopK guard disables fusion iff router_bias is attached.
    fake_policy = SimpleNamespace(decode=SimpleNamespace(fused_router_topk=True))
    fake_weights_experts = SimpleNamespace(router=torch.zeros((E, 64), dtype=torch.bfloat16))
    assert _can_use_fused_router_topk(
        policy=fake_policy,
        use_ffn_fused_mhc=True,
        tokens=4,
        device=torch.device("cpu"),
        experts=E,
        top_k=8,
        weights_experts=fake_weights_experts,
        router_bias=rb,
    ) is False
    # Verify PreparedLayer._prepare_ffn_shard applies router_bias before routing.
    layer_stub = object.__new__(PreparedLayer)
    layer_stub.index = layer_idx
    layer_stub.router_bias = rb
    layer_stub.router_projection = lambda x: logits_base[:2].clone()
    seen_logits = []

    def _capture_router(logits, image_mask=None, num_valid_tokens=None):
        seen_logits.append(logits.clone())
        top_vals, top_ids = torch.topk(logits, k=8, dim=-1)
        return SimpleNamespace(ids=top_ids.to(torch.int32), weights=top_vals.to(torch.float32))

    layer_stub.router = _capture_router
    layer_stub.hot_map = None
    layer_stub.ffn_packed_gather = False
    layer_stub.ffn_quantizer_plan = None
    layer_stub._prepare_ffn_shard(
        torch.zeros((2, 64), dtype=torch.bfloat16), None, torch.tensor([2], dtype=torch.int32),
        router_profiles=token_profiles[:2],
    )
    assert len(seen_logits) == 1
    assert set(torch.topk(seen_logits[0][1], k=8).indices.tolist()) == set(range(376, 384))


# ---------------------------------------------------------------------------
# 5. Contract binding, CLI validation, VRAM accounting & staged-compile guard
# ---------------------------------------------------------------------------


def test_lab_core_v1_contract_cli_vram_namespaces_and_staged_guard():
    # 1. Direct contract helpers
    inputs_s = {"decode": c.text_inputs("decode"), "prefill": c.text_inputs("prefill"), "vision": {}}
    assert bind_dynamic_steering_contract(inputs_s, profiles=0) == ()
    assert STEER_PROFILES_BUFFER not in inputs_s["decode"]
    sp_params = bind_dynamic_steering_contract(inputs_s, profiles=8)
    assert len(sp_params) == 1
    assert sp_params[0] == c.core_parameter(
        STEER_PROFILE_PARAMETER, STEER_PROFILE_DEFAULT, minimum=STEER_PROFILE_MIN, maximum=7.0
    )
    assert inputs_s["decode"][STEER_PROFILES_BUFFER]["parameter"] == STEER_PROFILE_PARAMETER
    assert STEER_PROFILES_BUFFER not in inputs_s["vision"]

    inputs_r = {"decode": c.text_inputs("decode"), "prefill": c.text_inputs("prefill"), "vision": {}}
    assert bind_router_bias_contract(inputs_r, profiles=0) == ()
    assert ROUTER_PROFILES_BUFFER not in inputs_r["decode"]
    rb_params = bind_router_bias_contract(inputs_r, profiles=8)
    assert len(rb_params) == 1
    assert rb_params[0] == c.core_parameter(
        ROUTER_PROFILE_PARAMETER, ROUTER_PROFILE_DEFAULT, minimum=ROUTER_PROFILE_DEFAULT, maximum=7.0
    )
    assert inputs_r["decode"][ROUTER_PROFILES_BUFFER]["parameter"] == ROUTER_PROFILE_PARAMETER
    assert ROUTER_PROFILES_BUFFER not in inputs_r["vision"]

    # 2. Full DS41 Lab Core v1 contract with all 7 core parameters + Vision ON
    pool_stub = SimpleNamespace(
        pages={},
        layout=SimpleNamespace(row_bytes=64, region=lambda _name: SimpleNamespace(offset=0, nbytes=8)),
        config=SimpleNamespace(text={"compress_ratios": [0] * 40}),
    )
    sigs = {
        "decode1": GraphSignature(
            "decode",
            1,
            1,
            (
                "token_ids",
                "steering_scales",
                "lora_slots",
                "lora_scales",
                "span_lora_slots",
                "span_lora_scales",
                "steer_profiles",
                "router_profiles",
            ),
        ),
        "vision576": GraphSignature("vision", 1, 576, ("vision_patches",)),
    }
    bufs_map = {
        "state_pool": torch.zeros((2, 64), dtype=torch.uint8),
        "request_pending_token": torch.zeros((2, 8), dtype=torch.uint8),
        "page_tables": torch.zeros((2, 4), dtype=torch.int32),
        "token_ids": torch.zeros((1,), dtype=torch.int32),
        "steering_scales": torch.zeros((4,), dtype=torch.float32),
        "lora_slots": torch.full((4,), -1.0, dtype=torch.float32),
        "lora_scales": torch.zeros((4,), dtype=torch.float32),
        "span_lora_slots": torch.full((4,), -1.0, dtype=torch.float32),
        "span_lora_scales": torch.zeros((4,), dtype=torch.float32),
        "steer_profiles": torch.zeros((4,), dtype=torch.float32),
        "router_profiles": torch.full((4,), -1.0, dtype=torch.float32),
        "vision_patches": torch.zeros((576, 16), dtype=torch.bfloat16),
    }
    contract_lab = prepare_ds41_contract(
        sigs,
        bufs_map,
        pool_stub,
        page_tokens=128,
        draft_lag=None,
        steering=True,
        lora_slots=8,
        steering_profiles=8,
        router_bias_profiles=8,
    )
    assert [cp["name"] for cp in contract_lab["core_parameters"]] == [
        "steering_scale",
        LORA_SLOT_PARAMETER,
        LORA_SCALE_PARAMETER,
        SPAN_LORA_SLOT_PARAMETER,
        SPAN_LORA_SCALE_PARAMETER,
        STEER_PROFILE_PARAMETER,
        ROUTER_PROFILE_PARAMETER,
    ]
    by_cp = {cp["name"]: cp for cp in contract_lab["core_parameters"]}
    assert by_cp[LORA_SLOT_PARAMETER]["range"]["max"] == 7.0
    assert by_cp[SPAN_LORA_SLOT_PARAMETER]["range"]["max"] == 7.0
    assert by_cp[STEER_PROFILE_PARAMETER]["range"]["max"] == 7.0
    assert by_cp[ROUTER_PROFILE_PARAMETER]["range"]["max"] == 7.0
    assert contract_lab["vision"]["feature_slots"] == 4

    # 3. DeepSeek41Parameters CLI validation, default-off omission, and exact VRAM math
    p_default = DeepSeek41Parameters()
    assert p_default.effective_steering_profiles == 0
    assert not p_default.needs_untrusted_spans
    assert "steering_profiles" not in p_default.to_dict()
    assert "router_bias_profiles" not in p_default.to_dict()

    with pytest.raises(ValueError, match="steering_profiles"):
        DeepSeek41Parameters(steering_profiles=0)
    with pytest.raises(ValueError, match="router_bias_profiles"):
        DeepSeek41Parameters(router_bias_profiles=-1)

    p_lab = DeepSeek41Parameters(
        lora_slots=8,
        lora_max_rank=64,
        lora_layers="0-39",
        steering_profiles=8,
        router_bias_profiles=8,
    )
    assert p_lab.effective_dynamic_overlays is True
    assert p_lab.effective_steering_profiles == 8
    assert p_lab.needs_untrusted_spans is True
    d_lab = p_lab.to_dict()
    assert d_lab["lora_slots"] == 8
    assert d_lab["steering_profiles"] == 8
    assert d_lab["router_bias_profiles"] == 8
    assert d_lab["dynamic_overlays"] is True

    ctx_tp4 = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=4)
    m_lab = {k: v for k, _, v in p_lab.manifest_parameters(ctx_tp4)}
    assert m_lab["lora_slots"] == 8
    assert m_lab["steering_profiles"] == 8
    assert m_lab["router_bias_profiles"] == 8
    assert m_lab["dynamic_overlays"] is True

    req_cap = request_capacity(p_lab.max_concurrency)
    base_costs = RECIPE.ranks[4]
    costs_off = p_default.adjust_rank_costs(base_costs, ctx_tp4)
    costs_lab = p_lab.adjust_rank_costs(base_costs, ctx_tp4)
    expected_lab_bytes = (
        p_lab.lora_config.estimate_device_bytes(world_size=4, row_shard_attention_layers=0, request_capacity=req_cap)
        + estimate_dynamic_steering_bytes(num_profiles=8, request_capacity=req_cap)
        + estimate_lexotomy_bytes()
        + estimate_router_bias_bytes(num_profiles=8, request_capacity=req_cap)
        + estimate_untrusted_spans_bytes(req_cap)
    )
    assert costs_lab.graph_bytes - costs_off.graph_bytes == expected_lab_bytes

    # SM103 rejects steering_profiles > 1 and router_bias_profiles > 0.
    sm103_gpu = SimpleNamespace(index=0, name="SM103", capability=(10, 3), total_bytes=180 << 30, free_bytes=170 << 30)
    with pytest.raises(UsageError, match="SM103"):
        DeepSeek41Parameters(router_bias_profiles=8).validate(
            ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=(sm103_gpu,), world_size=1)
        )
    with pytest.raises(UsageError, match="SM103"):
        DeepSeek41Parameters(steering_profiles=8).validate(
            ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=(sm103_gpu,), world_size=1)
        )

    # 4. Compilation namespace and identity payload isolation
    weights_stub = SimpleNamespace(steering=None)
    cfg_lab = PreparationConfig(parameters=p_lab, devices=(0, 1, 2, 3))
    ns_lab = build_forward_namespace(weights_stub, None, config=cfg_lab)
    assert ns_lab["dynamic_overlays"] is True
    assert ns_lab["steering_profiles"] == 8
    assert ns_lab["router_bias_profiles"] == 8
    assert ns_lab["lora_overlay"] == (8, 64, 0, 39)
    vis_excl = forward_namespace_exclude_for("vision", config=cfg_lab)
    assert "steering_profiles" in vis_excl
    assert "router_bias_profiles" in vis_excl
    assert "lora_overlay" in vis_excl
    id_lab = _preparation_identity_payload(
        {}, [], world_size=4,
        dynamic_overlays=True,
        lora_config=p_lab.lora_config,
        steering_profiles=8,
        router_bias_profiles=8,
    )
    assert id_lab["steering_profiles"] == 8
    assert id_lab["router_bias_profiles"] == 8

    # 5. Staged-compile bypass guard covers router_bias and untrusted_spans
    pol = SimpleNamespace(prefill=SimpleNamespace(staged_compile=True))
    for overlay_attr in ("router_bias", "untrusted_spans"):
        attrs = dict(
            lora_overlay=None,
            dynamic_steering=None,
            lexotomy=None,
            router_bias=None,
            untrusted_spans=None,
        )
        attrs[overlay_attr] = object()
        dec = SimpleNamespace(**attrs)
        assert _decoder_has_runtime_overlays(dec) is True
        from hyperflare_recipes.components.paged_generation import PreparedGeneration

        gen_fwd = object.__new__(PreparedGeneration)
        gen_fwd.decoder = dec
        assert wrap_staged_forward(gen_fwd, kind="decode", name="decode1", policy=pol) is gen_fwd
        assert wrap_staged_forward(gen_fwd, kind="prefill", name="prefill128", policy=pol) is gen_fwd
