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

import inspect
import math
import os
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
from hyperflare_recipes.components import lora_overlay as lora_overlay_mod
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
    _lora_dual_stage1_kernel,
    _lora_dual_stage2_add_kernel,
    _lora_inv_rope_stage1_kernel,
    _lora_stage1_kernel,
    _lora_stage2_add_kernel,
    _lora_stage2_rope_add_kernel,
    _lora_stage2_write_kernel,
    _lora_swiglu_stage1_kernel,
    _lora_wo_a_mxfp8_stage1_kernel,
    _lora_wo_b_dual_stage1_kernel,
    _lora_wo_b_stage1_kernel,
    _lora_wob_mxfp8_delta_add_kernel,
    _rotate_pairs_f32,
    _swiglu_cpu,
    apply_lora_linear,
    apply_lora_q_b,
    apply_lora_qkv_a,
    apply_lora_shared_w13,
    apply_lora_swiglu_down,
    apply_lora_wo_ab,
    apply_lora_wo_ab_from_scratch,
    clear_lora_slot,
    compute_lora_wo_a_mxfp8_from_scratch,
    compute_lora_wo_a_mxfp8_hidden,
    compute_lora_wo_a_mxfp8_hidden_pair,
    compute_lora_wo_a_mxfp8_pair_from_scratch,
    extract_wo_mid_from_scratch,
    gather_token_lora_params,
    gather_token_span_lora_params,
    index_select_lora_params,
    load_peft_lora_into_slot,
    slice_lora_params,
)
from hyperflare_recipes.components.mixed_batch import combine_mixed_metadata
from hyperflare_recipes.components.paged_batch import (
    Metadata,
    _metadata_pack_kernel,
    _paged_batch_begin_decode_meta_kernel,
    _verify_metadata_pack_kernel,
    gather_token_request_slots,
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
    PreparedDecoderBoundary,
    PreparedLayer,
    _SteeredCarryMHC,
    _SteeredPost,
    _apply_post_layer_hooks,
    _call_hc,
    _call_post,
    _can_use_fused_router_topk,
)
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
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


# ---------------------------------------------------------------------------
# 6. Wave 1.1 regressions: [P0-1], [P0-2], [P1-3a]
# ---------------------------------------------------------------------------


def test_p0_1_untrusted_spans_request_row_slot_indexing_and_suffix_propagation():
    """[P0-1] Untrusted spans index by REQUEST_ROW (request_slots), while core_parameters index by SUBMISSION_ROW."""
    req_cap = 8
    spans = UntrustedSpansBuffers.allocate(req_cap, "cpu")
    spans.set_row_spans(0, [(5, 15)])
    spans.set_row_spans(3, [(20, 30)])
    # slot 1 has NO untrusted spans (clean request).

    # 1. Single-row Prefill for slot 3 (cur_meta.requests == [0..0], row_slot_ids == [3]):
    tok_cap = 40
    live_len = 35
    prefill_meta_s3 = Metadata.pack(
        starts=torch.tensor([0], dtype=torch.int64),
        lengths=torch.tensor([live_len], dtype=torch.int32),
        state_rows=torch.tensor([1], dtype=torch.int64),
        pages=torch.zeros((1, 2), dtype=torch.int32),
        tokens=torch.arange(live_len, dtype=torch.int64).view(1, live_len),
        live_rows=torch.tensor([1], dtype=torch.int32),
        token_capacity=tok_cap,
        sample_count=1,
        max_query_tokens=tok_cap,
        row_slot_ids=torch.tensor([3], dtype=torch.int32),
    )
    assert prefill_meta_s3.requests.tolist() == [0] * tok_cap
    assert prefill_meta_s3.request_slots is not None
    assert prefill_meta_s3.request_slots[:live_len].tolist() == [3] * live_len
    assert prefill_meta_s3.request_slots[live_len:].tolist() == [-1] * (tok_cap - live_len)

    mask_s3 = compute_untrusted_token_mask(spans, prefill_meta_s3.request_slots, prefill_meta_s3.positions)
    expected_s3 = [1 if 20 <= pos < 30 else 0 for pos in range(live_len)] + [0] * (tok_cap - live_len)
    assert mask_s3.tolist() == expected_s3
    # Specifically verify slot 0's [5, 15) spans did NOT leak onto slot 3.
    assert mask_s3[5:15].sum().item() == 0
    assert mask_s3[20:30].sum().item() == 10

    # Core parameters (lora_slots / span_lora_slots / steer_profiles / router_profiles)
    # MUST still index by SUBMISSION_ROW (meta.requests == 0), NOT REQUEST_ROW (3)!
    span_lora_slots_in = torch.full((req_cap,), -1.0, dtype=torch.float32)
    span_lora_scales_in = torch.zeros((req_cap,), dtype=torch.float32)
    span_lora_slots_in[0] = 6.0  # submission row 0
    span_lora_scales_in[0] = 0.75
    span_lora_slots_in[3] = 2.0  # different value at index 3 to prove submission-row indexing
    span_lora_scales_in[3] = 0.25
    sp_slots, sp_scales = gather_token_span_lora_params(
        span_lora_slots_in,
        span_lora_scales_in,
        prefill_meta_s3.requests,
        prefill_meta_s3.positions,
        spans,
        untrusted_mask=mask_s3,
    )
    assert sp_slots[20:30].tolist() == [6] * 10
    assert sp_scales[20:30].tolist() == pytest.approx([0.75] * 10)
    assert sp_slots[:20].tolist() == [-1] * 20
    assert sp_slots[30:].tolist() == [-1] * 10

    # 2. Clean slot 1 (untrusted_spans=[]) while slot 0 holds active spans [(5, 15)]:
    prefill_meta_s1 = Metadata.pack(
        starts=torch.tensor([0], dtype=torch.int64),
        lengths=torch.tensor([32], dtype=torch.int32),
        state_rows=torch.tensor([2], dtype=torch.int64),
        pages=torch.zeros((1, 2), dtype=torch.int32),
        tokens=torch.arange(32, dtype=torch.int64).view(1, 32),
        live_rows=torch.tensor([1], dtype=torch.int32),
        token_capacity=tok_cap,
        sample_count=1,
        max_query_tokens=tok_cap,
        row_slot_ids=torch.tensor([1], dtype=torch.int32),
    )
    assert prefill_meta_s1.requests.tolist() == [0] * tok_cap
    assert prefill_meta_s1.request_slots[:32].tolist() == [1] * 32
    assert prefill_meta_s1.request_slots[32:].tolist() == [-1] * (tok_cap - 32)
    mask_s1 = compute_untrusted_token_mask(spans, prefill_meta_s1.request_slots, prefill_meta_s1.positions)
    assert mask_s1.tolist() == [0] * tok_cap

    # Also verify _apply_post_layer_hooks uses metadata.request_slots and preserves 0-ULP on clean slot 1!
    steer = DynamicSteeringBuffers.allocate("cpu", num_layers=2, hidden_size=32, num_profiles=4, request_capacity=req_cap)
    steer.steer_profiles[0] = 0.0  # submission row 0 uses profile 0
    _write_add_vector(steer, 0, torch.ones((4, 32), dtype=torch.float32) * 0.5, mode="plain", untrusted_only=True, profile=0)
    res_s1 = _inject_bf16_sentinels(torch.randn((tok_cap, 4, 32), dtype=torch.bfloat16))
    res_s1_bits = _bf16_bits(res_s1).clone()
    _apply_post_layer_hooks(res_s1, layer_idx=0, dynamic_steering=steer, metadata=prefill_meta_s1, untrusted_spans=spans)
    assert torch.equal(_bf16_bits(res_s1), res_s1_bits)

    res_s3 = torch.zeros((tok_cap, 4, 32), dtype=torch.bfloat16)
    _apply_post_layer_hooks(res_s3, layer_idx=0, dynamic_steering=steer, metadata=prefill_meta_s3, untrusted_spans=spans)
    assert float(res_s3[5:15].abs().max().item()) == 0.0
    assert float(res_s3[20:30].abs().min().item()) > 0.4
    assert float(res_s3[30:].abs().max().item()) == 0.0

    # 3. Multi-row batch with row_slot_ids=[2, 0] (requests=[0, 0, 1, 1, pad, pad]):
    spans.set_row_spans(2, [(10, 12)])
    spans.set_row_spans(0, [(100, 102)])
    multi_meta = Metadata.pack(
        starts=torch.tensor([9, 99], dtype=torch.int64),
        lengths=torch.tensor([3, 3], dtype=torch.int32),
        state_rows=torch.tensor([3, 1], dtype=torch.int64),
        pages=torch.zeros((2, 2), dtype=torch.int32),
        tokens=torch.arange(6, dtype=torch.int64).view(2, 3),
        live_rows=torch.tensor([2], dtype=torch.int32),
        token_capacity=8,
        sample_count=6,
        max_query_tokens=3,
        row_slot_ids=torch.tensor([2, 0], dtype=torch.int32),
    )
    assert multi_meta.requests[:6].tolist() == [0, 0, 0, 1, 1, 1]
    assert multi_meta.request_slots.tolist() == [2, 2, 2, 0, 0, 0, -1, -1]
    assert multi_meta.positions.tolist() == [9, 10, 11, 99, 100, 101, -1, -1]
    multi_mask = compute_untrusted_token_mask(spans, multi_meta.request_slots, multi_meta.positions)
    # Row 0 (slot 2): pos 9->0, 10->1, 11->1; Row 1 (slot 0): pos 99->0, 100->1, 101->1; pad->0
    assert multi_mask.tolist() == [0, 1, 1, 0, 1, 1, 0, 0]

    # Swap starts so row 0 has pos [100, 101] (slot 0's span, NOT slot 2's) and row 1 has [10, 11] (slot 2's, NOT slot 0's):
    cross_meta = Metadata.pack(
        starts=torch.tensor([100, 10], dtype=torch.int64),
        lengths=torch.tensor([2, 2], dtype=torch.int32),
        state_rows=torch.tensor([3, 1], dtype=torch.int64),
        pages=torch.zeros((2, 2), dtype=torch.int32),
        tokens=torch.arange(4, dtype=torch.int64).view(2, 2),
        live_rows=torch.tensor([2], dtype=torch.int32),
        token_capacity=6,
        sample_count=4,
        max_query_tokens=2,
        row_slot_ids=torch.tensor([2, 0], dtype=torch.int32),
    )
    assert cross_meta.request_slots.tolist() == [2, 2, 0, 0, -1, -1]
    assert compute_untrusted_token_mask(spans, cross_meta.request_slots, cross_meta.positions).tolist() == [0] * 6

    # 4. PreparedDecoderSuffix slicing preserves request_slots (and masks padded suffix rows to -1):
    suffix_packer = PreparedDecoderSuffix(prefill_meta_s3, window=16)
    suffix = suffix_packer.begin(prefill_meta_s3)
    assert suffix.metadata.request_slots is not None
    # prefill_meta_s3 has 35 live tokens at positions 0..34; suffix window=16 retains positions 19..34.
    assert suffix.metadata.positions.tolist() == list(range(19, 35))
    assert suffix.metadata.request_slots.tolist() == [3] * 16
    suffix_mask = compute_untrusted_token_mask(spans, suffix.metadata.request_slots, suffix.metadata.positions)
    assert suffix_mask.tolist() == [1 if 20 <= pos < 30 else 0 for pos in range(19, 35)]

    # Truncated short chunk (< window): padded suffix tokens map to request_slots == -1.
    short_meta = Metadata.pack(
        starts=torch.tensor([0], dtype=torch.int64),
        lengths=torch.tensor([6], dtype=torch.int32),
        state_rows=torch.tensor([1], dtype=torch.int64),
        pages=torch.zeros((1, 2), dtype=torch.int32),
        tokens=torch.arange(6, dtype=torch.int64).view(1, 6),
        live_rows=torch.tensor([1], dtype=torch.int32),
        token_capacity=tok_cap,
        sample_count=1,
        max_query_tokens=tok_cap,
        row_slot_ids=torch.tensor([3], dtype=torch.int32),
    )
    short_suffix = suffix_packer.begin(short_meta)
    assert short_suffix.metadata.request_slots[:6].tolist() == [3] * 6
    assert short_suffix.metadata.request_slots[6:].tolist() == [-1] * 10

    # 5. combine_mixed_metadata propagates request_slots across prompt + decode roles:
    prompt_m = Metadata.pack(
        starts=torch.tensor([20], dtype=torch.int64),
        lengths=torch.tensor([3], dtype=torch.int32),
        state_rows=torch.tensor([4], dtype=torch.int64),
        pages=torch.zeros((1, 2), dtype=torch.int32),
        tokens=torch.arange(3, dtype=torch.int64).view(1, 3),
        live_rows=torch.tensor([1], dtype=torch.int32),
        token_capacity=4,
        sample_count=1,
        max_query_tokens=4,
        row_slot_ids=torch.tensor([3], dtype=torch.int32),
    )
    decode_m = Metadata.pack(
        starts=torch.tensor([10, 0, 100], dtype=torch.int64),
        lengths=torch.tensor([1, 0, 1], dtype=torch.int32),
        state_rows=torch.tensor([3, 0, 1], dtype=torch.int64),
        pages=torch.zeros((3, 2), dtype=torch.int32),
        tokens=torch.arange(3, dtype=torch.int64).view(3, 1),
        live_rows=torch.tensor([3], dtype=torch.int32),
        token_capacity=3,
        sample_count=3,
        max_query_tokens=1,
        row_slot_ids=torch.tensor([2, -1, 0], dtype=torch.int32),
    )
    mixed_m, _ = combine_mixed_metadata(
        prompt_m,
        decode_m,
        prompt_row=torch.tensor(1, dtype=torch.int64),
        tokens=6,
        width=1,
        live_rows=torch.tensor([3], dtype=torch.int32),
    )
    assert mixed_m.request_slots.tolist() == [2, 3, 3, 3, 0, -1]
    assert mixed_m.positions.tolist() == [10, 20, 21, 22, 100, -1]
    assert compute_untrusted_token_mask(spans, mixed_m.request_slots, mixed_m.positions).tolist() == [1, 1, 1, 1, 1, 0]

    # 6. Metadata.allocate(request_slots=True) + Metadata.set(row_slot_ids=...):
    alloc_m = Metadata.allocate(6, 2, 2, "cpu", samples=4, max_query_tokens=2, request_slots=True)
    alloc_m.set(
        torch.tensor([10, 100], dtype=torch.int64),
        torch.tensor([2, 2], dtype=torch.int32),
        torch.tensor([3, 1], dtype=torch.int64),
        torch.zeros((2, 2), dtype=torch.int32),
        torch.arange(4, dtype=torch.int64).view(2, 2),
        torch.tensor([2], dtype=torch.int32),
        row_slot_ids=torch.tensor([2, 0], dtype=torch.int32),
    )
    assert alloc_m.request_slots.tolist() == [2, 2, 0, 0, -1, -1]

    # 7. Fused Triton pack kernels emit exact RequestSlotsOut under TRITON_INTERPRET=1:
    if os.environ.get("TRITON_INTERPRET") == "1":
        # (a) _paged_batch_begin_decode_meta_kernel
        b_rows, b_toks, b_cap = 3, 4, 8
        act_t = torch.tensor([1, 0, 1], dtype=torch.int32)
        rs_t = torch.tensor([5, -1, 2], dtype=torch.int32)
        rsr_t = torch.arange(b_cap * 2, dtype=torch.int64).view(b_cap, 2)
        pend_t = torch.tensor([11, 22, 33], dtype=torch.int64)
        pos_in = torch.tensor([10, 0, 20], dtype=torch.int64)
        live_r = torch.tensor([3], dtype=torch.int32)
        tids_o = torch.empty((b_toks,), dtype=torch.int64)
        sidx_o = torch.empty((b_rows,), dtype=torch.int64)
        qsl_o = torch.empty((b_rows + 1,), dtype=torch.int32)
        sr_o = torch.empty((b_rows,), dtype=torch.int64)
        len_o = torch.empty((b_rows,), dtype=torch.int32)
        req_o = torch.empty((b_toks,), dtype=torch.int64)
        pos_o = torch.empty((b_toks,), dtype=torch.int64)
        rslot_o = torch.full((b_toks,), 999, dtype=torch.int64)
        lc_o = torch.empty((2,), dtype=torch.int32)
        safe_o = torch.empty((b_rows,), dtype=torch.int64)
        _paged_batch_begin_decode_meta_kernel[(1,)](
            act_t, rs_t, rsr_t, pend_t, pos_in, live_r, pos_in,
            tids_o, sidx_o, qsl_o, sr_o, len_o, req_o, pos_o, rslot_o, lc_o, pos_o, safe_o,
            rsr_t.stride(0), ROWS=b_rows, TOKENS=b_toks, CAP=b_cap, BLOCK_R=16, BLOCK_T=16, HAS_STEERING=False,
        )
        assert rslot_o.tolist() == [5, 2, -1, -1]
        assert pos_o.tolist() == [10, 20, -1, -1]

        # (b) _metadata_pack_kernel with HAS_REQUEST_SLOTS=True
        starts_k = torch.tensor([10, 100], dtype=torch.int64)
        lens_k = torch.tensor([2, 1], dtype=torch.int32)
        st_k = torch.tensor([3, 1], dtype=torch.int64)
        toks_k = torch.arange(4, dtype=torch.int64).view(2, 2)
        rslots_k = torch.tensor([7, 4], dtype=torch.int32)
        rslot_out_k = torch.full((5,), 999, dtype=torch.int64)
        req_out_k = torch.empty((5,), dtype=torch.int64)
        pos_out_k = torch.empty((5,), dtype=torch.int64)
        _metadata_pack_kernel[(1,)](
            starts_k, lens_k, st_k, toks_k, torch.tensor([2], dtype=torch.int32),
            starts_k, starts_k,
            torch.empty((5,), dtype=torch.int64), torch.empty((4,), dtype=torch.int64),
            torch.empty((3,), dtype=torch.int32), torch.empty((2,), dtype=torch.int64),
            torch.empty((2,), dtype=torch.int64), torch.empty((2,), dtype=torch.int32),
            req_out_k, pos_out_k, torch.empty((2,), dtype=torch.int32), pos_out_k, pos_out_k,
            ROWS=2, WIDTH=2, TOKENS=5, SAMPLE_COLS=2, BLOCK_R=16, BLOCK_T=16,
            HAS_ROTARY=False, HAS_STEERING=False,
            RowSlotIds=rslots_k, RequestSlotsOut=rslot_out_k, HAS_REQUEST_SLOTS=True,
        )
        assert rslot_out_k.tolist() == [7, 7, 4, -1, -1]

        # (c) _verify_metadata_pack_kernel
        rslot_v = torch.full((5,), 999, dtype=torch.int64)
        _verify_metadata_pack_kernel[(1,)](
            starts_k, rslots_k, torch.tensor([1, 1], dtype=torch.int32),
            torch.tensor([1, 1], dtype=torch.int32), lens_k, rsr_t, toks_k,
            torch.tensor([2], dtype=torch.int32), starts_k, starts_k,
            torch.empty((2,), dtype=torch.int64), torch.empty((5,), dtype=torch.int64),
            torch.empty((4,), dtype=torch.int64), torch.empty((3,), dtype=torch.int32),
            torch.empty((2,), dtype=torch.int64), torch.empty((2,), dtype=torch.int64),
            torch.empty((2,), dtype=torch.int32), torch.empty((5,), dtype=torch.int64),
            torch.empty((5,), dtype=torch.int64), rslot_v, torch.empty((2,), dtype=torch.int32),
            pos_out_k, pos_out_k, rsr_t.stride(0),
            ROWS=2, CAPACITY=b_cap, WIDTH=2, TOKENS=5, SAMPLE_COLS=2, BLOCK_R=16, BLOCK_T=16,
            HAS_PROPOSAL_VALID=True, HAS_ROTARY=False, HAS_STEERING=False,
        )
        assert rslot_v.tolist() == [7, 7, 4, -1, -1]

    # 8. Backward compatibility: synthetic Metadata with request_slots=None falls back to requests.
    synth_meta = SimpleNamespace(
        requests=torch.tensor([0, 0], dtype=torch.int64),
        positions=torch.tensor([100, 5], dtype=torch.int64),
    )
    res_synth = torch.zeros((2, 4, 32), dtype=torch.bfloat16)
    _apply_post_layer_hooks(res_synth, layer_idx=0, dynamic_steering=steer, metadata=synth_meta, untrusted_spans=spans)
    assert float(res_synth[0].abs().min().item()) > 0.4  # slot 0 has span [100, 102)
    assert float(res_synth[1].abs().max().item()) == 0.0

    # Direct gather_token_request_slots handles negative/OOB requests and negative positions safely.
    assert gather_token_request_slots(
        torch.tensor([4, 2], dtype=torch.int32),
        torch.tensor([-1, 0, 1, 2, 0], dtype=torch.int64),
        torch.tensor([5, 5, 5, 5, -1], dtype=torch.int64),
    ).tolist() == [-1, 4, 2, -1, -1]


def test_p0_2_decoder_boundary_no_rank_int_offsets_and_multirank_indexing():
    """[P0-2] PreparedDecoderBoundary has zero rank-dependent Python int offsets across ranks (DMA & RoCE)."""
    # Source-level invariant: deleted _shard_offset_{a,b,roce}_int must not exist on PreparedDecoderBoundary,
    # and __init__ accepts persistent device index tensors shard_rows_a / shard_rows_b / shard_rows.
    boundary_src = inspect.getsource(PreparedDecoderBoundary)
    assert "_shard_offset_a_int" not in boundary_src
    assert "_shard_offset_b_int" not in boundary_src
    assert "_shard_offset_roce_int" not in boundary_src
    init_params = set(inspect.signature(PreparedDecoderBoundary.__init__).parameters)
    assert {"shard_rows_a", "shard_rows_b", "shard_rows"}.issubset(init_params)

    world_size = 4
    tokens = 16
    H = 32
    req_cap = 8
    gen = torch.Generator().manual_seed(20261223)

    spans = UntrustedSpansBuffers.allocate(req_cap, "cpu")
    spans.set_row_spans(3, [(2, 7), (10, 14)])
    steer = DynamicSteeringBuffers.allocate("cpu", num_layers=4, hidden_size=H, num_profiles=4, request_capacity=req_cap)
    steer.steer_profiles[0] = 2.0  # submission row 0 -> profile 2
    v_add = torch.randn((4, H), generator=gen, dtype=torch.float32) * 0.25
    _write_add_vector(steer, 0, v_add, mode="plain", untrusted_only=True, profile=2)

    meta = Metadata.pack(
        starts=torch.tensor([0], dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        state_rows=torch.tensor([1], dtype=torch.int64),
        pages=torch.zeros((1, 2), dtype=torch.int32),
        tokens=torch.arange(tokens, dtype=torch.int64).view(1, tokens),
        live_rows=torch.tensor([1], dtype=torch.int32),
        token_capacity=tokens,
        sample_count=1,
        max_query_tokens=tokens,
        row_slot_ids=torch.tensor([3], dtype=torch.int32),
    )
    full_untr = compute_untrusted_token_mask(spans, meta.request_slots, meta.positions)
    full_prof = gather_token_profile_ids(steer.steer_profiles, meta.requests, meta.positions >= 0)

    full_res = torch.randn((tokens, 4, H), generator=gen, dtype=torch.bfloat16) * 0.5
    # Place -0.0 / NaN sentinels on trusted tokens (outside [2,7) and [10,14)) to confirm 0-ULP!
    for t in range(tokens):
        if int(full_untr[t].item()) == 0:
            full_res[t] = _inject_bf16_sentinels(full_res[t])

    expected_full = full_res.clone()
    apply_dynamic_steering(
        expected_full, steer, layer_idx=0, token_profiles=full_prof, untrusted_mask=full_untr
    )

    def _build_boundary_stub(mode: str, rank: int):
        b = object.__new__(PreparedDecoderBoundary)
        b.packing = None
        b.suffix_tokens = 0
        b.row_shard_dma = mode == "dma"
        b.row_shard_roce = mode == "roce"
        b.deferred_mlp_reduce = None
        b.shard_csa1 = False
        b.world_size = world_size
        b.is_asym_row_shard = False
        b.indexer = None
        captured_norm: list[torch.Tensor] = []

        raw_post = lambda src, r, p_, c_, out=None: r.clone()
        inner_hc = lambda r, pre_mix=None, pre_out=None, **kw: (
            r,
            torch.zeros((r.shape[0], 4), dtype=torch.float32),
            torch.zeros((r.shape[0], 4, 4), dtype=torch.float32),
            r.clone(),
        )
        b.mhc = _SteeredCarryMHC(raw_post, inner_hc, steer, 0, untrusted_spans=spans)

        class _CaptureGlobalKV:
            ratio = 1

            def __call__(self, norm, *a, **kw):
                captured_norm.append(norm.clone())

        b.global_kv = _CaptureGlobalKV()
        if mode == "roce":
            s = tokens // world_size
            b.shard_tokens = s
            s0 = rank * s
            b.shard_rows = torch.arange(s0, s0 + s, dtype=torch.int64)
            b.shard_rows_a = b.shard_rows_b = None
        else:
            h = tokens // 2
            s = h // world_size
            b.half_tokens = h
            b.shard_tokens = s
            s0 = rank * s
            b.shard_rows_a = torch.arange(s0, s0 + s, dtype=torch.int64)
            b.shard_rows_b = torch.arange(h + s0, h + s0 + s, dtype=torch.int64)
            b.shard_rows = None
            b.norm_gather_0 = lambda x: x
            b.norm_gather_1 = lambda x, dependencies=(): x
        return b, captured_norm

    dummy_indices = SimpleNamespace(angles=None, compressed=lambda _r: None)

    for mode in ("roce", "dma"):
        b0, cap0 = _build_boundary_stub(mode, rank=0)
        b1, cap1 = _build_boundary_stub(mode, rank=1)

        # Every plain Python int attribute MUST be rank-invariant (identical on rank 0 and rank 1).
        int_attrs_0 = {k: v for k, v in b0.__dict__.items() if type(v) is int}
        int_attrs_1 = {k: v for k, v in b1.__dict__.items() if type(v) is int}
        assert int_attrs_0 == int_attrs_1
        for forbidden in ("_shard_offset_a_int", "_shard_offset_b_int", "_shard_offset_roce_int"):
            assert not hasattr(b0, forbidden)
            assert not hasattr(b1, forbidden)

        if mode == "roce":
            assert b0.shard_rows.shape == b1.shard_rows.shape == (tokens // world_size,)
            assert b0.shard_rows.tolist() == [0, 1, 2, 3]
            assert b1.shard_rows.tolist() == [4, 5, 6, 7]
        else:
            assert b0.shard_rows_a.shape == b1.shard_rows_a.shape == (tokens // (2 * world_size),)
            assert b0.shard_rows_b.shape == b1.shard_rows_b.shape == (tokens // (2 * world_size),)
            assert b0.shard_rows_a.tolist() == [0, 1] and b0.shard_rows_b.tolist() == [8, 9]
            assert b1.shard_rows_a.tolist() == [2, 3] and b1.shard_rows_b.tolist() == [10, 11]

        # Test BOTH pre-gathered (steer_token_profiles/untrusted_mask provided) AND fallback (None) paths!
        for pass_pregathered in (True, False):
            kw = (
                {"steer_token_profiles": full_prof, "untrusted_mask": full_untr}
                if pass_pregathered
                else {}
            )
            for b_rank, cap in ((b0, cap0), (b1, cap1)):
                cap.clear()
                if mode == "roce":
                    rows_idx = b_rank.shard_rows
                    sh_res = full_res.index_select(0, rows_idx)
                    inc = (torch.zeros((sh_res.shape[0], H)), sh_res, None, None)
                    pm = torch.zeros((sh_res.shape[0], 4), dtype=torch.float32)
                    b_rank(inc, pm, meta, dummy_indices, **kw)
                    assert len(cap) == 1
                    ref_slice = expected_full.index_select(0, rows_idx)
                    assert torch.equal(_bf16_bits(cap[0]), _bf16_bits(ref_slice))
                else:
                    sh_a = full_res.index_select(0, b_rank.shard_rows_a)
                    sh_b = full_res.index_select(0, b_rank.shard_rows_b)
                    inc = (
                        torch.zeros((sh_a.shape[0], H)), sh_a, None, None,
                        torch.zeros((sh_b.shape[0], H)), sh_b, None, None,
                    )
                    pm = (
                        torch.zeros((sh_a.shape[0], 4), dtype=torch.float32),
                        torch.zeros((sh_b.shape[0], 4), dtype=torch.float32),
                    )
                    b_rank(inc, pm, meta, dummy_indices, **kw)
                    assert len(cap) == 1
                    ref_a = expected_full.index_select(0, b_rank.shard_rows_a)
                    ref_b = expected_full.index_select(0, b_rank.shard_rows_b)
                    ref_cat = torch.cat((ref_a, ref_b), dim=0)
                    assert torch.equal(_bf16_bits(cap[0]), _bf16_bits(ref_cat))


def test_p1_3a_fused_dual_lora_launch_efficiency_nan_scratch_safety_and_parity(monkeypatch):
    """[P1-3a] Zero _resolve_span_gate calls, zero CUDA memsets, zero extra idle launches, and NaN-poison scratch safety."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    dims = _small_lora_dims()
    cfg = LoraOverlayConfig(slots=8, max_rank=16, layer_start=0, layer_end=0)
    full_q_out = dims["num_heads"] * dims["head_dim"]
    full_o_mid = dims["o_groups"] * dims["o_lora_rank"]

    # --- Part A: Prove 0 _resolve_span_gate calls, 0 torch.zeros memsets, and +0 extra Triton launches on CUDA ---
    resolve_calls = 0

    def _forbid_resolve(*args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        raise AssertionError("_resolve_span_gate must not be called in hot LoRA projections")

    monkeypatch.setattr(lora_overlay_mod, "_resolve_span_gate", _forbid_resolve)

    launches: list[tuple[str, tuple]] = []

    class _FakeWrappedKernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launches.append((self.fn.__name__, grid))
            return _launch

    monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _FakeWrappedKernel(fn))

    real_zeros = torch.zeros
    zero_calls: list[tuple] = []

    def _spy_zeros(*args, **kwargs):
        zero_calls.append((args, kwargs))
        return real_zeros(*args, **kwargs)

    with FakeTensorMode():
        f_bufs = LoraOverlayBuffers.allocate(cfg, "cuda", rank=0, world_size=1, request_capacity=8, **dims)
        rows = 6
        f_x = torch.empty((rows, dims["hidden_size"]), dtype=torch.bfloat16, device="cuda")
        f_qlow = torch.empty((rows, dims["q_lora_rank"]), dtype=torch.bfloat16, device="cuda")
        f_q = torch.empty((rows, dims["num_heads"], dims["head_dim"]), dtype=torch.bfloat16, device="cuda")
        f_angles = torch.empty((rows, 64), dtype=torch.float32, device="cuda")
        f_qkv = torch.empty((rows, dims["q_lora_rank"] + dims["kv_dim"]), dtype=torch.bfloat16, device="cuda")
        f_gu = torch.empty((rows, 2 * dims["shared_intermediate"]), dtype=torch.bfloat16, device="cuda")
        f_out = torch.empty((rows, dims["hidden_size"]), dtype=torch.bfloat16, device="cuda")
        f_att = torch.empty((rows, dims["num_heads"], dims["head_dim"]), dtype=torch.bfloat16, device="cuda")
        f_xq_wo = torch.empty((rows, full_q_out), dtype=torch.float8_e4m3fn, device="cuda")
        f_xsc_wo = torch.empty((1, rows, full_q_out // 32), dtype=torch.uint8, device="cuda")
        f_mid = torch.empty((rows, full_o_mid), dtype=torch.bfloat16, device="cuda")
        f_wb = SimpleNamespace(
            values=torch.empty((dims["hidden_size"], full_o_mid), dtype=torch.float8_e4m3fn, device="cuda"),
            scale_rows=torch.empty((dims["hidden_size"], full_o_mid // 32), dtype=torch.uint8, device="cuda"),
            scale_mma=None,
        )
        f_req_s = torch.empty((rows,), dtype=torch.int32, device="cuda")
        f_req_c = torch.empty((rows,), dtype=torch.float32, device="cuda")
        f_sp_s = torch.empty((rows,), dtype=torch.int32, device="cuda")
        f_sp_c = torch.empty((rows,), dtype=torch.float32, device="cuda")
        f_gate = torch.empty((1,), dtype=torch.int32, device="cuda")
        f_pre_h1 = torch.empty((rows, cfg.max_rank), dtype=torch.float32, device="cuda")
        f_pre_h2 = torch.empty((rows, cfg.max_rank), dtype=torch.float32, device="cuda")

        monkeypatch.setattr(torch, "zeros", _spy_zeros)

        def _count(fn):
            launches.clear()
            zero_calls.clear()
            fn()
            return len(launches), len(zero_calls)

        # Single-slot vs Dual-slot MUST have IDENTICAL Triton launch counts and ZERO torch.zeros calls!
        c1, z1 = _count(lambda: apply_lora_linear(f_out, f_x, f_bufs, 0, PROJ_SHARED_W2, f_req_s, f_req_c))
        c2, z2 = _count(lambda: apply_lora_linear(
            f_out, f_x, f_bufs, 0, PROJ_SHARED_W2, f_req_s, f_req_c,
            span_token_slots=f_sp_s, span_token_scales=f_sp_c, span_active_flag=f_gate,
        ))
        assert c1 == c2 == 2 and z1 == z2 == 0

        c1, z1 = _count(lambda: apply_lora_qkv_a(f_qkv, f_x, f_bufs, 0, f_req_s, f_req_c))
        c2, z2 = _count(lambda: apply_lora_qkv_a(
            f_qkv, f_x, f_bufs, 0, f_req_s, f_req_c,
            span_token_slots=f_sp_s, span_token_scales=f_sp_c, span_active_flag=f_gate,
        ))
        assert c1 == c2 == 2 and z1 == z2 == 0

        c1, z1 = _count(lambda: apply_lora_shared_w13(f_gu, f_x, f_bufs, 0, f_req_s, f_req_c))
        c2, z2 = _count(lambda: apply_lora_shared_w13(
            f_gu, f_x, f_bufs, 0, f_req_s, f_req_c,
            span_token_slots=f_sp_s, span_token_scales=f_sp_c, span_active_flag=f_gate,
        ))
        assert c1 == c2 == 2 and z1 == z2 == 0

        c1, z1 = _count(lambda: apply_lora_q_b(
            f_q, f_qlow, f_bufs, 0, f_req_s, f_req_c, fused_rope=True, layer_angles=f_angles
        ))
        c2, z2 = _count(lambda: apply_lora_q_b(
            f_q, f_qlow, f_bufs, 0, f_req_s, f_req_c, fused_rope=True, layer_angles=f_angles,
            span_token_slots=f_sp_s, span_token_scales=f_sp_c, span_active_flag=f_gate,
        ))
        assert c1 == c2 == 2 and z1 == z2 == 0

        c1, z1 = _count(lambda: apply_lora_swiglu_down(f_out, f_gu, f_bufs, 0, f_req_s, f_req_c))
        c2, z2 = _count(lambda: apply_lora_swiglu_down(
            f_out, f_gu, f_bufs, 0, f_req_s, f_req_c,
            span_token_slots=f_sp_s, span_token_scales=f_sp_c, span_active_flag=f_gate,
        ))
        assert c1 == c2 == 2 and z1 == z2 == 0

        # compute_lora_wo_a_mxfp8_hidden & _pair: 1 launch, 0 torch.zeros memsets!
        c1, z1 = _count(lambda: compute_lora_wo_a_mxfp8_hidden(f_xq_wo, f_xsc_wo, None, f_bufs, 0, f_req_s, f_req_c))
        c2, z2 = _count(lambda: compute_lora_wo_a_mxfp8_hidden_pair(
            f_xq_wo, f_xsc_wo, None, f_bufs, 0, f_req_s, f_req_c, f_sp_s, f_sp_c, span_active_flag=f_gate
        ))
        assert c1 == c2 == 1 and z1 == z2 == 0

        # apply_lora_wo_ab (precomputed h_a): 4 launches single == 4 launches dual, 0 torch.zeros!
        c1, z1 = _count(lambda: apply_lora_wo_ab(
            f_out, None, f_bufs, 0, f_req_s, f_req_c, mid_bf16=f_mid, wo_b_weight=f_wb,
            precomputed_wo_a_h=f_pre_h1,
        ))
        c2, z2 = _count(lambda: apply_lora_wo_ab(
            f_out, None, f_bufs, 0, f_req_s, f_req_c, mid_bf16=f_mid, wo_b_weight=f_wb,
            precomputed_wo_a_h=f_pre_h1,
            span_token_slots=f_sp_s, span_token_scales=f_sp_c, span_active_flag=f_gate,
            precomputed_span_wo_a_h=f_pre_h2,
        ))
        assert c1 == c2 == 4 and z1 == z2 == 0

        # apply_lora_wo_ab (non-precomputed BF16 attended): 5 launches single == 5 launches dual, 0 torch.zeros!
        c1, z1 = _count(lambda: apply_lora_wo_ab(
            f_out, f_att, f_bufs, 0, f_req_s, f_req_c, layer_angles=f_angles, mid_bf16=f_mid, wo_b_weight=f_wb,
        ))
        c2, z2 = _count(lambda: apply_lora_wo_ab(
            f_out, f_att, f_bufs, 0, f_req_s, f_req_c, layer_angles=f_angles, mid_bf16=f_mid, wo_b_weight=f_wb,
            span_token_slots=f_sp_s, span_token_scales=f_sp_c, span_active_flag=f_gate,
        ))
        assert c1 == c2 == 5 and z1 == z2 == 0

        # apply_lora_wo_ab (non-precomputed MXFP8 attended): 5 launches single == 5 launches dual, 0 torch.zeros!
        c1, z1 = _count(lambda: apply_lora_wo_ab(
            f_out, None, f_bufs, 0, f_req_s, f_req_c, mid_bf16=f_mid, wo_b_weight=f_wb,
            attended_mxfp8=(f_xq_wo, f_xsc_wo, None),
        ))
        c2, z2 = _count(lambda: apply_lora_wo_ab(
            f_out, None, f_bufs, 0, f_req_s, f_req_c, mid_bf16=f_mid, wo_b_weight=f_wb,
            attended_mxfp8=(f_xq_wo, f_xsc_wo, None),
            span_token_slots=f_sp_s, span_token_scales=f_sp_c, span_active_flag=f_gate,
        ))
        assert c1 == c2 == 5 and z1 == z2 == 0

    monkeypatch.setattr(torch, "zeros", real_zeros)
    assert resolve_calls == 0

    # --- Part B: Direct TRITON_INTERPRET=1 verification with NaN-poisoned scratch buffers ---
    if os.environ.get("TRITON_INTERPRET") != "1":
        return

    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=8, **dims)
    gen = torch.Generator().manual_seed(20261224)
    r_req, alpha_req = 6, 12.0
    r_span, alpha_span = 4, 8.0

    def _build_sd(r: int):
        sd = {}
        for suffix, in_d, out_d in (
            ("attn.linears.wq_a", dims["hidden_size"], dims["q_lora_rank"]),
            ("attn.linears.wkv", dims["hidden_size"], dims["kv_dim"]),
            ("attn.linears.wq_b", dims["q_lora_rank"], full_q_out),
            ("attn.linears.wo_a", full_q_out, full_o_mid),
            ("attn.linears.wo_b", full_o_mid, dims["hidden_size"]),
            ("ffn.shared_experts.w1", dims["hidden_size"], dims["shared_intermediate"]),
            ("ffn.shared_experts.w3", dims["hidden_size"], dims["shared_intermediate"]),
            ("ffn.shared_experts.w2", dims["shared_intermediate"], dims["hidden_size"]),
        ):
            a, b = _make_peft_pair(in_d, out_d, r, gen, scale=0.05)
            sd[f"layers.0.{suffix}.lora_A.weight"] = a
            sd[f"layers.0.{suffix}.lora_B.weight"] = b
        return sd

    load_peft_lora_into_slot(bufs, 1, _build_sd(r_req), {"r": r_req, "lora_alpha": alpha_req})
    load_peft_lora_into_slot(bufs, 5, _build_sd(r_span), {"r": r_span, "lora_alpha": alpha_span})

    # 5 tokens:
    # t=0: primary only (slot 1, span -1)
    # t=1: BOTH primary (slot 1) + span (slot 5) simultaneously!
    # t=2: span only (primary -1, span 5)
    # t=3: fully inactive (primary -1, span -1) -> sentinel 0-ULP check!
    # t=4: primary active (slot 1, scale 0.0 -> inactive) + span active (slot 5, scale -0.5)
    M = 5
    req_slots = torch.tensor([1, 1, -1, -1, 1], dtype=torch.int32)
    req_scales = torch.tensor([1.0, 0.75, 0.0, 0.0, 0.0], dtype=torch.float32)
    span_slots = torch.tensor([-1, 5, 5, -1, 5], dtype=torch.int32)
    span_scales = torch.tensor([0.0, 0.5, -0.75, 0.0, -0.5], dtype=torch.float32)

    x_in = torch.randn((M, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    q_low = torch.randn((M, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    angles = _make_split_angles(M, 64, gen)
    gu_in = torch.randn((M, 2 * dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16)
    att_in = torch.randn((M, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    mid_in = torch.randn((M, full_o_mid), generator=gen, dtype=torch.bfloat16)
    wb_bf16 = torch.randn((dims["hidden_size"], full_o_mid), generator=gen, dtype=torch.bfloat16) * 0.1
    wb_q, wb_sc = _quantize_mxfp8_rowmajor(wb_bf16)
    wb_sc_2d = wb_sc.reshape(dims["hidden_size"], -1).contiguous()
    wb_obj = SimpleNamespace(values=wb_q, scale_rows=wb_sc, scale_mma=None)
    xq_wo, xsc_wo = _quantize_mxfp8_rowmajor(att_in.reshape(M, -1))
    xsc_wo_3d = xsc_wo.contiguous()

    def _nan_f32(*shape):
        return torch.full(shape, float("nan"), dtype=torch.float32)

    def _nan_bf16(*shape):
        return torch.full(shape, float("nan"), dtype=torch.bfloat16)

    def _run_all_fused_triton(global_active_val: int, span_gate_val: int):
        bufs.lora_global_active[0] = global_active_val
        sp_gate = torch.tensor([span_gate_val], dtype=torch.int32)
        block_r = 16

        # 1. Dual linear (wq_a + wkv) with NaN-poisoned h0, h1, h0_s, h1_s
        qkv_base = torch.randn((M, dims["q_lora_rank"] + dims["kv_dim"]), generator=gen, dtype=torch.bfloat16)
        qkv_base[3] = _inject_bf16_sentinels(qkv_base[3])
        if global_active_val == 0:
            qkv_base = _inject_bf16_sentinels(qkv_base)
        qkv_tri = qkv_base.clone()
        h0, h1, h0s, h1s = _nan_f32(M, 16), _nan_f32(M, 16), _nan_f32(M, 16), _nan_f32(M, 16)
        _lora_dual_stage1_kernel[(M,)](
            bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
            req_slots, req_scales, x_in, bufs.lora_global_active, bufs.lora_wq_a_a, bufs.lora_wkv_a, h0, h1,
            x_in.stride(0), 0,
            bufs.lora_wq_a_a.stride(0), bufs.lora_wq_a_a.stride(1), bufs.lora_wq_a_a.stride(2),
            bufs.lora_wkv_a.stride(0), bufs.lora_wkv_a.stride(1), bufs.lora_wkv_a.stride(2),
            bufs.lora_active_mask.stride(0), h0.stride(0), h1.stride(0), 0, PROJ_WQ_A, PROJ_WKV,
            NUM_SLOTS=cfg.slots, K_IN=dims["hidden_size"], BLOCK_K=128, BLOCK_R=block_r, HAS_X_SCALE=False,
            SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
            H0SPtr=h0s, H1SPtr=h1s, h0s_row_stride=h0s.stride(0), h1s_row_stride=h1s.stride(0), HAS_SPAN=True,
        )
        _lora_dual_stage2_add_kernel[(M, triton.cdiv(qkv_tri.shape[1], 64))](
            bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
            req_slots, req_scales, h0, h1, bufs.lora_wq_a_b, bufs.lora_wkv_b, qkv_tri,
            h0.stride(0), h1.stride(0),
            bufs.lora_wq_a_b.stride(0), bufs.lora_wq_a_b.stride(1), bufs.lora_wq_a_b.stride(2),
            bufs.lora_wkv_b.stride(0), bufs.lora_wkv_b.stride(1), bufs.lora_wkv_b.stride(2),
            qkv_tri.stride(0), bufs.lora_active_mask.stride(0), 0, PROJ_WQ_A, PROJ_WKV,
            NUM_SLOTS=cfg.slots, N_OUT_0=dims["q_lora_rank"], N_OUT_1=dims["kv_dim"], BLOCK_R=block_r, BLOCK_N=64,
            SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
            H0SPtr=h0s, H1SPtr=h1s, h0s_row_stride=h0s.stride(0), h1s_row_stride=h1s.stride(0), HAS_SPAN=True,
        )
        qkv_ref = qkv_base.clone()
        apply_lora_qkv_a(
            qkv_ref, x_in, bufs, 0, req_slots, req_scales,
            span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=sp_gate,
        )
        if global_active_val == 0:
            assert torch.equal(_bf16_bits(qkv_tri), _bf16_bits(qkv_base))
            assert torch.isnan(h0).all() and torch.isnan(h0s).all()
        else:
            assert torch.equal(_bf16_bits(qkv_tri[3]), _bf16_bits(qkv_base[3]))
            for row_i in (0, 1, 2, 4):
                torch.testing.assert_close(qkv_tri[row_i].float(), qkv_ref[row_i].float(), atol=2e-2, rtol=2e-2)

        # 2. wq_b with fused RoPE + NaN-poisoned h_q, h_q2
        q_base = torch.randn((M, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
        q_base[3] = _inject_bf16_sentinels(q_base[3])
        if global_active_val == 0:
            q_base = _inject_bf16_sentinels(q_base)
        q_tri = q_base.clone()
        hq, hq2 = _nan_f32(M, 16), _nan_f32(M, 16)
        _lora_stage1_kernel[(M,)](
            bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
            req_slots, req_scales, q_low, bufs.lora_global_active, bufs.lora_wq_b_a, hq,
            q_low.stride(0), 0, bufs.lora_wq_b_a.stride(0), bufs.lora_wq_b_a.stride(1), bufs.lora_wq_b_a.stride(2),
            bufs.lora_active_mask.stride(0), hq.stride(0), 0, 0, PROJ_WQ_B,
            NUM_SLOTS=cfg.slots, K_IN=dims["q_lora_rank"], BLOCK_K=128, BLOCK_R=block_r, HAS_X_SCALE=False,
            SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
            H2Ptr=hq2, h2_row_stride=hq2.stride(0), HAS_SPAN=True,
        )
        _lora_stage2_rope_add_kernel[(M, dims["num_heads"])](
            bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
            req_slots, req_scales, hq, bufs.lora_wq_b_b, angles, q_tri,
            hq.stride(0), bufs.lora_wq_b_b.stride(0), bufs.lora_wq_b_b.stride(1), bufs.lora_wq_b_b.stride(2),
            angles.stride(0), q_tri.stride(0), q_tri.stride(1), bufs.lora_active_mask.stride(0),
            0, 0, PROJ_WQ_B,
            NUM_SLOTS=cfg.slots, HEAD_DIM=dims["head_dim"], NOPE_DIM=dims["head_dim"] - 64, ROPE_DIM=64,
            SPLIT_ANGLES=True, BLOCK_R=block_r, BLOCK_NOPE=64,
            SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
            H2Ptr=hq2, h2_row_stride=hq2.stride(0), HAS_SPAN=True,
        )
        q_ref = q_base.clone()
        apply_lora_q_b(
            q_ref, q_low, bufs, 0, req_slots, req_scales, fused_rope=True, layer_angles=angles,
            span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=sp_gate,
        )
        if global_active_val == 0:
            assert torch.equal(_bf16_bits(q_tri), _bf16_bits(q_base))
            assert torch.isnan(hq).all() and torch.isnan(hq2).all()
        else:
            assert torch.equal(_bf16_bits(q_tri[3]), _bf16_bits(q_base[3]))
            for row_i in (0, 1, 2, 4):
                torch.testing.assert_close(q_tri[row_i].float(), q_ref[row_i].float(), atol=2e-2, rtol=2e-2)

        # 3. shared_w2 SwiGLU down + NaN-poisoned h_s, h_s2
        dn_base = torch.randn((M, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
        dn_base[3] = _inject_bf16_sentinels(dn_base[3])
        if global_active_val == 0:
            dn_base = _inject_bf16_sentinels(dn_base)
        dn_tri = dn_base.clone()
        hs, hs2 = _nan_f32(M, 16), _nan_f32(M, 16)
        _lora_swiglu_stage1_kernel[(M,)](
            bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
            req_slots, req_scales, gu_in, bufs.lora_shared_w2_a, hs,
            gu_in.stride(0), bufs.lora_shared_w2_a.stride(0), bufs.lora_shared_w2_a.stride(1), bufs.lora_shared_w2_a.stride(2),
            bufs.lora_active_mask.stride(0), hs.stride(0), 0, PROJ_SHARED_W2, 0.0, 1.0, 0.0,
            NUM_SLOTS=cfg.slots, WIDTH=dims["shared_intermediate"], BLOCK_K=128, BLOCK_R=block_r,
            HAS_LIMIT=False, ROUND_SILU=False, CLAMP_AFTER_SILU=False, HAS_ALPHA=False, HAS_BETA=False,
            SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
            H2Ptr=hs2, h2_row_stride=hs2.stride(0), HAS_SPAN=True,
        )
        _lora_stage2_add_kernel[(M, triton.cdiv(dims["hidden_size"], 64))](
            bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
            req_slots, req_scales, hs, bufs.lora_shared_w2_b, dn_tri,
            hs.stride(0), bufs.lora_shared_w2_b.stride(0), bufs.lora_shared_w2_b.stride(1), bufs.lora_shared_w2_b.stride(2),
            dn_tri.stride(0), bufs.lora_active_mask.stride(0), 0, 0, PROJ_SHARED_W2,
            NUM_SLOTS=cfg.slots, N_OUT=dims["hidden_size"], BLOCK_R=block_r, BLOCK_N=64,
            SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
            H2Ptr=hs2, h2_row_stride=hs2.stride(0), HAS_SPAN=True,
        )
        dn_ref = dn_base.clone()
        apply_lora_swiglu_down(
            dn_ref, gu_in, bufs, 0, req_slots, req_scales,
            span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=sp_gate,
        )
        if global_active_val == 0:
            assert torch.equal(_bf16_bits(dn_tri), _bf16_bits(dn_base))
            assert torch.isnan(hs).all() and torch.isnan(hs2).all()
        else:
            assert torch.equal(_bf16_bits(dn_tri[3]), _bf16_bits(dn_base[3]))
            for row_i in (0, 1, 2, 4):
                torch.testing.assert_close(dn_tri[row_i].float(), dn_ref[row_i].float(), atol=2e-2, rtol=2e-2)

        # 4. Composite wo_a + wo_b (both MXFP8 wo_a AND inv-RoPE wo_a paths) with ALL scratch NaN-poisoned!
        wo_base = torch.randn((M, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
        wo_base[3] = _inject_bf16_sentinels(wo_base[3])
        if global_active_val == 0:
            wo_base = _inject_bf16_sentinels(wo_base)
        for use_mxfp8_wo_a in (True, False):
            wo_tri = wo_base.clone()
            ha1, ha2 = _nan_f32(M, 16), _nan_f32(M, 16)
            dm_tot = _nan_bf16(M, full_o_mid)
            hb1, hb2 = _nan_f32(M, 16), _nan_f32(M, 16)
            if use_mxfp8_wo_a:
                _lora_wo_a_mxfp8_stage1_kernel[(M,)](
                    bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
                    req_slots, req_scales, xq_wo, xsc_wo_3d, bufs.lora_wo_a_a, ha1,
                    xq_wo.stride(0), xq_wo.stride(1), 0, xsc_wo_3d.stride(0), xsc_wo_3d.stride(1),
                    bufs.lora_wo_a_a.stride(0), bufs.lora_wo_a_a.stride(1), bufs.lora_wo_a_a.stride(2),
                    bufs.lora_active_mask.stride(0), ha1.stride(0), 0, 0,
                    NUM_SLOTS=cfg.slots, GROUPS=1, GROUP_WIDTH=full_q_out, X_M_TILES=0, X_K_TILES=0,
                    SWIZZLED_SCALE=False, BLOCK_K=128, BLOCK_R=block_r,
                    SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
                    H2Ptr=ha2, h2_row_stride=ha2.stride(0), HAS_SPAN=True,
                )
            else:
                _lora_inv_rope_stage1_kernel[(M,)](
                    bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
                    req_slots, req_scales, att_in, angles, bufs.lora_wo_a_a, ha1,
                    att_in.stride(0), att_in.stride(1), angles.stride(0),
                    bufs.lora_wo_a_a.stride(0), bufs.lora_wo_a_a.stride(1), bufs.lora_wo_a_a.stride(2),
                    bufs.lora_active_mask.stride(0), ha1.stride(0), 0, 0, PROJ_WO_A,
                    NUM_SLOTS=cfg.slots, NUM_HEADS=dims["num_heads"], HEAD_DIM=dims["head_dim"],
                    NOPE_DIM=dims["head_dim"] - 64, SPLIT_ANGLES=True, HAS_ANGLES=True,
                    BLOCK_R=block_r, BLOCK_NOPE=64,
                    SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
                    H2Ptr=ha2, h2_row_stride=ha2.stride(0), HAS_SPAN=True,
                )
            _lora_stage2_write_kernel[(M, triton.cdiv(full_o_mid, 64))](
                bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
                req_slots, req_scales, ha1, bufs.lora_wo_a_b, dm_tot,
                ha1.stride(0), bufs.lora_wo_a_b.stride(0), bufs.lora_wo_a_b.stride(1), bufs.lora_wo_a_b.stride(2),
                dm_tot.stride(0), bufs.lora_active_mask.stride(0), 0, 0, PROJ_WO_A,
                NUM_SLOTS=cfg.slots, N_OUT=full_o_mid, BLOCK_R=block_r, BLOCK_N=64,
                SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
                H2Ptr=ha2, h2_row_stride=ha2.stride(0), HAS_SPAN=True,
            )
            _lora_wob_mxfp8_delta_add_kernel[(M, triton.cdiv(dims["hidden_size"], 32))](
                bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
                req_slots, req_scales, dm_tot, wb_q, wb_sc_2d, wo_tri,
                dm_tot.stride(0), wb_q.stride(0), wb_sc_2d.stride(0), wo_tri.stride(0),
                bufs.lora_active_mask.stride(0), 0, PROJ_WO_A,
                NUM_SLOTS=cfg.slots, HIDDEN=dims["hidden_size"], MID_DIM=full_o_mid,
                K_TILES=0, SWIZZLED_SCALE=False, BLOCK_N=32, BLOCK_K=64,
                SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales, HAS_SPAN=True,
            )
            _lora_wo_b_stage1_kernel[(M,)](
                bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
                req_slots, req_scales, mid_in, bufs.lora_global_active, dm_tot, bufs.lora_wo_b_a, hb1,
                mid_in.stride(0), mid_in.stride(1), 0, 0, dm_tot.stride(0),
                bufs.lora_wo_b_a.stride(0), bufs.lora_wo_b_a.stride(1), bufs.lora_wo_b_a.stride(2),
                bufs.lora_active_mask.stride(0), hb1.stride(0), 0, 0,
                NUM_SLOTS=cfg.slots, MID_DIM=full_o_mid, GROUP_RANK=full_o_mid, MID_K_TILES=0,
                MID_MODE=0, HAS_DELTA_MID=True, BLOCK_K=128, BLOCK_R=block_r,
                SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
                H2Ptr=hb2, h2_row_stride=hb2.stride(0), HAS_SPAN=True, HAS_SPAN_WO_A=True,
            )
            _lora_stage2_add_kernel[(M, triton.cdiv(dims["hidden_size"], 64))](
                bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
                req_slots, req_scales, hb1, bufs.lora_wo_b_b, wo_tri,
                hb1.stride(0), bufs.lora_wo_b_b.stride(0), bufs.lora_wo_b_b.stride(1), bufs.lora_wo_b_b.stride(2),
                wo_tri.stride(0), bufs.lora_active_mask.stride(0), 0, 0, PROJ_WO_B,
                NUM_SLOTS=cfg.slots, N_OUT=dims["hidden_size"], BLOCK_R=block_r, BLOCK_N=64,
                SpanGatePtr=sp_gate, SpanSlotsPtr=span_slots, SpanScalesPtr=span_scales,
                H2Ptr=hb2, h2_row_stride=hb2.stride(0), HAS_SPAN=True,
            )
            wo_ref = wo_base.clone()
            if use_mxfp8_wo_a:
                apply_lora_wo_ab(
                    wo_ref, None, bufs, 0, req_slots, req_scales, mid_bf16=mid_in, wo_b_weight=wb_obj,
                    attended_mxfp8=(xq_wo, xsc_wo, None),
                    span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=sp_gate,
                )
            else:
                apply_lora_wo_ab(
                    wo_ref, att_in, bufs, 0, req_slots, req_scales, layer_angles=angles, split_angles=True,
                    mid_bf16=mid_in, wo_b_weight=wb_obj,
                    span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=sp_gate,
                )
            if global_active_val == 0:
                assert torch.equal(_bf16_bits(wo_tri), _bf16_bits(wo_base))
                assert torch.isnan(ha1).all() and torch.isnan(ha2).all()
                assert torch.isnan(dm_tot).all() and torch.isnan(hb1).all() and torch.isnan(hb2).all()
            else:
                assert torch.equal(_bf16_bits(wo_tri[3]), _bf16_bits(wo_base[3]))
                for row_i in (0, 1, 2, 4):
                    torch.testing.assert_close(wo_tri[row_i].float(), wo_ref[row_i].float(), atol=5e-2, rtol=3e-2)

    # Mode A: idle (global_active == 0) even with uncombined span_gate == 1 -> 0-ULP + zero poison reads!
    _run_all_fused_triton(0, 1)
    # Mode B: primary active, span gate off -> primary-only parity + zero poison reads!
    _run_all_fused_triton(1, 0)
    # Mode C: BOTH primary & span active simultaneously -> full parity incl. wo_ab cross-terms + zero poison reads!
    _run_all_fused_triton(1, 1)


class _PicklableInnerHC:
    def __init__(self, marker: str):
        self.marker = marker
        self.plan = "dummy-plan"
        self.dense_projection = None


def test_steered_carry_mhc_pickle_and_dunder_guard():
    """_SteeredCarryMHC.__getattr__ guards dunders & uninitialized __dict__ for AOT pickle loading."""
    import pickle
    from hyperflare_recipes.recipes.deepseek41.decoder import _ObservatoryCarryMHC

    assert _ObservatoryCarryMHC is _SteeredCarryMHC

    # Uninitialized instance (as created by pickle.__new__) must raise AttributeError, never RecursionError.
    empty = _SteeredCarryMHC.__new__(_SteeredCarryMHC)
    for dunder in ("__setstate__", "__deepcopy__", "__copy__", "__getnewargs__"):
        with pytest.raises(AttributeError):
            getattr(empty, dunder)
    with pytest.raises(AttributeError):
        _ = empty.marker

    # Round-trip pickle/unpickle succeeds cleanly and restores attribute delegation.
    carry = _SteeredCarryMHC(
        carry_post="post-stub",
        inner_hc=_PicklableInnerHC("hc-ok"),
        dynamic_steering=None,
        layer_idx=3,
    )
    restored = pickle.loads(pickle.dumps(carry))
    assert restored.layer_idx == 3
    assert restored.marker == "hc-ok"
    assert restored.plan == "dummy-plan"
    with pytest.raises(AttributeError):
        getattr(restored, "__setstate__")


def test_wo_from_scratch_dynamo_custom_ops_single_and_dual_slot(monkeypatch):
    """WO scratch LoRA wrappers use require_prepared + Dynamo-safe custom_ops with single/dual-slot parity."""
    import b12x.gemm.wo_projection as b12x_wo
    import b12x.preparation.types as b12x_prep_types
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    # 1. Verify extract_wo_mid_from_scratch resolves prepared state via require_prepared.
    seen_calls: list[tuple[object, str, object]] = []
    fake_plan = SimpleNamespace(handle=4242)
    dummy_scratch = torch.zeros((128,), dtype=torch.uint8)
    a16_tmp = torch.randn((4, 32), dtype=torch.bfloat16)
    mxfp8_tmp_bf16 = torch.randn((4, 8, 4), dtype=torch.bfloat16)
    mxfp8_tmp_q = SimpleNamespace(
        values=torch.zeros((4, 32), dtype=torch.float8_e4m3fn),
        scale_mma=torch.full((4, 1), 127, dtype=torch.uint8),
    )

    state_holder: list[object] = []

    def _fake_require_prepared(plan, component_id, device=None):
        seen_calls.append((plan, component_id, device))
        return state_holder[0]

    monkeypatch.setattr(b12x_prep_types, "require_prepared", _fake_require_prepared)

    # (a) A16 path
    state_holder[:] = [
        SimpleNamespace(
            a16_wo_a=object(),
            _scratch_state=SimpleNamespace(
                _slice_a16_views=lambda sc, toks, out, allocate_output=False: (a16_tmp[:toks],)
            ),
        )
    ]
    mid_bf16, mid_mxfp8 = extract_wo_mid_from_scratch(fake_plan, dummy_scratch, 3)
    assert seen_calls[-1] == (fake_plan, "gemm.wo_projection", dummy_scratch.device)
    assert mid_bf16 is not None and mid_bf16.shape == (3, 32) and mid_mxfp8 is None

    # (b) Ordinary MXFP8 with quantize_c=False -> BF16 views.tmp
    state_holder[:] = [
        SimpleNamespace(
            a16_wo_a=None,
            _scratch_state=SimpleNamespace(
                _views_from_scratch=lambda scratch, tokens, out=None, allocate_output=False: SimpleNamespace(
                    tmp=mxfp8_tmp_bf16[:tokens], tmp_q=None
                )
            ),
        )
    ]
    mid_bf16, mid_mxfp8 = extract_wo_mid_from_scratch(fake_plan, dummy_scratch, 2)
    assert mid_bf16 is not None and mid_bf16.shape == (2, 8, 4) and mid_mxfp8 is None

    # (c) Ordinary MXFP8 with quantize_c=True -> MXFP8 views.tmp_q
    state_holder[:] = [
        SimpleNamespace(
            a16_wo_a=None,
            _scratch_state=SimpleNamespace(
                _views_from_scratch=lambda scratch, tokens, out=None, allocate_output=False: SimpleNamespace(
                    tmp=None, tmp_q=mxfp8_tmp_q
                )
            ),
        )
    ]
    mid_bf16, mid_mxfp8 = extract_wo_mid_from_scratch(fake_plan, dummy_scratch, 4)
    assert mid_bf16 is None and mid_mxfp8 == (mxfp8_tmp_q.values, mxfp8_tmp_q.scale_mma)

    # 2. CPU bit-exact parity for single-slot, dual-slot (req + span), and 0-ULP idle!
    dims = _small_lora_dims()
    cfg = LoraOverlayConfig(slots=4, max_rank=16, layer_start=0, layer_end=0)
    full_q_out = dims["num_heads"] * dims["head_dim"]
    full_o_mid = dims["o_groups"] * dims["o_lora_rank"]
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=8, **dims)
    gen = torch.Generator().manual_seed(20261225)
    for slot_id, r, alpha in ((0, 6, 12.0), (2, 4, 8.0)):
        sd = {}
        for suffix, in_d, out_d in (
            ("attn.linears.wo_a", full_q_out, full_o_mid),
            ("attn.linears.wo_b", full_o_mid, dims["hidden_size"]),
        ):
            a, b = _make_peft_pair(in_d, out_d, r, gen, scale=0.05)
            sd[f"layers.0.{suffix}.lora_A.weight"] = a
            sd[f"layers.0.{suffix}.lora_B.weight"] = b
        load_peft_lora_into_slot(bufs, slot_id, sd, {"r": r, "lora_alpha": alpha})

    M = 4
    req_slots = torch.tensor([0, 0, -1, -1], dtype=torch.int32)
    req_scales = torch.tensor([1.0, 0.5, 0.0, 0.0], dtype=torch.float32)
    span_slots = torch.tensor([-1, 2, 2, -1], dtype=torch.int32)
    span_scales = torch.tensor([0.0, 0.75, -0.5, 0.0], dtype=torch.float32)
    span_gate = torch.tensor([1], dtype=torch.int32)

    att_in = torch.randn((M, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    xq_wo, xsc_wo = _quantize_mxfp8_rowmajor(att_in.reshape(M, -1))
    mid_in = torch.randn((M, full_o_mid), generator=gen, dtype=torch.bfloat16)
    wb_bf16 = torch.randn((dims["hidden_size"], full_o_mid), generator=gen, dtype=torch.bfloat16) * 0.1
    wb_q, wb_sc = _quantize_mxfp8_rowmajor(wb_bf16)
    wb_obj = SimpleNamespace(values=wb_q, scale_rows=wb_sc, scale_mma=None)

    monkeypatch.setattr(
        b12x_wo, "prequantized_x_q_views", lambda plan, scratch, tokens: (xq_wo[:tokens], xsc_wo[:tokens])
    )
    state_holder[:] = [
        SimpleNamespace(
            a16_wo_a=object(),
            _scratch_state=SimpleNamespace(
                _slice_a16_views=lambda sc, toks, out, allocate_output=False: (mid_in[:toks],)
            ),
        )
    ]

    # Single-slot prequantized from_scratch == direct hidden + apply_lora_wo_ab
    h_single_sc = compute_lora_wo_a_mxfp8_from_scratch(
        dummy_scratch, fake_plan, bufs, 0, req_slots, req_scales, M
    )
    h_single_ref = compute_lora_wo_a_mxfp8_hidden(xq_wo, None, xsc_wo, bufs, 0, req_slots, req_scales)
    assert torch.equal(h_single_sc, h_single_ref)

    # Dual-slot prequantized pair from_scratch == direct hidden_pair
    h1_sc, h2_sc = compute_lora_wo_a_mxfp8_pair_from_scratch(
        dummy_scratch, fake_plan, bufs, 0, req_slots, req_scales, span_slots, span_scales, M,
        span_active_flag=span_gate,
    )
    h1_ref, h2_ref = compute_lora_wo_a_mxfp8_hidden_pair(
        xq_wo, None, xsc_wo, bufs, 0, req_slots, req_scales, span_slots, span_scales, span_active_flag=span_gate
    )
    assert torch.equal(h1_sc, h1_ref) and torch.equal(h2_sc, h2_ref)

    out_base = torch.randn((M, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    out_base[3] = _inject_bf16_sentinels(out_base[3])
    out_dual_sc = out_base.clone()
    out_dual_ref = out_base.clone()
    apply_lora_wo_ab_from_scratch(
        out_dual_sc, None, dummy_scratch, fake_plan, bufs, 0, req_slots, req_scales,
        wo_b_weight=wb_obj, precomputed_wo_a_h=h1_sc,
        span_token_slots=span_slots, span_token_scales=span_scales,
        span_active_flag=span_gate, precomputed_span_wo_a_h=h2_sc,
    )
    apply_lora_wo_ab(
        out_dual_ref, None, bufs, 0, req_slots, req_scales,
        mid_bf16=mid_in, wo_b_weight=wb_obj, precomputed_wo_a_h=h1_ref,
        span_token_slots=span_slots, span_token_scales=span_scales,
        span_active_flag=span_gate, precomputed_span_wo_a_h=h2_ref,
    )
    assert torch.equal(_bf16_bits(out_dual_sc), _bf16_bits(out_dual_ref))
    assert torch.equal(_bf16_bits(out_dual_sc[3]), _bf16_bits(out_base[3]))

    # 0-ULP idle parity when lora_global_active == 0!
    bufs.lora_global_active[0] = 0
    idle_base = _inject_bf16_sentinels(out_base.clone())
    idle_out = idle_base.clone()
    h1_idle, h2_idle = compute_lora_wo_a_mxfp8_pair_from_scratch(
        dummy_scratch, fake_plan, bufs, 0, req_slots, req_scales, span_slots, span_scales, M,
        span_active_flag=span_gate,
    )
    apply_lora_wo_ab_from_scratch(
        idle_out, None, dummy_scratch, fake_plan, bufs, 0, req_slots, req_scales,
        wo_b_weight=wb_obj, precomputed_wo_a_h=h1_idle,
        span_token_slots=span_slots, span_token_scales=span_scales,
        span_active_flag=span_gate, precomputed_span_wo_a_h=h2_idle,
    )
    assert torch.equal(_bf16_bits(idle_out), _bf16_bits(idle_base))

    # 3. FakeTensorMode CUDA + make_fx tracing verification (zero direct scratch carving, zero torch.zeros)!
    def _forbid_direct_b12x(*args, **kwargs):
        raise AssertionError("compiled/fake forward must NEVER invoke b12x scratch view carving directly")

    monkeypatch.setattr(b12x_wo, "prequantized_x_q_views", _forbid_direct_b12x)
    monkeypatch.setattr(b12x_prep_types, "require_prepared", _forbid_direct_b12x)

    zero_calls: list[tuple] = []
    real_zeros = torch.zeros

    def _spy_zeros(*args, **kwargs):
        zero_calls.append((args, kwargs))
        return real_zeros(*args, **kwargs)

    with FakeTensorMode():
        f_bufs = LoraOverlayBuffers.allocate(cfg, "cuda", rank=0, world_size=1, request_capacity=8, **dims)
        f_scratch = torch.empty((256,), dtype=torch.uint8, device="cuda")
        f_out = torch.empty((M, dims["hidden_size"]), dtype=torch.bfloat16, device="cuda")
        f_att = torch.empty((M, dims["num_heads"], dims["head_dim"]), dtype=torch.bfloat16, device="cuda")
        f_angles = torch.empty((M, 64), dtype=torch.float32, device="cuda")
        f_xq = torch.empty((M, full_q_out), dtype=torch.float8_e4m3fn, device="cuda")
        f_xsc = torch.empty((1, M, full_q_out // 32), dtype=torch.float8_e8m0fnu, device="cuda")
        f_wb = SimpleNamespace(
            values=torch.empty((dims["hidden_size"], full_o_mid), dtype=torch.float8_e4m3fn, device="cuda"),
            scale_rows=torch.empty((dims["hidden_size"], full_o_mid // 32), dtype=torch.float8_e8m0fnu, device="cuda"),
            scale_mma=None,
        )
        f_req_s = torch.empty((M,), dtype=torch.int32, device="cuda")
        f_req_c = torch.empty((M,), dtype=torch.float32, device="cuda")
        f_sp_s = torch.empty((M,), dtype=torch.int32, device="cuda")
        f_sp_c = torch.empty((M,), dtype=torch.float32, device="cuda")
        f_gate = torch.empty((1,), dtype=torch.int32, device="cuda")

        monkeypatch.setattr(torch, "zeros", _spy_zeros)

        # (a) Direct fake execution of all wrappers + Attention callbacks (single & dual slot).
        attn = PreparedAttention.__new__(PreparedAttention)
        attn.lora_overlay = f_bufs
        attn.layer = 0
        attn._lora_full_attn = False
        attn.angles = SimpleNamespace(split=True)
        attn.output_projection = SimpleNamespace(plan=fake_plan)

        for params in (
            (f_req_s, f_req_c),
            (f_req_s, f_req_c, f_sp_s, f_sp_c, f_gate),
        ):
            pre_fn, post_preq = attn._make_prequantized_wo_lora_callbacks(params)
            assert pre_fn is not None and post_preq is not None
            pre_fn(f_scratch, M)
            post_preq(f_out, None, f_scratch, 0, M, f_wb)

            post_bf16 = attn._make_wo_lora_post_chunk(f_angles, params)
            assert post_bf16 is not None
            post_bf16(f_out, f_att, f_scratch, 0, M, f_wb)
            post_bf16(f_out, (f_xq, f_xsc, None), f_scratch, 0, M, f_wb)

        assert len(zero_calls) == 0

        # (b) Trace with make_fx to prove clean FX graph capture of both flare:: custom_ops!
        def _traced_dual_wo(out_t, scratch_t):
            h1, h2 = compute_lora_wo_a_mxfp8_pair_from_scratch(
                scratch_t, fake_plan, f_bufs, 0, f_req_s, f_req_c, f_sp_s, f_sp_c, M,
                span_active_flag=f_gate,
            )
            return apply_lora_wo_ab_from_scratch(
                out_t, None, scratch_t, fake_plan, f_bufs, 0, f_req_s, f_req_c,
                wo_b_weight=f_wb, precomputed_wo_a_h=h1,
                span_token_slots=f_sp_s, span_token_scales=f_sp_c,
                span_active_flag=f_gate, precomputed_span_wo_a_h=h2,
            )

        gm = make_fx(_traced_dual_wo)(f_out, f_scratch)
        op_targets = {str(n.target) for n in gm.graph.nodes if n.op == "call_function"}
        assert "flare.lora_prequantized_wo_a_from_scratch.default" in op_targets
        assert "flare.lora_wo_ab_from_scratch.default" in op_targets
        assert len(zero_calls) == 0

    monkeypatch.setattr(torch, "zeros", real_zeros)
