# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for fixed-address GPU LoRA overlay engine, packer, and DS41 wiring."""

from __future__ import annotations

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

from hyperflare_recipes.components.dynamic_steering import estimate_dynamic_steering_bytes
from hyperflare_recipes.components.lexotomy import estimate_lexotomy_bytes
from hyperflare_recipes.components.overlay_spec import (
    SPAN_LORA_SCALE_PARAMETER,
    SPAN_LORA_SCALES_BUFFER,
    SPAN_LORA_SLOT_PARAMETER,
    SPAN_LORA_SLOTS_BUFFER,
    estimate_untrusted_spans_bytes,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.lora_overlay import (
    LORA_INPUT_NAMES,
    LORA_PROJECTION_COUNT,
    LORA_SCALE_DEFAULT,
    LORA_SCALE_MAX,
    LORA_SCALE_MIN,
    LORA_SCALE_PARAMETER,
    LORA_SCALES_BUFFER,
    LORA_SLOT_DEFAULT,
    LORA_SLOT_PARAMETER,
    LORA_SLOTS_BUFFER,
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
    _rotate_pairs_f32,
    _swiglu_cpu,
    apply_lora_linear,
    apply_lora_q_b,
    apply_lora_qkv_a,
    apply_lora_shared_w13,
    apply_lora_swiglu_down,
    apply_lora_wo_ab,
    bind_lora_contract,
    clear_lora_slot,
    compute_lora_wo_a_mxfp8_hidden,
    gather_token_lora_params,
    load_peft_lora_into_slot,
    pack_peft_lora_for_rank,
    parse_lora_layers,
)
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention, PreparedBF16GroupedOutputProjection
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _preparation_identity_payload,
    build_forward_namespace,
    forward_namespace_exclude_for,
)
from hyperflare_recipes.recipes.deepseek41.contract import prepare as prepare_ds41_contract
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE


def _quantize_mxfp8_rowmajor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor [M, K] (K % 32 == 0) into (fp8_values [M, K], ue8m0_scales [1, M, K/32])."""
    m, k = x.shape
    assert k % 32 == 0
    blocks = x.float().view(m, k // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-12)
    # Choose power-of-two UE8M0 scale >= amax / 448 so values stay in FP8 E4M3 range.
    raw = amax / 448.0
    bits = raw.view(torch.int32)
    has_mant = (bits & 0x007FFFFF) != 0
    bits = torch.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
    ue8m0 = ((bits >> 23) & 0xFF).clamp(1, 254).to(torch.uint8)
    scale_f32 = (ue8m0.to(torch.int32) << 23).view(torch.float32)
    q = (blocks / scale_f32.unsqueeze(-1)).to(torch.float8_e4m3fn).view(m, k)
    return q, ue8m0.unsqueeze(0)


def _pack_swizzled_scale_mma(scale_rows: torch.Tensor) -> torch.Tensor:
    """Pack row-major UE8M0 [1, M, K_blocks] into CuTe 6D scale_mma [32, 4, M_tiles, 4, K_tiles, 1]."""
    _, m, kb = scale_rows.shape
    m_tiles = (m + 127) // 128
    k_tiles = (kb + 3) // 4
    padded = torch.full((1, m_tiles * 128, k_tiles * 4), 127, dtype=torch.uint8)
    padded[:, :m, :kb] = scale_rows
    # Physical contiguous layout: [1, m_tiles, k_tiles, 32, 4, 4]
    # Permute to logical [32, 4, m_tiles, 4, k_tiles, 1] matching b12x scale_mma.
    phys = (
        padded.view(1, m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )
    return phys.permute(3, 4, 1, 5, 2, 0)


def _make_split_angles(rows: int, seed: int = 17) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    theta = torch.randn((rows, 32), generator=gen, dtype=torch.float32)
    return torch.cat((torch.cos(theta), torch.sin(theta)), dim=1)


def _small_dims() -> dict[str, int]:
    """Compact DeepSeek-V4.1-proportional geometry divisible by TP4/TP8 & 32-element MXFP8 blocks."""
    return dict(
        hidden_size=256,
        q_lora_rank=128,
        kv_dim=128,
        num_heads=8,
        head_dim=128,
        o_groups=8,
        o_lora_rank=64,
        shared_intermediate=256,
    )


def _make_peft_pair(
    in_dim: int,
    out_dim: int,
    rank: int,
    gen: torch.Generator,
    scale: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    a = (torch.randn((rank, in_dim), generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)
    b = (torch.randn((out_dim, rank), generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)
    return a, b


def _bf16_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint16)


def test_parse_lora_layers_and_config_validation():
    assert parse_lora_layers("0-39") == (0, 39)
    assert parse_lora_layers("30-37") == (30, 37)
    assert parse_lora_layers("15") == (15, 15)
    assert parse_lora_layers(" 2 - 5 ") == (2, 5)

    for bad in ("", "abc", "10-5", "0-40", "-1-5", "40"):
        with pytest.raises(ValueError):
            parse_lora_layers(bad)

    with pytest.raises(ValueError):
        LoraOverlayConfig(slots=-1)
    with pytest.raises(ValueError):
        LoraOverlayConfig(slots=2, max_rank=12)  # not multiple of 8
    with pytest.raises(ValueError):
        LoraOverlayConfig(slots=2, max_rank=136)  # > 128
    with pytest.raises(ValueError):
        LoraOverlayConfig(slots=2, max_rank=32, layer_start=10, layer_end=9)


def test_buffer_allocation_exact_names_shapes_and_byte_estimate():
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=3, max_rank=32, layer_start=2, layer_end=5)
    bufs = LoraOverlayBuffers.allocate(
        cfg,
        "cpu",
        rank=1,
        world_size=4,
        request_capacity=16,
        rsa_layers=(0, 2, 3),
        **dims,
    )
    expected_est = cfg.estimate_device_bytes(
        world_size=4,
        row_shard_attention_layers=2,  # layers 2 and 3 fall inside [2, 5]
        request_capacity=16,
        **dims,
    )
    assert bufs.nbytes == expected_est
    assert bufs.rsa_layers == (2, 3)

    named = bufs.buffers()
    assert named["lora_global_active"].shape == (1,)
    assert named["lora_global_active"].dtype == torch.int32
    assert int(named["lora_global_active"][0].item()) == 0
    assert named["lora_layer_range"].shape == (2,)
    assert named["lora_layer_range"].dtype == torch.int32
    assert named["lora_layer_range"].tolist() == [2, 5]
    assert named["lora_active_mask"].shape == (3, 4, LORA_PROJECTION_COUNT)
    assert named["lora_slot_peft_scale"].shape == (3, 4, LORA_PROJECTION_COUNT)
    assert named[LORA_SLOTS_BUFFER].shape == (16,)
    assert named[LORA_SCALES_BUFFER].shape == (16,)
    assert bool((named[LORA_SLOTS_BUFFER] == LORA_SLOT_DEFAULT).all())
    assert bool((named[LORA_SCALES_BUFFER] == LORA_SCALE_DEFAULT).all())

    # Full-size DS41 TP4 VRAM sanity check (4 slots, r=64, layers 0-39 -> 1,146,890,764 B ~ 1.07 GiB).
    full_cfg = LoraOverlayConfig(slots=4, max_rank=64, layer_start=0, layer_end=39)
    tp4_bytes = full_cfg.estimate_device_bytes(world_size=4, request_capacity=32)
    tp8_bytes = full_cfg.estimate_device_bytes(world_size=8, request_capacity=32)
    assert tp4_bytes == 1_146_890_764
    assert tp8_bytes < tp4_bytes


def test_gather_token_lora_params_clamping_and_dead_rows():
    lora_slots = torch.tensor([-1.0, 0.0, 1.9, 2.4, float("nan")], dtype=torch.float32)
    lora_scales = torch.tensor([0.0, 1.0, -2.5, 9.0, -9.0], dtype=torch.float32)
    requests = torch.tensor([0, 1, 2, 3, 4, 1], dtype=torch.int32)
    live = torch.tensor([True, True, True, True, True, False], dtype=torch.bool)
    slots, scales = gather_token_lora_params(lora_slots, lora_scales, requests, live)
    assert slots.dtype == torch.int32
    assert scales.dtype == torch.float32
    assert slots.tolist() == [-1, 0, 2, 2, -1, -1]
    assert scales[0].item() == 0.0
    assert scales[1].item() == pytest.approx(1.0)
    assert scales[2].item() == pytest.approx(-2.5)
    assert scales[3].item() == pytest.approx(LORA_SCALE_MAX)
    assert scales[4].item() == 0.0  # NaN slot forces scale=0.0
    assert scales[5].item() == 0.0


def test_zero_ulp_bit_exact_when_inactive():
    """Bit-exact uint16 preservation (including -0.0 and NaN payloads) when disabled or inactive."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=2, max_rank=16, layer_start=0, layer_end=1)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=8, **dims)

    gen = torch.Generator().manual_seed(101)
    x = torch.randn((4, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    base_y = torch.randn((4, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    # Inject signed negative zero and quiet NaN bit patterns to prove 0 memory writes occur.
    base_y_bits = _bf16_bits(base_y).clone()
    base_y_bits[0, 0] = 0x8000  # -0.0 in BF16
    base_y_bits[1, 3] = 0x7FC5  # custom NaN payload in BF16
    base_y = base_y_bits.view(torch.bfloat16)

    # Case 1: global_active == 0 even with valid slots/scales.
    y = base_y.clone()
    slots = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    scales = torch.tensor([1.0, 2.0, -1.0, 0.5], dtype=torch.float32)
    apply_lora_linear(y, x, bufs, 0, PROJ_WQ_A, slots, scales)
    assert torch.equal(_bf16_bits(y), base_y_bits)

    # Load an adapter into slot 0 layer 0 wq_a only -> global_active becomes 1.
    a, b = _make_peft_pair(dims["hidden_size"], dims["q_lora_rank"], 8, gen)
    load_peft_lora_into_slot(
        bufs,
        0,
        {
            "base_model.model.model.layers.0.attn.linears.wq_a.lora_A.weight": a,
            "base_model.model.model.layers.0.attn.linears.wq_a.lora_B.weight": b,
        },
        {"r": 8, "lora_alpha": 16},
    )
    assert int(bufs.lora_global_active[0].item()) == 1

    # Case 2: mixed batch — row 0 slot=-1, row 1 scale=0.0, row 2 empty slot=1, row 3 active slot=0.
    y = base_y.clone()
    mixed_slots = torch.tensor([-1, 0, 1, 0], dtype=torch.int32)
    mixed_scales = torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float32)
    apply_lora_linear(y, x, bufs, 0, PROJ_WQ_A, mixed_slots, mixed_scales)
    assert torch.equal(_bf16_bits(y[:3]), base_y_bits[:3])
    assert not torch.equal(_bf16_bits(y[3]), base_y_bits[3])

    # Case 3: untouched layer (layer 1) and untouched projection (wkv on layer 0) -> 0-ULP.
    y_l1 = base_y.clone()
    apply_lora_linear(y_l1, x, bufs, 1, PROJ_WQ_A, slots, scales)
    assert torch.equal(_bf16_bits(y_l1), base_y_bits)

    # Case 4: q_b with fused_rope, swiglu_down, wo_ab all 0-ULP when inactive.
    q_base = torch.randn((4, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    q_bits = _bf16_bits(q_base).clone()
    q_bits[0, 0, 0] = 0x8000
    q = q_bits.view(torch.bfloat16).clone()
    angles = _make_split_angles(4)
    apply_lora_q_b(
        q,
        torch.randn((4, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16),
        bufs,
        0,
        slots,
        scales,
        fused_rope=True,
        layer_angles=angles,
    )
    assert torch.equal(_bf16_bits(q), q_bits)

    gu = torch.randn((4, 2 * dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16)
    down_out = torch.randn((4, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    down_bits = _bf16_bits(down_out).clone()
    down_bits[2, 5] = 0x8000
    down_in = down_bits.view(torch.bfloat16).clone()
    apply_lora_swiglu_down(down_in, gu, bufs, 0, slots, scales)
    assert torch.equal(_bf16_bits(down_in), down_bits)

    wo_in = down_bits.view(torch.bfloat16).clone()
    apply_lora_wo_ab(wo_in, q_base, bufs, 0, slots, scales, layer_angles=angles)
    assert torch.equal(_bf16_bits(wo_in), down_bits)

    # Clearing slot 0 restores lora_global_active == 0.
    clear_lora_slot(bufs, 0)
    assert int(bufs.lora_global_active[0].item()) == 0


def test_all_8_projections_dense_fp32_parity():
    """Exact numerical parity against dense FP32 (W + s * alpha/r * B @ A) @ x across all 8 projections."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=2, max_rank=32, layer_start=0, layer_end=1)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=8, **dims)
    gen = torch.Generator().manual_seed(2026)

    r = 16
    alpha = 32.0
    peft_scale = alpha / r
    full_q_out = dims["num_heads"] * dims["head_dim"]
    full_o_mid = dims["o_groups"] * dims["o_lora_rank"]

    specs = {
        "attn.linears.wq_a": (dims["hidden_size"], dims["q_lora_rank"], PROJ_WQ_A),
        "attn.linears.wkv": (dims["hidden_size"], dims["kv_dim"], PROJ_WKV),
        "attn.linears.wq_b": (dims["q_lora_rank"], full_q_out, PROJ_WQ_B),
        "attn.linears.wo_a": (full_q_out, full_o_mid, PROJ_WO_A),
        "attn.linears.wo_b": (full_o_mid, dims["hidden_size"], PROJ_WO_B),
        "ffn.shared_experts.w1": (dims["hidden_size"], dims["shared_intermediate"], PROJ_SHARED_W1),
        "ffn.shared_experts.w3": (dims["hidden_size"], dims["shared_intermediate"], PROJ_SHARED_W3),
        "ffn.shared_experts.w2": (dims["shared_intermediate"], dims["hidden_size"], PROJ_SHARED_W2),
    }

    peft_tensors = {}
    pairs = {}
    for suffix, (in_d, out_d, proj_id) in specs.items():
        a, b = _make_peft_pair(in_d, out_d, r, gen, scale=0.08)
        peft_tensors[f"layers.0.{suffix}.lora_A.weight"] = a
        peft_tensors[f"layers.0.{suffix}.lora_B.weight"] = b
        pairs[proj_id] = (a.float(), b.float())

    load_peft_lora_into_slot(bufs, 1, peft_tensors, {"r": r, "lora_alpha": alpha})

    rows = 5
    slots = torch.tensor([1, 1, -1, 1, 0], dtype=torch.int32)
    scales = torch.tensor([1.0, -1.5, 1.0, 0.25, 2.0], dtype=torch.float32)

    # 1. Standard linear projections (wq_a, wkv, wq_b unfused, shared_w1, shared_w3).
    for proj_id, (in_d, out_d) in (
        (PROJ_WQ_A, (dims["hidden_size"], dims["q_lora_rank"])),
        (PROJ_WKV, (dims["hidden_size"], dims["kv_dim"])),
        (PROJ_WQ_B, (dims["q_lora_rank"], full_q_out)),
        (PROJ_SHARED_W1, (dims["hidden_size"], dims["shared_intermediate"])),
        (PROJ_SHARED_W3, (dims["hidden_size"], dims["shared_intermediate"])),
    ):
        x = torch.randn((rows, in_d), generator=gen, dtype=torch.bfloat16)
        w = torch.randn((out_d, in_d), generator=gen, dtype=torch.bfloat16) * 0.1
        base = (x.float() @ w.float().t()).to(torch.bfloat16)
        out = base.clone()
        apply_lora_linear(out, x, bufs, 0, proj_id, slots, scales)

        a_f, b_f = pairs[proj_id]
        ref = torch.empty_like(out, dtype=torch.float32)
        for m in range(rows):
            if slots[m] == 1:
                w_eff = w.float() + (scales[m].item() * peft_scale) * (b_f @ a_f)
            else:
                w_eff = w.float()
            ref[m] = x[m].float() @ w_eff.t()
        assert torch.allclose(out.float(), ref, atol=2.5e-2, rtol=1.5e-2)

    # 2. wq_b with RoPE linearity (fused_rope=True): RoPE(W_qb x) + RoPE(Delta) == RoPE((W_qb + Delta_W) x).
    angles = _make_split_angles(rows, seed=31)
    q_low = torch.randn((rows, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    w_qb = torch.randn((full_q_out, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16) * 0.1
    q_base = (q_low.float() @ w_qb.float().t()).view(rows, dims["num_heads"], dims["head_dim"]).to(torch.bfloat16)
    q_fused = _rotate_pairs_f32(q_base, angles, split_angles=True, inverse=False, nope_dim=dims["head_dim"] - 64)
    apply_lora_q_b(
        q_fused, q_low, bufs, 0, slots, scales, fused_rope=True, layer_angles=angles, split_angles=True
    )

    a_qb, b_qb = pairs[PROJ_WQ_B]
    q_ref = torch.empty_like(q_fused, dtype=torch.float32)
    for m in range(rows):
        w_eff = w_qb.float() + ((scales[m].item() * peft_scale) * (b_qb @ a_qb) if slots[m] == 1 else 0.0)
        raw = (q_low[m].float() @ w_eff.t()).view(1, dims["num_heads"], dims["head_dim"])
        q_ref[m] = _rotate_pairs_f32(raw, angles[m : m + 1], split_angles=True, inverse=False, nope_dim=dims["head_dim"] - 64)[0]
    assert torch.allclose(q_fused.float(), q_ref, atol=2.5e-2, rtol=1.5e-2)

    # 3. shared_w2 via apply_lora_swiglu_down (both round_silu=False/True and finite swiglu_limit).
    gate_up = torch.randn((rows, 2 * dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16) * 2.0
    w_down = torch.randn((dims["hidden_size"], dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16) * 0.1
    a_w2, b_w2 = pairs[PROJ_SHARED_W2]
    for round_silu, limit in ((False, float("inf")), (True, 7.0)):
        act = _swiglu_cpu(gate_up, swiglu_limit=limit, round_silu=round_silu)
        out_down = (act @ w_down.float().t()).to(torch.bfloat16)
        apply_lora_swiglu_down(
            out_down, gate_up, bufs, 0, slots, scales, swiglu_limit=limit, round_silu=round_silu
        )
        ref_down = torch.empty_like(out_down, dtype=torch.float32)
        for m in range(rows):
            w_eff = w_down.float() + ((scales[m].item() * peft_scale) * (b_w2 @ a_w2) if slots[m] == 1 else 0.0)
            ref_down[m] = act[m] @ w_eff.t()
        assert torch.allclose(out_down.float(), ref_down, atol=2.5e-2, rtol=1.5e-2)

    # 4. Composite wo_a + wo_b on ALL scratch formats (flat BF16, strided 3D BF16, MXFP8 row-major, MXFP8 swizzled).
    attended = torch.randn((rows, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    x_inv = _rotate_pairs_f32(attended, angles, split_angles=True, inverse=True, nope_dim=dims["head_dim"] - 64)
    x_inv_flat = x_inv.reshape(rows, full_q_out).float()

    # Block-diagonal grouped wo_a [o_groups, o_lora_rank, group_width] flattened into dense [full_o_mid, full_q_out].
    gw = full_q_out // dims["o_groups"]
    w_oa_dense = torch.zeros((full_o_mid, full_q_out), dtype=torch.float32)
    for g in range(dims["o_groups"]):
        blk = torch.randn((dims["o_lora_rank"], gw), generator=gen, dtype=torch.bfloat16).float() * 0.1
        w_oa_dense[g * dims["o_lora_rank"] : (g + 1) * dims["o_lora_rank"], g * gw : (g + 1) * gw] = blk
    w_ob_bf16 = torch.randn((dims["hidden_size"], full_o_mid), generator=gen, dtype=torch.bfloat16) * 0.1
    w_ob_q, w_ob_sc = _quantize_mxfp8_rowmajor(w_ob_bf16)
    w_ob_smma = _pack_swizzled_scale_mma(w_ob_sc)
    w_ob_deq = (w_ob_q.float() * ((w_ob_sc[0].to(torch.int32) << 23).view(torch.float32)).repeat_interleave(32, dim=1))

    mid_base = (x_inv_flat @ w_oa_dense.t()).to(torch.bfloat16)
    out_base_dense = (mid_base.float() @ w_ob_deq.t()).to(torch.bfloat16)

    a_oa, b_oa = pairs[PROJ_WO_A]
    a_ob, b_ob = pairs[PROJ_WO_B]
    ref_wo = torch.empty((rows, dims["hidden_size"]), dtype=torch.float32)
    for m in range(rows):
        if slots[m] == 1:
            s = scales[m].item() * peft_scale
            wa_eff = w_oa_dense + s * (b_oa @ a_oa)
            wb_eff = w_ob_deq + s * (b_ob @ a_ob)
        else:
            wa_eff = w_oa_dense
            wb_eff = w_ob_deq
        ref_wo[m] = (x_inv_flat[m] @ wa_eff.t()) @ wb_eff.t()

    # 4a. Flat BF16 mid + swizzled MXFP8 wo_b weight wrapper.
    wo_b_obj = SimpleNamespace(values=w_ob_q, scale_rows=None, scale_mma=w_ob_smma)
    out_flat = out_base_dense.clone()
    apply_lora_wo_ab(
        out_flat, attended, bufs, 0, slots, scales,
        layer_angles=angles, split_angles=True, mid_bf16=mid_base, wo_b_weight=wo_b_obj,
    )
    assert torch.allclose(out_flat.float(), ref_wo, atol=4e-2, rtol=2e-2)

    # 4b. Strided 3D BF16 mid [M, rank, groups] matching b12x ordinary WO scratch.
    mid_3d = mid_base.view(rows, dims["o_groups"], dims["o_lora_rank"]).permute(0, 2, 1)
    out_3d = out_base_dense.clone()
    apply_lora_wo_ab(
        out_3d, attended, bufs, 0, slots, scales,
        layer_angles=angles, split_angles=True, mid_bf16=mid_3d, wo_b_weight=wo_b_obj,
    )
    assert torch.equal(_bf16_bits(out_3d), _bf16_bits(out_flat))

    # 4c. MXFP8 mid_mxfp8 (swizzled scale_mma) + row-major MXFP8 wo_b.
    mid_q, mid_sc = _quantize_mxfp8_rowmajor(mid_base)
    mid_smma = _pack_swizzled_scale_mma(mid_sc)
    mid_deq = (mid_q.float() * ((mid_sc[0].to(torch.int32) << 23).view(torch.float32)).repeat_interleave(32, dim=1))
    wo_b_row = SimpleNamespace(values=w_ob_q, scale_rows=w_ob_sc, scale_mma=w_ob_smma)
    out_mxfp8 = out_base_dense.clone()
    apply_lora_wo_ab(
        out_mxfp8, attended, bufs, 0, slots, scales,
        layer_angles=angles, split_angles=True, mid_mxfp8=(mid_q, mid_smma), wo_b_weight=wo_b_row,
    )
    # Exact check against dequantized mid_mxfp8 + bounded quantization tolerance vs unquantized mid_base.
    ref_wo_mxfp8 = torch.empty_like(ref_wo)
    for m in range(rows):
        if slots[m] == 1:
            s = scales[m].item() * peft_scale
            delta_mid = (x_inv_flat[m] @ a_oa.t()) @ b_oa.t() * s
            ref_wo_mxfp8[m] = (
                out_base_dense[m].float()
                + delta_mid @ w_ob_deq.t()
                + ((mid_deq[m] + delta_mid) @ a_ob.t()) @ b_ob.t() * s
            )
        else:
            ref_wo_mxfp8[m] = out_base_dense[m].float()
    assert torch.allclose(out_mxfp8.float(), ref_wo_mxfp8, atol=3e-2, rtol=1.5e-2)
    assert torch.allclose(out_mxfp8.float(), ref_wo, atol=1.5e-1, rtol=5e-2)


@pytest.mark.parametrize("world_size", [4, 8])
def test_tp_sharding_and_row_shard_attention_parity(world_size: int):
    """Verify TP4/TP8 sharded LoRA partials sum to the full FP32 reference, plus replicated RSA."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=1, max_rank=16, layer_start=0, layer_end=1)
    gen = torch.Generator().manual_seed(77 + world_size)
    r = 16
    alpha = 24.0
    peft_scale = alpha / r

    full_q_out = dims["num_heads"] * dims["head_dim"]
    full_o_mid = dims["o_groups"] * dims["o_lora_rank"]

    peft_tensors = {}
    pairs = {}
    for suffix, in_d, out_d, pid in (
        ("attn.linears.wq_b", dims["q_lora_rank"], full_q_out, PROJ_WQ_B),
        ("attn.linears.wo_a", full_q_out, full_o_mid, PROJ_WO_A),
        ("attn.linears.wo_b", full_o_mid, dims["hidden_size"], PROJ_WO_B),
        ("ffn.shared_experts.w1", dims["hidden_size"], dims["shared_intermediate"], PROJ_SHARED_W1),
        ("ffn.shared_experts.w3", dims["hidden_size"], dims["shared_intermediate"], PROJ_SHARED_W3),
        ("ffn.shared_experts.w2", dims["shared_intermediate"], dims["hidden_size"], PROJ_SHARED_W2),
    ):
        a, b = _make_peft_pair(in_d, out_d, r, gen, scale=0.06)
        peft_tensors[f"layers.0.{suffix}.lora_A.weight"] = a
        peft_tensors[f"layers.0.{suffix}.lora_B.weight"] = b
        pairs[pid] = (a.float(), b.float())

    rank_bufs = []
    for rank in range(world_size):
        b = LoraOverlayBuffers.allocate(
            cfg, "cpu", rank=rank, world_size=world_size, request_capacity=4, rsa_layers=(0,), **dims
        )
        load_peft_lora_into_slot(b, 0, peft_tensors, {"r": r, "lora_alpha": alpha})
        rank_bufs.append(b)

    rows = 3
    slots = torch.zeros((rows,), dtype=torch.int32)
    scales = torch.tensor([1.0, 0.5, -1.0], dtype=torch.float32)

    # Column-sharded wq_b: concatenate shards along output dim == full reference.
    q_low = torch.randn((rows, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    qb_shards = []
    for rank in range(world_size):
        shard = TensorParallelShard(rank, world_size)
        g0, g1 = shard.padded_partition(dims["o_groups"])
        local_q = (g1 - g0) * (full_q_out // dims["o_groups"])
        out_r = torch.zeros((rows, local_q), dtype=torch.bfloat16)
        apply_lora_linear(out_r, q_low, rank_bufs[rank], 0, PROJ_WQ_B, slots, scales)
        qb_shards.append(out_r.float())
    qb_cat = torch.cat(qb_shards, dim=1)
    a_qb, b_qb = pairs[PROJ_WQ_B]
    qb_ref = ((q_low.float() @ a_qb.t()) @ b_qb.t()) * (scales[:, None] * peft_scale)
    assert torch.allclose(qb_cat, qb_ref, atol=2e-2, rtol=1.5e-2)

    # Replicated row_shard_attention wq_b_full on rank 1 matches full reference directly.
    qb_full_out = torch.zeros((rows, full_q_out), dtype=torch.bfloat16)
    apply_lora_linear(qb_full_out, q_low, rank_bufs[1], 0, PROJ_WQ_B, slots, scales, full=True)
    assert torch.allclose(qb_full_out.float(), qb_ref, atol=2e-2, rtol=1.5e-2)

    # Row-sharded shared_w2: sum of per-rank partials == full reference.
    inter_full = torch.randn((rows, dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16)
    w2_sum = torch.zeros((rows, dims["hidden_size"]), dtype=torch.float32)
    for rank in range(world_size):
        s0, s1 = TensorParallelShard(rank, world_size).partition(dims["shared_intermediate"], alignment=32)
        out_r = torch.zeros((rows, dims["hidden_size"]), dtype=torch.bfloat16)
        apply_lora_linear(out_r, inter_full[:, s0:s1].contiguous(), rank_bufs[rank], 0, PROJ_SHARED_W2, slots, scales)
        w2_sum += out_r.float()
    a_w2, b_w2 = pairs[PROJ_SHARED_W2]
    w2_ref = ((inter_full.float() @ a_w2.t()) @ b_w2.t()) * (scales[:, None] * peft_scale)
    assert torch.allclose(w2_sum, w2_ref, atol=2.5e-2, rtol=2e-2)

    # Row-sharded wo_b: sum of per-rank partials == full reference, and RSA wo_b_full matches directly.
    mid_full = torch.randn((rows, full_o_mid), generator=gen, dtype=torch.bfloat16)
    wob_sum = torch.zeros((rows, dims["hidden_size"]), dtype=torch.float32)
    for rank in range(world_size):
        g0, g1 = TensorParallelShard(rank, world_size).padded_partition(dims["o_groups"])
        m0, m1 = g0 * dims["o_lora_rank"], g1 * dims["o_lora_rank"]
        out_r = torch.zeros((rows, dims["hidden_size"]), dtype=torch.bfloat16)
        apply_lora_linear(out_r, mid_full[:, m0:m1].contiguous(), rank_bufs[rank], 0, PROJ_WO_B, slots, scales)
        wob_sum += out_r.float()
    a_ob, b_ob = pairs[PROJ_WO_B]
    wob_ref = ((mid_full.float() @ a_ob.t()) @ b_ob.t()) * (scales[:, None] * peft_scale)
    assert torch.allclose(wob_sum, wob_ref, atol=3e-2, rtol=2e-2)

    wob_full_out = torch.zeros((rows, dims["hidden_size"]), dtype=torch.bfloat16)
    apply_lora_linear(wob_full_out, mid_full, rank_bufs[1], 0, PROJ_WO_B, slots, scales, full=True)
    assert torch.allclose(wob_full_out.float(), wob_ref, atol=3e-2, rtol=2e-2)


def test_subset_layer_five_projection_adapter_packing_and_isolation():
    """Pack an L30..37, 5-projection, r=32, alpha=64 adapter; verify L0..29 & L38..39 stay untouched."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=2, max_rank=64, layer_start=0, layer_end=39)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=4, request_capacity=8, **dims)

    gen = torch.Generator().manual_seed(3037)
    r = 32
    alpha = 64.0
    full_q_out = dims["num_heads"] * dims["head_dim"]
    full_o_mid = dims["o_groups"] * dims["o_lora_rank"]
    target_modules = (
        ("attn.linears.wq_a", dims["hidden_size"], dims["q_lora_rank"], PROJ_WQ_A),
        ("attn.linears.wq_b", dims["q_lora_rank"], full_q_out, PROJ_WQ_B),
        ("attn.linears.wo_b", full_o_mid, dims["hidden_size"], PROJ_WO_B),
        ("ffn.shared_experts.w1", dims["hidden_size"], dims["shared_intermediate"], PROJ_SHARED_W1),
        ("ffn.shared_experts.w2", dims["shared_intermediate"], dims["hidden_size"], PROJ_SHARED_W2),
    )

    peft_tensors = {}
    for layer_idx in range(30, 38):
        for suffix, in_d, out_d, _ in target_modules:
            a, b = _make_peft_pair(in_d, out_d, r, gen, scale=0.04)
            peft_tensors[f"base_model.model.model.layers.{layer_idx}.{suffix}.lora_A.weight"] = a
            peft_tensors[f"base_model.model.model.layers.{layer_idx}.{suffix}.lora_B.weight"] = b

    packed = pack_peft_lora_for_rank(
        peft_tensors,
        {"r": r, "lora_alpha": alpha, "use_rslora": False},
        config=cfg,
        rank=0,
        world_size=4,
        **dims,
    )
    active_projs = {PROJ_WQ_A, PROJ_WQ_B, PROJ_WO_B, PROJ_SHARED_W1, PROJ_SHARED_W2}
    for layer_idx in range(40):
        for proj_id in range(LORA_PROJECTION_COUNT):
            expected_r = r if (30 <= layer_idx <= 37 and proj_id in active_projs) else 0
            expected_s = (alpha / r) if expected_r else 0.0
            assert int(packed["lora_active_mask"][layer_idx, proj_id].item()) == expected_r
            assert packed["lora_slot_peft_scale"][layer_idx, proj_id].item() == pytest.approx(expected_s)

    # Also verify rsLoRA scaling formula alpha / sqrt(r).
    packed_rs = pack_peft_lora_for_rank(
        peft_tensors,
        {"r": r, "lora_alpha": alpha, "use_rslora": True},
        config=cfg,
        rank=0,
        world_size=4,
        **dims,
    )
    assert packed_rs["lora_slot_peft_scale"][30, PROJ_WQ_A].item() == pytest.approx(alpha / math.sqrt(r))

    load_peft_lora_into_slot(bufs, 0, peft_tensors, {"r": r, "lora_alpha": alpha})
    x = torch.randn((2, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    base_q = torch.randn((2, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    base_bits = _bf16_bits(base_q).clone()
    slots = torch.zeros((2,), dtype=torch.int32)
    scales = torch.ones((2,), dtype=torch.float32)

    # L0..29 and L38..39 are strictly 0-ULP untouched; L30..37 are adapted.
    for layer_idx in (*range(0, 30), 38, 39):
        out = base_q.clone()
        apply_lora_linear(out, x, bufs, layer_idx, PROJ_WQ_A, slots, scales)
        assert torch.equal(_bf16_bits(out), base_bits)
    for layer_idx in range(30, 38):
        out = base_q.clone()
        apply_lora_linear(out, x, bufs, layer_idx, PROJ_WQ_A, slots, scales)
        assert not torch.equal(_bf16_bits(out), base_bits)


def test_mxfp8_activation_input_lora_linear():
    """Verify apply_lora_linear with MXFP8 x + x_scale_rows matches FP32 reference."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=1, max_rank=16, layer_start=0, layer_end=0)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=4, **dims)
    gen = torch.Generator().manual_seed(909)
    a, b = _make_peft_pair(dims["hidden_size"], dims["shared_intermediate"], 8, gen, scale=0.06)
    load_peft_lora_into_slot(
        bufs,
        0,
        {
            "layers.0.ffn.shared_experts.w1.lora_A.weight": a,
            "layers.0.ffn.shared_experts.w1.lora_B.weight": b,
        },
        {"r": 8, "lora_alpha": 16},
    )
    x_bf16 = torch.randn((4, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    x_q, x_sc = _quantize_mxfp8_rowmajor(x_bf16)
    out = torch.zeros((4, dims["shared_intermediate"]), dtype=torch.bfloat16)
    slots = torch.zeros((4,), dtype=torch.int32)
    scales = torch.full((4,), 1.25, dtype=torch.float32)
    apply_lora_linear(out, x_q, bufs, 0, PROJ_SHARED_W1, slots, scales, x_scale_rows=x_sc)

    ref = ((x_bf16.float() @ a.float().t()) @ b.float().t()) * (1.25 * 2.0)
    assert torch.allclose(out.float(), ref, atol=4e-2, rtol=5e-2)


def test_prepared_bf16_grouped_output_projection_lora_hook():
    """Verify PreparedBF16GroupedOutputProjection applies wo_a and wo_b LoRA end-to-end."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=1, max_rank=16, layer_start=0, layer_end=0)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=4, **dims)
    gen = torch.Generator().manual_seed(404)

    rows = 3
    full_q_out = dims["num_heads"] * dims["head_dim"]
    full_o_mid = dims["o_groups"] * dims["o_lora_rank"]
    gw = full_q_out // dims["o_groups"]

    # Construct lightweight stub of PreparedBF16GroupedOutputProjection without CUDA session.
    proj = object.__new__(PreparedBF16GroupedOutputProjection)
    proj.groups = dims["o_groups"]
    proj.angles = None
    w_oa = torch.randn((dims["o_groups"], dims["o_lora_rank"], gw), generator=gen, dtype=torch.bfloat16) * 0.1
    w_ob = torch.randn((dims["hidden_size"], full_o_mid), generator=gen, dtype=torch.bfloat16) * 0.1
    proj.wo_a = lambda grouped: torch.bmm(grouped.float(), w_oa.transpose(1, 2).float()).to(torch.bfloat16)
    proj.wo_b = lambda mid: (mid.float() @ w_ob.float().t()).to(torch.bfloat16)

    a_oa, b_oa = _make_peft_pair(full_q_out, full_o_mid, 8, gen, scale=0.05)
    a_ob, b_ob = _make_peft_pair(full_o_mid, dims["hidden_size"], 8, gen, scale=0.05)
    load_peft_lora_into_slot(
        bufs,
        0,
        {
            "layers.0.attn.linears.wo_a.lora_A.weight": a_oa,
            "layers.0.attn.linears.wo_a.lora_B.weight": b_oa,
            "layers.0.attn.linears.wo_b.lora_A.weight": a_ob,
            "layers.0.attn.linears.wo_b.lora_B.weight": b_ob,
        },
        {"r": 8, "lora_alpha": 16},
    )

    src = torch.randn((rows, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    slots = torch.zeros((rows,), dtype=torch.int32)
    scales = torch.tensor([1.0, 0.0, -0.5], dtype=torch.float32)
    out = proj(src, lora_overlay=bufs, lora_layer=0, lora_params=(slots, scales))

    w_oa_dense = torch.zeros((full_o_mid, full_q_out), dtype=torch.float32)
    for g in range(dims["o_groups"]):
        w_oa_dense[g * dims["o_lora_rank"] : (g + 1) * dims["o_lora_rank"], g * gw : (g + 1) * gw] = w_oa[g].float()
    ref = torch.empty((rows, dims["hidden_size"]), dtype=torch.float32)
    for m in range(rows):
        s = scales[m].item() * 2.0
        wa_eff = w_oa_dense + s * (b_oa.float() @ a_oa.float())
        wb_eff = w_ob.float() + s * (b_ob.float() @ a_ob.float())
        ref[m] = (src[m].reshape(-1).float() @ wa_eff.t()) @ wb_eff.t()
    assert torch.allclose(out.float(), ref, atol=3e-2, rtol=2e-2)

    # Row 1 (scale == 0.0) must match unadapted call 0-ULP bit-exact.
    out_plain = proj(src)
    assert torch.equal(_bf16_bits(out[1]), _bf16_bits(out_plain[1]))


def test_prepared_mlp_lora_hooks_fused_and_unfused():
    """Verify PreparedMLP.__call__ applies shared_w1, shared_w3, and shared_w2 LoRA cleanly."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=1, max_rank=16, layer_start=0, layer_end=0)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=4, **dims)
    gen = torch.Generator().manual_seed(505)

    w1 = torch.randn((dims["shared_intermediate"], dims["hidden_size"]), generator=gen, dtype=torch.bfloat16) * 0.1
    w3 = torch.randn((dims["shared_intermediate"], dims["hidden_size"]), generator=gen, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn((dims["hidden_size"], dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16) * 0.1
    w13 = torch.cat((w1, w3), dim=0)

    a1, b1 = _make_peft_pair(dims["hidden_size"], dims["shared_intermediate"], 8, gen, scale=0.05)
    a3, b3 = _make_peft_pair(dims["hidden_size"], dims["shared_intermediate"], 8, gen, scale=0.05)
    a2, b2 = _make_peft_pair(dims["shared_intermediate"], dims["hidden_size"], 8, gen, scale=0.05)
    load_peft_lora_into_slot(
        bufs,
        0,
        {
            "layers.0.ffn.shared_experts.w1.lora_A.weight": a1,
            "layers.0.ffn.shared_experts.w1.lora_B.weight": b1,
            "layers.0.ffn.shared_experts.w3.lora_A.weight": a3,
            "layers.0.ffn.shared_experts.w3.lora_B.weight": b3,
            "layers.0.ffn.shared_experts.w2.lora_A.weight": a2,
            "layers.0.ffn.shared_experts.w2.lora_B.weight": b2,
        },
        {"r": 8, "lora_alpha": 16},
    )

    rows = 3
    x = torch.randn((rows, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    res = torch.randn((rows, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    slots = torch.zeros((rows,), dtype=torch.int32)
    scales = torch.tensor([1.0, 0.0, -0.75], dtype=torch.float32)

    mlp = object.__new__(PreparedMLP)
    mlp._functional_layout = (None,) * 9
    mlp.swiglu_limit = float("inf")
    mlp.round_silu = False
    mlp.clamp_after_silu = False
    mlp.swiglu_alpha = 1.0
    mlp.swiglu_beta = 0.0
    mlp.up_projection = lambda src: (src.float() @ w13.float().t()).to(torch.bfloat16)
    mlp.fused_swiglu_down = lambda gu, residual=None: (
        (_swiglu_cpu(gu, round_silu=False) @ w2.float().t()).to(torch.bfloat16)
        + (0 if residual is None else residual)
    )
    mlp.fused_act_down = None

    out = mlp(x, residual=res, lora_overlay=bufs, lora_layer=0, lora_params=(slots, scales))
    ref = torch.empty((rows, dims["hidden_size"]), dtype=torch.float32)
    for m in range(rows):
        s = scales[m].item() * 2.0
        g = x[m : m + 1].float() @ (w1.float() + s * (b1.float() @ a1.float())).t()
        u = x[m : m + 1].float() @ (w3.float() + s * (b3.float() @ a3.float())).t()
        gu = torch.cat((g, u), dim=1).to(torch.bfloat16)
        act = _swiglu_cpu(gu, round_silu=False)
        ref[m] = (act @ (w2.float() + s * (b2.float() @ a2.float())).t())[0] + res[m].float()
    assert torch.allclose(out.float(), ref, atol=4e-2, rtol=2e-2)

    out_plain = mlp(x, residual=res)
    assert torch.equal(_bf16_bits(out[1]), _bf16_bits(out_plain[1]))


def test_lora_contract_and_ds41_cli_parameters_and_vram_accounting():
    # 1. bind_lora_contract when disabled returns empty tuple and leaves inputs untouched.
    inputs_off = {"decode": c.text_inputs("decode"), "prefill": c.text_inputs("prefill")}
    assert bind_lora_contract(inputs_off, slots=0) == ()
    assert LORA_SLOTS_BUFFER not in inputs_off["decode"]
    assert LORA_SCALES_BUFFER not in inputs_off["prefill"]

    # 2. bind_lora_contract when slots=4 adds exact CoreParameter specs and SUBMISSION_ROW bindings.
    inputs_on = {
        "prefill": c.text_inputs("prefill"),
        "decode": c.text_inputs("decode"),
        "speculative": c.text_inputs("speculative"),
        "resume": c.text_inputs("resume"),
        "vision": {},
    }
    params = bind_lora_contract(inputs_on, slots=4)
    assert len(params) == 4
    by_name = {entry["name"]: entry for entry in params}
    assert by_name[LORA_SLOT_PARAMETER] == c.core_parameter(
        LORA_SLOT_PARAMETER,
        LORA_SLOT_DEFAULT,
        minimum=LORA_SLOT_DEFAULT,
        maximum=3.0,
    )
    assert by_name[LORA_SCALE_PARAMETER] == c.core_parameter(
        LORA_SCALE_PARAMETER,
        LORA_SCALE_DEFAULT,
        minimum=LORA_SCALE_MIN,
        maximum=LORA_SCALE_MAX,
    )
    assert by_name[SPAN_LORA_SLOT_PARAMETER] == c.core_parameter(
        SPAN_LORA_SLOT_PARAMETER,
        LORA_SLOT_DEFAULT,
        minimum=LORA_SLOT_DEFAULT,
        maximum=3.0,
    )
    assert by_name[SPAN_LORA_SCALE_PARAMETER] == c.core_parameter(
        SPAN_LORA_SCALE_PARAMETER,
        LORA_SCALE_DEFAULT,
        minimum=LORA_SCALE_MIN,
        maximum=LORA_SCALE_MAX,
    )
    for kind in ("prefill", "decode", "speculative", "resume"):
        assert inputs_on[kind][LORA_SLOTS_BUFFER]["source"] == p.CORE_PARAMETER
        assert inputs_on[kind][LORA_SLOTS_BUFFER]["indexing"] == p.SUBMISSION_ROW
        assert inputs_on[kind][LORA_SLOTS_BUFFER]["parameter"] == LORA_SLOT_PARAMETER
        assert inputs_on[kind][LORA_SCALES_BUFFER]["source"] == p.CORE_PARAMETER
        assert inputs_on[kind][LORA_SCALES_BUFFER]["parameter"] == LORA_SCALE_PARAMETER
        assert inputs_on[kind][SPAN_LORA_SLOTS_BUFFER]["source"] == p.CORE_PARAMETER
        assert inputs_on[kind][SPAN_LORA_SLOTS_BUFFER]["indexing"] == p.SUBMISSION_ROW
        assert inputs_on[kind][SPAN_LORA_SLOTS_BUFFER]["parameter"] == SPAN_LORA_SLOT_PARAMETER
        assert inputs_on[kind][SPAN_LORA_SCALES_BUFFER]["source"] == p.CORE_PARAMETER
        assert inputs_on[kind][SPAN_LORA_SCALES_BUFFER]["parameter"] == SPAN_LORA_SCALE_PARAMETER
    assert LORA_SLOTS_BUFFER not in inputs_on["vision"]
    assert SPAN_LORA_SLOTS_BUFFER not in inputs_on["vision"]

    # 3. DeepSeek41Parameters default-off preserves to_dict & manifest_parameters cleanly.
    p_default = DeepSeek41Parameters()
    assert not p_default.effective_dynamic_overlays
    assert p_default.lora_config is None
    d_default = p_default.to_dict()
    for k in ("lora_slots", "lora_max_rank", "lora_layers", "dynamic_overlays"):
        assert k not in d_default
    ctx_tp4 = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=4)
    m_default = {k for k, _, _ in p_default.manifest_parameters(ctx_tp4)}
    for k in ("lora_slots", "lora_max_rank", "lora_layers", "dynamic_overlays"):
        assert k not in m_default

    # 4. --lora-slots is decoupled from --dynamic-overlays; each accounts its own exact VRAM.
    p_lora = DeepSeek41Parameters(lora_slots=4, lora_max_rank=64, lora_layers="0-39")
    assert not p_lora.effective_dynamic_overlays
    assert p_lora.to_dict()["lora_slots"] == 4
    assert "dynamic_overlays" not in p_lora.to_dict()
    m_lora = dict((k, v) for k, _, v in p_lora.manifest_parameters(ctx_tp4))
    assert m_lora["lora_slots"] == 4
    assert m_lora["lora_max_rank"] == 64
    assert m_lora["lora_layers"] == "0-39"
    assert "dynamic_overlays" not in m_lora

    p_both = DeepSeek41Parameters(lora_slots=4, lora_max_rank=64, lora_layers="0-39", dynamic_overlays=True)
    assert p_both.effective_dynamic_overlays
    assert p_both.to_dict()["dynamic_overlays"] is True
    m_both = dict((k, v) for k, _, v in p_both.manifest_parameters(ctx_tp4))
    assert m_both["dynamic_overlays"] is True
    assert m_both["lora_slots"] == 4

    base_costs = RECIPE.ranks[4]
    costs_off = p_default.adjust_rank_costs(base_costs, ctx_tp4)
    costs_dyn = DeepSeek41Parameters(dynamic_overlays=True).adjust_rank_costs(base_costs, ctx_tp4)
    costs_lora = p_lora.adjust_rank_costs(base_costs, ctx_tp4)
    costs_both = p_both.adjust_rank_costs(base_costs, ctx_tp4)
    req_cap = request_capacity(p_lora.max_concurrency)
    untrusted_bytes = estimate_untrusted_spans_bytes(req_cap)
    dyn_bytes = estimate_dynamic_steering_bytes(request_capacity=req_cap) + estimate_lexotomy_bytes()
    expected_lora_bytes = p_lora.lora_config.estimate_device_bytes(
        world_size=4,
        row_shard_attention_layers=0,
        request_capacity=req_cap,
    )
    assert costs_dyn.graph_bytes - costs_off.graph_bytes == dyn_bytes + untrusted_bytes
    assert costs_lora.graph_bytes - costs_off.graph_bytes == expected_lora_bytes + untrusted_bytes
    assert costs_both.graph_bytes - costs_off.graph_bytes == dyn_bytes + expected_lora_bytes + untrusted_bytes

    # 5. SM103 validation rejects overlays (both LoRA-only and dynamic-overlays).
    sm103_gpu = SimpleNamespace(index=0, name="SM103", capability=(10, 3), total_bytes=180 << 30, free_bytes=170 << 30)
    with pytest.raises(UsageError, match="SM103"):
        p_lora.validate(ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=(sm103_gpu,), world_size=1))
    with pytest.raises(UsageError, match="SM103"):
        DeepSeek41Parameters(dynamic_overlays=True).validate(
            ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=(sm103_gpu,), world_size=1)
        )

    # 6. Bootstrap namespace and identity payload stay unchanged when disabled, separate when enabled.
    weights_stub = SimpleNamespace(steering=None)
    cfg_off = PreparationConfig(parameters=p_default, devices=(0, 1, 2, 3))
    cfg_lora = PreparationConfig(parameters=p_lora, devices=(0, 1, 2, 3))
    cfg_both = PreparationConfig(parameters=p_both, devices=(0, 1, 2, 3))
    assert build_forward_namespace(weights_stub, None, config=cfg_off) == {}
    ns_lora = build_forward_namespace(weights_stub, None, config=cfg_lora)
    assert "dynamic_overlays" not in ns_lora
    assert ns_lora["lora_overlay"] == (4, 64, 0, 39)
    ns_both = build_forward_namespace(weights_stub, None, config=cfg_both)
    assert ns_both["dynamic_overlays"] is True
    assert ns_both["lora_overlay"] == (4, 64, 0, 39)
    assert forward_namespace_exclude_for("vision") == ("steering",)
    assert forward_namespace_exclude_for("resume") == ("steering",)
    assert "lora_overlay" in forward_namespace_exclude_for("vision", config=cfg_lora)
    assert "dynamic_overlays" not in forward_namespace_exclude_for("vision", config=cfg_lora)
    assert "lora_overlay" in forward_namespace_exclude_for("vision", config=cfg_both)
    assert "dynamic_overlays" in forward_namespace_exclude_for("vision", config=cfg_both)
    assert "lora_overlay" in forward_namespace_exclude_for("resume", config=cfg_both)
    assert "dynamic_overlays" not in forward_namespace_exclude_for("resume", config=cfg_both)

    id_off = _preparation_identity_payload({}, [], world_size=4)
    id_on = _preparation_identity_payload({}, [], world_size=4, dynamic_overlays=True, lora_config=p_lora.lora_config)
    assert "dynamic_overlays" not in id_off
    assert "lora_overlay" not in id_off
    assert id_on["dynamic_overlays"] is True
    assert id_on["lora_overlay"] == {"slots": 4, "max_rank": 64, "layer_start": 0, "layer_end": 39}

    # 7. prepare_ds41_contract forwards lora_slots cleanly and stays unchanged when lora_slots=0.
    pool_stub = SimpleNamespace(
        pages={},
        layout=SimpleNamespace(
            row_bytes=64,
            region=lambda _name: SimpleNamespace(offset=0, nbytes=8),
        ),
        config=SimpleNamespace(text={"compress_ratios": [0] * 40}),
    )
    sigs = {
        "decode1": GraphSignature(
            "decode", 1, 1, ("token_ids", "lora_slots", "lora_scales", "span_lora_slots", "span_lora_scales")
        ),
        "vision576": GraphSignature("vision", 1, 576, ("vision_patches",)),
    }
    bufs_map = {
        "state_pool": torch.zeros((2, 64), dtype=torch.uint8),
        "request_pending_token": torch.zeros((2, 8), dtype=torch.uint8),
        "page_tables": torch.zeros((2, 4), dtype=torch.int32),
        "token_ids": torch.zeros((1,), dtype=torch.int32),
        "lora_slots": torch.full((4,), -1.0, dtype=torch.float32),
        "lora_scales": torch.zeros((4,), dtype=torch.float32),
        "span_lora_slots": torch.full((4,), -1.0, dtype=torch.float32),
        "span_lora_scales": torch.zeros((4,), dtype=torch.float32),
        "vision_patches": torch.zeros((576, 16), dtype=torch.bfloat16),
    }
    sigs_off = {
        "decode1": GraphSignature("decode", 1, 1, ("token_ids",)),
        "vision576": GraphSignature("vision", 1, 576, ("vision_patches",)),
    }
    contract_off = prepare_ds41_contract(
        sigs_off, bufs_map, pool_stub, page_tokens=128, draft_lag=None, lora_slots=0
    )
    assert not contract_off.get("core_parameters")
    contract_on = prepare_ds41_contract(
        sigs, bufs_map, pool_stub, page_tokens=128, draft_lag=None, lora_slots=4
    )
    assert [cp["name"] for cp in contract_on["core_parameters"]] == [
        LORA_SLOT_PARAMETER,
        LORA_SCALE_PARAMETER,
        SPAN_LORA_SLOT_PARAMETER,
        SPAN_LORA_SCALE_PARAMETER,
    ]
    assert contract_on["vision"]["feature_slots"] == 4  # Vision remains enabled.


def test_prepared_attention_prepare_projection_norm_skips_split_k_with_lora():
    """Verify PreparedAttention skips split_k_norm when LoRA covers layer, while keeping split_wo_wait."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=1, max_rank=16, layer_start=0, layer_end=0)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=4, **dims)

    attn = object.__new__(PreparedAttention)
    attn.lora_overlay = bufs
    attn.projections = {"qkv_a": object()}
    attn.norm_quant = object()
    attn.output_projection = SimpleNamespace(supports_split_wo_ab=lambda **kw: True)
    attn.fused_mxfp8_wo = False
    attn.prepare_projection_norm()
    assert attn.split_k_norm is False
    assert attn.fuse_window_writer is False
    assert attn.supports_split_wo_wait() is True


def test_staged_compile_bypasses_when_overlays_present():
    """Verify wrap_staged_forward returns forward untouched whenever any runtime overlay is bound."""
    from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
    from hyperflare_recipes.components.paged_generation import PreparedGeneration
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _decoder_has_runtime_overlays,
        wrap_staged_forward,
    )

    pol = SimpleNamespace(prefill=SimpleNamespace(staged_compile=True))

    clean_dec = SimpleNamespace(lora_overlay=None, dynamic_steering=None, lexotomy=None)
    assert _decoder_has_runtime_overlays(clean_dec) is False

    for overlay_attr in ("lora_overlay", "dynamic_steering", "lexotomy"):
        dec = SimpleNamespace(
            scoring=None,
            _offload_runtime=None,
            dfly2_indices=False,
            global_kv_index_layer=None,
            global_kv_index_state=None,
            row_shard_roce=False,
            row_shard_dma=False,
            encoder_only=False,
            packing=None,
            **{overlay_attr: object()},
        )
        assert _decoder_has_runtime_overlays(dec) is True
        gen_fwd = object.__new__(PreparedGeneration)
        gen_fwd.decoder = dec
        assert wrap_staged_forward(gen_fwd, kind="decode", name="decode1", policy=pol) is gen_fwd
        assert wrap_staged_forward(gen_fwd, kind="prefill", name="prefill128", policy=pol) is gen_fwd

        par_fwd = object.__new__(PreparedParallelDraftRound)
        par_fwd.decoder = dec
        par_fwd.proposal_only = False
        par_fwd.sparse_verification = False
        par_fwd.copy_drafting = False
        par_fwd.copy_only = False
        par_fwd.generate_proposals = True
        assert wrap_staged_forward(par_fwd, kind="speculative", name="spec2", policy=pol) is par_fwd

        packed_fwd = object.__new__(PreparedPackedSpeculativeRound)
        packed_fwd.target = SimpleNamespace(decoder=dec, copy_drafting=False, copy_only=False)
        packed_fwd.source = SimpleNamespace(copy_drafting=False, copy_only=False)
        packed_fwd._can_defer_early_prefetch = False
        packed_fwd.copy_drafting = False
        packed_fwd.copy_only = False
        assert wrap_staged_forward(packed_fwd, kind="speculative", name="packed4", policy=pol) is packed_fwd


def test_fused_dual_qkv_and_shared_w13_and_mxfp8_wo_a_parity():
    """Verify fused apply_lora_qkv_a, apply_lora_shared_w13, swizzled scale_mma, and MXFP8 wo_a parity."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=2, max_rank=16, layer_start=0, layer_end=0)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=4, **dims)
    gen = torch.Generator().manual_seed(808)
    r, alpha = 8, 16.0
    peft_scale = alpha / r

    full_q_out = dims["num_heads"] * dims["head_dim"]
    full_o_mid = dims["o_groups"] * dims["o_lora_rank"]
    a_qa, b_qa = _make_peft_pair(dims["hidden_size"], dims["q_lora_rank"], r, gen, scale=0.05)
    a_kv, b_kv = _make_peft_pair(dims["hidden_size"], dims["kv_dim"], r, gen, scale=0.05)
    a_w1, b_w1 = _make_peft_pair(dims["hidden_size"], dims["shared_intermediate"], r, gen, scale=0.05)
    a_w3, b_w3 = _make_peft_pair(dims["hidden_size"], dims["shared_intermediate"], r, gen, scale=0.05)
    a_oa, b_oa = _make_peft_pair(full_q_out, full_o_mid, r, gen, scale=0.05)
    a_ob, b_ob = _make_peft_pair(full_o_mid, dims["hidden_size"], r, gen, scale=0.05)
    load_peft_lora_into_slot(
        bufs,
        0,
        {
            "layers.0.attn.linears.wq_a.lora_A.weight": a_qa,
            "layers.0.attn.linears.wq_a.lora_B.weight": b_qa,
            "layers.0.attn.linears.wkv.lora_A.weight": a_kv,
            "layers.0.attn.linears.wkv.lora_B.weight": b_kv,
            "layers.0.ffn.shared_experts.w1.lora_A.weight": a_w1,
            "layers.0.ffn.shared_experts.w1.lora_B.weight": b_w1,
            "layers.0.ffn.shared_experts.w3.lora_A.weight": a_w3,
            "layers.0.ffn.shared_experts.w3.lora_B.weight": b_w3,
            "layers.0.attn.linears.wo_a.lora_A.weight": a_oa,
            "layers.0.attn.linears.wo_a.lora_B.weight": b_oa,
            "layers.0.attn.linears.wo_b.lora_A.weight": a_ob,
            "layers.0.attn.linears.wo_b.lora_B.weight": b_ob,
        },
        {"r": r, "lora_alpha": alpha},
    )

    rows = 4
    slots = torch.tensor([0, -1, 0, 0], dtype=torch.int32)
    scales = torch.tensor([1.0, 1.0, 0.0, -0.75], dtype=torch.float32)

    # 1. apply_lora_qkv_a with MXFP8 swizzled scale_mma (matching attn_hc_emit_mxfp8 write_bf16=False).
    x_bf16 = torch.randn((rows, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    x_q, x_sr = _quantize_mxfp8_rowmajor(x_bf16)
    x_smma = _pack_swizzled_scale_mma(x_sr)
    proj_base = torch.randn((rows, dims["q_lora_rank"] + dims["kv_dim"]), generator=gen, dtype=torch.bfloat16)
    proj_out = proj_base.clone()
    apply_lora_qkv_a(proj_out, x_q, bufs, 0, slots, scales, x_scale_mma=x_smma)
    assert torch.equal(_bf16_bits(proj_out[1]), _bf16_bits(proj_base[1]))
    assert torch.equal(_bf16_bits(proj_out[2]), _bf16_bits(proj_base[2]))
    proj_ref = proj_base.clone()
    apply_lora_linear(proj_ref[:, : dims["q_lora_rank"]], x_q, bufs, 0, PROJ_WQ_A, slots, scales, x_scale_rows=x_sr)
    apply_lora_linear(proj_ref[:, dims["q_lora_rank"] :], x_q, bufs, 0, PROJ_WKV, slots, scales, x_scale_rows=x_sr)
    assert torch.equal(_bf16_bits(proj_out), _bf16_bits(proj_ref))

    # 2. apply_lora_shared_w13 with BF16 and MXFP8 swizzled scale_mma.
    gu_base = torch.randn((rows, 2 * dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16)
    gu_out = gu_base.clone()
    apply_lora_shared_w13(gu_out, x_q, bufs, 0, slots, scales, x_scale_mma=x_smma)
    gu_ref = gu_base.clone()
    apply_lora_linear(gu_ref[:, : dims["shared_intermediate"]], x_q, bufs, 0, PROJ_SHARED_W1, slots, scales, x_scale_rows=x_sr)
    apply_lora_linear(gu_ref[:, dims["shared_intermediate"] :], x_q, bufs, 0, PROJ_SHARED_W3, slots, scales, x_scale_rows=x_sr)
    assert torch.equal(_bf16_bits(gu_out), _bf16_bits(gu_ref))

    # 3. Grouped 3D MXFP8 x_q [M, GW, G] (fused_mxfp8_wo and mla_fuses_mxfp8_wo pre_wo_a path).
    groups = dims["o_groups"]
    gw = full_q_out // groups
    x_inv_bf16 = torch.randn((rows, groups, gw), generator=gen, dtype=torch.bfloat16)
    xq_list, sr_list, smma_list = [], [], []
    for g in range(groups):
        q_g, sr_g = _quantize_mxfp8_rowmajor(x_inv_bf16[:, g, :])
        smma_g = _pack_swizzled_scale_mma(sr_g)
        xq_list.append(q_g)
        sr_list.append(sr_g[0])
        smma_list.append(smma_g)
    # Physical [G, M, GW] -> logical strided [M, GW, G] matching b12x MXFP8Rows!
    x_q_3d = torch.stack(xq_list, dim=0).permute(1, 2, 0)
    x_sr_3d = torch.stack(sr_list, dim=0)
    x_smma_6d = torch.cat(smma_list, dim=5)

    w_ob_bf16 = torch.randn((dims["hidden_size"], full_o_mid), generator=gen, dtype=torch.bfloat16) * 0.1
    w_ob_q, w_ob_sc = _quantize_mxfp8_rowmajor(w_ob_bf16)
    w_ob_smma = _pack_swizzled_scale_mma(w_ob_sc)
    wo_b_obj = SimpleNamespace(values=w_ob_q, scale_rows=None, scale_mma=w_ob_smma)
    mid_base = torch.randn((rows, full_o_mid), generator=gen, dtype=torch.bfloat16)
    wo_base = torch.randn((rows, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)

    # 3a. fused_mxfp8_wo path (attended_mxfp8=(x_q_3d, x_sr_3d, x_smma_6d)).
    out_fused = wo_base.clone()
    apply_lora_wo_ab(
        out_fused, None, bufs, 0, slots, scales,
        mid_bf16=mid_base, wo_b_weight=wo_b_obj,
        attended_mxfp8=(x_q_3d, x_sr_3d, x_smma_6d),
    )
    # 3b. mla_fuses_mxfp8_wo path (compute h_a before alias_tmp_q overwrites x_q, then apply).
    h_a_pre = compute_lora_wo_a_mxfp8_hidden(x_q_3d, None, x_smma_6d, bufs, 0, slots, scales)
    out_pre = wo_base.clone()
    apply_lora_wo_ab(
        out_pre, None, bufs, 0, slots, scales,
        mid_bf16=mid_base, wo_b_weight=wo_b_obj,
        precomputed_wo_a_h=h_a_pre,
    )
    assert torch.equal(_bf16_bits(out_fused), _bf16_bits(out_pre))
    assert torch.equal(_bf16_bits(out_fused[1]), _bf16_bits(wo_base[1]))
    assert torch.equal(_bf16_bits(out_fused[2]), _bf16_bits(wo_base[2]))

    # Compare against dense BF16 attended (no angles -> already inv-RoPE'd).
    out_dense_ref = wo_base.clone()
    apply_lora_wo_ab(
        out_dense_ref,
        x_inv_bf16.reshape(rows, dims["num_heads"], dims["head_dim"]),
        bufs, 0, slots, scales,
        layer_angles=None, mid_bf16=mid_base, wo_b_weight=wo_b_obj,
    )
    assert torch.allclose(out_fused.float(), out_dense_ref.float(), atol=8e-2, rtol=4e-2)


def test_concurrent_shared_expert_lora_on_aux_stream(monkeypatch):
    """Verify _run_shared_expert applies shared_w1/w3/w2 LoRA in phase=0 and split phase=1/2."""
    from hyperflare_recipes.components import expert_overlap, sm103_projection

    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=1, max_rank=16, layer_start=0, layer_end=0)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=4, **dims)
    gen = torch.Generator().manual_seed(616)
    r, alpha = 8, 16.0

    w1 = torch.randn((dims["shared_intermediate"], dims["hidden_size"]), generator=gen, dtype=torch.bfloat16) * 0.1
    w3 = torch.randn((dims["shared_intermediate"], dims["hidden_size"]), generator=gen, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn((dims["hidden_size"], dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16) * 0.1
    w13 = torch.cat((w1, w3), dim=0)

    a1, b1 = _make_peft_pair(dims["hidden_size"], dims["shared_intermediate"], r, gen, scale=0.05)
    a3, b3 = _make_peft_pair(dims["hidden_size"], dims["shared_intermediate"], r, gen, scale=0.05)
    a2, b2 = _make_peft_pair(dims["shared_intermediate"], dims["hidden_size"], r, gen, scale=0.05)
    load_peft_lora_into_slot(
        bufs,
        0,
        {
            "layers.0.ffn.shared_experts.w1.lora_A.weight": a1,
            "layers.0.ffn.shared_experts.w1.lora_B.weight": b1,
            "layers.0.ffn.shared_experts.w3.lora_A.weight": a3,
            "layers.0.ffn.shared_experts.w3.lora_B.weight": b3,
            "layers.0.ffn.shared_experts.w2.lora_A.weight": a2,
            "layers.0.ffn.shared_experts.w2.lora_B.weight": b2,
        },
        {"r": r, "lora_alpha": alpha},
    )

    monkeypatch.setattr(expert_overlap, "is_fused_swiglu_down_plan", lambda _p: False)
    monkeypatch.setattr(sm103_projection, "bf16_out", lambda src, w, out, _p, **kw: out.copy_((src.float() @ w.float().t()).to(torch.bfloat16)))
    import b12x.preparation.types as b12x_types
    monkeypatch.setattr(b12x_types, "plan_from_handle", lambda _h: SimpleNamespace(component_id=-1))
    monkeypatch.setattr(
        torch.ops.b12x,
        "hyperconnection_swiglu",
        lambda gu, inter, limit, round_silu, _p: inter.copy_(
            _swiglu_cpu(gu, swiglu_limit=limit, round_silu=round_silu).to(torch.bfloat16)
        ),
        raising=False,
    )

    rows = 3
    x = torch.randn((rows, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    slots = torch.tensor([0, -1, 0], dtype=torch.int32)
    scales = torch.tensor([1.0, 1.0, -0.5], dtype=torch.float32)

    def _run_phase(phases):
        gu = torch.empty((rows, 2 * dims["shared_intermediate"]), dtype=torch.bfloat16)
        inter = torch.empty((rows, dims["shared_intermediate"]), dtype=torch.bfloat16)
        proj = torch.empty((rows, dims["hidden_size"]), dtype=torch.bfloat16)
        ws = torch.empty((0,), dtype=torch.uint8)
        for ph in phases:
            expert_overlap._run_shared_expert(
                x, [w13, w2], [None, None], [None, None], [None, None], [0, 0],
                [gu, inter, proj], ws, [1, 2, 3], "swiglu", float("inf"), False,
                None, [], [0, 0, 0], [0, 0], phase=ph,
                lora_ctx=(bufs, 0, slots, scales),
            )
        return proj

    out_p0 = _run_phase((0,))
    out_split = _run_phase((1, 2))
    assert torch.equal(_bf16_bits(out_p0), _bf16_bits(out_split))

    ref = torch.empty((rows, dims["hidden_size"]), dtype=torch.float32)
    for m in range(rows):
        s = (scales[m].item() * (alpha / r)) if slots[m] == 0 else 0.0
        g = x[m : m + 1].float() @ (w1.float() + s * (b1.float() @ a1.float())).t()
        u = x[m : m + 1].float() @ (w3.float() + s * (b3.float() @ a3.float())).t()
        act = _swiglu_cpu(torch.cat((g, u), dim=1).to(torch.bfloat16), round_silu=False)
        ref[m] = (act @ (w2.float() + s * (b2.float() @ a2.float())).t())[0]
    assert torch.allclose(out_p0.float(), ref, atol=4e-2, rtol=2e-2)


def test_row_shard_dma_decollide_qb_and_shard_inputs_none_fallback():
    """Verify row-sharded DMA applies wq_b LoRA on decollide_l0_qb_h2d and shard_inputs=None fallback."""
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer

    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=1, max_rank=16, layer_start=0, layer_end=0)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=8, **dims)
    gen = torch.Generator().manual_seed(919)

    full_q_out = dims["num_heads"] * dims["head_dim"]
    a_qb, b_qb = _make_peft_pair(dims["q_lora_rank"], full_q_out, 8, gen, scale=0.05)
    load_peft_lora_into_slot(
        bufs,
        0,
        {
            "layers.0.attn.linears.wq_b.lora_A.weight": a_qb,
            "layers.0.attn.linears.wq_b.lora_B.weight": b_qb,
        },
        {"r": 8, "lora_alpha": 16.0},
    )

    # Verify shard_inputs=None resolves shard_lora_a/b via index_select(lora_params, 0, shard_rows_a/b).
    tokens = 8
    h = 4
    s_tok = 2
    shard_rows_a = torch.tensor([1, 3], dtype=torch.int64)
    shard_rows_b = torch.tensor([5, 7], dtype=torch.int64)
    all_slots = torch.tensor([-1, 0, -1, 0, -1, 0, -1, -1], dtype=torch.int32)
    all_scales = torch.tensor([0.0, 1.0, 0.0, -0.5, 0.0, 0.75, 0.0, 0.0], dtype=torch.float32)

    q_low = torch.randn((s_tok, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    angles = _make_split_angles(s_tok, seed=71)
    q_base = torch.randn((s_tok, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)

    attn = object.__new__(PreparedAttention)
    attn.lora_overlay = bufs
    attn.layer = 0
    attn.angles = SimpleNamespace(split=True)
    attn.mla_fused_q_rope = False
    attn._lora_full_attn = False

    # Simulate decollide_l0_qb_h2d calling _apply_qb_lora before clearing q_low_a.
    shard_lora_a = (torch.index_select(all_slots, 0, shard_rows_a), torch.index_select(all_scales, 0, shard_rows_a))
    shard_lora_b = (torch.index_select(all_slots, 0, shard_rows_b), torch.index_select(all_scales, 0, shard_rows_b))
    q_a = q_base.clone()
    attn._apply_qb_lora(q_a, q_low, angles, shard_lora_a)
    q_ref = q_base.clone()
    apply_lora_q_b(q_ref, q_low, bufs, 0, shard_lora_a[0], shard_lora_a[1], fused_rope=True, layer_angles=angles)
    assert torch.equal(_bf16_bits(q_a), _bf16_bits(q_ref))

    # Row 1 of shard_lora_b has slot=-1 -> must be 0-ULP untouched; row 0 (slot=0, scale=0.75) adapted.
    q_b = q_base.clone()
    attn._apply_qb_lora(q_b, q_low, angles, shard_lora_b)
    assert torch.equal(_bf16_bits(q_b[1]), _bf16_bits(q_base[1]))
    assert not torch.equal(_bf16_bits(q_b[0]), _bf16_bits(q_base[0]))
    assert PreparedLayer is not None


def test_peft_aliases_language_model_prefix_and_rank_mismatch_validation():
    """Verify shared-expert aliases, language_model. prefix, omitted r default, and r mismatch error."""
    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=1, max_rank=64, layer_start=0, layer_end=0)
    gen = torch.Generator().manual_seed(2026)
    r = 16
    alpha = 48.0

    # 1. All 6 shared-expert aliases + language_model. prefix pack cleanly.
    alias_sets = (
        (
            ("language_model.model.layers.0.ffn.shared_experts.gate_proj", dims["hidden_size"], dims["shared_intermediate"], PROJ_SHARED_W1),
            ("base_model.model.language_model.layers.0.ffn.shared_experts.up_proj", dims["hidden_size"], dims["shared_intermediate"], PROJ_SHARED_W3),
            ("model.language_model.model.layers.0.ffn.shared_experts.down_proj", dims["shared_intermediate"], dims["hidden_size"], PROJ_SHARED_W2),
        ),
        (
            ("language_model.layers.0.mlp.shared_experts.w1", dims["hidden_size"], dims["shared_intermediate"], PROJ_SHARED_W1),
            ("base_model.model.model.language_model.layers.0.mlp.shared_experts.w3", dims["hidden_size"], dims["shared_intermediate"], PROJ_SHARED_W3),
            ("layers.0.mlp.shared_experts.w2", dims["shared_intermediate"], dims["hidden_size"], PROJ_SHARED_W2),
        ),
    )
    for alias_group in alias_sets:
        tensors = {}
        for prefix, in_d, out_d, _ in alias_group:
            a, b = _make_peft_pair(in_d, out_d, r, gen, scale=0.05)
            tensors[f"{prefix}.lora_A.weight"] = a
            tensors[f"{prefix}.lora_B.weight"] = b
        # Omitted "r" must default to eff_rank (16), NOT config.max_rank (64)!
        packed = pack_peft_lora_for_rank(tensors, {"lora_alpha": alpha}, config=cfg, rank=0, world_size=1, **dims)
        for _, _, _, pid in alias_group:
            assert int(packed["lora_active_mask"][0, pid].item()) == r
            assert packed["lora_slot_peft_scale"][0, pid].item() == pytest.approx(alpha / r)
        # Omitted "r" and "lora_alpha" defaults to scale = 1.0 (alpha == r).
        packed_unit = pack_peft_lora_for_rank(tensors, {}, config=cfg, rank=0, world_size=1, **dims)
        assert packed_unit["lora_slot_peft_scale"][0, PROJ_SHARED_W1].item() == pytest.approx(1.0)
        # Explicit cfg_r != eff_rank must raise ValueError.
        with pytest.raises(ValueError, match="rank mismatch"):
            pack_peft_lora_for_rank(tensors, {"r": 32, "lora_alpha": alpha}, config=cfg, rank=0, world_size=1, **dims)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")
def test_triton_kernels_interpret_parity_and_zero_ulp():
    """Execute every LoRA Triton kernel on CPU via TRITON_INTERPRET=1 and prove parity with CPU ref."""
    from hyperflare_recipes.components.lora_overlay import (
        _lora_dual_stage1_kernel,
        _lora_dual_stage2_add_kernel,
        _lora_inv_rope_stage1_kernel,
        _lora_stage1_kernel,
        _lora_stage2_add_kernel,
        _lora_stage2_rope_add_kernel,
        _lora_stage2_write_kernel,
        _lora_swiglu_stage1_kernel,
        _lora_wo_a_mxfp8_stage1_kernel,
        _lora_wo_b_stage1_kernel,
        _lora_wob_mxfp8_delta_add_kernel,
    )

    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=2, max_rank=16, layer_start=0, layer_end=1)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=4, **dims)
    gen = torch.Generator().manual_seed(707)

    r = 8
    alpha = 16.0
    full_q_out = dims["num_heads"] * dims["head_dim"]
    full_o_mid = dims["o_groups"] * dims["o_lora_rank"]
    peft_tensors = {}
    for suffix, in_d, out_d in (
        ("attn.linears.wq_a", dims["hidden_size"], dims["q_lora_rank"]),
        ("attn.linears.wq_b", dims["q_lora_rank"], full_q_out),
        ("attn.linears.wo_a", full_q_out, full_o_mid),
        ("attn.linears.wo_b", full_o_mid, dims["hidden_size"]),
        ("ffn.shared_experts.w2", dims["shared_intermediate"], dims["hidden_size"]),
    ):
        a, b = _make_peft_pair(in_d, out_d, r, gen, scale=0.05)
        peft_tensors[f"layers.0.{suffix}.lora_A.weight"] = a
        peft_tensors[f"layers.0.{suffix}.lora_B.weight"] = b
    load_peft_lora_into_slot(bufs, 0, peft_tensors, {"r": r, "lora_alpha": alpha})

    rows = 3
    slots = torch.tensor([0, -1, 0], dtype=torch.int32)
    scales = torch.tensor([1.0, 1.0, -0.5], dtype=torch.float32)

    # 1. _lora_stage1_kernel + _lora_stage2_add_kernel (BF16 and MXFP8 input).
    x = torch.randn((rows, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    base_y = torch.randn((rows, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    y_ref = base_y.clone()
    apply_lora_linear(y_ref, x, bufs, 0, PROJ_WQ_A, slots, scales)

    y_tri = base_y.clone()
    h_buf = torch.empty((rows, 16), dtype=torch.float32)
    _lora_stage1_kernel[(rows,)](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, x, bufs.lora_global_active, bufs.lora_wq_a_a, h_buf,
        x.stride(0), 0, bufs.lora_wq_a_a.stride(0), bufs.lora_wq_a_a.stride(1), bufs.lora_wq_a_a.stride(2),
        bufs.lora_active_mask.stride(0), h_buf.stride(0), 0, 0, PROJ_WQ_A,
        NUM_SLOTS=2, K_IN=dims["hidden_size"], BLOCK_K=128, BLOCK_R=16, HAS_X_SCALE=False,
    )
    _lora_stage2_add_kernel[(rows, triton.cdiv(dims["q_lora_rank"], 64))](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, h_buf, bufs.lora_wq_a_b, y_tri,
        h_buf.stride(0), bufs.lora_wq_a_b.stride(0), bufs.lora_wq_a_b.stride(1), bufs.lora_wq_a_b.stride(2),
        y_tri.stride(0), bufs.lora_active_mask.stride(0), 0, 0, PROJ_WQ_A,
        NUM_SLOTS=2, N_OUT=dims["q_lora_rank"], BLOCK_R=16, BLOCK_N=64,
    )
    assert torch.allclose(y_tri.float(), y_ref.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(_bf16_bits(y_tri[1]), _bf16_bits(base_y[1]))  # inactive row 0-ULP

    # 2. _lora_stage2_rope_add_kernel.
    angles = _make_split_angles(rows, seed=55)
    q_low = torch.randn((rows, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    q_base = torch.randn((rows, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    q_ref = q_base.clone()
    apply_lora_q_b(q_ref, q_low, bufs, 0, slots, scales, fused_rope=True, layer_angles=angles)
    q_tri = q_base.clone()
    h_q = torch.empty((rows, 16), dtype=torch.float32)
    _lora_stage1_kernel[(rows,)](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, q_low, bufs.lora_global_active, bufs.lora_wq_b_a, h_q,
        q_low.stride(0), 0, bufs.lora_wq_b_a.stride(0), bufs.lora_wq_b_a.stride(1), bufs.lora_wq_b_a.stride(2),
        bufs.lora_active_mask.stride(0), h_q.stride(0), 0, 0, PROJ_WQ_B,
        NUM_SLOTS=2, K_IN=dims["q_lora_rank"], BLOCK_K=128, BLOCK_R=16, HAS_X_SCALE=False,
    )
    _lora_stage2_rope_add_kernel[(rows, dims["num_heads"])](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, h_q, bufs.lora_wq_b_b, angles, q_tri,
        h_q.stride(0), bufs.lora_wq_b_b.stride(0), bufs.lora_wq_b_b.stride(1), bufs.lora_wq_b_b.stride(2),
        angles.stride(0), q_tri.stride(0), q_tri.stride(1), bufs.lora_active_mask.stride(0),
        0, 0, PROJ_WQ_B,
        NUM_SLOTS=2, HEAD_DIM=dims["head_dim"], NOPE_DIM=dims["head_dim"] - 64, ROPE_DIM=64,
        SPLIT_ANGLES=True, BLOCK_R=16, BLOCK_NOPE=64,
    )
    assert torch.allclose(q_tri.float(), q_ref.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(_bf16_bits(q_tri[1]), _bf16_bits(q_base[1]))

    # 3. _lora_swiglu_stage1_kernel + _lora_stage2_add_kernel.
    gu = torch.randn((rows, 2 * dims["shared_intermediate"]), generator=gen, dtype=torch.bfloat16)
    down_base = torch.randn((rows, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)
    down_ref = down_base.clone()
    apply_lora_swiglu_down(down_ref, gu, bufs, 0, slots, scales, swiglu_limit=7.0, round_silu=True)
    down_tri = down_base.clone()
    h_s = torch.empty((rows, 16), dtype=torch.float32)
    _lora_swiglu_stage1_kernel[(rows,)](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, gu, bufs.lora_shared_w2_a, h_s,
        gu.stride(0), bufs.lora_shared_w2_a.stride(0), bufs.lora_shared_w2_a.stride(1), bufs.lora_shared_w2_a.stride(2),
        bufs.lora_active_mask.stride(0), h_s.stride(0), 0, PROJ_SHARED_W2, 7.0, 1.0, 0.0,
        NUM_SLOTS=2, WIDTH=dims["shared_intermediate"], BLOCK_K=128, BLOCK_R=16,
        HAS_LIMIT=True, ROUND_SILU=True, CLAMP_AFTER_SILU=False, HAS_ALPHA=False, HAS_BETA=False,
    )
    _lora_stage2_add_kernel[(rows, triton.cdiv(dims["hidden_size"], 64))](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, h_s, bufs.lora_shared_w2_b, down_tri,
        h_s.stride(0), bufs.lora_shared_w2_b.stride(0), bufs.lora_shared_w2_b.stride(1), bufs.lora_shared_w2_b.stride(2),
        down_tri.stride(0), bufs.lora_active_mask.stride(0), 0, 0, PROJ_SHARED_W2,
        NUM_SLOTS=2, N_OUT=dims["hidden_size"], BLOCK_R=16, BLOCK_N=64,
    )
    assert torch.allclose(down_tri.float(), down_ref.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(_bf16_bits(down_tri[1]), _bf16_bits(down_base[1]))

    # 4. Composite wo_a + wo_b Triton kernels (_lora_inv_rope_stage1, _lora_stage2_write, _lora_wob_mxfp8_delta_add, _lora_wo_b_stage1).
    attended = torch.randn((rows, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    mid_base = torch.randn((rows, full_o_mid), generator=gen, dtype=torch.bfloat16)
    w_ob_bf16 = torch.randn((dims["hidden_size"], full_o_mid), generator=gen, dtype=torch.bfloat16) * 0.1
    w_ob_q, w_ob_sc = _quantize_mxfp8_rowmajor(w_ob_bf16)
    w_ob_smma = _pack_swizzled_scale_mma(w_ob_sc)
    w_ob_flat = w_ob_smma.permute(5, 2, 4, 0, 1, 3).contiguous().reshape(-1)
    wo_base = torch.randn((rows, dims["hidden_size"]), generator=gen, dtype=torch.bfloat16)

    wo_ref = wo_base.clone()
    apply_lora_wo_ab(
        wo_ref, attended, bufs, 0, slots, scales,
        layer_angles=angles, split_angles=True, mid_bf16=mid_base,
        wo_b_weight=SimpleNamespace(values=w_ob_q, scale_rows=None, scale_mma=w_ob_smma),
    )

    wo_tri = wo_base.clone()
    h_a = torch.empty((rows, 16), dtype=torch.float32)
    _lora_inv_rope_stage1_kernel[(rows,)](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, attended, angles, bufs.lora_wo_a_a, h_a,
        attended.stride(0), attended.stride(1), angles.stride(0),
        bufs.lora_wo_a_a.stride(0), bufs.lora_wo_a_a.stride(1), bufs.lora_wo_a_a.stride(2),
        bufs.lora_active_mask.stride(0), h_a.stride(0), 0, 0, PROJ_WO_A,
        NUM_SLOTS=2, NUM_HEADS=dims["num_heads"], HEAD_DIM=dims["head_dim"],
        NOPE_DIM=dims["head_dim"] - 64, SPLIT_ANGLES=True, HAS_ANGLES=True,
        BLOCK_R=16, BLOCK_NOPE=64,
    )
    dm = torch.empty((rows, full_o_mid), dtype=torch.bfloat16)
    _lora_stage2_write_kernel[(rows, triton.cdiv(full_o_mid, 64))](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, h_a, bufs.lora_wo_a_b, dm,
        h_a.stride(0), bufs.lora_wo_a_b.stride(0), bufs.lora_wo_a_b.stride(1), bufs.lora_wo_a_b.stride(2),
        dm.stride(0), bufs.lora_active_mask.stride(0), 0, 0, PROJ_WO_A,
        NUM_SLOTS=2, N_OUT=full_o_mid, BLOCK_R=16, BLOCK_N=64,
    )
    _lora_wob_mxfp8_delta_add_kernel[(rows, triton.cdiv(dims["hidden_size"], 32))](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, dm, w_ob_q, w_ob_flat, wo_tri,
        dm.stride(0), w_ob_q.stride(0), 0, wo_tri.stride(0),
        bufs.lora_active_mask.stride(0), 0, PROJ_WO_A,
        NUM_SLOTS=2, HIDDEN=dims["hidden_size"], MID_DIM=full_o_mid,
        K_TILES=int(w_ob_smma.shape[4]), SWIZZLED_SCALE=True, BLOCK_N=32, BLOCK_K=64,
    )
    h_b = torch.empty((rows, 16), dtype=torch.float32)
    _lora_wo_b_stage1_kernel[(rows,)](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, mid_base, bufs.lora_global_active, dm, bufs.lora_wo_b_a, h_b,
        mid_base.stride(0), mid_base.stride(1), 0, 0, dm.stride(0),
        bufs.lora_wo_b_a.stride(0), bufs.lora_wo_b_a.stride(1), bufs.lora_wo_b_a.stride(2),
        bufs.lora_active_mask.stride(0), h_b.stride(0), 0, 0,
        NUM_SLOTS=2, MID_DIM=full_o_mid, GROUP_RANK=full_o_mid, MID_K_TILES=0,
        MID_MODE=0, HAS_DELTA_MID=True, BLOCK_K=128, BLOCK_R=16,
    )
    _lora_stage2_add_kernel[(rows, triton.cdiv(dims["hidden_size"], 64))](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, h_b, bufs.lora_wo_b_b, wo_tri,
        h_b.stride(0), bufs.lora_wo_b_b.stride(0), bufs.lora_wo_b_b.stride(1), bufs.lora_wo_b_b.stride(2),
        wo_tri.stride(0), bufs.lora_active_mask.stride(0), 0, 0, PROJ_WO_B,
        NUM_SLOTS=2, N_OUT=dims["hidden_size"], BLOCK_R=16, BLOCK_N=64,
    )
    # Composite wo_ab performs two sequential BF16 stores (stage B + stage D), and
    # Triton's CPU interpreter truncates FP32->BF16 toward zero (1 ULP per store).
    assert torch.allclose(wo_tri.float(), wo_ref.float(), atol=4e-2, rtol=2e-2)
    assert torch.equal(_bf16_bits(wo_tri[1]), _bf16_bits(wo_base[1]))

    # 5. Fused dual kernels (_lora_dual_stage1_kernel + _lora_dual_stage2_add_kernel) with swizzled scale_mma.
    a_kv, b_kv = _make_peft_pair(dims["hidden_size"], dims["kv_dim"], r, gen, scale=0.05)
    peft_tensors["layers.0.attn.linears.wkv.lora_A.weight"] = a_kv
    peft_tensors["layers.0.attn.linears.wkv.lora_B.weight"] = b_kv
    load_peft_lora_into_slot(bufs, 0, peft_tensors, {"r": r, "lora_alpha": alpha})
    x_q, x_sr = _quantize_mxfp8_rowmajor(x)
    x_smma = _pack_swizzled_scale_mma(x_sr)
    x_smma_flat = x_smma.permute(5, 2, 4, 0, 1, 3).contiguous().reshape(-1)
    qkv_base = torch.randn((rows, dims["q_lora_rank"] + dims["kv_dim"]), generator=gen, dtype=torch.bfloat16)
    qkv_ref = qkv_base.clone()
    apply_lora_qkv_a(qkv_ref, x_q, bufs, 0, slots, scales, x_scale_mma=x_smma)
    qkv_tri = qkv_base.clone()
    h0 = torch.empty((rows, 16), dtype=torch.float32)
    h1 = torch.empty((rows, 16), dtype=torch.float32)
    _lora_dual_stage1_kernel[(rows,)](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, x_q, x_smma_flat, bufs.lora_wq_a_a, bufs.lora_wkv_a, h0, h1,
        x_q.stride(0), 0,
        bufs.lora_wq_a_a.stride(0), bufs.lora_wq_a_a.stride(1), bufs.lora_wq_a_a.stride(2),
        bufs.lora_wkv_a.stride(0), bufs.lora_wkv_a.stride(1), bufs.lora_wkv_a.stride(2),
        bufs.lora_active_mask.stride(0), h0.stride(0), h1.stride(0), 0, PROJ_WQ_A, PROJ_WKV,
        NUM_SLOTS=2, K_IN=dims["hidden_size"], BLOCK_K=128, BLOCK_R=16,
        HAS_X_SCALE=True, SWIZZLED_X_SCALE=True, X_K_TILES=int(x_smma.shape[4]),
    )
    _lora_dual_stage2_add_kernel[(rows, triton.cdiv(dims["q_lora_rank"] + dims["kv_dim"], 64))](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, h0, h1, bufs.lora_wq_a_b, bufs.lora_wkv_b, qkv_tri,
        h0.stride(0), h1.stride(0),
        bufs.lora_wq_a_b.stride(0), bufs.lora_wq_a_b.stride(1), bufs.lora_wq_a_b.stride(2),
        bufs.lora_wkv_b.stride(0), bufs.lora_wkv_b.stride(1), bufs.lora_wkv_b.stride(2),
        qkv_tri.stride(0), bufs.lora_active_mask.stride(0), 0, PROJ_WQ_A, PROJ_WKV,
        NUM_SLOTS=2, N_OUT_0=dims["q_lora_rank"], N_OUT_1=dims["kv_dim"], BLOCK_R=16, BLOCK_N=64,
    )
    assert torch.allclose(qkv_tri.float(), qkv_ref.float(), atol=2e-2, rtol=1e-2)
    assert torch.equal(_bf16_bits(qkv_tri[1]), _bf16_bits(qkv_base[1]))

    # 6. Grouped 3D MXFP8 _lora_wo_a_mxfp8_stage1_kernel parity vs CPU reference.
    groups = dims["o_groups"]
    gw = full_q_out // groups
    x_inv = torch.randn((rows, groups, gw), generator=gen, dtype=torch.bfloat16)
    xq_l, smma_l = [], []
    for g in range(groups):
        qg, srg = _quantize_mxfp8_rowmajor(x_inv[:, g, :])
        xq_l.append(qg)
        smma_l.append(_pack_swizzled_scale_mma(srg))
    x_q_3d = torch.stack(xq_l, dim=0).permute(1, 2, 0)
    x_smma_6d = torch.cat(smma_l, dim=5)
    x_smma_6d_flat = x_smma_6d.permute(5, 2, 4, 0, 1, 3).contiguous().reshape(-1)
    h_a_ref = compute_lora_wo_a_mxfp8_hidden(x_q_3d, None, x_smma_6d, bufs, 0, slots, scales)
    h_a_tri = torch.zeros((rows, 16), dtype=torch.float32)
    _lora_wo_a_mxfp8_stage1_kernel[(rows,)](
        bufs.lora_global_active, bufs.lora_active_mask, bufs.lora_slot_peft_scale,
        slots, scales, x_q_3d, x_smma_6d_flat, bufs.lora_wo_a_a, h_a_tri,
        x_q_3d.stride(0), x_q_3d.stride(1), x_q_3d.stride(2), 0, 0,
        bufs.lora_wo_a_a.stride(0), bufs.lora_wo_a_a.stride(1), bufs.lora_wo_a_a.stride(2),
        bufs.lora_active_mask.stride(0), h_a_tri.stride(0), 0, 0,
        NUM_SLOTS=2, GROUPS=groups, GROUP_WIDTH=gw,
        X_M_TILES=int(x_smma_6d.shape[2]), X_K_TILES=int(x_smma_6d.shape[4]),
        SWIZZLED_SCALE=True, BLOCK_K=128, BLOCK_R=16,
    )
    assert torch.allclose(h_a_tri[:, :r], h_a_ref[:, :r], atol=1e-4, rtol=1e-4)
    assert torch.equal(h_a_tri[1], torch.zeros((16,), dtype=torch.float32))


def test_physical_6d_scale_mma_and_unwritten_query_low_guard():
    """Verify physical (L, M_tiles, K_tiles, 32, 4, 4) scale_mma and _apply_qb_lora guard against unwritten query_low."""
    from hyperflare_recipes.components.lora_overlay import (
        _normalize_mxfp8_scale_mma,
        _prepare_mxfp8_x_scale,
        _prepare_wo_a_mxfp8_args,
    )

    dims = _small_dims()
    cfg = LoraOverlayConfig(slots=2, max_rank=16, layer_start=0, layer_end=0)
    bufs = LoraOverlayBuffers.allocate(cfg, "cpu", rank=0, world_size=1, request_capacity=4, **dims)
    gen = torch.Generator().manual_seed(20261224)

    r = 8
    alpha = 16.0
    full_q_out = dims["num_heads"] * dims["head_dim"]
    a_qb0, b_qb0 = _make_peft_pair(dims["q_lora_rank"], full_q_out, r, gen, scale=0.05)
    a_qb1, b_qb1 = _make_peft_pair(dims["q_lora_rank"], full_q_out, r, gen, scale=0.05)
    load_peft_lora_into_slot(
        bufs,
        0,
        {
            "layers.0.attn.linears.wq_b.lora_A.weight": a_qb0,
            "layers.0.attn.linears.wq_b.lora_B.weight": b_qb0,
        },
        {"r": r, "lora_alpha": alpha},
    )
    load_peft_lora_into_slot(
        bufs,
        1,
        {
            "layers.0.attn.linears.wq_b.lora_A.weight": a_qb1,
            "layers.0.attn.linears.wq_b.lora_B.weight": b_qb1,
        },
        {"r": r, "lora_alpha": alpha},
    )

    rows = 18  # > 16 to match multi-token prefill/speculative M where norm_quant skips write_qbf
    q_low = torch.randn((rows, dims["q_lora_rank"]), generator=gen, dtype=torch.bfloat16)
    q_fp8, q_sr = _quantize_mxfp8_rowmajor(q_low)
    q_smma_cute = _pack_swizzled_scale_mma(q_sr)  # CuTe 6D [32, 4, M_tiles, 4, K_tiles, 1]
    q_smma_phys = q_smma_cute.permute(5, 2, 4, 0, 1, 3).contiguous()  # Physical 6D [1, M_tiles, K_tiles, 32, 4, 4]
    q_smma_phys5d = q_smma_phys[0]  # Physical 5D [M_tiles, K_tiles, 32, 4, 4]
    poison_scale_rows = torch.full((1, 1), 0xFF, dtype=torch.uint8)
    poison_query_low = torch.full((rows, dims["q_lora_rank"]), float("nan"), dtype=torch.bfloat16)

    angles = _make_split_angles(rows, seed=99)
    slots = torch.zeros((rows,), dtype=torch.int32)
    scales = torch.ones((rows,), dtype=torch.float32)

    q_base = torch.randn((rows, dims["num_heads"], dims["head_dim"]), generator=gen, dtype=torch.bfloat16)
    q_cute = q_base.clone()
    apply_lora_q_b(
        q_cute, q_fp8, bufs, 0, slots, scales,
        fused_rope=True, layer_angles=angles, split_angles=True,
        x_scale_mma=q_smma_cute,
    )
    q_phys = q_base.clone()
    apply_lora_q_b(
        q_phys, q_fp8, bufs, 0, slots, scales,
        fused_rope=True, layer_angles=angles, split_angles=True,
        x_scale_rows=poison_scale_rows, x_scale_mma=q_smma_phys,
    )
    assert torch.equal(_bf16_bits(q_phys), _bf16_bits(q_cute))
    assert bool(torch.isfinite(q_phys).all())

    q_phys5d = q_base.clone()
    apply_lora_q_b(
        q_phys5d, q_fp8, bufs, 0, slots, scales,
        fused_rope=True, layer_angles=angles, split_angles=True,
        x_scale_rows=poison_scale_rows, x_scale_mma=q_smma_phys5d,
    )
    assert torch.equal(_bf16_bits(q_phys5d), _bf16_bits(q_cute))

    # Verify CUDA prep helpers prefer authoritative scale_mma over placeholder scale_rows.
    sc_flat_c, sc_stride_c, kt_c, has_c, sw_c = _prepare_mxfp8_x_scale(
        None, q_smma_cute, rows, bufs.lora_global_active
    )
    sc_flat_p, sc_stride_p, kt_p, has_p, sw_p = _prepare_mxfp8_x_scale(
        poison_scale_rows, q_smma_phys, rows, bufs.lora_global_active
    )
    assert (sc_stride_p, kt_p, has_p, sw_p) == (sc_stride_c, kt_c, has_c, sw_c) == (0, int(q_smma_cute.shape[4]), True, True)
    assert torch.equal(sc_flat_p, sc_flat_c)
    assert sc_flat_p.data_ptr() == q_smma_phys.data_ptr()  # zero-copy view for physical 6D
    with pytest.raises(ValueError, match="placeholder"):
        _prepare_mxfp8_x_scale(poison_scale_rows, None, rows, bufs.lora_global_active)

    woa_c = _prepare_wo_a_mxfp8_args(q_fp8, None, q_smma_cute, rows)
    woa_p = _prepare_wo_a_mxfp8_args(q_fp8, poison_scale_rows, q_smma_phys, rows)
    assert woa_p[6:] == woa_c[6:] == (0, 0, int(q_smma_cute.shape[2]), int(q_smma_cute.shape[4]), True)
    assert torch.equal(woa_p[5], woa_c[5])

    # Simulate PreparedAttention._apply_qb_lora with write_qbf=False (poisoned BF16 query_low)
    # and write_scale_rows=False (poisoned 1x1 scale_rows) while q_b has encoded_layout set.
    attn = object.__new__(PreparedAttention)
    attn.lora_overlay = bufs
    attn.layer = 0
    attn._lora_full_attn = False
    attn.angles = SimpleNamespace(split=True)
    attn.mla_fused_q_rope = False
    attn.projections = {"q_b": SimpleNamespace(encoded_layout="mxfp8")}

    q_hook = q_base.clone()
    attn._apply_qb_lora(
        q_hook,
        poison_query_low,
        angles,
        (slots, scales),
        encoded_bases=(q_fp8, poison_scale_rows, q_smma_phys),
    )
    assert torch.equal(_bf16_bits(q_hook), _bf16_bits(q_cute))
    assert bool(torch.isfinite(q_hook).all())

    # Verify dual-slot (req + span) wq_b LoRA also respects encoded_bases MXFP8 scale_mma.
    span_slots = torch.tensor([1 if (i % 2 == 0) else -1 for i in range(rows)], dtype=torch.int32)
    span_scales = torch.tensor([0.75 if (i % 2 == 0) else 0.0 for i in range(rows)], dtype=torch.float32)
    span_active = torch.tensor([1], dtype=torch.int32)

    q_dual_ref = q_base.clone()
    apply_lora_q_b(
        q_dual_ref, q_fp8, bufs, 0, slots, scales,
        fused_rope=True, layer_angles=angles, split_angles=True,
        x_scale_mma=q_smma_cute,
        span_token_slots=span_slots, span_token_scales=span_scales, span_active_flag=span_active,
    )
    q_dual_hook = q_base.clone()
    attn._apply_qb_lora(
        q_dual_hook,
        poison_query_low,
        angles,
        (slots, scales, span_slots, span_scales, span_active),
        encoded_bases=(q_fp8, poison_scale_rows, q_smma_phys),
    )
    assert torch.equal(_bf16_bits(q_dual_hook), _bf16_bits(q_dual_ref))
    assert bool(torch.isfinite(q_dual_hook).all())
    assert not torch.equal(_bf16_bits(q_dual_hook[0]), _bf16_bits(q_cute[0]))  # span slot 1 active on even row
    assert torch.equal(_bf16_bits(q_dual_hook[1]), _bf16_bits(q_cute[1]))  # span slot inactive on odd row

    # Regression for TP2 grouped wo_a shape collision: physical 6D (L=32, M_tiles=4, K_tiles=4, 32, 4, 4)
    # shares shape[:2] == (32, 4) with CuTe 6D (32, 4, M_tiles, 4, K_tiles, L), but differs on shape[3] (32 vs 4).
    phys_tp2 = torch.arange(32 * 4 * 4 * 32 * 4 * 4, dtype=torch.int64).remainder(251).to(torch.uint8)
    phys_tp2 = phys_tp2.view(32, 4, 4, 32, 4, 4)
    cute_tp2 = phys_tp2.permute(3, 4, 1, 5, 2, 0)  # (32, 4, 4, 4, 4, 32)
    flat_p, gp, mp, kp = _normalize_mxfp8_scale_mma(phys_tp2)
    flat_c, gc, mc, kc = _normalize_mxfp8_scale_mma(cute_tp2)
    assert (gp, mp, kp) == (32, 4, 4)
    assert (gc, mc, kc) == (32, 4, 4)
    assert torch.equal(flat_p, flat_c)
    assert flat_p.data_ptr() == phys_tp2.data_ptr()  # zero-copy view
    assert flat_c.data_ptr() == phys_tp2.data_ptr()  # zero-copy inverse-permute view
