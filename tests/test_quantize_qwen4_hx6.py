# SPDX-FileCopyrightText: Copyright (c) 2026 Turquoise Bay AI / Flare contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Qwen4-35B-A3B HexInt6/HexInt8 (HX6/HX8) offline checkpoint quantizer."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import quantize_qwen4_hx6 as qhx6


def _cuda_unpack_4x6b_to_s8x4_ref(g: int) -> list[int]:
    """Exact bit-level replica of CUDA branchless `unpack_4x6b_to_s8x4` from SPEC-AND-REPRODUCE.md."""
    g &= 0xFFFFFF
    u = (
        (g & 0x0000003F)
        | ((g << 2) & 0x00003F00)
        | ((g << 4) & 0x003F0000)
        | ((g << 6) & 0x3F000000)
    )
    packed_s8x4 = ((u + 0x60606060) & 0xFFFFFFFF) ^ 0x80808080
    out: list[int] = []
    for lane in range(4):
        b = (packed_s8x4 >> (8 * lane)) & 0xFF
        out.append(b - 256 if b >= 128 else b)
    return out


def _cuda_unpack_16x6b_ref(p0: int, p1: int, p2: int) -> list[int]:
    """Exact bit-level replica of CUDA `unpack_16x6b_to_s8x4x4` using funnelshift_r semantics."""
    g0 = p0 & 0xFFFFFF
    g1 = ((p0 >> 24) | ((p1 & 0xFFFF) << 8)) & 0xFFFFFF
    g2 = ((p1 >> 16) | ((p2 & 0xFF) << 16)) & 0xFFFFFF
    g3 = (p2 >> 8) & 0xFFFFFF
    return (
        _cuda_unpack_4x6b_to_s8x4_ref(g0)
        + _cuda_unpack_4x6b_to_s8x4_ref(g1)
        + _cuda_unpack_4x6b_to_s8x4_ref(g2)
        + _cuda_unpack_4x6b_to_s8x4_ref(g3)
    )


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    return devs


@pytest.mark.parametrize("device", _devices())
def test_pack_unpack_hx6_exhaustive_and_cuda_branchless_parity(device: torch.device) -> None:
    # Exhaustively test all 63 valid symmetric INT6 codes [-31..31] across every 16-lane position.
    vals = torch.arange(-31, 32, dtype=torch.int8)
    rows = []
    for shift in range(16):
        row = torch.roll(vals, shifts=shift)
        # Pad 63 -> 64 (divisible by 16)
        row = torch.cat([row, torch.tensor([0], dtype=torch.int8)])
        rows.append(row)
    q = torch.stack(rows, dim=0).to(device)  # [16, 64]

    packed = qhx6.pack_hx6(q)
    assert packed.dtype == torch.uint32
    assert packed.shape == (16, 12)

    unpacked = qhx6.unpack_hx6(packed)
    assert unpacked.dtype == torch.int8
    assert torch.equal(unpacked, q)

    # Verify against exact CUDA branchless unpack_16x6b_to_s8x4x4 on every group
    packed_cpu = packed.cpu().to(torch.int64)
    q_cpu = q.cpu().tolist()
    for r in range(16):
        for blk in range(4):
            p0 = int(packed_cpu[r, blk * 3 + 0].item())
            p1 = int(packed_cpu[r, blk * 3 + 1].item())
            p2 = int(packed_cpu[r, blk * 3 + 2].item())
            cuda_vals = _cuda_unpack_16x6b_ref(p0, p1, p2)
            assert cuda_vals == q_cpu[r][blk * 16 : (blk + 1) * 16]


@pytest.mark.parametrize("device", _devices())
def test_pack_unpack_hx6_3d_stacked_and_validation(device: torch.device) -> None:
    gen = torch.Generator(device="cpu").manual_seed(42)
    q = torch.randint(-31, 32, (4, 16, 128), generator=gen, dtype=torch.int8).to(device)
    packed = qhx6.pack_hx6(q)
    assert packed.shape == (4, 16, 24)
    assert packed.dtype == torch.uint32
    assert torch.equal(qhx6.unpack_hx6(packed), q)

    # Reject out-of-range -32 and +32
    bad_low = torch.zeros((16,), dtype=torch.int8, device=device)
    bad_low[3] = -32
    with pytest.raises(ValueError, match=r"\[-31, 31\]"):
        qhx6.pack_hx6(bad_low)

    bad_high = torch.zeros((16,), dtype=torch.int8, device=device)
    bad_high[7] = 32
    with pytest.raises(ValueError, match=r"\[-31, 31\]"):
        qhx6.pack_hx6(bad_high)

    with pytest.raises(ValueError, match="divisible by 16"):
        qhx6.pack_hx6(torch.zeros((20,), dtype=torch.int8, device=device))


@pytest.mark.parametrize("device", _devices())
def test_rht128_orthogonality_inner_product_and_tp_sharding(device: torch.device) -> None:
    h = qhx6.make_hadamard_128(device=device, dtype=torch.float32)
    assert h.shape == (128, 128)
    assert torch.allclose(h, h.T, atol=1e-7)
    eye = torch.eye(128, device=device, dtype=torch.float32)
    assert torch.allclose(h @ h.T, eye, atol=1e-5)

    gen = torch.Generator(device="cpu").manual_seed(123)
    for k in (128, 256, 512, 2048):
        x = torch.randn((8, k), generator=gen, dtype=torch.float32).to(device)
        w = torch.randn((16, k), generator=gen, dtype=torch.float32).to(device)
        seed = 10001
        x_rot = qhx6.rht_forward_128(x, seed)
        w_rot = qhx6.rht_forward_128(w, seed)

        # Exact inverse
        w_rec = qhx6.rht_inverse_128(w_rot, seed)
        assert torch.allclose(w_rec, w, atol=1e-5, rtol=1e-5)

        # Exact inner-product preservation: X_rot @ W_rot.T == X @ W.T
        ref = x @ w.T
        got = x_rot @ w_rot.T
        assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)

        # Exact TP2 column-sharding commutativity for K >= 256
        if k >= 256:
            half = k // 2
            signs = qhx6.make_rht_signs(seed, k, device=device, dtype=torch.float32)
            h128 = qhx6.make_hadamard_128(device=device, dtype=torch.float32)
            w_rot_left = ((w[:, :half] * signs[:half]).reshape(-1, 128) @ h128).reshape(16, half)
            w_rot_right = ((w[:, half:] * signs[half:]).reshape(-1, 128) @ h128).reshape(16, half)
            assert torch.allclose(w_rot[:, :half], w_rot_left, atol=1e-6, rtol=1e-6)
            assert torch.allclose(w_rot[:, half:], w_rot_right, atol=1e-6, rtol=1e-6)


def test_rht_signs_cpu_cuda_determinism() -> None:
    s_a = qhx6.make_rht_signs(10001, 2048, device="cpu", dtype=torch.int8)
    s_b = qhx6.make_rht_signs(10001, 2048, device="cpu", dtype=torch.int8)
    assert torch.equal(s_a, s_b)
    assert set(s_a.unique().tolist()) == {-1, 1}
    # Different seeds or different K must not alias
    assert not torch.equal(s_a, qhx6.make_rht_signs(10002, 2048, device="cpu", dtype=torch.int8))
    assert not torch.equal(s_a[:512], qhx6.make_rht_signs(10001, 512, device="cpu", dtype=torch.int8))
    if torch.cuda.is_available():
        s_cuda = qhx6.make_rht_signs(10001, 2048, device="cuda:0", dtype=torch.int8)
        assert torch.equal(s_a, s_cuda.cpu())


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("bits", [6, 8])
def test_mse_grid_beats_amax_and_handles_edge_cases(device: torch.device, bits: int) -> None:
    qmax = (1 << (bits - 1)) - 1
    gen = torch.Generator(device="cpu").manual_seed(777)
    # Heavy-tailed distribution with sparse outliers where mse_grid clipping shines over amax
    w = torch.randn((32, 512), generator=gen, dtype=torch.float32)
    outliers = (torch.rand((32, 512), generator=gen) < 0.015).to(torch.float32)
    w = (w + outliers * 6.0 * torch.sign(w)).to(device)

    q_mse, s_mse = qhx6.quantize_int_mse_grid(w, bits=bits)
    q_amax, s_amax = qhx6.quantize_int_mse_grid(w, bits=bits, ratios=(1.0,))

    assert q_mse.dtype == torch.int8
    assert s_mse.dtype == torch.float16
    assert s_mse.shape == (32, 4)
    assert int(q_mse.amin().item()) >= -qmax
    assert int(q_mse.amax().item()) <= qmax
    assert bool(torch.isfinite(s_mse).all().item())

    deq_mse = qhx6.dequantize_int_block(q_mse, s_mse)
    deq_amax = qhx6.dequantize_int_block(q_amax, s_amax)
    mse_grid_err = float(((w - deq_mse) ** 2).mean().item())
    amax_err = float(((w - deq_amax) ** 2).mean().item())
    if bits == 6:
        assert mse_grid_err < amax_err
    else:
        assert mse_grid_err <= amax_err
        # Construct a block where r=0.96 lands all 127 bulk entries on exact INT8 grid points
        # (63 * 0.96/127 = 60.48/127 -> ~0.48 LSB error at r=1.0 vs 0.0 error at r=0.96)
        w_craft = torch.full((1, 128), 63.0 * (0.96 / 127.0), dtype=torch.float32, device=device)
        w_craft[0, 0] = 1.0
        qc_mse, sc_mse = qhx6.quantize_int_mse_grid(w_craft, bits=8)
        qc_amax, sc_amax = qhx6.quantize_int_mse_grid(w_craft, bits=8, ratios=(1.0,))
        err_c_mse = float(((w_craft - qhx6.dequantize_int_block(qc_mse, sc_mse)) ** 2).mean().item())
        err_c_amax = float(((w_craft - qhx6.dequantize_int_block(qc_amax, sc_amax)) ** 2).mean().item())
        assert err_c_mse < err_c_amax

    # Edge cases: all-zero block, tiny subnormal block, extreme-outlier block (> 1e19)
    edge = torch.zeros((3, 128), dtype=torch.float32, device=device)
    edge[1, :] = torch.linspace(-1e-12, 1e-12, 128, device=device)
    edge[2, 0] = 1e25
    edge[2, 1] = -1e25
    q_e, s_e = qhx6.quantize_int_mse_grid(edge, bits=bits)
    assert torch.equal(q_e[0], torch.zeros(128, dtype=torch.int8, device=device))
    assert float(s_e[0, 0].item()) == 0.0
    assert bool(torch.isfinite(s_e).all().item())
    assert int(q_e.amin().item()) >= -qmax
    assert int(q_e.amax().item()) <= qmax


def test_exact_parity_with_canonical_quant_ops() -> None:
    env_path = os.environ.get("HEXINT6_QUANT_OPS_PATH", "").strip()
    if not env_path:
        pytest.skip("Set HEXINT6_QUANT_OPS_PATH to run cross-repo parity against canonical quant_ops.py")
    quant_ops_path = Path(env_path)
    if not quant_ops_path.is_file():
        pytest.skip(f"Canonical quant_ops.py not available at {quant_ops_path}")

    spec = importlib.util.spec_from_file_location("canonical_quant_ops", quant_ops_path)
    assert spec is not None and spec.loader is not None
    quant_ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quant_ops)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(2026)
    w = torch.randn((16, 512), generator=gen, dtype=torch.bfloat16).to(device)
    w[3, 128:256] = 0.0  # include an all-zero block

    seed = 10001
    # 1. Sign vector parity
    s_ours = qhx6.make_rht_signs(seed, 512, device=device, dtype=torch.float32)
    s_ref = quant_ops.get_rademacher_signs(seed, 512, device, torch.float32)
    assert torch.equal(s_ours, s_ref)

    # 2. RHT-128 parity
    qhx6.configure_ieee_fp32()
    w_rot_ours = qhx6.rht_forward_128(w, seed)
    w_rot_ref = quant_ops.rht_forward(w.to(torch.float32), 128, seed)
    assert torch.equal(w_rot_ours, w_rot_ref)

    # 3. mse_grid 6-bit and 8-bit dequantization parity (0.0 max diff!)
    for bits in (6, 8):
        q_i8, s_f16 = qhx6.quantize_int_mse_grid(w_rot_ours, bits=bits)
        deq_ours = qhx6.dequantize_int_block(q_i8, s_f16)
        deq_ref = quant_ops.quant_int_block(
            w_rot_ref, bits=bits, g=128, scale_mode="fp16", clip_mode="mse_grid"
        )
        assert torch.equal(deq_ours, deq_ref), (
            f"bits={bits} max diff={float((deq_ours - deq_ref).abs().max().item())}"
        )


def test_quantization_config_schema_and_ignition_compatibility() -> None:
    qc = qhx6.build_quantization_config(num_layers=40)
    assert qc["quant_method"] == "modelopt_mixed"
    assert qc["quant_algo"] == "MIXED_PRECISION"
    assert qc["kv_cache_quant_algo"] is None

    ql = qc["quantized_layers"]
    assert len(ql) == 320
    experts = {k: v for k, v in ql.items() if v["quant_algo"] == "HEXINT6"}
    dense = {k: v for k, v in ql.items() if v["quant_algo"] == "HEXINT8"}
    ple = {k: v for k, v in ql.items() if v["quant_algo"] == "FP8"}
    assert len(experts) == 40
    assert len(dense) == 279
    assert len(ple) == 1

    # Verify exact seed formulas
    for layer in range(40):
        e = ql[f"model.language_model.layers.{layer}.mlp.experts"]
        assert e["rht_seed_gu"] == 10000 + layer * 16 + 1
        assert e["rht_seed_dn"] == 10000 + layer * 16 + 2
        if layer < 4:
            assert not any(
                k.startswith(f"model.language_model.layers.{layer}.")
                and not k.endswith(".mlp.experts")
                and ".ple." not in k
                for k in ql
            )
        else:
            assert f"model.language_model.layers.{layer}.self_attn.indexer.index_qk_proj" not in ql
            if layer % 4 != 3:
                for p in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                    assert ql[f"model.language_model.layers.{layer}.linear_attn.{p}"]["rht_seed"] == 10000 + layer * 16 + 3
                assert ql[f"model.language_model.layers.{layer}.linear_attn.out_proj"]["rht_seed"] == 10000 + layer * 16 + 4
            else:
                for p in ("q_proj", "k_proj", "v_proj"):
                    assert ql[f"model.language_model.layers.{layer}.self_attn.{p}"]["rht_seed"] == 10000 + layer * 16 + 5
                assert ql[f"model.language_model.layers.{layer}.self_attn.o_proj"]["rht_seed"] == 10000 + layer * 16 + 6
            for p in ("gate_proj", "up_proj"):
                assert ql[f"model.language_model.layers.{layer}.mlp.shared_expert.{p}"]["rht_seed"] == 10000 + layer * 16 + 7
            assert ql[f"model.language_model.layers.{layer}.mlp.shared_expert.down_proj"]["rht_seed"] == 10000 + layer * 16 + 8

    # Verify ignition quantized_layers() & qwen38 ple_quant_mode() accept this config directly
    from ignition.preparation.quantization import quantized_layers
    from hyperflare_recipes.recipes.qwen38.checkpoint_schema import ple_quant_mode

    parsed = quantized_layers({"quantization_config": qc})
    assert len(parsed) == 320
    assert ple_quant_mode(parsed) == "fp8_e4m3_per_tensor"


def test_end_to_end_tensor_quantizers_and_safetensors_roundtrip(tmp_path: Path) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(99)

    w_exp = (torch.randn((4, 32, 256), generator=gen) * 0.04).to(torch.bfloat16)
    hx6_w, hx6_s, sig6, err6 = qhx6.quantize_hx6_tensor(w_exp, seed=10001, device=device)
    assert hx6_w.shape == (4, 32, 48) and hx6_w.dtype == torch.uint32
    assert hx6_s.shape == (4, 32, 2) and hx6_s.dtype == torch.float16
    sqnr6 = 10.0 * math.log10(sig6 / err6)
    assert sqnr6 > 28.0

    w_dense = (torch.randn((32, 256), generator=gen) * 0.04).to(torch.bfloat16)
    hx8_w, hx8_s, sig8, err8 = qhx6.quantize_hx8_tensor(w_dense, seed=10067, device=device)
    assert hx8_w.shape == (32, 256) and hx8_w.dtype == torch.int8
    assert hx8_s.shape == (32, 2) and hx8_s.dtype == torch.float16
    sqnr8 = 10.0 * math.log10(sig8 / err8)
    assert sqnr8 > 40.0

    w_ple = (torch.randn((1024, 128), generator=gen) * 0.25).to(torch.bfloat16)
    gscale = float(w_ple.abs().max().item()) / 448.0
    ple_q, sigp, errp = qhx6.quantize_ple_shard_fp8(w_ple, gscale, device=device)
    assert ple_q.shape == (1024, 128) and ple_q.dtype == torch.float8_e4m3fn
    sqnrp = 10.0 * math.log10(sigp / errp)
    assert sqnrp > 25.0

    out_path = tmp_path / "roundtrip.safetensors"
    tensors = {
        "hx6.weight": hx6_w,
        "hx6.weight_scale": hx6_s,
        "hx8.weight": hx8_w,
        "hx8.weight_scale": hx8_s,
        "ple.weight": ple_q,
        "ple.weight_scale": torch.tensor([gscale], dtype=torch.float32),
    }
    save_file(tensors, str(out_path))

    with out_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    assert hdr["hx6.weight"]["dtype"] == "U32"
    assert hdr["hx6.weight_scale"]["dtype"] == "F16"
    assert hdr["hx8.weight"]["dtype"] == "I8"
    assert hdr["hx8.weight_scale"]["dtype"] == "F16"
    assert hdr["ple.weight"]["dtype"] == "F8_E4M3"
    assert hdr["ple.weight_scale"]["dtype"] == "F32"

    with safe_open(str(out_path), framework="pt", device="cpu") as f:
        assert torch.equal(f.get_tensor("hx6.weight"), hx6_w)
        assert torch.equal(f.get_tensor("hx6.weight_scale"), hx6_s)
        assert torch.equal(f.get_tensor("hx8.weight"), hx8_w)
        assert torch.equal(f.get_tensor("hx8.weight_scale"), hx8_s)
        assert torch.equal(f.get_tensor("ple.weight").view(torch.uint8), ple_q.view(torch.uint8))
        assert torch.equal(f.get_tensor("ple.weight_scale"), tensors["ple.weight_scale"])
