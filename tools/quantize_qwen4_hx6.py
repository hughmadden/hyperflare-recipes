#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Turquoise Bay AI / Flare contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU-accelerated offline HexInt6 / HexInt8 (HX6/HX8) checkpoint quantizer for Qwen4-35B-A3B.

Quantizes the full BF16 teacher snapshot (`Qwen/Qwen4-35B-A3B`) into a standalone
`HEXINT6` / `HEXINT8` / `FP8`-PLE safetensors checkpoint with 100% mathematical
parity to the canonical `HexInt6` (`HX6`) / `HexInt8` (`HX8`) specification:

- L0..39 routed experts (`mlp.experts`): `HEXINT6` (`6.125 bpw`), block-128
  deterministic RHT-128 + 8-point `mse_grid` symmetric `[-31, 31]` with FP16
  block scales, bit-packed `16 x 6-bit -> 3 x uint32`, stored as 6 stacked 3D
  tensors per layer (`gate_proj`, `up_proj`, `down_proj` weights + scales).
- L4..39 dense spine (GDN, QSA excl. `indexer.index_qk_proj`, shared expert):
  `HEXINT8` (`8.125 bpw`), block-128 deterministic RHT-128 + 8-point `mse_grid`
  symmetric `[-127, 127]` `int8` weights with FP16 block scales (`279` modules).
- Host-RAM PLE (`ngram_embedding.shard_{0..127}`): global single-scale
  `FP8_E4M3` (`F32` `(1,)` `weight_scale = max_abs / 448.0`), matching the
  production MXFP8 checkpoint schema (`ple_embedding_dtype = "fp8"`).
- All remaining tensors (`L0..3` dense, 27L BF16 `model.visual.*` Vision tower,
  `embed_tokens`, `lm_head`, hyper-connections, routers, `indexer.index_qk_proj`,
  norms, `A_log`, `dt_bias`, `conv1d`, PLE non-shard tensors, and `mtp.*`) are
  preserved verbatim in their exact original dtypes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import struct
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

# ---------------------------------------------------------------------------
# Canonical HexInt6 / HexInt8 Constants
# ---------------------------------------------------------------------------
TEXT_PREFIX = "model.language_model"
PLE_PREFIX = f"{TEXT_PREFIX}.layers.1.ple.ple_embedding"
NUM_LAYERS = 40
DENSE_QUANT_START_LAYER = 4
RHT_BLOCK_SIZE = 128
QUANT_GROUP_SIZE = 128
PLE_SHARD_COUNT = 128

MSE_CLIP_RATIOS: tuple[float, ...] = (0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00)
_FP16_MIN_SUBNORMAL = float(2.0**-24)
_FP16_MAX = 65504.0
_E4M3_MAX = 448.0
_MSE_GRID_CHUNK_BYTES = 128 * 1024 * 1024  # 128 MiB cap on [R, n_c, 128] FP32 workspace

_HADAMARD_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
}

# Frontend/metadata files to copy from source root
_ROOT_METADATA_FILES: tuple[str, ...] = (
    "configuration.json",
    "encoding_qwen4.py",
    "generation_config.json",
    "LICENSE",
    "preprocessor_config.json",
    "processing_qwen4.py",
    "processor_config.json",
    "qwen4_detector.py",
    "README-tokenizer.md",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "video_preprocessor_config.json",
)

# Files promoted from tokenizer-compat/ to checkpoint root for Flare/Helios frontend parity
_COMPAT_PROMOTED_FILES: tuple[str, ...] = (
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
)


# ---------------------------------------------------------------------------
# Deterministic Seed & Layer Precision Map
# ---------------------------------------------------------------------------
def expert_seeds(layer: int) -> tuple[int, int]:
    """Return deterministic (rht_seed_gu, rht_seed_dn) for routed experts in layer L."""
    base = 10000 + int(layer) * 16
    return base + 1, base + 2


def dense_hx8_seed_map(num_layers: int = NUM_LAYERS) -> dict[str, tuple[int, str]]:
    """Return mapping of L4..39 HEXINT8 module prefix -> (rht_seed, category).

    Categories are one of {'hx8_gdn', 'hx8_qsa', 'hx8_shared'}.
    """
    mapping: dict[str, tuple[int, str]] = {}
    for layer in range(DENSE_QUANT_START_LAYER, num_layers):
        prefix = f"{TEXT_PREFIX}.layers.{layer}"
        base = 10000 + layer * 16
        if layer % 4 != 3:
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                mapping[f"{prefix}.linear_attn.{proj}"] = (base + 3, "hx8_gdn")
            mapping[f"{prefix}.linear_attn.out_proj"] = (base + 4, "hx8_gdn")
        else:
            for proj in ("q_proj", "k_proj", "v_proj"):
                mapping[f"{prefix}.self_attn.{proj}"] = (base + 5, "hx8_qsa")
            mapping[f"{prefix}.self_attn.o_proj"] = (base + 6, "hx8_qsa")
        for proj in ("gate_proj", "up_proj"):
            mapping[f"{prefix}.mlp.shared_expert.{proj}"] = (base + 7, "hx8_shared")
        mapping[f"{prefix}.mlp.shared_expert.down_proj"] = (base + 8, "hx8_shared")
    return mapping


def dense_l0_3_prefixes() -> set[str]:
    """Return the 31 L0..3 dense linear prefixes kept in exact BF16."""
    prefixes: set[str] = set()
    for layer in range(DENSE_QUANT_START_LAYER):
        prefix = f"{TEXT_PREFIX}.layers.{layer}"
        if layer % 4 != 3:
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
                prefixes.add(f"{prefix}.linear_attn.{proj}")
        else:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                prefixes.add(f"{prefix}.self_attn.{proj}")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            prefixes.add(f"{prefix}.mlp.shared_expert.{proj}")
    return prefixes


def normalize_lm_head_quantization(mode: str | None) -> str:
    """Normalize optional offline ``lm_head`` Plain8 quantization mode.

    Supported modes:
      - ``'none'`` (default): preserve BF16 ``lm_head.weight`` verbatim (320 quantized layers).
      - ``'plain8'``: unrotated (``rht_block_size=1``) block-128 symmetric INT8 + FP16 scales
        (``[248320, 2048] I8`` + ``[248320, 16] F16`` = 516.5 MB, saves 500.6 MB vs BF16).
      - ``'plain8_row'``: unrotated (``rht_block_size=1``) per-row symmetric INT8 + FP16 scales
        (``[248320, 2048] I8`` + ``[248320, 1] F16`` = 509.1 MB, saves 508.1 MB vs BF16).
    """
    if mode is None:
        return "none"
    raw = str(mode).strip().lower()
    if raw in ("", "none", "bf16", "off", "0", "false"):
        return "none"
    if raw in ("plain8", "plain8_g128", "int8"):
        return "plain8"
    if raw in ("plain8_row", "plain8-row", "per_row", "row"):
        return "plain8_row"
    raise ValueError(
        f"unsupported lm_head_quantization {mode!r}; expected 'none', 'plain8', or 'plain8_row'"
    )


def build_quantization_config(
    num_layers: int = NUM_LAYERS,
    *,
    lm_head_quantization: str = "none",
) -> dict[str, Any]:
    """Build canonical `quantization_config` (320 entries, or 321 with optional Plain8 `lm_head`)."""
    lm_head_mode = normalize_lm_head_quantization(lm_head_quantization)
    quantized_layers: dict[str, dict[str, Any]] = {}
    for layer in range(num_layers):
        seed_gu, seed_dn = expert_seeds(layer)
        quantized_layers[f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"] = {
            "quant_algo": "HEXINT6",
            "group_size": QUANT_GROUP_SIZE,
            "rht_block_size": RHT_BLOCK_SIZE,
            "rht_seed_gu": seed_gu,
            "rht_seed_dn": seed_dn,
            "packing": "hx6_16x6b_3xu32",
            "layout": "stacked",
        }
    for prefix, (seed, _cat) in dense_hx8_seed_map(num_layers).items():
        quantized_layers[prefix] = {
            "quant_algo": "HEXINT8",
            "group_size": QUANT_GROUP_SIZE,
            "rht_block_size": RHT_BLOCK_SIZE,
            "rht_seed": seed,
        }
    quantized_layers[f"{PLE_PREFIX}.ngram_embedding"] = {
        "quant_algo": "FP8",
    }
    if lm_head_mode != "none":
        quantized_layers["lm_head"] = {
            "quant_algo": "PLAIN8",
            "group_size": QUANT_GROUP_SIZE if lm_head_mode == "plain8" else -1,
            "rht_block_size": 1,
        }
    return {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "producer": {
            "name": "hyperflare-hx6-quantizer",
            "version": "1.0.0",
        },
        "quantized_layers": dict(sorted(quantized_layers.items())),
    }


# ---------------------------------------------------------------------------
# Core Mathematical Primitives (100% Parity with SPEC-AND-REPRODUCE.md & quant_ops.py)
# ---------------------------------------------------------------------------
def configure_ieee_fp32() -> None:
    """Disable TF32 so CUDA FP32 GEMMs (RHT-128) match exact IEEE FP32 precision."""
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def make_hadamard_128(
    device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Return cached normalized Sylvester Hadamard matrix H_128 (H_128 @ H_128.T == I_128)."""
    dev = torch.device(device)
    key = (dev, dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), dtype=torch.float64)
    m = 1
    while m < RHT_BLOCK_SIZE:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
        m *= 2
    h = (h / math.sqrt(float(RHT_BLOCK_SIZE))).to(device=dev, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def make_rht_signs(
    seed: int,
    k: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.int8,
) -> torch.Tensor:
    """Deterministic Rademacher sign vector in {-1, +1}^k matching quant_ops.py bit-for-bit."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    mixed = ((int(seed) * 0x9E3779B97F4A7C15) ^ (int(k) * 0xBF58476D1CE4E5B9)) & 0x7FFFFFFFFFFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(mixed)
    signs = torch.randint(0, 2, (k,), generator=gen, dtype=torch.int8) * 2 - 1
    return signs.to(device=torch.device(device), dtype=dtype).contiguous()


def rht_forward_128(w: torch.Tensor, seed: int) -> torch.Tensor:
    """Apply deterministic block-128 RHT along last dimension K in IEEE FP32.

    Computes W_rot = (W * signs) @ block_diag(H_128, ..., H_128).
    """
    if w.ndim == 0:
        raise ValueError("rht_forward_128 requires at least a 1D tensor")
    k = w.shape[-1]
    if k % RHT_BLOCK_SIZE != 0:
        raise ValueError(f"Last dimension K={k} must be divisible by {RHT_BLOCK_SIZE}")
    if w.numel() == 0:
        return w.to(torch.float32).clone()
    configure_ieee_fp32()
    wf = w.to(torch.float32)
    signs = make_rht_signs(seed, k, device=wf.device, dtype=torch.float32)
    h128 = make_hadamard_128(device=wf.device, dtype=torch.float32)
    return ((wf * signs).reshape(-1, RHT_BLOCK_SIZE) @ h128).reshape(wf.shape)


def rht_inverse_128(w_rot: torch.Tensor, seed: int) -> torch.Tensor:
    """Exact inverse of rht_forward_128: (W_rot @ block_diag(H_128)) * signs."""
    if w_rot.ndim == 0:
        raise ValueError("rht_inverse_128 requires at least a 1D tensor")
    k = w_rot.shape[-1]
    if k % RHT_BLOCK_SIZE != 0:
        raise ValueError(f"Last dimension K={k} must be divisible by {RHT_BLOCK_SIZE}")
    if w_rot.numel() == 0:
        return w_rot.to(torch.float32).clone()
    configure_ieee_fp32()
    wf = w_rot.to(torch.float32)
    signs = make_rht_signs(seed, k, device=wf.device, dtype=torch.float32)
    h128 = make_hadamard_128(device=wf.device, dtype=torch.float32)
    return ((wf.reshape(-1, RHT_BLOCK_SIZE) @ h128).reshape(wf.shape)) * signs


def quantize_int_mse_grid(
    w_rot: torch.Tensor,
    bits: int,
    *,
    group_size: int = QUANT_GROUP_SIZE,
    ratios: tuple[float, ...] = MSE_CLIP_RATIOS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline 8-point `mse_grid` symmetric block quantization in FP32 with FP16 scales.

    Returns:
      - q_int8: `torch.int8` of shape `w_rot.shape`, values strictly in `[-qmax, qmax]`
      - scales_fp16: `torch.float16` of shape `(*w_rot.shape[:-1], K // group_size)`
    """
    if bits not in (6, 8):
        raise ValueError(f"Expected bits in (6, 8), got {bits}")
    if w_rot.ndim == 0:
        raise ValueError("quantize_int_mse_grid requires at least a 1D tensor")
    k = w_rot.shape[-1]
    if k % group_size != 0:
        raise ValueError(f"Last dimension K={k} must be divisible by group_size={group_size}")

    out_scale_shape = (*w_rot.shape[:-1], k // group_size)
    if w_rot.numel() == 0:
        return (
            torch.empty(w_rot.shape, dtype=torch.int8, device=w_rot.device),
            torch.empty(out_scale_shape, dtype=torch.float16, device=w_rot.device),
        )

    qmax = float((1 << (bits - 1)) - 1)  # 31 for INT6, 127 for INT8
    xf = w_rot.to(torch.float32).contiguous()
    x_blk = xf.reshape(-1, group_size)
    n_blocks = x_blk.shape[0]

    ratios_t = torch.tensor(ratios, device=xf.device, dtype=torch.float32)
    r_cnt = ratios_t.numel()
    ratios_view = ratios_t.view(r_cnt, 1, 1)

    bytes_per_block = max(1, r_cnt * group_size * 4)
    chunk_blocks = max(1, _MSE_GRID_CHUNK_BYTES // bytes_per_block)

    q_out = torch.empty((n_blocks, group_size), dtype=torch.int8, device=xf.device)
    s_out = torch.empty((n_blocks,), dtype=torch.float16, device=xf.device)

    for b0 in range(0, n_blocks, chunk_blocks):
        b1 = min(b0 + chunk_blocks, n_blocks)
        n_c = b1 - b0
        xb = x_blk[b0:b1]  # [n_c, gs]
        amax = xb.abs().amax(dim=-1, keepdim=True)  # [n_c, 1]
        nz = amax > 0.0  # [n_c, 1]
        safe_ab = torch.where(nz, amax, torch.ones_like(amax))  # [n_c, 1]

        raw_s = (amax.unsqueeze(0) * ratios_view) / qmax  # [R, n_c, 1]
        s_clamped = raw_s.clamp(min=_FP16_MIN_SUBNORMAL, max=_FP16_MAX)
        s_fp16 = s_clamped.to(torch.float16)  # [R, n_c, 1]
        s_r = torch.where(nz.unsqueeze(0), s_fp16.to(torch.float32), torch.ones_like(raw_s))

        q_r = torch.round(xb.unsqueeze(0) / s_r).clamp(-qmax, qmax)  # [R, n_c, gs]

        x_norm = (xb / safe_ab).unsqueeze(0)  # [1, n_c, gs]
        s_norm = s_r / safe_ab.unsqueeze(0)  # [R, n_c, 1]
        err = q_r * s_norm - x_norm  # [R, n_c, gs]
        mse = (err * err).mean(dim=-1)  # [R, n_c]
        best_idx = mse.argmin(dim=0)  # [n_c]

        row_idx = torch.arange(n_c, device=xf.device)
        q_best = q_r[best_idx, row_idx]  # [n_c, gs]
        s_best_fp16 = s_fp16[best_idx, row_idx, 0]  # [n_c]

        q_best = torch.where(nz, q_best, torch.zeros_like(q_best)).to(torch.int8)
        s_best_fp16 = torch.where(nz.squeeze(-1), s_best_fp16, torch.zeros_like(s_best_fp16))

        q_out[b0:b1] = q_best
        s_out[b0:b1] = s_best_fp16

    return q_out.reshape(w_rot.shape).contiguous(), s_out.reshape(out_scale_shape).contiguous()


def dequantize_int_block(
    q_int8: torch.Tensor,
    scales_fp16: torch.Tensor,
    *,
    group_size: int = QUANT_GROUP_SIZE,
) -> torch.Tensor:
    """Dequantize block-quantized int8 weights + FP16 scales to FP32 in rotated domain."""
    orig_shape = q_int8.shape
    k = orig_shape[-1]
    q_blk = q_int8.to(torch.float32).reshape(-1, k // group_size, group_size)
    s_blk = scales_fp16.to(torch.float32).reshape(-1, k // group_size, 1)
    return (q_blk * s_blk).reshape(orig_shape)


def pack_hx6(q_int8: torch.Tensor) -> torch.Tensor:
    """Bit-exact 16 x 6-bit -> 3 x uint32 packer matching SPEC-AND-REPRODUCE.md.

    For each group of 16 signed int8 values q[0..15] in [-31, 31]:
      c_i = (q_i + 32) & 0x3F
      g_k = c_{4k+0} | (c_{4k+1} << 6) | (c_{4k+2} << 12) | (c_{4k+3} << 18)
      p0  = g0 | (g1 << 24)
      p1  = (g1 >> 8) | (g2 << 16)
      p2  = (g2 >> 16) | (g3 << 8)
    """
    if q_int8.dtype != torch.int8:
        raise ValueError(f"pack_hx6 expects torch.int8, got {q_int8.dtype}")
    if q_int8.ndim == 0:
        raise ValueError("pack_hx6 requires at least a 1D tensor")
    k = q_int8.shape[-1]
    if k % 16 != 0:
        raise ValueError(f"Last dimension K={k} must be divisible by 16")
    out_shape = (*q_int8.shape[:-1], (k // 16) * 3)
    if q_int8.numel() == 0:
        return torch.empty(out_shape, dtype=torch.uint32, device=q_int8.device)
    if int(q_int8.amin().item()) < -31 or int(q_int8.amax().item()) > 31:
        raise ValueError(
            f"pack_hx6 values must be in [-31, 31], got [{int(q_int8.amin().item())}, {int(q_int8.amax().item())}]"
        )
    q_u = (q_int8.to(torch.int64) + 32) & 0x3F
    q_g = q_u.reshape(*q_int8.shape[:-1], k // 16, 4, 4)
    g = (
        q_g[..., 0]
        | (q_g[..., 1] << 6)
        | (q_g[..., 2] << 12)
        | (q_g[..., 3] << 18)
    )
    g0, g1, g2, g3 = g[..., 0], g[..., 1], g[..., 2], g[..., 3]
    p0 = (g0 | (g1 << 24)) & 0xFFFFFFFF
    p1 = ((g1 >> 8) | (g2 << 16)) & 0xFFFFFFFF
    p2 = ((g2 >> 16) | (g3 << 8)) & 0xFFFFFFFF
    return torch.stack((p0, p1, p2), dim=-1).reshape(out_shape).to(torch.uint32).contiguous()


def unpack_hx6(packed_u32: torch.Tensor) -> torch.Tensor:
    """Bit-exact inverse of pack_hx6: 3 x uint32 -> 16 x signed int8 in [-31, 31]."""
    if packed_u32.dtype != torch.uint32:
        raise ValueError(f"unpack_hx6 expects torch.uint32, got {packed_u32.dtype}")
    if packed_u32.ndim == 0:
        raise ValueError("unpack_hx6 requires at least a 1D tensor")
    cols = packed_u32.shape[-1]
    if cols % 3 != 0:
        raise ValueError(f"Last dimension {cols} must be divisible by 3")
    out_shape = (*packed_u32.shape[:-1], (cols // 3) * 16)
    if packed_u32.numel() == 0:
        return torch.empty(out_shape, dtype=torch.int8, device=packed_u32.device)
    p = packed_u32.to(torch.int64).reshape(*packed_u32.shape[:-1], cols // 3, 3)
    p0, p1, p2 = p[..., 0], p[..., 1], p[..., 2]
    g0 = p0 & 0xFFFFFF
    g1 = ((p0 >> 24) | (p1 << 8)) & 0xFFFFFF
    g2 = ((p1 >> 16) | (p2 << 16)) & 0xFFFFFF
    g3 = (p2 >> 8) & 0xFFFFFF
    g = torch.stack((g0, g1, g2, g3), dim=-1)
    c0 = g & 0x3F
    c1 = (g >> 6) & 0x3F
    c2 = (g >> 12) & 0x3F
    c3 = (g >> 18) & 0x3F
    c = torch.stack((c0, c1, c2, c3), dim=-1)
    return (c - 32).reshape(out_shape).to(torch.int8).contiguous()


# ---------------------------------------------------------------------------
# SQNR Accumulator
# ---------------------------------------------------------------------------
@dataclass
class SQNRAccumulator:
    signal_power: float = 0.0
    error_power: float = 0.0
    tensor_count: int = 0
    min_tensor_sqnr_db: float = float("inf")
    max_tensor_sqnr_db: float = float("-inf")
    sum_tensor_sqnr_db: float = 0.0
    per_tensor_min_name: str = ""

    def update(self, ref_fp32: torch.Tensor, hat_fp32: torch.Tensor, name: str) -> float:
        sig = float(torch.sum(ref_fp32.to(torch.float64) ** 2).item())
        diff = ref_fp32.to(torch.float64) - hat_fp32.to(torch.float64)
        err = float(torch.sum(diff * diff).item())
        self.signal_power += sig
        self.error_power += err
        self.tensor_count += 1
        sqnr_db = float("inf") if err == 0.0 else (10.0 * math.log10(sig / err) if sig > 0.0 else 0.0)
        if sqnr_db < self.min_tensor_sqnr_db:
            self.min_tensor_sqnr_db = sqnr_db
            self.per_tensor_min_name = name
        if sqnr_db > self.max_tensor_sqnr_db:
            self.max_tensor_sqnr_db = sqnr_db
        self.sum_tensor_sqnr_db += sqnr_db
        return sqnr_db

    def aggregate_sqnr_db(self) -> float:
        if self.error_power == 0.0:
            return float("inf")
        if self.signal_power <= 0.0:
            return 0.0
        return 10.0 * math.log10(self.signal_power / self.error_power)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_count": self.tensor_count,
            "aggregate_sqnr_db": round(self.aggregate_sqnr_db(), 4),
            "mean_tensor_sqnr_db": round(self.sum_tensor_sqnr_db / max(1, self.tensor_count), 4),
            "min_tensor_sqnr_db": round(self.min_tensor_sqnr_db, 4) if math.isfinite(self.min_tensor_sqnr_db) else None,
            "min_tensor_name": self.per_tensor_min_name,
            "max_tensor_sqnr_db": round(self.max_tensor_sqnr_db, 4) if math.isfinite(self.max_tensor_sqnr_db) else None,
        }


# ---------------------------------------------------------------------------
# Quantization Helpers for Individual Tensors
# ---------------------------------------------------------------------------
def quantize_hx6_tensor(
    w_bf16: torch.Tensor,
    seed: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Quantize [..., K] weight to HX6 packed U32 + FP16 scales on `device`.

    Returns (packed_u32_cpu, scales_fp16_cpu, signal_power_f64, error_power_f64).
    """
    w_dev = w_bf16.to(device=device, dtype=torch.float32, non_blocking=False)
    w_rot = rht_forward_128(w_dev, seed)
    q_int8, scales_fp16 = quantize_int_mse_grid(w_rot, bits=6)
    deq = dequantize_int_block(q_int8, scales_fp16)
    sig = float(torch.sum(w_rot.to(torch.float64) ** 2).item())
    diff = w_rot.to(torch.float64) - deq.to(torch.float64)
    err = float(torch.sum(diff * diff).item())
    packed = pack_hx6(q_int8)
    return packed.cpu(), scales_fp16.cpu(), sig, err


def quantize_hx8_tensor(
    w_bf16: torch.Tensor,
    seed: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Quantize [N, K] weight to HX8 int8 + FP16 scales on `device`.

    Returns (q_int8_cpu, scales_fp16_cpu, signal_power_f64, error_power_f64).
    """
    w_dev = w_bf16.to(device=device, dtype=torch.float32, non_blocking=False)
    w_rot = rht_forward_128(w_dev, seed)
    q_int8, scales_fp16 = quantize_int_mse_grid(w_rot, bits=8)
    deq = dequantize_int_block(q_int8, scales_fp16)
    sig = float(torch.sum(w_rot.to(torch.float64) ** 2).item())
    diff = w_rot.to(torch.float64) - deq.to(torch.float64)
    err = float(torch.sum(diff * diff).item())
    return q_int8.cpu(), scales_fp16.cpu(), sig, err


def quantize_plain8_tensor(
    w_bf16: torch.Tensor,
    *,
    group_size: int = QUANT_GROUP_SIZE,
    mse_grid: bool = True,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Quantize [N, K] weight to unrotated Plain8 (``rht_block_size=1``) int8 + FP16 scales.

    Supports block-128 (``group_size=128``, scales ``[N, K // 128]``) and per-row
    (``group_size=-1``, scales ``[N, 1]``). Zero Hadamard rotation is applied.
    Returns ``(q_int8_cpu, scales_fp16_cpu, signal_power_f64, error_power_f64)``.
    """
    if w_bf16.ndim != 2:
        raise ValueError(f"quantize_plain8_tensor expects a 2D [N, K] matrix, got {tuple(w_bf16.shape)}")
    k = int(w_bf16.shape[1])
    if group_size == -1:
        eff_gs = k
    elif group_size > 0 and k % group_size == 0:
        eff_gs = int(group_size)
    else:
        raise ValueError(f"group_size must be -1 or a positive divisor of K={k}, got {group_size}")
    w_dev = w_bf16.to(device=device, dtype=torch.float32, non_blocking=False)
    ratios = MSE_CLIP_RATIOS if mse_grid else (1.0,)
    q_int8, scales_fp16 = quantize_int_mse_grid(w_dev, bits=8, group_size=eff_gs, ratios=ratios)
    deq = dequantize_int_block(q_int8, scales_fp16, group_size=eff_gs)
    sig = float(torch.sum(w_dev.to(torch.float64) ** 2).item())
    diff = w_dev.to(torch.float64) - deq.to(torch.float64)
    err = float(torch.sum(diff * diff).item())
    return q_int8.cpu(), scales_fp16.cpu(), sig, err


def quantize_ple_shard_fp8(
    shard_bf16: torch.Tensor,
    global_scale: float,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, float, float]:
    """Quantize one PLE BF16 shard with global FP8 E4M3FN scale on `device`."""
    if not (math.isfinite(global_scale) and global_scale > 0.0):
        raise ValueError(f"global_scale must be finite and positive, got {global_scale}")
    xf = shard_bf16.to(device=device, dtype=torch.float32)
    q_fp8 = (xf / global_scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    deq = q_fp8.to(torch.float32) * global_scale
    sig = float(torch.sum(xf.to(torch.float64) ** 2).item())
    diff = xf.to(torch.float64) - deq.to(torch.float64)
    err = float(torch.sum(diff * diff).item())
    return q_fp8.cpu().contiguous(), sig, err


# ---------------------------------------------------------------------------
# Gate/Up Order Reference Probe (Optional Standalone Audit)
# ---------------------------------------------------------------------------
def verify_gate_up_order(
    bf16_dir: Path,
    mxfp8_dir: Path,
    layers: tuple[int, ...] = (0, 39),
    experts: tuple[int, ...] = (0, 1, 127, 255),
) -> list[dict[str, Any]]:
    """Verify via cosine similarity against dequantized MXFP8 that gate_up_proj is [gate; up]."""
    bf16_idx = json.loads((bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
    mx_idx = json.loads((mxfp8_dir / "model.safetensors.index.json").read_text())["weight_map"]

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        af = a.to(torch.float64).reshape(-1)
        bf = b.to(torch.float64).reshape(-1)
        return float(torch.dot(af, bf) / (af.norm() * bf.norm()))

    def _load_mx(prefix: str) -> torch.Tensor:
        wn, sn = f"{prefix}.weight", f"{prefix}.weight_scale"
        with safe_open(str(mxfp8_dir / mx_idx[wn]), framework="pt", device="cpu") as f:
            w = f.get_tensor(wn).to(torch.float32)
        with safe_open(str(mxfp8_dir / mx_idx[sn]), framework="pt", device="cpu") as f:
            s_u8 = f.get_tensor(sn).view(torch.uint8).to(torch.int32)
        s = torch.exp2((s_u8 - 127).to(torch.float32))
        n, k = w.shape
        return (w.reshape(n, k // 32, 32) * s.unsqueeze(-1)).reshape(n, k)

    results: list[dict[str, Any]] = []
    for layer in layers:
        gup_name = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.gate_up_proj"
        dn_name = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.down_proj"
        with safe_open(str(bf16_dir / bf16_idx[gup_name]), framework="pt", device="cpu") as f:
            gup = f.get_tensor(gup_name)
        with safe_open(str(bf16_dir / bf16_idx[dn_name]), framework="pt", device="cpu") as f:
            dn = f.get_tensor(dn_name)
        mid = gup.shape[1] // 2
        for e in experts:
            half0, half1 = gup[e, :mid, :], gup[e, mid:, :]
            mx_gate = _load_mx(f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.{e}.gate_proj")
            mx_up = _load_mx(f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.{e}.up_proj")
            mx_dn = _load_mx(f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.{e}.down_proj")
            rec = {
                "layer": layer,
                "expert": e,
                "cos_half0_gate": round(_cos(half0, mx_gate), 6),
                "cos_half0_up": round(_cos(half0, mx_up), 6),
                "cos_half1_up": round(_cos(half1, mx_up), 6),
                "cos_half1_gate": round(_cos(half1, mx_gate), 6),
                "cos_down": round(_cos(dn[e], mx_dn), 6),
            }
            if rec["cos_half0_gate"] <= 0.99 or rec["cos_half1_up"] <= 0.99:
                raise RuntimeError(f"gate_up_proj split order check failed: {rec}")
            results.append(rec)
    return results


# ---------------------------------------------------------------------------
# Checkpoint Writer & Source Reader
# ---------------------------------------------------------------------------
class _SourceReader:
    """Thin on-demand reader over a sharded BF16 safetensors directory."""

    def __init__(self, source_dir: Path) -> None:
        self.source_dir = source_dir
        idx = json.loads((source_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._handles: dict[str, Any] = {}

    def get(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        handle = self._handles.get(shard)
        if handle is None:
            handle = safe_open(str(self.source_dir / shard), framework="pt", device="cpu")
            self._handles[shard] = handle
        return handle.get_tensor(name)

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> "_SourceReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _record_sqnr(acc: SQNRAccumulator, sig: float, err: float, name: str) -> float:
    acc.signal_power += sig
    acc.error_power += err
    acc.tensor_count += 1
    sqnr_db = float("inf") if err == 0.0 else (10.0 * math.log10(sig / err) if sig > 0.0 else 0.0)
    if sqnr_db < acc.min_tensor_sqnr_db:
        acc.min_tensor_sqnr_db = sqnr_db
        acc.per_tensor_min_name = name
    if sqnr_db > acc.max_tensor_sqnr_db:
        acc.max_tensor_sqnr_db = sqnr_db
    acc.sum_tensor_sqnr_db += sqnr_db
    return sqnr_db


def _write_shard(
    output_dir: Path,
    shard_name: str,
    tensors: dict[str, torch.Tensor],
    weight_map: dict[str, str],
) -> int:
    """Write a single safetensors shard atomically and register its tensors in `weight_map`."""
    shard_path = output_dir / shard_name
    tmp_path = output_dir / f".{shard_name}.tmp"
    payload_bytes = 0
    for name, tensor in tensors.items():
        if name in weight_map:
            raise RuntimeError(f"Duplicate output tensor name: {name}")
        if not tensor.is_contiguous():
            tensors[name] = tensor.contiguous()
        payload_bytes += tensors[name].numel() * tensors[name].element_size()
        weight_map[name] = shard_name
    save_file(tensors, str(tmp_path), metadata={"format": "pt"})
    os.replace(tmp_path, shard_path)
    return payload_bytes


def _copy_frontend_and_metadata(source_dir: Path, output_dir: Path) -> None:
    """Copy non-weight assets and promote tokenizer-compat frontend files to checkpoint root."""
    for fname in _ROOT_METADATA_FILES:
        src = source_dir / fname
        if src.is_file():
            shutil.copy2(src, output_dir / fname)

    compat_src = source_dir / "tokenizer-compat"
    if not compat_src.is_dir():
        raise FileNotFoundError(f"Expected tokenizer-compat directory in {source_dir}")
    compat_dst = output_dir / "tokenizer-compat"
    if compat_dst.exists():
        shutil.rmtree(compat_dst)
    shutil.copytree(compat_src, compat_dst)

    # Promote tokenizer-compat/{chat_template.jinja, tokenizer.json, tokenizer_config.json}
    # to snapshot root (matches eidonix-mxfp8-links so Flare's prepare_frontend loads
    # TokenizersBackend + response_template for <think>/<tool_call>).
    for fname in _COMPAT_PROMOTED_FILES:
        src = compat_src / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing required frontend asset: {src}")
        shutil.copy2(src, output_dir / fname)


def _write_config_json(
    source_dir: Path,
    output_dir: Path,
    *,
    lm_head_quantization: str = "none",
) -> dict[str, Any]:
    config = json.loads((source_dir / "config.json").read_text())
    config["text_config"]["ple_embedding_dtype"] = "fp8"
    config["quantization_config"] = build_quantization_config(
        num_layers=int(config["text_config"]["num_hidden_layers"]),
        lm_head_quantization=lm_head_quantization,
    )
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


# ---------------------------------------------------------------------------
# Full Checkpoint Quantization Driver
# ---------------------------------------------------------------------------
def quantize_checkpoint(
    source_dir: Path,
    output_dir: Path,
    *,
    device: torch.device,
    verify: bool = True,
    report_path: Path | None = None,
    lm_head_quantization: str = "none",
    lm_head_mse_grid: bool = True,
) -> dict[str, Any]:
    """Quantize the full BF16 Qwen4-35B-A3B checkpoint into HX6/HX8 + FP8 PLE (+ optional Plain8 lm_head)."""
    t_start = time.perf_counter()
    configure_ieee_fp32()
    lm_head_mode = normalize_lm_head_quantization(lm_head_quantization)
    output_dir.mkdir(parents=True, exist_ok=True)

    dense_hx8 = dense_hx8_seed_map(NUM_LAYERS)
    dense_l0_3 = dense_l0_3_prefixes()
    sqnr_stats: dict[str, SQNRAccumulator] = {
        "hx6_experts_gate": SQNRAccumulator(),
        "hx6_experts_up": SQNRAccumulator(),
        "hx6_experts_down": SQNRAccumulator(),
        "hx6_experts_all": SQNRAccumulator(),
        "hx8_gdn": SQNRAccumulator(),
        "hx8_qsa": SQNRAccumulator(),
        "hx8_shared": SQNRAccumulator(),
        "hx8_dense_all": SQNRAccumulator(),
        "ple_fp8": SQNRAccumulator(),
    }
    if lm_head_mode != "none":
        sqnr_stats["lm_head_plain8"] = SQNRAccumulator()
    weight_map: dict[str, str] = {}
    total_payload_bytes = 0
    handled_source_keys: set[str] = set()

    with _SourceReader(source_dir) as reader:
        all_source_keys = set(reader.weight_map.keys())
        print(
            f"[hx6-quant] Source: {source_dir} ({len(all_source_keys)} tensors) -> {output_dir} on {device}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 1: L0..39 Routed Experts -> HEXINT6 stacked 3D per-layer shards
        # ------------------------------------------------------------------
        t1 = time.perf_counter()
        for layer in range(NUM_LAYERS):
            seed_gu, seed_dn = expert_seeds(layer)
            prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"
            gup_key = f"{prefix}.gate_up_proj"
            dn_key = f"{prefix}.down_proj"
            handled_source_keys.add(gup_key)
            handled_source_keys.add(dn_key)

            gup = reader.get(gup_key)  # [256, 1024, 2048] BF16 -> [:512]=gate, [512:]=up
            if tuple(gup.shape) != (256, 1024, 2048):
                raise ValueError(f"{gup_key}: unexpected shape {tuple(gup.shape)}")
            gate_bf16 = gup[:, :512, :].contiguous()
            up_bf16 = gup[:, 512:, :].contiguous()
            del gup

            gate_w, gate_s, g_sig, g_err = quantize_hx6_tensor(gate_bf16, seed_gu, device=device)
            del gate_bf16
            _record_sqnr(sqnr_stats["hx6_experts_gate"], g_sig, g_err, f"{prefix}.gate_proj")
            _record_sqnr(sqnr_stats["hx6_experts_all"], g_sig, g_err, f"{prefix}.gate_proj")

            up_w, up_s, u_sig, u_err = quantize_hx6_tensor(up_bf16, seed_gu, device=device)
            del up_bf16
            _record_sqnr(sqnr_stats["hx6_experts_up"], u_sig, u_err, f"{prefix}.up_proj")
            _record_sqnr(sqnr_stats["hx6_experts_all"], u_sig, u_err, f"{prefix}.up_proj")

            dn_bf16 = reader.get(dn_key)  # [256, 2048, 512] BF16
            if tuple(dn_bf16.shape) != (256, 2048, 512):
                raise ValueError(f"{dn_key}: unexpected shape {tuple(dn_bf16.shape)}")
            dn_w, dn_s, d_sig, d_err = quantize_hx6_tensor(dn_bf16, seed_dn, device=device)
            del dn_bf16
            _record_sqnr(sqnr_stats["hx6_experts_down"], d_sig, d_err, f"{prefix}.down_proj")
            _record_sqnr(sqnr_stats["hx6_experts_all"], d_sig, d_err, f"{prefix}.down_proj")

            layer_tensors = {
                f"{prefix}.gate_proj.weight": gate_w,
                f"{prefix}.gate_proj.weight_scale": gate_s,
                f"{prefix}.up_proj.weight": up_w,
                f"{prefix}.up_proj.weight_scale": up_s,
                f"{prefix}.down_proj.weight": dn_w,
                f"{prefix}.down_proj.weight_scale": dn_s,
            }
            total_payload_bytes += _write_shard(
                output_dir, f"model-moe-l{layer:02d}-hx6.safetensors", layer_tensors, weight_map
            )
            if layer % 8 == 0 or layer == NUM_LAYERS - 1:
                print(
                    f"[hx6-quant] Experts L{layer:02d}/{NUM_LAYERS - 1} done "
                    f"(agg SQNR={sqnr_stats['hx6_experts_all'].aggregate_sqnr_db():.2f} dB, "
                    f"elapsed={time.perf_counter() - t1:.1f}s)",
                    flush=True,
                )
        t_moe = time.perf_counter() - t1

        # ------------------------------------------------------------------
        # Stage 2: L4..39 Dense Spine -> HEXINT8 single shard
        # ------------------------------------------------------------------
        t2 = time.perf_counter()
        dense_hx8_tensors: dict[str, torch.Tensor] = {}
        for prefix in sorted(dense_hx8):
            seed, category = dense_hx8[prefix]
            src_key = f"{prefix}.weight"
            handled_source_keys.add(src_key)
            w_bf16 = reader.get(src_key)
            q_i8, s_f16, sig, err = quantize_hx8_tensor(w_bf16, seed, device=device)
            _record_sqnr(sqnr_stats[category], sig, err, prefix)
            _record_sqnr(sqnr_stats["hx8_dense_all"], sig, err, prefix)
            dense_hx8_tensors[f"{prefix}.weight"] = q_i8
            dense_hx8_tensors[f"{prefix}.weight_scale"] = s_f16
        total_payload_bytes += _write_shard(
            output_dir, "model-dense-l4-39-hx8.safetensors", dense_hx8_tensors, weight_map
        )
        del dense_hx8_tensors
        t_dense = time.perf_counter() - t2
        print(
            f"[hx6-quant] Dense L4..39 HX8 (279 modules) done in {t_dense:.1f}s "
            f"(GDN={sqnr_stats['hx8_gdn'].aggregate_sqnr_db():.2f} dB, "
            f"QSA={sqnr_stats['hx8_qsa'].aggregate_sqnr_db():.2f} dB, "
            f"Shared={sqnr_stats['hx8_shared'].aggregate_sqnr_db():.2f} dB)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 3: Kept Core Tensors (L0..3 BF16 dense + vision + embed/lm_head + other)
        # ------------------------------------------------------------------
        t3 = time.perf_counter()
        l0_3_tensors: dict[str, torch.Tensor] = {}
        for prefix in sorted(dense_l0_3):
            src_key = f"{prefix}.weight"
            handled_source_keys.add(src_key)
            l0_3_tensors[src_key] = reader.get(src_key)
        total_payload_bytes += _write_shard(
            output_dir, "model-dense-l0-3-bf16.safetensors", l0_3_tensors, weight_map
        )
        del l0_3_tensors

        kept_0: dict[str, torch.Tensor] = {}
        kept_1: dict[str, torch.Tensor] = {}
        mtp_tensors: dict[str, torch.Tensor] = {}
        ple_shard_keys: list[str] = []

        for key in sorted(all_source_keys - handled_source_keys):
            if ".ngram_embedding.shard_" in key:
                ple_shard_keys.append(key)
            elif key.startswith("mtp."):
                handled_source_keys.add(key)
                mtp_tensors[key] = reader.get(key)
            elif key == "lm_head.weight" and lm_head_mode != "none":
                handled_source_keys.add(key)
                lm_gs = QUANT_GROUP_SIZE if lm_head_mode == "plain8" else -1
                q_i8, s_f16, sig, err = quantize_plain8_tensor(
                    reader.get(key),
                    group_size=lm_gs,
                    mse_grid=lm_head_mse_grid,
                    device=device,
                )
                _record_sqnr(sqnr_stats["lm_head_plain8"], sig, err, "lm_head")
                kept_0["lm_head.weight"] = q_i8
                kept_0["lm_head.weight_scale"] = s_f16
            elif (
                key in ("lm_head.weight", f"{TEXT_PREFIX}.embed_tokens.weight")
                or key.startswith("model.visual.")
            ):
                handled_source_keys.add(key)
                kept_0[key] = reader.get(key)
            else:
                handled_source_keys.add(key)
                kept_1[key] = reader.get(key)

        total_payload_bytes += _write_shard(
            output_dir, "model-kept-0000.safetensors", kept_0, weight_map
        )
        del kept_0
        total_payload_bytes += _write_shard(
            output_dir, "model-kept-0001.safetensors", kept_1, weight_map
        )
        del kept_1
        total_payload_bytes += _write_shard(
            output_dir, "model-mtp-bf16.safetensors", mtp_tensors, weight_map
        )
        del mtp_tensors
        t_kept = time.perf_counter() - t3
        print(f"[hx6-quant] Kept BF16 core + Vision + MTP written in {t_kept:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # Stage 4: Host-RAM PLE 128 Shards -> Global Single-Scale FP8_E4M3
        # ------------------------------------------------------------------
        t4 = time.perf_counter()
        if len(ple_shard_keys) != PLE_SHARD_COUNT:
            raise ValueError(f"Expected {PLE_SHARD_COUNT} PLE shards, found {len(ple_shard_keys)}")

        # Pass 1: exact global max(|all 128 PLE shards|)
        global_ple_amax = 0.0
        for i in range(PLE_SHARD_COUNT):
            key = f"{PLE_PREFIX}.ngram_embedding.shard_{i}.weight"
            shard_t = reader.get(key).to(device=device)
            shard_amax = float(shard_t.abs().amax().to(torch.float32).item())
            if shard_amax > global_ple_amax:
                global_ple_amax = shard_amax
            del shard_t
        ple_global_scale = (global_ple_amax / _E4M3_MAX) if global_ple_amax > 0.0 else 1.0
        print(
            f"[hx6-quant] PLE Pass 1 amax={global_ple_amax:.8f} -> "
            f"global weight_scale={ple_global_scale:.8e} (F32) in {time.perf_counter() - t4:.1f}s",
            flush=True,
        )

        # Pass 2: quantize and write in 4 shards of 32 planes each (~4.77 GiB/shard)
        shards_per_file = 32
        for file_idx in range(PLE_SHARD_COUNT // shards_per_file):
            out_tensors: dict[str, torch.Tensor] = {}
            if file_idx == 0:
                out_tensors[f"{PLE_PREFIX}.ngram_embedding.weight_scale"] = torch.tensor(
                    [ple_global_scale], dtype=torch.float32
                )
            start_i = file_idx * shards_per_file
            end_i = start_i + shards_per_file
            for i in range(start_i, end_i):
                key = f"{PLE_PREFIX}.ngram_embedding.shard_{i}.weight"
                handled_source_keys.add(key)
                shard_bf16 = reader.get(key)
                q_fp8, sig, err = quantize_ple_shard_fp8(
                    shard_bf16, ple_global_scale, device=device
                )
                del shard_bf16
                _record_sqnr(sqnr_stats["ple_fp8"], sig, err, key)
                out_tensors[key] = q_fp8
            total_payload_bytes += _write_shard(
                output_dir, f"model-ple-fp8-{file_idx:02d}.safetensors", out_tensors, weight_map
            )
            del out_tensors
            print(
                f"[hx6-quant] PLE file {file_idx + 1}/4 written "
                f"(SQNR={sqnr_stats['ple_fp8'].aggregate_sqnr_db():.2f} dB, "
                f"elapsed={time.perf_counter() - t4:.1f}s)",
                flush=True,
            )
        t_ple = time.perf_counter() - t4

        unhandled = all_source_keys - handled_source_keys
        if unhandled:
            raise RuntimeError(f"Unhandled source tensors ({len(unhandled)}): {sorted(unhandled)[:10]}")

    # ----------------------------------------------------------------------
    # Stage 5: Index, config.json, and Frontend Assets
    # ----------------------------------------------------------------------
    index_obj = {
        "metadata": {
            "total_size": total_payload_bytes,
        },
        "weight_map": dict(sorted(weight_map.items())),
    }
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n"
    )
    _write_config_json(source_dir, output_dir, lm_head_quantization=lm_head_mode)
    _copy_frontend_and_metadata(source_dir, output_dir)

    t_quant_total = time.perf_counter() - t_start
    result: dict[str, Any] = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "device": str(device),
        "lm_head_quantization": lm_head_mode,
        "total_tensors": len(weight_map),
        "total_shards": len(set(weight_map.values())),
        "total_payload_bytes": total_payload_bytes,
        "ple_global_amax": global_ple_amax,
        "ple_global_scale": ple_global_scale,
        "sqnr": {k: v.to_dict() for k, v in sqnr_stats.items()},
        "timings_sec": {
            "moe_hx6": round(t_moe, 2),
            "dense_hx8": round(t_dense, 2),
            "kept_and_mtp": round(t_kept, 2),
            "ple_fp8": round(t_ple, 2),
            "quantize_total": round(t_quant_total, 2),
        },
    }

    if verify:
        t_v = time.perf_counter()
        verification = verify_output_checkpoint(output_dir, check_values=True, device=device)
        result["verification"] = verification
        result["timings_sec"]["verify"] = round(time.perf_counter() - t_v, 2)
        result["timings_sec"]["wall_total"] = round(time.perf_counter() - t_start, 2)

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2) + "\n")

    return result


# ---------------------------------------------------------------------------
# Full Output Checkpoint Verifier (Metadata + Every Tensor Value Audit)
# ---------------------------------------------------------------------------
def _tensor_component(name: str) -> str:
    if name.startswith("mtp."):
        return "mtp"
    if ".ngram_embedding." in name:
        return "ple_tables"
    if name.startswith("model.visual."):
        return "vision"
    if ".mlp.experts." in name:
        return "decoder_experts"
    return "decoder_other"


def verify_output_checkpoint(
    output_dir: Path,
    *,
    check_values: bool = True,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Verify config, index, shard headers, byte budgets, frontend assets, and zero NaN/Inf."""
    dev = torch.device(device)
    config = json.loads((output_dir / "config.json").read_text())
    qc = config.get("quantization_config", {})
    if qc.get("quant_method") != "modelopt_mixed":
        raise ValueError(f"Expected quant_method='modelopt_mixed', got {qc.get('quant_method')!r}")
    if qc.get("quant_algo") != "MIXED_PRECISION":
        raise ValueError(f"Expected quant_algo='MIXED_PRECISION', got {qc.get('quant_algo')!r}")
    if qc.get("kv_cache_quant_algo") is not None:
        raise ValueError(f"Expected kv_cache_quant_algo=None, got {qc.get('kv_cache_quant_algo')!r}")
    if config.get("text_config", {}).get("ple_embedding_dtype") != "fp8":
        raise ValueError("Expected text_config.ple_embedding_dtype == 'fp8'")
    if config.get("vision_config", {}).get("depth") != 27:
        raise ValueError("Vision tower config missing or altered (Vision MUST stay ON)")

    ql = qc.get("quantized_layers", {})
    algo_counts = Counter(v.get("quant_algo") for v in ql.values())
    has_plain8_lm_head = "lm_head" in ql
    if has_plain8_lm_head:
        expected_counts = Counter({"HEXINT6": 40, "HEXINT8": 279, "FP8": 1, "PLAIN8": 1})
        expected_len = 321
        lm_cfg = ql["lm_head"]
        if (
            lm_cfg.get("quant_algo") != "PLAIN8"
            or lm_cfg.get("rht_block_size") != 1
            or lm_cfg.get("group_size") not in (QUANT_GROUP_SIZE, -1)
        ):
            raise ValueError(f"Invalid Plain8 lm_head config: {lm_cfg!r}")
    else:
        expected_counts = Counter({"HEXINT6": 40, "HEXINT8": 279, "FP8": 1})
        expected_len = 320
    if len(ql) != expected_len or algo_counts != expected_counts:
        raise ValueError(f"Unexpected quantized_layers breakdown: len={len(ql)}, counts={dict(algo_counts)}")

    # Verify required frontend assets
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                  "preprocessor_config.json", "generation_config.json"):
        p = output_dir / fname
        if not p.is_file() or p.stat().st_size == 0:
            raise ValueError(f"Missing or empty frontend asset: {p}")
    tok_cfg = json.loads((output_dir / "tokenizer_config.json").read_text())
    if tok_cfg.get("tokenizer_class") != "TokenizersBackend" or not tok_cfg.get("response_template"):
        raise ValueError("Root tokenizer_config.json missing TokenizersBackend / response_template")

    # Verify index and every safetensors header (strict contiguous byte coverage, no holes/overlaps)
    index = json.loads((output_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    shard_names = sorted(set(weight_map.values()))
    tensors_meta: dict[str, tuple[str, tuple[int, ...], int, str]] = {}
    comp_bytes: Counter[str] = Counter()
    comp_counts: Counter[str] = Counter()
    dtype_counts: Counter[str] = Counter()

    for sh in shard_names:
        sh_path = output_dir / sh
        file_size = sh_path.stat().st_size
        with sh_path.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        data_start = 8 + hlen
        ranges: list[tuple[int, int, str]] = []
        for name, entry in hdr.items():
            if name == "__metadata__":
                continue
            dtype = entry["dtype"]
            shape = tuple(entry["shape"])
            start, end = entry["data_offsets"]
            if dtype not in _SAFETENSORS_DTYPE_BYTES:
                raise ValueError(f"{sh}/{name}: unexpected dtype {dtype}")
            nbytes = math.prod(shape) * _SAFETENSORS_DTYPE_BYTES[dtype]
            if end - start != nbytes or end > file_size - data_start:
                raise ValueError(f"{sh}/{name}: invalid byte range [{start}, {end}) vs {nbytes}")
            if weight_map.get(name) != sh:
                raise ValueError(f"{sh}/{name}: index mismatch ({weight_map.get(name)!r})")
            if name in tensors_meta:
                raise ValueError(f"Duplicate tensor across shards: {name}")
            tensors_meta[name] = (dtype, shape, nbytes, sh)
            ranges.append((start, end, name))
            comp = _tensor_component(name)
            comp_bytes[comp] += nbytes
            comp_counts[comp] += 1
            dtype_counts[dtype] += 1
        ranges.sort()
        cursor = 0
        for start, end, name in ranges:
            if start != cursor:
                raise ValueError(f"{sh}: hole/overlap at {name}: expected {cursor}, got {start}")
            cursor = end
        if data_start + cursor != file_size:
            raise ValueError(f"{sh}: trailing bytes ({data_start + cursor} != {file_size})")

    missing = set(weight_map) - set(tensors_meta)
    if missing:
        raise ValueError(f"Indexed tensors missing from shards: {sorted(missing)[:5]}")

    total_bytes = sum(v[2] for v in tensors_meta.values())
    declared_total = index.get("metadata", {}).get("total_size")
    if declared_total != total_bytes:
        raise ValueError(f"Index total_size mismatch: declared={declared_total} vs actual={total_bytes}")

    # Verify exact expected tensor shapes/dtypes for all HX6 experts, HX8 dense, and FP8 PLE
    for layer in range(NUM_LAYERS):
        p = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"
        for proj, w_sh, s_sh in (
            ("gate_proj", (256, 512, 384), (256, 512, 16)),
            ("up_proj", (256, 512, 384), (256, 512, 16)),
            ("down_proj", (256, 2048, 96), (256, 2048, 4)),
        ):
            dt, sh, _, _ = tensors_meta[f"{p}.{proj}.weight"]
            if dt != "U32" or sh != w_sh:
                raise ValueError(f"{p}.{proj}.weight: expected U32 {w_sh}, got {dt} {sh}")
            dt, sh, _, _ = tensors_meta[f"{p}.{proj}.weight_scale"]
            if dt != "F16" or sh != s_sh:
                raise ValueError(f"{p}.{proj}.weight_scale: expected F16 {s_sh}, got {dt} {sh}")

    for prefix in dense_hx8_seed_map(NUM_LAYERS):
        dt, sh, _, _ = tensors_meta[f"{prefix}.weight"]
        sdt, ssh, _, _ = tensors_meta[f"{prefix}.weight_scale"]
        if dt != "I8" or sdt != "F16" or len(sh) != 2 or ssh != (sh[0], sh[1] // 128):
            raise ValueError(f"{prefix}: bad HX8 shapes/dtypes ({dt} {sh}, {sdt} {ssh})")

    if has_plain8_lm_head:
        lm_gs = ql["lm_head"]["group_size"]
        dt, sh, _, _ = tensors_meta["lm_head.weight"]
        sdt, ssh, _, _ = tensors_meta["lm_head.weight_scale"]
        expected_scale_cols = 1 if lm_gs == -1 else sh[1] // lm_gs
        if dt != "I8" or sdt != "F16" or len(sh) != 2 or ssh != (sh[0], expected_scale_cols):
            raise ValueError(f"lm_head: bad PLAIN8 shapes/dtypes ({dt} {sh}, {sdt} {ssh})")

    ws_dt, ws_sh, _, _ = tensors_meta[f"{PLE_PREFIX}.ngram_embedding.weight_scale"]
    if ws_dt != "F32" or ws_sh != (1,):
        raise ValueError(f"PLE weight_scale expected F32 (1,), got {ws_dt} {ws_sh}")
    for i in range(PLE_SHARD_COUNT):
        dt, sh, _, _ = tensors_meta[f"{PLE_PREFIX}.ngram_embedding.shard_{i}.weight"]
        if dt != "F8_E4M3" or sh != (1250028, 128):
            raise ValueError(f"PLE shard {i}: expected F8_E4M3 (1250028, 128), got {dt} {sh}")

    nan_inf_count = 0
    range_violations = 0
    checked_tensors = 0
    if check_values:
        for sh in shard_names:
            with safe_open(str(output_dir / sh), framework="pt", device="cpu") as f:
                for name in f.keys():
                    t = f.get_tensor(name)
                    checked_tensors += 1
                    if t.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn):
                        tv = t.to(device=dev)
                        if tv.dtype == torch.float8_e4m3fn:
                            ok = bool(torch.isfinite(tv.to(torch.float32)).all().item())
                        else:
                            ok = bool(torch.isfinite(tv).all().item())
                        if not ok:
                            nan_inf_count += 1
                            raise ValueError(f"NaN/Inf detected in {sh}/{name}")
                        if name.endswith(".weight_scale"):
                            if float(tv.to(torch.float32).amin().item()) < 0.0:
                                range_violations += 1
                                raise ValueError(f"Negative scale in {sh}/{name}")
                            if ".ngram_embedding.weight_scale" in name and float(tv.item()) <= 0.0:
                                range_violations += 1
                                raise ValueError(f"Non-positive PLE global scale in {sh}/{name}")
                        del tv
                    elif t.dtype == torch.int8:
                        tv = t.to(device=dev)
                        if int(tv.amin().item()) < -127 or int(tv.amax().item()) > 127:
                            range_violations += 1
                            raise ValueError(f"HX8 int8 out of [-127, 127] in {sh}/{name}")
                        del tv
                    elif t.dtype == torch.uint32:
                        # Spot-check unpack range [-31, 31] on GPU (fast vectorized check on all elements!)
                        tv = t.to(device=dev)
                        unpacked = unpack_hx6(tv)
                        if int(unpacked.amin().item()) < -31 or int(unpacked.amax().item()) > 31:
                            range_violations += 1
                            raise ValueError(f"HX6 unpacked out of [-31, 31] in {sh}/{name}")
                        del tv, unpacked

    gpu_core_bytes = comp_bytes["decoder_experts"] + comp_bytes["decoder_other"] + comp_bytes["vision"]
    return {
        "status": "PASS",
        "tensor_count": len(tensors_meta),
        "shard_count": len(shard_names),
        "checked_tensors": checked_tensors,
        "nan_inf_count": nan_inf_count,
        "range_violations": range_violations,
        "quantized_layers_counts": dict(algo_counts),
        "dtype_counts": dict(dtype_counts),
        "gpu_core_bytes": gpu_core_bytes,
        "gpu_core_gib": round(gpu_core_bytes / (1024**3), 4),
        "gpu_core_gb": round(gpu_core_bytes / 1e9, 4),
        "ple_bytes": comp_bytes["ple_tables"],
        "ple_gib": round(comp_bytes["ple_tables"] / (1024**3), 4),
        "mtp_bytes": comp_bytes["mtp"],
        "mtp_gib": round(comp_bytes["mtp"] / (1024**3), 4),
        "total_payload_bytes": total_bytes,
        "total_payload_gib": round(total_bytes / (1024**3), 4),
        "components": {
            k: {"tensor_count": comp_counts[k], "bytes": comp_bytes[k], "gib": round(comp_bytes[k] / (1024**3), 4)}
            for k in sorted(comp_bytes)
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline GPU-accelerated HexInt6/HexInt8 (HX6/HX8) quantizer for Qwen4-35B-A3B"
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to source full BF16 Qwen4-35B-A3B snapshot.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for the quantized HX6/HX8 checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Torch device for quantization (e.g. cuda:0 or cpu).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write machine-readable JSON quantization + verification report.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip quantization and only verify an existing output checkpoint.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip full value verification pass after quantization.",
    )
    parser.add_argument(
        "--quantize-lm-head",
        type=str,
        choices=("none", "plain8", "plain8_row"),
        default="none",
        help=(
            "Optional offline unrotated Plain8 (INT8) quantization for lm_head "
            "('none' keeps BF16, 'plain8' uses block-128, 'plain8_row' uses per-row)."
        ),
    )
    parser.add_argument(
        "--lm-head-amax",
        action="store_true",
        help="Use fast amax scaling instead of 8-point mse_grid when --quantize-lm-head is enabled.",
    )
    parser.add_argument(
        "--verify-gate-up-against-mxfp8",
        type=Path,
        default=None,
        help="Optional MXFP8 checkpoint path to verify BF16 gate_up_proj [gate; up] split order.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    if args.verify_gate_up_against_mxfp8 is not None:
        gate_up_res = verify_gate_up_order(args.source, args.verify_gate_up_against_mxfp8)
        print(json.dumps({"gate_up_order_verification": gate_up_res}, indent=2), flush=True)

    if args.verify_only:
        res = verify_output_checkpoint(args.output, check_values=True, device=device)
        print(json.dumps(res, indent=2), flush=True)
        return

    res = quantize_checkpoint(
        args.source,
        args.output,
        device=device,
        verify=not args.no_verify,
        report_path=args.report_json,
        lm_head_quantization=args.quantize_lm_head,
        lm_head_mse_grid=not args.lm_head_amax,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
