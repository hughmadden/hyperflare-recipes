#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU-accelerated offline HexInt (HX8 / HX6) checkpoint quantizer for dense Gemma 4 models.

Works for both Artemis-31B-v1.2 (60L) and Spectre-37B-v1 (72L) by reading layer
geometry from config.json. Matches Hugh Madden HexInt / RHT-128 / mse_grid math:
  - Supports three ``--mode`` presets:
    - ``hx8``: quantizes all attention + MLP linears to ``HEXINT8`` (``int8 [N, K]``).
    - ``hx8-attn-hx6-mlp``: attention linears in ``HEXINT8``, MLP linears in
      ``HEXINT6`` (packed ``uint32 [N, (K // 16) * 3]``).
    - ``hx6``: quantizes all attention + MLP linears to ``HEXINT6``.
  - Quantizes every layer ``self_attn.{q,k,v,o}_proj`` (skipping ``v_proj`` when
    absent for ``attention_k_eq_v=True``) and ``mlp.{gate,up,down}_proj`` with
    ``float16 weight_scale [N, K // 128]``.
  - Uses shared deterministic ``rht_seed`` per input-sharing group per layer
    (q/k/v share base+1, o_proj base+2, gate/up share base+3, down_proj base+4).
  - Preserves tied ``embed_tokens`` (lm_head), norms, ``layer_scalar``, and all
    vision tower tensors verbatim in BF16.
  - Emits ``modelopt_mixed`` / ``MIXED_PRECISION`` ``quantization_config`` accepted
    by ``ignition.preparation.quantization``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

RHT_BLOCK_SIZE = 128
QUANT_GROUP_SIZE = 128
MSE_CLIP_RATIOS: tuple[float, ...] = (0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00)
_FP16_MIN_SUBNORMAL = float(2.0**-24)
_FP16_MAX = 65504.0
_MSE_GRID_CHUNK_BYTES = 128 * 1024 * 1024
_HADAMARD_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

_LAYER_LINEAR_RE = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\.(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj)))\.weight$"
)

_COPY_SUFFIXES = (
    ".json",
    ".jinja",
    ".model",
    ".txt",
    ".md",
    "LICENSE",
)


def configure_ieee_fp32() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.set_float32_matmul_precision("highest")
        except Exception:
            pass


def make_hadamard_128(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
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
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    mixed = ((int(seed) * 0x9E3779B97F4A7C15) ^ (int(k) * 0xBF58476D1CE4E5B9)) & 0x7FFFFFFFFFFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(mixed)
    signs = torch.randint(0, 2, (k,), generator=gen, dtype=torch.int8) * 2 - 1
    return signs.to(device=torch.device(device), dtype=dtype).contiguous()


def rht_forward_128(w: torch.Tensor, seed: int) -> torch.Tensor:
    k = w.shape[-1]
    if k % RHT_BLOCK_SIZE != 0:
        raise ValueError(f"Last dim K={k} must be divisible by {RHT_BLOCK_SIZE}")
    wf = w.to(torch.float32)
    signs = make_rht_signs(seed, k, device=wf.device, dtype=torch.float32)
    h128 = make_hadamard_128(device=wf.device, dtype=torch.float32)
    return ((wf * signs).reshape(-1, RHT_BLOCK_SIZE) @ h128).reshape(wf.shape)


def quantize_int_mse_grid(
    w_rot: torch.Tensor,
    bits: int = 8,
    *,
    group_size: int = QUANT_GROUP_SIZE,
    ratios: tuple[float, ...] = MSE_CLIP_RATIOS,
) -> tuple[torch.Tensor, torch.Tensor]:
    qmax = float((1 << (bits - 1)) - 1)
    k = w_rot.shape[-1]
    out_scale_shape = (*w_rot.shape[:-1], k // group_size)
    xf = w_rot.to(torch.float32).contiguous()
    x_blk = xf.reshape(-1, group_size)
    n_blocks = x_blk.shape[0]

    ratios_t = torch.tensor(ratios, device=xf.device, dtype=torch.float32)
    r_cnt = ratios_t.numel()
    ratios_view = ratios_t.view(r_cnt, 1, 1)
    chunk_blocks = max(1, _MSE_GRID_CHUNK_BYTES // max(1, r_cnt * group_size * 4))

    q_out = torch.empty((n_blocks, group_size), dtype=torch.int8, device=xf.device)
    s_out = torch.empty((n_blocks,), dtype=torch.float16, device=xf.device)

    for b0 in range(0, n_blocks, chunk_blocks):
        b1 = min(b0 + chunk_blocks, n_blocks)
        n_c = b1 - b0
        xb = x_blk[b0:b1]
        amax = xb.abs().amax(dim=-1, keepdim=True)
        nz = amax > 0.0
        safe_ab = torch.where(nz, amax, torch.ones_like(amax))

        raw_s = (amax.unsqueeze(0) * ratios_view) / qmax
        s_fp16 = raw_s.clamp(min=_FP16_MIN_SUBNORMAL, max=_FP16_MAX).to(torch.float16)
        s_r = torch.where(nz.unsqueeze(0), s_fp16.to(torch.float32), torch.ones_like(raw_s))

        q_r = torch.round(xb.unsqueeze(0) / s_r).clamp(-qmax, qmax)
        x_norm = (xb / safe_ab).unsqueeze(0)
        s_norm = s_r / safe_ab.unsqueeze(0)
        err = q_r * s_norm - x_norm
        best_idx = (err * err).mean(dim=-1).argmin(dim=0)

        row_idx = torch.arange(n_c, device=xf.device)
        q_best = torch.where(nz, q_r[best_idx, row_idx], torch.zeros_like(xb)).to(torch.int8)
        s_best = torch.where(nz.squeeze(-1), s_fp16[best_idx, row_idx, 0], torch.zeros(n_c, dtype=torch.float16, device=xf.device))
        q_out[b0:b1] = q_best
        s_out[b0:b1] = s_best

    return q_out.reshape(w_rot.shape).contiguous(), s_out.reshape(out_scale_shape).contiguous()


def rht_seed_for_projection(layer: int, subname: str) -> int:
    base = 10000 + int(layer) * 16
    if subname in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
        return base + 1
    if subname == "self_attn.o_proj":
        return base + 2
    if subname in ("mlp.gate_proj", "mlp.up_proj"):
        return base + 3
    if subname == "mlp.down_proj":
        return base + 4
    raise ValueError(f"unexpected projection {subname!r}")


def copy_metadata_files(src: Path, dst: Path) -> None:
    for entry in sorted(src.iterdir()):
        if not entry.is_file():
            continue
        if entry.name.endswith(".safetensors") or entry.name == "model.safetensors.index.json":
            continue
        if entry.name == "config.json":
            continue
        if any(entry.name.endswith(s) or entry.name == s for s in _COPY_SUFFIXES):
            shutil.copy2(entry, dst / entry.name)


def quantize_checkpoint(src: Path, dst: Path, *, device: str, mode: str, assistant_dir: Path | None) -> None:
    if mode not in ("hx8", "hx8-attn-hx6-mlp", "hx6"):
        raise ValueError(f"unsupported mode {mode!r}; expected one of ('hx8', 'hx8-attn-hx6-mlp', 'hx6')")
    configure_ieee_fp32()
    t0 = time.monotonic()
    src = src.resolve()
    dst = dst.resolve()
    if src.resolve() == dst.resolve():
        raise ValueError("src and dst must be distinct directories")
    dst.mkdir(parents=True, exist_ok=True)

    config = json.loads((src / "config.json").read_text())
    index_path = src / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text())
        shard_files = sorted(set(index_data["weight_map"].values()))
    else:
        shard_files = sorted(p.name for p in src.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"no safetensors shards found in {src}")

    dev = torch.device(device)
    new_weight_map: dict[str, str] = {}
    quantized_layers: dict[str, dict[str, Any]] = {}
    quant_count = 0
    kept_count = 0
    orig_bytes = 0
    out_bytes = 0

    for shard_idx, shard_name in enumerate(shard_files):
        in_shard = src / shard_name
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(in_shard), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for key in keys:
                tensor = f.get_tensor(key)
                orig_bytes += tensor.numel() * tensor.element_size()
                m = _LAYER_LINEAR_RE.match(key)
                if m is not None:
                    prefix, layer_str, subname = m.group(1), m.group(2), m.group(3)
                    n, k = tensor.shape
                    if tensor.dtype != torch.bfloat16 or tensor.ndim != 2 or k % 128 != 0 or n % 16 != 0:
                        raise ValueError(f"{key}: expected 2D BF16 [N%16==0, K%128==0], got {tensor.dtype} {tuple(tensor.shape)}")
                    seed = rht_seed_for_projection(int(layer_str), subname)
                    use_hx6 = (mode == "hx6") or (mode == "hx8-attn-hx6-mlp" and subname.startswith("mlp."))
                    w_rot = rht_forward_128(tensor.to(device=dev, dtype=torch.float32), seed)
                    if use_hx6:
                        from b12x.quantization.hexint import pack_16x6b_torch

                        q_i8, s_f16 = quantize_int_mse_grid(w_rot, bits=6, group_size=128)
                        w_u32 = pack_16x6b_torch(q_i8)
                        q_cpu = w_u32.cpu()
                        s_cpu = s_f16.cpu()
                        del w_rot, q_i8, w_u32, s_f16
                        algo = "HEXINT6"
                    else:
                        q_i8, s_f16 = quantize_int_mse_grid(w_rot, bits=8, group_size=128)
                        q_cpu = q_i8.cpu()
                        s_cpu = s_f16.cpu()
                        del w_rot, q_i8, s_f16
                        algo = "HEXINT8"
                    out_tensors[f"{prefix}.weight"] = q_cpu
                    out_tensors[f"{prefix}.weight_scale"] = s_cpu
                    new_weight_map[f"{prefix}.weight"] = shard_name
                    new_weight_map[f"{prefix}.weight_scale"] = shard_name
                    quantized_layers[prefix] = {
                        "quant_algo": algo,
                        "group_size": 128,
                        "rht_block_size": 128,
                        "rht_seed": seed,
                        "weight_block_size": [1, 128],
                    }
                    b = q_cpu.numel() * q_cpu.element_size() + s_cpu.numel() * s_cpu.element_size()
                    out_bytes += b
                    quant_count += 1
                else:
                    out_tensors[key] = tensor
                    new_weight_map[key] = shard_name
                    b = tensor.numel() * tensor.element_size()
                    out_bytes += b
                    kept_count += 1

        save_file(out_tensors, str(dst / shard_name), metadata={"format": "pt"})
        del out_tensors
        print(
            f"[{shard_idx + 1:2d}/{len(shard_files):2d}] {shard_name}: "
            f"quant={quant_count} kept={kept_count} "
            f"({out_bytes / 1024**3:.2f} / {orig_bytes / 1024**3:.2f} GiB) "
            f"[{time.monotonic() - t0:.1f}s]",
            flush=True,
        )

    if quant_count == 0:
        raise ValueError(f"no layer linear projections matched in {src}")

    config["quantization_config"] = {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "quantized_layers": dict(sorted(quantized_layers.items())),
    }
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": out_bytes}, "weight_map": new_weight_map}, indent=2) + "\n"
    )
    copy_metadata_files(src, dst)

    if assistant_dir is not None:
        link = dst / "assistant"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(assistant_dir.resolve())
        print(f"Linked assistant -> {assistant_dir.resolve()}")

    print(
        f"DONE in {time.monotonic() - t0:.1f}s: "
        f"{quant_count} linears ({mode}), {kept_count} preserved tensors, "
        f"{orig_bytes / 1024**3:.2f} GiB -> {out_bytes / 1024**3:.2f} GiB "
        f"({100.0 * (1.0 - out_bytes / orig_bytes):.1f}% smaller)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantize dense Gemma 4 BF16 checkpoint to HexInt (HX8 / HX8A-HX6M / HX6)"
    )
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode", choices=("hx8", "hx8-attn-hx6-mlp", "hx6"), default="hx8")
    parser.add_argument("--assistant-dir", type=Path, default=None, help="Optional MTP draft dir symlinked as dst/assistant")
    args = parser.parse_args()
    quantize_checkpoint(args.src, args.dst, device=args.device, mode=args.mode, assistant_dir=args.assistant_dir)


if __name__ == "__main__":
    main()
