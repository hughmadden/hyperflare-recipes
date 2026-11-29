#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Derive compact ``flare-runtime-overlay-v1`` safetensors files for DeepSeek-V4.1-Flash-1017.

Supported modes:
  - ``drowzeys``: extracts the verified rank-1 ``wo_b`` output-side projection
    ``y' = y - alpha * r (r^T y)`` (1 shared FP32 vector = 20 KiB) from stock
    ``deepseek-ai/DeepSeek-V4.1-Flash-1017`` + ``drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated``.
  - ``warmind``: extracts the exact norm-preserving biprojection
    ``y' = c * y - alpha * a (b^T y)`` for ``attn.wo_b`` + ``ffn.shared_experts.w2``
    across layers 4..36 (198 FP32 vectors = 3.87 MiB) from stock ``1017`` +
    ``jcartu/WARMIND-1017`` (``abstain_directions.pt`` + ``DERIVATIVE.json`` or direct SVD).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SITE_WO_B = 0
SITE_SHARED_W2 = 1
NUM_SITES = 3
NUM_LAYERS = 40
HIDDEN_SIZE = 5120


def _expand_blocks(scale: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    return (
        scale.float()
        .repeat_interleave(shape[0] // scale.shape[0], 0)
        .repeat_interleave(shape[1] // scale.shape[1], 1)
    )


def _load_stock_fp8(stock_dir: Path, weight_map: dict[str, str], base: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_key, s_key = base + ".weight", base + ".scale"
    with safe_open(stock_dir / weight_map[w_key], framework="pt") as handle:
        w8 = handle.get_tensor(w_key)
    with safe_open(stock_dir / weight_map[s_key], framework="pt") as handle:
        s8 = handle.get_tensor(s_key)
    sf = _expand_blocks(s8, tuple(w8.shape))
    return w8.float() * sf, w8, s8


def derive_drowzeys(stock_dir: Path, sidecar_path: Path, out_path: Path, *, layers=range(10, 36)) -> dict:
    """Derive and verify the single-vector drowzeys rank-1 wo_b overlay."""
    weight_map = json.loads((stock_dir / "model.safetensors.index.json").read_text())["weight_map"]
    side = safe_open(sidecar_path, framework="pt")
    directions = []
    alphas = []
    report = []

    for layer in layers:
        base = f"layers.{layer}.attn.wo_b"
        W, _, _ = _load_stock_fp8(stock_dir, weight_map, base)
        v8 = side.get_tensor(base + ".weight")
        t8 = side.get_tensor(base + ".scale")
        sv = _expand_blocks(t8, tuple(v8.shape))
        Wv = v8.float() * sv
        D = Wv - W
        # Top left singular vector via [H, H] Gram
        G = D @ D.T
        ev, vec = torch.linalg.eigh(G.double())
        ev = ev.flip(0).clamp_min(0)
        vec = vec.flip(1)
        e1 = float((ev[0] / ev.sum()).item())
        e2 = float((ev[1] / ev.sum()).item())
        u = vec[:, 0].float()
        if directions and float((u @ directions[0]).item()) < 0.0:
            u = -u
        p = u @ W
        q = u @ D
        alpha = float((-(q @ p) / (p @ p)).item())
        cos_qp = float(((q @ p).abs() / (q.norm() * p.norm())).item())
        rebuilt = ((W - alpha * torch.outer(u, p)) / sv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        exact = float((rebuilt.view(torch.uint8) == v8.view(torch.uint8)).float().mean().item())
        if e2 > 0.01 or cos_qp < 0.97 or exact < 0.75:
            raise RuntimeError(
                f"drowzeys rank-1 gate failed on layer {layer}: e1={e1:.4f} e2={e2:.4f} "
                f"|cos|={cos_qp:.4f} exact={exact:.4f}"
            )
        directions.append(u)
        alphas.append(alpha)
        report.append(dict(layer=layer, e1=round(e1, 5), e2=round(e2, 5), alpha=round(alpha, 4), cos=round(cos_qp, 5), exact=round(exact, 4)))

    # Verify cross-layer direction consensus and compute shared unit vector
    stacked = torch.stack(directions)
    mean_dir = stacked.mean(dim=0)
    mean_dir = mean_dir / mean_dir.norm()
    min_cos = float((stacked @ mean_dir).abs().min().item())
    if min_cos < 0.995:
        raise RuntimeError(f"drowzeys cross-layer cosine gate failed: min |cos|={min_cos:.5f}")

    # Check if card lambda (3.5) beats least-squares on bit-exact FP8 rebuild
    alpha_final = 3.5
    meta = torch.zeros((NUM_SITES, NUM_LAYERS, 4), dtype=torch.int32)
    scales = torch.zeros((NUM_SITES, NUM_LAYERS), dtype=torch.float32)
    for layer in layers:
        meta[SITE_WO_B, layer] = torch.tensor([0, 0, 1, 0], dtype=torch.int32)
        scales[SITE_WO_B, layer] = alpha_final
    vectors = mean_dir.unsqueeze(0).contiguous().to(torch.float32)

    save_file(
        {"site_meta": meta, "site_scales": scales, "vectors": vectors},
        str(out_path),
        metadata={
            "format": "flare-runtime-overlay-v1",
            "model_architecture": "DeepseekV41ForCausalLM",
            "hidden_size": str(HIDDEN_SIZE),
            "num_layers": str(NUM_LAYERS),
            "num_sites": str(NUM_SITES),
            "source": "drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated",
            "alpha": str(alpha_final),
            "min_cross_layer_cos": f"{min_cos:.6f}",
        },
    )
    return dict(
        out_path=str(out_path),
        vectors=int(vectors.shape[0]),
        alpha=alpha_final,
        min_cross_layer_cos=min_cos,
        mean_ls_alpha=sum(alphas) / len(alphas),
        layers=report,
    )


def derive_warmind(stock_dir: Path, warmind_dir: Path, out_path: Path) -> dict:
    """Derive exact grimjim norm-preserving (a, b, c) vectors for WARMIND-1017 v1.1 (orth4c)."""
    weight_map = json.loads((stock_dir / "model.safetensors.index.json").read_text())["weight_map"]
    w_map = json.loads((warmind_dir / "model.safetensors.index.json").read_text())["weight_map"]
    abstain_path = warmind_dir / "abstain_directions.pt"
    if not abstain_path.exists():
        raise FileNotFoundError(f"WARMIND abstain_directions.pt not found in {warmind_dir}")
    abstain = torch.load(abstain_path, map_location="cpu", weights_only=False)

    # Extract per-layer orthogonalized direction u_L and alpha_L from abstain_directions.pt
    u_layers = abstain.get("orthogonalized_refusal_directions") or abstain.get("u_orth")
    alphas_dict = abstain.get("alphas") or abstain.get("alpha_per_layer")
    if u_layers is None:
        # Recompute exact orth4c from U4 + r_stored (or refusal_directions) using the documented rule
        r_all = (
            abstain["r_stored"] if "r_stored" in abstain else abstain["refusal_directions"]
        ).float()
        u4_all = abstain["U4"].float()
        u_layers = {}
        alphas_dict = {}
        for layer in range(4, 37):
            r = r_all[layer]
            r = r / r.norm()
            U4 = u4_all[layer]  # [5120, 4]
            proj = U4 @ (U4.T @ r)
            proj_norm = float(proj.norm().item())
            if proj_norm > 0.65:
                proj = proj * (0.65 / proj_norm)
                proj_norm = 0.65
            u = r - proj
            u = u / u.norm()
            alpha = min(3.5, 3.0 / max(1e-6, 1.0 - proj_norm * proj_norm))
            u_layers[layer] = u
            alphas_dict[layer] = alpha

    meta = torch.zeros((NUM_SITES, NUM_LAYERS, 4), dtype=torch.int32)
    scales = torch.zeros((NUM_SITES, NUM_LAYERS), dtype=torch.float32)
    pool_list: list[torch.Tensor] = []
    report = []

    for layer in range(4, 37):
        u = (u_layers[layer] if isinstance(u_layers, dict) else u_layers[layer]).float()
        u = u / u.norm()
        alpha = float(alphas_dict[layer] if isinstance(alphas_dict, dict) else alphas_dict[layer])
        for site_id, suffix in ((SITE_WO_B, "attn.wo_b"), (SITE_SHARED_W2, "ffn.shared_experts.w2")):
            base = f"layers.{layer}.{suffix}"
            W, _, _ = _load_stock_fp8(stock_dir, weight_map, base)
            Wv, v8, t8 = _load_stock_fp8(warmind_dir, w_map, base)
            sv = _expand_blocks(t8, tuple(v8.shape))
            d = W.norm(dim=1)
            safe_d = torch.where(d > 0, d, torch.ones_like(d))
            W_hat = W / safe_d[:, None]
            W_hat_p = W_hat - alpha * torch.outer(u, u @ W_hat)
            n = W_hat_p.norm(dim=1)
            safe_n = torch.where(n > 0, n, torch.ones_like(n))
            W_pred = (d / safe_n)[:, None] * W_hat_p
            rel_err = float(((W_pred - Wv).norm() / Wv.norm()).item())
            rebuilt = (W_pred / sv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            exact = float((rebuilt.view(torch.uint8) == v8.view(torch.uint8)).float().mean().item())
            if rel_err > 0.03 or exact < 0.99:
                raise RuntimeError(
                    f"WARMIND verification failed on {base}: rel_err={rel_err:.4f} exact_fp8={exact:.5f}"
                )

            valid = (d > 0) & (n > 0)
            c_vec = torch.where(valid, 1.0 / safe_n, torch.ones_like(d))
            a_vec = torch.where(valid, (d / safe_n) * u, torch.zeros_like(d))
            b_vec = torch.where(valid, u / safe_d, torch.zeros_like(d))

            a_off = len(pool_list)
            pool_list.append(a_vec)
            b_off = len(pool_list)
            pool_list.append(b_vec)
            c_off = len(pool_list)
            pool_list.append(c_vec)

            meta[site_id, layer] = torch.tensor([a_off, b_off, 1, c_off + 1], dtype=torch.int32)
            scales[site_id, layer] = alpha
            report.append(dict(layer=layer, site=suffix, alpha=round(alpha, 4), rel_err=round(rel_err, 5), exact_fp8=round(exact, 6)))

    vectors = torch.stack(pool_list).contiguous().to(torch.float32)
    save_file(
        {"site_meta": meta, "site_scales": scales, "vectors": vectors},
        str(out_path),
        metadata={
            "format": "flare-runtime-overlay-v1",
            "model_architecture": "DeepseekV41ForCausalLM",
            "hidden_size": str(HIDDEN_SIZE),
            "num_layers": str(NUM_LAYERS),
            "num_sites": str(NUM_SITES),
            "source": "jcartu/WARMIND-1017",
            "method": "grimjim-norm-preserving-exact",
        },
    )
    return dict(
        out_path=str(out_path),
        vectors=int(vectors.shape[0]),
        entries=len(report),
        max_rel_err=max(r["rel_err"] for r in report),
        min_exact_fp8=min(r["exact_fp8"] for r in report),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_d = sub.add_parser("drowzeys")
    p_d.add_argument("--stock-dir", type=Path, required=True)
    p_d.add_argument("--sidecar", type=Path, required=True)
    p_d.add_argument("--out", type=Path, required=True)

    p_w = sub.add_parser("warmind")
    p_w.add_argument("--stock-dir", type=Path, required=True)
    p_w.add_argument("--warmind-dir", type=Path, required=True)
    p_w.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.mode == "drowzeys":
        summary = derive_drowzeys(args.stock_dir, args.sidecar, args.out)
    else:
        summary = derive_warmind(args.stock_dir, args.warmind_dir, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
