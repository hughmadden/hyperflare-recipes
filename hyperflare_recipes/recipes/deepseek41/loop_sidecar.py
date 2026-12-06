# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash recurrent-depth loop adapter weights, math, and variant specs.

Implements exact mathematical parity with ``Looped-DeepSeek-V4.1-Flash``
(``sushi-dsv41-loop-v1``, ``exl3-mlx-dsv41-loop-v1``, and trainer ``loop_config.json``):
- FP32 ``WorkspaceEntry`` cross-pass residual injection (supporting both
  ``delta_rms_match=False`` and ``delta_rms_match=True``).
- Branchless per-request FP32 ``LoopCD-Hidden`` contrast (bit-identical at ``omega=0``).
- TP-sharded BF16 stem LoRA across all 8 adapted projections (``wq_a``, ``wkv``,
  ``wq_b``, grouped ``wo_a.g0..g7``, ``wo_b``, and ``shared_experts.{w1,w3,w2}``)
  with ``scale = alpha / rank`` pre-folded into ``B`` in FP32.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors

from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.preparation import contract as _contract
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container

LOOP_CD_OMEGA_PARAM = "loop_cd_omega"
LOOP_CD_DEFAULT_OMEGA = 0.3
LOOP_CD_MAX_OMEGA = 2.0
LOOP_RMS_EPS = 1e-6

LOOP_DEFAULT_CORE_START = 24
LOOP_DEFAULT_CORE_END = 36
LOOP_DEFAULT_CODA_LAYERS = (36, 37)
LOOP_HIDDEN_SIZE = 5120
LOOP_HC_MULT = 4
LOOP_NUM_LAYERS = 40
LOOP_MOE_INTERMEDIATE = 2304
LOOP_O_GROUPS = 8
LOOP_GROUP_WIDTH = 4096
LOOP_O_LORA_RANK = 1024
LOOP_Q_LORA_RANK = 1280
LOOP_KV_LORA_RANK = 512

LOOP_SUPPORTED_FORMATS = ("sushi-dsv41-loop-v1", "exl3-mlx-dsv41-loop-v1")

_TARGET_TO_ATTR: dict[str, str] = {
    "wq_a": "wq_a",
    "wq_b": "wq_b",
    "wkv": "wkv",
    "wo_a": "wo_a",
    "wo_b": "wo_b",
    "shexp_w1": "w1",
    "shexp_w3": "w3",
    "shexp_w2": "w2",
    "w1": "w1",
    "w3": "w3",
    "w2": "w2",
}


def parse_loop_depths(raw: str | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Parse and validate a sorted, duplicate-free tuple of loop depths in 1..8."""
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            raise ValueError("loop depths must be a non-empty comma-separated list of integers in 1..8")
        values: list[int] = []
        for part in parts:
            try:
                value = int(part)
            except ValueError as error:
                raise ValueError(f"loop depths contains invalid integer {part!r}") from error
            if not 1 <= value <= 8:
                raise ValueError(f"loop depths must lie in 1..8; got {value}")
            values.append(value)
    else:
        values = []
        for item in raw:
            if type(item) is not int or not 1 <= item <= 8:
                raise ValueError(f"loop depths must be integers in 1..8; got {item!r}")
            values.append(item)
        if not values:
            raise ValueError("loop depths must be non-empty")
    if len(set(values)) != len(values):
        raise ValueError(f"loop depths must not contain duplicates: {raw!r}")
    return tuple(sorted(values))


def graph_variant_for_depth(depth: int) -> str:
    """Map loop depth ``T`` to its Helios graph variant name (``''`` for stock ``T=1``)."""
    if type(depth) is not int or depth < 1:
        raise ValueError(f"loop depth must be a positive integer; got {depth!r}")
    return "" if depth == 1 else f"loop_t{depth}"


def sidecar_weight_bytes(
    world_size: int,
    *,
    num_entries: int = 2,
    num_adapted_layers: int = 14,
    lora_rank: int = 16,
    entry_rank: int = 128,
    hidden_size: int = LOOP_HIDDEN_SIZE,
    hc_mult: int = LOOP_HC_MULT,
    lora_dtype_bytes: int = 2,
) -> int:
    """Exact per-rank device byte count for TP-sharded loop entry + stem LoRA tensors."""
    shard = TensorParallelShard(0, world_size)
    g_first, g_last = shard.padded_partition(LOOP_O_GROUPS)
    local_groups = g_last - g_first
    i_first, i_last = shard.partition(LOOP_MOE_INTERMEDIATE, alignment=32)
    local_inter = i_last - i_first

    entry_elems = 2 * hc_mult * hidden_size + 2 * hidden_size * entry_rank + entry_rank * hidden_size
    entry_bytes = num_entries * entry_elems * 4  # FP32

    qkv_a_elems = hidden_size * (2 * lora_rank) + (2 * lora_rank) * (LOOP_Q_LORA_RANK + LOOP_KV_LORA_RANK)
    wq_b_elems = LOOP_Q_LORA_RANK * lora_rank + lora_rank * (local_groups * LOOP_GROUP_WIDTH)
    wo_a_elems = local_groups * (LOOP_GROUP_WIDTH * lora_rank + lora_rank * LOOP_O_LORA_RANK)
    wo_b_elems = (local_groups * LOOP_O_LORA_RANK) * lora_rank + lora_rank * hidden_size
    w13_elems = hidden_size * (2 * lora_rank) + (2 * lora_rank) * (2 * local_inter)
    w2_elems = local_inter * lora_rank + lora_rank * hidden_size
    layer_bytes = (qkv_a_elems + wq_b_elems + wo_a_elems + wo_b_elems + w13_elems + w2_elems) * lora_dtype_bytes
    return entry_bytes + num_adapted_layers * layer_bytes


def _mxfp8_active_bytes(elements: int) -> int:
    """Stored/read bytes for block-32 MXFP8 weights (1 B FP8 + 1/32 B UE8M0 scale)."""
    return (int(elements) * 33) // 32


def _mxfp4_active_bytes(elements: int) -> int:
    """Stored/read bytes for block-32 MXFP4 weights (0.5 B FP4 + 1/32 B UE8M0 scale)."""
    return (int(elements) * 17) // 32


def _nvfp4_active_bytes(elements: int) -> int:
    """Stored/read bytes for block-16 NVFP4 weights (0.5 B FP4 + 1/16 B FP8 scale)."""
    return (int(elements) * 9) // 16


def deepseek41_decode_weight_bytes(
    model_config: Any,
    *,
    core_layers: tuple[int, ...] = tuple(range(LOOP_DEFAULT_CORE_START, LOOP_DEFAULT_CORE_END)),
    dspark: bool = False,
    draft_head_quantization: str | None = None,
    markov_head_quantization: str | None = None,
) -> tuple[int, int]:
    """Return cluster-wide ``(base_decode_weight_bytes, core_pass_decode_weight_bytes)`` for C1 decode.

    Computes the TP-world-size-invariant byte volume read across all ranks for one decode token
    at checkpoint quantization precision:
    - Backbone dense attention/norms/mHC/router/shared-MLP + optional KV/indexer/Engram weights
    - Active routed MoE experts (``num_experts_per_tok / n_routed_experts`` in MXFP4)
    - One token embedding row, final RMSNorm, and BF16 LM head
    - Optional one DSpark draft step (3 draft layers with ``draft.top_k / draft.experts`` active
      MXFP4 experts, ``main_proj``, ``context_kv``, ``markov_head``, and ``draft_head``)

    ``core_pass_decode_weight_bytes`` is the exact active weight footprint of ``core_layers``
    so looped variants scale by the repeated core rather than double-counting once-per-step
    LM head, prelude, or DSpark weights.
    """
    text = model_config.text if hasattr(model_config, "text") else model_config
    hidden = int(text["hidden_size"])
    num_layers = int(text["num_hidden_layers"])
    num_heads = int(text["num_attention_heads"])
    head_dim = int(text["head_dim"])
    q_rank = int(text["q_lora_rank"])
    kv_rank = head_dim
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    group_width = (num_heads * head_dim) // o_groups
    vocab = int(text["vocab_size"])
    moe_inter = int(text["moe_intermediate_size"])
    n_routed = int(text["n_routed_experts"])
    n_shared = int(text["n_shared_experts"])
    top_k = int(text["num_experts_per_tok"])
    idx_heads = int(text["index_n_heads"])
    idx_dim = int(text["index_head_dim"])
    hc = int(text["hc_mult"])
    engram_n_heads = int(text["engram_n_heads"])
    engram_head_dim = int(text["engram_head_dim"])
    engram_ngrams = int(text["engram_max_ngram_size"]) - 1

    kv_sources = set(int(i) for i in text.get("kv_source_layer_ids", ()))
    index_sources = set(int(i) for i in text.get("index_source_layer_ids", ()))
    engram_layers = set(int(i) for i in text.get("engram_layer_ids", ()))
    compress_ratios = text.get("compress_ratios", ())

    attn_dense = (
        _mxfp8_active_bytes((q_rank + kv_rank) * hidden)
        + _mxfp8_active_bytes((num_heads * head_dim) * q_rank)
        + _mxfp8_active_bytes((o_groups * o_rank) * group_width)
        + _mxfp8_active_bytes(hidden * (o_groups * o_rank))
        + (q_rank + kv_rank) * 2
        + num_heads * 4
    )
    shared_mlp = _mxfp8_active_bytes(n_shared * 3 * moe_inter * hidden)
    expert_elems = 3 * moe_inter * hidden
    mhc_proj = hc * hc + 2 * hc
    residual_mhc = 2 * ((hc * hidden * mhc_proj) * 2 + (mhc_proj + 3) * 4 + hidden * 2)

    backbone_router = n_routed * hidden * 2 + n_routed * 4
    backbone_routed_active = _mxfp4_active_bytes(top_k * expert_elems)
    common_layer = attn_dense + shared_mlp + backbone_router + backbone_routed_active + residual_mhc

    index_source_extra = _mxfp8_active_bytes((idx_heads * idx_dim) * q_rank) + (idx_heads * hidden) * 2
    engram_cols = engram_ngrams * engram_n_heads * engram_head_dim
    engram_extra = _mxfp8_active_bytes(((hc + 1) * hidden) * engram_cols) + engram_cols * 4

    layer_bytes: list[int] = []
    for layer_idx in range(num_layers):
        total = common_layer
        if layer_idx in kv_sources:
            ratio = int(compress_ratios[layer_idx]) if layer_idx < len(compress_ratios) else 1
            total += kv_rank * hidden * 2 + kv_rank * 4 + idx_dim * hidden * 2 + idx_dim * 2
            if ratio == 2:
                total += kv_rank * hidden * 2
        if layer_idx in index_sources:
            total += index_source_extra
        if layer_idx in engram_layers:
            total += engram_extra
        layer_bytes.append(total)

    core_set = tuple(int(i) for i in core_layers)
    if any(not 0 <= i < num_layers for i in core_set):
        raise ValueError(f"core_layers {core_set!r} out of range for {num_layers} layers")
    core_pass_bytes = sum(layer_bytes[i] for i in core_set)

    # One embedding row + final RMSNorm + BF16 LM head.
    base_bytes = sum(layer_bytes) + hidden * 2 + hidden * 2 + vocab * hidden * 2

    if dspark:
        draft_layers = int(text["num_nextn_predict_layers"])
        draft_experts = int(text["dspark_n_routed_experts"])
        draft_top_k = int(text["dspark_num_experts_per_tok"])
        draft_markov_rank = int(text["dspark_markov_rank"])
        draft_target_layers = len(text["dspark_target_layer_ids"])

        draft_router = draft_experts * hidden * 2 + draft_experts * 4
        draft_routed_active = _mxfp4_active_bytes(draft_top_k * expert_elems)
        draft_layer_bytes = attn_dense + shared_mlp + draft_router + draft_routed_active + residual_mhc

        if markov_head_quantization == "nvfp4":
            markov_bytes = _nvfp4_active_bytes(vocab * draft_markov_rank)
        elif markov_head_quantization == "fp8":
            markov_bytes = vocab * draft_markov_rank
        else:
            markov_bytes = vocab * draft_markov_rank * 2

        if draft_head_quantization == "nvfp4":
            draft_head_bytes = _nvfp4_active_bytes(vocab * hidden)
        elif draft_head_quantization == "mxfp8":
            draft_head_bytes = _mxfp8_active_bytes(vocab * hidden)
        else:
            draft_head_bytes = vocab * hidden * 2

        dspark_bytes = (
            draft_layers * draft_layer_bytes
            + _mxfp8_active_bytes(hidden * (draft_target_layers * hidden))
            + _mxfp8_active_bytes((draft_layers * kv_rank) * hidden)
            + 2 * hidden * 2
            + markov_bytes
            + draft_head_bytes
        )
        base_bytes += dspark_bytes

    return int(base_bytes), int(core_pass_bytes)


def build_loop_model_variants(
    base_name: str,
    *,
    loop_depths: tuple[int, ...] | list[int] | str,
    loop_cd: bool = True,
    loop_cd_omega: float = LOOP_CD_DEFAULT_OMEGA,
    expose_all_loop_variants: bool = False,
    base_decode_weight_bytes: int = 0,
    core_pass_decode_weight_bytes: int = 0,
    lora_decode_weight_bytes: int = 0,
    coda_lora_decode_weight_bytes: int = 0,
) -> list[dict[str, Any]]:
    """Build ``server_config['model_variants']`` entries for DeepSeek-V4.1 Looped.

    When ``len(loop_depths) == 2`` (e.g. default ``(1, 3)``) and
    ``expose_all_loop_variants == False``, emits exactly two base variants:
    ``base_name`` (``""``) and ``f"{base_name}-Looped"`` (which with a single
    ``--overlay <base>-Uncensored=...`` expands to four served endpoints:
    base, looped, overlay, and overlay-looped).

    When ``expose_all_loop_variants == True`` or ``len(loop_depths) > 2``, emits
    ``base_name``, canonical ``f"{base_name}-Looped"`` (max depth, LoopCD on if
    enabled), plus per-depth ``-Looped-T{d}`` and (when ``loop_cd``)
    ``-Looped-T{d}-CD`` variants with strictly unique names.
    """
    parsed = parse_loop_depths(loop_depths)
    if 1 not in parsed or max(parsed) < 2:
        raise ValueError("loop_depths must include 1 (stock) and at least one depth >= 2")
    if loop_cd and not 0.0 <= float(loop_cd_omega) <= LOOP_CD_MAX_OMEGA:
        raise ValueError(f"loop_cd_omega must lie in [0.0, {LOOP_CD_MAX_OMEGA}]; got {loop_cd_omega}")

    def _dwb(depth: int) -> int | None:
        if base_decode_weight_bytes <= 0:
            return None
        if depth == 1:
            return int(base_decode_weight_bytes)
        extra_core = (
            core_pass_decode_weight_bytes
            if core_pass_decode_weight_bytes > 0
            else (base_decode_weight_bytes * 12) // 40
        )
        return int(
            base_decode_weight_bytes
            + (depth - 1) * (extra_core + lora_decode_weight_bytes)
            + coda_lora_decode_weight_bytes
        )

    extra_depths = tuple(d for d in parsed if d > 1)
    max_depth = max(extra_depths)
    max_gv = graph_variant_for_depth(max_depth)
    cd_params = {LOOP_CD_OMEGA_PARAM: float(loop_cd_omega)} if loop_cd else None
    zero_cd_params = {LOOP_CD_OMEGA_PARAM: 0.0} if loop_cd else None

    variants: list[dict[str, Any]] = [
        _contract.model_variant(base_name, "", decode_weight_bytes=_dwb(1)),
        _contract.model_variant(
            f"{base_name}-Looped",
            max_gv,
            decode_weight_bytes=_dwb(max_depth),
            default_core_parameters=cd_params,
        ),
    ]
    if not expose_all_loop_variants and len(extra_depths) == 1:
        return variants

    for depth in extra_depths:
        gv = graph_variant_for_depth(depth)
        dwb = _dwb(depth)
        variants.append(
            _contract.model_variant(
                f"{base_name}-Looped-T{depth}",
                gv,
                decode_weight_bytes=dwb,
                default_core_parameters=zero_cd_params,
            )
        )
        if loop_cd:
            variants.append(
                _contract.model_variant(
                    f"{base_name}-Looped-T{depth}-CD",
                    gv,
                    decode_weight_bytes=dwb,
                    default_core_parameters=cd_params,
                )
            )
    return variants


def _rms(x: torch.Tensor, eps: float = LOOP_RMS_EPS) -> torch.Tensor:
    """RMS along last dimension in FP32 with ``eps = 1e-6``."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


def workspace_entry_apply(
    anchor_pre: torch.Tensor,
    s_pre: torch.Tensor,
    entry: WorkspaceEntryWeights,
    *,
    delta_rms_match: bool = False,
    eps: float = LOOP_RMS_EPS,
) -> torch.Tensor:
    """CUDA-graph-safe FP32 WorkspaceEntry per hyper-connection stream.

    Exact match to ``vllm_loop/dsv41_loop/math_ops.py::entry_apply``.
    Uses precomputed host boolean ``entry.is_zero`` (zero GPU->CPU syncs).
    """
    if anchor_pre.shape != s_pre.shape:
        raise ValueError(f"anchor shape {anchor_pre.shape} != s shape {s_pre.shape}")
    if anchor_pre.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {anchor_pre.shape}")
    if entry.is_zero:
        return anchor_pre

    af = anchor_pre.to(torch.float32)
    sf = s_pre.to(torch.float32)
    rms_af = _rms(af, eps)
    rms_sf = _rms(sf, eps)
    ns = sf / rms_sf
    na = af / rms_af
    s_hat = ns * (rms_af / _rms(ns, eps))
    pair = torch.cat((ns, na), dim=-1)
    delta = torch.matmul(torch.matmul(pair, entry.a), entry.b)
    if delta_rms_match:
        gm_term = torch.tanh(entry.gm) * (delta * (rms_af / _rms(delta, eps)))
    else:
        gm_term = entry.gm * delta
    out = af + torch.tanh(entry.gs) * (s_hat - af) + gm_term
    return out.to(anchor_pre.dtype)


def loop_cd_hidden(
    s_final: torch.Tensor,
    s_ref: torch.Tensor,
    requests: torch.Tensor,
    omega_per_request: torch.Tensor,
    *,
    eps: float = LOOP_RMS_EPS,
) -> torch.Tensor:
    """Branchless per-request LoopCD-Hidden matching ``math_ops.loop_cd``.

    When a token's request has ``omega == 0.0`` (or negative padded request ID),
    returns ``s_final`` bit-identically with zero extra CUDA graphs.
    """
    if s_final.shape != s_ref.shape:
        raise ValueError(f"s_final shape {s_final.shape} != s_ref shape {s_ref.shape}")
    if requests.ndim != 1 or requests.shape[0] != s_final.shape[0]:
        raise ValueError(
            f"requests shape {tuple(requests.shape)} does not match token count {s_final.shape[0]}"
        )
    req_idx = requests.long().clamp(0, omega_per_request.numel() - 1)
    omega = omega_per_request.index_select(0, req_idx).to(torch.float32)
    omega = torch.where(requests >= 0, omega, torch.zeros_like(omega))
    omega_view = omega.view(s_final.shape[0], *([1] * (s_final.ndim - 1)))

    mf = s_final.to(torch.float32)
    rf = s_ref.to(torch.float32)
    pushed = mf + omega_view * (mf - rf)
    out = (pushed * (_rms(mf, eps) / _rms(pushed, eps))).to(s_final.dtype)
    return torch.where(omega_view == 0.0, s_final, out)


def lora_addmm(
    base: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    b_scaled: torch.Tensor,
) -> torch.Tensor:
    """Tensor-Core ``base + (x @ a) @ b_scaled`` with pre-folded scale.

    Matches ``vllm_loop/dsv41_loop/math_ops.py::lora_addmm``.
    """
    out_dim = b_scaled.shape[1]
    if base.shape[-1] != out_dim or base.shape[:-1] != x.shape[:-1]:
        raise ValueError(
            f"lora_addmm shape mismatch: base={tuple(base.shape)}, x={tuple(x.shape)}, out_dim={out_dim}"
        )
    if base.numel() == 0 or a.shape[1] == 0:
        return base
    x_in = x if x.dtype == a.dtype else x.to(a.dtype)
    x_2d = x_in.reshape(-1, a.shape[0])
    if not (
        x_2d.is_contiguous()
        or (x_2d.stride(-1) == 1 and (x_2d.shape[0] <= 1 or x_2d.stride(0) >= x_2d.shape[1]))
    ):
        x_2d = x_2d.contiguous()
    mid = torch.mm(x_2d, a)
    if base.dtype == a.dtype:
        if base.is_contiguous():
            return torch.addmm(base.view(-1, out_dim), mid, b_scaled).view(base.shape)
        if base.ndim == 2 and base.stride(1) == 1 and (base.shape[0] <= 1 or base.stride(0) >= out_dim):
            return torch.addmm(base, mid, b_scaled)
    delta = torch.mm(mid, b_scaled).view(base.shape)
    if delta.dtype == base.dtype:
        return base + delta
    return (base.to(torch.float32) + delta.to(torch.float32)).to(base.dtype)


def grouped_wo_a_lora_delta(
    x_tgd: torch.Tensor,
    a_gdr: torch.Tensor,
    b_scaled_grk: torch.Tensor,
) -> torch.Tensor:
    """Compute grouped ``wo_a`` LoRA delta ``[T, G_local, rank]`` with pre-folded scale.

    Args:
        x_tgd: ``[T, G_local, group_width]`` inverse-rotated attention outputs.
        a_gdr: ``[G_local, group_width, r]`` local LoRA A weights.
        b_scaled_grk: ``[G_local, r, o_lora_rank]`` local pre-scaled LoRA B weights.
    """
    if x_tgd.ndim != 3:
        raise ValueError(f"expected 3D [T, G, D] x_tgd, got {tuple(x_tgd.shape)}")
    if x_tgd.shape[1] != a_gdr.shape[0] or x_tgd.shape[2] != a_gdr.shape[1]:
        raise ValueError(
            f"grouped_wo_a_lora_delta shape mismatch: x_tgd={tuple(x_tgd.shape)}, a_gdr={tuple(a_gdr.shape)}"
        )
    if b_scaled_grk.ndim != 3 or b_scaled_grk.shape[0] != a_gdr.shape[0] or b_scaled_grk.shape[1] != a_gdr.shape[2]:
        raise ValueError(
            f"grouped_wo_a_lora_delta shape mismatch: a_gdr={tuple(a_gdr.shape)}, b_scaled_grk={tuple(b_scaled_grk.shape)}"
        )
    if x_tgd.numel() == 0:
        return x_tgd.new_zeros((x_tgd.shape[0], a_gdr.shape[0], b_scaled_grk.shape[2]))
    xg = x_tgd if x_tgd.dtype == a_gdr.dtype else x_tgd.to(a_gdr.dtype)
    if a_gdr.shape[0] == 1:
        x_2d = xg[:, 0, :]
        if not (
            x_2d.is_contiguous()
            or (x_2d.stride(-1) == 1 and (x_2d.shape[0] <= 1 or x_2d.stride(0) >= x_2d.shape[1]))
        ):
            x_2d = x_2d.contiguous()
        delta = torch.mm(torch.mm(x_2d, a_gdr[0]), b_scaled_grk[0]).unsqueeze(1)
        return delta if delta.dtype == x_tgd.dtype else delta.to(x_tgd.dtype)
    mid = torch.bmm(xg.transpose(0, 1), a_gdr)
    delta = torch.bmm(mid, b_scaled_grk).transpose(0, 1).contiguous()
    return delta if delta.dtype == x_tgd.dtype else delta.to(x_tgd.dtype)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_sha256sums(root: Path) -> dict[Path, str]:
    """Parse ``SHA256SUMS`` in ``root`` (or ``root.parent.parent`` for ``checkpoints/<name>``)."""
    result: dict[Path, str] = {}
    candidates = [root / "SHA256SUMS"]
    if root.parent.name == "checkpoints" and (root.parent.parent / "SHA256SUMS").is_file():
        candidates.append(root.parent.parent / "SHA256SUMS")
    for sums_path in candidates:
        if not sums_path.is_file():
            continue
        base_dir = sums_path.parent
        for line in sums_path.read_text().splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(None, 1)
            if len(parts) != 2:
                continue
            digest, rel = parts[0].lower(), parts[1].lstrip("*").strip()
            result[(base_dir / rel).resolve()] = digest
    return result


def _verify_file_digest(
    file_path: Path,
    *,
    expected_from_meta: str | None = None,
    sums_map: dict[Path, str] | None = None,
) -> str:
    actual = _sha256_file(file_path)
    if expected_from_meta is not None:
        want = expected_from_meta.strip().lower()
        if actual != want:
            raise ValueError(
                f"SHA-256 mismatch for {file_path}: expected {want} (from metadata), got {actual}"
            )
    if sums_map is not None:
        want_sum = sums_map.get(file_path.resolve())
        if want_sum is not None and actual != want_sum:
            raise ValueError(
                f"SHA-256 mismatch for {file_path}: expected {want_sum} (from SHA256SUMS), got {actual}"
            )
    return actual


@weight_container(("gs", "gm", "a", "b", "rem"))
@dataclass(frozen=True)
class WorkspaceEntryWeights:
    """FP32 WorkspaceEntry gate and bottleneck tensors for one pass slot."""

    gs: torch.Tensor  # [hc_mult, hidden_size] fp32
    gm: torch.Tensor  # [hc_mult, hidden_size] fp32
    a: torch.Tensor   # [2 * hidden_size, entry_rank] fp32
    b: torch.Tensor   # [entry_rank, hidden_size] fp32
    is_zero: bool
    rem: torch.Tensor | None = None

    @property
    def nbytes(self) -> int:
        total = self.gs.nbytes + self.gm.nbytes + self.a.nbytes + self.b.nbytes
        if self.rem is not None:
            total += self.rem.nbytes
        return total


@weight_container(("qkv_a", "wq_b", "wo_a", "wo_b", "w13", "w2"))
@dataclass(frozen=True)
class ShardedLayerLoRA:
    """TP-sharded, pre-scaled stem LoRA weights for one adapted DeepSeek-V4.1 layer."""

    qkv_a: tuple[torch.Tensor, torch.Tensor] | None = None  # ([5120, 2r], [2r, 1792])
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None   # ([1280, r], [r, local_heads * 512])
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None   # ([local_groups, 4096, r], [local_groups, r, 1024])
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None   # ([local_groups * 1024, r], [r, 5120])
    w13: tuple[torch.Tensor, torch.Tensor] | None = None    # ([5120, 2r], [2r, 2 * local_inter])
    w2: tuple[torch.Tensor, torch.Tensor] | None = None     # ([local_inter, r], [r, 5120])

    @property
    def has_attention_lora(self) -> bool:
        return any(x is not None for x in (self.qkv_a, self.wq_b, self.wo_a, self.wo_b))

    @property
    def has_wo_lora(self) -> bool:
        return self.wo_a is not None or self.wo_b is not None

    @property
    def has_shared_lora(self) -> bool:
        return self.w13 is not None or self.w2 is not None

    @property
    def nbytes(self) -> int:
        total = 0
        for pair in (self.qkv_a, self.wq_b, self.wo_a, self.wo_b, self.w13, self.w2):
            if pair is not None:
                total += pair[0].nbytes + pair[1].nbytes
        return total


@dataclass
class _RawLayerLoRA:
    wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    wkv: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    w1: tuple[torch.Tensor, torch.Tensor] | None = None
    w3: tuple[torch.Tensor, torch.Tensor] | None = None
    w2: tuple[torch.Tensor, torch.Tensor] | None = None


def _slice_pad_cols(b: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Slice ``b[:, start:stop]`` zero-padding any overhang beyond ``b.shape[1]``."""
    width = stop - start
    if start >= b.shape[1]:
        return b.new_zeros((b.shape[0], width))
    valid_end = min(stop, b.shape[1])
    chunk = b[:, start:valid_end]
    if valid_end - start < width:
        pad = b.new_zeros((b.shape[0], width - (valid_end - start)))
        chunk = torch.cat((chunk, pad), dim=1)
    return chunk.contiguous()


def _slice_pad_rows(a: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Slice ``a[start:stop, :]`` zero-padding any overhang beyond ``a.shape[0]``."""
    height = stop - start
    if start >= a.shape[0]:
        return a.new_zeros((height, a.shape[1]))
    valid_end = min(stop, a.shape[0])
    chunk = a[start:valid_end, :]
    if valid_end - start < height:
        pad = a.new_zeros((height - (valid_end - start), a.shape[1]))
        chunk = torch.cat((chunk, pad), dim=0)
    return chunk.contiguous()


def _slice_pad_groups(t: torch.Tensor, first: int, last: int) -> torch.Tensor:
    """Slice ``t[first:last, ...]`` zero-padding any overhang beyond ``t.shape[0]``."""
    count = last - first
    if first >= t.shape[0]:
        return t.new_zeros((count, *t.shape[1:]))
    valid_end = min(last, t.shape[0])
    chunk = t[first:valid_end]
    if valid_end - first < count:
        pad = t.new_zeros((count - (valid_end - first), *t.shape[1:]))
        chunk = torch.cat((chunk, pad), dim=0)
    return chunk.contiguous()


def _shard_layer_lora(
    raw: _RawLayerLoRA,
    *,
    scale: float,
    shard: TensorParallelShard,
    device: torch.device,
    lora_dtype: torch.dtype,
    zero: bool = False,
) -> ShardedLayerLoRA:
    g_first, g_last = shard.padded_partition(LOOP_O_GROUPS)
    i_first, i_last = shard.partition(LOOP_MOE_INTERMEDIATE, alignment=32)
    local_inter = i_last - i_first

    def _to_dev(t: torch.Tensor) -> torch.Tensor:
        # Clone out of safetensors mmap before H2D copy.
        moved = t.to(dtype=lora_dtype).clone().contiguous().to(device=device)
        return persistent_copy(moved) if moved.device.type == "cuda" else moved

    def _scaled_b(t: torch.Tensor) -> torch.Tensor:
        if zero:
            return _to_dev(torch.zeros_like(t, dtype=torch.float32))
        return _to_dev(t.to(torch.float32) * float(scale))

    # 1. Fused (wq_a, wkv) -> [T, 1792] replicated per rank.
    qkv_a: tuple[torch.Tensor, torch.Tensor] | None = None
    if raw.wq_a is not None and raw.wkv is not None:
        r_q, out_q = raw.wq_a[1].shape
        r_kv, out_kv = raw.wkv[1].shape
        if out_q != LOOP_Q_LORA_RANK or out_kv != LOOP_KV_LORA_RANK:
            raise ValueError(f"unexpected wq_a/wkv output dims: ({out_q}, {out_kv})")
        a_cat = torch.cat((raw.wq_a[0].to(torch.float32), raw.wkv[0].to(torch.float32)), dim=1)
        b_blk = torch.zeros((r_q + r_kv, out_q + out_kv), dtype=torch.float32)
        if not zero:
            b_blk[:r_q, :out_q] = raw.wq_a[1].to(torch.float32) * float(scale)
            b_blk[r_q:, out_q:] = raw.wkv[1].to(torch.float32) * float(scale)
        qkv_a = (_to_dev(a_cat), _to_dev(b_blk))
    elif raw.wq_a is not None:
        r_q, out_q = raw.wq_a[1].shape
        b_blk = torch.zeros((r_q, LOOP_Q_LORA_RANK + LOOP_KV_LORA_RANK), dtype=torch.float32)
        if not zero:
            b_blk[:, :out_q] = raw.wq_a[1].to(torch.float32) * float(scale)
        qkv_a = (_to_dev(raw.wq_a[0]), _to_dev(b_blk))
    elif raw.wkv is not None:
        r_kv, out_kv = raw.wkv[1].shape
        b_blk = torch.zeros((r_kv, LOOP_Q_LORA_RANK + LOOP_KV_LORA_RANK), dtype=torch.float32)
        if not zero:
            b_blk[:, LOOP_Q_LORA_RANK : LOOP_Q_LORA_RANK + out_kv] = raw.wkv[1].to(torch.float32) * float(scale)
        qkv_a = (_to_dev(raw.wkv[0]), _to_dev(b_blk))

    # 2. Column-sharded wq_b matching weights.py heads = (g_first * 4096, g_last * 4096).
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    if raw.wq_b is not None:
        b_local = _slice_pad_cols(raw.wq_b[1], g_first * LOOP_GROUP_WIDTH, g_last * LOOP_GROUP_WIDTH)
        wq_b = (_to_dev(raw.wq_b[0]), _scaled_b(b_local))

    # 3. Grouped wo_a sharded by [g_first : g_last].
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
    if raw.wo_a is not None:
        a_local = _slice_pad_groups(raw.wo_a[0], g_first, g_last)
        b_local = _slice_pad_groups(raw.wo_a[1], g_first, g_last)
        wo_a = (_to_dev(a_local), _scaled_b(b_local))

    # 4. Row-sharded wo_b matching weights.py groups = (g_first * 1024, g_last * 1024).
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    if raw.wo_b is not None:
        a_local = _slice_pad_rows(raw.wo_b[0], g_first * LOOP_O_LORA_RANK, g_last * LOOP_O_LORA_RANK)
        wo_b = (_to_dev(a_local), _scaled_b(raw.wo_b[1]))

    # 5. Fused column-sharded shared_experts.{w1, w3} = [gate, up] concatenated.
    w13: tuple[torch.Tensor, torch.Tensor] | None = None
    if raw.w1 is not None and raw.w3 is not None:
        b1_local = _slice_pad_cols(raw.w1[1], i_first, i_last)
        b3_local = _slice_pad_cols(raw.w3[1], i_first, i_last)
        r1, r3 = b1_local.shape[0], b3_local.shape[0]
        a_cat = torch.cat((raw.w1[0].to(torch.float32), raw.w3[0].to(torch.float32)), dim=1)
        b_blk = torch.zeros((r1 + r3, 2 * local_inter), dtype=torch.float32)
        if not zero:
            b_blk[:r1, :local_inter] = b1_local.to(torch.float32) * float(scale)
            b_blk[r1:, local_inter:] = b3_local.to(torch.float32) * float(scale)
        w13 = (_to_dev(a_cat), _to_dev(b_blk))
    elif raw.w1 is not None:
        b1_local = _slice_pad_cols(raw.w1[1], i_first, i_last)
        b_blk = torch.zeros((b1_local.shape[0], 2 * local_inter), dtype=torch.float32)
        if not zero:
            b_blk[:, :local_inter] = b1_local.to(torch.float32) * float(scale)
        w13 = (_to_dev(raw.w1[0]), _to_dev(b_blk))
    elif raw.w3 is not None:
        b3_local = _slice_pad_cols(raw.w3[1], i_first, i_last)
        b_blk = torch.zeros((b3_local.shape[0], 2 * local_inter), dtype=torch.float32)
        if not zero:
            b_blk[:, local_inter:] = b3_local.to(torch.float32) * float(scale)
        w13 = (_to_dev(raw.w3[0]), _to_dev(b_blk))

    # 6. Row-sharded shared_experts.w2 matching weights.py interval = [i_first : i_last].
    w2: tuple[torch.Tensor, torch.Tensor] | None = None
    if raw.w2 is not None:
        a_local = _slice_pad_rows(raw.w2[0], i_first, i_last)
        w2 = (_to_dev(a_local), _scaled_b(raw.w2[1]))

    return ShardedLayerLoRA(qkv_a=qkv_a, wq_b=wq_b, wo_a=wo_a, wo_b=wo_b, w13=w13, w2=w2)


def _extract_sushi_adapter(
    adapter_dir: Path,
    *,
    expected_sha256: str | None,
    sums_map: dict[Path, str],
    verify_sha256: bool,
) -> tuple[dict[int, _RawLayerLoRA], dict[str, str], dict[str, Any]]:
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"expected adapter_config.json and adapter.safetensors in {adapter_dir}")
    digests: dict[str, str] = {}
    if verify_sha256:
        digests[cfg_path.name] = _verify_file_digest(cfg_path, sums_map=sums_map)
        digests[weights_path.name] = _verify_file_digest(
            weights_path, expected_from_meta=expected_sha256, sums_map=sums_map
        )
    else:
        digests[cfg_path.name] = _sha256_file(cfg_path)
        digests[weights_path.name] = _sha256_file(weights_path)

    cfg = json.loads(cfg_path.read_text())
    tensors = load_safetensors(str(weights_path))
    layer_ids = [int(x) for x in cfg["adapter_layers"]]
    n_groups = int(cfg.get("wo_a_groups", LOOP_O_GROUPS))
    if n_groups != LOOP_O_GROUPS:
        raise ValueError(f"unsupported wo_a_groups={n_groups} (expected {LOOP_O_GROUPS})")
    expected_targets = list(cfg.get("targets", []))

    out: dict[int, _RawLayerLoRA] = {}
    for layer_id in layer_ids:
        ll = _RawLayerLoRA()
        prefix_candidates = (
            f"blocks.{layer_id}.",
            f"layers.{layer_id}.",
            f"model.layers.{layer_id}.",
        )
        layer_keys = {k: v for k, v in tensors.items() if any(k.startswith(p) for p in prefix_candidates)}
        if not layer_keys:
            raise ValueError(f"no LoRA tensors found for layer {layer_id} in {adapter_dir}")

        def find_pair(patterns: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor] | None:
            for pat in patterns:
                ka = next(
                    (k for k in layer_keys if k.endswith(f"{pat}.lora_A.weight") or k.endswith(f"{pat}.lora_a")),
                    None,
                )
                kb = next(
                    (k for k in layer_keys if k.endswith(f"{pat}.lora_B.weight") or k.endswith(f"{pat}.lora_b")),
                    None,
                )
                if ka is not None and kb is not None:
                    a, b = layer_keys[ka].to(torch.float32), layer_keys[kb].to(torch.float32)
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    return (a, b)
            return None

        ll.wq_a = find_pair(("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"))
        ll.wq_b = find_pair(("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"))
        ll.wkv = find_pair(("attn.linears.wkv", "attn.wkv", "self_attn.wkv"))
        ll.wo_b = find_pair(("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"))
        ll.w1 = find_pair(("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1"))
        ll.w3 = find_pair(("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3"))
        ll.w2 = find_pair(("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2"))

        g0 = find_pair(("attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0"))
        if g0 is not None:
            a_list, b_list = [], []
            for g in range(n_groups):
                gp = find_pair((f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}"))
                if gp is None:
                    raise ValueError(f"missing wo_a group {g} for layer {layer_id} in {adapter_dir}")
                a_list.append(gp[0])
                b_list.append(gp[1])
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))

        for tgt in expected_targets:
            attr = _TARGET_TO_ATTR.get(tgt)
            if attr is None:
                raise ValueError(f"unsupported LoRA target {tgt!r} in {adapter_dir}")
            if getattr(ll, attr) is None:
                raise ValueError(f"expected LoRA target {tgt!r} missing for layer {layer_id} in {adapter_dir}")
        out[layer_id] = ll
    return out, digests, cfg


def _extract_trainer_lora(
    tensors: dict[str, torch.Tensor], part: str, layer_ids: list[int]
) -> dict[int, _RawLayerLoRA]:
    out: dict[int, _RawLayerLoRA] = {}
    for layer_id in layer_ids:
        pfx = f"loop.{part}.blocks.{layer_id}."
        ll = _RawLayerLoRA()
        for site, sub in (
            ("wq_a", "attn.linears.wq_a"),
            ("wq_b", "attn.linears.wq_b"),
            ("wkv", "attn.linears.wkv"),
            ("wo_b", "attn.linears.wo_b"),
            ("w1", "ffn.shared_experts.w1"),
            ("w3", "ffn.shared_experts.w3"),
            ("w2", "ffn.shared_experts.w2"),
        ):
            ka, kb = f"{pfx}{sub}.lora_a", f"{pfx}{sub}.lora_b"
            if ka in tensors and kb in tensors:
                setattr(ll, site, (tensors[ka].to(torch.float32), tensors[kb].to(torch.float32)))
        if f"{pfx}attn.linears.wo_a.g0.lora_a" in tensors:
            a_list = [tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_a"].to(torch.float32) for g in range(LOOP_O_GROUPS)]
            b_list = [tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_b"].to(torch.float32) for g in range(LOOP_O_GROUPS)]
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))
        out[layer_id] = ll
    return out


def _raw_layer_lora_bytes(raw: _RawLayerLoRA, dtype_bytes: int) -> int:
    """Unsharded byte count of all active LoRA (A, B) pairs in one layer at ``dtype_bytes``."""
    total_elems = 0
    for pair in (raw.wq_a, raw.wq_b, raw.wkv, raw.wo_a, raw.wo_b, raw.w1, raw.w3, raw.w2):
        if pair is not None:
            total_elems += pair[0].numel() + pair[1].numel()
    return total_elems * int(dtype_bytes)


@weight_container(("entries", "core_lora", "coda_lora"))
@dataclass(frozen=True)
class LoopSidecarWeights:
    """Loaded, validated, TP-sharded DeepSeek-V4.1 recurrent-depth sidecar weights."""

    core_start: int
    core_end: int
    coda_layers: tuple[int, ...]
    passes: int
    hidden_size: int
    hc_mult: int
    entry_rank: int
    lora_rank: int
    lora_scale: float
    delta_rms_match: bool
    control: bool
    entries: dict[int, WorkspaceEntryWeights]
    core_lora: dict[int, ShardedLayerLoRA]
    coda_lora: dict[int, ShardedLayerLoRA]
    allocated_bytes: int
    source_sha256: str
    format_name: str = "sushi-dsv41-loop-v1"
    unsharded_core_lora_bytes: int = 0
    unsharded_coda_lora_bytes: int = 0

    @property
    def core_layers(self) -> tuple[int, ...]:
        return tuple(range(self.core_start, self.core_end))

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryWeights:
        """Return pass ``p >= 1`` entry weights, clamping ``p >= passes`` to ``passes - 1``."""
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        slot = min(pass_idx, self.passes - 1)
        return self.entries[slot]

    def active_decode_bytes(self) -> int:
        """Full unsharded BF16 core LoRA + one FP32 WorkspaceEntry bytes read per extra pass.

        Strictly independent of tensor-parallel world size.
        """
        entry_bytes = next(iter(self.entries.values())).nbytes if self.entries else 0
        if self.unsharded_core_lora_bytes > 0:
            core_bytes = self.unsharded_core_lora_bytes
        else:
            core_bytes = sidecar_weight_bytes(
                1,
                num_entries=0,
                num_adapted_layers=len(self.core_lora),
                lora_rank=self.lora_rank,
                entry_rank=self.entry_rank,
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
            )
        return int(entry_bytes + core_bytes)

    def coda_decode_bytes(self) -> int:
        """Full unsharded BF16 coda LoRA bytes read once per step for depth > 1."""
        if self.unsharded_coda_lora_bytes > 0:
            return int(self.unsharded_coda_lora_bytes)
        if not self.coda_lora:
            return 0
        return int(
            sidecar_weight_bytes(
                1,
                num_entries=0,
                num_adapted_layers=len(self.coda_lora),
                lora_rank=self.lora_rank,
                entry_rank=self.entry_rank,
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
            )
        )

    def zeroed(self) -> LoopSidecarWeights:
        """Return a zero-gate + zero-LoRA-B copy for bitwise ``T>1 == T=1`` verification."""
        z_entries = {
            q: WorkspaceEntryWeights(
                gs=torch.zeros_like(e.gs),
                gm=torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=e.b.clone(),
                is_zero=True,
                rem=None if e.rem is None else torch.zeros_like(e.rem),
            )
            for q, e in self.entries.items()
        }

        def _zero_layer(ll: ShardedLayerLoRA) -> ShardedLayerLoRA:
            def zp(p: tuple[torch.Tensor, torch.Tensor] | None):
                return None if p is None else (p[0].clone(), torch.zeros_like(p[1]))

            return ShardedLayerLoRA(
                qkv_a=zp(ll.qkv_a),
                wq_b=zp(ll.wq_b),
                wo_a=zp(ll.wo_a),
                wo_b=zp(ll.wo_b),
                w13=zp(ll.w13),
                w2=zp(ll.w2),
            )

        z_core = {lid: _zero_layer(v) for lid, v in self.core_lora.items()}
        z_coda = {lid: _zero_layer(v) for lid, v in self.coda_lora.items()}
        total_bytes = (
            sum(e.nbytes for e in z_entries.values())
            + sum(v.nbytes for v in z_core.values())
            + sum(v.nbytes for v in z_coda.values())
        )
        return LoopSidecarWeights(
            core_start=self.core_start,
            core_end=self.core_end,
            coda_layers=self.coda_layers,
            passes=self.passes,
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            entry_rank=self.entry_rank,
            lora_rank=self.lora_rank,
            lora_scale=self.lora_scale,
            delta_rms_match=self.delta_rms_match,
            control=self.control,
            entries=z_entries,
            core_lora=z_core,
            coda_lora=z_coda,
            allocated_bytes=total_bytes,
            source_sha256=self.source_sha256,
            format_name=self.format_name,
            unsharded_core_lora_bytes=self.unsharded_core_lora_bytes,
            unsharded_coda_lora_bytes=self.unsharded_coda_lora_bytes,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device | str,
        *,
        shard: TensorParallelShard,
        num_hidden_layers: int = LOOP_NUM_LAYERS,
        hidden_size: int = LOOP_HIDDEN_SIZE,
        hc_mult: int = LOOP_HC_MULT,
        lora_dtype: torch.dtype = torch.bfloat16,
        zero: bool = False,
        verify_sha256: bool = True,
    ) -> LoopSidecarWeights:
        """Load, validate, SHA-256 verify, and TP-shard a DS4.1 loop sidecar directory."""
        root = Path(path).resolve()
        dev = torch.device(device)
        if not root.is_dir():
            raise FileNotFoundError(f"DeepSeek V4.1 loop sidecar directory not found: {root}")

        sums_map = _load_sha256sums(root) if verify_sha256 else {}
        loaded_digests: dict[str, str] = {}

        if (root / "loop.json").is_file():
            loop_json_path = root / "loop.json"
            entry_path = root / "entry.safetensors"
            if not entry_path.is_file():
                raise FileNotFoundError(f"missing entry.safetensors in {root}")
            if verify_sha256:
                loaded_digests["loop.json"] = _verify_file_digest(loop_json_path, sums_map=sums_map)
            else:
                loaded_digests["loop.json"] = _sha256_file(loop_json_path)
            meta = json.loads(loop_json_path.read_text())
            fmt = str(meta.get("format", ""))
            if fmt not in LOOP_SUPPORTED_FORMATS:
                raise ValueError(
                    f"unsupported loop sidecar format {fmt!r}; expected one of {LOOP_SUPPORTED_FORMATS}"
                )
            if verify_sha256:
                loaded_digests["entry.safetensors"] = _verify_file_digest(
                    entry_path, expected_from_meta=meta.get("entry_sha256"), sums_map=sums_map
                )
            else:
                loaded_digests["entry.safetensors"] = _sha256_file(entry_path)

            core_span = meta["core"]
            if not isinstance(core_span, list) or len(core_span) != 2:
                raise ValueError(f"invalid loop.json core span: {core_span!r}")
            core_start, core_end = int(core_span[0]), int(core_span[1])
            coda_meta = meta.get("coda", [])
            passes = int(meta["passes"])
            meta_hidden = int(meta["hidden"])
            meta_hc = int(meta["hc_mult"])
            entry_rank = int(meta["entry_rank"])
            lora_rank = int(meta["lora_rank"])
            lora_scale = float(meta["lora_scale"])
            delta_rms_match = bool(meta.get("delta_rms_match", False))
            control = bool(meta.get("control", False))
            if control:
                raise ValueError("DeepSeek-V4.1 loop sidecar with control=True is not supported yet")

            et = load_safetensors(str(entry_path))
            if any(k.startswith("entry.p") and k.endswith(".rem") for k in et):
                raise ValueError("DeepSeek-V4.1 loop sidecar horizon rem gates (entry.p*.rem) are not supported yet")
            raw_entries: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
            for q in range(1, passes):
                rem = et.get(f"entry.p{q}.rem")
                if rem is not None:
                    raise ValueError("DeepSeek-V4.1 loop sidecar horizon rem gates (entry.p*.rem) are not supported yet")
                raw_entries[q] = (
                    et[f"entry.p{q}.gs"].to(torch.float32),
                    et[f"entry.p{q}.gm"].to(torch.float32),
                    et[f"entry.p{q}.a"].to(torch.float32),
                    et[f"entry.p{q}.b"].to(torch.float32),
                    None,
                )

            adapters_meta = meta.get("adapters") or {}
            raw_core: dict[int, _RawLayerLoRA] = {}
            raw_coda: dict[int, _RawLayerLoRA] = {}
            if (root / "core" / "adapter_config.json").is_file():
                core_sha = (adapters_meta.get("core") or {}).get("adapter_sha256")
                raw_core, c_digests, core_cfg = _extract_sushi_adapter(
                    root / "core", expected_sha256=core_sha, sums_map=sums_map, verify_sha256=verify_sha256
                )
                for k, v in c_digests.items():
                    loaded_digests[f"core/{k}"] = v
                if "lora_alpha" in core_cfg and "r" in core_cfg:
                    expected_scale = float(core_cfg["lora_alpha"]) / float(core_cfg["r"])
                    if abs(expected_scale - lora_scale) > 1e-6:
                        raise ValueError(
                            f"core adapter alpha/r={expected_scale} differs from loop.json lora_scale={lora_scale}"
                        )
            if (root / "coda" / "adapter_config.json").is_file():
                coda_sha = (adapters_meta.get("coda") or {}).get("adapter_sha256")
                raw_coda, d_digests, coda_cfg = _extract_sushi_adapter(
                    root / "coda", expected_sha256=coda_sha, sums_map=sums_map, verify_sha256=verify_sha256
                )
                for k, v in d_digests.items():
                    loaded_digests[f"coda/{k}"] = v
                if "lora_alpha" in coda_cfg and "r" in coda_cfg:
                    expected_scale = float(coda_cfg["lora_alpha"]) / float(coda_cfg["r"])
                    if abs(expected_scale - lora_scale) > 1e-6:
                        raise ValueError(
                            f"coda adapter alpha/r={expected_scale} differs from loop.json lora_scale={lora_scale}"
                        )
            coda_layers = tuple(sorted(set(int(x) for x in coda_meta) | set(raw_coda.keys())))
        elif (root / "loop_config.json").is_file() or (root / "loop" / "loop_config.json").is_file():
            loop_dir = root if (root / "loop_config.json").is_file() else (root / "loop")
            cfg_path = loop_dir / "loop_config.json"
            weights_path = loop_dir / "loop.safetensors"
            if verify_sha256:
                loaded_digests["loop_config.json"] = _verify_file_digest(cfg_path, sums_map=sums_map)
                loaded_digests["loop.safetensors"] = _verify_file_digest(weights_path, sums_map=sums_map)
            else:
                loaded_digests["loop_config.json"] = _sha256_file(cfg_path)
                loaded_digests["loop.safetensors"] = _sha256_file(weights_path)
            cfg = json.loads(cfg_path.read_text())
            spec = cfg["spec"]
            if spec.get("lora_mode") != "stem":
                raise ValueError(f"only stem lora_mode is supported, got {spec.get('lora_mode')!r}")
            fmt = "trainer-loop-v1"
            core_start = int(spec["core_start"])
            core_end = int(spec["core_end"])
            passes = int(spec["passes"])
            tcfg = (cfg.get("training") or {}).get("cfg") or {}
            lora_scale = float(tcfg.get("scale", 2.0))
            lora_rank = int(spec["lora_rank"])
            control = bool(tcfg.get("control", False))
            if control:
                raise ValueError("DeepSeek-V4.1 loop sidecar with control=True is not supported yet")
            delta_rms_match = bool(spec.get("delta_rms_match", False))
            tensors = load_safetensors(str(weights_path))
            if any(k.startswith("loop.entry.p") and k.endswith(".rem") for k in tensors):
                raise ValueError("DeepSeek-V4.1 loop sidecar horizon rem gates (entry.p*.rem) are not supported yet")
            raw_entries = {}
            for q in range(1, passes):
                rem = tensors.get(f"loop.entry.p{q}.rem")
                if rem is not None:
                    raise ValueError("DeepSeek-V4.1 loop sidecar horizon rem gates (entry.p*.rem) are not supported yet")
                raw_entries[q] = (
                    tensors[f"loop.entry.p{q}.gs"].to(torch.float32),
                    tensors[f"loop.entry.p{q}.gm"].to(torch.float32),
                    tensors[f"loop.entry.p{q}.a"].to(torch.float32),
                    tensors[f"loop.entry.p{q}.b"].to(torch.float32),
                    None,
                )
            meta_hc, meta_hidden = raw_entries[1][0].shape
            entry_rank = int(raw_entries[1][2].shape[1])
            core_ids = sorted({int(k.split(".")[3]) for k in tensors if k.startswith("loop.core.blocks.")})
            coda_ids = sorted({int(k.split(".")[3]) for k in tensors if k.startswith("loop.coda.blocks.")})
            raw_core = _extract_trainer_lora(tensors, "core", core_ids)
            raw_coda = _extract_trainer_lora(tensors, "coda", coda_ids)
            coda_layers = tuple(coda_ids)
        else:
            raise FileNotFoundError(
                f"{root}: expected loop.json (sushi/exl3 export) or loop_config.json (trainer checkpoint)"
            )

        if not (0 <= core_start < core_end <= num_hidden_layers):
            raise ValueError(
                f"invalid loop core range [{core_start}, {core_end}) for {num_hidden_layers}-layer model"
            )
        if any(not (core_end <= lid < num_hidden_layers) for lid in coda_layers):
            raise ValueError(f"coda layers {coda_layers} must lie in [{core_end}, {num_hidden_layers})")
        if meta_hidden != hidden_size or meta_hc != hc_mult:
            raise ValueError(
                f"sidecar geometry (hidden={meta_hidden}, hc_mult={meta_hc}) does not match "
                f"DeepSeek V4.1 ({hidden_size}, {hc_mult})"
            )
        if passes < 2:
            raise ValueError(f"loop sidecar requires passes >= 2, got {passes}")
        if lora_rank <= 0 or lora_scale <= 0.0:
            raise ValueError(f"invalid LoRA rank={lora_rank} / scale={lora_scale}")

        def _move_f32(t: torch.Tensor) -> torch.Tensor:
            moved = t.to(dtype=torch.float32).clone().contiguous().to(device=dev)
            return persistent_copy(moved) if moved.device.type == "cuda" else moved

        entries: dict[int, WorkspaceEntryWeights] = {}
        for q, (gs, gm, a, b, rem) in raw_entries.items():
            if gs.shape != (hc_mult, hidden_size) or gm.shape != (hc_mult, hidden_size):
                raise ValueError(f"entry.p{q} gate shape mismatch: gs={tuple(gs.shape)}, gm={tuple(gm.shape)}")
            if a.shape != (2 * hidden_size, entry_rank) or b.shape != (entry_rank, hidden_size):
                raise ValueError(f"entry.p{q} bottleneck shape mismatch: a={tuple(a.shape)}, b={tuple(b.shape)}")
            if zero:
                gs = torch.zeros_like(gs)
                gm = torch.zeros_like(gm)
                if rem is not None:
                    rem = torch.zeros_like(rem)
            is_zero = bool(
                torch.count_nonzero(gs).item() == 0
                and torch.count_nonzero(gm).item() == 0
                and (rem is None or torch.count_nonzero(rem).item() == 0)
            )
            entries[q] = WorkspaceEntryWeights(
                gs=_move_f32(gs),
                gm=_move_f32(gm),
                a=_move_f32(a),
                b=_move_f32(b),
                is_zero=is_zero,
                rem=None if rem is None else _move_f32(rem),
            )

        lora_dtype_bytes = torch.empty((), dtype=lora_dtype).element_size()
        unsharded_core_lora_bytes = sum(_raw_layer_lora_bytes(raw, lora_dtype_bytes) for raw in raw_core.values())
        unsharded_coda_lora_bytes = sum(_raw_layer_lora_bytes(raw, lora_dtype_bytes) for raw in raw_coda.values())

        core_lora = {
            lid: _shard_layer_lora(raw, scale=lora_scale, shard=shard, device=dev, lora_dtype=lora_dtype, zero=zero)
            for lid, raw in sorted(raw_core.items())
        }
        coda_lora = {
            lid: _shard_layer_lora(raw, scale=lora_scale, shard=shard, device=dev, lora_dtype=lora_dtype, zero=zero)
            for lid, raw in sorted(raw_coda.items())
        }

        total_bytes = (
            sum(e.nbytes for e in entries.values())
            + sum(v.nbytes for v in core_lora.values())
            + sum(v.nbytes for v in coda_lora.values())
        )
        source_sha256 = hashlib.sha256(
            json.dumps(loaded_digests, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

        return cls(
            core_start=core_start,
            core_end=core_end,
            coda_layers=coda_layers,
            passes=passes,
            hidden_size=meta_hidden,
            hc_mult=meta_hc,
            entry_rank=entry_rank,
            lora_rank=lora_rank,
            lora_scale=lora_scale,
            delta_rms_match=delta_rms_match,
            control=control,
            entries=entries,
            core_lora=core_lora,
            coda_lora=coda_lora,
            allocated_bytes=total_bytes,
            source_sha256=source_sha256,
            format_name=fmt,
            unsharded_core_lora_bytes=unsharded_core_lora_bytes,
            unsharded_coda_lora_bytes=unsharded_coda_lora_bytes,
        )
