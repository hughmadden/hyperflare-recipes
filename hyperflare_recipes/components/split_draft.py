# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Causal confidence heads and prefix budget selection."""

import math
import hashlib
import heapq
from pathlib import Path
import struct

import torch
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from .linear import UnquantizedProjection


CF_MLP_DEPTH = 5
CF_MLP_INPUTS = 15
CF_MLP_HIDDEN = 64
CF_MLP_WORDS = 1384
CF_MLP_BYTES = 5536
DEFAULT_COUPLE_CF_A = 0.835
DEFAULT_COUPLE_CF_B = -0.044
DEFAULT_CF_TAIL_A = 1.0
DEFAULT_CF_TAIL_B = 0.0


def validate_confidence_mlp_weights(weights: torch.Tensor) -> torch.Tensor:
    """Validate the exact 1,384-word FP32 residual confidence MLP sidecar layout."""
    if not isinstance(weights, torch.Tensor):
        raise ValueError("confidence MLP weights must be a torch.Tensor")
    if weights.ndim != 1 or tuple(weights.shape) != (CF_MLP_WORDS,):
        raise ValueError(
            f"confidence MLP weights must have shape ({CF_MLP_WORDS},), got {tuple(weights.shape)}"
        )
    if weights.dtype != torch.float32:
        raise ValueError("confidence MLP weights must have dtype float32")
    if not weights.is_contiguous():
        raise ValueError("confidence MLP weights must be contiguous")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("confidence MLP weights must be finite")
    if not bool((weights[15:30] > 0.0).all()):
        raise ValueError("confidence MLP standard deviations sd must be strictly positive")
    return weights


def load_confidence_mlp_sidecar(path: str | Path, *, device=None) -> tuple[torch.Tensor, str]:
    """Load, validate, and hash a 5,536-byte little-endian FP32 confidence MLP sidecar."""
    if not isinstance(path, (str, Path)):
        raise ValueError("confidence MLP path must be a string or pathlib.Path")
    source = Path(path).expanduser()
    if not source.is_file():
        raise ValueError(f"confidence MLP weight file does not exist: {source}")
    try:
        data = source.read_bytes()
    except OSError as error:
        raise ValueError(f"failed to read confidence MLP weight file {source}: {error}") from error
    if len(data) != CF_MLP_BYTES:
        raise ValueError(
            f"confidence MLP weight file must be exactly {CF_MLP_BYTES} bytes, "
            f"got {len(data)} bytes: {source}"
        )
    words = struct.unpack("<1384f", data)
    weights = torch.tensor(words, dtype=torch.float32)
    if not weights.is_contiguous():
        weights = weights.contiguous()
    validate_confidence_mlp_weights(weights)
    digest = hashlib.sha256(data).hexdigest()
    if device is not None:
        target = torch.device(device)
        if target.type == "cuda":
            weights = persistent_copy(weights.to(target))
        else:
            weights = weights.to(target)
        record_numeric_tensor(weights)
    return weights, digest


def load_confidence_mlp_weights(path: str | Path, *, device=None) -> torch.Tensor:
    """Load and validate a 5,536-byte little-endian FP32 confidence MLP sidecar."""
    return load_confidence_mlp_sidecar(path, device=device)[0]


def _normalize_cf_active_depth(active_depth, batch: int, limit: int, device) -> torch.Tensor:
    """Normalize per-row active confidence depth to a clamped int64 tensor of shape (batch,)."""
    if type(batch) is not int or batch < 1:
        raise ValueError(f"cf active depth batch must be a positive integer, got {batch!r}")
    if type(limit) is not int or limit < 0:
        raise ValueError(f"cf active depth limit must be a nonnegative integer, got {limit!r}")
    target = torch.device(device)
    if isinstance(active_depth, torch.Tensor):
        if active_depth.device != target:
            raise ValueError("cf active depth tensor must share the confidence device")
        if active_depth.dtype == torch.bool or active_depth.is_floating_point() or active_depth.is_complex():
            raise ValueError("cf active depth tensor must have an integer dtype")
        if active_depth.ndim == 0:
            values = active_depth.to(dtype=torch.int64).reshape(1).expand(batch)
        elif active_depth.ndim == 1 and int(active_depth.shape[0]) == batch:
            values = active_depth.to(dtype=torch.int64)
        else:
            raise ValueError(
                f"cf active depth tensor must be scalar or shape ({batch},), got {tuple(active_depth.shape)}"
            )
    elif isinstance(active_depth, (list, tuple)):
        if len(active_depth) != batch:
            raise ValueError(
                f"cf active depth sequence must have length {batch}, got {len(active_depth)}"
            )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in active_depth):
            raise ValueError("cf active depth sequence must contain only integers")
        values = torch.tensor(active_depth, dtype=torch.int64, device=target)
    elif isinstance(active_depth, bool) or not isinstance(active_depth, int):
        raise ValueError("cf active depth must be an int, an int sequence, or an integer tensor")
    else:
        values = torch.full((batch,), active_depth, dtype=torch.int64, device=target)
    return values.clamp(min=0, max=limit).contiguous()


def _normalize_cf_summary(
    gathered_summary: torch.Tensor,
    *,
    world: int,
    summary_words: int,
) -> torch.Tensor:
    if not isinstance(gathered_summary, torch.Tensor):
        raise ValueError("cf summary must be a torch.Tensor")
    if gathered_summary.dtype != torch.float32:
        raise ValueError("cf summary must have dtype float32")
    if type(world) is not int or world < 1:
        raise ValueError(f"cf summary world must be a positive integer, got {world!r}")
    if type(summary_words) is not int or summary_words < 1:
        raise ValueError(f"cf summary_words must be a positive integer, got {summary_words!r}")
    width = world * summary_words
    if gathered_summary.ndim == 3:
        steps, batch, columns = map(int, gathered_summary.shape)
        if columns != width:
            raise ValueError(
                f"cf summary last dimension must be world * summary_words = {width}, got {columns}"
            )
        if steps < 1 or batch < 1:
            raise ValueError("cf summary requires positive steps and batch dimensions")
        return gathered_summary.reshape(steps, batch, world, summary_words).permute(1, 0, 2, 3).contiguous()
    if gathered_summary.ndim == 4:
        batch, steps, w_dim, words = map(int, gathered_summary.shape)
        if w_dim != world or words != summary_words:
            raise ValueError(
                "cf summary normalized layout must be [batch, steps, world, summary_words], "
                f"got {tuple(gathered_summary.shape)}"
            )
        if steps < 1 or batch < 1:
            raise ValueError("cf summary requires positive steps and batch dimensions")
        return gathered_summary.contiguous()
    raise ValueError(
        "cf summary must have shape [steps, batch, world * summary_words] or "
        "[batch, steps, world, summary_words]"
    )


def reduce_cf_summary_cpu(
    gathered_summary: torch.Tensor,
    *,
    world: int,
    summary_words: int = 32,
    second_max_word: int = 6,
    active_depth=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically reduce rank summaries into ``(margin, top1_logp)``.

    The reduction runs in exact rank order ``0..world-1`` in FP32, matching
    ``dspark.cu``'s confidence reduction with explicit empty-rank ``-inf``
    guards. Tied maxima across ranks skip only the first rank's maximum.
    """
    if type(second_max_word) is not int or not 0 <= second_max_word < summary_words:
        raise ValueError(
            f"cf summary second_max_word must be in [0, {summary_words}), got {second_max_word!r}"
        )
    entries = _normalize_cf_summary(
        gathered_summary, world=world, summary_words=summary_words
    )
    batch, steps = int(entries.shape[0]), int(entries.shape[1])
    device = entries.device
    step_valid = None
    if active_depth is not None:
        ad = _normalize_cf_active_depth(active_depth, batch, steps, device)
        step_valid = torch.arange(steps, device=device)[None, :] < ad[:, None]
    negative_inf = torch.full((batch, steps), -float("inf"), dtype=torch.float32, device=device)
    maximum = negative_inf.clone()
    for rank in range(world):
        top = entries[:, :, rank, 0]
        if step_valid is not None:
            top = torch.where(step_valid, top, negative_inf)
        maximum = torch.maximum(maximum, top)
    second = negative_inf.clone()
    mass = torch.zeros((batch, steps), dtype=torch.float32, device=device)
    skipped = torch.zeros((batch, steps), dtype=torch.bool, device=device)
    maximum_finite = torch.isfinite(maximum)
    for rank in range(world):
        top = entries[:, :, rank, 0]
        second_max = entries[:, :, rank, second_max_word]
        rank_mass = entries[:, :, rank, 1]
        if step_valid is not None:
            top = torch.where(step_valid, top, negative_inf)
            second_max = torch.where(step_valid, second_max, negative_inf)
            rank_mass = torch.where(step_valid, rank_mass, torch.zeros_like(rank_mass))
        take_as_second = (top == maximum) & (~skipped)
        skipped = skipped | take_as_second
        second = torch.where(take_as_second, second, torch.maximum(second, top))
        second = torch.maximum(second, second_max)
        valid = (top > -float("inf")) & maximum_finite
        delta = torch.where(valid, top - maximum, torch.zeros_like(top))
        term = torch.where(valid, rank_mass * torch.exp(delta), torch.zeros_like(top))
        mass = mass + term
    margin = torch.where(
        torch.isfinite(maximum) & torch.isfinite(second),
        maximum - second,
        torch.zeros_like(maximum),
    )
    positive_finite_mass = torch.isfinite(mass) & (mass > 0.0)
    safe_mass = torch.where(positive_finite_mass, mass, torch.ones_like(mass))
    top1_logp = torch.where(
        positive_finite_mass, -torch.log(safe_mass), torch.zeros_like(mass)
    )
    if step_valid is not None:
        margin = torch.where(step_valid, margin, torch.zeros_like(margin))
        top1_logp = torch.where(step_valid, top1_logp, torch.zeros_like(top1_logp))
    return margin.contiguous(), top1_logp.contiguous()


def eval_cf_mlp_cpu(
    shipped_logits: torch.Tensor,
    margin: torch.Tensor,
    top1_logp: torch.Tensor,
    weights: torch.Tensor,
    *,
    tail_a: float = DEFAULT_CF_TAIL_A,
    tail_b: float = DEFAULT_CF_TAIL_B,
    coupled=None,
    couple_cf_a: float = DEFAULT_COUPLE_CF_A,
    couple_cf_b: float = DEFAULT_COUPLE_CF_B,
    active_depth=None,
    causal_mask=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the residual confidence MLP over shipped logits and summary features."""
    if not isinstance(shipped_logits, torch.Tensor) or shipped_logits.ndim != 2:
        raise ValueError("shipped logits must be a 2D FP32 tensor")
    if shipped_logits.dtype != torch.float32:
        raise ValueError("shipped logits must have dtype float32")
    batch, depth = map(int, shipped_logits.shape)
    if depth < 1:
        raise ValueError("shipped logits require at least one depth column")
    device = shipped_logits.device
    validate_confidence_mlp_weights(weights)
    if weights.device != device:
        raise ValueError("confidence MLP weights must share the shipped logits device")
    needed = min(depth, CF_MLP_DEPTH)
    for label, value in (("margin", margin), ("top1_logp", top1_logp)):
        if not isinstance(value, torch.Tensor) or value.ndim != 2:
            raise ValueError(f"cf {label} must be a 2D FP32 tensor")
        if value.dtype != torch.float32 or value.device != device:
            raise ValueError(f"cf {label} must be FP32 on the shipped logits device")
        if int(value.shape[0]) != batch or int(value.shape[1]) < needed:
            raise ValueError(
                f"cf {label} must have shape [{batch}, >={needed}], got {tuple(value.shape)}"
            )
    for label, value in (
        ("tail_a", tail_a),
        ("tail_b", tail_b),
        ("couple_cf_a", couple_cf_a),
        ("couple_cf_b", couple_cf_b),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"cf {label} must be a finite float")
    if isinstance(coupled, torch.Tensor):
        if coupled.device != device:
            raise ValueError("cf coupled mask must share the shipped logits device")
        if coupled.ndim == 0:
            coupled_mask = coupled.to(dtype=torch.bool).expand(batch)
        elif coupled.ndim == 1 and int(coupled.shape[0]) == batch:
            coupled_mask = coupled.to(dtype=torch.bool)
        else:
            raise ValueError(f"cf coupled mask must be scalar or shape ({batch},)")
    elif coupled is None:
        coupled_mask = None
    elif isinstance(coupled, bool):
        coupled_mask = torch.full((batch,), coupled, dtype=torch.bool, device=device)
    else:
        raise ValueError("cf coupled mask must be a bool scalar or boolean tensor")
    if isinstance(causal_mask, torch.Tensor):
        if causal_mask.device != device:
            raise ValueError("cf causal mask must share the shipped logits device")
        if causal_mask.ndim == 0:
            causal_mask_t = causal_mask.to(dtype=torch.bool).expand(batch)
        elif causal_mask.ndim == 1 and int(causal_mask.shape[0]) == batch:
            causal_mask_t = causal_mask.to(dtype=torch.bool)
        else:
            raise ValueError(f"cf causal mask must be scalar or shape ({batch},)")
    elif causal_mask is None:
        causal_mask_t = None
    elif isinstance(causal_mask, bool):
        causal_mask_t = torch.full((batch,), causal_mask, dtype=torch.bool, device=device)
    else:
        raise ValueError("cf causal mask must be a bool scalar or boolean tensor")
    step_valid = None
    if active_depth is not None:
        ad = _normalize_cf_active_depth(active_depth, batch, depth, device)
        step_valid = torch.arange(depth, device=device)[None, :] < ad[:, None]
        shipped_logits = torch.where(step_valid, shipped_logits, torch.zeros_like(shipped_logits))
        margin = margin.clone()
        top1_logp = top1_logp.clone()
        step_valid_needed = step_valid[:, :needed]
        margin[:, :needed] = torch.where(
            step_valid_needed, margin[:, :needed], torch.zeros_like(margin[:, :needed])
        )
        top1_logp[:, :needed] = torch.where(
            step_valid_needed, top1_logp[:, :needed], torch.zeros_like(top1_logp[:, :needed])
        )
    mu = weights[0:15]
    sd = weights[15:30]
    w1 = weights[30:990].view(CF_MLP_HIDDEN, CF_MLP_INPUTS)
    b1 = weights[990:1054]
    w2 = weights[1054:1374].view(CF_MLP_DEPTH, CF_MLP_HIDDEN)
    b2 = weights[1374:1379]
    a = weights[1379:1384]
    if device.type == "cpu":
        try:
            import numpy as np
        except ImportError:
            np = None
        if np is not None:
            logits_np = shipped_logits.detach().numpy()
            weights_np = weights.detach().numpy()
            raw_np = np.zeros((batch, CF_MLP_INPUTS), dtype=np.float32)
            raw_np[:, :needed] = logits_np[:, :needed]
            raw_np[:, CF_MLP_DEPTH : CF_MLP_DEPTH + needed] = margin[:, :needed].detach().numpy()
            raw_np[:, 2 * CF_MLP_DEPTH : 2 * CF_MLP_DEPTH + needed] = top1_logp[:, :needed].detach().numpy()
            mu_np = weights_np[:CF_MLP_INPUTS]
            sd_np = weights_np[CF_MLP_INPUTS : 2 * CF_MLP_INPUTS]
            w1_np = weights_np[30:990].reshape(CF_MLP_HIDDEN, CF_MLP_INPUTS)
            b1_np = weights_np[990:1054]
            w2_np = weights_np[1054:1374].reshape(CF_MLP_DEPTH, CF_MLP_HIDDEN)
            b2_np = weights_np[1374:1379]
            a_np = weights_np[1379:1384]
            x_np = (raw_np - mu_np) / sd_np
            h_np = np.maximum(x_np @ w1_np.T + b1_np, 0.0)
            main_np = a_np[:needed] * raw_np[:, :needed] + h_np @ w2_np[:needed].T + b2_np[:needed]
            cal_np = np.empty((batch, depth), dtype=np.float32)
            cal_np[:, :needed] = main_np
            if depth > CF_MLP_DEPTH:
                cal_np[:, CF_MLP_DEPTH:] = (
                    np.float32(tail_a) * logits_np[:, CF_MLP_DEPTH:] + np.float32(tail_b)
                )
            if coupled_mask is not None:
                cm = coupled_mask.detach().cpu().contiguous().to(torch.bool).numpy()
                coupled_cal = np.float32(couple_cf_a) * cal_np + np.float32(couple_cf_b)
                cal_np = np.where(cm[:, None], coupled_cal, cal_np).astype(np.float32)
            cal_logits = torch.from_numpy(cal_np).to(device=device, dtype=torch.float32)
        else:
            first = shipped_logits[:, :needed]
            raw = torch.zeros((batch, CF_MLP_INPUTS), dtype=torch.float32, device=device)
            raw[:, :needed] = first
            raw[:, CF_MLP_DEPTH : CF_MLP_DEPTH + needed] = margin[:, :needed]
            raw[:, 2 * CF_MLP_DEPTH : 2 * CF_MLP_DEPTH + needed] = top1_logp[:, :needed]
            x = (raw - mu) / sd
            hidden = torch.relu(x @ w1.T + b1)
            main = a[:needed] * first + hidden @ w2[:needed].T + b2[:needed]
            cal_logits = torch.empty((batch, depth), dtype=torch.float32, device=device)
            cal_logits[:, :needed] = main
            if depth > CF_MLP_DEPTH:
                cal_logits[:, CF_MLP_DEPTH:] = tail_a * shipped_logits[:, CF_MLP_DEPTH:] + tail_b
            if coupled_mask is not None:
                cal_logits = torch.where(
                    coupled_mask[:, None],
                    couple_cf_a * cal_logits + couple_cf_b,
                    cal_logits,
                )
    else:
        first = shipped_logits[:, :needed]
        raw = torch.zeros((batch, CF_MLP_INPUTS), dtype=torch.float32, device=device)
        raw[:, :needed] = first
        raw[:, CF_MLP_DEPTH : CF_MLP_DEPTH + needed] = margin[:, :needed]
        raw[:, 2 * CF_MLP_DEPTH : 2 * CF_MLP_DEPTH + needed] = top1_logp[:, :needed]
        x = (raw - mu) / sd
        hidden = torch.relu(x @ w1.T + b1)
        main = a[:needed] * first + hidden @ w2[:needed].T + b2[:needed]
        cal_logits = torch.empty((batch, depth), dtype=torch.float32, device=device)
        cal_logits[:, :needed] = main
        if depth > CF_MLP_DEPTH:
            cal_logits[:, CF_MLP_DEPTH:] = tail_a * shipped_logits[:, CF_MLP_DEPTH:] + tail_b
        if coupled_mask is not None:
            cal_logits = torch.where(
                coupled_mask[:, None],
                couple_cf_a * cal_logits + couple_cf_b,
                cal_logits,
            )
    if causal_mask_t is not None:
        cal_logits = torch.where(causal_mask_t[:, None], shipped_logits, cal_logits)
    if step_valid is not None:
        cal_logits = torch.where(step_valid, cal_logits, torch.zeros_like(cal_logits))
    finite = torch.isfinite(cal_logits)
    safe_logits = torch.where(finite, cal_logits, torch.zeros_like(cal_logits))
    probabilities = torch.sigmoid(safe_logits).clamp(0.0, 1.0)
    probabilities = torch.where(finite, probabilities, torch.zeros_like(probabilities))
    if step_valid is not None:
        probabilities = torch.where(step_valid, probabilities, torch.zeros_like(probabilities))
    return cal_logits.contiguous(), probabilities.contiguous()


@triton.jit
def cf_mlp_kernel(
    Summary,
    Logits,
    Weights,
    ConfOut,
    LogitsOut,
    CoupledMask,
    ActiveDepth,
    CausalMask,
    B,
    DEPTH,
    TAIL_A,
    TAIL_B,
    COUPLE_CF_A,
    COUPLE_CF_B,
    WORLD: tl.constexpr,
    SUMMARY_WORDS: tl.constexpr = 32,
    SECOND_MAX_WORD: tl.constexpr = 6,
    WRITE_LOGITS: tl.constexpr = False,
    HAS_COUPLED_MASK: tl.constexpr = False,
    HAS_ACTIVE_DEPTH: tl.constexpr = False,
    HAS_CAUSAL_MASK: tl.constexpr = False,
    MAX_DEPTH: tl.constexpr = 16,
):
    """Deterministic per-row residual confidence MLP over gathered rank summaries.

    One program processes one batch row. Reductions over ranks, MLP inputs, and
    hidden units use fixed static order with FP32 arithmetic so every TP rank
    produces bit-identical calibrated probabilities.
    """
    b = tl.program_id(0)
    idx15 = tl.arange(0, 16)
    raw = tl.zeros((16,), dtype=tl.float32)
    active_depth = DEPTH
    if HAS_ACTIVE_DEPTH:
        active_depth = tl.minimum(tl.maximum(tl.load(ActiveDepth + b).to(tl.int32), 0), DEPTH)
    for j in tl.static_range(5):
        valid_j = (j < DEPTH) & (j < active_depth)
        jj = tl.minimum(tl.full((), j, tl.int32), DEPTH - 1)
        base = Summary + (jj * B + b) * (WORLD * SUMMARY_WORDS)
        maximum = tl.full((), -float("inf"), tl.float32)
        for r in tl.static_range(WORLD):
            maximum = tl.maximum(
                maximum,
                tl.load(base + r * SUMMARY_WORDS, mask=valid_j, other=-float("inf")),
            )
        second = tl.full((), -float("inf"), tl.float32)
        mass = tl.full((), 0.0, tl.float32)
        skipped = tl.full((), 0, tl.int1)
        maximum_finite = valid_j & (maximum == maximum) & (tl.abs(maximum) < float("inf"))
        for r in tl.static_range(WORLD):
            top = tl.load(base + r * SUMMARY_WORDS, mask=valid_j, other=-float("inf"))
            take_stats = (top == maximum) & (~skipped)
            skipped = skipped | take_stats
            second = tl.where(take_stats, second, tl.maximum(second, top))
            second = tl.maximum(
                second,
                tl.load(
                    base + r * SUMMARY_WORDS + SECOND_MAX_WORD,
                    mask=valid_j,
                    other=-float("inf"),
                ),
            )
            rank_mass = tl.load(base + r * SUMMARY_WORDS + 1, mask=valid_j, other=0.0)
            valid_rank = (top > -float("inf")) & maximum_finite
            delta = tl.where(valid_rank, top - maximum, 0.0)
            term = tl.where(valid_rank, rank_mass * tl.exp(delta), 0.0)
            mass = mass + term
        finite_pair = (
            (maximum == maximum)
            & (tl.abs(maximum) < float("inf"))
            & (second == second)
            & (tl.abs(second) < float("inf"))
        )
        margin = tl.where(valid_j & finite_pair, maximum - second, 0.0)
        valid_mass = valid_j & (mass == mass) & (mass > 0.0) & (tl.abs(mass) < float("inf"))
        top1 = tl.where(
            valid_mass,
            -tl.log(tl.where(valid_mass, mass, 1.0)),
            0.0,
        )
        c_j = tl.load(Logits + b * DEPTH + jj, mask=valid_j, other=0.0)
        c_j = tl.where(valid_j, c_j, 0.0)
        raw = tl.where((idx15 == j) & valid_j, c_j, raw)
        raw = tl.where((idx15 == 5 + j) & valid_j, margin, raw)
        raw = tl.where((idx15 == 10 + j) & valid_j, top1, raw)
    x = tl.zeros((16,), dtype=tl.float32)
    for i in tl.static_range(15):
        raw_i = tl.sum(tl.where(idx15 == i, raw, 0.0), 0)
        mu_i = tl.load(Weights + i)
        sd_i = tl.load(Weights + 15 + i)
        x_i = tl.div_rn(raw_i - mu_i, sd_i)
        x = tl.where(idx15 == i, x_i, x)
    depth_idx = tl.arange(0, MAX_DEPTH)
    main_mask = depth_idx < 5
    out = tl.load(Weights + 1374 + depth_idx, main_mask, other=0.0)
    for k in tl.static_range(64):
        wrow = tl.load(Weights + 30 + k * 15 + idx15, idx15 < 15, other=0.0)
        hidden_val = tl.load(Weights + 990 + k) + tl.sum(wrow * x, 0)
        hidden_val = tl.maximum(hidden_val, 0.0)
        w2col = tl.load(Weights + 1054 + depth_idx * 64 + k, main_mask, other=0.0)
        out = out + w2col * hidden_val
    active_out = (depth_idx < DEPTH) & (depth_idx < active_depth)
    c_all = tl.load(Logits + b * DEPTH + depth_idx, active_out, other=0.0)
    a_vec = tl.load(Weights + 1379 + depth_idx, main_mask, other=0.0)
    main_lg = a_vec * c_all + out
    tail_lg = TAIL_A * c_all + TAIL_B
    lg = tl.where(main_mask, main_lg, tail_lg)
    coupled = tl.full((), 0, tl.int1)
    if HAS_COUPLED_MASK:
        coupled = tl.load(CoupledMask + b) != 0
    lg = tl.where(coupled, COUPLE_CF_A * lg + COUPLE_CF_B, lg)
    causal = tl.full((), 0, tl.int1)
    if HAS_CAUSAL_MASK:
        causal = tl.load(CausalMask + b) != 0
    lg = tl.where(causal, c_all, lg)
    lg = tl.where(active_out, lg, 0.0)
    finite = (lg == lg) & (tl.abs(lg) < float("inf"))
    safe_lg = tl.where(finite, lg, 0.0)
    prob = 1.0 / (1.0 + tl.exp(-safe_lg))
    prob = tl.minimum(tl.maximum(prob, 0.0), 1.0)
    prob = tl.where(active_out & finite, prob, 0.0)
    store_mask = depth_idx < DEPTH
    tl.store(ConfOut + b * DEPTH + depth_idx, prob, store_mask)
    if WRITE_LOGITS:
        tl.store(LogitsOut + b * DEPTH + depth_idx, lg, store_mask)


def causal_prefix(confidences, threshold):
    """Admit position i using only confidence through i and stop at the first failure.

    Confidence i must depend only on history and proposals preceding i. Looking
    ahead to a later confidence when deciding whether to admit i biases sampling.
    """
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("confidence threshold must be finite and in (0, 1]")
    product, count = 1., 0
    for confidence in confidences:
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and in [0, 1]")
        product *= confidence
        if product < threshold:
            break
        count += 1
    return count


def lagged_budget(confidences, costs):
    """Choose a width from a completed previous round's confidence snapshot.

    Costs cover widths one through len(confidences)+1 and include the entire
    proposal, verification and feedback step. Current sampled drafts must not
    influence this decision.
    """
    if len(costs) != len(confidences) + 1 or any(not math.isfinite(c) or c <= 0 for c in costs):
        raise ValueError("positive complete-step costs must cover every verification width")
    expected, survival = 1., 1.
    utilities = [expected / costs[0]]
    for confidence, cost in zip(confidences, costs[1:], strict=True):
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and in [0, 1]")
        survival *= confidence
        expected += survival
        utilities.append(expected / cost)
    return max(range(len(utilities)), key=utilities.__getitem__) + 1


def allocate_draft_budget(confidences, budget):
    """Allocate a fixed draft count across causal request prefixes.

    The caller chooses the budget independently of these sampled proposals.
    A request's next confidence enters the frontier only after its preceding
    position has been admitted. Ties prefer the earlier position, then request.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("draft budget must be a nonnegative integer")
    rows = [tuple(row) for row in confidences]
    if any(not math.isfinite(p) or not 0 <= p <= 1 for row in rows for p in row):
        raise ValueError("confidence must be finite and in [0, 1]")
    frontier = [(-row[0], 0, slot) for slot, row in enumerate(rows) if row]
    heapq.heapify(frontier)
    counts = [0] * len(rows)
    for _ in range(min(budget, sum(map(len, rows)))):
        probability, position, slot = heapq.heappop(frontier)
        counts[slot] += 1
        if position + 1 < len(rows[slot]):
            heapq.heappush(frontier, (probability * rows[slot][position + 1], position + 1, slot))
    return tuple(counts)


class PreparedDraftConfidence:
    """Compute FP32 confidence from proposal hidden and predecessor Markov features."""

    def __init__(self, source, weight, output, *, name, bias=None, confidence_mlp=None,
                 world=1, summary_words=32, second_max_word=6,
                 tail_a=DEFAULT_CF_TAIL_A, tail_b=DEFAULT_CF_TAIL_B,
                 couple_cf_a=DEFAULT_COUPLE_CF_A, couple_cf_b=DEFAULT_COUPLE_CF_B):
        from .embedding import PreparedEmbedding

        owner, batch, width = source.owner, source.batch, source.width
        hidden_width = source.draft.head_hidden_shape[-1]
        embedding = source.markov.embed.weight
        if weight.shape != (1, hidden_width + embedding.shape[1]):
            raise ValueError("confidence weight must cover hidden and preceding-token Markov features")
        if confidence_mlp is not None:
            validate_confidence_mlp_weights(confidence_mlp)
            if confidence_mlp.device != embedding.device:
                raise ValueError("confidence MLP weights must share the draft embedding device")
            record_numeric_tensor(confidence_mlp)
        if type(world) is not int or world < 1:
            raise ValueError(f"confidence MLP world must be a positive integer, got {world!r}")
        if type(summary_words) is not int or summary_words < 1:
            raise ValueError(f"confidence MLP summary_words must be positive, got {summary_words!r}")
        if type(second_max_word) is not int or not 0 <= second_max_word < summary_words:
            raise ValueError(
                f"confidence MLP second_max_word must be in [0, {summary_words}), got {second_max_word!r}"
            )
        for label, value in (
            ("tail_a", tail_a), ("tail_b", tail_b),
            ("couple_cf_a", couple_cf_a), ("couple_cf_b", couple_cf_b),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"confidence MLP {label} must be a finite float")
        self.confidence_mlp = confidence_mlp
        self.cf_world = world
        self.cf_summary_words = summary_words
        self.cf_second_max_word = second_max_word
        self.cf_tail_a = float(tail_a)
        self.cf_tail_b = float(tail_b)
        self.cf_couple_a = float(couple_cf_a)
        self.cf_couple_b = float(couple_cf_b)
        tokens = torch.empty((batch * (width - 1),), dtype=torch.int64, device=embedding.device)
        markov = torch.empty((tokens.numel(), embedding.shape[1]), dtype=embedding.dtype, device=embedding.device)
        features = torch.empty((tokens.numel(), weight.shape[1]), dtype=weight.dtype, device=embedding.device)
        logits = torch.empty((tokens.numel(), 1), dtype=torch.float32, device=embedding.device)
        full_proposal = getattr(source, "full_proposal", None)
        head_hidden_pre_sliced = bool(getattr(source.draft, "head_hidden_pre_sliced", False))
        if head_hidden_pre_sliced:
            expected_slice = (owner.logit_offset, owner.logit_offset + width - 1)
            actual_slice = getattr(source.draft, "logit_slice", None)
            if actual_slice != expected_slice:
                raise ValueError(
                    f"pre-sliced draft head_hidden slice {actual_slice} does not match expected {expected_slice}"
                )
            offset = 0
        else:
            offset = owner.logit_offset
        self.use_staged = (
            full_proposal is not None
            and getattr(full_proposal, "stage_rows", False)
            and getattr(full_proposal, "batched_finish", False)
            and offset == 0
            and getattr(full_proposal, "active_steps", width - 1) == width - 1
        )
        self.embedding = None if self.use_staged else PreparedEmbedding(
            embedding, tokens, markov, session=owner.session,
            name=name + ".canonical_predecessors").functional(session=owner.session, dynamic_inputs=True)
        self.projection = UnquantizedProjection(features, weight, logits,
            session=owner.session, name=name, bias=bias).functional(session=owner.session)
        self.batch, self.depth, self.offset = batch, width - 1, offset
        self.feature_dtype = weight.dtype

    @staticmethod
    def _coupled_mask(coupled, batch, device):
        if coupled is None:
            return None
        if isinstance(coupled, torch.Tensor):
            if coupled.device != device:
                raise ValueError("cf coupled mask must share the confidence device")
            if coupled.ndim == 0:
                return coupled.to(dtype=torch.bool).expand(batch).contiguous()
            if coupled.ndim == 1 and int(coupled.shape[0]) == batch:
                return coupled.to(dtype=torch.bool).contiguous()
            raise ValueError(f"cf coupled mask must be scalar or shape ({batch},)")
        if isinstance(coupled, bool):
            return coupled
        raise ValueError("cf coupled mask must be a bool scalar or boolean tensor")

    @staticmethod
    def _causal_mask(causal_mask, batch, device):
        if causal_mask is None:
            return None
        if isinstance(causal_mask, torch.Tensor):
            if causal_mask.device != device:
                raise ValueError("cf causal mask must share the confidence device")
            if causal_mask.ndim == 0:
                return causal_mask.to(dtype=torch.bool).expand(batch).contiguous()
            if causal_mask.ndim == 1 and int(causal_mask.shape[0]) == batch:
                return causal_mask.to(dtype=torch.bool).contiguous()
            raise ValueError(f"cf causal mask must be scalar or shape ({batch},)")
        if isinstance(causal_mask, bool):
            return causal_mask
        raise ValueError("cf causal mask must be a bool scalar or boolean tensor")

    def __call__(self, proposal, *, coupled=None, active_depth=None, causal_mask=None):
        hidden = proposal.features["head_hidden"][:, self.offset:self.offset + self.depth]
        staged = None if proposal.features is None else proposal.features.get("markov_staged")
        if staged is not None and self.offset == 0 and staged.shape[0] == self.depth:
            embedded = staged.transpose(0, 1)
        else:
            if self.embedding is None:
                if staged is not None and self.offset == 0:
                    raise ValueError(
                        f"PreparedDraftConfidence expected markov_staged depth {self.depth}, got {staged.shape[0]}"
                    )
                raise ValueError(
                    "PreparedDraftConfidence requires proposal features['markov_staged'] when use_staged=True"
                )
            preceding = torch.cat((torch.where(proposal.active[:, None], proposal.candidates[:, :1], 0),
                                   proposal.drafts[:, :self.depth - 1]), dim=1)
            embedded = self.embedding(token_ids=preceding.reshape(-1)).view(self.batch, self.depth, -1)
        features = torch.cat((hidden, embedded), dim=-1).to(self.feature_dtype)
        raw_logits = self.projection(features.view(self.batch * self.depth, -1)).view(self.batch, self.depth)
        weights = getattr(self, "confidence_mlp", None)
        if weights is None:
            return raw_logits.sigmoid()
        raw_logits = raw_logits.to(torch.float32).contiguous()
        proposal_features = proposal.features
        cf_summary = None if proposal_features is None else proposal_features.get("cf_summary")
        cf_margin = None if proposal_features is None else proposal_features.get("cf_margin")
        cf_logp = None if proposal_features is None else proposal_features.get("cf_logp")
        resolved_active_depth = (
            active_depth
            if active_depth is not None
            else (None if proposal_features is None else proposal_features.get("cf_active_depth"))
        )
        coupled_mask = self._coupled_mask(coupled, self.batch, raw_logits.device)
        causal_mask_t = self._causal_mask(causal_mask, self.batch, raw_logits.device)
        if cf_summary is not None:
            if cf_summary.ndim == 2 and self.depth == 1:
                cf_summary = cf_summary.view(1, self.batch, -1)
            if raw_logits.is_cuda:
                if cf_summary.ndim == 4:
                    # Normalized [batch, steps, world, words] follows the CPU path.
                    steps = int(cf_summary.shape[1])
                    summary_t = cf_summary.permute(1, 0, 2, 3).reshape(
                        steps, self.batch, self.cf_world * self.cf_summary_words
                    ).contiguous()
                else:
                    summary_t = cf_summary.contiguous()
                steps = int(summary_t.shape[0])
                if steps != self.depth or int(summary_t.shape[1]) != self.batch:
                    raise ValueError(
                        "cf summary must cover every confidence depth for the batch, "
                        f"got {tuple(summary_t.shape)} for depth={self.depth}, batch={self.batch}"
                    )
                if self.depth > 16:
                    raise ValueError("cf MLP kernel supports at most depth 16")
                probs_out = torch.empty(
                    (self.batch, self.depth), dtype=torch.float32, device=raw_logits.device
                )
                if isinstance(coupled_mask, torch.Tensor):
                    coupled_arg = coupled_mask.to(dtype=torch.int32)
                    has_coupled = True
                elif coupled_mask is True:
                    coupled_arg = torch.ones(
                        (self.batch,), dtype=torch.int32, device=raw_logits.device
                    )
                    has_coupled = True
                elif coupled_mask is False:
                    coupled_arg = weights
                    has_coupled = False
                else:
                    coupled_arg = weights
                    has_coupled = False
                if resolved_active_depth is not None:
                    active_depth_arg = _normalize_cf_active_depth(
                        resolved_active_depth, self.batch, self.depth, raw_logits.device
                    ).to(torch.int32).contiguous()
                    has_active_depth = True
                else:
                    active_depth_arg = weights
                    has_active_depth = False
                if isinstance(causal_mask_t, torch.Tensor):
                    causal_arg = causal_mask_t.to(dtype=torch.int32)
                    has_causal = True
                elif causal_mask_t is True:
                    causal_arg = torch.ones(
                        (self.batch,), dtype=torch.int32, device=raw_logits.device
                    )
                    has_causal = True
                elif causal_mask_t is False:
                    causal_arg = weights
                    has_causal = False
                else:
                    causal_arg = weights
                    has_causal = False
                torch.library.wrap_triton(cf_mlp_kernel)[(self.batch,)](
                    summary_t,
                    raw_logits,
                    weights,
                    probs_out,
                    probs_out,
                    coupled_arg,
                    active_depth_arg,
                    causal_arg,
                    self.batch,
                    self.depth,
                    self.cf_tail_a,
                    self.cf_tail_b,
                    self.cf_couple_a,
                    self.cf_couple_b,
                    WORLD=self.cf_world,
                    SUMMARY_WORDS=self.cf_summary_words,
                    SECOND_MAX_WORD=self.cf_second_max_word,
                    WRITE_LOGITS=False,
                    HAS_COUPLED_MASK=has_coupled,
                    HAS_ACTIVE_DEPTH=has_active_depth,
                    HAS_CAUSAL_MASK=has_causal,
                )
                return probs_out
            margin, top1 = reduce_cf_summary_cpu(
                cf_summary,
                world=self.cf_world,
                summary_words=self.cf_summary_words,
                second_max_word=self.cf_second_max_word,
                active_depth=resolved_active_depth,
            )
            if int(margin.shape[1]) != self.depth:
                raise ValueError(
                    f"cf summary steps {margin.shape[1]} disagree with confidence depth {self.depth}"
                )
            _, probabilities = eval_cf_mlp_cpu(
                raw_logits,
                margin,
                top1,
                weights,
                tail_a=getattr(self, "cf_tail_a", DEFAULT_CF_TAIL_A),
                tail_b=getattr(self, "cf_tail_b", DEFAULT_CF_TAIL_B),
                coupled=coupled_mask,
                couple_cf_a=getattr(self, "cf_couple_a", DEFAULT_COUPLE_CF_A),
                couple_cf_b=getattr(self, "cf_couple_b", DEFAULT_COUPLE_CF_B),
                active_depth=resolved_active_depth,
                causal_mask=causal_mask_t,
            )
            return probabilities
        if cf_margin is not None and cf_logp is not None:
            _, probabilities = eval_cf_mlp_cpu(
                raw_logits,
                cf_margin,
                cf_logp,
                weights,
                tail_a=getattr(self, "cf_tail_a", DEFAULT_CF_TAIL_A),
                tail_b=getattr(self, "cf_tail_b", DEFAULT_CF_TAIL_B),
                coupled=coupled_mask,
                couple_cf_a=getattr(self, "cf_couple_a", DEFAULT_COUPLE_CF_A),
                couple_cf_b=getattr(self, "cf_couple_b", DEFAULT_COUPLE_CF_B),
                active_depth=resolved_active_depth,
                causal_mask=causal_mask_t,
            )
            return probabilities
        return raw_logits.sigmoid()
