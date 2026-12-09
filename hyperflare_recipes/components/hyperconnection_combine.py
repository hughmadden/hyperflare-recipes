# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 token-major Triton hyperconnection combine-norm kernel for prefill."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import warmup_triton

# Bind fixed SM120 launch configurations to each kernel via single-Config autotune decorators
# so warmup_triton and wrapped whole-forward launches share identical specialization options.
_COMBINE_NORM_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_TILED_DOWN_CONFIG = triton.Config({}, num_warps=8, num_stages=3)
_TILED_REDUCE_CONFIG = triton.Config({}, num_warps=4, num_stages=2)


@triton.autotune(configs=[_COMBINE_NORM_CONFIG], key=[])
@triton.jit(do_not_specialize=["INJ_STRIDE"])
def _combine_norm_512(
    STATE,
    BLOCK,
    PROJ_SHARED,
    SHARED_GATE,
    INJ,
    GAIN,
    COMBINED,
    NORMALIZED,
    INJ_STRIDE,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    EVICT_RES: tl.constexpr,
    FUSE_MLP: tl.constexpr,
):
    """Token-major 4-CTA-per-token combine_norm over unmasked 512-element chunks.

    Scheduling ``pid = token * 4 + stream`` keeps ``block_output[token]`` hot in L2 across
    all four streams instead of sweeping all tokens of stream 0 before touching stream 1.
    When ``FUSE_MLP`` is enabled, computes ``routed + shared_projected * sigmoid(shared_gate)``
    with BF16 rounding in registers, avoiding materializing the intermediate MLP sum.
    Specializes H=2560 (5x512) and H=2048 (4x512) as single-pass register-resident paths and
    supports any other positive multiple of 512 via an L2-resident two-pass static loop.
    """
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // S
    stream = pid % S
    k = tl.arange(0, 512)
    b_base = tok * H
    s_base = (tok * S + stream) * H
    g_base = stream * H

    logit = tl.load(INJ + tok * INJ_STRIDE + stream).to(tl.float32)
    scale = 2.0 * tl.sigmoid(logit * (1.0 / S))

    if H == 2560:
        if FUSE_MLP:
            sg = tl.sigmoid(tl.load(SHARED_GATE + tok).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            b0 = (
                tl.load(BLOCK + b_base + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b1 = (
                tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 512 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b2 = (
                tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1024 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b3 = (
                tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1536 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b4 = (
                tl.load(BLOCK + b_base + 2048 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 2048 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
        else:
            b0 = tl.load(BLOCK + b_base + k).to(tl.float32)
            b1 = tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
            b2 = tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
            b3 = tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)
            b4 = tl.load(BLOCK + b_base + 2048 + k).to(tl.float32)

        if EVICT_RES:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c4 = tl.fma(scale, b4, tl.load(STATE + s_base + 2048 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 512 + k, c1, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1024 + k, c2, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1536 + k, c3, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 2048 + k, c4, eviction_policy="evict_first")
        else:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k).to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k).to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k).to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k).to(tl.float32)).to(tl.bfloat16)
            c4 = tl.fma(scale, b4, tl.load(STATE + s_base + 2048 + k).to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0)
            tl.store(COMBINED + s_base + 512 + k, c1)
            tl.store(COMBINED + s_base + 1024 + k, c2)
            tl.store(COMBINED + s_base + 1536 + k, c3)
            tl.store(COMBINED + s_base + 2048 + k, c4)

        f0, f1, f2, f3, f4 = (
            c0.to(tl.float32),
            c1.to(tl.float32),
            c2.to(tl.float32),
            c3.to(tl.float32),
            c4.to(tl.float32),
        )
        sq = tl.sum(tl.fma(f4, f4, tl.fma(f3, f3, tl.fma(f2, f2, tl.fma(f1, f1, f0 * f0)))), axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))

        tl.store(NORMALIZED + s_base + k, (f0 * inv_rms * tl.load(GAIN + g_base + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 512 + k, (f1 * inv_rms * tl.load(GAIN + g_base + 512 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1024 + k, (f2 * inv_rms * tl.load(GAIN + g_base + 1024 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1536 + k, (f3 * inv_rms * tl.load(GAIN + g_base + 1536 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 2048 + k, (f4 * inv_rms * tl.load(GAIN + g_base + 2048 + k).to(tl.float32)).to(tl.bfloat16))
    elif H == 2048:
        if FUSE_MLP:
            sg = tl.sigmoid(tl.load(SHARED_GATE + tok).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            b0 = (
                tl.load(BLOCK + b_base + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b1 = (
                tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 512 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b2 = (
                tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1024 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b3 = (
                tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1536 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
        else:
            b0 = tl.load(BLOCK + b_base + k).to(tl.float32)
            b1 = tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
            b2 = tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
            b3 = tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)

        if EVICT_RES:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 512 + k, c1, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1024 + k, c2, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1536 + k, c3, eviction_policy="evict_first")
        else:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k).to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k).to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k).to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k).to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0)
            tl.store(COMBINED + s_base + 512 + k, c1)
            tl.store(COMBINED + s_base + 1024 + k, c2)
            tl.store(COMBINED + s_base + 1536 + k, c3)

        f0, f1, f2, f3 = (
            c0.to(tl.float32),
            c1.to(tl.float32),
            c2.to(tl.float32),
            c3.to(tl.float32),
        )
        sq = tl.sum(tl.fma(f3, f3, tl.fma(f2, f2, tl.fma(f1, f1, f0 * f0))), axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))

        tl.store(NORMALIZED + s_base + k, (f0 * inv_rms * tl.load(GAIN + g_base + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 512 + k, (f1 * inv_rms * tl.load(GAIN + g_base + 512 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1024 + k, (f2 * inv_rms * tl.load(GAIN + g_base + 1024 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1536 + k, (f3 * inv_rms * tl.load(GAIN + g_base + 1536 + k).to(tl.float32)).to(tl.bfloat16))
    else:
        if FUSE_MLP:
            sg = tl.sigmoid(tl.load(SHARED_GATE + tok).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        sq_vec = tl.zeros((512,), dtype=tl.float32)
        for off in tl.static_range(0, H, 512):
            if FUSE_MLP:
                b = (
                    tl.load(BLOCK + b_base + off + k).to(tl.float32)
                    + (tl.load(PROJ_SHARED + b_base + off + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
                ).to(tl.bfloat16).to(tl.float32)
            else:
                b = tl.load(BLOCK + b_base + off + k).to(tl.float32)
            if EVICT_RES:
                st = tl.load(STATE + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
            else:
                st = tl.load(STATE + s_base + off + k).to(tl.float32)
            c = tl.fma(scale, b, st).to(tl.bfloat16)
            tl.store(COMBINED + s_base + off + k, c)
            cf = c.to(tl.float32)
            sq_vec = tl.fma(cf, cf, sq_vec)
        sq = tl.sum(sq_vec, axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))
        for off in tl.static_range(0, H, 512):
            if EVICT_RES:
                cf = tl.load(COMBINED + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
            else:
                cf = tl.load(COMBINED + s_base + off + k).to(tl.float32)
            tl.store(
                NORMALIZED + s_base + off + k,
                (cf * inv_rms * tl.load(GAIN + g_base + off + k).to(tl.float32)).to(tl.bfloat16),
            )


def supports_triton_combine_norm(
    tokens: int,
    device: torch.device,
    *,
    hidden: int = 2560,
    streams: int = 4,
    fuse_mlp: bool = False,
) -> bool:
    # 4 CTAs/token at 4 warps/CTA reaches full SM120/SM121 occupancy at 64 tokens (256 CTAs);
    # below 64 tokens tuned b12x _PackedCombineNorm (10 warps/CTA) + Inductor add wins,
    # and without MLP fusion b12x remains competitive when L2-hot below 1024 tokens.
    min_tokens = 64 if fuse_mlp else 1024
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
        and hidden > 0
        and hidden % 512 == 0
        and streams == 4
        and tokens >= min_tokens
    )


def warmup_combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    *,
    eps: float,
    fuse_mlp: bool = False,
) -> tuple[tuple[int, int, int], dict]:
    if state.ndim != 2 or block_output.ndim != 2:
        raise ValueError("combine_norm requires 2D state and block_output tensors")
    tokens, residual_width = state.shape
    hidden = block_output.shape[1]
    if hidden <= 0 or hidden % 512 != 0 or residual_width != 4 * hidden:
        raise ValueError(
            f"combine_norm requires positive multiple-of-512 hidden with state width 4*H, "
            f"got state {tuple(state.shape)} and block_output {tuple(block_output.shape)}"
        )
    if block_output.shape != (tokens, hidden):
        raise ValueError(
            f"combine_norm requires [{tokens}, {hidden}] block_output, got {tuple(block_output.shape)}"
        )
    if norm_gain.shape != (residual_width,):
        raise ValueError(
            f"combine_norm requires [{residual_width}] norm_gain, got {tuple(norm_gain.shape)}"
        )
    if combined.shape != state.shape or normalized.shape != state.shape:
        raise ValueError("combine_norm outputs must match state shape")
    if injection_logits.stride(1) != 1:
        raise ValueError("combine_norm requires row-contiguous injection logits")
    evict_res = 2048 < tokens <= 4096
    grid = (tokens * 4, 1, 1)
    options = {
        "EPS": float(eps),
        "H": hidden,
        "S": 4,
        "EVICT_RES": evict_res,
        "FUSE_MLP": bool(fuse_mlp),
        "enable_fp_fusion": False,
    }
    shared_gate = torch.zeros((tokens, 1), dtype=state.dtype, device=state.device)
    warmup_triton(
        _combine_norm_512.fn,
        (
            state,
            block_output,
            block_output,
            shared_gate,
            injection_logits,
            norm_gain,
            combined,
            normalized,
            injection_logits.stride(0),
        ),
        grid,
        num_warps=_COMBINE_NORM_CONFIG.num_warps,
        num_stages=_COMBINE_NORM_CONFIG.num_stages,
        **options,
    )
    return grid, options


def launch_combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    *,
    grid: tuple[int, int, int],
    options: dict,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out_combined: torch.Tensor | None = None,
    out_normalized: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = options.get("H", 2560)
    streams = options.get("S", 4)
    if streams != 4 or hidden <= 0 or hidden % 512 != 0:
        raise ValueError(
            f"combine_norm requires S=4 and positive multiple-of-512 H, got S={streams}, H={hidden}"
        )
    residual_width = streams * hidden
    if grid[0] <= 0 or grid[0] % streams != 0:
        raise ValueError(f"combine_norm requires a positive multiple-of-4 grid, got {grid[0]}")
    expected_tokens = grid[0] // streams
    if state.shape != (expected_tokens, residual_width) or state.dtype != torch.bfloat16 or not state.is_contiguous():
        raise ValueError(
            f"combine_norm requires contiguous BF16 [{expected_tokens}, {residual_width}] state, "
            f"got {tuple(state.shape)} {state.dtype}"
        )
    if (
        block_output.shape != (expected_tokens, hidden)
        or block_output.dtype != torch.bfloat16
        or not block_output.is_contiguous()
    ):
        raise ValueError(
            f"combine_norm requires contiguous BF16 [{expected_tokens}, {hidden}] block_output, "
            f"got {tuple(block_output.shape)} {block_output.dtype}"
        )
    if (
        injection_logits.ndim != 2
        or injection_logits.shape != (expected_tokens, streams)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
    ):
        raise ValueError(
            f"combine_norm requires row-contiguous BF16 [{expected_tokens}, {streams}] injection logits, "
            f"got {tuple(injection_logits.shape)} {injection_logits.dtype}"
        )
    if norm_gain.shape != (residual_width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(
            f"combine_norm requires contiguous FP32 [{residual_width}] norm_gain, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
        )
    if options["FUSE_MLP"]:
        if shared_projected is None or shared_gate is None:
            raise ValueError("fused MLP combine_norm requires shared_projected and shared_gate")
        if (
            shared_projected.shape != block_output.shape
            or shared_projected.dtype != torch.bfloat16
            or not shared_projected.is_contiguous()
        ):
            raise ValueError(
                f"fused MLP combine_norm requires contiguous BF16 [{expected_tokens}, {hidden}] shared_projected"
            )
        if (
            shared_gate.shape != (expected_tokens, 1)
            or shared_gate.dtype != torch.bfloat16
            or not shared_gate.is_contiguous()
        ):
            raise ValueError("fused MLP combine_norm requires contiguous BF16 [tokens, 1] shared_gate")
    combined = torch.empty_like(state) if out_combined is None else out_combined
    normalized = torch.empty_like(state) if out_normalized is None else out_normalized
    proj = block_output if shared_projected is None else shared_projected
    gate = injection_logits if shared_gate is None else shared_gate
    torch.library.wrap_triton(_combine_norm_512)[grid](
        state,
        block_output,
        proj,
        gate,
        injection_logits,
        norm_gain,
        combined,
        normalized,
        injection_logits.stride(0),
        **options,
    )
    return combined, normalized


@triton.autotune(configs=[_TILED_DOWN_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS", "INJ_STRIDE", "SHARED_GATE_STRIDE"])
def _combine_norm_down_tiled_split4(
    STATE,
    BLOCK,
    PROJ_SHARED,
    SHARED_GATE,
    INJ,
    GAIN,
    DOWN_W,
    COMBINED,
    NORMALIZED,
    PARTIAL,
    ROWS,
    INJ_STRIDE,
    SHARED_GATE_STRIDE,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    DOWN_ROWS: tl.constexpr,
    OUT_ROWS: tl.constexpr,
    FUSE_MLP: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BK_P1: tl.constexpr,
    CHECK_M: tl.constexpr,
    BN0: tl.constexpr,
):
    """Fused large-batch combine_norm + hyperconnection down projection over one stream per CTA.

    Each program handles ``BM`` tokens of one residual stream in reverse token-major order
    (``pid_m = (num_m - 1) - pid // 4``, ``stream = pid % 4``) so ``BLOCK`` stays hot in L2
    across streams, ``COMBINED`` stays in L2 between Pass 1 and Pass 2, and single-use
    ``STATE`` and Pass-2 ``COMBINED`` loads use ``evict_first``. ``NORMALIZED``, ``DOWN_W``,
    and ``PARTIAL`` use normal LRU placement (avoiding ``evict_last`` pinning across
    downstream gate and MoE kernels) so low-index ``NORMALIZED`` rows written last remain
    warm in L2 for the following gate. Writes deterministic FP32 stream partials
    ``[ROWS, 4, OUT_ROWS]`` consumed by ``_reduce_down_partial_silu``.
    """
    pid = tl.program_id(0)
    num_m = tl.cdiv(ROWS, BM)
    pid_m = (num_m - 1) - (pid // S)
    stream = pid % S
    m0 = pid_m * BM
    ms = m0 + tl.arange(0, BM)
    mm = ms < ROWS
    ms64 = ms.to(tl.int64)

    logit = tl.load(INJ + ms64 * INJ_STRIDE + stream, mask=mm, other=0.0).to(tl.float32)
    scale = 2.0 * tl.sigmoid(logit * (1.0 / S))
    if FUSE_MLP:
        sg = (
            tl.sigmoid(tl.load(SHARED_GATE + ms64 * SHARED_GATE_STRIDE, mask=mm, other=0.0).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    else:
        sg = tl.zeros((BM,), dtype=tl.float32)
    g_base = stream * H

    # Pass 1: combine residual stream into L2-hot COMBINED and accumulate FP32 sum of squares.
    st_ptr = tl.make_block_ptr(STATE + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    blk_ptr = tl.make_block_ptr(BLOCK, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    cb_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    if FUSE_MLP:
        sh_ptr = tl.make_block_ptr(PROJ_SHARED, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    sq = tl.zeros((BM,), dtype=tl.float32)
    for _ in range(0, H, BK_P1):
        if CHECK_M:
            bl = tl.load(blk_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
            st = tl.load(st_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
            if FUSE_MLP:
                sh = tl.load(sh_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
                b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            else:
                b = bl
            c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
            tl.store(cb_ptr, c, boundary_check=(0,))
        else:
            bl = tl.load(blk_ptr).to(tl.float32)
            st = tl.load(st_ptr, eviction_policy="evict_first").to(tl.float32)
            if FUSE_MLP:
                sh = tl.load(sh_ptr).to(tl.float32)
                b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            else:
                b = bl
            c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
            tl.store(cb_ptr, c)
        cf = c.to(tl.float32)
        sq += tl.sum(cf * cf, axis=1)
        st_ptr = tl.advance(st_ptr, (0, BK_P1))
        blk_ptr = tl.advance(blk_ptr, (0, BK_P1))
        cb_ptr = tl.advance(cb_ptr, (0, BK_P1))
        if FUSE_MLP:
            sh_ptr = tl.advance(sh_ptr, (0, BK_P1))
    inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))

    pbase = (ms64 * S + stream)[:, None] * OUT_ROWS

    # Pass 2: normalize from L2-hot COMBINED, write NORMALIZED, and compute columns 0..BN0.
    c_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    n_store_ptr = tl.make_block_ptr(NORMALIZED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    w0_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, 0), (BK, BN0), (0, 1))
    acc0 = tl.zeros((BM, BN0), dtype=tl.float32)
    k = tl.arange(0, BK)
    for k0 in range(0, H, BK):
        if CHECK_M:
            c = tl.load(c_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
        else:
            c = tl.load(c_ptr, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(GAIN + g_base + k0 + k).to(tl.float32)
        n = (c * inv_rms[:, None] * g[None, :]).to(tl.bfloat16)
        if CHECK_M:
            tl.store(n_store_ptr, n, boundary_check=(0,))
        else:
            tl.store(n_store_ptr, n)
        acc0 = tl.dot(n, tl.load(w0_ptr), acc0)
        c_ptr = tl.advance(c_ptr, (0, BK))
        n_store_ptr = tl.advance(n_store_ptr, (0, BK))
        w0_ptr = tl.advance(w0_ptr, (BK, 0))
    tl.store(PARTIAL + pbase + tl.arange(0, BN0)[None, :], acc0, mask=mm[:, None])

    # Pass 3: read L2-hot NORMALIZED and compute remaining columns BN0..OUT_ROWS in 128-wide tiles.
    if OUT_ROWS > BN0:
        c1 = tl.arange(0, 128)
        for col0 in tl.static_range(BN0, OUT_ROWS, 128):
            n_ptr = tl.make_block_ptr(NORMALIZED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
            w1_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, col0), (BK, 128), (0, 1))
            acc1 = tl.zeros((BM, 128), dtype=tl.float32)
            for _ in range(0, H, BK):
                if CHECK_M:
                    n = tl.load(n_ptr, boundary_check=(0,), padding_option="zero")
                else:
                    n = tl.load(n_ptr)
                acc1 = tl.dot(n, tl.load(w1_ptr, boundary_check=(1,), padding_option="zero"), acc1)
                n_ptr = tl.advance(n_ptr, (0, BK))
                w1_ptr = tl.advance(w1_ptr, (BK, 0))
            tl.store(
                PARTIAL + pbase + (col0 + c1)[None, :],
                acc1,
                mask=mm[:, None] & (c1[None, :] < (OUT_ROWS - col0)),
            )


@triton.autotune(configs=[_TILED_REDUCE_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _reduce_down_partial_silu(
    PARTIAL,
    BOTTLENECK,
    INJ_OUT,
    ROWS,
    OUT_ROWS: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    HAS_NEXT_INJ: tl.constexpr,
    BM: tl.constexpr,
):
    """Sum token-major FP32 stream partials [ROWS, 4, OUT_ROWS] and apply BF16-rounded ScaledSilu."""
    pid = tl.program_id(0)
    ms = pid * BM + tl.arange(0, BM)
    mm = ms < ROWS
    ms64 = ms.to(tl.int64)
    r0 = (ms64 * S + 0)[:, None] * OUT_ROWS
    r1 = (ms64 * S + 1)[:, None] * OUT_ROWS
    r2 = (ms64 * S + 2)[:, None] * OUT_ROWS
    r3 = (ms64 * S + 3)[:, None] * OUT_ROWS

    full256: tl.constexpr = (R // 256) * 256
    for col0 in tl.static_range(0, full256, 256):
        c0 = col0 + tl.arange(0, 256)
        a0 = (
            tl.load(PARTIAL + r0 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r1 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r2 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r3 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
        )
        s0 = (a0.to(tl.bfloat16).to(tl.float32) * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
        tl.store(BOTTLENECK + ms64[:, None] * R + c0[None, :], (s0 * tl.sigmoid(s0)).to(tl.bfloat16), mask=mm[:, None])
    for col1 in tl.static_range(full256, R, 64):
        c1 = col1 + tl.arange(0, 64)
        a1 = (
            tl.load(PARTIAL + r0 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r1 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r2 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r3 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
        )
        s1 = (a1.to(tl.bfloat16).to(tl.float32) * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
        tl.store(BOTTLENECK + ms64[:, None] * R + c1[None, :], (s1 * tl.sigmoid(s1)).to(tl.bfloat16), mask=mm[:, None])
    if HAS_NEXT_INJ:
        j = tl.arange(0, 4)
        ai = (
            tl.load(PARTIAL + r0 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r1 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r2 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r3 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
        )
        tl.store(INJ_OUT + ms64[:, None] * 4 + j[None, :], ai.to(tl.bfloat16), mask=mm[:, None])


def supports_tiled_combine_down(
    tokens: int,
    following_tokens: int,
    following_lowrank: int,
    down_weight: torch.Tensor,
    device: torch.device,
    *,
    has_next_injection: bool = False,
    hidden: int | None = None,
    streams: int = 4,
) -> bool:
    if streams != 4 or down_weight.ndim != 2:
        return False
    if hidden is None:
        if down_weight.shape[1] <= 0 or down_weight.shape[1] % streams != 0:
            return False
        hidden = down_weight.shape[1] // streams
    residual_width = streams * hidden
    min_down_rows = following_lowrank + (streams if has_next_injection else 0)
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (12, 0)
        and tokens > 4096
        and following_tokens == tokens
        and hidden > 0
        and hidden % 512 == 0
        and following_lowrank >= 64
        and following_lowrank % 64 == 0
        and down_weight.dtype == torch.bfloat16
        and down_weight.is_contiguous()
        and down_weight.shape[1] == residual_width
        and down_weight.shape[0] >= min_down_rows
    )


def warmup_tiled_combine_down(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    bottleneck: torch.Tensor,
    *,
    eps: float,
    has_next_injection: bool,
    fuse_mlp: bool = False,
) -> tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int]:
    if state.ndim != 2 or block_output.ndim != 2 or bottleneck.ndim != 2 or down_weight.ndim != 2:
        raise ValueError("tiled combine_down requires 2D state, block_output, bottleneck, and down_weight tensors")
    tokens, residual_width = state.shape
    hidden = block_output.shape[1]
    lowrank = bottleneck.shape[1]
    if hidden <= 0 or hidden % 512 != 0 or residual_width != 4 * hidden:
        raise ValueError(
            f"tiled combine_down requires positive multiple-of-512 hidden with state width 4*H, "
            f"got state {tuple(state.shape)} and block_output {tuple(block_output.shape)}"
        )
    if block_output.shape != (tokens, hidden):
        raise ValueError(
            f"tiled combine_down requires [{tokens}, {hidden}] block_output, got {tuple(block_output.shape)}"
        )
    if lowrank < 64 or lowrank % 64 != 0 or bottleneck.shape != (tokens, lowrank):
        raise ValueError(
            f"tiled combine_down requires multiple-of-64 lowrank >= 64 and [{tokens}, {lowrank}] bottleneck, "
            f"got {tuple(bottleneck.shape)}"
        )
    out_rows = lowrank + (4 if has_next_injection else 0)
    if down_weight.shape[1] != residual_width or down_weight.shape[0] < out_rows:
        raise ValueError(
            f"tiled combine_down requires [>={out_rows}, {residual_width}] down_weight, "
            f"got {tuple(down_weight.shape)}"
        )
    if norm_gain.shape != (residual_width,):
        raise ValueError(
            f"tiled combine_down requires [{residual_width}] norm_gain, got {tuple(norm_gain.shape)}"
        )
    if combined.shape != state.shape or normalized.shape != state.shape:
        raise ValueError("tiled combine_down outputs must match state shape")
    if injection_logits.stride(1) != 1:
        raise ValueError("tiled combine_down requires row-contiguous injection logits")
    bn0 = 256 if lowrank >= 256 else (128 if lowrank >= 128 else 64)
    bm = 64
    red_bm = 8
    cn_grid = (triton.cdiv(tokens, bm) * 4, 1, 1)
    cn_options = {
        "EPS": float(eps),
        "H": hidden,
        "S": 4,
        "DOWN_ROWS": down_weight.shape[0],
        "OUT_ROWS": out_rows,
        "BN0": bn0,
        "FUSE_MLP": bool(fuse_mlp),
        "BM": bm,
        "BK": 64,
        "BK_P1": 128,
        "CHECK_M": tokens % bm != 0,
        "enable_fp_fusion": False,
    }
    partial = torch.empty((tokens, 4, out_rows), dtype=torch.float32, device=state.device)
    inj_out = torch.empty((tokens, 4), dtype=torch.bfloat16, device=state.device)
    shared_gate = torch.zeros((tokens, 1), dtype=state.dtype, device=state.device)
    warmup_triton(
        _combine_norm_down_tiled_split4.fn,
        (
            state,
            block_output,
            block_output,
            shared_gate,
            injection_logits,
            norm_gain,
            down_weight,
            combined,
            normalized,
            partial,
            tokens,
            injection_logits.stride(0),
            shared_gate.stride(0),
        ),
        cn_grid,
        num_warps=_TILED_DOWN_CONFIG.num_warps,
        num_stages=_TILED_DOWN_CONFIG.num_stages,
        **cn_options,
    )
    red_grid = (triton.cdiv(tokens, red_bm), 1, 1)
    red_options = {
        "OUT_ROWS": out_rows,
        "R": lowrank,
        "S": 4,
        "HAS_NEXT_INJ": bool(has_next_injection),
        "BM": red_bm,
    }
    warmup_triton(
        _reduce_down_partial_silu.fn,
        (partial, bottleneck, inj_out, tokens),
        red_grid,
        num_warps=_TILED_REDUCE_CONFIG.num_warps,
        num_stages=_TILED_REDUCE_CONFIG.num_stages,
        **red_options,
    )
    return cn_grid, cn_options, red_grid, red_options, out_rows, tokens


def launch_tiled_combine_down(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    spec: tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int],
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    cn_grid, cn_options, red_grid, red_options, out_rows, expected_tokens = spec
    hidden = cn_options.get("H", 2560)
    streams = cn_options.get("S", 4)
    lowrank = red_options.get("R", 320)
    if streams != 4 or hidden <= 0 or hidden % 512 != 0:
        raise ValueError(
            f"tiled combine_down requires S=4 and positive multiple-of-512 H, got S={streams}, H={hidden}"
        )
    if lowrank < 64 or lowrank % 64 != 0:
        raise ValueError(f"tiled combine_down requires multiple-of-64 R >= 64, got R={lowrank}")
    if out_rows not in (lowrank, lowrank + streams):
        raise ValueError(
            f"tiled combine_down requires out_rows in ({lowrank}, {lowrank + streams}), got {out_rows}"
        )
    residual_width = streams * hidden
    if state.shape != (expected_tokens, residual_width) or state.dtype != torch.bfloat16 or not state.is_contiguous():
        raise ValueError(
            f"tiled combine_down requires contiguous BF16 [{expected_tokens}, {residual_width}] state, "
            f"got {tuple(state.shape)} {state.dtype}"
        )
    if (
        block_output.shape != (expected_tokens, hidden)
        or block_output.dtype != torch.bfloat16
        or not block_output.is_contiguous()
    ):
        raise ValueError(
            f"tiled combine_down requires contiguous BF16 [{expected_tokens}, {hidden}] block_output, "
            f"got {tuple(block_output.shape)} {block_output.dtype}"
        )
    tokens = state.shape[0]
    if (
        injection_logits.ndim != 2
        or injection_logits.shape != (expected_tokens, streams)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
    ):
        raise ValueError(
            f"tiled combine_down requires row-contiguous BF16 [{expected_tokens}, {streams}] injection logits, "
            f"got {tuple(injection_logits.shape)} {injection_logits.dtype}"
        )
    if norm_gain.shape != (residual_width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(
            f"tiled combine_down requires contiguous FP32 [{residual_width}] norm_gain, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
        )
    expected_down_rows = cn_options.get("DOWN_ROWS", out_rows)
    if (
        down_weight.ndim != 2
        or tuple(down_weight.shape) != (expected_down_rows, residual_width)
        or down_weight.dtype != torch.bfloat16
        or not down_weight.is_contiguous()
    ):
        raise ValueError(
            f"tiled combine_down requires contiguous BF16 [{expected_down_rows}, {residual_width}] down_weight, "
            f"got {tuple(down_weight.shape)} {down_weight.dtype}"
        )
    if cn_options["FUSE_MLP"]:
        if shared_projected is None or shared_gate is None:
            raise ValueError("fused MLP tiled combine_down requires shared_projected and shared_gate")
        if (
            shared_projected.shape != block_output.shape
            or shared_projected.dtype != torch.bfloat16
            or not shared_projected.is_contiguous()
        ):
            raise ValueError(
                f"fused MLP tiled combine_down requires contiguous BF16 [{expected_tokens}, {hidden}] shared_projected"
            )
        if shared_gate.ndim != 2 or shared_gate.shape != (tokens, 1) or shared_gate.dtype != torch.bfloat16:
            raise ValueError("fused MLP tiled combine_down requires BF16 [tokens, 1] shared_gate")
    device = state.device
    combined = torch.empty_like(state)
    normalized = torch.empty_like(state)
    partial = torch.empty((tokens, streams, out_rows), dtype=torch.float32, device=device)
    bottleneck = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=device)
    next_injection = torch.empty((tokens, streams), dtype=torch.bfloat16, device=device) if out_rows > lowrank else None
    proj = block_output if shared_projected is None else shared_projected
    gate = injection_logits if shared_gate is None else shared_gate
    torch.library.wrap_triton(_combine_norm_down_tiled_split4)[cn_grid](
        state,
        block_output,
        proj,
        gate,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        normalized,
        partial,
        tokens,
        injection_logits.stride(0),
        gate.stride(0),
        **cn_options,
    )
    torch.library.wrap_triton(_reduce_down_partial_silu)[red_grid](
        partial,
        bottleneck,
        bottleneck if next_injection is None else next_injection,
        tokens,
        **red_options,
    )
    return combined, normalized, bottleneck, next_injection


# ---------------------------------------------------------------------------
# SM121 (GB10, 24 MiB L2) L2-Chunked Prefill HyperConnection Pipeline (mc=256)
#
# At M=4096, the full normalized tensor [4096, 8192] BF16 (64 MiB) overflows
# GB10's 24 MiB L2 cache, forcing 360 MB/HC (28.8 GB/chunk) of DRAM traffic.
# Chunking along M in mc=256 slices keeps normalized_s ([256, 8192] = 4 MiB)
# 100% L2-resident across combine_norm -> cuBLAS down -> scaled_silu -> gate
# (with EVICT_NORM=False), cutting 80-block HC prefill from 194.0 ms to
# 131.8 ms (-62.2 ms/chunk on T=1, -112 ms on Looped T=3) with 0.00000 max
# BF16 error vs b12x reference (zero precision shortcuts).
# ---------------------------------------------------------------------------

import os as _os

_L2CHUNK_MC = 256
_L2CHUNK_SILU_BM = 16
_L2CHUNK_SILU_CONFIG = triton.Config({}, num_warps=4, num_stages=1)


def _hc_prefill_fusion_enabled() -> bool:
    raw = _os.environ.get("FLARE_SM121_HC_L2CHUNK", "").strip().lower()
    return raw not in ("0", "false", "off", "no")


@triton.autotune(configs=[_L2CHUNK_SILU_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _silu_split_inj(
    PROJ,
    BOTTLENECK,
    INJ_OUT,
    ROWS,
    OUT_ROWS: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    HAS_NEXT_INJ: tl.constexpr,
    BM: tl.constexpr,
):
    """Apply exact BF16-rounded ScaledSiLU to ``PROJ[:, :R]`` and copy ``PROJ[:, R:R+4]``."""
    pid = tl.program_id(0)
    ms = pid * BM + tl.arange(0, BM)
    mm = ms < ROWS
    ms64 = ms.to(tl.int64)
    pbase = ms64[:, None] * OUT_ROWS

    full256: tl.constexpr = (R // 256) * 256
    for col0 in tl.static_range(0, full256, 256):
        c0 = col0 + tl.arange(0, 256)
        p0 = tl.load(PROJ + pbase + c0[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        s0 = (p0 * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
        tl.store(BOTTLENECK + ms64[:, None] * R + c0[None, :], (s0 * tl.sigmoid(s0)).to(tl.bfloat16), mask=mm[:, None])
    for col1 in tl.static_range(full256, R, 64):
        c1 = col1 + tl.arange(0, 64)
        p1 = tl.load(PROJ + pbase + c1[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        s1 = (p1 * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
        tl.store(BOTTLENECK + ms64[:, None] * R + c1[None, :], (s1 * tl.sigmoid(s1)).to(tl.bfloat16), mask=mm[:, None])
    if HAS_NEXT_INJ:
        j = tl.arange(0, 4)
        inj = tl.load(PROJ + pbase + (R + j)[None, :], mask=mm[:, None], other=0.0)
        tl.store(INJ_OUT + ms64[:, None] * 4 + j[None, :], inj, mask=mm[:, None])


@triton.autotune(configs=[_COMBINE_NORM_CONFIG], key=[])
@triton.jit
def _grouped_rmsnorm_512(
    STATE,
    GAIN,
    NORMALIZED,
    H: tl.constexpr,
    S: tl.constexpr,
    EPS: tl.constexpr,
    EVICT_RES: tl.constexpr,
):
    """Single-pass register-resident grouped RMSNorm matching ``_combine_norm_512``."""
    pid = tl.program_id(0)
    tok = (pid // S).to(tl.int64)
    stream = (pid % S).to(tl.int64)
    k = tl.arange(0, 512)
    s_base = tok * (S * H) + stream * H
    g_base = stream * H

    if H == 2048:
        if EVICT_RES:
            f0 = tl.load(STATE + s_base + k, eviction_policy="evict_first").to(tl.float32)
            f1 = tl.load(STATE + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)
            f2 = tl.load(STATE + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)
            f3 = tl.load(STATE + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)
        else:
            f0 = tl.load(STATE + s_base + k).to(tl.float32)
            f1 = tl.load(STATE + s_base + 512 + k).to(tl.float32)
            f2 = tl.load(STATE + s_base + 1024 + k).to(tl.float32)
            f3 = tl.load(STATE + s_base + 1536 + k).to(tl.float32)
        sq = tl.sum(tl.fma(f0, f0, tl.fma(f1, f1, tl.fma(f2, f2, f3 * f3))), axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))
        tl.store(NORMALIZED + s_base + k, (f0 * inv_rms * tl.load(GAIN + g_base + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 512 + k, (f1 * inv_rms * tl.load(GAIN + g_base + 512 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1024 + k, (f2 * inv_rms * tl.load(GAIN + g_base + 1024 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1536 + k, (f3 * inv_rms * tl.load(GAIN + g_base + 1536 + k).to(tl.float32)).to(tl.bfloat16))
    else:
        sq_vec = tl.zeros((512,), dtype=tl.float32)
        for off in tl.static_range(0, H, 512):
            f = tl.load(STATE + s_base + off + k).to(tl.float32)
            sq_vec = tl.fma(f, f, sq_vec)
        inv_rms = tl.rsqrt(tl.fma(tl.sum(sq_vec, axis=0), 1.0 / H, EPS))
        for off in tl.static_range(0, H, 512):
            f = tl.load(STATE + s_base + off + k).to(tl.float32)
            tl.store(NORMALIZED + s_base + off + k, (f * inv_rms * tl.load(GAIN + g_base + off + k).to(tl.float32)).to(tl.bfloat16))


def supports_l2chunk_combine_mix(
    tokens: int,
    following_tokens: int,
    following_lowrank: int,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    device: torch.device,
    *,
    hidden: int = 2048,
    streams: int = 4,
    has_next_injection: bool = True,
) -> bool:
    if not _hc_prefill_fusion_enabled():
        return False
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 1):
        return False
    min_down_rows = following_lowrank + (streams if has_next_injection else 0)
    return (
        tokens >= 1024
        and following_tokens == tokens
        and streams == 4
        and hidden > 0
        and hidden % 512 == 0
        and following_lowrank >= 64
        and following_lowrank % 64 == 0
        and following_lowrank <= 320
        and down_weight.ndim == 2
        and down_weight.dtype == torch.bfloat16
        and down_weight.is_contiguous()
        and down_weight.shape[1] == streams * hidden
        and down_weight.shape[0] >= min_down_rows
        and gate_weight.ndim == 2
        and gate_weight.dtype == torch.bfloat16
        and gate_weight.is_contiguous()
        and tuple(gate_weight.shape) == (streams * hidden, following_lowrank)
    )


def supports_l2chunk_mix(
    tokens: int,
    lowrank: int,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    device: torch.device,
    *,
    hidden: int = 2048,
    streams: int = 4,
    has_injection: bool = True,
) -> bool:
    return supports_l2chunk_combine_mix(
        tokens,
        tokens,
        lowrank,
        down_weight,
        gate_weight,
        device,
        hidden=hidden,
        streams=streams,
        has_next_injection=has_injection,
    )


def _run_l2chunk_body(
    state: torch.Tensor,
    block_output: torch.Tensor | None,
    injection_logits: torch.Tensor | None,
    shared_projected: torch.Tensor | None,
    shared_gate: torch.Tensor | None,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    norm_s: torch.Tensor,
    proj_s: torch.Tensor,
    bn_s: torch.Tensor,
    out_combined: torch.Tensor | None,
    out_mixed: torch.Tensor,
    out_injection: torch.Tensor | None,
    *,
    eps: float,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    do_combine: bool,
) -> None:
    from .hyperconnection_gate import _hc_gate_bptr_4acc

    tokens, residual_width = int(state.shape[0]), int(state.shape[1])
    streams = 4
    hidden = residual_width // streams
    out_rows = int(lowrank) + (streams if has_next_injection else 0)
    w_down_t = down_weight[:out_rows].t()

    inj_stride = int(injection_logits.stride(0)) if injection_logits is not None else 0

    for s in range(0, tokens, _L2CHUNK_MC):
        e = min(s + _L2CHUNK_MC, tokens)
        mc = e - s
        n_slice = norm_s[:mc]
        p_slice = proj_s[:mc]
        b_slice = bn_s[:mc]
        if do_combine:
            assert block_output is not None and injection_logits is not None and out_combined is not None
            proj_in = block_output[s:e] if shared_projected is None else shared_projected[s:e]
            gate_in = injection_logits[s:e] if shared_gate is None else shared_gate[s:e]
            _combine_norm_512[(mc * streams, 1, 1)](
                state[s:e],
                block_output[s:e],
                proj_in,
                gate_in,
                injection_logits[s:e],
                norm_gain,
                out_combined[s:e],
                n_slice,
                inj_stride,
                EPS=float(eps),
                H=hidden,
                S=streams,
                EVICT_RES=True,
                FUSE_MLP=bool(fuse_mlp),
                enable_fp_fusion=False,
            )
        else:
            _grouped_rmsnorm_512[(mc * streams, 1, 1)](
                state[s:e],
                norm_gain,
                n_slice,
                H=hidden,
                S=streams,
                EPS=float(eps),
                EVICT_RES=True,
            )
        torch.mm(n_slice, w_down_t, out=p_slice)
        inj_dst = b_slice if (not has_next_injection or out_injection is None) else out_injection[s:e]
        _silu_split_inj[(triton.cdiv(mc, _L2CHUNK_SILU_BM), 1, 1)](
            p_slice,
            b_slice,
            inj_dst,
            mc,
            OUT_ROWS=out_rows,
            R=int(lowrank),
            S=streams,
            HAS_NEXT_INJ=bool(has_next_injection),
            BM=_L2CHUNK_SILU_BM,
        )
        bm_gate, bh_gate, bk_gate = 64, 32, 32
        _hc_gate_bptr_4acc[(triton.cdiv(mc, bm_gate) * triton.cdiv(hidden, bh_gate), 1, 1)](
            b_slice,
            gate_weight,
            n_slice,
            out_mixed[s:e],
            mc,
            H=hidden,
            S=streams,
            R=int(lowrank),
            BM=bm_gate,
            BH=bh_gate,
            BK=bk_gate,
            CHECK_M=(mc % bm_gate != 0),
            EVICT_NORM=False,
        )


@torch.library.custom_op(
    "flare::hc_combine_mix_l2chunk",
    mutates_args=("norm_s", "proj_s", "bn_s", "out_combined", "out_mixed", "out_injection"),
)
def _hc_combine_mix_l2chunk_op(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    norm_s: torch.Tensor,
    proj_s: torch.Tensor,
    bn_s: torch.Tensor,
    out_combined: torch.Tensor,
    out_mixed: torch.Tensor,
    out_injection: torch.Tensor | None,
    shared_projected: torch.Tensor | None,
    shared_gate: torch.Tensor | None,
    eps: float,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
) -> None:
    _run_l2chunk_body(
        state,
        block_output,
        injection_logits,
        shared_projected,
        shared_gate,
        norm_gain,
        down_weight,
        gate_weight,
        norm_s,
        proj_s,
        bn_s,
        out_combined,
        out_mixed,
        out_injection,
        eps=float(eps),
        lowrank=int(lowrank),
        has_next_injection=bool(has_next_injection),
        fuse_mlp=bool(fuse_mlp),
        do_combine=True,
    )


@_hc_combine_mix_l2chunk_op.register_fake
def _fake_hc_combine_mix_l2chunk_op(
    state, block_output, injection_logits, norm_gain, down_weight, gate_weight,
    norm_s, proj_s, bn_s, out_combined, out_mixed, out_injection, shared_projected, shared_gate,
    eps, lowrank, has_next_injection, fuse_mlp,
) -> None:
    pass


@torch.library.custom_op(
    "flare::hc_mix_l2chunk",
    mutates_args=("norm_s", "proj_s", "bn_s", "out_mixed", "out_injection"),
)
def _hc_mix_l2chunk_op(
    state: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    norm_s: torch.Tensor,
    proj_s: torch.Tensor,
    bn_s: torch.Tensor,
    out_mixed: torch.Tensor,
    out_injection: torch.Tensor | None,
    eps: float,
    lowrank: int,
    has_injection: bool,
) -> None:
    _run_l2chunk_body(
        state,
        None,
        None,
        None,
        None,
        norm_gain,
        down_weight,
        gate_weight,
        norm_s,
        proj_s,
        bn_s,
        None,
        out_mixed,
        out_injection,
        eps=float(eps),
        lowrank=int(lowrank),
        has_next_injection=bool(has_injection),
        fuse_mlp=False,
        do_combine=False,
    )


@_hc_mix_l2chunk_op.register_fake
def _fake_hc_mix_l2chunk_op(
    state, norm_gain, down_weight, gate_weight, norm_s, proj_s, bn_s, out_mixed, out_injection,
    eps, lowrank, has_injection,
) -> None:
    pass


def warmup_l2chunk_combine_mix(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    *,
    eps: float,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool = False,
) -> dict:
    """Warm up all Triton kernels and cuBLAS handles for ``mc=256`` (and tail) outside CUDA graph capture."""
    tokens, residual_width = int(state.shape[0]), int(state.shape[1])
    hidden = int(block_output.shape[1])
    device = state.device
    out_rows = int(lowrank) + (4 if has_next_injection else 0)
    chunk_sizes = sorted({min(_L2CHUNK_MC, tokens)} | ({tokens % _L2CHUNK_MC} if (tokens % _L2CHUNK_MC) else set()))
    from .hyperconnection_gate import _BPTR_4ACC_CONFIG, _hc_gate_bptr_4acc

    for mc in chunk_sizes:
        n_tmp = torch.empty((mc, residual_width), dtype=torch.bfloat16, device=device)
        c_tmp = torch.empty((mc, residual_width), dtype=torch.bfloat16, device=device)
        p_tmp = torch.empty((mc, out_rows), dtype=torch.bfloat16, device=device)
        b_tmp = torch.empty((mc, int(lowrank)), dtype=torch.bfloat16, device=device)
        m_tmp = torch.empty((mc, hidden), dtype=torch.bfloat16, device=device)
        inj_tmp = torch.empty((mc, 4), dtype=torch.bfloat16, device=device)
        sg_tmp = torch.empty((mc, 1), dtype=torch.bfloat16, device=device)
        warmup_triton(
            _combine_norm_512.fn,
            (
                state[:mc], block_output[:mc], block_output[:mc],
                sg_tmp if fuse_mlp else injection_logits[:mc],
                injection_logits[:mc], norm_gain, c_tmp, n_tmp,
                int(injection_logits.stride(0)),
            ),
            (mc * 4, 1, 1),
            num_warps=_COMBINE_NORM_CONFIG.num_warps,
            num_stages=_COMBINE_NORM_CONFIG.num_stages,
            EPS=float(eps), H=hidden, S=4, EVICT_RES=True, FUSE_MLP=bool(fuse_mlp), enable_fp_fusion=False,
        )
        torch.mm(n_tmp, down_weight[:out_rows].t(), out=p_tmp)
        warmup_triton(
            _silu_split_inj.fn,
            (p_tmp, b_tmp, inj_tmp if has_next_injection else b_tmp, mc),
            (triton.cdiv(mc, _L2CHUNK_SILU_BM), 1, 1),
            num_warps=_L2CHUNK_SILU_CONFIG.num_warps,
            num_stages=_L2CHUNK_SILU_CONFIG.num_stages,
            OUT_ROWS=out_rows, R=int(lowrank), S=4, HAS_NEXT_INJ=bool(has_next_injection), BM=_L2CHUNK_SILU_BM,
        )
        warmup_triton(
            _hc_gate_bptr_4acc.fn,
            (b_tmp, gate_weight, n_tmp, m_tmp, mc),
            (triton.cdiv(mc, 64) * triton.cdiv(hidden, 32), 1, 1),
            num_warps=_BPTR_4ACC_CONFIG.num_warps,
            num_stages=_BPTR_4ACC_CONFIG.num_stages,
            H=hidden, S=4, R=int(lowrank), BM=64, BH=32, BK=32,
            CHECK_M=(mc % 64 != 0), EVICT_NORM=False,
        )
    return {
        "tokens": tokens,
        "hidden": hidden,
        "lowrank": int(lowrank),
        "eps": float(eps),
        "has_next_injection": bool(has_next_injection),
        "fuse_mlp": bool(fuse_mlp),
    }


def warmup_l2chunk_mix(
    state: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    *,
    eps: float,
    lowrank: int,
    has_injection: bool,
) -> dict:
    """Warm up all Triton kernels and cuBLAS handles for L2-chunked ``mix_runtime``."""
    tokens, residual_width = int(state.shape[0]), int(state.shape[1])
    hidden = residual_width // 4
    device = state.device
    out_rows = int(lowrank) + (4 if has_injection else 0)
    chunk_sizes = sorted({min(_L2CHUNK_MC, tokens)} | ({tokens % _L2CHUNK_MC} if (tokens % _L2CHUNK_MC) else set()))
    from .hyperconnection_gate import _BPTR_4ACC_CONFIG, _hc_gate_bptr_4acc

    for mc in chunk_sizes:
        n_tmp = torch.empty((mc, residual_width), dtype=torch.bfloat16, device=device)
        p_tmp = torch.empty((mc, out_rows), dtype=torch.bfloat16, device=device)
        b_tmp = torch.empty((mc, int(lowrank)), dtype=torch.bfloat16, device=device)
        m_tmp = torch.empty((mc, hidden), dtype=torch.bfloat16, device=device)
        inj_tmp = torch.empty((mc, 4), dtype=torch.bfloat16, device=device)
        warmup_triton(
            _grouped_rmsnorm_512.fn,
            (state[:mc], norm_gain, n_tmp),
            (mc * 4, 1, 1),
            num_warps=_COMBINE_NORM_CONFIG.num_warps,
            num_stages=_COMBINE_NORM_CONFIG.num_stages,
            H=hidden, S=4, EPS=float(eps), EVICT_RES=True,
        )
        torch.mm(n_tmp, down_weight[:out_rows].t(), out=p_tmp)
        warmup_triton(
            _silu_split_inj.fn,
            (p_tmp, b_tmp, inj_tmp if has_injection else b_tmp, mc),
            (triton.cdiv(mc, _L2CHUNK_SILU_BM), 1, 1),
            num_warps=_L2CHUNK_SILU_CONFIG.num_warps,
            num_stages=_L2CHUNK_SILU_CONFIG.num_stages,
            OUT_ROWS=out_rows, R=int(lowrank), S=4, HAS_NEXT_INJ=bool(has_injection), BM=_L2CHUNK_SILU_BM,
        )
        warmup_triton(
            _hc_gate_bptr_4acc.fn,
            (b_tmp, gate_weight, n_tmp, m_tmp, mc),
            (triton.cdiv(mc, 64) * triton.cdiv(hidden, 32), 1, 1),
            num_warps=_BPTR_4ACC_CONFIG.num_warps,
            num_stages=_BPTR_4ACC_CONFIG.num_stages,
            H=hidden, S=4, R=int(lowrank), BM=64, BH=32, BK=32,
            CHECK_M=(mc % 64 != 0), EVICT_NORM=False,
        )
    return {
        "tokens": tokens,
        "hidden": hidden,
        "lowrank": int(lowrank),
        "eps": float(eps),
        "has_injection": bool(has_injection),
    }


def launch_l2chunk_combine_mix(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    *,
    spec: dict,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    tokens, residual_width = int(state.shape[0]), int(state.shape[1])
    hidden = int(spec["hidden"])
    lowrank = int(spec["lowrank"])
    has_next_inj = bool(spec["has_next_injection"])
    out_rows = lowrank + (4 if has_next_inj else 0)
    chunk_m = min(_L2CHUNK_MC, tokens)
    device = state.device
    norm_s = torch.empty((chunk_m, residual_width), dtype=torch.bfloat16, device=device)
    proj_s = torch.empty((chunk_m, out_rows), dtype=torch.bfloat16, device=device)
    bn_s = torch.empty((chunk_m, lowrank), dtype=torch.bfloat16, device=device)
    combined = torch.empty_like(state)
    mixed = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    next_inj = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device) if has_next_inj else None
    _hc_combine_mix_l2chunk_op(
        state,
        block_output,
        injection_logits,
        norm_gain,
        down_weight,
        gate_weight,
        norm_s,
        proj_s,
        bn_s,
        combined,
        mixed,
        next_inj,
        shared_projected,
        shared_gate,
        float(spec["eps"]),
        lowrank,
        has_next_inj,
        bool(spec["fuse_mlp"]),
    )
    return combined, mixed, next_inj


def launch_l2chunk_mix(
    state: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    *,
    spec: dict,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    tokens, residual_width = int(state.shape[0]), int(state.shape[1])
    hidden = int(spec["hidden"])
    lowrank = int(spec["lowrank"])
    has_inj = bool(spec["has_injection"])
    out_rows = lowrank + (4 if has_inj else 0)
    chunk_m = min(_L2CHUNK_MC, tokens)
    device = state.device
    norm_s = torch.empty((chunk_m, residual_width), dtype=torch.bfloat16, device=device)
    proj_s = torch.empty((chunk_m, out_rows), dtype=torch.bfloat16, device=device)
    bn_s = torch.empty((chunk_m, lowrank), dtype=torch.bfloat16, device=device)
    mixed = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    inj = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device) if has_inj else None
    _hc_mix_l2chunk_op(
        state,
        norm_gain,
        down_weight,
        gate_weight,
        norm_s,
        proj_s,
        bn_s,
        mixed,
        inj,
        float(spec["eps"]),
        lowrank,
        has_inj,
    )
    return mixed, inj
