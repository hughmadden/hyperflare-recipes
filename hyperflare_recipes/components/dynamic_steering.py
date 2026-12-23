# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-address mutable 4-stream Sinkhorn mHC dynamic steering and directional ablation.

Executes at the post-layer 4-stream residual point (after layer ``L`` post-mix,
before layer ``L+1`` pre-norm or final norm after the last layer) in three
ordered stages:
1. Directional ablation (optional ``positive_only`` with BOS attention-sink
   guard ``CoordRMS > 10.0`` and per-stream ``beta`` + ``stream_mask``).
2. Plain additive steering.
3. Live per-stream CoordRMS-matched additive steering with BOS attention-sink
   guard ``CoordRMS > 10.0``.

When ``obs_steer_flags == [0, 0]`` (or no rule targets the layer/stream), the
kernel exits without touching the residual tensor, preserving 0-ULP parity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.overlay_spec import (
    ADD_MASK_PLAIN_BIT,
    ADD_MASK_RMS_BIT,
    BOS_SINK_MEAN_SQ_THRESHOLD,
    BOS_SINK_RMS_THRESHOLD,
    DYNAMIC_STEERING_BUFFER_NAMES,
    DYNAMIC_STEERING_RMS_EPS,
    DYNAMIC_STEERING_STREAMS,
    MAX_DYNAMIC_ABLATE,
    _DEFAULT_HIDDEN_SIZE,
    _DEFAULT_NUM_LAYERS,
    _check_nonbool_int,
    estimate_dynamic_steering_bytes,
)


@dataclass(frozen=True)
class DynamicSteeringBuffers:
    """Fixed-address mutable GPU buffers for 4-stream Sinkhorn mHC dynamic steering."""

    num_layers: int
    hidden_size: int
    obs_steer_flags: torch.Tensor
    obs_steer_ablate_dirs: torch.Tensor
    obs_steer_ablate_meta: torch.Tensor
    obs_steer_ablate_betas: torch.Tensor
    obs_steer_add_mask: torch.Tensor
    obs_steer_add_plain: torch.Tensor
    obs_steer_add_rms: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        num_layers: int = _DEFAULT_NUM_LAYERS,
        hidden_size: int = _DEFAULT_HIDDEN_SIZE,
        persistent: bool = False,
    ) -> DynamicSteeringBuffers:
        """Allocate zero-initialized fixed-address dynamic steering buffers."""
        layers = _check_nonbool_int(num_layers, "num_layers")
        hidden = _check_nonbool_int(hidden_size, "hidden_size")
        if layers < 1 or hidden < 1:
            raise ValueError("num_layers and hidden_size must be positive integers")
        dev = torch.device(device)
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return persistent_zeros(shape, dtype, dev)
        else:
            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return torch.zeros(shape, dtype=dtype, device=dev)

        return cls(
            num_layers=layers,
            hidden_size=hidden,
            obs_steer_flags=zeros((2,), torch.int32),
            obs_steer_ablate_dirs=zeros((MAX_DYNAMIC_ABLATE, hidden), torch.float32),
            obs_steer_ablate_meta=zeros((MAX_DYNAMIC_ABLATE, 4), torch.int32),
            obs_steer_ablate_betas=zeros((MAX_DYNAMIC_ABLATE, DYNAMIC_STEERING_STREAMS), torch.float32),
            obs_steer_add_mask=zeros((layers,), torch.int32),
            obs_steer_add_plain=zeros((layers, DYNAMIC_STEERING_STREAMS, hidden), torch.float32),
            obs_steer_add_rms=zeros((layers, DYNAMIC_STEERING_STREAMS, hidden), torch.float32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        """Return all named fixed-address device tensors for prepared-model registration."""
        return {
            "obs_steer_flags": self.obs_steer_flags,
            "obs_steer_ablate_dirs": self.obs_steer_ablate_dirs,
            "obs_steer_ablate_meta": self.obs_steer_ablate_meta,
            "obs_steer_ablate_betas": self.obs_steer_ablate_betas,
            "obs_steer_add_mask": self.obs_steer_add_mask,
            "obs_steer_add_plain": self.obs_steer_add_plain,
            "obs_steer_add_rms": self.obs_steer_add_rms,
        }

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.buffers().values())

    def clear(self) -> None:
        """Reset all steering and ablation state to inactive (0-ULP)."""
        self.obs_steer_flags.zero_()
        self.obs_steer_ablate_dirs.zero_()
        self.obs_steer_ablate_meta.zero_()
        self.obs_steer_ablate_betas.zero_()
        self.obs_steer_add_mask.zero_()
        self.obs_steer_add_plain.zero_()
        self.obs_steer_add_rms.zero_()


@triton.jit
def _dynamic_steering_4stream_kernel(
    FlagsPtr,
    SuppressPtr,
    AblateDirsPtr,
    AblateMetaPtr,
    AblateBetasPtr,
    AddMaskPtr,
    AddPlainPtr,
    AddRmsPtr,
    ResidualPtr,
    res_row_stride,
    res_stream_stride,
    layer_idx,
    HIDDEN: tl.constexpr,
    MAX_ABLATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SUPPRESS: tl.constexpr = False,
):
    if HAS_SUPPRESS:
        if tl.load(SuppressPtr).to(tl.int32) != 0:
            return
    num_ablate = tl.load(FlagsPtr).to(tl.int32)
    any_add = tl.load(FlagsPtr + 1).to(tl.int32)
    if num_ablate <= 0 and any_add == 0:
        return

    s = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    stream_bit = 1 << s.to(tl.int32)
    add_mask = tl.load(AddMaskPtr + layer_idx).to(tl.int32) if any_add != 0 else 0
    do_plain = (add_mask & 1) != 0
    do_rms = (add_mask & 2) != 0
    capped_ablate = tl.minimum(tl.maximum(num_ablate, 0), MAX_ABLATE)

    has_ablate_here = False
    for k in range(0, MAX_ABLATE):
        if k < capped_ablate:
            l_start = tl.load(AblateMetaPtr + k * 4).to(tl.int32)
            l_end = tl.load(AblateMetaPtr + k * 4 + 1).to(tl.int32)
            s_mask = tl.load(AblateMetaPtr + k * 4 + 2).to(tl.int32)
            beta = tl.load(AblateBetasPtr + k * 4 + s).to(tl.float32)
            if layer_idx >= l_start and layer_idx <= l_end and (s_mask & stream_bit) != 0 and beta != 0.0:
                has_ablate_here = True

    if not has_ablate_here and not do_plain and not do_rms:
        return

    row_base = ResidualPtr + m * res_row_stride + s * res_stream_stride

    # Stage 1: directional ablation (sequential across active entries).
    if has_ablate_here:
        for k in range(0, MAX_ABLATE):
            if k < capped_ablate:
                l_start = tl.load(AblateMetaPtr + k * 4).to(tl.int32)
                l_end = tl.load(AblateMetaPtr + k * 4 + 1).to(tl.int32)
                s_mask = tl.load(AblateMetaPtr + k * 4 + 2).to(tl.int32)
                pos_only = tl.load(AblateMetaPtr + k * 4 + 3).to(tl.int32) != 0
                beta = tl.load(AblateBetasPtr + k * 4 + s).to(tl.float32)
                if layer_idx >= l_start and layer_idx <= l_end and (s_mask & stream_bit) != 0 and beta != 0.0:
                    dir_base = AblateDirsPtr + tl.cast(k, tl.int64) * HIDDEN
                    dot = tl.full((), 0.0, tl.float32)
                    sq = tl.full((), 0.0, tl.float32)
                    for d0 in range(0, HIDDEN, BLOCK_D):
                        cols = d0 + tl.arange(0, BLOCK_D)
                        mask = cols < HIDDEN
                        hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
                        uv = tl.load(dir_base + cols, mask=mask, other=0.0).to(tl.float32)
                        dot += tl.sum(hv * uv, axis=0)
                        if pos_only:
                            sq += tl.sum(hv * hv, axis=0)
                    is_sink = pos_only and (sq > 100.0 * HIDDEN)
                    skip = is_sink or (pos_only and dot <= 0.0) or (dot == 0.0)
                    if not skip:
                        sc = -beta * dot
                        for d0 in range(0, HIDDEN, BLOCK_D):
                            cols = d0 + tl.arange(0, BLOCK_D)
                            mask = cols < HIDDEN
                            hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
                            uv = tl.load(dir_base + cols, mask=mask, other=0.0).to(tl.float32)
                            tl.store(
                                row_base + cols,
                                (hv + sc * uv).to(ResidualPtr.dtype.element_ty),
                                mask=mask,
                            )

    # Stage 2: plain additive steering.
    if do_plain:
        plain_base = AddPlainPtr + (tl.cast(layer_idx, tl.int64) * 4 + s) * HIDDEN
        for d0 in range(0, HIDDEN, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            dv = tl.load(plain_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(row_base + cols, (hv + dv).to(ResidualPtr.dtype.element_ty), mask=mask)

    # Stage 3: live per-stream CoordRMS-matched additive steering with BOS-sink guard.
    if do_rms:
        sq_rms = tl.full((), 0.0, tl.float32)
        for d0 in range(0, HIDDEN, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            sq_rms += tl.sum(hv * hv, axis=0)
        rms = tl.sqrt(sq_rms / HIDDEN + 1e-6)
        if rms <= 10.0:
            rms_base = AddRmsPtr + (tl.cast(layer_idx, tl.int64) * 4 + s) * HIDDEN
            for d0 in range(0, HIDDEN, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
                dv = tl.load(rms_base + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(row_base + cols, (hv + rms * dv).to(ResidualPtr.dtype.element_ty), mask=mask)


def _apply_dynamic_steering_cpu(
    residual: torch.Tensor,
    steering: DynamicSteeringBuffers,
    layer_idx: int,
    *,
    suppress_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    if suppress_flag is not None and int(suppress_flag[0].item()) != 0:
        return residual
    num_ablate = int(steering.obs_steer_flags[0].item())
    any_add = int(steering.obs_steer_flags[1].item())
    if num_ablate <= 0 and any_add == 0:
        return residual

    rows, _, hidden = residual.shape
    capped_ablate = min(max(num_ablate, 0), MAX_DYNAMIC_ABLATE)
    add_mask = int(steering.obs_steer_add_mask[layer_idx].item()) if any_add != 0 else 0
    do_plain = (add_mask & ADD_MASK_PLAIN_BIT) != 0
    do_rms = (add_mask & ADD_MASK_RMS_BIT) != 0

    ablate_ops: list[tuple[torch.Tensor, int, bool, torch.Tensor]] = []
    for k in range(capped_ablate):
        l_start, l_end, s_mask, pos_only = [int(v) for v in steering.obs_steer_ablate_meta[k].tolist()]
        if l_start <= layer_idx <= l_end and (s_mask & 0xF) != 0:
            ablate_ops.append((
                steering.obs_steer_ablate_dirs[k].float(),
                s_mask,
                pos_only != 0,
                steering.obs_steer_ablate_betas[k].float(),
            ))

    if not ablate_ops and not do_plain and not do_rms:
        return residual

    for m in range(rows):
        for s in range(DYNAMIC_STEERING_STREAMS):
            stream_bit = 1 << s
            stream_ablate = [
                (u, pos_only, float(betas[s].item()))
                for u, s_mask, pos_only, betas in ablate_ops
                if (s_mask & stream_bit) != 0 and float(betas[s].item()) != 0.0
            ]
            if not stream_ablate and not do_plain and not do_rms:
                continue
            row = residual[m, s]
            # Stage 1: directional ablation.
            for u, pos_only, beta in stream_ablate:
                h_f = row.float()
                dot = float(torch.dot(h_f, u).item())
                if pos_only:
                    tot_sq = float(torch.dot(h_f, h_f).item())
                    if tot_sq > BOS_SINK_MEAN_SQ_THRESHOLD * hidden or dot <= 0.0:
                        continue
                elif dot == 0.0:
                    continue
                row.copy_((h_f - (beta * dot) * u).to(row.dtype))

            # Stage 2: plain additive steering.
            if do_plain:
                h_f = row.float()
                delta = steering.obs_steer_add_plain[layer_idx, s].float()
                row.copy_((h_f + delta).to(row.dtype))

            # Stage 3: live per-stream CoordRMS-matched additive steering with BOS-sink guard.
            if do_rms:
                h_f = row.float()
                rms = math.sqrt(float(torch.dot(h_f, h_f).item()) / float(hidden) + DYNAMIC_STEERING_RMS_EPS)
                if rms <= BOS_SINK_RMS_THRESHOLD:
                    delta = steering.obs_steer_add_rms[layer_idx, s].float()
                    row.copy_((h_f + rms * delta).to(row.dtype))

    return residual


def apply_dynamic_steering(
    residual: torch.Tensor,
    steering: DynamicSteeringBuffers,
    *,
    layer_idx: int,
    suppress_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply in-place dynamic directional ablation and 4-stream steering at layer ``layer_idx``.

    When ``suppress_flag`` is provided (a 1-element ``int32`` device tensor, such as
    the observatory ``suppress_steering`` control word on scored-prefill graphs) and
    its value is non-zero, steering is bypassed without touching ``obs_steer_flags``.
    """
    idx = _check_nonbool_int(layer_idx, "layer_idx")
    if not (0 <= idx < steering.num_layers):
        raise ValueError(f"layer_idx {idx} out of range 0..{steering.num_layers - 1}")
    if (
        residual.ndim != 3
        or residual.shape[1] != DYNAMIC_STEERING_STREAMS
        or residual.shape[2] != steering.hidden_size
    ):
        raise ValueError(
            f"apply_dynamic_steering expects residual [M, 4, {steering.hidden_size}], "
            f"got {tuple(residual.shape)}"
        )
    if residual.stride(2) != 1:
        raise ValueError("apply_dynamic_steering requires unit inner stride on residual")
    if residual.device != steering.obs_steer_flags.device:
        raise ValueError("residual and steering buffers must reside on the same device")
    if suppress_flag is not None:
        if suppress_flag.ndim != 1 or suppress_flag.numel() < 1 or suppress_flag.dtype != torch.int32:
            raise ValueError(
                f"suppress_flag must be int32[>=1], got {suppress_flag.dtype}{tuple(suppress_flag.shape)}"
            )
        if suppress_flag.device != residual.device:
            raise ValueError("suppress_flag must reside on the same device as residual")
    rows = residual.shape[0]
    if rows == 0:
        return residual
    if residual.device.type != "cuda":
        return _apply_dynamic_steering_cpu(residual, steering, idx, suppress_flag=suppress_flag)

    block_d = min(1024, triton.next_power_of_2(steering.hidden_size))
    num_warps = 8 if block_d >= 1024 else 4
    has_suppress = suppress_flag is not None
    suppress_ptr = suppress_flag if has_suppress else steering.obs_steer_flags
    torch.library.wrap_triton(_dynamic_steering_4stream_kernel)[(DYNAMIC_STEERING_STREAMS, rows)](
        steering.obs_steer_flags,
        suppress_ptr,
        steering.obs_steer_ablate_dirs,
        steering.obs_steer_ablate_meta,
        steering.obs_steer_ablate_betas,
        steering.obs_steer_add_mask,
        steering.obs_steer_add_plain,
        steering.obs_steer_add_rms,
        residual,
        residual.stride(0),
        residual.stride(1),
        idx,
        HIDDEN=steering.hidden_size,
        MAX_ABLATE=MAX_DYNAMIC_ABLATE,
        BLOCK_D=block_d,
        HAS_SUPPRESS=has_suppress,
        num_warps=num_warps,
    )
    return residual
