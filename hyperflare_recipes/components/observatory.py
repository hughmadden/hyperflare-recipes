# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-address observatory probe, patch, live tap, and residual-to-logit kernels.

All buffers are allocated once per rank and registered in the prepared model's
named buffer table when ``--observatory`` is enabled. Every Triton kernel exits
immediately on a single device control word when disabled, performing zero
memory writes and preserving 0-ULP parity with standard inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.overlay_spec import (
    DYNAMIC_STEERING_RMS_EPS,
    DYNAMIC_STEERING_STREAMS,
    OBS_HIDDEN_DIM,
    OBS_LIVE_TAP_INDEX_BY_LAYER,
    OBS_LIVE_TAP_LAYERS,
    OBS_NUM_LAYERS,
    OBS_NUM_LIVE_TAPS,
    OBS_PATCH_MODE_ADDITIVE,
    OBS_PATCH_MODE_DIRECTIONAL_ABLATE,
    OBS_PATCH_MODE_RMS_MATCHED,
    OBS_PROBE_MAX_TOKENS,
    OBS_VOCAB_SIZE,
    OBSERVATORY_BUFFER_NAMES,
    _check_nonbool_int,
    estimate_observatory_bytes,
)


@dataclass(frozen=True)
class ObservatoryBuffers:
    """Fixed-address mutable GPU buffers for observatory probes, patches, taps, and logit projection."""

    request_capacity: int
    num_layers: int
    hidden_size: int
    vocab_size: int
    probe_max_tokens: int
    obs_tap_enable: torch.Tensor
    obs_tap_written_seq: torch.Tensor
    obs_tap_buf: torch.Tensor
    obs_probe_enable: torch.Tensor
    obs_probe_pos_start: torch.Tensor
    obs_probe_layer_mask: torch.Tensor
    obs_probe_capture_final: torch.Tensor
    obs_probe_layers: torch.Tensor
    obs_probe_final: torch.Tensor
    obs_patch_enable: torch.Tensor
    obs_patch_meta: torch.Tensor
    obs_patch_params: torch.Tensor
    obs_patch_vec: torch.Tensor
    obs_proj_enable: torch.Tensor
    obs_proj_in: torch.Tensor
    obs_proj_logits: torch.Tensor

    @classmethod
    def allocate(
        cls,
        request_capacity: int,
        device: torch.device | str,
        *,
        num_layers: int = OBS_NUM_LAYERS,
        hidden_size: int = OBS_HIDDEN_DIM,
        vocab_size: int = OBS_VOCAB_SIZE,
        probe_max_tokens: int = OBS_PROBE_MAX_TOKENS,
        persistent: bool = False,
    ) -> ObservatoryBuffers:
        """Allocate zero-initialized fixed-address observatory buffers."""
        req_cap = _check_nonbool_int(request_capacity, "request_capacity")
        layers = _check_nonbool_int(num_layers, "num_layers")
        hidden = _check_nonbool_int(hidden_size, "hidden_size")
        vocab = _check_nonbool_int(vocab_size, "vocab_size")
        max_toks = _check_nonbool_int(probe_max_tokens, "probe_max_tokens")
        if req_cap < 1 or layers < 1 or hidden < 1 or vocab < 1 or max_toks < 1:
            raise ValueError("observatory geometry parameters must all be positive integers")
        dev = torch.device(device)
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return persistent_zeros(shape, dtype, dev)
        else:
            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return torch.zeros(shape, dtype=dtype, device=dev)

        return cls(
            request_capacity=req_cap,
            num_layers=layers,
            hidden_size=hidden,
            vocab_size=vocab,
            probe_max_tokens=max_toks,
            obs_tap_enable=zeros((1,), torch.int32),
            obs_tap_written_seq=zeros((1,), torch.int64),
            obs_tap_buf=zeros((req_cap, OBS_NUM_LIVE_TAPS, hidden), torch.bfloat16),
            obs_probe_enable=zeros((1,), torch.int32),
            obs_probe_pos_start=zeros((1,), torch.int32),
            obs_probe_layer_mask=zeros((layers,), torch.int32),
            obs_probe_capture_final=zeros((1,), torch.int32),
            obs_probe_layers=zeros((layers, max_toks, hidden), torch.bfloat16),
            obs_probe_final=zeros((max_toks, hidden), torch.bfloat16),
            obs_patch_enable=zeros((1,), torch.int32),
            obs_patch_meta=zeros((5,), torch.int32),
            obs_patch_params=zeros((2,), torch.float32),
            obs_patch_vec=zeros((hidden,), torch.float32),
            obs_proj_enable=zeros((1,), torch.int32),
            obs_proj_in=zeros((req_cap, hidden), torch.float32),
            obs_proj_logits=zeros((req_cap, vocab), torch.float32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        """Return all 16 named fixed-address device tensors for prepared-model registration."""
        return {
            "obs_tap_enable": self.obs_tap_enable,
            "obs_tap_written_seq": self.obs_tap_written_seq,
            "obs_tap_buf": self.obs_tap_buf,
            "obs_probe_enable": self.obs_probe_enable,
            "obs_probe_pos_start": self.obs_probe_pos_start,
            "obs_probe_layer_mask": self.obs_probe_layer_mask,
            "obs_probe_capture_final": self.obs_probe_capture_final,
            "obs_probe_layers": self.obs_probe_layers,
            "obs_probe_final": self.obs_probe_final,
            "obs_patch_enable": self.obs_patch_enable,
            "obs_patch_meta": self.obs_patch_meta,
            "obs_patch_params": self.obs_patch_params,
            "obs_patch_vec": self.obs_patch_vec,
            "obs_proj_enable": self.obs_proj_enable,
            "obs_proj_in": self.obs_proj_in,
            "obs_proj_logits": self.obs_proj_logits,
        }

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.buffers().values())

    @staticmethod
    def live_tap_index(layer_idx: int) -> int | None:
        """Return the live tap slot index (0..6) for ``layer_idx``, or ``None`` if untapped."""
        return OBS_LIVE_TAP_INDEX_BY_LAYER.get(layer_idx)

    @property
    def suppress_steering_flag(self) -> torch.Tensor:
        """1-element ``int32`` view of ``obs_patch_meta[4]`` (``suppress_steering``)."""
        return self.obs_patch_meta[4:5]

    def clear(self) -> None:
        """Reset all observatory control flags and buffers to inactive zero state."""
        for tensor in self.buffers().values():
            tensor.zero_()


def select_live_tap_indices(
    metadata,
    *,
    mode: str,
    request_capacity: int,
) -> tuple[torch.Tensor, int]:
    """Return ``(token_indices, num_rows)`` for live 8-depth tap capture.

    Speculative verification rounds (``mode == "verify"``) index the guaranteed-accepted
    root token per batch row via ``metadata.query_start_loc[:num_rows]``. Decode,
    terminal prefill, and scored prefill index ``metadata.sample_indices[:num_rows]``.
    """
    req_cap = _check_nonbool_int(request_capacity, "request_capacity")
    if req_cap < 1:
        raise ValueError("request_capacity must be positive")
    starts_rows = int(metadata.starts.numel())
    source = metadata.query_start_loc if mode == "verify" else metadata.sample_indices
    num_rows = min(starts_rows, int(source.numel()), req_cap)
    return source[:num_rows], num_rows


# ---------------------------------------------------------------------------
# Triton kernels (CUDA-graph-capturable, 1-word device fast gates)
# ---------------------------------------------------------------------------


@triton.jit
def _obs_patch_4stream_kernel(
    PatchEnablePtr,
    PatchMetaPtr,
    PatchParamsPtr,
    PatchVecPtr,
    PositionsPtr,
    ResidualPtr,
    res_row_stride,
    res_stream_stride,
    layer_idx,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    if tl.load(PatchEnablePtr).to(tl.int32) == 0:
        return
    l_start = tl.load(PatchMetaPtr).to(tl.int32)
    l_end = tl.load(PatchMetaPtr + 1).to(tl.int32)
    mode = tl.load(PatchMetaPtr + 3).to(tl.int32)
    if layer_idx < l_start or layer_idx > l_end or (mode != 1 and mode != 2 and mode != 3):
        return

    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(PositionsPtr + t).to(tl.int64)
    tok_pos = tl.load(PatchMetaPtr + 2).to(tl.int64)
    if pos < 0 or pos != tok_pos:
        return

    scale = tl.load(PatchParamsPtr).to(tl.float32)
    blend = tl.load(PatchParamsPtr + 1).to(tl.float32)
    tok_base = ResidualPtr + t * res_row_stride

    if mode == 1:
        for s in tl.static_range(4):
            s_base = tok_base + s * res_stream_stride
            for d0 in range(0, HIDDEN, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                hv = tl.load(s_base + cols, mask=mask, other=0.0).to(tl.float32)
                vv = tl.load(PatchVecPtr + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(s_base + cols, (hv + scale * vv).to(ResidualPtr.dtype.element_ty), mask=mask)
    elif mode == 2:
        keep = 1.0 - blend
        for s in tl.static_range(4):
            s_base = tok_base + s * res_stream_stride
            sq = tl.full((), 0.0, tl.float32)
            for d0 in range(0, HIDDEN, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                hv = tl.load(s_base + cols, mask=mask, other=0.0).to(tl.float32)
                sq += tl.sum(hv * hv, axis=0)
            rms = tl.sqrt(sq / float(HIDDEN) + 1e-6)
            gain = rms * scale
            for d0 in range(0, HIDDEN, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                hv = tl.load(s_base + cols, mask=mask, other=0.0).to(tl.float32)
                vv = tl.load(PatchVecPtr + cols, mask=mask, other=0.0).to(tl.float32)
                out_v = keep * hv + blend * (vv * gain)
                tl.store(s_base + cols, out_v.to(ResidualPtr.dtype.element_ty), mask=mask)
    else:
        dot = tl.full((), 0.0, tl.float32)
        for d0 in range(0, HIDDEN, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            r0 = tl.load(tok_base + 0 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
            r1 = tl.load(tok_base + 1 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
            r2 = tl.load(tok_base + 2 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
            r3 = tl.load(tok_base + 3 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
            mean_v = 0.25 * ((r0 + r1) + (r2 + r3))
            vv = tl.load(PatchVecPtr + cols, mask=mask, other=0.0).to(tl.float32)
            dot += tl.sum(mean_v * vv, axis=0)
        if dot > 0.0:
            sc = -(scale * dot)
            for s in tl.static_range(4):
                s_base = tok_base + s * res_stream_stride
                for d0 in range(0, HIDDEN, BLOCK_D):
                    cols = d0 + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    hv = tl.load(s_base + cols, mask=mask, other=0.0).to(tl.float32)
                    vv = tl.load(PatchVecPtr + cols, mask=mask, other=0.0).to(tl.float32)
                    tl.store(s_base + cols, (hv + sc * vv).to(ResidualPtr.dtype.element_ty), mask=mask)


@triton.jit
def _obs_probe_layer_kernel(
    ProbeEnablePtr,
    PosStartPtr,
    LayerMaskPtr,
    PositionsPtr,
    ResidualPtr,
    OutLayersPtr,
    res_row_stride,
    res_stream_stride,
    layer_idx,
    MAX_TOKENS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    if tl.load(ProbeEnablePtr).to(tl.int32) == 0:
        return
    if tl.load(LayerMaskPtr + layer_idx).to(tl.int32) == 0:
        return
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(PositionsPtr + t).to(tl.int64)
    pos_start = tl.load(PosStartPtr).to(tl.int64)
    rel = pos - pos_start
    if pos < 0 or rel < 0 or rel >= MAX_TOKENS:
        return
    tok_base = ResidualPtr + t * res_row_stride
    out_base = OutLayersPtr + (tl.cast(layer_idx, tl.int64) * MAX_TOKENS + rel) * HIDDEN
    for d0 in range(0, HIDDEN, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        r0 = tl.load(tok_base + 0 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(tok_base + 1 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(tok_base + 2 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(tok_base + 3 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        mean_bf16 = (0.25 * ((r0 + r1) + (r2 + r3))).to(tl.bfloat16)
        tl.store(out_base + cols, mean_bf16, mask=mask)


@triton.jit
def _obs_probe_final_kernel(
    ProbeEnablePtr,
    PosStartPtr,
    CaptureFinalPtr,
    PositionsPtr,
    ResidualPtr,
    PreMixPtr,
    OutFinalPtr,
    res_row_stride,
    res_stream_stride,
    mix_row_stride,
    MAX_TOKENS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    if tl.load(ProbeEnablePtr).to(tl.int32) == 0:
        return
    if tl.load(CaptureFinalPtr).to(tl.int32) == 0:
        return
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(PositionsPtr + t).to(tl.int64)
    pos_start = tl.load(PosStartPtr).to(tl.int64)
    rel = pos - pos_start
    if pos < 0 or rel < 0 or rel >= MAX_TOKENS:
        return
    mix_base = PreMixPtr + t * mix_row_stride
    m0 = tl.load(mix_base + 0).to(tl.float32)
    m1 = tl.load(mix_base + 1).to(tl.float32)
    m2 = tl.load(mix_base + 2).to(tl.float32)
    m3 = tl.load(mix_base + 3).to(tl.float32)
    tok_base = ResidualPtr + t * res_row_stride
    out_base = OutFinalPtr + rel * HIDDEN
    for d0 in range(0, HIDDEN, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        r0 = tl.load(tok_base + 0 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(tok_base + 1 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(tok_base + 2 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(tok_base + 3 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        collapsed = ((r0 * m0 + r1 * m1) + (r2 * m2 + r3 * m3)).to(tl.bfloat16)
        tl.store(out_base + cols, collapsed, mask=mask)


@triton.jit
def _obs_live_tap_layer_kernel(
    TapEnablePtr,
    IndicesPtr,
    ResidualPtr,
    TapBufPtr,
    res_row_stride,
    res_stream_stride,
    tap_idx,
    TOKEN_OFFSET: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    NUM_TAPS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    if tl.load(TapEnablePtr).to(tl.int32) == 0:
        return
    r = tl.program_id(0).to(tl.int64)
    src = tl.load(IndicesPtr + r).to(tl.int64) - TOKEN_OFFSET
    if src < 0 or src >= NUM_TOKENS:
        return
    tok_base = ResidualPtr + src * res_row_stride
    out_base = TapBufPtr + (r * NUM_TAPS + tl.cast(tap_idx, tl.int64)) * HIDDEN
    for d0 in range(0, HIDDEN, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        r0 = tl.load(tok_base + 0 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(tok_base + 1 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(tok_base + 2 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(tok_base + 3 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        mean_bf16 = (0.25 * ((r0 + r1) + (r2 + r3))).to(tl.bfloat16)
        tl.store(out_base + cols, mean_bf16, mask=mask)


@triton.jit
def _obs_live_tap_final_kernel(
    TapEnablePtr,
    IndicesPtr,
    ResidualPtr,
    PreMixPtr,
    SequencePtr,
    WrittenSeqPtr,
    TapBufPtr,
    res_row_stride,
    res_stream_stride,
    mix_row_stride,
    NUM_TOKENS: tl.constexpr,
    NUM_TAPS: tl.constexpr,
    FINAL_TAP_IDX: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    if tl.load(TapEnablePtr).to(tl.int32) == 0:
        return
    r = tl.program_id(0).to(tl.int64)
    if r == 0:
        tl.store(WrittenSeqPtr, tl.load(SequencePtr).to(tl.int64))
    src = tl.load(IndicesPtr + r).to(tl.int64)
    if src < 0 or src >= NUM_TOKENS:
        return
    mix_base = PreMixPtr + src * mix_row_stride
    m0 = tl.load(mix_base + 0).to(tl.float32)
    m1 = tl.load(mix_base + 1).to(tl.float32)
    m2 = tl.load(mix_base + 2).to(tl.float32)
    m3 = tl.load(mix_base + 3).to(tl.float32)
    tok_base = ResidualPtr + src * res_row_stride
    out_base = TapBufPtr + (r * NUM_TAPS + FINAL_TAP_IDX) * HIDDEN
    for d0 in range(0, HIDDEN, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        r0 = tl.load(tok_base + 0 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(tok_base + 1 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(tok_base + 2 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(tok_base + 3 * res_stream_stride + cols, mask=mask, other=0.0).to(tl.float32)
        collapsed = ((r0 * m0 + r1 * m1) + (r2 * m2 + r3 * m3)).to(tl.bfloat16)
        tl.store(out_base + cols, collapsed, mask=mask)


@triton.jit
def _obs_proj_override_hidden_kernel(
    EnablePtr,
    ProjInPtr,
    NormWeightPtr,
    HiddenPtr,
    proj_row_stride,
    hidden_row_stride,
    EPS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    if tl.load(EnablePtr).to(tl.int32) == 0:
        return
    r = tl.program_id(0).to(tl.int64)
    in_base = ProjInPtr + r * proj_row_stride
    out_base = HiddenPtr + r * hidden_row_stride
    sq = tl.full((), 0.0, tl.float32)
    for d0 in range(0, HIDDEN, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        xv = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
        sq += tl.sum(xv * xv, axis=0)
    inv = tl.rsqrt(sq / float(HIDDEN) + EPS)
    for d0 in range(0, HIDDEN, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        xv = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(NormWeightPtr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_base + cols, (xv * inv * wv).to(HiddenPtr.dtype.element_ty), mask=mask)


@triton.jit
def _obs_proj_capture_logits_kernel(
    EnablePtr,
    LogitsPtr,
    OutPtr,
    logits_row_stride,
    out_row_stride,
    VOCAB: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    if tl.load(EnablePtr).to(tl.int32) == 0:
        return
    r = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    cols = blk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = cols < VOCAB
    vals = tl.load(LogitsPtr + r * logits_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(OutPtr + r * out_row_stride + cols, vals, mask=mask)


# ---------------------------------------------------------------------------
# Validation helpers and public Python entrypoints (CUDA Triton + CPU fallback)
# ---------------------------------------------------------------------------


def _validate_4stream_residual(residual: torch.Tensor, hidden_size: int, device: torch.device, op_name: str) -> int:
    if (
        residual.ndim != 3
        or residual.shape[1] != DYNAMIC_STEERING_STREAMS
        or residual.shape[2] != hidden_size
    ):
        raise ValueError(
            f"{op_name} expects residual [T, 4, {hidden_size}], got {tuple(residual.shape)}"
        )
    if residual.stride(2) != 1:
        raise ValueError(f"{op_name} requires unit inner stride on residual")
    if residual.device != device:
        raise ValueError(f"{op_name} residual and observatory buffers must reside on the same device")
    return int(residual.shape[0])


def _validate_positions(positions: torch.Tensor, rows: int, device: torch.device, op_name: str) -> None:
    if positions.ndim != 1 or positions.shape[0] != rows or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"{op_name} expects positions int32/int64[{rows}], got {positions.dtype}{tuple(positions.shape)}"
        )
    if positions.stride(0) != 1:
        raise ValueError(f"{op_name} requires contiguous 1D positions")
    if positions.device != device:
        raise ValueError(f"{op_name} positions must reside on the same device as residual")


def _validate_pre_mix(pre_mix: torch.Tensor, rows: int, device: torch.device, op_name: str) -> None:
    if pre_mix.ndim != 2 or pre_mix.shape != (rows, DYNAMIC_STEERING_STREAMS):
        raise ValueError(
            f"{op_name} expects pre_mix [{rows}, 4], got {tuple(pre_mix.shape)}"
        )
    if pre_mix.stride(1) != 1:
        raise ValueError(f"{op_name} requires unit inner stride on pre_mix")
    if pre_mix.device != device:
        raise ValueError(f"{op_name} pre_mix must reside on the same device as residual")


def apply_obs_patch(
    residual: torch.Tensor,
    positions: torch.Tensor,
    layer_idx: int,
    obs: ObservatoryBuffers,
) -> torch.Tensor:
    """Apply single-token observatory residual patching on ``ScoredPrefill`` graphs."""
    idx = _check_nonbool_int(layer_idx, "layer_idx")
    if not (0 <= idx < obs.num_layers):
        raise ValueError(f"layer_idx {idx} out of range 0..{obs.num_layers - 1}")
    rows = _validate_4stream_residual(residual, obs.hidden_size, obs.obs_patch_enable.device, "apply_obs_patch")
    _validate_positions(positions, rows, residual.device, "apply_obs_patch")
    if rows == 0:
        return residual
    if residual.device.type != "cuda":
        if int(obs.obs_patch_enable[0].item()) == 0:
            return residual
        l_start, l_end, tok_pos, mode, _ = [int(v) for v in obs.obs_patch_meta.tolist()]
        if not (l_start <= idx <= l_end) or mode not in (
            OBS_PATCH_MODE_ADDITIVE,
            OBS_PATCH_MODE_RMS_MATCHED,
            OBS_PATCH_MODE_DIRECTIONAL_ABLATE,
        ):
            return residual
        scale = float(obs.obs_patch_params[0].item())
        blend = float(obs.obs_patch_params[1].item())
        vec = obs.obs_patch_vec.float()
        for t in range(rows):
            pos = int(positions[t].item())
            if pos < 0 or pos != tok_pos:
                continue
            if mode == OBS_PATCH_MODE_ADDITIVE:
                for s in range(DYNAMIC_STEERING_STREAMS):
                    h = residual[t, s].float()
                    residual[t, s].copy_((h + scale * vec).to(residual.dtype))
            elif mode == OBS_PATCH_MODE_RMS_MATCHED:
                keep = 1.0 - blend
                for s in range(DYNAMIC_STEERING_STREAMS):
                    h = residual[t, s].float()
                    rms = math.sqrt(float(torch.dot(h, h).item()) / float(obs.hidden_size) + DYNAMIC_STEERING_RMS_EPS)
                    gain = rms * scale
                    residual[t, s].copy_((keep * h + blend * (vec * gain)).to(residual.dtype))
            else:
                r0 = residual[t, 0].float()
                r1 = residual[t, 1].float()
                r2 = residual[t, 2].float()
                r3 = residual[t, 3].float()
                mean_v = 0.25 * ((r0 + r1) + (r2 + r3))
                dot = float(torch.dot(mean_v, vec).item())
                if dot > 0.0:
                    delta = (scale * dot) * vec
                    for s in range(DYNAMIC_STEERING_STREAMS):
                        h = residual[t, s].float()
                        residual[t, s].copy_((h - delta).to(residual.dtype))
        return residual

    block_d = min(1024, triton.next_power_of_2(obs.hidden_size))
    num_warps = 8 if block_d >= 1024 else 4
    torch.library.wrap_triton(_obs_patch_4stream_kernel)[(rows,)](
        obs.obs_patch_enable,
        obs.obs_patch_meta,
        obs.obs_patch_params,
        obs.obs_patch_vec,
        positions,
        residual,
        residual.stride(0),
        residual.stride(1),
        idx,
        HIDDEN=obs.hidden_size,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return residual


def capture_obs_probe_layer(
    residual: torch.Tensor,
    positions: torch.Tensor,
    layer_idx: int,
    obs: ObservatoryBuffers,
) -> None:
    """Capture mean-4-stream BF16 layer residuals into ``obs_probe_layers`` on ``ScoredPrefill``."""
    idx = _check_nonbool_int(layer_idx, "layer_idx")
    if not (0 <= idx < obs.num_layers):
        raise ValueError(f"layer_idx {idx} out of range 0..{obs.num_layers - 1}")
    rows = _validate_4stream_residual(residual, obs.hidden_size, obs.obs_probe_enable.device, "capture_obs_probe_layer")
    _validate_positions(positions, rows, residual.device, "capture_obs_probe_layer")
    if rows == 0:
        return
    if residual.device.type != "cuda":
        if int(obs.obs_probe_enable[0].item()) == 0 or int(obs.obs_probe_layer_mask[idx].item()) == 0:
            return
        pos_start = int(obs.obs_probe_pos_start[0].item())
        for t in range(rows):
            pos = int(positions[t].item())
            rel = pos - pos_start
            if pos < 0 or rel < 0 or rel >= obs.probe_max_tokens:
                continue
            r0 = residual[t, 0].float()
            r1 = residual[t, 1].float()
            r2 = residual[t, 2].float()
            r3 = residual[t, 3].float()
            obs.obs_probe_layers[idx, rel].copy_((0.25 * ((r0 + r1) + (r2 + r3))).to(torch.bfloat16))
        return

    block_d = min(1024, triton.next_power_of_2(obs.hidden_size))
    num_warps = 8 if block_d >= 1024 else 4
    torch.library.wrap_triton(_obs_probe_layer_kernel)[(rows,)](
        obs.obs_probe_enable,
        obs.obs_probe_pos_start,
        obs.obs_probe_layer_mask,
        positions,
        residual,
        obs.obs_probe_layers,
        residual.stride(0),
        residual.stride(1),
        idx,
        MAX_TOKENS=obs.probe_max_tokens,
        HIDDEN=obs.hidden_size,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )


def capture_obs_probe_final(
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    positions: torch.Tensor,
    obs: ObservatoryBuffers,
) -> None:
    """Capture learned pre-norm ``final_mix`` BF16 residuals into ``obs_probe_final`` on ``ScoredPrefill``."""
    rows = _validate_4stream_residual(residual, obs.hidden_size, obs.obs_probe_enable.device, "capture_obs_probe_final")
    _validate_pre_mix(pre_mix, rows, residual.device, "capture_obs_probe_final")
    _validate_positions(positions, rows, residual.device, "capture_obs_probe_final")
    if rows == 0:
        return
    if residual.device.type != "cuda":
        if int(obs.obs_probe_enable[0].item()) == 0 or int(obs.obs_probe_capture_final[0].item()) == 0:
            return
        pos_start = int(obs.obs_probe_pos_start[0].item())
        for t in range(rows):
            pos = int(positions[t].item())
            rel = pos - pos_start
            if pos < 0 or rel < 0 or rel >= obs.probe_max_tokens:
                continue
            m0, m1, m2, m3 = [float(v) for v in pre_mix[t].float().tolist()]
            r0 = residual[t, 0].float()
            r1 = residual[t, 1].float()
            r2 = residual[t, 2].float()
            r3 = residual[t, 3].float()
            collapsed = ((r0 * m0 + r1 * m1) + (r2 * m2 + r3 * m3)).to(torch.bfloat16)
            obs.obs_probe_final[rel].copy_(collapsed)
        return

    block_d = min(1024, triton.next_power_of_2(obs.hidden_size))
    num_warps = 8 if block_d >= 1024 else 4
    torch.library.wrap_triton(_obs_probe_final_kernel)[(rows,)](
        obs.obs_probe_enable,
        obs.obs_probe_pos_start,
        obs.obs_probe_capture_final,
        positions,
        residual,
        pre_mix,
        obs.obs_probe_final,
        residual.stride(0),
        residual.stride(1),
        pre_mix.stride(0),
        MAX_TOKENS=obs.probe_max_tokens,
        HIDDEN=obs.hidden_size,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )


def capture_obs_live_tap_layer(
    residual: torch.Tensor,
    sample_indices: torch.Tensor,
    num_rows: int,
    tap_idx: int,
    obs: ObservatoryBuffers,
    *,
    token_offset: int = 0,
) -> None:
    """Capture mean-4-stream BF16 live tap slot ``tap_idx`` (0..6) for active submission rows."""
    n_rows = _check_nonbool_int(num_rows, "num_rows")
    t_idx = _check_nonbool_int(tap_idx, "tap_idx")
    tok_off = _check_nonbool_int(token_offset, "token_offset")
    if not (0 <= t_idx < OBS_NUM_LIVE_TAPS - 1):
        raise ValueError(f"tap_idx {t_idx} out of range 0..{OBS_NUM_LIVE_TAPS - 2}")
    if n_rows < 0 or n_rows > obs.request_capacity:
        raise ValueError(f"num_rows {n_rows} out of range 0..{obs.request_capacity}")
    if tok_off < 0:
        raise ValueError(f"token_offset must be non-negative, got {tok_off}")
    num_tokens = _validate_4stream_residual(
        residual, obs.hidden_size, obs.obs_tap_enable.device, "capture_obs_live_tap_layer"
    )
    if (
        sample_indices.ndim != 1
        or sample_indices.numel() < n_rows
        or sample_indices.dtype not in (torch.int32, torch.int64)
        or sample_indices.stride(0) != 1
    ):
        raise ValueError(
            "capture_obs_live_tap_layer expects contiguous 1D int32/int64 sample_indices of length >= num_rows"
        )
    if sample_indices.device != residual.device:
        raise ValueError("sample_indices must reside on the same device as residual")
    if n_rows == 0 or num_tokens == 0:
        return
    if residual.device.type != "cuda":
        if int(obs.obs_tap_enable[0].item()) == 0:
            return
        for r in range(n_rows):
            src = int(sample_indices[r].item()) - tok_off
            if src < 0 or src >= num_tokens:
                continue
            r0 = residual[src, 0].float()
            r1 = residual[src, 1].float()
            r2 = residual[src, 2].float()
            r3 = residual[src, 3].float()
            obs.obs_tap_buf[r, t_idx].copy_((0.25 * ((r0 + r1) + (r2 + r3))).to(torch.bfloat16))
        return

    block_d = min(1024, triton.next_power_of_2(obs.hidden_size))
    num_warps = 8 if block_d >= 1024 else 4
    torch.library.wrap_triton(_obs_live_tap_layer_kernel)[(n_rows,)](
        obs.obs_tap_enable,
        sample_indices,
        residual,
        obs.obs_tap_buf,
        residual.stride(0),
        residual.stride(1),
        t_idx,
        TOKEN_OFFSET=tok_off,
        NUM_TOKENS=num_tokens,
        NUM_TAPS=OBS_NUM_LIVE_TAPS,
        HIDDEN=obs.hidden_size,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )


def capture_obs_live_tap_final(
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    sample_indices: torch.Tensor,
    num_rows: int,
    sequence: torch.Tensor,
    obs: ObservatoryBuffers,
) -> None:
    """Capture learned pre-norm ``final_mix`` into tap slot 7 and stamp ``obs_tap_written_seq``."""
    n_rows = _check_nonbool_int(num_rows, "num_rows")
    if n_rows < 0 or n_rows > obs.request_capacity:
        raise ValueError(f"num_rows {n_rows} out of range 0..{obs.request_capacity}")
    num_tokens = _validate_4stream_residual(
        residual, obs.hidden_size, obs.obs_tap_enable.device, "capture_obs_live_tap_final"
    )
    _validate_pre_mix(pre_mix, num_tokens, residual.device, "capture_obs_live_tap_final")
    if (
        sample_indices.ndim != 1
        or sample_indices.numel() < n_rows
        or sample_indices.dtype not in (torch.int32, torch.int64)
        or sample_indices.stride(0) != 1
    ):
        raise ValueError(
            "capture_obs_live_tap_final expects contiguous 1D int32/int64 sample_indices of length >= num_rows"
        )
    if sample_indices.device != residual.device:
        raise ValueError("sample_indices must reside on the same device as residual")
    if sequence.ndim != 1 or sequence.numel() < 1 or sequence.dtype != torch.int64:
        raise ValueError(f"sequence must be int64[>=1], got {sequence.dtype}{tuple(sequence.shape)}")
    if sequence.device != residual.device:
        raise ValueError("sequence must reside on the same device as residual")
    if n_rows == 0 or num_tokens == 0:
        return
    final_slot = OBS_NUM_LIVE_TAPS - 1
    if residual.device.type != "cuda":
        if int(obs.obs_tap_enable[0].item()) == 0:
            return
        obs.obs_tap_written_seq[0] = sequence[0]
        for r in range(n_rows):
            src = int(sample_indices[r].item())
            if src < 0 or src >= num_tokens:
                continue
            m0, m1, m2, m3 = [float(v) for v in pre_mix[src].float().tolist()]
            r0 = residual[src, 0].float()
            r1 = residual[src, 1].float()
            r2 = residual[src, 2].float()
            r3 = residual[src, 3].float()
            collapsed = ((r0 * m0 + r1 * m1) + (r2 * m2 + r3 * m3)).to(torch.bfloat16)
            obs.obs_tap_buf[r, final_slot].copy_(collapsed)
        return

    block_d = min(1024, triton.next_power_of_2(obs.hidden_size))
    num_warps = 8 if block_d >= 1024 else 4
    torch.library.wrap_triton(_obs_live_tap_final_kernel)[(n_rows,)](
        obs.obs_tap_enable,
        sample_indices,
        residual,
        pre_mix,
        sequence,
        obs.obs_tap_written_seq,
        obs.obs_tap_buf,
        residual.stride(0),
        residual.stride(1),
        pre_mix.stride(0),
        NUM_TOKENS=num_tokens,
        NUM_TAPS=OBS_NUM_LIVE_TAPS,
        FINAL_TAP_IDX=final_slot,
        HIDDEN=obs.hidden_size,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )


def obs_proj_override_hidden(
    hidden: torch.Tensor,
    proj_enable: torch.Tensor,
    proj_in: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """When ``proj_enable[0] != 0``, replace ``hidden`` with FP32 RMSNorm of ``proj_in``."""
    if hidden.ndim != 2 or proj_in.ndim != 2 or hidden.shape != proj_in.shape:
        raise ValueError(
            f"obs_proj_override_hidden expects matching 2D hidden and proj_in, "
            f"got {tuple(hidden.shape)} vs {tuple(proj_in.shape)}"
        )
    if hidden.stride(1) != 1 or proj_in.stride(1) != 1:
        raise ValueError("obs_proj_override_hidden requires unit inner stride")
    rows, hidden_dim = hidden.shape
    if norm_weight.ndim != 1 or norm_weight.shape[0] != hidden_dim or norm_weight.stride(0) != 1:
        raise ValueError(f"norm_weight must be contiguous 1D [{hidden_dim}], got {tuple(norm_weight.shape)}")
    if proj_enable.ndim != 1 or proj_enable.numel() < 1 or proj_enable.dtype != torch.int32:
        raise ValueError(f"proj_enable must be int32[>=1], got {proj_enable.dtype}{tuple(proj_enable.shape)}")
    if not (hidden.device == proj_enable.device == proj_in.device == norm_weight.device):
        raise ValueError("obs_proj_override_hidden operands must reside on the same device")
    if rows == 0:
        return hidden
    if hidden.device.type != "cuda":
        if int(proj_enable[0].item()) == 0:
            return hidden
        x_f32 = proj_in.float()
        w_f32 = norm_weight.float()
        inv = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + float(eps))
        hidden.copy_((x_f32 * inv * w_f32).to(hidden.dtype))
        return hidden

    block_d = min(1024, triton.next_power_of_2(hidden_dim))
    num_warps = 8 if block_d >= 1024 else 4
    torch.library.wrap_triton(_obs_proj_override_hidden_kernel)[(rows,)](
        proj_enable,
        proj_in,
        norm_weight,
        hidden,
        proj_in.stride(0),
        hidden.stride(0),
        EPS=float(eps),
        HIDDEN=hidden_dim,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return hidden


def obs_proj_capture_logits(
    logits: torch.Tensor,
    proj_enable: torch.Tensor,
    proj_logits: torch.Tensor,
) -> torch.Tensor:
    """When ``proj_enable[0] != 0``, copy raw full-vocabulary FP32 logits into ``proj_logits``."""
    if logits.ndim != 2 or proj_logits.ndim != 2:
        raise ValueError("obs_proj_capture_logits expects 2D logits and proj_logits")
    rows, vocab = proj_logits.shape
    if logits.shape[0] < rows or logits.shape[1] < vocab:
        raise ValueError(
            f"logits shape {tuple(logits.shape)} is smaller than proj_logits shape {tuple(proj_logits.shape)}"
        )
    if logits.stride(1) != 1 or proj_logits.stride(1) != 1:
        raise ValueError("obs_proj_capture_logits requires unit inner stride")
    if proj_logits.dtype != torch.float32:
        raise ValueError(f"proj_logits must be float32, got {proj_logits.dtype}")
    if proj_enable.ndim != 1 or proj_enable.numel() < 1 or proj_enable.dtype != torch.int32:
        raise ValueError(f"proj_enable must be int32[>=1], got {proj_enable.dtype}{tuple(proj_enable.shape)}")
    if not (logits.device == proj_enable.device == proj_logits.device):
        raise ValueError("obs_proj_capture_logits operands must reside on the same device")
    if rows == 0 or vocab == 0:
        return proj_logits
    if logits.device.type != "cuda":
        if int(proj_enable[0].item()) == 0:
            return proj_logits
        proj_logits.copy_(logits[:rows, :vocab].float())
        return proj_logits

    block_v = 1024
    torch.library.wrap_triton(_obs_proj_capture_logits_kernel)[(rows, triton.cdiv(vocab, block_v))](
        proj_enable,
        logits,
        proj_logits,
        logits.stride(0),
        proj_logits.stride(0),
        VOCAB=vocab,
        BLOCK_V=block_v,
        num_warps=4,
    )
    return proj_logits


__all__ = [
    "OBS_HIDDEN_DIM",
    "OBS_LIVE_TAP_INDEX_BY_LAYER",
    "OBS_LIVE_TAP_LAYERS",
    "OBS_NUM_LAYERS",
    "OBS_NUM_LIVE_TAPS",
    "OBS_PATCH_MODE_ADDITIVE",
    "OBS_PATCH_MODE_DIRECTIONAL_ABLATE",
    "OBS_PATCH_MODE_RMS_MATCHED",
    "OBS_PROBE_MAX_TOKENS",
    "OBS_VOCAB_SIZE",
    "OBSERVATORY_BUFFER_NAMES",
    "ObservatoryBuffers",
    "apply_obs_patch",
    "capture_obs_live_tap_final",
    "capture_obs_live_tap_layer",
    "capture_obs_probe_final",
    "capture_obs_probe_layer",
    "estimate_observatory_bytes",
    "obs_proj_capture_logits",
    "obs_proj_override_hidden",
    "select_live_tap_indices",
]
