# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-address per-token untrusted-span interval buffers and mask kernel.

Stores up to ``MAX_UNTRUSTED_SPANS`` half-open ``[start_pos, end_pos)`` token
position intervals per submission row in fixed-address persistent device
buffers. When ``obs_untrusted_active[0] == 0``, the Triton mask kernel exits
immediately on thread 0 with zero memory writes, preserving 0-ULP idle parity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.overlay_spec import (
    MAX_UNTRUSTED_SPANS,
    UNTRUSTED_ACTIVE_BUFFER,
    UNTRUSTED_SPAN_COUNTS_BUFFER,
    UNTRUSTED_SPANS_BUFFER,
    UNTRUSTED_SPANS_BUFFER_NAMES,
    _check_nonbool_int,
    estimate_untrusted_spans_bytes,
)


@dataclass(frozen=True)
class UntrustedSpansBuffers:
    """Fixed-address mutable GPU buffers holding per-request untrusted token spans."""

    request_capacity: int
    obs_untrusted_active: torch.Tensor
    obs_untrusted_span_counts: torch.Tensor
    obs_untrusted_spans: torch.Tensor

    @classmethod
    def allocate(
        cls,
        request_capacity: int,
        device: torch.device | str,
        *,
        persistent: bool = False,
    ) -> UntrustedSpansBuffers:
        """Allocate zero-initialized fixed-address untrusted-span buffers."""
        req_cap = _check_nonbool_int(request_capacity, "request_capacity")
        if req_cap < 1:
            raise ValueError(f"request_capacity must be positive, got {req_cap}")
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
            obs_untrusted_active=zeros((1,), torch.int32),
            obs_untrusted_span_counts=zeros((req_cap,), torch.int32),
            obs_untrusted_spans=zeros((req_cap, MAX_UNTRUSTED_SPANS, 2), torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        """Return all named fixed-address device tensors for prepared-model registration."""
        return {
            UNTRUSTED_ACTIVE_BUFFER: self.obs_untrusted_active,
            UNTRUSTED_SPAN_COUNTS_BUFFER: self.obs_untrusted_span_counts,
            UNTRUSTED_SPANS_BUFFER: self.obs_untrusted_spans,
        }

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.buffers().values())

    def clear(self) -> None:
        """Disable all untrusted spans (0-ULP idle state)."""
        self.obs_untrusted_active.zero_()
        self.obs_untrusted_span_counts.zero_()
        self.obs_untrusted_spans.zero_()

    def set_row_spans(self, row: int, spans: Sequence[tuple[int, int]]) -> None:
        """Populate half-open ``[start_pos, end_pos)`` intervals for submission row ``row``."""
        r = _check_nonbool_int(row, "row")
        if not (0 <= r < self.request_capacity):
            raise ValueError(f"row {r} out of range 0..{self.request_capacity - 1}")
        if len(spans) > MAX_UNTRUSTED_SPANS:
            raise ValueError(
                f"untrusted spans support at most {MAX_UNTRUSTED_SPANS} intervals per row, got {len(spans)}"
            )
        dev = self.obs_untrusted_spans.device
        self.obs_untrusted_spans[r].zero_()
        n = len(spans)
        if n > 0:
            pairs = [
                [_check_nonbool_int(start, "span_start"), _check_nonbool_int(end, "span_end")]
                for start, end in spans
            ]
            self.obs_untrusted_spans[r, :n].copy_(torch.tensor(pairs, dtype=torch.int32, device=dev))
        self.obs_untrusted_span_counts[r] = n
        any_active = bool((self.obs_untrusted_span_counts > 0).any().item())
        self.obs_untrusted_active[0] = 1 if any_active else 0


@triton.jit
def _untrusted_token_mask_kernel(
    ActivePtr,
    CountsPtr,
    SpansPtr,
    RowsPtr,
    PosPtr,
    OutMaskPtr,
    spans_row_stride,
    spans_entry_stride,
    REQUEST_CAPACITY: tl.constexpr,
    MAX_SPANS: tl.constexpr,
):
    """Mark tokens inside half-open ``[start_pos, end_pos)`` untrusted spans (1-word gate)."""
    if tl.load(ActivePtr).to(tl.int32) == 0:
        return
    t = tl.program_id(0).to(tl.int64)
    row = tl.load(RowsPtr + t).to(tl.int32)
    pos = tl.load(PosPtr + t).to(tl.int64)
    if row < 0 or row >= REQUEST_CAPACITY or pos < 0:
        return
    count = tl.load(CountsPtr + row).to(tl.int32)
    capped = tl.minimum(tl.maximum(count, 0), MAX_SPANS)
    if capped <= 0:
        return
    span_base = SpansPtr + row.to(tl.int64) * spans_row_stride
    j_offs = tl.arange(0, MAX_SPANS)
    j_mask = j_offs < capped
    starts = tl.load(span_base + j_offs * spans_entry_stride, mask=j_mask, other=0).to(tl.int64)
    ends = tl.load(span_base + j_offs * spans_entry_stride + 1, mask=j_mask, other=0).to(tl.int64)
    hit = tl.sum((j_mask & (pos >= starts) & (pos < ends)).to(tl.int32), axis=0) > 0
    if hit:
        tl.store(OutMaskPtr + t, 1)


def _compute_untrusted_token_mask_cpu(
    spans: UntrustedSpansBuffers,
    request_rows: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    rows = int(request_rows.shape[0])
    out = torch.zeros((rows,), dtype=torch.int32, device=request_rows.device)
    if rows == 0 or int(spans.obs_untrusted_active[0].item()) == 0:
        return out
    cap = spans.request_capacity
    for t in range(rows):
        row = int(request_rows[t].item())
        pos = int(positions[t].item())
        if row < 0 or row >= cap or pos < 0:
            continue
        count = min(max(int(spans.obs_untrusted_span_counts[row].item()), 0), MAX_UNTRUSTED_SPANS)
        if count <= 0:
            continue
        row_spans = spans.obs_untrusted_spans[row, :count]
        for j in range(count):
            start = int(row_spans[j, 0].item())
            end = int(row_spans[j, 1].item())
            if start <= pos < end:
                out[t] = 1
                break
    return out


def compute_untrusted_token_mask(
    spans: UntrustedSpansBuffers,
    request_rows: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token ``int32[T]`` mask (``1`` iff token lies in a row's untrusted span).

    A token at ``(row_id, pos)`` has ``untrusted_mask == 1`` iff:
    - ``obs_untrusted_active[0] != 0``,
    - ``0 <= row_id < request_capacity``,
    - ``pos >= 0``, and
    - there exists ``0 <= j < min(count[row_id], MAX_UNTRUSTED_SPANS)`` with
      ``spans[row_id, j, 0] <= pos < spans[row_id, j, 1]``.
    """
    if request_rows.ndim != 1 or request_rows.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"request_rows must be 1D int32/int64, got {request_rows.dtype}{tuple(request_rows.shape)}"
        )
    if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"positions must be 1D int32/int64, got {positions.dtype}{tuple(positions.shape)}"
        )
    if request_rows.shape != positions.shape:
        raise ValueError(
            f"request_rows and positions must match in shape, got {tuple(request_rows.shape)} vs {tuple(positions.shape)}"
        )
    if request_rows.stride(0) != 1 or positions.stride(0) != 1:
        raise ValueError("request_rows and positions must be contiguous 1D tensors")
    dev = spans.obs_untrusted_active.device
    if request_rows.device != dev or positions.device != dev:
        raise ValueError("request_rows and positions must reside on the same device as untrusted_spans")
    rows = int(request_rows.shape[0])
    if rows == 0:
        return torch.zeros((0,), dtype=torch.int32, device=dev)
    if dev.type != "cuda":
        return _compute_untrusted_token_mask_cpu(spans, request_rows, positions)

    out = torch.zeros((rows,), dtype=torch.int32, device=dev)
    torch.library.wrap_triton(_untrusted_token_mask_kernel)[(rows,)](
        spans.obs_untrusted_active,
        spans.obs_untrusted_span_counts,
        spans.obs_untrusted_spans,
        request_rows,
        positions,
        out,
        spans.obs_untrusted_spans.stride(0),
        spans.obs_untrusted_spans.stride(1),
        REQUEST_CAPACITY=spans.request_capacity,
        MAX_SPANS=MAX_UNTRUSTED_SPANS,
        num_warps=2,
    )
    return out


def gather_token_profile_ids(
    profiles: torch.Tensor,
    request_rows: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather per-token ``int32`` profile indices from submission-row FP32 bindings.

    Inactive, out-of-bounds, non-finite, or negative values map to ``-1`` (bypass).
    """
    if profiles.ndim != 1 or profiles.dtype != torch.float32:
        raise ValueError("profiles must be a 1D FP32 submission-row tensor")
    if request_rows.ndim != 1:
        raise ValueError("request_rows must be a 1D token-row tensor")
    if request_rows.device != profiles.device:
        raise ValueError("request_rows must reside on the same device as profiles")
    if valid_mask is not None and (
        valid_mask.shape != request_rows.shape or valid_mask.device != profiles.device
    ):
        raise ValueError("valid_mask must match request_rows shape and device")
    cap = profiles.numel()
    if cap == 0:
        return torch.full((request_rows.numel(),), -1, dtype=torch.int32, device=profiles.device)
    in_bounds = (request_rows >= 0) & (request_rows < cap)
    active = in_bounds if valid_mask is None else (in_bounds & valid_mask)
    safe_rows = request_rows.long().clamp(0, cap - 1)
    raw = profiles[safe_rows]
    ok = active & torch.isfinite(raw) & (raw >= 0.0)
    return torch.where(
        ok,
        torch.round(raw).to(torch.int32),
        torch.full_like(safe_rows, -1, dtype=torch.int32),
    )


__all__ = [
    "MAX_UNTRUSTED_SPANS",
    "UNTRUSTED_ACTIVE_BUFFER",
    "UNTRUSTED_SPAN_COUNTS_BUFFER",
    "UNTRUSTED_SPANS_BUFFER",
    "UNTRUSTED_SPANS_BUFFER_NAMES",
    "UntrustedSpansBuffers",
    "_untrusted_token_mask_kernel",
    "compute_untrusted_token_mask",
    "estimate_untrusted_spans_bytes",
    "gather_token_profile_ids",
]
