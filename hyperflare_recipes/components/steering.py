# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared submission-row scalar steering bindings and subspace projection helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
from pathlib import Path
import re
from types import MappingProxyType
from typing import TypeVar

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from safetensors.torch import load as load_safetensors
import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

T = TypeVar("T")

STEERING_PARAMETER = "steering_scale"
STEERING_BUFFER = "steering_scales"

TEXT_FORWARD_GRAPH_KINDS: frozenset[str] = frozenset((
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
))


def bind_steering_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    enabled: bool,
) -> tuple[dict, ...]:
    """Attach submission-row core-parameter bindings to text-forward graph input maps."""
    if not enabled:
        return ()
    steering_binding = c.binding(
        STEERING_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=STEERING_PARAMETER,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[STEERING_BUFFER] = steering_binding
    return (c.core_parameter(STEERING_PARAMETER, 0.0, minimum=0.0, maximum=1.0),)


def gather_token_steering_scale(
    steering_scales: torch.Tensor,
    request_rows: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather one submission-row FP32 steering scale per packed token row (0.0 on inactive rows)."""
    if steering_scales.ndim != 1 or steering_scales.dtype != torch.float32:
        raise ValueError("steering_scales must be a 1D FP32 submission-row tensor")
    if request_rows.ndim != 1:
        raise ValueError("request_rows must be a 1D token-row tensor")
    if steering_scales.numel() == 0:
        return torch.zeros((request_rows.numel(), 1), dtype=torch.float32, device=request_rows.device)
    in_bounds = (request_rows >= 0) & (request_rows < steering_scales.numel())
    active = in_bounds if valid_mask is None else (in_bounds & valid_mask)
    safe_rows = request_rows.long().clamp(0, max(0, steering_scales.numel() - 1))
    token_scales = torch.where(active, steering_scales[safe_rows], 0.0)
    return token_scales.unsqueeze(1)


def load_sidecar_layers(
    path: str | Path,
    key_re: re.Pattern[str],
    required_names: tuple[str, ...],
    validate_layer: Callable[[int, dict[str, torch.Tensor]], T],
    *,
    label: str,
    layer_count: int | None = None,
) -> tuple[Mapping[int, T], bytes]:
    """Load, hash, structurally validate, and parse per-layer steering sidecar tensors."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"steering sidecar is not a file: {resolved}")
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).digest()
    tensors = load_safetensors(raw_bytes)
    layer_indices: set[int] = set()
    for key in tensors:
        match = key_re.match(key)
        if match is None:
            raise ValueError(f"unexpected {label} steering sidecar tensor key: {key!r}")
        layer_indices.add(int(match.group(1)))
    if not layer_indices:
        raise ValueError(f"{label} steering sidecar contains no layer entries")
    if layer_count is not None and max(layer_indices) >= layer_count:
        raise ValueError(f"steering sidecar names a layer outside the {label} decoder")
    expected = {
        f"layers.{layer}.{name}"
        for layer in layer_indices
        for name in required_names
    }
    if set(tensors) != expected:
        missing = sorted(expected - set(tensors))
        raise ValueError(f"{label} steering sidecar is missing required tensors: {missing}")
    layers = {layer: validate_layer(layer, tensors) for layer in sorted(layer_indices)}
    return MappingProxyType(layers), digest


def _tensors_overlap_safe(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True when two tensors share overlapping storage; False under symbolic tracing."""
    if a is b:
        return True
    if a.numel() == 0 or b.numel() == 0:
        return False
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return False
    try:
        sa, sb = a.untyped_storage(), b.untyped_storage()
        if sa.data_ptr() != sb.data_ptr():
            return False
        a_start = a.data_ptr()
        b_start = b.data_ptr()
        a_span = (
            a.numel()
            if a.is_contiguous()
            else sum((dim - 1) * stride for dim, stride in zip(a.shape, a.stride()) if stride > 0) + 1
        )
        b_span = (
            b.numel()
            if b.is_contiguous()
            else sum((dim - 1) * stride for dim, stride in zip(b.shape, b.stride()) if stride > 0) + 1
        )
        return a_start < b_start + b_span * b.element_size() and b_start < a_start + a_span * a.element_size()
    except Exception:
        return False


_STEERING_MAX_PERSISTENT_CTAS = 256


def _steering_grid_ctas(tokens: int) -> int:
    """Bound Triton grid CTAs for persistent row-strided subspace steering."""
    return min(int(tokens), _STEERING_MAX_PERSISTENT_CTAS)


@triton.jit
def _project_subspace_steering_kernel(
    InPtr,
    OutPtr,
    BasisPtr,
    GainPtr,
    ScalePtr,
    StrengthPtr,
    ResPtr,
    strength,
    num_rows,
    in_row_stride,
    out_row_stride,
    basis_row_stride,
    scale_row_stride,
    res_row_stride,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    HAS_STRENGTH: tl.constexpr,
    STRENGTH_IS_TENSOR: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INPLACE: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    total_rows = tl.cast(num_rows, tl.int64)
    while row < total_rows:
        s = tl.load(ScalePtr + row * scale_row_stride).to(tl.float32)
        out_base = OutPtr + row * out_row_stride
        if INPLACE:
            in_base = out_base
        else:
            in_base = InPtr + row * in_row_stride

        if s == 0.0:
            if HAS_RESIDUAL:
                res_base = ResPtr + row * res_row_stride
                for start in tl.static_range(0, HIDDEN, BLOCK_D):
                    cols = start + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
                    r = tl.load(res_base + cols, mask=mask, other=0.0).to(tl.float32)
                    tl.store(out_base + cols, (r + x).to(tl.bfloat16), mask=mask)
            elif not INPLACE:
                # Preserve BF16 signed zeros and NaN payloads without reading any layer weights.
                in_bits = in_base.to(tl.pointer_type(tl.uint16))
                out_bits = out_base.to(tl.pointer_type(tl.uint16))
                for start in tl.static_range(0, HIDDEN, BLOCK_D):
                    cols = start + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    raw = tl.load(in_bits + cols, mask=mask, other=0)
                    tl.store(out_bits + cols, raw, mask=mask)
        else:
            if HAS_STRENGTH:
                c0 = tl.full((), 0.0, tl.float32)
                c1 = tl.full((), 0.0, tl.float32)
                for start in tl.static_range(0, HIDDEN, BLOCK_D):
                    cols = start + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
                    b0 = tl.load(BasisPtr + cols, mask=mask, other=0.0).to(tl.float32)
                    c0 += tl.sum(x * b0, axis=0)
                    if RANK == 2:
                        b1 = tl.load(BasisPtr + basis_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
                        c1 += tl.sum(x * b1, axis=0)

                # Whole-forward compilation may pass a Python strength as FP64.
                if STRENGTH_IS_TENSOR:
                    strength_fp32 = tl.load(StrengthPtr)
                else:
                    strength_fp32 = tl.cast(strength, tl.float32)
                s_strength = s * strength_fp32
                coeff0 = s_strength * c0
                coeff1 = s_strength * c1

            if HAS_RESIDUAL:
                res_base = ResPtr + row * res_row_stride
            for start in tl.static_range(0, HIDDEN, BLOCK_D):
                cols = start + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_STRENGTH:
                    b0 = tl.load(BasisPtr + cols, mask=mask, other=0.0).to(tl.float32)
                    x = x - coeff0 * b0
                    if RANK == 2:
                        b1 = tl.load(BasisPtr + basis_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
                        x = x - coeff1 * b1
                if HAS_GAIN:
                    gd = tl.load(GainPtr + cols, mask=mask, other=0.0).to(tl.float32)
                    x = x * (1.0 + s * gd)
                steered = x.to(tl.bfloat16)
                if HAS_RESIDUAL:
                    r = tl.load(res_base + cols, mask=mask, other=0.0).to(tl.float32)
                    out_val = (r + steered.to(tl.float32)).to(tl.bfloat16)
                else:
                    out_val = steered
                tl.store(out_base + cols, out_val, mask=mask)
        row += num_ctas


def _project_subspace_steering_torch(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    projected = output.float()
    if isinstance(strength, torch.Tensor) or strength != 0.0:
        coords = projected @ basis_2d.t()
        delta = coords @ basis_2d
        projected = projected - (token_scale * strength) * delta
    if gain_delta is not None:
        projected = projected * (1.0 + token_scale * gain_delta.unsqueeze(0))
    steered = projected.to(output.dtype)
    result = torch.where(token_scale == 0.0, output, steered)
    if residual is not None:
        result = residual + result
    if inplace:
        output.copy_(result)
        return output
    return result


def project_subspace_steering(
    output: torch.Tensor,
    basis: torch.Tensor,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply scaled orthonormal-subspace removal, optional row-gain rescaling, and optional fused residual add.

    A positive layer strength can be bound as FP32[1] to share a compiled forward
    across layers without specializing on its value. Only a Python scalar can
    disable projection at compile time.

    Uses a single-launch fused Triton kernel on CUDA BF16 2D activations for rank 1 or 2
    bases (eliminating temporary FP32 activation allocations, skipping basis/gain loads
    when ``token_scale == 0.0``, and fusing ``residual + steered(output)`` in one pass
    when ``residual`` is provided), falling back to a pure PyTorch FP32 implementation on
    CPU or non-BF16 / higher-rank inputs. With ``inplace=False`` (default), the CUDA
    Triton kernel returns a newly allocated contiguous tensor and never mutates or aliases
    ``output`` or ``residual``. With ``inplace=True``, mutates ``output`` in place (when
    ``residual is None`` and ``token_scale == 0.0`` or ``-0.0``, each inactive row exits
    immediately with zero activation loads or stores, preserving exact input bits); callers
    must pass ``inplace=True`` only on single-consumer scratch buffers with non-overlapping
    rows. Rows whose ``token_scale`` equals ``0.0`` (including ``-0.0``) retain exact input
    bits when ``residual is None`` and compute exact ``residual + output`` otherwise.
    """
    if type(inplace) is not bool:
        raise TypeError("subspace steering inplace flag must be a bool")
    if inplace and output.ndim >= 2 and output.shape[0] > 1 and output.stride(0) < output.shape[1]:
        raise ValueError("in-place subspace steering requires non-overlapping output rows")
    strength_is_tensor = isinstance(strength, torch.Tensor)
    has_strength = strength_is_tensor or strength != 0.0
    if residual is not None:
        if residual.device != output.device:
            raise ValueError("subspace steering operands must reside on the same device as output")
        if residual.shape != output.shape or residual.dtype != output.dtype:
            raise ValueError("subspace steering residual must match output shape and dtype")
    if not has_strength and gain_delta is None:
        if residual is None:
            return output
        if inplace:
            output.copy_(residual + output)
            return output
        return residual + output
    if strength_is_tensor and (strength.dtype != torch.float32 or strength.shape != (1,)):
        raise ValueError("subspace steering strength tensor must be FP32[1]")
    basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
    if (
        basis_2d.device != output.device
        or token_scale.device != output.device
        or (strength_is_tensor and strength.device != output.device)
        or (gain_delta is not None and gain_delta.device != output.device)
    ):
        raise ValueError("subspace steering operands must reside on the same device as output")
    if (
        output.is_cuda
        and output.dtype == torch.bfloat16
        and output.ndim == 2
        and output.stride(-1) == 1
        and basis_2d.dtype == torch.float32
        and basis_2d.ndim == 2
        and basis_2d.stride(-1) == 1
        and basis_2d.shape[0] in (1, 2)
        and basis_2d.shape[1] == output.shape[1]
        and token_scale.dtype == torch.float32
        and token_scale.ndim == 2
        and token_scale.shape == (output.shape[0], 1)
        and (
            gain_delta is None
            or (
                gain_delta.dtype == torch.float32
                and gain_delta.ndim == 1
                and gain_delta.shape[0] == output.shape[1]
                and gain_delta.is_contiguous()
            )
        )
        and (
            residual is None
            or (
                residual.dtype == torch.bfloat16
                and residual.ndim == 2
                and residual.shape == output.shape
                and residual.stride(-1) == 1
            )
        )
    ):
        tokens, hidden = output.shape
        if tokens == 0 or hidden == 0:
            if residual is None:
                return output
            if inplace:
                output.copy_(residual + output)
                return output
            return residual + output
        overlap_res = residual is not None and _tensors_overlap_safe(output, residual)
        use_inplace_kernel = inplace and not overlap_res
        out = output if use_inplace_kernel else torch.empty_like(output, memory_format=torch.contiguous_format)
        block_d = min(1024, triton.next_power_of_2(hidden))
        num_warps = 8 if block_d >= 1024 else 4
        # Never pass a tensor aliasing the mutated OutPtr as another kernel argument so
        # torch.library.wrap_triton / AOTAutograd sees a single non-aliased mutated operand.
        in_ptr = basis_2d if use_inplace_kernel else output
        in_row_stride = 0 if use_inplace_kernel else output.stride(0)
        gain_ptr = basis_2d if gain_delta is None else gain_delta
        strength_ptr = strength if strength_is_tensor else basis_2d
        res_ptr = basis_2d if residual is None else residual
        res_row_stride = 0 if residual is None else residual.stride(0)
        num_ctas = _steering_grid_ctas(tokens)
        torch.library.wrap_triton(_project_subspace_steering_kernel)[(num_ctas,)](
            in_ptr,
            out,
            basis_2d,
            gain_ptr,
            token_scale,
            strength_ptr,
            res_ptr,
            0.0 if strength_is_tensor else float(strength),
            tokens,
            in_row_stride,

            out.stride(0),
            basis_2d.stride(0),
            token_scale.stride(0),
            res_row_stride,
            HIDDEN=hidden,
            RANK=basis_2d.shape[0],
            HAS_STRENGTH=has_strength,
            STRENGTH_IS_TENSOR=strength_is_tensor,
            HAS_GAIN=gain_delta is not None,
            HAS_RESIDUAL=residual is not None,
            BLOCK_D=block_d,
            INPLACE=use_inplace_kernel,
            num_warps=num_warps,
        )
        if inplace and not use_inplace_kernel:
            output.copy_(out)
            return output
        return out
    return _project_subspace_steering_torch(
        output,
        basis_2d,
        strength,
        token_scale,
        gain_delta=gain_delta,
        residual=residual,
        inplace=inplace,
    )
