# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-sharded projection followed by native PCIe logit gathering."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl
from b12x.gemm import bf16_gemv
from b12x.preparation import PreparedCall

from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from hyperflare_recipes.components.collectives import PreparedAllGather
from .linear import QuantizedProjection, UnquantizedProjection
from .markov_sampling import _token_noise
from .speculation import TARGET_RNG_DOMAIN


class WidenedQuantizedProjection:
    """A b12x projection of BF16 rows by a packed weight, delivered as FP32 rows.

    b12x's packed-weight kernels accumulate in FP32 and store BF16. This projection
    widens that BF16 result, so a consumer of FP32 logits binds a quantized vocabulary
    shard with the output layout it gives an unquantized one. `rounded` is the BF16
    declaration storage of the kernel's output, `[rows, weight.out_features]`.
    """

    def __init__(self, source, weight, output, *, session, name, activation_mode="a16", workspace=None,
                 rounded=None, plan_override=None):
        if output.dtype != torch.float32 or output.shape != (source.shape[0], weight.out_features):
            raise ValueError("widened projection requires an FP32 [rows, out_features] output")
        if rounded is None:
            rounded = torch.empty(output.shape, dtype=torch.bfloat16, device=output.device)
        elif rounded.shape != output.shape or rounded.dtype != torch.bfloat16 or rounded.device != output.device:
            raise ValueError("widened projection requires BF16 kernel output storage of the FP32 output's shape")
        self.output = output
        self.dtype = output.dtype
        self.projection = QuantizedProjection(source, weight, rounded, session=session, name=name,
                                              activation_mode=activation_mode, workspace=workspace,
                                              plan_override=plan_override)

    def functional(self, *, session):
        """Allocate the kernel's BF16 output and the FP32 result inside each forward."""
        self.projection.functional(session=session)
        self.output = None
        return self

    def __call__(self, source):
        projected = self.projection(source)
        return projected.float() if self.output is None else self.output.copy_(projected)


class PreparedVocabularyProjection:
    """Project replicated hidden rows with a contiguous vocabulary weight shard.

    Local and full-vocabulary outputs are caller-owned. Every rank participates
    in the gather; the recipe chooses which rank samples from the full logits.
    A quantized shard, such as an NVFP4 draft head, runs as a b12x A16 projection.
    A shorter gathered output takes the leading rows of the complete local projection.
    Unquantized shards honor the output buffer's arithmetic contract; BF16
    checkpoint weights can accumulate and produce logits in FP32.
    Optional row indices expand gathered physical rows into caller-owned sample
    slots after communication, avoiding repeated projection and transfer. With
    ``gather=False``, consumers receive the local projection directly and own
    any distributed normalization or sampling. Indexed local projections require
    a disjoint caller-owned local output with one row per logical sample.
    """

    def __init__(self, source, weight, local_output, output, *, runtime, session,
                 coordinator, name, activation_mode="a16", buffers=None, row_indices=None, workspace=None, gather=True,
                 plan_override=None):
        rows = source.shape[0]
        if row_indices is None and (not 0 < output.shape[0] <= rows or not gather and output.shape[0] != rows):
            raise ValueError("vocabulary output must cover the projected rows or a gathered prefix")
        if row_indices is not None and (row_indices.dtype != torch.int64
                or row_indices.device != source.device or row_indices.shape != (output.shape[0],)
                or output.shape[0] < rows):
            raise ValueError("vocabulary row indices require one device int64 index per expanded output row")
        from .tensor_fp8 import TensorFP8Projection, TensorFP8Weight

        self.row_indices = row_indices
        if isinstance(weight, torch.Tensor):
            if plan_override is not None:
                raise ValueError("vocabulary projection plan_override requires a quantized head weight")
            self.projection = UnquantizedProjection(source, weight, local_output,
                session=session, name=f"{name}.projection")
        elif isinstance(weight, TensorFP8Weight):
            if plan_override is not None:
                raise ValueError("vocabulary projection plan_override is not supported for TensorFP8Weight")
            self.projection = TensorFP8Projection(source, weight, local_output,
                session=session, name=f"{name}.projection")
        else:
            if local_output.dtype == torch.float32:
                self.projection = WidenedQuantizedProjection(source, weight, local_output,
                    session=session, name=f"{name}.projection", activation_mode=activation_mode, workspace=workspace,
                    plan_override=plan_override)
            else:
                self.projection = QuantizedProjection(source, weight, local_output,
                    session=session, name=f"{name}.projection", activation_mode=activation_mode, workspace=workspace,
                    plan_override=plan_override)
        self.local_only = not gather
        if self.local_only:
            self.output = local_output if row_indices is None else output
            if row_indices is not None:
                if (output.shape != (row_indices.numel(), local_output.shape[1])
                        or output.dtype != local_output.dtype or output.device != local_output.device
                        or not output.is_contiguous() or not local_output.is_contiguous()):
                    raise ValueError("local vocabulary row expansion requires contiguous matching local-column outputs")
                if (output.data_ptr() < local_output.data_ptr() + local_output.nbytes
                        and local_output.data_ptr() < output.data_ptr() + output.nbytes):
                    raise ValueError("local vocabulary row expansion requires disjoint physical and logical storage")
            return
        world = 1 if runtime is None else runtime.world_size
        columns = local_output.shape[1] * world
        if columns < output.shape[1]:
            raise ValueError("vocabulary shards must cover every output token")
        self.gather_rows = min(rows, output.shape[0])
        self.gather_columns = columns
        max_rows = None if runtime is None else getattr(runtime, "max_batch_size", None)
        if max_rows is None or self.gather_rows <= max_rows:
            self.gather_chunk = self.gather_rows
            self.gather_remainder = 0
        else:
            if max_rows < 1:
                raise ValueError("vocabulary gather runtime max_batch_size must be positive")
            self.gather_chunk = max_rows
            self.gather_remainder = self.gather_rows % max_rows
        def _alloc_gather(shape):
            return (
                torch.empty(shape, dtype=output.dtype, device=output.device)
                if buffers is None
                else buffers.zeros(shape, output.dtype)
            )

        self.gathered = (
            output[:self.gather_rows]
            if columns == output.shape[1]
            else _alloc_gather((self.gather_rows, columns))
        )
        gather_dst = (
            self.gathered
            if self.gather_chunk >= self.gather_rows
            else self.gathered[:self.gather_chunk]
        )
        self.gather = PreparedAllGather(local_output[:self.gather_chunk], gather_dst, runtime=runtime,
            session=session, coordinator=coordinator, name=f"{name}.gather")
        if self.gather_remainder:
            tail_start = self.gather_rows - self.gather_remainder
            self.gather_tail = PreparedAllGather(
                local_output[tail_start:self.gather_rows],
                self.gathered[tail_start:self.gather_rows],
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.gather.tail",
            )
        else:
            self.gather_tail = None
        self.output = output
        self.padded = columns != output.shape[1]

    def functional(self, *, session, dynamic_indices=False):
        """Return local or gathered logits without retaining projection destinations."""
        if dynamic_indices:
            self.row_indices = None
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.projection.functional(session=session)
            self.output = None
            if not self.local_only:
                self.gather.functional(session=session)
                if self.gather_tail is not None:
                    self.gather_tail.functional(session=session)
                self.gathered = None
        return self

    def __call__(self, source, *, row_indices=None):
        row_indices = self.row_indices if row_indices is None else row_indices
        if self.output is None:
            projected = self.projection(source)
            if self.local_only:
                return projected if row_indices is None else projected[row_indices]
            if self.gather_chunk >= self.gather_rows:
                gathered = self.gather(projected[:self.gather_rows])
            else:
                full_end = self.gather_rows - self.gather_remainder
                gathered = torch.empty(
                    (self.gather_rows, self.gather_columns),
                    dtype=projected.dtype,
                    device=source.device,
                )
                for start in range(0, full_end, self.gather_chunk):
                    self.gather(
                        projected[start:start + self.gather_chunk],
                        output=gathered[start:start + self.gather_chunk],
                    )
                if self.gather_remainder:
                    self.gather_tail(
                        projected[full_end:self.gather_rows],
                        output=gathered[full_end:self.gather_rows],
                    )
            if row_indices is None and not self.padded:
                return gathered
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            selected = gathered[:, :shape[1]] if row_indices is None else gathered[row_indices, :shape[1]]
            return output.copy_(selected)
        if self.local_only:
            projected = self.projection(source)
            if row_indices is not None:
                self.output.copy_(projected[row_indices])
            return self.output
        projected = self.projection(source)
        if self.gather_chunk >= self.gather_rows:
            gathered = self.gather(projected[:self.gather_rows])
        else:
            full_end = self.gather_rows - self.gather_remainder
            for start in range(0, full_end, self.gather_chunk):
                self.gather(
                    projected[start:start + self.gather_chunk],
                    output=self.gathered[start:start + self.gather_chunk],
                )
            if self.gather_remainder:
                self.gather_tail(
                    projected[full_end:self.gather_rows],
                    output=self.gathered[full_end:self.gather_rows],
                )
            gathered = self.gathered
        if row_indices is not None:
            # Indexed reads materialize before the overlapping destination write.
            self.output.copy_(gathered[row_indices, :self.output.shape[1]])
        elif self.padded:
            self.output.copy_(gathered[:, :self.output.shape[1]])
        return self.output


CERT_TILE_N = 16
CERT_MAX_ROWS = 16
_GUMBEL_COUNTER_DOMAIN = 0x47554D42
_CERT_PHILOX_MASK = 0xFFFFFFFF


def _cert_mxfp8_values_and_scales(coarse_mxfp8, rows: int, columns: int, device):
    """Return packed E4M3 values and compact UE8M0 scales for one MXFP8 weight."""
    rows_obj = getattr(coarse_mxfp8, "weight", coarse_mxfp8)
    values = getattr(rows_obj, "values", None)
    if not isinstance(values, torch.Tensor) or values.ndim != 2:
        raise ValueError("certified LM head requires an MXFP8 weight exposing 2D values")
    if values.dtype != torch.float8_e4m3fn or not values.is_contiguous():
        raise ValueError("certified LM head MXFP8 values must be contiguous E4M3 storage")
    if tuple(values.shape) != (rows, columns):
        raise ValueError(
            f"certified LM head MXFP8 weight shape {tuple(values.shape)} disagrees with {(rows, columns)}"
        )
    if values.device != torch.device(device):
        raise ValueError("certified LM head MXFP8 weight must share the target head device")
    for attr in ("in_features", "padded_in_features", "out_features"):
        expected = {"in_features": columns, "padded_in_features": columns, "out_features": rows}[attr]
        actual = getattr(coarse_mxfp8, attr, None)
        if actual is not None and int(actual) != expected:
            raise ValueError(
                f"certified LM head MXFP8 {attr}={actual} disagrees with expected {expected}"
            )
    k_blocks = columns // 32
    scale_rows = getattr(rows_obj, "scale_rows", None)
    if scale_rows is not None:
        sr = _scale_storage_bytes(scale_rows, "scale_rows")
        if sr.device != values.device:
            raise ValueError("certified LM head MXFP8 scale_rows must share the weight device")
        if sr.ndim == 3:
            if int(sr.shape[0]) != 1 or int(sr.shape[1]) < rows or int(sr.shape[2]) < k_blocks:
                raise ValueError(
                    "certified LM head MXFP8 scale_rows must have shape [1, >=rows, >=K/32], "
                    f"got {tuple(sr.shape)}"
                )
            scales = sr[0, :rows, :k_blocks]
        elif sr.ndim == 2:
            if int(sr.shape[0]) < rows or int(sr.shape[1]) < k_blocks:
                raise ValueError(
                    "certified LM head MXFP8 scale_rows must have shape [>=rows, >=K/32], "
                    f"got {tuple(sr.shape)}"
                )
            scales = sr[:rows, :k_blocks]
        else:
            raise ValueError("certified LM head MXFP8 scale_rows must be 2D or 3D")
    else:
        scale_mma = getattr(rows_obj, "scale_mma", None)
        if not isinstance(scale_mma, torch.Tensor):
            raise ValueError("certified LM head MXFP8 weight requires scale_rows or scale_mma")
        if scale_mma.device != values.device:
            raise ValueError("certified LM head MXFP8 scale_mma must share the weight device")
        scales = _unswizzle_f8_128x4_scales(scale_mma, rows, k_blocks)
    if scales.shape != (rows, k_blocks):
        raise ValueError(
            f"certified LM head MXFP8 scales shape {tuple(scales.shape)} disagrees with {(rows, k_blocks)}"
        )
    return values, scales


@torch.no_grad()
def certified_head_bounds(head_bf16: torch.Tensor, coarse_mxfp8, *, rows_per_chunk: int = 1024) -> torch.Tensor:
    """Return an upward-rounded FP32 per-row Cauchy-Schwarz bound for a coarse MXFP8 head.

    For every vocabulary row ``v`` the returned ``bounds[v]`` satisfies
    ``|x @ (w_v - w8_v)| <= ||x||_2 * bounds[v]`` for BF16 hidden vectors ``x``
    within the FP32 accumulation envelope.  All norm arithmetic is evaluated in
    exact FP64 and the resulting positive bound is rounded upward to FP32 with
    ``torch.nextafter`` (matching Pico ``model.cu:1827``).
    """
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("certified head bounds require a positive rows_per_chunk")
    if not isinstance(head_bf16, torch.Tensor):
        raise ValueError("certified head bounds require a BF16 target head tensor")
    if head_bf16.ndim != 2 or head_bf16.dtype != torch.bfloat16 or not head_bf16.is_contiguous():
        raise ValueError("certified head bounds require a contiguous 2D BF16 target head")
    local_vocab, columns = map(int, head_bf16.shape)
    if local_vocab < 1 or columns < 1 or columns % 32:
        raise ValueError("certified head bounds require positive rows and K divisible by 32")
    values, scales = _cert_mxfp8_values_and_scales(
        coarse_mxfp8, local_vocab, columns, head_bf16.device
    )
    if bool((scales == 255).any().item()):
        raise ValueError(
            "certified LM head MXFP8 scales must not contain the E8M0 NaN encoding 255"
        )
    device = head_bf16.device
    bounds = persistent_empty((local_vocab,), dtype=torch.float32, device=device)
    k_blocks = columns // 32
    inf = torch.full((rows_per_chunk,), float("inf"), dtype=torch.float32, device=device)
    for start in range(0, local_vocab, rows_per_chunk):
        end = min(start + rows_per_chunk, local_vocab)
        chunk = end - start
        w = head_bf16[start:end].to(torch.float64)
        if not bool(torch.isfinite(w).all().item()):
            raise ValueError("certified LM head target head weights must be finite")
        v8_bf16 = values[start:end].to(torch.float32).to(torch.bfloat16)
        f_bf16 = torch.exp2(scales[start:end].to(torch.float32) - 127.0).to(torch.bfloat16)
        w8_bf16 = (
            v8_bf16.reshape(chunk, k_blocks, 32) * f_bf16.unsqueeze(-1)
        ).reshape(chunk, columns)
        if not bool(torch.isfinite(w8_bf16).all().item()):
            raise ValueError(
                "certified LM head MXFP8 BF16 dequantization produced nonfinite weights"
            )
        w8 = w8_bf16.to(torch.float64)
        res_norm = (w - w8).square().sum(dim=-1).sqrt()
        w_norm = w.square().sum(dim=-1).sqrt()
        w8_norm = w8.square().sum(dim=-1).sqrt()
        b_f64 = 1.001 * (res_norm + float(columns) * (2.0 ** -21) * (w_norm + w8_norm))
        b_f32 = b_f64.to(torch.float32)
        up = torch.nextafter(b_f32, inf[:chunk])
        if (
            not bool(torch.isfinite(b_f64).all().item())
            or not bool(torch.isfinite(b_f32).all().item())
            or not bool(torch.isfinite(up).all().item())
        ):
            raise ValueError("certified LM head computed a nonfinite Cauchy-Schwarz bound")
        bounds[start:end].copy_(up)
    return bounds


def _cert_as_tensor(value, dtype, device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, dtype=dtype, device=device)


def cert_row_eligible(
    *,
    temperature,
    top_p,
    top_k,
    min_p,
    has_penalties,
    grammar_enabled,
    logprobs_requested,
    needs_full_z,
    cert_sampled,
):
    """Return per-row eligibility for the certified LM head pruning contract."""
    tensors = [
        value for value in (
            temperature, top_p, top_k, min_p, has_penalties, grammar_enabled,
            logprobs_requested, needs_full_z, cert_sampled,
        )
        if isinstance(value, torch.Tensor)
    ]
    device = tensors[0].device if tensors else torch.device("cpu")
    temp = _cert_as_tensor(temperature, torch.float32, device)
    top_p_t = _cert_as_tensor(top_p, torch.float32, device)
    top_k_t = _cert_as_tensor(top_k, torch.int32, device)
    min_p_t = _cert_as_tensor(min_p, torch.float32, device)
    penalties = _cert_as_tensor(has_penalties, torch.bool, device)
    grammar = _cert_as_tensor(grammar_enabled, torch.bool, device)
    logprobs = _cert_as_tensor(logprobs_requested, torch.bool, device)
    full_z = _cert_as_tensor(needs_full_z, torch.bool, device)
    sampled = _cert_as_tensor(cert_sampled, torch.bool, device)
    temp_finite = torch.isfinite(temp)
    greedy_ok = temp == 0.0
    sampled_ok = (
        sampled
        & temp_finite
        & (temp > 0.0)
        & (top_p_t == 1.0)
        & ((top_k_t == 0) | (top_k_t == -1))
        & (min_p_t == 0.0)
        & (~full_z)
    )
    return (~logprobs) & (~penalties) & (~grammar) & (greedy_ok | sampled_ok)


def derive_target_cert_rng(seeds, rng_generation, rng_offset, row_generations, step_positions):
    """Derive the exact target sampler Philox seed and counter for certified Gumbel coupling.

    Mirrors ``vocabulary_sampling`` target verification: bitcast the packed uint64 request
    seed to int64, XOR the target domain, and offset the counter only when the RNG
    generation matches the row generation.
    """
    tensors = [
        value for value in (seeds, rng_generation, rng_offset, row_generations, step_positions)
        if isinstance(value, torch.Tensor)
    ]
    device = tensors[0].device if tensors else torch.device("cpu")

    def _as_int64(value):
        if isinstance(value, torch.Tensor):
            t = value.to(device=device)
            if t.dtype == torch.uint64:
                t = t.contiguous().view(torch.int64)
            return t.to(torch.int64)
        return torch.as_tensor(value, dtype=torch.int64, device=device)

    seed_t = _as_int64(seeds)
    gen_t = _as_int64(rng_generation)
    off_t = _as_int64(rng_offset)
    row_gen_t = _as_int64(row_generations)
    pos_t = _as_int64(step_positions)
    cert_seed = seed_t ^ TARGET_RNG_DOMAIN
    base_offset = torch.where(gen_t == row_gen_t, off_t, torch.zeros_like(off_t))
    cert_pos = base_offset + pos_t
    return cert_seed, cert_pos


def _philox_mul32(a, b):
    """Return ``(low32, high32)`` of the unsigned 64-bit product of two uint32 tensors."""
    a0 = a & 0xFFFF
    a1 = (a >> 16) & 0xFFFF
    b0 = b & 0xFFFF
    b1 = (b >> 16) & 0xFFFF
    p00 = a0 * b0
    p01 = a0 * b1
    p10 = a1 * b0
    p11 = a1 * b1
    mid = p01 + p10 + (p00 >> 16)
    low = (p00 & 0xFFFF) + ((mid & 0xFFFF) << 16)
    high = p11 + (mid >> 16)
    return low & _CERT_PHILOX_MASK, high & _CERT_PHILOX_MASK


def cert_token_noise_cpu(seeds, positions, token_ids) -> torch.Tensor:
    """Pure-Torch Philox4x32-10 reproducing ``markov_sampling._token_noise`` on CPU."""
    if isinstance(seeds, torch.Tensor):
        device = seeds.device
    elif isinstance(positions, torch.Tensor):
        device = positions.device
    elif isinstance(token_ids, torch.Tensor):
        device = token_ids.device
    else:
        device = torch.device("cpu")
    seed_t = torch.as_tensor(seeds, dtype=torch.int64, device=device)
    pos_t = torch.as_tensor(positions, dtype=torch.int64, device=device)
    tok_t = torch.as_tensor(token_ids, dtype=torch.int64, device=device)
    seed_t, pos_t, tok_t = torch.broadcast_tensors(seed_t, pos_t, tok_t)
    mask = _CERT_PHILOX_MASK
    k0 = seed_t & mask
    k1 = (seed_t >> 32) & mask
    draw = pos_t
    c0 = tok_t & mask
    c1 = draw & mask
    c2 = (draw >> 32) & mask
    c3 = torch.full_like(c0, _GUMBEL_COUNTER_DOMAIN)
    for _ in range(10):
        p0_lo, p0_hi = _philox_mul32(c0, 0xD2511F53)
        p1_lo, p1_hi = _philox_mul32(c2, 0xCD9E8D57)
        c0 = (p1_hi ^ c1 ^ k0) & mask
        c1 = p1_lo
        c2 = (p0_hi ^ c3 ^ k1) & mask
        c3 = p0_lo
        k0 = (k0 + 0x9E3779B9) & mask
        k1 = (k1 + 0xBB67AE85) & mask
    bits = c0 & mask
    u = (
        (bits >> 16).to(torch.float32) * 65536.0
        + (bits & 0xFFFF).to(torch.float32)
        + 0.5
    ) * 2.3283064365386963e-10
    u = torch.clamp(u, max=0.9999999403953552)
    return -torch.log(-torch.log1p(-u))


@triton.jit
def _k_cert_lo(
    X,
    Coarse,
    Bounds,
    L2Norm,
    Temperature,
    Seeds,
    Positions,
    Eligible,
    Active,
    UseGumbel,
    XN,
    Cand,
    NScale,
    EpsArr,
    RowBad,
    K,
    LOCAL,
    VocabularyOffset,
    logical_vocab_size,
    BLOCK_K: tl.constexpr = 1024,
    BLOCK_V: tl.constexpr = 256,
    CERT: tl.constexpr = 1,
    HAS_L2_NORM: tl.constexpr = False,
    CAND_STRIDE: tl.constexpr = 4,
):
    """Compute per-row certified lower-bound candidates from coarse MXFP8 logits."""
    pid = tl.program_id(0)
    if HAS_L2_NORM:
        n_raw = tl.load(L2Norm + pid)
    else:
        amax = tl.zeros((), dtype=tl.float32)
        nonfinite_x = tl.full((), 0, tl.int32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            mask = kk < K
            xv = tl.load(X + pid.to(tl.int64) * K + kk, mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(xv), 0.0), 0))
            bad_x = mask & ((xv != xv) | (tl.abs(xv) == float("inf")))
            nonfinite_x = tl.maximum(nonfinite_x, tl.sum(bad_x.to(tl.int32), 0))
        m_finite = ((amax == amax) & (amax < float("inf"))) & (nonfinite_x == 0)
        m_pos = m_finite & (amax > 0.0)
        safe_m = tl.where(m_pos, amax, 1.0)
        acc = tl.zeros((), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            mask = kk < K
            xv = tl.load(X + pid.to(tl.int64) * K + kk, mask, other=0.0).to(tl.float32)
            scaled = tl.where(mask & m_pos, xv / safe_m, 0.0)
            acc += tl.sum(scaled * scaled, 0)
        n_raw = tl.where(m_finite, tl.where(m_pos, amax * tl.sqrt(acc), 0.0), float("inf"))
    n_b = 1.001 * n_raw
    tl.store(XN + pid, n_b)
    temp = tl.load(Temperature + pid)
    if CERT == 2:
        use_gum = tl.load(UseGumbel + pid) != 0
        safe_temp = tl.where(temp > 0.0, temp, 1.0)
        inv_t = tl.where(use_gum, tl.div_rn(1.0, safe_temp), 1.0)
    else:
        use_gum = False
        inv_t = 1.0
    nscale = n_b * inv_t * 1.0001
    eps = tl.where(use_gum, tl.maximum(2e-3, 2e-3 * inv_t), 1e-3)
    active = tl.load(Active + pid) != 0
    eligible = tl.load(Eligible + pid) != 0
    nonfinite = (
        (n_b != n_b)
        | (tl.abs(n_b) == float("inf"))
        | (nscale != nscale)
        | (tl.abs(nscale) == float("inf"))
    )
    tl.store(NScale + pid, nscale)
    tl.store(EpsArr + pid, eps)
    seed = tl.load(Seeds + pid)
    pos = tl.load(Positions + pid)
    cand = tl.full((), -float("inf"), tl.float32)
    coarse_bad = tl.full((), 0, tl.int32)
    vocab_offset = tl.load(VocabularyOffset).to(tl.int64)
    for v0 in range(0, LOCAL, BLOCK_V):
        vv = v0 + tl.arange(0, BLOCK_V)
        vmask = vv < LOCAL
        global_id = vocab_offset + vv
        valid_tok = vmask & (global_id < logical_vocab_size)
        c = tl.load(Coarse + pid.to(tl.int64) * LOCAL + vv, vmask, other=-float("inf")).to(tl.float32)
        s = c
        if CERT == 2:
            if use_gum:
                noise = _token_noise(seed, pos, global_id)
                s = c * inv_t + noise
        bad_c = valid_tok & (
            (c != c)
            | (tl.abs(c) == float("inf"))
            | (s != s)
            | (tl.abs(s) == float("inf"))
        )
        coarse_bad = tl.maximum(coarse_bad, tl.sum(bad_c.to(tl.int32), 0))
        s = tl.where(valid_tok, s, -float("inf"))
        b = tl.load(Bounds + vv, vmask, other=0.0).to(tl.float32)
        lower = tl.where(valid_tok, s - nscale * b, -float("inf"))
        tile_max = tl.max(lower, 0)
        cand = tl.maximum(cand, tile_max)
    cand = cand - eps
    row_bad = active & ((~eligible) | nonfinite | (coarse_bad != 0))
    cand = tl.where(active & (~row_bad), cand, -float("inf"))
    tl.store(RowBad + pid, tl.where(row_bad, 1, 0))
    cand_base = Cand + pid.to(tl.int64) * CAND_STRIDE
    tl.store(cand_base, cand)
    if CAND_STRIDE >= 2:
        tl.store(cand_base + 1, tl.where(row_bad, 1.0, 0.0))


@triton.jit
def _k_cert_mask(
    Coarse,
    Bounds,
    XN,
    Temperature,
    Seeds,
    Positions,
    Thresh,
    NScale,
    EpsArr,
    ForceAll,
    Active,
    UseGumbel,
    CtaMask,
    Out,
    LOCAL,
    VocabularyOffset,
    logical_vocab_size,
    BLOCK_V: tl.constexpr = 256,
    TILE_N: tl.constexpr = 16,
    CERT: tl.constexpr = 1,
    ROWS: tl.constexpr = 1,
):
    """Fail-closed per-tile vocabulary mask and -inf initialization with one writer per tile."""
    tile_group = tl.program_id(0)
    all_tiles = tl.load(ForceAll) != 0
    vv = tile_group * BLOCK_V + tl.arange(0, BLOCK_V)
    vmask = vv < LOCAL
    vocab_offset = tl.load(VocabularyOffset).to(tl.int64)
    global_id = vocab_offset + vv
    valid_tok = vmask & (global_id < logical_vocab_size)
    b = tl.load(Bounds + vv, vmask, other=0.0).to(tl.float32)
    tile_keep = tl.zeros((BLOCK_V // TILE_N,), dtype=tl.int32)
    for r in tl.static_range(ROWS):
        tl.store(
            Out + r * LOCAL + vv,
            tl.full((BLOCK_V,), -float("inf"), tl.float32),
            vmask,
        )
        row_active = tl.load(Active + r) != 0
        thresh_r = tl.load(Thresh + r)
        n_b_r = tl.load(XN + r)
        nscale_r = tl.load(NScale + r)
        eps_r = tl.load(EpsArr + r)
        temp_r = tl.load(Temperature + r)
        if CERT == 2:
            use_gum_r = tl.load(UseGumbel + r) != 0
            safe_temp_r = tl.where(temp_r > 0.0, temp_r, 1.0)
            inv_t_r = tl.where(use_gum_r, tl.div_rn(1.0, safe_temp_r), 1.0)
        else:
            use_gum_r = False
            inv_t_r = 1.0
        c = tl.load(Coarse + r * LOCAL + vv, vmask, other=-float("inf")).to(tl.float32)
        s_r = c
        if CERT == 2:
            if use_gum_r:
                seed_r = tl.load(Seeds + r)
                pos_r = tl.load(Positions + r)
                noise_r = _token_noise(seed_r, pos_r, global_id)
                s_r = c * inv_t_r + noise_r
        upper_r = s_r + nscale_r * b
        finite_r = (
            (tl.abs(thresh_r) < float("inf"))
            & (tl.abs(n_b_r) < float("inf"))
            & (tl.abs(nscale_r) < float("inf"))
        )
        c_finite = (
            (c == c)
            & (tl.abs(c) < float("inf"))
            & (s_r == s_r)
            & (tl.abs(s_r) < float("inf"))
        )
        prune_keep = valid_tok & ((~c_finite) | (~((upper_r + eps_r) < thresh_r)))
        row_keep = (finite_r & prune_keep) | ((~finite_r) & vmask)
        keep_r = (all_tiles & vmask) | ((~all_tiles) & row_active & row_keep)
        grouped = tl.reshape(keep_r.to(tl.int32), (BLOCK_V // TILE_N, TILE_N))
        tile_keep = tile_keep | (tl.max(grouped, axis=1) != 0).to(tl.int32)
    ntiles = LOCAL // TILE_N
    tile_idx = tile_group * (BLOCK_V // TILE_N) + tl.arange(0, BLOCK_V // TILE_N)
    tl.store(CtaMask + tile_idx, (tile_keep != 0).to(tl.uint8), tile_idx < ntiles)

def _cert_context_tensor(value, rows, dtype, device, *, default):
    if value is None:
        value = default
    if isinstance(value, torch.Tensor):
        if value.device != device:
            raise ValueError("certified LM head context tensors must share the source device")
        t = value.to(dtype=dtype)
    else:
        t = torch.as_tensor(value, dtype=dtype, device=device)
    if t.ndim == 0:
        t = t.reshape(1).expand(rows)
    elif t.ndim != 1 or int(t.shape[0]) != rows:
        raise ValueError(f"certified LM head context tensor must have shape ({rows},), got {tuple(t.shape)}")
    return t


def _cert_context_row_tensors(
    rows,
    device,
    *,
    temperature,
    seeds,
    positions,
    cert_sampled,
):
    temp = _cert_context_tensor(temperature, rows, torch.float32, device, default=0.0)
    seeds_t = _cert_context_tensor(seeds, rows, torch.int64, device, default=0)
    pos_t = _cert_context_tensor(positions, rows, torch.int64, device, default=0)
    sampled = _cert_context_tensor(cert_sampled, rows, torch.bool, device, default=False)
    use_gum = (temp > 0.0) & sampled
    safe_temp = torch.where(use_gum, temp, torch.ones_like(temp))
    inv_t = torch.where(use_gum, torch.reciprocal(safe_temp), torch.ones_like(temp))
    eps = torch.where(
        use_gum,
        torch.maximum(torch.full_like(temp, 2e-3), 2e-3 * inv_t),
        torch.full_like(temp, 1e-3),
    )
    return temp, seeds_t, pos_t, sampled, use_gum, inv_t, eps


def _cert_scaled_l2_norm_fp32_rows(x: torch.Tensor) -> torch.Tensor:
    """Range-safe scaled-max FP32 L2 norm matching the fused Triton reduction."""
    y = x.to(torch.float32)
    m = y.abs().amax(dim=-1)
    finite = torch.isfinite(m)
    positive = finite & (m > 0.0)
    safe_m = torch.where(positive, m, torch.ones_like(m))
    scaled = torch.where(positive[:, None], y / safe_m[:, None], torch.zeros_like(y))
    return torch.where(
        finite,
        torch.where(positive, m * torch.sqrt(scaled.square().sum(dim=-1)), torch.zeros_like(m)),
        torch.full_like(m, float("inf")),
    )


def _cert_resolve_logical_vocab_size(logical_vocab_size, vocab_offset, local_vocab):
    if logical_vocab_size is None:
        return int(vocab_offset) + int(local_vocab)
    if type(logical_vocab_size) is not int or logical_vocab_size < 1:
        raise ValueError(
            f"certified LM head logical_vocab_size must be a positive integer, got {logical_vocab_size!r}"
        )
    return int(logical_vocab_size)


def _cert_active_tensor(rows, device, active):
    if active is None:
        return torch.ones((rows,), dtype=torch.bool, device=device)
    t = torch.as_tensor(active, device=device, dtype=torch.bool)
    if t.ndim == 0:
        t = t.reshape(1).expand(rows)
    elif t.shape != (rows,):
        raise ValueError(f"certified LM head active must have shape ({rows},), got {tuple(t.shape)}")
    return t


def _cert_compute_xn(coarse, l2_norm, x, l2_norm_factor=1.001):
    rows = int(coarse.shape[0])
    device = coarse.device
    if l2_norm is not None:
        t = torch.as_tensor(l2_norm, dtype=torch.float32, device=device)
        if t.shape != (rows,):
            raise ValueError(f"certified LM head l2_norm must have shape ({rows},), got {tuple(t.shape)}")
        return l2_norm_factor * t.to(torch.float32)
    if x is None:
        raise ValueError("certified LM head candidate computation requires l2_norm or x")
    if x.shape[0] != rows:
        raise ValueError("certified LM head source rows must match coarse logits rows")
    return l2_norm_factor * _cert_scaled_l2_norm_fp32_rows(x)


def _cert_scores(coarse, *, temperature, seeds, positions, vocab_offset, cert_sampled, noise_fn, rows):
    device = coarse.device
    temp, seeds_t, pos_t, sampled, use_gum, inv_t, eps = _cert_context_row_tensors(
        rows,
        device,
        temperature=temperature,
        seeds=seeds,
        positions=positions,
        cert_sampled=cert_sampled,
    )
    coarse_f = coarse.to(torch.float32)
    scores = coarse_f * inv_t[:, None]
    if bool(use_gum.any()):
        local_vocab = int(coarse.shape[1])
        token_ids = torch.arange(local_vocab, dtype=torch.int64, device=device) + int(vocab_offset)
        fn = cert_token_noise_cpu if noise_fn is None else noise_fn
        noise = fn(seeds_t[:, None], pos_t[:, None], token_ids[None, :])
        noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
        if noise.shape != (rows, local_vocab):
            noise = torch.broadcast_to(noise, (rows, local_vocab))
        scores = torch.where(use_gum[:, None], scores + noise, coarse_f)
    else:
        scores = coarse_f
    return scores, temp, seeds_t, pos_t, sampled, use_gum, inv_t, eps


def _cert_eligible_tensor(
    rows,
    device,
    *,
    eligible,
    temperature,
    top_p,
    top_k,
    min_p,
    has_penalties,
    grammar_enabled,
    logprobs_requested,
    needs_full_z,
    cert_sampled,
):
    if eligible is not None:
        t = torch.as_tensor(eligible, device=device, dtype=torch.bool)
        if t.ndim == 0:
            t = t.reshape(1).expand(rows)
        if t.shape != (rows,):
            raise ValueError(f"certified LM head eligible must have shape ({rows},)")
        return t
    return cert_row_eligible(
        temperature=_cert_context_tensor(temperature, rows, torch.float32, device, default=0.0),
        top_p=_cert_context_tensor(top_p, rows, torch.float32, device, default=1.0),
        top_k=_cert_context_tensor(top_k, rows, torch.int32, device, default=0),
        min_p=_cert_context_tensor(min_p, rows, torch.float32, device, default=0.0),
        has_penalties=_cert_context_tensor(has_penalties, rows, torch.bool, device, default=False),
        grammar_enabled=_cert_context_tensor(grammar_enabled, rows, torch.bool, device, default=False),
        logprobs_requested=_cert_context_tensor(logprobs_requested, rows, torch.bool, device, default=False),
        needs_full_z=_cert_context_tensor(needs_full_z, rows, torch.bool, device, default=False),
        cert_sampled=_cert_context_tensor(cert_sampled, rows, torch.bool, device, default=False),
    )


def cert_compute_local_candidates(
    coarse,
    bounds,
    *,
    l2_norm=None,
    x=None,
    eligible=None,
    temperature=None,
    seeds=None,
    positions=None,
    vocab_offset=0,
    cert_sampled=True,
    force_all=False,
    noise_fn=None,
    top_p=None,
    top_k=None,
    min_p=None,
    has_penalties=None,
    grammar_enabled=None,
    logprobs_requested=None,
    needs_full_z=None,
    logical_vocab_size=None,
    active=None,
    l2_norm_factor=1.001,
):
    """Pure-PyTorch CPU reference for ``_k_cert_lo``."""
    if not isinstance(coarse, torch.Tensor) or coarse.ndim != 2:
        raise ValueError("certified LM head coarse logits must be a 2D tensor")
    rows = int(coarse.shape[0])
    if int(coarse.shape[1]) <= 0:
        raise ValueError("certified LM head coarse logits require a positive local vocabulary")
    bounds_f = torch.as_tensor(bounds, device=coarse.device, dtype=torch.float32)
    if bounds_f.ndim != 1 or int(bounds_f.shape[0]) != int(coarse.shape[1]):
        raise ValueError("certified LM head bounds must have shape [local_vocab]")
    logical_vocab_size = _cert_resolve_logical_vocab_size(
        logical_vocab_size, vocab_offset, int(coarse.shape[1])
    )
    xn = _cert_compute_xn(coarse, l2_norm, x, l2_norm_factor)
    scores, temp, seeds_t, pos_t, sampled, use_gum, inv_t, eps = _cert_scores(
        coarse,
        temperature=temperature,
        seeds=seeds,
        positions=positions,
        vocab_offset=vocab_offset,
        cert_sampled=cert_sampled,
        noise_fn=noise_fn,
        rows=rows,
    )
    eligible_t = _cert_eligible_tensor(
        rows,
        coarse.device,
        eligible=eligible,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        has_penalties=has_penalties,
        grammar_enabled=grammar_enabled,
        logprobs_requested=logprobs_requested,
        needs_full_z=needs_full_z,
        cert_sampled=cert_sampled,
    )
    active_t = _cert_active_tensor(rows, coarse.device, active)
    local_vocab = int(coarse.shape[1])
    valid_tok = (
        torch.arange(local_vocab, dtype=torch.int64, device=coarse.device) + int(vocab_offset)
    ) < logical_vocab_size
    coarse_f = coarse.to(torch.float32)
    coarse_bad = (
        ((~torch.isfinite(coarse_f)) | (~torch.isfinite(scores))) & valid_tok[None, :]
    ).any(dim=-1)
    scores = torch.where(valid_tok[None, :], scores, torch.full_like(scores, -float("inf")))
    nscale = xn * inv_t * 1.0001
    nonfinite = (~torch.isfinite(xn)) | (~torch.isfinite(nscale))
    row_bad = active_t & ((~eligible_t) | nonfinite | coarse_bad)
    if force_all:
        row_bad = active_t
    lower = torch.where(
        valid_tok[None, :],
        scores - nscale[:, None] * bounds_f[None, :],
        torch.full_like(scores, -float("inf")),
    )
    candidates = lower.amax(dim=-1) - eps
    candidates = torch.where(
        active_t & (~row_bad), candidates, torch.full_like(candidates, -float("inf"))
    )
    force = bool(force_all) or bool((row_bad & active_t).any().item())
    return {
        "xn": xn,
        "nscale": nscale,
        "eps": eps,
        "candidates": candidates,
        "force_all": force,
        "eligible": eligible_t,
        "row_bad": row_bad,
        "temperature": temp,
        "seeds": seeds_t,
        "positions": pos_t,
        "cert_sampled": sampled,
        "use_gum": use_gum,
        "inv_t": inv_t,
        "scores": scores,
    }


def cert_compute_cta_mask(
    coarse,
    bounds,
    *,
    l2_norm=None,
    x=None,
    thresh,
    temperature=None,
    seeds=None,
    positions=None,
    vocab_offset=0,
    cert_sampled=True,
    force_all=False,
    eligible=None,
    noise_fn=None,
    xn=None,
    nscale=None,
    eps=None,
    top_p=None,
    top_k=None,
    min_p=None,
    has_penalties=None,
    grammar_enabled=None,
    logprobs_requested=None,
    needs_full_z=None,
    logical_vocab_size=None,
    active=None,
    l2_norm_factor=1.001,
):
    """Pure-PyTorch CPU reference for ``_k_cert_mask`` returning the uint8 CTA mask."""
    if not isinstance(coarse, torch.Tensor) or coarse.ndim != 2:
        raise ValueError("certified LM head coarse logits must be a 2D tensor")
    rows, local_vocab = map(int, coarse.shape)
    if local_vocab % CERT_TILE_N:
        raise ValueError("certified LM head local vocabulary must be divisible by 16")
    logical_vocab_size = _cert_resolve_logical_vocab_size(
        logical_vocab_size, vocab_offset, local_vocab
    )
    device = coarse.device
    bounds_f = torch.as_tensor(bounds, device=device, dtype=torch.float32)
    if bounds_f.ndim != 1 or int(bounds_f.shape[0]) != local_vocab:
        raise ValueError("certified LM head bounds must have shape [local_vocab]")
    thresh_t = torch.as_tensor(thresh, device=device, dtype=torch.float32)
    if thresh_t.ndim == 2 and int(thresh_t.shape[0]) == rows:
        thresh_t = thresh_t.amax(dim=-1)
    if thresh_t.shape != (rows,):
        raise ValueError(f"certified LM head threshold must have shape ({rows},)")
    eligible_t = _cert_eligible_tensor(
        rows,
        device,
        eligible=eligible,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        has_penalties=has_penalties,
        grammar_enabled=grammar_enabled,
        logprobs_requested=logprobs_requested,
        needs_full_z=needs_full_z,
        cert_sampled=cert_sampled,
    )
    active_t = _cert_active_tensor(rows, device, active)
    if xn is None or nscale is None or eps is None:
        local = cert_compute_local_candidates(
            coarse,
            bounds_f,
            l2_norm=l2_norm,
            x=x,
            eligible=eligible_t,
            temperature=temperature,
            seeds=seeds,
            positions=positions,
            vocab_offset=vocab_offset,
            cert_sampled=cert_sampled,
            force_all=force_all,
            noise_fn=noise_fn,
            logical_vocab_size=logical_vocab_size,
            active=active_t,
            l2_norm_factor=l2_norm_factor,
        )
        xn = local["xn"]
        nscale = local["nscale"]
        eps = local["eps"]
        force_all = bool(force_all) or local["force_all"]
    else:
        xn = torch.as_tensor(xn, device=device, dtype=torch.float32)
        nscale = torch.as_tensor(nscale, device=device, dtype=torch.float32)
        eps = torch.as_tensor(eps, device=device, dtype=torch.float32)
    scores, _, _, _, _, use_gum, _, _ = _cert_scores(
        coarse,
        temperature=temperature,
        seeds=seeds,
        positions=positions,
        vocab_offset=vocab_offset,
        cert_sampled=cert_sampled,
        noise_fn=noise_fn,
        rows=rows,
    )
    valid_tok = (
        torch.arange(local_vocab, dtype=torch.int64, device=device) + int(vocab_offset)
    ) < logical_vocab_size
    upper = scores + nscale[:, None] * bounds_f[None, :]
    finite_row = torch.isfinite(thresh_t) & torch.isfinite(xn) & torch.isfinite(nscale)
    coarse_finite = torch.isfinite(coarse.to(torch.float32)) & torch.isfinite(scores)
    prune_keep = valid_tok[None, :] & (
        (~coarse_finite) | (~((upper + eps[:, None]) < thresh_t[:, None]))
    )
    physical = torch.ones_like(prune_keep)
    row_keep = torch.where(finite_row[:, None], prune_keep, physical)
    if bool(force_all):
        keep = physical
    else:
        keep = active_t[:, None] & row_keep
    tiles = local_vocab // CERT_TILE_N
    mask = keep.reshape(rows, tiles, CERT_TILE_N).any(dim=(0, 2)).to(torch.uint8)
    return mask


def cert_prune_and_verify(
    true_logits,
    coarse_logits,
    bounds,
    *,
    l2_norm=None,
    x=None,
    temperature=None,
    seeds=None,
    positions=None,
    top_p=None,
    top_k=None,
    min_p=None,
    has_penalties=None,
    grammar_enabled=None,
    logprobs_requested=None,
    needs_full_z=None,
    cert_sampled=True,
    eligible=None,
    force_all=False,
    noise_fn=None,
    vocab_offset=0,
    logical_vocab_size=None,
    l2_norm_factor=1.001,
):
    """Pure-PyTorch reference for the complete certified pruning + masked verification pipeline."""
    coarse_list = [coarse_logits] if isinstance(coarse_logits, torch.Tensor) else list(coarse_logits)
    true_list = [true_logits] if isinstance(true_logits, torch.Tensor) else list(true_logits)
    if not coarse_list or len(coarse_list) != len(true_list):
        raise ValueError("certified verification requires matching per-rank logits lists")
    world = len(coarse_list)
    first_coarse = coarse_list[0]
    if not isinstance(first_coarse, torch.Tensor) or first_coarse.ndim != 2:
        raise ValueError("certified verification requires 2D coarse logits per rank")
    rows, local_vocab = map(int, first_coarse.shape)
    if local_vocab % CERT_TILE_N:
        raise ValueError("certified verification requires local vocabulary divisible by 16")
    device = first_coarse.device
    if isinstance(bounds, (list, tuple)):
        if len(bounds) != world:
            raise ValueError("certified verification bounds list must match world size")
        bounds_list = [torch.as_tensor(b, device=device, dtype=torch.float32) for b in bounds]
    else:
        base = torch.as_tensor(bounds, device=device, dtype=torch.float32)
        bounds_list = [base] * world
    if isinstance(l2_norm, (list, tuple)):
        if len(l2_norm) != world:
            raise ValueError("certified verification l2_norm list must match world size")
        l2_list = list(l2_norm)
    else:
        l2_list = [l2_norm] * world
    if isinstance(x, (list, tuple)):
        if len(x) != world:
            raise ValueError("certified verification x list must match world size")
        x_list = list(x)
    else:
        x_list = [x] * world
    if isinstance(eligible, (list, tuple)):
        if len(eligible) != world:
            raise ValueError("certified verification eligible list must match world size")
        elig_list = list(eligible)
    else:
        elig_list = [eligible] * world
    if isinstance(temperature, (list, tuple)):
        if len(temperature) != world:
            raise ValueError("certified verification temperature list must match world size")
        temp_list = list(temperature)
    else:
        temp_list = [temperature] * world
    if isinstance(seeds, (list, tuple)):
        seeds_list = list(seeds) if len(seeds) == world else [seeds] * world
    else:
        seeds_list = [seeds] * world
    if isinstance(positions, (list, tuple)):
        pos_list = list(positions) if len(positions) == world else [positions] * world
    else:
        pos_list = [positions] * world
    if isinstance(vocab_offset, (list, tuple)):
        if len(vocab_offset) != world:
            raise ValueError("certified verification vocab_offset list must match world size")
        offset_list = list(vocab_offset)
    else:
        offset_list = [int(vocab_offset) + rank * local_vocab for rank in range(world)]
    if logical_vocab_size is None:
        logical_vocab_size = world * local_vocab
    if type(logical_vocab_size) is not int or logical_vocab_size < 1:
        raise ValueError(
            f"certified verification logical_vocab_size must be a positive integer, got {logical_vocab_size!r}"
        )
    local_results = []
    for rank in range(world):
        local_results.append(
            cert_compute_local_candidates(
                coarse_list[rank],
                bounds_list[rank],
                l2_norm=l2_list[rank],
                x=x_list[rank],
                eligible=elig_list[rank],
                temperature=temp_list[rank],
                seeds=seeds_list[rank],
                positions=pos_list[rank],
                vocab_offset=offset_list[rank],
                cert_sampled=cert_sampled,
                force_all=force_all,
                noise_fn=noise_fn,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                has_penalties=has_penalties,
                grammar_enabled=grammar_enabled,
                logprobs_requested=logprobs_requested,
                needs_full_z=needs_full_z,
                logical_vocab_size=logical_vocab_size,
                l2_norm_factor=l2_norm_factor,
            )
        )
    global_force = any(result["force_all"] for result in local_results)
    thresholds = torch.stack([result["candidates"] for result in local_results], dim=0).amax(dim=0)
    masks = []
    full_scores = []
    masked_scores = []
    masked_logits = []
    nan_count = 0
    for rank in range(world):
        result = local_results[rank]
        mask = cert_compute_cta_mask(
            coarse_list[rank],
            bounds_list[rank],
            l2_norm=l2_list[rank],
            x=x_list[rank],
            thresh=thresholds,
            temperature=temp_list[rank],
            seeds=seeds_list[rank],
            positions=pos_list[rank],
            vocab_offset=offset_list[rank],
            cert_sampled=cert_sampled,
            force_all=global_force,
            eligible=result["eligible"],
            noise_fn=noise_fn,
            xn=result["xn"],
            nscale=result["nscale"],
            eps=result["eps"],
            logical_vocab_size=logical_vocab_size,
            l2_norm_factor=l2_norm_factor,
        )
        masks.append(mask)
        true_r = torch.as_tensor(true_list[rank], device=device, dtype=torch.float32)
        if true_r.shape != (rows, local_vocab):
            raise ValueError("certified verification true logits must match coarse geometry")
        temp, seeds_t, pos_t, sampled, use_gum, inv_t, _ = _cert_context_row_tensors(
            rows,
            device,
            temperature=temp_list[rank],
            seeds=seeds_list[rank],
            positions=pos_list[rank],
            cert_sampled=cert_sampled,
        )
        if bool(use_gum.any()):
            token_ids = (
                torch.arange(local_vocab, dtype=torch.int64, device=device)
                + offset_list[rank]
            )
            fn = cert_token_noise_cpu if noise_fn is None else noise_fn
            noise = fn(seeds_t[:, None], pos_t[:, None], token_ids[None, :])
            noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
            if noise.shape != (rows, local_vocab):
                noise = torch.broadcast_to(noise, (rows, local_vocab))
            scores_r = torch.where(
                use_gum[:, None], true_r * inv_t[:, None] + noise, true_r
            )
        else:
            scores_r = true_r
        valid_local = (
            torch.arange(local_vocab, dtype=torch.int64, device=device) + offset_list[rank]
        ) < logical_vocab_size
        scores_r = torch.where(
            valid_local[None, :], scores_r, torch.full_like(scores_r, -float("inf"))
        )
        mask_bool = mask.to(torch.bool).repeat_interleave(CERT_TILE_N)
        masked_r = torch.where(mask_bool[None, :], scores_r, torch.full_like(scores_r, -float("inf")))
        nan_count += int(torch.isnan(scores_r).sum().item())
        nan_count += int(torch.isnan(masked_r).sum().item())
        nan_count += int(torch.isnan(mask.to(torch.float32)).sum().item())
        full_scores.append(scores_r)
        masked_scores.append(masked_r)
        masked_logits.append(
            torch.where(
                mask_bool[None, :] & valid_local[None, :],
                true_r,
                torch.full_like(true_r, -float("inf")),
            )
        )
    full_all = torch.cat(full_scores, dim=1)
    masked_all = torch.cat(masked_scores, dim=1)
    full_winner = full_all.argmax(dim=1)
    masked_winner = masked_all.argmax(dim=1)
    matches = full_winner == masked_winner
    return {
        "winner": masked_winner,
        "full_winner": full_winner,
        "matches": matches,
        "mismatches": int((~matches).sum().item()),
        "nan_count": nan_count,
        "force_all": global_force,
        "masks": tuple(masks),
        "masked_logits": tuple(masked_logits),
        "full_scores": tuple(full_scores),
        "thresholds": thresholds,
        "local_results": tuple(local_results),
        "eligible": all(bool(r["eligible"].all().item()) for r in local_results),
    }



@dataclass(frozen=True)
class CertifiedSamplingContext:
    """Device-resident certified-head sampling context; no host sync or Python branching."""

    temperature: torch.Tensor   # FP32 [rows]
    seeds: torch.Tensor         # int64 [rows] (target-domain seed when use_gumbel=1)
    positions: torch.Tensor     # int64 [rows] (offset + step when use_gumbel=1)
    active: torch.Tensor        # int32 [rows] (1 for a live physical head row)
    eligible: torch.Tensor      # int32 [rows] (1 if live row satisfies the pruning contract)
    use_gumbel: torch.Tensor    # int32 [rows] (1 for CERT=2 Gumbel-coupled T>0, 0 for greedy)
    force_all: torch.Tensor     # int32 [1] (1 forces the full physical GEMV)


_CERT_TARGET_RNG_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)


@triton.jit
def _k_build_cert_context(
    Slots,
    Generations,
    LiveRows,
    StateGeneration,
    StateStatus,
    StateSeed,
    StateConsumedTokens,
    StateParameters,
    StateTopK,
    StateGrammarEnabled,
    SampleEnabled,
    TokenLimits,
    QueryStartLoc,
    Lengths,
    RngGeneration,
    RngOffset,
    LogprobsRequested,
    GrammarRowMask,
    RowOffsets,
    TemperatureOut,
    SeedsOut,
    PositionsOut,
    ActiveOut,
    EligibleOut,
    UseGumbelOut,
    ForceAllOut,
    CAPACITY: tl.constexpr,
    HEAD_ROWS: tl.constexpr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    COMPACT_HEAD: tl.constexpr,
    CAN_GUMBEL: tl.constexpr,
    HAS_SAMPLE_ENABLED: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    HAS_RNG: tl.constexpr,
    HAS_LOGPROBS: tl.constexpr,
    HAS_GRAMMAR_ROW_MASK: tl.constexpr,
    HAS_ROW_OFFSETS: tl.constexpr,
    MAX_PACKED_ROWS: tl.constexpr,
    USE_CONSUMED_POS: tl.constexpr = False,
):
    """Build device-resident per-physical-row certification context from live request state."""
    live_rows = tl.load(LiveRows).to(tl.int64)
    live_ok = (live_rows > 0) & (live_rows <= BATCH)
    any_bad_active = tl.full((), 0, tl.int32)
    for p in tl.static_range(HEAD_ROWS):
        if COMPACT_HEAD:
            req = tl.full((), 0, tl.int32)
            step = tl.full((), 0, tl.int64)
            found_i = tl.full((), 0, tl.int32)
            for r in tl.static_range(BATCH):
                start = tl.load(QueryStartLoc + r).to(tl.int64)
                length = tl.load(Lengths + r).to(tl.int64)
                match = (found_i == 0) & (p >= start) & (p < start + length)
                req = tl.where(match, r, req)
                step = tl.where(match, p - start, step)
                found_i = tl.where(match, 1, found_i)
            found = found_i != 0
        else:
            req = tl.full((), p // WIDTH, tl.int32)
            step = tl.full((), p % WIDTH, tl.int64)
            found = req < BATCH
        safe_req = tl.minimum(tl.maximum(req, 0), BATCH - 1)
        slot = tl.load(Slots + safe_req).to(tl.int64)
        safe_slot = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        selected = (
            found
            & live_ok
            & (safe_req.to(tl.int64) < live_rows)
            & (slot >= 0)
            & (slot < CAPACITY)
            & (tl.load(StateGeneration + safe_slot) == tl.load(Generations + safe_req).to(tl.int64))
        )
        sharing = tl.full((), 0, tl.int32)
        for r in tl.static_range(BATCH):
            other_slot = tl.load(Slots + r).to(tl.int64)
            other_safe = tl.minimum(tl.maximum(other_slot, 0), CAPACITY - 1)
            other_sel = (
                live_ok
                & (r < live_rows)
                & (other_slot >= 0)
                & (other_slot < CAPACITY)
                & (tl.load(StateGeneration + other_safe) == tl.load(Generations + r).to(tl.int64))
            )
            sharing += (other_sel & (other_slot == slot)).to(tl.int32)
        active = selected & (sharing == 1) & (tl.load(StateStatus + safe_slot) == 1)
        if HAS_SAMPLE_ENABLED:
            active = active & (tl.load(SampleEnabled + safe_req) != 0)
        if HAS_TOKEN_LIMITS:
            limit = tl.load(TokenLimits + safe_req).to(tl.int64)
            active = active & (step < limit)
        params_base = safe_slot * 6
        temp = tl.load(StateParameters + params_base).to(tl.float32)
        top_p = tl.load(StateParameters + params_base + 1).to(tl.float32)
        min_p = tl.load(StateParameters + params_base + 2).to(tl.float32)
        repeat = tl.load(StateParameters + params_base + 3).to(tl.float32)
        presence_bits = tl.load(StateParameters + params_base + 4).to(tl.int32, bitcast=True)
        frequency_bits = tl.load(StateParameters + params_base + 5).to(tl.int32, bitcast=True)
        top_k = tl.load(StateTopK + safe_slot)
        has_penalties = (repeat != 1.0) | (presence_bits != 0) | (frequency_bits != 0)
        grammar_enabled = tl.load(StateGrammarEnabled + safe_slot) != 0
        if HAS_GRAMMAR_ROW_MASK:
            if HAS_ROW_OFFSETS:
                base_row = tl.load(RowOffsets + safe_req).to(tl.int64)
            else:
                base_row = safe_req.to(tl.int64) * WIDTH
            packed_row = base_row + step
            in_range = (packed_row >= 0) & (packed_row < MAX_PACKED_ROWS)
            safe_packed = tl.minimum(tl.maximum(packed_row, 0), MAX_PACKED_ROWS - 1)
            rmi = tl.load(GrammarRowMask + safe_packed).to(tl.int64)
            rmi = tl.where(in_range, rmi, -1)
            grammar = grammar_enabled | (rmi >= 0)
        else:
            grammar = grammar_enabled
        if HAS_LOGPROBS:
            logprobs_flag = tl.load(LogprobsRequested + safe_slot) != 0
        else:
            logprobs_flag = tl.full((), 0, tl.int32) != 0
        temp_finite = (temp == temp) & (tl.abs(temp) < float("inf"))
        no_filters = (top_p == 1.0) & ((top_k == 0) | (top_k == -1)) & (min_p == 0.0)
        base_ok = (~has_penalties) & (~grammar) & (~logprobs_flag) & temp_finite
        greedy_ok = temp == 0.0
        if CAN_GUMBEL:
            eligible = active & base_ok & (greedy_ok | ((temp > 0.0) & no_filters))
            use_gumb = active & temp_finite & (temp > 0.0)
        else:
            eligible = active & base_ok & greedy_ok
            use_gumb = tl.full((), 0, tl.int32) != 0
        zero_i64 = tl.full((), 0, tl.int64)
        seed_val = zero_i64
        pos_val = zero_i64
        if USE_CONSUMED_POS:
            raw_seed = tl.load(StateSeed + safe_slot)
            cert_seed = raw_seed.to(tl.int64) ^ _CERT_TARGET_RNG_DOMAIN
            consumed = tl.load(StateConsumedTokens + safe_slot).to(tl.int64)
            cert_pos = consumed + step
            seed_val = tl.where(active, cert_seed, zero_i64)
            pos_val = tl.where(active, cert_pos, zero_i64)
        elif HAS_RNG:
            raw_seed = tl.load(StateSeed + safe_slot)
            cert_seed = raw_seed.to(tl.int64) ^ _CERT_TARGET_RNG_DOMAIN
            rng_gen = tl.load(RngGeneration + safe_slot).to(tl.int64)
            rng_off = tl.load(RngOffset + safe_slot).to(tl.int64)
            row_gen = tl.load(Generations + safe_req).to(tl.int64)
            base_offset = tl.where(rng_gen == row_gen, rng_off, zero_i64)
            cert_pos = base_offset + step
            seed_val = tl.where(active, cert_seed, zero_i64)
            pos_val = tl.where(active, cert_pos, zero_i64)
        tl.store(TemperatureOut + p, tl.where(active, temp, 0.0))
        tl.store(SeedsOut + p, seed_val)
        tl.store(PositionsOut + p, pos_val)
        tl.store(ActiveOut + p, active.to(tl.int32))
        tl.store(EligibleOut + p, eligible.to(tl.int32))
        tl.store(UseGumbelOut + p, use_gumb.to(tl.int32))
        any_bad_active = tl.maximum(any_bad_active, (active & (~eligible)).to(tl.int32))
    force_all = (~live_ok) | (any_bad_active != 0)
    tl.store(ForceAllOut, force_all.to(tl.int32))


def _cert_optional_tensor(value, name, dtype, device, *, numel=None, min_numel=None):
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value, device=device)
    if value.device != device:
        value = value.to(device=device)
    if dtype is not None and value.dtype != dtype:
        value = value.to(dtype)
    if not value.is_contiguous():
        value = value.contiguous()
    if numel is not None and value.numel() != numel:
        raise ValueError(
            f"certified context {name} must have {numel} elements, got {value.numel()}"
        )
    if min_numel is not None and value.numel() < min_numel:
        raise ValueError(
            f"certified context {name} requires at least {min_numel} elements, got {value.numel()}"
        )
    return value


def _build_cert_context_requests_cpu(
    requests,
    slots,
    generations,
    live_rows,
    *,
    head_rows,
    batch,
    width,
    sample_enabled,
    compact_head,
    query_start_loc,
    lengths,
    token_limits,
    rng_generation,
    rng_offset,
    logprobs_requested,
    grammar_row_mask_index,
    row_offsets,
    can_gumbel,
    use_consumed_tokens_pos=False,
):
    device = slots.device
    state = requests
    capacity = int(state.capacity)
    slots_l = slots.reshape(-1).to(device=device, dtype=torch.int64)
    gens_l = generations.reshape(-1).to(device=device, dtype=torch.int64)
    live_t = live_rows.reshape(-1)[:1].to(device=device, dtype=torch.int64)
    live_ok = (live_t > 0) & (live_t <= batch)
    p = torch.arange(head_rows, device=device, dtype=torch.int64)
    if compact_head:
        qsl = query_start_loc.reshape(-1).to(device=device, dtype=torch.int64)[:batch]
        lens = lengths.reshape(-1).to(device=device, dtype=torch.int64)[:batch]
        match = (p[:, None] >= qsl[None, :]) & (p[:, None] < qsl[None, :] + lens[None, :])
        found = match.any(dim=1)
        req = match.to(torch.int64).argmax(dim=1)
        req = torch.where(found, req, torch.zeros_like(req))
        step = torch.where(found, p - qsl[req], torch.zeros_like(p))
    else:
        req = p // width
        step = p % width
        found = req < batch
    safe_req = req.clamp(0, batch - 1)
    slot = slots_l[safe_req]
    safe_slot = slot.clamp(0, capacity - 1)
    state_gen = state.generation.to(device=device, dtype=torch.int64)
    selected = (
        found
        & live_ok
        & (safe_req < live_t)
        & (slot >= 0)
        & (slot < capacity)
        & (state_gen[safe_slot] == gens_l[safe_req])
    )
    sharing = torch.zeros((head_rows,), dtype=torch.int32, device=device)
    for r in range(batch):
        other_slot = slots_l[r]
        other_safe = other_slot.clamp(0, capacity - 1)
        other_sel = (
            live_ok
            & (live_t > r)
            & (other_slot >= 0)
            & (other_slot < capacity)
            & (state_gen[other_safe] == gens_l[r])
        )
        sharing = sharing + (other_sel & (other_slot == slot)).to(torch.int32)
    active = selected & (sharing == 1) & (state.status[safe_slot].to(device=device) == 1)
    if sample_enabled is not None:
        se = sample_enabled.reshape(-1).to(device=device)
        se_vals = se.expand(batch) if se.numel() == 1 else se[:batch]
        active = active & (se_vals[safe_req] != 0)
    if token_limits is not None:
        lim = token_limits.reshape(-1).to(device=device, dtype=torch.int64)
        lim_vals = lim.expand(batch) if lim.numel() == 1 else lim[:batch]
        active = active & (step < lim_vals[safe_req])
    params = state.parameters[safe_slot].to(device=device, dtype=torch.float32)
    temp, top_p, min_p, repeat = params[:, 0], params[:, 1], params[:, 2], params[:, 3]
    presence_bits = params[:, 4].contiguous().view(torch.int32)
    frequency_bits = params[:, 5].contiguous().view(torch.int32)
    top_k = state.top_k[safe_slot].to(device=device, dtype=torch.int32)
    has_penalties = (repeat != 1.0) | (presence_bits != 0) | (frequency_bits != 0)
    grammar_enabled = state.grammar_enabled[safe_slot].to(device=device) != 0
    if grammar_row_mask_index is not None:
        gm = grammar_row_mask_index.reshape(-1).to(device=device, dtype=torch.int64)
        max_packed = gm.numel()
        if row_offsets is not None:
            ro = row_offsets.reshape(-1).to(device=device, dtype=torch.int64)
            base_row = ro[safe_req]
        else:
            base_row = safe_req * width
        packed = base_row + step
        in_range = (packed >= 0) & (packed < max_packed)
        rmi = gm[packed.clamp(0, max_packed - 1)]
        rmi = torch.where(in_range, rmi, torch.full_like(rmi, -1))
        grammar = grammar_enabled | (rmi >= 0)
    else:
        grammar = grammar_enabled
    if logprobs_requested is not None:
        lr = logprobs_requested.reshape(-1).to(device=device)
        lr_vals = lr.expand(capacity) if lr.numel() == 1 else lr[:capacity]
        logprobs_flag = lr_vals[safe_slot] != 0
    else:
        logprobs_flag = torch.zeros((head_rows,), dtype=torch.bool, device=device)
    temp_finite = torch.isfinite(temp)
    greedy_ok = temp == 0.0
    no_filters = (top_p == 1.0) & ((top_k == 0) | (top_k == -1)) & (min_p == 0.0)
    base_ok = (~has_penalties) & (~grammar) & (~logprobs_flag) & temp_finite
    if can_gumbel:
        eligible = active & base_ok & (greedy_ok | ((temp > 0.0) & no_filters))
        use_gumbel = active & temp_finite & (temp > 0.0)
    else:
        eligible = active & base_ok & greedy_ok
        use_gumbel = torch.zeros((head_rows,), dtype=torch.bool, device=device)
    zero_i64 = torch.zeros((head_rows,), dtype=torch.int64, device=device)
    if use_consumed_tokens_pos:
        raw_seeds = state.seed[safe_slot]
        if raw_seeds.dtype == torch.uint64:
            cert_seed = raw_seeds.to(device=device).contiguous().view(torch.int64) ^ TARGET_RNG_DOMAIN
        else:
            cert_seed = raw_seeds.to(device=device, dtype=torch.int64) ^ TARGET_RNG_DOMAIN
        consumed = state.consumed_tokens.to(device=device, dtype=torch.int64)[safe_slot]
        cert_pos = consumed + step
        seeds_out = torch.where(active, cert_seed, zero_i64)
        pos_out = torch.where(active, cert_pos, zero_i64)
    elif rng_generation is not None and rng_offset is not None:
        rng_gen = rng_generation.reshape(-1).to(device=device, dtype=torch.int64)
        rng_off = rng_offset.reshape(-1).to(device=device, dtype=torch.int64)
        rg_vals = rng_gen.expand(capacity) if rng_gen.numel() == 1 else rng_gen[:capacity]
        ro_vals = rng_off.expand(capacity) if rng_off.numel() == 1 else rng_off[:capacity]
        cert_seed, cert_pos = derive_target_cert_rng(
            state.seed[safe_slot],
            rg_vals[safe_slot],
            ro_vals[safe_slot],
            gens_l[safe_req],
            step,
        )
        seeds_out = torch.where(active, cert_seed, zero_i64)
        pos_out = torch.where(active, cert_pos, zero_i64)
    else:
        seeds_out = zero_i64
        pos_out = zero_i64
    temp_out = torch.where(active, temp, torch.zeros_like(temp))
    active_i32 = active.to(torch.int32)
    eligible_i32 = eligible.to(torch.int32)
    use_gumbel_i32 = use_gumbel.to(torch.int32)
    any_bad_active = (active & (~eligible)).any()
    force_all = ((~live_ok).reshape(1) | any_bad_active.reshape(1)).to(torch.int32)
    return CertifiedSamplingContext(
        temperature=temp_out,
        seeds=seeds_out,
        positions=pos_out,
        active=active_i32,
        eligible=eligible_i32,
        use_gumbel=use_gumbel_i32,
        force_all=force_all,
    )


def build_cert_context_from_requests(
    requests,
    slots,
    generations,
    live_rows,
    head_rows,
    batch,
    *,
    width=1,
    consumer="vocabulary_parallel",
    sample_enabled=None,
    compact_head=False,
    query_start_loc=None,
    lengths=None,
    token_limits=None,
    rng_generation=None,
    rng_offset=None,
    logprobs_requested=None,
    grammar_row_mask_index=None,
    row_offsets=None,
    allow_gumbel=False,
    allow_multiwidth_gumbel: bool = False,
    use_consumed_tokens_pos: bool = False,
):
    """Build a device-resident ``CertifiedSamplingContext`` with zero host synchronization.

    CUDA execution runs the Triton pipeline that is safe under CUDA graph capture; CPU
    execution runs the exact PyTorch mirror with matching Philox seed/offset derivation.
    """
    if consumer not in ("prepared_sampling", "vocabulary_parallel"):
        raise ValueError(
            f"certified sampling context consumer must be 'prepared_sampling' or "
            f"'vocabulary_parallel', got {consumer!r}"
        )
    if type(head_rows) is not int or head_rows < 1:
        raise ValueError(f"certified context head_rows must be a positive integer, got {head_rows!r}")
    if type(batch) is not int or batch < 1:
        raise ValueError(f"certified context batch must be a positive integer, got {batch!r}")
    if type(width) is not int or width < 1:
        raise ValueError(f"certified context width must be a positive integer, got {width!r}")
    if not isinstance(slots, torch.Tensor):
        slots = torch.as_tensor(slots)
    device = slots.device
    state = requests
    capacity = int(state.capacity)
    slots = _cert_optional_tensor(slots, "slots", None, device, min_numel=batch)
    generations = _cert_optional_tensor(generations, "generations", torch.int64, device, min_numel=batch)
    live_rows = _cert_optional_tensor(live_rows, "live_rows", None, device, min_numel=1)
    if not bool(compact_head):
        if head_rows != batch * width:
            raise ValueError(
                "flat certified context requires head_rows == batch * width; "
                f"got head_rows={head_rows}, batch={batch}, width={width}"
            )
    else:
        if query_start_loc is None or lengths is None:
            raise ValueError("compact certified context requires query_start_loc and lengths")
        query_start_loc = _cert_optional_tensor(
            query_start_loc, "query_start_loc", None, device, min_numel=batch
        )
        lengths = _cert_optional_tensor(lengths, "lengths", None, device, min_numel=batch)
    sample_enabled = _cert_optional_tensor(
        sample_enabled, "sample_enabled", None, device, min_numel=batch
    )
    token_limits = _cert_optional_tensor(
        token_limits, "token_limits", None, device, min_numel=batch
    )
    if (rng_generation is None) != (rng_offset is None):
        raise ValueError("certified context requires both rng_generation and rng_offset")
    rng_generation = _cert_optional_tensor(
        rng_generation, "rng_generation", None, device, min_numel=capacity
    )
    rng_offset = _cert_optional_tensor(
        rng_offset, "rng_offset", None, device, min_numel=capacity
    )
    logprobs_requested = _cert_optional_tensor(
        logprobs_requested, "logprobs_requested", None, device, min_numel=capacity
    )
    grammar_row_mask_index = _cert_optional_tensor(
        grammar_row_mask_index, "grammar_row_mask_index", None, device, min_numel=1
    )
    if row_offsets is not None:
        row_offsets = _cert_optional_tensor(
            row_offsets, "row_offsets", None, device, min_numel=batch
        )
    has_pos_source = bool(
        use_consumed_tokens_pos
        or (rng_generation is not None and rng_offset is not None)
    )
    width_ok = bool(width == 1 or allow_multiwidth_gumbel)
    can_gumbel = bool(
        allow_gumbel
        and consumer == "vocabulary_parallel"
        and width_ok
        and has_pos_source
    )
    if device.type != "cuda":
        return _build_cert_context_requests_cpu(
            state,
            slots,
            generations,
            live_rows,
            head_rows=head_rows,
            batch=batch,
            width=width,
            sample_enabled=sample_enabled,
            compact_head=bool(compact_head),
            query_start_loc=query_start_loc,
            lengths=lengths,
            token_limits=token_limits,
            rng_generation=rng_generation,
            rng_offset=rng_offset,
            logprobs_requested=logprobs_requested,
            grammar_row_mask_index=grammar_row_mask_index,
            row_offsets=row_offsets,
            can_gumbel=can_gumbel,
            use_consumed_tokens_pos=use_consumed_tokens_pos,
        )
    temperature_out = torch.empty((head_rows,), dtype=torch.float32, device=device)
    seeds_out = torch.empty((head_rows,), dtype=torch.int64, device=device)
    positions_out = torch.empty((head_rows,), dtype=torch.int64, device=device)
    active_out = torch.empty((head_rows,), dtype=torch.int32, device=device)
    eligible_out = torch.empty((head_rows,), dtype=torch.int32, device=device)
    use_gumbel_out = torch.empty((head_rows,), dtype=torch.int32, device=device)
    force_all_out = torch.empty((1,), dtype=torch.int32, device=device)
    dummy_i32 = state.top_k
    dummy_i64 = generations
    dummy_slot = slots
    torch.library.wrap_triton(_k_build_cert_context)[(1,)](
        slots,
        generations,
        live_rows,
        state.generation,
        state.status,
        state.seed,
        state.consumed_tokens if hasattr(state, "consumed_tokens") else state.seed,
        state.parameters,
        state.top_k,
        state.grammar_enabled,
        sample_enabled if sample_enabled is not None else dummy_i32,
        token_limits if token_limits is not None else dummy_i32,
        query_start_loc if query_start_loc is not None else dummy_slot,
        lengths if lengths is not None else dummy_slot,
        rng_generation if rng_generation is not None else dummy_i64,
        rng_offset if rng_offset is not None else dummy_i64,
        logprobs_requested if logprobs_requested is not None else dummy_i32,
        grammar_row_mask_index if grammar_row_mask_index is not None else dummy_i32,
        row_offsets if row_offsets is not None else dummy_slot,
        temperature_out,
        seeds_out,
        positions_out,
        active_out,
        eligible_out,
        use_gumbel_out,
        force_all_out,
        CAPACITY=capacity,
        HEAD_ROWS=head_rows,
        BATCH=batch,
        WIDTH=width,
        COMPACT_HEAD=bool(compact_head),
        CAN_GUMBEL=can_gumbel,
        HAS_SAMPLE_ENABLED=sample_enabled is not None,
        HAS_TOKEN_LIMITS=token_limits is not None,
        HAS_RNG=rng_generation is not None and rng_offset is not None,
        HAS_LOGPROBS=logprobs_requested is not None,
        HAS_GRAMMAR_ROW_MASK=grammar_row_mask_index is not None,
        HAS_ROW_OFFSETS=row_offsets is not None,
        MAX_PACKED_ROWS=(
            int(grammar_row_mask_index.numel()) if grammar_row_mask_index is not None else 1
        ),
        USE_CONSUMED_POS=bool(use_consumed_tokens_pos),
    )
    return CertifiedSamplingContext(
        temperature=temperature_out,
        seeds=seeds_out,
        positions=positions_out,
        active=active_out,
        eligible=eligible_out,
        use_gumbel=use_gumbel_out,
        force_all=force_all_out,
    )


class PreparedCertifiedVocabularyHead:
    """Bit-exact Cauchy-Schwarz certified vocabulary projection for short rows.

    A coarse MXFP8 FP32 projection prunes candidate vocabulary CTA tiles using
    upward-rounded per-row Cauchy-Schwarz bounds; only surviving tiles execute a
    CTA-masked exact BF16 GEMV.  Without a certified sampling context the head
    fails closed to the full bit-exact BF16 GEMV.
    """

    def __init__(
        self,
        source,
        weight_bf16,
        coarse_weight,
        bounds,
        local_output,
        output,
        *,
        runtime,
        cert_runtime=None,
        session,
        coordinator,
        name,
        vocab_offset=0,
        workspace=None,
        gather=False,
        cert_sampled=False,
        row_indices=None,
        logical_vocab_size=None,
    ):
        if not isinstance(source, torch.Tensor) or source.ndim != 2:
            raise ValueError("certified LM head requires a 2D BF16 source")
        if source.dtype != torch.bfloat16 or not source.is_contiguous():
            raise ValueError("certified LM head requires contiguous BF16 source rows")
        rows, hidden = map(int, source.shape)
        if not 1 <= rows <= CERT_MAX_ROWS:
            raise ValueError(
                f"certified LM head supports 1..{CERT_MAX_ROWS} rows, got {rows}"
            )
        if hidden < 1 or hidden % 32:
            raise ValueError("certified LM head requires a 32-aligned hidden dimension")
        device = source.device
        if not isinstance(weight_bf16, torch.Tensor) or weight_bf16.ndim != 2:
            raise ValueError("certified LM head requires a 2D BF16 target head tensor")
        if weight_bf16.dtype != torch.bfloat16 or not weight_bf16.is_contiguous():
            raise ValueError("certified LM head requires contiguous BF16 target head weights")
        if weight_bf16.device != device:
            raise ValueError("certified LM head target head must share the source device")
        local_vocab, weight_hidden = map(int, weight_bf16.shape)
        if weight_hidden != hidden:
            raise ValueError(
                f"certified LM head weight width {weight_hidden} disagrees with source width {hidden}"
            )
        if local_vocab < 1024 or local_vocab % CERT_TILE_N:
            raise ValueError(
                "certified LM head requires local_vocab >= 1024 and divisible by 16 "
                f"(got {local_vocab})"
            )
        if not isinstance(bounds, torch.Tensor):
            raise ValueError("certified LM head requires FP32 Cauchy-Schwarz bounds")
        if (
            bounds.ndim != 1
            or int(bounds.shape[0]) != local_vocab
            or bounds.dtype != torch.float32
            or not bounds.is_contiguous()
            or bounds.device != device
        ):
            raise ValueError(
                "certified LM head bounds must be contiguous FP32 [local_vocab] on the source device"
            )
        if coarse_weight is None:
            raise ValueError("certified LM head requires a coarse MXFP8 vocabulary weight")
        if not isinstance(local_output, torch.Tensor) or local_output.shape != (rows, local_vocab):
            raise ValueError(
                f"certified LM head local_output must be FP32 of shape {(rows, local_vocab)}"
            )
        if (
            local_output.dtype != torch.float32
            or not local_output.is_contiguous()
            or local_output.device != device
        ):
            raise ValueError(
                "certified LM head local_output must be contiguous FP32 on the source device"
            )
        if row_indices is not None:
            if (
                not isinstance(row_indices, torch.Tensor)
                or row_indices.dtype != torch.int64
                or row_indices.device != device
                or row_indices.ndim != 1
            ):
                raise ValueError("certified LM head row_indices must be a 1D int64 device tensor")
        if not isinstance(output, torch.Tensor):
            raise ValueError("certified LM head requires a caller-owned output tensor")
        self.source_template = source
        self.rows = rows
        self.hidden = hidden
        self.local_vocab = local_vocab
        self.vocab_offset = int(vocab_offset)
        self.vocabulary_offset = (
            persistent_copy(torch.tensor([self.vocab_offset], dtype=torch.int64, device=device))
            if device.type == "cuda"
            else torch.tensor([self.vocab_offset], dtype=torch.int64, device=device)
        )
        record_numeric_tensor(self.vocabulary_offset)
        if logical_vocab_size is None:
            logical_vocab_size = self.vocab_offset + local_vocab
        if (
            type(logical_vocab_size) is not int
            or logical_vocab_size < 1
        ):
            raise ValueError(
                f"certified LM head logical_vocab_size must be a positive integer, got {logical_vocab_size!r}"
            )
        self.logical_vocab_size = logical_vocab_size
        self.weight_bf16 = weight_bf16
        self.coarse_weight = coarse_weight
        self.bounds = bounds
        self.device = device
        self.mask_tiles = local_vocab // CERT_TILE_N
        self.runtime = runtime
        self.cert_runtime = runtime if cert_runtime is None else cert_runtime
        self.world = 1 if runtime is None else int(getattr(runtime, "world_size", 1))
        self.cand_world = (
            1 if self.cert_runtime is None else int(getattr(self.cert_runtime, "world_size", 1))
        )
        if self.world < 1 or self.cand_world < 1:
            raise ValueError("certified LM head runtime world_size must be positive")
        if (
            self.cert_runtime is not None
            and hasattr(self.cert_runtime, "heads_per_rank")
            and hasattr(self.cert_runtime, "query_head_dim")
        ):
            bf16_cols = int(self.cert_runtime.heads_per_rank) * int(
                self.cert_runtime.query_head_dim
            )
            if bf16_cols < 8 or bf16_cols % 2:
                raise ValueError(
                    "certified LM head PCIe candidate gather requires >= 8 even BF16 columns per rank"
                )
            self.cand_cols = bf16_cols // 2
        else:
            # 4 FP32 words (16 bytes/row) satisfies RoCE 16-byte alignment and carries (cand, bad_flag).
            self.cand_cols = 4
        self._gather_enabled = bool(gather)
        self.gather = None
        self.cert_sampled = bool(cert_sampled)
        self.cert_mode = 2 if self.cert_sampled else 1
        self.row_indices = row_indices
        self._functional = False
        self.output = None
        self.local_output = local_output
        self.local_output_layout = (tuple(local_output.shape), tuple(local_output.stride()), local_output.dtype)
        self._validate_output_geometry(
            local_output, output, row_indices=row_indices, gather=self._gather_enabled, rows=rows,
            local_vocab=local_vocab, world=self.world, device=device,
        )
        if not self._gather_enabled:
            self.local_only = True
            self.output = local_output if row_indices is None else output
            self.output_layout = (
                (tuple(output.shape), tuple(output.stride()), output.dtype)
                if row_indices is not None
                else None
            )
        else:
            self.local_only = False
            self.output = output
            self.output_layout = (tuple(output.shape), tuple(output.stride()), output.dtype)
            self._setup_gather(
                local_output, output, rows=rows, local_vocab=local_vocab, world=self.world,
                runtime=runtime, session=session, coordinator=coordinator, name=name,
            )
        record_numeric_tensor(weight_bf16)
        record_numeric_tensor(bounds)
        self.coarse_logits = torch.empty((rows, local_vocab), dtype=torch.float32, device=device)
        self.coarse_layout = (
            (rows, local_vocab), self.coarse_logits.stride(), torch.float32
        )
        self.projection = QuantizedProjection(
            source,
            coarse_weight,
            self.coarse_logits,
            session=session,
            name=f"{name}.coarse",
            activation_mode="a16",
            workspace=workspace,
        )
        def _scratch_empty(shape, dtype):
            if device.type == "cuda":
                return persistent_empty(shape, dtype, device)
            return torch.empty(shape, dtype=dtype, device=device)

        def _scratch_zeros(shape, dtype):
            if device.type == "cuda":
                return persistent_zeros(shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device)

        self.cta_mask = _scratch_empty((self.mask_tiles,), torch.uint8).fill_(1)
        self.force_all_buf = _scratch_zeros((1,), torch.int32)
        self.row_bad_buf = _scratch_zeros((rows,), torch.int32)
        self.xn = _scratch_empty((rows,), torch.float32)
        self.nscale = _scratch_empty((rows,), torch.float32)
        self.eps = _scratch_empty((rows,), torch.float32)
        self.thresh = _scratch_empty((rows,), torch.float32)
        self.cand = _scratch_zeros((rows, self.cand_cols), torch.float32)
        self.active_buf = _scratch_zeros((rows,), torch.int32)
        self.eligible_buf = _scratch_zeros((rows,), torch.int32)
        self.use_gumbel_buf = _scratch_zeros((rows,), torch.int32)
        self.temp_buf = _scratch_empty((rows,), torch.float32)
        self.seed_buf = _scratch_empty((rows,), torch.int64)
        self.pos_buf = _scratch_empty((rows,), torch.int64)
        self.l2_dummy = _scratch_zeros((rows,), torch.float32)
        self._benchmark_mask = _scratch_zeros((self.mask_tiles,), torch.uint8)
        self._benchmark_mask[::4] = 1
        self.persistent_flags = None
        self.gemv_plan = None
        self.cand_gather = None
        self.cand_gather_out = None
        if self.cand_world > 1:
            self.cand_gather_out = _scratch_empty(
                (rows, self.cand_world * self.cand_cols), torch.float32
            )
            self.cand_gather = PreparedAllGather(
                self.cand,
                self.cand_gather_out,
                runtime=self.cert_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.cert_threshold",
            )
        try:
            query = bf16_gemv.query_from_call(
                source, weight_bf16, out=local_output, cta_mask=self.cta_mask
            )
            self.gemv_plan = bf16_gemv.plan(query)
        except TypeError as error:
            raise ValueError(
                "certified LM head requires b12x CTA-masked BF16 GEMV support"
            ) from error
        self._validate_static_buffer_overlaps(
            local_output=local_output, coarse=self.coarse_logits, output=output
        )
        if session is not None and (
            hasattr(session, "declare") or callable(getattr(session, "prepare", None))
        ):
            self._declare_gemv(session, name, source, local_output)
            register_finalizer(session, self._finalize_persistent_flags)

    @staticmethod
    def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
        if a is None or b is None or a.numel() == 0 or b.numel() == 0:
            return False
        if (
            torch.compiler.is_compiling()
            or get_proxy_mode() is not None
            or a.device.type == "meta"
            or b.device.type == "meta"
        ):
            return False
        try:
            a_start = a.data_ptr()
            b_start = b.data_ptr()
        except RuntimeError:
            return False
        a_end = a_start + a.numel() * a.element_size()
        b_end = b_start + b.numel() * b.element_size()
        return a_start < b_end and b_start < a_end

    def _validate_static_buffer_overlaps(self, *, local_output=None, coarse=None, output=None) -> None:
        named = [
            ("cta_mask", self.cta_mask),
            ("force_all_buf", self.force_all_buf),
            ("row_bad_buf", self.row_bad_buf),
            ("xn", self.xn),
            ("nscale", self.nscale),
            ("eps", self.eps),
            ("thresh", self.thresh),
            ("cand", self.cand),
            ("active_buf", self.active_buf),
            ("eligible_buf", self.eligible_buf),
            ("use_gumbel_buf", self.use_gumbel_buf),
            ("temp_buf", self.temp_buf),
            ("seed_buf", self.seed_buf),
            ("pos_buf", self.pos_buf),
            ("l2_dummy", self.l2_dummy),
            ("vocabulary_offset", self.vocabulary_offset),
            ("persistent_flags", self.persistent_flags),
            ("cand_gather_out", getattr(self, "cand_gather_out", None)),
        ]
        if local_output is not None:
            named.append(("local_output", local_output))
        if coarse is not None:
            named.append(("coarse_logits", coarse))
        if output is not None and output is not local_output:
            named.append(("output", output))
        for i, (name_a, a) in enumerate(named):
            if a is None:
                continue
            for name_b, b in named[i + 1:]:
                if b is None or a is b:
                    continue
                if self._overlaps(a, b):
                    raise ValueError(
                        f"certified LM head static buffers {name_a} and {name_b} overlap"
                    )

    @staticmethod
    def _validate_output_geometry(
        local_output, output, *, row_indices, gather, rows, local_vocab, world, device
    ):
        if row_indices is None and (
            not 0 < output.shape[0] <= rows or (not gather and output.shape[0] != rows)
        ):
            raise ValueError("certified vocabulary output must cover the projected rows or a gathered prefix")
        if row_indices is not None and (
            output.shape[0] < rows or row_indices.shape != (output.shape[0],)
        ):
            raise ValueError("certified vocabulary row indices require one device int64 index per expanded row")
        if output.dtype != torch.float32 or not output.is_contiguous() or output.device != device:
            raise ValueError("certified LM head output must be contiguous FP32 on the source device")
        if gather:
            columns = local_vocab * world
            if output.shape[1] > columns:
                raise ValueError("certified vocabulary shards must cover every output token")
        else:
            if row_indices is None:
                if output.shape[0] != rows:
                    raise ValueError("certified LM head local output must match the projected rows")
            else:
                if output.shape[1] != local_vocab:
                    raise ValueError("certified LM head local expansion requires matching local columns")
                if PreparedCertifiedVocabularyHead._overlaps(local_output, output):
                    raise ValueError("certified LM head local expansion requires disjoint physical and logical storage")

    def _setup_gather(self, local_output, output, *, rows, local_vocab, world, runtime, session, coordinator, name):
        columns = local_vocab * world
        self.gather_rows = min(rows, output.shape[0])
        self.gather_columns = columns
        max_rows = None if runtime is None else getattr(runtime, "max_batch_size", None)
        if max_rows is None or self.gather_rows <= max_rows:
            self.gather_chunk = self.gather_rows
            self.gather_remainder = 0
        else:
            if max_rows < 1:
                raise ValueError("certified vocabulary gather runtime max_batch_size must be positive")
            self.gather_chunk = max_rows
            self.gather_remainder = self.gather_rows % max_rows
        self.gathered = (
            output[: self.gather_rows]
            if columns == output.shape[1]
            else torch.empty((self.gather_rows, columns), dtype=output.dtype, device=output.device)
        )
        gather_dst = (
            self.gathered
            if self.gather_chunk >= self.gather_rows
            else self.gathered[: self.gather_chunk]
        )
        self.gather = PreparedAllGather(
            local_output[: self.gather_chunk],
            gather_dst,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.gather",
        )
        if self.gather_remainder:
            tail_start = self.gather_rows - self.gather_remainder
            self.gather_tail = PreparedAllGather(
                local_output[tail_start : self.gather_rows],
                self.gathered[tail_start : self.gather_rows],
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.gather.tail",
            )
        else:
            self.gather_tail = None
        self.padded = columns != output.shape[1]

    def _declare_gemv(self, session, name, source, local_output):
        plan = self.gemv_plan
        weight = self.weight_bf16
        cta_mask = self.cta_mask
        benchmark_mask = self._benchmark_mask
        device = local_output.device

        def _make_call(state, mask):
            flags = None
            nbytes = int(getattr(state, "persistent_flags_bytes", 0) or 0)
            if nbytes > 0:
                if nbytes % 4:
                    raise ValueError(f"persistent_flags_bytes must be a multiple of 4, got {nbytes}")
                flags = torch.zeros((nbytes // 4,), dtype=torch.uint32, device=device)
            kwargs = {} if flags is None else {"flags": flags}
            owners = (weight, mask, source, local_output) if flags is None else (
                weight, mask, source, local_output, flags,
            )

            def _run():
                return state.run(
                    source, weight, out=local_output, cta_mask=mask, **kwargs
                )

            return PreparedCall(run=_run, output=local_output, owners=owners)

        def _prepare_call(state):
            return _make_call(state, cta_mask)

        def _benchmark_call(state):
            return _make_call(state, benchmark_mask)

        declare(
            session,
            (
                plan.request(
                    name=f"{name}.gemv",
                    prepare_call=_prepare_call,
                    benchmark_call=_benchmark_call,
                ),
            ),
        )

    def _finalize_persistent_flags(self):
        if self.persistent_flags is not None or self.device.type != "cuda":
            return
        from b12x.preparation.types import require_prepared

        state = require_prepared(self.gemv_plan, "gemm.bf16_gemv", self.device)
        nbytes = int(getattr(state, "persistent_flags_bytes", 0))
        if nbytes <= 0:
            return
        if nbytes % 4 != 0:
            raise ValueError(f"persistent_flags_bytes must be a multiple of 4, got {nbytes}")
        self.persistent_flags = persistent_zeros((nbytes // 4,), torch.uint32, self.device)
        output_tensor = getattr(self, "output", None)
        self._validate_static_buffer_overlaps(
            local_output=getattr(self, "local_output", None),
            coarse=getattr(self, "coarse_logits", None),
            output=output_tensor if isinstance(output_tensor, torch.Tensor) else None,
        )

    def functional(self, *, session, dynamic_indices=False):
        if dynamic_indices:
            self.row_indices = None
        if self.output is not None:
            if self.local_only:
                if self.row_indices is not None:
                    self.output_layout = (
                        (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
                    )
                self.output = None
            else:
                self.output_layout = (
                    (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
                )
                self.output = None
        self.local_output_layout = (
            (self.rows, self.local_vocab),
            (self.local_vocab, 1),
            torch.float32,
        )
        self.local_output = None
        self.projection.functional(session=session)
        self.coarse_logits = None
        if not self.local_only:
            self.gather.functional(session=session)
            if self.gather_tail is not None:
                self.gather_tail.functional(session=session)
            self.gathered = None
        if self.cand_gather is not None:
            self.cand_gather.functional(session=session)
            self.cand_gather_out = None
        self._functional = True
        return self

    def _allocate_local_output(self):
        shape, stride, dtype = self.local_output_layout
        return torch.empty_strided(shape, stride, dtype=dtype, device=self.device)

    def _masked_gemv(self, source, local_output):
        kwargs = {}
        if self.persistent_flags is not None:
            kwargs["flags"] = self.persistent_flags
        return bf16_gemv.bf16_gemv_masked(
            source,
            self.weight_bf16,
            self.cta_mask,
            out=local_output,
            plan=self.gemv_plan,
            **kwargs,
        )

    def _run_certified(self, source, coarse, local_output, l2_norm, cert_context):
        device = self.device
        rows = self.rows
        is_certified_ctx = isinstance(cert_context, CertifiedSamplingContext)
        force_initial_tensor = None
        force_scalar = None
        if is_certified_ctx:
            def _device_tensor(value, name, shape, dtype):
                if (
                    not isinstance(value, torch.Tensor)
                    or tuple(value.shape) != shape
                    or value.dtype != dtype
                    or value.device != device
                    or not value.is_contiguous()
                ):
                    raise ValueError(
                        f"certified sampling context {name} must be contiguous {dtype} "
                        f"of shape {shape} on {device}"
                    )
                return value

            temp = _device_tensor(cert_context.temperature, "temperature", (rows,), torch.float32)
            seeds = _device_tensor(cert_context.seeds, "seeds", (rows,), torch.int64)
            positions = _device_tensor(cert_context.positions, "positions", (rows,), torch.int64)
            active = _device_tensor(cert_context.active, "active", (rows,), torch.int32)
            eligible_i32 = _device_tensor(cert_context.eligible, "eligible", (rows,), torch.int32)
            use_gumbel_i32 = _device_tensor(cert_context.use_gumbel, "use_gumbel", (rows,), torch.int32)
            force_initial_tensor = _device_tensor(
                cert_context.force_all, "force_all", (1,), torch.int32
            )
            self.force_all_buf.copy_(force_initial_tensor)
            active_bool = active != 0
            use_gumbel = use_gumbel_i32 != 0
            if self.cert_mode != 2:
                eligible_i32 = torch.where(
                    (use_gumbel_i32 != 0) | (temp != 0.0),
                    torch.zeros_like(eligible_i32),
                    eligible_i32,
                )
            eligible = eligible_i32 != 0
            sampled_t = use_gumbel
            temp_arg = temp
            seeds_arg = seeds
            positions_arg = positions
            active_arg = active
            eligible_arg = eligible_i32
            use_gumbel_arg = use_gumbel_i32
        else:
            if isinstance(cert_context, Mapping):
                def _field(name):
                    return cert_context.get(name)
            else:
                def _field(name):
                    return getattr(cert_context, name, None)
            required = (
                "temperature",
                "seeds",
                "positions",
                "top_p",
                "top_k",
                "min_p",
                "has_penalties",
                "grammar_enabled",
                "logprobs_requested",
                "needs_full_z",
            )
            if any(_field(key) is None for key in required):
                self.force_all_buf.fill_(1)
                self.cta_mask.fill_(1)
                local_output.fill_(float("-inf"))
                self._masked_gemv(source, local_output)
                return local_output
            temp = _cert_context_tensor(_field("temperature"), rows, torch.float32, device, default=0.0)
            seeds = _cert_context_tensor(_field("seeds"), rows, torch.int64, device, default=0)
            positions = _cert_context_tensor(_field("positions"), rows, torch.int64, device, default=0)
            sampled_raw = _field("cert_sampled")
            if sampled_raw is None:
                sampled_t = torch.full((rows,), self.cert_sampled, dtype=torch.bool, device=device)
            elif isinstance(sampled_raw, torch.Tensor):
                sampled_t = _cert_context_tensor(sampled_raw, rows, torch.bool, device, default=False)
                if not self.cert_sampled:
                    sampled_t = torch.zeros_like(sampled_t)
            else:
                sampled_t = torch.full(
                    (rows,),
                    bool(self.cert_sampled and bool(sampled_raw)),
                    dtype=torch.bool,
                    device=device,
                )
            eligible = cert_row_eligible(
                temperature=temp,
                top_p=_cert_context_tensor(_field("top_p"), rows, torch.float32, device, default=1.0),
                top_k=_cert_context_tensor(_field("top_k"), rows, torch.int32, device, default=0),
                min_p=_cert_context_tensor(_field("min_p"), rows, torch.float32, device, default=0.0),
                has_penalties=_cert_context_tensor(
                    _field("has_penalties"), rows, torch.bool, device, default=False
                ),
                grammar_enabled=_cert_context_tensor(
                    _field("grammar_enabled"), rows, torch.bool, device, default=False
                ),
                logprobs_requested=_cert_context_tensor(
                    _field("logprobs_requested"), rows, torch.bool, device, default=False
                ),
                needs_full_z=_cert_context_tensor(
                    _field("needs_full_z"), rows, torch.bool, device, default=False
                ),
                cert_sampled=sampled_t,
            )
            active = torch.ones((rows,), dtype=torch.int32, device=device)
            active_bool = torch.ones((rows,), dtype=torch.bool, device=device)
            use_gumbel = (temp > 0.0) & sampled_t & torch.isfinite(temp)
            sampled_t = use_gumbel
            use_gumbel_i32 = use_gumbel.to(torch.int32)
            force_raw = _field("force_all")
            if isinstance(force_raw, torch.Tensor):
                ft = force_raw.to(device=device, dtype=torch.int32).reshape(-1)
                if ft.numel() != 1:
                    raise ValueError("certified context force_all must have one element")
                force_initial_tensor = ft
            else:
                force_scalar = bool(force_raw) if force_raw is not None else False
                if force_scalar:
                    eligible = torch.zeros_like(eligible)
            self.temp_buf.copy_(temp)
            self.seed_buf.copy_(seeds)
            self.pos_buf.copy_(positions)
            self.active_buf.copy_(active)
            self.eligible_buf.copy_(eligible.to(torch.int32))
            self.use_gumbel_buf.copy_(use_gumbel_i32)
            temp_arg = self.temp_buf
            seeds_arg = self.seed_buf
            positions_arg = self.pos_buf
            active_arg = self.active_buf
            eligible_arg = self.eligible_buf
            use_gumbel_arg = self.use_gumbel_buf
            if force_initial_tensor is not None:
                self.force_all_buf.copy_(force_initial_tensor)
            else:
                self.force_all_buf.fill_(1 if force_scalar else 0)
        has_l2 = l2_norm is not None
        if has_l2:
            if (
                not isinstance(l2_norm, torch.Tensor)
                or l2_norm.shape != (rows,)
                or l2_norm.dtype != torch.float32
                or l2_norm.device != device
            ):
                raise ValueError(
                    f"certified LM head l2_norm must be FP32 of shape ({rows},) on the source device"
                )
        if not torch.compiler.is_compiling() and get_proxy_mode() is None:
            if self._overlaps(local_output, self.cta_mask) or self._overlaps(local_output, coarse):
                raise ValueError("certified LM head output must not overlap cta_mask or coarse logits")
            if self.persistent_flags is not None and (
                self._overlaps(local_output, self.persistent_flags)
                or self._overlaps(self.cta_mask, self.persistent_flags)
            ):
                raise ValueError("certified LM head persistent flags must not overlap out or cta_mask")
            self._validate_static_buffer_overlaps(local_output=local_output, coarse=coarse)
        if device.type == "cuda":
            l2_arg = l2_norm if has_l2 else self.l2_dummy
            torch.library.wrap_triton(_k_cert_lo)[(rows,)](
                source,
                coarse,
                self.bounds,
                l2_arg,
                temp_arg,
                seeds_arg,
                positions_arg,
                eligible_arg,
                active_arg,
                use_gumbel_arg,
                self.xn,
                self.cand,
                self.nscale,
                self.eps,
                self.row_bad_buf,
                self.hidden,
                self.local_vocab,
                self.vocabulary_offset,
                self.logical_vocab_size,
                BLOCK_K=1024,
                BLOCK_V=256,
                CERT=self.cert_mode,
                HAS_L2_NORM=has_l2,
                CAND_STRIDE=self.cand_cols,
            )
            if self.cand_gather is not None:
                gathered = self.cand_gather(self.cand)
                gathered_view = gathered.view(rows, self.cand_world, self.cand_cols)
                self.thresh.copy_(gathered_view[:, :, 0].amax(dim=1))
                global_bad = (gathered_view[:, :, 1].amax() > 0.0).to(torch.int32).reshape(1)
                self.force_all_buf.copy_(torch.maximum(self.force_all_buf, global_bad))
            else:
                self.thresh.copy_(self.cand[:, 0])
                local_bad = (self.row_bad_buf.amax() > 0).to(torch.int32).reshape(1)
                self.force_all_buf.copy_(torch.maximum(self.force_all_buf, local_bad))
            torch.library.wrap_triton(_k_cert_mask)[(triton.cdiv(self.local_vocab, 256),)](
                coarse,
                self.bounds,
                self.xn,
                temp_arg,
                seeds_arg,
                positions_arg,
                self.thresh,
                self.nscale,
                self.eps,
                self.force_all_buf,
                active_arg,
                use_gumbel_arg,
                self.cta_mask,
                local_output,
                self.local_vocab,
                self.vocabulary_offset,
                self.logical_vocab_size,
                BLOCK_V=256,
                TILE_N=CERT_TILE_N,
                CERT=self.cert_mode,
                ROWS=rows,
            )
        elif is_certified_ctx:
            # Pure-tensor CPU mirror: never branches on device tensor values.
            xn = _cert_compute_xn(coarse, l2_norm, source, 1.001)
            if self.cert_mode == 2:
                use_gum = use_gumbel
                safe_temp = torch.where(use_gum & (temp > 0.0), temp, torch.ones_like(temp))
                inv_t = torch.where(use_gum, torch.reciprocal(safe_temp), torch.ones_like(temp))
                eps = torch.where(
                    use_gum,
                    torch.maximum(torch.full_like(temp, 2e-3), 2e-3 * inv_t),
                    torch.full_like(temp, 1e-3),
                )
            else:
                use_gum = torch.zeros((rows,), dtype=torch.bool, device=device)
                inv_t = torch.ones_like(temp)
                eps = torch.full_like(temp, 1e-3)
            local_vocab = self.local_vocab
            global_ids = (
                torch.arange(local_vocab, dtype=torch.int64, device=device)
                + self.vocabulary_offset
            )
            valid_tok = global_ids < self.logical_vocab_size
            coarse_f = coarse.to(torch.float32)
            scores = coarse_f
            if self.cert_mode == 2:
                noise = cert_token_noise_cpu(
                    seeds[:, None], positions[:, None], global_ids[None, :]
                )
                noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
                if noise.shape != (rows, local_vocab):
                    noise = torch.broadcast_to(noise, (rows, local_vocab))
                scores = torch.where(
                    use_gum[:, None], coarse_f * inv_t[:, None] + noise, coarse_f
                )
            coarse_finite = torch.isfinite(coarse_f) & torch.isfinite(scores)
            coarse_bad = ((~coarse_finite) & valid_tok[None, :]).any(dim=-1)
            scores = torch.where(
                valid_tok[None, :], scores, torch.full_like(scores, -float("inf"))
            )
            nscale = xn * inv_t * 1.0001
            nonfinite = (~torch.isfinite(xn)) | (~torch.isfinite(nscale))
            row_bad = active_bool & ((~eligible) | nonfinite | coarse_bad)
            lower = torch.where(
                valid_tok[None, :],
                scores - nscale[:, None] * self.bounds[None, :],
                torch.full_like(scores, -float("inf")),
            )
            candidates = lower.amax(dim=-1) - eps
            candidates = torch.where(
                active_bool & (~row_bad),
                candidates,
                torch.full_like(candidates, -float("inf")),
            )
            self.xn.copy_(xn)
            self.nscale.copy_(nscale)
            self.eps.copy_(eps)
            self.cand.zero_()
            self.cand[:, 0].copy_(candidates)
            if self.cand_cols >= 2:
                self.cand[:, 1].copy_(row_bad.to(torch.float32))
            self.row_bad_buf.copy_(row_bad.to(torch.int32))
            if self.cand_gather is not None:
                gathered = self.cand_gather(self.cand)
                gathered_view = gathered.view(rows, self.cand_world, self.cand_cols)
                thresh = gathered_view[:, :, 0].amax(dim=1)
                global_bad = (gathered_view[:, :, 1].amax() > 0.0).to(torch.int32).reshape(1)
                self.force_all_buf.copy_(torch.maximum(self.force_all_buf, global_bad))
            else:
                thresh = self.cand[:, 0]
                local_bad = (self.row_bad_buf.amax() > 0).to(torch.int32).reshape(1)
                self.force_all_buf.copy_(torch.maximum(self.force_all_buf, local_bad))
            self.thresh.copy_(thresh)
            upper = scores + nscale[:, None] * self.bounds[None, :]
            finite_row = (
                torch.isfinite(thresh)
                & torch.isfinite(xn)
                & torch.isfinite(nscale)
            )
            prune_keep = valid_tok[None, :] & (
                (~coarse_finite) | (~((upper + eps[:, None]) < thresh[:, None]))
            )
            physical = torch.ones_like(prune_keep)
            row_keep = torch.where(finite_row[:, None], prune_keep, physical)
            all_tiles = (self.force_all_buf[0] != 0).expand(rows, local_vocab)
            keep = torch.where(all_tiles, physical, active_bool[:, None] & row_keep)
            tiles = local_vocab // CERT_TILE_N
            mask = keep.reshape(rows, tiles, CERT_TILE_N).any(dim=(0, 2)).to(torch.uint8)
            self.cta_mask.copy_(mask)
            local_output.fill_(float("-inf"))
        else:
            if force_initial_tensor is not None:
                force_all_cpu = bool(force_initial_tensor.item() != 0)
            else:
                force_all_cpu = bool(force_scalar)
            local = cert_compute_local_candidates(
                coarse,
                self.bounds,
                l2_norm=l2_norm,
                x=source,
                eligible=eligible,
                temperature=temp,
                seeds=seeds,
                positions=positions,
                vocab_offset=self.vocab_offset,
                cert_sampled=sampled_t,
                force_all=force_all_cpu,
                noise_fn=None,
                logical_vocab_size=self.logical_vocab_size,
                active=active_bool,
                l2_norm_factor=1.001,
            )
            self.xn.copy_(local["xn"])
            self.nscale.copy_(local["nscale"])
            self.eps.copy_(local["eps"])
            self.cand.zero_()
            self.cand[:, 0].copy_(local["candidates"])
            if self.cand_cols >= 2:
                self.cand[:, 1].copy_(local["row_bad"].to(torch.float32))
            self.row_bad_buf.copy_((local["row_bad"] & active_bool).to(torch.int32))
            if self.cand_gather is not None:
                gathered = self.cand_gather(self.cand)
                gathered_view = gathered.view(rows, self.cand_world, self.cand_cols)
                thresh = gathered_view[:, :, 0].amax(dim=1)
                global_force = bool(local["force_all"]) or bool(
                    (gathered_view[:, :, 1] > 0.0).any().item()
                )
            else:
                thresh = self.cand[:, 0]
                global_force = bool(local["force_all"])
            if force_initial_tensor is not None:
                global_force = global_force or bool(force_initial_tensor.item() != 0)
            else:
                global_force = global_force or bool(force_scalar)
            self.force_all_buf[0] = 1 if global_force else 0
            self.thresh.copy_(thresh)
            mask = cert_compute_cta_mask(
                coarse,
                self.bounds,
                l2_norm=l2_norm,
                x=source,
                thresh=self.thresh,
                temperature=temp,
                seeds=seeds,
                positions=positions,
                vocab_offset=self.vocab_offset,
                cert_sampled=sampled_t,
                force_all=global_force,
                eligible=eligible,
                noise_fn=None,
                xn=local["xn"],
                nscale=local["nscale"],
                eps=local["eps"],
                logical_vocab_size=self.logical_vocab_size,
                active=active_bool,
                l2_norm_factor=1.001,
            )
            self.cta_mask.copy_(mask)
            local_output.fill_(float("-inf"))
        self._masked_gemv(source, local_output)
        return local_output

    def __call__(self, source, *, row_indices=None, l2_norm=None, cert_context=None):
        if (
            not isinstance(source, torch.Tensor)
            or source.shape != (self.rows, self.hidden)
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
            or source.device != self.device
        ):
            raise ValueError(
                f"certified LM head source must be contiguous BF16 "
                f"{(self.rows, self.hidden)} on {self.device}"
            )
        row_indices = self.row_indices if row_indices is None else row_indices
        if row_indices is not None:
            if (
                not isinstance(row_indices, torch.Tensor)
                or row_indices.dtype != torch.int64
                or row_indices.device != self.device
                or row_indices.ndim != 1
            ):
                raise ValueError("certified LM head row_indices must be a 1D int64 device tensor")
        local_output = self.local_output
        if local_output is None:
            local_output = self._allocate_local_output()
        if cert_context is None:
            self.force_all_buf.fill_(1)
            self.cta_mask.fill_(1)
            local_output.fill_(float("-inf"))
            self._masked_gemv(source, local_output)
        else:
            coarse = self.projection(source)
            if coarse is None:
                coarse = self.coarse_logits
            if (
                not isinstance(coarse, torch.Tensor)
                or coarse.shape != (self.rows, self.local_vocab)
                or coarse.dtype != torch.float32
                or not coarse.is_contiguous()
                or coarse.device != self.device
            ):
                raise ValueError("certified LM head coarse projection must produce contiguous FP32 rows")
            self._run_certified(source, coarse, local_output, l2_norm, cert_context)
        if self.local_only:
            if self.output is None:
                return local_output if row_indices is None else local_output[row_indices]
            if row_indices is not None:
                self.output.copy_(local_output[row_indices])
                return self.output
            return local_output
        if self.gather_chunk >= self.gather_rows:
            gathered = self.gather(local_output[: self.gather_rows])
        else:
            full_end = self.gather_rows - self.gather_remainder
            gathered = torch.empty(
                (self.gather_rows, self.gather_columns),
                dtype=local_output.dtype,
                device=source.device,
            )
            for start in range(0, full_end, self.gather_chunk):
                self.gather(
                    local_output[start : start + self.gather_chunk],
                    output=gathered[start : start + self.gather_chunk],
                )
            if self.gather_remainder:
                self.gather_tail(
                    local_output[full_end : self.gather_rows],
                    output=gathered[full_end : self.gather_rows],
                )
        if self.output is None:
            if row_indices is None and not self.padded:
                return gathered
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            selected = gathered[:, : shape[1]] if row_indices is None else gathered[row_indices, : shape[1]]
            return output.copy_(selected)
        if row_indices is not None:
            self.output.copy_(gathered[row_indices, : self.output.shape[1]])
        elif self.padded:
            self.output.copy_(gathered[:, : self.output.shape[1]])
        return self.output


_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@weight_container(("wo_a", "wo_b"))
@dataclass(frozen=True)
class MXFP4GroupedOutputWeight:
    """Grouped low-rank WO-A weights (one packed matrix per group) plus packed WO-B."""

    wo_a: tuple[object, ...]
    wo_b: object
    groups: int
    group_width: int
    rank: int
    hidden: int
    wo_a_stacked: object | None = None


def _scale_storage_bytes(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.dtype == torch.uint8:
        return tensor
    if tensor.dtype == torch.float8_e8m0fnu:
        return tensor.view(torch.uint8)
    raise ValueError(f"{name} must use uint8 or float8_e8m0fnu UE8M0 storage")


def _unswizzle_f8_128x4_scales(scale_mma: torch.Tensor, rows: int, k_blocks: int) -> torch.Tensor:
    """Return contiguous uint8 ``[rows, k_blocks]`` from an F8_128x4 or linear SM89 scale view."""
    if type(rows) is not int or rows < 0 or type(k_blocks) is not int or k_blocks <= 0:
        raise ValueError("MXFP4 scale unswizzle requires non-negative rows and positive k_blocks")
    if not isinstance(scale_mma, torch.Tensor):
        raise ValueError("scale_mma must be a torch.Tensor")
    if scale_mma.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError("scale_mma must use uint8 or float8_e8m0fnu UE8M0 storage")
    if scale_mma.ndim == 6:
        nt = -(-rows // 128)
        kt = -(-k_blocks // 4)
        expected = (32, 4, nt, 4, kt, 1)
        if tuple(scale_mma.shape) != expected:
            raise ValueError(
                f"6D MXFP4 scale_mma must have shape {expected}, got {tuple(scale_mma.shape)}"
            )
        phys = scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous()
        return (
            phys.permute(0, 1, 4, 3, 2, 5)
            .reshape(1, nt * 128, kt * 4)[0, :rows, :k_blocks]
            .view(torch.uint8)
            .contiguous()
        )
    if scale_mma.ndim == 3:
        if (
            int(scale_mma.shape[0]) != 1
            or int(scale_mma.shape[1]) < rows
            or int(scale_mma.shape[2]) < k_blocks
        ):
            raise ValueError(
                "3D linear MXFP4 scale_mma must have shape [1, >=rows, >=k_blocks], "
                f"got {tuple(scale_mma.shape)} for rows={rows}, k_blocks={k_blocks}"
            )
        return scale_mma[0, :rows, :k_blocks].view(torch.uint8).contiguous()
    raise ValueError(
        f"MXFP4 scale_mma must be a 6D F8_128x4 view or 3D linear SM89 view, got ndim={scale_mma.ndim}"
    )


def dequantize_mxfp4_weight(weight) -> torch.Tensor:
    """Reconstruct FP32 ``[rows, in_features]`` from packed MXFP4 values and UE8M0 scales."""
    if not hasattr(weight, "values") or not hasattr(weight, "scale_mma"):
        raise ValueError("dequantize_mxfp4_weight requires an MXFP4LinearWeight")
    packed = weight.values
    if not isinstance(packed, torch.Tensor) or packed.ndim != 2 or packed.dtype != torch.uint8:
        raise ValueError("MXFP4 values must be a 2D uint8 tensor of packed nibbles")
    rows, packed_columns = map(int, packed.shape)
    padded_columns = packed_columns * 2
    columns = int(getattr(weight, "in_features", padded_columns))
    if not 0 < columns <= padded_columns:
        raise ValueError(
            f"MXFP4 in_features={columns} must satisfy 0 < in_features <= {padded_columns}"
        )
    if padded_columns % 32 != 0:
        raise ValueError(
            f"MXFP4 padded columns must be divisible by 32, got {padded_columns}"
        )
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    codes = torch.stack((low, high), dim=-1).reshape(rows, padded_columns)
    magnitude = (codes & 0x07).to(torch.long)
    sign = torch.where(((codes >> 3) & 1) != 0, -1.0, 1.0)
    scales = _unswizzle_f8_128x4_scales(weight.scale_mma, rows, padded_columns // 32)
    levels = torch.tensor(_E2M1_LEVELS, dtype=torch.float32, device=packed.device)
    factors = torch.exp2(scales.to(torch.float32) - 127.0)
    full = (
        levels[magnitude.to(torch.long)] * sign * factors.repeat_interleave(32, dim=-1)
    ).contiguous()
    return full[:, :columns].contiguous()


def _quantize_mxfp4_blocks(
    rows: int, columns: int, *, device, rows_per_chunk: int, read_chunk, in_features=None
):
    """Pack FP32 rows into MXFP4 using per-block L3-MSE UE8M0 scale selection."""
    from b12x.gemm.blockscaled import pack_weight
    from b12x.quantization import swizzle_block_scale

    MXFP4LinearWeight = _load_mxfp4_linear_weight()
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("MXFP4 quantization requires a positive rows_per_chunk")
    if type(rows) is not int or rows < 1 or type(columns) is not int or columns < 32 or columns % 32:
        raise ValueError("MXFP4 quantization requires positive rows and 32-aligned columns")
    logical_in = columns if in_features is None else int(in_features)
    if not 0 < logical_in <= columns:
        raise ValueError(
            f"MXFP4 logical in_features must satisfy 0 < in_features <= {columns}, got {logical_in}"
        )
    device = torch.device(device)
    levels = torch.tensor(_E2M1_LEVELS, dtype=torch.float32, device=device)
    values = persistent_empty((rows, columns // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, columns // 32), dtype=torch.uint8, device=device)
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        block = read_chunk(start, end).float().reshape(-1, columns // 32, 32)
        amax = block.abs().amax(dim=-1)
        positive = amax > 0
        amax_safe = torch.where(positive, amax, torch.ones_like(amax)).unsqueeze(-1)
        ratio = (amax / 6.0).clamp_min(2.0 ** -127)
        e_amax = torch.where(
            positive,
            (torch.ceil(torch.log2(ratio)).to(torch.int32) + 127).clamp(0, 254),
            torch.zeros_like(amax, dtype=torch.int32),
        )
        candidate_exponents = (
            e_amax,
            (e_amax - 1).clamp_min(0),
            (e_amax - 2).clamp_min(0),
        )
        best_e = e_amax
        best_mag = None
        best_err = None
        for index, exponent in enumerate(candidate_exponents):
            scale = torch.exp2(exponent.to(torch.float32) - 127.0)
            q = block / scale.unsqueeze(-1)
            a = q.abs()
            mag = torch.zeros_like(a, dtype=torch.long)
            mag = torch.where(a > 0.25, torch.full_like(mag, 1), mag)
            mag = torch.where(a >= 0.75, torch.full_like(mag, 2), mag)
            mag = torch.where(a > 1.25, torch.full_like(mag, 3), mag)
            mag = torch.where(a >= 1.75, torch.full_like(mag, 4), mag)
            mag = torch.where(a > 2.5, torch.full_like(mag, 5), mag)
            mag = torch.where(a >= 3.5, torch.full_like(mag, 6), mag)
            mag = torch.where(a > 5.0, torch.full_like(mag, 7), mag)
            mag_levels = levels[mag]
            reconstructed = torch.where(block < 0, -mag_levels, mag_levels) * scale.unsqueeze(-1)
            err = ((block - reconstructed) / amax_safe).square().sum(dim=-1)
            if index == 0:
                best_mag, best_err = mag, err
            else:
                better = err < best_err
                best_e = torch.where(better, exponent, best_e)
                best_mag = torch.where(better.unsqueeze(-1), mag, best_mag)
                best_err = torch.where(better, err, best_err)
        zero_block = (~positive).unsqueeze(-1)
        sign = (block < 0).to(torch.uint8)
        codes = best_mag.to(torch.uint8) | (sign << 3)
        codes = torch.where(zero_block, torch.zeros_like(codes), codes)
        codes = codes.reshape(-1, columns)
        best_e = torch.where(~positive, torch.zeros_like(best_e), best_e)
        values[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[start:end] = best_e.to(torch.uint8)
    swizzled = swizzle_block_scale(scales.view(torch.float8_e8m0fnu), allocate=persistent_empty)
    if device.type == "cuda":
        packed = pack_weight(values, swizzled, recipe="mxfp4", allocate=persistent_empty)
        if logical_in != columns:
            packed = replace(packed, in_features=logical_in)
        return packed
    from b12x._lib.intrinsics.reference import as_grouped_scale_view_mx

    return MXFP4LinearWeight(
        values,
        as_grouped_scale_view_mx(swizzled.view(torch.uint8).reshape(1, -1), rows, columns),
        logical_in,
        rows,
    )


def _load_mxfp4_linear_weight():
    from b12x.gemm.blockscaled import MXFP4LinearWeight

    return MXFP4LinearWeight


def _mxfp8_matrix_from_linear(weight):
    rows_obj = getattr(weight, "weight", weight)
    if not hasattr(rows_obj, "values") or not hasattr(rows_obj, "scale_mma"):
        raise ValueError("MXFP8LinearWeight must expose values and scale_mma")
    return rows_obj


def _mxfp4_scale_group(scale_rows, scale_mma, g: int, groups: int, rows: int, cols: int) -> torch.Tensor:
    k_blocks = cols // 32
    if scale_rows is not None:
        sr = _scale_storage_bytes(scale_rows, "scale_rows")
        if sr.ndim == 3:
            if int(sr.shape[0]) == groups and int(sr.shape[1]) >= rows and int(sr.shape[2]) >= k_blocks:
                return sr[g, :rows, :k_blocks].contiguous()
            if int(sr.shape[0]) == 1 and int(sr.shape[1]) >= groups * rows and int(sr.shape[2]) >= k_blocks:
                return sr[0, g * rows:(g + 1) * rows, :k_blocks].contiguous()
        elif sr.ndim == 2:
            if groups == 1 and int(sr.shape[0]) >= rows and int(sr.shape[1]) >= k_blocks:
                return sr[:rows, :k_blocks].contiguous()
            if int(sr.shape[0]) >= groups * rows and int(sr.shape[1]) >= k_blocks:
                return sr[g * rows:(g + 1) * rows, :k_blocks].contiguous()
        raise ValueError(
            f"MXFP8 wo_a scale_rows shape {tuple(sr.shape)} cannot be sliced for group {g} "
            f"of {groups} with rows={rows}, k_blocks={k_blocks}"
        )
    if not isinstance(scale_mma, torch.Tensor):
        raise ValueError("MXFP8 weight requires scale_rows or scale_mma")
    if scale_mma.ndim == 6:
        if int(scale_mma.shape[5]) == groups:
            group_view = scale_mma[..., g:g + 1]
        elif int(scale_mma.shape[5]) == 1 and groups == 1:
            group_view = scale_mma
        elif int(scale_mma.shape[5]) == 1:
            raise ValueError("shared single-group scale_mma cannot represent multiple WO-A groups")
        else:
            raise ValueError(
                f"6D scale_mma group extent {scale_mma.shape[5]} disagrees with groups={groups}"
            )
        return _unswizzle_f8_128x4_scales(group_view, rows, k_blocks)
    if scale_mma.ndim == 3:
        if int(scale_mma.shape[0]) == groups:
            group_view = scale_mma[g:g + 1]
        elif int(scale_mma.shape[0]) == 1 and groups == 1:
            group_view = scale_mma
        else:
            raise ValueError(
                f"3D linear scale_mma batch extent {scale_mma.shape[0]} disagrees with groups={groups}"
            )
        return _unswizzle_f8_128x4_scales(group_view, rows, k_blocks)
    if scale_mma.ndim == 2:
        if groups != 1:
            raise ValueError("2D scale_mma is only valid for a single MXFP8 matrix")
        return _unswizzle_f8_128x4_scales(scale_mma.unsqueeze(0), rows, k_blocks)
    raise ValueError(f"unsupported MXFP8 scale_mma ndim={scale_mma.ndim}")


def _mxfp8_values_group(values: torch.Tensor, g: int, *, groups: int, rows: int, cols: int) -> torch.Tensor:
    if not isinstance(values, torch.Tensor) or values.dtype != torch.float8_e4m3fn:
        raise ValueError("MXFP8 weights require float8_e4m3fn values")
    shape = tuple(values.shape)
    if len(shape) == 2:
        if shape == (rows, cols) and groups == 1:
            return values
        if shape == (groups * rows, cols):
            return values[g * rows:(g + 1) * rows]
    elif len(shape) == 3:
        if shape == (groups, rows, cols):
            return values[g]
        if shape == (rows, cols, groups):
            return values[:, :, g]
        if groups == 1 and shape == (rows, cols, 1):
            return values[:, :, 0]
        if groups == 1 and shape == (1, rows, cols):
            return values[0]
    raise ValueError(
        f"MXFP8 values shape {shape} cannot be sliced for group {g} of {groups} "
        f"with rows={rows}, cols={cols}"
    )


def _mxfp8_group_read_chunk(values_group: torch.Tensor, scales_group: torch.Tensor, cols: int):
    k_blocks = cols // 32

    def read_chunk(start: int, end: int) -> torch.Tensor:
        chunk = values_group[start:end].float().reshape(-1, k_blocks, 32)
        factors = torch.exp2(scales_group[start:end].to(torch.float32) - 127.0).unsqueeze(-1)
        return (chunk * factors).reshape(end - start, cols)

    return read_chunk


def _mxfp8_linear_group_reader(linear, g: int, *, groups: int, rows: int, cols: int):
    rows_obj = _mxfp8_matrix_from_linear(linear)
    if rows < 1 or cols < 32 or cols % 32:
        raise ValueError("MXFP8 source for MXFP4 quantization requires 32-aligned columns and positive rows")
    values = rows_obj.values
    values_group = _mxfp8_values_group(values, g, groups=groups, rows=rows, cols=cols)
    scale_rows = getattr(rows_obj, "scale_rows", None)
    scale_mma = getattr(rows_obj, "scale_mma", None)
    scales_group = _mxfp4_scale_group(scale_rows, scale_mma, g, groups, rows, cols)
    if not values_group.is_contiguous():
        values_group = values_group.contiguous()
    return _mxfp8_group_read_chunk(values_group, scales_group, cols)


@torch.no_grad()
def mxfp4_draft_head(weight: torch.Tensor, *, rows_per_chunk: int = 1024):
    """Quantize a BF16 ``[vocab, hidden]`` head shard to L3-MSE MXFP4."""
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("MXFP4 draft head conversion requires a positive chunk size")
    if not isinstance(weight, torch.Tensor):
        raise ValueError("MXFP4 draft head requires a torch.Tensor")
    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.shape[0] % 64
        or weight.shape[1] % 128
    ):
        raise ValueError(
            "MXFP4 draft head requires contiguous BF16 storage with 64-aligned rows and 128-aligned columns"
        )
    rows, columns = map(int, weight.shape)
    return _quantize_mxfp4_blocks(
        rows,
        columns,
        device=weight.device,
        rows_per_chunk=rows_per_chunk,
        read_chunk=lambda start, end: weight[start:end].float(),
    )


@torch.no_grad()
def mxfp4_draft_projection(weight, *, rows_per_chunk: int = 1024, k_alignment: int = 32):
    """Quantize BF16, MXFP8, block-FP8, or existing MXFP4 draft projection weights."""
    from .block_fp8 import BlockFP8Weight

    MXFP4LinearWeight = _load_mxfp4_linear_weight()
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("MXFP4 draft projection conversion requires a positive chunk size")
    if type(k_alignment) is not int or k_alignment < 32 or k_alignment % 32 != 0:
        raise ValueError(
            "MXFP4 draft projection requires a positive 32-aligned k_alignment "
            f"divisible by 32, got {k_alignment!r}"
        )

    def _padded_k(k: int) -> int:
        return ((k + k_alignment - 1) // k_alignment) * k_alignment

    def _pad_reader(reader, logical_k: int, padded_k: int, *, source_k: int | None = None):
        src_k = logical_k if source_k is None else source_k
        if padded_k == logical_k and src_k == logical_k:
            return reader

        def read(start: int, end: int) -> torch.Tensor:
            chunk = reader(start, end)[:, :logical_k]
            if padded_k == logical_k:
                return chunk
            return torch.nn.functional.pad(chunk, (0, padded_k - logical_k))

        return read

    if isinstance(weight, MXFP4LinearWeight):
        padded_in = int(getattr(weight, "padded_in_features", weight.values.shape[1] * 2))
        if padded_in % k_alignment == 0:
            return weight
        logical_in = int(getattr(weight, "in_features", weight.values.shape[1] * 2))
        dequantized = dequantize_mxfp4_weight(weight)
        padded_k = _padded_k(logical_in)
        return _quantize_mxfp4_blocks(
            int(dequantized.shape[0]),
            padded_k,
            device=dequantized.device,
            rows_per_chunk=rows_per_chunk,
            read_chunk=_pad_reader(
                lambda start, end: dequantized[start:end], logical_in, padded_k
            ),
            in_features=logical_in,
        )
    if isinstance(weight, torch.Tensor):
        if weight.ndim != 2:
            raise ValueError(
                "MXFP4 draft projection requires a contiguous BF16 matrix with 64-aligned rows"
            )
        column_alignment = 128 if k_alignment == 32 else 32
        if (
            weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.shape[0] % 64
            or weight.shape[1] % column_alignment
        ):
            raise ValueError(
                "MXFP4 draft projection requires a contiguous BF16 matrix with 64-aligned rows "
                f"and {column_alignment}-aligned columns"
            )
        rows, columns = map(int, weight.shape)
        padded_k = _padded_k(columns)
        return _quantize_mxfp4_blocks(
            rows,
            padded_k,
            device=weight.device,
            rows_per_chunk=rows_per_chunk,
            read_chunk=_pad_reader(
                lambda start, end: weight[start:end].float(), columns, padded_k
            ),
            in_features=columns,
        )
    try:
        from b12x.gemm.blockscaled import MXFP8LinearWeight
    except ImportError:
        MXFP8LinearWeight = ()
    if isinstance(weight, MXFP8LinearWeight):
        rows_obj = _mxfp8_matrix_from_linear(weight)
        values = rows_obj.values
        if not isinstance(values, torch.Tensor) or values.ndim != 2:
            raise ValueError("MXFP4 draft projection requires 2D MXFP8 values")
        rows, padded_cols = map(int, values.shape)
        device = values.device
        in_features = int(getattr(weight, "in_features", padded_cols))
        if (
            values.dtype != torch.float8_e4m3fn
            or padded_cols < 32
            or padded_cols % 32
            or rows < 1
            or not values.is_contiguous()
            or not 0 < in_features <= padded_cols
            or int(getattr(weight, "padded_in_features", padded_cols)) != padded_cols
        ):
            raise ValueError(
                "MXFP4 draft projection requires contiguous 2D MXFP8 storage with positive rows, "
                "32-aligned padded columns, and 0 < in_features <= padded columns"
            )
        scale_rows = getattr(rows_obj, "scale_rows", None)
        scale_mma = getattr(rows_obj, "scale_mma", None)
        if scale_rows is None and scale_mma is None:
            raise ValueError("MXFP4 draft projection requires MXFP8 scale_rows or scale_mma")
        if scale_rows is not None:
            sr = _scale_storage_bytes(scale_rows, "scale_rows")
            if (
                sr.ndim != 3
                or int(sr.shape[0]) != 1
                or int(sr.shape[1]) < rows
                or int(sr.shape[2]) < padded_cols // 32
            ):
                raise ValueError(
                    f"MXFP8 scale_rows must have shape [1, >=rows, >=columns/32], got {tuple(sr.shape)}"
                )
            scales_e8m0 = sr[0, :rows, : padded_cols // 32].contiguous()
        else:
            scales_e8m0 = _unswizzle_f8_128x4_scales(scale_mma, rows, padded_cols // 32)
        padded_k = _padded_k(in_features)
        reader = _pad_reader(
            _mxfp8_group_read_chunk(values, scales_e8m0, padded_cols),
            in_features,
            padded_k,
            source_k=padded_cols,
        )
        return _quantize_mxfp4_blocks(
            rows,
            padded_k,
            device=device,
            rows_per_chunk=rows_per_chunk,
            read_chunk=reader,
            in_features=in_features,
        )
    if isinstance(weight, BlockFP8Weight):
        vals_fp8 = weight.values
        scales_fp32 = weight.scales
        if not isinstance(vals_fp8, torch.Tensor) or vals_fp8.ndim != 2:
            raise ValueError("MXFP4 draft projection requires 2D block-FP8 values")
        rows, columns = map(int, vals_fp8.shape)
        device = vals_fp8.device
        if (
            vals_fp8.dtype != torch.float8_e4m3fn
            or scales_fp32.dtype != torch.float32
            or rows % 128
            or columns % 128
            or not vals_fp8.is_contiguous()
            or not scales_fp32.is_contiguous()
            or scales_fp32.device != device
            or scales_fp32.shape != (rows // 128, columns // 128)
        ):
            raise ValueError(
                "MXFP4 draft projection requires contiguous block-FP8 storage with 128-aligned dimensions and FP32 scales"
            )
        padded_k = _padded_k(columns)
        block_reader = lambda start, end: (
            vals_fp8[start:end].float().reshape(-1, columns // 128, 128)
            * scales_fp32[torch.arange(start, end, device=device) // 128].unsqueeze(-1)
        ).reshape(end - start, columns)
        return _quantize_mxfp4_blocks(
            rows,
            padded_k,
            device=device,
            rows_per_chunk=rows_per_chunk,
            read_chunk=_pad_reader(block_reader, columns, padded_k),
            in_features=columns,
        )
    raise ValueError(
        "MXFP4 draft projection requires MXFP4LinearWeight, BF16, MXFP8LinearWeight, or BlockFP8Weight; "
        f"got {type(weight).__name__}"
    )


@torch.no_grad()
def mxfp4_draft_wo_output(output_weight, *, rows_per_chunk: int = 1024) -> MXFP4GroupedOutputWeight:
    """Quantize grouped draft WO-A and WO-B weights to L3-MSE MXFP4."""
    from .block_fp8 import BlockFP8Weight

    MXFP4LinearWeight = _load_mxfp4_linear_weight()
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("MXFP4 draft WO conversion requires a positive chunk size")
    if isinstance(output_weight, MXFP4GroupedOutputWeight):
        return output_weight
    if isinstance(output_weight, dict):
        if "wo_a" not in output_weight or "wo_b" not in output_weight or "groups" not in output_weight:
            raise ValueError("MXFP4 draft WO output dict requires wo_a, wo_b, and groups")
        wo_a = output_weight["wo_a"]
        wo_b = output_weight["wo_b"]
        groups = output_weight["groups"]
        if type(groups) is not int or groups < 1:
            raise ValueError("MXFP4 draft WO output groups must be a positive integer")
        if not isinstance(wo_a, torch.Tensor) or not isinstance(wo_b, torch.Tensor):
            raise ValueError("MXFP4 draft WO output dict requires tensor wo_a and wo_b")
        if wo_a.dtype != torch.bfloat16 or wo_b.dtype != torch.bfloat16:
            raise ValueError("MXFP4 draft WO output dict requires BF16 wo_a and wo_b tensors")
        if wo_a.device != wo_b.device:
            raise ValueError("MXFP4 draft WO output dict requires wo_a and wo_b on the same device")
        if wo_a.ndim == 2:
            if wo_a.shape[0] % groups:
                raise ValueError("MXFP4 draft WO output wo_a rows must be divisible by groups")
            rank = int(wo_a.shape[0] // groups)
            group_width = int(wo_a.shape[1])
        elif wo_a.ndim == 3 and int(wo_a.shape[0]) == groups:
            rank, group_width = int(wo_a.shape[1]), int(wo_a.shape[2])
            wo_a = wo_a.reshape(groups * rank, group_width)
        else:
            raise ValueError(
                "MXFP4 draft WO output dict wo_a must be [groups*rank, group_width] or [groups, rank, group_width]"
            )
        if wo_b.ndim != 2 or int(wo_b.shape[1]) != groups * rank:
            raise ValueError(
                f"MXFP4 draft WO output dict wo_b must have shape [hidden, {groups * rank}], "
                f"got {tuple(wo_b.shape)}"
            )
        hidden = int(wo_b.shape[0])
        if group_width % 32:
            raise ValueError("MXFP4 draft WO output group_width must be divisible by 32")

        def read_wo_a_group(g: int):
            base = g * rank

            def read(start: int, end: int) -> torch.Tensor:
                return wo_a[base + start:base + end].float()

            return read

        def read_wo_b(start: int, end: int) -> torch.Tensor:
            return wo_b[start:end].float()

        wo_a_weights = tuple(
            _quantize_mxfp4_blocks(
                rank,
                group_width,
                device=wo_a.device,
                rows_per_chunk=rows_per_chunk,
                read_chunk=read_wo_a_group(g),
            )
            for g in range(groups)
        )
        wo_b_weight = _quantize_mxfp4_blocks(
            hidden,
            groups * rank,
            device=wo_b.device,
            rows_per_chunk=rows_per_chunk,
            read_chunk=read_wo_b,
        )
        return MXFP4GroupedOutputWeight(
            wo_a=wo_a_weights,
            wo_b=wo_b_weight,
            groups=groups,
            group_width=group_width,
            rank=rank,
            hidden=hidden,
        )
    if not (
        hasattr(output_weight, "wo_a")
        and hasattr(output_weight, "wo_b")
        and hasattr(output_weight, "groups")
        and hasattr(output_weight, "group_width")
        and hasattr(output_weight, "rank")
        and hasattr(output_weight, "hidden")
    ):
        raise ValueError(
            "MXFP4 draft WO output requires wo_projection.Weights, a dict, or MXFP4GroupedOutputWeight; "
            f"got {type(output_weight).__name__}"
        )
    groups = int(output_weight.groups)
    group_width = int(output_weight.group_width)
    rank = int(output_weight.rank)
    hidden = int(output_weight.hidden)
    if groups < 1 or rank < 1 or group_width < 32 or group_width % 32 or hidden < 1:
        raise ValueError("MXFP4 draft WO output has invalid grouped WO geometry")
    wo_a = output_weight.wo_a
    wo_b = output_weight.wo_b
    device = None
    for candidate in (
        wo_b,
        getattr(wo_b, "values", None),
        getattr(getattr(wo_b, "weight", None), "values", None),
        getattr(wo_b, "weight", None),
    ):
        dev = getattr(candidate, "device", None)
        if dev is not None:
            device = dev
            break
    if device is None:
        raise ValueError("MXFP4 draft WO output requires device-backed weights")
    wo_a_weights = []
    for g in range(groups):
        if isinstance(wo_a, torch.Tensor):
            if wo_a.ndim == 2 and int(wo_a.shape[0]) == groups * rank and int(wo_a.shape[1]) == group_width:
                base = g * rank
                read_chunk = lambda start, end, base=base, wo_a=wo_a: wo_a[base + start:base + end].float()
            elif wo_a.ndim == 3 and tuple(wo_a.shape) == (groups, rank, group_width):
                read_chunk = lambda start, end, g=g, wo_a=wo_a: wo_a[g, start:end].float()
            elif wo_a.ndim == 3 and tuple(wo_a.shape) == (rank, group_width, groups):
                read_chunk = lambda start, end, g=g, wo_a=wo_a: wo_a[start:end, :, g].float()
            else:
                raise ValueError("MXFP4 draft WO output wo_a tensor geometry does not match output_weight")
        elif isinstance(wo_a, (tuple, list)):
            if len(wo_a) != groups:
                raise ValueError("MXFP4 draft WO output wo_a tuple length must match groups")
            group_weight = wo_a[g]
            if isinstance(group_weight, MXFP4LinearWeight):
                wo_a_weights.append(group_weight)
                continue
            if isinstance(group_weight, torch.Tensor):
                if group_weight.ndim != 2 or tuple(group_weight.shape) != (rank, group_width):
                    raise ValueError("MXFP4 draft WO output wo_a group geometry mismatch")
                read_chunk = lambda start, end, w=group_weight: w[start:end].float()
            elif isinstance(group_weight, BlockFP8Weight):
                vals = group_weight.values
                scales = group_weight.scales
                if (
                    not isinstance(vals, torch.Tensor)
                    or vals.ndim != 2
                    or tuple(vals.shape) != (rank, group_width)
                    or scales.shape != (rank // 128, group_width // 128)
                ):
                    raise ValueError("MXFP4 draft WO output block-FP8 group geometry mismatch")
                read_chunk = lambda start, end, vals=vals, scales=scales: (
                    vals[start:end].float().reshape(-1, group_width // 128, 128)
                    * scales[torch.arange(start, end, device=vals.device) // 128].unsqueeze(-1)
                ).reshape(end - start, group_width)
            elif getattr(getattr(group_weight, "weight", group_weight), "scale_mma", None) is not None:
                read_chunk = _mxfp8_linear_group_reader(
                    group_weight, 0, groups=1, rows=rank, cols=group_width
                )
            else:
                raise ValueError("MXFP4 draft WO output wo_a group type is unsupported")
        elif hasattr(wo_a, "values") and hasattr(wo_a, "scale_mma"):
            read_chunk = _mxfp8_linear_group_reader(
                type("_WoA", (), {"weight": wo_a})(), g, groups=groups, rows=rank, cols=group_width
            )
        elif getattr(getattr(wo_a, "weight", wo_a), "scale_mma", None) is not None:
            read_chunk = _mxfp8_linear_group_reader(
                wo_a, g, groups=groups, rows=rank, cols=group_width
            )
        else:
            raise ValueError("MXFP4 draft WO output wo_a is unsupported")
        wo_a_weights.append(
            _quantize_mxfp4_blocks(
                rank,
                group_width,
                device=device,
                rows_per_chunk=rows_per_chunk,
                read_chunk=read_chunk,
            )
        )
    wo_b_k = groups * rank
    if isinstance(wo_b, torch.Tensor):
        if wo_b.ndim != 2 or wo_b.dtype != torch.bfloat16 or tuple(wo_b.shape) != (hidden, wo_b_k):
            raise ValueError("MXFP4 draft WO output wo_b tensor geometry or dtype mismatch")
        read_wo_b = lambda start, end: wo_b[start:end].float()
    elif isinstance(wo_b, BlockFP8Weight):
        vals, scales = wo_b.values, wo_b.scales
        if (
            not isinstance(vals, torch.Tensor)
            or vals.ndim != 2
            or tuple(vals.shape) != (hidden, wo_b_k)
            or scales.shape != (hidden // 128, wo_b_k // 128)
        ):
            raise ValueError("MXFP4 draft WO output block-FP8 wo_b geometry mismatch")
        read_wo_b = lambda start, end: (
            vals[start:end].float().reshape(-1, wo_b_k // 128, 128)
            * scales[torch.arange(start, end, device=vals.device) // 128].unsqueeze(-1)
        ).reshape(end - start, wo_b_k)
    elif hasattr(getattr(wo_b, "weight", wo_b), "scale_mma"):
        rows_obj = _mxfp8_matrix_from_linear(wo_b)
        values = rows_obj.values
        if not isinstance(values, torch.Tensor):
            raise ValueError("MXFP4 draft WO output wo_b requires tensor values")
        shape = tuple(values.shape)
        if len(shape) == 3 and shape[2] == 1:
            values = values[:, :, 0]
        elif len(shape) == 3 and shape[0] == 1:
            values = values[0]
        if tuple(values.shape) != (hidden, wo_b_k):
            raise ValueError(
                f"MXFP4 draft WO output wo_b values shape {shape} disagrees with {(hidden, wo_b_k)}"
            )
        scales = _mxfp4_scale_group(
            getattr(rows_obj, "scale_rows", None),
            rows_obj.scale_mma,
            0,
            1,
            hidden,
            wo_b_k,
        )
        read_wo_b = _mxfp8_group_read_chunk(values, scales, wo_b_k)
    else:
        raise ValueError("MXFP4 draft WO output wo_b type is unsupported")
    wo_b_weight = _quantize_mxfp4_blocks(
        hidden,
        wo_b_k,
        device=device,
        rows_per_chunk=rows_per_chunk,
        read_chunk=read_wo_b,
    )
    return MXFP4GroupedOutputWeight(
        wo_a=tuple(wo_a_weights),
        wo_b=wo_b_weight,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )


def _quantize_nvfp4_blocks(rows: int, columns: int, *, device, rows_per_chunk: int, max_abs: torch.Tensor, read_chunk):
    """Pack chunk-dequantized FP32 [chunk, columns] rows into an uncalibrated NVFP4LinearWeight."""
    from b12x.gemm.blockscaled import pack_weight
    from b12x.quantization import swizzle_block_scale

    global_scale = (6.0 * 448.0) / max_abs.float().clamp_min(1e-8)
    values = persistent_empty((rows, columns // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, columns // 16), dtype=torch.float8_e4m3fn, device=device)
    bounds = torch.tensor(_E2M1_BOUNDS, device=device)
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        block = read_chunk(start, end).view(-1, columns // 16, 16)
        scale = (block.abs().amax(-1) / 6.0 * global_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
        effective = scale.float() / global_scale
        quantized = block / torch.where(effective > 0, effective, torch.ones_like(effective)).unsqueeze(-1)
        codes = (
            torch.bucketize(quantized.abs(), bounds, out_int32=True).to(torch.uint8)
            | ((quantized < 0).to(torch.uint8) << 3)
        )
        codes = codes.view(-1, columns)
        values[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[start:end] = scale.view(-1, columns // 16)
    gain = persistent_empty((1,), dtype=torch.float32, device=device)
    gain.copy_((1.0 / global_scale).reshape(1).float())
    return pack_weight(values, swizzle_block_scale(scales, allocate=persistent_empty), recipe="nvfp4",
                       global_scale=gain, global_scale_kind="multiplier", allocate=persistent_empty)


@torch.no_grad()
def nvfp4_draft_head(weight: torch.Tensor, *, rows_per_chunk: int = 1024):
    """Quantize a BF16 [vocab, hidden] head or vocabulary shard to NVFP4 for draft proposals.

    E4M3 scales cover 16 values and one amax-derived FP32 gain covers the shard. A
    proposal distribution only has to be the q that generated it, so verification
    keeps the BF16 head and stays exact.
    """
    if rows_per_chunk < 1:
        raise ValueError("NVFP4 draft head conversion requires a positive chunk size")
    rows, columns = weight.shape
    # Swizzled scales pad rows to 128; a TP4 vocabulary shard holds 38,720.
    if weight.dtype != torch.bfloat16 or columns % 128 or rows % 64 or not weight.is_contiguous():
        raise ValueError("NVFP4 draft head requires a contiguous BF16 head of 64-aligned rows and 128-aligned columns")
    max_abs = torch.zeros((), dtype=weight.dtype, device=weight.device)
    for start in range(0, rows, rows_per_chunk):
        max_abs = torch.maximum(max_abs, weight[start:start + rows_per_chunk].abs().amax())
    return _quantize_nvfp4_blocks(
        rows, columns, device=weight.device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
        read_chunk=lambda start, end: weight[start:end].float(),
    )


@torch.no_grad()
def nvfp4_draft_projection(weight, *, rows_per_chunk: int = 1024):
    """Quantize a BF16, MXFP8, or block-FP8 draft projection weight to NVFP4 without full BF16 materialization."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from .block_fp8 import BlockFP8Weight

    if rows_per_chunk < 1:
        raise ValueError("NVFP4 draft projection conversion requires a positive chunk size")
    if isinstance(weight, torch.Tensor):
        if (weight.ndim != 2 or weight.dtype != torch.bfloat16
                or weight.shape[1] % 128 or weight.shape[0] % 64 or not weight.is_contiguous()):
            raise ValueError(
                "NVFP4 draft projection requires a contiguous BF16 matrix with 64-aligned rows and 128-aligned columns"
            )
        rows, columns = weight.shape
        max_abs = torch.zeros((), dtype=weight.dtype, device=weight.device)
        for start in range(0, rows, rows_per_chunk):
            max_abs = torch.maximum(max_abs, weight[start:start + rows_per_chunk].abs().amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=weight.device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: weight[start:end].float(),
        )
    if isinstance(weight, MXFP8LinearWeight):
        vals_fp8 = weight.weight.values
        if vals_fp8.ndim != 2:
            raise ValueError("NVFP4 draft projection requires 2D MXFP8 values")
        rows, columns = vals_fp8.shape
        device = vals_fp8.device
        if (vals_fp8.dtype != torch.float8_e4m3fn or columns % 128 or rows % 64
                or not vals_fp8.is_contiguous() or weight.padded_in_features != columns
                or weight.in_features != columns):
            raise ValueError(
                "NVFP4 draft projection requires contiguous MXFP8 storage of 64-aligned rows and 128-aligned columns"
            )
        if weight.weight.scale_rows is None:
            raise ValueError("NVFP4 draft projection requires MXFP8 weights with retained scale_rows")
        scales_e8m0 = weight.weight.scale_rows.view(torch.uint8).reshape(rows, columns // 32)
        max_abs = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            block_max = vals_fp8[start:end].float().view(-1, columns // 32, 32).abs().amax(-1)
            scale = torch.exp2(scales_e8m0[start:end].to(torch.float32) - 127.0)
            max_abs = torch.maximum(max_abs, (block_max * scale).amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: (
                vals_fp8[start:end].float().view(-1, columns // 32, 32)
                * torch.exp2(scales_e8m0[start:end].to(torch.float32) - 127.0).unsqueeze(-1)
            ),
        )
    if isinstance(weight, BlockFP8Weight):
        vals_fp8 = weight.values
        scales_fp32 = weight.scales
        if vals_fp8.ndim != 2:
            raise ValueError("NVFP4 draft projection requires 2D block-FP8 values")
        rows, columns = vals_fp8.shape
        device = vals_fp8.device
        if (vals_fp8.dtype != torch.float8_e4m3fn or scales_fp32.dtype != torch.float32
                or rows % 128 or columns % 128
                or not vals_fp8.is_contiguous() or not scales_fp32.is_contiguous()
                or scales_fp32.device != device
                or scales_fp32.shape != (rows // 128, columns // 128)):
            raise ValueError(
                "NVFP4 draft projection requires contiguous block-FP8 storage with 128-aligned dimensions and FP32 scales"
            )
        max_abs = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            block_max = vals_fp8[start:end].float().view(-1, columns // 128, 128).abs().amax(-1)
            row_blocks = torch.arange(start, end, device=device) // 128
            scale = scales_fp32[row_blocks].abs()
            max_abs = torch.maximum(max_abs, (block_max * scale).amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: (
                vals_fp8[start:end].float().view(-1, columns // 128, 128)
                * scales_fp32[torch.arange(start, end, device=device) // 128].unsqueeze(-1)
            ),
        )
    raise ValueError(
        f"NVFP4 draft projection requires BF16, MXFP8LinearWeight, or BlockFP8Weight; got {type(weight).__name__}"
    )


@torch.no_grad()
def mxfp8_draft_head(weight: torch.Tensor, *, rows_per_chunk: int = 1024):
    """Quantize a BF16 [vocab, hidden] vocabulary or proposal head shard to MXFP8.

    Each 32-value input block uses E4M3 values and a power-of-two scale rounded
    upward from its maximum magnitude. Chunking bounds conversion storage.
    """
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
    from b12x.gemm.blockscaled import pack_weight

    if (weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
            or weight.shape[0] % 64 or weight.shape[1] % 128):
        raise ValueError("MXFP8 draft head requires contiguous BF16 storage with 64-aligned rows and 128-aligned columns")
    if rows_per_chunk < 1:
        raise ValueError("MXFP8 draft head conversion requires a positive chunk size")
    rows, columns = weight.shape
    values = persistent_empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    scales = persistent_empty((rows, columns // 32), dtype=torch.uint8, device=weight.device)
    for start in range(0, rows, rows_per_chunk):
        block = quantize_mxfp8_rows_torch(weight[start:start + rows_per_chunk])
        values[start:start + rows_per_chunk].copy_(block.values)
        scales[start:start + rows_per_chunk].copy_(block.scale_rows.view(torch.uint8).reshape(-1, columns // 32))
    return pack_weight(values, scales, recipe="mxfp8", allocate=persistent_empty)
