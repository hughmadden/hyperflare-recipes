# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen GDN prefill on SM103 and SM121 (GB10) through FlashInfer's chunked gated delta rule.

b12x's prefill runs the delta rule one token at a time (``sequential_k1``);
FlashInfer's chunked kernel runs it ~1.7x faster on GB300 and ~3.2x faster on
GB10 (SM121) for a 4096-token chunk. On SM121, ``PreparedGdnPrefill`` also
fuses 4-tap short convolution, QKV de-interleaving, and exact FP32 QK L2-norm
into one Triton pass (followed by a race-free conv-state commit and fused FP32
decay/beta gates) so FlashInfer's ``chunk_gated_delta_rule`` runs with
``use_qk_l2norm_in_kernel=False`` and zero intermediate QKV copy tax.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from b12x.preparation import PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared

from ignition.preparation.triton import launch_triton, warmup_triton
from ignition.preparation.tuning import declare, register_finalizer

from . import sm103
from .native_operator import native_contract, native_plan

_ZERO_CONFIG = triton.Config({}, num_warps=4, num_stages=1)
_ZERO_BLOCK = 2048
_CONV_BT = 16
_GATE_BT = 32


def sm89_chunked_gdn_prefill_enabled(device=None) -> bool:
    """True when SM89 should use FlashInfer's CuTe-DSL ``chunk_gated_delta_rule_sm80`` (9.98-10.71x faster)."""
    raw = os.environ.get("FLARE_SM89_GDN_CHUNKED_PREFILL", "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return False
    if device is None:
        return True
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(dev) == (8, 9)


def is_sm121_chunked_gdn_device(device) -> bool:
    """Return True on SM121 (GB10) unless disabled or WY is explicitly forced."""
    raw_sm121 = os.environ.get("FLARE_SM121_GDN_CHUNKED_PREFILL", "").strip().lower()
    if raw_sm121 in ("0", "false", "off", "no"):
        return False
    raw_wy = os.environ.get("B12X_GDN_PREFILL_WY_CS32", "").strip().lower()
    if raw_wy == "force":
        return False
    if device is None:
        return False
    if isinstance(device, str):
        device = torch.device(device)
    if not isinstance(device, torch.device) or device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    ordinal = torch.cuda.current_device() if device.index is None else int(device.index)
    return tuple(int(x) for x in torch.cuda.get_device_capability(ordinal)) == (12, 1)


def uses_chunked_gdn_prefill(device) -> bool:
    """True when ``device`` uses FlashInfer's chunked GDN prefill path (SM103, SM89, or SM121)."""
    return sm103.is_sm103(device) or sm89_chunked_gdn_prefill_enabled(device) or is_sm121_chunked_gdn_device(device)


@dataclass(frozen=True)
class GdnPrefillQuery:
    tokens: int
    sequences: int
    key_heads: int
    value_heads: int
    use_qk_l2norm: bool = True


CONTRACT = native_contract(component_id="flare.sm103_gdn_prefill", query_type=GdnPrefillQuery,
                           tactics=lambda query: ("chunked",))


@triton.autotune(configs=[_ZERO_CONFIG], key=[])
@triton.jit
def _zero_fresh_rows(State, Fresh, Final, NumSeqs, state_stride, BLOCK: tl.constexpr):
    sequence, head = tl.program_id(0), tl.program_id(1)
    if sequence < tl.load(NumSeqs):
        slot = tl.load(Final + sequence).to(tl.int64)
        if tl.load(Fresh + sequence) & (slot != 0):
            base = State + slot * state_stride + head * (128 * 128)
            for start in range(0, 128 * 128, BLOCK):
                tl.store(base + start + tl.arange(0, BLOCK), tl.zeros((BLOCK,), tl.float32))


@triton.autotune(configs=[_ZERO_CONFIG], key=[])
@triton.jit
def _build_gdn_slot_indices(
    Fresh,
    Init,
    Final,
    QSL,
    NumSeqs,
    ReadIdx,
    WriteIdx,
    SanitizedQSL,
    QSL_BLOCK: tl.constexpr,
    MAX_SEQS: tl.constexpr,
):
    """Map Helios state metadata to FlashInfer slot_mode ``(state_indices, output_state_indices, cu_seqlens)``.

    Uses ``-1`` as FlashInfer's native null/zero sentinel so fresh sequences skip DRAM
    state zeroing, copy-on-write forks (``init != final``) avoid 2 MiB state copies,
    empty/inactive sequences never alias live slots, and null slot 0 stays immutable.
    Sanitizes ``SanitizedQSL[n_seqs+1 .. MAX_SEQS] = QSL[n_seqs]`` in the same 1-warp
    pass so FlashInfer ``chunk_gated_delta_rule`` never sees negative/OOB tail lengths.
    """
    k = tl.arange(0, QSL_BLOCK)
    in_qsl = k <= MAX_SEQS
    in_seq = k < MAX_SEQS
    n_seqs = tl.minimum(tl.maximum(tl.load(NumSeqs), 0), MAX_SEQS)
    total_live = tl.load(QSL + n_seqs)
    q_cur = tl.load(QSL + k, mask=in_qsl, other=0)
    q_san = tl.where(k <= n_seqs, q_cur, total_live)
    tl.store(SanitizedQSL + k, q_san, mask=in_qsl)

    q1 = tl.load(QSL + k + 1, mask=in_seq & (k < n_seqs), other=total_live)
    non_empty = (k < n_seqs) & (q1 > q_san)
    fresh = tl.load(Fresh + k, mask=in_seq, other=1).to(tl.int1)
    init_s = tl.load(Init + k, mask=in_seq, other=0).to(tl.int32)
    final_s = tl.load(Final + k, mask=in_seq, other=0).to(tl.int32)
    r_idx = tl.where(non_empty & (~fresh) & (init_s > 0), init_s, -1)
    w_idx = tl.where(non_empty & (final_s > 0), final_s, -1)
    tl.store(ReadIdx + k, r_idx, mask=in_seq)
    tl.store(WriteIdx + k, w_idx, mask=in_seq)


@triton.autotune(configs=[_ZERO_CONFIG], key=[])
@triton.jit
def _sm121_short_conv_split_qkv_l2norm(
    X,
    W,
    ConvState,
    QSL,
    Slots,
    Fresh,
    NumSeqs,
    NumTokens,
    Q,
    K,
    V,
    in_row_stride,
    state_slot_stride,
    state_ch_stride,
    state_pos_stride,
    MAX_TOKENS: tl.constexpr,
    K_HEADS: tl.constexpr,
    V_HEADS: tl.constexpr,
    STATE_CAP: tl.constexpr,
    MAX_LOG2_SEQS: tl.constexpr,
    BT: tl.constexpr,
):
    """Fused 4-tap depthwise short conv (BF16-rounded before SiLU) + QKV split + FP32 QK L2-norm.

    Reads strided ``projected_qkv [tokens, conv_dim]`` directly and writes contiguous
    ``Q [tokens, K_HEADS, 128]``, ``K [tokens, K_HEADS, 128]``, and ``V [tokens, V_HEADS, 128]``.
    Read-only on ``ConvState``; ``_sm121_commit_conv_state`` updates ``ConvState`` in a separate
    subsequent launch so cross-CTA boundaries are 100% race-free.
    """
    t0 = tl.program_id(0) * BT
    hid = tl.program_id(1)
    toks = t0 + tl.arange(0, BT)
    d = tl.arange(0, 128)
    ch = hid * 128 + d

    num_tokens = tl.load(NumTokens).to(tl.int32)
    num_seqs = tl.load(NumSeqs).to(tl.int32)
    tok_in_cap = toks < MAX_TOKENS
    tok_live = toks < num_tokens

    # Exact upper_bound(QSL[0..num_seqs], tok) - 1; handles empty sequences (start == end).
    lo = tl.zeros((BT,), dtype=tl.int32)
    hi = tl.full((BT,), num_seqs, dtype=tl.int32)
    for _ in tl.static_range(0, MAX_LOG2_SEQS):
        mid = (lo + hi) >> 1
        val = tl.load(QSL + mid, mask=tok_live & (mid <= num_seqs), other=2147483647).to(tl.int32)
        go_right = val <= toks
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)
    req = lo - 1
    valid_req = tok_live & (req >= 0) & (req < num_seqs)
    slot = tl.load(Slots + req, mask=valid_req, other=-1).to(tl.int64)
    fresh = tl.load(Fresh + req, mask=valid_req, other=True).to(tl.int1)
    live = valid_req & (slot >= 0)
    q_start = tl.load(QSL + req, mask=live, other=0).to(tl.int32)
    q_rel = toks - q_start

    acc = tl.zeros((BT, 128), dtype=tl.float32)
    if tl.min(tl.where(live, q_rel, 3), axis=0) < 3:
        for tap in tl.static_range(0, 4):
            dist = 3 - tap
            src_rel = q_rel - dist
            from_q = src_rel >= 0
            q_rows = (q_start + src_rel).to(tl.int64) * in_row_stride
            q_val = tl.load(
                X + q_rows[:, None] + ch[None, :],
                mask=(live & from_q)[:, None],
                other=0.0,
            ).to(tl.float32)
            h_pos = 3 + src_rel
            h_off = (
                slot[:, None] * state_slot_stride
                + ch.to(tl.int64)[None, :] * state_ch_stride
                + h_pos.to(tl.int64)[:, None] * state_pos_stride
            )
            h_val = tl.load(
                ConvState + h_off,
                mask=(live & (~from_q) & (~fresh) & (h_pos >= 0) & (h_pos < STATE_CAP))[:, None],
                other=0.0,
            ).to(tl.float32)
            src = tl.where(from_q[:, None], q_val, h_val)
            w = tl.load(W + ch.to(tl.int64) * 4 + tap).to(tl.float32)
            acc += src * w[None, :]
    else:
        for tap in tl.static_range(0, 4):
            src_rel = q_rel - (3 - tap)
            q_rows = (q_start + src_rel).to(tl.int64) * in_row_stride
            q_val = tl.load(
                X + q_rows[:, None] + ch[None, :],
                mask=live[:, None],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(W + ch.to(tl.int64) * 4 + tap).to(tl.float32)
            acc += q_val * w[None, :]

    # Exact b12x short_conv semantics: round FP32 conv accumulation to BF16 before SiLU.
    conv_f = acc.to(tl.bfloat16).to(tl.float32)
    act = (conv_f * tl.sigmoid(conv_f)).to(tl.bfloat16)
    act = tl.where(live[:, None], act, 0.0)

    if hid < 2 * K_HEADS:
        xf = act.to(tl.float32)
        inv_norm = tl.rsqrt(tl.sum(xf * xf, axis=1) + 1e-6)
        out_val = tl.where(live[:, None], (xf * inv_norm[:, None]).to(tl.bfloat16), 0.0)
        if hid < K_HEADS:
            out_ptrs = Q + (toks.to(tl.int64) * K_HEADS + hid)[:, None] * 128 + d[None, :]
            tl.store(out_ptrs, out_val, mask=tok_in_cap[:, None])
        else:
            kh = hid - K_HEADS
            out_ptrs = K + (toks.to(tl.int64) * K_HEADS + kh)[:, None] * 128 + d[None, :]
            tl.store(out_ptrs, out_val, mask=tok_in_cap[:, None])
    else:
        vh = hid - 2 * K_HEADS
        out_ptrs = V + (toks.to(tl.int64) * V_HEADS + vh)[:, None] * 128 + d[None, :]
        tl.store(out_ptrs, act, mask=tok_in_cap[:, None])


@triton.autotune(configs=[_ZERO_CONFIG], key=[])
@triton.jit
def _sm121_commit_conv_state(
    X,
    ConvState,
    QSL,
    Slots,
    Fresh,
    NumSeqs,
    in_row_stride,
    state_slot_stride,
    state_ch_stride,
    state_pos_stride,
    STATE_CAP: tl.constexpr,
    MAX_SPECULATIVE: tl.constexpr,
):
    """Race-free prefill conv_state commit matching ``b12x.sequence.short_conv``."""
    req = tl.program_id(0)
    hid = tl.program_id(1)
    ch = (hid * 128 + tl.arange(0, 128)).to(tl.int64)

    num_seqs = tl.load(NumSeqs).to(tl.int32)
    if req >= num_seqs:
        return
    slot = tl.load(Slots + req).to(tl.int64)
    if slot < 0:
        return
    q_start = tl.load(QSL + req).to(tl.int32)
    q_end = tl.load(QSL + req + 1).to(tl.int32)
    q_len = q_end - q_start
    if q_len <= 0:
        return

    fresh = tl.load(Fresh + req).to(tl.int1)
    base_dst = ConvState + slot * state_slot_stride + ch * state_ch_stride

    # Read prior history before mutating so q_len == 1 or 2 shifts prior taps cleanly.
    old1 = tl.load(base_dst + 1 * state_pos_stride, mask=(~fresh) & (1 < STATE_CAP), other=0.0)
    old2 = tl.load(base_dst + 2 * state_pos_stride, mask=(~fresh) & (2 < STATE_CAP), other=0.0)

    for pos in tl.static_range(0, 3):
        src_pos = pos + q_len
        from_q = src_pos >= 3
        q_row = (q_start + (src_pos - 3)).to(tl.int64)
        q_val = tl.load(X + q_row * in_row_stride + ch, mask=from_q, other=0.0)
        hist_val = tl.where(src_pos == 1, old1, old2)
        val = tl.where(from_q, q_val, hist_val)
        tl.store(base_dst + pos * state_pos_stride, val)

    # Zero speculative tail slots [3 .. 3 + MAX_SPECULATIVE - 1] matching b12x prefill commit.
    z = tl.zeros((128,), dtype=tl.bfloat16)
    for cand in tl.static_range(0, MAX_SPECULATIVE):
        tl.store(base_dst + (3 + cand) * state_pos_stride, z)


@triton.autotune(configs=[_ZERO_CONFIG], key=[])
@triton.jit
def _sm121_gdn_gates_f32(
    A,
    B,
    A_log,
    DtBias,
    G,
    Beta,
    a_row_stride,
    b_row_stride,
    MAX_TOKENS: tl.constexpr,
    V_HEADS: tl.constexpr,
    V_BLOCK: tl.constexpr,
    BT: tl.constexpr,
):
    """Fused FP32 decay ``g`` and BF16-rounded update gate ``beta`` for chunked GDN prefill."""
    toks = tl.program_id(0) * BT + tl.arange(0, BT)
    vh = tl.arange(0, V_BLOCK)
    mask = (toks < MAX_TOKENS)[:, None] & (vh < V_HEADS)[None, :]

    a_val = tl.load(A + toks.to(tl.int64)[:, None] * a_row_stride + vh[None, :], mask=mask, other=0.0).to(tl.float32)
    b_val = tl.load(B + toks.to(tl.int64)[:, None] * b_row_stride + vh[None, :], mask=mask, other=0.0).to(tl.float32)
    dt = tl.load(DtBias + vh, mask=vh < V_HEADS, other=0.0).to(tl.float32)
    alog = tl.load(A_log + vh, mask=vh < V_HEADS, other=0.0).to(tl.float32)

    x = a_val + dt[None, :]
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = tl.exp(-tl.exp(alog[None, :]) * sp)
    beta = tl.sigmoid(b_val).to(tl.bfloat16).to(tl.float32)

    out_off = toks.to(tl.int64)[:, None] * V_HEADS + vh[None, :]
    tl.store(G + out_off, g, mask=mask)
    tl.store(Beta + out_off, beta, mask=mask)


class _ChunkedState:
    """FlashInfer's chunked delta rule at one prepared token capacity."""

    def __init__(self, query: GdnPrefillQuery):
        from flashinfer.gdn_prefill import chunk_gated_delta_rule

        self.query, self.kernel = query, chunk_gated_delta_rule

    def run(self, q, k, v, g, beta, state, cu_seqlens, read_indices, write_indices, output):
        self.kernel(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=bool(self.query.use_qk_l2norm),
            output=output,
            output_state=state,
            state_indices=read_indices,
            output_state_indices=write_indices,
            use_cp=False,
            max_seqlen=self.query.tokens,
        )


@torch.library.custom_op("flare::sm103_gdn_prefill", mutates_args=("state", "output"))
def _sm103_gdn_prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                       state: torch.Tensor, cu_seqlens: torch.Tensor, read_indices: torch.Tensor,
                       write_indices: torch.Tensor, output: torch.Tensor, plan_handle: int) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, plan.component_id, q.device).run(
        q, k, v, g, beta, state, cu_seqlens, read_indices, write_indices, output
    )


@_sm103_gdn_prefill.register_fake
def _fake_sm103_gdn_prefill(q, k, v, g, beta, state, cu_seqlens, read_indices, write_indices, output,
                            plan_handle) -> None:
    pass


def _tracing():
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    return torch.compiler.is_compiling() or get_proxy_mode() is not None


@dataclass(frozen=True)
class PrefillBuffers:
    """Contiguous query, key and value heads and FP32 decay and update gates for one prefill chunk."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    decay: torch.Tensor
    beta: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, key_heads: int, value_heads: int, buffers=None) -> PrefillBuffers:
        def zeros(shape, dtype=torch.bfloat16):
            return (torch.zeros(shape, dtype=dtype, device=device) if buffers is None
                    else buffers.zeros(shape, dtype))
        return cls(zeros((tokens, key_heads, 128)), zeros((tokens, key_heads, 128)),
                   zeros((tokens, value_heads, 128)), zeros((tokens, value_heads), torch.float32).fill_(1),
                   zeros((tokens, value_heads), torch.float32))

    def rows(self, tokens: int) -> PrefillBuffers:
        return PrefillBuffers(*(getattr(self, name)[:tokens] for name in ("query", "key", "value", "decay", "beta")))

    def fits(self, tokens: int, *, key_heads: int, value_heads: int) -> bool:
        return (self.query.shape == (tokens, key_heads, 128) and self.key.shape == self.query.shape
                and self.value.shape == (tokens, value_heads, 128)
                and self.decay.shape == self.beta.shape == (tokens, value_heads))


class PreparedGdnPrefill:
    """One layer's prefill recurrence over packed sequences, writing the recurrence before the gated norm.

    ``mixed_qkv`` is the convolved [tokens, q | k | v] projection; ``a`` and ``b`` are the
    decay and update-gate logits. Final states replace each sequence's row of ``state``.
    """

    def __init__(self, *, mixed_qkv, a, b, A_log, dt_bias, state, metadata, output, key_heads: int,
                 value_heads: int, session, name: str, buffers: PrefillBuffers | None = None,
                 conv_weight: torch.Tensor | None = None, conv_state: torch.Tensor | None = None,
                 max_speculative: int = 0, use_qk_l2norm: bool = True,
                 zero_padded_output: bool = True):
        tokens = mixed_qkv.shape[0]
        sequences = metadata.query_start_loc.numel() - 1
        if (state.ndim != 4 or state.shape[1:] != (value_heads, 128, 128) or state.dtype != torch.float32
                or state.stride()[1:] != (128 * 128, 128, 1) or output.shape != (tokens, value_heads, 128)
                or output.dtype != torch.bfloat16 or not output.is_contiguous()
                or mixed_qkv.shape[1] != (2 * key_heads + value_heads) * 128):
            raise ValueError("SM103/SM121 GDN prefill requires packed FP32 state rows and contiguous BF16 output")
        device = mixed_qkv.device
        self.tokens, self.sequences = tokens, sequences
        self.mixed, self.a, self.b, self.A_log, self.dt_bias = mixed_qkv, a, b, A_log, dt_bias
        self.state, self.metadata, self.output = state, metadata, output
        self.key_heads, self.value_heads = key_heads, value_heads
        self.fused_conv = conv_weight is not None
        self.conv_weight = conv_weight
        self.conv_state = conv_state
        self.max_speculative = int(max_speculative)
        self.use_qk_l2norm = bool(use_qk_l2norm)
        self.zero_padded_output = bool(zero_padded_output)
        # Views of the convolved projection; traced forwards only copy them when not fused_conv.
        if not self.fused_conv:
            q, k, v = mixed_qkv.split((key_heads * 128, key_heads * 128, value_heads * 128), dim=-1)
            self.sources = (q.view(tokens, key_heads, 128), k.view(tokens, key_heads, 128),
                            v.view(tokens, value_heads, 128))
        else:
            if conv_state is None:
                raise ValueError("fused_conv SM121 GDN prefill requires conv_state")
            self.sources = ()
        # Contiguous heads and gates; layers share one set through the decoder's GDN scratch.
        buffers = (PrefillBuffers.allocate(tokens, device, key_heads=key_heads, value_heads=value_heads)
                   if buffers is None else buffers.rows(tokens))
        if not buffers.fits(tokens, key_heads=key_heads, value_heads=value_heads):
            raise ValueError("SM103/SM121 GDN prefill buffers must cover the token capacity and head geometry")
        self.q, self.k, self.v, self.g, self.beta = buffers.query, buffers.key, buffers.value, buffers.decay, buffers.beta
        self._read_idx = torch.full((sequences,), -1, dtype=torch.int32, device=device)
        self._write_idx = torch.full((sequences,), -1, dtype=torch.int32, device=device)
        self._cu_seqlens = torch.zeros((sequences + 1,), dtype=torch.int32, device=device)
        self._qsl_block = triton.next_power_of_2(max(2, sequences + 1))
        query = GdnPrefillQuery(tokens, sequences, key_heads, value_heads, use_qk_l2norm=self.use_qk_l2norm)
        self.plan = native_plan(contract=CONTRACT, query=query, device=device, scratch_bytes=lambda tactic: 16,
                                materialize=lambda tactic: _ChunkedState(query))
        plan = self.plan
        self.chunked = None

        def prepare_call(chunked):
            self.chunked = chunked
            return PreparedCall(run=self._run_chunked)

        declare(session, (plan.request(name=name, prepare_call=prepare_call),))

        def finalize():
            self.chunked = require_prepared(plan, plan.component_id, device)

        register_finalizer(session, finalize)
        self.slot_grid = (1, 1, 1)
        if self.fused_conv:
            total_heads = 2 * key_heads + value_heads
            self._state_cap = int(conv_state.shape[2])
            self._max_log2_seqs = max(1, (sequences + 1).bit_length())
            self._v_block = triton.next_power_of_2(value_heads)
            self._conv_grid = (triton.cdiv(tokens, _CONV_BT), total_heads, 1)
            self._commit_grid = (sequences, total_heads, 1)
            self._gate_grid = (triton.cdiv(tokens, _GATE_BT), 1, 1)

            conv_args = (
                mixed_qkv, conv_weight, conv_state, metadata.query_start_loc,
                metadata.convolution_slots, metadata.fresh, metadata.num_seqs, metadata.num_tokens,
                self.q, self.k, self.v,
                int(mixed_qkv.stride(0)), int(conv_state.stride(0)), int(conv_state.stride(1)), int(conv_state.stride(2)),
            )
            self._conv_compiled = warmup_triton(
                _sm121_short_conv_split_qkv_l2norm.fn, conv_args, self._conv_grid,
                num_warps=_ZERO_CONFIG.num_warps, num_stages=_ZERO_CONFIG.num_stages,
                MAX_TOKENS=tokens, K_HEADS=key_heads, V_HEADS=value_heads,
                STATE_CAP=self._state_cap, MAX_LOG2_SEQS=self._max_log2_seqs, BT=_CONV_BT,
            )
            commit_args = (
                mixed_qkv, conv_state, metadata.query_start_loc,
                metadata.convolution_slots, metadata.fresh, metadata.num_seqs,
                int(mixed_qkv.stride(0)), int(conv_state.stride(0)), int(conv_state.stride(1)), int(conv_state.stride(2)),
            )
            self._commit_compiled = warmup_triton(
                _sm121_commit_conv_state.fn, commit_args, self._commit_grid,
                num_warps=_ZERO_CONFIG.num_warps, num_stages=_ZERO_CONFIG.num_stages,
                STATE_CAP=self._state_cap, MAX_SPECULATIVE=self.max_speculative,
            )
            gate_args = (
                a, b, A_log, dt_bias, self.g, self.beta,
                int(a.stride(0)), int(b.stride(0)),
            )
            self._gate_compiled = warmup_triton(
                _sm121_gdn_gates_f32.fn, gate_args, self._gate_grid,
                num_warps=_ZERO_CONFIG.num_warps, num_stages=_ZERO_CONFIG.num_stages,
                MAX_TOKENS=tokens, V_HEADS=value_heads, V_BLOCK=self._v_block, BT=_GATE_BT,
            )
        self.slot_args = (
            metadata.fresh, metadata.initial_state_indices, metadata.final_state_indices,
            metadata.query_start_loc, metadata.num_seqs, self._read_idx, self._write_idx, self._cu_seqlens,
        )
        self.slot_compiled = warmup_triton(
            _build_gdn_slot_indices.fn, self.slot_args, self.slot_grid,
            num_warps=_ZERO_CONFIG.num_warps, num_stages=_ZERO_CONFIG.num_stages,
            QSL_BLOCK=self._qsl_block, MAX_SEQS=sequences,
        )

    def _run_chunked(self):
        self.chunked.run(
            self.q, self.k, self.v, self.g, self.beta, self.state, self._cu_seqlens,
            self._read_idx, self._write_idx, self.output,
        )

    def functional(self, *, session, dynamic_metadata=False):
        if getattr(self, "_functional_requested", False):
            return self
        self._functional_requested = True
        self._dynamic_metadata = dynamic_metadata
        self._functional_ready = False
        self.output_shape = tuple(self.output.shape)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.mixed = self.a = self.b = self.output = None
        self.sources = ()
        self.q = self.k = self.v = self.g = self.beta = None
        if self._dynamic_metadata:
            self.metadata = None
            self.slot_args = (None, None, None, None, None, None, None, None)
        self._functional_ready = True

    def _launch_fused_prep(self, projected, a, b, q, k, v, g, beta, read_idx, write_idx, cu_out, metadata):
        launch_triton(
            _sm121_short_conv_split_qkv_l2norm, self._conv_compiled,
            (
                projected, self.conv_weight, self.conv_state, metadata.query_start_loc,
                metadata.convolution_slots, metadata.fresh, metadata.num_seqs, metadata.num_tokens,
                q, k, v,
                int(projected.stride(0)), int(self.conv_state.stride(0)),
                int(self.conv_state.stride(1)), int(self.conv_state.stride(2)),
            ),
            self._conv_grid,
            MAX_TOKENS=self.tokens, K_HEADS=self.key_heads, V_HEADS=self.value_heads,
            STATE_CAP=self._state_cap, MAX_LOG2_SEQS=self._max_log2_seqs, BT=_CONV_BT,
        )
        launch_triton(
            _sm121_commit_conv_state, self._commit_compiled,
            (
                projected, self.conv_state, metadata.query_start_loc,
                metadata.convolution_slots, metadata.fresh, metadata.num_seqs,
                int(projected.stride(0)), int(self.conv_state.stride(0)),
                int(self.conv_state.stride(1)), int(self.conv_state.stride(2)),
            ),
            self._commit_grid,
            STATE_CAP=self._state_cap, MAX_SPECULATIVE=self.max_speculative,
        )
        launch_triton(
            _sm121_gdn_gates_f32, self._gate_compiled,
            (a, b, self.A_log, self.dt_bias, g, beta, int(a.stride(0)), int(b.stride(0))),
            self._gate_grid,
            MAX_TOKENS=self.tokens, V_HEADS=self.value_heads, V_BLOCK=self._v_block, BT=_GATE_BT,
        )
        slot_args = (
            metadata.fresh, metadata.initial_state_indices, metadata.final_state_indices,
            metadata.query_start_loc, metadata.num_seqs, read_idx, write_idx, cu_out,
        )
        launch_triton(
            _build_gdn_slot_indices, self.slot_compiled, slot_args, self.slot_grid,
            QSL_BLOCK=self._qsl_block, MAX_SEQS=self.sequences,
        )

    def __call__(self, mixed_qkv=None, a=None, b=None, *, metadata=None):
        if getattr(self, "_functional_requested", False):
            if not self._functional_ready:
                raise RuntimeError("functional SM103/SM121 GDN requires completed preparation")
            if mixed_qkv is None or a is None or b is None:
                raise ValueError("functional SM103/SM121 GDN requires QKV and gate operands")
            tokens = mixed_qkv.shape[0]
            if metadata is None:
                metadata = self.metadata
            if metadata is None:
                raise ValueError("functional SM103/SM121 GDN requires metadata at invocation")
            alloc = torch.zeros if self.zero_padded_output else torch.empty
            output = alloc(self.output_shape, dtype=torch.bfloat16, device=mixed_qkv.device)
            read_idx = torch.empty((self.sequences,), dtype=torch.int32, device=mixed_qkv.device)
            write_idx = torch.empty((self.sequences,), dtype=torch.int32, device=mixed_qkv.device)
            cu_out = torch.empty((self.sequences + 1,), dtype=torch.int32, device=mixed_qkv.device)
            if self.fused_conv:
                q = torch.empty((tokens, self.key_heads, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
                k = torch.empty((tokens, self.key_heads, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
                v = torch.empty((tokens, self.value_heads, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
                g = torch.empty((tokens, self.value_heads), dtype=torch.float32, device=mixed_qkv.device)
                beta = torch.empty((tokens, self.value_heads), dtype=torch.float32, device=mixed_qkv.device)
                self._launch_fused_prep(mixed_qkv, a, b, q, k, v, g, beta, read_idx, write_idx, cu_out, metadata)
                torch.ops.flare.sm103_gdn_prefill(
                    q, k, v, g, beta, self.state, cu_out, read_idx, write_idx,
                    output, self.plan._handle,
                )
                return output
            parts = mixed_qkv.split((self.key_heads * 128, self.key_heads * 128, self.value_heads * 128), dim=-1)
            q, k, v = (torch.empty((tokens, heads, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
                       .copy_(part.view(tokens, heads, 128))
                       for part, heads in zip(parts, (self.key_heads, self.key_heads, self.value_heads), strict=True))
            softplus = F.softplus(a.float() + self.dt_bias.float(), threshold=20.0)
            g = torch.empty((tokens, self.value_heads), dtype=torch.float32, device=mixed_qkv.device)
            g.copy_(torch.exp(-torch.exp(self.A_log.float()) * softplus))
            beta = torch.empty_like(g)
            beta.copy_(torch.sigmoid(b.float()).to(torch.bfloat16).float())
            slot_args = (
                metadata.fresh, metadata.initial_state_indices, metadata.final_state_indices,
                metadata.query_start_loc, metadata.num_seqs, read_idx, write_idx, cu_out,
            )
            launch_triton(
                _build_gdn_slot_indices, self.slot_compiled, slot_args, self.slot_grid,
                QSL_BLOCK=self._qsl_block, MAX_SEQS=self.sequences,
            )
            torch.ops.flare.sm103_gdn_prefill(
                q, k, v, g, beta, self.state, cu_out, read_idx, write_idx,
                output, self.plan._handle,
            )
            return output
        if self.fused_conv:
            self._launch_fused_prep(
                self.mixed, self.a, self.b, self.q, self.k, self.v, self.g, self.beta,
                self._read_idx, self._write_idx, self._cu_seqlens, self.metadata,
            )
        else:
            for target, source in zip((self.q, self.k, self.v), self.sources):
                target.copy_(source)
            # Gates as b12x's recurrence forms them: decay exp(-exp(A_log) softplus(a + dt_bias)) and the
            # update gate sigmoid(b) rounded through BF16.
            softplus = F.softplus(self.a.float() + self.dt_bias.float(), threshold=20.0)
            self.g.copy_(torch.exp(-torch.exp(self.A_log.float()) * softplus))
            self.beta.copy_(torch.sigmoid(self.b.float()).to(torch.bfloat16).float())
            launch_triton(
                _build_gdn_slot_indices, self.slot_compiled, self.slot_args, self.slot_grid,
                QSL_BLOCK=self._qsl_block, MAX_SEQS=self.sequences,
            )
        if _tracing():
            torch.ops.flare.sm103_gdn_prefill(
                self.q, self.k, self.v, self.g, self.beta, self.state, self._cu_seqlens,
                self._read_idx, self._write_idx, self.output, self.plan._handle,
            )
        else:
            self._run_chunked()
        return self.output
