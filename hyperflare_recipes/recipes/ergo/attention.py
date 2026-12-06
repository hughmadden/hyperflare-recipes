# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo hybrid GQA: 512-token sliding window with interleaved FP64-angle RoPE and global NoPE."""

from __future__ import annotations

from typing import NamedTuple

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.window_attention import commit_window, stage_windows
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

from .pool import KV_DTYPE, PAGE_TOKENS
from .row_fp8_sm89 import (
    PreparedRowFP8Projection,
    RowFP8Weight,
    is_fused_kv_stage_enabled,
    stage_windows_kv_fused,
)


def rotary_inv_freq(head_dim: int, theta: float, device) -> torch.Tensor:
    """Compute FP64 inverse frequencies for 1M-context phase-accurate interleaved RoPE."""
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / float(head_dim)
    return persistent_copy(1.0 / (float(theta) ** exponents))


@triton.jit
def _qk_norm_rope_kernel(
    qkv_ptr,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    inv_freq_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    QKV_STRIDE: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EPS: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    QK_SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Per-head FP32 Q/K RMSNorm, optional FP64-angle interleaved RoPE, and contiguous V copy."""
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < NUM_TOKENS
    tok64 = tokens.to(tl.int64)[:, None]
    if head >= NUM_Q_HEADS + NUM_KV_HEADS:
        v_head = head - NUM_Q_HEADS - NUM_KV_HEADS
        cols = tl.arange(0, HEAD_DIM)[None, :]
        mask = token_mask[:, None]
        src = qkv_ptr + tok64 * QKV_STRIDE + (NUM_Q_HEADS + NUM_KV_HEADS + v_head) * HEAD_DIM + cols
        dst = v_out_ptr + (tok64 * NUM_KV_HEADS + v_head) * HEAD_DIM + cols
        tl.store(dst, tl.load(src, mask=mask, other=0.0), mask=mask)
        return

    is_q = head < NUM_Q_HEADS
    half: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, half)[None, :]
    mask = token_mask[:, None]
    row = qkv_ptr + tok64 * QKV_STRIDE + head * HEAD_DIM + 2 * pairs
    x0 = tl.load(row, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(row + 1, mask=mask, other=0.0).to(tl.float32)
    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr) + 2 * pairs
    w0 = tl.load(w_ptr).to(tl.float32)
    w1 = tl.load(w_ptr + 1).to(tl.float32)
    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + EPS)[:, None]
    n0 = (x0 * rstd * w0).to(tl.bfloat16).to(tl.float32)
    n1 = (x1 * rstd * w1).to(tl.bfloat16).to(tl.float32)
    if APPLY_ROPE:
        pos = tl.maximum(tl.load(positions_ptr + tokens, mask=token_mask, other=0), 0).to(tl.float64)[:, None]
        inv_f = tl.load(inv_freq_ptr + pairs).to(tl.float64)
        angles = pos * inv_f
        cos = libdevice.cos(angles).to(tl.float32)
        sin = libdevice.sin(angles).to(tl.float32)
        r0 = n0 * cos - n1 * sin
        n1 = n1 * cos + n0 * sin
        n0 = r0
    o0 = n0.to(tl.bfloat16)
    o1 = n1.to(tl.bfloat16)
    if QK_SCALE != 1.0:
        scale_bf16 = tl.full((), QK_SCALE, tl.bfloat16)
        o0 = o0 * scale_bf16
        o1 = o1 * scale_bf16
    if is_q:
        q_out = q_out_ptr + (tok64 * NUM_Q_HEADS + head) * HEAD_DIM + 2 * pairs
        tl.store(q_out, o0, mask=mask)
        tl.store(q_out + 1, o1, mask=mask)
    else:
        k_head = head - NUM_Q_HEADS
        k_out = k_out_ptr + (tok64 * NUM_KV_HEADS + k_head) * HEAD_DIM + 2 * pairs
        tl.store(k_out, o0, mask=mask)
        tl.store(k_out + 1, o1, mask=mask)


class PreparedQKNormRoPE:
    """Fused Q/K headwise RMSNorm, optional interleaved RoPE, and V extraction from packed QKV."""

    def __init__(
        self,
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        positions: torch.Tensor,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        inv_freq: torch.Tensor | None = None,
        global_attention_scale: float | None = None,
        examples=None,
    ):
        if (
            qkv.ndim != 2
            or qkv.dtype != torch.bfloat16
            or not qkv.is_contiguous()
            or qkv.shape[1] != (num_q_heads + 2 * num_kv_heads) * head_dim
            or head_dim & (head_dim - 1)
        ):
            raise ValueError("Ergo QK-norm requires contiguous BF16 packed QKV and power-of-two head_dim")
        for w in (q_weight, k_weight):
            if w.shape != (head_dim,) or w.dtype != torch.float32 or not w.is_contiguous() or w.device != qkv.device:
                raise ValueError("Ergo Q/K norm weights must be contiguous FP32 [head_dim]")
            record_numeric_tensor(w)
        if inv_freq is not None:
            if inv_freq.shape != (head_dim // 2,) or inv_freq.dtype != torch.float64 or not inv_freq.is_contiguous():
                raise ValueError("Ergo interleaved RoPE requires contiguous FP64 [head_dim // 2] inverse frequencies")
            record_numeric_tensor(inv_freq)

        self.q_weight = q_weight
        self.k_weight = k_weight
        self.inv_freq = inv_freq
        self.tokens = qkv.shape[0]
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.apply_rope = inv_freq is not None
        block_t = 16
        self.grid = (triton.cdiv(self.tokens, block_t), num_q_heads + 2 * num_kv_heads, 1)
        qk_scale = 1.0 if global_attention_scale is None else math.sqrt(float(global_attention_scale))
        self.options = dict(
            QKV_STRIDE=qkv.stride(0),
            NUM_TOKENS=self.tokens,
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            EPS=float(eps),
            APPLY_ROPE=self.apply_rope,
            QK_SCALE=qk_scale,
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )
        declarations = {} if examples is None else examples
        q_ex = declaration_tensor(declarations, "ergo.attn.q", (self.tokens, num_q_heads, head_dim), torch.bfloat16, qkv.device)
        k_ex = declaration_tensor(declarations, "ergo.attn.k", (self.tokens, num_kv_heads, head_dim), torch.bfloat16, qkv.device)
        v_ex = declaration_tensor(declarations, "ergo.attn.v", (self.tokens, num_kv_heads, head_dim), torch.bfloat16, qkv.device)
        freq_ex = inv_freq if self.apply_rope else q_weight
        self.compiled = prepare_triton(
            _qk_norm_rope_kernel,
            (qkv, positions, q_weight, k_weight, freq_ex, q_ex, k_ex, v_ex),
            self.grid,
            **self.options,
        ).compiled

    def __call__(self, qkv: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = qkv.device
        q = torch.empty((self.tokens, self.num_q_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        k = torch.empty((self.tokens, self.num_kv_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        v = torch.empty((self.tokens, self.num_kv_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        launch_triton(
            _qk_norm_rope_kernel,
            self.compiled,
            (qkv, positions, self.q_weight, self.k_weight, self.inv_freq if self.apply_rope else self.q_weight, q, k, v),
            self.grid,
            **self.options,
        )
        return q, k, v


class _HalfWindowMetadata(NamedTuple):
    starts: torch.Tensor
    lengths: torch.Tensor
    state_rows: torch.Tensor
    query_start_loc: torch.Tensor


class PreparedAttention(torch.nn.Module):
    """Functional hybrid GQA attention with FP8 circular sliding windows and FP8 paged global caches."""

    def __init__(
        self,
        layer: int,
        weights,
        config,
        shard,
        source: torch.Tensor,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
        inv_freq: torch.Tensor | None,
        unit_scale: torch.Tensor,
        kv_only: bool = False,
        half_o_proj: bool = False,
        half_attn: bool = False,
    ):
        super().__init__()
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported Ergo attention mode: {mode}")
        self.layer = layer
        self.mode = mode
        self.geometry = geometry = config.attention(layer)
        self.heads, self.kv_heads = geometry.local(shard)
        self.dim = geometry.key_dim
        self.tokens = tokens = source.shape[0]
        self.kv_only = bool(kv_only)
        self.half_attn = bool(half_attn and not kv_only and mode == "prefill")
        self.half_o_proj = bool((half_o_proj or self.half_attn) and not kv_only)
        self.half_tokens = tokens // 2 if self.half_o_proj else tokens
        self.attn_tokens = attn_tokens = self.half_tokens if self.half_attn else tokens
        device = source.device

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.attn." + role, shape, dtype, device)

        qkv_width = (self.heads + 2 * self.kv_heads) * self.dim
        qkv_ex = example("qkv_half" if self.half_attn else "qkv", (attn_tokens, qkv_width))
        q_ex = example("q_half" if self.half_attn else "q", (attn_tokens, self.heads, self.dim))
        k_ex = example("k_half" if self.half_attn else "k", (attn_tokens, self.kv_heads, self.dim))
        v_ex = example("v_half" if self.half_attn else "v", (attn_tokens, self.kv_heads, self.dim))
        o_tokens = self.half_tokens
        qkv_src = source[:o_tokens] if self.half_o_proj else source
        qkv_proj_ex = example("qkv_half", (o_tokens, qkv_width)) if self.half_o_proj else qkv_ex
        attended_ex = example("attended_half" if self.half_attn else "attended", (attn_tokens, self.heads, self.dim))
        attended_o_ex = example("attended_half", (o_tokens, self.heads, self.dim)) if self.half_o_proj else attended_ex
        partial_ex = example("partial_half" if self.half_o_proj else "partial", (o_tokens, config.hidden))
        reduced_ex = example("reduced_half" if self.half_o_proj else "reduced", (o_tokens, config.hidden))

        if isinstance(weights.wqkv, RowFP8Weight):
            self.qkv_proj = PreparedRowFP8Projection(
                qkv_src,
                weights.wqkv,
                qkv_proj_ex,
                unit_scale=unit_scale,
                session=session,
                name=name + ".wqkv",
            ).functional(session=session)
        elif isinstance(weights.wqkv, torch.Tensor):
            self.qkv_proj = UnquantizedProjection(
                qkv_src, weights.wqkv, qkv_proj_ex, session=session, name=name + ".wqkv"
            ).functional(session=session)
        else:
            self.qkv_proj = QuantizedProjection(
                qkv_src,
                weights.wqkv,
                qkv_proj_ex,
                session=session,
                name=name + ".wqkv",
                workspace=workspace,
                activation_mode="quantized",
                mxfp8_min_amax=0.0,
                examples=examples,
                example_role="ergo.attn.wqkv",
            ).functional(session=session)
        self.qk_norm_rope = PreparedQKNormRoPE(
            qkv_ex,
            weights.q_norm,
            weights.k_norm,
            metadata.positions[:attn_tokens],
            num_q_heads=self.heads,
            num_kv_heads=self.kv_heads,
            head_dim=self.dim,
            eps=config.eps,
            inv_freq=inv_freq if geometry.rotary_dim else None,
            global_attention_scale=geometry.global_attention_scale,
            examples=examples,
        )
        if self.kv_only:
            self.o_proj = None
            self.reduce = None
        else:
            if isinstance(weights.wo, RowFP8Weight):
                self.o_proj = PreparedRowFP8Projection(
                    attended_o_ex.view(o_tokens, self.heads * self.dim),
                    weights.wo,
                    partial_ex,
                    unit_scale=unit_scale,
                    session=session,
                    name=name + ".wo",
                ).functional(session=session)
            elif isinstance(weights.wo, torch.Tensor):
                self.o_proj = UnquantizedProjection(
                    attended_o_ex.view(o_tokens, self.heads * self.dim),
                    weights.wo,
                    partial_ex,
                    session=session,
                    name=name + ".wo",
                ).functional(session=session)
            else:
                self.o_proj = QuantizedProjection(
                    attended_o_ex.view(o_tokens, self.heads * self.dim),
                    weights.wo,
                    partial_ex,
                    session=session,
                    name=name + ".wo",
                    workspace=workspace,
                    activation_mode="quantized",
                    mxfp8_min_amax=0.0,
                    examples=examples,
                    example_role="ergo.attn.wo",
                ).functional(session=session)
            self.reduce = PreparedChunkedAllReduce(
                partial_ex,
                reduced_ex,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".reduce",
            ).functional(session=session)

        self.key_cache = pool.cache(layer, "key")
        self.value_cache = pool.cache(layer, "value")
        slots_ex = example("slots_half" if self.half_attn else "slots", (attn_tokens,), torch.int64)
        lengths_ex = example("lengths", metadata.lengths.shape, metadata.lengths.dtype)

        self.window_pages_shape = None
        self.window_row_stride = 0
        self.window_columns = None
        self.staged_pages = None
        self.commit_writer = None
        self.writer = None

        window_arg = -1
        if geometry.window > 0:
            rows = metadata.lengths.numel()
            if mode in ("prefill", "verify"):
                if mode == "prefill" and rows == 1:
                    page_count = (attn_tokens + geometry.window + PAGE_TOKENS - 1) // PAGE_TOKENS
                else:
                    max_q = metadata.max_query_tokens if mode == "verify" else attn_tokens
                    page_count = rows * ((geometry.window + max_q + PAGE_TOKENS - 1) // PAGE_TOKENS)
                self.window_pages_shape = (page_count, PAGE_TOKENS, self.kv_heads, self.dim)
                key_ex = example("window_key_half" if self.half_attn else "window_key", self.window_pages_shape, KV_DTYPE)
                value_ex = example("window_value_half" if self.half_attn else "window_value", self.window_pages_shape, KV_DTYPE)
                pages_ex = persistent_copy(
                    torch.arange(page_count, dtype=torch.int32, device=device).view(rows, -1)
                )
                self.staged_pages = pages_ex
                window_arg = geometry.window - 1
                tuning_page_count = page_count
                if mode == "verify" or (mode == "prefill" and rows > 1):
                    self.commit_writer = PreparedPagedKVWriter(
                        k_ex,
                        v_ex,
                        self.key_cache,
                        self.value_cache,
                        slots_ex,
                        k_scale=unit_scale,
                        v_scale=unit_scale,
                        session=session,
                        name=name + ".commit",
                        caller_owned_placeholders=True,
                    ).functional()
            else:
                key_ex = pool.window_pages(layer, "key")
                value_ex = pool.window_pages(layer, "value")
                self.window_row_stride = pool.window_page_stride(layer)
                self.window_columns = persistent_copy(
                    torch.arange(geometry.window // PAGE_TOKENS, dtype=torch.int32, device=device)
                )
                pages_ex = example("window_page_table", (rows, self.window_columns.numel()), torch.int32)
                self.decode_key_pages = key_ex
                self.decode_value_pages = value_ex
                window_arg = geometry.window - 1
                tuning_page_count = (
                    (int(pool.memory_capacity[0].item()) - 1) * self.window_row_stride
                    + geometry.window // PAGE_TOKENS
                )
                self.writer = PreparedPagedKVWriter(
                    k_ex,
                    v_ex,
                    key_ex,
                    value_ex,
                    slots_ex,
                    k_scale=unit_scale,
                    v_scale=unit_scale,
                    session=session,
                    name=name + ".cache_write",
                    caller_owned_placeholders=True,
                ).functional()
        else:
            key_ex, value_ex, pages_ex = self.key_cache, self.value_cache, metadata.page_table
            tuning_page_count = int(pool.memory_capacity[1].item())
            self.writer = PreparedPagedKVWriter(
                k_ex,
                v_ex,
                key_ex,
                value_ex,
                slots_ex,
                k_scale=unit_scale,
                v_scale=unit_scale,
                session=session,
                name=name + ".cache_write",
                caller_owned_placeholders=True,
            ).functional()

        if self.kv_only:
            self.attention = None
        else:
            self.attention = PreparedPagedAttention(
                q_ex,
                key_ex,
                value_ex,
                pages_ex,
                lengths_ex,
                metadata.query_start_loc,
                attended_ex,
                mode=mode,
                window=window_arg,
                width=1 if mode == "prefill" else metadata.max_query_tokens,
                k_descale=unit_scale,
                v_descale=unit_scale,
                tuning_page_count=tuning_page_count,
                session=session,
                workspace=workspace,
                name=name + ".attention",
                caller_owned_placeholders=True,
            ).functional(
                session=session,
                k_cache=None if (geometry.window > 0 and mode in ("prefill", "verify")) else key_ex,
                v_cache=None if (geometry.window > 0 and mode in ("prefill", "verify")) else value_ex,
                page_table=None if (geometry.window < 0 or mode == "decode") else pages_ex,
                cache_seqlens=None,
                cu_seqlens_q=None,
            )

    def forward_local(self, hidden: torch.Tensor, metadata) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        m, a = metadata, self.geometry
        qkv = self.qkv_proj(hidden)
        q, k, v = self.qk_norm_rope(qkv, m.positions)
        retained = None
        if a.window < 0:
            columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            rows = torch.arange(m.positions.numel(), device=m.positions.device)
            pages = m.token_page_table[rows, columns]
            slots = torch.where((m.positions >= 0) & (pages >= 0), pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS), -1)
            lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0)
            self.writer(k, v, slots)
            attended = self.attention(q, page_table=m.page_table, cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc)
        elif self.mode == "decode":
            page_table = (m.state_rows[:, None] * self.window_row_stride + self.window_columns[None]).int()
            lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).clamp(max=a.window).int(), 0)
            slots = torch.where(
                m.positions >= 0,
                m.state_rows[m.requests] * self.window_row_stride * PAGE_TOKENS + m.positions.remainder(a.window),
                -1,
            )
            self.writer(k, v, slots)
            attended = self.attention(q, page_table=page_table, cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc)
        else:
            window_key = torch.empty(self.window_pages_shape, dtype=KV_DTYPE, device=q.device)
            window_value = torch.empty(self.window_pages_shape, dtype=KV_DTYPE, device=q.device)
            if is_fused_kv_stage_enabled():
                stage_windows_kv_fused(self.key_cache, self.value_cache, k, v, window_key, window_value, m)
            else:
                stage_windows(self.key_cache, k, window_key, m)
                stage_windows(self.value_cache, v, window_value, m)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window).int() + m.lengths, 0)
            attended = self.attention(
                q,
                k_cache=window_key,
                v_cache=window_value,
                cache_seqlens=lengths,
                cu_seqlens_q=m.query_start_loc,
            )
            if self.mode == "prefill":
                self._commit_prefill_window(k, v, m)
            else:
                retained = (k, v)
        partial = self.o_proj(attended.reshape(self.tokens, self.heads * self.dim))
        return partial, retained

    def forward_kv_only(self, hidden: torch.Tensor, metadata) -> None:
        """Non-terminal final-layer prefill skip (recipes#155): write KV cache only."""
        m, a = metadata, self.geometry
        qkv = self.qkv_proj(hidden)
        _q, k, v = self.qk_norm_rope(qkv, m.positions)
        if a.window < 0:
            columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            rows = torch.arange(m.positions.numel(), device=m.positions.device)
            pages = m.token_page_table[rows, columns]
            slots = torch.where((m.positions >= 0) & (pages >= 0), pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS), -1)
            self.writer(k, v, slots)
        else:
            self._commit_prefill_window(k, v, m)

    def _commit_prefill_window(self, k: torch.Tensor, v: torch.Tensor, m) -> None:
        """Commit trailing SWA window tokens for single-row or multi-row (E-04) prefill batches."""
        if m.starts.numel() == 1:
            commit_window(self.key_cache, k, m.state_rows[0], m.starts[0], m.lengths[0])
            commit_window(self.value_cache, v, m.state_rows[0], m.starts[0], m.lengths[0])
            return
        window = self.geometry.window
        req = m.requests
        end = m.starts[req] + m.lengths[req]
        keep = (m.positions >= 0) & (m.positions >= end - window) & (m.positions < end)
        slots = torch.where(keep, m.state_rows[req].long() * window + m.positions.remainder(window), -1)
        self.commit_writer(k, v, slots)

    def forward_qkv_half(self, hidden_half: torch.Tensor) -> torch.Tensor:
        """Cross-layer 2-MB ping-pong: compute QKV for MB0 while previous layer's rt_ar(B) is in flight!"""
        return self.qkv_proj(hidden_half)

    def forward_half(self, hidden_half: torch.Tensor, metadata, *, is_second_half: bool) -> torch.Tensor:
        """Causal Half-A / Half-B attention + o_proj (E-10): zero ar_hi bubble across consecutive EP8 layers."""
        m, a = metadata, self.geometry
        M = self.half_tokens
        pos = m.positions[M:] if is_second_half else m.positions[:M]
        qkv = self.qkv_proj(hidden_half)
        q, k, v = self.qk_norm_rope(qkv, pos)
        len_a = m.lengths.clamp(max=M)
        len_b = (m.lengths - M).clamp(min=0, max=M)
        half_len = len_b if is_second_half else len_a
        half_start = (m.starts + len_a) if is_second_half else m.starts
        cu_q = torch.cat((m.query_start_loc[:1], half_len.to(m.query_start_loc.dtype)), dim=0)
        if a.window < 0:
            tpt = m.token_page_table[M:] if is_second_half else m.token_page_table[:M]
            columns = (pos.clamp_min(0) // PAGE_TOKENS).clamp(max=tpt.shape[1] - 1)
            rows = torch.arange(M, device=pos.device)
            pages = tpt[rows, columns]
            slots = torch.where(
                (pos >= 0) & (pages >= 0),
                pages.long() * PAGE_TOKENS + pos.remainder(PAGE_TOKENS),
                -1,
            )
            self.writer(k, v, slots)
            lengths = torch.where(half_len > 0, (half_start + half_len).int(), 0)
            attended = self.attention(q, page_table=m.page_table, cache_seqlens=lengths, cu_seqlens_q=cu_q)
        else:
            window_key = torch.empty(self.window_pages_shape, dtype=KV_DTYPE, device=q.device)
            window_value = torch.empty(self.window_pages_shape, dtype=KV_DTYPE, device=q.device)
            m_half = _HalfWindowMetadata(
                starts=half_start,
                lengths=half_len,
                state_rows=m.state_rows,
                query_start_loc=cu_q,
            )
            if is_fused_kv_stage_enabled():
                stage_windows_kv_fused(self.key_cache, self.value_cache, k, v, window_key, window_value, m_half)
            else:
                stage_windows(self.key_cache, k, window_key, m_half)
                stage_windows(self.value_cache, v, window_value, m_half)
            lengths = torch.where(half_len > 0, half_start.clamp(max=a.window).int() + half_len.int(), 0)
            attended = self.attention(
                q,
                k_cache=window_key,
                v_cache=window_value,
                cache_seqlens=lengths,
                cu_seqlens_q=cu_q,
            )
            commit_window(self.key_cache, k, m.state_rows[0], half_start[0], half_len[0])
            commit_window(self.value_cache, v, m.state_rows[0], half_start[0], half_len[0])
        partial = self.o_proj(attended.reshape(M, self.heads * self.dim))
        if is_second_half:
            partial = torch.where(half_len[0] > 0, partial, partial.new_zeros(()))
        return partial

    def forward_pre_o(
        self,
        hidden: torch.Tensor,
        metadata,
        *,
        qkv_a: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """2-MB ping-pong Window A: QKV(B)+Attn + o_proj(MB0); returns (partial_a, attended_b, retained)."""
        m, a = metadata, self.geometry
        if self.half_o_proj:
            half = self.half_tokens
            qa = self.qkv_proj(hidden[:half]) if qkv_a is None else qkv_a
            qb = self.qkv_proj(hidden[half:])
            qkv = torch.cat((qa, qb), dim=0)
        else:
            qkv = self.qkv_proj(hidden)
        q, k, v = self.qk_norm_rope(qkv, m.positions)
        retained = None
        if a.window < 0:
            columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            rows = torch.arange(m.positions.numel(), device=m.positions.device)
            pages = m.token_page_table[rows, columns]
            slots = torch.where((m.positions >= 0) & (pages >= 0), pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS), -1)
            lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0)
            self.writer(k, v, slots)
            attended = self.attention(q, page_table=m.page_table, cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc)
        else:
            window_key = torch.empty(self.window_pages_shape, dtype=KV_DTYPE, device=q.device)
            window_value = torch.empty(self.window_pages_shape, dtype=KV_DTYPE, device=q.device)
            if is_fused_kv_stage_enabled():
                stage_windows_kv_fused(self.key_cache, self.value_cache, k, v, window_key, window_value, m)
            else:
                stage_windows(self.key_cache, k, window_key, m)
                stage_windows(self.value_cache, v, window_value, m)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window).int() + m.lengths, 0)
            attended = self.attention(
                q,
                k_cache=window_key,
                v_cache=window_value,
                cache_seqlens=lengths,
                cu_seqlens_q=m.query_start_loc,
            )
            self._commit_prefill_window(k, v, m)
        half = self.half_tokens
        partial_a = self.o_proj(attended[:half].reshape(half, self.heads * self.dim))
        return partial_a, attended[half:], retained

    def forward_o_b(self, attended_b: torch.Tensor) -> torch.Tensor:
        return self.o_proj(attended_b.reshape(self.half_tokens, self.heads * self.dim))

    def forward(self, hidden: torch.Tensor, metadata) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        partial, retained = self.forward_local(hidden, metadata)
        return self.reduce(partial), retained

    def commit(self, retained, counts, metadata):
        if self.commit_writer is not None and retained is not None:
            key, value = retained
            m, window = metadata, self.geometry.window
            offset = m.positions - m.starts[m.requests]
            slots = torch.where(
                (m.positions >= 0) & (offset >= 0) & (offset < counts[m.requests]),
                m.state_rows[m.requests] * window + m.positions.remainder(window),
                -1,
            )
            self.commit_writer(key, value, slots)
