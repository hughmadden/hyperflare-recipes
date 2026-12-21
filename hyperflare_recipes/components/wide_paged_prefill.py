# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-pass Triton paged prefill/extend attention for 512-dim K and split 256+256 V caches (SM89)."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math

import torch
import triton
import triton.language as tl
from b12x.preparation import (
    CompileJob,
    PreparedCall,
    attach_programs,
    compile_only_launches,
    launch_triton,
    load_programs,
    program_cache,
)
from b12x.preparation.types import plan_from_handle, require_prepared

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

from .native_operator import native_contract, native_plan
from .selected_attention import metadata_tensor, tensor_facts

_HALF_DIM = 256
_FULL_DIM = 512


@triton.jit(
    do_not_specialize=["stride_pt_b"],
    do_not_specialize_on_alignment=["stride_pt_b"],
)
def _wide_paged_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    v_lo_cache_ptr,
    v_hi_cache_ptr,
    page_table_ptr,
    cache_seqlens_ptr,
    cu_seqlens_q_ptr,
    k_descale_ptr,
    v_descale_ptr,
    output_ptr,
    stride_q_t,
    stride_q_h,
    stride_k_page,
    stride_k_tok,
    stride_k_h,
    stride_vlo_page,
    stride_vlo_tok,
    stride_vlo_h,
    stride_vhi_page,
    stride_vhi_tok,
    stride_vhi_h,
    stride_pt_b,
    stride_o_t,
    stride_o_h,
    softmax_scale,
    TOKENS: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    NUM_CACHE_PAGES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_DIM: tl.constexpr,
):
    q_block_idx = tl.program_id(0)
    q_head_idx = tl.program_id(1)
    req_idx = tl.program_id(2)

    q_start = tl.load(cu_seqlens_q_ptr + req_idx)
    q_end = tl.load(cu_seqlens_q_ptr + req_idx + 1)
    q_len = q_end - q_start
    if q_len <= 0 or q_block_idx * BLOCK_M >= q_len:
        return

    seq_len = tl.minimum(tl.load(cache_seqlens_ptr + req_idx), MAX_PAGES * PAGE_SIZE)
    kv_head_idx = q_head_idx // GQA_GROUP

    offs_m = q_block_idx * BLOCK_M + tl.arange(0, BLOCK_M)
    q_row = q_start + offs_m
    q_valid = (offs_m < q_len) & (q_row >= 0) & (q_row < TOKENS)

    offs_d = tl.arange(0, HALF_DIM)
    o_base = q_row.to(tl.int64)[:, None] * stride_o_t + q_head_idx.to(tl.int64) * stride_o_h

    if seq_len <= 0:
        zeros = tl.zeros([BLOCK_M, HALF_DIM], dtype=tl.bfloat16)
        tl.store(output_ptr + o_base + offs_d[None, :], zeros, mask=q_valid[:, None])
        tl.store(output_ptr + o_base + HALF_DIM + offs_d[None, :], zeros, mask=q_valid[:, None])
        return

    q_base = q_row.to(tl.int64)[:, None] * stride_q_t + q_head_idx.to(tl.int64) * stride_q_h
    q_lo = tl.load(q_ptr + q_base + offs_d[None, :], mask=q_valid[:, None], other=0.0).to(tl.bfloat16)
    q_hi = tl.load(q_ptr + q_base + HALF_DIM + offs_d[None, :], mask=q_valid[:, None], other=0.0).to(tl.bfloat16)

    k_scale = tl.load(k_descale_ptr).to(tl.float32)
    scale_log2 = softmax_scale * k_scale * 1.4426950408889634

    context_len = seq_len - q_len
    causal_hi = context_len + offs_m
    q_block_hi = tl.minimum(
        seq_len - 1,
        context_len + q_block_idx * BLOCK_M + BLOCK_M - 1,
    )
    q_block_lo = context_len + q_block_idx * BLOCK_M
    num_full_tiles = tl.maximum(0, q_block_lo // BLOCK_N)
    max_tiles = tl.cdiv(q_block_hi + 1, BLOCK_N)

    k_head_off = tl.cast(kv_head_idx, tl.int64) * stride_k_h
    vlo_head_off = tl.cast(kv_head_idx, tl.int64) * stride_vlo_h
    vhi_head_off = tl.cast(kv_head_idx, tl.int64) * stride_vhi_h
    pt_row_base = tl.cast(req_idx, tl.int64) * stride_pt_b
    offs_n = tl.arange(0, BLOCK_N)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_M, HALF_DIM], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_M, HALF_DIM], dtype=tl.float32)

    # Full unmasked causal prefix tiles.
    for tile_idx in range(0, num_full_tiles):
        start_n = tile_idx * BLOCK_N
        page_col = start_n // PAGE_SIZE
        page_id = tl.load(page_table_ptr + pt_row_base + page_col).to(tl.int64)
        if page_id >= 0 and page_id < NUM_CACHE_PAGES:
            tok_offs = (start_n % PAGE_SIZE) + offs_n
            k_base = page_id * stride_k_page + tok_offs[:, None] * stride_k_tok + k_head_off
            k_lo = tl.load(k_cache_ptr + k_base + offs_d[None, :]).to(tl.bfloat16)
            k_hi = tl.load(k_cache_ptr + k_base + HALF_DIM + offs_d[None, :]).to(tl.bfloat16)
            qk = tl.dot(q_lo, tl.trans(k_lo))
            qk = tl.dot(q_hi, tl.trans(k_hi), acc=qk)
            qk = qk * scale_log2

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i > -float("inf"), tl.math.exp2(m_i - m_new), 0.0)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_lo = acc_lo * alpha[:, None]
            acc_hi = acc_hi * alpha[:, None]
            p_bf16 = p.to(tl.bfloat16)

            vlo_base = page_id * stride_vlo_page + tok_offs[:, None] * stride_vlo_tok + vlo_head_off
            v_lo = tl.load(v_lo_cache_ptr + vlo_base + offs_d[None, :]).to(tl.bfloat16)
            acc_lo = tl.dot(p_bf16, v_lo, acc=acc_lo)

            vhi_base = page_id * stride_vhi_page + tok_offs[:, None] * stride_vhi_tok + vhi_head_off
            v_hi = tl.load(v_hi_cache_ptr + vhi_base + offs_d[None, :]).to(tl.bfloat16)
            acc_hi = tl.dot(p_bf16, v_hi, acc=acc_hi)
            m_i = m_new

    # Boundary / diagonal tiles requiring causal masking.
    for tile_idx in range(num_full_tiles, max_tiles):
        start_n = tile_idx * BLOCK_N
        page_col = start_n // PAGE_SIZE
        page_id = tl.load(page_table_ptr + pt_row_base + page_col).to(tl.int64)
        if page_id >= 0 and page_id < NUM_CACHE_PAGES:
            tok_offs = (start_n % PAGE_SIZE) + offs_n
            kv_pos = start_n + offs_n
            kv_in_bounds = kv_pos < seq_len
            k_base = page_id * stride_k_page + tok_offs[:, None] * stride_k_tok + k_head_off
            k_lo = tl.load(
                k_cache_ptr + k_base + offs_d[None, :],
                mask=kv_in_bounds[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            k_hi = tl.load(
                k_cache_ptr + k_base + HALF_DIM + offs_d[None, :],
                mask=kv_in_bounds[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            qk = tl.dot(q_lo, tl.trans(k_lo))
            qk = tl.dot(q_hi, tl.trans(k_hi), acc=qk)
            valid_mask = kv_in_bounds[None, :] & (kv_pos[None, :] <= causal_hi[:, None]) & q_valid[:, None]
            qk = tl.where(valid_mask, qk * scale_log2, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            m_new_safe = tl.where(m_new > -float("inf"), m_new, 0.0)
            alpha = tl.where(m_i > -float("inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
            p = tl.where(qk > -float("inf"), tl.math.exp2(qk - m_new_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_lo = acc_lo * alpha[:, None]
            acc_hi = acc_hi * alpha[:, None]
            p_bf16 = p.to(tl.bfloat16)

            vlo_base = page_id * stride_vlo_page + tok_offs[:, None] * stride_vlo_tok + vlo_head_off
            v_lo = tl.load(
                v_lo_cache_ptr + vlo_base + offs_d[None, :],
                mask=kv_in_bounds[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            acc_lo = tl.dot(p_bf16, v_lo, acc=acc_lo)

            vhi_base = page_id * stride_vhi_page + tok_offs[:, None] * stride_vhi_tok + vhi_head_off
            v_hi = tl.load(
                v_hi_cache_ptr + vhi_base + offs_d[None, :],
                mask=kv_in_bounds[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            acc_hi = tl.dot(p_bf16, v_hi, acc=acc_hi)
            m_i = m_new

    v_scale = tl.load(v_descale_ptr).to(tl.float32)
    inv_l = tl.where(l_i > 0.0, v_scale / l_i, 0.0)
    tl.store(
        output_ptr + o_base + offs_d[None, :],
        (acc_lo * inv_l[:, None]).to(tl.bfloat16),
        mask=q_valid[:, None],
    )
    tl.store(
        output_ptr + o_base + HALF_DIM + offs_d[None, :],
        (acc_hi * inv_l[:, None]).to(tl.bfloat16),
        mask=q_valid[:, None],
    )


@dataclass(frozen=True)
class Query:
    operands: tuple
    softmax_scale: float

    @property
    def tokens(self) -> int:
        return self.operands[0][0][0]

    @property
    def num_q_heads(self) -> int:
        return self.operands[0][0][1]

    @property
    def num_kv_heads(self) -> int:
        return self.operands[1][0][2]

    @property
    def page_size(self) -> int:
        return self.operands[1][0][1]

    @property
    def batch(self) -> int:
        return self.operands[4][0][0]

    @property
    def max_pages(self) -> int:
        return self.operands[4][0][1]

    @property
    def num_cache_pages(self) -> int:
        return self.operands[1][0][0]

    @property
    def gqa_group(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    def scratch_bytes(self, _tactic) -> int:
        return 0


@functools.cache
def _tactics(query: Query) -> tuple[tuple[int, int, int, int], ...]:
    """Candidate (block_m, block_n, num_warps, num_stages) tactics fitting SM89 99 KiB SMEM."""
    is_bf16_kv = query.operands[1][2] == "bfloat16"
    configs = (
        (32, 32, 8, 2),
        (32, 32, 8, 1),
        (32, 32, 4, 2),
        (32, 32, 4, 1),
        (32, 64, 8, 1),
        (64, 32, 8, 1),
        (16, 64, 4, 1),
        (16, 32, 4, 2),
    )
    return tuple(
        c
        for c in configs
        if query.page_size % c[1] == 0
        and (not is_bf16_kv or (c[1] <= 32 and c[3] == 1))
    )


CONTRACT = native_contract(
    component_id="flare.wide_paged_prefill",
    query_type=Query,
    tactics=_tactics,
    semantic_version=2,
)


def _kernel_args(tensors, query: Query, tactic: tuple[int, int, int, int]):
    q, k_cache, v_lo_cache, v_hi_cache, page_table, cache_seqlens, cu_seqlens_q, k_descale, v_descale, output = tensors
    block_m, block_n, _, _ = tactic
    args = (
        q,
        k_cache,
        v_lo_cache,
        v_hi_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        k_descale,
        v_descale,
        output,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_lo_cache.stride(0),
        v_lo_cache.stride(1),
        v_lo_cache.stride(2),
        v_hi_cache.stride(0),
        v_hi_cache.stride(1),
        v_hi_cache.stride(2),
        page_table.stride(0),
        output.stride(0),
        output.stride(1),
        query.softmax_scale,
    )
    constexprs = dict(
        TOKENS=query.tokens,
        GQA_GROUP=query.gqa_group,
        PAGE_SIZE=query.page_size,
        MAX_PAGES=query.max_pages,
        NUM_CACHE_PAGES=query.num_cache_pages,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HALF_DIM=_HALF_DIM,
    )
    grid = (triton.cdiv(query.tokens, block_m), query.num_q_heads, query.batch)
    return grid, args, constexprs


@program_cache(scope="preparation")
def compile_prefill(payload, tactic, ordinal):
    query = Query(**dict(payload))
    tensors = tuple(metadata_tensor(facts) for facts in query.operands)
    _block_m, _block_n, num_warps, num_stages = tactic
    with torch.cuda.device(ordinal), compile_only_launches():
        grid, args, const = _kernel_args(tensors, query, tactic)
        prog = launch_triton(
            _wide_paged_prefill_kernel,
            grid,
            *args,
            **const,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return {"prefill": prog}


@dataclass(frozen=True)
class State:
    query: Query
    tactic: tuple[int, int, int, int]
    programs: dict

    def run(self, tensors):
        grid, args, _ = _kernel_args(tensors, self.query, self.tactic)
        self.programs["prefill"][grid](*args)


@torch.library.custom_op("flare::wide_paged_prefill", mutates_args=("output",))
def _execute(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_lo_cache: torch.Tensor,
    v_hi_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    output: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, plan.component_id, q.device)
    state.run(
        (q, k_cache, v_lo_cache, v_hi_cache, page_table, cache_seqlens, cu_seqlens_q, k_descale, v_descale, output),
    )


@_execute.register_fake
def _fake(
    q, k_cache, v_lo_cache, v_hi_cache, page_table, cache_seqlens, cu_seqlens_q,
    k_descale, v_descale, output, handle,
):
    pass


class PreparedWidePagedPrefill:
    """Prepared single-pass Triton paged prefill/extend attention for 512-dim K and split 256+256 V caches."""

    def __init__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_lo_cache: torch.Tensor,
        v_hi_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        output: torch.Tensor,
        *,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
        softmax_scale: float | None = None,
        session,
        workspace=None,
        name: str,
        tuning_page_count: int | None = None,
    ):
        del workspace
        if (
            q.ndim != 3
            or q.shape[0] <= 0
            or output.shape != q.shape
            or q.dtype != torch.bfloat16
            or output.dtype != torch.bfloat16
            or output.device != q.device
            or q.shape[-1] != _FULL_DIM
            or not q.is_contiguous()
            or not output.is_contiguous()
        ):
            raise ValueError(
                "wide paged prefill requires positive contiguous BF16 query and output on the same device with head_dim=512"
            )
        if (
            k_cache.ndim != 4
            or v_lo_cache.ndim != 4
            or v_hi_cache.ndim != 4
            or k_cache.shape[3] != _FULL_DIM
            or v_lo_cache.shape[3] != _HALF_DIM
            or v_hi_cache.shape[3] != _HALF_DIM
            or k_cache.shape[:3] != v_lo_cache.shape[:3]
            or k_cache.shape[:3] != v_hi_cache.shape[:3]
            or k_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
            or v_lo_cache.dtype != k_cache.dtype
            or v_hi_cache.dtype != k_cache.dtype
            or any(t.device != q.device or t.stride(-1) != 1 for t in (k_cache, v_lo_cache, v_hi_cache))
        ):
            raise ValueError("wide paged prefill requires matching 512-dim K and split 256+256 V paged caches")
        if k_cache.shape[1] <= 0 or k_cache.shape[1] % 16 != 0:
            raise ValueError("wide paged prefill requires positive 16-aligned page_size")
        if q.shape[1] <= 0 or k_cache.shape[2] <= 0 or q.shape[1] % k_cache.shape[2] != 0:
            raise ValueError("query heads must be positive and divisible by positive KV heads")
        if (
            page_table.ndim != 2
            or page_table.shape[0] <= 0
            or page_table.shape[1] <= 0
            or cache_seqlens.shape != (page_table.shape[0],)
            or cu_seqlens_q.shape != (page_table.shape[0] + 1,)
            or any(
                t.dtype != torch.int32 or t.device != q.device or t.stride(-1) != 1
                for t in (page_table, cache_seqlens, cu_seqlens_q)
            )
        ):
            raise ValueError("wide paged prefill requires positive contiguous int32 paged metadata on the query device")
        page_cap = k_cache.shape[0]
        if tuning_page_count is None:
            tuning_page_count = page_cap
        if type(tuning_page_count) is not int or not 0 < tuning_page_count <= page_cap:
            raise ValueError("wide paged prefill tuning requires a positive backed page count")
        self.tuning_page_count = tuning_page_count
        self.softmax_scale = (_FULL_DIM ** -0.5) if softmax_scale is None else float(softmax_scale)
        if not math.isfinite(self.softmax_scale) or self.softmax_scale <= 0.0:
            raise ValueError("wide paged prefill softmax_scale must be a positive finite float")

        device = q.device
        if k_descale is None:
            kd = persistent_empty((1,), torch.float32, device).fill_(1.0)
        elif k_descale.dtype != torch.float32 or k_descale.numel() != 1 or k_descale.device != device:
            raise ValueError("k_descale must be a single float32 scalar on the query device")
        else:
            kd = k_descale
        if v_descale is None:
            vd = persistent_empty((1,), torch.float32, device).fill_(1.0)
        elif v_descale.dtype != torch.float32 or v_descale.numel() != 1 or v_descale.device != device:
            raise ValueError("v_descale must be a single float32 scalar on the query device")
        else:
            vd = v_descale
        self.arguments = (q, k_cache, v_lo_cache, v_hi_cache, page_table, cache_seqlens, cu_seqlens_q, kd, vd, output)
        query = Query(tuple(tensor_facts(x) for x in self.arguments), self.softmax_scale)
        if not _tactics(query):
            raise ValueError("no valid wide paged prefill tactics for geometry")
        payload = CONTRACT.encode_query(query)

        def materialize(tactic):
            programs = compile_prefill(payload, tactic, device.index)
            load_programs(programs)
            return attach_programs(State(query, tactic, programs), *programs.values())

        self.plan = native_plan(
            contract=CONTRACT,
            query=query,
            device=device,
            scratch_bytes=query.scratch_bytes,
            materialize=materialize,
            compile_jobs=lambda tactic, dev: (
                CompileJob.create(
                    "hyperflare_recipes.components.wide_paged_prefill:compile_prefill",
                    payload,
                    tactic,
                    dev.ordinal,
                ),
            ),
        )

        declaration = self.arguments

        def call(state, benchmark=False):
            args = declaration
            produce = None
            if benchmark:
                def inputs():
                    dq, kc, vlo, vhi, pt, lens, cu, dk, dv, dout = declaration
                    bq = dq.clone().normal_(0.0, 0.2)
                    bout = torch.empty_like(dout)
                    bpt = torch.empty_like(pt)
                    blens = torch.empty_like(lens)
                    bcu = torch.empty_like(cu)
                    extent = min(max(dq.shape[0], 4096), pt.shape[1] * kc.shape[1])
                    pages_per_row = triton.cdiv(extent, kc.shape[1])
                    page_ids = (
                        torch.arange(pt.shape[0], device=pt.device, dtype=torch.int64)[:, None] * pages_per_row
                        + torch.arange(pt.shape[1], device=pt.device, dtype=torch.int64)
                    )
                    bpt.copy_((page_ids % self.tuning_page_count).to(pt.dtype))
                    blens.fill_(extent)
                    # Evenly distribute query tokens across batch entries (typically batch=1).
                    per_req = dq.shape[0] // pt.shape[0]
                    bcu.copy_(
                        (torch.arange(cu.numel(), device=cu.device, dtype=torch.int64) * per_req)
                        .clamp_max(dq.shape[0])
                        .to(cu.dtype)
                    )
                    return (bq, kc, vlo, vhi, bpt, blens, bcu, dk, dv, bout), bq.clone()

                args, seed = benchmark_resource(session, ("wide_paged_prefill", name), inputs)
                produce = lambda: args[0].copy_(seed)

            return PreparedCall(
                run=lambda: state.run(args),
                output=args[-1],
                produce=produce,
                owners=(),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: call(state, False),
                    benchmark_call=lambda state: call(state, True),
                ),
            ),
        )

    def functional(self, *, session, page_table=None, cache_seqlens=None, cu_seqlens_q=None):
        if page_table is not None or cache_seqlens is not None or cu_seqlens_q is not None:
            raise ValueError("functional wide paged prefill requires runtime paged metadata operands")
        q, kc, vlo, vhi, pt, _lens, _cu, kd, vd, out = self.arguments
        self.caches = (kc, vlo, vhi)
        self.descales = (kd, vd)
        self.query_layout = (tuple(q.shape), q.dtype, q.device)
        self.metadata_layout = tuple(pt.shape)
        self.output_shape = tuple(out.shape)
        self.output_dtype = out.dtype
        self._finalized = False
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self._finalized = True
        self.arguments = None

    def __call__(self, q=None, *, page_table=None, cache_seqlens=None, cu_seqlens_q=None):
        if self.arguments is not None:
            if hasattr(self, "_finalized"):
                raise RuntimeError("functional wide paged prefill requires finalized preparation")
            self.arguments[-1].zero_()
            _execute(*self.arguments, self.plan.handle)
            return self.arguments[-1]
        if q is None or page_table is None or cache_seqlens is None or cu_seqlens_q is None:
            raise ValueError("functional wide paged prefill requires query and paged metadata tensors")
        if (tuple(q.shape), q.dtype, q.device) != self.query_layout or not q.is_contiguous():
            raise ValueError("functional wide paged prefill query differs from prepared geometry")
        batch, max_pages = self.metadata_layout
        if (
            page_table.shape != (batch, max_pages)
            or cache_seqlens.shape != (batch,)
            or cu_seqlens_q.shape != (batch + 1,)
            or page_table.dtype != torch.int32
            or cache_seqlens.dtype != torch.int32
            or cu_seqlens_q.dtype != torch.int32
            or page_table.device != q.device
            or cache_seqlens.device != q.device
            or cu_seqlens_q.device != q.device
            or page_table.stride(1) != 1
            or cache_seqlens.stride(0) != 1
            or cu_seqlens_q.stride(0) != 1
        ):
            raise ValueError("functional wide paged prefill metadata differs from prepared layout")
        output = torch.zeros(self.output_shape, dtype=self.output_dtype, device=q.device)
        _execute(
            q,
            *self.caches,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            *self.descales,
            output,
            self.plan.handle,
        )
        return output
