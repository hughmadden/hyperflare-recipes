# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-Flash C4 weighted-pool CSA indexer with 3D MRoPE [8, 12, 12] and LayerNorm k_norm."""

from __future__ import annotations

from dataclasses import dataclass
import inspect

import torch
from b12x.attention import dsa_indexer, sparse_mla
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.indexer import PreparedSparseIndexer
from hyperflare_recipes.components.indexer_sm103 import Sm103SparseIndexer
from hyperflare_recipes.components.linear import UnquantizedProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tuning import declare

from .config import Bailing33Config

_SELECT_ROWS = 512


def bailing_inv_freq(*, rotary_dim: int = 64, theta: float = 20_000_000.0, device="cpu") -> torch.Tensor:
    """Compute contiguous FP32 ``[rotary_dim // 2]`` RoPE inverse frequencies for Ling-3.3-Flash."""
    return (1.0 / (float(theta) ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))).contiguous()


def _bailing_pool():
    """Import Lane B's ``b12x.attention.dsa_indexer.bailing_pool`` module on demand."""
    try:
        from b12x.attention.dsa_indexer import bailing_pool
    except ImportError as exc:
        raise RuntimeError(
            "Ling-3.3-Flash CSA indexer requires b12x.attention.dsa_indexer.bailing_pool "
            "(plan_queries, quantize_queries, plan_pools, update_pools)"
        ) from exc
    return bailing_pool


def _apply_bailing_mrope_interleave():
    """Import Lane B's ``b12x.attention.mla_mrope.apply_bailing_mrope_interleave`` on demand."""
    try:
        from b12x.attention.mla_mrope import apply_bailing_mrope_interleave
    except ImportError as exc:
        raise RuntimeError(
            "Ling-3.3-Flash 3D MRoPE requires b12x.attention.mla_mrope.apply_bailing_mrope_interleave"
        ) from exc
    return apply_bailing_mrope_interleave


def compute_bailing_mrope_cos_sin(
    positions_3d: torch.Tensor,
    *,
    rotary_dim: int = 64,
    theta: float = 20_000_000.0,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute interleaved 3D MRoPE (cos, sin) matching ``modeling_bailing_moe_v3_3.py``.

    ``positions_3d`` has shape ``[3, tokens]`` (or ``[tokens]`` broadcast to all 3 axes for
    text-only inputs). The 32 rotary frequency pairs are arranged with H/W interleaved first
    (24 pairs from ``mrope_section[1]=12`` and ``mrope_section[2]=12``) followed by T
    (8 pairs from ``mrope_section[0]=8``), then duplicated across the 64 rotary dims.
    """
    if positions_3d.ndim == 1:
        pos = positions_3d.unsqueeze(0).expand(3, -1)
    elif positions_3d.ndim == 2 and positions_3d.shape[0] == 3:
        pos = positions_3d
    elif positions_3d.ndim == 2 and positions_3d.shape[1] == 3:
        pos = positions_3d.transpose(0, 1)
    else:
        raise ValueError(f"positions_3d must have shape [tokens], [3, tokens], or [tokens, 3], got {tuple(positions_3d.shape)}")
    half = rotary_dim // 2
    if sum(mrope_section) != half:
        raise ValueError(f"sum(mrope_section)={sum(mrope_section)} must equal rotary_dim//2={half}")
    device = pos.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
    # Centered 3D MRoPE allows negative spatial H/W coordinates (pos[1], pos[2]); only temporal pos[0] < 0 marks inactive rows.
    active = pos[0] >= 0
    safe_pos = torch.where(active.unsqueeze(0), pos, torch.zeros_like(pos)).to(torch.float32)  # [3, tokens]
    # freqs: [3, tokens, half]
    freqs = safe_pos.unsqueeze(-1) * inv_freq.view(1, 1, half)
    t_sec, h_sec, w_sec = mrope_section
    # Split each axis into (T, H, W) bands and interleave H, W before T per apply_video_rope.
    h_idx = torch.arange(h_sec, device=device)
    w_idx = torch.arange(w_sec, device=device)
    t_idx = torch.arange(t_sec, device=device)
    # Match modeling_bailing_moe_v3_3.py Bailing3DRotaryEmbedding: [H0, W0, H1, W1, ..., T0..T7]
    hw_len = h_sec + w_sec
    merged = torch.empty((pos.shape[1], half), dtype=torch.float32, device=device)
    merged[:, 0 : 2 * min(h_sec, w_sec) : 2] = freqs[1, :, h_idx[: min(h_sec, w_sec)]]
    merged[:, 1 : 2 * min(h_sec, w_sec) : 2] = freqs[2, :, w_idx[: min(h_sec, w_sec)]]
    merged[:, hw_len : hw_len + t_sec] = freqs[0, :, t_idx]
    emb = torch.cat((merged, merged), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


@dataclass(frozen=True)
class IndexState:
    """Persistent C4 index cache (64 pools x 132B per 256-token model page) and 4-token pooling tail."""

    cache: torch.Tensor
    tail: torch.Tensor
    tail_positions: torch.Tensor | None = None

    @classmethod
    def allocate(cls, pages: int, slots: int, device, *, ring: int = 4) -> IndexState:
        if pages <= 0 or slots <= 0 or ring < 4 or ring % 4:
            raise ValueError("Ling-3.3-Flash index state requires positive pages/slots and ring divisible by 4")
        return cls(
            cache=torch.zeros((pages, 64, 132), dtype=torch.uint8, device=device),
            tail=torch.zeros((slots, 2, ring, 128), dtype=torch.bfloat16, device=device),
            tail_positions=torch.zeros((slots, 3, ring), dtype=torch.int64, device=device),
        )


@dataclass(frozen=True)
class IndexMetadata:
    """Invocation-local CSA indexer & MLA addressing metadata (supports 1D or 3D MRoPE positions)."""

    positions: torch.Tensor  # [tokens] linear 1D logical positions (used for pool lengths / causal bounds)
    positions_3d: torch.Tensor  # [3, tokens] T/H/W positions for 3D MRoPE
    token_slots: torch.Tensor
    requests: torch.Tensor
    state_slots: torch.Tensor
    query_start_loc: torch.Tensor
    block_table: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, sequences: int, blocks: int, device) -> IndexMetadata:
        if min(tokens, sequences, blocks) <= 0:
            raise ValueError("Ling-3.3-Flash index metadata requires positive capacities")
        return cls(
            positions=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            positions_3d=torch.full((3, tokens), -1, dtype=torch.int64, device=device),
            token_slots=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            requests=torch.zeros(tokens, dtype=torch.int32, device=device),
            state_slots=torch.full((sequences,), -1, dtype=torch.int64, device=device),
            query_start_loc=torch.zeros(sequences + 1, dtype=torch.int32, device=device),
            block_table=torch.full((sequences, blocks), -1, dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class IndexScratch:
    query: torch.Tensor
    query_fp8: torch.Tensor
    query_scales: torch.Tensor
    raw_key: torch.Tensor
    gate: torch.Tensor
    weights: torch.Tensor
    pool_lengths: torch.Tensor
    pools: torch.Tensor
    physical: torch.Tensor
    selected_lengths: torch.Tensor
    page_table: torch.Tensor
    scores: torch.Tensor
    candidates: torch.Tensor
    gathered: torch.Tensor
    global_pools: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        mode: str,
        device,
        *,
        context_ranks: int = 1,
        empty: bool = False,
        raw_key: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        shared_page_table: bool | None = None,
    ) -> IndexScratch:
        if tokens <= 0 or blocks <= 0 or mode not in ("decode", "prefill"):
            raise ValueError("Ling-3.3-Flash index scratch requires positive capacities and decode/prefill mode")
        alloc = torch.empty if empty else torch.zeros

        def buf(width: int, dtype=torch.bfloat16) -> torch.Tensor:
            return alloc((tokens, width), dtype=dtype, device=device)

        ctx_rows = tokens if context_ranks > 1 else 0
        shared_table = (mode == "prefill") if shared_page_table is None else bool(shared_page_table)
        page_rows = 1 if shared_table else tokens
        return cls(
            query=buf(4096),
            query_fp8=buf(4096, torch.float8_e4m3fn),
            query_scales=buf(32, torch.float32),
            raw_key=buf(128) if raw_key is None else raw_key,
            gate=buf(128) if gate is None else gate,
            weights=buf(32, torch.float32),
            pool_lengths=alloc(tokens, dtype=torch.int32, device=device),
            pools=buf(512, torch.int32),
            physical=buf(2051, torch.int32),
            selected_lengths=alloc(tokens, dtype=torch.int32, device=device),
            page_table=alloc((page_rows, blocks), dtype=torch.int32, device=device),
            scores=alloc((ctx_rows, 512), dtype=torch.float32, device=device),
            candidates=alloc((ctx_rows, 512, 2), dtype=torch.float32, device=device),
            gathered=alloc((ctx_rows, context_ranks * 512, 2), dtype=torch.float32, device=device),
            global_pools=(
                alloc((ctx_rows, 512), dtype=torch.int32, device=device)
                if empty
                else torch.full((ctx_rows, 512), -1, dtype=torch.int32, device=device)
            ),
        )

    def rows(self, tokens: int, mode: str, *, shared_page_table: bool | None = None) -> IndexScratch:
        if type(tokens) is not int or not 0 < tokens <= self.query.shape[0] or mode not in ("decode", "prefill"):
            raise ValueError("Ling-3.3-Flash index rows exceed scratch capacity")
        shared_table = (mode == "prefill") if shared_page_table is None else bool(shared_page_table)
        page_rows = 1 if shared_table else tokens
        if page_rows > self.page_table.shape[0]:
            raise ValueError(
                f"Ling-3.3-Flash index scratch page_table has {self.page_table.shape[0]} rows, need {page_rows}"
            )
        return IndexScratch(
            query=self.query[:tokens],
            query_fp8=self.query_fp8[:tokens],
            query_scales=self.query_scales[:tokens],
            raw_key=self.raw_key[:tokens],
            gate=self.gate[:tokens],
            weights=self.weights[:tokens],
            pool_lengths=self.pool_lengths[:tokens],
            pools=self.pools[:tokens],
            physical=self.physical[:tokens],
            selected_lengths=self.selected_lengths[:tokens],
            page_table=self.page_table[:page_rows],
            scores=self.scores[:tokens],
            candidates=self.candidates[:tokens],
            gathered=self.gathered[:tokens],
            global_pools=self.global_pools[:tokens],
        )


def _call_with_supported_kwargs(fn, *args, **kwargs):
    """Call ``fn(*args, **filtered_kwargs)`` forwarding only keyword parameters accepted by ``fn``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


class PreparedBailingIndexer:
    """Replicated C4 weighted-pool CSA indexer for Ling-3.3-Flash (9 CSA layers).

    Matches ``modeling_bailing_moe_v3_3.py``:
    - 32 heads x 128 head_dim, ``index_compress_ratio=4``, ``index_topk=2048`` (512 pools).
    - 3D MRoPE ``[8, 12, 12]`` applied to the leading 64 dims of index queries and pooled keys.
    - Weighted 4-token pooling via ``wk_gate`` + ``wk_gate_ape`` ``[4, 128]``, followed by
      ``LayerNorm`` ``k_norm`` (``eps=1e-6``) post-pooling and FP8 quantization into 132B records.
    """

    def __init__(
        self,
        config: Bailing33Config,
        weights: dict[str, object],
        source: torch.Tensor,
        query_residual: torch.Tensor,
        scratch: IndexScratch,
        state: IndexState,
        metadata: IndexMetadata,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        max_cache_pages: int | None = None,
        context=None,
    ):
        rows = int(source.shape[0])
        if (
            source.shape != (rows, config.hidden_size)
            or query_residual.shape != (rows, config.q_lora_rank)
            or source.dtype != torch.bfloat16
            or query_residual.dtype != torch.bfloat16
            or source.device != query_residual.device
        ):
            raise ValueError("Ling-3.3-Flash indexer requires BF16 hidden[rows,4096] and query[rows,1536]")
        if mode not in ("decode", "prefill") or metadata.state_slots.numel() < 1:
            raise ValueError("Ling-3.3-Flash indexer requires decode/prefill mode and at least one sequence")

        self.config = config
        self.scratch = scratch
        self.state = state
        self.cache = state.cache
        self.metadata = metadata
        self.mode = mode
        self.shared_page_table = mode == "prefill" and metadata.state_slots.numel() == 1
        self.blocks = int(metadata.block_table.shape[1])
        self.context = context

        self.ape = weights["indexer.wk_gate_ape"]
        self.k_norm_weight = weights["indexer.k_norm.weight"]
        self.k_norm_bias = weights["indexer.k_norm.bias"]
        self.k_norm_eps = float(config.text["index_k_norm_eps"])
        self.mrope_section = config.mrope_section
        self.rope_theta = config.rope_theta
        self.inv_freq = persistent_copy(
            bailing_inv_freq(rotary_dim=64, theta=self.rope_theta, device=source.device)
        )

        self.query_projection = UnquantizedProjection(
            query_residual, weights["indexer.wq_b"], scratch.query, session=session, name=f"{name}.wq_b"
        )

        if state.tail_positions is None:
            raise ValueError("Ling-3.3-Flash CSA indexer requires state.tail_positions [slots, 3, ring]")

        pool_mod = _bailing_pool()
        self.query_arguments = (
            scratch.query.view(rows, 32, 128),
            metadata.positions_3d,
            self.inv_freq,
            scratch.query_fp8.view(rows, 32, 128),
            scratch.query_scales,
            scratch.weights,
        )
        self.query_plan = pool_mod.plan_queries(
            *self.query_arguments,
            mrope_section=self.mrope_section,
        )
        self.pool_arguments = (
            state.cache,
            state.tail,
            state.tail_positions,
            metadata.state_slots,
            metadata.query_start_loc,
            scratch.raw_key,
            scratch.gate,
            self.ape,
            self.k_norm_weight,
            self.k_norm_bias,
            self.inv_freq,
            metadata.token_slots,
            metadata.positions,
            metadata.positions_3d,
        )
        self.pool_plan = pool_mod.plan_pools(
            *self.pool_arguments,
            mode=mode,
            k_norm_eps=self.k_norm_eps,
            mrope_section=self.mrope_section,
        )
        query_args, pool_args = self.query_arguments, self.pool_arguments
        declare(
            session,
            (
                self.query_plan.request(
                    name=f"{name}.rotate_quantize",
                    prepare_call=lambda st: PreparedCall(run=lambda: st.quantize(*query_args)),
                ),
                self.pool_plan.request(
                    name=f"{name}.pool",
                    prepare_call=lambda st: PreparedCall(run=lambda: st.update(*pool_args)),
                ),
            ),
        )

        if self.shared_page_table:
            page_table = scratch.page_table[:1].expand(rows, -1)
        elif scratch.page_table.shape[0] >= rows:
            page_table = scratch.page_table[:rows]
        else:
            page_table = torch.zeros((rows, self.blocks), dtype=torch.int32, device=source.device)
        flat_cache = state.cache.view(state.cache.shape[0], -1)
        step = _SELECT_ROWS if mode == "prefill" else rows
        # b12x dsa_indexer sets shared_page_table=(caps.mode == "prefill"), which only reads row 0.
        # Multi-sequence packed prefill needs per-row page tables (mode="decode" in dsa_indexer.Caps).
        selector_mode = "prefill" if self.shared_page_table else "decode"
        selector_cls = Sm103SparseIndexer if sm103.is_sm103(source.device) else PreparedSparseIndexer
        self.selectors = tuple(
            selector_cls(
                scratch.query_fp8[start:end].view(end - start, 32, 128),
                scratch.weights[start:end],
                flat_cache,
                page_table[start:end],
                scratch.pool_lengths[start:end],
                None,
                scratch.pools[start:end],
                caps=None
                if selector_cls is Sm103SparseIndexer
                else dsa_indexer.Caps(
                    device=source.device,
                    num_q_heads=32,
                    max_q_rows=end - start,
                    max_page_table_width=page_table.shape[1],
                    topk=512,
                    mode=selector_mode,
                ),
                session=session,
                name=f"{name}.select" if end - start == rows else f"{name}.select{start}",
                workspace=workspace,
                scores=None if context is None else scratch.scores[start:end],
            )
            for start in range(0, rows, step)
            for end in (min(start + step, rows),)
        )
        self.scratch_plans = tuple(
            sel.plan for sel in self.selectors if isinstance(sel, PreparedSparseIndexer)
        )
        self.expand_options = {
            "pool_size": 4,
            "block_size": 256,
            "block_stride_rows": 256,
            "num_cache_blocks": state.cache.shape[0],
        }
        self.expand_plan = sparse_mla.plan_pooled_selection(
            device=source.device,
            max_rows=rows,
            page_size=256,
            max_page_table_width=metadata.block_table.shape[1],
            num_cache_blocks=max(state.cache.shape[0], max_cache_pages or 0),
        )
        expand_args = (
            scratch.pools,
            metadata.positions,
            metadata.requests,
            metadata.block_table,
            scratch.physical,
            scratch.selected_lengths,
        )
        expand_opts = self.expand_options
        declare(
            session,
            (
                self.expand_plan.request(
                    name=f"{name}.expand",
                    prepare_call=lambda st: PreparedCall(run=lambda: st.run(*expand_args, **expand_opts)),
                ),
            ),
        )

    def rebind_pages(self) -> None:
        cache = self.state.cache
        self.cache = cache
        for selector in self.selectors:
            selector.rebind_cache(cache.view(cache.shape[0], -1))
        self.expand_options["num_cache_blocks"] = cache.shape[0]

    def functional(self, *, session):
        self.query_projection.functional(session=session)
        for selector in self.selectors:
            selector.functional(session=session)
        self.scratch = self.metadata = self.query_arguments = self.pool_arguments = None
        return self

    def __call__(
        self,
        query_residual: torch.Tensor,
        raw_key: torch.Tensor,
        gate: torch.Tensor,
        weights: torch.Tensor,
        metadata: IndexMetadata,
    ):
        rows = int(query_residual.shape[0])
        device = query_residual.device
        pool_mod = _bailing_pool()

        query = self.query_projection(query_residual).view(rows, 32, 128)

        # bailing_pool.quantize_queries fuses 3D MRoPE rotation of dims 0..63, FP8 quant, and weight scaling.
        query_fp8 = torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn, device=device)
        query_scales = torch.empty((rows, 32), dtype=torch.float32, device=device)
        pool_mod.quantize_queries(
            query,
            metadata.positions_3d,
            self.inv_freq,
            query_fp8,
            query_scales,
            weights,
            plan=self.query_plan,
        )
        pool_mod.update_pools(
            self.cache,
            self.state.tail,
            self.state.tail_positions,
            metadata.state_slots,
            metadata.query_start_loc,
            raw_key,
            gate,
            self.ape,
            self.k_norm_weight,
            self.k_norm_bias,
            self.inv_freq,
            metadata.token_slots,
            metadata.positions,
            metadata.positions_3d,
            plan=self.pool_plan,
        )

        pool_lengths = ((metadata.positions + 1) // 4).clamp_min(0).to(torch.int32)
        if self.shared_page_table:
            page_table = metadata.block_table.expand(rows, -1)
        else:
            page_table = metadata.block_table[metadata.requests.long()]

        step = _SELECT_ROWS if self.mode == "prefill" else rows
        flat_cache = self.cache.view(self.cache.shape[0], -1)
        if len(self.selectors) == 1:
            selected = self.selectors[0](
                query_fp8.view(rows, 32, 128),
                weights,
                page_table,
                pool_lengths,
                None,
                cache=flat_cache,
            )
            pools = selected[0] if isinstance(selected, tuple) else selected
        else:
            pools = torch.empty((rows, 512), dtype=torch.int32, device=device)
            for selector, start in zip(self.selectors, range(0, rows, step), strict=True):
                end = min(rows, start + step)
                if isinstance(selector, PreparedSparseIndexer):
                    selector(
                        query_fp8[start:end].view(end - start, 32, 128),
                        weights[start:end],
                        page_table[start:end],
                        pool_lengths[start:end],
                        None,
                        cache=flat_cache,
                        output=pools[start:end],
                    )
                else:
                    selected = selector(
                        query_fp8[start:end].view(end - start, 32, 128),
                        weights[start:end],
                        page_table[start:end],
                        pool_lengths[start:end],
                        None,
                        cache=flat_cache,
                    )
                    if isinstance(selected, tuple):
                        selected = selected[0]
                    pools[start:end].copy_(selected)

        physical = torch.empty((rows, 2051), dtype=torch.int32, device=device)
        selected_lengths = torch.empty(rows, dtype=torch.int32, device=device)
        sparse_mla.expand_pooled_topk_to_physical_slots(
            pools,
            metadata.positions,
            metadata.requests,
            metadata.block_table,
            physical,
            selected_lengths,
            **self.expand_options,
            plan=self.expand_plan,
        )
        return physical, selected_lengths, page_table
