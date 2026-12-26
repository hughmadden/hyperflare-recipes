# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-Flash 9-layer CSA Sparse MLA (576-dim absorbed + head-wise gate + 3D MRoPE)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.attention import sparse_mla
from b12x.preparation import PreparedCall
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.head_gate import PreparedHeadGate
from hyperflare_recipes.components.linear import (
    BatchedUnquantizedProjection,
    UnquantizedProjection,
    prepare_projection,
)
from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA
from hyperflare_recipes.components.sparse_mla_sm103 import Sm103PrefillSparseMLA, Sm103SparseMLA
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tuning import declare

from .config import Bailing33Config
from .contract import CSA_LATENT_RECORD_BYTES
from .indexer import (
    IndexMetadata,
    IndexScratch,
    IndexState,
    PreparedBailingIndexer,
    _apply_bailing_mrope_interleave,
    bailing_inv_freq,
)

VALID_MLA_HEADS: tuple[int, ...] = (8, 16, 32, 64)


@triton.jit
def _write_glm_nsa_656_kernel(
    KvNoPE,
    KvRoPE,
    Slots,
    CacheU8,
    KV_NOPE_STRIDE,
    KV_ROPE_STRIDE,
    PAGE_STRIDE_U8,
    SLOT_CAPACITY,
    PAGE_SIZE: tl.constexpr,
):
    """Quantize 512-dim BF16 NoPE into 4x128 E4M3 + 4xFP32 scales and pack 64-dim BF16 RoPE (656B/tok)."""
    tok = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + tok).to(tl.int64)
    if slot < 0 or slot >= SLOT_CAPACITY:
        return
    page = slot // PAGE_SIZE
    entry = slot - page * PAGE_SIZE
    dst = CacheU8 + page * PAGE_STRIDE_U8 + entry * 656
    src_nope = KvNoPE + tok * KV_NOPE_STRIDE
    offs128 = tl.arange(0, 128)
    for grp in tl.static_range(4):
        vals = tl.load(src_nope + grp * 128 + offs128).to(tl.float32)
        amax = tl.max(tl.abs(vals), axis=0)
        scale = tl.where(amax > 0.0, amax / 448.0, 1.0)
        q = tl.minimum(tl.maximum(vals / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(dst + grp * 128 + offs128, q.to(tl.uint8, bitcast=True))
        tl.store((dst + 512).to(tl.pointer_type(tl.float32)) + grp, scale)
    src_rope = KvRoPE + tok * KV_ROPE_STRIDE
    offs64 = tl.arange(0, 64)
    rope_bf16 = tl.load(src_rope + offs64).to(tl.bfloat16)
    tl.store((dst + 528).to(tl.pointer_type(tl.bfloat16)) + offs64, rope_bf16)


def warmup_bailing_mla_cache(
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
):
    """Pre-compile and initialize ``_write_glm_nsa_656_kernel`` before freezing a session."""
    if not cache.is_cuda or int(kv_nope.shape[0]) == 0:
        return None
    from ignition.preparation.triton import warmup_triton

    tokens = int(kv_nope.shape[0])
    page_size = int(cache.shape[1])
    slot_capacity = int(cache.shape[0]) * page_size
    compiled = warmup_triton(
        _write_glm_nsa_656_kernel,
        (
            kv_nope,
            kv_rope,
            slots,
            cache,
            int(kv_nope.stride(0)),
            int(kv_rope.stride(0)),
            int(cache.stride(0)),
            slot_capacity,
        ),
        (tokens,),
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    init_handles = getattr(compiled, "_init_handles", None)
    if callable(init_handles):
        init_handles()
    return compiled


def write_bailing_mla_cache(
    kv_nope: torch.Tensor,
    kv_rope: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
) -> torch.Tensor:
    """Write ``[tokens, 512]`` BF16 NoPE + ``[tokens, 64]`` BF16 RoPE into ``[pages*4, 64, 656]`` uint8 cache.

    Matches b12x ``ModelType.GLM_NSA`` / ``ScaleFormat.ARBITRARY_FP32`` record layout bit-for-bit:
    ``[0..512)`` 4x128 E4M3 NoPE, ``[512..528)`` 4xFP32 scales (``amax/448``), ``[528..656)`` 64xBF16 RoPE.
    Runs via Triton on CUDA and via pure PyTorch reference on CPU for offline verification.
    """
    if (
        kv_nope.ndim != 2
        or kv_nope.shape[1] != 512
        or kv_rope.ndim != 2
        or kv_rope.shape != (kv_nope.shape[0], 64)
    ):
        raise ValueError(
            f"write_bailing_mla_cache expects kv_nope [T, 512] and kv_rope [T, 64], "
            f"got {tuple(kv_nope.shape)} and {tuple(kv_rope.shape)}"
        )
    if cache.ndim != 3 or cache.shape[2] != CSA_LATENT_RECORD_BYTES or cache.dtype != torch.uint8:
        raise ValueError(
            f"write_bailing_mla_cache expects uint8 [pages, page_size, 656] cache, "
            f"got {cache.dtype} {tuple(cache.shape)}"
        )
    tokens = int(kv_nope.shape[0])
    page_size = int(cache.shape[1])
    slot_capacity = int(cache.shape[0]) * page_size
    if tokens == 0:
        return cache
    if cache.is_cuda:
        torch.library.wrap_triton(_write_glm_nsa_656_kernel)[(tokens,)](
            kv_nope,
            kv_rope,
            slots,
            cache,
            int(kv_nope.stride(0)),
            int(kv_rope.stride(0)),
            int(cache.stride(0)),
            slot_capacity,
            PAGE_SIZE=page_size,
            num_warps=4,
        )
        return cache
    slots_i64 = slots.to(torch.int64)
    for tok in range(tokens):
        slot = int(slots_i64[tok].item())
        if 0 <= slot < slot_capacity:
            page = slot // page_size
            entry = slot - page * page_size
            row = cache[page, entry]
            nope_f32 = kv_nope[tok].to(torch.float32).view(4, 128)
            amax = nope_f32.abs().amax(dim=-1, keepdim=True)
            scales = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax))
            q_fp8 = (nope_f32 / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            row[:512].copy_(q_fp8.view(torch.uint8).reshape(512))
            row[512:528].view(torch.float32).copy_(scales.squeeze(-1))
            row[528:656].view(torch.bfloat16).copy_(kv_rope[tok].to(torch.bfloat16))
    return cache


def decode_bailing_mla_record(record: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode one ``[656]`` uint8 GLM_NSA cache record back into ``(kv_nope[512], kv_rope[64])`` float32."""
    if record.shape != (CSA_LATENT_RECORD_BYTES,) or record.dtype != torch.uint8:
        raise ValueError(f"expected uint8 (656,) record, got {record.dtype} {tuple(record.shape)}")
    q_fp8 = record[:512].view(torch.float8_e4m3fn).to(torch.float32).view(4, 128)
    scales = record[512:528].view(torch.float32).view(4, 1)
    kv_nope = (q_fp8 * scales).reshape(512)
    kv_rope = record[528:656].view(torch.bfloat16).to(torch.float32)
    return kv_nope, kv_rope


@dataclass(frozen=True)
class MLAState:
    """Persistent paged 656B CSA latent cache (4x64 records per 256-token page) + C4 index state."""

    cache: torch.Tensor
    index: IndexState
    peers: torch.Tensor | None = None

    @classmethod
    def allocate(cls, pages: int, slots: int, device, *, ring: int = 4) -> MLAState:
        index = IndexState.allocate(pages, slots, device, ring=ring)
        return cls(
            cache=torch.zeros((pages * 4, 64, CSA_LATENT_RECORD_BYTES), dtype=torch.uint8, device=device),
            index=index,
        )


@dataclass(frozen=True)
class MLAScratch:
    """Caller-owned scratch buffers for one rank's CSA Sparse MLA layer (TP1/2/4/8).

    ``csa_input`` stores the fused 5-way BF16 projection ``[tokens, 864 + heads]``:
    ``[0:576]`` = ``kv_a``, ``[576:576+H]`` = ``head_gates``, ``[576+H:704+H]`` = ``index.raw_key``,
    ``[704+H:832+H]`` = ``index.gate``, ``[832+H:864+H]`` = ``index_weights_bf16``.
    All consumers support explicit row strides so zero split copies are needed.
    """

    q_a: torch.Tensor
    q_norm: torch.Tensor
    csa_input: torch.Tensor
    kv_a: torch.Tensor
    kv_nope: torch.Tensor
    query: torch.Tensor
    absorbed_query: torch.Tensor
    attended: torch.Tensor
    expanded: torch.Tensor
    head_gates: torch.Tensor
    output: torch.Tensor
    visible: torch.Tensor
    index: IndexScratch

    @classmethod
    def allocate(
        cls,
        tokens: int,
        heads: int,
        blocks: int,
        mode: str,
        device,
        *,
        context_ranks: int = 1,
        shared_page_table: bool | None = None,
        csa_input_width: int | None = None,
    ) -> MLAScratch:
        if heads not in VALID_MLA_HEADS:
            raise ValueError(f"Ling-3.3-Flash MLA scratch requires TP1/2/4/8 heads {VALID_MLA_HEADS}, got {heads!r}")

        def buf(*shape, dtype=torch.bfloat16) -> torch.Tensor:
            return torch.zeros((tokens, *shape), dtype=dtype, device=device)

        unpadded_width = 864 + heads
        width = unpadded_width if csa_input_width is None else int(csa_input_width)
        if width < unpadded_width:
            raise ValueError(
                f"Ling-3.3-Flash MLA csa_input_width {width} must be at least {unpadded_width}"
            )
        csa_input = buf(width)
        kv_a = csa_input[:, :576]
        head_gates = csa_input[:, 576 : 576 + heads]
        raw_key = csa_input[:, 576 + heads : 704 + heads]
        gate = csa_input[:, 704 + heads : 832 + heads]
        index = IndexScratch.allocate(
            tokens,
            blocks,
            mode,
            device,
            context_ranks=context_ranks,
            raw_key=raw_key,
            gate=gate,
            shared_page_table=shared_page_table,
        )
        return cls(
            q_a=buf(1536),
            q_norm=buf(1536),
            csa_input=csa_input,
            kv_a=kv_a,
            kv_nope=buf(512),
            query=buf(heads, 192),
            absorbed_query=buf(heads, 576),
            attended=buf(heads, 512),
            expanded=buf(heads, 128),
            head_gates=head_gates,
            output=buf(4096),
            visible=buf(dtype=torch.int32),
            index=index,
        )

    def rows(self, tokens: int, mode: str, *, shared_page_table: bool | None = None) -> MLAScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("Ling-3.3-Flash MLA rows exceed scratch capacity")
        return MLAScratch(
            q_a=self.q_a[:tokens],
            q_norm=self.q_norm[:tokens],
            csa_input=self.csa_input[:tokens],
            kv_a=self.kv_a[:tokens],
            kv_nope=self.kv_nope[:tokens],
            query=self.query[:tokens],
            absorbed_query=self.absorbed_query[:tokens],
            attended=self.attended[:tokens],
            expanded=self.expanded[:tokens],
            head_gates=self.head_gates[:tokens],
            output=self.output[:tokens],
            visible=self.visible[:tokens],
            index=self.index.rows(tokens, mode, shared_page_table=shared_page_table),
        )


class PreparedBailingMLA:
    """One rank's 576-dim CSA Sparse MLA branch before output all-reduce.

    Implements Ling-3.3-Flash's exact CSA attention:
    - ``q_a_proj`` (Block-FP8) -> ``q_a_layernorm`` -> ``q_b_proj`` (Block-FP8, head-sharded) -> ``[T, H, 192]``
    - ``kv_a_proj_with_mqa`` (dequantized BF16 ``[576, 4096]``) -> ``kv_a_layernorm`` on ``[:512]``
    - 3D MRoPE ``[8, 12, 12]`` via ``apply_bailing_mrope_interleave`` on ``q_pe`` (64) and ``k_pe`` (64)
    - Absorbed query ``einsum('thd,hdr->thr', q_nope, w_kc)`` concatenated with ``q_pe`` -> ``[T, H, 576]``
    - 656-byte ``ModelType.GLM_NSA`` sparse MLA paged cache + C4 ``PreparedBailingIndexer`` (topk=2048)
    - Value expansion ``einsum('thr,hrd->thd', attended, w_vc)`` -> ``PreparedHeadGate`` (``g_proj`` sigmoid gate)
    - Output projection ``dense`` (Block-FP8, column-sharded)
    """

    def __init__(
        self,
        config: Bailing33Config,
        weights: dict[str, object],
        source: torch.Tensor,
        scratch: MLAScratch,
        state: MLAState,
        metadata: IndexMetadata,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        max_cache_pages: int | None = None,
        context=None,
    ):
        rows, heads = int(scratch.query.shape[0]), int(scratch.query.shape[1])
        if (
            source.shape != (rows, config.hidden_size)
            or source.dtype != torch.bfloat16
            or source.device != scratch.query.device
        ):
            raise ValueError("Ling-3.3-Flash MLA requires BF16 [tokens, 4096] input on the scratch device")
        if heads not in VALID_MLA_HEADS:
            raise ValueError(f"Ling-3.3-Flash MLA requires TP1/2/4/8 heads {VALID_MLA_HEADS}, got {heads!r}")
        if state.cache.shape != (state.index.cache.shape[0] * 4, 64, CSA_LATENT_RECORD_BYTES):
            raise ValueError("Ling-3.3-Flash MLA cache shape mismatch")

        self.config = config
        self.weights = weights
        self.scratch = scratch
        self.state = state
        self.cache = state.cache
        self.metadata = metadata
        self.mode = mode
        self.heads = heads
        self.device = source.device
        self.eps = config.rms_norm_eps
        self.mrope_section = config.mrope_section
        self.rope_theta = config.rope_theta
        self.inv_freq = persistent_copy(
            bailing_inv_freq(rotary_dim=64, theta=self.rope_theta, device=source.device)
        )
        self.q_norm_weight = weights["q_a_layernorm.weight"]
        self.kv_norm_weight = weights["kv_a_layernorm.weight"]

        self.projections = {
            "q_a_proj": prepare_projection(
                source,
                weights["q_a_proj"],
                scratch.q_a,
                session=session,
                name=f"{name}.q_a_proj",
                workspace=workspace,
                activation_mode="auto",
            ),
            "q_b_proj": prepare_projection(
                scratch.q_norm,
                weights["q_b_proj"],
                scratch.query.view(rows, heads * 192),
                session=session,
                name=f"{name}.q_b_proj",
                workspace=workspace,
                activation_mode="auto",
            ),
            "csa_input_proj": prepare_projection(
                source,
                weights["csa_input_proj"],
                scratch.csa_input,
                session=session,
                name=f"{name}.csa_input_proj",
                workspace=workspace,
                activation_mode="auto",
            ),
            "dense": prepare_projection(
                scratch.expanded.view(rows, heads * 128),
                weights["dense"],
                scratch.output,
                session=session,
                name=f"{name}.dense",
                workspace=workspace,
                activation_mode="auto",
            ),
        }
        self.query_absorption = BatchedUnquantizedProjection(
            scratch.query[:, :, :128].transpose(0, 1),
            weights["w_kc"],
            scratch.absorbed_query[:, :, :512].transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        )
        self.value_expansion = BatchedUnquantizedProjection(
            scratch.attended.transpose(0, 1),
            weights["w_vc"],
            scratch.expanded.transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.expand_value",
        )
        self.head_gate = PreparedHeadGate(
            scratch.expanded,
            scratch.head_gates,
            session=session,
            name=f"{name}.head_gate",
        )
        self.indexer = PreparedBailingIndexer(
            config,
            weights,
            source,
            scratch.q_norm,
            scratch.index,
            state.index,
            metadata,
            mode=mode,
            session=session,
            name=f"{name}.indexer",
            workspace=workspace,
            max_cache_pages=max_cache_pages,
            context=context,
        )

        caps = sparse_mla.Caps(
            device=source.device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=2051,
            softmax_scale=config.mla_softmax_scale,
            max_batch=rows,
            max_kv_rows=max(state.cache.shape[0], 4 * (max_cache_pages or 0)) * 64,
            kv_dtype=torch.uint8,
            head_dim=576,
            v_head_dim=512,
            page_size=64,
            model_type=sparse_mla.ModelType.GLM_NSA,
            cache_record_bytes=CSA_LATENT_RECORD_BYTES,
            mode="decode" if mode == "decode" else "extend",
        )
        self.sm103_prefill = (
            context is None
            and mode == "prefill"
            and metadata.state_slots.numel() == 1
            and sm103.is_sm103(source.device)
        )
        if self.sm103_prefill:
            self.end = torch.zeros(1, dtype=torch.int64, device=source.device)
            self.attention = Sm103PrefillSparseMLA(
                scratch.absorbed_query,
                state.cache,
                scratch.index.physical,
                scratch.index.selected_lengths,
                metadata.block_table[0],
                self.end,
                scratch.attended,
                caps=caps,
                session=session,
                name=f"{name}.attention",
                workspace=workspace,
            )
        else:
            attend_cls = Sm103SparseMLA if sm103.is_sm103(source.device) else PreparedSparseMLA
            self.attention = attend_cls(
                scratch.absorbed_query,
                state.cache,
                scratch.index.physical,
                scratch.visible,
                scratch.index.selected_lengths,
                scratch.attended,
                caps=caps,
                session=session,
                name=f"{name}.attention",
                workspace=workspace,
            )

        self.mrope_plan = None
        if source.is_cuda:
            from b12x.attention.mla_mrope import plan_bailing_mrope_interleave

            q_rot_probe = scratch.query[:, :, 128:]
            q_out_probe = scratch.absorbed_query[:, :, 512:]
            k_in_probe = scratch.kv_a[:, 512:].unsqueeze(1)
            k_out_probe = torch.empty((rows, 1, 64), dtype=torch.bfloat16, device=source.device)
            self.mrope_plan = plan_bailing_mrope_interleave(
                q_rot_probe,
                k_in_probe,
                metadata.positions_3d,
                self.inv_freq,
                mrope_section=self.mrope_section,
                q_out=q_out_probe,
                k_out=k_out_probe,
            )
            mrope_args = (q_rot_probe, q_out_probe, k_in_probe, k_out_probe, metadata.positions_3d, self.inv_freq)
            declare(
                session,
                (
                    self.mrope_plan.request(
                        name=f"{name}.mrope",
                        prepare_call=lambda st: PreparedCall(run=lambda: st.run(*mrope_args)),
                    ),
                ),
            )
            warmup_bailing_mla_cache(
                scratch.kv_nope,
                k_out_probe.squeeze(1),
                state.cache,
                metadata.token_slots,
            )

    def rebind_pages(self) -> None:
        self.cache = self.state.cache
        self.indexer.rebind_pages()
        self.attention.rebind_cache(self.cache)

    def functional(self, *, session):
        for proj in self.projections.values():
            proj.functional(session=session)
        self.query_absorption.functional(session=session)
        self.value_expansion.functional(session=session)
        self.head_gate.functional(session=session)
        self.indexer.functional(session=session)
        self.attention.functional(session=session)
        self.scratch = self.metadata = None
        return self

    def __call__(self, source: torch.Tensor, metadata: IndexMetadata) -> torch.Tensor:
        rows = int(source.shape[0])
        device = source.device
        mrope = _apply_bailing_mrope_interleave()

        q_a = self.projections["q_a_proj"](source)
        q_norm = torch.empty_like(q_a)
        rms_norm(q_a, self.q_norm_weight, q_norm, self.eps, round_before_weight=True)

        # Single fused GEMM (padded MXFP8 on SM12x, BF16 elsewhere) for kv_a[576], head_gates[H],
        # idx.wk[128], idx.wk_gate[128], idx.weights[32]; zero-copy slice drops any SM12x row padding.
        csa_in = self.projections["csa_input_proj"](source)
        h = self.heads
        csa_valid = csa_in[:, : 864 + h]
        kv_a = csa_valid[:, :576]
        head_gates = csa_valid[:, 576 : 576 + h]
        idx_raw_key = csa_valid[:, 576 + h : 704 + h]
        idx_gate = csa_valid[:, 704 + h : 832 + h]
        idx_weights = csa_valid[:, 832 + h : 864 + h].to(torch.float32).contiguous()

        # flashinfer.triton.norm.rms_norm natively supports row-strided kv_a[:, :512] (zero clone).
        kv_nope = torch.empty((rows, 512), dtype=torch.bfloat16, device=device)
        rms_norm(kv_a[:, :512], self.kv_norm_weight, kv_nope, self.eps, round_before_weight=True)

        query = self.projections["q_b_proj"](q_norm).view(rows, h, 192)
        absorbed = torch.empty((rows, h, 576), dtype=torch.bfloat16, device=device)

        # Write rotated q_pe directly into absorbed[:, :, 512:] (zero q_pe/k_pe clones or copies).
        k_out = torch.empty((rows, 1, 64), dtype=torch.bfloat16, device=device)
        _, k_pe_3d = mrope(
            query[:, :, 128:],
            kv_a[:, 512:].unsqueeze(1),
            metadata.positions_3d,
            self.inv_freq,
            mrope_section=self.mrope_section,
            q_out=absorbed[:, :, 512:],
            k_out=k_out,
            plan=self.mrope_plan,
        )
        k_pe = k_pe_3d.squeeze(1)

        write_bailing_mla_cache(kv_nope, k_pe, self.cache, metadata.token_slots)

        physical, selected_lengths, _ = self.indexer(
            q_norm, idx_raw_key, idx_gate, idx_weights, metadata
        )

        self.query_absorption(query[:, :, :128].transpose(0, 1), output=absorbed[:, :, :512].transpose(0, 1))

        visible = (metadata.positions + 1).clamp_min(0).to(torch.int32)
        if self.sm103_prefill:
            end = (metadata.positions.amax() + 1).clamp_min(0).reshape(1)
            attended = self.attention(absorbed, physical, selected_lengths, metadata.block_table[0], end)
        else:
            attended = self.attention(absorbed, physical, visible, selected_lengths, cache=self.cache)

        expanded = torch.empty((rows, h, 128), dtype=torch.bfloat16, device=device)
        self.value_expansion(attended.transpose(0, 1), output=expanded.transpose(0, 1))
        gated = self.head_gate(expanded, head_gates)
        return self.projections["dense"](gated.view(rows, h * 128))
