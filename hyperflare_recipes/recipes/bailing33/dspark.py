# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 2 native DSpark speculative drafting for ``inclusionAI/Ling-3.3-flash-dspark``.

Architecture (verified bit-for-bit against ``LingV3ForCausalLMDSparkMLA``):
- Target conditioning: concatenates target hidden taps from layers ``[55, 63, 71]``
  (``3 x 4096 = 12288``) -> ``target_proj`` (``12288 -> 4096``) -> ``target_norm``.
  Projects accepted positions once per draft layer through ``kv_a_proj_with_mqa`` ->
  ``kv_a_layernorm`` (512) + 3D MRoPE (64) into a 2048-token BF16 SWA ring buffer.
- 3 draft decoder layers: non-causal SWA-2048 dense MLA (``b12x.attention.dense_mla``,
  ``causal=False``, ``q_lora_rank=1536, kv_lora_rank=512, qk_nope=128, qk_rope=64, v=128``
  + head-wise sigmoid ``g_proj``) + 128E top-4 MXFP8 MoE (``n_group=8, topk_group=4,
  routed_scaling_factor=2.5``, sigmoid + ``expert_bias``) + 1 shared expert.
- Output heads: ``final_layernorm`` -> shared target ``lm_head``, replicated BF16 rank-256
  Markov transition head (``markov_w1`` / ``markov_w2``), and pre-norm confidence head
  (``confidence_head.proj`` ``[1, 4352]``) over block size 5 (``mask_token_id=156894``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from b12x.attention import dense_mla
from b12x.preparation import PreparedCall
from flashinfer.triton.norm import fused_add_rms_norm, rms_norm

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.dense_mla import PreparedDenseMLA
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.kda_speculation import KDARecords, PreparedKDAReplay
from hyperflare_recipes.components.linear import (
    BatchedUnquantizedProjection,
    UnquantizedProjection,
    prepare_projection,
)
from hyperflare_recipes.components.markov_sampling import (
    PreparedRowScaledFP8MarkovProjection,
    RowScaledFP8MarkovWeight,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.recurrent import DeltaMetadata, DeltaState, _commit_convolution
from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.tuning import declare

from .contract import VOCABULARY
from .decoder import DecoderScratch, PreparedBailingDecoder
from .dspark_config import BailingDSparkConfig
from .dspark_weights import BailingDSparkWeights, DSparkLayerWeights
from .indexer import IndexMetadata
from .mla import PreparedHeadGate, _apply_bailing_mrope_interleave, bailing_inv_freq
from .state import DecoderMetadata

DSPARK_PAGE_SIZE = 64
DSPARK_SWA_WINDOW = 2048
# 33 * 64 = 2112 >= 2048 + 5 (covers full SWA-2048 history + 5-token proposal block).
DSPARK_PAGES_PER_ROW = (DSPARK_SWA_WINDOW + 5 + DSPARK_PAGE_SIZE - 1) // DSPARK_PAGE_SIZE


@triton.jit
def _write_dspark_latent_ring_kernel(
    KNope,
    KRope,
    Positions,
    Requests,
    Starts,
    Counts,
    StateRows,
    Ring,
    knope_stride,
    krope_stride,
    ring_row_stride,
    ring_pos_stride,
    WINDOW: tl.constexpr,
    MAX_SLOTS: tl.constexpr,
):
    """Write accepted target context latent records ``[512 + 64]`` BF16 into SWA-2048 ring."""
    tok = tl.program_id(0).to(tl.int64)
    pos = tl.load(Positions + tok).to(tl.int64)
    if pos < 0:
        return
    req = tl.load(Requests + tok).to(tl.int64)
    start = tl.load(Starts + req).to(tl.int64)
    cnt = tl.load(Counts + req).to(tl.int64)
    offset = pos - start
    min_offset = tl.maximum(cnt - WINDOW, 0)
    if (offset < min_offset) | (offset >= cnt):
        return
    slot = tl.load(StateRows + req).to(tl.int64)
    if (slot < 0) | (slot >= MAX_SLOTS):
        return
    ring_pos = pos % WINDOW
    dst = Ring + slot * ring_row_stride + ring_pos * ring_pos_stride
    c512 = tl.arange(0, 512)
    kn = tl.load(KNope + tok * knope_stride + c512)
    tl.store(dst + c512, kn)
    c64 = tl.arange(0, 64)
    kr = tl.load(KRope + tok * krope_stride + c64)
    tl.store(dst + 512 + c64, kr)


@triton.jit
def _stage_dspark_swa_pages_kernel(
    Ring,
    CurKNope,
    CurKRope,
    Starts,
    Lengths,
    StateRows,
    QStartLoc,
    LiveSeqs,
    StagedPages,
    LengthsOut,
    ring_row_stride,
    ring_pos_stride,
    cur_nope_stride,
    cur_rope_stride,
    page_stride,
    slot_stride,
    WINDOW: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_ROW: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    MAX_SLOTS: tl.constexpr,
):
    """Stage ``[committed SWA-2048 history, current 5-token block]`` into contiguous BF16 pages (1 CTA per 64-tok page)."""
    r = tl.program_id(0).to(tl.int64)
    page_in_row = tl.program_id(1).to(tl.int64)
    live_seqs = tl.load(LiveSeqs).to(tl.int64)
    if r >= live_seqs:
        if page_in_row == 0:
            tl.store(LengthsOut + r, tl.zeros((), dtype=tl.int32))
        return
    start = tl.load(Starts + r).to(tl.int64)
    length = tl.load(Lengths + r).to(tl.int64)
    prefix = tl.minimum(tl.maximum(start, 0), WINDOW)
    total = tl.where(length > 0, prefix + length, 0)
    if page_in_row == 0:
        tl.store(LengthsOut + r, total.to(tl.int32))
    page_base = page_in_row * PAGE_SIZE
    if page_base >= total:
        return
    state_row = tl.load(StateRows + r).to(tl.int64)
    safe_slot = tl.minimum(tl.maximum(state_row, 0), MAX_SLOTS - 1)
    q_start = tl.load(QStartLoc + r).to(tl.int64)
    dst_page = r * PAGES_PER_ROW + page_in_row
    dst_page_ptr = StagedPages + dst_page * page_stride
    ring_slot_ptr = Ring + safe_slot * ring_row_stride
    c512 = tl.arange(0, 512)
    c64 = tl.arange(0, 64)
    page_end = tl.minimum(page_base + PAGE_SIZE, total)
    count = (page_end - page_base).to(tl.int32)
    for pos_in_page in range(0, count):
        off = page_base + pos_in_page
        dst = dst_page_ptr + pos_in_page * slot_stride
        if off < prefix:
            ring_pos = (start - prefix + off) % WINDOW
            src = ring_slot_ptr + ring_pos * ring_pos_stride
            tl.store(dst + c512, tl.load(src + c512))
            tl.store(dst + 512 + c64, tl.load(src + 512 + c64))
        else:
            tok = tl.minimum(tl.maximum(q_start + (off - prefix), 0), MAX_TOKENS - 1)
            tl.store(dst + c512, tl.load(CurKNope + tok * cur_nope_stride + c512))
            tl.store(dst + 512 + c64, tl.load(CurKRope + tok * cur_rope_stride + c64))


@triton.jit
def _apply_copy_point_mass_probs_kernel(
    Probs,
    Drafts,
    CopyMask,
    prob_row_stride,
    prob_step_stride,
    draft_row_stride,
    draft_step_stride,
    V: tl.constexpr,
    DEPTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Rewrite copy-overridden draft probability rows to exact one-hot point masses at ``Drafts[row, step]``.

    Exits immediately (1 scalar load) for non-copy-overridden rows/steps so non-copy requests pay ~0 us.
    """
    block_v = tl.program_id(0).to(tl.int64)
    row_step = tl.program_id(1).to(tl.int64)
    row = row_step // DEPTH
    step = row_step % DEPTH
    mask_bits = tl.load(CopyMask + row).to(tl.int64)
    if ((mask_bits >> step) & 1) == 0:
        return
    tok = block_v * BLOCK_V + tl.arange(0, BLOCK_V)
    inside = tok < V
    copied_id = tl.load(Drafts + row * draft_row_stride + step * draft_step_stride).to(tl.int64)
    val = (tok == copied_id).to(tl.float32)
    tl.store(Probs + row * prob_row_stride + step * prob_step_stride + tok, val, mask=inside)


def apply_copy_point_mass_probabilities(
    probabilities: torch.Tensor,
    drafts: torch.Tensor,
    copy_offered_mask: torch.Tensor,
) -> None:
    """Convert copy-overridden ``probabilities[row, step]`` rows to one-hot point masses in-place.

    Required for non-VP ``PreparedStochasticVerification`` (FlashInfer ``ChainSpeculativeSampling``):
    if a greedy copy-overridden draft token ``c != t*`` disagrees with target ``t*`` while the
    superseded neural draft distribution placed probability 1.0 on ``t*``, ``relu(p - q)`` would
    vanish everywhere unless ``q`` is updated to ``one_hot(c)``.
    """
    if probabilities.ndim != 3 or drafts.ndim != 2 or copy_offered_mask.ndim != 1:
        raise ValueError("copy point-mass rewrite requires [B, D, V] probs, [B, D] drafts, and [B] mask")
    batch, depth, vocab = map(int, probabilities.shape)
    if tuple(drafts.shape) != (batch, depth) or int(copy_offered_mask.shape[0]) != batch:
        raise ValueError("copy point-mass operands have mismatched batch or draft depth")
    if depth <= 0:
        return
    if probabilities.is_cuda:
        mask_c = copy_offered_mask.to(device=probabilities.device, dtype=torch.int64).contiguous()
        torch.library.wrap_triton(_apply_copy_point_mass_probs_kernel)[
            (triton.cdiv(vocab, 1024), batch * depth)
        ](
            probabilities,
            drafts,
            mask_c,
            int(probabilities.stride(0)),
            int(probabilities.stride(1)),
            int(drafts.stride(0)),
            int(drafts.stride(1)),
            V=vocab,
            DEPTH=depth,
            BLOCK_V=1024,
            num_warps=4,
        )
    else:
        steps = torch.arange(depth, dtype=torch.int64, device=probabilities.device)[None, :]
        is_copy = ((copy_offered_mask.to(torch.int64)[:, None] >> steps) & 1) != 0
        vocab_ids = torch.arange(vocab, dtype=torch.int64, device=probabilities.device)[None, None, :]
        one_hot = (vocab_ids == drafts.to(torch.int64).clamp(0, vocab - 1)[:, :, None]).to(probabilities.dtype)
        probabilities.copy_(torch.where(is_copy[:, :, None], one_hot, probabilities))


class BailingCopyTargetRound(PreparedParallelDraftRound):
    """Non-VP target round preserving exact Leviathan greedy/point-mass copy verification."""

    def verify(
        self,
        proposal_valid=None,
        *,
        probabilities,
        proposal,
        token_limits=None,
        prepublished_raw_history=None,
        copy_offered_mask=None,
    ):
        if (
            copy_offered_mask is not None
            and probabilities is not None
            and not self.vocabulary_parallel
            and self.width > 1
        ):
            apply_copy_point_mass_probabilities(probabilities, proposal.drafts, copy_offered_mask)
        return super().verify(
            proposal_valid,
            probabilities=probabilities,
            proposal=proposal,
            token_limits=token_limits,
            prepublished_raw_history=prepublished_raw_history,
            copy_offered_mask=copy_offered_mask,
        )


def _positions_3d_for_decode(positions: torch.Tensor, requests: torch.Tensor, state_rows: torch.Tensor, mrope_delta: torch.Tensor) -> torch.Tensor:
    """Compute text-decode 3D MRoPE coordinates ``[3, tokens]`` from logical positions + per-slot delta."""
    req = requests.long().clamp(0, state_rows.numel() - 1)
    slots = state_rows[req].long().clamp(0, mrope_delta.shape[0] - 1)
    delta = mrope_delta[slots, 0]
    rot_pos = torch.where(positions >= 0, positions.to(torch.int64) + delta, -1)
    return rot_pos.unsqueeze(0).expand(3, -1).contiguous()


@dataclass(frozen=True)
class DSparkDraftOutput:
    """Outputs produced by one DSpark draft block step (kept for Wave 1 unit tests)."""

    hidden: torch.Tensor
    markov_hidden: torch.Tensor
    confidence_logits: torch.Tensor


class PreparedBailingDSpark:
    """Standalone helper for DSpark target-tap fusion and heads (CPU/unit-test friendly)."""

    def __init__(self, weights: BailingDSparkWeights, *, eps: float = 1e-6):
        self.weights = weights
        self.config: BailingDSparkConfig = weights.config
        self.eps = float(eps)

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return self.config.target_layer_ids

    @property
    def block_size(self) -> int:
        return self.config.block_size

    @property
    def mask_token_id(self) -> int:
        return self.config.mask_token_id

    def project_target_taps(self, tapped_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        if len(tapped_states) != len(self.config.target_layer_ids):
            raise ValueError(
                f"Ling-3.3-Flash DSpark expects {len(self.config.target_layer_ids)} target taps "
                f"{self.config.target_layer_ids}, got {len(tapped_states)}"
            )
        concat = torch.cat(tapped_states, dim=-1)
        projected = F.linear(concat, self.weights.target_proj)
        return F.rms_norm(projected, (projected.shape[-1],), self.weights.target_norm, self.eps)


class PreparedBailingDSparkContext:
    """Project accepted target taps ``[55, 63, 71]`` into all 3 draft SWA-2048 MLA latent rings."""

    def __init__(
        self,
        weights,
        auxiliary: torch.Tensor,
        metadata,
        pool,
        *,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        draft: BailingDSparkWeights = weights.dspark
        cfg = draft.config
        full_tokens, device = int(auxiliary.shape[0]), auxiliary.device
        # On single-sequence prefill chunks wider than SWA-2048 (e.g., prefill4096), only the trailing
        # 2,048 live tokens survive in the SWA ring; slice before target_proj/context_kv_proj (W2-P1-3).
        single_seq = hasattr(metadata, "state_slots") and int(metadata.state_slots.numel()) == 1
        self.full_tokens = full_tokens
        self.tail_slice = bool(full_tokens > DSPARK_SWA_WINDOW and single_seq)
        tokens = DSPARK_SWA_WINDOW if self.tail_slice else full_tokens
        self.tail_offsets = (
            persistent_copy(torch.arange(DSPARK_SWA_WINDOW, dtype=torch.int64, device=device))
            if self.tail_slice
            else None
        )
        self.pool = pool
        self.eps = cfg.eps
        self.mrope_section = cfg.mrope_section
        self.target_norm = draft.target_norm
        self.inv_freq = persistent_copy(bailing_inv_freq(rotary_dim=64, theta=cfg.rope_theta, device=device))

        examples = {} if examples is None else examples

        def ex(role: str, *shape: int, dtype=torch.bfloat16) -> torch.Tensor:
            return declaration_tensor(examples, "bailing33.dspark.context." + role, (tokens, *shape), dtype, device)

        projected = ex("projected", cfg.hidden_size)
        normalized = ex("normalized", cfg.hidden_size)
        latents = ex("latents", len(draft.layers) * 576)

        # Auto-dispatches QuantizedProjection when SM12x online MXFP8 weights are loaded, else BF16 GEMV.
        aux_example = auxiliary[:tokens] if self.tail_slice else auxiliary
        self.target_proj = prepare_projection(
            aux_example,
            draft.target_proj,
            projected,
            session=session,
            name=f"{name}.target_proj",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)
        self.context_kv_proj = prepare_projection(
            normalized,
            draft.context_kv_proj,
            latents,
            session=session,
            name=f"{name}.context_kv",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        self.kv_norms = tuple(layer.attention["kv_a_layernorm.weight"] for layer in draft.layers)
        self.rings = tuple(pool.draft_latent(idx) for idx in range(len(draft.layers)))

        self.mrope_plan = None
        if device.type == "cuda":
            from b12x.attention.mla_mrope import plan_bailing_mrope_interleave

            # Bind strided [tokens, 1, 64] view matching latents_all[:, idx, 512:576] (zero .contiguous() clone).
            k_in = latents.view(tokens, len(draft.layers), 576)[:, 0, 512:576].unsqueeze(1)
            k_out = torch.empty((tokens, 1, 64), dtype=torch.bfloat16, device=device)
            q_out = torch.empty((tokens, 1, 64), dtype=torch.bfloat16, device=device)
            pos3d = torch.zeros((3, tokens), dtype=torch.int64, device=device)
            self.mrope_plan = plan_bailing_mrope_interleave(
                k_in,
                k_in,
                pos3d,
                self.inv_freq,
                mrope_section=self.mrope_section,
                q_out=q_out,
                k_out=k_out,
            )
            args = (k_in, q_out, k_in, k_out, pos3d, self.inv_freq)
            declare(
                session,
                (
                    self.mrope_plan.request(
                        name=f"{name}.mrope",
                        prepare_call=lambda st: PreparedCall(run=lambda: st.run(*args)),
                    ),
                ),
            )

    def functional(self):
        return self

    def __call__(
        self,
        auxiliary: torch.Tensor,
        counts: torch.Tensor,
        metadata,
        *,
        positions_3d: torch.Tensor | None = None,
    ) -> None:
        device = auxiliary.device
        mrope = _apply_bailing_mrope_interleave()
        if positions_3d is None:
            positions_3d = _positions_3d_for_decode(
                metadata.positions,
                metadata.requests,
                metadata.state_rows,
                self.pool.mrope_position_delta,
            )
        starts = metadata.starts
        state_rows = metadata.state_rows
        requests = metadata.requests
        positions = metadata.positions

        if self.tail_slice:
            base = (counts[0].to(torch.int64) - DSPARK_SWA_WINDOW).clamp_min(0)
            idx = (base + self.tail_offsets).clamp(0, self.full_tokens - 1)
            auxiliary = auxiliary.index_select(0, idx)
            positions = positions.index_select(0, idx)
            requests = requests.index_select(0, idx)
            positions_3d = positions_3d.index_select(1, idx)

        tokens = int(auxiliary.shape[0])
        projected = self.target_proj(auxiliary)
        context = torch.empty_like(projected)
        rms_norm(projected, self.target_norm, context, self.eps, round_before_weight=True)

        latents_all = self.context_kv_proj(context).view(tokens, len(self.rings), 576)
        for idx, (kv_norm, ring) in enumerate(zip(self.kv_norms, self.rings, strict=True)):
            latent = latents_all[:, idx]
            k_nope = torch.empty((tokens, 512), dtype=torch.bfloat16, device=device)
            rms_norm(latent[:, :512], kv_norm, k_nope, self.eps, round_before_weight=True)
            k_in = latent[:, 512:].unsqueeze(1)
            q_tmp = torch.empty((tokens, 1, 64), dtype=torch.bfloat16, device=device)
            k_out = torch.empty((tokens, 1, 64), dtype=torch.bfloat16, device=device)
            _, k_pe_3d = mrope(
                k_in,
                k_in,
                positions_3d,
                self.inv_freq,
                mrope_section=self.mrope_section,
                q_out=q_tmp,
                k_out=k_out,
                plan=self.mrope_plan,
            )
            k_pe = k_pe_3d.squeeze(1)
            torch.library.wrap_triton(_write_dspark_latent_ring_kernel)[(tokens,)](
                k_nope,
                k_pe,
                positions,
                requests,
                starts,
                counts,
                state_rows,
                ring,
                int(k_nope.stride(0)),
                int(k_pe.stride(0)),
                int(ring.stride(0)),
                int(ring.stride(1)),
                WINDOW=DSPARK_SWA_WINDOW,
                MAX_SLOTS=int(ring.shape[0]),
                num_warps=4,
            )

    def scratch_tensors(self):
        return ()


@dataclass(frozen=True)
class DraftScratch:
    embedding: torch.Tensor
    hidden: torch.Tensor
    normed: torch.Tensor
    qkvg: torch.Tensor
    q_a: torch.Tensor
    q_norm: torch.Tensor
    kv_a: torch.Tensor
    k_nope: torch.Tensor
    query: torch.Tensor
    absorbed_query: torch.Tensor
    attended: torch.Tensor
    expanded: torch.Tensor
    head_gates: torch.Tensor
    attn_partial: torch.Tensor
    attn_output: torch.Tensor
    router_logits: torch.Tensor
    router: RouterScratch
    shared: MLPScratch
    routed: torch.Tensor
    mlp_output: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor
    staged_pages: torch.Tensor
    staged_lengths: torch.Tensor
    pages_table: torch.Tensor
    block: int = 5

    @classmethod
    def allocate(cls, config, shard, tokens: int, block: int, device) -> DraftScratch:
        d = config.draft
        heads = d.num_attention_heads // shard.world_size
        rows = max(1, tokens // block)
        local_inter = d.moe_intermediate_size // shard.world_size

        def buf(*shape, dtype=torch.bfloat16) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        pages_table = persistent_copy(
            torch.arange(rows * DSPARK_PAGES_PER_ROW, dtype=torch.int32, device=device).view(rows, DSPARK_PAGES_PER_ROW)
        )
        qkvg = buf(tokens, d.q_lora_rank + 576 + heads)
        return cls(
            embedding=buf(tokens, 4096),
            hidden=buf(tokens, 4096),
            normed=buf(tokens, 4096),
            qkvg=qkvg,
            q_a=buf(tokens, d.q_lora_rank),
            q_norm=buf(tokens, d.q_lora_rank),
            kv_a=buf(tokens, 576),
            k_nope=buf(tokens, 512),
            query=buf(tokens, heads, 192),
            absorbed_query=buf(tokens, heads, 576),
            attended=buf(tokens, heads, 512),
            expanded=buf(tokens, heads, 128),
            head_gates=buf(tokens, heads),
            attn_partial=buf(tokens, 4096),
            attn_output=buf(tokens, 4096),
            router_logits=buf(tokens, d.num_experts, dtype=torch.float32),
            router=RouterScratch.allocate(tokens, device, experts=d.num_experts, top_k=d.num_experts_per_tok),
            shared=MLPScratch.allocate(tokens, 4096, local_inter, device),
            routed=buf(tokens, 4096),
            mlp_output=buf(tokens, 4096),
            local_logits=buf(tokens, VOCABULARY // shard.world_size),
            logits=buf(tokens, VOCABULARY),
            staged_pages=buf(rows * DSPARK_PAGES_PER_ROW, DSPARK_PAGE_SIZE, 576),
            staged_lengths=buf(rows, dtype=torch.int32),
            pages_table=pages_table,
            block=block,
        )

    def rows(self, tokens: int, samples: int) -> DraftScratch:
        if samples != tokens or not 0 < tokens <= self.hidden.shape[0]:
            raise ValueError("Ling-3.3-Flash DSpark scratch rows out of bounds")
        rows = max(1, tokens // self.block)
        return DraftScratch(
            embedding=self.embedding[:tokens],
            hidden=self.hidden[:tokens],
            normed=self.normed[:tokens],
            qkvg=self.qkvg[:tokens],
            q_a=self.q_a[:tokens],
            q_norm=self.q_norm[:tokens],
            kv_a=self.kv_a[:tokens],
            k_nope=self.k_nope[:tokens],
            query=self.query[:tokens],
            absorbed_query=self.absorbed_query[:tokens],
            attended=self.attended[:tokens],
            expanded=self.expanded[:tokens],
            head_gates=self.head_gates[:tokens],
            attn_partial=self.attn_partial[:tokens],
            attn_output=self.attn_output[:tokens],
            router_logits=self.router_logits[:tokens],
            router=self.router.rows(tokens),
            shared=self.shared.rows(tokens),
            routed=self.routed[:tokens],
            mlp_output=self.mlp_output[:tokens],
            local_logits=self.local_logits[:tokens],
            logits=self.logits[:tokens],
            staged_pages=self.staged_pages[: rows * DSPARK_PAGES_PER_ROW],
            staged_lengths=self.staged_lengths[:rows],
            pages_table=self.pages_table[:rows],
            block=self.block,
        )


class PreparedDraftSwaMLA:
    """Non-causal SWA-2048 dense MLA draft attention over ``[history_2048, block_5]``."""

    def __init__(
        self,
        index: int,
        cfg: BailingDSparkConfig,
        attn_weights: dict[str, object],
        scratch: DraftScratch,
        metadata,
        pool,
        *,
        session,
        name: str,
        workspace,
    ):
        tokens = int(scratch.query.shape[0])
        heads = int(scratch.query.shape[1])
        rows = int(metadata.starts.numel())
        device = scratch.query.device
        self.cfg = cfg
        self.heads = heads
        self.rows = rows
        self.tokens = tokens
        self.eps = cfg.eps
        self.mrope_section = cfg.mrope_section
        self.ring = pool.draft_latent(index)
        self.pages_table = scratch.pages_table
        self.staged_shape = tuple(scratch.staged_pages.shape)
        self.inv_freq = persistent_copy(bailing_inv_freq(rotary_dim=64, theta=cfg.rope_theta, device=device))
        self.q_norm_weight = attn_weights["q_a_layernorm.weight"]
        self.kv_norm_weight = attn_weights["kv_a_layernorm.weight"]

        self.qkvg_proj = UnquantizedProjection(
            scratch.normed,
            attn_weights["qkvg_proj"],
            scratch.qkvg,
            session=session,
            name=f"{name}.qkvg_proj",
        ).functional(session=session)
        self.q_b_proj = prepare_projection(
            scratch.q_norm,
            attn_weights["q_b_proj"],
            scratch.query.view(tokens, heads * 192),
            session=session,
            name=f"{name}.q_b_proj",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)
        self.dense = prepare_projection(
            scratch.expanded.view(tokens, heads * 128),
            attn_weights["dense"],
            scratch.attn_partial,
            session=session,
            name=f"{name}.dense",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        self.query_absorption = BatchedUnquantizedProjection(
            scratch.query[:, :, :128].transpose(0, 1),
            attn_weights["w_kc"],
            scratch.absorbed_query[:, :, :512].transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        ).functional(session=session)
        self.value_expansion = BatchedUnquantizedProjection(
            scratch.attended.transpose(0, 1),
            attn_weights["w_vc"],
            scratch.expanded.transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.expand_value",
        ).functional(session=session)
        self.head_gate = PreparedHeadGate(
            scratch.expanded,
            scratch.head_gates,
            session=session,
            name=f"{name}.head_gate",
        ).functional(session=session)

        caps = dense_mla.Caps(
            device=device,
            mode="verify",
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            page_size=DSPARK_PAGE_SIZE,
            use_cuda_graph=True,
            causal=False,
            window_size=None,
            num_q_heads=heads,
            max_total_q=tokens,
            max_batch=rows,
            max_cache_tokens=DSPARK_PAGES_PER_ROW * DSPARK_PAGE_SIZE,
            max_page_table_width=DSPARK_PAGES_PER_ROW,
            num_cache_pages=rows * DSPARK_PAGES_PER_ROW,
        )
        self.attention = PreparedDenseMLA(
            scratch.absorbed_query,
            scratch.staged_pages,
            scratch.attended,
            scratch.pages_table,
            scratch.staged_lengths,
            metadata.query_start_loc,
            caps=caps,
            scale=cfg.mla_softmax_scale,
            session=session,
            name=f"{name}.dense_mla",
            workspace=workspace,
            # Zero padded tail rows on multi-row batches so varlen dense_mla never exposes recycled NaNs (W2-P0-2).
            zero_output=(rows > 1),
        ).functional(session=session, cache=None)

        self.mrope_plan = None
        if device.type == "cuda":
            from b12x.attention.mla_mrope import plan_bailing_mrope_interleave

            q_rot = scratch.query[:, :, 128:]
            q_out = scratch.absorbed_query[:, :, 512:]
            k_in = scratch.qkvg[:, self.cfg.q_lora_rank + 512 : self.cfg.q_lora_rank + 576].unsqueeze(1)
            k_out = torch.empty((tokens, 1, 64), dtype=torch.bfloat16, device=device)
            pos3d = torch.zeros((3, tokens), dtype=torch.int64, device=device)
            self.mrope_plan = plan_bailing_mrope_interleave(
                q_rot,
                k_in,
                pos3d,
                self.inv_freq,
                mrope_section=self.mrope_section,
                q_out=q_out,
                k_out=k_out,
            )
            args = (q_rot, q_out, k_in, k_out, pos3d, self.inv_freq)
            declare(
                session,
                (
                    self.mrope_plan.request(
                        name=f"{name}.mrope",
                        prepare_call=lambda st: PreparedCall(run=lambda: st.run(*args)),
                    ),
                ),
            )

    def __call__(self, normed: torch.Tensor, metadata, positions_3d: torch.Tensor) -> torch.Tensor:
        tokens = int(normed.shape[0])
        device = normed.device
        h = self.heads
        mrope = _apply_bailing_mrope_interleave()

        qkvg = self.qkvg_proj(normed)
        q_a = qkvg[:, : self.cfg.q_lora_rank]
        kv_a = qkvg[:, self.cfg.q_lora_rank : self.cfg.q_lora_rank + 576]
        gates = qkvg[:, self.cfg.q_lora_rank + 576 :].contiguous()
        q_norm = torch.empty((tokens, self.cfg.q_lora_rank), dtype=qkvg.dtype, device=device)
        rms_norm(q_a, self.q_norm_weight, q_norm, self.eps, round_before_weight=True)
        query = self.q_b_proj(q_norm).view(tokens, h, 192)

        k_nope = torch.empty((tokens, 512), dtype=torch.bfloat16, device=device)
        rms_norm(kv_a[:, :512], self.kv_norm_weight, k_nope, self.eps, round_before_weight=True)

        absorbed = torch.empty((tokens, h, 576), dtype=torch.bfloat16, device=device)
        k_out = torch.empty((tokens, 1, 64), dtype=torch.bfloat16, device=device)
        _, k_pe_3d = mrope(
            query[:, :, 128:],
            kv_a[:, 512:].unsqueeze(1),
            positions_3d,
            self.inv_freq,
            mrope_section=self.mrope_section,
            q_out=absorbed[:, :, 512:],
            k_out=k_out,
            plan=self.mrope_plan,
        )
        k_pe = k_pe_3d.squeeze(1)
        self.query_absorption(query[:, :, :128].transpose(0, 1), output=absorbed[:, :, :512].transpose(0, 1))

        staged_pages = torch.empty(self.staged_shape, dtype=torch.bfloat16, device=device)
        staged_lengths = torch.empty((self.rows,), dtype=torch.int32, device=device)
        torch.library.wrap_triton(_stage_dspark_swa_pages_kernel)[
            (self.rows, DSPARK_PAGES_PER_ROW)
        ](
            self.ring,
            k_nope,
            k_pe,
            metadata.starts,
            metadata.lengths,
            metadata.state_rows,
            metadata.query_start_loc,
            metadata.live_counts[1:],
            staged_pages,
            staged_lengths,
            int(self.ring.stride(0)),
            int(self.ring.stride(1)),
            int(k_nope.stride(0)),
            int(k_pe.stride(0)),
            int(staged_pages.stride(0)),
            int(staged_pages.stride(1)),
            WINDOW=DSPARK_SWA_WINDOW,
            PAGE_SIZE=DSPARK_PAGE_SIZE,
            PAGES_PER_ROW=DSPARK_PAGES_PER_ROW,
            MAX_TOKENS=tokens,
            MAX_SLOTS=int(self.ring.shape[0]),
            num_warps=4,
        )

        attended = self.attention(
            absorbed,
            page_table=self.pages_table,
            lengths=staged_lengths,
            starts=metadata.query_start_loc,
            cache=staged_pages,
        )
        expanded = torch.empty((tokens, h, 128), dtype=torch.bfloat16, device=device)
        self.value_expansion(attended.transpose(0, 1), output=expanded.transpose(0, 1))
        gated = self.head_gate(expanded, gates)
        return self.dense(gated.view(tokens, h * 128))


class PreparedDraftMoE:
    """128E top-4 MXFP8 draft MoE (n_group=8, topk_group=4, sigmoid + expert_bias) + 1 shared expert."""

    def __init__(
        self,
        cfg: BailingDSparkConfig,
        layer_weights: DSparkLayerWeights,
        scratch: DraftScratch,
        num_valid_tokens: torch.Tensor,
        *,
        session,
        name: str,
        workspace,
    ):
        self.router_projection = UnquantizedProjection(
            scratch.normed,
            layer_weights.router,
            scratch.router_logits,
            session=session,
            name=f"{name}.router",
        )
        self.routing = PreparedRouter(
            scratch.router_logits,
            scratch.router,
            session=session,
            name=f"{name}.route_topk",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=cfg.routed_scaling_factor,
            correction_bias=layer_weights.correction,
            num_valid_tokens=num_valid_tokens,
            num_groups=cfg.n_group,
            topk_group=cfg.topk_group,
        )
        self.shared = PreparedMLP(
            scratch.normed,
            layer_weights.shared,
            scratch.shared.gate_up,
            scratch.shared.intermediate,
            scratch.shared.output,
            session=session,
            name=f"{name}.shared",
            workspace=workspace,
        )
        self.experts = PreparedRoutedExperts(
            scratch.normed,
            layer_weights.experts,
            scratch.router.ids,
            scratch.router.weights,
            scratch.routed,
            session=session,
            name=f"{name}.experts",
            workspace=workspace,
            router_plan=self.routing.plan,
            router=self.routing,
            skip_zero_scatter=False,
        )
        self.concurrent_shared = None
        if scratch.normed.shape[0] <= 256 and getattr(workspace, "overlap", False):
            self.concurrent_shared = ConcurrentSharedExpert(
                self.shared,
                parallel_plans=(self.routing.plan, self.experts.plan),
                session=session,
                workspace=workspace,
                defer_launch=scratch.normed.shape[0] == 1,
            )
        self.router_projection.functional(session=session)
        self.routing.functional(session=session)
        self.shared.functional(session=session)
        self.experts.functional(session=session)
        if self.concurrent_shared is not None:
            self.concurrent_shared.functional(session=session)

    def __call__(
        self,
        normed: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        *,
        combine_output: bool = True,
    ):
        logits = self.router_projection(normed)
        pending = (
            None
            if self.concurrent_shared is None
            else self.concurrent_shared.start(normed, anchors=(logits,))
        )
        if getattr(self.experts, "integrated_routing", False):
            routes = self.experts.route(logits, num_valid_tokens=num_valid_tokens)
            routed = self.experts(
                normed,
                routes.ids,
                routes.weights,
                router_logits=logits,
                selected_logits=routes.selected_logits,
                num_valid_tokens=num_valid_tokens,
            )
        else:
            routes = self.routing(logits, num_valid_tokens=num_valid_tokens)
            routed = self.experts(normed, routes.ids, routes.weights, num_valid_tokens=num_valid_tokens)
        if combine_output and pending is None and getattr(self.shared, "supports_residual", False):
            return self.shared(normed, residual=routed)
        shared = self.shared(normed) if pending is None else self.concurrent_shared.finish(pending, routed)
        if not combine_output:
            return routed, shared
        return torch.add(routed, shared)


class PreparedDSparkLayer:
    def __init__(
        self,
        index: int,
        cfg: BailingDSparkConfig,
        layer_weights: DSparkLayerWeights,
        scratch: DraftScratch,
        metadata,
        pool,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
    ):
        self.eps = cfg.eps
        self.in_norm = layer_weights.input_layernorm
        self.post_norm = layer_weights.post_attention_layernorm
        self.attention = PreparedDraftSwaMLA(
            index,
            cfg,
            layer_weights.attention,
            scratch,
            metadata,
            pool,
            session=session,
            name=f"{name}.mla",
            workspace=workspace,
        )
        self.attn_reduce = PreparedAllReduce(
            scratch.attn_partial,
            scratch.attn_output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.attn_reduce",
        ).functional(session=session)
        self.mlp = PreparedDraftMoE(
            cfg,
            layer_weights,
            scratch,
            metadata.live_counts[:1],
            session=session,
            name=f"{name}.moe",
            workspace=workspace,
        )
        use_moe_addend = (
            self.mlp.concurrent_shared is not None
            or not getattr(self.mlp.shared, "supports_residual", False)
        )
        self.mlp_reduce = PreparedAllReduce(
            scratch.routed,
            scratch.mlp_output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.mlp_reduce",
            has_addend=use_moe_addend,
        ).functional(session=session)

    def forward_with_normed(
        self,
        hidden: torch.Tensor,
        normed: torch.Tensor,
        metadata,
        positions_3d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_partial = self.attention(normed, metadata, positions_3d)
        attn_out = self.attn_reduce(attn_partial)
        hidden_after_attn = torch.empty_like(hidden)
        normed_mlp = torch.empty_like(hidden)
        fused_add_rms_norm(
            attn_out,
            hidden,
            self.post_norm,
            hidden_after_attn,
            normed_mlp,
            self.eps,
            round_before_weight=True,
        )
        if getattr(self.mlp_reduce, "fused_addend", False):
            routed, shared = self.mlp(normed_mlp, metadata.live_counts[:1], combine_output=False)
            mlp_out = self.mlp_reduce(routed, addend=shared)
        else:
            mlp_partial = self.mlp(normed_mlp, metadata.live_counts[:1])
            mlp_out = self.mlp_reduce(mlp_partial)
        return hidden_after_attn, mlp_out

    def __call__(self, hidden: torch.Tensor, metadata, positions_3d: torch.Tensor) -> torch.Tensor:
        normed = torch.empty_like(hidden)
        rms_norm(hidden, self.in_norm, normed, self.eps, round_before_weight=True)
        hidden_after_attn, mlp_out = self.forward_with_normed(hidden, normed, metadata, positions_3d)
        return hidden_after_attn + mlp_out


class PreparedBailingDSparkDraft:
    """3-layer SWA-2048 MLA + 128E MoE DSpark proposal forward consumed by PreparedParallelDraftRound."""

    def __init__(
        self,
        weights,
        scratch: DraftScratch,
        metadata,
        pool,
        *,
        block: int,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        vocabulary_parallel: bool = False,
        logit_slice: tuple[int, int] | None = None,
        backbone: PreparedBailingDSparkDraft | None = None,
        **kwargs,
    ):
        del kwargs, vocabulary_parallel
        draft: BailingDSparkWeights = weights.dspark
        cfg = draft.config
        rows = int(metadata.starts.numel())
        self.weights = weights
        self.pool = pool
        self.block = int(block)
        self.eps = cfg.eps
        self.norm_weight = draft.norm
        self.head_hidden_shape = (rows, self.block, cfg.hidden_size)

        if logit_slice is not None:
            if (
                not isinstance(logit_slice, tuple)
                or len(logit_slice) != 2
                or type(logit_slice[0]) is not int
                or type(logit_slice[1]) is not int
            ):
                raise ValueError("DSpark draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not (0 <= start < stop <= self.block):
                raise ValueError(
                    f"DSpark draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {self.block}"
                )
            head_rows = rows * (stop - start)
            self.logit_slice: tuple[int, int] | None = (start, stop)
            self.logit_pre_sliced = True
            self.head_hidden_pre_sliced = True
            head_scratch_in = scratch.hidden[:head_rows]
            head_local_out = scratch.local_logits[:head_rows]
            head_out = scratch.logits[:head_rows]
        else:
            self.logit_slice = None
            self.logit_pre_sliced = False
            self.head_hidden_pre_sliced = False
            head_scratch_in = scratch.hidden
            head_local_out = scratch.local_logits
            head_out = scratch.logits

        self.logit_shape = tuple(head_out.shape)
        self.logit_dtype = head_out.dtype
        self.local_logit_shape = tuple(head_local_out.shape)
        self.local_logit_dtype = head_local_out.dtype

        if backbone is not None:
            if (
                not isinstance(backbone, PreparedBailingDSparkDraft)
                or backbone.weights is not weights
                or backbone.head_hidden_shape != self.head_hidden_shape
                or backbone.block != self.block
            ):
                raise ValueError("DSpark draft backbone geometry must match caller scratch and weights")
            self.embedding = backbone.embedding
            self.layers = backbone.layers
        else:
            self.embedding = PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.embedding,
                num_rows=metadata.live_counts[:1],
                session=session,
                name=f"{name}.embed",
            ).functional(session=session, dynamic_inputs=True)
            self.layers = tuple(
                PreparedDSparkLayer(
                    idx,
                    cfg,
                    layer_w,
                    scratch,
                    metadata,
                    pool,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.layer{idx}",
                    workspace=workspace,
                )
                for idx, layer_w in enumerate(draft.layers)
            )
        self.head = PreparedVocabularyProjection(
            head_scratch_in,
            weights.head,
            head_local_out,
            head_out,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.lm_head",
            workspace=workspace,
        ).functional(session=session)

    def release_outputs(self) -> None:
        return None

    def __call__(self, metadata):
        hidden = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        positions_3d = _positions_3d_for_decode(
            metadata.positions,
            metadata.requests,
            metadata.state_rows,
            self.pool.mrope_position_delta,
        )
        normed_in = torch.empty_like(hidden)
        rms_norm(hidden, self.layers[0].in_norm, normed_in, self.eps, round_before_weight=True)
        num_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            hidden_after_attn, mlp_out = layer.forward_with_normed(hidden, normed_in, metadata, positions_3d)
            if idx + 1 < num_layers:
                hidden = torch.empty_like(hidden_after_attn)
                normed_in = torch.empty_like(hidden_after_attn)
                fused_add_rms_norm(
                    mlp_out,
                    hidden_after_attn,
                    self.layers[idx + 1].in_norm,
                    hidden,
                    normed_in,
                    self.eps,
                    round_before_weight=True,
                )
            else:
                hidden = hidden_after_attn + mlp_out
        # Unpack left-compacted batch rows back into (rows * block, hidden) via metadata.sample_indices
        # so sparse partial batches (e.g. active=[False, True, ...]) never mix lanes or read padding (W2-P0-1).
        unpacked = hidden.index_select(0, metadata.sample_indices)
        rows = int(metadata.starts.numel())
        if self.logit_slice is not None:
            start, stop = self.logit_slice
            depth = stop - start
            if start == 0 and stop == self.block:
                pre_norm_hidden = unpacked
            else:
                pre_norm_hidden = (
                    unpacked.view(rows, self.block, -1)[:, start:stop, :]
                    .reshape(rows * depth, -1)
                    .contiguous()
                )
        else:
            pre_norm_hidden = unpacked
            depth = self.block
        normed = torch.empty_like(pre_norm_hidden)
        rms_norm(pre_norm_hidden, self.norm_weight, normed, self.eps, round_before_weight=True)
        logits = self.head(normed)
        return logits, None, {"head_hidden": pre_norm_hidden.view(rows, depth, -1)}


class PreparedBailingDSparkMarkov:
    """Replicated rank-256 Markov transition head (row-scaled E4M3 on SM12x, BF16 fallback; zero RoCE)."""

    def __init__(self, weights, tokens: torch.Tensor, *, runtime=None, coordinator=None, session, name: str, examples=None):
        del runtime, coordinator
        draft: BailingDSparkWeights = weights.dspark
        cfg = draft.config
        rows, device = tokens.numel(), tokens.device
        examples = {} if examples is None else examples
        emb = declaration_tensor(examples, "bailing33.dspark.markov.emb", (rows, cfg.markov_rank), torch.bfloat16, device)
        logits = declaration_tensor(examples, "bailing33.dspark.markov.logits", (rows, cfg.vocab_size), torch.float32, device)
        self.embed = PreparedEmbedding(
            draft.markov_embedding,
            tokens,
            emb,
            session=session,
            name=f"{name}.embed",
        ).functional(session=session, dynamic_inputs=True)
        if isinstance(draft.markov_head, RowScaledFP8MarkovWeight):
            self.projection = PreparedRowScaledFP8MarkovProjection(
                emb,
                draft.markov_head,
                logits,
                session=session,
                name=f"{name}.head",
            ).functional(session=session)
        else:
            self.projection = UnquantizedProjection(
                emb,
                draft.markov_head,
                logits,
                session=session,
                name=f"{name}.head",
            ).functional(session=session)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.projection(self.embed(token_ids=tokens))


class PreparedBailingSpecTarget:
    """Adapts ``PreparedBailingDecoder`` to ``PreparedParallelDraftRound`` with KDA replay + target taps ``[55, 63, 71]``."""

    def __init__(
        self,
        weights,
        _tables,
        scratch: DecoderScratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        max_cache_pages: int | None = None,
        kda_records: KDARecords | None = None,
        compact_logits: bool = False,
        **kwargs,
    ):
        del _tables, kwargs
        self.weights = weights
        self.pool = pool
        self.mode = mode
        tokens = int(metadata.positions.numel())
        sequences = int(metadata.starts.numel())
        blocks = int(metadata.page_table.shape[1])
        device = metadata.positions.device
        self.tokens = tokens
        self.sequences = sequences
        self.blocks = blocks
        self.verification_columns = 8 if mode == "verify" else 1
        self.tap_layers = weights.dspark.config.target_layer_ids
        self.compact_logits = bool(compact_logits)
        self.scratch = scratch.rows(tokens, "decode", sample_rows=tokens) if self.compact_logits else scratch

        dec_meta = DecoderMetadata.allocate(
            tokens,
            sequences,
            blocks,
            device,
            samples=tokens if self.compact_logits else int(metadata.sample_indices.numel()),
            verification_columns=self.verification_columns,
        )
        self.decoder = PreparedBailingDecoder(
            weights,
            self.scratch,
            pool.decoder,
            dec_meta,
            mode="decode",
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name,
            workspace=workspace,
            max_cache_pages=max_cache_pages,
            sample=True,
            tap_layers=self.tap_layers,
            kda_records=kda_records if mode == "verify" else None,
            compact_logits=self.compact_logits,
        ).functional(session=session)
        self.auxiliary = self.decoder.auxiliary
        self.compact_head = False

        self.replay = None
        if mode == "verify" and kda_records is not None:
            indices = kda_records.layers
            states = [pool.decoder.layers[i].recurrent[: kda_records.corrections.shape[1]] for i in indices]
            self.record_layers = indices
            self.record_shapes = (tuple(kda_records.corrections.shape), tuple(kda_records.keys_and_gates.shape))
            self.record_constants = (kda_records.A_log, kda_records.dt_bias)
            first_kda = self.decoder.layers[indices[0]].attention
            self.replay = PreparedKDAReplay(
                pool.backing,
                states,
                kda_records,
                first_kda.recurrent_plan,
                session=session,
            ).functional()
            regions = [pool.layout.region(f"layer{i}.convolution") for i in indices]
            self.convolution_offsets = persistent_copy(
                torch.tensor([r.offset // 2 for r in regions], dtype=torch.int64, device=device)
            )
            self.convolution_shape = regions[0].shape

    def rebind_pages(self) -> None:
        self.decoder.rebind_pages()

    def release_outputs(self) -> None:
        self.scratch = self.auxiliary = None

    def commit(self, counts: torch.Tensor, verification, metadata) -> None:
        records, delta = verification
        self.replay(counts, records, delta)
        channels, columns = self.convolution_shape
        torch.library.wrap_triton(_commit_convolution)[
            (self.convolution_offsets.numel(), counts.numel(), triton.cdiv(channels, 128))
        ](
            self.pool.backing.view(torch.bfloat16),
            self.convolution_offsets,
            metadata.state_rows,
            counts,
            self.pool.layout.row_bytes // 2,
            channels,
            columns,
            128,
        )

    def __call__(self, metadata):
        m = metadata
        device = m.token_ids.device
        active = m.lengths > 0
        delta = DeltaMetadata.allocate(self.sequences, device, verification_columns=self.verification_columns)
        delta.query_start_loc.copy_(m.query_start_loc)
        delta.convolution_slots.copy_(torch.where(active, m.state_rows, -1))
        delta.fresh.copy_(m.starts == 0)
        delta.state_indices[:, 0].copy_(m.state_rows)
        delta.initial_state_indices.copy_(torch.where(m.starts > 0, m.state_rows, 0))
        delta.final_state_indices.copy_(m.state_rows)
        delta.num_tokens.copy_(m.live_counts[:1])
        delta.num_seqs.copy_(m.live_counts[1:])

        positions = m.positions.to(torch.int64)
        requests = m.requests.to(torch.int32)
        req_i64 = requests.long().clamp(0, self.sequences - 1)
        page_idx = (positions.clamp_min(0) // 256).clamp(0, self.blocks - 1)
        phys_page = m.page_table[req_i64, page_idx].to(torch.int64)
        valid_tok = (positions >= 0) & (phys_page >= 0)
        token_slots = torch.where(valid_tok, phys_page * 256 + positions.remainder(256), -1)
        positions_3d = _positions_3d_for_decode(
            positions,
            requests,
            m.state_rows,
            self.pool.mrope_position_delta,
        )
        indexed = IndexMetadata(
            positions=positions,
            positions_3d=positions_3d,
            token_slots=token_slots,
            requests=requests,
            state_slots=torch.where(active, m.state_rows.to(torch.int64), -1),
            query_start_loc=m.query_start_loc,
            block_table=m.page_table,
        )
        dec_meta = DecoderMetadata(
            token_ids=m.token_ids,
            sample_indices=m.sample_indices,
            recurrent=delta,
            indexed=indexed,
        )
        records = None
        if self.replay is not None:
            records = KDARecords(
                self.record_layers,
                torch.zeros(self.record_shapes[0], dtype=torch.float32, device=device),
                torch.zeros(self.record_shapes[1], dtype=torch.bfloat16, device=device),
                *self.record_constants,
            )
        normed_last, logits, tapped = self.decoder(dec_meta, kda_records=records)
        auxiliary = torch.cat(tapped, dim=-1)
        return normed_last, logits, auxiliary, (records, delta)


@dataclass(frozen=True)
class DraftForwards:
    decoder: object
    context: object
    draft: object
    markov: object = None


class _SpecScratchAdapter:
    """Adapts ``DecoderScratch.rows(tokens, mode, sample_rows=...)`` to ``PreparedParallelDraftRound``'s 2-arg call."""

    def __init__(self, scratch: DecoderScratch):
        self._scratch = scratch

    def rows(self, tokens: int, samples: int) -> DecoderScratch:
        return self._scratch.rows(tokens, "decode", sample_rows=samples)


class SpeculativePreparation:
    """Shared Ling-3.3-Flash DSpark preparation state consumed by ``PreparedParallelDraftRound``."""

    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch: DecoderScratch,
        *,
        completion,
        frame,
        sequence,
        session,
        workspace,
        collectives: dict,
        draft_tokens: int,
        max_cache_pages: int | None = None,
        page_tokens: int = 256,
        examples=None,
        copy_inputs=None,
    ):
        d = weights.dspark.config
        if not 0 <= draft_tokens <= d.block_size:
            raise ValueError(f"Ling-3.3-Flash DSpark permits 0..{d.block_size} proposals per block, got {draft_tokens}")
        self.weights = weights
        self.tables = None
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.copy_inputs = copy_inputs
        self.scratch = _SpecScratchAdapter(scratch)
        self.page_tokens = page_tokens
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.session = session
        self.workspace = workspace
        self.collectives = dict(collectives)
        self.vocabulary_parallel_sampling = False
        self.markov_runtime = None
        self.block_proposal_broadcast = True
        self.block_size = max(1, draft_tokens)
        self.logit_offset = 0

        device = pool.backing.device
        kda_layers = {
            i: weights.layers[i].attention
            for i, layer_w in enumerate(weights.layers)
            if layer_w.kind == "linear_attention"
        }
        heads = weights.config.num_attention_heads // weights.shard.world_size
        self.kda_records = KDARecords.allocate(kda_layers, requests.capacity + 1, heads, device)

        self.forwards = DraftForwards(
            decoder=partial(
                PreparedBailingSpecTarget,
                max_cache_pages=max_cache_pages,
                kda_records=self.kda_records,
            ),
            context=partial(PreparedBailingDSparkContext, examples=examples),
            draft=partial(PreparedBailingDSparkDraft, block=self.block_size),
            markov=partial(PreparedBailingDSparkMarkov, examples=examples),
        )
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.generation, self.offset = (
            persistent_zeros(requests.generation.shape, requests.generation.dtype, device)
            for _ in range(2)
        )
        self.draft_scratch = DraftScratch.allocate(
            weights.config,
            weights.shard,
            requests.capacity * self.block_size,
            self.block_size,
            device,
        )

    def release_examples(self) -> None:
        self.scratch = self.draft_scratch = self.kda_records = None
