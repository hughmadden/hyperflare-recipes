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
from b12x.preparation import PreparedCall, plan_from_handle
from flashinfer.triton.norm import fused_add_rms_norm, rms_norm

from hyperflare_recipes.components.collectives import PreparedAllReduce, order_barrier
from hyperflare_recipes.components.dense_mla import PreparedDenseMLA
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.kda_speculation import KDARecords, PreparedKDAReplay
from hyperflare_recipes.components.linear import (
    BatchedUnquantizedProjection,
    QuantizedProjection,
    UnquantizedProjection,
    ensure_persistent_flags,
    pack_persistent_flags,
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
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from .contract import VOCABULARY
from .decoder import DecoderScratch, PreparedBailingDecoder
from .dspark_config import BailingDSparkConfig
from .dspark_weights import BailingDSparkWeights, DSparkLayerWeights
from .indexer import IndexMetadata
from .mla import PreparedHeadGate, _apply_bailing_mrope_interleave, bailing_inv_freq
from .pool import DSPARK_FP8_PAGE_BYTES
from .state import DecoderMetadata

DSPARK_PAGE_SIZE = 64
DSPARK_SWA_WINDOW = 2048
DSPARK_RING_PAGES = DSPARK_SWA_WINDOW // DSPARK_PAGE_SIZE
DSPARK_TAIL_PAGES = 2
# 32 ring pages (2048 tok) + 2 tail pages (up to 63 partial-page + 5 block tokens <= 68 <= 128).
DSPARK_PAGES_PER_ROW = DSPARK_RING_PAGES + DSPARK_TAIL_PAGES


def _projection_out_features(weight) -> int:
    return int(weight.shape[0]) if isinstance(weight, torch.Tensor) else int(weight.out_features)


@triton.jit
def _bailing_dspark_kv_commit_3l_kernel(
    Latents,
    KvNormWeights,
    InvFreq,
    Positions,
    Positions3D,
    Requests,
    Starts,
    Counts,
    StateRows,
    MemoryCapacity,
    Ring0,
    Ring1,
    Ring2,
    latents_stride,
    pos3d_stride0,
    pos3d_stride1,
    ring_row_stride,
    ring_pos_stride,
    EPS: tl.constexpr,
    WINDOW: tl.constexpr,
    HW_SECTION: tl.constexpr,
    STORE_FP8: tl.constexpr,
):
    """Fused 3-layer DSpark KV commit: early-exit rejected tokens + RMSNorm(512) + 3D MRoPE(64) + FP8/BF16 ring write."""
    tok = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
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
    max_slots = tl.load(MemoryCapacity).to(tl.int64)
    if (slot < 0) | (slot >= max_slots):
        return

    src = Latents + tok * latents_stride + layer * 576
    c512 = tl.arange(0, 512)
    x = tl.load(src + c512).to(tl.float32)
    w = tl.load(KvNormWeights + layer * 512 + c512).to(tl.float32)
    rms = tl.rsqrt(tl.sum(x * x, axis=0) / 512.0 + EPS)
    # Match flashinfer.triton.norm.rms_norm(..., round_before_weight=True) bit-for-bit.
    normed_bf16 = (x * rms).to(tl.bfloat16).to(tl.float32)
    nope_bf16 = (w * normed_bf16).to(tl.bfloat16)

    # Match b12x.attention.mla_mrope._bailing_mrope_interleave_kernel bit-for-bit.
    p = tl.arange(0, 32)
    pos_t = tl.load(Positions3D + tok * pos3d_stride1).to(tl.float32)
    pos_h = tl.load(Positions3D + pos3d_stride0 + tok * pos3d_stride1).to(tl.float32)
    pos_w = tl.load(Positions3D + 2 * pos3d_stride0 + tok * pos3d_stride1).to(tl.float32)
    is_hw = p < HW_SECTION
    is_h = is_hw & ((p & 1) == 0)
    pos_p = tl.where(is_hw, tl.where(is_h, pos_h, pos_w), pos_t)
    freq = tl.load(InvFreq + p).to(tl.float32)
    angle = pos_p * freq
    c = tl.cos(angle).to(tl.bfloat16).to(tl.float32)
    s = tl.sin(angle).to(tl.bfloat16).to(tl.float32)
    d64 = tl.arange(0, 64)
    vec = tl.load(src + 512 + d64)
    x_even, x_odd = tl.split(tl.reshape(vec, (32, 2)))
    xe = x_even.to(tl.float32)
    xo = x_odd.to(tl.float32)
    t_ec = (xe * c).to(tl.bfloat16).to(tl.float32)
    t_os = (xo * s).to(tl.bfloat16).to(tl.float32)
    t_oc = (xo * c).to(tl.bfloat16).to(tl.float32)
    t_es = (xe * s).to(tl.bfloat16).to(tl.float32)
    o_even = (t_ec - t_os).to(tl.bfloat16)
    o_odd = (t_oc + t_es).to(tl.bfloat16)
    rope_bf16 = tl.reshape(tl.join(o_even, o_odd), (64,))

    ring_pos = pos % WINDOW
    ring_ptr = tl.where(layer == 0, Ring0, tl.where(layer == 1, Ring1, Ring2))
    dst = ring_ptr + slot * ring_row_stride + ring_pos * ring_pos_stride
    if STORE_FP8:
        nope_q = tl.minimum(tl.maximum(nope_bf16.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv).to(
            tl.uint8, bitcast=True
        )
        rope_q = tl.minimum(tl.maximum(rope_bf16.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv).to(
            tl.uint8, bitcast=True
        )
        tl.store(dst + c512, nope_q)
        tl.store(dst + 512 + d64, rope_q)
    else:
        tl.store(dst + c512, nope_bf16)
        tl.store(dst + 512 + d64, rope_bf16)


def bailing_dspark_kv_commit_3l_reference(
    latents: torch.Tensor,
    kv_norm_weights: torch.Tensor,
    inv_freq: torch.Tensor,
    positions: torch.Tensor,
    positions_3d: torch.Tensor,
    requests: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    state_rows: torch.Tensor,
    memory_capacity: torch.Tensor,
    rings: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    eps: float = 1e-6,
    window: int = DSPARK_SWA_WINDOW,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
) -> None:
    """CPU/reference implementation of ``_bailing_dspark_kv_commit_3l_kernel``."""
    tokens = int(latents.shape[0])
    max_slots = int(memory_capacity[0].item())
    hw_section = int(mrope_section[1]) + int(mrope_section[2])
    p = torch.arange(32, dtype=torch.int64, device=latents.device)
    axis = torch.where(p < hw_section, torch.where((p & 1) == 0, 1, 2), 0)
    lat_3l = latents.view(tokens, 3, 576)

    for tok in range(tokens):
        pos = int(positions[tok].item())
        if pos < 0:
            continue
        req = int(requests[tok].item())
        start = int(starts[req].item())
        cnt = int(counts[req].item())
        offset = pos - start
        min_offset = max(cnt - window, 0)
        if offset < min_offset or offset >= cnt:
            continue
        slot = int(state_rows[req].item())
        if slot < 0 or slot >= max_slots:
            continue
        pos_sel = positions_3d[axis, tok].to(torch.float32)
        angles = pos_sel * inv_freq.to(torch.float32)
        c = torch.cos(angles).to(torch.bfloat16).to(torch.float32)
        s = torch.sin(angles).to(torch.bfloat16).to(torch.float32)
        ring_pos = pos % window
        for layer in range(3):
            row = lat_3l[tok, layer]
            x = row[:512].to(torch.float32)
            w = kv_norm_weights[layer].to(torch.float32)
            rms = torch.rsqrt((x * x).mean() + eps)
            nope_bf16 = (w * (x * rms).to(torch.bfloat16).to(torch.float32)).to(torch.bfloat16)

            rope_pairs = row[512:].view(32, 2).to(torch.float32)
            xe, xo = rope_pairs[:, 0], rope_pairs[:, 1]
            t_ec = (xe * c).to(torch.bfloat16).to(torch.float32)
            t_os = (xo * s).to(torch.bfloat16).to(torch.float32)
            t_oc = (xo * c).to(torch.bfloat16).to(torch.float32)
            t_es = (xe * s).to(torch.bfloat16).to(torch.float32)
            o_even = (t_ec - t_os).to(torch.bfloat16)
            o_odd = (t_oc + t_es).to(torch.bfloat16)
            rope_bf16 = torch.stack((o_even, o_odd), dim=-1).reshape(64)

            ring = rings[layer]
            if ring.dtype == torch.float8_e4m3fn:
                ring[slot, ring_pos, :512].copy_(nope_bf16.to(torch.float32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                ring[slot, ring_pos, 512:].copy_(rope_bf16.to(torch.float32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            else:
                ring[slot, ring_pos, :512].copy_(nope_bf16)
                ring[slot, ring_pos, 512:].copy_(rope_bf16)


@triton.jit
def _stage_dspark_swa_tail_kernel(
    CacheU8,
    CurKNope,
    CurKRope,
    Starts,
    Lengths,
    StateRows,
    QStartLoc,
    LiveSeqs,
    MemoryCapacity,
    PageTableOut,
    LengthsOut,
    cur_nope_stride,
    cur_rope_stride,
    pt_row_stride,
    SLOT_STRIDE_PAGES: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    WINDOW: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_ROW: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    """Zero-copy permutation-invariant SWA-2048 ring paging into FP8 ``draft{idx}.tail`` (1 CTA per seq)."""
    r = tl.program_id(0).to(tl.int64)
    pt_row = PageTableOut + r * pt_row_stride
    p_all = tl.arange(0, 64)
    tl.store(pt_row + p_all, tl.zeros((64,), dtype=tl.int32), mask=p_all < PAGES_PER_ROW)
    live_seqs = tl.load(LiveSeqs).to(tl.int64)
    if r >= live_seqs:
        tl.store(LengthsOut + r, tl.zeros((), dtype=tl.int32))
        return
    length = tl.load(Lengths + r).to(tl.int64)
    if length <= 0:
        tl.store(LengthsOut + r, tl.zeros((), dtype=tl.int32))
        return
    start = tl.maximum(tl.load(Starts + r).to(tl.int64), 0)
    state_row = tl.load(StateRows + r).to(tl.int64)
    max_slots = tl.maximum(tl.load(MemoryCapacity).to(tl.int64), 1)
    safe_slot = tl.minimum(tl.maximum(state_row, 0), max_slots - 1)
    ring_base = safe_slot * SLOT_STRIDE_PAGES
    q_start = tl.load(QStartLoc + r).to(tl.int64)
    c512 = tl.arange(0, 512)
    c64 = tl.arange(0, 64)
    tail_ptr = CacheU8 + (ring_base + 32) * PAGE_BYTES
    p32 = tl.arange(0, 32)
    count = length.to(tl.int32)
    if start >= WINDOW:
        # Full SWA-2048 steady state: ZERO history copy! Point pages 0..31 directly at the ring.
        tl.store(pt_row + p32, (ring_base + p32).to(tl.int32))
        tl.store(pt_row + 32, (ring_base + 32).to(tl.int32))
        for i in range(0, count):
            tok = tl.minimum(tl.maximum(q_start + i, 0), MAX_TOKENS - 1)
            kn = tl.load(CurKNope + tok * cur_nope_stride + c512).to(tl.float32)
            kr = tl.load(CurKRope + tok * cur_rope_stride + c64).to(tl.float32)
            kn_q = tl.minimum(tl.maximum(kn, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            kr_q = tl.minimum(tl.maximum(kr, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            dst = tail_ptr + i * 576
            tl.store(dst + c512, kn_q)
            tl.store(dst + 512 + c64, kr_q)
        tl.store(LengthsOut + r, (WINDOW + length).to(tl.int32))
    else:
        # Short prefix (< 2048): reuse full_pages ring pages zero-copy, stage only rem (< 64) + length into tail.
        full_pages = start // PAGE_SIZE
        rem = start - full_pages * PAGE_SIZE
        tl.store(pt_row + p32, (ring_base + p32).to(tl.int32), mask=p32 < full_pages)
        tl.store(pt_row + full_pages, (ring_base + 32).to(tl.int32))
        if rem + length > PAGE_SIZE:
            tl.store(pt_row + full_pages + 1, (ring_base + 33).to(tl.int32))
        src_partial_ptr = CacheU8 + (ring_base + full_pages) * PAGE_BYTES
        rem_i32 = rem.to(tl.int32)
        for j in range(0, rem_i32):
            off = j * 576
            tl.store(tail_ptr + off + c512, tl.load(src_partial_ptr + off + c512))
            tl.store(tail_ptr + off + 512 + c64, tl.load(src_partial_ptr + off + 512 + c64))
        for i in range(0, count):
            tok = tl.minimum(tl.maximum(q_start + i, 0), MAX_TOKENS - 1)
            kn = tl.load(CurKNope + tok * cur_nope_stride + c512).to(tl.float32)
            kr = tl.load(CurKRope + tok * cur_rope_stride + c64).to(tl.float32)
            kn_q = tl.minimum(tl.maximum(kn, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            kr_q = tl.minimum(tl.maximum(kr, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            dst = tail_ptr + (rem + i) * 576
            tl.store(dst + c512, kn_q)
            tl.store(dst + 512 + c64, kr_q)
        tl.store(LengthsOut + r, (start + length).to(tl.int32))


def stage_dspark_swa_tail_reference(
    cache_fp8: torch.Tensor,
    cur_k_nope: torch.Tensor,
    cur_k_rope: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    state_rows: torch.Tensor,
    q_start_loc: torch.Tensor,
    live_seqs: torch.Tensor,
    memory_capacity: torch.Tensor,
    page_table_out: torch.Tensor,
    lengths_out: torch.Tensor,
    *,
    slot_stride_pages: int,
    window: int = DSPARK_SWA_WINDOW,
    page_size: int = DSPARK_PAGE_SIZE,
) -> None:
    """CPU/reference implementation of ``_stage_dspark_swa_tail_kernel``."""
    rows = int(starts.numel())
    max_tokens = int(cur_k_nope.shape[0])
    max_slots = max(int(memory_capacity[0].item()), 1)
    live = int(live_seqs[0].item())
    page_table_out.zero_()
    for r in range(rows):
        if r >= live:
            lengths_out[r] = 0
            continue
        length = int(lengths[r].item())
        if length <= 0:
            lengths_out[r] = 0
            continue
        start = max(int(starts[r].item()), 0)
        safe_slot = min(max(int(state_rows[r].item()), 0), max_slots - 1)
        ring_base = safe_slot * slot_stride_pages
        q_start = int(q_start_loc[r].item())
        if start >= window:
            for p in range(32):
                page_table_out[r, p] = ring_base + p
            page_table_out[r, 32] = ring_base + 32
            for i in range(length):
                tok = min(max(q_start + i, 0), max_tokens - 1)
                kn = cur_k_nope[tok].to(torch.float32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                kr = cur_k_rope[tok].to(torch.float32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                cache_fp8[ring_base + 32, i, :512].copy_(kn)
                cache_fp8[ring_base + 32, i, 512:].copy_(kr)
            lengths_out[r] = window + length
        else:
            full_pages = start // page_size
            rem = start - full_pages * page_size
            for p in range(full_pages):
                page_table_out[r, p] = ring_base + p
            page_table_out[r, full_pages] = ring_base + 32
            if rem + length > page_size:
                page_table_out[r, full_pages + 1] = ring_base + 33
            for j in range(rem):
                cache_fp8[ring_base + 32, j].copy_(cache_fp8[ring_base + full_pages, j])
            for i in range(length):
                tok = min(max(q_start + i, 0), max_tokens - 1)
                kn = cur_k_nope[tok].to(torch.float32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                kr = cur_k_rope[tok].to(torch.float32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                dst_idx = rem + i
                dst_page = ring_base + 32 + (dst_idx // page_size)
                dst_slot = dst_idx % page_size
                cache_fp8[dst_page, dst_slot, :512].copy_(kn)
                cache_fp8[dst_page, dst_slot, 512:].copy_(kr)
            lengths_out[r] = start + length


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


_SCALE_KINDS = ("none", "multiplier", "reciprocal")


def _run_explicit_quant_proj(
    source: torch.Tensor,
    weight_vals: torch.Tensor,
    weight_scales: torch.Tensor,
    gain: torch.Tensor | None,
    act_scale: torch.Tensor | None,
    scale_kind: int,
    gemm_plan_handle: int,
    quant_plan_handle: int,
    output: torch.Tensor,
    workspace: torch.Tensor,
    bases: list[torch.Tensor],
    flags: torch.Tensor | None,
) -> None:
    """Execute a prepared MXFP8/blockscaled projection using only explicit traced tensors/handles (W3-P0-1)."""
    if quant_plan_handle >= 0:
        from b12x import gemm
        from b12x.quantization import mxfp8

        mxfp8.quantize_dense_rows(source, *bases, plan=plan_from_handle(quant_plan_handle))
        gemm.mxfp8_mm_bases(
            bases[0],
            bases[2],
            weight_vals,
            weight_scales,
            output,
            workspace,
            plan=plan_from_handle(gemm_plan_handle),
        )
        return
    from hyperflare_recipes.components.sm103_projection import packed_out_workspace

    extra = {} if flags is None else {"flags": flags}
    packed_out_workspace(
        source,
        weight_vals,
        weight_scales,
        gain,
        act_scale,
        output,
        workspace,
        _SCALE_KINDS[scale_kind],
        None,
        gemm_plan_handle,
        "any",
        **extra,
    )


@torch.library.custom_op(
    "flare::start_bailing_dspark_context",
    mutates_args=("projected", "context", "latents", "target_ws", "kv_ws", "target_bases", "kv_bases", "flags"),
)
def _start_bailing_dspark_context(
    auxiliary: torch.Tensor,
    target_w: torch.Tensor,
    target_s: torch.Tensor,
    target_gain: torch.Tensor | None,
    target_act_scale: torch.Tensor | None,
    target_scale_kind: int,
    target_plan: int,
    target_quant_plan: int,
    target_norm: torch.Tensor,
    eps: float,
    kv_w: torch.Tensor,
    kv_s: torch.Tensor,
    kv_gain: torch.Tensor | None,
    kv_act_scale: torch.Tensor | None,
    kv_scale_kind: int,
    kv_plan: int,
    kv_quant_plan: int,
    projected: torch.Tensor,
    context: torch.Tensor,
    latents: torch.Tensor,
    target_ws: torch.Tensor,
    kv_ws: torch.Tensor,
    target_bases: list[torch.Tensor],
    kv_bases: list[torch.Tensor],
    flags: list[torch.Tensor],
    flag_indices: list[int],
    stream: int,
) -> None:
    """Overlap target_proj -> target_norm -> context_kv_proj on auxiliary_stream with explicit traced tensors."""
    t_flags = None if (not flag_indices or flag_indices[0] < 0) else flags[flag_indices[0]]
    k_flags = None if (len(flag_indices) < 2 or flag_indices[1] < 0) else flags[flag_indices[1]]

    def _body() -> None:
        _run_explicit_quant_proj(
            auxiliary,
            target_w,
            target_s,
            target_gain,
            target_act_scale,
            target_scale_kind,
            target_plan,
            target_quant_plan,
            projected,
            target_ws,
            target_bases,
            t_flags,
        )
        rms_norm(projected, target_norm, context, eps, round_before_weight=True)
        _run_explicit_quant_proj(
            context,
            kv_w,
            kv_s,
            kv_gain,
            kv_act_scale,
            kv_scale_kind,
            kv_plan,
            kv_quant_plan,
            latents,
            kv_ws,
            kv_bases,
            k_flags,
        )

    if auxiliary.is_cuda and stream != 0:
        aux = torch.cuda.ExternalStream(stream, device=auxiliary.device)
        aux.wait_stream(torch.cuda.current_stream(auxiliary.device))
        with torch.cuda.stream(aux):
            _body()
    else:
        _body()


@_start_bailing_dspark_context.register_fake
def _fake_start_bailing_dspark_context(
    auxiliary,
    target_w,
    target_s,
    target_gain,
    target_act_scale,
    target_scale_kind,
    target_plan,
    target_quant_plan,
    target_norm,
    eps,
    kv_w,
    kv_s,
    kv_gain,
    kv_act_scale,
    kv_scale_kind,
    kv_plan,
    kv_quant_plan,
    projected,
    context,
    latents,
    target_ws,
    kv_ws,
    target_bases,
    kv_bases,
    flags,
    flag_indices,
    stream,
):
    pass


@torch.library.custom_op(
    "flare::join_bailing_dspark_context",
    mutates_args=("projected", "context", "latents", "target_ws", "kv_ws", "target_bases", "kv_bases"),
)
def _join_bailing_dspark_context(
    counts: torch.Tensor,
    order_dep: torch.Tensor,
    auxiliary: torch.Tensor,
    projected: torch.Tensor,
    context: torch.Tensor,
    latents: torch.Tensor,
    target_ws: torch.Tensor,
    kv_ws: torch.Tensor,
    target_bases: list[torch.Tensor],
    kv_bases: list[torch.Tensor],
    stream: int,
) -> None:
    """Join auxiliary_stream after sampling + 63L KDA replay before fused 3-layer FP8 ring commit."""
    if latents.is_cuda and stream != 0:
        torch.cuda.current_stream(latents.device).wait_stream(
            torch.cuda.ExternalStream(stream, device=latents.device)
        )


@_join_bailing_dspark_context.register_fake
def _fake_join_bailing_dspark_context(
    counts, order_dep, auxiliary, projected, context, latents, target_ws, kv_ws, target_bases, kv_bases, stream
):
    pass


class PreparedBailingDSparkContext:
    """Project accepted target taps ``[55, 63, 71]`` into all 3 draft SWA-2048 MLA latent rings.

    Uses zero collectives (all weights replicated) so ``target_proj -> target_norm -> context_kv_proj``
    overlaps cleanly on ``workspace.auxiliary_stream`` with target sampling and 63-layer KDA replay,
    followed by a single fused 3-layer Norm + centered 3D MRoPE + FP8 ring write kernel on the main stream.
    """

    side_task = None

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
        self.eps = float(cfg.eps)
        self.mrope_section = tuple(cfg.mrope_section)
        self.hw_section = int(self.mrope_section[1]) + int(self.mrope_section[2])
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

        kv_norms = [layer.attention["kv_a_layernorm.weight"] for layer in draft.layers]
        for w in kv_norms:
            record_numeric_tensor(w)
        self.kv_norm_weights = persistent_copy(torch.stack(kv_norms, dim=0).contiguous())
        record_numeric_tensor(self.kv_norm_weights)
        self.rings = tuple(pool.draft_latent(idx) for idx in range(len(draft.layers)))
        self.store_fp8 = all(r.dtype == torch.float8_e4m3fn for r in self.rings)

        self.stream = (
            workspace.auxiliary_stream
            if isinstance(workspace, ScratchArena) and getattr(workspace, "overlap", False)
            else None
        )
        self.stream_handle = None if self.stream is None else self.stream.cuda_stream
        self._overlap_supported = bool(
            not self.tail_slice
            and device.type == "cuda"
            and self.stream_handle is not None
            and len(self.rings) == 3
            and isinstance(self.target_proj, QuantizedProjection)
            and isinstance(self.context_kv_proj, QuantizedProjection)
            and not getattr(self.target_proj, "sm103", False)
            and not getattr(self.context_kv_proj, "sm103", False)
        )
        self._target_weights = None
        self._target_gain = None
        self._target_act_scale = None
        self._target_scale_kind = 0
        self._kv_weights = None
        self._kv_gain = None
        self._kv_act_scale = None
        self._kv_scale_kind = 0
        self._context_flag_tensors: list[torch.Tensor] = []
        self._context_flag_indices: list[int] = [-1, -1]
        self._plans: tuple[int, int, int, int] = (-1, -1, -1, -1)
        if self._overlap_supported:
            from b12x.gemm.blockscaled import weight_parts as _weight_parts

            def _extract_parts(proj: QuantizedProjection):
                if proj.parts is not None and proj.quantizer_plan is not None:
                    w_vals, w_scales = proj.parts[0], proj.parts[1]
                    gain = None
                    is_fp4 = False
                else:
                    w_vals, w_scales, gain, is_fp4 = _weight_parts(proj.weight)
                if w_scales.dtype == torch.float8_e8m0fnu:
                    w_scales = w_scales.view(torch.uint8)
                act_scale = getattr(proj, "activation_scale", None)
                kind_name = (
                    proj.weight.global_scale_kind
                    if is_fp4
                    else (
                        getattr(proj.weight, "global_scale_kind", "multiplier")
                        if gain is not None
                        else "none"
                    )
                )
                return (w_vals, w_scales), gain, act_scale, _SCALE_KINDS.index(kind_name)

            (
                self._target_weights,
                self._target_gain,
                self._target_act_scale,
                self._target_scale_kind,
            ) = _extract_parts(self.target_proj)
            (
                self._kv_weights,
                self._kv_gain,
                self._kv_act_scale,
                self._kv_scale_kind,
            ) = _extract_parts(self.context_kv_proj)
            register_finalizer(session, self._finalize_overlap)

    def _finalize_overlap(self) -> None:
        t_flags = ensure_persistent_flags(self.target_proj)
        k_flags = ensure_persistent_flags(self.context_kv_proj)
        flag_tensors, flag_indices = pack_persistent_flags((t_flags, k_flags))
        self._context_flag_tensors = list(flag_tensors)
        self._context_flag_indices = list(flag_indices)
        t_quant = -1 if self.target_proj.quantizer_plan is None else self.target_proj.quantizer_plan.handle
        k_quant = -1 if self.context_kv_proj.quantizer_plan is None else self.context_kv_proj.quantizer_plan.handle
        self._plans = (
            self.target_proj.plan.handle,
            t_quant,
            self.context_kv_proj.plan.handle,
            k_quant,
        )

    def functional(self):
        return self

    def can_overlap_with(self, *other_runtimes) -> bool:
        """True when side-stream context preparation can overlap (zero collectives -> never conflicts)."""
        del other_runtimes
        return self._overlap_supported

    @staticmethod
    def _allocate_projection(proj, device) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        if isinstance(proj, QuantizedProjection):
            out, ws, bases = proj.allocate(device)
            safe_bases = [
                b.view(torch.uint8) if b.dtype == torch.float8_e8m0fnu else b
                for b in (bases or ())
            ]
            return out, ws, safe_bases
        out = proj.allocate(device)
        return out, torch.empty((1,), dtype=torch.uint8, device=device), []

    def start_prepare(self, auxiliary: torch.Tensor, metadata, *, anchors=()):
        """Launch ``target_proj -> target_norm -> context_kv_proj`` asynchronously on ``auxiliary_stream``."""
        if not self._overlap_supported:
            raise RuntimeError("overlapped Ling-3.3-Flash DSpark context preparation is not enabled")
        del metadata
        device = auxiliary.device
        projected, target_ws, target_bases = self._allocate_projection(self.target_proj, device)
        context = torch.empty_like(projected)
        latents, kv_ws, kv_bases = self._allocate_projection(self.context_kv_proj, device)
        t_plan, t_quant, k_plan, k_quant = self._plans
        _start_bailing_dspark_context(
            auxiliary,
            self._target_weights[0],
            self._target_weights[1],
            self._target_gain,
            self._target_act_scale,
            self._target_scale_kind,
            t_plan,
            t_quant,
            self.target_norm,
            self.eps,
            self._kv_weights[0],
            self._kv_weights[1],
            self._kv_gain,
            self._kv_act_scale,
            self._kv_scale_kind,
            k_plan,
            k_quant,
            projected,
            context,
            latents,
            target_ws,
            kv_ws,
            target_bases,
            kv_bases,
            self._context_flag_tensors,
            self._context_flag_indices,
            self.stream_handle,
        )
        for anchor in anchors:
            order_barrier(anchor, [latents])
        return auxiliary, projected, context, latents, target_ws, kv_ws, target_bases, kv_bases

    def _commit_latents_3l(
        self,
        latents: torch.Tensor,
        counts: torch.Tensor,
        metadata,
        *,
        positions: torch.Tensor | None = None,
        requests: torch.Tensor | None = None,
        positions_3d: torch.Tensor | None = None,
    ) -> None:
        pos = metadata.positions if positions is None else positions
        reqs = metadata.requests if requests is None else requests
        if positions_3d is None:
            positions_3d = _positions_3d_for_decode(
                pos,
                reqs,
                metadata.state_rows,
                self.pool.mrope_position_delta,
            )
        tokens = int(latents.shape[0])
        if latents.is_cuda:
            r0, r1, r2 = (
                (r.view(torch.uint8) for r in self.rings) if self.store_fp8 else self.rings
            )
            torch.library.wrap_triton(_bailing_dspark_kv_commit_3l_kernel)[(tokens, 3)](
                latents,
                self.kv_norm_weights,
                self.inv_freq,
                pos,
                positions_3d,
                reqs,
                metadata.starts,
                counts,
                metadata.state_rows,
                self.pool.memory_capacity,
                r0,
                r1,
                r2,
                int(latents.stride(0)),
                int(positions_3d.stride(0)),
                int(positions_3d.stride(1)),
                int(r0.stride(0)),
                int(r0.stride(1)),
                EPS=self.eps,
                WINDOW=DSPARK_SWA_WINDOW,
                HW_SECTION=self.hw_section,
                STORE_FP8=self.store_fp8,
                num_warps=4,
            )
        else:
            bailing_dspark_kv_commit_3l_reference(
                latents,
                self.kv_norm_weights,
                self.inv_freq,
                pos,
                positions_3d,
                reqs,
                metadata.starts,
                counts,
                metadata.state_rows,
                self.pool.memory_capacity,
                self.rings,
                eps=self.eps,
                window=DSPARK_SWA_WINDOW,
                mrope_section=self.mrope_section,
            )

    def commit_prepared(self, state, counts: torch.Tensor, metadata) -> None:
        """Join ``auxiliary_stream`` and commit accepted tokens into all 3 FP8 draft SWA rings in 1 kernel."""
        if not self._overlap_supported:
            raise RuntimeError("overlapped Ling-3.3-Flash DSpark context preparation is not enabled")
        auxiliary, projected, context, latents, target_ws, kv_ws, target_bases, kv_bases = state
        _join_bailing_dspark_context(
            counts,
            self.pool.last_hidden,
            auxiliary,
            projected,
            context,
            latents,
            target_ws,
            kv_ws,
            target_bases,
            kv_bases,
            self.stream_handle,
        )
        self._commit_latents_3l(latents, counts, metadata)

    def __call__(
        self,
        auxiliary: torch.Tensor,
        counts: torch.Tensor,
        metadata,
        *,
        positions_3d: torch.Tensor | None = None,
    ) -> None:
        if positions_3d is None:
            positions_3d = _positions_3d_for_decode(
                metadata.positions,
                metadata.requests,
                metadata.state_rows,
                self.pool.mrope_position_delta,
            )
        requests = metadata.requests
        positions = metadata.positions

        if self.tail_slice:
            base = (counts[0].to(torch.int64) - DSPARK_SWA_WINDOW).clamp_min(0)
            idx = (base + self.tail_offsets).clamp(0, self.full_tokens - 1)
            auxiliary = auxiliary.index_select(0, idx)
            positions = positions.index_select(0, idx)
            requests = requests.index_select(0, idx)
            positions_3d = positions_3d.index_select(1, idx)

        projected = self.target_proj(auxiliary)
        context = torch.empty_like(projected)
        rms_norm(projected, self.target_norm, context, self.eps, round_before_weight=True)
        latents = self.context_kv_proj(context)
        self._commit_latents_3l(
            latents,
            counts,
            metadata,
            positions=positions,
            requests=requests,
            positions_3d=positions_3d,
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
    staged_lengths: torch.Tensor
    pages_table: torch.Tensor
    block: int = 5

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        tokens: int,
        block: int,
        device,
        *,
        qkvg_width: int | None = None,
    ) -> DraftScratch:
        d = config.draft
        heads = d.num_attention_heads // shard.world_size
        rows = max(1, tokens // block)
        local_inter = d.moe_intermediate_size // shard.world_size

        def buf(*shape, dtype=torch.bfloat16) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        unpadded_qkvg = d.q_lora_rank + 576 + heads
        width = unpadded_qkvg if qkvg_width is None else int(qkvg_width)
        if width < unpadded_qkvg:
            raise ValueError(f"DSpark qkvg_width {width} must be at least {unpadded_qkvg}")
        pages_table = torch.zeros((rows, DSPARK_PAGES_PER_ROW), dtype=torch.int32, device=device)
        qkvg = buf(tokens, width)
        # Zero-copy strided head_gates view matching PreparedHeadGate explicit row-stride contract.
        head_gates = qkvg[:, d.q_lora_rank + 576 : d.q_lora_rank + 576 + heads]
        return cls(
            embedding=buf(tokens, 4096),
            hidden=buf(tokens, 4096),
            normed=buf(tokens, 4096),
            qkvg=qkvg,
            q_a=qkvg[:, : d.q_lora_rank],
            q_norm=buf(tokens, d.q_lora_rank),
            kv_a=qkvg[:, d.q_lora_rank : d.q_lora_rank + 576],
            k_nope=buf(tokens, 512),
            query=buf(tokens, heads, 192),
            absorbed_query=buf(tokens, heads, 576),
            attended=buf(tokens, heads, 512),
            expanded=buf(tokens, heads, 128),
            head_gates=head_gates,
            attn_partial=buf(tokens, 4096),
            attn_output=buf(tokens, 4096),
            router_logits=buf(tokens, d.num_experts, dtype=torch.float32),
            router=RouterScratch.allocate(tokens, device, experts=d.num_experts, top_k=d.num_experts_per_tok),
            shared=MLPScratch.allocate(tokens, 4096, local_inter, device),
            routed=buf(tokens, 4096),
            mlp_output=buf(tokens, 4096),
            local_logits=buf(tokens, VOCABULARY // shard.world_size),
            logits=buf(tokens, VOCABULARY),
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
            staged_lengths=self.staged_lengths[:rows],
            pages_table=self.pages_table[:rows],
            block=self.block,
        )


class PreparedDraftSwaMLA:
    """Zero-copy non-causal SWA-2048 FP8 dense MLA draft attention over ``[ring_2048, tail_128]``."""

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
        self.unpadded_qkvg_width = cfg.q_lora_rank + 576 + heads
        self.pool = pool
        self.cache_view, self.slot_stride_pages = pool.draft_latent_page_view(index)
        self.inv_freq = persistent_copy(bailing_inv_freq(rotary_dim=64, theta=cfg.rope_theta, device=device))
        self.q_norm_weight = attn_weights["q_a_layernorm.weight"]
        self.kv_norm_weight = attn_weights["kv_a_layernorm.weight"]

        self.qkvg_proj = prepare_projection(
            scratch.normed,
            attn_weights["qkvg_proj"],
            scratch.qkvg,
            session=session,
            name=f"{name}.qkvg_proj",
            workspace=workspace,
            activation_mode="auto",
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

        row_bytes = pool.layout.row_bytes
        max_slots = (
            int(torch.cuda.mem_get_info(device)[1] // row_bytes)
            if device.type == "cuda"
            else max(int(pool.backing.shape[0]), 64)
        )
        num_cache_pages = max(int(self.cache_view.shape[0]), max_slots * self.slot_stride_pages)
        caps = dense_mla.Caps(
            device=device,
            mode="verify",
            q_dtype=torch.bfloat16,
            kv_dtype=torch.float8_e4m3fn,
            page_size=DSPARK_PAGE_SIZE,
            use_cuda_graph=True,
            causal=False,
            window_size=None,
            num_q_heads=heads,
            max_total_q=tokens,
            max_batch=rows,
            max_cache_tokens=DSPARK_SWA_WINDOW + DSPARK_PAGE_SIZE,
            max_page_table_width=DSPARK_PAGES_PER_ROW,
            num_cache_pages=num_cache_pages,
        )
        self.attention = PreparedDenseMLA(
            scratch.absorbed_query,
            self.cache_view,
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
        ).functional(session=session)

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
        qkvg_valid = qkvg[:, : self.unpadded_qkvg_width]
        q_a = qkvg_valid[:, : self.cfg.q_lora_rank]
        kv_a = qkvg_valid[:, self.cfg.q_lora_rank : self.cfg.q_lora_rank + 576]
        # Zero-copy strided view matching PreparedHeadGate's explicit gate_stride plan.
        gates = qkvg_valid[:, self.cfg.q_lora_rank + 576 :]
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

        staged_pages_table = torch.empty((self.rows, DSPARK_PAGES_PER_ROW), dtype=torch.int32, device=device)
        staged_lengths = torch.empty((self.rows,), dtype=torch.int32, device=device)
        if device.type == "cuda":
            torch.library.wrap_triton(_stage_dspark_swa_tail_kernel)[(self.rows,)](
                self.cache_view.view(torch.uint8),
                k_nope,
                k_pe,
                metadata.starts,
                metadata.lengths,
                metadata.state_rows,
                metadata.query_start_loc,
                metadata.live_counts[1:],
                self.pool.memory_capacity,
                staged_pages_table,
                staged_lengths,
                int(k_nope.stride(0)),
                int(k_pe.stride(0)),
                int(staged_pages_table.stride(0)),
                SLOT_STRIDE_PAGES=self.slot_stride_pages,
                PAGE_BYTES=DSPARK_FP8_PAGE_BYTES,
                WINDOW=DSPARK_SWA_WINDOW,
                PAGE_SIZE=DSPARK_PAGE_SIZE,
                PAGES_PER_ROW=DSPARK_PAGES_PER_ROW,
                MAX_TOKENS=tokens,
                num_warps=4,
            )
        else:
            stage_dspark_swa_tail_reference(
                self.cache_view,
                k_nope,
                k_pe,
                metadata.starts,
                metadata.lengths,
                metadata.state_rows,
                metadata.query_start_loc,
                metadata.live_counts[1:],
                self.pool.memory_capacity,
                staged_pages_table,
                staged_lengths,
                slot_stride_pages=self.slot_stride_pages,
            )

        attended = self.attention(
            absorbed,
            page_table=staged_pages_table,
            lengths=staged_lengths,
            starts=metadata.query_start_loc,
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
        del kwargs
        draft: BailingDSparkWeights = weights.dspark
        cfg = draft.config
        rows = int(metadata.starts.numel())
        self.weights = weights
        self.pool = pool
        self.block = int(block)
        self.eps = cfg.eps
        self.norm_weight = draft.norm
        self.vocabulary_parallel = bool(vocabulary_parallel)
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
            gather=not self.vocabulary_parallel,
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
        head_cols = _projection_out_features(draft.markov_head)
        emb = declaration_tensor(examples, "bailing33.dspark.markov.emb", (rows, cfg.markov_rank), torch.bfloat16, device)
        logits = declaration_tensor(examples, "bailing33.dspark.markov.logits", (rows, head_cols), torch.float32, device)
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
        vocabulary_parallel: bool = False,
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
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.scratch = scratch.rows(tokens, "decode", sample_rows=tokens) if self.compact_logits else scratch
        self.local_logits = self.scratch.local_logits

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
            vocabulary_parallel=self.vocabulary_parallel,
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
        self.scratch = self.auxiliary = self.local_logits = None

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

    @property
    def local_logits(self) -> torch.Tensor:
        return self._scratch.local_logits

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
        vocabulary_parallel_sampling: bool = False,
        vocabulary_filter_targets: bool = False,
        sampling_runtime=None,
        logprob_runtime=None,
        result_runtime=None,
        verification_sampling_runtimes=None,
        share_vocabulary_columns: bool = True,
        stage_markov_rows: bool = False,
        logprob_single_exchange: bool = True,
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
        self.vocabulary_parallel_sampling = bool(vocabulary_parallel_sampling)
        self.vocabulary_filter_targets = bool(vocabulary_filter_targets)
        self.sampling_runtime = sampling_runtime
        self.logprob_runtime = logprob_runtime
        self.result_runtime = result_runtime
        self.verification_sampling_runtimes = dict(verification_sampling_runtimes or {})
        self.share_vocabulary_columns = bool(share_vocabulary_columns)
        self.vocabulary_columns = {}
        self.stage_markov_rows = bool(stage_markov_rows)
        self.logprob_single_exchange = bool(logprob_single_exchange)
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
        qkvg_width = _projection_out_features(weights.dspark.layers[0].attention["qkvg_proj"])
        self.draft_scratch = DraftScratch.allocate(
            weights.config,
            weights.shard,
            requests.capacity * self.block_size,
            self.block_size,
            device,
            qkvg_width=qkvg_width,
        )

    def verification_sampling_runtime(self, summary_words: int):
        """Return the sampling all-gather channel matching ``summary_words`` FP32 words per rank."""
        return self.verification_sampling_runtimes.get(summary_words, self.sampling_runtime)

    def release_examples(self) -> None:
        self.scratch = self.draft_scratch = self.kda_records = None
