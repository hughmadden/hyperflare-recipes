# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 distributions and speculative block correction on vocabulary shards.

Each rank retains its probabilities and exchanges compact reduction records.
Proposal scores occupy their probability destination until normalization; only
reduction records need separate scratch. Correction tiles evaluate all prepared
positions together, sharing the selected-token prefix calculation.
"""

import math

import torch
import triton
import triton.language as tl

from ignition.preparation.scratch import bind_scratch
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor
from hyperflare_recipes.components.collectives import PreparedAllGather
from .markov_sampling import (
    _row_live,
    _token_noise,
    _transition_bias,
    _transition_bias_fullrow,
    RowScaledFP8MarkovWeight,
)
from .speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN, _geometry, _metadata, _tensor
from .vocabulary_logprobs import _raw_global_lse, _raw_local_statistics, _raw_tile_statistics

SUMMARY_WORDS = 32
COUPLED_SUMMARY_WORDS = 32
SUMMARY_SECOND_MAX_WORD = 6
NORM_STATS_WORDS = 4
DEFAULT_COUPLE_TD = 0.8
_WORDS = tl.constexpr(SUMMARY_WORDS)
_SECOND_MAX_WORD = tl.constexpr(SUMMARY_SECOND_MAX_WORD)
_RAW_STAT_WORD = tl.constexpr(SUMMARY_WORDS - 2)
_TARGET_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)

DEFAULT_VERIFY_SCORE_BLOCK = 2048
ALLOWED_VERIFY_SCORE_BLOCKS = (256, 512, 1024, 2048)
DEFAULT_VERIFY_CORRECTION_BLOCK = 256
ALLOWED_VERIFY_CORRECTION_BLOCKS = (256, 512, 1024)
DEFAULT_MARKOV_BATCHED_OPT = 3
ALLOWED_MARKOV_BATCHED_OPTS = (0, 1, 2, 3)


@triton.jit
def _gpu_release_fence(EMIT_GPU_FENCE: tl.constexpr = True):
    """All-lane GPU-scope acquire-release fence before a Thread-0 atomic arrival increment.

    Triton lowers scalar ``tl.atomic_add(..., sem="acq_rel", scope="gpu")`` onto Thread 0
    only; under SM120 PTX memory-ordering rules, a preceding ``bar.sync`` orders CTA threads
    locally but does not release Threads 1..N-1's ``Partials``/``RawStats`` stores to GPU
    scope unless every writing thread executes ``fence.acq_rel.gpu`` prior to the barrier.
    ``EMIT_GPU_FENCE`` defaults to ``True`` for all GPU execution and may be set to ``False``
    explicitly by CPU Triton-interpreter unit tests where inline PTX is unsupported.
    """
    if EMIT_GPU_FENCE:
        _ = tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; mov.u32 $0, 0;",
            "=r",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _gpu_acquire_fence(EMIT_GPU_FENCE: tl.constexpr = True):
    """All-lane GPU-scope acquire-release fence after broadcasting a Thread-0 atomic arrival count.

    Triton executes scalar ``tl.atomic_add(..., sem="acq_rel", scope="gpu")`` on Thread 0 only
    and broadcasts the return value via ``bar.sync``. On SM120, Threads 1..N-1 have not acquired
    at GPU scope, so weak ``ld.global.cg`` loads in ``_reduce_row_summary_cg`` can observe stale
    ``Partials``/``RawStats`` without an all-lane ``fence.acq_rel.gpu;`` + CTA barrier.
    """
    if EMIT_GPU_FENCE:
        _ = tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; mov.u32 $0, 0;",
            "=r",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    tl.debug_barrier()


@triton.jit
def _store_neutral_summary(Summary, row, BLOCKS: tl.constexpr, RAW_TILES: tl.constexpr,
                           HAS_SECOND_MAX: tl.constexpr = False):
    word = tl.arange(0, _WORDS)
    record = tl.where(
        word == 0,
        -float("inf"),
        tl.where(
            word == 1,
            0.0,
            tl.where(
                word == 2,
                -float("inf"),
                tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
            ),
        ),
    )
    if RAW_TILES:
        record = tl.where(
            word == _RAW_STAT_WORD,
            -float("inf"),
            tl.where(word == _RAW_STAT_WORD + 1, 0.0, record),
        )
    if HAS_SECOND_MAX:
        record = tl.where(word == _SECOND_MAX_WORD, -float("inf"), record)
    tl.store(Summary + row * _WORDS + word, record)


@triton.jit
def _reduce_row_summary_cg(
    Partials,
    Summary,
    RawStats,
    Requested,
    Slots,
    LiveRows,
    row,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RAW_TILES: tl.constexpr,
    RAW_PAD: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_SECOND_MAX: tl.constexpr = False,
):
    PARTIAL_WORDS: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0) + (1 if HAS_SECOND_MAX else 0)
    SECOND_PARTIAL: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0)
    tile = tl.arange(0, PAD)
    base = Partials + row * PARTIAL_WORDS * BLOCKS + tile
    maxima = tl.load(base, tile < BLOCKS, other=-float("inf"), cache_modifier=".cg")
    weights = tl.load(base + BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.where(maxima > -float("inf"), tl.exp(maxima - origin), 0.0)
    mass = tl.sum(weights * scale, 0)
    candidates = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=-float("inf"), cache_modifier=".cg")
    selected = tl.argmax(candidates, 0, tie_break_left=True)
    ids = tl.load(base + 3 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
    identifier = tl.sum(tl.where(tile == selected, ids, 0.0), 0)
    bad = tl.sum(tl.load(base + 4 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg"), 0)
    word = tl.arange(0, _WORDS)
    record = tl.where(
        word == 0,
        maximum,
        tl.where(
            word == 1,
            mass,
            tl.where(word == 2, tl.max(candidates, 0), tl.where(word == 3, identifier, tl.where(word == 4, bad, 0.0))),
        ),
    )
    if HAS_CONFIDENCE:
        weights2 = tl.load(base + 5 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
        mass2 = tl.sum(weights2 * scale * scale, 0)
        record = tl.where(word == 5, mass2, record)
    if HAS_SECOND_MAX:
        second_maxima = tl.load(
            base + SECOND_PARTIAL * BLOCKS, tile < BLOCKS, other=-float("inf"), cache_modifier=".cg"
        )
        max_tile = tl.argmax(maxima, 0, tie_break_left=True)
        other_tile_max = tl.max(tl.where(tile != max_tile, maxima, -float("inf")), 0)
        rank_second = tl.maximum(other_tile_max, tl.max(second_maxima, 0))
        record = tl.where(word == _SECOND_MAX_WORD, rank_second, record)
    if RAW_TILES:
        raw_maximum, raw_mass = -float("inf"), 0.0
        if _raw_logprob_requested(Requested, Slots, LiveRows, row // WIDTH, CAPACITY, BATCH):
            rtiles = tl.arange(0, RAW_PAD)
            rbase = (row * RAW_TILES + rtiles) * 2
            rmaxima = tl.load(RawStats + rbase, rtiles < RAW_TILES, other=-float("inf"), cache_modifier=".cg")
            rmasses = tl.load(RawStats + rbase + 1, rtiles < RAW_TILES, other=0.0, cache_modifier=".cg")
            raw_maximum = tl.max(rmaxima, 0)
            raw_mass = tl.sum(
                rmasses
                * tl.where(
                    rmaxima > -float("inf"),
                    tl.exp(rmaxima - tl.where(raw_maximum == -float("inf"), 0.0, raw_maximum)),
                    0.0,
                ),
                0,
            )
        record = tl.where(
            word == _RAW_STAT_WORD,
            raw_maximum,
            tl.where(word == _RAW_STAT_WORD + 1, raw_mass, record),
        )
    tl.store(Summary + row * _WORDS + word, record)


@triton.jit
def _reduce_rows_summary_cg_2d(
    Partials,
    Summary,
    Limits,
    r_base,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BATCH: tl.constexpr,
    STEP: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_SECOND_MAX: tl.constexpr = False,
):
    """2D vectorized multi-row summary reduction in chunks of 2 rows (0 B stack on SM120)."""
    PARTIAL_WORDS: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0) + (1 if HAS_SECOND_MAX else 0)
    SECOND_PARTIAL: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0)
    tile = tl.arange(0, PAD)
    word = tl.arange(0, _WORDS)
    t_ok = tile[None, :] < BLOCKS
    for c0 in tl.static_range(0, ROWS_PER_CTA, 2):
        c_idx = c0 + tl.arange(0, 2)
        row_id = tl.minimum(r_base + c_idx, BATCH - 1)
        sub_valid = (c_idx < ROWS_PER_CTA) & (r_base + c_idx < BATCH)
        if HAS_LIMITS:
            sub_limits = tl.load(Limits + row_id, sub_valid, other=0)
            sub_active = sub_valid & (STEP < sub_limits - 1)
        else:
            sub_active = sub_valid
        if tl.sum(sub_active.to(tl.int32), 0) != 0:
            m_2d = sub_active[:, None] & t_ok
            row_off = row_id * (PARTIAL_WORDS * BLOCKS)
            base_off = row_off[:, None] + tile[None, :]
            maxima = tl.load(Partials + base_off, m_2d, other=-float("inf"), cache_modifier=".cg")
            maximum = tl.max(maxima, axis=1)
            origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
            scale = tl.where(maxima > -float("inf"), tl.exp(maxima - origin[:, None]), 0.0)
            weights = tl.load(Partials + base_off + BLOCKS, m_2d, other=0.0, cache_modifier=".cg")
            mass = tl.sum(weights * scale, axis=1)
            candidates = tl.load(Partials + base_off + 2 * BLOCKS, m_2d, other=-float("inf"), cache_modifier=".cg")
            cand_max, selected = tl.max(
                candidates, axis=1, return_indices=True, return_indices_tie_break_left=True,
            )
            identifier = tl.load(
                Partials + row_off + 3 * BLOCKS + selected,
                sub_active & (selected < BLOCKS),
                other=0.0,
                cache_modifier=".cg",
            )
            bad = tl.sum(tl.load(Partials + base_off + 4 * BLOCKS, m_2d, other=0.0, cache_modifier=".cg"), axis=1)
            record = tl.where(
                word[None, :] == 0,
                maximum[:, None],
                tl.where(
                    word[None, :] == 1,
                    mass[:, None],
                    tl.where(
                        word[None, :] == 2,
                        cand_max[:, None],
                        tl.where(
                            word[None, :] == 3,
                            identifier[:, None],
                            tl.where(word[None, :] == 4, bad[:, None], 0.0),
                        ),
                    ),
                ),
            )
            if HAS_CONFIDENCE:
                weights2 = tl.load(Partials + base_off + 5 * BLOCKS, m_2d, other=0.0, cache_modifier=".cg")
                mass2 = tl.sum(weights2 * scale * scale, axis=1)
                record = tl.where(word[None, :] == 5, mass2[:, None], record)
            if HAS_SECOND_MAX:
                second_maxima = tl.load(
                    Partials + base_off + SECOND_PARTIAL * BLOCKS, m_2d,
                    other=-float("inf"), cache_modifier=".cg",
                )
                max_tile = tl.argmax(maxima, axis=1, tie_break_left=True)
                other_tile_max = tl.max(
                    tl.where(tile[None, :] != max_tile[:, None], maxima, -float("inf")), axis=1
                )
                rank_second = tl.maximum(other_tile_max, tl.max(second_maxima, axis=1))
                record = tl.where(word[None, :] == _SECOND_MAX_WORD, rank_second[:, None], record)
            tl.store(
                Summary + row_id[:, None] * _WORDS + word[None, :],
                record,
                tl.broadcast_to(sub_active[:, None], (2, _WORDS)),
            )


def verification_summary_words(width: int) -> int:
    """Return FP32 summary words per rank required for block verification of ``width`` columns."""
    return max(SUMMARY_WORDS, 4 * triton.next_power_of_2(int(width)))


def score_tiles_cf_summary_cpu(
    logits_per_rank,
    *,
    temperature=0.0,
    vocab_offset_step=None,
    summary_words=32,
    second_max_word=6,
):
    """Pure-PyTorch CPU reference for CF confidence summary reduction.

    Computes per-rank word 0 (maximum), word 1 (mass), and word
    ``second_max_word`` (second maximum) exactly like ``_score_tiles`` plus
    ``_reduce_row_summary_cg`` and returns the gathered summary
    ``[steps, batch, world * summary_words]``.
    """
    if type(summary_words) is not int or summary_words < 1:
        raise ValueError("cf summary_words must be a positive integer")
    if type(second_max_word) is not int or not 0 <= second_max_word < summary_words:
        raise ValueError("cf second_max_word must lie inside summary_words")
    steps_mode = None
    if isinstance(logits_per_rank, torch.Tensor):
        tensor = logits_per_rank
        if tensor.ndim == 1:
            ranks = [tensor.reshape(1, 1, -1)]
            steps_mode = 1
        elif tensor.ndim == 2:
            ranks = [tensor.reshape(tensor.shape[0], 1, tensor.shape[1])]
            steps_mode = 1
        elif tensor.ndim == 3:
            ranks = [tensor[r].reshape(tensor.shape[1], 1, tensor.shape[2]) for r in range(tensor.shape[0])]
            steps_mode = 1
        elif tensor.ndim == 4:
            ranks = [tensor[r] for r in range(tensor.shape[0])]
            steps_mode = int(tensor.shape[2])
        else:
            raise ValueError("cf summary logits must have 1D/2D/3D/4D tensor shape")
    else:
        rank_list = list(logits_per_rank)
        if not rank_list:
            raise ValueError("cf summary requires at least one rank")
        normalized = []
        for value in rank_list:
            if not isinstance(value, torch.Tensor):
                raise ValueError("cf summary rank logits must be tensors")
            if value.ndim == 1:
                normalized.append(value.reshape(1, 1, -1))
            elif value.ndim == 2:
                normalized.append(value.reshape(value.shape[0], 1, value.shape[1]))
            elif value.ndim == 3:
                normalized.append(value)
            else:
                raise ValueError("cf summary rank logits must have 2D or 3D shape")
        ranks = normalized
        steps_mode = int(ranks[0].shape[1])
    if any(tuple(r.shape) != tuple(ranks[0].shape) for r in ranks):
        raise ValueError("cf summary rank logits must share [batch, steps, local_vocab] geometry")
    batch, steps, local = map(int, ranks[0].shape)
    if batch < 1 or steps < 1 or local < 1:
        raise ValueError("cf summary requires positive batch, steps and local vocabulary")
    device = ranks[0].device
    if any(r.device != device for r in ranks):
        raise ValueError("cf summary rank logits must share a device")
    world = len(ranks)
    if isinstance(temperature, torch.Tensor):
        temp = temperature.to(device=device, dtype=torch.float32)
        if temp.ndim == 0:
            temp = temp.reshape(1, 1).expand(batch, steps)
        elif temp.ndim == 1:
            if int(temp.shape[0]) == batch:
                temp = temp[:, None].expand(batch, steps)
            elif int(temp.shape[0]) == 1:
                temp = temp.reshape(1, 1).expand(batch, steps)
            else:
                raise ValueError("cf summary temperature must match batch size")
        elif temp.ndim == 2 and tuple(temp.shape) == (batch, steps):
            pass
        else:
            raise ValueError("cf summary temperature must be scalar, [batch] or [batch, steps]")
    else:
        value = torch.as_tensor(temperature, dtype=torch.float32, device=device)
        if value.ndim != 0:
            raise ValueError("cf summary scalar temperature must be a scalar")
        temp = value.reshape(1, 1).expand(batch, steps)
    temp = temp.contiguous()
    safe_temp = torch.where(temp > 0.0, temp, torch.ones_like(temp))
    if vocab_offset_step is None:
        offsets = [r * local for r in range(world)]
    elif isinstance(vocab_offset_step, (list, tuple)):
        if len(vocab_offset_step) != world:
            raise ValueError("cf summary vocab offsets must cover every rank")
        offsets = [int(v) for v in vocab_offset_step]
    elif isinstance(vocab_offset_step, torch.Tensor):
        flat = vocab_offset_step.reshape(-1)
        if int(flat.numel()) != world:
            raise ValueError("cf summary vocab offsets must cover every rank")
        offsets = [int(v) for v in flat.tolist()]
    else:
        if type(vocab_offset_step) is not int or vocab_offset_step < 1:
            raise ValueError("cf summary vocab_offset_step must be a positive integer")
        offsets = [r * vocab_offset_step for r in range(world)]
    output = torch.zeros(
        (steps, batch, world * summary_words), dtype=torch.float32, device=device
    )
    block = 256
    for rank, logits in enumerate(ranks):
        value = logits.to(torch.float32) / safe_temp[:, :, None]
        blocks = (local + block - 1) // block
        pad = blocks * block - local
        if pad:
            value_pad = torch.cat(
                (value, torch.full((batch, steps, pad), -float("inf"),
                                   dtype=torch.float32, device=device)), dim=-1
            )
        else:
            value_pad = value
        v = value_pad.reshape(batch, steps, blocks, block)
        tile_max = v.amax(dim=-1)
        origin = torch.where(torch.abs(tile_max) < float("inf"), tile_max, torch.zeros_like(tile_max))
        exp_v = torch.where(v > -float("inf"), torch.exp(v - origin[..., None]), torch.zeros_like(v))
        tile_mass = exp_v.sum(dim=-1)
        local_idx = torch.arange(block, device=device)
        tile_argmax = v.argmax(dim=-1)
        tile_second = torch.where(
            local_idx.view(1, 1, 1, block) != tile_argmax[..., None],
            v,
            torch.full_like(v, -float("inf")),
        ).amax(dim=-1)
        rank_max = tile_max.amax(dim=-1)
        rank_origin = torch.where(
            torch.abs(rank_max) < float("inf"), rank_max, torch.zeros_like(rank_max)
        )
        scale = torch.where(
            tile_max > -float("inf"),
            torch.exp(tile_max - rank_origin[..., None]),
            torch.zeros_like(tile_max),
        )
        rank_mass = (tile_mass * scale).sum(dim=-1)
        tile_ids = torch.arange(blocks, device=device)
        max_tile = tile_max.argmax(dim=-1)
        other_tile_max = torch.where(
            tile_ids.view(1, 1, blocks) != max_tile[..., None],
            tile_max,
            torch.full_like(tile_max, -float("inf")),
        ).amax(dim=-1)
        rank_second = torch.maximum(other_tile_max, tile_second.amax(dim=-1))
        rank_invalid = ((value != value) | (value == torch.inf)).sum(dim=-1).to(torch.float32)
        flat_winner = value.reshape(batch, steps, local).argmax(dim=-1)
        global_winner = (flat_winner + offsets[rank]).to(torch.float32)
        base = rank * summary_words
        output[:, :, base + 0] = rank_max.transpose(0, 1)
        output[:, :, base + 1] = rank_mass.transpose(0, 1)
        if summary_words > 2:
            output[:, :, base + 2] = rank_max.transpose(0, 1)
        if summary_words > 3:
            output[:, :, base + 3] = global_winner.transpose(0, 1)
        if summary_words > 4:
            output[:, :, base + 4] = rank_invalid.transpose(0, 1)
        output[:, :, base + second_max_word] = rank_second.transpose(0, 1)
    return output.contiguous()


def _coupled_context_row(value, rows, dtype, device, *, name):
    if isinstance(value, torch.Tensor):
        t = value.to(device=device)
        if t.dtype != dtype:
            if dtype == torch.int64 and t.dtype == torch.uint64:
                t = t.contiguous().view(torch.int64)
            else:
                t = t.to(dtype=dtype)
    else:
        t = torch.as_tensor(value, dtype=dtype, device=device)
    if t.ndim == 0:
        t = t.reshape(1).expand(rows)
    elif t.ndim != 1 or int(t.shape[0]) not in (1, rows):
        raise ValueError(f"coupled Gumbel {name} must be scalar or shape ({rows},)")
    if int(t.shape[0]) == 1 and rows != 1:
        t = t.expand(rows)
    return t.contiguous()


def coupled_gumbel_row_eligible_cpu(
    requests,
    slots,
    *,
    logprobs_requested=None,
    grammar_row_mask_index=None,
    width=1,
    row_offsets=None,
    coupled_gumbel_enabled=True,
) -> torch.Tensor:
    """Pure-PyTorch CPU mirror of the coupled-Gumbel row eligibility predicate."""
    if type(width) is not int or width < 1:
        raise ValueError("coupled Gumbel width must be a positive integer")
    if not isinstance(slots, torch.Tensor):
        slots = torch.as_tensor(slots)
    if slots.ndim != 1:
        raise ValueError("coupled Gumbel slots must be a 1D tensor")
    device = slots.device if requests.parameters.device == slots.device else requests.parameters.device
    slots_l = slots.to(device=device, dtype=torch.int64).reshape(-1)
    batch = int(slots_l.numel())
    capacity = int(requests.capacity)
    safe_slot = slots_l.clamp(0, capacity - 1)
    valid_slot = (slots_l >= 0) & (slots_l < capacity)
    params = requests.parameters[safe_slot].to(device=device, dtype=torch.float32)
    temp = params[:, 0]
    top_p = params[:, 1]
    min_p = params[:, 2]
    repeat = params[:, 3]
    presence_bits = params[:, 4].contiguous().view(torch.int32)
    frequency_bits = params[:, 5].contiguous().view(torch.int32)
    top_k = requests.top_k[safe_slot].to(device=device, dtype=torch.int32)
    grammar_enabled = requests.grammar_enabled[safe_slot].to(device=device) != 0
    if logprobs_requested is None:
        logprobs_flag = torch.zeros((batch,), dtype=torch.bool, device=device)
    else:
        lr = torch.as_tensor(logprobs_requested, device=device)
        lr_flat = lr.reshape(-1)
        if lr.numel() == capacity:
            logprobs_flag = lr_flat[safe_slot] != 0
        elif lr.numel() == 1:
            logprobs_flag = (lr_flat[0] != 0).expand(batch)
        elif lr.ndim == 1 and lr.numel() == batch:
            logprobs_flag = lr_flat != 0
        elif lr.ndim == 2 and tuple(lr.shape) == (batch, width):
            logprobs_flag = (lr != 0).any(dim=1)
        else:
            raise ValueError("coupled Gumbel logprobs_requested must cover capacity or rows")
    temp_finite = torch.isfinite(temp)
    base_eligible = (
        bool(coupled_gumbel_enabled)
        & valid_slot
        & temp_finite
        & (temp > 0.0)
        & (top_p == 1.0)
        & ((top_k == 0) | (top_k == -1))
        & (min_p == 0.0)
        & (repeat == 1.0)
        & (presence_bits == 0)
        & (frequency_bits == 0)
        & (~grammar_enabled)
        & (~logprobs_flag)
    )
    async_mask = None
    if grammar_row_mask_index is not None:
        gm = torch.as_tensor(grammar_row_mask_index, device=device).reshape(-1)
        max_packed = int(gm.numel())
        if row_offsets is not None:
            ro = torch.as_tensor(row_offsets, device=device, dtype=torch.int64).reshape(-1)
            if int(ro.numel()) < batch:
                raise ValueError("coupled Gumbel row_offsets must cover every batch row")
            base_row = ro[:batch]
        else:
            base_row = torch.arange(batch, device=device, dtype=torch.int64) * width
        steps = torch.arange(width, device=device, dtype=torch.int64)
        packed = base_row[:, None] + steps[None, :]
        in_range = (packed >= 0) & (packed < max_packed)
        indexed = gm[packed.clamp(0, max_packed - 1)].to(torch.int64)
        indexed = torch.where(in_range, indexed, torch.full_like(indexed, -1))
        async_mask = indexed >= 0
        eligible2d = base_eligible[:, None] & (~async_mask)
    else:
        eligible2d = base_eligible[:, None].expand(batch, width)
    if width == 1:
        return eligible2d[:, 0].contiguous()
    return eligible2d.contiguous()


def coupled_gumbel_merge_acceptance_torch(
    acceptance,
    target_logits_per_rank,
    drafts,
    requests,
    slots,
    generations,
    live_rows,
    *,
    start=0,
    token_limits=None,
    logprobs_requested=None,
    grammar_row_mask_index=None,
    row_offsets=None,
):
    """Pure-PyTorch coupled-Gumbel merge for CPU verification paths."""
    from .speculation import TARGET_RNG_DOMAIN

    if not isinstance(slots, torch.Tensor):
        slots = torch.as_tensor(slots)
    device = slots.device
    slots_l = slots.reshape(-1).to(device=device, dtype=torch.int64)
    batch = int(slots_l.numel())
    capacity = int(requests.capacity)
    safe_slot = slots_l.clamp(0, capacity - 1)
    raw_seeds = requests.seed[safe_slot]
    if raw_seeds.dtype == torch.uint64:
        seed_bits = raw_seeds.contiguous().view(torch.int64)
    else:
        seed_bits = raw_seeds.to(torch.int64)
    seeds_target = seed_bits ^ int(TARGET_RNG_DOMAIN)
    consumed = requests.consumed_tokens[safe_slot].to(device=device, dtype=torch.int64)
    temperature = requests.parameters[safe_slot, 0].to(device=device, dtype=torch.float32)
    if not isinstance(drafts, torch.Tensor):
        drafts = torch.as_tensor(drafts)
    drafts = drafts.to(device=device, dtype=torch.int64)
    width = int(drafts.shape[1]) + 1
    if isinstance(target_logits_per_rank, torch.Tensor):
        tensor = target_logits_per_rank.to(device=device)
        if tensor.ndim == 3:
            ranks = [tensor]
        elif tensor.ndim == 2:
            ranks = [tensor.reshape(batch, width, tensor.shape[1])]
        else:
            ranks = [tensor[r] for r in range(int(tensor.shape[0]))]
    else:
        ranks = [value.to(device=device) for value in target_logits_per_rank]
    local_vocab = int(ranks[0].shape[-1])
    offsets = [int(start)] if len(ranks) == 1 else None
    result = coupled_gumbel_verify_cpu(
        ranks if len(ranks) > 1 else ranks[0],
        drafts,
        seeds=seeds_target,
        consumed_tokens=consumed,
        temperature=temperature,
        token_limits=token_limits,
        vocab_offset_step=offsets,
        logical_vocab_size=int(requests.vocab_size),
    )
    eligibility = coupled_gumbel_row_eligible_cpu(
        requests,
        slots_l,
        logprobs_requested=logprobs_requested,
        grammar_row_mask_index=grammar_row_mask_index,
        width=width,
        row_offsets=row_offsets,
    )
    if eligibility.ndim == 2:
        eligible_row = eligibility.all(dim=1)
    else:
        eligible_row = eligibility
    if not isinstance(generations, torch.Tensor):
        generations = torch.as_tensor(generations, device=device, dtype=torch.int64)
    else:
        generations = generations.to(device=device, dtype=torch.int64)
    live = live_rows.reshape(-1)[0].to(device=device, dtype=torch.int64)
    state_gen = requests.generation.to(device=device, dtype=torch.int64)[safe_slot]
    state_status = requests.status.to(device=device, dtype=torch.int32)[safe_slot]
    token_limits_t = (
        torch.full((batch,), width, dtype=torch.int32, device=device)
        if token_limits is None
        else _coupled_context_row(token_limits, batch, torch.int32, device, name="token_limits")
    )
    live_row = (
        (slots_l >= 0)
        & (slots_l < capacity)
        & (torch.arange(batch, device=device, dtype=torch.int64) < live)
        & (live <= batch)
        & (state_gen == generations.reshape(-1)[:batch])
        & (state_status == 1)
    )
    valid_limit = (token_limits_t >= 1) & (token_limits_t <= width)
    coupled_sel = eligible_row & live_row & valid_limit
    fields = {
        "token_ids": result["token_ids"],
        "proposed_count": result["proposed_count"],
        "accepted_drafts": result["accepted_drafts"],
        "offered_drafts": result["offered_drafts"],
        "valid": result["valid"],
        "rng_increment": result["rng_increment"],
        "survival": result["survival"],
    }
    neutral = {
        "token_ids": torch.full_like(result["token_ids"], -1),
        "proposed_count": torch.zeros_like(result["proposed_count"]),
        "accepted_drafts": torch.zeros_like(result["accepted_drafts"]),
        "offered_drafts": torch.zeros_like(result["offered_drafts"]),
        "valid": torch.zeros_like(result["valid"]),
        "rng_increment": torch.zeros_like(result["rng_increment"]),
        "survival": torch.full_like(result["survival"], -1.0),
    }
    for name, coupled_value in fields.items():
        existing = getattr(acceptance, name, None)
        if existing is None:
            existing = neutral[name]
        mask = coupled_sel
        if existing.ndim == 2:
            mask = coupled_sel[:, None]
        setattr(acceptance, name, torch.where(mask, coupled_value, existing))
    return acceptance


def _coupled_rank_logits(logits_per_rank, *, name):
    if isinstance(logits_per_rank, torch.Tensor):
        tensor = logits_per_rank
        if tensor.ndim == 1:
            ranks = [tensor.reshape(1, -1)]
        elif tensor.ndim == 2:
            ranks = [tensor]
        elif tensor.ndim == 3:
            ranks = [tensor[r] for r in range(int(tensor.shape[0]))]
        else:
            raise ValueError(f"{name} rank logits must be 1D/2D/3D tensors")
    else:
        rank_list = list(logits_per_rank)
        if not rank_list:
            raise ValueError(f"{name} requires at least one rank")
        ranks = []
        for value in rank_list:
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{name} rank logits must be tensors")
            if value.ndim == 1:
                ranks.append(value.reshape(1, -1))
            elif value.ndim == 2:
                ranks.append(value)
            else:
                raise ValueError(f"{name} rank logits must be 2D [rows, local_vocab]")
    if any(r.ndim != 2 or tuple(r.shape) != tuple(ranks[0].shape) for r in ranks):
        raise ValueError(f"{name} rank logits must share [rows, local_vocab] geometry")
    if any(r.device != ranks[0].device for r in ranks):
        raise ValueError(f"{name} rank logits must share a device")
    if int(ranks[0].shape[0]) < 1 or int(ranks[0].shape[1]) < 1:
        raise ValueError(f"{name} requires positive rows and local vocabulary")
    return ranks


def _coupled_token_offsets(world, local, vocab_offset_step):
    if vocab_offset_step is None:
        return [rank * local for rank in range(world)]
    if isinstance(vocab_offset_step, (list, tuple)):
        if len(vocab_offset_step) != world:
            raise ValueError("coupled Gumbel vocabulary offsets must cover every rank")
        return [int(v) for v in vocab_offset_step]
    if isinstance(vocab_offset_step, torch.Tensor):
        flat = vocab_offset_step.reshape(-1)
        if int(flat.numel()) != world:
            raise ValueError("coupled Gumbel vocabulary offsets must cover every rank")
        return [int(v) for v in flat.tolist()]
    if type(vocab_offset_step) is not int or vocab_offset_step < 1:
        raise ValueError("coupled Gumbel vocab_offset_step must be a positive integer")
    return [rank * vocab_offset_step for rank in range(world)]


def _coupled_winner_across_ranks(rank_scores, offsets):
    rows = int(rank_scores[0].shape[0])
    device = rank_scores[0].device
    best_value = torch.full((rows,), -float("inf"), dtype=torch.float32, device=device)
    best_id = torch.full((rows,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=device)
    for rank, scores in enumerate(rank_scores):
        local_max = scores.max(dim=-1).values
        local_idx = scores.argmax(dim=-1).to(torch.int64)
        candidate_id = local_idx + offsets[rank]
        better = (local_max > best_value) | (
            (local_max == best_value) & (candidate_id < best_id)
        )
        best_value = torch.where(better, local_max, best_value)
        best_id = torch.where(better, candidate_id, best_id)
    return best_id


def coupled_gumbel_draft_step_cpu(
    draft_logits_per_rank,
    *,
    seeds,
    consumed_tokens,
    step,
    temperature,
    couple_td=DEFAULT_COUPLE_TD,
    vocab_offset_step=None,
    logical_vocab_size=None,
    noise_fn=None,
) -> torch.Tensor:
    """Exact direct draft-step ``argmax_v(l_draft * (1/(T*Td)) + noise)`` reference."""
    if type(step) is not int or step < 0:
        raise ValueError("coupled Gumbel draft step must be a non-negative integer")
    if isinstance(couple_td, bool) or not isinstance(couple_td, (int, float)) or not math.isfinite(float(couple_td)) or float(couple_td) <= 0.0:
        raise ValueError("coupled Gumbel couple_td must be a finite positive float")
    ranks = _coupled_rank_logits(draft_logits_per_rank, name="draft")
    rows, local = map(int, ranks[0].shape)
    device = ranks[0].device
    if rows == 1:
        lengths = []
        for value in (seeds, consumed_tokens, temperature):
            if isinstance(value, torch.Tensor):
                lengths.append(int(value.numel()) if value.ndim > 0 else 1)
            elif isinstance(value, (list, tuple)):
                lengths.append(len(value))
        if lengths and max(lengths) > 1:
            rows = max(lengths)
            ranks = [r.expand(rows, local).contiguous() for r in ranks]
    world = len(ranks)
    temp = _coupled_context_row(temperature, rows, torch.float32, device, name="temperature")
    if not bool(torch.isfinite(temp).all()) or not bool((temp > 0.0).all()):
        raise ValueError("coupled Gumbel draft temperature must be finite and positive")
    seed_t = _coupled_context_row(seeds, rows, torch.int64, device, name="seeds")
    consumed_t = _coupled_context_row(consumed_tokens, rows, torch.int64, device, name="consumed_tokens")
    if logical_vocab_size is not None:
        if type(logical_vocab_size) is not int or logical_vocab_size < 1:
            raise ValueError("coupled Gumbel logical_vocab_size must be a positive integer")
    offsets = _coupled_token_offsets(world, local, vocab_offset_step)
    safe_temp = torch.where(temp > 0.0, temp, torch.ones_like(temp))
    denom = safe_temp * torch.full((), float(couple_td), dtype=torch.float32, device=device)
    inv_td = torch.ones_like(denom) / denom
    positions = consumed_t + step
    rank_scores = []
    for rank, logits in enumerate(ranks):
        scores = logits.to(torch.float32) * inv_td[:, None]
        token_ids = torch.arange(local, dtype=torch.int64, device=device) + offsets[rank]
        if noise_fn is None:
            from .vocabulary import cert_token_noise_cpu

            fn = cert_token_noise_cpu
        else:
            fn = noise_fn
        noise = fn(seed_t[:, None], positions[:, None], token_ids[None, :])
        noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
        if noise.shape != (rows, local):
            noise = torch.broadcast_to(noise, (rows, local))
        scores = scores + noise
        if logical_vocab_size is not None:
            valid = token_ids[None, :] < logical_vocab_size
            scores = torch.where(valid, scores, torch.full_like(scores, -float("inf")))
        rank_scores.append(scores)
    return _coupled_winner_across_ranks(rank_scores, offsets)


def coupled_gumbel_verify_cpu(
    target_logits_per_rank,
    drafts,
    *,
    seeds,
    consumed_tokens,
    temperature,
    token_limits=None,
    vocab_offset_step=None,
    logical_vocab_size=None,
    noise_fn=None,
) -> dict:
    """Exact direct target Gumbel-max verification CPU reference."""
    if not isinstance(drafts, torch.Tensor):
        drafts = torch.as_tensor(drafts)
    if drafts.ndim == 1:
        drafts = drafts.reshape(1, -1)
    if drafts.ndim != 2:
        raise ValueError("coupled Gumbel drafts must be a 2D [batch, depth] tensor")
    drafts = drafts.to(torch.int64).contiguous()
    batch, depth = map(int, drafts.shape)
    if batch < 1:
        raise ValueError("coupled Gumbel verification requires positive batch")
    width = depth + 1
    device = drafts.device
    if isinstance(target_logits_per_rank, torch.Tensor):
        tensor = target_logits_per_rank
        if tensor.ndim == 2:
            ranks = [tensor.reshape(batch, width, tensor.shape[1])]
        elif tensor.ndim == 3:
            if int(tensor.shape[0]) == batch and int(tensor.shape[1]) == width:
                ranks = [tensor]
            elif int(tensor.shape[1]) == batch * width:
                ranks = [tensor[r].reshape(batch, width, tensor.shape[2]) for r in range(int(tensor.shape[0]))]
            else:
                raise ValueError("coupled Gumbel target logits geometry is incompatible with drafts")
        elif tensor.ndim == 4:
            if int(tensor.shape[1]) != batch or int(tensor.shape[2]) != width:
                raise ValueError("coupled Gumbel 4D target logits must be [world, batch, width, local]")
            ranks = [tensor[r] for r in range(int(tensor.shape[0]))]
        else:
            raise ValueError("coupled Gumbel target logits must be 2D/3D/4D tensor or rank list")
    else:
        rank_list = list(target_logits_per_rank)
        if not rank_list:
            raise ValueError("coupled Gumbel verification requires at least one rank")
        ranks = []
        for value in rank_list:
            if not isinstance(value, torch.Tensor):
                raise ValueError("coupled Gumbel target rank logits must be tensors")
            if value.ndim == 3:
                if int(value.shape[0]) != batch or int(value.shape[1]) != width:
                    raise ValueError("coupled Gumbel rank logits must be [batch, width, local]")
                ranks.append(value)
            elif value.ndim == 2:
                if int(value.shape[0]) != batch * width:
                    raise ValueError("coupled Gumbel rank logits must cover batch * width rows")
                ranks.append(value.reshape(batch, width, value.shape[1]))
            else:
                raise ValueError("coupled Gumbel rank logits must be 2D or 3D")
    if ranks and int(ranks[0].shape[0]) == 1 and batch > 1 and int(ranks[0].shape[1]) == width:
        ranks = [r.expand(batch, width, int(r.shape[2])).contiguous() for r in ranks]
    local = int(ranks[0].shape[2])
    if local < 1 or any(tuple(r.shape) != (batch, width, local) for r in ranks):
        raise ValueError("coupled Gumbel target logits must share [batch, width, local] geometry")
    device = ranks[0].device
    if drafts.device != device:
        drafts = drafts.to(device=device)
    world = len(ranks)
    temp = _coupled_context_row(temperature, batch, torch.float32, device, name="temperature")
    seed_t = _coupled_context_row(seeds, batch, torch.int64, device, name="seeds")
    consumed_t = _coupled_context_row(consumed_tokens, batch, torch.int64, device, name="consumed_tokens")
    if token_limits is None:
        limits = torch.full((batch,), width, dtype=torch.int32, device=device)
    else:
        limits = _coupled_context_row(token_limits, batch, torch.int32, device, name="token_limits")
    valid = (
        torch.isfinite(temp)
        & (temp > 0.0)
        & (limits >= 1)
        & (limits <= width)
    )
    if logical_vocab_size is not None:
        if type(logical_vocab_size) is not int or logical_vocab_size < 1:
            raise ValueError("coupled Gumbel logical_vocab_size must be a positive integer")
    offsets = _coupled_token_offsets(world, local, vocab_offset_step)
    safe_temp = torch.where(valid & (temp > 0.0), temp, torch.ones_like(temp))
    inv_t = torch.ones_like(safe_temp) / safe_temp
    positions = consumed_t[:, None] + torch.arange(width, dtype=torch.int64, device=device)[None, :]
    rank_scores = []
    any_rank_invalid = torch.zeros((batch, width), dtype=torch.bool, device=device)
    for rank, logits in enumerate(ranks):
        raw_f32 = logits.to(torch.float32)
        scores = raw_f32 * inv_t[:, None, None]
        token_ids = torch.arange(local, dtype=torch.int64, device=device) + offsets[rank]
        if noise_fn is None:
            from .vocabulary import cert_token_noise_cpu

            fn = cert_token_noise_cpu
        else:
            fn = noise_fn
        noise = fn(
            seed_t[:, None, None].expand(batch, width, 1),
            positions[:, :, None],
            token_ids[None, None, :].expand(batch, width, local),
        )
        noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
        if noise.shape != (batch, width, local):
            noise = torch.broadcast_to(noise, (batch, width, local))
        scores = scores + noise
        bad = (
            torch.isnan(raw_f32)
            | torch.isposinf(raw_f32)
            | torch.isnan(scores)
            | torch.isposinf(scores)
        )
        if logical_vocab_size is not None:
            valid_tok = token_ids < logical_vocab_size
            scores = torch.where(valid_tok[None, None, :], scores, torch.full_like(scores, -float("inf")))
            bad = bad & valid_tok[None, None, :]
        any_rank_invalid = any_rank_invalid | bad.any(dim=-1)
        rank_scores.append(scores)
    rows = batch * width
    flat_scores = [scores.reshape(rows, local) for scores in rank_scores]
    flat_max = torch.stack([s.max(dim=-1).values for s in flat_scores], dim=0).amax(dim=0).reshape(batch, width)
    flat_winners = _coupled_winner_across_ranks(flat_scores, offsets).reshape(batch, width)
    step_cols = torch.arange(width, dtype=torch.int32, device=device)
    active_steps = step_cols[None, :] < limits[:, None]
    vocab_bound = (
        logical_vocab_size
        if logical_vocab_size is not None
        else max(offsets) + local
    )
    finite_steps = (
        (flat_max > -float("inf"))
        & torch.isfinite(flat_max)
        & (~any_rank_invalid)
        & (flat_winners >= 0)
        & (flat_winners < vocab_bound)
    )
    valid = valid & ((~active_steps) | finite_steps).all(dim=1)
    target_winners = torch.where(
        valid[:, None], flat_winners, torch.full_like(flat_winners, -1)
    )
    offered_raw = (limits.to(torch.int64) - 1).clamp(0, depth).to(torch.int32)
    offered = torch.where(valid, offered_raw, torch.zeros_like(offered_raw))
    accepted = torch.zeros((batch,), dtype=torch.int32, device=device)
    still = valid.clone()
    for step in range(depth):
        matches = (
            still
            & (step < offered)
            & (target_winners[:, step] == drafts[:, step])
        )
        accepted = torch.where(matches, torch.full_like(accepted, step + 1), accepted)
        still = matches
    proposed = torch.where(valid, accepted + 1, torch.zeros_like(accepted))
    token_ids = torch.full((batch, width), -1, dtype=torch.int64, device=device)
    column = torch.arange(width, dtype=torch.int32, device=device)
    emit = valid[:, None] & (column[None, :] <= accepted[:, None])
    token_ids = torch.where(emit, target_winners, token_ids)
    if depth > 0:
        k = torch.arange(depth, dtype=torch.int32, device=device)
        survival = torch.where(
            k[None, :] < accepted[:, None],
            torch.ones((batch, depth), dtype=torch.float32, device=device),
            torch.where(
                k[None, :] < offered[:, None],
                torch.zeros((batch, depth), dtype=torch.float32, device=device),
                torch.full((batch, depth), -1.0, dtype=torch.float32, device=device),
            ),
        )
        survival = torch.where(valid[:, None], survival, torch.full_like(survival, -1.0))
    else:
        survival = torch.empty((batch, 0), dtype=torch.float32, device=device)
    return {
        "token_ids": token_ids.contiguous(),
        "proposed_count": proposed.contiguous(),
        "accepted_drafts": accepted.contiguous(),
        "offered_drafts": offered.contiguous(),
        "target_winners": target_winners.contiguous(),
        "survival": survival.contiguous(),
        "valid": valid.contiguous(),
        "rng_increment": torch.zeros((batch,), dtype=torch.int64, device=device),
    }


def copy_verify_greedy_cpu(
    target_logits_per_rank,
    drafts,
    *,
    token_limits=None,
    vocab_offset_step=None,
    logical_vocab_size=None,
) -> dict:
    """Exact deterministic greedy verification reference for copy-drafting tests."""
    if not isinstance(drafts, torch.Tensor):
        drafts = torch.as_tensor(drafts)
    if drafts.ndim == 1:
        drafts = drafts.reshape(1, -1)
    if drafts.ndim != 2:
        raise ValueError("greedy verification drafts must be a 2D [batch, depth] tensor")
    drafts = drafts.to(torch.int64).contiguous()
    batch, depth = map(int, drafts.shape)
    if batch < 1:
        raise ValueError("greedy verification requires positive batch")
    width = depth + 1
    if isinstance(target_logits_per_rank, torch.Tensor):
        tensor = target_logits_per_rank
        if tensor.ndim == 2:
            ranks = [tensor.reshape(batch, width, tensor.shape[1])]
        elif tensor.ndim == 3:
            if int(tensor.shape[0]) == batch and int(tensor.shape[1]) == width:
                ranks = [tensor]
            elif int(tensor.shape[1]) == batch * width:
                ranks = [tensor[r].reshape(batch, width, tensor.shape[2])
                         for r in range(int(tensor.shape[0]))]
            else:
                raise ValueError("greedy verification target logits geometry is incompatible with drafts")
        elif tensor.ndim == 4:
            if int(tensor.shape[1]) != batch or int(tensor.shape[2]) != width:
                raise ValueError("greedy verification 4D target logits must be [world, batch, width, local]")
            ranks = [tensor[r] for r in range(int(tensor.shape[0]))]
        else:
            raise ValueError("greedy verification target logits must be 2D/3D/4D tensor or rank list")
    else:
        rank_list = list(target_logits_per_rank)
        if not rank_list:
            raise ValueError("greedy verification requires at least one rank")
        ranks = []
        for value in rank_list:
            if not isinstance(value, torch.Tensor):
                raise ValueError("greedy verification target rank logits must be tensors")
            if value.ndim == 3:
                if int(value.shape[0]) != batch or int(value.shape[1]) != width:
                    raise ValueError("greedy verification rank logits must be [batch, width, local]")
                ranks.append(value)
            elif value.ndim == 2:
                if int(value.shape[0]) != batch * width:
                    raise ValueError("greedy verification rank logits must cover batch * width rows")
                ranks.append(value.reshape(batch, width, value.shape[1]))
            else:
                raise ValueError("greedy verification rank logits must be 2D or 3D")
    if ranks and int(ranks[0].shape[0]) == 1 and batch > 1 and int(ranks[0].shape[1]) == width:
        ranks = [r.expand(batch, width, int(r.shape[2])).contiguous() for r in ranks]
    local = int(ranks[0].shape[2])
    if local < 1 or any(tuple(r.shape) != (batch, width, local) for r in ranks):
        raise ValueError("greedy verification target logits must share [batch, width, local] geometry")
    device = ranks[0].device
    if drafts.device != device:
        drafts = drafts.to(device=device)
    world = len(ranks)
    if token_limits is None:
        limits = torch.full((batch,), width, dtype=torch.int32, device=device)
    else:
        limits = _coupled_context_row(token_limits, batch, torch.int32, device, name="token_limits")
    if logical_vocab_size is not None:
        if type(logical_vocab_size) is not int or logical_vocab_size < 1:
            raise ValueError("greedy verification logical_vocab_size must be a positive integer")
    offsets = _coupled_token_offsets(world, local, vocab_offset_step)
    rank_scores = []
    for rank, logits in enumerate(ranks):
        scores = logits.to(torch.float32)
        token_ids = torch.arange(local, dtype=torch.int64, device=device) + offsets[rank]
        if logical_vocab_size is not None:
            valid_tok = token_ids < logical_vocab_size
            scores = torch.where(
                valid_tok[None, None, :], scores, torch.full_like(scores, -float("inf"))
            )
        rank_scores.append(scores)
    rows = batch * width
    flat_scores = [scores.reshape(rows, local) for scores in rank_scores]
    flat_max = torch.stack([s.max(dim=-1).values for s in flat_scores], dim=0).amax(dim=0).reshape(batch, width)
    flat_winners = _coupled_winner_across_ranks(flat_scores, offsets).reshape(batch, width)
    step_cols = torch.arange(width, dtype=torch.int32, device=device)
    active_steps = step_cols[None, :] < limits[:, None]
    vocab_bound = logical_vocab_size if logical_vocab_size is not None else max(offsets) + local
    finite_steps = (
        (flat_max > -float("inf"))
        & torch.isfinite(flat_max)
        & (flat_winners >= 0)
        & (flat_winners < vocab_bound)
    )
    valid = (limits >= 1) & (limits <= width) & ((~active_steps) | finite_steps).all(dim=1)
    target_winners = torch.where(valid[:, None], flat_winners, torch.full_like(flat_winners, -1))
    offered_raw = (limits.to(torch.int64) - 1).clamp(0, depth).to(torch.int32)
    offered = torch.where(valid, offered_raw, torch.zeros_like(offered_raw))
    accepted = torch.zeros((batch,), dtype=torch.int32, device=device)
    still = valid.clone()
    for step in range(depth):
        matches = still & (step < offered) & (target_winners[:, step] == drafts[:, step])
        accepted = torch.where(matches, torch.full_like(accepted, step + 1), accepted)
        still = matches
    proposed = torch.where(valid, accepted + 1, torch.zeros_like(accepted))
    column = torch.arange(width, dtype=torch.int32, device=device)
    emit = valid[:, None] & (column[None, :] <= accepted[:, None])
    token_ids = torch.where(emit, target_winners, torch.full_like(target_winners, -1))
    if depth > 0:
        k = torch.arange(depth, dtype=torch.int32, device=device)
        survival = torch.where(
            k[None, :] < accepted[:, None],
            torch.ones((batch, depth), dtype=torch.float32, device=device),
            torch.where(
                k[None, :] < offered[:, None],
                torch.zeros((batch, depth), dtype=torch.float32, device=device),
                torch.full((batch, depth), -1.0, dtype=torch.float32, device=device),
            ),
        )
        survival = torch.where(valid[:, None], survival, torch.full_like(survival, -1.0))
    else:
        survival = torch.empty((batch, 0), dtype=torch.float32, device=device)
    return {
        "token_ids": token_ids.contiguous(),
        "proposed_count": proposed.contiguous(),
        "accepted_drafts": accepted.contiguous(),
        "offered_drafts": offered.contiguous(),
        "target_winners": target_winners.contiguous(),
        "survival": survival.contiguous(),
        "valid": valid.contiguous(),
        "rng_increment": torch.zeros((batch,), dtype=torch.int64, device=device),
    }


def score_tiles_empty_rank_reference(
    logits_per_rank,
    *,
    temperature=0.0,
    seeds=None,
    positions=None,
    vocab_offset_step=None,
    noise_fn=None,
):
    """Pure-PyTorch reference for ``_score_tiles`` plus rank-summary reduction.

    Mirrors the hardened empty-rank behavior: all-``-inf`` local logits produce
    ``mass == 0.0`` for that rank and zero NaNs, while non-empty ranks retain
    exact global winner selection and safe normalization.
    """
    if isinstance(logits_per_rank, torch.Tensor):
        if logits_per_rank.ndim == 1:
            ranks = [logits_per_rank.reshape(1, -1)]
        elif logits_per_rank.ndim == 2:
            ranks = [logits_per_rank]
        elif logits_per_rank.ndim == 3:
            ranks = [logits_per_rank[r] for r in range(int(logits_per_rank.shape[0]))]
        else:
            raise ValueError("score_tiles_empty_rank_reference expects 1D/2D/3D logits")
    else:
        ranks = list(logits_per_rank)
    if not ranks:
        raise ValueError("score_tiles_empty_rank_reference requires at least one rank")
    ranks = [
        r.reshape(1, -1) if isinstance(r, torch.Tensor) and r.ndim == 1 else r
        for r in ranks
    ]
    if any(not isinstance(r, torch.Tensor) or r.ndim != 2 for r in ranks):
        raise ValueError("score_tiles_empty_rank_reference expects 2D [rows, local_vocab] logits per rank")
    rows = int(ranks[0].shape[0])
    local_vocab = int(ranks[0].shape[1])
    if rows < 1 or local_vocab < 1:
        raise ValueError("score_tiles_empty_rank_reference requires positive rows and vocabulary")
    device = ranks[0].device
    if any(tuple(r.shape) != (rows, local_vocab) or r.device != device for r in ranks):
        raise ValueError("score_tiles_empty_rank_reference requires matching rank logit geometry")

    def _row_tensor(value, dtype, default):
        if value is None:
            value = default
        if isinstance(value, torch.Tensor):
            if value.device != device:
                value = value.to(device=device)
            t = value.to(dtype=dtype)
        else:
            t = torch.as_tensor(value, dtype=dtype, device=device)
        if t.ndim == 0:
            t = t.reshape(1).expand(rows)
        if t.ndim != 1 or int(t.shape[0]) != rows:
            raise ValueError(f"rank score reference row parameter must have shape ({rows},)")
        return t

    temp = _row_tensor(temperature, torch.float32, 0.0)
    seeds_t = _row_tensor(seeds, torch.int64, 0)
    pos_t = _row_tensor(positions, torch.int64, 0)
    safe_temp = torch.where(temp > 0.0, temp, torch.ones_like(temp))
    step = local_vocab if vocab_offset_step is None else int(vocab_offset_step)
    world = len(ranks)
    raw_maximum = []
    raw_mass = []
    raw_mass2 = []
    choice_maxima = []
    local_winners = []
    values = []
    for rank, logits in enumerate(ranks):
        value = logits.to(torch.float32) / safe_temp[:, None]
        values.append(value)
        maximum = value.amax(dim=-1)
        stable_max = torch.where(torch.abs(maximum) < float("inf"), maximum, torch.zeros_like(maximum))
        exp_val = torch.where(
            value > -float("inf"), torch.exp(value - stable_max[:, None]), torch.zeros_like(value)
        )
        mass = exp_val.sum(dim=-1)
        mass2 = (exp_val * exp_val).sum(dim=-1)
        choice = value
        if bool((temp > 0.0).any()):
            token_ids = (
                torch.arange(local_vocab, dtype=torch.int64, device=device) + rank * step
            )
            fn = noise_fn
            if fn is None:
                from .vocabulary import cert_token_noise_cpu

                fn = cert_token_noise_cpu
            noise = fn(seeds_t[:, None], pos_t[:, None], token_ids[None, :])
            noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
            if noise.shape != (rows, local_vocab):
                noise = torch.broadcast_to(noise, (rows, local_vocab))
            choice = torch.where(temp[:, None] > 0.0, value + noise, value)
        choice_max, local_idx = choice.max(dim=-1)
        raw_maximum.append(maximum)
        raw_mass.append(mass)
        raw_mass2.append(mass2)
        choice_maxima.append(choice_max)
        local_winners.append(local_idx.to(torch.int64) + rank * step)

    maxima = torch.stack(raw_maximum, dim=0)
    masses = torch.stack(raw_mass, dim=0)
    choices = torch.stack(choice_maxima, dim=0)
    winners = torch.stack(local_winners, dim=0)
    global_maximum = maxima.amax(dim=0)
    origin = torch.where(
        torch.abs(global_maximum) < float("inf"),
        global_maximum,
        torch.zeros_like(global_maximum),
    )
    scale = torch.where(
        maxima > -float("inf"),
        torch.exp(maxima - origin[None, :]),
        torch.zeros_like(maxima),
    )
    total = (masses * scale).sum(dim=0)
    valid = (
        (torch.abs(global_maximum) < float("inf"))
        & (total > 0.0)
        & (total < float("inf"))
        & (rows > 0)
    )
    safe_total = torch.where(total > 0.0, total, torch.ones_like(total))
    winning_rank = choices.argmax(dim=0)
    row_arange = torch.arange(rows, device=device)
    winning_token = winners[winning_rank, row_arange]
    winner = torch.where(valid, winning_token, torch.full_like(winning_token, -1))
    probabilities = []
    local_mass = []
    for rank in range(world):
        value = values[rank]
        probability = torch.where(
            value > -float("inf"),
            torch.exp(value - origin[:, None]),
            torch.zeros_like(value),
        ) / safe_total[:, None]
        probability = torch.where(valid[:, None], probability, torch.zeros_like(probability))
        probabilities.append(probability)
        local_mass.append(probability.sum(dim=-1))
    local_mass_t = torch.stack(local_mass, dim=0)
    nan_count = 0
    for tensor in (
        maxima,
        masses,
        choices,
        scale,
        total,
        local_mass_t,
        *probabilities,
        winner.to(torch.float32),
    ):
        nan_count += int(torch.isnan(tensor).sum().item())
    return {
        "mass": local_mass_t,
        "local_mass": local_mass_t,
        "raw_mass": masses,
        "raw_mass2": torch.stack(raw_mass2, dim=0),
        "total_mass": total,
        "maximum": global_maximum,
        "origin": origin,
        "scale": scale,
        "winner": winner,
        "valid": valid,
        "probabilities": probabilities,
        "nan_count": nan_count,
    }


@triton.jit
def _prepare_proposal_step_gates(
    Limits,
    Valid,
    Tokens,
    Confidence,
    StepGates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    ACTIVE_STEPS: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    STEP_PAD: tl.constexpr,
    CAPACITY: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIVENESS: tl.constexpr = False,
):
    """Compute per-step proposal execution gates and clear inactive slots.

    When ``HAS_LIVENESS`` is set, non-live rows (``row >= LiveRows``, invalid
    or duplicate slots, generation mismatch, or ``Status != RUNNING``) are
    masked to zero limits (zero drafts) even if stale nonzero values remain in
    ``Limits``. Callers must still zero inactive ``token_limits`` passed to
    downstream verification so skipped proposal buffers are never read.
    """
    row = tl.arange(0, BATCH_PAD)
    step = tl.arange(0, STEP_PAD)
    row_ok = row < BATCH
    if HAS_LIVENESS:
        live_rows = tl.load(LiveRows)
        slot = tl.load(Slots + row, row_ok, other=-1).to(tl.int64)
        safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        selected = (
            row_ok
            & (row < live_rows)
            & (live_rows >= 0)
            & (live_rows <= BATCH)
            & (slot >= 0)
            & (slot < CAPACITY)
        )
        selected = selected & (
            tl.load(Generation + safe, row_ok, other=-1) == tl.load(Generations + row, row_ok, other=-2)
        )
        sharing = tl.sum((selected[None, :] & (slot[:, None] == slot[None, :])).to(tl.int32), 1)
        row_live = selected & (sharing <= 1) & (tl.load(Status + safe, row_ok, other=-1) == RUNNING)
    else:
        row_live = row_ok
    limits = tl.where(row_live, tl.load(Limits + row, row_ok, other=0), 0)
    drafts = tl.minimum(tl.maximum(limits - 1, 0), ACTIVE_STEPS)
    max_drafts = tl.max(tl.where(row_ok, drafts, 0), 0)
    gate_val = tl.where(step < max_drafts, 1, 0).to(tl.int32)
    # 4-int32 (16-byte) stride keeps every per-step gate view 16-byte aligned.
    tl.store(StepGates + step * 4, gate_val, step < ACTIVE_STEPS)
    inactive = row_ok[:, None] & (step[None, :] < WIDTH) & (step[None, :] >= drafts[:, None])
    idx = row[:, None] * WIDTH + step[None, :]
    tl.store(Valid + idx, False, mask=inactive)
    tl.store(Tokens + idx, 0, mask=inactive)
    if HAS_CONFIDENCE:
        tl.store(Confidence + idx, 0.0, mask=inactive)


@triton.jit
def _score_tiles(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    SampleIndices,
    SampleLimits,
    Gate,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    Requested=None,
    RawStats=None,
    Summary=None,
    ArrivalCounts=None,
    RowOffsets=None,
    RowMaskIndex=None,
    CompactMasks=None,
    async_mask_stride=1,
    LogprobsRequested=None,
    ConsumedTokens=None,
    RequestSeeds=None,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 1,
    PREFIX: tl.constexpr = 0,
    BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = False,
    RANK: tl.constexpr = 64,
    FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = False,
    STEP: tl.constexpr = 0,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    PRECOMPUTED_BIAS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    MARKOV_CHUNK: tl.constexpr = 64,
    HAS_GATE: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    RAW_TILES: tl.constexpr = 0,
    RAW_PAD: tl.constexpr = 0,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_SECOND_MAX: tl.constexpr = False,
    COUPLED_GUMBEL: tl.constexpr = False,
    COUPLE_TD: tl.constexpr = 0.8,
    EMIT_GPU_FENCE: tl.constexpr = True,
    HAS_ASYNC_GRAMMAR: tl.constexpr = False,
    HAS_ROW_OFFSETS: tl.constexpr = False,
    MAX_PACKED_ROWS: tl.constexpr = 1,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0) + (1 if HAS_SECOND_MAX else 0)
    SECOND_PARTIAL: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0)
    SECOND_MAX_WORD: tl.constexpr = _SECOND_MAX_WORD
    tile, lane_row = tl.program_id(0), tl.program_id(1)
    position = STEP if SAMPLE else lane_row % WIDTH
    request_row = lane_row if SAMPLE else lane_row // WIDTH
    partial = Partials + lane_row * PARTIAL_WORDS * BLOCKS + tile
    if not SAMPLE:
        # Early exit on inactive padded request rows (request_row >= LiveRows)
        # before loading logits/histogram/penalties or writing Probabilities.
        live_rows = tl.load(LiveRows)
        if (request_row >= live_rows) | (live_rows <= 0) | (live_rows > BATCH):
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_neutral_summary(Summary, lane_row, BLOCKS, RAW_TILES, HAS_SECOND_MAX)
                return
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            if HAS_SECOND_MAX:
                tl.store(partial + SECOND_PARTIAL * BLOCKS, -float("inf"))
            return
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + request_row)
        if position >= sample_limit:
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_neutral_summary(Summary, lane_row, BLOCKS, RAW_TILES, HAS_SECOND_MAX)
                return
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            if HAS_SECOND_MAX:
                tl.store(partial + SECOND_PARTIAL * BLOCKS, -float("inf"))
            if HAS_RAW_LSE:
                if _raw_logprob_requested(Requested, Slots, LiveRows, request_row, CAPACITY, BATCH):
                    raw_index = (lane_row * BLOCKS + tile) * 2
                    tl.store(RawStats + raw_index, -float("inf"))
                    tl.store(RawStats + raw_index + 1, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + request_row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_neutral_summary(Summary, lane_row, BLOCKS, RAW_TILES, HAS_SECOND_MAX)
                return
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            if HAS_SECOND_MAX:
                tl.store(partial + SECOND_PARTIAL * BLOCKS, -float("inf"))
            if HAS_RAW_LSE:
                if _raw_logprob_requested(Requested, Slots, LiveRows, request_row, CAPACITY, BATCH):
                    raw_index = (lane_row * BLOCKS + tile) * 2
                    tl.store(RawStats + raw_index, -float("inf"))
                    tl.store(RawStats + raw_index + 1, 0.0)
            return
    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present = (local_id < LOCAL) & (global_id < VOCAB)
    phys = tl.load(SampleIndices + lane_row) if HAS_INDICES else (request_row * WIDTH + position)
    if HAS_INDICES:
        value = tl.load(Logits + phys * logit_row_stride + local_id, present, other=0).to(tl.float32)
    else:
        value = tl.load(
            Logits + request_row * logit_row_stride + position * logit_step_stride + local_id, present, other=0
        ).to(tl.float32)
    if HAS_RAW_LSE:
        if _raw_logprob_requested(Requested, Slots, LiveRows, request_row, CAPACITY, BATCH):
            raw_max, raw_mass = _raw_tile_statistics(tl.where(present, value, -float("inf")))
            raw_index = (lane_row * BLOCKS + tile) * 2
            tl.store(RawStats + raw_index, raw_max)
            tl.store(RawStats + raw_index + 1, raw_mass)
    if MARKOV:
        USE_FULLROW_MARKOV: tl.constexpr = (
            (BLOCK == 64 or BLOCK == 128 or BLOCK == 256)
            and (RANK == 64 or RANK == 128 or RANK == 256)
        )
        if PRECOMPUTED_BIAS:
            # Tensor-core tiled bias [BATCH, LOCAL] computed once per step over the FP8 Markov head.
            value += tl.load(Embedding + request_row * LOCAL + local_id, present, other=0.0)
        else:
            if STAGED:
                # ``Embedding`` is the [rows, RANK] copy _stage_markov_rows made of each request's
                # predecessor row for this step; same BF16 values, read from VRAM instead of once per tile from the table.
                markov_row = request_row
            else:
                predecessor = tl.load(Pending + request_row) if STEP == 0 else tl.load(Drafts + request_row * DRAFTS + STEP - 1)
                markov_row = tl.minimum(tl.maximum(predecessor, 0), VOCAB - 1)
            if USE_FULLROW_MARKOV:
                valid_local = tl.minimum(LOCAL, tl.maximum(VOCAB - vocab_offset, 0))
                value += _transition_bias_fullrow(
                    Embedding, Head, HeadScale, markov_row, tile, local_id, present,
                    valid_local, RANK, BLOCK, FP8,
                )
            else:
                value += _transition_bias(
                    Embedding, Head, HeadScale, markov_row, local_id, present, RANK, MARKOV_CHUNK, BLOCK, FP8
                )
    slot = tl.minimum(tl.maximum(tl.load(Slots + request_row).to(tl.int64), 0), CAPACITY - 1)
    temperature = tl.load(Params + slot * PARAMETERS)
    repeat = tl.load(Params + slot * PARAMETERS + 3)
    presence = tl.load(Params + slot * PARAMETERS + 4)
    frequency = tl.load(Params + slot * PARAMETERS + 5)
    coupled_eligible = tl.full((), 0, tl.int1)
    if COUPLED_GUMBEL and SAMPLE:
        top_p_val = tl.load(Params + slot * PARAMETERS + 1)
        min_p_val = tl.load(Params + slot * PARAMETERS + 2)
        if TopK is not None:
            top_k_val = tl.load(TopK + slot)
        else:
            top_k_val = tl.full((), 0, tl.int32)
        if LogprobsRequested is not None:
            logprobs_flag = tl.load(LogprobsRequested + slot) != 0
        else:
            logprobs_flag = tl.full((), 0, tl.int1) != 0
        grammar_on = tl.load(GrammarEnabled + slot) != 0
        if HAS_ASYNC_GRAMMAR:
            packed_row_e = (
                tl.load(RowOffsets + request_row).to(tl.int64)
                if HAS_ROW_OFFSETS
                else (request_row.to(tl.int64) * WIDTH)
            ) + position.to(tl.int64)
            rmi_e = tl.load(
                RowMaskIndex + packed_row_e,
                (packed_row_e >= 0) & (packed_row_e < MAX_PACKED_ROWS),
                other=-1,
            ).to(tl.int64)
            grammar_on = grammar_on | (rmi_e >= 0)
        temp_finite = (temperature == temperature) & (tl.abs(temperature) < float("inf"))
        neutral_params = (
            (repeat == 1.0)
            & (presence.to(tl.int32, bitcast=True) == 0)
            & (frequency.to(tl.int32, bitcast=True) == 0)
        )
        coupled_eligible = (
            temp_finite
            & (temperature > 0.0)
            & (top_p_val == 1.0)
            & ((top_k_val == 0) | (top_k_val == -1))
            & (min_p_val == 0.0)
            & neutral_params
            & (~grammar_on)
            & (~logprobs_flag)
        )
    if (repeat != 1) | (presence.to(tl.int32, bitcast=True) != 0) | (frequency.to(tl.int32, bitcast=True) != 0):
        count = tl.load(Histogram + slot * hist_stride + global_id, present, other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < position:
                count += (global_id == tl.load(Drafts + request_row * DRAFTS + preceding)).to(tl.int32)
        repeated = tl.where(value > 0, tl.div_rn(value, repeat), value * repeat)
        value = tl.where(count > 0, repeated, value)
        value -= (count > 0).to(tl.float32) * presence
        value -= count.to(tl.float32) * frequency
    raw_value = value
    safe_temperature = tl.where(temperature > 0, temperature, 1.0)
    value = tl.div_rn(value, safe_temperature)
    if HAS_ASYNC_GRAMMAR:
        packed_row = (
            tl.load(RowOffsets + request_row).to(tl.int64)
            if HAS_ROW_OFFSETS
            else (request_row.to(tl.int64) * WIDTH)
        ) + position.to(tl.int64)
        row_mask_idx = tl.load(
            RowMaskIndex + packed_row,
            (packed_row >= 0) & (packed_row < MAX_PACKED_ROWS),
            other=-1,
        ).to(tl.int64)
        if row_mask_idx >= 0:
            allowed = tl.load(
                CompactMasks + row_mask_idx * async_mask_stride + global_id // 32,
                present & (row_mask_idx < MAX_PACKED_ROWS), other=0,
            )
            present &= ((allowed >> (global_id % 32)) & 1) != 0
        elif tl.load(GrammarEnabled + slot) != 0:
            allowed = tl.load(Grammar + slot * mask_stride + global_id // 32, present, other=0)
            present &= ((allowed >> (global_id % 32)) & 1) != 0
    elif tl.load(GrammarEnabled + slot) != 0:
        allowed = tl.load(Grammar + slot * mask_stride + global_id // 32, present, other=0)
        present &= ((allowed >> (global_id % 32)) & 1) != 0
    value = tl.where(present, value, -float("inf"))
    raw_value = tl.where(present, raw_value, -float("inf"))
    invalid = tl.sum(((value != value) | (value == float("inf"))).to(tl.int32), 0) != 0
    if tile == 0:
        invalid |= ~_row_live(Slots, Generations, LiveRows, Generation, Status, request_row, CAPACITY, BATCH, RUNNING)
    if not SAMPLE and TopK is not None:
        top_k = tl.load(TopK + slot)
        invalid |= (top_k > 0) & (top_k < VOCAB)
        invalid |= (tl.load(Params + slot * PARAMETERS + 1) != 1) | (tl.load(Params + slot * PARAMETERS + 2) != 0)
    maximum = tl.max(value, 0)
    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    exp_val = tl.where(value > -float("inf"), tl.exp(value - stable_max), 0.0)
    mass = tl.sum(exp_val, 0)
    if HAS_CONFIDENCE:
        mass2 = tl.sum(exp_val * exp_val, 0)
    choice = value
    if SAMPLE:
        if COUPLED_GUMBEL:
            inv_td = tl.div_rn(1.0, safe_temperature * COUPLE_TD)
            request_seed = tl.load(RequestSeeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
            consumed = tl.load(ConsumedTokens + slot).to(tl.int64)
            coupled_noise = _token_noise(request_seed, consumed + STEP, global_id)
            coupled_choice = raw_value * inv_td + coupled_noise
            if temperature > 0:
                default_noise = _token_noise(
                    tl.load(Seeds + request_row), tl.load(Offsets + request_row) + 4 * STEP, global_id
                )
                default_choice = value + default_noise
            else:
                default_choice = value
            choice = tl.where(coupled_eligible, coupled_choice, default_choice)
        else:
            if temperature > 0:
                choice += _token_noise(tl.load(Seeds + request_row), tl.load(Offsets + request_row) + 4 * STEP, global_id)
    winner = tl.argmax(choice, 0, tie_break_left=True)
    if HAS_SECOND_MAX:
        local_block_ids = tl.arange(0, BLOCK)
        tile_argmax = tl.argmax(value, 0, tie_break_left=True)
        tile_second = tl.max(
            tl.where(local_block_ids != tile_argmax, value, -float("inf")), 0
        )
    # Scores are consumed before this same region becomes retained probabilities.
    tl.store(Probabilities + phys * LOCAL + local_id, value, local_id < LOCAL)
    tl.store(partial, maximum)
    tl.store(partial + BLOCKS, mass)
    tl.store(partial + 2 * BLOCKS, tl.max(choice, 0))
    tl.store(partial + 3 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + winner).to(tl.float32))
    tl.store(partial + 4 * BLOCKS, invalid.to(tl.float32))
    if HAS_CONFIDENCE:
        tl.store(partial + 5 * BLOCKS, mass2)
    if HAS_SECOND_MAX:
        tl.store(partial + SECOND_PARTIAL * BLOCKS, tile_second)
    if FUSE_SUMMARY:
        _gpu_release_fence(EMIT_GPU_FENCE)
        tl.debug_barrier()
        arrived = tl.atomic_add(ArrivalCounts + lane_row, 1, sem="acq_rel", scope="gpu")
        if arrived == BLOCKS - 1:
            tl.atomic_xchg(ArrivalCounts + lane_row, 0, sem="release", scope="gpu")
            _gpu_acquire_fence(EMIT_GPU_FENCE)
            _reduce_row_summary_cg(
                Partials,
                Summary,
                RawStats,
                Requested,
                Slots,
                LiveRows,
                lane_row,
                BLOCKS,
                SUMMARY_PAD,
                WIDTH,
                CAPACITY,
                BATCH,
                RAW_TILES,
                RAW_PAD,
                HAS_CONFIDENCE,
                HAS_SECOND_MAX,
            )


@triton.jit
def _score_tiles_markov_batched(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    Gate,
    Summary,
    ArrivalCounts,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    LogprobsRequested=None,
    ConsumedTokens=None,
    RequestSeeds=None,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 1,
    PREFIX: tl.constexpr = 0,
    BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = False,
    RANK: tl.constexpr = 64,
    FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = False,
    STEP: tl.constexpr = 0,
    BLOCK: tl.constexpr = 256,
    ROWS_PER_CTA: tl.constexpr = 1,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    OPT_BATCHED_SUMMARY: tl.constexpr = True,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_SECOND_MAX: tl.constexpr = False,
    COUPLED_GUMBEL: tl.constexpr = False,
    COUPLE_TD: tl.constexpr = 0.8,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Multi-row 2D-vectorized Tensor-Core Markov proposal scorer sharing Head loads across ROWS_PER_CTA requests."""
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0) + (1 if HAS_SECOND_MAX else 0)
    SECOND_PARTIAL: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0)
    tile = tl.program_id(0)
    r_base = tl.program_id(1) * ROWS_PER_CTA
    cols = tl.arange(0, 16)
    r_idx = tl.minimum(r_base + cols, BATCH - 1)
    r_valid = (cols < ROWS_PER_CTA) & (r_base + cols < BATCH)
    if HAS_LIMITS:
        row_limits = tl.load(Limits + r_idx, r_valid, other=0)
        row_active = r_valid & (STEP < row_limits - 1)
        any_active = tl.sum(row_active.to(tl.int32), 0) != 0
        if not any_active:
            if FUSE_SUMMARY:
                if tile == 0:
                    word = tl.arange(0, _WORDS)
                    neutral = tl.where(
                        word == 0,
                        -float("inf"),
                        tl.where(
                            word == 1,
                            0.0,
                            tl.where(
                                word == 2,
                                -float("inf"),
                                tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                            ),
                        ),
                    )
                    if HAS_SECOND_MAX:
                        neutral = tl.where(word == _SECOND_MAX_WORD, -float("inf"), neutral)
                    tl.store(
                        Summary + r_idx[:, None] * _WORDS + word[None, :],
                        tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                        tl.broadcast_to(r_valid[:, None], (16, _WORDS)),
                    )
            else:
                part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
                tl.store(part_ptrs, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 2 * BLOCKS, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + 3 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 4 * BLOCKS, tl.full((16,), 1.0, tl.float32), r_valid)
                if HAS_CONFIDENCE:
                    tl.store(part_ptrs + 5 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                if HAS_SECOND_MAX:
                    tl.store(
                        part_ptrs + SECOND_PARTIAL * BLOCKS,
                        tl.full((16,), -float("inf"), tl.float32),
                        r_valid,
                    )
            return
    else:
        row_active = r_valid

    raw_slots = tl.load(Slots + r_idx, r_valid, other=0)
    slots = tl.minimum(tl.maximum(raw_slots, 0), CAPACITY - 1)
    invalid_live = tl.zeros((16,), dtype=tl.int1)
    if BATCH >= 16:
        if tile == 0:
            live_rows = tl.load(LiveRows)
            live_ok = (live_rows >= 0) & (live_rows <= BATCH)
            my_sel = (
                r_valid
                & live_ok
                & (r_idx < live_rows)
                & (raw_slots >= 0)
                & (raw_slots < CAPACITY)
                & (tl.load(Generation + slots, r_valid, other=-1) == tl.load(Generations + r_idx, r_valid, other=-2))
            )
            sharing = tl.zeros((16,), dtype=tl.int32)
            for o_base in tl.static_range(0, BATCH, 16):
                o_idx = tl.minimum(o_base + cols, BATCH - 1)
                o_valid = (o_base + cols) < BATCH
                o_slot = tl.load(Slots + o_idx, o_valid, other=-1)
                o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
                o_sel = (
                    o_valid
                    & live_ok
                    & (o_idx < live_rows)
                    & (o_slot >= 0)
                    & (o_slot < CAPACITY)
                    & (tl.load(Generation + o_safe, o_valid, other=-1) == tl.load(Generations + o_idx, o_valid, other=-2))
                )
                sharing += tl.sum((o_sel[:, None] & (o_slot[:, None] == raw_slots[None, :])).to(tl.int32), axis=0)
            row_live = my_sel & (sharing <= 1) & (tl.load(Status + slots, r_valid, other=-1) == RUNNING)
            invalid_live = ~row_live

    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present_base = (local_id < LOCAL) & (global_id < VOCAB)

    if STAGED:
        embed_row_off = r_idx * RANK
    else:
        if STEP == 0:
            preds = tl.load(Pending + r_idx, r_valid, other=0)
        else:
            preds = tl.load(Drafts + r_idx * DRAFTS + STEP - 1, r_valid, other=0)
        embed_row_off = tl.minimum(tl.maximum(preds, 0), VOCAB - 1).to(tl.int64) * RANK

    acc = tl.zeros((BLOCK, 16), dtype=tl.float32)
    for start in range(0, RANK, 64):
        col_k = start + tl.arange(0, 64)
        w = tl.load(
            Head + local_id[:, None] * RANK + col_k[None, :],
            present_base[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        e = tl.load(
            Embedding + embed_row_off[None, :] + col_k[:, None],
            r_valid[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(w, e, acc, out_dtype=tl.float32)

    if FP8:
        scale = tl.load(HeadScale + local_id, present_base, other=0.0).to(tl.float32)
        acc = acc * scale[:, None]

    logits_ptrs = (
        Logits
        + r_idx[None, :].to(tl.int64) * logit_row_stride
        + STEP * logit_step_stride
        + local_id[:, None]
    )
    value = tl.load(logits_ptrs, present_base[:, None] & row_active[None, :], other=0.0).to(tl.float32) + acc

    params_base = Params + slots * PARAMETERS
    temperature = tl.load(params_base, row_active, other=1.0)
    repeat = tl.load(params_base + 3, row_active, other=1.0)
    presence = tl.load(params_base + 4, row_active, other=0.0)
    frequency = tl.load(params_base + 5, row_active, other=0.0)
    has_penalty = row_active & (
        (repeat != 1.0)
        | (presence.to(tl.int32, bitcast=True) != 0)
        | (frequency.to(tl.int32, bitcast=True) != 0)
    )
    if tl.sum(has_penalty.to(tl.int32), 0) != 0:
        hist_ptrs = Histogram + slots[None, :].to(tl.int64) * hist_stride + global_id[:, None]
        count = tl.load(hist_ptrs, present_base[:, None] & has_penalty[None, :], other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < STEP:
                prev_tok = tl.load(Drafts + r_idx * DRAFTS + preceding, has_penalty, other=-1)
                count += (global_id[:, None] == prev_tok[None, :]).to(tl.int32)
        inv_repeat = tl.div_rn(1.0, repeat)
        repeated = tl.where(value > 0, value * inv_repeat[None, :], value * repeat[None, :])
        penalized = tl.where(count > 0, repeated, value)
        penalized -= (count > 0).to(tl.float32) * presence[None, :]
        penalized -= count.to(tl.float32) * frequency[None, :]
        value = tl.where(has_penalty[None, :], penalized, value)

    raw_value = value
    safe_temp = tl.where(temperature > 0, temperature, 1.0)
    inv_temp = tl.div_rn(1.0, safe_temp)
    value = value * inv_temp[None, :]
    coupled_eligible = tl.zeros((16,), dtype=tl.int1)
    if COUPLED_GUMBEL and SAMPLE:
        top_p_val = tl.load(params_base + 1, row_active, other=1.0)
        min_p_val = tl.load(params_base + 2, row_active, other=0.0)
        if TopK is not None:
            top_k_val = tl.load(TopK + slots, row_active, other=0)
        else:
            top_k_val = tl.zeros((16,), dtype=tl.int32)
        if LogprobsRequested is not None:
            logprobs_flag = tl.load(LogprobsRequested + slots, row_active, other=0) != 0
        else:
            logprobs_flag = tl.zeros((16,), dtype=tl.int1)
        grammar_on = tl.load(GrammarEnabled + slots, row_active, other=0) != 0
        temp_finite = (temperature == temperature) & (tl.abs(temperature) < float("inf"))
        neutral_params = (
            (repeat == 1.0)
            & (presence.to(tl.int32, bitcast=True) == 0)
            & (frequency.to(tl.int32, bitcast=True) == 0)
        )
        coupled_eligible = (
            row_active
            & temp_finite
            & (temperature > 0.0)
            & (top_p_val == 1.0)
            & ((top_k_val == 0) | (top_k_val == -1))
            & (min_p_val == 0.0)
            & neutral_params
            & (~grammar_on)
            & (~logprobs_flag)
        )

    present = tl.broadcast_to(present_base[:, None], (BLOCK, 16))
    gram_on = row_active & (tl.load(GrammarEnabled + slots, row_active, other=0) != 0)
    if tl.sum(gram_on.to(tl.int32), 0) != 0:
        gram_ptrs = Grammar + slots[None, :].to(tl.int64) * mask_stride + (global_id // 32)[:, None]
        allowed = tl.load(gram_ptrs, present_base[:, None] & gram_on[None, :], other=0)
        bit_ok = ((allowed >> (global_id % 32)[:, None]) & 1) != 0
        present = present & tl.where(gram_on[None, :], bit_ok, True)

    value = tl.where(present, value, -float("inf"))
    raw_value = tl.where(present, raw_value, -float("inf"))
    prob_ptrs = Probabilities + (r_idx[None, :].to(tl.int64) * WIDTH + STEP) * LOCAL + local_id[:, None]
    tl.store(prob_ptrs, value, (local_id[:, None] < LOCAL) & row_active[None, :], cache_modifier=".cs")

    invalid = tl.sum(((value != value) | (value == float("inf"))).to(tl.int32), axis=0) != 0
    if BATCH >= 16:
        invalid = invalid | invalid_live
    else:
        if tile == 0:
            live_rows = tl.load(LiveRows)
            live_ok = (live_rows >= 0) & (live_rows <= BATCH)
            my_sel = (
                r_valid
                & live_ok
                & (r_idx < live_rows)
                & (raw_slots >= 0)
                & (raw_slots < CAPACITY)
                & (tl.load(Generation + slots, r_valid, other=-1) == tl.load(Generations + r_idx, r_valid, other=-2))
            )
            sharing = tl.zeros((16,), dtype=tl.int32)
            for o_base in tl.static_range(0, BATCH, 16):
                o_idx = tl.minimum(o_base + cols, BATCH - 1)
                o_valid = (o_base + cols) < BATCH
                o_slot = tl.load(Slots + o_idx, o_valid, other=-1)
                o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
                o_sel = (
                    o_valid
                    & live_ok
                    & (o_idx < live_rows)
                    & (o_slot >= 0)
                    & (o_slot < CAPACITY)
                    & (tl.load(Generation + o_safe, o_valid, other=-1) == tl.load(Generations + o_idx, o_valid, other=-2))
                )
                sharing += tl.sum((o_sel[:, None] & (o_slot[:, None] == raw_slots[None, :])).to(tl.int32), axis=0)
            row_live = my_sel & (sharing <= 1) & (tl.load(Status + slots, r_valid, other=-1) == RUNNING)
            invalid = invalid | (~row_live)
    if not SAMPLE:
        top_k = tl.load(TopK + slots, row_active, other=0)
        invalid = invalid | ((top_k > 0) & (top_k < VOCAB))
        invalid = invalid | (tl.load(params_base + 1, row_active, other=1.0) != 1) | (
            tl.load(params_base + 2, row_active, other=0.0) != 0
        )

    maximum = tl.max(value, axis=0)
    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    exp_val = tl.where(value > -float("inf"), tl.exp(value - stable_max[None, :]), 0.0)
    mass = tl.sum(exp_val, axis=0)
    if HAS_CONFIDENCE:
        mass2 = tl.sum(exp_val * exp_val, axis=0)
    if SAMPLE:
        stochastic = row_active & (temperature > 0)
        if tl.sum(stochastic.to(tl.int32), 0) != 0:
            seeds = tl.load(Seeds + r_idx, row_active, other=0)
            offsets = tl.load(Offsets + r_idx, row_active, other=0) + 4 * STEP
            noise = _token_noise(
                tl.broadcast_to(seeds[None, :], (BLOCK, 16)),
                tl.broadcast_to(offsets[None, :], (BLOCK, 16)),
                tl.broadcast_to(global_id[:, None], (BLOCK, 16)),
            )
            if COUPLED_GUMBEL:
                req_seeds = tl.load(RequestSeeds + slots, r_valid, other=0).to(tl.int64) ^ _TARGET_DOMAIN
                consumed = tl.load(ConsumedTokens + slots, r_valid, other=0).to(tl.int64) + STEP
                coupled_noise = _token_noise(
                    tl.broadcast_to(req_seeds[None, :], (BLOCK, 16)),
                    tl.broadcast_to(consumed[None, :], (BLOCK, 16)),
                    tl.broadcast_to(global_id[:, None], (BLOCK, 16)),
                )
                inv_td = tl.div_rn(1.0, safe_temp * COUPLE_TD)
                coupled_choice = raw_value * inv_td[None, :] + coupled_noise
                default_choice = tl.where(stochastic[None, :], value + noise, value)
                choice = tl.where(coupled_eligible[None, :], coupled_choice, default_choice)
            else:
                choice = tl.where(stochastic[None, :], value + noise, value)
        else:
            choice = value
    else:
        choice = value
    if HAS_SECOND_MAX:
        local_block_ids = tl.arange(0, BLOCK)
        tile_argmax = tl.argmax(value, axis=0, tie_break_left=True)
        tile_second = tl.max(
            tl.where(local_block_ids[:, None] != tile_argmax[None, :], value, -float("inf")), axis=0
        )
    choice_max, winner = tl.max(choice, axis=0, return_indices=True, return_indices_tie_break_left=True)

    part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
    out_max = tl.where(row_active, maximum, -float("inf"))
    out_mass = tl.where(row_active, mass, 0.0)
    out_cmax = tl.where(row_active, choice_max, -float("inf"))
    out_win = tl.where(row_active, (vocab_offset + tile * BLOCK + winner).to(tl.float32), 0.0)
    out_inv = tl.where(row_active, invalid.to(tl.float32), 1.0)
    part_mask = row_active if FUSE_SUMMARY else r_valid
    tl.store(part_ptrs, out_max, part_mask)
    tl.store(part_ptrs + BLOCKS, out_mass, part_mask)
    tl.store(part_ptrs + 2 * BLOCKS, out_cmax, part_mask)
    tl.store(part_ptrs + 3 * BLOCKS, out_win, part_mask)
    tl.store(part_ptrs + 4 * BLOCKS, out_inv, part_mask)
    if HAS_CONFIDENCE:
        out_mass2 = tl.where(row_active, mass2, 0.0)
        tl.store(part_ptrs + 5 * BLOCKS, out_mass2, part_mask)
    if HAS_SECOND_MAX:
        out_second = tl.where(row_active, tile_second, -float("inf"))
        tl.store(part_ptrs + SECOND_PARTIAL * BLOCKS, out_second, part_mask)

    if FUSE_SUMMARY:
        if HAS_LIMITS and tile == 0:
            inactive_mask = r_valid & (~row_active)
            if tl.sum(inactive_mask.to(tl.int32), 0) != 0:
                word = tl.arange(0, _WORDS)
                neutral = tl.where(
                    word == 0,
                    -float("inf"),
                    tl.where(
                        word == 1,
                        0.0,
                        tl.where(
                            word == 2,
                            -float("inf"),
                            tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                        ),
                    ),
                )
                if HAS_SECOND_MAX:
                    neutral = tl.where(word == _SECOND_MAX_WORD, -float("inf"), neutral)
                tl.store(
                    Summary + r_idx[:, None] * _WORDS + word[None, :],
                    tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                    tl.broadcast_to(inactive_mask[:, None], (16, _WORDS)),
                )
        _gpu_release_fence(EMIT_GPU_FENCE)
        tl.debug_barrier()
        if OPT_BATCHED_SUMMARY:
            group_id = tl.program_id(1)
            arrived = tl.atomic_add(ArrivalCounts + group_id, 1, sem="acq_rel", scope="gpu")
            if arrived == BLOCKS - 1:
                tl.atomic_xchg(ArrivalCounts + group_id, 0, sem="release", scope="gpu")
                _gpu_acquire_fence(EMIT_GPU_FENCE)
                _reduce_rows_summary_cg_2d(
                    Partials,
                    Summary,
                    Limits,
                    r_base,
                    BLOCKS,
                    SUMMARY_PAD,
                    ROWS_PER_CTA,
                    BATCH,
                    STEP,
                    HAS_LIMITS,
                    HAS_CONFIDENCE,
                    HAS_SECOND_MAX,
                )
        else:
            arrived = tl.atomic_add(ArrivalCounts + r_idx, 1, mask=row_active, sem="acq_rel", scope="gpu")
            done = row_active & (arrived == BLOCKS - 1)
            done_bits = tl.sum(tl.where(done, 1 << cols, 0), 0)
            if done_bits != 0:
                tl.atomic_xchg(ArrivalCounts + r_idx, 0, mask=done, sem="release", scope="gpu")
                _gpu_acquire_fence(EMIT_GPU_FENCE)
                for i in range(ROWS_PER_CTA):
                    if (done_bits & (1 << i)) != 0:
                        _reduce_row_summary_cg(
                            Partials,
                            Summary,
                            None,
                            None,
                            None,
                            None,
                            r_base + i,
                            BLOCKS,
                            SUMMARY_PAD,
                            WIDTH,
                            CAPACITY,
                            BATCH,
                            0,
                            0,
                            HAS_CONFIDENCE,
                            HAS_SECOND_MAX,
                        )


@triton.jit
def _score_tiles_markov_batched_t(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    Gate,
    Summary,
    ArrivalCounts,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    LogprobsRequested=None,
    ConsumedTokens=None,
    RequestSeeds=None,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 1,
    PREFIX: tl.constexpr = 0,
    BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = False,
    RANK: tl.constexpr = 64,
    FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = False,
    STEP: tl.constexpr = 0,
    BLOCK: tl.constexpr = 256,
    ROWS_PER_CTA: tl.constexpr = 1,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    OPT_BATCHED_SUMMARY: tl.constexpr = True,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_SECOND_MAX: tl.constexpr = False,
    COUPLED_GUMBEL: tl.constexpr = False,
    COUPLE_TD: tl.constexpr = 0.8,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Transposed ``(16, BLOCK=128)`` Tensor-Core Markov proposal scorer (OPT=3).

    Uses ``tl.dot(e, tl.trans(w))`` so ``Logits``, ``Probabilities``, ``Histogram``, and ``Grammar``
    accesses are 100% coalesced along the inner vocab dimension, ``axis=1`` reductions are warp-local
    (zero shared-memory reduction barriers), and hoisted ``tile==0`` liveness + int32 indexing keep
    stack usage strictly 0 B across all specializations.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0) + (1 if HAS_SECOND_MAX else 0)
    SECOND_PARTIAL: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0)
    tile = tl.program_id(0)
    r_base = tl.program_id(1) * ROWS_PER_CTA
    rows = tl.arange(0, 16)
    r_idx = tl.minimum(r_base + rows, BATCH - 1)
    r_valid = (rows < ROWS_PER_CTA) & (r_base + rows < BATCH)
    if HAS_LIMITS:
        row_limits = tl.load(Limits + r_idx, r_valid, other=0)
        row_active = r_valid & (STEP < row_limits - 1)
        any_active = tl.sum(row_active.to(tl.int32), 0) != 0
        if not any_active:
            if FUSE_SUMMARY:
                if tile == 0:
                    word = tl.arange(0, _WORDS)
                    neutral = tl.where(
                        word == 0,
                        -float("inf"),
                        tl.where(
                            word == 1,
                            0.0,
                            tl.where(
                                word == 2,
                                -float("inf"),
                                tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                            ),
                        ),
                    )
                    if HAS_SECOND_MAX:
                        neutral = tl.where(word == _SECOND_MAX_WORD, -float("inf"), neutral)
                    tl.store(
                        Summary + r_idx[:, None] * _WORDS + word[None, :],
                        tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                        tl.broadcast_to(r_valid[:, None], (16, _WORDS)),
                    )
            else:
                part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
                tl.store(part_ptrs, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 2 * BLOCKS, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + 3 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 4 * BLOCKS, tl.full((16,), 1.0, tl.float32), r_valid)
                if HAS_CONFIDENCE:
                    tl.store(part_ptrs + 5 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                if HAS_SECOND_MAX:
                    tl.store(
                        part_ptrs + SECOND_PARTIAL * BLOCKS,
                        tl.full((16,), -float("inf"), tl.float32),
                        r_valid,
                    )
            return
    else:
        row_active = r_valid

    raw_slots = tl.load(Slots + r_idx, r_valid, other=0)
    slots = tl.minimum(tl.maximum(raw_slots, 0), CAPACITY - 1)
    invalid_live = tl.zeros((16,), dtype=tl.int1)
    if tile == 0:
        live_rows = tl.load(LiveRows)
        live_ok = (live_rows >= 0) & (live_rows <= BATCH)
        my_sel = (
            r_valid
            & live_ok
            & (r_idx < live_rows)
            & (raw_slots >= 0)
            & (raw_slots < CAPACITY)
            & (tl.load(Generation + slots, r_valid, other=-1) == tl.load(Generations + r_idx, r_valid, other=-2))
        )
        sharing = tl.zeros((16,), dtype=tl.int32)
        for o_base in tl.static_range(0, BATCH, 16):
            o_idx = tl.minimum(o_base + rows, BATCH - 1)
            o_valid = (o_base + rows) < BATCH
            o_slot = tl.load(Slots + o_idx, o_valid, other=-1)
            o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
            o_sel = (
                o_valid
                & live_ok
                & (o_idx < live_rows)
                & (o_slot >= 0)
                & (o_slot < CAPACITY)
                & (tl.load(Generation + o_safe, o_valid, other=-1) == tl.load(Generations + o_idx, o_valid, other=-2))
            )
            sharing += tl.sum((o_sel[:, None] & (o_slot[:, None] == raw_slots[None, :])).to(tl.int32), axis=0)
        row_live = my_sel & (sharing <= 1) & (tl.load(Status + slots, r_valid, other=-1) == RUNNING)
        invalid_live = ~row_live

    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present_base = (local_id < LOCAL) & (global_id < VOCAB)

    if STAGED:
        embed_row_off = r_idx * RANK
    else:
        if STEP == 0:
            preds = tl.load(Pending + r_idx, r_valid, other=0)
        else:
            preds = tl.load(Drafts + r_idx * DRAFTS + STEP - 1, r_valid, other=0)
        embed_row_off = tl.minimum(tl.maximum(preds, 0), VOCAB - 1).to(tl.int64) * RANK

    acc = tl.zeros((16, BLOCK), dtype=tl.float32)
    for start in range(0, RANK, 64):
        col_k = start + tl.arange(0, 64)
        e = tl.load(
            Embedding + embed_row_off[:, None] + col_k[None, :],
            r_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w = tl.load(
            Head + local_id[:, None] * RANK + col_k[None, :],
            present_base[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        acc = tl.dot(e, tl.trans(w), acc, out_dtype=tl.float32)

    if FP8:
        scale = tl.load(HeadScale + local_id, present_base, other=0.0).to(tl.float32)
        acc = acc * scale[None, :]

    logits_ptrs = (
        Logits
        + r_idx[:, None].to(tl.int64) * logit_row_stride
        + STEP * logit_step_stride
        + local_id[None, :]
    )
    value = tl.load(logits_ptrs, row_active[:, None] & present_base[None, :], other=0.0).to(tl.float32) + acc

    params_base = Params + slots * PARAMETERS
    temperature = tl.load(params_base, row_active, other=1.0)
    repeat = tl.load(params_base + 3, row_active, other=1.0)
    presence = tl.load(params_base + 4, row_active, other=0.0)
    frequency = tl.load(params_base + 5, row_active, other=0.0)
    has_penalty = row_active & (
        (repeat != 1.0)
        | (presence.to(tl.int32, bitcast=True) != 0)
        | (frequency.to(tl.int32, bitcast=True) != 0)
    )
    if tl.sum(has_penalty.to(tl.int32), 0) != 0:
        hist_ptrs = Histogram + slots[:, None].to(tl.int64) * hist_stride + global_id[None, :]
        count = tl.load(hist_ptrs, has_penalty[:, None] & present_base[None, :], other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < STEP:
                prev_tok = tl.load(Drafts + r_idx * DRAFTS + preceding, has_penalty, other=-1)
                count += (global_id[None, :] == prev_tok[:, None]).to(tl.int32)
        inv_repeat = tl.div_rn(1.0, repeat)
        repeated = tl.where(value > 0, value * inv_repeat[:, None], value * repeat[:, None])
        penalized = tl.where(count > 0, repeated, value)
        penalized -= (count > 0).to(tl.float32) * presence[:, None]
        penalized -= count.to(tl.float32) * frequency[:, None]
        value = tl.where(has_penalty[:, None], penalized, value)

    raw_value = value
    safe_temp = tl.where(temperature > 0, temperature, 1.0)
    inv_temp = tl.div_rn(1.0, safe_temp)
    value = value * inv_temp[:, None]
    coupled_eligible = tl.zeros((16,), dtype=tl.int1)
    if COUPLED_GUMBEL and SAMPLE:
        top_p_val = tl.load(params_base + 1, row_active, other=1.0)
        min_p_val = tl.load(params_base + 2, row_active, other=0.0)
        if TopK is not None:
            top_k_val = tl.load(TopK + slots, row_active, other=0)
        else:
            top_k_val = tl.zeros((16,), dtype=tl.int32)
        if LogprobsRequested is not None:
            logprobs_flag = tl.load(LogprobsRequested + slots, row_active, other=0) != 0
        else:
            logprobs_flag = tl.zeros((16,), dtype=tl.int1)
        grammar_on = tl.load(GrammarEnabled + slots, row_active, other=0) != 0
        temp_finite = (temperature == temperature) & (tl.abs(temperature) < float("inf"))
        neutral_params = (
            (repeat == 1.0)
            & (presence.to(tl.int32, bitcast=True) == 0)
            & (frequency.to(tl.int32, bitcast=True) == 0)
        )
        coupled_eligible = (
            row_active
            & temp_finite
            & (temperature > 0.0)
            & (top_p_val == 1.0)
            & ((top_k_val == 0) | (top_k_val == -1))
            & (min_p_val == 0.0)
            & neutral_params
            & (~grammar_on)
            & (~logprobs_flag)
        )

    present = tl.broadcast_to(present_base[None, :], (16, BLOCK))
    gram_on = row_active & (tl.load(GrammarEnabled + slots, row_active, other=0) != 0)
    if tl.sum(gram_on.to(tl.int32), 0) != 0:
        gram_ptrs = Grammar + slots[:, None].to(tl.int64) * mask_stride + (global_id // 32)[None, :]
        allowed = tl.load(gram_ptrs, gram_on[:, None] & present_base[None, :], other=0)
        bit_ok = ((allowed >> (global_id % 32)[None, :]) & 1) != 0
        present = present & tl.where(gram_on[:, None], bit_ok, True)

    value = tl.where(present, value, -float("inf"))
    raw_value = tl.where(present, raw_value, -float("inf"))
    prob_ptrs = Probabilities + (r_idx[:, None].to(tl.int64) * WIDTH + STEP) * LOCAL + local_id[None, :]
    tl.store(prob_ptrs, value, row_active[:, None] & (local_id[None, :] < LOCAL), cache_modifier=".cs")

    invalid = (tl.sum(((value != value) | (value == float("inf"))).to(tl.int32), axis=1) != 0) | invalid_live
    if not SAMPLE:
        top_k = tl.load(TopK + slots, row_active, other=0)
        invalid = invalid | ((top_k > 0) & (top_k < VOCAB))
        invalid = invalid | (tl.load(params_base + 1, row_active, other=1.0) != 1) | (
            tl.load(params_base + 2, row_active, other=0.0) != 0
        )

    maximum = tl.max(value, axis=1)
    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    exp_val = tl.where(value > -float("inf"), tl.exp(value - stable_max[:, None]), 0.0)
    mass = tl.sum(exp_val, axis=1)
    if HAS_CONFIDENCE:
        mass2 = tl.sum(exp_val * exp_val, axis=1)
    if SAMPLE:
        stochastic = row_active & (temperature > 0)
        if tl.sum(stochastic.to(tl.int32), 0) != 0:
            seeds = tl.load(Seeds + r_idx, row_active, other=0)
            offsets = tl.load(Offsets + r_idx, row_active, other=0) + 4 * STEP
            noise = _token_noise(
                tl.broadcast_to(seeds[:, None], (16, BLOCK)),
                tl.broadcast_to(offsets[:, None], (16, BLOCK)),
                tl.broadcast_to(global_id[None, :], (16, BLOCK)),
            )
            if COUPLED_GUMBEL:
                req_seeds = tl.load(RequestSeeds + slots, r_valid, other=0).to(tl.int64) ^ _TARGET_DOMAIN
                consumed = tl.load(ConsumedTokens + slots, r_valid, other=0).to(tl.int64) + STEP
                coupled_noise = _token_noise(
                    tl.broadcast_to(req_seeds[:, None], (16, BLOCK)),
                    tl.broadcast_to(consumed[:, None], (16, BLOCK)),
                    tl.broadcast_to(global_id[None, :], (16, BLOCK)),
                )
                inv_td = tl.div_rn(1.0, safe_temp * COUPLE_TD)
                coupled_choice = raw_value * inv_td[:, None] + coupled_noise
                default_choice = tl.where(stochastic[:, None], value + noise, value)
                choice = tl.where(coupled_eligible[:, None], coupled_choice, default_choice)
            else:
                choice = tl.where(stochastic[:, None], value + noise, value)
        else:
            choice = value
    else:
        choice = value
    if HAS_SECOND_MAX:
        local_block_ids = tl.arange(0, BLOCK)
        tile_argmax = tl.argmax(value, axis=1, tie_break_left=True)
        tile_second = tl.max(
            tl.where(local_block_ids[None, :] != tile_argmax[:, None], value, -float("inf")), axis=1
        )
    choice_max, winner = tl.max(choice, axis=1, return_indices=True, return_indices_tie_break_left=True)

    part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
    out_max = tl.where(row_active, maximum, -float("inf"))
    out_mass = tl.where(row_active, mass, 0.0)
    out_cmax = tl.where(row_active, choice_max, -float("inf"))
    out_win = tl.where(row_active, (vocab_offset + tile * BLOCK + winner).to(tl.float32), 0.0)
    out_inv = tl.where(row_active, invalid.to(tl.float32), 1.0)
    part_mask = row_active if FUSE_SUMMARY else r_valid
    tl.store(part_ptrs, out_max, part_mask)
    tl.store(part_ptrs + BLOCKS, out_mass, part_mask)
    tl.store(part_ptrs + 2 * BLOCKS, out_cmax, part_mask)
    tl.store(part_ptrs + 3 * BLOCKS, out_win, part_mask)
    tl.store(part_ptrs + 4 * BLOCKS, out_inv, part_mask)
    if HAS_CONFIDENCE:
        out_mass2 = tl.where(row_active, mass2, 0.0)
        tl.store(part_ptrs + 5 * BLOCKS, out_mass2, part_mask)
    if HAS_SECOND_MAX:
        out_second = tl.where(row_active, tile_second, -float("inf"))
        tl.store(part_ptrs + SECOND_PARTIAL * BLOCKS, out_second, part_mask)

    if FUSE_SUMMARY:
        if HAS_LIMITS and tile == 0:
            inactive_mask = r_valid & (~row_active)
            if tl.sum(inactive_mask.to(tl.int32), 0) != 0:
                word = tl.arange(0, _WORDS)
                neutral = tl.where(
                    word == 0,
                    -float("inf"),
                    tl.where(
                        word == 1,
                        0.0,
                        tl.where(
                            word == 2,
                            -float("inf"),
                            tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                        ),
                    ),
                )
                if HAS_SECOND_MAX:
                    neutral = tl.where(word == _SECOND_MAX_WORD, -float("inf"), neutral)
                tl.store(
                    Summary + r_idx[:, None] * _WORDS + word[None, :],
                    tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                    tl.broadcast_to(inactive_mask[:, None], (16, _WORDS)),
                )
        _gpu_release_fence(EMIT_GPU_FENCE)
        tl.debug_barrier()
        if OPT_BATCHED_SUMMARY:
            group_id = tl.program_id(1)
            arrived = tl.atomic_add(ArrivalCounts + group_id, 1, sem="acq_rel", scope="gpu")
            if arrived == BLOCKS - 1:
                tl.atomic_xchg(ArrivalCounts + group_id, 0, sem="release", scope="gpu")
                _gpu_acquire_fence(EMIT_GPU_FENCE)
                _reduce_rows_summary_cg_2d(
                    Partials,
                    Summary,
                    Limits,
                    r_base,
                    BLOCKS,
                    SUMMARY_PAD,
                    ROWS_PER_CTA,
                    BATCH,
                    STEP,
                    HAS_LIMITS,
                    HAS_CONFIDENCE,
                    HAS_SECOND_MAX,
                )
        else:
            arrived = tl.atomic_add(ArrivalCounts + r_idx, 1, mask=row_active, sem="acq_rel", scope="gpu")
            done = row_active & (arrived == BLOCKS - 1)
            done_bits = tl.sum(tl.where(done, 1 << rows, 0), 0)
            if done_bits != 0:
                tl.atomic_xchg(ArrivalCounts + r_idx, 0, mask=done, sem="release", scope="gpu")
                _gpu_acquire_fence(EMIT_GPU_FENCE)
                for i in range(ROWS_PER_CTA):
                    if (done_bits & (1 << i)) != 0:
                        _reduce_row_summary_cg(
                            Partials,
                            Summary,
                            None,
                            None,
                            None,
                            None,
                            r_base + i,
                            BLOCKS,
                            SUMMARY_PAD,
                            WIDTH,
                            CAPACITY,
                            BATCH,
                            0,
                            0,
                            HAS_CONFIDENCE,
                            HAS_SECOND_MAX,
                        )


@triton.jit
def _stage_markov_rows(
    Embedding,
    Pending,
    Drafts,
    Staged,
    Gate,
    DRAFTS: tl.constexpr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    RANK_PAD: tl.constexpr,
    STEP: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
):
    """Copy each request's Markov predecessor row from the embedding table (often host-parked) into VRAM."""
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0)
    predecessor = tl.load(Pending + row) if STEP == 0 else tl.load(Drafts + row * DRAFTS + STEP - 1)
    predecessor = tl.minimum(tl.maximum(predecessor, 0), VOCAB - 1).to(tl.int64)
    column = tl.arange(0, RANK_PAD)
    inside = column < RANK
    tl.store(Staged + row * RANK + column, tl.load(Embedding + predecessor * RANK + column, inside), inside)


@triton.jit
def _extract_and_stage_markov(
    Gathered,
    Valid,
    Tokens,
    Embedding,
    StagedNext,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Gate,
    VocabularyOffset,
    NormStats,
    Confidence=None,
    Params=None,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    STEP: tl.constexpr = 0,
    WORLD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    STAGE_NEXT: tl.constexpr = False,
    RANK: tl.constexpr = 1,
    EMBED_PAD: tl.constexpr = 1,
    HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    LOCAL: tl.constexpr = 1,
    WRITE_NORM_STATS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
):
    """Extract the sampled draft token for ``STEP`` directly from the gathered summary, optionally
    copy its Markov embedding row into ``StagedNext`` and/or record compact per-step normalization
    statistics ``[max, total, local_mass, token]`` so downstream verification normalizes raw scores
    on-the-fly without a full-vocabulary DRAM read+write pass.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0)
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (row * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.where(maxima > -float("inf"), tl.exp(maxima - origin), 0.0)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    active_step = (STEP < tl.load(Limits + row) - 1) if HAS_LIMITS else True
    if HAS_LIMITS:
        valid = valid & active_step
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    out_token = tl.where(valid, token, 0)
    tl.store(Valid + row * WIDTH + STEP, valid)
    tl.store(Tokens + row * WIDTH + STEP, out_token)
    if HAS_CONFIDENCE:
        masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
        total2 = tl.sum(masses2 * scale * scale, 0)
        denom = tl.where(total > 0.0, total * total, 1.0)
        conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
        tl.store(Confidence + row * WIDTH + STEP, tl.where(valid, conf, 0.0))
    if WRITE_NORM_STATS:
        my_offset = tl.load(VocabularyOffset)
        my_rank = my_offset // LOCAL
        my_max = tl.sum(tl.where(rank == my_rank, maxima, 0.0), 0)
        my_mass = tl.sum(tl.where(rank == my_rank, masses, 0.0), 0)
        safe_my_max = tl.where(my_max > -float("inf"), my_max, origin)
        my_scaled = tl.where(my_mass > 0.0, my_mass * tl.exp(safe_my_max - origin), 0.0)
        safe_total = tl.where(total > 0.0, total, 1.0)
        local_mass = my_scaled / safe_total
        slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
        temp = tl.load(Params + slot * PARAMETERS)
        in_shard = (token >= my_offset) & (token < my_offset + LOCAL) & (token < VOCAB)
        local_mass = tl.where(temp > 0, local_mass, in_shard.to(tl.float32))
        norm_mass = tl.where(valid, local_mass, tl.where(my_offset == 0, 1.0, 0.0))
        norm_mass = tl.where(active_step, norm_mass, 0.0)
        ns_base = (row * WIDTH + STEP) * 4
        tl.store(NormStats + ns_base, maximum)
        tl.store(NormStats + ns_base + 1, total)
        tl.store(NormStats + ns_base + 2, norm_mass)
        tl.store(NormStats + ns_base + 3, out_token.to(tl.float32))
    if STAGE_NEXT:
        predecessor = tl.minimum(tl.maximum(out_token, 0), VOCAB - 1).to(tl.int64)
        column = tl.arange(0, EMBED_PAD)
        inside = column < RANK
        tl.store(StagedNext + row * RANK + column, tl.load(Embedding + predecessor * RANK + column, inside), inside)


@triton.jit
def _markov_gemm_bias(
    Staged, Head, HeadScale, Out, Gate,
    LOCAL: tl.constexpr, RANK: tl.constexpr, BATCH: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
):
    """Compute Out[b, local] = (Head[local, rank].bf16 * scale) @ Staged[b, rank].T in one pass over Head.

    Used for multi-row (17 <= b <= 32) FP8 Markov sampling to avoid re-reading the Markov head once per request row.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    pid_m = tl.program_id(0)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < LOCAL
    n_off = tl.arange(0, BLOCK_N)
    n_mask = n_off < BATCH
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, RANK, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        h = tl.load(Head + m_off[:, None].to(tl.int64) * RANK + k_off[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        e = tl.load(Staged + n_off[None, :].to(tl.int64) * RANK + k_off[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
        acc = tl.dot(h, e, acc, out_dtype=tl.float32)
    scale = tl.load(HeadScale + m_off, mask=m_mask, other=0.0).to(tl.float32)
    acc = acc * scale[:, None]
    tl.store(Out + n_off[None, :].to(tl.int64) * LOCAL + m_off[:, None], acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _refresh_copied_markov_rows(
    Embedding, Drafts, Copied, Staged,
    DRAFTS: tl.constexpr, VOCAB: tl.constexpr, BATCH: tl.constexpr,
    RANK: tl.constexpr, RANK_PAD: tl.constexpr,
):
    """Overwrite staged predecessor rows only where copied history proposals replaced learned drafts."""
    row, pos = tl.program_id(0), tl.program_id(1)
    if tl.load(Copied + row * DRAFTS + pos) != 0:
        predecessor = tl.minimum(tl.maximum(tl.load(Drafts + row * DRAFTS + pos), 0), VOCAB - 1).to(tl.int64)
        column = tl.arange(0, RANK_PAD)
        inside = column < RANK
        tl.store(
            Staged + ((pos + 1) * BATCH + row) * RANK + column,
            tl.load(Embedding + predecessor * RANK + column, inside),
            inside,
        )


@triton.jit
def _raw_logprob_requested(Requested, Slots, LiveRows, row, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    slot = tl.load(Slots + row)
    live = tl.load(LiveRows)
    present = (row < live) & (live <= BATCH) & (slot >= 0) & (slot < CAPACITY)
    return tl.load(Requested + slot, present, other=0) != 0


@triton.jit
def _softmax_records(
    Partials,
    Summary,
    RawStats,
    Requested,
    Slots,
    LiveRows,
    Gate,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WIDTH: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RAW_TILES: tl.constexpr = 0,
    RAW_PAD: tl.constexpr = 0,
    HAS_GATE: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_SECOND_MAX: tl.constexpr = False,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0) + (1 if HAS_SECOND_MAX else 0)
    SECOND_PARTIAL: tl.constexpr = 5 + (1 if HAS_CONFIDENCE else 0)
    row = tl.program_id(0)
    tile = tl.arange(0, PAD)
    base = Partials + row * PARTIAL_WORDS * BLOCKS + tile
    maxima = tl.load(base, tile < BLOCKS, other=-float("inf"))
    weights = tl.load(base + BLOCKS, tile < BLOCKS, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.where(maxima > -float("inf"), tl.exp(maxima - origin), 0.0)
    mass = tl.sum(weights * scale, 0)
    candidates = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=-float("inf"))
    selected = tl.argmax(candidates, 0, tie_break_left=True)
    ids = tl.load(base + 3 * BLOCKS, tile < BLOCKS, other=0.0)
    identifier = tl.sum(tl.where(tile == selected, ids, 0.0), 0)
    bad = tl.sum(tl.load(base + 4 * BLOCKS, tile < BLOCKS, other=0.0), 0)
    word = tl.arange(0, _WORDS)
    record = tl.where(
        word == 0,
        maximum,
        tl.where(
            word == 1,
            mass,
            tl.where(word == 2, tl.max(candidates, 0), tl.where(word == 3, identifier, tl.where(word == 4, bad, 0.0))),
        ),
    )
    if HAS_CONFIDENCE:
        weights2 = tl.load(base + 5 * BLOCKS, tile < BLOCKS, other=0.0)
        mass2 = tl.sum(weights2 * scale * scale, 0)
        record = tl.where(word == 5, mass2, record)
    if HAS_SECOND_MAX:
        second_maxima = tl.load(
            base + SECOND_PARTIAL * BLOCKS, tile < BLOCKS, other=-float("inf")
        )
        max_tile = tl.argmax(maxima, 0, tie_break_left=True)
        other_tile_max = tl.max(tl.where(tile != max_tile, maxima, -float("inf")), 0)
        rank_second = tl.maximum(other_tile_max, tl.max(second_maxima, 0))
        record = tl.where(word == _SECOND_MAX_WORD, rank_second, record)
    if RAW_TILES:
        raw_maximum, raw_mass = -float("inf"), 0.0
        if _raw_logprob_requested(Requested, Slots, LiveRows, row // WIDTH, CAPACITY, BATCH):
            raw_maximum, raw_mass = _raw_local_statistics(RawStats, row, RAW_TILES, RAW_PAD)
        record = tl.where(
            word == _RAW_STAT_WORD,
            raw_maximum,
            tl.where(word == _RAW_STAT_WORD + 1, raw_mass, record),
        )
    tl.store(Summary + row * _WORDS + word, record)


@triton.jit
def _finish_distribution(
    VocabularyOffset,
    Probabilities,
    Gathered,
    Valid,
    Tokens,
    TileMass,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Requested,
    RawLse,
    SampleIndices,
    SampleLimits,
    Gate,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    SAMPLE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    RAW_LOGPROBS: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    tile, distribution = tl.program_id(0), tl.program_id(1)
    row = distribution if SAMPLE else distribution // WIDTH
    position = STEP if SAMPLE else distribution % WIDTH
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        if position >= sample_limit:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                if SAMPLE:
                    tl.store(Tokens + row * WIDTH + position, 0)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (distribution * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.where(maxima > -float("inf"), tl.exp(maxima - origin), 0.0)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    token_id = tl.load(VocabularyOffset) + col
    prob_row = tl.load(SampleIndices + distribution) if HAS_INDICES else (row * WIDTH + position)
    destination = Probabilities + prob_row * LOCAL + col
    score = tl.load(destination, col < LOCAL, other=-float("inf"))
    safe_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    safe_total = tl.where(total > 0.0, total, 1.0)
    probability = tl.where(score > -float("inf"), tl.exp(score - safe_max), 0.0) / safe_total
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    probability = tl.where(tl.load(Params + slot * PARAMETERS) > 0, probability, (token_id == token).to(tl.float32))
    final_prob = tl.where(valid, probability, (token_id == 0).to(tl.float32))
    tl.store(destination, final_prob, col < LOCAL)
    if HAS_MASSES:
        masked_prob = tl.where(col < LOCAL, final_prob, 0.0)
        bad_prob = (
            tl.sum(
                ((masked_prob < 0) | (masked_prob != masked_prob) | (masked_prob == float("inf"))).to(tl.int32), 0
            )
            != 0
        )
        tl.store(
            TileMass + (row * WIDTH + position) * BLOCKS + tile,
            tl.where(bad_prob, float("nan"), tl.sum(masked_prob, 0)),
        )
    if tile == 0:
        tl.store(Valid + row * WIDTH + position, valid)
        if SAMPLE:
            tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
        if HAS_CONFIDENCE:
            masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
            total2 = tl.sum(masses2 * scale * scale, 0)
            denom = tl.where(total > 0.0, total * total, 1.0)
            conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
            tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))
        if RAW_LOGPROBS:
            if row_live & _raw_logprob_requested(Requested, Slots, LiveRows, row, CAPACITY, BATCH):
                lse = _raw_global_lse(Gathered, distribution, WORLD, RANK_PAD, _WORDS, _RAW_STAT_WORD)
                tl.store(RawLse + distribution, lse)


@triton.jit(do_not_specialize=("step_offset",))
def _finish_distribution_batched(
    VocabularyOffset,
    Probabilities,
    Gathered,
    Valid,
    Tokens,
    TileMass,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    StepGates,
    step_offset,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
):
    """Normalize sampled Markov steps in one launch from step-major ``Gathered[step, row]``."""
    tile, distribution = tl.program_id(0), tl.program_id(1)
    position = step_offset + distribution // BATCH
    if HAS_GATE:
        if tl.load(StepGates + position * 4) == 0:
            return
    row = distribution % BATCH
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        if position >= limit - 1:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                tl.store(Tokens + row * WIDTH + position, 0)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + ((position * BATCH + row) * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.where(maxima > -float("inf"), tl.exp(maxima - origin), 0.0)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    token_id = tl.load(VocabularyOffset) + col
    destination = Probabilities + (row * WIDTH + position) * LOCAL + col
    score = tl.load(destination, col < LOCAL, other=-float("inf"))
    safe_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    safe_total = tl.where(total > 0.0, total, 1.0)
    probability = tl.where(score > -float("inf"), tl.exp(score - safe_max), 0.0) / safe_total
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    probability = tl.where(tl.load(Params + slot * PARAMETERS) > 0, probability, (token_id == token).to(tl.float32))
    final_prob = tl.where(valid, probability, (token_id == 0).to(tl.float32))
    tl.store(destination, final_prob, col < LOCAL)
    if HAS_MASSES:
        masked_prob = tl.where(col < LOCAL, final_prob, 0.0)
        bad_prob = (
            tl.sum(
                ((masked_prob < 0) | (masked_prob != masked_prob) | (masked_prob == float("inf"))).to(tl.int32), 0
            )
            != 0
        )
        tl.store(
            TileMass + (row * WIDTH + position) * BLOCKS + tile,
            tl.where(bad_prob, float("nan"), tl.sum(masked_prob, 0)),
        )
    if tile == 0:
        tl.store(Valid + row * WIDTH + position, valid)
        tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
        if HAS_CONFIDENCE:
            masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
            total2 = tl.sum(masses2 * scale * scale, 0)
            denom = tl.where(total > 0.0, total * total, 1.0)
            conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
            tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))


@triton.jit
def _finalize_distribution_stats(
    VocabularyOffset,
    Gathered,
    NormStats,
    Valid,
    Tokens,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Requested,
    RawLse,
    SampleLimits,
    Gate,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    SAMPLE: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    RAW_LOGPROBS: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
):
    """Scalar ``(summary_rows, 1, 1)`` finalize kernel replacing full-vocab ``_finish_distribution``.

    Leaves raw FP32 scores untouched in ``Probabilities`` and records compact ``[max, total,
    local_mass, token]`` normalization stats for on-the-fly normalization in verification.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    distribution = tl.program_id(0)
    row = distribution if SAMPLE else distribution // WIDTH
    position = STEP if SAMPLE else distribution % WIDTH
    ns_base = (row * WIDTH + position) * 4
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        if position >= sample_limit:
            tl.store(Valid + row * WIDTH + position, False)
            if HAS_CONFIDENCE:
                tl.store(Confidence + row * WIDTH + position, 0.0)
            tl.store(NormStats + ns_base, 0.0)
            tl.store(NormStats + ns_base + 1, 1.0)
            tl.store(NormStats + ns_base + 2, 0.0)
            tl.store(NormStats + ns_base + 3, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            tl.store(Valid + row * WIDTH + position, False)
            if SAMPLE:
                tl.store(Tokens + row * WIDTH + position, 0)
            if HAS_CONFIDENCE:
                tl.store(Confidence + row * WIDTH + position, 0.0)
            tl.store(NormStats + ns_base, 0.0)
            tl.store(NormStats + ns_base + 1, 1.0)
            tl.store(NormStats + ns_base + 2, 0.0)
            tl.store(NormStats + ns_base + 3, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (distribution * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.where(maxima > -float("inf"), tl.exp(maxima - origin), 0.0)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    my_offset = tl.load(VocabularyOffset)
    my_rank = my_offset // LOCAL
    my_max = tl.sum(tl.where(rank == my_rank, maxima, 0.0), 0)
    my_mass = tl.sum(tl.where(rank == my_rank, masses, 0.0), 0)
    safe_my_max = tl.where(my_max > -float("inf"), my_max, origin)
    my_scaled = tl.where(my_mass > 0.0, my_mass * tl.exp(safe_my_max - origin), 0.0)
    safe_total = tl.where(total > 0.0, total, 1.0)
    local_mass = my_scaled / safe_total
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temp = tl.load(Params + slot * PARAMETERS)
    in_shard = (token >= my_offset) & (token < my_offset + LOCAL) & (token < VOCAB)
    local_mass = tl.where(temp > 0, local_mass, in_shard.to(tl.float32))
    local_mass = tl.where(valid, local_mass, (my_offset == 0).to(tl.float32))
    tl.store(NormStats + ns_base, maximum)
    tl.store(NormStats + ns_base + 1, total)
    tl.store(NormStats + ns_base + 2, local_mass)
    tl.store(NormStats + ns_base + 3, token.to(tl.float32))
    tl.store(Valid + row * WIDTH + position, valid)
    if SAMPLE:
        tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
    if HAS_CONFIDENCE:
        masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
        total2 = tl.sum(masses2 * scale * scale, 0)
        denom = tl.where(total > 0.0, total * total, 1.0)
        conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
        tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))
    if RAW_LOGPROBS:
        if row_live & _raw_logprob_requested(Requested, Slots, LiveRows, row, CAPACITY, BATCH):
            lse = _raw_global_lse(Gathered, distribution, WORLD, RANK_PAD, _WORDS, _RAW_STAT_WORD)
            tl.store(RawLse + distribution, lse)


@triton.jit
def _distribution_masses(
    P, Q, Partials, Limits, LOCAL: tl.constexpr, WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK: tl.constexpr, HAS_LIMITS: tl.constexpr = False,
    PARTIAL_WORDS: tl.constexpr = 3,
):
    tile, distribution = tl.program_id(0), tl.program_id(1)
    row, step = distribution // WIDTH, distribution % WIDTH
    col = tile * BLOCK + tl.arange(0, BLOCK)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    step_active = (step < limit) if HAS_LIMITS else True
    p = tl.load(P + distribution * LOCAL + col, (col < LOCAL) & step_active, other=0.0)
    q = tl.full((BLOCK,), 0.0, tl.float32)
    draft_active = (step < WIDTH - 1) & ((step < limit - 1) if HAS_LIMITS else True)
    if draft_active:
        q = tl.load(Q + (row * (WIDTH - 1) + step) * LOCAL + col, col < LOCAL, other=0.0)
    invalid = (
        tl.sum(((p < 0) | (q < 0) | (p != p) | (q != q) | (p == float("inf")) | (q == float("inf"))).to(tl.int32), 0)
        != 0
    )
    base = Partials + distribution * PARTIAL_WORDS * BLOCKS + tile
    tl.store(base, tl.where(invalid, float("nan"), tl.sum(p, 0)))
    tl.store(base + BLOCKS, tl.where(invalid, float("nan"), tl.sum(q, 0)))


@triton.jit
def _selected_records(
    VocabularyOffset,
    P,
    Q,
    Drafts,
    Partials,
    PMass,
    QMass,
    Summary,
    Limits,
    SampleIndices,
    SampleLimits,
    CopyMask=None,
    LOCAL: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    PAD: tl.constexpr = 1,
    WORDS: tl.constexpr = 1,
    PRECOMPUTED_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    HAS_COPY_MASK: tl.constexpr = False,
    PARTIAL_WORDS: tl.constexpr = 3,
):
    row = tl.program_id(0)
    word = tl.arange(0, WORDS)
    tl.store(Summary + row * WORDS + word, 0.0)
    tile = tl.arange(0, PAD)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    sample_limit = tl.load(SampleLimits + row) if HAS_INDICES else limit
    for step in tl.static_range(WIDTH):
        if ((not HAS_LIMITS) or (step < limit)) and ((not HAS_INDICES) or (step < sample_limit)):
            if PRECOMPUTED_MASSES:
                pmass = tl.sum(tl.load(PMass + (row * WIDTH + step) * BLOCKS + tile, tile < BLOCKS, other=0.0), 0)
            else:
                base = Partials + (row * WIDTH + step) * PARTIAL_WORDS * BLOCKS + tile
                pmass = tl.sum(tl.load(base, tile < BLOCKS, other=0.0), 0)
            tl.store(Summary + row * WORDS + 2 * (WORDS // 4) + step, pmass)
            if step < WIDTH - 1:
                if ((not HAS_LIMITS) or (step < limit - 1)) and ((not HAS_INDICES) or (step < sample_limit - 1)):
                    local_token = tl.load(Drafts + row * (WIDTH - 1) + step) - tl.load(VocabularyOffset)
                    present = (local_token >= 0) & (local_token < LOCAL)
                    if POINT_MASS_PROPOSAL:
                        qmass = tl.where(present, 1.0, 0.0)
                        q = tl.where(present, 1.0, 0.0)
                    else:
                        if PRECOMPUTED_MASSES:
                            qmass = tl.sum(
                                tl.load(QMass + (row * (WIDTH - 1) + step) * BLOCKS + tile, tile < BLOCKS, other=0.0), 0
                            )
                        else:
                            base = Partials + (row * WIDTH + step) * PARTIAL_WORDS * BLOCKS + tile
                            qmass = tl.sum(tl.load(base + BLOCKS, tile < BLOCKS, other=0.0), 0)
                        q = tl.load(Q + (row * (WIDTH - 1) + step) * LOCAL + local_token, present, other=0.0)
                        if HAS_COPY_MASK:
                            if step < 63:
                                copy_row_mask = tl.load(CopyMask + row).to(tl.int64)
                                is_copy = (((copy_row_mask >> step) & 1) != 0)
                                point_mass = tl.where(present, 1.0, 0.0)
                                qmass = tl.where(is_copy, point_mass, qmass)
                                q = tl.where(is_copy, point_mass, q)
                    tl.store(Summary + row * WORDS + 3 * (WORDS // 4) + step, qmass)
                    p_row = tl.load(SampleIndices + row * WIDTH + step) if HAS_INDICES else (row * WIDTH + step)
                    p = tl.load(P + p_row * LOCAL + local_token, present, other=0.0)
                    tl.store(Summary + row * WORDS + step, p)
                    tl.store(Summary + row * WORDS + WORDS // 4 + step, q)


@triton.jit
def _selected_records_deferred(
    VocabularyOffset,
    P,
    Q,
    Drafts,
    TargetNormStats,
    DraftNormStats,
    TargetValid,
    DraftValid,
    Params,
    Slots,
    Summary,
    Limits,
    SampleIndices,
    SampleLimits,
    CopyMask=None,
    CAPACITY: tl.constexpr = 1,
    LOCAL: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    WORDS: tl.constexpr = 32,
    PARAMETERS: tl.constexpr = 6,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    HAS_COPY_MASK: tl.constexpr = False,
):
    """Extract selected-token ``p``/``q`` and shard masses on-the-fly from raw scores + NormStats."""
    row = tl.program_id(0)
    word = tl.arange(0, WORDS)
    tl.store(Summary + row * WORDS + word, 0.0)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    sample_limit = tl.load(SampleLimits + row) if HAS_INDICES else limit
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temp = tl.load(Params + slot * PARAMETERS)
    my_offset = tl.load(VocabularyOffset)
    for step in tl.static_range(WIDTH):
        if ((not HAS_LIMITS) or (step < limit)) and ((not HAS_INDICES) or (step < sample_limit)):
            p_ns = TargetNormStats + (row * WIDTH + step) * 4
            pmass = tl.load(p_ns + 2)
            tl.store(Summary + row * WORDS + 2 * (WORDS // 4) + step, pmass)
            if step < WIDTH - 1:
                if ((not HAS_LIMITS) or (step < limit - 1)) and ((not HAS_INDICES) or (step < sample_limit - 1)):
                    draft_token = tl.load(Drafts + row * (WIDTH - 1) + step)
                    local_token = draft_token - my_offset
                    present = (local_token >= 0) & (local_token < LOCAL)
                    if POINT_MASS_PROPOSAL:
                        qmass = tl.where(present, 1.0, 0.0)
                        q = tl.where(present, 1.0, 0.0)
                    else:
                        q_ns = DraftNormStats + (row * (WIDTH - 1) + step) * 4
                        qmass = tl.load(q_ns + 2)
                        q_max = tl.load(q_ns)
                        q_total = tl.load(q_ns + 1)
                        q_winner = tl.load(q_ns + 3).to(tl.int64)
                        q_valid = tl.load(DraftValid + row * (WIDTH - 1) + step)
                        q_score = tl.load(Q + (row * (WIDTH - 1) + step) * LOCAL + local_token, present, other=-float("inf"))
                        safe_q_max = tl.where(tl.abs(q_max) < float("inf"), q_max, 0.0)
                        safe_q_total = tl.where(q_total > 0.0, q_total, 1.0)
                        q_prob = tl.where(
                            q_score > -float("inf"), tl.exp(q_score - safe_q_max), 0.0
                        ) / safe_q_total
                        q_prob = tl.where(temp > 0, q_prob, (draft_token == q_winner).to(tl.float32))
                        q = tl.where(present, tl.where(q_valid, q_prob, (draft_token == 0).to(tl.float32)), 0.0)
                        if HAS_COPY_MASK:
                            if step < 63:
                                copy_row_mask = tl.load(CopyMask + row).to(tl.int64)
                                is_copy = (((copy_row_mask >> step) & 1) != 0)
                                point_mass = tl.where(present, 1.0, 0.0)
                                qmass = tl.where(is_copy, point_mass, qmass)
                                q = tl.where(is_copy, point_mass, q)
                    tl.store(Summary + row * WORDS + 3 * (WORDS // 4) + step, qmass)
                    p_row = tl.load(SampleIndices + row * WIDTH + step) if HAS_INDICES else (row * WIDTH + step)
                    p_max = tl.load(p_ns)
                    p_total = tl.load(p_ns + 1)
                    p_winner = tl.load(p_ns + 3).to(tl.int64)
                    p_valid = tl.load(TargetValid + row * WIDTH + step)
                    p_score = tl.load(P + p_row * LOCAL + local_token, present, other=-float("inf"))
                    safe_p_max = tl.where(tl.abs(p_max) < float("inf"), p_max, 0.0)
                    safe_p_total = tl.where(p_total > 0.0, p_total, 1.0)
                    p_prob = tl.where(
                        p_score > -float("inf"), tl.exp(p_score - safe_p_max), 0.0
                    ) / safe_p_total
                    p_prob = tl.where(temp > 0, p_prob, (draft_token == p_winner).to(tl.float32))
                    p = tl.where(present, tl.where(p_valid, p_prob, (draft_token == 0).to(tl.float32)), 0.0)
                    tl.store(Summary + row * WORDS + step, p)
                    tl.store(Summary + row * WORDS + WORDS // 4 + step, q)


@triton.jit
def _correction_tiles_deferred(
    VocabularyOffset,
    P,
    Q,
    TargetNormStats,
    DraftNormStats,
    TargetValid,
    DraftValid,
    Params,
    Selected,
    Partials,
    Limits,
    Seeds,
    RngGeneration,
    RngOffset,
    Slots,
    Generations,
    SampleIndices,
    SampleLimits,
    LiveRows=None,
    CopyMask=None,
    Drafts=None,
    CAPACITY: tl.constexpr = 1,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    POS_PAD: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    WORDS: tl.constexpr = 32,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    BATCH: tl.constexpr = 0,
    HAS_LIVE_ROWS: tl.constexpr = False,
    HAS_COPY_MASK: tl.constexpr = False,
    PARTIAL_WORDS: tl.constexpr = 3,
):
    """Speculative block correction normalizing raw FP32 P/Q scores on-the-fly in registers."""
    tile, row = tl.program_id(0), tl.program_id(1)
    pos_group = tl.program_id(2)
    first_position = pos_group * POS_PAD
    position = first_position + tl.arange(0, POS_PAD)
    if HAS_LIVE_ROWS:
        live_rows = tl.load(LiveRows)
        if (row >= live_rows) | (live_rows <= 0) | (live_rows > BATCH):
            base = Partials + (row * WIDTH + position) * PARTIAL_WORDS * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            if PARTIAL_WORDS >= 5:
                tl.store(base + 3 * BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
                tl.store(base + 4 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    if HAS_LIMITS:
        if first_position >= limit:
            base = Partials + (row * WIDTH + position) * PARTIAL_WORDS * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            if PARTIAL_WORDS >= 5:
                tl.store(base + 3 * BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
                tl.store(base + 4 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    rank = tl.arange(0, RANK_PAD)
    selected = Selected + (row * WORLD + rank) * WORDS
    log_prefix = tl.full((), 0.0, tl.float32)
    prefix = tl.full((POS_PAD,), 0.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if (step >= first_position) & (step < first_position + POS_PAD):
            prefix = tl.where(position == step, tl.exp(log_prefix), prefix)
        if step < WIDTH - 1:
            if step < first_position + POS_PAD - 1:
                p_chosen = tl.sum(tl.load(selected + step, rank < WORLD, other=0.0), 0)
                q_chosen = tl.sum(tl.load(selected + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                ratio_ok = (p_chosen > 0.0) & (q_chosen > 0.0)
                p_safe = tl.where(p_chosen > 0.0, p_chosen, 1.0)
                q_safe = tl.where(q_chosen > 0.0, q_chosen, 1.0)
                log_prefix = tl.where(
                    ratio_ok,
                    tl.minimum(log_prefix + tl.log(p_safe) - tl.log(q_safe), 0.0),
                    -float("inf"),
                )
    local = tile * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(VocabularyOffset) + local
    active_pos = (position < limit) if HAS_LIMITS else (position < WIDTH)
    inside = active_pos[:, None] & (position[:, None] < WIDTH) & (local[None, :] < LOCAL) & (token[None, :] < VOCAB)
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temp = tl.load(Params + slot * PARAMETERS)
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        p_pos = active_pos & (position < sample_limit) & (position < WIDTH)
        p_row = tl.load(SampleIndices + row * WIDTH + position, p_pos, other=0)
        p_mask = inside & (position[:, None] < sample_limit)
        p_score = tl.load(P + p_row[:, None] * LOCAL + local[None, :], p_mask, other=-float("inf"))
        q_pos = active_pos & (position < limit - 1) & (position < sample_limit - 1) & (position < WIDTH - 1)
        q_mask = (
            inside
            & (position[:, None] < limit - 1)
            & (position[:, None] < sample_limit - 1)
            & (position[:, None] < WIDTH - 1)
        )
    else:
        p_pos = active_pos & (position < WIDTH)
        p_mask = inside
        p_score = tl.load(P + (row * WIDTH + position[:, None]) * LOCAL + local[None, :], p_mask, other=-float("inf"))
        q_pos = active_pos & (position < limit - 1) & (position < WIDTH - 1)
        q_mask = inside & (position[:, None] < limit - 1) & (position[:, None] < WIDTH - 1)
    p_ns = TargetNormStats + (row * WIDTH + position) * 4
    p_max = tl.load(p_ns, p_pos, other=0.0)
    p_total = tl.load(p_ns + 1, p_pos, other=1.0)
    p_winner = tl.load(p_ns + 3, p_pos, other=0.0).to(tl.int64)
    p_valid = tl.load(TargetValid + row * WIDTH + position, p_pos, other=False)
    safe_p_max = tl.where(tl.abs(p_max) < float("inf"), p_max, 0.0)
    safe_p_total = tl.where(p_total > 0.0, p_total, 1.0)
    p_prob = tl.where(
        p_score > -float("inf"), tl.exp(p_score - safe_p_max[:, None]), 0.0
    ) / safe_p_total[:, None]
    p_prob = tl.where(temp > 0, p_prob, (token[None, :].to(tl.int64) == p_winner[:, None]).to(tl.float32))
    p = tl.where(p_mask, tl.where(p_valid[:, None], p_prob, (token[None, :] == 0).to(tl.float32)), 0.0)
    if POINT_MASS_PROPOSAL:
        draft_tok = tl.load(
            Q + row * (WIDTH - 1) + position,
            (position < WIDTH - 1) & (position < limit - 1),
            other=-1,
        )
        q = tl.where(q_mask & (token[None, :].to(tl.int64) == draft_tok[:, None]), 1.0, 0.0)
    else:
        q_score = tl.load(
            Q + (row * (WIDTH - 1) + position[:, None]) * LOCAL + local[None, :],
            q_mask,
            other=-float("inf"),
        )
        q_ns = DraftNormStats + (row * (WIDTH - 1) + position) * 4
        q_max = tl.load(q_ns, q_pos, other=0.0)
        q_total = tl.load(q_ns + 1, q_pos, other=1.0)
        q_winner = tl.load(q_ns + 3, q_pos, other=0.0).to(tl.int64)
        q_valid = tl.load(DraftValid + row * (WIDTH - 1) + position, q_pos, other=False)
        safe_q_max = tl.where(tl.abs(q_max) < float("inf"), q_max, 0.0)
        safe_q_total = tl.where(q_total > 0.0, q_total, 1.0)
        q_prob = tl.where(
            q_score > -float("inf"), tl.exp(q_score - safe_q_max[:, None]), 0.0
        ) / safe_q_total[:, None]
        q_prob = tl.where(temp > 0, q_prob, (token[None, :].to(tl.int64) == q_winner[:, None]).to(tl.float32))
        q = tl.where(q_mask, tl.where(q_valid[:, None], q_prob, (token[None, :] == 0).to(tl.float32)), 0.0)
        if HAS_COPY_MASK:
            copy_row_mask = tl.load(CopyMask + row).to(tl.int64)
            is_copy = (position < 63) & (((copy_row_mask >> tl.minimum(position, 62).to(tl.int64)) & 1) != 0)
            draft_tok_c = tl.load(
                Drafts + row * (WIDTH - 1) + position,
                (position < WIDTH - 1) & (position < limit - 1),
                other=-1,
            )
            q_copy = tl.where(
                q_mask & (token[None, :].to(tl.int64) == draft_tok_c[:, None]),
                1.0,
                0.0,
            )
            q = tl.where(is_copy[:, None], q_copy, q)
    correction = tl.where(position[:, None] < limit - 1, tl.maximum(prefix[:, None] * p - q, 0.0), p)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    noise = _token_noise(seed, offset + position[:, None], token[None, :])
    score = tl.log(correction) + noise
    score = tl.where(inside & (correction > 0) & (score == score), score, -float("inf"))
    selected_local = tl.argmax(score, 1, tie_break_left=True)
    base = Partials + (row * WIDTH + position) * PARTIAL_WORDS * BLOCKS + tile
    tl.store(base, tl.sum(correction, 1), position < WIDTH)
    tl.store(base + BLOCKS, tl.max(score, 1), position < WIDTH)
    tl.store(
        base + 2 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + selected_local).to(tl.float32), position < WIDTH
    )
    if PARTIAL_WORDS >= 5:
        # Target-supported recovery draw from p (strictly inside supp(p), zero extra memory
        # loads or RNG calls), used only when FP32 cancellation empties correction while
        # acceptance legitimately stays at a rejection step.
        fb_score = tl.log(p) + noise
        fb_score = tl.where(inside & (p > 0) & (fb_score == fb_score), fb_score, -float("inf"))
        fb_local = tl.argmax(fb_score, 1, tie_break_left=True)
        tl.store(base + 3 * BLOCKS, tl.max(fb_score, 1), position < WIDTH)
        tl.store(
            base + 4 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + fb_local).to(tl.float32), position < WIDTH
        )


@triton.jit
def _correction_tiles(
    VocabularyOffset,
    P,
    Q,
    Selected,
    Partials,
    Limits,
    Seeds,
    RngGeneration,
    RngOffset,
    Slots,
    Generations,
    SampleIndices,
    SampleLimits,
    CopyMask=None,
    Drafts=None,
    CAPACITY: tl.constexpr = 1,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    POS_PAD: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    WORDS: tl.constexpr = 32,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    HAS_COPY_MASK: tl.constexpr = False,
    PARTIAL_WORDS: tl.constexpr = 3,
):
    tile, row = tl.program_id(0), tl.program_id(1)
    first_position = tl.program_id(2) * POS_PAD
    position = first_position + tl.arange(0, POS_PAD)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    if HAS_LIMITS:
        if first_position >= limit:
            base = Partials + (row * WIDTH + position) * PARTIAL_WORDS * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            if PARTIAL_WORDS >= 5:
                tl.store(base + 3 * BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
                tl.store(base + 4 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    rank = tl.arange(0, RANK_PAD)
    selected = Selected + (row * WORLD + rank) * WORDS
    log_prefix = tl.full((), 0.0, tl.float32)
    prefix = tl.full((POS_PAD,), 0.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if (step >= first_position) & (step < first_position + POS_PAD):
            prefix = tl.where(position == step, tl.exp(log_prefix), prefix)
        if step < WIDTH - 1:
            if step < first_position + POS_PAD - 1:
                p_chosen = tl.sum(tl.load(selected + step, rank < WORLD, other=0.0), 0)
                q_chosen = tl.sum(tl.load(selected + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                ratio_ok = (p_chosen > 0.0) & (q_chosen > 0.0)
                p_safe = tl.where(p_chosen > 0.0, p_chosen, 1.0)
                q_safe = tl.where(q_chosen > 0.0, q_chosen, 1.0)
                log_prefix = tl.where(
                    ratio_ok,
                    tl.minimum(log_prefix + tl.log(p_safe) - tl.log(q_safe), 0.0),
                    -float("inf"),
                )
    local = tile * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(VocabularyOffset) + local
    active_pos = (position < limit) if HAS_LIMITS else (position < WIDTH)
    inside = active_pos[:, None] & (position[:, None] < WIDTH) & (local[None, :] < LOCAL) & (token[None, :] < VOCAB)
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        p_pos = active_pos & (position < sample_limit) & (position < WIDTH)
        p_row = tl.load(SampleIndices + row * WIDTH + position, p_pos, other=0)
        p = tl.load(P + p_row[:, None] * LOCAL + local[None, :], inside & (position[:, None] < sample_limit), other=0.0)
        q_mask = (
            inside
            & (position[:, None] < limit - 1)
            & (position[:, None] < sample_limit - 1)
            & (position[:, None] < WIDTH - 1)
        )
    else:
        p = tl.load(P + (row * WIDTH + position[:, None]) * LOCAL + local[None, :], inside, other=0.0)
        q_mask = inside & (position[:, None] < limit - 1) & (position[:, None] < WIDTH - 1)
    if POINT_MASS_PROPOSAL:
        # Q carries Drafts [batch, WIDTH - 1] (int64) directly, eliminating the dense Q buffer.
        draft_tok = tl.load(
            Q + row * (WIDTH - 1) + position,
            (position < WIDTH - 1) & (position < limit - 1),
            other=-1,
        )
        q = tl.where(q_mask & (token[None, :].to(tl.int64) == draft_tok[:, None]), 1.0, 0.0)
    else:
        q = tl.load(
            Q + (row * (WIDTH - 1) + position[:, None]) * LOCAL + local[None, :],
            q_mask,
            other=0.0,
        )
        if HAS_COPY_MASK:
            copy_row_mask = tl.load(CopyMask + row).to(tl.int64)
            is_copy = (position < 63) & (((copy_row_mask >> tl.minimum(position, 62).to(tl.int64)) & 1) != 0)
            draft_tok_c = tl.load(
                Drafts + row * (WIDTH - 1) + position,
                (position < WIDTH - 1) & (position < limit - 1),
                other=-1,
            )
            q_copy = tl.where(
                q_mask & (token[None, :].to(tl.int64) == draft_tok_c[:, None]),
                1.0,
                0.0,
            )
            q = tl.where(is_copy[:, None], q_copy, q)
    correction = tl.where(position[:, None] < limit - 1, tl.maximum(prefix[:, None] * p - q, 0.0), p)
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    noise = _token_noise(seed, offset + position[:, None], token[None, :])
    score = tl.log(correction) + noise
    score = tl.where(inside & (correction > 0) & (score == score), score, -float("inf"))
    selected_local = tl.argmax(score, 1, tie_break_left=True)
    base = Partials + (row * WIDTH + position) * PARTIAL_WORDS * BLOCKS + tile
    tl.store(base, tl.sum(correction, 1), position < WIDTH)
    tl.store(base + BLOCKS, tl.max(score, 1), position < WIDTH)
    tl.store(
        base + 2 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + selected_local).to(tl.float32), position < WIDTH
    )
    if PARTIAL_WORDS >= 5:
        fb_score = tl.log(p) + noise
        fb_score = tl.where(inside & (p > 0) & (fb_score == fb_score), fb_score, -float("inf"))
        fb_local = tl.argmax(fb_score, 1, tie_break_left=True)
        tl.store(base + 3 * BLOCKS, tl.max(fb_score, 1), position < WIDTH)
        tl.store(
            base + 4 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + fb_local).to(tl.float32), position < WIDTH
        )


@triton.jit
def _correction_records(
    Partials,
    Summary,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WORDS: tl.constexpr,
    PARTIAL_WORDS: tl.constexpr = 3,
):
    distribution = tl.program_id(0)
    tile = tl.arange(0, PAD)
    base = Partials + distribution * PARTIAL_WORDS * BLOCKS + tile
    masses = tl.load(base, tile < BLOCKS, other=0.0)
    scores = tl.load(base + BLOCKS, tile < BLOCKS, other=-float("inf"))
    ids = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=0.0)
    winner = tl.argmax(scores, 0, tie_break_left=True)
    token = tl.sum(tl.where(tile == winner, ids, 0.0), 0)
    word = tl.arange(0, WORDS)
    record = tl.where(
        word == 0, tl.sum(masses, 0), tl.where(word == 1, tl.max(scores, 0), tl.where(word == 2, token, 0.0))
    )
    if PARTIAL_WORDS >= 5:
        fb_scores = tl.load(base + 3 * BLOCKS, tile < BLOCKS, other=-float("inf"))
        fb_ids = tl.load(base + 4 * BLOCKS, tile < BLOCKS, other=0.0)
        fb_winner = tl.argmax(fb_scores, 0, tie_break_left=True)
        fb_token = tl.sum(tl.where(tile == fb_winner, fb_ids, 0.0), 0)
        record = tl.where(word == 3, tl.max(fb_scores, 0), tl.where(word == 4, fb_token, record))
    tl.store(Summary + distribution * WORDS + word, record)


@triton.jit
def _complete_block(
    Selected,
    Residual,
    Drafts,
    DraftValid,
    TargetValid,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Seeds,
    RngGeneration,
    RngOffset,
    Tokens,
    Count,
    Accepted,
    Offered,
    Valid,
    Increment,
    Survival,
    WIDTH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    VOCAB: tl.constexpr,
    RUNNING: tl.constexpr,
    RESERVATION: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    WORDS: tl.constexpr,
    SURVIVAL: tl.constexpr,
    POSITIONS: tl.constexpr,
    HAS_TARGET_FALLBACK: tl.constexpr = False,
):
    row = tl.program_id(0)
    rank = tl.arange(0, RANK_PAD)
    records = Selected + (row * WORLD + rank) * WORDS
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    valid = (
        (limit >= 1)
        & (limit <= WIDTH)
        & _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    )
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    log_prefix = tl.full((), 0.0, tl.float32)
    accepted = tl.full((), 0, tl.int32)
    step_ids = tl.arange(0, POSITIONS)
    probs = tl.full((POSITIONS,), 0.0, tl.float32)
    survivals = tl.full((POSITIONS,), -1.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if step < limit:
            mass = tl.sum(tl.load(records + 2 * (WORDS // 4) + step, rank < WORLD, other=0.0), 0)
            valid &= (tl.abs(mass - 1) <= 1e-4) & tl.load(TargetValid + row * WIDTH + step)
            if step < WIDTH - 1:
                if step < limit - 1:
                    qmass = tl.sum(tl.load(records + 3 * (WORDS // 4) + step, rank < WORLD, other=0.0), 0)
                    token = tl.load(Drafts + row * (WIDTH - 1) + step)
                    q = tl.sum(tl.load(records + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                    p = tl.sum(tl.load(records + step, rank < WORLD, other=0.0), 0)
                    valid &= (
                        (tl.abs(qmass - 1) <= 1e-4)
                        & (q > 0)
                        & (token >= 0)
                        & (token < VOCAB)
                        & tl.load(DraftValid + row * (WIDTH - 1) + step)
                    )
                    ratio_ok = (p > 0.0) & (q > 0.0)
                    p_safe = tl.where(p > 0.0, p, 1.0)
                    q_safe = tl.where(q > 0.0, q, 1.0)
                    log_prefix = tl.where(
                        ratio_ok,
                        tl.minimum(log_prefix + tl.log(p_safe) - tl.log(q_safe), 0.0),
                        -float("inf"),
                    )
                    prefix = tl.where(log_prefix > -float("inf"), tl.exp(log_prefix), 0.0)
                    probability = prefix
                    if step < limit - 2:
                        next_record = Residual + ((row * WIDTH + step + 1) * WORLD + rank) * WORDS
                        mass = tl.sum(tl.load(next_record, rank < WORLD, other=0.0), 0)
                        if HAS_TARGET_FALLBACK:
                            next_has_winner = tl.max(
                                tl.load(next_record + 1, rank < WORLD, other=-float("inf")), 0
                            ) > -float("inf")
                            # Evaluate 1.0 - prefix first so prefix == 1.0 never suffers FP32
                            # left-to-right absorption ((mass + 1.0) - 1.0 > mass), and suppress
                            # empty next residuals when prefix < 1.0 without forcing acceptance
                            # of zero-probability drafts.
                            prefix_ok = (prefix == prefix) & (prefix >= 0.0)
                            one_minus_prefix = tl.where(prefix_ok, tl.where(prefix < 1.0, 1.0 - prefix, 0.0), 1.0)
                            effective_mass = tl.where(next_has_winner & (mass > 0.0), mass, 0.0)
                            denominator = effective_mass + one_minus_prefix
                            probability = tl.where(
                                prefix_ok & (one_minus_prefix <= 0.0),
                                1.0,
                                tl.where(denominator > 0.0, effective_mass / denominator, 1.0),
                            )
                        else:
                            # Preserve exact HEAD 3-word completion behavior for legacy callers
                            # that do not supply target-supported fallback records in words 3..4.
                            denominator = mass + 1.0 - prefix
                            probability = tl.where(denominator > 0, mass / denominator, 1.0)
                    counter = (offset + step).to(tl.uint64)
                    bits, _, _, _ = tl.philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32), 0, 0)
                    draw = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
                    accepted = tl.where(draw <= probability, step + 1, accepted)
                    clamped_prob = tl.where(
                        probability == probability, tl.minimum(tl.maximum(probability, 0.0), 1.0), 0.0
                    )
                    probs = tl.where(step_ids == step, clamped_prob, probs)
    # Block verification accepts prefix >= s + 1 iff at least one independent test
    # k in s..(limit - 2) satisfies draw_k <= h_k, giving conditional survival
    # P(accepted >= s + 1 | drafts) = 1 - prod_{k=s}^{limit - 2} (1 - h_k).
    # Evaluating backward via S_s = S_{s+1} + h_s * (1 - S_{s+1}) preserves FP32
    # monotonicity and avoids catastrophic cancellation near 0.
    suffix = tl.full((), 0.0, tl.float32)
    for back in tl.static_range(WIDTH - 1):
        step = WIDTH - 2 - back
        if step < limit - 1:
            h = tl.sum(tl.where(step_ids == step, probs, 0.0), 0)
            suffix = tl.minimum(suffix + h * (1.0 - suffix), 1.0)
            survivals = tl.where(step_ids == step, suffix, survivals)
    correction = Residual + ((row * WIDTH + accepted) * WORLD + rank) * WORDS
    corr_winners = tl.load(correction + 1, rank < WORLD, other=-float("inf"))
    corr_ids = tl.load(correction + 2, rank < WORLD, other=0.0)
    if HAS_TARGET_FALLBACK:
        corr_has_winner = tl.max(corr_winners, 0) > -float("inf")
        fb_winners = tl.load(correction + 3, rank < WORLD, other=-float("inf"))
        fb_ids = tl.load(correction + 4, rank < WORLD, other=0.0)
        winners = tl.where(corr_has_winner, corr_winners, fb_winners)
        ids = tl.where(corr_has_winner, corr_ids, fb_ids)
    else:
        winners = corr_winners
        ids = corr_ids
    selected_rank = tl.argmax(winners, 0, tie_break_left=True)
    next_token = tl.sum(tl.where(rank == selected_rank, ids, 0.0), 0).to(tl.int64)
    valid &= tl.max(winners, 0) > -float("inf")
    draft = tl.load(Drafts + row * (WIDTH - 1) + step_ids, step_ids < WIDTH - 1, other=-1)
    output = tl.where(step_ids < accepted, draft, next_token)
    tl.store(Tokens + row * WIDTH + step_ids, tl.where(valid & (step_ids <= accepted), output, -1), step_ids < WIDTH)
    tl.store(Survival + row * SURVIVAL + step_ids, tl.where(valid, survivals, -1.0), step_ids < SURVIVAL)
    tl.store(Valid + row, valid)
    tl.store(Offered + row, tl.minimum(tl.maximum(limit - 1, 0), WIDTH - 1))
    tl.store(Accepted + row, tl.where(valid, accepted, 0))
    tl.store(Count + row, tl.where(valid, accepted + 1, 0))
    tl.store(Increment + row, tl.where(valid, RESERVATION, 0))


@triton.jit
def _coupled_gumbel_target_tiles(
    VocabularyOffset,
    RawLogits,
    SampleIndices,
    Partials,
    Params,
    TopK,
    GrammarEnabled,
    LogprobsRequested,
    ConsumedTokens,
    RequestSeeds,
    Slots,
    GrammarRowMaskIndex,
    RowOffsets,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    HAS_LOGPROBS: tl.constexpr = False,
    HAS_ASYNC_GRAMMAR: tl.constexpr = False,
    HAS_ROW_OFFSETS: tl.constexpr = False,
    MAX_PACKED_ROWS: tl.constexpr = 1,
):
    """Direct Gumbel-max target scores over raw logits in vocabulary tiles."""
    tile = tl.program_id(0)
    row_step = tl.program_id(1)
    row = row_step // WIDTH
    position = row_step % WIDTH
    raw_slot = tl.load(Slots + row)
    valid_slot = (raw_slot >= 0) & (raw_slot < CAPACITY)
    slot = tl.minimum(tl.maximum(raw_slot.to(tl.int64), 0), CAPACITY - 1)
    params_base = Params + slot * PARAMETERS
    temperature = tl.load(params_base + 0)
    top_p = tl.load(params_base + 1)
    min_p = tl.load(params_base + 2)
    repeat = tl.load(params_base + 3)
    presence = tl.load(params_base + 4)
    frequency = tl.load(params_base + 5)
    top_k = tl.load(TopK + slot)
    grammar_on = tl.load(GrammarEnabled + slot) != 0
    if HAS_ASYNC_GRAMMAR:
        base_row = tl.load(RowOffsets + row).to(tl.int64) if HAS_ROW_OFFSETS else row.to(tl.int64) * WIDTH
        packed_row = base_row + position.to(tl.int64)
        in_range = (packed_row >= 0) & (packed_row < MAX_PACKED_ROWS)
        safe_packed = tl.minimum(tl.maximum(packed_row, 0), MAX_PACKED_ROWS - 1)
        rmi = tl.load(GrammarRowMaskIndex + safe_packed, in_range, other=-1).to(tl.int64)
        grammar_on = grammar_on | (rmi >= 0)
    if HAS_LOGPROBS:
        logprobs_flag = tl.load(LogprobsRequested + slot) != 0
    else:
        logprobs_flag = tl.full((), 0, tl.int1) != 0
    temp_finite = (temperature == temperature) & (tl.abs(temperature) < float("inf"))
    neutral_params = (
        (repeat == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    eligible = (
        valid_slot
        & temp_finite
        & (temperature > 0.0)
        & (top_p == 1.0)
        & ((top_k == 0) | (top_k == -1))
        & (min_p == 0.0)
        & neutral_params
        & (~grammar_on)
        & (~logprobs_flag)
    )
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    vocab_offset = tl.load(VocabularyOffset).to(tl.int64)
    global_id = vocab_offset + local_id.to(tl.int64)
    valid_tok = (local_id < LOCAL) & (global_id < VOCAB)
    if HAS_INDICES:
        logit_row = tl.load(SampleIndices + row_step).to(tl.int64)
    else:
        logit_row = row_step.to(tl.int64)
    safe_temp = tl.where(temperature > 0.0, temperature, 1.0)
    inv_t = tl.div_rn(1.0, safe_temp)
    raw = tl.load(
        RawLogits + logit_row * LOCAL + local_id,
        valid_tok,
        other=-float("inf"),
    ).to(tl.float32)
    req_seed = tl.load(RequestSeeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    consumed = tl.load(ConsumedTokens + slot).to(tl.int64)
    score = raw * inv_t + _token_noise(req_seed, consumed + position.to(tl.int64), global_id)
    raw_bad = valid_tok & ((raw != raw) | (raw == float("inf")))
    score_bad = eligible & valid_tok & ((score != score) | (score == float("inf")))
    elem_invalid = eligible & (raw_bad | score_bad)
    tile_invalid = (tl.sum(elem_invalid.to(tl.int32), 0) != 0).to(tl.float32)
    finite_score = (score == score) & (tl.abs(score) < float("inf"))
    score = tl.where(eligible & valid_tok & finite_score, score, -float("inf"))
    local_max = tl.max(score, 0)
    local_index = tl.argmax(score, 0, tie_break_left=True)
    winner = vocab_offset + tile * BLOCK + local_index
    base = Partials + row_step * (3 * BLOCKS) + tile
    tl.store(base, local_max)
    tl.store(base + BLOCKS, winner.to(tl.float32))
    tl.store(base + 2 * BLOCKS, tile_invalid)


@triton.jit
def _coupled_gumbel_target_summary(
    VocabularyOffset,
    Partials,
    Summary,
    BLOCKS: tl.constexpr = 1,
    PAD: tl.constexpr = 1,
    WORDS: tl.constexpr = 32,
):
    """Reduce per-tile direct Gumbel maxima into one per-rank score/winner record."""
    distribution = tl.program_id(0)
    tile = tl.arange(0, PAD)
    base = Partials + distribution * (3 * BLOCKS) + tile
    maxima = tl.load(base, tile < BLOCKS, other=-float("inf"))
    ids = tl.load(base + BLOCKS, tile < BLOCKS, other=0.0)
    invalids = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=0.0)
    winner_tile = tl.argmax(maxima, 0, tie_break_left=True)
    maximum = tl.max(maxima, 0)
    winner = tl.sum(tl.where(tile == winner_tile, ids, 0.0), 0)
    any_invalid = (tl.sum((invalids != 0.0).to(tl.int32), 0) != 0).to(tl.float32)
    word = tl.arange(0, WORDS)
    record = tl.where(
        word == 0,
        maximum,
        tl.where(word == 1, winner, tl.where(word == 4, any_invalid, 0.0)),
    )
    tl.store(Summary + distribution * WORDS + word, record)


@triton.jit
def _coupled_gumbel_complete_block(
    VocabularyOffset,
    CoupledGathered,
    Drafts,
    Limits,
    Tokens,
    Count,
    Accepted,
    Offered,
    Valid,
    Increment,
    Survival,
    Params,
    TopK,
    GrammarEnabled,
    LogprobsRequested,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    GrammarRowMaskIndex,
    RowOffsets,
    WIDTH: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    SURVIVAL: tl.constexpr = 1,
    POSITIONS: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    WORLD_PAD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    PARAMETERS: tl.constexpr = 6,
    HAS_LIMITS: tl.constexpr = False,
    HAS_LOGPROBS: tl.constexpr = False,
    HAS_ASYNC_GRAMMAR: tl.constexpr = False,
    HAS_ROW_OFFSETS: tl.constexpr = False,
    MAX_PACKED_ROWS: tl.constexpr = 1,
    SUMMARY_COLS: tl.constexpr = 32,
):
    """Merge coupled Gumbel prefix acceptance into per-row speculative acceptance fields."""
    row = tl.program_id(0)
    raw_slot = tl.load(Slots + row)
    valid_slot = (raw_slot >= 0) & (raw_slot < CAPACITY)
    slot = tl.minimum(tl.maximum(raw_slot.to(tl.int64), 0), CAPACITY - 1)
    params_base = Params + slot * PARAMETERS
    temperature = tl.load(params_base + 0)
    top_p = tl.load(params_base + 1)
    min_p = tl.load(params_base + 2)
    repeat = tl.load(params_base + 3)
    presence = tl.load(params_base + 4)
    frequency = tl.load(params_base + 5)
    top_k = tl.load(TopK + slot)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    grammar_on = tl.load(GrammarEnabled + slot) != 0
    step_ids = tl.arange(0, POSITIONS)
    if HAS_ASYNC_GRAMMAR:
        base_row = tl.load(RowOffsets + row).to(tl.int64) if HAS_ROW_OFFSETS else row.to(tl.int64) * WIDTH
        packed_rows = base_row + step_ids.to(tl.int64)
        active_limit = tl.minimum(tl.maximum(limit, 0), WIDTH)
        in_range = (step_ids < active_limit) & (packed_rows >= 0) & (packed_rows < MAX_PACKED_ROWS)
        safe_packed = tl.minimum(tl.maximum(packed_rows, 0), MAX_PACKED_ROWS - 1)
        rmi = tl.load(GrammarRowMaskIndex + safe_packed, mask=in_range, other=-1).to(tl.int64)
        grammar_on = grammar_on | (tl.sum((in_range & (rmi >= 0)).to(tl.int32), axis=0) != 0)
    if HAS_LOGPROBS:
        logprobs_flag = tl.load(LogprobsRequested + slot) != 0
    else:
        logprobs_flag = tl.full((), 0, tl.int1) != 0
    temp_finite = (temperature == temperature) & (tl.abs(temperature) < float("inf"))
    neutral_params = (
        (repeat == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    eligible = (
        valid_slot
        & temp_finite
        & (temperature > 0.0)
        & (top_p == 1.0)
        & ((top_k == 0) | (top_k == -1))
        & (min_p == 0.0)
        & neutral_params
        & (~grammar_on)
        & (~logprobs_flag)
    )
    live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid_row = (limit >= 1) & (limit <= WIDTH) & live
    coupled_sel = valid_row & eligible
    ranks = tl.arange(0, WORLD_PAD)
    rank_mask = ranks < WORLD
    row_finite = tl.full((), 1, tl.int1)
    accepted = tl.zeros((), dtype=tl.int32)
    prefix_ok = valid_row
    bonus_id = tl.full((), -1, dtype=tl.int64)
    # Single runtime loop over WIDTH with vectorized rank reduction avoids static
    # WIDTH x WORLD unrolling and eliminates the winners[POSITIONS] local stack spill
    # (which otherwise inflates CU_LIMIT_STACK_SIZE to 4096 B across all SMs).
    for step in range(WIDTH):
        record_base = CoupledGathered + (row * WIDTH + step) * (WORLD * SUMMARY_COLS)
        values = tl.load(record_base + ranks * SUMMARY_COLS, mask=rank_mask, other=-float("inf"))
        token_ids = tl.load(record_base + ranks * SUMMARY_COLS + 1, mask=rank_mask, other=0.0).to(tl.int64)
        rank_invalids = tl.load(record_base + ranks * SUMMARY_COLS + 4, mask=rank_mask, other=0.0) != 0.0
        val_is_nan = values != values
        step_invalid = tl.sum((rank_mask & (rank_invalids | val_is_nan)).to(tl.int32), axis=0) != 0
        clean_values = tl.where(rank_mask & (~val_is_nan), values, -float("inf"))
        best_value = tl.max(clean_values, axis=0)
        tied_ids = tl.where(
            rank_mask & (~val_is_nan) & (clean_values == best_value),
            token_ids,
            tl.full((WORLD_PAD,), 1 << 30, dtype=tl.int64),
        )
        best_id = tl.min(tied_ids, axis=0)
        step_active = step < limit
        step_ok = (
            (~step_invalid)
            & (best_value > -float("inf"))
            & (best_value < float("inf"))
            & (best_value == best_value)
            & (best_id >= 0)
            & (best_id < VOCAB)
        )
        row_finite = row_finite & ((~step_active) | step_ok)
        bonus_id = tl.where(prefix_ok & (step == accepted), best_id, bonus_id)
        if WIDTH > 1:
            safe_draft_step = tl.minimum(step, WIDTH - 2)
            draft_token = tl.load(
                Drafts + row * (WIDTH - 1) + safe_draft_step,
                mask=(step < WIDTH - 1),
                other=-1,
            )
            matches = (step < limit - 1) & (draft_token == best_id)
            prefix_ok = prefix_ok & matches
            accepted = tl.where(prefix_ok, step + 1, accepted)
    coupled_valid = valid_row & row_finite
    accepted = tl.where(coupled_valid, accepted, 0)
    proposed = tl.where(coupled_valid, accepted + 1, 0)
    coupled_offered = tl.where(coupled_valid, tl.minimum(tl.maximum(limit - 1, 0), WIDTH - 1), 0)
    if WIDTH > 1:
        drafts_vec = tl.load(
            Drafts + row * (WIDTH - 1) + step_ids,
            mask=(step_ids < (WIDTH - 1)),
            other=-1,
        )
        emitted = tl.where(step_ids < accepted, drafts_vec, bonus_id)
    else:
        emitted = tl.full((POSITIONS,), 0, dtype=tl.int64) + bonus_id
    coupled_tokens = tl.where(
        coupled_valid & (step_ids <= accepted),
        emitted,
        tl.full((POSITIONS,), -1, tl.int64),
    )
    coupled_survival = tl.where(
        coupled_valid & (step_ids < accepted),
        tl.full((POSITIONS,), 1.0, tl.float32),
        tl.where(
            coupled_valid & (step_ids < coupled_offered),
            tl.zeros((POSITIONS,), tl.float32),
            tl.full((POSITIONS,), -1.0, tl.float32),
        ),
    )
    old_valid = tl.load(Valid + row)
    old_accepted = tl.load(Accepted + row)
    old_count = tl.load(Count + row)
    old_offered = tl.load(Offered + row)
    old_increment = tl.load(Increment + row)
    old_tokens = tl.load(Tokens + row * WIDTH + step_ids, step_ids < WIDTH, other=-1)
    tl.store(Tokens + row * WIDTH + step_ids,
             tl.where(coupled_sel, coupled_tokens, old_tokens), step_ids < WIDTH)
    if SURVIVAL > 0:
        old_survival = tl.load(Survival + row * SURVIVAL + step_ids, step_ids < SURVIVAL, other=-1.0)
        tl.store(Survival + row * SURVIVAL + step_ids,
                 tl.where(coupled_sel, coupled_survival, old_survival), step_ids < SURVIVAL)
    tl.store(Valid + row, tl.where(coupled_sel, coupled_valid, old_valid))
    tl.store(Accepted + row, tl.where(coupled_sel, accepted, old_accepted))
    tl.store(Count + row, tl.where(coupled_sel, proposed, old_count))
    tl.store(Offered + row, tl.where(coupled_sel, coupled_offered, old_offered))
    tl.store(Increment + row, tl.where(coupled_sel, tl.full((), 0, tl.int64), old_increment))


def sampling_policy_uses_filters(sampling) -> bool:
    """Return whether a declared sampling policy permits top-k, top-p, or min-p filtering."""
    if sampling is None:
        return False
    return (
        sampling.top_p != 1
        or sampling.top_k > 0
        or sampling.min_p != 0
        or bool({"top_p", "top_k", "min_p"} & set(sampling.ranges))
    )


class PreparedVocabularySoftmax:
    """Local FP32 distributions with global target cutoffs and full-softmax proposals.

    Targets apply top-k, then top-p including boundary ties, then min-p.
    Fixed unfiltered policies can omit the radix passes; unexpected filters then
    invalidate the row. Proposals retain the distribution used for the draw. Penalties,
    temperature and grammar use global token IDs and the committed histogram.
    """

    def __init__(
        self,
        logits,
        probabilities,
        valid,
        requests,
        slots,
        generations,
        live_rows,
        candidates,
        *,
        start,
        runtime,
        session,
        coordinator,
        name,
        workspace=None,
        apply_filters=False,
        embedding=None,
        head=None,
        pending=None,
        seeds=None,
        offsets=None,
        tokens=None,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        stage_rows: bool = False,
        tile_rows: int | None = None,
        raw_lse=None,
        logprob_requested=None,
        sample_indices=None,
        sample_limits=None,
        active_steps=None,
        score_block: int = DEFAULT_VERIFY_SCORE_BLOCK,
        markov_batched_opt: int = DEFAULT_MARKOV_BATCHED_OPT,
        fused_summary: bool = False,
        row_offsets=None,
        grammar_delivery=None,
        track_second_max: bool = False,
        coupled_gumbel: bool = False,
        couple_td: float = DEFAULT_COUPLE_TD,
    ):
        sample = tokens is not None
        if type(track_second_max) is not bool:
            raise TypeError("track_second_max must be a boolean")
        if type(coupled_gumbel) is not bool:
            raise TypeError("coupled_gumbel must be a boolean")
        if (
            isinstance(couple_td, bool)
            or not isinstance(couple_td, (int, float))
            or not math.isfinite(float(couple_td))
            or float(couple_td) <= 0.0
        ):
            raise ValueError("couple_td must be a finite positive float")
        self.track_second_max = track_second_max
        self.coupled_gumbel = coupled_gumbel
        self.couple_td = float(couple_td)
        has_indices = sample_indices is not None
        if has_indices:
            if sample:
                raise ValueError("indexed compact vocabulary logits apply only to target softmax")
            if token_limits is None or sample_limits is None:
                raise ValueError("indexed compact vocabulary logits require token_limits and sample_limits")
            if (
                logits.ndim != 2
                or logits.dtype not in (torch.bfloat16, torch.float32)
                or logits.stride(-1) != 1
                or valid.ndim != 2
            ):
                raise ValueError("indexed vocabulary logits require 2D BF16/FP32 [tokens,local vocabulary] and 2D valid")
            b, w = valid.shape
            local = logits.shape[1]
            prob_shape = tuple(logits.shape)
        else:
            if logits.ndim != 3 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(-1) != 1:
                raise ValueError("vocabulary logits require BF16/FP32 [batch,width,local vocabulary]")
            b, w, local = logits.shape
            prob_shape = (b, w, local)
        _geometry(b, w + 1 if sample else w)
        world = 1 if runtime is None else runtime.world_size
        if (
            type(start) is not int
            or start < 0
            or start % local
            or start + local > local * world
            or not (local * (world - 1) < requests.vocab_size <= local * world)
            or requests.vocab_size > 2**24
        ):
            raise ValueError("vocabulary shards require equal contiguous partitions covering exactly the vocabulary")
        device = logits.device
        _metadata(requests, slots, generations, live_rows, b, device)
        _tensor(probabilities, prob_shape, torch.float32, device, "local probabilities")
        _tensor(valid, (b, w), torch.bool, device, "distribution validity")
        _tensor(candidates, (b, w if sample else w - 1), torch.int64, device, "candidate prefix IDs")
        if has_indices:
            _tensor(sample_indices, (b * w,), torch.int64, device, "sample indices")
            _tensor(sample_limits, (b,), torch.int32, device, "sample limits")
        if active_steps is not None:
            if not sample or type(active_steps) is not int or not 0 <= active_steps <= w:
                raise ValueError("active_steps must be an integer within 0..=width for proposal sampling")
        self.active_steps = w if (not sample or active_steps is None) else active_steps
        self.sample_indices, self.sample_limits, self.has_indices = sample_indices, sample_limits, has_indices
        if type(score_block) is not int or score_block not in ALLOWED_VERIFY_SCORE_BLOCKS:
            raise ValueError(f"score_block must be one of {ALLOWED_VERIFY_SCORE_BLOCKS}, got {score_block!r}")
        if type(markov_batched_opt) is not int or markov_batched_opt not in ALLOWED_MARKOV_BATCHED_OPTS:
            raise ValueError(
                f"markov_batched_opt must be one of {ALLOWED_MARKOV_BATCHED_OPTS}, got {markov_batched_opt!r}"
            )
        if type(fused_summary) is not bool:
            raise TypeError("fused_summary must be a boolean")
        blocks = triton.cdiv(local, 256)
        if tile_masses is not None and norm_stats is not None:
            raise ValueError("vocabulary distribution accepts either tile_masses or norm_stats, not both")
        if tile_masses is not None:
            _tensor(tile_masses, (b, w, blocks), torch.float32, device, "tile probability masses")
        if norm_stats is not None:
            _tensor(norm_stats, (b, w, NORM_STATS_WORDS), torch.float32, device, "deferred normalization stats")
        if token_limits is not None:
            _tensor(token_limits, (b,), torch.int32, device, "token limits")
        if confidence is not None:
            _tensor(confidence, (b, w), torch.float32, device, "distribution confidence")
        raw_lse_mismatch = (raw_lse is None) != (logprob_requested is None)
        coupled_proposal_flags = bool(sample and coupled_gumbel and raw_lse is None and logprob_requested is not None)
        if sample and raw_lse is not None:
            raise ValueError("raw logprobs require a target distribution, raw LSE output and request flags")
        if raw_lse_mismatch and not coupled_proposal_flags:
            raise ValueError("raw logprobs require a target distribution, raw LSE output and request flags")
        if coupled_proposal_flags and logprob_requested is not None:
            _tensor(logprob_requested, (requests.capacity,), torch.int32, device, "coupled proposal logprob_requested")
        self.raw_lse, self.logprob_requested = raw_lse, logprob_requested
        self.has_raw_lse = raw_lse is not None
        if self.has_raw_lse:
            if not logits.is_contiguous():
                raise ValueError("raw logprobs require contiguous target logits")
            _tensor(raw_lse, (b, w), torch.float32, device, "raw logprob LSE")
            _tensor(logprob_requested, (requests.capacity,), torch.int32, device, "logprob_requested")
        self.markov = embedding is not None
        fp8 = isinstance(head, RowScaledFP8MarkovWeight)
        values = head.values if fp8 else head
        scale = head.scale if fp8 else None
        if sample:
            _tensor(tokens, (b, w), torch.int64, device, "proposal tokens")
            _tensor(seeds, (b,), torch.int64, device, "proposal seeds")
            _tensor(offsets, (b,), torch.int64, device, "proposal offsets")
            if self.markov:
                if (
                    embedding.dtype != torch.bfloat16
                    or embedding.ndim != 2
                    or embedding.shape[0] != requests.vocab_size
                    or not embedding.is_contiguous()
                    or values.shape != (local, embedding.shape[1])
                    or not values.is_contiguous()
                    or values.dtype != (torch.float8_e4m3fn if fp8 else torch.bfloat16)
                    or embedding.shape[1] % 64
                    or values.device != device
                    or embedding.device != device
                ):
                    raise ValueError(
                        "Markov proposals require replicated BF16 embeddings and a contiguous BF16/E4M3 head shard"
                    )
                _tensor(pending, (b,), torch.int64, device, "pending tokens")
                if fp8:
                    record_numeric_tensor(values)
                    record_numeric_tensor(scale)
        elif self.markov:
            raise ValueError("target softmax cannot attach proposal Markov weights")
        if type(stage_rows) is not bool:
            raise TypeError("stage_rows must be a boolean")
        if stage_rows and not (sample and self.markov):
            raise ValueError("stage_rows needs Markov proposals")
        self.stage_rows = stage_rows
        if tile_rows is not None and (type(tile_rows) is not int or tile_rows < 1):
            raise ValueError("tile_rows must be a positive integer or None")
        if tile_rows is not None and not (sample and self.markov):
            raise ValueError("tile_rows needs Markov proposals")
        self.tile_rows = tile_rows
        self.logits, self.probabilities, self.valid = logits, probabilities, valid
        self.tile_masses, self.has_masses = tile_masses, tile_masses is not None
        self.norm_stats, self.deferred_normalize = norm_stats, norm_stats is not None
        self.limits, self.has_token_limits = token_limits, token_limits is not None
        self.confidence, self.has_confidence = confidence, confidence is not None
        from hyperflare_recipes.components.grammar_delivery import resolve_grammar_delivery

        grammar_delivery = resolve_grammar_delivery(requests, grammar_delivery, enabled=not sample)
        if grammar_delivery is not None and grammar_delivery.mask_words < (requests.vocab_size + 31) // 32:
            raise ValueError("grammar_delivery.mask_words must cover vocabulary softmax vocabulary")
        if row_offsets is not None:
            _tensor(row_offsets, (b,), torch.int32, device, "row offsets")
        self.grammar_delivery = grammar_delivery
        self.row_offsets = row_offsets if grammar_delivery is not None else None
        self.has_row_offsets = self.row_offsets is not None
        self._grammar_wait = None
        if grammar_delivery is not None:
            from ignition.components.grammar_delivery import PreparedGrammarWait

            self._grammar_wait = PreparedGrammarWait(grammar_delivery)
        self.state, self.slots, self.generations, self.live_rows = requests, slots, generations, live_rows
        self.consumed_tokens = None
        self.request_seeds = None
        if self.coupled_gumbel and sample:
            consumed = getattr(requests, "consumed_tokens", None)
            raw_seed = getattr(requests, "seed", None)
            if not isinstance(consumed, torch.Tensor) or not isinstance(raw_seed, torch.Tensor):
                raise ValueError(
                    "coupled Gumbel proposals require request consumed_tokens and seed tensors"
                )
            _tensor(consumed, (requests.capacity,), torch.int64, device, "coupled Gumbel consumed_tokens")
            if (
                tuple(raw_seed.shape) != (requests.capacity,)
                or raw_seed.device != device
                or not raw_seed.is_contiguous()
                or raw_seed.dtype not in (torch.uint64, torch.int64)
            ):
                raise ValueError(
                    "coupled Gumbel request seed must be contiguous uint64/int64 of shape "
                    f"({requests.capacity},) on {device}"
                )
            self.consumed_tokens = consumed
            self.request_seeds = raw_seed.view(torch.int64) if raw_seed.dtype == torch.uint64 else raw_seed
        self.candidates, self.start, self.world, self.batch, self.width, self.local = (
            candidates,
            start,
            world,
            b,
            w,
            local,
        )
        # Rank-local vocabulary placement is a binding, so TP peers reuse the
        # same compiled computation while retaining their own global token IDs.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))
        self.embedding, self.head, self.scale, self.pending = embedding, values, scale, pending
        self.seeds, self.offsets, self.tokens, self.sample = seeds, offsets, tokens, sample
        self.step_gated = bool(sample and self.has_token_limits and self.width > 1 and self.active_steps > 0)
        self.batched_finish = bool(sample and self.markov and self.active_steps > 1)
        self.use_tiled_markov = bool(
            self.batched_finish and self.markov and stage_rows and scale is not None
            and tile_rows is None and 17 <= b <= 32 and values.shape[1] % 64 == 0
        )
        self.markov_batched_opt = int(markov_batched_opt)
        self.use_batched_markov = bool(
            not self.use_tiled_markov
            and self.markov
            and self.sample
            and b >= 2
            and values.shape[1] >= 64
            and self.tile_rows != 1
        )
        # 1-wave C1 (B=1, non-batched non-tiled Markov) uses BLOCK=256 / CHUNK=32 / num_warps=8;
        # 2D batched Markov uses BLOCK=128 / num_warps=8; target verify defaults to score_block=2048.
        self._c1_markov = bool(self.markov and self.sample and not self.use_tiled_markov and not self.use_batched_markov)
        self.score_block = 256
        self.markov_chunk = 32 if self._c1_markov else 64
        self.score_num_warps = 8 if self._c1_markov else 4
        if not self.sample:
            self.score_block = int(score_block)
            self.score_num_warps = 8 if self.score_block >= 1024 else 4
        elif self.use_batched_markov:
            self.score_block = 128
            self.score_num_warps = 8
        score_blocks = triton.cdiv(local, self.score_block)
        self.raw_tiles = score_blocks if self.has_raw_lse else 0
        summary_rows = b if sample else b * w
        self.fused_summary = bool(fused_summary) and not (not sample and apply_filters)
        if self.use_batched_markov and self.markov_batched_opt == 2 and b >= 8:
            self.fused_summary = False
        self.arrival_counts = (
            persistent_zeros((summary_rows,), torch.int32, device) if self.fused_summary else None
        )
        gathered_shape = (
            (self.active_steps, b, world * SUMMARY_WORDS)
            if self.batched_finish
            else (summary_rows, world * SUMMARY_WORDS)
        )
        staged_shape = (
            ((self.active_steps, b, embedding.shape[1]) if self.batched_finish else (b, embedding.shape[1]))
            if stage_rows
            else None
        )
        partial_words = 5 + int(self.has_confidence) + int(self.track_second_max)
        self.scratch = bind_scratch(
            dict(
                partials=((summary_rows, partial_words, score_blocks), torch.float32),
                summary=((summary_rows, SUMMARY_WORDS), torch.float32),
                gathered=(gathered_shape, torch.float32),
                **({"step_gates": ((self.active_steps, 4), torch.int32)} if self.step_gated else {}),
                **({"raw_stats": ((b, w, self.raw_tiles, 2), torch.float32)} if self.raw_tiles else {}),
                **({"staged": (staged_shape, torch.bfloat16)} if stage_rows else {}),
                **({"markov_bias": ((b, local), torch.float32)} if self.use_tiled_markov else {}),
            ),
            device=device,
            workspace=workspace,
        )
        self._gathered_views = (
            tuple(self.scratch["gathered"][i] for i in range(self.active_steps)) if self.batched_finish else ()
        )
        self._staged_views = (
            tuple(self.scratch["staged"][i] for i in range(self.active_steps))
            if (stage_rows and self.batched_finish)
            else ()
        )
        self._step_gate_views = (
            tuple(self.scratch["step_gates"][i, :1] for i in range(self.active_steps)) if self.step_gated else ()
        )
        gather_output = self._gathered_views[0] if self.batched_finish else self.scratch["gathered"]
        self.gather = PreparedAllGather(
            self.scratch["summary"],
            gather_output,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".statistics",
            has_gate=self.step_gated,
        )
        self.filter_gather = None
        if not sample and apply_filters:
            self.filter_gather = PreparedAllGather(
                self.scratch["summary"], self.scratch["gathered"], runtime=runtime,
                session=session, coordinator=coordinator, name=name + ".cutoffs", has_gate=True,
            )
        self.step_gate_kernel = None
        self.steps = None
        self.batched_normalize = None

    def prepare(self):
        from ignition.components.sampling import RUNNING

        b, w, local, s, state = self.batch, self.width, self.local, self.scratch, self.state
        blocks = triton.cdiv(local, 256)
        score_blocks = triton.cdiv(local, self.score_block)
        use_batched_markov = self.use_batched_markov
        rows_per_cta = min(b, self.tile_rows or 16, 16) if use_batched_markov else 1
        if self.step_gated:
            self.step_gate_kernel = prepare_triton(
                _prepare_proposal_step_gates,
                (
                    self.limits,
                    self.valid,
                    self.tokens,
                    self.confidence,
                    s["step_gates"],
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                ),
                (1, 1, 1),
                BATCH=b,
                WIDTH=w,
                ACTIVE_STEPS=self.active_steps,
                BATCH_PAD=triton.next_power_of_2(b),
                STEP_PAD=triton.next_power_of_2(w),
                CAPACITY=state.capacity,
                RUNNING=RUNNING,
                HAS_CONFIDENCE=self.has_confidence,
                HAS_LIVENESS=True,
                num_warps=4,
            )
        steps = []
        logit_step_stride = 0 if self.has_indices else self.logits.stride(1)
        for step in range(self.active_steps if self.sample else 1):
            summary_rows = b if self.sample else b * w
            step_gate_arg = self._step_gate_views[step] if self.step_gated else None
            staged_step = self._staged_views[step] if (self.stage_rows and self.batched_finish) else s.get("staged")
            score_embedding = (
                s["markov_bias"]
                if self.use_tiled_markov
                else staged_step
                if self.stage_rows
                else self.embedding
            )
            score_prefix_args = (
                self.vocabulary_offset,
                self.logits,
                self.probabilities,
                s["partials"],
                score_embedding,
                self.head,
                self.scale,
                self.pending,
                self.candidates,
                state.histogram,
                self.slots,
                self.generations,
                self.live_rows,
                state.generation,
                state.status,
                state.parameters,
                state.top_k if self.filter_gather is None else None,
                state.grammar_mask,
                state.grammar_enabled,
                self.seeds,
                self.offsets,
                self.limits,
            )
            score_stride_args = (
                self.logits.stride(0),
                logit_step_stride,
                state.histogram.stride(0),
                state.grammar_mask.stride(0),
            )
            score_kwargs = dict(
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                DRAFTS=self.candidates.shape[1],
                PREFIX=step if self.sample else w - 1,
                BLOCKS=score_blocks,
                CAPACITY=state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                MARKOV=self.markov,
                RANK=64 if self.head is None else self.head.shape[1],
                FP8=self.scale is not None,
                SAMPLE=self.sample,
                STEP=step,
                BLOCK=self.score_block,
                HAS_LIMITS=self.has_token_limits,
                STAGED=self.stage_rows,
                PARAMETERS=state.parameters.shape[1],
                HAS_GATE=self.step_gated,
                HAS_CONFIDENCE=self.has_confidence,
                HAS_SECOND_MAX=self.track_second_max,
                COUPLED_GUMBEL=self.coupled_gumbel,
                COUPLE_TD=self.couple_td,
                num_warps=self.score_num_warps,
                enable_fp_fusion=False,
            )
            coupled_logprobs_arg = (
                self.logprob_requested if (self.coupled_gumbel and self.sample) else None
            )
            coupled_consumed_arg = (
                self.consumed_tokens if (self.coupled_gumbel and self.sample) else None
            )
            coupled_seeds_arg = (
                self.request_seeds if (self.coupled_gumbel and self.sample) else None
            )
            pre_ops = []
            if self.stage_rows and (not self.batched_finish or step == 0):
                pre_ops.append(
                    prepare_triton(
                        _stage_markov_rows,
                        (self.embedding, self.pending, self.candidates, staged_step, step_gate_arg),
                        (b, 1, 1),
                        DRAFTS=self.candidates.shape[1],
                        VOCAB=state.vocab_size,
                        RANK=self.head.shape[1],
                        RANK_PAD=triton.next_power_of_2(self.head.shape[1]),
                        STEP=step,
                        HAS_GATE=self.step_gated,
                        num_warps=1,
                    )
                )
            if self.use_tiled_markov:
                pre_ops.append(
                    prepare_triton(
                        _markov_gemm_bias,
                        (staged_step, self.head, self.scale, s["markov_bias"], step_gate_arg),
                        (triton.cdiv(local, 256), 1, 1),
                        LOCAL=local,
                        RANK=self.head.shape[1],
                        BATCH=b,
                        BLOCK_M=256,
                        BLOCK_N=max(16, triton.next_power_of_2(b)),
                        BLOCK_K=64,
                        HAS_GATE=self.step_gated,
                        num_warps=4,
                    )
                )
            if use_batched_markov:
                batched_kernel = (
                    _score_tiles_markov_batched_t
                    if self.markov_batched_opt == 3
                    else _score_tiles_markov_batched
                )
                score = prepare_triton(
                    batched_kernel,
                    (*score_prefix_args, step_gate_arg, s["summary"], self.arrival_counts, *score_stride_args,
                     coupled_logprobs_arg, coupled_consumed_arg, coupled_seeds_arg),
                    (score_blocks, triton.cdiv(b, rows_per_cta), 1),
                    ROWS_PER_CTA=rows_per_cta,
                    FUSE_SUMMARY=self.fused_summary,
                    SUMMARY_PAD=triton.next_power_of_2(score_blocks),
                    OPT_BATCHED_SUMMARY=(self.markov_batched_opt != 0),
                    **score_kwargs,
                )
            else:
                gd = self.grammar_delivery
                row_offsets_arg = self.row_offsets if self.has_row_offsets else self.slots
                rmi_arg = gd.row_mask_index if gd is not None else self.slots
                compact_arg = gd.masks if gd is not None else state.grammar_mask
                async_stride = gd.masks.stride(0) if gd is not None else 1
                score = prepare_triton(
                    _score_tiles,
                    (
                        *score_prefix_args,
                        self.sample_indices,
                        self.sample_limits,
                        step_gate_arg,
                        *score_stride_args,
                        self.logprob_requested if self.has_raw_lse else None,
                        s.get("raw_stats"),
                        s["summary"],
                        self.arrival_counts,
                        row_offsets_arg,
                        rmi_arg,
                        compact_arg,
                        async_stride,
                        coupled_logprobs_arg,
                        coupled_consumed_arg,
                        coupled_seeds_arg,
                    ),
                    (score_blocks, summary_rows, 1),
                    PRECOMPUTED_BIAS=self.use_tiled_markov,
                    HAS_INDICES=self.has_indices,
                    MARKOV_CHUNK=self.markov_chunk,
                    HAS_RAW_LSE=self.has_raw_lse,
                    FUSE_SUMMARY=self.fused_summary,
                    SUMMARY_PAD=triton.next_power_of_2(score_blocks),
                    RAW_TILES=self.raw_tiles,
                    RAW_PAD=triton.next_power_of_2(self.raw_tiles) if self.raw_tiles else 0,
                    HAS_ASYNC_GRAMMAR=gd is not None,
                    HAS_ROW_OFFSETS=self.has_row_offsets,
                    MAX_PACKED_ROWS=gd.max_packed_rows if gd is not None else 1,
                    **score_kwargs,
                )
            summary = (
                None
                if self.fused_summary
                else prepare_triton(
                    _softmax_records,
                    (
                        s["partials"],
                        s["summary"],
                        s.get("raw_stats"),
                        self.logprob_requested,
                        self.slots if self.has_raw_lse else None,
                        self.live_rows if self.has_raw_lse else None,
                        step_gate_arg,
                    ),
                    (summary_rows, 1, 1),
                    BLOCKS=score_blocks,
                    PAD=triton.next_power_of_2(score_blocks),
                    WIDTH=w,
                    CAPACITY=state.capacity,
                    BATCH=b,
                    RAW_TILES=self.raw_tiles,
                    RAW_PAD=triton.next_power_of_2(self.raw_tiles) if self.raw_tiles else 0,
                    HAS_GATE=self.step_gated,
                    HAS_CONFIDENCE=self.has_confidence,
                    HAS_SECOND_MAX=self.track_second_max,
                    num_warps=4,
                )
            )
            if self.batched_finish:
                stage_next = bool(self.stage_rows and step + 1 < self.active_steps)
                if step + 1 < self.active_steps or self.deferred_normalize:
                    rank = 1 if not stage_next else self.head.shape[1]
                    write_conf = bool(self.has_confidence and self.deferred_normalize)
                    normalize = prepare_triton(
                        _extract_and_stage_markov,
                        (
                            self._gathered_views[step],
                            self.valid,
                            self.tokens,
                            self.embedding if stage_next else self.tokens,
                            self._staged_views[step + 1] if stage_next else self.tokens,
                            self.limits,
                            self.slots,
                            self.generations,
                            self.live_rows,
                            state.generation,
                            state.status,
                            step_gate_arg,
                            self.vocabulary_offset if self.deferred_normalize else None,
                            self.norm_stats if self.deferred_normalize else None,
                            self.confidence if write_conf else None,
                            state.parameters if self.deferred_normalize else None,
                        ),
                        (b, 1, 1),
                        VOCAB=state.vocab_size,
                        WIDTH=w,
                        STEP=step,
                        WORLD=self.world,
                        CAPACITY=state.capacity,
                        BATCH=b,
                        RUNNING=RUNNING,
                        RANK_PAD=triton.next_power_of_2(self.world),
                        STAGE_NEXT=stage_next,
                        RANK=rank,
                        EMBED_PAD=triton.next_power_of_2(rank),
                        HAS_LIMITS=self.has_token_limits,
                        HAS_GATE=self.step_gated,
                        LOCAL=local,
                        WRITE_NORM_STATS=self.deferred_normalize,
                        HAS_CONFIDENCE=write_conf,
                        PARAMETERS=state.parameters.shape[1],
                        num_warps=1,
                    )
                else:
                    normalize = None
            elif self.deferred_normalize:
                normalize = prepare_triton(
                    _finalize_distribution_stats,
                    (
                        self.vocabulary_offset,
                        s["gathered"],
                        self.norm_stats,
                        self.valid,
                        self.tokens,
                        self.confidence,
                        self.limits,
                        self.slots,
                        self.generations,
                        self.live_rows,
                        state.generation,
                        state.status,
                        state.parameters,
                        self.logprob_requested,
                        self.raw_lse,
                        self.sample_limits,
                        step_gate_arg,
                    ),
                    (summary_rows, 1, 1),
                    LOCAL=local,
                    VOCAB=state.vocab_size,
                    WIDTH=w,
                    STEP=step,
                    WORLD=self.world,
                    CAPACITY=state.capacity,
                    BATCH=b,
                    RUNNING=RUNNING,
                    SAMPLE=self.sample,
                    RANK_PAD=triton.next_power_of_2(self.world),
                    HAS_LIMITS=self.has_token_limits,
                    HAS_CONFIDENCE=self.has_confidence,
                    RAW_LOGPROBS=self.has_raw_lse,
                    PARAMETERS=state.parameters.shape[1],
                    HAS_INDICES=self.has_indices,
                    HAS_GATE=self.step_gated,
                    num_warps=1,
                    enable_fp_fusion=False,
                )
            else:
                normalize = prepare_triton(
                    _finish_distribution,
                    (
                        self.vocabulary_offset,
                        self.probabilities,
                        s["gathered"],
                        self.valid,
                        self.tokens,
                        self.tile_masses,
                        self.confidence,
                        self.limits,
                        self.slots,
                        self.generations,
                        self.live_rows,
                        state.generation,
                        state.status,
                        state.parameters,
                        self.logprob_requested,
                        self.raw_lse,
                        self.sample_indices,
                        self.sample_limits,
                        step_gate_arg,
                    ),
                    (blocks, summary_rows, 1),
                    LOCAL=local,
                    VOCAB=state.vocab_size,
                    WIDTH=w,
                    STEP=step,
                    WORLD=self.world,
                    CAPACITY=state.capacity,
                    BATCH=b,
                    RUNNING=RUNNING,
                    SAMPLE=self.sample,
                    BLOCK=256,
                    BLOCKS=blocks,
                    RANK_PAD=triton.next_power_of_2(self.world),
                    HAS_MASSES=self.has_masses,
                    HAS_LIMITS=self.has_token_limits,
                    HAS_CONFIDENCE=self.has_confidence,
                    RAW_LOGPROBS=self.has_raw_lse,
                    PARAMETERS=state.parameters.shape[1],
                    HAS_INDICES=self.has_indices,
                    HAS_GATE=self.step_gated,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            steps.append((score, summary, normalize, *pre_ops))
        if self.batched_finish and not self.deferred_normalize:
            self.batched_normalize = prepare_triton(
                _finish_distribution_batched,
                (
                    self.vocabulary_offset,
                    self.probabilities,
                    s["gathered"],
                    self.valid,
                    self.tokens,
                    self.tile_masses,
                    self.confidence,
                    self.limits,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                    state.parameters,
                    s["step_gates"] if self.step_gated else None,
                    0,
                ),
                (blocks, self.active_steps * b, 1),
                LOCAL=local,
                WIDTH=w,
                WORLD=self.world,
                CAPACITY=state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                BLOCK=256,
                BLOCKS=blocks,
                RANK_PAD=triton.next_power_of_2(self.world),
                HAS_MASSES=self.has_masses,
                HAS_LIMITS=self.has_token_limits,
                HAS_CONFIDENCE=self.has_confidence,
                PARAMETERS=state.parameters.shape[1],
                HAS_GATE=self.step_gated,
                num_warps=4,
                enable_fp_fusion=False,
            )
        self.steps = tuple(steps)

    def functional(self, *, session):
        if self.steps is None:
            raise RuntimeError("vocabulary distributions require preparation before functional conversion")
        values = dict(
            self.scratch,
            logits=self.logits,
            probabilities=self.probabilities,
            valid=self.valid,
            candidates=self.candidates,
            pending=self.pending,
            seeds=self.seeds,
            offsets=self.offsets,
            tokens=self.tokens,
            tile_masses=self.tile_masses,
            norm_stats=self.norm_stats,
            limits=self.limits,
            confidence=self.confidence,
            raw_lse=self.raw_lse,
            sample_indices=self.sample_indices,
            sample_limits=self.sample_limits,
            row_offsets=self.row_offsets,
        )
        self.local_layout = {
            name: (tuple(value.shape), value.dtype) for name, value in values.items() if value is not None
        }
        names = {id(value): name for name, value in values.items() if value is not None}
        for i, view in enumerate(self._gathered_views):
            names[id(view)] = ("gathered", i)
        for i, view in enumerate(self._staged_views):
            names[id(view)] = ("staged", i)
        for i, view in enumerate(self._step_gate_views):
            names[id(view)] = f"step_gate_{i}"
        ops = [op for operations in self.steps for op in operations if op is not None]
        if self.step_gate_kernel is not None:
            ops.append(self.step_gate_kernel)
        if self.batched_normalize is not None:
            ops.append(self.batched_normalize)
        for operation in ops:
            operation.local_slots = tuple(
                (index, names[id(value)]) for index, value in enumerate(operation.args) if id(value) in names
            )
            operation.args = tuple(None if id(value) in names else value for value in operation.args)
        self.gather.functional(session=session)
        if self.filter_gather is not None:
            self.filter_gather.functional(session=session)
        self.logits = self.probabilities = self.valid = self.candidates = self.pending = None
        self.seeds = self.offsets = self.tokens = self.scratch = self.tile_masses = self.norm_stats = None
        self.limits = self.confidence = self.raw_lse = None
        self.sample_indices = self.sample_limits = self.row_offsets = None
        self._gathered_views = self._staged_views = self._step_gate_views = ()
        return self

    def _filtered_target(self, local):
        from .vocabulary_filter import filter_scores

        def launch(operation):
            if local is None:
                operation()
            else:
                args = list(operation.args)
                for index, name in operation.local_slots:
                    args[index] = local[name]
                launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)

        score, summary, normalize = self.steps[0]
        scratch = self.scratch if local is None else local
        scores = self.probabilities if local is None else local["probabilities"]
        indices = self.sample_indices if local is None else local["sample_indices"]
        launch(score)
        launch(summary)
        records = self.gather(scratch["summary"], output=scratch["gathered"])
        active_gate = filter_scores(
            scores, indices, scratch["partials"], records, self.slots, self.state.parameters,
            self.state.top_k, self.filter_gather, width=self.width,
            vocabulary=self.state.vocab_size, world=self.world, block=self.score_block,
        )
        launch(summary)
        self.filter_gather(scratch["summary"], output=scratch["gathered"], gate=active_gate)
        launch(normalize)
        return scores

    def prepare_proposal_step_gates(self, token_limits, *, valid, tokens, confidence=None):
        """Compute per-step proposal execution gates and clear inactive slots once per round."""
        if not self.step_gated:
            return None
        if self.step_gate_kernel is None:
            raise RuntimeError("vocabulary distributions require preparation")
        if token_limits is None:
            raise ValueError("vocabulary distribution token limits must match the prepared mask contract")
        if self.has_confidence and confidence is None:
            raise ValueError("vocabulary distribution requires caller-owned confidence when prepared with confidence")
        if self.scratch is not None:
            self.step_gate_kernel()
            return self.scratch["step_gates"]
        shape, dtype = self.local_layout["step_gates"]
        step_gates = torch.empty(shape, dtype=dtype, device=token_limits.device)
        local = {
            "limits": token_limits,
            "valid": valid,
            "tokens": tokens,
            "confidence": confidence,
            "step_gates": step_gates,
        }
        self._launch_op(self.step_gate_kernel, local)
        return step_gates

    def _launch_op(self, operation, local, *, grid_override=None, arg_overrides=None):
        args = list(operation.args)
        for index, slot_ref in operation.local_slots:
            if isinstance(slot_ref, tuple):
                name, step_idx = slot_ref
                args[index] = local[name][step_idx]
            else:
                args[index] = local[slot_ref]
        if arg_overrides:
            for index, value in arg_overrides.items():
                args[index] = value
        grid = operation.grid if grid_override is None else grid_override
        launch_triton(operation.kernel, operation.compiled, tuple(args), grid, **operation.options)

    def run(
        self,
        logits,
        candidates,
        *,
        pending=None,
        seeds=None,
        offsets=None,
        probabilities=None,
        valid=None,
        tokens=None,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        raw_lse=None,
        staged=None,
        sample_indices=None,
        sample_limits=None,
        step_gates=None,
        row_offsets=None,
        cf_summary=None,
    ):
        return self._run_steps(
            self.steps,
            logits,
            candidates,
            pending=pending,
            seeds=seeds,
            offsets=offsets,
            probabilities=probabilities,
            valid=valid,
            tokens=tokens,
            tile_masses=tile_masses,
            norm_stats=norm_stats,
            token_limits=token_limits,
            confidence=confidence,
            raw_lse=raw_lse,
            staged=staged,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            step_gates=step_gates,
            row_offsets=row_offsets,
            cf_summary=cf_summary,
            start_step=0,
            is_single_step=False,
        )

    def run_step(
        self,
        step,
        logits,
        candidates,
        *,
        pending=None,
        seeds=None,
        offsets=None,
        probabilities=None,
        valid=None,
        tokens=None,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        raw_lse=None,
        staged=None,
        sample_indices=None,
        sample_limits=None,
        step_gates=None,
        cf_summary=None,
    ):
        """Draw one prepared position after its recurrent correction becomes available."""
        if not self.sample or not 0 <= step < self.active_steps:
            raise ValueError("a proposal step must select one prepared sampling position")
        if self.batched_finish and self.stage_rows and staged is None:
            raise ValueError("run_step with staged batched Markov proposals requires caller-owned staged buffer")
        return self._run_steps(
            self.steps[step : step + 1],
            logits,
            candidates,
            pending=pending,
            seeds=seeds,
            offsets=offsets,
            probabilities=probabilities,
            valid=valid,
            tokens=tokens,
            tile_masses=tile_masses,
            norm_stats=norm_stats,
            token_limits=token_limits,
            confidence=confidence,
            raw_lse=raw_lse,
            staged=staged,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            step_gates=step_gates,
            row_offsets=None,
            cf_summary=cf_summary,
            start_step=step,
            is_single_step=True,
        )

    def _run_steps(
        self,
        steps,
        logits,
        candidates,
        *,
        pending,
        seeds,
        offsets,
        probabilities,
        valid,
        tokens,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        raw_lse=None,
        staged=None,
        sample_indices=None,
        sample_limits=None,
        step_gates=None,
        row_offsets=None,
        cf_summary=None,
        start_step=0,
        is_single_step=False,
    ):
        if (token_limits is not None) != self.has_token_limits:
            raise ValueError("vocabulary distribution token limits must match the prepared mask contract")
        if self.has_masses and tile_masses is None:
            raise ValueError("vocabulary distribution requires caller-owned tile_masses when prepared with masses")
        if self.deferred_normalize and norm_stats is None:
            raise ValueError("vocabulary distribution requires caller-owned norm_stats when prepared deferred")
        if self.has_confidence and confidence is None:
            raise ValueError("vocabulary distribution requires caller-owned confidence when prepared with confidence")
        if (sample_indices is not None) != self.has_indices or (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary distribution sample indices must match the prepared compact contract")
        if self.has_indices:
            _tensor(sample_indices, (self.batch * self.width,), torch.int64, logits.device, "sample indices")
            _tensor(sample_limits, (self.batch,), torch.int32, logits.device, "sample limits")
        if (raw_lse is not None) != self.has_raw_lse:
            raise ValueError("raw LSE output must match the prepared vocabulary distribution")
        if raw_lse is not None:
            if not logits.is_contiguous():
                raise ValueError("raw logprobs require contiguous target logits")
            _tensor(raw_lse, (self.batch, self.width), torch.float32, logits.device, "raw logprob LSE")
        if (row_offsets is not None) != self.has_row_offsets:
            raise ValueError("vocabulary distribution row_offsets must match the prepared contract")
        if step_gates is not None and not self.step_gated:
            raise ValueError("proposal step gates require a step-gated proposal distribution")
        cf_single_target = None
        cf_stacked_target = None
        if cf_summary is not None:
            if not self.track_second_max:
                raise ValueError("cf_summary requires track_second_max=True")
            if (
                not isinstance(cf_summary, torch.Tensor)
                or cf_summary.dtype != torch.float32
                or cf_summary.device != logits.device
                or not cf_summary.is_contiguous()
            ):
                raise ValueError("cf_summary must be a contiguous FP32 tensor on the logits device")
            if not is_single_step:
                expected = (self.active_steps, self.batch, self.world * SUMMARY_WORDS)
                if tuple(cf_summary.shape) != expected:
                    raise ValueError(
                        f"cf_summary must have shape {expected}, got {tuple(cf_summary.shape)}"
                    )
                if not self.batched_finish:
                    cf_stacked_target = cf_summary
            else:
                summary_rows = self.batch if self.sample else self.batch * self.width
                expected = (summary_rows, self.world * SUMMARY_WORDS)
                if tuple(cf_summary.shape) != expected:
                    raise ValueError(
                        f"cf_summary must have shape {expected}, got {tuple(cf_summary.shape)}"
                    )
                cf_single_target = cf_summary
        if self._grammar_wait is not None:
            self._grammar_wait(logits)
        skip = {
            "logits",
            "candidates",
            "pending",
            "seeds",
            "offsets",
            "limits",
            "tile_masses",
            "norm_stats",
            "confidence",
            "raw_lse",
            "sample_indices",
            "sample_limits",
            "row_offsets",
        }
        if step_gates is not None:
            skip.add("step_gates")
        if staged is not None:
            skip.add("staged")
        if cf_summary is not None and self.batched_finish and cf_single_target is None:
            skip.add("gathered")
        local = {
            name: torch.empty(shape, dtype=dtype, device=logits.device)
            for name, (shape, dtype) in self.local_layout.items()
            if name not in skip
        }
        local.update(
            logits=logits,
            candidates=candidates,
            pending=pending,
            seeds=seeds,
            offsets=offsets,
            limits=token_limits,
            raw_lse=raw_lse,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            row_offsets=row_offsets,
        )
        for name, value in (
            ("probabilities", probabilities),
            ("valid", valid),
            ("tokens", tokens),
            ("tile_masses", tile_masses),
            ("norm_stats", norm_stats),
            ("confidence", confidence),
            ("staged", staged),
        ):
            if value is not None:
                local[name] = value
        if cf_summary is not None and self.batched_finish and cf_single_target is None:
            local["gathered"] = cf_summary
        if self.filter_gather is not None:
            return self._filtered_target(local), local["valid"], None
        if self.step_gate_kernel is not None:
            if step_gates is not None:
                _tensor(
                    step_gates,
                    self.local_layout["step_gates"][0],
                    torch.int32,
                    logits.device,
                    "proposal step gates",
                )
                local["step_gates"] = step_gates
            else:
                self._launch_op(self.step_gate_kernel, local)
            gates_tensor = local["step_gates"]
            for offset in range(len(steps)):
                idx = start_step + offset
                local[f"step_gate_{idx}"] = gates_tensor[idx, :1]
        for offset, (score, summary, normalize, *pre_ops) in enumerate(steps):
            step_idx = start_step + offset
            step_gate = local[f"step_gate_{step_idx}"] if self.step_gated else None
            for operation in (*pre_ops, score, summary):
                if operation is not None:
                    self._launch_op(operation, local)
            if self.batched_finish:
                if cf_single_target is not None:
                    self.gather(local["summary"], output=cf_single_target, gate=step_gate)
                else:
                    self.gather(local["summary"], output=local["gathered"][step_idx], gate=step_gate)
            else:
                if cf_stacked_target is not None:
                    step_target = cf_stacked_target[step_idx]
                    self.gather(local["summary"], output=step_target, gate=step_gate)
                    local["gathered"] = step_target
                elif cf_single_target is not None:
                    self.gather(local["summary"], output=cf_single_target, gate=step_gate)
                    local["gathered"] = cf_single_target
                else:
                    local["gathered"] = self.gather(local["summary"], gate=step_gate)
            if normalize is not None and not (
                is_single_step and self.batched_finish and not self.deferred_normalize and not self.stage_rows
            ):
                self._launch_op(normalize, local)
        if self.batched_normalize is not None:
            if is_single_step:
                self._launch_op(
                    self.batched_normalize,
                    local,
                    grid_override=(self.batched_normalize.grid[0], self.batch, 1),
                    arg_overrides={len(self.batched_normalize.args) - 1: start_step},
                )
            else:
                self._launch_op(self.batched_normalize, local)
        return local["probabilities"], local["valid"], local.get("tokens")

    def __call__(self):
        if self.steps is None:
            raise RuntimeError("vocabulary distributions require preparation")
        if self._grammar_wait is not None:
            self._grammar_wait(self.logits)
        if self.filter_gather is not None:
            return self._filtered_target(None)
        if self.step_gate_kernel is not None:
            self.step_gate_kernel()
        for step_idx, (score, summary, normalize, *pre_ops) in enumerate(self.steps):
            step_gate = self._step_gate_views[step_idx] if self.step_gated else None
            for operation in pre_ops:
                operation()
            score()
            if summary is not None:
                summary()
            if self.batched_finish:
                self.gather(self.scratch["summary"], output=self._gathered_views[step_idx], gate=step_gate)
            else:
                self.gather(self.scratch["summary"], gate=step_gate)
            if normalize is not None:
                normalize()
        if self.batched_normalize is not None:
            self.batched_normalize()
        return self.probabilities


def _cert_optional_tensor_like(value, device, name):
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value, device=device)
    elif value.device != device:
        value = value.to(device=device)
    if not value.is_contiguous():
        value = value.contiguous()
    if value.ndim != 1 or value.numel() < 1:
        raise ValueError(f"coupled verification {name} must be a non-empty 1D tensor")
    return value


class PreparedVocabularyBlockVerification:
    """Speculative block acceptance with local FP32 proposal and target probabilities.

    For target probabilities p_i and the actual conditional proposals q_i, the
    block recurrence starts with r_0=1 and updates
    r_(i+1)=min(r_i*p_i(x_i)/q_i(x_i),1). Correction i has unnormalized mass
    d_i(x)=max(r_i*p_i(x)-q_i(x),0). The decision after draft i uses
    h_i=sum(d_(i+1))/(sum(d_(i+1))+1-r_(i+1)) when another draft follows,
    and h_i=r_(i+1) otherwise. The last successful decision selects the emitted
    prefix; its correction is sampled from d_i, or from p at the bonus position.
    The last successful decision determines the prefix; stopping at its first failed decision would
    implement a different algorithm. Log-domain recurrence preserves zero
    prefixes without overflow in a later p/q ratio.

    Normalized p and q remain on their vocabulary owner. Selected-token
    probabilities and residual winners cross ranks in fixed-size summaries.
    Scalar acceptance and token-wise residual draws use the request's target
    seed domain and complete 64-bit offsets; no batch coordinate enters RNG.
    The seeded trace differs from FlashInfer's serial-chain CDF sampling.
    """

    def __init__(
        self,
        draft_probs,
        drafts,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        *,
        start,
        runtime,
        session,
        coordinator,
        name,
        rng,
        draft_valid,
        target_valid,
        token_limits=None,
        output=None,
        workspace=None,
        draft_tile_masses=None,
        target_tile_masses=None,
        draft_norm_stats=None,
        target_norm_stats=None,
        sample_indices=None,
        sample_limits=None,
        point_mass_proposal=False,
        correction_block: int = DEFAULT_VERIFY_CORRECTION_BLOCK,
        coupled_gumbel: bool = False,
        logprob_requested=None,
        raw_target_logits=None,
        grammar_row_mask_index=None,
        row_offsets=None,
        copy_offered_mask_supported: bool = False,
        coupled_runtime=None,
    ):
        if type(coupled_gumbel) is not bool:
            raise TypeError("coupled_gumbel must be a boolean")
        if type(copy_offered_mask_supported) is not bool:
            raise TypeError("copy_offered_mask_supported must be a boolean")
        self.coupled_gumbel = coupled_gumbel
        self.point_mass_proposal = bool(point_mass_proposal)
        self.copy_offered_mask_supported = bool(copy_offered_mask_supported)
        self._use_copy_mask = bool(copy_offered_mask_supported and not self.point_mass_proposal)
        self.deferred_norm = target_norm_stats is not None
        if self.deferred_norm and (draft_tile_masses is not None or target_tile_masses is not None):
            raise ValueError("block verification accepts either tile_masses or norm_stats, not both")
        if not self.deferred_norm and draft_norm_stats is not None:
            raise ValueError("deferred block verification requires both target_norm_stats and draft_norm_stats")
        if type(correction_block) is not int or correction_block not in ALLOWED_VERIFY_CORRECTION_BLOCKS:
            raise ValueError(
                f"correction_block must be one of {ALLOWED_VERIFY_CORRECTION_BLOCKS}, got {correction_block!r}"
            )
        has_indices = sample_indices is not None
        if has_indices:
            if target_probs.ndim != 2 or target_valid.ndim != 2:
                raise ValueError("indexed block verification requires 2D [tokens,local] target_probs and 2D target_valid")
            if token_limits is None or sample_limits is None:
                raise ValueError("indexed block verification requires token_limits and sample_limits")
            if not self.deferred_norm and (
                target_tile_masses is None or (not self.point_mass_proposal and draft_tile_masses is None)
            ):
                raise ValueError("indexed block verification requires precomputed tile masses or norm_stats")
            b, w = target_valid.shape
            local = target_probs.shape[1]
            target_prob_shape = tuple(target_probs.shape)
        else:
            b, w, local = target_probs.shape
            target_prob_shape = (b, w, local)
        _geometry(b, w)
        device = target_probs.device
        world = 1 if runtime is None else runtime.world_size
        if (
            type(start) is not int
            or start < 0
            or start % local
            or start + local > local * world
            or not local * (world - 1) < requests.vocab_size <= local * world
        ):
            raise ValueError("block verification requires equal contiguous vocabulary partitions")
        checks = [
            (target_probs, target_prob_shape, torch.float32, "target probabilities"),
            (drafts, (b, w - 1), torch.int64, "draft tokens"),
            (draft_valid, (b, w - 1), torch.bool, "draft validity"),
            (target_valid, (b, w), torch.bool, "target validity"),
            (rng.generation, (requests.capacity,), torch.int64, "RNG generation"),
            (rng.target_offset, (requests.capacity,), torch.int64, "RNG offset"),
        ]
        if not self.point_mass_proposal:
            checks.insert(0, (draft_probs, (b, w - 1, local), torch.float32, "proposal probabilities"))
        for value, shape, dtype, label in checks:
            _tensor(value, shape, dtype, device, label)
        _metadata(requests, slots, generations, live_rows, b, device)
        if token_limits is not None:
            _tensor(token_limits, (b,), torch.int32, device, "token limits")
        if has_indices:
            _tensor(sample_indices, (b * w,), torch.int64, device, "sample indices")
            _tensor(sample_limits, (b,), torch.int32, device, "sample limits")
        self.sample_indices, self.sample_limits, self.has_indices = sample_indices, sample_limits, has_indices
        blocks = triton.cdiv(local, 256)
        self.draft_norm_stats = draft_norm_stats
        self.target_norm_stats = target_norm_stats
        if self.deferred_norm:
            _tensor(target_norm_stats, (b, w, NORM_STATS_WORDS), torch.float32, device, "target norm stats")
            if not self.point_mass_proposal:
                if draft_norm_stats is None:
                    raise ValueError("deferred block verification requires draft_norm_stats")
                _tensor(draft_norm_stats, (b, w - 1, NORM_STATS_WORDS), torch.float32, device, "proposal norm stats")
            self.p, self.q, self.drafts = target_probs, (None if self.point_mass_proposal else draft_probs), drafts
            self.draft_tile_masses = self.target_tile_masses = None
            self.precomputed_masses = True
        elif self.point_mass_proposal:
            if target_tile_masses is None:
                raise ValueError("point-mass block verification requires precomputed target tile masses")
            _tensor(target_tile_masses, (b, w, blocks), torch.float32, device, "target tile masses")
            self.p, self.q, self.drafts = target_probs, None, drafts
            self.draft_tile_masses, self.target_tile_masses = None, target_tile_masses
            self.precomputed_masses = True
        else:
            if (draft_tile_masses is None) != (target_tile_masses is None):
                raise ValueError("precomputed tile masses require both draft and target tensors")
            if draft_tile_masses is not None:
                _tensor(draft_tile_masses, (b, w - 1, blocks), torch.float32, device, "proposal tile masses")
                _tensor(target_tile_masses, (b, w, blocks), torch.float32, device, "target tile masses")
            self.p, self.q, self.drafts = target_probs, draft_probs, drafts
            self.draft_tile_masses, self.target_tile_masses = draft_tile_masses, target_tile_masses
            self.precomputed_masses = draft_tile_masses is not None
        self.state, self.slots, self.generations, self.live_rows, self.rng = (
            requests,
            slots,
            generations,
            live_rows,
            rng,
        )
        self.coupled_logprobs = None
        self.coupled_consumed_tokens = None
        self.coupled_request_seeds = None
        self.coupled_grammar_row_mask_index = grammar_row_mask_index
        self.coupled_row_offsets = row_offsets
        if coupled_gumbel:
            if logprob_requested is not None:
                _tensor(
                    logprob_requested,
                    (requests.capacity,),
                    torch.int32,
                    device,
                    "coupled verification logprob_requested",
                )
                self.coupled_logprobs = logprob_requested
            consumed = getattr(requests, "consumed_tokens", None)
            raw_seed = getattr(requests, "seed", None)
            if not isinstance(consumed, torch.Tensor) or not isinstance(raw_seed, torch.Tensor):
                raise ValueError(
                    "coupled Gumbel verification requires request consumed_tokens and seed tensors"
                )
            _tensor(consumed, (requests.capacity,), torch.int64, device, "coupled verification consumed_tokens")
            if (
                tuple(raw_seed.shape) != (requests.capacity,)
                or raw_seed.device != device
                or not raw_seed.is_contiguous()
                or raw_seed.dtype not in (torch.uint64, torch.int64)
            ):
                raise ValueError(
                    "coupled Gumbel verification request seed must be contiguous uint64/int64 of shape "
                    f"({requests.capacity},) on {device}"
                )
            self.coupled_consumed_tokens = consumed
            self.coupled_request_seeds = raw_seed.view(torch.int64) if raw_seed.dtype == torch.uint64 else raw_seed
            if grammar_row_mask_index is not None:
                grammar_row_mask_index = _cert_optional_tensor_like(
                    grammar_row_mask_index, device, "grammar_row_mask_index"
                )
                self.coupled_grammar_row_mask_index = grammar_row_mask_index
            if row_offsets is not None:
                row_offsets = _cert_optional_tensor_like(row_offsets, device, "row_offsets")
                self.coupled_row_offsets = row_offsets
        self.raw_target_logits = raw_target_logits
        self.draft_valid, self.target_valid, self.limits = draft_valid, target_valid, token_limits
        self.has_token_limits = token_limits is not None
        self.batch, self.width, self.local, self.start, self.world = b, w, local, start, world
        # Rank-local vocabulary placement is a binding, so TP peers reuse the
        # same compiled computation while retaining their own global token IDs.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))
        self.output = SpeculativeAcceptance.allocate(b, w, device) if output is None else output
        self.output.validate(b, w, device)
        self.draw_reservation = 4 * ((w + 1 + 3) // 4)
        self.summary_words = verification_summary_words(w)
        self.corr_block = int(correction_block) if self.deferred_norm else 256
        self.corr_blocks = triton.cdiv(local, self.corr_block)
        self.corr_pos_pad = min(w, 2)
        self.corr_pos_groups = triton.cdiv(w, self.corr_pos_pad)
        partials_blocks = self.corr_blocks if self.deferred_norm else blocks
        coupled_scratch = (
            dict(
                coupled_partials=((b * w, 3, blocks), torch.float32),
                coupled_summary=((b * w, COUPLED_SUMMARY_WORDS), torch.float32),
                coupled_gathered=((b * w, world * COUPLED_SUMMARY_WORDS), torch.float32),
            )
            if coupled_gumbel
            else {}
        )
        copy_scratch = (
            dict(copy_offered_mask=((b,), torch.int64)) if self._use_copy_mask else {}
        )
        self.scratch = bind_scratch(
            dict(
                partials=((b, w, 5, partials_blocks), torch.float32),
                selected_summary=((b, self.summary_words), torch.float32),
                selected=((b, world * self.summary_words), torch.float32),
                residual_summary=((b * w, self.summary_words), torch.float32),
                residual=((b * w, world * self.summary_words), torch.float32),
                **copy_scratch,
                **coupled_scratch,
            ),
            device=device,
            workspace=workspace,
        )
        self.selected_gather = PreparedAllGather(
            self.scratch["selected_summary"],
            self.scratch["selected"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".selected",
        )
        self.residual_gather = PreparedAllGather(
            self.scratch["residual_summary"],
            self.scratch["residual"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".residual",
        )
        self.coupled_gather = None
        self.coupled_kernels = None
        self._coupled_raw_prepare = None
        if coupled_gumbel:
            self.coupled_gather = PreparedAllGather(
                self.scratch["coupled_summary"],
                self.scratch["coupled_gathered"],
                runtime=(runtime if coupled_runtime is None else coupled_runtime),
                session=session,
                coordinator=coordinator,
                name=name + ".coupled_summary",
            )
            self._coupled_raw_prepare = self.raw_target_logits
            if self._coupled_raw_prepare is None:
                raw_shape = (
                    (int(target_probs.shape[0]), local)
                    if has_indices
                    else (b * w, local)
                )
                self._coupled_raw_prepare = torch.empty(raw_shape, dtype=torch.float32, device=device)
            elif (
                not isinstance(self._coupled_raw_prepare, torch.Tensor)
                or self._coupled_raw_prepare.device != device
                or self._coupled_raw_prepare.dtype not in (torch.float32, torch.bfloat16)
                or not self._coupled_raw_prepare.is_contiguous()
            ):
                raise ValueError(
                    "coupled Gumbel raw_target_logits must be contiguous FP32/BF16 on the target device"
                )
        self.kernels = None

    def prepare(self):
        from ignition.components.sampling import RUNNING

        b, w, local, state, s, out = self.batch, self.width, self.local, self.state, self.scratch, self.output
        blocks = triton.cdiv(local, 256)
        partials = (
            None
            if self.precomputed_masses
            else prepare_triton(
                _distribution_masses,
                (self.p, self.q, s["partials"], self.limits),
                (blocks, b * w, 1),
                LOCAL=local,
                WIDTH=w,
                BLOCKS=blocks,
                BLOCK=256,
                HAS_LIMITS=self.has_token_limits,
                PARTIAL_WORDS=5,
                num_warps=4,
            )
        )
        copy_mask_arg = (
            self.scratch["copy_offered_mask"] if self._use_copy_mask else self.drafts
        )
        if self.deferred_norm:
            selected = prepare_triton(
                _selected_records_deferred,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.p if self.point_mass_proposal else self.q,
                    self.drafts,
                    self.target_norm_stats,
                    self.target_norm_stats if self.point_mass_proposal else self.draft_norm_stats,
                    self.target_valid,
                    self.draft_valid,
                    state.parameters,
                    self.slots,
                    s["selected_summary"],
                    self.limits,
                    self.sample_indices,
                    self.sample_limits,
                    copy_mask_arg,
                ),
                (b, 1, 1),
                CAPACITY=state.capacity,
                LOCAL=local,
                WIDTH=w,
                WORDS=self.summary_words,
                PARAMETERS=state.parameters.shape[1],
                HAS_LIMITS=self.has_token_limits,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                HAS_COPY_MASK=self._use_copy_mask,
                num_warps=1,
                enable_fp_fusion=False,
            )
        else:
            selected = prepare_triton(
                _selected_records,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.p if self.point_mass_proposal else self.q,
                    self.drafts,
                    s["partials"],
                    self.target_tile_masses,
                    self.target_tile_masses if self.point_mass_proposal else self.draft_tile_masses,
                    s["selected_summary"],
                    self.limits,
                    self.sample_indices,
                    self.sample_limits,
                    copy_mask_arg,
                ),
                (b, 1, 1),
                LOCAL=local,
                WIDTH=w,
                BLOCKS=blocks,
                PAD=triton.next_power_of_2(blocks),
                WORDS=self.summary_words,
                PRECOMPUTED_MASSES=self.precomputed_masses,
                HAS_LIMITS=self.has_token_limits,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                HAS_COPY_MASK=self._use_copy_mask,
                PARTIAL_WORDS=5,
                num_warps=4,
            )
        # Two positions share prefix work while retaining enough independent
        # vocabulary tiles to occupy the GPU for a single request.
        positions = min(w, 2)
        if self.deferred_norm:
            corr_blocks = self.corr_blocks
            corr_pos_pad = self.corr_pos_pad
            corr_warps = 8 if self.corr_block >= 1024 else 4
            residual = prepare_triton(
                _correction_tiles_deferred,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.drafts if self.point_mass_proposal else self.q,
                    self.target_norm_stats,
                    self.target_norm_stats if self.point_mass_proposal else self.draft_norm_stats,
                    self.target_valid,
                    self.draft_valid,
                    state.parameters,
                    s["selected"],
                    s["partials"],
                    self.limits,
                    state.seed,
                    self.rng.generation,
                    self.rng.target_offset,
                    self.slots,
                    self.generations,
                    self.sample_indices,
                    self.sample_limits,
                    self.live_rows,
                    copy_mask_arg,
                    self.drafts,
                ),
                (corr_blocks, b, self.corr_pos_groups),
                CAPACITY=state.capacity,
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                POS_PAD=corr_pos_pad,
                WORLD=self.world,
                RANK_PAD=triton.next_power_of_2(self.world),
                BLOCKS=corr_blocks,
                BLOCK=self.corr_block,
                HAS_LIMITS=self.limits is not None,
                WORDS=self.summary_words,
                PARAMETERS=state.parameters.shape[1],
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                BATCH=b,
                HAS_LIVE_ROWS=True,
                HAS_COPY_MASK=self._use_copy_mask,
                PARTIAL_WORDS=5,
                num_warps=corr_warps,
                enable_fp_fusion=False,
            )
        else:
            residual = prepare_triton(
                _correction_tiles,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.drafts if self.point_mass_proposal else self.q,
                    s["selected"],
                    s["partials"],
                    self.limits,
                    state.seed,
                    self.rng.generation,
                    self.rng.target_offset,
                    self.slots,
                    self.generations,
                    self.sample_indices,
                    self.sample_limits,
                    copy_mask_arg,
                    self.drafts,
                ),
                (blocks, b, triton.cdiv(w, positions)),
                CAPACITY=state.capacity,
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                POS_PAD=positions,
                WORLD=self.world,
                RANK_PAD=triton.next_power_of_2(self.world),
                BLOCKS=blocks,
                BLOCK=256,
                HAS_LIMITS=self.limits is not None,
                WORDS=self.summary_words,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                HAS_COPY_MASK=self._use_copy_mask,
                PARTIAL_WORDS=5,
                num_warps=4,
                enable_fp_fusion=False,
            )
        summary = prepare_triton(
            _correction_records,
            (s["partials"], s["residual_summary"]),
            (b * w, 1, 1),
            BLOCKS=self.corr_blocks if self.deferred_norm else blocks,
            PAD=triton.next_power_of_2(self.corr_blocks if self.deferred_norm else blocks),
            WORDS=self.summary_words,
            PARTIAL_WORDS=5,
            num_warps=4,
        )
        finish = prepare_triton(
            _complete_block,
            (
                s["selected"],
                s["residual"],
                self.drafts,
                self.draft_valid,
                self.target_valid,
                self.limits,
                self.slots,
                self.generations,
                self.live_rows,
                state.generation,
                state.status,
                state.seed,
                self.rng.generation,
                self.rng.target_offset,
                out.token_ids,
                out.proposed_count,
                out.accepted_drafts,
                out.offered_drafts,
                out.valid,
                out.rng_increment,
                out.survival,
            ),
            (b, 1, 1),
            WIDTH=w,
            WORLD=self.world,
            RANK_PAD=triton.next_power_of_2(self.world),
            CAPACITY=state.capacity,
            BATCH=b,
            VOCAB=state.vocab_size,
            RUNNING=RUNNING,
            RESERVATION=self.draw_reservation,
            HAS_LIMITS=self.limits is not None,
            WORDS=self.summary_words,
            SURVIVAL=out.survival.shape[1],
            POSITIONS=triton.next_power_of_2(max(w, out.survival.shape[1])),
            HAS_TARGET_FALLBACK=True,
            num_warps=4,
            enable_fp_fusion=False,
        )
        coupled_kernels = None
        if self.coupled_gumbel:
            raw = self._coupled_raw_prepare
            if self.has_indices:
                if raw.ndim != 2 or int(raw.shape[1]) != local:
                    raise ValueError(
                        "compact coupled Gumbel raw_target_logits must be [tokens, local_vocab]"
                    )
                raw_flat = raw
            elif raw.ndim == 3:
                if tuple(raw.shape) != (b, w, local):
                    raise ValueError(
                        "coupled Gumbel raw_target_logits must have shape [batch, width, local_vocab]"
                    )
                raw_flat = raw.view(-1, local)
            elif raw.ndim == 2 and tuple(raw.shape) == (b * w, local):
                raw_flat = raw
            else:
                raise ValueError(
                    "coupled Gumbel raw_target_logits must have shape [batch, width, local_vocab]"
                )
            self._coupled_raw_prepare = raw_flat
            logprobs_arg = self.coupled_logprobs if self.coupled_logprobs is not None else state.top_k
            consumes = self.coupled_consumed_tokens
            seeds_t = self.coupled_request_seeds
            gram_index = (
                self.coupled_grammar_row_mask_index
                if self.coupled_grammar_row_mask_index is not None
                else state.grammar_mask
            )
            row_off_arg = (
                self.coupled_row_offsets if self.coupled_row_offsets is not None else self.slots
            )
            coupled_tiles = prepare_triton(
                _coupled_gumbel_target_tiles,
                (
                    self.vocabulary_offset,
                    raw_flat,
                    self.sample_indices if self.has_indices else self.slots,
                    s["coupled_partials"],
                    state.parameters,
                    state.top_k,
                    state.grammar_enabled,
                    logprobs_arg,
                    consumes,
                    seeds_t,
                    self.slots,
                    gram_index,
                    row_off_arg,
                ),
                (blocks, b * w, 1),
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                BLOCKS=blocks,
                CAPACITY=state.capacity,
                BATCH=b,
                BLOCK=256,
                PARAMETERS=state.parameters.shape[1],
                HAS_INDICES=self.has_indices,
                HAS_LOGPROBS=self.coupled_logprobs is not None,
                HAS_ASYNC_GRAMMAR=self.coupled_grammar_row_mask_index is not None,
                HAS_ROW_OFFSETS=self.coupled_row_offsets is not None,
                MAX_PACKED_ROWS=(
                    int(self.coupled_grammar_row_mask_index.numel())
                    if self.coupled_grammar_row_mask_index is not None
                    else 1
                ),
                num_warps=4,
            )
            coupled_summary = prepare_triton(
                _coupled_gumbel_target_summary,
                (self.vocabulary_offset, s["coupled_partials"], s["coupled_summary"]),
                (b * w, 1, 1),
                BLOCKS=blocks,
                PAD=triton.next_power_of_2(blocks),
                WORDS=COUPLED_SUMMARY_WORDS,
                num_warps=4,
            )
            coupled_complete = prepare_triton(
                _coupled_gumbel_complete_block,
                (
                    self.vocabulary_offset,
                    s["coupled_gathered"],
                    self.drafts,
                    self.limits if self.has_token_limits else self.slots,
                    out.token_ids,
                    out.proposed_count,
                    out.accepted_drafts,
                    out.offered_drafts,
                    out.valid,
                    out.rng_increment,
                    out.survival,
                    state.parameters,
                    state.top_k,
                    state.grammar_enabled,
                    logprobs_arg,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                    gram_index,
                    row_off_arg,
                ),
                (b, 1, 1),
                WIDTH=w,
                VOCAB=state.vocab_size,
                SURVIVAL=out.survival.shape[1],
                POSITIONS=triton.next_power_of_2(max(w, out.survival.shape[1])),
                WORLD=self.world,
                WORLD_PAD=triton.next_power_of_2(self.world),
                CAPACITY=state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                PARAMETERS=state.parameters.shape[1],
                HAS_LIMITS=self.has_token_limits,
                HAS_LOGPROBS=self.coupled_logprobs is not None,
                HAS_ASYNC_GRAMMAR=self.coupled_grammar_row_mask_index is not None,
                HAS_ROW_OFFSETS=self.coupled_row_offsets is not None,
                MAX_PACKED_ROWS=(
                    int(self.coupled_grammar_row_mask_index.numel())
                    if self.coupled_grammar_row_mask_index is not None
                    else 1
                ),
                SUMMARY_COLS=COUPLED_SUMMARY_WORDS,
                num_warps=1,
            )
            coupled_kernels = coupled_tiles, coupled_summary, coupled_complete
        self.coupled_kernels = coupled_kernels
        self.kernels = partials, selected, residual, summary, finish

    def functional(self, *, session):
        if self.kernels is None:
            raise RuntimeError("vocabulary verification requires preparation before functional conversion")
        values = dict(
            self.scratch,
            p=self.p,
            drafts=self.drafts,
            draft_valid=self.draft_valid,
            target_valid=self.target_valid,
        )
        if not self.point_mass_proposal:
            values["q"] = self.q
        if self.has_token_limits:
            values["limits"] = self.limits
        if self.deferred_norm:
            if not self.point_mass_proposal:
                values["draft_norm_stats"] = self.draft_norm_stats
            values["target_norm_stats"] = self.target_norm_stats
        elif self.precomputed_masses:
            if not self.point_mass_proposal:
                values["draft_tile_masses"] = self.draft_tile_masses
            values["target_tile_masses"] = self.target_tile_masses
        if self.has_indices:
            values["sample_indices"] = self.sample_indices
            values["sample_limits"] = self.sample_limits
        if self.coupled_gumbel:
            values["coupled_raw_logits"] = self._coupled_raw_prepare
        values.update({"output." + name: getattr(self.output, name) for name in self.output.__dataclass_fields__})
        self.local_layout = {name: (tuple(value.shape), value.dtype) for name, value in values.items()}
        names = {id(value): name for name, value in values.items()}
        all_operations = tuple(self.kernels) + tuple(self.coupled_kernels or ())
        for operation in all_operations:
            if operation is None:
                continue
            operation.local_slots = tuple(
                (index, names[id(value)]) for index, value in enumerate(operation.args) if id(value) in names
            )
            operation.args = tuple(None if id(value) in names else value for value in operation.args)
        self.selected_gather.functional(session=session)
        self.residual_gather.functional(session=session)
        if self.coupled_gather is not None:
            self.coupled_gather.functional(session=session)
        self.p = self.q = self.drafts = self.draft_valid = self.target_valid = self.output = self.scratch = self.limits = None
        self.draft_tile_masses = self.target_tile_masses = self.draft_norm_stats = self.target_norm_stats = None
        self.sample_indices = self.sample_limits = None
        self.raw_target_logits = None
        self._coupled_raw_prepare = None
        self._coupled_raw_default = None
        return self

    def run(
        self,
        draft_probs,
        drafts,
        target_probs,
        draft_valid,
        target_valid,
        *,
        token_limits=None,
        draft_tile_masses=None,
        target_tile_masses=None,
        draft_norm_stats=None,
        target_norm_stats=None,
        sample_indices=None,
        sample_limits=None,
        raw_target_logits=None,
        copy_offered_mask=None,
    ):
        if (token_limits is not None) != self.has_token_limits:
            raise ValueError("vocabulary verification token limits must match the prepared mask contract")
        if self.deferred_norm:
            if target_norm_stats is None or (not self.point_mass_proposal and draft_norm_stats is None):
                raise ValueError("deferred vocabulary verification requires norm_stats")
        elif self.point_mass_proposal:
            if target_tile_masses is None:
                raise ValueError("point-mass vocabulary verification requires target tile masses")
        elif (draft_tile_masses is not None) != self.precomputed_masses or (
            target_tile_masses is not None
        ) != self.precomputed_masses:
            raise ValueError("vocabulary verification tile masses must match the prepared contract")
        if (sample_indices is not None) != self.has_indices or (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary verification sample indices must match the prepared compact contract")
        if token_limits is not None:
            _tensor(token_limits, (self.batch,), torch.int32, target_probs.device, "token limits")
        if self.has_indices:
            _tensor(sample_indices, (self.batch * self.width,), torch.int64, target_probs.device, "sample indices")
            _tensor(sample_limits, (self.batch,), torch.int32, target_probs.device, "sample limits")
        copy_mask_local = None
        if self._use_copy_mask:
            if copy_offered_mask is None:
                copy_mask_local = torch.zeros(
                    (self.batch,), dtype=torch.int64, device=target_probs.device
                )
            else:
                _tensor(
                    copy_offered_mask,
                    (self.batch,),
                    torch.int64,
                    target_probs.device,
                    "copy offered mask",
                )
                copy_mask_local = copy_offered_mask
        coupled_raw_flat = None
        if self.coupled_gumbel:
            if raw_target_logits is None:
                raise ValueError("coupled Gumbel functional verification requires live raw_target_logits")
            raw_in = raw_target_logits
            if (
                not isinstance(raw_in, torch.Tensor)
                or raw_in.device != target_probs.device
                or raw_in.dtype not in (torch.float32, torch.bfloat16)
                or not raw_in.is_contiguous()
            ):
                raise ValueError(
                    "coupled Gumbel verification requires contiguous FP32/BF16 raw_target_logits on the target device"
                )
            if self.has_indices:
                if raw_in.ndim != 2 or int(raw_in.shape[1]) != self.local:
                    raise ValueError(
                        "compact coupled Gumbel raw_target_logits must be [tokens, local_vocab]"
                    )
                coupled_raw_flat = raw_in
            elif raw_in.ndim == 3:
                if tuple(raw_in.shape) != (self.batch, self.width, self.local):
                    raise ValueError(
                        "coupled Gumbel raw_target_logits must have shape [batch, width, local_vocab]"
                    )
                coupled_raw_flat = raw_in.view(-1, self.local)
            elif raw_in.ndim == 2 and tuple(raw_in.shape) == (self.batch * self.width, self.local):
                coupled_raw_flat = raw_in
            else:
                raise ValueError(
                    "coupled Gumbel raw_target_logits must have shape [batch, width, local_vocab]"
                )
        out = SpeculativeAcceptance.allocate_empty(self.batch, self.width, target_probs.device)
        local = {
            name: torch.empty(shape, dtype=dtype, device=target_probs.device)
            for name, (shape, dtype) in self.local_layout.items()
            if name
            not in (
                "p",
                "q",
                "drafts",
                "draft_valid",
                "target_valid",
                "limits",
                "draft_tile_masses",
                "target_tile_masses",
                "draft_norm_stats",
                "target_norm_stats",
                "sample_indices",
                "sample_limits",
                "coupled_raw_logits",
                "copy_offered_mask",
            )
            and not name.startswith("output.")
        }
        local.update(
            p=target_probs,
            q=draft_probs,
            drafts=drafts,
            draft_valid=draft_valid,
            target_valid=target_valid,
            limits=token_limits,
            draft_tile_masses=draft_tile_masses,
            target_tile_masses=target_tile_masses,
            draft_norm_stats=draft_norm_stats,
            target_norm_stats=target_norm_stats,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
        )
        if coupled_raw_flat is not None:
            local["coupled_raw_logits"] = coupled_raw_flat
        if copy_mask_local is not None:
            local["copy_offered_mask"] = copy_mask_local
        local.update({"output." + name: getattr(out, name) for name in out.__dataclass_fields__})
        partials, selected, residual, summary, finish = self.kernels
        for operation in (partials, selected, residual, summary, finish):
            if operation is None:
                continue
            if operation is residual:
                local["selected"] = self.selected_gather(local["selected_summary"])
            if operation is finish:
                local["residual"] = self.residual_gather(local["residual_summary"])
            args = list(operation.args)
            for index, name in operation.local_slots:
                args[index] = local[name]
            launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)
        if self.coupled_gumbel:
            if target_probs.device.type == "cpu" and self.world == 1:
                if self.has_indices:
                    idx = sample_indices.to(torch.int64).reshape(-1)
                    raw_3d = coupled_raw_flat[idx].reshape(self.batch, self.width, self.local)
                else:
                    raw_3d = coupled_raw_flat.reshape(self.batch, self.width, self.local)
                coupled_gumbel_merge_acceptance_torch(
                    out,
                    raw_3d,
                    drafts,
                    self.state,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    start=self.start,
                    token_limits=token_limits,
                    logprobs_requested=self.coupled_logprobs,
                    grammar_row_mask_index=self.coupled_grammar_row_mask_index,
                    row_offsets=self.coupled_row_offsets,
                )
            elif self.coupled_kernels is not None:
                coupled_tiles, coupled_summary, coupled_complete = self.coupled_kernels
                for operation in (coupled_tiles, coupled_summary):
                    args = list(operation.args)
                    for index, name in operation.local_slots:
                        args[index] = local[name]
                    launch_triton(
                        operation.kernel, operation.compiled, tuple(args),
                        operation.grid, **operation.options,
                    )
                local["coupled_gathered"] = self.coupled_gather(local["coupled_summary"])
                args = list(coupled_complete.args)
                for index, name in coupled_complete.local_slots:
                    args[index] = local[name]
                launch_triton(
                    coupled_complete.kernel, coupled_complete.compiled, tuple(args),
                    coupled_complete.grid, **coupled_complete.options,
                )
        return out

    def __call__(self):
        if self.kernels is None:
            raise RuntimeError("vocabulary block verification requires preparation")
        partials, selected, residual, summary, finish = self.kernels
        if partials is not None:
            partials()
        selected()
        self.selected_gather(self.scratch["selected_summary"])
        residual()
        if summary is not None:
            summary()
        self.residual_gather(self.scratch["residual_summary"])
        finish()
        if self.coupled_kernels is not None:
            coupled_tiles, coupled_summary, coupled_complete = self.coupled_kernels
            coupled_tiles()
            coupled_summary()
            self.coupled_gather(self.scratch["coupled_summary"])
            coupled_complete()
        return self.output
