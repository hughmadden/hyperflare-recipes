# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Intra-socket decode context parallel (DCP2) placement for Step-5 full attention.

Ranks in an intra-socket DCP2 pair — (0, 1), (2, 3), (4, 5), (6, 7) on TP8 — shard
8-token region blocks of full-attention K/V records across the pair while keeping
the shared page table identical on every rank:

- Global token position ``t >= 0`` belongs to global region ``g = t // 8``,
  owned by DCP rank ``g % W`` at local region ``g // W`` and local token position
  ``t_loc = (t // (8 * W)) * 8 + (t % 8)``.
- Every physical page holds ``PAGE_RECORDS = 128`` local K/V records per rank,
  covering ``PAGE_RECORDS * W = 256`` logical tokens (``t_loc // 128 == t // 256``).
- Phase 1 (K/V-only DCP2) keeps the 256-byte region summaries replicated across
  the pair (32 summaries per 256-token page), giving 1.857x lossless KV dedup with
  bit-identical global top-512 region selection and zero candidate-exchange traffic.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .config import PAGE_TOKENS

GROUP = 8            # region_block_size (CP_INTERLEAVE)
PAGE_RECORDS = PAGE_TOKENS  # 128 physical K/V records per rank per page
TOPK = 512           # sparse_config["topk"]
SLICE_ROWS = 512     # caps DcpAllToAll staging at ~6.5 MiB/rank for 4096-row prefill


@dataclass(frozen=True)
class ContextShards:
    """One rank's share of the context. Compiled forwards are shared by every rank,
    so the rank they use is a device tensor bound per rank rather than a traced constant."""

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None

    def __post_init__(self):
        if self.world not in (1, 2) or not 0 <= self.rank < self.world:
            raise ValueError("Step-5 context shards require 1 or 2 ranks")
        if self.world > 1 and (self.index is None or self.index.shape != (1,) or self.index.dtype != torch.int64):
            raise ValueError("Step-5 context shards require the rank as a one-element int64 device tensor")

    @classmethod
    def on(cls, rank, world, device):
        return cls(rank, world, torch.tensor([rank], dtype=torch.int64, device=device))

    @property
    def owner(self):
        return 0 if self.index is None else self.index

    @property
    def page_tokens(self):
        return PAGE_RECORDS * self.world

    def local_tokens(self, lengths):
        """This rank's share of the first ``lengths`` global positions."""
        span = GROUP * self.world
        clamped = lengths.clamp_min(0)
        return (clamped // span) * GROUP + (clamped % span - self.owner * GROUP).clamp(0, GROUP)


@dataclass(frozen=True)
class ContextParallel:
    """Intra-socket DCP2 resources shared across Step-5 full-attention layers on a rank."""

    shards: ContextShards
    heads: object
    coordinator: object
    groups: tuple = ()
    shard_index: bool = False
    candidates: object = None


def _launch(kernel, grid, args, **meta):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


@triton.jit
def _write_dcp_kv(Key, Value, KeyCache, ValueCache, Requests, Positions, Pages, Rank,
                  KS: tl.constexpr, VS: tl.constexpr, CS: tl.constexpr, PS: tl.constexpr,
                  WIDTH: tl.constexpr, BLOCK_D: tl.constexpr, PAGE_SIZE: tl.constexpr,
                  WORLD: tl.constexpr, GROUP_SIZE: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    pos = tl.load(Positions + token).to(tl.int64)
    rank = tl.load(Rank).to(tl.int64)
    if pos >= 0 and ((pos // GROUP_SIZE) % WORLD) == rank:
        req = tl.load(Requests + token).to(tl.int64)
        if req >= 0:
            local = (pos // (GROUP_SIZE * WORLD)) * GROUP_SIZE + (pos % GROUP_SIZE)
            page = tl.load(Pages + req * PS + local // PAGE_SIZE).to(tl.int64)
            if page >= 0:
                d = tl.arange(0, BLOCK_D)
                mask = d < WIDTH
                k = tl.load(Key + token * KS + d, mask=mask, other=0.0)
                v = tl.load(Value + token * VS + d, mask=mask, other=0.0)
                dst = page * CS + (local % PAGE_SIZE) * WIDTH + d
                tl.store(KeyCache + dst, k.to(tl.float32).to(KeyCache.dtype.element_ty), mask=mask)
                tl.store(ValueCache + dst, v.to(tl.float32).to(ValueCache.dtype.element_ty), mask=mask)


def write_dcp_kv(key, value, key_cache, value_cache, requests, positions, page_table, rank, *, world=2):
    """Append rank-owned K/V tokens into 1-plane packed FP8/BF16 cache at local DCP positions."""
    if (key.ndim != 3 or value.shape != key.shape or not key.is_contiguous() or not value.is_contiguous()
            or key_cache.ndim != 4 or value_cache.shape != key_cache.shape
            or key_cache.shape[2:] != key.shape[1:]
            or key_cache.stride() != value_cache.stride()
            or key_cache.stride()[1:] != (key.shape[1] * key.shape[2], key.shape[2], 1)):
        raise ValueError("DCP KV write requires contiguous [tokens, kv_heads, head_dim] K/V and matching strided pages")
    if rank is None or rank.shape != (1,) or rank.dtype != torch.int64:
        raise ValueError("DCP KV write requires rank as a one-element int64 device tensor")
    width = key.shape[1] * key.shape[2]
    _launch(
        _write_dcp_kv,
        (key.shape[0],),
        (key, value, key_cache, value_cache, requests, positions, page_table, rank),
        KS=key.stride(0),
        VS=value.stride(0),
        CS=key_cache.stride(0),
        PS=page_table.stride(0),
        WIDTH=width,
        BLOCK_D=triton.next_power_of_2(width),
        PAGE_SIZE=key_cache.shape[1],
        WORLD=world,
        GROUP_SIZE=GROUP,
        num_warps=4,
    )


@triton.jit
def _orderable(scores):
    bits = scores.to(tl.int32, bitcast=True)
    return tl.where(bits < 0, bits ^ 2147483647, bits)


@triton.jit
def _candidate_keys(score, region):
    # Higher scores first, then lower global region ids; missing candidates sort below all present ones.
    keys = (_orderable(score).to(tl.int64) << 32) | (2147483647 - region)
    return tl.where(region >= 0, keys, -9223372036854775808)


@triton.jit
def _pack_candidates(Regions, Scores, Packed, Rank, WORLD: tl.constexpr, TOPK: tl.constexpr):
    # (score, global region id) pairs in descending key order; ids are exact in FP32 below 2^24 regions.
    row = tl.program_id(0)
    rank = tl.load(Rank).to(tl.int64)
    index = tl.arange(0, TOPK)
    local = tl.load(Regions + row * TOPK + index)
    score = tl.load(Scores + row * TOPK + index)
    keys = tl.sort(_candidate_keys(score, tl.where(local >= 0, local.to(tl.int64) * WORLD + rank, -1)),
                   descending=True)
    present = keys != -9223372036854775808
    # The orderable transform is its own inverse.
    score = _orderable((keys >> 32).to(tl.int32)).to(tl.float32, bitcast=True)
    region = 2147483647 - (keys & 4294967295)
    tl.store(Packed + (row * TOPK + index) * 2, tl.where(present, score, -float("inf")))
    tl.store(Packed + (row * TOPK + index) * 2 + 1, tl.where(present, region, -1).to(tl.float32))


@triton.jit
def _merge_candidates(Gathered, Regions, CANDIDATES: tl.constexpr, TOPK: tl.constexpr):
    row = tl.program_id(0)
    if CANDIDATES == 2 * TOPK:
        # Two descending lists: pairing i with (TOPK - 1 - i) and keeping the higher key selects exact top TOPK.
        index = tl.arange(0, TOPK)
        first = row * CANDIDATES + index
        second = row * CANDIDATES + 2 * TOPK - 1 - index
        keys = tl.maximum(
            _candidate_keys(tl.load(Gathered + first * 2), tl.load(Gathered + first * 2 + 1).to(tl.int64)),
            _candidate_keys(tl.load(Gathered + second * 2), tl.load(Gathered + second * 2 + 1).to(tl.int64)))
    else:
        index = tl.arange(0, CANDIDATES)
        keys = _candidate_keys(tl.load(Gathered + (row * CANDIDATES + index) * 2),
                               tl.load(Gathered + (row * CANDIDATES + index) * 2 + 1).to(tl.int64))
        keys = tl.sort(keys, descending=True)
    rank = tl.arange(0, keys.shape[0])
    present = keys != -9223372036854775808
    slot = tl.cumsum(present.to(tl.int32), 0) - 1
    tl.store(Regions + row * TOPK + rank, tl.full(keys.shape, -1, tl.int32), mask=rank < TOPK)
    tl.debug_barrier()
    tl.store(Regions + row * TOPK + slot, (2147483647 - (keys & 4294967295)).to(tl.int32),
             mask=present & (slot < TOPK))


def pack_candidates(local_ids, local_scores, packed, rank_or_shards, *, world=2, topk=TOPK):
    """Pack this rank's local top regions as sorted (score, global_id) FP32 pairs."""
    if isinstance(rank_or_shards, ContextShards):
        rank_tensor = rank_or_shards.index
        world = rank_or_shards.world
    else:
        rank_tensor = rank_or_shards
    _launch(_pack_candidates, (local_ids.shape[0],), (local_ids, local_scores, packed, rank_tensor),
            WORLD=world, TOPK=topk, num_warps=8)


def merge_candidates(gathered, merged_ids, *, topk=TOPK):
    """Select the global top-K region IDs from every rank's gathered candidate pairs."""
    candidates = gathered.shape[1] if gathered.ndim == 3 else gathered.shape[1] // 2
    _launch(_merge_candidates, (merged_ids.shape[0],), (gathered, merged_ids),
            CANDIDATES=candidates, TOPK=topk, num_warps=8 if candidates == 2 * topk else 16)
