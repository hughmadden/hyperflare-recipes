# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Eight-token index compression with pending continuation rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compress(K, Z, HistoryK, HistoryZ, Requests, Positions, Starts, Begins, Rows, Pages, Output, Rank,
              KS: tl.constexpr, ZS: tl.constexpr, HS: tl.constexpr, PS: tl.constexpr,
              OS: tl.constexpr, LOGICAL_PAGE: tl.constexpr, GROUPS_PER_PAGE: tl.constexpr,
              DCP_WORLD: tl.constexpr):
    token = tl.program_id(0)
    position = tl.load(Positions + token).to(tl.int64)
    if position >= 0 and position % 8 == 7:
        group = position // 8
        owned = True
        if DCP_WORLD > 1:
            owned = (group % DCP_WORLD) == tl.load(Rank).to(tl.int64)
        if owned:
            request = tl.load(Requests + token).to(tl.int64)
            start = tl.load(Starts + request).to(tl.int64)
            begin = tl.load(Begins + request).to(tl.int64)
            row = tl.load(Rows + request).to(tl.int64)
            t, d = tl.arange(0, 8), tl.arange(0, 256)
            absolute = position - 7 + t
            current = absolute >= start
            source = begin + absolute - start
            k = tl.load(K + source[:, None] * KS + d[None], current[:, None], 0).to(tl.float32)
            k += tl.load(HistoryK + row * HS + (absolute[:, None] % 8) * 256 + d[None], ~current[:, None], 0).to(tl.float32)
            z = tl.load(Z + source[:, None] * ZS + d[None], current[:, None], 0).to(tl.float32)
            z += tl.load(HistoryZ + row * HS + (absolute[:, None] % 8) * 256 + d[None], ~current[:, None], 0).to(tl.float32)
            # Compression uses one maximum across tokens and channels, then a per-channel denominator.
            maximum = tl.max(tl.max(z, 0), 0)
            probability = tl.exp(z - maximum)
            summary = (tl.sum(k * probability, 0) / tl.sum(probability, 0)).to(tl.bfloat16)
            page = tl.load(Pages + request * PS + position // LOGICAL_PAGE).to(tl.int64)
            if page >= 0:
                local_group = group // DCP_WORLD
                slot = local_group % GROUPS_PER_PAGE
                tl.store(Output + page * OS + slot * 256 + d, summary)


def compress(key, gate, history_key, history_gate, metadata, output, *,
             logical_page_tokens=128, dcp_rank=None, dcp_world=1):
    if output.ndim != 3 or output.shape[2] != 256 or output.stride(1) != 256 or output.stride(2) != 1:
        raise ValueError("compressed region summaries require [pages, groups, 256] with contiguous inner rows")
    if dcp_world > 1 and (dcp_rank is None or dcp_rank.shape != (1,)):
        raise ValueError("sharded region compression requires a one-element rank tensor")
    # Dummy tensor when dcp_world == 1 keeps Triton signature uniform (Rank is never loaded).
    rank_tensor = metadata.starts if dcp_rank is None else dcp_rank
    torch.library.wrap_triton(_compress)[(key.shape[0],)](
        key, gate, history_key, history_gate, metadata.requests, metadata.positions, metadata.starts,
        metadata.query_start_loc, metadata.state_rows, metadata.page_table, output, rank_tensor,
        key.stride(0), gate.stride(0), history_key.stride(0), metadata.page_table.stride(0),
        output.stride(0), logical_page_tokens, output.shape[1], dcp_world,
        num_warps=8, enable_fp_fusion=False)
