# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Row-shard-aligned prefill capacity catalogs shared by multi-rank recipes."""

import math

from ignition.components.capacity import prefill_capacities


def row_shard_prefill_alignment(
    *,
    row_shard_prefill: bool,
    world_size: int,
    stream_overlap: bool,
    supported_world_sizes: tuple[int, ...] | None = None,
    min_shard_align: int | None = None,
) -> int | None:
    """Return the token alignment quantum needed for row-sharded prefill graphs.

    Overlapped two-half row-sharded prefill defaults to `2 * world_size * 128`
    tokens so each half splits into 128-row tiles across every rank; single-pass
    row-sharded prefill (without stream overlap) defaults to `world_size * 128`.
    When `min_shard_align` is supplied (a positive multiple of 32, e.g. 32 on
    Ada SM89 TP8), lowers the per-rank shard floor while keeping each gathered
    half (or full pass) 128-aligned via `lcm(128 * passes, passes * world_size * min_shard_align)`
    (yielding 512 overlapped / 256 single-pass on TP8 for `min_shard_align=32`).
    Returns `None` when row-sharded prefill is disabled, single-rank, or
    outside `supported_world_sizes`.
    """
    if type(row_shard_prefill) is not bool:
        raise TypeError("row_shard_prefill must be a boolean")
    if type(stream_overlap) is not bool:
        raise TypeError("stream_overlap must be a boolean")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if min_shard_align is not None and (
        type(min_shard_align) is not int or min_shard_align < 32 or min_shard_align % 32 != 0
    ):
        raise ValueError("min_shard_align must be a positive multiple of 32")
    if not row_shard_prefill or world_size <= 1:
        return None
    if supported_world_sizes is not None and world_size not in supported_world_sizes:
        return None
    passes = 2 if stream_overlap else 1
    shard_align = 128 if min_shard_align is None else min_shard_align
    return math.lcm(passes * 128, passes * world_size * shard_align)


def aligned_prefill_capacities(
    chunk_size: int,
    *,
    alignment: int | None = None,
) -> tuple[int, ...]:
    """Compute prefill token capacities with an optional row-shard step alignment.

    When `alignment` is `None`, returns Ignition `prefill_capacities(chunk_size)`
    unchanged. Otherwise requires a positive multiple-of-64 `alignment`; when
    `alignment` divides 512 (so every intermediate default capacity at or above
    `alignment` is already divisible by `alignment`), delegates directly to
    Ignition `prefill_capacities(chunk_size)`. Otherwise requires a positive
    multiple-of-64 `chunk_size`, rounds Ignition's default linear step up to a
    multiple of `alignment`, doubles from 256 below `alignment` and from
    `alignment` below `step`, then steps by `step` up to `chunk_size`.
    """
    if alignment is None:
        return prefill_capacities(chunk_size)
    if type(alignment) is not int or alignment < 64 or alignment % 64:
        raise ValueError("prefill capacity alignment must be a positive multiple of 64")
    if 512 % alignment == 0:
        return prefill_capacities(chunk_size)
    if type(chunk_size) is not int or chunk_size < 64 or chunk_size % 64:
        raise ValueError("aligned prefill chunk size must be a positive multiple of 64")
    default = prefill_capacities(chunk_size)
    default_step = max(512, max((b - a for a, b in zip(default, default[1:])), default=512))
    step = ((default_step + alignment - 1) // alignment) * alignment
    capacities: list[int] = []
    current = 256
    while current < min(chunk_size, alignment):
        capacities.append(current)
        current *= 2
    current = alignment
    while current < min(chunk_size, step):
        capacities.append(current)
        current *= 2
    current = step
    while current < chunk_size:
        capacities.append(current)
        current += step
    return (*capacities, chunk_size)
