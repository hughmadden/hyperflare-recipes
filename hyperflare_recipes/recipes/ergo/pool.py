# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP8 1-plane packed paged global KV histories and circular sliding-window continuations for Ergo."""

from dataclasses import dataclass
import math

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

PAGE_TOKENS = 128
KV_DTYPE = torch.float8_e4m3fn
DRAFT_KV_DTYPE = torch.bfloat16
PACKED_PLANE = "kv_packed"


def packed_page_layout(config, shard):
    """Byte offsets ``(offset, nbytes, shape)`` inside one packed uint8 KV page per rank."""
    offsets = {}
    cursor = 0
    record_alignments = [16]
    for layer in range(config.layers):
        geometry = config.attention(layer)
        if geometry.window < 0:
            _, heads = geometry.local(shard)
            for kind, dim in (("key", geometry.key_dim), ("value", geometry.value_dim)):
                nbytes = PAGE_TOKENS * heads * dim * KV_DTYPE.itemsize
                offsets[(layer, kind)] = (cursor, nbytes, (PAGE_TOKENS, heads, dim))
                cursor += nbytes
                record_alignments.append(nbytes)
    draft = config.draft
    if draft is not None:
        _, heads = draft.local_heads(shard)
        align = max(16, DRAFT_KV_DTYPE.itemsize)
        for layer in range(draft.layers):
            for kind in ("key", "value"):
                cursor = (cursor + align - 1) // align * align
                nbytes = PAGE_TOKENS * heads * draft.head_dim * DRAFT_KV_DTYPE.itemsize
                offsets[("draft", layer, kind)] = (cursor, nbytes, (PAGE_TOKENS, heads, draft.head_dim))
                cursor += nbytes
                record_alignments.append(nbytes)
    # Pad total page stride to LCM of all per-plane full-page record sizes so every
    # strided K/V view satisfies 16-byte alignment and b12x stage_rows divisibility.
    # On real Ergo (TP4/TP8/TP16, plain and DSpark), cursor is already an exact multiple (0 padding).
    page_align = math.lcm(*record_alignments)
    total = (cursor + page_align - 1) // page_align * page_align if cursor > 0 else 0
    return offsets, total


def packed_page_spans(config, shard) -> tuple[int, int, int]:
    """Return ``(fp8_bytes, draft_bf16_bytes, total_bytes)`` for one packed ``kv_packed`` page.

    Contiguous layout within a single page:
      * ``[0 .. fp8_bytes)``: global FP8 E4M3 K/V planes
      * ``[fp8_bytes .. fp8_bytes + draft_bf16_bytes)``: DSpark BF16 K/V planes (aligned to 16 B)
      * ``[fp8_bytes + draft_bf16_bytes .. total_bytes)``: optional alignment padding (0 on real Ergo)
    """
    offsets, total = packed_page_layout(config, shard)
    fp8_end = 0
    draft_start: int | None = None
    draft_end = 0
    for key, (off, nbytes, _) in offsets.items():
        if isinstance(key, tuple) and key[0] == "draft":
            if draft_start is None:
                draft_start = off
            draft_end = max(draft_end, off + nbytes)
        else:
            fp8_end = max(fp8_end, off + nbytes)
    if draft_start is None:
        return fp8_end, 0, total
    # On real Ergo fp8_end is already 16-byte aligned so draft_start == fp8_end.
    return draft_start, draft_end - draft_start, total


def page_specs(config, shard):
    """Yield the single packed physical KV page region spec (global FP8 + optional DSpark BF16)."""
    _, total = packed_page_layout(config, shard)
    yield PACKED_PLANE, (total,)


def page_bytes(config, shard):
    _, total = packed_page_layout(config, shard)
    return total


def continuation_layout(config, shard):
    """Describe per-request circular sliding-window KV rings, partial global pages, and continuation state."""
    regions = []
    for layer in range(config.layers):
        geometry = config.attention(layer)
        if geometry.window > 0:
            _, heads = geometry.local(shard)
            for kind, dim in (("key", geometry.key_dim), ("value", geometry.value_dim)):
                regions.append((f"layer{layer}.{kind}", (geometry.window, heads, dim), KV_DTYPE))
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config, shard))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    layout = StateLayout.from_specs(regions)
    # Align continuation rows to physical KV page size so decode attention can view rings as pages directly.
    page_alignments = [
        PAGE_TOKENS * geometry.local(shard)[1] * geometry.key_dim * KV_DTYPE.itemsize
        for layer in range(config.layers)
        if (geometry := config.attention(layer)).window > 0
    ]
    alignment = math.lcm(256, *page_alignments)
    return StateLayout(layout.regions, (layout.row_bytes + alignment - 1) // alignment * alignment)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: object
    shard: object

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        slots,
        pages,
        device,
        *,
        storage=None,
        maximum_pages=None,
        maximum_rows=None,
        backed_slots=None,
    ):
        layout = continuation_layout(config, shard)
        specs = tuple(page_specs(config, shard))
        backing = PagedStateStorage.allocate(
            layout,
            specs,
            slots,
            pages,
            device,
            storage=storage,
            maximum_pages=maximum_pages,
            maximum_rows=maximum_rows,
            backed_slots=backed_slots,
        )
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            backing.pages,
            backing.reserved_backing,
            config,
            shard,
        )

    def _packed_view(self, key, dtype):
        offsets, _ = packed_page_layout(self.config, self.shard)
        offset, _, shape = offsets[key]
        packed = self.pages[PACKED_PLANE]
        itemsize = dtype.itemsize
        if packed.stride(0) % itemsize or (packed.storage_offset() + offset) % itemsize:
            raise ValueError(f"packed KV plane offset/stride not aligned to {dtype}")
        inner_strides = (shape[1] * shape[2], shape[2], 1)
        return packed.view(dtype).as_strided(
            (packed.shape[0], *shape),
            (packed.stride(0) // itemsize, *inner_strides),
            storage_offset=(packed.storage_offset() + offset) // itemsize,
        )

    def cache(self, layer, kind):
        geometry = self.config.attention(layer)
        name = f"layer{layer}.{kind}"
        if geometry.window > 0:
            return self.reserved_region(name)
        return self._packed_view((layer, kind), KV_DTYPE)

    def draft_cache(self, layer, kind):
        if self.config.draft is None:
            raise ValueError("Ergo ContinuationPool has no allocated DSpark draft KV pages")
        return self._packed_view(("draft", layer, kind), DRAFT_KV_DTYPE)

    def window_page_stride(self, layer):
        geometry = self.config.attention(layer)
        _, heads = geometry.local(self.shard)
        record = PAGE_TOKENS * heads * geometry.key_dim * KV_DTYPE.itemsize
        if self.layout.row_bytes % record:
            raise ValueError("circular continuation rows must align to physical KV pages")
        return self.layout.row_bytes // record

    def window_pages(self, layer, kind):
        """Expose circular sliding-window rings as 128-token pages with continuation row stride intact."""
        geometry = self.config.attention(layer)
        _, heads = geometry.local(self.shard)
        dim = geometry.key_dim if kind == "key" else geometry.value_dim
        region = self.layout.region(f"layer{layer}.{kind}")
        row_pages = self.window_page_stride(layer)
        pages = (self.reserved_backing.shape[0] - 1) * row_pages + geometry.window // PAGE_TOKENS
        return self.reserved_backing.view(KV_DTYPE).as_strided(
            (pages, PAGE_TOKENS, heads, dim),
            (PAGE_TOKENS * heads * dim, heads * dim, dim, 1),
            storage_offset=region.offset // KV_DTYPE.itemsize,
        )
