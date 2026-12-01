# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paged GQA and region summaries, with sliding and partial-region continuation state."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS

PACKED_PLANE = "kv_packed"


def packed_page_layout(config, shard, *, dcp_size=1, shard_index=False):
    """Byte offsets ``(offset, nbytes, shape)`` inside one packed uint8 KV page per rank."""
    if type(dcp_size) is not int or dcp_size < 1:
        raise ValueError("packed page layout requires a positive integer dcp_size")
    offsets = {}
    cursor = 0
    ratio = config.sparse["region_block_size"]
    proxy_dim = config.sparse["proxy_dim"]
    # Physical K/V records per rank remain PAGE_TOKENS (128).
    # Replicated index holds (PAGE_TOKENS * dcp_size) // ratio groups; sharded index holds PAGE_TOKENS // ratio.
    index_groups = (PAGE_TOKENS if shard_index else PAGE_TOKENS * dcp_size) // ratio
    for layer in range(config.layers):
        a = config.attention(layer)
        if a.window < 0:
            _, heads = a.local(shard)
            kv_bytes = PAGE_TOKENS * heads * a.dimension
            for kind in ("key", "value"):
                offsets[(layer, kind)] = (cursor, kv_bytes, (PAGE_TOKENS, heads, a.dimension))
                cursor += kv_bytes
            idx_bytes = index_groups * proxy_dim
            offsets[(layer, "index")] = (cursor, idx_bytes, (index_groups, proxy_dim))
            cursor += idx_bytes
    return offsets, cursor


def page_specs(config, shard, *, dcp_size=1, shard_index=False):
    _, total = packed_page_layout(config, shard, dcp_size=dcp_size, shard_index=shard_index)
    yield PACKED_PLANE, (total,)


def page_bytes(config, shard, *, dcp_size=1, shard_index=False):
    _, total = packed_page_layout(config, shard, dcp_size=dcp_size, shard_index=shard_index)
    return total


def continuation_layout(config, shard, *, mtp=True, dcp_size=1, shard_index=False):
    regions = []
    for layer in range(config.layers):
        a = config.attention(layer)
        if a.window > 0:
            _, heads = a.local(shard)
            regions.extend((f"layer{layer}.{kind}", (a.window, heads, a.dimension), torch.float8_e4m3fn)
                           for kind in ("key", "value"))
        else:
            regions.extend((f"layer{layer}.pending_{kind}",
                            (config.sparse["region_block_size"], 1, config.sparse["proxy_dim"]), torch.bfloat16)
                           for kind in ("key", "gate"))
    regions.extend((name, shape, torch.uint8)
                   for name, shape in page_specs(config, shard, dcp_size=dcp_size, shard_index=shard_index))
    if mtp:
        regions.append(("draft.target_hidden", (config.hidden,), torch.bfloat16))
        width = config.text["num_nextn_predict_layers"] + 1
        regions.extend((("draft.pending_count", (1,), torch.int32),
                        ("draft.pending_tokens", (width,), torch.int64),
                        ("draft.pending_hidden", (width, config.hidden), torch.bfloat16),
                        ("draft.pending_embedding", (width, config.hidden), torch.bfloat16)))
        for index in range(config.text["num_nextn_predict_layers"]):
            a = config.attention(config.layers + index)
            _, heads = a.local(shard)
            regions.extend((f"draft{index}.{kind}", (a.window, heads, a.dimension), torch.float8_e4m3fn)
                           for kind in ("key", "value"))
            if index + 1 < config.text["num_nextn_predict_layers"]:
                regions.append((f"draft{index}.hidden", (config.hidden,), torch.bfloat16))
    regions.extend((("last_hidden", (config.hidden,), torch.bfloat16), ("consumed_tokens", (1,), torch.int64)))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: object
    shard: object
    dcp_size: int = 1
    shard_index: bool = False

    @classmethod
    def for_model(cls, config, shard, slots, pages, device, *, mtp=True,
                  dcp_size=1, shard_index=False, **kwargs):
        layout = continuation_layout(config, shard, mtp=mtp, dcp_size=dcp_size, shard_index=shard_index)
        specs = tuple(page_specs(config, shard, dcp_size=dcp_size, shard_index=shard_index))
        backing = PagedStateStorage.allocate(layout, specs, slots, pages, device, **kwargs)
        return cls(backing.backing, backing.layout, backing.memory_capacity, backing.pages,
                   backing.reserved_backing, config, shard, dcp_size, shard_index)

    def cache(self, layer, kind):
        a = self.config.attention(layer)
        name = f"layer{layer}.{kind}" if layer < self.config.layers else f"draft{layer - self.config.layers}.{kind}"
        if a.window > 0 or kind.startswith("pending_"):
            return self.reserved_region(name)
        offsets, _ = packed_page_layout(
            self.config, self.shard, dcp_size=self.dcp_size, shard_index=self.shard_index
        )
        offset, _, shape = offsets[(layer, kind)]
        packed = self.pages[PACKED_PLANE]
        inner_strides = (shape[1] * shape[2], shape[2], 1) if len(shape) == 3 else (shape[1], 1)
        return packed.view(torch.float8_e4m3fn).as_strided(
            (packed.shape[0], *shape),
            (packed.stride(0), *inner_strides),
            storage_offset=packed.storage_offset() + offset,
        )
