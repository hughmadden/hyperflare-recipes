# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared compressed pages and complete per-request continuation state."""

from dataclasses import dataclass

import torch

from ignition.components.state import StateLayout
from hyperflare_recipes.components.paged_state import PagedStateStorage

PAGE_TOKENS = 128
SWA_RECORD_BYTES = 528
COMPRESSED_RECORD_BYTES = 288
INDEX_RECORD_BYTES = 68


def page_specs(config):
    """One logical page covers the same token span in every source region."""
    for source in config.sources:
        records = source.records(PAGE_TOKENS)
        yield f"layer{source.layer}.latent_page", (records * COMPRESSED_RECORD_BYTES,)
        yield f"layer{source.layer}.index_page", (records * INDEX_RECORD_BYTES,)


def page_bytes(config):
    return sum(shape[0] for _, shape in page_specs(config))


def window_region_name(layer: int, *, pass_idx: int = 0, draft: bool = False) -> str:
    """Return the continuation-pool region name for a layer's sliding window."""
    if draft:
        if pass_idx != 0:
            raise ValueError("draft sliding windows do not have looped passes")
        return f"draft{layer}.window"
    if type(pass_idx) is not int or pass_idx < 0:
        raise ValueError(f"pass_idx must be a non-negative integer; got {pass_idx!r}")
    return f"layer{layer}.window" if pass_idx == 0 else f"layer{layer}.p{pass_idx}.window"


def continuation_layout(
    config,
    *,
    dspark=False,
    dfly2=False,
    loop_max_depth: int = 1,
    loop_core_layers: tuple[int, ...] = tuple(range(24, 36)),
):
    if dspark and dfly2:
        raise ValueError("continuation layout cannot enable both DSpark and DFly2 regions")
    if type(loop_max_depth) is not int or loop_max_depth < 1:
        raise ValueError(f"loop_max_depth must be a positive integer; got {loop_max_depth!r}")
    window_bytes = config.text["sliding_window"] * SWA_RECORD_BYTES
    regions = [(window_region_name(i), (window_bytes,), torch.uint8)
               for i in range(config.layers)]
    if loop_max_depth > 1:
        core_layers = tuple(int(i) for i in loop_core_layers)
        if any(not 0 <= i < config.layers for i in core_layers):
            raise ValueError(f"loop_core_layers out of range for {config.layers} layers: {core_layers!r}")
        for pass_idx in range(1, loop_max_depth):
            regions.extend(
                (window_region_name(i, pass_idx=pass_idx), (window_bytes,), torch.uint8)
                for i in core_layers
            )
    for source in config.sources:
        if source.ratio == 2:
            regions.extend((
                (f"layer{source.layer}.pending_values", (512,), torch.float32),
                (f"layer{source.layer}.pending_gates", (512,), torch.float32),
                (f"layer{source.layer}.pending_position", (1,), torch.int64),
            ))
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config))
    if dspark:
        regions.extend((window_region_name(i, draft=True), (128 * SWA_RECORD_BYTES,), torch.uint8)
                       for i in range(config.draft.layers))
    elif dfly2:
        regions.extend((f"draft_index{i}", (config.draft.index_topk,), torch.int32)
                       for i in range(len(config.draft.target_index_layers)))
    regions.extend((
        ("last_hidden", (config.text["hidden_size"],), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
        ("engram_history", (3,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: object
    loop_max_depth: int = 1
    loop_core_layers: tuple[int, ...] = tuple(range(24, 36))

    @classmethod
    def allocate(
        cls,
        config,
        slots,
        pages,
        device,
        *,
        storage=None,
        maximum_pages=None,
        maximum_rows=None,
        backed_slots=None,
        dspark=False,
        dfly2=False,
        loop_max_depth: int = 1,
        loop_core_layers: tuple[int, ...] = tuple(range(24, 36)),
    ):
        core_layers = tuple(int(i) for i in loop_core_layers)
        backing = PagedStateStorage.allocate(
            continuation_layout(
                config,
                dspark=dspark,
                dfly2=dfly2,
                loop_max_depth=loop_max_depth,
                loop_core_layers=core_layers,
            ),
            page_specs(config),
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
            loop_max_depth,
            core_layers,
        )

    def window(self, layer, *, draft=False, pass_idx: int = 0):
        """Expose the reserved row extent to cache writers; admission bounds physical rows."""
        return self.reserved_region(window_region_name(layer, pass_idx=pass_idx, draft=draft))

    def window_view(self, layer: int, pass_idx: int = 0):
        """Alias for ``window(layer, pass_idx=pass_idx)`` for looped core pass windows."""
        return self.window(layer, pass_idx=pass_idx)

    def all_window_names(self, *, loop_depth: int | None = None) -> tuple[str, ...]:
        """Return ordered backbone SWA window region names through ``loop_depth``."""
        depth = self.loop_max_depth if loop_depth is None else int(loop_depth)
        if depth < 1 or depth > self.loop_max_depth:
            raise ValueError(f"loop_depth {depth} out of allocated range [1, {self.loop_max_depth}]")
        names = [window_region_name(i) for i in range(self.config.layers)]
        for pass_idx in range(1, depth):
            names.extend(window_region_name(i, pass_idx=pass_idx) for i in self.loop_core_layers)
        return tuple(names)

    def draft_index(self, ordinal):
        return self.region(f"draft_index{ordinal}")
