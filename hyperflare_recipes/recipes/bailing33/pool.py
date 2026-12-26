# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact-prefix Ling-3.3-Flash continuation state: 63 KDA + 9 CSA partial pages and C4 tails."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.recurrent import DeltaState
from ignition.components.state import StateLayout, StateStorage

from .config import SUPPORTED_WORLD_SIZES
from .contract import CSA_INDEX_RECORD_BYTES, CSA_LATENT_RECORD_BYTES
from .indexer import IndexState
from .mla import MLAState
from .state import DecoderState

# One 64-token x 576-dim FP8 E4M3 DSpark dense-MLA page (exact multiple of 256 B alignment).
DSPARK_FP8_PAGE_BYTES = 64 * 576


def continuation_layout(layer_types, world_size: int, *, speculative: bool = False) -> StateLayout:
    """Compute one rank's row layout covering 63 KDA recurrent/conv states and 9 CSA tails/partial pages."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"Ling-3.3-Flash continuation storage requires TP world size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    layer_types = tuple(layer_types)
    if not layer_types:
        raise ValueError("Ling-3.3-Flash continuation storage requires at least one attention layer")
    heads = 64 // world_size
    conv_cols = 10 if speculative else 3
    ring_cols = 12 if speculative else 4
    regions = []
    for index, kind in enumerate(layer_types):
        if kind == "linear_attention":
            regions.extend((
                (f"layer{index}.recurrent", (heads, 128, 128), torch.float32),
                (f"layer{index}.convolution", (3 * heads * 128, conv_cols), torch.bfloat16),
            ))
        elif kind == "indexed_attention":
            regions.extend((
                (f"layer{index}.index_tail", (2, ring_cols, 128), torch.bfloat16),
                (f"layer{index}.index_tail_positions", (3, ring_cols), torch.int64),
                (f"layer{index}.latent_page", (4, 64, CSA_LATENT_RECORD_BYTES), torch.uint8),
                (f"layer{index}.index_page", (64, CSA_INDEX_RECORD_BYTES), torch.uint8),
            ))
        else:
            raise ValueError(f"unsupported Ling-3.3-Flash attention layer type: {kind!r}")
    if speculative:
        for draft_idx in range(3):
            regions.extend((
                (f"draft{draft_idx}.latent", (2048, 576), torch.float8_e4m3fn),
                (f"draft{draft_idx}.tail", (128, 576), torch.float8_e4m3fn),
            ))
    regions.extend((
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
        ("mrope_position_delta", (1,), torch.int64),
    ))
    layout = StateLayout.from_specs(regions)
    if speculative:
        rem = layout.row_bytes % DSPARK_FP8_PAGE_BYTES
        if rem:
            regions.append(("_draft_page_pad", (DSPARK_FP8_PAGE_BYTES - rem,), torch.uint8))
            layout = StateLayout.from_specs(regions)
    return layout


@dataclass(frozen=True)
class ContinuationPool(StateStorage):
    """Per-slot continuation storage with separate paged pools for the 9 CSA layers."""

    decoder: DecoderState
    consumed_tokens: torch.Tensor
    last_hidden: torch.Tensor
    mrope_position_delta: torch.Tensor
    draft_latents: tuple[torch.Tensor, ...] = ()
    draft_tails: tuple[torch.Tensor, ...] = ()

    def draft_latent(self, index: int) -> torch.Tensor:
        return self.draft_latents[index]

    def draft_tail(self, index: int) -> torch.Tensor:
        return self.draft_tails[index]

    def draft_latent_page_view(self, index: int) -> tuple[torch.Tensor, int]:
        """Return zero-copy 3D FP8 page view ``[num_phys_pages, 64, 576]`` and ``slot_stride_pages``."""
        latent_region = self.layout.region(f"draft{index}.latent")
        tail_region = self.layout.region(f"draft{index}.tail")
        if self.layout.row_bytes % DSPARK_FP8_PAGE_BYTES != 0:
            raise ValueError(
                f"speculative continuation row_bytes {self.layout.row_bytes} must be divisible by "
                f"{DSPARK_FP8_PAGE_BYTES}"
            )
        if tail_region.offset != latent_region.offset + 32 * DSPARK_FP8_PAGE_BYTES:
            raise ValueError(f"draft{index}.tail must immediately follow draft{index}.latent with zero gap")
        if tail_region.offset + tail_region.nbytes > self.layout.row_bytes:
            raise ValueError(f"draft{index}.tail exceeds continuation row_bytes")
        slot_stride_pages = self.layout.row_bytes // DSPARK_FP8_PAGE_BYTES
        raw = self.backing.view(-1)[latent_region.offset :]
        num_pages = raw.numel() // DSPARK_FP8_PAGE_BYTES
        page_view = raw[: num_pages * DSPARK_FP8_PAGE_BYTES].view(torch.float8_e4m3fn).view(num_pages, 64, 576)
        return page_view, slot_stride_pages

    @classmethod
    def allocate(
        cls,
        layer_types,
        world_size: int,
        slots: int,
        pages: int,
        device,
        *,
        speculative: bool = False,
        storage=None,
        maximum_pages: int | None = None,
        context_ranks: int = 1,
        virtual=None,
    ) -> ContinuationPool:
        layer_types = tuple(layer_types)
        if type(pages) is not int or pages <= 0:
            raise ValueError("Ling-3.3-Flash continuation storage requires positive page capacity")
        core_storage = storage
        state_storage = StateStorage.allocate(
            continuation_layout(layer_types, world_size, speculative=speculative),
            slots,
            device,
            storage=storage,
        )
        page_storage = core_storage if core_storage is not None else virtual
        maximum = pages if page_storage is None else maximum_pages
        if maximum is None or maximum < pages:
            raise ValueError("Ling-3.3-Flash virtual page capacity must cover prepared pages on every rank")

        def page_tensor(name: str, shape: tuple[int, ...], **options) -> torch.Tensor:
            if page_storage is None:
                return torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
            return page_storage.device_allocate(
                name,
                (maximum, *shape),
                torch.uint8,
                group="KV_PAGES",
                maximum=maximum,
                units=pages,
                **options,
            )

        layers = []
        for index, kind in enumerate(layer_types):
            if kind == "linear_attention":
                layers.append(
                    DeltaState(
                        state_storage.region(f"layer{index}.convolution"),
                        state_storage.region(f"layer{index}.recurrent"),
                    )
                )
            else:
                cache = page_tensor(f"kv-{index}-latent", (4, 64, CSA_LATENT_RECORD_BYTES)).view(
                    -1, 64, CSA_LATENT_RECORD_BYTES
                )
                index_cache = page_tensor(
                    f"kv-{index}-index", (64, CSA_INDEX_RECORD_BYTES), pin_in_device=True
                )
                peers = (
                    torch.full((context_ranks,), cache.data_ptr(), dtype=torch.int64, device=device)
                    if context_ranks > 1
                    else None
                )
                layers.append(
                    MLAState(
                        cache=cache,
                        index=IndexState(
                            cache=index_cache,
                            tail=state_storage.region(f"layer{index}.index_tail"),
                            tail_positions=state_storage.region(f"layer{index}.index_tail_positions"),
                        ),
                        peers=peers,
                    )
                )
        draft_latents = (
            tuple(state_storage.region(f"draft{draft_idx}.latent") for draft_idx in range(3))
            if speculative
            else ()
        )
        draft_tails = (
            tuple(state_storage.region(f"draft{draft_idx}.tail") for draft_idx in range(3))
            if speculative
            else ()
        )
        state_storage.memory_capacity[1] = pages
        return cls(
            backing=state_storage.backing,
            layout=state_storage.layout,
            memory_capacity=state_storage.memory_capacity,
            decoder=DecoderState(tuple(layers)),
            consumed_tokens=state_storage.region("consumed_tokens"),
            last_hidden=state_storage.region("last_hidden"),
            mrope_position_delta=state_storage.region("mrope_position_delta"),
            draft_latents=draft_latents,
            draft_tails=draft_tails,
        )

    def replace_pages(self, pages: int, *, metadata_mode=None, ranks: int = 1, share=None):
        """Rebind every CSA layer's physical page pool to ``pages`` empty pages."""
        if type(pages) is not int or pages <= 0:
            raise ValueError("Ling-3.3-Flash continuation storage requires positive page capacity")
        device = self.backing.device

        def empty(shape, dtype=torch.uint8):
            if metadata_mode is not None:
                from ignition.preparation.deferred import deferred_tensor

                return deferred_tensor(shape, dtype=dtype, device=device, mode=metadata_mode)
            return torch.zeros(shape, dtype=dtype, device=device)

        shared = []
        for state in self.decoder.layers:
            if not isinstance(state, MLAState):
                continue
            object.__setattr__(state, "cache", None)
            object.__setattr__(state.index, "cache", None)
            shape, peers = (pages * 4, 64, CSA_LATENT_RECORD_BYTES), None
            if ranks > 1 and metadata_mode is None and share is not None:
                pool = share(pages * 4 * 64 * CSA_LATENT_RECORD_BYTES)
                shared.append(pool)
                cache, peers = pool.tensor.view(shape), pool.addresses
            else:
                cache = empty(shape)
                if ranks > 1:
                    peers = empty((ranks,), torch.int64)
                    if metadata_mode is None:
                        peers.fill_(cache.data_ptr())
            object.__setattr__(state, "cache", cache)
            object.__setattr__(state, "peers", peers)
            object.__setattr__(state.index, "cache", empty((pages, 64, CSA_INDEX_RECORD_BYTES)))
        return shared

    def clear_for_preparation(self) -> None:
        self.backing.zero_()
        pages = int(self.memory_capacity[1].item())
        for layer in self.decoder.layers:
            if isinstance(layer, MLAState):
                layer.cache[: pages * 4].zero_()
                layer.index.cache[:pages].zero_()

    def partial_pages(self):
        for index, layer in enumerate(self.decoder.layers):
            if isinstance(layer, MLAState):
                pages = layer.index.cache.shape[0]
                yield f"layer{index}.latent_page", layer.cache.view(pages, -1)
                yield f"layer{index}.index_page", layer.index.cache.view(pages, -1)
