# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-resident Gated DeltaNet histories and paged full-attention KV."""

from dataclasses import dataclass, replace

import torch

from hyperflare_recipes.components.gated_delta import GDNState
from hyperflare_recipes.components.paged_batch import ROTARY_OFFSET
from hyperflare_recipes.components.paged_state import PagedStateStorage, nvfp4_kv_page_specs
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS

KV_CACHE_DTYPES = ("nvfp4_4o6kv", "fp8_e4m3")


def normalize_kv_cache_dtype(kv_cache_dtype: str) -> str:
    if kv_cache_dtype == "fp8":
        return "fp8_e4m3"
    if kv_cache_dtype not in KV_CACHE_DTYPES:
        raise ValueError(
            f"unsupported kv_cache_dtype: {kv_cache_dtype!r}; expected one of {KV_CACHE_DTYPES}"
        )
    return kv_cache_dtype


def _resolve_kv_cache_dtype(config, kv_cache_dtype: str | None) -> str:
    if kv_cache_dtype is None:
        kv_cache_dtype = "nvfp4_4o6kv" if getattr(config, "is_quokka", False) else "fp8_e4m3"
    return normalize_kv_cache_dtype(kv_cache_dtype)


def page_specs(config, *, mtp=False, kv_cache_dtype: str | None = None):
    dtype = _resolve_kv_cache_dtype(config, kv_cache_dtype)
    kv_heads = config.text["num_key_value_heads"]
    head_dim = config.text["head_dim"]
    if dtype == "nvfp4_4o6kv":
        for index, kind in enumerate(config.layers):
            if kind == "full_attention":
                yield from nvfp4_kv_page_specs(
                    f"layer{index}",
                    page_tokens=PAGE_TOKENS,
                    kv_heads=kv_heads,
                    head_dim=head_dim,
                    kv_dtype="nvfp4_4o6kv",
                )
        return
    size = PAGE_TOKENS * kv_heads * head_dim
    for index, kind in enumerate(config.layers):
        if kind == "full_attention":
            for field in ("key", "value"):
                yield f"layer{index}.{field}", (size,)


def page_bytes(config, *, mtp=False, kv_cache_dtype: str | None = None):
    return sum(shape[0] for _, shape in page_specs(config, mtp=mtp, kv_cache_dtype=kv_cache_dtype))


def _local_gdn_dims(config):
    text = config.text
    return (
        text.get("linear_num_key_heads", 16),
        text.get("linear_num_value_heads", 48),
        text.get("linear_key_head_dim", 128),
        text.get("linear_value_head_dim", 128),
    )


def continuation_layout(config, *, mtp=False, verification_width=8, rotary_offset=False,
                        kv_cache_dtype: str | None = None, world_size: int = 1):
    """Continuation regions; ``rotary_offset`` adds a request's three-axis offset.

    A text-only preparation has no per-axis prompt positions, so every position
    is its token index and no continuation region stores an offset. The region
    exists only for a preparation that declares three-axis positions.
    """
    if type(verification_width) is not int or not 1 <= verification_width <= 16:
        raise ValueError("Qwen verification capacity must be an integer in [1,16]")
    if type(rotary_offset) is not bool:
        raise TypeError("rotary offset selection must be a boolean")
    dtype = _resolve_kv_cache_dtype(config, kv_cache_dtype)
    lin_k, lin_v, lkd, lvd = _local_gdn_dims(config)
    conv_dim = 2 * lin_k * lkd + lin_v * lvd
    regions = []
    for index, kind in enumerate(config.layers):
        if kind == "linear_attention":
            regions.extend(((f"layer{index}.convolution", (conv_dim, 2 + verification_width if mtp else 3), torch.bfloat16),
                            (f"layer{index}.recurrent", (lin_v, lkd, lvd), torch.float32)))
    for name, shape in page_specs(config, mtp=mtp, kv_cache_dtype=dtype):
        # Every physical page plane is byte-addressed for continuation transfers;
        # attention views reinterpret E4M3 scale bytes only where the kernel needs it.
        regions.append((name, shape, torch.uint8))
    if mtp:
        from hyperflare_recipes.components.dflash2_geometry import draft_context_specs
        from hyperflare_recipes.components.parallel import TensorParallelShard

        regions.extend(draft_context_specs(config.draft, TensorParallelShard(0, world_size)))
    regions.extend((("last_hidden", (config.hidden,), torch.bfloat16),
                    ("consumed_tokens", (1,), torch.int64)))
    if rotary_offset:
        regions.append((ROTARY_OFFSET, (1,), torch.int64))
    # The layout declares which region its batch and draft rounds read for
    # per-row positions; a text-only layout declares none.
    return StateLayout.from_specs(regions,
        rotary_region=ROTARY_OFFSET if rotary_offset else None)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    kv_cache_dtype: str = "fp8_e4m3"
    world_size: int = 1

    @classmethod
    def for_model(cls, config, slots, pages, device, *, mtp=False, verification_width=8,
                  rotary_offset=False, kv_cache_dtype: str | None = None, world_size: int = 1,
                  **kwargs):
        dtype = _resolve_kv_cache_dtype(config, kv_cache_dtype)
        pool = cls.allocate(
            continuation_layout(config, mtp=mtp, verification_width=verification_width,
                                rotary_offset=rotary_offset, kv_cache_dtype=dtype,
                                world_size=world_size),
            page_specs(config, mtp=mtp, kv_cache_dtype=dtype),
            slots, pages, device, **kwargs,
        )
        return replace(pool, kv_cache_dtype=dtype, world_size=world_size)

    def partial_pages(self):
        return tuple(self.pages.items())

    def recurrent(self, layer):
        return GDNState(self.reserved_region(f"layer{layer}.convolution"),
                        self.reserved_region(f"layer{layer}.recurrent"))

    def attention(self, layer, config):
        prefix = f"layer{layer}"
        if self.kv_cache_dtype == "nvfp4_4o6kv":
            return self.nvfp4_kv_views(
                prefix,
                page_tokens=PAGE_TOKENS,
                kv_heads=config.text["num_key_value_heads"],
                head_dim=config.text["head_dim"],
                kv_dtype="nvfp4_4o6kv",
            )
        shape = (-1, PAGE_TOKENS, config.text["num_key_value_heads"], config.text["head_dim"])
        return tuple(self.pages[f"{prefix}.{field}"].view(torch.float8_e4m3fn).view(shape)
                     for field in ("key", "value"))
