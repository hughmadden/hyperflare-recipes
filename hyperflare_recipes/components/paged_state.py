# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Continuation rows and heterogeneous page regions with runtime-sized backing."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch

from ignition.components.state import StateStorage

KV_CACHE_DTYPES = ("fp8", "nvfp4")
NVFP4_PAGE_TOKENS = 128
NVFP4_HEAD_DIM = 128
NVFP4_HEAD_DIMS = (128, 256)
NVFP4_KV_DTYPES = ("nvfp4_4o6k", "nvfp4_4o6kv")
NVFP4_DEFAULT_KV_DTYPE = "nvfp4_4o6k"
NVFP4_BLOCK_SIZE = 16


def validate_kv_cache_dtype(kv_cache_dtype: str) -> str:
    """Validate a recipe paged KV cache precision selector."""
    if kv_cache_dtype not in KV_CACHE_DTYPES:
        raise ValueError(f"unsupported kv_cache_dtype: {kv_cache_dtype!r}; expected one of {KV_CACHE_DTYPES}")
    return kv_cache_dtype


def nvfp4_kv_dtype_for(*, head_dim: int, kv_dtype: str = NVFP4_DEFAULT_KV_DTYPE) -> str:
    """Resolve and validate the NVFP4 format keyword for one head dimension.

    ``nvfp4_4o6k`` keeps its 128-dimension compatibility contract.  A
    256-dimension cache requires ``nvfp4_4o6kv``; the four physical planes
    have identical byte geometry for both formats.
    """
    if type(head_dim) is not int:
        raise ValueError(f"NVFP4 paged KV requires integer head_dim, got {head_dim!r}")
    if head_dim not in NVFP4_HEAD_DIMS:
        raise ValueError(
            f"NVFP4 paged KV requires head_dim in {NVFP4_HEAD_DIMS}, got {head_dim}"
        )
    if not isinstance(kv_dtype, str):
        raise ValueError(f"NVFP4 paged KV requires a string kv_dtype, got {kv_dtype!r}")
    resolved = {
        "nvfp4": "nvfp4_4o6kv" if head_dim == 256 else "nvfp4_4o6k",
        "nvfp4_4o6k": "nvfp4_4o6k",
        "nvfp4_4o6kv": "nvfp4_4o6kv",
    }.get(kv_dtype)
    if resolved is None:
        raise ValueError(
            f"unsupported NVFP4 paged KV kv_dtype: {kv_dtype!r}; expected one of {NVFP4_KV_DTYPES}"
        )
    if resolved == "nvfp4_4o6k" and head_dim != NVFP4_HEAD_DIM:
        raise ValueError(
            f"nvfp4_4o6k paged KV requires head_dim={NVFP4_HEAD_DIM}, got {head_dim}; "
            "use kv_dtype='nvfp4_4o6kv' for head_dim=256"
        )
    return resolved


def _validate_nvfp4_page_geometry(*, page_tokens: int, kv_heads: int, head_dim: int, kv_dtype: str) -> str:
    if page_tokens != NVFP4_PAGE_TOKENS:
        raise ValueError(
            f"NVFP4 paged KV requires page_tokens={NVFP4_PAGE_TOKENS}, got {page_tokens}"
        )
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"NVFP4 paged KV requires positive integer kv_heads, got {kv_heads!r}")
    return nvfp4_kv_dtype_for(head_dim=head_dim, kv_dtype=kv_dtype)


def nvfp4_kv_page_specs(
    prefix: str,
    *,
    page_tokens: int,
    kv_heads: int,
    head_dim: int,
    kv_dtype: str = NVFP4_DEFAULT_KV_DTYPE,
):
    """Yield the four byte-plane page specs of one block-16 NVFP4 KV layer."""
    _validate_nvfp4_page_geometry(
        page_tokens=page_tokens, kv_heads=kv_heads, head_dim=head_dim, kv_dtype=kv_dtype
    )
    data_bytes = page_tokens * kv_heads * (head_dim // 2)
    scale_bytes = page_tokens * kv_heads * (head_dim // NVFP4_BLOCK_SIZE)
    yield f"{prefix}.key", (data_bytes,)
    yield f"{prefix}.key_scales", (scale_bytes,)
    yield f"{prefix}.value", (data_bytes,)
    yield f"{prefix}.value_scales", (scale_bytes,)


@dataclass(frozen=True)
class PagedStateStorage(StateStorage):
    pages: dict[str, torch.Tensor]
    reserved_backing: torch.Tensor

    @classmethod
    def allocate(
        cls, layout, page_specs, slots, pages, device, *, storage=None, maximum_pages=None, maximum_rows=None,
        backed_slots=None, pinned_pages: Iterable[str] = (),
    ):
        """Keep the named KV planes on device when Helios extends the cache into host memory."""
        if type(pages) is not int or pages <= 0:
            raise ValueError("cache requires positive logical page capacity")
        maximum = pages if storage is None else maximum_pages
        if type(maximum) is not int or maximum < pages:
            raise ValueError("virtual cache extent must cover prepared physical pages")
        if isinstance(pinned_pages, (str, bytes, Mapping)) or not isinstance(pinned_pages, Iterable):
            raise ValueError("pinned_pages must be an iterable of page names")
        pinned = set()
        for name in pinned_pages:
            if not isinstance(name, str) or not name:
                raise ValueError("pinned_pages must contain nonempty strings")
            if name in pinned:
                raise ValueError(f"duplicate name in pinned_pages: {name!r}")
            pinned.add(name)
        if pinned:
            page_specs = tuple(page_specs)
            unknown = pinned.difference(name for name, _ in page_specs)
            if unknown:
                raise ValueError(f"unknown page names in pinned_pages: {sorted(unknown)}")
        backing = StateStorage.allocate(layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots)
        regions = {}
        for name, shape in page_specs:
            if storage is None:
                regions[name] = torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
            else:
                options = dict(group="KV_PAGES", maximum=maximum, units=pages)
                if name in pinned:
                    options["pin_in_device"] = True
                regions[name] = storage.device_allocate(name, (maximum, *shape), torch.uint8, **options)
        backing.memory_capacity[1] = pages
        reserved = backing.backing
        if storage is not None:
            from ignition.preparation.storage_views import tensor_from_pointer as _tensor_from_pointer

            region = next(r for r in storage.dynamic_regions if r.address == backing.backing.data_ptr())
            reserved = _tensor_from_pointer(
                region.address,
                shape=(region.maximum, layout.row_bytes),
                dtype=torch.uint8,
                device=backing.backing.device,
                nbytes=region.maximum * layout.row_bytes,
            )
        return cls(backing.backing, backing.layout, backing.memory_capacity, regions, reserved)

    def reserved_region(self, name):
        """Expose reserved rows to kernels whose admission checks bound physical rows."""
        region = self.layout.region(name)
        return (
            self.reserved_backing[:, region.offset : region.offset + region.nbytes]
            .view(region.dtype)
            .view(self.reserved_backing.shape[0], *region.shape)
        )

    @property
    def last_hidden(self):
        return self.region("last_hidden")

    def partial_pages(self):
        return self.pages.items()

    def nvfp4_kv_views(
        self,
        prefix: str,
        *,
        page_tokens: int,
        kv_heads: int,
        head_dim: int,
        kv_dtype: str = NVFP4_DEFAULT_KV_DTYPE,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(k_cache, k_scales, v_cache, v_scales)`` attention views of one layer.

        All four stored page planes remain byte-addressed uint8 for continuation
        transfers. This attention-only view reinterprets the E4M3 scale bytes as
        float8_e4m3fn for ``nvfp4_4o6kv`` and leaves them as uint8 for
        ``nvfp4_4o6k``.
        """
        resolved = _validate_nvfp4_page_geometry(
            page_tokens=page_tokens, kv_heads=kv_heads, head_dim=head_dim, kv_dtype=kv_dtype
        )
        data_shape = (-1, page_tokens, kv_heads, head_dim // 2)
        scale_shape = (-1, page_tokens, kv_heads, head_dim // NVFP4_BLOCK_SIZE)
        scale_dtype = torch.float8_e4m3fn if resolved == "nvfp4_4o6kv" else torch.uint8
        return (
            self.pages[f"{prefix}.key"].view(*data_shape),
            self.pages[f"{prefix}.key_scales"].view(scale_dtype).view(*scale_shape),
            self.pages[f"{prefix}.value"].view(*data_shape),
            self.pages[f"{prefix}.value_scales"].view(scale_dtype).view(*scale_shape),
        )

    def clear_for_preparation(self):
        self.backing[:int(self.memory_capacity[0].item())].zero_()
        count = int(self.memory_capacity[1].item())
        for value in self.pages.values():
            value[:count].zero_()
