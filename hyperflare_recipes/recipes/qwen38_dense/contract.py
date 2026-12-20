# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense Qwen text and image inputs, recurrent continuations, and paged attention storage."""

import re

from hyperflare_recipes.components.mixed_batch import mixed_contract_inputs
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from hyperflare_recipes.recipes.qwen38.contract import PATCH_CAPACITIES, VISION, frontend

from .config import PAGE_TOKENS
from .pool import normalize_kv_cache_dtype


def checkpoint_encoding(name, dtype, shape, *, kv_cache_dtype: str = "fp8_e4m3"):
    """Lossless KV codec encoding for one contiguous Qwen3.8 Dense checkpoint field."""
    base = name.removeprefix("cache.")
    if normalize_kv_cache_dtype(kv_cache_dtype) == "nvfp4_4o6kv":
        # NVFP4 4o6kv planes are byte-addressed E2M1 data and E4M3 block-16 scales;
        # the generic byte codec preserves every packed plane exactly.
        if re.fullmatch(r"layer[0-9]+\.(key|value|key_scales|value_scales)", base):
            return c.CodecEncoding.BYTES
        return c.default_field_encoding(name, dtype, shape)
    # One, two, or four 256-wide KV heads fill one through four 32 KiB codec blocks per plane.
    if (str(dtype) == "torch.uint8" and re.fullmatch(r"layer[0-9]+\.(key|value)", base)
            and tuple(shape) in ((PAGE_TOKENS * 256,), (PAGE_TOKENS * 512,), (PAGE_TOKENS * 1024,))):
        return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(signatures, buffers, pool, *, vocabulary, image_slots=0, world_size: int | None = None,
            kv_cache_dtype: str | None = None):
    """Declare the text contract, or with ``image_slots`` the image front end and vision graphs."""
    vision = image_slots > 0
    if world_size is None:
        world_size = getattr(pool, "world_size", 1)
    if world_size not in (1, 2, 4):
        raise ValueError(f"unsupported tensor-parallel world_size: {world_size!r}")
    if kv_cache_dtype is None:
        kv_cache_dtype = getattr(pool, "kv_cache_dtype", "fp8_e4m3")
    kv_cache_dtype = normalize_kv_cache_dtype(kv_cache_dtype)
    kinds = {s.kind for s in signatures.values()}
    if "vision" in kinds and not vision:
        raise ValueError("vision graphs require the image frontend and feature storage")
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    if vision:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs})
    mixed_contract_inputs(inputs, world_size=1 if world_size == 1 else world_size)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    mtp = any(s.speculation_enabled for s in signatures.values())
    consumed = pool.layout.region("consumed_tokens") if mtp else None
    cursor = dict(state=c.state_view("state_pool", pool.layout.row_bytes,
        offset=consumed.offset, nbytes=consumed.nbytes), lag_tokens=0) if mtp else None
    pending = c.state_view("request_pending_token", 8)
    regions = [c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
               for name, tensor in pool.pages.items()]
    graphs = c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=cursor)
    if vision:
        prefill_kinds = (p.PREFILL, p.SCORED_PREFILL, p.MIXED) + (
            (p.TERMINAL_PREFILL,) if hasattr(p, "TERMINAL_PREFILL") else ()
        )
        missing = [graph["graph"] for graph in graphs
                   if graph["kind"] in prefill_kinds
                   and not any(value["source"] == p.PROMPT_POSITION for value in graph["inputs"])]
        if missing:
            raise ValueError("three-axis prefill graphs must bind prompt positions: " + ", ".join(missing))
    return c.model_contract(vocabulary=vocabulary, page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers,
            field_encoding=lambda name, dtype, shape: checkpoint_encoding(
                name, dtype, shape, kv_cache_dtype=kv_cache_dtype)),
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
                 *regions],
        graphs=graphs,
        vision={**VISION, "feature_slots": image_slots} if vision else None,
        frontend=frontend(vision=vision))
