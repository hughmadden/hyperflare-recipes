# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo text graph bindings, continuation state, 1-plane packed KV codec layout, and Elastic VMM contract."""

from __future__ import annotations

import math

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .frontend import FRONTEND
from .pool import PACKED_PLANE, PAGE_TOKENS, packed_page_spans

CUDA_VMM_GRANULARITY_BYTES = 2 << 20
ELASTIC_BAND_QUANTUM_EP = 1


def checkpoint_encoding(name, dtype, shape):
    """Lossless KV codec encoding for one contiguous Ergo checkpoint field."""
    base = name.removeprefix("cache.")
    dtype_name = str(dtype)
    dims = tuple(shape)
    if dtype_name == "torch.uint8":
        if base.startswith("draft") and base.endswith((".key", ".value")) and math.prod(dims) > 0 and math.prod(dims) % 2 == 0:
            return c.CodecEncoding.BFLOAT16
        if base.startswith("layer") and base.endswith((".key", ".value")) and dims == (PAGE_TOKENS * 512,):
            return c.CodecEncoding.FP8_PAGE_512
    if (
        dtype_name == "torch.float8_e4m3fn"
        and base.startswith("layer")
        and base.endswith((".key", ".value"))
        and len(dims) >= 2
        and dims[0] > 0
        and dims[0] % 64 == 0
        and math.prod(dims[1:]) == 512
    ):
        return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def _kv_packed_subfields(pool, total_length: int) -> list[tuple[int, int, c.CodecEncoding]]:
    """Return contiguous ``(rel_offset, length, CodecEncoding)`` spans for one 1-plane ``kv_packed`` unit."""
    spans = getattr(pool, "kv_packed_spans", None)
    if spans is None and hasattr(pool, "config") and hasattr(pool, "shard"):
        spans = packed_page_spans(pool.config, pool.shard)
    if spans is None:
        enc = (
            c.CodecEncoding.FP8_PAGE_512
            if total_length % c.CodecEncoding.FP8_PAGE_512.block_bytes == 0
            else c.CodecEncoding.BYTES
        )
        return [(0, total_length, enc)]
    fp8_bytes, draft_bf16_bytes, layout_total = (int(x) for x in spans)
    if layout_total != total_length or fp8_bytes < 0 or draft_bf16_bytes < 0 or fp8_bytes + draft_bf16_bytes > total_length:
        return [(0, total_length, c.CodecEncoding.BYTES)]
    parts: list[tuple[int, int, c.CodecEncoding]] = []
    if fp8_bytes > 0:
        fp8_enc = (
            c.CodecEncoding.FP8_PAGE_512
            if fp8_bytes % c.CodecEncoding.FP8_PAGE_512.block_bytes == 0
            else c.CodecEncoding.BYTES
        )
        parts.append((0, fp8_bytes, fp8_enc))
    if draft_bf16_bytes > 0:
        draft_enc = (
            c.CodecEncoding.BFLOAT16
            if draft_bf16_bytes % c.CodecEncoding.BFLOAT16.block_bytes == 0
            else c.CodecEncoding.BYTES
        )
        parts.append((fp8_bytes, draft_bf16_bytes, draft_enc))
    tail_off = fp8_bytes + draft_bf16_bytes
    if tail_off < total_length:
        parts.append((tail_off, total_length - tail_off, c.CodecEncoding.BYTES))
    return parts


def ergo_codec_layout(pool, regions, buffers):
    """Build lossless Selene ``codec_layout`` with exact 2-span sub-fields for 1-plane ``kv_packed``."""
    base_layout = c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding)
    if base_layout is None:
        return None
    has_packed = PACKED_PLANE in getattr(pool, "pages", {}) or any(
        r.name == PACKED_PLANE for r in getattr(pool.layout, "regions", ())
    )
    if not has_packed:
        return base_layout

    packed_state_span: tuple[int, int] | None = None
    for r in getattr(pool.layout, "regions", ()):
        if r.name == PACKED_PLANE:
            packed_state_span = (int(r.offset), int(r.nbytes))
            break

    packed_page_buf = f"cache.{PACKED_PLANE}"
    expanded = []
    for field in base_layout["fields"]:
        buf = field["buffer"]
        off = int(field["offset"])
        length = int(field["length"])
        if buf == packed_page_buf and off == 0:
            for rel_off, sub_len, enc in _kv_packed_subfields(pool, length):
                validated = c._validate_codec_encoding(
                    enc, offset=off + rel_off, length=sub_len, label=f"{buf}@{off + rel_off}"
                )
                expanded.append(dict(buffer=buf, offset=off + rel_off, length=sub_len, encoding=validated))
        elif buf == "state_pool" and packed_state_span is not None and (off, length) == packed_state_span:
            for rel_off, sub_len, enc in _kv_packed_subfields(pool, length):
                validated = c._validate_codec_encoding(
                    enc, offset=off + rel_off, length=sub_len, label=f"{buf}:{PACKED_PLANE}@{off + rel_off}"
                )
                expanded.append(dict(buffer=buf, offset=off + rel_off, length=sub_len, encoding=validated))
        else:
            expanded.append(field)
    return dict(revision=base_layout["revision"], fields=expanded)


def elastic_expert_bands(
    num_experts: int = 64,
    min_slots: int = 24,
    max_slots: int = 64,
    band_slots: int = ELASTIC_BAND_QUANTUM_EP,
) -> list[dict[str, int]]:
    """Return 2 MiB-aligned elastic expert bands in shrink yield order (highest ``band_id`` first)."""
    if type(num_experts) is not int or num_experts <= 0:
        raise ValueError(f"Ergo num_experts must be positive int, got {num_experts!r}")
    if type(max_slots) is not int or not 0 < max_slots <= num_experts:
        raise ValueError(f"Ergo max_slots must be in (0, {num_experts}], got {max_slots!r}")
    if type(min_slots) is not int or not 0 < min_slots < max_slots:
        raise ValueError(f"Ergo min_slots must be in (0, {max_slots}), got {min_slots!r}")
    if type(band_slots) is not int or band_slots <= 0 or (max_slots - min_slots) % band_slots != 0:
        raise ValueError(
            f"Ergo elastic band_slots ({band_slots}) must divide max_slots - min_slots ({max_slots - min_slots})"
        )
    raw_bands: list[tuple[int, int]] = []
    top = max_slots
    while top > min_slots:
        raw_bands.append((top - band_slots, top))
        top -= band_slots
    count = len(raw_bands)
    return [
        {"band_id": count - 1 - idx, "slot_start": start, "slot_end": end}
        for idx, (start, end) in enumerate(raw_bands)
    ]


def elastic_expert_cache_contract(weights, *, validate_vmm_alignment: bool = True) -> dict | None:
    """Build ``elastic_expert_cache`` contract for dual-tensor Mia-AiLab EXL3 EP4 / EP8."""
    from .exl3_loader import Exl3RoutedExpertsWeights
    from .weights import MoEFeedForwardWeights

    min_slots = getattr(weights, "elastic_min_slots", None)
    if min_slots is None:
        return None
    layers: list[int] = []
    geometry: tuple[int, int, int, int, int] | None = None
    for layer_index, layer in enumerate(weights.layers):
        ffn = layer.feed_forward
        if not isinstance(ffn, MoEFeedForwardWeights):
            continue
        ex = ffn.experts
        if not isinstance(ex, Exl3RoutedExpertsWeights):
            continue
        if ex.host_w_up is None or ex.host_w_dn is None:
            raise ValueError(f"Elastic EXL3 layer {layer_index} requires MappedHost host_w_up/host_w_dn")
        n_exp = int(ex.num_local_experts)
        b_quantum = ELASTIC_BAND_QUANTUM_EP
        layer_geom = (n_exp, int(ex.max_slots), int(ex.up_slot_bytes), int(ex.down_slot_bytes), b_quantum)
        if geometry is None:
            geometry = layer_geom
        elif layer_geom != geometry:
            raise ValueError(f"Elastic layer {layer_index} geometry {layer_geom} != {geometry}")
        layers.append(layer_index)
    if geometry is None:
        raise ValueError("Elastic expert cache requires at least one EXL3 routed MoE layer")
    num_experts, max_slots, w13_slot_bytes, w2_slot_bytes, band_slots = geometry
    bands = elastic_expert_bands(
        num_experts=num_experts,
        min_slots=int(min_slots),
        max_slots=max_slots,
        band_slots=band_slots,
    )
    if validate_vmm_alignment:
        for sb in (w13_slot_bytes, w2_slot_bytes):
            if sb == 0:
                continue
            if (int(min_slots) * sb) % CUDA_VMM_GRANULARITY_BYTES != 0:
                raise ValueError(f"Elastic pinned base bytes ({int(min_slots) * sb}) must be 2 MiB-aligned")
            for band in bands:
                band_bytes = (band["slot_end"] - band["slot_start"]) * sb
                if band_bytes % CUDA_VMM_GRANULARITY_BYTES != 0:
                    raise ValueError(f"Elastic band {band['band_id']} bytes ({band_bytes}) must be 2 MiB-aligned")
    return {
        "num_experts": num_experts,
        "min_slots": int(min_slots),
        "max_slots": max_slots,
        "w13_bytes_per_slot": w13_slot_bytes,
        "w2_bytes_per_slot": w2_slot_bytes,
        "bands": bands,
        "layers": layers,
    }


def register_elastic_expert_buffers(buffers: dict, weights) -> None:
    """Register per-layer EXL3 dual-tensor elastic execution buffers."""
    from .exl3_loader import Exl3RoutedExpertsWeights
    from .weights import MoEFeedForwardWeights

    if getattr(weights, "elastic_min_slots", None) is None:
        return
    mapping = (
        ("vram_w13", "w_up"),
        ("host_w13", "host_w_up"),
        ("vram_w2", "w_dn"),
        ("host_w2", "host_w_dn"),
        ("expert_to_slot", "expert_to_slot"),
        ("slot_to_expert", "slot_to_expert"),
        ("slot_last_used", "slot_stamp"),
        ("active_slots", "active_slots"),
    )
    for layer_index, layer in enumerate(weights.layers):
        ffn = layer.feed_forward
        if not isinstance(ffn, MoEFeedForwardWeights):
            continue
        ex = ffn.experts
        if not isinstance(ex, Exl3RoutedExpertsWeights):
            continue
        prefix = f"elastic.L{layer_index}"
        for contract_field, attr in mapping:
            tensor = getattr(ex, attr, None)
            if tensor is None:
                raise ValueError(f"Elastic layer {layer_index} missing required buffer {attr!r}")
            name = f"{prefix}.{contract_field}"
            if name in buffers:
                raise ValueError(f"Duplicate elastic execution buffer {name!r}")
            buffers[name] = tensor


def prepare(signatures, buffers, pool, *, vocabulary, drafting: bool = False, elastic_expert_cache=None):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()}}
    if "decode" in inputs:
        inputs["decode"].pop("token_ids", None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=0,
        )
        if drafting
        else None
    )
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    all_regions = [
        dict(
            kind=p.CONTINUATION_STATE,
            storage=continuation,
            tokens_per_record=1,
            window_tokens=0,
        ),
        *regions,
    ]
    contract = c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=ergo_codec_layout(pool, all_regions, buffers),
        regions=all_regions,
        graphs=c.graph_contracts(
            signatures,
            inputs,
            continuation=continuation,
            pending=c.state_view("request_pending_token", 8),
            cursor=cursor,
        ),
        frontend=FRONTEND,
    )
    if elastic_expert_cache is not None:
        contract["elastic_expert_cache"] = elastic_expert_cache
    return contract
