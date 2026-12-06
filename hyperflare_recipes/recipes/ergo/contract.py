# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo text graph bindings, continuation state, and 1-plane packed paged KV history contract."""

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .frontend import FRONTEND
from .pool import PAGE_TOKENS

CUDA_VMM_GRANULARITY_BYTES = 2 << 20
# Under TP8 TFQ5 (3.0 MiB/expert/layer), 8 experts = 24.000 MiB/L = exact 12 x 2 MiB VMM granules.
ELASTIC_BAND_QUANTUM_TP8 = 8


def elastic_expert_bands(
    num_experts: int = 256,
    min_slots: int = 64,
    max_slots: int = 192,
    band_slots: int = ELASTIC_BAND_QUANTUM_TP8,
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
    """Build single-tensor ``elastic_expert_cache`` contract for Ergo TP8/EP8 TFQ5 (``w2_bytes_per_slot=0``)."""
    from .tfq5_weights import Tfq5Ep2Tp4RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5RoutedExpertsWeights
    from .weights import MoEFeedForwardWeights

    min_slots = getattr(weights, "elastic_min_slots", None)
    if min_slots is None:
        return None
    layers: list[int] = []
    geometry: tuple[int, int, int, int] | None = None
    for layer_index, layer in enumerate(weights.layers):
        ffn = layer.feed_forward
        if not isinstance(ffn, MoEFeedForwardWeights) or not isinstance(
            ffn.experts, (Tfq5RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights)
        ):
            continue
        ex = ffn.experts
        if ex.host_w_packed is None:
            raise ValueError(f"Elastic TFQ5 layer {layer_index} requires MappedHost host_w_packed")
        is_ep8 = isinstance(ex, Tfq5Ep8RoutedExpertsWeights)
        is_ep2tp4 = isinstance(ex, Tfq5Ep2Tp4RoutedExpertsWeights)
        n_exp = int(ex.num_local_experts) if (is_ep8 or is_ep2tp4) else int(ex.num_experts)
        b_quantum = 1 if is_ep8 else (4 if is_ep2tp4 else ELASTIC_BAND_QUANTUM_TP8)
        layer_geom = (n_exp, int(ex.max_slots), int(ex.vram_w_packed[0].nbytes), b_quantum)
        if geometry is None:
            geometry = layer_geom
        elif layer_geom != geometry:
            raise ValueError(f"Elastic TFQ5 layer {layer_index} geometry {layer_geom} != {geometry}")
        layers.append(layer_index)
    if geometry is None:
        raise ValueError("Elastic TFQ5 requires at least one TFQ5 routed MoE layer")
    num_experts, max_slots, slot_bytes, band_slots = geometry
    bands = elastic_expert_bands(
        num_experts=num_experts,
        min_slots=int(min_slots),
        max_slots=max_slots,
        band_slots=band_slots,
    )
    if validate_vmm_alignment:
        if (int(min_slots) * slot_bytes) % CUDA_VMM_GRANULARITY_BYTES != 0:
            raise ValueError(
                f"Elastic pinned base bytes ({int(min_slots) * slot_bytes}) must be 2 MiB-aligned"
            )
        for band in bands:
            band_bytes = (band["slot_end"] - band["slot_start"]) * slot_bytes
            if band_bytes % CUDA_VMM_GRANULARITY_BYTES != 0:
                raise ValueError(
                    f"Elastic band {band['band_id']} bytes ({band_bytes}) must be 2 MiB-aligned"
                )
    return {
        "num_experts": num_experts,
        "min_slots": int(min_slots),
        "max_slots": max_slots,
        "w13_bytes_per_slot": slot_bytes,
        "w2_bytes_per_slot": 0,
        "bands": bands,
        "layers": layers,
    }


def register_elastic_expert_buffers(buffers: dict, weights) -> None:
    """Register per-layer single-tensor TFQ5 elastic LRU tensors as named execution buffers."""
    from .tfq5_weights import Tfq5Ep2Tp4RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5RoutedExpertsWeights
    from .weights import MoEFeedForwardWeights

    if getattr(weights, "elastic_min_slots", None) is None:
        return
    mapping = (
        ("vram_w13", "vram_w_packed"),
        ("host_w13", "host_w_packed"),
        ("expert_to_slot", "expert_to_slot"),
        ("slot_to_expert", "slot_to_expert"),
        ("slot_last_used", "slot_stamp"),
        ("active_slots", "active_slots"),
    )
    for layer_index, layer in enumerate(weights.layers):
        ffn = layer.feed_forward
        if not isinstance(ffn, MoEFeedForwardWeights) or not isinstance(
            ffn.experts, (Tfq5RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights)
        ):
            continue
        ex = ffn.experts
        prefix = f"elastic.L{layer_index}"
        for contract_field, attr in mapping:
            tensor = getattr(ex, attr, None)
            if tensor is None:
                raise ValueError(f"Elastic TFQ5 layer {layer_index} missing required buffer {attr!r}")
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
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE, tokens_per_record=1)
        for name, tensor in pool.pages.items()
    ]
    contract = c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        regions=[
            dict(
                kind=p.CONTINUATION_STATE,
                storage=continuation,
                tokens_per_record=1,
                window_tokens=0,
            ),
            *regions,
        ],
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
