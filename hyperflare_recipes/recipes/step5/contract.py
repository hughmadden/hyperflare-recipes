# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ChatML frontend, image crops, paged GQA and compressed region summaries."""

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import PAGE_TOKENS
from .vision import FEATURES, PATCH_CAPACITIES
from .weights import CUDA_VMM_GRANULARITY_BYTES, ELASTIC_BAND_QUANTUM, normalize_elastic_min_slots

ELASTIC_LAYER_BUFFER_FIELDS = (
    "vram_w13",
    "vram_w2",
    "host_w13",
    "host_w2",
    "all_w13_gscale",
    "all_w2_gscale",
    "vram_w13_gscale",
    "vram_w2_gscale",
    "expert_to_slot",
    "slot_to_expert",
    "slot_last_used",
    "active_slots",
)

FRONTEND = c.frontend(tools=p.QWEN_CODER, terminal_markers=["<tool_call>"],
    assistant_marker="<|im_start|>assistant\n", message_end_markers=["<|im_end|>"],
    prefix_boundary=c.prefix_boundary(["system", "developer"], append_role="user", minimum_messages=0,
        required_start="<|im_start|>system\n", required_marker="<|im_end|>"),
    image_tokens={"feature_token": 128001, "span": None},
    image_preparation=p.STEP_IMAGE_PREPARATION, image_layout=p.STEP_IMAGE_LAYOUT)
FRONTEND["tools"]["wrapping_newlines"] = 1


def elastic_expert_bands(
    num_experts: int = 352,
    min_slots: int = 176,
    band_slots: int = 16,
) -> list[dict[str, int]]:
    """Return 2 MiB-aligned elastic expert bands in shrink yield order (highest ``band_id`` first).

    Partitions ``[min_slots, num_experts)`` from the top downward into ``band_slots``-expert
    bands (default ``16`` -> 11 uniform 16-expert bands for ``[176, 352)``) plus a remainder
    floor band when ``(num_experts - min_slots) % band_slots != 0``.
    """
    if type(num_experts) is not int or num_experts <= 0:
        raise ValueError(f"Step-5 num_experts must be a positive integer, got {num_experts!r}")
    if (
        type(band_slots) is not int
        or band_slots <= 0
        or band_slots % ELASTIC_BAND_QUANTUM != 0
    ):
        raise ValueError(
            f"Step-5 band_slots must be a positive multiple of {ELASTIC_BAND_QUANTUM}, got {band_slots!r}"
        )
    resolved_min = normalize_elastic_min_slots(min_slots, num_experts=num_experts)
    if resolved_min is None:
        raise ValueError("Step-5 elastic_min_slots must be an integer for elastic_expert_bands")
    raw_bands: list[tuple[int, int]] = []
    top = num_experts
    while top - resolved_min >= band_slots:
        raw_bands.append((top - band_slots, top))
        top -= band_slots
    if top > resolved_min:
        raw_bands.append((resolved_min, top))
    count = len(raw_bands)
    return [
        {"band_id": count - 1 - index, "slot_start": start, "slot_end": end}
        for index, (start, end) in enumerate(raw_bands)
    ]


def elastic_expert_cache_contract(weights, *, validate_vmm_alignment: bool = True) -> dict | None:
    """Build the ``elastic_expert_cache`` section of ``model_contract`` when elastic LRU is active."""
    from hyperflare_recipes.components.moe import CachedRoutedExpertWeights

    min_slots = getattr(weights, "elastic_min_slots", None)
    if min_slots is None:
        return None
    layers: list[int] = []
    geometry: tuple[int, int, int, int] | None = None
    for layer_index, layer in enumerate(weights.layers):
        if not isinstance(layer.experts, CachedRoutedExpertWeights):
            continue
        state = layer.experts.cache_state
        layer_geometry = (
            int(state.num_experts),
            int(state.num_slots),
            int(state.vram_w13[0].nbytes),
            int(state.vram_w2[0].nbytes),
        )
        if geometry is None:
            geometry = layer_geometry
        elif layer_geometry != geometry:
            raise ValueError(
                f"Elastic GPU LRU layer {layer_index} geometry {layer_geometry} disagrees with {geometry}"
            )
        layers.append(layer_index)
    if geometry is None:
        raise ValueError("Elastic GPU LRU requires at least one cached routed MoE layer")
    num_experts, max_slots, w13_bytes_per_slot, w2_bytes_per_slot = geometry
    if max_slots != num_experts:
        raise ValueError(
            f"Elastic GPU LRU requires max_slots == num_experts ({num_experts}), got {max_slots}"
        )
    bands = elastic_expert_bands(num_experts=num_experts, min_slots=min_slots)
    if validate_vmm_alignment:
        for label, slot_bytes in (("w13", w13_bytes_per_slot), ("w2", w2_bytes_per_slot)):
            if (min_slots * slot_bytes) % CUDA_VMM_GRANULARITY_BYTES != 0:
                raise ValueError(
                    f"Elastic pinned base {label} bytes ({min_slots * slot_bytes}) must be 2 MiB-aligned"
                )
            for band in bands:
                band_bytes = (band["slot_end"] - band["slot_start"]) * slot_bytes
                if band_bytes % CUDA_VMM_GRANULARITY_BYTES != 0:
                    raise ValueError(
                        f"Elastic band {band['band_id']} {label} bytes ({band_bytes}) must be 2 MiB-aligned"
                    )
    return {
        "num_experts": num_experts,
        "min_slots": int(min_slots),
        "max_slots": max_slots,
        "w13_bytes_per_slot": w13_bytes_per_slot,
        "w2_bytes_per_slot": w2_bytes_per_slot,
        "bands": bands,
        "layers": layers,
    }


def register_elastic_expert_buffers(buffers: dict, weights) -> None:
    """Register per-layer elastic LRU tensors as named per-rank execution buffers."""
    from hyperflare_recipes.components.moe import CachedRoutedExpertWeights

    if getattr(weights, "elastic_min_slots", None) is None:
        return
    for layer_index, layer in enumerate(weights.layers):
        if not isinstance(layer.experts, CachedRoutedExpertWeights):
            continue
        state = layer.experts.cache_state
        prefix = f"elastic.L{layer_index}"
        for field in ELASTIC_LAYER_BUFFER_FIELDS:
            tensor = getattr(state, field, None)
            if tensor is None:
                raise ValueError(f"Elastic GPU LRU layer {layer_index} is missing required buffer {field!r}")
            name = f"{prefix}.{field}"
            if name in buffers:
                raise ValueError(f"Duplicate elastic execution buffer {name!r}")
            buffers[name] = tensor


def prepare(signatures, buffers, pool, *, image_slots=4, vocabulary, mtp, page_tokens=PAGE_TOKENS,
            elastic_expert_cache=None):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    inputs["vision"] = c.vision_inputs({field for s in signatures.values() if s.kind == "vision" for field in s.inputs})
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = {"state": c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset,
                                    nbytes=consumed.nbytes), "lag_tokens": 0} if mtp else None
    regions = [c.history_region(buffers, f"cache.{name}", tensor,
        p.PAGED_KEY_VALUE, tokens_per_record=1) for name, tensor in pool.pages.items()]
    contract = c.model_contract(vocabulary=vocabulary, page_tokens=page_tokens,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=[{"kind": p.CONTINUATION_STATE, "storage": continuation, "tokens_per_record": 1, "window_tokens": 0}, *regions],
        graphs=c.graph_contracts(signatures, inputs, continuation=continuation,
                                 pending=c.state_view("request_pending_token", 8), cursor=cursor),
        vision={"feature_slots": image_slots, "features_per_request": FEATURES, "max_images": 4, "patches_per_feature": 16,
                    "patch_capacities": list(PATCH_CAPACITIES)}, frontend=FRONTEND)
    if elastic_expert_cache is not None:
        contract["elastic_expert_cache"] = elastic_expert_cache
    return contract
