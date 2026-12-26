# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, continuation storage, Selene codec layout, and frontend contract."""

from __future__ import annotations

from hyperflare_recipes.components.steering import bind_steering_contract
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

VOCABULARY = 157184
INPUT_VOCABULARY = 157184
IMAGE_TOKEN_ID = 157157
VIDEO_TOKEN_ID = 156909
VISION_START_TOKEN_ID = 157158
VISION_END_TOKEN_ID = 157159
VIDEO_START_TOKEN_ID = 157160
VIDEO_END_TOKEN_ID = 157161

# Cross-lane wire enum constants (Lane A adds these to runtime_core.proto / pb2).
BAILING_IMAGE_PREPARATION = getattr(p, "BAILING_IMAGE_PREPARATION", 13)
BAILING_IMAGE_LAYOUT = getattr(p, "BAILING_IMAGE_LAYOUT", 12)
THINK_TAGS = getattr(p, "THINK_TAGS", 1)

# 656-byte GLM_NSA sparse MLA record: 512B FP8 NoPE + 16B (4x FP32) block-128 scales + 128B BF16 RoPE.
CSA_LATENT_RECORD_BYTES = 656
CSA_INDEX_RECORD_BYTES = 132

# Vision tower (27L qwen3_moe_vit + linear_proj 4608->4096->4096) — ALWAYS ON.
# Helios resolves ImagePreparationKind::Bailing fixed patch width (1536) automatically.
VISION = dict(
    features_per_request=16384,
    max_images=4,
    patches_per_feature=4,
    patch_capacities=[256, 1024, 4096, 16384],
)

_BASE_REJECTED_TOKENS = [
    VIDEO_TOKEN_ID,
    IMAGE_TOKEN_ID,
    VISION_START_TOKEN_ID,
    VISION_END_TOKEN_ID,
    VIDEO_START_TOKEN_ID,
    VIDEO_END_TOKEN_ID,
]
_VISION_REJECTED_TOKENS = [
    VIDEO_TOKEN_ID,
    VIDEO_START_TOKEN_ID,
    VIDEO_END_TOKEN_ID,
]

FRONTEND = c.frontend(
    tools=p.GLM_ARGUMENT_TAGS,
    reasoning_open="<think>",
    reasoning_close="</think>",
    terminal_markers=["<tool_call>"],
    assistant_marker="<role>ASSISTANT</role>",
    rejected_tokens=_BASE_REJECTED_TOKENS,
    message_end_markers=[
        "<|role_end|>",
        "<role>HUMAN</role>",
        "<role>SYSTEM</role>",
        "<role>OBSERVATION</role>",
    ],
    prefix_boundary=c.prefix_boundary(
        ["system"],
        append_role="user",
        minimum_messages=0,
        required_start="<role>SYSTEM</role>",
        required_marker="<|role_end|>",
    ),
)


def checkpoint_encoding(name: str, dtype, shape) -> c.CodecEncoding:
    """Lossless Selene KV codec encoding for one contiguous Ling-3.3-Flash checkpoint field.

    - CSA sparse-MLA C4 index pages ``(..., 64, 132)`` uint8 -> ``CodecEncoding.INDEX_132`` (8,448 B).
    - CSA sparse-MLA 656B latent pages ``(..., 64, 656)`` uint8 -> ``CodecEncoding.BYTES`` (167,936 B/256-tok page).
    - 576-dim dense-MLA latent pages (e.g. DSpark SWA-2048 BF16/FP8) -> ``CodecEncoding.LATENT_576`` (73,728 B).
    - KDA recurrent states ``(heads, 128, 128)`` float32 -> ``CodecEncoding.FLOAT32_MATRIX_128`` (65,536 B).
    - KDA conv states / index tails / ``last_hidden`` -> ``default_field_encoding`` (``BFLOAT16`` or ``CONVOLUTION_20``).
    """
    dtype_name = str(dtype)
    shape = tuple(shape)
    if dtype_name == "torch.uint8":
        if name.endswith((".index", ".index_page")) and len(shape) >= 2 and shape[-2:] == (64, CSA_INDEX_RECORD_BYTES):
            return c.CodecEncoding.INDEX_132
        if name.endswith((".latent", ".latent_page")) and len(shape) >= 2 and shape[-2:] == (64, CSA_LATENT_RECORD_BYTES):
            return c.CodecEncoding.BYTES
    if (
        (name.endswith((".latent", ".latent_page")) or (name.startswith("draft") and name.endswith(".tail")))
        and len(shape) >= 2
        and shape[-1] == 576
    ):
        if dtype_name in ("torch.bfloat16", "torch.float8_e4m3fn"):
            elem_bytes = 2 if dtype_name == "torch.bfloat16" else 1
            total_bytes = elem_bytes
            for dim in shape:
                total_bytes *= dim
            if total_bytes % c.CodecEncoding.LATENT_576.block_bytes == 0:
                return c.CodecEncoding.LATENT_576
    return c.default_field_encoding(name, dtype, shape)


def mla_history_regions(buffers, layers, *, page_tokens: int, replicated: bool):
    """Register Ling-3.3-Flash paged 656B CSA latent and C4 index regions across the 9 CSA layers."""
    from .mla import MLAState

    if type(replicated) is not bool:
        raise ValueError("MLA history region replicated flag must be a bool")
    cache_regions = []
    for layer, value in enumerate(layers):
        if isinstance(value, MLAState):
            cache_regions.append(
                c.history_region(
                    buffers,
                    f"cache.{layer}.latent",
                    value.cache.view(-1, 4, 64, CSA_LATENT_RECORD_BYTES),
                    p.PAGED_LATENT,
                    tokens_per_record=page_tokens // 256,
                    replicated=replicated,
                )
            )
            cache_regions.append(
                c.history_region(
                    buffers,
                    f"cache.{layer}.index",
                    value.index.cache,
                    p.PAGED_LATENT,
                    tokens_per_record=page_tokens // 64,
                    replicated=replicated,
                )
            )
    return cache_regions


def prepare(
    signatures,
    buffers,
    pool,
    *,
    page_tokens: int,
    draft_lag: int | None = None,
    rows: int = 1,
    embedding_tables=(),
    regions=(),
    image_slots: int = 4,
    steering: bool = False,
    copy_drafting: bool = False,
):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    inputs["vision"] = c.vision_inputs(
        {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
    )
    core_parameters = bind_steering_contract(inputs, enabled=steering)
    if copy_drafting:
        from hyperflare_recipes.components.copy_draft import bind_copy_contract

        bind_copy_contract(inputs, enabled=True)
    vision = None
    frontend = dict(FRONTEND)
    if any(s.kind == "vision" for s in signatures.values()):
        vision = {**VISION, "feature_slots": image_slots}
        frontend = {
            **FRONTEND,
            "rejected_tokens": _VISION_REJECTED_TOKENS,
            "image_preparation": getattr(p, "BAILING_IMAGE_PREPARATION", BAILING_IMAGE_PREPARATION),
            "image_layout": getattr(p, "BAILING_IMAGE_LAYOUT", BAILING_IMAGE_LAYOUT),
            "image_tokens": dict(feature_token=IMAGE_TOKEN_ID, span=None),
            "position_dimensions": 3,
        }
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=draft_lag,
        )
    )
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=cursor,
        rows=rows,
        embedding_tables=embedding_tables,
    )
    return c.model_contract(
        vocabulary=VOCABULARY,
        input_vocabulary=INPUT_VOCABULARY,
        page_tokens=page_tokens,
        page_tables=[
            dict(buffer="page_tables", page_offset=0),
            *([dict(buffer="draft_page_tables", page_offset=1)] if "draft_page_tables" in buffers else []),
        ],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        vision=vision,
        frontend=frontend,
        core_parameters=core_parameters,
    )
