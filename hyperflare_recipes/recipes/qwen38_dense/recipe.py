# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU Qwen3.8-27B NVFP4 text and image preparation without host-mapped storage."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.errors import UsageError
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    PackedPrefillParameters,
    mxfp8_packed_bytes,
)

# Image feature slot: 16,384 BF16 vectors at the language-model width 5,120.
VISION_SLOT_BYTES = 16_384 * 5_120 * 2  # 167,772,160
# Float32 patch upload and its interpolation, position, and counter metadata.
VISION_INPUT_BYTES = 101_711_900
# BF16 vision tower weights under `model.visual.*` in the NVFP4 checkpoint.
VISION_TOWER_BYTES = 921_460_192
# Fixed persistent vision storage (weights and upload buffers); per-slot feature
# arenas scale with `VISION_SLOT_BYTES` via `RankCosts.with_image_slots`.
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES

QUOKKA_MODEL_ID = "Maincode/Matilda-Quokka-1-40B"
QUOKKA_REVISION = "8271ff85d023e3b55ec1607200610ff8739aa233"
# Quokka token IDs 0..248076 are real; lm_head is padded to 248,320 rows.
QUOKKA_VALID_VOCABULARY = 248_077
QUOKKA_LEGACY_REVISION = "df615a9095aba94f80a8c88ffacab36b948f9e96"
QUOKKA_ARCHITECTURE = "QuokkaForConditionalGeneration"
QUOKKA_LEGACY_ARCHITECTURE = "QuokkaForCausalLM"
QUOKKA_ARCHITECTURES = (QUOKKA_ARCHITECTURE, QUOKKA_LEGACY_ARCHITECTURE)
# Exact BF16 tensor payload sizes from the pinned model.safetensors.index.json files.
QUOKKA_STORED_BYTES = 79_171_531_744
QUOKKA_LEGACY_STORED_BYTES = 78_250_071_552
QUOKKA_KV_CACHE_DTYPES = ("nvfp4_4o6kv", "fp8_e4m3")
QUOKKA_DEFAULT_KV_CACHE_DTYPE = "nvfp4_4o6kv"
QUOKKA_TRELLIS_COMPUTE_DTYPES = ("bfloat16", "float16")
QUOKKA_DEFAULT_TRELLIS_COMPUTE_DTYPE = "bfloat16"
QUOKKA_VISION_CACHE_DTYPE = "nvfp4_4o6kv"
QUOKKA_HEAD_DIM = 256
QUOKKA_FULL_LAYERS = 24
QUOKKA_LINEAR_LAYERS = 72
QUOKKA_PAGE_TOKENS = 128
# One continuation row for 72 GDN layers (BF16 [10240, 3] convolution and FP32 [48, 128, 128]
# recurrent state), 24 full-attention partial pages (4 * 128 * 4 * 256 NVFP4 4o6kv planes),
# BF16 [5120] last_hidden, and int64 [1] consumed_tokens, each 256-byte aligned.
QUOKKA_STATE_ROW_BYTES = 234_465_536
QUOKKA_IMAGE_STATE_ROW_BYTES = 234_465_792
# 24 full-attention layers * 4 planes * 128 tokens * 4 KV heads * (128 data + 16 scale) bytes.
QUOKKA_PAGE_BYTES = 3_538_944
# Per-token KV bandwidth at TP1: 24 * 2 * 4 * (256/2 + 256/16) = 27,648 bytes/token.
QUOKKA_KV_BYTES_PER_TOKEN = 27_648
QUOKKA_FP8_KV_BYTES_PER_TOKEN = 49_152
# Graph and scratch reserve for 96 dense layers (scaled from 4 GiB for 64 layers).
QUOKKA_GRAPH_BYTES = 6 << 30

_QUOKKA_KV_WIDTHS = (("linear_num_value_heads", 48), ("num_key_value_heads", 4))


def _align256(value: int) -> int:
    return (value + 255) // 256 * 256


def _normalize_kv_cache_dtype(kv_cache_dtype: str) -> str:
    if kv_cache_dtype == "fp8":
        return "fp8_e4m3"
    if kv_cache_dtype not in QUOKKA_KV_CACHE_DTYPES:
        raise ValueError(
            f"unsupported kv_cache_dtype: {kv_cache_dtype!r}; expected one of {QUOKKA_KV_CACHE_DTYPES}"
        )
    return kv_cache_dtype


def quokka_page_bytes(world_size: int = 1, *, kv_cache_dtype: str = QUOKKA_DEFAULT_KV_CACHE_DTYPE) -> int:
    """Total paged KV bytes across the 24 full-attention layers for one rank."""
    if type(world_size) is not int or world_size not in (1, 2, 4):
        raise ValueError(f"Quokka TP requires world_size in (1, 2, 4), got {world_size!r}")
    dtype = _normalize_kv_cache_dtype(kv_cache_dtype)
    kv_heads = 4 // world_size
    if kv_heads <= 0:
        raise ValueError(f"Quokka TP world_size={world_size} exceeds global KV heads")
    if dtype == "fp8_e4m3":
        page_size = QUOKKA_PAGE_TOKENS * kv_heads * QUOKKA_HEAD_DIM
        return QUOKKA_FULL_LAYERS * 2 * page_size
    data = QUOKKA_PAGE_TOKENS * kv_heads * (QUOKKA_HEAD_DIM // 2)
    scales = QUOKKA_PAGE_TOKENS * kv_heads * (QUOKKA_HEAD_DIM // 16)
    return QUOKKA_FULL_LAYERS * 2 * (data + scales)


def quokka_kv_bytes_per_token(world_size: int = 1, *, kv_cache_dtype: str = QUOKKA_DEFAULT_KV_CACHE_DTYPE) -> int:
    """KV traffic per generated token for the 24 full-attention layers."""
    if type(world_size) is not int or world_size not in (1, 2, 4):
        raise ValueError(f"Quokka TP requires world_size in (1, 2, 4), got {world_size!r}")
    dtype = _normalize_kv_cache_dtype(kv_cache_dtype)
    kv_heads = 4 // world_size
    per_layer = 2 * kv_heads * QUOKKA_HEAD_DIM
    if dtype == "fp8_e4m3":
        return QUOKKA_FULL_LAYERS * per_layer
    return QUOKKA_FULL_LAYERS * 2 * kv_heads * (QUOKKA_HEAD_DIM // 2 + QUOKKA_HEAD_DIM // 16)


def quokka_state_row_bytes(world_size: int = 1, *, kv_cache_dtype: str = QUOKKA_DEFAULT_KV_CACHE_DTYPE,
                           rotary_offset: bool = False, mtp: bool = False,
                           verification_width: int = 8) -> int:
    """Exact 256-byte-aligned continuation row bytes for one Quokka rank."""
    if type(world_size) is not int or world_size not in (1, 2, 4):
        raise ValueError(f"Quokka TP requires world_size in (1, 2, 4), got {world_size!r}")
    if type(rotary_offset) is not bool:
        raise ValueError("rotary_offset must be boolean")
    if type(mtp) is not bool:
        raise ValueError("mtp must be boolean")
    if type(verification_width) is not int or not 1 <= verification_width <= 16:
        raise ValueError("verification_width must be an integer in [1, 16]")
    dtype = _normalize_kv_cache_dtype(kv_cache_dtype)
    linear_value_heads = 48 // world_size
    kv_heads = 4 // world_size
    conv_dim = 10_240 // world_size
    conv_cols = 2 + verification_width if mtp else 3
    linear = QUOKKA_LINEAR_LAYERS * (
        _align256(conv_dim * conv_cols * 2)
        + _align256(linear_value_heads * 128 * 128 * 4)
    )
    if dtype == "fp8_e4m3":
        partial = QUOKKA_FULL_LAYERS * 2 * _align256(
            QUOKKA_PAGE_TOKENS * kv_heads * QUOKKA_HEAD_DIM
        )
    else:
        partial = QUOKKA_FULL_LAYERS * (
            2 * _align256(QUOKKA_PAGE_TOKENS * kv_heads * (QUOKKA_HEAD_DIM // 2))
            + 2 * _align256(QUOKKA_PAGE_TOKENS * kv_heads * (QUOKKA_HEAD_DIM // 16))
        )
    draft_context = (
        5 * 2 * _align256(2048 * (8 // world_size) * 128)
        if mtp
        else 0
    )
    tail = _align256(5_120 * 2) + _align256(8)
    if rotary_offset:
        tail += _align256(8)
    return linear + partial + draft_context + tail


def quokka_dflash2_weight_bytes(world_size: int = 1, *, online_mxfp8: bool = False) -> int:
    """Exact per-rank resident VRAM bytes for Quokka DFlash2 draft weights (TP1/2/4)."""
    if type(world_size) is not int or world_size not in (1, 2, 4):
        raise ValueError(f"Quokka TP requires world_size in (1, 2, 4), got {world_size!r}")
    h, inter, vocab, layers, taps = 5_120, 17_408, 248_320, 5, 5
    q, kv, head_dim, sel_rank, conv_k, conv_g = 32 * 128, 8 * 128, 128, 256, 2, 16
    replicated = 2 * (
        h + h
        + sel_rank * h + 2 * vocab * sel_rank
        + layers * (2 * head_dim + 2 * h + 2 * (2 * conv_k * h + 2 * conv_k * (h // conv_g) * h))
    )
    if not online_mxfp8:
        sharded = 2 * (
            (h // world_size) * (h * taps)
            + layers * (
                ((q + 2 * kv) // world_size) * h
                + (2 * kv // world_size) * h
                + h * (q // world_size)
                + (2 * inter // world_size) * h
                + h * (inter // world_size)
            )
        )
        return replicated + sharded
    return replicated + (
        mxfp8_packed_bytes(h // world_size, h * taps)
        + mxfp8_packed_bytes(layers * (2 * kv // world_size), h)
        + layers * (
            mxfp8_packed_bytes((q + 2 * kv) // world_size, h)
            + mxfp8_packed_bytes(h, q // world_size)
            + mxfp8_packed_bytes((2 * inter) // world_size, h)
            + mxfp8_packed_bytes(h, inter // world_size)
        )
    )


def _draft_snapshot_manifest_digest(draft_snapshot: Path) -> str:
    """Cryptographic digest of draft config.json and safetensors headers (no host paths)."""
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    manifest = inspect_indexed_checkpoint(draft_snapshot)
    h = hashlib.sha256()
    config_path = draft_snapshot / "config.json"
    if config_path.is_file():
        h.update(b"config.json\0")
        h.update(config_path.read_bytes())
    for shard in manifest.shards:
        h.update(b"\0shard\0")
        h.update(shard.header_sha256.encode("ascii"))
    return h.hexdigest()


def quokka_vision_tower_bytes(vision_config: dict | None) -> int:
    """BF16 weight bytes of the Quokka/Qwen3.5 vision tower."""
    if not isinstance(vision_config, dict):
        return 0
    h = int(vision_config["hidden_size"])
    inter = int(vision_config["intermediate_size"])
    out = int(vision_config["out_hidden_size"])
    depth = int(vision_config["depth"])
    patch = int(vision_config['patch_size'])
    temporal = int(vision_config['temporal_patch_size'])
    channels = int(vision_config['in_channels'])
    positions = int(vision_config['num_position_embeddings'])
    patch_embed = h * channels * temporal * patch * patch + h
    pos_embed = positions * h
    block = (
        4 * h  # norm1/norm2 weight+bias
        + (3 * h * h + 3 * h)  # qkv weight+bias
        + (h * h + h)  # proj weight+bias
        + (inter * h + inter)  # linear_fc1 weight+bias
        + (h * inter + h)  # linear_fc2 weight+bias
    )
    merger = (
        2 * h  # merger norm weight+bias
        + (4 * h) * (4 * h) + 4 * h
        + out * (4 * h) + out
    )
    return 2 * (patch_embed + pos_embed + depth * block + merger)


def quokka_replicated_weight_bytes(text: dict, *, vision_config: dict | None = None) -> dict[str, int]:
    """Replicated BF16/FP32 weight bytes per Quokka rank (embedding, relay, norms, GDN small tensors, ViT)."""
    h = int(text["hidden_size"])
    vocab = int(text["vocab_size"])
    layers = tuple(text["layer_types"])
    full_layers = layers.count("full_attention")
    linear_layers = layers.count("linear_attention")
    depth = int(text.get("head_dim", QUOKKA_HEAD_DIM))
    lin_k = int(text["linear_num_key_heads"])
    lin_v = int(text["linear_num_value_heads"])
    lkd = int(text["linear_key_head_dim"])
    lvd = int(text["linear_value_head_dim"])
    kernel = int(text["linear_conv_kernel_dim"])
    embed = vocab * h * 2
    relay = h * h * 4 + h * 4
    norms = h * 2 + len(layers) * 2 * h * 2 + full_layers * 2 * depth * 2
    conv_dim = 2 * lin_k * lkd + lin_v * lvd
    per_linear = (
        2 * lin_v * h * 2  # in_proj_a/in_proj_b (batch rows)
        + conv_dim * kernel * 2  # conv1d weight
        + lvd * 2  # GDN norm weight
        + lin_v * 4 * 2  # A_log and dt_bias in FP32
    )
    text_replicated = embed + relay + norms + linear_layers * per_linear
    vision = quokka_vision_tower_bytes(vision_config)
    return {
        "embedding_bytes": embed,
        "relay_bytes": relay,
        "norm_bytes": norms,
        "gdn_small_bytes": linear_layers * per_linear,
        "text_replicated_bytes": text_replicated,
        "vision_tower_bytes": vision,
        "replicated_bytes": text_replicated + vision,
    }


def quokka_weight_accounting(total_device_bytes: int, world_size: int, *, text: dict,
                             vision_config: dict | None = None, is_exl3: bool = True,
                             head_quantization: str = "mxfp8", expansion_bytes: int = 0) -> dict[str, int]:
    """Per-rank resident weight accounting for single-copy EXL3 Quokka."""
    if type(world_size) is not int or world_size not in (1, 2, 4):
        raise ValueError(f"Quokka TP requires world_size in (1, 2, 4), got {world_size!r}")
    if type(total_device_bytes) is not int or total_device_bytes <= 0:
        raise ValueError("total_device_bytes must be a positive integer")
    h = int(text["hidden_size"])
    vocab = int(text["vocab_size"])
    if vocab % world_size or (vocab // world_size) % 64:
        raise ValueError(f"vocabulary {vocab} cannot be sharded across {world_size} ranks at 64-row alignment")
    replicated = quokka_replicated_weight_bytes(text, vision_config=vision_config)
    if head_quantization == "mxfp8":
        local_head = mxfp8_packed_bytes(vocab // world_size, h)
    elif head_quantization == "bfloat16":
        local_head = vocab // world_size * h * 2
    else:
        raise ValueError(f"unsupported Quokka lm_head quantization: {head_quantization!r}")
    head_full_bf16 = vocab * h * 2
    total = total_device_bytes + int(expansion_bytes)
    remaining = total - replicated["replicated_bytes"] - head_full_bf16
    if is_exl3:
        if remaining < 0:
            raise ValueError("checkpoint bandwidth is smaller than its replicated Quokka tensors")
        exl3_shard = math.ceil(remaining / world_size)
        total_rank = exl3_shard + replicated["replicated_bytes"] + local_head
    else:
        # BF16 checkpoints keep the same replicated text/ViT tensors; only the
        # head is sharded, while the dense projections scale by the model total.
        projection_shard = math.ceil(max(0, remaining) / world_size)
        total_rank = projection_shard + replicated["replicated_bytes"] + local_head
    return {
        **replicated,
        "head_full_bf16_bytes": head_full_bf16,
        "lm_head_local_bytes": local_head,
        "exl3_shard_bytes": exl3_shard if is_exl3 else math.ceil(max(0, remaining) / world_size),
        "total_bytes": total_rank,
    }


def _quokka_default_text() -> dict:
    return {
        "hidden_size": 5_120, "vocab_size": 248_320, "intermediate_size": 17_408,
        "num_hidden_layers": 96, "num_attention_heads": 24, "num_key_value_heads": 4,
        "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 48,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention"] * 72 + ["full_attention"] * 24,
    }


def _quokka_default_vision() -> dict:
    return {
        "model_type": "quokka_image_tower", "depth": 27, "hidden_size": 1152,
        "hidden_act": "gelu_pytorch_tanh", "intermediate_size": 4304, "num_heads": 16,
        "in_channels": 3, "patch_size": 16, "spatial_merge_size": 2,
        "temporal_patch_size": 2, "out_hidden_size": 5120,
        "num_position_embeddings": 2304,
    }


def quokka_checkpoint_metadata(checkpoint) -> tuple[bool, dict, dict | None]:
    """Resolve EXL3/vision metadata from a local snapshot, falling back to declaration fields."""
    text, vision_config = _quokka_default_text(), _quokka_default_vision()
    is_exl3 = checkpoint.architecture == QUOKKA_ARCHITECTURE
    path = Path(checkpoint.repository)
    if path.is_dir() and (path / "config.json").is_file():
        try:
            raw = json.loads((path / "config.json").read_text())
        except (OSError, ValueError):
            raw = None
        if isinstance(raw, dict):
            quant = raw.get("quantization_config")
            is_exl3 = isinstance(quant, dict) and quant.get("quant_method") == "exl3"
            if not is_exl3:
                index = path / "model.safetensors.index.json"
                try:
                    payload = json.loads(index.read_text())
                    weight_map = payload.get("weight_map", {}) if isinstance(payload, dict) else {}
                    is_exl3 = isinstance(weight_map, dict) and any(
                        isinstance(name, str) and name.endswith(".trellis") for name in weight_map
                    )
                except (OSError, ValueError):
                    is_exl3 = False
            candidate_text = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
            if isinstance(candidate_text, dict) and all(k in candidate_text for k in ("hidden_size", "layer_types")):
                text = candidate_text
            raw_vision = raw.get("vision_config")
            vision_config = raw_vision if isinstance(raw_vision, dict) else None
        else:
            vision_config = None
    if vision_config is None:
        if checkpoint.architecture == QUOKKA_ARCHITECTURE:
            vision_config = _quokka_default_vision()
        else:
            # A legacy snapshot with a vision_config still declares the tower; without one it is text-only.
            local = path / "config.json"
            if local.is_file():
                try:
                    raw = json.loads(local.read_text())
                    vision_config = raw.get("vision_config") if isinstance(raw, dict) else None
                except (OSError, ValueError):
                    vision_config = None
    if not is_exl3 and checkpoint.stored_bytes not in (QUOKKA_STORED_BYTES, QUOKKA_LEGACY_STORED_BYTES):
        is_exl3 = checkpoint.architecture == QUOKKA_ARCHITECTURE
    return is_exl3, text, vision_config


def _mxfp8_saved_bytes(rows: int, cols: int) -> int:
    if rows <= 0 or cols <= 0 or cols % 128 != 0:
        raise ValueError("online MXFP8 byte estimate requires positive 128-aligned input width")
    bf16_bytes = rows * cols * 2
    padded_rows = (rows + 127) // 128 * 128
    mxfp8_bytes = rows * cols + (rows + padded_rows) * (cols // 32)
    return bf16_bytes - mxfp8_bytes


# Resident weight reduction across all 96 decoder layers when --online-mxfp8 converts eligible
# BF16 linear projections (embeddings, lm_head, norms, conv1d, A_log, dt_bias, and FP32 relay stay unchanged).
QUOKKA_ONLINE_MXFP8_SAVED_BYTES = (
    72 * (
        _mxfp8_saved_bytes(10_240, 5_120)
        + _mxfp8_saved_bytes(6_144, 5_120)
        + _mxfp8_saved_bytes(96, 5_120)
        + _mxfp8_saved_bytes(5_120, 6_144)
    )
    + 24 * (
        _mxfp8_saved_bytes(14_336, 5_120)
        + _mxfp8_saved_bytes(5_120, 6_144)
    )
    + 96 * (
        _mxfp8_saved_bytes(34_816, 5_120)
        + _mxfp8_saved_bytes(5_120, 17_408)
    )
)


@dataclass(frozen=True)
class Qwen38DenseParameters(RecipeParameters):
    """Preparation parameters for Qwen3.8-27B dense."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("mxfp8", "nvfp4"),
    )
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.mixed_prefill is not None and self.mixed_prefill.enabled and self.speculation is not None:
            raise UsageError(
                "--mixed-prefill on qwen38_dense requires --no-speculation;"
                " DFlash2 requires separate prefill and verification graphs"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        head = self.draft_quantization.draft_head_quantization
        if head is None or self.speculation is None:
            return weights_bytes

        from .draft_config import PROFILE

        rows, cols = PROFILE["vocab_size"], PROFILE["hidden_size"]
        if head == "mxfp8":
            return weights_bytes + mxfp8_packed_bytes(rows, cols)
        # NVFP4 keeps packed values, one E4M3 scale per 16 values and one FP32 gain.
        return weights_bytes + rows * (cols // 2 + cols // 16) + 4


@dataclass(frozen=True)
class QuokkaParameters(RecipeParameters):
    """Preparation parameters for Vision-ON EXL3 Matilda Quokka 1 40B."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    kv_cache_dtype: str = param(
        QUOKKA_DEFAULT_KV_CACHE_DTYPE,
        flag="--kv-cache-dtype",
        choices=QUOKKA_KV_CACHE_DTYPES,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label=QUOKKA_DEFAULT_KV_CACHE_DTYPE,
        help="paged KV cache precision for Quokka full-attention layers; nvfp4_4o6kv halves the block-16 value width at D=256",
        status_label=lambda value: f"KV {value}" if value != QUOKKA_DEFAULT_KV_CACHE_DTYPE else None,
    )
    trellis_compute_dtype: str = param(
        QUOKKA_DEFAULT_TRELLIS_COMPUTE_DTYPE,
        flag="--trellis-compute-dtype",
        choices=QUOKKA_TRELLIS_COMPUTE_DTYPES,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label=QUOKKA_DEFAULT_TRELLIS_COMPUTE_DTYPE,
        help="internal MMA/Hadamard compute dtype for EXL3 Trellis projections (bfloat16 or float16)",
        status_label=lambda value: f"Trellis {value}" if value != QUOKKA_DEFAULT_TRELLIS_COMPUTE_DTYPE else None,
    )
    trellis_fused_siblings: bool = param(
        True,
        flag="--trellis-fused-siblings",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="on",
        help="fuse same-bitwidth EXL3 sibling projections (QKV, QKVZ, SwiGLU gate/up) into multi-A GEMMs",
        status_label=lambda value: "unfused Trellis" if not value else None,
    )
    draft_snapshot: str | None = param(
        None,
        flag="--draft-snapshot",
        metavar="PATH",
        value_type=str,
        requires_speculation=True,
        group="speculative decoding",
        scope=ParameterScope.NONE,
        in_dict=False,
        help="local assembled DFlash2 draft snapshot directory for Matilda Quokka",
    )

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        args = super().reproduction_args(context)
        if self.draft_snapshot is not None:
            sanitized = Path(self.draft_snapshot).name or self.draft_snapshot
            out: list[str] = []
            i = 0
            while i < len(args):
                if args[i] == "--draft-snapshot" and i + 1 < len(args):
                    out.extend(["--draft-snapshot", sanitized])
                    i += 2
                else:
                    out.append(args[i])
                    i += 1
            return out
        return args

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, object]]:
        entries = super().manifest_parameters(context)
        if self.speculation is not None and self.draft_snapshot:
            from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

            resolved = Path(self.draft_snapshot).expanduser().resolve()
            if has_draft_checkpoint_files(resolved):
                entries.append((
                    "speculation.draft_headers_sha256",
                    ParameterScope.DRAFT_WEIGHT,
                    _draft_snapshot_manifest_digest(resolved),
                ))
        return entries

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.mixed_prefill is not None and self.mixed_prefill.enabled and self.speculation is not None:
            raise UsageError(
                "--mixed-prefill on quokka requires --no-mtp;"
                " DFlash2 requires separate prefill and verification graphs"
            )
        if self.draft_snapshot is not None and self.speculation is None:
            raise UsageError("--draft-snapshot requires enabled DFlash2 speculation")
        if self.kv_cache_dtype not in QUOKKA_KV_CACHE_DTYPES:
            raise UsageError(
                f"--kv-cache-dtype must be one of {', '.join(QUOKKA_KV_CACHE_DTYPES)}, got {self.kv_cache_dtype!r}"
            )
        if self.trellis_compute_dtype not in QUOKKA_TRELLIS_COMPUTE_DTYPES:
            raise UsageError(
                f"--trellis-compute-dtype must be one of {', '.join(QUOKKA_TRELLIS_COMPUTE_DTYPES)}, got {self.trellis_compute_dtype!r}"
            )
        if type(self.trellis_fused_siblings) is not bool:
            raise UsageError("--trellis-fused-siblings must be a boolean")
        if self.kv_cache_dtype == "nvfp4_4o6kv" and context.gpus:
            if any(getattr(gpu, "capability", None) not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--kv-cache-dtype nvfp4_4o6kv on quokka requires SM120 or SM121 GPUs")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        checkpoint = context.checkpoint
        if checkpoint is None or checkpoint.architecture not in QUOKKA_ARCHITECTURES:
            return weights_bytes
        world_size = context.world_size or 1
        if world_size not in (1, 2, 4):
            return weights_bytes
        is_exl3, text, vision_config = quokka_checkpoint_metadata(checkpoint)
        head_quantization = "mxfp8" if is_exl3 or world_size > 1 else "bfloat16"
        accounting = quokka_weight_accounting(
            checkpoint.device_bytes, world_size, text=text, vision_config=vision_config,
            is_exl3=is_exl3, head_quantization=head_quantization,
            expansion_bytes=getattr(checkpoint, "expansion_bytes", 0) or 0,
        )
        weights_bytes = accounting["total_bytes"]
        if self.vision is not None and self.vision.language_model_only:
            weights_bytes = max(0, weights_bytes - accounting["vision_tower_bytes"])
        if (not is_exl3 and self.online_mxfp8.enabled and world_size == 1):
            weights_bytes = max(0, weights_bytes - QUOKKA_ONLINE_MXFP8_SAVED_BYTES)
        if self.speculation is not None:
            weights_bytes += quokka_dflash2_weight_bytes(
                world_size, online_mxfp8=self.online_mxfp8.enabled,
            )
        return weights_bytes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        dtype = _normalize_kv_cache_dtype(self.kv_cache_dtype)
        mtp = self.speculation is not None
        verif_width = (self.speculation.draft_tokens + 1) if mtp else 8
        world = context.world_size or next(
            (size for size in (1, 2, 4)
             if costs.page_bytes == quokka_page_bytes(size, kv_cache_dtype=QUOKKA_DEFAULT_KV_CACHE_DTYPE)),
            1,
        )
        if dtype != QUOKKA_DEFAULT_KV_CACHE_DTYPE or mtp:
            costs = replace(
                costs,
                state_row_bytes=quokka_state_row_bytes(
                    world, kv_cache_dtype=dtype, mtp=mtp, verification_width=verif_width,
                ),
                image_state_row_bytes=quokka_state_row_bytes(
                    world, kv_cache_dtype=dtype, rotary_offset=True, mtp=mtp, verification_width=verif_width,
                ),
                page_bytes=quokka_page_bytes(world, kv_cache_dtype=dtype),
            )
        return super().adjust_rank_costs(costs, context)


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    parameters = plan.parameters
    is_quokka = isinstance(parameters, QuokkaParameters)
    if not is_quokka and (plan.world_size != 1 or ranks is not None):
        raise ValueError("Qwen dense preparation supports one local GPU")
    if is_quokka and plan.world_size not in (1, 2, 4):
        raise ValueError("Quokka preparation supports tensor parallel world sizes 1, 2, or 4")
    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank
    from ignition.preparation.rank_group import prepare_group

    speculation = plan.speculation
    draft_snapshot = None
    if speculation is not None:
        if is_quokka:
            from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

            raw_draft = getattr(parameters, "draft_snapshot", None)
            if not raw_draft:
                raise UsageError(
                    "Matilda Quokka DFlash2 requires --draft-snapshot PATH pointing to the assembled draft directory"
                )
            draft_snapshot = Path(raw_draft).expanduser().resolve()
            if not has_draft_checkpoint_files(draft_snapshot):
                raise UsageError(
                    f"--draft-snapshot must be a directory containing config.json and model.safetensors: {draft_snapshot}"
                )
        else:
            from huggingface_hub import snapshot_download
            from hyperflare_recipes.components.draft_snapshot import SINGLE_FILE_DRAFT_ALLOW_PATTERNS
            from .draft_config import REPOSITORY, REVISION

            draft_snapshot = Path(snapshot_download(
                REPOSITORY, revision=REVISION, cache_dir=plan.hub_cache,
                allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            ))
    selection = plan.benchmark_selection
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if selection is not None:
        params = kwargs["parameters"]
        vision = (
            replace(params.vision, language_model_only=True, image_concurrency=None)
            if (not is_quokka and params.vision is not None)
            else params.vision
        )
        kwargs["parameters"] = replace(params, max_concurrency=selection.max_batch, vision=vision)
    if is_quokka:
        devices = tuple(range(plan.world_size))
        if plan.world_size > 1 and ranks is not None:
            devices = tuple(0 for _ in range(plan.world_size))
        kwargs["devices"] = devices
        kwargs["hosts"] = None if ranks is None else ranks.hosts
    checkpoint_architecture = getattr(
        getattr(plan, "checkpoint", None), "architecture", None,
    )
    config = PreparationConfig(
        **kwargs,
        benchmark_selection=selection,
        draft_snapshot=draft_snapshot,
        checkpoint_architecture=checkpoint_architecture,
    )
    if is_quokka and plan.world_size > 1:
        return prepare_group(snapshot, config, prepare_rank, progress=progress,
                             core_storage=core_storage, ranks=ranks, checkpoint=plan.checkpoint)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="qwen38_dense",
    served_model_name="Qwen3.8-27B",
    prepare=prepare,
    usage=usage,
    # Thinking defaults; bounds span thinking/instruct presets: https://huggingface.co/Qwen/Qwen3.8-27B#best-practices.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20, min_p=0.,
        presence_penalty=0., repetition_penalty=1., frequency_penalty=0.,
        ranges={"temperature": SamplingRange(.7, 1.), "top_p": SamplingRange(.8, .95),
                "presence_penalty": SamplingRange(0., 2.)},
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3.8-27b", repository="nvidia/Qwen3.8-27B-NVFP4",
            revision="482ca0f3832238542f8f5295dde86b5f22711d80", architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=21_921_428_072, device_bytes=24_104_235_656, draft_bytes=3_953_666_560,
            expansion_bytes=307_871_744,
        ),
        Checkpoint(
            alias="qwen3.8-27b-qad", repository="local-inference-lab/Qwen3.8-27B-NVFP4-QAD",
            revision="b9389787cbb5a09fbcf3517bdf673b5a56b16b02", architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=25_578_292_192, device_bytes=27_761_099_776, draft_bytes=3_953_666_560,
            # Target expansion only. DFlash2 shares the BF16 head unless conversion is requested.
            expansion_bytes=307_871_744,
        ),
    ),
    context=262144,
    page_tokens=128,
    parameters=Qwen38DenseParameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=15,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
            method="dflash2",
            supported_methods=("dflash2",),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    speculation_study=True,
    benchmark_language_model_only=True,
    max_images=4,
    image_bytes=32 << 20,
    # Reserve continuation memory for the supported sixteen-token verification capacity.
    # A plan with image slots stores the three-axis rotary offset in a row 256 bytes larger.
    ranks=MappingProxyType({1: RankCosts(
        193_865_984, 4_194_304, 4 << 30,
        vision_bytes=VISION_BYTES, vision_slot_bytes=VISION_SLOT_BYTES,
        image_state_row_bytes=193_866_240,
    )}),
    plain_ranks=MappingProxyType({1: RankCosts(
        158_148_864, 4_194_304, 4 << 30,
        vision_bytes=VISION_BYTES, vision_slot_bytes=VISION_SLOT_BYTES,
        image_state_row_bytes=158_149_120,
    )}),
)


def _quokka_rank_costs(world_size: int, *, kv_cache_dtype: str = QUOKKA_DEFAULT_KV_CACHE_DTYPE,
                       mtp: bool = False, verification_width: int = 8) -> RankCosts:
    return RankCosts(
        quokka_state_row_bytes(
            world_size, kv_cache_dtype=kv_cache_dtype, mtp=mtp, verification_width=verification_width,
        ),
        quokka_page_bytes(world_size, kv_cache_dtype=kv_cache_dtype),
        QUOKKA_GRAPH_BYTES,
        vision_bytes=VISION_INPUT_BYTES,
        vision_slot_bytes=VISION_SLOT_BYTES,
        image_state_row_bytes=quokka_state_row_bytes(
            world_size, kv_cache_dtype=kv_cache_dtype, rotary_offset=True, mtp=mtp, verification_width=verification_width,
        ),
    )


_QUOKKA_VISION_CHECKPOINT = Checkpoint(
    alias="matilda-quokka-1",
    repository=QUOKKA_MODEL_ID,
    revision=QUOKKA_REVISION,
    architecture=QUOKKA_ARCHITECTURE,
    stored_bytes=QUOKKA_STORED_BYTES,
    device_bytes=QUOKKA_STORED_BYTES,
)
_QUOKKA_LEGACY_CHECKPOINT = replace(
    _QUOKKA_VISION_CHECKPOINT,
    revision=QUOKKA_LEGACY_REVISION,
    architecture=QUOKKA_LEGACY_ARCHITECTURE,
    stored_bytes=QUOKKA_LEGACY_STORED_BYTES,
    device_bytes=QUOKKA_LEGACY_STORED_BYTES,
)

QUOKKA_RECIPE = Recipe(
    name="quokka",
    served_model_name="Matilda-Quokka-1",
    prepare=prepare,
    usage=usage,
    # Maincode recommends these defaults for both modes in Matilda-Quokka-1-40B README.md, lines 370–372.
    # Request bounds also allow greedy decoding with top_k=1 and full-vocabulary sampling with top_k=-1.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20, min_p=0.,
        repetition_penalty=1., presence_penalty=0., frequency_penalty=0.,
        ranges={"temperature": SamplingRange(.6, 1.), "top_p": SamplingRange(.95, 1.),
                "top_k": SamplingRange(-1, QUOKKA_VALID_VOCABULARY)},
    ),
    checkpoints=(_QUOKKA_VISION_CHECKPOINT, _QUOKKA_LEGACY_CHECKPOINT),
    context=262_144,
    page_tokens=128,
    parameters=QuokkaParameters(
        max_concurrency=16,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
            method="dflash2",
            supported_methods=("dflash2",),
        ),
        vision=VisionParameters(separable_encoder=True, language_model_only=False),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1, 2, 4),
    speculation_study=True,
    benchmark_language_model_only=False,
    max_images=4,
    image_bytes=32 << 20,
    ranks=MappingProxyType({world: _quokka_rank_costs(world, mtp=True) for world in (1, 2, 4)}),
    plain_ranks=MappingProxyType({world: _quokka_rank_costs(world, mtp=False) for world in (1, 2, 4)}),
)
