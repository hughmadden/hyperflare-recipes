# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural checkpoint configuration for the Qwen3.5 dense architecture."""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

import torch

from ignition.preparation.quantization import quantized_layers

from .recipe import (
    QUOKKA_ARCHITECTURE,
    QUOKKA_ARCHITECTURES,
    QUOKKA_LEGACY_ARCHITECTURE,
    QUOKKA_VALID_VOCABULARY,
)

MODEL_ID = "nvidia/Qwen3.8-27B-NVFP4"
REVISION = "482ca0f3832238542f8f5295dde86b5f22711d80"
TEXT_PREFIX = "model.language_model"
QWEN38_DENSE_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
QUOKKA_TEXT_PREFIX = "model"
PAGE_TOKENS = 128


DEFAULT_SECTIONS = (11, 11, 10)
QUOKKA_IMAGE_TOWER_TYPE = "quokka_image_tower"
QWEN_VISION_TYPE = "qwen3_5_vision"
QUOKKA_IMAGE_TOKEN_ID = 248056
QUOKKA_VIDEO_TOKEN_ID = 248057
QUOKKA_VISION_START_TOKEN_ID = 248053
QUOKKA_VISION_END_TOKEN_ID = 248054


def rotary_sections(rotary):
    """Declared position sections, defaulting to the reference's split."""
    sections = rotary.get("mrope_section", DEFAULT_SECTIONS)
    if not isinstance(sections, (list, tuple)):
        raise ValueError("Qwen dense rotary geometry requires three position sections")
    sections = tuple(sections)
    if len(sections) != 3 or any(type(size) is not int or size <= 0 for size in sections):
        raise ValueError("Qwen dense rotary geometry requires three position sections")
    return sections


def rotary_axes(rotary, pairs):
    """Axis index for each rotary frequency pair of a three-axis checkpoint.

    The reference assigns every pair to the temporal axis, then overwrites the
    height and width sections in three-pair strides. Section sizes count pairs,
    and the interleaved layout places each section's pairs at the same offsets.
    """
    sections = rotary_sections(rotary)
    if sum(sections) != pairs:
        raise ValueError("Qwen dense rotary sections must cover every frequency pair")
    axes = torch.zeros(pairs, dtype=torch.int64)
    for axis, size in enumerate(sections):
        axes[axis:size * 3:3] = axis
    return axes


def _index_has_trellis_weights(snapshot: Path) -> bool:
    index = snapshot / "model.safetensors.index.json"
    try:
        raw = json.loads(index.read_text())
    except (OSError, ValueError):
        return False
    weight_map = raw.get("weight_map", {}) if isinstance(raw, dict) else {}
    return isinstance(weight_map, dict) and any(
        isinstance(name, str) and name.endswith(".trellis") for name in weight_map
    )


def _validate_quokka_vision(vision_config: dict, hidden: int) -> None:
    if not isinstance(vision_config, dict):
        raise ValueError("Matilda Quokka vision configuration must be a JSON object")
    model_type = vision_config.get("model_type")
    if model_type not in (QUOKKA_IMAGE_TOWER_TYPE, QWEN_VISION_TYPE):
        raise ValueError(
            "Matilda Quokka vision configuration requires quokka_image_tower or qwen3_5_vision"
        )
    for name in ("hidden_size", "num_heads", "intermediate_size", "depth",
                 "out_hidden_size", "num_position_embeddings"):
        if type(vision_config.get(name)) is not int or vision_config[name] <= 0:
            raise ValueError(f"Matilda Quokka vision requires a positive {name}")
    if vision_config["num_position_embeddings"] != 2304:
        raise ValueError("Matilda Quokka vision requires 2,304 learned position embeddings")
    for name, expected in (("patch_size", 16), ("temporal_patch_size", 2),
                           ("spatial_merge_size", 2), ("in_channels", 3)):
        if vision_config.get(name, expected) != expected:
            raise ValueError(f"Matilda Quokka vision requires {name}={expected}")
    if vision_config.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise ValueError("Matilda Quokka vision requires gelu_pytorch_tanh")
    if vision_config["depth"] != 27 or vision_config["hidden_size"] != 1152:
        raise ValueError("Matilda Quokka vision requires depth=27 and hidden_size=1152")
    if vision_config["num_heads"] != 16 or vision_config["intermediate_size"] != 4304:
        raise ValueError("Matilda Quokka vision requires num_heads=16 and intermediate_size=4304")
    if vision_config["out_hidden_size"] != hidden:
        raise ValueError("Matilda Quokka vision features must match the language-model width")


@dataclass(frozen=True)
class ModelConfig:
    text: dict
    quantization: dict
    draft: object = None
    vision: dict | None = None
    architecture: str = QWEN38_DENSE_ARCHITECTURE
    text_prefix: str = TEXT_PREFIX
    relay_after_layer: int | None = None
    is_exl3: bool = False
    world_size: int = 1
    trellis_compute_dtype: str = "bfloat16"
    trellis_fused_siblings: bool = True

    @classmethod
    def load(cls, snapshot, *, vision=False, architecture=QWEN38_DENSE_ARCHITECTURE, world_size=1):
        """Load structural configuration; ``vision`` also validates the image declarations.

        Quokka checkpoints accept the Vision-ON ``QuokkaForConditionalGeneration``
        architecture and the legacy text-only ``QuokkaForCausalLM`` architecture.
        Quokka text fields live at the root of ``config.json``; the relay seam and
        interleaved three-axis position sections are always validated. EXL3 is
        detected from ``quantization_config`` or trellis sidecars in the shard
        index.
        """
        snapshot = Path(snapshot)
        raw = json.loads((snapshot / "config.json").read_text())
        if not isinstance(raw, dict):
            raise ValueError("checkpoint config.json must contain a JSON object")
        if architecture not in (QWEN38_DENSE_ARCHITECTURE, *QUOKKA_ARCHITECTURES):
            raise ValueError(f"unsupported dense architecture: {architecture!r}")
        if type(world_size) is not int or world_size not in (1, 2, 4):
            raise ValueError(f"dense tensor parallelism requires world_size in (1, 2, 4), got {world_size!r}")
        is_quokka = architecture in QUOKKA_ARCHITECTURES
        if is_quokka:
            if raw.get("architectures") != [architecture]:
                raise ValueError(f"Matilda Quokka preparation requires {architecture}")
            if raw.get("text_config") is not None:
                raise ValueError("Matilda Quokka expects text configuration at the root of config.json")
            vision_config = raw.get("vision_config")
            if vision and architecture == QUOKKA_LEGACY_ARCHITECTURE and not isinstance(vision_config, dict):
                raise ValueError("legacy QuokkaForCausalLM checkpoints have no vision tower")
            if vision and not isinstance(vision_config, dict):
                raise ValueError("Matilda Quokka vision configuration requires vision_config")
            text = raw
            text_prefix = QUOKKA_TEXT_PREFIX
            expected_model_type = "quokka"
            label = "Matilda Quokka"
        else:
            if raw.get("architectures") != [QWEN38_DENSE_ARCHITECTURE]:
                raise ValueError("Qwen dense preparation requires Qwen3_5ForConditionalGeneration")
            text = raw.get("text_config", {})
            if not isinstance(text, dict):
                raise ValueError("Qwen dense text_config must be a JSON object")
            text_prefix = TEXT_PREFIX
            expected_model_type = "qwen3_5_text"
            label = "Qwen dense"
        required = {"model_type": expected_model_type, "hidden_act": "silu", "attention_bias": False,
                    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                    "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                    "linear_value_head_dim": 128, "head_dim": 256, "tie_word_embeddings": False}
        for name, expected in required.items():
            value = text.get(name)
            if value != expected or (type(expected) in (bool, int) and type(value) is not type(expected)):
                raise ValueError(f"unsupported {label} {name}: {value!r}")
        for name in ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "linear_num_key_heads",
                     "linear_num_value_heads", "max_position_embeddings"):
            if type(text.get(name)) is not int or text[name] <= 0:
                raise ValueError(f"{label} requires a positive {name}")
        layers = text.get("layer_types", ())
        if (not isinstance(layers, (list, tuple))
                or len(layers) != text["num_hidden_layers"]
                or any(kind not in ("linear_attention", "full_attention") for kind in layers)):
            raise ValueError(f"{label} layer types must describe every attention layer")
        if (text["num_attention_heads"] % text["num_key_value_heads"]
                or text["linear_num_value_heads"] % text["linear_num_key_heads"]):
            raise ValueError("Qwen query and value head counts must divide their key head counts")
        rope = text.get("rope_parameters", {})
        if not isinstance(rope, dict) or rope.get("rope_type") != "default" or rope.get("partial_rotary_factor") != .25:
            raise ValueError(f"{label} preparation requires default partial rotary embeddings")
        rope_theta = rope.get("rope_theta", 0)
        rms_norm_eps = text.get("rms_norm_eps", 0)
        if (type(rope_theta) not in (int, float) or type(rms_norm_eps) not in (int, float)
                or not math.isfinite(rope_theta) or not math.isfinite(rms_norm_eps)
                or not 0 < float(rope_theta) or not 0 < float(rms_norm_eps)):
            raise ValueError("Qwen rotary frequency base and normalization epsilon must be positive")
        relay_after_layer = None
        if is_quokka:
            if text.get("attn_output_gate", True) is not True:
                raise ValueError("Matilda Quokka requires attn_output_gate=true")
            if text.get("output_gate_type", "swish") != "swish":
                raise ValueError(f"unsupported Matilda Quokka output_gate_type: {text.get('output_gate_type')!r}")
            if text.get("mamba_ssm_dtype", "float32") != "float32":
                raise ValueError("Matilda Quokka requires mamba_ssm_dtype='float32'")
            if text.get("dtype", "bfloat16") != "bfloat16":
                raise ValueError(f"unsupported Matilda Quokka dtype: {text.get('dtype')!r}")
            mtp_layers = text.get("mtp_num_hidden_layers", 0)
            if type(mtp_layers) is not int or mtp_layers != 0:
                raise ValueError("Matilda Quokka does not support MTP hidden layers")
            relay_after_layer = text.get("relay_after_layer")
            if type(relay_after_layer) is not int or not 0 <= relay_after_layer < text["num_hidden_layers"]:
                raise ValueError("Matilda Quokka requires an integer relay_after_layer within [0, num_hidden_layers)")
            eos = text.get("eos_token_id")
            eos_values = [eos] if type(eos) is int else (eos if isinstance(eos, list) else [])
            if (not eos_values or any(type(v) is not int or not 0 <= v < text["vocab_size"] for v in eos_values)):
                raise ValueError("Matilda Quokka requires valid eos_token_id values within vocab_size")
            if rope.get("mrope_interleaved") is not True:
                raise ValueError("Matilda Quokka requires interleaved three-axis position sections")
            if rotary_sections(rope) != DEFAULT_SECTIONS:
                raise ValueError("Matilda Quokka requires mrope_section=[11,11,10]")
            rotary_axes(rope, int(text["head_dim"] * rope["partial_rotary_factor"]) // 2)
            for name, expected in (
                ("image_token_id", QUOKKA_IMAGE_TOKEN_ID),
                ("video_token_id", QUOKKA_VIDEO_TOKEN_ID),
                ("vision_start_token_id", QUOKKA_VISION_START_TOKEN_ID),
                ("vision_end_token_id", QUOKKA_VISION_END_TOKEN_ID),
            ):
                if text.get(name) != expected:
                    raise ValueError(f"Matilda Quokka requires {name}={expected}")
            if vision_config is not None:
                _validate_quokka_vision(vision_config, text["hidden_size"])
            quant_raw = raw.get("quantization_config")
            quant_method = quant_raw.get("quant_method") if isinstance(quant_raw, dict) else None
            is_exl3 = quant_method == "exl3" or _index_has_trellis_weights(snapshot)
            if quant_method in (None, "exl3"):
                quantization = {}
            else:
                quantization = dict(quantized_layers(raw))
            config = cls(text, quantization, architecture=architecture,
                         text_prefix=text_prefix, relay_after_layer=relay_after_layer,
                         is_exl3=is_exl3, world_size=world_size)
            if vision_config is not None and (vision or architecture == QUOKKA_ARCHITECTURE):
                config = replace(config, vision=vision_config)
            return config
        vision_config = raw.get("vision_config")
        if vision:
            if rope.get("mrope_interleaved", True) is not True:
                raise ValueError("Qwen dense preparation implements interleaved position sections only")
            rotary_axes(rope, int(text["head_dim"] * rope["partial_rotary_factor"]) // 2)
            if not isinstance(vision_config, dict) or vision_config.get("model_type") != QWEN_VISION_TYPE:
                raise ValueError("Qwen dense vision configuration requires the qwen3_5_vision family")
            for name in ("hidden_size", "num_heads", "intermediate_size", "depth",
                         "out_hidden_size", "num_position_embeddings"):
                if type(vision_config.get(name)) is not int or vision_config[name] <= 0:
                    raise ValueError(f"Qwen dense vision requires a positive {name}")
            if vision_config["num_position_embeddings"] != 2304:
                raise ValueError("Qwen dense vision requires 2,304 learned position embeddings")
            for name, expected in (("patch_size", 16), ("temporal_patch_size", 2),
                                   ("spatial_merge_size", 2), ("in_channels", 3)):
                if vision_config.get(name, expected) != expected:
                    raise ValueError(f"Qwen dense vision requires {name}={expected}")
            if vision_config["out_hidden_size"] != text["hidden_size"]:
                raise ValueError("Qwen dense vision features must match the language-model width")
        quant_raw = raw.get("quantization_config")
        quant_method = quant_raw.get("quant_method") if isinstance(quant_raw, dict) else None
        is_exl3 = quant_method == "exl3" or _index_has_trellis_weights(snapshot)
        if is_exl3:
            if quant_method not in (None, "exl3"):
                raise ValueError(f"unsupported dense EXL3 quantization configuration: {quant_method!r}")
            quantization = {}
        else:
            quantization = dict(quantized_layers(raw))
        return cls(text, quantization, vision=vision_config if vision else None,
                   is_exl3=is_exl3, world_size=world_size)

    def for_rank(self, rank_or_world: int, world_size: int | None = None) -> "ModelConfig":
        """Return the rank-local structural configuration for tensor parallelism."""
        if world_size is None:
            rank, world_size = 0, rank_or_world
        else:
            rank = rank_or_world
        if type(rank) is not int or type(world_size) is not int or world_size not in (1, 2, 4) or not 0 <= rank < world_size:
            raise ValueError("tensor-parallel rank must be in [0, world_size) with world_size in (1, 2, 4)")
        if self.is_quokka and self.text_prefix == QUOKKA_TEXT_PREFIX:
            fields = ("num_attention_heads", "num_key_value_heads", "linear_num_key_heads",
                      "linear_num_value_heads", "intermediate_size")
            local = dict(self.text)
            for name in fields:
                value = self.text.get(name)
                if type(value) is not int or value % world_size:
                    raise ValueError(f"Matilda Quokka {name}={value!r} is not divisible by tensor parallel world_size={world_size}")
                local[name] = value // world_size
            return replace(self, text=local, world_size=world_size)
        if world_size != 1:
            raise ValueError("Qwen dense tensor parallelism requires Quokka checkpoints")
        return replace(self, world_size=1)

    @property
    def is_quokka(self) -> bool:
        return self.architecture in QUOKKA_ARCHITECTURES or self.text_prefix == QUOKKA_TEXT_PREFIX

    @property
    def local_vocabulary(self) -> int:
        if self.vocabulary % self.world_size:
            raise ValueError("vocabulary must be divisible by tensor parallel world_size")
        return self.vocabulary // self.world_size

    @property
    def layers(self):
        return tuple(self.text["layer_types"])

    @property
    def hidden(self):
        return self.text["hidden_size"]

    @property
    def vocabulary(self):
        return self.text["vocab_size"]

    @property
    def valid_vocabulary(self) -> int:
        """Token IDs that the model may emit; Quokka pads lm_head beyond its tokenizer."""
        if self.is_quokka:
            return min(self.vocabulary, QUOKKA_VALID_VOCABULARY)
        return self.vocabulary

    @property
    def pack_gdn_inputs(self):
        from ignition.preparation.quantization import linear_format

        names = tuple(f"{self.text_prefix}.layers.{index}.linear_attn.in_proj_{part}"
                      for index, kind in enumerate(self.layers) if kind == "linear_attention"
                      for part in ("qkv", "z", "b", "a"))
        return bool(names) and all(name in self.quantization
                                   and linear_format(self.quantization, name) == "mxfp8"
                                   for name in names)
