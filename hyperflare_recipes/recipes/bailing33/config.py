# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validated geometry, layer schedule, quantization, and TP sharding for Ling-3.3-Flash."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from hyperflare_recipes.components.parallel import TensorParallelShard

SUPPORTED_WORLD_SIZES: tuple[int, ...] = (1, 2, 4, 8)
SUPPORTED_EXPERT_FORMATS: tuple[str, ...] = ("mxfp4", "nvfp4", "mxfp8", "exl3", "block_fp8")
EXPECTED_CSA_LAYERS: tuple[int, ...] = (7, 15, 23, 31, 39, 47, 55, 63, 71)
EXPECTED_SWIGLU_LIMITS: tuple[int, ...] = tuple(10 if i >= 64 else 0 for i in range(72))
EXPECTED_LAYER_GROUP_SIZE: tuple[int, ...] = tuple(0 if i in EXPECTED_CSA_LAYERS else 1 for i in range(72))


def _require_eq(mapping: dict[str, Any], key: str, expected: Any, *, scope: str) -> None:
    actual = mapping.get(key)
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"unsupported Ling-3.3-Flash {scope}.{key}: expected {expected!r}, got {actual!r}")


def _require_num_eq(mapping: dict[str, Any], key: str, expected: float, *, scope: str) -> None:
    actual = mapping.get(key)
    if isinstance(actual, bool) or not isinstance(actual, (int, float)) or float(actual) != float(expected):
        raise ValueError(f"unsupported Ling-3.3-Flash {scope}.{key}: expected {expected!r}, got {actual!r}")


@dataclass(frozen=True)
class Bailing33Config:
    """Immutable validated configuration for ``inclusionAI/Ling-3.3-flash`` (``bailing_moe_v3_vl``)."""

    raw: dict[str, Any]
    text: dict[str, Any]
    vision: dict[str, Any]
    quantization: dict[str, Any]
    expert_format: str
    draft: Any = None

    @classmethod
    def load(cls, snapshot: str | Path) -> Bailing33Config:
        raw = json.loads((Path(snapshot) / "config.json").read_text())
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Bailing33Config:
        if not isinstance(raw, dict):
            raise ValueError("Ling-3.3-Flash configuration must be a JSON object")
        _require_eq(raw, "model_type", "bailing_moe_v3_vl", scope="config")
        if raw.get("architectures") != ["BailingMoeV3VLForConditionalGeneration"]:
            raise ValueError(
                f"unsupported Ling-3.3-Flash architectures: {raw.get('architectures')!r}"
            )
        if raw.get("tie_word_embeddings", False) is not False:
            raise ValueError("Ling-3.3-Flash requires tie_word_embeddings=false")
        _require_eq(raw, "image_token_id", 157157, scope="config")
        _require_eq(raw, "video_token_id", 156909, scope="config")
        for token_key, expected_id in (
            ("vision_start_token_id", 157158),
            ("vision_end_token_id", 157159),
            ("video_start_token_id", 157160),
            ("video_end_token_id", 157161),
        ):
            if token_key in raw:
                _require_eq(raw, token_key, expected_id, scope="config")

        text = raw.get("text_config")
        if not isinstance(text, dict):
            raise ValueError("Ling-3.3-Flash requires text_config")
        for key, expected in (
            ("num_hidden_layers", 72),
            ("hidden_size", 4096),
            ("first_k_dense_replace", 4),
            ("intermediate_size", 10240),
            ("moe_intermediate_size", 1280),
            ("num_experts", 512),
            ("num_experts_per_tok", 8),
            ("n_group", 8),
            ("topk_group", 4),
            ("num_shared_experts", 1),
            ("moe_shared_expert_intermediate_size", 1280),
            ("num_attention_heads", 64),
            ("num_key_value_heads", 64),
            ("head_dim", 128),
            ("q_lora_rank", 1536),
            ("kv_lora_rank", 512),
            ("qk_nope_head_dim", 128),
            ("qk_rope_head_dim", 64),
            ("v_head_dim", 128),
            ("short_conv_kernel_size", 4),
            ("no_kda_lora", True),
            ("kda_safe_gate", True),
            ("gated_attention_proj_granularity_type", "head_wise"),
            ("index_n_heads", 32),
            ("index_head_dim", 128),
            ("index_topk", 2048),
            ("index_compress_ratio", 4),
            ("index_weighted_pooling", True),
            ("index_k_norm_type", "LayerNorm"),
            ("indexer_rope_interleave", True),
            ("vocab_size", 157184),
            ("max_position_embeddings", 1048576),
            ("hidden_act", "silu"),
            ("norm_topk_prob", True),
            ("rope_interleave", True),
            ("moe_router_enable_expert_bias", True),
            ("mrope_section", [8, 12, 12]),
        ):
            _require_eq(text, key, expected, scope="text_config")

        for key, expected_num in (
            ("routed_scaling_factor", 2.5),
            ("kda_lower_bound", -5.0),
            ("rope_theta", 20_000_000.0),
            ("rms_norm_eps", 1e-6),
            ("index_k_norm_eps", 1e-6),
        ):
            _require_num_eq(text, key, expected_num, scope="text_config")

        scoring = text.get("scoring_func", text.get("score_function"))
        if scoring != "sigmoid":
            raise ValueError(f"Ling-3.3-Flash requires sigmoid router scoring, got {scoring!r}")
        if text.get("score_function", "sigmoid") != "sigmoid":
            raise ValueError(f"Ling-3.3-Flash requires score_function='sigmoid', got {text.get('score_function')!r}")
        if text.get("qk_head_dim", 192) != 192:
            raise ValueError(f"Ling-3.3-Flash requires qk_head_dim=192, got {text.get('qk_head_dim')!r}")
        if text.get("rope_scaling") is not None:
            raise ValueError(f"Ling-3.3-Flash expects rope_scaling=null, got {text.get('rope_scaling')!r}")

        layer_group_size = text.get("layer_group_size")
        if not isinstance(layer_group_size, list) or tuple(layer_group_size) != EXPECTED_LAYER_GROUP_SIZE:
            raise ValueError("Ling-3.3-Flash requires the 7:1 KDA/CSA layer_group_size pattern (63 KDA + 9 CSA)")

        for limit_key in ("expert_swiglu_limit_list", "share_expert_swiglu_limit_list"):
            limits = text.get(limit_key)
            if not isinstance(limits, list) or tuple(limits) != EXPECTED_SWIGLU_LIMITS:
                raise ValueError(
                    f"Ling-3.3-Flash requires {limit_key} with 0 on layers 0..63 and 10 on layers 64..71"
                )

        vision = raw.get("vision_config")
        if not isinstance(vision, dict):
            raise ValueError("Ling-3.3-Flash requires vision_config (27-layer qwen3_moe_vit)")
        for key, expected in (
            ("model_type", "qwen3_moe_vit"),
            ("depth", 27),
            ("hidden_size", 1152),
            ("intermediate_size", 4304),
            ("num_heads", 16),
            ("in_channels", 3),
            ("patch_size", 16),
            ("spatial_merge_size", 2),
            ("temporal_patch_size", 2),
            ("num_position_embeddings", 2304),
            ("out_hidden_size", 4608),
            ("disable_merger_proj", True),
            ("hidden_act", "gelu_pytorch_tanh"),
        ):
            _require_eq(vision, key, expected, scope="vision_config")
        if vision.get("deepstack_visual_indexes", []) != []:
            raise ValueError("Ling-3.3-Flash vision tower does not use deepstack_visual_indexes")

        quant = raw.get("quantization_config") or {}
        if not isinstance(quant, dict):
            raise ValueError("quantization_config must be a mapping when present")
        expert_format = cls._detect_expert_format(quant)

        return cls(
            raw=raw,
            text=text,
            vision=vision,
            quantization=quant,
            expert_format=expert_format,
        )

    @staticmethod
    def _detect_expert_format(quant: dict[str, Any]) -> str:
        if not quant:
            return "block_fp8"
        quant_method = quant.get("quant_method")
        if quant_method == "exl3" or quant.get("expert_format") == "exl3" or quant.get("store_dtype") == "exl3":
            return "exl3"
        if quant_method != "fp8":
            raise ValueError(f"unsupported Ling-3.3-Flash quant_method: {quant_method!r}")
        if quant.get("weight_block_size") != [128, 128]:
            raise ValueError(f"Ling-3.3-Flash dense projections require 128x128 block FP8, got {quant.get('weight_block_size')!r}")
        if quant.get("fmt", "e4m3") != "e4m3" or quant.get("activation_scheme", "dynamic") != "dynamic":
            raise ValueError("Ling-3.3-Flash requires dynamic E4M3 block-FP8 dense projections")
        store_dtype = quant.get("store_dtype", quant.get("expert_format"))
        if store_dtype is None:
            return "block_fp8"
        if store_dtype == "mxfp4":
            if quant.get("mxfp4_block_size", quant.get("expert_block_size", 32)) != 32:
                raise ValueError("Ling-3.3-Flash MXFP4 experts require block size 32")
            return "mxfp4"
        if store_dtype == "mxfp8":
            if quant.get("mxfp8_block_size", quant.get("expert_block_size", 32)) != 32:
                raise ValueError("Ling-3.3-Flash MXFP8 experts require block size 32")
            return "mxfp8"
        if store_dtype == "nvfp4":
            if quant.get("nvfp4_block_size", quant.get("expert_block_size", 16)) != 16:
                raise ValueError("Ling-3.3-Flash NVFP4 experts require block size 16")
            return "nvfp4"
        raise ValueError(f"unsupported Ling-3.3-Flash expert store_dtype: {store_dtype!r}")

    @property
    def num_hidden_layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    @property
    def hidden_size(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def vocab_size(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def first_k_dense_replace(self) -> int:
        return int(self.text["first_k_dense_replace"])

    @property
    def intermediate_size(self) -> int:
        return int(self.text["intermediate_size"])

    @property
    def moe_intermediate_size(self) -> int:
        return int(self.text["moe_intermediate_size"])

    @property
    def shared_expert_intermediate_size(self) -> int:
        return int(self.text["moe_shared_expert_intermediate_size"])

    @property
    def num_experts(self) -> int:
        return int(self.text["num_experts"])

    @property
    def num_experts_per_tok(self) -> int:
        return int(self.text["num_experts_per_tok"])

    @property
    def n_group(self) -> int:
        return int(self.text["n_group"])

    @property
    def topk_group(self) -> int:
        return int(self.text["topk_group"])

    @property
    def routed_scaling_factor(self) -> float:
        return float(self.text["routed_scaling_factor"])

    @property
    def num_attention_heads(self) -> int:
        return int(self.text["num_attention_heads"])

    @property
    def head_dim(self) -> int:
        return int(self.text["head_dim"])

    @property
    def q_lora_rank(self) -> int:
        return int(self.text["q_lora_rank"])

    @property
    def kv_lora_rank(self) -> int:
        return int(self.text["kv_lora_rank"])

    @property
    def qk_nope_head_dim(self) -> int:
        return int(self.text["qk_nope_head_dim"])

    @property
    def qk_rope_head_dim(self) -> int:
        return int(self.text["qk_rope_head_dim"])

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def v_head_dim(self) -> int:
        return int(self.text["v_head_dim"])

    @property
    def mla_softmax_scale(self) -> float:
        return float(self.qk_head_dim ** -0.5)

    @property
    def rope_theta(self) -> float:
        return float(self.text["rope_theta"])

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text["rms_norm_eps"])

    @property
    def index_n_heads(self) -> int:
        return int(self.text["index_n_heads"])

    @property
    def index_head_dim(self) -> int:
        return int(self.text["index_head_dim"])

    @property
    def index_topk(self) -> int:
        return int(self.text["index_topk"])

    @property
    def index_compress_ratio(self) -> int:
        return int(self.text["index_compress_ratio"])

    @property
    def index_topk_pools(self) -> int:
        return self.index_topk // self.index_compress_ratio

    @property
    def mrope_section(self) -> tuple[int, int, int]:
        sec = self.text["mrope_section"]
        return (int(sec[0]), int(sec[1]), int(sec[2]))

    @property
    def layer_types(self) -> tuple[str, ...]:
        """Attention type per decoder layer: ``'linear_attention'`` (KDA) or ``'indexed_attention'`` (CSA)."""
        return tuple(
            "linear_attention" if g == 1 else "indexed_attention"
            for g in self.text["layer_group_size"]
        )

    @property
    def kda_layers(self) -> tuple[int, ...]:
        return tuple(i for i, g in enumerate(self.text["layer_group_size"]) if g == 1)

    @property
    def csa_layers(self) -> tuple[int, ...]:
        return tuple(i for i, g in enumerate(self.text["layer_group_size"]) if g == 0)

    @property
    def vocabulary(self) -> int:
        return self.vocab_size

    @property
    def hidden(self) -> int:
        return self.hidden_size

    def is_kda_layer(self, layer: int) -> bool:
        return self.text["layer_group_size"][layer] == 1

    def is_csa_layer(self, layer: int) -> bool:
        return self.text["layer_group_size"][layer] == 0

    def is_dense_mlp(self, layer: int) -> bool:
        return 0 <= layer < self.first_k_dense_replace

    def expert_swiglu_limit(self, layer: int) -> float | None:
        limit = float(self.text["expert_swiglu_limit_list"][layer])
        return None if limit <= 0.0 else limit

    def expert_swiglu_clamp_after_silu(self, layer: int) -> bool:
        return self.expert_swiglu_limit(layer) is not None

    def shared_expert_swiglu_limit(self, layer: int) -> float:
        limit = float(self.text["share_expert_swiglu_limit_list"][layer])
        return float("inf") if limit <= 0.0 else limit

    def shared_expert_clamp_after_silu(self, layer: int) -> bool:
        return self.shared_expert_swiglu_limit(layer) < float("inf")

    def validate_shard(self, shard: TensorParallelShard) -> None:
        """Verify TP1/TP2/TP4/TP8 sharding alignment across heads, MLPs, experts, and vocab."""
        if shard.world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"Ling-3.3-Flash supports TP world sizes {SUPPORTED_WORLD_SIZES}, got {shard.world_size}"
            )
        shard.partition(self.num_attention_heads, alignment=1)
        shard.partition(self.num_attention_heads * self.head_dim, alignment=128)
        shard.partition(self.num_attention_heads * self.qk_head_dim, alignment=128)
        shard.partition(self.intermediate_size, alignment=128)
        expert_align = 16 if self.expert_format == "nvfp4" else 32
        shard.partition(self.moe_intermediate_size, alignment=expert_align)
        shard.partition(self.shared_expert_intermediate_size, alignment=16)
        shard.partition(self.vocab_size, alignment=64)

    def shared_expert_uses_block_fp8(self, shard: TensorParallelShard) -> bool:
        """True when the rank-local shared expert width is 128-aligned for native BlockFP8 GEMM.

        At TP1 (1280) and TP2 (640), ``local % 128 == 0`` so shared experts stay native BlockFP8.
        At TP4 (320) and TP8 (160), ``local % 128 != 0`` so each rank dequantizes its slice to BF16
        at load (~535 MiB/rank at TP4, ~267 MiB/rank at TP8) with zero precision loss.
        """
        first, last = shard.partition(self.shared_expert_intermediate_size, alignment=16)
        return (last - first) % 128 == 0

    def projection_format(self, prefix: str) -> str:
        """Return the checkpoint storage format of a named linear projection prefix."""
        if (
            prefix.startswith(("model.visual.", "linear_proj.", "model.word_embeddings"))
            or prefix == "lm_head"
            or ".attention.indexer." in prefix
            or prefix.endswith((".attention.b_proj", ".attention.g_proj", ".mlp.gate"))
        ):
            return "bf16"
        if ".mlp.experts." in prefix:
            return self.expert_format
        if prefix.endswith(".attention.kv_a_proj_with_mqa"):
            return "block_fp8_to_bf16"
        return "block_fp8"
