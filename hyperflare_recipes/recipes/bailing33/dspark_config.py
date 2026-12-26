# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 2 DSpark draft configuration for ``inclusionAI/Ling-3.3-flash-dspark``."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from hyperflare_recipes.components.parallel import TensorParallelShard

DSPARK_REPOSITORY = "inclusionAI/Ling-3.3-flash-dspark"


@dataclass(frozen=True)
class BailingDSparkConfig:
    """Three-layer SWA-2048 MLA + 128E MoE DSpark draft conditioned on target taps ``[55, 63, 71]``."""

    raw: dict[str, Any]
    target_text: dict[str, Any]
    kv_dtype: str = "bf16"

    def __post_init__(self) -> None:
        if self.kv_dtype not in ("bf16", "fp8"):
            raise ValueError("Ling-3.3-Flash DSpark KV storage must be 'bf16' or 'fp8'")

    @classmethod
    def load(cls, snapshot: str | Path, target_config) -> BailingDSparkConfig:
        payload = json.loads((Path(snapshot) / "config.json").read_text())
        target_text = target_config.text if hasattr(target_config, "text") else target_config
        return cls.from_dict(payload, target_text)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], target_text: dict[str, Any]) -> BailingDSparkConfig:
        if not isinstance(payload, dict) or not isinstance(target_text, dict):
            raise ValueError("Ling-3.3-Flash DSpark requires draft and target config mappings")
        dspark = payload.get("dspark_config", payload)
        if not isinstance(dspark, dict):
            raise ValueError("Ling-3.3-Flash DSpark config must be a JSON object")
        expected = {
            "architectures": ["LingV3ForCausalLMDSparkMLA"],
            "attention_type": "mla",
            "num_hidden_layers": 3,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "num_target_layers": 72,
            "target_layer_ids": [55, 63, 71],
            "first_k_dense_replace": 0,
            "block_size": 5,
            "mask_token_id": 156894,
            "markov_rank": 256,
            "markov_head_type": "vanilla",
            "confidence_head_with_markov": True,
            "confidence_head_pre_norm": True,
            "swa_window_size": 2048,
            "num_experts": 128,
            "num_experts_per_tok": 4,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
        }
        for key, value in expected.items():
            actual = dspark.get(key)
            if type(actual) is not type(value) or actual != value:
                raise ValueError(f"unsupported Ling-3.3-Flash DSpark {key}: expected {value!r}, got {actual!r}")
        if dspark.get("quantization_config") is not None:
            raise ValueError("Ling-3.3-Flash DSpark expects unquantized BF16 draft weights")
        if int(target_text.get("num_hidden_layers", -1)) != 72:
            raise ValueError("Ling-3.3-Flash DSpark requires a 72-layer Ling-3.3-Flash target")
        if int(target_text.get("hidden_size", -1)) != 4096:
            raise ValueError("Ling-3.3-Flash DSpark requires target hidden_size=4096")
        if int(target_text.get("vocab_size", -1)) != 157184:
            raise ValueError("Ling-3.3-Flash DSpark requires target vocab_size=157184")
        return cls(raw=dspark, target_text=target_text)

    @property
    def num_hidden_layers(self) -> int:
        return int(self.raw["num_hidden_layers"])

    @property
    def num_attention_heads(self) -> int:
        return int(self.raw["num_attention_heads"])

    @property
    def hidden_size(self) -> int:
        return int(self.target_text["hidden_size"])

    @property
    def vocab_size(self) -> int:
        return int(self.target_text["vocab_size"])

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return tuple(int(i) for i in self.raw["target_layer_ids"])

    @property
    def auxiliary_layers(self) -> tuple[int, ...]:
        """One-based decoder boundaries after each tapped target layer."""
        return tuple(i + 1 for i in self.target_layer_ids)

    @property
    def block_size(self) -> int:
        return int(self.raw["block_size"])

    @property
    def mask_token_id(self) -> int:
        return int(self.raw["mask_token_id"])

    @property
    def markov_rank(self) -> int:
        return int(self.raw["markov_rank"])

    @property
    def swa_window_size(self) -> int:
        return int(self.raw["swa_window_size"])

    @property
    def num_experts(self) -> int:
        return int(self.raw["num_experts"])

    @property
    def num_experts_per_tok(self) -> int:
        return int(self.raw["num_experts_per_tok"])

    @property
    def moe_intermediate_size(self) -> int:
        return int(self.target_text["moe_intermediate_size"])

    @property
    def q_lora_rank(self) -> int:
        return int(self.raw["q_lora_rank"])

    @property
    def kv_lora_rank(self) -> int:
        return int(self.raw["kv_lora_rank"])

    @property
    def qk_nope_head_dim(self) -> int:
        return int(self.raw["qk_nope_head_dim"])

    @property
    def qk_rope_head_dim(self) -> int:
        return int(self.raw["qk_rope_head_dim"])

    @property
    def v_head_dim(self) -> int:
        return int(self.raw["v_head_dim"])

    @property
    def noise_token(self) -> int:
        return self.mask_token_id

    @property
    def layers(self) -> int:
        return self.num_hidden_layers

    @property
    def heads(self) -> int:
        return self.num_attention_heads

    @property
    def experts(self) -> int:
        return self.num_experts

    @property
    def top_k(self) -> int:
        return self.num_experts_per_tok

    @property
    def window(self) -> int:
        return self.swa_window_size

    @property
    def hidden(self) -> int:
        return self.hidden_size

    @property
    def vocabulary(self) -> int:
        return self.vocab_size

    @property
    def eps(self) -> float:
        return float(self.target_text.get("rms_norm_eps", 1e-6))

    @property
    def n_group(self) -> int:
        return int(self.target_text.get("n_group", 8))

    @property
    def topk_group(self) -> int:
        return int(self.target_text.get("topk_group", 4))

    @property
    def routed_scaling_factor(self) -> float:
        return float(self.target_text.get("routed_scaling_factor", 2.5))

    @property
    def rope_theta(self) -> float:
        return float(self.target_text.get("rope_theta", 20_000_000.0))

    @property
    def mrope_section(self) -> tuple[int, int, int]:
        sec = self.target_text.get("mrope_section", (8, 12, 12))
        return (int(sec[0]), int(sec[1]), int(sec[2]))

    @property
    def mla_softmax_scale(self) -> float:
        return float((self.qk_nope_head_dim + self.qk_rope_head_dim) ** -0.5)

    def validate_shard(self, shard: TensorParallelShard) -> None:
        if shard.world_size not in (1, 2, 4, 8):
            raise ValueError(f"Ling-3.3-Flash DSpark supports TP1/2/4/8, got {shard.world_size}")
        shard.partition(self.num_attention_heads, alignment=1)
        shard.partition(self.moe_intermediate_size, alignment=16)
        shard.partition(self.vocab_size, alignment=64)
