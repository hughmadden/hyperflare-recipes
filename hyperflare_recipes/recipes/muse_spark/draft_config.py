# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muse Spark DFlash2 draft geometry and target-model compatibility."""

from dataclasses import dataclass
import json
from pathlib import Path

from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry

REPOSITORY = "nvidia/Muse-Spark-Open-816B-A42B-DFlash2"
REVISION = "fbec887a79866e9ecff6c57adfd9fd02aa3cadea"


def _matches(actual, expected) -> bool:
    if type(expected) in (int, bool):
        return type(actual) is type(expected) and actual == expected
    if type(expected) is float:
        return type(actual) in (int, float) and actual == expected
    return actual == expected


@dataclass(frozen=True)
class DraftConfig:
    text: dict

    @classmethod
    def load(cls, snapshot, target):
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()), target)

    @classmethod
    def from_dict(cls, text, target):
        d = text.get("dflash_config")
        if not isinstance(d, dict):
            raise ValueError("Muse Spark DFlash2 requires a dflash_config mapping")
        required = dict(model_type="qwen3", architectures=["DFlash2DraftModel"], hidden_size=8192,
            num_hidden_layers=5, num_attention_heads=128, num_key_value_heads=16, head_dim=64,
            intermediate_size=24576, hidden_act="silu", torch_dtype="bfloat16", rms_norm_eps=1e-6,
            attention_bias=False, attention_dropout=0., tie_word_embeddings=False, rope_scaling=None,
            rope_theta=500000., sliding_window=2048, use_sliding_window=True, is_causal=False,
            layer_types=["sliding_attention"] * 5, block_size=8)
        if any(name not in text or not _matches(text[name], value) for name, value in required.items()):
            raise ValueError("unsupported Muse Spark DFlash2 decoder geometry or arithmetic")
        if "max_position_embeddings" in text:
            limit = text["max_position_embeddings"]
            if type(limit) is not int or limit <= 0:
                raise ValueError("Muse Spark DFlash2 requires a positive max_position_embeddings")
        options = dict(projector_type="dflash2", conv_kernel_size=2, conv_group_size=16,
            selector_rank=256, selector_top_k=16, block_size=8, use_swa=True,
            swa_window_size=2048, causal=False, target_layer_ids=[3, 19, 31, 47, 59],
            mask_token_id=201817)
        if any(name not in d or not _matches(d[name], value) for name, value in options.items()):
            raise ValueError("unsupported Muse Spark DFlash2 projector, selector, or context geometry")
        if (text["block_size"] > text["sliding_window"]
                or not 1 <= d["conv_kernel_size"] <= text["block_size"]
                or text["hidden_size"] % d["conv_group_size"]):
            raise ValueError("unsupported Muse Spark DFlash2 window or convolution geometry")
        for source in (text, d):
            scale = source.get("input_embedding_scale", 1.)
            if type(scale) is bool or scale != 1.:
                raise ValueError("unsupported Muse Spark DFlash2 input embedding scale")
        if (text["hidden_size"] != target.hidden
                or type(text.get("vocab_size")) is not int or text["vocab_size"] != target.vocabulary
                or type(text.get("num_target_layers")) is not int or text["num_target_layers"] != target.layers
                or max(d["target_layer_ids"]) >= target.layers
                or any(type(d.get(name)) is bool or d.get(name) != target.text[name]
                       or (name in text and (type(text[name]) is bool or text[name] != target.text[name]))
                       for name in ("output_multiplier", "final_logit_softcapping"))):
            raise ValueError("Muse Spark DFlash2 draft does not match the target model")
        return cls(text)

    @property
    def layers(self):
        return self.text["num_hidden_layers"]

    @property
    def target_layers(self):
        return tuple(self.text["dflash_config"]["target_layer_ids"])

    @property
    def block_size(self):
        return self.text["block_size"]

    @property
    def conv_kernel_size(self):
        return self.text["dflash_config"]["conv_kernel_size"]

    @property
    def conv_group_size(self):
        return self.text["dflash_config"]["conv_group_size"]

    @property
    def max_position_embeddings(self) -> int | None:
        return self.text.get("max_position_embeddings")

    @property
    def noise_token(self):
        return self.text["dflash_config"]["mask_token_id"]

    @property
    def attention(self):
        c = self.text
        return DraftAttentionGeometry(c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"],
            c["head_dim"], c["head_dim"], c["rope_theta"], c["sliding_window"])

    def validate_context(self, context: int) -> None:
        """Reject a serving context exceeding the draft's declared max_position_embeddings."""
        limit = self.max_position_embeddings
        if limit is not None and context > limit:
            raise ValueError(
                f"context {context:,} exceeds Muse Spark DFlash2 draft max_position_embeddings {limit:,}"
            )

    def validate_shard(self, shard):
        self.attention.local(shard)
        shard.partition(self.text["hidden_size"], alignment=64)
        shard.partition(self.text["intermediate_size"], alignment=128)
