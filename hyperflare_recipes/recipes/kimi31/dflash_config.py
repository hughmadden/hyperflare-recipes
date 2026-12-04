# SPDX-License-Identifier: Apache-2.0

"""Block-causal MLA DFlash2 geometry and Kimi K3.1 AttnRes feature mapping."""

from dataclasses import dataclass
import math


REPOSITORY = "RadixArk/Kimi-K3.1-Dflash2-Preview"
REVISION = "ea257b38a8ee755b65287bb8ccd0938b519ce26b"
WEIGHT_BYTES = 5_569_622_016


def _matches(actual, expected) -> bool:
    if type(expected) in (int, bool):
        return type(actual) is type(expected) and actual == expected
    if type(expected) is float:
        return type(actual) in (int, float) and actual == expected
    return actual == expected


@dataclass(frozen=True)
class DFlash2Config:
    raw: dict

    @classmethod
    def from_dict(cls, raw, target):
        required = dict(architectures=["DFlash2DraftModel"], model_type="qwen3", dtype="bfloat16",
            hidden_act="silu", attention_bias=False, attention_dropout=0., is_causal=True,
            use_sliding_window=True, tie_word_embeddings=False, mla_use_nope=False, rope_interleave=True,
            q_lora_rank=1536, kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64,
            qk_head_dim=192, v_head_dim=128)
        if any(not _matches(raw.get(key), value) for key, value in required.items()):
            raise ValueError("Kimi DFlash2 requires causal interleaved-YaRN MLA with BF16 source weights")
        for key in ("hidden_size", "num_attention_heads", "vocab_size", "max_position_embeddings"):
            if type(raw.get(key)) is not int or raw[key] != target[key]:
                raise ValueError(f"Kimi DFlash2 {key} disagrees with the target")
        layers, window = raw.get("num_hidden_layers"), raw.get("sliding_window")
        if (type(layers) is not int or layers <= 0 or type(window) is not int or window <= 0 or window % 128
                or raw.get("layer_types") != ["sliding_attention"] * layers
                or type(raw.get("num_target_layers")) is not int or raw["num_target_layers"] != target["num_hidden_layers"]
                or type(raw.get("draft_vocab_size")) is not int or raw["draft_vocab_size"] != target["vocab_size"]
                or type(raw.get("intermediate_size")) is not int or raw["intermediate_size"] <= 0
                or float(raw.get("rms_norm_eps", 0)) <= 0):
            raise ValueError("Kimi DFlash2 requires positive sliding-window decoder geometry")
        options = raw.get("dflash_config")
        if not isinstance(options, dict):
            raise ValueError("Kimi DFlash2 requires a dflash_config mapping")
        expected = dict(attention_mode="mla", aux_hidden_stream="attn_res", conv_kernel_size=2,
                        conv_group_size=16, selector_rank=256, selector_top_k=32)
        taps = options.get("target_layer_ids", [])
        mask_token_id = options.get("mask_token_id", -1)
        if (any(not _matches(options.get(key), value) for key, value in expected.items())
                or not taps or taps != sorted(set(taps))
                or any(type(i) is not int or not 0 <= i < target["num_hidden_layers"] - 1 for i in taps)
                or type(mask_token_id) is not int or not 0 <= mask_token_id < target["vocab_size"]
                or type(options.get("block_size")) is not int or not 2 <= options["block_size"] <= 8
                or options["block_size"] > window
                or not 1 <= options["conv_kernel_size"] <= options["block_size"]
                or raw["hidden_size"] % options["conv_group_size"]):
            raise ValueError("Kimi DFlash2 requires valid AttnRes taps, block convolutions and a candidate selector")
        for name, value in (("output_multiplier", 1.), ("final_logit_softcapping", None),
                            ("input_embedding_scale", 1.)):
            raw_value, opt_value = raw.get(name, value), options.get(name, value)
            if (type(raw_value) is bool or raw_value != value
                    or type(opt_value) is bool or opt_value != value):
                raise ValueError(f"unsupported Kimi DFlash2 {name}")
        rope = raw.get("rope_parameters", {})
        if (rope.get("rope_type") != "yarn" or rope.get("factor", 0) <= 0
                or rope.get("rope_theta", 0) <= 0 or rope.get("original_max_position_embeddings", 0) <= 0
                or rope.get("mscale") != 1. or rope.get("mscale_all_dim") != 1.):
            raise ValueError("Kimi DFlash2 requires the declared DeepSeek YaRN magnitude scaling")
        return cls(raw)

    @property
    def text(self):
        return self.raw

    @property
    def auxiliary_layers(self):
        # A checkpoint tap names a layer output: the next layer's pre-norm AttnRes mixture.
        return tuple(i + 1 for i in self.raw["dflash_config"]["target_layer_ids"])

    @property
    def auxiliary_source(self):
        return "attention_input"

    @property
    def auxiliary_stream(self):
        return "attn_res"

    @property
    def noise_token(self):
        return self.raw["dflash_config"]["mask_token_id"]

    @property
    def layers(self):
        return self.raw["num_hidden_layers"]

    @property
    def heads(self):
        return self.raw["num_attention_heads"]

    @property
    def window(self):
        return self.raw["sliding_window"]

    @property
    def block_size(self):
        return self.raw["dflash_config"]["block_size"]

    @property
    def conv_kernel_size(self):
        return self.raw["dflash_config"]["conv_kernel_size"]

    @property
    def conv_group_size(self):
        return self.raw["dflash_config"]["conv_group_size"]

    @property
    def max_position_embeddings(self) -> int:
        return self.raw["max_position_embeddings"]

    @property
    def attention_scale(self):
        factor = self.raw["rope_parameters"]["factor"]
        magnitude = 1. if factor <= 1 else 1. + .1 * math.log(factor)
        return 192 ** -.5 * magnitude ** 2

    def validate_context(self, context: int) -> None:
        """Reject a serving context exceeding the draft's declared max_position_embeddings."""
        limit = self.max_position_embeddings
        if context > limit:
            raise ValueError(
                f"context {context:,} exceeds Kimi DFlash2 draft max_position_embeddings {limit:,}"
            )

    def validate_shard(self, shard):
        conv_channels = 2 * self.conv_kernel_size * self.text["hidden_size"] // self.conv_group_size
        for extent, alignment in ((self.heads, 1), (self.text["hidden_size"], 64),
                (self.text["intermediate_size"], 32), (self.text["q_lora_rank"], 1), (576, 1),
                (conv_channels, 8)):
            shard.partition(extent, alignment=alignment)
