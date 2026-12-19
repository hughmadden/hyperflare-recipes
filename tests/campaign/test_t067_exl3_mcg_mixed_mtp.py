# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T067 / DSF-B067: EXL3 half-bit mcg admission and mixed MTP routed/shared widths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.recipes.deepseek41 import config as ds_config
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.exl3 import (
    _inspect_local_exl3_layer_bits,
    estimate_exl3_checkpoint_bytes,
    validate_exl3_quantization,
)


def _exl3_config(*, codebook: str = "mul1", avg_bits: float = 2.5,
                 mtp_bits: float = 4.0) -> dict:
    text = {
        **ds_config.TEXT_GEOMETRY,
        **ds_config.QUALIFIED_ENCODER_SCHEDULE,
        "swiglu_limit": 10.0,
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    text["compress_ratios"] = list(text["compress_ratios"]) + [0, 0, 0]
    return {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": text,
        "quantization_config": {
            "quant_method": "exl3",
            "version": "1.6.1",
            "avg_bits": avg_bits,
            "head_bits": 6,
            "out_scales": "always",
            "codebook": codebook,
            "mtp_bits": mtp_bits,
        },
    }


def _write_exl3_header(metadata: Path, *, backbone_bits: int, mtp_bits: list[int],
                       shared_mtp_bits: int | None = None) -> None:
    metadata.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(40):
        tensors[f"layers.{layer}.ffn.experts.0.w1.trellis"] = torch.zeros(
            (1, 1, 16 * backbone_bits), dtype=torch.int16
        )
    for layer, bits in enumerate(mtp_bits):
        tensors[f"mtp.{layer}.ffn.experts.0.w1.trellis"] = torch.zeros(
            (1, 1, 16 * bits), dtype=torch.int16
        )
    if shared_mtp_bits is not None:
        tensors["mtp.0.ffn.shared_experts.w1.trellis"] = torch.zeros(
            (1, 1, 16 * shared_mtp_bits), dtype=torch.int16
        )
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(metadata / shard))
    (metadata / "config.json").write_text(json.dumps(_exl3_config()))
    (metadata / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {name: shard for name in sorted(tensors)},
    }))


def test_t067_half_bit_mcg_exl3_quantization_admitted():
    quant = {
        "quant_method": "exl3",
        "codebook": "mcg",
        "out_scales": "always",
        "avg_bits": 2.5,
        "mtp_bits": 2.5,
        "head_bits": 6,
        "version": "1.6.1",
    }
    validate_exl3_quantization(quant)
    loaded = ModelConfig.from_dict(_exl3_config(codebook="mcg", avg_bits=2.5, mtp_bits=2.5))
    assert loaded.is_exl3
    assert loaded.quantization["codebook"] == "mcg"

    for bad_codebook in ("3inst", "lut_e4m3"):
        with pytest.raises(ValueError, match=bad_codebook):
            validate_exl3_quantization({
                "quant_method": "exl3", "codebook": bad_codebook, "out_scales": "always",
            })


def test_t067_mixed_mtp_routed_k4_shared_k8_accepted_and_accounted(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    metadata = tmp_path / "mixed_mtp"
    # MTP routed experts at K4 with shared experts at K8 (convert.py -mb 4 -hq 2).
    delta = (tmp_path / "melted_mtp")
    _write_exl3_header(metadata, backbone_bits=3, mtp_bits=[4, 4, 4], shared_mtp_bits=8)
    _write_exl3_header(delta, backbone_bits=3, mtp_bits=[8, 8, 8], shared_mtp_bits=8)

    backbone_bits, draft_bits = _inspect_local_exl3_layer_bits(metadata, 40, 3)
    assert backbone_bits == [3] * 40
    assert draft_bits == [4, 4, 4]
    assert (metadata / "model.safetensors.index.json").is_file()
    # The mixed-width pack must be admitted without a uniform-MTP-width rejection.
    estimate = estimate_exl3_checkpoint_bytes(metadata, cfg)
    estimate_k8 = estimate_exl3_checkpoint_bytes(delta, cfg)
    text = cfg["text_config"]
    draft_experts = int(text["dspark_n_routed_experts"])
    hidden = int(text["hidden_size"])
    inter = int(text["moe_intermediate_size"])
    expected_delta = 3 * 3 * draft_experts * hidden * inter * (8 - 4) // 8
    assert estimate_k8.draft_sharded_inter_bytes - estimate.draft_sharded_inter_bytes == expected_delta


def test_t067_mixed_mtp_unsupported_k17_rejected_with_diagnostics(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    metadata = tmp_path / "bad_k17"
    _write_exl3_header(metadata, backbone_bits=3, mtp_bits=[4, 4, 17], shared_mtp_bits=8)
    with pytest.raises(ValueError, match=r"(?i)(k2|bitrate|K17|mtp\.)"):
        estimate_exl3_checkpoint_bytes(metadata, cfg)
