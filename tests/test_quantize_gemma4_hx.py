# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-safe unit tests for tools/quantize_gemma4_hx.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import quantize_gemma4_hx as qg4  # noqa: E402
from ignition.preparation.quantization import linear_format, projection_group_format  # noqa: E402


def test_invalid_mode_raises(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    with pytest.raises(ValueError, match="unsupported mode"):
        qg4.quantize_checkpoint(src, dst, device="cpu", mode="bogus", assistant_dir=None)


def test_same_src_and_dst_directory_raises(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    with pytest.raises(ValueError, match="src and dst must be distinct directories"):
        qg4.quantize_checkpoint(src, src, device="cpu", mode="hx8", assistant_dir=None)


def test_zero_matched_linears_raises_before_writing_metadata(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    save_file({"model.language_model.embed_tokens.weight": torch.zeros((16, 128), dtype=torch.bfloat16)}, str(src / "model.safetensors"))

    with pytest.raises(ValueError, match="no layer linear projections matched"):
        qg4.quantize_checkpoint(src, dst, device="cpu", mode="hx8", assistant_dir=None)
    assert not (dst / "config.json").exists()
    assert not (dst / "model.safetensors.index.json").exists()


def test_make_rht_signs_parity_with_b12x() -> None:
    hx = pytest.importorskip("b12x.quantization.hexint")
    for seed in (10001, 10002, 10003, 10004):
        for k in (128, 256, 512):
            got = qg4.make_rht_signs(seed, k, device="cpu", dtype=torch.int8)
            ref = hx.make_rht_signs(seed, k)
            assert torch.equal(got, ref), f"RHT sign mismatch for seed={seed}, k={k}"


def test_synthetic_one_layer_hx8_attn_hx6_mlp_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("b12x.quantization.hexint")
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    gen = torch.Generator(device="cpu").manual_seed(42)

    # Layer 0 without v_proj (simulates attention_k_eq_v=True) + preserved BF16 embed_tokens.
    tensors = {
        "model.language_model.embed_tokens.weight": torch.randn((32, 128), generator=gen).to(torch.bfloat16),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn((32, 128), generator=gen).to(torch.bfloat16),
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.randn((32, 128), generator=gen).to(torch.bfloat16),
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.randn((128, 128), generator=gen).to(torch.bfloat16),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn((64, 128), generator=gen).to(torch.bfloat16),
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn((64, 128), generator=gen).to(torch.bfloat16),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.randn((128, 128), generator=gen).to(torch.bfloat16),
    }
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(src / shard))
    (src / "config.json").write_text(json.dumps({"model_type": "gemma4", "num_hidden_layers": 1}))
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
                "weight_map": {k: shard for k in tensors},
            }
        )
    )

    qg4.quantize_checkpoint(src, dst, device="cpu", mode="hx8-attn-hx6-mlp", assistant_dir=None)

    cfg = json.loads((dst / "config.json").read_text())
    qlayers = cfg["quantization_config"]["quantized_layers"]
    assert len(qlayers) == 6
    assert "model.language_model.layers.0.self_attn.v_proj" not in qlayers

    for p in ("q_proj", "k_proj", "o_proj"):
        pref = f"model.language_model.layers.0.self_attn.{p}"
        assert linear_format(qlayers, pref) == "hx8"
    assert projection_group_format(
        qlayers,
        ("model.language_model.layers.0.self_attn.q_proj", "model.language_model.layers.0.self_attn.k_proj"),
    ) == "hx8"

    for p in ("gate_proj", "up_proj", "down_proj"):
        pref = f"model.language_model.layers.0.mlp.{p}"
        assert linear_format(qlayers, pref) == "hx6"
    assert projection_group_format(
        qlayers,
        ("model.language_model.layers.0.mlp.gate_proj", "model.language_model.layers.0.mlp.up_proj"),
    ) == "hx6"

    idx = json.loads((dst / "model.safetensors.index.json").read_text())
    with safe_open(str(dst / shard), framework="pt", device="cpu") as f:
        embed = f.get_tensor("model.language_model.embed_tokens.weight")
        assert embed.dtype == torch.bfloat16
        assert torch.equal(embed, tensors["model.language_model.embed_tokens.weight"])
        gate_w = f.get_tensor("model.language_model.layers.0.mlp.gate_proj.weight")
        gate_s = f.get_tensor("model.language_model.layers.0.mlp.gate_proj.weight_scale")
        assert gate_w.dtype == torch.uint32 and gate_w.shape == (64, 24)
        assert gate_s.dtype == torch.float16 and gate_s.shape == (64, 1)
        actual_bytes = sum(f.get_tensor(k).numel() * f.get_tensor(k).element_size() for k in f.keys())
        assert idx["metadata"]["total_size"] == actual_bytes
