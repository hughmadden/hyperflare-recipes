# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA/SM89-guarded parity checks for Gemma 4 fused qkv/gate_up and frozen-KV safety."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.gemma4.attention import PreparedAttention
from hyperflare_recipes.recipes.gemma4.config import ModelConfig
from hyperflare_recipes.recipes.gemma4.weights import Gemma4WeightLoader
from ignition.preparation import provenance
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from tests.recipes.test_gemma4_fusion import (
    _check_attention_equivalence,
    _check_layer_equivalence,
    _make_sources,
    _model_config,
    _raw_config,
)

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned GPU"
)


@CUDA
@pytest.mark.parametrize("route", ["sliding", "full_k_eq_v"])
def test_gemma4_fused_qkv_attention_cuda_parity(monkeypatch, route):
    _check_attention_equivalence(monkeypatch, route, torch.device("cuda"))


@CUDA
def test_gemma4_fused_gate_up_layer_cuda_parity(monkeypatch):
    _check_layer_equivalence(monkeypatch, torch.device("cuda"))


@CUDA
def test_gemma4_fused_bf16_loading_cuda(tmp_path):
    base = _model_config()
    sources, _ = _make_sources(base, {"*": "bfloat16"})
    save_file(sources, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(_raw_config()))
    config = ModelConfig.load(tmp_path)
    manifest = inspect_indexed_checkpoint(tmp_path)
    shard = TensorParallelShard(0, 1)
    with Gemma4WeightLoader(manifest, torch.device("cuda"), config=config, shard=shard) as loader:
        layers = [loader.load_layer(index) for index in range(config.num_layers)]
    for index, weights in enumerate(layers):
        assert "qkv_proj" in weights and "gate_up_proj" in weights
        assert not any(key in weights for key in (
            "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"
        ))
        prefix = f"model.language_model.layers.{index}"
        qkv_sources = [
            sources[f"{prefix}.self_attn.q_proj.weight"],
            sources[f"{prefix}.self_attn.k_proj.weight"],
        ]
        if config.layer_has_v_proj(index):
            qkv_sources.append(sources[f"{prefix}.self_attn.v_proj.weight"])
        expected_qkv = torch.cat(qkv_sources, dim=0).to("cuda")
        expected_mlp = torch.cat((
            sources[f"{prefix}.mlp.gate_proj.weight"],
            sources[f"{prefix}.mlp.up_proj.weight"],
        ), dim=0).to("cuda")
        torch.testing.assert_close(weights["qkv_proj"], expected_qkv, rtol=0, atol=0)
        torch.testing.assert_close(weights["gate_up_proj"], expected_mlp, rtol=0, atol=0)
        assert provenance.lookup(weights["qkv_proj"]) is not None
        assert provenance.lookup(weights["gate_up_proj"]) is not None


@CUDA
def test_frozen_kv_sliding_candidates_zero_on_cuda(monkeypatch):
    device = torch.device("cuda")
    attention = PreparedAttention.__new__(PreparedAttention)
    attention.heads, attention.kv_heads, attention.dim = 2, 1, 4
    attention.shared_kv, attention.is_sliding = True, True
    attention.mode, attention.window = "decode", 8
    attention.frozen_kv, attention.is_sliding_donor = True, False
    attention.eps = 1e-6
    attention.q_norm = attention.k_norm = torch.ones(4, dtype=torch.bfloat16, device=device)
    attention.q_proj = lambda source: source.clone()
    attention.k_proj = attention.v_proj = None
    attention.o_proj = lambda source: source
    attention.reduce = lambda source: source
    attention.history_key = torch.zeros(2, 8, 1, 4, dtype=torch.bfloat16, device=device)
    attention.history_value = torch.zeros(2, 8, 1, 4, dtype=torch.bfloat16, device=device)
    captured = []

    def fake_attention(query, key, value, metadata):
        captured.append((key.clone(), value.clone()))
        return query

    attention.attention = fake_attention
    metadata = SimpleNamespace(lengths=torch.tensor([2], dtype=torch.int32, device=device))
    cache_metadata = SimpleNamespace(
        slots=torch.tensor([0, 1], dtype=torch.int64, device=device),
        lengths=torch.tensor([2], dtype=torch.int32, device=device),
    )
    source = torch.randn(2, 8, dtype=torch.bfloat16, device=device)
    cos = torch.ones(2, 4, dtype=torch.bfloat16, device=device)
    sin = torch.zeros_like(cos)
    real_empty = torch.empty

    def poisoned_empty(*args, **kwargs):
        return torch.full_like(real_empty(*args, **kwargs), float("nan"))

    monkeypatch.setattr(torch, "empty", poisoned_empty)
    attention(source, cos, sin, metadata=metadata, cache_metadata=cache_metadata)
    key, value = captured[-1]
    assert torch.equal(key, torch.zeros_like(key))
    assert torch.equal(value, torch.zeros_like(value))
    assert torch.isfinite(key).all() and torch.isfinite(value).all()
