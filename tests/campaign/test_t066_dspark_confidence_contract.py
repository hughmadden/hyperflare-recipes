# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T066 / DSF-B066: DSpark confidence head must retain checkpoint bias and temperature."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import torch

from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights


class _FakeDraftLoader:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.config = SimpleNamespace(
            draft=SimpleNamespace(layers=1),
            text={"hidden_size": 128},
        )
        self.shard = SimpleNamespace(
            padded_partition=lambda rows, alignment=64: (0, rows),
            partition=lambda width, alignment=64: (0, width),
        )
        self.block_size = 32
        self._sources = dict(tensors)
        self.manifest = SimpleNamespace(tensors=dict(tensors))
        self.loaded: list[str] = []

    def load_layer(self, index, *, draft=False):
        return SimpleNamespace(index=index, draft=draft)

    def load_linear(self, prefix, *, rows=None, **kwargs):
        self.loaded.append(prefix)
        return SimpleNamespace(prefix=prefix)

    def load_linear_group(self, prefixes, **kwargs):
        self.loaded.extend(prefixes)
        return SimpleNamespace(prefixes=tuple(prefixes))

    def load_tensor(self, name, **kwargs):
        self.loaded.append(name)
        return self._sources[name].clone()

    def load_padded_tensor(self, name, *, rows, **kwargs):
        self.loaded.append(name)
        return self._sources[name].clone()


def _dspark_loader(monkeypatch):
    last = "mtp.0"
    bias = torch.tensor([0.375], dtype=torch.float32)
    temperature = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)
    tensors = {
        f"{last}.confidence_head.proj.weight": torch.ones((1, 128), dtype=torch.bfloat16),
        f"{last}.confidence_head.proj.bias": bias,
        f"{last}.confidence_head.temperature": temperature,
        f"{last}.markov_head.head.weight": torch.ones((64, 32), dtype=torch.bfloat16),
        f"{last}.markov_head.embed.weight": torch.ones((64, 16), dtype=torch.bfloat16),
        f"{last}.norm.weight": torch.ones((128,), dtype=torch.bfloat16),
        "mtp.0.main_norm.weight": torch.ones((128,), dtype=torch.bfloat16),
    }
    monkeypatch.setattr(ds_weights, "main_projection_partition", lambda *args, **kwargs: (0, 64))
    loader = _FakeDraftLoader(tensors)
    return loader, bias, temperature


def test_t066_dspark_weights_expose_confidence_bias_and_temperature(monkeypatch):
    names = {field.name for field in fields(ds_weights.DSparkWeights)}
    missing = {"confidence_bias", "confidence_temperature"} - names
    assert not missing, (
        "DSparkWeights omits checkpoint confidence parameters so production confidence "
        f"cannot match the reference path: missing {sorted(missing)}"
    )

    loader, bias, temperature = _dspark_loader(monkeypatch)
    loaded = ds_weights.DSparkWeights.load(loader, confidence=True)
    assert loaded.confidence_bias is not None, "confidence bias was not loaded"
    assert loaded.confidence_temperature is not None, "per-step confidence temperature was not loaded"
    assert torch.equal(loaded.confidence_bias.to(torch.float32), bias)
    assert torch.equal(loaded.confidence_temperature.to(torch.float32), temperature)
    assert "mtp.0.confidence_head.proj.bias" in loader.loaded
    assert "mtp.0.confidence_head.temperature" in loader.loaded
