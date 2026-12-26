# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T066 / DSF-B066: DSpark confidence head must retain checkpoint bias and temperature."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components import split_draft
from hyperflare_recipes.components.split_draft import (
    PreparedDraftConfidence,
    allocate_draft_budget,
    causal_prefix,
)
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


def _prepared_confidence(monkeypatch, *, weight, embed_weight, bias, temperature,
                         batch, width, hidden, logit_offset=0):
    from hyperflare_recipes.components import embedding as emb_mod

    class _FakeEmbedding:
        def __init__(self, table, tokens, output, *, session, name):
            self.table = table

        def functional(self, *, session, dynamic_inputs=False):
            return lambda *, token_ids: self.table[token_ids]

    class _FakeLinear:
        def __init__(self, features, weight, logits, *, session, name, bias=None):
            self.weight = weight
            self.bias = bias

        def functional(self, *, session):
            weight, bias = self.weight, self.bias
            def _run(x):
                return F.linear(
                    x.float(),
                    weight.float(),
                    None if bias is None else bias.float(),
                ).squeeze(-1)
            return _run

    monkeypatch.setattr(emb_mod, "PreparedEmbedding", _FakeEmbedding)
    monkeypatch.setattr(split_draft, "UnquantizedProjection", _FakeLinear)
    owner = SimpleNamespace(logit_offset=logit_offset, session=SimpleNamespace())
    source = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=width,
        draft=SimpleNamespace(
            head_hidden_shape=(batch * width, hidden),
            head_hidden_pre_sliced=False,
        ),
        markov=SimpleNamespace(embed=SimpleNamespace(weight=embed_weight)),
    )
    return PreparedDraftConfidence(
        source,
        weight,
        torch.empty((batch, width - 1)),
        name="confidence.contract",
        bias=bias,
        temperature=temperature,
    )


def _proposal(*, batch, width, hidden, seed=0):
    generator = torch.Generator().manual_seed(seed)
    depth = width - 1
    head_hidden = torch.randn((batch, width, hidden), generator=generator).bfloat16()
    active = torch.tensor([bool(i % 2 == 0) for i in range(batch)])
    candidates = torch.randint(0, 16, (batch, width), generator=generator)
    drafts = torch.randint(0, 16, (batch, depth), generator=generator)
    return SimpleNamespace(
        features={"head_hidden": head_hidden},
        active=active,
        candidates=candidates,
        drafts=drafts,
    )


def test_t066_confidence_bias_and_temperature_numerical_parity(monkeypatch):
    batch, width, hidden, rank = 2, 4, 6, 4
    depth = width - 1
    generator = torch.Generator().manual_seed(7)
    embed_weight = torch.randn((16, rank), generator=generator).bfloat16()
    weight = (torch.randn((1, hidden + rank), generator=generator) * 0.2).bfloat16()
    bias = torch.tensor([0.375], dtype=torch.float32)
    temperature = torch.tensor([0.5, 1.5, 2.0, 9.0, 9.0], dtype=torch.float32)
    proposal = _proposal(batch=batch, width=width, hidden=hidden, seed=11)

    confidence = _prepared_confidence(
        monkeypatch,
        weight=weight,
        embed_weight=embed_weight,
        bias=bias,
        temperature=temperature,
        batch=batch,
        width=width,
        hidden=hidden,
    )
    actual = confidence(proposal)
    assert tuple(actual.shape) == (batch, depth)

    def reference(proposal, *, bias, temperature):
        preceding = torch.cat(
            (
                torch.where(
                    proposal.active[:, None], proposal.candidates[:, :1], 0
                ),
                proposal.drafts[:, :depth - 1],
            ),
            dim=1,
        )
        embedded = embed_weight[preceding.reshape(-1)].view(batch, depth, -1)
        hidden_rows = proposal.features["head_hidden"][:, :depth]
        features = torch.cat((hidden_rows, embedded), dim=-1).to(weight.dtype)
        logits = F.linear(
            features.view(batch * depth, -1).float(),
            weight.float(),
            None if bias is None else bias.float(),
        ).view(batch, depth)
        if temperature is None:
            return logits.sigmoid()
        return (logits.float() / temperature[:depth]).clamp(-60.0, 60.0).sigmoid()

    torch.testing.assert_close(
        actual,
        reference(proposal, bias=bias, temperature=temperature),
        rtol=0,
        atol=1e-6,
    )

    # Missing optional tensors retain the legacy sigmoid(logits) contract.
    plain = _prepared_confidence(
        monkeypatch,
        weight=weight,
        embed_weight=embed_weight,
        bias=None,
        temperature=None,
        batch=batch,
        width=width,
        hidden=hidden,
    )
    plain_actual = plain(proposal)
    torch.testing.assert_close(
        plain_actual,
        reference(proposal, bias=None, temperature=None),
        rtol=0,
        atol=1e-6,
    )
    assert not torch.equal(actual, plain_actual)

    # Per-step temperature applies independently to each draft depth index.
    shifted_temperature = temperature.clone()
    shifted_temperature[1] = 0.75
    shifted = _prepared_confidence(
        monkeypatch,
        weight=weight,
        embed_weight=embed_weight,
        bias=bias,
        temperature=shifted_temperature,
        batch=batch,
        width=width,
        hidden=hidden,
    )(proposal)
    torch.testing.assert_close(shifted[:, [0, 2]], actual[:, [0, 2]], rtol=0, atol=0)
    assert not torch.equal(shifted[:, 1], actual[:, 1])


@pytest.mark.parametrize(
    "bad_temperature",
    [
        torch.tensor([0.0, 1.0, 1.0]),
        torch.tensor([-1.0, 1.0, 1.0]),
        torch.tensor([float("nan"), 1.0, 1.0]),
        torch.tensor([float("inf"), 1.0, 1.0]),
        torch.tensor([1.0]),
        torch.tensor([[1.0, 1.0, 1.0]]),
        torch.tensor(1.0),
    ],
)
def test_t066_confidence_invalid_temperature_rejected(monkeypatch, bad_temperature):
    batch, width, hidden, rank = 1, 4, 4, 2
    weight = torch.zeros((1, hidden + rank), dtype=torch.bfloat16)
    embed_weight = torch.zeros((8, rank), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="confidence temperature"):
        _prepared_confidence(
            monkeypatch,
            weight=weight,
            embed_weight=embed_weight,
            bias=None,
            temperature=bad_temperature,
            batch=batch,
            width=width,
            hidden=hidden,
        )


def test_t066_confidence_causal_allocation_contract(monkeypatch):
    batch, width, hidden, rank = 1, 4, 6, 4
    depth = width - 1
    # Zero projection weight + constant bias gives deterministic logits=0.375;
    # per-step temperatures [0.5, 1.0, 2.0] exercise the non-unit path.
    weight = torch.zeros((1, hidden + rank), dtype=torch.bfloat16)
    embed_weight = torch.zeros((8, rank), dtype=torch.bfloat16)
    bias = torch.tensor([0.375], dtype=torch.float32)
    temperature = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)
    proposal = _proposal(batch=batch, width=width, hidden=hidden, seed=3)
    proposal.features["head_hidden"].zero_()
    proposal.candidates.zero_()
    proposal.drafts.zero_()

    confidence = _prepared_confidence(
        monkeypatch,
        weight=weight,
        embed_weight=embed_weight,
        bias=bias,
        temperature=temperature,
        batch=batch,
        width=width,
        hidden=hidden,
    )
    probabilities = confidence(proposal)
    expected = (
        (torch.full((batch, depth), 0.375) / temperature)
        .clamp(-60.0, 60.0)
        .sigmoid()
    )
    torch.testing.assert_close(probabilities, expected, rtol=0, atol=1e-6)
    row = probabilities[0].tolist()
    assert all(0.0 <= p <= 1.0 for p in row)

    # The biased/tempered DSpark confidence admits two prefixes at threshold 0.4;
    # dropping bias/temperature would yield unit logits and admit only one.
    assert causal_prefix(row, 0.4) == 2
    assert causal_prefix([0.5, 0.5, 0.5], 0.4) == 1
    # Causal contract: changing a confidence after the stop point cannot alter
    # the admitted prefix length.
    assert causal_prefix([0.9, 0.8, 0.05, 1.0], 0.5) == 2
    assert causal_prefix([0.9, 0.8, 0.05, 0.0], 0.5) == 2
    # Frontier allocation with budget=1 consumes only each row's position 0;
    # future positions cannot influence earlier admission order/tie-break.
    base_rows = [[0.9, 0.1, 0.1], [0.8, 0.9, 0.9]]
    changed_future = [[0.9, 1.0, 1.0], [0.8, 0.0, 0.0]]
    assert allocate_draft_budget(base_rows, 1) == allocate_draft_budget(changed_future, 1)
    # Full-depth allocation of the DSpark-produced row is valid and deterministic.
    counts = allocate_draft_budget([row], budget=2)
    assert counts == (2,)
    assert sum(counts) == 2


def test_t066_confidence_temperature_retains_weight_provenance_and_records_numeric_storage(
    monkeypatch,
):
    from ignition.preparation.tensor_metadata import NumericStorage

    batch, width, hidden, rank = 1, 4, 6, 4
    depth = width - 1
    embed_weight = torch.ones((8, rank), dtype=torch.bfloat16)
    weight = torch.zeros((1, hidden + rank), dtype=torch.bfloat16)
    weight_temp = torch.tensor([0.5, 1.25, 2.0, 4.0], dtype=torch.float32)

    with NumericStorage() as numeric:
        confidence = _prepared_confidence(
            monkeypatch,
            weight=weight,
            embed_weight=embed_weight,
            bias=None,
            temperature=weight_temp,
            batch=batch,
            width=width,
            hidden=hidden,
        )
        recorded_ranges = numeric.ranges()

    assert confidence.temperature is not None
    assert confidence.temperature.shape == (depth,)
    assert confidence.temperature.dtype == torch.float32
    assert confidence.temperature.device == embed_weight.device
    # Direct @weight_container slice retains exact backing storage and data_ptr().
    assert confidence.temperature.data_ptr() == weight_temp.data_ptr()
    assert confidence.temperature.untyped_storage().data_ptr() == weight_temp.untyped_storage().data_ptr()
    expected_span = (
        confidence.temperature.data_ptr(),
        confidence.temperature.data_ptr() + confidence.temperature.nbytes,
    )
    assert any(start <= expected_span[0] and expected_span[1] <= end for start, end in recorded_ranges)

    # Meta tensor path retains slice and skips numeric registration without error.
    meta_embed = torch.empty((8, rank), dtype=torch.bfloat16, device="meta")
    meta_weight = torch.empty((1, hidden + rank), dtype=torch.bfloat16, device="meta")
    meta_temp = torch.empty((4,), dtype=torch.float32, device="meta")
    with NumericStorage() as meta_numeric:
        meta_conf = _prepared_confidence(
            monkeypatch,
            weight=meta_weight,
            embed_weight=meta_embed,
            bias=None,
            temperature=meta_temp,
            batch=batch,
            width=width,
            hidden=hidden,
        )
        assert meta_numeric.ranges() == []
    assert meta_conf.temperature is not None
    assert meta_conf.temperature.is_meta
    assert meta_conf.temperature.shape == (depth,)
    assert meta_conf.temperature.dtype == torch.float32


def test_t066_confidence_temperature_tuple_materializes_in_init_without_call_to_device(
    monkeypatch,
):
    import ast
    import inspect
    import textwrap

    batch, width, hidden, rank = 1, 3, 6, 4
    depth = width - 1
    embed_weight = torch.ones((8, rank), dtype=torch.bfloat16)
    weight = torch.zeros((1, hidden + rank), dtype=torch.bfloat16)
    bias = torch.tensor([0.5], dtype=torch.float32)

    confidence = _prepared_confidence(
        monkeypatch,
        weight=weight,
        embed_weight=embed_weight,
        bias=bias,
        temperature=(1.25, 1.5),
        batch=batch,
        width=width,
        hidden=hidden,
    )
    assert isinstance(confidence.temperature, torch.Tensor)
    assert confidence.temperature.device == embed_weight.device
    assert confidence.temperature.dtype == torch.float32
    torch.testing.assert_close(
        confidence.temperature,
        torch.tensor([1.25, 1.5], dtype=torch.float32),
        rtol=0,
        atol=0,
    )

    # Verify zero `.to(device=...)` calls and zero `.to(...)` calls on temperature inside __call__.
    call_src = textwrap.dedent(inspect.getsource(PreparedDraftConfidence.__call__))
    call_ast = ast.parse(call_src)
    for node in ast.walk(call_ast):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            assert not any(kw.arg == "device" for kw in node.keywords), (
                "PreparedDraftConfidence.__call__ must not perform .to(device=...) transfers"
            )
            assert not (isinstance(node.func.value, ast.Name) and node.func.value.id == "temperature"), (
                "PreparedDraftConfidence.__call__ must not call temperature.to(...)"
            )

    proposal = _proposal(batch=batch, width=width, hidden=hidden, seed=19)
    proposal.features["head_hidden"].zero_()
    proposal.candidates.zero_()
    proposal.drafts.zero_()

    orig_to = torch.Tensor.to
    temp_ptr = confidence.temperature.data_ptr()
    observed_device_transfers = []

    def _spy_to(self, *args, **kwargs):
        if self.data_ptr() == temp_ptr:
            observed_device_transfers.append(("temperature.to", args, kwargs))
        if "device" in kwargs or any(isinstance(a, (torch.device, str)) for a in args):
            observed_device_transfers.append(("device.to", args, kwargs))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _spy_to)
    actual = confidence(proposal)
    assert observed_device_transfers == []
    expected = (
        (torch.full((batch, depth), 0.5) / torch.tensor([1.25, 1.5], dtype=torch.float32))
        .clamp(-60.0, 60.0)
        .sigmoid()
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)

    # Non-FP32 tensor input also materializes as float32 on embedding.device in __init__.
    bf16_temp = torch.tensor([1.25, 1.5, 2.0], dtype=torch.bfloat16)
    monkeypatch.setattr(torch.Tensor, "to", orig_to)
    bf16_conf = _prepared_confidence(
        monkeypatch,
        weight=weight,
        embed_weight=embed_weight,
        bias=bias,
        temperature=bf16_temp,
        batch=batch,
        width=width,
        hidden=hidden,
    )
    assert bf16_conf.temperature.dtype == torch.float32
    assert bf16_conf.temperature.device == embed_weight.device
    torch.testing.assert_close(bf16_conf(proposal), expected, rtol=0, atol=1e-6)
