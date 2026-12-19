# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T069 / DSF-B069: Prompt-logprob MXFP8 scoring binds the shared ScratchArena."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import prompt_logprobs, vocabulary
from ignition.preparation.scratch import ScratchArena


class _FakeQuantizedProjection:
    created = []

    def __init__(self, source, weight, output, **kwargs):
        self.source = source
        self.weight = weight
        self.output = output
        self.kwargs = kwargs
        self.workspace = kwargs.get("workspace")
        self.__class__.created.append(self)

    def functional(self, *, session):
        return self

    def __call__(self, source):
        return self.output


class _FakeReduction:
    observed = []

    def __init__(self, logits, *args, **kwargs):
        self.logits = logits
        self.__class__.observed.append(self)

    def functional(self, *, session):
        return self

    def __call__(self, logits):
        self.last = logits


@pytest.mark.parametrize("logits_dtype,shared_mxfp8_head", [
    (torch.float32, True),
    (torch.bfloat16, False),
], ids=["widened-fp32-shared-head", "direct-bf16-quantized-head"])
def test_t069_prompt_scoring_projection_binds_shared_workspace(
    monkeypatch, logits_dtype, shared_mxfp8_head
):
    _FakeQuantizedProjection.created.clear()
    _FakeReduction.observed.clear()
    monkeypatch.setattr(prompt_logprobs, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(vocabulary, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(prompt_logprobs, "PreparedPromptReduction", _FakeReduction)

    arena = ScratchArena("cpu")
    device = torch.device("cpu")
    config = SimpleNamespace(prompt_logprobs=True, prefill_chunk_size=129)
    buffers = {}
    frame = torch.zeros(1, dtype=torch.int32)
    scoring = prompt_logprobs.PromptScoring.allocate(
        config, device, buffers, frame=frame, workspace=arena
    )
    assert scoring is not None
    source = torch.zeros((129, 128), dtype=torch.bfloat16)
    weight = SimpleNamespace(out_features=64) if shared_mxfp8_head else SimpleNamespace(out_features=64)
    operation = scoring.prepare(
        source, weight, vocabulary=64, session=None, coordinator=None,
        name="prompt-head", logits_dtype=logits_dtype,
    )
    assert len(_FakeQuantizedProjection.created) == 3
    assert all(projection.workspace is arena for projection in _FakeQuantizedProjection.created), (
        "prompt-logprob per-tile QuantizedProjection must bind the shared ScratchArena; "
        f"got {[p.workspace for p in _FakeQuantizedProjection.created]!r}"
    )
    operation(source)
    assert len(_FakeReduction.observed) == 3
    scoring.close()
