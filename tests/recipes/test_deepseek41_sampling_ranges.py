# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 sampling ranges and temperature-zero proposal behavior on CPU."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

from ignition.declaration import SamplingRange
from hyperflare_recipes.components.vocabulary_sampling import sampling_policy_uses_filters
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE


EXPECTED_RANGES = {
    "temperature": (0.0, 2.0),
    "top_p": (0.01, 1.0),
    "top_k": (-1, 100000),
    "min_p": (0.0, 1.0),
    "repetition_penalty": (1.0, 1.1),
    "presence_penalty": (-2.0, 2.0),
    "frequency_penalty": (-2.0, 2.0),
}


def test_deepseek41_sampling_defaults_and_ranges():
    defaults = RECIPE.sampling_defaults
    assert defaults.temperature == 1.0
    assert defaults.top_p == 1.0
    assert defaults.top_k == -1
    assert defaults.min_p == 0.0
    assert defaults.repetition_penalty == 1.0
    assert defaults.presence_penalty == 0.0
    assert defaults.frequency_penalty == 0.0
    assert {name: (bounds.min, bounds.max) for name, bounds in defaults.ranges.items()} == EXPECTED_RANGES
    assert sampling_policy_uses_filters(defaults) is True

    for name, (low, high) in EXPECTED_RANGES.items():
        for value in (low, high):
            updated = replace(defaults, **{name: value}, ranges={})
            assert getattr(updated, name) == value
            constrained = replace(defaults, **{name: value})
            assert getattr(constrained, name) == value
    with pytest.raises(ValueError, match="invalid sampling range for temperature"):
        replace(defaults, temperature=2.5)
    with pytest.raises(ValueError, match="invalid sampling range for top_p"):
        replace(defaults, top_p=0.005)
    with pytest.raises(ValueError, match="invalid sampling range for top_k"):
        replace(defaults, top_k=100001)
    with pytest.raises(ValueError, match="invalid"):
        replace(defaults, min_p=-0.1)
    with pytest.raises(ValueError, match="invalid sampling range for repetition_penalty"):
        replace(defaults, repetition_penalty=1.2)
    with pytest.raises(ValueError, match="invalid sampling range for presence_penalty"):
        replace(defaults, presence_penalty=2.5)
    with pytest.raises(ValueError, match="invalid sampling range for frequency_penalty"):
        replace(defaults, frequency_penalty=-2.5)


@pytest.mark.parametrize(("temperature", "top_k"), [(0.0, 1), (0.7, 1), (1.0, -1)])
def test_deepseek41_sampling_range_accepts_requested_values(temperature, top_k):
    updated = replace(RECIPE.sampling_defaults, temperature=temperature, top_k=top_k)
    assert updated.temperature == temperature
    assert updated.top_k == top_k
    if temperature == 0.0:
        assert updated.as_dict()["temperature"] == 0.0
        # The declaration accepts exact zero; sampling.py RequestAdmission still rejects it.
        assert sampling_policy_uses_filters(updated) is True
    if top_k == 1:
        assert updated.as_dict()["top_k"] == 1


def test_markov_proposal_temperature_zero_greedy_cpu_interpreter():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _run_markov_greedy_check():
    import functools

    import numpy as np
    import torch
    import triton
    import triton.language as tl
    from triton.runtime.interpreter import TensorHandle

    import hyperflare_recipes.components.markov_sampling as ms
    from ignition.components.sampling import DeviceRequestState, RUNNING

    def _cpu_log1p(x):
        if hasattr(x, "handle"):
            return tl.tensor(TensorHandle(np.log1p(x.handle.data).astype(np.float32), x.handle.dtype), x.type)
        if isinstance(x, TensorHandle):
            return TensorHandle(np.log1p(x.data).astype(np.float32), x.dtype)
        return np.log1p(np.asarray(x, dtype=np.float32)).astype(np.float32)

    ms.libdevice.log1p = _cpu_log1p

    class _Launch:
        def __init__(self, op):
            self.op = op

        def __getitem__(self, grid):
            return functools.partial(self.op.kernel[grid], **self.op.options)

    class _Op:
        def __init__(self, kernel, args, grid, options):
            self.kernel, self.args, self.grid, self.options = kernel, args, grid, options
            self.compiled = _Launch(self)

        def __call__(self):
            self.compiled[self.grid](*self.args)

    original_prepare = ms.prepare_triton
    ms.prepare_triton = lambda kernel, args, grid, **options: _Op(kernel, args, grid, options)
    try:
        batch, depth, vocab, rank = 1, 2, 16, 64
        state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
        state.status.fill_(RUNNING)
        state.generation.fill_(7)
        state.seed.fill_(11)
        state.histogram.zero_()
        state.grammar_enabled.zero_()
        state.grammar_mask.zero_()
        state.top_k.fill_(-1)
        slots = torch.zeros((batch,), dtype=torch.int32)
        generations = torch.full((batch,), 7, dtype=torch.int64)
        live = torch.tensor([batch], dtype=torch.int32)
        logits = torch.tensor(
            [[[-1.25, 1.75, 0.5, -0.5, 0.25, 2.0, 0.0, -2.0, 1.0, 0.75, -0.75, 0.125, 1.5, -1.0, 0.375, -1.5],
              [0.6, -0.4, 1.1, -1.3, 0.9, -0.2, 0.3, 1.4, -0.8, 0.05, -1.1, 0.7, -0.6, 0.2, -0.3, 0.8]]],
            dtype=torch.bfloat16,
        )
        embedding = torch.zeros((vocab, rank), dtype=torch.bfloat16)
        head = torch.zeros((vocab, rank), dtype=torch.bfloat16)
        pending = torch.zeros((batch,), dtype=torch.int64)
        offsets = torch.zeros((batch,), dtype=torch.int64)
        greedy_tokens = logits.argmax(-1)

        for temperature in (0.0, 0.7):
            state.parameters.copy_(torch.tensor([[temperature, 1.0, 0.0, 1.0, 0.0, 0.0]]))
            tokens = torch.empty((batch, depth), dtype=torch.int64)
            probabilities = torch.empty((batch, depth, vocab), dtype=torch.float32)
            valid = torch.empty((batch, depth), dtype=torch.bool)
            proposal = ms.PreparedMarkovProposals(
                logits, embedding, head, pending, tokens, probabilities, valid,
                state, slots, generations, live, torch.zeros((batch,), dtype=torch.int64) + 100, offsets,
            )
            proposal.prepare()
            assert valid.all()
            if temperature == 0.0:
                assert torch.equal(tokens, greedy_tokens)
                assert torch.equal(probabilities, torch.nn.functional.one_hot(greedy_tokens, vocab).float())
                rerun_tokens = torch.empty_like(tokens)
                rerun_probabilities = torch.empty_like(probabilities)
                rerun_valid = torch.empty_like(valid)
                rerun = ms.PreparedMarkovProposals(
                    logits, embedding, head, pending, rerun_tokens, rerun_probabilities, rerun_valid,
                    state, slots, generations, live, torch.full((batch,), 999, dtype=torch.int64), offsets,
                )
                rerun.prepare()
                assert torch.equal(rerun_tokens, greedy_tokens)
                assert torch.equal(rerun_probabilities, probabilities)
            else:
                assert probabilities.max(-1).values.lt(1.0).all()
                assert probabilities.gt(0).sum(-1).gt(1).all()
                torch.testing.assert_close(probabilities.sum(-1), torch.ones((batch, depth)))
    finally:
        ms.prepare_triton = original_prepare


if __name__ == "__main__":
    _run_markov_greedy_check()
