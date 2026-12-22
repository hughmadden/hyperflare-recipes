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


def test_speculative_distributions_temperature_zero_greedy_cpu_interpreter():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "speculative_greedy"],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _run_speculative_greedy_check():
    import functools

    import torch
    import triton
    import triton.language as tl
    from triton.runtime.interpreter import TensorHandle

    import hyperflare_recipes.components.speculation as sp
    from hyperflare_recipes.components.probability_normalization import PreparedProbabilityNormalization
    from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
    from ignition.components.sampling import RUNNING, DeviceRequestState

    def _cpu_log1p(x):
        if hasattr(x, "handle"):
            return tl.tensor(TensorHandle(np.log1p(x.handle.data).astype(np.float32), x.handle.dtype), x.type)
        if isinstance(x, TensorHandle):
            return TensorHandle(np.log1p(x.data).astype(np.float32), x.dtype)
        return np.log1p(np.asarray(x, dtype=np.float32)).astype(np.float32)

    import numpy as np

    sp.tl.extra.cuda.libdevice.log1p = _cpu_log1p

    batch, width, vocab = 6, 1, 16
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=8)
    state.status[:batch] = RUNNING
    state.generation[:batch] = 7
    state.histogram.zero_()
    state.grammar_enabled.zero_()
    state.grammar_mask.zero_()
    state.top_k[:batch] = 0
    state.parameters[:batch] = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    state.parameters[5, 0] = 1.0
    logits = torch.full((batch, width, vocab), -1.0, dtype=torch.float32)
    # Row 0: temperature 0 tie -> lowest token id (2).
    logits[0, 0, 2] = 3.0
    logits[0, 0, 3] = 3.0
    logits[0, 0, 4] = 2.0
    # Row 1: temperature 0 presence penalty removes the lower-token tie winner (1 -> 2).
    logits[1, 0, 1] = 2.0
    logits[1, 0, 2] = 2.0
    state.histogram[1, 1] = 1
    state.parameters[1, 4] = 1.0
    # Row 2: temperature 0 grammar mask forces allowed token 5 over higher logit token 3.
    logits[2, 0, 3] = 5.0
    logits[2, 0, 5] = 1.0
    state.grammar_enabled[2] = 1
    state.grammar_mask[2, 5 // 32] |= 1 << (5 % 32)
    # Row 3: temperature 0 all masked -> fail closed.
    state.grammar_enabled[3] = 1
    # Row 4: temperature 0 NaN allowed logit -> fail closed.
    logits[4, 0, 4] = float("nan")
    # Row 5: temperature 1.0 retains the ordinary stochastic logits.
    logits[5, 0] = torch.tensor(
        [0.0, 2.0, 1.0, -1.0, 0.5, -0.5, 0.25, 1.5, -2.0, 0.75, -0.25, 0.0, 0.1, -0.1, 0.3, -0.3],
        dtype=torch.float32,
    )
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 7, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.zeros((batch, 1), dtype=torch.int64)

    # Python reference path in PreparedSpeculativeDistributions.
    reference = PreparedSpeculativeDistributions(logits, state, slots, generations, live_rows, candidates)
    reference.prepare_scores()
    reference_scores = reference.scores.clone()
    reference_maximum = reference.maximum.clone()
    reference_valid = reference.valid.clone()

    # Triton distribution kernels executed under TRITON_INTERPRET=1.
    blocks = triton.cdiv(vocab, sp._SCORE_BLOCK)
    block_count = max(16, triton.next_power_of_2(blocks))
    scores = torch.empty((batch, width, vocab), dtype=torch.float32)
    block_max = torch.empty((batch * width, blocks), dtype=torch.float32)
    block_argmax = torch.empty((batch * width, blocks), dtype=torch.int32)
    greedy_argmax = torch.empty((batch * width,), dtype=torch.int32)
    maximum = torch.empty((batch, width), dtype=torch.float32)
    valid = torch.empty((batch, width), dtype=torch.bool)
    packed_top_k = torch.empty((batch * width,), dtype=torch.int32)
    packed_top_p = torch.empty((batch * width,), dtype=torch.float32)
    sp._target_scores_kernel[(batch * width, blocks)](
        logits, state.histogram, candidates, slots, state.parameters,
        state.grammar_mask, state.grammar_enabled,
        slots, slots, slots, slots, state.grammar_mask,
        scores, block_max, block_argmax,
        state.histogram.stride(0), state.grammar_mask.stride(0), 0,
        candidates.stride(0), batch * width,
        CAPACITY=state.capacity, WIDTH=width, V=vocab,
        PREFIX_OFFSET=0, MAX_PREFIX=0,
        HAS_3D_GRAMMAR=False, HAS_TOKEN_LIMITS=False, HAS_SAMPLE_INDICES=False,
        HAS_ASYNC_GRAMMAR=False, HAS_ROW_OFFSETS=False,
        MAX_PACKED_ROWS=1, ASYNC_MASK_WORDS=1, MAX_MASK_ROWS=1,
        COL_OFFSET=0, TOTAL_WIDTH=width,
        BLOCK=sp._SCORE_BLOCK, BLOCKS=blocks, enable_fp_fusion=False,
    )
    sp._target_scores_finish[(batch * width,)](
        block_max, block_argmax, greedy_argmax, candidates, slots, generations, live_rows,
        state.generation, state.status, state.top_k, state.parameters,
        state.grammar_enabled, slots, slots,
        maximum, valid, packed_top_k, packed_top_p,
        candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
        WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=0,
        HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0, HAS_TOKEN_LIMITS=False,
        BLOCKS=blocks, BLOCK_COUNT=block_count, RUNNING_STATE=RUNNING,
        COL_OFFSET=0, TOTAL_WIDTH=width,
    )
    sp._target_greedy_one_hot_kernel[(batch * width, blocks)](
        scores, greedy_argmax, V=vocab, BLOCK=sp._SCORE_BLOCK,
    )

    def _nan_equal(actual, expected):
        assert torch.equal(actual.isnan(), expected.isnan())
        finite = ~expected.isnan()
        assert torch.equal(actual[finite], expected[finite])

    # Triton and Python reference paths match bit-for-bit (including NaN failure rows).
    _nan_equal(scores, reference_scores)
    _nan_equal(maximum, reference_maximum)
    assert torch.equal(valid, reference_valid)
    assert greedy_argmax.tolist() == [2, 2, 5, -1, -1, -1]
    assert packed_top_k.tolist() == [vocab] * batch

    for row, winner in ((0, 2), (1, 2), (2, 5)):
        expected = torch.full((vocab,), -torch.inf)
        expected[winner] = 0.0
        assert torch.equal(reference_scores[row, 0], expected)
        assert reference_maximum[row, 0].item() == 0.0
        assert bool(reference_valid[row, 0].item()) is True
    # Raw row-1 tie would pick token 1; the presence penalty must move the winner to token 2.
    assert reference_scores[1, 0, 1].item() == -torch.inf
    assert reference_scores[1, 0, 2].item() == 0.0
    # All-masked and NaN rows fail closed.
    assert torch.isneginf(reference_maximum[3, 0])
    assert bool(reference_valid[3, 0].item()) is False
    assert torch.isneginf(reference_scores[3, 0]).all()
    assert torch.isnan(reference_maximum[4, 0])
    assert bool(reference_valid[4, 0].item()) is False
    # Temperature 1.0 keeps the original logits and finite maximum.
    torch.testing.assert_close(reference_scores[5, 0], logits[5, 0], rtol=0.0, atol=0.0)
    assert reference_maximum[5, 0].item() == 2.0
    assert bool(reference_valid[5, 0].item()) is True
    assert int(torch.isfinite(reference_scores[5, 0]).sum().item()) == vocab

    # Downstream softmax/filtering of the greedy scores is an exact one-hot distribution.
    masked_invalid = torch.where(
        valid[:, :, None],
        scores,
        torch.where(
            torch.arange(vocab)[None, None, :] == 0,
            torch.zeros((), dtype=torch.float32),
            torch.full((), -torch.inf, dtype=torch.float32),
        ),
    )
    probabilities = torch.softmax(masked_invalid.float(), dim=-1)
    for row, winner in ((0, 2), (1, 2), (2, 5)):
        expected = torch.zeros((vocab,))
        expected[winner] = 1.0
        assert torch.equal(probabilities[row, 0], expected)
    reference_t1 = torch.softmax(masked_invalid[5, 0].float(), dim=-1)
    torch.testing.assert_close(reference_t1, torch.softmax(logits[5, 0].float(), dim=-1), rtol=0.0, atol=0.0)
    normalized = torch.empty_like(probabilities)
    normalization_valid = valid.clone()
    norm = PreparedProbabilityNormalization(normalized, normalization_valid)
    norm(probabilities, state.parameters[slots.long()])
    for row, winner in ((0, 2), (1, 2), (2, 5)):
        expected = torch.zeros((vocab,))
        expected[winner] = 1.0
        assert torch.equal(normalized[row, 0], expected)
        assert bool(normalization_valid[row, 0].item()) is True
    assert bool(normalization_valid[3, 0].item()) is False
    assert bool(normalization_valid[4, 0].item()) is False
    torch.testing.assert_close(normalized[5, 0], reference_t1, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "speculative_greedy":
        _run_speculative_greedy_check()
    else:
        _run_markov_greedy_check()
