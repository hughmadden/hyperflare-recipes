# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for valid_vocabulary masking and framing validation."""

import pytest
import torch

from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import DeviceRequestState, ERROR, RequestAdmission, RUNNING
from hyperflare_recipes.components.speculation import (
    INVALID_SPECULATION,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    SpeculativeAcceptance,
    SpeculativeRngState,
)


class _NoLogprobs:
    def prepare(self):
        pass

    def functional(self, *, session=None, dynamic_inputs=False):
        return self

    def __call__(self):
        pass

    def run(self, logits, *, slots=None, generations=None, live_rows=None):
        pass


def _make_state(*, vocab_size=32, capacity=4, slot=1, top_k=0, temperature=1.0, pending=3):
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab_size, capacity=capacity)
    state.admit(
        slot,
        RequestAdmission(generation=5, seed=101, max_new_tokens=16, temperature=temperature, top_k=top_k, top_p=1.0),
        [1, 2],
        consumed_tokens=2,
    )
    state.generated_tokens[slot] = 1
    state.pending_token[slot] = pending
    state.histogram[slot, pending] = 1
    state.rng_counter[slot] = 1
    return state


@pytest.mark.parametrize("bad_vocab", [0, -1, 33, True, 16.0])
def test_distributions_reject_invalid_valid_vocabulary(bad_vocab):
    state = _make_state(vocab_size=32)
    logits = torch.zeros((1, 4, 32), dtype=torch.float32)
    slots = torch.tensor([1], dtype=torch.int32)
    generations = torch.tensor([5], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    candidates = torch.tensor([[3, 4, 5]], dtype=torch.int64)
    with pytest.raises(ValueError, match="valid_vocabulary"):
        PreparedSpeculativeDistributions(
            logits, state, slots, generations, live_rows, candidates, valid_vocabulary=bad_vocab,
        )


@pytest.mark.parametrize("top_k,expected_packed", [(0, 20), (28, 20), (12, 12)])
def test_distributions_mask_padding_logits_and_clamp_top_k(top_k, expected_packed):
    vocab_size, valid_vocab = 32, 20
    state = _make_state(vocab_size=vocab_size, top_k=top_k, temperature=1.0)
    logits = torch.linspace(-2.0, 2.0, vocab_size, dtype=torch.float32).repeat(1, 3, 1).contiguous()
    # Poison the padded tail [valid_vocab : vocab_size] with +1e6 and NaN.
    logits[:, :, valid_vocab : valid_vocab + 6] = 1e6
    logits[:, :, valid_vocab + 6 :] = float("nan")
    expected_max = logits[0, 0, :valid_vocab].max().item()

    slots = torch.tensor([1], dtype=torch.int32)
    generations = torch.tensor([5], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    candidates = torch.tensor([[3, 4]], dtype=torch.int64)

    dist = PreparedSpeculativeDistributions(
        logits, state, slots, generations, live_rows, candidates, valid_vocabulary=valid_vocab,
    )
    dist.prepare_scores()

    assert dist.valid.tolist() == [[True, True, True]]
    assert torch.allclose(dist.maximum, torch.full((1, 3), expected_max))
    assert torch.isfinite(dist.maximum).all()
    assert torch.all(torch.isneginf(dist.scores[:, :, valid_vocab:]))
    assert torch.allclose(dist.scores[:, :, :valid_vocab], logits[:, :, :valid_vocab])
    assert dist.packed_top_k.tolist() == [expected_packed, expected_packed, expected_packed]


def test_distributions_keep_valid_range_nan_and_reject_oob_candidate_prefix():
    vocab_size, valid_vocab = 32, 20
    state = _make_state(vocab_size=vocab_size)
    logits = torch.zeros((1, 3, vocab_size), dtype=torch.float32)
    logits[0, 1, 5] = float("nan")
    logits[:, :, valid_vocab:] = 1e6
    slots = torch.tensor([1], dtype=torch.int32)
    generations = torch.tensor([5], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    # Column 0 has prefix=0 (ignores candidates), column 1 uses candidate 0 (valid),
    # column 2 uses candidate 1 (out of valid_vocabulary range).
    candidates = torch.tensor([[4, valid_vocab]], dtype=torch.int64)

    dist = PreparedSpeculativeDistributions(
        logits, state, slots, generations, live_rows, candidates, valid_vocabulary=valid_vocab,
    )
    dist.prepare_scores()

    assert dist.valid.tolist() == [[True, False, False]]
    assert dist.maximum[0, 0].item() == 0.0
    assert torch.isnan(dist.maximum[0, 1])
    assert dist.maximum[0, 2].item() == 0.0
    assert torch.all(torch.isneginf(dist.scores[:, :, valid_vocab:]))


@pytest.mark.parametrize("bad_vocab", [0, -1, 33, True, 16.0])
def test_commit_rejects_invalid_valid_vocabulary(bad_vocab):
    state = _make_state(vocab_size=32)
    slots = torch.tensor([1], dtype=torch.int32)
    generations = torch.tensor([5], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    inputs = torch.tensor([[3, 4, 5, 6]], dtype=torch.int64)
    acceptance = SpeculativeAcceptance.allocate(1, 4, "cpu")
    completion = CompletionOutputs.allocate((2, 4, 24), device="cpu")
    with pytest.raises(ValueError, match="valid_vocabulary"):
        PreparedSpeculativeCommit(
            state, acceptance, inputs, slots, generations, live_rows, completion,
            torch.tensor([0], dtype=torch.int32), torch.tensor([11], dtype=torch.int64),
            logprobs=_NoLogprobs(), valid_vocabulary=bad_vocab,
        )


def test_commit_propagates_valid_vocabulary_to_default_logprobs():
    state = _make_state(vocab_size=32)
    slots = torch.tensor([1], dtype=torch.int32)
    generations = torch.tensor([5], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    inputs = torch.tensor([[3, 4, 5, 6]], dtype=torch.int64)
    logits = torch.zeros((1, 4, 32), dtype=torch.float32)
    acceptance = SpeculativeAcceptance.allocate(1, 4, "cpu")
    completion = CompletionOutputs.allocate((2, 4, 24), device="cpu")
    commit = PreparedSpeculativeCommit(
        state, acceptance, inputs, slots, generations, live_rows, completion,
        torch.tensor([0], dtype=torch.int32), torch.tensor([11], dtype=torch.int64),
        logits=logits, valid_vocabulary=20,
    )
    assert commit.valid_vocabulary == 20
    assert commit.logprobs is not None
    assert commit.logprobs.valid_vocabulary == 20


def _commit_valid_vocab_fixture(*, width=4, vocab_size=32, valid_vocabulary=20, pending=3, functional=False):
    state = _make_state(vocab_size=vocab_size, pending=pending)
    slots = torch.tensor([1], dtype=torch.int32)
    generations = torch.tensor([5], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    inputs = torch.arange(pending, pending + width, dtype=torch.int64).unsqueeze(0)
    acceptance = SpeculativeAcceptance.allocate(1, width, "cpu")
    acceptance.token_ids.copy_(torch.tensor([[4, 5, 6, 7]], dtype=torch.int64))
    acceptance.proposed_count.fill_(2)
    acceptance.accepted_drafts.fill_(1)
    acceptance.offered_drafts.fill_(width - 1)
    acceptance.valid.fill_(True)
    acceptance.rng_increment.fill_(1)
    completion = CompletionOutputs.allocate((2, 4, 24), device="cpu")
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    rng.generation[1] = 5
    rng.target_offset[1] = 24
    commit = PreparedSpeculativeCommit(
        state, acceptance, inputs, slots, generations, live_rows, completion,
        torch.tensor([0], dtype=torch.int32), torch.tensor([11], dtype=torch.int64),
        logprobs=_NoLogprobs(), rng=rng, valid_vocabulary=valid_vocabulary,
    )
    commit.prepare()
    if functional:
        commit.functional()
    return state, acceptance, inputs, completion, commit


@pytest.mark.parametrize("functional", [False, True])
def test_commit_accepts_in_range_and_ignores_oob_inactive_tail(functional):
    state, acceptance, inputs, completion, commit = _commit_valid_vocab_fixture(functional=functional)
    # Columns >= proposed_count (2, 3) are outside the active proposal.
    acceptance.token_ids[0, 2] = 25
    inputs[0, 3] = 26
    result = (
        commit(torch.zeros((1, 4, 32)), acceptance=acceptance, inputs=inputs)
        if functional
        else commit()
    )
    assert result.emitted_count.tolist() == [2]
    assert state.status[1].item() == RUNNING
    assert state.error_code[1].item() == 0
    assert state.pending_token[1].item() == 5


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("violation", ["pending_oob", "emitted_oob", "input_oob"])
def test_commit_rejects_oob_valid_vocabulary_tokens(functional, violation):
    pending = 20 if violation == "pending_oob" else 3
    state, acceptance, inputs, completion, commit = _commit_valid_vocab_fixture(
        pending=pending, functional=functional,
    )
    if violation == "pending_oob":
        inputs[0, 0] = 20
        acceptance.token_ids.copy_(torch.tensor([[4, 5, 6, 7]], dtype=torch.int64))
    elif violation == "emitted_oob":
        acceptance.token_ids[0, 1] = 20
    else:
        inputs[0, 1] = 20
        acceptance.token_ids[0, 0] = 20

    result = (
        commit(torch.zeros((1, 4, 32)), acceptance=acceptance, inputs=inputs)
        if functional
        else commit()
    )
    assert result.emitted_count.tolist() == [0]
    assert state.status[1].item() == ERROR
    assert state.error_code[1].item() == INVALID_SPECULATION
    assert completion.records[0, 1, 5:7].tolist() == [ERROR, INVALID_SPECULATION]
