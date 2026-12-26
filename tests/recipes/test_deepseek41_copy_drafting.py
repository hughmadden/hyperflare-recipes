# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU coverage for DeepSeek V4.1 Pure Leviathan Point-Mass Copy-Drafting."""

from __future__ import annotations

import ast
import contextlib
import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


def _sm12_gpus(capability, count=4):
    from ignition import planning

    return tuple(
        planning.Gpu(i, "GPU", f"GPU-{i}", 96 << 30, 90 << 30, capability)
        for i in range(count)
    )


def _reference_mul32(left, right):
    mask = 0xFFFFFFFF
    left = left & mask
    right = right & mask
    left_lo = left & 0xFFFF
    left_hi = (left >> 16) & 0xFFFF
    right_lo = right & 0xFFFF
    right_hi = (right >> 16) & 0xFFFF
    low_lo = left_lo * right_lo
    cross = left_lo * right_hi + left_hi * right_lo + (low_lo >> 16)
    low = (low_lo & 0xFFFF) | ((cross & 0xFFFF) << 16)
    high = left_hi * right_hi + (cross >> 16)
    return low & mask, high & mask


def _independent_gumbel_noise(seeds, positions, token_ids):
    seeds_t = torch.as_tensor(seeds, dtype=torch.int64)
    positions_t = torch.as_tensor(positions, dtype=torch.int64)
    tokens_t = torch.as_tensor(token_ids, dtype=torch.int64)
    seed, position, token = torch.broadcast_tensors(seeds_t, positions_t, tokens_t)
    mask = 0xFFFFFFFF
    key0 = seed & mask
    key1 = (seed >> 32) & mask
    c0 = token & mask
    c1 = position & mask
    c2 = (position >> 32) & mask
    c3 = torch.full_like(c0, 0x47554D42)
    for _ in range(10):
        low0, high0 = _reference_mul32(c0, 0xD2511F53)
        low1, high1 = _reference_mul32(c2, 0xCD9E8D57)
        c0, c1, c2, c3 = (
            (high1 ^ c1 ^ key0) & mask,
            low1,
            (high0 ^ c3 ^ key1) & mask,
            low0,
        )
        key0 = (key0 + 0x9E3779B9) & mask
        key1 = (key1 + 0xBB67AE85) & mask
    bits = c0 & mask
    uniform = (
        (bits >> 16).to(torch.float32) * 65536.0
        + (bits & 0xFFFF).to(torch.float32)
        + 0.5
    ) * 2.3283064365386963e-10
    uniform = torch.clamp(uniform, max=0.9999999403953552)
    return -torch.log(-torch.log1p(-uniform))

def _regularized_gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) without SciPy."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        n = 1
        while True:
            term *= x / (a + n)
            total += term
            n += 1
            if abs(term) <= abs(total) * 1e-15 or n > 10000:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))
    b = x + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for n in range(1, 10001):
        an = -n * (n - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h))


def _chi_square_p(observed: torch.Tensor, probabilities: torch.Tensor) -> tuple[float, float]:
    counts = observed.to(torch.float64)
    total = float(counts.sum().item())
    expected = probabilities.to(torch.float64) * total
    chi2 = float(((counts - expected) ** 2 / expected).sum().item())
    df = int(counts.numel()) - 1
    return chi2, _regularized_gamma_q(df / 2.0, chi2 / 2.0)

def _pb_copy_state(capacity=4, vocab=128):
    from ignition.components.sampling import DeviceRequestState, RUNNING

    state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=capacity)
    state.status[:] = RUNNING
    state.generation[:] = 5
    state.consumed_tokens[:] = 10
    state.pending_token[:] = 7
    state.parameters[:] = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    state.top_k[:] = 0
    state.grammar_enabled[:] = 0
    return state


def _pb_set_params(state, row, *, temp=0.0, top_p=1.0, min_p=0.0, repeat=1.0,
                   presence_bits=0, frequency_bits=0, top_k=0):
    tail = torch.tensor([presence_bits, frequency_bits], dtype=torch.int32).view(torch.float32)
    state.parameters[row].copy_(
        torch.cat(
            (
                torch.tensor([temp, top_p, min_p, repeat], dtype=torch.float32),
                tail,
            )
        )
    )
    state.top_k[row] = top_k

def test_copy_drafting_staleness_mask_contract_and_greedy_parity(monkeypatch):
    from google.protobuf.json_format import ParseDict
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from ignition.preparation import contract as c
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.components import packed_speculation, parallel_draft
    from hyperflare_recipes.components.copy_draft import (
        COPY_INPUT_NAMES,
        DEFAULT_COPY_DRAFT_WIDTHS,
        CopyDraftInputs,
        apply_copy_override_to_proposal,
        bind_copy_contract,
        compute_copy_override,
        copy_offered_mask_from_count,
    )
    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from hyperflare_recipes.components.vocabulary_sampling import (
        copy_verify_greedy_cpu,
    )
    from hyperflare_recipes.recipes.deepseek41 import bootstrap, contract, decoder
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        _prepare_speculation_catalog,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, DeepSeek41Parameters

    # 1. CopyDraftInputs allocation shapes, dtypes, initial padding, and buffers.
    allocated = CopyDraftInputs.allocate(4, 63, torch.device("cpu"))
    assert allocated.copy_token_ids.shape == (4, 63)
    assert allocated.copy_token_ids.dtype == torch.int64
    assert allocated.copy_token_ids.eq(-1).all()
    assert allocated.copy_token_count.shape == (4,)
    assert allocated.copy_token_count.dtype == torch.int32
    assert allocated.copy_token_count.eq(0).all()
    assert allocated.copy_consumed_tokens.shape == (4,)
    assert allocated.copy_consumed_tokens.dtype == torch.int64
    assert allocated.copy_consumed_tokens.eq(-1).all()
    assert allocated.copy_generation.shape == (4,)
    assert allocated.copy_generation.dtype == torch.int64
    assert allocated.copy_generation.eq(0).all()
    assert tuple(allocated.buffers()) == COPY_INPUT_NAMES
    assert all(allocated.buffers()[name] is getattr(allocated, name) for name in COPY_INPUT_NAMES)
    assert DEFAULT_COPY_DRAFT_WIDTHS == (16, 32, 64)
    with pytest.raises(ValueError):
        CopyDraftInputs.allocate(0, 63, torch.device("cpu"))
    with pytest.raises(ValueError):
        CopyDraftInputs.allocate(4, 0, torch.device("cpu"))

    # 2. bind_copy_contract attaches all four submission-row copy bindings.
    inputs = {
        "speculative": c.text_inputs("speculative"),
        "mixed": c.text_inputs("mixed"),
        "decode": c.text_inputs("decode"),
    }
    bind_copy_contract(inputs, enabled=False)
    assert all(name not in inputs["speculative"] for name in COPY_INPUT_NAMES)
    bind_copy_contract(inputs, enabled=True)
    expected_bindings = {
        "copy_token_ids": (p.COPY_TOKEN_IDS, -1),
        "copy_token_count": (p.COPY_TOKEN_COUNT, 0),
        "copy_consumed_tokens": (p.COPY_CONSUMED_TOKENS, -1),
        "copy_generation": (p.COPY_GENERATION, 0),
    }
    for kind in ("speculative", "mixed"):
        for name, (source, padding) in expected_bindings.items():
            binding_value = inputs[kind][name]
            assert binding_value["source"] == source
            assert binding_value["indexing"] == p.SUBMISSION_ROW
            assert binding_value["padding"] == padding
    assert all(name not in inputs["decode"] for name in COPY_INPUT_NAMES)
    with pytest.raises(TypeError):
        bind_copy_contract(inputs, enabled=1)

    # 3. Overflow-safe low-bit mask, including 63 bits (no signed shift overflow).
    counts = torch.tensor([0, 1, 2, 3, 16, 31, 32, 62, 63, 70, -1], dtype=torch.int64)
    masks = copy_offered_mask_from_count(counts)
    assert masks.dtype == torch.int64
    assert masks.tolist() == [
        0, 1, 3, 7, (1 << 16) - 1, (1 << 31) - 1, (1 << 32) - 1,
        (1 << 62) - 1, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0,
    ]
    assert copy_offered_mask_from_count(
        torch.tensor([63]), offered_limit=torch.tensor([10])
    ).item() == (1 << 10) - 1
    assert copy_offered_mask_from_count(
        torch.tensor([5]), offered_limit=torch.tensor([-3])
    ).item() == 0

    # 4. compute_copy_override staleness, eligibility, and prefix truncation.
    state = _pb_copy_state(4, 128)
    slots = torch.arange(4, dtype=torch.int32)
    generations = torch.full((4,), 5, dtype=torch.int64)
    live_rows = torch.tensor([4], dtype=torch.int32)
    copy_inputs = CopyDraftInputs.allocate(4, 8, torch.device("cpu"))
    copy_inputs.copy_token_ids[:, :4] = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
    copy_inputs.copy_token_count.fill_(3)
    copy_inputs.copy_consumed_tokens.fill_(10)
    copy_inputs.copy_generation.fill_(5)

    applied, mask, overrides = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8
    )
    assert applied.dtype == torch.int32 and mask.dtype == torch.int64 and overrides.dtype == torch.int64
    assert applied.tolist() == [3, 3, 3, 3]
    assert mask.tolist() == [7, 7, 7, 7]
    assert overrides[:, :3].tolist() == [[10, 11, 12]] * 4
    assert overrides[:, 3:].eq(0).all()

    # Stale consumed_tokens, stale generation, and zero count each fail closed.
    stale_consumed = CopyDraftInputs(
        copy_inputs.copy_token_ids.clone(),
        copy_inputs.copy_token_count.clone(),
        copy_inputs.copy_consumed_tokens.clone(),
        copy_inputs.copy_generation.clone(),
    )
    stale_consumed.copy_consumed_tokens[1] = 9
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, stale_consumed, max_drafts=8
    )
    assert applied.tolist() == [3, 0, 3, 3] and mask.tolist() == [7, 0, 7, 7]
    stale_gen = CopyDraftInputs(
        copy_inputs.copy_token_ids.clone(),
        copy_inputs.copy_token_count.clone(),
        copy_inputs.copy_consumed_tokens.clone(),
        copy_inputs.copy_generation.clone(),
    )
    stale_gen.copy_generation[2] = 4
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, stale_gen, max_drafts=8
    )
    assert applied.tolist() == [3, 3, 0, 3] and mask.tolist() == [7, 7, 0, 7]
    zero_count = CopyDraftInputs(
        copy_inputs.copy_token_ids.clone(),
        copy_inputs.copy_token_count.clone(),
        copy_inputs.copy_consumed_tokens.clone(),
        copy_inputs.copy_generation.clone(),
    )
    zero_count.copy_token_count[0] = 0
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, zero_count, max_drafts=8
    )
    assert applied[0].item() == 0 and mask[0].item() == 0

    # Eligible greedy shape: T == 0 (all rows) and T > 0 with top_k == 1.
    _pb_set_params(state, 0, temp=0.0, top_k=0)
    _pb_set_params(state, 1, temp=0.0, top_k=-1)
    _pb_set_params(state, 2, temp=2.0, top_k=1)
    _pb_set_params(state, 3, temp=2.0, top_k=0)
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8
    )
    assert applied.tolist() == [3, 3, 3, 0] and mask.tolist() == [7, 7, 7, 0]
    # Exact point-mass eligibility at T > 0 requires stochastic_exact.
    _pb_set_params(state, 2, temp=2.0, top_k=-1)
    _pb_set_params(state, 3, temp=2.0, top_k=0)
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8, stochastic_exact=True
    )
    assert applied.tolist() == [3, 3, 3, 3] and mask.tolist() == [7, 7, 7, 7]
    _pb_set_params(state, 3, temp=2.0, top_k=0, top_p=0.9)
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8, stochastic_exact=True
    )
    assert applied[3].item() == 0 and mask[3].item() == 0
    _pb_set_params(state, 3, temp=2.0, top_k=0, min_p=0.1)
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8, stochastic_exact=True
    )
    assert applied[3].item() == 0 and mask[3].item() == 0

    # Penalties, sync grammar, async grammar mask indices, and logprobs fail closed.
    _pb_set_params(state, 0, temp=0.0, repeat=1.5)
    _pb_set_params(state, 1, temp=0.0, presence_bits=1)
    _pb_set_params(state, 2, temp=0.0, frequency_bits=1)
    _pb_set_params(state, 3, temp=0.0)
    state.grammar_enabled[3] = 1
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8
    )
    assert applied.tolist() == [0, 0, 0, 0] and mask.tolist() == [0, 0, 0, 0]
    for row in range(4):
        _pb_set_params(state, row, temp=0.0)
    state.grammar_enabled.zero_()
    rmi = torch.full((128,), -1, dtype=torch.int32)
    rmi[23] = 0
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs,
        max_drafts=8, grammar_row_mask_index=rmi,
        row_offsets=torch.tensor([10, 20, 30, 40], dtype=torch.int64),
    )
    assert applied.tolist() == [3, 0, 3, 3] and mask.tolist() == [7, 0, 7, 7]
    rmi2 = torch.full((128,), -1, dtype=torch.int32)
    rmi2[10 + 8] = 0
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs,
        max_drafts=8, grammar_row_mask_index=rmi2,
        row_offsets=torch.tensor([10, 20, 30, 40], dtype=torch.int64),
    )
    assert applied[0].item() == 0 and applied[1].item() == 3
    logprobs = torch.zeros(4, dtype=torch.int32)
    logprobs[2] = 1
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8,
        logprobs_requested=logprobs,
    )
    assert applied.tolist() == [3, 3, 0, 3] and mask.tolist() == [7, 7, 0, 7]

    # Offered limit caps the copied prefix and overflow-safe mask.
    applied, mask, overrides = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8,
        offered_limits=torch.tensor([2, 1, 0, 2], dtype=torch.int32),
    )
    assert applied.tolist() == [2, 1, 0, 2]
    assert mask.tolist() == [3, 1, 0, 3]
    assert overrides[0, :2].tolist() == [10, 11]
    assert overrides[0, 2:].eq(0).all()

    # Partial invalid/padding prefix truncates cleanly.
    bad = CopyDraftInputs.allocate(2, 8, torch.device("cpu"))
    bad.copy_token_ids[0, :5] = torch.tensor([10, 11, 12, -1, 14], dtype=torch.int64)
    bad.copy_token_ids[1, :5] = torch.tensor([10, 11, 12, 128, 14], dtype=torch.int64)
    bad.copy_token_count[:] = 5
    bad.copy_consumed_tokens[:] = 10
    bad.copy_generation[:] = 5
    state2 = _pb_copy_state(2, 128)
    applied, mask, overrides = compute_copy_override(
        state2, torch.tensor([0, 1], dtype=torch.int32),
        torch.full((2,), 5, dtype=torch.int64), torch.tensor([2], dtype=torch.int32),
        bad, max_drafts=8,
    )
    assert applied.tolist() == [3, 3]
    assert mask.tolist() == [7, 7]
    assert overrides[:, :3].tolist() == [[10, 11, 12], [10, 11, 12]]
    assert overrides[:, 3:].eq(0).all()

    # 63-draft copy prefix produces the Helios i64::MAX mask without overflow.
    wide_state = _pb_copy_state(1, 128)
    wide_inputs = CopyDraftInputs.allocate(1, 63, torch.device("cpu"))
    wide_tokens = torch.arange(1, 64, dtype=torch.int64)
    wide_inputs.copy_token_ids[0, :63] = wide_tokens
    wide_inputs.copy_token_count[0] = 63
    wide_inputs.copy_consumed_tokens[0] = 10
    wide_inputs.copy_generation[0] = 5
    applied, mask, overrides = compute_copy_override(
        wide_state, torch.tensor([0], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int64), torch.tensor([1], dtype=torch.int32),
        wide_inputs, max_drafts=63,
    )
    assert applied.tolist() == [63]
    assert mask.tolist() == [0x7FFFFFFFFFFFFFFF]
    assert torch.equal(overrides[0], wide_tokens)

    # 5. PreparedSpeculativeCommit CPU path writes field 11 and field 13 invariants.
    class _NoLogprobs:
        def prepare(self):
            pass

        def functional(self, *, session=None, dynamic_inputs=False):
            return self

        def __call__(self):
            pass

        def run(self, logits, *, slots=None, generations=None, live_rows=None):
            pass

    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import RequestAdmission
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeCommit,
        SpeculativeAcceptance,
        SpeculativeRngState,
    )

    def _run_commit(width, *, offered, emulated_tokens, raw_copy_mask, lag):
        slot = 1
        request_state = _pb_copy_state(4, 256)
        request_state.admit(
            slot,
            RequestAdmission(
                generation=5, seed=101, max_new_tokens=128,
                temperature=1.0, top_k=0, top_p=1.0,
            ),
            [1, 2],
            consumed_tokens=2,
        )
        request_state.generated_tokens[slot] = 1
        request_state.pending_token[slot] = 3
        request_state.histogram[slot, 3] = 1
        request_state.rng_counter[slot] = 1
        commit_slots = torch.tensor([slot], dtype=torch.int32)
        commit_gens = torch.tensor([5], dtype=torch.int64)
        commit_live = torch.tensor([1], dtype=torch.int32)
        commit_inputs = torch.arange(3, 3 + width, dtype=torch.int64).unsqueeze(0)
        acceptance = SpeculativeAcceptance.allocate(1, width, torch.device("cpu"))
        acceptance.token_ids.copy_(commit_inputs + 1)
        acceptance.proposed_count.fill_(width)
        acceptance.accepted_drafts.fill_(width - 1)
        acceptance.offered_drafts.fill_(offered)
        acceptance.valid.fill_(True)
        acceptance.rng_increment.fill_(8)
        completion = CompletionOutputs.allocate(
            (2, 4, 16 + max(width, 8)), device=torch.device("cpu")
        )
        frame = torch.tensor([0], dtype=torch.int32)
        sequence = torch.tensor([11], dtype=torch.int64)
        rng = SpeculativeRngState.allocate(torch.device("cpu"), capacity=4)
        rng.generation[slot] = 5
        rng.target_offset[slot] = 24
        op = PreparedSpeculativeCommit(
            request_state, acceptance, commit_inputs, commit_slots, commit_gens,
            commit_live, completion, frame, sequence,
            logprobs=_NoLogprobs(), rng=rng, draft_context_lag=lag,
        )
        op.prepare()
        op(copy_offered_mask=raw_copy_mask)
        row = completion.records[0, slot]
        return (
            int(row[11].item()),
            int(row[13].item()),
            int(request_state.consumed_tokens[slot].item()),
        )

    field_11, field_13, _ = _run_commit(
        4, offered=3, emulated_tokens=3,
        raw_copy_mask=torch.tensor([0b1111], dtype=torch.int64), lag=None,
    )
    assert field_11 == 0b111
    assert 0 <= field_11 < (1 << 3)
    assert field_13 == -1
    field_11_lag, field_13_lag, consumed_lag = _run_commit(
        4, offered=3, emulated_tokens=3,
        raw_copy_mask=torch.tensor([0], dtype=torch.int64), lag=0,
    )
    assert field_11_lag == 0
    assert field_13_lag == consumed_lag
    field_11_63, field_13_63, _ = _run_commit(
        64, offered=63, emulated_tokens=63,
        raw_copy_mask=torch.tensor([0x7FFFFFFFFFFFFFFF], dtype=torch.int64), lag=None,
    )
    assert field_11_63 == 0x7FFFFFFFFFFFFFFF
    assert field_13_63 == -1

    # 6. apply_copy_override_to_proposal updates copied rows and preserves stale rows.
    proposal = DraftProposalState(
        before=torch.tensor([10, 20, 30], dtype=torch.int64),
        active=torch.tensor([True, True, True]),
        candidates=torch.tensor(
            [[7, 1, 2, 3], [8, 4, 5, 6], [9, 7, 8, 9]], dtype=torch.int64
        ),
        drafts=torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.int64),
        valid=torch.tensor([[True, True, True], [False, True, True], [True, True, True]]),
        base_offset=torch.tensor([0, 0, 0], dtype=torch.int64),
        metadata=None,
        features={"layer": torch.ones((3, 2))},
        rotary_offsets=torch.tensor([5, 0, 9], dtype=torch.int64),
    )
    confidence = torch.full((3, 3), 0.5, dtype=torch.float32)
    new_proposal, new_confidence = apply_copy_override_to_proposal(
        proposal,
        torch.tensor([2, 0, 3], dtype=torch.int32),
        torch.tensor([[10, 11, 0], [0, 0, 0], [20, 21, 22]], dtype=torch.int64),
        confidence=confidence,
    )
    assert new_proposal.drafts.tolist() == [[10, 11, 3], [4, 5, 6], [20, 21, 22]]
    assert new_proposal.candidates.tolist() == [
        [7, 10, 11, 3], [8, 4, 5, 6], [9, 20, 21, 22]
    ]
    assert new_proposal.valid.tolist() == [
        [True, True, True], [False, True, True], [True, True, True]
    ]
    assert torch.equal(new_confidence[0], torch.tensor([1.0, 1.0, 0.0]))
    assert torch.equal(new_confidence[1], confidence[1])
    assert torch.equal(new_confidence[2], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.equal(proposal.drafts, torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    assert new_proposal.features is proposal.features
    assert torch.equal(new_proposal.before, proposal.before)
    assert torch.equal(new_proposal.rotary_offsets, proposal.rotary_offsets)

    # 7. Tier 1 hybrid and Tier 2 copy-only greedy verification parity vs copy-off.
    vocab = 16
    for copy_only, width in ((False, 6), (True, 16), (True, 32), (True, 64)):
        depth = width - 1
        batch = 4
        winners = (
            torch.arange(batch)[:, None] * 7 + torch.arange(width)[None, :] * 3
        ) % vocab
        target_logits = torch.full((batch, width, vocab), -8.0, dtype=torch.float32)
        target_logits.scatter_(2, winners.unsqueeze(-1), 8.0)
        base_drafts = (winners[:, :depth] + 2) % vocab
        copy_tokens = (winners[:, :depth] + 2) % vocab
        copy_tokens[0] = winners[0, :depth]
        partial = max(1, depth // 2)
        copy_tokens[1, :partial] = winners[1, :partial]
        # row 2 stays all-wrong; row 3 tests stale GPU-side copy provenance.
        state_p = _pb_copy_state(batch, vocab)
        copy_in = CopyDraftInputs.allocate(batch, depth, torch.device("cpu"))
        copy_in.copy_token_ids[:, :depth] = copy_tokens.to(torch.int64)
        copy_in.copy_token_count[:] = depth
        copy_in.copy_consumed_tokens[:] = 10
        copy_in.copy_generation[:] = 5
        copy_in.copy_consumed_tokens[3] = 9
        slots_p = torch.arange(batch, dtype=torch.int32)
        gens_p = torch.full((batch,), 5, dtype=torch.int64)
        live_p = torch.tensor([batch], dtype=torch.int32)
        limits = torch.full((batch,), width, dtype=torch.int32)
        applied, offered_mask, override_tokens = compute_copy_override(
            state_p, slots_p, gens_p, live_p, copy_in, max_drafts=depth,
            offered_limits=(limits - 1).clamp(min=0),
        )
        assert applied.tolist() == [depth, depth, depth, 0]
        assert offered_mask.tolist() == [
            (1 << depth) - 1, (1 << depth) - 1, (1 << depth) - 1, 0
        ]
        before = state_p.consumed_tokens[:batch].clone()
        candidates0 = torch.zeros((batch, width), dtype=torch.int64)
        candidates0[:, 0] = state_p.pending_token[:batch]
        candidates0[:, 1:] = base_drafts
        proposal_p = DraftProposalState(
            before=before,
            active=torch.ones((batch,), dtype=torch.bool),
            candidates=candidates0,
            drafts=base_drafts,
            valid=torch.ones((batch, depth), dtype=torch.bool),
            base_offset=torch.zeros((batch,), dtype=torch.int64),
            metadata=None,
            confidence=torch.full((batch, depth), 0.5, dtype=torch.float32),
        )
        final_proposal, final_conf = apply_copy_override_to_proposal(
            proposal_p, applied, override_tokens, confidence=proposal_p.confidence
        )
        effective_limits = torch.where(
            proposal_p.active,
            torch.minimum(limits, applied + 1),
            torch.zeros_like(limits),
        )
        if copy_only:
            verify_limits = effective_limits
        else:
            verify_limits = limits
        baseline = copy_verify_greedy_cpu(target_logits, base_drafts, token_limits=limits)
        result = copy_verify_greedy_cpu(
            target_logits, final_proposal.drafts, token_limits=verify_limits
        )
        for row in range(batch):
            emitted = result["token_ids"][row][result["token_ids"][row] >= 0]
            baseline_emitted = baseline["token_ids"][row][baseline["token_ids"][row] >= 0]
            assert emitted.tolist() == winners[row, : len(emitted)].tolist()
            assert len(emitted) >= 1
            if row < 3:
                overlap = min(len(emitted), len(baseline_emitted))
                assert torch.equal(emitted[:overlap], baseline_emitted[:overlap])
        assert result["accepted_drafts"].tolist() == [depth, partial, 0, 0]
        assert result["proposed_count"].tolist() == [width, partial + 1, 1, 1]
        if copy_only:
            assert final_conf[0].tolist() == [1.0] * depth
            assert final_conf[1].tolist() == [1.0] * depth
            assert torch.equal(final_conf[3], proposal_p.confidence[3])
        assert final_proposal.candidates[0, 0].item() == proposal_p.candidates[0, 0].item()
        assert torch.equal(
            final_proposal.candidates[0, 1 : depth + 1], winners[0, :depth]
        )
        assert torch.equal(final_proposal.candidates[3, 1:], base_drafts[3])


    # 8. Tier 2 copy-only propose_copy builds candidates, limits, and mask cleanly.
    class _Validator:
        def validate(self):
            return torch.zeros(1), True

        def begin(self, reduced, *, present):
            del reduced, present
            return SimpleNamespace(
                lengths=torch.tensor([4, 4], dtype=torch.int32), rotary_positions=None
            )

    op_state = _pb_copy_state(2, 64)
    op_inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        row_generations=torch.tensor([5, 5], dtype=torch.int64),
        live_rows=torch.tensor([2], dtype=torch.int32),
        query_lengths=torch.tensor([4, 4], dtype=torch.int32),
    )
    op_copy = CopyDraftInputs.allocate(2, 3, torch.device("cpu"))
    op_copy.copy_token_ids[0, :3] = torch.tensor([1, 2, 3], dtype=torch.int64)
    op_copy.copy_token_ids[1, :3] = torch.tensor([4, 5, 6], dtype=torch.int64)
    op_copy.copy_token_count[:] = 3
    op_copy.copy_consumed_tokens[:] = 10
    op_copy.copy_generation[:] = 5
    op_copy.copy_consumed_tokens[1] = 9
    owner = SimpleNamespace(
        requests=op_state,
        inputs=op_inputs,
        copy_inputs=op_copy,
        generation=torch.tensor([5, 5], dtype=torch.int64),
        offset=torch.tensor([0, 0], dtype=torch.int64),
        completion=SimpleNamespace(requested=None),
    )
    op = parallel_draft.PreparedParallelDraftRound.__new__(parallel_draft.PreparedParallelDraftRound)
    op.owner = owner
    op.batch, op.width = 2, 4
    op.copy_only, op.copy_drafting = True, True
    op.point_mass_proposal, op.vocabulary_parallel = True, True
    op.validator = _Validator()
    op.validation = lambda value: value
    op.operations = (None, (), None, None)
    op.draft = None
    captured = {}

    def _capture_verify(**kwargs):
        captured.update(kwargs)
        return "meta", "acceptance", "commit"

    op.verify = _capture_verify
    copy_proposal, copy_result = op._round()
    assert copy_result == ("meta", "acceptance", "commit")
    assert copy_proposal.candidates.tolist() == [
        [7, 1, 2, 3], [7, 0, 0, 0]
    ]
    assert copy_proposal.drafts.tolist() == [[1, 2, 3], [0, 0, 0]]
    assert copy_proposal.valid.eq(True).all()
    assert copy_proposal.active.tolist() == [True, True]
    assert copy_proposal.before.tolist() == [10, 10]
    assert captured["probabilities"] is None
    assert captured["token_limits"].tolist() == [4, 1]
    assert captured["copy_offered_mask"].tolist() == [7, 0]
    with pytest.raises(ValueError, match="copy_only"):
        parallel_draft.PreparedParallelDraftRound(
            owner, 1, 4, "bad-copy-only", generate_proposals=True, copy_only=True
        )
    with pytest.raises(TypeError):
        parallel_draft.PreparedParallelDraftRound(
            owner, 1, 4, "bad-copy-type", generate_proposals=False, copy_drafting=1
        )
    # Tier 2 copy-only skips DSpark drafter AND DSpark context KV capture (draft_cursor=None).
    init_decoder_weights = []
    from dataclasses import dataclass as _copy_dc

    @_copy_dc
    class _CopyWeights:
        config: object
        draft: object
        shard: object

    from hyperflare_recipes.components.paged_batch import BatchInputs as _CopyBatchInputs

    copy_init_inputs = _CopyBatchInputs.allocate(64, 2, torch.device("cpu"), capacity=4)
    copy_init_inputs.query_lengths.fill_(16)
    copy_init_owner = SimpleNamespace(
        requests=_pb_copy_state(4, 64),
        inputs=copy_init_inputs,
        pool=SimpleNamespace(
            backing=torch.zeros(1), last_hidden=torch.zeros((1, 8)), page_tokens=128
        ),
        page_tokens=128,
        weights=_CopyWeights(
            config=SimpleNamespace(
                text={"hidden_size": 8}, draft=SimpleNamespace(noise_token=0)
            ),
            draft=SimpleNamespace(confidence_head=None),
            shard=SimpleNamespace(world_size=1, rank=0),
        ),
        tables=None,
        scratch=SimpleNamespace(
            rows=lambda *a, **k: SimpleNamespace(),
            local_logits=torch.zeros((16, 64), dtype=torch.float32),
        ),
        draft_scratch=SimpleNamespace(rows=lambda *a, **k: SimpleNamespace()),
        session=None,
        workspace=None,
        collectives={"runtime": None, "coordinator": None},
        block_size=7,
        logit_offset=0,
        vocabulary_parallel_sampling=True,
        policy=None,
        forwards=SimpleNamespace(
            decoder=lambda weights, *a, **k: (
                init_decoder_weights.append(weights.draft),
                SimpleNamespace(auxiliary=None, compact_logits=False),
            )[1],
            context=lambda *a, **k: SimpleNamespace(tag="copy-only-dspark-context"),
            draft=lambda *a, **k: pytest.fail("copy-only round must not construct DSpark drafter"),
            markov=None,
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            parallel_draft,
            "prepare_batch",
            lambda *a, **k: SimpleNamespace(
                validation_input=torch.zeros(1), validation_sum=torch.zeros(1)
            ),
        )
        mp.setattr(
            parallel_draft,
            "PreparedAllReduce",
            lambda *a, **k: SimpleNamespace(functional=lambda **fk: (lambda x: x)),
        )
        copy_only_round = parallel_draft.PreparedParallelDraftRound(
            copy_init_owner, 1, 16, "copy-only-check",
            generate_proposals=False, point_mass_proposal=True, copy_only=True,
        )
    assert copy_only_round.context is not None
    assert copy_only_round.draft is None
    assert copy_only_round.point_mass_proposal is True
    assert copy_only_round.probabilities is None
    assert init_decoder_weights == [copy_init_owner.weights.draft]

    # 9. Catalog signatures + contract bindings for Tier 1 hybrid and Tier 2 graphs.
    constructed = []

    class _FakeDraftRound:
        def __init__(self, owner, batch, width, name, **options):
            self.owner, self.batch, self.width, self.name = owner, batch, width, name
            self.options, self.prepared = options, False
            self.draft = SimpleNamespace(tag=(batch, width)) if options.get("proposal_only") else None
            constructed.append(self)

        def prepare(self):
            self.prepared = True

    class _FakePacked:
        def __init__(self, source, target, prefix_limits, confidence_output, **options):
            self.source, self.target = source, target
            self.prefix_limits, self.options = prefix_limits, options
            assert source.prepared and target.prepared
            assert confidence_output.shape[0] == 2

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", _FakeDraftRound)
    monkeypatch.setattr(packed_speculation, "PreparedPackedSpeculativeRound", _FakePacked)
    base_params = PreparationConfig().parameters
    copy_params = replace(
        base_params,
        max_concurrency=4,
        copy_drafting=True,
        vocabulary_parallel_sampling=True,
    )
    new_cfg = PreparationConfig(parameters=copy_params)
    records = []
    catalog_buffers = {}
    host_allocations = []

    def _host_allocate(name, shape, dtype):
        host_allocations.append((name, shape, dtype))
        value = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(device_view=value, host_view=value)

    add_cursor_kwarg = {}
    _cursor_missing = object()
    catalog_tree = ast.parse(
        (
            Path(__file__).resolve().parents[2]
            / "hyperflare_recipes"
            / "recipes"
            / "deepseek41"
            / "bootstrap.py"
        ).read_text()
    )
    bootstrap_add = next(
        node
        for node in ast.walk(catalog_tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "add"
        and any(
            arg.arg == "copy_only"
            for arg in (*node.args.args, *node.args.kwonlyargs)
        )
    )
    graph_signature_calls = [
        node
        for node in ast.walk(bootstrap_add)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "GraphSignature"
    ]
    assert len(graph_signature_calls) == 1
    assert all(
        keyword.arg != "maintains_draft_cursor"
        for keyword in graph_signature_calls[0].keywords
    )
    assert any(keyword.arg is None for keyword in graph_signature_calls[0].keywords)
    assert any(
        isinstance(stmt, ast.If)
        and "copy_only" in ast.unparse(stmt.test)
        and "maintains_draft_cursor" in ast.unparse(stmt.test)
        for stmt in bootstrap_add.body
    )

    def _add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0,
             draft_tokens=None, copy_proposals_supported=False, copy_only=False,
             stochastic_copy_exact=False, maintains_draft_cursor=_cursor_missing):
        add_cursor_kwarg[name] = maintains_draft_cursor is not _cursor_missing
        signature_kwargs = {}
        if copy_only and maintains_draft_cursor is not _cursor_missing and maintains_draft_cursor is not None:
            signature_kwargs["maintains_draft_cursor"] = maintains_draft_cursor
        sig = GraphSignature(
            kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
            packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
            confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
            copy_proposals_supported=copy_proposals_supported,
            copy_only=copy_only, stochastic_copy_exact=stochastic_copy_exact,
            **signature_kwargs,
        )
        records.append((name, forward, sig))

    confidence = _prepare_speculation_catalog(
        new_cfg, SimpleNamespace(vocabulary_parallel_sampling=True), add=_add, buffers=catalog_buffers,
        forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
        host_allocate=_host_allocate, device="cpu",
    )
    assert confidence is not None
    by_name = {name: (forward, sig) for name, forward, sig in records}
    for name, _, sig in records:
        if not sig.copy_only:
            assert add_cursor_kwarg[name] is False, name
            assert sig.maintains_draft_cursor is None, name
    for copy_width in (16, 32, 64):
        name = f"copy-speculative1x{copy_width}"
        assert name in by_name
        assert add_cursor_kwarg[name] is True
        forward, sig = by_name[name]
        assert sig.kind == "speculative" and sig.batch_capacity == 1
        assert sig.token_capacity == copy_width and sig.packed_token_capacity == copy_width
        assert sig.draft_tokens == copy_width - 1 and sig.confidence_width == 0
        assert sig.copy_proposals_supported is True and sig.copy_only is True
        assert sig.stochastic_copy_exact is True
        assert sig.maintains_draft_cursor is True
        assert "query_lengths" in sig.inputs and "speculative_prefix_limits" not in sig.inputs
        assert all(field in sig.inputs for field in COPY_INPUT_NAMES)
        assert forward.options["copy_only"] is True and forward.options["copy_drafting"] is True
        assert forward.options["point_mass_proposal"] is True
        assert forward.options["generate_proposals"] is False
    hybrid = [
        (name, forward, sig) for name, forward, sig in records
        if name.startswith("packed-speculative") and sig.copy_proposals_supported
    ]
    assert hybrid
    for name, forward, sig in hybrid:
        assert sig.copy_only is False and sig.stochastic_copy_exact is False
        assert "speculative_prefix_limits" in sig.inputs
        assert all(field in sig.inputs for field in COPY_INPUT_NAMES)
        assert forward.options["copy_drafting"] is True
        assert forward.target.options["copy_drafting"] is True
    assert len(hybrid) == sum(
        1 for name, _, sig in records if name.startswith("packed-speculative")
    )
    pool = SimpleNamespace(
        pages={},
        layout=SimpleNamespace(row_bytes=32, region=lambda name: SimpleNamespace(offset=24, nbytes=8)),
    )
    doc = contract.prepare(
        {name: sig for name, _, sig in records},
        {"page_tables": None, "draft_page_tables": None},
        pool, page_tokens=128, draft_lag=0, copy_drafting=True, steering=True,
    )
    ParseDict(doc, p.ModelContract())
    raw_by_name = {graph["graph"]: graph for graph in doc["graphs"]}
    for copy_width in (16, 32, 64):
        name = f"copy-speculative1x{copy_width}"
        raw = raw_by_name[name]
        assert raw["copy_proposals"] == {"copy_only": True, "stochastic_exact": True}
        assert raw["draft_cursor"] is not None
        assert raw["draft_cursor"]["lag_tokens"] == 0
        sources = {entry["source"]: entry for entry in raw["inputs"]}
        assert p.QUERY_LENGTH in sources and p.SPECULATIVE_PREFIX_LIMIT not in sources
        for source, padding in expected_bindings.values():
            assert sources[source]["indexing"] == p.SUBMISSION_ROW
            assert sources[source]["padding"] == padding
    raw_copy_sig = GraphSignature(
        "speculative", 1, 16, tuple(by_name["copy-speculative1x16"][1].inputs),
        speculation_enabled=True, packed_token_capacity=16, draft_tokens=15,
        copy_proposals_supported=True, copy_only=True, stochastic_copy_exact=True,
    )
    raw_copy_name = "copy-speculative1x16-default-cursor"
    raw_copy_doc = contract.prepare(
        {raw_copy_name: raw_copy_sig},
        {"page_tables": None, "draft_page_tables": None},
        pool, page_tokens=128, draft_lag=0, copy_drafting=True, steering=True,
    )
    ParseDict(raw_copy_doc, p.ModelContract())
    raw_copy_graph = raw_copy_doc["graphs"][0]
    assert raw_copy_graph["copy_proposals"] == {"copy_only": True, "stochastic_exact": True}
    assert raw_copy_graph["draft_cursor"] is None
    for name, _, sig in hybrid:
        raw = raw_by_name[name]
        assert raw["copy_proposals"] == {"copy_only": False, "stochastic_exact": False}
        assert raw["draft_cursor"] is not None
        sources = {entry["source"]: entry for entry in raw["inputs"]}
        assert p.SPECULATIVE_PREFIX_LIMIT in sources
        assert all(source in sources for source, _ in expected_bindings.values())
    assert any(param["name"] == "steering_scale" for param in doc["core_parameters"])

    # 10. CLI/config validation on SM89 TP8 and SM121 TP4, rejection on SM103.
    spec = DeepSeek41Parameters.__dataclass_fields__["copy_drafting"].metadata["ignition_param_spec"]
    assert spec.default_label == "off"
    assert spec.status_label(False) is None
    assert spec.status_label(True) == "copy drafting"
    with pytest.raises(TypeError):
        DeepSeek41Parameters(copy_drafting=1)
    from ignition.parameters import ParameterScope

    assert DeepSeek41Parameters.__dataclass_fields__["copy_drafting"].metadata[
        "ignition_param_spec"
    ].scope == ParameterScope.COMBINE
    for count, capability in ((4, (12, 0)), (4, (12, 1))):
        context = ParameterContext(
            gpus=_sm12_gpus(capability, count),
            world_size=count,
            checkpoint=RECIPE.checkpoints[0],
        )
        base = replace(
            RECIPE.parameters,
            mla_compute_mode="auto",
            vocabulary_parallel_sampling=True,
            max_concurrency=4,
        )
        params = replace(base, copy_drafting=True)
        params.validate(context)
        boot = bootstrap.PreparationConfig(
            parameters=params,
            devices=tuple(range(count)),
            preparation_capabilities=(capability,),
        )
        assert boot.copy_drafting is True
        assert boot.copy_draft_widths == DEFAULT_COPY_DRAFT_WIDTHS
        assert boot.completion_token_capacity == 64
        assert boot.decode_tokens >= 64
        with pytest.raises(UsageError, match="copy-drafting"):
            replace(params, vocabulary_parallel_sampling=False).validate(context)
        with pytest.raises(UsageError, match="copy-drafting"):
            replace(
                params, speculation=None, vocabulary_parallel_sampling=False
            ).validate(context)
    sm103_context = ParameterContext(
        gpus=_sm12_gpus((10, 3), 4), world_size=4, checkpoint=RECIPE.checkpoints[0]
    )
    with pytest.raises(UsageError, match="SM103"):
        replace(
            RECIPE.parameters,
            mla_compute_mode="auto",
            vocabulary_parallel_sampling=True,
            copy_drafting=True,
        ).validate(sm103_context)
    with pytest.raises(ValueError, match="SM103"):
        PreparationConfig(
            parameters=replace(
                RECIPE.parameters,
                mla_compute_mode="auto",
                vocabulary_parallel_sampling=True,
                copy_drafting=True,
            ),
            devices=(0,),
            sm103=SimpleNamespace(),
            preparation_capabilities=((10, 3),),
        )
    assert contract.VISION["features_per_request"] == 4096
    steering = SimpleNamespace(layers=(1, 2), sha256=bytes(range(32)))
    assert bootstrap.build_forward_namespace(SimpleNamespace(steering=steering), None)[
        "steering"
    ] == ((1, 2), steering.sha256.hex())

    # 11. AST check: per-position copy point-mass support defaults off in all four kernels.
    source_path = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes"
        / "components"
        / "vocabulary_sampling.py"
    )
    tree = ast.parse(source_path.read_text())
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    for kernel_name in (
        "_selected_records",
        "_selected_records_deferred",
        "_correction_tiles",
        "_correction_tiles_deferred",
    ):
        node = functions[kernel_name]
        arg_names = [arg.arg for arg in node.args.args]
        defaults = dict(
            zip(arg_names[len(arg_names) - len(node.args.defaults):], node.args.defaults)
        )
        assert "CopyMask" in arg_names
        assert isinstance(defaults["CopyMask"], ast.Constant) and defaults["CopyMask"].value is None
        assert "HAS_COPY_MASK" in arg_names
        assert (
            isinstance(defaults["HAS_COPY_MASK"], ast.Constant)
            and defaults["HAS_COPY_MASK"].value is False
        )
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        assert {"CopyMask", "is_copy"} <= names
        if kernel_name.startswith("_correction_tiles"):
            assert "Drafts" in arg_names
            assert isinstance(defaults["Drafts"], ast.Constant) and defaults["Drafts"].value is None
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    verification = classes["PreparedVocabularyBlockVerification"]
    init_fn = next(
        node for node in verification.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    positional_init_args = [arg.arg for arg in init_fn.args.args]
    init_args = positional_init_args + [arg.arg for arg in init_fn.args.kwonlyargs]
    init_defaults = dict(
        zip(
            positional_init_args[
                len(positional_init_args) - len(init_fn.args.defaults):
            ],
            init_fn.args.defaults,
        )
    )
    init_defaults.update(
        {
            arg.arg: default
            for arg, default in zip(init_fn.args.kwonlyargs, init_fn.args.kw_defaults)
            if default is not None
        }
    )
    assert "copy_offered_mask_supported" in init_args
    assert init_defaults["copy_offered_mask_supported"].value is False

_COPY_RING_HIDDEN = 8


class _W3RCpuLinearProjection:
    """Row-deterministic BF16 linear stand-in for CPU PreparedContext tests."""

    def __init__(self, source, weight, output, *, session=None, name="", workspace=None,
                 activation_mode="auto", **kwargs):
        del session, workspace, activation_mode, kwargs
        assert source.dtype == torch.bfloat16 and output.dtype == torch.bfloat16
        out_features = weight.shape[0] if isinstance(weight, torch.Tensor) else weight.out_features
        assert tuple(output.shape) == (source.shape[0], out_features)
        self.weight = weight if isinstance(weight, torch.Tensor) else weight.matrix
        self.name = name

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, source):
        matrix = self.weight.float()
        rows = [torch.mv(matrix, source[row].float()) for row in range(source.shape[0])]
        return torch.stack(rows, dim=0).to(torch.bfloat16)


class _W3RCpuRMSNorm:
    def __init__(self, source, weight, output, *, eps, session=None, name=""):
        del session, name
        assert source.shape == output.shape and weight.shape == (source.shape[1],)
        self.weight = weight
        self.eps = float(eps)

    def functional(self):
        return self

    def __call__(self, source):
        x = source.float()
        inv = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x * inv * self.weight.float()).to(torch.bfloat16)


class _W3RCpuRotary:
    def __init__(self, config, device):
        del config
        pair = torch.arange(32, dtype=torch.float32, device=device)
        self.frequencies = 1.0 / (10000.0 ** (2.0 * pair / 64.0))

    def apply(self, values, positions, *, compressed=False):
        del compressed
        angle = positions.to(torch.float32)[:, None] * self.frequencies[None, :]
        cos, sin = torch.cos(angle), torch.sin(angle)
        tail = values[:, -64:]
        a = tail[:, 0::2].float()
        b = tail[:, 1::2].float()
        rot_a = (a * cos - b * sin).to(values.dtype)
        rot_b = (a * sin + b * cos).to(values.dtype)
        rotated = torch.stack((rot_a, rot_b), dim=-1).reshape(values.shape[0], 64)
        values[:, -64:].copy_(rotated)


class _W3RCpuSwaWriter:
    def __init__(self, values, window, slots, *, page_size, kind, session=None, name="",
                 cache_format="deepseek_v41"):
        del values, slots, session, name, cache_format
        assert page_size == 128 and kind == "swa"
        self.window = window
        self.writes = []

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, values, slots):
        record_bytes = self.window.shape[-1] // 128
        assert record_bytes == 528
        pages = self.window.view(self.window.shape[0], 128, record_bytes)
        payload = torch.cat((values[:, :200], values[:, -64:]), dim=-1).contiguous().view(torch.uint8)
        assert payload.shape[1] == record_bytes
        written = []
        for row in range(values.shape[0]):
            slot = int(slots[row].item())
            if slot >= 0:
                pages[slot // 128, slot % 128].copy_(payload[row])
                written.append(slot)
        self.writes.append(tuple(written))


class _W3RRingPool:
    """DSpark draft window storage with per-state-row 128-slot records."""

    def __init__(self, *, state_slots=12, layers=3, sentinel=0x5A,
                 hidden=8, last_hidden_rows=4):
        self.state_slots = state_slots
        self.layers = layers
        self.sentinel = sentinel
        self._backing = torch.full(
            (layers, state_slots, 128 * 528), sentinel, dtype=torch.uint8
        )
        self.last_hidden = torch.zeros((last_hidden_rows, hidden), dtype=torch.bfloat16)

    def window(self, index, draft=False):
        assert draft is True
        return self._backing[index]

    def is_untouched(self, state_row):
        sentinel = torch.full((128 * 528,), self.sentinel, dtype=torch.uint8)
        return all(torch.equal(self._backing[layer, state_row], sentinel)
                   for layer in range(self.layers))


def _w3r_install_dspark_cpu_ops(monkeypatch):
    from hyperflare_recipes.components import dspark

    monkeypatch.setattr(dspark, "QuantizedProjection", _W3RCpuLinearProjection)
    monkeypatch.setattr(dspark, "PreparedRMSNorm", _W3RCpuRMSNorm)
    monkeypatch.setattr(dspark, "Rotary", _W3RCpuRotary)
    monkeypatch.setattr(dspark, "PreparedCompressedCacheWriter", _W3RCpuSwaWriter)
    return dspark


def _w3r_context_weights(*, hidden=_COPY_RING_HIDDEN, aux_width=8, layers=3, seed=4101):
    from dataclasses import dataclass

    @dataclass
    class _LayerSpec:
        attention: dict
        engram: object = None
        residual: object = None

    generator = torch.Generator().manual_seed(seed)
    main_weight = (torch.randn((hidden, aux_width), generator=generator) * 0.2).to(torch.bfloat16)
    kv_weight = (torch.randn((512 * layers, hidden), generator=generator) * 0.2).to(torch.bfloat16)
    main_norm = torch.ones(hidden, dtype=torch.bfloat16)
    kv_norms = tuple(torch.ones(512, dtype=torch.bfloat16) for _ in range(layers))
    draft = SimpleNamespace(
        main_projection=main_weight,
        context_kv=kv_weight,
        main_norm=main_norm,
        layers=tuple(SimpleNamespace(attention={"kv_norm": norm}) for norm in kv_norms),
    )
    config = SimpleNamespace(
        decoder_start=1,
        sources=(),
        draft=SimpleNamespace(target_layers=()),
        text={
            "hidden_size": hidden,
            "rms_norm_eps": 1e-6,
            "compress_ratios": [1, 1],
            "vocab_size": 64,
        },
    )
    weights = SimpleNamespace(
        config=config,
        draft=draft,
        layers=(_LayerSpec(attention={}), _LayerSpec(attention={})),
        shard=SimpleNamespace(rank=0, world_size=1),
        embedding=torch.zeros((64, hidden), dtype=torch.bfloat16),
        residual={
            key: None
            for key in ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm.weight")
        },
        attention={},
    )
    return weights


def _w3r_install_bare_prepared_decoder(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import decoder as decoder_module

    class _FakeTableRequests:
        def __init__(self, *args, **kwargs):
            self.supports_split_publish = False
            self.layer_ids = ()
            self.operations = ()

    class _FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class _FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

    class _FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.index = index
            self.packing = packing

    class _FakeLayer:
        def __init__(self, index, layer, *args, **kwargs):
            self.index = index
            self.engram = None
            self.attention = SimpleNamespace(plans=lambda: ())
            self.attention_hc = SimpleNamespace()
            self.cr_mlp_1 = None

    class _FakeHostRowGather:
        def __init__(self, *args, **kwargs):
            pass

    class _FakeRotary:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(decoder_module, "PreparedTableRequests", _FakeTableRequests)
    monkeypatch.setattr(decoder_module, "PreparedEmbedding", _FakeEmbedding)
    monkeypatch.setattr(decoder_module, "AttentionIndices", _FakeIndices)
    monkeypatch.setattr(decoder_module, "PreparedDecoderBoundary", _FakeBoundary)
    monkeypatch.setattr(decoder_module, "PreparedLayer", _FakeLayer)
    monkeypatch.setattr(decoder_module, "Rotary", _FakeRotary)
    monkeypatch.setattr(decoder_module, "HostRowGather", _FakeHostRowGather)
    monkeypatch.setattr(decoder_module, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder_module, "_link_fused_mhc_layers", lambda layers: None)
    monkeypatch.setattr(decoder_module, "_link_cute_megakernel_post_norm_layers", lambda layers: None)
    monkeypatch.setattr(decoder_module, "configure_engram_side", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder_module, "mma_pad_layouts", lambda *args, **kwargs: ())
    monkeypatch.setattr(decoder_module, "persistent_mma_pads", lambda *args, **kwargs: ())

    def _fake_prepare_head(self, **kwargs):
        del kwargs
        self.compact_head = False
        self.head = None
        self.head_hidden = None
        self.local_logits = self.scratch.local_logits
        self.compact_logits = False

    monkeypatch.setattr(decoder_module.PreparedDecoder, "_prepare_head", _fake_prepare_head)
    allocated = []

    def _fake_scratch_allocate(tokens, *args, **kwargs):
        del args, kwargs
        allocated.append(tokens)
        return SimpleNamespace(
            embedding=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16),
            attention=SimpleNamespace(
                output=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16)
            ),
            attention_output=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16),
            attention_hc=SimpleNamespace(
                normalized=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16)
            ),
            residual=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16),
            hidden=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16),
            local_logits=torch.zeros((tokens, 16), dtype=torch.float32),
            logits=torch.zeros((tokens, 16), dtype=torch.float32),
        )

    monkeypatch.setattr(decoder_module.Scratch, "allocate", staticmethod(_fake_scratch_allocate))

    def _make_decoder(metadata, *, name):
        tokens = metadata.token_ids.numel()
        scratch = SimpleNamespace(
            embedding=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16),
            attention=SimpleNamespace(
                output=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16)
            ),
            attention_output=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16),
            attention_hc=SimpleNamespace(
                normalized=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16)
            ),
            residual=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16),
            hidden=torch.zeros((tokens, _COPY_RING_HIDDEN), dtype=torch.bfloat16),
            local_logits=torch.zeros((tokens, 16), dtype=torch.float32),
            logits=torch.zeros((tokens, 16), dtype=torch.float32),
        )
        pool = SimpleNamespace(
            config=SimpleNamespace(
                text={
                    "compress_ratios": [1, 1],
                    "rms_norm_eps": 1e-6,
                    "hc_eps": 1e-6,
                    "hc_sinkhorn_iters": 20,
                    "vocab_size": 16,
                }
            ),
            pages={},
        )
        return decoder_module.PreparedDecoder(
            _w3r_context_weights(),
            None,
            scratch,
            metadata,
            pool,
            mode="prefill",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=None,
            name=name,
            workspace=None,
        )

    return _make_decoder, allocated

def test_copy_only_to_neural_dspark_kv_ring_wraparound(monkeypatch):
    from ignition.components.completion import CompletionOutputs
    from hyperflare_recipes.components import parallel_draft
    from hyperflare_recipes.components.copy_draft import CopyDraftInputs
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel_draft import (
        DraftProposalState,
        PreparedParallelDraftRound,
    )
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeCommit,
        SpeculativeAcceptance,
    )
    from hyperflare_recipes.components.vocabulary_sampling import copy_verify_greedy_cpu
    from hyperflare_recipes.components.window_indices import PreparedWindowIndices

    class _NoLogprobs:
        def prepare(self):
            pass

        def functional(self, *, session=None, dynamic_inputs=False):
            del session, dynamic_inputs
            return self

        def __call__(self):
            pass

        def run(self, logits, *, slots=None, generations=None, live_rows=None):
            del logits, slots, generations, live_rows
            pass

    dspark = _w3r_install_dspark_cpu_ops(monkeypatch)

    class _CpuValidator:
        page_tokens = 128
        validation_input = torch.zeros((1, 8), dtype=torch.bfloat16)
        validation_sum = torch.zeros((1, 8), dtype=torch.bfloat16)

        def __init__(self, width):
            self.width = width

        def validate(self):
            return self.validation_input, True

        def begin(self, reduced, *, present):
            del reduced, present
            return SimpleNamespace(
                lengths=torch.tensor([self.width], dtype=torch.int32),
                rotary_positions=None,
            )

        def functional(self):
            pass

    class _CpuAllReduce:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def functional(self, **kwargs):
            del kwargs
            return self

        def __call__(self, value):
            return value

    monkeypatch.setattr(
        parallel_draft,
        "prepare_batch",
        lambda *args, **kwargs: _CpuValidator(kwargs["verification_width"]),
    )
    monkeypatch.setattr(parallel_draft, "PreparedAllReduce", _CpuAllReduce)

    class _CpuDecoder:
        compact_logits = False
        supports_prepublished_raw_history = False
        accepts_draft_ctx = False
        accepts_draft_surv = False
        supports_early_embed_prefetch = False

        def __init__(self, weights, metadata, target_winners):
            self.weights = weights
            tokens = metadata.positions.numel()
            hidden = weights.config.text["hidden_size"]
            self.vocab = weights.config.text["vocab_size"]
            self.auxiliary = torch.zeros((tokens, 8), dtype=torch.bfloat16)
            self.hidden_width = hidden
            self.target_winners = target_winners
            self.committed_counts = None

        @staticmethod
        def auxiliary_for(metadata):
            positions = metadata.positions.to(torch.float32)
            token_ids = metadata.token_ids.to(torch.float32)
            channel = (torch.arange(8, dtype=torch.float32) + 1.0) * 0.017
            return torch.sin(
                positions[:, None] * channel[None, :] * 0.13
                + token_ids[:, None] * 0.003
            ).to(torch.bfloat16)

        def __call__(self, metadata, **kwargs):
            del kwargs
            tokens = metadata.positions.numel()
            auxiliary = self.auxiliary_for(metadata)
            hidden = torch.arange(
                tokens * self.hidden_width, dtype=torch.bfloat16
            ).view(tokens, self.hidden_width)
            winners = (
                self.target_winners(metadata)
                if callable(self.target_winners)
                else self.target_winners
            )
            logits = torch.full((tokens, self.vocab), -4.0, dtype=torch.float32)
            for idx, winner in enumerate(winners[:tokens]):
                logits[idx, int(winner)] = 12.0
            return hidden, logits, auxiliary, None

        def commit(self, counts, records, metadata):
            del records, metadata
            self.committed_counts = counts.clone()

    class _CpuTarget:
        grammar_delivery = None

        def __init__(self, batch, width, vocab):
            self.batch, self.width, self.vocab = batch, width, vocab
            self.layout = {
                "probabilities": ((batch, width, vocab), torch.float32),
                "valid": ((batch, width), torch.bool),
            }

        def run(self, scratch, logits, *, candidates=None, token_limits=None, **kwargs):
            del candidates, token_limits, kwargs
            probs = torch.softmax(
                logits.float().view(self.batch, self.width, self.vocab), dim=-1
            )
            scratch["probabilities"].copy_(probs)
            scratch["valid"].fill_(True)
            return scratch["probabilities"]

    class _CpuProposalSampler:
        has_shortlist_scores = False
        has_source_logits = False

        def __init__(self, batch):
            self.layout = {"valid": ((batch, 1), torch.bool)}

        def run(self, scratch, proposal_logits, *, sampled, **kwargs):
            del kwargs
            probs = torch.softmax(proposal_logits.float(), dim=-1)
            sampled.copy_(proposal_logits[:, 0].argmax(dim=-1))
            scratch["valid"].fill_(True)
            return probs

    class _CpuVerify:
        layout = {}

        def __init__(self, batch, width, vocab):
            self.batch, self.width, self.vocab = batch, width, vocab

        def run(
            self,
            scratch,
            probabilities,
            target_probs,
            target_valid,
            *,
            disjoint=False,
            drafts=None,
            draft_valid=None,
            token_limits=None,
            consume_inputs=False,
            **kwargs,
        ):
            del scratch, probabilities, target_valid, disjoint
            del draft_valid, consume_inputs, kwargs
            verified = copy_verify_greedy_cpu(
                target_probs,
                drafts,
                token_limits=token_limits,
                logical_vocab_size=self.vocab,
            )
            acc = SpeculativeAcceptance.allocate(self.batch, self.width, drafts.device)
            acc.valid.copy_(verified["valid"])
            acc.accepted_drafts.copy_(verified["accepted_drafts"])
            acc.proposed_count.copy_(verified["proposed_count"])
            acc.offered_drafts.copy_(verified["offered_drafts"])
            acc.token_ids.copy_(verified["token_ids"])
            acc.rng_increment.zero_()
            acc.survival.copy_(verified["survival"])
            return acc

    ring_proj_gen = torch.Generator().manual_seed(7771)
    ring_proj = torch.randn((5, 64, 3 * 264), generator=ring_proj_gen, dtype=torch.float32)

    def _ring_draft_logits_from_pool(pool, win_slots):
        active_slots = [slot for slot in win_slots if 0 <= slot < 128]
        assert active_slots
        layer_means = []
        for layer in range(3):
            ring_u8 = pool.window(layer, draft=True)[0].view(128, 528)
            gathered_u8 = ring_u8[torch.tensor(active_slots, dtype=torch.long)].contiguous()
            gathered_f32 = gathered_u8.view(torch.bfloat16).float()
            layer_means.append(gathered_f32.mean(dim=0))
        feature = torch.cat(layer_means, dim=0)
        assert feature.shape == (3 * 264,)
        step_logits = torch.einsum("svf,f->sv", ring_proj, feature)
        # Pad 6th column (width=6 block) so draft_logits has shape (1, 6, 64).
        padded = torch.cat((step_logits, torch.zeros((1, 64), dtype=torch.float32)), dim=0)
        return padded.unsqueeze(0).contiguous()

    for case_name, consumed_start, accepted1, emitted1 in (
        ("case_a", 128, 15, 16),
        ("case_b", 120, 10, 11),
    ):
        state = _pb_copy_state(4, 64)
        state.generation[0] = 5
        state.status[0] = 1
        state.consumed_tokens[0] = consumed_start
        state.generated_tokens[0] = consumed_start
        state.max_new_tokens[0] = 4096
        state.pending_token[0] = 3
        state.eos_count[0] = 0
        state.rng_counter[0] = 0
        _pb_set_params(state, 0, temp=0.0, top_k=0)

        ring_pool = _W3RRingPool(
            state_slots=2, layers=3, sentinel=0x3C, hidden=8, last_hidden_rows=4
        )
        ring_pool.backing = ring_pool._backing
        weights = _w3r_context_weights(seed=5101 if case_name == "case_a" else 5102)
        weights.config.draft.noise_token = 0

        # Pre-populate ring_pool slots 0..15 with stale positions 0..15 in case_a so
        # Round 1 must genuinely overwrite stale slots 0..15 with positions 128..143.
        if case_name == "case_a":
            stale_tokens = torch.arange(30, 46, dtype=torch.int64).view(1, 16)
            stale_meta = Metadata.pack(
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([16], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
                stale_tokens,
                torch.tensor([1], dtype=torch.int32),
                token_capacity=16,
                sample_count=16,
                max_query_tokens=16,
            )
            stale_aux = _CpuDecoder.auxiliary_for(stale_meta)
            stale_ctx = dspark.PreparedContext(
                weights, stale_aux, stale_meta, ring_pool,
                session=None, name="w3r13-stale-prefill", workspace=None,
            )
            stale_ctx(stale_aux, torch.tensor([16], dtype=torch.int32), stale_meta)
        stale_ring_snapshot = _W3RRingPool(
            state_slots=2, layers=3, sentinel=0x3C, hidden=8, last_hidden_rows=4
        )
        stale_ring_snapshot._backing.copy_(ring_pool._backing)
        stale_ring_snapshot.backing = stale_ring_snapshot._backing

        copy_inputs = CopyDraftInputs.allocate(1, 15, torch.device("cpu"))
        copy_inputs.copy_token_ids[0, :15] = torch.arange(4, 19, dtype=torch.int64)
        copy_inputs.copy_token_count[0] = 15
        copy_inputs.copy_consumed_tokens[0] = consumed_start
        copy_inputs.copy_generation[0] = 5

        if case_name == "case_a":
            # Target agrees with all 15 copy drafts (4..18) and emits bonus 45 at index 15.
            round1_winners = list(range(4, 19)) + [45]
        else:
            # Target agrees with first 10 copy drafts (4..13) and mismatches at step 10 -> 45.
            round1_winners = list(range(4, 14)) + [45] + list(range(15, 20))

        def _make_inputs(query_length, blocks=4):
            return SimpleNamespace(
                row_slot_ids=torch.tensor([0], dtype=torch.int32),
                row_generations=torch.tensor([5], dtype=torch.int64),
                live_rows=torch.tensor([1], dtype=torch.int32),
                query_lengths=torch.tensor([query_length], dtype=torch.int32),
                page_tables=torch.arange(1, 1 + blocks, dtype=torch.int32).view(1, blocks),
                request_state_rows=torch.zeros((1, 1), dtype=torch.int64),
                steering_scales=None,
            )

        def _context_factory(weights_arg, auxiliary, metadata, pool, *, session, name, workspace):
            return dspark.PreparedContext(
                weights_arg, auxiliary, metadata, pool,
                session=session, name=name, workspace=workspace,
            )

        decoder1_holder = {}

        def _decoder_factory1(weights_arg, tables, scratch, metadata, pool, **kwargs):
            del tables, scratch, pool, kwargs
            decoder = _CpuDecoder(weights_arg, metadata, round1_winners)
            decoder1_holder["decoder"] = decoder
            return decoder

        owner1 = SimpleNamespace(
            requests=state,
            inputs=_make_inputs(16),
            weights=weights,
            tables=None,
            scratch=SimpleNamespace(
                rows=lambda tokens, samples: SimpleNamespace(
                    tokens=tokens, samples=samples
                ),
                local_logits=torch.zeros((64, 64)),
            ),
            draft_scratch=SimpleNamespace(
                rows=lambda tokens, samples: SimpleNamespace(
                    tokens=tokens, samples=samples
                )
            ),
            pool=ring_pool,
            page_tokens=128,
            block_size=6,
            logit_offset=0,
            policy=None,
            vocabulary_parallel_sampling=False,
            copy_inputs=copy_inputs,
            session=None,
            workspace=None,
            collectives={
                "runtime": None, "vocabulary_runtime": None, "coordinator": None
            },
            forwards=SimpleNamespace(
                decoder=_decoder_factory1,
                context=_context_factory,
                draft=None,
                markov=None,
            ),
            frame=torch.tensor([0], dtype=torch.int32),
            sequence=torch.tensor([11], dtype=torch.int64),
            generation=torch.zeros(state.capacity, dtype=torch.int64),
            offset=torch.zeros(state.capacity, dtype=torch.int64),
            completion=SimpleNamespace(requested=None),
            rng=None,
        )
        round1 = PreparedParallelDraftRound(
            owner1, 1, 16, f"w3r13-copy-{case_name}",
            generate_proposals=False,
            point_mass_proposal=True,
            copy_drafting=True,
            copy_only=True,
        )
        assert round1.copy_only is True and round1.copy_drafting is True
        assert round1.draft is None
        decoder1 = decoder1_holder["decoder"]
        completion1 = CompletionOutputs.allocate(
            (2, state.capacity, 16 + max(16, 8)), device=torch.device("cpu")
        )
        target1 = _CpuTarget(1, 16, 64)
        verify1 = _CpuVerify(1, 16, 64)
        commit1 = PreparedSpeculativeCommit(
            state,
            SpeculativeAcceptance.allocate(1, 16, torch.device("cpu")),
            torch.zeros((1, 16), dtype=torch.int64),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
            completion1,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([11], dtype=torch.int64),
            logprobs=_NoLogprobs(),
            draft_context_lag=0,
        )
        commit1.prepare()
        round1.operations = (target1, (), verify1, commit1)
        captured1 = {}

        def _capture_verify(round_op, store):
            def wrapper(*args, **kwargs):
                result = PreparedParallelDraftRound.verify(
                    round_op, *args, **kwargs
                )
                store["result"] = result
                return result

            round_op.verify = wrapper

        _capture_verify(round1, captured1)
        round1()
        metadata1, acceptance1, committed1 = captured1["result"]
        counts1 = int(committed1.emitted_count[0].item())
        assert counts1 == emitted1
        assert int(acceptance1.accepted_drafts[0].item()) == accepted1
        assert decoder1.committed_counts is not None
        assert int(decoder1.committed_counts[0].item()) == counts1
        consumed_after = consumed_start + emitted1
        assert int(state.consumed_tokens[0].item()) == consumed_after
        record1 = completion1.records[0, 0]
        assert int(record1[2].item()) == consumed_after
        assert int(record1[13].item()) == consumed_after
        assert int(record1[13].item()) == int(record1[2].item())
        assert int(state.pending_token[0].item()) == 45
        assert metadata1.positions.tolist() == list(range(consumed_start, consumed_start + 16))

        written_slots = {
            (consumed_start + offset) % 128 for offset in range(counts1)
        }
        if case_name == "case_a":
            assert written_slots == set(range(16))
            assert consumed_after == 144
        else:
            assert written_slots == set(range(120, 128)) | {0, 1, 2}
            assert consumed_after == 131

        probe_tokens = metadata1.token_ids[:counts1].view(1, counts1)
        probe_meta = Metadata.pack(
            torch.tensor([consumed_start], dtype=torch.int64),
            torch.tensor([counts1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
            probe_tokens,
            torch.tensor([1], dtype=torch.int32),
            token_capacity=counts1,
            sample_count=counts1,
            max_query_tokens=counts1,
        )
        probe_pool = _W3RRingPool(
            state_slots=2, layers=3, sentinel=0x11, hidden=8, last_hidden_rows=4
        )
        probe_pool.backing = probe_pool._backing
        probe_aux = _CpuDecoder.auxiliary_for(probe_meta)
        probe_ctx = dspark.PreparedContext(
            weights, probe_aux, probe_meta, probe_pool,
            session=None, name=f"w3r13-probe-{case_name}", workspace=None,
        )
        probe_ctx(
            probe_aux, torch.tensor([counts1], dtype=torch.int32), probe_meta
        )
        expected_payloads = {}
        sentinel_record = torch.full((528,), 0x3C, dtype=torch.uint8)
        for layer in range(3):
            main_pages = ring_pool.window(layer, draft=True)[0].view(128, 528)
            probe_pages = probe_pool.window(layer, draft=True)[0].view(128, 528)
            stale_pages = stale_ring_snapshot.window(layer, draft=True)[0].view(128, 528)
            for slot in range(128):
                if slot in written_slots:
                    assert torch.equal(main_pages[slot], probe_pages[slot]), (
                        case_name, layer, slot,
                    )
                    assert not torch.equal(main_pages[slot], stale_pages[slot]), (
                        case_name, layer, slot,
                    )
                    expected_payloads[(layer, slot)] = probe_pages[slot].clone()
                else:
                    assert torch.equal(main_pages[slot], sentinel_record), (
                        case_name, layer, slot,
                    )
        if case_name == "case_b":
            main_layer0 = ring_pool.window(0, draft=True)[0].view(128, 528)
            for rejected_slot in range(3, 8):
                assert torch.equal(main_layer0[rejected_slot], sentinel_record)

        class _RingDraft:
            recurrent_only = False
            shortlist_output = False
            logit_pre_sliced = False
            selector_pre_sliced = False
            selector = None
            recurrent = None

            def __init__(self):
                self.observed = {}
                self.starts = []
                self.fresh_logits = None
                self.stale_logits = None
                self.win_slots = None

            def __call__(self, draft_metadata):
                start = int(draft_metadata.starts[0].item())
                self.starts.append(start)
                assert start == consumed_after
                assert int(draft_metadata.positions[0].item()) == consumed_after
                tokens = int(draft_metadata.positions.numel())
                page_size = 128 + draft_metadata.max_query_tokens
                window_indices = PreparedWindowIndices(
                    draft_metadata,
                    mode="draft",
                    tokens=tokens,
                    page_size=page_size,
                    width=page_size,
                )
                packet = window_indices(draft_metadata)
                win_len = int(packet.window_lengths[0].item())
                assert win_len >= 128
                win = packet.window_indices[0, :win_len].tolist()
                self.win_slots = win
                observed = {}
                for layer in range(3):
                    ring = ring_pool.window(layer, draft=True)[0].view(128, 528)
                    for slot in sorted(written_slots):
                        positions = [
                            index for index, value in enumerate(win) if value == slot
                        ]
                        assert positions, (case_name, layer, slot)
                        observed[(layer, slot)] = ring[win[positions[0]]].clone()
                self.observed = observed
                self.fresh_logits = _ring_draft_logits_from_pool(ring_pool, win)
                self.stale_logits = _ring_draft_logits_from_pool(stale_ring_snapshot, win)
                assert not torch.equal(self.fresh_logits, self.stale_logits)
                return (self.fresh_logits, None)

        draft_observer = _RingDraft()
        decoder2_holder = {}

        def _round2_winners(metadata):
            assert draft_observer.fresh_logits is not None
            fresh_tokens = draft_observer.fresh_logits[0, :5].argmax(dim=-1).tolist()
            # Match first 3 ring-derived neural drafts, then emit correction token 52.
            correction = 52 if fresh_tokens[3] != 52 else 53
            return fresh_tokens[:3] + [correction, fresh_tokens[4], 1]

        def _decoder_factory2(weights_arg, tables, scratch, metadata, pool, **kwargs):
            del tables, scratch, pool, kwargs
            decoder = _CpuDecoder(weights_arg, metadata, _round2_winners)
            decoder2_holder["decoder"] = decoder
            return decoder

        def _draft_factory(weights_arg, scratch, metadata, pool, **kwargs):
            del weights_arg, scratch, metadata, pool, kwargs
            return draft_observer

        owner2 = SimpleNamespace(
            requests=state,
            inputs=_make_inputs(6),
            weights=weights,
            tables=None,
            scratch=SimpleNamespace(
                rows=lambda tokens, samples: SimpleNamespace(
                    tokens=tokens, samples=samples
                ),
                local_logits=torch.zeros((64, 64)),
            ),
            draft_scratch=SimpleNamespace(
                rows=lambda tokens, samples: SimpleNamespace(
                    tokens=tokens, samples=samples
                )
            ),
            pool=ring_pool,
            page_tokens=128,
            block_size=6,
            logit_offset=0,
            policy=None,
            vocabulary_parallel_sampling=False,
            copy_inputs=None,
            session=None,
            workspace=None,
            collectives={
                "runtime": None, "vocabulary_runtime": None, "coordinator": None
            },
            forwards=SimpleNamespace(
                decoder=_decoder_factory2,
                context=_context_factory,
                draft=_draft_factory,
                markov=None,
            ),
            frame=torch.tensor([0], dtype=torch.int32),
            sequence=torch.tensor([12], dtype=torch.int64),
            generation=torch.zeros(state.capacity, dtype=torch.int64),
            offset=torch.zeros(state.capacity, dtype=torch.int64),
            completion=SimpleNamespace(requested=None),
            rng=None,
        )
        round2 = PreparedParallelDraftRound(
            owner2, 1, 6, f"w3r13-neural-{case_name}",
            generate_proposals=True,
        )
        assert round2.generate_proposals is True
        assert round2.draft is draft_observer
        decoder2 = decoder2_holder["decoder"]
        completion2 = CompletionOutputs.allocate(
            (2, state.capacity, 16 + max(6, 8)), device=torch.device("cpu")
        )
        target2 = _CpuTarget(1, 6, 64)
        proposals2 = tuple(_CpuProposalSampler(1) for _ in range(5))
        verify2 = _CpuVerify(1, 6, 64)
        commit2 = PreparedSpeculativeCommit(
            state,
            SpeculativeAcceptance.allocate(1, 6, torch.device("cpu")),
            torch.zeros((1, 6), dtype=torch.int64),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
            completion2,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([12], dtype=torch.int64),
            logprobs=_NoLogprobs(),
            draft_context_lag=0,
        )
        commit2.prepare()
        round2.operations = (target2, proposals2, verify2, commit2)
        captured2 = {}
        _capture_verify(round2, captured2)
        round2()
        metadata2, acceptance2, committed2 = captured2["result"]
        counts2 = int(committed2.emitted_count[0].item())
        assert counts2 == 4
        assert int(acceptance2.accepted_drafts[0].item()) == 3
        assert decoder2.committed_counts is not None
        assert int(decoder2.committed_counts[0].item()) == counts2
        assert draft_observer.starts == [consumed_after]
        fresh_draft_tokens = draft_observer.fresh_logits[0, :5].argmax(dim=-1).tolist()
        stale_draft_tokens = draft_observer.stale_logits[0, :5].argmax(dim=-1).tolist()
        assert fresh_draft_tokens != stale_draft_tokens
        assert metadata2.token_ids[1:6].tolist() == fresh_draft_tokens
        assert metadata2.positions[:4].tolist() == list(
            range(consumed_after, consumed_after + 4)
        )
        assert set(draft_observer.observed) == {
            (layer, slot) for layer in range(3) for slot in written_slots
        }
        for key, observed in draft_observer.observed.items():
            assert torch.equal(observed, expected_payloads[key]), (case_name, key)
        consumed2_after = consumed_after + counts2
        assert int(state.consumed_tokens[0].item()) == consumed2_after
        record2 = completion2.records[0, 0]
        assert int(record2[2].item()) == consumed2_after
        assert int(record2[13].item()) == consumed2_after
        assert int(record2[13].item()) == int(record2[2].item())
        draft_cache_consumed2 = int(record2[13].item())
        assert draft_cache_consumed2 == consumed2_after
        expected_correction = 52 if fresh_draft_tokens[3] != 52 else 53
        assert int(state.pending_token[0].item()) == expected_correction

def _philox4x32_10_u32(
    seeds: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact Philox4x32-10 matching Triton ``tl.philox`` (returns uint32 word 0 as int64)."""
    seed, x0, x1, x2, x3 = torch.broadcast_tensors(
        torch.as_tensor(seeds, dtype=torch.int64),
        torch.as_tensor(c0, dtype=torch.int64),
        torch.as_tensor(c1, dtype=torch.int64),
        torch.as_tensor(c2, dtype=torch.int64),
        torch.as_tensor(c3, dtype=torch.int64),
    )
    mask = 0xFFFFFFFF
    key0 = seed & mask
    key1 = (seed >> 32) & mask
    x0, x1, x2, x3 = x0 & mask, x1 & mask, x2 & mask, x3 & mask
    for _ in range(10):
        low0, high0 = _reference_mul32(x0, 0xD2511F53)
        low1, high1 = _reference_mul32(x2, 0xCD9E8D57)
        x0, x1, x2, x3 = (
            (high1 ^ x1 ^ key0) & mask,
            low1,
            (high0 ^ x3 ^ key1) & mask,
            low0,
        )
        key0 = (key0 + 0x9E3779B9) & mask
        key1 = (key1 + 0xBB67AE85) & mask
    return x0 & mask


def _block_verify_fp32_reference(
    target_probs: torch.Tensor,
    drafts: torch.Tensor,
    *,
    draft_probs: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    num_draws: int | None = None,
    offset: int = 0,
    world: int = 4,
    limit: int | None = None,
    target_valid: torch.Tensor | None = None,
    draft_valid: torch.Tensor | None = None,
    denom_mode: str = "fixed",
    has_target_fallback: bool = True,
    use_strict_lt: bool = False,
    from_raw_logits: bool = False,
    return_survivals: bool = False,
):
    """Strict FP32 + bit-exact Philox4x32-10 mirror of ``_distribution_masses`` + ``_selected_records`` + ``_correction_tiles`` + ``_correction_records`` + ``_complete_block``.

    Matches production validity checks (non-negative finite probabilities, aggregate mass
    tolerance ``1e-4``, token bounds ``0 <= tok < vocab``, ``target_valid``/``draft_valid``),
    target-supported fallback words 3..4, and output masking on invalid rows (``accepted=0``,
    ``next_token=-1``, ``survivals=-1.0``).
    """
    from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN

    width, vocab = target_probs.shape
    assert vocab % world == 0
    local = vocab // world
    eff_limit = width if limit is None else int(limit)
    assert 1 <= eff_limit <= width
    assert drafts.shape == (width - 1,)
    point_mass = draft_probs is None
    if not point_mass:
        assert draft_probs.shape == (width - 1, vocab)

    if seeds is None:
        assert num_draws is not None and num_draws >= 1
        raw_seeds = torch.arange(1, num_draws + 1, dtype=torch.int64)
    else:
        raw_seeds = torch.as_tensor(seeds, dtype=torch.int64).reshape(-1)
        num_draws = int(raw_seeds.numel())
    target_seeds = raw_seeds ^ int(TARGET_RNG_DOMAIN)

    t_valid = torch.ones((width,), dtype=torch.bool) if target_valid is None else target_valid.to(torch.bool)
    d_valid = torch.ones((width - 1,), dtype=torch.bool) if draft_valid is None else draft_valid.to(torch.bool)

    def _softmax_fp32_sharded(raw_logits: torch.Tensor) -> torch.Tensor:
        raw = raw_logits.to(torch.float32)
        p_max = raw.max(dim=-1, keepdim=True).values
        ex = torch.where(raw > -float("inf"), torch.exp(raw - p_max), torch.zeros_like(raw))
        p_total = ex.view(raw.shape[0], world, local).sum(dim=2).sum(dim=1, keepdim=True)
        return ex / torch.where(p_total > 0.0, p_total, torch.ones_like(p_total))

    if from_raw_logits:
        p = _softmax_fp32_sharded(target_probs)
        q_dist = None if point_mass else _softmax_fp32_sharded(draft_probs)
    else:
        p = target_probs.to(torch.float32)
        q_dist = None if point_mass else draft_probs.to(torch.float32)

    # Production distribution element checks (vocabulary_sampling.py:3234-3241):
    # reject negative, NaN, and +inf/-inf; upper bound is governed by aggregate mass tolerance.
    p_elem_ok = bool((torch.isfinite(p[:eff_limit]) & (p[:eff_limit] >= 0.0)).all())
    q_elem_ok = True if point_mass or eff_limit == 1 else bool(
        (torch.isfinite(q_dist[: eff_limit - 1]) & (q_dist[: eff_limit - 1] >= 0.0)).all()
    )

    # 1. _selected_records: FP32 shard mass & chosen p/q with strict token-bounds guard.
    p_shards = p.view(width, world, local)
    pmass = p_shards.sum(dim=2).sum(dim=1)  # [width], float32
    p_chosen = torch.zeros(width - 1, dtype=torch.float32)
    q_chosen = torch.zeros(width - 1, dtype=torch.float32)
    qmass = torch.zeros(width - 1, dtype=torch.float32)
    tokens_in_bounds = True
    for step in range(eff_limit - 1):
        tok = int(drafts[step].item())
        if not (0 <= tok < vocab):
            tokens_in_bounds = False
            continue
        owner = tok // local
        tok_off = tok % local
        p_chosen[step] = p_shards[step, owner, tok_off]
        if point_mass:
            q_chosen[step] = torch.tensor(1.0, dtype=torch.float32)
            qmass[step] = torch.tensor(1.0, dtype=torch.float32)
        else:
            q_shards = q_dist[step].view(world, local)
            q_chosen[step] = q_shards[owner, tok_off]
            qmass[step] = q_shards.sum(dim=1).sum(dim=0)

    # 2. Pure FP32 log_prefix / prefix matching _correction_tiles & _complete_block.
    zero_f = torch.tensor(0.0, dtype=torch.float32)
    one_f = torch.tensor(1.0, dtype=torch.float32)
    ninf_f = torch.tensor(-float("inf"), dtype=torch.float32)
    prefix_before = torch.zeros((width,), dtype=torch.float32)
    prefix_after = torch.zeros((width - 1,), dtype=torch.float32)
    log_prefix = zero_f.clone()
    for step in range(eff_limit):
        prefix_before[step] = torch.exp(log_prefix) if bool(log_prefix > ninf_f) else zero_f
        if step < eff_limit - 1:
            pv = p_chosen[step]
            qv = q_chosen[step]
            if bool((pv > zero_f) & (qv > zero_f)):
                log_prefix = torch.minimum(log_prefix + torch.log(pv) - torch.log(qv), zero_f)
            else:
                log_prefix = ninf_f
            prefix_after[step] = torch.exp(log_prefix) if bool(log_prefix > ninf_f) else zero_f

    # 3. _correction_tiles + _correction_records (pure FP32 + target-supported fallback words 3..4).
    correction = torch.zeros((eff_limit, vocab), dtype=torch.float32)
    for step in range(eff_limit):
        if step < eff_limit - 1:
            if point_mass:
                q_vec = torch.zeros(vocab, dtype=torch.float32)
                tok = int(drafts[step].item())
                if 0 <= tok < vocab:
                    q_vec[tok] = one_f
            else:
                q_vec = q_dist[step]
            correction[step] = torch.maximum(prefix_before[step] * p[step] - q_vec, zero_f)
        else:
            correction[step] = p[step]
    res_mass = correction.view(eff_limit, world, local).sum(dim=2).sum(dim=1)  # [eff_limit], float32

    pos_idx = torch.arange(eff_limit, dtype=torch.int64) + int(offset)
    tok_idx = torch.arange(vocab, dtype=torch.int64)
    gumbel = _independent_gumbel_noise(
        target_seeds[:, None, None],
        pos_idx[None, :, None],
        tok_idx[None, None, :],
    ).to(torch.float32)
    rank_offsets = (torch.arange(world, dtype=torch.int64) * local).view(1, 1, world)

    def _reduce_gumbel(dist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos_mask = dist > zero_f
        log_d = torch.where(pos_mask, torch.log(torch.where(pos_mask, dist, torch.ones_like(dist))), ninf_f)
        sc = torch.where(pos_mask.unsqueeze(0), log_d.unsqueeze(0) + gumbel, ninf_f)
        sh_sc = sc.view(num_draws, eff_limit, world, local)
        sh_max, sh_arg = sh_sc.max(dim=3)
        sh_tok = sh_arg + rank_offsets
        best_sc, best_rk = sh_max.max(dim=2)
        best_tok = sh_tok.gather(2, best_rk.unsqueeze(2)).squeeze(2)
        return best_sc, best_tok

    corr_score, corr_token = _reduce_gumbel(correction)
    fb_score, fb_token = _reduce_gumbel(p[:eff_limit])

    # 4. _complete_block forward acceptance loop in strict FP32 + exact Philox4x32-10.
    tol_f = torch.tensor(1e-4, dtype=torch.float32)
    valid_static = bool(
        p_elem_ok
        and q_elem_ok
        and tokens_in_bounds
        and bool(t_valid[:eff_limit].all())
        and (torch.abs(pmass[:eff_limit] - one_f) <= tol_f).all()
        and (
            eff_limit == 1
            or (
                bool(d_valid[: eff_limit - 1].all())
                and (torch.abs(qmass[: eff_limit - 1] - one_f) <= tol_f).all()
                and (q_chosen[: eff_limit - 1] > zero_f).all()
            )
        )
    )
    accepted = torch.zeros(num_draws, dtype=torch.int64)
    step_probs = torch.zeros((num_draws, width - 1), dtype=torch.float32)
    if eff_limit > 1:
        step_counters = torch.arange(eff_limit - 1, dtype=torch.int64) + int(offset)
        bits = _philox4x32_10_u32(
            target_seeds[:, None],
            step_counters[None, :] & 0xFFFFFFFF,
            (step_counters[None, :] >> 32) & 0xFFFFFFFF,
            torch.zeros((), dtype=torch.int64),
            torch.zeros((), dtype=torch.int64),
        )
        draws = (
            bits.to(torch.float32) + torch.tensor(0.5, dtype=torch.float32)
        ) * torch.tensor(2.3283064365386963e-10, dtype=torch.float32)
        for step in range(eff_limit - 1):
            pref = prefix_after[step]
            next_has_winner = corr_score[:, step + 1] > ninf_f
            if step < eff_limit - 2:
                mass_next = res_mass[step + 1]
                if denom_mode == "legacy_left_to_right":
                    denom = (mass_next + one_f) - pref
                    prob = torch.full((num_draws,), float((mass_next / denom) if bool(denom > zero_f) else one_f), dtype=torch.float32)
                else:
                    prefix_ok = bool((pref == pref) & (pref >= zero_f))
                    one_minus_prefix = (one_f - pref) if (prefix_ok and bool(pref < one_f)) else (zero_f if prefix_ok else one_f)
                    eff_mass = torch.where(next_has_winner & (mass_next > zero_f), mass_next, zero_f)
                    denom = eff_mass + one_minus_prefix
                    prob = torch.where(
                        torch.full((num_draws,), prefix_ok and bool(one_minus_prefix <= zero_f), dtype=torch.bool),
                        one_f,
                        torch.where(denom > zero_f, eff_mass / denom, one_f),
                    )
            else:
                prob = torch.full((num_draws,), float(pref), dtype=torch.float32)
            take = (draws[:, step] < prob) if use_strict_lt else (draws[:, step] <= prob)
            accepted = torch.where(take, torch.full_like(accepted, step + 1), accepted)
            step_probs[:, step] = torch.where(prob == prob, prob.clamp(0.0, 1.0), zero_f)

    survivals = torch.full((num_draws, width - 1), -1.0, dtype=torch.float32)
    suffix = torch.zeros(num_draws, dtype=torch.float32)
    for step in range(eff_limit - 2, -1, -1):
        h = step_probs[:, step]
        suffix = torch.minimum(suffix + h * (one_f - suffix), one_f)
        survivals[:, step] = suffix

    draw_idx = torch.arange(num_draws, dtype=torch.int64)
    chosen_corr = corr_score[draw_idx, accepted]
    chosen_corr_tok = corr_token[draw_idx, accepted]
    if has_target_fallback:
        use_corr = chosen_corr > ninf_f
        chosen_score = torch.where(use_corr, chosen_corr, fb_score[draw_idx, accepted])
        next_tokens = torch.where(use_corr, chosen_corr_tok, fb_token[draw_idx, accepted])
    else:
        chosen_score = chosen_corr
        next_tokens = chosen_corr_tok
    valid = torch.full((num_draws,), valid_static, dtype=torch.bool) & (chosen_score > ninf_f)
    # Mirror _complete_block output masking on invalid rows.
    accepted = torch.where(valid, accepted, torch.zeros_like(accepted))
    next_tokens = torch.where(valid, next_tokens, torch.full_like(next_tokens, -1))
    survivals = torch.where(valid[:, None], survivals, torch.full_like(survivals, -1.0))
    if return_survivals:
        return accepted, next_tokens, valid, survivals
    return accepted, next_tokens, valid


def _run_triton_full_pipeline_interpreted() -> dict[str, object]:
    """Execute the LITERAL 4-shard production verification kernels under ``TRITON_INTERPRET=1``.

    Runs BOTH materialized (``_selected_records`` + ``_correction_tiles``) AND deferred
    (``_selected_records_deferred`` + ``_correction_tiles_deferred``) pipelines through
    ``_correction_records`` and ``_complete_block`` with 4 vocabulary shards, multiple
    tiles (``local=519, BLOCK=256, BLOCKS=3``), NaN-poisoned 5-word scratch, inactive
    batch rows (``batch=2, live_rows=1``), partial position groups, and nonzero-rank
    recovery across ``W in (16, 32, 64)``, plus 3-word legacy behavioral parity on R2.
    """
    import json
    import subprocess
    import sys

    driver = r"""
import json, math, sys
import numpy as np
import torch, triton
import triton.language as tl
from triton.runtime.interpreter import TensorHandle

# CPU interpreter shim for CUDA libdevice.log1p used inside _token_noise.
def _cpu_log1p(x):
    if hasattr(x, "handle"):
        return tl.tensor(TensorHandle(np.log1p(x.handle.data).astype(np.float32), x.handle.dtype), x.type)
    if isinstance(x, TensorHandle):
        return TensorHandle(np.log1p(x.data).astype(np.float32), x.dtype)
    return np.log1p(np.asarray(x, dtype=np.float32)).astype(np.float32)

import hyperflare_recipes.components.markov_sampling as ms
import hyperflare_recipes.components.vocabulary_sampling as vs
from ignition.components.sampling import RUNNING

ms.libdevice.log1p = _cpu_log1p

WORLD = 4
LOCAL = 519  # 3 tiles of 256 (multi-tile with partial tail tile)
VOCAB = WORLD * LOCAL
BLOCKS = triton.cdiv(LOCAL, 256)
BLOCK = 256
CAP = 4
BATCH = 2  # row 0 active, row 1 inactive (live_rows = 1)


def _norm_stats_4shards(raw_logits):
    # raw_logits: [BATCH, S, VOCAB] -> per-rank [BATCH, S, 4] matching _score_tiles norm_stats.
    b, s, v = raw_logits.shape
    rmax = raw_logits.max(dim=-1).values  # [b, s]
    ex = torch.where(raw_logits > -float("inf"), torch.exp(raw_logits - rmax.unsqueeze(-1)), torch.zeros_like(raw_logits))
    rtot = ex.view(b, s, WORLD, LOCAL).sum(dim=3).sum(dim=2)  # [b, s]
    winner = raw_logits.argmax(dim=-1).to(torch.float32)  # [b, s]
    per_rank = []
    for rk in range(WORLD):
        sh = ex[:, :, rk * LOCAL : (rk + 1) * LOCAL]
        sh_mass = sh.sum(dim=-1) / torch.where(rtot > 0.0, rtot, torch.ones_like(rtot))
        ns = torch.stack((rmax, rtot, sh_mass, winner), dim=-1).to(torch.float32).contiguous()
        per_rank.append(ns)
    return per_rank, (ex / torch.where(rtot > 0.0, rtot, torch.ones_like(rtot)).unsqueeze(-1)).to(torch.float32)


def _run_case(
    *,
    width,
    limit,
    seed,
    t_logits,
    q_logits,
    drafts_row0,
    point_mass,
    deferred,
    partial_words=5,
    has_target_fallback=True,
    live_rows_val=1,
    draft_override_row0=None,
):
    words = vs.verification_summary_words(width)
    t_ns_ranks, t_probs = _norm_stats_4shards(t_logits)
    if not point_mass:
        q_ns_ranks, q_probs = _norm_stats_4shards(q_logits)
    else:
        q_ns_ranks, q_probs = None, None

    drafts = torch.zeros((BATCH, width - 1), dtype=torch.int64)
    drafts[0, : len(drafts_row0)] = torch.tensor(drafts_row0, dtype=torch.int64)
    if draft_override_row0 is not None:
        drafts[0, 0] = int(draft_override_row0)
    draft_valid = torch.ones((BATCH, width - 1), dtype=torch.bool)
    target_valid = torch.ones((BATCH, width), dtype=torch.bool)
    limits = torch.tensor([limit, 0], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    gens = torch.tensor([5, 5], dtype=torch.int64)
    live_rows = torch.tensor([live_rows_val], dtype=torch.int32)
    state_gen = torch.full((CAP,), 5, dtype=torch.int64)
    state_status = torch.full((CAP,), RUNNING, dtype=torch.int32)
    seeds = torch.full((CAP,), seed, dtype=torch.int64)
    rng_gen = torch.full((CAP,), 5, dtype=torch.int64)
    rng_off = torch.zeros((CAP,), dtype=torch.int64)
    params = torch.zeros((CAP, 6), dtype=torch.float32)
    params[:, 0] = 1.0  # T = 1.0
    params[:, 1] = 1.0  # top_p = 1.0
    params[:, 3] = 1.0  # repeat = 1.0

    selected_gathered = torch.zeros((BATCH, WORLD * words), dtype=torch.float32)
    for rk in range(WORLD):
        v_off = torch.tensor([rk * LOCAL], dtype=torch.int32)
        sel_rk = torch.full((BATCH, words), float("nan"), dtype=torch.float32)
        if deferred:
            p_sh = t_logits[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            q_sh = p_sh if point_mass else q_logits[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            vs._selected_records_deferred[(BATCH, 1, 1)](
                v_off, p_sh, q_sh, drafts,
                t_ns_ranks[rk], t_ns_ranks[rk] if point_mass else q_ns_ranks[rk],
                target_valid, draft_valid, params, slots, sel_rk, limits, None, None, drafts,
                CAPACITY=CAP, LOCAL=LOCAL, WIDTH=width, WORDS=words, PARAMETERS=6,
                HAS_LIMITS=True, HAS_INDICES=False, POINT_MASS_PROPOSAL=point_mass, HAS_COPY_MASK=False,
            )
        else:
            p_sh = t_probs[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            q_sh = p_sh if point_mass else q_probs[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            # Precompute tile masses per shard cleanly like _score_tiles.
            p_tm = torch.zeros((BATCH, width, BLOCKS), dtype=torch.float32)
            q_tm = None if point_mass else torch.zeros((BATCH, width - 1, BLOCKS), dtype=torch.float32)
            for blk in range(BLOCKS):
                c0, c1 = blk * BLOCK, min((blk + 1) * BLOCK, LOCAL)
                p_tm[:, :, blk] = p_sh[:, :, c0:c1].sum(dim=-1)
                if not point_mass:
                    q_tm[:, :, blk] = q_sh[:, :, c0:c1].sum(dim=-1)
            part_dummy = torch.full((BATCH, width, partial_words, BLOCKS), float("nan"), dtype=torch.float32)
            vs._selected_records[(BATCH, 1, 1)](
                v_off, p_sh, q_sh, drafts, part_dummy, p_tm, p_tm if point_mass else q_tm,
                sel_rk, limits, None, None, drafts,
                LOCAL=LOCAL, WIDTH=width, BLOCKS=BLOCKS, PAD=triton.next_power_of_2(BLOCKS),
                WORDS=words, PRECOMPUTED_MASSES=True, HAS_LIMITS=True, HAS_INDICES=False,
                POINT_MASS_PROPOSAL=point_mass, HAS_COPY_MASK=False, PARTIAL_WORDS=partial_words,
            )
        selected_gathered[:, rk * words : (rk + 1) * words] = sel_rk

    residual_gathered = torch.full((BATCH * width, WORLD * words), float("nan"), dtype=torch.float32)
    pos_pad = 2
    pos_groups = triton.cdiv(width, pos_pad)
    for rk in range(WORLD):
        v_off = torch.tensor([rk * LOCAL], dtype=torch.int32)
        # NaN-poisoned scratch verifies every active & inactive partial slot is overwritten cleanly.
        partials = torch.full((BATCH, width, partial_words, BLOCKS), float("nan"), dtype=torch.float32)
        if deferred:
            p_sh = t_logits[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            q_arg = drafts if point_mass else q_logits[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            vs._correction_tiles_deferred[(BLOCKS, BATCH, pos_groups)](
                v_off, p_sh, q_arg,
                t_ns_ranks[rk], t_ns_ranks[rk] if point_mass else q_ns_ranks[rk],
                target_valid, draft_valid, params, selected_gathered, partials, limits,
                seeds, rng_gen, rng_off, slots, gens, None, None, live_rows, drafts, drafts,
                CAPACITY=CAP, LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=width, POS_PAD=pos_pad,
                WORLD=WORLD, RANK_PAD=WORLD, BLOCKS=BLOCKS, BLOCK=BLOCK,
                HAS_LIMITS=True, WORDS=words, PARAMETERS=6, HAS_INDICES=False,
                POINT_MASS_PROPOSAL=point_mass, BATCH=BATCH, HAS_LIVE_ROWS=True,
                HAS_COPY_MASK=False, PARTIAL_WORDS=partial_words,
            )
        else:
            p_sh = t_probs[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            q_arg = drafts if point_mass else q_probs[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            vs._correction_tiles[(BLOCKS, BATCH, pos_groups)](
                v_off, p_sh, q_arg, selected_gathered, partials, limits,
                seeds, rng_gen, rng_off, slots, gens, None, None, drafts, drafts,
                CAPACITY=CAP, LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=width, POS_PAD=pos_pad,
                WORLD=WORLD, RANK_PAD=WORLD, BLOCKS=BLOCKS, BLOCK=BLOCK,
                HAS_LIMITS=True, WORDS=words, HAS_INDICES=False,
                POINT_MASS_PROPOSAL=point_mass, HAS_COPY_MASK=False, PARTIAL_WORDS=partial_words,
            )
        res_rk = torch.full((BATCH * width, words), float("nan"), dtype=torch.float32)
        vs._correction_records[(BATCH * width, 1, 1)](
            partials, res_rk,
            BLOCKS=BLOCKS, PAD=triton.next_power_of_2(BLOCKS), WORDS=words,
            PARTIAL_WORDS=partial_words,
        )
        residual_gathered[:, rk * words : (rk + 1) * words] = res_rk

    tokens = torch.full((BATCH, width), -1, dtype=torch.int64)
    count = torch.zeros((BATCH,), dtype=torch.int32)
    accepted = torch.zeros((BATCH,), dtype=torch.int32)
    offered = torch.zeros((BATCH,), dtype=torch.int32)
    valid = torch.zeros((BATCH,), dtype=torch.bool)
    incr = torch.zeros((BATCH,), dtype=torch.int64)
    surv = torch.full((BATCH, width - 1), -1.0, dtype=torch.float32)
    vs._complete_block[(BATCH, 1, 1)](
        selected_gathered, residual_gathered, drafts, draft_valid, target_valid, limits,
        slots, gens, live_rows, state_gen, state_status, seeds, rng_gen, rng_off,
        tokens, count, accepted, offered, valid, incr, surv,
        WIDTH=width, WORLD=WORLD, RANK_PAD=WORLD, CAPACITY=CAP, BATCH=BATCH, VOCAB=VOCAB,
        RUNNING=RUNNING, RESERVATION=4 * ((width + 4) // 4), HAS_LIMITS=True,
        WORDS=words, SURVIVAL=width - 1, POSITIONS=width,
        HAS_TARGET_FALLBACK=has_target_fallback,
    )
    return {
        "row0": [int(accepted[0]), int(count[0]), bool(valid[0]), tokens[0, :limit].tolist(), surv[0, :max(limit - 1, 0)].tolist()],
        "row1": [int(accepted[1]), int(count[1]), bool(valid[1]), tokens[1, :2].tolist(), surv[1, :2].tolist()],
    }


out = {}
eps_55 = float(55.0 * (2.0 ** -24))
# Nonzero-rank token IDs: rank 1 token 520 (= 519 + 1), rank 3 token 1801 (= 3*519 + 244).
ALT_RANK1 = LOCAL + 1
REC_RANK3 = 3 * LOCAL + 244

for width in (16, 32, 64):
    # R1 point-mass absorption (rank 1 alternative token 520, limit=3 -> partial pos group!).
    t_r1 = torch.full((BATCH, width, VOCAB), -float("inf"), dtype=torch.float32)
    t_r1[:, 0, 0] = 0.0
    t_r1[:, 1, 0] = 0.0
    t_r1[:, 1, ALT_RANK1] = float(math.log(eps_55 / (1.0 - eps_55)))
    t_r1[:, 2:, 7] = 0.0
    for mode, deferred in (("mat", False), ("def", True)):
        out[f"r1_w{width}_{mode}"] = _run_case(
            width=width, limit=3, seed=3730007, t_logits=t_r1, q_logits=None,
            drafts_row0=[0, 0], point_mass=True, deferred=deferred,
        )

    # R2 neural empty residual (both 5-word recovery AND 3-word legacy HEAD parity).
    t_r2 = torch.full((BATCH, width, VOCAB), -float("inf"), dtype=torch.float32)
    q_r2 = torch.full((BATCH, width - 1, VOCAB), -float("inf"), dtype=torch.float32)
    t_r2[:, 0, 0], t_r2[:, 0, 1] = float(-(2.0 ** -24)), 0.0
    q_r2[:, 0, 0], q_r2[:, 0, 1] = 0.0, 0.0
    t_r2[:, 1, 55], t_r2[:, 1, 143] = -4.0, float(2.0 ** -18)
    q_r2[:, 1, 55], q_r2[:, 1, 143] = -4.0, 0.0
    t_r2[:, 2:, 7] = 0.0
    q_r2[:, 2:, 7] = 0.0
    for mode, deferred in (("mat", False), ("def", True)):
        out[f"r2_w{width}_{mode}_5w"] = _run_case(
            width=width, limit=3, seed=3730007, t_logits=t_r2, q_logits=q_r2,
            drafts_row0=[0, 55], point_mass=False, deferred=deferred,
            partial_words=5, has_target_fallback=True,
        )
        out[f"r2_w{width}_{mode}_3w_legacy"] = _run_case(
            width=width, limit=3, seed=3730007, t_logits=t_r2, q_logits=q_r2,
            drafts_row0=[0, 55], point_mass=False, deferred=deferred,
            partial_words=3, has_target_fallback=False,
        )

    # R3 zero-target neural counterexample with recovery token on NONZERO RANK 3 (1801)
    # across BOTH limit=2 AND limit=4 (3 consecutive zero-target drafts [168, 9, 9]).
    t_r3 = torch.full((BATCH, width, VOCAB), -float("inf"), dtype=torch.float32)
    q_r3 = torch.full((BATCH, width - 1, VOCAB), -float("inf"), dtype=torch.float32)
    t_r3[:, 0, REC_RANK3] = 0.0  # p_0(168)=0, p_0(1801 on rank 3)=1
    q_r3[:, 0, 168], q_r3[:, 0, REC_RANK3] = -17.0, 0.0
    t_r3[:, 1:, 7] = 0.0
    q_r3[:, 1:, 9] = 0.0
    for mode, deferred in (("mat", False), ("def", True)):
        out[f"r3_l2_w{width}_{mode}"] = _run_case(
            width=width, limit=2, seed=14770, t_logits=t_r3, q_logits=q_r3,
            drafts_row0=[168], point_mass=False, deferred=deferred,
        )
        out[f"r3_l4_w{width}_{mode}"] = _run_case(
            width=width, limit=4, seed=14770, t_logits=t_r3, q_logits=q_r3,
            drafts_row0=[168, 9, 9], point_mass=False, deferred=deferred,
        )

# Max-draw endpoint (limit=2, seed=26730645 -> draw == 1.0f) + negative draft invalidation.
t_max = torch.full((BATCH, 16, VOCAB), -float("inf"), dtype=torch.float32)
t_max[:, 0, 0] = 0.0
t_max[:, 1:, 5] = 0.0
out["max_draw_l2"] = _run_case(
    width=16, limit=2, seed=26730645, t_logits=t_max, q_logits=None,
    drafts_row0=[0], point_mass=True, deferred=True,
)
out["neg_draft"] = _run_case(
    width=16, limit=2, seed=26730645, t_logits=t_max, q_logits=None,
    drafts_row0=[0], point_mass=True, deferred=False, draft_override_row0=-1,
)

print(json.dumps(out))
"""
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-c", driver],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_copy_only_leviathan_point_mass_block_verification_exact_and_edges():
    """Verify Sun-et-al. Leviathan POINT_MASS_PROPOSAL=True & shared _complete_block FP32 invariants across W=16/32/64."""
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN

    # 1. Summary-word sizing and _complete_block / _correction_records target-fallback invariants.
    for width, expected_words in ((16, 64), (32, 128), (64, 256)):
        words = vs.verification_summary_words(width)
        assert words == expected_words
        assert words >= 4 * width and (words % 4) == 0 and (words // 4) >= width

    vs_src = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes"
        / "components"
        / "vocabulary_sampling.py"
    ).read_text()
    vs_tree = ast.parse(vs_src)
    fn_by_name = {
        node.name: node for node in ast.walk(vs_tree) if isinstance(node, ast.FunctionDef)
    }
    complete_code = ast.unparse(fn_by_name["_complete_block"])
    assert "if HAS_TARGET_FALLBACK:" in complete_code
    assert "fb_winners" in complete_code and "fb_ids" in complete_code
    assert "one_minus_prefix" in complete_code and "prefix_ok" in complete_code
    assert "denominator = effective_mass + one_minus_prefix" in complete_code
    assert "must_advance" not in complete_code
    for kname in ("_correction_tiles", "_correction_tiles_deferred", "_correction_records"):
        kcode = ast.unparse(fn_by_name[kname])
        assert "PARTIAL_WORDS" in kcode and "fb_" in kcode
    for kname in ("_correction_tiles", "_correction_tiles_deferred"):
        kcode = ast.unparse(fn_by_name[kname])
        assert "fb_score = tl.log(p) + noise" in kcode

    # 2. Deterministic regression for R1 point-mass FP32 absorption counterexample:
    #    p_0(d_0) = 1.0, p_1(d_1) = 1.0 - 55 * 2^-24, request seed = 3730007, offset = 0.
    vocab = 8
    drafts16 = torch.zeros(15, dtype=torch.int64)
    p_fp32_bug = torch.zeros((16, vocab), dtype=torch.float32)
    p_fp32_bug[0, 0] = 1.0
    eps_55 = float(55.0 * (2.0 ** -24))
    p_fp32_bug[1, 0] = float(1.0 - eps_55)
    p_fp32_bug[1, 1] = eps_55
    p_fp32_bug[2:] = 1.0 / vocab
    seed_bug = torch.tensor([3730007], dtype=torch.int64)
    w0 = int(_philox4x32_10_u32(seed_bug ^ int(TARGET_RNG_DOMAIN), 0, 0, 0, 0).item())
    w1 = int(_philox4x32_10_u32(seed_bug ^ int(TARGET_RNG_DOMAIN), 1, 0, 0, 0).item())
    assert w0 == 0xFD2BE9A6 and w1 == 0xFFFFE5EC
    # Legacy (mass + 1.0) - prefix without target fallback fails into empty Residual[0] (valid=False).
    acc_old, nxt_old, valid_old = _block_verify_fp32_reference(
        p_fp32_bug, drafts16, seeds=seed_bug, limit=3,
        denom_mode="legacy_left_to_right", has_target_fallback=False,
    )
    assert acc_old.tolist() == [0] and nxt_old.tolist() == [-1] and valid_old.tolist() == [False]
    # Fixed _complete_block preserves probability == 1.0f and selects alt token 1 across W=16/32/64.
    for width_edge in (16, 32, 64):
        p_edge = torch.zeros((width_edge, vocab), dtype=torch.float32)
        p_edge[0, 0] = 1.0
        p_edge[1, 0] = float(1.0 - eps_55)
        p_edge[1, 1] = eps_55
        p_edge[2:] = 1.0 / vocab
        d_edge = torch.zeros(width_edge - 1, dtype=torch.int64)
        acc_new, nxt_new, valid_new = _block_verify_fp32_reference(
            p_edge, d_edge, seeds=seed_bug, limit=3, denom_mode="fixed", has_target_fallback=True,
        )
        assert acc_new.tolist() == [1] and nxt_new.tolist() == [1] and valid_new.tolist() == [True]

    # 2b. Deterministic regression for R2 neural FP32 empty-residual counterexample across
    #     W in (16, 32, 64) and BOTH materialized and raw-logit deferred normalization:
    #     step 0 target logits [-2^-24, 0] vs draft [0, 0] -> m_0 == 0 yet P_1 = 1 - 2^-24;
    #     step 1 target logits [-4, 2^-18] vs draft [-4, 0] -> m_1 = 2^-24; drafts [0, 55].
    n_vocab = 256
    for width_n in (16, 32, 64):
        t_logits = torch.full((width_n, n_vocab), -float("inf"), dtype=torch.float32)
        q_logits = torch.full((width_n - 1, n_vocab), -float("inf"), dtype=torch.float32)
        t_logits[0, 0], t_logits[0, 1] = float(-(2.0 ** -24)), 0.0
        q_logits[0, 0], q_logits[0, 1] = 0.0, 0.0
        t_logits[1, 55], t_logits[1, 143] = -4.0, float(2.0 ** -18)
        q_logits[1, 55], q_logits[1, 143] = -4.0, 0.0
        t_logits[2:, 7] = 0.0
        q_logits[2:, 7] = 0.0
        n_drafts = torch.zeros(width_n - 1, dtype=torch.int64)
        n_drafts[0], n_drafts[1] = 0, 55
        t_probs = torch.softmax(t_logits, dim=-1)
        q_probs = torch.softmax(q_logits, dim=-1)

        for use_raw in (False, True):
            t_in = t_logits if use_raw else t_probs
            q_in = q_logits if use_raw else q_probs
            # Legacy 3-word denominator preserves HEAD behavior (acc=1, nxt=143, valid=True).
            acc_leg, nxt_leg, val_leg = _block_verify_fp32_reference(
                t_in, n_drafts, draft_probs=q_in, seeds=seed_bug, limit=3,
                denom_mode="legacy_left_to_right", has_target_fallback=False, from_raw_logits=use_raw,
            )
            assert acc_leg.tolist() == [1] and nxt_leg.tolist() == [143] and val_leg.tolist() == [True]
            # 5-word target-supported fallback rejects at step 0 and recovers seeded token 0 in supp(p_0).
            acc_fb, nxt_fb, val_fb = _block_verify_fp32_reference(
                t_in, n_drafts, draft_probs=q_in, seeds=seed_bug, limit=3,
                denom_mode="fixed", has_target_fallback=True, from_raw_logits=use_raw,
            )
            assert acc_fb.tolist() == [0] and val_fb.tolist() == [True] and nxt_fb.tolist() == [0]

    # 2c. Deterministic regression for R3 neural zero-target-probability counterexample
    #     (limit=2 AND extended consecutive-empty limit=4, seed=14770, W=16/32/64, BOTH
    #     materialized and raw-logit deferred normalization + survival check):
    seed_r3 = torch.tensor([14770], dtype=torch.int64)
    for width_n in (16, 32, 64):
        for bad_logit in (-float("inf"), -200.0):
            t_l = torch.full((width_n, n_vocab), -float("inf"), dtype=torch.float32)
            q_l = torch.full((width_n - 1, n_vocab), -float("inf"), dtype=torch.float32)
            t_l[0, 168], t_l[0, 244] = bad_logit, 0.0
            q_l[0, 168], q_l[0, 244] = -17.0, 0.0
            t_l[1:, 7] = 0.0
            q_l[1:, 9] = 0.0
            d_r3 = torch.full((width_n - 1,), 9, dtype=torch.int64)
            d_r3[0] = 168
            t_p = torch.softmax(t_l, dim=-1)
            q_p = torch.softmax(q_l, dim=-1)
            for use_raw in (False, True):
                t_in = t_l if use_raw else t_p
                q_in = q_l if use_raw else q_p
                acc2, nxt2, val2, surv2 = _block_verify_fp32_reference(
                    t_in, d_r3, draft_probs=q_in, seeds=seed_r3, limit=2,
                    denom_mode="fixed", has_target_fallback=True, from_raw_logits=use_raw,
                    return_survivals=True,
                )
                assert acc2.tolist() == [0] and nxt2.tolist() == [244] and val2.tolist() == [True]
                assert surv2[0, 0].item() == 0.0

                acc4, nxt4, val4, surv4 = _block_verify_fp32_reference(
                    t_in, d_r3, draft_probs=q_in, seeds=seed_r3, limit=4,
                    denom_mode="fixed", has_target_fallback=True, from_raw_logits=use_raw,
                    return_survivals=True,
                )
                assert acc4.tolist() == [0] and nxt4.tolist() == [244] and val4.tolist() == [True]
                assert surv4[0, :3].tolist() == [0.0, 0.0, 0.0]

    # 2d. Execute the FULL 4-shard production pipeline (_selected_records[_deferred] ->
    #     _correction_tiles[_deferred] -> _correction_records -> _complete_block) under
    #     TRITON_INTERPRET=1 with NaN-poisoned 5-word scratch, multi-tile local=519,
    #     inactive batch row 1, partial position groups, and nonzero-rank recovery.
    triton_res = _run_triton_full_pipeline_interpreted()
    alt_rank1 = 519 + 1
    rec_rank3 = 3 * 519 + 244
    for width_k in (16, 32, 64):
        for mode in ("mat", "def"):
            r1 = triton_res[f"r1_w{width_k}_{mode}"]
            assert r1["row0"][:4] == [1, 2, True, [0, alt_rank1, -1]]
            assert r1["row0"][4][0] == 1.0
            assert r1["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

            r2_5w = triton_res[f"r2_w{width_k}_{mode}_5w"]
            assert r2_5w["row0"][:4] == [0, 1, True, [0, -1, -1]]
            assert r2_5w["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

            # Legacy 3-word callers preserve exact HEAD completion behavior.
            r2_3w = triton_res[f"r2_w{width_k}_{mode}_3w_legacy"]
            assert r2_3w["row0"][:4] == [1, 2, True, [0, 143, -1]]
            assert r2_3w["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

            # R3 zero-target drafts never accepted; recovery token 1801 on rank 3 emitted cleanly.
            r3_l2 = triton_res[f"r3_l2_w{width_k}_{mode}"]
            assert r3_l2["row0"] == [0, 1, True, [rec_rank3, -1], [0.0]]
            assert r3_l2["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

            r3_l4 = triton_res[f"r3_l4_w{width_k}_{mode}"]
            assert r3_l4["row0"] == [0, 1, True, [rec_rank3, -1, -1, -1], [0.0, 0.0, 0.0]]
            assert r3_l4["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

    # 3. Exact Philox endpoint where draw rounds to 1.0f (word 0xffffffa7, seed 26730645):
    #    Use limit=2 so step 0 IS the sole acceptance test; strict '<' fails while '<=' passes!
    seed_max = torch.tensor([26730645], dtype=torch.int64)
    w_max = int(_philox4x32_10_u32(seed_max ^ int(TARGET_RNG_DOMAIN), 0, 0, 0, 0).item())
    assert w_max == 0xFFFFFFA7
    draw_max = (torch.tensor(w_max, dtype=torch.float32) + 0.5) * torch.tensor(2.3283064365386963e-10, dtype=torch.float32)
    assert float(draw_max.item()) == 1.0
    p_lim2_max = torch.zeros((16, vocab), dtype=torch.float32)
    p_lim2_max[0, 0] = 1.0
    p_lim2_max[1, 5] = 1.0
    p_lim2_max[2:] = 1.0 / vocab
    acc_lt, nxt_lt, val_lt = _block_verify_fp32_reference(
        p_lim2_max, drafts16, seeds=seed_max, limit=2, has_target_fallback=False, use_strict_lt=True
    )
    assert acc_lt.tolist() == [0] and nxt_lt.tolist() == [-1] and val_lt.tolist() == [False]
    acc_le, nxt_le, val_le = _block_verify_fp32_reference(
        p_lim2_max, drafts16, seeds=seed_max, limit=2, has_target_fallback=False, use_strict_lt=False
    )
    assert acc_le.tolist() == [1] and nxt_le.tolist() == [5] and val_le.tolist() == [True]
    # Also verify max-draw endpoint & negative draft rejection on literal 4-shard Triton pipeline.
    assert triton_res["max_draw_l2"]["row0"] == [1, 2, True, [0, 5], [1.0]]
    assert triton_res["neg_draft"]["row0"][:4] == [0, 0, False, [-1, -1]]

    # 3b. Reference validity & output-masking parity with production _distribution_masses /
    #     _complete_block: tolerate p > 1.0 within 1e-4 aggregate mass tolerance, reject
    #     negative elements, negative drafts, and target_valid=False with masked outputs.
    p_tol_ok = torch.zeros((16, vocab), dtype=torch.float32)
    p_tol_ok[0, 0] = float(1.0000499486923218)  # mass error ~5e-5 <= 1e-4 matches production
    p_tol_ok[1, 5] = 1.0
    p_tol_ok[2:] = 1.0 / vocab
    acc_ok, nxt_ok, val_ok = _block_verify_fp32_reference(p_tol_ok, drafts16, seeds=seed_max, limit=2)
    assert acc_ok.tolist() == [1] and nxt_ok.tolist() == [5] and val_ok.tolist() == [True]

    bad_drafts_ref = drafts16.clone()
    bad_drafts_ref[0] = -1
    acc_nd, nxt_nd, val_neg_d = _block_verify_fp32_reference(p_lim2_max, bad_drafts_ref, seeds=seed_max, limit=2)
    assert acc_nd.tolist() == [0] and nxt_nd.tolist() == [-1] and val_neg_d.tolist() == [False]
    bad_probs_ref = torch.full((16, vocab), 1.0 / vocab, dtype=torch.float32)
    bad_probs_ref[0] = torch.tensor([1.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    acc_bp, nxt_bp, val_bad_p = _block_verify_fp32_reference(bad_probs_ref, drafts16, seeds=seed_max, limit=2)
    assert acc_bp.tolist() == [0] and nxt_bp.tolist() == [-1] and val_bad_p.tolist() == [False]
    tv_false = torch.ones((16,), dtype=torch.bool)
    tv_false[0] = False
    acc_tv, nxt_tv, val_tv = _block_verify_fp32_reference(p_lim2_max, drafts16, seeds=seed_max, limit=2, target_valid=tv_false)
    assert acc_tv.tolist() == [0] and nxt_tv.tolist() == [-1] and val_tv.tolist() == [False]

    # 4. 50,000-draw chi-square statistical exactness across W in (16, 32, 64) at T=1.0
    #    using pure FP32 + Philox4x32-10, verifying deferred-norm & materialized logits
    #    and EVERY populated position step in range(width).
    num_draws = 50_000
    for width, use_raw in ((16, False), (32, True), (64, False)):
        gen = torch.Generator().manual_seed(1000 + width)
        drafts = torch.randint(0, vocab, (width - 1,), generator=gen, dtype=torch.int64)
        logits = torch.randn((width, vocab), generator=gen, dtype=torch.float32) * 0.6
        boost = 4.2 if width == 16 else (4.8 if width == 32 else 5.4)
        for step in range(width - 1):
            logits[step, int(drafts[step].item())] += boost
        probs = torch.softmax(logits, dim=-1)  # T = 1.0

        seeds = torch.arange(100_000 * width, 100_000 * width + num_draws, dtype=torch.int64)
        accepted, next_tokens, valid = _block_verify_fp32_reference(
            logits if use_raw else probs,
            drafts,
            seeds=seeds,
            world=4,
            from_raw_logits=use_raw,
        )
        assert bool(valid.all()), f"invalid verification draw at W={width}"

        theo_accept = torch.zeros(width, dtype=torch.float64)
        prefix = 1.0
        for step in range(width - 1):
            pk = float(probs[step, int(drafts[step].item())].item())
            theo_accept[step] = prefix * (1.0 - pk)
            prefix *= pk
        theo_accept[width - 1] = prefix
        assert abs(float(theo_accept.sum().item()) - 1.0) < 1e-6

        obs_accept = torch.bincount(accepted, minlength=width).to(torch.float64)
        keep = theo_accept * num_draws >= 20.0
        if bool((~keep).any()):
            obs_grouped = torch.cat((obs_accept[keep], obs_accept[~keep].sum().unsqueeze(0)))
            theo_grouped = torch.cat((theo_accept[keep], theo_accept[~keep].sum().unsqueeze(0)))
        else:
            obs_grouped, theo_grouped = obs_accept, theo_accept
        _, p_accept = _chi_square_p(obs_grouped, theo_grouped)
        assert p_accept > 0.01, f"W={width} acceptance distribution chi2 p={p_accept:.5f}"

        min_p = 1.0
        for step in range(width):
            reached = accepted >= step
            n_reached = int(reached.sum().item())
            assert n_reached >= 1000, f"W={width} step={step} under-populated ({n_reached})"
            if step < width - 1:
                emitted = torch.where(
                    accepted[reached] > step,
                    torch.full((n_reached,), int(drafts[step].item()), dtype=torch.int64),
                    next_tokens[reached],
                )
            else:
                emitted = next_tokens[reached]
            obs_tok = torch.bincount(emitted, minlength=vocab).to(torch.float64)
            exp_tok = probs[step].to(torch.float64)
            keep_tok = exp_tok * n_reached >= 15.0
            if bool((~keep_tok).any()):
                obs_t = torch.cat((obs_tok[keep_tok], obs_tok[~keep_tok].sum().unsqueeze(0)))
                exp_t = torch.cat((exp_tok[keep_tok], exp_tok[~keep_tok].sum().unsqueeze(0)))
            else:
                obs_t, exp_t = obs_tok, exp_tok
            _, p_tok = _chi_square_p(obs_t, exp_t)
            min_p = min(min_p, p_tok)
        assert min_p > 1e-4, f"W={width} min token marginal chi2 p={min_p:.6f}"

    # 5. Deterministic, zero-probability, sub-resolution, and limit=1 edge cases.
    # 5a. All draft steps p_j(d_j) == 1.0: always accepts all 15 drafts and samples bonus p_15.
    p_all1 = torch.zeros((16, vocab), dtype=torch.float32)
    p_all1[:15, 0] = 1.0
    p_all1[15] = torch.tensor([0.05, 0.10, 0.15, 0.20, 0.25, 0.12, 0.08, 0.05], dtype=torch.float32)
    acc, nxt, valid = _block_verify_fp32_reference(p_all1, drafts16, num_draws=20_000)
    assert bool(valid.all()) and int((acc == 15).sum().item()) == 20_000
    _, p_bonus = _chi_square_p(torch.bincount(nxt, minlength=vocab), p_all1[15])
    assert p_bonus > 0.01

    # 5b. Intermediate p_1(d_1) == 1.0 (m_1 == 0): accepted == 1 must NEVER occur.
    p_mid1 = torch.zeros((16, vocab), dtype=torch.float32)
    p_mid1[0] = torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    p_mid1[1] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    p_mid1[2] = torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    p_mid1[3:] = 1.0 / vocab
    acc, _, valid = _block_verify_fp32_reference(
        p_mid1, drafts16, num_draws=20_000, limit=4
    )
    assert bool(valid.all()) and int((acc == 1).sum().item()) == 0
    obs_mid = torch.tensor(
        [int((acc == 0).sum().item()), int((acc == 2).sum().item()), int((acc == 3).sum().item())],
        dtype=torch.float64,
    )
    _, p_mid = _chi_square_p(obs_mid, torch.tensor([0.5, 0.25, 0.25], dtype=torch.float64))
    assert p_mid > 0.01

    # 5c. p_0(d_0) == 0.0: always rejects at step 0 and emits exact sample from p_0.
    p_zero0 = torch.full((16, vocab), 1.0 / vocab, dtype=torch.float32)
    p_zero0[0] = torch.tensor([0.0, 0.25, 0.20, 0.15, 0.15, 0.10, 0.10, 0.05], dtype=torch.float32)
    acc, nxt, valid = _block_verify_fp32_reference(p_zero0, drafts16, num_draws=20_000)
    assert bool(valid.all()) and int((acc == 0).sum().item()) == 20_000
    assert int((nxt == 0).sum().item()) == 0
    _, p_z = _chi_square_p(torch.bincount(nxt, minlength=vocab)[1:], p_zero0[0, 1:])
    assert p_z > 0.01

    # 5d. Sub-resolution finite-precision boundary (p_0 = 2^-34 < u_min = 2^-33) and deep W=64
    #     tail (0.05^8 < u_min): cleanly stays valid=True without division-by-zero or empty residual.
    p_sub = torch.full((16, vocab), 0.0, dtype=torch.float32)
    p_sub[0] = torch.tensor([2.0 ** -34, 1.0 - 2.0 ** -34, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    p_sub[1:] = 1.0 / vocab
    acc_sub, nxt_sub, valid_sub = _block_verify_fp32_reference(p_sub, drafts16, num_draws=2_000, limit=2)
    assert bool(valid_sub.all()) and int((acc_sub == 0).sum().item()) == 2_000 and int((nxt_sub == 1).sum().item()) == 2_000

    p_under = torch.full((64, vocab), (1.0 - 0.05) / (vocab - 1), dtype=torch.float32)
    p_under[:, 0] = 0.05
    drafts64 = torch.zeros(63, dtype=torch.int64)
    acc, _, valid = _block_verify_fp32_reference(p_under, drafts64, num_draws=10_000)
    assert bool(valid.all()) and int(acc.max().item()) < 8

    # 5e. limit == 1 fallback (applied_count == 0 for penalized/ineligible T>0 request): exact p_0 sample.
    p_lim1 = torch.full((16, vocab), 1.0 / vocab, dtype=torch.float32)
    p_lim1[0] = torch.tensor([0.30, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05], dtype=torch.float32)
    acc, nxt, valid = _block_verify_fp32_reference(
        p_lim1, drafts16, num_draws=20_000, limit=1
    )
    assert bool(valid.all()) and int((acc == 0).sum().item()) == 20_000
    _, p_l1 = _chi_square_p(torch.bincount(nxt, minlength=vocab), p_lim1[0])
    assert p_l1 > 0.01

def test_copy_greedy_survival_matches_helios_observed_prefix():
    """Verify survival != -1.0 iff depth < offered (Helios observed-prefix contract)."""
    from hyperflare_recipes.components.vocabulary_sampling import copy_verify_greedy_cpu

    vocab = 32
    depth = 7
    width = depth + 1
    batch = 5
    logits = torch.full((batch, width, vocab), -10.0, dtype=torch.float32)
    winners = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8],
        ],
        dtype=torch.int64,
    )
    for b in range(batch):
        for s in range(width):
            logits[b, s, int(winners[b, s])] = 100.0
    drafts = torch.tensor(
        [
            [1, 2, 9, 9, 9, 9, 9],
            [1, 9, 9, 9, 9, 9, 9],
            [1, 2, 3, 4, 5, 6, 7],
            [9, 9, 9, 9, 9, 9, 9],
            [1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=torch.int64,
    )
    limits = torch.tensor([8, 5, 8, 8, 1], dtype=torch.int32)
    expected_survival = [
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
    ]
    greedy = copy_verify_greedy_cpu(logits, drafts, token_limits=limits)
    assert greedy["accepted_drafts"].tolist() == [2, 1, 7, 0, 0]
    assert greedy["offered_drafts"].tolist() == [7, 4, 7, 7, 0]
    assert greedy["survival"].tolist() == expected_survival

    # Invalid row (limit=0) must produce all -1.0 survival and valid=False.
    bad = copy_verify_greedy_cpu(logits, drafts, token_limits=torch.tensor([0, 8, 8, 8, 8], dtype=torch.int32))
    assert bad["valid"][0].item() is False
    assert bad["survival"][0].tolist() == [-1.0] * depth


def test_copy_drafting_wide_all_gather_channels_and_small_peer_slab(monkeypatch):
    """Wide copy verification channels match 128/256/512 BF16 cols and grow _small_peer_slab_bytes."""
    import torch.distributed as dist
    from b12x.comm import pcie
    from hyperflare_recipes.components import collectives
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        _small_peer_slab_bytes,
    )

    world = 4
    query_calls = []

    class _FakePlan:
        def request(self, *, name, prepare_call, collective=None, **kwargs):
            del prepare_call, kwargs
            return SimpleNamespace(name=name, collective=collective)

    def _fake_query_from_runtime(runtime, *, surface, call):
        query_calls.append(
            (
                runtime,
                surface,
                tuple(call["local_input"].shape),
                tuple(call["out"].shape),
            )
        )
        return SimpleNamespace(runtime=runtime, surface=surface, call=call)

    def _fake_plan(query, *, runtime):
        assert query.runtime is runtime
        return _FakePlan()

    monkeypatch.setattr(pcie, "query_from_runtime", _fake_query_from_runtime)
    monkeypatch.setattr(pcie, "plan", _fake_plan)
    monkeypatch.setattr(collectives, "declare", lambda *args, **kwargs: None)
    monkeypatch.setattr(collectives, "_roce", lambda runtime: False)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: (0, 1, 2, 3))

    def _runtime(*, heads_per_rank: int, max_batch_size: int = 1024):
        return SimpleNamespace(
            world_size=world,
            device=torch.device("cpu"),
            heads_per_rank=heads_per_rank,
            query_head_dim=64,
            total_heads=world * heads_per_rank,
            max_batch_size=max_batch_size,
            exchange_group=object(),
        )

    for width, expected_words, expected_heads in ((16, 64, 2), (32, 128, 4), (64, 256, 8)):
        assert vs.verification_summary_words(width) == expected_words
        rt = _runtime(heads_per_rank=expected_heads)
        src = torch.zeros((width, expected_words), dtype=torch.float32)
        dst = torch.empty((width, expected_words * world), dtype=torch.float32)
        collectives.PreparedAllGather(
            src, dst, runtime=rt, session=object(), coordinator=None, name=f"copy.w{width}"
        )
        assert query_calls[-1][0] is rt
        assert query_calls[-1][2] == (width, expected_heads, 64)
        assert query_calls[-1][3] == (width, world * expected_heads, 64)

    base_params = PreparationConfig().parameters
    cfg_off = PreparationConfig(
        parameters=replace(base_params, max_concurrency=4, vocabulary_parallel_sampling=True),
        devices=(0, 1, 2, 3),
    )
    cfg_on = PreparationConfig(
        parameters=replace(
            base_params, max_concurrency=4, vocabulary_parallel_sampling=True, copy_drafting=True
        ),
        devices=(0, 1, 2, 3),
    )
    slab_off = _small_peer_slab_bytes(cfg_off, 64, world=4)
    slab_on = _small_peer_slab_bytes(cfg_on, 64, world=4)
    assert slab_on > slab_off
    assert slab_on % (2 << 20) == 0


def test_copy_drafting_exported_widths_capacity_union_and_serving_contract(monkeypatch, tmp_path):
    """Exported server_config widens speculative_widths/capacity and obeys ServingContract allowlist."""
    from hyperflare_recipes.components import mxfp4_indexer
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    allowed_server_keys = {
        "model_id", "identity", "model_contract", "max_sequence_tokens",
        "prefill_chunk_size", "pages", "state_rows", "snapshots", "page_tokens",
        "speculative_widths", "speculative_fixed_width", "speculative_proposal_source",
        "max_new_tokens", "max_active", "served_names", "reserve_bytes",
        "queue_capacity", "frontend_workers", "max_body_bytes", "context_hint",
        "capacity_hint", "speculative_token_capacity", "decode_weight_bytes",
        "assets", "sampling_defaults", "frontend", "preparation_manifest", "rebuild_manifest",
    }

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1 << 30, 2 << 30))
    monkeypatch.setattr(bootstrap, "device_memory_info", lambda device=None: (1 << 30, 2 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(bootstrap, "release_unused", lambda: None)
    monkeypatch.setattr(bootstrap, "verified_file_asset", lambda path: {"path": str(path)})
    monkeypatch.setattr(bootstrap, "prepare_frontend", lambda *a, **kw: {"eos_token_ids": [1]})
    monkeypatch.setattr(bootstrap, "prepare_contract", lambda *a, **kw: {"graphs": []})
    monkeypatch.setattr(bootstrap, "declare_weights", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "storage_ranges", lambda *a, **kw: ())
    monkeypatch.setattr(mxfp4_indexer, "dsa_merge_state_zero_ranges", lambda device=None: ())

    class _FakeModel:
        def __init__(self, **kwargs):
            self.server_config = dict(kwargs["server_config"])
            self.memory_report = dict(kwargs["memory_report"])
            self.resources = tuple(kwargs["resources"])
            self.close_resources = tuple(kwargs["close_resources"])

    monkeypatch.setattr(bootstrap, "PreparedModel", _FakeModel)

    def _run_finalize(*, copy_drafting: bool):
        base_params = bootstrap.PreparationConfig().parameters
        params = replace(
            base_params,
            max_concurrency=4,
            vocabulary_parallel_sampling=True,
            copy_drafting=copy_drafting,
        )
        cfg = bootstrap.PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
        tables = SimpleNamespace(
            sources=(),
            buffers=lambda: (),
            events=lambda: (),
            resident_catalog=lambda: {},
            partition=lambda ordinal, rank: SimpleNamespace(rows=0),
        )
        tiered = SimpleNamespace(zero_ranges=lambda: (), resources=lambda: (), close_resources=lambda: ())
        pool = SimpleNamespace(
            clear_for_preparation=lambda: None,
            backing=SimpleNamespace(nbytes=1024),
            memory_capacity=(SimpleNamespace(item=lambda: 1),),
        )
        weights = SimpleNamespace(
            allocated_bytes=0,
            steering=None,
            replicated_attention=None,
            embedding_host_region=None,
            vision_host_region=None,
            draft=None,
        )
        extra_rt = object()
        return bootstrap._finalize_prepared_rank_model(
            config=cfg,
            rank=0,
            shard=SimpleNamespace(world_size=4, rank=0),
            group=None,
            device=torch.device("cpu"),
            snapshot=SimpleNamespace(name="snapshot"),
            metadata_path=tmp_path,
            session=SimpleNamespace(freeze=lambda: None),
            pool=pool,
            graphs={},
            compiled={},
            tiered_export={},
            repack_resources=(),
            repack_scratch=None,
            buffers={},
            signatures={},
            forwards={},
            requests=SimpleNamespace(pending_token=object()),
            identity="identity",
            pages=4,
            state_rows=2,
            snapshots=1,
            vision_state=None,
            vision_inputs=None,
            vision_prefill=None,
            feature_pool=None,
            extra_host_regions=[],
            tables=tables,
            has_steering=False,
            weights=weights,
            catalog_bytes={},
            use_vp_sampling=True,
            layout=SimpleNamespace(row_bytes=3_045_888),
            bytes_per_page=1024,
            completion=SimpleNamespace(nbytes=512, zero_ranges=lambda: ()),
            arena=SimpleNamespace(nbytes=2048),
            tuning={},
            scoring=None,
            policy=None,
            admission=object(),
            commands=object(),
            inputs=object(),
            collective=None,
            prefill_collective=None,
            vocabulary_collective=None,
            draft_vocabulary_collective=None,
            result_collective=None,
            sampling_collective=None,
            logprob_collective=None,
            kv_collective=None,
            context_collective=None,
            small_peer_slab=None,
            coordinator=None,
            speculation=None,
            confidence=None,
            grammar_delivery=None,
            h24_split_arrive=None,
            packed_shapes=(),
            stream=object(),
            graph_pool=object(),
            tiered=tiered,
            verification_sampling_collectives=(extra_rt,) if copy_drafting else (),
        ), extra_rt

    model_on, rt_on = _run_finalize(copy_drafting=True)
    assert set(model_on.server_config) <= allowed_server_keys
    assert "copy_drafting" not in model_on.server_config
    assert "copy_draft_widths" not in model_on.server_config
    assert set((16, 32, 64)) <= set(model_on.server_config["speculative_widths"])
    assert model_on.server_config["speculative_token_capacity"] >= 64
    assert model_on.memory_report["copy_drafting"] is True
    assert model_on.memory_report["copy_draft_widths"] == (16, 32, 64)
    assert rt_on in model_on.resources
    assert rt_on in model_on.close_resources

    model_off, _ = _run_finalize(copy_drafting=False)
    assert set(model_off.server_config) <= allowed_server_keys
    assert 64 not in model_off.server_config["speculative_widths"]
    assert model_off.memory_report["copy_drafting"] is False
    assert model_off.memory_report["copy_draft_widths"] == ()


def test_copy_drafting_validation_sm103_tp1_staged_and_global_kv_tap_coexistence():
    """Verify --copy-drafting rejects TP1, non-VP, SM103, excludes staged wrap, and coexists with GlobalKVTap."""
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, SpeculationParameters, VisionParameters

    from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        _preparation_identity_payload,
        _validate_live_device_sm103_flags,
    )
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder
    from hyperflare_recipes.recipes.deepseek41.global_kv_tap import GlobalKVIndexState
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE
    from hyperflare_recipes.recipes.deepseek41.staged import wrap_staged_forward
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
        DeepSeek41TP3Policy,
        PrefillSchedulePolicy,
    )

    spec = SpeculationParameters(
        draft_tokens=7,
        max_draft_tokens=7,
        packed_verification=True,
        draft_prefix_selection="gpu",
    )
    params_copy = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
        copy_drafting=True,
    )
    # 1. Valid on SM121 TP4
    ctx_sm121 = ParameterContext(
        recipe=RECIPE, checkpoint=None, root=params_copy, gpus=_sm12_gpus((12, 1), 4), world_size=4
    )
    params_copy.validate(ctx_sm121)
    cfg = PreparationConfig(
        parameters=params_copy, devices=(0, 1, 2, 3), preparation_capabilities=((12, 1),)
    )
    assert cfg.copy_drafting is True
    assert cfg.copy_draft_widths == (16, 32, 64)
    assert cfg.completion_token_capacity == 64

    # 2. Reject TP1 in both validate() and PreparationConfig()
    ctx_tp1 = ParameterContext(
        recipe=RECIPE, checkpoint=None, root=params_copy, gpus=_sm12_gpus((12, 1), 1), world_size=1
    )
    with pytest.raises(UsageError, match="TP1|tensor parallelism"):
        params_copy.validate(ctx_tp1)
    with pytest.raises(ValueError, match="TP >= 2|tensor parallelism"):
        PreparationConfig(parameters=params_copy, devices=(0,))

    # 3. Reject non-VP
    params_novp = replace(params_copy, vocabulary_parallel_sampling=False)
    ctx_novp = ParameterContext(
        recipe=RECIPE, checkpoint=None, root=params_novp, gpus=_sm12_gpus((12, 1), 4), world_size=4
    )
    with pytest.raises(UsageError, match="vocabulary-parallel-sampling"):
        params_novp.validate(ctx_novp)
    with pytest.raises(ValueError, match="vocabulary-parallel-sampling"):
        PreparationConfig(parameters=params_novp, devices=(0, 1, 2, 3))

    # 4. Reject SM103 in validate(), PreparationConfig(), and live-device guard
    ctx_sm103 = ParameterContext(
        recipe=RECIPE, checkpoint=None, root=params_copy, gpus=_sm12_gpus((10, 3), 4), world_size=4
    )
    with pytest.raises(UsageError, match="SM103"):
        params_copy.validate(ctx_sm103)
    with pytest.raises(ValueError, match="SM103"):
        PreparationConfig(
            parameters=params_copy, devices=(0, 1, 2, 3), preparation_capabilities=((10, 3),)
        )
    with patch("hyperflare_recipes.components.sm103.is_sm103", return_value=True):
        with pytest.raises(ValueError, match="--copy-drafting"):
            _validate_live_device_sm103_flags(cfg, torch.device("cpu"))
    with patch("hyperflare_recipes.components.sm103.is_sm103", return_value=False):
        _validate_live_device_sm103_flags(cfg, torch.device("cpu"))

    # 5. Identity payload records copy_drafting only when enabled
    assert "copy_drafting" not in _preparation_identity_payload({"a": 1}, ["h"], world_size=4)
    assert _preparation_identity_payload({"a": 1}, ["h"], world_size=4, copy_drafting=True)["copy_drafting"] is True

    # 6. staged.py excludes copy_drafting, copy_only, and verification-only rounds
    pol = DeepSeek41TP3Policy(
        world_size=4,
        prefill_chunk_size=4096,
        row_shard_prefill=True,
        row_shard_attention=True,
        prefill=PrefillSchedulePolicy(staged_compile=True),
    )
    dec = SimpleNamespace(
        _offload_runtime=None,
        dfly2_indices=False,
        global_kv_index_layer=None,
        global_kv_index_state=None,
    )
    for attrs in (
        {"copy_drafting": True, "copy_only": False, "generate_proposals": True},
        {"copy_drafting": True, "copy_only": True, "generate_proposals": False},
        {"copy_drafting": False, "copy_only": False, "generate_proposals": False},
    ):
        par = object.__new__(PreparedParallelDraftRound)
        par.decoder = dec
        par.proposal_only = False
        par.sparse_verification = False
        for k, v in attrs.items():
            setattr(par, k, v)
        assert wrap_staged_forward(par, kind="speculative", name="par", policy=pol) is par

    packed = object.__new__(PreparedPackedSpeculativeRound)
    packed.target = SimpleNamespace(decoder=dec, copy_drafting=True, copy_only=False)
    packed.source = SimpleNamespace(copy_drafting=False, copy_only=False)
    packed._can_defer_early_prefetch = False
    packed.copy_drafting = True
    assert wrap_staged_forward(packed, kind="speculative", name="packed", policy=pol) is packed

    # 7. Wide copy-only verification commits GlobalKVTap records[4] cleanly (W=64)
    state = GlobalKVIndexState.allocate(4, "cpu", topk=512)
    tap_dec = object.__new__(PreparedDecoder)
    tap_dec.window_commit = lambda *a, **kw: None
    tap_dec.layers = ()
    tap_dec.table_requests = SimpleNamespace(commit=lambda *a, **kw: None)
    tap_dec.global_kv_index_state = state
    tap_dec.global_kv_index_sync = None
    tap_dec._global_kv_to_local_row = None
    tap_dec.weights = SimpleNamespace(shard=TensorParallelShard(0, 1))
    logical_sel = torch.arange(64, dtype=torch.int32)[:, None].repeat(1, 512) + 7
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 64], dtype=torch.int32),
        state_rows=torch.tensor([2], dtype=torch.int32),
        starts=torch.tensor([128], dtype=torch.int32),
    )
    tap_dec.commit(torch.tensor([37], dtype=torch.int32), ("s", (), "r", "angles", logical_sel), meta)
    assert torch.equal(state.indices[2], logical_sel[36])


def test_copy_only_stochastic_exact_catalog_contract_and_fail_closed(monkeypatch):
    """Copy-only rounds advertise & enforce exact Leviathan T>0 verification and fail closed without VP."""
    from google.protobuf.json_format import ParseDict
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.execution import GraphSignature

    from hyperflare_recipes.components import packed_speculation, parallel_draft
    from hyperflare_recipes.components.copy_draft import CopyDraftInputs
    from hyperflare_recipes.recipes.deepseek41 import contract
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        _prepare_speculation_catalog,
    )

    class _FakeDraftRound:
        def __init__(self, owner, batch, width, name, **options):
            self.owner, self.batch, self.width, self.name = owner, batch, width, name
            self.options, self.prepared = options, False
            self.vocabulary_parallel = bool(getattr(owner, "vocabulary_parallel_sampling", False))
            self.point_mass_proposal = (
                bool(self.vocabulary_parallel)
                if options.get("copy_only", False)
                else bool(
                    options.get("point_mass_proposal", False)
                    and self.vocabulary_parallel
                    and not options.get("generate_proposals", True)
                )
            )
            self.draft = SimpleNamespace(tag=(batch, width)) if options.get("proposal_only") else None

        def prepare(self):
            self.prepared = True

    class _FakePacked:
        def __init__(self, source, target, prefix_limits, confidence_output, *, name, **options):
            self.source, self.target, self.name = source, target, name
            self.prefix_limits, self.options = prefix_limits, options

    def _run_catalog(*, speculation_owner):
        base_params = PreparationConfig().parameters
        params = replace(
            base_params,
            max_concurrency=4,
            copy_drafting=True,
            vocabulary_parallel_sampling=True,
        )
        cfg = PreparationConfig(parameters=params)
        records = []

        def _host_allocate(name, shape, dtype):
            del name
            value = torch.zeros(shape, dtype=dtype)
            return SimpleNamespace(device_view=value, host_view=value)

        def _add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0,
                 draft_tokens=None, copy_proposals_supported=False, copy_only=False,
                 stochastic_copy_exact=False, maintains_draft_cursor=None):
            kwargs = {}
            if copy_only and maintains_draft_cursor is not None:
                kwargs["maintains_draft_cursor"] = maintains_draft_cursor
            sig = GraphSignature(
                kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
                copy_proposals_supported=copy_proposals_supported,
                copy_only=copy_only, stochastic_copy_exact=stochastic_copy_exact,
                **kwargs,
            )
            records.append((name, forward, sig))

        with monkeypatch.context() as mp:
            mp.setattr(parallel_draft, "PreparedParallelDraftRound", _FakeDraftRound)
            mp.setattr(packed_speculation, "PreparedPackedSpeculativeRound", _FakePacked)
            _prepare_speculation_catalog(
                cfg, speculation_owner, add=_add, buffers={},
                forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
                host_allocate=_host_allocate, device="cpu",
            )
        return {name: (forward, sig) for name, forward, sig in records}

    # 1. VP=True: copy-only graphs are stochastic_exact=True, hybrid packed graphs stay False.
    by_name = _run_catalog(speculation_owner=SimpleNamespace(vocabulary_parallel_sampling=True))
    for width in (16, 32, 64):
        name = f"copy-speculative1x{width}"
        forward, sig = by_name[name]
        assert sig.copy_only is True and sig.copy_proposals_supported is True
        assert sig.stochastic_copy_exact is True
        assert sig.maintains_draft_cursor is True
        assert forward.options["point_mass_proposal"] is True
    hybrid = [
        (name, forward, sig)
        for name, (forward, sig) in by_name.items()
        if name.startswith("packed-speculative")
    ]
    assert hybrid
    for name, _, sig in hybrid:
        assert sig.copy_only is False and sig.copy_proposals_supported is True
        assert sig.stochastic_copy_exact is False, name

    pool = SimpleNamespace(
        pages={},
        layout=SimpleNamespace(row_bytes=32, region=lambda name: SimpleNamespace(offset=24, nbytes=8)),
    )
    doc = contract.prepare(
        {name: sig for name, (_, sig) in by_name.items()},
        {"page_tables": None, "draft_page_tables": None},
        pool, page_tokens=128, draft_lag=0, copy_drafting=True, steering=True,
    )
    ParseDict(doc, p.ModelContract())
    raw_by_name = {graph["graph"]: graph for graph in doc["graphs"]}
    for width in (16, 32, 64):
        assert raw_by_name[f"copy-speculative1x{width}"]["copy_proposals"] == {
            "copy_only": True,
            "stochastic_exact": True,
        }
        assert raw_by_name[f"copy-speculative1x{width}"]["draft_cursor"] is not None
    for name, _, _ in hybrid:
        assert raw_by_name[name]["copy_proposals"] == {
            "copy_only": False,
            "stochastic_exact": False,
        }

    # 2. Fail-closed when runtime speculation lacks vocabulary_parallel_sampling
    for bad_owner in (SimpleNamespace(vocabulary_parallel_sampling=False), SimpleNamespace()):
        closed_by_name = _run_catalog(speculation_owner=bad_owner)
        for width in (16, 32, 64):
            _, sig = closed_by_name[f"copy-speculative1x{width}"]
            assert sig.stochastic_copy_exact is False

    # 3. Runtime propose_copy() uses point_mass_proposal & vocabulary_parallel; neural _round() keeps T>0 off
    class _Validator:
        def validate(self):
            return torch.zeros(1), True

        def begin(self, reduced, *, present):
            del reduced, present
            return SimpleNamespace(
                lengths=torch.tensor([4, 4, 4, 4], dtype=torch.int32), rotary_positions=None
            )

    state = _pb_copy_state(4, 64)
    _pb_set_params(state, 0, temp=1.0, top_p=1.0, top_k=0, min_p=0.0)   # pure T=1.0 -> eligible under copy_only VP
    _pb_set_params(state, 1, temp=1.0, top_p=0.9, top_k=0, min_p=0.0)   # filtered T=1.0 -> ineligible
    _pb_set_params(state, 2, temp=1.0, top_p=1.0, top_k=0, min_p=0.1)   # filtered T=1.0 -> ineligible
    _pb_set_params(state, 3, temp=0.0, top_p=1.0, top_k=0, min_p=0.0)   # greedy -> eligible
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        row_generations=torch.tensor([5, 5, 5, 5], dtype=torch.int64),
        live_rows=torch.tensor([4], dtype=torch.int32),
        query_lengths=torch.tensor([4, 4, 4, 4], dtype=torch.int32),
    )
    copy_in = CopyDraftInputs.allocate(4, 3, torch.device("cpu"))
    for row in range(4):
        copy_in.copy_token_ids[row, :3] = torch.tensor(
            [1 + row * 3, 2 + row * 3, 3 + row * 3], dtype=torch.int64
        )
    copy_in.copy_token_count[:] = 3
    copy_in.copy_consumed_tokens[:] = 10
    copy_in.copy_generation[:] = 5
    owner = SimpleNamespace(
        requests=state,
        inputs=inputs,
        copy_inputs=copy_in,
        generation=torch.tensor([5, 5, 5, 5], dtype=torch.int64),
        offset=torch.tensor([0, 0, 0, 0], dtype=torch.int64),
        completion=SimpleNamespace(requested=None),
    )

    def _run_copy_only(*, point_mass: bool, vp: bool):
        op = parallel_draft.PreparedParallelDraftRound.__new__(parallel_draft.PreparedParallelDraftRound)
        op.owner = owner
        op.batch, op.width = 4, 4
        op.copy_only, op.copy_drafting = True, True
        op.point_mass_proposal, op.vocabulary_parallel = point_mass, vp
        op.validator = _Validator()
        op.validation = lambda value: value
        op.operations = (None, (), None, None)
        op.draft = None
        captured = {}
        op.verify = lambda **kwargs: (captured.update(kwargs), "ok")[1]
        proposal, _ = op._round()
        return proposal, captured

    prop_vp, cap_vp = _run_copy_only(point_mass=True, vp=True)
    assert cap_vp["token_limits"].tolist() == [4, 1, 1, 4]
    assert cap_vp["copy_offered_mask"].tolist() == [7, 0, 0, 7]
    assert prop_vp.drafts[0].tolist() == [1, 2, 3]
    assert prop_vp.drafts[1].tolist() == [0, 0, 0]
    assert prop_vp.drafts[2].tolist() == [0, 0, 0]
    assert prop_vp.drafts[3].tolist() == [10, 11, 12]

    _, cap_novp = _run_copy_only(point_mass=False, vp=False)
    assert cap_novp["token_limits"].tolist() == [1, 1, 1, 4]
    assert cap_novp["copy_offered_mask"].tolist() == [0, 0, 0, 7]

    neural_op = parallel_draft.PreparedParallelDraftRound.__new__(parallel_draft.PreparedParallelDraftRound)
    neural_op.owner = owner
    neural_op.batch, neural_op.width = 4, 4
    neural_op.copy_only, neural_op.copy_drafting = False, True
    neural_op.point_mass_proposal, neural_op.vocabulary_parallel = False, True
    neural_op.sparse_verification = True
    neural_op.probability_shape = (4, 3, 16)
    neural_op.operations = (None, (), None, None)
    orig_drafts = torch.full((4, 3), 42, dtype=torch.int64)
    neural_prop = parallel_draft.DraftProposalState(
        before=torch.full((4,), 10, dtype=torch.int64),
        active=torch.ones(4, dtype=torch.bool),
        candidates=torch.cat((torch.full((4, 1), 7, dtype=torch.int64), orig_drafts), dim=1),
        drafts=orig_drafts.clone(),
        valid=torch.ones((4, 3), dtype=torch.bool),
        base_offset=torch.zeros(4, dtype=torch.int64),
        metadata=None,
        features=None,
        rotary_offsets=None,
        confidence=None,
    )
    neural_op.propose = lambda probabilities=None: neural_prop
    neural_cap = {}
    neural_op.verify = lambda **kwargs: (neural_cap.update(kwargs), "ok")[1]
    got_neural_prop, _ = neural_op._round()
    assert neural_cap["copy_offered_mask"].tolist() == [0, 0, 0, 7]
    assert got_neural_prop.drafts[0].tolist() == [42, 42, 42]
    assert got_neural_prop.drafts[3].tolist() == [10, 11, 12]

    # 4. packed_speculation.py keeps stochastic_exact=False on hybrid neural rounds (pure Leviathan)
    packed_src = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes"
        / "components"
        / "packed_speculation.py"
    ).read_text()
    packed_tree = ast.parse(packed_src)
    packed_override_calls = [
        node
        for node in ast.walk(packed_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "compute_copy_override"
    ]
    assert len(packed_override_calls) == 1
    se_kw = next(kw for kw in packed_override_calls[0].keywords if kw.arg == "stochastic_exact")
    assert ast.unparse(se_kw.value) == "False"


_PRODUCTION_VERIFICATION_DRIVER = r"""
import json
import sys
from functools import partial
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

tl.extra.cuda.libdevice.log1p = lambda x: tl.log(1.0 + x)

import hyperflare_recipes.components.vocabulary_sampling as vs
from ignition.components.sampling import RUNNING, DeviceRequestState
from hyperflare_recipes.components.speculation import SpeculativeRngState


class _InterpreterLaunch:
    def __init__(self, op):
        self.op = op

    def __getitem__(self, grid):
        return partial(self.op.kernel[grid], **self.op.options)


def _fake_prepare(kernel, args, grid, **options):
    op = SimpleNamespace(kernel=kernel, args=args, grid=grid, options=options)
    op.compiled = _InterpreterLaunch(op)
    return op


vs.prepare_triton = _fake_prepare


def _state(batch, vocab, seed):
    state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=max(batch, 4))
    state.status[:] = RUNNING
    state.generation[:] = 5
    state.seed[:] = seed
    state.parameters[:, 0] = 1.0
    state.parameters[:, 1] = 1.0
    state.parameters[:, 3] = 1.0
    state.top_k[:] = 0
    state.grammar_enabled[:] = 0
    return state


def _make_verify(batch, width, vocab, target_probs, drafts, limits, *, point_mass, copy_supported, draft_probs, seed):
    state = _state(batch, vocab, seed)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 5, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    rng = SpeculativeRngState.allocate(torch.device("cpu"), capacity=max(batch, 4))
    rng.generation[:] = 5
    rng.target_offset[:] = 0
    target_masses = target_probs.sum(-1, keepdim=True)
    draft_masses = None if draft_probs is None else draft_probs.sum(-1, keepdim=True)
    verify = vs.PreparedVocabularyBlockVerification(
        draft_probs, drafts, target_probs, state, slots, generations, live_rows,
        start=0, runtime=None, session=None, coordinator=None, name="production.verify",
        rng=rng,
        draft_valid=torch.ones_like(drafts, dtype=torch.bool),
        target_valid=torch.ones((batch, width), dtype=torch.bool),
        token_limits=limits,
        target_tile_masses=target_masses,
        draft_tile_masses=draft_masses,
        point_mass_proposal=point_mass,
        copy_offered_mask_supported=copy_supported,
    )
    verify.prepare()
    return verify, target_masses, draft_masses


def _result(output, limit):
    return {
        "valid": output.valid.tolist(),
        "accepted": output.accepted_drafts.tolist(),
        "proposed": output.proposed_count.tolist(),
        "tokens": output.token_ids[:, :limit].tolist(),
        "survival": output.survival[:, : max(limit - 1, 1)].tolist(),
    }


def _pure_copy():
    batch, width, vocab = 1, 16, 64
    target = torch.zeros((batch, width, vocab), dtype=torch.float32)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    for step in range(width - 1):
        token = step + 1
        drafts[0, step] = token
        target[0, step, token] = 1.0
    target[0, width - 1, 7] = 1.0
    limits = torch.full((batch,), width, dtype=torch.int32)
    verify, masses, _ = _make_verify(
        batch, width, vocab, target, drafts, limits,
        point_mass=True, copy_supported=False, draft_probs=None, seed=11,
    )
    full_run = verify.run(
        None, drafts, target, torch.ones_like(drafts, dtype=torch.bool),
        torch.ones((batch, width), dtype=torch.bool),
        token_limits=limits, target_tile_masses=masses,
    )
    verify_bound, _, _ = _make_verify(
        batch, width, vocab, target, drafts, limits,
        point_mass=True, copy_supported=False, draft_probs=None, seed=11,
    )
    full_bound = verify_bound()

    reject_target = target.clone()
    reject_target[0, 1] = 0.0
    reject_target[0, 1, 5] = 1.0
    reject_drafts = drafts.clone()
    reject_drafts[0, 1] = 2
    reject_limits = torch.tensor([4], dtype=torch.int32)
    verify_reject, reject_masses, _ = _make_verify(
        batch, width, vocab, reject_target, reject_drafts, reject_limits,
        point_mass=True, copy_supported=False, draft_probs=None, seed=11,
    )
    rejected = verify_reject.run(
        None, reject_drafts, reject_target, torch.ones_like(reject_drafts, dtype=torch.bool),
        torch.ones((batch, width), dtype=torch.bool),
        token_limits=reject_limits, target_tile_masses=reject_masses,
    )

    eps_target = torch.zeros((batch, width, vocab), dtype=torch.float32)
    eps_drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    eps_drafts[0, 0] = 0
    eps_target[0, 0, 0] = 0.9995
    eps_target[0, 1, 3] = 1.0
    eps_limits = torch.tensor([2], dtype=torch.int32)
    verify_eps, eps_masses, _ = _make_verify(
        batch, width, vocab, eps_target, eps_drafts, eps_limits,
        point_mass=True, copy_supported=False, draft_probs=None, seed=26730645,
    )
    zero_residual = verify_eps.run(
        None, eps_drafts, eps_target, torch.ones_like(eps_drafts, dtype=torch.bool),
        torch.ones((batch, width), dtype=torch.bool),
        token_limits=eps_limits, target_tile_masses=eps_masses,
    )
    return {
        "full_run": _result(full_run, width),
        "full_bound": _result(full_bound, width),
        "rejected": _result(rejected, 4),
        "zero_residual": _result(zero_residual, 2),
    }


def _hybrid_copy():
    batch, width, vocab = 1, 8, 64
    target = torch.zeros((batch, width, vocab), dtype=torch.float32)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    drafts[0, 0] = 0
    target[0, 0, 0] = 0.2
    target[0, 0, 1] = 0.8
    draft_probs[0, 0, 1] = 1.0
    for step in range(1, width):
        target[0, step, 5] = 1.0
    for step in range(1, width - 1):
        drafts[0, step] = step
        draft_probs[0, step, step] = 1.0
    limits = torch.tensor([2], dtype=torch.int32)
    mask = torch.tensor([1], dtype=torch.int64)
    zero_mask = torch.zeros((batch,), dtype=torch.int64)

    verify_masked, masses, draft_masses = _make_verify(
        batch, width, vocab, target, drafts, limits,
        point_mass=False, copy_supported=True, draft_probs=draft_probs, seed=26730645,
    )
    masked = verify_masked.run(
        draft_probs, drafts, target, torch.ones_like(drafts, dtype=torch.bool),
        torch.ones((batch, width), dtype=torch.bool),
        token_limits=limits, target_tile_masses=masses, draft_tile_masses=draft_masses,
        copy_offered_mask=mask,
    )
    verify_unmasked, masses2, draft_masses2 = _make_verify(
        batch, width, vocab, target, drafts, limits,
        point_mass=False, copy_supported=True, draft_probs=draft_probs, seed=26730645,
    )
    unmasked = verify_unmasked.run(
        draft_probs, drafts, target, torch.ones_like(drafts, dtype=torch.bool),
        torch.ones((batch, width), dtype=torch.bool),
        token_limits=limits, target_tile_masses=masses2, draft_tile_masses=draft_masses2,
        copy_offered_mask=zero_mask,
    )

    verify_bound, _, _ = _make_verify(
        batch, width, vocab, target, drafts, limits,
        point_mass=False, copy_supported=True, draft_probs=draft_probs, seed=26730645,
    )
    verify_bound.copy_offered_mask.copy_(mask)
    captured = verify_bound()
    verify_kw, _, _ = _make_verify(
        batch, width, vocab, target, drafts, limits,
        point_mass=False, copy_supported=True, draft_probs=draft_probs, seed=26730645,
    )
    captured_kw = verify_kw(copy_offered_mask=mask)
    return {
        "masked": _result(masked, 2),
        "unmasked": _result(unmasked, 2),
        "captured": _result(captured, 2),
        "captured_kw": _result(captured_kw, 2),
    }


print(json.dumps(_pure_copy() if sys.argv[1] == "pure" else _hybrid_copy()))
"""


def _run_production_verification(case: str):
    import json
    import subprocess
    import sys

    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run(
        [sys.executable, "-c", _PRODUCTION_VERIFICATION_DRIVER, case],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_production_vocabulary_verification_point_mass_copy_and_fp32_fallback():
    result = _run_production_verification("pure")
    full_tokens = list(range(1, 16)) + [7]
    for key in ("full_run", "full_bound"):
        assert result[key]["valid"] == [True]
        assert result[key]["accepted"] == [15]
        assert result[key]["proposed"] == [16]
        assert result[key]["tokens"] == [full_tokens]
        assert result[key]["survival"] == [[1.0] * 15]
    assert result["rejected"]["valid"] == [True]
    assert result["rejected"]["accepted"] == [1]
    assert result["rejected"]["proposed"] == [2]
    assert result["rejected"]["tokens"] == [[1, 5, -1, -1]]
    zero = result["zero_residual"]
    assert zero["valid"] == [True]
    assert zero["accepted"] == [0]
    assert zero["proposed"] == [1]
    assert zero["tokens"] == [[0, -1]]
    assert zero["survival"][0][0] == pytest.approx(0.9995, rel=0.0, abs=1e-6)


def test_production_vocabulary_verification_hybrid_copy_mask_changes_acceptance():
    result = _run_production_verification("hybrid")
    assert result["masked"]["valid"] == [True]
    assert result["masked"]["accepted"] == [0]
    assert result["masked"]["proposed"] == [1]
    assert result["masked"]["tokens"] == [[1, -1]]
    assert result["masked"]["survival"][0][0] == pytest.approx(0.2, rel=0.0, abs=1e-6)
    assert result["unmasked"]["valid"] == [True]
    assert result["unmasked"]["accepted"] == [1]
    assert result["unmasked"]["proposed"] == [2]
    assert result["unmasked"]["tokens"] == [[0, 5]]
    assert result["unmasked"]["survival"][0][0] == pytest.approx(1.0, rel=0.0, abs=1e-6)
    assert result["captured"] == result["masked"]
    assert result["captured_kw"] == result["masked"]


def test_copy_override_respects_valid_vocabulary():
    from hyperflare_recipes.components import parallel_draft
    from hyperflare_recipes.components.copy_draft import (
        CopyDraftInputs,
        compute_copy_override,
    )

    state = _pb_copy_state(capacity=1, vocab=129280)
    slots = torch.tensor([0], dtype=torch.int32)
    generations = torch.tensor([5], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    copy_inputs = CopyDraftInputs.allocate(1, 4, torch.device("cpu"))
    copy_inputs.copy_token_ids[0] = torch.tensor([10, 127999, 128500, 12], dtype=torch.int64)
    copy_inputs.copy_token_count[0] = 4
    copy_inputs.copy_consumed_tokens[0] = 10
    copy_inputs.copy_generation[0] = 5

    # Padded-vocabulary candidate token 128500 at index 2 truncates valid_prefix_len to 2.
    applied, mask, overrides = compute_copy_override(
        state,
        slots,
        generations,
        live_rows,
        copy_inputs,
        max_drafts=4,
        valid_vocabulary=128000,
    )
    assert applied.tolist() == [2]
    assert mask.tolist() == [3]
    assert overrides[0].tolist() == [10, 127999, 0, 0]

    # Without valid_vocabulary, requests.vocab_size (129280) admits all 4 tokens.
    applied_full, mask_full, overrides_full = compute_copy_override(
        state,
        slots,
        generations,
        live_rows,
        copy_inputs,
        max_drafts=4,
    )
    assert applied_full.tolist() == [4]
    assert mask_full.tolist() == [15]
    assert overrides_full[0].tolist() == [10, 127999, 128500, 12]

    # Exact boundary token == valid_vocabulary at index 0 yields empty prefix.
    boundary = CopyDraftInputs.allocate(1, 4, torch.device("cpu"))
    boundary.copy_token_ids[0] = torch.tensor([128000, 10, 11, 12], dtype=torch.int64)
    boundary.copy_token_count[0] = 4
    boundary.copy_consumed_tokens[0] = 10
    boundary.copy_generation[0] = 5
    applied_b, mask_b, overrides_b = compute_copy_override(
        state, slots, generations, live_rows, boundary, max_drafts=4, valid_vocabulary=128000,
    )
    assert applied_b.tolist() == [0] and mask_b.tolist() == [0] and overrides_b.eq(0).all()

    # Oversized valid_vocabulary clamps to requests.vocab_size (129280).
    oversized = CopyDraftInputs.allocate(1, 4, torch.device("cpu"))
    oversized.copy_token_ids[0] = torch.tensor([10, 129279, 129280, 12], dtype=torch.int64)
    oversized.copy_token_count[0] = 4
    oversized.copy_consumed_tokens[0] = 10
    oversized.copy_generation[0] = 5
    applied_o, _, overrides_o = compute_copy_override(
        state, slots, generations, live_rows, oversized, max_drafts=4, valid_vocabulary=200000,
    )
    assert applied_o.tolist() == [2]
    assert overrides_o[0].tolist() == [10, 129279, 0, 0]

    for bad_vocab in (0, -1, True, 128000.0):
        with pytest.raises(ValueError, match="valid_vocabulary"):
            compute_copy_override(
                state, slots, generations, live_rows, copy_inputs,
                max_drafts=4, valid_vocabulary=bad_vocab,
            )

    # PreparedParallelDraftRound.propose_copy forwards target.valid_vocabulary to compute_copy_override.
    owner = SimpleNamespace(
        requests=state,
        inputs=SimpleNamespace(
            row_slot_ids=slots,
            row_generations=generations,
            live_rows=live_rows,
            query_lengths=torch.tensor([5], dtype=torch.int32),
        ),
        generation=torch.tensor([5], dtype=torch.int64),
        offset=torch.tensor([0], dtype=torch.int64),
        copy_inputs=copy_inputs,
        completion=None,
    )
    op = object.__new__(parallel_draft.PreparedParallelDraftRound)
    op.owner, op.batch, op.width = owner, 1, 5
    op.copy_only, op.copy_drafting = True, True
    op.draft = None
    op.point_mass_proposal = True
    op.vocabulary_parallel = True
    op.operations = (SimpleNamespace(valid_vocabulary=128000, grammar_delivery=None), (), None, None)
    validated = SimpleNamespace(lengths=torch.tensor([5], dtype=torch.int32), positions=torch.zeros(5, dtype=torch.int32))
    op.validator = SimpleNamespace(
        validate=lambda: (None, None),
        begin=lambda _totals, present=None: validated,
    )
    op.validation = lambda x: x
    captured = {}
    op.verify = lambda **kwargs: (captured.update(kwargs), "ok")[1]
    proposal, _ = op.propose_copy()
    assert captured["token_limits"].tolist() == [3]
    assert captured["copy_offered_mask"].tolist() == [3]
    assert proposal.drafts[0].tolist() == [10, 127999, 0, 0]

