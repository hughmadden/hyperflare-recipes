# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for non-power-of-two batch sizes in PreparedSpeculativeStateCommit."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, RUNNING
from hyperflare_recipes.components import speculation as spec_mod
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeCommit,
    SpeculativeAcceptance,
    SpeculativeRngState,
)


class _NoopLogprobs:
    def prepare(self):
        pass

    def functional(self, **kwargs):
        return self

    def __call__(self):
        pass

    def run(self, logits, **kwargs):
        pass


@pytest.mark.parametrize("batch", [1, 4, 6, 12, 16, 24])
def test_speculative_commit_clamps_leader_amax_for_non_power_of_two_batches(batch):
    """PreparedSpeculativeStateCommit clamps leader amax into [0, B - 1] for non-pow2 batches."""
    assert batch in spec_mod.BATCH_CAPACITIES
    w, vocab = 4, 16
    cap = max(32, batch)
    device = torch.device("cpu")
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
    live_n = max(1, batch - 1)
    requests.status[:live_n] = RUNNING
    requests.generation[:live_n] = torch.arange(1, live_n + 1, dtype=torch.int64)
    requests.consumed_tokens[:live_n] = 10
    requests.pending_token[:live_n] = 2
    requests.max_new_tokens[:live_n] = 64

    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    live_rows = torch.tensor([live_n], dtype=torch.int32, device=device)
    candidates = torch.full((batch, w), 3, dtype=torch.int64, device=device)
    candidates[:, 0] = 2

    acceptance = SpeculativeAcceptance.allocate(batch, w, device)
    acceptance.token_ids[:, :2] = torch.tensor([3, 4], dtype=torch.int64)
    acceptance.proposed_count.fill_(2)
    acceptance.accepted_drafts.fill_(1)
    acceptance.offered_drafts.fill_(w - 1)
    acceptance.valid.fill_(True)
    acceptance.rng_increment.fill_(8)

    completion = CompletionOutputs.allocate((2, cap, VECTOR_TOKENS_FIELD + w), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.tensor([1], dtype=torch.int64, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=cap)

    commit = PreparedSpeculativeCommit(
        requests, acceptance, candidates, slots, gens, live_rows,
        completion, frame, sequence, logprobs=_NoopLogprobs(), rng=rng, draft_context_lag=0,
    )
    commit.prepare()
    commit.functional()

    out = commit(None, acceptance=acceptance, inputs=candidates)
    assert out.emitted_count[:live_n].tolist() == [2] * live_n
    if live_n < batch:
        assert out.emitted_count[live_n:].tolist() == [0] * (batch - live_n)

    traced = make_fx(lambda tok_ids, prop, acc, off, val, inc, surv, inp: commit(
        None,
        acceptance=SpeculativeAcceptance(tok_ids, prop, acc, off, val, inc, surv),
        inputs=inp,
    ))(
        acceptance.token_ids,
        acceptance.proposed_count,
        acceptance.accepted_drafts,
        acceptance.offered_drafts,
        acceptance.valid,
        acceptance.rng_increment,
        acceptance.survival,
        candidates,
    )
    clamp_nodes = [
        n for n in traced.graph.nodes
        if n.op == "call_function" and "clamp" in str(n.target) and n.args[1:] == (0, batch - 1)
    ]
    assert len(clamp_nodes) >= 1, f"expected clamp(0, {batch - 1}) node in FX graph for B={batch}"
