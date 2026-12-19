# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T058 / DSF-B058: vocabulary-parallel draft allocation with active_steps == 0."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "full_proposal,expect_zeros",
    [
        (SimpleNamespace(active_steps=0), True),
        (SimpleNamespace(active_steps=2), False),
        (SimpleNamespace(), False),
    ],
)
def test_t058_parallel_draft_propose_guards_empty_draft_allocation_on_active_steps(
    monkeypatch, full_proposal, expect_zeros
):
    from hyperflare_recipes.components import parallel_draft as pd

    b, w = 2, 4
    calls = []
    real_empty = torch.empty
    real_zeros = torch.zeros

    def track_empty(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size")
        if isinstance(shape, (tuple, list)) and tuple(shape) == (b, w - 1):
            calls.append(("empty", kwargs.get("dtype")))
        return real_empty(*args, **kwargs)

    def track_zeros(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size")
        if isinstance(shape, (tuple, list)) and tuple(shape) == (b, w - 1):
            calls.append(("zeros", kwargs.get("dtype")))
        return real_zeros(*args, **kwargs)

    monkeypatch.setattr(pd.torch, "empty", track_empty)
    monkeypatch.setattr(pd.torch, "zeros", track_zeros)
    monkeypatch.setattr(pd, "row_rotary_offsets", lambda _validated: None)

    class _StopAfterAlloc(RuntimeError):
        pass

    class _Requests:
        capacity = b
        histogram = torch.zeros((b, 8), dtype=torch.int32)
        pending_token = torch.zeros(b, dtype=torch.int64)
        generation = torch.ones(b, dtype=torch.int64)
        seed = torch.zeros(b, dtype=torch.int64)

        @property
        def consumed_tokens(self):
            raise _StopAfterAlloc()

    op = object.__new__(pd.PreparedParallelDraftRound)
    op.batch, op.width = b, w
    op.generate_proposals = True
    op.operations = (None, (), None, None)
    op.vocabulary_parallel = True
    op.fuse_decode_prologue = False
    op.proposal_block = None
    op.draft = None
    op.full_proposal = full_proposal
    op.validator = SimpleNamespace(
        validate=lambda: (None, None),
        begin=lambda _v, present=None: SimpleNamespace(lengths=torch.ones(b, dtype=torch.int32)),
    )
    op.validation = lambda _inp: None
    op.owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.arange(b, dtype=torch.int32),
            query_lengths=torch.full((b,), w, dtype=torch.int32),
            request_state_rows=torch.zeros((b, 1), dtype=torch.int64),
        ),
        requests=_Requests(),
        generation=torch.ones(b, dtype=torch.int64),
        offset=torch.zeros(b, dtype=torch.int64),
        weights=SimpleNamespace(shard=SimpleNamespace(world_size=2)),
        block_size=1,
    )

    with pytest.raises(_StopAfterAlloc):
        op.propose(probabilities=torch.zeros((b, w - 1, 8), dtype=torch.float32))

    expected_alloc = "zeros" if expect_zeros else "empty"
    assert calls == [(expected_alloc, torch.int64), (expected_alloc, torch.bool)], (
        f"active_steps={getattr(full_proposal, 'active_steps', None)} allocated "
        f"{calls}; expected {expected_alloc} for drafts(int64) and valid(bool)"
    )
