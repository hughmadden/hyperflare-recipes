# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T061 / DSF-B061: SM89 packed proposal depth floor must not exceed logical width."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.components import packed_speculation, parallel_draft
from hyperflare_recipes.recipes.deepseek41 import bootstrap


def _sm89_capped_catalog(monkeypatch):
    monkeypatch.setenv("FLARE_SM89_PACKED_PROPOSAL_CAP", "1")
    config = bootstrap.PreparationConfig()
    constructed = []

    class DraftRound:
        def __init__(self, owner, batch, width, name, **options):
            self.owner, self.batch, self.width, self.name = owner, batch, width, name
            self.options, self.prepared = options, False
            self.draft = SimpleNamespace(tag=(batch, width, name)) if options.get("proposal_only") else None
            constructed.append(self)

        def prepare(self):
            self.prepared = True

    class Packed:
        def __init__(self, source, target, prefix_limits, confidence_output, **options):
            self.source, self.target = source, target
            self.options = options
            assert source.prepared and target.prepared
            assert source.batch == target.batch

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", DraftRound)
    monkeypatch.setattr(packed_speculation, "PreparedPackedSpeculativeRound", Packed)

    records, buffers = [], {}

    def host_allocate(name, shape, dtype):
        value = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(device_view=value, host_view=value)

    def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
        records.append((name, forward, GraphSignature(kind, rows, tokens, tuple(fields),
            speculation_enabled=enabled, packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
            confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0)))

    bootstrap._prepare_speculation_catalog(config, SimpleNamespace(), add=add, buffers=buffers,
        forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
        host_allocate=host_allocate, device="cpu")
    return config, records, constructed


def test_t061_sm89_packed_proposal_depth_respects_logical_width(monkeypatch):
    monkeypatch.setenv("FLARE_SM89_PACKED_PROPOSAL_CAP", "1")
    config = bootstrap.PreparationConfig()
    violations = []
    for batch, logical_width, packed_tokens in config.packed_speculative_depth_shapes:
        if batch < 8:
            continue
        eff_drafts = bootstrap._packed_proposal_depth(
            batch, packed_tokens, config.draft_tokens, device="cpu"
        )
        if eff_drafts > logical_width - 1 or batch * (1 + eff_drafts) < packed_tokens:
            violations.append((batch, logical_width, packed_tokens, eff_drafts))
    assert not violations, (
        "SM89 packed proposal cap exceeds the shape's logical draft width: "
        f"{violations}"
    )


def test_t061_sm89_packed_catalog_target_width_bounded_by_logical_width(monkeypatch):
    config, records, constructed = _sm89_capped_catalog(monkeypatch)
    logical_widths = {
        (batch, tokens): width
        for batch, width, tokens in config.packed_speculative_depth_shapes
    }
    assert logical_widths
    packed_records = [
        (name, forward, signature)
        for name, forward, signature in records
        if "speculative_prefix_limits" in signature.inputs
    ]
    assert packed_records
    violations = []
    for name, forward, signature in packed_records:
        key = (signature.batch_capacity, signature.packed_token_capacity)
        if key not in logical_widths:
            # Capacity-generator shapes outside the depth-shape table keep the
            # global max width; the SM89 cap contract applies to known logical widths.
            continue
        shape_width = logical_widths[key]
        if signature.draft_tokens > shape_width - 1:
            violations.append((name, "draft_tokens", signature.draft_tokens, shape_width))
        if forward.source.width != signature.draft_tokens + 1:
            violations.append((name, "source.width", forward.source.width, shape_width))
        if forward.target.width > shape_width:
            violations.append((name, "target.width", forward.target.width, shape_width))
    assert not violations, (
        "SM89 packed catalog built verification/target graphs wider than each "
        f"shape's logical width: {violations}"
    )
