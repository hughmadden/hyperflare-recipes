# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T070 / DSF-B070: unpriced shared-round MTP contract (static audit).

The upstream TensorFold host-sync ``mtpLoneOnly``/``shared_heads`` scheduler path
does not exist in this fork: Helios prices shared speculative rounds exclusively
from measured graph durations, and the recipe speculation component has no
host-sync MTP mode.  This contract test records that fail-closed invariant.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


def _fork_roots():
    bugfix_root = Path(__file__).resolve().parents[3]
    recipes = Path(__file__).resolve().parents[2]
    inference = bugfix_root / "hyperflare-inference"
    if not inference.is_dir():
        pytest.skip(f"inference fork not found at {inference}")
    return recipes, inference


def _function_body(source: str, name: str) -> str:
    match = re.search(rf"\bfn\s+{re.escape(name)}\b", source)
    assert match, f"missing Rust function {name}"
    start = source.find("{", match.end())
    assert start != -1
    depth = 0
    for index in range(start, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[match.start():index + 1]
    raise AssertionError(f"unterminated function {name}")


def test_t070_unpriced_shared_mtp_fails_closed_on_measured_costs():
    recipes, inference = _fork_roots()
    scheduler = inference / "helios" / "src" / "scheduler"
    cost = (scheduler / "cost.rs").read_text()
    rounds = (scheduler / "rounds.rs").read_text()
    policy = (scheduler / "policy.rs").read_text()
    core = (inference / "helios" / "src" / "scheduler.rs").read_text()
    recipe_spec = (recipes / "hyperflare_recipes" / "components" / "speculation.py").read_text()

    # 1. A zero duration denotes an unmeasured graph and never wins over a measured sibling.
    min_measured = _function_body(cost, "min_measured_duration")
    assert "Some(0) => nanos" in min_measured
    assert "nanos == 0 => old" in min_measured

    # 2. Packed shared speculative durations are populated only from measured graph entries.
    refresh = _function_body(cost, "refresh_packed_durations")
    assert "key.kind != GraphKind::Speculative || key.packed == 0" in refresh
    assert "min_measured_duration(*duration, nanos)" in refresh
    assert "packed_round_durations" in _function_body(cost, "packed_round_duration")

    # 3. Adaptive shared-round pricing reads an Option duration from the measured table.
    duration = _function_body(rounds, "speculative_duration")
    assert "-> Option<u64>" in duration
    assert "packed_round_duration(batch, width)" in duration
    assert "min_measured_duration" in duration

    # 4. Candidate catalogs are built from measured graph entries and every speculative
    #    candidate is gated on an available measured duration.
    assert "self.costs.batches(GraphKind::Speculative)" in _function_body(
        core, "refresh_speculative_catalog"
    )
    speculative_loops = re.findall(
        r"for &\(batch, ref widths\) in &self\.speculative_catalog", policy
    )
    assert len(speculative_loops) >= 3
    assert "if let Some(ns) = self.speculative_duration(" in policy

    # 5. The upstream unpriced host-sync MTP mechanism has no foothold in this fork; if a
    #    future port adds it, it must be gated on measured shared-round pricing.
    for name, text in (
        ("rounds.rs", rounds),
        ("policy.rs", policy),
        ("scheduler.rs", core),
        ("components/speculation.py", recipe_spec),
    ):
        assert not re.search(r"\b(?:mtpLoneOnly|lone_only|shared_heads|host_sync)\b", text), (
            f"{name} introduces an unpriced host-sync MTP path; price shared rounds before enabling"
        )
