# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T054 / DSF-B054: metric_delta must include counters first emitted in-window."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


def test_t054a_server_metric_delta_includes_newly_emitted_labeled_counters():
    from qualify.server import metric_delta

    before = {
        "flare_requests_completed_total": 2,
        "flare_active_requests": 0,
    }
    after = {
        "flare_requests_completed_total": 6,
        "flare_active_requests": 0,
        'flare_speculative_rounds_total{batch="4",width="4"}': 125,
        'flare_speculative_gpu_nanoseconds_total{batch="4",width="4"}': 6_500_000_000,
    }
    delta = metric_delta(before, after)
    assert delta == {
        "flare_requests_completed_total": 4,
        'flare_speculative_rounds_total{batch="4",width="4"}': 125,
        'flare_speculative_gpu_nanoseconds_total{batch="4",width="4"}': 6_500_000_000,
    }


def test_t054b_speculative_benchmark_metric_delta_new_series_and_reset_guard():
    from qualify import speculative_benchmark as sb

    before = {"flare_requests_completed_total": 1}
    after = {
        "flare_requests_completed_total": 3,
        'flare_speculative_rounds_total{batch="4",width="4"}': 42,
    }
    assert sb.metric_delta(before, after) == {
        "flare_requests_completed_total": 2,
        'flare_speculative_rounds_total{batch="4",width="4"}': 42,
    }
    with pytest.raises(ValueError, match="reset"):
        sb.metric_delta(after, {"flare_requests_completed_total": 3})


def test_t054c_performance_metric_deltas_iterates_after_with_before_get():
    import qualify.performance as perf

    source = Path(perf.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Subscript)
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == "metric_deltas"
            for target in node.targets
        ):
            continue
        if not isinstance(node.value, ast.DictComp):
            continue
        found = True
        comprehension = node.value
        generator = comprehension.generators[0]
        assert isinstance(generator.iter, ast.Name) and generator.iter.id == "after", (
            "performance metric_deltas must iterate over 'after', not before.keys() & after.keys()"
        )
        assert any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "before"
            and call.func.attr == "get"
            for call in ast.walk(comprehension.value)
        ), "performance metric_deltas must use before.get(key, 0) for newly emitted counters"
    assert found, "performance.py metric_deltas assignment not found"
