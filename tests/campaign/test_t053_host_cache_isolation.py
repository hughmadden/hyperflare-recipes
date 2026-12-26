# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T053 / DSF-B053: host_cache_isolation repeat isolation and fail-closed checks."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


def _measure_data(*, within: bool, errors: int = 0, host_hits: int = 1) -> dict:
    baseline_p50 = 100.0
    offload_p50 = 100.5 if within else 150.0
    data = {
        "decode": {
            "round_p50_us": baseline_p50,
            "round_p99_us": 200.0,
            "ttft_p50_ms": 50.0,
            "ttft_p99_ms": 80.0,
            "tokens_per_second": 100.0,
            "errors": errors,
            "host_stored": 10,
            "host_bytes_out": 1024,
            "host_store_skipped": 0,
        },
        "prefill": {"prefill_tokens_per_second_median": 1000.0, "errors": 0},
    }
    data["decode"]["round_p50_us"] = baseline_p50
    # Offload measurement is patched per call by the fake below; keep placeholder keys.
    return data


def _offload_data(*, within: bool, errors: int = 0, host_hits: int = 1) -> dict:
    data = _measure_data(within=within, errors=errors, host_hits=host_hits)
    data["decode"]["round_p50_us"] = 100.5 if within else 150.0
    data["inbound"] = {
        "prompt_tokens": 32000,
        "cold_ttft_ms": 1000.0,
        "gpu_hit_ttft_ms": 10.0,
        "host_restore_ttft_ms": 100.0,
        "errors": errors,
        "host_hits": host_hits,
        "host_restore_verified": host_hits >= 1 and errors == 0,
        "eviction_long_fillers": 0,
        "host_bytes_in": 65536,
        "host_inbound_bytes_per_second": 1e9,
    }
    return data


def test_t053a_host_cache_repeat_uses_distinct_base_nonce(tmp_path, monkeypatch):
    from qualify import host_cache_isolation as iso

    seen: list[tuple[str, str]] = []
    repeat_state = {"index": 0}

    def fake_measure(args, label: str, extra: list[str]) -> dict:
        seen.append((label, args.nonce))
        if label.startswith("baseline"):
            return _measure_data(within=True)
        return _offload_data(within=True)

    monkeypatch.setattr(iso, "measure", fake_measure)
    monkeypatch.setattr(
        "sys.argv",
        [
            "host_cache_isolation.py",
            "--core",
            str(tmp_path / "core"),
            "--artifacts",
            str(tmp_path / "out"),
            "--disk",
            str(tmp_path / "disk"),
            "--repeat",
            "2",
        ],
    )
    rc = iso.main()
    assert rc == 0
    assert [label for label, _ in seen] == ["baseline-0", "offload-0", "baseline-1", "offload-1"]
    assert seen[0][1] == seen[1][1]
    assert seen[2][1] == seen[3][1]
    assert seen[0][1] != seen[2][1], (
        f"repeat 0 and repeat 1 reused nonce {seen[0][1]!r}; disk-backed records leak across repeats"
    )
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert "nonce" in report["runs"][0] and "nonce" in report["runs"][1]
    assert report["runs"][0]["nonce"] != report["runs"][1]["nonce"]


def test_t053b_runs_passed_checks_every_repeat_errors_and_host_restore():
    from qualify import host_cache_isolation as iso

    assert hasattr(iso, "runs_passed"), (
        "host_cache_isolation must expose runs_passed() validating all repeats, errors and host restore"
    )

    def _ok_run(within: bool = True, host_verified: bool = True, decode_errors: int = 0) -> dict:
        return {
            "baseline": {"decode": {"errors": decode_errors}, "prefill": {"errors": 0}},
            "offload": {
                "decode": {"errors": 0},
                "prefill": {"errors": 0},
                "inbound": {
                    "errors": 0,
                    "host_hits": 1 if host_verified else 0,
                    "host_restore_verified": host_verified,
                    "host_restore_ttft_ms": 100.0,
                },
            },
            "comparison": [
                {"metric": "decode round p50 (us)", "baseline": 100.0, "offload": 100.5, "change": 0.005, "within_2_percent": within},
                {"metric": "decode round p99 (us)", "baseline": 200.0, "offload": 201.0, "change": 0.005, "within_2_percent": within},
                {"metric": "first token p50 (ms)", "baseline": 50.0, "offload": 50.2, "change": 0.004, "within_2_percent": within},
                {"metric": "first token p99 (ms)", "baseline": 80.0, "offload": 80.3, "change": 0.00375, "within_2_percent": within},
                {"metric": "decode tokens/s", "baseline": 100.0, "offload": 100.4, "change": 0.004, "within_2_percent": within},
                {"metric": "prefill tokens/s (median)", "baseline": 1000.0, "offload": 1005.0, "change": 0.005, "within_2_percent": within},
            ],
        }

    assert iso.runs_passed([_ok_run(), _ok_run()])
    assert not iso.runs_passed([])
    assert not iso.runs_passed([_ok_run(within=False), _ok_run(within=True)])
    assert not iso.runs_passed([_ok_run(host_verified=False)])
    assert not iso.runs_passed([_ok_run(decode_errors=1)])


def test_t053c_main_fails_when_earlier_repeat_or_host_restore_fails(tmp_path, monkeypatch):
    from qualify import host_cache_isolation as iso

    repeat_state = {"measure": 0}

    def fake_measure(args, label: str, extra: list[str]) -> dict:
        if label.startswith("baseline"):
            return _measure_data(within=True)
        repeat_state["measure"] += 1
        # First repeat latency fails (earlier repeat), second repeat passes.
        return _offload_data(within=repeat_state["measure"] != 1)

    monkeypatch.setattr(iso, "measure", fake_measure)
    monkeypatch.setattr(
        "sys.argv",
        [
            "host_cache_isolation.py",
            "--core",
            str(tmp_path / "core"),
            "--artifacts",
            str(tmp_path / "out"),
            "--disk",
            str(tmp_path / "disk"),
            "--repeat",
            "2",
        ],
    )
    assert iso.main() != 0, "main() ignored a failing earlier repeat because only runs[-1] was checked"

    # A zero host-hit restore must also fail closed on a single repeat.
    repeat_state["measure"] = 0

    def zero_hit_measure(args, label: str, extra: list[str]) -> dict:
        if label.startswith("baseline"):
            return _measure_data(within=True)
        return _offload_data(within=True, host_hits=0)

    monkeypatch.setattr(iso, "measure", zero_hit_measure)
    monkeypatch.setattr(
        "sys.argv",
        [
            "host_cache_isolation.py",
            "--core",
            str(tmp_path / "core"),
            "--artifacts",
            str(tmp_path / "out2"),
            "--disk",
            str(tmp_path / "disk"),
        ],
    )
    assert iso.main() != 0, "main() passed a repeat whose host restore reported zero host hits"


def test_t053d_inbound_latency_escalates_to_long_fillers_when_short_fillers_do_not_evict(tmp_path, monkeypatch):
    from qualify import host_cache_isolation as iso

    prompts_sent: list[str] = []
    state = {"hits": 0, "bytes_in": 0, "long_seen": 0}

    def fake_stream(base_url, request, timeout):
        content = request["messages"][0]["content"]
        prompts_sent.append(content)
        if "-evict-long-" in content:
            state["long_seen"] += 1
        elif state["long_seen"] >= 1 and "Filler " not in content:
            # Target prompt probed after long filler triggers a genuine host restore.
            state["hits"] += 1
            state["bytes_in"] += 65536
        return {
            "status": 200,
            "done": True,
            "tokens": [1],
            "content": "ok",
            "usage": {"prompt_tokens": 32000, "completion_tokens": 1, "total_tokens": 32001},
            "reused": 32000,
            "errors": [],
            "core_ns": [150_000_000],
            "performance": {"ingress_ns": 50_000_000},
        }

    def fake_wait_quiescent(run, name, timeout):
        return {
            "flare_snapshot_capacity": 2,
            "flare_host_cache_hits_total": state["hits"],
            "flare_host_cache_bytes_in_total": state["bytes_in"],
            "flare_host_cache_inbound_bytes_per_second": 1e9,
        }

    monkeypatch.setattr(iso, "stream", fake_stream)
    monkeypatch.setattr(iso, "wait_quiescent", fake_wait_quiescent)
    monkeypatch.setattr(iso, "resource_totals", lambda m: {"snapshots": int(m["flare_snapshot_capacity"])})

    args = SimpleNamespace(nonce="abc123", prefill_sentences=4, timeout=30, artifacts=tmp_path)
    server = SimpleNamespace(url="http://127.0.0.1:8061")
    summary = iso.inbound_latency(server, None, "test-model", args, "offload")
    assert summary["host_hits"] == 1
    assert summary["host_restore_verified"] is True
    assert summary["eviction_long_fillers"] == 1
    assert summary["host_bytes_in"] == 65536
    assert any("-evict-long-0" in prompt for prompt in prompts_sent)
