# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for qualify/host_cache_isolation.py repeat isolation, eviction fallback, and pass checks."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from qualify import host_cache_isolation as iso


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


def test_runs_passed_checks_every_repeat_errors_and_host_restore():
    assert iso.runs_passed([_ok_run(), _ok_run()])
    assert not iso.runs_passed([])
    # Earlier repeat failing must not be masked by a passing final repeat.
    assert not iso.runs_passed([_ok_run(within=False), _ok_run(within=True)])
    # Zero host hits in inbound restore fails even if latency metrics pass.
    assert not iso.runs_passed([_ok_run(host_verified=False)])
    # Request errors fail even if percentiles pass.
    assert not iso.runs_passed([_ok_run(decode_errors=1)])


def test_main_uses_distinct_nonce_per_repeat_and_same_nonce_within_repeat(tmp_path, monkeypatch):
    seen: list[tuple[str, str]] = []

    def fake_measure(args, label: str, extra: list[str]) -> dict:
        seen.append((label, args.nonce))
        data = {
            "decode": {
                "round_p50_us": 100.0,
                "round_p99_us": 200.0,
                "ttft_p50_ms": 50.0,
                "ttft_p99_ms": 80.0,
                "tokens_per_second": 100.0,
                "errors": 0,
                "host_stored": 10,
                "host_bytes_out": 1024,
                "host_store_skipped": 0,
            },
            "prefill": {"prefill_tokens_per_second_median": 1000.0, "errors": 0},
        }
        if label.startswith("offload"):
            data["inbound"] = {
                "prompt_tokens": 32000,
                "cold_ttft_ms": 1000.0,
                "gpu_hit_ttft_ms": 10.0,
                "host_restore_ttft_ms": 100.0,
                "errors": 0,
                "host_hits": 1,
                "host_restore_verified": True,
                "host_inbound_bytes_per_second": 1e9,
            }
        return data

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
    assert seen[0][1] != seen[2][1]
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["runs"][0]["nonce"] != report["runs"][1]["nonce"]


def test_inbound_latency_escalates_to_long_fillers_when_short_fillers_do_not_evict(tmp_path, monkeypatch):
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
    assert any("-evict-long-0" in p for p in prompts_sent)


def test_runs_passed_rejects_incomplete_metrics_and_missing_restore_ttft():
    incomplete = _ok_run()
    incomplete["comparison"] = [row for row in incomplete["comparison"] if row["metric"] != "prefill tokens/s (median)"]
    assert not iso.runs_passed([incomplete])

    zero_prefill = _ok_run()
    for row in zero_prefill["comparison"]:
        if row["metric"] == "prefill tokens/s (median)":
            row["baseline"] = 0.0
            row["change"] = float("nan")
            row["within_2_percent"] = False
    assert not iso.runs_passed([zero_prefill])

    no_restore_ttft = _ok_run()
    no_restore_ttft["offload"]["inbound"]["host_restore_ttft_ms"] = None
    assert not iso.runs_passed([no_restore_ttft])


def test_compare_keeps_invalid_metrics_as_failures():
    import math

    baseline = {"decode": {"round_p50_us": 100.0, "round_p99_us": 200.0, "ttft_p50_ms": 50.0,
                           "ttft_p99_ms": 80.0, "tokens_per_second": 100.0},
                "prefill": {"prefill_tokens_per_second_median": 0.0}}
    offload = {"decode": {"round_p50_us": 100.5, "round_p99_us": 201.0, "ttft_p50_ms": 50.2,
                          "ttft_p99_ms": 80.3, "tokens_per_second": 100.4},
               "prefill": {"prefill_tokens_per_second_median": 1000.0}}
    rows = iso.compare(baseline, offload)
    assert len(rows) == len(iso.COMPARED_METRICS)
    prefill = next(row for row in rows if row[0] == "prefill tokens/s (median)")
    assert math.isnan(prefill[3]) and prefill[4] is False


def test_failed_filler_requests_are_counted_and_fail_restore(tmp_path, monkeypatch):
    def fake_stream(base_url, request, timeout):
        content = request["messages"][0]["content"]
        failed = "Filler " in content or "-evict-long-" in content
        base_error = ["HTTP 500: filler failed", "TimeoutError: filler timed out"] if failed else []
        return {
            "status": 200 if not failed else 500,
            "done": not failed,
            "tokens": [1] if not failed else [],
            "content": "ok" if not failed else "",
            "usage": {"prompt_tokens": 32000, "completion_tokens": 1, "total_tokens": 32001} if not failed else None,
            "reused": 32000,
            "errors": list(base_error),
            "core_ns": [150_000_000] if not failed else [],
            "performance": {"ingress_ns": 50_000_000},
        }

    def fake_wait_quiescent(run, name, timeout):
        return {
            "flare_snapshot_capacity": 2,
            "flare_host_cache_hits_total": 0,
            "flare_host_cache_bytes_in_total": 0,
            "flare_host_cache_inbound_bytes_per_second": 0,
        }

    monkeypatch.setattr(iso, "stream", fake_stream)
    monkeypatch.setattr(iso, "wait_quiescent", fake_wait_quiescent)
    monkeypatch.setattr(iso, "resource_totals", lambda m: {"snapshots": int(m["flare_snapshot_capacity"])})

    args = SimpleNamespace(nonce="abc123", prefill_sentences=4, timeout=30, artifacts=tmp_path)
    server = SimpleNamespace(url="http://127.0.0.1:8061")
    summary = iso.inbound_latency(server, None, "test-model", args, "offload")
    assert summary["filler_errors"], "filler failures must be retained, not discarded"
    assert summary["errors"] >= len(summary["filler_errors"])
    assert summary["host_restore_verified"] is False


def test_truncated_sse_stream_is_flagged_incomplete(monkeypatch):
    class FakeResponse:
        status = 200
        def __init__(self):
            self.lines = [
                b'data: {"choices":[{"delta":{"content":"hi"},"token_ids":[1],"token_timestamps_ns":[100]}],'
                b'"performance":{"ingress_ns":50},"usage":{"prompt_tokens":3,"completion_tokens":1}}\n',
                b"\n",
            ]
        def readline(self, _limit):
            return self.lines.pop(0) if self.lines else b""
        def read(self, _limit):
            return b""

    class FakeConnection:
        def __init__(self, *args, **kwargs):
            pass
        def request(self, *args, **kwargs):
            pass
        def getresponse(self):
            return FakeResponse()
        def close(self):
            pass

    monkeypatch.setattr(iso.http.client, "HTTPConnection", FakeConnection)
    observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
    assert observation["done"] is False
    assert any("DONE" in error for error in observation["errors"])
    assert "stream incomplete (no [DONE])" in iso._observation_problems(observation)


def test_missing_usage_and_timestamps_are_observation_problems():
    complete = {
        "status": 200, "done": True, "tokens": [1], "core_ns": [100],
        "performance": {"ingress_ns": 50}, "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    }
    assert iso._observation_problems(complete) == []
    assert "invalid usage.prompt_tokens" in iso._observation_problems({**complete, "usage": {}})
    assert "invalid usage.completion_tokens" in " ".join(
        iso._observation_problems({**complete, "usage": {"prompt_tokens": 3}})
    )
    assert "missing token timestamps" in iso._observation_problems({**complete, "core_ns": []})
    assert "no output tokens" in iso._observation_problems({**complete, "tokens": []})
    assert "missing performance.ingress_ns" in iso._observation_problems({**complete, "performance": {}})


def test_incomplete_run_serializes_strict_json_failure(tmp_path, monkeypatch):
    def fake_measure(args, label, extra):
        data = {
            "decode": {"round_p50_us": 100.0, "round_p99_us": 200.0, "ttft_p50_ms": 50.0,
                       "ttft_p99_ms": 80.0, "tokens_per_second": 100.0, "errors": 0,
                       "host_stored": 10, "host_bytes_out": 1024, "host_store_skipped": 0},
            "prefill": {"prefill_tokens_per_second_median": None, "errors": 0},
        }
        if label.startswith("offload"):
            data["inbound"] = {"errors": 0, "host_hits": 1, "host_restore_verified": True,
                               "host_restore_ttft_ms": 100.0, "host_inbound_bytes_per_second": 1e9,
                               "prompt_tokens": 32000, "cold_ttft_ms": 1000.0, "gpu_hit_ttft_ms": 10.0}
        return data

    monkeypatch.setattr(iso, "measure", fake_measure)
    monkeypatch.setattr("sys.argv", ["host_cache_isolation.py", "--core", str(tmp_path / "core"),
                                     "--artifacts", str(tmp_path / "out")])
    assert iso.main() != 0
    raw = (tmp_path / "out" / "report.json").read_text()
    assert "NaN" not in raw
    def reject_constant(value):
        raise ValueError(f"non-standard JSON constant {value}")
    report = json.loads(raw, parse_constant=reject_constant)
    prefill = next(row for row in report["runs"][0]["comparison"]
                   if row["metric"] == "prefill tokens/s (median)")
    assert prefill["change"] is None
    assert prefill["within_2_percent"] is False


def test_partial_timestamps_and_inconsistent_counts_are_rejected():
    base = {
        "status": 200, "done": True, "tokens": [1, 2, 3], "core_ns": [100, 200, 300],
        "performance": {"ingress_ns": 50}, "usage": {"prompt_tokens": 32, "completion_tokens": 3},
    }
    assert iso._observation_problems(base) == []
    assert "token/timestamp count mismatch" in " ".join(
        iso._observation_problems({**base, "core_ns": [100, 200]})
    )
    assert "does not match 3 observed tokens" in " ".join(
        iso._observation_problems({**base, "usage": {"prompt_tokens": 32, "completion_tokens": 32}})
    )
    assert "invalid usage.completion_tokens" in " ".join(
        iso._observation_problems({**base, "usage": {"prompt_tokens": 32, "completion_tokens": 0}})
    )
    assert "invalid usage.prompt_tokens" in " ".join(
        iso._observation_problems({**base, "usage": {"prompt_tokens": 0, "completion_tokens": 3}})
    )
    assert "not monotonic" in " ".join(
        iso._observation_problems({**base, "core_ns": [100, 90, 300]})
    )
    assert "non-positive ingress-to-first-token duration" in " ".join(
        iso._observation_problems({**base, "performance": {"ingress_ns": 150}})
    )
    observation = dict(base, core_ns=[100, 200])
    iso._validate_observation(observation)
    assert any("token/timestamp count mismatch" in error for error in observation["errors"])


def test_nonfinite_raw_summaries_serialize_strictly(tmp_path, monkeypatch):
    def fake_measure(args, label, extra):
        decode = {"round_p50_us": 100.0, "round_p99_us": 200.0, "ttft_p50_ms": 50.0,
                  "ttft_p99_ms": 80.0, "tokens_per_second": 100.0, "errors": 0,
                  "host_stored": 10, "host_bytes_out": 1024, "host_store_skipped": 0}
        if label.startswith("offload"):
            decode["round_p50_us"] = float("nan")
            decode["tokens_per_second"] = float("inf")
        data = {"decode": decode, "prefill": {"prefill_tokens_per_second_median": 1000.0, "errors": 0}}
        if label.startswith("offload"):
            data["inbound"] = {"errors": 0, "host_hits": 1, "host_restore_verified": True,
                               "host_restore_ttft_ms": 100.0, "host_inbound_bytes_per_second": 1e9,
                               "prompt_tokens": 32000, "cold_ttft_ms": 1000.0, "gpu_hit_ttft_ms": 10.0}
        return data

    monkeypatch.setattr(iso, "measure", fake_measure)
    monkeypatch.setattr("sys.argv", ["host_cache_isolation.py", "--core", str(tmp_path / "core"),
                                     "--artifacts", str(tmp_path / "out")])
    assert iso.main() != 0
    raw = (tmp_path / "out" / "report.json").read_text()
    assert "NaN" not in raw and "Infinity" not in raw

    def reject_constant(value):
        raise ValueError(f"non-standard JSON constant {value}")

    report = json.loads(raw, parse_constant=reject_constant)
    assert report["runs"][0]["offload"]["decode"]["round_p50_us"] is None
    assert report["runs"][0]["offload"]["decode"]["tokens_per_second"] is None
    row = next(row for row in report["runs"][0]["comparison"]
               if row["metric"] == "decode round p50 (us)")
    assert row["change"] is None and row["within_2_percent"] is False


def _fake_http(monkeypatch, lines):
    class FakeResponse:
        status = 200
        def __init__(self):
            self.lines = list(lines)
        def readline(self, _limit):
            return self.lines.pop(0) if self.lines else b""
        def read(self, _limit):
            return b""

    class FakeConnection:
        def __init__(self, *args, **kwargs):
            pass
        def request(self, *args, **kwargs):
            pass
        def getresponse(self):
            return FakeResponse()
        def close(self):
            pass

    monkeypatch.setattr(iso.http.client, "HTTPConnection", FakeConnection)


def test_misaligned_timestamps_across_events_are_flagged(monkeypatch):
    event1 = (b'data: {"choices":[{"delta":{"content":"ab"},"token_ids":[1,2],'
              b'"token_timestamps_ns":[2000000]}],"performance":{"ingress_ns":100},'
              b'"usage":{"prompt_tokens":32,"completion_tokens":3}}\n')
    event2 = (b'data: {"choices":[{"delta":{"content":"c"},"token_ids":[3],'
              b'"token_timestamps_ns":[4000000,6000000]}]}\n')
    _fake_http(monkeypatch, [event1, b"\n", event2, b"\n", b"data: [DONE]\n", b"\n"])
    observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
    assert observation["tokens"] == []
    assert any("count mismatch in event" in error for error in observation["errors"])
    assert iso._observation_problems(observation)


def test_null_timestamps_do_not_crash_stream_or_workloads(tmp_path, monkeypatch):
    event = (b'data: {"choices":[{"delta":{"content":"a"},"token_ids":[1],'
             b'"token_timestamps_ns":[null]}],"performance":{"ingress_ns":100},'
             b'"usage":{"prompt_tokens":32,"completion_tokens":1}}\n')
    _fake_http(monkeypatch, [event, b"\n", b"data: [DONE]\n", b"\n"])
    observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
    assert any("non-integer token timestamp" in error for error in observation["errors"])
    assert iso._observation_problems(observation)

    # Aggregation/arithmetic must tolerate malformed timestamps once validation has flagged them.
    malformed = {
        "tokens": [1], "content": "a", "core_ns": [None, "bad"], "deliveries": [],
        "performance": {"ingress_ns": 50}, "usage": {"prompt_tokens": 32, "completion_tokens": 1},
        "reused": None, "errors": [], "done": True, "status": 200,
    }
    iso._validate_observation(malformed)
    assert malformed["errors"]
    summary = iso.summarize_itl([malformed])
    assert summary["errors"] >= 1
    assert summary["tokens"] == 1
    assert iso.round_intervals([1, None, "bad", 5_000_000]) == [4_999_999]


def test_workloads_report_invalid_timestamps_without_raising(tmp_path, monkeypatch):
    def malformed_stream(base_url, request, timeout):
        return {
            "tokens": [1], "content": "a", "core_ns": [None], "deliveries": [],
            "performance": {"ingress_ns": 100}, "usage": {"prompt_tokens": 32, "completion_tokens": 1},
            "reused": None, "errors": [], "done": True, "status": 200,
        }

    def fake_wait(run, name, timeout):
        return {"flare_snapshot_capacity": 0, "flare_host_cache_hits_total": 0,
                "flare_host_cache_bytes_in_total": 0,
                "flare_host_cache_inbound_bytes_per_second": 0}

    monkeypatch.setattr(iso, "stream", malformed_stream)
    monkeypatch.setattr(iso, "wait_quiescent", fake_wait)
    monkeypatch.setattr(iso, "resource_totals", lambda m: {"snapshots": 0})
    server = SimpleNamespace(url="http://127.0.0.1:8061")

    decode_args = SimpleNamespace(nonce="n", seconds=0.001, concurrency=1, prompt_sentences=1,
                                  answer_tokens=1, timeout=5, artifacts=tmp_path)
    decode = iso.decode_workload(server, None, "m", decode_args, "decode")
    assert decode["errors"] > 0
    assert decode["tokens_per_second"] >= 0

    prefill_args = SimpleNamespace(nonce="n", prefill_count=1, prefill_sentences=1, timeout=5,
                                   artifacts=tmp_path)
    prefill = iso.prefill_workload(server, None, "m", prefill_args, "prefill")
    assert prefill["errors"] > 0
    assert prefill["prefill_tokens_per_second_median"] is None

    inbound_args = SimpleNamespace(nonce="n", prefill_sentences=1, timeout=5, artifacts=tmp_path)
    inbound = iso.inbound_latency(server, None, "m", inbound_args, "offload")
    assert inbound["errors"] > 0
    assert inbound["host_restore_verified"] is False


def test_orphan_timestamps_and_string_token_ids_fail_closed(monkeypatch):
    orphan = (b'data: {"choices":[{"delta":{"content":"a"},"token_timestamps_ns":[2000000]}],'
              b'"performance":{"ingress_ns":100},"usage":{"prompt_tokens":32,"completion_tokens":1}}\n')
    _fake_http(monkeypatch, [orphan, b"\n", b"data: [DONE]\n", b"\n"])
    observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
    assert any("count mismatch in event" in error for error in observation["errors"])
    assert observation["tokens"] == []
    assert iso._observation_problems(observation)

    string_ids = (b'data: {"choices":[{"delta":{"content":"a"},"token_ids":["1"],'
                  b'"token_timestamps_ns":[2000000]}],"performance":{"ingress_ns":100},'
                  b'"usage":{"prompt_tokens":32,"completion_tokens":1}}\n')
    _fake_http(monkeypatch, [string_ids, b"\n", b"data: [DONE]\n", b"\n"])
    observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
    assert any("non-integer token id" in error for error in observation["errors"])
    assert observation["tokens"] == []
    assert iso._observation_problems(observation)


def test_malformed_metadata_types_fail_without_crashing(tmp_path, monkeypatch):
    event = (b'data: {"choices":[{"delta":{"content":"a"},"token_ids":[1],'
             b'"token_timestamps_ns":[200]}],"performance":"not-a-dict","usage":["not","a","dict"]}\n')
    _fake_http(monkeypatch, [event, b"\n", b"data: [DONE]\n", b"\n"])
    observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
    assert any("invalid performance metadata type" in error for error in observation["errors"])
    assert any("invalid usage metadata type" in error for error in observation["errors"])
    assert iso._observation_problems(observation)

    malformed = {
        "tokens": [1], "content": "a", "core_ns": [200], "deliveries": [],
        "performance": "not-a-dict", "usage": ["not", "a", "dict"],
        "reused": None, "errors": [], "done": True, "status": 200,
    }
    iso._validate_observation(malformed)
    assert malformed["errors"]
    assert iso.summarize_itl([malformed])["errors"] >= 1
    assert iso._valid_ingress(malformed) is None

    def malformed_stream(base_url, request, timeout):
        return dict(malformed, errors=[])

    def fake_wait(run, name, timeout):
        return {"flare_snapshot_capacity": 0, "flare_host_cache_hits_total": 0,
                "flare_host_cache_bytes_in_total": 0,
                "flare_host_cache_inbound_bytes_per_second": 0}

    monkeypatch.setattr(iso, "stream", malformed_stream)
    monkeypatch.setattr(iso, "wait_quiescent", fake_wait)
    monkeypatch.setattr(iso, "resource_totals", lambda m: {"snapshots": 0})
    server = SimpleNamespace(url="http://127.0.0.1:8061")
    prefill_args = SimpleNamespace(nonce="n", prefill_count=1, prefill_sentences=1, timeout=5,
                                   artifacts=tmp_path)
    prefill = iso.prefill_workload(server, None, "m", prefill_args, "prefill")
    assert prefill["errors"] > 0
    inbound_args = SimpleNamespace(nonce="n", prefill_sentences=1, timeout=5, artifacts=tmp_path)
    inbound = iso.inbound_latency(server, None, "m", inbound_args, "offload")
    assert inbound["errors"] > 0
    assert inbound["prompt_tokens"] is None


def test_falsy_typed_token_fields_and_malformed_structure_fail_closed(monkeypatch):
    # Empty string token_ids and integer timestamps were falsy; both must still be type-checked.
    for bad in (
        b'{"choices":[{"delta":{"content":"a"},"token_ids":"","token_timestamps_ns":[]}],'
        b'"performance":{"ingress_ns":100},"usage":{"prompt_tokens":32,"completion_tokens":1}}',
        b'{"choices":[{"delta":{"content":"a"},"token_ids":[],"token_timestamps_ns":0}],'
        b'"performance":{"ingress_ns":100},"usage":{"prompt_tokens":32,"completion_tokens":1}}',
    ):
        event = b"data: " + bad + b"\n"
        _fake_http(monkeypatch, [event, b"\n", b"data: [DONE]\n", b"\n"])
        observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
        assert any("must be a list" in error for error in observation["errors"]), observation
        assert iso._observation_problems(observation)

    # Malformed choices/delta types must be reported, not raised.
    bad_events = [
        b'{"choices":null,"performance":{"ingress_ns":100},"usage":{"prompt_tokens":32,"completion_tokens":1}}',
        b'{"choices":[null],"performance":{"ingress_ns":100},"usage":{"prompt_tokens":32,"completion_tokens":1}}',
        b'{"choices":[{"delta":{"content":123},"token_ids":[1],"token_timestamps_ns":[200]}],'
        b'"performance":{"ingress_ns":100},"usage":{"prompt_tokens":32,"completion_tokens":1}}',
        b'[1,2,3]',
    ]
    for bad in bad_events:
        event = b"data: " + bad + b"\n"
        _fake_http(monkeypatch, [event, b"\n", b"data: [DONE]\n", b"\n"])
        observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
        assert observation["errors"], bad
        iso._validate_observation(observation)
        assert observation["errors"]


def test_explicit_null_token_and_delta_fields_fail_closed(monkeypatch):
    base = ('"performance":{"ingress_ns":100},"usage":{"prompt_tokens":32,"completion_tokens":1}')
    cases = [
        b'{"choices":[{"delta":{"content":"a"},"token_ids":null,"token_timestamps_ns":[200]}],' + base.encode() + b'}',
        b'{"choices":[{"delta":{"content":"a"},"token_ids":[1],"token_timestamps_ns":null}],' + base.encode() + b'}',
        b'{"choices":[{"delta":null,"token_ids":[1],"token_timestamps_ns":[200]}],' + base.encode() + b'}',
        b'{"choices":[{"delta":{"content":null},"token_ids":[1],"token_timestamps_ns":[200]}],' + base.encode() + b'}',
    ]
    for bad in cases:
        event = b"data: " + bad + b"\n"
        _fake_http(monkeypatch, [event, b"\n", b"data: [DONE]\n", b"\n"])
        observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
        assert observation["errors"], bad
        iso._validate_observation(observation)
        assert observation["errors"]

    # A valid token-bearing event alongside a content-only delta (empty content) still passes.
    valid = (b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n')
    token_event = (b'data: {"choices":[{"delta":{"content":"a"},"token_ids":[1],'
                   b'"token_timestamps_ns":[200]}],"performance":{"ingress_ns":100},'
                   b'"usage":{"prompt_tokens":32,"completion_tokens":1}}\n')
    _fake_http(monkeypatch, [valid, b"\n", token_event, b"\n", b"data: [DONE]\n", b"\n"])
    observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
    assert observation["errors"] == []
    assert observation["tokens"] == [1]
    assert observation["core_ns"] == [200]
    assert iso._observation_problems(observation) == []


def test_explicit_null_arrays_are_discriminated_and_terminal_usage_required(monkeypatch):
    # A valid token event followed by malformed null-array chunks must fail on the specific type error.
    valid = (b'data: {"choices":[{"delta":{"content":"a"},"token_ids":[1],'
             b'"token_timestamps_ns":[200]}],"performance":{"ingress_ns":100},'
             b'"usage":{"prompt_tokens":32,"completion_tokens":1}}\n')
    cases = [
        (b'{"choices":[{"token_ids":null,"token_timestamps_ns":[]}]}', "token_ids must be a list"),
        (b'{"choices":[{"token_ids":[],"token_timestamps_ns":null}]}', "token_timestamps_ns must be a list"),
    ]
    for bad, expected in cases:
        bad_event = b"data: " + bad + b"\n"
        _fake_http(monkeypatch, [valid, b"\n", bad_event, b"\n", b"data: [DONE]\n", b"\n"])
        observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
        assert any(expected in error for error in observation["errors"]), observation["errors"]
        assert observation["tokens"] == [1]

    # Earlier usage followed by a terminal null or missing usage must fail.
    token = (b'data: {"choices":[{"delta":{"content":"a"},"token_ids":[1],'
             b'"token_timestamps_ns":[200]}],"performance":{"ingress_ns":100},'
             b'"usage":{"prompt_tokens":32,"completion_tokens":1}}\n')
    finish_null = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":null}\n'
    finish_missing = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n'
    for final_event in (finish_null, finish_missing):
        _fake_http(monkeypatch, [token, b"\n", final_event, b"\n", b"data: [DONE]\n", b"\n"])
        observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
        assert any("final event missing valid usage record" in error for error in observation["errors"]), observation["errors"]
        iso._validate_observation(observation)
        assert any("final event missing valid usage record" in error for error in observation["errors"])

    # A terminal usage-only chunk after a finish chunk (the server's schema) is accepted.
    finish = (b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"performance":{"ingress_ns":100},'
              b'"usage":null}\n')
    usage_only = (b'data: {"choices":[],"usage":{"prompt_tokens":32,"completion_tokens":1},'
                  b'"performance":{"ingress_ns":100}}\n')
    _fake_http(monkeypatch, [token, b"\n", finish, b"\n", usage_only, b"\n", b"data: [DONE]\n", b"\n"])
    observation = iso.stream("http://127.0.0.1:1", {"messages": []}, 5)
    assert observation["errors"] == []
    assert observation["tokens"] == [1]
    assert observation["usage"]["prompt_tokens"] == 32
    assert iso._observation_problems(observation) == []
