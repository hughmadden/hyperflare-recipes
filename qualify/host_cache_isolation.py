# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host prefix cache isolation measurements: serving latency with and without
the host store under the copy-out and restore load the store creates.

Each workload runs against a server without a host store (the baseline) and
against a server with the configured host store, same core, flags, and GPU.
Per-token latency comes from the server's native completion timestamps
(`return_token_timestamps`), prefill throughput from prompt tokens over the
time from ingress to the first token, and restore latency from the first-token
time of a request whose prefix the host store restores compared with the same
prefix computed cold. Raw observations are written beside the summary.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import statistics
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from qualify.host_cache import Server, body, long_prompt, run_for, wait_quiescent
from qualify.server import metric_delta, resource_totals

ROOT = Path(__file__).resolve().parents[1]


def stream(base_url: str, request: dict, timeout: float) -> dict:
    """One streaming completion with native token timestamps; returns the observation."""
    url = urlsplit(base_url)
    request = {**request, "stream": True, "return_token_ids": True, "return_token_timestamps": True,
               "stream_options": {"include_usage": True}}
    payload = json.dumps(request).encode()
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
    started = time.perf_counter_ns()
    tokens, core, metadata, usage, reused, errors = [], [], {}, None, None, []
    deliveries, content = [], []
    done, http_status, last_event_usage_valid = False, None, False
    try:
        conn.request("POST", "/v1/chat/completions", body=payload,
                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = conn.getresponse()
        http_status = response.status
        if response.status != 200:
            errors.append(f"HTTP {response.status}: {response.read(1 << 16)[:200]!r}")
        data = []
        while response.status == 200 and (line := response.readline(1 << 20)):
            stripped = line.rstrip(b"\r\n")
            if stripped:
                if stripped.startswith(b"data:"):
                    data.append(stripped[5:].removeprefix(b" "))
                continue
            if not data:
                continue
            value = b"\n".join(data).decode()
            data.clear()
            if value == "[DONE]":
                done = True
                break
            event = json.loads(value)
            if not isinstance(event, dict):
                errors.append("invalid SSE event object")
                last_event_usage_valid = False
                continue
            event_usage_valid = False
            if "error" in event:
                errors.append(str(event["error"]))
            if event.get("performance") is not None:
                if isinstance(event["performance"], dict):
                    metadata = event["performance"]
                else:
                    errors.append("invalid performance metadata type")
            if "usage" in event:
                event_usage = event["usage"]
                if isinstance(event_usage, dict):
                    usage = event_usage
                    event_usage_valid = True
                elif event_usage is not None:
                    errors.append("invalid usage metadata type")
            if event.get("reused_prompt_tokens") is not None:
                reused = event["reused_prompt_tokens"]
            if "choices" in event and not isinstance(event.get("choices"), list):
                errors.append("invalid choices metadata type")
                choices = []
            else:
                choices = event.get("choices") or []
            for choice in choices:
                if not isinstance(choice, dict):
                    errors.append("invalid choice entry type")
                    continue
                if "delta" in choice:
                    delta = choice["delta"]
                    if not isinstance(delta, dict):
                        errors.append("invalid choice.delta type")
                        continue
                else:
                    delta = {}
                if "content" in delta:
                    content_part = delta["content"]
                    if isinstance(content_part, str):
                        content.append(content_part)
                    else:
                        errors.append("invalid choice.delta.content type")
                        continue
                if "token_ids" in choice:
                    raw_ids = choice["token_ids"]
                    if not isinstance(raw_ids, list):
                        errors.append("token_ids must be a list")
                        continue
                    ids = raw_ids
                else:
                    ids = []
                if "token_timestamps_ns" in choice:
                    raw_stamps = choice["token_timestamps_ns"]
                    if not isinstance(raw_stamps, list):
                        errors.append("token_timestamps_ns must be a list")
                        continue
                    stamps = raw_stamps
                else:
                    stamps = []
                if ids or stamps:
                    if any(not isinstance(token, int) or isinstance(token, bool) for token in ids):
                        errors.append("non-integer token id in event")
                        continue
                    if len(stamps) != len(ids):
                        errors.append(
                            "token/timestamp count mismatch in event "
                            f"({len(ids)} tokens, {len(stamps)} timestamps)"
                        )
                        continue
                    if any(not isinstance(stamp, int) or isinstance(stamp, bool) for stamp in stamps):
                        errors.append("non-integer token timestamp in event")
                        continue
                    tokens.extend(ids)
                    deliveries.append((time.perf_counter_ns() - started, len(ids)))
                    core.extend(stamps)
            last_event_usage_valid = event_usage_valid
    except Exception as error:
        errors.append(f"{type(error).__name__}: {error}")
        last_event_usage_valid = False
    finally:
        conn.close()
    if http_status == 200 and not done:
        errors.append("incomplete stream: connection closed before [DONE]")
    if http_status == 200 and done and not last_event_usage_valid:
        errors.append("incomplete stream: final event missing valid usage record")
    if http_status == 200 and done and not isinstance(usage, dict):
        errors.append("incomplete stream: missing usage record")
    return {"tokens": tokens, "content": "".join(content), "core_ns": core, "deliveries": deliveries,
            "performance": metadata, "usage": usage, "reused": reused, "errors": errors,
            "elapsed_ns": time.perf_counter_ns() - started, "done": done, "status": http_status}


def _observation_problems(observation: dict) -> list[str]:
    """Reasons an observation cannot support latency/throughput qualification."""
    problems = []
    if observation.get("status") != 200:
        problems.append(f"HTTP status {observation.get('status')}")
    if not observation.get("done"):
        problems.append("stream incomplete (no [DONE])")
    raw_tokens = observation.get("tokens")
    raw_core = observation.get("core_ns")
    tokens = raw_tokens if isinstance(raw_tokens, list) else []
    core = raw_core if isinstance(raw_core, list) else []
    if raw_tokens is not None and not isinstance(raw_tokens, list):
        problems.append("invalid token list")
    if raw_core is not None and not isinstance(raw_core, list):
        problems.append("invalid token timestamp list")
    if not tokens:
        problems.append("no output tokens")
    if not core:
        problems.append("missing token timestamps")
    elif len(core) != len(tokens):
        problems.append(
            f"token/timestamp count mismatch ({len(tokens)} tokens, {len(core)} timestamps)"
        )
    elif any(not isinstance(stamp, int) or isinstance(stamp, bool) for stamp in core):
        problems.append("non-integer token timestamps")
    elif any(later < earlier for earlier, later in zip(core, core[1:])):
        problems.append("token timestamps are not monotonic")
    performance = observation.get("performance")
    if not isinstance(performance, dict):
        problems.append("invalid performance metadata")
        performance = {}
    ingress = performance.get("ingress_ns")
    if not isinstance(ingress, int) or isinstance(ingress, bool):
        problems.append("missing performance.ingress_ns")
    elif core and isinstance(core[0], int) and core[0] - ingress <= 0:
        problems.append("non-positive ingress-to-first-token duration")
    usage = observation.get("usage")
    if not isinstance(usage, dict):
        problems.append("invalid usage metadata")
        usage = {}
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if not isinstance(prompt, int) or isinstance(prompt, bool) or prompt <= 0:
        problems.append("invalid usage.prompt_tokens")
    if not isinstance(completion, int) or isinstance(completion, bool) or completion <= 0:
        problems.append("invalid usage.completion_tokens")
    elif tokens and completion != len(tokens):
        problems.append(
            f"usage.completion_tokens={completion} does not match {len(tokens)} observed tokens"
        )
    return problems


def _validate_observation(observation: dict) -> list[str]:
    """Append any validation failures to the observation errors (idempotent)."""
    existing = set(observation.get("errors") or [])
    added = [problem for problem in _observation_problems(observation) if problem not in existing]
    observation.setdefault("errors", []).extend(added)
    return added


def _failed_observation(reason: str) -> dict:
    return {"tokens": [], "content": "", "core_ns": [], "deliveries": [], "performance": {},
            "usage": None, "reused": None, "errors": [reason], "elapsed_ns": 0,
            "done": False, "status": None}


def _valid_timestamps(observation: dict) -> list[int]:
    """Return token timestamps only when they align with tokens and are integer-valued."""
    stamps = observation.get("core_ns") or []
    tokens = observation.get("tokens") or []
    if not isinstance(stamps, list) or len(stamps) != len(tokens):
        return []
    if any(not isinstance(stamp, int) or isinstance(stamp, bool) for stamp in stamps):
        return []
    return stamps


def _valid_ingress(observation: dict) -> int | None:
    performance = observation.get("performance")
    ingress = performance.get("ingress_ns") if isinstance(performance, dict) else None
    if isinstance(ingress, int) and not isinstance(ingress, bool):
        return ingress
    return None


def _json_safe(value):
    """Recursively replace non-finite floats with None for strict JSON output."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))]


ROUND_GAP_NS = 1_000_000


def round_intervals(stamps: list[int]) -> list[int]:
    """Intervals between speculative rounds: tokens accepted in one round carry
    timestamps a few hundred nanoseconds apart, so gaps under one millisecond
    belong to the same round and per-token intervals would be meaningless."""
    stamps = [stamp for stamp in stamps if isinstance(stamp, int) and not isinstance(stamp, bool)]
    rounds = [stamp for index, stamp in enumerate(stamps) if index == 0 or stamp - stamps[index - 1] >= ROUND_GAP_NS]
    return [b - a for a, b in zip(rounds, rounds[1:])]


def summarize_itl(observations: list[dict]) -> dict:
    core = [interval for o in observations for interval in round_intervals(_valid_timestamps(o))]
    ttft = []
    for observation in observations:
        stamps = _valid_timestamps(observation)
        ingress = _valid_ingress(observation)
        if stamps and ingress is not None:
            ttft.append(stamps[0] - ingress)
    return {"requests": len(observations), "tokens": sum(len(o.get("tokens") or []) for o in observations),
            "errors": sum(len(o.get("errors") or []) for o in observations),
            "round_p50_us": (percentile(core, .5) or 0) / 1e3, "round_p99_us": (percentile(core, .99) or 0) / 1e3,
            "ttft_p50_ms": (percentile(ttft, .5) or 0) / 1e6, "ttft_p99_ms": (percentile(ttft, .99) or 0) / 1e6}


def decode_workload(server: Server, run, model_id: str, args, label: str) -> dict:
    """Continuous short exchanges at the configured concurrency for the configured duration."""
    before = wait_quiescent(run, f"{label}-decode-before", args.timeout)
    observations, lock = [], threading.Lock()
    deadline = time.monotonic() + args.seconds
    def worker(index: int):
        turn = 0
        try:
            while time.monotonic() < deadline:
                nonce = f"{args.nonce}-{index}-{turn}"
                messages = [{"role": "user", "content": long_prompt(nonce, args.prompt_sentences)}]
                first = stream(server.url, body(model_id, messages, args.answer_tokens), args.timeout)
                _validate_observation(first)
                messages += [{"role": "assistant", "content": first["content"]},
                             {"role": "user", "content": "Continue with one more sentence about the series."}]
                second = stream(server.url, body(model_id, messages, args.answer_tokens), args.timeout)
                _validate_observation(second)
                with lock:
                    observations.extend([first, second])
                turn += 1
        except Exception as error:  # never let a dead worker look like clean latency
            with lock:
                observations.append(_failed_observation(
                    f"worker-exception index={index} turn={turn}: {type(error).__name__}: {error}"))
    threads = [threading.Thread(target=worker, args=(index,)) for index in range(args.concurrency)]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.monotonic() - started
    after = wait_quiescent(run, f"{label}-decode-after", args.timeout)
    delta = metric_delta(before, after)
    summary = summarize_itl(observations)
    summary.update(seconds=elapsed, tokens_per_second=summary["tokens"] / elapsed,
                   publications=delta.get("flare_snapshot_publications_total", 0),
                   host_stored=delta.get("flare_host_cache_stored_total", 0),
                   host_store_skipped=delta.get("flare_host_cache_store_skipped_total", 0),
                   host_bytes_out=delta.get("flare_host_cache_bytes_out_total", 0),
                   speculative_gpu_ns=sum(v for k, v in delta.items() if k.startswith("flare_speculative_gpu_nanoseconds_total")),
                   speculative_rounds=sum(v for k, v in delta.items() if k.startswith("flare_speculative_rounds_total")))
    (args.artifacts / f"{label}-decode.json").write_text(json.dumps({"summary": summary, "observations": observations}, indent=1))
    return summary


def prefill_workload(server: Server, run, model_id: str, args, label: str) -> dict:
    """Long prompts admitted back to back, one token each; throughput from ingress to the first token."""
    before = wait_quiescent(run, f"{label}-prefill-before", args.timeout)
    rates, observations = [], []
    for index in range(args.prefill_count):
        nonce = f"{args.nonce}-prefill-{index}"
        try:
            observation = stream(server.url, body(model_id, [{"role": "user", "content": long_prompt(nonce, args.prefill_sentences)}], 1), args.timeout)
        except Exception as error:
            observation = _failed_observation(f"worker-exception index={index}: {type(error).__name__}: {error}")
        _validate_observation(observation)
        observations.append(observation)
        usage = observation.get("usage")
        prompt = usage.get("prompt_tokens", 0) if isinstance(usage, dict) else 0
        stamps = _valid_timestamps(observation)
        ingress = _valid_ingress(observation)
        if stamps and ingress is not None:
            seconds = (stamps[0] - ingress) / 1e9
            if seconds > 0 and isinstance(prompt, (int, float)) and prompt > 0:
                rates.append(prompt / seconds)
    after = wait_quiescent(run, f"{label}-prefill-after", args.timeout)
    delta = metric_delta(before, after)
    summary = {"requests": len(observations),
               "prompt_tokens": [o["usage"].get("prompt_tokens") if isinstance(o.get("usage"), dict) else None
                                 for o in observations],
               "prefill_tokens_per_second_median": statistics.median(rates) if rates else None,
               "prefill_tokens_per_second_min": min(rates) if rates else None,
               "errors": sum(len(o["errors"]) for o in observations),
               "host_stored": delta.get("flare_host_cache_stored_total", 0),
               "host_bytes_out": delta.get("flare_host_cache_bytes_out_total", 0)}
    (args.artifacts / f"{label}-prefill.json").write_text(json.dumps({"summary": summary, "observations": observations}, indent=1))
    return summary


def inbound_latency(server: Server, run, model_id: str, args, label: str) -> dict:
    """First-token time of a long prefix computed cold, hit on the GPU, and restored from the host store."""
    results = {}
    nonce = f"{args.nonce}-inbound"
    messages = [{"role": "user", "content": long_prompt(nonce, args.prefill_sentences)}]
    cold = stream(server.url, body(model_id, messages, 1), args.timeout)
    _validate_observation(cold)
    results["cold"] = cold
    wait_quiescent(run, f"{label}-inbound-cold", args.timeout)
    warm = stream(server.url, body(model_id, messages, 1), args.timeout)
    _validate_observation(warm)
    results["gpu"] = warm
    before = wait_quiescent(run, f"{label}-inbound-evict-before", args.timeout)
    capacity = resource_totals(before)["snapshots"]
    filler_errors: list[str] = []

    def run_filler(tag: str, payload: dict) -> None:
        observation = stream(server.url, body(model_id, payload, 1), args.timeout)
        _validate_observation(observation)
        filler_errors.extend(f"{tag}: {error}" for error in observation["errors"])

    for index in range(capacity + 1):
        run_filler(f"short-{index}", [{"role": "user", "content": f"Filler {nonce} {index}. Reply with one word."}])
    probe_before = wait_quiescent(run, f"{label}-inbound-evict-after", args.timeout)
    restored = stream(server.url, body(model_id, messages, 1), args.timeout)
    _validate_observation(restored)
    after = wait_quiescent(run, f"{label}-inbound-after", args.timeout)
    probe_delta = metric_delta(probe_before, after)
    host_hits = probe_delta.get("flare_host_cache_hits_total", 0)
    host_bytes_in = probe_delta.get("flare_host_cache_bytes_in_total", 0)
    long_fillers = 0
    # Under work-weighted (GDSF) GPU eviction, short 1-word fillers may fail to evict a long
    # high-work prefix when free KV pages remain. Escalate to bounded long fillers so the target
    # prefix is genuinely displaced from GPU cache before recording host restore latency.
    if host_hits == 0 and not restored["errors"]:
        for attempt in range(4):
            long_fillers += 1
            filler = [{"role": "user", "content": long_prompt(f"{nonce}-evict-long-{attempt}", args.prefill_sentences)}]
            run_filler(f"long-{attempt}", filler)
            probe_before = wait_quiescent(run, f"{label}-inbound-evict-long-{attempt}", args.timeout)
            restored = stream(server.url, body(model_id, messages, 1), args.timeout)
            _validate_observation(restored)
            after = wait_quiescent(run, f"{label}-inbound-after-long-{attempt}", args.timeout)
            probe_delta = metric_delta(probe_before, after)
            host_hits = probe_delta.get("flare_host_cache_hits_total", 0)
            host_bytes_in = probe_delta.get("flare_host_cache_bytes_in_total", 0)
            if host_hits >= 1 or restored["errors"]:
                break
    results["host"] = restored
    def ttft_ms(observation):
        stamps = _valid_timestamps(observation)
        ingress = _valid_ingress(observation)
        if stamps and ingress is not None:
            return (stamps[0] - ingress) / 1e6
        return None
    errors = sum(len(results[name]["errors"]) for name in ("cold", "gpu", "host")) + len(filler_errors)
    restore_ttft_ms = ttft_ms(restored)
    cold_usage = cold.get("usage")
    prompt_tokens = cold_usage.get("prompt_tokens") if isinstance(cold_usage, dict) else None
    summary = {"prompt_tokens": prompt_tokens,
               "cold_ttft_ms": ttft_ms(cold), "gpu_hit_ttft_ms": ttft_ms(warm), "host_restore_ttft_ms": restore_ttft_ms,
               "reused": {name: results[name]["reused"] for name in results},
               "errors": errors,
               "filler_errors": filler_errors,
               "host_hits": host_hits,
               "host_restore_verified": host_hits >= 1 and errors == 0 and restore_ttft_ms is not None and restore_ttft_ms > 0,
               "eviction_long_fillers": long_fillers,
               "host_bytes_in": host_bytes_in,
               "host_inbound_bytes_per_second": after.get("flare_host_cache_inbound_bytes_per_second", 0)}
    (args.artifacts / f"{label}-inbound.json").write_text(json.dumps({"summary": summary, "observations": results}, indent=1))
    return summary


def measure(args, label: str, extra: list[str]) -> dict:
    server = Server(args.flare, args.core, args.gpus, args.port, args.artifacts / f"{label}.log", extra)
    try:
        server.wait_ready(args.startup_timeout)
        run = run_for(server, args.artifacts / label, args.timeout)
        model_id = server.model_id()
        summary = {"decode": decode_workload(server, run, model_id, args, label),
                   "prefill": prefill_workload(server, run, model_id, args, label)}
        if not label.startswith("baseline"):
            summary["inbound"] = inbound_latency(server, run, model_id, args, label)
        return summary
    finally:
        server.stop()


COMPARED_METRICS = (
    ("decode round p50 (us)", ("decode", "round_p50_us"), False),
    ("decode round p99 (us)", ("decode", "round_p99_us"), False),
    ("first token p50 (ms)", ("decode", "ttft_p50_ms"), False),
    ("first token p99 (ms)", ("decode", "ttft_p99_ms"), False),
    ("decode tokens/s", ("decode", "tokens_per_second"), True),
    ("prefill tokens/s (median)", ("prefill", "prefill_tokens_per_second_median"), True),
)


def _finite_positive(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def compare(baseline: dict, offload: dict) -> list[tuple[str, float, float, float, bool]]:
    """Compare every expected metric; missing/invalid observations fail closed instead of vanishing."""
    rows = []
    for name, key, higher_is_better in COMPARED_METRICS:
        base = (baseline.get(key[0]) or {}).get(key[1])
        value = (offload.get(key[0]) or {}).get(key[1])
        if not _finite_positive(base) or not _finite_positive(value):
            # Keep the row so runs_passed() rejects incomplete measurements (e.g. --prefill-count 0).
            rows.append((name, base, value, float("nan"), False))
            continue
        change = (value - base) / base
        within = change >= -0.02 if higher_is_better else change <= 0.02
        rows.append((name, base, value, change, within))
    return rows


def runs_passed(runs: list[dict]) -> bool:
    """Return True only when every repeat has complete measurements, zero errors and verified host restore."""
    if not runs:
        return False
    expected = {name for name, _, _ in COMPARED_METRICS}
    for run in runs:
        comparison = run.get("comparison") or []
        names = {row.get("metric") for row in comparison}
        if names != expected or len(comparison) != len(expected):
            return False
        for row in comparison:
            change = row.get("change")
            if not isinstance(change, (int, float)) or isinstance(change, bool) or not math.isfinite(change):
                return False
            if not row.get("within_2_percent"):
                return False
        for side in ("baseline", "offload"):
            data = run.get(side) or {}
            if (data.get("decode") or {}).get("errors", 0) != 0:
                return False
            if (data.get("prefill") or {}).get("errors", 0) != 0:
                return False
        inbound = (run.get("offload") or {}).get("inbound") or {}
        if inbound.get("errors", 0) != 0 or not inbound.get("host_restore_verified", False):
            return False
        restore_ttft = inbound.get("host_restore_ttft_ms")
        if not _finite_positive(restore_ttft):
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flare", type=Path, default=ROOT / "flare-cli/target/release/flare")
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--port", type=int, default=8061)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--memory", default="24G")
    parser.add_argument("--disk", type=Path, help="record directory for the host store; omitted: memory tier only")
    parser.add_argument("--disk-limit", default="100G")
    parser.add_argument("--seconds", type=float, default=120, help="duration of the decode workload per server")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--prompt-sentences", type=int, default=16, help="about 16 tokens each")
    parser.add_argument("--answer-tokens", type=int, default=64)
    parser.add_argument("--prefill-sentences", type=int, default=2000, help="about 32K tokens")
    parser.add_argument("--prefill-count", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--flare-option", action="append", default=[], metavar="FLAG=VALUE")
    parser.add_argument("--repeat", type=int, default=1,
                        help="alternate baseline and offload servers this many times; drift between repeats bounds the noise")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if args.artifacts.exists() and any(args.artifacts.iterdir()):
        parser.error("the artifact directory must not contain a previous run")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    base_nonce = hashlib.sha256(f"isolation-{time.time_ns()}".encode()).hexdigest()[:8]
    common = [part for option in args.flare_option for part in option.split("=", 1)]
    offload = common + ["--prefix-cache-memory", args.memory]
    if args.disk is not None:
        offload += ["--prefix-cache-disk", str(args.disk), "--prefix-cache-disk-limit", args.disk_limit]
    runs = []
    for repeat in range(args.repeat):
        suffix = "" if args.repeat == 1 else f"-{repeat}"
        args.nonce = base_nonce if args.repeat == 1 else f"{base_nonce}-r{repeat}"
        baseline = measure(args, f"baseline{suffix}", common + ["--prefix-cache-memory", "0"])
        measured = measure(args, f"offload{suffix}", offload)
        def finite(value):
            return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None
        runs.append({"nonce": args.nonce, "baseline": baseline, "offload": measured, "comparison": [
            {"metric": n, "baseline": finite(b), "offload": finite(v), "change": finite(c), "within_2_percent": w}
            for n, b, v, c, w in compare(baseline, measured)]})
    report = {"configuration": {"core": str(args.core), "gpus": args.gpus, "memory": args.memory,
                                "disk": str(args.disk) if args.disk else None, "disk_limit": args.disk_limit,
                                "seconds": args.seconds, "concurrency": args.concurrency, "flare_options": common},
              "runs": runs}
    report = _json_safe(report)
    (args.artifacts / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False))
    print(f"{'metric':30} " + " ".join(f"{'base':>10} {'offload':>10} {'change':>8}" for _ in runs))
    names = [row["metric"] for row in runs[0]["comparison"]]
    for name in names:
        cells = []
        for run in runs:
            row = next((r for r in run["comparison"] if r["metric"] == name), None)
            if row is None:
                cells.append("n/a")
                continue
            base, value, change = row.get("baseline"), row.get("offload"), row.get("change")
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                   for x in (base, value, change)):
                cells.append(f"{base:10.1f} {value:10.1f} {change:+8.2%}")
            else:
                cells.append(f"{'missing':>10} {'missing':>10} {'FAIL':>8}")
        print(f"{name:30} " + " ".join(cells))
    for idx, run_entry in enumerate(runs):
        prefix = "" if len(runs) == 1 else f"[repeat {idx}] "
        measured = run_entry["offload"]
        inbound = measured.get("inbound", {})
        print(f"{prefix}inbound: prompt {inbound.get('prompt_tokens')} tokens, cold TTFT {inbound.get('cold_ttft_ms')} ms, "
              f"GPU hit TTFT {inbound.get('gpu_hit_ttft_ms')} ms, host restore TTFT {inbound.get('host_restore_ttft_ms')} ms, "
              f"host hits {inbound.get('host_hits')}, inbound {inbound.get('host_inbound_bytes_per_second', 0) / 1e9:.2f} GB/s")
        print(f"{prefix}copy-out during decode: {measured['decode']['host_stored']} records, {measured['decode']['host_bytes_out'] / 1e9:.2f} GB, "
              f"{measured['decode']['host_store_skipped']} skipped")
    return 0 if runs_passed(runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
