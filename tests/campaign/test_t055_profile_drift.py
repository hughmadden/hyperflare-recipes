# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T055 / DSF-B055: private recipes-flare-dsf sm89-tp8 profile drifts from Wave 4 RC."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import sys

import pytest

PRIVATE_ROOT = Path(
    os.environ.get("FLARE_DSF_PRIVATE_ROOT", "/srv/dev/recipes-flare-dsf/flare-dsf")
)
PUBLIC_PROFILE = Path(
    os.environ.get(
        "FLARE_PUBLIC_SM89_PROFILE",
        "/srv/dev/flare-recipes/recipes/deepseek-v41-flash-1214/profiles.py",
    )
)
PRIVATE_PROFILE = PRIVATE_ROOT / "profiles.py"


def _load_source(name: str, path: Path):
    if not path.is_file():
        pytest.skip(f"profile source unavailable: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def _load_private_bench_metrics():
    package_name = "_campaign_t055_private_bench"
    bench_dir = PRIVATE_ROOT / "bench"
    if f"{package_name}.metrics" in sys.modules:
        return importlib.import_module(f"{package_name}.metrics")
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        package_spec = importlib.util.spec_from_file_location(
            package_name,
            bench_dir / "__init__.py",
            submodule_search_locations=[str(bench_dir)],
        )
        package = importlib.util.module_from_spec(package_spec)
        sys.modules[package_name] = package
        package_spec.loader.exec_module(package)
        metrics_spec = importlib.util.spec_from_file_location(
            f"{package_name}.metrics", bench_dir / "metrics.py"
        )
        metrics = importlib.util.module_from_spec(metrics_spec)
        sys.modules[f"{package_name}.metrics"] = metrics
        metrics_spec.loader.exec_module(metrics)
        return metrics
    finally:
        sys.dont_write_bytecode = previous


def test_t055a_private_sm89_profile_matches_public_wave4_rc():
    private = _load_source("_campaign_t055_private_profiles", PRIVATE_PROFILE)
    public = _load_source("_campaign_t055_public_profiles", PUBLIC_PROFILE)

    private_render = private.render_profile("sm89-tp8")
    public_render = public.render_profile("sm89-tp8")

    assert private_render["knobs"]["prefill_chunk"] == public_render["knobs"]["prefill_chunk"] == 8192
    assert private_render["knobs"]["draft_head_quantization"] == public_render["knobs"]["draft_head_quantization"] == "mxfp8"
    assert private_render["knobs"]["prefix_ram"] == public_render["knobs"]["prefix_ram"] == "128GiB"
    assert private_render["knobs"]["prefix_disk"] == public_render["knobs"]["prefix_disk"] == "512GiB"
    assert private.ENGRAM_HUGEPAGES_2M_TOTAL == public.ENGRAM_HUGEPAGES_2M_TOTAL == 163_840
    assert (
        private_render["host_prechecks"]["nr_hugepages_2m_per_socket"]
        == public_render["host_prechecks"]["nr_hugepages_2m_per_socket"]
        == 81_920
    )

    for env_name in ("export_env", "serve_env"):
        private_order = private_render[env_name].get("B12X_PCIE_DMA_RING_ORDER")
        public_order = public_render[env_name].get("B12X_PCIE_DMA_RING_ORDER")
        assert private_order == public_order == "0,3,1,2,7,4,6,5", (
            f"private {env_name} ring order {private_order!r} drifted from Wave 4 RC {public_order!r}"
        )
    assert private_render["export_env"].get("B12X_SM89_W13D_SPLITK") == "auto"
    assert private_render["serve_env"].get("B12X_SM89_W13D_SPLITK") == "auto"

    serve = private_render["serve_argv"]
    assert "--prefix-cache-drain-on-shutdown=on" in serve
    assert "./sm89-tp8/development-publisher.json" in serve
    assert "--prefix-cache-memory" in serve
    assert serve[serve.index("--prefix-cache-memory") + 1] == "128GiB"
    assert "--prefix-cache-disk-limit" in serve
    assert serve[serve.index("--prefix-cache-disk-limit") + 1] == "512GiB"


def test_t055b_private_bench_kv_tiers_reports_wave4_ram_limit(monkeypatch):
    private = _load_source("_campaign_t055_private_profiles_for_bench", PRIVATE_PROFILE)
    metrics = _load_private_bench_metrics()

    monkeypatch.setitem(sys.modules, "profiles", private)
    monkeypatch.syspath_prepend(str(PRIVATE_ROOT))

    snapshot = {
        "json": {
            "page_tokens": 128,
            "total_pages": 100,
            "free_pages": 10,
            "cached_pages": 0,
            "host_memory_records": 0,
            "host_disk_records": 0,
        },
        "prom": {
            "device_kv_pages": 100,
            "free_device_kv_pages": 10,
            "cached_kv_pages": 0,
            "host_kv_pages": 0,
            "free_host_kv_pages": 0,
            "total_kv_pages": 100,
            "host_cache_memory_bytes": 0,
            "host_cache_disk_bytes": 0,
            "host_cache_memory_records": 0,
            "host_cache_slots_in_use": 0,
            "host_cache_slots_total": 111_212,
            "host_cache_disk_records": 0,
            "host_cache_disk_reserved_records": 0,
            "host_cache_disk_reserved_bytes": 0,
            "host_cache_parked_records": 0,
            "snapshot_capacity": 0,
            "free_snapshots": 0,
        },
    }
    tiers = metrics.kv_tiers(snapshot, target="sm89-tp8")
    assert tiers["ram_prefix_cache"]["configured_limit"] == "128GiB", (
        "bench.metrics.kv_tiers reported the stale private 256GiB configured_limit instead of "
        "the Wave 4 RC 128GiB host cache limit"
    )
