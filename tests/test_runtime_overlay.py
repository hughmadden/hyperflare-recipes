# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for DeepSeek-V4.1 runtime overlay parameters, buffers, and contract bindings."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.runtime_overlay import (
    DEFAULT_POOL_VECTORS,
    NUM_SITES,
    OVERLAY_META_BUFFER,
    OVERLAY_POOL_BUFFER,
    OVERLAY_SCALES_BUFFER,
    OVERLAY_SLOT_PARAMETER,
    RuntimeOverlayState,
    overlay_state_bytes,
)
from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer
from hyperflare_recipes.recipes.deepseek41.recipe import (
    DeepSeek41Parameters,
    parse_max_overlays,
    parse_overlay_pool_vectors,
)


def test_deepseek41_config_default_overlays_disabled():
    config = PreparationConfig()
    assert config.max_overlays == 0
    assert config.overlay_pool_vectors == DEFAULT_POOL_VECTORS
    assert overlay_state_bytes(0, 40, 5120) == 0
    assert PreparedAttention.overlay_wo_b is None
    assert PreparedLayer.overlay_shared is None


def test_deepseek41_config_overlay_bounds():
    params = replace(DeepSeek41Parameters(), max_overlays=4, overlay_pool_vectors=512)
    config = PreparationConfig(parameters=params)
    assert config.max_overlays == 4
    assert config.overlay_pool_vectors == 512
    expected_bytes = (4 * NUM_SITES * 40 * 4 * 4) + (4 * NUM_SITES * 40 * 4) + (512 * 5120 * 4)
    assert overlay_state_bytes(4, 40, 5120, pool_vectors=512) == expected_bytes

    for bad in (-1, 17, True):
        with pytest.raises(ValueError):
            replace(DeepSeek41Parameters(), max_overlays=bad)
        with pytest.raises(ValueError):
            parse_max_overlays(bad)
    for bad in (0, 4097, False):
        with pytest.raises(ValueError):
            replace(DeepSeek41Parameters(), overlay_pool_vectors=bad)
        with pytest.raises(ValueError):
            parse_overlay_pool_vectors(bad)

    assert parse_max_overlays(None) == 0
    assert parse_max_overlays("off") == 0
    assert parse_max_overlays("4") == 4
    assert parse_overlay_pool_vectors(None) == DEFAULT_POOL_VECTORS
    assert parse_overlay_pool_vectors("256") == 256


def test_runtime_overlay_state_buffers_and_core_parameter():
    state = RuntimeOverlayState.allocate(
        max_overlays=4,
        num_layers=40,
        hidden_size=5120,
        request_capacity=32,
        device="cpu",
        pool_vectors=64,
    )
    bufs = state.buffers()
    assert set(bufs) == {
        OVERLAY_SLOT_PARAMETER,
        OVERLAY_META_BUFFER,
        OVERLAY_SCALES_BUFFER,
        OVERLAY_POOL_BUFFER,
    }
    assert tuple(bufs[OVERLAY_SLOT_PARAMETER].shape) == (32,)
    assert bufs[OVERLAY_SLOT_PARAMETER].dtype == torch.float32
    assert tuple(bufs[OVERLAY_META_BUFFER].shape) == (4, NUM_SITES, 40, 4)
    assert bufs[OVERLAY_META_BUFFER].dtype == torch.int32
    assert tuple(bufs[OVERLAY_SCALES_BUFFER].shape) == (4, NUM_SITES, 40)
    assert bufs[OVERLAY_SCALES_BUFFER].dtype == torch.float32
    assert tuple(bufs[OVERLAY_POOL_BUFFER].shape) == (64, 5120)
    assert bufs[OVERLAY_POOL_BUFFER].dtype == torch.float32

    # All-zero initial storage is guaranteed identity (rank == 0, c_off_p1 == 0, alpha == 0.0).
    assert int(state.meta.abs().sum().item()) == 0
    assert float(state.scales.abs().sum().item()) == 0.0
    assert float(state.pool.abs().sum().item()) == 0.0

    (cp,) = state.core_parameters()
    assert cp["name"] == OVERLAY_SLOT_PARAMETER
    assert cp["default_value"] == 0.0
    assert cp["range"] == {"min": 0.0, "max": 4.0}
    binding = state.input_binding()
    assert binding["buffer"] == OVERLAY_SLOT_PARAMETER
    assert binding["parameter"] == OVERLAY_SLOT_PARAMETER


@pytest.mark.parametrize(
    "world,gpu_name,mem_gib,cap",
    [
        (4, "NVIDIA RTX PRO 6000 Blackwell", 96, (12, 0)),
        (8, "NVIDIA GeForce RTX 4090 D", 48, (8, 9)),
    ],
)
def test_deepseek41_prepare_forwards_overlay_cli_and_env_settings(
    monkeypatch, tmp_path, world, gpu_name, mem_gib, cap
):
    from ignition import planning
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
    from hyperflare_recipes.recipes import resolve

    model = resolve("deepseek-v4.1-flash")
    devices = tuple(
        planning.Gpu(index, gpu_name, f"GPU-{index}", mem_gib << 30, (mem_gib - 3) << 30, cap)
        for index in range(world)
    )
    params = replace(
        model.recipe.parameters,
        max_concurrency=32,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    plan = planning.plan(
        model.recipe, model.checkpoint, devices,
        selected=tuple(range(world)), parameters=params, reserve_bytes=0,
    )
    monkeypatch.setattr(
        "ignition.preparation.rank_group.prepare_group",
        lambda snapshot, config, prepare, **options: config,
    )

    monkeypatch.delenv("FLARE_MAX_OVERLAYS", raising=False)
    monkeypatch.delenv("FLARE_OVERLAY_POOL_VECTORS", raising=False)
    cfg_default = model.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert cfg_default.max_overlays == 0
    assert cfg_default.overlay_pool_vectors == DEFAULT_POOL_VECTORS

    monkeypatch.setenv("FLARE_MAX_OVERLAYS", "4")
    monkeypatch.setenv("FLARE_OVERLAY_POOL_VECTORS", "256")
    cfg_env = model.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert cfg_env.max_overlays == 4
    assert cfg_env.overlay_pool_vectors == 256

    plan_cli = planning.plan(
        model.recipe, model.checkpoint, devices,
        selected=tuple(range(world)),
        parameters=replace(params, max_overlays=6, overlay_pool_vectors=1024),
        reserve_bytes=0,
    )
    cfg_cli = model.recipe.prepare(tmp_path, plan_cli, compile_forwards=True, kernel_cache=None, progress=None)
    assert cfg_cli.max_overlays == 6
    assert cfg_cli.overlay_pool_vectors == 1024


def test_deepseek41_contract_binds_overlay_slot_to_text_graphs_only():
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.recipes.deepseek41.contract import prepare as prepare_contract

    state = RuntimeOverlayState.allocate(
        max_overlays=4,
        num_layers=40,
        hidden_size=5120,
        request_capacity=32,
        device="cpu",
        pool_vectors=64,
    )
    region = SimpleNamespace(offset=0, nbytes=8)
    pool = SimpleNamespace(
        pages={},
        layout=SimpleNamespace(row_bytes=64, region=lambda name: region),
        config=SimpleNamespace(text={"compress_ratios": [0] * 40}),
    )
    text_fields = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", OVERLAY_SLOT_PARAMETER)
    signatures = {
        "prefill128": GraphSignature("prefill", 1, 128, text_fields),
        "decode1": GraphSignature("decode", 1, 1, text_fields),
        "resume1": GraphSignature("resume", 1, 1, text_fields),
        "init1": GraphSignature("init", 1, 1, ("request_state_rows", "page_tables")),
        "vision576": GraphSignature("vision", 1, 576, ("vision_slot", "vision_feature_slot")),
    }
    buffers = dict(state.buffers())

    with_overlays = prepare_contract(
        signatures, buffers, pool, page_tokens=128, draft_lag=0, overlay_state=state,
    )
    assert len(with_overlays["core_parameters"]) == 1
    assert with_overlays["core_parameters"][0]["name"] == OVERLAY_SLOT_PARAMETER

    by_name = {g["graph"]: g for g in with_overlays["graphs"]}
    for name in ("prefill128", "decode1", "resume1"):
        bindings = {b["buffer"]: b for b in by_name[name]["inputs"]}
        assert OVERLAY_SLOT_PARAMETER in bindings
        assert bindings[OVERLAY_SLOT_PARAMETER]["source"] == p.CORE_PARAMETER
        assert bindings[OVERLAY_SLOT_PARAMETER]["parameter"] == OVERLAY_SLOT_PARAMETER
    for name in ("init1", "vision576"):
        bindings = {b["buffer"]: b for b in by_name[name]["inputs"]}
        assert OVERLAY_SLOT_PARAMETER not in bindings

    plain_sigs = {
        k: replace(v, inputs=tuple(f for f in v.inputs if f != OVERLAY_SLOT_PARAMETER))
        for k, v in signatures.items()
    }
    without_overlays = prepare_contract(
        plain_sigs, {}, pool, page_tokens=128, draft_lag=0, overlay_state=None,
    )
    assert "core_parameters" not in without_overlays


def test_cli_parses_overlay_flags():
    from ignition.cli import parse_args
    from ignition.cli.preparation import resolve_parameters
    from hyperflare_recipes.recipes import recipes, resolve

    args = parse_args(
        ["export", "deepseek-v4.1-flash", "--max-overlays", "4", "--overlay-pool-vectors", "256"],
        recipes=recipes(),
    )
    params = resolve_parameters(resolve("deepseek-v4.1-flash"), args)
    assert params.max_overlays == 4
    assert params.overlay_pool_vectors == 256
