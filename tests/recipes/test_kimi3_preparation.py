# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 and K3.1 preparation preserve explicit vision capacity."""

import importlib
from dataclasses import replace

import pytest


@pytest.fixture(params=("kimi3",))
def recipe_modules(request, monkeypatch):
    import torch

    def no_cuda(*args, **kwargs):
        pytest.fail("preparation configuration tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", no_cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    bootstrap = importlib.import_module(f"hyperflare_recipes.recipes.{request.param}.bootstrap")
    recipe = importlib.import_module(f"hyperflare_recipes.recipes.{request.param}.recipe").RECIPE
    return bootstrap, recipe


def _make_parameters(bootstrap, *, max_active=4, vision=True, image_concurrency=None):
    defaults = bootstrap._default_parameters()
    vision_params = replace(
        defaults.vision,
        language_model_only=not vision,
        image_concurrency=image_concurrency,
    )
    return replace(defaults, max_concurrency=max_active, vision=vision_params)


def test_text_only_has_no_image_slots(recipe_modules):
    from ignition.parameters import ParameterContext

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, vision=False, image_concurrency=None)
    params.validate(ParameterContext(recipe=recipe, root=params))
    config = bootstrap.PreparationConfig(parameters=params)
    assert config.image_concurrency == 0 and not config.vision


@pytest.mark.parametrize("capacity", [0, 1, -1, False, 0.0])
def test_text_only_rejects_image_capacity(recipe_modules, capacity):
    from ignition.parameters import ParameterContext, UsageError

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, vision=False, image_concurrency=capacity)
    with pytest.raises(UsageError, match="image-concurrency"):
        params.validate(ParameterContext(recipe=recipe, root=params))


@pytest.mark.parametrize("active,capacity,expected", [(1, None, 1), (4, None, 4), (4, 1, 1)])
def test_vision_keeps_its_default_and_explicit_capacity(recipe_modules, active, capacity, expected):
    from ignition.parameters import ParameterContext

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, max_active=active, image_concurrency=capacity)
    params.validate(ParameterContext(recipe=recipe, root=params))
    config = bootstrap.PreparationConfig(parameters=params)
    assert config.vision and config.image_concurrency == expected


@pytest.mark.parametrize("capacity", [0, 5, -1, False, 0.0])
def test_vision_rejects_capacity_outside_active_requests(recipe_modules, capacity):
    from ignition.parameters import ParameterContext, UsageError

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, max_active=4, image_concurrency=capacity)
    with pytest.raises(UsageError, match="image-concurrency"):
        params.validate(ParameterContext(recipe=recipe, root=params))


def test_bootstrap_sm89_tp8_avoids_island_rs_and_shares_dma_prefill_channel(recipe_modules, monkeypatch):
    from contextlib import contextmanager

    bootstrap, _ = recipe_modules
    events = []

    class _Chan:
        def __init__(self, label):
            self.label = label

        @contextmanager
        def capture(self, *, stream):
            events.append(("enter", self.label, stream))
            try:
                yield
            finally:
                events.append(("exit", self.label, stream))

    group = bootstrap._DecoderChannels(_Chan("control"), _Chan("decoder"), _Chan("prefill"))
    with group.capture(stream="s0"):
        events.append(("body", "s0"))
    assert events == [
        ("enter", "control", "s0"),
        ("enter", "decoder", "s0"),
        ("enter", "prefill", "s0"),
        ("body", "s0"),
        ("exit", "prefill", "s0"),
        ("exit", "decoder", "s0"),
        ("exit", "control", "s0"),
    ]

    assert bootstrap._all_reduce_runtime_kwargs(8, (8, 9)) == {"algorithm_override": "auto"}
    assert bootstrap._all_reduce_runtime_kwargs(16, (12, 0))["algorithm_override"] == "island_rs"

    # R2: SM89 TP8 shared control/signal reductions must stay off socket_pairs (1-2 pack payloads fail baseline check_call).
    try:
        from b12x.comm.pcie._socket_pairs import check_call as socket_pair_check_call
    except ImportError:
        socket_pair_check_call = None
    if socket_pair_check_call is not None:
        for packs in (1, 2, 3):  # e.g. (1, 8) c=1 validation / stage_signals, (1, 10)..(1, 16) c=5..8
            with pytest.raises(ValueError, match="four complete quarters"):
                socket_pair_check_call(
                    {"stage_input": True, "dtype": "bfloat16", "size_packs": packs},
                    world=8,
                    capacity=4096,
                )

    calls = []
    monkeypatch.setattr(
        bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kwargs: calls.append(("ar", kwargs)) or "dec_rt",
    )
    monkeypatch.setattr(
        bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kwargs: calls.append(("dma", kwargs)) or "prefill_rt",
    )
    dec_rt, prefill_rt = bootstrap._prepare_ada_exlr8_channels(
        "grp", "dev", ada_exlr8=True, row_shard_prefill=False, max_tokens=2048, hidden_size=7168, ipc="ipc"
    )
    assert (dec_rt, prefill_rt) == ("dec_rt", "prefill_rt")
    assert calls == [
        ("ar", {"max_tokens": 1024, "hidden_size": 7168, "ipc": "ipc", "algorithm_override": "socket_pairs"}),
        ("dma", {"max_tokens": 1024, "hidden_size": 7168, "ipc": "ipc", "fp8": "0"}),
    ]
    for cap, expected_dma in ((128, None), (256, None), (512, None), (1024, None), (1536, None), (2048, 1024)):
        calls.clear()
        d_rt, p_rt = bootstrap._prepare_ada_exlr8_channels(
            "grp", "dev", ada_exlr8=True, row_shard_prefill=False, max_tokens=cap, hidden_size=7168, ipc="ipc"
        )
        assert d_rt == "dec_rt"
        if expected_dma is None:
            assert p_rt is None
            assert len(calls) == 1
        else:
            assert p_rt == "prefill_rt"
            assert calls[-1] == ("dma", {"max_tokens": expected_dma, "hidden_size": 7168, "ipc": "ipc", "fp8": "0"})

    # Prefill token threshold applies to prefill_tokens independently of decode/max_tokens.
    calls.clear()
    assert bootstrap._prepare_ada_exlr8_channels(
        "grp", "dev", ada_exlr8=True, row_shard_prefill=False, max_tokens=2048, hidden_size=7168, ipc="ipc",
        prefill_tokens=128,
    ) == ("dec_rt", None)

    assert bootstrap._prepare_ada_exlr8_channels(
        "grp", "dev", ada_exlr8=True, row_shard_prefill=True, max_tokens=2048, hidden_size=7168, ipc="ipc"
    ) == (None, None)


def test_create_dma_all_reduce_runtime_forwards_explicit_fp8_over_env(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.components import collectives
    import sys

    captured = {}

    class _FakeDmaAllReduce:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_pcie = SimpleNamespace(DmaAllReduce=_FakeDmaAllReduce)
    monkeypatch.setitem(sys.modules, "b12x.comm.pcie", fake_pcie)
    monkeypatch.setenv("B12X_PCIE_DMA_FP8", "ring")
    collectives.create_dma_all_reduce_runtime("grp", "cpu", max_tokens=512, hidden_size=7168, ipc="ipc", fp8="0")
    assert captured["fp8"] == "0"
    assert captured["max_bytes"] == 512 * 7168 * 2


def test_published_zero_tensors_includes_dedup_state_and_output_buffers(recipe_modules):
    from types import SimpleNamespace
    import torch

    bootstrap, _ = recipe_modules
    pages = torch.zeros(64, dtype=torch.uint8)
    cmap = torch.zeros(16, dtype=torch.int64)
    ctrl = torch.zeros(64, dtype=torch.int32)
    out_buf = torch.zeros((16, 2048), dtype=torch.int32)
    pub = SimpleNamespace(
        pages=SimpleNamespace(tensor=pages),
        _dedup_state_buffers={"dsa_dedup.cache_map": cmap, "dsa_dedup.ctrl": ctrl},
        _output_buffers={(16, 2048): out_buf},
    )
    ctx = SimpleNamespace(published_candidates=pub)
    zeroed = bootstrap._published_zero_tensors(ctx)
    assert zeroed == (pages, cmap, ctrl, out_buf)
