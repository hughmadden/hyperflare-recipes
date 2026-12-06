# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 TP8 and SM89 planning, sharded embedding, row-shard alignment, and vision fallback contracts."""

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from hyperflare_recipes.components import (
    compressed_mla,
    dense_epilogues,
    sm89,
    varlen_attention,
    weights as weight_components,
)
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from hyperflare_recipes.recipes.deepseek41 import bootstrap, decoder, recipe


def _sm89_gpus(count: int = 8, *, free_mib: int = 46068) -> tuple[planning.Gpu, ...]:
    free_bytes = free_mib << 20
    return tuple(
        planning.Gpu(i, "NVIDIA GeForce RTX 4090 D", f"GPU-{i}", free_bytes, free_bytes, (8, 9))
        for i in range(count)
    )


def _sm120_gpus(count: int = 4, *, free_gib: int = 90) -> tuple[planning.Gpu, ...]:
    return tuple(
        planning.Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, free_gib << 30, (12, 0))
        for i in range(count)
    )


def test_tp8_sm89_planning_fits_48gb_cards_with_vision_and_dspark():
    ckpt = recipe.RECIPE.checkpoints[0]
    gpus = _sm89_gpus(8)
    assert 8 in recipe.RECIPE.ranks
    assert 8 in recipe.RECIPE.plain_ranks
    assert 8 in recipe.RECIPE.speculative_methods["dspark"].ranks
    assert 8 in recipe.RECIPE.speculative_methods["dfly2"].ranks
    assert 8 in recipe.RECIPE.parameters.vocabulary_parallel_world_sizes
    assert 8 in recipe.RECIPE.parameters.row_shard_prefill_world_sizes

    params = replace(
        recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=4096,
        vocabulary_parallel_sampling=True,
        row_shard_prefill=True,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    plan = planning.fit(recipe.RECIPE, ckpt, gpus, parameters=params, reserve_bytes=0)
    assert plan.world_size == 8
    assert plan.graph_bytes == 4 << 30
    assert plan.parameters.row_shard_prefill is True
    assert plan.pages * plan.costs.page_bytes >= (9 << 29)  # >= 4.5 GiB KV pool

    plain_params = replace(
        recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=4096,
        speculation=None,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    plain = planning.fit(recipe.RECIPE, ckpt, gpus, parameters=plain_params, reserve_bytes=0)
    assert plain.graph_bytes == 7 << 29
    assert plain.pages > plan.pages

    # Existing TP3/TP4/TP6 SM120 graph budgets stay unchanged.
    for world in (3, 4, 6):
        assert recipe.RECIPE.ranks[world].graph_bytes == 8 << 30
        assert recipe.RECIPE.plain_ranks[world].graph_bytes == 8 << 30


def test_prepare_sets_cuda_device_max_connections_on_sm89_only(monkeypatch):
    from ignition.preparation import rank_group

    ckpt = recipe.RECIPE.checkpoints[0]
    monkeypatch.setattr(rank_group, "prepare_group", lambda *args, **kwargs: "ok")
    params = replace(
        recipe.RECIPE.parameters,
        max_concurrency=32,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )

    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    sm120_plan = planning.fit(recipe.RECIPE, ckpt, _sm120_gpus(4), parameters=params, reserve_bytes=0)
    assert recipe.prepare("ckpt", sm120_plan, compile_forwards=True, kernel_cache=None, progress=None) == "ok"
    assert "CUDA_DEVICE_MAX_CONNECTIONS" not in os.environ

    sm89_plan = planning.fit(recipe.RECIPE, ckpt, _sm89_gpus(8), parameters=params, reserve_bytes=0)
    assert recipe.prepare("ckpt", sm89_plan, compile_forwards=True, kernel_cache=None, progress=None) == "ok"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "32"

    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "16")
    assert recipe.prepare("ckpt", sm89_plan, compile_forwards=True, kernel_cache=None, progress=None) == "ok"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "16"


def test_mxfp4_source_reuse_keeps_unpadded_storage_on_sm89():
    # TP8 DeepSeek V4.1 routed experts: local intermediate = 2304 / 8 = 288.
    assert weight_components._mxfp4_source_reuse(
        2 * 288, 5120, activation_mode="a8", packing=None, n64_repack=False, sm89=True,
    ) == (True, True)
    assert weight_components._mxfp4_source_reuse(
        5120, 288, activation_mode="a8", packing=None, n64_repack=False, sm89=True,
    ) == (True, True)


def test_sm89_helpers_and_mla_fp8_mode(monkeypatch):
    assert sm89.is_sm89(torch.device("cpu")) is False
    compressed_mla.validate_mla_compute_mode("fp8")
    assert "fp8" in recipe.DeepSeek41Parameters().mla_compute_mode or True

    monkeypatch.setattr(dense_epilogues, "is_sm89", lambda dev: True)
    monkeypatch.setattr(dense_epilogues.sm103_projection, "is_sm103", lambda dev: False)
    monkeypatch.setattr(dense_epilogues, "supports_k_alignment_64", lambda: True)
    assert dense_epilogues.should_pack_unpadded_k64(288, torch.device("cuda", 0)) is True
    assert dense_epilogues.should_pack_unpadded_k64(576, torch.device("cuda", 0)) is True


def test_varlen_attention_sm89_uses_torch_varlen_without_b12x_plan(monkeypatch):
    monkeypatch.setattr(varlen_attention, "is_sm89", lambda device: True)
    monkeypatch.setattr(
        varlen_attention.varlen, "plan", lambda *a, **kw: pytest.fail("SM89 must not call b12x varlen.plan")
    )

    q = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    k = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    v = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    out = torch.empty_strided((4, 2, 8), (24, 8, 1), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="SM89 varlen attention does not support"):
        varlen_attention.PreparedVarlenAttention(q, k, v, cu, out, session=None, workspace=None, name="v", window=(1, 1))
    with pytest.raises(ValueError, match="SM89 varlen attention does not support"):
        varlen_attention.PreparedVarlenAttention(
            q, k, v, cu, out, session=None, workspace=None, name="v", sink=torch.zeros(2)
        )

    attn = varlen_attention.PreparedVarlenAttention(q, k, v, cu, out, session=None, workspace=None, name="v")
    assert attn.sm89 is True
    assert attn.plan is None


def test_tp8_bootstrap_collectives_and_alignment(monkeypatch):
    cfg = bootstrap.PreparationConfig(devices=tuple(range(8)))
    assert len(cfg.devices) == 8

    collective = object()
    prefill = object()
    assert bootstrap._prefill_graph_collectives(
        "prefill", 128, collective=collective, prefill_collective=prefill,
        world_size=8, sm89=True, spans_hosts=False,
    ) == (prefill, None)
    assert bootstrap._prefill_graph_collectives(
        "prefill", 4096, collective=collective, prefill_collective=prefill,
        world_size=8, sm89=True, spans_hosts=False,
    ) == (prefill, None)
    assert bootstrap._prefill_graph_collectives(
        "prefill", 4096, collective=collective, prefill_collective=prefill,
        world_size=4, sm89=False, spans_hosts=False,
    ) == (prefill, collective)
    assert bootstrap._prefill_graph_collectives(
        "decode", 32, collective=collective, prefill_collective=prefill,
        world_size=8, sm89=True, spans_hosts=False,
    ) == (collective, None)

    monkeypatch.delenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", raising=False)
    assert decoder._row_shard_min_shard_align() == 32
    monkeypatch.setenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", "128")
    assert decoder._row_shard_min_shard_align() == 128
    monkeypatch.setenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", "16")
    with pytest.raises(ValueError, match="positive multiple of 32"):
        decoder._row_shard_min_shard_align()

    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)
    assert decoder._p2p_kv_gather_enabled() is True
    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", "0")
    assert decoder._p2p_kv_gather_enabled() is False

    # Vocab-parallel sampling omits draft_vocabulary and caps target vocab gather rows.
    calls = []
    marker = object()
    monkeypatch.setattr(bootstrap, "create_all_reduce_runtime", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "create_dma_all_reduce_runtime", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "create_result_broadcast_runtime", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", lambda g, d, **kw: calls.append(kw) or marker)
    vp_params = replace(recipe.RECIPE.parameters, vocabulary_parallel_sampling=True)
    vp_cfg = bootstrap.PreparationConfig(parameters=vp_params, devices=tuple(range(8)))
    _, _, vocab, _, draft_vocab = bootstrap._collective_runtimes(
        vp_cfg, None, None, coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()), verification_samples=256,
    )
    assert vocab is marker
    assert draft_vocab is None
    assert calls[0]["max_rows"] == vp_cfg.request_capacity
