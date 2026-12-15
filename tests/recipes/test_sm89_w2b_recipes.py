# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 2B SM89 TP8 recipe contracts: DMA i6_ring, dense Q-RoPE 4096, and 32-row prefill alignment."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.comm import pcie
from hyperflare_recipes.components import collectives, dense_epilogues
from hyperflare_recipes.components.prefill_capacity import row_shard_prefill_alignment
from hyperflare_recipes.recipes.deepseek41 import bootstrap, decoder, recipe


def test_sm89_tp8_dma_runtime_defaults_to_i6_ring_and_honors_env_override(monkeypatch):
    seen = []

    class FakeDmaAllReduce:
        def __init__(self, **kwargs):
            seen.append(kwargs)

    monkeypatch.setattr(pcie, "DmaAllReduce", FakeDmaAllReduce)
    group_tp8 = SimpleNamespace(size=lambda: 8)
    group_tp4 = SimpleNamespace(size=lambda: 4)
    dev = torch.device("cuda", 0)

    # SM89 TP8 default -> explicit fp8="i6_ring".
    monkeypatch.delenv("B12X_PCIE_DMA_FP8", raising=False)
    monkeypatch.setattr(collectives, "is_sm89", lambda d: True)
    collectives.create_dma_all_reduce_runtime(
        group_tp8, dev, max_tokens=2048, hidden_size=5120
    )
    assert seen[-1]["fp8"] == "i6_ring"

    # SM89 TP8 honors B12X_PCIE_DMA_FP8 overrides (i4_ring and lossless opt-out).
    for override in ("i4_ring", "0", "bf16"):
        monkeypatch.setenv("B12X_PCIE_DMA_FP8", override)
        collectives.create_dma_all_reduce_runtime(
            group_tp8, dev, max_tokens=2048, hidden_size=5120
        )
        assert seen[-1]["fp8"] == override

    # SM89 TP4 stays untouched (no fp8 kwarg injected).
    monkeypatch.delenv("B12X_PCIE_DMA_FP8", raising=False)
    collectives.create_dma_all_reduce_runtime(
        group_tp4, dev, max_tokens=2048, hidden_size=5120
    )
    assert "fp8" not in seen[-1]

    # Non-SM89 (SM120/SM121) TP8 stays untouched (no fp8 kwarg injected).
    monkeypatch.setattr(collectives, "is_sm89", lambda d: False)
    collectives.create_dma_all_reduce_runtime(
        group_tp8, dev, max_tokens=2048, hidden_size=5120
    )
    assert "fp8" not in seen[-1]


def test_should_fuse_dense_rope_raises_qb_cutoff_to_4096_on_sm89_only(monkeypatch):
    dev = torch.device("cuda", 0)

    monkeypatch.setattr(dense_epilogues, "is_sm89", lambda d: True)
    assert dense_epilogues.should_fuse_dense_rope(4096, head_dim=512, device=dev) is True
    assert dense_epilogues.should_fuse_dense_rope(4097, head_dim=512, device=dev) is False
    # Indexer head_dim=128 keeps the 128-row cutoff on SM89.
    assert dense_epilogues.should_fuse_dense_rope(128, head_dim=128, device=dev) is True
    assert dense_epilogues.should_fuse_dense_rope(129, head_dim=128, device=dev) is False

    # SM120 / SM121 / None device keep the 1280 cutoff.
    monkeypatch.setattr(dense_epilogues, "is_sm89", lambda d: False)
    assert dense_epilogues.should_fuse_dense_rope(1280, head_dim=512, device=dev) is True
    assert dense_epilogues.should_fuse_dense_rope(1281, head_dim=512, device=dev) is False
    assert dense_epilogues.should_fuse_dense_rope(2048, head_dim=512) is False


def test_row_shard_prefill_alignment_min_shard_align_and_tp8_bootstrap(monkeypatch):
    # Default (min_shard_align=None) preserves 2048 / 1024 for TP8.
    assert (
        row_shard_prefill_alignment(
            row_shard_prefill=True, world_size=8, stream_overlap=True
        )
        == 2048
    )
    assert (
        row_shard_prefill_alignment(
            row_shard_prefill=True, world_size=8, stream_overlap=False
        )
        == 1024
    )

    # Wave 13A / P2-4: min_shard_align=32 lowers TP8 alignment to 512 (overlap) / 256 (single-pass).
    assert (
        row_shard_prefill_alignment(
            row_shard_prefill=True,
            world_size=8,
            stream_overlap=True,
            min_shard_align=32,
        )
        == 512
    )
    assert (
        row_shard_prefill_alignment(
            row_shard_prefill=True,
            world_size=8,
            stream_overlap=False,
            min_shard_align=32,
        )
        == 256
    )
    # 128-row gathered-half invariant holds even on small world_size=2 with min_shard_align=32.
    assert (
        row_shard_prefill_alignment(
            row_shard_prefill=True,
            world_size=2,
            stream_overlap=True,
            min_shard_align=32,
        )
        == 256
    )
    for bad in (0, -32, 16, 48, True, 32.0):
        with pytest.raises(ValueError, match="min_shard_align"):
            row_shard_prefill_alignment(
                row_shard_prefill=True,
                world_size=8,
                stream_overlap=True,
                min_shard_align=bad,
            )

    # DeepSeek V4.1 decoder env parser & alignment helpers.
    monkeypatch.delenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", raising=False)
    assert decoder._row_shard_min_shard_align() == 32
    assert decoder._row_shard_dma_alignment(8) == 512
    assert decoder._row_shard_dma_alignment(4) == 1024
    assert decoder._row_shard_dma_alignment(3) == 768

    monkeypatch.setenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", "64")
    assert decoder._row_shard_dma_alignment(8) == 1024
    monkeypatch.setenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", "128")
    assert decoder._row_shard_dma_alignment(8) == 2048
    monkeypatch.delenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", raising=False)

    # P2P 4-band RingGather KV gather defaults enabled ('auto') with explicit '0' CE-DMA opt-out.
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)
    assert decoder._p2p_kv_gather_mode() == "auto"
    assert decoder._p2p_kv_gather_enabled() is True
    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", "0")
    assert decoder._p2p_kv_gather_mode() == "0"
    assert decoder._p2p_kv_gather_enabled() is False
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)

    # Bootstrap PreparationConfig on TP8 exposes 512-aligned capacities for both overlap modes.
    base = recipe.RECIPE.parameters
    for overlap in (True, False):
        params = replace(
            base,
            prefill_chunk=4096,
            row_shard_prefill=True,
            stream_overlap=replace(base.stream_overlap, enabled=overlap),
            mla_compute_mode="auto",
        )
        cfg = bootstrap.PreparationConfig(parameters=params, devices=tuple(range(8)))
        caps = cfg.prefill_capacities
        assert caps[-1] == 4096
        expected_quantum = 512 if overlap else 256
        assert all(cap % expected_quantum == 0 for cap in caps if cap >= expected_quantum)
