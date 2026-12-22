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


def test_dense_epilogues_sm89_audit_preserves_b12x_281_and_tp8_contracts(monkeypatch):
    """Lock in audited SM89 dense_epilogues invariants on top of #281 b12x blockscaled refactoring."""
    from b12x.gemm import blockscaled
    from b12x.quantization.mxfp8 import MXFP8Rows

    # #281 clean refactoring into b12x.gemm.blockscaled (no dead duplicate query/state classes).
    assert dense_epilogues.FUSED_SWIGLU_DOWN_COMPONENT == blockscaled.SWIGLU_DOWN_COMPONENT
    assert dense_epilogues.FusedSwiGLUDownQuery is blockscaled.SwiGLUDownQuery
    assert dense_epilogues._FusedSwiGLUDownState is blockscaled.SwiGLUDownState
    assert dense_epilogues.supports_swiglu_quantize_rows() is True
    assert dense_epilogues.supports_k_alignment_64() is True
    assert dense_epilogues.supports_dense_residual_epilogue() is True
    assert dense_epilogues.supports_dense_rope_epilogue() is True

    # SM89 3D linear scale_mma storage passes through without 6D swizzle repack.
    scales_3d = torch.full((1, 5120, 10), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    phys = dense_epilogues._scale_mma_physical_base(scales_3d)
    assert phys.shape == (1, 5120, 10) and phys.dtype == torch.uint8
    assert phys.data_ptr() == scales_3d.data_ptr()
    view = dense_epilogues._scale_mma_view_from_physical(phys)
    assert view.shape == (1, 5120, 10) and view.dtype == torch.float8_e8m0fnu

    # SM89 TP8 shared-expert (K=288->320, 114/128 SMs) and dense MLP (K=2304) qualify for fused SwiGLU+down.
    monkeypatch.setattr(dense_epilogues, "is_sm89", lambda _d: True)
    monkeypatch.setattr(dense_epilogues.sm103_projection, "is_sm103", lambda _d: False)
    assert dense_epilogues.should_pack_unpadded_k64(288, torch.device("cuda", 0)) is True
    for sm_count in (114, 128):
        session = SimpleNamespace(device_identity=SimpleNamespace(sm_count=sm_count))
        for width, padded_k in ((288, 320), (2304, 2304)):
            w_vals = torch.zeros((5120, padded_k), dtype=torch.float8_e4m3fn)
            w_scales = torch.full((1, 5120, padded_k // 32), 127, dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            )
            down_w = blockscaled.MXFP8LinearWeight(
                MXFP8Rows(values=w_vals, scale_rows=w_scales, scale_mma=w_scales),
                width,
                padded_k,
                5120,
            )
            for rows in (29, 64, 512, 2048, 4096):
                inter = torch.empty((rows, width), dtype=torch.bfloat16)
                out = torch.empty((rows, 5120), dtype=torch.bfloat16)
                assert dense_epilogues.supports_fused_swiglu_down(
                    inter,
                    down_w,
                    out,
                    activation_mode="auto",
                    down_bias=None,
                    session=session,
                ) is True

    # register_dense_gemm_rope uses _plan_device(plan) to allow M=4096 on SM89 while capping SM120 at 1280.
    lowering_4096 = SimpleNamespace(m=4096, mma_tiler_mn=(64, 128))
    fake_runner = SimpleNamespace(lowering=lowering_4096)
    monkeypatch.setattr(blockscaled, "dense_rope_lowering", lambda _plan: lowering_4096)
    monkeypatch.setattr(blockscaled, "prepare_dense_rope", lambda *_a, **_kw: fake_runner)
    plan_sm89 = SimpleNamespace(handle=987654, device=torch.device("cuda", 0))
    try:
        assert dense_epilogues.register_dense_gemm_rope(plan_sm89, head_dim=512) is True
        monkeypatch.setattr(dense_epilogues, "is_sm89", lambda _d: False)
        assert dense_epilogues.register_dense_gemm_rope(plan_sm89, head_dim=512) is False
    finally:
        dense_epilogues._DENSE_ROPE_RUNNERS.pop((987654, 512, 64, True, False), None)


def test_sm89_w2c_linear_scale_passthrough_and_mhc_mma_guard(monkeypatch):
    """Verify SM89 skips redundant 6D pack_mxfp8_scale_mma and guards emit_mxfp8_mma."""
    from hyperflare_recipes.components import mhc_overlap

    # _sm89_linear_mxfp8_scales is True only on SM89 CUDA, False on SM120 and CPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 9))
    assert decoder._sm89_linear_mxfp8_scales(torch.device("cuda", 0)) is True
    assert decoder._sm89_linear_mxfp8_scales(torch.device("cpu")) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    assert decoder._sm89_linear_mxfp8_scales(torch.device("cuda", 0)) is False

    # _unpack_attn_gathered passes 3D linear scale_rows directly on SM89 without calling pack_mxfp8_scale_mma.
    layer = decoder.PreparedLayer.__new__(decoder.PreparedLayer)
    layer.attn_quantizer_plan = object()
    hidden = 5120
    rows = 16
    layer.attn_vals_bf16_cols = hidden // 2
    packed = torch.zeros((rows, hidden // 2 + (hidden // 32) // 2), dtype=torch.bfloat16)

    def _forbid_pack(*_a, **_kw):
        raise AssertionError("pack_mxfp8_scale_mma must not run on SM89")

    monkeypatch.setattr(decoder, "_sm89_linear_mxfp8_scales", lambda _d: True)
    monkeypatch.setattr(decoder, "pack_mxfp8_scale_mma", _forbid_pack)
    vals, bases = layer._unpack_attn_gathered(packed)
    assert vals.shape == (rows, hidden)
    assert bases[1].shape == (1, rows, hidden // 32)
    assert bases[2] is bases[1]

    # SplitLaggedMHC._finalize keeps emit_mxfp8_dense=False (compact linear scales) on SM89 (8, 9),
    # while enabling emit_mxfp8_dense=True on CC >= 10 (SM120/SM121).
    import b12x.norm.mhc as b12x_mhc
    import b12x.preparation as b12x_prep

    dense_proj = SimpleNamespace(
        quantizer_plan=object(),
        encoded_layout=(((64, 5120), torch.float8_e4m3fn), ((1, 64, 160), torch.uint8), ((1, 1, 40, 32, 4, 4), torch.uint8)),
        mxfp8_min_amax=1e-4,
    )
    monkeypatch.setattr(
        b12x_mhc,
        "compile_cluster_post_y_norm",
        lambda ordinal, hidden, pre_only, eps, dtype, *, cluster_size=None, emit_mxfp8=False, emit_mxfp8_dense=False, min_amax=0.0: None,
    )
    monkeypatch.setattr(b12x_prep, "load_programs", lambda *_a, **_kw: None)
    monkeypatch.setattr(mhc_overlap, "_compile_fn_sinkhorn", lambda *_a, **_kw: ("fn", 128))
    monkeypatch.setattr(mhc_overlap, "_SPLIT_MHC_RUNNERS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    for cap, expect_dense, expect_compact in (((8, 9), False, True), ((12, 0), True, False)):
        fake_op = mhc_overlap.SplitLaggedMHC.__new__(mhc_overlap.SplitLaggedMHC)
        fake_op.experts = None
        fake_op.dense_projection = dense_proj
        fake_op.emit_mxfp8 = False
        fake_op.emit_mxfp8_dense = False
        fake_op.mxfp8_min_amax = 0.0
        fake_op.dense_encoded_layout = None
        fake_op.device = torch.device("cuda", 0)
        fake_op.compile_post_y = False
        fake_op.tokens = 64
        fake_op.hidden = 5120
        fake_op.rms_eps = 1e-6
        fake_op.hc_eps = 1e-6
        fake_op.sinkhorn_iters = 4
        fake_op.norm_eps = 1e-6
        fake_op.pre_only = False
        fake_op.emit_done_flag = False
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d, _c=cap: _c)
        fake_op._finalize()
        assert fake_op.emit_mxfp8_dense is expect_dense
        assert fake_op.emit_mxfp8 is expect_compact
