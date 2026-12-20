# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and live CUDA parity tests for P1-2 EXL3 multi-A recipe components."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.trellis import (
    EXL3LinearWeight,
    EXL3MultiLinearWeight,
    PreparedTrellisLinear,
    TrellisWorkspace,
)
from hyperflare_recipes.recipes.qwen38_dense.decoder import (
    TrellisFusedMLP,
    _TrellisSplitProjection,
    _trellis_operation,
)


def _rand_exl3_weight(
    in_features: int,
    out_features: int,
    *,
    bits: int = 5,
    codebook: str = "mul1",
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> EXL3LinearWeight:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    trellis = torch.randint(
        -32768,
        32768,
        (in_features // 16, out_features // 16, 16 * bits),
        dtype=torch.int16,
        generator=gen,
    ).to(device)
    suh = ((torch.randint(0, 2, (in_features,), generator=gen) * 2 - 1).to(torch.float16) * 0.5).to(device)
    svh = ((torch.randint(0, 2, (out_features,), generator=gen) * 2 - 1).to(torch.float16) * 0.5).to(device)
    return EXL3LinearWeight(
        trellis=trellis,
        suh=suh,
        svh=svh,
        bits=bits,
        codebook=codebook,
        in_features=in_features,
        out_features=out_features,
    )


def test_exl3_multi_linear_weight_from_siblings_and_slice():
    q = _rand_exl3_weight(256, 512, bits=5, seed=1)
    k = _rand_exl3_weight(256, 128, bits=5, seed=2)
    v = _rand_exl3_weight(256, 128, bits=5, seed=3)
    fused = EXL3MultiLinearWeight.from_siblings((q, k, v))
    assert fused.multi_a_count == 3
    assert fused.multi_a_n_bounds == (512, 640)
    assert fused.split_widths == (512, 128, 128)
    assert tuple(fused.suh.shape) == (3 * 256,)
    assert tuple(fused.suh_2d.shape) == (3, 256)
    assert torch.equal(fused.suh_2d[0], q.suh)
    assert torch.equal(fused.suh_2d[1], k.suh)
    assert torch.equal(fused.suh_2d[2], v.suh)

    kv = fused.slice_siblings(1, 3)
    assert isinstance(kv, EXL3MultiLinearWeight)
    assert kv.multi_a_count == 2
    assert kv.multi_a_n_bounds == (128,)
    assert kv.split_widths == (128, 128)
    assert torch.equal(kv.suh_2d[0], k.suh)
    assert torch.equal(kv.suh_2d[1], v.suh)

    only_v = fused.slice_siblings(2, 3)
    assert isinstance(only_v, EXL3LinearWeight)
    assert only_v.out_features == 128
    assert torch.equal(only_v.suh, v.suh)


def test_trellis_workspace_covers_multi_a_and_kv_slice():
    qkv = EXL3MultiLinearWeight.from_siblings(
        (
            _rand_exl3_weight(512, 1024, bits=5, seed=10),
            _rand_exl3_weight(512, 256, bits=5, seed=11),
            _rand_exl3_weight(512, 256, bits=5, seed=12),
        )
    )
    down = _rand_exl3_weight(512, 512, bits=4, seed=13)
    ws = TrellisWorkspace.from_weights((qkv, down), capacity=16, row_buckets=(1, 16), device="cpu", mixed=True)
    assert (512, 1536) in ws.geometries
    assert (512, 512) in ws.geometries
    assert ws.multi_a_geometries[(512, 1536)] == 3
    assert ws.multi_a_geometries[(512, 512)] == 2  # covered by sliced (k, v)
    views = ws.buffers(4, 512, 1536, multi_a_count=3)
    assert tuple(views["rotated_compute"].shape) == (12, 512)
    assert tuple(views["gemm_output"].shape) == (4, 1536)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compute_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 16])
def test_cuda_trellis_multi_a_qkv_split_and_fused_mlp_parity(compute_dtype, rows):
    from b12x.gemm import trellis_linear

    if not trellis_linear.is_supported():
        pytest.skip("SM12x trellis_linear not supported on this device")

    dev = torch.device("cuda:0")
    K, N_q, N_k, N_v, I = 512, 512, 256, 256, 512
    q_w = _rand_exl3_weight(K, N_q, bits=5, device=dev, seed=101)
    k_w = _rand_exl3_weight(K, N_k, bits=5, device=dev, seed=102)
    v_w = _rand_exl3_weight(K, N_v, bits=5, device=dev, seed=103)
    qkv_w = EXL3MultiLinearWeight.from_siblings((q_w, k_w, v_w))

    g_w = _rand_exl3_weight(K, I, bits=4, device=dev, seed=201)
    u_w = _rand_exl3_weight(K, I, bits=4, device=dev, seed=202)
    gu_w = EXL3MultiLinearWeight.from_siblings((g_w, u_w))
    d_w = _rand_exl3_weight(I, K, bits=5, device=dev, seed=203)

    ws = TrellisWorkspace.from_weights(
        (q_w, k_w, v_w, qkv_w, g_w, u_w, gu_w, d_w),
        capacity=rows,
        row_buckets=(rows,),
        device=dev,
        params_dtype=compute_dtype,
    )
    x = torch.randn((rows, K), dtype=torch.bfloat16, device=dev) * 0.2

    # 1. Compare 3-way split QKV vs 3 separate PreparedTrellisLinear calls
    q_ref = PreparedTrellisLinear(q_w, row_buckets=(rows,), params_dtype=compute_dtype, input_dtype=torch.bfloat16, workspace=ws)
    k_ref = PreparedTrellisLinear(k_w, row_buckets=(rows,), params_dtype=compute_dtype, input_dtype=torch.bfloat16, workspace=ws)
    v_ref = PreparedTrellisLinear(v_w, row_buckets=(rows,), params_dtype=compute_dtype, input_dtype=torch.bfloat16, workspace=ws)
    ref_q = q_ref(x, output=torch.empty((rows, N_q), dtype=torch.bfloat16, device=dev))
    ref_k = k_ref(x, output=torch.empty((rows, N_k), dtype=torch.bfloat16, device=dev))
    ref_v = v_ref(x, output=torch.empty((rows, N_v), dtype=torch.bfloat16, device=dev))

    qkv_op = _trellis_operation(
        None, "qkv", qkv_w, (rows,), {}, workspace=ws, post_mode="split", params_dtype=compute_dtype
    )
    qkv_mod = _TrellisSplitProjection(qkv_op, name="qkv")
    got_q, got_k, got_v = qkv_mod(x)
    torch.testing.assert_close(got_q, ref_q, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got_k, ref_k, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got_v, ref_v, atol=1e-2, rtol=1e-2)

    # 2. Compare TrellisFusedMLP (swiglu_pre + skip_input_hadamard) vs unfused gate + up + silu + down
    g_ref = PreparedTrellisLinear(g_w, row_buckets=(rows,), params_dtype=compute_dtype, input_dtype=torch.bfloat16, workspace=ws)
    u_ref = PreparedTrellisLinear(u_w, row_buckets=(rows,), params_dtype=compute_dtype, input_dtype=torch.bfloat16, workspace=ws)
    d_ref = PreparedTrellisLinear(d_w, row_buckets=(rows,), params_dtype=compute_dtype, input_dtype=torch.bfloat16, workspace=ws)
    g_out = g_ref(x, output=torch.empty((rows, I), dtype=torch.bfloat16, device=dev))
    u_out = u_ref(x, output=torch.empty((rows, I), dtype=torch.bfloat16, device=dev))
    inter = (F.silu(g_out) * u_out).contiguous()
    ref_mlp = d_ref(inter, output=torch.empty((rows, K), dtype=torch.bfloat16, device=dev))

    fused_mlp = TrellisFusedMLP(
        gu_w,
        d_w,
        hidden=K,
        intermediate=I,
        row_buckets=(rows,),
        trellis_cache={},
        trellis_workspace=ws,
        session=None,
        name="mlp",
        compute_dtype=compute_dtype,
    )
    got_mlp = fused_mlp(x)
    torch.testing.assert_close(got_mlp, ref_mlp, atol=2e-2, rtol=2e-2)

    # 3. Verify CUDA graph capture & replay with changed input
    x_buf = x.clone()
    out_qkv = [None]
    out_mlp = [None]
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_qkv[0] = qkv_mod(x_buf)
        out_mlp[0] = fused_mlp(x_buf)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_qkv[0][0], got_q, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_qkv[0][1], got_k, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_qkv[0][2], got_v, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_mlp[0], got_mlp, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_recorded_trellis_tuning_retains_zero_plan_owners_and_deterministic_names():
    from b12x.gemm import trellis_linear
    from ignition.preparation.tuning import RecordedPreparationSession

    if not trellis_linear.is_supported():
        pytest.skip("SM12x trellis_linear not supported on this device")

    dev = torch.device("cuda:0")
    K, N_q, N_k, N_v = 512, 512, 256, 256
    qkv_w = EXL3MultiLinearWeight.from_siblings(
        (
            _rand_exl3_weight(K, N_q, bits=5, device=dev, seed=301),
            _rand_exl3_weight(K, N_k, bits=5, device=dev, seed=302),
            _rand_exl3_weight(K, N_v, bits=5, device=dev, seed=303),
        )
    )
    ws = TrellisWorkspace.from_weights(
        (qkv_w,), capacity=16, row_buckets=(1, 16), device=dev, params_dtype=torch.float16
    )

    with RecordedPreparationSession(
        device=dev,
        checkpoint="test-trellis-p0-2-owners",
        workload_schema="quokka-test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        op = PreparedTrellisLinear(
            qkv_w,
            row_buckets=(1, 16),
            params_dtype=torch.float16,
            input_dtype=torch.bfloat16,
            workspace=ws,
            session=session,
            name="layers.0.self_attn.qkv_proj",
            post_mode="split",
        )
        names = list(session._recorded_requests.keys())
        assert names == [
            "layers.0.self_attn.qkv_proj.split.skip0.m1",
            "layers.0.self_attn.qkv_proj.split.skip0.m16",
        ], names
        session.tune()
        for rows, plan in op.plans.items():
            prepared = getattr(plan, "_prepared", None)
            assert prepared is not None, f"plan for m={rows} not materialized"
            assert prepared.owners == (), f"plan for m={rows} leaked owners: {prepared.owners}"
        x = torch.randn((16, K), dtype=torch.bfloat16, device=dev) * 0.1
        out_q = torch.empty((16, N_q), dtype=torch.bfloat16, device=dev)
        out_k = torch.empty((16, N_k), dtype=torch.bfloat16, device=dev)
        out_v = torch.empty((16, N_v), dtype=torch.bfloat16, device=dev)
        res = op(x, output=(out_q, out_k, out_v))
        assert len(res) == 3 and all(torch.isfinite(t).all() for t in res)
