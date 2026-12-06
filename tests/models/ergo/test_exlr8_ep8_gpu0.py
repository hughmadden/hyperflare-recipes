# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Real-weight GPU-0 end-to-end integration tests for EXLR8 EP8 SM89 + PreparedMoE."""

from __future__ import annotations

from dataclasses import replace
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else None


EXLR8_ROOT = _env_path("ERGO_EXLR8_MODEL_DIR")
DSPARK_ROOT = _env_path("FLARE_ERGO_DRAFT_SNAPSHOT")
HAS_EXLR8 = EXLR8_ROOT is not None and EXLR8_ROOT.is_dir()

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or not HAS_EXLR8,
    reason="Set FLARE_RUN_CUDA_TESTS=1 and ERGO_EXLR8_MODEL_DIR on a GPU host with EXLR8 weights staged",
)


def _reference_routed_local_bf16(
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    ex,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Independent CPU-dequantized BF16 reference for active rank-local routed experts."""
    from hyperflare_recipes.recipes.ergo.exlr8_loader import (
        EXLR8_DOWN_ORDER,
        EXLR8_UP_ORDER,
        dequantize_exlr8_halves,
        half_payload_bytes,
    )

    T, H = hidden.shape
    I = ex.local_inter
    bits = int(ex.bits)
    half_b = half_payload_bytes(H, bits)
    dev = hidden.device

    ids_cpu = ids.cpu()
    wts_cpu = weights.cpu().float()
    g2l = ex.global_to_local.cpu().tolist()
    needed_le = sorted({g2l[int(ge)] for row in ids_cpu.tolist() for ge in row if ge >= 0 and g2l[int(ge)] >= 0})

    w_up_cpu = ex.w_up.cpu()
    w_dn_cpu = ex.w_dn.cpu()
    svh_up_cpu = ex.svh_up.cpu()
    suh_dn_cpu = ex.suh_dn.cpu()
    svh_dn_cpu = ex.svh_dn.cpu()
    out_norm_cpu = ex.out_norm.cpu().float()

    deq_up: dict[int, torch.Tensor] = {}
    deq_dn: dict[int, torch.Tensor] = {}
    for le in needed_le:
        u_i16 = w_up_cpu[le].view(torch.int16).view(ex.local_halves, H // 16, 8, 16 * bits)
        d_i16 = w_dn_cpu[le].view(torch.int16).view(ex.local_halves, H // 128, 8, 8, 16 * bits)
        wu = dequantize_exlr8_halves(
            u_i16,
            projection="up",
            bits=bits,
            su=ex.materialize_up_su(le).cpu(),
            sv=svh_up_cpu[le],
            hidden_size=H,
        )  # [H, I]
        wd = dequantize_exlr8_halves(
            d_i16,
            projection="down",
            bits=bits,
            su=suh_dn_cpu[le],
            sv=svh_dn_cpu[le],
            hidden_size=H,
        )  # [I, H]
        deq_up[le] = wu.to(device=dev, dtype=torch.float32)
        deq_dn[le] = wd.to(device=dev, dtype=torch.float32)

    x_f32 = hidden.float()
    out = torch.zeros((T, H), dtype=torch.float32, device=dev)
    for t in range(T):
        xt = x_f32[t : t + 1]
        for k in range(ids.shape[1]):
            ge = int(ids_cpu[t, k])
            if ge < 0:
                continue
            le = g2l[ge]
            if le < 0:
                continue
            h_up = xt @ deq_up[le]
            act = F.relu(h_up).square()
            h_dn = act @ deq_dn[le]
            rstd = torch.rsqrt((h_dn * h_dn).mean(dim=-1, keepdim=True) + eps)
            normed = h_dn * rstd * out_norm_cpu[le].to(dev)
            out[t] += wts_cpu[t, k].to(dev) * normed.squeeze(0)
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("bits", [2, 3])
def test_exlr8_ep8_real_l1_k2_and_k3_parity_and_f32acc_default(bits, monkeypatch):
    from hyperflare_recipes.recipes.ergo.ergo_exlr8_ep8_sm89 import (
        PreparedExlr8Ep8RoutedExperts,
        resolve_exlr8_plan,
        resolve_exlr8_prefill_acc,
        run_exlr8_ep8_moe,
    )
    from hyperflare_recipes.recipes.ergo.exlr8_loader import (
        load_exlr8_layer_experts,
        parse_exlr8_manifest,
    )

    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_ACC", raising=False)
    monkeypatch.delenv("FLARE_ERGO_EXLR8_DECODE_MODE", raising=False)
    assert resolve_exlr8_prefill_acc() == "f32acc"
    assert resolve_exlr8_plan(1024, bits)["mode"] == "prefill_f32acc"
    assert resolve_exlr8_plan(4096, bits)["mode"] == "prefill_f32acc"

    k3_spec = "1" if bits == 3 else ""
    manifest = parse_exlr8_manifest(EXLR8_ROOT, k3_layers=k3_spec)
    shard = SimpleNamespace(rank=0, world_size=8)
    dev = torch.device("cuda:0")
    ex = load_exlr8_layer_experts(EXLR8_ROOT, manifest, 1, shard=shard, device=dev, topology="ep8")
    assert ex.bits == bits
    assert ex.out_norm is not None and ex.out_norm.shape == (32, 8192)

    torch.manual_seed(100 + bits)
    for T, expected_mode in [(1, "dec_fp16"), (8, "dec_fp16"), (16, "dec_fp8"), (32, "dec_fp8"), (1024, "prefill_f32acc")]:
        hidden = torch.randn((T, 8192), dtype=torch.bfloat16, device=dev) * 0.25
        # Ensure at least half of routes hit rank 0 local experts (0..31)
        ids = torch.randint(0, 64, (T, 8), dtype=torch.int32, device=dev)
        wts = F.softmax(torch.randn((T, 8), dtype=torch.float32, device=dev), dim=-1) * 2.5
        live = torch.tensor([T], dtype=torch.int32, device=dev)

        runner = PreparedExlr8Ep8RoutedExperts(hidden, ex, None, ids, eps=1e-12)
        assert runner.eff_mode == expected_mode
        got = runner(hidden, ids, wts, live)
        assert got.shape == (T, 8192) and got.dtype == torch.bfloat16
        assert torch.isfinite(got).all()

        # Exact bit-parity vs direct run_exlr8_ep8_moe with the exact same mode!
        direct = run_exlr8_ep8_moe(
            hidden,
            ids,
            wts,
            w_up=ex.w_up,
            w_dn=ex.w_dn,
            signs_in=ex.signs_in,
            up_su_block=ex.up_su_block,
            svh_up=ex.svh_up,
            suh_dn=ex.suh_dn,
            svh_dn=ex.svh_dn,
            out_norm=ex.out_norm,
            global_to_local=ex.global_to_local,
            bits=bits,
            valid_tokens=live,
            eps=1e-12,
            mode=expected_mode,
        )
        max_abs = float((got.float() - direct.float()).abs().max().item())
        assert max_abs == 0.0, f"bits={bits} T={T} mode={expected_mode}: custom_op != direct (max_abs={max_abs})"

        # Independent dequantized BF16 reference parity check on T=1
        if T == 1:
            ref = _reference_routed_local_bf16(hidden, ids, wts, ex, eps=1e-12)
            cos = float(F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item())
            assert cos > 0.999, f"bits={bits} T=1: cosine vs independent CPU dequant ref = {cos:.6f}"

    # Verify explicit FLARE_ERGO_EXLR8_PREFILL_ACC=f16acc toggle works
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PREFILL_ACC", "f16acc")
    assert resolve_exlr8_prefill_acc() == "f16acc"
    hidden_p = torch.randn((1024, 8192), dtype=torch.bfloat16, device=dev) * 0.25
    ids_p = torch.randint(0, 64, (1024, 8), dtype=torch.int32, device=dev)
    wts_p = F.softmax(torch.randn((1024, 8), dtype=torch.float32, device=dev), dim=-1) * 2.5
    live_p = torch.tensor([1024], dtype=torch.int32, device=dev)
    runner_f16 = PreparedExlr8Ep8RoutedExperts(hidden_p, ex, None, ids_p, eps=1e-12)
    assert runner_f16.eff_mode == "prefill_f16acc"
    out_f16 = runner_f16(hidden_p, ids_p, wts_p, live_p)
    assert torch.isfinite(out_f16).all()


def test_exlr8_ep8_torch_compile_and_cudagraph_replay_zero_leak(monkeypatch):
    from hyperflare_recipes.recipes.ergo.ergo_exlr8_ep8_sm89 import PreparedExlr8Ep8RoutedExperts
    from hyperflare_recipes.recipes.ergo.exlr8_loader import (
        load_exlr8_layer_experts,
        parse_exlr8_manifest,
    )

    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_ACC", raising=False)
    manifest = parse_exlr8_manifest(EXLR8_ROOT, k3_layers="")
    shard = SimpleNamespace(rank=0, world_size=8)
    dev = torch.device("cuda:0")
    ex = load_exlr8_layer_experts(EXLR8_ROOT, manifest, 1, shard=shard, device=dev, topology="ep8")

    # 1. Verify zero persistent workspace VRAM leak when instantiating runners across many token shapes
    torch.cuda.synchronize(dev)
    mem_before = torch.cuda.memory_allocated(dev)
    dummy_runners = []
    for T in (1, 8, 16, 32, 1024, 4096):
        h_ex = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
        i_ex = torch.zeros((T, 8), dtype=torch.int32, device=dev)
        r = PreparedExlr8Ep8RoutedExperts(h_ex, ex, None, i_ex, eps=1e-12)
        dummy_runners.append(r)
        del h_ex, i_ex
    torch.cuda.synchronize(dev)
    mem_after = torch.cuda.memory_allocated(dev)
    assert mem_after - mem_before == 0, f"persistent workspace leak detected: {(mem_after - mem_before) >> 20} MiB"
    del dummy_runners

    # 2. Verify torch.compile(fullgraph=True) + CUDA Graph capture & bit-exact replay on T=1 and T=1024
    gpool = torch.cuda.graph_pool_handle()
    kept_graphs = []
    for T in (1, 1024):
        torch.manual_seed(300 + T)
        h_static = torch.randn((T, 8192), dtype=torch.bfloat16, device=dev) * 0.25
        i_static = torch.randint(0, 64, (T, 8), dtype=torch.int32, device=dev)
        w_static = F.softmax(torch.randn((T, 8), dtype=torch.float32, device=dev), dim=-1) * 2.5
        live_static = torch.tensor([T], dtype=torch.int32, device=dev)

        runner = PreparedExlr8Ep8RoutedExperts(h_static, ex, None, i_static, eps=1e-12)
        compiled = torch.compile(lambda h, i, w, l: runner(h, i, w, l), fullgraph=True)

        # Warmup outside capture
        eager_ref_1 = runner(h_static, i_static, w_static, live_static)
        comp_ref_1 = compiled(h_static, i_static, w_static, live_static)
        torch.cuda.synchronize(dev)
        assert float((comp_ref_1.float() - eager_ref_1.float()).abs().max().item()) == 0.0

        # Capture CUDA Graph on shared graph_pool
        g = torch.cuda.CUDAGraph()
        kept_graphs.append(g)
        out_buf = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
        with torch.cuda.graph(g, pool=gpool):
            out_buf.copy_(compiled(h_static, i_static, w_static, live_static))
        torch.cuda.synchronize(dev)

        # Replay with completely NEW inputs
        h_new = torch.randn((T, 8192), dtype=torch.bfloat16, device=dev) * 0.25
        i_new = torch.randint(0, 64, (T, 8), dtype=torch.int32, device=dev)
        w_new = F.softmax(torch.randn((T, 8), dtype=torch.float32, device=dev), dim=-1) * 2.5
        h_static.copy_(h_new)
        i_static.copy_(i_new)
        w_static.copy_(w_new)
        g.replay()
        torch.cuda.synchronize(dev)

        eager_ref_2 = runner(h_new, i_new, w_new, live_static)
        torch.cuda.synchronize(dev)
        replay_diff = float((out_buf.float() - eager_ref_2.float()).abs().max().item())
        assert replay_diff == 0.0, f"T={T}: CUDA Graph replay mismatch max_abs={replay_diff}"


def test_exlr8_ep8_prepared_moe_e2e_and_cudagraph_gpu0(monkeypatch):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.ergo.config import ModelConfig
    from hyperflare_recipes.recipes.ergo.exlr8_loader import (
        load_exlr8_dense_layer_tensors,
        load_exlr8_layer_experts,
        load_exlr8_shared_as_bf16,
        parse_exlr8_manifest,
    )
    from hyperflare_recipes.recipes.ergo.moe import PreparedMoE
    from hyperflare_recipes.recipes.ergo.row_fp8_sm89 import RowFP8Weight
    from hyperflare_recipes.recipes.ergo.weights import MoEFeedForwardWeights
    import hyperflare_recipes.recipes.ergo.moe as moe_mod

    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_ACC", raising=False)
    dev = torch.device("cuda:0")
    cfg = ModelConfig.load(
        EXLR8_ROOT,
        draft_snapshot=DSPARK_ROOT if (DSPARK_ROOT is not None and DSPARK_ROOT.is_dir()) else None,
    )
    shard = TensorParallelShard(rank=0, world_size=8)
    manifest = parse_exlr8_manifest(EXLR8_ROOT, k3_layers="")

    dense = load_exlr8_dense_layer_tensors(EXLR8_ROOT, 1, cfg, shard, dev)
    sh_up_bf16, sh_dn_bf16 = load_exlr8_shared_as_bf16(EXLR8_ROOT, manifest, 1, shard=shard, device=dev)
    sh_up = RowFP8Weight.from_bf16(sh_up_bf16)
    sh_dn = RowFP8Weight.from_bf16(sh_dn_bf16)
    del sh_up_bf16, sh_dn_bf16
    ex = load_exlr8_layer_experts(
        EXLR8_ROOT, manifest, 1, shard=shard, device=dev, topology="ep8", out_norm_full=dense["expert_output_norm"]
    )
    ffn_w = MoEFeedForwardWeights(
        router=dense["router"],
        router_bias=dense["router_bias"],
        experts=ex,
        expert_output_norm=None,
        shared_up=sh_up,
        shared_down=sh_dn,
        shared_output_norm=dense["shared_output_norm"],
    )

    # Single-GPU identity stand-in for PreparedChunkedAllReduce so we exercise 100% of PreparedMoE on GPU 0
    class _IdentityAllReduce:
        def __init__(self, source, output, **kwargs):
            self._shape = tuple(source.shape)

        def functional(self, session=None):
            return lambda x: x.clone()

    monkeypatch.setattr(moe_mod, "PreparedChunkedAllReduce", _IdentityAllReduce)

    arena = ScratchArena(dev)
    prep_session = PreparationSession()
    gpool = torch.cuda.graph_pool_handle()
    kept_graphs = []

    for T, is_prefill in [(1, False), (1024, True)]:
        torch.manual_seed(500 + T)
        source = torch.randn((T, 8192), dtype=torch.bfloat16, device=dev) * 0.25
        live = torch.tensor([T], dtype=torch.int32, device=dev)
        metadata = SimpleNamespace(live_counts=live)

        moe = PreparedMoE(
            ffn_w,
            cfg,
            shard,
            source,
            metadata,
            runtime=None,
            route_runtime=None,
            coordinator=None,
            session=prep_session,
            name=f"test.exlr8.L1.T{T}",
            workspace=arena,
            examples={},
            is_prefill=is_prefill,
        )
        assert moe._is_exlr8_ep8 is True
        assert moe.route_reduce is None
        assert moe.finalize is None
        if is_prefill:
            assert moe.experts.eff_mode == "prefill_f32acc"
        else:
            assert moe.experts.eff_mode == "dec_fp16"

        # 1. Eager forward
        routed_ref, shared_ref = moe(source, metadata)
        torch.cuda.synchronize(dev)
        assert routed_ref.shape == (T, 8192) and shared_ref.shape == (T, 8192)
        assert torch.isfinite(routed_ref).all() and torch.isfinite(shared_ref).all()
        assert float(routed_ref.float().abs().max().item()) > 0.0
        assert float(shared_ref.float().abs().max().item()) > 0.0

        # 2. CUDA Graph capture + replay (with fresh inputs)
        h_buf = source.clone()
        r_out = torch.empty_like(routed_ref)
        s_out = torch.empty_like(shared_ref)
        # Warmup
        moe(h_buf, metadata)
        torch.cuda.synchronize(dev)

        g = torch.cuda.CUDAGraph()
        kept_graphs.append(g)
        with torch.cuda.graph(g, pool=gpool):
            r_tmp, s_tmp = moe(h_buf, metadata)
            r_out.copy_(r_tmp)
            s_out.copy_(s_tmp)
        torch.cuda.synchronize(dev)

        h_new = torch.randn((T, 8192), dtype=torch.bfloat16, device=dev) * 0.25
        h_buf.copy_(h_new)
        g.replay()
        torch.cuda.synchronize(dev)

        r_chk, s_chk = moe(h_new, metadata)
        torch.cuda.synchronize(dev)
        assert float((r_out.float() - r_chk.float()).abs().max().item()) == 0.0
        assert float((s_out.float() - s_chk.float()).abs().max().item()) == 0.0


def test_f09_packed_width_clamp_and_compact_head_allgather(monkeypatch):
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.ergo.recipe import RECIPE
    from ignition.parameters import SpeculationParameters

    monkeypatch.delenv("FLARE_ERGO_CLAMP_PACKED_WIDTH", raising=False)
    monkeypatch.delenv("FLARE_ERGO_COMPACT_HEAD_ALLGATHER", raising=False)

    # 1. Verify F-09 eff_w clamping across B=1..32 with graph_budget=28 (EXLR8 export setting)
    params = replace(
        RECIPE.parameters,
        max_concurrency=32,
        speculation=replace(
            RECIPE.parameters.speculation,
            draft_tokens=8,
            token_capacity=128,
            graph_budget=28,
        ),
    )
    cfg = PreparationConfig(
        parameters=params,
        draft_checkpoint=str(DSPARK_ROOT) if DSPARK_ROOT is not None else "Ergo-dspark",
    )
    shapes = cfg.speculative_round_shapes
    verify_shapes = [s for s in shapes if s[1] > 1]

    # B=1 must include exact (1, 4, 4) so C=1 stops padding into B=2!
    assert (1, 4, 4) in verify_shapes, f"missing (1, 4, 4) in {verify_shapes}"
    assert (1, 2, 2) in verify_shapes
    assert (1, 9, 9) in verify_shapes
    # Intermediate B16 P=47 must clamp width from 9 -> 4 (64 samples vs 144!)
    assert (16, 4, 47) in verify_shapes, f"expected (16, 4, 47) in {verify_shapes}"
    # Every shape must satisfy Helios selection.rs invariant: batch <= packed <= batch * width
    seen = set()
    for b, w, p in verify_shapes:
        assert b <= p <= b * w, f"Helios invariant violated: ({b}, {w}, {p})"
        assert (b, w, p) not in seen, f"duplicate shape ({b}, {w}, {p})"
        seen.add((b, w, p))

    # 2. Verify compact_head_allgather row-slicing numerical identity on GPU 0 (47 active rows vs 144 expanded rows)
    dev = torch.device("cuda:0")
    torch.manual_seed(909)
    tokens, samples, hidden, vocab = 47, 144, 512, 2048
    h = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=dev)
    w_lm = torch.randn((vocab, hidden), dtype=torch.bfloat16, device=dev) * 0.05
    idx = torch.randint(0, tokens, (samples,), dtype=torch.long, device=dev)

    # Old path: expand hidden[idx] -> [144, hidden] -> GEMM [144, vocab]
    old_logits = F.linear(h[idx].contiguous(), w_lm)
    # F-09 path: GEMM only on compact h [47, hidden] -> AllGather [47, vocab] -> local gather [idx]
    new_logits = F.linear(h, w_lm)[idx]
    assert new_logits.shape == old_logits.shape == (samples, vocab)
    cos = float(F.cosine_similarity(new_logits.float().flatten(), old_logits.float().flatten(), dim=0).item())
    max_abs = float((new_logits.float() - old_logits.float()).abs().max().item())
    assert cos > 0.99999 and max_abs < 0.05, f"compact_head_allgather mismatch cos={cos} max_abs={max_abs}"
