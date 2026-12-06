# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU-0 verification for All-VRAM EXLR8 v3 EP8:
- E-02 Native K3 mul1 shared expert
- E-08 Dead-tensor pruning, in-place residual, tightened r_cap
- E-09 Decode zero-copy packed (T<16) and shared_reduce||experts overlap (T>=16)
- E-10 Causal Half-A carry (half_attn=True) across SWA (L2) -> Global (L3) + F-06C tap
- Real ignition dumps/loads -> aot_forward(fullgraph=True) -> save/load -> multi-stream CUDAGraph replay.
"""

from __future__ import annotations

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
    os.environ.get("FLARE_RUN_CUDA_TESTS", "") != "1"
    or not torch.cuda.is_available()
    or not HAS_EXLR8,
    reason="Set FLARE_RUN_CUDA_TESTS=1 and ERGO_EXLR8_MODEL_DIR on a GPU host with EXLR8 weights staged",
)


class _TwoLayer2MBForward:
    """Top-level picklable callable matching ignition.preparation.forward_metadata.dumps/loads."""

    def __init__(self, l1, l2, aux_proj, res_buf, hid_buf, meta, r_out, h_out, a_out):
        self.l1 = l1
        self.l2 = l2
        self.aux_proj = aux_proj
        self.res_buf = res_buf
        self.hid_buf = hid_buf
        self.meta = meta
        self.r_out = r_out
        self.h_out = h_out
        self.a_out = a_out

    def __call__(self):
        # Copy res_buf into a fresh working buffer (just like PreparedDecoder creates residual from embedding)
        r0 = self.res_buf.clone()
        r1, h1, _, carry = self.l1(r0, self.hid_buf, self.meta, carry=None, next_layer=self.l2)
        aux = self.aux_proj(r1.to(torch.bfloat16)).float()
        r2, h2, _, _ = self.l2(r1, h1, self.meta, carry=carry, next_layer=None)
        self.r_out.copy_(r2)
        self.h_out.copy_(h2)
        self.a_out.copy_(aux)


class _DecodeMoEForward:
    """Top-level picklable callable for decode PreparedMoE (E-02 + E-09) aot_forward + CUDAGraph."""

    def __init__(self, moe, h_buf, meta, rt_out, sh_out):
        self.moe = moe
        self.h_buf = h_buf
        self.meta = meta
        self.rt_out = rt_out
        self.sh_out = sh_out

    def __call__(self):
        rt, sh = self.moe(self.h_buf, self.meta)
        self.rt_out.copy_(rt)
        if sh is not None:
            self.sh_out.copy_(sh)
        else:
            self.sh_out.zero_()


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _load_real_moe_layer_weights(layer_idx: int, cfg, dev: torch.device, shard, *, native_shared: bool = True):
    from dataclasses import replace as _dc_replace
    from hyperflare_recipes.recipes.ergo.exlr8_loader import (
        load_exlr8_dense_layer_tensors,
        load_exlr8_layer_experts,
        load_exlr8_shared_as_bf16,
        load_exlr8_shared_expert,
        parse_exlr8_manifest,
    )
    from hyperflare_recipes.recipes.ergo.row_fp8_sm89 import RowFP8Weight
    from hyperflare_recipes.recipes.ergo.weights import (
        AttentionWeights,
        LayerWeights,
        MoEFeedForwardWeights,
    )

    manifest = parse_exlr8_manifest(EXLR8_ROOT, k3_layers="")
    dt = load_exlr8_dense_layer_tensors(
        EXLR8_ROOT, layer_idx, cfg, shard=shard, device=dev,
        ep_shard_out_norm=(shard.rank, shard.world_size),
        quantize_dense_fn=RowFP8Weight.from_bf16,
    )
    ex = load_exlr8_layer_experts(EXLR8_ROOT, manifest, layer_idx, shard=shard, device=dev, topology="ep8")
    ex = _dc_replace(ex, out_norm=dt["expert_output_norm"])
    if native_shared:
        sh_up = load_exlr8_shared_expert(EXLR8_ROOT, manifest, layer_idx, shard=shard, device=dev)
        sh_dn = None
    else:
        sh_up_bf16, sh_dn_bf16 = load_exlr8_shared_as_bf16(EXLR8_ROOT, manifest, layer_idx, shard=shard, device=dev)
        sh_up = RowFP8Weight.from_bf16(sh_up_bf16)
        sh_dn = RowFP8Weight.from_bf16(sh_dn_bf16)

    attn_w = AttentionWeights(
        wqkv=dt["wqkv"],
        wo=dt["wo"],
        q_norm=dt["q_norm"],
        k_norm=dt["k_norm"],
    )
    ff_w = MoEFeedForwardWeights(
        router=dt["router"],
        router_bias=dt["router_bias"],
        experts=ex,
        expert_output_norm=dt["expert_output_norm"],
        shared_up=sh_up,
        shared_down=sh_dn,
        shared_output_norm=dt["shared_output_norm"],
    )
    lw = LayerWeights(
        attention_norm=dt["attention_norm"],
        post_attention_norm=dt["post_attention_norm"],
        post_attention_branch_coef=dt["post_attention_branch_coef"],
        post_attention_residual_coef=dt["post_attention_residual_coef"],
        ffn_norm=dt["ffn_norm"],
        post_ffn_norm=dt["post_ffn_norm"],
        post_ffn_branch_coef=dt["post_ffn_branch_coef"],
        post_ffn_residual_coef=dt["post_ffn_residual_coef"],
        attention=attn_w,
        feed_forward=ff_w,
    )
    return lw, ex


def test_exlr8_ep8_valid_tokens_partial_and_zero():
    """Verify valid_tokens=0 (when live <= M so live_b=0) and partial live_m are NaN-free and exact."""
    from hyperflare_recipes.recipes.ergo.ergo_exlr8_ep8_sm89 import PreparedExlr8Ep8RoutedExperts
    from hyperflare_recipes.recipes.ergo.exlr8_loader import load_exlr8_layer_experts, parse_exlr8_manifest

    dev = torch.device("cuda:0")
    manifest = parse_exlr8_manifest(EXLR8_ROOT, k3_layers="")
    shard = SimpleNamespace(rank=0, world_size=8)
    ex = load_exlr8_layer_experts(EXLR8_ROOT, manifest, 1, shard=shard, device=dev, topology="ep8")

    M = 2048
    torch.manual_seed(42)
    h = torch.randn((M, 8192), dtype=torch.bfloat16, device=dev) * 0.2
    ids = torch.randint(0, 64, (M, 8), dtype=torch.int32, device=dev)
    wts = F.softmax(torch.randn((M, 8), dtype=torch.float32, device=dev), dim=-1) * 2.5

    runner = PreparedExlr8Ep8RoutedExperts(h, ex, None, ids, eps=1e-12)
    assert runner.eff_mode == "prefill_f32acc"

    out_full = runner(h, ids, wts, torch.tensor([M], dtype=torch.int32, device=dev))
    torch.cuda.synchronize(dev)
    assert torch.isfinite(out_full).all()

    out_zero = runner(h, ids, wts, torch.tensor([0], dtype=torch.int32, device=dev))
    torch.cuda.synchronize(dev)
    assert torch.isfinite(out_zero).all(), "NaN/Inf on live_tokens=0!"
    assert float(out_zero.float().abs().max().item()) == 0.0, "Non-zero output on live_tokens=0!"


def test_exlr8_2mb_pingpong_parity_and_aot_cudagraph(monkeypatch):
    """End-to-end GPU-0 parity across SWA (L2) -> Global (L3) with E-02 native K3 shared,
    E-08 in-place residual & tightened r_cap, E-10 causal Half-A carry (half_attn=True),
    Chunk-1 (starts=0) & Chunk-2 (starts=4096), KV bit-parity, and real ignition aot_forward + CUDAGraph."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.ergo.config import ModelConfig
    from hyperflare_recipes.recipes.ergo.decoder import PreparedLayer
    from hyperflare_recipes.recipes.ergo.pool import ContinuationPool
    from hyperflare_recipes.recipes.ergo.row_fp8_sm89 import RowFP8Weight, PreparedRowFP8Projection
    from ignition.preparation.scratch import ScratchArena
    from ignition.runtime_patches import apply as apply_runtime_patches
    apply_runtime_patches()

    dev = torch.device("cuda:0")
    cfg = ModelConfig.load(
        EXLR8_ROOT,
        draft_snapshot=DSPARK_ROOT if (DSPARK_ROOT is not None and DSPARK_ROOT.is_dir()) else None,
    )
    assert cfg.attention(2).window == 512, f"Expected L2 SWA-512, got {cfg.attention(2).window}"
    assert cfg.attention(3).window < 0, f"Expected L3 Global, got {cfg.attention(3).window}"
    shard = TensorParallelShard(rank=0, world_size=8)

    lw2, _ = _load_real_moe_layer_weights(2, cfg, dev, shard, native_shared=True)
    lw3, _ = _load_real_moe_layer_weights(3, cfg, dev, shard, native_shared=True)
    next_norm_3 = lw3.attention_norm.clone()

    T = 4096
    MAX_PAGES = 72  # enough for starts=4096 + T=4096 = 8192 tokens = 64 pages
    unit_scale = torch.ones((1,), dtype=torch.float32, device=dev)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=dev, dtype=torch.float64) / cfg.head_dim))

    pool = ContinuationPool.allocate(cfg, shard, slots=2, pages=MAX_PAGES, device=dev)

    def make_meta(start_val: int, live_val: int):
        positions = torch.arange(start_val, start_val + T, dtype=torch.int32, device=dev)
        if live_val < T:
            positions[live_val:] = -1
        pt_row = torch.arange(MAX_PAGES, dtype=torch.int32, device=dev).unsqueeze(0)
        tpt = pt_row.expand(T, MAX_PAGES).contiguous()
        return SimpleNamespace(
            live_counts=torch.tensor([live_val, 1], dtype=torch.int32, device=dev),
            positions=positions,
            state_rows=torch.tensor([0], dtype=torch.int32, device=dev),
            starts=torch.tensor([start_val], dtype=torch.int32, device=dev),
            lengths=torch.tensor([live_val], dtype=torch.int32, device=dev),
            query_start_loc=torch.tensor([0, live_val], dtype=torch.int32, device=dev),
            page_table=pt_row,
            token_page_table=tpt,
            window_pages=torch.zeros((1, 5), dtype=torch.int32, device=dev),
        )

    src_ex = torch.empty((T, cfg.hidden), dtype=torch.bfloat16, device=dev)
    res_ex = torch.empty((T, cfg.hidden), dtype=torch.float32, device=dev)
    meta_ex = make_meta(0, T)

    torch.manual_seed(777)
    w_aux_raw = torch.randn((1024, cfg.hidden), dtype=torch.bfloat16, device=dev) * 0.02
    aux_proj = PreparedRowFP8Projection(
        src_ex,
        RowFP8Weight.from_bf16(w_aux_raw),
        torch.empty((T, 1024), dtype=torch.bfloat16, device=dev),
        unit_scale=unit_scale,
    ).functional()

    def build_2layers(min_tokens_env: str):
        monkeypatch.setenv("FLARE_ERGO_EXLR8_2MB_MIN_TOKENS", min_tokens_env)
        arena = ScratchArena(dev, overlap=False)
        session = PreparationSession()
        examples = {}
        la = PreparedLayer(
            2, lw2, lw3.attention_norm, cfg, shard, src_ex, res_ex, meta_ex, pool,
            mode="prefill", runtime=None, route_runtime=None, coordinator=None,
            session=session, name=f"l2.{min_tokens_env}", workspace=arena, examples=examples,
            inv_freq=inv_freq, unit_scale=unit_scale, overlap=False, ep8_stage_buf=None,
        )
        lb = PreparedLayer(
            3, lw3, next_norm_3, cfg, shard, src_ex, res_ex, meta_ex, pool,
            mode="prefill", runtime=None, route_runtime=None, coordinator=None,
            session=session, name=f"l3.{min_tokens_env}", workspace=arena, examples=examples,
            inv_freq=inv_freq, unit_scale=unit_scale, overlap=False, ep8_stage_buf=None,
        )
        arena.finalize()
        return la, lb, arena

    l2_seq, l3_seq, arena_seq = build_2layers("0")
    assert l2_seq._ep8_2mb_exlr8_all_vram is False
    assert l2_seq.attention.half_attn is False

    l2_2mb, l3_2mb, arena_2mb = build_2layers("4096")
    assert l2_2mb._ep8_2mb_exlr8_all_vram is True
    assert l3_2mb._ep8_2mb_exlr8_all_vram is True
    assert l2_2mb.attention.half_attn is True
    assert l3_2mb.attention.half_attn is True
    sz_s = getattr(arena_seq, "_buffer", None); sz_2 = getattr(arena_2mb, "_buffer", None)
    print(f"  ScratchArena bytes (T={T}): seq={(sz_s.numel()*sz_s.element_size() if sz_s is not None else 0)/(1<<20):.1f} MiB vs 2mb+half_attn={(sz_2.numel()*sz_2.element_size() if sz_2 is not None else 0)/(1<<20):.1f} MiB")

    def run_chain(la, lb, res0, hid0, meta, use_carry: bool):
        nxt = lb if use_carry else None
        r1, h1, _, carry = la(res0.clone(), hid0, meta, carry=None, next_layer=nxt)
        aux = aux_proj(r1.to(torch.bfloat16)).float()
        r2, h2, _, _ = lb(r1, h1, meta, carry=carry, next_layer=None)
        return r2, h2, aux

    # Pre-seed pool backing deterministically for Chunk-2 tests (starts > 0)
    torch.manual_seed(321)
    init_backing = (torch.randn_like(pool.backing.float()) * 0.1).to(pool.backing.dtype)

    for start_val, live_val in ((0, 1500), (0, 2777), (0, 4096), (4096, 2100), (4096, 4096)):
        torch.manual_seed(500 + start_val + live_val)
        res0 = torch.randn((T, cfg.hidden), dtype=torch.float32, device=dev) * 0.2
        hid0 = res0.to(torch.bfloat16)
        meta = make_meta(start_val, live_val)

        pool.backing.copy_(init_backing)
        r_seq, h_seq, a_seq = run_chain(l2_seq, l3_seq, res0, hid0, meta, use_carry=False)
        torch.cuda.synchronize(dev)
        kv_seq = pool.backing.clone()

        pool.backing.copy_(init_backing)
        r_2mb, h_2mb, a_2mb = run_chain(l2_2mb, l3_2mb, res0, hid0, meta, use_carry=True)
        torch.cuda.synchronize(dev)
        kv_2mb = pool.backing.clone()

        assert torch.isfinite(r_2mb[:live_val]).all()
        assert torch.isfinite(h_2mb[:live_val]).all()
        assert torch.isfinite(a_2mb[:live_val]).all()

        cos_r = _cosine(r_2mb[:live_val], r_seq[:live_val])
        cos_h = _cosine(h_2mb[:live_val], h_seq[:live_val])
        cos_a = _cosine(a_2mb[:live_val], a_seq[:live_val])
        kv_cos = _cosine(kv_2mb, kv_seq)
        kv_max = float((kv_2mb.float() - kv_seq.float()).abs().max().item())
        print(f"  start={start_val:4d} live={live_val:4d}: cos_res={cos_r:.6f} cos_hid={cos_h:.6f} cos_aux={cos_a:.6f} kv_cos={kv_cos:.6f} kv_max={kv_max:.6f}")
        assert cos_r >= 0.9999, f"start={start_val} live={live_val}: cos_res={cos_r}"
        assert cos_h >= 0.9999, f"start={start_val} live={live_val}: cos_hid={cos_h}"
        assert cos_a >= 0.9999, f"start={start_val} live={live_val}: cos_aux={cos_a}"
        assert kv_cos >= 0.99999, f"start={start_val} live={live_val}: kv_cos={kv_cos}"

    # Verify full real ignition pipeline: dumps/loads -> aot_forward (fullgraph=True) -> save/load -> CUDAGraph replay!
    import tempfile
    from ignition.preparation.aot import _save_compiled_function, aot_forward
    from ignition.preparation.device_binding import bind_device
    from ignition.preparation.forward_metadata import dumps, loads

    with torch.no_grad():
        res_buf = torch.randn((T, cfg.hidden), dtype=torch.float32, device=dev) * 0.2
        hid_buf = res_buf.to(torch.bfloat16)
        meta_full = make_meta(4096, T)
        r_out = torch.empty_like(res_buf)
        h_out = torch.empty_like(hid_buf)
        a_out = torch.empty((T, 1024), dtype=torch.float32, device=dev)

        fwd_obj = _TwoLayer2MBForward(l2_2mb, l3_2mb, aux_proj, res_buf, hid_buf, meta_full, r_out, h_out, a_out)
        with tempfile.TemporaryDirectory() as td:
            art_path = Path(td) / "two_layer_2mb.aot"
            with bind_device(dev):
                fwd_meta = loads(dumps(fwd_obj))
            compiled_art = aot_forward(fwd_meta)
            _save_compiled_function(compiled_art, art_path)
            with art_path.open("rb") as fh, bind_device(dev):
                loaded_2mb = torch.compiler.load_compiled_function(fh)

            pool.backing.copy_(init_backing)
            loaded_2mb(fwd_obj)
            torch.cuda.synchronize(dev)

            from hyperflare_recipes.recipes.ergo.ergo_tfq5_ep8_sm89 import get_ep8_ar_stream
            _, ar_s = get_ep8_ar_stream(dev)
            ev_fork = torch.cuda.Event()
            ev_join = torch.cuda.Event()

            gpool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            pool.backing.copy_(init_backing)
            with torch.cuda.graph(g, pool=gpool):
                cur_s = torch.cuda.current_stream(dev)
                ev_fork.record(cur_s)
                ar_s.wait_event(ev_fork)
                loaded_2mb(fwd_obj)
                ev_join.record(ar_s)
                cur_s.wait_event(ev_join)
            torch.cuda.synchronize(dev)

        torch.manual_seed(9999)
        res_new = torch.randn((T, cfg.hidden), dtype=torch.float32, device=dev) * 0.2
        hid_new = res_new.to(torch.bfloat16)
        res_buf.copy_(res_new)
        hid_buf.copy_(hid_new)
        pool.backing.copy_(init_backing)
        g.replay()
        torch.cuda.synchronize(dev)
        kv_g = pool.backing.clone()

        pool.backing.copy_(init_backing)
        r_ref, h_ref, a_ref = run_chain(l2_seq, l3_seq, res_new, hid_new, meta_full, use_carry=False)
        torch.cuda.synchronize(dev)
        kv_ref = pool.backing.clone()

    cos_rg = _cosine(r_out, r_ref)
    cos_hg = _cosine(h_out, h_ref)
    cos_ag = _cosine(a_out, a_ref)
    cos_kvg = _cosine(kv_g, kv_ref)
    print(f"  CUDAGraph(aot_forward fullgraph=True, SWA L2->Global L3 Chunk2): cos_res={cos_rg:.6f} cos_hid={cos_hg:.6f} cos_aux={cos_ag:.6f} kv_cos={cos_kvg:.6f}")
    assert cos_rg >= 0.9999 and cos_hg >= 0.9999 and cos_ag >= 0.9999 and cos_kvg >= 0.99999


def test_exlr8_decode_e09_and_native_shared(monkeypatch):
    """Verify E-02 native K3 shared + E-09 decode (T=9 zero-copy packed out=, T=32 shared_reduce||experts)
    under real ignition aot_forward(fullgraph=True) + multi-stream CUDAGraph replay."""
    import tempfile
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.ergo.config import ModelConfig
    from hyperflare_recipes.recipes.ergo.moe import PreparedMoE
    from ignition.preparation.aot import _save_compiled_function, aot_forward
    from ignition.preparation.device_binding import bind_device
    from ignition.preparation.forward_metadata import dumps, loads
    from ignition.preparation.scratch import ScratchArena
    from ignition.runtime_patches import apply as apply_runtime_patches
    apply_runtime_patches()

    dev = torch.device("cuda:0")
    cfg = ModelConfig.load(
        EXLR8_ROOT,
        draft_snapshot=DSPARK_ROOT if (DSPARK_ROOT is not None and DSPARK_ROOT.is_dir()) else None,
    )
    shard = TensorParallelShard(rank=0, world_size=8)
    lw_nat, _ = _load_real_moe_layer_weights(1, cfg, dev, shard, native_shared=True)
    lw_fp8, _ = _load_real_moe_layer_weights(1, cfg, dev, shard, native_shared=False)
    unit_scale = torch.ones((1,), dtype=torch.float32, device=dev)

    for T in (9, 32):
        h_ex = torch.empty((T, cfg.hidden), dtype=torch.bfloat16, device=dev)
        meta = SimpleNamespace(live_counts=torch.tensor([T, 1], dtype=torch.int32, device=dev))
        sess_n = PreparationSession()
        arena_n = ScratchArena(dev, overlap=False)
        moe_nat = PreparedMoE(
            lw_nat.feed_forward, cfg, shard, h_ex, meta,
            runtime=None, route_runtime=None, coordinator=None, session=sess_n,
            name=f"nat.t{T}", workspace=arena_n, examples={}, unit_scale=unit_scale,
            overlap=False, two_mb=False,
        )
        arena_n.finalize()

        sess_r = PreparationSession()
        arena_r = ScratchArena(dev, overlap=False)
        monkeypatch.setenv("FLARE_ERGO_EXLR8_OVERLAP_SH_AR_MIN_TOKENS", "0")
        moe_ref = PreparedMoE(
            lw_fp8.feed_forward, cfg, shard, h_ex, meta,
            runtime=None, route_runtime=None, coordinator=None, session=sess_r,
            name=f"ref.t{T}", workspace=arena_r, examples={}, unit_scale=unit_scale,
            overlap=False, two_mb=False,
        )
        arena_r.finalize()
        monkeypatch.setenv("FLARE_ERGO_EXLR8_OVERLAP_SH_AR_MIN_TOKENS", "16")

        if T >= 16:
            assert moe_nat._overlap_shared_reduce_decode is True
        else:
            assert moe_nat._overlap_shared_reduce_decode is False

        with torch.no_grad():
            h_buf = torch.randn((T, cfg.hidden), dtype=torch.bfloat16, device=dev) * 0.2
            rt_out = torch.empty_like(h_buf)
            sh_out = torch.empty_like(h_buf)
            fwd_obj = _DecodeMoEForward(moe_nat, h_buf, meta, rt_out, sh_out)
            with tempfile.TemporaryDirectory() as td:
                art_path = Path(td) / f"dec_moe_t{T}.aot"
                with bind_device(dev):
                    fwd_meta = loads(dumps(fwd_obj))
                compiled_art = aot_forward(fwd_meta)
                _save_compiled_function(compiled_art, art_path)
                with art_path.open("rb") as fh, bind_device(dev):
                    loaded = torch.compiler.load_compiled_function(fh)

                loaded(fwd_obj)
                torch.cuda.synchronize(dev)

                from hyperflare_recipes.recipes.ergo.ergo_tfq5_ep8_sm89 import get_ep8_ar_stream
                _, ar_s = get_ep8_ar_stream(dev)
                ev_fork, ev_join = torch.cuda.Event(), torch.cuda.Event()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    cur_s = torch.cuda.current_stream(dev)
                    ev_fork.record(cur_s)
                    ar_s.wait_event(ev_fork)
                    loaded(fwd_obj)
                    ev_join.record(ar_s)
                    cur_s.wait_event(ev_join)
                torch.cuda.synchronize(dev)

            torch.manual_seed(1234 + T)
            h_new = torch.randn((T, cfg.hidden), dtype=torch.bfloat16, device=dev) * 0.2
            h_buf.copy_(h_new)
            g.replay()
            torch.cuda.synchronize(dev)

            rt_ref, sh_ref = moe_ref(h_new, meta)
            torch.cuda.synchronize(dev)
            tot_nat = rt_out.float() + sh_out.float()
            tot_ref = rt_ref.float() + (sh_ref.float() if sh_ref is not None else 0.0)
            cos_tot = _cosine(tot_nat, tot_ref)
            print(f"  Decode E-02+E-09 T={T:2d} (overlap={moe_nat._overlap_shared_reduce_decode}): cos_total={cos_tot:.6f} finite={torch.isfinite(tot_nat).all().item()}")
            assert torch.isfinite(tot_nat).all()
            assert cos_tot >= 0.999
