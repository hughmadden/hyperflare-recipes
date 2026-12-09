# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive CPU verification for Flare-PHOTON on Qwen4-35B-A3B dual-4090D."""

from __future__ import annotations

from dataclasses import fields, replace
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from ignition import planning
from ignition.declaration import Checkpoint, RankCosts
from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_recipes.components.photon import (
    GuardedSaliencePrefillCompactor,
    HybridPhotonKVCache,
    LayerDiagonalPhotonWeights,
    PHOTON_BUFFER,
    PHOTON_PARAMETER,
    PhotonMode,
    PhotonSidecar,
    align_block_rope_to_anchor,
    bind_photon_contract,
    compress_kv_blocks_diagonal,
    estimate_looped_prefill_flop_ratio,
    gather_token_photon_mode,
    partition_global_layers,
    partition_qwen4_qsa_layers,
)
from hyperflare_recipes.recipes.qwen38.contract import checkpoint_encoding
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.loop_sidecar import (
    build_loop_model_variants,
    build_photon_model_variants,
)
from hyperflare_recipes.recipes.qwen38.recipe import (
    LoopParameters,
    PhotonParameters,
    QWEN4_35B_RECIPE,
    Qwen38Checkpoint,
    Qwen38Parameters,
)


# ---------------------------------------------------------------------------
# 1. Hybrid Layer Partitioning (Entry/Exit + Final-Pass Anchor Invariants)
# ---------------------------------------------------------------------------


def test_qwen4_qsa_layer_partition_invariants() -> None:
    qsa = QWEN4_35B_GEOMETRY.qsa_layers
    assert qsa == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)

    # T=1: all 10 QSA layers are exact anchors.
    p_t1 = partition_qwen4_qsa_layers(qsa, loop_passes=1, block_size=4)
    assert p_t1.exact_anchor_layers == qsa
    assert p_t1.compressed_far_layers == ()
    assert p_t1.kv_capacity_multiplier == pytest.approx(1.0)

    # T=3 unified (preserve_t1_p0_exact=True): 14 exact (10 base + 4 p2 final), 4 compressed (p1).
    p_u3 = partition_qwen4_qsa_layers(qsa, loop_passes=3, block_size=4, preserve_t1_p0_exact=True)
    assert p_u3.total_layers == 18
    assert len(p_u3.exact_anchor_layers) == 14
    assert p_u3.compressed_far_layers == (115, 119, 123, 127)
    for final_vid in (215, 219, 223, 227):
        assert final_vid in p_u3.exact_anchor_layers
    assert p_u3.effective_layer_equivalent == pytest.approx(15.0)
    assert p_u3.kv_capacity_multiplier == pytest.approx(18.0 / 15.0)

    # T=3 dedicated / Elastic VMM per-variant pool: 10 exact anchors, 8 compressed (p0 + p1) -> 1.50x!
    p_d3 = partition_qwen4_qsa_layers(qsa, loop_passes=3, block_size=4, preserve_t1_p0_exact=False)
    assert p_d3.total_layers == 18
    assert len(p_d3.exact_anchor_layers) == 10
    assert p_d3.compressed_far_layers == (15, 19, 23, 27, 115, 119, 123, 127)
    assert p_d3.effective_layer_equivalent == pytest.approx(12.0)
    assert p_d3.kv_capacity_multiplier == pytest.approx(1.50)

    # Generalization check: Azcar15/Arcan Inkling-2 Hybrid 5,23 (8 global visits, 2 exact, 6 compressed 4:1).
    inkling = partition_global_layers((5, 11, 17, 111, 117, 211, 217, 23), (5, 23), block_size=4)
    assert inkling.kv_capacity_multiplier == pytest.approx(8.0 / 3.5)


# ---------------------------------------------------------------------------
# 2. HybridDiag KV Compressor: Norm-Collapse Fix, Head Isolation, Needle Recall
# ---------------------------------------------------------------------------


def test_diagonal_compressor_fixes_key_norm_collapse_and_isolates_heads() -> None:
    g = torch.Generator().manual_seed(1234)
    # Orthogonal/diverse 4-token blocks where naive mean pooling loses ~50% of L2 norm.
    k_raw = F.normalize(torch.randn((32, 4, 2, 256), generator=g), dim=-1) * 10.0
    v_raw = torch.randn((32, 4, 2, 256), generator=g)

    naive_mean = k_raw.mean(dim=1)
    naive_ratio = float((torch.linalg.vector_norm(naive_mean, dim=-1) / 10.0).mean().item())
    assert naive_ratio < 0.65, f"Expected substantial naive norm collapse, got {naive_ratio:.3f}"

    w = LayerDiagonalPhotonWeights.zero_shot(kv_heads=2, block_size=4, head_dim=256)
    k_comp, v_comp = compress_kv_blocks_diagonal(k_raw, v_raw, w)

    restored_ratio = float((torch.linalg.vector_norm(k_comp, dim=-1) / 10.0).mean().item())
    assert restored_ratio == pytest.approx(1.0, abs=1e-4)

    # Head isolation: modifying head 0 must have 0.0 effect on head 1.
    k_mut = k_raw.clone()
    v_mut = v_raw.clone()
    k_mut[:, :, 0, :] *= -7.0
    v_mut[:, :, 0, :] += 42.0
    k_comp2, v_comp2 = compress_kv_blocks_diagonal(k_mut, v_mut, w)
    assert torch.equal(k_comp[:, 1, :], k_comp2[:, 1, :])
    assert torch.equal(v_comp[:, 1, :], v_comp2[:, 1, :])


def test_hybrid_photon_kv_cache_closed_loop_compression_and_far_needle_recall() -> None:
    g = torch.Generator().manual_seed(2026)
    kv_heads, q_heads, head_dim = 2, 16, 256
    cache = HybridPhotonKVCache(
        kv_heads=kv_heads,
        head_dim=head_dim,
        block_size=4,
        sink_tokens=16,
        near_window=64,
        dtype=torch.float32,
    )

    total_tokens = 2048
    k_seq = F.normalize(torch.randn((total_tokens, kv_heads, head_dim), generator=g), dim=-1) * 8.0
    v_seq = torch.randn((total_tokens, kv_heads, head_dim), generator=g) * 0.1

    # Plant a distinct far-context needle block (4 aligned tokens at positions 512..515).
    needle_k = F.normalize(torch.randn((kv_heads, head_dim), generator=g), dim=-1) * 12.0
    needle_v = torch.full((kv_heads, head_dim), 5.0)
    k_seq[512:516] = needle_k.unsqueeze(0)
    v_seq[512:516] = needle_v.unsqueeze(0)

    # Stream in mixed prefill + decode chunks (closed-loop committed appends).
    cache.append_committed(k_seq[:1024], v_seq[:1024])
    cache.append_committed(k_seq[1024:2040], v_seq[1024:2040])
    for t in range(2040, total_tokens):
        cache.append_committed(k_seq[t : t + 1], v_seq[t : t + 1])

    assert cache.total_tokens == total_tokens
    assert cache.num_sink_tokens == 16
    assert cache.num_near_tokens == 64
    assert cache.num_far_blocks == (total_tokens - 16 - 64) // 4
    assert cache.compression_ratio_achieved > 3.5
    # Verify exact lossless Selene promotion span mapping covers [16, total_tokens - 64).
    assert cache.far_block_spans[0] == (16, 20)
    assert cache.far_block_spans[-1] == (total_tokens - 64 - 4, total_tokens - 64)

    # Query pointing at the planted far needle must retrieve needle_v cleanly (~5.0).
    q_needle = needle_k.repeat_interleave(q_heads // kv_heads, dim=0)  # [16, 256]
    out = cache.attend(q_needle)
    assert float(out.mean().item()) > 4.5, f"Far needle recall degraded: mean={float(out.mean().item()):.3f}"

    # F-05: Sparse 4-token-group QSA oracle maps selected far groups 1:1 to compressed Far slots.
    # Group 128 covers tokens [512..515] (the planted far needle!).
    sparse_out = cache.attend_sparse_groups(q_needle, [0, 1, 128, 200, 500])
    assert float(sparse_out.mean().item()) > 4.5, f"Sparse QSA far needle recall degraded: {float(sparse_out.mean().item()):.3f}"


def test_align_block_rope_to_anchor_and_zero_block_continuity() -> None:
    """F-05: Anchor alignment recovers exact pre-RoPE key across 4 consecutive rotary offsets."""
    g = torch.Generator().manual_seed(71)
    rope_dim, head_dim = 64, 256
    theta = 10_000_000.0
    base_key = F.normalize(torch.randn((2, 1, 2, head_dim), generator=g), dim=-1) * 6.0
    # Synthesize post-RoPE block where identical content sits at consecutive positions 0, 1, 2, 3.
    half = rope_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / float(rope_dim)))
    offsets = torch.arange(4, dtype=torch.float32)
    angles = offsets.unsqueeze(1) * inv_freq.unsqueeze(0)
    cos_a = torch.cos(angles).view(1, 4, 1, half)
    sin_a = torch.sin(angles).view(1, 4, 1, half)
    post_rope = base_key.expand(2, 4, 2, head_dim).clone()
    x1, x2 = post_rope[..., :half].clone(), post_rope[..., half:rope_dim].clone()
    post_rope[..., :half] = x1 * cos_a - x2 * sin_a
    post_rope[..., half:rope_dim] = x2 * cos_a + x1 * sin_a

    # Without alignment, high-freq rotary lanes cancel (~0.47x); alignment restores 100% coherence!
    aligned = align_block_rope_to_anchor(post_rope, rope_dim=rope_dim, theta=theta)
    assert torch.allclose(aligned, base_key.expand_as(aligned), atol=1e-5)

    # All-zero block stays exact zero; near-zero destructive cancellation stays continuous (no cliff).
    w = LayerDiagonalPhotonWeights.zero_shot(kv_heads=2, block_size=4, head_dim=head_dim)
    zeros = torch.zeros((1, 4, 2, head_dim))
    zk, zv = compress_kv_blocks_diagonal(zeros, zeros, w)
    assert torch.equal(zk, torch.zeros((1, 2, head_dim)))
    assert torch.equal(zv, torch.zeros((1, 2, head_dim)))


def test_photon_sidecar_safetensors_validation(tmp_path: Path) -> None:
    good_path = tmp_path / "photon_sidecar.safetensors"
    tensors = {}
    for lid in (115, 119, 123, 127):
        w = LayerDiagonalPhotonWeights.zero_shot(kv_heads=2, block_size=4, head_dim=256)
        tensors[f"layers.{lid}.w_k"] = w.w_k
        tensors[f"layers.{lid}.w_v"] = w.w_v
        tensors[f"layers.{lid}.k_gamma"] = w.k_gamma
        tensors[f"layers.{lid}.coarse_bias"] = w.coarse_bias
    save_file(tensors, str(good_path))

    loaded = PhotonSidecar.load(good_path, expected_kv_heads=2, expected_head_dim=256, expected_block_size=4)
    assert tuple(sorted(loaded.layers)) == (115, 119, 123, 127)
    assert len(loaded.sha256) == 32
    assert loaded.total_weight_bytes > 0

    # F-05: TP2 sharding slices kv_heads 2 -> 1 per rank cleanly for dual-4090D execution.
    r0 = loaded.shard(0, 2)
    r1 = loaded.shard(1, 2)
    assert r0.kv_heads == 1 and r1.kv_heads == 1
    assert r0.sha256 == loaded.sha256
    assert tuple(r0.layers[115].w_k.shape) == (1, 4, 256)
    assert tuple(r1.layers[115].w_k.shape) == (1, 4, 256)
    k_tp2 = torch.randn((4, 4, 1, 256))
    v_tp2 = torch.randn((4, 4, 1, 256))
    kc, vc = compress_kv_blocks_diagonal(k_tp2, v_tp2, r0.layers[115])
    assert tuple(kc.shape) == (4, 1, 256) and tuple(vc.shape) == (4, 1, 256)

    # Reject all-zero per-head sidecar slices (fail-closed, F-05).
    zero_head_path = tmp_path / "zero_head.safetensors"
    zh_tensors = dict(tensors)
    zh_tensors["layers.115.w_k"] = tensors["layers.115.w_k"].clone()
    zh_tensors["layers.115.w_k"][1].zero_()
    save_file(zh_tensors, str(zero_head_path))
    with pytest.raises(ValueError, match="near-zero head slice"):
        PhotonSidecar.load(zero_head_path)

    # Reject negative k_gamma (fail-closed).
    bad_path = tmp_path / "bad_gamma.safetensors"
    bad_tensors = dict(tensors)
    bad_tensors["layers.115.k_gamma"] = torch.tensor([-0.5, 1.0], dtype=torch.float32)
    save_file(bad_tensors, str(bad_path))
    with pytest.raises(ValueError, match="non-negative"):
        PhotonSidecar.load(bad_path)

    # Reject NaN weights (fail-closed).
    nan_path = tmp_path / "nan.safetensors"
    nan_tensors = dict(tensors)
    nan_tensors["layers.119.w_k"] = tensors["layers.119.w_k"].clone()
    nan_tensors["layers.119.w_k"][0, 0, 0] = float("nan")
    save_file(nan_tensors, str(nan_path))
    with pytest.raises(ValueError, match="non-finite"):
        PhotonSidecar.load(nan_path)


# ---------------------------------------------------------------------------
# 3. Guarded Vision-Protected Salience Prefill & Draft-vs-Final Disambiguation
# ---------------------------------------------------------------------------


def test_prefill_compactor_short_prompt_is_zero_ulp_bypass() -> None:
    compactor = GuardedSaliencePrefillCompactor(min_compress_len=16384, guard_head=4096, guard_tail=4096)
    h = torch.randn((4096, 64), dtype=torch.bfloat16)
    plan = compactor.plan(h)
    assert plan.is_bypassed is True
    assert plan.compacted_tokens == 4096
    c_in = compactor.compact(h, plan)
    assert c_in is h
    c_out = c_in + 0.5
    scattered = compactor.scatter_residual(h, c_in, c_out, plan)
    assert torch.equal(scattered, c_out)


def test_prefill_compactor_hard_protects_all_vision_tokens_and_guards() -> None:
    g = torch.Generator().manual_seed(404)
    t_len = 24576
    h = torch.randn((t_len, 64), generator=g, dtype=torch.bfloat16)
    # Scatter 512 Vision image tokens across the compressible middle span.
    vis_mask = torch.zeros((t_len,), dtype=torch.bool)
    vis_indices = torch.linspace(4500, 20000, steps=512).long()
    vis_mask[vis_indices] = True

    compactor = GuardedSaliencePrefillCompactor(
        min_compress_len=16384, guard_head=4096, guard_tail=4096, chunk_size=4, salience_keep_ratio=0.25
    )
    plan = compactor.plan(h, vision_token_mask=vis_mask)
    assert plan.is_bypassed is False
    assert plan.vision_protected_count == 512

    # Every prefix guard, tail guard, and vision token must be pinned with chunk size == 1.
    assert bool(plan.pinned_mask[:4096].all())
    assert bool(plan.pinned_mask[-4096:].all())
    assert bool(plan.pinned_mask[vis_mask].all())
    vis_chunks = plan.token_to_chunk[vis_mask]
    assert bool((plan.chunk_sizes[vis_chunks] == 1).all())

    # Simulate an arbitrary upper-layer residual block f(x) = x + delta(x) and verify 0-ULP on Vision/Guards.
    c_in = compactor.compact(h, plan)
    assert torch.equal(c_in[vis_chunks], h[vis_mask])
    c_out = (c_in.float() * 1.125 + 0.25).to(torch.bfloat16)
    reconstructed = compactor.scatter_residual(h, c_in, c_out, plan)
    assert torch.equal(reconstructed[vis_mask], c_out[vis_chunks])
    assert torch.equal(reconstructed[:4096], c_out[plan.token_to_chunk[:4096]])
    assert torch.equal(reconstructed[-4096:], c_out[plan.token_to_chunk[-4096:]])


def test_prefill_compactor_preserves_draft_vs_final_fact_disambiguation_and_saves_flops() -> None:
    """Explicit anti-regression test against @Naritaasah1's draft-vs-final fact blur failure."""
    g = torch.Generator().manual_seed(9001)
    t_len = 24576
    # Smooth, redundant long background document (low adjacent cosine novelty).
    base_dir = F.normalize(torch.randn((1, 128), generator=g), dim=-1)
    h = (base_dir.expand(t_len, 128) + torch.randn((t_len, 128), generator=g) * 0.03).to(torch.bfloat16)

    # Plant two sharp semantic updates inside the compressible middle:
    #   - Pos 8500: "DRAFT shipment cargo: jewelry"
    #   - Pos 15500: "FINAL shipment cargo: medical supplies"
    draft_vec = F.normalize(torch.randn((128,), generator=g), dim=-1) * 4.0
    final_vec = F.normalize(torch.randn((128,), generator=g), dim=-1) * 4.0
    h[8500] = draft_vec.to(torch.bfloat16)
    h[15500] = final_vec.to(torch.bfloat16)

    compactor = GuardedSaliencePrefillCompactor(
        min_compress_len=16384, guard_head=2048, guard_tail=2048, chunk_size=4, salience_keep_ratio=0.20
    )
    plan = compactor.plan(h)
    assert plan.is_bypassed is False

    # BOTH draft and final update positions MUST be pinned 1:1 (never blurred together!).
    assert bool(plan.pinned_mask[8500].item()) is True
    assert bool(plan.pinned_mask[15500].item()) is True
    assert int(plan.chunk_sizes[plan.token_to_chunk[8500]].item()) == 1
    assert int(plan.chunk_sizes[plan.token_to_chunk[15500]].item()) == 1

    # Confirm real token compaction + T=3 looped prefill FLOP reduction on 24K prompt.
    assert plan.token_reduction_fraction > 0.35
    flop_ratio_t3 = estimate_looped_prefill_flop_ratio(plan, num_layers=40, core_layers=16, loop_passes=3)
    assert flop_ratio_t3 < 0.90, f"Expected >10% T=3 FLOP reduction at 24K (MoE/MLP sublayers), got ratio={flop_ratio_t3:.3f}"


def test_prefill_compactor_chunked_helios_slices_and_causal_window_novelty() -> None:
    """F-02 & F-07 regression: chunked 4096/1024 Helios slices activate compaction & avoid post-entity waste."""
    g = torch.Generator().manual_seed(777)
    total_prompt = 65536
    compactor = GuardedSaliencePrefillCompactor(
        min_compress_len=16384, guard_head=4096, guard_tail=4096, chunk_size=4, salience_keep_ratio=0.10
    )

    # Chunk 0 [0..4096): entirely inside global guard_head -> exact 0-ULP bypass!
    h_head = torch.randn((4096, 64), generator=g, dtype=torch.bfloat16)
    p_head = compactor.plan(h_head, chunk_start_pos=0, total_prompt_tokens=total_prompt)
    assert p_head.is_bypassed is True

    # Middle 1024-token P2-2 chunk [20480..21504): MUST compact instead of bypassing (F-02)!
    base_dir = F.normalize(torch.randn((1, 64), generator=g), dim=-1)
    h_mid = (base_dir.expand(1024, 64) + torch.randn((1024, 64), generator=g) * 0.02).to(torch.bfloat16)
    # Plant a single-token orthogonal entity at local index 300; token 301 returns to boilerplate.
    entity_dir = F.normalize(torch.randn((64,), generator=g) - base_dir.squeeze(0), dim=-1)
    entity_dir = F.normalize(entity_dir - (entity_dir @ base_dir.squeeze(0)) * base_dir.squeeze(0), dim=-1)
    h_mid[300] = (entity_dir * 2.0).to(torch.bfloat16)

    sal = compactor.compute_salience(h_mid)
    # F-07: Entity token 300 must score MUCH higher than post-entity boilerplate token 301!
    assert float(sal[300].item()) > float(sal[301].item()) + 0.5

    p_mid = compactor.plan(h_mid, chunk_start_pos=20480, total_prompt_tokens=total_prompt)
    assert p_mid.is_bypassed is False
    assert p_mid.token_reduction_fraction > 0.50
    assert bool(p_mid.pinned_mask[300].item()) is True

    # Tail chunk [61440..65536): entirely inside global guard_tail -> exact 0-ULP bypass!
    h_tail = torch.randn((4096, 64), generator=g, dtype=torch.bfloat16)
    p_tail = compactor.plan(h_tail, chunk_start_pos=61440, total_prompt_tokens=total_prompt)
    assert p_tail.is_bypassed is True


# ---------------------------------------------------------------------------
# 4. Qwen4-35B-A3B Recipe, PhotonParameters, Variant Emission & Helios Byte Parity
# ---------------------------------------------------------------------------


def test_photon_parameters_validation_and_exact_helios_byte_parity(tmp_path: Path) -> None:
    dummy_loop = tmp_path / "loop.safetensors"
    dummy_loop.write_bytes(b"placeholder")

    def _ctx(params: Qwen38Parameters, ws: int = 2) -> ParameterContext:
        return ParameterContext(
            recipe=QWEN4_35B_RECIPE,
            checkpoint=QWEN4_35B_RECIPE.checkpoints[0],
            world_size=ws,
            gpus=(),
            root=params,
        )

    # Off mode rejects non-default PHOTON tuning knobs.
    bad_off = Qwen38Parameters(photon=PhotonParameters(mode="off", bvh_budget=128))
    with pytest.raises(UsageError, match="require --photon-mode != off"):
        bad_off.photon.validate(_ctx(bad_off))

    # hybrid-kv without --loop-sidecar fails closed (T=1 anchor QSA layers stay exact).
    bad_hkv = Qwen38Parameters(photon=PhotonParameters(mode="hybrid-kv"))
    with pytest.raises(UsageError, match="requires --loop-sidecar"):
        bad_hkv.photon.validate(_ctx(bad_hkv))

    # hybrid-kv + T=1,2 with preserve_t1_exact=True fails closed cleanly (0 intermediate passes).
    bad_t2 = Qwen38Parameters(
        loop=LoopParameters(sidecar=str(dummy_loop), depths="1,2"),
        photon=PhotonParameters(mode="hybrid-kv", preserve_t1_exact=True),
    )
    with pytest.raises(UsageError, match="max loop depth >= 3"):
        bad_t2.photon.validate(_ctx(bad_t2))

    # F-06: full + T=1,2 with preserve_t1_exact=True also fails closed, and --no-photon-preserve-t1-exact requires --loop-sidecar.
    bad_full_t2 = Qwen38Parameters(
        loop=LoopParameters(sidecar=str(dummy_loop), depths="1,2"),
        photon=PhotonParameters(mode="full", preserve_t1_exact=True),
    )
    with pytest.raises(UsageError, match="max loop depth >= 3"):
        bad_full_t2.photon.validate(_ctx(bad_full_t2))

    bad_no_preserve = Qwen38Parameters(
        photon=PhotonParameters(mode="full", preserve_t1_exact=False),
    )
    with pytest.raises(UsageError, match="requires --loop-sidecar"):
        bad_no_preserve.photon.validate(_ctx(bad_no_preserve))

    # T=1 full mode without loop sidecar truthfully reports exact-KV in status_parts.
    t1_full = Qwen38Parameters(photon=PhotonParameters(mode="full"))
    t1_full.photon.validate(_ctx(t1_full))
    assert t1_full.photon.status_parts(_ctx(t1_full)) == ["PHOTON=full (BVH@256, exact-KV)"]

    # Valid unified T=1,3 + full PHOTON (preserve_t1_exact=True -> 14 exact + 4 compressed p1 layers).
    base_tp2 = QWEN4_35B_RECIPE.speculative_methods["dflash2"].ranks[2]
    assert base_tp2.page_bytes == 10 * 36_864

    p_unified = Qwen38Parameters(
        loop=LoopParameters(sidecar=str(dummy_loop), depths="1,3"),
        photon=PhotonParameters(mode="full", kv_ratio=4, preserve_t1_exact=True),
    )
    p_unified.photon.validate(_ctx(p_unified))
    c_loop = p_unified.loop.adjust_rank_costs(base_tp2, _ctx(p_unified))
    assert c_loop.page_bytes == 18 * 36_864
    c_photon_u = p_unified.photon.adjust_rank_costs(c_loop, _ctx(p_unified))
    # F-03: Byte-exact parity with Helios Rust `PhotonPageBudget::effective_page_bytes`
    # (compresses ONLY 32,768 B FP8 main_k+main_v, NEVER 4,096 B compressed_k_cache; 780 B BF16 BVH; +2.5 MiB ring).
    expected_u = 18 * 36_864 + 18 * 780 - (4 * 32_768 * 3) // 4
    assert c_photon_u.page_bytes == expected_u
    assert c_photon_u.state_row_bytes == c_loop.state_row_bytes + 4 * 1280 * 512

    # Dedicated / Elastic VMM far_page_tables T=3 pool (preserve_t1_exact=False -> 10 exact + 8 compressed -> 1.38x honest!).
    p_ded = Qwen38Parameters(
        loop=LoopParameters(sidecar=str(dummy_loop), depths="1,3"),
        photon=PhotonParameters(mode="full", kv_ratio=4, preserve_t1_exact=False),
    )
    p_ded.photon.validate(_ctx(p_ded))
    c_photon_d = p_ded.photon.adjust_rank_costs(c_loop, _ctx(p_ded))
    expected_d = 18 * 36_864 + 18 * 780 - (8 * 32_768 * 3) // 4
    assert c_photon_d.page_bytes == expected_d
    assert c_photon_d.state_row_bytes == c_loop.state_row_bytes + 8 * 1280 * 512
    assert (c_loop.page_bytes / c_photon_d.page_bytes) > 1.375

    # Wave 4 HX6/HX8 + SM89 dual-4090D + DFlash2 + Loop4-HC + PHOTON full validation (Vision always on).
    base_ckpt = QWEN4_35B_RECIPE.checkpoints[0]
    hx6_ckpt = Qwen38Checkpoint(
        **{f.name: getattr(base_ckpt, f.name) for f in fields(Checkpoint)},
        is_hexint=True,
    )
    gpu0 = planning.Gpu(0, "RTX 4090 D", "GPU-0", 48 << 30, 47 << 30, (8, 9))
    gpu1 = planning.Gpu(1, "RTX 4090 D", "GPU-1", 48 << 30, 47 << 30, (8, 9))
    hx6_params = replace(
        QWEN4_35B_RECIPE.parameters,
        speculation=replace(QWEN4_35B_RECIPE.parameters.speculation, method="dflash2"),
        loop=LoopParameters(sidecar=str(dummy_loop), depths="1,3"),
        photon=PhotonParameters(mode="full", kv_ratio=4, preserve_t1_exact=True),
    )
    hx6_ctx = ParameterContext(
        recipe=QWEN4_35B_RECIPE,
        checkpoint=hx6_ckpt,
        world_size=2,
        gpus=(gpu0, gpu1),
        root=hx6_params,
    )
    hx6_params.validate(hx6_ctx)
    assert hx6_params.vision is not None and hx6_params.vision.language_model_only is False


def test_checkpoint_encoding_supports_tp2_and_photon_4to1_fp8_pages() -> None:
    """F-13 hardened: Selene FP8_PAGE_512 (32 KiB block) matches 32 KiB-aligned planes while TP2/4:1 sub-32 KiB planes pass codec_layout as BYTES."""
    from ignition.components.state import StateLayout
    from ignition.preparation import contract as c
    from ignition.preparation import runtime_core_pb2 as wire

    # 32 KiB-aligned FP8 KV planes (TP1 (64,2,256) and 32 KiB super-page (128,1,256)) select FP8_PAGE_512.
    for shape in ((64, 2, 256), (128, 1, 256)):
        assert checkpoint_encoding("cache.p1.15.main_k_cache", "torch.float8_e4m3fn", shape) == c.CodecEncoding.FP8_PAGE_512
        assert checkpoint_encoding("cache.p1.15.main_v_cache", "torch.float8_e4m3fn", shape) == c.CodecEncoding.FP8_PAGE_512

    # Sub-32 KiB FP8 KV planes (TP2 (64,1,256)=16 KiB, 4:1 far (16,1,256)=4 KiB, (16,2,256)=8 KiB)
    # cannot divide FP8_PAGE_512.block_bytes (32,768 B) and must fall back cleanly to BYTES so
    # ignition.codec_layout / Selene Plan::new never fail at export or restore time.
    for shape in ((64, 1, 256), (16, 1, 256), (16, 2, 256)):
        assert checkpoint_encoding("cache.p1.15.main_k_cache", "torch.float8_e4m3fn", shape) == c.CodecEncoding.BYTES
        assert checkpoint_encoding("cache.p1.15.main_v_cache", "torch.float8_e4m3fn", shape) == c.CodecEncoding.BYTES

    # Non-FP8 or compressed_k_cache (BF16) stays on default field encoding (BFLOAT16).
    assert checkpoint_encoding("cache.p1.15.compressed_k_cache", "torch.bfloat16", (16, 128)) == c.CodecEncoding.BFLOAT16

    # End-to-end codec_layout validation across TP1, TP2, and 4:1 PHOTON far shapes.
    layout = StateLayout.from_specs([
        ("gdn.0.recurrent", (24, 128, 128), torch.float32),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pool = SimpleNamespace(layout=layout)
    for shape, expected_enc in (
        ((64, 2, 256), c.CodecEncoding.FP8_PAGE_512),
        ((64, 1, 256), c.CodecEncoding.BYTES),
        ((16, 1, 256), c.CodecEncoding.BYTES),
        ((16, 2, 256), c.CodecEncoding.BYTES),
    ):
        buffers: dict[str, torch.Tensor] = {}
        regions = [
            c.history_region(buffers, "cache.p1.15.main_k_cache", torch.zeros((2, *shape), dtype=torch.float8_e4m3fn), wire.PAGED_KEY_VALUE),
            c.history_region(buffers, "cache.p1.15.main_v_cache", torch.zeros((2, *shape), dtype=torch.float8_e4m3fn), wire.PAGED_KEY_VALUE),
            c.history_region(buffers, "cache.p1.15.compressed_k_cache", torch.zeros((2, 16, 128), dtype=torch.bfloat16), wire.PAGED_KEY_VALUE),
        ]
        codec = c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding)
        assert codec is not None
        by_buf = {field["buffer"]: field["encoding"] for field in codec["fields"] if field["buffer"] != "state_pool"}
        assert by_buf["cache.p1.15.main_k_cache"] == int(expected_enc)
        assert by_buf["cache.p1.15.main_v_cache"] == int(expected_enc)
        assert by_buf["cache.p1.15.compressed_k_cache"] == int(c.CodecEncoding.BFLOAT16)


def test_build_photon_model_variants_preserves_zero_ulp_stock_and_emits_eight_unified_models() -> None:
    base_4 = build_loop_model_variants(
        "Qwen4-35B-A3B",
        (1, 3),
        loop_cd_enabled=True,
        loop_cd_variants=False,
        steering_enabled=True,
    )
    assert [v["model_name"] for v in base_4] == [
        "Qwen4-35B-A3B",
        "Qwen4-35B-A3B-Looped",
        "Qwen4-35B-A3B-WARMIND",
        "Qwen4-35B-A3B-WARMIND-Looped",
    ]

    all_8 = build_photon_model_variants(base_4, photon_mode=PhotonMode.FULL, photon_sidecar_bytes=4_194_304)
    names = [v["model_name"] for v in all_8]
    assert names == [
        "Qwen4-35B-A3B",
        "Qwen4-35B-A3B-Photon",
        "Qwen4-35B-A3B-Looped",
        "Qwen4-35B-A3B-Looped-Photon",
        "Qwen4-35B-A3B-WARMIND",
        "Qwen4-35B-A3B-WARMIND-Photon",
        "Qwen4-35B-A3B-WARMIND-Looped",
        "Qwen4-35B-A3B-WARMIND-Looped-Photon",
    ]
    for v in all_8:
        mode = v["default_core_parameters"][PHOTON_PARAMETER]
        if v["model_name"].endswith("-Photon"):
            # F-06: T=1 -Photon variants truthfully bind INDEX (1.0) because all 10 QSA layers stay 1:1 exact;
            # Looped T=3 -Photon variants bind FULL (3.0).
            if v["graph_variant"] == "":
                assert mode == float(PhotonMode.INDEX)
            else:
                assert mode == float(PhotonMode.FULL)
        else:
            assert mode == float(PhotonMode.OFF)


def test_bind_photon_contract_and_gather_padded_rows_safe() -> None:
    inputs = {"prefill": {}, "decode": {}, "vision": {}}
    params = bind_photon_contract(inputs, enabled=True, max_mode=PhotonMode.FULL)
    assert len(params) == 1
    assert params[0]["name"] == PHOTON_PARAMETER
    assert PHOTON_BUFFER in inputs["prefill"]
    assert PHOTON_BUFFER in inputs["decode"]
    assert PHOTON_BUFFER not in inputs["vision"]

    # Padded rows (-1) and out-of-range rows must safely return 0.0 (no OOB like D-01!).
    modes = torch.tensor([0.0, 3.0], dtype=torch.float32)
    req_rows = torch.tensor([0, 1, -1, 99], dtype=torch.int32)
    gathered = gather_token_photon_mode(modes, req_rows)
    assert torch.equal(gathered, torch.tensor([0.0, 3.0, 0.0, 0.0], dtype=torch.float32))
