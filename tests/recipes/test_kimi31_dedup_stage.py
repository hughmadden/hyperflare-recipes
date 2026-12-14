# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU equivalence tests for incremental cross-slice KV record deduplication."""

from types import SimpleNamespace

import pytest
import torch

try:
    from b12x.comm.peer_record_gather import (
        DedupSliceState,
        build_published_layout,
        deduplicate_slice_tokens_reference,
    )
    _DEDUP_AVAILABLE = True
except ImportError:
    DedupSliceState = None
    build_published_layout = None
    deduplicate_slice_tokens_reference = None
    _DEDUP_AVAILABLE = False

from hyperflare_recipes.recipes.kimi31 import attention as kimi31_attention


def _reference_records(kv_tokens: torch.Tensor, tokens: torch.Tensor, pages: torch.Tensor, counts: torch.Tensor, slab: torch.Tensor):
    """Gather records per query row via remapped slab slots and compare against direct lookup."""
    rows, topk = tokens.shape
    mask = (torch.arange(topk, dtype=torch.int32)[None, :] < counts[:, None]) & (tokens >= 0)
    valid_tokens = tokens[mask].to(torch.long)
    valid_slots = pages[mask].to(torch.long)
    assert torch.equal(slab[valid_slots], kv_tokens[valid_tokens])


@pytest.mark.skipif(not _DEDUP_AVAILABLE, reason="posted FlashInfer dedup API unavailable")
def test_dedup_prefix_mode_keeps_logical_ids_up_to_capacity():
    state = DedupSliceState(capacity=327_680, world=8, max_tokens=400_000)
    tokens = torch.arange(128 * 2048, dtype=torch.int32).remainder(100_000).view(128, 2048)
    counts = torch.full((128,), 2048, dtype=torch.int32)
    out = deduplicate_slice_tokens_reference(state, tokens, counts, end=327_680, first=True)
    assert out.prefix_mode is True
    assert out.new_unique_tokens.numel() == 0
    assert torch.equal(out.remapped_pages, tokens.clamp_min(0))


@pytest.mark.skipif(not _DEDUP_AVAILABLE, reason="posted FlashInfer dedup API unavailable")
def test_dedup_eliminates_327k_cliff_across_16_slices_and_preserves_kv_records():
    torch.manual_seed(7)
    end = 340_000
    capacity = 327_680
    world = 8
    kv_tokens = torch.randint(-120, 120, (end, 16), dtype=torch.int8)
    state = DedupSliceState(capacity=capacity, world=world, max_tokens=end + 1024)
    slab = torch.empty((capacity, 16), dtype=torch.int8)

    # Simulate 16 slices of 128 rows attending mostly to a sliding window + shared sinks (~90K unique total < 327K)
    total_copied = 0
    for s in range(16):
        tokens = torch.full((128, 2048), -1, dtype=torch.int32)
        counts = torch.full((128,), 2048, dtype=torch.int32)
        base = 260_000 + s * 4096
        for r in range(128):
            # 256 shared sink tokens + 1792 nearby window tokens
            tokens[r, :256] = torch.arange(256, dtype=torch.int32)
            tokens[r, 256:] = (base + torch.arange(1792, dtype=torch.int32) + (r * 31) % 8192) % end
        if s == 15:
            counts[120:] = 0  # trailing inactive rows

        res = deduplicate_slice_tokens_reference(state, tokens, counts, end=end, first=(s == 0))
        assert res.prefix_mode is False
        assert not res.did_reset
        # Owner bucket invariant: tokens sorted/grouped by owner = tok % world
        if res.new_unique_tokens.numel():
            owners = res.new_unique_tokens % world
            assert (owners[1:] >= owners[:-1]).all()
            assert res.owner_offsets[-1].item() == res.new_unique_tokens.numel()
            for p in range(world):
                s0, s1 = int(res.owner_offsets[p].item()), int(res.owner_offsets[p + 1].item())
                assert (owners[s0:s1] == p).all()
            slab[res.new_base : res.new_base + res.new_unique_tokens.numel()] = kv_tokens[res.new_unique_tokens]
        total_copied += res.new_unique_tokens.numel()
        _reference_records(kv_tokens, tokens, res.remapped_pages, counts, slab)

    # Without dedup: 16 * 128 * 2048 = 4,194,304 records copied. With dedup: << 150,000!
    assert total_copied < 150_000
    assert total_copied == state.cursor


@pytest.mark.skipif(not _DEDUP_AVAILABLE, reason="posted FlashInfer dedup API unavailable")
def test_dedup_handles_capacity_overflow_with_automatic_epoch_reset():
    # Small capacity forces epoch reset on slice 2 while keeping per-slice <= capacity exact.
    capacity = 4096
    end = 10_000
    world = 8
    kv_tokens = torch.arange(end * 4, dtype=torch.int32).view(end, 4)
    state = DedupSliceState(capacity=capacity, world=world, max_tokens=end)
    slab = torch.empty((capacity, 4), dtype=torch.int32)

    slices = [
        torch.arange(0, 2500, dtype=torch.int32).view(5, 500),
        torch.arange(2000, 4500, dtype=torch.int32).view(5, 500),  # fits with dedup (3500 total <= 4096... wait 4500 > 4096 -> triggers reset!)
        torch.arange(6000, 8500, dtype=torch.int32).view(5, 500),
    ]
    resets = []
    for idx, tok in enumerate(slices):
        counts = torch.full((5,), 500, dtype=torch.int32)
        res = deduplicate_slice_tokens_reference(state, tok, counts, end=end, first=(idx == 0))
        resets.append(res.did_reset)
        slab[res.new_base : res.new_base + res.new_unique_tokens.numel()] = kv_tokens[res.new_unique_tokens]
        _reference_records(kv_tokens, tok, res.remapped_pages, counts, slab)

    assert resets == [False, True, True] or resets == [False, True, False]
    assert state.epoch >= 2


@pytest.mark.skipif(not _DEDUP_AVAILABLE, reason="posted FlashInfer dedup API unavailable")
def test_dedup_epoch_reset_on_first_slice_of_next_layer_invalidates_prior_layer():
    capacity = 4096
    end = 6000
    state = DedupSliceState(capacity=capacity, world=4, max_tokens=end)
    tok = torch.arange(1024, dtype=torch.int32).view(4, 256)
    counts = torch.full((4,), 256, dtype=torch.int32)

    layer0 = deduplicate_slice_tokens_reference(state, tok, counts, end=end, first=True)
    layer1 = deduplicate_slice_tokens_reference(state, tok, counts, end=end, first=True)
    assert layer0.new_unique_tokens.numel() == 1024
    assert layer1.new_unique_tokens.numel() == 1024
    assert state.epoch == 2


@pytest.mark.skipif(not _DEDUP_AVAILABLE, reason="posted FlashInfer dedup API unavailable")
def test_posted_dedup_stage_shares_buffers_across_layers_within_vram_budget():
    from b12x.comm.peer_record_gather import build_published_layout
    from hyperflare_recipes.recipes.kimi31.attention import _PostedDedupStage
    from hyperflare_recipes.recipes.kimi31.dcp import RECORD_BYTES, TOPK
    from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers

    shared: dict = {}
    world, page_size, slab_rows, max_rows, max_kv_tokens = 8, 128, 327_680, 128, 1_048_576
    layout = build_published_layout(max_rows, TOPK, world)
    peers = torch.arange(world, dtype=torch.int64)
    cache = torch.empty((1024, page_size, RECORD_BYTES), dtype=torch.uint8)

    layer0 = _PostedDedupStage(
        cache, peer_bases=peers, rank=0, world=world, page_size=page_size,
        slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
        layout=layout, dedup_buffers=SharedBuffers(shared, "cpu", prefix="dsa_dedup."),
        skip_prepare=True,
    )
    layer1 = _PostedDedupStage(
        cache, peer_bases=peers, rank=0, world=world, page_size=page_size,
        slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
        layout=layout, dedup_buffers=SharedBuffers(shared, "cpu", prefix="dsa_dedup."),
        skip_prepare=True,
    )
    for attr in ("cache_map", "winner_pos", "dedup_ctrl", "block_counts", "block_owner_counts", "new_tokens", "declared_pages"):
        assert getattr(layer0, attr) is getattr(layer1, attr)

    tensors = (
        layer0.cache_map,
        layer0.winner_pos,
        layer0.dedup_ctrl,
        layer0.block_counts,
        layer0.block_owner_counts,
        layer0.new_tokens,
        layer0.declared_pages,
    )
    total_dedup_bytes = sum(t.numel() * t.element_size() for t in tensors)
    total_vram_delta = (layout.total_bytes - max_rows * TOPK * 8) + total_dedup_bytes
    assert total_vram_delta < 45 * (1 << 20)


@pytest.mark.skipif(not _DEDUP_AVAILABLE, reason="posted FlashInfer dedup API unavailable")
def test_posted_dedup_stage_survives_arena_release_and_preserves_deps_and_import_fallback(monkeypatch):
    from hyperflare_recipes.recipes.kimi3.examples import ExampleArena
    from hyperflare_recipes.recipes.kimi31.dcp import RECORD_BYTES, TOPK
    from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    world, page_size, slab_rows, max_rows, max_kv_tokens = 8, 128, 327_680, 128, 327_680
    layout = build_published_layout(max_rows, TOPK, world)
    peers = torch.arange(world, dtype=torch.int64)
    cache = torch.empty((1024, page_size, RECORD_BYTES), dtype=torch.uint8)
    arena = ExampleArena(torch.device("cpu"), 64 * (1 << 20), min_bytes=64, namespace_bases={"dsa": (0, 64 * (1 << 20))})
    arena_probe = arena.allocate("dsa", (32,), torch.int64)
    assert arena_probe is not None

    # Even if caller passes a declaration arena SharedBuffers, _PostedDedupStage must stay outside the arena.
    stage = kimi31_attention._PostedDedupStage(
        cache, peer_bases=peers, rank=torch.zeros(1, dtype=torch.int64), world=world,
        page_size=page_size, slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
        layout=layout, dedup_buffers=SharedBuffers({"__arena__": arena}, "cpu", prefix="dsa_dedup."),
        skip_prepare=True,
    )
    arena.release()
    assert arena_probe.untyped_storage().nbytes() == 0
    for attr in ("cache_map", "winner_pos", "dedup_ctrl", "block_counts", "block_owner_counts", "new_tokens", "declared_pages"):
        t = getattr(stage, attr)
        assert t.untyped_storage().nbytes() >= t.numel() * t.element_size()

    # Rank validation rejects out-of-range and mismatched rank tensors before launch.
    with pytest.raises(ValueError, match="rank="):
        kimi31_attention._PostedDedupStage(
            cache, peer_bases=peers, rank=torch.tensor([8], dtype=torch.int64), world=world,
            page_size=page_size, slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
            layout=layout, expected_rank=0, skip_prepare=True,
        )
    with pytest.raises(ValueError, match="disagrees with group rank"):
        kimi31_attention._PostedDedupStage(
            cache, peer_bases=peers, rank=torch.tensor([3], dtype=torch.int64), world=world,
            page_size=page_size, slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
            layout=layout, expected_rank=0, skip_prepare=True,
        )

    # R6: Concrete torch.Tensor subclasses (e.g. torch.nn.Parameter or custom subclasses) must still be validated.
    class _CustomDedupRank(torch.Tensor):
        pass

    for bad_rank, pattern in (
        (torch.nn.Parameter(torch.tensor([8], dtype=torch.int64), requires_grad=False), "rank="),
        (torch.nn.Parameter(torch.tensor([3], dtype=torch.int64), requires_grad=False), "disagrees with group rank"),
        (torch.tensor([9], dtype=torch.int64).as_subclass(_CustomDedupRank), "rank="),
        (torch.tensor([2], dtype=torch.int64).as_subclass(_CustomDedupRank), "disagrees with group rank"),
    ):
        with pytest.raises(ValueError, match=pattern):
            kimi31_attention._PostedDedupStage(
                cache, peer_bases=peers, rank=bad_rank, world=world,
                page_size=page_size, slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
                layout=layout, expected_rank=0,
            )

    # R5: __init__ must NEVER eagerly invoke prepare_posted_kernels during declaration;
    # mock session declares & materializes once per device retaining the module owner.
    from ignition.preparation.tuning import RecordedPreparationSession

    prep_calls = []
    monkeypatch.setattr(kimi31_attention, "prepare_posted_kernels", lambda device: prep_calls.append(device) or {})
    declared = []

    class _MockSession(RecordedPreparationSession):
        def __init__(self):
            pass

        def declare(self, requests, *, coordinator=None):
            declared.extend(requests)

    rec_stage = kimi31_attention._PostedDedupStage(
        cache, peer_bases=peers, rank=torch.zeros(1, dtype=torch.int64), world=world,
        page_size=page_size, slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
        layout=layout, session=_MockSession(), name="layer0.posted_stage0",
    )
    assert prep_calls == []
    assert len(declared) == 1
    assert rec_stage.posted_plan.prepared is None
    fake_mod = object()
    fake_funcs = {k: object() for k in kimi31_attention._DEDUP_STAGE_KERNELS}
    from hyperflare_recipes.components import published_candidates
    monkeypatch.setattr(published_candidates._posted_mod, "_LOADED_MODULES", {1: (fake_mod, fake_funcs)})
    monkeypatch.setattr(kimi31_attention, "prepare_posted_kernels", lambda dev: prep_calls.append(dev) or fake_funcs)
    mat_state = rec_stage.posted_plan._materialize(None, SimpleNamespace(ordinal=1))
    assert prep_calls == [1]
    assert mat_state.module is fake_mod and mat_state.kernels is fake_funcs
    call = declared[0].prepare_call(mat_state)
    call.run()
    assert call.owners == (mat_state,)

    # FakeTensor FX trace with DISTINCT cdep tensor verifies exact custom-op args, mutations, and multi-rank binding.
    prep_calls.clear()
    monkeypatch.setattr(kimi31_attention, "prepare_posted_kernels", lambda device: prep_calls.append(device) or {})
    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        fk_cache = torch.empty((4096, page_size, RECORD_BYTES), dtype=torch.float8_e4m3fn, device=dev)
        fk_cdep = torch.empty((8,), dtype=torch.float32, device=dev)
        fk_peers = torch.zeros(world, dtype=torch.int64, device=dev)
        fk_rank_0 = torch.zeros(1, dtype=torch.int64, device=dev)
        fk_rank_3 = torch.full((1,), 3, dtype=torch.int64, device=dev)
        fk_stage_buf = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=dev)
        dedup_r0 = kimi31_attention._PostedDedupStage(
            fk_cache, peer_bases=fk_peers, rank=fk_rank_0, world=world, page_size=page_size,
            slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
            layout=layout, dedup_buffers=SharedBuffers({}, dev, prefix="dsa_dedup_r0."),
            stage=fk_stage_buf,
        )
        dedup_r3 = kimi31_attention._PostedDedupStage(
            fk_cache, peer_bases=fk_peers, rank=fk_rank_3, world=world, page_size=page_size,
            slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
            layout=layout, dedup_buffers=SharedBuffers({}, dev, prefix="dsa_dedup_r3."),
            stage=fk_stage_buf,
        )
        fk_table = torch.empty((4096,), dtype=torch.int32, device=dev)
        fk_end = torch.empty((1,), dtype=torch.int64, device=dev)
        fk_tokens = torch.empty((64, TOPK), dtype=torch.int32, device=dev)
        fk_counts = torch.empty((64,), dtype=torch.int32, device=dev)
        fk_slab = torch.empty((slab_rows, RECORD_BYTES), dtype=torch.float8_e4m3fn, device=dev)
        pages_view_r0 = dedup_r0.declared_pages[:64]
        pages_view_r3 = dedup_r3.declared_pages[:64]

        def traced_r0(tbl, vend, tok, cnt, slab, pg, cdep):
            return dedup_r0(tbl, vend, tok, cnt, slab, pg, first=True, dependencies=(cdep,))

        def traced_r3(tbl, vend, tok, cnt, slab, pg, cdep):
            return dedup_r3(tbl, vend, tok, cnt, slab, pg, first=True, dependencies=(cdep,))

        gm0 = make_fx(traced_r0)(fk_table, fk_end, fk_tokens, fk_counts, fk_slab, pages_view_r0, fk_cdep)
        gm3 = make_fx(traced_r3)(fk_table, fk_end, fk_tokens, fk_counts, fk_slab, pages_view_r3, fk_cdep)
        nodes0 = [n for n in gm0.graph.nodes if n.op == "call_function" and "posted_dedup_stage" in str(n.target)]
        nodes3 = [n for n in gm3.graph.nodes if n.op == "call_function" and "posted_dedup_stage" in str(n.target)]
        assert len(nodes0) == 1 and len(nodes3) == 1
        n0, n3 = nodes0[0], nodes3[0]
        ph0 = [n for n in gm0.graph.nodes if n.op == "placeholder"]
        assert isinstance(n0.args[15], (list, tuple)) and ph0[6] in n0.args[15]
        mutated = {a.name for a in n0.target._schema.arguments if a.is_write}
        assert {"out_pages", "stage", "cache_map", "winner_pos", "dedup_ctrl"} <= mutated
        r0_attr = getattr(gm0, n0.args[16].target)
        r3_attr = getattr(gm3, n3.args[16].target)
        assert r0_attr is fk_rank_0 and r3_attr is fk_rank_3 and r0_attr is not r3_attr
        assert prep_calls == []

    # Standalone (session=None) binds lazily once per device before first non-symbolic CUDA launch.
    standalone = kimi31_attention._PostedDedupStage(
        cache, peer_bases=peers, rank=torch.zeros(1, dtype=torch.int64), world=world,
        page_size=page_size, slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
        layout=layout, session=None,
    )
    assert prep_calls == []
    fake_cuda = SimpleNamespace(is_cuda=True, is_meta=False, device=torch.device("cuda", 3))
    published_candidates.ensure_posted_kernels_prepared(
        standalone.posted_plan, standalone._standalone_states, fake_cuda,
        required_kernels=kimi31_attention._DEDUP_STAGE_KERNELS,
        prepare_fn=lambda dev: kimi31_attention.prepare_posted_kernels(dev),
    )
    published_candidates.ensure_posted_kernels_prepared(
        standalone.posted_plan, standalone._standalone_states, fake_cuda,
        required_kernels=kimi31_attention._DEDUP_STAGE_KERNELS,
        prepare_fn=lambda dev: kimi31_attention.prepare_posted_kernels(dev),
    )
    assert prep_calls == [3]

    # Guarded import fallback when base FlashInfer omits posted_dedup_stage_records.
    orig_op = kimi31_attention.posted_dedup_stage_records
    monkeypatch.setattr(kimi31_attention, "posted_dedup_stage_records", None)
    with pytest.raises(RuntimeError, match="unavailable"):
        kimi31_attention._PostedDedupStage(
            cache, peer_bases=peers, rank=0, world=world, page_size=page_size,
            slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
            layout=layout, skip_prepare=True,
        )
    monkeypatch.setattr(kimi31_attention, "posted_dedup_stage_records", orig_op)


def test_posted_dedup_import_fallback_works_when_flashinfer_omits_posted_symbol(monkeypatch):
    monkeypatch.setattr(kimi31_attention, "posted_dedup_stage_records", None)
    with pytest.raises(RuntimeError, match="unavailable"):
        kimi31_attention._PostedDedupStage(
            torch.empty((16, 128, 576), dtype=torch.uint8),
            peer_bases=torch.arange(8, dtype=torch.int64),
            rank=0,
            world=8,
            page_size=128,
            slab_rows=1024,
            max_rows=128,
            max_kv_tokens=4096,
            layout=SimpleNamespace(record_stage_chunk_records=1024),
            skip_prepare=True,
        )

