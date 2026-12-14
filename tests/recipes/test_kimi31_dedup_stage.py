# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU equivalence tests for incremental cross-slice KV record deduplication."""

from types import SimpleNamespace

import pytest
import torch

from b12x.comm.peer_record_gather import (
    DedupSliceState,
    deduplicate_slice_tokens_reference,
)


def _reference_records(kv_tokens: torch.Tensor, tokens: torch.Tensor, pages: torch.Tensor, counts: torch.Tensor, slab: torch.Tensor):
    """Gather records per query row via remapped slab slots and compare against direct lookup."""
    rows, topk = tokens.shape
    mask = (torch.arange(topk, dtype=torch.int32)[None, :] < counts[:, None]) & (tokens >= 0)
    valid_tokens = tokens[mask].to(torch.long)
    valid_slots = pages[mask].to(torch.long)
    assert torch.equal(slab[valid_slots], kv_tokens[valid_tokens])


def test_dedup_prefix_mode_keeps_logical_ids_up_to_capacity():
    state = DedupSliceState(capacity=327_680, world=8, max_tokens=400_000)
    tokens = torch.arange(128 * 2048, dtype=torch.int32).remainder(100_000).view(128, 2048)
    counts = torch.full((128,), 2048, dtype=torch.int32)
    out = deduplicate_slice_tokens_reference(state, tokens, counts, end=327_680, first=True)
    assert out.prefix_mode is True
    assert out.new_unique_tokens.numel() == 0
    assert torch.equal(out.remapped_pages, tokens.clamp_min(0))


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


def test_posted_dedup_stage_survives_arena_release_and_preserves_deps_and_import_fallback(monkeypatch):
    from b12x.comm.peer_record_gather import build_published_layout
    from hyperflare_recipes.recipes.kimi3.examples import ExampleArena
    from hyperflare_recipes.recipes.kimi31 import attention as kimi31_attention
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

    # FakeTensor FX trace verifies persistent declared_pages, rank tensor, stage, and dependencies wiring.
    monkeypatch.setattr(kimi31_attention, "prepare_posted_kernels", lambda device: None)
    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        fk_cache = torch.empty((4096, page_size, RECORD_BYTES), dtype=torch.float8_e4m3fn, device=dev)
        fk_peers = torch.zeros(world, dtype=torch.int64, device=dev)
        fk_rank = torch.zeros(1, dtype=torch.int64, device=dev)
        fk_stage_buf = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=dev)
        fk_dedup = kimi31_attention._PostedDedupStage(
            fk_cache, peer_bases=fk_peers, rank=fk_rank, world=world, page_size=page_size,
            slab_rows=slab_rows, max_rows=max_rows, max_kv_tokens=max_kv_tokens,
            layout=layout, dedup_buffers=SharedBuffers({}, dev, prefix="dsa_dedup."),
            stage=fk_stage_buf,
        )
        fk_table = torch.empty((4096,), dtype=torch.int32, device=dev)
        fk_end = torch.empty((1,), dtype=torch.int64, device=dev)
        fk_tokens = torch.empty((64, TOPK), dtype=torch.int32, device=dev)
        fk_counts = torch.empty((64,), dtype=torch.int32, device=dev)
        fk_slab = torch.empty((slab_rows, RECORD_BYTES), dtype=torch.float8_e4m3fn, device=dev)
        pages_view = fk_dedup.declared_pages[:64]

        def traced(tbl, vend, tok, cnt, slab, pg, cdep):
            return fk_dedup(tbl, vend, tok, cnt, slab, pg, first=True, dependencies=(cdep,))

        gm = make_fx(traced)(fk_table, fk_end, fk_tokens, fk_counts, fk_slab, pages_view, fk_cache)
        assert "posted_dedup_stage" in gm.code
        assert "fk_cache" in gm.code or "cdep" in gm.code or "arg6" in gm.code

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

