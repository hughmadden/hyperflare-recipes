# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU & contract tests for posted-write published candidate exchange and topology."""

from types import SimpleNamespace

import pytest
import torch

from b12x.comm.peer_record_gather import (
    PublishedBufferLayout,
    build_published_layout,
    ordered_topk_reference,
    sm89_slow_links_avoided,
    twin_link_schedule,
)
from hyperflare_recipes.components.published_candidates import (
    PreparedPublishedTopK,
    PublishedCandidateStorage,
)


class _DummyPages:
    def __init__(self, device, nbytes, world=8):
        self.tensor = torch.zeros(nbytes, dtype=torch.uint8, device=device)
        self.addresses = torch.arange(world, dtype=torch.int64, device=device)
        self.closed = False

    def close(self):
        self.closed = True


def _fake_storage(monkeypatch, rows=128, topk=2048, world=8, rank=0):
    from hyperflare_recipes.components import published_candidates

    created = []

    def fake_shared_pages(group, device, nbytes, *, ipc):
        pages = _DummyPages(device, nbytes, world=group.size())
        created.append(pages)
        return pages

    monkeypatch.setattr(published_candidates, "SharedPages", fake_shared_pages)
    group = SimpleNamespace(rank=lambda: rank, size=lambda: world)
    storage = PublishedCandidateStorage(group, torch.device("cpu"), rows, topk, ipc=object())
    return storage, created


def test_published_layout_disjoint_and_within_vram_budget():
    layout = build_published_layout(max_rows=128, topk=2048, world=8)
    assert isinstance(layout, PublishedBufferLayout)
    # Candidate regions: P1 (2x2 MiB), P2 (2x1 MiB), meta/signals + <=18 MiB record_stage_ipc.
    assert layout.p1_bank_bytes == 128 * 2048 * 8
    assert layout.p2_bank_bytes == 128 * 2048 * 4
    assert layout.total_bytes <= 25 * (1 << 20)
    # Regions must be strictly non-overlapping and 256-byte aligned.
    regions = [
        (layout.p1_offset(0), layout.p1_bank_bytes),
        (layout.p1_offset(1), layout.p1_bank_bytes),
        (layout.p2_offset(0), layout.p2_bank_bytes),
        (layout.p2_offset(1), layout.p2_bank_bytes),
        (layout.p1_meta_offset(0), layout.meta_bank_bytes),
        (layout.p1_meta_offset(1), layout.meta_bank_bytes),
        (layout.p2_len_offset(0), layout.p2_len_bank_bytes),
        (layout.p2_len_offset(1), layout.p2_len_bank_bytes),
        (layout.signal_offset, layout.signal_bytes),
        (layout.record_stage_offset, layout.record_stage_bytes),
    ]
    for start, size in regions:
        assert start % 256 == 0
        assert size > 0
        assert start + size <= layout.total_bytes
    regions.sort()
    for (s0, sz0), (s1, _) in zip(regions, regions[1:], strict=False):
        assert s0 + sz0 <= s1


def test_published_candidate_storage_exposes_layout_and_closes(monkeypatch):
    storage, created = _fake_storage(monkeypatch, rows=128, topk=2048, world=8, rank=3)
    assert len(created) == 1
    assert storage.pages is created[0]
    assert storage.pages.tensor.numel() == storage.layout.total_bytes
    assert storage.layout.record_stage_chunk_records >= 1024
    storage.close()
    assert created[0].closed


def test_sm89_twin_link_schedule_avoids_all_gpu19_and_gpu20_slow_links():
    twin, intra = twin_link_schedule(8)
    assert len(twin) == 8
    # Involution & cross-socket bijection: {0..3} <-> {4..7}.
    for r in range(8):
        t = twin[r]
        assert twin[t] == r
        assert (r // 4) != (t // 4)
        assert sorted([r, *intra[r]]) == list(range((r // 4) * 4, (r // 4) * 4 + 4))
    assert sm89_slow_links_avoided(twin)


def test_ordered_topk_reference_preserves_ties_nans_signed_zero_and_padding():
    world, owner_rows, topk = 4, 5, 8
    # Row 0: inactive -> all -1
    # Row 1: total live <= topk -> input order with -1 tail
    # Row 2: strict cutoff ties -> left-to-right preserved
    # Row 3: -0.0 and +0.0 tie equally
    # Row 4: +NaN, -NaN, +inf, -inf, exceptional (id=-1, score=5.0), id=-2
    packed = torch.full((world, owner_rows, topk, 2), -torch.inf, dtype=torch.float32)
    ids = packed.view(torch.int32)[..., 1]
    ids.fill_(-1)
    active = torch.tensor([False, True, True, True, True], dtype=torch.bool)

    # Row 1: 5 live items across peers
    for p, val in ((0, 3.0), (1, 1.0), (3, 4.0)):
        packed[p, 1, 0, 0] = val
        ids[p, 1, 0] = p * 10 + 1

    # Row 2: 4 scores of 10.0 + 10 tied scores of 2.0 across peers (k=8 keeps all 4 of 10.0 + first 4 of 2.0)
    for p in range(world):
        packed[p, 2, 0, 0] = 10.0
        ids[p, 2, 0] = 100 + p
        for c in range(1, 4):
            packed[p, 2, c, 0] = 2.0
            ids[p, 2, c] = p * 10 + c

    # Row 3: alternating -0.0 and +0.0 across peers, 16 candidates
    for p in range(world):
        for c in range(4):
            packed[p, 3, c, 0] = -0.0 if (c + p) % 2 else 0.0
            ids[p, 3, c] = p * 100 + c

    # Row 4: NaNs + infs + exceptional padding
    packed[2, 4, 0, 0] = float("nan")
    ids[2, 4, 0] = 77
    packed.view(torch.int32)[3, 4, 0, 0] = -0x3EDCBB  # 0xFFC12345 (-qNaN)
    ids[3, 4, 0] = 88
    packed[0, 4, 1, 0] = float("inf")
    ids[0, 4, 1] = 11
    packed[1, 4, 2, 0] = 5.0
    ids[1, 4, 2] = -1  # exceptional padding with finite positive score
    packed[0, 4, 0, 0] = -float("inf")
    ids[0, 4, 0] = -2  # id < -1

    actual = ordered_topk_reference(packed, active, topk=topk)
    assert actual.shape == (owner_rows, topk)
    assert (actual[0] == -1).all()
    assert actual[1].tolist() == [1, 11, 31, -1, -1, -1, -1, -1]
    assert actual[2].tolist() == [100, 1, 2, 3, 101, 11, 102, 103]
    assert actual[3].tolist() == [0, 1, 2, 3, 100, 101, 102, 103]
    # Row 4: both NaNs (77, 88) rank above +inf (11) and exceptional score 5.0 (-1), in input order
    row4 = actual[4].tolist()
    assert 77 in row4 and 88 in row4 and 11 in row4 and -1 in row4


def test_prepared_published_topk_plans_match_shape_only_and_preserve_legacy_mock(monkeypatch):
    from hyperflare_recipes.components import published_candidates
    from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers

    storage, _ = _fake_storage(monkeypatch, rows=128, topk=2048, world=8, rank=0)
    world, rows, topk = 8, 128, 2048
    packed_a = torch.zeros((rows, topk, 2), dtype=torch.float32)
    packed_b = torch.zeros((rows, topk, 2), dtype=torch.float32)
    packed_half = torch.zeros((64, topk, 2), dtype=torch.float32)
    active = torch.ones(rows, dtype=torch.bool)
    rank = torch.zeros(1, dtype=torch.int64)
    out = torch.empty((rows, topk), dtype=torch.int32)
    op_a = PreparedPublishedTopK(
        packed_a, active, rank, out, storage=storage,
        gather_runtime=SimpleNamespace(world_size=world, rank=0),
        reduction_runtime=None, session=None, coordinator=None,
        name="a", buffers=SharedBuffers({}, "cpu"),
    )
    op_b = PreparedPublishedTopK(
        packed_b, active, rank, out, storage=storage,
        gather_runtime=SimpleNamespace(world_size=world, rank=0),
        reduction_runtime=None, session=None, coordinator=None,
        name="b", buffers=SharedBuffers({}, "cpu"),
    )
    op_half = PreparedPublishedTopK(
        packed_half, active[:64], rank, out[:64], storage=storage,
        gather_runtime=SimpleNamespace(world_size=world, rank=0),
        reduction_runtime=None, session=None, coordinator=None,
        name="half", buffers=SharedBuffers({}, "cpu"),
    )
    assert op_a.plans() == op_b.plans()
    assert op_a.plans() != op_half.plans()
    with pytest.raises(RuntimeError, match="requires CUDA"):
        op_a(packed_a, active, dependencies=())

    # Legacy __new__ mock storage (without .layout, e.g. test_candidate_selection_dataflow) keeps fallback wiring.
    legacy = PublishedCandidateStorage.__new__(PublishedCandidateStorage)
    legacy.pages = _DummyPages(torch.device("cpu"), rows * topk * 8, world=world)
    legacy.zero = torch.zeros((1, 8), dtype=torch.bfloat16)
    legacy.ready = torch.zeros_like(legacy.zero)
    legacy.id_gather = None

    monkeypatch.setattr(published_candidates, "PreparedAllReduce", lambda *a, **k: SimpleNamespace(plan=object(), handle=1))
    monkeypatch.setattr(published_candidates, "PreparedPeerRecordGather", lambda *a, **k: SimpleNamespace(plan=object(), functional=lambda **kw: None))
    monkeypatch.setattr(published_candidates, "PreparedCandidateRows", lambda *a, **k: SimpleNamespace(functional=lambda: None))
    monkeypatch.setattr(published_candidates, "PreparedOrderedRowTopK", lambda *a, **k: SimpleNamespace(plan=object(), functional=lambda **kw: None))
    mock_gathered = lambda *a, **k: SimpleNamespace(gather=SimpleNamespace(plan=object()), functional=lambda **kw: None)
    mock_gathered.fits = lambda selected, channel: channel
    monkeypatch.setattr(published_candidates, "PreparedGatheredRows", mock_gathered)

    op_legacy = PreparedPublishedTopK(
        packed_a, active, rank, out, storage=legacy,
        gather_runtime=SimpleNamespace(world_size=world, rank=0),
        reduction_runtime=None, session=None, coordinator=None,
        name="legacy", buffers=SharedBuffers({}, "cpu"),
    )
    assert op_legacy._use_posted is False
    assert tuple(name for name, _ in op_legacy.plans()) == ("publication", "transport", "selection", "replication")
