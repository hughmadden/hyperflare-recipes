# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU & contract tests for posted-write published candidate exchange and topology."""

from types import SimpleNamespace

import pytest
import torch

try:
    from b12x.comm.peer_record_gather import (
        PublishedBufferLayout,
        build_published_layout,
        ordered_topk_reference,
        sm89_slow_links_avoided,
        twin_link_schedule,
    )
    _POSTED_AVAILABLE = True
except ImportError:
    PublishedBufferLayout = None
    build_published_layout = None
    ordered_topk_reference = None
    sm89_slow_links_avoided = None
    twin_link_schedule = None
    _POSTED_AVAILABLE = False

from hyperflare_recipes.components.candidate_selection import PreparedCandidateSelection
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


@pytest.mark.skipif(not _POSTED_AVAILABLE, reason="posted FlashInfer API unavailable")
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
    assert storage.zero.shape == (4, 8)
    assert storage.ready.shape == (4, 8)
    if _POSTED_AVAILABLE:
        assert storage.pages.tensor.numel() == storage.layout.total_bytes
        assert storage.layout.record_stage_chunk_records >= 1024
    else:
        assert storage.layout is None
    storage.close()
    assert created[0].closed


def test_published_fallback_without_posted_flashinfer_collects_and_uses_4pack_fence(monkeypatch):
    from hyperflare_recipes.components import published_candidates
    from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers

    monkeypatch.setattr(published_candidates, "build_published_layout", None)
    monkeypatch.setattr(published_candidates, "published_candidate_exchange", None)
    storage, _ = _fake_storage(monkeypatch, rows=128, topk=2048, world=8, rank=0)
    assert storage.layout is None
    assert storage.zero.shape == (4, 8)

    ar_calls = []
    monkeypatch.setattr(
        published_candidates,
        "PreparedAllReduce",
        lambda zero, ready, **kw: ar_calls.append((tuple(zero.shape), tuple(ready.shape))) or SimpleNamespace(plan=object(), handle=1),
    )
    monkeypatch.setattr(published_candidates, "PreparedPeerRecordGather", lambda *a, **k: SimpleNamespace(plan=object(), functional=lambda **kw: None))
    monkeypatch.setattr(published_candidates, "PreparedCandidateRows", lambda *a, **k: SimpleNamespace(functional=lambda: None))
    monkeypatch.setattr(published_candidates, "PreparedOrderedRowTopK", lambda *a, **k: SimpleNamespace(plan=object(), functional=lambda **kw: None))
    mock_gathered = lambda *a, **k: SimpleNamespace(gather=SimpleNamespace(plan=object()), functional=lambda **kw: None)
    mock_gathered.fits = lambda selected, channel: channel
    monkeypatch.setattr(published_candidates, "PreparedGatheredRows", mock_gathered)

    op = PreparedPublishedTopK(
        torch.zeros((64, 2048, 2)), torch.ones(64, dtype=torch.bool), torch.zeros(1, dtype=torch.int64),
        torch.empty((64, 2048), dtype=torch.int32), storage=storage,
        gather_runtime=SimpleNamespace(world_size=8, rank=0),
        reduction_runtime=None, session=None, coordinator=None,
        name="base_fallback", buffers=SharedBuffers({}, "cpu"),
    )
    assert op._use_posted is False
    assert ar_calls == [((4, 8), (4, 8))]


@pytest.mark.skipif(not _POSTED_AVAILABLE, reason="posted FlashInfer API unavailable")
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


@pytest.mark.skipif(not _POSTED_AVAILABLE, reason="posted FlashInfer API unavailable")
def test_ordered_topk_reference_preserves_ties_nans_signed_zero_and_padding():
    world, owner_rows, topk = 4, 5, 8
    # Row 0: inactive -> all -1
    # Row 1: total live <= topk -> input order with -1 tail
    # Row 2: strict cutoff ties -> left-to-right preserved
    # Row 3: alternating -0.0 and +0.0 across peers, 16 candidates (+0.0 strictly beats -0.0 per ordered_row_topk)
    # Row 4: +NaN, -NaN, +inf, -inf, exceptional (id=-1, score=5.0), id=-2 (-NaN ranks below -inf; id=-2 -> -1)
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
    # Only +0.0 entries (8 of 16) win top-8 under ordered_row_topk IEEE sign-magnitude ordering:
    # (p=0,c=0,2), (p=1,c=1,3), (p=2,c=0,2), (p=3,c=1,3) -> [0, 2, 101, 103, 200, 202, 301, 303].
    assert actual[3].tolist() == [0, 2, 101, 103, 200, 202, 301, 303]
    # Row 4: +NaN (77), +inf (11), 5.0 (-1), and first -inf tails (-2 normalized -> -1) beat -NaN (88).
    row4 = actual[4].tolist()
    assert 77 in row4 and 11 in row4 and -1 in row4
    assert 88 not in row4 and -2 not in row4


@pytest.mark.skipif(not _POSTED_AVAILABLE, reason="posted FlashInfer API unavailable")
def test_prepared_published_topk_plans_match_shape_only_and_preserve_legacy_mock(monkeypatch):
    from b12x.preparation.types import _Prepared
    from hyperflare_recipes.components import published_candidates
    from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers
    from ignition.preparation.composition_tuning import plan_identity
    from ignition.preparation.tuning import RecordedPreparationSession

    # R5: __init__ must NEVER compile/load posted CUDA kernels eagerly during declaration.
    prep_calls = []
    monkeypatch.setattr(published_candidates, "prepare_posted_kernels", lambda dev: prep_calls.append(dev) or {})

    storage, _ = _fake_storage(monkeypatch, rows=128, topk=2048, world=8, rank=0)
    storage_r3, _ = _fake_storage(monkeypatch, rows=128, topk=2048, world=8, rank=3)
    world, rows, topk = 8, 128, 2048
    packed_a = torch.zeros((rows, topk, 2), dtype=torch.float32)
    packed_b = torch.zeros((rows, topk, 2), dtype=torch.float32)
    packed_half = torch.zeros((64, topk, 2), dtype=torch.float32)
    active = torch.ones(rows, dtype=torch.bool)
    rank = torch.zeros(1, dtype=torch.int64)
    rank3 = torch.tensor([3], dtype=torch.int64)
    out = torch.empty((rows, topk), dtype=torch.int32)

    declared_reqs = []

    class _FakeRecordedSession(RecordedPreparationSession):
        def __init__(self):
            pass

        def declare(self, requests, *, coordinator=None):
            declared_reqs.extend(requests)

    rec_session = _FakeRecordedSession()
    op_a = PreparedPublishedTopK(
        packed_a, active, rank, out, storage=storage,
        gather_runtime=SimpleNamespace(world_size=world, rank=0),
        reduction_runtime=None, session=rec_session, coordinator=None,
        name="a", buffers=SharedBuffers({}, "cpu"),
    )
    op_b = PreparedPublishedTopK(
        packed_b, active, rank3, out, storage=storage_r3,
        gather_runtime=SimpleNamespace(world_size=world, rank=3),
        reduction_runtime=None, session=rec_session, coordinator=None,
        name="b", buffers=SharedBuffers({}, "cpu"),
    )
    op_half = PreparedPublishedTopK(
        packed_half, active[:64], rank, out[:64], storage=storage,
        gather_runtime=SimpleNamespace(world_size=world, rank=0),
        reduction_runtime=None, session=rec_session, coordinator=None,
        name="half", buffers=SharedBuffers({}, "cpu"),
    )
    assert prep_calls == []
    assert [req.name for req in declared_reqs] == ["a.posted", "b.posted", "half.posted"]
    assert op_a.rank_arg is rank
    assert op_b.rank_arg is rank3
    # Unprepared fixed plans must not expose synthetic prepared metadata before session preparation.
    for op in (op_a, op_b, op_half):
        assert op.posted_plan.prepared is None
        assert op.posted_plan.selection is None
        with pytest.raises(ValueError, match="requires prepared child plans"):
            plan_identity(op.plans()[0][1])
    assert op_a.posted_plan.query == op_b.posted_plan.query
    assert op_a.posted_plan.query != op_half.posted_plan.query

    # Session materialization loads module once per device during preparation and retains actual module owner.
    fake_module = object()
    fake_funcs = {k: object() for k in published_candidates._EXCHANGE_KERNELS}
    fake_modules_map = {0: (fake_module, fake_funcs)}
    monkeypatch.setattr(published_candidates._posted_mod, "_LOADED_MODULES", fake_modules_map)
    monkeypatch.setattr(published_candidates, "prepare_posted_kernels", lambda dev: prep_calls.append(dev) or fake_funcs)
    for req in declared_reqs:
        plan = req.plan
        selection = plan.contract.default_selection(plan.query, None) if hasattr(plan.contract, "default_selection") else None
        if selection is None:
            from b12x.preparation import FrozenMapping, Selection
            cfg = plan.contract.default_config(plan.query, None)
            selection = Selection(
                component_id=plan.component_id,
                query=FrozenMapping(plan.contract.encode_query(plan.query)),
                config=cfg,
                source="fixed",
            )
        state = plan._materialize(selection, SimpleNamespace(ordinal=0))
        assert state.module is fake_module and state.kernels is fake_funcs
        call = req.prepare_call(state)
        call.run()
        assert call.owners == (state,)
        plan._install(
            _Prepared(
                state=state,
                selection=selection,
                programs=frozenset(),
                retained=None,
                owners=call.owners,
                closers=(),
                device=SimpleNamespace(ordinal=0),
            )
        )
    assert prep_calls == [0, 0, 0]
    assert op_a.posted_plan.prepared is not None
    assert plan_identity(op_a.plans()[0][1]) == plan_identity(op_b.plans()[0][1])
    assert plan_identity(op_a.plans()[0][1]) != plan_identity(op_half.plans()[0][1])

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


@pytest.mark.skipif(not _POSTED_AVAILABLE, reason="posted FlashInfer API unavailable")
def test_prepared_published_topk_bounds_fallback_disjoint_functional_and_deps(monkeypatch):
    from hyperflare_recipes.components import published_candidates
    from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    storage, _ = _fake_storage(monkeypatch, rows=128, topk=2048, world=8, rank=0)
    rank = torch.zeros(1, dtype=torch.int64)

    # Concrete rank tensor out-of-range or mismatched against group rank raises cleanly.
    with pytest.raises(ValueError, match="rank="):
        PreparedPublishedTopK(
            torch.zeros((16, 2048, 2)), torch.ones(16, dtype=torch.bool),
            torch.tensor([8], dtype=torch.int64),
            torch.empty((16, 2048), dtype=torch.int32), storage=storage,
            gather_runtime=SimpleNamespace(world_size=8, rank=0),
            reduction_runtime=None, session=None, coordinator=None,
            name="oob_rank_tensor", buffers=SharedBuffers({}, "cpu"),
        )
    with pytest.raises(ValueError, match="disagrees with group rank"):
        PreparedPublishedTopK(
            torch.zeros((16, 2048, 2)), torch.ones(16, dtype=torch.bool),
            torch.tensor([2], dtype=torch.int64),
            torch.empty((16, 2048), dtype=torch.int32), storage=storage,
            gather_runtime=SimpleNamespace(world_size=8, rank=0),
            reduction_runtime=None, session=None, coordinator=None,
            name="mismatch_rank_tensor", buffers=SharedBuffers({}, "cpu"),
        )

    # R6: Concrete torch.Tensor subclasses (e.g. torch.nn.Parameter or custom subclasses) must still be validated.
    class _CustomRank(torch.Tensor):
        pass

    for bad_rank, pattern in (
        (torch.nn.Parameter(torch.tensor([8], dtype=torch.int64), requires_grad=False), "rank="),
        (torch.nn.Parameter(torch.tensor([2], dtype=torch.int64), requires_grad=False), "disagrees with group rank"),
        (torch.tensor([9], dtype=torch.int64).as_subclass(_CustomRank), "rank="),
        (torch.tensor([3], dtype=torch.int64).as_subclass(_CustomRank), "disagrees with group rank"),
    ):
        with pytest.raises(ValueError, match=pattern):
            PreparedPublishedTopK(
                torch.zeros((16, 2048, 2)), torch.ones(16, dtype=torch.bool),
                bad_rank,
                torch.empty((16, 2048), dtype=torch.int32), storage=storage,
                gather_runtime=SimpleNamespace(world_size=8, rank=0),
                reduction_runtime=None, session=None, coordinator=None,
                name="bad_rank_subclass", buffers=SharedBuffers({}, "cpu"),
            )

    # Mismatched world raises cleanly.
    with pytest.raises(ValueError, match="world"):
        PreparedPublishedTopK(
            torch.zeros((16, 2048, 2)), torch.ones(16, dtype=torch.bool), rank,
            torch.empty((16, 2048), dtype=torch.int32), storage=storage,
            gather_runtime=SimpleNamespace(world_size=4, rank=0),
            reduction_runtime=None, session=None, coordinator=None,
            name="bad_world", buffers=SharedBuffers({}, "cpu"),
        )

    # Fallback on layout-backed storage rejects oversized payload that would overwrite signal_offset.
    monkeypatch.setattr(published_candidates, "PreparedAllReduce", lambda *a, **k: SimpleNamespace(plan=object(), handle=1))
    monkeypatch.setattr(published_candidates, "PreparedPeerRecordGather", lambda *a, **k: SimpleNamespace(plan=object(), functional=lambda **kw: None))
    monkeypatch.setattr(published_candidates, "PreparedCandidateRows", lambda *a, **k: SimpleNamespace(functional=lambda: None))
    monkeypatch.setattr(published_candidates, "PreparedOrderedRowTopK", lambda *a, **k: SimpleNamespace(plan=object(), functional=lambda **kw: None))
    mock_gathered = lambda *a, **k: SimpleNamespace(gather=SimpleNamespace(plan=object()), functional=lambda **kw: None)
    mock_gathered.fits = lambda selected, channel: channel
    monkeypatch.setattr(published_candidates, "PreparedGatheredRows", mock_gathered)

    with pytest.raises(ValueError, match="fallback buffer too small"):
        PreparedPublishedTopK(
            torch.zeros((256, 2048, 2)), torch.ones(256, dtype=torch.bool), rank,
            torch.empty((256, 2048), dtype=torch.int32), storage=storage,
            gather_runtime=SimpleNamespace(world_size=8, rank=0),
            reduction_runtime=None, session=None, coordinator=None,
            name="oversized_fb", buffers=SharedBuffers({}, "cpu"),
        )

    # Fallback when base FlashInfer lacks posted API stays strictly within P1 bank 0 (disjoint from signals).
    orig_exchange = published_candidates.published_candidate_exchange
    monkeypatch.setattr(published_candidates, "published_candidate_exchange", None)
    op_fb = PreparedPublishedTopK(
        torch.zeros((64, 2048, 2)), torch.ones(64, dtype=torch.bool), rank,
        torch.empty((64, 2048), dtype=torch.int32), storage=storage,
        gather_runtime=SimpleNamespace(world_size=8, rank=0),
        reduction_runtime=None, session=None, coordinator=None,
        name="base_fi_fb", buffers=SharedBuffers({}, "cpu"),
    )
    assert op_fb._use_posted is False
    assert op_fb.stage.numel() == storage.layout.p1_bank_bytes
    assert op_fb.stage.data_ptr() == storage.pages.tensor.data_ptr() + storage.layout.p1_off0
    assert storage.layout.p1_off0 + op_fb.stage.numel() <= storage.layout.signal_offset
    monkeypatch.setattr(published_candidates, "published_candidate_exchange", orig_exchange)

    # Functional calls return caller-owned non-aliasing tensors while explicit output supports capture,
    # FX tracing preserves dependencies + exact multi-rank tensor binding (R9), and FakeTensor skips prepare_posted_kernels.
    eager_prep_calls = []
    monkeypatch.setattr(published_candidates, "prepare_posted_kernels", lambda device: eager_prep_calls.append(device) or {})
    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        fk_pages = _DummyPages(dev, storage.layout.total_bytes, world=8)
        fk_storage = SimpleNamespace(layout=storage.layout, pages=fk_pages, world=8, rank=0)
        fk_storage_r3 = SimpleNamespace(layout=storage.layout, pages=fk_pages, world=8, rank=3)
        fk_rank_0 = torch.zeros(1, dtype=torch.int64, device=dev)
        fk_rank_3 = torch.full((1,), 3, dtype=torch.int64, device=dev)
        fk_packed_a = torch.empty((16, 2048, 2), dtype=torch.float32, device=dev)
        fk_packed_b = torch.empty((16, 2048, 2), dtype=torch.float32, device=dev)
        fk_active = torch.ones(16, dtype=torch.bool, device=dev)
        fk_out_cap = torch.empty((16, 2048), dtype=torch.int32, device=dev)
        fk_dep = torch.empty((4,), dtype=torch.float32, device=dev)

        op = PreparedPublishedTopK(
            fk_packed_a, fk_active, fk_rank_0, fk_out_cap, storage=fk_storage,
            gather_runtime=SimpleNamespace(world_size=8, rank=0),
            reduction_runtime=None, session=None, coordinator=None,
            name="fk", buffers=SharedBuffers({}, dev),
        )
        op_r3 = PreparedPublishedTopK(
            fk_packed_a, fk_active, fk_rank_3, fk_out_cap, storage=fk_storage_r3,
            gather_runtime=SimpleNamespace(world_size=8, rank=3),
            reduction_runtime=None, session=None, coordinator=None,
            name="fk3", buffers=SharedBuffers({}, dev),
        )
        assert eager_prep_calls == []
        res_a = op(fk_packed_a, fk_active, dependencies=(fk_dep,))
        res_b = op(fk_packed_b, fk_active, dependencies=(fk_dep,))
        assert res_a is not res_b
        assert res_a is not fk_out_cap and res_b is not fk_out_cap
        cap_ret = op(fk_packed_a, fk_active, dependencies=(fk_dep,), output=fk_out_cap)
        assert cap_ret is fk_out_cap

        def traced_r0(p, a, dep):
            return op(p, a, dependencies=(dep,))

        def traced_r3(p, a, dep):
            return op_r3(p, a, dependencies=(dep,))

        gm0 = make_fx(traced_r0)(fk_packed_a, fk_active, fk_dep)
        gm3 = make_fx(traced_r3)(fk_packed_a, fk_active, fk_dep)
        nodes0 = [
            n for n in gm0.graph.nodes
            if n.op == "call_function" and "posted_candidate_exchange" in str(n.target)
        ]
        nodes3 = [
            n for n in gm3.graph.nodes
            if n.op == "call_function" and "posted_candidate_exchange" in str(n.target)
        ]
        assert len(nodes0) == 1 and len(nodes3) == 1
        node0, node3 = nodes0[0], nodes3[0]
        placeholders0 = {n.name: n for n in gm0.graph.nodes if n.op == "placeholder"}
        dep_node = list(placeholders0.values())[2]
        arg_names = [arg.name for arg in node0.target._schema.arguments]
        deps_idx = arg_names.index("dependencies")
        rank_idx = arg_names.index("rank_tensor")
        assert isinstance(node0.args[deps_idx], (list, tuple)) and dep_node in node0.args[deps_idx]
        assert node0.args[arg_names.index("stage")] is not None
        r0_attr = getattr(gm0, node0.args[rank_idx].target)
        r3_attr = getattr(gm3, node3.args[rank_idx].target)
        assert r0_attr is fk_rank_0 and r3_attr is fk_rank_3 and r0_attr is not r3_attr
        mutated = {a.name for a in node0.target._schema.arguments if a.is_write}
        assert {"output", "stage"} <= mutated

        # CandidateSelection.exchange_with_scores reuses persistent _published_output (zero allocation on serving path).
        monkeypatch.setattr(
            published_candidates,
            "published_candidate_exchange",
            lambda packed, active, bases, out, **kw: None,
        )
        fk_indices = torch.zeros((16, 2048), dtype=torch.int32, device=dev)
        fk_scores = torch.zeros((16, 2048), dtype=torch.float32, device=dev)
        fk_pos = torch.arange(16, dtype=torch.int64, device=dev)
        fk_sel_out = torch.empty((16, 2048), dtype=torch.int32, device=dev)
        sel = PreparedCandidateSelection(
            fk_indices, fk_scores, fk_pos, fk_rank_0, fk_sel_out,
            world=8, gather_runtime=SimpleNamespace(world_size=8, rank=0),
            owner_runtime=None, reduction_runtime=None, session=None, coordinator=None,
            name="sel", buffers=SharedBuffers({}, dev), alternatives=("published",),
            published=fk_storage, published_buffers=SharedBuffers({}, dev, prefix="pub."),
        )
        sel.bind("published")
        sel.published.functional()
        sel._release_examples()
        assert sel.output is None and sel.published.output is None
        s_out_a = sel.exchange_with_scores(packed=fk_packed_a, positions=fk_pos, dependencies=(fk_dep,))[0]
        s_out_b = sel.exchange_with_scores(packed=fk_packed_b, positions=fk_pos, dependencies=(fk_dep,))[0]
        assert s_out_a is sel._published_output and s_out_b is sel._published_output
        op.functional()
        assert op.output is None

    # Standalone (session=None) lazy binding materializes once per device on first non-symbolic CUDA call.
    lazy_calls = []
    monkeypatch.setattr(published_candidates, "prepare_posted_kernels", lambda dev: lazy_calls.append(dev) or {})
    standalone_op = PreparedPublishedTopK(
        torch.zeros((16, 2048, 2)), torch.ones(16, dtype=torch.bool),
        torch.zeros(1, dtype=torch.int64),
        torch.empty((16, 2048), dtype=torch.int32), storage=storage,
        gather_runtime=SimpleNamespace(world_size=8, rank=0),
        reduction_runtime=None, session=None, coordinator=None,
        name="standalone", buffers=SharedBuffers({}, "cpu"),
    )
    assert lazy_calls == []
    fake_cuda_ref = SimpleNamespace(is_cuda=True, is_meta=False, device=torch.device("cuda", 2))
    published_candidates.ensure_posted_kernels_prepared(
        standalone_op.posted_plan, standalone_op._standalone_states, fake_cuda_ref,
        required_kernels=published_candidates._EXCHANGE_KERNELS,
    )
    published_candidates.ensure_posted_kernels_prepared(
        standalone_op.posted_plan, standalone_op._standalone_states, fake_cuda_ref,
        required_kernels=published_candidates._EXCHANGE_KERNELS,
    )
    assert lazy_calls == [2]
