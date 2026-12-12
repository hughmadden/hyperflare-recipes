# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU identity and geometry checks for serial sparse-attention storage views."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.kimi31 import indexer
from hyperflare_recipes.recipes.kimi31.dcp import ContextShards


def _assert_geometry(actual, expected):
    assert actual.untyped_storage()._cdata == expected.untyped_storage()._cdata
    assert actual.storage_offset() == expected.storage_offset()
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert actual.dtype == expected.dtype
    assert actual._version == expected._version


def test_shared_buffers_retain_equal_prefix_views():
    values = {}
    first = indexer.SharedBuffers(values, "cpu")
    capacity = first.buffer("scores", (128, 8), torch.float32)
    partial = first.buffer("scores", (65, 8), torch.float32)
    second = indexer.SharedBuffers(values, "cpu")
    assert second.buffer("scores", (128, 8), torch.float32) is capacity
    assert second.buffer("scores", (65, 8), torch.float32) is partial
    _assert_geometry(partial, capacity[:65])
    before = capacity._version
    partial.add_(1)
    assert capacity._version == before + 1
    assert second.buffer("scores", (65, 8), torch.float32)._version == capacity._version
    with pytest.raises(ValueError, match="matching non-row"):
        second.buffer("scores", (65, 7), torch.float32)
    with pytest.raises(ValueError, match="matching non-row"):
        second.buffer("scores", (65, 8), torch.int32)


def test_shared_buffers_growth_does_not_reuse_prior_storage_views():
    values = {}
    first = indexer.SharedBuffers(values, "cpu")
    original = first.buffer("scores", (2, 8), torch.float32)
    original.fill_(7)
    second = indexer.SharedBuffers(values, "cpu")
    larger = second.buffer("scores", (4, 8), torch.float32)
    rebound = first.buffer("scores", (2, 8), torch.float32)
    assert rebound is second.buffer("scores", (2, 8), torch.float32)
    assert rebound is not original
    _assert_geometry(rebound, larger[:2])
    assert not rebound.count_nonzero()
    assert (original == 7).all()


def test_equal_selection_stages_reuse_owners_and_preserve_representative_geometry(monkeypatch):
    def operation(*args, **kwargs):
        return SimpleNamespace(args=args, kwargs=kwargs, plan=object(), functional=lambda **options: None)

    from hyperflare_recipes.components import candidate_selection

    for name in ("PreparedFP8Indexer", "UnquantizedProjection"):
        monkeypatch.setattr(indexer, name, operation)
    for name in ("PreparedAllGather", "PreparedOrderedRowTopK"):
        monkeypatch.setattr(candidate_selection, name, operation)
    rows = 257
    source = torch.empty((rows, 7168), dtype=torch.bfloat16)
    query = torch.empty((rows, 1536), dtype=torch.bfloat16)
    weights = {field: torch.empty(shape, dtype=torch.bfloat16) for field, shape in (
        ("indexer.wq_b", (4096, 1536)), ("indexer.wk", (128, 7168)),
        ("indexer.weights_proj", (32, 7168)), ("indexer.k_norm.weight", (128,)),
        ("indexer.k_norm.bias", (128,)))}
    cache = torch.zeros((6, 64, 132), dtype=torch.uint8)
    metadata = SimpleNamespace(positions=torch.arange(rows),
        token_page_table=torch.zeros((rows, 3), dtype=torch.int32))
    shards = ContextShards.on(0, 1, "cpu")
    prepared = indexer.PreparedDSAIndexer(weights, source, query, metadata, cache, shards,
        context=None, eps=1e-5, mode="prefill", session=None, name="selection", workspace=None,
        buffers={}, latent_cache=None)
    assert prepared.bounds == ((0, 128), (128, 256), (256, 257))
    assert tuple(prepared.selections) == (128, 1)
    full, tail = prepared.selections[128], prepared.selections[1]
    _assert_geometry(tail.indexer.args[4], full.indexer.args[4][:1])
    for part, (start, end) in ((full, (0, 128)), (tail, (256, 257))):
        _assert_geometry(part.indexer.args[0], prepared.projections[0].args[2][start:end].view(end - start, 32, 128))
        _assert_geometry(part.indexer.args[1], prepared.projections[2].args[2][start:end])
        _assert_geometry(part.indexer.args[3], part.indexer.args[3][:1].expand(end - start, -1))
        assert part.indexer.args[5] is None
        assert part.local is part.scores is None
        assert part.indexer.args[6].shape == (end - start, 2048)
        assert part.indexer.kwargs["scores"].shape == (end - start, 2048)
    assert full.indexer.plan is not tail.indexer.plan
    assert full.merge.fold.plan is not tail.merge.fold.plan


def test_worker_serialization_preserves_shared_prefix_identity():
    from ignition.preparation.forward_metadata import dumps, loads

    storage = indexer.SharedBuffers({}, "cpu")
    full = storage.buffer("ids", (128, 8), torch.int32)
    partial = storage.buffer("ids", (65, 8), torch.int32)
    restored = loads(dumps((full, full, partial, partial)))
    assert restored[0] is restored[1]
    assert restored[2] is restored[3]
    assert restored[0] is not restored[2]
    for actual, expected in zip(restored, (full, full, partial, partial), strict=True):
        assert actual.shape == expected.shape
        assert actual.stride() == expected.stride()
        assert actual.storage_offset() == expected.storage_offset()
        assert actual.dtype == expected.dtype
    assert restored[0].untyped_storage()._cdata == restored[2].untyped_storage()._cdata
    canonical = restored[0]
    derived = canonical[:65]
    before = canonical._version
    with canonical.fake_mode:
        derived.add_(1)
    assert canonical._version == before + 1
    assert restored[1]._version == canonical._version


@pytest.mark.parametrize("sequences", [1, 2])
def test_selected_attention_reuses_only_identical_record_and_constant_views(monkeypatch, sequences):
    from hyperflare_recipes.recipes.kimi31 import attention
    from hyperflare_recipes.recipes.kimi31.dcp import RECORD_BYTES, TOPK

    bounds = ((0, 2), (2, 4), (4, 5))

    def projection(self, weights, source, metadata, cache, **kwargs):
        self.absorbed = torch.zeros((5, 2, RECORD_BYTES), dtype=torch.bfloat16)
        self.attended = torch.zeros((5, 2, 512), dtype=torch.bfloat16)
        self.query_norm = torch.zeros((5, 1536), dtype=torch.bfloat16)
        self.buffer = lambda name, dtype: torch.zeros(5, dtype=dtype)

    def selection(*args, **kwargs):
        return SimpleNamespace(bounds=bounds, selections={2: object(), 1: object()}, sharded=None)

    def operation(*args, **kwargs):
        return SimpleNamespace(args=args, kwargs=kwargs, plan=object(), functional=lambda **options: None)

    monkeypatch.setattr(attention.PreparedMLAProjection, "__init__", projection)
    monkeypatch.setattr(attention.PreparedMLAProjection, "functional", lambda self, **kwargs: self)
    monkeypatch.setattr(attention, "PreparedDSAIndexer", selection)
    monkeypatch.setattr(attention, "PreparedDenseMLA", operation)
    monkeypatch.setattr(attention, "PreparedPeerRecordGather", operation)
    monkeypatch.setattr(attention, "PreparedPrefillRecordStage", operation)
    constants = SimpleNamespace(starts=torch.arange(3, dtype=torch.int32),
        pages=torch.arange(2 * TOPK, dtype=torch.int32).view(2, TOPK), scale=torch.ones(1))
    context = SimpleNamespace(shards=ContextShards.on(0, 16, "cpu"), attention_constants=constants)
    cache = torch.zeros((2, 128, RECORD_BYTES), dtype=torch.float8_e4m3fn)
    metadata = SimpleNamespace(starts=torch.zeros(sequences, dtype=torch.int64),
                               page_table=torch.zeros((sequences, 2), dtype=torch.int32))
    prepared = attention.PreparedDSA({}, torch.zeros((5, 8)), metadata, cache,
        index_cache=torch.zeros((4, 64 * 132), dtype=torch.uint8), eps=1e-5, mode="prefill",
        session=None, name="attention", workspace=None, buffers={}, context=context,
        peers=torch.zeros(16, dtype=torch.int64))
    assert tuple(prepared.parts) == (2, 1)
    first, tail = (part["attention"] for part in prepared.parts.values())
    assert first is prepared.parts[2]["attention"]
    assert tail.args[1] is not first.args[1]
    for rows, (start, end) in ((2, (0, 2)), (1, (4, 5))):
        part = prepared.parts[rows]
        call = part["attention"]
        _assert_geometry(call.args[0], prepared.absorbed[start:end])
        _assert_geometry(call.args[2], prepared.attended[start:end])
        _assert_geometry(call.args[3], constants.pages[:rows])
        _assert_geometry(call.args[5], constants.starts[:rows + 1])
        if sequences == 1:
            _assert_geometry(call.args[1], part["stage"].args[6].view(-1, 1, RECORD_BYTES))
            _assert_geometry(call.args[1], first.args[1])
        else:
            _assert_geometry(call.args[1], part["gather"].args[4].view(-1, 1, RECORD_BYTES))
    assert first.plan is not tail.plan


def test_prefill_with_staged_history_attends_directly_without_record_gather(monkeypatch):
    from hyperflare_recipes.recipes.kimi31 import attention
    from hyperflare_recipes.recipes.kimi31.dcp import RECORD_BYTES, TOPK

    rows = 4096
    bounds = ((0, 128), (128, 256))
    completed = torch.zeros((1, 8), dtype=torch.bfloat16)
    staged_records = torch.zeros((8192, RECORD_BYTES), dtype=torch.float8_e4m3fn)
    runtime_history = torch.zeros((8192, RECORD_BYTES), dtype=torch.float8_e4m3fn)
    attention_calls = []

    def projection(self, weights, source, metadata, cache, **kwargs):
        self.absorbed = torch.zeros((rows, 2, RECORD_BYTES), dtype=torch.bfloat16)
        self.attended = torch.zeros((rows, 2, 512), dtype=torch.bfloat16)
        self.query_norm = torch.zeros((rows, 1536), dtype=torch.bfloat16)
        self.heads = 2
        self.cache = cache
        self.buffer = lambda name, dtype: torch.zeros(rows, dtype=dtype)

    def selection(*args, **kwargs):
        return SimpleNamespace(
            bounds=bounds,
            selections={128: object()},
            sharded=lambda q, w, m: torch.full((rows, TOPK), -1, dtype=torch.int32),
            project=lambda *a, **k: (torch.zeros((rows, 4096)), torch.zeros((rows, 32))),
        )

    class FakeHistory:
        def __init__(self, *args, **kwargs):
            self.completed = completed

        def functional(self):
            return self

        def __call__(self, table, end):
            return runtime_history

    class FakeAttention:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.plan = object()

        def functional(self, **options):
            return self

        def __call__(self, query, **kwargs):
            attention_calls.append((query, kwargs))
            return torch.zeros((query.shape[0], 2, 512), dtype=query.dtype)

    def fail_gather(*args, **kwargs):
        raise AssertionError("PreparedPeerRecordGather must not be constructed when history is staged")

    monkeypatch.setattr(attention.PreparedMLAProjection, "__init__", projection)
    monkeypatch.setattr(attention.PreparedMLAProjection, "functional", lambda self, **kwargs: self)
    monkeypatch.setattr(attention, "PreparedDSAIndexer", selection)
    monkeypatch.setattr(attention, "PreparedInterleavedHistory", FakeHistory)
    monkeypatch.setattr(attention, "PreparedDenseMLA", FakeAttention)
    monkeypatch.setattr(attention, "PreparedPeerRecordGather", fail_gather)
    monkeypatch.setattr(attention, "write_records", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        attention,
        "selection_slots",
        lambda selected, positions, tables, owners, slots, counts, *args, **kwargs: (
            slots.fill_(-1),
            slots[:, 0].fill_(7),
            counts.fill_(1),
        ),
    )

    constants = SimpleNamespace(
        starts=torch.arange(129, dtype=torch.int32),
        pages=torch.arange(128 * TOPK, dtype=torch.int32).view(128, TOPK),
        scale=torch.ones(1),
    )
    context = SimpleNamespace(
        shards=ContextShards.on(0, 8, "cpu"),
        attention_constants=constants,
        staging=SimpleNamespace(tensor=torch.zeros((1024, RECORD_BYTES), dtype=torch.uint8), addresses=torch.zeros(8, dtype=torch.int64)),
        staged_records=staged_records,
        stage_signals=tuple(torch.zeros((1, 8), dtype=torch.bfloat16) for _ in range(4)),
        stage_runtime=object(),
    )
    cache = torch.zeros((8, 128, RECORD_BYTES), dtype=torch.float8_e4m3fn)
    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int64),
        lengths=torch.tensor([rows], dtype=torch.int64),
        positions=torch.arange(rows, dtype=torch.int64),
        page_table=torch.zeros((1, 8), dtype=torch.int32),
        token_page_table=torch.zeros((rows, 8), dtype=torch.int32),
    )
    prepared = attention.PreparedDSA({}, torch.zeros((rows, 8), dtype=torch.bfloat16), metadata, cache,
        index_cache=torch.zeros((16, 64 * 132), dtype=torch.uint8), eps=1e-5, mode="prefill",
        session=None, name="attention", workspace=None, buffers={}, context=context,
        peers=torch.zeros(8, dtype=torch.int64))
    part = prepared.parts[128]
    assert "gather" not in part
    _assert_geometry(part["attention"].args[1], staged_records.view(-1, 1, RECORD_BYTES))
    assert part["attention"].kwargs["caps"].num_cache_pages == staged_records.shape[0]
    prepared.project = lambda src, meta, **k: SimpleNamespace(
        absorbed=torch.zeros((rows, 2, RECORD_BYTES), dtype=torch.bfloat16),
        latent=torch.zeros((rows, RECORD_BYTES), dtype=torch.bfloat16),
        query_norm=torch.zeros((rows, 1536), dtype=torch.bfloat16),
        rope=None,
        gate=None,
    )
    prepared.finish = lambda attended, projected: attended
    prepared(torch.zeros((rows, 8), dtype=torch.bfloat16), metadata)
    assert len(attention_calls) == len(bounds)
    for _, kwargs in attention_calls:
        assert kwargs["cache"].data_ptr() == runtime_history.data_ptr()
        assert kwargs["cache"].shape == (8192, 1, RECORD_BYTES)
        assert kwargs["dependencies"] == (completed,)
        assert (kwargs["page_table"][:, 0] == 7).all()
        assert (kwargs["page_table"][:, 1:] == 0).all()


@pytest.mark.parametrize("tokens,records", [
    (131072, 262144), (262144, 262144), (307200, 307200), (327680, 327680), (1048576, 327680),
])
def test_paired_prefill_slab_fits_the_prefix_and_each_serial_selection(tokens, records):
    from dataclasses import replace

    from b12x.comm.peer_record_gather import InterleavedStageQuery
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.kimi3.bootstrap import PreparationConfig, _stage_prefill_rows, _stage_prefill_storage
    from hyperflare_recipes.recipes.kimi31.attention import _record_slab_layout
    from hyperflare_recipes.recipes.kimi31.dcp import AttentionConstants, ContextParallel, RECORD_BYTES, TOPK
    from hyperflare_recipes.recipes.kimi31.recipe import RECIPE

    config = PreparationConfig(parameters=replace(RECIPE.parameters, speculation=None, prefill_chunk=2048),
                               devices=tuple(range(8)), context=tokens)
    assert config.vision and config.page_tokens == 1024
    quant = {"quant_method": "exlr8", "stage": "front"}
    route, step = _stage_prefill_rows(quant, 8, (8, 9))
    assert (route, step, TOPK) == (1024, 128, 2048)
    fields = _stage_prefill_storage(quant, 8, (8, 9), config)
    assert fields == ({"prefill_prefix_records": records} if records > 262144 else {})
    context = ContextParallel(ContextShards.on(0, 8, "cpu"), None, None, {},
                              AttentionConstants.allocate("cpu", prefill_rows=step), prefill_rows=step, **fields)
    blocks = config.context // config.page_tokens
    metadata = Metadata.allocate(config.prefill_chunk_size, 1, blocks, "cpu")
    assert metadata.token_page_table.shape == (2048, blocks)
    bounds = tuple((i, i + step) for i in range(0, config.prefill_chunk_size, step))

    def layout(slices=bounds, batch=metadata, mode="prefill", history=None, chronological=True):
        return _record_slab_layout(mode, batch, slices, context, history=history, chronological=chronological)

    assert len(bounds) == 16 and layout() == (True, records)
    assert layout(slices=((0, 128), (128, 192))) == (True, records)
    assert layout(slices=bounds[:1]) == (False, 262144)
    assert layout(batch=Metadata.allocate(2048, 2, blocks, "cpu")) == (False, 262144)
    assert layout(history=object()) == (False, 262144)
    assert layout(mode="decode") == layout(mode="verify") == (False, 262144)
    assert layout(chronological=False) == (True, 262144)
    for rows in (step, 64):
        query = InterleavedStageQuery(
            rows=rows, topk=TOPK, world_size=context.shards.world, page_size=128, peer_pages=blocks,
            table_columns=metadata.page_table[0].numel(), capacity=records, record_bytes=RECORD_BYTES)
        assert query.capacity * query.record_bytes <= 180 << 20
        assert context.attention_constants.pages[:rows].shape == (rows, TOPK)
        assert context.attention_constants.pages[rows - 1, -1] == rows * TOPK - 1 < query.capacity


def test_prefill_record_pages_switch_after_the_last_visible_prefix_record():
    from hyperflare_recipes.recipes.kimi31.attention import _record_pages
    from hyperflare_recipes.recipes.kimi31.dcp import AttentionConstants

    selected = AttentionConstants.allocate("cpu").pages
    logical = torch.full_like(selected, -1)
    for end in (262144, 262145, 300139, 327680, 327681):
        logical[:, 0] = end - 1
        pages = _record_pages(torch.tensor([end]), 327680, logical, selected)
        if end <= 327680:
            assert (pages[:, 0] == end - 1).all() and (pages[:, 1:] == 0).all()
        else:
            assert torch.equal(pages, selected)
            assert pages.max() == 262143
