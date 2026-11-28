# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 TP8/TP4 row-shard 32-row alignment unlock, KV-gather toggle, and invariants."""

from dataclasses import dataclass
import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.comm import pcie
from b12x.quantization import mxfp8
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import config as ds41_config
from hyperflare_recipes.recipes.deepseek41 import decoder
from ignition.components.collectives import PreparedGatherShards, PreparedReduceScatter
from ignition.preparation.scratch import ScratchArena


ALL_ROW_SHARD_CAPACITIES = (1024, 1536, 2048, 2560, 3072, 3584, 4096)
TP8_SHARD_ROWS = (64, 96, 128, 160, 192, 224, 256)
EXPECTED_TP8_P2P_LAYERS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19)
EXPECTED_TP4_P2P_LAYERS = tuple(range(1, 20))


class _FakeDmaRuntime:
    """Minimal DmaAllReduce double enforcing the real byte, 16B row, and 128-elem ring checks."""

    def __init__(self, world_size: int = 8, *, max_bytes: int = 50_462_720, shard_capacity: int = 6_307_840):
        self.world_size = world_size
        self.max_bytes = max_bytes
        self.shard_capacity = shard_capacity

    def should_allreduce(self, tensor: torch.Tensor) -> bool:
        return (
            tensor.ndim == 2
            and tensor.dtype in (torch.bfloat16, torch.float16)
            and tensor.numel() > 0
            and tensor.nbytes <= self.max_bytes
            and (tensor.shape[1] * tensor.element_size()) % 16 == 0
        )

    def should_reduce_scatter(self, tensor: torch.Tensor) -> bool:
        return (
            self.should_allreduce(tensor)
            and tensor.shape[0] % self.world_size == 0
            and tensor.numel() % (self.world_size * 8) == 0
            and (tensor.nbytes // self.world_size) <= self.shard_capacity
        )

    def should_all_gather(self, tensor: torch.Tensor) -> bool:
        return (
            tensor.ndim == 2
            and tensor.dtype in (torch.bfloat16, torch.float16)
            and tensor.numel() > 0
            and (tensor.shape[1] * tensor.element_size()) % 16 == 0
            and tensor.nbytes <= self.shard_capacity
            and tensor.nbytes * self.world_size <= self.max_bytes
        )


def _build_decoder(
    monkeypatch,
    *,
    tokens: int,
    world: int = 8,
    rank: int = 0,
    encoder_only: bool = False,
    row_shard_prefill: bool = True,
    row_shard_attention: bool = True,
    with_kv_runtime: bool = True,
    kv_max_batch_size: int | None = None,
    has_engram_full: bool | None = None,
):
    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDmaRuntime)
    seen_layers = []
    seen_boundaries = []

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.pipelined_ffn = kwargs["pipelined_ffn"]
            self.pipelined_attn = kwargs["pipelined_attn"]
            self.pipelined_attn_hc = kwargs["pipelined_attn_hc"]
            self.row_shard_dma = kwargs["row_shard_dma"]
            self.replicated_attention = kwargs.get("replicated_attention")
            self.kv_runtime = kwargs.get("kv_runtime")
            self.incoming_post = kwargs.get("incoming_post")
            self.defer_mlp_b = kwargs.get("defer_mlp_b")
            self.row_shard_attention = bool(self.row_shard_dma and self.replicated_attention is not None)
            self.p2p_kv_gather = bool(
                decoder._p2p_kv_gather_enabled()
                and self.row_shard_attention
                and self.pipelined_attn_hc
                and self.kv_runtime is not None
            )
            self.kv_gather_0 = (
                SimpleNamespace(plan=SimpleNamespace(tag=f"kv0_{index}")) if self.p2p_kv_gather else None
            )
            self.shard_prep_plans = ()
            self.ffn_compute_plans = (SimpleNamespace(tag=f"ffn_{index}"),)
            self.boundary = kwargs["boundary"]
            self.engram = None
            self.attention = SimpleNamespace(
                selectors=[object()],
                plans=lambda: (SimpleNamespace(tag=f"attn_{index}"),),
            )
            self.post = None if kwargs["defer_post"] else SimpleNamespace(plan=SimpleNamespace(tag=f"post_{index}"))
            self.cr_mlp_1 = SimpleNamespace(reduce=SimpleNamespace(plan=SimpleNamespace(tag=f"mlp1_{index}")))
            self.attention_hc = SimpleNamespace(plan=SimpleNamespace(tag=f"hc_{index}"))
            seen_layers.append(self)

    class FakeBoundary:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.row_shard_dma = kwargs.get("row_shard_dma", False)
            seen_boundaries.append(self)

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(decoder, "Rotary", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "AttentionIndices", lambda *a, **kw: SimpleNamespace(functional=lambda: None))
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda *a, **kw: None)

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    cfg = ds41_config.ModelConfig({**ds41_config.TEXT_GEOMETRY, **ds41_config.QUALIFIED_ENCODER_SCHEDULE}, {})
    kv_sources = set(cfg.text["kv_source_layer_ids"])
    index_sources = set(cfg.text["index_source_layer_ids"])
    engram_full = (world < 8) if has_engram_full is None else has_engram_full
    engram_dict = (
        {"projection": object(), "projection_full": object(), "weight": torch.ones(5120, dtype=torch.bfloat16)}
        if engram_full
        else {"projection": object(), "weight": torch.ones(5120, dtype=torch.bfloat16)}
    )
    layers = tuple(
        FakeLayerWeights(
            engram=engram_dict if i in (1, 14) else None,
            attention=(
                {"compressor": object(), "index_q": object()} if i in kv_sources
                else ({"index_q": object()} if i in index_sources else {})
            ),
        )
        for i in range(40)
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=cfg.sources,
            text={**cfg.text, "rms_norm_eps": 1e-20},
            draft=SimpleNamespace(target_layers=(37, 38, 39)),
        ),
        draft=None,
        layers=layers,
        replicated_attention={i: {"tag": i} for i in range(20)},
        shard=TensorParallelShard(rank, world),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16),
        attention=SimpleNamespace(
            output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
            window_values=torch.zeros((tokens, 512), dtype=torch.bfloat16),
        ),
        attention_output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        attention_hc=SimpleNamespace(normalized=torch.zeros((tokens, 5120), dtype=torch.bfloat16)),
        hidden=torch.zeros((1, 5120), dtype=torch.bfloat16),
        local_logits=torch.zeros((1, 16), dtype=torch.float32),
        logits=torch.zeros((1, 16), dtype=torch.float32),
    )
    meta = Metadata.allocate(tokens, 1, 10, "cpu", max_query_tokens=tokens)
    arena = ScratchArena("cpu", overlap=True)
    # Match bootstrap._kv_gather_runtime(prefill_chunk_size=4096): 5 * (4096 // (2 * world)).
    max_batch = (5 * (4096 // (2 * world))) if kv_max_batch_size is None else kv_max_batch_size
    kv_rt = (
        SimpleNamespace(world_size=world, max_batch_size=max_batch, heads_per_rank=8, query_head_dim=64)
        if with_kv_runtime
        else None
    )
    dec = decoder.PreparedDecoder(
        weights,
        None,
        scratch,
        meta,
        None,
        mode="prefill",
        runtime=_FakeDmaRuntime(world),
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name=f"dec_tp{world}_{tokens}",
        workspace=arena,
        kv_runtime=kv_rt,
        encoder_only=encoder_only,
        row_shard_prefill=row_shard_prefill,
        row_shard_attention=row_shard_attention,
        examples={},
    )
    return dec, seen_layers, seen_boundaries, arena


def test_env_override_parsers(monkeypatch):
    monkeypatch.delenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", raising=False)
    assert decoder._row_shard_min_shard_align() == 32
    for raw, expected in (("auto", 32), ("", 32), ("32", 32), ("64", 64), ("128", 128), (" 256 ", 256)):
        monkeypatch.setenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", raw)
        assert decoder._row_shard_min_shard_align() == expected
    for bad in ("0", "-32", "16", "48", "100", "abc"):
        monkeypatch.setenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", bad)
        with pytest.raises(ValueError, match="FLARE_ROW_SHARD_MIN_SHARD_ALIGN"):
            decoder._row_shard_min_shard_align()

    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)
    assert decoder._p2p_kv_gather_mode() == "auto"
    assert decoder._p2p_kv_gather_enabled() is True
    for raw, expected_mode, expected_enabled in (
        ("", "auto", True),
        ("auto", "auto", True),
        ("AUTO", "auto", True),
        ("0", "0", False),
        ("false", "0", False),
        ("OFF", "0", False),
        ("no", "0", False),
        ("1", "1", True),
        ("true", "1", True),
        ("ON", "1", True),
        ("yes", "1", True),
    ):
        monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", raw)
        assert decoder._p2p_kv_gather_mode() == expected_mode
        assert decoder._p2p_kv_gather_enabled() is expected_enabled
    for bad in ("2", "maybe", "ce"):
        monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", bad)
        with pytest.raises(ValueError, match="FLARE_SM89_P2P_KV_GATHER"):
            decoder._p2p_kv_gather_mode()


@pytest.mark.parametrize("world", [8, 4])
@pytest.mark.parametrize("encoder_only", [True, False])
@pytest.mark.parametrize("tokens", ALL_ROW_SHARD_CAPACITIES)
def test_row_shard_dma_and_attention_active_for_all_capacities(monkeypatch, world, encoder_only, tokens):
    monkeypatch.delenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", raising=False)
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)

    rank = world - 1
    dec, layers, boundaries, _ = _build_decoder(
        monkeypatch, tokens=tokens, world=world, rank=rank, encoder_only=encoder_only,
    )
    half = tokens // 2
    st = half // world
    assert dec.row_shard_dma is True
    assert dec.row_shard_attention is True
    assert dec.half_tokens == half
    assert dec.shard_tokens == st
    assert st % 32 == 0 and half % 128 == 0
    s0 = rank * st
    assert dec.shard_rows_a.tolist() == list(range(s0, s0 + st))
    assert dec.shard_rows_b.tolist() == list(range(half + s0, half + s0 + st))
    assert dec.shard_offset_a.tolist() == [s0]
    assert dec.shard_offset_b.tolist() == [half + s0]

    assert len(boundaries) == 1 and boundaries[0].row_shard_dma is True
    if encoder_only:
        assert dec.packing is None
        assert len(layers) == 20
        assert all(l.row_shard_dma and l.row_shard_attention for l in layers)
    else:
        assert dec.packing is not None
        assert len(layers) == 40
        assert all(l.row_shard_dma and l.row_shard_attention for l in layers[:20])
        assert all(not l.row_shard_dma and not l.row_shard_attention for l in layers[20:])

    expected_p2p = EXPECTED_TP8_P2P_LAYERS if world == 8 else EXPECTED_TP4_P2P_LAYERS
    assert tuple(l.index for l in layers if l.kv_runtime is not None) == expected_p2p


def test_row_shard_min_align_env_override_and_invalid_capacities(monkeypatch):
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)

    # Default align=32 still rejects capacities whose half-batch isn't 128-aligned or shard isn't 32-aligned.
    monkeypatch.delenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", raising=False)
    for world, bad_tokens in ((8, 512), (8, 1152), (8, 1280), (4, 1152), (2, 1152)):
        dec, layers, boundaries, _ = _build_decoder(monkeypatch, tokens=bad_tokens, world=world, encoder_only=True)
        assert dec.row_shard_dma is False
        assert dec.row_shard_attention is False
        assert all(not l.row_shard_dma for l in layers)
        assert all(not b.row_shard_dma for b in boundaries)

    # Restoring FLARE_ROW_SHARD_MIN_SHARD_ALIGN=128 reproduces legacy gating.
    monkeypatch.setenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", "128")
    for tokens in (1024, 1536, 2560, 3072, 3584):
        dec, _, _, _ = _build_decoder(monkeypatch, tokens=tokens, world=8, encoder_only=False)
        assert dec.row_shard_dma is False
    for tokens in (2048, 4096):
        dec, _, _, _ = _build_decoder(monkeypatch, tokens=tokens, world=8, encoder_only=False)
        assert dec.row_shard_dma is True

    # FLARE_ROW_SHARD_MIN_SHARD_ALIGN=64 allows st in {64, 128, 192, 256} and rejects {96, 160, 224}.
    monkeypatch.setenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", "64")
    for tokens, expected in (
        (1024, True), (1536, False), (2048, True), (2560, False), (3072, True), (3584, False), (4096, True),
    ):
        dec, _, _, _ = _build_decoder(monkeypatch, tokens=tokens, world=8, encoder_only=True)
        assert dec.row_shard_dma is expected


@pytest.mark.parametrize("tokens", [3584, 4096])
@pytest.mark.parametrize("encoder_only", [True, False])
def test_sm89_p2p_kv_gather_toggle_controls_p2p_vs_ce_dma_overlap(monkeypatch, tokens, encoder_only):
    monkeypatch.delenv("FLARE_ROW_SHARD_MIN_SHARD_ALIGN", raising=False)
    orig_prepared_layer = decoder.PreparedLayer

    for mode_val in ("auto", "1", "true"):
        monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", mode_val)
        dec, layers, _, arena = _build_decoder(monkeypatch, tokens=tokens, world=8, encoder_only=encoder_only)
        assert dec.row_shard_dma is True and dec.row_shard_attention is True
        assert tuple(l.index for l in layers if l.kv_runtime is not None) == EXPECTED_TP8_P2P_LAYERS
        assert tuple(l.index for l in layers if l.p2p_kv_gather) == EXPECTED_TP8_P2P_LAYERS
        for idx in EXPECTED_TP8_P2P_LAYERS:
            prev_plan = layers[idx - 1].cr_mlp_1.reduce.plan
            assert (prev_plan, layers[idx].kv_gather_0.plan) in arena._parallel_plans

    for mode_val in ("0", "false", "off"):
        monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", mode_val)
        dec, layers, _, arena = _build_decoder(monkeypatch, tokens=tokens, world=8, encoder_only=encoder_only)
        assert dec.row_shard_dma is True and dec.row_shard_attention is True
        assert all(l.kv_runtime is None for l in layers)
        assert all(not l.p2p_kv_gather for l in layers)
        assert not any(
            getattr(b, "tag", "").startswith("kv0_") for _, b in arena._parallel_plans
        )

    # PreparedLayer.__init__ also checks _p2p_kv_gather_enabled() directly for standalone callers.
    layer_init_src = inspect.getsource(orig_prepared_layer.__init__)
    assert "_p2p_kv_gather_enabled()" in layer_init_src
    assert "st % 32 == 0 and h % 128 == 0" in layer_init_src


@pytest.mark.parametrize("st", TP8_SHARD_ROWS)
def test_dma_fits_and_mxfp8_storage_invariants_for_all_tp8_shards(monkeypatch, st):
    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDmaRuntime)
    world = 8
    h = st * world
    hidden = 5120
    top_k = 6
    # Real single-host TP8 DmaAllReduce bounds: 50,462,720 B total / 6,307,840 B per shard.
    rt = _FakeDmaRuntime(world_size=world)

    # 1. All row-sharded ReduceScatter & GatherShards tensors satisfy 16B row alignment,
    #    128-element compressed DMA ring alignment, and real TP8 shard capacity.
    assert PreparedReduceScatter.fits(
        rt, torch.empty((h, hidden), dtype=torch.bfloat16), torch.empty((st, hidden), dtype=torch.bfloat16),
    )
    assert (st * hidden) % 128 == 0

    for cols in (512, 1024, 2560, 2640, 2664, 5120, 104, 24):
        src = torch.empty((st, cols), dtype=torch.bfloat16)
        dst = torch.empty((h, cols), dtype=torch.bfloat16)
        assert PreparedGatherShards.fits(rt, src, dst), f"GatherShards failed for st={st}, cols={cols}"
        assert (cols * 2) % 16 == 0
        assert (st * cols) % 128 == 0

    # Boundary suffix gather [128, 25648] BF16 chunks cleanly within real TP8 capacity (122 + 6 rows).
    suffix_row_bytes = 25648 * 2
    assert suffix_row_bytes % 16 == 0
    max_chunk_rows = min(rt.shard_capacity // suffix_row_bytes, rt.max_bytes // (world * suffix_row_bytes))
    assert max_chunk_rows == 122
    for chunk_rows in (max_chunk_rows, 128 - max_chunk_rows):
        assert PreparedGatherShards.fits(
            rt,
            torch.empty((chunk_rows, 25648), dtype=torch.bfloat16),
            torch.empty((chunk_rows * world, 25648), dtype=torch.bfloat16),
        )

    # 2. mxfp8.dense_rows_storage_shapes produces unpadded scale_rows for st and exact 128-tile scale_mma for h.
    local_vals_shape, local_srows_shape, local_smma_shape = mxfp8.dense_rows_storage_shapes(st, hidden)
    full_vals_shape, full_srows_shape, full_smma_shape = mxfp8.dense_rows_storage_shapes(h, hidden)
    assert local_vals_shape == (st, hidden)
    assert local_srows_shape == (1, st, hidden // 32)
    assert local_smma_shape == (1, (st + 127) // 128, hidden // 128, 32, 4, 4)
    assert full_vals_shape == (h, hidden)
    assert full_srows_shape == (1, h, hidden // 32)
    assert full_smma_shape == (1, h // 128, hidden // 128, 32, 4, 4)

    local_srows = torch.zeros(local_srows_shape, dtype=torch.uint8)
    assert local_srows.view(st, -1).view(torch.bfloat16).shape == (st, hidden // 64)

    # 3. CPU _unpack_ffn_gathered round-trips gathered (h, 2664) packed shards cleanly for all h = 8 * st.
    vals_bf16 = hidden // 2
    scale_bf16 = hidden // 64
    route_bf16 = 4 * top_k
    packed_cols = vals_bf16 + scale_bf16 + route_bf16
    assert packed_cols == 2664
    ref_vals = (torch.arange(h * hidden, dtype=torch.int32).reshape(h, hidden) % 127).to(torch.uint8)
    ref_srows = ((torch.arange(h * (hidden // 32), dtype=torch.int32).reshape(h, hidden // 32) % 200) + 1).to(torch.uint8)
    ref_ids = (torch.arange(h * top_k, dtype=torch.int32).reshape(h, top_k) % 256)
    ref_weights = (torch.arange(h * top_k, dtype=torch.float32).reshape(h, top_k) * 0.01)
    packed = torch.cat(
        (
            ref_vals.view(torch.bfloat16),
            ref_srows.view(torch.bfloat16),
            torch.cat((ref_ids, ref_weights.view(torch.int32)), dim=1).view(torch.bfloat16),
        ),
        dim=1,
    )
    full_vals, full_srows, full_smma, route_ids, route_weights = decoder._unpack_ffn_gathered(
        packed, hidden=hidden, top_k=top_k,
    )
    assert full_vals.shape == (h, hidden)
    assert full_srows.shape == (1, h, hidden // 32)
    assert full_smma.shape == (1, h // 128, hidden // 128, 32, 4, 4)
    assert torch.equal(full_vals.view(torch.uint8), ref_vals)
    assert torch.equal(full_srows.squeeze(0), ref_srows)
    assert torch.equal(route_ids, ref_ids)
    assert torch.equal(route_weights, ref_weights)


@pytest.mark.parametrize("st", TP8_SHARD_ROWS)
def test_decoder_boundary_suffix_gather_index_math_for_all_tp8_shards(st):
    """Verify PreparedDecoderBoundary's 128-row suffix gather works even when st < 128 (64, 96)."""
    world = 8
    h = st * world
    tokens = 2 * h
    cols = 16  # stand-in for 25,648 BF16 columns per suffix row
    global_rows = torch.arange(tokens * cols, dtype=torch.int16).reshape(tokens, cols)

    # Exercise full chunk, Half-A/B straddling tail, multi-rank Half-A tail (3 ranks for st=64), tiny, and empty.
    for count in (tokens, h + 37, min(tokens, 150), 5, 0):
        kept = min(count, 128)
        start = max(0, count - 128)
        idx = torch.zeros(128, dtype=torch.int64)
        live = torch.zeros(128, dtype=torch.bool)
        if kept:
            idx[:kept] = torch.arange(start, start + kept, dtype=torch.int64)
            live[:kept] = True

        gathered = torch.zeros((world, 128, cols), dtype=torch.int16)
        ownership_hits = torch.zeros(128, dtype=torch.int64)
        for rank in range(world):
            s0 = rank * st
            off_a = s0
            off_b = h + s0
            shard_a = global_rows[off_a : off_a + st]
            shard_b = global_rows[off_b : off_b + st]
            in_a = live & (idx >= off_a) & (idx < off_a + st)
            in_b = live & (idx >= off_b) & (idx < off_b + st)
            assert not torch.any(in_a & in_b)
            ownership_hits += in_a.to(torch.int64) + in_b.to(torch.int64)
            loc_a = (idx - off_a).clamp(0, st - 1)
            loc_b = (idx - off_b).clamp(0, st - 1)
            sa = shard_a.index_select(0, loc_a)
            sb = shard_b.index_select(0, loc_b)
            gathered[rank] = torch.where(in_a[:, None], sa, torch.where(in_b[:, None], sb, torch.zeros_like(sa)))

        # Every live suffix row belongs to exactly one rank; dead rows belong to zero ranks.
        assert torch.equal(ownership_hits, live.to(torch.int64))

        owner = torch.where(idx < h, idx // st, (idx - h) // st).clamp(0, world - 1)
        selected = gathered[owner, torch.arange(128)]
        selected = torch.where(live[:, None], selected, torch.zeros_like(selected))

        expected = torch.zeros((128, cols), dtype=torch.int16)
        if kept:
            expected[:kept] = global_rows[start : start + kept]
        assert torch.equal(selected, expected)
