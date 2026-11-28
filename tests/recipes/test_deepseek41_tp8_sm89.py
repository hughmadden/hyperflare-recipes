# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 TP8 and SM89 planning, weight layout, sharded embedding, and vision fallback contracts."""

import inspect
import os
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.declaration import Speculation
from hyperflare_recipes.components import parallel, sm89, varlen_attention, weights as weight_components
from hyperflare_recipes.recipes.deepseek41 import (
    attention, bootstrap, config as ds41_config, decoder, dspark, recipe, weights as ds41_weights,
)


def _sm89_gpus(count: int = 8, *, free_mib: int = 46068) -> tuple[planning.Gpu, ...]:
    free_bytes = free_mib << 20
    return tuple(
        planning.Gpu(i, "NVIDIA GeForce RTX 4090 D", f"GPU-{i}", free_bytes, free_bytes, (8, 9))
        for i in range(count)
    )


def test_tp8_sm89_planning_fits_48gb_cards_with_vision_and_dspark():
    ckpt = recipe.RECIPE.checkpoints[0]
    gpus = _sm89_gpus(8)
    assert 8 in recipe.RECIPE.ranks
    assert 8 in recipe.RECIPE.plain_ranks
    assert 8 in recipe.RECIPE.vocabulary_parallel_world_sizes
    assert 8 in recipe.RECIPE.row_shard_prefill_world_sizes

    spec_vp = Speculation(
        draft_tokens=7,
        token_capacity=128,
        packed_verification=True,
        draft_prefix_selection="gpu",
        graph_budget=64,
        vocabulary_parallel_sampling=True,
    )
    plan = planning.fit(
        recipe.RECIPE, ckpt, gpus,
        concurrency=32, prefill_chunk=4096, reserve_bytes=0,
        speculation=spec_vp, expert_scale_compression="csf",
        row_shard_prefill=True,
    )
    assert plan.world_size == 8
    assert plan.graph_bytes == 4 << 30
    assert plan.row_shard_prefill is True
    assert plan.pages * plan.costs.page_bytes >= (9 << 29)  # >= 4.5 GiB KV pool

    plain = planning.fit(
        recipe.RECIPE, ckpt, gpus,
        concurrency=32, prefill_chunk=4096, reserve_bytes=0,
        speculation=None, expert_scale_compression="csf",
    )
    assert plain.graph_bytes == 7 << 29
    assert plain.pages > plan.pages

    # Existing TP3/TP4/TP6 SM120 graph budgets stay unchanged.
    for world in (3, 4, 6):
        assert recipe.RECIPE.ranks[world].graph_bytes == 8 << 30
        assert recipe.RECIPE.plain_ranks[world].graph_bytes == 8 << 30


def test_prepare_sets_cuda_device_max_connections_on_sm89_only(monkeypatch):
    from ignition.preparation import rank_group

    ckpt = recipe.RECIPE.checkpoints[0]
    monkeypatch.setattr(rank_group, "prepare_group", lambda *args, **kwargs: "ok")

    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    sm120_gpus = tuple(planning.Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 90 << 30, (12, 0)) for i in range(4))
    sm120_plan = planning.fit(
        recipe.RECIPE, ckpt, sm120_gpus, concurrency=32, reserve_bytes=0,
        speculation=recipe.RECIPE.speculation, expert_scale_compression="csf",
    )
    assert recipe.prepare("ckpt", sm120_plan, compile_forwards=True, kernel_cache=None, progress=None) == "ok"
    assert "CUDA_DEVICE_MAX_CONNECTIONS" not in os.environ

    sm89_plan = planning.fit(
        recipe.RECIPE, ckpt, _sm89_gpus(8), concurrency=32, reserve_bytes=0,
        speculation=recipe.RECIPE.speculation, expert_scale_compression="csf",
    )
    assert recipe.prepare("ckpt", sm89_plan, compile_forwards=True, kernel_cache=None, progress=None) == "ok"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "32"

    # Existing explicit user setting is respected.
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "16")
    assert recipe.prepare("ckpt", sm89_plan, compile_forwards=True, kernel_cache=None, progress=None) == "ok"
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "16"


def test_mxfp4_source_reuse_keeps_unpadded_storage_on_sm89():
    # TP8 DeepSeek V4.1 routed experts: local intermediate = 2304 / 8 = 288 (not 128- or 256-aligned).
    assert weight_components._mxfp4_source_reuse(
        2 * 288, 5120, activation_mode="a8", packing=None, n64_repack=False, sm89=True,
    ) == (True, True)
    assert weight_components._mxfp4_source_reuse(
        5120, 288, activation_mode="a8", packing=None, n64_repack=False, sm89=True,
    ) == (True, True)


def test_varlen_attention_sm89_uses_torch_varlen_without_b12x_plan(monkeypatch):
    monkeypatch.setattr(varlen_attention, "is_sm89", lambda device: True)
    monkeypatch.setattr(varlen_attention.varlen, "plan", lambda *a, **kw: pytest.fail("SM89 must not call b12x varlen.plan"))

    q = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    k = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    v = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    out = torch.empty_strided((4, 2, 8), (24, 8, 1), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="SM89 varlen attention does not support"):
        varlen_attention.PreparedVarlenAttention(q, k, v, cu, out, session=None, workspace=None, name="v", window=(1, 1))
    with pytest.raises(ValueError, match="SM89 varlen attention does not support"):
        varlen_attention.PreparedVarlenAttention(q, k, v, cu, out, session=None, workspace=None, name="v", sink=torch.zeros(2))

    op = varlen_attention.PreparedVarlenAttention(q, k, v, cu, out, session=None, workspace=None, name="v")
    assert op.sm89 is True and op.plan is None and op.scratch is None
    op.rebind()
    op.functional(session=None)
    op._finalize_functional()
    assert op.q is None and op.out is None

    seen = []

    def fake_varlen_attn_out(output, query, key, value, cu_q, cu_k, max_q, max_k):
        seen.append((tuple(output.shape), output.is_contiguous(), max_q, max_k))
        output[:2].copy_(value[:2])

    import torch.nn.attention.varlen as torch_varlen

    monkeypatch.setattr(torch_varlen, "varlen_attn_out", fake_varlen_attn_out)
    result = op(q, k, v, cu)
    assert result.stride() == (24, 8, 1)
    assert torch.equal(result[:2], v[:2])
    assert not result[2:].count_nonzero()
    assert seen == [((4, 2, 8), True, 4, 4)]


def test_prepared_draft_requires_and_wires_sharded_embedding(monkeypatch):
    captured = []

    class FakeShardedEmbedding:
        def __init__(self, weight, ids, local_out, out, *, runtime, **kwargs):
            captured.append((tuple(weight.shape), tuple(local_out.shape), tuple(out.shape), runtime))

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(dspark, "PreparedShardedEmbedding", FakeShardedEmbedding)
    monkeypatch.setattr(dspark, "Rotary", lambda *a, **kw: None)
    monkeypatch.setattr(dspark, "AttentionIndices", lambda *a, **kw: SimpleNamespace(functional=lambda: None))
    monkeypatch.setattr(dspark, "PreparedVocabularyProjection", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(dspark, "register_finalizer", lambda *a, **kw: None)

    weights = SimpleNamespace(
        config=SimpleNamespace(text={"rms_norm_eps": 1e-6}),
        embedding=torch.zeros((16, 640), dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
        shard=SimpleNamespace(rank=0, world_size=8),
        draft=SimpleNamespace(layers=(), draft_head=None, norm=torch.ones(5120, dtype=torch.bfloat16)),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((8, 5120), dtype=torch.bfloat16),
        hidden=torch.zeros((8, 5120), dtype=torch.bfloat16),
        local_logits=torch.zeros((8, 16), dtype=torch.bfloat16),
        logits=torch.zeros((8, 16), dtype=torch.bfloat16),
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros(8, dtype=torch.int64),
        live_counts=torch.tensor([8], dtype=torch.int32),
        positions=torch.zeros(8, dtype=torch.int64),
        max_query_tokens=8,
    )

    with pytest.raises(ValueError, match="sharded token embedding requires an embedding collective runtime"):
        dspark.PreparedDraft(
            weights, scratch, metadata, None, runtime=None, vocabulary_runtime=None,
            coordinator=None, session=None, name="draft", workspace=None, embedding_runtime=None,
        )

    embed_rt = object()
    dspark.PreparedDraft(
        weights, scratch, metadata, None, runtime=None, vocabulary_runtime=None,
        coordinator=None, session=None, name="draft", workspace=None, embedding_runtime=embed_rt,
    )
    assert captured == [((16, 640), (8, 640), (8, 5120), embed_rt)]


def test_prefill_graph_collectives_uses_dma_for_all_sm89_tp8_prefills():
    collective, prefill_collective = object(), object()

    # Single-host SM89 TP8 routes every prefill bucket (including 128, 256) and
    # terminal_prefill decoder suffixes (suffix_runtime=None -> inherits runtime)
    # through DmaAllReduce so 1.25 MiB payloads avoid flat TwoShotBf16.
    for capacity in (128, 256, 512, 1024, 4096):
        assert bootstrap._prefill_graph_collectives(
            "prefill", capacity,
            collective=collective, prefill_collective=prefill_collective,
            world_size=8, sm89=True, spans_hosts=False,
        ) == (prefill_collective, None)
    assert bootstrap._prefill_graph_collectives(
        "decode", 128,
        collective=collective, prefill_collective=prefill_collective,
        world_size=8, sm89=True, spans_hosts=False,
    ) == (collective, None)

    # Non-SM89, non-TP8, and multi-host configs keep the original >= 512 cutoff.
    for world_size, sm89_flag, spans_hosts in ((4, False, False), (8, False, False), (8, True, True)):
        assert bootstrap._prefill_graph_collectives(
            "prefill", 128,
            collective=collective, prefill_collective=prefill_collective,
            world_size=world_size, sm89=sm89_flag, spans_hosts=spans_hosts,
        ) == (collective, None)
        assert bootstrap._prefill_graph_collectives(
            "prefill", 256,
            collective=collective, prefill_collective=prefill_collective,
            world_size=world_size, sm89=sm89_flag, spans_hosts=spans_hosts,
        ) == (collective, None)
        assert bootstrap._prefill_graph_collectives(
            "prefill", 512,
            collective=collective, prefill_collective=prefill_collective,
            world_size=world_size, sm89=sm89_flag, spans_hosts=spans_hosts,
        ) == (prefill_collective, collective)


def test_is_sm89_returns_false_for_cpu():
    assert sm89.CAPABILITY == (8, 9)
    assert sm89.is_sm89("cpu") is False


def test_tp8_sm89_row_shard_attention_planning_and_bytes():
    ckpt = recipe.RECIPE.checkpoints[0]
    gpus = _sm89_gpus(8)
    spec_vp = Speculation(
        draft_tokens=7,
        token_capacity=128,
        packed_verification=True,
        draft_prefix_selection="gpu",
        graph_budget=64,
        vocabulary_parallel_sampling=True,
    )
    base_plan = planning.fit(
        recipe.RECIPE, ckpt, gpus,
        concurrency=32, prefill_chunk=4096, reserve_bytes=0,
        speculation=spec_vp, expert_scale_compression="csf",
        row_shard_prefill=True, row_shard_attention=False,
    )
    plan = planning.fit(
        recipe.RECIPE, ckpt, gpus,
        concurrency=32, prefill_chunk=4096, reserve_bytes=0,
        speculation=spec_vp, expert_scale_compression="csf",
        row_shard_prefill=True, row_shard_attention=True,
    )
    assert plan.world_size == 8
    assert plan.row_shard_prefill is True
    assert plan.row_shard_attention is True
    expected_replicated = ds41_config.replicated_attention_bytes(8)
    assert expected_replicated == 20 * 124_780_800
    assert plan.weights_bytes - base_plan.weights_bytes == expected_replicated
    # Comfortable KV headroom on 48 GB cards (>= 2 GiB and > 2M KV tokens).
    assert plan.page_bytes >= (2 << 30)
    assert plan.tokens > 2_000_000
    cfg = ds41_config.ModelConfig({**ds41_config.TEXT_GEOMETRY, **ds41_config.QUALIFIED_ENCODER_SCHEDULE}, {})
    assert ds41_config.row_shard_attention_encoder_layers(cfg) == tuple(range(20))


def test_kv_gather_runtime_p2p_on_single_host_sm89_tp8(monkeypatch):
    captured = []
    sentinel = object()

    def fake_create_all_gather_runtime(group, device, *, max_rows, columns, ipc):
        captured.append((group, device, max_rows, columns, ipc))
        return sentinel

    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", fake_create_all_gather_runtime)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=114),
    )

    group = object()
    peer_storage = object()
    core_storage = SimpleNamespace(peer_storage=peer_storage)
    cfg = SimpleNamespace(
        devices=tuple(range(8)),
        row_shard_attention=True,
        prefill_chunk_size=4096,
    )

    rt = bootstrap._kv_gather_runtime(
        cfg, group, "cuda:0",
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=core_storage,
    )
    assert rt is sentinel
    assert captured == [(group, "cuda:0", 1280, 4096, peer_storage)]

    assert bootstrap._kv_gather_runtime(
        SimpleNamespace(devices=tuple(range(8)), row_shard_attention=False, prefill_chunk_size=4096),
        group, "cuda:0", coordinator=SimpleNamespace(spans_hosts=False), core_storage=core_storage,
    ) is None
    assert bootstrap._kv_gather_runtime(
        cfg, group, "cuda:0", coordinator=SimpleNamespace(spans_hosts=True), core_storage=core_storage,
    ) is None
    assert bootstrap._kv_gather_runtime(
        SimpleNamespace(devices=tuple(range(8)), row_shard_attention=True, prefill_chunk_size=1024),
        group, "cuda:0", coordinator=SimpleNamespace(spans_hosts=False), core_storage=core_storage,
    ) is None


def test_sm89_mxfp8_gather_and_attention_seam_gates_unlocked():
    assert not hasattr(decoder, "is_sm89")
    assert not hasattr(attention, "is_sm89")
    layer_init_src = inspect.getsource(decoder.PreparedLayer.__init__)
    assert "is_sm89" not in layer_init_src
    assert "st % 32 == 0 and h % 128 == 0" in layer_init_src
    assert "is_sm89" not in inspect.getsource(attention.PreparedAttention.__init__)


def test_tp8_sm89_sharded_main_proj_context_gather_pcie_ar_and_graph_flags(monkeypatch):
    # Output-sharded mtp.0.main_proj divides 5120 cleanly by 8 * 64 -> 640 cols/rank (-87.5% weights).
    for rank in range(8):
        assert ds41_weights.main_projection_partition(
            5120, parallel.TensorParallelShard(rank, 8), block_size=32,
        ) == (rank * 640, (rank + 1) * 640)

    captured = []
    monkeypatch.setattr(
        bootstrap, "create_all_gather_runtime",
        lambda group, dev, *, max_rows, columns, ipc=None: captured.append((max_rows, columns, ipc)) or "ctx_rt",
    )
    cfg = bootstrap.PreparationConfig(
        devices=tuple(range(8)), max_active=32, dspark=True,
        speculative_widths=tuple(range(1, 9)), speculative_token_capacity=128,
        prefill_chunk_size=4096,
    )
    assert cfg.pcie_all_reduce_tokens == 640
    ctx_rt = bootstrap._context_gather_runtime(
        cfg, "grp", "cuda:0",
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage="ipc"),
    )
    assert ctx_rt == "ctx_rt"
    assert captured == [(128, 5120, "ipc")]

    # _apply_graph_instantiation_flags stamps 9 (AUTO_FREE_ON_LAUNCH | USE_NODE_PRIORITY) iff stream_overlap=True.
    g_real = SimpleNamespace(raw_cuda_graph=lambda: 0xBEEF)
    g_zero = SimpleNamespace(raw_cuda_graph=lambda: 0)
    g_plain = SimpleNamespace()
    graphs = {"prefill": g_real, "empty": g_zero, "plain": g_plain}
    bootstrap._apply_graph_instantiation_flags(graphs, stream_overlap=False)
    assert not hasattr(g_real, "_flare_instantiation_flags")
    bootstrap._apply_graph_instantiation_flags(graphs, stream_overlap=True)
    assert g_real._flare_instantiation_flags == 9
    assert not hasattr(g_zero, "_flare_instantiation_flags")
    assert not hasattr(g_plain, "_flare_instantiation_flags")


def test_tp8_lean_vram_engram_without_projection_full_disables_defer_mlp_b(monkeypatch):
    """At TP8 load_engram_full=False omits projection_full, so L0/L13 must not defer mlp_b into L1/L14."""
    from dataclasses import dataclass
    from b12x.comm import pcie
    from hyperflare_recipes.components.paged_batch import Metadata
    from ignition.preparation.scratch import ScratchArena

    class _FakeDmaRuntime:
        def __init__(self, world_size: int = 8):
            self.world_size = world_size
            self.max_bytes = 256 << 20
            self.shard_capacity = 64 << 20

        def should_allreduce(self, tensor):
            return True

        def should_reduce_scatter(self, tensor):
            return True

        def should_all_gather(self, tensor):
            return True

    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDmaRuntime)
    seen_layers = []

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.pipelined_ffn = kwargs["pipelined_ffn"]
            self.pipelined_attn = kwargs["pipelined_attn"]
            self.pipelined_attn_hc = kwargs["pipelined_attn_hc"]
            self.row_shard_dma = kwargs["row_shard_dma"]
            self.kv_runtime = kwargs.get("kv_runtime")
            self.incoming_post = kwargs.get("incoming_post")
            self.defer_mlp_b = kwargs.get("defer_mlp_b")
            self.row_shard_attention = bool(self.row_shard_dma and kwargs.get("replicated_attention") is not None)
            self.p2p_kv_gather = bool(self.row_shard_attention and self.pipelined_attn_hc and self.kv_runtime is not None)
            self.kv_gather_0 = SimpleNamespace(plan=SimpleNamespace(tag=f"kv0_{index}")) if self.p2p_kv_gather else None
            self.shard_prep_plans = ()
            self.ffn_compute_plans = (SimpleNamespace(tag=f"ffn_{index}"),)
            self.boundary = kwargs["boundary"]
            self.engram = None
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: (SimpleNamespace(tag=f"attn_{index}"),))
            self.post = None if kwargs["defer_post"] else SimpleNamespace(plan=SimpleNamespace(tag=f"post_{index}"))
            self.cr_mlp_1 = SimpleNamespace(reduce=SimpleNamespace(plan=SimpleNamespace(tag=f"mlp1_{index}")))
            self.attention_hc = SimpleNamespace(plan=SimpleNamespace(tag=f"hc_{index}"))
            seen_layers.append(self)

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(decoder, "Rotary", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "AttentionIndices", lambda *a, **kw: SimpleNamespace(functional=lambda: None))
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda *a, **kw: None)

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    cfg = ds41_config.ModelConfig({**ds41_config.TEXT_GEOMETRY, **ds41_config.QUALIFIED_ENCODER_SCHEDULE}, {})
    kv_sources = set(cfg.text["kv_source_layer_ids"])
    index_sources = set(cfg.text["index_source_layer_ids"])
    engram_no_full = {"projection": object(), "weight": torch.ones(5120, dtype=torch.bfloat16)}
    layers = tuple(
        FakeLayerWeights(
            engram=engram_no_full if i in (1, 14) else None,
            attention=(
                {"compressor": object(), "index_q": object()} if i in kv_sources
                else ({"index_q": object()} if i in index_sources else {})
            ),
        )
        for i in range(40)
    )
    tokens, world = 4096, 8
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20, sources=cfg.sources,
            text={**cfg.text, "rms_norm_eps": 1e-20}, draft=SimpleNamespace(target_layers=(37, 38, 39)),
        ),
        draft=None, layers=layers, replicated_attention={i: {"tag": i} for i in range(20)},
        shard=parallel.TensorParallelShard(0, world),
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
    fake_kv_rt = SimpleNamespace(world_size=8, max_batch_size=1280, heads_per_rank=8, query_head_dim=64)
    dec = decoder.PreparedDecoder(
        weights, None, scratch, meta, None, mode="prefill",
        runtime=_FakeDmaRuntime(8), vocabulary_runtime=None, coordinator=None, session=None,
        name="dec_tp8", workspace=ScratchArena("cpu", overlap=True), kv_runtime=fake_kv_rt,
        encoder_only=False, row_shard_prefill=True, row_shard_attention=True, examples={},
    )
    assert dec.row_shard_dma is True and dec.row_shard_attention is True
    assert seen_layers[0].defer_mlp_b is False and seen_layers[13].defer_mlp_b is False
    assert seen_layers[1].incoming_post is None and seen_layers[14].incoming_post is None
    # Non-engram transitions including mla_wo layers (2, 8) get P2P KV gather with 5 * 256 = 1280 rows.
    p2p_indices = tuple(l.index for l in seen_layers if l.kv_runtime is not None)
    assert p2p_indices == (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19)
