# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 TP8 and SM89 planning, sharded embedding, row-shard alignment, and vision fallback contracts."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from hyperflare_recipes.components import (
    compressed_mla,
    dense_epilogues,
    sm89,
    varlen_attention,
    weights as weight_components,
)
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from hyperflare_recipes.recipes.deepseek41 import bootstrap, decoder, recipe


def _sm89_gpus(count: int = 8, *, free_mib: int = 46068) -> tuple[planning.Gpu, ...]:
    free_bytes = free_mib << 20
    return tuple(
        planning.Gpu(i, "NVIDIA GeForce RTX 4090 D", f"GPU-{i}", free_bytes, free_bytes, (8, 9))
        for i in range(count)
    )


def _sm120_gpus(count: int = 4, *, free_gib: int = 90) -> tuple[planning.Gpu, ...]:
    return tuple(
        planning.Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, free_gib << 30, (12, 0))
        for i in range(count)
    )


def test_tp8_sm89_planning_fits_48gb_cards_with_vision_and_dspark():
    ckpt = recipe.RECIPE.checkpoints[0]
    gpus = _sm89_gpus(8)
    assert 8 in recipe.RECIPE.ranks
    assert 8 in recipe.RECIPE.plain_ranks
    assert 8 in recipe.RECIPE.speculative_methods["dspark"].ranks
    assert 8 in recipe.RECIPE.speculative_methods["dfly2"].ranks
    assert (8, 9) in recipe.RECIPE.preparation_capabilities
    assert (8, 9) not in planning.SUPPORTED_CAPABILITIES

    params = replace(
        recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=4096,
        vocabulary_parallel_sampling=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        mla_compute_mode="auto",
        draft_quantization=replace(recipe.RECIPE.parameters.draft_quantization, markov_head_quantization="fp8"),
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    plan = planning.plan(recipe.RECIPE, ckpt, gpus, parameters=params, reserve_bytes=0)
    assert plan.world_size == 8
    assert plan.graph_bytes == 4 << 30
    assert plan.costs.state_row_bytes == 3_043_840
    assert plan.costs.page_bytes == 113_920
    assert plan.pages >= plan.minimum_pages
    assert plan.parameters.row_shard_prefill and plan.parameters.row_shard_attention
    config = bootstrap.PreparationConfig(parameters=plan.parameters, devices=tuple(range(8)))
    assert config.image_concurrency == 4
    assert config.draft_tokens == 7 and config.mtp_only
    assert config.speculative_token_capacity == 128
    assert len(config.packed_speculative_shapes) == 64
    assert bootstrap._prefill_dma_tokens(config) == 2048

    plain_params = replace(
        recipe.RECIPE.parameters,
        mla_compute_mode="auto",
        speculation=None,
    )
    plain = planning.fit(recipe.RECIPE, ckpt, gpus, parameters=plain_params, reserve_bytes=0)
    assert plain.graph_bytes == 7 << 29
    assert plain.pages > plan.pages

    # Existing TP3/TP4/TP6 SM120 graph budgets stay unchanged.
    for world in (3, 4, 6):
        assert recipe.RECIPE.ranks[world].graph_bytes == 8 << 30
        assert recipe.RECIPE.plain_ranks[world].graph_bytes == 8 << 30


def test_tp8_requires_homogeneous_ada_and_resident_vision_model():
    model = recipe.RECIPE
    ckpt = model.checkpoints[0]
    params = replace(model.parameters, mla_compute_mode="auto", row_shard_prefill=True)
    worlds = tuple(model.ranks)
    assert params.filter_world_sizes(worlds, ParameterContext(gpus=_sm89_gpus())) == (8,)
    assert 8 not in params.filter_world_sizes(worlds, ParameterContext(gpus=_sm120_gpus(8)))
    with pytest.raises(UsageError, match="homogeneous"):
        params.filter_world_sizes(worlds, ParameterContext(gpus=(*_sm89_gpus(7), *_sm120_gpus(1))))
    for gpus in (_sm89_gpus(4), _sm120_gpus(8)):
        with pytest.raises(UsageError, match="eight SM89 GPUs"):
            planning.fit(model, ckpt, gpus, parameters=params)
    for bad, message in (
        (model.parameters, "--mla-compute-mode auto"),
        (replace(params, vision=replace(params.vision, language_model_only=True)), "vision encoder"),
        (replace(params, vision=None), "MoonViT"),
        (replace(params, draft_quantization=replace(params.draft_quantization, draft_head_quantization="nvfp4")),
         "BF16 or MXFP8 draft head"),
        (replace(params, speculation=replace(params.speculation, method="dfly2", draft_tokens=5)), "DFly2"),
    ):
        with pytest.raises(UsageError, match=message):
            planning.fit(model, ckpt, _sm89_gpus(), parameters=bad)
    # SM89 TP8 accepts MXFP8 draft head quantization while still rejecting NVFP4.
    mxfp8_draft_params = replace(
        params,
        draft_quantization=replace(params.draft_quantization, draft_head_quantization="mxfp8"),
    )
    assert planning.fit(model, ckpt, _sm89_gpus(), parameters=mxfp8_draft_params, reserve_bytes=0).fits


def test_tp8_embedding_shards_reassemble_original_rows_while_tp4_replicates(monkeypatch):
    from contextlib import nullcontext

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import weights

    # Broadcast checkpoint rows so the test can use the real vocabulary and hidden dimensions on CPU.
    row = (torch.arange(5120) % 251).bfloat16()
    table = row.expand(129280, -1)
    config = SimpleNamespace(layers=0, text={"hidden_size": 5120}, vision={})
    sources = {"embed.weight": table, "norm.weight": row, "image_start": row, "vision.norm": row}
    loader = SimpleNamespace(
        _sources=sources,
        load_tensors=lambda names: tuple(sources[name] for name in names),
        load_tensor=lambda name, *, extent=None: sources[name] if extent is None else sources[name][extent],
        load_padded_tensor=lambda name, *, rows: torch.empty((rows[1] - rows[0], 5120), dtype=torch.bfloat16, device="meta"),
    )
    monkeypatch.setattr(weights, "DeepSeekWeightLoader", lambda *args, **kwargs: nullcontext(loader))
    monkeypatch.setattr(weights.ModelConfig, "load", lambda path: config)
    monkeypatch.setattr(weights, "allocated_tensor_bytes", lambda device: 0)
    for world, width, vocab_rows in ((8, 640, 16192), (4, 5120, 32320)):
        parts = []
        for rank in range(world):
            loaded = weights.ModelWeights.load(
                SimpleNamespace(metadata_path=None), torch.device("cpu"),
                shard=TensorParallelShard(rank, world), sharded_embedding=world == 8,
            )
            assert loaded.embedding.shape == (129280, width)
            assert loaded.head.shape == (vocab_rows, 5120)
            assert loaded.embedding.dtype == loaded.head.dtype == torch.bfloat16
            assert set(loaded.vision) == {"image_start", "vision.norm"}
            parts.append(loaded.embedding[129279])
        if world == 8:
            assert torch.equal(torch.cat(parts), row)
        else:
            assert all(torch.equal(part, row) for part in parts)


def test_mxfp4_source_reuse_keeps_unpadded_storage_on_sm89():
    # TP8 DeepSeek V4.1 routed experts: local intermediate = 2304 / 8 = 288.
    assert weight_components._mxfp4_source_reuse(
        2 * 288, 5120, activation_mode="a8", packing=None, n64_repack=False, sm89=True,
    ) == (True, True)
    assert weight_components._mxfp4_source_reuse(
        5120, 288, activation_mode="a8", packing=None, n64_repack=False, sm89=True,
    ) == (True, True)
    with pytest.raises(ValueError, match="32-aligned"):
        weight_components._mxfp4_source_reuse(
            5120, 272, activation_mode="a8", packing=None, n64_repack=False, sm89=True,
        )


def test_sm89_alignment_does_not_expand_mla_modes(monkeypatch):
    assert sm89.is_sm89(torch.device("cpu")) is False
    compressed_mla.validate_mla_compute_mode("auto")
    with pytest.raises(ValueError, match="MLA compute mode"):
        compressed_mla.validate_mla_compute_mode("fp8")

    monkeypatch.setattr(dense_epilogues, "is_sm89", lambda dev: True)
    monkeypatch.setattr(dense_epilogues.sm103_projection, "is_sm103", lambda dev: False)
    monkeypatch.setattr(dense_epilogues, "supports_k_alignment_64", lambda: True)
    assert dense_epilogues.should_pack_unpadded_k64(288, torch.device("cuda", 0)) is True
    assert dense_epilogues.should_pack_unpadded_k64(576, torch.device("cuda", 0)) is True


def test_sm89_fp8_loader_expands_native_and_block_scales_without_swizzling(monkeypatch):
    from hyperflare_recipes.components import block_fp8_weights as fp8
    from hyperflare_recipes.components.linear import mxfp8_scale_mma_storage

    monkeypatch.setattr(fp8, "is_sm89", lambda device: True)
    loader = object.__new__(fp8.BlockFP8WeightLoader)
    loader._session = SimpleNamespace(flush=lambda: None)
    loader.device = torch.device("cpu")
    loader.config = SimpleNamespace(
        quantization={"weight_block_size": [32, 32]},
        text={"o_lora_rank": 32, "num_attention_heads": 2, "head_dim": 32, "o_groups": 2, "hidden_size": 64},
    )
    loader._copy = lambda destination, source: destination.copy_(source)
    block_scales = torch.arange(120, 129, dtype=torch.uint8).view(1, 9)
    native_scales = torch.arange(64 * 2, dtype=torch.uint8).view(64, 2)
    loader._sources = {
        "down.weight": torch.ones((32, 288), dtype=torch.float8_e4m3fn),
        "down.scale": block_scales.view(torch.float8_e8m0fnu),
        "attn.wo_a.weight": torch.ones((64, 32), dtype=torch.float8_e4m3fn),
        "attn.wo_a.scale": torch.tensor([[117], [127]], dtype=torch.uint8).view(torch.float8_e8m0fnu),
        "attn.wo_b.weight": torch.ones((64, 64), dtype=torch.float8_e4m3fn),
        "attn.wo_b.scale": native_scales.view(torch.float8_e8m0fnu),
    }
    down = loader.load_linear_group(("down",), k_alignment=64)
    assert (down.in_features, down.padded_in_features, down.out_features) == (288, 320, 32)
    assert not down.weight.values[:, 288:].view(torch.uint8).any()
    stored = mxfp8_scale_mma_storage(down.weight.scale_mma)
    assert stored.data_ptr() == down.weight.scale_rows.data_ptr()
    assert torch.equal(stored[0, :, :9], block_scales.expand(32, -1))
    assert torch.all(stored[0, :, 9] == 127)
    wo = loader.load_attention_output("attn", (0, 64))
    assert wo.wo_a.values.shape == (32, 32, 2)
    assert torch.equal(wo.wo_a.scale_rows.view(torch.uint8)[:, 0, 0], torch.tensor([117, 127]))
    assert torch.equal(wo.wo_b.scale_rows.view(torch.uint8)[0], native_scales)
    assert wo.wo_b.scale_rows is wo.wo_b.scale_mma
    local = loader.load_attention_output("attn", (32, 64))
    assert local.wo_a.values.shape == (32, 32)
    assert torch.equal(local.wo_b.scale_rows.view(torch.uint8)[0], native_scales[:, 1:])


def test_varlen_attention_sm89_uses_torch_varlen_without_b12x_plan(monkeypatch):
    monkeypatch.setattr(varlen_attention, "is_sm89", lambda device: True)
    monkeypatch.setattr(
        varlen_attention.varlen, "plan", lambda *a, **kw: pytest.fail("SM89 must not call b12x varlen.plan")
    )

    q = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    k = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    v = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    out = torch.empty_strided((4, 2, 8), (24, 8, 1), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="SM89 varlen attention does not support"):
        varlen_attention.PreparedVarlenAttention(q, k, v, cu, out, session=None, workspace=None, name="v", window=(1, 1))
    with pytest.raises(ValueError, match="SM89 varlen attention does not support"):
        varlen_attention.PreparedVarlenAttention(
            q, k, v, cu, out, session=None, workspace=None, name="v", sink=torch.zeros(2)
        )

    attn = varlen_attention.PreparedVarlenAttention(q, k, v, cu, out, session=None, workspace=None, name="v")
    assert attn.sm89 is True
    assert attn.plan is None

    def active_rows(output, queries, keys, values, cu_q, cu_k, max_q, max_k):
        assert output.is_contiguous() and max_q == max_k == 4
        assert cu_q is cu_k
        output[:cu_q[-1]].copy_(queries[:cu_q[-1]])

    from torch.nn.attention import varlen

    monkeypatch.setattr(varlen, "varlen_attn_out", active_rows)
    cu[-1] = 3
    out.fill_(float("nan"))
    assert attn() is out
    assert torch.equal(out[:3], q[:3]) and not out[3].count_nonzero()
    monkeypatch.setattr(varlen_attention, "register_finalizer", lambda session, callback: callback())
    attn.functional(session=None)
    actual = attn(k, q, v, cu)
    assert actual.stride() == out.stride()
    assert torch.equal(actual[:3], k[:3]) and not actual[3].count_nonzero()

    # Custom softmax_scale (e.g. Gemma 4 vision softmax_scale=1.0) forwards scale=... on SM89.
    seen_scales = []

    def scaled_rows(output, queries, keys, values, cu_q, cu_k, max_q, max_k, *, scale=None):
        seen_scales.append(scale)
        output[:cu_q[-1]].copy_(queries[:cu_q[-1]])

    monkeypatch.setattr(varlen, "varlen_attn_out", scaled_rows)
    attn_unit = varlen_attention.PreparedVarlenAttention(
        q, k, v, cu, out, session=None, workspace=None, name="v_unit", softmax_scale=1.0
    )
    attn_unit()
    assert seen_scales == [1.0]

    out_contig = torch.full_like(q, float("nan"))
    attn_contig = varlen_attention.PreparedVarlenAttention(
        q, k, v, cu, out_contig, session=None, workspace=None, name="v_contig", softmax_scale=1.0
    )
    assert attn_contig() is out_contig
    assert torch.equal(out_contig[:3], q[:3]) and not out_contig[3].count_nonzero()
    assert seen_scales == [1.0, 1.0]


def test_tp8_bootstrap_collectives_and_alignment(monkeypatch):
    cfg = bootstrap.PreparationConfig(
        parameters=replace(recipe.RECIPE.parameters, mla_compute_mode="auto"), devices=tuple(range(8)),
    )
    assert len(cfg.devices) == 8

    collective = object()
    prefill = object()
    assert bootstrap._prefill_graph_collectives(
        "prefill", 128, collective=collective, prefill_collective=prefill,
        world_size=8, sm89=True, spans_hosts=False,
    ) == (prefill, None)
    assert bootstrap._prefill_graph_collectives(
        "prefill", 4096, collective=collective, prefill_collective=prefill,
        world_size=8, sm89=True, spans_hosts=False,
    ) == (prefill, None)
    assert bootstrap._prefill_graph_collectives(
        "prefill", 4096, collective=collective, prefill_collective=prefill,
        world_size=4, sm89=False, spans_hosts=False,
    ) == (prefill, collective)
    assert bootstrap._prefill_graph_collectives(
        "decode", 32, collective=collective, prefill_collective=prefill,
        world_size=8, sm89=True, spans_hosts=False,
    ) == (collective, None)

    assert decoder._row_shard_dma_alignment(8) == 512
    assert decoder._row_shard_dma_alignment(4) == 1024
    assert decoder._row_shard_dma_alignment(3) == 768

    # Vocab-parallel sampling omits draft_vocabulary and caps target vocab gather rows.
    calls = []
    marker = object()
    monkeypatch.setattr(bootstrap, "create_all_reduce_runtime", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "create_dma_all_reduce_runtime", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "create_result_broadcast_runtime", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", lambda g, d, **kw: calls.append(kw) or marker)
    vp_params = replace(cfg.parameters, vocabulary_parallel_sampling=True)
    vp_cfg = bootstrap.PreparationConfig(parameters=vp_params, devices=tuple(range(8)))
    _, _, vocab, _, draft_vocab = bootstrap._collective_runtimes(
        vp_cfg, None, None, coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()), verification_samples=256,
    )
    assert vocab is marker
    assert draft_vocab is None
    assert calls[0]["max_rows"] == vp_cfg.request_capacity


def test_tp8_sm89_1214_and_steering_sidecar_planning_and_manifest(tmp_path):
    from hashlib import sha256
    from safetensors.torch import save_file
    from ignition.parameters import ParameterScope
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.steering import SteeringSidecar
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights, annotate_deepseek41_weights
    from ignition.preparation.rebuild_manifest import Partitioned, Replicated, lookup_partition

    # Legacy overlay fields must stay retired; upstream --steering-sidecar owns runtime steering.
    assert not hasattr(recipe.RECIPE.parameters, "max_overlays")
    assert not hasattr(bootstrap.PreparationConfig, "max_overlays")

    # Upstream #428 1214 checkpoint is registered and plans cleanly on 8x SM89 with --steering-sidecar.
    ckpt_1214 = next(c for c in recipe.RECIPE.checkpoints if c.alias == "deepseek-v4.1-flash-1214")
    assert ckpt_1214.repository == "deepseek-ai/DeepSeek-V4.1-Flash-1214"

    sidecar_path = tmp_path / "warmind-1214-steering.safetensors"
    direction = torch.zeros(16, dtype=torch.bfloat16)
    direction[0] = 1.0
    save_file(
        {
            "layers.4.alpha": torch.tensor(0.75, dtype=torch.float32),
            "layers.4.direction": direction,
            "layers.4.attn_row_gain": torch.ones(16, dtype=torch.bfloat16),
        },
        str(sidecar_path),
    )
    expected_sha = sha256(sidecar_path.read_bytes()).hexdigest()

    params = replace(
        recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=4096,
        vocabulary_parallel_sampling=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        mla_compute_mode="auto",
        draft_quantization=replace(recipe.RECIPE.parameters.draft_quantization, markov_head_quantization="fp8"),
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        steering_sidecar=str(sidecar_path),
    )
    gpus = _sm89_gpus(8)
    plan = planning.plan(recipe.RECIPE, ckpt_1214, gpus, parameters=params, reserve_bytes=0)
    assert plan.world_size == 8
    assert plan.graph_bytes == 4 << 30
    assert plan.parameters.steering_sidecar == str(sidecar_path)
    ctx = ParameterContext(gpus=gpus, world_size=8, checkpoint=ckpt_1214)
    entries = dict((k, (s, v)) for k, s, v in params.manifest_parameters(ctx))
    assert entries["deepseek41.steering_sidecar_sha256"] == (ParameterScope.TARGET_WEIGHT, expected_sha)

    # Sharded TP8 embedding + replicated steering sidecar annotate cleanly together.
    sidecar = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=16)
    weights = ModelWeights(
        config=SimpleNamespace(text=dict(vocab_size=512, hidden_size=16, o_groups=16, moe_intermediate_size=256)),
        shard=TensorParallelShard(0, 8),
        embedding=torch.ones(512, 2),
        norm=torch.ones(16),
        head=torch.ones(64, 16),
        layers=(),
        draft=None,
        allocated_bytes=0,
        steering=sidecar,
    )
    annotate_deepseek41_weights(weights, lcm_shards=8)
    assert isinstance(lookup_partition(weights.embedding), Partitioned)
    assert lookup_partition(sidecar.layers[4].alpha_tensor) == Replicated()
    assert lookup_partition(sidecar.layers[4].direction) == Replicated()
    assert lookup_partition(sidecar.layers[4].attention_gain_delta) == Replicated()


def test_tp8_sm89_steering_wired_on_row_shard_dma_and_split_mhc():
    from hyperflare_recipes.recipes.deepseek41.steering import LayerSteering

    hidden = 16
    direction = torch.zeros(hidden, dtype=torch.float32)
    direction[0] = 1.0
    gain_delta = torch.zeros(hidden, dtype=torch.float32)
    gain_delta[1] = 0.5  # attention gain = 1.5 on dim 1 when scale == 1.0
    layer_steering = LayerSteering(
        alpha_tensor=torch.tensor([0.5], dtype=torch.float32),
        direction=direction,
        attention_gain_delta=gain_delta,
    )

    # 1. SM89 TP8 32-row-shard DMA prefill (tokens=512, world=8 => half=256, st=32, non-128-aligned).
    tokens, world = 512, 8
    half = tokens // 2
    st = half // world
    assert st == 32 and tokens % decoder._row_shard_dma_alignment(world) == 0

    layer = object.__new__(decoder.PreparedLayer)
    layer.steering = layer_steering
    layer.engram = None
    layer.has_image_mask = False
    layer.row_shard_dma = True
    layer.row_shard_attention = True
    layer.pipelined_attn = "full"
    layer.pipelined_attn_hc = False
    layer.defer_mlp_b = False
    layer.ffn_packed_gather = False
    layer.ffn_quantizer_plan = None
    layer.half_tokens = half
    layer.shard_tokens = st
    layer.world_size = world
    layer.shard_rows_a = torch.arange(0, st, dtype=torch.int64)
    layer.shard_rows_b = torch.arange(half, half + st, dtype=torch.int64)
    layer.shard_offset_a = 0
    layer.shard_offset_b = half
    layer.incoming_post = None
    layer.p2p_kv_gather = False

    seen_att = []
    seen_mlp = []

    def _pass_collective(tag, out_fn):
        return SimpleNamespace(
            start=lambda src, **kw: SimpleNamespace(source=src, output=out_fn(src)),
            finish=lambda pending, dep: pending.output,
        )

    layer.attention_hc = lambda src, **kw: (src, torch.zeros((st, 4)), torch.zeros((st, 4)), src[:, 0, :])
    layer.attention = SimpleNamespace(
        mode="decode",
        run_shard_qkv_q=lambda norm, **kw: (norm, torch.zeros((st, 512), dtype=torch.bfloat16), None),
        init_window_cache=lambda m, d: None,
        run_shard_mla_wo=lambda q, kv, m, sel, **kw: torch.full((st, hidden), 2.0, dtype=torch.bfloat16),
    )
    layer.cr_kv_gather_0 = _pass_collective("kv0", lambda x: x.repeat(world, 1))
    layer.cr_kv_gather_1 = _pass_collective("kv1", lambda x: x.repeat(world, 1))
    layer.ffn_hc = lambda att, r, p, c, **kw: (seen_att.append(att.clone()) or (r, p, c, att))
    layer.router_projection = lambda norm: torch.zeros((norm.shape[0], 4), dtype=torch.float32)
    layer.router = lambda logits, **kw: SimpleNamespace(
        ids=torch.zeros((logits.shape[0], 6), dtype=torch.int32),
        weights=torch.ones((logits.shape[0], 6), dtype=torch.float32),
    )
    layer.cr_ffn_vals_0 = _pass_collective("v0", lambda x: x.repeat(world, 1))
    layer.cr_ffn_meta_0 = _pass_collective("m0", lambda x: x.repeat(world, 1))
    layer.cr_ffn_vals_1 = _pass_collective("v1", lambda x: x.repeat(world, 1))
    layer.cr_ffn_meta_1 = _pass_collective("m1", lambda x: x.repeat(world, 1))
    layer.experts = lambda vals, ids, w, **kw: torch.full((vals.shape[0], hidden), 8.0, dtype=torch.bfloat16)

    class _FakeShared:
        supports_residual = True

        def __call__(self, vals, residual=None):
            if residual is not None:
                pytest.fail("residual fusion must be disabled when steering is active")
            return torch.full((vals.shape[0], hidden), 4.0, dtype=torch.bfloat16)

    layer.shared = _FakeShared()
    layer.cr_mlp_0 = SimpleNamespace(
        start=lambda src, **kw: (seen_mlp.append(src.clone()) or SimpleNamespace(output=src[:st])),
        finish=lambda pending, dep: pending.output,
    )
    layer.cr_mlp_1 = SimpleNamespace(
        start=lambda src, **kw: (seen_mlp.append(src.clone()) or SimpleNamespace(output=src[:st])),
        finish=lambda pending, dep: pending.output,
    )
    layer.post = lambda out, r, p, c: r

    # Active steering (1.0) on half A, unsteered (0.0) on half B.
    steering_scale = torch.cat([torch.ones((half, 1)), torch.zeros((half, 1))], dim=0)
    meta = SimpleNamespace(
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        steering_scale=steering_scale,
    )
    pm = (torch.zeros((st, 4)), torch.zeros((st, 4)))
    inc = (torch.zeros((st, 4, hidden), dtype=torch.bfloat16), torch.zeros((st, 4, hidden), dtype=torch.bfloat16))
    layer._run_row_shard_dma(inc, pm, meta, None, (None, None, None))

    # Half A attention (input=2.0): dim0 -> 2.0 - 0.5*2.0 = 1.0; dim1 -> 2.0 * 1.5 = 3.0; others -> 2.0.
    assert torch.allclose(seen_att[0][:, 0].float(), torch.full((st,), 1.0))
    assert torch.allclose(seen_att[0][:, 1].float(), torch.full((st,), 3.0))
    # Half B attention (scale=0.0): exact unsteered 2.0 everywhere.
    assert torch.equal(seen_att[1], torch.full((st, hidden), 2.0, dtype=torch.bfloat16))
    # Half A FFN (routed=8.0 + steered shared=4.0): dim0 -> 8 + (4 - 2) = 10.0; dim1 -> 8 + 4 = 12.0.
    assert torch.allclose(seen_mlp[0][:, 0].float(), torch.full((half,), 10.0))
    assert torch.allclose(seen_mlp[0][:, 1].float(), torch.full((half,), 12.0))
    # Half B FFN (scale=0.0): exact unsteered 8 + 4 = 12.0 everywhere.
    assert torch.equal(seen_mlp[1], torch.full((half, hidden), 12.0, dtype=torch.bfloat16))

    # 2. Split-mHC + ffn_fused_mhc + concurrent_shared decode path (Ada TP8 decode).
    dec_layer = object.__new__(decoder.PreparedLayer)
    dec_layer.steering = layer_steering
    dec_layer.engram = dec_layer.boundary = dec_layer.post = None
    dec_layer.row_shard_dma = dec_layer.row_shard_roce = dec_layer.pipelined_ffn = False
    dec_layer.pipelined_attn = None
    dec_layer.pipelined_attn_hc = False
    dec_layer.split_mhc = True
    dec_layer.defer_mlp_reduce = False
    dec_layer.has_valid_tokens = dec_layer.has_image_mask = False
    dec_layer.attn_fused_mhc = None

    dec_att_seen = []
    dec_shared_seen = []
    pending_hc = SimpleNamespace(pre_out=torch.zeros((4, 4)))
    dec_layer.attention_hc = SimpleNamespace(
        post_y_norm=lambda *a, **kw: (a[0], a[0][:, 0, :], None, None),
        start_sinkhorn=lambda *a, **kw: pending_hc,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    dec_layer.attention = lambda src, m, sel, **kw: (torch.full((4, hidden), 2.0, dtype=torch.bfloat16), None, sel)
    dec_layer.ffn_fused_mhc = lambda att, res, post, comb, *, pre_mix, dependencies=(): (
        dec_att_seen.append(att.clone()) or (res, att, None, None)
    )
    dec_layer.ffn_hc = SimpleNamespace(
        start_sinkhorn=lambda *a, **kw: pending_hc,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    dec_layer.concurrent_shared = SimpleNamespace(
        start=lambda norm, **kw: "pending-shared",
        finish=lambda pending, routed: torch.full((4, hidden), 4.0, dtype=torch.bfloat16),
    )
    dec_layer.router_projection = lambda norm: torch.zeros((4, 4), dtype=torch.float32)
    dec_layer.router = lambda logits, **kw: SimpleNamespace(
        ids=torch.zeros((4, 1), dtype=torch.int32),
        weights=torch.ones((4, 1), dtype=torch.float32),
        selected_logits=logits[:, :1],
    )
    dec_layer.experts = lambda norm, ids, w, **kw: torch.full((4, hidden), 8.0, dtype=torch.bfloat16)
    dec_layer.shared = None
    class _FakeMlpReduce:
        fused_addend = True

        def __call__(self, routed, *, addend=None, dependencies=()):
            dec_shared_seen.append(addend.clone())
            return routed + addend

    dec_layer.mlp_reduce = _FakeMlpReduce()

    dec_scale = torch.tensor([[1.0], [0.0], [1.0], [0.0]], dtype=torch.float32)
    dec_meta = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.int64), steering_scale=dec_scale)
    dec_layer._run(
        (torch.zeros((4, 4, hidden), dtype=torch.bfloat16),),
        torch.zeros((4, 4)),
        dec_meta,
        None,
        (None, None, None),
    )
    # Rows 0, 2 steered; rows 1, 3 unsteered.
    assert torch.allclose(dec_att_seen[0][[0, 2], 0].float(), torch.tensor([1.0, 1.0]))
    assert torch.allclose(dec_att_seen[0][[0, 2], 1].float(), torch.tensor([3.0, 3.0]))
    assert torch.equal(dec_att_seen[0][[1, 3]], torch.full((2, hidden), 2.0, dtype=torch.bfloat16))
    assert torch.allclose(dec_shared_seen[0][[0, 2], 0].float(), torch.tensor([2.0, 2.0]))
    assert torch.equal(dec_shared_seen[0][[1, 3]], torch.full((2, hidden), 4.0, dtype=torch.bfloat16))
