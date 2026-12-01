# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Step-5 checkpoint declarations, quantization exclusions, and cache geometry."""

import copy
import json
import os
from pathlib import Path

import pytest

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.step5.config import ModelConfig
from hyperflare_recipes.recipes.step5.frontend import prepare_frontend
from hyperflare_recipes.recipes.step5.pool import (
    PACKED_PLANE,
    ContinuationPool,
    continuation_layout,
    packed_page_layout,
    page_bytes,
    page_specs,
)


@pytest.fixture(scope="module")
def checkpoint_config():
    model = resolve("step5-preview-nvfp4")
    snapshot = Path(os.environ.get("FLARE_STEP5_SNAPSHOT", model.snapshot(Path.home() / ".cache/huggingface/hub")))
    if not (snapshot / "config.json").exists():
        pytest.skip("Step-5 checkpoint configuration is unavailable")
    return json.loads((snapshot / "config.json").read_text())


@pytest.mark.parametrize("world", [4, 8, 16])
@pytest.mark.parametrize("mtp", [False, True])
def test_declared_cache_geometry(checkpoint_config, world, mtp):
    config = ModelConfig.from_dict(checkpoint_config)
    shard = TensorParallelShard(0, world)
    config.validate_shard(shard)
    recipe = resolve("stepfun-ai/Step-5-Preview-NVFP4").recipe
    costs = recipe.costs(world, recipe.speculation if mtp else None)
    assert costs.state_row_bytes == continuation_layout(config, shard, mtp=mtp).row_bytes
    assert costs.page_bytes == page_bytes(config, shard)
    covered = []
    for rank in range(world):
        first, last, width = config.vocabulary_partition(TensorParallelShard(rank, world))
        assert width % 64 == 0
        covered.extend(range(first, last))
    assert covered == list(range(config.vocabulary))


def test_expert_precision_comes_from_metadata(checkpoint_config):
    config = ModelConfig.from_dict(checkpoint_config)
    assert config.expert_format("model.layers.3.moe") == "nvfp4"
    assert config.expert_format("model.layers.88.moe") == "bf16"
    changed = copy.deepcopy(checkpoint_config)
    changed["quantization_config"]["ignore"].append("*layers.3.moe.experts*")
    assert ModelConfig.from_dict(changed).expert_format("model.layers.3.moe") == "bf16"
    changed["quantization_config"]["ignore"].pop()
    changed["quantization_config"]["ignore"].append("*layers.3.moe.experts.0.gate_proj")
    with pytest.raises(ValueError, match="one declared weight format"):
        ModelConfig.from_dict(changed).expert_format("model.layers.3.moe")


def test_sampling_defaults():
    assert resolve("step5-preview-nvfp4").recipe.sampling_defaults.as_dict() == {
        "seed": 0, "temperature": 1., "top_p": .95, "top_k": -1, "min_p": 0., "repetition_penalty": 1.,
        "presence_penalty": 0., "frequency_penalty": 0.}


@pytest.mark.parametrize("world", [4, 8, 16])
def test_serial_expert_layers_share_scale_storage(checkpoint_config, world):
    import torch

    from hyperflare_recipes.recipes.step5.weights import Step5WeightLoader

    loader = Step5WeightLoader.__new__(Step5WeightLoader)
    loader.config = ModelConfig.from_dict(checkpoint_config)
    loader.shard = TensorParallelShard(0, world)
    loader.device = torch.device("meta")
    loader.expert_scale_compression = "csf"
    local = loader.config.text["moe_intermediate_size"] // world
    a4 = loader.expert_scale_scratch(local)
    a16 = loader.expert_scale_scratch((local + 127) // 128 * 128)
    for source, target, owner in zip(a4, a16, loader.scale_scratch, strict=True):
        assert source.is_contiguous() and target.is_contiguous()
        assert source.untyped_storage()._cdata == target.untyped_storage()._cdata == owner.untyped_storage()._cdata
        assert source.numel() <= target.numel() == owner.numel()


def test_generation_stops_at_chat_and_base_eos(tmp_path):
    from tokenizers import Tokenizer, models

    Tokenizer(models.WordLevel({"<base_eos>": 0, "<pad>": 1, "<|im_end|>": 2})).save(
        str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    assert prepare_frontend(tmp_path, eos_token_ids=[0, 1])["eos_token_ids"] == [0, 1, 2]
    assert prepare_frontend(tmp_path, eos_token_ids=[0, 2])["eos_token_ids"] == [0, 2]
    with pytest.raises(ValueError, match="EOS token IDs"):
        prepare_frontend(tmp_path, eos_token_ids=[0, 0])
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<missing>"}))
    with pytest.raises(ValueError, match="EOS marker is missing"):
        prepare_frontend(tmp_path, eos_token_ids=[0, 1])


def test_vision_text_and_draft_scratch_share_storage(checkpoint_config):
    from dataclasses import fields, is_dataclass
    import torch
    from ignition.preparation.scratch import GraphBufferPool
    from hyperflare_recipes.recipes.step5.decoder import Scratch
    from hyperflare_recipes.recipes.step5.vision import VisionScratch

    config = ModelConfig.from_dict(checkpoint_config)
    shard = TensorParallelShard(0, 4)
    pool = GraphBufferPool('meta', chunk_bytes=2 << 20)
    vision = VisionScratch.allocate(65536, shard, 'meta', buffers=pool.cursor())
    text = Scratch.allocate(config, shard, 4096, 1, 1048576, 'meta', buffers=pool.cursor())
    decode = Scratch.allocate(config, shard, 16, 16, 1048576, 'meta', buffers=pool.cursor())
    draft = Scratch.allocate(config, shard, 64, 64, 1048576, 'meta', buffers=pool.cursor())

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif is_dataclass(value):
            for field in fields(value):
                yield from tensors(getattr(value, field.name))

    owners = {t.untyped_storage()._cdata for chunks in pool.chunks.values() for t in chunks}
    footprints = []
    for execution in (vision, text, decode, draft):
        values = list(tensors(execution))
        footprints.append(sum(t.nbytes for t in values))
        assert all(t.untyped_storage()._cdata in owners for t in values)
        if execution is vision:
            stages = [[vision.hidden, vision.patches],
                      [vision.hidden, vision.projected, vision.normalized, vision.qkv, vision.query,
                       vision.key, vision.value, vision.attended],
                      [vision.hidden, vision.projected, vision.normalized, vision.mlp_up, vision.activated],
                      [vision.hidden, vision.projected, vision.reduced],
                      [vision.hidden, vision.first_input, vision.first_output, vision.second_input,
                       vision.second_output, vision.second_reduced, vision.output]]
        else:
            private = {"attention", "dense", "shared", "router_logits", "router", "experts", "partial"}
            persistent = [t for field in fields(execution) if field.name not in private
                          for t in tensors(getattr(execution, field.name))]
            stages = [persistent + list(tensors(execution.attention)),
                      persistent + list(tensors(execution.dense)),
                      persistent + [t for field in private - {"attention", "dense"}
                                    for t in tensors(getattr(execution, field))]]
        for stage in stages:
            intervals = {}
            for tensor in stage:
                start = tensor.storage_offset() * tensor.element_size()
                intervals.setdefault(tensor.untyped_storage()._cdata, []).append((start, start + tensor.nbytes))
            for ranges in intervals.values():
                ordered = sorted(ranges)
                assert all(left[1] <= right[0] for left, right in zip(ordered, ordered[1:]))
    assert vision.hidden.untyped_storage()._cdata == text.embedding.untyped_storage()._cdata
    assert (text.embedding.untyped_storage()._cdata == decode.embedding.untyped_storage()._cdata
            == draft.embedding.untyped_storage()._cdata)
    assert sum(footprints) - pool.nbytes > 400 << 20
    assert text.attention.key.dtype == text.attention.value.dtype == torch.bfloat16


@pytest.mark.parametrize("world,dcp_size", [(4, 1), (8, 1), (8, 2), (16, 1)])
def test_one_plane_kv_packing_layout_and_views(checkpoint_config, world, dcp_size):
    import torch

    config = ModelConfig.from_dict(checkpoint_config)
    shard = TensorParallelShard(0, world)
    specs = list(page_specs(config, shard, dcp_size=dcp_size))
    assert len(specs) == 1
    name, (total,) = specs[0]
    assert name == PACKED_PLANE
    assert total == page_bytes(config, shard, dcp_size=dcp_size)
    assert total % 4096 == 0
    expected_total = 1_318_912 if dcp_size == 2 else 1_224_704
    assert total == expected_total

    offsets, layout_total = packed_page_layout(config, shard, dcp_size=dcp_size)
    assert layout_total == total
    full_layers = [layer for layer in range(config.layers) if config.attention(layer).window < 0]
    assert len(full_layers) == 23
    assert len(offsets) == 23 * 3
    spans = sorted((offset, offset + nbytes) for offset, nbytes, _ in offsets.values())
    assert spans[0][0] == 0 and spans[-1][1] == total
    assert all(left[1] == right[0] and left[0] % 4096 == 0 for left, right in zip(spans, spans[1:]))

    pool = ContinuationPool.for_model(config, shard, 2, 3, "cpu", mtp=False, dcp_size=dcp_size)
    assert list(pool.pages.keys()) == [PACKED_PLANE]
    packed = pool.pages[PACKED_PLANE]
    assert packed.shape == (3, total) and packed.dtype == torch.uint8

    # Verify zero-copy strided FP8 views and non-overlapping per-layer byte placement.
    marker = 1
    for layer in full_layers:
        k = pool.cache(layer, "key")
        v = pool.cache(layer, "value")
        idx = pool.cache(layer, "index")
        assert k.dtype == v.dtype == idx.dtype == torch.float8_e4m3fn
        assert k.shape == v.shape == (3, 128, 1, 192)
        assert idx.shape == (3, 16 * dcp_size, 256)
        assert k.stride() == v.stride() == (total, 192, 192, 1)
        assert idx.stride() == (total, 256, 1)
        assert (k.untyped_storage()._cdata == v.untyped_storage()._cdata
                == idx.untyped_storage()._cdata == packed.untyped_storage()._cdata)
        for kind, view in (("key", k), ("value", v), ("index", idx)):
            offset, nbytes, _ = offsets[(layer, kind)]
            assert view.storage_offset() == offset
            view.view(torch.uint8).fill_(marker & 0xFF)
            marker += 1

    marker = 1
    for layer in full_layers:
        for kind in ("key", "value", "index"):
            offset, nbytes, _ = offsets[(layer, kind)]
            expected_byte = marker & 0xFF
            assert (packed[:, offset:offset + nbytes] == expected_byte).all()
            marker += 1


@pytest.mark.parametrize("mtp", [False, True])
def test_dcp2_declared_cache_geometry(checkpoint_config, mtp):
    from hyperflare_recipes.recipes.step5.recipe import DCP2_RANK_COSTS, RECIPE

    config = ModelConfig.from_dict(checkpoint_config)
    shard = TensorParallelShard(0, 8)
    assert (8, 2) in RECIPE.hybrid_context_parallel
    costs = DCP2_RANK_COSTS[mtp]
    assert costs.page_tokens == 256
    assert costs.page_bytes == page_bytes(config, shard, dcp_size=2) == 1_318_912
    assert costs.page_bytes % 4096 == 0
    assert costs.state_row_bytes == continuation_layout(config, shard, mtp=mtp, dcp_size=2).row_bytes


def test_dcp2_preparation_config_and_context_shards():
    import torch

    from hyperflare_recipes.recipes.step5.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.step5.dcp import ContextShards

    default_cfg = PreparationConfig()
    assert default_cfg.dcp_size == 1
    assert not default_cfg.context_parallel
    assert default_cfg.context_parallel_size == 1
    assert default_cfg.page_tokens == 128

    dcp2_cfg = PreparationConfig(dcp_size=2)
    assert dcp2_cfg.dcp_size == 2
    assert dcp2_cfg.context_parallel
    assert dcp2_cfg.context_parallel_size == 2
    assert dcp2_cfg.page_tokens == 256

    cp_cfg = PreparationConfig(context_parallel=True, context_parallel_size=2)
    assert cp_cfg.dcp_size == 2 and cp_cfg.page_tokens == 256

    with pytest.raises(ValueError, match="eight GPUs"):
        PreparationConfig(dcp_size=2, devices=(0, 1, 2, 3))
    with pytest.raises(ValueError, match="1 or 2"):
        PreparationConfig(dcp_size=4)
    with pytest.raises(ValueError, match="agree"):
        PreparationConfig(dcp_size=2, context_parallel_size=1)

    s0 = ContextShards.on(0, 2, "cpu")
    s1 = ContextShards.on(1, 2, "cpu")
    assert s0.page_tokens == s1.page_tokens == 256
    lengths = torch.tensor([0, 1, 4, 7, 8, 9, 12, 15, 16, 255, 256, 257, 8192], dtype=torch.int64)
    l0 = s0.local_tokens(lengths)
    l1 = s1.local_tokens(lengths)
    assert torch.equal(l0 + l1, lengths)
    # Verify exact causal local_positions = local_tokens(pos + 1) - 1 on edge cases (pos=-1, 3, 11, 255).
    positions = torch.tensor([-1, 3, 11, 255, 256], dtype=torch.int64)
    assert (s0.local_tokens(positions + 1) - 1).tolist() == [-1, 3, 7, 127, 128]
    assert (s1.local_tokens(positions + 1) - 1).tolist() == [-1, -1, 3, 127, 127]


def test_dcp2_scratch_allocation(checkpoint_config):
    from ignition.preparation.scratch import GraphBufferPool

    from hyperflare_recipes.recipes.step5.dcp import SLICE_ROWS
    from hyperflare_recipes.recipes.step5.decoder import Scratch

    config = ModelConfig.from_dict(checkpoint_config)
    shard = TensorParallelShard(0, 8)
    pool = GraphBufferPool("meta", chunk_bytes=2 << 20)
    prefill = Scratch.allocate(config, shard, 4096, 1, 1048576, "meta", buffers=pool.cursor(), dcp_size=2)
    assert prefill.attention.dcp_query.shape == (SLICE_ROWS, 16, 192)
    assert prefill.attention.dcp_partial.shape == (SLICE_ROWS, 16, 192)
    assert prefill.attention.dcp_lse.shape == (SLICE_ROWS, 16)
    sliced = prefill.rows(128, 1)
    assert sliced.attention.dcp_query.shape == (128, 16, 192)
    assert sliced.attention.dcp_lse.shape == (128, 16)
    full = prefill.rows(4096, 1)
    assert full.attention.dcp_query.shape == (SLICE_ROWS, 16, 192)


def test_expert_cache_preparation_config_and_identity():
    import hashlib

    from hyperflare_recipes.recipes.step5.bootstrap import (
        SECOND_CHUNK,
        VISION_CHUNK,
        PreparationConfig,
        preparation_identity,
    )

    assert PreparationConfig().expert_cache_slots is None
    assert PreparationConfig(expert_scale_compression="csf", expert_cache_slots=352).expert_cache_slots is None
    for valid_slots in (176, 264, 316):
        cfg = PreparationConfig(expert_scale_compression="csf", expert_cache_slots=valid_slots)
        assert cfg.expert_cache_slots == valid_slots

    for invalid_slots in (0, 175, 353, True):
        with pytest.raises(ValueError, match="expert_cache_slots"):
            PreparationConfig(expert_scale_compression="csf", expert_cache_slots=invalid_slots)
    with pytest.raises(ValueError, match="expert_scale_compression='csf'"):
        PreparationConfig(expert_scale_compression=None, expert_cache_slots=264)

    common = dict(
        text_config={"num_hidden_layers": 91},
        vision_config={"hidden_size": 1536},
        quantization={"quant_algo": "NVFP4"},
        headers=["h0"],
        world_size=8,
        online_mxfp8=True,
        dcp_size=1,
        shard_index=False,
        dma_pieces="1",
    )
    id_none = preparation_identity(**common, expert_cache_slots=None)
    legacy = hashlib.sha256(json.dumps({
        "config": common["text_config"], "vision": common["vision_config"],
        "quantization": common["quantization"], "headers": common["headers"],
        "world_size": common["world_size"], "online_mxfp8": common["online_mxfp8"],
        "vision_chunk": VISION_CHUNK, "second_chunk": SECOND_CHUNK,
        "dma_pieces": common["dma_pieces"], "dcp_size": common["dcp_size"],
        "shard_index": common["shard_index"], "kv_packed": True,
        "contract": "step5.graph-inputs.v4",
    }, sort_keys=True).encode()).hexdigest()
    assert id_none == legacy

    ids = [id_none, *(preparation_identity(**common, expert_cache_slots=s) for s in (316, 264, 176))]
    assert len(set(ids)) == 4


def test_expert_cache_zero_ranges_reset_and_rebuild_manifest():
    from types import SimpleNamespace
    import torch
    from b12x.moe._shared.kernels.w4a16.lru_cache import (
        GpuLruBounceWorkspace,
        GpuLruExpertCacheState,
    )
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views

    from hyperflare_recipes.components.moe import CachedRoutedExpertWeights
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.step5.weights import LayerWeights, ModelWeights

    e_global, e_slots, b_slots = 16, 12, 4
    device = torch.device("cpu")
    host_w13 = torch.ones((e_global, 4, 8), dtype=torch.int32, device=device)
    host_w2 = torch.ones((e_global, 2, 16), dtype=torch.int32, device=device)
    all_g13 = torch.ones((e_global,), dtype=torch.float32, device=device)
    all_g2 = torch.ones((e_global,), dtype=torch.float32, device=device)
    csf_s1 = torch.ones((64,), dtype=torch.uint8, device=device)
    csf_s2 = torch.ones((32,), dtype=torch.uint8, device=device)

    ws = GpuLruBounceWorkspace.allocate(
        num_experts=e_global,
        num_bounce_slots=b_slots,
        w13_expert_shape=(4, 8),
        w2_expert_shape=(2, 16),
        device=device,
    )
    state = GpuLruExpertCacheState.allocate(
        host_w13=host_w13,
        host_w2=host_w2,
        all_w13_gscale=all_g13,
        all_w2_gscale=all_g2,
        num_slots=e_slots,
        workspace=ws,
        allocate_workspace=False,
    )
    # Seed non-cold state simulating tuning/capture mutations.
    state.expert_to_slot[:e_slots].copy_(torch.arange(e_slots, dtype=torch.int32))
    state.slot_to_expert.copy_(torch.arange(e_slots, dtype=torch.int32))
    state.slot_last_used.fill_(7)
    state.step_counter.fill_(9)
    state.vram_w13_gscale.fill_(1.5)
    state.vram_w2_gscale.fill_(2.5)
    ws.miss_count.fill_(3)
    ws.bounce_expert_map[:b_slots].copy_(torch.arange(b_slots, dtype=torch.int32))
    ws.bounce_slot_to_expert.copy_(torch.arange(b_slots, dtype=torch.int32))
    ws.bounce_w13_gscale.fill_(1.25)
    ws.bounce_w2_gscale.fill_(2.25)

    cached = CachedRoutedExpertWeights(
        host_w13=host_w13,
        host_w2=host_w2,
        all_w13_gscale=all_g13,
        all_w2_gscale=all_g2,
        csf_scales=(csf_s1, csf_s2),
        vram_experts=SimpleNamespace(dummy=state.vram_w13),
        bounce_experts=SimpleNamespace(dummy=ws.bounce_w13),
        cache_state=state,
    )
    dummy = torch.zeros((2, 2), dtype=torch.bfloat16)
    layer = LayerWeights(
        qkvg=dummy, output=dummy, q_norm=dummy, k_norm=dummy,
        input_norm=dummy, post_attention_norm=dummy,
        mlp=MLPWeights(dummy, dummy), router=dummy, correction=dummy,
        experts=cached, indexer=None,
    )
    fake_host_arena = SimpleNamespace(inactive_ranges=lambda: [(1000, 1400), (4096, 8192)])
    weights = ModelWeights(
        config=SimpleNamespace(), shard=SimpleNamespace(),
        embedding=dummy, norm=dummy, head=dummy, layers=(layer,),
        allocated_bytes=0, expert_cache_slots=e_slots,
        host_weights=fake_host_arena, bounce_workspace=ws,
        mapped_host_bytes=host_w13.nbytes + host_w2.nbytes,
    )

    weights.reset_expert_caches_for_export()
    assert bool((state.expert_to_slot == -1).all())
    assert bool((state.slot_to_expert == -1).all())
    assert bool((state.slot_last_used == 0).all())
    assert int(state.step_counter.item()) == 0
    assert bool((state.vram_w13_gscale == 0).all())
    assert bool((state.vram_w2_gscale == 0).all())
    assert int(ws.miss_count.item()) == 0
    assert bool((ws.bounce_expert_map == -1).all())
    assert bool((ws.bounce_slot_to_expert == -1).all())
    assert bool((ws.bounce_w13_gscale == 0).all())
    assert bool((ws.bounce_w2_gscale == 0).all())

    zero_ranges = weights.expert_cache_zero_ranges()
    for buf in (state.vram_w13, state.vram_w2, ws.bounce_w13, ws.bounce_w2):
        assert (buf.data_ptr(), buf.nbytes) in zero_ranges
    assert (1000, 400) in zero_ranges
    assert (4096, 4096) in zero_ranges
    for meta in (
        state.expert_to_slot, state.slot_to_expert, state.slot_last_used,
        state.step_counter, state.vram_w13_gscale, state.vram_w2_gscale,
        ws.bounce_expert_map, ws.bounce_slot_to_expert,
    ):
        addr = meta.data_ptr()
        assert not any(start <= addr < start + size for start, size in zero_ranges)

    views = list(declared_views(declare_weights(
        weights, components=("embedding", "norm", "head", "draft", "vision"),
    )))
    layer_ptrs = {tensor.data_ptr() for _, _, tensor, group, _ in views if group == "layer-000"}
    for immutable in (host_w13, host_w2, all_g13, all_g2, csf_s1, csf_s2):
        assert immutable.data_ptr() in layer_ptrs
    for mutable in (
        state.vram_w13, state.vram_w2, ws.bounce_w13, ws.bounce_w2,
        state.expert_to_slot, state.slot_to_expert, state.slot_last_used,
        state.step_counter, state.vram_w13_gscale, state.vram_w2_gscale,
    ):
        assert mutable.data_ptr() not in layer_ptrs
