# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the local EXLR8 layout with real safetensors and stage geometry."""

from dataclasses import replace
import json
import struct

import pytest

from hyperflare_recipes.recipes.kimi31.exlr8_snapshot import (
    STAGES, dense_name, rewrap, stage_config, tensor_ranges, verified,
)
from .test_kimi31 import raw_config as checkpoint_config  # noqa: F401


def test_preserve_dense_bytes_and_strip_records(tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    value = torch.arange(128, dtype=torch.bfloat16).view(2, 64)
    bias = torch.tensor([0.25, -2.5], dtype=torch.float32)
    src, dst = tmp_path / "raw", tmp_path / "rewrapped"
    save_file({"proj.bf16": value, "proj.record": torch.tensor([42]), "bias": bias,
               "__pad.0": torch.zeros(11, dtype=torch.uint8), "proj.checksum": torch.tensor([1])}, src)
    header, size = rewrap(src, dst, 7)
    assert size == 264
    result = load_file(dst)
    assert header.keys() == result.keys() == {"language_model.model.layers.7.proj.weight",
                                               "language_model.model.layers.7.bias"}
    torch.testing.assert_close(result["language_model.model.layers.7.proj.weight"], value, rtol=0, atol=0)
    torch.testing.assert_close(result["language_model.model.layers.7.bias"], bias, rtol=0, atol=0)
    assert dense_name("lm_head.bf16", None) == "language_model.lm_head.weight"
    assert dense_name("embed_tokens.bf16", None) == "language_model.model.embed_tokens.weight"
    with pytest.raises(ValueError, match="SHA-256"):
        verified(src, "0" * 64)


@pytest.mark.parametrize("offsets", [[0, 3], [1, 3], [0, 6], [0, 1]])
def test_reject_invalid_tensor_bounds(tmp_path, offsets):
    header = json.dumps({"x": {"shape": [1], "dtype": "BF16", "data_offsets": offsets}}).encode()
    path = tmp_path / "raw"
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(2))
    with pytest.raises(ValueError, match="invalid range"):
        list(tensor_ranges(path))


@pytest.mark.parametrize("stage", list(STAGES))
def test_exlr8_rank_costs(checkpoint_config, tmp_path, stage):  # noqa: F811
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.kimi3.config import ModelConfig
    from hyperflare_recipes.recipes.kimi3.pool import page_bytes, continuation_layout
    from hyperflare_recipes.recipes.kimi31.recipe import RECIPE

    config = stage_config(checkpoint_config, stage, "1bc51919915100ca5275cebf967ff0bb823ad07b5e72134d365656b9436c8f27")
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "exlr8-size.json").write_text(json.dumps({"stage": stage, "dense_bytes": 1 << 30,
                                                          "packed_bytes": 4 << 30}))
    model = ModelConfig.from_dict(config)
    checkpoint = RECIPE.inspect_replacement(tmp_path, RECIPE.checkpoints[0])
    assert checkpoint.plain_ranks[8].page_bytes == page_bytes(model)
    assert checkpoint.plain_ranks[8].state_row_bytes == continuation_layout(model, 8).row_bytes
    assert checkpoint.plain_ranks[8].page_tokens == 1024
    assert (checkpoint.draft_bytes > 0) == (stage in {"back", "full"})
    first, end = STAGES[stage]
    assert len(model.layers) == end - first
    assert model.layers.count("dsa") == {
        "probe": 1, "probe-front": 1, "probe-back": 1, "probe-full": 2,
        "front": 12, "back": 12, "full": 24,
    }[stage]
    for rank in range(8):
        model.validate_shard(TensorParallelShard(rank, 8))
    with pytest.raises(ValueError, match="TP8"):
        model.validate_shard(TensorParallelShard(0, 16))

    from ignition.parameters import ParameterContext
    from ignition.errors import UsageError

    context = ParameterContext(checkpoint=checkpoint, recipe=RECIPE, world_size=8)
    from argparse import Namespace

    resolved = RECIPE.parameters.resolve(Namespace(), None, checkpoint.alias, context)
    if stage == "full":
        assert resolved.speculation.method == "dspark"
    else:
        assert resolved.speculation is None
    resolved.validate(replace(context, root=resolved))
    assert RECIPE.parameters.resolve(Namespace(no_mtp=True), None, checkpoint.alias, context).speculation is None
    if stage in {"front", "back", "probe-front", "probe-back"}:
        explicit = RECIPE.parameters.resolve(Namespace(speculative_method="dspark"), None, checkpoint.alias, context)
        with pytest.raises(UsageError, match="--no-mtp"):
            explicit.validate(replace(context, root=explicit))

        def no_fit(candidate, **_):
            assert candidate.vision and not candidate.vision.language_model_only
            assert not candidate.tiered_moe_offload.enabled
            return None

        resolved.capacity_relief_options(no_fit, replace(context, root=resolved))
    plain = replace(RECIPE.parameters, speculation=None)
    plain.validate(context)
    smaller = replace(context, world_size=4)
    if stage.startswith("probe"):
        four = checkpoint.plain_ranks[4]
        assert four.page_bytes == page_bytes(model)
        assert four.page_tokens == 512
        assert four.state_row_bytes == continuation_layout(model, 4).row_bytes
        for rank in range(4):
            model.validate_shard(TensorParallelShard(rank, 4))
        plain.validate(smaller)
    else:
        assert 4 not in checkpoint.plain_ranks
        with pytest.raises(UsageError, match="TP8"):
            plain.validate(smaller)
        with pytest.raises(ValueError, match="TP8"):
            model.validate_shard(TensorParallelShard(0, 4))
    if stage in {"front", "back", "probe-front", "probe-back"}:
        with pytest.raises(UsageError, match="--no-mtp"):
            RECIPE.parameters.validate(context)
        with pytest.raises(UsageError, match="full-row"):
            replace(plain, prompt_logprobs=replace(plain.prompt_logprobs, enabled=True)).validate(context)


@pytest.mark.parametrize("prefix", ["", "probe-"])
def test_paired_cache_addressing(checkpoint_config, prefix):  # noqa: F811
    from hyperflare_recipes.recipes.kimi3.config import ModelConfig
    from hyperflare_recipes.recipes.kimi3.pool import continuation_layout, page_specs

    def geometry(role):
        raw = stage_config(checkpoint_config, prefix + role,
                           "1bc51919915100ca5275cebf967ff0bb823ad07b5e72134d365656b9436c8f27")
        model = ModelConfig.from_dict(raw)
        layout = continuation_layout(model, 8)
        return (layout.row_bytes, layout.snapshot_capacity(), layout.region("consumed_tokens").offset,
                layout.region("last_hidden").offset, [shape for _, shape in page_specs(model)])

    assert geometry("front") == geometry("back")


def test_exlr8_graph_capacities():
    from hyperflare_recipes.components.maintenance import MAINTENANCE_CAPACITIES
    from hyperflare_recipes.recipes.kimi3.config import generation_capacities
    from ignition.components.capacity import batch_capacities, prefill_capacities

    for n in (128, 256, 2048):
        for c in (1, 4, 12, 32, 64):
            default = prefill_capacities(n), batch_capacities(c)
            assert generation_capacities(n, c, "exl3", None) == default
            sizes, batches = generation_capacities(n, c, "exlr8", None)
            short = {b for b in (8, 16, 32, 64, 128, 192) if b <= n}
            assert sizes == tuple(sorted(short | set(default[0])))
            assert sizes[-1] == n
            expected = set(default[1]) | {b for b in (12, 24) if b < default[1][-1]}
            assert batches == tuple(sorted(expected))
            assert set(batches) <= MAINTENANCE_CAPACITIES
            assert batches[-1] == default[1][-1]

    class Selection:
        batches = (8, 32)

        def prefill_capacities(self, chunk):
            return (chunk,)

    assert generation_capacities(2048, 32, "exlr8", Selection()) == ((2048,), (8, 32))


def test_terminal_capacities_allow_a_short_middle_chunk_on_both_sides():
    from hyperflare_recipes.components.prompt_logprobs import prefill_variants
    from hyperflare_recipes.recipes.kimi3.bootstrap import _terminal_capacities
    from hyperflare_recipes.recipes.kimi3.config import generation_capacities

    sizes, _ = generation_capacities(2048, 32, "exlr8", None)
    ordinary = {512, 1024, 1536, 2048}
    assert _terminal_capacities({}, sizes, has_terminal_op=True) == ordinary
    for stage in STAGES:
        text = {"quantization_config": {"quant_method": "exlr8", "stage": stage}}
        terminal = _terminal_capacities(text, sizes, has_terminal_op=True)
        assert _terminal_capacities(text, sizes, has_terminal_op=False) == set()
        assert _terminal_capacities(text, (8, 128), has_terminal_op=True) == set()
        assert prefill_variants("prefill", 192, terminal) == (("prefill", True),)
        if stage in {"front", "back", "probe-front", "probe-back"}:
            assert terminal == ordinary | {256}
            assert prefill_variants("prefill", 256, terminal) == (
                ("prefill", False), ("terminal_prefill", True))
        else:
            assert terminal == ordinary


def test_front_prefill_reuses_only_the_rows_each_graph_writes():
    from types import SimpleNamespace

    import torch

    from hyperflare_recipes.recipes.kimi31.partition import Boundary

    config = {"attn_res_block_size": 12, "hidden_size": 16,
              "quantization_config": {"quant_method": "exlr8", "stage": "front"}}
    requests = SimpleNamespace(pending_token=torch.arange(8))
    buffers = {}

    def allocate(name, tokens, mode="prefill", rows=1, capacity=64):
        return Boundary.allocate(config, buffers, name, mode, rows, tokens, requests,
                                 prompt_capacity=capacity)

    for name, tokens in [("prefill64", 64), ("terminal_prefill8", 8), ("prefill32", 32)]:
        out = allocate(name, tokens)
        assert out.bindings(name)[1][0].buffer_name == "pipeline_out_prefill_rows"
        storage, = buffers.values()
        assert storage.shape == (1, 64, 80)
        assert out.data.data_ptr() == storage.data_ptr()
        assert out.data.shape == (tokens, 5, 16)
        tail = storage[:, tokens:].clone()
        blocks = torch.full((tokens, 4, 16), tokens, dtype=torch.bfloat16)
        out.publish(blocks[:, 0], blocks, blocks[:, 1])
        assert torch.all(storage[:, :tokens, :-16] == tokens)
        assert torch.all(storage[:, :tokens, -16:] == 2 * tokens)
        assert torch.equal(storage[:, tokens:], tail)
    assert allocate("decode8", 8, "decode", 8).data.data_ptr() != storage.data_ptr()
    with pytest.raises(ValueError, match="one request"):
        allocate("short", 8, rows=2)
    with pytest.raises(ValueError, match="capacity"):
        allocate("large", 65)
    with pytest.raises(ValueError, match="layout"):
        allocate("mismatch", 32, capacity=32)


def test_only_paired_ada_ranks_use_wide_route_and_index_blocks():
    from hyperflare_recipes.recipes.kimi3.bootstrap import _stage_prefill_rows

    quant = {"quant_method": "exlr8", "stage": "front"}
    for stage in ("front", "back", "probe-front", "probe-back"):
        assert _stage_prefill_rows(dict(quant, stage=stage), 8, (8, 9)) == (1024, 128)
    for stage in ("full", "probe", "probe-full"):
        assert _stage_prefill_rows(dict(quant, stage=stage), 8, (8, 9)) == (256, 64)
    assert _stage_prefill_rows(quant, 4, (8, 9)) == (256, 64)
    assert _stage_prefill_rows(quant, 8, (12, 0)) == (256, 64)
    assert _stage_prefill_rows({"quant_method": "exl3"}, 8, (8, 9)) == (256, 64)
    assert _stage_prefill_rows({"quant_method": "exl3"}, 16, (12, 0)) == (1024, 128)
    assert _stage_prefill_rows({}, 8, (8, 9)) == (1024, 128)
