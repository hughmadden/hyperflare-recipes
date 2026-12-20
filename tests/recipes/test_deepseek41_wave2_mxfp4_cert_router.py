# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU coverage for DeepSeek V4.1 Wave 2 MXFP4 draft, certified LM head, and fused router."""

from __future__ import annotations

import ast
import gc
import math
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch


def _sm12_gpus(capability, count=4):
    from ignition import planning

    return tuple(
        planning.Gpu(i, "GPU", f"GPU-{i}", 96 << 30, 90 << 30, capability)
        for i in range(count)
    )


def _mxfp8_weight(rows: int, columns: int, *, scale_rows: bool = True, seed: int = 0):
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(rows, columns, generator=generator).to(torch.float8_e4m3fn)
    scales = torch.randint(
        118, 132, (rows, columns // 32), generator=generator, dtype=torch.int32
    ).to(torch.uint8).view(torch.float8_e8m0fnu)
    scale_view = scales.reshape(1, rows, columns // 32)
    if scale_rows:
        rows_obj = MXFP8Rows(values, scale_view, scale_view)
    else:
        rows_obj = MXFP8Rows(values, None, scale_view)
    return MXFP8LinearWeight(rows_obj, columns, columns, rows)


def _mxfp4_weights_identical(left, right):
    assert torch.equal(left.values, right.values)
    assert torch.equal(left.scale_mma.view(torch.uint8), right.scale_mma.view(torch.uint8))
    assert left.in_features == right.in_features
    assert left.out_features == right.out_features


def _naive_e_amax_reconstruction(weight: torch.Tensor):
    blocks = weight.float().reshape(weight.shape[0], weight.shape[1] // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    positive = amax > 0
    ratio = (amax / 6.0).clamp_min(2.0 ** -127)
    exponent = torch.where(
        positive,
        (torch.ceil(torch.log2(ratio)) + 127).clamp(0, 254),
        torch.zeros_like(amax),
    )
    scale = torch.exp2(exponent - 127.0)
    bounds = torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0))
    levels = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
    codes = torch.bucketize((blocks / scale.unsqueeze(-1)).abs(), bounds, out_int32=True)
    reconstruction = torch.where(
        blocks < 0, -levels[codes.long()], levels[codes.long()]
    ) * scale.unsqueeze(-1)
    return blocks, reconstruction, exponent


def _cert_context_mapping(rows, **overrides):
    """Complete ten-key certified sampling context accepted by strict ``Mapping`` callers."""
    context = {
        "temperature": torch.zeros(rows, dtype=torch.float32),
        "seeds": torch.zeros(rows, dtype=torch.int64),
        "positions": torch.zeros(rows, dtype=torch.int64),
        "top_p": torch.ones(rows, dtype=torch.float32),
        "top_k": torch.zeros(rows, dtype=torch.int32),
        "min_p": torch.zeros(rows, dtype=torch.float32),
        "has_penalties": torch.zeros(rows, dtype=torch.bool),
        "grammar_enabled": torch.zeros(rows, dtype=torch.bool),
        "logprobs_requested": torch.zeros(rows, dtype=torch.bool),
        "needs_full_z": torch.zeros(rows, dtype=torch.bool),
        "cert_sampled": True,
    }
    context.update(overrides)
    return context


def _reference_mul32(left, right):
    """Independent unsigned 32x32->64 multiplication returning low/high uint32 limbs."""
    mask = 0xFFFFFFFF
    left = left & mask
    right = right & mask
    left_lo = left & 0xFFFF
    left_hi = (left >> 16) & 0xFFFF
    right_lo = right & 0xFFFF
    right_hi = (right >> 16) & 0xFFFF
    low_lo = left_lo * right_lo
    cross = left_lo * right_hi + left_hi * right_lo + (low_lo >> 16)
    low = (low_lo & 0xFFFF) | ((cross & 0xFFFF) << 16)
    high = left_hi * right_hi + (cross >> 16)
    return low & mask, high & mask


def _independent_gumbel_noise(seeds, positions, token_ids):
    """Pure-Torch Philox4x32-10 Gumbel noise reference for dense sampling checks."""
    seeds_t = torch.as_tensor(seeds, dtype=torch.int64)
    positions_t = torch.as_tensor(positions, dtype=torch.int64)
    tokens_t = torch.as_tensor(token_ids, dtype=torch.int64)
    seed, position, token = torch.broadcast_tensors(seeds_t, positions_t, tokens_t)
    mask = 0xFFFFFFFF
    key0 = seed & mask
    key1 = (seed >> 32) & mask
    c0 = token & mask
    c1 = position & mask
    c2 = (position >> 32) & mask
    c3 = torch.full_like(c0, 0x47554D42)
    for _ in range(10):
        low0, high0 = _reference_mul32(c0, 0xD2511F53)
        low1, high1 = _reference_mul32(c2, 0xCD9E8D57)
        c0, c1, c2, c3 = (
            (high1 ^ c1 ^ key0) & mask,
            low1,
            (high0 ^ c3 ^ key1) & mask,
            low0,
        )
        key0 = (key0 + 0x9E3779B9) & mask
        key1 = (key1 + 0xBB67AE85) & mask
    bits = c0 & mask
    uniform = (
        (bits >> 16).to(torch.float32) * 65536.0
        + (bits & 0xFFFF).to(torch.float32)
        + 0.5
    ) * 2.3283064365386963e-10
    uniform = torch.clamp(uniform, max=0.9999999403953552)
    return -torch.log(-torch.log1p(-uniform))


def _install_certified_head_fakes(monkeypatch, *, coarse_fn=None, remote_bad=False):
    """Install CPU-only coarse-projection/BF16-GEMV/gather stand-ins and collect call traces."""
    from hyperflare_recipes.components import vocabulary

    records = {
        "coarse": [],
        "gemv": [],
        "gemv_tiles": [],
        "gather": [],
        "remote_bad": [bool(remote_bad)],
    }

    class _FakeQuantizedProjection:
        def __init__(self, source_arg, coarse_weight, output, *, session=None, name="",
                     workspace=None, activation_mode=None, **kwargs):
            self.source_arg = source_arg
            self.weight = coarse_weight
            self.output = output
            self.name = name
            self.activation_mode = activation_mode
            self.plan = SimpleNamespace(name=name)
            records["coarse"].append(
                ("init", tuple(source_arg.shape), tuple(output.shape), output.dtype, activation_mode)
            )

        def functional(self, **kwargs):
            self.output = None
            return self

        def __call__(self, source_arg):
            if coarse_fn is None:
                value = source_arg.float() @ self.weight.float().T
            else:
                value = coarse_fn(source_arg, self.weight, self.output)
            value = value.to(torch.float32)
            records["coarse"].append(("call", tuple(source_arg.shape), tuple(value.shape)))
            if self.output is not None:
                self.output.copy_(value)
                return self.output
            return value

    class _FakeGather:
        def __init__(self, source_arg, output, *, runtime=None, session=None, coordinator=None,
                     name="", **kwargs):
            self.output = output
            self.runtime = runtime
            self.source_shape = tuple(source_arg.shape)
            self.output_shape = tuple(output.shape)
            records["gather"].append(("init", self.source_shape, self.output_shape))

        def functional(self, **kwargs):
            return self

        def __call__(self, source_arg, output=None):
            out = self.output if output is None else output
            cols = int(source_arg.shape[1])
            world = int(out.shape[1]) // cols
            view = out.view(source_arg.shape[0], world, cols)
            view.zero_()
            view[:, :, 0].fill_(-float("inf"))
            view[:, 0, :].copy_(source_arg)
            if records["remote_bad"][0] and world > 1:
                view[:, 1, 1].fill_(1.0)
            records["gather"].append(("call", tuple(source_arg.shape), tuple(out.shape)))
            return out

    class _FakeGemv:
        def query_from_call(self, source_arg, weight_arg, out=None, cta_mask=None):
            records["gemv"].append(
                ("query", tuple(source_arg.shape), tuple(weight_arg.shape), tuple(out.shape),
                 tuple(cta_mask.shape), cta_mask.dtype)
            )
            return SimpleNamespace(cta_mask=cta_mask)

        def plan(self, query):
            records["gemv"].append(("plan",))
            return SimpleNamespace()

        def bf16_gemv_masked(self, source_arg, weight_arg, cta_mask, *, out=None, plan=None,
                             flags=None):
            from torch.fx.experimental.proxy_tensor import get_proxy_mode

            true = source_arg.float() @ weight_arg.float().T
            tile_mask = cta_mask.to(torch.bool).repeat_interleave(vocabulary.CERT_TILE_N)
            out.copy_(torch.where(tile_mask[None, :], true, torch.full_like(true, -float("inf"))))
            if get_proxy_mode() is None and not torch.compiler.is_compiling():
                active = int(cta_mask.sum().item())
                records["gemv"].append(("gemv", active, tuple(out.shape), flags is not None))
                records["gemv_tiles"].append((active, int(cta_mask.numel())))
            return out

    fake_gemv = _FakeGemv()
    monkeypatch.setattr(vocabulary, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(vocabulary, "PreparedAllGather", _FakeGather)
    monkeypatch.setattr(vocabulary, "bf16_gemv", fake_gemv)
    return records


def _build_certified_head(
    monkeypatch,
    *,
    rows,
    local_vocab=1024,
    hidden=64,
    weight=None,
    source=None,
    bounds=None,
    coarse_fn=None,
    runtime=None,
    gather=False,
    vocab_offset=0,
    logical_vocab_size=None,
    cert_sampled=True,
    remote_bad=False,
    seed=0,
):
    from hyperflare_recipes.components import vocabulary

    records = _install_certified_head_fakes(
        monkeypatch, coarse_fn=coarse_fn, remote_bad=remote_bad
    )
    if source is None:
        generator = torch.Generator().manual_seed(seed)
        source = torch.randn(rows, hidden, generator=generator).bfloat16()
    if weight is None:
        generator = torch.Generator().manual_seed(seed + 1)
        weight = torch.randn(local_vocab, hidden, generator=generator).bfloat16()
    if bounds is None:
        bounds = torch.zeros(local_vocab, dtype=torch.float32)
    local_output = torch.empty(rows, local_vocab, dtype=torch.float32)
    output = torch.empty(rows, local_vocab, dtype=torch.float32)
    head = vocabulary.PreparedCertifiedVocabularyHead(
        source,
        weight,
        weight if coarse_fn is None else object(),
        bounds,
        local_output,
        output,
        runtime=runtime,
        session=None,
        coordinator=None,
        name="head",
        gather=gather,
        cert_sampled=cert_sampled,
        vocab_offset=vocab_offset,
        logical_vocab_size=logical_vocab_size,
    )
    return SimpleNamespace(
        head=head,
        source=source,
        weight=weight,
        bounds=bounds,
        dense=source.float() @ weight.float().T,
        records=records,
        local_output=local_output,
    )


def _install_fused_router_fake_compiler(monkeypatch, runner_factory=None):
    """Install an SM121-capable fake fused-router compiler and return compiled call log."""
    from hyperflare_recipes.components import moe

    compiled = []

    def _compile(*args, **kwargs):
        compiled.append((args, kwargs))
        if runner_factory is not None:
            return runner_factory()
        return SimpleNamespace(split_k=2, n_blocks=2)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 1))
    monkeypatch.setattr(torch.cuda, "current_device", lambda *a, **k: 0)
    monkeypatch.setattr(
        moe, "_fused_router_topk", SimpleNamespace(compile_fused_router_topk=_compile)
    )
    return compiled


def _make_prepared_fused_router(monkeypatch, *, session, tokens=4, hidden=64, experts=8, top_k=2,
                                runner_factory=None):
    """Construct one real PreparedFusedRouterTopK inside FakeTensorMode."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import moe

    compiled = _install_fused_router_fake_compiler(monkeypatch, runner_factory=runner_factory)
    with FakeTensorMode():
        device = torch.device("cuda", 0)
        normalized = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        weight = torch.zeros((experts, hidden), dtype=torch.bfloat16, device=device)
        logits = torch.zeros((tokens, experts), dtype=torch.float32, device=device)
        scratch = moe.RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k)
        head = moe.PreparedFusedRouterTopK(
            normalized,
            weight,
            logits,
            scratch,
            session=session,
            name="router",
            top_k=top_k,
        )
    return head, normalized, compiled


def _align_up_reference(value, alignment):
    return ((value + alignment - 1) // alignment) * alignment


def _mxfp4_matrix_bytes_reference(rows, cols):
    return rows * (cols // 2) + _align_up_reference(rows, 128) * _align_up_reference(cols // 32, 4)


def _mxfp8_matrix_bytes_reference(rows, cols):
    return (
        rows * cols
        + _align_up_reference(rows, 128) * _align_up_reference(cols // 32, 4)
        + rows * (cols // 32)
    )


def _nvfp4_head_bytes_reference(rows, cols):
    return (
        rows * (cols // 2)
        + _align_up_reference(rows, 128) * _align_up_reference(cols // 16, 4)
        + 4
    )


# ---------------------------------------------------------------------------
# Item 3: L3-MSE MXFP4 drafter
# ---------------------------------------------------------------------------


def test_item3_mxfp4_draft_head_and_projection_chunk_invariance():
    from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
    from hyperflare_recipes.components.vocabulary import (
        MXFP4GroupedOutputWeight,
        mxfp4_draft_head,
        mxfp4_draft_projection,
        mxfp4_draft_wo_output,
    )

    torch.manual_seed(41)
    weight = (torch.randn(128, 128) * 3.0).bfloat16()
    head_small = mxfp4_draft_head(weight, rows_per_chunk=16)
    head_full = mxfp4_draft_head(weight, rows_per_chunk=128)
    _mxfp4_weights_identical(head_small, head_full)

    projection_small = mxfp4_draft_projection(weight, rows_per_chunk=16)
    projection_full = mxfp4_draft_projection(weight, rows_per_chunk=128)
    _mxfp4_weights_identical(projection_small, projection_full)

    mx_scale_rows = _mxfp8_weight(128, 128, scale_rows=True, seed=7)
    mx_scale_mma = _mxfp8_weight(128, 128, scale_rows=False, seed=7)
    proj_scale_rows = mxfp4_draft_projection(mx_scale_rows, rows_per_chunk=16)
    proj_scale_max = mxfp4_draft_projection(mx_scale_rows, rows_per_chunk=128)
    _mxfp4_weights_identical(proj_scale_rows, proj_scale_max)
    proj_scale_mma = mxfp4_draft_projection(mx_scale_mma, rows_per_chunk=128)
    _mxfp4_weights_identical(proj_scale_rows, proj_scale_mma)

    block_values = torch.randn(128, 128).to(torch.float8_e4m3fn)
    block_scales = torch.full((1, 1), 0.25, dtype=torch.float32)
    block_weight = BlockFP8Weight(block_values, block_scales)
    proj_block_small = mxfp4_draft_projection(block_weight, rows_per_chunk=16)
    proj_block_full = mxfp4_draft_projection(block_weight, rows_per_chunk=128)
    _mxfp4_weights_identical(proj_block_small, proj_block_full)

    wo_a = (torch.randn(128, 128) * 2.0).bfloat16()
    wo_b = (torch.randn(128, 128) * 2.0).bfloat16()
    output_weight = {"wo_a": wo_a, "wo_b": wo_b, "groups": 2}
    grouped_small = mxfp4_draft_wo_output(output_weight, rows_per_chunk=16)
    grouped_full = mxfp4_draft_wo_output(output_weight, rows_per_chunk=128)
    assert isinstance(grouped_small, MXFP4GroupedOutputWeight)
    assert grouped_small.groups == grouped_full.groups == 2
    assert grouped_small.group_width == grouped_full.group_width == 128
    assert grouped_small.rank == grouped_full.rank == 64
    assert grouped_small.hidden == grouped_full.hidden == 128
    for left, right in zip(grouped_small.wo_a, grouped_full.wo_a, strict=True):
        _mxfp4_weights_identical(left, right)
    _mxfp4_weights_identical(grouped_small.wo_b, grouped_full.wo_b)


def test_item3_l3_mse_strictly_leq_naive_amax_error():
    from hyperflare_recipes.components.vocabulary import (
        dequantize_mxfp4_weight,
        mxfp4_draft_projection,
    )

    torch.manual_seed(1729)
    gaussian = (torch.randn(128, 128) * 4.0).bfloat16()
    outliers = (torch.randn(128, 128) * 2.0).bfloat16()
    outliers[:, ::32] *= 35.0
    outliers[:8] *= 12.0

    for name, weight in (("gaussian", gaussian), ("outliers", outliers)):
        quantized = mxfp4_draft_projection(weight, rows_per_chunk=32)
        raw_scales = quantized.scale_mma.view(torch.uint8)
        assert not bool((raw_scales == 255).any()), f"{name} produced a 255 UE8M0 byte"
        dequantized = dequantize_mxfp4_weight(quantized)
        blocks, naive, _ = _naive_e_amax_reconstruction(weight)
        new_blocks = dequantized.reshape(blocks.shape)
        new_l2 = (blocks - new_blocks).square().sum(dim=-1).sqrt()
        naive_l2 = (blocks - naive).square().sum(dim=-1).sqrt()
        assert bool((new_l2 <= naive_l2 + 1e-6).all()), f"{name} block exceeded naive L2 error"
        if name == "outliers":
            assert bool((new_l2 < naive_l2).any())
            assert new_l2.square().mean() < naive_l2.square().mean()


def test_item3_annotate_deepseek41_weights_covers_mxfp4_draft_partitions():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.vocabulary import (
        MXFP4GroupedOutputWeight,
        mxfp4_draft_projection,
    )
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.deepseek41.weights import (
        DSparkWeights,
        ExpertWeights,
        LayerWeights,
        ModelWeights,
        annotate_deepseek41_weights,
    )
    from ignition.preparation.rebuild_manifest import (
        Opaque,
        Partitioned,
        Replicated,
        lookup_partition,
    )

    torch.manual_seed(2026)
    shard = TensorParallelShard(0, 3)
    hidden = 384
    groups = 3
    group_width = 128
    rank = 128
    intermediate = 384
    vocab = 256
    qkv_a = mxfp4_draft_projection(torch.randn(hidden, hidden).bfloat16())
    q_b = mxfp4_draft_projection(torch.randn(hidden, hidden).bfloat16())
    wo_a = tuple(
        mxfp4_draft_projection(torch.randn(rank, group_width).bfloat16()) for _ in range(groups)
    )
    wo_b = mxfp4_draft_projection(torch.randn(hidden, groups * rank).bfloat16())
    grouped_output = MXFP4GroupedOutputWeight(wo_a, wo_b, groups, group_width, rank, hidden)
    gate_up = mxfp4_draft_projection(torch.randn(hidden, hidden).bfloat16())
    down = mxfp4_draft_projection(torch.randn(intermediate, hidden).bfloat16())
    attention = {
        "qkv_a": qkv_a,
        "q_b": q_b,
        "output": grouped_output,
        "q_norm": torch.ones(hidden),
        "kv_norm": torch.ones(hidden),
        "sink": torch.ones(64),
    }
    shared = MLPWeights(gate_up=gate_up, down=down)
    experts = ExpertWeights(
        router=torch.ones(4, hidden),
        correction=torch.ones(4),
        experts=SimpleNamespace(),
        shared=shared,
    )
    residual = {"hc": torch.ones(4)}
    draft_layer = LayerWeights(attention=attention, experts=experts, residual=residual, engram=None)
    main_projection = mxfp4_draft_projection(torch.randn(hidden, hidden).bfloat16())
    draft_head = mxfp4_draft_projection(torch.randn(vocab, hidden).bfloat16())
    draft = DSparkWeights(
        layers=(draft_layer,),
        main_projection=main_projection,
        context_kv=None,
        main_norm=torch.ones(hidden),
        norm=torch.ones(hidden),
        markov_embedding=torch.ones(vocab, 16),
        markov_head=torch.ones(vocab, hidden),
        confidence_head=None,
        draft_head=draft_head,
    )
    head = torch.randn(vocab, hidden).bfloat16()
    coarse = _mxfp8_weight(vocab, hidden, scale_rows=True, seed=13)
    bounds = torch.ones(vocab, dtype=torch.float32)
    config = SimpleNamespace(
        text={
            "vocab_size": vocab * 3,
            "hidden_size": hidden,
            "o_groups": groups,
            "o_lora_rank": rank,
            "moe_intermediate_size": intermediate,
            "n_routed_experts": 4,
            "rms_norm_eps": 1e-6,
        },
        quantization={"weight_block_size": [32, 32]},
    )
    weights = ModelWeights(
        config=config,
        shard=shard,
        embedding=torch.ones(vocab * 3, hidden // 3),
        norm=torch.ones(hidden),
        head=head,
        layers=(),
        draft=draft,
        allocated_bytes=0,
        certified_head_coarse=coarse,
        certified_head_bounds=bounds,
    )
    annotate_deepseek41_weights(weights, lcm_shards=12)

    seen = set()
    missing = []

    def walk(value, path):
        if isinstance(value, torch.Tensor):
            if id(value) in seen:
                return
            seen.add(id(value))
            spec = lookup_partition(value)
            if spec is None:
                missing.append(path)
            else:
                assert isinstance(spec, (Replicated, Partitioned, Opaque)), path
            return
        if value is None or isinstance(value, (str, int, float, bool)):
            return
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, f"{path}.{key}")
            return
        if isinstance(value, (tuple, list)):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")
            return
        fields = getattr(value, "__dataclass_fields__", None)
        if fields is not None:
            for name in fields:
                walk(getattr(value, name), f"{path}.{name}")
            return
        if hasattr(value, "values") and hasattr(value, "scale_mma"):
            walk(value.values, path + ".values")
            walk(value.scale_mma, path + ".scale_mma")

    walk(weights.draft, "draft")
    walk(weights.certified_head_coarse, "certified_head_coarse")
    walk(weights.certified_head_bounds, "certified_head_bounds")
    walk(weights.head, "head")
    walk(weights.embedding, "embedding")
    walk(weights.norm, "norm")
    assert missing == []
    assert len(seen) >= 30
    assert isinstance(lookup_partition(weights.certified_head_bounds), Partitioned)
    assert isinstance(lookup_partition(weights.certified_head_coarse.weight.values), Partitioned)


def test_item3_sm89_and_non_sm12x_fail_closed_for_mxfp4_draft(monkeypatch, tmp_path):
    from hyperflare_recipes.components import model as model_component
    from hyperflare_recipes.recipes.deepseek41 import bootstrap
    from hyperflare_recipes.recipes.deepseek41 import trellismx
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    base = RECIPE.parameters
    variants = [
        replace(
            base,
            draft_quantization=replace(base.draft_quantization, draft_body_quantization=body),
        )
        for body in ("mxfp4-shared", "mxfp4", "mxfp4-full")
    ] + [
        replace(
            base,
            draft_quantization=replace(base.draft_quantization, draft_head_quantization="mxfp4"),
        )
    ]
    invalid_caps = ((8, 9), (10, 3), (9, 0), (12, 2))
    for capability in invalid_caps:
        count = 8 if capability == (8, 9) else 4
        for parameters in variants:
            context = ParameterContext(
                gpus=_sm12_gpus(capability, count),
                world_size=count,
                checkpoint=RECIPE.checkpoints[0],
            )
            with pytest.raises(UsageError, match="MXFP4 DSpark draft quantization"):
                parameters.validate(context)
            with pytest.raises(ValueError, match="MXFP4 DSpark draft quantization"):
                bootstrap.PreparationConfig(
                    parameters=parameters,
                    devices=tuple(range(count)),
                    preparation_capabilities=(capability,),
                    is_sm121=(capability == (12, 1)),
                )

    monkeypatch.setattr(
        bootstrap,
        "inspect_indexed_checkpoint",
        lambda snapshot: SimpleNamespace(
            metadata_path=Path(snapshot), snapshot=Path(snapshot)
        ),
    )
    monkeypatch.setattr(
        model_component, "validate_max_position_embeddings", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(bootstrap.torch.cuda, "set_device", lambda *args, **kwargs: None)
    monkeypatch.setattr(bootstrap.core_snapshot, "current_lcm_shards", lambda: None)
    for capability in invalid_caps:
        count = 8 if capability == (8, 9) else 4
        monkeypatch.setattr(
            bootstrap, "is_sm89", lambda device, cap=capability: cap == (8, 9)
        )
        monkeypatch.setattr(
            bootstrap.torch.cuda,
            "get_device_capability",
            lambda *args, cap=capability, **kwargs: cap,
        )
        config = SimpleNamespace(
            sm103=None,
            devices=tuple(range(count)),
            lcm_shards=None,
            policy=None,
            context=1048576,
            preparation_capabilities=(capability,),
            draft_body_quantization="mxfp4-shared",
            draft_head_quantization=None,
        )
        for body, head in (("mxfp4-shared", None), (None, "mxfp4")):
            config.draft_body_quantization = body
            config.draft_head_quantization = head
            with pytest.raises(ValueError, match="MXFP4 DSpark draft quantization"):
                bootstrap._prepare_rank_impl(
                    str(tmp_path), config, rank=0, group=None, core_storage=object()
                )

    class _PassedDeviceCheck(RuntimeError):
        pass

    for capability in ((12, 1), (12, 0)):
        for parameters in variants:
            context = ParameterContext(
                gpus=_sm12_gpus(capability, 4),
                world_size=4,
                checkpoint=RECIPE.checkpoints[0],
            )
            parameters.validate(context)
            config = bootstrap.PreparationConfig(
                parameters=parameters,
                devices=(0, 1, 2, 3),
                preparation_capabilities=(capability,),
                is_sm121=(capability == (12, 1)),
            )
            monkeypatch.setattr(bootstrap, "is_sm89", lambda device: False)
            monkeypatch.setattr(
                bootstrap.torch.cuda,
                "get_device_capability",
                lambda *args, cap=capability, **kwargs: cap,
            )

            def _raise_sentinel(*args, **kwargs):
                raise _PassedDeviceCheck("past device admission")

            monkeypatch.setattr(trellismx, "resolve_trellismx_source", _raise_sentinel)
            with pytest.raises(_PassedDeviceCheck):
                bootstrap._prepare_rank_impl(
                    str(tmp_path), config, rank=0, group=None, core_storage=object()
                )


def test_item3_draft_l2pf_retunes_budget_for_mxfp4_and_keeps_sm89_off(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention
    from hyperflare_recipes.recipes.deepseek41 import dspark
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows
    from b12x.gemm.blockscaled import MXFP4LinearWeight, MXFP8LinearWeight

    with FakeTensorMode():
        device = torch.device("cuda", 0)
        mxfp4 = MXFP4LinearWeight(
            torch.empty((64, 32), dtype=torch.uint8, device=device),
            torch.empty((32, 4, 1, 4, 1, 1), dtype=torch.uint8, device=device),
            in_features=64,
            out_features=64,
        )
        mxfp4_grouped = SimpleNamespace(wo_a=(mxfp4,), wo_b=mxfp4)
        mxfp8 = MXFP8LinearWeight(
            MXFP8Rows(
                torch.empty((64, 64), dtype=torch.float8_e4m3fn, device=device),
                None,
                torch.empty((64,), dtype=torch.uint8, device=device),
            ),
            64,
            64,
            64,
        )
        bf16 = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
    assert ds_attention._is_mxfp4_weight(mxfp4) is True
    assert ds_attention._is_mxfp4_weight(mxfp4_grouped) is True
    assert ds_attention._is_mxfp4_weight(mxfp8) is False
    assert ds_attention._is_mxfp4_weight(bf16) is False

    sm89_policy = DeepSeek41TP3Policy.resolve(world_size=8, is_sm89=True)
    assert sm89_policy.decode.roce_l2_prefetch is False
    sm121_policy = DeepSeek41TP3Policy.resolve(
        world_size=4, prefill_chunk_size=4096, dspark=True, is_sm121=True, is_roce=True
    )
    assert sm121_policy.decode.roce_l2_prefetch is True

    def _build(head_kind, capability):
        from hyperflare_recipes.components import _l2_prefetch_cute as l2pf
        from hyperflare_recipes.components import side_streams

        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
        monkeypatch.setattr(
            l2pf,
            "collect_prefetch_tensors",
            lambda candidates, *, device, max_count=3: tuple(
                t for t in candidates
                if isinstance(t, torch.Tensor) and t.device == device
                and t.is_contiguous()
            )[:max_count],
        )
        monkeypatch.setattr(l2pf, "register_finalizer", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            side_streams,
            "register",
            lambda run, purpose, device, **kwargs: SimpleNamespace(
                purpose=purpose,
                low_priority=kwargs.get("low_priority", False),
                close=lambda: None,
                launch=lambda *a, **kw: None,
                join=lambda *a, **kw: None,
            ),
        )
        built_layers = []

        class _FakeFused:
            _is_roce = True

            def __init__(self):
                self.prefetch_tensors = ()

            def set_l2_prefetch_tensors(self, tensors):
                self.prefetch_tensors = tuple(tensors)
                return True

        class _FakeLayer:
            def __init__(self, idx, *args, **kwargs):
                self.idx = idx
                self.ffn_fused_mhc = _FakeFused() if idx == 2 else None
                built_layers.append(self)

        class _FakeEmbedding:
            def __init__(self, weight, token_ids, out, *, num_rows, session, name):
                self.weight = weight

            def functional(self, *, session, dynamic_inputs):
                return self

            def __call__(self, *, token_ids, num_rows):
                return self.weight[token_ids]

        class _FakeWindowMetadata:
            def __init__(self, metadata, **kwargs):
                pass

            def functional(self):
                return self

            def __call__(self, metadata, emit_pre_mix=False):
                return "indices"

        class _FakeHead:
            def __init__(self, source, weight, local_out, out, **kwargs):
                self.shape = tuple(out.shape)

            def functional(self, *, session):
                return self

            def __call__(self, hidden):
                return torch.zeros(self.shape, dtype=torch.bfloat16, device=hidden.device)

        monkeypatch.setattr(dspark, "PreparedEmbedding", _FakeEmbedding)
        monkeypatch.setattr(dspark, "Rotary", lambda cfg, dev: "rotary")
        monkeypatch.setattr(dspark, "AttentionIndices", _FakeWindowMetadata)
        monkeypatch.setattr(dspark, "PreparedLayer", _FakeLayer)
        monkeypatch.setattr(dspark, "_link_fused_mhc_layers", lambda layers: None)
        monkeypatch.setattr(dspark, "_link_cute_megakernel_post_norm_layers", lambda layers: None)
        monkeypatch.setattr(dspark, "PreparedVocabularyProjection", _FakeHead)
        monkeypatch.setattr(dspark, "register_finalizer", lambda *args, **kwargs: None)
        monkeypatch.setattr(dspark, "mma_pad_layouts", lambda *args, **kwargs: ())
        monkeypatch.setattr(dspark, "persistent_mma_pads", lambda *args, **kwargs: None)
        monkeypatch.setattr(dspark, "resolve_split_swa_h24", lambda **kwargs: False)
        monkeypatch.setattr(
            dspark,
            "collapse_rmsnorm",
            lambda residual, pre_mix, weight, eps, **kwargs: (
                torch.zeros_like(residual[:, 0, :]),
                torch.zeros_like(residual[:, 0, :]),
            ),
        )
        monkeypatch.setattr(
            dspark,
            "initial_mix",
            lambda rows, device, functional=False: torch.zeros(
                (rows, 4), dtype=torch.float32, device=device
            ),
        )
        tokens, hidden, vocab, rows = 4, 64, 16, 1
        with FakeTensorMode():
            device = torch.device("cuda", 0)

            def _linear_prefetch_weight(weight_kind):
                if weight_kind == "mxfp4":
                    return MXFP4LinearWeight(
                        torch.empty((vocab, hidden // 2), dtype=torch.uint8, device=device),
                        torch.empty((32, 4, 1, 4, 1, 1), dtype=torch.uint8, device=device),
                        in_features=hidden,
                        out_features=vocab,
                    )
                return SimpleNamespace(
                    weight=SimpleNamespace(
                        values=torch.empty((vocab, hidden), dtype=torch.float8_e4m3fn, device=device),
                        scale_mma=torch.empty((64,), dtype=torch.uint8, device=device),
                    )
                )

            if head_kind == "mxfp4":
                head_weight = _linear_prefetch_weight("mxfp4")
                qkv_weight = _linear_prefetch_weight("mxfp4")
                qb_weight = _linear_prefetch_weight("mxfp4")
            else:
                head_weight = MXFP8LinearWeight(
                    MXFP8Rows(
                        torch.empty((vocab, hidden), dtype=torch.float8_e4m3fn, device=device),
                        None,
                        torch.empty((64,), dtype=torch.uint8, device=device),
                    ),
                    hidden,
                    hidden,
                    vocab,
                )
                qkv_weight = _linear_prefetch_weight("mxfp8")
                qb_weight = _linear_prefetch_weight("mxfp8")
            shared_weight = _linear_prefetch_weight("mxfp8")
            draft_layers = [
                SimpleNamespace(attention={"qkv_a": qkv_weight, "q_b": qb_weight}),
                SimpleNamespace(),
                SimpleNamespace(
                    experts=SimpleNamespace(shared=SimpleNamespace(gate_up=shared_weight))
                ),
            ]
            weights = SimpleNamespace(
                embedding=torch.zeros((vocab, hidden), dtype=torch.bfloat16, device=device),
                head=None,
                shard=SimpleNamespace(rank=0, world_size=4),
                config=SimpleNamespace(text={"rms_norm_eps": 1e-5}),
                draft=SimpleNamespace(
                    layers=draft_layers,
                    draft_head=head_weight,
                    norm=torch.ones((hidden,), dtype=torch.bfloat16, device=device),
                ),
            )
            scratch = SimpleNamespace(
                embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
                hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
                local_logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16, device=device),
                logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16, device=device),
            )
            metadata = SimpleNamespace(
                starts=torch.zeros((rows,), dtype=torch.int64, device=device),
                positions=torch.zeros((tokens,), dtype=torch.int64, device=device),
                token_ids=torch.zeros((tokens,), dtype=torch.int64, device=device),
                live_counts=torch.ones((rows,), dtype=torch.int32, device=device),
                max_query_tokens=tokens,
                sample_indices=torch.arange(tokens, dtype=torch.int64, device=device),
            )
            policy = DeepSeek41TP3Policy.resolve(
                world_size=4,
                prefill_chunk_size=4096,
                dspark=True,
                is_sm121=capability != (8, 9),
                is_roce=True,
            )
            draft = dspark.PreparedDraft(
                weights,
                scratch,
                metadata,
                pool=None,
                runtime=None,
                vocabulary_runtime=None,
                coordinator=None,
                session=object(),
                name="draft",
                workspace=None,
                policy=policy,
            )
            return draft.entry_l2_prefetch, draft.head_l2_prefetch

    entry_mxfp4, head_mxfp4 = _build("mxfp4", (12, 1))
    assert entry_mxfp4 is not None and entry_mxfp4.max_ns == 4_000
    assert head_mxfp4 is not None and head_mxfp4.max_ns == 4_000
    entry_mxfp8, head_mxfp8 = _build("mxfp8", (12, 1))
    assert entry_mxfp8 is not None and entry_mxfp8.max_ns == 8_000
    assert head_mxfp8 is not None and head_mxfp8.max_ns == 8_000
    entry_sm89, head_sm89 = _build("mxfp4", (8, 9))
    assert entry_sm89 is None and head_sm89 is None


def test_item3_mxfp4_grouped_output_projection_path_a_numerical_parity(monkeypatch):
    from hyperflare_recipes.components.vocabulary import (
        MXFP4GroupedOutputWeight,
        dequantize_mxfp4_weight,
        mxfp4_draft_projection,
    )
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention

    torch.manual_seed(99)
    tokens, groups, group_width, rank, hidden = 4, 2, 128, 64, 128
    wo_a = tuple(
        mxfp4_draft_projection(torch.randn(rank, group_width).bfloat16())
        for _ in range(groups)
    )
    wo_b = mxfp4_draft_projection(torch.randn(hidden, groups * rank).bfloat16())
    output_weight = MXFP4GroupedOutputWeight(wo_a, wo_b, groups, group_width, rank, hidden)
    source = torch.randn(tokens, groups, group_width).bfloat16()
    output = torch.empty(tokens, hidden, dtype=torch.bfloat16)

    def _reference_path_a(src, *, add_one_inv_rope: bool = False):
        x = src.clone()
        if add_one_inv_rope:
            x.add_(1.0)
        mids = [
            (x[:, g, :].float() @ dequantize_mxfp4_weight(wo_a[g]).T).to(torch.bfloat16)
            for g in range(groups)
        ]
        mid = torch.cat(mids, dim=1)
        return (mid.float() @ dequantize_mxfp4_weight(wo_b).T).to(torch.bfloat16)

    expected_plain = _reference_path_a(source, add_one_inv_rope=False)
    expected_inv_rope = _reference_path_a(source, add_one_inv_rope=True)

    calls = []

    class _FakeQuantizedProjection:
        def __init__(self, source_arg, weight, out, *, session, name, workspace=None,
                     activation_mode=None, **kwargs):
            self.source_shape = tuple(source_arg.shape)
            self.weight = weight
            self.out_shape = tuple(out.shape)
            self.dtype = out.dtype
            self.output = out
            self.name = name
            self.activation_mode = activation_mode
            self.plan = SimpleNamespace(name=name)
            calls.append(("init", name, self.source_shape, self.out_shape, activation_mode))

        def functional(self, **kwargs):
            calls.append(("functional", self.name, kwargs))
            self.output = None
            return self

        def __call__(self, source_arg):
            calls.append(("call", self.name, tuple(source_arg.shape)))
            computed = (
                source_arg.float() @ dequantize_mxfp4_weight(self.weight).T
            ).to(self.dtype)
            if self.output is not None:
                self.output.copy_(computed)
                return self.output
            return computed

    monkeypatch.setattr(ds_attention, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(ds_attention, "_wo_projection_mxfp4_available", lambda device: False)

    projection = ds_attention.PreparedMXFP4GroupedOutputProjection(
        source,
        output_weight,
        output,
        session=None,
        name="wo",
        workspace=None,
    )
    assert projection.path == "a"
    assert projection.group_buf.shape == (groups, tokens, group_width)
    assert projection.mid_groups.shape == (groups, tokens, rank)
    assert projection.mid.shape == (tokens, groups * rank)
    result = projection(source)
    assert result is output
    assert tuple(result.shape) == (tokens, hidden)
    assert result.dtype == torch.bfloat16
    assert torch.equal(result, expected_plain)
    init_wo_a = [call for call in calls if call[0] == "init" and ".wo_a." in call[1]]
    init_wo_b = [call for call in calls if call[0] == "init" and call[1].endswith(".wo_b")]
    assert len(init_wo_a) == groups
    assert len(init_wo_b) == 1
    assert all(call[4] == "a16" for call in init_wo_a + init_wo_b)

    # Functional mode drops bound scratch and preserves bit-exact parity.
    projection.functional(session=None)
    assert projection.group_buf is None and projection.mid is None and projection.output is None
    assert sum(1 for call in calls if call[0] == "functional") == groups + 1
    calls.clear()
    functional_result = projection(source)
    assert tuple(functional_result.shape) == (tokens, hidden)
    assert functional_result.dtype == torch.bfloat16
    assert torch.equal(functional_result, expected_plain)
    call_names = [call[1] for call in calls if call[0] == "call"]
    assert any(name.endswith(".wo_b") for name in call_names)
    assert sum(1 for name in call_names if ".wo_a." in name) == groups

    # inv_rope mutates only a clone, forwards inverse=True, and matches reference parity.
    angles_seen = []

    class _FakeAngles:
        def apply(self, tensor, cos_sin_cache, inverse=False):
            angles_seen.append((tuple(tensor.shape), inverse))
            tensor.add_(1.0)

    source_before = source.clone()
    with_angles_output = torch.empty(tokens, hidden, dtype=torch.bfloat16)
    inv_projection = ds_attention.PreparedMXFP4GroupedOutputProjection(
        source,
        output_weight,
        with_angles_output,
        session=None,
        name="wo.angles",
        workspace=None,
        angles=_FakeAngles(),
        positions=torch.arange(tokens),
        cos_sin_cache=torch.zeros(tokens, 16),
    )
    inv_result = inv_projection(source)
    assert torch.equal(source, source_before)
    assert angles_seen and angles_seen[-1][1] is True
    assert inv_result is with_angles_output
    assert torch.equal(inv_result, expected_inv_rope)

    blocked = []
    monkeypatch.setattr(ds_attention, "_wo_projection_mxfp4_available", lambda device: True)
    monkeypatch.setattr(
        ds_attention.PreparedMXFP4GroupedOutputProjection,
        "_init_path_b",
        lambda self, source_arg, output_weight_arg, output_arg, **kwargs: (
            setattr(self, "path", "b"),
            blocked.append(tuple(source_arg.shape)),
        ),
    )
    stacked_weight = replace(output_weight, wo_a_stacked=wo_a[0])
    stacked = ds_attention.PreparedMXFP4GroupedOutputProjection(
        source,
        stacked_weight,
        torch.empty(tokens, hidden, dtype=torch.bfloat16),
        session=None,
        name="wo.stacked",
        workspace=None,
    )
    assert stacked.path == "b" and blocked == [(tokens, groups, group_width)]
    # Without a stacked WO-A view Path B is not selected even when available.
    unstacked = ds_attention.PreparedMXFP4GroupedOutputProjection(
        source,
        output_weight,
        torch.empty(tokens, hidden, dtype=torch.bfloat16),
        session=None,
        name="wo.unstacked",
        workspace=None,
    )
    assert unstacked.path == "a"


# ---------------------------------------------------------------------------
# Item 2: Bit-exact Cauchy-Schwarz certified LM head
# ---------------------------------------------------------------------------


def test_item2_certified_head_bounds_fp64_formula_and_upper_bound_guarantee():
    from hyperflare_recipes.components.vocabulary import certified_head_bounds

    torch.manual_seed(314)
    rows, columns = 96, 128
    head = (torch.randn(rows, columns) * 2.0).bfloat16()
    coarse_rows = _mxfp8_weight(rows, columns, scale_rows=True, seed=314)
    coarse_mma = _mxfp8_weight(rows, columns, scale_rows=False, seed=314)
    bounds = certified_head_bounds(head, coarse_rows, rows_per_chunk=17)
    bounds_mma = certified_head_bounds(head, coarse_mma, rows_per_chunk=64)
    assert bounds.shape == (rows,) and bounds.dtype == torch.float32
    assert bounds.is_contiguous()
    assert torch.equal(bounds, bounds_mma)

    scales_u8 = coarse_rows.weight.scale_rows.view(torch.uint8)[0, :rows, : columns // 32]
    values = coarse_rows.weight.values
    w = head.to(torch.float64)
    w8 = (
        values.to(torch.float32).to(torch.float64).reshape(rows, columns // 32, 32)
        * torch.exp2(scales_u8.to(torch.float64) - 127.0).unsqueeze(-1)
    ).reshape(rows, columns)
    res_norm = (w - w8).square().sum(dim=-1).sqrt()
    w_norm = w.square().sum(dim=-1).sqrt()
    w8_norm = w8.square().sum(dim=-1).sqrt()
    b_f64 = 1.001 * (res_norm + float(columns) * (2.0 ** -21) * (w_norm + w8_norm))
    expected = torch.nextafter(
        b_f64.to(torch.float32),
        torch.full((rows,), float("inf"), dtype=torch.float32),
    )
    assert torch.equal(bounds, expected)

    hidden = (torch.randn(24, columns) * 1.5).bfloat16()
    x64 = hidden.to(torch.float64)
    residual_dot = (x64 @ (w - w8).T).abs()
    l2_norm = x64.square().sum(dim=-1).sqrt()
    assert bool((residual_dot <= l2_norm[:, None] * bounds.to(torch.float64)[None, :]).all())

    with pytest.raises(ValueError):
        certified_head_bounds(head.t(), coarse_rows)
    with pytest.raises(ValueError):
        certified_head_bounds(head, coarse_rows, rows_per_chunk=0)
    with pytest.raises(ValueError):
        certified_head_bounds("not-a-tensor", coarse_rows)


def _cert_soundness_batch(rows: int, seed: int, temperature: float, pattern: str):
    world, local_vocab = 4, 128
    total_vocab = world * local_vocab
    generator = torch.Generator().manual_seed(seed)
    l2_norm = torch.rand(rows, generator=generator) * 1.0 + 0.5
    bounds = [
        torch.rand(local_vocab, generator=generator) * 0.02 + 0.002
        for _ in range(world)
    ]
    bounds_flat = torch.cat(bounds)
    coarse_flat = torch.full((rows, total_vocab), -20.0) + torch.rand(
        rows, total_vocab, generator=generator
    ) * 0.2
    winning_ids = []
    for row in range(rows):
        win_tile = row % 16 if pattern == "disjoint" else 5
        win_local = int(torch.randint(0, 16, (1,), generator=generator).item())
        win_global = win_tile * 16 + win_local
        coarse_flat[row, win_global] = 20.0
        winning_ids.append(win_global)
    magnitude = l2_norm[:, None] * bounds_flat[None, :]
    residual = magnitude.clone()
    for row, win_global in enumerate(winning_ids):
        residual[row, win_global] = -magnitude[row, win_global]
    seeds = torch.randint(
        0, 2**62, (rows,), generator=generator, dtype=torch.int64
    )
    positions = torch.arange(rows, dtype=torch.int64)
    near_tie_ids = [None] * rows
    for row in range(rows):
        if row % 3 != 0:
            continue
        win_global = winning_ids[row]
        if pattern == "disjoint":
            other_tile = (30 + row % 2) % 32
        else:
            other_tile = (17 + row % 2) % 32
        if other_tile == win_global // 16:
            other_tile = (other_tile + 1) % 32
        other_local = int(torch.randint(0, 16, (1,), generator=generator).item())
        other_global = other_tile * 16 + other_local
        true_win = float((coarse_flat[row, win_global] - magnitude[row, win_global]).item())
        if temperature > 0.0:
            noise_win = float(
                _independent_gumbel_noise(
                    seeds[row : row + 1],
                    positions[row : row + 1],
                    torch.tensor([win_global], dtype=torch.int64),
                )[0].item()
            )
            noise_other = float(
                _independent_gumbel_noise(
                    seeds[row : row + 1],
                    positions[row : row + 1],
                    torch.tensor([other_global], dtype=torch.int64),
                )[0].item()
            )
            true_other = true_win + temperature * (noise_win - noise_other) + 1e-4
        else:
            true_other = true_win + 1e-4
        coarse_flat[row, other_global] = true_other - magnitude[row, other_global]
        near_tie_ids[row] = other_global
    true_flat = coarse_flat + residual
    coarse_ranks = [
        coarse_flat[:, rank * local_vocab : (rank + 1) * local_vocab].contiguous()
        for rank in range(world)
    ]
    true_ranks = [
        true_flat[:, rank * local_vocab : (rank + 1) * local_vocab].contiguous()
        for rank in range(world)
    ]
    return (
        coarse_ranks,
        true_ranks,
        bounds,
        l2_norm,
        torch.full((rows,), temperature, dtype=torch.float32),
        seeds,
        positions,
        winning_ids,
        near_tie_ids,
    )


def test_item2_10000_trial_cauchy_schwarz_soundness_and_zero_nan():
    from hyperflare_recipes.components.vocabulary import cert_prune_and_verify

    world, local_vocab = 4, 128
    total_tiles = world * (local_vocab // 16)
    temperatures = (0.0, 0.05, 0.2, 0.7, 1.0, 2.0)
    batch_counts = {1: 16, 2: 32, 4: 64, 8: 128, 16: 540}
    total_row_trials = 0
    total_batches = 0
    pruned_batches = 0
    total_mismatches = 0
    total_nans = 0
    seen_temperatures = set()
    greedy_trials = 0
    gumbel_trials = 0
    near_ties = 0
    for rows, batch_count in batch_counts.items():
        for batch_index in range(batch_count):
            temperature = temperatures[(batch_index + rows) % len(temperatures)]
            pattern = "disjoint" if batch_index % 2 == 0 else "overlap"
            seed = 30_000 + rows * 1_000 + batch_index
            (
                coarse,
                true,
                bounds,
                l2_norm,
                temperature_t,
                seeds,
                positions,
                _winning_ids,
                near_tie_ids,
            ) = _cert_soundness_batch(rows, seed, temperature, pattern)
            full_true = torch.cat(true, dim=1)
            if temperature == 0.0:
                dense_scores = full_true
                greedy_trials += rows
            else:
                token_ids = torch.arange(world * local_vocab, dtype=torch.int64)
                noise = _independent_gumbel_noise(
                    seeds[:, None], positions[:, None], token_ids[None, :]
                )
                dense_scores = full_true / temperature + noise
                gumbel_trials += rows
            expected = dense_scores.argmax(dim=1)
            for row, other in enumerate(near_tie_ids):
                if other is not None:
                    assert int(expected[row].item()) == other
                    near_ties += 1
            result = cert_prune_and_verify(
                true,
                coarse,
                bounds,
                l2_norm=l2_norm,
                temperature=temperature_t,
                seeds=seeds,
                positions=positions,
                cert_sampled=True,
            )
            assert result["mismatches"] == 0, (rows, pattern, temperature, seed)
            assert result["nan_count"] == 0, (rows, pattern, temperature, seed)
            assert result["force_all"] is False
            assert bool(result["eligible"])
            assert bool(result["matches"].all())
            assert torch.equal(result["winner"], expected)
            kept_tiles = sum(int(mask.sum().item()) for mask in result["masks"])
            assert 0 < kept_tiles < total_tiles, (
                rows, pattern, temperature, seed, kept_tiles, total_tiles
            )
            for row in range(rows):
                winner = int(expected[row].item())
                rank = winner // local_vocab
                local_tile = (winner % local_vocab) // 16
                assert bool(result["masks"][rank][local_tile].item()), (
                    rows, pattern, temperature, seed, row, winner
                )
            total_mismatches += result["mismatches"]
            total_nans += result["nan_count"]
            pruned_batches += 1
            total_batches += 1
            total_row_trials += rows
            seen_temperatures.add(temperature)
    assert total_row_trials == 10_000
    assert total_batches == 780
    assert pruned_batches == total_batches
    assert total_mismatches == 0
    assert total_nans == 0
    assert greedy_trials > 0 and gumbel_trials > 0
    assert greedy_trials + gumbel_trials == 10_000
    assert seen_temperatures == set(temperatures)
    assert near_ties > 0


def _w2r06_greedy_block_child():
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.speculation import (
        SpeculativeAcceptance,
        TARGET_RNG_DOMAIN,
    )

    vs._TARGET_DOMAIN = TARGET_RNG_DOMAIN
    batch, width, world, words = 4, 4, 4, 32
    plane = words // 4
    local_vocab = 32
    selected = torch.zeros((batch, world, words), dtype=torch.float32)
    residual = torch.zeros((batch, width, world, words), dtype=torch.float32)
    drafts = torch.tensor([[4, 5, 6]] * batch, dtype=torch.int64)
    for row in range(batch):
        selected[row, 0, plane : plane + width - 1] = 1.0
        selected[row, 0, 3 * plane : 3 * plane + width - 1] = 1.0
        selected[row, 0, 2 * plane : 2 * plane + width] = 1.0
        selected[row, 0, : width - 1] = 1.0
    selected[1, 0, 1] = 0.0
    selected[2, 0, 0] = 0.0

    def set_correction(row, position, rank, token, mass=1.0):
        residual[row, position, rank, 0] = mass
        residual[row, position, rank, 1] = 1.0
        residual[row, position, rank, 2] = float(token)

    set_correction(0, 3, 3, 27)
    set_correction(1, 1, 1, 17)
    set_correction(2, 0, 2, 9)
    set_correction(3, 3, 0, 30)
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    target_valid = torch.ones((batch, width), dtype=torch.bool)
    limits = torch.full((batch,), width, dtype=torch.int32)
    slots = torch.arange(batch, dtype=torch.int32)
    epochs = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    generation = torch.full((batch,), 7, dtype=torch.int64)
    status = torch.ones(batch, dtype=torch.int32)
    seeds = torch.full((batch,), 123, dtype=torch.int64)
    rng_gen = torch.full((batch,), 7, dtype=torch.int64)
    rng_off = torch.zeros(batch, dtype=torch.int64)
    output = SpeculativeAcceptance.allocate(batch, width, "cpu")
    vs._complete_block[(batch,)](
        selected,
        residual,
        drafts,
        draft_valid,
        target_valid,
        limits,
        slots,
        epochs,
        live,
        generation,
        status,
        seeds,
        rng_gen,
        rng_off,
        output.token_ids,
        output.proposed_count,
        output.accepted_drafts,
        output.offered_drafts,
        output.valid,
        output.rng_increment,
        output.survival,
        WIDTH=width,
        WORLD=world,
        RANK_PAD=4,
        CAPACITY=4,
        BATCH=batch,
        VOCAB=local_vocab,
        RUNNING=1,
        RESERVATION=4,
        HAS_LIMITS=True,
        WORDS=words,
        SURVIVAL=width - 1,
        POSITIONS=4,
        num_warps=1,
    )
    assert output.valid.tolist() == [True, True, True, True]
    assert output.accepted_drafts.tolist() == [3, 1, 0, 3]
    assert output.proposed_count.tolist() == [4, 2, 1, 4]
    assert output.token_ids.tolist() == [
        [4, 5, 6, 27],
        [4, 17, -1, -1],
        [9, -1, -1, -1],
        [4, 5, 6, 30],
    ]
    assert output.survival[0].tolist() == [1.0, 1.0, 1.0]
    assert output.survival[1].tolist() == [1.0, 0.0, 0.0]
    assert output.survival[2].tolist() == [0.0, 0.0, 0.0]


def test_w2r06_empty_rank_greedy_block_fallback_cpu():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "_w2r06_greedy_block_child"],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# ---------------------------------------------------------------------------
# W2R-08: exact physical VRAM accounting vs allocated tensor bytes
# ---------------------------------------------------------------------------


def test_w2r08_physical_vram_accounting_matches_allocated_geometry():
    from dataclasses import fields
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.vocabulary import (
        mxfp4_draft_head,
        mxfp4_draft_projection,
    )
    from hyperflare_recipes.recipes.deepseek41 import recipe as recipe_mod
    from hyperflare_recipes.recipes.deepseek41.exl3 import (
        Exl3CheckpointBytes,
        _mxfp4_head_bytes,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import (
        RECIPE,
        DeepSeek41Checkpoint,
        dspark_draft_and_certified_bytes_delta,
    )
    from ignition.declaration import Checkpoint
    from ignition.parameters import ParameterContext
    from ignition.planning import Gpu

    def gpus(world_size):
        return tuple(
            Gpu(i, "GPU", f"GPU-{i}", 96 << 30, 90 << 30, (12, 1))
            for i in range(min(world_size, 6))
        )

    hidden = 5120
    local_vocab_tp4 = TensorParallelShard(0, 4).padded_partition(129280, alignment=64)
    local_vocab_tp4 = local_vocab_tp4[1] - local_vocab_tp4[0]
    assert local_vocab_tp4 == 32320
    expected_tp4_mxfp4 = _mxfp4_matrix_bytes_reference(local_vocab_tp4, hidden)
    assert expected_tp4_mxfp4 == 87_920_640
    delta_tp4 = dspark_draft_and_certified_bytes_delta(
        4,
        include_dspark=True,
        draft_body_quantization=None,
        draft_head_quantization="mxfp4",
        certified_lm_head=False,
    )
    assert delta_tp4 == expected_tp4_mxfp4
    assert delta_tp4 > 0 and delta_tp4 != -243_000_000
    with FakeTensorMode():
        packed_head = mxfp4_draft_head(
            torch.zeros(local_vocab_tp4, hidden, dtype=torch.bfloat16),
            rows_per_chunk=4096,
        )
    actual_packed = packed_head.values.nbytes + packed_head.scale_mma.nbytes
    assert actual_packed == expected_tp4_mxfp4 == delta_tp4
    small_real = mxfp4_draft_head(
        torch.zeros(64, 128, dtype=torch.bfloat16), rows_per_chunk=64
    )
    assert (
        small_real.values.nbytes + small_real.scale_mma.nbytes
        == _mxfp4_matrix_bytes_reference(64, 128)
    )

    base = RECIPE.parameters
    base_weight_bytes = 1_234_567_890
    for world_size in (3, 4, 6, 8):
        ctx = ParameterContext(
            recipe=RECIPE,
            checkpoint=RECIPE.checkpoints[0],
            root=base,
            gpus=gpus(world_size),
            world_size=world_size,
        )
        reference_adjusted = base.adjust_weights_bytes(base_weight_bytes, ctx)
        start, end = TensorParallelShard(0, world_size).padded_partition(
            129280, alignment=64
        )
        local_vocab = end - start
        for head_quant, expected in (
            ("mxfp4", _mxfp4_matrix_bytes_reference(local_vocab, hidden)),
            ("mxfp8", _mxfp8_matrix_bytes_reference(local_vocab, hidden)),
            ("nvfp4", _nvfp4_head_bytes_reference(local_vocab, hidden)),
        ):
            params = replace(
                base,
                draft_quantization=replace(
                    base.draft_quantization, draft_head_quantization=head_quant
                ),
            )
            actual = params.adjust_weights_bytes(base_weight_bytes, ctx) - reference_adjusted
            delta = dspark_draft_and_certified_bytes_delta(
                world_size,
                include_dspark=True,
                draft_body_quantization=None,
                draft_head_quantization=head_quant,
                certified_lm_head=False,
            )
            assert delta == expected and delta > 0
            assert actual == expected

        shard = TensorParallelShard(0, world_size)
        first_group, last_group = shard.padded_partition(8)
        local_groups = last_group - first_group
        local_heads = local_groups * 8
        head_dim, o_lora_rank, q_lora_rank, kv_lora_rank = 512, 1024, 1280, 512
        inter_start, inter_end = shard.partition(2304, alignment=32)
        local_inter = inter_end - inter_start

        def mxfp8_body(rows, cols, retain_scale_rows=False):
            return (
                rows * cols
                + _align_up_reference(rows, 128) * _align_up_reference(cols // 32, 4)
                + (rows * (cols // 32) if retain_scale_rows else 0)
            )

        def pair_delta(rows, cols, retain_scale_rows=False):
            return _mxfp4_matrix_bytes_reference(rows, cols) - mxfp8_body(
                rows, cols, retain_scale_rows
            )

        for body_quant in ("mxfp4-shared", "mxfp4", "mxfp4-full"):
            mxfp8_down_cols = _align_up_reference(local_inter, 64)
            mxfp4_down_cols = _align_up_reference(local_inter, 256)
            expected_body = 3 * (
                pair_delta(2 * local_inter, hidden)
                + _mxfp4_matrix_bytes_reference(hidden, mxfp4_down_cols)
                - mxfp8_body(hidden, mxfp8_down_cols)
            )
            if body_quant in ("mxfp4", "mxfp4-full"):
                main_rows = (
                    hidden // world_size
                    if world_size > 1 and hidden % (world_size * 64) == 0
                    else hidden
                )
                expected_body += pair_delta(main_rows, hidden)
                expected_body += 3 * (
                    pair_delta(local_heads * head_dim, q_lora_rank)
                    + local_groups * pair_delta(o_lora_rank, 8 * head_dim)
                    + pair_delta(hidden, local_groups * o_lora_rank)
                )
            if body_quant == "mxfp4-full":
                expected_body += 3 * pair_delta(q_lora_rank + kv_lora_rank, hidden)
            params = replace(
                base,
                draft_quantization=replace(
                    base.draft_quantization, draft_body_quantization=body_quant
                ),
            )
            actual = params.adjust_weights_bytes(base_weight_bytes, ctx) - reference_adjusted
            delta = dspark_draft_and_certified_bytes_delta(
                world_size,
                include_dspark=True,
                draft_body_quantization=body_quant,
                draft_head_quantization=None,
                certified_lm_head=False,
            )
            assert delta == expected_body and delta < 0
            assert actual == expected_body

        mxfp8_head_bytes = _mxfp8_matrix_bytes_reference(local_vocab, hidden)
        mxfp8_params = replace(
            base,
            draft_quantization=replace(
                base.draft_quantization, draft_head_quantization="mxfp8"
            ),
        )
        mxfp8_certified = replace(mxfp8_params, certified_lm_head=True)
        assert (
            mxfp8_certified.adjust_weights_bytes(base_weight_bytes, ctx)
            - mxfp8_params.adjust_weights_bytes(base_weight_bytes, ctx)
            == local_vocab * 4
        )
        no_head_params = replace(
            base,
            draft_quantization=replace(
                base.draft_quantization, draft_head_quantization=None
            ),
        )
        no_head_certified = replace(no_head_params, certified_lm_head=True)
        assert (
            no_head_certified.adjust_weights_bytes(base_weight_bytes, ctx)
            - no_head_params.adjust_weights_bytes(base_weight_bytes, ctx)
            == local_vocab * 4 + mxfp8_head_bytes
        )
        mxfp4_params = replace(
            base,
            draft_quantization=replace(
                base.draft_quantization, draft_head_quantization="mxfp4"
            ),
        )
        mxfp4_certified = replace(mxfp4_params, certified_lm_head=True)
        assert (
            mxfp4_certified.adjust_weights_bytes(base_weight_bytes, ctx)
            - mxfp4_params.adjust_weights_bytes(base_weight_bytes, ctx)
            == local_vocab * 4 + mxfp8_head_bytes
        )
        assert dspark_draft_and_certified_bytes_delta(
            world_size,
            include_dspark=False,
            draft_body_quantization=None,
            draft_head_quantization=None,
            certified_lm_head=True,
        ) == local_vocab * 4 + mxfp8_head_bytes
        shared_delta = dspark_draft_and_certified_bytes_delta(
            world_size,
            include_dspark=True,
            draft_body_quantization=None,
            draft_head_quantization=None,
            certified_lm_head=False,
            shared_mxfp8_head=True,
        )
        assert shared_delta == mxfp8_head_bytes - local_vocab * hidden * 2
        assert shared_delta < 0

    # TP4 shared.down K=576 -> 256-aligned K=768 MXFP4 delta, exact per layer.
    assert recipe_mod._mxfp4_matrix_bytes(hidden, 768) == 2_088_960
    assert recipe_mod._mxfp8_body_matrix_bytes(hidden, 576) == 3_051_520
    assert recipe_mod._mxfp8_body_matrix_bytes(hidden, 576, retain_scale_rows=False) == (
        hidden * 576 + hidden * 20
    )
    assert recipe_mod._mxfp8_body_matrix_bytes(hidden, 576, retain_scale_rows=True) == (
        hidden * 576 + hidden * 20 + hidden * 18
    )
    tp4_down_delta = (
        recipe_mod._mxfp4_matrix_bytes(hidden, 768)
        - recipe_mod._mxfp8_body_matrix_bytes(hidden, 576)
    )
    assert tp4_down_delta == -962_560
    tp4_shared_delta = dspark_draft_and_certified_bytes_delta(
        4,
        include_dspark=True,
        draft_body_quantization="mxfp4-shared",
        draft_head_quantization=None,
        certified_lm_head=False,
    )
    tp4_gate_up_delta = 3 * (
        recipe_mod._mxfp4_matrix_bytes(2 * 576, hidden)
        - recipe_mod._mxfp8_body_matrix_bytes(2 * 576, hidden)
    )
    assert tp4_shared_delta - tp4_gate_up_delta == 3 * tp4_down_delta == -2_887_680
    tp4_mxfp4 = dspark_draft_and_certified_bytes_delta(
        4,
        include_dspark=True,
        draft_body_quantization="mxfp4",
        draft_head_quantization=None,
        certified_lm_head=False,
    )
    tp4_full = dspark_draft_and_certified_bytes_delta(
        4,
        include_dspark=True,
        draft_body_quantization="mxfp4-full",
        draft_head_quantization=None,
        certified_lm_head=False,
    )
    assert tp4_full - tp4_mxfp4 == 3 * (
        recipe_mod._mxfp4_matrix_bytes(1792, 5120)
        - recipe_mod._mxfp8_body_matrix_bytes(1792, 5120)
    )
    assert recipe_mod._mxfp4_matrix_bytes(1792, 5120) == 4_874_240
    assert recipe_mod._mxfp8_body_matrix_bytes(1792, 5120) == 9_461_760
    assert tp4_full - tp4_mxfp4 == 3 * (4_874_240 - 9_461_760) == -13_762_560
    assert (
        recipe_mod._mxfp8_body_matrix_bytes(1792, 5120)
        == 1792 * 5120 + 1792 * 160
    )
    assert tp4_full - tp4_mxfp4 != 3 * (
        recipe_mod._mxfp4_matrix_bytes(1856, 5120)
        - recipe_mod._mxfp8_matrix_bytes(1856, 5120)
    )
    tp4_shared_retained = dspark_draft_and_certified_bytes_delta(
        4,
        include_dspark=True,
        draft_body_quantization="mxfp4-shared",
        draft_head_quantization=None,
        certified_lm_head=False,
        retain_body_scale_rows=True,
    )
    assert tp4_shared_delta - tp4_shared_retained == 3 * (
        2 * 576 * (hidden // 32) + hidden * (576 // 32)
    ) == 829_440
    assert tp4_shared_retained < tp4_shared_delta < 0

    # Exact bytes against physical allocated tensor geometry.
    small_mxfp8 = _mxfp8_weight(128, 128, scale_rows=False, seed=55)
    assert small_mxfp8.weight.scale_rows is None
    assert (
        small_mxfp8.weight.values.nbytes + small_mxfp8.weight.scale_mma.nbytes
        == recipe_mod._mxfp8_body_matrix_bytes(128, 128)
        == 128 * 128 + 128 * 4
    )
    with FakeTensorMode():
        mxfp8_values = torch.empty((5120, 576), dtype=torch.float8_e4m3fn)
        mxfp8_scale_mma = torch.empty((32, 4, 40, 4, 5, 1), dtype=torch.uint8)
        mxfp8_scale_rows = torch.empty((5120, 18), dtype=torch.uint8)
        assert mxfp8_values.nbytes == 5120 * 576
        assert mxfp8_scale_mma.nbytes == 5120 * 20
        assert (
            mxfp8_values.nbytes + mxfp8_scale_mma.nbytes
            == recipe_mod._mxfp8_body_matrix_bytes(5120, 576)
        )
        assert (
            mxfp8_values.nbytes + mxfp8_scale_mma.nbytes + mxfp8_scale_rows.nbytes
            == recipe_mod._mxfp8_body_matrix_bytes(5120, 576, retain_scale_rows=True)
        )
        qkv_mxfp4 = mxfp4_draft_projection(
            torch.zeros(1792, 5120, dtype=torch.bfloat16), rows_per_chunk=4096
        )
        assert (
            qkv_mxfp4.values.nbytes + qkv_mxfp4.scale_mma.nbytes
            == recipe_mod._mxfp4_matrix_bytes(1792, 5120)
        )
    small_down_src = _mxfp8_weight(128, 576, scale_rows=True, seed=56)
    small_down_mxfp4 = mxfp4_draft_projection(
        small_down_src, rows_per_chunk=128, k_alignment=256
    )
    assert small_down_mxfp4.in_features == 576
    assert small_down_mxfp4.padded_in_features == 768
    assert (
        small_down_mxfp4.values.nbytes + small_down_mxfp4.scale_mma.nbytes
        == recipe_mod._mxfp4_matrix_bytes(128, 768)
    )

    # EXL3 rank accounting includes MXFP4 draft-head bytes exactly once.
    vocab, o_groups, o_lora_rank, group_width = 129280, 64, 512, 128
    estimate = Exl3CheckpointBytes(
        backbone_sharded_group_bytes=1024 * 64,
        backbone_sharded_head_bytes=vocab * hidden * 2,
        backbone_sharded_inter_bytes=1024 * 128,
        backbone_sharded_engram_bytes=1024 * 256,
        backbone_replicated_bytes=1024 * 32,
        backbone_routed_sharded_bytes=1024 * 64,
        backbone_routed_replicated_bytes=1024 * 16,
        draft_sharded_group_bytes=1024 * 16,
        draft_sharded_inter_bytes=1024 * 32,
        draft_main_proj_bytes=1024 * 64,
        draft_markov_head_bytes=vocab * 256 * 2,
        draft_replicated_bytes=1024 * 8,
        draft_routed_replicated_bytes=1024 * 4,
        vision_replicated_bytes=800_000_000,
        draft_confidence_head_bytes=(hidden + 256) * 2,
        num_layers=40,
        draft_layers=3,
        vocab_size=vocab,
        hidden_size=hidden,
        o_groups=o_groups,
        o_lora_rank=o_lora_rank,
        group_width=group_width,
    )
    expected_exl3_mxfp4 = _mxfp4_head_bytes(local_vocab_tp4, hidden)
    assert expected_exl3_mxfp4 == expected_tp4_mxfp4
    base_rank = estimate.rank_weights_bytes(
        4, include_dspark=True, draft_head_quantization=None
    )
    mxfp4_rank = estimate.rank_weights_bytes(
        4, include_dspark=True, draft_head_quantization="mxfp4"
    )
    assert mxfp4_rank - base_rank == expected_exl3_mxfp4
    base_checkpoint = RECIPE.checkpoints[0]
    checkpoint_fields = {
        field.name: getattr(base_checkpoint, field.name)
        for field in fields(Checkpoint)
    }
    exl3_checkpoint = DeepSeek41Checkpoint(
        **checkpoint_fields,
        exl3_codebook="mul1",
        exl3_estimate=estimate,
    )
    base_params = replace(base)
    exl3_params = replace(
        base_params,
        draft_quantization=replace(
            base_params.draft_quantization, draft_head_quantization="mxfp4"
        ),
    )
    exl3_ctx_base = ParameterContext(
        recipe=RECIPE,
        checkpoint=exl3_checkpoint,
        root=base_params,
        gpus=gpus(4),
        world_size=4,
    )
    exl3_ctx_mxfp4 = ParameterContext(
        recipe=RECIPE,
        checkpoint=exl3_checkpoint,
        root=exl3_params,
        gpus=gpus(4),
        world_size=4,
    )
    exl3_base_bytes = base_params.adjust_weights_bytes(0, exl3_ctx_base)
    exl3_mxfp4_bytes = exl3_params.adjust_weights_bytes(0, exl3_ctx_mxfp4)
    assert exl3_mxfp4_bytes - exl3_base_bytes == expected_exl3_mxfp4
    assert exl3_mxfp4_bytes == estimate.rank_weights_bytes(
        4,
        include_dspark=True,
        include_engram_full=True,
        draft_head_quantization="mxfp4",
        include_confidence_head=True,
        include_vision=True,
    )


# ---------------------------------------------------------------------------
# W2R-09: MXFP4 grouped output projection across row counts
# ---------------------------------------------------------------------------


def test_w2r09_mxfp4_grouped_output_projection_row_modes_and_parity(monkeypatch):
    from b12x.gemm.blockscaled import MXFP4LinearWeight
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.vocabulary import (
        MXFP4GroupedOutputWeight,
        dequantize_mxfp4_weight,
        mxfp4_draft_projection,
    )
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention

    calls = []

    class _FakeQuantizedProjection:
        def __init__(self, source_arg, weight, output, *, session=None, name="",
                     workspace=None, activation_mode=None, **kwargs):
            self.source_arg = source_arg
            self.weight = weight
            self.output = output
            self.name = name
            self.activation_mode = activation_mode
            self.plan = SimpleNamespace(name=name)
            self.dtype = output.dtype
            calls.append(("init", name, tuple(source_arg.shape), tuple(output.shape), activation_mode))

        def functional(self, **kwargs):
            self.output = None
            return self

        def __call__(self, source_arg):
            computed = (
                source_arg.float() @ dequantize_mxfp4_weight(self.weight).T
            ).to(self.dtype)
            if self.output is not None:
                self.output.copy_(computed)
                return self.output
            return computed

    monkeypatch.setattr(ds_attention, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(ds_attention, "_wo_projection_mxfp4_available", lambda device: False)

    groups, group_width, rank, hidden = 2, 4096, 1024, 5120
    with FakeTensorMode():
        device = torch.device("cpu")
        wo_a = tuple(
            MXFP4LinearWeight(
                torch.zeros(rank, group_width // 2, dtype=torch.uint8, device=device),
                torch.zeros(
                    (32, 4, rank // 128, 4, (group_width // 32 + 3) // 4, 1),
                    dtype=torch.uint8,
                    device=device,
                ),
                group_width,
                rank,
            )
            for _ in range(groups)
        )
        wo_b = MXFP4LinearWeight(
            torch.zeros(hidden, groups * rank // 2, dtype=torch.uint8, device=device),
            torch.zeros(
                (32, 4, hidden // 128, 4, (groups * rank // 32 + 3) // 4, 1),
                dtype=torch.uint8,
                device=device,
            ),
            groups * rank,
            hidden,
        )
        weight = MXFP4GroupedOutputWeight(
            wo_a, wo_b, groups, group_width, rank, hidden
        )
        for tokens in (1, 5, 8, 16, 40, 80, 160):
            calls.clear()
            source = torch.zeros(tokens, groups, group_width, dtype=torch.bfloat16)
            output = torch.empty(tokens, hidden, dtype=torch.bfloat16)
            projection = ds_attention.PreparedMXFP4GroupedOutputProjection(
                source, weight, output, session=None, name="wo", workspace=None
            )
            expected_mode = "a16" if tokens <= 80 else "quantized"
            assert calls, tokens
            assert all(call[4] == expected_mode for call in calls), (tokens, calls)
            assert projection.path == "a"

    # M=160 with a non-256-aligned group_width fails closed.
    bad_groups, bad_width, bad_rank = 1, 128, 1024
    with FakeTensorMode():
        device = torch.device("cpu")
        bad_wo_a = (
            MXFP4LinearWeight(
                torch.zeros(bad_rank, bad_width // 2, dtype=torch.uint8, device=device),
                torch.zeros((32, 4, bad_rank // 128, 4, 1, 1), dtype=torch.uint8, device=device),
                bad_width,
                bad_rank,
            ),
        )
        bad_wo_b = MXFP4LinearWeight(
            torch.zeros(hidden, bad_rank // 2, dtype=torch.uint8, device=device),
            torch.zeros(
                (32, 4, hidden // 128, 4, (bad_rank // 32 + 3) // 4, 1),
                dtype=torch.uint8,
                device=device,
            ),
            bad_rank,
            hidden,
        )
        bad_weight = MXFP4GroupedOutputWeight(
            bad_wo_a, bad_wo_b, bad_groups, bad_width, bad_rank, hidden
        )
        bad_source = torch.zeros(160, bad_groups, bad_width, dtype=torch.bfloat16)
        bad_output = torch.empty(160, hidden, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="256-aligned padded K"):
            ds_attention.PreparedMXFP4GroupedOutputProjection(
                bad_source, bad_weight, bad_output, session=None, name="bad", workspace=None
            )

    # M=160 real CPU numerical parity at group_width=256.
    torch.manual_seed(909)
    groups, group_width, rank, hidden = 2, 256, 128, 256
    wo_a = tuple(
        mxfp4_draft_projection(torch.randn(rank, group_width).bfloat16())
        for _ in range(groups)
    )
    wo_b = mxfp4_draft_projection(
        torch.randn(hidden, groups * rank).bfloat16()
    )
    weight = MXFP4GroupedOutputWeight(
        wo_a, wo_b, groups, group_width, rank, hidden
    )
    source = torch.randn(160, groups, group_width).bfloat16()
    output = torch.empty(160, hidden, dtype=torch.bfloat16)
    projection = ds_attention.PreparedMXFP4GroupedOutputProjection(
        source, weight, output, session=None, name="wo160", workspace=None
    )
    assert projection.path == "a"
    values = projection(source)
    mids = [
        (source[:, g, :].float() @ dequantize_mxfp4_weight(wo_a[g]).T).to(torch.bfloat16)
        for g in range(groups)
    ]
    mid = torch.cat(mids, dim=1)
    expected = (mid.float() @ dequantize_mxfp4_weight(wo_b).T).to(torch.bfloat16)
    assert torch.equal(values, expected)
    assert values.dtype == torch.bfloat16 and tuple(values.shape) == (160, hidden)


# ---------------------------------------------------------------------------
# W2R-09: TP4 shared.down K=576 K256 padding and blockscaled M=160 plan
# ---------------------------------------------------------------------------


def test_w2r09_tp4_shared_down_k256_padding_and_blockscaled_m160_plan():
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.gemm.blockscaled._tuning import _default_config, _validate_config
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows
    from b12x.preparation.types import DeviceIdentity
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import vocabulary
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights
    from hyperflare_recipes.recipes.deepseek41.weights import (
        ExpertWeights,
        LayerWeights,
        ModelWeights,
        annotate_deepseek41_weights,
    )
    from ignition.preparation.rebuild_manifest import Opaque, lookup_partition

    mxfp8_small = _mxfp8_weight(128, 576, scale_rows=True, seed=33)
    unpadded = vocabulary.mxfp4_draft_projection(mxfp8_small, rows_per_chunk=64)
    padded = vocabulary.mxfp4_draft_projection(
        mxfp8_small, rows_per_chunk=64, k_alignment=256
    )
    assert unpadded.in_features == 576
    assert unpadded.padded_in_features == 576
    assert padded.in_features == 576
    assert padded.padded_in_features == 768
    assert padded.out_features == 128
    assert tuple(padded.values.shape) == (128, 384)
    assert bool((padded.values[:, 288:] == 0).all().item())
    padded_scales = vocabulary._unswizzle_f8_128x4_scales(padded.scale_mma, 128, 24)
    assert tuple(padded_scales.shape) == (128, 24)
    assert bool((padded_scales[:, 18:] == 0).all().item())
    dequant_padded = vocabulary.dequantize_mxfp4_weight(padded)
    dequant_unpadded = vocabulary.dequantize_mxfp4_weight(unpadded)
    assert tuple(dequant_padded.shape) == (128, 576)
    assert torch.equal(dequant_padded, dequant_unpadded)
    assert (
        padded.values.nbytes + padded.scale_mma.nbytes
        == 128 * 384 + 128 * 24
        == 52_224
    )
    repadded = vocabulary.mxfp4_draft_projection(
        unpadded, rows_per_chunk=64, k_alignment=256
    )
    assert repadded.in_features == 576 and repadded.padded_in_features == 768
    assert torch.equal(
        vocabulary.dequantize_mxfp4_weight(repadded), dequant_unpadded
    )
    assert (
        vocabulary.mxfp4_draft_projection(
            padded, rows_per_chunk=64, k_alignment=32
        )
        is padded
    )

    # Pre-padded MXFP8 source (in_features=576, padded_in_features=640) converts
    # cleanly under both k_alignment=32 (slices to 576) and k_alignment=256 (pads to 768).
    padded640_vals = torch.nn.functional.pad(mxfp8_small.weight.values, (0, 64))
    padded640_sr = torch.nn.functional.pad(
        mxfp8_small.weight.scale_rows.view(torch.uint8), (0, 2)
    ).view(torch.float8_e8m0fnu)
    mxfp8_prepadded = MXFP8LinearWeight(
        MXFP8Rows(padded640_vals, padded640_sr, padded640_sr), 576, 640, 128
    )
    conv_32 = vocabulary.mxfp4_draft_projection(
        mxfp8_prepadded, rows_per_chunk=64, k_alignment=32
    )
    conv_256 = vocabulary.mxfp4_draft_projection(
        mxfp8_prepadded, rows_per_chunk=64, k_alignment=256
    )
    assert conv_32.in_features == 576 and conv_32.padded_in_features == 576
    assert conv_256.in_features == 576 and conv_256.padded_in_features == 768
    assert torch.equal(vocabulary.dequantize_mxfp4_weight(conv_32), dequant_unpadded)
    assert torch.equal(vocabulary.dequantize_mxfp4_weight(conv_256), dequant_unpadded)

    with FakeTensorMode():
        full_values = torch.zeros(5120, 576, dtype=torch.float8_e4m3fn)
        full_scales = torch.zeros(1, 5120, 18, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        full_mxfp8 = MXFP8LinearWeight(
            MXFP8Rows(full_values, full_scales, full_scales), 576, 576, 5120
        )
        full_padded = vocabulary.mxfp4_draft_projection(
            full_mxfp8, rows_per_chunk=1024, k_alignment=256
        )
        assert full_padded.in_features == 576
        assert full_padded.padded_in_features == 768
        assert full_padded.out_features == 5120
        assert tuple(full_padded.values.shape) == (5120, 384)
        assert (
            full_padded.values.nbytes + full_padded.scale_mma.nbytes
            == 5120 * 384 + 5120 * 24
        )

    # K-padded shared.down must annotate Opaque, never a broken dim1 partition.
    small_mx4 = vocabulary.mxfp4_draft_projection(
        torch.zeros(128, 128, dtype=torch.bfloat16), rows_per_chunk=64
    )
    gate_up = _mxfp8_weight(256, 128, scale_rows=True, seed=34)
    output_weight = vocabulary.MXFP4GroupedOutputWeight(
        (small_mx4,), small_mx4, 1, 128, 128, 128
    )
    config = SimpleNamespace(
        text={
            "vocab_size": 1024,
            "hidden_size": 5120,
            "o_groups": 8,
            "o_lora_rank": 1024,
            "moe_intermediate_size": 2304,
            "n_routed_experts": 4,
            "rms_norm_eps": 1e-6,
        },
        quantization={"weight_block_size": [32, 32]},
    )
    attention = {
        "qkv_a": torch.zeros(16, 128),
        "q_b": _mxfp8_weight(128, 128, scale_rows=True, seed=35),
        "output": output_weight,
        "q_norm": torch.zeros(128),
        "kv_norm": torch.zeros(128),
        "sink": torch.ones(16),
    }
    experts = ExpertWeights(
        router=torch.zeros(4, 128),
        correction=torch.zeros(4),
        experts=SimpleNamespace(),
        shared=MLPWeights(gate_up=gate_up, down=padded),
        vision_correction=None,
    )
    layer = LayerWeights(
        attention=attention, experts=experts, residual={}, engram=None
    )
    model_weights = ModelWeights(
        config=config,
        shard=TensorParallelShard(0, 4),
        embedding=torch.zeros(128, 128),
        norm=torch.zeros(128),
        head=torch.zeros(128, 128, dtype=torch.bfloat16),
        layers=(layer,),
        draft=None,
        allocated_bytes=0,
    )
    annotate_deepseek41_weights(model_weights, lcm_shards=4)
    assert isinstance(lookup_partition(padded.values), Opaque)
    assert isinstance(lookup_partition(padded.scale_mma), Opaque)

    # Real blockscaled query/default/validate/plan on TP4 shared.down geometry.
    identity = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="GB10",
    )
    for m in (1, 5, 8, 16, 40, 80, 160):
        source = torch.empty((m, 576), dtype=torch.bfloat16, device="meta")
        values = torch.empty((5120, 384), dtype=torch.uint8, device="meta")
        scale_mma = torch.empty((32, 4, 40, 4, 6, 1), dtype=torch.uint8, device="meta")
        weight = blockscaled.MXFP4LinearWeight(values, scale_mma, 576, 5120)
        query_auto = blockscaled.query_from_call(
            source, weight, activation_mode="auto"
        )
        assert query_auto.in_features == 576
        assert query_auto.padded_in_features == 768
        assert query_auto.out_features == 5120
        config_auto = _default_config(query_auto, identity)
        _validate_config(query_auto, config_auto, identity)
        assert blockscaled.plan(query_auto) is not None
        if m == 160:
            assert config_auto.mode == "quantized"
        if m <= 80:
            query_a16 = blockscaled.query_from_call(
                source, weight, activation_mode="a16"
            )
            config_a16 = _default_config(query_a16, identity)
            assert config_a16.mode == "a16"
            _validate_config(query_a16, config_a16, identity)
            assert blockscaled.plan(query_a16) is not None
        else:
            with pytest.raises(ValueError):
                query_a16 = blockscaled.query_from_call(
                    source, weight, activation_mode="a16"
                )
                config_a16 = _default_config(query_a16, identity)
                _validate_config(query_a16, config_a16, identity)

    weights_tree = ast.parse(Path(ds_weights.__file__).read_text())
    k256_calls = []
    for node in ast.walk(weights_tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "mxfp4_draft_projection"
        ):
            continue
        if not node.args:
            continue
        arg0 = node.args[0]
        shared_down = (
            isinstance(arg0, ast.Attribute)
            and arg0.attr == "down"
            and isinstance(arg0.value, ast.Name)
            and arg0.value.id == "shared"
        )
        k256 = any(
            kw.arg == "k_alignment"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value == 256
            for kw in node.keywords
        )
        if shared_down and k256:
            k256_calls.append(node)
    assert len(k256_calls) == 1


# ---------------------------------------------------------------------------
# W2R-10: session-owned FusedRouterTopK handles and close lifecycle
# ---------------------------------------------------------------------------


def test_w2r10_fused_router_session_lifecycle_gc_rollback_and_concurrent_close(monkeypatch):
    from contextlib import contextmanager
    from hyperflare_recipes.components import moe

    base_runners = dict(moe._FUSED_ROUTER_TOPK_RUNNERS)
    base_inflight = dict(moe._FUSED_ROUTER_TOPK_INFLIGHT)
    base_closing = set(moe._FUSED_ROUTER_TOPK_CLOSING)
    _install_fused_router_fake_compiler(monkeypatch)

    class _Session:
        pass

    # Failure during session registration rolls back the runner handle.
    session = _Session()
    original_register = moe._register_session_fused_router_handle_locked

    def boom(session_arg, handle):
        raise RuntimeError("registration failed")

    monkeypatch.setattr(moe, "_register_session_fused_router_handle_locked", boom)
    with pytest.raises(RuntimeError, match="registration failed"):
        _make_prepared_fused_router(monkeypatch, session=session, tokens=4)
    assert moe._FUSED_ROUTER_TOPK_RUNNERS == base_runners
    assert session not in moe._SESSION_FUSED_ROUTER_HANDLES
    assert id(session) not in moe._SESSION_FUSED_ROUTER_HANDLES_STRONG
    monkeypatch.setattr(moe, "_register_session_fused_router_handle_locked", original_register)

    # Session close pops a handle after the wrapper is garbage collected.
    session = _Session()
    head, _normalized, _compiled = _make_prepared_fused_router(
        monkeypatch, session=session, tokens=4
    )
    handle = head._handle
    assert handle in moe._FUSED_ROUTER_TOPK_RUNNERS
    del head
    gc.collect()
    assert handle in moe._FUSED_ROUTER_TOPK_RUNNERS
    moe.close_session_fused_routers(session)
    assert handle not in moe._FUSED_ROUTER_TOPK_RUNNERS
    assert session not in moe._SESSION_FUSED_ROUTER_HANDLES
    assert moe._FUSED_ROUTER_TOPK_RUNNERS == base_runners
    moe.close_session_fused_routers(session)
    assert moe._FUSED_ROUTER_TOPK_RUNNERS == base_runners

    # close() waits for an in-flight call, removes the handle, and rejects later calls.
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class _BlockingRunner:
        split_k = 2
        n_blocks = 2

        def __call__(self, *args, **kwargs):
            entered.set()
            assert release.wait(timeout=10.0)
            finished.set()

    blocking_session = _Session()
    blocking_head, _normalized, _compiled = _make_prepared_fused_router(
        monkeypatch,
        session=blocking_session,
        tokens=4,
        runner_factory=_BlockingRunner,
    )
    blocking_handle = blocking_head._handle
    normalized = torch.zeros((4, 64), dtype=torch.bfloat16)
    weight = torch.zeros((8, 64), dtype=torch.bfloat16)
    logits = torch.zeros((4, 8), dtype=torch.float32)
    selected = torch.zeros((4, 2), dtype=torch.float32)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.zeros((4, 2), dtype=torch.float32)
    partials = torch.zeros((2, 2, 4, 16), dtype=torch.float32)
    arrive = torch.zeros((3,), dtype=torch.int32)
    errors = []

    def invoke():
        try:
            moe._fused_router_topk_op(
                normalized,
                weight,
                None,
                None,
                None,
                None,
                logits,
                selected,
                ids,
                weights,
                partials,
                arrive,
                1.0,
                blocking_handle,
            )
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=invoke)
    worker.start()
    assert entered.wait(timeout=5.0)
    closer_done = threading.Event()

    def close_head():
        try:
            blocking_head.close()
        except BaseException as error:
            errors.append(error)
        finally:
            closer_done.set()

    closer = threading.Thread(target=close_head)
    closer.start()
    assert not closer_done.wait(timeout=0.2)
    assert closer.is_alive()
    assert blocking_handle in moe._FUSED_ROUTER_TOPK_RUNNERS
    release.set()
    assert finished.wait(timeout=5.0)
    worker.join(timeout=5.0)
    closer.join(timeout=5.0)
    assert not worker.is_alive() and not closer.is_alive()
    assert closer_done.is_set()
    assert errors == []
    assert blocking_handle not in moe._FUSED_ROUTER_TOPK_RUNNERS
    assert blocking_head._handle is None and blocking_head._closed is True
    with pytest.raises(RuntimeError, match="closed"):
        blocking_head(normalized)
    blocking_head.close()
    blocking_head.close()
    moe.close_session_fused_routers(blocking_session)
    moe.close_session_fused_routers(blocking_session)
    assert moe._FUSED_ROUTER_TOPK_RUNNERS == base_runners
    assert moe._FUSED_ROUTER_TOPK_INFLIGHT == base_inflight
    assert moe._FUSED_ROUTER_TOPK_CLOSING == base_closing
    assert not moe._SESSION_FUSED_ROUTER_HANDLES
    assert not moe._SESSION_FUSED_ROUTER_HANDLES_STRONG


# ---------------------------------------------------------------------------
# W2R-11: exact FI MXFP4 midpoint rounding and extreme magnitudes
# ---------------------------------------------------------------------------


def test_w2r11_mxfp4_midpoint_rounding_and_extreme_magnitude_safety():
    from b12x._lib.intrinsics.reference import (
        _fp4_encode_nibbles,
        fp4_quantize_values_torch,
    )
    from hyperflare_recipes.components.vocabulary import (
        dequantize_mxfp4_weight,
        mxfp4_draft_projection,
    )

    for sign in (1.0, -1.0):
        weight = torch.zeros(64, 128, dtype=torch.bfloat16)
        block = torch.tensor(
            [6.0 * sign, 0.75 * sign, 1.75 * sign, 3.5 * sign] + [0.0] * 28,
            dtype=torch.bfloat16,
        )
        weight[0, :32] = block
        quantized = mxfp4_draft_projection(weight, rows_per_chunk=64)
        dequantized = dequantize_mxfp4_weight(quantized)
        expected_values = fp4_quantize_values_torch(block.float())
        assert torch.equal(dequantized[0, :32], expected_values)
        expected_rounding = torch.tensor(
            [
                6.0 * sign,
                1.0 * sign,
                2.0 * sign,
                4.0 * sign,
            ],
            dtype=torch.float32,
        )
        assert torch.equal(expected_values[:4], expected_rounding)
        assert dequantized[0, 0].item() == 6.0 * sign
        assert dequantized[0, 1].item() == 1.0 * sign
        assert dequantized[0, 2].item() == 2.0 * sign
        assert dequantized[0, 3].item() == 4.0 * sign
        expected_row_values = fp4_quantize_values_torch(weight[0].float())
        rnibbles = _fp4_encode_nibbles(expected_row_values)
        expected_packed = (
            rnibbles[0::2] | (rnibbles[1::2] << 4)
        ).to(torch.uint8)
        block_nibbles = _fp4_encode_nibbles(expected_values)
        expected_block_packed = (
            block_nibbles[0::2] | (block_nibbles[1::2] << 4)
        ).to(torch.uint8)
        assert torch.equal(quantized.values[0, :16], expected_block_packed)
        assert torch.equal(quantized.values[0, :], expected_packed)
        assert torch.equal(dequantized[0, :], expected_row_values)

    for magnitude in (100.0, -100.0):
        scale = 2.0 ** magnitude
        weight = torch.zeros(64, 128, dtype=torch.bfloat16)
        weight[0, :4] = (
            torch.tensor([6.0, 0.75, 1.75, 3.5], dtype=torch.bfloat16) * scale
        )
        quantized = mxfp4_draft_projection(weight, rows_per_chunk=64)
        dequantized = dequantize_mxfp4_weight(quantized)
        assert torch.isfinite(dequantized).all()
        expected = torch.tensor(
            [6.0, 1.0, 2.0, 4.0], dtype=torch.float32
        ) * torch.tensor(scale, dtype=torch.float32)
        assert torch.equal(dequantized[0, :4], expected)
        assert torch.equal(
            dequantized[0, :4],
            (
                torch.tensor([6.0, 1.0, 2.0, 4.0], dtype=torch.float32)
                * scale
            ),
        )


# ---------------------------------------------------------------------------
# W2R-12: DFly2 rejects MXFP4 draft head on SM121
# ---------------------------------------------------------------------------


def test_w2r12_dfly2_rejects_mxfp4_draft_head_on_sm121():
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, SpeculationParameters

    gpus = _sm12_gpus((12, 1), 4)
    params = replace(
        RECIPE.parameters,
        speculation=SpeculationParameters(
            draft_tokens=4,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            method="dfly2",
        ),
        vocabulary_parallel_sampling=True,
        draft_quantization=replace(
            RECIPE.parameters.draft_quantization,
            draft_head_quantization="mxfp4",
            draft_body_quantization=None,
            markov_head_quantization=None,
        ),
    )
    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=params,
        gpus=gpus,
        world_size=4,
    )
    with pytest.raises(UsageError, match="DFly2 does not support --draft-head-quantization mxfp4"):
        params.validate(ctx)
    with pytest.raises(ValueError, match="DFly2 does not support --draft-head-quantization mxfp4"):
        PreparationConfig(
            parameters=params,
            devices=(0, 1, 2, 3),
            preparation_capabilities=((12, 1),),
            is_sm121=True,
            draft_checkpoint="fake-dfly2-ckpt",
        )


# ---------------------------------------------------------------------------
# W2R-13: CUDA-graph capture, single-writer mask, replay and overlap guards
# ---------------------------------------------------------------------------


def test_w2r13_certified_head_capture_overlap_replay_and_single_writer(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from hyperflare_recipes.components import vocabulary
    from hyperflare_recipes.components.vocabulary import CertifiedSamplingContext

    rows, local_vocab, hidden = 4, 1024, 64
    same_source = torch.randn(1, hidden).bfloat16().expand(rows, hidden).contiguous()
    stack = _build_certified_head(
        monkeypatch,
        rows=rows,
        local_vocab=local_vocab,
        hidden=hidden,
        source=same_source,
        seed=13,
    )
    head = stack.head
    assert int(head.cta_mask.sum().item()) == head.mask_tiles
    assert int(head.cta_mask.min().item()) == 1
    assert int(head._benchmark_mask.sum().item()) > 0
    assert bool(head._benchmark_mask.any())

    # Overlapping static buffers fail eagerly before BF16 GEMV execution.
    records = stack.records
    valid_ctx = _cert_context_mapping(rows)
    shared_storage = torch.zeros(rows * local_vocab, dtype=torch.float32)
    head.local_output = shared_storage.view(rows, local_vocab)
    head.cta_mask = shared_storage.view(torch.uint8)[: head.mask_tiles]
    records["gemv_tiles"].clear()
    with pytest.raises(ValueError, match="must not overlap"):
        head(stack.source, cert_context=valid_ctx)
    assert records["gemv_tiles"] == []
    # Overlap between local_output and coarse logits raises the same eager guard.
    overlap_holder = []
    overlap_stack = _build_certified_head(
        monkeypatch,
        rows=rows,
        local_vocab=local_vocab,
        hidden=hidden,
        coarse_fn=lambda src, weight, out: overlap_holder[0].coarse_logits,
        seed=14,
    )
    overlap_head = overlap_stack.head
    overlap_holder.append(overlap_head)
    aliased = torch.zeros(rows * local_vocab, dtype=torch.float32)
    overlap_head.local_output = aliased.view(rows, local_vocab)
    overlap_head.coarse_logits = aliased.view(rows, local_vocab)
    overlap_head.projection.output = overlap_head.coarse_logits
    overlap_stack.records["gemv_tiles"].clear()
    with pytest.raises(ValueError, match="must not overlap"):
        overlap_head(
            overlap_stack.source, cert_context=_cert_context_mapping(rows)
        )
    assert overlap_stack.records["gemv_tiles"] == []

    # make_fx fake tracing with CertifiedSamplingContext uses zero data_ptr and no host scalar branches.
    real_head_stack = _build_certified_head(
        monkeypatch, rows=rows, local_vocab=local_vocab, hidden=hidden, seed=15
    )
    trace_head = real_head_stack.head
    source = real_head_stack.source
    l2_norm = torch.ones(rows, dtype=torch.float32)
    trace_contexts = [
        CertifiedSamplingContext(
            temperature=torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float32),
            seeds=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            active=torch.tensor([1, 1, 1, 1], dtype=torch.int32),
            eligible=torch.tensor([1, 1, 1, 1], dtype=torch.int32),
            use_gumbel=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
            force_all=torch.tensor([0], dtype=torch.int32),
        ),
        CertifiedSamplingContext(
            temperature=torch.tensor([0.5, 0.0, 0.0, 0.0], dtype=torch.float32),
            seeds=torch.tensor([9, 8, 7, 6], dtype=torch.int64),
            positions=torch.tensor([4, 5, 6, 7], dtype=torch.int64),
            active=torch.tensor([1, 0, 1, 0], dtype=torch.int32),
            eligible=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
            use_gumbel=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
            force_all=torch.tensor([1], dtype=torch.int32),
        ),
    ]
    graph_targets = []
    original_data_ptr = torch.Tensor.data_ptr
    data_ptr_calls = []

    def guarded_data_ptr(self):
        data_ptr_calls.append(1)
        raise AssertionError("data_ptr called during certified head capture")

    for index, context in enumerate(trace_contexts):
        def traced_source(x):
            return trace_head(x, l2_norm=l2_norm, cert_context=context)

        torch.Tensor.data_ptr = guarded_data_ptr
        try:
            graph = make_fx(
                traced_source,
                tracing_mode="fake",
                _allow_non_fake_inputs=True,
                _disable_torch_fn_metadata_mode=True,
            )(source)
        finally:
            torch.Tensor.data_ptr = original_data_ptr
        assert data_ptr_calls == []
        assert graph is not None
        targets = tuple(
            str(node.target)
            for node in graph.graph.nodes
            if node.op == "call_function"
        )
        graph_targets.append(targets)
        assert not any("local_scalar_dense" in target for target in targets)
        assert not any(target.endswith(".item") for target in targets)
    assert graph_targets[0] == graph_targets[1]

    # Multi-row union, rows sharing a tile, alternating force_all replays, no stale state.
    replay_stack = _build_certified_head(
        monkeypatch,
        rows=rows,
        local_vocab=local_vocab,
        hidden=hidden,
        seed=16,
    )
    replay_head = replay_stack.head
    replay_source = replay_stack.source
    dense = replay_stack.dense
    first = replay_head(replay_source, cert_context=_cert_context_mapping(rows))
    mask_first = replay_head.cta_mask.clone()
    per_row_keep = dense + 1e-3 >= (dense.amax(dim=-1, keepdim=True) - 1e-3)
    row_tile_keep = per_row_keep.reshape(rows, head.mask_tiles, 16).any(dim=2)
    assert int(row_tile_keep.sum(dim=0).max().item()) >= 2
    expected_union = row_tile_keep.any(dim=0)
    assert torch.equal(mask_first.to(torch.bool), expected_union)

    ineligible = _cert_context_mapping(
        rows, force_all=torch.tensor([1], dtype=torch.int32)
    )
    second = replay_head(replay_source, cert_context=ineligible)
    assert int(replay_head.force_all_buf.item()) == 1
    assert int(replay_head.cta_mask.sum().item()) == replay_head.mask_tiles
    assert torch.equal(second, dense)
    third = replay_head(replay_source, cert_context=_cert_context_mapping(rows))
    assert int(replay_head.force_all_buf.item()) == 0
    assert torch.equal(replay_head.cta_mask, mask_first)
    assert torch.equal(third, first)
    fourth = replay_head(replay_source, cert_context=_cert_context_mapping(rows))
    assert int(replay_head.force_all_buf.item()) == 0
    assert torch.equal(replay_head.cta_mask, mask_first)
    assert torch.equal(fourth, first)

    # Rank-uniform AOT tracing: vocab_offset is a tensor binding, not a baked
    # rank-specific Python integer literal.
    def _scalar_literals(value):
        literals = []

        def visit(item):
            if isinstance(item, torch.fx.Node):
                return
            if isinstance(item, (bool, int, float, str)):
                literals.append(item)
            elif isinstance(item, (list, tuple)):
                for child in item:
                    visit(child)
            elif isinstance(item, dict):
                for child in item.values():
                    visit(child)

        visit(value)
        return tuple(literals)

    trace_summaries = {}
    for cert_sampled in (False, True):
        graphs = []
        for offset in (0, 1024):
            rank_stack = _build_certified_head(
                monkeypatch,
                rows=2,
                local_vocab=1024,
                hidden=64,
                seed=21,
                vocab_offset=offset,
                logical_vocab_size=2048,
                cert_sampled=cert_sampled,
            )
            rank_head = rank_stack.head
            if cert_sampled:
                rank_context = CertifiedSamplingContext(
                    temperature=torch.tensor([0.5, 0.5], dtype=torch.float32),
                    seeds=torch.tensor([5, 6], dtype=torch.int64),
                    positions=torch.tensor([0, 1], dtype=torch.int64),
                    active=torch.tensor([1, 1], dtype=torch.int32),
                    eligible=torch.tensor([1, 1], dtype=torch.int32),
                    use_gumbel=torch.tensor([1, 1], dtype=torch.int32),
                    force_all=torch.tensor([0], dtype=torch.int32),
                )
            else:
                rank_context = CertifiedSamplingContext(
                    temperature=torch.zeros(2, dtype=torch.float32),
                    seeds=torch.zeros(2, dtype=torch.int64),
                    positions=torch.zeros(2, dtype=torch.int64),
                    active=torch.ones(2, dtype=torch.int32),
                    eligible=torch.ones(2, dtype=torch.int32),
                    use_gumbel=torch.zeros(2, dtype=torch.int32),
                    force_all=torch.zeros(1, dtype=torch.int32),
                )

            def traced_source(x):
                return rank_head(x, cert_context=rank_context)

            graph = make_fx(
                traced_source,
                tracing_mode="fake",
                _allow_non_fake_inputs=True,
                _disable_torch_fn_metadata_mode=True,
            )(rank_stack.source)
            graphs.append(graph)
        summaries = []
        for graph in graphs:
            summaries.append(
                tuple(
                    (node.op, str(node.target), _scalar_literals(node.args),
                     _scalar_literals(node.kwargs))
                    for node in graph.graph.nodes
                )
            )
        assert summaries[0] == summaries[1], cert_sampled
        trace_summaries[cert_sampled] = summaries[0]

    vocabulary_tree = ast.parse(Path(vocabulary.__file__).read_text())
    vocabulary_functions = {
        node.name: node
        for node in vocabulary_tree.body
        if isinstance(node, ast.FunctionDef)
    }
    for kernel_name in ("_k_cert_lo", "_k_cert_mask"):
        kernel = vocabulary_functions[kernel_name]
        arg_names = [arg.arg for arg in kernel.args.args]
        assert "VocabularyOffset" in arg_names
        assert "vocab_offset" not in arg_names
        assert any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "tl"
            and call.func.attr == "load"
            and call.args
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == "VocabularyOffset"
            for call in ast.walk(kernel)
        ), kernel_name
    head_class = next(
        node
        for node in vocabulary_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PreparedCertifiedVocabularyHead"
    )
    run_certified = next(
        node
        for node in head_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_certified"
    )
    for kernel_name in ("_k_cert_lo", "_k_cert_mask"):
        invocations = []
        for node in ast.walk(run_certified):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Subscript)
                and isinstance(func.value, ast.Call)
                and isinstance(func.value.func, ast.Attribute)
                and func.value.func.attr == "wrap_triton"
                and func.value.args
                and isinstance(func.value.args[0], ast.Name)
                and func.value.args[0].id == kernel_name
            ):
                continue
            invocations.append(node)
        assert invocations, kernel_name
        for call in invocations:
            self_attrs = [
                arg.attr
                for arg in call.args
                if isinstance(arg, ast.Attribute)
                and isinstance(arg.value, ast.Name)
                and arg.value.id == "self"
            ]
            assert "vocabulary_offset" in self_attrs, kernel_name
            assert "vocab_offset" not in self_attrs, kernel_name

    # Single-writer tile mask kernel: exactly one store to CtaMask.
    tree = ast.parse(Path(vocabulary.__file__).read_text())
    mask_kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_k_cert_mask"
    )
    stores = []
    for node in ast.walk(mask_kernel):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "store"
            and node.args
        ):
            first_arg = node.args[0]
            if isinstance(first_arg, ast.BinOp):
                first_arg = first_arg.left
            if isinstance(first_arg, ast.Name) and first_arg.id == "CtaMask":
                stores.append(node)
    assert len(stores) == 1
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "atomic_add"
        for node in ast.walk(mask_kernel)
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_w2r06_greedy_block_child":
        _w2r06_greedy_block_child()


def test_item2_force_all_fallback_on_every_ineligible_condition():
    from hyperflare_recipes.components.vocabulary import (
        cert_compute_cta_mask,
        cert_compute_local_candidates,
        cert_row_eligible,
    )

    rows, local_vocab = 1, 32
    torch.manual_seed(77)
    coarse = torch.randn(rows, local_vocab)
    bounds = torch.ones(local_vocab)
    l2_norm = torch.ones(rows)
    base_kwargs = dict(
        temperature=torch.full((rows,), 0.5),
        top_p=torch.ones(rows),
        top_k=torch.zeros(rows, dtype=torch.int32),
        min_p=torch.zeros(rows),
        has_penalties=torch.zeros(rows, dtype=torch.bool),
        grammar_enabled=torch.zeros(rows, dtype=torch.bool),
        logprobs_requested=torch.zeros(rows, dtype=torch.bool),
        needs_full_z=torch.zeros(rows, dtype=torch.bool),
        cert_sampled=torch.ones(rows, dtype=torch.bool),
    )
    ineligible_cases = [
        {"logprobs_requested": torch.ones(rows, dtype=torch.bool)},
        {"top_p": torch.full((rows,), 0.9)},
        {"top_k": torch.full((rows,), 5, dtype=torch.int32)},
        {"min_p": torch.full((rows,), 0.01)},
        {"has_penalties": torch.ones(rows, dtype=torch.bool)},
        {"grammar_enabled": torch.ones(rows, dtype=torch.bool)},
        {"needs_full_z": torch.ones(rows, dtype=torch.bool)},
        {"temperature": torch.full((rows,), 0.5), "cert_sampled": torch.zeros(rows, dtype=torch.bool)},
    ]
    for updates in ineligible_cases:
        kwargs = {**base_kwargs, **updates}
        assert bool(cert_row_eligible(**kwargs).item()) is False
        result = cert_compute_local_candidates(
            coarse,
            bounds,
            l2_norm=l2_norm,
            noise_fn=None,
            **{
                key: value
                for key, value in kwargs.items()
                if key != "cert_sampled"
            },
            cert_sampled=bool(kwargs["cert_sampled"][0].item()),
        )
        assert result["force_all"] is True
        assert bool(torch.isneginf(result["candidates"]).all())
        mask = cert_compute_cta_mask(
            coarse,
            bounds,
            l2_norm=l2_norm,
            thresh=torch.zeros(rows),
            xn=result["xn"],
            nscale=result["nscale"],
            eps=result["eps"],
            force_all=True,
            eligible=result["eligible"],
            cert_sampled=bool(kwargs["cert_sampled"][0].item()),
            **{
                key: value
                for key, value in kwargs.items()
                if key not in ("cert_sampled",)
            },
        )
        assert mask.dtype == torch.uint8
        assert int(mask.sum().item()) == int(mask.numel())

    for bad_l2 in (float("nan"), float("inf")):
        result = cert_compute_local_candidates(
            coarse,
            bounds,
            l2_norm=torch.full((rows,), bad_l2),
            temperature=torch.zeros(rows),
            cert_sampled=True,
        )
        assert result["force_all"] is True
        assert bool(torch.isneginf(result["candidates"]).all())
        mask = cert_compute_cta_mask(
            coarse,
            bounds,
            l2_norm=torch.full((rows,), bad_l2),
            thresh=torch.zeros(rows),
            temperature=torch.zeros(rows),
            cert_sampled=True,
            force_all=result["force_all"],
            eligible=result["eligible"],
            xn=result["xn"],
            nscale=result["nscale"],
            eps=result["eps"],
        )
        assert int(mask.sum().item()) == int(mask.numel())

    normal = cert_compute_local_candidates(
        coarse, bounds, l2_norm=l2_norm, temperature=torch.zeros(rows), cert_sampled=True
    )
    assert normal["force_all"] is False
    for bad_thresh in (float("nan"), float("inf"), -float("inf")):
        mask = cert_compute_cta_mask(
            coarse,
            bounds,
            l2_norm=l2_norm,
            thresh=torch.full((rows,), bad_thresh),
            temperature=torch.zeros(rows),
            cert_sampled=True,
            force_all=False,
            eligible=normal["eligible"],
            xn=normal["xn"],
            nscale=normal["nscale"],
            eps=normal["eps"],
        )
        assert int(mask.sum().item()) == int(mask.numel())


def test_item2_vocabulary_sampling_empty_rank_zero_nan():
    from hyperflare_recipes.components import vocabulary_sampling as vs

    good_logits = torch.tensor([[1.0, 2.0, 4.0, 0.5, -1.0, 0.0, -2.0, 1.5]])
    expected_winner = 2
    for empty_count, good_rank in ((1, 3), (2, 2), (3, 1), (4, 0)):
        empty = torch.full_like(good_logits, -float("inf"))
        ranks = [empty] * 4
        if empty_count < 4:
            ranks[good_rank] = good_logits
        result = vs.score_tiles_empty_rank_reference(ranks)
        assert result["nan_count"] == 0
        for rank in range(4):
            if rank != good_rank or empty_count == 4:
                assert result["mass"][rank, 0].item() == 0.0
                assert bool(torch.isfinite(result["probabilities"][rank]).all())
        if empty_count < 4:
            assert result["valid"].all()
            assert result["winner"][0].item() == good_rank * 8 + expected_winner
            assert result["mass"][good_rank, 0].item() == pytest.approx(1.0, abs=1e-5)
        else:
            assert not bool(result["valid"].any())
            assert result["winner"][0].item() == -1
            assert float(result["total_mass"][0].item()) == 0.0

    source = Path(vs.__file__).read_text()
    tree = ast.parse(source)
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }

    def _is_neg_inf(node):
        if not (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)):
            return False
        operand = node.operand
        if isinstance(operand, ast.Constant) and isinstance(operand.value, (int, float)):
            return math.isinf(operand.value)
        if (
            isinstance(operand, ast.Call)
            and isinstance(operand.func, ast.Name)
            and operand.func.id == "float"
            and len(operand.args) == 1
            and isinstance(operand.args[0], ast.Constant)
            and operand.args[0].value == "inf"
        ):
            return True
        return False

    def _guarded_where_exp_ids(node):
        guarded = set()
        for candidate in ast.walk(node):
            if not (
                isinstance(candidate, ast.Call)
                and isinstance(candidate.func, ast.Attribute)
                and isinstance(candidate.func.value, ast.Name)
                and candidate.func.value.id == "tl"
                and candidate.func.attr == "where"
                and candidate.args
            ):
                continue
            test = candidate.args[0]
            has_guard = any(
                isinstance(compare, ast.Compare)
                and len(compare.ops) == 1
                and isinstance(compare.ops[0], ast.Gt)
                and _is_neg_inf(compare.comparators[0])
                for compare in ast.walk(test)
            )
            if not has_guard:
                continue
            for sub in ast.walk(candidate):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "tl"
                    and sub.func.attr == "exp"
                ):
                    guarded.add(id(sub))
        return guarded

    checked = []
    for name in ("_score_tiles", "_reduce_row_summary_cg", "_reduce_rows_summary_cg_2d"):
        function = functions[name]
        guarded = _guarded_where_exp_ids(function)
        exp_calls = [
            sub
            for sub in ast.walk(function)
            if isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "tl"
            and sub.func.attr == "exp"
        ]
        assert exp_calls, name
        assert all(id(call) in guarded for call in exp_calls), name
        checked.append(name)
    assert checked == ["_score_tiles", "_reduce_row_summary_cg", "_reduce_rows_summary_cg_2d"]


def test_item2_certified_lm_head_opt_in_default_off_and_sm89_preserved(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.components import vocabulary
    from hyperflare_recipes.recipes.deepseek41.recipe import (
        RECIPE,
        DeepSeek41Parameters,
    )
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    assert DeepSeek41Parameters().certified_lm_head is False
    assert RECIPE.parameters.certified_lm_head is False
    import inspect
    from hyperflare_recipes.recipes.deepseek41 import decoder as decoder_module

    assert (
        inspect.signature(
            vocabulary.PreparedCertifiedVocabularyHead.__init__
        ).parameters["cert_sampled"].default
        is False
    )
    decoder_tree = ast.parse(Path(decoder_module.__file__).read_text())
    head_calls = [
        node
        for node in ast.walk(decoder_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "PreparedCertifiedVocabularyHead"
    ]
    assert len(head_calls) == 1
    cert_arg = next(
        kw for kw in head_calls[0].keywords if kw.arg == "cert_sampled"
    )
    assert DeepSeek41Parameters().coupled_gumbel_speculation is False
    assert ast.unparse(cert_arg.value) == "bool(self.coupled_gumbel_speculation)"
    with pytest.raises(TypeError):
        DeepSeek41Parameters(certified_lm_head=1)
    sm89_policy = DeepSeek41TP3Policy.resolve(world_size=8, is_sm89=True)
    assert sm89_policy.decode.certified_lm_head is False
    sm121_policy = DeepSeek41TP3Policy.resolve(world_size=4, is_sm121=True)
    assert sm121_policy.decode.certified_lm_head is False
    opted_in = DeepSeek41TP3Policy.resolve(
        world_size=4, is_sm121=True, certified_lm_head=True
    )
    assert opted_in.decode.certified_lm_head is True
    sm103_context = ParameterContext(
        gpus=_sm12_gpus((10, 3), 4),
        world_size=4,
        checkpoint=RECIPE.checkpoints[0],
    )
    with pytest.raises(UsageError, match="certified-lm-head"):
        replace(RECIPE.parameters, certified_lm_head=True).validate(sm103_context)

    rows, local_vocab, hidden = 2, 1024, 64
    torch.manual_seed(555)
    source = torch.randn(rows, hidden).bfloat16()
    weight = torch.randn(local_vocab, hidden).bfloat16()
    bounds = torch.zeros(local_vocab, dtype=torch.float32)
    local_output = torch.empty(rows, local_vocab, dtype=torch.float32)
    gathered_output = torch.empty(rows, local_vocab, dtype=torch.float32)

    def _attempt(weight_shape=None, rows_arg=rows, local_vocab_arg=local_vocab,
                 local_dtype=torch.float32):
        if weight_shape is None:
            weight_shape = (local_vocab_arg, hidden)
        src = torch.zeros(rows_arg, hidden).bfloat16() if rows_arg != rows else source
        w = torch.zeros(weight_shape).bfloat16() if weight_shape != tuple(weight.shape) else weight
        b = torch.zeros(local_vocab_arg, dtype=torch.float32)
        out = torch.empty(
            rows_arg if rows_arg > 0 else 1, local_vocab_arg, dtype=local_dtype
        )
        gathered = torch.empty(rows_arg if rows_arg > 0 else 1, local_vocab_arg, dtype=torch.float32)
        return vocabulary.PreparedCertifiedVocabularyHead(
            src,
            w,
            object(),
            b,
            out,
            gathered,
            runtime=None,
            session=None,
            coordinator=None,
            name="head",
            gather=False,
        )

    with pytest.raises(ValueError, match="local_vocab >= 1024"):
        _attempt(local_vocab_arg=1008)
    with pytest.raises(ValueError, match="divisible by 16"):
        _attempt(local_vocab_arg=1032)
    with pytest.raises(ValueError, match="1..16 rows"):
        _attempt(rows_arg=17, local_vocab_arg=1024)
    with pytest.raises(ValueError, match="1..16 rows"):
        _attempt(rows_arg=0, local_vocab_arg=1024)
    with pytest.raises(ValueError, match="FP32"):
        _attempt(local_dtype=torch.bfloat16)

    true_logits = source.float() @ weight.float().T
    calls = []

    class _FakeQuantizedProjection:
        def __init__(self, source_arg, coarse_weight, output, **kwargs):
            calls.append(("coarse", tuple(output.shape), output.dtype, kwargs.get("activation_mode")))
            self.output = output

        def functional(self, **kwargs):
            self.output = None
            return self

        def __call__(self, source_arg):
            return true_logits.clone() if self.output is None else self.output.copy_(true_logits)

    remote_bad_flag = [False]

    class _FakeGather:
        def __init__(self, source_arg, output, **kwargs):
            self.source_shape = tuple(source_arg.shape)
            self.output_shape = tuple(output.shape)
            self.output = output
            calls.append(("gather", self.source_shape, self.output_shape))

        def functional(self, **kwargs):
            return self

        def __call__(self, source_arg, output=None):
            out = self.output if output is None else output
            cols = source_arg.shape[1]
            world = out.shape[1] // cols
            out_view = out.view(source_arg.shape[0], world, cols)
            out_view.zero_()
            out_view[:, :, 0].fill_(-float("inf"))
            out_view[:, 0, :].copy_(source_arg)
            if remote_bad_flag[0] and world > 1:
                out_view[:, 1, 1].fill_(1.0)
            return out

    class _FakeGemv:
        def query_from_call(self, source_arg, weight_arg, out=None, cta_mask=None):
            calls.append(
                ("query", tuple(source_arg.shape), tuple(weight_arg.shape),
                 tuple(out.shape), tuple(cta_mask.shape), cta_mask.dtype)
            )
            return SimpleNamespace(cta_mask=cta_mask)

        def plan(self, query):
            calls.append(("plan",))
            return SimpleNamespace()

        def bf16_gemv_masked(self, source_arg, weight_arg, cta_mask, *, out=None,
                             plan=None, flags=None):
            calls.append(("gemv", int(cta_mask.sum().item()), tuple(out.shape), flags is not None))
            true = source_arg.float() @ weight_arg.float().T
            mask_bool = cta_mask.to(torch.bool).repeat_interleave(vocabulary.CERT_TILE_N)
            out.copy_(
                torch.where(
                    mask_bool[None, :], true, torch.full_like(true, -float("inf"))
                )
            )
            return out

    monkeypatch.setattr(vocabulary, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(vocabulary, "PreparedAllGather", _FakeGather)
    fake_gemv = _FakeGemv()
    monkeypatch.setattr(vocabulary, "bf16_gemv", fake_gemv)

    runtime = SimpleNamespace(world_size=4, max_batch_size=16)
    head = vocabulary.PreparedCertifiedVocabularyHead(
        source,
        weight,
        object(),
        bounds,
        local_output,
        gathered_output,
        runtime=runtime,
        session=None,
        coordinator=None,
        name="head",
        gather=False,
        cert_sampled=True,
    )
    assert ("coarse", (rows, local_vocab), torch.float32, "a16") in calls
    assert ("gather", (rows, 4), (rows, 16)) in calls
    assert ("query", (rows, hidden), (local_vocab, hidden), (rows, local_vocab),
            (local_vocab // vocabulary.CERT_TILE_N,), torch.uint8) in calls

    # No certified context falls back to force_all with all CTA tiles enabled.
    fallback = head(source, l2_norm=torch.ones(rows, dtype=torch.float32))
    assert head.force_all_buf.item() == 1
    assert int(head.cta_mask.sum().item()) == head.cta_mask.numel()
    assert torch.equal(fallback[:, :local_vocab], true_logits)
    assert calls[-1][0] == "gemv" and calls[-1][1] == head.cta_mask.numel()

    context = {
        "temperature": torch.zeros(rows, dtype=torch.float32),
        "seeds": torch.zeros(rows, dtype=torch.int64),
        "positions": torch.zeros(rows, dtype=torch.int64),
        "top_p": torch.ones(rows, dtype=torch.float32),
        "top_k": torch.zeros(rows, dtype=torch.int32),
        "min_p": torch.zeros(rows, dtype=torch.float32),
        "has_penalties": torch.zeros(rows, dtype=torch.bool),
        "grammar_enabled": torch.zeros(rows, dtype=torch.bool),
        "logprobs_requested": torch.zeros(rows, dtype=torch.bool),
        "needs_full_z": torch.zeros(rows, dtype=torch.bool),
    }
    local_output.fill_(float("nan"))
    certified = head(
        source,
        l2_norm=torch.ones(rows, dtype=torch.float32),
        cert_context=context,
    )
    assert head.force_all_buf.item() == 0
    assert 0 < int(head.cta_mask.sum().item()) < head.cta_mask.numel()
    assert certified.shape == (rows, local_vocab)
    assert certified.argmax(dim=1).tolist() == true_logits.argmax(dim=1).tolist()
    kept = head.cta_mask.to(torch.bool).repeat_interleave(vocabulary.CERT_TILE_N)
    assert torch.equal(certified[:, kept], true_logits[:, kept])
    assert bool(torch.isneginf(certified[:, ~kept]).all())

    head.functional(session=None, dynamic_indices=False)
    assert head.local_output is None and head.coarse_logits is None
    functional = head(
        source,
        l2_norm=torch.ones(rows, dtype=torch.float32),
        cert_context=context,
    )
    assert functional.shape == (rows, local_vocab)
    assert functional.argmax(dim=1).tolist() == true_logits.argmax(dim=1).tolist()

    # Cross-rank force_all propagation: another rank flagging bad=1.0 forces all CTA tiles locally.
    remote_bad_flag[0] = True
    try:
        propagated = head(
            source,
            l2_norm=torch.ones(rows, dtype=torch.float32),
            cert_context=context,
        )
        assert head.force_all_buf.item() == 1
        assert int(head.cta_mask.sum().item()) == head.cta_mask.numel()
        assert torch.equal(propagated, true_logits)
    finally:
        remote_bad_flag[0] = False

    # PCIe DcpAllToAll cert_runtime with vocabulary_runtime=None (vocabulary_parallel=True)
    # sizes the candidate gather to the channel's exact 32 FP32 words (64 BF16 columns).
    calls.clear()
    pcie_cert_runtime = SimpleNamespace(world_size=4, heads_per_rank=1, query_head_dim=64)
    pcie_head = vocabulary.PreparedCertifiedVocabularyHead(
        source,
        weight,
        object(),
        bounds,
        torch.empty(rows, local_vocab, dtype=torch.float32),
        torch.empty(rows, local_vocab, dtype=torch.float32),
        runtime=None,
        cert_runtime=pcie_cert_runtime,
        session=None,
        coordinator=None,
        name="head.pcie",
        gather=False,
        cert_sampled=True,
    )
    assert pcie_head.cand_cols == 32
    assert pcie_head.cand_world == 4
    assert ("gather", (rows, 32), (rows, 128)) in calls


# ---------------------------------------------------------------------------
# Item 5b: Fused router top-k and collapse L2 norm
# ---------------------------------------------------------------------------


def test_item5b_sm121_roce_policy_enables_fused_router_topk_and_sm89_disables(monkeypatch):
    from hyperflare_recipes.components import moe
    from hyperflare_recipes.recipes.deepseek41 import decoder
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    for world in (3, 4):
        roce = DeepSeek41TP3Policy.resolve(
            world_size=world, is_sm121=True, is_roce=True
        )
        assert roce.decode.fused_router_topk is True
        pcie = DeepSeek41TP3Policy.resolve(
            world_size=world, is_sm121=False, is_roce=False
        )
        assert pcie.decode.fused_router_topk is False
    sm89 = DeepSeek41TP3Policy.resolve(world_size=8, is_sm89=True)
    assert sm89.decode.fused_router_topk is False

    policy = SimpleNamespace(decode=SimpleNamespace(fused_router_topk=True))
    weights_experts = SimpleNamespace(router=torch.zeros(4, 64, dtype=torch.bfloat16))
    device = torch.device("cuda", 0)
    monkeypatch.setattr(decoder, "is_sm89", lambda value: False)
    monkeypatch.setattr(decoder, "supports_fused_router_topk", lambda value: True)
    base = dict(
        policy=policy,
        use_ffn_fused_mhc=True,
        has_megakernel=False,
        tokens=4,
        device=device,
        experts=8,
        top_k=2,
        weights_experts=weights_experts,
    )
    assert decoder._can_use_fused_router_topk(**base) is True
    assert decoder._can_use_fused_router_topk(**{**base, "policy": None}) is False
    assert decoder._can_use_fused_router_topk(
        **{**base, "policy": SimpleNamespace(decode=SimpleNamespace(fused_router_topk=False))}
    ) is False
    assert decoder._can_use_fused_router_topk(**{**base, "use_ffn_fused_mhc": False}) is False
    assert decoder._can_use_fused_router_topk(**{**base, "has_megakernel": True}) is False
    assert decoder._can_use_fused_router_topk(**{**base, "tokens": 0}) is False
    assert decoder._can_use_fused_router_topk(**{**base, "tokens": 17}) is False
    assert decoder._can_use_fused_router_topk(
        **{**base, "weights_experts": SimpleNamespace(router=None)}
    ) is False
    monkeypatch.setattr(decoder, "is_sm89", lambda value: True)
    assert decoder._can_use_fused_router_topk(**base) is False
    monkeypatch.setattr(decoder, "is_sm89", lambda value: False)
    monkeypatch.setattr(decoder, "supports_fused_router_topk", lambda value: False)
    assert decoder._can_use_fused_router_topk(**base) is False
    assert callable(moe.supports_fused_router_topk)


def test_item5b_prepared_fused_router_topk_wiring_vision_bias_and_teardown(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components import moe

    compiled = []

    def _fake_compile(*args, **kwargs):
        compiled.append((args, kwargs))
        return SimpleNamespace(split_k=2, n_blocks=2)

    monkeypatch.setattr(
        moe,
        "_fused_router_topk",
        SimpleNamespace(compile_fused_router_topk=_fake_compile),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (12, 1))
    monkeypatch.setattr(torch.cuda, "current_device", lambda *args: 0)

    class _Session:
        pass

    session = _Session()
    tokens, hidden, experts, top_k = 4, 64, 8, 2
    handles = []
    try:
        with FakeTensorMode():
            device = torch.device("cuda", 0)
            weight = torch.zeros((experts, hidden), dtype=torch.bfloat16, device=device)
            normalized = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
            logits = torch.zeros((tokens, experts), dtype=torch.float32, device=device)
            scratch = moe.RouterScratch.allocate(
                tokens, device, experts=experts, top_k=top_k
            )
            correction = torch.zeros((experts,), dtype=torch.float32, device=device)
            gate_bias_vl = torch.ones((experts,), dtype=torch.float32, device=device)
            image_mask = torch.ones((tokens,), dtype=torch.bool, device=device)
            num_valid = torch.tensor([tokens], dtype=torch.int32, device=device)
            head = moe.PreparedFusedRouterTopK(
                normalized,
                weight,
                logits,
                scratch,
                session=session,
                name="router",
                score_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=2.75,
                correction_bias=correction,
                image_correction_bias=gate_bias_vl,
                image_mask=image_mask,
                num_valid_tokens=num_valid,
            )
            handles.append(head._handle)
            assert head.correction_bias is correction
            assert head.image_correction_bias is gate_bias_vl
            assert head._bound_image_mask is image_mask
            assert head._bound_num_valid_tokens is num_valid
            assert head.has_image_bias is True and head.has_valid_tokens is True
            assert head.routed_scaling_factor == 2.75
            assert head.partials.shape == (2, 2, tokens, 16)
            assert head.arrive_counter.shape == (3,)
            assert len(compiled) == 1
            compile_args, compile_kwargs = compiled[0]
            assert compile_args == (0, hidden, experts, top_k)
            assert compile_kwargs["max_rows"] == tokens
            assert compile_kwargs["score_func"] == "sigmoid"
            assert compile_kwargs["renormalize"] is True
            assert compile_kwargs["has_correction_bias"] is True
            assert compile_kwargs["has_image_bias"] is True
            assert compile_kwargs["has_valid_tokens"] is True
            assert compile_kwargs["use_pdl"] is True
            assert handles[0] in moe._FUSED_ROUTER_TOPK_RUNNERS
            assert head._handle in moe._SESSION_FUSED_ROUTER_HANDLES.get(session, ())

            def _forward(x):
                return head(x, image_mask=image_mask, num_valid_tokens=num_valid)

            gm = make_fx(
                _forward,
                tracing_mode="fake",
                _allow_non_fake_inputs=True,
                _disable_torch_fn_metadata_mode=True,
            )(normalized)
            op_names = {
                node.target._schema.name
                for node in gm.graph.nodes
                if node.op == "call_function"
                and isinstance(node.target, torch._ops.OpOverload)
            }
            assert "flare::fused_router_topk" in op_names

            wrapper = SimpleNamespace(
                fused_router_topk=head,
                decoder=SimpleNamespace(layers=[SimpleNamespace(fused_router_topk=head)]),
            )
            collected = moe.collect_fused_router_resources(wrapper, wrapper)
            assert collected == (head,)

            head.close()
            head.close()
            assert head._handle is None
            assert handles[0] not in moe._FUSED_ROUTER_TOPK_RUNNERS
            with pytest.raises(RuntimeError, match="closed"):
                head(normalized, image_mask=image_mask, num_valid_tokens=num_valid)

            second = moe.PreparedFusedRouterTopK(
                normalized,
                weight,
                logits,
                scratch,
                session=session,
                name="router2",
                score_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=2.75,
                correction_bias=correction,
                image_correction_bias=gate_bias_vl,
                image_mask=image_mask,
                num_valid_tokens=num_valid,
            )
            handles.append(second._handle)
            assert second._handle in moe._FUSED_ROUTER_TOPK_RUNNERS
            moe.close_session_fused_routers(session)
            assert handles[1] not in moe._FUSED_ROUTER_TOPK_RUNNERS
            assert session not in moe._SESSION_FUSED_ROUTER_HANDLES
            moe.close_session_fused_routers(session)
            second.close()
            assert second._handle is None and second._closed is True
            closer = moe.FusedRouterCloser(session=None, resources=(head, second))
            closer.close()
            closer.close()

            # Device admission rejects SM89, non-SM12x, and unsupported SM12 revisions.
            for capability in ((8, 9), (9, 0), (10, 3), (12, 2)):
                monkeypatch.setattr(
                    torch.cuda, "get_device_capability", lambda *args, cap=capability: cap
                )
                with pytest.raises(ValueError, match="SM120 or SM121"):
                    moe.PreparedFusedRouterTopK(
                        normalized,
                        weight,
                        logits,
                        scratch,
                        session=session,
                        name="reject",
                        score_func="sigmoid",
                        renormalize=True,
                        routed_scaling_factor=1.0,
                        correction_bias=correction,
                    )
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (12, 1))

        # Real CPU tensors are rejected before capability probing.
        cpu_weight = torch.zeros((experts, hidden), dtype=torch.bfloat16)
        cpu_normalized = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
        cpu_logits = torch.zeros((tokens, experts), dtype=torch.float32)
        cpu_scratch = moe.RouterScratch.allocate(
            tokens, torch.device("cpu"), experts=experts, top_k=top_k
        )
        with pytest.raises(ValueError, match="CUDA tensors"):
            moe.PreparedFusedRouterTopK(
                cpu_normalized,
                cpu_weight,
                cpu_logits,
                cpu_scratch,
                session=session,
                name="cpu",
                top_k=top_k,
            )
    finally:
        for handle in handles:
            moe._FUSED_ROUTER_TOPK_RUNNERS.pop(int(handle), None)
        moe._SESSION_FUSED_ROUTER_HANDLES.pop(session, None)
        moe._SESSION_FUSED_ROUTER_HANDLES_STRONG.pop(id(session), None)


def test_item5b_collapse_rmsnorm_return_l2_norm_parity_and_backward_compat():
    from hyperflare_recipes.recipes.deepseek41.attention import collapse_rmsnorm
    from hyperflare_recipes.recipes.deepseek41.decoder import _collapse_and_normalize

    torch.manual_seed(808)
    rows, hidden = 8, 32
    residual = torch.randn(rows, 4, hidden).bfloat16()
    pre_mix = torch.softmax(torch.randn(rows, 4), dim=-1)
    weight = torch.randn(hidden)
    baseline = collapse_rmsnorm(residual, pre_mix, weight, 1e-5)
    baseline_unnormed = collapse_rmsnorm(
        residual, pre_mix, weight, 1e-5, write_unnormed=True
    )
    assert torch.equal(
        collapse_rmsnorm(residual, pre_mix, weight, 1e-5, return_l2_norm=False), baseline
    )
    compat_unnormed = collapse_rmsnorm(
        residual, pre_mix, weight, 1e-5, write_unnormed=True, return_l2_norm=False
    )
    assert torch.equal(compat_unnormed[0], baseline_unnormed[0])
    assert torch.equal(compat_unnormed[1], baseline_unnormed[1])

    def _check_result(result, expected_out, expected_l2):
        out, l2 = result
        assert torch.equal(out, expected_out)
        assert l2.dtype == torch.float32
        assert l2.shape == (expected_out.shape[0],)
        reference = expected_out.float().square().sum(dim=-1).sqrt()
        torch.testing.assert_close(l2, reference, atol=1e-5, rtol=0.0)

    out, l2 = collapse_rmsnorm(residual, pre_mix, weight, 1e-5, return_l2_norm=True)
    assert torch.equal(out, baseline)
    _check_result((out, l2), out, l2)
    unnormed, out, l2 = collapse_rmsnorm(
        residual, pre_mix, weight, 1e-5, write_unnormed=True, return_l2_norm=True
    )
    assert torch.equal(unnormed, baseline_unnormed[0])
    assert torch.equal(out, baseline)
    _check_result((out, l2), out, l2)

    indices = torch.tensor([0, 3, 5, 7], dtype=torch.int64)
    out, l2 = collapse_rmsnorm(
        residual, pre_mix, weight, 1e-5, indices=indices, return_l2_norm=True
    )
    expected = collapse_rmsnorm(residual, pre_mix, weight, 1e-5, indices=indices)
    assert torch.equal(out, expected)
    _check_result((out, l2), out, l2)
    coll, out, l2 = collapse_rmsnorm(
        residual,
        pre_mix,
        weight,
        1e-5,
        indices=indices,
        write_unnormed=True,
        return_l2_norm=True,
    )
    _check_result((out, l2), out, l2)

    slice_range = (1, 3, rows // 2)
    out, l2 = collapse_rmsnorm(
        residual, pre_mix, weight, 1e-5, slice_range=slice_range, return_l2_norm=True
    )
    expected = collapse_rmsnorm(
        residual, pre_mix, weight, 1e-5, slice_range=slice_range
    )
    assert torch.equal(out, expected)
    _check_result((out, l2), out, l2)

    self_norm = weight
    doc_out, doc_l2 = _collapse_and_normalize(
        residual, pre_mix, self_norm, 1e-5, return_l2_norm=True
    )
    torch.testing.assert_close(doc_l2, doc_out.float().square().sum(dim=-1).sqrt(), atol=1e-5, rtol=0.0)
    doc_out2, doc_l2 = _collapse_and_normalize(
        residual, pre_mix, self_norm, 1e-5, samples=indices, return_l2_norm=True
    )
    torch.testing.assert_close(doc_l2, doc_out2.float().square().sum(dim=-1).sqrt(), atol=1e-5, rtol=0.0)
    doc_out3, doc_coll, doc_l2 = _collapse_and_normalize(
        residual, pre_mix, self_norm, 1e-5, return_collapsed=True, return_l2_norm=True
    )
    torch.testing.assert_close(doc_l2, doc_out3.float().square().sum(dim=-1).sqrt(), atol=1e-5, rtol=0.0)


# ---------------------------------------------------------------------------
# W2R-01: real PreparedLayer construction with SM121 RoCE overlap + fused routing
# ---------------------------------------------------------------------------


def test_w2r01_real_prepared_layer_sm121_roce_overlap_fused_router_and_shared_expert(
    monkeypatch,
):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import expert_overlap, moe
    from hyperflare_recipes.recipes.deepseek41 import decoder
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy
    from ignition.preparation.scratch import ScratchArena

    base_runners = dict(moe._FUSED_ROUTER_TOPK_RUNNERS)
    _install_fused_router_fake_compiler(monkeypatch)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **k: None)
    monkeypatch.setattr(expert_overlap, "register_finalizer", lambda *a, **k: None)
    monkeypatch.setattr(decoder, "_link_fused_mhc_sublayer", lambda *a, **k: None)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *a, **k: None)
    from b12x.norm import mhc as b12x_mhc
    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *a, **k: True)

    class _FakeComponent:
        plan = SimpleNamespace(handle=1)

        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class _FakeAttention(_FakeComponent):
        def plans(self):
            return ()

    class _FakeSplitMHC(_FakeComponent):
        pass

    class _FakeFusedMHC(_FakeComponent):
        @staticmethod
        def fits(*args, **kwargs):
            return True

        def __init__(self, *args, **kwargs):
            self.prefetch_tensors = ()

        def set_l2_prefetch_tensors(self, tensors):
            self.prefetch_tensors = tuple(tensors)
            return True

    class _FakeProjection:
        def __init__(self, source, weight, output, **kwargs):
            self.output = output
            self.weight = weight
            self.bias = None
            self.plan = SimpleNamespace(handle=101 + len(self.__dict__))
            self.is_fused_swiglu_down = False
            self.is_fused_act_down = False
            self.activation_scale = None

        def functional(self, **kwargs):
            return self

    class _FakeMLP:
        def __init__(self, source, weights, gate_up, intermediate, output, **kwargs):
            self.up_projection = _FakeProjection(source, None, gate_up)
            self.down_projection = _FakeProjection(intermediate, None, output)
            self.intermediate = intermediate
            self.activation = "swiglu"
            self.swiglu_limit = kwargs.get("swiglu_limit", float("inf"))
            self.round_silu = kwargs.get("round_silu", True)
            self.activation_plan = None
            self.fused_swiglu_down = None
            self.fused_act_down = None

        def functional(self, **kwargs):
            return self

    class _FakeExperts(_FakeComponent):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.plan = SimpleNamespace(handle=10)
            self.output_layout = None
            self.supports_preinit_scatter = False
            self.supports_strided_a = False

    for name, value in (
        ("PreparedMHC", _FakeComponent),
        ("PreparedAttention", _FakeAttention),
        ("PreparedMHCPost", _FakeComponent),
        ("PreparedRoutedExperts", _FakeExperts),
        ("PreparedMLP", _FakeMLP),
        ("SplitLaggedMHC", _FakeSplitMHC),
        ("PreparedFusedMhcAllReducePostYNorm", _FakeFusedMHC),
        ("PreparedAllReduce", _FakeComponent),
        ("PreparedChunkedAllReduce", _FakeComponent),
        ("UnquantizedProjection", _FakeComponent),
        ("PreparedRouter", _FakeComponent),
    ):
        monkeypatch.setattr(decoder, name, value)

    class _FakeArena(ScratchArena):
        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=0)

    text = {
        "rms_norm_eps": 1e-6,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
        "swiglu_limit": 10.0,
        "n_routed_experts": 8,
    }
    cases = (
        (4, "decode", False),
        (3, "decode", False),
        (4, "draft", True),
    )
    try:
        for world_size, mode, dspark in cases:
            for tokens in (1, 4, 16):
                with FakeTensorMode():
                    device = torch.device("cuda", 0)
                    scratch = decoder.Scratch.allocate(
                        tokens, 1, world_size, device, experts=8, top_k=2
                    )
                    residual_weights = {
                        name: torch.zeros(
                            4 if name.startswith("hc_") else 5120,
                            dtype=torch.float32 if name.startswith("hc_") else torch.bfloat16,
                            device=device,
                        )
                        for name in (
                            "hc_attn_fn", "hc_attn_scale", "hc_attn_base",
                            "attn_norm.weight", "hc_ffn_fn", "hc_ffn_scale",
                            "hc_ffn_base", "ffn_norm.weight",
                        )
                    }
                    experts = SimpleNamespace(
                        vision_correction=None,
                        router=torch.zeros(8, 5120, dtype=torch.bfloat16, device=device),
                        correction=torch.zeros(8, dtype=torch.float32, device=device),
                        experts=SimpleNamespace(),
                        shared=SimpleNamespace(gate_up=None, down=None),
                        hot_map=None,
                    )
                    weights = SimpleNamespace(
                        engram=None,
                        attention=None,
                        residual=residual_weights,
                        experts=experts,
                    )
                    metadata = SimpleNamespace(
                        token_ids=torch.zeros(tokens, dtype=torch.int64, device=device)
                    )
                    policy = DeepSeek41TP3Policy.resolve(
                        world_size=world_size,
                        prefill_chunk_size=4096,
                        dspark=dspark,
                        is_sm121=True,
                        is_roce=True,
                    )
                    assert policy.decode.roce_l2_prefetch is True
                    assert policy.decode.fused_router_topk is True
                    workspace = _FakeArena(device, overlap=True)
                    session = type("_Session", (), {})()
                    layer = None
                    try:
                        layer = decoder.PreparedLayer(
                            3,
                            weights,
                            None,
                            scratch,
                            metadata,
                            SimpleNamespace(config=SimpleNamespace(text=text)),
                            None,
                            shard=SimpleNamespace(world_size=world_size, rank=0),
                            mode=mode,
                            runtime=SimpleNamespace(),
                            coordinator=None,
                            session=session,
                            name="layer",
                            workspace=workspace,
                            carry=False,
                            defer_post=True,
                            policy=policy,
                        )
                        assert layer.fused_router_topk is not None
                        assert layer.router is None
                        assert layer.router_projection is None
                        assert layer.concurrent_shared is not None
                        assert isinstance(
                            layer.concurrent_shared, expert_overlap.ConcurrentSharedExpert
                        )
                        assert layer.concurrent_shared.parallel_plans == (layer.experts.plan,)
                        assert layer.fused_router_resources() == (layer.fused_router_topk,)
                        assert len(workspace._parallel_plans) >= 2
                        assert all(
                            layer.experts.plan in group for group in workspace._parallel_plans
                        )
                        handle = layer.fused_router_topk._handle
                        assert handle in moe._FUSED_ROUTER_TOPK_RUNNERS
                        assert handle in moe._SESSION_FUSED_ROUTER_HANDLES.get(session, ())
                        layer.close()
                        assert handle not in moe._FUSED_ROUTER_TOPK_RUNNERS
                        assert layer.fused_router_topk is None
                        assert session not in moe._SESSION_FUSED_ROUTER_HANDLES
                        layer.close()
                        layer = None
                    finally:
                        if layer is not None:
                            shared = getattr(layer, "concurrent_shared", None)
                            if shared is not None:
                                expert_overlap._SHARED_OWNERS.pop(
                                    getattr(shared, "handle", -1), None
                                )
                            layer.close()
    finally:
        expert_overlap._SHARED_OWNERS.clear()
        assert moe._FUSED_ROUTER_TOPK_RUNNERS == base_runners
        assert not moe._SESSION_FUSED_ROUTER_HANDLES
        assert not moe._SESSION_FUSED_ROUTER_HANDLES_STRONG


# ---------------------------------------------------------------------------
# W2R-02: production generation / draft rounds wire device certification context
# ---------------------------------------------------------------------------


def test_w2r02_prepared_generation_alternating_certified_context_runs_and_prunes(monkeypatch):
    from hyperflare_recipes.components import paged_generation as pg, vocabulary
    from ignition.components.sampling import DeviceRequestState, RequestAdmission

    stack = _build_certified_head(
        monkeypatch, rows=1, local_vocab=1024, hidden=64, seed=5
    )
    head = stack.head
    source = stack.source
    dense = stack.dense

    monkeypatch.setattr(pg, "publish_single_token_grammar_proposals", lambda *a, **k: None)
    monkeypatch.setattr(pg, "save_hidden", lambda *a, **k: None)

    state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=64, capacity=4)
    state.admit(
        0,
        RequestAdmission(
            generation=7,
            seed=0x8000000000000001,
            max_new_tokens=8,
            temperature=1.0,
            top_k=-1,
            top_p=1.0,
        ),
        [0],
    )
    slots = torch.tensor([0], dtype=torch.int32)
    generations = torch.tensor([7], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    sample_enabled = torch.tensor([1], dtype=torch.int32)

    captured = {}
    completion_calls = []

    class _Completion:
        logprobs = None
        grammar_delivery = None

        def run(self, logits):
            completion_calls.append(logits.clone())

        def record_completion(self):
            pass

    class _Decoder:
        use_certified_head = True
        vocabulary_runtime = None

        def __init__(self):
            self.head = head
            self.pool = SimpleNamespace(last_hidden=torch.zeros(4, 64, dtype=torch.bfloat16))
            self.scratch = SimpleNamespace(
                logits=torch.empty(1, 1024, dtype=torch.float32)
            )

        def __call__(self, metadata, cert_context=None):
            captured["cert_context"] = cert_context
            self.scratch.logits = head(source, cert_context=cert_context)
            return source, self.scratch.logits, None, ()

    class _Batch:
        rows = 1
        requests = state
        inputs = SimpleNamespace(
            row_slot_ids=slots,
            row_generations=generations,
            live_rows=live_rows,
            sample_enabled=sample_enabled,
        )

        def validate(self):
            return torch.zeros(1), True

        def begin(self, validation, *, present=True):
            return SimpleNamespace(
                state_rows=torch.zeros(1, dtype=torch.int64),
                lengths=torch.ones(1, dtype=torch.int32),
            )

        def finish(self, metadata):
            pass

    generation = pg.PreparedGeneration.__new__(pg.PreparedGeneration)
    generation.decoder = _Decoder()
    generation.batch = _Batch()
    generation._completion_outputs = None
    generation.sequence = torch.zeros(1, dtype=torch.int64)
    generation._rows = 1
    generation.sample = True
    generation.absorb_context = False
    generation.completion = _Completion()
    generation.context = None
    generation.validation = lambda value: value

    def reset_neutral():
        state.parameters.zero_()
        state.parameters[0].copy_(torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0]))
        state.grammar_enabled.zero_()
        generation.completion.logprobs = None

    def replay():
        stack.records["coarse"].clear()
        stack.records["gemv_tiles"].clear()
        head.local_output.fill_(float("nan"))
        generation._run()
        context = captured["cert_context"]
        output = completion_calls[-1]
        return context, output

    reset_neutral()
    eligible_ctx, eligible_out = replay()
    eligible_mask = head.cta_mask.clone()
    eligible_tiles = int(eligible_mask.sum().item())
    assert eligible_ctx.force_all.tolist() == [0]
    assert eligible_ctx.eligible.tolist() == [1]
    assert int(head.force_all_buf.item()) == 0
    assert 0 < eligible_tiles < head.mask_tiles
    assert any(item[0] == "call" for item in stack.records["coarse"])
    assert stack.records["gemv_tiles"][-1] == (eligible_tiles, head.mask_tiles)
    assert int(eligible_out.argmax(dim=1).item()) == int(dense.argmax(dim=1).item())
    kept_tokens = eligible_mask.to(torch.bool).repeat_interleave(vocabulary.CERT_TILE_N)
    assert torch.equal(eligible_out[:, kept_tokens], dense[:, kept_tokens])
    assert torch.isneginf(eligible_out[:, ~kept_tokens]).all()

    # Ineligible positive temperature under PreparedSampling fails closed to full Z.
    reset_neutral()
    state.parameters[0, 0] = 0.7
    temp_ctx, temp_out = replay()
    assert temp_ctx.force_all.tolist() == [1]
    assert temp_ctx.use_gumbel.tolist() == [0]
    assert temp_ctx.eligible.tolist() == [0]
    assert int(head.force_all_buf.item()) == 1
    assert int(head.cta_mask.sum().item()) == head.mask_tiles
    assert stack.records["gemv_tiles"][-1] == (head.mask_tiles, head.mask_tiles)
    assert torch.equal(temp_out, dense)

    # The same prepared object replays alternating eligible/ineligible requests with no stale state.
    reset_neutral()
    again_ctx, again_out = replay()
    assert again_ctx.force_all.tolist() == [0]
    assert torch.equal(head.cta_mask, eligible_mask)
    assert torch.equal(again_out, eligible_out)

    reset_neutral()
    state.parameters[0, 3] = 1.1
    penalty_ctx, penalty_out = replay()
    assert penalty_ctx.force_all.tolist() == [1]
    assert int(head.force_all_buf.item()) == 1
    assert int(head.cta_mask.sum().item()) == head.mask_tiles
    assert torch.equal(penalty_out, dense)

    reset_neutral()
    state.grammar_enabled[0] = 1
    grammar_ctx, grammar_out = replay()
    assert grammar_ctx.force_all.tolist() == [1]
    assert int(head.force_all_buf.item()) == 1
    assert int(head.cta_mask.sum().item()) == head.mask_tiles
    assert torch.equal(grammar_out, dense)

    reset_neutral()
    generation.completion.logprobs = SimpleNamespace(
        requested=torch.ones(state.capacity, dtype=torch.bool)
    )
    logprobs_ctx, logprobs_out = replay()
    assert logprobs_ctx.force_all.tolist() == [1]
    assert int(head.force_all_buf.item()) == 1
    assert int(head.cta_mask.sum().item()) == head.mask_tiles
    assert torch.equal(logprobs_out, dense)

    reset_neutral()
    final_ctx, final_out = replay()
    assert final_ctx.force_all.tolist() == [0]
    assert torch.equal(head.cta_mask, eligible_mask)
    assert torch.equal(final_out, eligible_out)


def test_w2r02_parallel_draft_verify_gumbel_greedy_compact_and_inactive_rows(monkeypatch):
    from hyperflare_recipes.components import (
        parallel_draft as pd,
        vocabulary,
        vocabulary_sampling,
    )
    from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN
    from hyperflare_recipes.components.vocabulary import CertifiedSamplingContext
    from ignition.components.sampling import DeviceRequestState, RequestAdmission
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams

    monkeypatch.setattr(pd, "save_hidden", lambda *a, **k: None)
    monkeypatch.setattr(seams, "loaded_if_ready", lambda device: None)

    local_vocab, hidden = 1024, 64
    torch.manual_seed(110)
    weight = torch.randn(local_vocab, hidden).bfloat16()

    def build_round(
        *,
        batch_size,
        width,
        temperature,
        vocabulary_parallel,
        compact_head=False,
        live_rows=1,
        capacity=4,
        rng_matches=True,
        rng_offset=13,
        gumbel_seed=0x8000000000000003,
        active_mask=None,
        cert_sampled=False,
    ):
        source_rows = batch_size * width
        source = torch.randn(source_rows, hidden).bfloat16()
        stack = _build_certified_head(
            monkeypatch,
            rows=source_rows,
            local_vocab=local_vocab,
            hidden=hidden,
            weight=weight,
            source=source,
            cert_sampled=cert_sampled,
        )
        head = stack.head
        state = DeviceRequestState.allocate(
            torch.device("cpu"), vocab_size=local_vocab, capacity=capacity
        )
        state.admit(
            0,
            RequestAdmission(
                generation=7,
                seed=gumbel_seed,
                max_new_tokens=8,
                temperature=1.0,
                top_k=-1,
                top_p=1.0,
            ),
            [0],
        )
        state.generation.fill_(7)
        state.status.fill_(1)
        for row in range(capacity):
            state.parameters[row].copy_(
                torch.tensor([temperature, 1.0, 0.0, 1.0, 0.0, 0.0])
            )
        slots = torch.arange(batch_size, dtype=torch.int32) % capacity
        generations = torch.full((batch_size,), 7, dtype=torch.int64)
        if active_mask is None:
            active_mask = torch.arange(batch_size) < live_rows
        inputs = SimpleNamespace(
            row_slot_ids=slots,
            row_generations=generations,
            live_rows=torch.tensor([live_rows], dtype=torch.int32),
            query_lengths=torch.full((batch_size,), width, dtype=torch.int32),
            page_tables=torch.zeros((capacity, 2), dtype=torch.int32),
            request_state_rows=torch.ones((capacity, 8), dtype=torch.int64),
            token_ids=torch.zeros(batch_size * width, dtype=torch.int64),
        )
        owner = SimpleNamespace(
            inputs=inputs,
            requests=state,
            sequence=torch.zeros(1, dtype=torch.int64),
            pool=SimpleNamespace(
                last_hidden=torch.zeros(
                    (batch_size * width, hidden), dtype=torch.bfloat16
                )
            ),
            completion=None,
            weights=SimpleNamespace(
                config=SimpleNamespace(text={"hidden_size": hidden})
            ),
            scratch=SimpleNamespace(),
            vocabulary_parallel_sampling=vocabulary_parallel,
        )
        captured = {}

        class _Decoder:
            use_certified_head = True
            accepts_draft_ctx = False
            accepts_draft_surv = False
            supports_early_embed_prefetch = False
            commits_hidden = False
            returns_context_angles = False

            def __init__(self):
                self.compact_head = compact_head
                self.head = head

            def __call__(self, metadata, cert_context=None, **kwargs):
                captured["metadata"] = metadata
                captured["cert_context"] = cert_context
                result = head(source, cert_context=cert_context)
                captured["head_output"] = result.clone()
                return source, result.view(batch_size, width, local_vocab), None, ()

            def commit(self, counts, records, metadata):
                pass

        proposal = SimpleNamespace(
            before=torch.zeros(batch_size, dtype=torch.int64),
            active=active_mask,
            candidates=torch.zeros((batch_size, width), dtype=torch.int64),
            drafts=torch.zeros((batch_size, width - 1), dtype=torch.int64),
            valid=torch.ones((batch_size, width - 1), dtype=torch.bool),
            rotary_offsets=None,
            features=None,
            confidence=None,
            early_embed_prefetched=False,
            tile_masses=None,
            norm_stats=None,
        )
        if vocabulary_parallel and width > 1:
            proposal.tile_masses = torch.zeros(
                (batch_size, width, (local_vocab + 255) // 256),
                dtype=torch.float32,
            )
        if vocabulary_parallel:
            class _Target:
                grammar_delivery = None
                has_raw_lse = False

                def run(self, logits, drafts, **kwargs):
                    return (
                        torch.zeros((batch_size, width, local_vocab)),
                        torch.ones((batch_size, width), dtype=torch.bool),
                        None,
                    )
        else:
            class _Target:
                grammar_delivery = None
                layout = {
                    "probabilities": ((batch_size, width, local_vocab), torch.float32),
                    "valid": ((batch_size, width), torch.bool),
                }

                def run(self, scratch, logits, **kwargs):
                    scratch["probabilities"].fill_(0.1)
                    scratch["valid"].fill_(True)
        target = _Target()

        class _Verify:
            grammar_delivery = None
            layout = {}

            def __init__(self):
                self.rng = SimpleNamespace(
                    generation=torch.full(
                        (capacity,), 7 if rng_matches else 9, dtype=torch.int64
                    ),
                    target_offset=torch.full(
                        (capacity,), rng_offset, dtype=torch.int64
                    ),
                )

            def run(self, *args, **kwargs):
                return SimpleNamespace(
                    valid=torch.ones(batch_size, dtype=torch.bool)
                )

        verify = _Verify()

        class _Commit:
            logprobs = None

            def __call__(self, logits, *, acceptance, inputs, **kwargs):
                return SimpleNamespace(
                    emitted_count=torch.ones(batch_size, dtype=torch.int64)
                )

        operation = pd.PreparedParallelDraftRound.__new__(pd.PreparedParallelDraftRound)
        operation.owner = owner
        operation.batch = batch_size
        operation.width = width
        operation.vocabulary_parallel = vocabulary_parallel
        operation.operations = (target, None, verify, _Commit())
        operation.decoder = _Decoder()
        operation.context = None
        operation.use_compact_target_logits = False
        operation.sparse_verification = False
        operation.point_mass_proposal = False
        operation.deferred_vocab_norm = False
        operation.overlap_context = False
        operation.overlap_context_main = False
        operation.target_token_capacity = batch_size * width
        operation.fuse_decode_prologue = False
        operation.draft = None
        operation.target_mass_shape = (
            batch_size, width, (local_vocab + 255) // 256
        )
        operation.draft_mass_shape = (
            batch_size, width - 1, (local_vocab + 255) // 256
        )
        operation.name = "round"
        return SimpleNamespace(
            operation=operation,
            proposal=proposal,
            head=head,
            stack=stack,
            captured=captured,
            state=state,
        )

    # Production Wave 2 vocabulary-parallel T>0 fails closed (CERT=1) to full BF16 GEMV.
    production_t = build_round(
        batch_size=1,
        width=1,
        temperature=0.5,
        vocabulary_parallel=True,
        live_rows=1,
        rng_matches=True,
        rng_offset=13,
        gumbel_seed=0x8000000000000003,
    )
    assert production_t.head.cert_mode == 1
    production_t.operation.verify(probabilities=None, proposal=production_t.proposal)
    production_ctx = production_t.captured["cert_context"]
    assert isinstance(production_ctx, CertifiedSamplingContext)
    assert production_ctx.temperature.tolist() == [0.5]
    assert production_ctx.use_gumbel.tolist() == [0]
    assert production_ctx.eligible.tolist() == [0]
    assert production_ctx.force_all.tolist() == [1]
    assert int(production_t.head.force_all_buf.item()) == 1
    assert int(production_t.head.cta_mask.sum().item()) == production_t.head.mask_tiles
    assert production_t.stack.records["gemv_tiles"][-1] == (
        production_t.head.mask_tiles,
        production_t.head.mask_tiles,
    )
    assert torch.equal(
        production_t.captured["head_output"], production_t.stack.dense
    )

    # Production Wave 2 greedy T=0 on width=1 vocabulary-parallel activates CERT=1 pruning.
    production_g1 = build_round(
        batch_size=1,
        width=1,
        temperature=0.0,
        vocabulary_parallel=True,
        live_rows=1,
        rng_matches=True,
        rng_offset=13,
        gumbel_seed=0x8000000000000003,
    )
    assert production_g1.head.cert_mode == 1
    production_g1.operation.verify(probabilities=None, proposal=production_g1.proposal)
    g1_ctx = production_g1.captured["cert_context"]
    assert g1_ctx.temperature.tolist() == [0.0]
    assert g1_ctx.use_gumbel.tolist() == [0]
    assert g1_ctx.eligible.tolist() == [1]
    assert g1_ctx.force_all.tolist() == [0]
    assert int(production_g1.head.force_all_buf.item()) == 0
    g1_mask = production_g1.head.cta_mask.clone()
    g1_tiles = int(g1_mask.sum().item())
    assert 0 < g1_tiles < production_g1.head.mask_tiles
    assert production_g1.stack.records["gemv_tiles"][-1] == (
        g1_tiles,
        production_g1.head.mask_tiles,
    )
    g1_dense_winner = int(production_g1.stack.dense[0].argmax().item())
    assert bool(g1_mask[g1_dense_winner // 16].item())
    assert (
        int(production_g1.captured["head_output"][0].argmax().item())
        == g1_dense_winner
    )
    g1_kept = g1_mask.to(torch.bool).repeat_interleave(16)
    assert torch.equal(
        production_g1.captured["head_output"][:, g1_kept],
        production_g1.stack.dense[:, g1_kept],
    )
    assert torch.isneginf(production_g1.captured["head_output"][:, ~g1_kept]).all()

    # Production Wave 2 greedy T=0 on width=4 vocabulary-parallel also prunes.
    greedy = build_round(
        batch_size=1,
        width=4,
        temperature=0.0,
        vocabulary_parallel=True,
        live_rows=1,
    )
    assert greedy.head.cert_mode == 1
    greedy.operation.verify(probabilities=None, proposal=greedy.proposal)
    greedy_context = greedy.captured["cert_context"]
    assert greedy_context.temperature.tolist() == [0.0, 0.0, 0.0, 0.0]
    assert greedy_context.use_gumbel.tolist() == [0, 0, 0, 0]
    assert greedy_context.eligible.tolist() == [1, 1, 1, 1]
    assert greedy_context.force_all.tolist() == [0]
    assert int(greedy.head.force_all_buf.item()) == 0
    greedy_mask = greedy.head.cta_mask.clone()
    greedy_tiles = int(greedy_mask.sum().item())
    assert 0 < greedy_tiles < greedy.head.mask_tiles
    assert greedy.stack.records["gemv_tiles"][-1] == (greedy_tiles, greedy.head.mask_tiles)
    for row in range(4):
        dense_winner = int(greedy.stack.dense[row].argmax().item())
        assert bool(greedy_mask[dense_winner // 16].item())
        assert int(greedy.captured["head_output"][row].argmax().item()) == dense_winner

    # Explicit Wave 3 CERT=2 direct-Gumbel opt-in path remains intact.
    wave3 = build_round(
        batch_size=1,
        width=1,
        temperature=0.5,
        vocabulary_parallel=True,
        live_rows=1,
        rng_matches=True,
        rng_offset=13,
        gumbel_seed=0x8000000000000003,
        cert_sampled=True,
    )
    assert wave3.head.cert_sampled is True and wave3.head.cert_mode == 2
    wave3_inputs = wave3.operation.owner.inputs
    wave3_rng = wave3.operation.operations[2].rng
    wave3_ctx = vocabulary.build_cert_context_from_requests(
        wave3.state,
        wave3_inputs.row_slot_ids,
        wave3_inputs.row_generations[:1],
        wave3_inputs.live_rows,
        wave3.head.rows,
        1,
        width=1,
        consumer="vocabulary_parallel",
        rng_generation=wave3_rng.generation,
        rng_offset=wave3_rng.target_offset,
        allow_gumbel=True,
    )
    expected_seed = int(wave3.state.seed[0].view(torch.int64).item()) ^ TARGET_RNG_DOMAIN
    assert int(wave3_ctx.seeds[0].item()) == expected_seed
    assert wave3_ctx.positions.tolist() == [13]
    assert wave3_ctx.temperature.tolist() == [0.5]
    assert wave3_ctx.use_gumbel.tolist() == [1]
    assert wave3_ctx.eligible.tolist() == [1]
    assert wave3_ctx.active.tolist() == [1]
    assert wave3_ctx.force_all.tolist() == [0]
    wave3_out = wave3.head(wave3.stack.source, cert_context=wave3_ctx)
    head = wave3.head
    assert int(head.force_all_buf.item()) == 0
    mask = head.cta_mask.clone()
    active_tiles = int(mask.sum().item())
    assert 0 < active_tiles < head.mask_tiles
    assert wave3.stack.records["gemv_tiles"][-1] == (active_tiles, head.mask_tiles)
    dense = wave3.stack.dense
    token_ids = torch.arange(local_vocab, dtype=torch.int64)
    noise = _independent_gumbel_noise(
        torch.tensor([expected_seed], dtype=torch.int64),
        torch.tensor([13], dtype=torch.int64),
        token_ids[None, :],
    )
    dense_scores = dense / 0.5 + noise
    expected_winner = int(dense_scores.argmax(dim=1).item())
    assert bool(mask[expected_winner // 16].item())
    masked_scores = torch.where(
        mask.to(torch.bool).repeat_interleave(16)[None, :],
        dense_scores,
        torch.full_like(dense_scores, -float("inf")),
    )
    assert int(masked_scores.argmax(dim=1).item()) == expected_winner
    kept_w3 = mask.to(torch.bool).repeat_interleave(16)
    assert int((wave3_out / 0.5 + noise).argmax(dim=1).item()) == expected_winner
    reference = vocabulary_sampling.score_tiles_empty_rank_reference(
        [dense],
        temperature=torch.tensor([0.5]),
        seeds=torch.tensor([expected_seed], dtype=torch.int64),
        positions=torch.tensor([13], dtype=torch.int64),
        noise_fn=_independent_gumbel_noise,
    )
    assert int(reference["winner"][0].item()) == expected_winner
    assert reference["nan_count"] == 0
    assert torch.equal(wave3_out[0, kept_w3], dense[0, kept_w3])

    # Width=4 speculative T>0 cannot use Gumbel coupling under PreparedSampling -> full Z.
    warm = build_round(
        batch_size=1, width=4, temperature=0.7, vocabulary_parallel=False, live_rows=1
    )
    warm.operation.verify(probabilities=None, proposal=warm.proposal)
    warm_context = warm.captured["cert_context"]
    assert warm_context.temperature.tolist() == pytest.approx(
        [0.7, 0.7, 0.7, 0.7], rel=1e-6
    )
    assert warm_context.use_gumbel.tolist() == [0, 0, 0, 0]
    assert warm_context.eligible.tolist() == [0, 0, 0, 0]
    assert warm_context.force_all.tolist() == [1]
    assert int(warm.head.force_all_buf.item()) == 1
    assert int(warm.head.cta_mask.sum().item()) == warm.head.mask_tiles
    assert warm.stack.records["gemv_tiles"][-1] == (
        warm.head.mask_tiles,
        warm.head.mask_tiles,
    )
    assert torch.equal(warm.captured["head_output"], warm.stack.dense)

    # compact_head=True with query_start_loc/lengths and 3 inactive padded rows still prunes.
    compact = build_round(
        batch_size=4,
        width=4,
        temperature=0.0,
        vocabulary_parallel=False,
        compact_head=True,
        live_rows=1,
        capacity=4,
        active_mask=torch.tensor([True, False, False, False]),
    )
    compact.operation.verify(probabilities=None, proposal=compact.proposal)
    compact_context = compact.captured["cert_context"]
    metadata = compact.captured["metadata"]
    assert metadata.query_start_loc.tolist() == [0, 4, 4, 4, 4]
    assert metadata.lengths.tolist() == [4, 0, 0, 0]
    assert compact_context.active.tolist() == [1, 1, 1, 1] + [0] * 12
    assert compact_context.eligible.tolist() == [1, 1, 1, 1] + [0] * 12
    assert compact_context.force_all.tolist() == [0]
    assert int(compact.head.force_all_buf.item()) == 0
    compact_mask = compact.head.cta_mask.clone()
    compact_tiles = int(compact_mask.sum().item())
    assert 0 < compact_tiles < compact.head.mask_tiles
    assert compact.stack.records["gemv_tiles"][-1] == (
        compact_tiles,
        compact.head.mask_tiles,
    )
    for row in range(4):
        dense_winner = int(compact.stack.dense[row].argmax().item())
        assert bool(compact_mask[dense_winner // 16].item())
        assert int(compact.captured["head_output"][row].argmax().item()) == dense_winner


# ---------------------------------------------------------------------------
# W2R-03: exact padded TP3 vocabulary counterexample
# ---------------------------------------------------------------------------


def test_w2r03_exact_tp3_padded_vocabulary_greedy_and_gumbel_counterexamples(monkeypatch):
    from hyperflare_recipes.components import vocabulary

    world, local_vocab, logical_vocab = 3, 43136, 129280
    valid_on_rank2 = logical_vocab - 2 * local_vocab
    assert valid_on_rank2 == 43008
    coarse_ranks = [torch.full((1, local_vocab), -1.0) for _ in range(world)]
    coarse_ranks[2][:, valid_on_rank2:] = 0.0
    true_ranks = [coarse.clone() for coarse in coarse_ranks]
    bound = 1.001 * 5120 * (2.0 ** -21) * 2.0
    bounds_ranks = [torch.full((local_vocab,), bound) for _ in range(world)]
    l2_norms = [torch.ones(1) for _ in range(world)]

    greedy = vocabulary.cert_prune_and_verify(
        true_ranks,
        coarse_ranks,
        bounds_ranks,
        l2_norm=l2_norms,
        temperature=torch.zeros(1),
        seeds=torch.zeros(1, dtype=torch.int64),
        positions=torch.zeros(1, dtype=torch.int64),
        cert_sampled=True,
        logical_vocab_size=logical_vocab,
    )
    assert greedy["mismatches"] == 0
    assert greedy["nan_count"] == 0
    assert greedy["force_all"] is False
    assert int(greedy["winner"][0]) < logical_vocab
    assert int(greedy["masks"][2][valid_on_rank2 // 16:].sum()) == 0
    assert sum(int(mask.sum()) for mask in greedy["masks"]) > 0

    # Seed 214 makes padding token 129386 the noisy argmax if padding is not excluded.
    seed = torch.tensor([214], dtype=torch.int64)
    temp = torch.tensor([0.5], dtype=torch.float32)
    full_ids = torch.arange(world * local_vocab, dtype=torch.int64)
    noise = vocabulary.cert_token_noise_cpu(
        seed[:, None], torch.zeros((1, 1), dtype=torch.int64), full_ids[None, :]
    )[0]
    full_true = torch.cat([rank[0] for rank in true_ranks])
    raw_scores = full_true / 0.5 + noise
    assert int(raw_scores.argmax()) == 129386
    valid_ids = full_ids < logical_vocab
    dense_valid_winner = int(full_ids[valid_ids][raw_scores[valid_ids].argmax()])
    assert dense_valid_winner == 32068

    gumbel = vocabulary.cert_prune_and_verify(
        true_ranks,
        coarse_ranks,
        bounds_ranks,
        l2_norm=l2_norms,
        temperature=temp,
        seeds=seed,
        positions=torch.zeros(1, dtype=torch.int64),
        cert_sampled=True,
        logical_vocab_size=logical_vocab,
    )
    assert gumbel["mismatches"] == 0
    assert gumbel["nan_count"] == 0
    assert gumbel["force_all"] is False
    winner = int(gumbel["winner"][0])
    assert winner == dense_valid_winner
    assert winner < logical_vocab
    assert int(gumbel["masks"][2][valid_on_rank2 // 16:].sum()) == 0
    assert sum(int(mask.sum()) for mask in gumbel["masks"]) > 0

    # Scaled padded rank-2 head at the same logical boundary (128 padding rows).
    local_small = 1024
    logical_small = 3 * local_small - 128
    valid_small = logical_small - 2 * local_small
    assert valid_small == 896
    hidden = 64
    weight = torch.zeros(local_small, hidden, dtype=torch.bfloat16)
    weight[:valid_small, 0] = -1.0
    source = torch.zeros(1, hidden, dtype=torch.bfloat16)
    source[0, 0] = 1.0
    bounds = torch.full((local_small,), 1.001 * hidden * (2.0 ** -21) * 2.0)
    stack = _build_certified_head(
        monkeypatch,
        rows=1,
        local_vocab=local_small,
        hidden=hidden,
        weight=weight,
        source=source,
        bounds=bounds,
        vocab_offset=2 * local_small,
        logical_vocab_size=logical_small,
    )
    head = stack.head
    head_greedy = head(
        source,
        cert_context=_cert_context_mapping(1, temperature=torch.zeros(1)),
    )
    assert int(head.force_all_buf.item()) == 0
    assert int(head.cta_mask[valid_small // 16:].sum()) == 0
    assert int(head.cta_mask[:valid_small // 16].sum()) == valid_small // 16
    assert int(head_greedy.argmax().item()) < logical_small
    assert int(head_greedy.argmax().item()) == 0

    seed_small = torch.tensor([7], dtype=torch.int64)
    head.local_output.fill_(float("nan"))
    head_gumbel = head(
        source,
        cert_context=_cert_context_mapping(
            1,
            temperature=torch.tensor([0.5]),
            seeds=seed_small,
            positions=torch.zeros(1, dtype=torch.int64),
        ),
    )
    assert int(head.force_all_buf.item()) == 0
    assert int(head.cta_mask[valid_small // 16:].sum()) == 0
    assert int(head.cta_mask.sum().item()) > 0
    kept = head.cta_mask.to(torch.bool).repeat_interleave(16)
    small_ids = torch.arange(2 * local_small, 2 * local_small + local_small)
    small_noise = _independent_gumbel_noise(
        seed_small[:, None], torch.zeros((1, 1), dtype=torch.int64), small_ids[None, :]
    )
    small_dense = stack.dense / 0.5 + small_noise
    assert int(small_dense[0].argmax().item()) >= valid_small
    small_valid_winner = int(small_dense[0, :valid_small].argmax().item())
    masked = torch.where(
        kept[None, :], small_dense, torch.full_like(small_dense, -float("inf"))
    )
    assert int(masked.argmax(dim=1).item()) == small_valid_winner
    head_noisy_scores = head_gumbel / 0.5 + small_noise
    assert int(head_noisy_scores.argmax(dim=1).item()) == small_valid_winner


# ---------------------------------------------------------------------------
# W2R-04: exact norm-underflow counterexample, BF16 guards, nonfinite propagation
# ---------------------------------------------------------------------------


def test_w2r04_norm_underflow_counterexample_and_nonfinite_guards(monkeypatch):
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from hyperflare_recipes.components import vocabulary
    from hyperflare_recipes.recipes.deepseek41.attention import collapse_rmsnorm

    rows, hidden = 1024, 5120
    weight_bf16 = torch.zeros(rows, hidden, dtype=torch.bfloat16)
    weight_bf16[0, 0] = (2.0 ** 80) * 1.0625
    weight_bf16[16, 0] = (2.0 ** 80) * 1.125
    weight_bf16[16, 1] = -(2.0 ** 80) * 0.09375
    values = torch.zeros(rows, hidden, dtype=torch.float8_e4m3fn)
    values[0, 0] = 256.0
    values[16, 0] = 288.0
    values[16, 1] = -24.0
    scale_bytes = torch.full((1, rows, hidden // 32), 199, dtype=torch.uint8)
    scale_view = scale_bytes.view(torch.float8_e8m0fnu)
    coarse_weight = MXFP8LinearWeight(
        MXFP8Rows(values, scale_view, scale_view), hidden, hidden, rows
    )
    bounds = vocabulary.certified_head_bounds(weight_bf16, coarse_weight, rows_per_chunk=256)
    coarse_logits = torch.zeros(1, rows, dtype=torch.float32)
    coarse_logits[0, 0] = 1.0
    coarse_logits[0, 16] = 1.03125
    true_logits = torch.zeros(1, rows, dtype=torch.float32)
    true_logits[0, 0] = 1.0625
    true_logits[0, 16] = 1.03125
    source = torch.zeros(1, hidden, dtype=torch.bfloat16)
    source[0, 0] = torch.tensor(2.0 ** -80, dtype=torch.bfloat16)
    source[0, 1] = torch.tensor(2.0 ** -80, dtype=torch.bfloat16)

    expected_norm = (2.0 ** -80) * math.sqrt(2.0)
    xn = vocabulary._cert_compute_xn(torch.zeros(1, rows), None, source)
    assert torch.isfinite(xn).all() and float(xn.item()) > 0.0
    assert math.isclose(
        float(xn.item()), 1.001 * expected_norm, rel_tol=2e-6, abs_tol=0.0
    )

    residual = torch.zeros(1, 4, hidden, dtype=torch.bfloat16)
    residual[0, 0] = source[0]
    pre_mix = torch.zeros(1, 4, dtype=torch.float32)
    pre_mix[0, 0] = 1.0
    out, l2_norm = collapse_rmsnorm(
        residual, pre_mix, torch.ones(hidden), 1.0, return_l2_norm=True
    )
    assert torch.equal(out, source)
    assert torch.isfinite(l2_norm).all() and float(l2_norm.item()) > 0.0
    assert math.isclose(float(l2_norm.item()), expected_norm, rel_tol=2e-6, abs_tol=0.0)

    reference = vocabulary.cert_prune_and_verify(
        [true_logits],
        [coarse_logits],
        [bounds],
        x=source,
        temperature=torch.zeros(1),
        seeds=torch.zeros(1, dtype=torch.int64),
        positions=torch.zeros(1, dtype=torch.int64),
        cert_sampled=True,
    )
    assert int(reference["winner"][0]) == 0
    assert reference["mismatches"] == 0
    assert reference["force_all"] is False
    assert bool(reference["masks"][0][0].item())
    assert int(reference["masks"][0].sum()) == 2

    head_stack = _build_certified_head(
        monkeypatch,
        rows=1,
        local_vocab=rows,
        hidden=hidden,
        weight=weight_bf16,
        source=source,
        bounds=bounds,
        coarse_fn=lambda src, w, out: coarse_logits.clone(),
    )
    head = head_stack.head
    result = head(source, cert_context=_cert_context_mapping(1))
    assert int(head.force_all_buf.item()) == 0
    assert bool(head.cta_mask[0].item()) and bool(head.cta_mask[1].item())
    assert int(head.cta_mask.sum().item()) == 2
    assert int(result.argmax().item()) == 0
    assert math.isclose(float(result[0, 0].item()), 1.0625, rel_tol=1e-6, abs_tol=0.0)
    assert math.isclose(float(result[0, 16].item()), 1.03125, rel_tol=1e-6, abs_tol=0.0)

    # Range safety: near-max BF16, zero, subnormal, and nonfinite inputs.
    for value, scale_ref in (
        (1e37, 1.0),
        (0.0, 0.0),
        (2.0 ** -130, 1.0),
    ):
        vector = torch.zeros(1, hidden, dtype=torch.bfloat16)
        vector[0, 0] = torch.tensor(value, dtype=torch.bfloat16)
        vector[0, 1] = torch.tensor(value, dtype=torch.bfloat16)
        computed = vocabulary._cert_compute_xn(torch.zeros(1, rows), None, vector)
        if value == 0.0:
            assert float(computed.item()) == 0.0
        else:
            fp64 = float(vector[0, 0].double().item()) * math.sqrt(2.0)
            assert math.isfinite(float(computed.item()))
            assert math.isclose(
                float(computed.item()), 1.001 * fp64, rel_tol=1e-5, abs_tol=0.0
            )
    for nonfinite in (float("nan"), float("inf")):
        vector = torch.zeros(1, hidden, dtype=torch.bfloat16)
        vector[0, 0] = torch.tensor(nonfinite, dtype=torch.bfloat16)
        assert math.isinf(float(vocabulary._cert_compute_xn(
            torch.zeros(1, rows), None, vector
        ).item()))
        local = vocabulary.cert_compute_local_candidates(
            coarse_logits,
            bounds,
            x=vector,
            temperature=torch.zeros(1),
            seeds=torch.zeros(1, dtype=torch.int64),
            positions=torch.zeros(1, dtype=torch.int64),
            cert_sampled=True,
        )
        assert bool(local["row_bad"][0].item()) is True
        assert local["force_all"] is True

    # certified_head_bounds guard failures.
    bad_scale = torch.full((1, 32, 2), 127, dtype=torch.uint8)
    bad_scale[0, 0, 0] = 255
    bad_scale_view = bad_scale.view(torch.float8_e8m0fnu)
    zero_vals = torch.zeros(32, 64, dtype=torch.float8_e4m3fn)
    bad_255 = MXFP8LinearWeight(
        MXFP8Rows(zero_vals, bad_scale_view, bad_scale_view), 64, 64, 32
    )
    with pytest.raises(ValueError, match="E8M0 NaN"):
        vocabulary.certified_head_bounds(
            torch.zeros(32, 64, dtype=torch.bfloat16), bad_255
        )
    ok_scale = torch.full((1, 32, 2), 127, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    ok_coarse = MXFP8LinearWeight(
        MXFP8Rows(zero_vals, ok_scale, ok_scale), 64, 64, 32
    )
    nonfinite_head = torch.zeros(32, 64, dtype=torch.bfloat16)
    nonfinite_head[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        vocabulary.certified_head_bounds(nonfinite_head, ok_coarse)
    overflow_vals = torch.zeros(32, 64, dtype=torch.float8_e4m3fn)
    overflow_vals[0, 0] = 448.0
    overflow_scale = torch.full((1, 32, 2), 127, dtype=torch.uint8)
    overflow_scale[0, 0, 0] = 254
    overflow_view = overflow_scale.view(torch.float8_e8m0fnu)
    overflow_coarse = MXFP8LinearWeight(
        MXFP8Rows(overflow_vals, overflow_view, overflow_view), 64, 64, 32
    )
    with pytest.raises(ValueError, match="nonfinite"):
        vocabulary.certified_head_bounds(
            torch.ones(32, 64, dtype=torch.bfloat16), overflow_coarse
        )

    # Nonfinite coarse logits set row_bad and propagate via Cand[:, 1].
    for poison in (float("nan"), float("inf"), -float("inf")):
        coarse = torch.zeros(1, 32, dtype=torch.float32)
        coarse[0, 5] = poison
        local = vocabulary.cert_compute_local_candidates(
            coarse,
            torch.ones(32),
            l2_norm=torch.ones(1),
            temperature=torch.zeros(1),
            seeds=torch.zeros(1, dtype=torch.int64),
            positions=torch.zeros(1, dtype=torch.int64),
            cert_sampled=True,
        )
        assert bool(local["row_bad"][0].item()) is True
        assert local["force_all"] is True
        assert torch.isneginf(local["candidates"]).all()
        verified = vocabulary.cert_prune_and_verify(
            [torch.zeros(1, 32)],
            [coarse],
            [torch.ones(32)],
            l2_norm=[torch.ones(1)],
            temperature=torch.zeros(1),
            seeds=torch.zeros(1, dtype=torch.int64),
            positions=torch.zeros(1, dtype=torch.int64),
            cert_sampled=True,
        )
        assert verified["force_all"] is True
        assert int(verified["masks"][0].sum()) == 2
        assert verified["mismatches"] == 0

    for coarse_value in (float("inf"), -float("inf")):
        head_stack = _build_certified_head(
            monkeypatch,
            rows=1,
            local_vocab=1024,
            hidden=64,
            bounds=torch.ones(1024),
            coarse_fn=lambda src, w, out, value=coarse_value: torch.full((1, 1024), value),
            runtime=SimpleNamespace(
                world_size=4, max_batch_size=16, heads_per_rank=2, query_head_dim=8
            ),
        )
        head = head_stack.head
        output = head(
            head_stack.source,
            cert_context=_cert_context_mapping(1),
        )
        assert bool(head.cand[0, 1].item() == 1.0)
        assert int(head.row_bad_buf[0].item()) == 1
        assert int(head.force_all_buf.item()) == 1
        assert int(head.cta_mask.sum().item()) == head.mask_tiles
        assert torch.isfinite(output).all()
        assert torch.equal(output, head_stack.dense)

    # Finite BF16 activations and finite MXFP8 weights can overflow the FP32
    # coarse dot product to -inf while the true BF16 logit remains finite and wins.
    hidden_ce = 64
    local_vocab_ce = 1024
    weight_ce = torch.zeros(local_vocab_ce, hidden_ce, dtype=torch.bfloat16)
    scale_ce = 2.0 ** 56
    weight_ce[0, 0] = -249.0 * scale_ce
    weight_ce[16, 0] = -240.0 * scale_ce
    weight_ce[16, 1] = -12.0 * scale_ce
    other_ce = torch.ones(local_vocab_ce, dtype=torch.bool)
    other_ce[0] = False
    other_ce[16] = False
    weight_ce[other_ce, 0] = -254.0 * scale_ce
    source_ce = torch.zeros(1, hidden_ce, dtype=torch.bfloat16)
    source_ce[0, 0] = torch.tensor(2.0 ** 64, dtype=torch.bfloat16)
    source_ce[0, 1] = torch.tensor(2.0 ** 64, dtype=torch.bfloat16)
    assert torch.isfinite(weight_ce.float()).all()
    assert torch.isfinite(source_ce.float()).all()
    true_logits_ce = source_ce.float() @ weight_ce.float().T
    assert torch.isfinite(true_logits_ce).all()
    assert int(true_logits_ce.argmax(dim=1).item()) == 0
    assert float(true_logits_ce[0, 0].item()) == -(249.0 * 2.0 ** 120)
    assert float(true_logits_ce[0, 16].item()) == -(252.0 * 2.0 ** 120)
    coarse_values_f32 = torch.zeros(local_vocab_ce, hidden_ce, dtype=torch.float32)
    coarse_scales = torch.full(
        (local_vocab_ce, hidden_ce // 32), 127, dtype=torch.uint8
    )
    coarse_values_f32[0, 0] = -256.0
    coarse_scales[0, 0] = 183
    coarse_values_f32[16, 0] = -240.0
    coarse_values_f32[16, 1] = -12.0
    coarse_scales[16, 0] = 183
    coarse_values_f32[other_ce, 0] = -256.0
    coarse_scales[other_ce, 0] = 183
    coarse_values_ce = coarse_values_f32.to(torch.float8_e4m3fn)
    coarse_scale_view = coarse_scales.view(torch.float8_e8m0fnu)
    coarse_weight_ce = MXFP8LinearWeight(
        MXFP8Rows(coarse_values_ce, coarse_scale_view, coarse_scale_view),
        hidden_ce,
        hidden_ce,
        local_vocab_ce,
    )
    scales_f32 = torch.exp2(coarse_scales.float() - 127.0)
    coarse_dequant = (
        coarse_values_ce.float().reshape(local_vocab_ce, hidden_ce // 32, 32)
        * scales_f32.unsqueeze(-1)
    ).reshape(local_vocab_ce, hidden_ce)
    coarse_logits_ce = source_ce.float() @ coarse_dequant.T
    assert torch.isneginf(coarse_logits_ce[0, 0])
    assert torch.isneginf(coarse_logits_ce[0, 1])
    assert torch.isfinite(coarse_logits_ce[0, 16])
    assert float(coarse_logits_ce[0, 16].item()) == -(252.0 * 2.0 ** 120)
    bounds_ce = vocabulary.certified_head_bounds(
        weight_ce, coarse_weight_ce, rows_per_chunk=256
    )
    assert torch.isfinite(bounds_ce).all()
    verified_ce = vocabulary.cert_prune_and_verify(
        [true_logits_ce],
        [coarse_logits_ce],
        [bounds_ce],
        x=source_ce,
        temperature=torch.zeros(1),
        seeds=torch.zeros(1, dtype=torch.int64),
        positions=torch.zeros(1, dtype=torch.int64),
        cert_sampled=True,
    )
    assert bool(verified_ce["local_results"][0]["row_bad"][0].item()) is True
    assert verified_ce["force_all"] is True
    assert int(verified_ce["masks"][0].sum()) == local_vocab_ce // vocabulary.CERT_TILE_N
    assert int(verified_ce["winner"][0].item()) == 0
    assert int(verified_ce["full_winner"][0].item()) == 0
    assert verified_ce["mismatches"] == 0
    ce_stack = _build_certified_head(
        monkeypatch,
        rows=1,
        local_vocab=local_vocab_ce,
        hidden=hidden_ce,
        weight=weight_ce,
        source=source_ce,
        bounds=bounds_ce,
        coarse_fn=lambda src, w, out: coarse_logits_ce.clone(),
    )
    ce_head = ce_stack.head
    ce_context = vocabulary.CertifiedSamplingContext(
        temperature=torch.zeros(1),
        seeds=torch.zeros(1, dtype=torch.int64),
        positions=torch.zeros(1, dtype=torch.int64),
        active=torch.ones(1, dtype=torch.int32),
        eligible=torch.ones(1, dtype=torch.int32),
        use_gumbel=torch.zeros(1, dtype=torch.int32),
        force_all=torch.zeros(1, dtype=torch.int32),
    )
    ce_output = ce_head(source_ce, cert_context=ce_context)
    assert float(ce_head.cand[0, 1].item()) == 1.0
    assert int(ce_head.row_bad_buf[0].item()) == 1
    assert int(ce_head.force_all_buf.item()) == 1
    assert int(ce_head.cta_mask.sum().item()) == ce_head.mask_tiles
    assert torch.equal(ce_output, ce_stack.dense)
    assert int(ce_output.argmax(dim=1).item()) == 0
    ce_mapping = _cert_context_mapping(1)
    ce_head.local_output.fill_(float("nan"))
    ce_mapping_output = ce_head(source_ce, cert_context=ce_mapping)
    assert float(ce_head.cand[0, 1].item()) == 1.0
    assert int(ce_head.row_bad_buf[0].item()) == 1
    assert int(ce_head.force_all_buf.item()) == 1
    assert int(ce_head.cta_mask.sum().item()) == ce_head.mask_tiles
    assert torch.equal(ce_mapping_output, ce_stack.dense)
    assert int(ce_mapping_output.argmax(dim=1).item()) == 0

    # A -inf coarse logit on an out-of-range padded tail token must not trigger row_bad/force_all.
    padded_coarse = torch.zeros(1, 1024, dtype=torch.float32)
    padded_coarse[0, 1008] = -float("inf")
    padded_local = vocabulary.cert_compute_local_candidates(
        padded_coarse,
        torch.ones(1024),
        l2_norm=torch.ones(1),
        temperature=torch.zeros(1),
        seeds=torch.zeros(1, dtype=torch.int64),
        positions=torch.zeros(1, dtype=torch.int64),
        cert_sampled=True,
        logical_vocab_size=1000,
    )
    assert bool(padded_local["row_bad"][0].item()) is False
    assert padded_local["force_all"] is False
    padded_stack = _build_certified_head(
        monkeypatch,
        rows=1,
        local_vocab=1024,
        hidden=64,
        bounds=torch.ones(1024),
        coarse_fn=lambda src, w, out: padded_coarse.clone(),
        logical_vocab_size=1000,
    )
    padded_head = padded_stack.head
    padded_mapping = _cert_context_mapping(1)
    padded_output = padded_head(
        padded_stack.source, cert_context=padded_mapping
    )
    assert int(padded_head.row_bad_buf[0].item()) == 0
    assert int(padded_head.force_all_buf.item()) == 0
    assert int(padded_head.cta_mask.sum().item()) < padded_head.mask_tiles
    assert int(padded_head.cta_mask[-1].item()) == 0
    padded_context = vocabulary.CertifiedSamplingContext(
        temperature=torch.zeros(1),
        seeds=torch.zeros(1, dtype=torch.int64),
        positions=torch.zeros(1, dtype=torch.int64),
        active=torch.ones(1, dtype=torch.int32),
        eligible=torch.ones(1, dtype=torch.int32),
        use_gumbel=torch.zeros(1, dtype=torch.int32),
        force_all=torch.zeros(1, dtype=torch.int32),
    )
    padded_output_tensor = padded_head(
        padded_stack.source, cert_context=padded_context
    )
    assert int(padded_head.row_bad_buf[0].item()) == 0
    assert int(padded_head.force_all_buf.item()) == 0
    assert int(padded_head.cta_mask[-1].item()) == 0
    assert torch.equal(
        padded_output[:, :1000], padded_output_tensor[:, :1000]
    )

    # Finite coarse logit overflowing c * inv_t to -inf at T < 1 also fails closed.
    scaled_coarse = torch.full((1, 32), -1.0, dtype=torch.float32)
    scaled_coarse[0, 0] = -2.0e38
    scaled_local = vocabulary.cert_compute_local_candidates(
        scaled_coarse,
        torch.ones(32),
        l2_norm=torch.ones(1),
        temperature=torch.tensor([0.25]),
        seeds=torch.zeros(1, dtype=torch.int64),
        positions=torch.zeros(1, dtype=torch.int64),
        cert_sampled=True,
    )
    assert bool(scaled_local["row_bad"][0].item()) is True
    assert scaled_local["force_all"] is True
    scaled_mask = vocabulary.cert_compute_cta_mask(
        scaled_coarse,
        torch.ones(32),
        l2_norm=torch.ones(1),
        thresh=torch.zeros(1),
        temperature=torch.tensor([0.25]),
        seeds=torch.zeros(1, dtype=torch.int64),
        positions=torch.zeros(1, dtype=torch.int64),
        cert_sampled=True,
        xn=torch.ones(1),
        nscale=torch.ones(1),
        eps=torch.full((1,), 8e-3),
        force_all=False,
    )
    assert int(scaled_mask[0].item()) == 1

    remote = _build_certified_head(
        monkeypatch,
        rows=1,
        local_vocab=1024,
        hidden=64,
        bounds=torch.ones(1024),
        runtime=SimpleNamespace(
            world_size=4, max_batch_size=16, heads_per_rank=2, query_head_dim=8
        ),
        remote_bad=True,
    )
    remote_output = remote.head(
        remote.source,
        cert_context=_cert_context_mapping(1),
    )
    assert int(remote.head.row_bad_buf[0].item()) == 0
    assert int(remote.head.force_all_buf.item()) == 1
    assert int(remote.head.cta_mask.sum().item()) == remote.head.mask_tiles
    assert torch.equal(remote_output, remote.dense)


# ---------------------------------------------------------------------------
# W2R-05: exact RNG derivation and strict fail-closed sampling eligibility
# ---------------------------------------------------------------------------


def test_w2r05_exact_rng_derivation_and_strict_eligibility_fail_closed(monkeypatch):
    from hyperflare_recipes.components import paged_generation as pg, vocabulary
    from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN
    from ignition.components.sampling import DeviceRequestState, RequestAdmission

    raw_seeds = torch.tensor(
        [
            0,
            1,
            0x7FFFFFFFFFFFFFFF,
            0x8000000000000001,
            0xFFFFFFFFFFFFFFFF,
            0x8000000000000003,
            0x123456789ABCDEF0,
            0x0000000100000000,
        ],
        dtype=torch.uint64,
    )
    rng_generation = torch.tensor([7, 7, 9, 7, 8, 7, 7, 7], dtype=torch.int64)
    rng_offset = torch.tensor(
        [5, 13, 100, 2 ** 32 + 7, 11, 0, 99, 17], dtype=torch.int64
    )
    row_generations = torch.tensor([7, 7, 7, 7, 7, 7, 7, 7], dtype=torch.int64)
    steps = torch.arange(8, dtype=torch.int64)
    got_seeds, got_positions = vocabulary.derive_target_cert_rng(
        raw_seeds, rng_generation, rng_offset, row_generations, steps
    )
    expected_seeds = raw_seeds.view(torch.int64) ^ TARGET_RNG_DOMAIN
    expected_positions = torch.where(
        rng_generation == row_generations, rng_offset, torch.zeros_like(rng_offset)
    ) + steps
    assert got_seeds.dtype == torch.int64
    assert got_positions.dtype == torch.int64
    assert torch.equal(got_seeds, expected_seeds)
    assert torch.equal(got_positions, expected_positions)
    # High-bit seed preserves uint64 round-trip through XOR.
    assert int(got_seeds[3].item()) == (
        int(raw_seeds[3].view(torch.int64).item()) ^ TARGET_RNG_DOMAIN
    )
    # Slot reuse with generation mismatch resets RNG offset to zero before adding step.
    assert int(got_positions[2].item()) == int(steps[2].item())
    assert int(got_positions[4].item()) == int(steps[4].item())

    rows = 1
    base = dict(
        temperature=torch.full((rows,), 0.5),
        top_p=torch.ones(rows),
        top_k=torch.zeros(rows, dtype=torch.int32),
        min_p=torch.zeros(rows),
        has_penalties=torch.zeros(rows, dtype=torch.bool),
        grammar_enabled=torch.zeros(rows, dtype=torch.bool),
        logprobs_requested=torch.zeros(rows, dtype=torch.bool),
        needs_full_z=torch.zeros(rows, dtype=torch.bool),
        cert_sampled=torch.ones(rows, dtype=torch.bool),
    )
    assert vocabulary.cert_row_eligible(**base).tolist() == [True]

    def rejected(**overrides):
        return bool(vocabulary.cert_row_eligible(**{**base, **overrides}).item()) is False

    assert vocabulary.cert_row_eligible(
        **{**base, "top_k": torch.tensor([-1], dtype=torch.int32)}
    ).tolist() == [True]
    assert rejected(top_k=torch.tensor([-2], dtype=torch.int32))
    assert rejected(top_k=torch.tensor([-5], dtype=torch.int32))
    assert rejected(top_k=torch.tensor([1], dtype=torch.int32))
    assert rejected(min_p=torch.tensor([-0.01]))
    assert rejected(min_p=torch.tensor([0.01]))
    assert rejected(top_p=torch.tensor([1.5]))
    assert rejected(top_p=torch.tensor([0.95]))
    assert rejected(temperature=torch.tensor([-0.5]))
    assert rejected(temperature=torch.tensor([float("nan")]))
    assert rejected(temperature=torch.tensor([float("inf")]))
    assert rejected(has_penalties=torch.ones(rows, dtype=torch.bool))
    assert rejected(grammar_enabled=torch.ones(rows, dtype=torch.bool))
    assert rejected(logprobs_requested=torch.ones(rows, dtype=torch.bool))
    assert rejected(needs_full_z=torch.ones(rows, dtype=torch.bool))
    assert rejected(cert_sampled=torch.zeros(rows, dtype=torch.bool))

    # Penalty bitcast and state-driven eligibility in the production context builder.
    def make_state():
        state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=64, capacity=4)
        state.admit(
            0,
            RequestAdmission(
                generation=7,
                seed=0x8000000000000009,
                max_new_tokens=8,
                temperature=1.0,
                top_k=-1,
                top_p=1.0,
            ),
            [0],
        )
        state.generation.fill_(7)
        state.status.fill_(1)
        state.parameters.zero_()
        state.parameters[0].copy_(torch.tensor([0.5, 1.0, 0.0, 1.0, 0.0, 0.0]))
        assert int(state.top_k[0].item()) == -1
        return state

    slots = torch.tensor([0], dtype=torch.int32)
    generations = torch.tensor([7], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    rng_gen = torch.tensor([7, 7, 7, 7], dtype=torch.int64)
    rng_off = torch.tensor([13, 0, 0, 0], dtype=torch.int64)
    state = make_state()
    default_ctx = vocabulary.build_cert_context_from_requests(
        state,
        slots,
        generations,
        live_rows,
        1,
        1,
        width=1,
        consumer="vocabulary_parallel",
        rng_generation=rng_gen,
        rng_offset=rng_off,
    )
    assert default_ctx.eligible.tolist() == [0]
    assert default_ctx.use_gumbel.tolist() == [0]
    assert default_ctx.force_all.tolist() == [1]

    greedy_state = make_state()
    greedy_state.parameters[0, 0] = 0.0
    greedy_default = vocabulary.build_cert_context_from_requests(
        greedy_state,
        slots,
        generations,
        live_rows,
        1,
        1,
        width=1,
        consumer="vocabulary_parallel",
        rng_generation=rng_gen,
        rng_offset=rng_off,
    )
    assert greedy_default.eligible.tolist() == [1]
    assert greedy_default.use_gumbel.tolist() == [0]
    assert greedy_default.force_all.tolist() == [0]

    neutral = vocabulary.build_cert_context_from_requests(
        state,
        slots,
        generations,
        live_rows,
        1,
        1,
        width=1,
        consumer="vocabulary_parallel",
        rng_generation=rng_gen,
        rng_offset=rng_off,
        allow_gumbel=True,
    )
    assert neutral.eligible.tolist() == [1]
    assert neutral.use_gumbel.tolist() == [1]
    assert neutral.force_all.tolist() == [0]
    assert neutral.seeds.tolist() == [
        int(state.seed[0].view(torch.int64).item()) ^ TARGET_RNG_DOMAIN
    ]
    assert neutral.positions.tolist() == [13]

    for setter in (
        lambda s: s.parameters[0].__setitem__(3, 1.1),
        lambda s: s.parameters[0].__setitem__(4, -0.0),
        lambda s: s.parameters[0].__setitem__(5, 1e-6),
        lambda s: s.grammar_enabled.__setitem__(0, 1),
    ):
        s = make_state()
        setter(s)
        context = vocabulary.build_cert_context_from_requests(
            s,
            slots,
            generations,
            live_rows,
            1,
            1,
            width=1,
            consumer="vocabulary_parallel",
            rng_generation=rng_gen,
            rng_offset=rng_off,
            allow_gumbel=True,
        )
        assert context.eligible.tolist() == [0]
        assert context.force_all.tolist() == [1]
    for bad_top_k in (-2, -5, 1):
        s = make_state()
        s.top_k[0] = bad_top_k
        context = vocabulary.build_cert_context_from_requests(
            s,
            slots,
            generations,
            live_rows,
            1,
            1,
            width=1,
            consumer="vocabulary_parallel",
            rng_generation=rng_gen,
            rng_offset=rng_off,
            allow_gumbel=True,
        )
        assert context.eligible.tolist() == [0], bad_top_k
        assert context.force_all.tolist() == [1], bad_top_k
    s = make_state()
    logprobs_context = vocabulary.build_cert_context_from_requests(
        s,
        slots,
        generations,
        live_rows,
        1,
        1,
        width=1,
        consumer="vocabulary_parallel",
        rng_generation=rng_gen,
        rng_offset=rng_off,
        logprobs_requested=torch.ones(4, dtype=torch.bool),
        allow_gumbel=True,
    )
    assert logprobs_context.eligible.tolist() == [0]
    assert logprobs_context.force_all.tolist() == [1]
    wide_context = vocabulary.build_cert_context_from_requests(
        state,
        slots,
        generations,
        live_rows,
        2,
        1,
        width=2,
        consumer="vocabulary_parallel",
        rng_generation=rng_gen,
        rng_offset=rng_off,
        allow_gumbel=True,
    )
    assert wide_context.eligible.tolist() == [0, 0]
    assert wide_context.use_gumbel.tolist() == [0, 0]
    assert wide_context.force_all.tolist() == [1]

    # CERT=1 fails closed on a positive-temperature CertifiedSamplingContext even
    # when the caller marks the row eligible with use_gumbel=0.
    cert1_stack = _build_certified_head(
        monkeypatch, rows=1, local_vocab=1024, hidden=64, seed=19, cert_sampled=False
    )
    cert1_head = cert1_stack.head
    assert cert1_head.cert_mode == 1
    cert1_context = vocabulary.CertifiedSamplingContext(
        temperature=torch.tensor([0.5], dtype=torch.float32),
        seeds=torch.tensor([1], dtype=torch.int64),
        positions=torch.tensor([0], dtype=torch.int64),
        active=torch.tensor([1], dtype=torch.int32),
        eligible=torch.tensor([1], dtype=torch.int32),
        use_gumbel=torch.tensor([0], dtype=torch.int32),
        force_all=torch.tensor([0], dtype=torch.int32),
    )
    cert1_output = cert1_head(cert1_stack.source, cert_context=cert1_context)
    assert float(cert1_head.cand[0, 1].item()) == 1.0
    assert int(cert1_head.row_bad_buf[0].item()) == 1
    assert int(cert1_head.force_all_buf.item()) == 1
    assert int(cert1_head.cta_mask.sum().item()) == cert1_head.mask_tiles
    assert torch.equal(cert1_output, cert1_stack.dense)

    # Every missing required key in a Mapping fails closed with full dense Z.
    rows, local_vocab, hidden = 2, 1024, 64
    stack = _build_certified_head(
        monkeypatch, rows=rows, local_vocab=local_vocab, hidden=hidden, seed=9,
        runtime=SimpleNamespace(world_size=4, max_batch_size=16),
    )
    head = stack.head
    dense = stack.dense
    full_context = _cert_context_mapping(rows)
    question = head(stack.source, cert_context=full_context)
    assert int(head.force_all_buf.item()) == 0
    assert 0 < int(head.cta_mask.sum().item()) < head.mask_tiles
    assert torch.equal(question.argmax(dim=1), dense.argmax(dim=1))
    required = (
        "temperature",
        "seeds",
        "positions",
        "top_p",
        "top_k",
        "min_p",
        "has_penalties",
        "grammar_enabled",
        "logprobs_requested",
        "needs_full_z",
    )
    for key in required:
        partial = {
            name: value for name, value in full_context.items() if name != key
        }
        head.local_output.fill_(float("nan"))
        output = head(stack.source, cert_context=partial)
        assert int(head.force_all_buf.item()) == 1, key
        assert int(head.cta_mask.sum().item()) == head.mask_tiles, key
        assert torch.equal(output, dense), key
    head.local_output.fill_(float("nan"))
    output = head(stack.source, cert_context={})
    assert int(head.force_all_buf.item()) == 1
    assert int(head.cta_mask.sum().item()) == head.mask_tiles
    assert torch.equal(output, dense)


# ---------------------------------------------------------------------------
# W2R-07: NVFP4 vs MXFP4 relocation annotation
# ---------------------------------------------------------------------------


def test_w2r07_nvfp4_and_mxfp4_relocation_annotation():
    from b12x.gemm.blockscaled import MXFP4LinearWeight, NVFP4LinearWeight
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.weights import (
        DSparkWeights,
        ModelWeights,
        _is_packed_mxfp4_linear,
        annotate_deepseek41_weights,
    )
    from ignition.preparation.rebuild_manifest import (
        Opaque,
        Partitioned,
        lookup_partition,
    )

    def nvfp4_head(rows, cols, global_scale):
        nt = (rows + 127) // 128
        kt = ((cols // 16) + 3) // 4
        return NVFP4LinearWeight(
            torch.zeros(rows, cols // 2, dtype=torch.uint8),
            torch.zeros((32, 4, nt, 4, kt, 1), dtype=torch.uint8),
            torch.tensor(global_scale, dtype=torch.float32),
            "multiplier",
            cols,
            rows,
            activation_global_scale=torch.tensor(
                global_scale * 0.5, dtype=torch.float32
            ),
        )

    def mxfp4_head(rows, cols):
        nt = (rows + 127) // 128
        kt = ((cols // 32) + 3) // 4
        return MXFP4LinearWeight(
            torch.zeros(rows, cols // 2, dtype=torch.uint8),
            torch.zeros((32, 4, nt, 4, kt, 1), dtype=torch.uint8),
            cols,
            rows,
        )

    vocab_size, hidden = 129024, 5120
    for world_size in (3, 4):
        shard = TensorParallelShard(0, world_size)
        local_rows = vocab_size // world_size
        config = SimpleNamespace(
            text={
                "vocab_size": vocab_size,
                "hidden_size": hidden,
                "o_groups": 8,
                "o_lora_rank": 1024,
                "moe_intermediate_size": 2304,
                "n_routed_experts": 4,
                "rms_norm_eps": 1e-6,
            },
            quantization={"weight_block_size": [32, 32]},
        )

        nv_head = nvfp4_head(local_rows, hidden, 1.25 + world_size * 0.1)
        assert _is_packed_mxfp4_linear(nv_head) is False
        nv_draft = DSparkWeights(
            layers=(),
            main_projection=nv_head,
            context_kv=None,
            main_norm=torch.zeros(hidden),
            norm=torch.zeros(hidden),
            markov_embedding=torch.zeros(4, 4),
            markov_head=torch.zeros(4, 4),
            confidence_head=None,
            draft_head=nv_head,
        )
        nv_weights = ModelWeights(
            config=config,
            shard=shard,
            embedding=torch.zeros(vocab_size, hidden),
            norm=torch.zeros(hidden),
            head=torch.zeros(local_rows, hidden, dtype=torch.bfloat16),
            layers=(),
            draft=nv_draft,
            allocated_bytes=0,
        )
        annotate_deepseek41_weights(nv_weights, lcm_shards=12)
        for tensor in (
            nv_head.values,
            nv_head.scale_mma,
            nv_head.global_scale,
            nv_head.activation_global_scale,
        ):
            assert isinstance(lookup_partition(tensor), Opaque)

        mx_head = mxfp4_head(local_rows, hidden)
        assert _is_packed_mxfp4_linear(mx_head) is True
        mx_draft = DSparkWeights(
            layers=(),
            main_projection=torch.zeros(hidden, hidden),
            context_kv=None,
            main_norm=torch.zeros(hidden),
            norm=torch.zeros(hidden),
            markov_embedding=torch.zeros(4, 4),
            markov_head=torch.zeros(4, 4),
            confidence_head=None,
            draft_head=mx_head,
        )
        mx_weights = ModelWeights(
            config=config,
            shard=shard,
            embedding=torch.zeros(vocab_size, hidden),
            norm=torch.zeros(hidden),
            head=torch.zeros(local_rows, hidden, dtype=torch.bfloat16),
            layers=(),
            draft=mx_draft,
            allocated_bytes=0,
        )
        annotate_deepseek41_weights(mx_weights, lcm_shards=12)
        assert isinstance(lookup_partition(mx_head.values), Partitioned)
        assert isinstance(lookup_partition(mx_head.scale_mma), Partitioned)

    # Scale_mma falls back to Opaque when the local rows are not tile-count aligned.
    small_vocab, small_hidden, small_world = 768, 128, 3
    small_rows = small_vocab // small_world
    assert small_rows == 256
    small_mx = mxfp4_head(small_rows, small_hidden)
    small_config = SimpleNamespace(
        text={
            "vocab_size": small_vocab,
            "hidden_size": small_hidden,
            "o_groups": 8,
            "o_lora_rank": 1024,
            "moe_intermediate_size": 2304,
            "n_routed_experts": 4,
            "rms_norm_eps": 1e-6,
        },
        quantization={"weight_block_size": [32, 32]},
    )
    small_draft = DSparkWeights(
        layers=(),
        main_projection=torch.zeros(small_hidden, small_hidden),
        context_kv=None,
        main_norm=torch.zeros(small_hidden),
        norm=torch.zeros(small_hidden),
        markov_embedding=torch.zeros(4, 4),
        markov_head=torch.zeros(4, 4),
        confidence_head=None,
        draft_head=small_mx,
    )
    small_weights = ModelWeights(
        config=small_config,
        shard=TensorParallelShard(0, small_world),
        embedding=torch.zeros(small_vocab, small_hidden),
        norm=torch.zeros(small_hidden),
        head=torch.zeros(small_rows, small_hidden, dtype=torch.bfloat16),
        layers=(),
        draft=small_draft,
        allocated_bytes=0,
    )
    annotate_deepseek41_weights(small_weights, lcm_shards=12)
    assert isinstance(lookup_partition(small_mx.values), Partitioned)
    assert isinstance(lookup_partition(small_mx.scale_mma), Opaque)
