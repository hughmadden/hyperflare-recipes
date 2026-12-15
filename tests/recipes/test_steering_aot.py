# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse a compiled DeepSeek steering stage across layers with different strengths."""

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.components.steering import project_subspace_steering
from hyperflare_recipes.recipes.deepseek41.steering import (
    SteeringSidecar,
    steer_attention,
    steer_shared_expert,
)
from ignition.preparation.aot import aot_forward


class _SteeringStage:
    def __init__(self, steering):
        self.layer = SimpleNamespace(steering=steering)

    def __call__(self, x, scale):
        return (
            steer_attention(x, self.layer.steering, scale),
            steer_shared_expert(x, self.layer.steering, scale),
        )


def _write_sidecar(tmp_path, *, hidden=2, alphas=(3.26, 1.75)):
    path = tmp_path / "steering.safetensors"
    tensors = {}
    for index, alpha in enumerate(alphas):
        prefix = f"layers.{index}"
        tensors[f"{prefix}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
        direction = torch.zeros(hidden, dtype=torch.bfloat16)
        direction[0] = 1.0
        gain = torch.ones(hidden, dtype=torch.bfloat16)
        gain[0] = 2.0
        tensors[f"{prefix}.direction"] = direction
        tensors[f"{prefix}.attn_row_gain"] = gain
    save_file(tensors, path)
    return path


def test_steering_rebuild_views_are_replicated(tmp_path):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights, annotate_deepseek41_weights
    from ignition.preparation.rebuild_manifest import Replicated, declare_weights, declared_views, lookup_partition

    sidecar = SteeringSidecar.load(_write_sidecar(tmp_path), torch.device("cpu"), hidden_size=2)
    weights = ModelWeights(
        config=SimpleNamespace(text=dict(vocab_size=128, o_groups=2, moe_intermediate_size=64)),
        shard=TensorParallelShard(0, 2), embedding=torch.ones(128, 2), norm=torch.ones(2), head=torch.ones(64, 2),
        layers=(), draft=None, allocated_bytes=0, steering=sidecar,
    )
    annotate_deepseek41_weights(weights, lcm_shards=2)
    declaration = declare_weights(weights, components=("steering",))
    views = {name: tensor for name, _, tensor, _, _ in declared_views(declaration)}
    expected = {
        f"weights.steering.layers[{i}].{field}": getattr(layer, field)
        for i, layer in sidecar.layers.items()
        for field in ("alpha_tensor", "direction", "attention_gain_delta")
    }
    assert views.keys() == expected.keys()
    for name, tensor in expected.items():
        assert views[name] is tensor
        assert lookup_partition(tensor) == Replicated()


def test_weight_reuse_distinguishes_sidecar_contents_at_same_path(tmp_path):
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
    from ignition.parameters import ParameterContext, ParameterScope

    def target_weights(path):
        params = DeepSeek41Parameters(steering_sidecar=str(path) if path else None)
        return {k: v for k, scope, v in params.manifest_parameters(ParameterContext())
                if scope is ParameterScope.TARGET_WEIGHT}

    unsteered = target_weights(None)
    first = target_weights(_write_sidecar(tmp_path))
    second = target_weights(_write_sidecar(tmp_path, alphas=(1.75, 3.26)))
    assert first != unsteered
    assert second != first


def test_manifest_parameters_rejects_missing_directory_and_unreadable_sidecar(tmp_path, monkeypatch):
    from pathlib import Path
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    for bad in ("", str(tmp_path / "missing.safetensors"), str(tmp_path)):
        params = DeepSeek41Parameters(steering_sidecar=bad)
        with pytest.raises(UsageError, match="--steering-sidecar file does not exist"):
            params.manifest_parameters(ParameterContext())

    sidecar = _write_sidecar(tmp_path)
    real_open = Path.open

    def fail_open(self, *args, **kwargs):
        if self == sidecar:
            raise PermissionError("permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_open)
    params = DeepSeek41Parameters(steering_sidecar=str(sidecar))
    with pytest.raises(UsageError, match="failed to read --steering-sidecar file"):
        params.manifest_parameters(ParameterContext())


@torch.no_grad()
def test_compiled_stage_rebinds_layer_alpha(tmp_path):
    layers = SteeringSidecar.load(_write_sidecar(tmp_path), torch.device("cpu"), hidden_size=2).layers
    first, second = (_SteeringStage(layers[i]) for i in (0, 1))
    x = torch.tensor([[2.0, -1.0], [4.0, 1.0], [3.0, 2.0]])
    scale = torch.tensor([[1.0], [0.5], [0.0]])
    args = (x, scale)
    compiled = aot_forward(first, example_args=args, options={"compile_threads": 1, "max_autotune": False})

    for stage, alpha in ((first, 3.26), (second, 1.75), (first, 3.26)):
        assert compiled.guard_check(stage, args)
        attention, shared = compiled(stage, args)
        # The unit direction projects only column zero. Only attention applies gain.
        expected = x.clone()
        expected[:, 0] -= (scale[:, 0] * alpha) * x[:, 0]
        torch.testing.assert_close(shared, expected, rtol=0, atol=0)
        expected[:, 0] *= 1.0 + scale[:, 0]
        torch.testing.assert_close(attention, expected, rtol=0, atol=0)

    wrong_shape = replace(layers[1], alpha_tensor=layers[1].alpha_tensor.squeeze(0))
    assert not compiled.guard_check(_SteeringStage(wrong_shape), args)


class _CudaSteeringStage(_SteeringStage):
    def __call__(self, x, scale):
        attention, shared = super().__call__(x, scale)
        scalar = project_subspace_steering(x, self.layer.steering.direction, 1.75, scale)
        return attention, shared, scalar


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires FLARE_RUN_CUDA_TESTS=1")
@torch.no_grad()
def test_compiled_steering_cuda_graph_rebinds_layer_alpha(tmp_path):
    device = torch.device("cuda")
    hidden = 5120
    path = _write_sidecar(tmp_path, hidden=hidden)
    layers = SteeringSidecar.load(path, device, hidden_size=hidden).layers
    first, second = (_CudaSteeringStage(layers[i]) for i in (0, 1))
    stages = (first, second, first)
    x = torch.full((3, hidden), 2.0, device=device, dtype=torch.bfloat16)
    x[2, :2] = torch.tensor([0x8000, 0x7FC1], device=device, dtype=torch.uint16).view(torch.bfloat16)
    scale = torch.zeros((3, 1), device=device, dtype=torch.float32)
    args = (x, scale)
    compiled = aot_forward(first, example_args=args, options={"compile_threads": 1, "max_autotune": False})
    for stage in stages:
        assert compiled.guard_check(stage, args)
        compiled(stage, args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [compiled(stage, args) for stage in stages]

    # Replay the same bindings with live rows and then disable steering on every row.
    expected = x.clone()
    for scales in ((1.0, 0.5, -0.0), (0.0, 0.0, 0.0)):
        scale.copy_(torch.tensor(scales, device=device, dtype=torch.float32).unsqueeze(1))
        graph.replay()
        s = scale[:2, 0]
        for (attention, shared, scalar), alpha in zip(outputs, (3.26, 1.75, 3.26), strict=True):
            projected = 2.0 * (1.0 - s * alpha)
            expected[:2, 0] = projected
            assert torch.equal(shared.view(torch.uint16), expected.view(torch.uint16))
            expected[:2, 0] = projected * (1.0 + s)
            assert torch.equal(attention.view(torch.uint16), expected.view(torch.uint16))
            expected[:2, 0] = 2.0 * (1.0 - s * 1.75)
            assert torch.equal(scalar.view(torch.uint16), expected.view(torch.uint16))


@pytest.mark.parametrize("gain", [None, torch.tensor([0.5, -0.25])])
def test_tensor_strength_preserves_bf16_bits(gain):
    x = torch.tensor([[0x8000, 0x7FC1], [0x7FA5, 0], [0x4000, 0xBF80]], dtype=torch.uint16).view(torch.bfloat16)
    scales = torch.tensor([[0.0], [-0.0], [0.5]])
    basis = torch.tensor([1.0, 0.0])
    scalar = project_subspace_steering(x, basis, 3.26, scales, gain_delta=gain)
    bound = project_subspace_steering(x, basis, torch.tensor([3.26]), scales, gain_delta=gain)
    assert torch.equal(bound[:2].view(torch.uint16), x[:2].view(torch.uint16))
    assert torch.equal(bound.view(torch.uint16), scalar.view(torch.uint16))
    assert project_subspace_steering(x, basis, 0.0, scales) is x


@pytest.mark.parametrize("strength", [torch.tensor(1.0), torch.ones(2), torch.ones(1, dtype=torch.float64)])
def test_tensor_strength_requires_one_fp32_value(strength):
    with pytest.raises(ValueError, match=r"FP32\[1\]"):
        project_subspace_steering(torch.ones(1, 2), torch.ones(2), strength, torch.ones(1, 1))


def test_tensor_strength_must_share_output_device():
    with pytest.raises(ValueError, match="same device"):
        project_subspace_steering(torch.ones(1, 2), torch.ones(2), torch.ones(1, device="meta"), torch.ones(1, 1))


@pytest.mark.parametrize("gain", [None, torch.tensor([0.5, -0.25])])
def test_fused_residual_matches_unfused_and_validates(gain):
    x = torch.tensor([[1.5, -0.5], [2.0, 1.0], [-1.0, 0.25]], dtype=torch.bfloat16)
    res = torch.tensor([[0.25, 0.5], [-0.5, 1.25], [3.0, -0.75]], dtype=torch.bfloat16)
    scales = torch.tensor([[0.0], [-0.0], [1.0]])
    basis = torch.tensor([1.0, 0.0])
    for strength in (0.0, 3.26, torch.tensor([3.26])):
        unfused = project_subspace_steering(x, basis, strength, scales, gain_delta=gain)
        fused = project_subspace_steering(x, basis, strength, scales, gain_delta=gain, residual=res)
        assert torch.equal(fused.view(torch.uint16), (res + unfused).view(torch.uint16))
        assert torch.equal(fused[:2].view(torch.uint16), (res + x)[:2].view(torch.uint16))
    with pytest.raises(ValueError, match="same device"):
        project_subspace_steering(x, basis, 1.0, scales, residual=res.to("meta"))
    with pytest.raises(ValueError, match="shape and dtype"):
        project_subspace_steering(x, basis, 1.0, scales, residual=res[:1])
    with pytest.raises(ValueError, match="shape and dtype"):
        project_subspace_steering(x, basis, 1.0, scales, residual=res.float())
