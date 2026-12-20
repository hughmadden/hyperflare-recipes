# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for dense SM89 HexInt6 (HX6) weight container, loader, and projection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.hexint import (
    HX6_LINEAR_COMPONENT,
    HX6_LINEAR_CONTRACT,
    HexInt6Projection,
    HexInt6Weight,
    _validate_hx6_weight,
    plan_hx6_linear,
)
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.gemma4.attention import prepare_projection as gemma4_prepare_projection
from ignition.preparation.checkpoint import inspect_indexed_checkpoint


def _require_sm89() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 9):
        pytest.skip("SM89 CUDA required")
    return torch.device("cuda", 0)


def _dummy_hx6_weight(n: int = 64, k: int = 256, device: str | torch.device = "cpu") -> HexInt6Weight:
    return HexInt6Weight(
        w_packed=torch.zeros((n // 16, k // 128, 4, 3, 32), dtype=torch.uint32, device=device),
        s_packed=torch.ones((n // 16, k // 128, 16), dtype=torch.float16, device=device),
        sign_bits=torch.zeros((k // 32,), dtype=torch.uint32, device=device),
        in_features=k,
        out_features=n,
    )


def test_hx6_contract_and_weight_validation() -> None:
    assert HX6_LINEAR_CONTRACT.component_id == HX6_LINEAR_COMPONENT
    w = _dummy_hx6_weight(64, 256)
    assert _validate_hx6_weight(w, torch.device("cpu")) == (256, 64)

    with pytest.raises(TypeError, match="HexInt6Weight"):
        _validate_hx6_weight(object(), torch.device("cpu"))  # type: ignore[arg-type]

    bad_align = HexInt6Weight(
        w_packed=w.w_packed, s_packed=w.s_packed, sign_bits=w.sign_bits, in_features=192, out_features=64
    )
    with pytest.raises(ValueError, match="128-aligned"):
        _validate_hx6_weight(bad_align, torch.device("cpu"))

    bad_scale = HexInt6Weight(
        w_packed=w.w_packed,
        s_packed=w.s_packed.to(torch.float32),
        sign_bits=w.sign_bits,
        in_features=256,
        out_features=64,
    )
    with pytest.raises(ValueError, match="float16"):
        _validate_hx6_weight(bad_scale, torch.device("cpu"))

    bad_sign = HexInt6Weight(
        w_packed=w.w_packed,
        s_packed=w.s_packed,
        sign_bits=torch.zeros((4,), dtype=torch.uint32),
        in_features=256,
        out_features=64,
    )
    with pytest.raises(ValueError, match="sign_bits"):
        _validate_hx6_weight(bad_sign, torch.device("cpu"))


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit GPU assignment via FLARE_RUN_CUDA_TESTS=1",
)
def test_direct_weight_loader_hx6_grouping_and_loading(tmp_path: Path) -> None:
    dev = _require_sm89()
    from b12x.quantization.hexint import (
        hx6_linear_reference,
        hx6_linear_workspace_bytes,
        pack_16x6b_torch,
        pack_rht_signs_u32,
    )

    k, n_gate, n_up, n_other = 256, 64, 64, 64
    gen = torch.Generator(device="cpu").manual_seed(321)
    q_gate = torch.randint(-31, 32, (n_gate, k), generator=gen, dtype=torch.int8)
    q_up = torch.randint(-31, 32, (n_up, k), generator=gen, dtype=torch.int8)
    q_other = torch.randint(-31, 32, (n_other, k), generator=gen, dtype=torch.int8)
    s_gate = (torch.rand((n_gate, k // 128), generator=gen) * 0.02 + 0.002).to(torch.float16)
    s_up = (torch.rand((n_up, k // 128), generator=gen) * 0.02 + 0.002).to(torch.float16)
    s_other = (torch.rand((n_other, k // 128), generator=gen) * 0.02 + 0.002).to(torch.float16)

    w_gate_u32 = pack_16x6b_torch(q_gate)
    w_up_u32 = pack_16x6b_torch(q_up)
    w_other_u32 = pack_16x6b_torch(q_other)

    tensors = {
        "m.gate.weight": w_gate_u32.view(torch.int32),
        "m.gate.weight_scale": s_gate,
        "m.up.weight": w_up_u32.view(torch.int32),
        "m.up.weight_scale": s_up,
        "m.other.weight": w_other_u32.view(torch.int32),
        "m.other.weight_scale": s_other,
    }
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_name))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
                "weight_map": {name: shard_name for name in tensors},
            }
        )
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "modelopt_mixed",
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        "m.gate": {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed": 1003, "weight_block_size": [1, 128]},
                        "m.up": {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed": 1003, "weight_block_size": [1, 128]},
                        "m.other": {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed": 1004, "weight_block_size": [1, 128]},
                    },
                }
            }
        )
    )

    manifest = inspect_indexed_checkpoint(tmp_path)
    with DirectWeightLoader(manifest, dev) as loader:
        fused = loader.load_linear_group(("m.gate", "m.up"), temporary=True)
        assert isinstance(fused, HexInt6Weight)
        assert fused.in_features == k and fused.out_features == n_gate + n_up

        x = (torch.randn((16, k), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
        out = torch.empty((16, n_gate + n_up), dtype=torch.bfloat16, device=dev)
        plan = plan_hx6_linear(16, k, n_gate + n_up, dev)
        assert plan.contract.component_id == HX6_LINEAR_COMPONENT
        ws = torch.empty((max(256, hx6_linear_workspace_bytes(16, k, n_gate + n_up)),), dtype=torch.uint8, device=dev)
        torch.ops.flare.hx6_linear_out(x, fused.w_packed, fused.s_packed, fused.sign_bits, out, ws)
        torch.cuda.synchronize(dev)

        ref = hx6_linear_reference(
            x,
            torch.cat((w_gate_u32, w_up_u32), dim=0).to(dev),
            torch.cat((s_gate, s_up), dim=0).to(dev),
            pack_rht_signs_u32(1003, k, device=dev),
            quantize_activations=True,
        )
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        rel_l2 = (out.float() - ref.float()).norm().item() / ref.float().norm().item()
        assert cos > 0.99998, f"hx6_linear_out custom op cos={cos:.7f}"
        assert rel_l2 < 0.01, f"hx6_linear_out custom op rel_l2={rel_l2:.6f}"

        with pytest.raises(ValueError, match="rht_seed"):
            loader.load_linear_group(("m.gate", "m.other"), temporary=True)


def test_gemma4_prepare_projection_and_hx6_projection_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    fake_hexint = ModuleType("b12x.quantization.hexint")

    def fake_hx6_linear_out(src, w_packed, s_packed, sign_bits, output, workspace):
        calls.append({"shape": tuple(output.shape), "contiguous": output.is_contiguous()})
        output.fill_(1.5)

    fake_hexint.hx6_linear_out = fake_hx6_linear_out
    fake_hexint.hx6_linear_workspace_bytes = lambda m, k, n: 512
    fake_quant = ModuleType("b12x.quantization")
    fake_quant.hexint = fake_hexint
    fake_b12x = ModuleType("b12x")
    fake_b12x.quantization = fake_quant
    monkeypatch.setitem(sys.modules, "b12x", fake_b12x)
    monkeypatch.setitem(sys.modules, "b12x.quantization", fake_quant)
    monkeypatch.setitem(sys.modules, "b12x.quantization.hexint", fake_hexint)

    spec = SimpleNamespace(component_id=HX6_LINEAR_COMPONENT, nbytes=512, device=torch.device("cpu"))
    requests = []
    finalizers = []
    session = SimpleNamespace(prepare=lambda batch: requests.extend(batch))
    monkeypatch.setattr(
        "hyperflare_recipes.components.hexint.register_finalizer",
        lambda sess, fn, **kw: finalizers.append(fn),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.hexint.declare",
        lambda sess, batch: requests.extend(batch),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.hexint.planned_scratch",
        lambda _specs, _ws: torch.empty(512, dtype=torch.uint8),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.hexint.plan_hx6_linear",
        lambda m, k, n, dev: SimpleNamespace(
            component_id=HX6_LINEAR_COMPONENT,
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=512, scratch=(spec,)),
            scratch_specs=lambda: (spec,),
            request=lambda **kw: SimpleNamespace(**kw),
        ),
    )

    w = _dummy_hx6_weight(n=32, k=128)
    src = torch.zeros((4, 128), dtype=torch.bfloat16)
    out = torch.zeros((4, 32), dtype=torch.bfloat16)

    proj = gemma4_prepare_projection(src, w, out, session=session, name="layer0.mlp.down", workspace=None)
    assert isinstance(proj, HexInt6Projection)
    assert proj.plan.component_id == HX6_LINEAR_COMPONENT

    # Bound execution before finalization fails without workspace; after finalize succeeds.
    with pytest.raises(RuntimeError, match="preparation"):
        proj(src)
    for fn in finalizers:
        fn()
    finalizers.clear()
    res_bound = proj(src)
    assert res_bound is out and torch.all(res_bound == 1.5)
    with pytest.raises(ValueError, match="cannot be overridden"):
        proj(src, output=torch.zeros_like(out))

    # Functional with release_weight=True drops weight after finalization and accepts weight override.
    proj_fn = HexInt6Projection(src, w, out, session=session, name="layer0.mlp.fn", workspace=None)
    proj_fn.functional(session=session, release_weight=True)
    for fn in finalizers:
        fn()
    finalizers.clear()
    assert proj_fn.weight is None
    with pytest.raises(RuntimeError, match="requires weights"):
        proj_fn(src)
    res_override = proj_fn(src, weight=w)
    assert res_override.shape == (4, 32) and torch.all(res_override == 1.5)

    # Strided output staging.
    strided_buf = torch.zeros((4, 64), dtype=torch.bfloat16)
    strided_out = strided_buf[:, :32]
    assert not strided_out.is_contiguous()
    proj_strided = HexInt6Projection(src, w, strided_out, session=session, name="layer0.mlp.strided", workspace=None)
    for fn in finalizers:
        fn()
    finalizers.clear()
    res_strided = proj_strided(src)
    assert res_strided is strided_out and torch.all(strided_out == 1.5)
    assert torch.all(strided_buf[:, 32:] == 0)

    # Input validation rejections.
    with pytest.raises(ValueError, match="BF16"):
        proj(torch.zeros((4, 128), dtype=torch.float32), weight=w)
    with pytest.raises(ValueError, match="in_features"):
        proj(torch.zeros((4, 64), dtype=torch.bfloat16), weight=w)


def test_direct_weight_loader_hx6_row_alignment_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    k, n_a, n_b = 128, 32, 32
    w_a = torch.zeros((n_a, (k // 16) * 3), dtype=torch.int32)
    w_b = torch.zeros((n_b, (k // 16) * 3), dtype=torch.int32)
    s_a = torch.ones((n_a, k // 128), dtype=torch.float16)
    s_b = torch.ones((n_b, k // 128), dtype=torch.float16)

    tensors = {
        "m.a.weight": w_a,
        "m.a.weight_scale": s_a,
        "m.b.weight": w_b,
        "m.b.weight_scale": s_b,
    }
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_name))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
                "weight_map": {name: shard_name for name in tensors},
            }
        )
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "modelopt_mixed",
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        "m.a": {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed": 1003, "weight_block_size": [1, 128]},
                        "m.b": {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed": 1003, "weight_block_size": [1, 128]},
                    },
                }
            }
        )
    )

    fake_hexint = ModuleType("b12x.quantization.hexint")

    def _alloc(alloc_fn, shape, dtype, device):
        return (alloc_fn or (lambda s, d, dev: torch.empty(s, dtype=d, device=dev)))(shape, dtype, device)

    fake_hexint.pack_rht_signs_u32 = lambda seed, full_k, **kw: _alloc(
        kw.get("allocate"), (full_k // 32,), torch.uint32, kw["device"]
    ).zero_()

    def fake_prepare(w_u32, s_f16, sign_bits, *, allocate):
        rows, w3 = w_u32.shape
        kk = (w3 // 3) * 16
        wp = _alloc(allocate, (rows // 16, kk // 128, 4, 3, 32), torch.uint32, w_u32.device).zero_()
        sp = _alloc(allocate, (rows // 16, kk // 128, 16), torch.float16, w_u32.device).zero_()
        return wp, sp, sign_bits

    fake_hexint.prepare_hx6_linear_weight = fake_prepare
    fake_quant = ModuleType("b12x.quantization")
    fake_quant.hexint = fake_hexint
    fake_b12x = ModuleType("b12x")
    fake_b12x.quantization = fake_quant
    monkeypatch.setitem(sys.modules, "b12x", fake_b12x)
    monkeypatch.setitem(sys.modules, "b12x.quantization", fake_quant)
    monkeypatch.setitem(sys.modules, "b12x.quantization.hexint", fake_hexint)

    manifest = inspect_indexed_checkpoint(tmp_path)
    loader = DirectWeightLoader(manifest, torch.device("cpu"))

    class _FakeSession:
        payload_bytes = 0

        def __call__(self, dst, src):
            dst.copy_(src)
            return True

        def flush(self):
            pass

    loader._stack = True
    loader._session = _FakeSession()
    loader._sources = tensors
    fused = loader.load_linear_group(("m.a", "m.b"), row_alignment=128, temporary=True)
    assert isinstance(fused, HexInt6Weight)
    assert fused.in_features == k
    assert fused.out_features == 128
