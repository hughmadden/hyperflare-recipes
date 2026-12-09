# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU integration tests for HexInt6 (HX6) and HexInt8 (HX8) Flare recipe & Ignition wiring."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from b12x.preparation import scratch_buffer_spec
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.hexint import (
    HX6_MOE_COMPONENT,
    HX8_LINEAR_COMPONENT,
    HexInt6Experts,
    HexInt6RoutedExperts,
    HexInt8Projection,
    HexInt8Weight,
)
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader, GroupedLinearWeights
from hyperflare_recipes.recipes.qwen38.attention import _slice_linear_weight_rows
from hyperflare_recipes.recipes.qwen38.checkpoint import _validate_config, _validate_tensors
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import (
    PLE_PREFIX,
    ROPE_GEOMETRY,
    TEXT_PREFIX,
    expected_tensors,
)
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.loop_sidecar import (
    LOOP4HC_V30_SIDECAR_WEIGHT_BYTES,
    build_loop_model_variants,
    manifest_decode_weight_bytes,
)
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, inspect_replacement
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader, expert_memory_plan
from ignition.preparation.checkpoint import CheckpointError, TensorMetadata, _DTYPE_BYTES
from ignition.preparation.quantization import (
    expert_format,
    linear_format,
    projection_group_format,
)
from ignition.preparation.rebuild_manifest import (
    CONTAINER_FIELDS,
    declare_weights,
    declared_views,
)


def _hx6_hx8_quantized_layers() -> dict[str, dict]:
    """Canonical Qwen4-35B-A3B HX6/HX8 quantization_config.quantized_layers (320 entries)."""
    g = QWEN4_35B_GEOMETRY
    layers: dict[str, dict] = {}
    for layer in range(g.num_hidden_layers):
        base = 10000 + layer * 16
        prefix = f"{TEXT_PREFIX}.layers.{layer}"
        layers[f"{prefix}.mlp.experts"] = {
            "quant_algo": "HEXINT6",
            "group_size": 128,
            "rht_block_size": 128,
            "rht_seed_gu": base + 1,
            "rht_seed_dn": base + 2,
            "packing": "hx6_16x6b_3xu32",
            "layout": "stacked",
        }
        if layer >= 4:
            if layer % 4 != 3:
                for proj in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                    layers[f"{prefix}.linear_attn.{proj}"] = {
                        "quant_algo": "HEXINT8",
                        "group_size": 128,
                        "rht_block_size": 128,
                        "rht_seed": base + 3,
                    }
                layers[f"{prefix}.linear_attn.out_proj"] = {
                    "quant_algo": "HEXINT8",
                    "group_size": 128,
                    "rht_block_size": 128,
                    "rht_seed": base + 4,
                }
            else:
                for proj in ("q_proj", "k_proj", "v_proj"):
                    layers[f"{prefix}.self_attn.{proj}"] = {
                        "quant_algo": "HEXINT8",
                        "group_size": 128,
                        "rht_block_size": 128,
                        "rht_seed": base + 5,
                    }
                layers[f"{prefix}.self_attn.o_proj"] = {
                    "quant_algo": "HEXINT8",
                    "group_size": 128,
                    "rht_block_size": 128,
                    "rht_seed": base + 6,
                }
            for proj in ("gate_proj", "up_proj"):
                layers[f"{prefix}.mlp.shared_expert.{proj}"] = {
                    "quant_algo": "HEXINT8",
                    "group_size": 128,
                    "rht_block_size": 128,
                    "rht_seed": base + 7,
                }
            layers[f"{prefix}.mlp.shared_expert.down_proj"] = {
                "quant_algo": "HEXINT8",
                "group_size": 128,
                "rht_block_size": 128,
                "rht_seed": base + 8,
            }
    layers[f"{PLE_PREFIX}.ngram_embedding"] = {"quant_algo": "FP8"}
    return layers


def _hx6_hx8_config(qlayers: dict[str, dict] | None = None) -> dict:
    g = QWEN4_35B_GEOMETRY
    text_cfg = dict(g.text_geometry)
    text_cfg["ple_embedding_dtype"] = "fp8"
    text_cfg["rope_parameters"] = {"rope_type": "default", **ROPE_GEOMETRY}
    text_cfg["layer_types"] = [
        "full_attention" if i % 4 == 3 else "linear_attention" for i in range(g.num_hidden_layers)
    ]
    return {
        "architectures": [g.architecture],
        "model_type": g.model_type,
        "text_config": text_cfg,
        "vision_config": dict(g.vision_geometry),
        "quantization_config": {
            "quant_method": "modelopt_mixed",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "producer": {"name": "hyperflare-hx6-quantizer", "version": "1.0.0"},
            "quantized_layers": _hx6_hx8_quantized_layers() if qlayers is None else qlayers,
        },
    }


def _synthetic_hx6_hx8_manifest():
    g = QWEN4_35B_GEOMETRY
    qlayers = _hx6_hx8_quantized_layers()
    tensors: dict[str, TensorMetadata] = {}
    for name, dtype, shape in expected_tensors(qlayers, g):
        chosen_dtype = dtype[0] if isinstance(dtype, tuple) else dtype
        nbytes = math.prod(shape) * _DTYPE_BYTES[chosen_dtype]
        tensors[name] = TensorMetadata(name, "shard-0.safetensors", 0, nbytes, shape, chosen_dtype)
    return SimpleNamespace(geometry=g, tensors=tensors), qlayers


def _install_mock_b12x_hexint(monkeypatch):
    """Install a CPU-friendly mock of ``b12x.quantization.hexint`` for unit tests."""
    calls: dict[str, list] = {
        "pack_rht_signs_u32": [],
        "prepare_hx8_linear_weight": [],
        "prepare_hx6_moe_weights": [],
        "hx8_linear_out": [],
        "hx6_moe_out": [],
        "prepare_sm89_hexint_program": [],
        "load_sm89_hexint_functions": [],
    }
    mod = ModuleType("b12x.quantization.hexint")

    def pack_rht_signs_u32(seed, full_k, col_start=0, col_end=None, *, device=None, allocate=None):
        end = full_k if col_end is None else col_end
        calls["pack_rht_signs_u32"].append(
            dict(seed=seed, full_k=full_k, col_start=col_start, col_end=end, device=device, allocate=allocate)
        )
        width = end - col_start
        shape = (width // 32,)
        out = allocate(shape, dtype=torch.uint32, device=device) if allocate is not None else torch.empty(shape, dtype=torch.uint32, device=device)
        out.fill_(int(seed) & 0xFFFFFFFF)
        return out

    def prepare_hx8_linear_weight(w_i8, scale_f16, sign_bits, *, allocate=None):
        calls["prepare_hx8_linear_weight"].append(
            dict(w_shape=tuple(w_i8.shape), s_shape=tuple(scale_f16.shape), sign_shape=tuple(sign_bits.shape), w=w_i8.clone(), s=scale_f16.clone())
        )
        n, k = w_i8.shape
        w_shape = (n // 16, k // 128, 4, 4, 32)
        s_shape = (n // 16, k // 128, 16)
        w_packed = allocate(w_shape, dtype=torch.uint32, device=w_i8.device) if allocate is not None else torch.empty(w_shape, dtype=torch.uint32, device=w_i8.device)
        s_packed = allocate(s_shape, dtype=torch.float16, device=w_i8.device) if allocate is not None else torch.empty(s_shape, dtype=torch.float16, device=w_i8.device)
        w_packed.zero_()
        s_packed.zero_()
        return w_packed, s_packed, sign_bits

    def prepare_hx6_moe_weights(w13_u32, s13_f16, w2_u32, s2_f16, sign_gu, sign_dn, *, allocate=None):
        calls["prepare_hx6_moe_weights"].append(
            dict(
                w13_shape=tuple(w13_u32.shape),
                s13_shape=tuple(s13_f16.shape),
                w2_shape=tuple(w2_u32.shape),
                s2_shape=tuple(s2_f16.shape),
                w13=w13_u32.clone(),
                s13=s13_f16.clone(),
                w2=w2_u32.clone(),
                s2=s2_f16.clone(),
            )
        )
        return w13_u32.clone(), s13_f16.clone(), w2_u32.clone(), s2_f16.clone(), sign_gu, sign_dn

    def hx8_linear_workspace_bytes(max_tokens, in_features, out_features):
        return max_tokens * in_features + 256

    def hx8_linear_out(source, w_packed, s_packed, sign_bits, output, workspace):
        calls["hx8_linear_out"].append(
            dict(source=source, w_packed=w_packed, s_packed=s_packed, sign_bits=sign_bits, output=output, workspace=workspace)
        )
        output.fill_(1.25)

    def hx6_moe_workspace_bytes(max_tokens, hidden_size, intermediate_size, num_experts, top_k):
        return max_tokens * top_k * intermediate_size * 2 + 4096

    def hx6_moe_out(
        source,
        w13_packed,
        s13_packed,
        w2_packed,
        s2_packed,
        sign_gu,
        sign_dn,
        router_ids,
        router_weights,
        output,
        workspace,
        num_valid_tokens=None,
    ):
        calls["hx6_moe_out"].append(
            dict(
                source=source,
                router_ids=router_ids,
                router_weights=router_weights,
                output=output,
                workspace=workspace,
                num_valid_tokens=num_valid_tokens,
            )
        )
        output.fill_(2.5)

    def prepare_sm89_hexint_program(device=None):
        calls["prepare_sm89_hexint_program"].append(device)
        return SimpleNamespace(name="hexint_sm89", arch="sm_89", digest="mock")

    def load_sm89_hexint_functions(device):
        calls["load_sm89_hexint_functions"].append(device)
        return {"hx8_linear": object(), "hx6_moe": object()}

    mod.pack_rht_signs_u32 = pack_rht_signs_u32
    mod.prepare_hx8_linear_weight = prepare_hx8_linear_weight
    mod.prepare_hx6_moe_weights = prepare_hx6_moe_weights
    mod.hx8_linear_workspace_bytes = hx8_linear_workspace_bytes
    mod.hx8_linear_out = hx8_linear_out
    mod.hx6_moe_workspace_bytes = hx6_moe_workspace_bytes
    mod.hx6_moe_out = hx6_moe_out
    mod.prepare_sm89_hexint_program = prepare_sm89_hexint_program
    mod.load_sm89_hexint_functions = load_sm89_hexint_functions
    monkeypatch.setitem(sys.modules, "b12x.quantization.hexint", mod)
    return mod, calls


# ---------------------------------------------------------------------------
# 1. Quantization parsing, Qwen4-35B-A3B HX6/HX8 schema & checkpoint validation
# ---------------------------------------------------------------------------


def test_hx6_hx8_full_qwen4_35b_config_and_tensor_schema_validation():
    config = _hx6_hx8_config()
    qlayers = config["quantization_config"]["quantized_layers"]
    assert len(qlayers) == 320
    assert _validate_config(config) is QWEN4_35B_GEOMETRY

    manifest, _ = _synthetic_hx6_hx8_manifest()
    _validate_tensors(manifest.tensors, qlayers, QWEN4_35B_GEOMETRY)

    # Check exact stacked 3D HX6 expert tensor metadata
    for proj, w_shape, s_shape in (
        ("up_proj", (256, 512, 384), (256, 512, 16)),
        ("gate_proj", (256, 512, 384), (256, 512, 16)),
        ("down_proj", (256, 2048, 96), (256, 2048, 4)),
    ):
        w_meta = manifest.tensors[f"{TEXT_PREFIX}.layers.0.mlp.experts.{proj}.weight"]
        s_meta = manifest.tensors[f"{TEXT_PREFIX}.layers.0.mlp.experts.{proj}.weight_scale"]
        assert (w_meta.dtype, w_meta.shape) == ("U32", w_shape)
        assert (s_meta.dtype, s_meta.shape) == ("F16", s_shape)
        assert w_meta.component == "decoder_experts"
        assert s_meta.component == "decoder_experts"

    # Check L0..3 dense stay BF16, L4..39 dense are HX8 (I8 + F16), Vision stays BF16, PLE is FP8
    assert manifest.tensors[f"{TEXT_PREFIX}.layers.3.self_attn.q_proj.weight"].dtype == "BF16"
    assert manifest.tensors[f"{TEXT_PREFIX}.layers.7.self_attn.q_proj.weight"].dtype == "I8"
    assert manifest.tensors[f"{TEXT_PREFIX}.layers.7.self_attn.q_proj.weight_scale"].dtype == "F16"
    assert manifest.tensors[f"{TEXT_PREFIX}.layers.7.self_attn.q_proj.weight_scale"].shape == (8192, 16)
    assert manifest.tensors[f"{TEXT_PREFIX}.layers.7.self_attn.indexer.index_qk_proj.weight"].dtype == "BF16"
    assert manifest.tensors["model.visual.blocks.0.attn.qkv.weight"].dtype == "BF16"
    assert manifest.tensors[f"{PLE_PREFIX}.ngram_embedding.shard_0.weight"].dtype == "F8_E4M3"


def test_qwen38_validate_config_rejects_mismatched_hx8_group_rht_seed():
    bad_qlayers = _hx6_hx8_quantized_layers()
    bad_qlayers[f"{TEXT_PREFIX}.layers.7.self_attn.k_proj"]["rht_seed"] += 1
    with pytest.raises(CheckpointError, match="rht_seed"):
        _validate_config(_hx6_hx8_config(bad_qlayers))


def test_qwen38_validate_config_rejects_hx6_on_dense_or_mtp():
    bad_qlayers = _hx6_hx8_quantized_layers()
    bad_qlayers[f"{TEXT_PREFIX}.layers.7.self_attn.o_proj"] = {
        "quant_algo": "HEXINT6",
        "group_size": 128,
        "rht_block_size": 128,
        "rht_seed": 7,
    }
    with pytest.raises(CheckpointError, match="do not support hx6 storage"):
        _validate_config(_hx6_hx8_config(bad_qlayers))

    bad_mtp = _hx6_hx8_quantized_layers()
    bad_mtp["mtp.layers.0.mlp.experts"] = {
        "quant_algo": "HEXINT6",
        "group_size": 128,
        "rht_block_size": 128,
        "rht_seed_gu": 1,
        "rht_seed_dn": 2,
    }
    with pytest.raises(CheckpointError, match="Qwen MTP experts"):
        _validate_config(_hx6_hx8_config(bad_mtp))


# ---------------------------------------------------------------------------
# 2. Exact decode_weight_bytes (D-05), expert_memory_plan, and KV memory planning
# ---------------------------------------------------------------------------


def test_manifest_decode_weight_bytes_scales_stacked_hx6_experts_by_topk_over_num_experts():
    manifest, _ = _synthetic_hx6_hx8_manifest()
    base_dwb, core_dwb = manifest_decode_weight_bytes(manifest)

    # Exact 40L HX6 routed expert total stored bytes: 24,662,507,520 B (22.97 GiB)
    expert_total = sum(
        t.nbytes for t in manifest.tensors.values() if t.component == "decoder_experts"
    )
    assert expert_total == 40 * 3 * (256 * 512 * 384 * 4 + 256 * 512 * 16 * 2)
    assert expert_total == 24_662_507_520
    # Active 8/256 experts at M=1 decode: 770,703,360 B (770.70 MB)
    active_experts = (expert_total * 8) // 256
    assert active_experts == 770_703_360

    # Verify exact base_dwb uses 8/256 active experts (NOT unscaled 24.66 GB!)
    dense_total = sum(
        t.nbytes // QWEN4_35B_GEOMETRY.vocab_size
        if name == f"{TEXT_PREFIX}.embed_tokens.weight"
        else t.nbytes
        for name, t in manifest.tensors.items()
        if t.component == "decoder_other"
    )
    assert base_dwb == dense_total + active_experts
    assert 3_500_000_000 < base_dwb < 4_200_000_000
    assert base_dwb < 4_443_187_816  # Strictly smaller than MXFP8's exact 4,443,187,816 B!

    # Verify exact core_dwb (L12..27 = 16 layers: 12 GDN + 4 QSA, all HX8 dense + 8/256 HX6 experts)
    core_dense = sum(
        t.nbytes
        for name, t in manifest.tensors.items()
        if t.component == "decoder_other"
        and any(name.startswith(f"{TEXT_PREFIX}.layers.{lid}.") for lid in range(12, 28))
    )
    core_active_experts = (
        sum(
            t.nbytes
            for name, t in manifest.tensors.items()
            if t.component == "decoder_experts"
            and any(name.startswith(f"{TEXT_PREFIX}.layers.{lid}.") for lid in range(12, 28))
        )
        * 8
    ) // 256
    assert core_dwb == core_dense + core_active_experts
    assert core_dwb == 1_180_404_224
    assert core_dwb < 1_295_641_120  # Strictly smaller than MXFP8's exact 1,295,641,120 B!

    # Verify build_loop_model_variants propagates HX6/HX8 decode_weight_bytes cleanly for 4-model serving
    variants = build_loop_model_variants(
        "Qwen4-35B-A3B",
        (1, 3),
        loop_cd_enabled=True,
        steering_enabled=True,
        steering_sidecar_bytes=200_000,
        base_decode_weight_bytes=base_dwb,
        core_pass_decode_weight_bytes=core_dwb,
        sidecar_bytes=LOOP4HC_V30_SIDECAR_WEIGHT_BYTES,
    )
    by_name = {v["model_name"]: v for v in variants}
    assert by_name["Qwen4-35B-A3B"]["decode_weight_bytes"] == base_dwb
    assert by_name["Qwen4-35B-A3B-Looped"]["decode_weight_bytes"] == (
        base_dwb + 2 * (core_dwb + LOOP4HC_V30_SIDECAR_WEIGHT_BYTES)
    )
    assert by_name["Qwen4-35B-A3B-WARMIND"]["decode_weight_bytes"] == base_dwb + 200_000

    # Verify expert_memory_plan on stacked 3D HX6 layer
    plan = expert_memory_plan(manifest, 0)
    assert plan.packed_bytes == 616_562_688
    assert plan.csf_bytes == 0
    assert plan.scale_scratch_bytes == 0


def test_qwen4_35b_recipe_inspect_replacement_grants_freed_hx6_vram(tmp_path: Path):
    manifest, _ = _synthetic_hx6_hx8_manifest()
    config = _hx6_hx8_config()
    (tmp_path / "config.json").write_text(json.dumps(config))

    total_stored = sum(t.nbytes for t in manifest.tensors.values())
    gpu_stored = sum(
        t.nbytes for t in manifest.tensors.values() if t.component in ("decoder_experts", "decoder_other", "vision")
    )
    assert 29_500_000_000 < gpu_stored < 30_500_000_000  # ~29.96 GB GPU core

    mxfp8_ckpt = replace(
        QWEN4_35B_RECIPE.checkpoints[0],
        alias="qwen4-35b-a3b-mxfp8",
        repository="eidonix/Qwen4-35B-A3B-MXFP8",
        revision="f1feaf4809b74ff9cb0e1db87f6946a115f4b3d5",
        stored_bytes=60_740_793_778,
        device_bytes=40_260_335_026,
        draft_bytes=1_717_249_536,
        expansion_bytes=0,
    )
    replacement = replace(
        mxfp8_ckpt,
        repository="local/hx6-hx8",
        revision="local",
        stored_bytes=total_stored,
        device_bytes=round(mxfp8_ckpt.device_bytes * (total_stored / mxfp8_ckpt.stored_bytes)),
        expansion_bytes=0,
    )
    inspected = inspect_replacement(tmp_path, replacement)
    assert inspected is not None
    assert inspected.expansion_bytes == 0

    mxfp8_tp2_per_gpu = QWEN4_35B_RECIPE.weights_bytes(mxfp8_ckpt, world_size=2)
    hx6_tp2_per_gpu = QWEN4_35B_RECIPE.weights_bytes(inspected, world_size=2)
    saved_per_gpu_gib = (mxfp8_tp2_per_gpu - hx6_tp2_per_gpu) / (1 << 30)
    # HX6/HX8 frees ~4.0 GiB/GPU on TP2 vs MXFP8!
    assert 3.8 < saved_per_gpu_gib < 4.3


# ---------------------------------------------------------------------------
# 3. @weight_container registration, zero-copy row slicing, and custom_op FakeTensor
# ---------------------------------------------------------------------------


def test_weight_container_registration_and_rebuild_manifest_enumeration():
    hx8_key = f"{HexInt8Weight.__module__}.{HexInt8Weight.__qualname__}"
    hx6_key = f"{HexInt6Experts.__module__}.{HexInt6Experts.__qualname__}"
    assert CONTAINER_FIELDS[hx8_key] == ("w_packed", "s_packed", "sign_bits")
    assert CONTAINER_FIELDS[hx6_key] == (
        "w13_packed",
        "s13_packed",
        "w2_packed",
        "s2_packed",
        "sign_gu",
        "sign_dn",
    )

    w_hx8 = HexInt8Weight(
        w_packed=torch.zeros((2, 1, 4, 4, 32), dtype=torch.uint32),
        s_packed=torch.zeros((2, 1, 16), dtype=torch.float16),
        sign_bits=torch.zeros((4,), dtype=torch.uint32),
        in_features=128,
        out_features=32,
    )
    e_hx6 = HexInt6Experts(
        w13_packed=torch.zeros((2, 2, 24), dtype=torch.uint32),
        s13_packed=torch.zeros((2, 2, 1), dtype=torch.float16),
        w2_packed=torch.zeros((2, 2, 24), dtype=torch.uint32),
        s2_packed=torch.zeros((2, 2, 1), dtype=torch.float16),
        sign_gu=torch.zeros((4,), dtype=torch.uint32),
        sign_dn=torch.zeros((4,), dtype=torch.uint32),
        num_experts=2,
        hidden_size=128,
        intermediate_size=128,
    )
    @dataclass(frozen=True)
    class _FakeMoe:
        experts: object

    @dataclass(frozen=True)
    class _FakeLayer:
        attention: dict
        moe: _FakeMoe

    @dataclass(frozen=True)
    class _FakeModelWeights:
        layers: tuple

    fake_weights = _FakeModelWeights(layers=(_FakeLayer(attention={"qkv": w_hx8}, moe=_FakeMoe(experts=e_hx6)),))
    decl = declare_weights(fake_weights, components={"misc_ignored": "misc"}, layers=("layers",))
    views = list(declared_views(decl))
    names = {name for name, *_ in views}
    assert any(n.endswith(".w_packed") for n in names)
    assert any(n.endswith(".s_packed") for n in names)
    assert any(n.endswith(".sign_bits") for n in names)
    assert any(n.endswith(".w13_packed") for n in names)
    assert any(n.endswith(".s13_packed") for n in names)
    assert any(n.endswith(".w2_packed") for n in names)
    assert any(n.endswith(".s2_packed") for n in names)
    assert any(n.endswith(".sign_gu") for n in names)
    assert any(n.endswith(".sign_dn") for n in names)
    assert all(group == "layer-000" for _, _, _, group, _ in views)


def test_hx8_zero_copy_row_slicing():
    w = HexInt8Weight(
        w_packed=torch.arange(4 * 2 * 4 * 4 * 32, dtype=torch.int64).to(torch.uint32).view(4, 2, 4, 4, 32),
        s_packed=torch.arange(4 * 2 * 16, dtype=torch.float16).view(4, 2, 16),
        sign_bits=torch.arange(8, dtype=torch.int64).to(torch.uint32),
        in_features=256,
        out_features=64,
    )
    sub = _slice_linear_weight_rows(w, 16, 48)
    assert isinstance(sub, HexInt8Weight)
    assert sub.in_features == 256
    assert sub.out_features == 32
    assert sub.w_packed.is_contiguous() and sub.s_packed.is_contiguous()
    assert sub.sign_bits is w.sign_bits
    assert sub.w_packed.untyped_storage().data_ptr() == w.w_packed.untyped_storage().data_ptr()
    assert torch.equal(sub.w_packed, w.w_packed[1:3])
    assert torch.equal(sub.s_packed, w.s_packed[1:3])
    # Unaligned or out-of-bounds slices cleanly return None
    assert _slice_linear_weight_rows(w, 8, 32) is None
    assert _slice_linear_weight_rows(w, 16, 80) is None


def test_custom_ops_registered_and_fake_tensor_meta_inference(monkeypatch):
    _, calls = _install_mock_b12x_hexint(monkeypatch)
    assert hasattr(torch.ops.flare, "hx8_linear_out")
    assert hasattr(torch.ops.flare, "hx6_moe_out")

    with FakeTensorMode():
        src = torch.empty((4, 256), dtype=torch.bfloat16)
        w_p = torch.empty((2, 2, 4, 4, 32), dtype=torch.uint32)
        s_p = torch.empty((2, 2, 16), dtype=torch.float16)
        signs = torch.empty((8,), dtype=torch.uint32)
        out = torch.empty((4, 32), dtype=torch.bfloat16)
        ws = torch.empty((1024,), dtype=torch.uint8)
        torch.ops.flare.hx8_linear_out(src, w_p, s_p, signs, out, ws)

        w13 = torch.empty((4, 256, 48), dtype=torch.uint32)
        s13 = torch.empty((4, 256, 2), dtype=torch.float16)
        w2 = torch.empty((4, 256, 24), dtype=torch.uint32)
        s2 = torch.empty((4, 256, 1), dtype=torch.float16)
        s_gu = torch.empty((8,), dtype=torch.uint32)
        s_dn = torch.empty((4,), dtype=torch.uint32)
        ids = torch.empty((4, 2), dtype=torch.int32)
        wts = torch.empty((4, 2), dtype=torch.float32)
        moe_out = torch.empty((4, 256), dtype=torch.bfloat16)
        valid = torch.empty((1,), dtype=torch.int32)
        torch.ops.flare.hx6_moe_out(src, w13, s13, w2, s2, s_gu, s_dn, ids, wts, moe_out, ws, None)
        torch.ops.flare.hx6_moe_out(src, w13, s13, w2, s2, s_gu, s_dn, ids, wts, moe_out, ws, valid)
    assert calls["hx8_linear_out"] == []
    assert calls["hx6_moe_out"] == []

    # Real CPU eager dispatch through custom_op
    src_r = torch.zeros((2, 128), dtype=torch.bfloat16)
    out_r = torch.zeros((2, 32), dtype=torch.bfloat16)
    ws_r = torch.zeros((256,), dtype=torch.uint8)
    torch.ops.flare.hx8_linear_out(
        src_r,
        torch.zeros((2, 1, 4, 4, 32), dtype=torch.uint32),
        torch.zeros((2, 1, 16), dtype=torch.float16),
        torch.zeros((4,), dtype=torch.uint32),
        out_r,
        ws_r,
    )
    assert len(calls["hx8_linear_out"]) == 1
    assert torch.all(out_r == 1.25)


# ---------------------------------------------------------------------------
# 4. DirectWeightLoader & QwenWeightLoader HX8/HX6 TP2-invariant slicing
# ---------------------------------------------------------------------------


def _make_mock_loader(loader_cls, sources, quantization, **kwargs):
    loader = loader_cls.__new__(loader_cls)
    loader.device = torch.device("cpu")
    loader.quantization = quantization
    loader._sources = sources
    loader._display = None
    loader._stack = None
    loader.manifest = SimpleNamespace(geometry=QWEN4_35B_GEOMETRY, tensors={})
    for k, v in kwargs.items():
        setattr(loader, k, v)

    def copy_fn(dst, src):
        dst.copy_(src)
        return True

    loader._session = SimpleNamespace(__call__=copy_fn, flush=lambda: None)
    loader._copy = lambda dst, src, *, numeric=True: dst.copy_(src)
    return loader


def test_direct_weight_loader_hx8_tp2_column_slice_and_group_seed_checks(monkeypatch):
    _, calls = _install_mock_b12x_hexint(monkeypatch)
    monkeypatch.setattr("hyperflare_recipes.components.weights.persistent_empty", torch.empty)

    # Column-sharded projection (K=512 -> TP2 rank 0 [0:256], rank 1 [256:512])
    w_src = torch.arange(32 * 512, dtype=torch.int64).remainder(127).to(torch.int8).view(32, 512)
    s_src = torch.arange(32 * 4, dtype=torch.float16).view(32, 4)
    qlayers = {
        "layer.out_proj": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 12345},
        "layer.q_proj": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 555},
        "layer.k_proj": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 555},
        "layer.other_proj": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 777},
    }
    sources = {
        "layer.out_proj.weight": w_src,
        "layer.out_proj.weight_scale": s_src,
        "layer.q_proj.weight": torch.ones((32, 256), dtype=torch.int8),
        "layer.q_proj.weight_scale": torch.ones((32, 2), dtype=torch.float16),
        "layer.k_proj.weight": torch.full((16, 256), 2, dtype=torch.int8),
        "layer.k_proj.weight_scale": torch.full((16, 2), 2.0, dtype=torch.float16),
        "layer.other_proj.weight": torch.full((16, 256), 3, dtype=torch.int8),
        "layer.other_proj.weight_scale": torch.full((16, 2), 3.0, dtype=torch.float16),
    }
    loader = _make_mock_loader(DirectWeightLoader, sources, qlayers)

    # TP2 rank 1 column slice [256:512]: MUST pass full_k=512, col_start=256, col_end=512!
    loaded_r1 = loader.load_linear("layer.out_proj", columns=(256, 512))
    assert isinstance(loaded_r1, HexInt8Weight)
    assert (loaded_r1.in_features, loaded_r1.out_features) == (256, 32)
    assert calls["pack_rht_signs_u32"][-1]["seed"] == 12345
    assert calls["pack_rht_signs_u32"][-1]["full_k"] == 512
    assert calls["pack_rht_signs_u32"][-1]["col_start"] == 256
    assert calls["pack_rht_signs_u32"][-1]["col_end"] == 512
    assert torch.equal(calls["prepare_hx8_linear_weight"][-1]["w"], w_src[:, 256:512])
    assert torch.equal(calls["prepare_hx8_linear_weight"][-1]["s"], s_src[:, 2:4])

    # Fused group with matching seed succeeds and concatenates rows
    fused = loader.load_linear_group(("layer.q_proj", "layer.k_proj"))
    assert isinstance(fused, HexInt8Weight)
    assert (fused.in_features, fused.out_features) == (256, 48)
    assert torch.all(calls["prepare_hx8_linear_weight"][-1]["w"][:32] == 1)
    assert torch.all(calls["prepare_hx8_linear_weight"][-1]["w"][32:] == 2)

    # Fused group with mismatched seed fails closed
    with pytest.raises(ValueError, match="rht_seed"):
        loader.load_linear_group(("layer.q_proj", "layer.other_proj"))

    # Mixed linear group splits mismatched-seed HX8 projections into GroupedLinearWeights
    mixed = loader.load_mixed_linear_group(("layer.q_proj", "layer.k_proj", "layer.other_proj"))
    assert isinstance(mixed, GroupedLinearWeights)
    assert mixed.widths == (48, 16)


def test_qwen_weight_loader_hx6_experts_tp2_exact_slices(monkeypatch):
    _, calls = _install_mock_b12x_hexint(monkeypatch)
    monkeypatch.setattr("hyperflare_recipes.components.weights.persistent_empty", torch.empty)

    # Small geometry matching Qwen4 divisibility (E=4, H=256, I=512 -> TP2 local=256)
    mini_g = SimpleNamespace(
        num_hidden_layers=2,
        num_experts=4,
        hidden_size=256,
        moe_intermediate_size=512,
    )
    prefix = f"{TEXT_PREFIX}.layers.0.mlp.experts"
    qlayers = {
        prefix: {
            "quant_algo": "HEXINT6",
            "group_size": 128,
            "rht_block_size": 128,
            "rht_seed_gu": 10001,
            "rht_seed_dn": 10002,
        }
    }
    up_w = torch.arange(4 * 512 * 48, dtype=torch.int64).to(torch.uint32).view(4, 512, 48)
    up_s = torch.arange(4 * 512 * 2, dtype=torch.float16).view(4, 512, 2)
    gate_w = (torch.arange(4 * 512 * 48, dtype=torch.int64) + 1_000_000).to(torch.uint32).view(4, 512, 48)
    gate_s = (torch.arange(4 * 512 * 2, dtype=torch.float16) + 10.0).view(4, 512, 2)
    down_w = torch.arange(4 * 256 * 96, dtype=torch.int64).to(torch.uint32).view(4, 256, 96)
    down_s = torch.arange(4 * 256 * 4, dtype=torch.float16).view(4, 256, 4)

    sources = {
        f"{prefix}.up_proj.weight": up_w,
        f"{prefix}.up_proj.weight_scale": up_s,
        f"{prefix}.gate_proj.weight": gate_w,
        f"{prefix}.gate_proj.weight_scale": gate_s,
        f"{prefix}.down_proj.weight": down_w,
        f"{prefix}.down_proj.weight_scale": down_s,
    }
    loader = _make_mock_loader(
        QwenWeightLoader,
        sources,
        qlayers,
        shard=TensorParallelShard(1, 2),
        force_moe_decode_a16=False,
        geometry=mini_g,
    )
    experts = loader.load_experts(0)
    assert isinstance(experts, HexInt6Experts)
    assert (experts.num_experts, experts.hidden_size, experts.intermediate_size) == (4, 256, 256)
    assert experts.has_csf_blocks is False

    # Verify rank 1 took [256:512] for up/gate ([up; gate] order in w13) and [48:96] / [2:4] for down!
    prep = calls["prepare_hx6_moe_weights"][-1]
    assert torch.equal(prep["w13"][:, :256, :], up_w[:, 256:512, :])
    assert torch.equal(prep["w13"][:, 256:, :], gate_w[:, 256:512, :])
    assert torch.equal(prep["s13"][:, :256, :], up_s[:, 256:512, :])
    assert torch.equal(prep["s13"][:, 256:, :], gate_s[:, 256:512, :])
    assert torch.equal(prep["w2"], down_w[:, :, 48:96])
    assert torch.equal(prep["s2"], down_s[:, :, 2:4])

    # Verify TP2-exact RHT sign slicing: gu full_k=256 [0:256], dn full_k=512 [256:512]!
    sign_gu_call, sign_dn_call = calls["pack_rht_signs_u32"][-2:]
    assert sign_gu_call["seed"] == 10001 and (sign_gu_call["full_k"], sign_gu_call["col_start"], sign_gu_call["col_end"]) == (256, 0, 256)
    assert sign_dn_call["seed"] == 10002 and (sign_dn_call["full_k"], sign_dn_call["col_start"], sign_dn_call["col_end"]) == (512, 256, 512)

    # force_moe_decode_a16 must fail closed on HX6
    loader.force_moe_decode_a16 = True
    with pytest.raises(ValueError, match="force_moe_decode_a16"):
        loader.load_experts(0)


# ---------------------------------------------------------------------------
# 5. Projection & MoE component dispatch (prepare_projection, PreparedRoutedExperts)
# ---------------------------------------------------------------------------


def test_hexint_projection_and_routed_experts_dispatch_and_functional_flow(monkeypatch):
    _, calls = _install_mock_b12x_hexint(monkeypatch)
    requests = []
    finalizers = []
    session = SimpleNamespace(
        prepare=lambda batch: requests.extend(batch),
        register_finalizer=lambda fn: finalizers.append(fn),
    )

    # Patch plan memory_requirements for CPU-only execution (native_plan queries CUDA device otherwise)
    def fake_plan_hx8(m, k, n, dev):
        spec = scratch_buffer_spec(HX8_LINEAR_COMPONENT, nbytes=512, device=torch.device(dev))
        return SimpleNamespace(
            component_id=HX8_LINEAR_COMPONENT,
            handle=101,
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=512, scratch=(spec,)),
            scratch_specs=lambda: (spec,),
            request=lambda **kw: SimpleNamespace(**kw),
        )

    def fake_plan_hx6(m, e, h, i, top_k, dev):
        spec = scratch_buffer_spec(HX6_MOE_COMPONENT, nbytes=1024, device=torch.device(dev))
        return SimpleNamespace(
            component_id=HX6_MOE_COMPONENT,
            handle=202,
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=1024, scratch=(spec,)),
            scratch_specs=lambda: (spec,),
            request=lambda **kw: SimpleNamespace(**kw),
        )

    monkeypatch.setattr("hyperflare_recipes.components.hexint.plan_hx8_linear", fake_plan_hx8)
    monkeypatch.setattr("hyperflare_recipes.components.hexint.plan_hx6_moe", fake_plan_hx6)

    w_hx8 = HexInt8Weight(
        w_packed=torch.zeros((2, 1, 4, 4, 32), dtype=torch.uint32),
        s_packed=torch.zeros((2, 1, 16), dtype=torch.float16),
        sign_bits=torch.zeros((4,), dtype=torch.uint32),
        in_features=128,
        out_features=32,
    )
    src = torch.zeros((4, 128), dtype=torch.bfloat16)
    out = torch.zeros((4, 32), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="bias is not supported"):
        prepare_projection(src, w_hx8, out, session=session, name="bad.bias", workspace=None, bias=torch.zeros(32))
    with pytest.raises(ValueError, match="source_activation"):
        prepare_projection(src, w_hx8, out, session=session, name="bad.act", workspace=None, source_activation="swiglu_bf16")

    proj = prepare_projection(src, w_hx8, out, session=session, name="layer4.qkv", workspace=None)
    assert isinstance(proj, HexInt8Projection)
    assert proj.plan.component_id == HX8_LINEAR_COMPONENT
    proj.functional(session=session)
    for fn in finalizers:
        fn()
    finalizers.clear()
    res = proj(src)
    assert res.shape == (4, 32) and res.dtype == torch.bfloat16
    assert torch.all(res == 1.25)
    assert len(calls["hx8_linear_out"]) == 1

    # PreparedRoutedExperts.__new__ dispatches HexInt6Experts -> HexInt6RoutedExperts
    e_hx6 = HexInt6Experts(
        w13_packed=torch.zeros((4, 256, 24), dtype=torch.uint32),
        s13_packed=torch.zeros((4, 256, 1), dtype=torch.float16),
        w2_packed=torch.zeros((4, 128, 24), dtype=torch.uint32),
        s2_packed=torch.zeros((4, 128, 1), dtype=torch.float16),
        sign_gu=torch.zeros((4,), dtype=torch.uint32),
        sign_dn=torch.zeros((4,), dtype=torch.uint32),
        num_experts=4,
        hidden_size=128,
        intermediate_size=128,
    )
    ids = torch.zeros((4, 2), dtype=torch.int32)
    wts = torch.full((4, 2), 0.5, dtype=torch.float32)
    moe_out = torch.zeros((4, 128), dtype=torch.bfloat16)
    routed = PreparedRoutedExperts(src, e_hx6, ids, wts, moe_out, session=session, name="layer0.experts", workspace=None)
    assert isinstance(routed, HexInt6RoutedExperts)
    assert routed.reduces_into_shared is False
    assert routed.grouped_output is False
    assert routed.binding.implementation == "sm89_hexint6"
    assert routed.plan.component_id == HX6_MOE_COMPONENT
    # Bound execution works before functional()
    bound_res = routed()
    assert bound_res is moe_out and torch.all(bound_res == 2.5)
    # Fail-closed rejections for unsupported activation modes
    with pytest.raises(ValueError, match="A4 prefill"):
        PreparedRoutedExperts(src, e_hx6, ids, wts, moe_out, session=session, name="bad.a4", a4_prefill=True)
    with pytest.raises(ValueError, match="BF16 activations"):
        PreparedRoutedExperts(src, e_hx6, ids, wts, moe_out, session=session, name="bad.scales", a_scales=torch.ones(1))
    routed.functional(session=session)
    for fn in finalizers:
        fn()
    nvalid = torch.tensor([3], dtype=torch.int32)
    moe_res = routed(src, ids, wts, num_valid_tokens=nvalid)
    assert moe_res.shape == (4, 128) and moe_res.dtype == torch.bfloat16
    assert torch.all(moe_res == 2.5)
    assert calls["hx6_moe_out"][-1]["num_valid_tokens"] is nvalid

    # Verify HexInt8Projection bound execution + functional(release_weight=True) with explicit weight override
    out_b = torch.zeros((4, 32), dtype=torch.bfloat16)
    proj_b = HexInt8Projection(src, w_hx8, out_b, session=session, name="layer4.bound", workspace=None)
    assert proj_b(src) is out_b
    proj_b.functional(session=session, release_weight=True)
    assert proj_b.weight is None
    override_res = proj_b(src, weight=w_hx8)
    assert override_res.shape == (4, 32) and torch.all(override_res == 1.25)


def test_concurrent_shared_expert_extracts_hexint8_weights_and_sign_bits(monkeypatch):
    from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert

    _, calls = _install_mock_b12x_hexint(monkeypatch)
    requests = []
    session = SimpleNamespace(prepare=lambda batch: requests.extend(batch))

    def fake_plan_hx8(m, k, n, dev):
        spec = scratch_buffer_spec(HX8_LINEAR_COMPONENT, nbytes=256, device=torch.device(dev))
        return SimpleNamespace(
            component_id=HX8_LINEAR_COMPONENT,
            handle=303,
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=256, scratch=(spec,)),
            scratch_specs=lambda: (spec,),
            request=lambda **kw: SimpleNamespace(**kw),
        )

    monkeypatch.setattr("hyperflare_recipes.components.hexint.plan_hx8_linear", fake_plan_hx8)

    w_up = HexInt8Weight(
        w_packed=torch.zeros((16, 1, 4, 4, 32), dtype=torch.uint32),
        s_packed=torch.zeros((16, 1, 16), dtype=torch.float16),
        sign_bits=torch.full((4,), 7, dtype=torch.uint32),
        in_features=128,
        out_features=256,
    )
    w_dn = HexInt8Weight(
        w_packed=torch.zeros((8, 1, 4, 4, 32), dtype=torch.uint32),
        s_packed=torch.zeros((8, 1, 16), dtype=torch.float16),
        sign_bits=torch.full((4,), 9, dtype=torch.uint32),
        in_features=128,
        out_features=128,
    )
    src = torch.zeros((4, 128), dtype=torch.bfloat16)
    gate_up = torch.zeros((4, 256), dtype=torch.bfloat16)
    inter = torch.zeros((4, 128), dtype=torch.bfloat16)
    projected = torch.zeros((4, 128), dtype=torch.bfloat16)
    up_proj = HexInt8Projection(src, w_up, gate_up, session=session, name="shared.up", workspace=None)
    dn_proj = HexInt8Projection(inter, w_dn, projected, session=session, name="shared.dn", workspace=None)

    # Stub ScratchArena so ConcurrentSharedExpert.__init__ runs on CPU without CUDA streams
    registered = []
    class _FakeArena:
        overlap = True
        auxiliary_stream = SimpleNamespace(cuda_stream=999)
        def register_parallel(self, *plans):
            registered.append(plans)
        def views(self, *specs):
            return tuple(torch.empty(shape, dtype=dtype) for shape, dtype in specs)
        def register_finalizer(self, fn):
            fn()

    monkeypatch.setattr("hyperflare_recipes.components.expert_overlap.ScratchArena", _FakeArena)
    fake_mlp = SimpleNamespace(
        up_projection=up_proj,
        down_projection=dn_proj,
        intermediate=inter,
        activation_plan=SimpleNamespace(handle=404),
    )
    main_plan = SimpleNamespace(handle=505, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=128))
    conc = ConcurrentSharedExpert(
        fake_mlp,
        parallel_plans=(main_plan,),
        session=session,
        workspace=_FakeArena(),
    )
    assert conc.scale_kinds == [4, 4]
    assert conc.weights == [w_up.w_packed, w_dn.w_packed]
    assert conc.scales == [w_up.s_packed, w_dn.s_packed]
    assert conc.gains == [w_up.sign_bits, w_dn.sign_bits]
    assert len(registered) == 2


def test_hexint8_non_contiguous_output_and_idempotent_functional(monkeypatch):
    _, calls = _install_mock_b12x_hexint(monkeypatch)
    requests = []
    session = SimpleNamespace(prepare=lambda batch: requests.extend(batch))

    def fake_plan_hx8(m, k, n, dev):
        spec = scratch_buffer_spec(HX8_LINEAR_COMPONENT, nbytes=256, device=torch.device(dev))
        return SimpleNamespace(
            component_id=HX8_LINEAR_COMPONENT,
            handle=606,
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=256, scratch=(spec,)),
            scratch_specs=lambda: (spec,),
            request=lambda **kw: SimpleNamespace(**kw),
        )

    monkeypatch.setattr("hyperflare_recipes.components.hexint.plan_hx8_linear", fake_plan_hx8)

    w_hx8 = HexInt8Weight(
        w_packed=torch.zeros((2, 1, 4, 4, 32), dtype=torch.uint32),
        s_packed=torch.zeros((2, 1, 16), dtype=torch.float16),
        sign_bits=torch.zeros((4,), dtype=torch.uint32),
        in_features=128,
        out_features=32,
    )
    # Non-contiguous column slice (mirrors GDNScratch(pack_ba=True) projected_qkvz / projected_ba)
    wide = torch.zeros((4, 64), dtype=torch.bfloat16)
    strided_out = wide[:, :32]
    assert not strided_out.is_contiguous()
    src = torch.zeros((4, 128), dtype=torch.bfloat16)

    proj = HexInt8Projection(src, w_hx8, strided_out, session=session, name="gdn.strided", workspace=None)
    # Warmup prepare_call must stage into a contiguous target
    prepared = requests[-1].prepare_call(None)
    prepared.run()
    assert calls["hx8_linear_out"][-1]["output"].is_contiguous()

    # Bound call copies staged output into the non-contiguous slice without disturbing adjacent columns
    res_bound = proj(src)
    assert res_bound is strided_out
    assert torch.all(wide[:, :32] == 1.25)
    assert torch.all(wide[:, 32:] == 0.0)

    # Double .functional() (as ConcurrentSharedExpert + PreparedSharedExpert perform) is idempotent
    proj.functional(session=session)
    proj.functional(session=session)
    res_func = proj(src)
    assert res_func.shape == (4, 32) and res_func.stride() == (64, 1)
    assert torch.all(res_func == 1.25)


# ---------------------------------------------------------------------------
# Wave 1.1 Regression Tests (P0-1, P0-3, P1-3, P1-5, P2-2)
# ---------------------------------------------------------------------------


def test_hexint_forward_metadata_dumps_loads_and_torch_export(monkeypatch):
    """P0-1: Prepared HX8/HX6 states contain zero unpicklable CUfunction handles, round-trip
    through CompilePool forward_metadata.dumps/loads, and trace cleanly under torch.export.export."""
    import cuda.bindings.driver as cu
    from b12x.preparation import PreparedSlot, PreparedState
    from ignition.preparation import forward_metadata

    from hyperflare_recipes.components.hexint import (
        HexInt6MoeQuery,
        HexInt8LinearQuery,
        _HexInt6MoeState,
        _HexInt8LinearState,
    )

    _, calls = _install_mock_b12x_hexint(monkeypatch)
    # Return genuine unpicklable CUfunction handles from load_sm89_hexint_functions
    monkeypatch.setattr(
        sys.modules["b12x.quantization.hexint"],
        "load_sm89_hexint_functions",
        lambda device: {"hx8_decode_tc_m1_fused_sm89": cu.CUfunction(0)},
    )

    hx8_state = _HexInt8LinearState(torch.device("cpu"), HexInt8LinearQuery(4, 128, 32))
    hx6_state = _HexInt6MoeState(torch.device("cpu"), HexInt6MoeQuery(4, 8, 128, 128, 2))
    assert not hasattr(hx8_state, "functions")
    assert not hasattr(hx6_state, "functions")

    requests = []
    session = SimpleNamespace(prepare=lambda batch: requests.extend(batch))

    def make_plan_with_state(comp_id, state_obj, nbytes, handle):
        spec = scratch_buffer_spec(comp_id, nbytes=nbytes, device=torch.device("cpu"))
        slot = PreparedSlot()
        slot._prepared = PreparedState(
            state=state_obj,
            selection=SimpleNamespace(component_id=comp_id),
            programs=frozenset(),
            retained=(cu.CUfunction(0),),
            owners=(),
            closers=(),
            device=torch.device("cpu"),
        )
        return SimpleNamespace(
            component_id=comp_id,
            handle=handle,
            slot=slot,
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=nbytes, scratch=(spec,)),
            scratch_specs=lambda: (spec,),
            request=lambda **kw: SimpleNamespace(**kw),
        )

    monkeypatch.setattr(
        "hyperflare_recipes.components.hexint.plan_hx8_linear",
        lambda m, k, n, dev: make_plan_with_state(HX8_LINEAR_COMPONENT, hx8_state, 256, 701),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.hexint.plan_hx6_moe",
        lambda m, e, h, i, tk, dev: make_plan_with_state(HX6_MOE_COMPONENT, hx6_state, 512, 702),
    )

    w_hx8 = HexInt8Weight(
        w_packed=torch.zeros((2, 1, 4, 4, 32), dtype=torch.uint32),
        s_packed=torch.zeros((2, 1, 16), dtype=torch.float16),
        sign_bits=torch.zeros((4,), dtype=torch.uint32),
        in_features=128,
        out_features=32,
    )
    src = torch.zeros((4, 128), dtype=torch.bfloat16)
    out_lin = torch.zeros((4, 32), dtype=torch.bfloat16)
    proj = HexInt8Projection(src, w_hx8, out_lin, session=session, name="p0_1.hx8", workspace=None)
    proj.functional(session=session)

    exp = HexInt6Experts(
        w13_packed=torch.zeros((8, 16, 1, 4, 3, 32), dtype=torch.uint32),
        s13_packed=torch.zeros((8, 16, 1, 16), dtype=torch.float16),
        w2_packed=torch.zeros((8, 8, 1, 4, 3, 32), dtype=torch.uint32),
        s2_packed=torch.zeros((8, 8, 1, 16), dtype=torch.float16),
        sign_gu=torch.zeros((4,), dtype=torch.uint32),
        sign_dn=torch.zeros((4,), dtype=torch.uint32),
        num_experts=8,
        hidden_size=128,
        intermediate_size=128,
    )
    ids = torch.zeros((4, 2), dtype=torch.int32)
    wts = torch.full((4, 2), 0.5, dtype=torch.float32)
    out_moe = torch.zeros((4, 128), dtype=torch.bfloat16)
    routed = HexInt6RoutedExperts(
        src, exp, ids, wts, out_moe, session=session, name="p0_1.hx6", workspace=None
    )
    routed.functional(session=session)

    # Round-trip through CompilePool forward_metadata.dumps/loads (including PreparedState!).
    payload = forward_metadata.dumps((proj, routed, hx8_state, hx6_state))
    restored_proj, restored_routed, restored_hx8_state, restored_hx6_state = forward_metadata.loads(payload)
    assert isinstance(restored_proj, HexInt8Projection)
    assert isinstance(restored_routed, HexInt6RoutedExperts)
    assert restored_hx8_state.workspace_nbytes == hx8_state.workspace_nbytes
    assert restored_hx6_state.workspace_nbytes == hx6_state.workspace_nbytes

    # Verify torch.export.export traces BOTH custom ops cleanly!
    class _HX8Module(torch.nn.Module):
        def forward(self, x):
            return proj(x)

    class _HX6Module(torch.nn.Module):
        def forward(self, x, r_ids, r_wts, n_valid):
            return routed(x, r_ids, r_wts, num_valid_tokens=n_valid)

    ep_hx8 = torch.export.export(_HX8Module(), (src,))
    hx8_targets = {n.target for n in ep_hx8.graph.nodes if n.op == "call_function"}
    assert torch.ops.flare.hx8_linear_out.default in hx8_targets

    n_valid = torch.tensor([4], dtype=torch.int32)
    ep_hx6 = torch.export.export(_HX6Module(), (src, ids, wts, n_valid))
    hx6_targets = {n.target for n in ep_hx6.graph.nodes if n.op == "call_function"}
    assert torch.ops.flare.hx6_moe_out.default in hx6_targets


def test_qwen38_recipes_propagate_hx6_prefill_threshold_env():
    """P0-3: Both RECIPE and QWEN4_35B_RECIPE propagate B12X_HX6_MOE_PREFILL_THRESHOLD."""
    from hyperflare_recipes.recipes.qwen38.recipe import RECIPE

    for recipe in (RECIPE, QWEN4_35B_RECIPE):
        val = recipe.b12x_environment.get("B12X_HX6_MOE_PREFILL_THRESHOLD")
        assert isinstance(val, str) and (val == "auto" or int(val) > 0)


def test_direct_weight_loader_hx8_tp4_concatenated_row_alignment(monkeypatch):
    """P1-5: HEXINT8 group row alignment is validated after concatenation (TP4 8+8=16 passes, 8+4=12 fails)."""
    _, calls = _install_mock_b12x_hexint(monkeypatch)
    monkeypatch.setattr("hyperflare_recipes.components.weights.persistent_empty", torch.empty)

    qlayers = {
        "layer.in_proj_b": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 10067},
        "layer.in_proj_a": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 10067},
    }
    w_b = torch.arange(32 * 256, dtype=torch.int64).remainder(127).to(torch.int8).view(32, 256)
    s_b = torch.arange(32 * 2, dtype=torch.float16).view(32, 2)
    w_a = (torch.arange(32 * 256, dtype=torch.int64) + 17).remainder(127).to(torch.int8).view(32, 256)
    s_a = (torch.arange(32 * 2, dtype=torch.float16) + 5.0).view(32, 2)
    sources = {
        "layer.in_proj_b.weight": w_b,
        "layer.in_proj_b.weight_scale": s_b,
        "layer.in_proj_a.weight": w_a,
        "layer.in_proj_a.weight_scale": s_a,
    }
    loader = _make_mock_loader(DirectWeightLoader, sources, qlayers)

    # TP4 rank 1 slice (8:16) of b + (8:16) of a => 8 + 8 = 16 concatenated rows (valid!)
    fused_tp4 = loader.load_linear_group(("layer.in_proj_b", "layer.in_proj_a"), row_ranges=((8, 16), (8, 16)))
    assert isinstance(fused_tp4, HexInt8Weight)
    assert (fused_tp4.in_features, fused_tp4.out_features) == (256, 16)
    assert torch.equal(calls["prepare_hx8_linear_weight"][-1]["w"][:8], w_b[8:16])
    assert torch.equal(calls["prepare_hx8_linear_weight"][-1]["w"][8:], w_a[8:16])
    assert torch.equal(calls["prepare_hx8_linear_weight"][-1]["s"][:8], s_b[8:16])
    assert torch.equal(calls["prepare_hx8_linear_weight"][-1]["s"][8:], s_a[8:16])

    # Unaligned concatenated total (8 + 4 = 12 rows) fails closed
    with pytest.raises(ValueError, match="16-aligned concatenated rows"):
        loader.load_linear_group(("layer.in_proj_b", "layer.in_proj_a"), row_ranges=((0, 8), (0, 4)))


def test_gdn_in_proj_qkvzba_fusion_hx6_only_and_bit_exact_ab_mapping(monkeypatch):
    """P1-3: HX6/HX8 checkpoints fuse L0..2 BF16 and L4..38 HX8 GDN inputs into in_proj_qkvzba
    with bit-exact [qkv, z, b, a] parity against split projections, while MXFP8 stays split."""
    from b12x.quantization.hexint import hx8_linear_reference, pack_rht_signs_u32
    from hyperflare_recipes.components.gated_delta import GDNScratch
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch

    # Mini GDN geometry (TP2: local_k=2, local_v=4 -> k_dim=256, v_dim=512, conv=1024, qkvz=1536, ba=8;
    # use value_heads=32 on TP2 so local_v=16 -> ba=32, 16-aligned!)
    mini_g = SimpleNamespace(
        hidden_size=256,
        residual_width=256 * 4,
        hc_lowrank=64,
        vocab_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        moe_intermediate_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        linear_num_key_heads=4,
        linear_num_value_heads=32,
        gdn_k_dim=4 * 128,
        gdn_v_dim=32 * 128,
    )
    shard = TensorParallelShard(1, 2)  # TP2 rank 1
    local_k = mini_g.linear_num_key_heads // 2  # 2
    local_v = mini_g.linear_num_value_heads // 2  # 16
    conv_dim = (2 * local_k + local_v) * 128  # 2560
    v_dim = local_v * 128  # 2048
    qkvz_dim = conv_dim + v_dim  # 4608
    ba_dim = 2 * local_v  # 32

    torch.manual_seed(42)
    x = torch.randn((4, mini_g.hidden_size), dtype=torch.bfloat16)

    # --- 1) L0 BF16 GDN on an HX6/HX8 checkpoint ---
    l0 = f"{TEXT_PREFIX}.layers.0.linear_attn"
    l4 = f"{TEXT_PREFIX}.layers.4.linear_attn"
    seed_l4 = 10067
    qkv_bf16 = torch.randn((2 * mini_g.gdn_k_dim + mini_g.gdn_v_dim, mini_g.hidden_size), dtype=torch.bfloat16)
    z_bf16 = torch.randn((mini_g.gdn_v_dim, mini_g.hidden_size), dtype=torch.bfloat16)
    # Distinct signs/magnitudes for b vs a so any swap fails immediately!
    b_bf16 = torch.full((mini_g.linear_num_value_heads, mini_g.hidden_size), 0.25, dtype=torch.bfloat16)
    a_bf16 = torch.full((mini_g.linear_num_value_heads, mini_g.hidden_size), -0.5, dtype=torch.bfloat16)
    out_bf16 = torch.randn((mini_g.hidden_size, mini_g.gdn_v_dim), dtype=torch.bfloat16)

    # --- 2) L4 HEXINT8 GDN on an HX6/HX8 checkpoint ---
    qkv_i8 = torch.randint(-60, 60, (2 * mini_g.gdn_k_dim + mini_g.gdn_v_dim, mini_g.hidden_size), dtype=torch.int8)
    qkv_s = torch.full((qkv_i8.shape[0], mini_g.hidden_size // 128), 0.02, dtype=torch.float16)
    z_i8 = torch.randint(-60, 60, (mini_g.gdn_v_dim, mini_g.hidden_size), dtype=torch.int8)
    z_s = torch.full((z_i8.shape[0], mini_g.hidden_size // 128), 0.03, dtype=torch.float16)
    b_i8 = torch.full((mini_g.linear_num_value_heads, mini_g.hidden_size), 12, dtype=torch.int8)
    b_s = torch.full((mini_g.linear_num_value_heads, mini_g.hidden_size // 128), 0.05, dtype=torch.float16)
    a_i8 = torch.full((mini_g.linear_num_value_heads, mini_g.hidden_size), -24, dtype=torch.int8)
    a_s = torch.full((mini_g.linear_num_value_heads, mini_g.hidden_size // 128), 0.04, dtype=torch.float16)
    out_i8 = torch.randint(-60, 60, (mini_g.hidden_size, mini_g.gdn_v_dim), dtype=torch.int8)
    out_s = torch.full((mini_g.hidden_size, mini_g.gdn_v_dim // 128), 0.02, dtype=torch.float16)

    hx_qlayers = {
        f"{TEXT_PREFIX}.layers.0.mlp.experts": {
            "quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128,
            "rht_seed_gu": 10001, "rht_seed_dn": 10002,
        },
        f"{l4}.in_proj_qkv": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": seed_l4},
        f"{l4}.in_proj_z": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": seed_l4},
        f"{l4}.in_proj_b": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": seed_l4},
        f"{l4}.in_proj_a": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": seed_l4},
        f"{l4}.out_proj": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 10068},
    }
    sources = {
        f"{l0}.in_proj_qkv.weight": qkv_bf16,
        f"{l0}.in_proj_z.weight": z_bf16,
        f"{l0}.in_proj_b.weight": b_bf16,
        f"{l0}.in_proj_a.weight": a_bf16,
        f"{l0}.out_proj.weight": out_bf16,
        f"{l4}.in_proj_qkv.weight": qkv_i8,
        f"{l4}.in_proj_qkv.weight_scale": qkv_s,
        f"{l4}.in_proj_z.weight": z_i8,
        f"{l4}.in_proj_z.weight_scale": z_s,
        f"{l4}.in_proj_b.weight": b_i8,
        f"{l4}.in_proj_b.weight_scale": b_s,
        f"{l4}.in_proj_a.weight": a_i8,
        f"{l4}.in_proj_a.weight_scale": a_s,
        f"{l4}.out_proj.weight": out_i8,
        f"{l4}.out_proj.weight_scale": out_s,
    }

    captured_hx8 = {}

    def fake_prepare_hx8(w_i8, s_f16, sign_bits, *, allocate=None):
        captured_hx8[w_i8.shape[0]] = (w_i8.clone(), s_f16.clone(), sign_bits.clone())
        n, k = w_i8.shape
        return (
            torch.zeros((n // 16, k // 128, 4, 4, 32), dtype=torch.uint32),
            torch.zeros((n // 16, k // 128, 16), dtype=torch.float16),
            sign_bits,
        )

    monkeypatch.setattr("hyperflare_recipes.components.weights.persistent_empty", torch.empty)
    monkeypatch.setattr("b12x.quantization.hexint.prepare_hx8_linear_weight", fake_prepare_hx8)

    hx_loader = _make_mock_loader(QwenWeightLoader, sources, hx_qlayers, shard=shard, geometry=mini_g)
    l0_loaded = hx_loader.load_gdn_projections(l0)
    assert set(l0_loaded) == {"in_proj_qkvzba", "out_proj"}
    assert isinstance(l0_loaded["in_proj_qkvzba"], torch.Tensor)
    assert l0_loaded["in_proj_qkvzba"].shape == (qkvz_dim + ba_dim, mini_g.hidden_size)

    # Compare fused L0 BF16 against split BF16 loader (non-hexint checkpoint -> split!)
    split_loader = _make_mock_loader(QwenWeightLoader, sources, {}, shard=shard, geometry=mini_g)
    l0_split = split_loader.load_gdn_projections(l0)
    assert set(l0_split) == {"in_proj_qkvz", "in_proj_ba", "out_proj"}

    packed_l0 = torch.matmul(x, l0_loaded["in_proj_qkvzba"].T)
    qkvz_f, ba_f = packed_l0.split((qkvz_dim, ba_dim), dim=-1)
    qkv_f, z_f = qkvz_f.split((conv_dim, v_dim), dim=-1)
    b_f, a_f = ba_f.chunk(2, dim=-1)

    qkvz_s = torch.matmul(x, l0_split["in_proj_qkvz"].T)
    ba_s = torch.matmul(x, l0_split["in_proj_ba"].T)
    qkv_s_out, z_s_out = qkvz_s.split((conv_dim, v_dim), dim=-1)
    b_s_out, a_s_out = ba_s.chunk(2, dim=-1)
    assert torch.equal(qkv_f, qkv_s_out)
    assert torch.equal(z_f, z_s_out)
    assert torch.equal(b_f, b_s_out)
    assert torch.equal(a_f, a_s_out)
    assert not torch.equal(b_f, a_f)  # confirms b != a so swap would fail

    # Verify L4 HEXINT8 fused in_proj_qkvzba matches split hx8_linear_reference bit-for-bit!
    l4_loaded = hx_loader.load_gdn_projections(l4)
    assert set(l4_loaded) == {"in_proj_qkvzba", "out_proj"}
    assert isinstance(l4_loaded["in_proj_qkvzba"], HexInt8Weight)
    assert l4_loaded["in_proj_qkvzba"].out_features == qkvz_dim + ba_dim
    w_fused, s_fused, signs_fused = captured_hx8[qkvz_dim + ba_dim]
    y_fused = hx8_linear_reference(x, w_fused, s_fused, signs_fused)
    y_qkvz_f, y_ba_f = y_fused.split((qkvz_dim, ba_dim), dim=-1)
    y_qkv_f, y_z_f = y_qkvz_f.split((conv_dim, v_dim), dim=-1)
    y_b_f, y_a_f = y_ba_f.chunk(2, dim=-1)

    # Split reference using the exact same TP2 rank-1 slices
    qkv_parts = shard.fused_partitions((mini_g.gdn_k_dim, mini_g.gdn_k_dim, mini_g.gdn_v_dim))
    v_part = shard.partition(mini_g.gdn_v_dim)
    h_part = shard.partition(mini_g.linear_num_value_heads)
    w_qkvz_ref = torch.cat([qkv_i8[r0:r1] for r0, r1 in qkv_parts] + [z_i8[v_part[0]:v_part[1]]], dim=0)
    s_qkvz_ref = torch.cat([qkv_s[r0:r1] for r0, r1 in qkv_parts] + [z_s[v_part[0]:v_part[1]]], dim=0)
    w_ba_ref = torch.cat([b_i8[h_part[0]:h_part[1]], a_i8[h_part[0]:h_part[1]]], dim=0)
    s_ba_ref = torch.cat([b_s[h_part[0]:h_part[1]], a_s[h_part[0]:h_part[1]]], dim=0)
    signs_ref = pack_rht_signs_u32(seed_l4, mini_g.hidden_size, device="cpu")
    y_qkvz_ref = hx8_linear_reference(x, w_qkvz_ref, s_qkvz_ref, signs_ref)
    y_ba_ref = hx8_linear_reference(x, w_ba_ref, s_ba_ref, signs_ref)
    y_qkv_r, y_z_r = y_qkvz_ref.split((conv_dim, v_dim), dim=-1)
    y_b_r, y_a_r = y_ba_ref.chunk(2, dim=-1)
    assert torch.equal(y_qkv_f, y_qkv_r)
    assert torch.equal(y_z_f, y_z_r)
    assert torch.equal(y_b_f, y_b_r)
    assert torch.equal(y_a_f, y_a_r)
    assert not torch.equal(y_b_f, y_a_f)

    # Verify GDNScratch(pack_ba=True) + DecoderScratch(pack_gdn_ba=True) satisfy PreparedGDN adjacency invariant
    # AND confirm scratch.a receives second half (in_proj_a) while scratch.b receives first half (in_proj_b)!
    dec_scratch = DecoderScratch.allocate(
        8, "cpu", sample_rows=2, world_size=2, geometry=QWEN4_35B_GEOMETRY, pack_gdn_ba=True
    )
    for gdn_s in (dec_scratch.gdn, dec_scratch.rows(4, 1).gdn, dec_scratch.rows(1, 1).gdn):
        width = gdn_s.projected_qkvz.shape[1] + gdn_s.projected_ba.shape[1]
        row_stride = gdn_s.projected_qkvz.stride(0)
        assert row_stride >= width and row_stride % 32 == 0
        assert gdn_s.projected_ba.stride(0) == row_stride
        assert gdn_s.projected_ba.data_ptr() == gdn_s.projected_qkvz.data_ptr() + 2 * gdn_s.projected_qkvz.shape[1]
        packed_view = gdn_s.projected_qkvz.as_strided((gdn_s.projected_qkvz.shape[0], row_stride), (row_stride, 1))
        assert packed_view.is_contiguous()
        qkvz_w = gdn_s.projected_qkvz.shape[1]
        lv = gdn_s.projected_ba.shape[1] // 2
        packed_view[:, qkvz_w : qkvz_w + lv].fill_(3.0)
        packed_view[:, qkvz_w + lv : qkvz_w + 2 * lv].fill_(-7.0)
        assert torch.all(gdn_s.b == 3.0)
        assert torch.all(gdn_s.a == -7.0)

    # Verify default DecoderScratch(pack_ba=False) stays separate for MXFP8
    default_scratch = DecoderScratch.allocate(4, "cpu", sample_rows=2, world_size=2, geometry=QWEN4_35B_GEOMETRY)
    assert default_scratch.gdn.projected_qkvz.is_contiguous()
    assert default_scratch.gdn.projected_ba.is_contiguous()


def test_hx6_fail_closed_tiered_moe_offload_and_sm89_classic_mtp(tmp_path):
    """P2-2: Reject --tiered-moe-offload and SM89 classic MTP cleanly for HX6/HX8 checkpoints."""
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, SpeculationParameters
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.qwen38.moe import QwenMoeWeights
    from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Checkpoint, Qwen38Parameters

    cfg = _hx6_hx8_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    mxfp8_ckpt = replace(
        QWEN4_35B_RECIPE.checkpoints[0],
        alias="qwen4-35b-a3b-mxfp8",
        repository="eidonix/Qwen4-35B-A3B-MXFP8",
        revision="f1feaf4809b74ff9cb0e1db87f6946a115f4b3d5",
        stored_bytes=60_740_793_778,
        device_bytes=40_260_335_026,
        draft_bytes=1_717_249_536,
        expansion_bytes=0,
    )
    hx6_repl = inspect_replacement(tmp_path, replace(mxfp8_ckpt, stored_bytes=52_155_313_362))
    assert isinstance(hx6_repl, Qwen38Checkpoint)
    assert hx6_repl.is_hexint is True

    sm89_gpus = (SimpleNamespace(capability=(8, 9)), SimpleNamespace(capability=(8, 9)))
    sm120_gpus = (SimpleNamespace(capability=(12, 0)),)

    # 1) Reject --tiered-moe-offload on HX6/HX8 at parameter validation time (both SM89 and SM120!)
    params_offload = Qwen38Parameters(
        speculation=None,
        tiered_moe_offload=TieredMoeOffloadParameters(
            enabled=True, offloaded_expert_bytes=18_119_393_280,
        ),
    )
    ctx_sm89 = ParameterContext(
        recipe=QWEN4_35B_RECIPE, checkpoint=hx6_repl, world_size=2, gpus=sm89_gpus,
    )
    ctx_sm120 = ParameterContext(
        recipe=QWEN4_35B_RECIPE, checkpoint=hx6_repl, world_size=1, gpus=sm120_gpus,
    )
    with pytest.raises(UsageError, match="--tiered-moe-offload"):
        params_offload.validate(ctx_sm89)
    with pytest.raises(UsageError, match="--tiered-moe-offload is not supported for HEXINT6/HEXINT8"):
        params_offload.validate(ctx_sm120)

    # 2) Reject classic MTP on SM89 for HX6/HX8 with clear guidance
    params_mtp = Qwen38Parameters(
        speculation=SpeculationParameters(
            draft_tokens=5, max_draft_tokens=7, token_capacity=128,
            method="mtp", supported_methods=("mtp", "dflash2"),
        ),
    )
    with pytest.raises(UsageError, match="--speculative-method dflash2 or --no-mtp"):
        params_mtp.validate(ctx_sm89)

    # Allowed: DFlash2 on SM89 HX6, plain (--no-mtp) on SM89 HX6, and classic MTP on SM120 / MXFP8
    params_dflash2 = Qwen38Parameters(
        speculation=SpeculationParameters(
            draft_tokens=7, max_draft_tokens=7, token_capacity=128,
            method="dflash2", supported_methods=("mtp", "dflash2"),
        ),
    )
    params_dflash2.validate(ctx_sm89)
    Qwen38Parameters(speculation=None).validate(ctx_sm89)
    params_mtp.validate(ParameterContext(
        recipe=QWEN4_35B_RECIPE, checkpoint=hx6_repl, world_size=1, gpus=sm120_gpus,
    ))
    params_mtp.validate(ParameterContext(
        recipe=QWEN4_35B_RECIPE, checkpoint=mxfp8_ckpt, world_size=2, gpus=sm89_gpus,
    ))

    # 3) Defense-in-depth: QwenMoeWeights.load rejects tiered_packer for HEXINT6 experts
    hx6_qlayers = {
        f"{TEXT_PREFIX}.layers.0.mlp.experts": {
            "quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128,
            "rht_seed_gu": 10001, "rht_seed_dn": 10002,
        }
    }
    mock_loader = _make_mock_loader(QwenWeightLoader, {}, hx6_qlayers, geometry=QWEN4_35B_GEOMETRY)
    with pytest.raises(ValueError, match="--tiered-moe-offload is not supported for HEXINT6"):
        QwenMoeWeights.load(mock_loader, 0, tiered_packer=object())


# ---------------------------------------------------------------------------
# 6. Single-Spark SM121 (GB10, 48 SMs, 128 GB UMA) + TP=1 Integration Tests
# ---------------------------------------------------------------------------


def _fake_detected_device(capability: tuple[int, int], sm_count: int, ordinal: int = 0):
    return SimpleNamespace(
        ordinal=ordinal,
        identity=SimpleNamespace(
            compute_capability=capability,
            multi_processor_count=sm_count,
            name=f"mock-sm{capability[0]}{capability[1]}",
        ),
    )


def test_hexint_multiarch_capability_tactics_and_sm121_workspace_sizing(monkeypatch):
    """SM89/SM120/SM121 capability detection, arch-specific tactics, and GB10 48-SM workspace sizing."""
    from b12x.quantization import hexint as real_hexint_mod
    from hyperflare_recipes.components.hexint import (
        HEXINT6_MOE_COMPONENT,
        HEXINT8_LINEAR_COMPONENT,
        HX6_MOE_CONTRACT,
        HX8_LINEAR_CONTRACT,
        HexInt6MoeQuery,
        HexInt8LinearQuery,
        _HexInt6MoeState,
        _HexInt8LinearState,
        compile_hexint,
        compile_sm89_hexint,
        hexint_arch_tag,
        hexint_tactics_for_device,
        plan_hx6_moe,
        plan_hx8_linear,
    )
    from hyperflare_recipes.components.native_operator import NativeConfig
    from ignition.preparation import forward_metadata

    assert HEXINT8_LINEAR_COMPONENT == HX8_LINEAR_COMPONENT
    assert HEXINT6_MOE_COMPONENT == HX6_MOE_COMPONENT
    assert compile_sm89_hexint is compile_hexint

    dev_sm89 = _fake_detected_device((8, 9), 114)
    dev_sm120 = _fake_detected_device((12, 0), 188)
    dev_sm121 = _fake_detected_device((12, 1), 48)
    dev_sm103 = _fake_detected_device((10, 3), 148)
    dev_sm87 = _fake_detected_device((8, 7), 16)

    assert hexint_arch_tag(None) == "sm89"
    assert hexint_arch_tag(torch.device("cpu")) == "sm89"
    assert hexint_arch_tag(dev_sm89) == "sm89"
    assert hexint_arch_tag(dev_sm120) == "sm120"
    assert hexint_arch_tag(dev_sm121) == "sm121"
    assert hexint_tactics_for_device(dev_sm89) == ("sm89_cubin",)
    assert hexint_tactics_for_device(dev_sm120) == ("sm120_cubin",)
    assert hexint_tactics_for_device(dev_sm121) == ("sm121_cubin",)

    for bad_dev in (dev_sm103, dev_sm87):
        with pytest.raises(ValueError, match="SM89, SM120, or SM121"):
            hexint_arch_tag(bad_dev)

    # Contracts choose arch-specific cubin tactics and fail closed on mismatched/unsupported arch.
    q_hx8 = HexInt8LinearQuery(max_tokens=16, in_features=2048, out_features=12352)
    q_hx6 = HexInt6MoeQuery(max_tokens=16, num_experts=256, hidden_size=2048, intermediate_size=512, top_k=8)
    for contract, query in ((HX8_LINEAR_CONTRACT, q_hx8), (HX6_MOE_CONTRACT, q_hx6)):
        assert contract.default_config(query, dev_sm89) == NativeConfig("sm89_cubin")
        assert contract.default_config(query, dev_sm120) == NativeConfig("sm120_cubin")
        assert contract.default_config(query, dev_sm121) == NativeConfig("sm121_cubin")
        assert contract.parameters(query, dev_sm121) == {"tactic": ("sm121_cubin",)}
        contract.validate_query(query, dev_sm121)
        contract.validate_config(query, NativeConfig("sm121_cubin"), dev_sm121)
        with pytest.raises(ValueError, match="not a legal"):
            contract.validate_config(query, NativeConfig("sm89_cubin"), dev_sm121)
        with pytest.raises(ValueError, match="SM89, SM120, or SM121"):
            contract.validate_query(query, dev_sm103)

    # Real b12x workspace sizing receives `device=detected` and respects capability + SM count:
    # - At M=16, K=2048, N=12352 (in_proj_qkvzba), GB10 uses W8A16 FP16 decode activations (larger input
    #   buffer than SM89 W8A8), so assert exact per-device equality.
    # - At split-K shapes (HX8 o_proj/out_proj M=16 K=4096 N=2048 and HX6 routed MoE T=1/16 H=2048 I=512),
    #   GB10's 48 SMs allocates strictly smaller split-K scratch than SM89's 114 SMs.
    real_hx8_ws = real_hexint_mod.hx8_linear_workspace_bytes
    real_hx6_ws = real_hexint_mod.hx6_moe_workspace_bytes
    plan8 = plan_hx8_linear(16, 2048, 12352, torch.device("cpu"))
    plan8_splitk = plan_hx8_linear(16, 4096, 2048, torch.device("cpu"))
    plan6 = plan_hx6_moe(16, 256, 2048, 512, 8, torch.device("cpu"))
    plan6_t1 = plan_hx6_moe(1, 256, 2048, 512, 8, torch.device("cpu"))
    mem8_sm121 = plan8._memory_requirements(NativeConfig("sm121_cubin"), dev_sm121)
    mem8_sm89 = plan8._memory_requirements(NativeConfig("sm89_cubin"), dev_sm89)
    assert mem8_sm121.scratch_nbytes == real_hx8_ws(16, 2048, 12352, device=dev_sm121)
    assert mem8_sm89.scratch_nbytes == real_hx8_ws(16, 2048, 12352, device=dev_sm89)
    assert mem8_sm121.scratch_nbytes > 0 and mem8_sm89.scratch_nbytes > 0

    mem8_sk_sm121 = plan8_splitk._memory_requirements(NativeConfig("sm121_cubin"), dev_sm121)
    mem8_sk_sm89 = plan8_splitk._memory_requirements(NativeConfig("sm89_cubin"), dev_sm89)
    assert mem8_sk_sm121.scratch_nbytes == real_hx8_ws(16, 4096, 2048, device=dev_sm121)
    assert mem8_sk_sm89.scratch_nbytes == real_hx8_ws(16, 4096, 2048, device=dev_sm89)
    assert mem8_sk_sm121.scratch_nbytes < mem8_sk_sm89.scratch_nbytes

    mem6_sm121 = plan6._memory_requirements(NativeConfig("sm121_cubin"), dev_sm121)
    mem6_sm89 = plan6._memory_requirements(NativeConfig("sm89_cubin"), dev_sm89)
    assert mem6_sm121.scratch_nbytes == real_hx6_ws(16, 2048, 512, 256, 8, device=dev_sm121)
    assert mem6_sm89.scratch_nbytes == real_hx6_ws(16, 2048, 512, 256, 8, device=dev_sm89)
    assert mem6_sm121.scratch_nbytes < mem6_sm89.scratch_nbytes

    mem6_t1_sm121 = plan6_t1._memory_requirements(NativeConfig("sm121_cubin"), dev_sm121)
    mem6_t1_sm89 = plan6_t1._memory_requirements(NativeConfig("sm89_cubin"), dev_sm89)
    assert mem6_t1_sm121.scratch_nbytes == real_hx6_ws(1, 2048, 512, 256, 8, device=dev_sm121)
    assert mem6_t1_sm89.scratch_nbytes == real_hx6_ws(1, 2048, 512, 256, 8, device=dev_sm89)
    assert mem6_t1_sm121.scratch_nbytes < mem6_t1_sm89.scratch_nbytes

    # Materialize SM121 states with mocked cubin load (real workspace_bytes preserved) & pickle round-trip.
    seen_prepare: list[object] = []
    seen_load: list[object] = []
    monkeypatch.setattr(
        real_hexint_mod,
        "prepare_sm89_hexint_program",
        lambda dev=None: (seen_prepare.append(dev), SimpleNamespace(name="hexint_sm89", arch="sm_121a", digest="m"))[1],
    )
    monkeypatch.setattr(
        real_hexint_mod,
        "load_sm89_hexint_functions",
        lambda dev: (seen_load.append(dev), {"hx8_linear": object()})[1],
    )
    state8 = _HexInt8LinearState(torch.device("cpu"), q_hx8, detected=dev_sm121)
    state6 = _HexInt6MoeState(torch.device("cpu"), q_hx6, detected=dev_sm121)
    assert state8.arch == "sm121" and state8.implementation == "sm121_hexint8"
    assert state6.arch == "sm121" and state6.implementation == "sm121_hexint6"
    assert state8.workspace_nbytes == mem8_sm121.scratch_nbytes
    assert state6.workspace_nbytes == mem6_sm121.scratch_nbytes
    assert seen_prepare == [dev_sm121, dev_sm121]
    assert seen_load == [torch.device("cpu"), torch.device("cpu")]

    prog = compile_hexint(dev_sm121)
    assert prog.arch == "sm_121a"
    restored8, restored6 = forward_metadata.loads(forward_metadata.dumps((state8, state6)))
    assert restored8.implementation == "sm121_hexint8"
    assert restored6.implementation == "sm121_hexint6"


def test_qwen4_35b_tp1_full_hx6_hx8_shapes_and_alignments(monkeypatch):
    """Verify EVERY Qwen4-35B-A3B HX6/HX8 projection, QSA slice, and routed expert shape at TP=1."""
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch

    _, calls = _install_mock_b12x_hexint(monkeypatch)
    monkeypatch.setattr("hyperflare_recipes.components.weights.persistent_empty", torch.empty)

    g = QWEN4_35B_GEOMETRY
    shard = TensorParallelShard(0, 1)  # TP=1 (Single DGX Spark)
    assert (g.hidden_size, g.moe_intermediate_size, g.shared_expert_intermediate_size) == (2048, 512, 512)

    # 1) Full TP=1 GDN layer 4 (in_proj_qkvzba N=12352, K=2048; out_proj N=2048, K=4096)
    l4_gdn = f"{TEXT_PREFIX}.layers.4.linear_attn"
    l7_qsa = f"{TEXT_PREFIX}.layers.7.self_attn"
    l4_shared = f"{TEXT_PREFIX}.layers.4.mlp.shared_expert"
    l0_exp = f"{TEXT_PREFIX}.layers.0.mlp.experts"
    qlayers = _hx6_hx8_quantized_layers()

    # Exact full TP=1 Qwen4-35B-A3B projection shapes
    sources = {
        f"{l4_gdn}.in_proj_qkv.weight": torch.zeros((8192, 2048), dtype=torch.int8),
        f"{l4_gdn}.in_proj_qkv.weight_scale": torch.ones((8192, 16), dtype=torch.float16),
        f"{l4_gdn}.in_proj_z.weight": torch.zeros((4096, 2048), dtype=torch.int8),
        f"{l4_gdn}.in_proj_z.weight_scale": torch.ones((4096, 16), dtype=torch.float16),
        f"{l4_gdn}.in_proj_b.weight": torch.zeros((32, 2048), dtype=torch.int8),
        f"{l4_gdn}.in_proj_b.weight_scale": torch.ones((32, 16), dtype=torch.float16),
        f"{l4_gdn}.in_proj_a.weight": torch.zeros((32, 2048), dtype=torch.int8),
        f"{l4_gdn}.in_proj_a.weight_scale": torch.ones((32, 16), dtype=torch.float16),
        f"{l4_gdn}.out_proj.weight": torch.zeros((2048, 4096), dtype=torch.int8),
        f"{l4_gdn}.out_proj.weight_scale": torch.ones((2048, 32), dtype=torch.float16),
        f"{l7_qsa}.q_proj.weight": torch.zeros((8192, 2048), dtype=torch.int8),
        f"{l7_qsa}.q_proj.weight_scale": torch.ones((8192, 16), dtype=torch.float16),
        f"{l7_qsa}.k_proj.weight": torch.zeros((512, 2048), dtype=torch.int8),
        f"{l7_qsa}.k_proj.weight_scale": torch.ones((512, 16), dtype=torch.float16),
        f"{l7_qsa}.v_proj.weight": torch.zeros((512, 2048), dtype=torch.int8),
        f"{l7_qsa}.v_proj.weight_scale": torch.ones((512, 16), dtype=torch.float16),
        f"{l7_qsa}.o_proj.weight": torch.zeros((2048, 4096), dtype=torch.int8),
        f"{l7_qsa}.o_proj.weight_scale": torch.ones((2048, 32), dtype=torch.float16),
        f"{l7_qsa}.indexer.index_qk_proj.weight": torch.zeros((640, 2048), dtype=torch.bfloat16),
        f"{l4_shared}.gate_proj.weight": torch.zeros((512, 2048), dtype=torch.int8),
        f"{l4_shared}.gate_proj.weight_scale": torch.ones((512, 16), dtype=torch.float16),
        f"{l4_shared}.up_proj.weight": torch.zeros((512, 2048), dtype=torch.int8),
        f"{l4_shared}.up_proj.weight_scale": torch.ones((512, 16), dtype=torch.float16),
        f"{l4_shared}.down_proj.weight": torch.zeros((2048, 512), dtype=torch.int8),
        f"{l4_shared}.down_proj.weight_scale": torch.ones((2048, 4), dtype=torch.float16),
    }

    loader = _make_mock_loader(QwenWeightLoader, sources, qlayers, shard=shard, geometry=g)

    gdn = loader.load_gdn_projections(l4_gdn)
    assert set(gdn) == {"in_proj_qkvzba", "out_proj"}
    assert isinstance(gdn["in_proj_qkvzba"], HexInt8Weight)
    assert (gdn["in_proj_qkvzba"].in_features, gdn["in_proj_qkvzba"].out_features) == (2048, 12352)
    assert (gdn["out_proj"].in_features, gdn["out_proj"].out_features) == (4096, 2048)
    assert calls["pack_rht_signs_u32"][-1]["full_k"] == 4096
    assert (calls["pack_rht_signs_u32"][-1]["col_start"], calls["pack_rht_signs_u32"][-1]["col_end"]) == (0, 4096)

    qsa = loader.load_qsa_projections(l7_qsa)
    assert isinstance(qsa["qkv_proj"], HexInt8Weight)
    assert (qsa["qkv_proj"].in_features, qsa["qkv_proj"].out_features) == (2048, 9216)
    assert (qsa["o_proj"].in_features, qsa["o_proj"].out_features) == (4096, 2048)
    # Zero-copy QSA kv_only_prefill slice [8192:9216] (1024 % 16 == 0) + indexer [512:640]
    kv_only = _slice_linear_weight_rows(qsa["qkv_proj"], 8192, 9216)
    assert isinstance(kv_only, HexInt8Weight)
    assert (kv_only.in_features, kv_only.out_features) == (2048, 1024)
    idx_k = _slice_linear_weight_rows(qsa["indexer.index_qk_proj"], 512, 640)
    assert isinstance(idx_k, torch.Tensor) and tuple(idx_k.shape) == (128, 2048)

    # Shared expert at TP=1: gate_up (N=1024, K=2048), down (N=2048, K=512)
    sh_up = loader.load_linear_group((f"{l4_shared}.up_proj", f"{l4_shared}.gate_proj"))
    sh_dn = loader.load_linear(f"{l4_shared}.down_proj")
    assert isinstance(sh_up, HexInt8Weight) and (sh_up.in_features, sh_up.out_features) == (2048, 1024)
    assert isinstance(sh_dn, HexInt8Weight) and (sh_dn.in_features, sh_dn.out_features) == (512, 2048)

    # Routed HX6 experts at TP=1 with exact H=2048, I=512 (use E=4 to keep CPU RAM light)
    tp1_exp_g = SimpleNamespace(
        num_hidden_layers=1,
        num_experts=4,
        hidden_size=2048,
        moe_intermediate_size=512,
    )
    exp_sources = {
        f"{l0_exp}.up_proj.weight": torch.zeros((4, 512, 384), dtype=torch.uint32),
        f"{l0_exp}.up_proj.weight_scale": torch.ones((4, 512, 16), dtype=torch.float16),
        f"{l0_exp}.gate_proj.weight": torch.zeros((4, 512, 384), dtype=torch.uint32),
        f"{l0_exp}.gate_proj.weight_scale": torch.ones((4, 512, 16), dtype=torch.float16),
        f"{l0_exp}.down_proj.weight": torch.zeros((4, 2048, 96), dtype=torch.uint32),
        f"{l0_exp}.down_proj.weight_scale": torch.ones((4, 2048, 4), dtype=torch.float16),
    }
    exp_loader = _make_mock_loader(
        QwenWeightLoader, exp_sources, qlayers, shard=shard, force_moe_decode_a16=False, geometry=tp1_exp_g
    )
    experts = exp_loader.load_experts(0)
    assert isinstance(experts, HexInt6Experts)
    assert (experts.num_experts, experts.hidden_size, experts.intermediate_size) == (4, 2048, 512)
    assert tuple(experts.sign_gu.shape) == (64,)
    assert tuple(experts.sign_dn.shape) == (16,)
    gu_call, dn_call = calls["pack_rht_signs_u32"][-2:]
    assert (gu_call["full_k"], gu_call["col_start"], gu_call["col_end"]) == (2048, 0, 2048)
    assert (dn_call["full_k"], dn_call["col_start"], dn_call["col_end"]) == (512, 0, 512)

    # DecoderScratch at TP=1 with pack_ba=True gives exact contiguous 12352 width
    dec_scratch = DecoderScratch.allocate(8, "cpu", sample_rows=2, world_size=1, geometry=g, pack_gdn_ba=True)
    assert dec_scratch.gdn.projected_qkvz.shape == (8, 12288)
    assert dec_scratch.gdn.projected_ba.shape == (8, 64)
    assert dec_scratch.gdn.projected_qkvz.stride(0) == 12352
    assert dec_scratch.gdn.projected_ba.stride(0) == 12352


def test_single_spark_sm121_uma_tp1_planning_vision_looped_warmind_dflash2_and_guards(tmp_path, monkeypatch):
    """End-to-end Single-Spark SM121 128 GB UMA TP=1 planning (Vision ON + Loop4-HC + WARMIND + DFlash2)."""
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, SpeculationParameters, VisionParameters
    from ignition.planning import Gpu, plan as ignition_plan
    from hyperflare_recipes.parameters import DraftQuantizationParameters, OnlineMXFP8Parameters
    from hyperflare_recipes.recipes.qwen38.recipe import (
        LoopParameters,
        Qwen38Checkpoint,
        Qwen38Parameters,
        _build_b12x_environment,
    )

    cfg = _hx6_hx8_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    steering_file = tmp_path / "warmind_steering.safetensors"
    steering_file.write_bytes(b"\x00" * 64)
    loop_file = tmp_path / "loop4hc_v3.safetensors"
    loop_file.write_bytes(b"\x00" * 64)

    base_ckpt = next(c for c in QWEN4_35B_RECIPE.checkpoints if c.alias == "qwen4-35b-a3b")
    mxfp8_ckpt = replace(
        base_ckpt,
        alias="qwen4-35b-a3b-mxfp8",
        stored_bytes=60_765_000_000,
        device_bytes=60_765_000_000 - QWEN4_35B_GEOMETRY.ple_fp8_bytes,
        expansion_bytes=0,
        scale_compressed_device_bytes={},
    )
    hx6_stored = 52_155_756_028
    hx6_repl = inspect_replacement(tmp_path, replace(mxfp8_ckpt, repository="local/hx6", revision="local", stored_bytes=hx6_stored))
    assert isinstance(hx6_repl, Qwen38Checkpoint)
    assert hx6_repl.is_hexint is True
    assert hx6_repl.expansion_bytes == 0

    # Simulated Single DGX Spark (GB10 SM121, 128 GB UMA -> ~115 GiB MemAvailable)
    spark_gpu = Gpu(
        index=0,
        name="NVIDIA GB10",
        uuid="GPU-MOCK-SM121",
        total_bytes=120 * (1 << 30),
        free_bytes=115 * (1 << 30),
        capability=(12, 1),
        integrated=True,
    )

    params_unified = Qwen38Parameters(
        max_concurrency=16,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            method="dflash2",
            supported_methods=("mtp", "dflash2"),
        ),
        vision=VisionParameters(language_model_only=False),
        loop=LoopParameters(sidecar=str(loop_file), depths="1,3", loop_cd=True, loop_cd_variants=False),
        steering_sidecar=str(steering_file),
    )

    hx6_plan = ignition_plan(
        QWEN4_35B_RECIPE,
        hx6_repl,
        (spark_gpu,),
        parameters=params_unified,
        reserve_bytes=4 * (1 << 30),
    )
    mxfp8_plan = ignition_plan(
        QWEN4_35B_RECIPE,
        mxfp8_ckpt,
        (spark_gpu,),
        parameters=params_unified,
        reserve_bytes=4 * (1 << 30),
    )
    assert hx6_plan.fits and mxfp8_plan.fits
    assert hx6_plan.world_size == 1
    assert hx6_plan.language_model_only is False
    assert hx6_plan.max_images == QWEN4_35B_RECIPE.max_images
    assert hx6_plan.costs.state_row_bytes == 74_087_168 + 2 * 27_430_912 == 128_948_992
    assert hx6_plan.costs.page_bytes == 18 * 69_632 == 1_253_376
    saved_gib = (mxfp8_plan.weights_bytes - hx6_plan.weights_bytes) / (1 << 30)
    assert 7.9 < saved_gib < 8.1
    assert hx6_plan.pages > mxfp8_plan.pages
    assert (hx6_plan.pages - mxfp8_plan.pages) * 64 > 400_000

    # Online MXFP8 draft body + NVFP4 draft head also validates cleanly on SM121 with DFlash2!
    params_fast_draft = replace(
        params_unified,
        online_mxfp8=OnlineMXFP8Parameters(enabled=True),
        draft_quantization=DraftQuantizationParameters(
            draft_head_quantization="nvfp4", draft_head_choices=("mxfp8", "nvfp4")
        ),
    )
    params_fast_draft.validate(
        ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=hx6_repl, world_size=1, gpus=(spark_gpu,))
    )

    # Fail closed on --force-moe-decode-a16 for HX6/HX8 even on SM121!
    params_a16 = replace(params_unified, force_moe_decode_a16=True)
    with pytest.raises(UsageError, match="--force-moe-decode-a16 is not supported for HEXINT6/HEXINT8"):
        params_a16.validate(
            ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=hx6_repl, world_size=1, gpus=(spark_gpu,))
        )

    # Fail closed on unsupported GPU capability (e.g., SM103 / SM87) for HX6/HX8!
    for bad_cap in ((10, 3), (8, 7)):
        bad_gpu = Gpu(
            index=0,
            name="unsupported",
            uuid="GPU-MOCK-BAD",
            total_bytes=120 * (1 << 30),
            free_bytes=115 * (1 << 30),
            capability=bad_cap,
            integrated=False,
        )
        with pytest.raises(UsageError, match="SM89, SM120, or SM121"):
            params_unified.validate(
                ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=hx6_repl, world_size=1, gpus=(bad_gpu,))
            )

    # Verify _build_b12x_environment forwards B12X_HX6_*/B12X_HX8_*/B12X_SM89_CUBIN_CACHE but NEVER B12X_COMPILE_CACHE_DIR.
    monkeypatch.setenv("B12X_HX6_MOE_PREFILL_THRESHOLD", "64")
    monkeypatch.setenv("B12X_HX8_TEST_FLAG", "1")
    monkeypatch.setenv("B12X_SM89_CUBIN_CACHE", "/tmp/cubins")
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", "/tmp/forbidden")
    env = _build_b12x_environment()
    assert env["B12X_HX6_MOE_PREFILL_THRESHOLD"] == "64"
    assert env["B12X_HX8_TEST_FLAG"] == "1"
    assert env["B12X_SM89_CUBIN_CACHE"] == "/tmp/cubins"
    assert "B12X_COMPILE_CACHE_DIR" not in env




