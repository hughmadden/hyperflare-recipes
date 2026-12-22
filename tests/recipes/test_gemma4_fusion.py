# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for Gemma 4 fused qkv/gate_up loading, execution, and HX provenance."""

from dataclasses import dataclass, replace
import itertools
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.hexint import HexInt6Weight, HexInt8Weight
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.gemma4 import attention as attention_module
from hyperflare_recipes.recipes.gemma4 import decoder as decoder_module
from hyperflare_recipes.recipes.gemma4.attention import PreparedAttention
from hyperflare_recipes.recipes.gemma4.config import ModelConfig
from hyperflare_recipes.recipes.gemma4.decoder import PreparedLayer
from hyperflare_recipes.recipes.gemma4.weights import Gemma4WeightLoader, _linear_shape
from ignition.preparation import provenance
from ignition.preparation.rebuild_manifest import (
    declare_weights,
    weight_payload_declaration,
    weight_payload_request,
)


_HIDDEN = 128
_INTERMEDIATE = 512
_VOCAB = 256
_HEADS = 8
_KV_HEADS = 4
_GLOBAL_KV_HEADS = 2
_LAYER_TYPES = ["sliding_attention", "full_attention"]
_DEFAULT_HX_SEED_OFFSETS = {
    "self_attn.q_proj": 1,
    "self_attn.k_proj": 1,
    "self_attn.v_proj": 1,
    "self_attn.o_proj": 2,
    "mlp.gate_proj": 3,
    "mlp.up_proj": 3,
    "mlp.down_proj": 4,
}


class _CopySession:
    def __call__(self, destination, source):
        destination.copy_(source)
        return True

    def flush(self):
        pass


def _raw_config(quantization=None):
    raw = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": True,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": _HIDDEN,
            "intermediate_size": _INTERMEDIATE,
            "vocab_size": _VOCAB,
            "num_hidden_layers": 2,
            "num_attention_heads": _HEADS,
            "num_key_value_heads": _KV_HEADS,
            "num_global_key_value_heads": _GLOBAL_KV_HEADS,
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": False,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "sliding_window": 128,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": list(_LAYER_TYPES),
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1_000_000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
            },
        },
    }
    if quantization is not None:
        raw["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": quantization,
        }
    return raw


def _model_config(quantization=None):
    return ModelConfig.from_dict(_raw_config(quantization))


def _projection_specs(config, layer):
    dim = config.layer_head_dim(layer)
    q_rows = config.heads * dim
    kv_rows = config.layer_kv_heads(layer) * dim
    has_v = config.layer_has_v_proj(layer)
    inter = config.layer_intermediate_size(layer)
    specs = [
        ("self_attn.q_proj", q_rows, _HIDDEN),
        ("self_attn.k_proj", kv_rows, _HIDDEN),
        ("self_attn.o_proj", _HIDDEN, q_rows),
        ("mlp.gate_proj", inter, _HIDDEN),
        ("mlp.up_proj", inter, _HIDDEN),
        ("mlp.down_proj", _HIDDEN, inter),
    ]
    if has_v:
        specs.insert(2, ("self_attn.v_proj", kv_rows, _HIDDEN))
    return specs


def _make_sources(config, format_by_projection, *, seed_offsets=None, seed=0):
    """Build a full (unsharded) synthetic checkpoint and its quantization map."""
    gen = torch.Generator().manual_seed(seed)
    sources, quantization = {}, {}
    seed_offsets = _DEFAULT_HX_SEED_OFFSETS | (seed_offsets or {})
    for layer in range(config.num_layers):
        prefix = f"model.language_model.layers.{layer}"
        dim = config.layer_head_dim(layer)
        for name, shape in (
            (f"{prefix}.input_layernorm.weight", (_HIDDEN,)),
            (f"{prefix}.post_attention_layernorm.weight", (_HIDDEN,)),
            (f"{prefix}.pre_feedforward_layernorm.weight", (_HIDDEN,)),
            (f"{prefix}.post_feedforward_layernorm.weight", (_HIDDEN,)),
            (f"{prefix}.layer_scalar", (1,)),
            (f"{prefix}.self_attn.q_norm.weight", (dim,)),
            (f"{prefix}.self_attn.k_norm.weight", (dim,)),
        ):
            sources[name] = torch.ones(shape, dtype=torch.bfloat16)
        for projection, rows, columns in _projection_specs(config, layer):
            name = f"{prefix}.{projection}"
            fmt = format_by_projection.get(
                (layer, projection),
                format_by_projection.get(projection, format_by_projection.get("*", "bfloat16")),
            )
            if fmt == "bfloat16":
                sources[f"{name}.weight"] = torch.randn(
                    rows, columns, generator=gen, dtype=torch.float32
                ).to(torch.bfloat16)
            elif fmt == "mxfp8":
                sources[f"{name}.weight"] = (
                    torch.randn(rows, columns, generator=gen, dtype=torch.float32) * 0.5
                ).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
                sources[f"{name}.weight_scale"] = torch.full(
                    (rows, columns // 32), 127, dtype=torch.uint8
                )
                quantization[name] = {"quant_algo": "MXFP8", "group_size": 32}
            elif fmt in ("hx8", "hx6"):
                rht_seed = 10_000 + layer * 16 + seed_offsets[projection]
                if fmt == "hx8":
                    sources[f"{name}.weight"] = torch.randint(
                        -8, 8, (rows, columns), generator=gen, dtype=torch.int8
                    )
                    quantization[name] = {
                        "quant_algo": "HEXINT8",
                        "group_size": 128,
                        "rht_block_size": 128,
                        "rht_seed": rht_seed,
                    }
                else:
                    sources[f"{name}.weight"] = torch.randint(
                        0, 1 << 20, (rows, (columns // 16) * 3), generator=gen, dtype=torch.int64
                    ).to(torch.uint32)
                    quantization[name] = {
                        "quant_algo": "HEXINT6",
                        "group_size": 128,
                        "rht_block_size": 128,
                        "rht_seed": rht_seed,
                    }
                sources[f"{name}.weight_scale"] = torch.rand(
                    rows, columns // 128, generator=gen, dtype=torch.float32
                ).add(0.5).to(torch.float16)
            else:
                raise ValueError(fmt)
    return sources, quantization


def _load_layer(config, sources, shard, layer):
    manifest = SimpleNamespace(tensors={name: SimpleNamespace() for name in sources})
    loader = Gemma4WeightLoader(manifest, "cpu", config=config, shard=shard)
    loader._sources = sources
    loader._session = _CopySession()
    return loader.load_layer(layer)


def _expected_group_rows(config, layer, shard):
    q0, q1 = config.q_range(layer, shard)
    kv0, kv1 = config.kv_range(layer, shard)
    q_width, kv_width = q1 - q0, kv1 - kv0
    qkv_rows = q_width + kv_width * (2 if config.layer_has_v_proj(layer) else 1)
    inter0, inter1 = config.intermediate_range(layer, shard)
    return qkv_rows, inter1 - inter0


def _expected_qkv_sources(config, sources, layer, shard):
    prefix = f"model.language_model.layers.{layer}.self_attn"
    q0, q1 = config.q_range(layer, shard)
    kv0, kv1 = config.kv_range(layer, shard)
    parts = [sources[f"{prefix}.q_proj.weight"][q0:q1], sources[f"{prefix}.k_proj.weight"][kv0:kv1]]
    if config.layer_has_v_proj(layer):
        parts.append(sources[f"{prefix}.v_proj.weight"][kv0:kv1])
    return prefix, parts


@pytest.fixture
def mxfp8_cpu(monkeypatch):
    pytest.importorskip("b12x.gemm.blockscaled")
    import b12x.gemm._shared.wo_mxfp8 as wo_mxfp8
    import b12x.gemm.blockscaled._linear as linear

    monkeypatch.setattr(linear, "_check_gpu_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(wo_mxfp8, "_check_gpu_tensor", lambda *args, **kwargs: None)


@pytest.fixture
def hx_cpu(monkeypatch):
    hx = pytest.importorskip("b12x.quantization.hexint")
    calls = []

    def _alloc(allocate, shape, dtype, device):
        if allocate is not None:
            return allocate(shape, dtype=dtype, device=device)
        return torch.empty(shape, dtype=dtype, device=device)

    def fake_signs(seed, full_k, **kwargs):
        calls.append(("signs", seed, full_k, kwargs.get("col_start"), kwargs.get("col_end")))
        tensor = _alloc(kwargs.get("allocate"), (full_k // 32,), torch.uint32, kwargs["device"])
        tensor.fill_(seed)
        return tensor

    def fake_hx8(w_i8, s_f16, sign_bits, *, allocate):
        calls.append(("hx8", tuple(w_i8.shape)))
        rows, columns = w_i8.shape
        wp = _alloc(allocate, (rows // 16, columns // 128, 4, 4, 32), torch.uint32, w_i8.device).zero_()
        sp = _alloc(allocate, (rows // 16, columns // 128, 16), torch.float16, w_i8.device).zero_()
        return wp, sp, sign_bits

    def fake_hx6(w_u32, s_f16, sign_bits, *, allocate):
        calls.append(("hx6", tuple(w_u32.shape)))
        rows, w3 = w_u32.shape
        columns = (w3 // 3) * 16
        wp = _alloc(allocate, (rows // 16, columns // 128, 4, 3, 32), torch.uint32, w_u32.device).zero_()
        sp = _alloc(allocate, (rows // 16, columns // 128, 16), torch.float16, w_u32.device).zero_()
        return wp, sp, sign_bits

    monkeypatch.setattr(hx, "pack_rht_signs_u32", fake_signs)
    monkeypatch.setattr(hx, "prepare_hx8_linear_weight", fake_hx8)
    monkeypatch.setattr(hx, "prepare_hx6_linear_weight", fake_hx6)
    return SimpleNamespace(calls=calls)


@pytest.mark.parametrize("fmt", ["bfloat16", "mxfp8"])
def test_gemma4_fused_qkv_and_gate_up_loading_tp1_tp2_tp4(fmt, mxfp8_cpu):
    base = _model_config()
    sources, quantization = _make_sources(base, {"*": fmt})
    config = replace(base, quantization=quantization)
    for tp in (1, 2, 4):
        for rank in range(tp):
            shard = TensorParallelShard(rank, tp)
            for layer in (0, 1):
                weights = _load_layer(config, sources, shard, layer)
                expected_qkv, local_inter = _expected_group_rows(config, layer, shard)
                assert set(weights) == {
                    "input_layernorm", "post_attention_layernorm",
                    "pre_feedforward_layernorm", "post_feedforward_layernorm",
                    "layer_scalar", "q_norm", "k_norm", "qkv_proj", "o_proj",
                    "gate_up_proj", "down_proj",
                }
                assert _linear_shape(weights["qkv_proj"]) == (expected_qkv, _HIDDEN)
                assert _linear_shape(weights["gate_up_proj"]) == (2 * local_inter, _HIDDEN)
                _, qkv_parts = _expected_qkv_sources(config, sources, layer, shard)
                prefix = f"model.language_model.layers.{layer}"
                inter0, inter1 = config.intermediate_range(layer, shard)
                mlp_parts = [
                    sources[f"{prefix}.mlp.gate_proj.weight"][inter0:inter1],
                    sources[f"{prefix}.mlp.up_proj.weight"][inter0:inter1],
                ]
                if fmt == "bfloat16":
                    assert torch.equal(weights["qkv_proj"], torch.cat(qkv_parts, dim=0))
                    assert torch.equal(weights["gate_up_proj"], torch.cat(mlp_parts, dim=0))
                else:
                    assert weights["qkv_proj"].out_features == expected_qkv
                    assert weights["gate_up_proj"].out_features == 2 * local_inter
                    assert torch.equal(
                        weights["qkv_proj"].weight.values, torch.cat(qkv_parts, dim=0)
                    )
                    assert torch.equal(
                        weights["gate_up_proj"].weight.values, torch.cat(mlp_parts, dim=0)
                    )


@pytest.mark.parametrize("fmt", ["hx8", "hx6"])
def test_gemma4_hx_shared_seed_fusion_all_tp_with_provenance(fmt, hx_cpu):
    base = _model_config()
    sources, quantization = _make_sources(base, {"*": fmt})
    config = replace(base, quantization=quantization)
    expected_type = HexInt8Weight if fmt == "hx8" else HexInt6Weight
    for tp in (1, 2, 4):
        for rank in range(tp):
            shard = TensorParallelShard(rank, tp)
            for layer in (0, 1):
                weights = _load_layer(config, sources, shard, layer)
                expected_qkv, local_inter = _expected_group_rows(config, layer, shard)
                assert set(weights) == {
                    "input_layernorm", "post_attention_layernorm",
                    "pre_feedforward_layernorm", "post_feedforward_layernorm",
                    "layer_scalar", "q_norm", "k_norm", "qkv_proj", "o_proj",
                    "gate_up_proj", "down_proj",
                }
                qkv = weights["qkv_proj"]
                gate_up = weights["gate_up_proj"]
                assert isinstance(qkv, expected_type) and isinstance(gate_up, expected_type)
                assert _linear_shape(qkv) == (expected_qkv, _HIDDEN)
                assert _linear_shape(gate_up) == (2 * local_inter, _HIDDEN)
                prefix, _ = _expected_qkv_sources(config, sources, layer, shard)
                # Fused HX owners carry ordered per-projection provenance pieces.
                for owner, count in ((qkv, 2 + int(config.layer_has_v_proj(layer))),
                                     (gate_up, 2)):
                    recorded_w = provenance.lookup(owner.w_packed)
                    recorded_s = provenance.lookup(owner.s_packed)
                    assert recorded_w is not None and recorded_s is not None
                    assert recorded_w["packing"] == fmt and recorded_s["packing"] == fmt
                    assert recorded_w["packing_parameters"] == {"format": fmt, "group_size": 128}
                    assert len(recorded_w["sources"]) == count
                    assert len(recorded_s["sources"]) == count
                    assert all(source["concatenation_axis"] == 0 for source in recorded_w["sources"])
                    assert all(piece["pieces"] for piece in recorded_w["sources"])
                    assert provenance.lookup(owner.sign_bits) is None
                qkv_names = [source["tensor"] for source in provenance.lookup(qkv.w_packed)["sources"]]
                expected_qkv_names = [f"{prefix}.q_proj.weight", f"{prefix}.k_proj.weight"]
                if config.layer_has_v_proj(layer):
                    expected_qkv_names.append(f"{prefix}.v_proj.weight")
                assert qkv_names == expected_qkv_names
                # q/k share one layer seed; sign_bits reflects exactly that seed.
                base_seed = 10_000 + layer * 16 + 1
                assert int(qkv.sign_bits[0]) == base_seed
                assert int(gate_up.sign_bits[0]) == 10_000 + layer * 16 + 3
        assert hx_cpu.calls


@pytest.mark.parametrize("fmt", ["hx8", "hx6"])
def test_gemma4_hx_mismatched_seeds_fall_back_to_separate_projections(fmt, hx_cpu):
    base = _model_config()
    sources, quantization = _make_sources(
        base, {"*": fmt}, seed_offsets={"self_attn.k_proj": 7, "mlp.up_proj": 8}
    )
    config = replace(base, quantization=quantization)
    expected_type = HexInt8Weight if fmt == "hx8" else HexInt6Weight
    for tp in (1, 2, 4):
        shard = TensorParallelShard(0, tp)
        for layer in (0, 1):
            weights = _load_layer(config, sources, shard, layer)
            assert "qkv_proj" not in weights and "gate_up_proj" not in weights
            assert {"q_proj", "k_proj", "gate_proj", "up_proj"} <= set(weights)
            if config.layer_has_v_proj(layer):
                assert "v_proj" in weights
            else:
                assert "v_proj" not in weights
            q0, q1 = config.q_range(layer, shard)
            kv0, kv1 = config.kv_range(layer, shard)
            inter0, inter1 = config.intermediate_range(layer, shard)
            assert _linear_shape(weights["q_proj"]) == (q1 - q0, _HIDDEN)
            assert _linear_shape(weights["k_proj"]) == (kv1 - kv0, _HIDDEN)
            assert _linear_shape(weights["gate_proj"]) == (inter1 - inter0, _HIDDEN)
            assert _linear_shape(weights["up_proj"]) == (inter1 - inter0, _HIDDEN)
            for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
                if name not in weights:
                    continue
                weight = weights[name]
                assert isinstance(weight, expected_type)
                recorded = provenance.lookup(weight.w_packed)
                assert recorded is not None and len(recorded["sources"]) == 1
                assert all(source["concatenation_axis"] is None for source in recorded["sources"])
            assert int(weights["q_proj"].sign_bits[0]) == 10_000 + layer * 16 + 1
            assert int(weights["k_proj"].sign_bits[0]) == 10_000 + layer * 16 + 7
            assert int(weights["gate_proj"].sign_bits[0]) == 10_000 + layer * 16 + 3
            assert int(weights["up_proj"].sign_bits[0]) == 10_000 + layer * 16 + 8


def test_gemma4_mixed_format_group_falls_back_cleanly(mxfp8_cpu, hx_cpu):
    base = _model_config()
    # Layer 0 mixes BF16/MXFP8 in both attention and MLP groups; layer 1 mixes
    # HX8/HX6 across the 2-way k_eq_v attention group and dense MLP group.
    layer0_rates = {
        "self_attn.q_proj": "bfloat16",
        "self_attn.k_proj": "mxfp8",
        "self_attn.v_proj": "bfloat16",
        "self_attn.o_proj": "bfloat16",
        "mlp.gate_proj": "bfloat16",
        "mlp.up_proj": "mxfp8",
        "mlp.down_proj": "bfloat16",
    }
    layer1_rates = {
        "self_attn.q_proj": "hx8",
        "self_attn.k_proj": "hx6",
        "self_attn.o_proj": "hx6",
        "mlp.gate_proj": "hx6",
        "mlp.up_proj": "hx8",
        "mlp.down_proj": "hx8",
    }
    formats = {
        **{(0, key): value for key, value in layer0_rates.items()},
        **{(1, key): value for key, value in layer1_rates.items()},
    }
    sources, quantization = _make_sources(base, formats)
    config = replace(base, quantization=quantization)
    for tp in (1, 2, 4):
        shard = TensorParallelShard(0, tp)
        for layer in (0, 1):
            weights = _load_layer(config, sources, shard, layer)
            assert "qkv_proj" not in weights and "gate_up_proj" not in weights
            assert {"q_proj", "k_proj", "gate_proj", "up_proj"} <= set(weights)
            assert ("v_proj" in weights) == config.layer_has_v_proj(layer)
            prefix = f"model.language_model.layers.{layer}"
            q0, q1 = config.q_range(layer, shard)
            kv0, kv1 = config.kv_range(layer, shard)
            inter0, inter1 = config.intermediate_range(layer, shard)
            assert _linear_shape(weights["q_proj"]) == (q1 - q0, _HIDDEN)
            assert _linear_shape(weights["k_proj"]) == (kv1 - kv0, _HIDDEN)
            assert _linear_shape(weights["gate_proj"]) == (inter1 - inter0, _HIDDEN)
            assert _linear_shape(weights["up_proj"]) == (inter1 - inter0, _HIDDEN)
            if layer == 0:
                assert torch.equal(
                    weights["q_proj"],
                    sources[f"{prefix}.self_attn.q_proj.weight"][q0:q1],
                )
                assert torch.equal(
                    weights["k_proj"].weight.values,
                    sources[f"{prefix}.self_attn.k_proj.weight"][kv0:kv1],
                )
                assert torch.equal(
                    weights["gate_proj"],
                    sources[f"{prefix}.mlp.gate_proj.weight"][inter0:inter1],
                )
                assert torch.equal(
                    weights["up_proj"].weight.values,
                    sources[f"{prefix}.mlp.up_proj.weight"][inter0:inter1],
                )
            else:
                assert isinstance(weights["q_proj"], HexInt8Weight)
                assert isinstance(weights["k_proj"], HexInt6Weight)
                assert isinstance(weights["gate_proj"], HexInt6Weight)
                assert isinstance(weights["up_proj"], HexInt8Weight)


@pytest.mark.parametrize("fmt", ["bfloat16", "mxfp8", "hx8", "hx6"])
def test_gemma4_fused_layer_keys_are_manifest_compatible(fmt, mxfp8_cpu, hx_cpu):
    base = _model_config()
    sources, quantization = _make_sources(base, {"*": fmt})
    config = replace(base, quantization=quantization)
    shard = TensorParallelShard(0, 1)
    layers = tuple(_load_layer(config, sources, shard, layer) for layer in range(2))

    @dataclass
    class _Root:
        layers: tuple
        embedding: torch.Tensor

    root = _Root(layers=layers, embedding=torch.zeros(4))
    declaration = declare_weights({"weights": root}, components=("embedding",))
    views = weight_payload_declaration(declaration)["views"]
    names = [view["name"] for view in views]
    assert not any("['q_proj']" in name or "['k_proj']" in name or "['v_proj']" in name
                   for name in names)
    assert not any("['gate_proj']" in name or "['up_proj']" in name for name in names)
    assert sum("['qkv_proj']" in name for name in names) >= 2
    assert sum("['gate_up_proj']" in name for name in names) >= 2
    assert not any(scratch in name for name in names for scratch in (
        "qkv_out", "q_raw", "k_raw", "v_raw", "gate_up_out", "gate_out", "up_out", "mlp_act"
    ))
    request = weight_payload_request(declaration)
    views_by_name = {view["name"]: view for view in request["views"]}
    for layer in range(2):
        for key in ("qkv_proj", "gate_up_proj"):
            matches = [name for name in views_by_name if f"layers[{layer}]" in name and f"'{key}'" in name]
            assert matches
            if fmt in ("hx8", "hx6"):
                for suffix in ("w_packed", "s_packed"):
                    view = next(
                        views_by_name[name] for name in matches if name.endswith(f".{suffix}")
                    )
                    assert view["packing"] == fmt
                    assert view["sources"]
            elif fmt == "mxfp8":
                values_name = next(
                    name for name in matches if name.endswith(f"'{key}'].weight.values")
                )
                assert any(name.endswith(f"'{key}'].weight.scale_mma") for name in matches)
                assert views_by_name[values_name]["packing"] == "mxfp8"
                assert views_by_name[values_name]["sources"]


def _ref_hx8(w_i8, s_f16, sign_bits, *, allocate):
    n, k = w_i8.shape
    n16, num_kb = n // 16, k // 128
    src_bytes = w_i8.contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
    out = bytearray(n * k)
    s_packed = torch.zeros((n16, num_kb, 16), dtype=torch.float16)
    for nt in range(n16):
        for kb in range(num_kb):
            for k_sub in range(4):
                warp = (nt * num_kb + kb) * 4 + k_sub
                for lane in range(32):
                    group, t = lane >> 2, lane & 3
                    row_lo = nt * 16 + group
                    row_hi = row_lo + 8
                    k_base = kb * 128 + k_sub * 32
                    for j, (row, col) in enumerate((
                        (row_lo, k_base + t * 4),
                        (row_lo, k_base + 16 + t * 4),
                        (row_hi, k_base + t * 4),
                        (row_hi, k_base + 16 + t * 4),
                    )):
                        source = row * k + col
                        destination = (warp * 128 + j * 32 + lane) * 4
                        out[destination:destination + 4] = src_bytes[source:source + 4]
            for lane in range(16):
                s_packed[nt, kb, lane] = s_f16[nt * 16 + lane, kb]
    w_packed = torch.frombuffer(bytearray(out), dtype=torch.uint32).clone().reshape(
        n16, num_kb, 4, 4, 32
    )
    return w_packed, s_packed, sign_bits


def _ref_hx6(w_u32, s_f16, sign_bits, *, allocate):
    n, w3 = w_u32.shape
    k = (w3 // 3) * 16
    n16, num_kb = n // 16, k // 128
    src_bytes = w_u32.contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
    out = bytearray(n * w3 * 4)
    s_packed = torch.zeros((n16, num_kb, 16), dtype=torch.float16)
    row_stride = (k // 16) * 3 * 4
    for nt in range(n16):
        for kb in range(num_kb):
            for k_sub in range(4):
                warp = (nt * num_kb + kb) * 4 + k_sub
                for lane in range(32):
                    group, t = lane >> 2, lane & 3
                    row_lo = nt * 16 + group
                    row_hi = row_lo + 8
                    k16_0 = kb * 8 + k_sub * 2
                    k16_1 = k16_0 + 1

                    def group3(row, k16):
                        offset = row * row_stride + k16 * 3 * 4 + t * 3
                        return src_bytes[offset:offset + 3]

                    g0, g1, g2, g3 = (
                        group3(row_lo, k16_0), group3(row_lo, k16_1),
                        group3(row_hi, k16_0), group3(row_hi, k16_1),
                    )
                    words = (
                        g0 + bytes([g1[0]]),
                        bytes([g1[1], g1[2], g2[0], g2[1]]),
                        bytes([g2[2]]) + g3,
                    )
                    for p, value in enumerate(words):
                        index = (warp * 96 + p * 32 + lane) * 4
                        out[index:index + 4] = value
            for lane in range(16):
                s_packed[nt, kb, lane] = s_f16[nt * 16 + lane, kb]
    w_packed = torch.frombuffer(bytearray(out), dtype=torch.uint32).clone().reshape(
        n16, num_kb, 4, 3, 32
    )
    return w_packed, s_packed, sign_bits


def _tensor_bytes(tensor):
    return tensor.contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()


def _apply_provenance(field, source_bytes):
    recorded = provenance.lookup(field)
    assert recorded is not None
    nbytes = field.numel() * field.element_size()
    reconstructed = bytearray(nbytes)
    coverage = bytearray(nbytes)
    for source in recorded["sources"]:
        data = source_bytes[source["tensor"]]
        for piece in source["pieces"]:
            for indices in itertools.product(*(range(extent) for extent in piece["extents"])):
                source_offset = piece["source_offset"] + sum(
                    index * stride
                    for index, stride in zip(indices, piece["source_strides"], strict=True)
                )
                destination_offset = piece["destination_offset"] + sum(
                    index * stride
                    for index, stride in zip(indices, piece["destination_strides"], strict=True)
                )
                size = piece["contiguous_bytes"]
                reconstructed[destination_offset:destination_offset + size] = (
                    data[source_offset:source_offset + size]
                )
                for byte_index in range(destination_offset, destination_offset + size):
                    assert coverage[byte_index] == 0
                    coverage[byte_index] = 1
    return bytes(reconstructed), _tensor_bytes(field), all(coverage)


@pytest.mark.parametrize("fmt", ["hx8", "hx6"])
def test_hx_fused_provenance_pieces_match_repack_bytes(fmt, monkeypatch):
    hx = pytest.importorskip("b12x.quantization.hexint")
    monkeypatch.setattr(
        hx, "pack_rht_signs_u32",
        lambda seed, full_k, **kwargs: torch.zeros((full_k // 32,), dtype=torch.uint32),
    )
    monkeypatch.setattr(
        hx, "prepare_hx8_linear_weight", _ref_hx8 if fmt == "hx8" else hx.prepare_hx8_linear_weight
    )
    monkeypatch.setattr(
        hx, "prepare_hx6_linear_weight", _ref_hx6 if fmt == "hx6" else hx.prepare_hx6_linear_weight
    )
    k = 256
    gen = torch.Generator().manual_seed(9)
    if fmt == "hx8":
        a = torch.randint(-8, 8, (48, k), generator=gen, dtype=torch.int8)
        b = torch.randint(-8, 8, (64, k), generator=gen, dtype=torch.int8)
        quant_entry = {
            "quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 7
        }
    else:
        a = torch.randint(0, 1 << 20, (48, (k // 16) * 3), generator=gen, dtype=torch.int64).to(torch.uint32)
        b = torch.randint(0, 1 << 20, (64, (k // 16) * 3), generator=gen, dtype=torch.int64).to(torch.uint32)
        quant_entry = {
            "quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed": 7
        }
    sa = torch.rand(48, k // 128, generator=gen).add(0.5).to(torch.float16)
    sb = torch.rand(64, k // 128, generator=gen).add(0.5).to(torch.float16)
    sources = {
        "a.weight": a, "a.weight_scale": sa,
        "b.weight": b, "b.weight_scale": sb,
    }
    loader = DirectWeightLoader(SimpleNamespace(snapshot=None, metadata_path=None), "cpu")
    loader.quantization = {"a": quant_entry, "b": quant_entry}
    loader._sources = sources
    loader._session = _CopySession()
    weight = loader.load_linear_group(("a", "b"), row_ranges=((8, 24), (32, 48)))
    source_bytes = {
        name: _tensor_bytes(tensor)
        for name, tensor in sources.items()
    }
    for field in (weight.w_packed, weight.s_packed):
        reconstructed, actual, covered = _apply_provenance(field, source_bytes)
        assert reconstructed == actual
        assert covered
    recorded = provenance.lookup(weight.w_packed)
    assert [source["tensor"] for source in recorded["sources"]] == ["a.weight", "b.weight"]
    assert recorded["sources"][0]["ranges"] == (
        (8, 24), (0, (k // 16) * 3) if fmt == "hx6" else (0, k)
    )
    assert recorded["sources"][1]["ranges"] == (
        (32, 48), (0, (k // 16) * 3) if fmt == "hx6" else (0, k)
    )
    assert all(source["concatenation_axis"] == 0 for source in recorded["sources"])


class _MatmulProjection:
    def __init__(self, weight, output, calls, name):
        self.weight = weight
        self.output = output
        calls.append((name, tuple(weight.shape), tuple(output.shape)))

    def functional(self, **kwargs):
        return self

    def __call__(self, source):
        return torch.nn.functional.linear(source.float(), self.weight.float()).to(source.dtype)


class _IdentityReduce:
    def __init__(self, *args, **kwargs):
        pass

    def functional(self, **kwargs):
        return self

    def __call__(self, value):
        return value


def _check_attention_equivalence(monkeypatch, route, device):
    projection_calls = []
    captured_attention = []
    captured_wide = []
    captured_kv = []

    class _FakeWindowAttention:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, query, key=None, value=None, metadata=None):
            assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
            captured_attention.append((query.clone(), key.clone(), value.clone()))
            return query

    class _FakeWideDecode:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, query, **kwargs):
            assert query.is_contiguous()
            captured_wide.append(query.clone())
            return query

    class _FakeKVWriter:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, key, value, slots):
            assert key.is_contiguous() and value.is_contiguous()
            captured_kv.append((key.clone(), value.clone()))

    def _bad(*args, **kwargs):
        raise AssertionError("unexpected operator on this route")

    monkeypatch.setattr(
        attention_module, "prepare_projection",
        lambda source, weight, output, *, session, name, workspace=None: _MatmulProjection(
            weight, output, projection_calls, name
        ),
    )
    monkeypatch.setattr(attention_module, "PreparedAllReduce", _IdentityReduce)
    monkeypatch.setattr(attention_module, "commit_circular_kv", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_module, "PreparedWindowAttention", _FakeWindowAttention)
    monkeypatch.setattr(attention_module, "PreparedWidePagedDecode", _FakeWideDecode)
    monkeypatch.setattr(attention_module, "PreparedPagedKVWriter", _FakeKVWriter)
    for name in ("PreparedPagedAttention", "PreparedSlidingPagedPrefill",
                 "PreparedWidePagedPrefill", "PreparedWindowStaging"):
        monkeypatch.setattr(attention_module, name, type(name, (), {"__init__": _bad}))

    tokens, hidden, heads, kv_heads, dim = 3, 8, 2, 1, 4
    q_width, kv_width = heads * dim, kv_heads * dim
    torch.manual_seed(5)
    w_q = torch.randn(q_width, hidden, dtype=torch.bfloat16, device=device)
    w_k = torch.randn(kv_width, hidden, dtype=torch.bfloat16, device=device)
    w_v = torch.randn(kv_width, hidden, dtype=torch.bfloat16, device=device)
    w_o = torch.randn(hidden, q_width, dtype=torch.bfloat16, device=device)
    source = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
    cos = torch.ones(tokens, dim, dtype=torch.bfloat16, device=device)
    sin = torch.zeros(tokens, dim, dtype=torch.bfloat16, device=device)
    if route == "sliding":
        config = SimpleNamespace(
            rms_norm_eps=1e-6, hidden=hidden, sliding_window=8, sliding_donor_layer=0,
            is_sliding=lambda layer: True, is_kv_shared=lambda layer: False,
            local_heads=lambda shard: heads, local_kv_heads=lambda layer, shard: kv_heads,
            layer_head_dim=lambda layer: dim,
        )
        pool = SimpleNamespace(
            kv_dtype=torch.bfloat16,
            attention=lambda layer, cfg, shard=None: (
                torch.zeros(2, 8, kv_heads, dim, dtype=torch.bfloat16, device=device),
                torch.zeros(2, 8, kv_heads, dim, dtype=torch.bfloat16, device=device),
            ),
        )
        metadata = SimpleNamespace(lengths=torch.tensor([tokens], dtype=torch.int32, device=device))
    else:
        config = SimpleNamespace(
            rms_norm_eps=1e-6, hidden=hidden, sliding_window=8, sliding_donor_layer=0,
            is_sliding=lambda layer: False, is_kv_shared=lambda layer: False,
            local_heads=lambda shard: heads, local_kv_heads=lambda layer, shard: kv_heads,
            layer_head_dim=lambda layer: dim,
        )
        pool = SimpleNamespace(
            kv_dtype=torch.bfloat16,
            memory_capacity=torch.tensor([0, 4], device=device),
            attention=lambda layer, cfg, shard=None: (
                torch.zeros(4, 8, kv_heads, dim, dtype=torch.bfloat16, device=device),
                torch.zeros(4, 8, kv_heads, dim // 2, dtype=torch.bfloat16, device=device),
                torch.zeros(4, 8, kv_heads, dim // 2, dtype=torch.bfloat16, device=device),
            ),
        )
        metadata = SimpleNamespace(
            lengths=torch.tensor([tokens], dtype=torch.int32, device=device),
            page_table=torch.zeros((1, 4), dtype=torch.int32, device=device),
            query_start_loc=torch.arange(tokens + 1, dtype=torch.int32, device=device),
        )
    cache_metadata = SimpleNamespace(
        slots=torch.arange(tokens, dtype=torch.int64, device=device),
        lengths=torch.tensor([tokens], dtype=torch.int32, device=device),
    )

    def run(fused):
        projection_calls.clear()
        captured_attention.clear()
        captured_wide.clear()
        captured_kv.clear()
        weights = {
            "q_norm": torch.ones(dim, dtype=torch.bfloat16, device=device),
            "k_norm": torch.ones(dim, dtype=torch.bfloat16, device=device),
            "o_proj": w_o,
        }
        if fused:
            parts = [w_q, w_k] + ([w_v] if route == "sliding" else [])
            weights["qkv_proj"] = torch.cat(parts, dim=0)
        else:
            weights.update(q_proj=w_q, k_proj=w_k)
            if route == "sliding":
                weights["v_proj"] = w_v
        prepared = PreparedAttention(
            0, weights, config, torch.zeros(tokens, hidden, dtype=torch.bfloat16, device=device),
            metadata, pool, mode="decode", session=None, runtime=None, coordinator=None,
            workspace=None, name="layer0", examples={}, cache_metadata=cache_metadata,
            unit_scale=torch.ones(1, device=device), k_descale=torch.ones(1, device=device),
        )
        output = prepared(source, cos, sin, metadata=metadata, cache_metadata=cache_metadata)
        names = [name for name, _, _ in projection_calls]
        if route == "sliding":
            q, key, value = captured_attention[-1]
        else:
            q = captured_wide[-1]
            v_lo, v_hi = captured_kv[0]
            key, _ = captured_kv[1]
            value = torch.cat((v_lo, v_hi), dim=-1)
        return output, q, key, value, names

    fused_out, fused_q, fused_k, fused_v, fused_names = run(True)
    sep_out, sep_q, sep_k, sep_v, sep_names = run(False)
    assert fused_names == ["layer0.qkv_proj", "layer0.o_proj"]
    expected_sep_names = ["layer0.q_proj", "layer0.o_proj", "layer0.k_proj"]
    if route == "sliding":
        expected_sep_names.append("layer0.v_proj")
    assert sep_names == expected_sep_names
    for fused, separate in (
        (fused_out, sep_out), (fused_q, sep_q), (fused_k, sep_k), (fused_v, sep_v),
    ):
        assert fused.is_contiguous()
        torch.testing.assert_close(fused.float(), separate.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("route", ["sliding", "full_k_eq_v"])
def test_prepared_attention_fused_qkv_matches_separate_cpu(monkeypatch, route):
    _check_attention_equivalence(monkeypatch, route, torch.device("cpu"))


class _FakePreparedAttention:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, hidden, cos, sin, *args, **kwargs):
        return hidden * 0.5


def _check_layer_equivalence(monkeypatch, device):
    projection_calls = []
    monkeypatch.setattr(
        decoder_module, "prepare_projection",
        lambda source, weight, output, *, session, name, workspace=None: _MatmulProjection(
            weight, output, projection_calls, name
        ),
    )
    monkeypatch.setattr(decoder_module, "PreparedAllReduce", _IdentityReduce)
    monkeypatch.setattr(decoder_module, "PreparedAttention", _FakePreparedAttention)
    tokens, hidden, inter = 4, 16, 12
    torch.manual_seed(11)
    w_gate = torch.randn(inter, hidden, dtype=torch.bfloat16, device=device)
    w_up = torch.randn(inter, hidden, dtype=torch.bfloat16, device=device)
    w_down = torch.randn(hidden, inter, dtype=torch.bfloat16, device=device)
    norms = {name: torch.ones(hidden, dtype=torch.bfloat16, device=device) for name in (
        "input_layernorm", "post_attention_layernorm",
        "pre_feedforward_layernorm", "post_feedforward_layernorm",
    )}
    config = SimpleNamespace(
        rms_norm_eps=1e-6, hidden=hidden, is_sliding=lambda layer: True,
        intermediate_range=lambda layer, shard: (0, inter),
        enable_moe=False, ple_dim=0,
    )
    source = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
    cos = torch.ones(tokens, 4, dtype=torch.bfloat16, device=device)
    sin = torch.zeros_like(cos)
    dummy = SimpleNamespace()
    shard = TensorParallelShard(0, 1)

    def run(fused):
        projection_calls.clear()
        weights = {
            **norms,
            "layer_scalar": torch.tensor([1.0], dtype=torch.bfloat16, device=device),
            "down_proj": w_down,
        }
        if fused:
            weights["gate_up_proj"] = torch.cat((w_gate, w_up), dim=0)
        else:
            weights["gate_proj"] = w_gate
            weights["up_proj"] = w_up
        layer = PreparedLayer(
            0, weights, config, source, dummy, dummy, shard=shard, mode="decode",
            session=None, name="layer0", workspace=None, examples={}, cache_metadata=dummy,
            unit_scale=torch.ones(1, device=device), k_descale=torch.ones(1, device=device),
        )
        output = layer(source, cos, sin, metadata=dummy, cache_metadata=dummy)
        return output, [name for name, _, _ in projection_calls]

    fused_out, fused_names = run(True)
    separate_out, separate_names = run(False)
    assert "layer0.gate_up_proj" in fused_names
    assert "layer0.gate_proj" not in fused_names and "layer0.up_proj" not in fused_names
    assert "layer0.gate_proj" in separate_names and "layer0.up_proj" in separate_names
    torch.testing.assert_close(fused_out.float(), separate_out.float(), rtol=1e-2, atol=1e-2)


def test_prepared_layer_fused_gate_up_matches_separate_cpu(monkeypatch):
    _check_layer_equivalence(monkeypatch, torch.device("cpu"))


def test_frozen_kv_sliding_candidates_are_zero_initialized(monkeypatch):
    attention = PreparedAttention.__new__(PreparedAttention)
    attention.heads, attention.kv_heads, attention.dim = 2, 1, 4
    attention.shared_kv, attention.is_sliding = True, True
    attention.mode, attention.window = "decode", 8
    attention.frozen_kv, attention.is_sliding_donor = True, False
    attention.eps = 1e-6
    attention.q_norm = attention.k_norm = torch.ones(4, dtype=torch.bfloat16)
    attention.q_proj = lambda source: source.clone()
    attention.k_proj = attention.v_proj = None
    attention.o_proj = lambda source: source
    attention.reduce = lambda source: source
    attention.history_key = torch.zeros(2, 8, 1, 4, dtype=torch.bfloat16)
    attention.history_value = torch.zeros(2, 8, 1, 4, dtype=torch.bfloat16)
    captured = []

    def fake_attention(query, key, value, metadata):
        captured.append((key.clone(), value.clone()))
        return query

    attention.attention = fake_attention
    metadata = SimpleNamespace(lengths=torch.tensor([2], dtype=torch.int32))
    cache_metadata = SimpleNamespace(slots=torch.tensor([0, 1]), lengths=torch.tensor([2]))
    source = torch.randn(2, 8, dtype=torch.bfloat16)
    cos = torch.ones(2, 4, dtype=torch.bfloat16)
    sin = torch.zeros_like(cos)
    real_empty = torch.empty

    def poisoned_empty(*args, **kwargs):
        return torch.full_like(real_empty(*args, **kwargs), float("nan"))

    monkeypatch.setattr(torch, "empty", poisoned_empty)
    output = attention(source, cos, sin, metadata=metadata, cache_metadata=cache_metadata)
    assert output.shape == source.shape
    key, value = captured[-1]
    assert torch.equal(key, torch.zeros_like(key))
    assert torch.equal(value, torch.zeros_like(value))
    assert torch.isfinite(key).all() and torch.isfinite(value).all()
    assert key.is_contiguous() and value.is_contiguous()
