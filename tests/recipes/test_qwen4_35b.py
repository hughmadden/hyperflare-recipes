# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Qwen4-35B-A3B checkpoint contracts, FP8/BF16 PLE, and 3D BF16 MTP experts."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import (
    PLE_PREFIX,
    expected_tensors,
    ple_quant_mode,
)
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.ple import PLETable
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA_VISIBLE_DEVICES and FLARE_RUN_CUDA_TESTS=1",
)


def _lil_qwen4_quantization() -> dict:
    return {
        **{
            f"model.language_model.layers.{layer}.mlp.experts": {
                "quant_algo": "NVFP4",
                "group_size": 16,
            }
            for layer in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
        },
        f"{PLE_PREFIX}.ngram_embedding": {"quant_algo": "FP8"},
    }


def test_qwen4_35b_geometry_and_ple_sizes():
    g = QWEN4_35B_GEOMETRY
    assert g.ple_embedding_dtype is None
    # NVFP4: 64 payload bytes + 8 FP8 group-16 scale bytes = 72 bytes/row.
    assert g.ple_row_bytes_for("nvfp4_group16") == 72
    assert g.ple_row_bytes_for("fp8_e4m3_per_tensor") == 128
    assert g.ple_row_bytes_for("bf16") == 256
    assert g.ple_table_bytes_for("fp8_e4m3_per_tensor") == 128 * 1_250_028 * 128
    assert g.ple_table_bytes_for("bf16") == 128 * 1_250_028 * 256


def test_ple_quant_mode_detection():
    assert ple_quant_mode(None) == "nvfp4_group16"
    assert ple_quant_mode({}) == "bf16"
    assert ple_quant_mode({f"{PLE_PREFIX}.ngram_embedding": {"quant_algo": "FP8"}}) == "fp8_e4m3_per_tensor"
    assert (
        ple_quant_mode({f"{PLE_PREFIX}.ngram_embedding": {"quant_algo": "NVFP4", "group_size": 16}})
        == "nvfp4_group16"
    )
    with pytest.raises(ValueError, match="unsupported PLE quantization"):
        ple_quant_mode({f"{PLE_PREFIX}.ngram_embedding": {"quant_algo": "MXFP8", "group_size": 32}})


def test_expected_tensors_for_lil_qwen4_nvfp4_layout():
    quant = _lil_qwen4_quantization()
    tensors = {name: (dtype, shape) for name, dtype, shape in expected_tensors(quant, QWEN4_35B_GEOMETRY)}
    # PLE: 128 FP8 shards + BF16 weight_scale, no per-shard weight_scale / weight_scale_2.
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.shard_0.weight"] == ("F8_E4M3", (1_250_028, 128))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.weight_scale"] == (("BF16", "F32"), (1,))
    assert f"{PLE_PREFIX}.ngram_embedding.shard_0.weight_scale" not in tensors
    assert f"{PLE_PREFIX}.ngram_embedding.weight_scale_2" not in tensors
    # Dense decoder projections stay BF16 when omitted from quantized_layers.
    assert tensors["model.language_model.layers.3.self_attn.q_proj.weight"] == ("BF16", (8192, 2048))
    assert tensors["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"] == ("BF16", (512, 2048))
    # Routed decoder experts are NVFP4.
    assert tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"] == ("U8", (512, 1024))
    # MTP experts omitted from quantized_layers use fused 3D BF16 gate_up_proj / down_proj.
    assert tensors["mtp.layers.0.mlp.experts.gate_up_proj"] == ("BF16", (256, 1024, 2048))
    assert tensors["mtp.layers.0.mlp.experts.down_proj"] == ("BF16", (256, 2048, 512))


@pytest.mark.parametrize(
    ("quant_mode", "expected_encoding", "expected_global_scale", "scale_tensor"),
    [
        ("fp8_e4m3_per_tensor", "FP8_E4M3_GLOBAL", 0.005126953125, torch.tensor([0.005126953125], dtype=torch.bfloat16)),
        ("bf16", "BF16", 0.0, None),
    ],
)
def test_ple_export_metadata_single_plane_encodings(
    tmp_path, quant_mode, expected_encoding, expected_global_scale, scale_tensor
):
    from ignition.preparation.runtime_core import FileSource

    g = QWEN4_35B_GEOMETRY
    geometry = SimpleNamespace(
        multipliers=(13, 17, 19, 23),
        prime_sizes=(29, 31, 37, 41),
        table_offsets=(0, 29, 60, 97),
    )
    layout = SimpleNamespace(
        weight_shape=(g.ple_table_rows, g.ple_embedding_width if quant_mode == "fp8_e4m3_per_tensor" else g.ple_embedding_width * 2),
        caps=SimpleNamespace(
            eos_token_id=248044,
            quant_mode=quant_mode,
            tp_size=1,
            embedding_dim=g.ple_embed_dim,
            head_count=16,
        ),
        geometry=geometry,
    )
    shard = tmp_path / "weights-0"
    shard.write_bytes(bytes(128))
    sources = ((FileSource(shard, 16, 64),),)
    table = PLETable(
        dict(vocab_size=248320, ngram_size=3, heads_per_ngram=2),
        layout,
        None,
        scale_tensor,
        None,
        None,
        None,
        None,
        None,
        sources,
        expected_global_scale,
    )
    metadata = table.export_metadata()
    stored = metadata["tables"][0]
    assert stored["encoding"] == expected_encoding
    assert stored["rows"] == g.ple_table_rows
    assert stored["embedding_width"] == g.ple_embedding_width
    assert stored["scale_block"] == 0
    assert stored["global_scale"] == pytest.approx(expected_global_scale)
    assert "scales" not in stored
    assert stored["weights"] == [dict(path=str(shard), offset=16, nbytes=64)]


def test_qwen4_35b_recipe_sampling_defaults_and_ranges():
    defaults = QWEN4_35B_RECIPE.sampling_defaults
    assert defaults.temperature == 1.0
    assert defaults.top_p == 0.95
    assert defaults.top_k == 20
    assert defaults.presence_penalty == 0.0
    pp_range = defaults.ranges["presence_penalty"]
    assert (pp_range.min, pp_range.max) == (0.0, 1.5)
    by_alias = {ckpt.alias: ckpt for ckpt in QWEN4_35B_RECIPE.checkpoints}
    assert set(by_alias) == {"qwen4-35b-a3b", "qwen4-35b-a3b-mxfp8", "qwen4-35b-a3b-hybrid"}
    assert by_alias["qwen4-35b-a3b"].repository == "local-inference-lab/Qwen4-35B-A3B-NVFP4"
    assert by_alias["qwen4-35b-a3b"].revision == "42496ec4a707b56858943534cf3cd5b5aab93f15"
    assert by_alias["qwen4-35b-a3b-mxfp8"].repository == "eidonix/Qwen4-35B-A3B-MXFP8"
    assert by_alias["qwen4-35b-a3b-mxfp8"].revision == "f1feaf4809b74ff9cb0e1db87f6946a115f4b3d5"
    assert by_alias["qwen4-35b-a3b-hybrid"].repository == "eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid"
    assert by_alias["qwen4-35b-a3b-hybrid"].revision == "4590c68c1b492faeb5385458e517aa9746225192"


def test_expected_tensors_for_mixed_mxfp8_nvfp4_qwen4_layout():
    quant = _lil_qwen4_quantization()
    quant["model.language_model.layers.1.mlp.experts"] = {"quant_algo": "MXFP8", "group_size": 32}
    quant["model.language_model.layers.7.self_attn.q_proj"] = {"quant_algo": "MXFP8", "group_size": 32}
    quant[f"{PLE_PREFIX}.ngram_embedding"] = {"quant_algo": "NVFP4", "group_size": 16}
    tensors = {name: (dtype, shape) for name, dtype, shape in expected_tensors(quant, QWEN4_35B_GEOMETRY)}
    assert tensors["model.language_model.layers.1.mlp.experts.0.gate_proj.weight"] == ("F8_E4M3", (512, 2048))
    assert tensors["model.language_model.layers.1.mlp.experts.0.gate_proj.weight_scale"] == ("U8", (512, 64))
    assert tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"] == ("U8", (512, 1024))
    assert tensors["model.language_model.layers.7.self_attn.q_proj.weight"] == ("F8_E4M3", (8192, 2048))
    assert tensors["model.language_model.layers.7.self_attn.q_proj.weight_scale"] == ("U8", (8192, 64))
    assert tensors["model.language_model.layers.3.self_attn.q_proj.weight"] == ("BF16", (8192, 2048))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.shard_0.weight"] == ("U8", (1_250_028, 64))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.shard_0.weight_scale"] == ("F8_E4M3", (1_250_028, 8))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.weight_scale_2"] == ("F32", (1,))


def test_linear_format_allows_calibrated_kv_scales_on_bf16_projections():
    loader = DirectWeightLoader.__new__(DirectWeightLoader)
    loader.quantization = {}
    loader._sources = {
        "model.language_model.layers.3.self_attn.k_proj.weight": SimpleNamespace(dtype=torch.bfloat16, ndim=2),
        "model.language_model.layers.3.self_attn.k_proj.k_scale": SimpleNamespace(dtype=torch.float32, ndim=0),
        "model.language_model.layers.3.self_attn.v_proj.weight": SimpleNamespace(dtype=torch.bfloat16, ndim=2),
        "model.language_model.layers.3.self_attn.v_proj.v_scale": SimpleNamespace(dtype=torch.float32, ndim=0),
    }
    assert loader.linear_format("model.language_model.layers.3.self_attn.k_proj") == "bfloat16"
    assert loader.linear_format("model.language_model.layers.3.self_attn.v_proj") == "bfloat16"


@CUDA
def test_load_bf16_experts_as_nvfp4_fused_3d_gate_up_parity(tmp_path):
    from b12x.moe import fused_moe as moe
    from safetensors.torch import save_file

    device = torch.device("cuda:0")
    torch.manual_seed(0)
    num_experts, intermediate, hidden = 4, 256, 256
    gate = torch.randn((num_experts, intermediate, hidden), dtype=torch.bfloat16) * 0.25
    up = torch.randn((num_experts, intermediate, hidden), dtype=torch.bfloat16) * 0.25
    down = torch.randn((num_experts, hidden, intermediate), dtype=torch.bfloat16) * 0.25
    # Transformers Qwen4ExpTextExperts packs gate in [:I] and up in [I:].
    gate_up = torch.cat((gate, up), dim=1).contiguous()

    shard_name = "mtp.safetensors"
    shard_path = tmp_path / shard_name
    save_file(
        {
            "mtp.layers.0.mlp.experts.gate_up_proj": gate_up,
            "mtp.layers.0.mlp.experts.down_proj": down,
        },
        str(shard_path),
    )
    import json
    import struct

    raw = shard_path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    data_start = 8 + header_len
    records = {
        name: SimpleNamespace(
            shard=shard_name,
            dtype=meta["dtype"],
            shape=tuple(meta["shape"]),
            offset=data_start + meta["data_offsets"][0],
            nbytes=meta["data_offsets"][1] - meta["data_offsets"][0],
        )
        for name, meta in header.items()
        if name != "__metadata__"
    }
    manifest = SimpleNamespace(snapshot=tmp_path, tensors=records, shards=(shard_name,), index_path=None)

    with DirectWeightLoader(manifest, device) as loader:
        packed = loader.load_bf16_experts_as_nvfp4(
            "mtp.layers.0.mlp.experts",
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
        )
    assert packed.num_experts == num_experts
    assert packed.hidden_size == hidden
    assert packed.intermediate_size == intermediate
    assert packed.w1_fp4.nbytes == num_experts * 2 * intermediate * (hidden // 2)
    assert packed.w2_fp4.nbytes == num_experts * hidden * (intermediate // 2)

    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    x = torch.randn((4, hidden), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0], [1], [2], [3]], dtype=torch.int32, device=device)
    topk_weights = torch.ones((4, 1), dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    with preparation_session(device=device, checkpoint="test-qwen4-35b-mtp") as session:
        routed = PreparedRoutedExperts(
            x, packed, topk_ids, topk_weights, out, session=session, name="test.mtp_experts"
        )
        session.tune()
    routed()
    torch.cuda.synchronize(device)

    # Compare each token's output against canonical BF16 F.silu(gate(x)) * up(x) @ down.T.
    for e in range(num_experts):
        xe = x[e : e + 1]
        ref = F.linear(F.silu(F.linear(xe, gate[e].to(device))) * F.linear(xe, up[e].to(device)), down[e].to(device))
        swapped = F.linear(F.silu(F.linear(xe, up[e].to(device))) * F.linear(xe, gate[e].to(device)), down[e].to(device))
        cos = F.cosine_similarity(out[e : e + 1].float().flatten(), ref.float().flatten(), dim=0).item()
        cos_swapped = F.cosine_similarity(out[e : e + 1].float().flatten(), swapped.float().flatten(), dim=0).item()
        assert cos > 0.97, f"expert {e} cosine {cos:.4f} too low (gate/up swap or scale error)"
        assert cos > cos_swapped + 0.15, f"expert {e} cosine {cos:.4f} not clearly above swapped {cos_swapped:.4f}"
