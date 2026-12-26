# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU verification tests for Ling-3.3-Flash (bailing33) recipe and quantizer."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch

import hyperflare_recipes.components.image_specs as image_specs
from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch
from hyperflare_recipes.components.parallel import TensorParallelShard
import hyperflare_recipes.recipes as recipe_registry
from hyperflare_recipes.recipes.bailing33.config import (
    Bailing33Config,
    EXPECTED_CSA_LAYERS,
)
from hyperflare_recipes.recipes.bailing33.contract import (
    BAILING_IMAGE_LAYOUT,
    BAILING_IMAGE_PREPARATION,
    CSA_INDEX_RECORD_BYTES,
    CSA_LATENT_RECORD_BYTES,
    FRONTEND,
    IMAGE_TOKEN_ID,
    VOCABULARY,
    checkpoint_encoding,
    prepare as prepare_contract,
)
from hyperflare_recipes.recipes.bailing33.dspark_config import BailingDSparkConfig
from hyperflare_recipes.recipes.bailing33.indexer import compute_bailing_mrope_cos_sin
from hyperflare_recipes.recipes.bailing33.mla import (
    decode_bailing_mla_record,
    write_bailing_mla_cache,
)
from hyperflare_recipes.recipes.bailing33.pool import ContinuationPool, continuation_layout
from hyperflare_recipes.recipes.bailing33.bootstrap import (
    PreparationConfig,
    compute_roce_gather_bytes,
)
from hyperflare_recipes.recipes.bailing33.weights import (
    BailingWeightLoader,
    dequantize_block_fp8,
    resolve_mxfp4_expert_activation_mode,
    resolve_scale_compression,
)
from ignition.preparation import contract as c
from ignition.preparation import frontend as frontend_mod
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

_SCRATCH_CANDIDATES = (
    *(
        (Path(os.environ["LING33_SCRATCH_DIR"]),)
        if os.environ.get("LING33_SCRATCH_DIR")
        else ()
    ),
    Path("/scratch/ling33"),
)
SCRATCH_DIR = next((p for p in _SCRATCH_CANDIDATES if p.is_dir()), _SCRATCH_CANDIDATES[0])

_QUANTIZER_CANDIDATES = (
    *(
        (Path(os.environ["LING33_QUANTIZER_PATH"]),)
        if os.environ.get("LING33_QUANTIZER_PATH")
        else ()
    ),
    Path("/camp/scripts/quantize_bailing33.py"),
)
_QUANTIZER_PATH = next((p for p in _QUANTIZER_CANDIDATES if p.is_file()), _QUANTIZER_CANDIDATES[-1])


def _load_quantizer_module():
    spec = importlib.util.spec_from_file_location("quantize_bailing33", _QUANTIZER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_real_config_dict() -> dict:
    path = SCRATCH_DIR / "config.json"
    if not path.is_file():
        pytest.skip(f"real Ling-3.3-flash config.json not mounted at {path}")
    return json.loads(path.read_text())


def _load_real_dspark_config_dict() -> dict:
    path = SCRATCH_DIR / "dspark_config.json"
    if not path.is_file():
        pytest.skip(f"real Ling-3.3-flash dspark_config.json not mounted at {path}")
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# 1. Config & DSpark config validation against real checkpoint artifacts
# ---------------------------------------------------------------------------


def test_bailing33_config_validates_real_checkpoint_json():
    raw = _load_real_config_dict()
    cfg = Bailing33Config.from_dict(raw)
    assert cfg.num_hidden_layers == 72
    assert cfg.hidden_size == 4096
    assert cfg.first_k_dense_replace == 4
    assert cfg.intermediate_size == 10240
    assert cfg.moe_intermediate_size == 1280
    assert cfg.num_experts == 512
    assert cfg.num_experts_per_tok == 8
    assert cfg.n_group == 8
    assert cfg.topk_group == 4
    assert cfg.routed_scaling_factor == 2.5
    assert cfg.vocab_size == 157184
    assert cfg.mrope_section == (8, 12, 12)
    assert cfg.csa_layers == EXPECTED_CSA_LAYERS
    assert len(cfg.csa_layers) == 9
    assert len(cfg.kda_layers) == 63
    assert cfg.expert_format == "block_fp8"
    assert cfg.mla_softmax_scale == pytest.approx(192**-0.5)

    for layer in range(72):
        assert cfg.is_dense_mlp(layer) == (layer < 4)
        if layer < 64:
            assert cfg.expert_swiglu_limit(layer) is None
            assert cfg.expert_swiglu_clamp_after_silu(layer) is False
            assert math.isinf(cfg.shared_expert_swiglu_limit(layer))
            assert cfg.shared_expert_clamp_after_silu(layer) is False
        else:
            assert cfg.expert_swiglu_limit(layer) == 10.0
            assert cfg.expert_swiglu_clamp_after_silu(layer) is True
            assert cfg.shared_expert_swiglu_limit(layer) == 10.0
            assert cfg.shared_expert_clamp_after_silu(layer) is True


def test_bailing33_config_rejects_invalid_variants():
    raw = _load_real_config_dict()

    bad_limit = deepcopy(raw)
    bad_limit["text_config"]["expert_swiglu_limit_list"][63] = 10
    with pytest.raises(ValueError, match="expert_swiglu_limit_list"):
        Bailing33Config.from_dict(bad_limit)

    bad_group = deepcopy(raw)
    bad_group["text_config"]["n_group"] = 4
    with pytest.raises(ValueError, match="n_group"):
        Bailing33Config.from_dict(bad_group)

    no_vision = deepcopy(raw)
    del no_vision["vision_config"]
    with pytest.raises(ValueError, match="vision_config"):
        Bailing33Config.from_dict(no_vision)

    bad_quant = deepcopy(raw)
    bad_quant["quantization_config"]["store_dtype"] = "int3_mystery"
    with pytest.raises(ValueError, match="store_dtype"):
        Bailing33Config.from_dict(bad_quant)


def test_bailing_dspark_config_validates_real_json():
    raw_target = _load_real_config_dict()
    raw_dspark = _load_real_dspark_config_dict()
    target = Bailing33Config.from_dict(raw_target)
    draft = BailingDSparkConfig.from_dict(raw_dspark, target.text)
    assert draft.num_hidden_layers == 3
    assert draft.num_attention_heads == 64
    assert draft.target_layer_ids == (55, 63, 71)
    assert draft.auxiliary_layers == (56, 64, 72)
    assert draft.block_size == 5
    assert draft.mask_token_id == 156894
    assert draft.markov_rank == 256
    assert draft.swa_window_size == 2048
    assert draft.num_experts == 128
    assert draft.num_experts_per_tok == 4
    for world in (1, 2, 4, 8):
        draft.validate_shard(TensorParallelShard(0, world))


# ---------------------------------------------------------------------------
# 2. TP1/TP2/TP4/TP8 sharding math, kv_a BF16 dequant, and SwiGLU activation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
@pytest.mark.parametrize("store_dtype", ["mxfp4", "nvfp4", "mxfp8"])
def test_tp_sharding_and_shared_expert_alignment(world_size, store_dtype):
    raw = deepcopy(_load_real_config_dict())
    raw["quantization_config"]["store_dtype"] = store_dtype
    raw["quantization_config"]["expert_block_size"] = 16 if store_dtype == "nvfp4" else 32
    cfg = Bailing33Config.from_dict(raw)
    assert cfg.expert_format == store_dtype

    for rank in range(world_size):
        shard = TensorParallelShard(rank, world_size)
        cfg.validate_shard(shard)
        # TP1 (1280) and TP2 (640) keep native Block-FP8 shared experts; TP4 (320) and TP8 (160) dequant to BF16.
        assert cfg.shared_expert_uses_block_fp8(shard) == (world_size in (1, 2))
        assert cfg.num_attention_heads // world_size == 64 // world_size
        assert cfg.moe_intermediate_size // world_size == 1280 // world_size
        assert (cfg.moe_intermediate_size // world_size) % (16 if store_dtype == "nvfp4" else 32) == 0


def test_kv_a_proj_with_mqa_block_fp8_dequantization():
    torch.manual_seed(42)
    # Real shape [576, 4096]: 576 % 128 == 64, so weight_scale_inv is [5, 32] FP32.
    ref = torch.randn((576, 4096), dtype=torch.float32) * 0.25
    # Encode into 128x128 Block-FP8 cleanly.
    padded = torch.zeros((640, 4096), dtype=torch.float32)
    padded[:576] = ref
    blocks = padded.view(5, 128, 32, 128).permute(0, 2, 1, 3)
    amax = blocks.abs().amax(dim=(-2, -1))
    scale_inv = (amax / 448.0).clamp_min(1e-6)
    q = (padded / scale_inv.repeat_interleave(128, 0).repeat_interleave(128, 1))[:576].clamp(-448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    deq = dequantize_block_fp8(q, scale_inv)
    assert deq.shape == (576, 4096)
    assert deq.dtype == torch.bfloat16
    assert torch.isfinite(deq).all()
    sig = float(ref.to(torch.float64).square().sum())
    err = float((ref - deq.to(torch.float32)).to(torch.float64).square().sum())
    sqnr = 10.0 * math.log10(sig / err)
    assert sqnr > 30.0


def test_mxfp4_swiglu_clamp_after_silu_activation_resolution():
    assert resolve_mxfp4_expert_activation_mode(swiglu_limit=None, swiglu_clamp_after_silu=False) == "a8"
    # On layers 64..71 (limit=10.0, clamp_after_silu=True), Lane B's planning.py unlocks ActivationMode.A8.
    mode_l64 = resolve_mxfp4_expert_activation_mode(swiglu_limit=10.0, swiglu_clamp_after_silu=True)
    assert mode_l64 == "a8"


def test_sm121_inline_csf_and_roce_tp4_orbit_configuration():
    # SM121 (DGX Spark GB10, capability (12, 1)) defaults to inline CSF for MXFP4 & NVFP4.
    assert resolve_scale_compression("auto", capability=(12, 1), expert_format="mxfp4") == "csf"
    assert resolve_scale_compression("auto", capability=(12, 1), expert_format="nvfp4") == "csf"
    assert resolve_scale_compression("auto", capability=(12, 1), expert_format="mxfp8") is None
    assert resolve_scale_compression("none", capability=(12, 1), expert_format="mxfp4") is None
    assert resolve_scale_compression("auto", capability=(8, 9), expert_format="mxfp4") is None
    assert resolve_scale_compression("csf", capability=(12, 0), expert_format="nvfp4") == "csf"

    # Multi-host 4x DGX Spark RoCEv2 Orbit PreparationConfig validation & gather buffer sizing.
    from hyperflare_recipes.recipes.bailing33.recipe import RECIPE

    roce_params = replace(RECIPE.parameters, max_concurrency=4, speculation=None, roce_ring=True, roce_chain=False)
    cfg = PreparationConfig(
        parameters=roce_params,
        devices=(0, 0, 0, 0),
        hosts=("node0", "node1", "node2", "node3"),
        scale_compression="auto",
    )
    assert cfg.roce_ring is True
    assert cfg.roce_chain is False
    assert cfg.token_capacity >= 4096
    gather_bytes = compute_roce_gather_bytes(4, cfg.request_capacity, context_parallel=False)
    assert gather_bytes == cfg.request_capacity * (VOCABULARY // 4) * 2
    gather_cp = compute_roce_gather_bytes(4, cfg.request_capacity, context_parallel=True)
    assert gather_cp >= gather_bytes

    # Verify SM121 TP4 CSF checkpoint budgets stay ~74 GiB/rank (< 80 GiB/rank on 128 GiB UMA).
    by_alias = {ckpt.alias: ckpt for ckpt in RECIPE.checkpoints}
    for alias in ("ling-3.3-flash-mxfp4", "ling-3.3-flash-nvfp4"):
        csf_total = by_alias[alias].scale_compressed_device_bytes["csf"]
        per_rank_gib = csf_total / (4 * (1024**3))
        assert 65.0 <= per_rank_gib <= 76.0, f"{alias} TP4 CSF per-rank GiB out of expected range: {per_rank_gib}"


# ---------------------------------------------------------------------------
# 3. BAILING_IMAGE_SPEC, Contract, Codec Layout, ContinuationPool, MLA & MRoPE
# ---------------------------------------------------------------------------


def test_bailing_image_spec_matches_real_preprocessor_and_config(monkeypatch):
    raw = _load_real_config_dict()
    preproc_path = SCRATCH_DIR / "preprocessor_config.json"
    if not preproc_path.is_file():
        pytest.skip("real preprocessor_config.json not mounted")
    preproc = json.loads(preproc_path.read_text())

    # Allow test to pass both before and after Lane A registers "bailing" in wt-inf IMAGE_PROFILES.
    if "bailing" not in frontend_mod.IMAGE_PROFILES:
        monkeypatch.setattr(frontend_mod, "IMAGE_PROFILES", frontend_mod.IMAGE_PROFILES | {"bailing"})
        monkeypatch.setattr(image_specs, "IMAGE_PROFILES", frontend_mod.IMAGE_PROFILES)

    spec = image_specs.BAILING_IMAGE_SPEC
    assert spec.profile == "bailing"
    assert spec.model_fields["model_type"] == raw["model_type"] == "bailing_moe_v3_vl"
    assert spec.model_fields["image_token_id"] == raw["image_token_id"] == 157157
    assert spec.model_fields["video_token_id"] == raw["video_token_id"] == 156909
    for key, expected in spec.image_processor_fields.items():
        assert preproc[key] == expected, f"mismatch on preprocessor_config.{key}"
    for key, expected in spec.vision_fields.items():
        assert raw["vision_config"][key] == expected, f"mismatch on vision_config.{key}"
    # Validate end-to-end through Lane A's real ignition.preparation.frontend.image_settings validator!
    wire_image = frontend_mod.image_settings(preproc, raw, spec)
    assert wire_image == {
        "bailing": {
            "min_pixels": 4096,
            "max_pixels": 4194304,
            "position_side": 48,
            "image_token_id": 157157,
            "video_token_id": 156909,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
        }
    }


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_bailing33_continuation_pool_and_codec_layout(world_size):
    cfg = Bailing33Config.from_dict(_load_real_config_dict())
    layout = continuation_layout(cfg.layer_types, world_size, speculative=False)
    # 63 KDA * 2 + 9 CSA * 4 + 3 scalars (last_hidden, consumed_tokens, mrope_position_delta) = 165 regions.
    assert len(layout.regions) == 63 * 2 + 9 * 4 + 3
    assert layout.row_bytes % 256 == 0

    pool = ContinuationPool.allocate(("linear_attention", "indexed_attention"), world_size, 4, 2, "cpu")
    delta, mla = pool.decoder.layers
    assert delta.recurrent.shape == (4, 64 // world_size, 128, 128)
    assert delta.convolution.shape == (4, 3 * (64 // world_size) * 128, 3)
    assert mla.cache.shape == (8, 64, CSA_LATENT_RECORD_BYTES)
    assert mla.index.cache.shape == (2, 64, CSA_INDEX_RECORD_BYTES)
    assert mla.index.tail.shape == (4, 2, 4, 128)
    assert mla.index.tail_positions.shape == (4, 3, 4)

    buffers = {}
    regions = [
        c.history_region(buffers, "cache.1.latent", mla.cache.view(2, 4, 64, CSA_LATENT_RECORD_BYTES), wire.PAGED_LATENT),
        c.history_region(buffers, "cache.1.index", mla.index.cache, wire.PAGED_LATENT),
    ]
    contract_dict = prepare_contract(
        signatures={},
        buffers=buffers,
        pool=pool,
        page_tokens=256,
        draft_lag=None,
        regions=regions,
    )
    assert contract_dict["vocabulary"] == VOCABULARY == 157184
    assert FRONTEND["assistant_marker"] == "<role>ASSISTANT</role>"
    assert FRONTEND["reasoning"]["kind"] == wire.THINK_TAGS
    assert FRONTEND["reasoning"]["open"] == "<think>"
    assert FRONTEND["reasoning"]["close"] == "</think>"
    assert FRONTEND["reasoning"]["terminal_markers"] == ["<tool_call>"]
    assert FRONTEND["message_end_markers"] == [
        "<|role_end|>",
        "<role>HUMAN</role>",
        "<role>SYSTEM</role>",
        "<role>OBSERVATION</role>",
    ]
    assert FRONTEND["prefix_boundary"]["required_start"] == "<role>SYSTEM</role>"
    assert FRONTEND["prefix_boundary"]["required_marker"] == "<|role_end|>"
    assert BAILING_IMAGE_PREPARATION == 13
    assert BAILING_IMAGE_LAYOUT == 12
    assert IMAGE_TOKEN_ID == 157157

    proto = ParseDict(contract_dict, wire.ModelContract())
    by_offset = {(f.buffer, f.offset): (f.length, f.encoding) for f in proto.cache.codec_layout.fields}
    assert by_offset[("cache.1.latent", 0)] == (4 * 64 * 656, int(c.CodecEncoding.BYTES))
    assert by_offset[("cache.1.index", 0)] == (64 * 132, int(c.CodecEncoding.INDEX_132))
    assert checkpoint_encoding("draft.0.latent", torch.bfloat16, (2, 64, 576)) == c.CodecEncoding.LATENT_576


def test_mla_656b_cache_write_and_decode_roundtrip():
    torch.manual_seed(7)
    kv_nope = torch.randn((5, 512), dtype=torch.bfloat16) * 0.5
    kv_rope = torch.randn((5, 64), dtype=torch.bfloat16) * 0.5
    cache = torch.zeros((2, 64, CSA_LATENT_RECORD_BYTES), dtype=torch.uint8)
    slots = torch.tensor([0, 1, 63, 64, -1], dtype=torch.int64)
    write_bailing_mla_cache(kv_nope, kv_rope, cache, slots)

    for idx, slot in enumerate((0, 1, 63, 64)):
        rec = cache[slot // 64, slot % 64]
        rec_nope, rec_rope = decode_bailing_mla_record(rec)
        # RoPE is stored verbatim in BF16.
        assert torch.equal(rec_rope.to(torch.bfloat16), kv_rope[idx])
        # NoPE E4M3 block-128 quantization preserves > 30 dB SQNR (theoretical 3-bit mantissa ~31-32 dB).
        ref = kv_nope[idx].float()
        sqnr = 10.0 * math.log10(float(ref.square().sum()) / float((ref - rec_nope).square().sum()))
        assert sqnr > 30.0
    # Slot -1 must remain untouched zeros.
    assert int(cache[1, 1].count_nonzero()) == 0


def test_mrope_3d_cos_sin_interleave_geometry():
    # Include negative spatial H/W coordinates (centered 3D MRoPE for early images); temporal T >= 0 is active.
    pos_3d = torch.tensor(
        [
            [0, 1, 1, 2],   # T (>= 0 for active tokens)
            [0, -2, -1, 2], # H (signed, may be negative)
            [0, -1, 1, -2], # W (signed, may be negative)
        ],
        dtype=torch.int64,
    )
    cos, sin = compute_bailing_mrope_cos_sin(pos_3d, rotary_dim=64, mrope_section=(8, 12, 12))
    assert cos.shape == (4, 64)
    assert sin.shape == (4, 64)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    # First 32 and second 32 halves are identical (duplicated for rotate_half).
    assert torch.equal(cos[:, :32], cos[:, 32:])
    assert torch.equal(sin[:, :32], sin[:, 32:])
    # Position (0,0,0) has cos=1, sin=0 everywhere.
    assert torch.allclose(cos[0].float(), torch.ones(64), atol=1e-2)
    assert torch.allclose(sin[0].float(), torch.zeros(64), atol=1e-2)
    # Negative spatial H/W (token 1: H=-2, W=-1) must produce negative sin on H/W channels (not clamped to 0!).
    assert float(sin[1, 0]) < 0.0 and float(sin[1, 1]) < 0.0


def test_cross_lane_bailing_pool_and_mla_mrope_interface_contract():
    """Verify exact cross-lane call signatures against Lane B's bailing_pool & mla_mrope on CPU."""
    from b12x.attention.dsa_indexer import bailing_pool
    from b12x.attention.mla_mrope import apply_bailing_mrope_interleave
    from b12x.moe import fused_moe
    from hyperflare_recipes.recipes.bailing33.indexer import bailing_inv_freq

    # 1. Lane B RouteTopKInvocation natively supports num_groups=8, topk_group=4.
    inv = fused_moe.RouteTopKInvocation(
        num_tokens=4,
        num_experts=512,
        top_k=8,
        logits_dtype="float32",
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        has_correction_bias=True,
        num_groups=8,
        topk_group=4,
    )
    assert inv.num_groups == 8 and inv.topk_group == 4

    # 2. Lane B apply_bailing_mrope_interleave rotates (q_pe, k_pe) in one call on CPU, incl. negative H/W.
    inv_freq = bailing_inv_freq(rotary_dim=64, theta=20_000_000.0, device="cpu")
    pos_3d = torch.tensor([[0, 1, 2, 3], [-2, -1, 0, 1], [-1, 0, -2, 1]], dtype=torch.int64)
    q_pe = torch.randn((4, 16, 64), dtype=torch.bfloat16)
    k_pe = torch.randn((4, 1, 64), dtype=torch.bfloat16)
    q_rot, k_rot = apply_bailing_mrope_interleave(q_pe, k_pe, pos_3d, inv_freq, mrope_section=(8, 12, 12))
    assert q_rot.shape == (4, 16, 64) and k_rot.shape == (4, 1, 64)
    assert torch.isfinite(q_rot).all() and torch.isfinite(k_rot).all()

    # 3. Lane B bailing_pool_reference & bailing_quantize_queries_reference match our exact 14-arg / 6-arg contract.
    q_idx = torch.randn((4, 32, 128), dtype=torch.bfloat16)
    w_idx = torch.randn((4, 32), dtype=torch.float32)
    q_fp8, q_sc, w_sc = bailing_pool.bailing_quantize_queries_reference(
        q_idx, pos_3d, inv_freq, w_idx, mrope_section=(8, 12, 12)
    )
    assert q_fp8.shape == (4, 32, 128) and q_fp8.dtype == torch.float8_e4m3fn
    assert q_sc.shape == (4, 32) and w_sc.shape == (4, 32)

    cache = torch.zeros((2, 64, 132), dtype=torch.uint8)
    tail = torch.zeros((2, 2, 4, 128), dtype=torch.bfloat16)
    tail_pos = torch.zeros((2, 3, 4), dtype=torch.int64)
    out_cache, out_tail, out_tail_pos = bailing_pool.bailing_pool_reference(
        cache,
        tail,
        tail_pos,
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([0, 4], dtype=torch.int32),
        torch.randn((4, 128), dtype=torch.bfloat16),
        torch.randn((4, 128), dtype=torch.bfloat16),
        torch.zeros((4, 128), dtype=torch.bfloat16),
        torch.ones((128,), dtype=torch.bfloat16),
        torch.zeros((128,), dtype=torch.bfloat16),
        inv_freq,
        torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        pos_3d,
        k_norm_eps=1e-6,
        mrope_section=(8, 12, 12),
    )
    assert out_cache.shape == (2, 64, 132) and int(out_cache[0, 0].count_nonzero()) > 0
    assert out_tail.shape == (2, 2, 4, 128) and out_tail_pos.shape == (2, 3, 4)


# ---------------------------------------------------------------------------
# 4. Shared PreparedRouter grouped routing (num_groups=8, topk_group=4)
# ---------------------------------------------------------------------------


def test_prepared_router_grouped_routing_validation_and_forwarding(monkeypatch):
    from b12x.moe import fused_moe

    captured = {}

    @dataclass(frozen=True)
    class FakeRouteTopKInvocation:
        num_tokens: int
        num_experts: int
        top_k: int
        logits_dtype: str
        score_func: str
        renormalize: bool
        routed_scaling_factor: float
        has_correction_bias: bool
        has_image_correction_bias: bool
        has_image_mask: bool
        has_valid_tokens: bool
        logits_row_stride: int
        topk_row_stride: int
        ids_row_stride: int
        weights_row_stride: int
        num_groups: int = 1
        topk_group: int = 1

    class FakePlan:
        def __init__(self, query):
            self.query = query

        def request(self, *, name, prepare_call):
            return SimpleNamespace(name=name, prepare_call=prepare_call)

    class FakeSession:
        prime = False

        def declare(self, reqs):
            captured["declared"] = reqs

    def fake_plan_route_topk(inv):
        captured["invocation"] = inv
        return FakePlan(inv)

    monkeypatch.setattr(fused_moe, "RouteTopKInvocation", FakeRouteTopKInvocation)
    monkeypatch.setattr(fused_moe, "plan_route_topk", fake_plan_route_topk)
    monkeypatch.setattr("hyperflare_recipes.components.moe.declare", lambda session, reqs: session.declare(reqs))

    logits = torch.zeros((4, 512), dtype=torch.float32)
    scratch = RouterScratch.allocate(4, "cpu", experts=512, top_k=8)
    bias = torch.zeros(512, dtype=torch.float32)

    router = PreparedRouter(
        logits,
        scratch,
        session=FakeSession(),
        name="bailing.route",
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        correction_bias=bias,
        num_groups=8,
        topk_group=4,
    )
    assert router.num_groups == 8
    assert router.topk_group == 4
    assert captured["invocation"].num_groups == 8
    assert captured["invocation"].topk_group == 4
    assert captured["invocation"].score_func == "sigmoid"
    assert captured["invocation"].routed_scaling_factor == 2.5

    # Invalid group configurations must fail loudly.
    with pytest.raises(ValueError, match="group"):
        PreparedRouter(logits, scratch, session=FakeSession(), name="bad1", num_groups=8, topk_group=9)
    with pytest.raises(ValueError, match="group"):
        PreparedRouter(logits, scratch, session=FakeSession(), name="bad2", num_groups=7, topk_group=2)


# ---------------------------------------------------------------------------
# 5. Streaming offline quantizer E2E on synthetic mini Block-FP8 checkpoint
# ---------------------------------------------------------------------------


def _quantize_to_block_fp8(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = mat.shape
    rb = (rows + 127) // 128
    cb = (cols + 127) // 128
    padded = torch.zeros((rb * 128, cb * 128), dtype=torch.float32)
    padded[:rows, :cols] = mat.float()
    blocks = padded.view(rb, 128, cb, 128).permute(0, 2, 1, 3)
    amax = blocks.abs().amax(dim=(-2, -1))
    scale_inv = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax)).to(torch.float32)
    expanded = scale_inv.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:rows, :cols]
    q = (mat.float() / expanded).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale_inv.contiguous()


def _create_mini_bailing_checkpoint(root: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    """Build a 2-shard synthetic mini Block-FP8 bailing_moe_v3_vl checkpoint with vision + KDA + CSA + MoE."""
    torch.manual_seed(1234)
    root.mkdir(parents=True, exist_ok=True)
    H = 256
    DENSE_I = 512
    MOE_I = 128
    NUM_EXPERTS = 4

    config = {
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "image_token_id": 157157,
        "video_token_id": 156909,
        "vision_config": {
            "model_type": "qwen3_moe_vit",
            "depth": 1,
            "hidden_size": 64,
            "disable_merger_proj": True,
        },
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": H,
            "intermediate_size": DENSE_I,
            "moe_intermediate_size": MOE_I,
            "num_experts": NUM_EXPERTS,
            "first_k_dense_replace": 1,
            "layer_group_size": [1, 0],
        },
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
    }
    (root / "config.json").write_text(json.dumps(config, indent=2))
    (root / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|endoftext|>"}))
    (root / "preprocessor_config.json").write_text(json.dumps({"image_processor_type": "BailingMM2ImageProcessor"}))
    (root / "chat_template.jinja").write_text("{{ messages }}")

    shard1: dict[str, torch.Tensor] = {}
    shard2: dict[str, torch.Tensor] = {}

    # Non-expert tensors that MUST be copied bit-for-bit untouched.
    shard1["model.word_embeddings.weight"] = torch.randn((64, H), dtype=torch.bfloat16)
    shard1["model.norm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
    shard1["lm_head.weight"] = torch.randn((64, H), dtype=torch.bfloat16)
    shard1["model.visual.patch_embed.proj.weight"] = torch.randn((64, 3, 2, 16, 16), dtype=torch.bfloat16)
    shard1["model.visual.patch_embed.proj.bias"] = torch.randn((64,), dtype=torch.bfloat16)
    shard1["model.visual.pos_embed.weight"] = torch.randn((16, 64), dtype=torch.bfloat16)
    shard1["model.visual.merger.norm.weight"] = torch.ones((64,), dtype=torch.bfloat16)
    shard1["model.visual.merger.norm.bias"] = torch.zeros((64,), dtype=torch.bfloat16)
    shard1["linear_proj.0.weight"] = torch.randn((H, 256), dtype=torch.bfloat16)
    shard1["linear_proj.0.bias"] = torch.zeros((H,), dtype=torch.bfloat16)
    shard1["linear_proj.2.weight"] = torch.randn((H, H), dtype=torch.bfloat16)
    shard1["linear_proj.2.bias"] = torch.zeros((H,), dtype=torch.bfloat16)

    # Layer 0: KDA + dense MLP (Block-FP8, must be bit-exact untouched).
    shard1["model.layers.0.input_layernorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
    shard1["model.layers.0.post_attention_layernorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
    for proj in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
        q, s = _quantize_to_block_fp8(torch.randn((8192, H)) * 0.2)
        shard1[f"model.layers.0.attention.{proj}.weight"] = q
        shard1[f"model.layers.0.attention.{proj}.weight_scale_inv"] = s
    q, s = _quantize_to_block_fp8(torch.randn((H, 8192)) * 0.2)
    shard1["model.layers.0.attention.o_proj.weight"] = q
    shard1["model.layers.0.attention.o_proj.weight_scale_inv"] = s
    for proj, shape in (("gate_proj", (DENSE_I, H)), ("up_proj", (DENSE_I, H)), ("down_proj", (H, DENSE_I))):
        q, s = _quantize_to_block_fp8(torch.randn(shape) * 0.2)
        shard1[f"model.layers.0.mlp.{proj}.weight"] = q
        shard1[f"model.layers.0.mlp.{proj}.weight_scale_inv"] = s

    # Layer 1: CSA (kv_a_proj_with_mqa [576, H]) + MoE (4 routed experts + shared expert + router).
    shard2["model.layers.1.input_layernorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
    shard2["model.layers.1.post_attention_layernorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
    q, s = _quantize_to_block_fp8(torch.randn((576, H)) * 0.2)
    shard2["model.layers.1.attention.kv_a_proj_with_mqa.weight"] = q
    shard2["model.layers.1.attention.kv_a_proj_with_mqa.weight_scale_inv"] = s
    shard2["model.layers.1.mlp.gate.weight"] = torch.randn((NUM_EXPERTS, H), dtype=torch.bfloat16)
    shard2["model.layers.1.mlp.gate.expert_bias"] = torch.zeros((NUM_EXPERTS,), dtype=torch.float32)
    for proj, shape in (("gate_proj", (MOE_I, H)), ("up_proj", (MOE_I, H)), ("down_proj", (H, MOE_I))):
        q, s = _quantize_to_block_fp8(torch.randn(shape) * 0.2)
        shard2[f"model.layers.1.mlp.shared_experts.{proj}.weight"] = q
        shard2[f"model.layers.1.mlp.shared_experts.{proj}.weight_scale_inv"] = s

    for e in range(NUM_EXPERTS):
        for proj, shape in (("gate_proj", (MOE_I, H)), ("up_proj", (MOE_I, H)), ("down_proj", (H, MOE_I))):
            q, s = _quantize_to_block_fp8(torch.randn(shape) * 0.25)
            shard2[f"model.layers.1.mlp.experts.{e}.{proj}.weight"] = q
            shard2[f"model.layers.1.mlp.experts.{e}.{proj}.weight_scale_inv"] = s

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    save_file(shard1, str(root / s1_name))
    save_file(shard2, str(root / s2_name))

    weight_map = {**{k: s1_name for k in shard1}, **{k: s2_name for k in shard2}}
    total_size = sum(t.numel() * t.element_size() for t in (*shard1.values(), *shard2.values()))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2)
    )
    non_expert_originals = {
        k: v
        for k, v in {**shard1, **shard2}.items()
        if ".mlp.experts." not in k
    }
    return root, non_expert_originals


@pytest.mark.parametrize(
    ("fmt", "min_sqnr_db"),
    [
        ("mxfp4", 15.0),
        ("nvfp4", 17.0),
        ("mxfp8", 30.0),
    ],
)
def test_quantize_bailing33_end_to_end(tmp_path: Path, fmt: str, min_sqnr_db: float):
    quant = _load_quantizer_module()
    src_dir, non_expert_originals = _create_mini_bailing_checkpoint(tmp_path / f"src_{fmt}")
    out_dir = tmp_path / f"out_{fmt}"

    report = quant.quantize_checkpoint(src_dir, out_dir, fmt=fmt, workers=2, resume=True, device="cpu")
    assert report["format"] == fmt
    assert report["shards"] == 2
    assert report["overall"]["tensors"] == 4 * 3  # 4 experts x 3 projections
    assert report["overall"]["sqnr_db"] >= min_sqnr_db
    assert "1" in report["per_layer"]
    assert report["per_layer"]["1"]["sqnr_db"] >= min_sqnr_db
    assert (out_dir / f"quantization_report_{fmt}.json").is_file()
    for aux in ("tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja"):
        assert (out_dir / aux).is_file()

    # Updated config.json preserves vision_config and declares target store_dtype.
    out_cfg = json.loads((out_dir / "config.json").read_text())
    assert out_cfg["vision_config"]["model_type"] == "qwen3_moe_vit"
    assert out_cfg["quantization_config"]["store_dtype"] == fmt
    assert out_cfg["quantization_config"]["expert_block_size"] == (16 if fmt == "nvfp4" else 32)

    # Inspect with Ignition's real IndexedCheckpoint reader + BailingWeightLoader schema validator.
    manifest = inspect_indexed_checkpoint(out_dir)
    schema = {name: (tuple(entry.shape), str(entry.dtype)) for name, entry in manifest.tensors.items()}
    BailingWeightLoader.validate_checkpoint_schema(
        schema,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_experts=4,
        expert_format=fmt,
        layer_group_size=(1, 0),
        first_k_dense_replace=1,
    )

    # Load all output tensors and assert bit-for-bit equality for EVERY non-expert tensor (incl. vision!).
    loaded_out: dict[str, torch.Tensor] = {}
    for shard_name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        with safe_open(str(out_dir / shard_name), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                loaded_out[key] = fh.get_tensor(key)

    for key, orig in non_expert_originals.items():
        assert key in loaded_out, f"missing preserved non-expert tensor {key}"
        out_t = loaded_out[key]
        assert out_t.dtype == orig.dtype and out_t.shape == orig.shape
        assert torch.equal(out_t.view(torch.uint8), orig.view(torch.uint8)), f"non-expert tensor mutated: {key}"

    # Verify zero NaN/Inf, zero 0xFF UE8M0 scales, and NVFP4 shared gate/up weight_scale_2.
    for e in range(4):
        if fmt == "nvfp4":
            g_s2 = loaded_out[f"model.layers.1.mlp.experts.{e}.gate_proj.weight_scale_2"]
            u_s2 = loaded_out[f"model.layers.1.mlp.experts.{e}.up_proj.weight_scale_2"]
            assert torch.equal(g_s2, u_s2), "NVFP4 gate_proj and up_proj must share weight_scale_2"
            assert float(g_s2.item()) > 0.0 and math.isfinite(float(g_s2.item()))
        else:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                sc = loaded_out[f"model.layers.1.mlp.experts.{e}.{proj}.weight_scale"]
                assert not bool((sc == 0xFF).any())

    # Resume check: re-running with resume=True uses cached shard progress and yields identical report stats.
    report_resumed = quant.quantize_checkpoint(src_dir, out_dir, fmt=fmt, workers=1, resume=True, device="cpu")
    assert report_resumed["overall"]["sqnr_db"] == report["overall"]["sqnr_db"]
    assert report_resumed["total_output_bytes"] == report["total_output_bytes"]


# ---------------------------------------------------------------------------
# 6. Recipe registry discovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias", "expected_repo"),
    [
        ("ling-3.3-flash-mxfp4", "/data/models/Ling-3.3-flash-MXFP4"),
        ("ling-3.3-flash-nvfp4", "/data/models/Ling-3.3-flash-NVFP4"),
        ("ling-3.3-flash-mxfp8", "/data/models/Ling-3.3-flash-MXFP8"),
    ],
)
def test_recipe_registry_discovers_ling33_aliases(alias, expected_repo, tmp_path):
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.bailing33.recipe import RECIPE

    all_aliases = recipe_registry.aliases()
    assert alias in all_aliases
    assert "ling-3.3-flash" not in all_aliases  # unservable block_fp8 entry must not be declared
    ckpt = next(c for c in RECIPE.checkpoints if c.alias == alias)
    assert ckpt.repository == expected_repo
    assert ckpt.revision == "local"
    assert RECIPE.name == "bailing33"
    assert RECIPE.served_model_name == "Ling-3.3-Flash"
    assert RECIPE.max_images == 4
    assert RECIPE.parameters.vision is not None
    assert RECIPE.parameters.speculation is not None
    assert RECIPE.parameters.speculation.method == "dspark"
    assert "dspark" in RECIPE.speculative_methods

    # Absent local checkpoint directory raises clean UsageError (matching kimi-k3-mxfp4-csf / qwen4-35b-a3b).
    if not Path(expected_repo).is_dir():
        with pytest.raises(UsageError, match="checkpoint directory is unavailable"):
            recipe_registry.resolve(alias)

    # Any local directory declaring BailingMoeV3VLForConditionalGeneration resolves to bailing33.
    local_dir = tmp_path / alias
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "config.json").write_text(
        json.dumps({"architectures": ["BailingMoeV3VLForConditionalGeneration"]})
    )
    (local_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": ckpt.stored_bytes}})
    )
    resolved = recipe_registry.resolve(str(local_dir))
    assert resolved.recipe is RECIPE
    assert resolved.directory == local_dir.resolve()


# ---------------------------------------------------------------------------
# 7. Wave 1 Audit Verification: Full ModelContract, 3D MRoPE Delta, Bootstrap
#    Signatures, KDA Contiguous Scratch, Vision Graph Safety, 3D Conv1d & Router
# ---------------------------------------------------------------------------


def test_full_model_contract_parse_dict_all_graph_kinds():
    """Verify ParseDict(..., wire.ModelContract()) succeeds across ALL 8 graph kinds with 0 unknown fields."""
    from hyperflare_recipes.recipes.bailing33.batch import BatchInputs
    from hyperflare_recipes.recipes.bailing33.bootstrap import build_graph_input_fields
    from hyperflare_recipes.recipes.bailing33.vision_state import PATCH_CAPACITIES, VisionInputs
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
    from ignition.components.state_transfer import StateCommands
    from ignition.components.vision_state import PrefillVisionInputs
    from ignition.preparation.execution import GraphSignature

    slots = 4
    blocks = 8
    pool = ContinuationPool.allocate(("linear_attention", "indexed_attention"), 4, slots + 2, 2, "cpu")
    requests = DeviceRequestState.allocate("cpu", vocab_size=VOCABULARY, capacity=slots)
    inputs = BatchInputs.allocate(256, blocks, "cpu", capacity=slots, vision=True)
    admission = AdmissionBuffers.allocate("cpu", vocab_size=VOCABULARY, capacity=slots)
    commands = StateCommands.allocate("cpu", capacity=slots)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device="cpu")
    vision_inputs = VisionInputs.allocate("cpu")
    vision_prefill = PrefillVisionInputs.allocate(256, "cpu")
    frame = torch.zeros(1, dtype=torch.int32)
    sequence = torch.zeros(1, dtype=torch.int64)

    # BatchInputs must own prefill_positions (not vision_token_indices); PrefillVisionInputs owns vision fields.
    assert "prefill_positions" in inputs.buffers()
    assert "vision_token_indices" not in inputs.buffers()
    assert set(vision_prefill.buffers()) == {"vision_token_indices", "vision_feature_slot"}

    buffers = dict(
        inputs.buffers(),
        **commands.buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        sampling_grammar_mask=requests.grammar_mask,
        request_pending_token=requests.pending_token,
        frame_index=frame,
        submission_sequence=sequence,
        **completion.buffers(),
        **vision_inputs.buffers(),
        **vision_prefill.buffers(),
    )
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
    admission_fields = tuple(admission.__dataclass_fields__)
    command_fields = tuple(commands.buffers())
    vision_field_names = tuple(vision_inputs.buffers())

    signatures = {
        f"vision{PATCH_CAPACITIES[0]}": GraphSignature(
            "vision",
            1,
            PATCH_CAPACITIES[0],
            build_graph_input_fields(
                forward_inputs, kind="vision", vision_enabled=True, vision_input_fields=vision_field_names
            ),
        ),
        "prefill256": GraphSignature(
            "prefill",
            1,
            256,
            build_graph_input_fields(forward_inputs, kind="prefill", vision_enabled=True),
            speculation_enabled=False,
        ),
        "terminal_prefill256": GraphSignature(
            "terminal_prefill",
            1,
            256,
            build_graph_input_fields(forward_inputs, kind="terminal_prefill", vision_enabled=True),
            speculation_enabled=False,
        ),
        "decode4": GraphSignature(
            "decode",
            4,
            1,
            build_graph_input_fields(forward_inputs, kind="decode", vision_enabled=True),
            speculation_enabled=False,
        ),
        "resume4": GraphSignature(
            "resume",
            4,
            1,
            build_graph_input_fields(forward_inputs, kind="resume", vision_enabled=True),
            speculation_enabled=False,
        ),
    }
    for mode in ("init", "restore", "snapshot"):
        signatures[f"{mode}4"] = GraphSignature(
            mode,
            4,
            1,
            build_graph_input_fields(
                forward_inputs,
                kind=mode,
                vision_enabled=True,
                admission_fields=admission_fields,
                command_fields=command_fields,
            ),
            speculation_enabled=False,
        )

    mla = pool.decoder.layers[1]
    regions = [
        c.history_region(
            buffers, "cache.1.latent", mla.cache.view(2, 4, 64, CSA_LATENT_RECORD_BYTES), wire.PAGED_LATENT, replicated=True
        ),
        c.history_region(buffers, "cache.1.index", mla.index.cache, wire.PAGED_LATENT, replicated=True),
    ]
    contract_dict = prepare_contract(
        signatures,
        buffers,
        pool,
        page_tokens=256,
        draft_lag=None,
        regions=regions,
        image_slots=4,
    )
    # Must parse strictly into wire.ModelContract with zero unknown fields!
    proto = ParseDict(contract_dict, wire.ModelContract())
    assert proto.vocabulary == VOCABULARY == 157184
    assert proto.vision.feature_slots == 4
    assert proto.vision.features_per_request == 16384
    assert proto.vision.max_images == 4
    assert proto.vision.patches_per_feature == 4
    assert proto.vision.patch_features == 0
    assert list(proto.vision.patch_capacities) == [256, 1024, 4096, 16384]
    assert proto.frontend.image_preparation == wire.BAILING_IMAGE_PREPARATION
    assert proto.frontend.image_layout == wire.BAILING_IMAGE_LAYOUT
    assert proto.frontend.position_dimensions == 3
    assert proto.frontend.image_tokens.feature_token == IMAGE_TOKEN_ID

    by_graph = {g.graph: {inp.buffer for inp in g.inputs} for g in proto.graphs}
    assert set(by_graph) == set(signatures)
    for pf in ("prefill256", "terminal_prefill256"):
        assert {"prefill_positions", "vision_token_indices", "vision_feature_slot", "sampling_grammar_mask"} <= by_graph[pf]
    assert {"token_ids", "query_lengths", "prefill_positions"}.isdisjoint(by_graph["decode4"])
    assert "sampling_grammar_mask" in by_graph["decode4"]
    assert "vision_feature_slot" in by_graph[f"vision{PATCH_CAPACITIES[0]}"]
    assert set(vision_inputs.buffers()) <= by_graph[f"vision{PATCH_CAPACITIES[0]}"]
    assert {"request_state_rows", "row_slot_ids", "row_generations", "live_rows", "sampling_grammar_mask"} == by_graph["resume4"]
    for mode in ("init4", "restore4", "snapshot4"):
        assert {"page_tables", *command_fields} <= by_graph[mode]


def _reference_bailing_positions_and_delta(segments: list[tuple[str, int, int]]) -> tuple[torch.Tensor, int]:
    """Exact reference matching ``modeling_bailing_moe_v3_3.py:2165-2220`` & ``helios/.../bailing.rs:155-188``.

    Each segment is ``("text", count, 0)`` or ``("image", llm_grid_h, llm_grid_w)``.
    """
    t_vals, h_vals, w_vals = [], [], []
    current = 0
    for kind, a, b in segments:
        if kind == "text":
            for _ in range(a):
                t_vals.append(current)
                h_vals.append(current)
                w_vals.append(current)
                current += 1
        elif kind == "image":
            h_grid, w_grid = a, b
            h_off = (h_grid - 1) // 2
            w_off = (w_grid - 1) // 2
            for y in range(h_grid):
                for x in range(w_grid):
                    t_vals.append(current)
                    h_vals.append(y - h_off + current)
                    w_vals.append(x - w_off + current)
            current += 1
        else:
            raise ValueError(kind)
    pos_3d = torch.tensor([t_vals, h_vals, w_vals], dtype=torch.int64)
    # modeling_bailing_moe_v3_3.py:2220: llm_positions[0].max() + 1 - len(current_input_ids)
    delta = int(pos_3d[0].max().item()) + 1 - pos_3d.shape[1]
    assert delta == current - pos_3d.shape[1]
    return pos_3d, delta


@pytest.mark.parametrize(
    ("segments", "chunk_sizes"),
    [
        # Case 1: Image at position 0 (negative H/W AND H/W > T), split across image boundary.
        ([("image", 6, 6), ("text", 5, 0)], [10, 26, 5]),
        # Case 2: Text -> wide image (W > T!) -> text -> tall image (H > T!) -> no trailing text, multi-chunk.
        ([("text", 3, 0), ("image", 4, 8), ("text", 4, 0), ("image", 8, 6)], [7, 19, 31, 30]),
        # Case 3: Single-chunk multimodal prompt ending immediately after an image where max(H, W) > max(T).
        ([("text", 2, 0), ("image", 10, 12)], [122]),
        # Case 4: Pure text multi-chunk -> delta must remain 0.
        ([("text", 40, 0)], [16, 16, 8]),
    ],
)
def test_multichunk_multimodal_mrope_position_delta_parity(segments, chunk_sizes):
    """Prove exact numerical parity of multi-chunk prefill -> decode ``mrope_position_delta`` vs HF reference."""
    from hyperflare_recipes.recipes.bailing33.batch import update_mrope_position_delta

    full_pos_3d, expected_final_delta = _reference_bailing_positions_and_delta(segments)
    total_tokens = int(full_pos_3d.shape[1])
    assert sum(chunk_sizes) == total_tokens

    # Confirm our test cases genuinely exercise H/W exceeding T and/or negative H/W!
    if any(k == "image" for k, _, _ in segments):
        assert int(full_pos_3d[1:].max().item()) > int(full_pos_3d[0].max().item()) or int(full_pos_3d[1:].min().item()) < 0

    mrope_delta = torch.full((4, 1), 999, dtype=torch.int64)  # sentinel in unused slots
    slot_idx = 2
    state_slots = torch.tensor([slot_idx], dtype=torch.int64)
    active = torch.tensor([True])

    consumed = 0
    for chunk_len in chunk_sizes:
        # Pad chunk buffer to chunk_len + 5 to verify inactive trailing tokens are ignored.
        cap = chunk_len + 5
        chunk_pos = torch.full((3, cap), 77777, dtype=torch.int64)
        chunk_pos[:, :chunk_len] = full_pos_3d[:, consumed : consumed + chunk_len]
        live = torch.arange(cap) < chunk_len
        update_mrope_position_delta(
            mrope_delta,
            state_slots,
            active,
            positions=torch.tensor([consumed], dtype=torch.int64),
            lengths=torch.tensor([chunk_len], dtype=torch.int32),
            live_token=live,
            pos_3d=chunk_pos,
        )
        consumed += chunk_len
        expected_prefix_delta = int(full_pos_3d[0, :consumed].max().item()) + 1 - consumed
        assert int(mrope_delta[slot_idx, 0].item()) == expected_prefix_delta

    assert int(mrope_delta[slot_idx, 0].item()) == expected_final_delta
    # Untouched sibling slots must keep their sentinel value.
    for other in (0, 1, 3):
        assert int(mrope_delta[other, 0].item()) == 999

    # Inactive row call must NOT overwrite slot_idx's delta.
    update_mrope_position_delta(
        mrope_delta,
        state_slots,
        torch.tensor([False]),
        positions=torch.tensor([consumed], dtype=torch.int64),
        lengths=torch.tensor([0], dtype=torch.int32),
        live_token=torch.zeros(8, dtype=torch.bool),
        pos_3d=torch.full((3, 8), 12345, dtype=torch.int64),
    )
    assert int(mrope_delta[slot_idx, 0].item()) == expected_final_delta

    # Verify decode token positions: linear position = total_tokens + step -> MRoPE pos = max_t + 1 + step.
    max_t = int(full_pos_3d[0].max().item())
    for step in range(4):
        decode_linear = total_tokens + step
        decode_mrope = decode_linear + int(mrope_delta[slot_idx, 0].item())
        assert decode_mrope == max_t + 1 + step


def test_bootstrap_real_ignition_api_signatures_and_vision_state_cpu():
    """Verify bailing33/bootstrap.py uses exact real signatures of Ignition & shared components."""
    import inspect

    from hyperflare_recipes.components.paged_resume import PreparedResume
    from hyperflare_recipes.recipes.bailing33.batch import BatchInputs
    from hyperflare_recipes.recipes.bailing33.decoder import DecoderScratch, PreparedBailingDecoder
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
    from ignition.components.vision_state import PrefillVisionInputs, VisionState
    from ignition.preparation.execution import GraphSignature, PreparedExecution
    from ignition.preparation.model import PreparedModel
    from ignition.preparation.rebuild_manifest import declare_weights
    from ignition.preparation.tuning import RecordedPreparationSession

    # VisionState has no .allocate(); instantiate with real (inputs, prefill, requests, ...).
    assert not hasattr(VisionState, "allocate")
    slots = 4
    requests = DeviceRequestState.allocate("cpu", vocab_size=VOCABULARY, capacity=slots)
    inputs = BatchInputs.allocate(16, 4, "cpu", capacity=slots, vision=True)
    vision_prefill = PrefillVisionInputs.allocate(16, "cpu")
    vision_state = VisionState(
        inputs, vision_prefill, requests, image_token=IMAGE_TOKEN_ID, features=8, hidden=16, image_slots=2
    )
    assert vision_state.arena.shape == (2, 8, 16)

    # Exercise VisionState.validate_prefill and VisionState.inject on CPU.
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 7
    vision_state.generation[0] = 7
    vision_state.count[0] = 2
    vision_prefill.vision_feature_slot[0] = 1
    vision_prefill.vision_token_indices[2] = 0
    vision_prefill.vision_token_indices[3] = 1
    vision_state.arena[1, 0].fill_(3.0)
    vision_state.arena[1, 1].fill_(5.0)
    tokens = torch.full((16,), 42, dtype=torch.int64)
    tokens[2] = IMAGE_TOKEN_ID
    tokens[3] = IMAGE_TOKEN_ID
    assert bool(vision_state.validate_prefill(tokens, torch.tensor([6], dtype=torch.int32)).item())
    emb = torch.zeros((16, 16), dtype=torch.bfloat16)
    vision_state.inject(None, emb)
    assert torch.all(emb[2] == 3.0) and torch.all(emb[3] == 5.0) and torch.all(emb[0] == 0.0)

    # Verify exact Ignition allocation & signature contracts used by bootstrap.py.
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device="cpu")
    assert completion.records.shape == (2, slots, VECTOR_TOKENS_FIELD + 1)
    admission = AdmissionBuffers.allocate("cpu", vocab_size=VOCABULARY, capacity=slots)
    assert admission.admission_slots.shape == (slots,)
    sig = GraphSignature("prefill", 1, 64, ("token_ids", "prefill_positions"), speculation_enabled=False)
    assert (sig.kind, sig.batch_capacity, sig.token_capacity, sig.speculation_enabled) == ("prefill", 1, 64, False)

    # Verify keyword parameters of RecordedPreparationSession, PreparedResume, PreparedModel, declare_weights.
    rps_params = set(inspect.signature(RecordedPreparationSession.__init__).parameters)
    assert {
        "compile_workers",
        "autotune_effort",
        "tuning_replica",
        "native_dense_activations",
        "lock_gpu_clocks",
        "device",
        "checkpoint",
        "forward_namespace",
        "workload_schema",
        "numerical_policy",
        "coordinator",
        "headroom_bytes",
        "benchmark_storage",
    } <= rps_params
    pr_params = set(inspect.signature(PreparedResume.__init__).parameters)
    assert {"rows", "runtime", "vocabulary_runtime", "coordinator", "session", "name", "workspace"} <= pr_params
    pm_params = set().union(
        *(inspect.signature(cls.__init__).parameters for cls in PreparedModel.__mro__ if cls is not object)
    )
    assert {
        "rebuild_weights",
        "device",
        "graphs",
        "buffers",
        "signatures",
        "max_active",
        "grammar_delivery",
        "resources",
        "session",
        "forwards",
        "export_zero_ranges",
        "close_resources",
        "server_config",
        "memory_report",
    } <= pm_params
    dw_params = set(inspect.signature(declare_weights).parameters)
    assert {"roots", "components", "layers"} <= dw_params

    # Verify DecoderScratch.rows() slices cleanly and PreparedBailingDecoder accepts vision & sample.
    shard = TensorParallelShard(0, 4)
    ds = DecoderScratch.allocate(64, 4, "prefill", "cpu", shard=shard, sample_rows=1)
    ds_sub = ds.rows(16, "prefill", sample_rows=1)
    assert ds_sub.hidden.shape == (16, 4096) and ds_sub.selected_hidden.shape == (1, 4096)
    dec_params = set(inspect.signature(PreparedBailingDecoder.__init__).parameters)
    assert {"vision", "sample", "vocabulary_runtime"} <= dec_params


def test_kda_scratch_contiguous_separate_f_and_g_proj_and_vision_and_conv1d_fixes():
    """Verify fused KDA 5-way & CSA 5-way scratch/fusions, Vision prealloc output_rows, 3D conv1d & router."""
    import inspect
    from b12x.attention.mla_mrope import apply_bailing_mrope_interleave
    from b12x.gemm import bf16_gemv
    from flashinfer.triton.norm import rms_norm
    from hyperflare_recipes.recipes.bailing33.indexer import bailing_inv_freq
    from hyperflare_recipes.recipes.bailing33.kda import KDAScratch
    from hyperflare_recipes.recipes.bailing33.mla import MLAScratch
    from hyperflare_recipes.recipes.bailing33.vision import (
        VISION_HEAD_DIM,
        VISION_HIDDEN,
        PreparedBailingVision,
        VisionMetadata,
        build_vision_rotary_embeddings,
    )

    # W3: Fused 5-way KDA scratch uses zero-copy strided views (stride=(5*width, 1)) across all token counts,
    # eliminating 3x .contiguous() split copies (10.57 GB/4k-chunk) while every KDA consumer reads row-strided views.
    for heads in (8, 16, 32, 64):
        width = heads * 128
        sc1 = KDAScratch.allocate(1, heads, "cpu")
        assert sc1.projected_input.shape == (1, 5 * width)
        assert sc1.projected_qkv.is_contiguous() and sc1.raw_g.is_contiguous() and sc1.z.is_contiguous()
        assert sc1.projected_qkv.data_ptr() == sc1.projected_input.data_ptr()

        sc64 = KDAScratch.allocate(64, heads, "cpu")
        assert sc64.projected_input.shape == (64, 5 * width)
        assert sc64.projected_qkv.data_ptr() == sc64.projected_input.data_ptr()
        assert sc64.projected_qkv.stride() == (5 * width, 1)
        assert sc64.raw_g.stride() == (5 * width, 1)
        assert sc64.z.stride() == (5 * width, 1)
        assert sc64.raw_g.data_ptr() != sc64.z.data_ptr()
        sub16 = sc64.rows(16)
        assert sub16.projected_qkv.data_ptr() == sub16.projected_input.data_ptr()
        assert sub16.projected_qkv.stride() == (5 * width, 1)
        assert sub16.raw_g.view(16, heads, 128).stride() == (5 * width, 128, 1)
        assert sub16.z.view(16, heads, 128).stride() == (5 * width, 128, 1)
        sub1 = sc64.rows(1)
        assert sub1.projected_qkv.data_ptr() == sub1.projected_input.data_ptr()
        assert sub1.raw_g.is_contiguous() and sub1.z.is_contiguous()

        # W1-P1-6(c) & (d): Fused 5-way CSA scratch [T, 864 + heads] with zero-copy strided slices.
        mla_sc = MLAScratch.allocate(16, heads, 4, "prefill", "cpu")
        assert mla_sc.csa_input.shape == (16, 864 + heads)
        assert mla_sc.kv_a.shape == (16, 576) and mla_sc.kv_a.stride() == (864 + heads, 1)
        assert mla_sc.head_gates.shape == (16, heads) and mla_sc.head_gates.stride() == (864 + heads, 1)
        assert mla_sc.index.raw_key.shape == (16, 128) and mla_sc.index.raw_key.stride() == (864 + heads, 1)
        assert mla_sc.index.gate.shape == (16, 128) and mla_sc.index.gate.stride() == (864 + heads, 1)
        mla_sub = mla_sc.rows(4, "prefill")
        assert mla_sub.kv_a.stride() == (864 + heads, 1) and mla_sub.index.raw_key.stride() == (864 + heads, 1)

    # W1-P1-6(d): apply_bailing_mrope_interleave writes directly into absorbed[:, :, 512:] from strided slices.
    inv_freq_mla = bailing_inv_freq(rotary_dim=64, theta=20_000_000.0, device="cpu")
    pos_3d = torch.tensor([[0, 1, 2, 3], [-2, -1, 0, 1], [-1, 0, -2, 1]], dtype=torch.int64)
    query_full = torch.randn((4, 16, 192), dtype=torch.bfloat16)
    csa_in = torch.randn((4, 864 + 16), dtype=torch.bfloat16)
    absorbed = torch.zeros((4, 16, 576), dtype=torch.bfloat16)
    q_ref, k_ref = apply_bailing_mrope_interleave(
        query_full[:, :, 128:].contiguous(),
        csa_in[:, 512:576].contiguous().unsqueeze(1),
        pos_3d,
        inv_freq_mla,
        mrope_section=(8, 12, 12),
    )
    q_dir, k_dir = apply_bailing_mrope_interleave(
        query_full[:, :, 128:],
        csa_in[:, 512:576].unsqueeze(1),
        pos_3d,
        inv_freq_mla,
        mrope_section=(8, 12, 12),
        q_out=absorbed[:, :, 512:],
    )
    assert q_dir.data_ptr() == absorbed[:, :, 512:].data_ptr()
    assert torch.equal(absorbed[:, :, 512:], q_ref) and torch.equal(k_dir, k_ref)

    # Fix 5 + W1-P2-3: Vision rotary inv_freq + preallocated output_rows + dynamic pixels.shape[0] // 4.
    pos_ids = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1], [3, 0], [3, 1]], dtype=torch.int64)
    rotary_dim = VISION_HEAD_DIM // 2
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    c1, s1 = build_vision_rotary_embeddings(pos_ids)
    c2, s2 = build_vision_rotary_embeddings(pos_ids, inv_freq=inv_freq)
    assert torch.equal(c1, c2) and torch.equal(s1, s2)

    fake_vis = object.__new__(PreparedBailingVision)
    fake_vis.capacity = 256  # deliberately different from pixels.shape[0] == 8!
    fake_vis.pos_embed = torch.ones((16, VISION_HIDDEN), dtype=torch.bfloat16)
    fake_vis.merger_norm_weight = torch.ones((VISION_HIDDEN,), dtype=torch.bfloat16)
    fake_vis.merger_norm_bias = torch.zeros((VISION_HIDDEN,), dtype=torch.bfloat16)
    fake_vis.rotary_inv_freq = inv_freq
    fake_vis.output_rows = torch.arange(16384 // 4, dtype=torch.int64)
    fake_vis.patch_embed = lambda x: torch.ones((x.shape[0], VISION_HIDDEN), dtype=torch.bfloat16)
    fake_vis.blocks = ()
    fake_vis.linear_proj_0 = lambda m: torch.ones((m.shape[0], 4096), dtype=torch.bfloat16)
    fake_vis.linear_proj_2 = lambda p: p.clone()
    vmeta = VisionMetadata(
        interpolation_indices=torch.zeros((8, 4), dtype=torch.int64),
        interpolation_weights=torch.full((8, 4), 0.25, dtype=torch.float32),
        position_ids=pos_ids,
        cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
        num_patches=torch.tensor([4], dtype=torch.int32),
    )
    out = fake_vis(torch.zeros((8, 1536), dtype=torch.float32), vmeta)
    assert out.shape == (2, 4096)
    assert int(out[0].count_nonzero()) > 0 and int(out[1].count_nonzero()) == 0

    # Fix 6: 3D conv1d [8192, 1, 4] slicing with 1D slice(w0, w1) + squeeze(1) across TP1/2/4/8.
    conv_3d = torch.randn((8192, 1, 4), dtype=torch.bfloat16)
    for world in (1, 2, 4, 8):
        shard = TensorParallelShard(0, world)
        h0, h1 = shard.partition(64, alignment=1)
        w0, w1 = h0 * 128, h1 * 128
        sliced = conv_3d[slice(w0, w1)]
        squeezed = sliced.squeeze(1) if sliced.ndim == 3 else sliced
        assert squeezed.shape == (8192 // world, 4)

    # Fix 6 + W1-P1-6(a): Router UnquantizedProjection supports native BF16 router weight -> FP32 logits.
    for w_dtype in (torch.bfloat16, torch.float32):
        q = bf16_gemv.query_from_call(
            torch.zeros((4, 4096), dtype=torch.bfloat16),
            torch.zeros((512, 4096), dtype=w_dtype),
            out=torch.zeros((4, 512), dtype=torch.float32),
        )
        assert q.source_dtype == "bfloat16" and q.output_dtype == "float32"

    # Extra audit fix: flashinfer.triton.norm.rms_norm takes (x, weight, out, eps, ..., round_before_weight).
    rms_target = getattr(rms_norm, "_init_fn", rms_norm)
    rms_params = list(inspect.signature(rms_target).parameters)
    assert rms_params[:4] == ["x", "weight", "out", "eps"]
    assert "round_before_weight" in rms_params


def test_bailing33_annotated_chat_template_patch_and_vision_newline():
    """Verify W1-P0-2 & W1-P0-3: SHA-256 verified patch adds 6 {%- mark -%} annotations and <|vision_end|>\\n."""
    from hyperflare_recipes.recipes.bailing33.frontend import (
        PATCH_PATH,
        annotate_bailing_template,
        chat_template_asset,
    )

    tpl_path = SCRATCH_DIR / "chat_template.jinja"
    if not tpl_path.is_file():
        pytest.skip(f"real Ling-3.3-flash chat_template.jinja not mounted at {tpl_path}")
    asset = chat_template_asset(SCRATCH_DIR)
    patch = json.loads(PATCH_PATH.read_text())
    assert asset["sha256"] == patch["result_sha256"]
    text = asset["text"]
    assert text.count("{%- mark -%}") == 6
    assert "{{- '<|vision_start|><|image_pad|><|vision_end|>\\n' }}" in text
    assert "{{- '<|vision_start|><|image_pad|><|vision_end|>' }}" not in text
    # Verify every closed turn <|role_end|> statement carries {%- mark -%}.
    role_end_lines = [ln for ln in text.splitlines() if "<|role_end|>" in ln]
    assert len(role_end_lines) == 6
    assert all(ln.endswith("{%- mark -%}") for ln in role_end_lines)

    # Tampered template source must fail loudly.
    with pytest.raises(ValueError, match="SHA-256"):
        annotate_bailing_template(tpl_path.read_bytes() + b"\n")


def test_bailing33_recipe_parameters_ranks_and_weight_accounting():
    """Verify W1-P0-4, W1-P1-3, W1-P2-1: composed standard parameters, exact state_row_bytes, and planning."""
    from ignition.cli import parse_args
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.parameters import (
        ExpertScaleCompressionParameters,
        NativeDenseActivationsParameters,
        StreamOverlapParameters,
    )
    from hyperflare_recipes.recipes.bailing33.config import EXPECTED_LAYER_GROUP_SIZE
    from hyperflare_recipes.recipes.bailing33.recipe import RECIPE

    # Exact state_row_bytes parity against continuation_layout for TP1/TP2/TP4/TP8!
    expected_layer_types = tuple(
        "linear_attention" if flag == 1 else "indexed_attention" for flag in EXPECTED_LAYER_GROUP_SIZE
    )
    for ws in (1, 2, 4, 8):
        expected_plain = continuation_layout(expected_layer_types, ws, speculative=False).row_bytes
        expected_spec = continuation_layout(expected_layer_types, ws, speculative=True).row_bytes
        assert RECIPE.ranks[ws].state_row_bytes == expected_spec
        assert RECIPE.plain_ranks[ws].state_row_bytes == expected_plain

    # Standard parameter groups composed cleanly; bespoke/unwired flags absent.
    params = RECIPE.parameters
    assert isinstance(params.native_dense_activations, NativeDenseActivationsParameters)
    assert isinstance(params.stream_overlap, StreamOverlapParameters)
    assert isinstance(params.expert_scale_compression, ExpertScaleCompressionParameters)
    assert params.expert_scale_compression.encoding == "csf"
    assert params.expert_scale_compression.implicit_default is True
    assert not hasattr(params, "scale_compression")
    assert not hasattr(params, "context_parallel")
    assert not hasattr(params, "speculative_method")

    # CLI argument parser must accept standard flags cleanly without duplicate-flag collision!
    parsed = parse_args(["export", "ling-3.3-flash-mxfp4", "--expert-scale-compression", "csf"], recipes=recipe_registry.recipes())
    assert parsed.model == "ling-3.3-flash-mxfp4"
    assert parsed.expert_scale_compression == "csf"

    # adjust_weights_bytes applies CSF compression + replicated non-sharded bytes + TP4/TP8 shared-expert BF16 expansion
    # (+ DSpark draft budget when speculation is enabled).
    by_alias = {ckpt.alias: ckpt for ckpt in RECIPE.checkpoints}
    ckpt_mxfp4 = by_alias["ling-3.3-flash-mxfp4"]
    plain_params = replace(params, speculation=None)
    ctx_tp4_plain = ParameterContext(recipe=RECIPE, checkpoint=ckpt_mxfp4, world_size=4, root=plain_params)
    tp4_plain = plain_params.adjust_weights_bytes(ckpt_mxfp4.device_bytes // 4, ctx_tp4_plain)
    assert 74_000_000_000 <= tp4_plain <= 78_000_000_000
    assert tp4_plain < ckpt_mxfp4.device_bytes // 4 + 2_500_000_000

    ctx_tp4_dspark = ParameterContext(recipe=RECIPE, checkpoint=ckpt_mxfp4, world_size=4, root=params)
    tp4_dspark = params.adjust_weights_bytes(ckpt_mxfp4.device_bytes // 4, ctx_tp4_dspark)
    assert 77_000_000_000 <= tp4_dspark <= 81_000_000_000
    assert tp4_dspark > tp4_plain

    # Verify MXFP8 (no CSF) falls back cleanly to uncompressed device_bytes.
    ckpt_mxfp8 = by_alias["ling-3.3-flash-mxfp8"]
    ctx_tp8 = ParameterContext(recipe=RECIPE, checkpoint=ckpt_mxfp8, world_size=8, root=params)
    tp8_per_rank = params.adjust_weights_bytes(ckpt_mxfp8.device_bytes // 8, ctx_tp8)
    assert tp8_per_rank > ckpt_mxfp8.device_bytes // 8


def test_dspark_draft_unpacks_sample_indices_on_sparse_partial_batch(monkeypatch):
    """Regression test for W2-P0-1: sparse partial batches must unpack compacted tokens via sample_indices."""
    from types import SimpleNamespace
    import hyperflare_recipes.recipes.bailing33.dspark as dspark_mod

    rows, block, hidden_dim, vocab = 4, 5, 16, 32
    tokens = rows * block
    # Simulate Metadata.pack for active=[False, True, False, False]:
    # live tokens for active lane 1 are left-compacted at indices [0..4]; inactive lanes point to [5..19].
    sample_indices = torch.tensor(
        [5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        dtype=torch.int64,
    )
    compacted_hidden = torch.zeros((tokens, hidden_dim), dtype=torch.bfloat16)
    for step in range(block):
        compacted_hidden[step] = float(step + 1)
    # Put distinct non-zero sentinel on padding slots [5..19] to prove lane 1 never reads padding.
    compacted_hidden[block:] = -7.0

    def fake_rms_norm(x, weight, out, eps, *, round_before_weight=False):
        del weight, eps, round_before_weight
        out.copy_(x)

    monkeypatch.setattr(dspark_mod, "rms_norm", fake_rms_norm)
    monkeypatch.setattr(
        dspark_mod,
        "_positions_3d_for_decode",
        lambda positions, requests, state_rows, delta: torch.zeros((3, tokens), dtype=torch.int64),
    )

    class IdentityLayer:
        in_norm = torch.ones(hidden_dim, dtype=torch.bfloat16)

        def forward_with_normed(self, hidden, normed, metadata, positions_3d):
            del normed, metadata, positions_3d
            return hidden, torch.zeros_like(hidden)

    metadata = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        live_counts=torch.tensor([block, 1], dtype=torch.int32),
        positions=torch.zeros(tokens, dtype=torch.int32),
        requests=torch.zeros(tokens, dtype=torch.int32),
        state_rows=torch.zeros(rows, dtype=torch.int32),
        starts=torch.zeros(rows, dtype=torch.int32),
        sample_indices=sample_indices,
    )

    for logit_slice, exp_depth in ((None, block), ((0, 3), 3)):
        draft = object.__new__(dspark_mod.PreparedBailingDSparkDraft)
        draft.pool = SimpleNamespace(mrope_position_delta=torch.zeros((8, 1), dtype=torch.int64))
        draft.block = block
        draft.eps = 1e-6
        draft.norm_weight = torch.ones(hidden_dim, dtype=torch.bfloat16)
        draft.logit_slice = logit_slice
        draft.embedding = lambda *, token_ids, num_rows: compacted_hidden.clone()
        draft.layers = (IdentityLayer(),)
        draft.head = lambda normed: normed[:, :1].expand(-1, vocab).contiguous()

        logits, _, features = draft(metadata)
        head_hidden = features["head_hidden"]
        assert tuple(head_hidden.shape) == (rows, exp_depth, hidden_dim)
        assert tuple(logits.shape) == (rows * exp_depth, vocab)
        # Active lane 1 MUST receive compacted tokens [0..exp_depth-1], NOT padding [-7.0]!
        for step in range(exp_depth):
            assert torch.allclose(head_hidden[1, step], torch.full((hidden_dim,), float(step + 1), dtype=torch.bfloat16))
            assert torch.allclose(logits[1 * exp_depth + step], torch.full((vocab,), float(step + 1), dtype=torch.bfloat16))
        # Inactive lane 0 receives its mapped padding sentinel (-7.0), never stealing lane 1's tokens.
        assert torch.allclose(head_hidden[0, 0], torch.full((hidden_dim,), -7.0, dtype=torch.bfloat16))
