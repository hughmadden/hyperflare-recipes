# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for SM120 Blackwell EP4 / EP8 Mia-AiLab EXL3 Ergo implementation."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
import numpy as np
import pytest
from safetensors.numpy import save_file as save_np_safetensors
from safetensors.torch import save_file as save_pt_safetensors
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.ergo import contract as ergo_contract
from hyperflare_recipes.recipes.ergo import ergo_exl3_ep
from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.ergo.config import ModelConfig
from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig
from hyperflare_recipes.recipes.ergo.exl3_loader import (
    EXL3_MCG_CODEBOOK_ID,
    Exl3RoutedExpertsWeights,
    is_exl3_mcg_snapshot,
    load_exl3_mcg_layer_experts,
    resolve_exl3_elastic_slots,
    resolve_exl3_stage_slots,
)
from hyperflare_recipes.recipes.ergo.pool import (
    ContinuationPool,
    PACKED_PLANE,
    PAGE_TOKENS,
    page_bytes,
    packed_page_spans,
)
from hyperflare_recipes.recipes.ergo.recipe import _inspect_exl3_mcg_replacement, _inspect_replacement
from hyperflare_recipes.recipes.ergo.weights import (
    ModelWeights,
    MoEFeedForwardWeights,
    is_dense_mxfp8_enabled,
    is_mxfp8_head_enabled,
)
from ignition import planning
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.execution import GraphSignature


def _exl3_config_dict(**overrides) -> dict:
    base = {
        "model_type": "ergo",
        "architectures": ["ErgoForCausalLM"],
        "hidden_size": 8192,
        "num_hidden_layers": 64,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_dense_blocks": 1,
        "first_dense_intermediate_size": 32768,
        "moe_intermediate_size": 4096,
        "shared_intermediate_size": 8192,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "moe_expert_output_rms_norm": True,
        "moe_latent_size": 0,
        "local_attention_window": 512,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": None,
        "max_position_embeddings": 1048576,
        "vocab_size": 262144,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "quantization_config": {
            "quant_method": "exl3",
            "codebook": "mcg",
            "bits_per_projection": {"up_proj": 2, "down_proj": 3},
        },
    }
    base.update(overrides)
    return base


def _dspark_config(target: ModelConfig) -> DSparkConfig:
    return DSparkConfig.from_dict(
        {
            "architectures": ["DSparkDraftModel"],
            "attention_bias": False,
            "block_size": 8,
            "confidence_head_with_markov": True,
            "dflash_config": {
                "attention_mode": "gqa",
                "confidence_head_with_markov": True,
                "enable_confidence_head": True,
                "markov_head_type": "vanilla",
                "markov_rank": 256,
                "mask_token_id": 4,
                "projector_type": "dspark",
                "target_layer_ids": [1, 16, 31, 46, 61],
            },
            "draft_vocab_size": 262144,
            "dtype": "bfloat16",
            "enable_confidence_head": True,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 8192,
            "intermediate_size": 16384,
            "layer_types": ["sliding_attention"] * 5,
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "max_position_embeddings": 1048576,
            "model_type": "qwen3",
            "num_attention_heads": 64,
            "num_hidden_layers": 5,
            "num_key_value_heads": 8,
            "num_target_layers": 64,
            "rms_norm_eps": 1e-12,
            "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
            "rope_theta": 1000000,
            "sliding_window": 32768,
            "tie_word_embeddings": False,
            "use_sliding_window": True,
            "vocab_size": 262144,
        },
        target,
    )


def _make_fake_exl3_experts(
    *,
    ep_size: int = 4,
    tp_size: int = 1,
    num_global_experts: int = 256,
    max_slots: int = 64,
    elastic_min_slots: int | None = 24,
    hidden: int = 256,
    inter: int = 256,
    up_slot_bytes: int = 8 << 20,
    down_slot_bytes: int = 12 << 20,
    layer_index: int = 1,
) -> Exl3RoutedExpertsWeights:
    e_local = num_global_experts // ep_size
    has_elastic = elastic_min_slots is not None or max_slots < e_local
    return Exl3RoutedExpertsWeights(
        layer_index=layer_index,
        num_global_experts=num_global_experts,
        num_local_experts=e_local,
        max_slots=max_slots,
        hidden=hidden,
        inter=inter,
        local_inter=inter,
        local_halves=inter // 128,
        topology_mode=f"ep{ep_size}" if tp_size == 1 else "tp",
        ep_size=ep_size,
        tp_size=tp_size,
        ep_rank=0,
        tp_rank=0,
        local_experts=tuple(range(e_local)),
        bits_up=2,
        bits_dn=3,
        up_slot_bytes=up_slot_bytes,
        down_slot_bytes=down_slot_bytes,
        w_up=torch.empty((max_slots, 16), dtype=torch.uint8),
        w_dn=torch.empty((max_slots, 16), dtype=torch.uint8),
        suh_in=torch.ones((hidden,), dtype=torch.float16),
        svh_up=torch.ones((e_local, inter), dtype=torch.float16),
        suh_dn=torch.ones((e_local, inter), dtype=torch.float16),
        svh_dn=torch.ones((e_local, hidden), dtype=torch.float16),
        out_norm=torch.ones((e_local, hidden), dtype=torch.float32),
        global_to_local=torch.arange(num_global_experts, dtype=torch.int32),
        elastic_min_slots=elastic_min_slots,
        host_w_up=torch.empty((e_local, 16), dtype=torch.uint8) if has_elastic else None,
        host_w_dn=torch.empty((e_local, 16), dtype=torch.uint8) if has_elastic else None,
        expert_to_slot=torch.arange(e_local, dtype=torch.int32) if has_elastic else None,
        slot_to_expert=torch.arange(max_slots, dtype=torch.int32) if has_elastic else None,
        slot_stamp=torch.ones((max_slots,), dtype=torch.int64) if has_elastic else None,
        active_slots=torch.tensor([max_slots], dtype=torch.int32) if has_elastic else None,
        lru_clock=torch.ones((1,), dtype=torch.int64) if has_elastic else None,
        freq_table=torch.zeros((e_local,), dtype=torch.int16) if has_elastic else None,
        last_seen=torch.zeros((e_local,), dtype=torch.int32) if has_elastic else None,
        slot_born=torch.zeros((max_slots,), dtype=torch.int32) if has_elastic else None,
        cooldown=torch.zeros((e_local,), dtype=torch.int32) if has_elastic else None,
        lfu_meta=torch.zeros((8,), dtype=torch.int32) if has_elastic else None,
        layer_epoch=torch.zeros((1,), dtype=torch.int32) if has_elastic else None,
        prefill_freq=torch.zeros((e_local,), dtype=torch.int32) if has_elastic else None,
    )


def test_plan_buf_64_stride_layout_zero_overlap_and_cu_parity():
    """Verify E_local=64 plan_buf slices never overlap and match ep_elastic_plan.cu 1:1."""
    cu_path = Path(ergo_exl3_ep.__file__).with_name("ep_elastic_plan.cu")
    cu_text = cu_path.read_text()

    const_names = (
        "MAX_LOCAL_EXPERTS",
        "PLAN_STRIDE",
        "PLAN_PASS1_G2L_OFF",
        "PLAN_PASS2_G2L_OFF",
        "PLAN_PASS1_E2S_OFF",
        "PLAN_PASS2_E2S_OFF",
        "PLAN_FILL_SRC_OFF",
        "PLAN_FILL_DST_OFF",
        "PLAN_STAGE_A_SRC_OFF",
        "PLAN_STAGE_A_DST_OFF",
        "PLAN_STAGE_B_SRC_OFF",
        "PLAN_STAGE_B_DST_OFF",
        "PLAN_ALL_E2S_OFF",
        "PLAN_NUM_FILL_OFF",
        "PLAN_NUM_STAGE_A_OFF",
        "PLAN_NUM_STAGE_B_OFF",
        "PLAN_BUF_ELEMS",
    )
    for cname in const_names:
        m = re.search(rf"static constexpr uint32_t\s+{cname}\s*=\s*(\d+)u;", cu_text)
        assert m is not None, f"missing {cname} in ep_elastic_plan.cu"
        assert int(m.group(1)) == getattr(ergo_exl3_ep, cname), f"{cname} mismatch between .cu and .py"

    assert ergo_exl3_ep.MAX_LOCAL_EXPERTS == 64
    assert ergo_exl3_ep.PLAN_STRIDE == 64
    assert ergo_exl3_ep.PLAN_BUF_ELEMS == 1536

    # Check exact non-overlapping intervals for worst-case E_local = 64, E_global = 256.
    slices = [
        ("pass1_g2l", ergo_exl3_ep.PLAN_PASS1_G2L_OFF, 256),
        ("pass2_g2l", ergo_exl3_ep.PLAN_PASS2_G2L_OFF, 256),
        ("pass1_e2s", ergo_exl3_ep.PLAN_PASS1_E2S_OFF, 64),
        ("pass2_e2s", ergo_exl3_ep.PLAN_PASS2_E2S_OFF, 64),
        ("fill_src", ergo_exl3_ep.PLAN_FILL_SRC_OFF, 64),
        ("fill_dst", ergo_exl3_ep.PLAN_FILL_DST_OFF, 64),
        ("stage_a_src", ergo_exl3_ep.PLAN_STAGE_A_SRC_OFF, 64),
        ("stage_a_dst", ergo_exl3_ep.PLAN_STAGE_A_DST_OFF, 64),
        ("stage_b_src", ergo_exl3_ep.PLAN_STAGE_B_SRC_OFF, 64),
        ("stage_b_dst", ergo_exl3_ep.PLAN_STAGE_B_DST_OFF, 64),
        ("all_e2s", ergo_exl3_ep.PLAN_ALL_E2S_OFF, 64),
        ("num_fill", ergo_exl3_ep.PLAN_NUM_FILL_OFF, 1),
        ("num_stage_a", ergo_exl3_ep.PLAN_NUM_STAGE_A_OFF, 1),
        ("num_stage_b", ergo_exl3_ep.PLAN_NUM_STAGE_B_OFF, 1),
    ]
    prev_end = 0
    for name, start, length in slices:
        assert start >= prev_end, f"slice {name} overlaps previous slice ending at {prev_end}"
        assert start + length <= ergo_exl3_ep.PLAN_BUF_ELEMS, f"slice {name} exceeds PLAN_BUF_ELEMS"
        prev_end = start + length

    # Verify zero-tax All-VRAM fast exit is present in all three hot planners.
    assert cu_text.count("__syncthreads_or(local_missing)") >= 3
    # B-09: ep_decode_lru_plan must index host_W_packed[E_local, slot_bytes] directly by `le`, not `le - static_hot`.
    assert "miss_cold_idx[n_miss] = static_cast<int32_t>(le);" in cu_text
    assert "le - static_hot" not in cu_text


def test_resolve_exl3_elastic_and_stage_slots_ep4_and_ep8(monkeypatch):
    for var in (
        "FLARE_ERGO_EXL3_HOT_SLOTS",
        "FLARE_ERGO_EXL3_MIN_SLOTS",
        "FLARE_ERGO_EP_MAX_SLOTS",
        "FLARE_ERGO_EP_MIN_SLOTS",
        "FLARE_ERGO_EP8_MAX_SLOTS",
        "FLARE_ERGO_EP8_MIN_SLOTS",
        "FLARE_ERGO_EXL3_STAGE_SLOTS",
    ):
        monkeypatch.delenv(var, raising=False)

    # EP4 default: 100% ALL-VRAM S=64 <-> 24, exact 2 MiB VMM alignment.
    max_s, min_s = resolve_exl3_elastic_slots(num_local_experts=64)
    assert (max_s, min_s) == (64, 24)
    assert (min_s * (8 << 20)) % (2 << 20) == 0
    assert (min_s * (12 << 20)) % (2 << 20) == 0
    assert resolve_exl3_stage_slots(num_local_experts=64, max_slots=max_s, min_slots=min_s) == 24

    # EP8 default: S=30 <-> 12, stage_slots=21.
    max_s8, min_s8 = resolve_exl3_elastic_slots(num_local_experts=32)
    assert (max_s8, min_s8) == (30, 12)
    assert resolve_exl3_stage_slots(num_local_experts=32, max_slots=max_s8, min_slots=min_s8) == 21

    # Env override check.
    monkeypatch.setenv("FLARE_ERGO_EXL3_HOT_SLOTS", "56")
    monkeypatch.setenv("FLARE_ERGO_EXL3_MIN_SLOTS", "20")
    monkeypatch.setenv("FLARE_ERGO_EXL3_STAGE_SLOTS", "16")
    assert resolve_exl3_elastic_slots(num_local_experts=64) == (56, 20)
    assert resolve_exl3_stage_slots(num_local_experts=64, max_slots=56, min_slots=20) == 16

    # Reject non-2-MiB-aligned slot sizes.
    with pytest.raises(ValueError, match="2 MiB-aligned"):
        resolve_exl3_elastic_slots(num_local_experts=64, up_slot_bytes=3 << 20, down_slot_bytes=12 << 20)


def test_has_cold_prefetch_at_ep4_s64_and_is_ep_generalization(monkeypatch):
    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_ACC", raising=False)
    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC", raising=False)

    # EP4 Elastic with max_slots == 64 == e_local and elastic_min_slots == 24:
    # MUST keep is_elastic_ep=True and has_cold_prefetch=True so shrink 64 -> <64 works!
    ex_ep4_elastic = _make_fake_exl3_experts(ep_size=4, tp_size=1, max_slots=64, elastic_min_slots=24)
    assert ex_ep4_elastic.is_ep is True
    assert ex_ep4_elastic.is_ep8 is False
    assert ex_ep4_elastic.is_initially_all_vram is True
    assert ex_ep4_elastic.is_all_resident is False

    src_prefill = torch.empty((4096, 256), dtype=torch.bfloat16)
    ids_prefill = torch.empty((4096, 8), dtype=torch.int32)
    prep_ep4 = ergo_exl3_ep.PreparedExl3EpRoutedExperts(
        src_prefill, ex_ep4_elastic, ex_ep4_elastic.out_norm, ids_prefill
    )
    assert prep_ep4.is_elastic_ep is True
    assert prep_ep4.has_cold_prefetch is True
    assert prep_ep4.eff_mode == "prefill_f32acc"
    assert prep_ep4.r_cap == 32768  # 4096 * 8 * 1.0 for EP4 (B-03)!

    # EP8 Elastic: is_ep=True AND r_cap uses 0.375 for EP8!
    ex_ep8_elastic = _make_fake_exl3_experts(ep_size=8, tp_size=1, max_slots=30, elastic_min_slots=12)
    assert ex_ep8_elastic.is_ep is True
    assert ex_ep8_elastic.is_ep8 is True
    prep_ep8 = ergo_exl3_ep.PreparedExl3EpRoutedExperts(
        src_prefill, ex_ep8_elastic, ex_ep8_elastic.out_norm, ids_prefill
    )
    assert prep_ep8.is_elastic_ep is True
    assert prep_ep8.has_cold_prefetch is True
    assert prep_ep8.r_cap == 12288  # 4096 * 8 * 0.375 for EP8!

    # B-03: Fallback formula (when flashinfer helper lacks ep_size) and env override must match exactly.
    monkeypatch.setattr(ergo_exl3_ep, "_fi_default_prefill_r_cap", lambda max_tokens, top_k: max_tokens * top_k)
    assert ergo_exl3_ep.ep_default_prefill_r_cap(4096, 8, ep_size=4) == 32768
    assert ergo_exl3_ep.ep_default_prefill_r_cap(4096, 8, ep_size=2) == 32768
    assert ergo_exl3_ep.ep_default_prefill_r_cap(4096, 8, ep_size=8) == 12288
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC", "0.75")
    assert ergo_exl3_ep.ep_default_prefill_r_cap(4096, 8, ep_size=4) == 24576
    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC", raising=False)

    # Static All-VRAM (no elastic_min_slots, no host backing): has_cold_prefetch is False.
    ex_static = _make_fake_exl3_experts(ep_size=4, tp_size=1, max_slots=64, elastic_min_slots=None)
    assert ex_static.is_all_resident is True
    prep_static = ergo_exl3_ep.PreparedExl3EpRoutedExperts(
        src_prefill, ex_static, ex_static.out_norm, ids_prefill
    )
    assert prep_static.is_elastic_ep is False
    assert prep_static.has_cold_prefetch is False

    # Non-EP topologies must report is_ep=False and be rejected by PreparedExl3EpRoutedExperts.
    ex_tp4 = _make_fake_exl3_experts(ep_size=1, tp_size=4, num_global_experts=16, max_slots=16, elastic_min_slots=None)
    ex_ep2tp4 = _make_fake_exl3_experts(ep_size=2, tp_size=4, num_global_experts=32, max_slots=16, elastic_min_slots=None)
    assert ex_tp4.is_ep is False
    assert ex_ep2tp4.is_ep is False
    with pytest.raises(ValueError, match="is_ep=True"):
        ergo_exl3_ep.PreparedExl3EpRoutedExperts(src_prefill, ex_tp4, ex_tp4.out_norm, ids_prefill)


def test_kv_packed_page_bytes_and_codec_layout_subspans_tp4():
    """Verify 1-plane kv_packed page bytes (1,703,936 B) and #147 2-span lossless KV codec_layout."""
    cfg = ModelConfig.from_dict(_exl3_config_dict())
    cfg_dspark = replace(cfg, draft=_dspark_config(cfg))
    shard4 = TensorParallelShard(0, 4)

    assert page_bytes(cfg, shard4) == 1_048_576
    assert packed_page_spans(cfg, shard4) == (1_048_576, 0, 1_048_576)

    assert page_bytes(cfg_dspark, shard4) == 1_703_936
    assert packed_page_spans(cfg_dspark, shard4) == (1_048_576, 655_360, 1_703_936)

    pool = ContinuationPool.allocate(cfg_dspark, shard4, slots=3, pages=4, device="meta")
    assert tuple(pool.pages.keys()) == (PACKED_PLANE,)
    assert pool.pages[PACKED_PLANE].shape == (4, 1_703_936)

    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.empty((2,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((2, 4), dtype=torch.int32, device="meta"),
    }
    signatures = {
        "prefill128": GraphSignature("prefill", 1, 128, ("token_ids", "live_rows")),
        "decode1": GraphSignature("decode", 1, 1, ("live_rows",)),
    }
    ex_layer = SimpleNamespace(
        feed_forward=MoEFeedForwardWeights(
            router=torch.empty((256, 256), dtype=torch.bfloat16),
            router_bias=torch.empty((256,), dtype=torch.float32),
            experts=_make_fake_exl3_experts(ep_size=4, max_slots=64, elastic_min_slots=24, layer_index=1),
            expert_output_norm=torch.empty((64, 256), dtype=torch.float32),
            shared_up=torch.empty((256, 256), dtype=torch.bfloat16),
            shared_down=torch.empty((256, 256), dtype=torch.bfloat16),
            shared_output_norm=torch.empty((256,), dtype=torch.float32),
        )
    )
    fake_weights = SimpleNamespace(elastic_min_slots=24, layers=(SimpleNamespace(feed_forward=object()), ex_layer))
    ergo_contract.register_elastic_expert_buffers(buffers, fake_weights)
    elastic_spec = ergo_contract.elastic_expert_cache_contract(fake_weights)
    assert elastic_spec["num_experts"] == 64
    assert elastic_spec["min_slots"] == 24
    assert elastic_spec["max_slots"] == 64
    assert elastic_spec["w13_bytes_per_slot"] == 8 << 20
    assert elastic_spec["w2_bytes_per_slot"] == 12 << 20
    assert len(elastic_spec["bands"]) == 40
    assert elastic_spec["bands"][0] == {"band_id": 39, "slot_start": 63, "slot_end": 64}
    assert elastic_spec["bands"][-1] == {"band_id": 0, "slot_start": 24, "slot_end": 25}
    assert elastic_spec["layers"] == [1]

    contract_dict = ergo_contract.prepare(
        signatures,
        buffers,
        pool,
        vocabulary=cfg.vocabulary,
        drafting=True,
        elastic_expert_cache=elastic_spec,
    )
    parsed = ParseDict(contract_dict, wire.ModelContract())
    assert parsed.cache.HasField("codec_layout")
    assert parsed.HasField("elastic_expert_cache")
    assert parsed.elastic_expert_cache.num_experts == 64
    assert parsed.elastic_expert_cache.min_slots == 24
    assert parsed.elastic_expert_cache.max_slots == 64
    assert len(parsed.elastic_expert_cache.bands) == 40

    kv_fields = [f for f in parsed.cache.codec_layout.fields if f.buffer == "cache.kv_packed"]
    assert [(f.offset, f.length, c.CodecEncoding(f.encoding)) for f in kv_fields] == [
        (0, 1_048_576, c.CodecEncoding.FP8_PAGE_512),
        (1_048_576, 655_360, c.CodecEncoding.BFLOAT16),
    ]

    # Verify state_pool's partial kv_packed page is ALSO split into the same 2 spans with valid invariants.
    packed_region = pool.layout.region(PACKED_PLANE)
    state_fields = [f for f in parsed.cache.codec_layout.fields if f.buffer == "state_pool"]
    prev_end = 0
    found_state_spans = []
    for f in state_fields:
        enc = c.CodecEncoding(f.encoding)
        assert f.offset >= prev_end
        assert f.offset + f.length <= pool.layout.row_bytes
        assert f.length % enc.block_bytes == 0
        assert f.offset % enc.offset_alignment == 0
        prev_end = f.offset + f.length
        if packed_region.offset <= f.offset < packed_region.offset + packed_region.nbytes:
            found_state_spans.append((f.offset - packed_region.offset, f.length, enc))
    assert found_state_spans == [
        (0, 1_048_576, c.CodecEncoding.FP8_PAGE_512),
        (1_048_576, 655_360, c.CodecEncoding.BFLOAT16),
    ]


def test_recipe_ep4_mia_exl3_planning_and_mxfp8_toggles(monkeypatch, tmp_path):
    """Verify EP4 Mia EXL3 checkpoint inspection, 4x96 GiB planning.fit, and MXFP8 env toggles."""
    for var in (
        "FLARE_ERGO_DENSE_MXFP8",
        "FLARE_ERGO_MXFP8_HEAD",
        "FLARE_ERGO_HOST_EMBEDDING",
        "FLARE_ERGO_HOST_MARKOV_EMBEDDING",
        "FLARE_ERGO_WORLD_SIZE",
        "FLARE_ERGO_EXL3_HOT_SLOTS",
        "FLARE_ERGO_EXL3_MIN_SLOTS",
    ):
        monkeypatch.delenv(var, raising=False)

    model = resolve("ergo-exl3-mia")
    assert model.recipe.name == "ergo"
    assert model.checkpoint.repository == "Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks"

    snap = tmp_path / "Ergo-EXL3-Mia"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps(_exl3_config_dict()))
    (snap / "model-experts-01.safetensors").write_bytes(b"")
    assert is_exl3_mcg_snapshot(snap) is True

    # Default MXFP8 dense ON vs BF16 dense A/B OFF.
    assert is_dense_mxfp8_enabled(default=True) is True
    assert is_mxfp8_head_enabled(default=False) is False
    cp_mxfp8 = _inspect_replacement(snap, model.checkpoint)
    assert cp_mxfp8 is not None

    monkeypatch.setenv("FLARE_ERGO_DENSE_MXFP8", "0")
    assert is_dense_mxfp8_enabled(default=True) is False
    cp_bf16 = _inspect_exl3_mcg_replacement(snap, model.checkpoint, world_size=4)
    assert cp_bf16.device_bytes > cp_mxfp8.device_bytes + (10 << 30)

    monkeypatch.setenv("FLARE_ERGO_DENSE_MXFP8", "1")
    monkeypatch.setenv("FLARE_ERGO_MXFP8_HEAD", "1")
    assert is_mxfp8_head_enabled(default=False) is True
    cp_mxfp8_head = _inspect_exl3_mcg_replacement(snap, model.checkpoint, world_size=4)
    assert cp_mxfp8_head.device_bytes < cp_mxfp8.device_bytes

    # EP4 and EP8 both compute valid world-size-aware estimates and fit 4x96 GiB SM120 GPUs!
    monkeypatch.delenv("FLARE_ERGO_MXFP8_HEAD", raising=False)
    cp_ep4 = _inspect_exl3_mcg_replacement(snap, model.checkpoint, world_size=4)
    cp_ep8 = _inspect_exl3_mcg_replacement(snap, model.checkpoint, world_size=8)
    assert abs(cp_ep4.device_bytes - cp_ep8.device_bytes) < (2 << 30)

    gpus4 = tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0))
        for i in range(4)
    )
    plan4 = planning.fit(model.recipe, cp_ep4, gpus4, parameters=model.recipe.parameters)
    assert plan4.world_size == 4
    assert plan4.context == 1_048_576
    assert plan4.page_tokens == PAGE_TOKENS

    # Speculative catalog v3 toggle uses budget=28 (28 speculative w>1 graphs vs default 64).
    cfg_default = PreparationConfig(devices=(0, 1, 2, 3), draft_checkpoint=str(tmp_path))
    assert sum(w > 1 for _, w, _ in cfg_default.speculative_round_shapes) == 64
    monkeypatch.setenv("FLARE_ERGO_SPEC_CATALOG_V3", "1")
    cfg_v3 = PreparationConfig(devices=(0, 1, 2, 3), draft_checkpoint=str(tmp_path))
    assert sum(w > 1 for _, w, _ in cfg_v3.speculative_round_shapes) == 28


def test_ergo_codec_layout_preserves_legacy_multi_plane_compat():
    """Verify ergo_contract.prepare stays compatible with legacy multi-plane mock pools (test_fleet_codec_layout)."""
    from ignition.components.state import StateLayout

    E = c.CodecEncoding
    ergo_layout = StateLayout.from_specs([
        ("layer0.key", (128, 2, 256), torch.float8_e4m3fn),
        ("layer1.key", (128 * 512,), torch.uint8),
        ("draft0.key", (128 * 2 * 128 * 2,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    ergo_pool = SimpleNamespace(
        layout=ergo_layout,
        pages={
            "layer1.key": torch.zeros((2, 128 * 512), dtype=torch.uint8),
            "draft0.key": torch.zeros((2, 128 * 2 * 128 * 2), dtype=torch.uint8),
        },
    )
    ergo_buffers = {}
    parsed = ParseDict(
        ergo_contract.prepare({}, ergo_buffers, ergo_pool, vocabulary=131072, drafting=True),
        wire.ModelContract(),
    )
    ergo_key = {(f.buffer, f.offset): c.CodecEncoding(f.encoding) for f in parsed.cache.codec_layout.fields}
    assert ergo_key[("state_pool", ergo_layout.region("layer0.key").offset)] == E.FP8_PAGE_512
    assert ergo_key[("cache.layer1.key", 0)] == E.FP8_PAGE_512
    assert ergo_key[("cache.draft0.key", 0)] == E.BFLOAT16


def test_synthetic_exl3_loader_ep4_repack_and_shard(tmp_path):
    """End-to-end CPU load of a synthetic 2-layer Mia EXL3 checkpoint at EP4 (E=8 -> E_local=2)."""
    hidden = 256
    inter = 256
    num_experts = 8
    vocab = 512
    cfg_dict = _exl3_config_dict(
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=32,
        num_dense_blocks=1,
        first_dense_intermediate_size=256,
        moe_intermediate_size=inter,
        shared_intermediate_size=256,
        num_experts=num_experts,
        num_experts_per_tok=2,
        local_attention_window=128,
        global_attention_every_n_layers=2,
        max_position_embeddings=1024,
        vocab_size=vocab,
    )
    snap = tmp_path / "synth-exl3"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps(cfg_dict))

    # Build dense shard with exact Mia-AiLab Ergo tensor names.
    q_total = 8 * 32
    kv_total = 4 * 32
    dense_tensors = {
        "tok_embeddings.weight": torch.zeros((vocab, hidden), dtype=torch.float32),
        "norm.weight": torch.ones((hidden,), dtype=torch.float32),
        "output.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
    }
    for lyr in range(2):
        pfx = f"layers.{lyr}"
        dense_tensors[f"{pfx}.attention.wqkv.weight"] = torch.zeros((q_total + 2 * kv_total, hidden), dtype=torch.bfloat16)
        dense_tensors[f"{pfx}.attention.wo.weight"] = torch.zeros((hidden, q_total), dtype=torch.bfloat16)
        dense_tensors[f"{pfx}.attention.q_norm.weight"] = torch.ones((32,), dtype=torch.float32)
        dense_tensors[f"{pfx}.attention.k_norm.weight"] = torch.ones((32,), dtype=torch.float32)
        dense_tensors[f"{pfx}.attention_norm.weight"] = torch.ones((hidden,), dtype=torch.float32)
        dense_tensors[f"{pfx}.post_attention_norm.weight"] = torch.ones((hidden,), dtype=torch.float32)
        dense_tensors[f"{pfx}.ffn_norm.weight"] = torch.ones((hidden,), dtype=torch.float32)
        dense_tensors[f"{pfx}.post_ffn_norm.weight"] = torch.ones((hidden,), dtype=torch.float32)
        dense_tensors[f"{pfx}.post_attention_residual.scale"] = torch.zeros((hidden,), dtype=torch.float32)
        dense_tensors[f"{pfx}.post_ffn_residual.scale"] = torch.zeros((hidden,), dtype=torch.float32)
    dense_tensors["layers.0.feed_forward.up.weight"] = torch.zeros((256, hidden), dtype=torch.bfloat16)
    dense_tensors["layers.0.feed_forward.down.weight"] = torch.zeros((hidden, 256), dtype=torch.bfloat16)
    dense_tensors["layers.1.feed_forward.gate_kernel"] = torch.zeros((hidden, num_experts), dtype=torch.bfloat16)
    dense_tensors["layers.1.feed_forward.router_bias"] = torch.zeros((num_experts,), dtype=torch.float32)
    dense_tensors["layers.1.feed_forward.shared_up_proj"] = torch.zeros((hidden, 256), dtype=torch.bfloat16)
    dense_tensors["layers.1.feed_forward.shared_down_proj"] = torch.zeros((256, hidden), dtype=torch.bfloat16)
    dense_tensors["layers.1.feed_forward.shared_expert_output_norm.scale"] = torch.ones((hidden,), dtype=torch.float32)
    dense_tensors["layers.1.feed_forward.expert_output_norm.scale"] = torch.arange(
        num_experts * hidden, dtype=torch.float32
    ).view(num_experts, hidden)
    save_pt_safetensors(dense_tensors, str(snap / "model-dense-01.safetensors"))
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-dense-01.safetensors" for k in dense_tensors}})
    )

    # Build expert shard model-experts-01.safetensors with HF/ExLlamaV3 tensor names.
    exp_np: dict[str, np.ndarray] = {}
    shared_suh = np.ones((hidden,), dtype=np.float16)
    mcg_val = np.int32(EXL3_MCG_CODEBOOK_ID - (1 << 32))
    for ge in range(num_experts):
        epfx = f"model.layers.1.mlp.experts.{ge}"
        exp_np[f"{epfx}.up_proj.mcg"] = np.array(mcg_val, dtype=np.int32)
        exp_np[f"{epfx}.down_proj.mcg"] = np.array(mcg_val, dtype=np.int32)
        exp_np[f"{epfx}.up_proj.suh"] = shared_suh
        exp_np[f"{epfx}.up_proj.svh"] = np.full((inter,), ge + 1, dtype=np.float16)
        exp_np[f"{epfx}.down_proj.suh"] = np.ones((inter,), dtype=np.float16)
        exp_np[f"{epfx}.down_proj.svh"] = np.ones((hidden,), dtype=np.float16)
        exp_np[f"{epfx}.up_proj.trellis"] = np.zeros((hidden // 16, inter // 16, 16 * 2), dtype=np.int16)
        exp_np[f"{epfx}.down_proj.trellis"] = np.zeros((inter // 16, hidden // 16, 16 * 3), dtype=np.int16)
    save_np_safetensors(exp_np, str(snap / "model-experts-01.safetensors"))

    assert is_exl3_mcg_snapshot(snap) is True
    cfg = ModelConfig.load(snap)
    shard = TensorParallelShard(rank=1, world_size=4)
    ex = load_exl3_mcg_layer_experts(
        snap,
        1,
        cfg,
        shard=shard,
        device="cpu",
        max_slots=2,
        elastic_min_slots=1,
        out_norm_local=dense_tensors["layers.1.feed_forward.expert_output_norm.scale"][2:4],
    )
    assert ex.is_ep is True
    assert ex.num_local_experts == 2
    assert ex.local_experts == (2, 3)
    assert ex.w_up.shape == (2, (inter * hidden * 2) // 8)
    assert ex.w_dn.shape == (2, (hidden * inter * 3) // 8)
    assert ex.out_norm.shape == (2, hidden)
    assert ex.global_to_local.tolist() == [-1, -1, 0, 1, -1, -1, -1, -1]
    assert len(ex.decode_lru_zero_ranges()) == 2
    ex.reset_lru_for_export()
    assert ex.expert_to_slot.tolist() == [0, 1]
    assert ex.active_slots.tolist() == [2]

    # Full end-to-end CPU ModelWeights.load() -> _load_exl3_mcg() exercising every Mia dense/vocab/expert name!
    import os
    old_up = os.environ.get("FLARE_ERGO_EXL3_HOT_SLOTS")
    old_min = os.environ.get("FLARE_ERGO_EXL3_MIN_SLOTS")
    try:
        # Synthetic small tensors have slot_bytes < 2 MiB; validate _load_exl3_mcg with stubbed elastic slot resolver.
        from hyperflare_recipes.recipes.ergo import weights as ergo_weights

        orig_resolve = ergo_weights.resolve_exl3_elastic_slots
        ergo_weights.resolve_exl3_elastic_slots = lambda **kw: (2, 1)
        try:
            mw = ModelWeights.load(SimpleNamespace(snapshot=snap), "cpu", shard=shard)
        finally:
            ergo_weights.resolve_exl3_elastic_slots = orig_resolve
    finally:
        if old_up is not None:
            os.environ["FLARE_ERGO_EXL3_HOT_SLOTS"] = old_up
        if old_min is not None:
            os.environ["FLARE_ERGO_EXL3_MIN_SLOTS"] = old_min

    assert mw.is_exl3 is True
    assert mw.is_ep is True
    assert mw.elastic_min_slots == 1
    assert mw.embedding.shape == (vocab, hidden // 4)
    assert mw.embedding.dtype == torch.float32
    assert mw.head.shape == (vocab // 4, hidden)
    assert mw.head.dtype == torch.bfloat16
    assert len(mw.layers) == 2
    moe_ffn = mw.layers[1].feed_forward
    assert isinstance(moe_ffn, MoEFeedForwardWeights)
    assert moe_ffn.router.shape == (num_experts, hidden)
    assert moe_ffn.shared_up.shape == (256 // 4, hidden)
    assert moe_ffn.shared_down.shape == (hidden, 256 // 4)
    assert moe_ffn.expert_output_norm.shape == (2, hidden)
    torch.testing.assert_close(
        moe_ffn.expert_output_norm,
        dense_tensors["layers.1.feed_forward.expert_output_norm.scale"][2:4],
    )
    mw.reset_expert_caches_for_export()
    assert len(mw.expert_cache_zero_ranges()) == 2


def test_fused_router_threads_num_valid_tokens_and_masks_fallback(monkeypatch):
    """B-04: Thread live_count (num_valid_tokens) through PreparedMoE._route -> PreparedFusedSigmoidRouter."""
    from b12x.moe import _fused_sigmoid_router as fi_fr
    from hyperflare_recipes.recipes.ergo import fused_router as ergo_fr
    from hyperflare_recipes.recipes.ergo.moe import PreparedMoE

    monkeypatch.setattr(ergo_fr, "_RUNNER_CACHE", {})
    monkeypatch.setattr(ergo_fr, "persistent_copy", lambda t: t)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # Case 1: Runner accepts num_valid_tokens and compile_fused_sigmoid_router accepts has_valid_tokens.
    seen_compile: list[dict] = []
    seen_calls: list[torch.Tensor | None] = []

    def fake_compile_modern(
        *,
        device,
        hidden,
        experts,
        top_k,
        max_rows,
        split_k,
        has_correction_bias,
        renormalize,
        routed_scaling_factor,
        has_valid_tokens=False,
    ):
        seen_compile.append({"has_valid_tokens": has_valid_tokens, "max_rows": max_rows})

        def run(
            source,
            weight,
            correction_bias,
            logits,
            scratch,
            flags,
            selected,
            ids,
            weights,
            *,
            num_valid_tokens=None,
        ):
            seen_calls.append(num_valid_tokens)
            n_valid = source.shape[0] if num_valid_tokens is None else int(num_valid_tokens.item())
            ids.fill_(-1)
            weights.zero_()
            selected.zero_()
            if n_valid > 0:
                ids[:n_valid] = torch.arange(top_k, dtype=torch.int32).unsqueeze(0)
                weights[:n_valid] = 0.25

        return run

    monkeypatch.setattr(fi_fr, "compile_fused_sigmoid_router", fake_compile_modern)
    src = torch.zeros((4, 64), dtype=torch.bfloat16)
    w = torch.zeros((32, 64), dtype=torch.bfloat16)
    bias = torch.zeros((32,), dtype=torch.float32)
    live = torch.tensor([2], dtype=torch.int32)

    router = ergo_fr.PreparedFusedSigmoidRouter(
        src, w, bias, top_k=4, routed_scaling_factor=1.0, split_k=1, has_valid_tokens=True
    )
    assert seen_compile[-1]["has_valid_tokens"] is True

    # Verify PreparedMoE._route forwards live_count into self.fused_router.
    fake_moe = PreparedMoE.__new__(PreparedMoE)
    torch.nn.Module.__init__(fake_moe)
    fake_moe.fused_router = router
    out = fake_moe._route(src, live)
    assert seen_calls[-1] is live
    assert out.ids[:2].tolist() == [[0, 1, 2, 3], [0, 1, 2, 3]]
    assert out.ids[2:].tolist() == [[-1, -1, -1, -1], [-1, -1, -1, -1]]
    assert torch.all(out.weights[:2] == 0.25)
    assert torch.all(out.weights[2:] == 0.0)

    # Case 2: Legacy runner without num_valid_tokens kwarg still masks padded rows safely.
    monkeypatch.setattr(ergo_fr, "_RUNNER_CACHE", {})

    def fake_compile_legacy(
        *,
        device,
        hidden,
        experts,
        top_k,
        max_rows,
        split_k,
        has_correction_bias,
        renormalize,
        routed_scaling_factor,
    ):
        def run(source, weight, correction_bias, logits, scratch, flags, selected, ids, weights):
            ids.fill_(7)
            weights.fill_(0.5)
            selected.fill_(1.0)

        return run

    monkeypatch.setattr(fi_fr, "compile_fused_sigmoid_router", fake_compile_legacy)
    router_legacy = ergo_fr.PreparedFusedSigmoidRouter(
        src, w, bias, top_k=4, routed_scaling_factor=1.0, split_k=1, has_valid_tokens=True
    )
    out_legacy = router_legacy(src, num_valid_tokens=live)
    assert out_legacy.ids[:2].tolist() == [[7, 7, 7, 7], [7, 7, 7, 7]]
    assert out_legacy.ids[2:].tolist() == [[-1, -1, -1, -1], [-1, -1, -1, -1]]
    assert torch.all(out_legacy.weights[:2] == 0.5)
    assert torch.all(out_legacy.weights[2:] == 0.0)


def test_prepared_ungated_mlp_uses_hyperconnection_run_relu2(monkeypatch):
    """B-06: PreparedUngatedMLP.__call__ invokes hyperconnection.run_relu2 in bound & functional modes."""
    from hyperflare_recipes.components import mlp as mlp_mod

    class _Proj:
        def __init__(self, weight: torch.Tensor):
            self.weight = weight
            self.output = torch.empty((2, weight.shape[0]), dtype=torch.bfloat16)

        def functional(self, *, session):
            self.output = None
            return self

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            y = x @ self.weight.T
            return y if self.output is None else self.output.copy_(y)

    calls: list[tuple[torch.Tensor, torch.Tensor, object]] = []

    def fake_run_relu2(source, *, out, plan):
        calls.append((source, out, plan))
        out.copy_(torch.relu(source).square())
        return out

    monkeypatch.setattr(mlp_mod.hyperconnection, "run_relu2", fake_run_relu2)

    fake_plan = SimpleNamespace(handle=42)
    owner = mlp_mod.PreparedUngatedMLP.__new__(mlp_mod.PreparedUngatedMLP)
    owner.activation = "relu2"
    owner.activation_plan = fake_plan
    owner.intermediate = torch.empty((2, 16), dtype=torch.bfloat16)
    w_up = torch.randn((16, 8), dtype=torch.bfloat16)
    w_dn = torch.randn((8, 16), dtype=torch.bfloat16)
    owner.up_projection = _Proj(w_up)
    owner.down_projection = _Proj(w_dn)

    x = torch.randn((2, 8), dtype=torch.bfloat16)
    ref = torch.relu(x @ w_up.T).square() @ w_dn.T

    # Bound mode invokes hyperconnection.run_relu2 with disjoint source/out and prepared plan.
    y_bound = owner(x).clone()
    assert len(calls) == 1
    assert calls[0][2] is fake_plan
    assert calls[0][0].data_ptr() != calls[0][1].data_ptr()
    torch.testing.assert_close(y_bound, ref, atol=0, rtol=0)

    # Functional mode allocates local intermediate and still invokes hyperconnection.run_relu2.
    owner.functional(session=None)
    assert owner.intermediate is None
    y_func = owner(x)
    assert len(calls) == 2
    assert calls[1][2] is fake_plan
    assert calls[1][0].data_ptr() != calls[1][1].data_ptr()
    torch.testing.assert_close(y_func, ref, atol=0, rtol=0)

    # SiLU path never calls run_relu2.
    owner_silu = mlp_mod.PreparedUngatedMLP.__new__(mlp_mod.PreparedUngatedMLP)
    owner_silu.activation = "silu"
    owner_silu.activation_plan = None
    owner_silu.intermediate = torch.empty((2, 16), dtype=torch.bfloat16)
    owner_silu.up_projection = _Proj(w_up)
    owner_silu.down_projection = _Proj(w_dn)
    y_silu = owner_silu(x)
    assert len(calls) == 2
    torch.testing.assert_close(y_silu, torch.nn.functional.silu(x @ w_up.T) @ w_dn.T, atol=0, rtol=0)


def test_wrap_exl3_ws_binds_route_sq_blocks_and_pdl_gating(monkeypatch):
    """W2-01 + W2-05: _alloc_scratch/_wrap_exl3_ws wire route_sq_blocks & sk_done; PDL env/arch gating."""
    ex = _make_fake_exl3_experts(ep_size=4, tp_size=1, max_slots=64, elastic_min_slots=24, hidden=512, inter=512)

    # Decode / mid-batch (max_tokens < 512): scratch[12] = (r_cap, H // 128) FP32 bound on ws.route_sq_blocks.
    for m in (1, 16, 128, 256):
        src = torch.empty((m, 512), dtype=torch.bfloat16)
        ids = torch.empty((m, 8), dtype=torch.int32)
        prep = ergo_exl3_ep.PreparedExl3EpRoutedExperts(src, ex, ex.out_norm, ids)
        scratch = prep._alloc_scratch(torch.device("cpu"))
        assert len(scratch) == 13
        assert scratch[12].shape == (prep.r_cap, 512 // 128)
        assert scratch[12].dtype == torch.float32
        ws = ergo_exl3_ep._wrap_exl3_ws(
            scratch,
            max_tokens=m,
            top_k=8,
            hidden=512,
            inter=512,
            max_ksplit=prep.max_ksplit,
            fp8_only=prep.fp8_only_ws,
        )
        assert ws.route_sq_blocks is scratch[12]
        assert ws.route_sq_blocks.shape == (prep.r_cap, 512 // 128)
        assert ws.sk_done is None

    # Prefill (max_tokens >= 512): scratch[12] is dummy (1, 1) and ws.route_sq_blocks is None.
    for m in (512, 4096):
        src = torch.empty((m, 512), dtype=torch.bfloat16)
        ids = torch.empty((m, 8), dtype=torch.int32)
        prep = ergo_exl3_ep.PreparedExl3EpRoutedExperts(src, ex, ex.out_norm, ids)
        scratch = prep._alloc_scratch(torch.device("cpu"))
        assert len(scratch) == 13
        assert scratch[12].shape == (1, 1)
        ws = ergo_exl3_ep._wrap_exl3_ws(
            scratch,
            max_tokens=m,
            top_k=8,
            hidden=512,
            inter=512,
            max_ksplit=prep.max_ksplit,
            fp8_only=prep.fp8_only_ws,
        )
        assert ws.route_sq_blocks is None
        assert ws.sk_done is None

    # Backward compatibility with legacy 12-element scratch lists.
    ws12 = ergo_exl3_ep._wrap_exl3_ws(
        scratch[:12],
        max_tokens=4,
        top_k=8,
        hidden=512,
        inter=512,
        max_ksplit=1,
        fp8_only=False,
    )
    assert ws12.route_sq_blocks is None
    assert ws12.sk_done is None

    # W2-05: FLARE_ERGO_EP_PDL gating on SM120 / SM90 vs SM89.
    monkeypatch.delenv("FLARE_ERGO_EP_PDL", raising=False)
    monkeypatch.setattr(ergo_exl3_ep, "_device_capability", lambda dev: (12, 0))
    assert ergo_exl3_ep._ep_pdl_enabled(0) is True
    monkeypatch.setenv("FLARE_ERGO_EP_PDL", "0")
    assert ergo_exl3_ep._ep_pdl_enabled(0) is False
    monkeypatch.setenv("FLARE_ERGO_EP_PDL", "1")
    assert ergo_exl3_ep._ep_pdl_enabled(0) is True
    monkeypatch.setattr(ergo_exl3_ep, "_device_capability", lambda dev: (9, 0))
    monkeypatch.delenv("FLARE_ERGO_EP_PDL", raising=False)
    assert ergo_exl3_ep._ep_pdl_enabled(0) is True
    monkeypatch.setattr(ergo_exl3_ep, "_device_capability", lambda dev: (8, 9))
    monkeypatch.setenv("FLARE_ERGO_EP_PDL", "1")
    assert ergo_exl3_ep._ep_pdl_enabled(0) is False

    # W2-05: Source guard check for SM90+ PDL intrinsics in ep_elastic_plan.cu.
    cu_text = Path(ergo_exl3_ep.__file__).with_name("ep_elastic_plan.cu").read_text()
    assert "griddepcontrol.wait;" in cu_text
    assert "griddepcontrol.launch_dependents;" in cu_text
    assert cu_text.count("ep_pdl_wait()") >= 2
    assert cu_text.count("ep_pdl_launch_dependents()") >= 4


def _make_cuda_exl3_experts(
    *,
    device: torch.device,
    hidden: int = 512,
    inter: int = 512,
    num_global_experts: int = 256,
    ep_size: int = 4,
    max_slots: int = 64,
    elastic_min_slots: int = 24,
    seed: int = 1234,
) -> Exl3RoutedExpertsWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    e_local = num_global_experts // ep_size
    up_slot_bytes = (inter * hidden * 2) // 8
    dn_slot_bytes = (hidden * inter * 3) // 8

    host_w_up = torch.randint(0, 256, (e_local, up_slot_bytes), dtype=torch.uint8, generator=gen).pin_memory()
    host_w_dn = torch.randint(0, 256, (e_local, dn_slot_bytes), dtype=torch.uint8, generator=gen).pin_memory()
    w_up = host_w_up[:max_slots].to(device)
    w_dn = host_w_dn[:max_slots].to(device)

    suh_in = (torch.randint(0, 2, (hidden,), generator=gen).float() * 2.0 - 1.0).to(torch.float16).to(device)
    svh_up = (torch.randn((e_local, inter), generator=gen) * 0.25).to(torch.float16).to(device)
    suh_dn = (torch.randint(0, 2, (e_local, inter), generator=gen).float() * 2.0 - 1.0).to(torch.float16).to(device)
    svh_dn = (torch.randn((e_local, hidden), generator=gen) * 0.25).to(torch.float16).to(device)
    out_norm = (torch.rand((e_local, hidden), generator=gen) * 0.5 + 0.75).to(torch.float32).to(device)

    g2l = torch.full((num_global_experts,), -1, dtype=torch.int32, device=device)
    g2l[:e_local] = torch.arange(e_local, dtype=torch.int32, device=device)

    e2s = torch.full((e_local,), -1, dtype=torch.int32, device=device)
    e2s[:max_slots] = torch.arange(max_slots, dtype=torch.int32, device=device)
    s2e = torch.arange(max_slots, dtype=torch.int32, device=device)

    return Exl3RoutedExpertsWeights(
        layer_index=1,
        num_global_experts=num_global_experts,
        num_local_experts=e_local,
        max_slots=max_slots,
        hidden=hidden,
        inter=inter,
        local_inter=inter,
        local_halves=inter // 128,
        topology_mode=f"ep{ep_size}",
        ep_size=ep_size,
        tp_size=1,
        ep_rank=0,
        tp_rank=0,
        local_experts=tuple(range(e_local)),
        bits_up=2,
        bits_dn=3,
        up_slot_bytes=up_slot_bytes,
        down_slot_bytes=dn_slot_bytes,
        w_up=w_up,
        w_dn=w_dn,
        suh_in=suh_in,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=g2l,
        static_hot=0,
        elastic_min_slots=elastic_min_slots,
        host_w_up=host_w_up,
        host_w_dn=host_w_dn,
        expert_to_slot=e2s,
        slot_to_expert=s2e,
        slot_stamp=torch.ones((max_slots,), dtype=torch.int64, device=device),
        active_slots=torch.tensor([max_slots], dtype=torch.int32, device=device),
        lru_clock=torch.ones((1,), dtype=torch.int64, device=device),
        freq_table=torch.zeros((e_local,), dtype=torch.int16, device=device),
        last_seen=torch.zeros((e_local,), dtype=torch.int32, device=device),
        slot_born=torch.zeros((max_slots,), dtype=torch.int32, device=device),
        cooldown=torch.zeros((e_local,), dtype=torch.int32, device=device),
        lfu_meta=torch.zeros((8,), dtype=torch.int32, device=device),
        layer_epoch=torch.zeros((1,), dtype=torch.int32, device=device),
        prefill_freq=torch.zeros((e_local,), dtype=torch.int32, device=device),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_decode_parallax_op_fast_finalize_parity(monkeypatch):
    """W2-01: End-to-end _ergo_exl3_ep_decode_parallax_op runs local_finalize_fast_bf16 & matches reference."""
    from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import (
        ergo_exlr8_ep8_sm89 as fi_exlr8,
    )

    dev = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setenv("FLARE_ERGO_EXLR8_FAST_FINALIZE", "1")
    monkeypatch.setenv("FLARE_ERGO_EP_PDL", "1")
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PDL", "1")
    monkeypatch.setenv("FLARE_ERGO_EP_PARALLAX_K_SPARE", "0")

    hidden_dim, inter_dim, m, top_k = 2048, 1024, 4, 8
    ex = _make_cuda_exl3_experts(device=dev, hidden=hidden_dim, inter=inter_dim)
    gen = torch.Generator(device="cpu").manual_seed(77)
    x = (torch.randn((m, hidden_dim), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    # Mix local (0..63) and remote (64..255) expert routes across all M tokens.
    ids = torch.tensor(
        [
            [0, 5, 17, 63, 70, 128, 200, 255],
            [1, 17, 31, 42, 80, 99, 150, 240],
            [2, 5, 22, 60, 64, 111, 180, 210],
            [0, 11, 29, 63, 90, 120, 190, 250],
        ],
        dtype=torch.int32,
        device=dev,
    )
    weights = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
    live = torch.tensor([m], dtype=torch.int32, device=dev)

    prep = ergo_exl3_ep.PreparedExl3EpRoutedExperts(x, ex, ex.out_norm, ids)
    assert prep.is_elastic_ep is True
    assert prep.parallax_lfu is True
    assert prep.k_spare == 0

    fns = fi_exlr8.load_exlr8_ep8_functions(dev)
    fast_fn = fns["exlr8_ep8_local_finalize_fast_bf16"]
    slow_fn = fns["exlr8_ep8_local_finalize_bf16"]
    launched: list[str] = []
    orig_launch = fi_exlr8._launch

    def spy_launch(fn, *args, **kwargs):
        if fn is fast_fn:
            launched.append("fast")
        elif fn is slow_fn:
            launched.append("slow")
        return orig_launch(fn, *args, **kwargs)

    monkeypatch.setattr(fi_exlr8, "_launch", spy_launch)

    out_fast = torch.full((m, hidden_dim), float("nan"), dtype=torch.bfloat16, device=dev)
    prep(x, ids, weights, live, out=out_fast)
    torch.cuda.synchronize(dev)
    assert "fast" in launched, "expected exlr8_ep8_local_finalize_fast_bf16 to execute"
    assert "slow" not in launched, "unexpected fallback to slow exlr8_ep8_local_finalize_bf16"
    assert torch.isfinite(out_fast).all()
    assert out_fast.abs().max().item() > 0.0

    # Compare against reference slow 1-CTA/token finalize (FLARE_ERGO_EXLR8_FAST_FINALIZE=0).
    launched.clear()
    monkeypatch.setenv("FLARE_ERGO_EXLR8_FAST_FINALIZE", "0")
    out_slow = torch.full((m, hidden_dim), float("nan"), dtype=torch.bfloat16, device=dev)
    prep(x, ids, weights, live, out=out_slow)
    torch.cuda.synchronize(dev)
    assert "slow" in launched
    assert "fast" not in launched
    assert torch.isfinite(out_slow).all()
    torch.testing.assert_close(out_fast, out_slow, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_pdl_singlecopy_lfu_and_sm_copy_cudagraph(monkeypatch):
    """W2-05: ep_singlecopy_lfu_plan + ep_sm_copy_coalesced under SM120 PDL + CUDA Graph (S=64 & S<64)."""
    import ctypes

    dev = torch.device("cuda", torch.cuda.current_device())
    cap = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
    monkeypatch.delenv("FLARE_ERGO_EP_PDL", raising=False)
    use_pdl = ergo_exl3_ep._ep_pdl_enabled(dev)
    if cap >= (9, 0):
        assert use_pdl is True

    fns = ergo_exl3_ep.load_ep_elastic_functions(dev)
    e_local, max_slots, num_global, top_k = 64, 64, 256, 8
    up_bytes, dn_bytes = 8192, 12288  # 16-byte aligned synthetic dual-slot payloads
    u4_up, u4_dn = up_bytes // 16, dn_bytes // 16

    host_w_up = torch.empty((e_local, up_bytes), dtype=torch.uint8).pin_memory()
    host_w_dn = torch.empty((e_local, dn_bytes), dtype=torch.uint8).pin_memory()
    for le in range(e_local):
        host_w_up[le].fill_((le + 17) & 0xFF)
        host_w_dn[le].fill_((le + 91) & 0xFF)

    w_up = torch.zeros((max_slots, up_bytes), dtype=torch.uint8, device=dev)
    w_dn = torch.zeros((max_slots, dn_bytes), dtype=torch.uint8, device=dev)
    g2l = torch.full((num_global,), -1, dtype=torch.int32, device=dev)
    g2l[:e_local] = torch.arange(e_local, dtype=torch.int32, device=dev)

    topk_ids = torch.full((1, top_k), -1, dtype=torch.int32, device=dev)
    valid_tokens = torch.tensor([1], dtype=torch.int32, device=dev)
    active_slots = torch.tensor([64], dtype=torch.int32, device=dev)
    e2s = torch.arange(e_local, dtype=torch.int32, device=dev)
    s2e = torch.arange(max_slots, dtype=torch.int32, device=dev)
    slot_stamp = torch.ones((max_slots,), dtype=torch.int64, device=dev)
    freq_table = torch.zeros((e_local,), dtype=torch.int16, device=dev)
    last_seen = torch.zeros((e_local,), dtype=torch.int32, device=dev)
    slot_born = torch.zeros((max_slots,), dtype=torch.int32, device=dev)
    cooldown = torch.zeros((e_local,), dtype=torch.int32, device=dev)
    lfu_meta = torch.zeros((8,), dtype=torch.int32, device=dev)
    prom_src = torch.empty((e_local,), dtype=torch.int32, device=dev)
    prom_dst = torch.empty((e_local,), dtype=torch.int32, device=dev)
    num_prom = torch.full((1,), -99, dtype=torch.int32, device=dev)

    def launch_pdl_chain(stream_ptr: int) -> None:
        ergo_exl3_ep._launch(
            fns["ep_singlecopy_lfu_plan"],
            (1, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(topk_ids.data_ptr()),
                ctypes.c_uint64(valid_tokens.data_ptr()),
                ctypes.c_uint64(g2l.data_ptr()),
                ctypes.c_uint64(active_slots.data_ptr()),
                ctypes.c_uint64(e2s.data_ptr()),
                ctypes.c_uint64(s2e.data_ptr()),
                ctypes.c_uint64(slot_stamp.data_ptr()),
                ctypes.c_uint64(freq_table.data_ptr()),
                ctypes.c_uint64(last_seen.data_ptr()),
                ctypes.c_uint64(slot_born.data_ptr()),
                ctypes.c_uint64(cooldown.data_ptr()),
                ctypes.c_uint64(lfu_meta.data_ptr()),
                ctypes.c_uint64(prom_src.data_ptr()),
                ctypes.c_uint64(prom_dst.data_ptr()),
                ctypes.c_uint64(num_prom.data_ptr()),
                ctypes.c_uint32(1),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(num_global),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(max_slots),
                ctypes.c_uint32(1),  # max_promote
                ctypes.c_uint32(1024),  # reset_window
                ctypes.c_uint32(0),  # cooldown_steps
                ctypes.c_uint32(0),  # min_tenure
                ctypes.c_uint32(1),  # admit_threshold
            ],
            use_pdl=use_pdl,
        )
        for h_t, d_t, u4 in ((host_w_up, w_up, u4_up), (host_w_dn, w_dn, u4_dn)):
            ergo_exl3_ep._launch(
                fns["ep_sm_copy_coalesced"],
                (16, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(h_t.data_ptr()),
                    ctypes.c_uint64(d_t.data_ptr()),
                    ctypes.c_uint64(prom_src.data_ptr()),
                    ctypes.c_uint64(prom_dst.data_ptr()),
                    ctypes.c_uint64(num_prom.data_ptr()),
                    ctypes.c_uint64(u4),
                ],
                use_pdl=use_pdl,
            )

    # Warmup on dedicated capture stream, then capture single CUDA graph used for BOTH S=64 & S<64.
    cap_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(cap_stream):
        launch_pdl_chain(int(cap_stream.cuda_stream))
    cap_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        launch_pdl_chain(int(cap_stream.cuda_stream))
    cap_stream.synchronize()

    # Path A: S=64 All-VRAM fast exit inside captured PDL CUDA graph.
    active_slots.fill_(64)
    e2s.copy_(torch.arange(e_local, dtype=torch.int32, device=dev))
    s2e.copy_(torch.arange(max_slots, dtype=torch.int32, device=dev))
    w_up.zero_()
    w_dn.zero_()
    lfu_meta.zero_()
    num_prom.fill_(-99)
    topk_ids.fill_(-1)
    topk_ids[0, 0] = 3

    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize(dev)
    assert int(num_prom.item()) == 0
    assert int(lfu_meta[2].item()) == 64
    assert int(lfu_meta[3].item()) == 0
    assert int(w_up.sum().item()) == 0 and int(w_dn.sum().item()) == 0

    # Path B: Elastic shrink S=24 (<64) + TinyLFU promote + coalesced SM copy inside SAME CUDA graph!
    active_slots.fill_(24)
    e2s.copy_(torch.arange(e_local, dtype=torch.int32, device=dev))
    s2e.copy_(torch.arange(max_slots, dtype=torch.int32, device=dev))
    slot_stamp.fill_(1)
    freq_table.zero_()
    last_seen.zero_()
    slot_born.zero_()
    cooldown.zero_()
    lfu_meta.zero_()
    w_up.zero_()
    w_dn.zero_()

    # Replay 1: route cold expert 40 -> promoted into slot < 24 and copied byte-exact from host_w_{up,dn}[40].
    topk_ids.fill_(-1)
    topk_ids[0, 0] = 40
    graph.replay()
    torch.cuda.synchronize(dev)
    assert int(num_prom.item()) == 1
    assert int(prom_src[0].item()) == 40
    dst0 = int(prom_dst[0].item())
    assert 0 <= dst0 < 24
    assert int(e2s[40].item()) == dst0
    assert int(s2e[dst0].item()) == 40
    assert int(lfu_meta[2].item()) == 24
    assert int(lfu_meta[3].item()) == 1
    assert torch.equal(w_up[dst0].cpu(), host_w_up[40])
    assert torch.equal(w_dn[dst0].cpu(), host_w_dn[40])

    # Replay 2: route a second cold expert 55 inside the same captured graph -> promoted & copied byte-exact!
    topk_ids.fill_(-1)
    topk_ids[0, 0] = 55
    graph.replay()
    torch.cuda.synchronize(dev)
    assert int(num_prom.item()) == 1
    assert int(prom_src[0].item()) == 55
    dst1 = int(prom_dst[0].item())
    assert 0 <= dst1 < 24
    assert int(e2s[55].item()) == dst1
    assert int(s2e[dst1].item()) == 55
    assert torch.equal(w_up[dst1].cpu(), host_w_up[55])
    assert torch.equal(w_dn[dst1].cpu(), host_w_dn[55])

    # End-to-end full PreparedExl3EpRoutedExperts CUDA Graph capture + replay with PDL + fast finalize!
    ex = _make_cuda_exl3_experts(device=dev, hidden=2048, inter=1024, seed=99)
    gen = torch.Generator(device="cpu").manual_seed(101)
    x = (torch.randn((4, 2048), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    ids = torch.tensor(
        [
            [0, 3, 12, 40, 70, 128, 200, 255],
            [1, 7, 19, 55, 80, 140, 210, 250],
            [2, 9, 25, 48, 90, 150, 220, 245],
            [4, 15, 33, 61, 100, 160, 230, 240],
        ],
        dtype=torch.int32,
        device=dev,
    )
    weights = torch.full((4, 8), 0.125, dtype=torch.float32, device=dev)
    live = torch.tensor([4], dtype=torch.int32, device=dev)
    out_graph = torch.full((4, 2048), float("nan"), dtype=torch.bfloat16, device=dev)

    monkeypatch.setenv("FLARE_ERGO_EXLR8_FAST_FINALIZE", "1")
    monkeypatch.setenv("FLARE_ERGO_EP_PDL", "1")
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PDL", "1")
    monkeypatch.setenv("FLARE_ERGO_EP_PARALLAX_K_SPARE", "0")
    prep = ergo_exl3_ep.PreparedExl3EpRoutedExperts(x, ex, ex.out_norm, ids)

    # Eager reference at S=64 All-VRAM.
    out_eager_s64 = prep(x, ids, weights, live).clone()
    torch.cuda.synchronize(dev)

    # Capture PreparedExl3EpRoutedExperts (PDL TinyLFU + 2x PDL SM-copy + PDL EXLR8 MoE + fast finalize).
    g_moe = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_stream):
        prep(x, ids, weights, live, out=out_graph)
    cap_stream.synchronize()
    with torch.cuda.graph(g_moe, stream=cap_stream):
        prep(x, ids, weights, live, out=out_graph)
    cap_stream.synchronize()

    out_graph.fill_(float("nan"))
    g_moe.replay()
    torch.cuda.synchronize(dev)
    torch.testing.assert_close(out_graph, out_eager_s64, atol=0.0, rtol=0.0)

    # Shrink active_slots -> 24 dynamically and replay SAME captured graph (cold experts via host/promote)!
    ex.active_slots.fill_(24)
    out_graph.fill_(float("nan"))
    g_moe.replay()
    torch.cuda.synchronize(dev)
    torch.testing.assert_close(out_graph, out_eager_s64, atol=0.0, rtol=0.0)
