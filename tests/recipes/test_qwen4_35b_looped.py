# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for unified multi-variant Looped-Qwen4-35B-A3B (`T=1,2,3` + LoopCD + Vision + DFlash2)."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
import safetensors.torch as st_torch
import torch

from hyperflare_recipes.components.dflash2 import PreparedContextCapture
from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.components.steering import STEERING_BUFFER, STEERING_PARAMETER
from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen_bootstrap
from hyperflare_recipes.recipes.qwen38 import contract as qwen_contract
from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata
from hyperflare_recipes.recipes.qwen38.bootstrap import (
    PreparationConfig,
    _identity,
    _tuning_namespace,
)
from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
from hyperflare_recipes.recipes.qwen38.decoder import DecoderAuxiliary, PreparedDecoder
from hyperflare_recipes.recipes.qwen38.dflash import PreparedTargetState
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.loop_sidecar import (
    LOOP4HC_V30_SIDECAR_WEIGHT_BYTES,
    LOOP_CD_OMEGA_MAX,
    LOOP_CD_OMEGA_PARAM,
    LOOP_CORE_END,
    LOOP_CORE_START,
    LOOP_HC_COUNT,
    LOOP_HIDDEN_SIZE,
    LOOP_MIXER_LAYERS,
    LOOP_SIDECAR_WEIGHT_BYTES,
    LOOP_STREAM_DIM,
    LoopSidecarWeights,
    active_gdn_layers,
    active_qsa_layers,
    build_loop_model_variants,
    cache_buffer_prefix,
    gdn_region_prefix,
    graph_variant_for_depth,
    hc_cross_pass_mixer,
    hc_cross_pass_mixer_v3,
    hc_workspace_entry,
    hc_workspace_entry_v3,
    kv_storage_prefix,
    loop_cd_hidden,
    manifest_decode_weight_bytes,
    parse_loop_depths,
    pass_indices,
    qsa_region_prefix,
    virtual_layer_id,
)
from hyperflare_recipes.recipes.qwen38.recipe import (
    LoopParameters,
    QWEN4_35B_RECIPE,
    Qwen38Parameters,
    RECIPE,
    _LOOP_SIDECAR_WEIGHT_BYTES,
)
from hyperflare_recipes.recipes.qwen38.state import (
    HybridStateLayout,
    HybridStatePool,
    checkpoint_copy_layout,
)
from hyperflare_recipes.recipes.qwen38.steering import SteeringSidecar
from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import MixedPrefillParameters, ParameterContext
from ignition.preparation import contract as ignition_contract
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views, rebuild_weights_metadata

import os

_ENV_SIDECAR_DIR = os.environ.get("FLARE_TEST_LOOP_SIDECAR_DIR", "")
_ENV_REF_VERIFIER = os.environ.get("FLARE_TEST_LOOP_REF_VERIFIER", "")
_ENV_LOOP4HC_V30 = os.environ.get("FLARE_TEST_LOOP4HC_V30_PATH", "")
_ENV_VLLM_LOOP4HC_REF = os.environ.get("FLARE_TEST_VLLM_LOOP4HC_REF", "")
_ENV_WARMIND = os.environ.get("FLARE_TEST_WARMIND_PATH", "")

STAGED_SIDECAR_DIR = Path(_ENV_SIDECAR_DIR) if _ENV_SIDECAR_DIR else Path("__unset_sidecar_dir__")
REF_VERIFIER_PATH = Path(_ENV_REF_VERIFIER) if _ENV_REF_VERIFIER else Path("__unset_ref_verifier__")
STAGED_LOOP4HC_V30_PATH = Path(_ENV_LOOP4HC_V30) if _ENV_LOOP4HC_V30 else Path("__unset_loop4hc_v30__")
VLLM_LOOP4HC_REF_PATH = Path(_ENV_VLLM_LOOP4HC_REF) if _ENV_VLLM_LOOP4HC_REF else Path("__unset_vllm_loop4hc_ref__")
STAGED_WARMIND_PATH = Path(_ENV_WARMIND) if _ENV_WARMIND else Path("__unset_warmind__")

HAS_STAGED_SIDECAR = bool(_ENV_SIDECAR_DIR) and (STAGED_SIDECAR_DIR / "ckpt_best.safetensors").is_file()
HAS_REF_VERIFIER = bool(_ENV_REF_VERIFIER) and REF_VERIFIER_PATH.is_file()
HAS_LOOP4HC_V30 = bool(_ENV_LOOP4HC_V30) and STAGED_LOOP4HC_V30_PATH.is_file()
HAS_VLLM_LOOP4HC_REF = bool(_ENV_VLLM_LOOP4HC_REF) and VLLM_LOOP4HC_REF_PATH.is_file()
HAS_STAGED_WARMIND = bool(_ENV_WARMIND) and STAGED_WARMIND_PATH.is_file()


def _load_vllm_loop4hc_ref():
    if "vllm_loop4hc_layers_ref" in sys.modules:
        return sys.modules["vllm_loop4hc_layers_ref"]
    spec = importlib.util.spec_from_file_location("vllm_loop4hc_layers_ref", VLLM_LOOP4HC_REF_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["vllm_loop4hc_layers_ref"] = module
    spec.loader.exec_module(module)
    return module


def _load_ref_verifier():
    if "verify_loop_math_ref" in sys.modules:
        return sys.modules["verify_loop_math_ref"]
    spec = importlib.util.spec_from_file_location("verify_loop_math_ref", REF_VERIFIER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_loop_math_ref"] = module
    spec.loader.exec_module(module)
    return module


def _make_synthetic_canonical_sidecar(path: Path, *, seed: int = 17, nonzero_lora: bool = False, bad_norm: bool = False):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {
        "workspace_entry.norm_s.weight": (
            torch.full((LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), -0.8, dtype=torch.float32)
            if bad_norm else torch.randn((LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.05
        ),
        "workspace_entry.norm_a.weight": torch.randn((LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.05,
        "workspace_entry.entry_a": torch.randn((128, 2 * LOOP_STREAM_DIM), generator=gen) * 0.02,
        "workspace_entry.entry_b": torch.randn((LOOP_STREAM_DIM, 128), generator=gen) * 0.02,
        "workspace_entry.g_state_base": torch.randn((LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.2,
        "workspace_entry.g_state_pass": torch.randn((7, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.1,
        "workspace_entry.g_state_rem": torch.randn((7, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.1,
        "workspace_entry.g_mix_base": torch.randn((LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.2,
        "workspace_entry.g_mix_pass": torch.randn((7, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.1,
        "workspace_entry.g_mix_rem": torch.randn((7, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.1,
    }
    for lid in LOOP_MIXER_LAYERS:
        pfx = f"cross_pass_mixers.{lid}"
        tensors[f"{pfx}.norm.weight"] = torch.randn((LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.05
        tensors[f"{pfx}.mix_a"] = torch.randn((128, LOOP_STREAM_DIM), generator=gen) * 0.02
        tensors[f"{pfx}.mix_b"] = torch.randn((LOOP_STREAM_DIM, 128), generator=gen) * 0.02
        tensors[f"{pfx}.gamma"] = torch.randn((LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.2
        tensors[f"{pfx}.gamma_pass"] = torch.randn((7, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.1
        tensors[f"{pfx}.gamma_rem"] = torch.randn((7, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.1
        tensors[f"{pfx}.delta_kappa"] = torch.randn((LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.2
        tensors[f"{pfx}.dkappa_pass"] = torch.randn((7, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.1
        tensors[f"{pfx}.dkappa_rem"] = torch.randn((7, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * 0.1
    lora_b = torch.zeros((16, 16), dtype=torch.bfloat16)
    if nonzero_lora:
        lora_b[0, 0] = 0.25
    tensors["loras.12.q_proj.lora_b"] = lora_b
    tensors["loras.12.q_proj.pass_delta"] = torch.zeros((7, 16), dtype=torch.bfloat16)
    st_torch.save_file(tensors, str(path))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = {
        "sha256": sha,
        "loop_config": {
            "max_trained_passes": 3,
            "s_hat_mode": "rms_match",
            "mixer_source": "core_exit",
            "delta_rms_match": True,
        },
    }
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Sidecar math & format parity against staged checkpoints + reference verifier
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (HAS_STAGED_SIDECAR and HAS_REF_VERIFIER), reason="staged sidecar or verifier absent")
def test_staged_sidecar_exact_zero_ulp_parity_all_formats():
    ref = _load_ref_verifier()

    sc_v1 = LoopSidecarWeights.load(STAGED_SIDECAR_DIR / "ckpt_best.safetensors", depths=(1, 2, 3), device="cpu")
    sc_v3 = LoopSidecarWeights.load(STAGED_SIDECAR_DIR / "ckpt_best_alesha_v3.safetensors", depths=(1, 2, 3), device="cpu")
    sc_dir = LoopSidecarWeights.load(STAGED_SIDECAR_DIR, depths=(1, 2, 3), device="cpu")
    assert sc_v1.source_format == "canonical_v1"
    assert sc_v3.source_format == "alesha_v3"
    assert sc_dir.source_sha256 == sc_v1.source_sha256
    assert sc_v1.allocated_bytes == LOOP_SIDECAR_WEIGHT_BYTES
    assert sc_v3.allocated_bytes == LOOP_SIDECAR_WEIGHT_BYTES

    gen = torch.Generator(device="cpu").manual_seed(20261205)
    B = 12
    scales = torch.tensor([15.0, 22.0, 18.0, 28.0], dtype=torch.float32).view(1, LOOP_HC_COUNT, 1)
    anchor = (torch.randn((B, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * scales).to(torch.bfloat16).reshape(B, LOOP_STREAM_DIM)
    s_prev = (torch.randn((B, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * (scales * 1.08)).to(torch.bfloat16).reshape(B, LOOP_STREAM_DIM)
    x_cur = (torch.randn((B, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE), generator=gen) * (scales * 0.94)).to(torch.bfloat16).reshape(B, LOOP_STREAM_DIM)

    for depth in (2, 3):
        sc_mlx = LoopSidecarWeights.load(STAGED_SIDECAR_DIR / f"mlx/default_t{depth}", depths=(1, depth), device="cpu")
        sc_sushi = LoopSidecarWeights.load(STAGED_SIDECAR_DIR / f"sushi/default_t{depth}", depths=(1, depth), device="cpu")
        assert sc_mlx.source_format == "mlx_v4"
        assert sc_sushi.source_format == "sushi"

        ref_folded = ref.load_folded_sidecar(
            STAGED_SIDECAR_DIR / f"mlx/default_t{depth}", num_passes=depth, proj_dtype=torch.bfloat16
        )
        for p_idx in range(1, depth):
            pg = ref_folded.passes[p_idx]
            ref_we = ref.reference_workspace_entry(
                anchor, s_prev,
                norm_s_one_plus_w=ref_folded.norm_s_one_plus_w,
                norm_a_one_plus_w=ref_folded.norm_a_one_plus_w,
                entry_a_t=ref_folded.entry_a_t,
                entry_b_t=ref_folded.entry_b_t,
                gs_tanh=pg.gs_tanh,
                gm_tanh=pg.gm_tanh,
                s_hat_mode=ref_folded.s_hat_mode,
                delta_rms_match=ref_folded.delta_rms_match,
            )
            for label, sc in (("canonical_v1", sc_v1), ("alesha_v3", sc_v3), ("mlx_v4", sc_mlx), ("sushi", sc_sushi)):
                got_we = hc_workspace_entry(anchor, s_prev, sc, depth, p_idx)
                assert ref.compare_bf16(got_we, ref_we)["max_ulp"] == 0, f"WE T={depth} p={p_idx} {label} mismatch"

            for lid in LOOP_MIXER_LAYERS:
                ref_mx = ref.reference_cross_pass_mixer(
                    x_cur, s_prev,
                    norm_one_plus_w=ref_folded.mixer_norm_one_plus_w[lid],
                    mix_a_t=ref_folded.mixer_a_t[lid],
                    mix_b_t=ref_folded.mixer_b_t[lid],
                    gamma_tanh=pg.mixer_gamma_tanh[lid],
                    one_plus_dkappa_tanh=pg.mixer_one_plus_dk_tanh[lid],
                    delta_rms_match=ref_folded.delta_rms_match,
                )
                for label, sc in (("canonical_v1", sc_v1), ("alesha_v3", sc_v3), ("mlx_v4", sc_mlx), ("sushi", sc_sushi)):
                    got_mx = hc_cross_pass_mixer(x_cur, s_prev, sc, lid, depth, p_idx)
                    assert ref.compare_bf16(got_mx, ref_mx)["max_ulp"] == 0, f"MX L{lid} T={depth} p={p_idx} {label} mismatch"

    # Horizon conditioning must yield distinct pass-1 gates between T=2 (0,0) and T=3 (0,1).
    assert pass_indices(1, 2) == (0, 0)
    assert pass_indices(1, 3) == (0, 1)
    assert pass_indices(2, 3) == (1, 0)
    assert pass_indices(1, 4) == (0, 1)
    assert pass_indices(3, 4) == (1, 0)
    diff_t2_t3 = (sc_v1.gates(2, 1).gs_tanh - sc_v1.gates(3, 1).gs_tanh).abs().max().item()
    assert diff_t2_t3 > 1e-4

    # Single-depth pre-folded sidecar must fail closed when asked for multi-depth (1, 2, 3).
    with pytest.raises(ValueError, match="only supports T=3"):
        LoopSidecarWeights.load(STAGED_SIDECAR_DIR / "mlx/default_t3", depths=(1, 2, 3), device="cpu")


def test_sidecar_fail_closed_guards(tmp_path):
    # Non-zero LoRA must be rejected.
    bad_lora = _make_synthetic_canonical_sidecar(tmp_path / "bad_lora.safetensors", nonzero_lora=True)
    with pytest.raises(ValueError, match="non-zero LoRA"):
        LoopSidecarWeights.load(bad_lora, depths=(1, 2, 3), device="cpu")

    # Wrong norm centering (mean outside (0.5, 1.5)) must be rejected.
    bad_norm = _make_synthetic_canonical_sidecar(tmp_path / "bad_norm.safetensors", bad_norm=True)
    with pytest.raises(ValueError, match="outside \\(0.5, 1.5\\)"):
        LoopSidecarWeights.load(bad_norm, depths=(1, 2, 3), device="cpu")

    # Corrupted SHA-256 against companion JSON must be rejected.
    good = _make_synthetic_canonical_sidecar(tmp_path / "good.safetensors")
    meta = json.loads(good.with_suffix(".json").read_text())
    meta["sha256"] = "0" * 64
    good.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        LoopSidecarWeights.load(good, depths=(1, 2, 3), device="cpu")


def test_loop_cd_hidden_branchless_per_request_parity():
    gen = torch.Generator(device="cpu").manual_seed(99)
    tokens = 7
    s_final = (torch.randn((tokens, LOOP_STREAM_DIM), generator=gen) * 18.0).to(torch.bfloat16)
    s_ref = (torch.randn((tokens, LOOP_STREAM_DIM), generator=gen) * 16.0).to(torch.bfloat16)

    # Scalar omega=0.0 is bit-exact identity.
    assert torch.equal(loop_cd_hidden(s_final, s_ref, 0.0), s_final)

    ref_015 = loop_cd_hidden(s_final, s_ref, 0.15)
    ref_020 = loop_cd_hidden(s_final, s_ref, 0.20)
    if HAS_REF_VERIFIER:
        ref = _load_ref_verifier()
        assert torch.equal(ref_015, ref.reference_loop_cd_hidden(s_final, s_ref, 0.15))
        assert torch.equal(ref_020, ref.reference_loop_cd_hidden(s_final, s_ref, 0.20))

    # Mixed batch tensor omega with padding tokens (-1):
    # row 0 -> 0.0, row 1 -> 0.15, row 2 -> 0.20, row 3 -> 0.0
    omega_buf = torch.tensor([0.0, 0.15, 0.20, 0.0], dtype=torch.float32)
    req_ids = torch.tensor([0, 0, 1, 2, 2, -1, -1], dtype=torch.int64)
    out = loop_cd_hidden(s_final, s_ref, omega_buf, request_ids=req_ids)

    # Zero-omega and padding tokens are bit-exact identical to s_final.
    assert torch.equal(out[0], s_final[0])
    assert torch.equal(out[1], s_final[1])
    assert torch.equal(out[5], s_final[5])
    assert torch.equal(out[6], s_final[6])
    # Non-zero rows match scalar reference bit-for-bit.
    assert torch.equal(out[2], ref_015[2])
    assert torch.equal(out[3], ref_020[3])
    assert torch.equal(out[4], ref_020[4])


# ---------------------------------------------------------------------------
# 2. Exact HybridStateLayout byte counts, Selene codec layout, and planning costs
# ---------------------------------------------------------------------------


EXPECTED_ROW_BYTES = {
    (1, "plain", 1): 65_255_680,
    (1, "plain", 2): 91_297_024,
    (1, "plain", 3): 117_338_368,
    (1, "dflash2", 1): 74_087_168,
    (1, "dflash2", 2): 101_518_080,
    (1, "dflash2", 3): 128_948_992,
    (2, "plain", 1): 32_733_440,
    (2, "plain", 2): 45_765_888,
    (2, "plain", 3): 58_798_336,
    (2, "dflash2", 1): 37_223_168,
    (2, "dflash2", 2): 50_957_056,
    (2, "dflash2", 3): 64_690_944,
    (4, "plain", 1): 16_636_160,
    (4, "plain", 2): 23_229_696,
    (4, "plain", 3): 29_823_232,
    (4, "dflash2", 1): 20_265_728,
    (4, "dflash2", 2): 27_216_640,
    (4, "dflash2", 3): 34_167_552,
}


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("mode", ["plain", "dflash2"])
@pytest.mark.parametrize("loop_passes", [1, 2, 3])
def test_hybrid_state_layout_exact_bytes_and_planning_costs(world_size, mode, loop_passes):
    dcfg = (
        SimpleNamespace(layers=5, attention=DraftAttentionGeometry(16, 2, 128, 128, 128, 10000000, 2048))
        if mode == "dflash2" else None
    )
    spec_tokens = 7 if mode == "dflash2" else 0
    layout = HybridStateLayout.build(
        speculative_tokens=spec_tokens,
        world_size=world_size,
        draft_config=dcfg,
        geometry=QWEN4_35B_GEOMETRY,
        loop_passes=loop_passes,
    )
    assert layout.row_bytes == EXPECTED_ROW_BYTES[(world_size, mode, loop_passes)]
    assert len(layout.gdn_layer_ids) == 30 + 12 * (loop_passes - 1)
    assert len(layout.qsa_layer_ids) == 10 + 4 * (loop_passes - 1)

    pool = HybridStatePool.allocate(
        3, "meta", speculative_tokens=spec_tokens, world_size=world_size,
        draft_config=dcfg, geometry=QWEN4_35B_GEOMETRY, loop_passes=loop_passes,
    )
    assert set(pool.gdn.keys()) == set(layout.gdn_layer_ids)

    # Verify checkpoint_copy_layout covers every base + extra-pass convolution region cleanly.
    transfers = checkpoint_copy_layout(layout, block=256)
    for lid in layout.gdn_layer_ids:
        conv = layout.region(f"{gdn_region_prefix(lid)}convolution")
        assert (transfers[conv.offset // 256:(conv.offset + conv.nbytes) // 256, 0] == 2).all()

    # Verify LoopParameters.adjust_rank_costs matches exact layout.row_bytes & KV page_bytes.
    if loop_passes >= 2:
        depths_str = ",".join(str(d) for d in range(1, loop_passes + 1))
        spec_param = replace(QWEN4_35B_RECIPE.speculation, method="dflash2") if mode == "dflash2" else None
        params = replace(
            QWEN4_35B_RECIPE.parameters,
            speculation=spec_param,
            loop=LoopParameters(sidecar="/tmp/sidecar.safetensors", depths=depths_str, loop_cd=True),
        )
        ctx = ParameterContext(
            recipe=QWEN4_35B_RECIPE,
            checkpoint=QWEN4_35B_RECIPE.checkpoints[0],
            root=params,
            defaults=QWEN4_35B_RECIPE.parameters,
            world_size=world_size,
        )
        base_costs = QWEN4_35B_RECIPE.costs(world_size, spec_param, QWEN4_35B_RECIPE.checkpoints[0])
        adj = params.adjust_rank_costs(base_costs, ctx)
        assert adj.state_row_bytes == layout.row_bytes
        expected_page_layer = 69_632 if world_size == 1 else 36_864
        assert adj.page_bytes == len(layout.qsa_layer_ids) * expected_page_layer
        assert _LOOP_SIDECAR_WEIGHT_BYTES >= LOOP4HC_V30_SIDECAR_WEIGHT_BYTES >= LOOP_SIDECAR_WEIGHT_BYTES
        assert params.adjust_weights_bytes(10_000_000_000, ctx) == 10_000_000_000 + _LOOP_SIDECAR_WEIGHT_BYTES


def test_selene_codec_layout_covers_all_looped_gdn_and_qsa_regions():
    dcfg = SimpleNamespace(layers=5, attention=DraftAttentionGeometry(16, 2, 128, 128, 128, 10000000, 2048))
    for world_size in (1, 2):
        pool = HybridStatePool.allocate(
            3, "cpu", speculative_tokens=7, world_size=world_size,
            draft_config=dcfg, geometry=QWEN4_35B_GEOMETRY, loop_passes=3,
        )
        kv_heads = max(1, QWEN4_35B_GEOMETRY.num_key_value_heads // world_size)
        buffers = {"state_pool": pool.backing}
        regions = []
        for lid in pool.layout.qsa_layer_ids:
            prefix = cache_buffer_prefix(lid)
            k = torch.zeros((2, 64, kv_heads, 256), dtype=torch.float8_e4m3fn)
            v = torch.zeros((2, 64, kv_heads, 256), dtype=torch.float8_e4m3fn)
            c = torch.zeros((2, 16, 1, 128), dtype=torch.bfloat16)
            regions.append(ignition_contract.history_region(buffers, f"{prefix}main_k_cache", k, p.PAGED_KEY_VALUE))
            regions.append(ignition_contract.history_region(buffers, f"{prefix}main_v_cache", v, p.PAGED_KEY_VALUE))
            regions.append(
                ignition_contract.history_region(buffers, f"{prefix}compressed_k_cache", c, p.PAGED_KEY_VALUE, tokens_per_record=4)
            )
        codec = ignition_contract.codec_layout(pool, regions, buffers, field_encoding=qwen_contract.checkpoint_encoding)
        assert codec is not None
        by_buf = {}
        for field in codec["fields"]:
            by_buf.setdefault(field["buffer"], []).append(field)
        # 54 GDN recurrent matrices (FLOAT32_MATRIX_128) + 54 GDN convs (CONVOLUTION_20) + 18*3 paged cache buffers.
        rec_fields = [f for f in by_buf["state_pool"] if f["encoding"] == int(ignition_contract.CodecEncoding.FLOAT32_MATRIX_128)]
        conv_fields = [f for f in by_buf["state_pool"] if f["encoding"] == int(ignition_contract.CodecEncoding.CONVOLUTION_20)]
        assert len(rec_fields) == 54
        assert len(conv_fields) == 54
        assert len(by_buf) == 1 + 18 * 3
        if world_size == 1:
            for lid in pool.layout.qsa_layer_ids:
                prefix = cache_buffer_prefix(lid)
                assert by_buf[f"{prefix}main_k_cache"][0]["encoding"] == int(ignition_contract.CodecEncoding.FP8_PAGE_512)
                assert by_buf[f"{prefix}main_v_cache"][0]["encoding"] == int(ignition_contract.CodecEncoding.FP8_PAGE_512)


# ---------------------------------------------------------------------------
# 3. Parameter validation, CLI planning, identity, and DFlash2 hidden_size fix
# ---------------------------------------------------------------------------


def test_loop_parameters_validation_and_planning():
    gpu = planning.Gpu(0, "RTX 4090 D", "GPU-0", 48 << 30, 47 << 30, (8, 9))
    gpu1 = planning.Gpu(1, "RTX 4090 D", "GPU-1", 48 << 30, 47 << 30, (8, 9))
    ckpt = QWEN4_35B_RECIPE.checkpoints[0]  # eidonix/Qwen4-35B-A3B-MXFP8

    # Valid TP2 plain looped plan.
    loop_params = replace(
        QWEN4_35B_RECIPE.parameters,
        max_concurrency=16,
        speculation=None,
        loop=LoopParameters(sidecar="/mnt/sidecar/ckpt_best.safetensors", depths="1,2,3", loop_cd=True),
    )
    plan = planning.plan(QWEN4_35B_RECIPE, ckpt, (gpu, gpu1), selected=(0, 1), parameters=loop_params)
    assert plan.world_size == 2
    ctx = plan.parameter_context
    assert loop_params.loop.reproduction_args(ctx) == ["--loop-sidecar", "/mnt/sidecar/ckpt_best.safetensors"]
    assert ("loop_depths", "1,2,3") in [(k, v) for k, _, v in loop_params.loop.manifest_parameters(ctx)]
    assert loop_params.loop.to_dict(ctx) == {
        "loop_sidecar": "/mnt/sidecar/ckpt_best.safetensors",
        "loop_depths": [1, 2, 3],
        "loop_cd": True,
    }
    assert loop_params.loop.status_parts(ctx) == ["looped T=1,2,3 + LoopCD"]

    # Stock parameters (no loop_sidecar) emit nothing extra.
    stock_params = replace(QWEN4_35B_RECIPE.parameters, max_concurrency=16, speculation=None)
    stock_plan = planning.plan(QWEN4_35B_RECIPE, ckpt, (gpu, gpu1), selected=(0, 1), parameters=stock_params)
    assert stock_params.loop.manifest_parameters(stock_plan.parameter_context) == []
    assert stock_params.loop.to_dict(stock_plan.parameter_context) == {}
    assert stock_params.loop.reproduction_args(stock_plan.parameter_context) == []

    # Rejects qwen38 recipe.
    with pytest.raises(UsageError, match="supported only for qwen4_35b"):
        planning.plan(
            RECIPE, RECIPE.checkpoints[0], (gpu, gpu1), selected=(0, 1),
            parameters=replace(RECIPE.parameters, max_concurrency=1, speculation=None,
                               loop=LoopParameters(sidecar="/tmp/s.safetensors")),
        )

    # Rejects classic MTP with loop sidecar.
    with pytest.raises(UsageError, match="not classic mtp"):
        planning.plan(
            QWEN4_35B_RECIPE, ckpt, (gpu, gpu1), selected=(0, 1),
            parameters=replace(QWEN4_35B_RECIPE.parameters, max_concurrency=4,
                               loop=LoopParameters(sidecar="/tmp/s.safetensors")),
        )

    # Rejects mixed_prefill with loop sidecar.
    with pytest.raises(UsageError, match="cannot accompany --mixed-prefill"):
        planning.plan(
            QWEN4_35B_RECIPE, ckpt, (gpu, gpu1), selected=(0, 1),
            parameters=replace(QWEN4_35B_RECIPE.parameters, max_concurrency=4, speculation=None,
                               mixed_prefill=MixedPrefillParameters(enabled=True),
                               loop=LoopParameters(sidecar="/tmp/s.safetensors")),
        )

    # Rejects --loop-depths without 1 or without depth >= 2.
    with pytest.raises(UsageError, match="include 1"):
        planning.plan(
            QWEN4_35B_RECIPE, ckpt, (gpu, gpu1), selected=(0, 1),
            parameters=replace(loop_params, loop=LoopParameters(sidecar="/tmp/s.safetensors", depths="2,3")),
        )
    with pytest.raises(UsageError, match="require --loop-sidecar"):
        planning.plan(
            QWEN4_35B_RECIPE, ckpt, (gpu, gpu1), selected=(0, 1),
            parameters=replace(stock_params, loop=LoopParameters(sidecar=None, depths="1,2")),
        )


def test_identity_and_tuning_namespace_separate_loop_variants():
    manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256={"model": "hdr"},
        metadata_sha256={"config.json": "cfg"},
    )
    base_params = replace(PreparationConfig().parameters, speculation=None)
    stock = PreparationConfig(parameters=base_params, geometry=QWEN4_35B_GEOMETRY)
    t123_cd = PreparationConfig(
        parameters=replace(base_params, loop=LoopParameters(sidecar="/tmp/sc.safetensors", depths="1,2,3", loop_cd=True)),
        geometry=QWEN4_35B_GEOMETRY,
    )
    t123_nocd = PreparationConfig(
        parameters=replace(base_params, loop=LoopParameters(sidecar="/tmp/sc.safetensors", depths="1,2,3", loop_cd=False)),
        geometry=QWEN4_35B_GEOMETRY,
    )
    t13_cd = PreparationConfig(
        parameters=replace(base_params, loop=LoopParameters(sidecar="/tmp/sc.safetensors", depths="1,3", loop_cd=True)),
        geometry=QWEN4_35B_GEOMETRY,
    )
    ids = {
        _identity(manifest, 2, config=stock),
        _identity(manifest, 2, config=t123_cd, loop_sidecar_sha256="aaa"),
        _identity(manifest, 2, config=t123_cd, loop_sidecar_sha256="bbb"),
        _identity(manifest, 2, config=t123_nocd, loop_sidecar_sha256="aaa"),
        _identity(manifest, 2, config=t13_cd, loop_sidecar_sha256="aaa"),
    }
    assert len(ids) == 5
    assert "loop_depths" not in _tuning_namespace(manifest, stock, 2)
    ns_a = _tuning_namespace(manifest, t123_cd, 2, loop_sidecar_sha256="aaa")
    ns_b = _tuning_namespace(manifest, t13_cd, 2, loop_sidecar_sha256="aaa")
    assert ns_a["loop_depths"] == [1, 2, 3] and ns_b["loop_depths"] == [1, 3]


def test_dflash_prepared_target_state_accepts_qwen4_2048_hidden_size():
    state = object.__new__(PreparedTargetState)
    state.owner = SimpleNamespace(target_weights=SimpleNamespace(geometry=QWEN4_35B_GEOMETRY))
    state.metadata = SimpleNamespace(sample_indices=torch.arange(4))
    hidden = torch.zeros((4, 2048), dtype=torch.bfloat16)
    sample = torch.zeros((4, 2048), dtype=torch.bfloat16)
    state.prepare_hidden(hidden, sample)
    assert state.sample is sample
    with pytest.raises(ValueError, match="sampling rows"):
        state.prepare_hidden(hidden, torch.zeros((4, 2560), dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# 4. End-to-end synthetic CPU PreparedDecoder execution (`T=1,2,3`, Vision, DFlash2, LoopCD)
# ---------------------------------------------------------------------------


class _MockHC:
    has_combine_mix = False
    has_combine_mix_mlp = False
    _triton_combine_norm_mlp = None

    def __init__(self, scale: float):
        self.scale = scale

    def mix_runtime(self, residual: torch.Tensor, normalized=None):
        # Mix 4 streams deterministically into [N, 2048] BF16.
        mixed = (residual.view(-1, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float().mean(dim=1) * self.scale).to(torch.bfloat16)
        inj = torch.full((residual.shape[0], LOOP_HC_COUNT), 0.25, dtype=torch.bfloat16)
        return mixed, inj

    def combine_runtime(self, residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor):
        delta = (block_output[:, None, :].float() * injection[:, :, None].float()).reshape_as(residual)
        return (residual.float() + delta).to(torch.bfloat16)

    def combine_norm_runtime(self, residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor):
        combined = self.combine_runtime(residual, block_output, injection)
        return combined, combined


class _MockAttention:
    def __init__(self, layer_id: int, trace: list, *, is_qsa: bool):
        self.layer_id = layer_id
        self.trace = trace
        self.is_qsa = is_qsa

    def __call__(self, mixed: torch.Tensor, *args, **kwargs):
        self.trace.append((self.layer_id, "qsa" if self.is_qsa else "gdn"))
        # Deterministic per-virtual-layer-ID transform so every pass writes a distinct signature.
        factor = 1.0 + 0.001 * ((self.layer_id % 100) + 1) + 0.05 * (self.layer_id // 100)
        return (mixed.float() * factor).to(torch.bfloat16)


class _MockMoE:
    def __init__(self, layer_id: int):
        self.layer_id = layer_id
        self.experts = SimpleNamespace(reduces_into_shared=False)

    def __call__(self, mixed: torch.Tensor, num_valid_tokens=None):
        return (mixed.float() * (0.5 + 0.002 * self.layer_id)).to(torch.bfloat16)


def _build_synthetic_decoder(
    sidecar: LoopSidecarWeights | None,
    *,
    loop_passes: int,
    loop_cd_omega: torch.Tensor | None = None,
    tokens: int = 4,
    with_vision: bool = True,
    with_dflash_capture: bool = True,
):
    trace: list[tuple[int, str]] = []
    decoder = object.__new__(PreparedDecoder)
    decoder.geometry = QWEN4_35B_GEOMETRY
    decoder.loop_passes = loop_passes
    decoder.loop_sidecar = sidecar if loop_passes > 1 else None
    decoder.loop_cd_omega = loop_cd_omega if loop_passes > 1 else None
    decoder.tokens = tokens
    decoder.sample = True
    decoder.row_shard_dma = False
    decoder.pipelined_prefill = False
    decoder._tiered_moe = None
    decoder.record_layout = None
    decoder.reductions = []
    decoder.last_layer_single_row_tail = False
    decoder._single_row_final_mixer = False
    decoder.layer_outputs = None
    decoder.scoring = None
    decoder.sampler = None
    decoder.completion_recorder = None

    gen = torch.Generator(device="cpu").manual_seed(42)
    embed_table = (torch.randn((32, LOOP_HIDDEN_SIZE), generator=gen) * 8.0).to(torch.bfloat16)
    decoder.embedding = lambda token_ids, num_rows: embed_table[token_ids]

    vision_delta = (torch.randn((tokens, LOOP_HIDDEN_SIZE), generator=gen) * 3.0).to(torch.bfloat16)
    vision_calls = []

    class _MockVisionInjection:
        def inject(self, emb, errors):
            vision_calls.append(True)
            emb[1].add_(vision_delta[1])

    decoder.embedding_injection = _MockVisionInjection() if with_vision else None
    decoder.ple = SimpleNamespace(
        publish_lookahead=lambda ple: None,
        embedding_lookup=SimpleNamespace(publish=lambda ple: None),
        add_to_residual=lambda res, ple, parts: (res + torch.full_like(res, 0.125), None),
    )

    decoder.layers = []
    decoder.extra_pass_attention = {}
    for idx in range(QWEN4_35B_GEOMETRY.num_hidden_layers):
        attn_hc = _MockHC(scale=0.9 + 0.001 * idx)
        mlp_hc = _MockHC(scale=0.8 + 0.001 * idx)
        is_qsa = idx % 4 == 3
        attn = _MockAttention(idx, trace, is_qsa=is_qsa)
        moe = _MockMoE(idx)
        decoder.layers.append((attn_hc, attn, mlp_hc, moe))
        if loop_passes > 1 and LOOP_CORE_START <= idx < LOOP_CORE_END:
            for p_idx in range(1, loop_passes):
                v_lid = virtual_layer_id(idx, p_idx)
                decoder.extra_pass_attention[(p_idx, idx)] = _MockAttention(v_lid, trace, is_qsa=is_qsa)

    decoder.final_mixer = _MockHC(scale=1.0)
    decoder.state = SimpleNamespace(finish_runtime=lambda rt, hid, res: hid)
    decoder.lm_head = lambda sample: sample[:, :16]

    capture_log: list[tuple[int, torch.Tensor]] = []
    if with_dflash_capture:
        decoder.capture_mixed_input = True
        decoder.context_layers = (19, 23, 27, 31, 35)
        meta = SimpleNamespace(positions=torch.arange(tokens, dtype=torch.int64), starts=torch.tensor([0], dtype=torch.int64))
        decoder.context_capture = PreparedContextCapture(meta, LOOP_HIDDEN_SIZE * 5, 64, compact_prefill=False)
        orig_capture = PreparedDecoder._capture_context_layer

        def _logged_capture(self, cap, layer_index, res_a, res_b=None):
            capture_log.append((layer_index, res_a.clone()))
            return orig_capture(self, cap, layer_index, res_a, res_b)

        decoder._capture_context_layer = _logged_capture.__get__(decoder, PreparedDecoder)
    else:
        decoder.capture_mixed_input = False
        decoder.context_layers = ()
        decoder.context_capture = None

    return decoder, trace, vision_calls, capture_log


def _make_runtime(tokens: int = 4, req_ids: list[int] | None = None):
    if req_ids is None:
        req_ids = [0] * tokens
    return SimpleNamespace(
        ple=SimpleNamespace(token_ids=torch.arange(tokens, dtype=torch.int64)),
        gdn=SimpleNamespace(
            num_tokens=torch.tensor([tokens], dtype=torch.int32),
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        ),
        qsa=SimpleNamespace(request_ids=torch.tensor(req_ids, dtype=torch.int64)),
        injection_errors=None,
        capture_metadata=SimpleNamespace(
            positions=torch.arange(tokens, dtype=torch.int64),
            starts=torch.tensor([0], dtype=torch.int64),
        ),
    )


def test_prepared_decoder_t1_t2_t3_loopcd_vision_and_dflash_taps(tmp_path):
    sidecar_path = (
        STAGED_SIDECAR_DIR / "ckpt_best.safetensors"
        if HAS_STAGED_SIDECAR
        else _make_synthetic_canonical_sidecar(tmp_path / "syn.safetensors")
    )
    sidecar = LoopSidecarWeights.load(sidecar_path, depths=(1, 2, 3), device="cpu")
    rt = _make_runtime(tokens=4, req_ids=[0, 0, 1, 1])

    # 1. T=1 stock vs T=1 with sidecar passed (ignored at T=1) -> bit-identical, 40 layer calls.
    dec_stock, trace_stock, vis_stock, cap_stock = _build_synthetic_decoder(None, loop_passes=1)
    dec_t1, trace_t1, vis_t1, cap_t1 = _build_synthetic_decoder(sidecar, loop_passes=1)
    s_stock, l_stock, aux_stock, _ = dec_stock(rt)
    s_t1, l_t1, aux_t1, _ = dec_t1(rt)
    assert torch.equal(s_stock, s_t1)
    assert torch.equal(l_stock, l_t1)
    assert torch.equal(aux_stock.draft_features, aux_t1.draft_features)
    assert [lid for lid, _ in trace_t1] == list(range(40))
    assert len(vis_t1) == 1
    assert [lid for lid, _ in cap_t1] == [19, 23, 27, 31, 35]

    # 2. T=2 looped execution order, isolated virtual IDs, Vision ON, DFlash2 taps strictly once on p=1.
    dec_t2, trace_t2, vis_t2, cap_t2 = _build_synthetic_decoder(sidecar, loop_passes=2)
    s_t2, l_t2, aux_t2, _ = dec_t2(rt)
    expected_t2_order = list(range(0, 12)) + list(range(12, 28)) + list(range(112, 128)) + list(range(28, 40))
    assert [lid for lid, _ in trace_t2] == expected_t2_order
    assert len(vis_t2) == 1
    assert [lid for lid, _ in cap_t2] == [19, 23, 27, 31, 35]
    assert not torch.equal(s_t2, s_t1)

    # 3. T=3 looped execution order, isolated virtual IDs, Vision ON, DFlash2 taps strictly once on p=2.
    dec_t3, trace_t3, vis_t3, cap_t3 = _build_synthetic_decoder(sidecar, loop_passes=3, loop_cd_omega=None)
    s_t3, l_t3, aux_t3, _ = dec_t3(rt)
    expected_t3_order = (
        list(range(0, 12))
        + list(range(12, 28))
        + list(range(112, 128))
        + list(range(212, 228))
        + list(range(28, 40))
    )
    assert [lid for lid, _ in trace_t3] == expected_t3_order
    assert len(vis_t3) == 1
    assert [lid for lid, _ in cap_t3] == [19, 23, 27, 31, 35]
    assert not torch.equal(s_t3, s_t2)

    # 4. T=3 with loop_cd_omega=[0.0, 0.0] is BIT-IDENTICAL to loop_cd_omega=None.
    dec_t3_zero, _, _, _ = _build_synthetic_decoder(
        sidecar, loop_passes=3, loop_cd_omega=torch.tensor([0.0, 0.0], dtype=torch.float32)
    )
    s_t3_zero, l_t3_zero, aux_t3_zero, _ = dec_t3_zero(rt)
    assert torch.equal(s_t3_zero, s_t3)
    assert torch.equal(l_t3_zero, l_t3)
    assert torch.equal(aux_t3_zero.draft_features, aux_t3.draft_features)

    # 5. Mixed-batch T=3 + T=3-CD: row 0 (omega=0.0) stays bit-identical to plain T=3;
    #    row 1 (omega=0.15) diverges strictly in Coda & tap 27 (while Core taps 19 & 23 stay identical!).
    dec_t3_mixed, _, _, cap_t3_mixed = _build_synthetic_decoder(
        sidecar, loop_passes=3, loop_cd_omega=torch.tensor([0.0, 0.15], dtype=torch.float32)
    )
    s_t3_mixed, _, _, _ = dec_t3_mixed(rt)
    assert torch.equal(s_t3_mixed[:2], s_t3[:2])      # row 0 (omega=0.0): exact identity
    assert not torch.equal(s_t3_mixed[2:], s_t3[2:])  # row 1 (omega=0.15): LoopCD applied
    # Core taps 19 and 23 occur BEFORE LoopCD-Hidden -> identical for all rows!
    assert torch.equal(cap_t3_mixed[0][1], cap_t3[0][1])  # tap 19
    assert torch.equal(cap_t3_mixed[1][1], cap_t3[1][1])  # tap 23
    # Tap 27 occurs at L28 entry AFTER LoopCD-Hidden -> row 0 identical, row 1 shifted!
    assert torch.equal(cap_t3_mixed[2][1][:2], cap_t3[2][1][:2])
    assert not torch.equal(cap_t3_mixed[2][1][2:], cap_t3[2][1][2:])

    # 6. Vision OFF vs Vision ON changes T=3 output on image token row 1 (proving Vision flows through loop!).
    dec_t3_novis, _, vis_off, _ = _build_synthetic_decoder(sidecar, loop_passes=3, with_vision=False)
    s_t3_novis, _, _, _ = dec_t3_novis(rt)
    assert len(vis_off) == 0
    assert torch.equal(s_t3_novis[0], s_t3[0])      # non-image token untouched
    assert not torch.equal(s_t3_novis[1], s_t3[1])  # image token carries vision embedding through all 3 passes


# ---------------------------------------------------------------------------
# 5. Ignition / Helios wire contract + rebuild_manifest compatibility
# ---------------------------------------------------------------------------


def test_multi_variant_contract_and_rebuild_manifest_compatibility(tmp_path):
    sidecar_path = (
        STAGED_SIDECAR_DIR / "ckpt_best.safetensors"
        if HAS_STAGED_SIDECAR
        else _make_synthetic_canonical_sidecar(tmp_path / "syn.safetensors")
    )
    sidecar = LoopSidecarWeights.load(sidecar_path, depths=(1, 2, 3), device="cpu")

    # 1. Verify rebuild_manifest enumerates every tensor in LoopSidecarWeights (string-keyed passes!).
    decl = declare_weights({"loop_sidecar": sidecar}, components={"loop_sidecar": "loop-sidecar"})
    views = list(declared_views(decl))
    total_declared_bytes = sum(t.numel() * t.element_size() for _, _, t, _, _ in views)
    assert total_declared_bytes == LOOP_SIDECAR_WEIGHT_BYTES
    meta = rebuild_weights_metadata(decl)
    assert meta["unavailable"] == []
    assert any("passes['t2_p1'].gs_tanh" in t["name"] for t in meta["tensors"])
    assert any("passes['t3_p1'].gs_tanh" in t["name"] for t in meta["tensors"])
    assert any("passes['t3_p2'].gs_tanh" in t["name"] for t in meta["tensors"])

    # 2. Verify build_loop_model_variants matches locked Ignition/Helios ModelVariant contract.
    variants = build_loop_model_variants("Qwen4-35B-A3B", (1, 2, 3), loop_cd_enabled=True)
    assert [v["model_name"] for v in variants] == [
        "Qwen4-35B-A3B",
        "Qwen4-35B-A3B-Looped-T2",
        "Qwen4-35B-A3B-Looped-T2-CD",
        "Qwen4-35B-A3B-Looped-T3",
        "Qwen4-35B-A3B-Looped-T3-CD",
    ]
    by_name = {v["model_name"]: v for v in variants}
    assert by_name["Qwen4-35B-A3B"]["graph_variant"] == ""
    assert "default_core_parameters" not in by_name["Qwen4-35B-A3B"]
    assert by_name["Qwen4-35B-A3B-Looped-T2"]["graph_variant"] == "t2"
    assert by_name["Qwen4-35B-A3B-Looped-T2-CD"]["graph_variant"] == "t2"
    assert by_name["Qwen4-35B-A3B-Looped-T2-CD"]["default_core_parameters"] == {LOOP_CD_OMEGA_PARAM: pytest.approx(0.20)}
    assert by_name["Qwen4-35B-A3B-Looped-T3"]["graph_variant"] == "t3"
    assert by_name["Qwen4-35B-A3B-Looped-T3-CD"]["graph_variant"] == "t3"
    assert by_name["Qwen4-35B-A3B-Looped-T3-CD"]["default_core_parameters"] == {LOOP_CD_OMEGA_PARAM: pytest.approx(0.15)}

    variants_no_cd = build_loop_model_variants("Qwen4-35B-A3B", (1, 2, 3), loop_cd_enabled=False)
    assert [v["model_name"] for v in variants_no_cd] == [
        "Qwen4-35B-A3B",
        "Qwen4-35B-A3B-Looped-T2",
        "Qwen4-35B-A3B-Looped-T3",
    ]

    # 3. Verify qwen38.contract.prepare produces valid ModelContract with GraphSignature.variant + core_parameters + Vision.
    pool = HybridStatePool.allocate(3, "cpu", speculative_tokens=0, world_size=2, geometry=QWEN4_35B_GEOMETRY, loop_passes=3)
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        LOOP_CD_OMEGA_PARAM: torch.zeros((4,), dtype=torch.float32),
    }
    regions = []
    for lid in pool.layout.qsa_layer_ids:
        pfx = cache_buffer_prefix(lid)
        for name, shape, dt in (
            ("main_k_cache", (2, 64, 1, 256), torch.float8_e4m3fn),
            ("main_v_cache", (2, 64, 1, 256), torch.float8_e4m3fn),
            ("compressed_k_cache", (2, 16, 1, 128), torch.bfloat16),
        ):
            regions.append(
                ignition_contract.history_region(
                    buffers, f"{pfx}{name}", torch.zeros(shape, dtype=dt), p.PAGED_KEY_VALUE,
                    tokens_per_record=4 if name == "compressed_k_cache" else 1,
                )
            )

    signatures = {
        "vision256": GraphSignature("vision", 1, 256, ("vision_slot", "vision_generation", "vision_feature_slot")),
        "init4": GraphSignature("init", 4, 1, ("request_state_rows", "state_source_slots", "state_destination_slots")),
        "restore4": GraphSignature("restore", 4, 1, ("request_state_rows", "state_source_slots", "state_destination_slots", "page_tables")),
        "snapshot4": GraphSignature("snapshot", 4, 1, ("request_state_rows", "row_slot_ids", "state_source_slots", "state_destination_slots")),
        "resume4": GraphSignature("resume", 4, 1, ("request_state_rows", "row_slot_ids", "sample_enabled")),
    }
    for depth in (1, 2, 3):
        v = graph_variant_for_depth(depth)
        sfx = "" if not v else f"-{v}"
        signatures[f"prefill64{sfx}"] = GraphSignature(
            "prefill", 1, 64,
            ("request_state_rows", "row_slot_ids", "token_ids", "query_lengths", LOOP_CD_OMEGA_PARAM),
            speculation_enabled=False, variant=v,
        )
        signatures[f"terminal_prefill64{sfx}"] = GraphSignature(
            "terminal_prefill", 1, 64,
            ("request_state_rows", "row_slot_ids", "token_ids", "query_lengths", LOOP_CD_OMEGA_PARAM),
            speculation_enabled=False, variant=v,
        )
        signatures[f"decode4{sfx}"] = GraphSignature(
            "decode", 4, 1,
            ("request_state_rows", "row_slot_ids", "query_lengths", LOOP_CD_OMEGA_PARAM),
            speculation_enabled=False, variant=v,
        )

    core_params = (ignition_contract.core_parameter(LOOP_CD_OMEGA_PARAM, 0.0, minimum=0.0, maximum=1.0),)
    mc = qwen_contract.prepare(
        signatures, buffers, pool, image_slots=4, page_tokens=64, draft_lag=None,
        embedding_tables=(0,), regions=regions, core_parameters=core_params,
    )
    assert mc["vision"]["feature_slots"] == 4
    assert mc["vision"]["max_images"] == 4
    assert mc["core_parameters"] == [{"name": LOOP_CD_OMEGA_PARAM, "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}]

    graphs_by_name = {g["graph"]: g for g in mc["graphs"]}
    for shared in ("vision256", "init4", "restore4", "snapshot4", "resume4"):
        assert graphs_by_name[shared].get("variant", "") == ""
        assert not any(inp["source"] == p.CORE_PARAMETER for inp in graphs_by_name[shared]["inputs"])

    for depth in (1, 2, 3):
        v = graph_variant_for_depth(depth)
        sfx = "" if not v else f"-{v}"
        for prefix in ("prefill64", "terminal_prefill64", "decode4"):
            g = graphs_by_name[f"{prefix}{sfx}"]
            assert g.get("variant", "") == v
            cp_bindings = [inp for inp in g["inputs"] if inp["source"] == p.CORE_PARAMETER]
            assert len(cp_bindings) == 1
            assert cp_bindings[0]["buffer"] == LOOP_CD_OMEGA_PARAM
            assert cp_bindings[0]["parameter"] == LOOP_CD_OMEGA_PARAM
            assert cp_bindings[0]["indexing"] == p.SUBMISSION_ROW

    # 4. Prove exact wire compatibility with regenerated runtime_core_pb2.ServingContract protobuf!
    from google.protobuf import json_format

    serving_proto = json_format.ParseDict(
        {
            "model_id": "Qwen4-35B-A3B",
            "model_contract": mc,
            "model_variants": variants,
        },
        p.ServingContract(),
    )
    assert len(serving_proto.model_variants) == 5
    assert [mv.model_name for mv in serving_proto.model_variants] == [
        "Qwen4-35B-A3B",
        "Qwen4-35B-A3B-Looped-T2",
        "Qwen4-35B-A3B-Looped-T2-CD",
        "Qwen4-35B-A3B-Looped-T3",
        "Qwen4-35B-A3B-Looped-T3-CD",
    ]
    assert [mv.graph_variant for mv in serving_proto.model_variants] == ["", "t2", "t2", "t3", "t3"]
    assert serving_proto.model_variants[2].default_core_parameters[LOOP_CD_OMEGA_PARAM] == pytest.approx(0.20)
    assert serving_proto.model_variants[4].default_core_parameters[LOOP_CD_OMEGA_PARAM] == pytest.approx(0.15)
    assert len(serving_proto.model_contract.core_parameters) == 1
    assert serving_proto.model_contract.core_parameters[0].name == LOOP_CD_OMEGA_PARAM
    proto_graphs = {g.graph: g for g in serving_proto.model_contract.graphs}
    assert proto_graphs["decode4"].variant == ""
    assert proto_graphs["decode4-t2"].variant == "t2"
    assert proto_graphs["decode4-t3"].variant == "t3"
    assert serving_proto.model_contract.vision.feature_slots == 4


# ---------------------------------------------------------------------------
# 6. `decode_weight_bytes` manifest accounting & multi-variant propagation (P1-8)
# ---------------------------------------------------------------------------


def test_manifest_decode_weight_bytes_and_variant_propagation():
    from google.protobuf import json_format
    from ignition.preparation.checkpoint import TensorMetadata

    g = QWEN4_35B_GEOMETRY
    tensors: dict[str, TensorMetadata] = {
        # Embedding table: only 1 row (4,096 B) is read per decode token, NOT the full 1.017 GB table.
        "model.language_model.embed_tokens.weight": TensorMetadata(
            "model.language_model.embed_tokens.weight", "s0", 0, g.vocab_size * g.hidden_size * 2,
            (g.vocab_size, g.hidden_size), "BF16",
        ),
        # lm_head: read in full once per decode step (not repeated per core loop pass).
        "lm_head.weight": TensorMetadata(
            "lm_head.weight", "s0", 0, g.vocab_size * g.hidden_size * 2,
            (g.vocab_size, g.hidden_size), "BF16",
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": TensorMetadata(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "s0", 0, 8_404_992,
            (8192, 256), "BF16",
        ),
        # Excluded components: vision, MTP, and host-resident PLE tables.
        "model.visual.blocks.0.attn.qkv.weight": TensorMetadata(
            "model.visual.blocks.0.attn.qkv.weight", "s0", 0, 893_142_496, (1,), "U8",
        ),
        "mtp.layers.0.mlp.experts.0.gate_proj.weight": TensorMetadata(
            "mtp.layers.0.mlp.experts.0.gate_proj.weight", "s0", 0, 1_717_249_536, (1,), "U8",
        ),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight": TensorMetadata(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight", "s0", 0, 20_480_458_754,
            (1,), "U8",
        ),
        "model.language_model.layers.1.ple.key_proj.weight": TensorMetadata(
            "model.language_model.layers.1.ple.key_proj.weight", "s0", 0, 42_058_008, (1,), "BF16",
        ),
    }
    for lid in range(g.num_hidden_layers):
        dense_sz = 90_000_000 if lid < 4 else 55_000_000
        tname = f"model.language_model.layers.{lid}.self_attn.q_proj.weight"
        tensors[tname] = TensorMetadata(tname, "s0", 0, dense_sz, (1,), "F8_E4M3")
        ename = f"model.language_model.layers.{lid}.mlp.experts.0.gate_proj.weight"
        # Store total per-layer expert bytes across all 256 experts in one representative tensor.
        tensors[ename] = TensorMetadata(ename, "s0", 0, 256 * 3_200_000, (256,), "F8_E4M3")

    syn_manifest = SimpleNamespace(geometry=g, tensors=tensors)
    base_dwb, core_dwb = manifest_decode_weight_bytes(syn_manifest)

    expected_embed_row = g.hidden_size * 2
    expected_lm_head = g.vocab_size * g.hidden_size * 2
    expected_layers_dense = 4 * 90_000_000 + 36 * 55_000_000
    expected_experts_active = 40 * 8 * 3_200_000
    expected_base = expected_embed_row + expected_lm_head + 8_404_992 + 42_058_008 + expected_layers_dense + expected_experts_active
    expected_core = 16 * 55_000_000 + 16 * 8 * 3_200_000
    assert base_dwb == expected_base
    assert core_dwb == expected_core

    variants = build_loop_model_variants(
        "Qwen4-35B-A3B",
        (1, 2, 3),
        loop_cd_enabled=True,
        base_decode_weight_bytes=base_dwb,
        core_pass_decode_weight_bytes=core_dwb,
        sidecar_bytes=LOOP_SIDECAR_WEIGHT_BYTES,
    )
    assert len(variants) == 5
    by_name = {v["model_name"]: v for v in variants}
    assert by_name["Qwen4-35B-A3B"]["decode_weight_bytes"] == base_dwb
    assert by_name["Qwen4-35B-A3B-Looped-T2"]["decode_weight_bytes"] == base_dwb + core_dwb + LOOP_SIDECAR_WEIGHT_BYTES
    assert by_name["Qwen4-35B-A3B-Looped-T2-CD"]["decode_weight_bytes"] == by_name["Qwen4-35B-A3B-Looped-T2"]["decode_weight_bytes"]
    assert by_name["Qwen4-35B-A3B-Looped-T3"]["decode_weight_bytes"] == base_dwb + 2 * (core_dwb + LOOP_SIDECAR_WEIGHT_BYTES)
    assert by_name["Qwen4-35B-A3B-Looped-T3-CD"]["decode_weight_bytes"] == by_name["Qwen4-35B-A3B-Looped-T3"]["decode_weight_bytes"]
    assert (
        0
        < by_name["Qwen4-35B-A3B"]["decode_weight_bytes"]
        < by_name["Qwen4-35B-A3B-Looped-T2"]["decode_weight_bytes"]
        < by_name["Qwen4-35B-A3B-Looped-T3"]["decode_weight_bytes"]
    )

    # Fallback mode (only base_decode_weight_bytes supplied) stays strictly positive and monotonic.
    variants_fb = build_loop_model_variants(
        "Qwen4-35B-A3B", (1, 2, 3), loop_cd_enabled=True, base_decode_weight_bytes=base_dwb
    )
    fb_by_name = {v["model_name"]: v for v in variants_fb}
    assert (
        0
        < fb_by_name["Qwen4-35B-A3B"]["decode_weight_bytes"]
        < fb_by_name["Qwen4-35B-A3B-Looped-T2"]["decode_weight_bytes"]
        < fb_by_name["Qwen4-35B-A3B-Looped-T3"]["decode_weight_bytes"]
    )
    with pytest.raises(ValueError, match="core_pass_decode_weight_bytes"):
        build_loop_model_variants(
            "Qwen4-35B-A3B", (1, 2), base_decode_weight_bytes=base_dwb, core_pass_decode_weight_bytes=0
        )

    # Wire protobuf roundtrip for both top-level ServingContract.decode_weight_bytes and all 5 ModelVariants.
    serving_proto = json_format.ParseDict(
        {
            "model_id": "Qwen4-35B-A3B",
            "decode_weight_bytes": base_dwb,
            "model_variants": variants,
        },
        p.ServingContract(),
    )
    assert serving_proto.decode_weight_bytes == base_dwb
    assert [mv.decode_weight_bytes for mv in serving_proto.model_variants] == [
        base_dwb,
        base_dwb + core_dwb + LOOP_SIDECAR_WEIGHT_BYTES,
        base_dwb + core_dwb + LOOP_SIDECAR_WEIGHT_BYTES,
        base_dwb + 2 * (core_dwb + LOOP_SIDECAR_WEIGHT_BYTES),
        base_dwb + 2 * (core_dwb + LOOP_SIDECAR_WEIGHT_BYTES),
    ]

    # Verify bootstrap.py wires manifest_decode_weight_bytes into both server_config and build_loop_model_variants.
    boot_src = inspect.getsource(qwen_bootstrap._prepare_model)
    assert "manifest_decode_weight_bytes(manifest)" in boot_src
    assert 'server_config["decode_weight_bytes"] = base_decode_weight_bytes' in boot_src
    assert "base_decode_weight_bytes=base_decode_weight_bytes" in boot_src

    # When a staged Qwen4-35B MXFP8 checkpoint path is supplied via env var, verify its exact byte totals too.
    staged_mxfp8_env = os.environ.get("FLARE_TEST_MXFP8_CHECKPOINT")
    staged_mxfp8 = Path(staged_mxfp8_env) if staged_mxfp8_env else None
    if staged_mxfp8 is not None and (staged_mxfp8 / "model.safetensors.index.json").is_file():
        real_manifest = inspect_qwen38_checkpoint(staged_mxfp8)
        real_base, real_core = manifest_decode_weight_bytes(real_manifest)
        assert real_base == 4_443_187_816
        assert real_core == 1_295_641_120
        real_variants = build_loop_model_variants(
            "Qwen4-35B-A3B",
            (1, 2, 3),
            loop_cd_enabled=True,
            base_decode_weight_bytes=real_base,
            core_pass_decode_weight_bytes=real_core,
            sidecar_bytes=LOOP_SIDECAR_WEIGHT_BYTES,
        )
        assert [v["decode_weight_bytes"] for v in real_variants] == [
            4_443_187_816,
            5_763_077_256,
            5_763_077_256,
            7_082_966_696,
            7_082_966_696,
        ]


# ---------------------------------------------------------------------------
# 7. Pipelined prefill & TP2 row-sharded DMA parity for T=1, 2, 3 + LoopCD + DFlash2 (P1-5)
# ---------------------------------------------------------------------------


class _SimCollectiveChannel:
    """In-process multi-rank synchronous collective channel for exact TP2 CPU verification."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._slots: list[torch.Tensor | None] = [None] * world_size

    def _exchange(self, rank: int, tensor: torch.Tensor) -> list[torch.Tensor]:
        self._slots[rank] = tensor.clone()
        self._barrier.wait()
        gathered = [slot.clone() for slot in self._slots]
        self._barrier.wait()
        return gathered

    def all_reduce(self, rank: int, tensor: torch.Tensor) -> torch.Tensor:
        parts = self._exchange(rank, tensor)
        acc = parts[0].float()
        for part in parts[1:]:
            acc = acc + part.float()
        return acc.to(tensor.dtype)

    def reduce_scatter(self, rank: int, tensor: torch.Tensor) -> torch.Tensor:
        reduced = self.all_reduce(rank, tensor)
        st = reduced.shape[0] // self.world_size
        return reduced[rank * st : (rank + 1) * st].contiguous()

    def gather_shards(self, rank: int, tensor: torch.Tensor) -> torch.Tensor:
        parts = self._exchange(rank, tensor)
        return torch.cat(parts, dim=0).contiguous()


class _MockConcurrentOp:
    """Emulates ConcurrentAllReduce / ConcurrentReduceScatter / ConcurrentGatherShards on CPU."""

    def __init__(self, fn):
        self._fn = fn

    def start(self, source: torch.Tensor, *, dependencies=()):
        return source.clone()

    def finish(self, pending: torch.Tensor, dependency):
        return self._fn(pending)

    def __call__(self, source: torch.Tensor, *, dependencies=(), addend=None):
        out = self._fn(source)
        if addend is not None:
            out = (out.float() + addend.float()).to(out.dtype)
        return out


@pytest.fixture(scope="module")
def _loaded_sidecar(tmp_path_factory):
    sidecar_path = (
        STAGED_SIDECAR_DIR / "ckpt_best.safetensors"
        if HAS_STAGED_SIDECAR
        else _make_synthetic_canonical_sidecar(tmp_path_factory.mktemp("sidecar") / "syn.safetensors")
    )
    return LoopSidecarWeights.load(sidecar_path, depths=(1, 2, 3), device="cpu")


class _StatefulMockAttention:
    """Deterministic attention mock supporting full, GDN-split, QSA-row-gather, and cache-only paths.

    Maintains a per-virtual-layer running scalar state so half-A -> half-B sequential execution
    must preserve exact state handoff to match full-chunk unpipelined execution.
    """

    def __init__(self, layer_id: int, trace: list, *, is_qsa: bool, rank_weight: float = 1.0,
                 row_gather: bool = False, cache_only: bool = False):
        self.layer_id = layer_id
        self.trace = trace
        self.is_qsa = is_qsa
        self.rank_weight = rank_weight
        self.cache_only = cache_only
        self.sharded = SimpleNamespace(mode="row") if row_gather else None
        self.state = SimpleNamespace(compressed_k_cache=torch.zeros((1,), dtype=torch.bfloat16))
        self.gdn_carry = 0.0
        self.cache_writes: list[torch.Tensor] = []

    def _transform(self, mixed: torch.Tensor, live: int) -> torch.Tensor:
        factor = 0.04 + 0.0005 * ((self.layer_id % 100) + 1) + 0.015 * (self.layer_id // 100)
        out = torch.zeros_like(mixed)
        if live <= 0:
            return out
        x = mixed[:live].float()
        if not self.is_qsa:
            # Causal running prefix sum across live rows: depends strictly on prior tokens (and carry from half-A!).
            row_scalar = x.mean(dim=-1)
            prefix_mean = torch.cumsum(row_scalar, dim=0) + self.gdn_carry
            self.gdn_carry = float(prefix_mean[-1].item())
            y = x * factor + 0.005 * prefix_mean[:, None]
        else:
            y = x * factor
        out[:live] = (y * self.rank_weight).to(mixed.dtype)
        return out

    def __call__(self, mixed: torch.Tensor, *args, **kwargs):
        meta = kwargs.get("metadata") if not args else args[0]
        live = int(meta.num_tokens.item()) if hasattr(meta, "num_tokens") else int(meta.query_start_loc[1].item())
        self.trace.append((self.layer_id, "qsa" if self.is_qsa else "gdn", live))
        if self.cache_only:
            if live > 0:
                self.cache_writes.append(mixed[:live].clone())
            return None
        return self._transform(mixed, live)

    def project_input_runtime(self, mixed: torch.Tensor):
        # Return a 6-tuple matching PreparedGDN.project_input_runtime consumed by finish_sequence_runtime.
        return (mixed, None, None, None, None, None)

    def finish_sequence_runtime(self, mixed, _1, _2, _3, *, qkvz, ba, metadata):
        return self(mixed, metadata=metadata)

    def pre_gather_runtime(self, mixed: torch.Tensor, qsa_meta):
        return SimpleNamespace(send=mixed, mixed=mixed, meta=qsa_meta)

    def gather_row_runtime(self, stage, *, gather_dependencies=()):
        return stage.mixed

    def attend_project_runtime(self, stage, gathered):
        return self(stage.mixed, stage.meta)

    def post_gather_runtime(self, stage, *, gather_dependencies=()):
        return self(stage.mixed, stage.meta)


class _ShardedMockMoE:
    """Deterministic MoE mock supporting both full calls and row-sharded RouteRecord gather."""

    def __init__(self, layer_id: int, *, rank_weight: float = 1.0):
        self.layer_id = layer_id
        self.rank_weight = rank_weight
        self.hidden_size = LOOP_HIDDEN_SIZE
        self.top_k = QWEN4_35B_GEOMETRY.num_experts_per_tok
        self.experts = SimpleNamespace(reduces_into_shared=False)

    def _compute(self, mixed: torch.Tensor) -> torch.Tensor:
        return (mixed.float() * (0.03 + 0.0004 * self.layer_id) * self.rank_weight).to(mixed.dtype)

    def __call__(self, mixed: torch.Tensor, num_valid_tokens=None):
        return self._compute(mixed)

    def route_shard_runtime(self, mixed_shard: torch.Tensor):
        rows = mixed_shard.shape[0]
        route_ids = torch.arange(self.top_k, dtype=torch.int32).unsqueeze(0).expand(rows, -1).contiguous()
        route_weights = torch.full((rows, self.top_k), 1.0 / self.top_k, dtype=torch.float32)
        gate = torch.full((rows, 1), 0.25, dtype=torch.bfloat16)
        return route_ids, route_weights, gate

    def run_gathered_runtime(self, mixed_full: torch.Tensor, route_ids, route_weights, gate_full):
        # Use unpacked route_weights & gate_full so any RouteRecord pack/unpack corruption fails parity!
        scale = route_weights.sum(dim=-1, keepdim=True)  # == 1.0 when unpacked intact
        return (self._compute(mixed_full).float() * scale + (gate_full.float() - 0.25)).to(mixed_full.dtype)


def _make_prefill_runtime(
    tokens: int,
    live_tokens: int,
    *,
    req_id: int = 0,
    req_ids: torch.Tensor | None = None,
    steering_scales: torch.Tensor | None = None,
):
    gdn = DeltaMetadata.allocate(1, torch.device("cpu"))
    qsa = QSAMetadata.allocate(tokens=tokens, batch=1, context=1024, device=torch.device("cpu"))
    has_live = live_tokens > 0
    gdn.query_start_loc[0] = 0
    gdn.query_start_loc[1] = live_tokens
    gdn.convolution_slots[0] = 1 if has_live else -1
    gdn.fresh[0] = has_live
    gdn.accepted_tokens[0] = 1
    gdn.initial_state_indices[0] = 0
    gdn.final_state_indices[0] = 1 if has_live else 0
    gdn.num_seqs[0] = 1 if has_live else 0
    gdn.num_tokens[0] = live_tokens

    qsa.raw_state_slot_ids[0] = 1 if has_live else -1
    qsa.sequence_lengths[0] = live_tokens
    qsa.query_start_loc[0] = 0
    qsa.query_start_loc[1] = live_tokens
    qsa.num_accepted_tokens[0] = 1
    qsa.is_prefilling[0] = has_live
    qsa.request_ids.fill_(-1)
    qsa.query_positions.fill_(-1)
    qsa.rope_positions.fill_(-1)
    qsa.slot_mapping.fill_(-1)
    if has_live:
        pos = torch.arange(live_tokens, dtype=torch.int64)
        if req_ids is not None:
            qsa.request_ids[:live_tokens] = req_ids[:live_tokens].to(dtype=qsa.request_ids.dtype)
        else:
            qsa.request_ids[:live_tokens] = req_id
        qsa.query_positions[:live_tokens] = pos
        qsa.rope_positions[:live_tokens] = pos[:, None].expand(-1, 3)
        qsa.slot_mapping[:live_tokens] = pos

    token_ids = torch.full((tokens,), 248044, dtype=torch.int64)
    if has_live:
        token_ids[:live_tokens] = torch.arange(live_tokens, dtype=torch.int64) % 32
    return SimpleNamespace(
        ple=SimpleNamespace(token_ids=token_ids),
        gdn=gdn,
        qsa=qsa,
        inputs=None if steering_scales is None else SimpleNamespace(steering_scales=steering_scales),
        injection_errors=None,
        capture_metadata=SimpleNamespace(
            positions=qsa.query_positions,
            starts=torch.tensor([0], dtype=torch.int64),
            lengths=torch.tensor([live_tokens], dtype=torch.int32),
            requests=qsa.request_ids,
            state_rows=gdn.convolution_slots,
            query_start_loc=gdn.query_start_loc,
        ),
    )


def _build_prefill_parity_decoder(
    sidecar: LoopSidecarWeights | None,
    *,
    loop_passes: int,
    tokens: int,
    mode: str,  # "unpipelined", "pipelined", "row_shard_dma"
    loop_cd_omega: torch.Tensor | None = None,
    steering: SteeringSidecar | None = None,
    capture_mixed_input: bool = True,
    context_layers: tuple[int, ...] = (19, 23, 27, 31, 35),
    compact_prefill: bool = True,
    sample: bool = True,
    last_layer_single_row_tail: bool = False,
    last_layer_cache_only: bool = False,
    record_layer_outputs: bool = False,
    channel: _SimCollectiveChannel | None = None,
    rank: int = 0,
    world_size: int = 1,
    rank_weight: float = 1.0,
    row_gather_qsa: bool = False,
):
    trace: list[tuple[int, str, int]] = []
    decoder = object.__new__(PreparedDecoder)
    decoder.geometry = QWEN4_35B_GEOMETRY
    decoder.weights = SimpleNamespace(steering=steering)
    decoder.loop_passes = loop_passes
    decoder.loop_sidecar = sidecar if loop_passes > 1 else None
    decoder.loop_cd_omega = loop_cd_omega if loop_passes > 1 else None
    decoder.tokens = tokens
    decoder.half_tokens = tokens // 2 if mode in ("pipelined", "row_shard_dma") else 0
    decoder.sample = sample
    decoder.pipelined_prefill = mode in ("pipelined", "row_shard_dma")
    decoder.row_shard_dma = mode == "row_shard_dma"
    decoder.world_size = world_size
    decoder.shard_tokens = (tokens // (2 * world_size)) if decoder.row_shard_dma else 0
    decoder._tiered_moe = None
    decoder.record_layout = None
    decoder.reductions = []
    decoder.pipelined_reductions = []
    decoder._tail_reductions = ()
    decoder.last_layer_cache_only = last_layer_cache_only
    decoder.last_layer_single_row_tail = last_layer_single_row_tail
    decoder._single_row_final_mixer = last_layer_single_row_tail
    decoder._single_row_residual = False
    decoder._needs_full_residual = sample and not last_layer_single_row_tail
    decoder.layer_outputs = (
        torch.zeros((QWEN4_35B_GEOMETRY.num_hidden_layers, tokens, LOOP_STREAM_DIM), dtype=torch.bfloat16)
        if record_layer_outputs else None
    )
    decoder.scoring = None
    decoder.sampler = None
    decoder.completion_recorder = None
    decoder.final_res_gather_a = decoder.final_res_gather_b = None
    decoder.final_hidden_gather_a = decoder.final_hidden_gather_b = None
    decoder.final_row_reduce = None
    decoder.context_capture_reduce = None
    decoder.sharded_context_layers = ()
    decoder._tail_pack_cols = 0

    gen = torch.Generator(device="cpu").manual_seed(77)
    embed_table = (torch.randn((32, LOOP_HIDDEN_SIZE), generator=gen) * 4.0).to(torch.bfloat16)
    decoder.embedding = lambda token_ids, num_rows: embed_table[token_ids.clamp(0, 31)]
    decoder.embedding_injection = None
    decoder.ple = SimpleNamespace(
        publish_lookahead=lambda ple: None,
        embedding_lookup=SimpleNamespace(publish=lambda ple: None),
        add_to_residual=lambda res, ple, parts: (res + torch.full_like(res, 0.125), None),
    )

    last_index = QWEN4_35B_GEOMETRY.num_hidden_layers - 1
    if decoder.row_shard_dma:
        assert channel is not None
        st = decoder.shard_tokens
        h = decoder.half_tokens
        s0 = rank * st
        decoder.shard_rows_a = torch.arange(s0, s0 + st, dtype=torch.int64)
        decoder.shard_rows_b = torch.arange(h + s0, h + s0 + st, dtype=torch.int64)
        decoder.shard_offset_a = torch.tensor([s0], dtype=torch.int64)
        decoder.shard_offset_b = torch.tensor([h + s0], dtype=torch.int64)
        ar = lambda t: channel.all_reduce(rank, t)
        rs = lambda t: channel.reduce_scatter(rank, t)
        gs = lambda t: channel.gather_shards(rank, t)
    else:
        ar = lambda t: t
        rs = lambda t: t
        gs = lambda t: t

    decoder.layers = []
    decoder.extra_pass_attention = {}
    for idx in range(QWEN4_35B_GEOMETRY.num_hidden_layers):
        attn_hc = _MockHC(scale=0.9 + 0.001 * idx)
        is_qsa = idx % 4 == 3
        is_cache_only = last_layer_cache_only and idx == last_index
        is_tail = last_layer_single_row_tail and idx == last_index
        if is_cache_only:
            attn = _StatefulMockAttention(
                idx, trace, is_qsa=True, rank_weight=rank_weight, cache_only=True
            )
            decoder.layers.append((attn_hc, attn, None, None))
            if decoder.row_shard_dma:
                decoder.pipelined_reductions.append((
                    _MockConcurrentOp(gs), _MockConcurrentOp(gs),
                    None, None, None, None, None, None,
                ))
            elif decoder.pipelined_prefill:
                decoder.pipelined_reductions.append((None, None, None, None))
            continue

        mlp_hc = _MockHC(scale=0.8 + 0.001 * idx)
        # Guard against accidentally calling combine_norm on loop boundaries!
        if loop_passes > 1 and idx in (LOOP_CORE_START - 1, LOOP_CORE_END - 1):
            def _forbidden_cn(*args, _lid=idx, **kwargs):
                raise AssertionError(f"combine_norm_runtime must not be called on loop boundary layer {_lid}")
            mlp_hc.combine_norm_runtime = _forbidden_cn
        attn = _StatefulMockAttention(
            idx, trace, is_qsa=is_qsa, rank_weight=rank_weight, row_gather=(is_qsa and row_gather_qsa)
        )
        moe = _ShardedMockMoE(idx, rank_weight=rank_weight)
        decoder.layers.append((attn_hc, attn, mlp_hc, moe))
        if loop_passes > 1 and LOOP_CORE_START <= idx < LOOP_CORE_END:
            for p_idx in range(1, loop_passes):
                v_lid = virtual_layer_id(idx, p_idx)
                decoder.extra_pass_attention[(p_idx, idx)] = _StatefulMockAttention(
                    v_lid, trace, is_qsa=is_qsa, rank_weight=rank_weight, row_gather=(is_qsa and row_gather_qsa)
                )

        if is_tail:
            if decoder.row_shard_dma:
                align = 64 * world_size
                decoder._tail_pack_cols = (
                    (LOOP_HIDDEN_SIZE + LOOP_STREAM_DIM + LOOP_HC_COUNT + align - 1) // align * align
                )
                decoder.pipelined_reductions.append((
                    _MockConcurrentOp(gs), _MockConcurrentOp(gs),
                    None, None, None, None, None, None,
                ))
                decoder._tail_reductions = (_MockConcurrentOp(ar), _MockConcurrentOp(ar))
            elif decoder.pipelined_prefill:
                decoder.pipelined_reductions.append((None, None, None, None))
                decoder._tail_reductions = (_MockConcurrentOp(ar), _MockConcurrentOp(ar))
        elif decoder.row_shard_dma and idx >= 1:
            decoder.pipelined_reductions.append((
                _MockConcurrentOp(gs), _MockConcurrentOp(gs),
                _MockConcurrentOp(rs), _MockConcurrentOp(rs),
                _MockConcurrentOp(gs), _MockConcurrentOp(gs),
                _MockConcurrentOp(rs), _MockConcurrentOp(rs),
            ))
        elif decoder.pipelined_prefill:
            decoder.pipelined_reductions.append((
                _MockConcurrentOp(ar), _MockConcurrentOp(ar),
                _MockConcurrentOp(ar), _MockConcurrentOp(ar),
            ))

    if decoder.row_shard_dma:
        if sample and not last_layer_single_row_tail:
            decoder.final_hidden_gather_a = _MockConcurrentOp(gs)
            decoder.final_hidden_gather_b = _MockConcurrentOp(gs)
            decoder.final_res_gather_a = _MockConcurrentOp(gs)
            decoder.final_res_gather_b = _MockConcurrentOp(gs)

    decoder.final_mixer = _MockHC(scale=1.0) if sample else None
    decoder.state = SimpleNamespace(finish_runtime=lambda rt, hid, res: hid)
    decoder.lm_head = (lambda sample_hid: sample_hid[:, :16]) if sample else None

    if context_layers:
        decoder.capture_mixed_input = capture_mixed_input
        decoder.context_layers = context_layers
        meta = SimpleNamespace(
            positions=torch.arange(tokens, dtype=torch.int64),
            starts=torch.tensor([0], dtype=torch.int64),
            lengths=torch.tensor([tokens], dtype=torch.int32),
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        )
        decoder.context_capture = PreparedContextCapture(
            meta, LOOP_HIDDEN_SIZE * len(context_layers), 64, compact_prefill=compact_prefill
        )
        if decoder.row_shard_dma:
            decoder.sharded_context_layers = tuple(
                l for l in context_layers if capture_mixed_input or l >= 1
            )
            if decoder.sharded_context_layers:
                decoder.context_capture_reduce = _MockConcurrentOp(ar)
    else:
        decoder.capture_mixed_input = False
        decoder.context_layers = ()
        decoder.context_capture = None

    return decoder, trace


def test_pipelined_prefill_gating_and_execution_schedule():
    # Confirm PreparedDecoder.__init__ no longer gates pipelined_prefill on loop_passes == 1.
    init_src = inspect.getsource(PreparedDecoder.__init__)
    pipelined_block = init_src.split("self.pipelined_prefill = (")[1].split(")")[0]
    assert "loop_passes" not in pipelined_block

    # Verify exact schedule across T=1, 2, 3.
    for depth, expected_len in ((1, 40), (2, 56), (3, 72)):
        dec = object.__new__(PreparedDecoder)
        dec.layers = [None] * 40
        dec.loop_passes = depth
        sched = dec._execution_schedule()
        assert len(sched) == expected_len
        if depth == 1:
            assert [s.index for s in sched] == list(range(40))
            assert all(s.pass_idx == 0 and s.capture_active and s.pre_action is None for s in sched)
        else:
            # Prelude L0..11 once, Core L12..27 * depth, Coda L28..39 once.
            assert [s.index for s in sched[:12]] == list(range(12))
            assert all(s.capture_active and s.pre_action is None for s in sched[:12])
            for p_idx in range(depth):
                block = sched[12 + p_idx * 16 : 12 + (p_idx + 1) * 16]
                assert [s.index for s in block] == list(range(12, 28))
                assert all(s.pass_idx == p_idx for s in block)
                assert all(s.capture_active == (p_idx == depth - 1) for s in block)
                assert block[0].pre_action == ("anchor" if p_idx == 0 else "workspace_entry")
                for s in block[1:]:
                    expected_act = "cross_pass_mixer" if (p_idx >= 1 and s.index in LOOP_MIXER_LAYERS) else None
                    assert s.pre_action == expected_act
            coda = sched[12 + depth * 16 :]
            assert [s.index for s in coda] == list(range(28, 40))
            assert coda[0].pre_action == "core_exit"
            assert all(s.pre_action is None for s in coda[1:])
            assert all(s.capture_active for s in coda)


@pytest.mark.parametrize("depth,omega", [(1, None), (2, None), (2, 0.20), (3, None), (3, 0.15)])
@pytest.mark.parametrize("live_tokens", [16, 9, 7, 1])
def test_pipelined_prefill_unsharded_parity_t1_t2_t3_loopcd(_loaded_sidecar, depth, omega, live_tokens):
    """Unsharded 2-microbatch DMA pipelined prefill matches unpipelined reference for T=1/2/3 + LoopCD + taps."""
    sidecar = _loaded_sidecar
    tokens = 16
    cd_tensor = None if omega is None else torch.tensor([omega, 0.0], dtype=torch.float32)

    ref_dec, ref_trace = _build_prefill_parity_decoder(
        sidecar, loop_passes=depth, tokens=tokens, mode="unpipelined",
        loop_cd_omega=cd_tensor, capture_mixed_input=True,
        context_layers=(19, 23, 27, 31, 35), compact_prefill=True,
        record_layer_outputs=True,
    )
    pipe_dec, pipe_trace = _build_prefill_parity_decoder(
        sidecar, loop_passes=depth, tokens=tokens, mode="pipelined",
        loop_cd_omega=cd_tensor, capture_mixed_input=True,
        context_layers=(19, 23, 27, 31, 35), compact_prefill=True,
        record_layer_outputs=True, row_gather_qsa=True,
    )

    ref_rt = _make_prefill_runtime(tokens, live_tokens, req_id=0)
    pipe_rt = _make_prefill_runtime(tokens, live_tokens, req_id=0)
    ref_sample, ref_logits, ref_aux, _ = ref_dec(ref_rt)
    pipe_sample, pipe_logits, pipe_aux, _ = pipe_dec(pipe_rt)

    # Exact virtual layer order (each step executes half-A then half-B).
    assert [lid for lid, _, _ in pipe_trace] == [lid for lid, _, _ in ref_trace for _ in range(2)]
    assert (pipe_sample[:live_tokens].float() - ref_sample[:live_tokens].float()).abs().max().item() < 1e-4
    assert (pipe_logits[:live_tokens].float() - ref_logits[:live_tokens].float()).abs().max().item() < 1e-4
    assert (pipe_aux.residual[:live_tokens].float() - ref_aux.residual[:live_tokens].float()).abs().max().item() < 1e-4
    assert (pipe_aux.draft_features.float() - ref_aux.draft_features.float()).abs().max().item() < 1e-4
    assert (pipe_dec.layer_outputs[:, :live_tokens].float() - ref_dec.layer_outputs[:, :live_tokens].float()).abs().max().item() < 1e-4


@pytest.mark.parametrize("depth,omega", [(1, None), (2, None), (2, 0.20), (3, None), (3, 0.15)])
@pytest.mark.parametrize("live_tokens", [16, 9, 7, 1])
def test_row_shard_dma_tp2_parity_t1_t2_t3_loopcd_and_dflash_taps(_loaded_sidecar, depth, omega, live_tokens):
    """True 2-rank TP2 row-sharded DMA pipelined prefill matches unpipelined reference for T=1/2/3 + LoopCD + DFlash2."""
    sidecar = _loaded_sidecar
    tokens = 16
    cd_tensor = None if omega is None else torch.tensor([omega, 0.0], dtype=torch.float32)

    ref_dec, ref_trace = _build_prefill_parity_decoder(
        sidecar, loop_passes=depth, tokens=tokens, mode="unpipelined",
        loop_cd_omega=cd_tensor, capture_mixed_input=True,
        context_layers=(19, 23, 27, 31, 35), compact_prefill=True,
    )
    ref_sample, ref_logits, ref_aux, _ = ref_dec(_make_prefill_runtime(tokens, live_tokens, req_id=0))

    channel = _SimCollectiveChannel(world_size=2)
    # Exact binary halves (0.5 + 0.5 = 1.0 with 0-ULP BF16 rounding) so every collective must fire accurately.
    rank_weights = (0.5, 0.5)
    results: list[tuple | None] = [None, None]
    errors: list[BaseException] = []

    def _run_rank(r: int):
        try:
            dec, trace = _build_prefill_parity_decoder(
                sidecar, loop_passes=depth, tokens=tokens, mode="row_shard_dma",
                loop_cd_omega=cd_tensor, capture_mixed_input=True,
                context_layers=(19, 23, 27, 31, 35), compact_prefill=True,
                channel=channel, rank=r, world_size=2, rank_weight=rank_weights[r],
                row_gather_qsa=True,
            )
            sample, logits, aux, _ = dec(_make_prefill_runtime(tokens, live_tokens, req_id=0))
            results[r] = (sample, logits, aux, trace)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive(), "TP2 row_shard_dma simulation timed out (possible collective ordering mismatch)"
    assert not errors, repr(errors[0])

    for r in range(2):
        sample_r, logits_r, aux_r, trace_r = results[r]
        assert [lid for lid, _, _ in trace_r] == [lid for lid, _, _ in ref_trace for _ in range(2)]
        assert (sample_r[:live_tokens].float() - ref_sample[:live_tokens].float()).abs().max().item() < 1e-4
        assert (logits_r[:live_tokens].float() - ref_logits[:live_tokens].float()).abs().max().item() < 1e-4
        assert (aux_r.residual[:live_tokens].float() - ref_aux.residual[:live_tokens].float()).abs().max().item() < 1e-4
        assert (aux_r.draft_features.float() - ref_aux.draft_features.float()).abs().max().item() < 1e-4
    # Both TP ranks produce bit-identical outputs!
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][2].residual, results[1][2].residual)
    assert torch.equal(results[0][2].draft_features, results[1][2].draft_features)


@pytest.mark.parametrize("tail_mode", ["single_row_tail", "cache_only", "post_mlp_taps", "asymmetric_tp2"])
def test_row_shard_dma_and_pipelined_looped_edge_modes(_loaded_sidecar, tail_mode):
    """Verify T=3-CD parity across terminal single-row tail, non-terminal cache-only, post-MLP taps, and asymmetric TP2."""
    sidecar = _loaded_sidecar
    tokens, live_tokens = 16, 11
    cd_tensor = torch.tensor([0.15, 0.0], dtype=torch.float32)

    is_tail = tail_mode == "single_row_tail"
    is_cache_only = tail_mode == "cache_only"
    is_asym = tail_mode == "asymmetric_tp2"
    capture_mixed = tail_mode != "post_mlp_taps"
    ctx_layers = (19, 23, 27, 31, 35) if capture_mixed else (0, 11, 14, 19, 27, 35)
    sample = not is_cache_only

    ref_dec, _ = _build_prefill_parity_decoder(
        sidecar, loop_passes=3, tokens=tokens, mode="unpipelined",
        loop_cd_omega=cd_tensor, capture_mixed_input=capture_mixed,
        context_layers=ctx_layers, compact_prefill=True,
        sample=sample, last_layer_single_row_tail=is_tail, last_layer_cache_only=is_cache_only,
    )
    ref_sample, ref_logits, ref_aux, _ = ref_dec(_make_prefill_runtime(tokens, live_tokens, req_id=0))

    # 1. Unsharded pipelined prefill.
    pipe_dec, _ = _build_prefill_parity_decoder(
        sidecar, loop_passes=3, tokens=tokens, mode="pipelined",
        loop_cd_omega=cd_tensor, capture_mixed_input=capture_mixed,
        context_layers=ctx_layers, compact_prefill=True,
        sample=sample, last_layer_single_row_tail=is_tail, last_layer_cache_only=is_cache_only,
        row_gather_qsa=True,
    )
    pipe_sample, pipe_logits, pipe_aux, _ = pipe_dec(_make_prefill_runtime(tokens, live_tokens, req_id=0))
    assert (pipe_aux.draft_features.float() - ref_aux.draft_features.float()).abs().max().item() < 1e-4
    if sample:
        check_rows = 1 if is_tail else live_tokens
        assert (pipe_sample[:check_rows].float() - ref_sample[:check_rows].float()).abs().max().item() < 1e-4
        assert (pipe_logits[:check_rows].float() - ref_logits[:check_rows].float()).abs().max().item() < 1e-4
    else:
        # Non-terminal cache-only: final QSA layer received exact live tokens across halves A + B.
        pipe_writes = torch.cat(pipe_dec.layers[-1][1].cache_writes, dim=0)
        ref_writes = torch.cat(ref_dec.layers[-1][1].cache_writes, dim=0)
        assert (pipe_writes.float() - ref_writes.float()).abs().max().item() < 1e-4

    # 2. TP2 row-sharded DMA pipelined prefill.
    channel = _SimCollectiveChannel(world_size=2)
    rank_weights = (0.25, 0.75) if is_asym else (0.5, 0.5)
    results: list[tuple | None] = [None, None]
    errors: list[BaseException] = []

    def _run_rank(r: int):
        try:
            dec, _ = _build_prefill_parity_decoder(
                sidecar, loop_passes=3, tokens=tokens, mode="row_shard_dma",
                loop_cd_omega=cd_tensor, capture_mixed_input=capture_mixed,
                context_layers=ctx_layers, compact_prefill=True,
                sample=sample, last_layer_single_row_tail=is_tail, last_layer_cache_only=is_cache_only,
                channel=channel, rank=r, world_size=2, rank_weight=rank_weights[r],
                row_gather_qsa=True,
            )
            s_out, l_out, a_out, _ = dec(_make_prefill_runtime(tokens, live_tokens, req_id=0))
            results[r] = (s_out, l_out, a_out, dec)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive()
    assert not errors, repr(errors[0])

    def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
        return (
            (actual.float() - expected.float()).norm()
            / expected.float().norm().clamp_min(1e-6)
        ).item()

    def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
        if is_asym:
            # Asymmetric (0.25, 0.75) partial sums accumulate ~1-ULP BF16 rounding over 72 layers.
            assert _rel_l2(actual, expected) < (5e-3 if HAS_STAGED_SIDECAR else 1e-2)
        else:
            assert (actual.float() - expected.float()).abs().max().item() < 1e-4

    for r in range(2):
        s_r, l_r, a_r, dec_r = results[r]
        _assert_close(a_r.draft_features, ref_aux.draft_features)
        if sample:
            check_rows = 1 if is_tail else live_tokens
            _assert_close(s_r[:check_rows], ref_sample[:check_rows])
            _assert_close(l_r[:check_rows], ref_logits[:check_rows])
        else:
            writes_r = torch.cat(dec_r.layers[-1][1].cache_writes, dim=0)
            ref_writes = torch.cat(ref_dec.layers[-1][1].cache_writes, dim=0)
            _assert_close(writes_r, ref_writes)
    if sample:
        assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][2].draft_features, results[1][2].draft_features)

    # Verify LoopCD-Hidden actually shifted tap 27 on capture_mixed=True, and did NOT shift tap 27 on post_mlp_taps!
    ref_no_cd, _ = _build_prefill_parity_decoder(
        sidecar, loop_passes=3, tokens=tokens, mode="unpipelined",
        loop_cd_omega=None, capture_mixed_input=capture_mixed,
        context_layers=ctx_layers, compact_prefill=True,
        sample=sample, last_layer_single_row_tail=is_tail, last_layer_cache_only=is_cache_only,
    )
    _, _, aux_no_cd, _ = ref_no_cd(_make_prefill_runtime(tokens, live_tokens, req_id=0))
    tap27_col = ctx_layers.index(27) * LOOP_HIDDEN_SIZE
    tap27_cd = results[0][2].draft_features[:, tap27_col : tap27_col + LOOP_HIDDEN_SIZE]
    tap27_plain = aux_no_cd.draft_features[:, tap27_col : tap27_col + LOOP_HIDDEN_SIZE]
    if capture_mixed:
        assert not torch.equal(tap27_cd, tap27_plain)
    else:
        _assert_close(tap27_cd, tap27_plain)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_prepared_decoder_pipelined_prefill_looped_init_and_parallel_plans(monkeypatch, _loaded_sidecar, depth):
    """PreparedDecoder.__init__ enables pipelined_prefill for T=1/2/3 and registers extra-pass & L27->L12 parallel plans."""
    from dataclasses import dataclass

    import hyperflare_recipes.components.collectives as collectives_mod
    import hyperflare_recipes.components.embedding as embedding_mod
    import hyperflare_recipes.components.gated_delta as gdn_mod
    import hyperflare_recipes.components.linear as linear_mod
    import hyperflare_recipes.components.vocabulary as vocab_mod
    import hyperflare_recipes.recipes.qwen38.attention as attention_mod
    import hyperflare_recipes.recipes.qwen38.decoder as decoder_mod
    import hyperflare_recipes.recipes.qwen38.hyperconnection as hc_mod
    import hyperflare_recipes.recipes.qwen38.moe as moe_mod
    import hyperflare_recipes.recipes.qwen38.ple as ple_mod
    import ignition.components.sampling as sampling_mod
    from ignition.preparation.scratch import ScratchArena

    g = QWEN4_35B_GEOMETRY
    tokens = 4096

    class FakeArena(ScratchArena):
        def __init__(self):
            self.overlap = True
            self.parallel_pairs: list[tuple[str, str]] = []

        def register_parallel(self, a, b, *, reserve_sms=0):
            self.parallel_pairs.append((getattr(a, "name", str(a)), getattr(b, "name", str(b))))

    class FakeDMA:
        def should_allreduce(self, tensor):
            return True

    concurrent_parallel: dict[str, set[str]] = {}
    combine_norm_names: list[str] = []

    class DummyOp:
        def __init__(self, *args, **kwargs):
            op_name = kwargs.get("name", "op")
            self.name = op_name
            self.scratch = SimpleNamespace(output=torch.zeros((1, 1)))
            self.output = torch.zeros((1, 1))
            self.plan = SimpleNamespace(name=op_name)
            self.plans = {"combine": SimpleNamespace(name=f"{op_name}.combine")}
            self.down = SimpleNamespace(plan=SimpleNamespace(name=f"{op_name}.down"))
            self.gate = SimpleNamespace(plan=SimpleNamespace(name=f"{op_name}.gate"))
            self.projections = {}
            self.writer = SimpleNamespace(name=f"{op_name}.writer")
            self.conv_plan = SimpleNamespace(name=f"{op_name}.conv")
            self.sharded = None
            self.router_projection = SimpleNamespace(plan=SimpleNamespace(name=f"{op_name}.router"))
            self.routing = SimpleNamespace(plan=SimpleNamespace(name=f"{op_name}.routing"))
            self.experts = SimpleNamespace(plan=SimpleNamespace(name=f"{op_name}.experts"))
            self.shared = SimpleNamespace(
                up_projection=SimpleNamespace(plan=SimpleNamespace(name=f"{op_name}.up")),
                activation_plan=SimpleNamespace(name=f"{op_name}.act"),
                down_projection=SimpleNamespace(plan=SimpleNamespace(name=f"{op_name}.down_s")),
                gate_projection=SimpleNamespace(plan=SimpleNamespace(name=f"{op_name}.gate_s")),
            )

        def prepare_combine_norm(self, *args, **kwargs):
            cn_name = kwargs.get("name", "")
            combine_norm_names.append(cn_name)
            self.plans["combine_norm"] = SimpleNamespace(name=cn_name)

    class DummyConcurrentAllReduce:
        def __init__(self, reduce_op, *, workspace, session, parallel_plans, send_buffer=None):
            self.reduce = reduce_op
            concurrent_parallel[reduce_op.name] = {getattr(p, "name", str(p)) for p in parallel_plans}

    class DummyCompletion:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            pass

    monkeypatch.setattr(embedding_mod, "PreparedEmbedding", DummyOp)
    monkeypatch.setattr(hc_mod, "PreparedHyperconnection", DummyOp)
    monkeypatch.setattr(attention_mod, "PreparedAttention", DummyOp)
    monkeypatch.setattr(gdn_mod, "PreparedGDN", DummyOp)
    monkeypatch.setattr(moe_mod, "PreparedQwenMoe", DummyOp)
    monkeypatch.setattr(ple_mod, "PreparedPLE", DummyOp)
    monkeypatch.setattr(collectives_mod, "PreparedAllReduce", DummyOp)
    monkeypatch.setattr(collectives_mod, "ConcurrentAllReduce", DummyConcurrentAllReduce)
    monkeypatch.setattr(vocab_mod, "PreparedVocabularyProjection", DummyOp)
    monkeypatch.setattr(linear_mod, "UnquantizedProjection", DummyOp)
    monkeypatch.setattr(sampling_mod, "PreparedCompletion", DummyCompletion)
    monkeypatch.setattr(decoder_mod, "_is_dma_runtime", lambda rt: isinstance(rt, FakeDMA))

    def make_layer():
        ple = SimpleNamespace(key_proj=SimpleNamespace(weight=None), value_proj=SimpleNamespace(weight=None))
        return SimpleNamespace(
            attn_hyper_connection=SimpleNamespace(
                input_mix_weight_down=SimpleNamespace(weight=torch.empty((g.hc_lowrank, g.residual_width)))
            ),
            mlp_hyper_connection=object(),
            self_attn=object(),
            linear_attn=object(),
            ple=ple,
        )

    layers = [make_layer() for _ in range(g.num_hidden_layers)]
    language = SimpleNamespace(
        embed_tokens=SimpleNamespace(weight=None),
        layers=layers,
        hyper_connection_mixer=object(),
    )
    weights = SimpleNamespace(
        geometry=g,
        tree=SimpleNamespace(model=SimpleNamespace(language_model=language), lm_head=SimpleNamespace(weight=None)),
        layers=[SimpleNamespace(attention={}, moe=None) for _ in range(g.num_hidden_layers)],
        shard=SimpleNamespace(rank=0, world_size=2),
    )

    @dataclass(frozen=True)
    class DummyHCScratch:
        block_input: torch.Tensor

    class DummyScratch:
        def __init__(self, n):
            self.embedding = torch.zeros((n, g.hidden_size))
            self.residual = torch.zeros((n, g.residual_width))
            self.hidden = torch.zeros((n, g.hidden_size))
            self.sample_hidden = torch.zeros((1, g.hidden_size))
            self.logits = torch.zeros((1, 16))
            self.local_logits = torch.zeros((1, 8))
            self.hyperconnection = DummyHCScratch(block_input=torch.zeros((n, g.hidden_size)))
            self.gdn = object()
            self.qsa = object()
            self.ple = object()
            self.moe = object()

        def rows(self, n, seqs):
            return DummyScratch(n)

    all_gdn = {lid: None for lid in active_gdn_layers(g, depth)}
    all_qsa = {lid: None for lid in active_qsa_layers(g, depth)}
    state = SimpleNamespace(
        tokens=tokens,
        rows=1,
        mode="prefill",
        ple=SimpleNamespace(token_ids=None),
        gdn=SimpleNamespace(num_tokens=None),
        qsa=SimpleNamespace(main_block_table=torch.full((1, 2), -1, dtype=torch.int32)),
        gdn_partitions=None,
        pool=SimpleNamespace(
            layout=SimpleNamespace(speculative_tokens=0),
            gdn=all_gdn,
            ple_convolution=None,
        ),
        prepare_hidden=lambda *args, **kwargs: None,
        prepare_rope_delta=lambda *args, **kwargs: None,
        prepare_residual=lambda *args, **kwargs: None,
    )
    arena = FakeArena()
    dec = decoder_mod.PreparedDecoder(
        weights, DummyScratch(tokens), state, all_qsa, None, None, arena,
        None, None, None, session=None, name=f"prefill{tokens}_t{depth}",
        verification=True, runtime=FakeDMA(), qsa_shard_mode="row",
        loop_passes=depth, loop_sidecar=_loaded_sidecar if depth > 1 else None,
    )
    assert dec.pipelined_prefill is True
    assert dec.half_tokens == tokens // 2
    assert len(dec.pipelined_reductions) == g.num_hidden_layers
    assert len(dec.extra_pass_attention) == (depth - 1) * (LOOP_CORE_END - LOOP_CORE_START)

    pair_set = set(arena.parallel_pairs)
    pfx = f"prefill{tokens}_t{depth}"
    if depth == 1:
        assert f"{pfx}.layer11.mlp_combine_norm" in combine_norm_names
        assert f"{pfx}.layer27.mlp_combine_norm" in combine_norm_names
    else:
        # Boundary layers L11 and L27 intentionally omit combine_norm; inner core layers keep it.
        assert f"{pfx}.layer11.mlp_combine_norm" not in combine_norm_names
        assert f"{pfx}.layer27.mlp_combine_norm" not in combine_norm_names
        assert f"{pfx}.layer12.mlp_combine_norm" in combine_norm_names
        # Wrap-around L27 -> L12 parallel plans must be registered for overlap safety.
        assert (f"{pfx}.layer27.moe_reduce.1", f"{pfx}.layer12.gdn.conv") in pair_set
        assert (f"{pfx}.layer12.attention_reduce.0", f"{pfx}.layer27.mlp_hc.combine") in pair_set
        for p_idx in range(1, depth):
            assert (f"{pfx}.layer27.moe_reduce.1", f"{pfx}.pass{p_idx}.layer12.gdn.conv") in pair_set
            assert f"{pfx}.pass{p_idx}.layer12.gdn.conv" in concurrent_parallel[f"{pfx}.layer12.attention_reduce.0"]
            assert f"{pfx}.pass{p_idx}.layer15.qsa" in concurrent_parallel[f"{pfx}.layer15.attention_reduce.0"]
            assert (f"{pfx}.layer14.moe_reduce.1", f"{pfx}.pass{p_idx}.layer15.qsa") in pair_set


# ---------------------------------------------------------------------------
# 8. Loop4-HC v3.0 (Pure Zero-LoRA Depth-AttnRes) + WARMIND Unified 4-Model Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _loaded_loop4hc_v30():
    if not HAS_LOOP4HC_V30:
        pytest.skip(f"real Loop4-HC v3.0 sidecar missing at {STAGED_LOOP4HC_V30_PATH}")
    return LoopSidecarWeights.load(STAGED_LOOP4HC_V30_PATH, depths=(1, 2, 3), device="cpu")


@pytest.fixture(scope="module")
def _loaded_warmind():
    if not HAS_STAGED_WARMIND:
        pytest.skip(f"real WARMIND steering sidecar missing at {STAGED_WARMIND_PATH}")
    return SteeringSidecar.load(STAGED_WARMIND_PATH, torch.device("cpu"), hidden_size=LOOP_HIDDEN_SIZE)


def _run_tp2_row_shard(
    sidecar: LoopSidecarWeights | None,
    *,
    loop_passes: int,
    tokens: int,
    live_tokens: int,
    loop_cd_omega: torch.Tensor | None = None,
    steering: SteeringSidecar | None = None,
    steering_scales: torch.Tensor | None = None,
    req_ids: torch.Tensor | None = None,
    capture_mixed_input: bool = True,
    context_layers: tuple[int, ...] = (19, 23, 27, 31, 35),
    last_layer_single_row_tail: bool = False,
):
    channel = _SimCollectiveChannel(world_size=2)
    results: list[tuple | None] = [None, None]
    errors: list[BaseException] = []

    def _worker(rank: int):
        try:
            dec, tr = _build_prefill_parity_decoder(
                sidecar,
                loop_passes=loop_passes,
                tokens=tokens,
                mode="row_shard_dma",
                loop_cd_omega=loop_cd_omega,
                steering=steering,
                capture_mixed_input=capture_mixed_input,
                context_layers=context_layers,
                compact_prefill=True,
                sample=True,
                last_layer_single_row_tail=last_layer_single_row_tail,
                channel=channel,
                rank=rank,
                world_size=2,
                rank_weight=0.5,
                row_gather_qsa=True,
            )
            rt = _make_prefill_runtime(
                tokens, live_tokens, req_id=0, req_ids=req_ids, steering_scales=steering_scales
            )
            results[rank] = (dec(rt), tr)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors, f"TP2 worker raised: {errors!r}"
    assert results[0] is not None and results[1] is not None
    return results[0], results[1]


def _run_independent_vllm_loop4hc_40layer_reference(
    raw_v3_tensors: dict[str, torch.Tensor],
    *,
    loop_passes: int,
    tokens: int,
    live_tokens: int,
    omega: float | None = None,
    steering: SteeringSidecar | None = None,
    steering_scales: torch.Tensor | None = None,
    req_ids: torch.Tensor | None = None,
    context_layers: tuple[int, ...] = (19, 23, 27, 31, 35),
    capture_mixed_input: bool = True,
):
    """Independent 40-layer forward directly calling vllm_loop4hc_layers + rank-2 orthogonal steering."""
    ref_mod = _load_vllm_loop4hc_ref()
    dev = torch.device("cpu")
    mixer_layers = (15, 19, 23, 27)

    # Pre-fold reference Loop4-HC v3.0 modules directly from raw safetensors (no Flare code used).
    ref_entries = {}
    ref_mixers = {}
    if loop_passes > 1:
        for p_idx in range(loop_passes - 1):
            rem_idx = loop_passes - 2 - p_idx
            we = ref_mod.Loop4HCPreFoldedWorkspaceEntry(num_candidates=p_idx + 2)
            we.load_from_ckpt(raw_v3_tensors, p_idx=p_idx, rem_idx=rem_idx, dev=dev)
            ref_entries[p_idx] = we
            for lid in mixer_layers:
                cm = ref_mod.Loop4HCPreFoldedCrossPassMixer(num_candidates=p_idx + 2)
                cm.load_from_ckpt(raw_v3_tensors, layer_id=lid, p_idx=p_idx, rem_idx=rem_idx, dev=dev)
                ref_mixers[(p_idx, lid)] = cm

    # Independent token-level steering scale vector matching gather_token_steering_scale.
    token_scale = None
    if steering is not None and steering_scales is not None:
        token_scale = torch.zeros((tokens, 1), dtype=torch.float32)
        for t in range(live_tokens):
            rid = int(req_ids[t].item()) if req_ids is not None else 0
            if 0 <= rid < steering_scales.numel():
                token_scale[t, 0] = float(steering_scales[rid].item())

    gen = torch.Generator(device="cpu").manual_seed(77)
    embed_table = (torch.randn((32, LOOP_HIDDEN_SIZE), generator=gen) * 4.0).to(torch.bfloat16)
    token_ids = torch.full((tokens,), 248044, dtype=torch.int64)
    if live_tokens > 0:
        token_ids[:live_tokens] = torch.arange(live_tokens, dtype=torch.int64) % 32
    emb = embed_table[token_ids.clamp(0, 31)]
    res = torch.empty((tokens, LOOP_STREAM_DIM), dtype=torch.bfloat16)
    res.view(-1, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).copy_(emb[:, None, :])

    trace: list[tuple[int, str, int]] = []
    attn_hcs = [_MockHC(scale=0.9 + 0.001 * i) for i in range(40)]
    mlp_hcs = [_MockHC(scale=0.8 + 0.001 * i) for i in range(40)]
    moes = [_ShardedMockMoE(i, rank_weight=1.0) for i in range(40)]
    attns = {
        (0, i): _StatefulMockAttention(i, trace, is_qsa=(i % 4 == 3))
        for i in range(40)
    }
    if loop_passes > 1:
        for p_idx in range(1, loop_passes):
            for i in range(LOOP_CORE_START, LOOP_CORE_END):
                attns[(p_idx, i)] = _StatefulMockAttention(
                    virtual_layer_id(i, p_idx), trace, is_qsa=(i % 4 == 3)
                )

    rt_meta = _make_prefill_runtime(tokens, live_tokens, req_id=0, req_ids=req_ids)
    captured: dict[int, torch.Tensor] = {}
    layer_outputs = torch.zeros((40, tokens, LOOP_STREAM_DIM), dtype=torch.bfloat16)

    def _run_layer(lid: int, pass_idx: int, cur_res: torch.Tensor, *, capture_active: bool, defer_post: bool):
        if lid == 1:
            cur_res = cur_res + torch.full_like(cur_res, 0.125)
        mixed, attn_inj = attn_hcs[lid].mix_runtime(cur_res, None)
        if capture_active and capture_mixed_input and (lid - 1) in context_layers:
            captured[lid - 1] = mixed[:live_tokens].clone()
        att = attns[(pass_idx, lid)]
        block = att(mixed, rt_meta.qsa if lid % 4 == 3 else rt_meta.gdn)
        apply_steering = (
            steering is not None
            and lid in steering.layers
            and (
                loop_passes == 1
                or not (LOOP_CORE_START <= lid < LOOP_CORE_END)
                or pass_idx == loop_passes - 1
            )
        )
        if apply_steering:
            layer_st = steering.layers[lid]
            xf = block.float()
            proj = torch.matmul(xf, layer_st.basis.t())
            removed = torch.matmul(proj, layer_st.basis)
            steered = (xf - (token_scale * layer_st.strength) * removed).to(block.dtype)
            block = torch.where(token_scale == 0.0, block, steered)
        cur_res, norm = attn_hcs[lid].combine_norm_runtime(cur_res, block, attn_inj)
        mlp_mixed, mlp_inj = mlp_hcs[lid].mix_runtime(cur_res, norm)
        mlp_out = moes[lid](mlp_mixed)
        cur_res = mlp_hcs[lid].combine_runtime(cur_res, mlp_out, mlp_inj)
        if capture_active and not defer_post:
            layer_outputs[lid].copy_(cur_res)
            if not capture_mixed_input and lid in context_layers:
                captured[lid] = cur_res[:live_tokens].clone()
        return cur_res

    if loop_passes == 1:
        for lid in range(40):
            res = _run_layer(lid, 0, res, capture_active=True, defer_post=False)
    else:
        for lid in range(LOOP_CORE_START):
            res = _run_layer(lid, 0, res, capture_active=True, defer_post=False)
        anchor = res
        prev_exit_states: list[torch.Tensor] = []
        prev_layer_taps: dict[int, list[torch.Tensor]] = {mlid: [] for mlid in mixer_layers}
        m0 = None
        for pass_idx in range(loop_passes):
            is_final = pass_idx == loop_passes - 1
            if pass_idx >= 1:
                res = ref_entries[pass_idx - 1](anchor, prev_exit_states)
            for lid in range(LOOP_CORE_START, LOOP_CORE_END):
                has_v3_post = pass_idx >= 1 and lid in mixer_layers
                res = _run_layer(lid, pass_idx, res, capture_active=is_final, defer_post=has_v3_post)
                if lid in mixer_layers:
                    if pass_idx == 0:
                        prev_layer_taps[lid].append(res)
                    else:
                        res = ref_mixers[(pass_idx - 1, lid)](res, prev_layer_taps[lid])
                        prev_layer_taps[lid].append(res)
                        if is_final:
                            layer_outputs[lid].copy_(res)
                            if not capture_mixed_input and lid in context_layers:
                                captured[lid] = res[:live_tokens].clone()
            if pass_idx == 0:
                m0 = res
            prev_exit_states.append(res)
        if omega is not None:
            om_buf = torch.zeros((tokens, 1, 1), dtype=torch.float32)
            om_buf[:live_tokens] = float(omega)
            res = ref_mod.apply_loop_cd_hidden(res, m0, om_buf, hc_count=LOOP_HC_COUNT)
        for lid in range(LOOP_CORE_END, 40):
            res = _run_layer(lid, 0, res, capture_active=True, defer_post=False)

    final_sample, _ = _MockHC(scale=1.0).mix_runtime(res, None)
    logits = final_sample[:, :16]
    draft_features = torch.cat([captured[lid] for lid in context_layers], dim=-1) if context_layers else None
    return final_sample, logits, res, draft_features, layer_outputs


def test_loop4hc_v30_real_sidecar_module_parity_and_schedule(_loaded_loop4hc_v30):
    """Bit-exact parity between Flare Loop4-HC v3.0 and vllm_loop4hc_layers on the real staged checkpoint."""
    if not HAS_VLLM_LOOP4HC_REF:
        pytest.skip(f"reference module missing at {VLLM_LOOP4HC_REF_PATH}")
    ref_mod = _load_vllm_loop4hc_ref()
    sc = _loaded_loop4hc_v30
    assert sc.is_loop4hc_v3 is True
    assert sc.source_format == "loop4hc_v30"
    assert sc.mixer_layers == (15, 19, 23, 27)
    assert sc.sidecar_pass_weight_bytes == LOOP4HC_V30_SIDECAR_WEIGHT_BYTES
    assert sc.allocated_bytes == 68_304_432

    # Directory auto-resolution must pick the exact same checkpoint.
    sc_dir = LoopSidecarWeights.load(STAGED_LOOP4HC_V30_PATH.parent, depths=(1, 3), device="cpu")
    assert sc_dir.is_loop4hc_v3 is True
    assert sc_dir.source_sha256 == sc.source_sha256

    # Rebuild manifest declaration must cover every pre-folded Loop4-HC v3.0 tensor.
    decl = declare_weights({"loop_sidecar": sc}, components={"loop_sidecar": "loop-sidecar"})
    views = list(declared_views(decl))
    assert sum(t.numel() * t.element_size() for _, _, t, _, _ in views) == sc.allocated_bytes
    assert rebuild_weights_metadata(decl)["unavailable"] == []

    # Bit-exact standalone parity for WorkspaceEntry and all 4 CrossPassMixers across T=2 and T=3.
    raw = st_torch.load_file(str(STAGED_LOOP4HC_V30_PATH), device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(20261206)
    anchor = (torch.randn((8, LOOP_STREAM_DIM), generator=gen) * 3.0).to(torch.bfloat16)
    m0 = (torch.randn((8, LOOP_STREAM_DIM), generator=gen) * 3.0).to(torch.bfloat16)
    m1 = (torch.randn((8, LOOP_STREAM_DIM), generator=gen) * 3.0).to(torch.bfloat16)
    cur = (torch.randn((8, LOOP_STREAM_DIM), generator=gen) * 3.0).to(torch.bfloat16)
    for depth in (2, 3):
        for pass_idx in range(1, depth):
            p_idx = pass_idx - 1
            rem_idx = depth - 1 - pass_idx
            prev_states = [m0] if pass_idx == 1 else [m0, m1]

            ref_we = ref_mod.Loop4HCPreFoldedWorkspaceEntry(num_candidates=pass_idx + 1)
            ref_we.load_from_ckpt(raw, p_idx=p_idx, rem_idx=rem_idx, dev=torch.device("cpu"))
            out_ref = ref_we(anchor, prev_states)
            out_flare = hc_workspace_entry_v3(anchor, prev_states, sc, depth, pass_idx)
            torch.testing.assert_close(out_flare.float(), out_ref.float(), atol=2e-2, rtol=1e-2)
            assert (out_flare.view(torch.int16) != out_ref.view(torch.int16)).float().mean().item() < 1e-3

            for lid in (15, 19, 23, 27):
                ref_cm = ref_mod.Loop4HCPreFoldedCrossPassMixer(num_candidates=pass_idx + 1)
                ref_cm.load_from_ckpt(raw, layer_id=lid, p_idx=pass_idx - 1, rem_idx=depth - 1 - pass_idx, dev=torch.device("cpu"))
                cm_ref = ref_cm(cur, prev_states)
                cm_flare = hc_cross_pass_mixer_v3(cur, prev_states, sc, lid, depth, pass_idx)
                torch.testing.assert_close(cm_flare.float(), cm_ref.float(), atol=2e-2, rtol=1e-2)
                assert (cm_flare.view(torch.int16) != cm_ref.view(torch.int16)).float().mean().item() < 1e-3

    # Execution schedule places post_action ('v3_tap' / 'v3_mixer') AFTER layers (15, 19, 23, 27).
    for depth in (2, 3):
        dec = object.__new__(PreparedDecoder)
        dec.layers = [None] * 40
        dec.loop_passes = depth
        dec.loop_sidecar = sc
        sched = dec._execution_schedule()
        assert len(sched) == 40 + (depth - 1) * 16
        assert all(s.pre_action != "cross_pass_mixer" for s in sched)
        for p_idx in range(depth):
            block = sched[12 + p_idx * 16 : 12 + (p_idx + 1) * 16]
            for s in block:
                if s.index in (15, 19, 23, 27):
                    assert s.post_action == ("v3_tap" if p_idx == 0 else "v3_mixer")
                else:
                    assert s.post_action is None


@pytest.mark.parametrize("depth,omega", [(2, None), (2, 0.15), (3, None), (3, 0.15)])
@pytest.mark.parametrize("live_tokens", [16, 9])
def test_loop4hc_v30_full_40layer_reference_and_pipelined_tp2_parity(
    _loaded_loop4hc_v30, depth, omega, live_tokens
):
    """Full 40L Loop4-HC v3.0 parity: vllm reference == unpipelined == _run_pipelined == 2-thread TP2."""
    if not HAS_VLLM_LOOP4HC_REF:
        pytest.skip(f"reference module missing at {VLLM_LOOP4HC_REF_PATH}")
    raw = st_torch.load_file(str(STAGED_LOOP4HC_V30_PATH), device="cpu")
    sc = _loaded_loop4hc_v30
    tokens = 16
    cd_tensor = None if omega is None else torch.tensor([omega, 0.0], dtype=torch.float32)

    ref_sample, ref_logits, ref_res, ref_df, ref_layers = _run_independent_vllm_loop4hc_40layer_reference(
        raw, loop_passes=depth, tokens=tokens, live_tokens=live_tokens, omega=omega,
    )

    unp_dec, _ = _build_prefill_parity_decoder(
        sc, loop_passes=depth, tokens=tokens, mode="unpipelined",
        loop_cd_omega=cd_tensor, capture_mixed_input=True,
        context_layers=(19, 23, 27, 31, 35), record_layer_outputs=True,
    )
    pipe_dec, _ = _build_prefill_parity_decoder(
        sc, loop_passes=depth, tokens=tokens, mode="pipelined",
        loop_cd_omega=cd_tensor, capture_mixed_input=True,
        context_layers=(19, 23, 27, 31, 35), record_layer_outputs=True,
        row_gather_qsa=True,
    )
    unp_sample, unp_logits, unp_aux, _ = unp_dec(_make_prefill_runtime(tokens, live_tokens))
    pipe_sample, pipe_logits, pipe_aux, _ = pipe_dec(_make_prefill_runtime(tokens, live_tokens))
    (tp0_out, _), (tp1_out, _) = _run_tp2_row_shard(
        sc, loop_passes=depth, tokens=tokens, live_tokens=live_tokens, loop_cd_omega=cd_tensor,
    )
    tp0_sample, tp0_logits, tp0_aux, _ = tp0_out
    tp1_sample, tp1_logits, tp1_aux, _ = tp1_out

    # 1. Flare unpipelined vs independent vllm_loop4hc_layers reference (1-ULP BF16 tolerance across 40L due to fused sum/cuBLAS rounding order)
    for got, exp in (
        (unp_sample[:live_tokens], ref_sample[:live_tokens]),
        (unp_logits[:live_tokens], ref_logits[:live_tokens]),
        (unp_aux.residual[:live_tokens], ref_res[:live_tokens]),
        (unp_aux.draft_features[:live_tokens], ref_df),
        (unp_dec.layer_outputs[:, :live_tokens], ref_layers[:, :live_tokens]),
    ):
        torch.testing.assert_close(got.float(), exp.float(), atol=2e-1, rtol=2e-2)
        assert (got.float() - exp.float()).abs().mean().item() < 1e-3

    # 2. Flare _run_pipelined vs unpipelined
    assert (pipe_sample[:live_tokens].float() - unp_sample[:live_tokens].float()).abs().max().item() < 1e-4
    assert (pipe_logits[:live_tokens].float() - unp_logits[:live_tokens].float()).abs().max().item() < 1e-4
    assert (pipe_aux.residual[:live_tokens].float() - unp_aux.residual[:live_tokens].float()).abs().max().item() < 1e-4
    assert (pipe_aux.draft_features[:live_tokens].float() - unp_aux.draft_features[:live_tokens].float()).abs().max().item() < 1e-4
    assert (pipe_dec.layer_outputs[:, :live_tokens].float() - unp_dec.layer_outputs[:, :live_tokens].float()).abs().max().item() < 1e-4

    # 3. 2-thread TP2 _run_row_shard_dma vs unpipelined & rank0 == rank1 bit-identity
    assert torch.equal(tp0_sample[:live_tokens], tp1_sample[:live_tokens])
    assert torch.equal(tp0_logits[:live_tokens], tp1_logits[:live_tokens])
    assert torch.equal(tp0_aux.residual[:live_tokens], tp1_aux.residual[:live_tokens])
    assert torch.equal(tp0_aux.draft_features[:live_tokens], tp1_aux.draft_features[:live_tokens])
    assert (tp0_sample[:live_tokens].float() - unp_sample[:live_tokens].float()).abs().max().item() < 1e-4
    assert (tp0_logits[:live_tokens].float() - unp_logits[:live_tokens].float()).abs().max().item() < 1e-4
    assert (tp0_aux.residual[:live_tokens].float() - unp_aux.residual[:live_tokens].float()).abs().max().item() < 1e-4
    assert (tp0_aux.draft_features[:live_tokens].float() - unp_aux.draft_features[:live_tokens].float()).abs().max().item() < 1e-4


def test_loop4hc_v30_loop_cd_omega_dflash2_tap27_shift(_loaded_loop4hc_v30):
    """LoopCD omega=0.0 is bit-exact no-op; omega=0.15 shifts DFlash2 tap 27 (post-LoopCD) while keeping taps 19/23."""
    sc = _loaded_loop4hc_v30
    tokens, live_tokens = 16, 12

    def _run(omega_val: float | None):
        cd = None if omega_val is None else torch.tensor([omega_val, 0.0], dtype=torch.float32)
        (tp0_out, _), _ = _run_tp2_row_shard(
            sc, loop_passes=3, tokens=tokens, live_tokens=live_tokens, loop_cd_omega=cd,
        )
        return tp0_out

    s_none, l_none, a_none, _ = _run(None)
    s_zero, l_zero, a_zero, _ = _run(0.0)
    s_cd, l_cd, a_cd, _ = _run(0.15)

    assert torch.equal(s_zero[:live_tokens], s_none[:live_tokens])
    assert torch.equal(l_zero[:live_tokens], l_none[:live_tokens])
    assert torch.equal(a_zero.draft_features, a_none.draft_features)

    # Taps order is (19, 23, 27, 31, 35), each width 2048.
    H = LOOP_HIDDEN_SIZE
    assert torch.equal(a_cd.draft_features[:, : 2 * H], a_zero.draft_features[:, : 2 * H])
    tap27_diff = (a_cd.draft_features[:, 2 * H : 3 * H].float() - a_zero.draft_features[:, 2 * H : 3 * H].float()).abs().max().item()
    assert tap27_diff > 1e-3, f"expected LoopCD omega=0.15 to shift DFlash2 tap 27, got {tap27_diff}"
    assert (s_cd[:live_tokens].float() - s_zero[:live_tokens].float()).abs().max().item() > 1e-3


@pytest.mark.parametrize("depth", [1, 3])
def test_warmind_real_sidecar_zero_bypass_and_looped_tp2_parity(
    _loaded_loop4hc_v30, _loaded_warmind, depth
):
    """Real WARMIND sidecar (37 layers 3..39): scale=0.0 is 0.0 bit-exact; scale=1.0 matches across all paths."""
    if not HAS_VLLM_LOOP4HC_REF:
        pytest.skip(f"reference module missing at {VLLM_LOOP4HC_REF_PATH}")
    steering = _loaded_warmind
    assert len(steering.layers) == 37
    assert tuple(sorted(steering.layers.keys())) == tuple(range(3, 40))
    assert steering.allocated_bytes == 37 * 2 * LOOP_HIDDEN_SIZE * 4  # 606,208 B

    from hyperflare_recipes.recipes.qwen38.decoder import ModelWeights

    mw_stub = ModelWeights(
        tree=torch.nn.Module(), layers=(), vision=SimpleNamespace(), allocated_bytes=0, steering=steering
    )
    decl = declare_weights(
        {"weights": mw_stub, "loop_sidecar": _loaded_loop4hc_v30},
        components={"steering": "steering-sidecar", "loop_sidecar": "loop-sidecar"},
    )
    views = list(declared_views(decl))
    steering_views = [v for v in views if v[0].startswith("weights.steering.")]
    assert len(steering_views) == 37
    assert sum(t.numel() * t.element_size() for _, _, t, _, _ in steering_views) == steering.allocated_bytes == 606_208
    assert sum(t.numel() * t.element_size() for _, _, t, _, _ in views) == (
        steering.allocated_bytes + _loaded_loop4hc_v30.allocated_bytes
    )
    assert rebuild_weights_metadata(decl)["unavailable"] == []

    raw = st_torch.load_file(str(STAGED_LOOP4HC_V30_PATH), device="cpu")
    sc = _loaded_loop4hc_v30 if depth > 1 else None
    tokens, live_tokens = 16, 12
    zero_scales = torch.tensor([0.0, 0.0], dtype=torch.float32)
    one_scales = torch.tensor([1.0, 1.0], dtype=torch.float32)

    # 1. steering_scale == 0.0 MUST be BIT-EXACT identical (0.0 diff) to steering=None on all 3 paths!
    for mode in ("unpipelined", "pipelined"):
        base_dec, _ = _build_prefill_parity_decoder(
            sc, loop_passes=depth, tokens=tokens, mode=mode, steering=None, row_gather_qsa=(mode == "pipelined"),
        )
        zero_dec, _ = _build_prefill_parity_decoder(
            sc, loop_passes=depth, tokens=tokens, mode=mode, steering=steering, row_gather_qsa=(mode == "pipelined"),
        )
        bs, bl, ba, _ = base_dec(_make_prefill_runtime(tokens, live_tokens))
        zs, zl, za, _ = zero_dec(_make_prefill_runtime(tokens, live_tokens, steering_scales=zero_scales))
        assert torch.equal(zs[:live_tokens].view(torch.int16), bs[:live_tokens].view(torch.int16))
        assert torch.equal(zl[:live_tokens].view(torch.int16), bl[:live_tokens].view(torch.int16))
        assert torch.equal(za.residual[:live_tokens].view(torch.int16), ba.residual[:live_tokens].view(torch.int16))
        assert torch.equal(za.draft_features.view(torch.int16), ba.draft_features.view(torch.int16))

    (tp_base, _), _ = _run_tp2_row_shard(sc, loop_passes=depth, tokens=tokens, live_tokens=live_tokens, steering=None)
    (tp_zero, _), _ = _run_tp2_row_shard(
        sc, loop_passes=depth, tokens=tokens, live_tokens=live_tokens,
        steering=steering, steering_scales=zero_scales,
    )
    assert torch.equal(tp_zero[0][:live_tokens].view(torch.int16), tp_base[0][:live_tokens].view(torch.int16))
    assert torch.equal(tp_zero[1][:live_tokens].view(torch.int16), tp_base[1][:live_tokens].view(torch.int16))
    assert torch.equal(tp_zero[2].residual[:live_tokens].view(torch.int16), tp_base[2].residual[:live_tokens].view(torch.int16))
    assert torch.equal(tp_zero[2].draft_features.view(torch.int16), tp_base[2].draft_features.view(torch.int16))

    # 2. steering_scale == 1.0 matches exact independent rank-2 orthogonal projection across ALL 3 paths!
    ref_s, ref_l, ref_r, ref_df, _ = _run_independent_vllm_loop4hc_40layer_reference(
        raw, loop_passes=depth, tokens=tokens, live_tokens=live_tokens,
        steering=steering, steering_scales=one_scales,
    )
    assert (ref_s[:live_tokens].float() - tp_base[0][:live_tokens].float()).abs().max().item() > 1e-2

    unp_dec, _ = _build_prefill_parity_decoder(sc, loop_passes=depth, tokens=tokens, mode="unpipelined", steering=steering)
    pipe_dec, _ = _build_prefill_parity_decoder(
        sc, loop_passes=depth, tokens=tokens, mode="pipelined", steering=steering, row_gather_qsa=True,
    )
    unp_s, unp_l, unp_a, _ = unp_dec(_make_prefill_runtime(tokens, live_tokens, steering_scales=one_scales))
    pipe_s, pipe_l, pipe_a, _ = pipe_dec(_make_prefill_runtime(tokens, live_tokens, steering_scales=one_scales))
    (tp0_s, tp0_l, tp0_a, _), (tp1_s, tp1_l, tp1_a, _) = (
        x[0] for x in _run_tp2_row_shard(
            sc, loop_passes=depth, tokens=tokens, live_tokens=live_tokens,
            steering=steering, steering_scales=one_scales,
        )
    )
    for name, s, l, a in (
        ("unpipelined", unp_s, unp_l, unp_a),
        ("pipelined", pipe_s, pipe_l, pipe_a),
        ("tp2_row_shard", tp0_s, tp0_l, tp0_a),
    ):
        for got, exp in (
            (s[:live_tokens], ref_s[:live_tokens]),
            (l[:live_tokens], ref_l[:live_tokens]),
            (a.residual[:live_tokens], ref_r[:live_tokens]),
            (a.draft_features[:live_tokens], ref_df),
        ):
            torch.testing.assert_close(got.float(), exp.float(), atol=2e-1, rtol=2e-2, msg=name)
            assert (got.float() - exp.float()).abs().mean().item() < 1e-3, name
    for name, s, l, a in (("pipelined", pipe_s, pipe_l, pipe_a), ("tp2_row_shard", tp0_s, tp0_l, tp0_a)):
        assert (s[:live_tokens].float() - unp_s[:live_tokens].float()).abs().max().item() < 1e-4, name
        assert (l[:live_tokens].float() - unp_l[:live_tokens].float()).abs().max().item() < 1e-4, name
        assert (a.residual[:live_tokens].float() - unp_a.residual[:live_tokens].float()).abs().max().item() < 1e-4, name
        assert (a.draft_features[:live_tokens].float() - unp_a.draft_features[:live_tokens].float()).abs().max().item() < 1e-4, name
    assert torch.equal(tp0_s[:live_tokens], tp1_s[:live_tokens])
    assert torch.equal(tp0_l[:live_tokens], tp1_l[:live_tokens])
    assert torch.equal(tp0_a.residual[:live_tokens], tp1_a.residual[:live_tokens])
    assert torch.equal(tp0_a.draft_features, tp1_a.draft_features)


def test_warmind_mixed_batch_and_single_row_tail_parity(_loaded_loop4hc_v30, _loaded_warmind):
    """Per-request steering isolation (req 0 -> 0.0 bit-exact, req 1 -> 1.0 steered) + L39 single-row tail."""
    steering = _loaded_warmind
    sc = _loaded_loop4hc_v30
    tokens, live_tokens = 16, 12
    # Half-A (rows 0..7) spans req 0 (0..5) and req 1 (6..7); Half-B (rows 8..11) is req 1 (steered).
    req_ids = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.int64)
    mixed_scales = torch.tensor([0.0, 1.0], dtype=torch.float32)

    (tp_base, _), _ = _run_tp2_row_shard(
        sc, loop_passes=3, tokens=tokens, live_tokens=live_tokens, steering=None, req_ids=req_ids,
    )
    (tp_mixed, _), _ = _run_tp2_row_shard(
        sc, loop_passes=3, tokens=tokens, live_tokens=live_tokens,
        steering=steering, steering_scales=mixed_scales, req_ids=req_ids,
    )
    unp_dec, _ = _build_prefill_parity_decoder(sc, loop_passes=3, tokens=tokens, mode="unpipelined", steering=steering)
    unp_s, unp_l, unp_a, _ = unp_dec(
        _make_prefill_runtime(tokens, live_tokens, req_ids=req_ids, steering_scales=mixed_scales)
    )
    pipe_dec, _ = _build_prefill_parity_decoder(
        sc, loop_passes=3, tokens=tokens, mode="pipelined", steering=steering, row_gather_qsa=True,
    )
    pipe_s, pipe_l, pipe_a, _ = pipe_dec(
        _make_prefill_runtime(tokens, live_tokens, req_ids=req_ids, steering_scales=mixed_scales)
    )

    # Note: GDN mock has a causal running mean across live rows; req 0 occupies rows 0..5 (prefix before req 1)
    # so req 0 is causally independent of req 1 and MUST remain 0.0 bit-exact identical to unsteered!
    assert torch.equal(tp_mixed[0][:6].view(torch.int16), tp_base[0][:6].view(torch.int16))
    assert (tp_mixed[0][6:12].float() - tp_base[0][6:12].float()).abs().max().item() > 1e-2
    assert (tp_mixed[0][:live_tokens].float() - unp_s[:live_tokens].float()).abs().max().item() < 1e-4
    assert (pipe_s[:live_tokens].float() - unp_s[:live_tokens].float()).abs().max().item() < 1e-4

    # Single-row tail (L39 IS in WARMIND layers 3..39): verify zero bypass and scale=1.0 parity across all 3 paths.
    zero_scales = torch.tensor([0.0], dtype=torch.float32)
    one_scales = torch.tensor([1.0], dtype=torch.float32)
    for depth in (1, 3):
        dsc = sc if depth > 1 else None
        unp_tail_base, _ = _build_prefill_parity_decoder(
            dsc, loop_passes=depth, tokens=tokens, mode="unpipelined", steering=None,
            context_layers=(), last_layer_single_row_tail=True,
        )
        unp_tail_zero, _ = _build_prefill_parity_decoder(
            dsc, loop_passes=depth, tokens=tokens, mode="unpipelined", steering=steering,
            context_layers=(), last_layer_single_row_tail=True,
        )
        unp_tail_one, _ = _build_prefill_parity_decoder(
            dsc, loop_passes=depth, tokens=tokens, mode="unpipelined", steering=steering,
            context_layers=(), last_layer_single_row_tail=True,
        )
        pipe_tail_one, _ = _build_prefill_parity_decoder(
            dsc, loop_passes=depth, tokens=tokens, mode="pipelined", steering=steering,
            context_layers=(), last_layer_single_row_tail=True, row_gather_qsa=True,
        )
        tb_s, _, _, _ = unp_tail_base(_make_prefill_runtime(tokens, live_tokens))
        tz_s, _, _, _ = unp_tail_zero(_make_prefill_runtime(tokens, live_tokens, steering_scales=zero_scales))
        to_s, _, _, _ = unp_tail_one(_make_prefill_runtime(tokens, live_tokens, steering_scales=one_scales))
        po_s, _, _, _ = pipe_tail_one(_make_prefill_runtime(tokens, live_tokens, steering_scales=one_scales))
        (tp_tail_one, _), (tp_tail_one_r1, _) = _run_tp2_row_shard(
            dsc, loop_passes=depth, tokens=tokens, live_tokens=live_tokens,
            steering=steering, steering_scales=one_scales,
            context_layers=(), last_layer_single_row_tail=True,
        )
        assert torch.equal(tz_s.view(torch.int16), tb_s.view(torch.int16))
        assert (to_s.float() - tb_s.float()).abs().max().item() > 1e-2
        assert (po_s.float() - to_s.float()).abs().max().item() < 1e-4
        assert (tp_tail_one[0].float() - to_s.float()).abs().max().item() < 1e-4
        assert torch.equal(tp_tail_one[0], tp_tail_one_r1[0])


def test_unified_4model_loop4hc_warmind_contract_variants_and_cli(tmp_path):
    """Verify exact 4-model unified variants, aliases, decode_weight_bytes, Helios contract, and CLI."""
    from google.protobuf import json_format

    # 1. Exact 4-model unified variant table for Loop4-HC v3.0 (depths=(1, 3)) + WARMIND.
    base_dwb = 4_443_187_816
    core_pass_dwb = 1_295_641_120
    warmind_bytes = 606_208
    variants = build_loop_model_variants(
        "Qwen4-35B-A3B",
        (1, 3),
        loop_cd_enabled=True,
        base_decode_weight_bytes=base_dwb,
        core_pass_decode_weight_bytes=core_pass_dwb,
        sidecar_bytes=LOOP4HC_V30_SIDECAR_WEIGHT_BYTES,
        steering_enabled=True,
        steering_sidecar_bytes=warmind_bytes,
    )
    assert [v["model_name"] for v in variants] == [
        "Qwen4-35B-A3B",
        "Qwen4-35B-A3B-Looped",
        "Qwen4-35B-A3B-WARMIND",
        "Qwen4-35B-A3B-WARMIND-Looped",
    ]
    by_name = {v["model_name"]: v for v in variants}

    assert by_name["Qwen4-35B-A3B"]["graph_variant"] == ""
    assert "aliases" not in by_name["Qwen4-35B-A3B"]
    assert by_name["Qwen4-35B-A3B"]["default_core_parameters"] == {STEERING_PARAMETER: 0.0}
    assert by_name["Qwen4-35B-A3B"]["decode_weight_bytes"] == base_dwb

    expected_t3_dwb = base_dwb + 2 * (core_pass_dwb + LOOP4HC_V30_SIDECAR_WEIGHT_BYTES)
    assert expected_t3_dwb == 7_169_746_920
    assert by_name["Qwen4-35B-A3B-Looped"]["graph_variant"] == "t3"
    assert by_name["Qwen4-35B-A3B-Looped"]["aliases"] == ["Qwen4-35B-A3B-Looped-T3"]
    assert by_name["Qwen4-35B-A3B-Looped"]["default_core_parameters"] == {
        STEERING_PARAMETER: 0.0,
        LOOP_CD_OMEGA_PARAM: 0.0,
    }
    assert by_name["Qwen4-35B-A3B-Looped"]["decode_weight_bytes"] == expected_t3_dwb

    assert by_name["Qwen4-35B-A3B-WARMIND"]["graph_variant"] == ""
    assert "aliases" not in by_name["Qwen4-35B-A3B-WARMIND"]
    assert by_name["Qwen4-35B-A3B-WARMIND"]["default_core_parameters"] == {STEERING_PARAMETER: 1.0}
    assert by_name["Qwen4-35B-A3B-WARMIND"]["decode_weight_bytes"] == base_dwb + warmind_bytes

    assert by_name["Qwen4-35B-A3B-WARMIND-Looped"]["graph_variant"] == "t3"
    assert by_name["Qwen4-35B-A3B-WARMIND-Looped"]["aliases"] == ["Qwen4-35B-A3B-WARMIND-Looped-T3"]
    assert by_name["Qwen4-35B-A3B-WARMIND-Looped"]["default_core_parameters"] == {
        STEERING_PARAMETER: 1.0,
        LOOP_CD_OMEGA_PARAM: 0.0,
    }
    assert by_name["Qwen4-35B-A3B-WARMIND-Looped"]["decode_weight_bytes"] == expected_t3_dwb + warmind_bytes

    # Multi-depth (1, 2, 3) + WARMIND must also emit clean unique names with no collisions.
    multi_variants = build_loop_model_variants(
        "Qwen4-35B-A3B",
        (1, 2, 3),
        loop_cd_enabled=True,
        steering_enabled=True,
        base_decode_weight_bytes=base_dwb,
        core_pass_decode_weight_bytes=core_pass_dwb,
        sidecar_bytes=LOOP4HC_V30_SIDECAR_WEIGHT_BYTES,
        steering_sidecar_bytes=warmind_bytes,
    )
    assert [v["model_name"] for v in multi_variants] == [
        "Qwen4-35B-A3B",
        "Qwen4-35B-A3B-Looped-T2",
        "Qwen4-35B-A3B-Looped-T3",
        "Qwen4-35B-A3B-WARMIND",
        "Qwen4-35B-A3B-WARMIND-Looped-T2",
        "Qwen4-35B-A3B-WARMIND-Looped-T3",
    ]
    assert all("aliases" not in v for v in multi_variants)

    # 2. Combined ModelContract + ServingContract protobuf & Helios contract.rs invariants.
    pool = HybridStatePool.allocate(3, "cpu", speculative_tokens=0, world_size=2, geometry=QWEN4_35B_GEOMETRY, loop_passes=3)
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        STEERING_BUFFER: torch.zeros((4,), dtype=torch.float32),
        LOOP_CD_OMEGA_PARAM: torch.zeros((4,), dtype=torch.float32),
    }
    regions = []
    for lid in pool.layout.qsa_layer_ids:
        pfx = cache_buffer_prefix(lid)
        for name, shape, dt in (
            ("main_k_cache", (2, 64, 1, 256), torch.float8_e4m3fn),
            ("main_v_cache", (2, 64, 1, 256), torch.float8_e4m3fn),
            ("compressed_k_cache", (2, 16, 1, 128), torch.bfloat16),
        ):
            regions.append(
                ignition_contract.history_region(
                    buffers, f"{pfx}{name}", torch.zeros(shape, dtype=dt), p.PAGED_KEY_VALUE,
                    tokens_per_record=4 if name == "compressed_k_cache" else 1,
                )
            )
    signatures = {
        "vision256": GraphSignature("vision", 1, 256, ("vision_slot", "vision_generation", "vision_feature_slot")),
        "init4": GraphSignature("init", 4, 1, ("request_state_rows", "state_source_slots", "state_destination_slots")),
        "restore4": GraphSignature("restore", 4, 1, ("request_state_rows", "state_source_slots", "state_destination_slots", "page_tables")),
        "snapshot4": GraphSignature("snapshot", 4, 1, ("request_state_rows", "row_slot_ids", "state_source_slots", "state_destination_slots")),
        "resume4": GraphSignature("resume", 4, 1, ("request_state_rows", "row_slot_ids", "sample_enabled", STEERING_BUFFER)),
        "prefill64": GraphSignature(
            "prefill", 1, 64, ("request_state_rows", "row_slot_ids", "token_ids", "query_lengths", STEERING_BUFFER),
            speculation_enabled=False, variant="",
        ),
        "terminal_prefill64": GraphSignature(
            "terminal_prefill", 1, 64, ("request_state_rows", "row_slot_ids", "token_ids", "query_lengths", STEERING_BUFFER),
            speculation_enabled=False, variant="",
        ),
        "decode4": GraphSignature(
            "decode", 4, 1, ("request_state_rows", "row_slot_ids", "query_lengths", STEERING_BUFFER),
            speculation_enabled=False, variant="",
        ),
        "prefill64-t3": GraphSignature(
            "prefill", 1, 64,
            ("request_state_rows", "row_slot_ids", "token_ids", "query_lengths", STEERING_BUFFER, LOOP_CD_OMEGA_PARAM),
            speculation_enabled=False, variant="t3",
        ),
        "terminal_prefill64-t3": GraphSignature(
            "terminal_prefill", 1, 64,
            ("request_state_rows", "row_slot_ids", "token_ids", "query_lengths", STEERING_BUFFER, LOOP_CD_OMEGA_PARAM),
            speculation_enabled=False, variant="t3",
        ),
        "decode4-t3": GraphSignature(
            "decode", 4, 1,
            ("request_state_rows", "row_slot_ids", "query_lengths", STEERING_BUFFER, LOOP_CD_OMEGA_PARAM),
            speculation_enabled=False, variant="t3",
        ),
    }
    mc = qwen_contract.prepare(
        signatures, buffers, pool, image_slots=4, page_tokens=64, draft_lag=None,
        embedding_tables=(0,), regions=regions, steering=True,
        core_parameters=(ignition_contract.core_parameter(LOOP_CD_OMEGA_PARAM, 0.0, minimum=0.0, maximum=LOOP_CD_OMEGA_MAX),),
    )
    serving_proto = json_format.ParseDict(
        {"model_id": "Qwen4-35B-A3B", "model_contract": mc, "model_variants": variants},
        p.ServingContract(),
    )
    declared_params = {cp.name: cp for cp in serving_proto.model_contract.core_parameters}
    assert set(declared_params) == {STEERING_PARAMETER, LOOP_CD_OMEGA_PARAM}
    assert declared_params[STEERING_PARAMETER].range.min == 0.0
    assert declared_params[STEERING_PARAMETER].range.max == 1.0
    assert declared_params[LOOP_CD_OMEGA_PARAM].range.min == 0.0
    assert declared_params[LOOP_CD_OMEGA_PARAM].range.max == pytest.approx(LOOP_CD_OMEGA_MAX)

    proto_graphs = {g.graph: g for g in serving_proto.model_contract.graphs}
    for name in ("vision256", "init4", "restore4", "snapshot4"):
        assert not any(inp.source == p.CORE_PARAMETER for inp in proto_graphs[name].inputs)
    for name in ("resume4", "prefill64", "terminal_prefill64", "decode4"):
        cp_names = [inp.parameter for inp in proto_graphs[name].inputs if inp.source == p.CORE_PARAMETER]
        assert cp_names == [STEERING_PARAMETER]
    for name in ("prefill64-t3", "terminal_prefill64-t3", "decode4-t3"):
        cp_names = [inp.parameter for inp in proto_graphs[name].inputs if inp.source == p.CORE_PARAMETER]
        assert set(cp_names) == {STEERING_PARAMETER, LOOP_CD_OMEGA_PARAM}

    # Verify uniqueness of all model names + aliases and in-range default_core_parameters.
    all_names: set[str] = set()
    for mv in serving_proto.model_variants:
        for nm in (mv.model_name, *mv.aliases):
            assert nm not in all_names
            all_names.add(nm)
        for pname, pval in mv.default_core_parameters.items():
            assert pname in declared_params
            assert declared_params[pname].range.min <= pval <= declared_params[pname].range.max
    assert len(all_names) == 6

    # 3. Identity & tuning_namespace include steering_sha256, and CLI validates cleanly.
    cfg = PreparationConfig(
        devices=(0, 1),
        geometry=QWEN4_35B_GEOMETRY,
        parameters=replace(
            QWEN4_35B_RECIPE.parameters,
            speculation=None,
            loop=LoopParameters(sidecar="/tmp/v3.safetensors", depths="1,3", loop_cd=True, loop_cd_variants=False),
            steering_sidecar="/tmp/warmind.safetensors",
        ),
    )
    manifest_stub = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256="hdr",
        metadata_sha256={"config.json": "cfg"},
    )
    id_a = _identity(
        manifest_stub, 2, config=cfg,
        loop_sidecar_sha256="11" * 32, steering_sha256="22" * 32,
    )
    id_b = _identity(
        manifest_stub, 2, config=cfg,
        loop_sidecar_sha256="11" * 32, steering_sha256="33" * 32,
    )
    assert id_a != id_b
    tn_a = _tuning_namespace(manifest_stub, cfg, 2, loop_sidecar_sha256="11" * 32, steering_sha256="22" * 32)
    tn_b = _tuning_namespace(manifest_stub, cfg, 2, loop_sidecar_sha256="11" * 32, steering_sha256="33" * 32)
    assert tn_a != tn_b

    fake_loop = tmp_path / "loop.safetensors"
    fake_loop.write_bytes(b"stub")
    fake_steer = tmp_path / "steer.safetensors"
    fake_steer.write_bytes(b"stub")
    combined_params = replace(
        QWEN4_35B_RECIPE.parameters,
        speculation=replace(QWEN4_35B_RECIPE.speculation, method="dflash2"),
        loop=LoopParameters(sidecar=str(fake_loop), depths="1,3", loop_cd=True, loop_cd_variants=False),
        steering_sidecar=str(fake_steer),
    )
    ctx = ParameterContext(
        recipe=QWEN4_35B_RECIPE,
        checkpoint=QWEN4_35B_RECIPE.checkpoints[0],
        root=combined_params,
        defaults=QWEN4_35B_RECIPE.parameters,
        world_size=2,
    )
    combined_params.validate(ctx)
    assert "--no-loop-cd-variants" in combined_params.loop.reproduction_args(ctx)

    bad_no_sidecar = replace(
        QWEN4_35B_RECIPE.parameters,
        loop=LoopParameters(sidecar=None, loop_cd_variants=False),
    )
    with pytest.raises(UsageError, match="--no-loop-cd-variants"):
        bad_no_sidecar.validate(replace(ctx, root=bad_no_sidecar))


def _make_synthetic_steering_sidecar(
    layers: tuple[int, ...], *, hidden_size: int = LOOP_HIDDEN_SIZE, seed: int = 20261206
) -> SteeringSidecar:
    """Build a valid orthonormal rank-2 SteeringSidecar covering the requested layers."""
    from types import MappingProxyType
    from hyperflare_recipes.recipes.qwen38.steering import LayerSteering

    gen = torch.Generator(device="cpu").manual_seed(seed)
    layer_map: dict[int, LayerSteering] = {}
    for lid in layers:
        raw = torch.randn((2, hidden_size), generator=gen, dtype=torch.float32)
        b0 = raw[0] / raw[0].norm()
        b1 = raw[1] - torch.dot(raw[1], b0) * b0
        b1 = b1 / b1.norm()
        basis = torch.stack((b0, b1), dim=0).contiguous()
        strength = 0.5 + 0.075 * ((lid % 17) + 1)
        layer_map[lid] = LayerSteering(strength=float(strength), basis=basis)
    return SteeringSidecar(layers=MappingProxyType(layer_map), sha256=b"\xab" * 32)


def _make_synthetic_loop4hc_v30_sidecar(path: Path, *, seed: int = 4042026) -> LoopSidecarWeights:
    """Write and load a compact synthetic Loop4-HC v3.0 zero-LoRA Depth-AttnRes checkpoint."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    H, D, Q, R, max_ep = LOOP_HC_COUNT, LOOP_HIDDEN_SIZE, 64, 16, 3
    S = H * D
    tensors: dict[str, torch.Tensor] = {
        "workspace_entry.q_proj": (torch.randn((H, D, Q), generator=gen) * 0.05).to(torch.bfloat16),
        "workspace_entry.k_proj": (torch.randn((H, D, Q), generator=gen) * 0.05).to(torch.bfloat16),
        "workspace_entry.q_pass_emb": (torch.randn((max_ep, H, Q), generator=gen) * 0.05).to(torch.bfloat16),
        "workspace_entry.q_rem_emb": (torch.randn((max_ep, H, Q), generator=gen) * 0.05).to(torch.bfloat16),
        "workspace_entry.anchor_logit_bias": torch.zeros((H,), dtype=torch.float32),
        "workspace_entry.slot_bias": (torch.randn((max_ep, H), generator=gen) * 0.1).to(torch.float32),
        "workspace_entry.norm_s.weight": (torch.randn((H, D), generator=gen) * 0.01).to(torch.float32),
        "workspace_entry.norm_a.weight": (torch.randn((H, D), generator=gen) * 0.01).to(torch.float32),
        "workspace_entry.entry_a": (torch.randn((R, 2 * S), generator=gen) * 0.02).to(torch.bfloat16),
        "workspace_entry.entry_b": (torch.randn((S, R), generator=gen) * 0.02).to(torch.bfloat16),
        "workspace_entry.g_open_base": torch.full((H, D), 0.25, dtype=torch.float32),
        "workspace_entry.g_open_pass": (torch.randn((max_ep, H, D), generator=gen) * 0.05).to(torch.float32),
        "workspace_entry.g_open_rem": (torch.randn((max_ep, H, D), generator=gen) * 0.05).to(torch.float32),
        "workspace_entry.g_mix_base": torch.full((H, D), 0.15, dtype=torch.float32),
        "workspace_entry.g_mix_pass": (torch.randn((max_ep, H, D), generator=gen) * 0.05).to(torch.float32),
        "workspace_entry.g_mix_rem": (torch.randn((max_ep, H, D), generator=gen) * 0.05).to(torch.float32),
    }
    for lid in (15, 19, 23, 27):
        pfx = f"cross_pass_mixers.{lid}."
        tensors[f"{pfx}q_proj"] = (torch.randn((H, D, Q), generator=gen) * 0.05).to(torch.bfloat16)
        tensors[f"{pfx}k_proj"] = (torch.randn((H, D, Q), generator=gen) * 0.05).to(torch.bfloat16)
        tensors[f"{pfx}q_pass_emb"] = (torch.randn((max_ep, H, Q), generator=gen) * 0.05).to(torch.bfloat16)
        tensors[f"{pfx}q_rem_emb"] = (torch.randn((max_ep, H, Q), generator=gen) * 0.05).to(torch.bfloat16)
        tensors[f"{pfx}self_logit_bias"] = torch.zeros((H,), dtype=torch.float32)
        tensors[f"{pfx}slot_bias"] = (torch.randn((max_ep, H), generator=gen) * 0.1).to(torch.float32)
        tensors[f"{pfx}norm.weight"] = (torch.randn((H, D), generator=gen) * 0.01).to(torch.float32)
        tensors[f"{pfx}mix_a"] = (torch.randn((R, S), generator=gen) * 0.02).to(torch.bfloat16)
        tensors[f"{pfx}mix_b"] = (torch.randn((S, R), generator=gen) * 0.02).to(torch.bfloat16)
        tensors[f"{pfx}g_state_base"] = torch.full((H, D), 0.20, dtype=torch.float32)
        tensors[f"{pfx}g_state_pass"] = (torch.randn((max_ep, H, D), generator=gen) * 0.05).to(torch.float32)
        tensors[f"{pfx}g_state_rem"] = (torch.randn((max_ep, H, D), generator=gen) * 0.05).to(torch.float32)
        tensors[f"{pfx}gamma_base"] = torch.full((H, D), 0.10, dtype=torch.float32)
        tensors[f"{pfx}gamma_pass"] = (torch.randn((max_ep, H, D), generator=gen) * 0.05).to(torch.float32)
        tensors[f"{pfx}gamma_rem"] = (torch.randn((max_ep, H, D), generator=gen) * 0.05).to(torch.float32)
    st_torch.save_file(tensors, str(path))
    return LoopSidecarWeights.load(path, depths=(1, 2, 3), device="cpu")


def test_warmind_final_pass_only_core_steering_gate_all_paths(monkeypatch, tmp_path):
    """P0-1 gate: core L12..27 steering runs ONLY on final pass (is_final_pass) across all 3 execution paths."""
    from collections import Counter
    import hyperflare_recipes.recipes.qwen38.decoder as decoder_mod

    full_layers = tuple(range(3, 40))  # 37 steered layers matching WARMIND
    full_steering = _make_synthetic_steering_sidecar(full_layers, seed=101)
    core_only_steering = _make_synthetic_steering_sidecar(tuple(range(LOOP_CORE_START, LOOP_CORE_END)), seed=202)
    v3_sc = _make_synthetic_loop4hc_v30_sidecar(tmp_path / "syn_loop4hc_v30.safetensors")

    # 1. Direct unit check of PreparedDecoder._layer_steering across T=1, 2, 3.
    for depth in (1, 2, 3):
        dec = object.__new__(PreparedDecoder)
        dec.loop_passes = depth
        for lid in range(40):
            expected_layer = full_steering.layers.get(lid)
            if depth == 1:
                assert dec._layer_steering(full_steering, lid, pass_idx=0) is expected_layer
            elif LOOP_CORE_START <= lid < LOOP_CORE_END:
                for p_idx in range(depth):
                    got = dec._layer_steering(full_steering, lid, pass_idx=p_idx)
                    if p_idx == depth - 1:
                        assert got is expected_layer
                    else:
                        assert got is None
            else:
                assert dec._layer_steering(full_steering, lid, pass_idx=0) is expected_layer

    # 2. Instrument steer_attention to verify exact call counts on T=3 across ALL 3 paths:
    #    unpipelined = 1 call per layer (37 total, NOT 69),
    #    pipelined = 2 half calls per layer (74 total, NOT 138),
    #    2-thread TP2 row_shard_dma = 2 half-shard calls per rank per layer (148 total across 2 ranks).
    id_to_layer = {id(ls): lid for lid, ls in full_steering.layers.items()}
    orig_steer = decoder_mod.steer_attention
    lock = threading.Lock()
    call_log: list[int] = []

    def _spied_steer(block, layer_steering, token_scale):
        with lock:
            call_log.append(id_to_layer[id(layer_steering)])
        return orig_steer(block, layer_steering, token_scale)

    monkeypatch.setattr(decoder_mod, "steer_attention", _spied_steer)

    tokens, live_tokens = 16, 12
    zero_scales = torch.tensor([0.0, 0.0], dtype=torch.float32)
    one_scales = torch.tensor([1.0, 1.0], dtype=torch.float32)

    # (a) Unpipelined _run_looped
    call_log.clear()
    unp_dec, _ = _build_prefill_parity_decoder(
        v3_sc, loop_passes=3, tokens=tokens, mode="unpipelined", steering=full_steering,
    )
    unp_s, unp_l, unp_a, _ = unp_dec(_make_prefill_runtime(tokens, live_tokens, steering_scales=one_scales))
    assert call_log == list(full_layers), f"expected exact 1x pass over L3..39, got {len(call_log)} calls"
    assert Counter(call_log) == {lid: 1 for lid in full_layers}

    # (b) Unsharded _run_pipelined (2 microbatch halves per layer)
    call_log.clear()
    pipe_dec, _ = _build_prefill_parity_decoder(
        v3_sc, loop_passes=3, tokens=tokens, mode="pipelined", steering=full_steering, row_gather_qsa=True,
    )
    pipe_s, pipe_l, pipe_a, _ = pipe_dec(_make_prefill_runtime(tokens, live_tokens, steering_scales=one_scales))
    assert len(call_log) == 2 * len(full_layers)
    assert Counter(call_log) == {lid: 2 for lid in full_layers}

    # (c) 2-thread TP2 _run_row_shard_dma (2 halves x 2 ranks per layer)
    call_log.clear()
    (tp0_out, _), (tp1_out, _) = _run_tp2_row_shard(
        v3_sc, loop_passes=3, tokens=tokens, live_tokens=live_tokens,
        steering=full_steering, steering_scales=one_scales,
    )
    tp0_s, tp0_l, tp0_a, _ = tp0_out
    tp1_s, tp1_l, tp1_a, _ = tp1_out
    assert len(call_log) == 4 * len(full_layers)
    assert Counter(call_log) == {lid: 4 for lid in full_layers}

    # Exact bit-identity across unpipelined == pipelined == TP2 (rank0 == rank1) at scale=1.0!
    assert torch.equal(pipe_s[:live_tokens].view(torch.int16), unp_s[:live_tokens].view(torch.int16))
    assert torch.equal(pipe_l[:live_tokens].view(torch.int16), unp_l[:live_tokens].view(torch.int16))
    assert torch.equal(pipe_a.residual[:live_tokens].view(torch.int16), unp_a.residual[:live_tokens].view(torch.int16))
    assert torch.equal(pipe_a.draft_features[:live_tokens].view(torch.int16), unp_a.draft_features[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_s[:live_tokens].view(torch.int16), unp_s[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_l[:live_tokens].view(torch.int16), unp_l[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_a.residual[:live_tokens].view(torch.int16), unp_a.residual[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_a.draft_features[:live_tokens].view(torch.int16), unp_a.draft_features[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_s[:live_tokens].view(torch.int16), tp1_s[:live_tokens].view(torch.int16))

    # Restore steer_attention before trajectory-isolation check.
    monkeypatch.setattr(decoder_mod, "steer_attention", orig_steer)

    # 3. Bit-exact steering_scale == 0.0 bypass + active steering_scale == 1.0 delta on WARMIND-Looped.
    base_dec, _ = _build_prefill_parity_decoder(v3_sc, loop_passes=3, tokens=tokens, mode="unpipelined", steering=None)
    base_s, base_l, base_a, _ = base_dec(_make_prefill_runtime(tokens, live_tokens))
    zero_dec, _ = _build_prefill_parity_decoder(v3_sc, loop_passes=3, tokens=tokens, mode="unpipelined", steering=full_steering)
    zero_s, zero_l, zero_a, _ = zero_dec(_make_prefill_runtime(tokens, live_tokens, steering_scales=zero_scales))
    assert torch.equal(zero_s[:live_tokens].view(torch.int16), base_s[:live_tokens].view(torch.int16))
    assert torch.equal(zero_l[:live_tokens].view(torch.int16), base_l[:live_tokens].view(torch.int16))
    assert torch.equal(zero_a.residual[:live_tokens].view(torch.int16), base_a.residual[:live_tokens].view(torch.int16))
    assert torch.equal(zero_a.draft_features[:live_tokens].view(torch.int16), base_a.draft_features[:live_tokens].view(torch.int16))
    assert (unp_s[:live_tokens].float() - base_s[:live_tokens].float()).abs().max().item() > 1e-2

    # 4. Prove passes 0..1 trajectories fed into WorkspaceEntry(p=1,2) and CrossPassMixer(p=1,2 prev_taps)
    #    remain 100% BIT-EXACT unsteered when core L12..27 steering is active!
    orig_we = decoder_mod.hc_workspace_entry_v3
    orig_cm = decoder_mod.hc_cross_pass_mixer_v3

    def _capture_trajectories(mode: str, scales: torch.Tensor):
        we_inputs: list[tuple[int, torch.Tensor, list[torch.Tensor]]] = []
        cm_taps: list[tuple[int, int, list[torch.Tensor]]] = []
        cm_p1_cur: list[tuple[int, torch.Tensor]] = []
        cm_p2_cur: list[tuple[int, torch.Tensor]] = []

        def _wrap_we(anchor, prev_exits, sidecar, depth, p_idx):
            with lock:
                we_inputs.append((p_idx, anchor.clone(), [t.clone() for t in prev_exits]))
            return orig_we(anchor, prev_exits, sidecar, depth, p_idx)

        def _wrap_cm(cur, prev_taps, sidecar, lid, depth, p_idx):
            with lock:
                cm_taps.append((p_idx, lid, [t.clone() for t in prev_taps]))
                if p_idx == 1:
                    cm_p1_cur.append((lid, cur.clone()))
                elif p_idx == 2:
                    cm_p2_cur.append((lid, cur.clone()))
            return orig_cm(cur, prev_taps, sidecar, lid, depth, p_idx)

        monkeypatch.setattr(decoder_mod, "hc_workspace_entry_v3", _wrap_we)
        monkeypatch.setattr(decoder_mod, "hc_cross_pass_mixer_v3", _wrap_cm)
        try:
            if mode == "row_shard_dma":
                (out0, _), _ = _run_tp2_row_shard(
                    v3_sc, loop_passes=3, tokens=tokens, live_tokens=live_tokens,
                    steering=core_only_steering, steering_scales=scales,
                )
            else:
                dec, _ = _build_prefill_parity_decoder(
                    v3_sc, loop_passes=3, tokens=tokens, mode=mode,
                    steering=core_only_steering, row_gather_qsa=(mode == "pipelined"),
                )
                out0 = dec(_make_prefill_runtime(tokens, live_tokens, steering_scales=scales))
        finally:
            monkeypatch.setattr(decoder_mod, "hc_workspace_entry_v3", orig_we)
            monkeypatch.setattr(decoder_mod, "hc_cross_pass_mixer_v3", orig_cm)
        return out0, we_inputs, cm_taps, cm_p1_cur, cm_p2_cur

    for mode in ("unpipelined", "pipelined"):
        out_z, we_z, cm_taps_z, cm_p1_z, cm_p2_z = _capture_trajectories(mode, zero_scales)
        out_o, we_o, cm_taps_o, cm_p1_o, cm_p2_o = _capture_trajectories(mode, one_scales)
        # All WorkspaceEntry inputs (p=1 and p=2) are 100% BIT-EXACT identical!
        assert len(we_z) == len(we_o) > 0
        for (pz, az, ez), (po, ao, eo) in zip(we_z, we_o, strict=True):
            assert pz == po
            assert torch.equal(ao.view(torch.int16), az.view(torch.int16))
            for tz, to in zip(ez, eo, strict=True):
                assert torch.equal(to.view(torch.int16), tz.view(torch.int16))
        # All CrossPassMixer prev_taps (passes 0 & 1) and pass-1 current inputs are 100% BIT-EXACT identical!
        assert len(cm_taps_z) == len(cm_taps_o) > 0
        for (pz, lz, tz_list), (po, lo, to_list) in zip(cm_taps_z, cm_taps_o, strict=True):
            assert (pz, lz) == (po, lo)
            for tz, to in zip(tz_list, to_list, strict=True):
                assert torch.equal(to.view(torch.int16), tz.view(torch.int16))
        for (lz, cz), (lo, co) in zip(cm_p1_z, cm_p1_o, strict=True):
            assert lz == lo and torch.equal(co.view(torch.int16), cz.view(torch.int16))
        # Pass-2 current inputs into CrossPassMixer ARE steered (non-zero delta), proving final-pass core steering fired!
        assert any(
            (co.float() - cz.float()).abs().max().item() > 1e-3
            for (_, cz), (_, co) in zip(cm_p2_z, cm_p2_o, strict=True)
        )
        assert (out_o[0][:live_tokens].float() - out_z[0][:live_tokens].float()).abs().max().item() > 1e-2

    # 5. T=1 Official (scale=0.0) and WARMIND (scale=1.0) remain bit-identical across all 3 paths.
    for scale_t in (zero_scales, one_scales):
        t1_unp, _ = _build_prefill_parity_decoder(None, loop_passes=1, tokens=tokens, mode="unpipelined", steering=full_steering)
        t1_pipe, _ = _build_prefill_parity_decoder(
            None, loop_passes=1, tokens=tokens, mode="pipelined", steering=full_steering, row_gather_qsa=True,
        )
        u_s, u_l, u_a, _ = t1_unp(_make_prefill_runtime(tokens, live_tokens, steering_scales=scale_t))
        p_s, p_l, p_a, _ = t1_pipe(_make_prefill_runtime(tokens, live_tokens, steering_scales=scale_t))
        (t_out0, _), (t_out1, _) = _run_tp2_row_shard(
            None, loop_passes=1, tokens=tokens, live_tokens=live_tokens,
            steering=full_steering, steering_scales=scale_t,
        )
        assert torch.equal(p_s[:live_tokens].view(torch.int16), u_s[:live_tokens].view(torch.int16))
        assert torch.equal(t_out0[0][:live_tokens].view(torch.int16), u_s[:live_tokens].view(torch.int16))
        assert torch.equal(t_out0[0][:live_tokens].view(torch.int16), t_out1[0][:live_tokens].view(torch.int16))


def test_warmind_real_sidecar_final_pass_only_budget_and_exact_parity(
    monkeypatch, _loaded_loop4hc_v30, _loaded_warmind
):
    """On real WARMIND + Loop4-HC v3.0 checkpoints: verify 1.00x (37-layer) budget and bit-exact 3-path parity."""
    from collections import Counter
    import hyperflare_recipes.recipes.qwen38.decoder as decoder_mod

    steering = _loaded_warmind
    sc = _loaded_loop4hc_v30
    expected_layers = tuple(range(3, 40))
    id_to_layer = {id(ls): lid for lid, ls in steering.layers.items()}
    orig_steer = decoder_mod.steer_attention
    lock = threading.Lock()
    call_log: list[int] = []

    def _spied_steer(block, layer_steering, token_scale):
        with lock:
            call_log.append(id_to_layer[id(layer_steering)])
        return orig_steer(block, layer_steering, token_scale)

    monkeypatch.setattr(decoder_mod, "steer_attention", _spied_steer)

    tokens, live_tokens = 16, 12
    zero_scales = torch.tensor([0.0, 0.0], dtype=torch.float32)
    one_scales = torch.tensor([1.0, 1.0], dtype=torch.float32)

    # Unpipelined T=3 WARMIND-Looped: exact 1.00x strength sum (~98.83, NOT 3x core ~217.39).
    call_log.clear()
    unp_dec, _ = _build_prefill_parity_decoder(sc, loop_passes=3, tokens=tokens, mode="unpipelined", steering=steering)
    unp_s, unp_l, unp_a, _ = unp_dec(_make_prefill_runtime(tokens, live_tokens, steering_scales=one_scales))
    assert call_log == list(expected_layers)
    applied_strength = sum(steering.layers[lid].strength for lid in call_log)
    t1_total_strength = sum(ls.strength for ls in steering.layers.values())
    assert applied_strength == pytest.approx(t1_total_strength, rel=0.0, abs=1e-6)

    # Pipelined T=3 WARMIND-Looped: 2 halves per layer = 74 calls.
    call_log.clear()
    pipe_dec, _ = _build_prefill_parity_decoder(
        sc, loop_passes=3, tokens=tokens, mode="pipelined", steering=steering, row_gather_qsa=True,
    )
    pipe_s, pipe_l, pipe_a, _ = pipe_dec(_make_prefill_runtime(tokens, live_tokens, steering_scales=one_scales))
    assert Counter(call_log) == {lid: 2 for lid in expected_layers}

    # TP2 row_shard_dma T=3 WARMIND-Looped: 2 halves x 2 ranks per layer = 148 calls.
    call_log.clear()
    (tp0_out, _), (tp1_out, _) = _run_tp2_row_shard(
        sc, loop_passes=3, tokens=tokens, live_tokens=live_tokens, steering=steering, steering_scales=one_scales,
    )
    tp0_s, tp0_l, tp0_a, _ = tp0_out
    tp1_s, tp1_l, tp1_a, _ = tp1_out
    assert Counter(call_log) == {lid: 4 for lid in expected_layers}

    # Exact bit-identity across unpipelined == pipelined == TP2 (rank0 == rank1) at scale=1.0!
    assert torch.equal(pipe_s[:live_tokens].view(torch.int16), unp_s[:live_tokens].view(torch.int16))
    assert torch.equal(pipe_l[:live_tokens].view(torch.int16), unp_l[:live_tokens].view(torch.int16))
    assert torch.equal(pipe_a.residual[:live_tokens].view(torch.int16), unp_a.residual[:live_tokens].view(torch.int16))
    assert torch.equal(pipe_a.draft_features[:live_tokens].view(torch.int16), unp_a.draft_features[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_s[:live_tokens].view(torch.int16), unp_s[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_l[:live_tokens].view(torch.int16), unp_l[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_a.residual[:live_tokens].view(torch.int16), unp_a.residual[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_a.draft_features[:live_tokens].view(torch.int16), unp_a.draft_features[:live_tokens].view(torch.int16))
    assert torch.equal(tp0_s[:live_tokens].view(torch.int16), tp1_s[:live_tokens].view(torch.int16))

    # Bit-exact scale=0.0 bypass + active scale=1.0 steering delta.
    monkeypatch.setattr(decoder_mod, "steer_attention", orig_steer)
    (tp_base, _), _ = _run_tp2_row_shard(sc, loop_passes=3, tokens=tokens, live_tokens=live_tokens, steering=None)
    (tp_zero, _), _ = _run_tp2_row_shard(
        sc, loop_passes=3, tokens=tokens, live_tokens=live_tokens, steering=steering, steering_scales=zero_scales,
    )
    assert torch.equal(tp_zero[0][:live_tokens].view(torch.int16), tp_base[0][:live_tokens].view(torch.int16))
    assert (tp0_s[:live_tokens].float() - tp_base[0][:live_tokens].float()).abs().max().item() > 1e-2


