# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for unified multi-variant Looped-Qwen4-35B-A3B (`T=1,2,3` + LoopCD + Vision + DFlash2)."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import safetensors.torch as st_torch
import torch

from hyperflare_recipes.components.dflash2 import PreparedContextCapture
from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
from hyperflare_recipes.recipes.qwen38 import contract as qwen_contract
from hyperflare_recipes.recipes.qwen38.bootstrap import (
    PreparationConfig,
    _identity,
    _tuning_namespace,
)
from hyperflare_recipes.recipes.qwen38.decoder import DecoderAuxiliary, PreparedDecoder
from hyperflare_recipes.recipes.qwen38.dflash import PreparedTargetState
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.loop_sidecar import (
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
    hc_workspace_entry,
    kv_storage_prefix,
    loop_cd_hidden,
    parse_loop_depths,
    pass_indices,
    qsa_region_prefix,
    virtual_layer_id,
)
from hyperflare_recipes.recipes.qwen38.recipe import (
    LoopParameters,
    QWEN4_35B_RECIPE,
    RECIPE,
)
from hyperflare_recipes.recipes.qwen38.state import (
    HybridStateLayout,
    HybridStatePool,
    checkpoint_copy_layout,
)
from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import MixedPrefillParameters, ParameterContext
from ignition.preparation import contract as ignition_contract
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views, rebuild_weights_metadata

STAGED_SIDECAR_DIR = Path("/mnt/sata-stripe/models/sliderforthewin/Looped-Qwen4-35B-A3B")
REF_VERIFIER_PATH = Path("/srv/cache/flare-qwen4-sm89/verify_loop_math_ref.py")

HAS_STAGED_SIDECAR = (STAGED_SIDECAR_DIR / "ckpt_best.safetensors").is_file()
HAS_REF_VERIFIER = REF_VERIFIER_PATH.is_file()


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
            checkpoint=QWEN4_35B_RECIPE.checkpoints[1],
            root=params,
            defaults=QWEN4_35B_RECIPE.parameters,
            world_size=world_size,
        )
        base_costs = QWEN4_35B_RECIPE.costs(world_size, spec_param, QWEN4_35B_RECIPE.checkpoints[1])
        adj = params.adjust_rank_costs(base_costs, ctx)
        assert adj.state_row_bytes == layout.row_bytes
        expected_page_layer = 69_632 if world_size == 1 else 36_864
        assert adj.page_bytes == len(layout.qsa_layer_ids) * expected_page_layer
        assert params.adjust_weights_bytes(10_000_000_000, ctx) == 10_000_000_000 + LOOP_SIDECAR_WEIGHT_BYTES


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
    ckpt = QWEN4_35B_RECIPE.checkpoints[1]  # eidonix/Qwen4-35B-A3B-MXFP8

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
