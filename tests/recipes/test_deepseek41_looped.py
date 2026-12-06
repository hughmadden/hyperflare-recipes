# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU parity, sharding, WARMIND composition, pool, decoder, and contract tests for Looped DeepSeek-V4.1."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file as load_safetensors
import torch

from ignition.declaration import RankCosts
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import contract as c
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.components.attention_output import (
    PreparedGroupedOutputProjection,
    _apply_inv_rope_unfused,
)
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import terminal_prefill_capacities
from hyperflare_recipes.components.runtime_overlay import (
    OVERLAY_SLOT_PARAMETER,
    PreparedOverlayProjection,
    RuntimeOverlayState,
    SITE_SHARED_W2,
    SITE_WO_B,
)
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from hyperflare_recipes.recipes.deepseek41.attention import PreparedBF16GroupedOutputProjection
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _variant_text_graph_specs,
)
from hyperflare_recipes.recipes.deepseek41.config import (
    ModelConfig,
    QUALIFIED_ENCODER_SCHEDULE,
    TEXT_GEOMETRY,
)
from hyperflare_recipes.recipes.deepseek41.contract import checkpoint_encoding, prepare as prepare_contract
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder
from hyperflare_recipes.recipes.deepseek41.loop_sidecar import (
    LOOP_CD_MAX_OMEGA,
    LOOP_CD_OMEGA_PARAM,
    LoopSidecarWeights,
    ShardedLayerLoRA,
    build_loop_model_variants,
    deepseek41_decode_weight_bytes,
    graph_variant_for_depth,
    grouped_wo_a_lora_delta,
    loop_cd_hidden,
    lora_addmm,
    parse_loop_depths,
    sidecar_weight_bytes,
    workspace_entry_apply,
)
from hyperflare_recipes.recipes.deepseek41.pool import (
    ContinuationPool,
    PAGE_TOKENS,
    SWA_RECORD_BYTES,
    continuation_layout,
    page_bytes,
    window_region_name,
)
from hyperflare_recipes.recipes.deepseek41.recipe import (
    DeepSeek41Parameters,
    LoopParameters,
    RECIPE,
    _sidecar_weight_bytes_pure,
)

REAL_SIDECAR_DIR = Path(
    os.environ.get(
        "FLARE_TEST_DS41_LOOP_SIDECAR",
        "/mnt/sata-stripe/models/sliderforthewin/Looped-DeepSeek-V4.1-Flash",
    )
)
REAL_WARMIND_OVERLAY = Path(
    os.environ.get(
        "FLARE_TEST_DS41_WARMIND_OVERLAY",
        "/srv/cache/flare-ds41-looped/overlays/warmind-1017-v1.1.overlay.safetensors",
    )
)
REAL_DS41_CONFIG = Path(
    os.environ.get(
        "FLARE_TEST_DS41_CONFIG",
        "/srv/cache/flare-ds41-looped/ds41-config.json",
    )
)


def _load_vllm_math_ops():
    math_ops_path = REAL_SIDECAR_DIR / "vllm_loop" / "dsv41_loop" / "math_ops.py"
    if not math_ops_path.is_file():
        pytest.skip(f"real reference math_ops.py not found at {math_ops_path}")
    spec = importlib.util.spec_from_file_location("vllm_loop_ref_math_ops", math_ops_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_ds41_config() -> ModelConfig:
    if REAL_DS41_CONFIG.is_file():
        return ModelConfig.from_dict(json.loads(REAL_DS41_CONFIG.read_text()))
    text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "compress_ratios": [*QUALIFIED_ENCODER_SCHEDULE["compress_ratios"], 0, 0, 0],
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    return ModelConfig(text, {})


def _load_overlay_into_state(state: RuntimeOverlayState, overlay_index: int, path: Path) -> dict[str, int]:
    """Load an overlay safetensors file into slot ``overlay_index`` (0-based in ``state.meta``)."""
    tensors = load_safetensors(str(path))
    site_meta = tensors["site_meta"]
    site_scales = tensors["site_scales"]
    vectors = tensors["vectors"]
    n_vec = vectors.shape[0]
    assert n_vec <= state.pool.shape[0]
    state.meta[overlay_index].copy_(site_meta)
    state.scales[overlay_index].copy_(site_scales)
    state.pool[:n_vec].copy_(vectors)
    return {"vector_count": int(n_vec)}


def _cpu_overlay_project(
    x: torch.Tensor,
    requests: torch.Tensor,
    slot_param: torch.Tensor,
    meta: torch.Tensor,
    scales: torch.Tensor,
    pool: torch.Tensor,
    *,
    site: int,
    layer: int,
) -> torch.Tensor:
    """Exact FP32 reference matching ``b12x.norm.overlay_project``."""
    out = x.clone()
    xf = x.to(torch.float32)
    req_ids = requests.long().clamp(0, slot_param.numel() - 1)
    slot_vals = torch.where(requests >= 0, slot_param.index_select(0, req_ids), torch.zeros_like(req_ids, dtype=torch.float32))
    for row in range(x.shape[0]):
        slot_id = int(round(float(slot_vals[row].item())))
        if slot_id <= 0 or slot_id > meta.shape[0]:
            continue
        ov = slot_id - 1
        a_off, b_off, rank, c_off_p1 = (int(v) for v in meta[ov, site, layer].tolist())
        alpha = float(scales[ov, site, layer].item())
        y = xf[row]
        if c_off_p1 > 0:
            y = y * pool[c_off_p1 - 1].to(torch.float32)
        if rank > 0 and alpha != 0.0:
            a = pool[a_off : a_off + rank].to(torch.float32)  # [r, D]
            b = pool[b_off : b_off + rank].to(torch.float32)  # [r, D]
            dots = torch.matmul(a, y)  # [r]
            y = y + alpha * torch.matmul(dots, b)
        out[row] = y.to(x.dtype)
    return out


class _StubSession:
    def __init__(self):
        self.finalizers = []
        self.requests = []

    def declare(self, reqs, **kwargs):
        self.requests.extend(reqs)

    def prepare(self, reqs, **kwargs):
        self.requests.extend(reqs)

    def register_finalizer(self, fn, **kwargs):
        self.finalizers.append(fn)


# ---------------------------------------------------------------------------
# 1. Real sidecar loader & fail-closed SHA-256 verification
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not REAL_SIDECAR_DIR.is_dir(), reason="real Looped-DeepSeek-V4.1-Flash weights not staged")
@pytest.mark.parametrize("world_size,exp_groups,exp_inter", [(4, 2, 576), (8, 1, 288)])
def test_real_sidecar_load_shapes_and_byte_budget(world_size, exp_groups, exp_inter):
    shard = TensorParallelShard(0, world_size)
    sidecar = LoopSidecarWeights.load(REAL_SIDECAR_DIR, torch.device("cpu"), shard=shard)

    assert sidecar.format_name == "sushi-dsv41-loop-v1"
    assert sidecar.core_start == 24
    assert sidecar.core_end == 36
    assert sidecar.core_layers == tuple(range(24, 36))
    assert sidecar.coda_layers == (36, 37)
    assert sidecar.passes == 3
    assert sidecar.hidden_size == 5120
    assert sidecar.hc_mult == 4
    assert sidecar.entry_rank == 128
    assert sidecar.lora_rank == 16
    assert sidecar.lora_scale == pytest.approx(2.0)
    assert sidecar.delta_rms_match is False
    assert sidecar.control is False
    assert set(sidecar.entries.keys()) == {1, 2}
    assert set(sidecar.core_lora.keys()) == set(range(24, 36))
    assert set(sidecar.coda_lora.keys()) == {36, 37}
    assert len(sidecar.source_sha256) == 64

    # Entry tensor shapes & clamping.
    for slot in (1, 2):
        e = sidecar.entries[slot]
        assert e.gs.shape == (4, 5120) and e.gs.dtype == torch.float32
        assert e.gm.shape == (4, 5120) and e.gm.dtype == torch.float32
        assert e.a.shape == (10240, 128) and e.a.dtype == torch.float32
        assert e.b.shape == (128, 5120) and e.b.dtype == torch.float32
        assert e.is_zero is False
    assert sidecar.entry_for_pass(1) is sidecar.entries[1]
    assert sidecar.entry_for_pass(2) is sidecar.entries[2]
    assert sidecar.entry_for_pass(3) is sidecar.entries[2]

    # Sharded LoRA shapes across core and coda.
    for layer_lora in (*sidecar.core_lora.values(), *sidecar.coda_lora.values()):
        assert layer_lora.qkv_a[0].shape == (5120, 32)
        assert layer_lora.qkv_a[1].shape == (32, 1792)
        assert layer_lora.wq_b[0].shape == (1280, 16)
        assert layer_lora.wq_b[1].shape == (16, exp_groups * 4096)
        assert layer_lora.wo_a[0].shape == (exp_groups, 4096, 16)
        assert layer_lora.wo_a[1].shape == (exp_groups, 16, 1024)
        assert layer_lora.wo_b[0].shape == (exp_groups * 1024, 16)
        assert layer_lora.wo_b[1].shape == (16, 5120)
        assert layer_lora.w13[0].shape == (5120, 32)
        assert layer_lora.w13[1].shape == (32, 2 * exp_inter)
        assert layer_lora.w2[0].shape == (exp_inter, 16)
        assert layer_lora.w2[1].shape == (16, 5120)
        for pair in (
            layer_lora.qkv_a, layer_lora.wq_b, layer_lora.wo_a,
            layer_lora.wo_b, layer_lora.w13, layer_lora.w2,
        ):
            assert pair[0].dtype == torch.bfloat16
            assert pair[1].dtype == torch.bfloat16

    # Byte accounting matches both torch helper and pure-Python recipe estimator to the byte!
    assert sidecar.allocated_bytes == sidecar_weight_bytes(world_size)
    assert sidecar.allocated_bytes == _sidecar_weight_bytes_pure(world_size)

    # Zeroed copy has is_zero=True and zero B weights.
    z = sidecar.zeroed()
    assert all(e.is_zero for e in z.entries.values())
    for ll in (*z.core_lora.values(), *z.coda_lora.values()):
        for pair in (ll.qkv_a, ll.wq_b, ll.wo_a, ll.wo_b, ll.w13, ll.w2):
            assert torch.count_nonzero(pair[1]).item() == 0


@pytest.mark.skipif(not REAL_SIDECAR_DIR.is_dir(), reason="real Looped-DeepSeek-V4.1-Flash weights not staged")
def test_sidecar_sha256_fail_closed_on_corruption(tmp_path):
    copy_dir = tmp_path / "loop_sidecar"
    copy_dir.mkdir()
    for rel in (
        "loop.json",
        "SHA256SUMS",
        "entry.safetensors",
        "core/adapter_config.json",
        "core/adapter.safetensors",
        "coda/adapter_config.json",
        "coda/adapter.safetensors",
    ):
        dst = copy_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REAL_SIDECAR_DIR / rel, dst)

    # Corrupt 1 byte at the end of entry.safetensors -> MUST fail closed.
    entry_file = copy_dir / "entry.safetensors"
    raw = bytearray(entry_file.read_bytes())
    raw[-1] ^= 0xFF
    entry_file.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        LoopSidecarWeights.load(copy_dir, torch.device("cpu"), shard=TensorParallelShard(0, 4))


# ---------------------------------------------------------------------------
# 2. 0-ULP parity: workspace_entry_apply vs vllm_loop/dsv41_loop/math_ops.py
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not REAL_SIDECAR_DIR.is_dir(), reason="real Looped-DeepSeek-V4.1-Flash weights not staged")
@pytest.mark.parametrize("delta_rms_match", [False, True])
@pytest.mark.parametrize("pass_idx", [1, 2])
def test_workspace_entry_apply_zero_ulp_parity_with_vllm_loop(delta_rms_match, pass_idx):
    math_ops = _load_vllm_math_ops()
    ref_bundle = math_ops.load_loop_bundle(str(REAL_SIDECAR_DIR))
    flare_sidecar = LoopSidecarWeights.load(REAL_SIDECAR_DIR, torch.device("cpu"), shard=TensorParallelShard(0, 4))

    gen = torch.Generator().manual_seed(20261206 + pass_idx + int(delta_rms_match) * 100)
    anchor = torch.randn((7, 4, 5120), dtype=torch.bfloat16, generator=gen)
    s_prev = torch.randn((7, 4, 5120), dtype=torch.bfloat16, generator=gen)

    ref_ew = ref_bundle.entry_for_pass(pass_idx)
    ref_out = math_ops.entry_apply(
        anchor, s_prev, ref_ew.gs, ref_ew.gm, ref_ew.a, ref_ew.b, delta_rms_match=delta_rms_match,
    )
    flare_out = workspace_entry_apply(
        anchor, s_prev, flare_sidecar.entry_for_pass(pass_idx), delta_rms_match=delta_rms_match,
    )

    assert flare_out.dtype == torch.bfloat16
    assert torch.equal(flare_out, ref_out), (
        f"workspace_entry_apply diverged from math_ops.entry_apply: "
        f"max_abs={(flare_out.float() - ref_out.float()).abs().max().item()}"
    )

    # Zeroed entry fast path returns anchor bit-identically.
    z_out = workspace_entry_apply(
        anchor, s_prev, flare_sidecar.zeroed().entry_for_pass(pass_idx), delta_rms_match=delta_rms_match,
    )
    assert torch.equal(z_out, anchor)


# ---------------------------------------------------------------------------
# 3. 0-ULP parity: loop_cd_hidden vs vllm_loop/dsv41_loop/math_ops.py
# ---------------------------------------------------------------------------

def test_loop_cd_hidden_zero_ulp_parity_and_mixed_batch_identity():
    math_ops = _load_vllm_math_ops()
    gen = torch.Generator().manual_seed(4242)
    s_final = torch.randn((8, 4, 5120), dtype=torch.bfloat16, generator=gen)
    s_ref = torch.randn((8, 4, 5120), dtype=torch.bfloat16, generator=gen)
    requests = torch.tensor([0, 0, 1, 1, 2, 2, -1, 3], dtype=torch.int64)
    omega_per_request = torch.tensor([0.0, 0.3, 0.5, 0.0], dtype=torch.float32)

    out = loop_cd_hidden(s_final, s_ref, requests, omega_per_request)
    assert out.dtype == torch.bfloat16

    for idx in range(s_final.shape[0]):
        req = int(requests[idx].item())
        w = 0.0 if req < 0 else float(omega_per_request[req].item())
        if w == 0.0:
            assert torch.equal(out[idx], s_final[idx]), f"row {idx} (req={req}) must be bit-identical at omega=0"
        else:
            ref_row = math_ops.loop_cd(s_final[idx : idx + 1], s_ref[idx : idx + 1], w)[0]
            assert torch.equal(out[idx], ref_row), (
                f"row {idx} (omega={w}) diverged from math_ops.loop_cd: "
                f"max_abs={(out[idx].float() - ref_row.float()).abs().max().item()}"
            )


# ---------------------------------------------------------------------------
# 4. TP4 & TP8 sharding mathematical equivalence on REAL adapter tensors
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not REAL_SIDECAR_DIR.is_dir(), reason="real Looped-DeepSeek-V4.1-Flash weights not staged")
@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("part,layer_id", [("core", 24), ("coda", 36)])
def test_tp_sharding_equivalence_all_eight_targets_real_weights(world_size, part, layer_id):
    math_ops = _load_vllm_math_ops()
    ref_bundle = math_ops.load_loop_bundle(str(REAL_SIDECAR_DIR))
    raw_layer = ref_bundle.core_lora[layer_id] if part == "core" else ref_bundle.coda_lora[layer_id]
    scale = ref_bundle.lora_scale

    # Load all ranks in FP32 (machine precision check) and BF16 (serving precision check).
    shards_f32 = [
        LoopSidecarWeights.load(
            REAL_SIDECAR_DIR, torch.device("cpu"),
            shard=TensorParallelShard(r, world_size),
            lora_dtype=torch.float32,
            verify_sha256=(r == 0),
        )
        for r in range(world_size)
    ]
    shards_bf16 = [
        LoopSidecarWeights.load(
            REAL_SIDECAR_DIR, torch.device("cpu"),
            shard=TensorParallelShard(r, world_size),
            lora_dtype=torch.bfloat16,
            verify_sha256=False,
        )
        for r in range(world_size)
    ]

    gen = torch.Generator().manual_seed(9001 + world_size * 10 + layer_id)
    T = 5
    x_hidden = torch.randn((T, 5120), dtype=torch.float32, generator=gen) * 0.25
    q_low = torch.randn((T, 1280), dtype=torch.float32, generator=gen) * 0.25
    x_o_full = torch.randn((T, 8, 4096), dtype=torch.float32, generator=gen) * 0.25
    z_full = torch.randn((T, 8 * 1024), dtype=torch.float32, generator=gen) * 0.25
    inter_full = torch.randn((T, 2304), dtype=torch.float32, generator=gen) * 0.25

    # Exact unsharded FP32 references from vllm_loop math_ops.
    ref_qkv = torch.cat(
        (
            math_ops.lora_delta(x_hidden, raw_layer.wq_a[0], raw_layer.wq_a[1], scale, torch.float32),
            math_ops.lora_delta(x_hidden, raw_layer.wkv[0], raw_layer.wkv[1], scale, torch.float32),
        ),
        dim=-1,
    )
    ref_wq_b = math_ops.lora_delta(q_low, raw_layer.wq_b[0], raw_layer.wq_b[1], scale, torch.float32)
    ref_wo_a = math_ops.grouped_wo_a_lora_delta(x_o_full, raw_layer.wo_a[0], raw_layer.wo_a[1], scale, torch.float32)
    ref_wo_b = math_ops.lora_delta(z_full, raw_layer.wo_b[0], raw_layer.wo_b[1], scale, torch.float32)
    ref_w1 = math_ops.lora_delta(x_hidden, raw_layer.w1[0], raw_layer.w1[1], scale, torch.float32)
    ref_w3 = math_ops.lora_delta(x_hidden, raw_layer.w3[0], raw_layer.w3[1], scale, torch.float32)
    ref_w2 = math_ops.lora_delta(inter_full, raw_layer.w2[0], raw_layer.w2[1], scale, torch.float32)

    for shards, dtype, atol in ((shards_f32, torch.float32, 1e-4), (shards_bf16, torch.bfloat16, 2e-2)):
        ll_list = [
            (s.core_lora[layer_id] if part == "core" else s.coda_lora[layer_id])
            for s in shards
        ]
        x_h = x_hidden.to(dtype)
        q_l = q_low.to(dtype)
        x_o = x_o_full.to(dtype)
        z_f = z_full.to(dtype)
        inter_f = inter_full.to(dtype)

        # 1. qkv_a (replicated)
        qkv_r0 = lora_addmm(torch.zeros((T, 1792), dtype=dtype), x_h, *ll_list[0].qkv_a)
        assert torch.allclose(qkv_r0.float(), ref_qkv, atol=atol, rtol=1e-2)

        # 2. wq_b (column-sharded across heads)
        wq_b_parts = [
            lora_addmm(torch.zeros((T, ll.wq_b[1].shape[1]), dtype=dtype), q_l, *ll.wq_b)
            for ll in ll_list
        ]
        wq_b_full = torch.cat(wq_b_parts, dim=-1)
        assert torch.allclose(wq_b_full.float(), ref_wq_b, atol=atol, rtol=1e-2)

        # 3. wo_a (group-sharded across o_groups=8)
        g_per_rank = 8 // world_size
        wo_a_parts = [
            grouped_wo_a_lora_delta(x_o[:, r * g_per_rank : (r + 1) * g_per_rank, :], *ll.wo_a)
            for r, ll in enumerate(ll_list)
        ]
        wo_a_full = torch.cat(wo_a_parts, dim=1)
        assert torch.allclose(wo_a_full.float(), ref_wo_a, atol=atol, rtol=1e-2)

        # 4. wo_b (row-sharded partial sum -> AllReduce)
        wo_b_dim = g_per_rank * 1024
        wo_b_sum = sum(
            lora_addmm(
                torch.zeros((T, 5120), dtype=dtype),
                z_f[:, r * wo_b_dim : (r + 1) * wo_b_dim],
                *ll.wo_b,
            ).float()
            for r, ll in enumerate(ll_list)
        )
        assert torch.allclose(wo_b_sum, ref_wo_b, atol=atol, rtol=1e-2)

        # 5. w13 (column-sharded [gate, up] per rank)
        local_inter = 2304 // world_size
        w1_parts, w3_parts = [], []
        for ll in ll_list:
            gu = lora_addmm(torch.zeros((T, 2 * local_inter), dtype=dtype), x_h, *ll.w13)
            w1_parts.append(gu[:, :local_inter])
            w3_parts.append(gu[:, local_inter:])
        assert torch.allclose(torch.cat(w1_parts, dim=-1).float(), ref_w1, atol=atol, rtol=1e-2)
        assert torch.allclose(torch.cat(w3_parts, dim=-1).float(), ref_w3, atol=atol, rtol=1e-2)

        # 6. w2 (row-sharded partial sum -> AllReduce)
        w2_sum = sum(
            lora_addmm(
                torch.zeros((T, 5120), dtype=dtype),
                inter_f[:, r * local_inter : (r + 1) * local_inter],
                *ll.w2,
            ).float()
            for r, ll in enumerate(ll_list)
        )
        assert torch.allclose(w2_sum, ref_w2, atol=atol, rtol=1e-2)


# ---------------------------------------------------------------------------
# 5. WARMIND overlay × Looped algebraic composition + split_lora / MLP hooks
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not (REAL_SIDECAR_DIR.is_dir() and REAL_WARMIND_OVERLAY.is_file()),
    reason="real sidecar or WARMIND overlay not staged",
)
@pytest.mark.parametrize("world_size", [4, 8])
def test_warmind_times_looped_exact_composition_wo_and_shared_mlp(monkeypatch, world_size):
    from b12x.gemm import wo_projection
    from b12x.norm import hyperconnection, overlay_project as b12x_overlay_project
    from hyperflare_recipes.components import dense_epilogues
    from hyperflare_recipes.components.linear import UnquantizedProjection

    # Load real WARMIND overlay into CPU RuntimeOverlayState (overlay_slot=1 -> meta index 0).
    overlay_state = RuntimeOverlayState.allocate(
        max_overlays=2, num_layers=40, hidden_size=5120, request_capacity=4,
        device=torch.device("cpu"), pool_vectors=512,
    )
    meta_loaded = _load_overlay_into_state(overlay_state, 0, REAL_WARMIND_OVERLAY)
    assert meta_loaded["vector_count"] > 0

    # Pick a core layer (24..35) where WARMIND has non-zero directions on BOTH SITE_WO_B and SITE_SHARED_W2.
    chosen_layer = None
    for lid in range(24, 36):
        r_wo = int(overlay_state.meta[0, SITE_WO_B, lid, 2].item())
        r_sh = int(overlay_state.meta[0, SITE_SHARED_W2, lid, 2].item())
        if r_wo > 0 and r_sh > 0:
            chosen_layer = lid
            break
    assert chosen_layer is not None, "expected at least one core layer 24..35 with WARMIND directions"

    # Load all TP ranks of real loop sidecar.
    shards = [
        LoopSidecarWeights.load(
            REAL_SIDECAR_DIR, torch.device("cpu"),
            shard=TensorParallelShard(r, world_size),
            lora_dtype=torch.bfloat16,
            verify_sha256=False,
        )
        for r in range(world_size)
    ]

    # Mock b12x.norm.overlay_project + plan for CPU execution.
    class _FakeOverlayPlan:
        def request(self, **kwargs):
            return kwargs

    monkeypatch.setattr(b12x_overlay_project, "query_from_call", lambda *a, **kw: None)
    monkeypatch.setattr(b12x_overlay_project, "plan", lambda query, device=None: _FakeOverlayPlan())
    monkeypatch.setattr(
        b12x_overlay_project,
        "run",
        lambda x, req, slots, sm, ss, pool, *, site, layer, plan: _cpu_overlay_project(
            x, req, slots, sm, ss, pool, site=site, layer=layer
        ),
    )
    monkeypatch.setattr(dense_epilogues, "supports_fused_swiglu_down", lambda *a, **kw: False)
    monkeypatch.setattr(hyperconnection, "plan", lambda caps, invocation=None: _FakeOverlayPlan())

    # Batch of 4 tokens: req 0 = stock/looped (overlay_slot=0.0), req 1 = uncensored/uncensored-looped (overlay_slot=1.0).
    T = 4
    requests = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    overlay_state.slot.copy_(torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32))

    # --- Part A: PreparedGroupedOutputProjection(split_lora=True) + SITE_WO_B overlay ---
    gen = torch.Generator().manual_seed(777 + world_size)
    g_local = 8 // world_size
    x_tgd_full = torch.randn((T, 8, 4096), dtype=torch.bfloat16, generator=gen) * 0.1
    wo_a_base_full = torch.randn((8, 1024, 4096), dtype=torch.bfloat16, generator=gen) * 0.02
    wo_b_base_full = torch.randn((5120, 8 * 1024), dtype=torch.bfloat16, generator=gen) * 0.02

    class _FakeWoPlan:
        def request(self, **kwargs):
            return kwargs

        def scratch_specs(self):
            return (SimpleNamespace(shape=(64,), dtype=torch.uint8, device=torch.device("cpu"), nbytes=64),)

    monkeypatch.setattr(wo_projection, "plan", lambda caps, invocation=None: _FakeWoPlan())

    def _mock_run_with_lora_out(source_tgd, wo_a_delta_tgr, weights, *, out, z_out, scratch, plan):
        # source_tgd: [T, G_local, 4096], weights.wo_a_dense: [G_local, 1024, 4096], weights.wo_b_dense: [5120, G_local*1024]
        z_base = torch.einsum("tgd,gkd->tgk", source_tgd.float(), weights.wo_a_dense.float())
        z_comb = (z_base + wo_a_delta_tgr.float()).to(out.dtype).reshape(source_tgd.shape[0], -1)
        z_out.copy_(z_comb)
        y = torch.matmul(z_comb.float(), weights.wo_b_dense.float().t()).to(out.dtype)
        out.copy_(y)
        return out, z_out

    monkeypatch.setattr(wo_projection, "run_with_lora_out", _mock_run_with_lora_out, raising=False)

    rank_outputs = []
    for r in range(world_size):
        g0, g1 = r * g_local, (r + 1) * g_local
        dummy = torch.zeros((1,), dtype=torch.uint8)
        packed_stub = SimpleNamespace(values=dummy, scale_rows=None, scale_mma=dummy)
        weights_r = SimpleNamespace(
            groups=g_local, group_width=4096, rank=1024, hidden=5120,
            wo_a=packed_stub, wo_b=packed_stub,
            wo_a_dense=wo_a_base_full[g0:g1],
            wo_b_dense=wo_b_base_full[:, g0 * 1024 : g1 * 1024],
        )
        sess = _StubSession()
        out_buf = torch.zeros((T, 5120), dtype=torch.bfloat16)
        proj_r = PreparedGroupedOutputProjection(
            x_tgd_full[:, g0:g1, :], weights_r, out_buf,
            session=sess, name=f"wo.r{r}", workspace=None, inv_rope=False, split_lora=True,
        )
        proj_r.scratch = None
        ov_r = PreparedOverlayProjection(
            out_buf, requests, overlay_state, site=SITE_WO_B, layer=chosen_layer,
            session=sess, name=f"ov_wo.r{r}",
        )
        ll = shards[r].core_lora[chosen_layer]
        y_r = proj_r(
            x_tgd_full[:, g0:g1, :],
            wo_a_lora=ll.wo_a, wo_b_lora=ll.wo_b,
            overlay=ov_r, requests=requests,
        )
        rank_outputs.append(y_r.float())

    got_wo = sum(rank_outputs)

    # Exact unsharded oracle: W_warmind @ z_loop + ΔW_wo_b_loop @ z_loop (where z_loop = W_wo_a @ x + ΔW_wo_a @ x).
    math_ops = _load_vllm_math_ops()
    ref_bundle = math_ops.load_loop_bundle(str(REAL_SIDECAR_DIR))
    raw_ll = ref_bundle.core_lora[chosen_layer]
    z_loop_ref = (
        torch.einsum("tgd,gkd->tgk", x_tgd_full.float(), wo_a_base_full.float())
        + math_ops.grouped_wo_a_lora_delta(
            x_tgd_full.float(), raw_ll.wo_a[0], raw_ll.wo_a[1], ref_bundle.lora_scale, torch.float32
        )
    ).reshape(T, 8 * 1024)
    base_wo_b = torch.matmul(z_loop_ref, wo_b_base_full.float().t())
    # Apply WARMIND orthogonal projection ONLY to base_wo_b for req 1 (slot 1), then add ΔW_wo_b_loop!
    warmind_base_wo_b = _cpu_overlay_project(
        base_wo_b, requests, overlay_state.slot,
        overlay_state.meta, overlay_state.scales, overlay_state.pool,
        site=SITE_WO_B, layer=chosen_layer,
    )
    delta_wo_b = math_ops.lora_delta(z_loop_ref, raw_ll.wo_b[0], raw_ll.wo_b[1], ref_bundle.lora_scale, torch.float32)
    oracle_wo = warmind_base_wo_b + delta_wo_b

    assert torch.allclose(got_wo, oracle_wo, atol=5e-2, rtol=2e-2), (
        f"WARMIND × Looped WO composition mismatch (TP{world_size}): "
        f"max_abs={(got_wo - oracle_wo).abs().max().item()}"
    )
    # Row 0 (overlay_slot=0) matches pure Looped (no overlay subtracted).
    pure_looped_wo = base_wo_b + delta_wo_b
    assert torch.allclose(got_wo[:2], pure_looped_wo[:2], atol=5e-2, rtol=2e-2)
    # Row 2 (overlay_slot=1) differs from pure Looped by the exact WARMIND projection.
    assert (got_wo[2:] - pure_looped_wo[2:]).abs().max().item() > 1e-3

    # --- Part B: PreparedMLP(disable_fused_swiglu_down=True) + SITE_SHARED_W2 overlay ---
    local_inter = 2304 // world_size
    x_mlp = torch.randn((T, 5120), dtype=torch.bfloat16, generator=gen) * 0.1
    w1_base_full = torch.randn((2304, 5120), dtype=torch.bfloat16, generator=gen) * 0.02
    w3_base_full = torch.randn((2304, 5120), dtype=torch.bfloat16, generator=gen) * 0.02
    w2_base_full = torch.randn((5120, 2304), dtype=torch.bfloat16, generator=gen) * 0.02

    # Monkeypatch UnquantizedProjection on CPU to perform standard BF16 matmul.
    def _cpu_unquant_init(self, source, weight, output, *, session, name, bias=None):
        self.weight = weight
        self.output = output
        self.bias = bias
        self.plan = None

    def _cpu_unquant_call(self, source):
        res = torch.matmul(source.float(), self.weight.float().t())
        if self.bias is not None:
            res = res + self.bias.float()
        res_bf16 = res.to(source.dtype)
        if self.output is not None:
            self.output.copy_(res_bf16)
            return self.output
        return res_bf16

    monkeypatch.setattr(UnquantizedProjection, "__init__", _cpu_unquant_init)
    monkeypatch.setattr(UnquantizedProjection, "__call__", _cpu_unquant_call)

    mlp_rank_outputs = []
    for r in range(world_size):
        i0, i1 = r * local_inter, (r + 1) * local_inter
        w13_r = torch.cat((w1_base_full[i0:i1], w3_base_full[i0:i1]), dim=0).contiguous()
        w2_r = w2_base_full[:, i0:i1].contiguous()
        sess = _StubSession()
        gu_buf = torch.zeros((T, 2 * local_inter), dtype=torch.bfloat16)
        inter_buf = torch.zeros((T, local_inter), dtype=torch.bfloat16)
        out_buf = torch.zeros((T, 5120), dtype=torch.bfloat16)
        mlp_r = PreparedMLP(
            x_mlp, MLPWeights(w13_r, w2_r), gu_buf, inter_buf, out_buf,
            session=sess, name=f"shared.r{r}", workspace=None,
            swiglu_limit=10.0, round_silu=False, disable_fused_swiglu_down=True,
        )
        ov_sh_r = PreparedOverlayProjection(
            out_buf, requests, overlay_state, site=SITE_SHARED_W2, layer=chosen_layer,
            session=sess, name=f"ov_sh.r{r}",
        )
        ll = shards[r].core_lora[chosen_layer]
        y_r = mlp_r(x_mlp, w13_lora=ll.w13, w2_lora=ll.w2, overlay=ov_sh_r, requests=requests)
        mlp_rank_outputs.append(y_r.float())

    got_mlp = sum(mlp_rank_outputs)

    # Unsharded oracle for shared_experts.
    gate_ref = (
        torch.matmul(x_mlp.float(), w1_base_full.float().t())
        + math_ops.lora_delta(x_mlp.float(), raw_ll.w1[0], raw_ll.w1[1], ref_bundle.lora_scale, torch.float32)
    ).clamp(max=10.0)
    up_ref = (
        torch.matmul(x_mlp.float(), w3_base_full.float().t())
        + math_ops.lora_delta(x_mlp.float(), raw_ll.w3[0], raw_ll.w3[1], ref_bundle.lora_scale, torch.float32)
    ).clamp(-10.0, 10.0)
    act_ref = (gate_ref * torch.sigmoid(gate_ref)) * up_ref
    base_w2 = torch.matmul(act_ref, w2_base_full.float().t())
    warmind_w2 = _cpu_overlay_project(
        base_w2, requests, overlay_state.slot,
        overlay_state.meta, overlay_state.scales, overlay_state.pool,
        site=SITE_SHARED_W2, layer=chosen_layer,
    )
    delta_w2 = math_ops.lora_delta(act_ref, raw_ll.w2[0], raw_ll.w2[1], ref_bundle.lora_scale, torch.float32)
    oracle_mlp = warmind_w2 + delta_w2

    assert torch.allclose(got_mlp, oracle_mlp, atol=5e-2, rtol=2e-2), (
        f"WARMIND × Looped Shared-MLP composition mismatch (TP{world_size}): "
        f"max_abs={(got_mlp - oracle_mlp).abs().max().item()}"
    )
    pure_looped_mlp = base_w2 + delta_w2
    assert torch.allclose(got_mlp[:2], pure_looped_mlp[:2], atol=5e-2, rtol=2e-2)
    assert (got_mlp[2:] - pure_looped_mlp[2:]).abs().max().item() > 1e-3


def test_prepared_mlp_rejects_lora_when_fused_swiglu_down_active():
    mlp = object.__new__(PreparedMLP)
    mlp.fused_swiglu_down = object()
    mlp._functional_layout = None
    dummy_pair = (torch.zeros((4, 2), dtype=torch.bfloat16), torch.zeros((2, 4), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="disable_fused_swiglu_down=True"):
        mlp(torch.zeros((2, 4), dtype=torch.bfloat16), w13_lora=dummy_pair)


def test_real_b12x_wo_projection_split_lora_plan_contract():
    from b12x.gemm import wo_projection

    assert hasattr(wo_projection, "run_with_lora_out")
    for world_size, groups in ((4, 2), (8, 1)):
        caps = wo_projection.Caps(
            device=torch.device("cpu"),
            max_tokens=16,
            groups=groups,
            group_width=4096,
            rank=1024,
            hidden=5120,
        )
        plan = wo_projection.plan(caps, invocation={"split_lora": True})
        assert plan.query.split_lora is True
        assert plan.query.groups == groups
        assert plan.query.rank == 1024


# ---------------------------------------------------------------------------
# 6. Pool, continuation layout, and Selene WINDOW_FP4 KV codec
# ---------------------------------------------------------------------------

def test_continuation_pool_looped_layout_and_selene_window_fp4_codec():
    cfg = _load_ds41_config()

    stock_layout = continuation_layout(cfg, dspark=True)
    t1_layout = continuation_layout(cfg, dspark=True, loop_max_depth=1)
    assert t1_layout.row_bytes == stock_layout.row_bytes
    assert [(r.name, r.offset, r.nbytes) for r in t1_layout.regions] == [
        (r.name, r.offset, r.nbytes) for r in stock_layout.regions
    ]

    t3_layout = continuation_layout(cfg, dspark=True, loop_max_depth=3)
    expected_delta = 2 * 12 * 128 * SWA_RECORD_BYTES  # 1,622,016 bytes
    assert expected_delta == 1_622_016
    assert t3_layout.row_bytes - stock_layout.row_bytes == expected_delta
    # Zero extra global KV page bytes!
    assert page_bytes(cfg) == 113_920

    pool = ContinuationPool.allocate(
        cfg, slots=4, pages=8, device=torch.device("cpu"), dspark=True, loop_max_depth=3,
    )
    assert len(pool.all_window_names()) == 40 + 24
    assert len(pool.all_window_names(loop_depth=1)) == 40
    assert len(pool.all_window_names(loop_depth=2)) == 52
    assert window_region_name(24, pass_idx=0) == "layer24.window"
    assert window_region_name(24, pass_idx=1) == "layer24.p1.window"
    assert window_region_name(35, pass_idx=2) == "layer35.p2.window"
    assert window_region_name(0, draft=True) == "draft0.window"

    # Verify per-pass window views are disjoint regions in backing storage.
    offsets = {
        pool.layout.region(window_region_name(24, pass_idx=p)).offset
        for p in (0, 1, 2)
    }
    assert len(offsets) == 3
    w0 = pool.window(24, pass_idx=0)
    w1 = pool.window_view(24, 1)
    w2 = pool.window_view(24, 2)
    w0.fill_(11)
    w1.fill_(22)
    w2.fill_(33)
    assert int(w0[0, 0].item()) == 11
    assert int(w1[0, 0].item()) == 22
    assert int(w2[0, 0].item()) == 33

    # Verify Selene WINDOW_FP4 KV codec matches extra pass windows automatically.
    assert checkpoint_encoding("layer24.p1.window", torch.uint8, (128 * SWA_RECORD_BYTES,)) == c.CodecEncoding.WINDOW_FP4
    assert checkpoint_encoding("layer35.p2.window", torch.uint8, (128 * SWA_RECORD_BYTES,)) == c.CodecEncoding.WINDOW_FP4


# ---------------------------------------------------------------------------
# 7. Synthetic end-to-end PreparedDecoder loop & zeroed-adapter identity test
# ---------------------------------------------------------------------------

def _make_synthetic_decoder(sidecar, *, loop_depth, loop_cd_omega=None, loop_cd_ref="prev", verify=False):
    """Build a CPU PreparedDecoder instance with deterministic mock layers."""
    decoder = object.__new__(PreparedDecoder)
    decoder.encoder_only = False
    decoder.mode = "verify" if verify else "decode"
    decoder.vision = None
    decoder._offload_runtime = None
    decoder.compact_head = False
    decoder.compact_logits = False
    decoder.scoring = None
    decoder.dfly2_indices = False
    decoder.index_capture_layers = ()
    decoder.aux_layers = (37, 38, 39)
    decoder.auxiliary_shape = (4, 3 * 5120)
    decoder.auxiliary_dtype = torch.bfloat16
    decoder.engram_consumers = {}
    decoder.engram_overlaps = {}
    decoder.ffn_engram_overlaps = {}
    decoder.engram_projects = {}
    decoder.row_shard_dma = False
    decoder.row_shard_roce = False
    decoder.row_shard_attention = False
    decoder.row_shard_roce_attn = False
    decoder.loop_sidecar = sidecar
    decoder.loop_depth = loop_depth
    decoder.loop_cd_omega = loop_cd_omega if loop_depth > 1 else None
    decoder.loop_cd_ref = "first" if loop_cd_ref in ("p0", "first") else loop_cd_ref

    total_windows = 40 + (loop_depth - 1) * 12
    decoder.staging_shape = (total_windows, 2, 16) if verify else None

    decoder.table_requests = lambda m: None
    decoder.table_requests.commit = lambda *a, **kw: None
    decoder.weights = SimpleNamespace(
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones((5120,), dtype=torch.bfloat16),
        config=SimpleNamespace(decoder_start=20, text={"rms_norm_eps": 1e-6}),
    )

    def _embed(token_ids, num_rows):
        # Deterministic BF16 embedding from token_ids.
        gen = torch.Generator().manual_seed(12345)
        table = torch.randn((16, 5120), dtype=torch.bfloat16, generator=gen) * 0.2
        return table[token_ids.long()]

    decoder.embedding = _embed
    decoder.window_metadata = lambda m: SimpleNamespace(window_slots=None)
    decoder.head = lambda hidden, row_indices=None: hidden[:, :16].float()

    trace = []

    class _MockLayer:
        boundary = None
        has_image_mask = False
        row_shard_roce = False

        def __init__(self, idx, pass_idx, lora):
            self.idx = idx
            self.pass_idx = pass_idx
            self.lora = lora

        def __call__(self, incoming, pre_mix, metadata, indices, selection, *, window_cache=None, **kw):
            (res,) = incoming
            trace.append((self.idx, self.pass_idx, self.lora is not None, window_cache is not None))
            # Deterministic base transformation (identical across passes for same layer).
            scale = 1.0 + 0.001 * ((self.idx % 7) + 1)
            out = (res.float() * scale).to(torch.bfloat16)
            # If LoRA is present, add deterministic contribution proportional to LoRA-B norm (0 when zeroed!).
            if self.lora is not None and self.lora.w2 is not None:
                # Sum of w2 B weights is 0 when zeroed, non-zero for real adapter.
                b_signal = self.lora.w2[1].float().mean()
                out = (out.float() + b_signal * 0.5).to(torch.bfloat16)
            # Mark staging slot if verify mode.
            if window_cache is not None:
                window_cache.fill_((self.idx + 40 * self.pass_idx) % 251)
            next_mix = pre_mix.clone()
            return (out,), next_mix, (window_cache, None), selection

    decoder.layers = [
        _MockLayer(
            i,
            0,
            sidecar.coda_lora.get(i) if (loop_depth > 1 and sidecar is not None and i >= sidecar.core_end) else None,
        )
        for i in range(40)
    ]
    decoder.loop_pass_layers = {}
    if loop_depth > 1:
        for p in range(1, loop_depth):
            decoder.loop_pass_layers[p] = [
                _MockLayer(i, p, sidecar.core_lora.get(i)) for i in range(sidecar.core_start, sidecar.core_end)
            ]
    return decoder, trace


@pytest.mark.skipif(not REAL_SIDECAR_DIR.is_dir(), reason="real Looped-DeepSeek-V4.1-Flash weights not staged")
def test_synthetic_decoder_loop_execution_aux_taps_staging_and_zero_identity():
    sidecar = LoopSidecarWeights.load(REAL_SIDECAR_DIR, torch.device("cpu"), shard=TensorParallelShard(0, 4))
    zero_sidecar = sidecar.zeroed()

    metadata = SimpleNamespace(
        token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        sample_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        requests=torch.tensor([0, 0, 1, 1], dtype=torch.int64),
        live_counts=torch.tensor([4, 2], dtype=torch.int32),
        lengths=torch.tensor([2, 2], dtype=torch.int32),
        positions=torch.tensor([0, 1, 0, 1], dtype=torch.int64),
    )

    # 1. Stock T=1
    dec_t1, trace_t1 = _make_synthetic_decoder(None, loop_depth=1, verify=True)
    h1, l1, aux1, (st1, rec1, _) = dec_t1(metadata)
    assert len(trace_t1) == 40
    assert all(p == 0 and not has_lora for _, p, has_lora, _ in trace_t1)
    assert st1.shape[0] == 40 and len(rec1) == 40
    assert aux1.shape == (4, 3 * 5120)

    # 2. Zeroed T=2 and T=3 with omega=0.0 MUST be BIT-IDENTICAL to T=1!
    for depth in (2, 3):
        dec_z, trace_z = _make_synthetic_decoder(
            zero_sidecar, loop_depth=depth, loop_cd_omega=torch.zeros(4), verify=True,
        )
        hz, lz, auxz, (stz, recz, _) = dec_z(metadata)
        assert len(trace_z) == 40 + (depth - 1) * 12
        assert stz.shape[0] == 40 + (depth - 1) * 12
        assert len(recz) == 40  # pass-0 records for commit_pending
        assert torch.equal(hz, h1), f"zeroed T={depth} hidden must be bit-identical to T=1"
        assert torch.equal(lz, l1), f"zeroed T={depth} logits must be bit-identical to T=1"
        assert torch.equal(auxz, aux1), f"zeroed T={depth} DSpark aux taps must be bit-identical to T=1"

    # 3. Real T=3 with mixed LoopCD omega=[0.0, 0.3]
    omega_buf = torch.tensor([0.0, 0.3, 0.0, 0.0], dtype=torch.float32)
    dec_t3_no_cd, trace_t3_no_cd = _make_synthetic_decoder(sidecar, loop_depth=3, loop_cd_omega=None, verify=True)
    dec_t3_cd, trace_t3_cd = _make_synthetic_decoder(sidecar, loop_depth=3, loop_cd_omega=omega_buf, verify=True)

    h3_no_cd, l3_no_cd, _, (st3, _, _) = dec_t3_no_cd(metadata)
    h3_cd, l3_cd, aux3_cd, _ = dec_t3_cd(metadata)

    # Verify exact execution order: prelude 0..23 (p=0, no lora), core p=0 (24..35, no lora),
    # core p=1 (24..35, lora), core p=2 (24..35, lora), coda 36..37 (lora), coda 38..39 (no lora).
    assert len(trace_t3_cd) == 64
    assert [t[0] for t in trace_t3_cd[:24]] == list(range(24))
    assert all(t[1] == 0 and not t[2] for t in trace_t3_cd[:36])
    assert [(t[0], t[1], t[2]) for t in trace_t3_cd[36:48]] == [(i, 1, True) for i in range(24, 36)]
    assert [(t[0], t[1], t[2]) for t in trace_t3_cd[48:60]] == [(i, 2, True) for i in range(24, 36)]
    assert [(t[0], t[1], t[2]) for t in trace_t3_cd[60:64]] == [
        (36, 0, True), (37, 0, True), (38, 0, False), (39, 0, False),
    ]
    # Verify all 64 staging slots were populated uniquely.
    assert st3.shape[0] == 64
    assert int(st3[24, 0, 0].item()) == 24
    assert int(st3[40, 0, 0].item()) == (24 + 40) % 251
    assert int(st3[52, 0, 0].item()) == (24 + 80) % 251

    # Real T=3 diverges from T=1.
    assert not torch.equal(h3_no_cd, h1)
    # Mixed batch LoopCD: req 0 (omega=0.0) is bit-identical to no-LoopCD; req 1 (omega=0.3) differs!
    assert torch.equal(h3_cd[:2], h3_no_cd[:2])
    assert torch.equal(l3_cd[:2], l3_no_cd[:2])
    assert not torch.equal(h3_cd[2:], h3_no_cd[2:])
    assert aux3_cd.shape == (4, 3 * 5120)


# ---------------------------------------------------------------------------
# 8. Recipe parameters, build_loop_model_variants, Vision ON, and contract
# ---------------------------------------------------------------------------

def test_loop_model_variants_and_overlay_cartesian_expansion():
    # Default compact mode: depths=(1, 3) -> 2 base variants (4 with WARMIND overlay).
    compact = build_loop_model_variants(
        "DeepSeek-V4.1-Flash",
        loop_depths=(1, 3),
        loop_cd=True,
        loop_cd_omega=0.3,
        expose_all_loop_variants=False,
        base_decode_weight_bytes=75_000_000_000,
        lora_decode_weight_bytes=38_000_000,
    )
    assert [v["model_name"] for v in compact] == [
        "DeepSeek-V4.1-Flash",
        "DeepSeek-V4.1-Flash-Looped",
    ]
    assert compact[0]["graph_variant"] == ""
    assert compact[0].get("default_core_parameters", {}) == {}
    assert compact[1]["graph_variant"] == "loop_t3"
    assert compact[1]["default_core_parameters"][LOOP_CD_OMEGA_PARAM] == pytest.approx(0.3)
    assert compact[1]["decode_weight_bytes"] > compact[0]["decode_weight_bytes"]

    # Simulate Helios ModelCatalog Cartesian expansion with one WARMIND overlay.
    base_name = "DeepSeek-V4.1-Flash"
    overlay_name = "DeepSeek-V4.1-Flash-Uncensored"
    served_models = [v["model_name"] for v in compact]
    for v in compact:
        suffix = v["model_name"].removeprefix(base_name)
        served_models.append(f"{overlay_name}{suffix}")
    assert served_models == [
        "DeepSeek-V4.1-Flash",
        "DeepSeek-V4.1-Flash-Looped",
        "DeepSeek-V4.1-Flash-Uncensored",
        "DeepSeek-V4.1-Flash-Uncensored-Looped",
    ]

    # Full mode (--expose-all-loop-variants with 1,2,3): 6 strictly unique names.
    full = build_loop_model_variants(
        base_name,
        loop_depths=(1, 2, 3),
        loop_cd=True,
        loop_cd_omega=0.3,
        expose_all_loop_variants=True,
    )
    names = [v["model_name"] for v in full]
    assert names == [
        "DeepSeek-V4.1-Flash",
        "DeepSeek-V4.1-Flash-Looped",
        "DeepSeek-V4.1-Flash-Looped-T2",
        "DeepSeek-V4.1-Flash-Looped-T2-CD",
        "DeepSeek-V4.1-Flash-Looped-T3",
        "DeepSeek-V4.1-Flash-Looped-T3-CD",
    ]
    assert len(set(names)) == len(names)
    by_name = {v["model_name"]: v for v in full}
    assert by_name["DeepSeek-V4.1-Flash-Looped-T2"]["graph_variant"] == "loop_t2"
    assert by_name["DeepSeek-V4.1-Flash-Looped-T2"]["default_core_parameters"][LOOP_CD_OMEGA_PARAM] == pytest.approx(0.0)
    assert by_name["DeepSeek-V4.1-Flash-Looped-T2-CD"]["default_core_parameters"][LOOP_CD_OMEGA_PARAM] == pytest.approx(0.3)
    assert by_name["DeepSeek-V4.1-Flash-Looped-T3"]["graph_variant"] == "loop_t3"
    assert by_name["DeepSeek-V4.1-Flash-Looped-T3"]["default_core_parameters"][LOOP_CD_OMEGA_PARAM] == pytest.approx(0.0)
    assert by_name["DeepSeek-V4.1-Flash-Looped-T3-CD"]["default_core_parameters"][LOOP_CD_OMEGA_PARAM] == pytest.approx(0.3)


def test_recipe_loop_parameters_validation_and_cost_adjustments():
    sm120_gpus = tuple(SimpleNamespace(capability=(12, 0)) for _ in range(4))
    sm89_gpus = tuple(SimpleNamespace(capability=(8, 9)) for _ in range(8))
    sm103_gpus = (SimpleNamespace(capability=(10, 3)),)

    ckpt = RECIPE.checkpoints[0]
    # Flags without --loop-sidecar fail cleanly.
    bad_no_sidecar = DeepSeek41Parameters(loop=LoopParameters(depths="1,2"))
    ctx4 = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=4, gpus=sm120_gpus, root=bad_no_sidecar)
    with pytest.raises(UsageError, match="require --loop-sidecar"):
        bad_no_sidecar.validate(ctx4)

    # Valid on BOTH SM120 TP4 and SM89 TP8, with Vision ALWAYS ON and max_overlays=4.
    params = replace(
        RECIPE.parameters,
        max_overlays=4,
        loop=LoopParameters(sidecar=str(REAL_SIDECAR_DIR), depths="1,3", loop_cd=True, loop_cd_omega=0.3),
    )
    assert params.vision is not None and params.vision.image_concurrency != 0
    for ws, gpus in ((4, sm120_gpus), (8, sm89_gpus)):
        ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=ws, gpus=gpus, root=params)
        params.validate(ctx)
        base_costs = RankCosts(3_043_840, 113_920, 4 << 30)
        adj = params.loop.adjust_rank_costs(base_costs, ctx)
        assert adj.state_row_bytes == base_costs.state_row_bytes + 2 * 12 * 128 * 528
        assert adj.page_bytes == base_costs.page_bytes  # 0 extra global KV pages!
        assert adj.graph_bytes == base_costs.graph_bytes + (512 << 20)
        assert params.loop.adjust_weights_bytes(0, ctx) == sidecar_weight_bytes(ws)

    # Rejected on SM103.
    ctx103 = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=1, gpus=sm103_gpus, root=params)
    with pytest.raises(UsageError, match="SM103"):
        params.validate(ctx103)

    # Depth parsing rejects invalid / non-1 / duplicate depths.
    assert parse_loop_depths("3,1,2") == (1, 2, 3)
    assert graph_variant_for_depth(1) == ""
    assert graph_variant_for_depth(3) == "loop_t3"
    with pytest.raises(ValueError):
        parse_loop_depths("1,1")
    with pytest.raises(UsageError, match="must include 1"):
        p_no_base = DeepSeek41Parameters(loop=LoopParameters(sidecar="/tmp/x", depths="2,3"))
        p_no_base.validate(ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=4, gpus=sm120_gpus, root=p_no_base))


def test_contract_prepare_combines_overlay_slot_and_loop_cd_omega_with_vision_on():
    cfg = _load_ds41_config()
    pool = ContinuationPool.allocate(cfg, slots=4, pages=8, device=torch.device("cpu"), dspark=True, loop_max_depth=3)
    overlay_state = RuntimeOverlayState.allocate(
        max_overlays=4, num_layers=40, hidden_size=5120, request_capacity=4, device=torch.device("cpu"),
    )
    loop_cd_omega_buf = torch.zeros(4, dtype=torch.float32)

    buffers = {
        **overlay_state.buffers(),
        LOOP_CD_OMEGA_PARAM: loop_cd_omega_buf,
        "state_pool": pool.backing,
        "page_tables": torch.zeros((4, 8), dtype=torch.int32),
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "token_ids": torch.zeros((64,), dtype=torch.int64),
        "positions": torch.zeros((64,), dtype=torch.int64),
        "query_lengths": torch.zeros((4,), dtype=torch.int32),
        "request_state_rows": torch.zeros((4,), dtype=torch.int32),
        "row_slot_ids": torch.zeros((4,), dtype=torch.int32),
        "row_generations": torch.zeros((4,), dtype=torch.int64),
        "live_rows": torch.zeros((1,), dtype=torch.int32),
        "sampling_grammar_mask": torch.zeros((4,), dtype=torch.uint8),
        "vision_patches": torch.zeros((576, 3, 14, 14), dtype=torch.bfloat16),
        "vision_grid": torch.zeros((1, 2), dtype=torch.int32),
        "vision_feature_slot": torch.zeros((1,), dtype=torch.int32),
        "vision_token_indices": torch.zeros((64,), dtype=torch.int32),
    }
    base_inputs = ("token_ids", "positions", "query_lengths", "request_state_rows", "sampling_grammar_mask", OVERLAY_SLOT_PARAMETER)
    loop_inputs = (*base_inputs, LOOP_CD_OMEGA_PARAM)
    signatures = {
        "prefill64": GraphSignature("prefill", 1, 64, (*base_inputs, "vision_token_indices", "vision_feature_slot"), speculation_enabled=False, variant=""),
        "decode4": GraphSignature("decode", 4, 1, base_inputs, speculation_enabled=False, variant=""),
        "loop_t3-prefill64": GraphSignature("prefill", 1, 64, (*loop_inputs, "vision_token_indices", "vision_feature_slot"), speculation_enabled=False, variant="loop_t3"),
        "loop_t3-decode4": GraphSignature("decode", 4, 1, loop_inputs, speculation_enabled=False, variant="loop_t3"),
        "resume4": GraphSignature("resume", 4, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "sampling_grammar_mask", OVERLAY_SLOT_PARAMETER), speculation_enabled=False, variant=""),
        "vision576": GraphSignature("vision", 1, 576, ("vision_patches", "vision_grid", "vision_feature_slot"), variant=""),
    }

    contract = prepare_contract(
        signatures,
        buffers,
        pool,
        image_slots=4,
        page_tokens=PAGE_TOKENS,
        draft_lag=0,
        overlay_state=overlay_state,
        core_parameters=(c.core_parameter(LOOP_CD_OMEGA_PARAM, 0.0, minimum=0.0, maximum=LOOP_CD_MAX_OMEGA),),
    )

    # Vision ALWAYS ON.
    assert contract["vision"]["features_per_request"] == 4096
    assert contract["input_vocabulary"] == 129284

    # Core parameters declare both overlay_slot and loop_cd_omega.
    param_names = [p["name"] for p in contract["core_parameters"]]
    assert param_names == [OVERLAY_SLOT_PARAMETER, LOOP_CD_OMEGA_PARAM]

    # Check per-graph input bindings (Helios PreparedContract::validate rule!).
    graphs = {g["graph"]: g for g in contract["graphs"]}
    def _input_buffers(gname):
        return {inp["buffer"] for inp in graphs[gname]["inputs"]}

    # Stock T=1 graphs bind overlay_slot and OMIT loop_cd_omega.
    assert OVERLAY_SLOT_PARAMETER in _input_buffers("prefill64")
    assert LOOP_CD_OMEGA_PARAM not in _input_buffers("prefill64")
    assert OVERLAY_SLOT_PARAMETER in _input_buffers("decode4")
    assert LOOP_CD_OMEGA_PARAM not in _input_buffers("decode4")
    assert graphs["decode4"].get("variant", "") == ""

    # Looped T=3 graphs bind BOTH overlay_slot and loop_cd_omega.
    assert OVERLAY_SLOT_PARAMETER in _input_buffers("loop_t3-prefill64")
    assert LOOP_CD_OMEGA_PARAM in _input_buffers("loop_t3-prefill64")
    assert OVERLAY_SLOT_PARAMETER in _input_buffers("loop_t3-decode4")
    assert LOOP_CD_OMEGA_PARAM in _input_buffers("loop_t3-decode4")
    assert graphs["loop_t3-decode4"]["variant"] == "loop_t3"

    # Resume binds overlay_slot and OMITS loop_cd_omega.
    assert OVERLAY_SLOT_PARAMETER in _input_buffers("resume4")
    assert LOOP_CD_OMEGA_PARAM not in _input_buffers("resume4")


# ---------------------------------------------------------------------------
# 9. Wave 1 Carbon High adjudication fixes: D-04, D-05, D-07, D-08
# ---------------------------------------------------------------------------

def _write_synthetic_sushi_sidecar(root: Path, *, control: bool = False, include_rem: bool = False) -> Path:
    from safetensors.torch import save_file as save_safetensors

    root.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": "sushi-dsv41-loop-v1",
        "core": [24, 36],
        "coda": [],
        "passes": 3,
        "hidden": 5120,
        "hc_mult": 4,
        "entry_rank": 128,
        "lora_rank": 16,
        "lora_scale": 2.0,
        "delta_rms_match": False,
        "control": control,
    }
    (root / "loop.json").write_text(json.dumps(meta))
    entry_tensors: dict[str, torch.Tensor] = {}
    for q in (1, 2):
        entry_tensors[f"entry.p{q}.gs"] = torch.zeros((4, 5120), dtype=torch.float32)
        entry_tensors[f"entry.p{q}.gm"] = torch.zeros((4, 5120), dtype=torch.float32)
        entry_tensors[f"entry.p{q}.a"] = torch.zeros((10240, 128), dtype=torch.float32)
        entry_tensors[f"entry.p{q}.b"] = torch.zeros((128, 5120), dtype=torch.float32)
        if include_rem and q == 1:
            entry_tensors[f"entry.p{q}.rem"] = torch.zeros((4, 5120), dtype=torch.float32)
    save_safetensors(entry_tensors, str(root / "entry.safetensors"))
    return root


def _write_synthetic_trainer_sidecar(root: Path, *, control: bool = False, include_rem: bool = False) -> Path:
    from safetensors.torch import save_file as save_safetensors

    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "spec": {
            "lora_mode": "stem",
            "core_start": 24,
            "core_end": 36,
            "passes": 3,
            "lora_rank": 16,
            "delta_rms_match": False,
        },
        "training": {"cfg": {"scale": 2.0, "control": control}},
    }
    (root / "loop_config.json").write_text(json.dumps(cfg))
    tensors: dict[str, torch.Tensor] = {}
    for q in (1, 2):
        tensors[f"loop.entry.p{q}.gs"] = torch.zeros((4, 5120), dtype=torch.float32)
        tensors[f"loop.entry.p{q}.gm"] = torch.zeros((4, 5120), dtype=torch.float32)
        tensors[f"loop.entry.p{q}.a"] = torch.zeros((10240, 128), dtype=torch.float32)
        tensors[f"loop.entry.p{q}.b"] = torch.zeros((128, 5120), dtype=torch.float32)
        if include_rem and q == 2:
            tensors[f"loop.entry.p{q}.rem"] = torch.zeros((4, 5120), dtype=torch.float32)
    save_safetensors(tensors, str(root / "loop.safetensors"))
    return root


def test_d04_fail_closed_control_rem_and_dfly2(tmp_path):
    from ignition.parameters import SpeculationParameters

    shard = TensorParallelShard(0, 4)

    # Sushi export: control=True fails closed.
    ctrl_dir = _write_synthetic_sushi_sidecar(tmp_path / "sushi_ctrl", control=True)
    with pytest.raises(ValueError, match="control=True is not supported yet"):
        LoopSidecarWeights.load(ctrl_dir, torch.device("cpu"), shard=shard, verify_sha256=False)

    # Sushi export: entry.p*.rem fails closed.
    rem_dir = _write_synthetic_sushi_sidecar(tmp_path / "sushi_rem", include_rem=True)
    with pytest.raises(ValueError, match="horizon rem gates.*not supported yet"):
        LoopSidecarWeights.load(rem_dir, torch.device("cpu"), shard=shard, verify_sha256=False)

    # Trainer export: control=True and loop.entry.p*.rem also fail closed.
    tr_ctrl = _write_synthetic_trainer_sidecar(tmp_path / "trainer_ctrl", control=True)
    with pytest.raises(ValueError, match="control=True is not supported yet"):
        LoopSidecarWeights.load(tr_ctrl, torch.device("cpu"), shard=shard, verify_sha256=False)

    tr_rem = _write_synthetic_trainer_sidecar(tmp_path / "trainer_rem", include_rem=True)
    with pytest.raises(ValueError, match="horizon rem gates.*not supported yet"):
        LoopSidecarWeights.load(tr_rem, torch.device("cpu"), shard=shard, verify_sha256=False)

    # Valid synthetic sushi sidecar (control=False, no rem) still loads cleanly.
    ok_dir = _write_synthetic_sushi_sidecar(tmp_path / "sushi_ok")
    loaded = LoopSidecarWeights.load(ok_dir, torch.device("cpu"), shard=shard, verify_sha256=False)
    assert loaded.control is False

    # --speculative-method dfly2 + --loop-sidecar fails closed in BOTH PreparationConfig and recipe validation.
    dfly_spec = SpeculationParameters(
        draft_tokens=5,
        max_draft_tokens=5,
        method="dfly2",
        token_capacity=128,
        packed_verification=True,
        draft_prefix_selection="gpu",
        graph_budget=64,
    )
    dfly_params = replace(
        RECIPE.parameters,
        speculation=dfly_spec,
        vocabulary_parallel_sampling=True,
        loop=LoopParameters(sidecar=str(ok_dir), depths="1,3"),
    )
    with pytest.raises(ValueError, match="requires DSpark or plain serving.*dfly2"):
        PreparationConfig(parameters=dfly_params, devices=(0, 1, 2, 3), draft_checkpoint="/tmp/dfly2")

    sm120_gpus = tuple(SimpleNamespace(capability=(12, 0)) for _ in range(4))
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=4, gpus=sm120_gpus, root=dfly_params)
    with pytest.raises(UsageError, match="requires DSpark or plain serving.*dfly2"):
        dfly_params.validate(ctx)


@pytest.mark.skipif(not REAL_SIDECAR_DIR.is_dir(), reason="real Looped-DeepSeek-V4.1-Flash weights not staged")
def test_d05_decode_weight_bytes_tp_invariant_and_accurate():
    cfg = _load_ds41_config()
    sidecar_tp4 = LoopSidecarWeights.load(REAL_SIDECAR_DIR, torch.device("cpu"), shard=TensorParallelShard(0, 4))
    sidecar_tp8 = LoopSidecarWeights.load(
        REAL_SIDECAR_DIR, torch.device("cpu"), shard=TensorParallelShard(0, 8), verify_sha256=False
    )

    # Per-rank allocated bytes differ across TP4 vs TP8, while active_decode_bytes & coda_decode_bytes are strictly TP-invariant.
    assert sidecar_tp4.allocated_bytes != sidecar_tp8.allocated_bytes
    assert sidecar_tp4.active_decode_bytes() == sidecar_tp8.active_decode_bytes()
    assert sidecar_tp4.coda_decode_bytes() == sidecar_tp8.coda_decode_bytes()
    assert sidecar_tp4.zeroed().active_decode_bytes() == sidecar_tp4.active_decode_bytes()
    # Unsharded BF16 core LoRA (44.91 MiB) + 1 FP32 entry (7.66 MiB) = 52.56 MiB per extra pass.
    assert (27 << 20) <= sidecar_tp4.active_decode_bytes() <= (56 << 20)
    assert sidecar_tp4.active_decode_bytes() == 55_115_776
    assert sidecar_tp4.coda_decode_bytes() == 7_847_936

    # Cluster-wide C1 active decode weight bytes for DS4.1-Flash-1017 (6/384 active MXFP4 experts + dense MXFP8 + BF16 head).
    gib = 1 << 30
    plain_base, core_12 = deepseek41_decode_weight_bytes(
        cfg, core_layers=sidecar_tp4.core_layers, dspark=False
    )
    dspark_base, core_12_dspark = deepseek41_decode_weight_bytes(
        cfg, core_layers=sidecar_tp4.core_layers, dspark=True
    )
    assert core_12 == core_12_dspark
    assert 11.5 * gib <= plain_base <= 13.0 * gib
    assert 13.5 * gib <= dspark_base <= 15.0 * gib
    assert 3.0 * gib <= core_12 <= 3.5 * gib
    assert dspark_base > plain_base

    variants_tp4 = build_loop_model_variants(
        RECIPE.served_model_name,
        loop_depths=(1, 2, 3),
        loop_cd=True,
        loop_cd_omega=0.3,
        expose_all_loop_variants=True,
        base_decode_weight_bytes=dspark_base,
        core_pass_decode_weight_bytes=core_12,
        lora_decode_weight_bytes=sidecar_tp4.active_decode_bytes(),
        coda_lora_decode_weight_bytes=sidecar_tp4.coda_decode_bytes(),
    )
    variants_tp8 = build_loop_model_variants(
        RECIPE.served_model_name,
        loop_depths=(1, 2, 3),
        loop_cd=True,
        loop_cd_omega=0.3,
        expose_all_loop_variants=True,
        base_decode_weight_bytes=dspark_base,
        core_pass_decode_weight_bytes=core_12,
        lora_decode_weight_bytes=sidecar_tp8.active_decode_bytes(),
        coda_lora_decode_weight_bytes=sidecar_tp8.coda_decode_bytes(),
    )
    # Strictly invariant across TP4 vs TP8!
    assert variants_tp4 == variants_tp8
    by_name = {v["model_name"]: v["decode_weight_bytes"] for v in variants_tp4}
    assert by_name["DeepSeek-V4.1-Flash"] == dspark_base
    assert by_name["DeepSeek-V4.1-Flash-Looped-T2"] == (
        dspark_base + core_12 + sidecar_tp4.active_decode_bytes() + sidecar_tp4.coda_decode_bytes()
    )
    assert by_name["DeepSeek-V4.1-Flash-Looped-T3"] == (
        dspark_base + 2 * (core_12 + sidecar_tp4.active_decode_bytes()) + sidecar_tp4.coda_decode_bytes()
    )
    assert by_name["DeepSeek-V4.1-Flash-Looped"] == by_name["DeepSeek-V4.1-Flash-Looped-T3"]
    assert 20.0 * gib <= by_name["DeepSeek-V4.1-Flash-Looped-T3"] <= 22.0 * gib


def test_d07_plan_state_row_sizing_and_dedup_encoder_only_prefills():
    from ignition import planning

    cfg = _load_ds41_config()
    ckpt = RECIPE.checkpoints[0]
    gpus_sm89 = tuple(
        planning.Gpu(i, "RTX 4090 D", f"GPU-{i}", 46068 << 20, 46068 << 20, (8, 9))
        for i in range(8)
    )
    gpus_sm120 = tuple(
        planning.Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0))
        for i in range(4)
    )

    base_params = replace(
        RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=4096,
        vocabulary_parallel_sampling=True,
        row_shard_prefill=True,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    loop_params = replace(
        base_params,
        max_overlays=4,
        loop=LoopParameters(sidecar="/tmp/sidecar", depths="1,3"),
    )
    for gpus in (gpus_sm89, gpus_sm120):
        base_plan = planning.fit(RECIPE, ckpt, gpus, parameters=base_params, reserve_bytes=0)
        loop_plan = planning.fit(RECIPE, ckpt, gpus, parameters=loop_params, reserve_bytes=0)
        assert loop_plan.fits
        assert loop_plan.costs.state_row_bytes - base_plan.costs.state_row_bytes == 2 * 12 * 67_584
        assert loop_plan.costs.state_row_bytes == continuation_layout(cfg, dspark=True, loop_max_depth=3).row_bytes
        assert loop_plan.pages < base_plan.pages

    # Deduplicating encoder_only loop_t{d}-prefill{256..4096} in bootstrap._variant_text_graph_specs.
    prep_cfg = PreparationConfig(parameters=loop_params, devices=tuple(range(8)))
    term_caps = frozenset(terminal_prefill_capacities(prep_cfg.prefill_capacities, has_terminal_op=True))
    assert term_caps == frozenset({256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096})

    for enabled in (True, False):
        t1_specs = _variant_text_graph_specs(
            prep_cfg, depth=1, enabled=enabled, terminal_capacities=term_caps, scoring=True
        )
        t3_specs = _variant_text_graph_specs(
            prep_cfg, depth=3, enabled=enabled, terminal_capacities=term_caps, scoring=True
        )
        t1_names = {s[0] for s in t1_specs}
        t3_names = {s[0] for s in t3_specs}
        suffix = "" if enabled else "-no-mtp"

        # Stock T=1 keeps both encoder_only prefill{256..4096} and terminal_prefill{256..4096}, plus prefill128.
        assert f"prefill128{suffix}" in t1_names
        for cap in term_caps:
            assert f"prefill{cap}{suffix}" in t1_names
            assert f"terminal_prefill{cap}{suffix}" in t1_names

        # Looped T=3 SKIPS duplicate encoder_only prefill{256..4096}, while KEEPING prefill128,
        # terminal_prefill{256..4096}, scored_prefill*, and decode*.
        assert len(t1_specs) - len(t3_specs) == len(term_caps)
        assert f"loop_t3-prefill128{suffix}" in t3_names
        assert not any(s[1] == "prefill" and s[4] is True for s in t3_specs)
        for cap in term_caps:
            assert f"loop_t3-prefill{cap}{suffix}" not in t3_names
            assert f"loop_t3-terminal_prefill{cap}{suffix}" in t3_names
        assert any(s[1] == "scored_prefill" for s in t3_specs)
        if not enabled:
            assert any(s[1] == "decode" for s in t3_specs)
        else:
            assert not any(s[1] == "decode" for s in t3_specs)


def test_d08_lora_addmm_groups1_fastpath_and_inplace_inv_rope(monkeypatch):
    from b12x.gemm import wo_projection

    gen = torch.Generator().manual_seed(20261206)

    # 1. lora_addmm uses fused torch.addmm directly on CPU (contiguous and strided 2D) with 0-ULP parity.
    for dtype in (torch.float32, torch.bfloat16):
        base = torch.randn((7, 1792), dtype=dtype, generator=gen)
        x = torch.randn((7, 5120), dtype=dtype, generator=gen) * 0.25
        a = torch.randn((5120, 32), dtype=dtype, generator=gen) * 0.02
        b = torch.randn((32, 1792), dtype=dtype, generator=gen) * 0.02

        got = lora_addmm(base, x, a, b)
        ref = torch.addmm(base, torch.mm(x, a), b)
        assert torch.equal(got, ref), f"lora_addmm diverged from fused torch.addmm on {dtype}"

        # Non-contiguous 2D base with unit inner stride and stride(0) >= out_dim.
        padded = torch.randn((7, 2048), dtype=dtype, generator=gen)
        strided_base = padded[:, :1792]
        assert not strided_base.is_contiguous()
        got_strided = lora_addmm(strided_base, x, a, b)
        ref_strided = torch.addmm(strided_base, torch.mm(x, a), b)
        assert torch.equal(got_strided, ref_strided)

    # 2. grouped_wo_a_lora_delta groups==1 (SM89 TP8) fast path matches bmm path with zero copy.
    for dtype in (torch.float32, torch.bfloat16):
        x_tgd = torch.randn((11, 1, 4096), dtype=dtype, generator=gen) * 0.25
        a_gdr = torch.randn((1, 4096, 16), dtype=dtype, generator=gen) * 0.02
        b_grk = torch.randn((1, 16, 1024), dtype=dtype, generator=gen) * 0.02

        got_g1 = grouped_wo_a_lora_delta(x_tgd, a_gdr, b_grk)
        assert got_g1.shape == (11, 1, 1024)
        assert got_g1.is_contiguous()
        ref_bmm = torch.bmm(torch.bmm(x_tgd.transpose(0, 1), a_gdr), b_grk).transpose(0, 1).contiguous()
        assert torch.equal(got_g1, ref_bmm), (
            f"groups==1 fast path diverged from bmm on {dtype}: "
            f"max_abs={(got_g1.float() - ref_bmm.float()).abs().max().item()}"
        )

    # 3. _apply_inv_rope_unfused inplace=True avoids cloning while matching inplace=False bit-identically.
    T, heads, dim = 6, 16, 512
    src = torch.randn((T, heads, dim), dtype=torch.bfloat16, generator=gen)
    positions = torch.arange(T, dtype=torch.int64)
    angles = torch.randn((T, 64), dtype=torch.float32, generator=gen)
    src_copy = src.clone()
    out_clone = _apply_inv_rope_unfused(src_copy, positions, angles, nope_dim=448, inplace=False)
    assert torch.equal(src_copy, src)  # Caller input untouched when inplace=False.
    assert out_clone.data_ptr() != src_copy.data_ptr()

    src_inplace = src.clone()
    orig_ptr = src_inplace.data_ptr()
    out_inplace = _apply_inv_rope_unfused(src_inplace, positions, angles, nope_dim=448, inplace=True)
    assert out_inplace.data_ptr() == orig_ptr  # Zero full-tensor clone!
    assert torch.equal(out_inplace, out_clone)  # Bit-identical rotated output.
    assert torch.equal(out_inplace[..., :448], src[..., :448])  # nope slice untouched.

    # 4. PreparedGroupedOutputProjection(split_lora=True, inplace_inv_rope=True) + torch.export safety.
    class _FakeWoPlan:
        def request(self, **kwargs):
            return kwargs

        def scratch_specs(self):
            return (SimpleNamespace(shape=(64,), dtype=torch.uint8, device=torch.device("cpu"), nbytes=64),)

    monkeypatch.setattr(wo_projection, "plan", lambda caps, invocation=None: _FakeWoPlan())
    monkeypatch.setattr(
        wo_projection,
        "run_with_lora_out",
        lambda x_tgd, delta, w, *, out, z_out, scratch, plan: (
            z_out.copy_(delta.reshape(x_tgd.shape[0], -1)),
            out.copy_(x_tgd.reshape(x_tgd.shape[0], -1)[:, : out.shape[1]]),
        ),
        raising=False,
    )
    dummy = torch.zeros((1,), dtype=torch.uint8)
    packed_stub = SimpleNamespace(values=dummy, scale_rows=None, scale_mma=dummy)
    weights_stub = SimpleNamespace(
        groups=2, group_width=4096, rank=1024, hidden=5120, wo_a=packed_stub, wo_b=packed_stub
    )
    sess = _StubSession()
    out_buf = torch.zeros((T, 5120), dtype=torch.bfloat16)
    proj = PreparedGroupedOutputProjection(
        src, weights_stub, out_buf,
        session=sess, name="wo.inplace", workspace=None,
        inv_rope=True, heads_per_group=8, nope_dim=448, rope_dim=64,
        positions=positions, cos_sin_cache=angles,
        split_lora=True, inplace_inv_rope=True,
    )
    proj.scratch = None

    # Default inplace_inv_rope=True mutates dead scratch source in-place.
    src_dead = src.clone()
    y_inplace = proj(src_dead, positions=positions, cos_sin_cache=angles)
    assert torch.equal(src_dead, out_clone)

    # Override inplace_inv_rope=False (observe=True path) preserves caller's source!
    src_observed = src.clone()
    y_observed = proj(src_observed, positions=positions, cos_sin_cache=angles, inplace_inv_rope=False)
    assert torch.equal(src_observed, src)
    assert torch.equal(y_inplace, y_observed)

    # Verify torch.export cleanly traces in-place inv-RoPE on a graph-local scratch tensor.
    class _LocalScratchInvRope(torch.nn.Module):
        def forward(self, x: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
            attended = x + 0.0  # Fresh graph-local tensor (mirrors MLA output scratch).
            return _apply_inv_rope_unfused(attended, pos, cs, nope_dim=448, inplace=True)

    exported = torch.export.export(_LocalScratchInvRope(), (src, positions, angles))
    assert torch.equal(exported.module()(src, positions, angles), out_clone)

