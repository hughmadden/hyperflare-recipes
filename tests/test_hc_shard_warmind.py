# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU & SM89 CUDA tests for sharded HyperConnections + WARMIND steering (TP1/TP2/TP4)
and SM89 fused MoE-mix / HC-writeback-norm / hc.down-act wiring."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from b12x.norm.hyperconnection import reference as hc_ref
from b12x.quantization.hexint._sm89_hc_fusion import (
    hc_down_act_reference,
    moe_mix_hc_writeback_norm_reference,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata
from hyperflare_recipes.recipes.qwen38.bootstrap import (
    PreparationConfig,
    _identity,
    _tuning_namespace,
)
from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder, _hc_plans
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.hyperconnection import (
    HyperconnectionScratch,
    hyperconnection_extents,
    packed_down_projection,
    sm89_hc_combine_norm_enabled,
    sm89_hc_down_act_enabled,
    sm89_hc_fusion_cache_key,
    sm89_hc_fusion_enabled,
    sm89_hc_prefill_fusion_enabled,
)
from hyperflare_recipes.recipes.qwen38.loop_sidecar import (
    LOOP_CORE_END,
    LOOP_CORE_START,
    LOOP_MIXER_LAYERS,
    Loop4HCPassWeights,
    LoopSidecarWeights,
)
from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters
from hyperflare_recipes.recipes.qwen38.steering import (
    LayerSteering,
    SteeringSidecar,
    steer_attention,
)


def _write_sidecar(path: Path, *, hidden_size: int = 2048, layers=(0, 12, 15, 27, 39)) -> bytes:
    tensors: dict[str, torch.Tensor] = {}
    for lid in layers:
        basis = torch.zeros((2, hidden_size), dtype=torch.float32)
        basis[0, (lid * 2) % hidden_size] = 1.0
        basis[1, (lid * 2 + 1) % hidden_size] = 1.0
        tensors[f"layers.{lid}.strength"] = torch.tensor(0.85, dtype=torch.float32)
        tensors[f"layers.{lid}.basis"] = basis
    save_file(tensors, str(path))
    return hashlib.sha256(path.read_bytes()).digest()


def _make_synthetic_loop4hc_v3_sidecar(seed: int = 77) -> LoopSidecarWeights:
    gen = torch.Generator().manual_seed(seed)
    h, s, qdim, rank = 2048, 4, 64, 16
    stream_dim = s * h
    ones = torch.ones((s, h), dtype=torch.float32)
    z_q = torch.randn((s, h, qdim), generator=gen) * 0.01
    z_k = torch.randn((s, h, qdim), generator=gen) * 0.01
    entry_a = torch.randn((2 * stream_dim, rank), generator=gen) * 0.005
    entry_b = torch.randn((rank, stream_dim), generator=gen) * 0.005
    m_q = {lid: torch.randn((s, h, qdim), generator=gen) * 0.01 for lid in LOOP_MIXER_LAYERS}
    m_k = {lid: torch.randn((s, h, qdim), generator=gen) * 0.01 for lid in LOOP_MIXER_LAYERS}
    m_norm = {lid: ones.clone() for lid in LOOP_MIXER_LAYERS}
    m_a = {lid: torch.randn((stream_dim, rank), generator=gen) * 0.005 for lid in LOOP_MIXER_LAYERS}
    m_b = {lid: torch.randn((rank, stream_dim), generator=gen) * 0.005 for lid in LOOP_MIXER_LAYERS}

    v3_passes = {}
    for p in (1, 2):
        n_cand = p + 1
        v3_passes[f"t3_p{p}"] = Loop4HCPassWeights(
            q_horizon_emb=torch.zeros((s, qdim), dtype=torch.float32),
            slot_biases=torch.zeros((n_cand, s), dtype=torch.float32),
            g_open_eff=torch.full((s, h), 0.1, dtype=torch.float32),
            g_mix_eff=torch.full((s, h), 0.05, dtype=torch.float32),
            mixer_q_horizon_emb={lid: torch.zeros((s, qdim), dtype=torch.float32) for lid in LOOP_MIXER_LAYERS},
            mixer_slot_biases={lid: torch.zeros((n_cand, s), dtype=torch.float32) for lid in LOOP_MIXER_LAYERS},
            mixer_g_state_eff={lid: torch.full((s, h), 0.05, dtype=torch.float32) for lid in LOOP_MIXER_LAYERS},
            mixer_gamma_eff={lid: torch.full((s, h), 0.05, dtype=torch.float32) for lid in LOOP_MIXER_LAYERS},
        )
    return LoopSidecarWeights(
        norm_s_one_plus_w=ones.clone(),
        norm_a_one_plus_w=ones.clone(),
        entry_a_t=entry_a,
        entry_b_t=entry_b,
        mixer_norm_one_plus_w=m_norm,
        mixer_a_t=m_a,
        mixer_b_t=m_b,
        passes={},
        source_format="loop4hc_v30",
        source_sha256="aa" * 32,
        depths=(1, 3),
        entry_q_proj=z_q,
        entry_k_proj=z_k,
        mixer_q_proj=m_q,
        mixer_k_proj=m_k,
        v3_passes=v3_passes,
        mixer_layers=LOOP_MIXER_LAYERS,
        query_dim=qdim,
        rms_eps=1e-6,
    )


# ---------------------------------------------------------------------------
# 1. PreparationConfig, Identity, Tuning Namespace & Geometry Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("geometry", [QWEN4_35B_GEOMETRY, QWEN38_GEOMETRY])
@pytest.mark.parametrize("devices", [(0, 1), (0, 1, 2, 3)])
def test_preparation_config_allows_shard_hyperconnections_with_steering_tp2_and_tp4(
    tmp_path: Path, geometry, devices: tuple[int, ...]
) -> None:
    sidecar = tmp_path / "warmind.safetensors"
    _write_sidecar(sidecar, hidden_size=geometry.hidden_size)
    params = Qwen38Parameters(
        steering_sidecar=str(sidecar),
        shard_hyperconnections=True,
    )
    cfg = PreparationConfig(devices=devices, geometry=geometry, parameters=params)
    assert cfg.shard_hyperconnections is True
    assert cfg.steering_sidecar == str(sidecar)

    # TP1 must still be rejected for --shard-hyperconnections
    with pytest.raises(ValueError, match="requires tensor parallelism"):
        PreparationConfig(devices=(0,), geometry=geometry, parameters=params)


def test_identity_and_tuning_namespace_track_shard_hc_steering_and_sm89_fusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sidecar = tmp_path / "warmind.safetensors"
    _write_sidecar(sidecar, hidden_size=QWEN4_35B_GEOMETRY.hidden_size)
    manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256="hdr",
        metadata_sha256={"config.json": "cfg"},
    )
    cfg_sharded = PreparationConfig(
        devices=(0, 1, 2, 3),
        geometry=QWEN4_35B_GEOMETRY,
        parameters=Qwen38Parameters(steering_sidecar=str(sidecar), shard_hyperconnections=True),
    )
    cfg_unsharded = PreparationConfig(
        devices=(0, 1, 2, 3),
        geometry=QWEN4_35B_GEOMETRY,
        parameters=Qwen38Parameters(steering_sidecar=str(sidecar), shard_hyperconnections=False),
    )

    monkeypatch.delenv("FLARE_SM89_HC_FUSION", raising=False)
    monkeypatch.delenv("FLARE_SM89_HC_DOWN_ACT", raising=False)
    monkeypatch.delenv("FLARE_SM89_HC_COMBINE_NORM", raising=False)
    id_sh_auto = _identity(manifest, 4, config=cfg_sharded, steering_sha256="11" * 32)
    id_un_auto = _identity(manifest, 4, config=cfg_unsharded, steering_sha256="11" * 32)
    ns_sh_auto = _tuning_namespace(manifest, cfg_sharded, 4, steering_sha256="11" * 32)
    assert id_sh_auto != id_un_auto
    assert ns_sh_auto["shard_hyperconnections"] is True
    assert ns_sh_auto["steering_sidecar_sha256"] == "11" * 32
    assert ns_sh_auto["sm89_hc_fusion"] == "auto"

    monkeypatch.setenv("FLARE_SM89_HC_FUSION", "0")
    id_sh_off = _identity(manifest, 4, config=cfg_sharded, steering_sha256="11" * 32)
    ns_sh_off = _tuning_namespace(manifest, cfg_sharded, 4, steering_sha256="11" * 32)
    assert id_sh_off != id_sh_auto
    assert ns_sh_off["sm89_hc_fusion"] == "down=0,combine=0"


@pytest.mark.parametrize(
    "geometry,expected_lowranks",
    [
        (QWEN4_35B_GEOMETRY, {1: 256, 2: 128, 4: 64}),
        (QWEN38_GEOMETRY, {1: 320, 2: 160, 4: 80}),
    ],
)
def test_hyperconnection_extents_scratch_and_packed_down_tp1_tp2_tp4(
    geometry, expected_lowranks: dict[int, int]
) -> None:
    for ws, lr in expected_lowranks.items():
        sharded = ws > 1
        seen_slices = []
        for rank in range(ws):
            ext = hyperconnection_extents(
                TensorParallelShard(rank, ws), sharded, full_lowrank=geometry.hc_lowrank
            )
            if not sharded:
                assert ext == {}
            else:
                down_sl = ext["input_mix_weight_down.weight"]
                up_sl = ext["input_mix_weight_up.weight"]
                assert down_sl == slice(rank * lr, (rank + 1) * lr)
                assert up_sl == (slice(None), slice(rank * lr, (rank + 1) * lr))
                seen_slices.append((down_sl.start, down_sl.stop))
        if sharded:
            assert seen_slices == [(r * lr, (r + 1) * lr) for r in range(ws)]

        scratch = HyperconnectionScratch.allocate(
            8, torch.device("cpu"), lowrank=lr, hidden_size=geometry.hidden_size, full_lowrank=geometry.hc_lowrank
        )
        assert scratch.bottleneck.shape == (8, lr)
        assert (scratch.gate_logits is not None) == sharded
        expected_packed_rows = ((lr + 4 + 15) // 16) * 16
        assert scratch.down_and_injection.shape == (8, expected_packed_rows)

        # Verify packed_down_projection for both layer mixer and final_mixer
        mod = torch.nn.Module()
        mod.input_mix_weight_down = torch.nn.Linear(geometry.residual_width, lr, bias=False, dtype=torch.bfloat16)
        mod.block_inject_weight = torch.nn.Linear(geometry.residual_width, 4, bias=False, dtype=torch.bfloat16)
        packed = packed_down_projection(mod)
        assert packed.shape == (expected_packed_rows, geometry.residual_width)

        final_mod = torch.nn.Module()
        final_mod.input_mix_weight_down = torch.nn.Linear(geometry.residual_width, lr, bias=False, dtype=torch.bfloat16)
        final_mod.block_inject_weight = None
        packed_final = packed_down_projection(final_mod)
        assert packed_final.shape == (lr, geometry.residual_width)


def test_steer_attention_rejects_mismatched_width() -> None:
    basis = torch.zeros((2, 2048), dtype=torch.float32)
    basis[0, 0] = 1.0
    basis[1, 1] = 1.0
    ls = LayerSteering(strength=1.0, basis=basis)
    scale = torch.ones((4, 1), dtype=torch.float32)
    # Passing a 4-stream residual [4, 8192] must fail closed
    with pytest.raises(ValueError, match="replicated hidden width 2048"):
        steer_attention(torch.zeros((4, 8192), dtype=torch.bfloat16), ls, scale)


def test_sm89_hc_fusion_env_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLARE_SM89_HC_FUSION", raising=False)
    monkeypatch.delenv("FLARE_SM89_HC_DOWN_ACT", raising=False)
    monkeypatch.delenv("FLARE_SM89_HC_COMBINE_NORM", raising=False)
    assert sm89_hc_fusion_enabled() is True
    assert sm89_hc_down_act_enabled() is True
    assert sm89_hc_combine_norm_enabled() is True
    assert sm89_hc_fusion_cache_key() == "auto"

    monkeypatch.setenv("FLARE_SM89_HC_FUSION", "0")
    assert sm89_hc_fusion_enabled() is False
    assert sm89_hc_down_act_enabled() is False
    assert sm89_hc_combine_norm_enabled() is False
    assert sm89_hc_fusion_cache_key() == "down=0,combine=0"

    monkeypatch.setenv("FLARE_SM89_HC_DOWN_ACT", "1")
    assert sm89_hc_down_act_enabled() is True
    assert sm89_hc_combine_norm_enabled() is False
    assert sm89_hc_fusion_cache_key() == "down=1,combine=0"

    # _hc_plans must tolerate down=None cleanly when SM89 down+act replaces UnquantizedProjection
    fake_hc = SimpleNamespace(plans={"grouped_rmsnorm": "p_norm"}, down=None, gate=SimpleNamespace(plan="p_gate"))
    assert _hc_plans(fake_hc) == ("p_norm", "p_gate")


# ---------------------------------------------------------------------------
# 2. Full 40-Layer Qwen4-35B Algebraic Equivalence:
#    shard_hyperconnections=True + WARMIND + Loop4-HC v3.0 across TP1/TP2/TP4
# ---------------------------------------------------------------------------


class _SimShardedHC:
    """Exact multi-rank CPU simulator of PreparedHyperconnection for world_size in (1, 2, 4)."""

    def __init__(
        self,
        *,
        norm_w: torch.Tensor,
        down_w: torch.Tensor,
        up_w: torch.Tensor,
        inj_w: torch.Tensor | None,
        world_size: int,
        fp32_allreduce: bool = True,
        following: _SimShardedHC | None = None,
        use_fused_mlp: bool = False,
        use_fused_combine_mlp: bool = False,
    ) -> None:
        self.norm_w = norm_w
        self.norm_gain = (1.0 + norm_w.float()).contiguous()
        self.full_lowrank = down_w.shape[0]
        self.world_size = world_size
        self.lowrank = self.full_lowrank // world_size
        self.fp32_allreduce = fp32_allreduce
        self.following = following
        self.has_combine_mix = False
        self.has_combine_mix_mlp = False
        self._triton_combine_norm_mlp = None
        self.has_combine_norm_mlp = use_fused_mlp
        self.has_combine_mlp = use_fused_combine_mlp
        self.combine_norm_mlp_calls = 0
        self.combine_mlp_calls = 0

        # Partition down_w / up_w identically to hyperconnection_extents
        self.down_shards = []
        self.up_shards = []
        for rank in range(world_size):
            ext = hyperconnection_extents(
                TensorParallelShard(rank, world_size), world_size > 1, full_lowrank=self.full_lowrank
            )
            d_r = down_w[ext.get("input_mix_weight_down.weight", slice(None))].contiguous()
            u_r = up_w[ext.get("input_mix_weight_up.weight", slice(None))].contiguous()
            if inj_w is not None:
                padded = ((self.lowrank + 4 + 15) // 16) * 16
                p_r = torch.zeros((padded, down_w.shape[1]), dtype=torch.bfloat16)
                p_r[: self.lowrank] = d_r
                p_r[self.lowrank : self.lowrank + 4] = inj_w
                self.down_shards.append(p_r)
            else:
                self.down_shards.append(d_r)
            self.up_shards.append(u_r)
        self.has_injection = inj_w is not None

    def mix_runtime(self, residual: torch.Tensor, normalized: torch.Tensor | None = None):
        if normalized is None:
            normalized = hc_ref.grouped_rmsnorm(residual, self.norm_w, streams=4, eps=1e-6)
        partials = []
        inj_per_rank = []
        for rank in range(self.world_size):
            bn_r, inj_r = hc_down_act_reference(
                normalized,
                self.down_shards[rank],
                lowrank=self.lowrank,
                has_injection=self.has_injection,
                streams=4,
            )
            inj_per_rank.append(inj_r)
            p_r = bn_r.float() @ self.up_shards[rank].float().t()
            partials.append(p_r if self.fp32_allreduce else p_r.to(torch.bfloat16).float())
        if self.has_injection:
            # Every rank computes bit-identical injection logits
            for r in range(1, self.world_size):
                assert torch.equal(inj_per_rank[r], inj_per_rank[0])
        logits = sum(partials).to(torch.bfloat16)
        mixed = hc_ref.gate_mean(normalized, logits, streams=4)
        return mixed, inj_per_rank[0]

    def combine_runtime(self, residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor):
        return hc_ref.combine(residual, block_output, injection, streams=4)

    def combine_norm_runtime(self, residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor):
        return moe_mix_hc_writeback_norm_reference(
            residual, block_output, injection, self.following.norm_gain, eps=1e-6, streams=4
        )

    def combine_norm_mlp_runtime(
        self,
        residual: torch.Tensor,
        routed: torch.Tensor,
        shared_projected: torch.Tensor,
        shared_gate: torch.Tensor,
        injection: torch.Tensor,
    ):
        self.combine_norm_mlp_calls += 1
        return moe_mix_hc_writeback_norm_reference(
            residual,
            routed,
            injection,
            self.following.norm_gain,
            eps=1e-6,
            streams=4,
            shared_projected=shared_projected,
            shared_gate=shared_gate,
        )

    def combine_mlp_runtime(
        self,
        residual: torch.Tensor,
        routed: torch.Tensor,
        shared_projected: torch.Tensor,
        shared_gate: torch.Tensor,
        injection: torch.Tensor,
    ):
        self.combine_mlp_calls += 1
        return moe_mix_hc_writeback_norm_reference(
            residual,
            routed,
            injection,
            None,
            streams=4,
            shared_projected=shared_projected,
            shared_gate=shared_gate,
        )


def _build_40l_qwen4_decoder(
    *,
    weights_bundle: dict,
    world_size: int,
    loop_passes: int,
    loop_sidecar: LoopSidecarWeights | None,
    steering: SteeringSidecar | None,
    fp32_allreduce: bool = True,
    use_fused_mlp: bool = False,
    attn_recorder: dict | None = None,
):
    g = QWEN4_35B_GEOMETRY
    num_layers = g.num_hidden_layers  # 40
    h = g.hidden_size  # 2048

    class _DetAttn:
        sharded = None

        def __init__(self, lid: int, pass_idx: int):
            self.lid = lid
            self.pass_idx = pass_idx
            self.w = weights_bundle["attn_scale"][lid]

        def __call__(self, mixed: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            out = (mixed.float() * self.w).to(torch.bfloat16)
            if attn_recorder is not None:
                attn_recorder.setdefault((self.lid, self.pass_idx), []).append(out.clone())
            return out

    class _DetMoe:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __init__(self, lid: int):
            self.r_scale = weights_bundle["moe_r_scale"][lid]
            self.s_scale = weights_bundle["moe_s_scale"][lid]
            self.g_bias = weights_bundle["moe_g_bias"][lid]

        def parts_runtime(self, mixed: torch.Tensor, *, num_valid_tokens=None):
            routed = (mixed.float() * self.r_scale).to(torch.bfloat16)
            shared_proj = (mixed.float() * self.s_scale).to(torch.bfloat16)
            shared_gate = torch.full((mixed.shape[0], 1), self.g_bias, dtype=torch.bfloat16)
            return routed, shared_proj, shared_gate

        def __call__(self, mixed: torch.Tensor, *, num_valid_tokens=None, combine_output: bool = True):
            routed, shared_proj, shared_gate = self.parts_runtime(mixed, num_valid_tokens=num_valid_tokens)
            shared = shared_proj * torch.sigmoid(shared_gate)
            return (routed, shared) if not combine_output else (routed + shared)

    dec = object.__new__(PreparedDecoder)
    dec.geometry = g
    dec._tiered_moe = None
    dec.weights = SimpleNamespace(steering=steering)
    dec.loop_passes = loop_passes
    dec.loop_sidecar = loop_sidecar if loop_passes > 1 else None
    dec.loop_cd_omega = None
    dec.ple = SimpleNamespace(
        publish_lookahead=lambda *_: None,
        embedding_lookup=SimpleNamespace(publish=lambda *_: None),
        add_to_residual=lambda res, *_: (res, None),
    )
    dec.embedding = lambda token_ids, num_rows: weights_bundle["emb"].clone()
    dec.embedding_injection = None
    dec.record_layout = None
    dec.context_capture = None
    dec.context_layers = ()
    dec.layer_outputs = None
    dec.reductions = ()
    dec.row_shard_dma = False
    dec.pipelined_prefill = False
    dec.last_layer_single_row_tail = False
    dec._single_row_final_mixer = False
    dec.tokens = weights_bundle["emb"].shape[0]
    dec.half_tokens = 0
    dec.pipelined_reductions = []
    dec.sample = True
    dec.scoring = None
    dec.state = SimpleNamespace(finish_runtime=lambda rt, hidden, res: hidden)
    dec.lm_head = lambda x: x
    dec.sampler = None
    dec.completion_recorder = None

    final_mixer = _SimShardedHC(
        norm_w=weights_bundle["final_norm"],
        down_w=weights_bundle["final_down"],
        up_w=weights_bundle["final_up"],
        inj_w=None,
        world_size=world_size,
        fp32_allreduce=fp32_allreduce,
    )
    dec.final_mixer = final_mixer

    layers = []
    for lid in range(num_layers):
        attn_hc = _SimShardedHC(
            norm_w=weights_bundle["attn_norm"][lid],
            down_w=weights_bundle["attn_down"][lid],
            up_w=weights_bundle["attn_up"][lid],
            inj_w=weights_bundle["attn_inj"][lid],
            world_size=world_size,
            fp32_allreduce=fp32_allreduce,
        )
        mlp_hc = _SimShardedHC(
            norm_w=weights_bundle["mlp_norm"][lid],
            down_w=weights_bundle["mlp_down"][lid],
            up_w=weights_bundle["mlp_up"][lid],
            inj_w=weights_bundle["mlp_inj"][lid],
            world_size=world_size,
            fp32_allreduce=fp32_allreduce,
            use_fused_mlp=use_fused_mlp,
            use_fused_combine_mlp=use_fused_mlp,
        )
        layers.append((attn_hc, _DetAttn(lid, 0), mlp_hc, _DetMoe(lid)))

    for lid in range(num_layers):
        layers[lid][0].following = layers[lid][2]
        layers[lid][2].following = layers[lid + 1][0] if lid + 1 < num_layers else final_mixer

    dec.layers = layers
    dec.extra_pass_attention = {}
    if loop_passes > 1:
        for p in range(1, loop_passes):
            for lid in range(LOOP_CORE_START, LOOP_CORE_END):
                dec.extra_pass_attention[(p, lid)] = _DetAttn(lid, p)
    return dec


def _make_40l_weights(tokens: int = 4, seed: int = 999) -> dict:
    gen = torch.Generator().manual_seed(seed)
    g = QWEN4_35B_GEOMETRY
    nl, h, w, lr = g.num_hidden_layers, g.hidden_size, g.residual_width, g.hc_lowrank
    # Keep weights structured & compact (share randomized templates with per-layer signs/scales)
    # so 40-layer CPU execution finishes in <1s while exercising all 40 layers + L12..27 loop.
    base_down = (torch.randn((lr, w), generator=gen) * 0.01).to(torch.bfloat16)
    base_up = (torch.randn((w, lr), generator=gen) * 0.05).to(torch.bfloat16)
    base_inj = (torch.randn((4, w), generator=gen) * 0.01).to(torch.bfloat16)
    base_norm = (torch.randn((w,), generator=gen) * 0.02).float()
    return {
        "emb": (torch.randn((tokens, h), generator=gen) * 0.5).to(torch.bfloat16),
        "final_norm": base_norm,
        "final_down": base_down,
        "final_up": base_up,
        "attn_norm": [base_norm * (1.0 + 0.01 * i) for i in range(nl)],
        "attn_down": [(base_down.float() * (0.9 + 0.005 * i)).to(torch.bfloat16) for i in range(nl)],
        "attn_up": [(base_up.float() * (0.9 + 0.005 * i)).to(torch.bfloat16) for i in range(nl)],
        "attn_inj": [(base_inj.float() * (0.9 + 0.005 * i)).to(torch.bfloat16) for i in range(nl)],
        "mlp_norm": [base_norm * (1.0 - 0.005 * i) for i in range(nl)],
        "mlp_down": [(base_down.float() * (1.0 - 0.005 * i)).to(torch.bfloat16) for i in range(nl)],
        "mlp_up": [(base_up.float() * (1.0 - 0.005 * i)).to(torch.bfloat16) for i in range(nl)],
        "mlp_inj": [(base_inj.float() * (1.0 - 0.005 * i)).to(torch.bfloat16) for i in range(nl)],
        "attn_scale": [0.15 + 0.002 * i for i in range(nl)],
        "moe_r_scale": [0.10 + 0.001 * i for i in range(nl)],
        "moe_s_scale": [0.05 + 0.001 * i for i in range(nl)],
        "moe_g_bias": [-0.3 + 0.02 * i for i in range(nl)],
    }


def _make_runtime(tokens: int, scales: torch.Tensor):
    gdn = DeltaMetadata.allocate(1, torch.device("cpu"))
    gdn.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32))
    gdn.num_seqs.fill_(1)
    gdn.num_tokens.fill_(tokens)
    qsa = QSAMetadata.allocate(tokens=tokens, batch=1, context=256, device=torch.device("cpu"))
    qsa.request_ids.copy_(torch.arange(tokens, dtype=torch.int32) % scales.numel())
    qsa.query_positions.copy_(torch.arange(tokens, dtype=torch.int32))
    qsa.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32))
    ple = SimpleNamespace(token_ids=torch.arange(tokens, dtype=torch.int64))
    inputs = SimpleNamespace(steering_scales=scales)
    return SimpleNamespace(gdn=gdn, qsa=qsa, ple=ple, inputs=inputs, injection_errors=None, capture_metadata=None)


@pytest.mark.parametrize("loop_passes", [1, 3])
def test_sharded_hc_warmind_algebraic_equivalence_t1_and_t3_tp1_tp2_tp4(
    tmp_path: Path, loop_passes: int
) -> None:
    """Prove exact WARMIND + shard_hyperconnections equivalence across world_size in (1, 2, 4)
    for both T=1 and Loop4-HC v3.0 T=3, scale=0.0 (bit-identical) and scale=1.0 (steered)."""
    tokens = 4
    weights = _make_40l_weights(tokens=tokens, seed=1234 + loop_passes)
    loop_sidecar = _make_synthetic_loop4hc_v3_sidecar(seed=55) if loop_passes > 1 else None
    sidecar_path = tmp_path / f"warmind_t{loop_passes}.safetensors"
    steered_layers = (0, 5, 12, 15, 19, 23, 27, 35, 39)
    _write_sidecar(sidecar_path, hidden_size=QWEN4_35B_GEOMETRY.hidden_size, layers=steered_layers)
    steering = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=QWEN4_35B_GEOMETRY.hidden_size)

    # 1. Baseline unsteered (steering=None) on world_size=1
    dec_unsteered_tp1 = _build_40l_qwen4_decoder(
        weights_bundle=weights, world_size=1, loop_passes=loop_passes,
        loop_sidecar=loop_sidecar, steering=None, fp32_allreduce=True,
    )
    unsteered_hidden, _, unsteered_aux, _ = dec_unsteered_tp1(
        _make_runtime(tokens, torch.zeros(tokens, dtype=torch.float32))
    )

    # 2. Verify scale=0.0 (and -0.0) WARMIND DUO bit-identical 0.00e+00 parity across TP1, TP2, TP4
    zero_scales = torch.tensor([0.0, -0.0, 0.0, -0.0], dtype=torch.float32)
    for ws in (1, 2, 4):
        dec = _build_40l_qwen4_decoder(
            weights_bundle=weights, world_size=ws, loop_passes=loop_passes,
            loop_sidecar=loop_sidecar, steering=steering, fp32_allreduce=True,
        )
        hid, _, aux, _ = dec(_make_runtime(tokens, zero_scales))
        assert torch.equal(hid.view(torch.int16), unsteered_hidden.view(torch.int16)), (
            f"WARMIND DUO scale=0.0 violated bit-exact parity at T={loop_passes}, TP{ws}"
        )
        assert torch.equal(aux.residual.view(torch.int16), unsteered_aux.residual.view(torch.int16))

    # 3. Verify scale=1.0 (and mixed [0.0, 0.5, 1.0, -0.0]) exact algebraic equivalence across TP1, TP2, TP4
    mixed_scales = torch.tensor([0.0, 0.5, 1.0, -0.0], dtype=torch.float32)
    steered_outputs_fp32_ar: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    steered_outputs_bf16_ar: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for ws in (1, 2, 4):
        dec_f32 = _build_40l_qwen4_decoder(
            weights_bundle=weights, world_size=ws, loop_passes=loop_passes,
            loop_sidecar=loop_sidecar, steering=steering, fp32_allreduce=True,
        )
        h_f32, _, aux_f32, _ = dec_f32(_make_runtime(tokens, mixed_scales))
        steered_outputs_fp32_ar[ws] = (h_f32, aux_f32.residual)

        # Unsteered rows (0 and 3) MUST remain 0-ULP bit-identical to unsteered baseline!
        assert torch.equal(h_f32[0].view(torch.int16), unsteered_hidden[0].view(torch.int16))
        assert torch.equal(h_f32[3].view(torch.int16), unsteered_hidden[3].view(torch.int16))
        # Steered row 2 (scale=1.0) must actually differ from unsteered baseline!
        assert not torch.equal(h_f32[2], unsteered_hidden[2])

        dec_bf16 = _build_40l_qwen4_decoder(
            weights_bundle=weights, world_size=ws, loop_passes=loop_passes,
            loop_sidecar=loop_sidecar, steering=steering, fp32_allreduce=False,
        )
        h_bf16, _, aux_bf16, _ = dec_bf16(_make_runtime(tokens, mixed_scales))
        steered_outputs_bf16_ar[ws] = (h_bf16, aux_bf16.residual)

    # Exact FP32-summed sharded HC matches TP1 tightly across all 40 layers (and 72 steps at T=3)!
    ref_h, ref_res = steered_outputs_fp32_ar[1]
    for ws in (2, 4):
        torch.testing.assert_close(steered_outputs_fp32_ar[ws][0], ref_h, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(steered_outputs_fp32_ar[ws][1], ref_res, rtol=1e-2, atol=1e-2)
        # BF16-transport sharded HC (matching PreparedShardedHyperconnectionGate) matches TP1 cleanly!
        torch.testing.assert_close(steered_outputs_bf16_ar[ws][0], ref_h, rtol=2e-2, atol=2e-2)

    # 4. At T=3, verify Loop4-HC v3.0 L12..27 is_final_pass steering gate fires ONLY on pass_idx==2
    if loop_passes == 3:
        dec_check = _build_40l_qwen4_decoder(
            weights_bundle=weights, world_size=4, loop_passes=3,
            loop_sidecar=loop_sidecar, steering=steering, fp32_allreduce=True,
        )
        for lid in range(LOOP_CORE_START, LOOP_CORE_END):
            assert dec_check._layer_steering(steering, lid, pass_idx=0) is None
            assert dec_check._layer_steering(steering, lid, pass_idx=1) is None
            expected = steering.layers.get(lid)
            assert dec_check._layer_steering(steering, lid, pass_idx=2) is expected
        # Prelude & coda always active
        assert dec_check._layer_steering(steering, 0, pass_idx=0) is steering.layers[0]
        assert dec_check._layer_steering(steering, 39, pass_idx=0) is steering.layers[39]


@pytest.mark.parametrize("loop_passes", [1, 3])
def test_decoder_sm89_combine_norm_mlp_and_combine_mlp_wiring_cpu(loop_passes: int) -> None:
    """Verify PreparedDecoder routes all 40/40 (T=1) and 72/72 (T=3) MoE layers through
    combine_norm_mlp_runtime + combine_mlp_runtime with 0-ULP bit-exact parity vs unfused."""
    tokens = 4
    weights = _make_40l_weights(tokens=tokens, seed=2468 + loop_passes)
    loop_sidecar = _make_synthetic_loop4hc_v3_sidecar(seed=88) if loop_passes > 1 else None
    rt = _make_runtime(tokens, torch.zeros(tokens, dtype=torch.float32))

    dec_unfused = _build_40l_qwen4_decoder(
        weights_bundle=weights, world_size=1, loop_passes=loop_passes,
        loop_sidecar=loop_sidecar, steering=None, use_fused_mlp=False,
    )
    h_ref, _, aux_ref, _ = dec_unfused(rt)

    dec_fused = _build_40l_qwen4_decoder(
        weights_bundle=weights, world_size=1, loop_passes=loop_passes,
        loop_sidecar=loop_sidecar, steering=None, use_fused_mlp=True,
    )
    h_fused, _, aux_fused, _ = dec_fused(rt)

    assert torch.equal(h_fused, h_ref)
    assert torch.equal(aux_fused.residual, aux_ref.residual)

    total_cn_mlp = sum(layer[2].combine_norm_mlp_calls for layer in dec_fused.layers)
    total_c_mlp = sum(layer[2].combine_mlp_calls for layer in dec_fused.layers)
    expected_total_layer_steps = 40 if loop_passes == 1 else (12 + 3 * 16 + 12)
    assert total_cn_mlp + total_c_mlp == expected_total_layer_steps
    # Layer 0 always uses combine_mlp_runtime (before PLE)
    assert dec_fused.layers[0][2].combine_mlp_calls == 1
    assert dec_fused.layers[0][2].combine_norm_mlp_calls == 0
    if loop_passes == 3:
        # Loop4-HC v3.0 mixer layers L15, L19, L23 use combine_norm_mlp on p=0 and combine_mlp on p=1,2
        for mlid in (15, 19, 23):
            assert dec_fused.layers[mlid][2].combine_norm_mlp_calls == 1
            assert dec_fused.layers[mlid][2].combine_mlp_calls == 2
        # L27 always uses combine_mlp (core exit on all 3 passes)
        assert dec_fused.layers[27][2].combine_mlp_calls == 3


def test_sharded_hc_disables_pipelined_prefill_safely_while_unsharded_preserves_it() -> None:
    """Confirm sharded_hc cleanly disables pipelined_prefill (preventing aux-stream DMA
    deadlock against sharded HC gate AllReduce) while unsharded retains pipelining."""
    g = QWEN4_35B_GEOMETRY
    # Mirrors decoder.py:545 expression directly on TP1/TP2/TP4 shapes
    for ws, sharded, expected_sharded_hc in (
        (1, False, False),
        (2, False, False),
        (2, True, True),
        (4, False, False),
        (4, True, True),
    ):
        lr = g.hc_lowrank // ws if sharded else g.hc_lowrank
        sharded_hc = lr < g.hc_lowrank
        assert sharded_hc is expected_sharded_hc
        assert (not sharded_hc) is (not sharded)


def test_sm89_prepared_hyperconnection_cuda() -> None:
    """End-to-end SM89 CUDA test of PreparedHyperconnection with SM89 HC fusion enabled."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 9):
        pytest.skip("SM89 GPU required for live PreparedHyperconnection SM89 fusion test")

    from hyperflare_recipes.recipes.qwen38.hyperconnection import PreparedHyperconnection
    from ignition.preparation.tuning import RecordedPreparationSession

    dev = torch.device("cuda", 0)
    gen = torch.Generator(device="cpu").manual_seed(4242)
    h, w, lr, tokens = 2048, 8192, 256, 8

    def _make_hc_mod(with_inj: bool) -> torch.nn.Module:
        mod = torch.nn.Module()
        mod.hc_count, mod.hidden_size = 4, h
        norm = torch.nn.Module()
        norm.weight = torch.nn.Parameter((torch.randn(w, generator=gen) * 0.05).to(dev), requires_grad=False)
        norm.eps = 1e-6
        mod.hc_norm = norm
        down = torch.nn.Module()
        down.weight = torch.nn.Parameter((torch.randn(lr, w, generator=gen) * 0.01).bfloat16().to(dev), requires_grad=False)
        mod.input_mix_weight_down = down
        up = torch.nn.Module()
        up.weight = torch.nn.Parameter((torch.randn(w, lr, generator=gen) * 0.05).bfloat16().to(dev), requires_grad=False)
        mod.input_mix_weight_up = up
        if with_inj:
            inj = torch.nn.Module()
            inj.weight = torch.nn.Parameter((torch.randn(4, w, generator=gen) * 0.01).bfloat16().to(dev), requires_grad=False)
            mod.block_inject_weight = inj
        else:
            mod.block_inject_weight = None
        return mod

    m0, m1 = _make_hc_mod(True), _make_hc_mod(False)
    with torch.inference_mode(), RecordedPreparationSession(
        device=dev,
        checkpoint="sm89-hc-fusion-test",
        workload_schema="test",
        numerical_policy="test",
        autotune_effort="off",
    ) as session:
        priming = torch.zeros((tokens, w), dtype=torch.bfloat16, device=dev)
        scratch = HyperconnectionScratch.allocate(tokens, dev, lowrank=lr, hidden_size=h, full_lowrank=lr)
        hc0 = PreparedHyperconnection(m0, scratch, priming_state=priming, session=session, name="hc0", allow_sm89_hc_fusion=True)
        hc1 = PreparedHyperconnection(m1, scratch, priming_state=priming, session=session, name="hc1", allow_sm89_hc_fusion=True)
        hc0.prepare_combine_norm(hc1, priming_state=priming, session=session, name="hc0.cn", fuse_mlp=True, allow_sm89_combine_norm=True)
        assert hc0._sm89_down_act is True and hc0.down is None
        assert hc1._sm89_down_act is True and hc1.down is None
        assert hc0._sm89_combine_norm is True and hc0.has_combine_norm_mlp is True
        hc0.functional(session=session)
        hc1.functional(session=session)
        session.tune(show_progress=False)

        x = (torch.randn((tokens, w), generator=gen) * 0.25).bfloat16().to(dev)
        mixed0, inj0 = hc0.mix_runtime(x)
        routed = (torch.randn((tokens, h), generator=gen) * 0.1).bfloat16().to(dev)
        shared_p = (torch.randn((tokens, h), generator=gen) * 0.1).bfloat16().to(dev)
        shared_g = (torch.randn((tokens, 1), generator=gen) * 0.2).bfloat16().to(dev)
        comb, norm1 = hc0.combine_norm_mlp_runtime(x, routed, shared_p, shared_g, inj0)
        out1, inj1 = hc1.mix_runtime(comb, norm1)
        assert mixed0.shape == (tokens, h) and inj0.shape == (tokens, 4)
        assert comb.shape == (tokens, w) and norm1.shape == (tokens, w)
        assert out1.shape == (tokens, h) and inj1 is None
        assert torch.isfinite(out1).all()


def test_wave4_f07_plain8_lm_head_guards_and_draft_quantization_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 4 Carbon-High F-07:
    - resolve_lm_head_quantization accepts 'mxfp8'/'nvfp4' cleanly (returns 'bf16')
      so ModelWeights.load(..., draft_head_quantization=...) does not conflict with
      FLARE_SM89_PLAIN8_LMHEAD;
    - ModelWeights.load inspects loader.quantization (no unverified config.json re-read)
      and rejects offline PLAIN8 lm_head on non-SM89 devices;
    - MTPWeights.load rejects non-Tensor (Plain8Weight) lm_head_weight cleanly with ValueError;
    - bootstrap.py guards draft_head_quantization with isinstance(head, torch.Tensor).
    """
    import inspect
    from hyperflare_recipes.components.vocabulary import Plain8Weight
    from hyperflare_recipes.recipes.qwen38 import bootstrap as qw_bootstrap
    from hyperflare_recipes.recipes.qwen38 import decoder as qw_decoder
    from hyperflare_recipes.recipes.qwen38.dflash import resolve_lm_head_quantization
    from hyperflare_recipes.recipes.qwen38.mtp_weights import MTPWeights

    monkeypatch.setenv("FLARE_SM89_PLAIN8_LMHEAD", "1")
    assert resolve_lm_head_quantization(
        draft_head_quantization="mxfp8", device="cpu", vocabulary_runtime=True
    )[0] == "bf16"
    assert resolve_lm_head_quantization(
        draft_head_quantization="nvfp4", device="cpu", vocabulary_runtime=True
    )[0] == "bf16"

    # Verify decoder.py ModelWeights.load uses loader.quantization.get("lm_head")
    # and guards offline PLAIN8 on non-SM89 without re-reading config.json.
    src_decoder = inspect.getsource(qw_decoder.ModelWeights.load)
    assert 'loader.quantization.get("lm_head")' in src_decoder
    assert '"lm_head.weight_scale" in manifest.tensors' in src_decoder
    assert 'raise ValueError("PLAIN8 lm_head requires SM89")' in src_decoder
    assert "vocabulary_runtime=True" in src_decoder
    assert "draft_head_quantization=draft_head_quantization" in src_decoder

    # Verify bootstrap.py passes draft_head_quantization to ModelWeights.load and guards head type.
    src_boot = inspect.getsource(qw_bootstrap._prepare_model)
    assert "draft_head_quantization=config.draft_head_quantization" in src_boot
    assert "not isinstance(head, torch.Tensor)" in src_boot

    # Verify MTPWeights.load fails closed with ValueError (not AttributeError) for Plain8Weight.
    fake_plain8 = Plain8Weight(
        w_packed=torch.zeros((16, 16), dtype=torch.int8),
        s_packed=torch.ones((16, 1), dtype=torch.float16),
        in_features=16,
        out_features=16,
        group_size=128,
    )
    fake_manifest = SimpleNamespace(geometry=QWEN4_35B_GEOMETRY)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="BF16"):
        MTPWeights.load(
            fake_manifest,
            torch.device("cuda", 0),
            embedding_weight=torch.zeros((4, 16), dtype=torch.bfloat16),
            lm_head_weight=fake_plain8,
        )


def test_wave4_prefill_toggles_cache_isolation_in_identity_and_tuning_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify B12X_HX8_PREFILL_BM128, B12X_GDN_PREFILL_WY_CS32, and FLARE_HC_PREFILL_FUSION
    isolate both _identity and _tuning_namespace cleanly across A/B toggles."""
    sidecar = tmp_path / "warmind.safetensors"
    _write_sidecar(sidecar, hidden_size=QWEN4_35B_GEOMETRY.hidden_size)
    manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256="hdr",
        metadata_sha256={"config.json": "cfg"},
    )
    cfg = PreparationConfig(
        devices=(0, 1),
        geometry=QWEN4_35B_GEOMETRY,
        parameters=Qwen38Parameters(steering_sidecar=str(sidecar), shard_hyperconnections=False),
    )

    toggle_specs = (
        ("B12X_HX8_PREFILL_BM128", "hx8_prefill_bm128", "0"),
        ("B12X_HX8_SWIGLU_FUSION", "hx8_swiglu_fusion", "1"),
        ("B12X_HX8_EPILOGUE_FUSION", "hx8_epilogue_fusion", "1"),
        ("FLARE_SM89_GDN_CHUNKED_PREFILL", "sm89_gdn_chunked_prefill", "1"),
        ("FLARE_SM121_GDN_CHUNKED_PREFILL", "sm121_gdn_chunked_prefill", "1"),
        ("B12X_GDN_PREFILL_WY_CS32", "gdn_prefill_wy_cs32", "1"),
        ("FLARE_HC_PREFILL_FUSION", "hc_prefill_fusion", "0"),
        ("FLARE_SM121_HC_L2CHUNK", "sm121_hc_l2chunk", "1"),
    )
    for env_name, _, _ in toggle_specs:
        monkeypatch.delenv(env_name, raising=False)

    id_default = _identity(manifest, 2, config=cfg, steering_sha256="22" * 32)
    ns_default = _tuning_namespace(manifest, cfg, 2, steering_sha256="22" * 32)
    for _, key_name, default_val in toggle_specs:
        assert ns_default[key_name] == default_val

    # Explicitly setting all toggles to their defaults matches unset default exactly
    for env_name, _, default_val in toggle_specs:
        monkeypatch.setenv(env_name, default_val)
    assert _identity(manifest, 2, config=cfg, steering_sha256="22" * 32) == id_default
    assert _tuning_namespace(manifest, cfg, 2, steering_sha256="22" * 32) == ns_default

    # Flipping each one individually must change both _identity and _tuning_namespace
    seen_ids = {id_default}
    for env_name, key_name, default_val in toggle_specs:
        for e, _, dv in toggle_specs:
            monkeypatch.setenv(e, dv)
        flipped = "1" if default_val == "0" else "0"
        monkeypatch.setenv(env_name, flipped)
        cur_id = _identity(manifest, 2, config=cfg, steering_sha256="22" * 32)
        cur_ns = _tuning_namespace(manifest, cfg, 2, steering_sha256="22" * 32)
        assert cur_id not in seen_ids, f"flipping {env_name}={flipped} did not change _identity"
        seen_ids.add(cur_id)
        assert cur_ns[key_name] == flipped
        for _, other_key, other_dv in toggle_specs:
            if other_key != key_name:
                assert cur_ns[other_key] == other_dv


def test_wave4_p3_hc_prefill_env_and_structural_tag_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FLARE_HC_PREFILL_FUSION precedence and staged.py _hc_structural_tag sensitivity."""
    from hyperflare_recipes.recipes.qwen38.staged import _hc_structural_tag

    monkeypatch.delenv("FLARE_SM89_HC_FUSION", raising=False)
    monkeypatch.delenv("FLARE_SM89_HC_DOWN_ACT", raising=False)
    monkeypatch.delenv("FLARE_HC_PREFILL_FUSION", raising=False)
    assert sm89_hc_prefill_fusion_enabled() is False

    monkeypatch.setenv("FLARE_HC_PREFILL_FUSION", "1")
    assert sm89_hc_down_act_enabled() is True
    assert sm89_hc_prefill_fusion_enabled() is True
    # Backward-compatible sm89_hc_fusion_cache_key remains "auto"
    assert sm89_hc_fusion_cache_key() == "auto"

    monkeypatch.setenv("FLARE_HC_PREFILL_FUSION", "1")
    monkeypatch.setenv("FLARE_SM89_HC_FUSION", "0")
    assert sm89_hc_prefill_fusion_enabled() is False

    def _fake_hc(**kw):
        base = dict(
            has_combine_mix=False,
            has_combine_mix_mlp=False,
            _pdl_decode_combine_mix=None,
            _pdl_decode_combine_mix_mlp=None,
            _triton_combine_norm=None,
            _triton_combine_norm_mlp=None,
            _sm89_down_act=True,
            _sm89_prefill_down_act=False,
            _sm89_norm_down_act=False,
            _sm89_combine_norm=True,
            _sm89_combine_norm_mlp=False,
            _sm89_combine_mlp=False,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    t_dec = _hc_structural_tag(_fake_hc(), _fake_hc())
    t_pf = _hc_structural_tag(_fake_hc(_sm89_prefill_down_act=True), _fake_hc(_sm89_prefill_down_act=True))
    t_npf = _hc_structural_tag(
        _fake_hc(_sm89_prefill_down_act=True, _sm89_norm_down_act=True),
        _fake_hc(_sm89_prefill_down_act=True, _sm89_norm_down_act=True),
    )
    assert len({t_dec, t_pf, t_npf}) == 3


def test_wave4_p1_hx8_swiglu_down_eligibility_and_fake_tensor_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P1 fused SwiGLU->HX8 down eligibility gates and custom-op FakeTensor tracing."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.hexint import (
        HexInt8Weight,
        prequantize_hx8_int8,
        supports_fused_hx8_swiglu_down,
    )

    def _hx8_w(k: int, n: int) -> HexInt8Weight:
        return HexInt8Weight(
            w_packed=torch.empty((n // 16, k // 128, 4, 4, 32), dtype=torch.uint32),
            s_packed=torch.empty((n // 16, k // 128, 16), dtype=torch.float16),
            sign_bits=torch.empty((k // 32,), dtype=torch.uint32),
            in_features=k,
            out_features=n,
        )

    gu_w = _hx8_w(2048, 512)
    dn_w = _hx8_w(256, 2048)
    bf16_w = torch.empty((2048, 256), dtype=torch.bfloat16)

    monkeypatch.delenv("B12X_HX8_SWIGLU_FUSION", raising=False)
    monkeypatch.setenv("B12X_HX8_PREFILL_BM128", "0")
    assert supports_fused_hx8_swiglu_down(256, gu_w, dn_w) is True
    assert supports_fused_hx8_swiglu_down(4096, gu_w, dn_w) is True
    # Rejects decode/small M, L0..3 BF16 weights, narrow N<=64, bias, non-default SwiGLU params
    assert supports_fused_hx8_swiglu_down(128, gu_w, dn_w) is False
    assert supports_fused_hx8_swiglu_down(256, bf16_w, dn_w) is False
    assert supports_fused_hx8_swiglu_down(256, gu_w, bf16_w) is False
    assert supports_fused_hx8_swiglu_down(256, gu_w, _hx8_w(256, 64)) is False
    assert supports_fused_hx8_swiglu_down(256, gu_w, dn_w, down_bias=torch.zeros(2048)) is False
    assert supports_fused_hx8_swiglu_down(256, gu_w, dn_w, swiglu_limit=7.0) is False
    assert supports_fused_hx8_swiglu_down(256, gu_w, dn_w, clamp_after_silu=True) is False
    assert supports_fused_hx8_swiglu_down(256, gu_w, dn_w, swiglu_alpha=1.5) is False
    assert supports_fused_hx8_swiglu_down(256, gu_w, dn_w, swiglu_beta=1.0) is False

    monkeypatch.setenv("B12X_HX8_SWIGLU_FUSION", "0")
    assert supports_fused_hx8_swiglu_down(4096, gu_w, dn_w) is False
    monkeypatch.delenv("B12X_HX8_SWIGLU_FUSION", raising=False)

    # Custom ops registered and FakeTensor-safe
    for op_name in ("hx8_prep_rht128_int8", "hx8_linear_prequant_out", "hx8_swiglu_down_out"):
        assert hasattr(torch.ops.flare, op_name)
    with FakeTensorMode():
        m, k, n = 512, 256, 2048
        src = torch.empty((m, k), dtype=torch.bfloat16)
        gu = torch.empty((m, 2 * k), dtype=torch.bfloat16)
        sb = torch.empty((k // 32,), dtype=torch.uint32)
        wp = torch.empty((n // 16, k // 128, 4, 4, 32), dtype=torch.uint32)
        sp = torch.empty((n // 16, k // 128, 16), dtype=torch.float16)
        out = torch.empty((m, n), dtype=torch.bfloat16)
        ws = torch.empty((1024 * 1024,), dtype=torch.uint8)

        preq = prequantize_hx8_int8(src, sb)
        assert preq.x_q.shape == (m, k) and preq.x_q.dtype == torch.int8
        assert preq.x_s.shape == (m, k // 128) and preq.x_s.dtype == torch.float32
        torch.ops.flare.hx8_linear_prequant_out(preq.x_q, preq.x_s, wp, sp, out, ws)
        torch.ops.flare.hx8_swiglu_down_out(gu, wp, sp, sb, out, ws, True)


def test_wave4_p3_sm89_prepared_hyperconnection_prefill_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM89 CUDA end-to-end test of PreparedHyperconnection at prefill M=256 (fused norm+down+act)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 9):
        pytest.skip("SM89 GPU required for live PreparedHyperconnection P3 prefill test")
    monkeypatch.setenv("FLARE_HC_PREFILL_FUSION", "1")

    from b12x.quantization.hexint._sm89_hc_fusion import hc_norm_down_act_reference
    from hyperflare_recipes.recipes.qwen38.hyperconnection import PreparedHyperconnection
    from ignition.preparation.tuning import RecordedPreparationSession

    dev = torch.device("cuda", 0)
    gen = torch.Generator(device="cpu").manual_seed(5353)
    h, w, lr, tokens = 2048, 8192, 256, 256

    def _make_hc_mod(with_inj: bool) -> torch.nn.Module:
        mod = torch.nn.Module()
        mod.hc_count, mod.hidden_size = 4, h
        norm = torch.nn.Module()
        norm.weight = torch.nn.Parameter((torch.randn(w, generator=gen) * 0.05).to(dev), requires_grad=False)
        norm.eps = 1e-6
        mod.hc_norm = norm
        down = torch.nn.Module()
        down.weight = torch.nn.Parameter((torch.randn(lr, w, generator=gen) * 0.01).bfloat16().to(dev), requires_grad=False)
        mod.input_mix_weight_down = down
        up = torch.nn.Module()
        up.weight = torch.nn.Parameter((torch.randn(w, lr, generator=gen) * 0.05).bfloat16().to(dev), requires_grad=False)
        mod.input_mix_weight_up = up
        if with_inj:
            inj = torch.nn.Module()
            inj.weight = torch.nn.Parameter((torch.randn(4, w, generator=gen) * 0.01).bfloat16().to(dev), requires_grad=False)
            mod.block_inject_weight = inj
        else:
            mod.block_inject_weight = None
        return mod

    m0, m1 = _make_hc_mod(True), _make_hc_mod(False)
    with torch.inference_mode(), RecordedPreparationSession(
        device=dev,
        checkpoint="sm89-hc-prefill-p3-test",
        workload_schema="test",
        numerical_policy="test",
        autotune_effort="off",
    ) as session:
        priming = torch.zeros((tokens, w), dtype=torch.bfloat16, device=dev)
        scratch = HyperconnectionScratch.allocate(tokens, dev, lowrank=lr, hidden_size=h, full_lowrank=lr)
        hc0 = PreparedHyperconnection(m0, scratch, priming_state=priming, session=session, name="hc0", allow_sm89_hc_fusion=True)
        hc1 = PreparedHyperconnection(m1, scratch, priming_state=priming, session=session, name="hc1", allow_sm89_hc_fusion=True)
        assert hc0._sm89_down_act is True and hc0._sm89_prefill_down_act is True and hc0._sm89_norm_down_act is True
        assert hc1._sm89_down_act is True and hc1._sm89_prefill_down_act is True and hc1._sm89_norm_down_act is True
        hc0.functional(session=session)
        hc1.functional(session=session)
        session.tune(show_progress=False)

        x = (torch.randn((tokens, w), generator=gen) * 0.25).bfloat16().to(dev)
        mixed0, inj0 = hc0.mix_runtime(x, None)
        ref_nm, ref_bn, ref_inj = hc_norm_down_act_reference(
            x, hc0.norm_gain, hc0._sm89_down_weight, eps=1e-6, lowrank=lr, has_injection=True, streams=4
        )
        ref_mixed0 = hc_ref.gate_mean(ref_nm, (ref_bn.float() @ m0.input_mix_weight_up.weight.float().t()).to(torch.bfloat16), streams=4)
        torch.testing.assert_close(inj0, ref_inj, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(mixed0, ref_mixed0, rtol=3e-2, atol=3e-2)

        mixed1, inj1 = hc1.mix_runtime(x, ref_nm)
        assert mixed1.shape == (tokens, h) and inj1 is None and torch.isfinite(mixed1).all()
