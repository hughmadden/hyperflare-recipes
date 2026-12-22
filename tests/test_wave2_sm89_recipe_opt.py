# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 2 SM89 TP8 DeepSeek-V4.1 recipe optimizations: Engram AllGather, in-place steering,
MXFP8 draft/shared head, overlapped P2P KV gather, and prefill_chunk_size=8192 readiness."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.comm import pcie
from ignition import planning
from ignition.errors import UsageError
from ignition.preparation.rebuild_manifest import Opaque, lookup_partition
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.components import collectives, steering as steering_comp
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import (
    PreparedVocabularyProjection,
    WidenedQuantizedProjection,
)
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from hyperflare_recipes.recipes.deepseek41 import (
    bootstrap,
    decoder,
    dspark,
    engram as ds_engram,
    recipe,
    weights as ds_weights,
)
from hyperflare_recipes.recipes.deepseek41.steering import (
    LayerSteering,
    steer_attention,
    steer_shared_expert,
)


def _sm89_gpus(count: int = 8, *, free_mib: int = 46068) -> tuple[planning.Gpu, ...]:
    free_bytes = free_mib << 20
    return tuple(
        planning.Gpu(i, "NVIDIA GeForce RTX 4090 D", f"GPU-{i}", free_bytes, free_bytes, (8, 9))
        for i in range(count)
    )


def _make_steering_inputs(device: torch.device, *, hidden: int = 5120, rank: int = 1, seed: int = 2026):
    g = torch.Generator(device="cpu").manual_seed(seed)
    raw_b = torch.randn((rank, hidden), generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw_b.t(), mode="reduced")
    basis = q.t().contiguous().to(device=device)
    gain_delta = (torch.randn((hidden,), generator=g, dtype=torch.float32) * 0.05).to(device=device)
    x = torch.randn((4, hidden), generator=g, dtype=torch.bfloat16).to(device=device)
    # Inject signed-zero (-0.0) and explicit quiet/signaling NaN BF16 payloads into inactive rows 0 & 2.
    payloads = torch.tensor([0x8000, 0x0000, 0x7FC1, 0x7FA5], dtype=torch.uint16, device=device).view(torch.bfloat16)
    x[0, :4] = payloads
    x[2, :4] = payloads
    res = torch.randn((4, hidden), generator=g, dtype=torch.bfloat16).to(device=device)
    scales = torch.tensor([[0.0], [1.0], [-0.0], [0.5]], dtype=torch.float32, device=device)
    return x, basis, gain_delta, res, scales


# ---------------------------------------------------------------------------
# 1. In-place steering scale == 0.0 fast-exit & 0-ULP mixed-batch isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("has_gain", [False, True])
@pytest.mark.parametrize("strength_kind", ["scalar", "tensor", "zero"])
def test_steering_inplace_cpu_zero_ulp_mixed_batch_and_payloads(has_residual, has_gain, strength_kind):
    device = torch.device("cpu")
    x, basis, gain_delta, res, scales = _make_steering_inputs(device, hidden=64, rank=1)
    gain = gain_delta if has_gain else None
    residual = res if has_residual else None
    strength: float | torch.Tensor = (
        0.0 if strength_kind == "zero" else (torch.tensor([1.35]) if strength_kind == "tensor" else 1.35)
    )

    ref = steering_comp.project_subspace_steering(
        x.clone(), basis, strength, scales, gain_delta=gain, residual=residual, inplace=False
    )
    buf = x.clone()
    out = steering_comp.project_subspace_steering(
        buf, basis, strength, scales, gain_delta=gain, residual=residual, inplace=True
    )
    assert out is buf
    assert torch.equal(out.view(torch.uint16), ref.view(torch.uint16))
    if not has_residual:
        # Inactive rows (scale 0.0 and -0.0) must keep exact bit patterns including -0.0 and NaN payloads.
        assert torch.equal(out[0].view(torch.uint16), x[0].view(torch.uint16))
        assert torch.equal(out[2].view(torch.uint16), x[2].view(torch.uint16))
        if strength_kind != "zero" or has_gain:
            assert not torch.equal(out[1].view(torch.uint16), x[1].view(torch.uint16))
            assert not torch.equal(out[3].view(torch.uint16), x[3].view(torch.uint16))


def test_steering_inplace_validation_and_deepseek41_wrappers():
    x = torch.randn((4, 16), dtype=torch.bfloat16)
    basis = torch.zeros(16, dtype=torch.float32)
    basis[0] = 1.0
    scales = torch.tensor([[0.0], [1.0], [-0.0], [0.5]], dtype=torch.float32)

    with pytest.raises(TypeError, match="bool"):
        steering_comp.project_subspace_steering(x, basis, 1.0, scales, inplace=1)  # type: ignore[arg-type]

    broadcast = torch.randn((1, 16), dtype=torch.bfloat16).expand(4, 16)
    with pytest.raises(ValueError, match="non-overlapping"):
        steering_comp.project_subspace_steering(broadcast, basis, 1.0, scales, inplace=True)

    layer = LayerSteering(
        alpha_tensor=torch.tensor([0.5], dtype=torch.float32),
        direction=basis,
        attention_gain_delta=torch.full((16,), 0.25, dtype=torch.float32),
    )
    a_ref = steer_attention(x.clone(), layer, scales)
    a_buf = x.clone()
    a_out = steer_attention(a_buf, layer, scales, inplace=True)
    assert a_out is a_buf
    assert torch.equal(a_out.view(torch.uint16), a_ref.view(torch.uint16))

    res = torch.randn_like(x)
    s_ref = steer_shared_expert(x.clone(), layer, scales, residual=res)
    s_buf = x.clone()
    s_out = steer_shared_expert(s_buf, layer, scales, residual=res, inplace=True)
    assert s_out is s_buf
    assert torch.equal(s_out.view(torch.uint16), s_ref.view(torch.uint16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton inplace kernel and CUDA Graph replay")
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("has_gain", [False, True])
def test_steering_inplace_cuda_zero_ulp_and_cuda_graph_replay(monkeypatch, has_residual, has_gain):
    device = torch.device("cuda")
    x0, basis, gain_delta, res, scales0 = _make_steering_inputs(device, hidden=5120, rank=1)
    gain = gain_delta if has_gain else None
    residual = res if has_residual else None
    alpha = torch.tensor([1.35], dtype=torch.float32, device=device)

    ref_fn = steering_comp._project_subspace_steering_torch
    monkeypatch.setattr(
        steering_comp,
        "_project_subspace_steering_torch",
        lambda *a, **kw: pytest.fail("CUDA BF16 inplace steering unexpectedly fell back to PyTorch"),
    )

    # 1. Direct eager CUDA parity against out-of-place Triton and PyTorch reference.
    oop = steering_comp.project_subspace_steering(
        x0.clone(), basis, alpha, scales0, gain_delta=gain, residual=residual, inplace=False
    )
    buf = x0.clone()
    inp = steering_comp.project_subspace_steering(
        buf, basis, alpha, scales0, gain_delta=gain, residual=residual, inplace=True
    )
    assert inp is buf
    assert torch.equal(inp.view(torch.uint16), oop.view(torch.uint16))
    if not has_residual:
        assert torch.equal(inp[0].view(torch.uint16), x0[0].view(torch.uint16))
        assert torch.equal(inp[2].view(torch.uint16), x0[2].view(torch.uint16))

    # 2. Aliasing residual (residual is buf) must still succeed safely and match out-of-place.
    if has_residual:
        alias_ref = steering_comp.project_subspace_steering(
            x0.clone(), basis, alpha, scales0, gain_delta=gain, residual=x0.clone(), inplace=False
        )
        alias_buf = x0.clone()
        alias_out = steering_comp.project_subspace_steering(
            alias_buf, basis, alpha, scales0, gain_delta=gain, residual=alias_buf, inplace=True
        )
        assert alias_out is alias_buf
        assert torch.equal(alias_out.view(torch.uint16), alias_ref.view(torch.uint16))

    # 3. CUDA Graph capture & multi-replay across dynamic mixed scales.
    graph_buf = x0.clone()
    graph_scales = scales0.clone()
    # Warmup outside capture so Triton compilation completes before graph recording.
    steering_comp.project_subspace_steering(
        graph_buf, basis, alpha, graph_scales, gain_delta=gain, residual=residual, inplace=True
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = steering_comp.project_subspace_steering(
            graph_buf, basis, alpha, graph_scales, gain_delta=gain, residual=residual, inplace=True
        )
    assert graph_out is graph_buf

    for dynamic_scales in (
        (0.0, 1.0, -0.0, 0.5),
        (0.0, 0.0, -0.0, 0.0),
        (1.0, 0.0, 0.5, -0.0),
    ):
        graph_buf.copy_(x0)
        graph_scales.copy_(torch.tensor(dynamic_scales, dtype=torch.float32, device=device).unsqueeze(1))
        graph.replay()
        torch.cuda.synchronize(device)
        expected = ref_fn(x0, basis, alpha, graph_scales, gain_delta=gain, residual=residual)
        assert torch.equal(graph_out.view(torch.uint16), expected.view(torch.uint16))
        if not has_residual:
            for row_idx, s_val in enumerate(dynamic_scales):
                if s_val == 0.0:
                    assert torch.equal(graph_out[row_idx].view(torch.uint16), x0[row_idx].view(torch.uint16))


# ---------------------------------------------------------------------------
# 2. SM89 TP8 MXFP8 draft head + opt-in FLARE_SM89_SHARED_MXFP8_HEAD
# ---------------------------------------------------------------------------


def test_sm89_tp8_draft_head_mxfp8_accepted_and_nvfp4_rejected():
    model = recipe.RECIPE
    ckpt = model.checkpoints[1]  # deepseek-v4.1-flash-1214
    gpus = _sm89_gpus(8)
    base = replace(
        model.parameters,
        mla_compute_mode="auto",
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
    )

    mxfp8_params = replace(
        base,
        draft_quantization=replace(base.draft_quantization, draft_head_quantization="mxfp8"),
    )
    fit_result = planning.fit(model, ckpt, gpus, parameters=mxfp8_params, reserve_bytes=0)
    assert fit_result.fits
    cfg = bootstrap.PreparationConfig(parameters=mxfp8_params, devices=tuple(range(8)))
    assert cfg.draft_head_quantization == "mxfp8"

    nvfp4_params = replace(
        base,
        draft_quantization=replace(base.draft_quantization, draft_head_quantization="nvfp4"),
    )
    with pytest.raises(UsageError, match="BF16 or MXFP8 draft head"):
        planning.fit(model, ckpt, gpus, parameters=nvfp4_params, reserve_bytes=0)
    with pytest.raises(ValueError, match="BF16 or MXFP8 draft head"):
        bootstrap.PreparationConfig(parameters=nvfp4_params, devices=tuple(range(8)))


def test_sm89_shared_mxfp8_head_env_toggle_and_weight_loading_lcm_annotations(monkeypatch):
    monkeypatch.delenv("FLARE_SM89_SHARED_MXFP8_HEAD", raising=False)
    assert bootstrap._sm89_shared_mxfp8_head_enabled(sm89=True, world_size=8) is False
    monkeypatch.setenv("FLARE_SM89_SHARED_MXFP8_HEAD", "1")
    assert bootstrap._sm89_shared_mxfp8_head_enabled(sm89=True, world_size=8) is True
    assert bootstrap._sm89_shared_mxfp8_head_enabled(sm89=False, world_size=8) is False
    assert bootstrap._sm89_shared_mxfp8_head_enabled(sm89=True, world_size=4) is False
    monkeypatch.setenv("FLARE_SM89_SHARED_MXFP8_HEAD", "0")
    assert bootstrap._sm89_shared_mxfp8_head_enabled(sm89=True, world_size=8) is False
    monkeypatch.setenv("FLARE_SM89_SHARED_MXFP8_HEAD", "invalid")
    with pytest.raises(ValueError, match="FLARE_SM89_SHARED_MXFP8_HEAD"):
        bootstrap._sm89_shared_mxfp8_head_enabled(sm89=True, world_size=8)
    monkeypatch.delenv("FLARE_SM89_SHARED_MXFP8_HEAD", raising=False)

    # Verify ModelWeights.load(..., shared_mxfp8_head=True) loads BF16 head as temporary,
    # quantizes it via mxfp8_draft_head, keeps draft.draft_head=None, and annotates LCM partitions.
    row = torch.ones((16192, 5120), dtype=torch.bfloat16)
    fake_mxfp8_values = torch.zeros((16192, 5120), dtype=torch.float8_e4m3fn)
    fake_mxfp8_scales = torch.full((1, 16192, 160), 127, dtype=torch.uint8)
    fake_mxfp8_head = SimpleNamespace(
        weight=SimpleNamespace(values=fake_mxfp8_values, scale_rows=fake_mxfp8_scales, scale_mma=fake_mxfp8_scales),
        out_features=16192,
        in_features=5120,
        padded_in_features=5120,
    )
    load_calls = []
    quant_calls = []

    def fake_load_padded(name, *, rows, temporary=False):
        load_calls.append((name, rows, temporary))
        return torch.zeros((rows[1] - rows[0], 5120), dtype=torch.bfloat16)

    fake_loader = SimpleNamespace(
        _sources={"embed.weight": row, "norm.weight": row[0]},
        load_tensor=lambda name, *, extent=None: (
            torch.zeros((129280, 640), dtype=torch.bfloat16) if name == "embed.weight" else torch.ones(5120, dtype=torch.bfloat16)
        ),
        load_tensors=lambda names: (torch.zeros((129280, 5120), dtype=torch.bfloat16), torch.ones(5120, dtype=torch.bfloat16)),
        load_padded_tensor=fake_load_padded,
    )
    fake_main_scales = torch.zeros((1, 640, 160), dtype=torch.uint8)
    fake_draft = ds_weights.DSparkWeights(
        layers=(),
        main_projection=SimpleNamespace(
            weight=SimpleNamespace(
                values=torch.zeros((640, 5120), dtype=torch.float8_e4m3fn),
                scale_rows=fake_main_scales,
                scale_mma=fake_main_scales,
            )
        ),
        context_kv=None,
        main_norm=torch.ones(5120, dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        markov_embedding=torch.ones((129280, 256), dtype=torch.bfloat16),
        markov_head=torch.ones((16192, 256), dtype=torch.bfloat16),
        confidence_head=None,
        draft_head=None,
    )
    fake_cfg = SimpleNamespace(
        layers=0,
        text={"vocab_size": 129280, "hidden_size": 5120, "o_groups": 8, "moe_intermediate_size": 2304},
        vision=None,
        quantization={"weight_block_size": [32, 32]},
    )

    monkeypatch.setattr(ds_weights, "DeepSeekWeightLoader", lambda *a, **kw: nullcontext(fake_loader))
    monkeypatch.setattr(ds_weights.ModelConfig, "load", lambda path: fake_cfg)
    monkeypatch.setattr(ds_weights, "allocated_tensor_bytes", lambda dev: 0)
    monkeypatch.setattr(ds_weights.DSparkWeights, "load", classmethod(lambda cls, *a, **kw: fake_draft))
    monkeypatch.setattr(ds_weights, "mxfp8_draft_head", lambda w: quant_calls.append(tuple(w.shape)) or fake_mxfp8_head)

    loaded = ds_weights.ModelWeights.load(
        SimpleNamespace(metadata_path=None),
        torch.device("cpu"),
        shard=TensorParallelShard(0, 8),
        dspark=True,
        draft_head_quantization="mxfp8",
        sharded_embedding=True,
        shared_mxfp8_head=True,
        lcm_shards=8,
    )
    assert load_calls == [("head.weight", (0, 16192), True)]
    assert quant_calls == [(16192, 5120)]
    assert loaded.head is fake_mxfp8_head
    assert loaded.draft is not None and loaded.draft.draft_head is None
    # Padded vocab (16192 * 8 = 129536 != 129280) annotates MXFP8 head tensors as Opaque cleanly.
    assert lookup_partition(fake_mxfp8_values) == Opaque()
    assert lookup_partition(fake_mxfp8_scales) == Opaque()

    # Verify PreparedVocabularyProjection selects WidenedQuantizedProjection for FP32 target logits
    # and QuantizedProjection for BF16 draft logits when given a quantized head.
    created = []

    class _FakeQProj:
        def __init__(self, source, weight, output, **kw):
            created.append(("quantized", output.dtype, kw.get("activation_mode")))
            self.output = output

        def functional(self, **kw):
            return self

    monkeypatch.setattr("hyperflare_recipes.components.vocabulary.QuantizedProjection", _FakeQProj)
    src = torch.zeros((4, 5120), dtype=torch.bfloat16)
    target_proj = PreparedVocabularyProjection(
        src, fake_mxfp8_head,
        torch.zeros((4, 16192), dtype=torch.float32),
        torch.zeros((4, 16192), dtype=torch.float32),
        runtime=None, session=None, coordinator=None, name="target.head",
        activation_mode="auto", gather=False,
    )
    assert isinstance(target_proj.projection, WidenedQuantizedProjection)
    assert created[-1] == ("quantized", torch.bfloat16, "auto")

    draft_proj = PreparedVocabularyProjection(
        src, fake_mxfp8_head,
        torch.zeros((4, 16192), dtype=torch.bfloat16),
        torch.zeros((4, 16192), dtype=torch.bfloat16),
        runtime=None, session=None, coordinator=None, name="draft.head",
        activation_mode="auto", gather=False,
    )
    assert isinstance(draft_proj.projection, _FakeQProj)
    assert created[-1] == ("quantized", torch.bfloat16, "auto")


# ---------------------------------------------------------------------------
# 3. FLARE_SM89_P2P_KV_GATHER mode parsing + non-aliasing overlap buffers
# ---------------------------------------------------------------------------


def test_p2p_kv_gather_mode_parsing_and_sm89_auto_resolution(monkeypatch):
    dev = torch.device("cuda", 0)

    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR", raising=False)
    assert decoder._p2p_kv_gather_mode() == "auto"
    # Wave 3C: SM89 auto resolves to selective 'sync' with max_factor=1 (512 KiB layers only).
    monkeypatch.setattr(decoder, "is_sm89", lambda d: True)
    assert decoder._resolve_p2p_kv_gather_mode(device=dev) == "sync"
    assert decoder._p2p_kv_gather_enabled(device=dev) is True
    assert decoder._p2p_kv_gather_overlap_enabled(device=dev) is False
    assert decoder._p2p_kv_gather_max_factor(device=dev) == 1

    monkeypatch.setattr(decoder, "is_sm89", lambda d: False)
    assert decoder._resolve_p2p_kv_gather_mode(device=dev) == "sync"
    assert decoder._p2p_kv_gather_enabled(device=dev) is True
    assert decoder._p2p_kv_gather_overlap_enabled(device=dev) is False
    assert decoder._p2p_kv_gather_max_factor(device=dev) == 5

    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR", "2")
    monkeypatch.setattr(decoder, "is_sm89", lambda d: True)
    assert decoder._p2p_kv_gather_max_factor(device=dev) == 2
    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR", "0")
    with pytest.raises(ValueError, match="FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR"):
        decoder._p2p_kv_gather_max_factor(device=dev)
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR", raising=False)

    for raw, expected in (
        ("0", "0"),
        ("false", "0"),
        ("off", "0"),
        ("sync", "sync"),
        ("overlap", "overlap"),
        ("1", "sync"),
        ("true", "sync"),
        ("on", "sync"),
        ("yes", "sync"),
    ):
        monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", raw)
        assert decoder._p2p_kv_gather_mode() == expected
        monkeypatch.setattr(decoder, "is_sm89", lambda d: True)
        assert decoder._resolve_p2p_kv_gather_mode(device=dev) == expected
        assert decoder._p2p_kv_gather_enabled(device=dev) is (expected != "0")
        assert decoder._p2p_kv_gather_overlap_enabled(device=dev) is (expected == "overlap")

    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", "bogus")
    with pytest.raises(ValueError, match="FLARE_SM89_P2P_KV_GATHER"):
        decoder._p2p_kv_gather_mode()
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)


def test_p2p_kv_gather_overlap_allocates_distinct_non_aliasing_buffers_and_runs_parity(monkeypatch):
    """Verify FLARE_SM89_P2P_KV_GATHER=overlap uses distinct kv_cols_out_0 / kv_cols_out_1 and ConcurrentAllGather."""
    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", "overlap")
    monkeypatch.setattr(decoder, "is_sm89", lambda d: True)

    seen_ag_buffers: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    seen_cr_classes: list[tuple[str, type]] = []

    class FakeAllGather:
        def __init__(self, src, dst, *, name, **kw):
            self.src = src
            self.dst = dst
            self.name = name
            self.single = False
            self.roce = False
            self.plan = SimpleNamespace(tag=name)
            seen_ag_buffers.append((name, src, dst))

        def functional(self, **kw):
            return self

    class FakeConcurrentAllGather:
        def __init__(self, inner, *, workspace, session, parallel_plans, **kw):
            self.gather = inner
            seen_cr_classes.append((inner.name, "ConcurrentAllGather"))

        def functional(self, **kw):
            return self

    class FakeConcurrentOther:
        def __init__(self, inner, *, workspace, session, parallel_plans, **kw):
            self.gather = inner
            self.reduce = inner
            seen_cr_classes.append((inner.name, "Other"))

        def functional(self, **kw):
            return self

    monkeypatch.setattr(decoder, "PreparedAllGather", FakeAllGather)
    monkeypatch.setattr(decoder, "ConcurrentAllGather", FakeConcurrentAllGather)
    monkeypatch.setattr(decoder, "ConcurrentGatherShards", FakeConcurrentOther)
    monkeypatch.setattr(decoder, "ConcurrentReduceScatter", FakeConcurrentOther)
    monkeypatch.setattr(decoder, "PreparedGatherShards", FakeAllGather)
    monkeypatch.setattr(decoder, "PreparedReduceScatter", FakeAllGather)
    monkeypatch.setattr(decoder, "PreparedMHC", lambda *a, **kw: SimpleNamespace(plan=SimpleNamespace(tag="mhc"), functional=lambda: None))
    monkeypatch.setattr(decoder, "PreparedAttention", lambda *a, **kw: SimpleNamespace(
        kv_pack_cols=2560, plans=lambda: (SimpleNamespace(tag="attn"),),
    ))
    monkeypatch.setattr(decoder, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace(plan=SimpleNamespace(tag="proj"), functional=lambda **k: None))
    monkeypatch.setattr(decoder, "PreparedRouter", lambda *a, **kw: SimpleNamespace(plan=SimpleNamespace(tag="router"), functional=lambda **k: None))
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", lambda *a, **kw: SimpleNamespace(plan=SimpleNamespace(tag="exp"), functional=lambda **k: None))
    monkeypatch.setattr(decoder, "PreparedMLP", lambda *a, **kw: SimpleNamespace(
        up_projection=SimpleNamespace(plan=SimpleNamespace(tag="up")),
        down_projection=SimpleNamespace(plan=SimpleNamespace(tag="down")),
        activation_plan=None,
        functional=lambda **k: None,
    ))
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)

    tokens, world = 1024, 8
    scratch = decoder.Scratch.allocate(tokens, 1, world, torch.device("cpu"), candidate_tokens=128)
    meta = Metadata.allocate(tokens, 1, 8, torch.device("cpu"), max_query_tokens=tokens)
    pool = SimpleNamespace(
        config=SimpleNamespace(
            text={
                "rms_norm_eps": 1e-6,
                "hc_eps": 1e-6,
                "hc_sinkhorn_iters": 4,
                "scoring_func": "sqrtsoftplus",
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.0,
                "swiglu_limit": 10.0,
            }
        )
    )
    weights = SimpleNamespace(
        engram=None,
        attention={"qkv_a": None},
        residual={k: torch.zeros(1) for k in (
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
            "attn_norm.weight", "ffn_norm.weight",
        )},
        experts=SimpleNamespace(
            router=torch.zeros(1),
            correction=torch.zeros(1),
            vision_correction=None,
            experts=SimpleNamespace(plan=None),
            shared=SimpleNamespace(gate_up=None, down=None),
        ),
    )
    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR", "5")
    kv_rt = SimpleNamespace(world_size=8, max_batch_size=320, heads_per_rank=8, query_head_dim=64)
    examples = {}
    arena = ScratchArena("cpu", overlap=True)
    layer = decoder.PreparedLayer(
        2, weights, None, scratch, meta, pool, None,
        shard=TensorParallelShard(0, world), mode="prefill", runtime=object(),
        coordinator=None, session=None, name="layer2", workspace=arena,
        carry=True, defer_post=True, examples=examples,
        pipelined_ffn=True, pipelined_attn_hc=True, pipelined_attn="mla_wo",
        row_shard_dma=True, replicated_attention={"q_b_full": object(), "output_full": object(), "sink_full": object()},
        kv_runtime=kv_rt,
    )
    assert layer.p2p_kv_gather is True
    assert layer.p2p_kv_gather_overlap is True
    assert isinstance(layer.cr_kv_gather_0, FakeConcurrentAllGather)
    assert isinstance(layer.cr_kv_gather_1, FakeConcurrentAllGather)
    assert ("layer2.kv_gather.0", "ConcurrentAllGather") in seen_cr_classes
    assert ("layer2.kv_gather.1", "ConcurrentAllGather") in seen_cr_classes

    kv_entries = {name: (src, dst) for name, src, dst in seen_ag_buffers if ".kv_gather." in name}
    assert set(kv_entries) == {"layer2.kv_gather.0", "layer2.kv_gather.1"}
    in0, out0 = kv_entries["layer2.kv_gather.0"]
    in1, out1 = kv_entries["layer2.kv_gather.1"]
    assert in0.data_ptr() != in1.data_ptr()
    assert out0.data_ptr() != out1.data_ptr()
    assert out0.shape == out1.shape == (64 * 5, 512 * world)

    # Also verify full-attention layer (kv_pack_cols=512, kv_factor=1) uses disjoint in/out slices.
    seen_ag_buffers.clear()
    seen_cr_classes.clear()
    monkeypatch.setattr(decoder, "PreparedAttention", lambda *a, **kw: SimpleNamespace(
        kv_pack_cols=512, plans=lambda: (SimpleNamespace(tag="attn"),),
    ))
    layer_full = decoder.PreparedLayer(
        3, weights, None, scratch, meta, pool, None,
        shard=TensorParallelShard(0, world), mode="prefill", runtime=object(),
        coordinator=None, session=None, name="layer3", workspace=arena,
        carry=True, defer_post=True, examples=examples,
        pipelined_ffn=True, pipelined_attn_hc=True, pipelined_attn="full",
        row_shard_dma=True, replicated_attention={"q_b_full": object(), "output_full": object(), "sink_full": object()},
        kv_runtime=kv_rt,
    )
    assert layer_full.p2p_kv_gather is True and layer_full.p2p_kv_gather_overlap is True
    assert isinstance(layer_full.cr_kv_gather_0, FakeConcurrentAllGather)
    assert isinstance(layer_full.cr_kv_gather_1, FakeConcurrentAllGather)
    kv_full_entries = {name: (src, dst) for name, src, dst in seen_ag_buffers if ".kv_gather." in name}
    fin0, fout0 = kv_full_entries["layer3.kv_gather.0"]
    fin1, fout1 = kv_full_entries["layer3.kv_gather.1"]
    assert fin0.data_ptr() != fin1.data_ptr()
    assert fout0.data_ptr() != fout1.data_ptr()
    assert fout0.shape == fout1.shape == (64, 512 * world)

    # Verify _start_kv_gather / _finish_kv_gather produces exact transpose parity with sync _gather_kv_shard.
    st, kv_cols = 64, 2560
    half = st * world
    layer_exec = object.__new__(decoder.PreparedLayer)
    layer_exec.p2p_kv_gather = True
    layer_exec.p2p_kv_gather_overlap = True
    layer_exec.shard_tokens = st
    layer_exec.half_tokens = half
    layer_exec.world_size = world

    # Simulate rank-r holding shard_r = base + r.
    per_rank = [torch.randn((st, kv_cols), dtype=torch.bfloat16) for _ in range(world)]
    expected_full = torch.cat(per_rank, dim=0)

    def _sim_allgather(send):
        factor = kv_cols // 512
        return torch.cat([r.view(st * factor, 512) for r in per_rank], dim=1)

    cr_mock = SimpleNamespace(
        gather=SimpleNamespace(single=False),
        start=lambda src, **kw: SimpleNamespace(output=_sim_allgather(src)),
        finish=lambda pending, dep: pending.output,
    )
    pending = layer_exec._start_kv_gather(cr_mock, per_rank[0])
    actual_full = layer_exec._finish_kv_gather(cr_mock, pending, per_rank[0], kv_cols=kv_cols)
    assert torch.equal(actual_full, expected_full)


# ---------------------------------------------------------------------------
# 4. FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS threshold & decode/verify wiring
# ---------------------------------------------------------------------------


def test_engram_allgather_min_tokens_threshold_logic_and_decode_selection(monkeypatch):
    # Default 64 on SM89 TP8; 512 on all other topologies.
    monkeypatch.delenv("FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS", raising=False)
    assert ds_engram.engram_allgather_min_tokens(world_size=8, sm89=True) == 64
    assert ds_engram.engram_allgather_min_tokens(world_size=4, sm89=True) == 512
    assert ds_engram.engram_allgather_min_tokens(world_size=8, sm89=False) == 512
    assert ds_engram.engram_allgather_min_tokens(world_size=4, sm89=False) == 512

    # Env override to 512 reverts SM89 TP8 decode/verify to W2C behavior.
    monkeypatch.setenv("FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS", "512")
    assert ds_engram.engram_allgather_min_tokens(world_size=8, sm89=True) == 512
    monkeypatch.setenv("FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS", "32")
    assert ds_engram.engram_allgather_min_tokens(world_size=8, sm89=True) == 32
    monkeypatch.setenv("FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS", "auto")
    assert ds_engram.engram_allgather_min_tokens(world_size=8, sm89=True) == 64

    for bad in ("0", "-1", "abc"):
        monkeypatch.setenv("FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS", bad)
        with pytest.raises(ValueError, match="FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS"):
            ds_engram.engram_allgather_min_tokens(world_size=8, sm89=True)
    monkeypatch.delenv("FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS", raising=False)

    # Verify PreparedEngram selects PreparedAllGather over gather_runtime (DmaAllReduce) for
    # SM89 TP8 decode/verify tokens >= 64, and PreparedChunkedAllReduce over runtime for tokens < 64
    # or when FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS=512.
    class FakeDma:
        world_size = 8
        shard_capacity = 2_621_440  # 2.5 MiB (chunk=4096 SM89 TP8)
        max_bytes = 20_971_520      # 20 MiB

        def should_all_gather(self, t):
            return t.numel() * t.element_size() <= self.shard_capacity

    monkeypatch.setattr(pcie, "DmaAllReduce", FakeDma)
    monkeypatch.setattr(ds_engram, "is_sm89", lambda dev: True)
    monkeypatch.setattr(ds_engram, "PreparedEngramLookup", lambda *a, **kw: SimpleNamespace(functional=lambda **k: object()))
    monkeypatch.setattr(ds_engram, "QuantizedProjection", lambda src, w, dst, **kw: SimpleNamespace(weight=w, functional=lambda **k: SimpleNamespace(weight=w)))
    monkeypatch.setattr(ds_engram, "PreparedAllGather", lambda src, dst, *, runtime, **kw: SimpleNamespace(runtime=runtime, src_shape=tuple(src.shape), dst_shape=tuple(dst.shape), functional=lambda **k: None))
    monkeypatch.setattr(ds_engram, "PreparedChunkedAllReduce", lambda src, dst, *, runtime, **kw: SimpleNamespace(runtime=runtime, functional=lambda **k: None))
    monkeypatch.setattr(ds_engram.hyperconnection, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(ds_engram.hyperconnection, "plan", lambda caps, **kw: SimpleNamespace(request=lambda **rkw: SimpleNamespace(**rkw)))
    monkeypatch.setattr(ds_engram, "declare", lambda *a, **kw: None)

    ar_rt = object()
    dma_rt = FakeDma()
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))

    def _build(tokens: int, *, env_min: str | None = None):
        if env_min is None:
            monkeypatch.delenv("FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS", raising=False)
        else:
            monkeypatch.setenv("FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS", env_min)
        tables = SimpleNamespace(
            shard=TensorParallelShard(0, 8),
            columns=torch.arange(768, dtype=torch.int64),
            inputs={1: SimpleNamespace(hashes=torch.zeros((tokens, 3), dtype=torch.int64))},
            token_map=(),
            geometry=SimpleNamespace(),
            readiness_runtime=None,
        )
        scratch = ds_engram.EngramScratch.allocate(tokens, "cpu", world=8)
        meta = Metadata.allocate(tokens, 1, 2, "cpu", max_query_tokens=tokens)
        w_full = object()
        w_local = object()
        eng = ds_engram.PreparedEngram(
            1,
            {"projection": w_local, "projection_full": w_full, "weight": torch.ones(5120, dtype=torch.float32)},
            tables,
            torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16),
            torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16),
            meta,
            pool,
            scratch=scratch,
            session=None,
            name="dec.layer1.engram",
            workspace=None,
            runtime=ar_rt,
            gather_runtime=dma_rt,
        )
        return eng, w_full, w_local

    # tokens=128 (C=32 verify) -> AllGather on dma_rt + projection_full!
    eng128, w_full, _ = _build(128)
    assert eng128.use_all_gather is True
    assert eng128.reduce is None
    assert len(eng128.gather_parts) == 1
    assert eng128.gather_parts[0].runtime is dma_rt
    assert eng128.gather_parts[0].src_shape == (128, 768)
    assert eng128.gather_parts[0].dst_shape == (8, 128, 768)
    assert eng128.projection.weight is w_full

    # tokens=64 (boundary) -> AllGather on dma_rt + projection_full!
    eng64, w_full64, _ = _build(64)
    assert eng64.use_all_gather is True
    assert eng64.projection.weight is w_full64

    # tokens=32 (< 64) -> legacy chunked AllReduce on ar_rt + local projection!
    eng32, _, w_local32 = _build(32)
    assert eng32.use_all_gather is False
    assert eng32.reduce is not None and eng32.reduce.runtime is ar_rt
    assert eng32.projection.weight is w_local32

    # tokens=128 with FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS=512 -> reverts to W2C chunked AllReduce!
    eng128_w2c, _, w_local_w2c = _build(128, env_min="512")
    assert eng128_w2c.use_all_gather is False
    assert eng128_w2c.reduce is not None and eng128_w2c.reduce.runtime is ar_rt
    assert eng128_w2c.projection.weight is w_local_w2c
    monkeypatch.delenv("FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS", raising=False)


# ---------------------------------------------------------------------------
# 5. prefill_chunk_size=8192 SM89 TP8 readiness audit checks
# ---------------------------------------------------------------------------


def test_sm89_tp8_prefill_chunk_8192_readiness_with_vision_on(monkeypatch):
    ckpt = recipe.RECIPE.checkpoints[1]
    gpus = _sm89_gpus(8)
    params = replace(
        recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=8192,
        vocabulary_parallel_sampling=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        mla_compute_mode="auto",
        draft_quantization=replace(
            recipe.RECIPE.parameters.draft_quantization,
            draft_head_quantization="mxfp8",
            markov_head_quantization="fp8",
        ),
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        vision=replace(recipe.RECIPE.parameters.vision, image_concurrency=4),
    )

    plan = planning.plan(recipe.RECIPE, ckpt, gpus, parameters=params, reserve_bytes=0)
    assert plan.fits
    assert plan.world_size == 8
    assert plan.prefill_chunk == 8192
    assert plan.headroom_bytes == 4096 * (128 << 10)  # 512 MiB (base 1 GiB reserved via _TUNING_GROWTH_BYTES)
    assert plan.pages >= plan.minimum_pages

    cfg = bootstrap.PreparationConfig(parameters=plan.parameters, devices=tuple(range(8)))
    assert cfg.image_concurrency == 4
    assert cfg.prefill_capacities == (256, 512, 1024, 2048, 4096, 6144, 8192)
    assert all(cap % 512 == 0 for cap in cfg.prefill_capacities if cap >= 1024)
    assert bootstrap._prefill_dma_tokens(cfg) == 4096
    assert cfg.pcie_all_reduce_tokens == 640

    # Verify _kv_gather_runtime skips allocation when SM89 auto resolves to CE-DMA ('0'),
    # and sizes to max_rows=2560, columns=4096 when FLARE_SM89_P2P_KV_GATHER='overlap'.
    ag_calls = []
    monkeypatch.setattr(
        bootstrap,
        "create_all_gather_runtime",
        lambda group, dev, *, max_rows, columns, ipc=None: ag_calls.append((max_rows, columns)) or f"kv_{max_rows}_{columns}",
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(multi_processor_count=114))
    monkeypatch.setattr(decoder, "is_sm89", lambda dev: True)
    coord = SimpleNamespace(spans_hosts=False)
    storage = SimpleNamespace(peer_storage="ipc")

    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR", raising=False)
    # Wave 3C: SM89 auto allocates selective 512-row (max_factor=1) DCP channel (5x smaller IPC buffer).
    kv_rt_auto = bootstrap._kv_gather_runtime(cfg, None, torch.device("cuda", 0), coordinator=coord, core_storage=storage)
    assert kv_rt_auto == "kv_512_4096"
    assert ag_calls == [(512, 4096)]

    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", "0")
    assert bootstrap._kv_gather_runtime(cfg, None, torch.device("cuda", 0), coordinator=coord, core_storage=storage) is None

    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", "overlap")
    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR", "5")
    kv_rt = bootstrap._kv_gather_runtime(cfg, None, torch.device("cuda", 0), coordinator=coord, core_storage=storage)
    assert kv_rt == "kv_2560_4096"
    assert ag_calls == [(512, 4096), (2560, 4096)]
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)
    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR", raising=False)
