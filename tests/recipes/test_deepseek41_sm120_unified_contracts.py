# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU SM120 unified baseline contract suite for DeepSeek-V4.1.

Covers (strictly offline on CPU with ``CUDA_VISIBLE_DEVICES=""``):
1. P0-1: SM120 ``#682``/``#734`` persistent post-attention decode fail-closed gate
   in BOTH ``inspect_persistent_decode_layer()`` and ``PreparedLayer.__init__``
   (``_can_try_persistent``) whenever ANY of ``lora_overlay``, ``dynamic_steering``,
   ``router_bias``, ``observatory``, or ``untrusted_spans`` is set — while keeping
   persistent decode active on non-overlay cores and unadapted layers.
2. P0-2: ``PreparationConfig`` rejects ``--global-kv-tap-checkpoint`` when
   ``dcp_enabled=True`` (``--dcp`` / ``--dcp-degree > 1``).
3. P0-4: 8x SM120 ``(12, 0)`` devices produce ``is_sm89 == False`` across both
   ``PreparationConfig`` and ``DeepSeek41Parameters.resolve_policy`` (never
   misclassified as SM89 TP8 by ``len(devices) == 8``).
4. Vision ALWAYS ON invariant across DeepSeek-V4.1 default config, bootstrap,
   DCP superpages (``page_tokens == 128 * dcp_degree``, ``replicated == False``),
   and contract preparation alongside overlay core parameters.
5. SM120 ``(12, 0)`` capability handling in ``persistent_decode.py`` and
   ``DecodeFusionPolicy``, plus TP=3 rotated ``oa=2048/3072`` persistent scratch
   layout uniformity.
6. ``#569`` in-place Engram overlay guard, ``staged._decoder_has_runtime_overlays``,
   ``#599`` ``steer_shared_expert(..., addend=...)`` reconciliation, and ``#698``
   public ``b12x.preparation.get_active_sm_count`` AST hygiene.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from ignition.preparation.execution import GraphSignature
from ignition.parameters import ParameterContext

from hyperflare_recipes.components import persistent_decode as pd_mod
from hyperflare_recipes.components.overlay_spec import LoraOverlayConfig
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.persistent_decode import (
    PersistentDecodeSpec,
    _compute_scratch_layout,
    _scratch_layout_key,
    inspect_persistent_decode_layer,
)
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.deepseek41 import (
    bootstrap,
    contract as ds41_contract,
    decoder as ds41_decoder,
    recipe as ds41_recipe,
    staged as ds41_staged,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy


def _sample_text_config() -> dict:
    return {
        "hidden_size": 5120,
        "num_experts_per_tok": 6,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "rms_norm_eps": 1e-20,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "swiglu_limit": 10.0,
        "o_groups": 8,
    }


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting a synthetic CUDA device for offline contract tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, cuda_index: int = 0):
        tensor = torch.Tensor._make_subclass(cls, data, require_grad=False)
        tensor._fake_device = torch.device("cuda", int(cuda_index))
        return tensor

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return self._fake_device

    def permute(self, *dims):
        return _FakeCudaTensor(
            torch.Tensor.permute(self.as_subclass(torch.Tensor), *dims),
            self._fake_device.index,
        )

    def contiguous(self, *args, **kwargs):
        return _FakeCudaTensor(
            torch.Tensor.contiguous(self.as_subclass(torch.Tensor), *args, **kwargs),
            self._fake_device.index,
        )


def _fake_cuda(shape: tuple[int, ...], dtype: torch.dtype, *, cuda_index: int = 0) -> _FakeCudaTensor:
    return _FakeCudaTensor(torch.zeros(shape, dtype=dtype), cuda_index=cuda_index)


def _fake_wo_a_values(
    local_groups: int, rank_dim: int, group_width: int, *, cuda_index: int = 0
) -> _FakeCudaTensor:
    phys = torch.zeros((local_groups, rank_dim, group_width), dtype=torch.float8_e4m3fn)
    return _FakeCudaTensor(phys.permute(1, 2, 0), cuda_index=cuda_index)


def _fake_scale_mma(rows: int, cols: int, groups: int = 1, *, cuda_index: int = 0) -> _FakeCudaTensor:
    mt = (rows + 127) // 128
    kt = (cols + 127) // 128
    phys = torch.zeros((groups, mt, kt, 32, 4, 4), dtype=torch.uint8)
    return _FakeCudaTensor(phys.permute(3, 4, 1, 5, 2, 0), cuda_index=cuda_index)


def _make_passing_w4a8_weights(
    *,
    hidden: int = 5120,
    inter_local: int = 576,
    shared_inter: int = 576,
    num_experts: int = 32,
    local_groups: int = 8,
    rank_dim: int = 1024,
    group_width: int = 4096,
    cuda_index: int = 0,
):
    wo_a = SimpleNamespace(
        values=_fake_wo_a_values(local_groups, rank_dim, group_width, cuda_index=cuda_index),
        scale_mma=_fake_scale_mma(rank_dim, group_width, local_groups, cuda_index=cuda_index),
    )
    wo_b = SimpleNamespace(
        values=_fake_cuda((hidden, local_groups * rank_dim), torch.float8_e4m3fn, cuda_index=cuda_index),
        scale_mma=_fake_scale_mma(hidden, local_groups * rank_dim, 1, cuda_index=cuda_index),
    )
    out_w = SimpleNamespace(
        wo_a=wo_a,
        wo_b=wo_b,
        groups=local_groups,
        rank=rank_dim,
        group_width=group_width,
    )
    sh_gu_weight = SimpleNamespace(
        values=_fake_cuda((2 * shared_inter, hidden), torch.float8_e4m3fn, cuda_index=cuda_index),
        scale_mma=_fake_scale_mma(2 * shared_inter, hidden, 1, cuda_index=cuda_index),
    )
    sh_dn_weight = SimpleNamespace(
        values=_fake_cuda((hidden, shared_inter), torch.float8_e4m3fn, cuda_index=cuda_index),
        scale_mma=_fake_scale_mma(hidden, shared_inter, 1, cuda_index=cuda_index),
    )
    shared = MLPWeights(
        gate_up=MXFP8LinearWeight(sh_gu_weight, hidden, hidden, 2 * shared_inter),
        down=MXFP8LinearWeight(sh_dn_weight, shared_inter, shared_inter, hidden),
    )
    rep_val = SimpleNamespace(
        source_format="fp4_e8m0_k32",
        w13_layout="w31",
        intermediate_size=inter_local,
        num_experts=num_experts,
        hidden_size=hidden,
        n64_repack=(inter_local % 128 == 64),
        weight_pack="canonical_presplit",
        w13_rp=_fake_cuda((num_experts, 2 * inter_local, hidden // 2), torch.uint8, cuda_index=cuda_index),
        w2_rp=_fake_cuda((num_experts, hidden, inter_local // 2), torch.uint8, cuda_index=cuda_index),
        w13_sfb=_fake_cuda((num_experts, 2 * inter_local, hidden // 32), torch.uint8, cuda_index=cuda_index),
        w2_sfb=_fake_cuda((num_experts, hidden, inter_local // 32), torch.uint8, cuda_index=cuda_index),
    )
    experts_impl = SimpleNamespace(
        representation=SimpleNamespace(quant_mode="w4a8_mx", value=rep_val),
        activation="silu",
        w1_alphas=_fake_cuda((num_experts,), torch.float32, cuda_index=cuda_index),
        w2_alphas=_fake_cuda((num_experts,), torch.float32, cuda_index=cuda_index),
        nvfp4_csf=None,
        _is_offloaded_layer_scales=False,
    )
    experts_container = SimpleNamespace(
        hot_map=None,
        experts=experts_impl,
        shared=shared,
        router=_fake_cuda((num_experts, hidden), torch.bfloat16, cuda_index=cuda_index),
        correction=_fake_cuda((num_experts,), torch.float32, cuda_index=cuda_index),
        vision_correction=_fake_cuda((num_experts,), torch.float32, cuda_index=cuda_index),
    )
    residual = {
        "attn_norm.weight": _fake_cuda((hidden,), torch.bfloat16, cuda_index=cuda_index),
        "ffn_norm.weight": _fake_cuda((hidden,), torch.bfloat16, cuda_index=cuda_index),
        "hc_attn_fn": _fake_cuda((24, 4 * hidden), torch.float32, cuda_index=cuda_index),
        "hc_attn_scale": _fake_cuda((3,), torch.float32, cuda_index=cuda_index),
        "hc_attn_base": _fake_cuda((24,), torch.float32, cuda_index=cuda_index),
        "hc_ffn_fn": _fake_cuda((24, 4 * hidden), torch.float32, cuda_index=cuda_index),
        "hc_ffn_scale": _fake_cuda((3,), torch.float32, cuda_index=cuda_index),
        "hc_ffn_base": _fake_cuda((24,), torch.float32, cuda_index=cuda_index),
    }
    return SimpleNamespace(
        attention={"output": out_w},
        experts=experts_container,
        residual=residual,
    )


def _stub_prepared_layer_env(monkeypatch, *, sm120_persistent: bool = True, engram_inplace: bool = False):
    """Patch PreparedLayer heavy components for pure-CPU constructor contract tests."""

    class _Component:
        plan = object()
        up_projection = SimpleNamespace(plan=object())
        activation_plan = object()
        down_projection = SimpleNamespace(plan=object())
        row_shard = object()
        supports_inplace_mix = engram_inplace

        def functional(self, **kwargs):
            return self

    def _make_component(*args, **kwargs):
        return _Component()

    for attr in (
        "PreparedMHC",
        "PreparedAttention",
        "PreparedAllReduce",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedRoutedExperts",
        "PreparedMLP",
        "PreparedMHCPost",
        "PreparedEngram",
        "ConcurrentSharedExpert",
    ):
        monkeypatch.setattr(ds41_decoder, attr, _make_component)
    monkeypatch.setattr(ds41_decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(ds41_decoder, "register_finalizer", lambda *args, **kwargs: None)

    inspect_calls: list[dict] = []

    class _StubPersistentDecode:
        def __init__(self, spec, tensors, **kwargs):
            self.spec = spec
            self.tensors = tensors
            self.kwargs = kwargs
            self.declared = False

        def declare_plans(self, *args, **kwargs):
            self.declared = True

    def _fake_inspect(weights, **kwargs):
        inspect_calls.append(kwargs)
        if any(
            kwargs.get(field) is not None
            for field in (
                "lora_overlay",
                "dynamic_steering",
                "router_bias",
                "observatory",
                "untrusted_spans",
            )
        ):
            return None
        return (SimpleNamespace(backend="w4a8"), {}, None)

    monkeypatch.setattr(ds41_decoder, "inspect_persistent_decode_layer", _fake_inspect)
    monkeypatch.setattr(ds41_decoder, "PreparedPersistentDecodeLayer", _StubPersistentDecode)

    policy = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
        is_sm121=False,
        is_sm89=False,
    )
    if not sm120_persistent:
        policy = replace(policy, decode=replace(policy.decode, persistent_decode=False))
    return policy, inspect_calls


# ---------------------------------------------------------------------------
# 1. P0-1: SM120 #682/#734 persistent decode vs runtime overlays/observatory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overlay_kwarg",
    [
        "lora_overlay",
        "dynamic_steering",
        "router_bias",
        "observatory",
        "untrusted_spans",
    ],
)
def test_p0_1_inspect_persistent_decode_layer_rejects_any_runtime_overlay(monkeypatch, overlay_kwarg: str):
    cfg = _sample_text_config()
    shard = TensorParallelShard(0, 1)
    cuda0 = torch.device("cuda:0")
    weights = _make_passing_w4a8_weights(inter_local=576, shared_inter=576)

    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev: 188)
    monkeypatch.setattr(pd_mod, "_inspect_trellismx_p8", lambda *_a, **_kw: None)

    common = dict(
        text_config=cfg,
        shard=shard,
        tokens=16,
        mode="decode",
        runtime=None,
        device=cuda0,
    )
    # Passing SM120 baseline when all 5 overlay/observatory arguments are None.
    baseline = inspect_persistent_decode_layer(
        weights,
        **common,
        lora_overlay=None,
        dynamic_steering=None,
        router_bias=None,
        observatory=None,
        untrusted_spans=None,
    )
    assert baseline is not None
    assert baseline[0].backend == "w4a8"

    # Setting ANY ONE of the 5 runtime overlay/observatory arguments MUST fail closed to None.
    assert inspect_persistent_decode_layer(weights, **common, **{overlay_kwarg: object()}) is None


@pytest.mark.parametrize(
    "overlay_kind",
    [
        "none",
        "unadapted_lora_layer",
        "lora_overlay",
        "dynamic_steering",
        "router_bias",
        "observatory",
        "untrusted_spans",
    ],
)
def test_p0_1_prepared_layer_can_try_persistent_gates_all_five_overlays_and_keeps_unadapted_layers(
    monkeypatch, overlay_kind: str
):
    policy, inspect_calls = _stub_prepared_layer_env(monkeypatch, sm120_persistent=True)
    assert policy.decode.persistent_decode is True

    rows = 16
    scratch = ds41_decoder.Scratch.allocate(rows, 1, 4, "meta")
    text = _sample_text_config()
    weights = SimpleNamespace(
        engram=None,
        attention=None,
        residual={"hc_attn_fn": torch.empty((24, 4 * 5120), dtype=torch.bfloat16, device="meta")},
        experts=SimpleNamespace(
            vision_correction=None,
            router=None,
            correction=None,
            experts=None,
            shared=None,
        ),
    )
    metadata = SimpleNamespace(token_ids=torch.empty(rows, device="meta"))
    pool = SimpleNamespace(config=SimpleNamespace(text=text))

    overlay_kwargs: dict[str, object] = {}
    layer_idx = 3
    if overlay_kind == "unadapted_lora_layer":
        # LoRA bound only to layers 30..37 -> layer 3 stays unadapted and keeps persistent decode!
        overlay_kwargs["lora_overlay"] = SimpleNamespace(
            config=LoraOverlayConfig(slots=4, max_rank=64, layer_start=30, layer_end=37)
        )
    elif overlay_kind == "lora_overlay":
        overlay_kwargs["lora_overlay"] = SimpleNamespace(
            config=LoraOverlayConfig(slots=4, max_rank=64, layer_start=0, layer_end=39)
        )
    elif overlay_kind == "dynamic_steering":
        overlay_kwargs["dynamic_steering"] = object()
    elif overlay_kind == "router_bias":
        overlay_kwargs["router_bias"] = object()
    elif overlay_kind == "observatory":
        overlay_kwargs["observatory"] = object()
    elif overlay_kind == "untrusted_spans":
        overlay_kwargs["untrusted_spans"] = object()

    layer = ds41_decoder.PreparedLayer(
        layer_idx,
        weights,
        None,
        scratch,
        metadata,
        pool,
        None,
        shard=SimpleNamespace(world_size=4, rank=0),
        mode="decode",
        runtime=None,
        coordinator=None,
        session=object(),
        name=f"layer{layer_idx}",
        workspace=SimpleNamespace(overlap=False),
        carry=False,
        defer_post=True,
        policy=policy,
        **overlay_kwargs,
    )

    if overlay_kind in ("none", "unadapted_lora_layer"):
        assert layer.persistent_decode is not None, f"expected persistent_decode active for {overlay_kind}"
        assert len(inspect_calls) == 1
        assert inspect_calls[0]["lora_overlay"] is None
        assert inspect_calls[0]["dynamic_steering"] is None
        assert inspect_calls[0]["router_bias"] is None
        assert inspect_calls[0]["observatory"] is None
        assert inspect_calls[0]["untrusted_spans"] is None
    else:
        assert layer.persistent_decode is None, f"expected persistent_decode disabled for {overlay_kind}"
        assert inspect_calls == [], f"_can_try_persistent should short-circuit before inspect for {overlay_kind}"


def test_p0_1_persistent_decode_overlay_guards_present_in_source():
    pd_src = Path(pd_mod.__file__).read_text(encoding="utf-8")
    dec_src = Path(ds41_decoder.__file__).read_text(encoding="utf-8")
    for field in ("lora_overlay", "dynamic_steering", "router_bias", "observatory", "untrusted_spans"):
        assert f"{field} is not None" in pd_src, f"missing {field} fail-closed guard in persistent_decode.py"
        assert f"and self.{field} is None" in dec_src, f"missing self.{field} guard in decoder.py _can_try_persistent"


# ---------------------------------------------------------------------------
# 2. P0-2: PreparationConfig rejects --global-kv-tap-checkpoint with --dcp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("devices", "param_overrides"),
    [
        ((0, 1, 2, 3), {"dcp": True}),
        ((0, 1, 2, 3), {"dcp": True, "dcp_degree": 4}),
        ((0, 1, 2), {"dcp": True, "dcp_degree": 3}),
        ((0, 1), {"dcp_degree": 2}),
    ],
)
def test_p0_2_preparation_config_rejects_global_kv_tap_with_dcp(devices, param_overrides):
    params = replace(
        ds41_recipe.RECIPE.parameters,
        global_kv_tap_checkpoint="/nonexistent/tap.safetensors",
        **param_overrides,
    )
    assert params.dcp_enabled is True
    with pytest.raises(ValueError, match="--global-kv-tap-checkpoint is not yet supported with --dcp"):
        bootstrap.PreparationConfig(
            parameters=params,
            devices=devices,
            preparation_capabilities=((12, 0),) * len(devices),
        )


def test_p0_2_preparation_config_exposes_dcp_enabled_and_superpage_tokens():
    params = replace(ds41_recipe.RECIPE.parameters, dcp=True, dcp_degree=4)
    cfg = bootstrap.PreparationConfig(
        parameters=params,
        devices=(0, 1, 2, 3),
        preparation_capabilities=((12, 0),) * 4,
    )
    assert cfg.dcp is True
    assert cfg.dcp_enabled is True
    assert cfg.dcp_degree == 4
    assert cfg.page_tokens == 512


# ---------------------------------------------------------------------------
# 3. P0-4: 8x SM120 (12, 0) devices are NOT misclassified as SM89
# ---------------------------------------------------------------------------


def test_p0_4_eight_sm120_devices_are_not_misclassified_as_sm89():
    sm120_caps = ((12, 0),) * 8
    sm89_caps = ((8, 9),) * 8
    base_params = replace(ds41_recipe.RECIPE.parameters, mla_compute_mode="auto")

    cfg_sm120 = bootstrap.PreparationConfig(
        parameters=base_params,
        devices=tuple(range(8)),
        preparation_capabilities=sm120_caps,
    )
    assert cfg_sm120.policy is not None
    # SM89-specific policy flags MUST stay False on 8x SM120.
    assert cfg_sm120.policy.memory.shared_vision_slab is False
    assert cfg_sm120.policy.memory.scratch_pool_split == 0
    assert cfg_sm120.policy.decode.defer_aux_mhc is False
    assert cfg_sm120.policy.prefill.packed_prefill_max_tokens is None

    # 8x SM120 must NOT trigger the SM89-only mla_compute_mode="auto" guard.
    cfg_sm120_bf16_mla = bootstrap.PreparationConfig(
        parameters=replace(ds41_recipe.RECIPE.parameters, mla_compute_mode="bf16"),
        devices=tuple(range(8)),
        preparation_capabilities=sm120_caps,
    )
    assert cfg_sm120_bf16_mla.mla_compute_mode == "bf16"
    assert cfg_sm120_bf16_mla.policy.memory.shared_vision_slab is False

    # Contrast: 8x SM89 (8, 9) devices DO resolve as SM89.
    cfg_sm89 = bootstrap.PreparationConfig(
        parameters=base_params,
        devices=tuple(range(8)),
        preparation_capabilities=sm89_caps,
    )
    assert cfg_sm89.policy is not None
    assert cfg_sm89.policy.memory.shared_vision_slab is True
    assert cfg_sm89.policy.memory.scratch_pool_split == 8
    assert cfg_sm89.policy.decode.defer_aux_mhc is True
    assert cfg_sm89.policy.prefill.packed_prefill_max_tokens == 2048

    # DeepSeek41Parameters.resolve_policy with 8x (12, 0) GPUs vs 8x (8, 9) GPUs.
    sm120_gpus = tuple(
        SimpleNamespace(index=i, capability=(12, 0), total_bytes=96 << 30, host=None) for i in range(8)
    )
    sm89_gpus = tuple(
        SimpleNamespace(index=i, capability=(8, 9), total_bytes=24 << 30, host=None) for i in range(8)
    )
    ctx_sm120 = ParameterContext(checkpoint=Path("/nonexistent"), gpus=sm120_gpus, world_size=8)
    ctx_sm89 = ParameterContext(checkpoint=Path("/nonexistent"), gpus=sm89_gpus, world_size=8)

    pol_sm120 = ds41_recipe.RECIPE.parameters.resolve_policy(ctx_sm120, world_size=8, trellismx=False)
    pol_sm89 = ds41_recipe.RECIPE.parameters.resolve_policy(ctx_sm89, world_size=8, trellismx=False)
    assert pol_sm120.memory.shared_vision_slab is False
    assert pol_sm120.decode.defer_aux_mhc is False
    assert pol_sm89.memory.shared_vision_slab is True
    assert pol_sm89.decode.defer_aux_mhc is True


# ---------------------------------------------------------------------------
# 4. Vision ALWAYS ON invariant across DS41 config, DCP, and contract
# ---------------------------------------------------------------------------


def test_vision_always_on_across_default_config_dcp_and_contract():
    default_params = ds41_recipe.RECIPE.parameters
    assert default_params.vision is not None and default_params.vision.language_model_only is False

    cfg_default = bootstrap.PreparationConfig(
        parameters=default_params,
        devices=(0, 1, 2, 3),
        preparation_capabilities=((12, 0),) * 4,
    )
    assert cfg_default.language_model_only is False
    assert cfg_default.image_concurrency == 4

    # DCP keeps Vision resident alongside superpage sizing.
    cfg_dcp = bootstrap.PreparationConfig(
        parameters=replace(default_params, dcp=True, dcp_degree=4),
        devices=(0, 1, 2, 3),
        preparation_capabilities=((12, 0),) * 4,
    )
    assert cfg_dcp.language_model_only is False
    assert cfg_dcp.image_concurrency == 4
    assert cfg_dcp.page_tokens == 512

    # Contract preparation preserves VISION + DCP replicated=False + overlay core_parameters.
    class _MockLayout:
        row_bytes = 64

        @staticmethod
        def region(name):
            assert name == "consumed_tokens"
            return SimpleNamespace(offset=0, nbytes=8)

    ratios = [2] * 20 + [1] * 20
    pages = {
        "layer2.latent_page": torch.empty((4, 128, 288), dtype=torch.uint8),
        "layer20.latent_page": torch.empty((4, 128, 288), dtype=torch.uint8),
    }
    buffers = {
        "state_pool": torch.empty((4, 64), dtype=torch.uint8),
        "request_pending_token": torch.empty((4,), dtype=torch.int64),
        "page_tables": torch.empty((4, 8), dtype=torch.int32),
        "cache.layer2.latent_page": pages["layer2.latent_page"],
        "cache.layer20.latent_page": pages["layer20.latent_page"],
    }
    pool = SimpleNamespace(
        pages=pages,
        config=SimpleNamespace(text={"compress_ratios": ratios}),
        layout=_MockLayout(),
    )
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("request_state_rows",)),
        "vision1": GraphSignature("vision", 1, 1, ("image_pixels",)),
    }
    contract = ds41_contract.prepare(
        sigs,
        buffers,
        pool,
        image_slots=4,
        page_tokens=512,
        draft_lag=0,
        dcp_degree=4,
        lora_slots=4,
        steering_profiles=2,
        router_bias_profiles=2,
    )
    assert contract["cache"]["page_tokens"] == 512
    assert contract["vision"]["feature_slots"] == 4
    assert contract["frontend"] == ds41_contract.VISION_FRONTEND
    paged_regions = [
        r for r in contract["cache"]["regions"] if r["storage"]["buffer"].startswith("cache.")
    ]
    assert len(paged_regions) == 2
    assert all(r["replicated"] is False for r in paged_regions)
    param_names = {p["name"] for p in contract["core_parameters"]}
    assert {"lora_slot", "lora_scale", "span_lora_slot", "span_lora_scale", "steer_profile", "router_profile"} <= param_names

    # Static source check: zero vision-disable flags in deepseek41 recipe tree.
    ds41_dir = Path(ds41_recipe.__file__).parent
    forbidden_tokens = ("VISION" + "=off", "--no-" + "vision", "disable_" + "vision")
    for py_file in sorted(ds41_dir.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        for forbidden in forbidden_tokens:
            assert forbidden not in src, f"forbidden vision-disable token {forbidden!r} found in {py_file.name}"
    assert "include_vision=True" in Path(ds41_recipe.__file__).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. SM120 (12, 0) capability handling & TP=3 rotated oa=2048/3072 uniformity
# ---------------------------------------------------------------------------


def test_sm120_capability_policy_and_tp3_rotated_layout_uniformity(monkeypatch):
    # SM120 (12, 0) enables persistent_decode on TP=1..4 TrellisMX and TP=3..4 W4A8;
    # SM121 and SM89 disable it.
    pol_sm120_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
        is_sm121=False,
        is_sm89=False,
    )
    assert pol_sm120_tp4.decode.persistent_decode is True

    pol_sm121_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        trellismx=True,
        tiered_offload=False,
        is_sm121=True,
    )
    assert pol_sm121_tp4.decode.persistent_decode is False

    pol_sm89_tp8 = DeepSeek41TP3Policy.resolve(
        world_size=8,
        prefill_chunk_size=16384,
        is_sm89=True,
    )
    assert pol_sm89_tp8.decode.persistent_decode is False

    # _inspect_trellismx_p8 propagates SM120 (12, 0) cleanly into DeviceIdentity.
    from b12x.moe._shared.p8 import p8_native_kernel, plan as p8_plan
    from b12x.moe.fused_moe import trellismx_p8 as tmx_p8_mod

    seen_dev_ids = []
    fake_l_spec = SimpleNamespace(rp2_stride=64)
    fake_att = SimpleNamespace(
        runtime=SimpleNamespace(
            full_coupled=True,
            deterministic_output=True,
            launch_spec=lambda _cfg: fake_l_spec,
        ),
        contract=SimpleNamespace(
            top_k=6,
            hidden_size=5120,
            intermediate_size=1152,
            num_experts=32,
            bits=8,
            rate_set="r",
            alphabet="a",
            device=torch.device("cuda:0"),
        ),
        backend=SimpleNamespace(identity="p8", package="pkg"),
        options=SimpleNamespace(identity="opt"),
        program_spec=lambda: SimpleNamespace(mac_override=None, grouped_tile_m=16, csf_inline_scales=False),
    )
    monkeypatch.setattr(tmx_p8_mod, "trellismx_p8_attachment", lambda _e: SimpleNamespace(require_live=lambda: fake_att))
    monkeypatch.setattr(tmx_p8_mod, "_direct_tokens", lambda _s: 16)
    monkeypatch.setattr(
        tmx_p8_mod,
        "_p8_default_config",
        lambda _q, dev_id: (seen_dev_ids.append(dev_id) or SimpleNamespace(fc1_warps=8, fc1_pipeline_stages=2)),
    )
    monkeypatch.setattr(p8_native_kernel, "_select_arm", lambda *_a, **_kw: (False, True))
    monkeypatch.setattr(p8_native_kernel, "_use_fp16_route_output", lambda *_a, **_kw: True)
    monkeypatch.setattr(p8_plan, "arm_key", lambda *_a, **_kw: (0, 0, 16))
    monkeypatch.setattr(p8_plan, "arm_capabilities", lambda *_a, **_kw: (True, False, False))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev: 188)

    res = pd_mod._inspect_trellismx_p8(object(), tokens=8, hidden_size=5120, top_k=6, device=torch.device("cuda:0"))
    assert res is not None
    assert res[0] == "rp2"
    assert len(seen_dev_ids) == 1
    assert seen_dev_ids[0].compute_capability == (12, 0)
    assert seen_dev_ids[0].sm_count == 188

    # TP=3 rotated Rank-0/1 (active_wo_groups=3, oa=3072) vs Rank-2 (active_wo_groups=2, oa=2048)
    # MUST share an identical persistent scratch layout key.
    base_spec = PersistentDecodeSpec(
        backend="w4a8",
        device=torch.device("cuda:0"),
        hidden_size=5120,
        inter_local=768,
        experts=32,
        top_k=6,
        local_groups=3,
        active_wo_groups=3,
        rank_dim=1024,
        group_width=4096,
        shared_inter=768,
        world_size=3,
        rank=0,
        max_tokens=16,
        compile_max_tokens=16,
        weight_pack="canonical_presplit",
        csf_inline=False,
        transport="oneshot",
        mlp_transport="oneshot",
        wire_mode="bf16",
        num_banks=3,
        shard_packs=65536,
        fn_is_bf16=False,
        norm_is_bf16=True,
        bias_is_bf16=False,
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        rms_eps=1e-20,
        hc_eps=1e-6,
        norm_eps=1e-20,
        sinkhorn_iters=20,
        swiglu_limit=10.0,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=True,
        fuse_inv_rope=True,
    )
    rank2_spec = replace(base_spec, rank=2, active_wo_groups=2)
    lay_r0 = _compute_scratch_layout(base_spec, has_attn_fn=True, run_ffn_fn=True, max_tokens=16)
    lay_r2 = _compute_scratch_layout(rank2_spec, has_attn_fn=True, run_ffn_fn=True, max_tokens=16)
    assert _scratch_layout_key("w4a8", lay_r0) == _scratch_layout_key("w4a8", lay_r2)


# ---------------------------------------------------------------------------
# 6. #569 Engram in-place guard, staged overlay check, #599 & #698 AST checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overlay_kwargs", "expected_inplace"),
    [
        ({}, {"inplace": True}),
        ({"observatory": object()}, {}),
        ({"dynamic_steering": object()}, {}),
    ],
)
def test_569_engram_inplace_guarded_when_overlay_or_observatory_active(
    monkeypatch, overlay_kwargs, expected_inplace
):
    policy, _ = _stub_prepared_layer_env(monkeypatch, sm120_persistent=False, engram_inplace=True)
    rows = 64
    scratch = ds41_decoder.Scratch.allocate(rows, 1, 4, "meta")
    text = _sample_text_config()
    weights = SimpleNamespace(
        engram=object(),
        attention=None,
        residual={"hc_attn_fn": torch.empty((24, 4 * 5120), dtype=torch.bfloat16, device="meta")},
        experts=SimpleNamespace(
            vision_correction=None,
            router=None,
            correction=None,
            experts=None,
            shared=None,
        ),
    )
    layer = ds41_decoder.PreparedLayer(
        1,
        weights,
        object(),
        scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)),
        None,
        shard=SimpleNamespace(world_size=4, rank=0),
        mode="prefill",
        runtime=None,
        coordinator=None,
        session=object(),
        name="layer1",
        workspace=SimpleNamespace(overlap=False),
        carry=False,
        defer_post=True,
        policy=policy,
        **overlay_kwargs,
    )
    assert layer._engram_inplace_kw == expected_inplace


def test_staged_decoder_has_runtime_overlays_fail_closed():
    base = SimpleNamespace(
        lora_overlay=None,
        dynamic_steering=None,
        lexotomy=None,
        observatory=None,
        router_bias=None,
        untrusted_spans=None,
    )
    assert ds41_staged._decoder_has_runtime_overlays(base) is False
    for attr in ("lora_overlay", "dynamic_steering", "lexotomy", "observatory", "router_bias", "untrusted_spans"):
        mutated = SimpleNamespace(**{**base.__dict__, attr: object()})
        assert ds41_staged._decoder_has_runtime_overlays(mutated) is True


def test_698_public_get_active_sm_count_and_599_addend_ast_contracts():
    repo_root = Path(pd_mod.__file__).resolve().parents[2]
    checked_paths = [
        repo_root / "hyperflare_recipes" / "components" / "persistent_decode.py",
        repo_root / "hyperflare_recipes" / "components" / "overlay_spec.py",
        repo_root / "hyperflare_recipes" / "components" / "lora_overlay.py",
        repo_root / "hyperflare_recipes" / "components" / "dynamic_steering.py",
        repo_root / "hyperflare_recipes" / "components" / "lexotomy.py",
        repo_root / "hyperflare_recipes" / "components" / "observatory.py",
        repo_root / "hyperflare_recipes" / "components" / "router_bias.py",
        repo_root / "hyperflare_recipes" / "components" / "untrusted_spans.py",
        repo_root / "hyperflare_recipes" / "components" / "expert_overlap.py",
        *sorted((repo_root / "hyperflare_recipes" / "recipes" / "deepseek41").glob("*.py")),
    ]
    for path in checked_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "b12x._lib" in node.module:
                for alias in node.names:
                    assert alias.name != "get_active_sm_count", (
                        f"private get_active_sm_count import in {path}:{node.lineno}"
                    )

    # #599: every steer_shared_expert call in decoder.py uses addend= (never legacy residual=).
    dec_tree = ast.parse(Path(ds41_decoder.__file__).read_text(encoding="utf-8"))
    steer_calls = 0
    addend_calls = 0
    for node in ast.walk(dec_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "steer_shared_expert":
            steer_calls += 1
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            assert "residual" not in kw_names, f"legacy residual= kwarg in steer_shared_expert at line {node.lineno}"
            if "addend" in kw_names:
                addend_calls += 1
    assert steer_calls >= 6
    assert addend_calls >= 4
