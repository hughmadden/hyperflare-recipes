# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for fleet-wide W4A8 canonical_presplit weight packing."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import (
    ds41_mxfp4_megakernel as mxfp4_mega,
    moe as moe_comp,
    moe_sm103,
    weights as weights_comp,
)
from hyperflare_recipes.components.tiered_moe import (
    experts as tiered_experts,
    packer as tiered_packer,
    runtime as tiered_runtime,
)


def _make_plan(source, activation, *, inter: int = 128, scale_compression: str | None = None):
    from b12x.moe import fused_moe as moe

    constraints = (
        moe.WeightPlanConstraints(scale_compression=scale_compression)
        if scale_compression is not None
        else None
    )
    return moe.plan_weights(
        source=source,
        activation=activation,
        geometry=moe.MoEGeometry(num_experts=2, hidden_size=256, intermediate_size=inter),
        constraints=constraints,
    )


def test_supports_w4a8_canonical_presplit_live_and_strict_kwarg_probe(monkeypatch) -> None:
    """Capability probe checks the b12x constant and explicit prepare_weights parameters, not **kwargs."""
    from b12x.moe import fused_moe, persistent
    from b12x.moe._shared.kernels import w4a8 as w4a8_kernels
    from b12x.moe.fused_moe import api as fused_api, planning as fused_planning

    # Live flashinfer install (>= 0de296b46) exposes canonical_presplit via b12x.moe._shared.kernels.w4a8.
    assert weights_comp.supports_w4a8_canonical_presplit() is True
    assert mxfp4_mega.supports_w4a8_canonical_presplit() is True

    def _var_kw(**kwargs):
        return kwargs

    def _explicit_kw(*, plan, weights, w4a8_weight_pack="standard"):
        return (plan, weights, w4a8_weight_pack)

    def _legacy_kw(*, plan, weights):
        return (plan, weights)

    # VAR_KEYWORD wrapper must not be treated as declaring w4a8_weight_pack support.
    monkeypatch.setattr(fused_api, "_canonical_prepare_weights", _var_kw)
    monkeypatch.setattr(fused_planning, "prepare_weights", _explicit_kw)
    assert weights_comp.supports_w4a8_canonical_presplit() is False

    monkeypatch.setattr(fused_api, "_canonical_prepare_weights", _explicit_kw)
    monkeypatch.setattr(fused_planning, "prepare_weights", _legacy_kw)
    assert weights_comp.supports_w4a8_canonical_presplit() is False

    monkeypatch.setattr(fused_planning, "prepare_weights", _explicit_kw)
    assert weights_comp.supports_w4a8_canonical_presplit() is True

    # Missing constant from all three modules disables support even when kwargs exist.
    monkeypatch.delattr(w4a8_kernels, "W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT", raising=False)
    monkeypatch.delattr(fused_moe, "W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT", raising=False)
    monkeypatch.delattr(persistent, "W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT", raising=False)
    assert weights_comp.supports_w4a8_canonical_presplit() is False


@pytest.mark.parametrize(
    "fmt,w13_layout,mode,nonlinearity,inter,scale_compression,expect_presplit",
    [
        ("fp4_e8m0_k32", "w13", "a8", "silu", 128, None, True),
        ("fp4_e8m0_k32", "w13", "a8", "relu2", 128, None, True),
        ("fp4_e8m0_k32", "w31", "a8", "situ", 128, None, True),
        ("fp4_e8m0_k32", "w13", "a8", "silu", 192, None, True),
        ("fp4_e8m0_k32", "w13", "a8", "silu", 128, "csf", True),
        ("fp4_e8m0_k32", "w31", "a16", "situ", 128, None, False),
        ("modelopt_nvfp4", "w13", "a4", "silu", 128, None, False),
        ("mxfp8_e8m0_k32", "w13", "a8", "silu", 128, None, False),
    ],
)
def test_prepare_experts_weights_default_selection_and_overrides(
    monkeypatch,
    fmt: str,
    w13_layout: str,
    mode: str,
    nonlinearity: str,
    inter: int,
    scale_compression: str | None,
    expect_presplit: bool,
) -> None:
    """prepare_experts_weights enables canonical_presplit by default only for W4A8_QMMA plans."""
    from b12x.moe import fused_moe as moe

    plan = _make_plan(
        moe.PackedSource(format=fmt, w13_layout=w13_layout),
        moe.ActivationSpec(mode=mode, nonlinearity=nonlinearity, io_dtype=torch.bfloat16),
        inter=inter,
        scale_compression=scale_compression,
    )
    calls: list[dict] = []
    monkeypatch.setattr(moe, "prepare_weights", lambda **kw: calls.append(kw) or SimpleNamespace(_impl=None))
    monkeypatch.setattr(weights_comp, "supports_w4a8_canonical_presplit", lambda: True)

    weights_comp.prepare_experts_weights(plan=plan, weights="w")
    if expect_presplit:
        assert calls[-1]["w4a8_weight_pack"] == "canonical_presplit"
    else:
        assert "w4a8_weight_pack" not in calls[-1]

    # Explicit "standard" always omits w4a8_weight_pack for ABI compatibility.
    weights_comp.prepare_experts_weights(plan=plan, weights="w", w4a8_weight_pack="standard")
    assert "w4a8_weight_pack" not in calls[-1]

    # Explicit "canonical_presplit" forwards w4a8_weight_pack when supported.
    weights_comp.prepare_experts_weights(plan=plan, weights="w", w4a8_weight_pack="canonical_presplit")
    assert calls[-1]["w4a8_weight_pack"] == "canonical_presplit"


def test_prepare_experts_weights_fail_closed_and_validation(monkeypatch) -> None:
    """Unsupported b12x builds stay on standard by default and reject explicit canonical_presplit."""
    from b12x.moe import fused_moe as moe

    plan = _make_plan(
        moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
    )
    calls: list[dict] = []
    monkeypatch.setattr(moe, "prepare_weights", lambda **kw: calls.append(kw) or SimpleNamespace(_impl=None))
    monkeypatch.setattr(weights_comp, "supports_w4a8_canonical_presplit", lambda: False)

    weights_comp.prepare_experts_weights(plan=plan, weights="w")
    assert "w4a8_weight_pack" not in calls[-1]

    with pytest.raises(ValueError, match="W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT"):
        weights_comp.prepare_experts_weights(plan=plan, weights="w", w4a8_weight_pack="canonical_presplit")

    with pytest.raises(ValueError, match="unsupported W4A8 weight_pack"):
        weights_comp.prepare_experts_weights(plan=plan, weights="w", w4a8_weight_pack="bogus")

    with pytest.raises(TypeError, match="weight_pack must be a str"):
        weights_comp.prepare_experts_weights(plan=plan, weights="w", w4a8_weight_pack=42)  # type: ignore[arg-type]


def test_loader_weight_pack_forwarding_and_sm103_rejection(monkeypatch) -> None:
    """DirectWeightLoader forwards weight_pack and rejects canonical_presplit on SM103."""
    loader = weights_comp.DirectWeightLoader(SimpleNamespace(compressed_scales=frozenset()), "cpu")
    loader._session = SimpleNamespace(flush=lambda: None)
    monkeypatch.setattr(loader, "load_fp4_experts", lambda prefixes, **kw: ("fp4", kw))
    monkeypatch.setattr(loader, "load_mxfp4_csf_experts", lambda prefixes, **kw: ("csf", kw))

    kind, kw = loader.load_mxfp4_experts(
        ("e0",), hidden_size=256, intermediate_size=128, scale_scratch={}, weight_pack="standard"
    )
    assert kind == "fp4" and kw["weight_pack"] == "standard"

    with pytest.raises(ValueError, match="unsupported W4A8 weight_pack"):
        loader.load_mxfp4_experts(
            ("e0",), hidden_size=256, intermediate_size=128, scale_scratch={}, weight_pack="invalid"
        )

    sm103_loader = weights_comp.DirectWeightLoader(SimpleNamespace(), "cpu")
    sm103_loader._session = SimpleNamespace(flush=lambda: None)
    from hyperflare_recipes.components import sm103 as sm103_mod

    monkeypatch.setattr(sm103_mod, "is_sm103", lambda _dev: True)
    with pytest.raises(ValueError, match="SM103 FP4 experts do not support W4A8 canonical_presplit"):
        sm103_loader.load_fp4_experts(
            ("e0",),
            hidden_size=256,
            intermediate_size=128,
            format="mxfp4",
            activation_mode="a8",
            weight_pack="canonical_presplit",
        )
    with pytest.raises(ValueError, match="SM103 MXFP4-CSF experts do not support W4A8 canonical_presplit"):
        sm103_loader.load_mxfp4_csf_experts(
            ("e0",),
            hidden_size=256,
            intermediate_size=128,
            weight_pack="canonical_presplit",
        )


def test_prepared_routed_experts_weight_pack_validation(monkeypatch) -> None:
    """PreparedRoutedExperts, Sm103RoutedExperts, and PreparedTieredRoutedExperts validate and expose weight_pack."""
    src = torch.zeros((2, 256), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    wts = torch.full((2, 2), 0.5, dtype=torch.float32)
    out = torch.zeros((2, 256), dtype=torch.bfloat16)

    std_experts = SimpleNamespace(w4a8_weight_pack="standard")
    with pytest.raises(ValueError, match="does not match prepared experts"):
        moe_comp.PreparedRoutedExperts(
            src, std_experts, ids, wts, out, session=None, name="x", weight_pack="canonical_presplit"  # type: ignore[arg-type]
        )

    nested_std = SimpleNamespace(
        _impl=SimpleNamespace(representation=SimpleNamespace(value=SimpleNamespace(weight_pack="standard")))
    )
    with pytest.raises(ValueError, match="does not match prepared experts"):
        moe_comp.PreparedRoutedExperts(
            src, nested_std, ids, wts, out, session=None, name="x", weight_pack="canonical_presplit"  # type: ignore[arg-type]
        )
    nested_pre = SimpleNamespace(
        _impl=SimpleNamespace(representation=SimpleNamespace(value=SimpleNamespace(weight_pack="CANONICAL_PRESPLIT")))
    )
    with pytest.raises(ValueError, match="does not match prepared experts"):
        moe_comp.PreparedRoutedExperts(
            src, nested_pre, ids, wts, out, session=None, name="x", weight_pack="standard"  # type: ignore[arg-type]
        )

    nvfp4_experts = SimpleNamespace(w4a8_weight_pack=None)
    with pytest.raises(ValueError, match="requires W4A8 QMMA-repacked prepared experts"):
        moe_comp.PreparedRoutedExperts(
            src, nvfp4_experts, ids, wts, out, session=None, name="x", weight_pack="canonical_presplit"  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="SM103 routed experts do not support W4A8 canonical_presplit"):
        moe_sm103.Sm103RoutedExperts(
            src, SimpleNamespace(hidden_size=256), ids, wts, out, session=None, name="x", weight_pack="canonical_presplit"
        )

    fake_plan = SimpleNamespace(
        component_id="sm103_moe",
        request=lambda **kw: kw,
    )
    monkeypatch.setattr(moe_sm103, "plan_routed_experts", lambda *_a, **_kw: fake_plan)
    monkeypatch.setattr(moe_sm103, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(moe_sm103, "register_finalizer", lambda *_a, **_kw: None)
    monkeypatch.setattr(moe_sm103, "record_numeric_tensor", lambda *_a, **_kw: None)
    sm103_inst = moe_sm103.Sm103RoutedExperts(
        src, SimpleNamespace(hidden_size=256), ids, wts, out, session=None, name="x", weight_pack="standard"
    )
    assert sm103_inst.w4a8_weight_pack is None

    fake_runtime = SimpleNamespace(
        stream_handle=0,
        is_trellis_p8=False,
        layout=SimpleNamespace(
            slab_bytes=4096,
            b_w1=1024,
            b_w2=1024,
            b_w1s=64,
            b_w2s=64,
            weight_pack="standard",
        ),
        config=SimpleNamespace(hidden_size=256),
    )
    offloaded = SimpleNamespace(runtime=fake_runtime, layer=0)
    with pytest.raises(ValueError, match="does not match tiered MoE layout"):
        tiered_experts.PreparedTieredRoutedExperts.from_offloaded_scales(
            src, offloaded, ids, wts, out, session=None, name="x", weight_pack="canonical_presplit"  # type: ignore[arg-type]
        )

    fake_runtime.layout.weight_pack = "bogus"
    with pytest.raises(ValueError, match="unsupported W4A8 weight_pack"):
        tiered_experts.PreparedTieredRoutedExperts.from_offloaded_scales(
            src, offloaded, ids, wts, out, session=None, name="x"  # type: ignore[arg-type]
        )


def test_tiered_moe_single_slab_weight_pack_manifest_and_reuse(tmp_path: Path) -> None:
    """Single-slab TieredExpertExtentPacker records weight_pack, blocks cross-pack reuse, and rejects mixed layers."""
    cfg = tiered_runtime.TieredMoeConfig(
        num_layers=2,
        num_experts=2,
        hidden_size=256,
        intermediate_size=128,
        top_k=1,
        extents_dir=tmp_path / "extents",
        predictor_mode="none",
        predictor_weights_path=None,
        s_active_decode=2,
        s_active_prefill=2,
    )

    def _make_fake_prepared(weight_pack: str):
        w1 = torch.zeros((2, 256, 32), dtype=torch.int32)
        w2 = torch.zeros((2, 256, 16), dtype=torch.int32)
        w1s = torch.zeros((2, 256, 2), dtype=torch.int32)
        w2s = torch.zeros((2, 256, 1), dtype=torch.int32)
        rep_val = SimpleNamespace(w13_rp=w1, w2_rp=w2, w13_sfb=w1s, w2_sfb=w2s, weight_pack=weight_pack)
        rep = SimpleNamespace(quant_mode="w4a8_mx", layout="qmma_repacked", value=rep_val)
        impl = SimpleNamespace(
            plan=SimpleNamespace(quant_mode="w4a8_mx", w13_layout="w13"),
            w1_fp4=w1,
            w2_fp4=w2,
            w1_blockscale=w1s,
            w2_blockscale=w2s,
            a1_gscale=torch.ones(2),
            w1_alphas=torch.ones(2),
            a2_gscale=torch.ones(2),
            w2_alphas=torch.ones(2),
            representation=rep,
        )
        return SimpleNamespace(
            plan=SimpleNamespace(geometry=SimpleNamespace(num_experts=2)),
            num_experts=2,
            hidden_size=256,
            intermediate_size=128,
            _impl=impl,
        )

    # 1. Mixed weight_pack across layers is rejected in load_or_ingest.
    packer_mix = tiered_packer.TieredExpertExtentPacker(cfg)
    packer_mix.load_or_ingest(0, lambda: _make_fake_prepared("canonical_presplit"), device=torch.device("cpu"))
    assert packer_mix.layout is not None
    assert packer_mix.layout.weight_pack == "canonical_presplit"
    with pytest.raises(ValueError, match="weight_pack='standard' differs from layer 0"):
        packer_mix.load_or_ingest(1, lambda: _make_fake_prepared("standard"), device=torch.device("cpu"))
    packer_mix.close()

    # 2. _check_existing rejects reusing a standard manifest for canonical_presplit and accepts matching.
    extents_dir = tmp_path / "reuse"
    extents_dir.mkdir()
    (extents_dir / "seg_000.bin").write_bytes(b"\x00" * 16)
    (extents_dir / "directory.bin").write_bytes(b"".join(struct.pack("<IIQQ", 0, 0, 0, 4096) for _ in range(4)))
    base_meta = {
        "num_layers": 2,
        "num_experts": 2,
        "intermediate_size": 128,
        "rank": 0,
        "world_size": 1,
        "slab_bytes": 4096,
        "b_w1": 1024,
        "b_w2": 512,
        "b_w1s": 64,
        "b_w2s": 32,
        "w13_normalized": False,
        "segments": ["seg_000.bin"],
    }
    (extents_dir / "extents_manifest.json").write_text(json.dumps(base_meta))

    reuse_cfg = tiered_runtime.TieredMoeConfig(
        num_layers=2,
        num_experts=2,
        hidden_size=256,
        intermediate_size=128,
        top_k=1,
        extents_dir=extents_dir,
        predictor_mode="none",
        predictor_weights_path=None,
        s_active_decode=2,
        s_active_prefill=2,
    )
    checker = tiered_packer.TieredExpertExtentPacker(reuse_cfg)
    std_layout = SimpleNamespace(
        slab_bytes=4096,
        b_w1=1024,
        b_w2=512,
        b_w1s=64,
        b_w2s=32,
        csf_resident_scales=False,
        csf_destination=0,
        template_a4_prefill_scales=False,
        template_w13_normalized=False,
        weight_pack="standard",
    )
    pre_layout = SimpleNamespace(**{**std_layout.__dict__, "weight_pack": "canonical_presplit"})
    assert checker._check_existing(std_layout) is True
    assert checker._check_existing(pre_layout) is False

    (extents_dir / "extents_manifest.json").write_text(json.dumps({**base_meta, "weight_pack": "canonical_presplit"}))
    assert checker._check_existing(pre_layout) is True
    assert checker._check_existing(std_layout) is False
    (extents_dir / "extents_manifest.json").write_text(json.dumps({**base_meta, "weight_pack": None}))
    assert checker._check_existing(std_layout) is True
    assert checker._check_existing(pre_layout) is False
    (extents_dir / "extents_manifest.json").write_text(json.dumps({**base_meta, "weight_pack": "CANONICAL_PRESPLIT"}))
    assert checker._check_existing(pre_layout) is True
    (extents_dir / "extents_manifest.json").write_text(json.dumps({**base_meta, "weight_pack": "bogus"}))
    assert checker._check_existing(std_layout) is False
    assert checker._check_existing(pre_layout) is False
    checker.close()

    # 3. Single-slab finalize writes weight_pack only when non-standard.
    for pack, expect_key in (("standard", False), ("canonical_presplit", True)):
        p_cfg = tiered_runtime.TieredMoeConfig(
            num_layers=1,
            num_experts=1,
            hidden_size=256,
            intermediate_size=128,
            top_k=1,
            extents_dir=tmp_path / f"fin_{pack}",
            predictor_mode="none",
            predictor_weights_path=None,
            s_active_decode=1,
            s_active_prefill=1,
        )
        p = tiered_packer.TieredExpertExtentPacker(p_cfg)
        p.layout = SimpleNamespace(**{**std_layout.__dict__, "weight_pack": pack})
        p.layer_scales = [SimpleNamespace()]
        p._seg_paths = [p_cfg.extents_dir / "seg_000.bin"]
        p._dir_entries = [(0, 0, 4096)]
        p.finalize()
        written = json.loads((p_cfg.extents_dir / "extents_manifest.json").read_text())
        if expect_key:
            assert written["weight_pack"] == "canonical_presplit"
        else:
            assert "weight_pack" not in written


def test_tiered_attachment_identity_fields_single_slab() -> None:
    """TieredMoeAttachment.identity_fields emits tiered_moe_weight_pack in single-slab mode when non-standard."""
    layout = SimpleNamespace(weight_pack="standard", csf_resident_scales=False)
    att = object.__new__(tiered_runtime.TieredMoeAttachment)
    att.params = SimpleNamespace(enabled=True)
    att.config = SimpleNamespace(lcm_shards=None, model_tag="qwen38", world_size=1)
    att.packer = SimpleNamespace(layout=layout, uses_canonical_atoms=False, trellis_layout=None)
    att.slab_packer = None
    att.identity_fields_for = lambda *_a, **_kw: {"tiered_moe_offload": "none"}

    assert "tiered_moe_weight_pack" not in att.identity_fields()
    layout.weight_pack = "canonical_presplit"
    assert att.identity_fields()["tiered_moe_weight_pack"] == "canonical_presplit"


def test_qmma_owner_provenance_separates_weight_packs_cpu() -> None:
    """_record_fp4_expert_owner_provenance emits distinct piece_encoding and packing_parameters per pack."""
    from ignition.preparation import provenance

    assert weights_comp.expert_w4a8_weight_pack(SimpleNamespace(_impl=None)) is None
    assert weights_comp.expert_w4a8_weight_pack(SimpleNamespace(w4a8_weight_pack="STANDARD")) == "standard"
    assert (
        weights_comp.expert_w4a8_weight_pack(
            SimpleNamespace(_impl=SimpleNamespace(w4a8_weight_pack="canonical_presplit"))
        )
        == "canonical_presplit"
    )
    assert (
        weights_comp.expert_w4a8_weight_pack(
            SimpleNamespace(representation=SimpleNamespace(value=SimpleNamespace(weight_pack="canonical_presplit")))
        )
        == "canonical_presplit"
    )

    hidden, local = 256, 256
    sources = {
        "e0.up_proj.weight": {"shape": (local, hidden // 2), "stride": (hidden // 2, 1)},
        "e0.gate_proj.weight": {"shape": (local, hidden // 2), "stride": (hidden // 2, 1)},
        "e0.down_proj.weight": {"shape": (hidden, local // 2), "stride": (local // 2, 1)},
    }
    for pack, expected_encoding, expect_param in (
        ("standard", "w4a8_qmma_n256_k128_v1", False),
        ("canonical_presplit", "w4a8_qmma_canonical_presplit_n256_k128_v1", True),
    ):
        w13 = torch.zeros((1, (2 * local) // 256, hidden // 128, 4, 8, 32, 4), dtype=torch.int32)
        w2 = torch.zeros((1, hidden // 256, local // 128, 4, 8, 32, 4), dtype=torch.int32)
        prepared = SimpleNamespace(
            _impl=SimpleNamespace(
                w1_fp4=w13,
                w2_fp4=w2,
                w1_blockscale=None,
                w2_blockscale=None,
                plan=SimpleNamespace(transforms=("w4a8_qmma",)),
                representation=SimpleNamespace(value=SimpleNamespace(weight_pack=pack)),
            )
        )
        weights_comp._record_fp4_expert_owner_provenance(
            prepared,
            prefixes=("e0",),
            sources=sources,
            projection_names=("up_proj", "gate_proj", "down_proj"),
            weight_name="weight",
            scale_name="weight_scale",
            first=0,
            last=local,
            hidden_size=hidden,
            local=local,
            group=32,
            format="mxfp4",
            w13_layout="w13",
        )
        for owner in (w13, w2):
            entry = provenance.lookup(owner)
            assert entry is not None
            assert all(src["piece_encoding"] == expected_encoding for src in entry["sources"])
            params = entry["packing_parameters"]
            if expect_param:
                assert params["weight_pack"] == "canonical_presplit"
            else:
                assert "weight_pack" not in params


def test_sm89_w4a8_weight_pack_defaults_standard_and_rejects_canonical_presplit(monkeypatch) -> None:
    """SM89 W4A8 MoE defaults to 'standard' and rejects explicit 'canonical_presplit'; SM120/SM121 stays canonical_presplit."""
    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components import sm89 as sm89_mod

    plan = _make_plan(
        moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
    )
    calls: list[dict] = []
    monkeypatch.setattr(moe, "prepare_weights", lambda **kw: calls.append(kw) or SimpleNamespace(_impl=None))
    monkeypatch.setattr(weights_comp, "supports_w4a8_canonical_presplit", lambda: True)

    # Simulate SM89 CUDA weights via .device attribute and monkeypatched torch.cuda.get_device_capability.
    fake_cuda_weights = SimpleNamespace(w13=SimpleNamespace(device=torch.device("cuda", 0)))
    fake_csf_weights = SimpleNamespace(
        packed=SimpleNamespace(w13=SimpleNamespace(device=torch.device("cuda", 0)))
    )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (8, 9))
    weights_comp.prepare_experts_weights(plan=plan, weights=fake_cuda_weights)
    assert "w4a8_weight_pack" not in calls[-1]
    weights_comp.prepare_experts_weights(plan=plan, weights=fake_csf_weights)
    assert "w4a8_weight_pack" not in calls[-1]
    weights_comp.prepare_experts_weights(plan=plan, weights="w", device=torch.device("cuda", 0))
    assert "w4a8_weight_pack" not in calls[-1]
    weights_comp.prepare_experts_weights(plan=plan, weights=fake_cuda_weights, w4a8_weight_pack="standard")
    assert "w4a8_weight_pack" not in calls[-1]

    with pytest.raises(ValueError, match="SM89 W4A8 experts do not support"):
        weights_comp.prepare_experts_weights(
            plan=plan, weights=fake_cuda_weights, w4a8_weight_pack="canonical_presplit"
        )

    # SM120 and SM121 keep default canonical_presplit completely unchanged.
    for cap in ((12, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx, c=cap: c)
        weights_comp.prepare_experts_weights(plan=plan, weights=fake_cuda_weights)
        assert calls[-1]["w4a8_weight_pack"] == "canonical_presplit"

    # DirectWeightLoader rejects explicit canonical_presplit on SM89 (mirroring SM103).
    sm89_loader = weights_comp.DirectWeightLoader(SimpleNamespace(), "cpu")
    sm89_loader._session = SimpleNamespace(flush=lambda: None)
    monkeypatch.setattr(sm89_mod, "is_sm89", lambda _dev: True)
    with pytest.raises(ValueError, match="SM89 FP4 experts do not support W4A8 canonical_presplit"):
        sm89_loader.load_fp4_experts(
            ("e0",),
            hidden_size=256,
            intermediate_size=128,
            format="mxfp4",
            activation_mode="a8",
            weight_pack="canonical_presplit",
        )
    with pytest.raises(ValueError, match="SM89 MXFP4-CSF experts do not support W4A8 canonical_presplit"):
        sm89_loader.load_mxfp4_csf_experts(
            ("e0",),
            hidden_size=256,
            intermediate_size=128,
            weight_pack="canonical_presplit",
        )

    # PreparedRoutedExperts fails closed on SM89 if experts or explicit weight_pack declare canonical_presplit.
    src = torch.zeros((2, 256), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    wts = torch.full((2, 2), 0.5, dtype=torch.float32)
    out = torch.zeros((2, 256), dtype=torch.bfloat16)
    pre_experts = SimpleNamespace(w4a8_weight_pack="canonical_presplit")
    std_experts = SimpleNamespace(w4a8_weight_pack="standard")
    with pytest.raises(ValueError, match="SM89 routed experts do not support W4A8 canonical_presplit"):
        moe_comp.PreparedRoutedExperts(src, pre_experts, ids, wts, out, session=None, name="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="SM89 routed experts do not support W4A8 canonical_presplit"):
        moe_comp.PreparedRoutedExperts(
            src, std_experts, ids, wts, out, session=None, name="x", weight_pack="canonical_presplit"  # type: ignore[arg-type]
        )


def test_sm89_weight_device_priority_real_containers_and_fake_tensor(monkeypatch) -> None:
    """Authoritative weight tensors beat scale/container metadata (including real Mxfp4CsfWeights/PackedWeights), and CUDA FakeTensors never crash on GPU-less hosts."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components import sm89 as sm89_mod

    plan = _make_plan(
        moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
    )
    calls: list[dict] = []
    monkeypatch.setattr(moe, "prepare_weights", lambda **kw: calls.append(kw) or SimpleNamespace(_impl=None))
    monkeypatch.setattr(weights_comp, "supports_w4a8_canonical_presplit", lambda: True)

    with FakeTensorMode():
        fake_w13_c0 = torch.empty((2, 256, 128), dtype=torch.uint8, device="cuda:0")
        fake_w2_c0 = torch.empty((2, 256, 64), dtype=torch.uint8, device="cuda:0")
        fake_scale_c1 = torch.empty((2, 256, 8), dtype=torch.uint8, device="cuda:1")
        fake_src_c0 = torch.empty((2, 256), dtype=torch.bfloat16, device="cuda:0")
        fake_ids_c0 = torch.empty((2, 2), dtype=torch.int32, device="cuda:0")
        fake_wts_c0 = torch.empty((2, 2), dtype=torch.float32, device="cuda:0")
        fake_out_c0 = torch.empty((2, 256), dtype=torch.bfloat16, device="cuda:0")

    cpu_scale = torch.zeros((2, 256, 8), dtype=torch.uint8)
    cpu_scratch = torch.zeros((2, 256, 8), dtype=torch.uint8)

    # 1. Real b12x Mxfp4CsfWeights (direct w13 on cuda:0 + CPU scales/scratch) and PackedWeights.
    real_csf = moe.Mxfp4CsfWeights(
        w13=fake_w13_c0,
        w2=fake_w2_c0,
        w13_scales=SimpleNamespace(planes=()),  # type: ignore[arg-type]
        w2_scales=SimpleNamespace(planes=()),  # type: ignore[arg-type]
        w13_scale_scratch=cpu_scratch,
        w2_scale_scratch=cpu_scratch,
    )
    real_packed = moe.PackedWeights(
        w13=fake_w13_c0,
        w2=fake_w2_c0,
        w13_block_scales=cpu_scale,
        w2_block_scales=cpu_scale,
    )
    assert weights_comp._expert_weights_device(real_csf) == torch.device("cuda", 0)
    assert weights_comp._expert_weights_device(real_packed) == torch.device("cuda", 0)

    # 2. Strict FIFO priority: authoritative w13 device beats mismatched scale tensor and container .device.
    mixed_sm89_w13 = SimpleNamespace(
        device=torch.device("cpu"),
        w13=fake_w13_c0,
        w13_scales=fake_scale_c1,
        w13_scale_scratch=cpu_scratch,
    )
    assert weights_comp._expert_weights_device(mixed_sm89_w13) == torch.device("cuda", 0)

    # Fallback container without primary weight attrs still resolves scale tensor over container .device.
    scales_only = SimpleNamespace(device=torch.device("cpu"), w13_scales=fake_scale_c1)
    assert weights_comp._expert_weights_device(scales_only) == torch.device("cuda", 1)

    # Dictionary priority matches object priority (_impl, w13_seeds, w2_seeds, codes beat CPU scales).
    for key in ("_impl", "w13_seeds", "w2_seeds", "codes"):
        val = SimpleNamespace(w1_fp4=fake_w13_c0) if key == "_impl" else fake_w13_c0
        d = {"w13_scales": cpu_scale, "w13_scale_scratch": cpu_scratch, key: val}
        assert weights_comp._expert_weights_device(d) == torch.device("cuda", 0)

    # 3. GPU-less FakeTensor, make_fx & torch.compile safety + authoritative override preservation!
    if not torch.cuda.is_available():
        from torch.fx.experimental.proxy_tensor import make_fx

        assert sm89_mod.is_sm89_safe(fake_w13_c0.device, tensor=fake_w13_c0) is False
        weights_comp.prepare_experts_weights(plan=plan, weights=real_csf)
        assert calls[-1]["w4a8_weight_pack"] == "canonical_presplit"
        weights_comp.prepare_experts_weights(plan=plan, weights=real_csf, device=fake_w13_c0.device)
        assert calls[-1]["w4a8_weight_pack"] == "canonical_presplit"

        # PreparedRoutedExperts reaches pack-mismatch check without crashing on No CUDA GPUs.
        std_experts = SimpleNamespace(w4a8_weight_pack="standard")
        with pytest.raises(ValueError, match="does not match prepared experts"):
            moe_comp.PreparedRoutedExperts(
                fake_src_c0,
                std_experts,
                fake_ids_c0,
                fake_wts_c0,
                fake_out_c0,
                session=None,  # type: ignore[arg-type]
                name="x",
                weight_pack="canonical_presplit",
            )

        # Distinct output shapes prove the exact branch selected by make_fx & torch.compile(fullgraph=True).
        def _branch_shape(x):
            if sm89_mod.is_sm89_safe(x.device, tensor=x):
                return torch.empty((3,), device=x.device)
            return torch.empty((5,), device=x.device)

        torch._dynamo.reset()
        with FakeTensorMode():
            probe_x = torch.zeros((4,), device="cuda:0")
            assert tuple(make_fx(_branch_shape)(probe_x)(probe_x).shape) == (5,)
            compiled_unpatched = torch.compile(_branch_shape, fullgraph=True, backend="eager")
            assert tuple(compiled_unpatched(probe_x).shape) == (5,)

        # Simulated SM89 via torch.cuda.get_device_capability MUST select the SM89 branch (3,) even under compile!
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "get_device_capability", lambda idx=None: (8, 9))
            torch._dynamo.reset()
            with FakeTensorMode():
                probe_x = torch.zeros((4,), device="cuda:0")
                assert sm89_mod.is_sm89_safe(probe_x.device, tensor=probe_x) is True
                assert tuple(make_fx(_branch_shape)(probe_x)(probe_x).shape) == (3,)
                compiled_cap = torch.compile(_branch_shape, fullgraph=True, backend="eager")
                assert tuple(compiled_cap(probe_x).shape) == (3,)

        # Simulated SM89 via monkeypatched sm89.is_sm89 MUST also select the SM89 branch (3,) under compile!
        with monkeypatch.context() as mp:
            mp.setattr(sm89_mod, "is_sm89", lambda _dev: True)
            torch._dynamo.reset()
            with FakeTensorMode():
                probe_x = torch.zeros((4,), device="cuda:0")
                assert tuple(make_fx(_branch_shape)(probe_x)(probe_x).shape) == (3,)
                compiled_fn = torch.compile(_branch_shape, fullgraph=True, backend="eager")
                assert tuple(compiled_fn(probe_x).shape) == (3,)
        torch._dynamo.reset()

        # Non-fake CUDA device outside tracing still raises RuntimeError (never swallows real errors).
        with pytest.raises(RuntimeError):
            sm89_mod.is_sm89_safe(torch.device("cuda", 0))

    # 4. With capability table: cuda:0=SM89, cuda:1=SM121 -> real Mxfp4CsfWeights & mixed containers honor w13!
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: (8, 9) if idx == 0 else (12, 1))
    weights_comp.prepare_experts_weights(plan=plan, weights=real_csf)
    assert "w4a8_weight_pack" not in calls[-1]
    weights_comp.prepare_experts_weights(plan=plan, weights=real_packed)
    assert "w4a8_weight_pack" not in calls[-1]
    weights_comp.prepare_experts_weights(plan=plan, weights=mixed_sm89_w13)
    assert "w4a8_weight_pack" not in calls[-1]
    with pytest.raises(ValueError, match="SM89 W4A8 experts do not support"):
        weights_comp.prepare_experts_weights(plan=plan, weights=real_csf, w4a8_weight_pack="canonical_presplit")

    # Flip capabilities: cuda:0=SM121, cuda:1=SM89 -> w13 on cuda:0 (SM121) overrides w13_scales on cuda:1 (SM89)!
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: (12, 1) if idx == 0 else (8, 9))
    weights_comp.prepare_experts_weights(plan=plan, weights=mixed_sm89_w13)
    assert calls[-1]["w4a8_weight_pack"] == "canonical_presplit"
    weights_comp.prepare_experts_weights(plan=plan, weights=real_csf)
    assert calls[-1]["w4a8_weight_pack"] == "canonical_presplit"
