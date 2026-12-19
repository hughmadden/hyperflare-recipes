# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T059 / DSF-B059: record_routed_expert_tensors resolves Trellis LUT device."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from hyperflare_recipes.components import moe


def test_t059_record_routed_expert_tensors_resolves_trellis_lut_device(monkeypatch):
    import b12x.quantization as b12x_quant
    from b12x.moe.fused_moe import PreparedExperts
    from b12x.moe.fused_moe._impl import B12XFP4ExpertWeights

    recorded = []
    queried_devices = []
    direct_lut = torch.arange(4, dtype=torch.uint8)
    value_lut = torch.arange(4, dtype=torch.float16)

    monkeypatch.setattr(moe, "record_numeric_tensor", recorded.append)
    monkeypatch.setattr(
        b12x_quant,
        "lut_e4m3_direct_table_resident",
        lambda dev: (queried_devices.append(("direct", torch.device(dev))), direct_lut)[1],
    )
    monkeypatch.setattr(
        b12x_quant,
        "lut_e4m3_value_table_resident",
        lambda dev: (queried_devices.append(("value", torch.device(dev))), value_lut)[1],
    )

    def _make_impl(dev):
        impl = object.__new__(B12XFP4ExpertWeights)
        for key, value in (
            ("w1_fp4", torch.empty((1,), dtype=torch.uint8, device=dev)),
            ("w2_fp4", torch.empty((1,), dtype=torch.uint8, device=dev)),
            ("w1_blockscale", None),
            ("w2_blockscale", None),
            ("w1_alphas", None),
            ("w2_alphas", None),
            ("a1_gscale", None),
            ("a2_gscale", None),
            ("nvfp4_csf", None),
            ("representation", SimpleNamespace(value=SimpleNamespace(trellis=object()))),
        ):
            object.__setattr__(impl, key, value)
        return impl

    # 1. PreparedExperts wrapping B12XFP4ExpertWeights (real Trellis/EXL3 export path).
    impl_cpu = _make_impl("cpu")
    assert not hasattr(impl_cpu, "device")
    wrapped = object.__new__(PreparedExperts)
    object.__setattr__(wrapped, "_impl", impl_cpu)
    moe.record_routed_expert_tensors(wrapped)
    assert queried_devices == [("direct", torch.device("cpu")), ("value", torch.device("cpu"))]
    assert any(tensor is direct_lut for tensor in recorded)
    assert any(tensor is value_lut for tensor in recorded)

    # 2. Raw B12XFP4ExpertWeights passed directly (no wrapper .device attribute).
    recorded.clear()
    queried_devices.clear()
    moe.record_routed_expert_tensors(impl_cpu)
    assert queried_devices == [("direct", torch.device("cpu")), ("value", torch.device("cpu"))]
    assert any(tensor is direct_lut for tensor in recorded)
    assert any(tensor is value_lut for tensor in recorded)

    # 3. Meta-device experts must not query resident LUT tables.
    recorded.clear()
    queried_devices.clear()
    impl_meta = _make_impl("meta")
    wrapped_meta = object.__new__(PreparedExperts)
    object.__setattr__(wrapped_meta, "_impl", impl_meta)
    moe.record_routed_expert_tensors(wrapped_meta)
    assert queried_devices == []
    assert recorded == []
