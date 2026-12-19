# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T068 / DSF-B068: QuantizedProjection propagates fixed expected_m to b12x queries."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import linear
from ignition.preparation.scratch import ScratchArena


@dataclass
class Query:
    workspace_form: str = "provided"
    workspace_nbytes: int | None = None


def _projection_fixture(monkeypatch):
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled import _linear

    requests = []
    values = torch.arange(30, dtype=torch.float32).view(5, 6).to(torch.bfloat16) / 32
    weight = SimpleNamespace(out_features=values.shape[0])

    def check_fixture_tensor(name, tensor):
        assert isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu", name

    monkeypatch.setattr(_linear, "_check_gpu_tensor", check_fixture_tensor)
    monkeypatch.setattr(linear.blockscaled, "weight_parts", lambda value: (values, None, None, False))
    plan = SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs),
                           memory_requirements=lambda: SimpleNamespace(scratch_nbytes=12))
    monkeypatch.setattr(linear.blockscaled, "plan", lambda query: plan)
    return weight


@pytest.mark.parametrize("shape,expected_m", [
    ((64, 6), 64),
    ((2, 8, 6), 16),
], ids=["2d", "3d"])
def test_t068_packed_projection_passes_fixed_rows_as_expected_m(
    monkeypatch, shape, expected_m
):
    weight = _projection_fixture(monkeypatch)
    seen = []

    def query_from_call(source, weight, out, **kwargs):
        seen.append(kwargs.get("expected_m"))
        return Query()

    monkeypatch.setattr(linear.blockscaled, "query_from_call", query_from_call)
    session = SimpleNamespace(prepare=lambda _batch: None)
    source = torch.zeros(shape, dtype=torch.bfloat16)
    output = torch.empty((*shape[:-1], 5), dtype=torch.bfloat16)
    linear.QuantizedProjection(source, weight, output, session=session, name="projection")
    assert seen == [expected_m], (
        f"packed BF16 MXFP8 projection sent expected_m={seen!r}, expected [{expected_m}]"
    )


def test_t068_preencoded_mxfp8_projection_passes_fixed_rows_as_expected_m(monkeypatch):
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8

    rows, cols, out_features = 1024, 128, 128
    seen = []

    def fake_query(*args, **kwargs):
        seen.append(kwargs.get("expected_m"))
        return Query()

    class FakePlan:
        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=0)

    def make_cpu_rows(m, k):
        v_shape, r_shape, m_shape = mxfp8.dense_rows_storage_shapes(m, k)
        return mxfp8.MXFP8Rows(
            values=torch.zeros(v_shape, dtype=torch.float8_e4m3fn),
            scale_rows=torch.zeros(r_shape, dtype=torch.float8_e8m0fnu),
            scale_mma=torch.zeros(m_shape, dtype=torch.uint8).view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
        )

    monkeypatch.setattr(linear.sm103_projection, "is_sm103", lambda _device: False)
    monkeypatch.setattr(linear.blockscaled, "validate_bias", lambda *args, **kwargs: None)
    monkeypatch.setattr(linear.blockscaled, "query_from_call", fake_query)
    monkeypatch.setattr(linear.blockscaled, "plan", lambda _query: FakePlan())
    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", lambda v, sr, sm: mxfp8.MXFP8Rows(
        values=v,
        scale_rows=sr.view(torch.float8_e8m0fnu),
        scale_mma=sm.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
    ))
    monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda sm: linear.mxfp8_scale_mma_storage(sm))

    encoded = make_cpu_rows(rows, cols)
    packed_weight = make_cpu_rows(out_features, cols)
    weight = object.__new__(MXFP8LinearWeight)
    object.__setattr__(weight, "weight", packed_weight)
    object.__setattr__(weight, "in_features", cols)
    object.__setattr__(weight, "padded_in_features", cols)
    object.__setattr__(weight, "out_features", out_features)

    source = torch.zeros((rows, cols), dtype=torch.bfloat16)
    output = torch.zeros((rows, out_features), dtype=torch.bfloat16)
    session = SimpleNamespace(prepare=lambda _batch: None)
    linear.QuantizedProjection(
        source, weight, output,
        session=session, name="projection",
        workspace=ScratchArena("cpu"),
        encoded=encoded,
    )
    assert seen == [rows], (
        f"pre-encoded MXFP8 projection sent expected_m={seen!r}, expected [{rows}]"
    )

def test_t068_real_blockscaled_query_from_call_accepts_expected_m():
    """The real fork API (not a **kwargs stub) must accept expected_m."""
    import inspect

    from b12x.gemm import blockscaled

    signature = inspect.signature(blockscaled.query_from_call)
    assert "expected_m" in signature.parameters, (
        "b12x.gemm.blockscaled.query_from_call lacks expected_m; "
        f"parameters={list(signature.parameters)}"
    )
