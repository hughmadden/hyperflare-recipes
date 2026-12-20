# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dense EXL3 slicing, Quokka NVFP4 4o6kv D=256 layout, and image-tower loading tests."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import re
import warnings

import pytest
import torch

from hyperflare_recipes.components.paged_attention import (
    PreparedPagedAttention,
    PreparedPagedKVWriter,
)
from hyperflare_recipes.components.paged_state import (
    NVFP4_HEAD_DIM,
    NVFP4_HEAD_DIMS,
    PagedStateStorage,
    nvfp4_kv_page_specs,
)
from hyperflare_recipes.components.trellis import (
    EXL3_MCG_SENTINEL,
    EXL3_MUL1_SENTINEL,
    EXL3LinearWeight,
    PreparedTrellisLinear,
    TrellisWorkspace,
    load_exl3_linear_weight,
)
from ignition.components.state import StateLayout

_QUOKKA_META = Path(__import__("os").environ.get("QUOKKA_TEST_META_DIR", "/nonexistent/quokka-meta"))
_PICKLABLE_TRELLIS_HANDLES = itertools.count(10_000)


class _PicklableTrellisPlan:
    """Declarative CPU test plan carrying the b12x custom-op handle contract."""

    def __init__(self, rows, handle):
        self.rows = rows
        self.handle = handle

    def request(self, *, name, prepare_call):
        return (name, prepare_call)


class _PicklableTrellisWeight:
    pass


class _QuokkaTrellisLayer:
    """Two sequential projections over one shared Trellis workspace."""

    def __init__(self, first, second, first_output, layer_output):
        self.first = first
        self.second = second
        self.first_output = first_output
        self.layer_output = layer_output

    def __call__(self, source):
        self.first(source, output=self.first_output)
        self.second(self.first_output, output=self.layer_output)
        return self.layer_output


def _make_trellis(k: int, n: int, bits: int, *, generator: torch.Generator) -> torch.Tensor:
    return torch.randint(
        -32768,
        32768,
        (k // 16, n // 16, 16 * bits),
        dtype=torch.int16,
        generator=generator,
    )


def _make_weight(
    k: int,
    n: int,
    *,
    bits: int = 4,
    codebook: str = "mul1",
    seed: int = 11,
) -> EXL3LinearWeight:
    generator = torch.Generator().manual_seed(seed)
    trellis = _make_trellis(k, n, bits, generator=generator)
    suh = (1.0 + torch.rand((k,), generator=generator) * 0.25).to(torch.float16)
    svh = (0.75 + torch.rand((n,), generator=generator) * 0.5).to(torch.float16)
    return EXL3LinearWeight(
        trellis=trellis,
        suh=suh,
        svh=svh,
        bits=bits,
        codebook=codebook,
        in_features=k,
        out_features=n,
    )


def _dequantize_mul1(weight: EXL3LinearWeight) -> torch.Tensor:
    from hyperflare_recipes.recipes.deepseek41.exl3 import dequantize_mul1_linear

    return dequantize_mul1_linear(
        weight.trellis,
        weight.suh,
        weight.svh,
        out_dtype=torch.float32,
    )


class _MemoryLoader:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self._sources = {name: tensor.clone() for name, tensor in tensors.items()}
        self.device = torch.device("cpu")
        self.requested: list[str] = []

    def load_tensors(self, names, *, extents=None, temporary=False):
        del temporary
        names = tuple(names)
        if extents is None:
            extents = (None,) * len(names)
        results = []
        for name, extent in zip(names, extents, strict=True):
            if name not in self._sources:
                raise KeyError(name)
            self.requested.append(name)
            source = self._sources[name]
            if extent is not None:
                source = source[extent]
            results.append(source.clone().contiguous())
        return tuple(results)

    def load_tensor(self, name, *, dtype=None, extent=None, temporary=False):
        tensor = self.load_tensors((name,), extents=(extent,), temporary=temporary)[0]
        return tensor.to(dtype) if dtype is not None else tensor


def _loaded_tensor_map(weight: EXL3LinearWeight, prefix: str, codebook: str) -> dict[str, torch.Tensor]:
    sentinel = EXL3_MUL1_SENTINEL if codebook == "mul1" else EXL3_MCG_SENTINEL
    signed = sentinel if sentinel < (1 << 31) else sentinel - (1 << 32)
    return {
        f"{prefix}.trellis": weight.trellis,
        f"{prefix}.suh": weight.suh,
        f"{prefix}.svh": weight.svh,
        f"{prefix}.{codebook}": torch.tensor(signed, dtype=torch.int32),
    }


def test_exl3_slice_out_and_slice_in_are_exact_dequantized_slices() -> None:
    full = _make_weight(384, 512, bits=4)
    full_deq = _dequantize_mul1(full)

    out_slice = full.slice_out(128, 256)
    assert out_slice.in_features == 384 and out_slice.out_features == 256
    assert out_slice.suh is full.suh
    assert out_slice.svh.shape == (256,)
    assert torch.equal(_dequantize_mul1(out_slice), full_deq[128:384])

    in_slice = full.slice_in(128, 256)
    assert in_slice.in_features == 256 and in_slice.out_features == 512
    assert in_slice.svh is full.svh
    assert in_slice.suh.shape == (256,)
    assert torch.equal(_dequantize_mul1(in_slice), full_deq[:, 128:384])


def test_exl3_concat_out_same_suh_matches_quokka_in_proj_qkv_tp2_and_tp4() -> None:
    hidden = 512
    qkv_out = 2048 + 2048 + 6144
    full = _make_weight(hidden, qkv_out, bits=3, seed=23)
    full_deq = _dequantize_mul1(full)
    for tp in (2, 4):
        for rank in range(tp):
            q_len = 2048 // tp
            k_len = 2048 // tp
            v_len = 6144 // tp
            slices = (
                (rank * q_len, q_len),
                (2048 + rank * k_len, k_len),
                (4096 + rank * v_len, v_len),
            )
            parts = [full.slice_out(start, length) for start, length in slices]
            joined = EXL3LinearWeight.concat_out_same_suh(parts)
            expected_deq = torch.cat(
                [full_deq[start : start + length] for start, length in slices], dim=0
            )
            assert joined.in_features == hidden
            assert joined.out_features == q_len + k_len + v_len
            assert joined.suh is full.suh
            assert torch.equal(joined.trellis, torch.cat([part.trellis for part in parts], dim=1))
            assert torch.equal(joined.svh, torch.cat([part.svh for part in parts], dim=0))
            assert torch.equal(_dequantize_mul1(joined), expected_deq)


def test_exl3_slice_validation_and_concat_scale_identity() -> None:
    weight = _make_weight(256, 512, bits=2)
    for bad in ((64, 128), (0, 64), (-128, 128), (512, 128), (0, 0)):
        with pytest.raises(ValueError):
            weight.slice_out(*bad)
        with pytest.raises(ValueError):
            weight.slice_in(*bad)
    with pytest.raises(ValueError):
        weight.slice_out(True, 128)
    other = EXL3LinearWeight(
        trellis=weight.trellis,
        suh=weight.suh.clone(),
        svh=weight.svh,
        bits=weight.bits,
        codebook=weight.codebook,
        in_features=weight.in_features,
        out_features=weight.out_features,
    )
    other.suh[0] = other.suh[0] + 1
    with pytest.raises(ValueError, match="identical suh"):
        EXL3LinearWeight.concat_out_same_suh([weight.slice_out(0, 256), other.slice_out(256, 256)])
    with pytest.raises(ValueError, match="at least one"):
        EXL3LinearWeight.concat_out_same_suh([])
    with pytest.raises(ValueError, match="identical in_features"):
        EXL3LinearWeight.concat_out_same_suh(
            [weight.slice_out(0, 256), weight.slice_in(0, 128).slice_out(0, 256)]
        )
    with pytest.raises(ValueError, match="identical bitrates"):
        other_bits = EXL3LinearWeight(
            trellis=_make_trellis(256, 128, 3, generator=torch.Generator().manual_seed(5)),
            suh=weight.suh,
            svh=weight.svh[:128],
            bits=3,
            codebook=weight.codebook,
            in_features=256,
            out_features=128,
        )
        EXL3LinearWeight.concat_out_same_suh([weight.slice_out(0, 128), other_bits])
    with pytest.raises(ValueError, match="identical codebooks"):
        other_codebook = EXL3LinearWeight(
            trellis=weight.trellis[:, :8],
            suh=weight.suh,
            svh=weight.svh[:128],
            bits=weight.bits,
            codebook="mcg",
            in_features=256,
            out_features=128,
        )
        EXL3LinearWeight.concat_out_same_suh([weight.slice_out(0, 128), other_codebook])


def test_exl3_loader_sentinels_slices_and_int32_storage() -> None:
    weight = _make_weight(256, 10240, bits=3, seed=31)
    for codebook in ("mul1", "mcg"):
        tensors = _loaded_tensor_map(weight, "model.layers.0.linear_attn.in_proj_qkv", codebook)
        loader = _MemoryLoader(tensors)
        loaded = load_exl3_linear_weight(loader, "model.layers.0.linear_attn.in_proj_qkv")
        assert loaded.bits == 3 and loaded.codebook == codebook
        assert torch.equal(loaded.trellis, weight.trellis)
        assert torch.equal(loaded.suh, weight.suh)
        assert torch.equal(loaded.svh, weight.svh)

    tensors = _loaded_tensor_map(weight, "proj", "mul1")
    tensors["proj.trellis"] = weight.trellis.view(torch.int32)
    loader = _MemoryLoader(tensors)
    loaded_int32 = load_exl3_linear_weight(loader, "proj", out_slice=(512, 1024))
    expected = weight.slice_out(512, 1024)
    assert loaded_int32.bits == 3
    assert torch.equal(loaded_int32.trellis, expected.trellis)
    assert torch.equal(loaded_int32.suh, expected.suh)
    assert torch.equal(loaded_int32.svh, expected.svh)
    assert loaded_int32.in_features == 256 and loaded_int32.out_features == 1024

    loader = _MemoryLoader(_loaded_tensor_map(weight, "proj", "mul1"))
    sliced_in = load_exl3_linear_weight(loader, "proj", in_slice=(128, 128))
    expected_in = weight.slice_in(128, 128)
    assert torch.equal(sliced_in.trellis, expected_in.trellis)
    assert torch.equal(sliced_in.suh, expected_in.suh)
    assert torch.equal(sliced_in.svh, expected_in.svh)

    loader = _MemoryLoader(_loaded_tensor_map(weight, "qkv", "mul1"))
    multi = ((0, 512), (2048, 512), (4096, 1536))
    loaded_multi = load_exl3_linear_weight(loader, "qkv", multi_out_slices=multi)
    expected_multi = EXL3LinearWeight.concat_out_same_suh(
        [weight.slice_out(start, length) for start, length in multi]
    )
    assert loaded_multi.out_features == sum(length for _, length in multi)
    assert torch.equal(loaded_multi.trellis, expected_multi.trellis)
    assert torch.equal(loaded_multi.suh, expected_multi.suh)
    assert torch.equal(loaded_multi.svh, expected_multi.svh)
    assert loader.requested.count("qkv.suh") == 1

    bad_tensor = _loaded_tensor_map(weight, "proj", "mul1")
    bad_tensor["proj.mul1"] = torch.tensor(0, dtype=torch.int32)
    with pytest.raises(ValueError, match="MUL1 sentinel"):
        load_exl3_linear_weight(_MemoryLoader(bad_tensor), "proj")
    missing_marker = _loaded_tensor_map(weight, "proj", "mul1")
    del missing_marker["proj.mul1"]
    with pytest.raises(ValueError, match="missing EXL3 codebook sentinel"):
        load_exl3_linear_weight(_MemoryLoader(missing_marker), "proj")


def _forward_metadata_io(monkeypatch):
    import sys
    import types

    def missing(name):
        try:
            return __import__(name, fromlist=["*"]) is None
        except ImportError:
            return True

    def stub(name, **attributes):
        module = types.ModuleType(name)
        module.__path__ = []
        for column, value in attributes.items():
            setattr(module, column, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    if missing("cutlass"):
        cutlass = stub("cutlass")
        base_dsl = stub("cutlass.base_dsl")
        base_dsl.__path__ = []
        base_dsl.jit_executor = stub(
            "cutlass.base_dsl.jit_executor",
            JitCompiledFunction=type("JitCompiledFunction", (), {}),
        )
        cute = stub("cutlass.cute")
        cute.runtime = stub(
            "cutlass.cute.runtime", _Tensor=type("_Tensor", (), {})
        )
        cutlass.base_dsl, cutlass.cute = base_dsl, cute
    if missing("tvm_ffi"):
        tvm_ffi = stub("tvm_ffi")
        tvm_ffi.core = stub(
            "tvm_ffi.core", CObject=type("CObject", (), {})
        )
    from ignition.preparation.forward_metadata import dumps, loads

    return dumps, loads


def _mock_picklable_trellis_runtime(monkeypatch, *, records: list):
    import b12x.gemm.trellis_linear as trellis_linear
    import b12x.preparation as preparation

    def fake_prepare_weight(trellis, suh, svh, *, codebook=None, params_dtype=None, **kwargs):
        del trellis, suh, svh, codebook, params_dtype, kwargs
        return _PicklableTrellisWeight()

    def fake_query_from_weight(weight, *, max_rows, input_dtype, output_mode,
                               c_tmp_mode, hadamard_128=None, **flags):
        del weight, hadamard_128
        return {
            "max_rows": max_rows,
            "input_dtype": input_dtype,
            "output_mode": output_mode,
            "c_tmp_mode": c_tmp_mode,
            "flags": {
                name.removesuffix("_provided"): value for name, value in flags.items()
            },
        }

    def fake_plan(query, *, weight, c_tmp=None, hadamard_128=None):
        del weight, hadamard_128
        if query["c_tmp_mode"] != ("provided" if c_tmp is not None else "internal"):
            raise ValueError("Trellis c_tmp declaration and supplied buffer disagree")
        records.append(
            {
                "rows": query["max_rows"],
                "c_tmp_mode": query["c_tmp_mode"],
                "c_tmp": c_tmp,
                "flags": dict(query["flags"]),
            }
        )
        return _PicklableTrellisPlan(query["max_rows"], next(_PICKLABLE_TRELLIS_HANDLES))

    def fake_run(x, *, plan, output, **kwargs):
        del x, plan, kwargs
        raise AssertionError("Python Trellis kernel dispatch reached during fake tracing")
        output.fill_(0)

    def fake_prepare_default(request):
        del request

    monkeypatch.setattr(trellis_linear, "prepare_weight", fake_prepare_weight)
    monkeypatch.setattr(trellis_linear, "query_from_weight", fake_query_from_weight)
    monkeypatch.setattr(trellis_linear, "plan", fake_plan)
    monkeypatch.setattr(trellis_linear, "run", fake_run)
    monkeypatch.setattr(preparation, "prepare_default", fake_prepare_default)


def _mixed_hadamard():
    def mixed_hadamard(x, y, pre_scale, post_scale, scale):
        raise AssertionError("mock run does not launch the transform")

    mixed_hadamard.supports_mixed_dtype = True
    return mixed_hadamard


def _mock_trellis_runtime(monkeypatch, *, lead_plan_events: list):
    import b12x.gemm.trellis_linear as trellis_linear
    import b12x.preparation as preparation

    handles = iter(range(1, 1 << 20))

    class _FakePlan:
        def __init__(self, rows):
            self.rows = rows
            self.handle = next(handles)

        def request(self, *, name, prepare_call):
            return (name, prepare_call)

    class _FakePreparedWeight:
        pass

    prepared_requests: list = []

    def fake_prepare_weight(trellis, suh, svh, *, codebook=None, params_dtype=None, **kwargs):
        del trellis, suh, svh, codebook, params_dtype, kwargs
        return _FakePreparedWeight()

    def fake_query_from_weight(weight, *, max_rows, input_dtype, output_mode,
                               c_tmp_mode, hadamard_128=None, **flags):
        del weight, hadamard_128
        return {
            "max_rows": max_rows,
            "input_dtype": input_dtype,
            "output_mode": output_mode,
            "c_tmp_mode": c_tmp_mode,
            "flags": {
                name.removesuffix("_provided"): value for name, value in flags.items()
            },
        }

    def fake_plan(query, *, weight, c_tmp=None, hadamard_128=None):
        del weight, hadamard_128
        assert query["c_tmp_mode"] == ("provided" if c_tmp is not None else "internal")
        lead_plan_events.append((query["max_rows"], dict(query["flags"]), query["output_mode"]))
        return _FakePlan(query["max_rows"])

    def fake_run(x, *, plan, output, **kwargs):
        del x
        lead_plan_events.append(("run", plan.rows, sorted(kwargs), tuple(output.shape)))
        output.fill_(plan.rows)
        return output

    def fake_prepare_default(request):
        prepared_requests.append(request)

    monkeypatch.setattr(trellis_linear, "prepare_weight", fake_prepare_weight)
    monkeypatch.setattr(trellis_linear, "query_from_weight", fake_query_from_weight)
    monkeypatch.setattr(trellis_linear, "plan", fake_plan)
    monkeypatch.setattr(trellis_linear, "run", fake_run)
    monkeypatch.setattr(preparation, "prepare_default", fake_prepare_default)
    return prepared_requests


def test_prepared_trellis_linear_mixed_scratch_and_chunking(monkeypatch) -> None:
    weight = _make_weight(256, 256, bits=3, seed=41)

    def mixed_hadamard(x, y, pre_scale, post_scale, scale):
        raise AssertionError("mock run does not launch the transform")

    mixed_hadamard.supports_mixed_dtype = True
    events: list = []
    prepared = _mock_trellis_runtime(monkeypatch, lead_plan_events=events)
    linear = PreparedTrellisLinear(
        weight,
        row_buckets=[4, 1, 4],
        params_dtype=torch.bfloat16,
        hadamard_128=mixed_hadamard,
    )
    assert linear.row_buckets == (1, 4)
    assert linear.chunk_size == 4
    assert len(prepared) == 2
    assert linear.rotated_compute is not None and linear.gemm_output is not None
    assert linear.input_f16 is None and linear.rotated_f16 is None
    assert linear.gemm_output_f16 is None and linear.output_f16 is None
    assert linear._flags == {
        "rotated_compute": True,
        "gemm_output": True,
        "input_f16": False,
        "rotated_f16": False,
        "gemm_output_f16": False,
        "output_f16": False,
    }
    assert all(flags["rotated_compute"] and flags["gemm_output"] for _, flags, _ in events)
    assert all(not flags["input_f16"] and not flags["rotated_f16"] for _, flags, _ in events)

    x = torch.randn((4, 256), dtype=torch.bfloat16)
    y = linear(x)
    assert y.shape == (4, 256) and torch.equal(y, torch.full_like(y, 4.0))
    run_event = events[-1]
    assert run_event[0] == "run" and run_event[1] == 4
    assert run_event[2] == ["gemm_output", "rotated_compute"]

    # M greater than the largest prepared bucket chunks into planned calls.
    x_large = torch.randn((9, 256), dtype=torch.bfloat16)
    y_large = linear(x_large)
    rows = [event[1] for event in events if event[0] == "run"]
    assert rows[-4:] == [4, 4, 4, 1]
    assert torch.equal(y_large[:, 0], torch.tensor([4.0] * 8 + [1.0]))
    out = torch.empty((9, 256), dtype=torch.bfloat16)
    assert linear(x_large, output=out) is out
    assert torch.equal(out, y_large)

    # Missing small bucket prepares one extra exact-M plan on demand.
    prepared_before = len(prepared)
    y_small = linear(torch.randn((2, 256), dtype=torch.bfloat16))
    assert y_small.shape == (2, 256) and torch.all(y_small == 2.0)
    assert len(prepared) == prepared_before + 1

    with pytest.raises(ValueError):
        PreparedTrellisLinear(weight, row_buckets=[])
    with pytest.raises(ValueError):
        PreparedTrellisLinear(weight, row_buckets=[0])
    with pytest.raises(ValueError):
        PreparedTrellisLinear(weight, row_buckets=[4], params_dtype=torch.float32)


def test_prepared_trellis_linear_legacy_hadamard_allocates_fp16_scratch(monkeypatch) -> None:
    weight = _make_weight(256, 256, bits=3, seed=43)

    def legacy_hadamard(x, y, pre_scale, post_scale, scale):
        raise AssertionError("mock run does not launch the transform")

    events: list = []
    _mock_trellis_runtime(monkeypatch, lead_plan_events=events)
    linear = PreparedTrellisLinear(
        weight,
        row_buckets=[2],
        params_dtype=torch.bfloat16,
        hadamard_128=legacy_hadamard,
    )
    assert linear._flags == {
        "rotated_compute": True,
        "gemm_output": True,
        "input_f16": True,
        "rotated_f16": True,
        "gemm_output_f16": True,
        "output_f16": True,
    }
    assert all(
        buffer is not None
        for buffer in (
            linear.input_f16,
            linear.rotated_f16,
            linear.gemm_output_f16,
            linear.output_f16,
        )
    )
    x = torch.randn((2, 256), dtype=torch.bfloat16)
    linear(x)
    run_event = events[-1]
    assert run_event[0] == "run" and run_event[1] == 2
    assert run_event[2] == [
        "gemm_output",
        "gemm_output_f16",
        "input_f16",
        "output_f16",
        "rotated_compute",
        "rotated_f16",
    ]


def test_nvfp4_head_dim_256_layout_and_quokka_kv_strides() -> None:
    assert NVFP4_HEAD_DIM == 128
    assert NVFP4_HEAD_DIMS == (128, 256)
    kv_heads = 4
    specs = list(
        nvfp4_kv_page_specs(
            "layer5",
            page_tokens=128,
            kv_heads=kv_heads,
            head_dim=256,
            kv_dtype="nvfp4_4o6kv",
        )
    )
    data_bytes = 128 * kv_heads * 128
    scale_bytes = 128 * kv_heads * 16
    assert specs == [
        ("layer5.key", (data_bytes,)),
        ("layer5.key_scales", (scale_bytes,)),
        ("layer5.value", (data_bytes,)),
        ("layer5.value_scales", (scale_bytes,)),
    ]
    per_plane_bytes = data_bytes + scale_bytes
    assert per_plane_bytes * 2 == 147_456
    assert per_plane_bytes // (128 * kv_heads) == 144
    layers = 24
    quokka_bytes_per_token = layers * 2 * per_plane_bytes // 128
    fp8_bytes_per_token = layers * 2 * kv_heads * 256
    assert quokka_bytes_per_token == 27_648
    assert fp8_bytes_per_token == 49_152
    assert quokka_bytes_per_token * 16 == fp8_bytes_per_token * 9
    assert (fp8_bytes_per_token - quokka_bytes_per_token) / fp8_bytes_per_token == 0.4375

    layout = StateLayout.from_specs([
        *[(name, shape, torch.uint8) for name, shape in specs],
        ("last_hidden", (8,), torch.bfloat16),
    ])
    storage = PagedStateStorage.allocate(layout, specs, slots=2, pages=3, device="cpu")
    assert set(storage.pages) == {
        "layer5.key",
        "layer5.key_scales",
        "layer5.value",
        "layer5.value_scales",
    }
    k_cache, k_scales, v_cache, v_scales = storage.nvfp4_kv_views(
        "layer5",
        page_tokens=128,
        kv_heads=kv_heads,
        head_dim=256,
        kv_dtype="nvfp4_4o6kv",
    )
    assert k_cache.shape == (3, 128, kv_heads, 128) and k_cache.dtype == torch.uint8
    assert v_cache.shape == (3, 128, kv_heads, 128) and v_cache.dtype == torch.uint8
    assert k_scales.shape == (3, 128, kv_heads, 16) and k_scales.dtype == torch.float8_e4m3fn
    assert v_scales.shape == (3, 128, kv_heads, 16) and v_scales.dtype == torch.float8_e4m3fn
    assert k_cache.data_ptr() == storage.pages["layer5.key"].data_ptr()
    assert k_scales.data_ptr() == storage.pages["layer5.key_scales"].data_ptr()
    assert v_cache.data_ptr() == storage.pages["layer5.value"].data_ptr()
    assert v_scales.data_ptr() == storage.pages["layer5.value_scales"].data_ptr()

    old_specs = list(
        nvfp4_kv_page_specs("layer0", page_tokens=128, kv_heads=8, head_dim=128)
    )
    assert [shape for _, shape in old_specs] == [
        (128 * 8 * 64,),
        (128 * 8 * 8,),
        (128 * 8 * 64,),
        (128 * 8 * 8,),
    ]
    old_layout = StateLayout.from_specs(
        [(name, shape, torch.uint8) for name, shape in old_specs]
    )
    old_storage = PagedStateStorage.allocate(
        old_layout, old_specs, slots=2, pages=2, device="cpu"
    )
    _, old_k_scales, _, old_v_scales = old_storage.nvfp4_kv_views(
        "layer0", page_tokens=128, kv_heads=8, head_dim=128
    )
    assert old_k_scales.dtype == torch.uint8 and old_v_scales.dtype == torch.uint8

    with pytest.raises(ValueError, match="head_dim=128"):
        list(nvfp4_kv_page_specs("layer0", page_tokens=128, kv_heads=8, head_dim=256))
    with pytest.raises(ValueError, match="head_dim=128"):
        list(
            nvfp4_kv_page_specs(
                "layer0",
                page_tokens=128,
                kv_heads=8,
                head_dim=256,
                kv_dtype="nvfp4_4o6k",
            )
        )
    with pytest.raises(ValueError, match="head_dim"):
        list(
            nvfp4_kv_page_specs(
                "layer0",
                page_tokens=128,
                kv_heads=8,
                head_dim=64,
                kv_dtype="nvfp4_4o6kv",
            )
        )
    with pytest.raises(ValueError, match="unsupported NVFP4"):
        list(
            nvfp4_kv_page_specs(
                "layer0",
                page_tokens=128,
                kv_heads=8,
                head_dim=256,
                kv_dtype="nvfp4_x",
            )
        )


def test_paged_attention_accepts_nvfp4_kv_format_parameter() -> None:
    q = torch.empty((4, 8, 256), dtype=torch.bfloat16)
    k_cache = torch.empty((2, 128, 2, 128), dtype=torch.uint8)
    v_cache = torch.empty((2, 128, 2, 128), dtype=torch.uint8)
    k_scales = torch.empty((2, 128, 2, 16), dtype=torch.float8_e4m3fn)
    v_scales = torch.empty((2, 128, 2, 16), dtype=torch.float8_e4m3fn)
    pages = torch.zeros((2, 2), dtype=torch.int32)
    lengths = torch.zeros((2,), dtype=torch.int32)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    out = torch.empty((4, 8, 256), dtype=torch.bfloat16)
    k = torch.empty((4, 2, 256), dtype=torch.bfloat16)
    v = torch.empty((4, 2, 256), dtype=torch.bfloat16)
    slots = torch.zeros((4,), dtype=torch.int64)
    with pytest.raises(ValueError, match="unsupported nvfp4_kv_format"):
        PreparedPagedAttention(
            q,
            k_cache,
            v_cache,
            pages,
            lengths,
            cu,
            out,
            mode="decode",
            k_scales=k_scales,
            v_scales=v_scales,
            nvfp4_kv_format="nvfp4_invalid",
            session=None,
            workspace=None,
            name="a",
        )
    with pytest.raises(ValueError, match="unsupported nvfp4_kv_format"):
        PreparedPagedKVWriter(
            k,
            v,
            k_cache,
            v_cache,
            slots,
            k_scales=k_scales,
            v_scales=v_scales,
            nvfp4_kv_format="nvfp4_invalid",
            session=None,
            name="w",
        )


def _quokka_vision_module():
    from transformers import Qwen3_5VisionConfig, Qwen3_5VisionModel

    config = {
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "hidden_act": "gelu_pytorch_tanh",
        "num_heads": 16,
        "in_channels": 3,
        "num_position_embeddings": 2304,
        "out_hidden_size": 5120,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "deepstack_visual_indexes": [],
    }
    return Qwen3_5VisionModel(Qwen3_5VisionConfig(**config))


class _VisionLoader:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self._sources = tensors
        self.requested: list[str] = []

    def load_tensors(self, names):
        names = tuple(names)
        output = []
        for name in names:
            if name not in self._sources:
                raise KeyError(name)
            self.requested.append(name)
            output.append(self._sources[name].clone())
        return tuple(output)

    def load_linear(self, prefix):
        name = prefix + ".weight"
        if name not in self._sources:
            raise KeyError(name)
        self.requested.append(name)
        return self._sources[name].clone()


def test_vision_load_supports_model_image_tower_prefix() -> None:
    from hyperflare_recipes.recipes.qwen38.vision import VisionWeights

    module = _quokka_vision_module()
    parameters = dict(module.named_parameters())
    assert len(parameters) == 333
    expected_shapes = {
        "blocks.0.attn.qkv.weight": (3456, 1152),
        "blocks.0.attn.proj.weight": (1152, 1152),
        "blocks.0.mlp.linear_fc1.weight": (4304, 1152),
        "blocks.0.mlp.linear_fc2.weight": (1152, 4304),
        "merger.linear_fc1.weight": (4608, 4608),
        "merger.linear_fc2.weight": (5120, 4608),
        "patch_embed.proj.weight": (1152, 3, 2, 16, 16),
        "pos_embed.weight": (2304, 1152),
    }
    for name, shape in expected_shapes.items():
        assert tuple(parameters[name].shape) == shape

    index_path = _QUOKKA_META / "model.safetensors.index.json"
    expected_keys = None
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        expected_keys = {
            name for name in weight_map if name.startswith("model.image_tower.")
        }
        assert len(expected_keys) == 333
        assert expected_keys == {
            f"model.image_tower.{name}" for name in parameters
        }

    tensors = {}
    for index, (name, parameter) in enumerate(parameters.items()):
        fill = float((index % 13) - 6) * 0.125
        tensors[f"model.image_tower.{name}"] = torch.full(
            tuple(parameter.shape), fill, dtype=torch.bfloat16
        )
    loader = _VisionLoader(tensors)
    weights = VisionWeights.load(module, loader, tensor_prefix="model.image_tower")
    assert len(loader.requested) == 333
    assert set(loader.requested) == set(tensors)
    if expected_keys is not None:
        assert set(loader.requested) == expected_keys
    combined = {
        **{f"model.image_tower.{path}": tensor for path, tensor in weights.parameters.items()},
        **{
            f"model.image_tower.{projection}.weight": tensor
            for projection, tensor in weights.projections.items()
        },
    }
    assert set(combined) == set(tensors)
    assert len(weights.parameters) + len(weights.projections) == 333
    for key, tensor in combined.items():
        assert tensor.dtype == torch.bfloat16
        assert torch.equal(tensor, tensors[key])

    visual_tensors = {key.replace("model.image_tower.", "model.visual.", 1): value
                      for key, value in tensors.items()}
    visual_loader = _VisionLoader(visual_tensors)
    visual_weights = VisionWeights.load(module, visual_loader)
    assert set(visual_loader.requested) == set(visual_tensors)
    assert len(visual_weights.parameters) + len(visual_weights.projections) == 333


def test_prepared_trellis_linear_shares_workspace_without_per_projection_buffers(monkeypatch) -> None:
    weight_a = _make_weight(256, 512, bits=4, seed=51)
    weight_b = _make_weight(512, 256, bits=4, seed=52)
    events: list = []
    _mock_trellis_runtime(monkeypatch, lead_plan_events=events)

    def mixed_hadamard(x, y, pre_scale, post_scale, scale):
        raise AssertionError("mock run does not launch the transform")

    mixed_hadamard.supports_mixed_dtype = True
    workspace = TrellisWorkspace(
        ((256, 512), (512, 256)), capacity=4, mixed=True, device="cpu"
    )
    linear_a = PreparedTrellisLinear(
        weight_a, row_buckets=[1, 4], params_dtype=torch.bfloat16,
        hadamard_128=mixed_hadamard, workspace=workspace,
    )
    linear_b = PreparedTrellisLinear(
        weight_b, row_buckets=[1, 4], params_dtype=torch.bfloat16,
        hadamard_128=mixed_hadamard, workspace=workspace,
    )
    for linear in (linear_a, linear_b):
        assert linear.rotated_compute is None
        assert linear.gemm_output is None
        assert linear.input_f16 is None and linear.rotated_f16 is None
        assert linear.gemm_output_f16 is None and linear.output_f16 is None
        assert linear._output is None
    assert workspace.transform_nbytes == 4 * (256 + 512) * 2 == 6144
    assert workspace.c_tmp.dtype == torch.float32
    assert workspace.c_tmp.numel() == workspace.c_tmp_elements
    assert workspace.c_tmp_nbytes == workspace.c_tmp_elements * 4
    assert workspace.nbytes == workspace.transform_nbytes + workspace.c_tmp_nbytes

    x_a = torch.randn((4, 256), dtype=torch.bfloat16)
    out_a = torch.empty((4, 512), dtype=torch.bfloat16)
    assert linear_a(x_a, output=out_a) is out_a
    views_a = linear_a._workspace_views[4]
    assert views_a["rotated_compute"].shape == (4, 256)
    assert views_a["gemm_output"].shape == (4, 512)
    assert views_a["rotated_compute"].is_contiguous()
    assert views_a["gemm_output"].is_contiguous()
    assert views_a["rotated_compute"].untyped_storage().data_ptr() == workspace.buffer.untyped_storage().data_ptr()
    assert views_a["gemm_output"].untyped_storage().data_ptr() == workspace.buffer.untyped_storage().data_ptr()
    assert views_a["gemm_output"].data_ptr() > views_a["rotated_compute"].data_ptr()
    assert views_a["gemm_output"].data_ptr() + views_a["gemm_output"].numel() * 2 <= (
        workspace.buffer.data_ptr() + workspace.transform_nbytes
    )
    assert views_a["c_tmp"].data_ptr() == workspace.c_tmp.data_ptr()

    x_b = torch.randn((2, 512), dtype=torch.bfloat16)
    out_b = torch.empty((2, 256), dtype=torch.bfloat16)
    assert linear_b(x_b, output=out_b) is out_b
    views_b = linear_b._workspace_views[2]
    assert views_b["rotated_compute"].untyped_storage().data_ptr() == workspace.buffer.untyped_storage().data_ptr()
    assert views_b["gemm_output"].untyped_storage().data_ptr() == workspace.buffer.untyped_storage().data_ptr()
    assert views_b["c_tmp"].data_ptr() == workspace.c_tmp.data_ptr()

    with pytest.raises(RuntimeError, match="caller-provided output"):
        linear_a(x_a)
    with pytest.raises(ValueError, match="not covered by the shared workspace"):
        PreparedTrellisLinear(
            _make_weight(128, 128, bits=4, seed=53), row_buckets=[4],
            params_dtype=torch.bfloat16, hadamard_128=mixed_hadamard, workspace=workspace,
        )


def _quokka_projection_geometries(world: int) -> tuple[tuple[int, int], ...]:
    from hyperflare_recipes.recipes.qwen38_dense.config import (
        ModelConfig,
        QUOKKA_TEXT_PREFIX,
    )
    from hyperflare_recipes.recipes.qwen38_dense.recipe import (
        QUOKKA_ARCHITECTURE,
        _quokka_default_text,
    )

    config = ModelConfig(
        _quokka_default_text(), {}, architecture=QUOKKA_ARCHITECTURE, text_prefix=QUOKKA_TEXT_PREFIX,
    )
    if world > 1:
        config = config.for_rank(0, world)
    text = config.text
    hidden = config.hidden
    dim = text["head_dim"]
    heads = text["num_attention_heads"]
    kv_heads = text["num_key_value_heads"]
    intermediate = text["intermediate_size"]
    lin_k = text["linear_num_key_heads"]
    lin_v = text["linear_num_value_heads"]
    lkd = text["linear_key_head_dim"]
    lvd = text["linear_value_head_dim"]
    conv_dim = 2 * lin_k * lkd + lin_v * lvd
    v_dim = lin_v * lvd
    geometries = []
    for kind in config.layers:
        if kind == "full_attention":
            geometries.extend((
                (hidden, 2 * heads * dim),
                (hidden, kv_heads * dim),
                (hidden, kv_heads * dim),
                (heads * dim, hidden),
            ))
        else:
            geometries.extend((
                (hidden, conv_dim),
                (hidden, v_dim),
                (v_dim, hidden),
            ))
        geometries.extend((
            (hidden, intermediate),
            (hidden, intermediate),
            (intermediate, hidden),
        ))
    return tuple(geometries)


def test_trellis_workspace_memory_budget_for_quokka_600_projections() -> None:
    max_rows = 4096
    for world in (1, 2, 4):
        geometries = _quokka_projection_geometries(world)
        assert len(geometries) == 600
        mixed_bytes = TrellisWorkspace.required_bytes(
            geometries, capacity=max_rows, params_dtype=torch.bfloat16, mixed=True,
        )
        legacy_bytes = TrellisWorkspace.required_bytes(
            geometries, capacity=max_rows, params_dtype=torch.bfloat16, mixed=False,
        )
        assert mixed_bytes < 1 << 30
        assert mixed_bytes < 256 << 20
        assert legacy_bytes < 1 << 30
        # The previous per-projection allocation retained three persistent buffers per
        # projection at max_rows=4096 (122.44 GiB TP1, 76.69 GiB TP2, 53.81 GiB TP4).
        previous_bytes = sum(
            2 * max_rows * (k + 2 * n) for k, n in geometries
        )
        assert previous_bytes > 50 << 30
        assert mixed_bytes * 100 < previous_bytes


def test_nvfp4_4o6kv_state_transfer_accepts_four_uint8_regions_and_attention_views(monkeypatch) -> None:
    from types import SimpleNamespace

    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state_transfer import PreparedStateTransfer, StateCommands

    specs = list(nvfp4_kv_page_specs(
        "layer0", page_tokens=128, kv_heads=2, head_dim=256, kv_dtype="nvfp4_4o6kv",
    ))
    assert [name for name, _ in specs] == [
        "layer0.key", "layer0.key_scales", "layer0.value", "layer0.value_scales",
    ]
    layout = StateLayout.from_specs([
        *[(name, shape, torch.uint8) for name, shape in specs],
        ("consumed_tokens", (1,), torch.int64),
    ])
    assert all(layout.region(name).dtype == torch.uint8 for name, _ in specs)
    monkeypatch.setattr(
        "ignition.components.state_transfer._pointer_table",
        lambda values, device: torch.empty((len(values), 2), dtype=torch.int64, device=device),
    )
    with FakeTensorMode():
        device = torch.device("cuda", 0)
        pool = PagedStateStorage.allocate(layout, specs, slots=8, pages=3, device=device)
        assert all(cache.dtype == torch.uint8 for _, cache in pool.partial_pages())
        commands = StateCommands.allocate(device, capacity=4)
        tables = torch.zeros((4, 4), dtype=torch.int32, device=device)
        consumed = pool.region("consumed_tokens")
        requests = DeviceRequestState.allocate(
            device, vocab_size=128, capacity=4, consumed_tokens=consumed[1:5, 0],
        )
        state_rows = torch.zeros((4, 8), dtype=torch.int64, device=device)
        transfer = PreparedStateTransfer(
            pool, commands, tables, pages=pool.partial_pages(), page_tokens=128,
            state_rows=state_rows, requests=requests,
        )
        assert len(transfer.pages) == 4
        assert {name for name, _ in transfer.pages} == {name for name, _ in specs}
        assert all(cache.dtype == torch.uint8 for _, cache in transfer.pages)
        assert all(
            pool.layout.region(name).dtype == torch.uint8 for name, _ in pool.partial_pages()
        )
        k_cache, k_scales, v_cache, v_scales = pool.nvfp4_kv_views(
            "layer0", page_tokens=128, kv_heads=2, head_dim=256, kv_dtype="nvfp4_4o6kv",
        )
        assert k_cache.dtype == v_cache.dtype == torch.uint8
        assert k_scales.dtype == v_scales.dtype == torch.float8_e4m3fn
        assert k_scales.shape == v_scales.shape == (3, 128, 2, 16)
        assert k_scales.view(torch.uint8).untyped_storage().data_ptr() == (
            pool.pages["layer0.key_scales"].untyped_storage().data_ptr()
        )
        assert v_scales.view(torch.uint8).untyped_storage().data_ptr() == (
            pool.pages["layer0.value_scales"].untyped_storage().data_ptr()
        )

        maintenance = object.__new__(PreparedMaintenance)
        maintenance.pool = pool
        maintenance.commands = commands
        maintenance.inputs = SimpleNamespace(
            page_tables=tables, request_state_rows=state_rows,
        )
        maintenance.requests = requests
        maintenance.page_tokens = 128
        maintenance.excluded_regions = ()
        maintenance.trailing_pages = ()
        maintenance.trailing_tables = None
        maintenance_transfer = maintenance._transfer()
        assert len(maintenance_transfer.pages) == 4
        assert all(cache.dtype == torch.uint8 for _, cache in maintenance_transfer.pages)


def test_trellis_workspace_c_tmp_satisfies_b12x_launch_requests(monkeypatch) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.gemm.trellis_linear._tuning import (
        TrellisConfig,
        TrellisQuery,
        _c_tmp_elements,
    )
    from hyperflare_recipes.components.trellis import _trellis_c_tmp_elements

    geometries = tuple(set(_quokka_projection_geometries(1)))
    buckets = (1, 2, 256, 512, 1024, 2048, 3072, 4096)
    real = TrellisWorkspace(
        geometries[:1],
        capacity=4,
        row_buckets=(1, 4),
        mixed=True,
        device=torch.device("cpu"),
        sm_count=188,
    )
    assert real.c_tmp.dtype == torch.float32
    assert real.c_tmp.is_contiguous()
    assert real.c_tmp.device == real.device
    assert real.c_tmp.data_ptr() % 16 == 0
    assert real.c_tmp.numel() >= 1

    for sm_count, expected_c_tmp in ((188, 12_320_768), (48, 3_145_728)):
        with FakeTensorMode():
            workspace = TrellisWorkspace(
                _quokka_projection_geometries(1),
                capacity=4096,
                row_buckets=buckets,
                mixed=True,
                device=torch.device("cuda", 0),
                sm_count=sm_count,
            )
            assert workspace.c_tmp.dtype == torch.float32
            assert workspace.c_tmp.is_contiguous()
            assert workspace.c_tmp.device == torch.device("cuda", 0)
            assert workspace.c_tmp.numel() == workspace.c_tmp_elements == expected_c_tmp
            assert workspace.c_tmp_nbytes == expected_c_tmp * 4
            required_max = 0
            for in_features, out_features in geometries:
                for rows in buckets:
                    for block_rows in (8, 16, 32, 48, 64):
                        query = TrellisQuery(
                            max_rows=rows,
                            in_features=in_features,
                            out_features=out_features,
                            input_dtype="bfloat16",
                            compute_dtype="bfloat16",
                            output_dtype="bfloat16",
                            codebook="mul1",
                            bits=4,
                            output_mode="provided",
                            c_tmp_mode="provided",
                            transform_mode="extension",
                        )
                        config = TrellisConfig(
                            backend="cutedsl",
                            block_rows=block_rows,
                            tile_k=128,
                            tile_n=256 if out_features % 256 == 0 else 128,
                        )
                        required = _c_tmp_elements(query, config, sm_count)
                        required_max = max(required_max, required)
                        assert workspace.c_tmp.numel() >= required
                        assert _trellis_c_tmp_elements(
                            out_features, rows, sm_count
                        ) >= required
            assert workspace.c_tmp_elements == required_max

    records = []
    _mock_picklable_trellis_runtime(monkeypatch, records=records)
    mixed_hadamard = _mixed_hadamard()
    with FakeTensorMode():
        weight = _make_weight(256, 512, bits=3, seed=61)
        workspace = TrellisWorkspace(
            ((256, 512),),
            capacity=4,
            row_buckets=(1, 4),
            mixed=True,
            device=torch.device("cpu"),
            sm_count=188,
        )
        linear = PreparedTrellisLinear(
            weight,
            row_buckets=[1, 4],
            params_dtype=torch.bfloat16,
            hadamard_128=mixed_hadamard,
            workspace=workspace,
        )
        assert len(records) == 2
        assert all(record["c_tmp_mode"] == "provided" for record in records)
        assert all(record["c_tmp"] is workspace.c_tmp for record in records)
        assert linear.rotated_compute is None and linear.gemm_output is None
        assert linear._c_tmp is None

        records.clear()
        standalone = PreparedTrellisLinear(
            weight,
            row_buckets=[1, 4],
            params_dtype=torch.bfloat16,
            hadamard_128=mixed_hadamard,
        )
        assert len(records) == 2
        assert all(record["c_tmp_mode"] == "provided" for record in records)
        assert all(record["c_tmp"] is standalone._c_tmp for record in records)
        assert standalone._c_tmp.numel() >= _trellis_c_tmp_elements(512, 4, 188)


@pytest.mark.parametrize(
    ("world_size", "sm_count", "transform_bytes", "ctmp_bytes"),
    [
        (1, 188, 184_549_376, 49_283_072),
        (2, 188, 113_246_208, 49_283_072),
        (4, 188, 77_594_624, 49_283_072),
        (1, 48, 184_549_376, 12_582_912),
    ],
)
def test_quokka_trellis_catalog_materialized_memory_under_512_mib(
    monkeypatch, world_size, sm_count, transform_bytes, ctmp_bytes
) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    geometries = _quokka_projection_geometries(world_size)
    assert len(geometries) == 600
    buckets = (1, 2, 256, 512, 1024, 2048, 3072, 4096)
    records = []
    _mock_picklable_trellis_runtime(monkeypatch, records=records)
    mixed_hadamard = _mixed_hadamard()
    with FakeTensorMode():
        workspace = TrellisWorkspace(
            geometries,
            capacity=4096,
            row_buckets=buckets,
            mixed=True,
            device=torch.device("cpu"),
            sm_count=sm_count,
        )
        assert workspace.transform_nbytes == transform_bytes
        assert workspace.c_tmp_nbytes == ctmp_bytes
        formulas = []
        for index, (in_features, out_features) in enumerate(geometries):
            weight = _make_weight(in_features, out_features, bits=3, seed=index + 1)
            formulas.append(
                PreparedTrellisLinear(
                    weight,
                    row_buckets=buckets,
                    params_dtype=torch.bfloat16,
                    hadamard_128=mixed_hadamard,
                    workspace=workspace,
                )
            )
        assert len(records) == 600 * len(buckets)
        assert all(record["c_tmp_mode"] == "provided" for record in records)
        assert all(record["c_tmp"] is workspace.c_tmp for record in records)
        assert all(
            linear.rotated_compute is None
            and linear.gemm_output is None
            and linear.input_f16 is None
            and linear.rotated_f16 is None
            and linear.gemm_output_f16 is None
            and linear.output_f16 is None
            and linear._output is None
            and linear._c_tmp is None
            for linear in formulas
        )
        storages = {}
        for linear in formulas:
            assert set(linear._workspace_views) == set(buckets)
            for views in linear._workspace_views.values():
                assert set(views) == {"rotated_compute", "gemm_output", "c_tmp"}
                for name in ("rotated_compute", "gemm_output", "c_tmp"):
                    storage = views[name].untyped_storage()
                    storages[storage._cdata] = max(
                        storages.get(storage._cdata, 0), storage.nbytes()
                    )
        total_bytes = sum(storages.values())
        assert len(storages) == 2
        assert total_bytes == workspace.nbytes == transform_bytes + ctmp_bytes
        assert total_bytes < 512 << 20
        assert total_bytes < 240 << 20


def _compiled_graph_and_handles(linear_call, source, *, handles, graphs):
    def backend(module, examples):
        del examples
        graphs.append(module)

        def run(*arguments):
            handles.extend(value for value in arguments if type(value) is int)
            return module.forward(*arguments)

        return run

    compiled = torch.compile(linear_call, backend=backend, fullgraph=True, dynamic=False)
    return compiled(source)


def _assert_trellis_custom_op_graph(module, expected_calls):
    calls = [
        node for node in module.graph.nodes
        if node.target is torch.ops.flare.trellis_linear_run.default
    ]
    assert len(calls) == expected_calls
    for node in calls:
        handle = node.args[-1]
        assert handle.op == "placeholder"
        assert isinstance(handle.meta["example_value"], torch.SymInt)

    schema = str(torch.ops.flare.trellis_linear_run.default._schema)
    mutated = set(
        re.findall(r"Tensor\([^)]*!\)\??\s+(\w+)", schema)
    )
    assert mutated == {
        "rotated",
        "gemm_output",
        "c_tmp",
        "output",
        "input_f16",
        "rotated_f16",
        "gemm_output_f16",
        "output_f16",
    }
    assert "Tensor x," in schema
    return schema


def test_prepared_trellis_linear_custom_op_fake_trace_and_metadata(monkeypatch) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    dumps, loads = _forward_metadata_io(monkeypatch)

    records = []
    _mock_picklable_trellis_runtime(monkeypatch, records=records)
    mixed_hadamard = _mixed_hadamard()
    sources = r".*\.(?:[A-Za-z0-9_]*handle|launch_order|(?:plans|quantizers)\[\d+\])$"
    with FakeTensorMode(), torch.compiler.config.patch(unbacked_sources=sources):
        weight = _make_weight(128, 256, bits=3, seed=71)
        workspace = TrellisWorkspace(
            ((128, 256),),
            capacity=4,
            row_buckets=(4,),
            mixed=True,
            device=torch.device("cpu"),
            sm_count=188,
        )
        linear = PreparedTrellisLinear(
            weight,
            row_buckets=[4],
            params_dtype=torch.bfloat16,
            hadamard_128=mixed_hadamard,
            workspace=workspace,
        )
        source = torch.empty((4, 128), dtype=torch.bfloat16)
        output = torch.empty((4, 256), dtype=torch.bfloat16)
        graphs, handles = [], []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _compiled_graph_and_handles(
                lambda value: linear(value, output=output),
                source,
                handles=handles,
                graphs=graphs,
            )
        assert result is output
        assert handles == [linear.plans[4].handle]
        assert not [
            warning for warning in caught
            if "data pointer of FakeTensor" in str(warning.message)
        ]
        schema = _assert_trellis_custom_op_graph(graphs[0], 1)

        blob = dumps(linear)
        restored = loads(blob)
        assert restored.plans[4].handle == linear.plans[4].handle
        assert restored.workspace.c_tmp.shape == workspace.c_tmp.shape
        assert restored.workspace.c_tmp.dtype == torch.float32
        assert restored._workspace_views[4]["c_tmp"].shape == workspace.c_tmp.shape

        graphs.clear()
        handles.clear()
        restored_mode = restored.workspace.buffer.fake_mode
        with restored_mode, torch.compiler.config.patch(unbacked_sources=sources):
            restored_source = torch.empty((4, 128), dtype=torch.bfloat16)
            restored_output = torch.empty((4, 256), dtype=torch.bfloat16)
            restored_result = _compiled_graph_and_handles(
                lambda value: restored(value, output=restored_output),
                restored_source,
                handles=handles,
                graphs=graphs,
            )
        assert restored_result is restored_output
        assert handles == [restored.plans[4].handle]
        assert _assert_trellis_custom_op_graph(graphs[0], 1) == schema


def test_quokka_layer_trellis_custom_op_fake_trace_and_metadata(monkeypatch) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    dumps, loads = _forward_metadata_io(monkeypatch)

    records = []
    _mock_picklable_trellis_runtime(monkeypatch, records=records)
    mixed_hadamard = _mixed_hadamard()
    sources = r".*\.(?:[A-Za-z0-9_]*handle|launch_order|(?:plans|quantizers)\[\d+\])$"
    with FakeTensorMode(), torch.compiler.config.patch(unbacked_sources=sources):
        workspace = TrellisWorkspace(
            ((128, 256), (256, 128)),
            capacity=4,
            row_buckets=(4,),
            mixed=True,
            device=torch.device("cpu"),
            sm_count=188,
        )
        first = PreparedTrellisLinear(
            _make_weight(128, 256, bits=3, seed=81),
            row_buckets=[4],
            params_dtype=torch.bfloat16,
            hadamard_128=mixed_hadamard,
            workspace=workspace,
        )
        second = PreparedTrellisLinear(
            _make_weight(256, 128, bits=3, seed=82),
            row_buckets=[4],
            params_dtype=torch.bfloat16,
            hadamard_128=mixed_hadamard,
            workspace=workspace,
        )
        layer = _QuokkaTrellisLayer(
            first,
            second,
            torch.empty((4, 256), dtype=torch.bfloat16),
            torch.empty((4, 128), dtype=torch.bfloat16),
        )
        source = torch.empty((4, 128), dtype=torch.bfloat16)
        graphs, handles = [], []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _compiled_graph_and_handles(
                layer, source, handles=handles, graphs=graphs
            )
        assert result is layer.layer_output
        assert sorted(handles) == sorted(
            [first.plans[4].handle, second.plans[4].handle]
        )
        assert not [
            warning for warning in caught
            if "data pointer of FakeTensor" in str(warning.message)
        ]
        schema = _assert_trellis_custom_op_graph(graphs[0], 2)

        traced = make_fx(
            lambda value: layer(value),
            tracing_mode="fake",
            _allow_non_fake_inputs=True,
        )(source)
        assert len(
            [
                node for node in traced.graph.nodes
                if node.target is torch.ops.flare.trellis_linear_run.default
            ]
        ) == 2

        restored = loads(dumps(layer))
        assert restored.first.plans[4].handle == first.plans[4].handle
        assert restored.second.plans[4].handle == second.plans[4].handle
        assert restored.first.workspace.c_tmp.shape == workspace.c_tmp.shape
        graphs.clear()
        handles.clear()
        restored_mode = restored.first.workspace.buffer.fake_mode
        with restored_mode, torch.compiler.config.patch(unbacked_sources=sources):
            restored_source = torch.empty((4, 128), dtype=torch.bfloat16)
            restored_result = _compiled_graph_and_handles(
                restored, restored_source, handles=handles, graphs=graphs
            )
        assert restored_result is restored.layer_output
        assert sorted(handles) == sorted(
            [restored.first.plans[4].handle, restored.second.plans[4].handle]
        )
        assert _assert_trellis_custom_op_graph(graphs[0], 2) == schema


def test_prepared_trellis_native_accepts_reconstructed_ctmp_view_and_rejects_wrong_ptr(
    monkeypatch,
) -> None:
    import b12x.gemm.trellis_linear as trellis_linear

    records: list[dict] = []
    calls: list[dict] = []
    _mock_picklable_trellis_runtime(monkeypatch, records=records)
    monkeypatch.setattr(
        trellis_linear,
        "run",
        lambda x, *, plan, **kwargs: calls.append({"x": x, "plan": plan, **kwargs}),
    )
    mixed_hadamard = _mixed_hadamard()
    weight = _make_weight(256, 128, bits=4, seed=91)
    workspace = TrellisWorkspace(
        ((256, 128),),
        capacity=4,
        row_buckets=(4,),
        mixed=True,
        device=torch.device("cpu"),
        sm_count=188,
    )
    linear = PreparedTrellisLinear(
        weight,
        row_buckets=[4],
        params_dtype=torch.bfloat16,
        hadamard_128=mixed_hadamard,
        workspace=workspace,
    )
    x = torch.zeros((4, 256), dtype=torch.bfloat16)
    views = workspace.buffers(4, 256, 128)
    out = torch.zeros((4, 128), dtype=torch.bfloat16)
    # Reconstructed AOT view: distinct Python tensor object sharing exact data_ptr/extent.
    reconstructed_ctmp = workspace.c_tmp.view(-1)
    assert reconstructed_ctmp is not workspace.c_tmp
    assert reconstructed_ctmp.data_ptr() == workspace.c_tmp.data_ptr()
    got = linear._run_native(
        4,
        x,
        rotated=views["rotated_compute"],
        gemm_output=views["gemm_output"],
        c_tmp=reconstructed_ctmp,
        output=out,
    )
    assert got is out
    assert len(calls) == 1

    # Distinct storage with different data_ptr must still fail loudly.
    wrong_ctmp = torch.zeros_like(workspace.c_tmp)
    assert wrong_ctmp.data_ptr() != workspace.c_tmp.data_ptr()
    with pytest.raises(ValueError, match="prepared shared reduction buffer"):
        linear._run_native(
            4,
            x,
            rotated=views["rotated_compute"],
            gemm_output=views["gemm_output"],
            c_tmp=wrong_ctmp,
            output=out,
        )
