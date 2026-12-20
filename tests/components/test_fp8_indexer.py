# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP8 index declarations reject invalid head-weight multipliers."""

import pytest

from hyperflare_recipes.components.fp8_indexer import PreparedFP8Indexer


@pytest.mark.parametrize("scale", [0, -1, float("inf"), -float("inf"), float("nan"), True, "1", [1]])
def test_head_weight_scale_requires_a_finite_positive_scalar(scale):
    with pytest.raises(ValueError, match="finite positive scalar"):
        PreparedFP8Indexer(None, None, None, None, None, None, None, mode="decode", session=None,
            name="index", workspace=None, buffers=None, head_weight_scale=scale)


@pytest.mark.parametrize("field", ["hadamard", "key_power_of_two"])
@pytest.mark.parametrize("value", [0, 1, None, "false"])
def test_quantization_declarations_require_booleans(field, value):
    with pytest.raises(ValueError, match="must be booleans"):
        PreparedFP8Indexer(None, None, None, None, None, None, None, mode="decode", session=None,
            name="index", workspace=None, buffers=None, **{field: value})


@pytest.mark.parametrize(
    ("capability", "expected_hw_e2m1"),
    [((8, 9), False), ((9, 0), False), ((10, 0), True), ((12, 0), True), ((12, 1), True)],
)
def test_e2m1_triton_kernels_gate_hw_ptx_by_compute_capability(monkeypatch, capability, expected_hw_e2m1):
    """SM89/pre-Blackwell GPUs must pass USE_HW_E2M1=False to avoid cvt.e2m1x2 PTX errors."""
    from types import SimpleNamespace
    import torch

    from hyperflare_recipes.components import mxfp4_indexer
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention

    captured = []

    class _RecordingGrid:
        def __init__(self, kernel):
            self._kernel = kernel

        def __getitem__(self, _grid):
            def _launcher(*args, **kwargs):
                kname = getattr(
                    self._kernel,
                    "__name__",
                    getattr(getattr(self._kernel, "fn", None), "__name__", str(self._kernel)),
                )
                captured.append((kname, kwargs.get("USE_HW_E2M1")))
            return _launcher

    def _recording_wrap(kernel):
        return _RecordingGrid(kernel)

    class _FakeCudaTensor:
        def __init__(self, shape, strides=(1, 1)):
            self.shape = shape
            self._strides = strides
            self.is_cuda = True
            self.device = torch.device("cuda", 0)

        def stride(self, dim):
            return self._strides[dim]

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: capability)
    monkeypatch.setattr(torch.library, "wrap_triton", _recording_wrap)

    keys = _FakeCudaTensor((4, 128), (128, 1))
    kw = _FakeCudaTensor((128,), (1,))
    latent = _FakeCudaTensor((4, 512), (512, 1))
    angles = _FakeCudaTensor((4, 64), (64, 1))
    idx_cache = _FakeCudaTensor((2, 128 * 68), (128 * 68, 1))
    lat_cache = _FakeCudaTensor((2, 128 * 288), (128 * 288, 1))
    slots = _FakeCudaTensor((4,), (1,))

    ds_attention._index_norm_rotate_and_quantize(keys, kw, latent, angles, idx_cache, slots, 1e-6)
    assert captured[-1] == ("_index_norm_rotate_quant_kernel", expected_hw_e2m1)

    ds_attention._index_norm_rotate_quant_and_cache(
        keys, kw, latent, angles, idx_cache, lat_cache, slots, 1e-6, 128
    )
    assert captured[-1] == ("_index_norm_rotate_quant_cache_kernel", expected_hw_e2m1)

    # Explicit use_hw_e2m1 bypasses get_device_capability (compile_pool worker safety).
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev: (_ for _ in ()).throw(AssertionError("should not query CUDA when explicit")),
    )
    ds_attention._index_norm_rotate_and_quantize(
        keys, kw, latent, angles, idx_cache, slots, 1e-6, use_hw_e2m1=False
    )
    assert captured[-1] == ("_index_norm_rotate_quant_kernel", False)
    ds_attention._index_norm_rotate_quant_and_cache(
        keys, kw, latent, angles, idx_cache, lat_cache, slots, 1e-6, 128, use_hw_e2m1=True
    )
    assert captured[-1] == ("_index_norm_rotate_quant_cache_kernel", True)

    # Verify mxfp4_indexer.quantize_q_mxfp4_with_rope fallback kernel also gates USE_HW_E2M1.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: capability)
    monkeypatch.setattr(mxfp4_indexer, "_dsa_quantize_supports_angles", lambda: False)
    mxfp4_seen = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(*args, **kwargs):
                mxfp4_seen.append(kwargs.get("USE_HW_E2M1"))
            return _launch

    monkeypatch.setattr(mxfp4_indexer, "_quantize_q_mxfp4_with_rope_kernel", _FakeKernel())
    q = _FakeCudaTensor((4, 32, 128))
    packed = _FakeCudaTensor((4, 32, 64))
    scales = _FakeCudaTensor((4, 32, 4))
    mxfp4_indexer.quantize_q_mxfp4_with_rope(q, angles, packed, scales, plan=None)
    assert mxfp4_seen == [expected_hw_e2m1]

