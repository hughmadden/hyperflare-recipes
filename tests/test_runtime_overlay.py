# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for DeepSeek-V4.1 runtime overlay parameters, buffers, and contract bindings."""

import pytest
import torch

from hyperflare_recipes.components.runtime_overlay import (
    DEFAULT_POOL_VECTORS,
    NUM_SITES,
    OVERLAY_META_BUFFER,
    OVERLAY_POOL_BUFFER,
    OVERLAY_SCALES_BUFFER,
    OVERLAY_SLOT_PARAMETER,
    RuntimeOverlayState,
    overlay_state_bytes,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters


def test_deepseek41_parameters_default_overlays_disabled():
    params = DeepSeek41Parameters()
    assert params.max_overlays == 0
    assert params.overlay_pool_vectors == DEFAULT_POOL_VECTORS
    assert overlay_state_bytes(0, 40, 5120) == 0


def test_deepseek41_parameters_overlay_bounds():
    params = DeepSeek41Parameters(max_overlays=4, overlay_pool_vectors=512)
    assert params.max_overlays == 4
    expected_bytes = (4 * NUM_SITES * 40 * 4 * 4) + (4 * NUM_SITES * 40 * 4) + (512 * 5120 * 4)
    assert overlay_state_bytes(4, 40, 5120, pool_vectors=512) == expected_bytes

    for bad in (-1, 17, True):
        with pytest.raises(ValueError):
            DeepSeek41Parameters(max_overlays=bad)
    for bad in (0, 4097, False):
        with pytest.raises(ValueError):
            DeepSeek41Parameters(overlay_pool_vectors=bad)


def test_runtime_overlay_state_buffers_and_core_parameter():
    state = RuntimeOverlayState.allocate(
        max_overlays=4,
        num_layers=40,
        hidden_size=5120,
        request_capacity=32,
        device="cpu",
        pool_vectors=64,
    )
    bufs = state.buffers()
    assert set(bufs) == {
        OVERLAY_SLOT_PARAMETER,
        OVERLAY_META_BUFFER,
        OVERLAY_SCALES_BUFFER,
        OVERLAY_POOL_BUFFER,
    }
    assert tuple(bufs[OVERLAY_SLOT_PARAMETER].shape) == (32,)
    assert bufs[OVERLAY_SLOT_PARAMETER].dtype == torch.float32
    assert tuple(bufs[OVERLAY_META_BUFFER].shape) == (4, NUM_SITES, 40, 4)
    assert bufs[OVERLAY_META_BUFFER].dtype == torch.int32
    assert tuple(bufs[OVERLAY_SCALES_BUFFER].shape) == (4, NUM_SITES, 40)
    assert bufs[OVERLAY_SCALES_BUFFER].dtype == torch.float32
    assert tuple(bufs[OVERLAY_POOL_BUFFER].shape) == (64, 5120)
    assert bufs[OVERLAY_POOL_BUFFER].dtype == torch.float32

    # All-zero initial storage is guaranteed identity (rank == 0, c_off_p1 == 0, alpha == 0.0)
    assert int(state.meta.abs().sum().item()) == 0
    assert float(state.scales.abs().sum().item()) == 0.0
    assert float(state.pool.abs().sum().item()) == 0.0

    (cp,) = state.core_parameters()
    assert cp["name"] == OVERLAY_SLOT_PARAMETER
    assert cp["default_value"] == 0.0
    assert cp["range"] == {"min": 0.0, "max": 4.0}
    binding = state.input_binding()
    assert binding["buffer"] == OVERLAY_SLOT_PARAMETER
    assert binding["parameter"] == OVERLAY_SLOT_PARAMETER
