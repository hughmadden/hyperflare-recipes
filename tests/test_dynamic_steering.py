# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for fixed-address 4-stream Sinkhorn mHC dynamic steering & ablation."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dynamic_steering import (
    ADD_MASK_PLAIN_BIT,
    ADD_MASK_RMS_BIT,
    BOS_SINK_RMS_THRESHOLD,
    DYNAMIC_STEERING_BUFFER_NAMES,
    MAX_DYNAMIC_ABLATE,
    DynamicSteeringBuffers,
    apply_dynamic_steering,
    estimate_dynamic_steering_bytes,
)
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer


def _bf16_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint16)


def _reference_dynamic_steering_step(
    residual: torch.Tensor,
    *,
    layer_idx: int,
    ablate_entries: list[tuple[int, int, int, bool, list[float], torch.Tensor]],
    add_plain: torch.Tensor | None = None,
    add_rms: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference implementation matching 4-stream mHC ablation -> plain add -> CoordRMS add."""
    out = residual.clone()
    rows, streams, hidden = out.shape
    assert streams == 4
    for m in range(rows):
        for s in range(4):
            h = out[m, s].float()
            # 1. Sequential directional ablation.
            for l_start, l_end, s_mask, pos_only, betas, direction in ablate_entries:
                if not (l_start <= layer_idx <= l_end):
                    continue
                if (s_mask & (1 << s)) == 0:
                    continue
                beta = float(betas[s])
                if beta == 0.0:
                    continue
                u = direction.float()
                dot = float(torch.dot(h, u).item())
                sq = float(torch.dot(h, h).item())
                is_sink = pos_only and (sq > (BOS_SINK_RMS_THRESHOLD ** 2) * hidden)
                if is_sink or (pos_only and dot <= 0.0) or dot == 0.0:
                    continue
                h = (h - beta * dot * u).to(out.dtype).float()
            # 2. Plain additive steering.
            if add_plain is not None:
                h = (h + add_plain[s].float()).to(out.dtype).float()
            # 3. Live per-stream CoordRMS-matched additive steering with BOS-sink guard.
            if add_rms is not None:
                rms = math.sqrt(float(torch.dot(h, h).item()) / hidden + 1e-6)
                if rms <= BOS_SINK_RMS_THRESHOLD:
                    h = (h + rms * add_rms[s].float()).to(out.dtype).float()
            out[m, s] = h.to(out.dtype)
    return out


def test_dynamic_steering_buffer_layout_and_byte_count():
    bufs = DynamicSteeringBuffers.allocate("cpu", num_layers=40, hidden_size=5120)
    assert bufs.nbytes == estimate_dynamic_steering_bytes(num_layers=40, hidden_size=5120)
    named = bufs.buffers()
    assert tuple(named.keys()) == DYNAMIC_STEERING_BUFFER_NAMES
    assert named["obs_steer_flags"].shape == (2,)
    assert named["obs_steer_flags"].dtype == torch.int32
    assert named["obs_steer_ablate_dirs"].shape == (MAX_DYNAMIC_ABLATE, 5120)
    assert named["obs_steer_ablate_dirs"].dtype == torch.float32
    assert named["obs_steer_ablate_meta"].shape == (MAX_DYNAMIC_ABLATE, 4)
    assert named["obs_steer_ablate_betas"].shape == (MAX_DYNAMIC_ABLATE, 4)
    assert named["obs_steer_add_mask"].shape == (40,)
    assert named["obs_steer_add_plain"].shape == (40, 4, 5120)
    assert named["obs_steer_add_plain"].dtype == torch.float32
    assert named["obs_steer_add_rms"].shape == (40, 4, 5120)
    assert named["obs_steer_add_rms"].dtype == torch.float32


def test_dynamic_steering_zero_ulp_when_inactive_or_untouched():
    hidden = 256
    bufs = DynamicSteeringBuffers.allocate("cpu", num_layers=8, hidden_size=hidden)
    gen = torch.Generator().manual_seed(11)
    res = torch.randn((4, 4, hidden), generator=gen, dtype=torch.bfloat16)
    bits = _bf16_bits(res).clone()
    bits[0, 0, 0] = 0x8000  # -0.0
    bits[2, 3, 7] = 0x7FC3  # NaN payload
    res = bits.view(torch.bfloat16)

    # Flags == [0, 0] -> immediate return, 0-ULP.
    out = res.clone()
    apply_dynamic_steering(out, bufs, layer_idx=3)
    assert torch.equal(_bf16_bits(out), bits)

    # Configure ablation on layers 2..4 streams {0, 2} only, and plain add on layer 5 only.
    u = torch.randn((hidden,), generator=gen, dtype=torch.float32)
    u = u / u.norm()
    bufs.obs_steer_ablate_dirs[0].copy_(u.to(torch.bfloat16))
    bufs.obs_steer_ablate_meta[0] = torch.tensor([2, 4, 0b0101, 0], dtype=torch.int32)
    bufs.obs_steer_ablate_betas[0] = torch.tensor([1.0, 1.0, 0.5, 1.0], dtype=torch.float32)
    bufs.obs_steer_add_mask[5] = ADD_MASK_PLAIN_BIT
    bufs.obs_steer_add_plain[5].fill_(0.25)
    bufs.obs_steer_flags[0] = 1
    bufs.obs_steer_flags[1] = 1

    # Layer 1 has no active ablation and no additive mask -> 0-ULP.
    out_l1 = res.clone()
    apply_dynamic_steering(out_l1, bufs, layer_idx=1)
    assert torch.equal(_bf16_bits(out_l1), bits)

    # Layer 3 touches streams 0 and 2 ONLY -> streams 1 and 3 stay 0-ULP bit-exact.
    out_l3 = res.clone()
    apply_dynamic_steering(out_l3, bufs, layer_idx=3)
    assert torch.equal(_bf16_bits(out_l3[:, 1]), bits[:, 1])
    assert torch.equal(_bf16_bits(out_l3[:, 3]), bits[:, 3])
    assert not torch.equal(_bf16_bits(out_l3[:, 0]), bits[:, 0])
    assert not torch.equal(_bf16_bits(out_l3[:, 2]), bits[:, 2])

    # Clear restores 0-ULP everywhere.
    bufs.clear()
    out_cleared = res.clone()
    apply_dynamic_steering(out_cleared, bufs, layer_idx=3)
    assert torch.equal(_bf16_bits(out_cleared), bits)


def test_directional_ablation_positive_only_and_multi_entry_composition():
    hidden = 256
    bufs = DynamicSteeringBuffers.allocate("cpu", num_layers=6, hidden_size=hidden)
    gen = torch.Generator().manual_seed(42)

    # Construct two non-orthogonal unit directions to test exact sequential composition.
    u0 = torch.randn((hidden,), generator=gen, dtype=torch.float32)
    u0 = (u0 / u0.norm()).to(torch.bfloat16)
    u1 = torch.randn((hidden,), generator=gen, dtype=torch.float32)
    u1 = (u1 / u1.norm()).to(torch.bfloat16)

    # Row 0: positive projection onto u0; Row 1: strictly negative projection onto u0; Row 2: normal random.
    res = torch.randn((3, 4, hidden), generator=gen, dtype=torch.bfloat16) * 0.5
    res[0, 0] = (u0.float() * 4.0).to(torch.bfloat16)  # dot > 0, rms << 10
    res[1, 0] = (-u0.float() * 4.0).to(torch.bfloat16)  # dot < 0 -> skipped under positive_only=1
    neg_bits = _bf16_bits(res[1, 0]).clone()

    bufs.obs_steer_ablate_dirs[0].copy_(u0)
    bufs.obs_steer_ablate_meta[0] = torch.tensor([1, 3, 0b1111, 1], dtype=torch.int32)  # positive_only=1
    bufs.obs_steer_ablate_betas[0] = torch.tensor([1.0, 0.5, 0.25, 0.0], dtype=torch.float32)

    bufs.obs_steer_ablate_dirs[1].copy_(u1)
    bufs.obs_steer_ablate_meta[1] = torch.tensor([2, 4, 0b0110, 0], dtype=torch.int32)  # streams 1 & 2, signed
    bufs.obs_steer_ablate_betas[1] = torch.tensor([0.8, 0.75, 1.25, 0.9], dtype=torch.float32)
    bufs.obs_steer_flags[0] = 2

    out = res.clone()
    apply_dynamic_steering(out, bufs, layer_idx=2)

    # Row 1 stream 0 had negative dot with u0 and stream 0 is excluded from entry 1 -> 0-ULP!
    assert torch.equal(_bf16_bits(out[1, 0]), neg_bits)

    ref = _reference_dynamic_steering_step(
        res,
        layer_idx=2,
        ablate_entries=[
            (1, 3, 0b1111, True, [1.0, 0.5, 0.25, 0.0], u0),
            (2, 4, 0b0110, False, [0.8, 0.75, 1.25, 0.9], u1),
        ],
    )
    assert torch.equal(_bf16_bits(out), _bf16_bits(ref))


def test_bos_attention_sink_guard_on_ablation_and_rms_steering():
    """Verify CoordRMS > 10.0 skips BOTH positive_only ablation and live RMS-matched add."""
    hidden = 256
    bufs = DynamicSteeringBuffers.allocate("cpu", num_layers=4, hidden_size=hidden)
    gen = torch.Generator().manual_seed(99)

    u = torch.zeros((hidden,), dtype=torch.bfloat16)
    u[0] = 1.0
    # Row 0: BOS attention-sink token with CoordRMS = 25.0 (> 10.0).
    # Row 1: Normal content token with CoordRMS = 2.0 (<= 10.0).
    res = torch.zeros((2, 4, hidden), dtype=torch.bfloat16)
    res[0].fill_(25.0)
    res[1].fill_(2.0)
    sink_bits = _bf16_bits(res[0]).clone()

    # Configure positive_only ablation + RMS-matched additive steering (NO plain add).
    bufs.obs_steer_ablate_dirs[0].copy_(u)
    bufs.obs_steer_ablate_meta[0] = torch.tensor([0, 3, 0b1111, 1], dtype=torch.int32)
    bufs.obs_steer_ablate_betas[0] = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)

    rms_vec = torch.randn((4, hidden), generator=gen, dtype=torch.bfloat16) * 0.2
    bufs.obs_steer_add_rms[1].copy_(rms_vec)
    bufs.obs_steer_add_mask[1] = ADD_MASK_RMS_BIT
    bufs.obs_steer_flags[0] = 1
    bufs.obs_steer_flags[1] = 1

    out = res.clone()
    apply_dynamic_steering(out, bufs, layer_idx=1)

    # BOS sink row (rms=25.0 > 10.0) MUST be completely untouched (0-ULP)!
    assert torch.equal(_bf16_bits(out[0]), sink_bits)
    # Normal row (rms=2.0 <= 10.0) MUST be both ablated and RMS-steered.
    assert not torch.equal(_bf16_bits(out[1]), _bf16_bits(res[1]))

    ref = _reference_dynamic_steering_step(
        res,
        layer_idx=1,
        ablate_entries=[(0, 3, 0b1111, True, [1.0, 1.0, 1.0, 1.0], u)],
        add_rms=rms_vec,
    )
    assert torch.equal(_bf16_bits(out), _bf16_bits(ref))


def test_full_three_stage_order_ablate_then_plain_then_live_rms():
    """Verify exact 3-stage ordering: live CoordRMS is computed AFTER ablation and plain add."""
    hidden = 256
    bufs = DynamicSteeringBuffers.allocate("cpu", num_layers=4, hidden_size=hidden)
    gen = torch.Generator().manual_seed(1234)

    res = torch.randn((3, 4, hidden), generator=gen, dtype=torch.bfloat16)
    u = torch.randn((hidden,), generator=gen, dtype=torch.float32)
    u = (u / u.norm()).to(torch.bfloat16)
    plain_vec = torch.randn((4, hidden), generator=gen, dtype=torch.bfloat16) * 0.3
    rms_vec = torch.randn((4, hidden), generator=gen, dtype=torch.bfloat16) * 0.25

    bufs.obs_steer_ablate_dirs[0].copy_(u)
    bufs.obs_steer_ablate_meta[0] = torch.tensor([2, 2, 0b1111, 0], dtype=torch.int32)
    bufs.obs_steer_ablate_betas[0] = torch.tensor([0.9, 0.4, 1.1, 0.7], dtype=torch.float32)
    bufs.obs_steer_add_plain[2].copy_(plain_vec)
    bufs.obs_steer_add_rms[2].copy_(rms_vec)
    bufs.obs_steer_add_mask[2] = ADD_MASK_PLAIN_BIT | ADD_MASK_RMS_BIT
    bufs.obs_steer_flags[0] = 1
    bufs.obs_steer_flags[1] = 1

    out = res.clone()
    apply_dynamic_steering(out, bufs, layer_idx=2)
    ref = _reference_dynamic_steering_step(
        res,
        layer_idx=2,
        ablate_entries=[(2, 2, 0b1111, False, [0.9, 0.4, 1.1, 0.7], u)],
        add_plain=plain_vec,
        add_rms=rms_vec,
    )
    assert torch.equal(_bf16_bits(out), _bf16_bits(ref))


def test_prepared_layer_post_steering_hook():
    """Verify PreparedLayer._apply_post_steering runs at layer.index right after post()."""
    hidden = 128
    bufs = DynamicSteeringBuffers.allocate("cpu", num_layers=4, hidden_size=hidden)
    bufs.obs_steer_add_plain[2].fill_(0.5)
    bufs.obs_steer_add_mask[2] = ADD_MASK_PLAIN_BIT
    bufs.obs_steer_flags[1] = 1

    layer = object.__new__(PreparedLayer)
    layer.index = 2
    layer.dynamic_steering = bufs

    res = torch.ones((2, 4, hidden), dtype=torch.bfloat16)
    steered = layer._apply_post_steering(res)
    assert steered is res
    assert torch.allclose(steered.float(), torch.full_like(steered, 1.5, dtype=torch.float32))


def test_steered_carry_mhc_and_steered_post_preserve_defer_pipeline():
    """Verify _SteeredCarryMHC and _SteeredPost steer layer L-1 between carry_post and pre-only MHC."""
    from hyperflare_recipes.recipes.deepseek41.decoder import _SteeredCarryMHC, _SteeredPost

    hidden = 128
    bufs = DynamicSteeringBuffers.allocate("cpu", num_layers=4, hidden_size=hidden)
    bufs.obs_steer_add_plain[1].fill_(0.25)
    bufs.obs_steer_add_mask[1] = ADD_MASK_PLAIN_BIT
    bufs.obs_steer_flags[1] = 1

    calls: list[str] = []

    class _FakePost:
        plan = "post_plan"

        def functional(self):
            calls.append("post.functional")
            return self

        def __call__(self, mlp, res, post, comb, out=None):
            calls.append("post.call")
            return (res.float() + mlp[:, None, :].float()).to(torch.bfloat16)

    class _FakeInnerHC:
        plan = "inner_plan"
        dense_projection = None

        def functional(self):
            calls.append("inner.functional")
            return self

        def __call__(self, res, *, pre_mix=None, pre_out=None):
            calls.append("inner.call")
            return res, None, None, res.mean(dim=1)

        def post_y_norm(self, res, *, pre_mix, mma_pads=None):
            calls.append("inner.post_y_norm")
            return res, res.mean(dim=1), None, None

    wrapper = _SteeredCarryMHC(_FakePost(), _FakeInnerHC(), bufs, layer_idx=1)
    wrapper.functional()
    wrapper.dense_projection = "qkv_a"
    assert wrapper.inner_hc.dense_projection == "qkv_a"
    assert wrapper.plan == "inner_plan"

    mlp = torch.full((2, hidden), 0.5, dtype=torch.bfloat16)
    res_in = torch.ones((2, 4, hidden), dtype=torch.bfloat16)
    res_out, _, _, norm = wrapper(mlp, res_in, None, None, pre_mix=None, pre_out=None)
    assert calls == ["post.functional", "inner.functional", "post.call", "inner.call"]
    assert torch.allclose(res_out.float(), torch.full_like(res_out, 1.75, dtype=torch.float32))
    assert torch.allclose(norm.float(), torch.full_like(norm, 1.75, dtype=torch.float32))

    # SplitLaggedMHC post_y_norm path steers layer L-1 before inner pre_only post_y_norm.
    res_split, norm_split, _, _ = wrapper.post_y_norm(mlp, res_in, None, None, pre_mix=torch.zeros(1))
    assert torch.allclose(res_split.float(), torch.full_like(res_split, 1.75, dtype=torch.float32))
    assert torch.allclose(norm_split.float(), torch.full_like(norm_split, 1.75, dtype=torch.float32))

    # _SteeredPost wraps Engram incoming_post cleanly.
    sp = _SteeredPost(_FakePost(), bufs, layer_idx=1)
    assert sp.plan == "post_plan"
    sp_out = sp(mlp, res_in, None, None)
    assert torch.allclose(sp_out.float(), torch.full_like(sp_out, 1.75, dtype=torch.float32))

    # Clearing flags restores strict 0-ULP parity on carry path.
    bufs.clear()
    res_idle, _, _, _ = wrapper(mlp, res_in, None, None, pre_mix=None, pre_out=None)
    expected_idle = (res_in.float() + mlp[:, None, :].float()).to(torch.bfloat16)
    assert torch.equal(_bf16_bits(res_idle), _bf16_bits(expected_idle))


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")
def test_dynamic_steering_triton_kernel_interpret_parity():
    """Execute _dynamic_steering_4stream_kernel on CPU via TRITON_INTERPRET=1."""
    from hyperflare_recipes.components.dynamic_steering import _dynamic_steering_4stream_kernel

    hidden = 256
    bufs = DynamicSteeringBuffers.allocate("cpu", num_layers=4, hidden_size=hidden)
    gen = torch.Generator().manual_seed(321)

    res = torch.randn((3, 4, hidden), generator=gen, dtype=torch.bfloat16)
    res[0].fill_(25.0)  # BOS attention-sink row (> 10.0)
    u = torch.randn((hidden,), generator=gen, dtype=torch.float32)
    u = u / u.norm()
    plain_vec = torch.randn((4, hidden), generator=gen, dtype=torch.float32) * 0.2
    rms_vec = torch.randn((4, hidden), generator=gen, dtype=torch.float32) * 0.2

    bufs.obs_steer_ablate_dirs[0].copy_(u)
    bufs.obs_steer_ablate_meta[0] = torch.tensor([1, 2, 0b1111, 1], dtype=torch.int32)
    bufs.obs_steer_ablate_betas[0] = torch.tensor([1.0, 0.5, 0.25, 0.0], dtype=torch.float32)
    bufs.obs_steer_add_plain[1].copy_(plain_vec)
    bufs.obs_steer_add_rms[1].copy_(rms_vec)
    bufs.obs_steer_add_mask[1] = ADD_MASK_PLAIN_BIT | ADD_MASK_RMS_BIT
    bufs.obs_steer_flags[0] = 1
    bufs.obs_steer_flags[1] = 1

    out_ref = res.clone()
    apply_dynamic_steering(out_ref, bufs, layer_idx=1)

    out_tri = res.clone()
    _dynamic_steering_4stream_kernel[(4, 3)](
        bufs.obs_steer_flags,
        bufs.obs_steer_flags,
        bufs.obs_steer_ablate_dirs,
        bufs.obs_steer_ablate_meta,
        bufs.obs_steer_ablate_betas,
        bufs.obs_steer_add_mask,
        bufs.obs_steer_add_plain,
        bufs.obs_steer_add_rms,
        out_tri,
        out_tri.stride(0),
        out_tri.stride(1),
        1,
        HIDDEN=hidden,
        MAX_ABLATE=MAX_DYNAMIC_ABLATE,
        BLOCK_D=128,
        HAS_SUPPRESS=False,
    )
    # Three sequential BF16 stages (ablation, plain add, RMS add) under Triton's CPU
    # interpreter truncate FP32->BF16 toward zero (1 ULP per stage; 1 ULP at 25.0 = 0.125).
    # Verify row 0 (BOS sink: only plain add runs) matches within 1 BF16 ULP, and active
    # rows 1..2 match within 3 BF16 ULPs (~0.05 at magnitude 2-3).
    row0_ulps = (_bf16_bits(out_tri[0]).to(torch.int32) - _bf16_bits(out_ref[0]).to(torch.int32)).abs()
    assert int(row0_ulps.max().item()) <= 1
    assert torch.allclose(out_tri[1:].float(), out_ref[1:].float(), atol=6e-2, rtol=3e-2)

    # Verify BOS-sink guard skips row 0 bit-exact when plain add is disabled.
    bufs.obs_steer_add_mask[1] = ADD_MASK_RMS_BIT
    out_sink_only = res.clone()
    sink_before = _bf16_bits(out_sink_only[0]).clone()
    _dynamic_steering_4stream_kernel[(4, 3)](
        bufs.obs_steer_flags,
        bufs.obs_steer_flags,
        bufs.obs_steer_ablate_dirs,
        bufs.obs_steer_ablate_meta,
        bufs.obs_steer_ablate_betas,
        bufs.obs_steer_add_mask,
        bufs.obs_steer_add_plain,
        bufs.obs_steer_add_rms,
        out_sink_only,
        out_sink_only.stride(0),
        out_sink_only.stride(1),
        1,
        HIDDEN=hidden,
        MAX_ABLATE=MAX_DYNAMIC_ABLATE,
        BLOCK_D=128,
        HAS_SUPPRESS=False,
    )
    assert torch.equal(_bf16_bits(out_sink_only[0]), sink_before)

    # Active suppress_flag=1 bypasses steering bit-exact without modifying obs_steer_flags.
    suppress_on = torch.tensor([1], dtype=torch.int32)
    out_suppressed = res.clone()
    bits_sup_before = _bf16_bits(out_suppressed).clone()
    _dynamic_steering_4stream_kernel[(4, 3)](
        bufs.obs_steer_flags,
        suppress_on,
        bufs.obs_steer_ablate_dirs,
        bufs.obs_steer_ablate_meta,
        bufs.obs_steer_ablate_betas,
        bufs.obs_steer_add_mask,
        bufs.obs_steer_add_plain,
        bufs.obs_steer_add_rms,
        out_suppressed,
        out_suppressed.stride(0),
        out_suppressed.stride(1),
        1,
        HIDDEN=hidden,
        MAX_ABLATE=MAX_DYNAMIC_ABLATE,
        BLOCK_D=128,
        HAS_SUPPRESS=True,
    )
    assert torch.equal(_bf16_bits(out_suppressed), bits_sup_before)
    assert bufs.obs_steer_flags.tolist() == [1, 1]

    # Inactive flags -> 0-ULP bit-exact.
    bufs.clear()
    out_idle = res.clone()
    bits_before = _bf16_bits(out_idle).clone()
    _dynamic_steering_4stream_kernel[(4, 3)](
        bufs.obs_steer_flags,
        bufs.obs_steer_flags,
        bufs.obs_steer_ablate_dirs,
        bufs.obs_steer_ablate_meta,
        bufs.obs_steer_ablate_betas,
        bufs.obs_steer_add_mask,
        bufs.obs_steer_add_plain,
        bufs.obs_steer_add_rms,
        out_idle,
        out_idle.stride(0),
        out_idle.stride(1),
        1,
        HIDDEN=hidden,
        MAX_ABLATE=MAX_DYNAMIC_ABLATE,
        BLOCK_D=128,
        HAS_SUPPRESS=False,
    )
    assert torch.equal(_bf16_bits(out_idle), bits_before)
