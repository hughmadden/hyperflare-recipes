# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for observatory probe, patch, live tap, and residual-to-logit projection."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dynamic_steering import (
    ADD_MASK_PLAIN_BIT,
    DynamicSteeringBuffers,
)
from hyperflare_recipes.components.lexotomy import LexotomyBuffers
from hyperflare_recipes.components.observatory import (
    OBS_HIDDEN_DIM,
    OBS_LIVE_TAP_LAYERS,
    OBS_NUM_LAYERS,
    OBS_NUM_LIVE_TAPS,
    OBS_PATCH_MODE_ADDITIVE,
    OBS_PATCH_MODE_DIRECTIONAL_ABLATE,
    OBS_PATCH_MODE_RMS_MATCHED,
    OBS_PROBE_MAX_TOKENS,
    OBS_VOCAB_SIZE,
    OBSERVATORY_BUFFER_NAMES,
    ObservatoryBuffers,
    apply_obs_patch,
    capture_obs_live_tap_final,
    capture_obs_live_tap_layer,
    capture_obs_probe_final,
    capture_obs_probe_layer,
    estimate_observatory_bytes,
    obs_proj_capture_logits,
    obs_proj_override_hidden,
    select_live_tap_indices,
)


def _bf16_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint16)


def _f32_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint32)


def test_observatory_buffer_layout_names_and_exact_byte_count():
    """Verify exact 16 buffer names, shapes, dtypes, and byte estimate at request_capacity=16."""
    obs = ObservatoryBuffers.allocate(16, "cpu")
    bufs = obs.buffers()
    assert tuple(bufs.keys()) == OBSERVATORY_BUFFER_NAMES
    assert len(bufs) == 16

    assert bufs["obs_tap_enable"].shape == (1,) and bufs["obs_tap_enable"].dtype == torch.int32
    assert bufs["obs_tap_written_seq"].shape == (1,) and bufs["obs_tap_written_seq"].dtype == torch.int64
    assert bufs["obs_tap_buf"].shape == (16, 8, 5120) and bufs["obs_tap_buf"].dtype == torch.bfloat16
    assert bufs["obs_probe_enable"].shape == (1,) and bufs["obs_probe_enable"].dtype == torch.int32
    assert bufs["obs_probe_pos_start"].shape == (1,) and bufs["obs_probe_pos_start"].dtype == torch.int32
    assert bufs["obs_probe_layer_mask"].shape == (40,) and bufs["obs_probe_layer_mask"].dtype == torch.int32
    assert bufs["obs_probe_capture_final"].shape == (1,) and bufs["obs_probe_capture_final"].dtype == torch.int32
    assert bufs["obs_probe_layers"].shape == (40, 512, 5120) and bufs["obs_probe_layers"].dtype == torch.bfloat16
    assert bufs["obs_probe_final"].shape == (512, 5120) and bufs["obs_probe_final"].dtype == torch.bfloat16
    assert bufs["obs_patch_enable"].shape == (1,) and bufs["obs_patch_enable"].dtype == torch.int32
    assert bufs["obs_patch_meta"].shape == (5,) and bufs["obs_patch_meta"].dtype == torch.int32
    assert bufs["obs_patch_params"].shape == (2,) and bufs["obs_patch_params"].dtype == torch.float32
    assert bufs["obs_patch_vec"].shape == (5120,) and bufs["obs_patch_vec"].dtype == torch.float32
    assert bufs["obs_proj_enable"].shape == (1,) and bufs["obs_proj_enable"].dtype == torch.int32
    assert bufs["obs_proj_in"].shape == (16, 5120) and bufs["obs_proj_in"].dtype == torch.float32
    assert bufs["obs_proj_logits"].shape == (16, 129280) and bufs["obs_proj_logits"].dtype == torch.float32

    assert obs.nbytes == 224_891_100
    assert estimate_observatory_bytes(16) == 224_891_100
    assert obs.nbytes == estimate_observatory_bytes(16)

    for idx, layer_idx in enumerate(OBS_LIVE_TAP_LAYERS):
        assert obs.live_tap_index(layer_idx) == idx
    assert obs.live_tap_index(0) is None
    assert obs.live_tap_index(39) is None


def test_observatory_zero_ulp_idle_parity_all_kernels():
    """When enable words are 0, every observatory hook performs zero writes (0-ULP parity)."""
    obs = ObservatoryBuffers.allocate(
        4, "cpu", num_layers=8, hidden_size=128, vocab_size=256, probe_max_tokens=16
    )
    gen = torch.Generator().manual_seed(7)

    # Populate non-zero metadata/vecs/buffers while keeping all enable words == 0.
    obs.obs_patch_meta.copy_(torch.tensor([0, 7, 1, OBS_PATCH_MODE_ADDITIVE, 0], dtype=torch.int32))
    obs.obs_patch_params.copy_(torch.tensor([2.5, 0.8], dtype=torch.float32))
    obs.obs_patch_vec.fill_(1.25)
    obs.obs_probe_layer_mask.fill_(1)
    obs.obs_probe_capture_final.fill_(1)
    obs.obs_probe_layers.fill_(3.0)
    obs.obs_probe_final.fill_(4.0)
    obs.obs_tap_buf.fill_(5.0)
    obs.obs_tap_written_seq.fill_(99)
    obs.obs_proj_in.fill_(6.0)
    obs.obs_proj_logits.fill_(7.0)

    res = torch.randn((4, 4, 128), generator=gen, dtype=torch.bfloat16)
    pre_mix = torch.randn((4, 4), generator=gen, dtype=torch.float32)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    sample_indices = torch.tensor([0, 2], dtype=torch.int64)
    sequence = torch.tensor([12345], dtype=torch.int64)
    hidden = torch.randn((2, 128), generator=gen, dtype=torch.bfloat16)
    norm_w = torch.randn((128,), generator=gen, dtype=torch.bfloat16)
    logits = torch.randn((2, 256), generator=gen, dtype=torch.float32)

    res_bits = _bf16_bits(res).clone()
    probe_layers_bits = _bf16_bits(obs.obs_probe_layers).clone()
    probe_final_bits = _bf16_bits(obs.obs_probe_final).clone()
    tap_buf_bits = _bf16_bits(obs.obs_tap_buf).clone()
    hidden_bits = _bf16_bits(hidden).clone()
    proj_logits_bits = _f32_bits(obs.obs_proj_logits).clone()

    apply_obs_patch(res, positions, 4, obs)
    capture_obs_probe_layer(res, positions, 4, obs)
    capture_obs_probe_final(res, pre_mix, positions, obs)
    capture_obs_live_tap_layer(res, sample_indices, 2, 0, obs)
    capture_obs_live_tap_final(res, pre_mix, sample_indices, 2, sequence, obs)
    obs_proj_override_hidden(hidden, obs.obs_proj_enable, obs.obs_proj_in[:2], norm_w, 1e-6)
    obs_proj_capture_logits(logits, obs.obs_proj_enable, obs.obs_proj_logits[:2])

    assert torch.equal(_bf16_bits(res), res_bits)
    assert torch.equal(_bf16_bits(obs.obs_probe_layers), probe_layers_bits)
    assert torch.equal(_bf16_bits(obs.obs_probe_final), probe_final_bits)
    assert torch.equal(_bf16_bits(obs.obs_tap_buf), tap_buf_bits)
    assert int(obs.obs_tap_written_seq[0].item()) == 99
    assert torch.equal(_bf16_bits(hidden), hidden_bits)
    assert torch.equal(_f32_bits(obs.obs_proj_logits), proj_logits_bits)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_obs_patch_three_modes_exact_reference_parity(dtype):
    """Verify additive, rms_matched, and directional_ablate patching math and bounds."""
    hidden = 256
    obs = ObservatoryBuffers.allocate(2, "cpu", num_layers=10, hidden_size=hidden, vocab_size=64, probe_max_tokens=16)
    gen = torch.Generator().manual_seed(42)

    positions = torch.tensor([0, 5, -1, 7], dtype=torch.int64)
    base_res = torch.randn((4, 4, hidden), generator=gen, dtype=dtype)
    vec = torch.randn((hidden,), generator=gen, dtype=torch.float32)

    # Mode 1: additive on layers 2..4, tok_pos=5.
    obs.obs_patch_enable[0] = 1
    obs.obs_patch_meta.copy_(torch.tensor([2, 4, 5, OBS_PATCH_MODE_ADDITIVE, 0], dtype=torch.int32))
    obs.obs_patch_params.copy_(torch.tensor([1.75, 0.0], dtype=torch.float32))
    obs.obs_patch_vec.copy_(vec)

    # Layer outside range (layer 1, layer 5) -> 0-ULP untouched.
    out_out = base_res.clone()
    apply_obs_patch(out_out, positions, 1, obs)
    apply_obs_patch(out_out, positions, 5, obs)
    assert torch.equal(out_out, base_res)

    # Layer inside range (layer 3) -> only token index 1 (pos==5) modified.
    out_add = base_res.clone()
    apply_obs_patch(out_add, positions, 3, obs)
    ref_add = base_res.clone()
    ref_add[1] = (ref_add[1].float() + 1.75 * vec[None, :]).to(dtype)
    assert torch.equal(out_add[0], base_res[0])
    assert torch.equal(out_add[2], base_res[2])
    assert torch.equal(out_add[3], base_res[3])
    assert torch.equal(out_add, ref_add)

    # Mode 2: rms_matched (Patchscopes / SelfIE).
    unit_rms_vec = vec / math.sqrt(float(torch.dot(vec, vec).item()) / hidden + 1e-8)
    obs.obs_patch_meta.copy_(torch.tensor([3, 3, 7, OBS_PATCH_MODE_RMS_MATCHED, 0], dtype=torch.int32))
    obs.obs_patch_params.copy_(torch.tensor([1.4, 0.65], dtype=torch.float32))
    obs.obs_patch_vec.copy_(unit_rms_vec)

    out_rms = base_res.clone()
    apply_obs_patch(out_rms, positions, 3, obs)
    ref_rms = base_res.clone()
    for s in range(4):
        h = ref_rms[3, s].float()
        rms = math.sqrt(float(torch.dot(h, h).item()) / hidden + 1e-6)
        gain = rms * 1.4
        ref_rms[3, s] = ((1.0 - 0.65) * h + 0.65 * (unit_rms_vec * gain)).to(dtype)
    assert torch.equal(out_rms[:3], base_res[:3])
    assert torch.allclose(out_rms[3].float(), ref_rms[3].float(), atol=1e-5 if dtype == torch.float32 else 2e-2)

    # Mode 3: directional_ablate (positive-only dot on 4-stream mean).
    unit_l2 = vec / vec.norm()
    obs.obs_patch_meta.copy_(torch.tensor([3, 3, 5, OBS_PATCH_MODE_DIRECTIONAL_ABLATE, 0], dtype=torch.int32))
    obs.obs_patch_params.copy_(torch.tensor([0.9, 0.0], dtype=torch.float32))
    obs.obs_patch_vec.copy_(unit_l2)

    # Force positive dot on token 1 (pos==5).
    res_pos = base_res.clone()
    res_pos[1] = (res_pos[1].float() + 3.0 * unit_l2[None, :]).to(dtype)
    out_abl = res_pos.clone()
    apply_obs_patch(out_abl, positions, 3, obs)
    mean4 = 0.25 * ((res_pos[1, 0].float() + res_pos[1, 1].float()) + (res_pos[1, 2].float() + res_pos[1, 3].float()))
    dot = float(torch.dot(mean4, unit_l2).item())
    assert dot > 0.0
    ref_abl = res_pos.clone()
    ref_abl[1] = (ref_abl[1].float() - (0.9 * dot) * unit_l2[None, :]).to(dtype)
    assert torch.allclose(out_abl.float(), ref_abl.float(), atol=1e-5 if dtype == torch.float32 else 2e-2)

    # Force negative dot on token 1 -> 0-ULP untouched!
    res_neg = base_res.clone()
    res_neg[1] = (res_neg[1].float() - 10.0 * unit_l2[None, :]).to(dtype)
    out_neg = res_neg.clone()
    apply_obs_patch(out_neg, positions, 3, obs)
    assert torch.equal(out_neg, res_neg)


def test_obs_probe_pos_start_windowing_and_final_mix():
    """Verify pos_start windowing, negative/out-of-window skips, layer mask, and learned final_mix."""
    hidden = 128
    obs = ObservatoryBuffers.allocate(2, "cpu", num_layers=6, hidden_size=hidden, vocab_size=64, probe_max_tokens=4)
    gen = torch.Generator().manual_seed(99)

    res = torch.randn((6, 4, hidden), generator=gen, dtype=torch.bfloat16)
    pre_mix = torch.randn((6, 4), generator=gen, dtype=torch.float32)
    # pos_start = 10 -> window is [10, 14): tokens at pos 10 (rel=0), 12 (rel=2), 13 (rel=3) captured;
    # pos -1, 9, 14 ignored.
    positions = torch.tensor([-1, 9, 10, 12, 13, 14], dtype=torch.int64)

    obs.obs_probe_enable[0] = 1
    obs.obs_probe_pos_start[0] = 10
    obs.obs_probe_layer_mask[2] = 1
    obs.obs_probe_capture_final[0] = 1

    capture_obs_probe_layer(res, positions, 1, obs)  # masked off
    capture_obs_probe_layer(res, positions, 2, obs)  # enabled
    capture_obs_probe_final(res, pre_mix, positions, obs)

    assert torch.equal(obs.obs_probe_layers[1], torch.zeros_like(obs.obs_probe_layers[1]))
    # Slot rel=1 was never written -> remains zero.
    assert torch.equal(obs.obs_probe_layers[2, 1], torch.zeros(hidden, dtype=torch.bfloat16))
    assert torch.equal(obs.obs_probe_final[1], torch.zeros(hidden, dtype=torch.bfloat16))

    for t_idx, rel in ((2, 0), (3, 2), (4, 3)):
        expected_mean = (
            0.25 * ((res[t_idx, 0].float() + res[t_idx, 1].float()) + (res[t_idx, 2].float() + res[t_idx, 3].float()))
        ).to(torch.bfloat16)
        assert torch.equal(_bf16_bits(obs.obs_probe_layers[2, rel]), _bf16_bits(expected_mean))

        m = pre_mix[t_idx].float()
        expected_final = (
            (res[t_idx, 0].float() * m[0] + res[t_idx, 1].float() * m[1])
            + (res[t_idx, 2].float() * m[2] + res[t_idx, 3].float() * m[3])
        ).to(torch.bfloat16)
        assert torch.equal(_bf16_bits(obs.obs_probe_final[rel]), _bf16_bits(expected_final))


def test_suppress_steering_scoped_to_scored_prefill_only():
    """Verify suppress_steering=1 bypasses steering on ScoredPrefill without affecting production or flags."""
    from hyperflare_recipes.recipes.deepseek41.decoder import _apply_post_layer_hooks

    hidden = 128
    steering = DynamicSteeringBuffers.allocate("cpu", num_layers=6, hidden_size=hidden)
    steering.obs_steer_add_plain[2].fill_(0.5)
    steering.obs_steer_add_mask[2] = ADD_MASK_PLAIN_BIT
    steering.obs_steer_flags[1] = 1

    obs = ObservatoryBuffers.allocate(2, "cpu", num_layers=6, hidden_size=hidden, vocab_size=64, probe_max_tokens=8)
    obs.obs_patch_meta[4] = 1  # suppress_steering = 1

    meta = SimpleNamespace(
        positions=torch.tensor([0, 1], dtype=torch.int64),
        starts=torch.zeros(1, dtype=torch.int64),
        sample_indices=torch.tensor([1], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
    )

    # On ScoredPrefill: steering is suppressed (0-ULP untouched) and obs_steer_flags stays [0, 1].
    res_scored = torch.ones((2, 4, hidden), dtype=torch.bfloat16)
    _apply_post_layer_hooks(
        res_scored,
        layer_idx=2,
        dynamic_steering=steering,
        observatory=obs,
        obs_scored_prefill=True,
        obs_live_taps=False,
        mode="prefill",
        metadata=meta,
    )
    assert torch.equal(res_scored, torch.ones_like(res_scored))
    assert steering.obs_steer_flags.tolist() == [0, 1]

    # On production decode (obs_scored_prefill=False): steering STILL applies despite obs_patch_meta[4] == 1!
    res_prod = torch.ones((2, 4, hidden), dtype=torch.bfloat16)
    _apply_post_layer_hooks(
        res_prod,
        layer_idx=2,
        dynamic_steering=steering,
        observatory=obs,
        obs_scored_prefill=False,
        obs_live_taps=True,
        mode="decode",
        metadata=meta,
    )
    assert torch.allclose(res_prod.float(), torch.full_like(res_prod, 1.5, dtype=torch.float32))


def test_deferred_carry_mhc_ordering_half_chunk_taps_and_verify_indexing():
    """Verify exact deferred boundary order (post -> patch -> steer -> probe -> tap -> pre) and verify indexing."""
    from hyperflare_recipes.recipes.deepseek41.decoder import (
        _ObservatoryCarryMHC,
        _needs_post_layer_hook,
    )

    hidden = 128
    obs = ObservatoryBuffers.allocate(4, "cpu", num_layers=40, hidden_size=hidden, vocab_size=64, probe_max_tokens=16)
    steering = DynamicSteeringBuffers.allocate("cpu", num_layers=40, hidden_size=hidden)

    # Selective carry-split check: non-scored observatory decode ONLY splits after the 7 tap layers!
    split_layers = [
        l for l in range(40)
        if _needs_post_layer_hook(
            layer_idx=l, dynamic_steering=None, observatory=obs, obs_scored_prefill=False, obs_live_taps=True
        )
    ]
    assert tuple(split_layers) == OBS_LIVE_TAP_LAYERS

    # Setup layer 4 (tap slot 0): patch adds +2.0 at pos==1, steering adds +0.5 everywhere,
    # probe & tap capture AFTER both patch and steering!
    obs.obs_patch_enable[0] = 1
    obs.obs_patch_meta.copy_(torch.tensor([4, 4, 1, OBS_PATCH_MODE_ADDITIVE, 0], dtype=torch.int32))
    obs.obs_patch_params.copy_(torch.tensor([2.0, 0.0], dtype=torch.float32))
    obs.obs_patch_vec.fill_(1.0)
    obs.obs_probe_enable[0] = 1
    obs.obs_probe_pos_start[0] = 0
    obs.obs_probe_layer_mask[4] = 1
    obs.obs_tap_enable[0] = 1
    steering.obs_steer_add_plain[4].fill_(0.5)
    steering.obs_steer_add_mask[4] = ADD_MASK_PLAIN_BIT
    steering.obs_steer_flags[1] = 1

    calls: list[str] = []

    class _FakePost:
        def functional(self):
            return self

        def __call__(self, mlp, res, post, comb, out=None):
            calls.append("carry_post")
            return (res.float() + mlp[:, None, :].float()).to(torch.bfloat16)

    class _FakeInnerHC:
        def functional(self):
            return self

        def __call__(self, res, *, pre_mix=None, pre_out=None):
            calls.append("inner_hc")
            return res, None, None, res.mean(dim=1)

        def post_y_norm(self, res, *, pre_mix, mma_pads=None):
            calls.append("inner_post_y_norm")
            return res, res.mean(dim=1), None, None

    carry = _ObservatoryCarryMHC(
        _FakePost(),
        _FakeInnerHC(),
        steering,
        layer_idx=4,
        observatory=obs,
        obs_scored_prefill=True,
        obs_live_taps=True,
        mode="prefill",
    )
    meta = SimpleNamespace(
        positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        starts=torch.zeros(2, dtype=torch.int64),
        sample_indices=torch.tensor([1, 3], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
    )

    # Exercise half-chunk pipelined_ffn (token_offset=0 and token_offset=2).
    mlp = torch.full((4, hidden), 1.0, dtype=torch.bfloat16)
    res_in = torch.ones((4, 4, hidden), dtype=torch.bfloat16)
    res_a, _, _, _ = carry(mlp[:2], res_in[:2], None, None, metadata=meta, token_offset=0)
    res_b, _, _, _ = carry(mlp[2:], res_in[2:], None, None, metadata=meta, token_offset=2)
    assert calls == ["carry_post", "inner_hc", "carry_post", "inner_hc"]

    # Token 0 (pos=0): 1 + 1 (post) + 0 (no patch) + 0.5 (steer) = 2.5
    # Token 1 (pos=1): 1 + 1 (post) + 2.0 (patch) + 0.5 (steer) = 4.5
    # Token 2,3 (pos=2,3): 2.5
    assert torch.allclose(res_a[0].float(), torch.full((4, hidden), 2.5))
    assert torch.allclose(res_a[1].float(), torch.full((4, hidden), 4.5))
    assert torch.allclose(res_b[1].float(), torch.full((4, hidden), 2.5))
    # Probe captured post-patch + post-steering residuals across both halves!
    assert torch.allclose(obs.obs_probe_layers[4, 0].float(), torch.full((hidden,), 2.5))
    assert torch.allclose(obs.obs_probe_layers[4, 1].float(), torch.full((hidden,), 4.5))
    assert torch.allclose(obs.obs_probe_layers[4, 3].float(), torch.full((hidden,), 2.5))
    # Live taps captured row 0 (src=1 -> 4.5 from half_a) and row 1 (src=3 -> 2.5 from half_b)!
    assert torch.allclose(obs.obs_tap_buf[0, 0].float(), torch.full((hidden,), 4.5))
    assert torch.allclose(obs.obs_tap_buf[1, 0].float(), torch.full((hidden,), 2.5))

    # Speculative verify indexing uses query_start_loc[:B] (never draft token) & guards trailing empty rows (src==T).
    verify_meta = SimpleNamespace(
        starts=torch.zeros(3, dtype=torch.int64),
        sample_indices=torch.tensor([3, 5, 5], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 4, 6, 6], dtype=torch.int32),  # row 2 empty -> src=6 == T!
    )
    tap_idx_v, num_rows_v = select_live_tap_indices(verify_meta, mode="verify", request_capacity=4)
    assert num_rows_v == 3
    assert tap_idx_v.tolist() == [0, 4, 6]

    verify_res = torch.arange(6, dtype=torch.bfloat16)[:, None, None].expand(6, 4, hidden).contiguous()
    verify_mix = torch.tensor([[0.5, 0.25, 0.15, 0.1]], dtype=torch.float32).expand(6, 4).contiguous()
    obs.obs_tap_buf.zero_()
    seq = torch.tensor([777], dtype=torch.int64)
    capture_obs_live_tap_layer(verify_res, tap_idx_v, num_rows_v, 2, obs)
    capture_obs_live_tap_final(verify_res, verify_mix, tap_idx_v, num_rows_v, seq, obs)
    assert int(obs.obs_tap_written_seq[0].item()) == 777
    assert torch.allclose(obs.obs_tap_buf[0, 2].float(), torch.full((hidden,), 0.0))
    assert torch.allclose(obs.obs_tap_buf[1, 2].float(), torch.full((hidden,), 4.0))
    assert torch.allclose(obs.obs_tap_buf[2, 2].float(), torch.zeros(hidden))  # OOB src==6 skipped safely
    assert torch.allclose(obs.obs_tap_buf[1, 7].float(), torch.full((hidden,), 4.0))


def test_observatory_resume_idle_and_active_before_lexotomy():
    """Verify _ObservatoryResume: 0-ULP when obs_proj_enable==0; RMSNorm + pre-Lexotomy capture when ==1."""
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _ObservatoryResume

    rows, hidden, vocab, padded_vocab = 2, 128, 256, 320
    obs = ObservatoryBuffers.allocate(4, "cpu", num_layers=4, hidden_size=hidden, vocab_size=vocab, probe_max_tokens=8)
    lex = LexotomyBuffers.allocate("cpu")
    lex.obs_lexotomy_count[0] = 1
    lex.obs_lexotomy_ids[0] = 5
    lex.obs_lexotomy_biases[0] = -10.0

    gen = torch.Generator().manual_seed(2026)
    norm_w = torch.randn((hidden,), generator=gen, dtype=torch.bfloat16)
    lm_head_w = torch.randn((padded_vocab, hidden), generator=gen, dtype=torch.float32) * 0.1
    eps = 1e-6

    gathered_hidden = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    captured_completion_logits: list[torch.Tensor] = []

    resume = object.__new__(_ObservatoryResume)
    resume._rows = rows
    resume.grammar_delivery = None
    resume.lexotomy = lex
    resume.observatory = obs
    resume.norm_weight = norm_w
    resume.rms_norm_eps = eps
    resume.state = SimpleNamespace(
        validate=lambda: (None, None),
        gather=lambda totals, present=None: gathered_hidden.clone(),
    )
    resume.validation = lambda v: v
    resume.projection = lambda h: h.float() @ lm_head_w.t()
    resume.completion = SimpleNamespace(run=lambda l: captured_completion_logits.append(l.clone()))

    # 1. Idle (obs_proj_enable == 0): 0-ULP identical hidden, obs_proj_logits untouched, Lexotomy still runs.
    obs.obs_proj_logits.fill_(-99.0)
    proj_before = _f32_bits(obs.obs_proj_logits).clone()
    h_idle, l_idle = resume.forward()
    assert torch.equal(_bf16_bits(h_idle), _bf16_bits(gathered_hidden))
    assert torch.equal(_f32_bits(obs.obs_proj_logits), proj_before)
    raw_idle = gathered_hidden.float() @ lm_head_w.t()
    assert torch.allclose(l_idle[:, 5], raw_idle[:, 5] - 10.0)
    assert torch.allclose(l_idle[:, 6], raw_idle[:, 6])

    # 2. Active (obs_proj_enable == 1): overrides hidden via exact FP32 RMSNorm, captures raw pre-Lexotomy logits!
    proj_in = torch.randn((rows, hidden), generator=gen, dtype=torch.float32)
    obs.obs_proj_in[:rows].copy_(proj_in)
    obs.obs_proj_enable[0] = 1
    h_act, l_act = resume.forward()

    inv = torch.rsqrt(proj_in.square().mean(dim=-1, keepdim=True) + eps)
    expected_h = (proj_in * inv * norm_w.float()).to(torch.bfloat16)
    assert torch.equal(_bf16_bits(h_act), _bf16_bits(expected_h))

    expected_raw_logits = expected_h.float() @ lm_head_w.t()
    # Captured observatory logits are pure un-biased raw logits (BEFORE Lexotomy)!
    assert torch.allclose(obs.obs_proj_logits[:rows], expected_raw_logits[:, :vocab], atol=1e-6)
    # Returned / completion logits HAVE Lexotomy applied!
    assert torch.allclose(l_act[:, 5], expected_raw_logits[:, 5] - 10.0, atol=1e-6)
    assert torch.allclose(captured_completion_logits[-1][:, 5], expected_raw_logits[:, 5] - 10.0, atol=1e-6)


def test_observatory_cli_prompt_logprobs_staged_bypass_namespace_and_vram():
    """Verify --observatory forces prompt_logprobs, bypasses staged compile, isolates namespaces, and accounts VRAM."""
    from ignition.components.capacity import request_capacity
    from ignition.declaration import RankCosts
    from ignition.parameters import ParameterContext

    from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
    from hyperflare_recipes.components.paged_generation import PreparedGeneration
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        build_forward_namespace,
        forward_namespace_exclude_for,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _decoder_has_runtime_overlays,
        wrap_staged_forward,
    )

    # Default (observatory=False) leaves prompt_logprobs off and manifest/dict clean.
    base_params = DeepSeek41Parameters()
    assert base_params.observatory is False
    assert base_params.prompt_logprobs is None or not base_params.prompt_logprobs.enabled
    assert "observatory" not in base_params.to_dict()

    # observatory=True forces prompt_logprobs=True, does NOT force dynamic_overlays=True!
    obs_params = DeepSeek41Parameters(observatory=True, max_concurrency=16)
    assert obs_params.observatory is True
    assert obs_params.prompt_logprobs is not None and obs_params.prompt_logprobs.enabled is True
    assert obs_params.effective_dynamic_overlays is False
    assert obs_params.lora_slots == 0
    assert obs_params.to_dict().get("observatory") is True

    # VRAM accounting adds exact estimate_observatory_bytes(request_capacity(max_concurrency)).
    ctx = ParameterContext(world_size=4)
    base_costs = base_params.adjust_rank_costs(RankCosts(1000, 100, 1_000_000), ctx)
    obs_only_costs = DeepSeek41Parameters(observatory=True).adjust_rank_costs(RankCosts(1000, 100, 1_000_000), ctx)
    expected_delta = estimate_observatory_bytes(request_capacity(base_params.max_concurrency))
    assert obs_only_costs.graph_bytes - base_costs.graph_bytes == expected_delta

    # PreparationConfig inherits observatory + prompt_logprobs cleanly and rejects SM103.
    obs_cfg = PreparationConfig(parameters=obs_params, devices=(0, 1, 2, 3))
    assert obs_cfg.observatory is True
    assert obs_cfg.prompt_logprobs is True

    # Forward compilation namespace isolates observatory from vision/maintenance/encoder-only, retains on resume/decode.
    ns = build_forward_namespace(SimpleNamespace(steering=None), None, config=obs_cfg)
    assert ns == {"observatory": True}
    assert "observatory" in forward_namespace_exclude_for("vision", config=obs_cfg)
    assert "observatory" in forward_namespace_exclude_for("init", config=obs_cfg)
    assert "observatory" in forward_namespace_exclude_for("prefill", encoder_only=True, config=obs_cfg)
    assert "observatory" not in forward_namespace_exclude_for("resume", config=obs_cfg)
    assert "observatory" not in forward_namespace_exclude_for("decode", config=obs_cfg)
    assert "observatory" not in forward_namespace_exclude_for("scored_prefill", config=obs_cfg)

    # Staged compile bypasses whenever observatory is bound.
    pol = SimpleNamespace(prefill=SimpleNamespace(staged_compile=True))
    dec = SimpleNamespace(
        scoring=None,
        _offload_runtime=None,
        dfly2_indices=False,
        global_kv_index_layer=None,
        global_kv_index_state=None,
        row_shard_roce=False,
        row_shard_dma=False,
        encoder_only=False,
        packing=None,
        observatory=object(),
    )
    assert _decoder_has_runtime_overlays(dec) is True
    gen_fwd = object.__new__(PreparedGeneration)
    gen_fwd.decoder = dec
    assert wrap_staged_forward(gen_fwd, kind="decode", name="decode1", policy=pol) is gen_fwd
    par_fwd = object.__new__(PreparedParallelDraftRound)
    par_fwd.decoder = dec
    par_fwd.proposal_only = False
    par_fwd.sparse_verification = False
    par_fwd.copy_drafting = False
    par_fwd.copy_only = False
    par_fwd.generate_proposals = True
    assert wrap_staged_forward(par_fwd, kind="speculative", name="spec2", policy=pol) is par_fwd
    packed_fwd = object.__new__(PreparedPackedSpeculativeRound)
    packed_fwd.target = SimpleNamespace(decoder=dec, copy_drafting=False, copy_only=False)
    packed_fwd.source = SimpleNamespace(copy_drafting=False, copy_only=False)
    packed_fwd._can_defer_early_prefetch = False
    packed_fwd.copy_drafting = False
    packed_fwd.copy_only = False
    assert wrap_staged_forward(packed_fwd, kind="speculative", name="packed4", policy=pol) is packed_fwd


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")
def test_observatory_all_triton_kernels_interpret_parity_and_zero_ulp():
    """Execute all 7 observatory Triton kernels on CPU via TRITON_INTERPRET=1."""
    import triton

    from hyperflare_recipes.components.observatory import (
        _obs_live_tap_final_kernel,
        _obs_live_tap_layer_kernel,
        _obs_patch_4stream_kernel,
        _obs_probe_final_kernel,
        _obs_probe_layer_kernel,
        _obs_proj_capture_logits_kernel,
        _obs_proj_override_hidden_kernel,
    )

    hidden = 256
    vocab = 320
    obs_ref = ObservatoryBuffers.allocate(4, "cpu", num_layers=6, hidden_size=hidden, vocab_size=vocab, probe_max_tokens=8)
    obs_tri = ObservatoryBuffers.allocate(4, "cpu", num_layers=6, hidden_size=hidden, vocab_size=vocab, probe_max_tokens=8)
    gen = torch.Generator().manual_seed(555)

    res = torch.randn((4, 4, hidden), generator=gen, dtype=torch.bfloat16)
    pre_mix = torch.randn((4, 4), generator=gen, dtype=torch.float32)
    positions = torch.tensor([-1, 10, 12, 18], dtype=torch.int64)
    vec = torch.randn((hidden,), generator=gen, dtype=torch.float32)
    vec_unit = vec / vec.norm()

    # 1. _obs_patch_4stream_kernel across all 3 modes (additive, rms_matched, directional_ablate).
    for mode, params, v in (
        (OBS_PATCH_MODE_ADDITIVE, [1.5, 0.0], vec),
        (OBS_PATCH_MODE_RMS_MATCHED, [1.4, 0.7], vec / math.sqrt(float(torch.dot(vec, vec).item()) / hidden + 1e-8)),
        (OBS_PATCH_MODE_DIRECTIONAL_ABLATE, [0.85, 0.0], vec_unit),
    ):
        r_start = res.clone()
        if mode == OBS_PATCH_MODE_DIRECTIONAL_ABLATE:
            r_start[2] = (r_start[2].float() + 3.0 * vec_unit[None, :]).to(torch.bfloat16)
        for o in (obs_ref, obs_tri):
            o.obs_patch_enable[0] = 1
            o.obs_patch_meta.copy_(torch.tensor([1, 3, 12, mode, 0], dtype=torch.int32))
            o.obs_patch_params.copy_(torch.tensor(params, dtype=torch.float32))
            o.obs_patch_vec.copy_(v)
        r_ref = r_start.clone()
        apply_obs_patch(r_ref, positions, 2, obs_ref)
        r_tri = r_start.clone()
        _obs_patch_4stream_kernel[(4,)](
            obs_tri.obs_patch_enable,
            obs_tri.obs_patch_meta,
            obs_tri.obs_patch_params,
            obs_tri.obs_patch_vec,
            positions,
            r_tri,
            r_tri.stride(0),
            r_tri.stride(1),
            2,
            HIDDEN=hidden,
            BLOCK_D=128,
        )
        # Untouched rows are 0-ULP bit-exact; patched row within 1 BF16 ULP (CPU interpreter truncation).
        for row_i in (0, 1, 3):
            assert torch.equal(_bf16_bits(r_tri[row_i]), _bf16_bits(r_start[row_i]))
        assert torch.allclose(r_tri[2].float(), r_ref[2].float(), atol=5e-2, rtol=2e-2)

    # Idle patch kernel -> 0-ULP bit-exact.
    obs_tri.obs_patch_enable[0] = 0
    r_idle = res.clone()
    bits_before = _bf16_bits(r_idle).clone()
    _obs_patch_4stream_kernel[(4,)](
        obs_tri.obs_patch_enable,
        obs_tri.obs_patch_meta,
        obs_tri.obs_patch_params,
        obs_tri.obs_patch_vec,
        positions,
        r_idle,
        r_idle.stride(0),
        r_idle.stride(1),
        2,
        HIDDEN=hidden,
        BLOCK_D=128,
    )
    assert torch.equal(_bf16_bits(r_idle), bits_before)

    # 2. _obs_probe_layer_kernel & _obs_probe_final_kernel.
    for o in (obs_ref, obs_tri):
        o.obs_probe_enable[0] = 1
        o.obs_probe_pos_start[0] = 10
        o.obs_probe_layer_mask[2] = 1
        o.obs_probe_capture_final[0] = 1
    capture_obs_probe_layer(res, positions, 2, obs_ref)
    capture_obs_probe_final(res, pre_mix, positions, obs_ref)
    _obs_probe_layer_kernel[(4,)](
        obs_tri.obs_probe_enable,
        obs_tri.obs_probe_pos_start,
        obs_tri.obs_probe_layer_mask,
        positions,
        res,
        obs_tri.obs_probe_layers,
        res.stride(0),
        res.stride(1),
        2,
        MAX_TOKENS=8,
        HIDDEN=hidden,
        BLOCK_D=128,
    )
    _obs_probe_final_kernel[(4,)](
        obs_tri.obs_probe_enable,
        obs_tri.obs_probe_pos_start,
        obs_tri.obs_probe_capture_final,
        positions,
        res,
        pre_mix,
        obs_tri.obs_probe_final,
        res.stride(0),
        res.stride(1),
        pre_mix.stride(0),
        MAX_TOKENS=8,
        HIDDEN=hidden,
        BLOCK_D=128,
    )
    assert torch.allclose(obs_tri.obs_probe_layers[2].float(), obs_ref.obs_probe_layers[2].float(), atol=3e-2, rtol=2e-2)
    assert torch.allclose(obs_tri.obs_probe_final.float(), obs_ref.obs_probe_final.float(), atol=5e-2, rtol=2e-2)

    # 3. _obs_live_tap_layer_kernel (with TOKEN_OFFSET + OOB) & _obs_live_tap_final_kernel (with written_seq stamp).
    tap_indices = torch.tensor([1, 3, 4], dtype=torch.int32)  # row 2 has src=4 (OOB for T=4)
    seq = torch.tensor([987654321], dtype=torch.int64)
    for o in (obs_ref, obs_tri):
        o.obs_tap_enable[0] = 1
    capture_obs_live_tap_layer(res[:2], tap_indices, 3, 1, obs_ref, token_offset=0)
    capture_obs_live_tap_layer(res[2:], tap_indices, 3, 1, obs_ref, token_offset=2)
    capture_obs_live_tap_final(res, pre_mix, tap_indices, 3, seq, obs_ref)

    _obs_live_tap_layer_kernel[(3,)](
        obs_tri.obs_tap_enable,
        tap_indices,
        res[:2],
        obs_tri.obs_tap_buf,
        res[:2].stride(0),
        res[:2].stride(1),
        1,
        TOKEN_OFFSET=0,
        NUM_TOKENS=2,
        NUM_TAPS=OBS_NUM_LIVE_TAPS,
        HIDDEN=hidden,
        BLOCK_D=128,
    )
    _obs_live_tap_layer_kernel[(3,)](
        obs_tri.obs_tap_enable,
        tap_indices,
        res[2:],
        obs_tri.obs_tap_buf,
        res[2:].stride(0),
        res[2:].stride(1),
        1,
        TOKEN_OFFSET=2,
        NUM_TOKENS=2,
        NUM_TAPS=OBS_NUM_LIVE_TAPS,
        HIDDEN=hidden,
        BLOCK_D=128,
    )
    _obs_live_tap_final_kernel[(3,)](
        obs_tri.obs_tap_enable,
        tap_indices,
        res,
        pre_mix,
        seq,
        obs_tri.obs_tap_written_seq,
        obs_tri.obs_tap_buf,
        res.stride(0),
        res.stride(1),
        pre_mix.stride(0),
        NUM_TOKENS=4,
        NUM_TAPS=OBS_NUM_LIVE_TAPS,
        FINAL_TAP_IDX=7,
        HIDDEN=hidden,
        BLOCK_D=128,
    )
    assert int(obs_tri.obs_tap_written_seq[0].item()) == 987654321
    assert torch.allclose(obs_tri.obs_tap_buf[:3, 1].float(), obs_ref.obs_tap_buf[:3, 1].float(), atol=3e-2, rtol=2e-2)
    assert torch.allclose(obs_tri.obs_tap_buf[:3, 7].float(), obs_ref.obs_tap_buf[:3, 7].float(), atol=5e-2, rtol=2e-2)

    # 4. _obs_proj_override_hidden_kernel & _obs_proj_capture_logits_kernel (active + idle).
    proj_in = torch.randn((2, hidden), generator=gen, dtype=torch.float32)
    norm_w = torch.randn((hidden,), generator=gen, dtype=torch.bfloat16)
    logits_in = torch.randn((2, vocab + 32), generator=gen, dtype=torch.float32)
    for o in (obs_ref, obs_tri):
        o.obs_proj_enable[0] = 1
        o.obs_proj_in[:2].copy_(proj_in)
    h_ref = torch.zeros((2, hidden), dtype=torch.bfloat16)
    h_tri = torch.zeros((2, hidden), dtype=torch.bfloat16)
    obs_proj_override_hidden(h_ref, obs_ref.obs_proj_enable, obs_ref.obs_proj_in[:2], norm_w, 1e-6)
    _obs_proj_override_hidden_kernel[(2,)](
        obs_tri.obs_proj_enable,
        obs_tri.obs_proj_in[:2],
        norm_w,
        h_tri,
        obs_tri.obs_proj_in[:2].stride(0),
        h_tri.stride(0),
        EPS=1e-6,
        HIDDEN=hidden,
        BLOCK_D=128,
    )
    assert torch.allclose(h_tri.float(), h_ref.float(), atol=4e-2, rtol=2e-2)

    obs_proj_capture_logits(logits_in, obs_ref.obs_proj_enable, obs_ref.obs_proj_logits[:2])
    _obs_proj_capture_logits_kernel[(2, triton.cdiv(vocab, 128))](
        obs_tri.obs_proj_enable,
        logits_in,
        obs_tri.obs_proj_logits[:2],
        logits_in.stride(0),
        obs_tri.obs_proj_logits[:2].stride(0),
        VOCAB=vocab,
        BLOCK_V=128,
    )
    assert torch.equal(_f32_bits(obs_tri.obs_proj_logits[:2]), _f32_bits(obs_ref.obs_proj_logits[:2]))

    # Idle projection kernels -> 0-ULP untouched.
    obs_tri.obs_proj_enable[0] = 0
    h_idle = torch.randn((2, hidden), generator=gen, dtype=torch.bfloat16)
    h_idle_bits = _bf16_bits(h_idle).clone()
    l_idle_bits = _f32_bits(obs_tri.obs_proj_logits[:2]).clone()
    _obs_proj_override_hidden_kernel[(2,)](
        obs_tri.obs_proj_enable,
        obs_tri.obs_proj_in[:2],
        norm_w,
        h_idle,
        obs_tri.obs_proj_in[:2].stride(0),
        h_idle.stride(0),
        EPS=1e-6,
        HIDDEN=hidden,
        BLOCK_D=128,
    )
    _obs_proj_capture_logits_kernel[(2, triton.cdiv(vocab, 128))](
        obs_tri.obs_proj_enable,
        logits_in + 99.0,
        obs_tri.obs_proj_logits[:2],
        logits_in.stride(0),
        obs_tri.obs_proj_logits[:2].stride(0),
        VOCAB=vocab,
        BLOCK_V=128,
    )
    assert torch.equal(_bf16_bits(h_idle), h_idle_bits)
    assert torch.equal(_f32_bits(obs_tri.obs_proj_logits[:2]), l_idle_bits)
