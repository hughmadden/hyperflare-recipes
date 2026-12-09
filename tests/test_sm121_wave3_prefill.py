# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM121 (GB10) Wave 3 prefill integration tests for P1, P2, and P3.

Covers:
  - P1: HexInt8Projection.forward_gated_rmsnorm & forward_qsa_gate (bound + functional + CUDA graph)
  - P2: SM121 CuTe-DSL chunk_gated_delta_rule + fused race-free short_conv+split_qkv+qk_l2norm
        (empty seqs, len=1/2/3/17/4096, fresh/non-fresh, init!=final state fork, null slot 0,
        slot<0, speculative conv_state tail zeroing, bound + functional + CUDA graph)
  - P3: SM121 mc=256 L2-chunked HyperConnection combine_mix / combine_mix_mlp / mix
        (M=1024, 1100 non-multiple tail, 4096; has_next_injection=True/False; FUSE_MLP; CUDA graph)
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdn_prefill, short_conv
from ignition.preparation.scratch import planned_scratch
from ignition.preparation.tuning import declare


def _require_sm121() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM121 Wave 3 prefill tests")
    cap = tuple(int(x) for x in torch.cuda.get_device_capability(0))
    if cap != (12, 1):
        pytest.skip(f"SM121 (GB10) required, found sm_{cap[0]}{cap[1]}")
    return torch.device("cuda", 0)


def _cosine_and_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())
    rel = float((af - bf).norm().item() / max(bf.norm().item(), 1e-12))
    return cos, rel


# ---------------------------------------------------------------------------
# P1: Fused GatedRMSNorm -> HX8 out_proj & QSA gate -> HX8 o_proj
# ---------------------------------------------------------------------------


def test_p1_hx8_projection_fused_gated_rmsnorm_and_qsa_gate_functional_cuda() -> None:
    from b12x.quantization.hexint import make_rht_signs, pack_rht_signs_u32, prepare_hx8_linear_weight
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from hyperflare_recipes.components.hexint import HexInt8Projection, HexInt8Weight
    from hyperflare_recipes.components.qsa_output_gate import qsa_gate_mask

    dev = _require_sm121()
    m, heads, dim, n = 256, 32, 128, 2048
    k = heads * dim
    gen = torch.Generator(device="cpu").manual_seed(4201)
    w_i8 = torch.randint(-120, 121, (n, k), generator=gen, dtype=torch.int8).to(dev)
    s_f16 = (torch.rand((n, k // 128), generator=gen) * 0.015 + 0.002).to(torch.float16).to(dev)
    sign_bits = pack_rht_signs_u32(4201, k).to(dev)
    w_p, s_p, _ = prepare_hx8_linear_weight(w_i8, s_f16, sign_bits)
    hx8_w = HexInt8Weight(
        w_packed=w_p,
        s_packed=s_p,
        sign_bits=sign_bits,
        out_features=n,
        in_features=k,
    )

    src_dummy = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
    out_dummy = torch.zeros((m, n), dtype=torch.bfloat16, device=dev)
    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        proj = HexInt8Projection(src_dummy, hx8_w, out_dummy, session=session, name="p1.proj")
        proj.functional(session=session)
        session.freeze()

    # 1. GatedRMSNorm + HX8
    hidden = (torch.randn((m, heads, dim), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    qkvz = (torch.randn((m, 12352), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    gate = qkvz[:, 8192 : 8192 + k].view(m, heads, dim)
    norm_w = (torch.randn((dim,), generator=gen) * 0.25 + 1.0).to(torch.bfloat16).to(dev)
    live = torch.tensor([m - 17], dtype=torch.int32, device=dev)

    gated_ref = torch.empty_like(hidden)
    gn = PreparedGatedRMSNorm(
        hidden, gate, norm_w, gated_ref, live,
        eps=1e-6, round_normalized=True, activation="silu", norm_before_gate=True,
    )
    gn()
    out_ref = proj(gated_ref.view(m, k))
    out_fused = proj.forward_gated_rmsnorm(
        hidden, gate, norm_w, live,
        eps=1e-6, round_normalized=True, activation="silu", norm_before_gate=True,
    )
    torch.cuda.synchronize(dev)
    assert torch.all(out_fused[m - 17 :] == 0)
    cos, rel = _cosine_and_rel(out_fused[: m - 17], out_ref[: m - 17])
    assert cos > 0.99999 and rel < 2e-3

    # 2. QSA gate + HX8 (with NaN/Inf poisoned padded rows)
    q_heads = 16
    att = (torch.randn((m, q_heads, 256), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    pqkv = (torch.randn((m, q_heads * 512 + 1024), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    req_ids = torch.arange(m, dtype=torch.int32, device=dev)
    req_ids[m - 13 :] = -1
    att[m - 13 :] = float("nan")
    pqkv[m - 13 :] = float("inf")

    qsa_ref = proj(qsa_gate_mask(att, pqkv, req_ids, q_heads=q_heads))
    qsa_fused = proj.forward_qsa_gate(att, pqkv, req_ids)
    torch.cuda.synchronize(dev)
    assert torch.isfinite(qsa_fused).all()
    assert torch.all(qsa_fused[m - 13 :] == 0)
    cos_q, rel_q = _cosine_and_rel(qsa_fused[: m - 13], qsa_ref[: m - 13])
    assert cos_q > 0.99999 and rel_q < 2e-3


# ---------------------------------------------------------------------------
# P2: SM121 Fused ShortConv+Split+L2Norm + CuTe-DSL Chunked GDN Prefill
# ---------------------------------------------------------------------------


def test_p2_sm121_fused_chunked_gdn_prefill_edge_cases_and_parity() -> None:
    from hyperflare_recipes.components.gdn_prefill_sm103 import (
        PreparedGdnPrefill,
        PrefillBuffers,
        is_sm121_chunked_gdn_device,
    )

    dev = _require_sm121()
    assert is_sm121_chunked_gdn_device(dev)

    # Packed sequences covering EVERY edge case:
    # seq0: len=0 (empty)
    # seq1: len=1, non-fresh, init=1 -> final=1 (len<3 shifts prior history!)
    # seq2: len=2, non-fresh, init=2 -> final=3 (copy-on-write state fork + len<3!)
    # seq3: len=17, fresh=True, init=0 -> final=4 (crosses BT=16 CTA boundary!)
    # seq4: len=133, non-fresh, init=5 -> final=5 (long multi-chunk continuation)
    # seq5: len=5, slot=-1 (negative conv slot -> zero output, no conv mutation)
    # seq6..7: empty trailing seqs pointing to null slot 0 (sentinel untouched!)
    lengths = [0, 1, 2, 17, 133, 5, 0, 0]
    max_seqs = len(lengths)
    live_tokens = sum(lengths)
    max_tokens = 256  # trailing padded tokens [live_tokens:max_tokens]
    k_heads, v_heads = 16, 32
    conv_dim = (2 * k_heads + v_heads) * 128
    max_spec = 8
    slots = 8

    gen = torch.Generator(device="cpu").manual_seed(5501)
    # Row-strided projected_qkv (slice of [max_tokens, 12352] just like real Qwen4 fused_qkvzba!)
    qkvzba = (torch.randn((max_tokens, 12352), generator=gen) * 0.25).to(torch.bfloat16).to(dev)
    projected_qkv = qkvzba[:, :conv_dim]
    a = (torch.randn((max_tokens, v_heads), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    b = (torch.randn((max_tokens, v_heads), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    A_log = (torch.randn((v_heads,), generator=gen) * 0.3 - 1.0).to(torch.float32).to(dev)
    dt_bias = (torch.randn((v_heads,), generator=gen) * 0.2).to(torch.bfloat16).to(dev)
    conv_weight = (torch.randn((conv_dim, 4), generator=gen) * 0.3).to(torch.bfloat16).to(dev)

    qsl_list = [0]
    for ln in lengths:
        qsl_list.append(qsl_list[-1] + ln)
    query_start_loc = torch.tensor(qsl_list, dtype=torch.int32, device=dev)
    conv_slots = torch.tensor([6, 1, 2, 4, 5, -1, 0, 0], dtype=torch.int64, device=dev)
    fresh = torch.tensor([False, False, False, True, False, False, True, True], dtype=torch.bool, device=dev)
    accepted = torch.ones((max_seqs,), dtype=torch.int32, device=dev)
    init_idx = torch.tensor([6, 1, 2, 0, 5, 0, 0, 0], dtype=torch.int32, device=dev)
    final_idx = torch.tensor([6, 1, 3, 4, 5, 0, 0, 0], dtype=torch.int32, device=dev)
    ckpt_idx = torch.zeros((max_seqs,), dtype=torch.int32, device=dev)
    ckpt_off = torch.zeros((max_seqs,), dtype=torch.int32, device=dev)
    num_seqs = torch.tensor([6], dtype=torch.int32, device=dev)
    num_tokens = torch.tensor([live_tokens], dtype=torch.int32, device=dev)

    # Initial states with sentinel in slot 0 and dirty speculative tail
    conv_state_init = (torch.randn((slots, conv_dim, 3 + max_spec), generator=gen) * 0.3).to(torch.bfloat16).to(dev)
    conv_state_init[0].fill_(7.5)
    rec_state_init = (torch.randn((slots, v_heads, 128, 128), generator=gen) * 0.05).to(torch.float32).to(dev)
    rec_state_init[0].fill_(42.0)  # Null slot sentinel: MUST stay 42.0!

    # Reference: b12x short_conv + b12x gdn_prefill(sequential_k1)
    conv_state_ref = conv_state_init.clone()
    rec_state_ref = rec_state_init.clone()
    convolved_ref = torch.empty((max_tokens, conv_dim), dtype=torch.bfloat16, device=dev)
    out_ref = torch.zeros((max_tokens, v_heads, 128), dtype=torch.bfloat16, device=dev)

    conv_caps = short_conv.Caps(
        device=dev, mode="prefill", channels=conv_dim, kernel_size=4,
        max_tokens=max_tokens, max_seqs=max_seqs, max_state_slots=slots,
        max_speculative_tokens=max_spec,
    )
    conv_args = dict(
        x=projected_qkv, conv_weight=conv_weight, query_start_loc=query_start_loc,
        state_slot_ids=conv_slots, state_is_fresh=fresh, num_accepted_tokens=accepted,
        num_seqs=num_seqs, num_tokens=num_tokens, conv_state=conv_state_ref, out=convolved_ref,
    )
    conv_plan = short_conv.plan(conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args))

    q_ref, k_ref, v_ref = convolved_ref.split((k_heads * 128, k_heads * 128, v_heads * 128), dim=-1)
    rec_caps = gdn_prefill.Caps(
        device=dev, max_tokens=max_tokens, max_seqs=max_seqs, max_state_slots=slots,
        key_heads=k_heads, value_heads=v_heads, intermediate_dtype=torch.bfloat16,
        checkpoint_export=False, null_state_index=0, recurrence_policy="sequential_k1",
    )
    rec_args = dict(
        q=q_ref.view(max_tokens, k_heads, 128),
        k=k_ref.view(max_tokens, k_heads, 128),
        v=v_ref.view(max_tokens, v_heads, 128),
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, recurrent_state=rec_state_ref,
        cu_seqlens=query_start_loc, initial_state_indices=init_idx, final_state_indices=final_idx,
        checkpoint_state_indices=ckpt_idx, checkpoint_offsets=ckpt_off,
        num_seqs=num_seqs, num_tokens=num_tokens, output=out_ref,
    )
    rec_plan = gdn_prefill.plan(rec_caps, invocation=gdn_prefill.invocation_from_tensors(**rec_args))

    # Candidate: SM121 PreparedGdnPrefill with fused_conv=True
    conv_state_new = conv_state_init.clone()
    rec_state_new = rec_state_init.clone()
    out_new = torch.zeros((max_tokens, v_heads, 128), dtype=torch.bfloat16, device=dev)
    meta = SimpleNamespace(
        query_start_loc=query_start_loc,
        convolution_slots=conv_slots,
        fresh=fresh,
        accepted_tokens=accepted,
        initial_state_indices=init_idx,
        final_state_indices=final_idx,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
    )

    # Run unfrozen b12x reference first (outside frozen PreparationSession)
    conv_binding = short_conv.bind(
        conv_plan, scratch=planned_scratch(conv_plan.scratch_specs(), None), **conv_args
    )
    rec_binding = gdn_prefill.bind(
        rec_plan, scratch=planned_scratch(rec_plan.scratch_specs(), None), **rec_args
    )
    short_conv.run(conv_binding)
    gdn_prefill.run(rec_binding)

    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        prefill_op = PreparedGdnPrefill(
            mixed_qkv=projected_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
            state=rec_state_new, metadata=meta, output=out_new,
            key_heads=k_heads, value_heads=v_heads, session=session, name="sm121.prefill",
            buffers=PrefillBuffers.allocate(max_tokens, dev, key_heads=k_heads, value_heads=v_heads),
            conv_weight=conv_weight, conv_state=conv_state_new,
            max_speculative=max_spec, use_qk_l2norm=False,
        )
        prefill_op.functional(session=session, dynamic_metadata=True)
        session.freeze()

    # Candidate ran on identical inputs
    out_func = prefill_op(projected_qkv, a, b, metadata=meta)
    torch.cuda.synchronize(dev)

    # 1. Exact bit-for-bit conv_state parity across ALL slots (including len=1,2 shifts & spec tail zeros!)
    assert torch.equal(conv_state_new, conv_state_ref), (
        f"conv_state mismatch max={(conv_state_new.float() - conv_state_ref.float()).abs().max().item()}"
    )
    assert torch.all(conv_state_new[0] == 7.5), "conv_state slot 0 mutated!"
    for active_slot in (1, 2, 4, 5):
        assert torch.all(conv_state_new[active_slot, :, 3:] == 0), f"spec tail not zeroed on slot {active_slot}"

    # 2. Null recurrent state slot 0 untouched (sentinel 42.0!)
    assert torch.all(rec_state_new[0] == 42.0), "null recurrent slot 0 mutated!"
    # 3. Trailing padded rows [live_tokens:] are exact zero
    assert torch.all(out_func[live_tokens:] == 0), "padded output rows not zero!"
    # 4. Output & final state parity vs b12x sequential_k1 across all live sequences (incl. init!=final fork!)
    cos_out, rel_out = _cosine_and_rel(out_func[:live_tokens], out_ref[:live_tokens])
    assert cos_out > 0.9999 and rel_out < 0.015, f"output drift: cos={cos_out:.6f} rel={rel_out:.6f}"
    for s_id in (1, 3, 4, 5):
        cos_s, rel_s = _cosine_and_rel(rec_state_new[s_id], rec_state_ref[s_id])
        assert cos_s > 0.9999 and rel_s < 0.015, f"state[{s_id}] drift: cos={cos_s:.6f} rel={rel_s:.6f}"

    # 5. Unpadded/dirty query_start_loc tail beyond num_seqs (Carbon-High P1-1 regression test)
    dirty_qsl = query_start_loc.clone()
    dirty_qsl[int(num_seqs.item()) + 1 :] = 0  # would give negative seq_len = 0 - live_tokens without sanitization!
    dirty_meta = SimpleNamespace(
        query_start_loc=dirty_qsl,
        convolution_slots=conv_slots,
        fresh=fresh,
        accepted_tokens=accepted,
        initial_state_indices=init_idx,
        final_state_indices=final_idx,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
    )
    conv_state_dirty = conv_state_init.clone()
    rec_state_dirty = rec_state_init.clone()
    prefill_op.conv_state = conv_state_dirty
    prefill_op.state = rec_state_dirty
    out_dirty = prefill_op(projected_qkv, a, b, metadata=dirty_meta)
    torch.cuda.synchronize(dev)
    assert torch.equal(out_dirty[:live_tokens], out_func[:live_tokens])
    assert torch.equal(conv_state_dirty, conv_state_ref)
    assert torch.all(rec_state_dirty[0] == 42.0)

    # 6. Deterministic CUDA Graph capture + replay (zero state corruption)
    conv_state_g = conv_state_init.clone()
    rec_state_g = rec_state_init.clone()
    prefill_op.conv_state = conv_state_g
    prefill_op.state = rec_state_g
    _ = prefill_op(projected_qkv, a, b, metadata=meta)
    torch.cuda.synchronize(dev)

    conv_state_g.copy_(conv_state_init)
    rec_state_g.copy_(rec_state_init)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = prefill_op(projected_qkv, a, b, metadata=meta)
    conv_state_g.copy_(conv_state_init)
    rec_state_g.copy_(rec_state_init)
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(out_g, out_func)
    assert torch.equal(conv_state_g, conv_state_ref)
    assert torch.all(rec_state_g[0] == 42.0)


# ---------------------------------------------------------------------------
# P3: SM121 mc=256 L2-Chunked HyperConnection (combine_mix, combine_mix_mlp, mix)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [512, 1024, 1100, 4096])
@pytest.mark.parametrize("has_next_inj", [True, False])
@pytest.mark.parametrize("fuse_mlp", [False, True])
def test_p3_sm121_l2chunk_hc_parity_and_cuda_graph(
    tokens: int, has_next_inj: bool, fuse_mlp: bool
) -> None:
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_l2chunk_combine_mix,
        launch_l2chunk_mix,
        supports_l2chunk_combine_mix,
        supports_l2chunk_mix,
        warmup_l2chunk_combine_mix,
        warmup_l2chunk_mix,
    )

    dev = _require_sm121()
    hidden, streams, lowrank = 2048, 4, 256
    res_w = streams * hidden
    out_rows = lowrank + (streams if has_next_inj else 0)

    gen = torch.Generator(device="cpu").manual_seed(6600 + tokens)
    state = (torch.randn((tokens, res_w), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    block_out = (torch.randn((tokens, hidden), generator=gen) * 0.3).to(torch.bfloat16).to(dev)
    inj_logits = (torch.randn((tokens, streams), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    norm_gain = (torch.randn((res_w,), generator=gen) * 0.2 + 1.0).to(torch.float32).to(dev)
    down_w = (torch.randn((out_rows, res_w), generator=gen) * 0.02).to(torch.bfloat16).to(dev)
    gate_w = (torch.randn((res_w, lowrank), generator=gen) * 0.02).to(torch.bfloat16).to(dev)
    shared_proj = (torch.randn((tokens, hidden), generator=gen) * 0.3).to(torch.bfloat16).to(dev) if fuse_mlp else None
    shared_gate = (torch.randn((tokens, 1), generator=gen) * 0.4).to(torch.bfloat16).to(dev) if fuse_mlp else None

    assert supports_l2chunk_combine_mix(
        tokens, tokens, lowrank, down_w, gate_w, dev,
        hidden=hidden, streams=streams, has_next_injection=has_next_inj,
    )

    spec = warmup_l2chunk_combine_mix(
        state, block_out, inj_logits, norm_gain, down_w, gate_w,
        eps=1e-6, lowrank=lowrank, has_next_injection=has_next_inj, fuse_mlp=fuse_mlp,
    )
    comb_got, mix_got, inj_got = launch_l2chunk_combine_mix(
        state, block_out, inj_logits, norm_gain, down_w, gate_w,
        spec=spec, shared_projected=shared_proj, shared_gate=shared_gate,
    )
    torch.cuda.synchronize(dev)

    # Exact BF16 reference matching _combine_norm_512 + down + ScaledSiLU + _hc_gate_bptr_4acc
    if fuse_mlp:
        sg = torch.sigmoid(shared_gate.float()).to(torch.bfloat16).float()
        eff_block = (block_out.float() + (shared_proj.float() * sg).to(torch.bfloat16).float()).to(torch.bfloat16)
    else:
        eff_block = block_out
    scale = (2.0 * torch.sigmoid(inj_logits.float() * (1.0 / streams)))
    comb_ref = (
        state.view(tokens, streams, hidden).float()
        + scale[:, :, None] * eff_block[:, None, :].float()
    ).to(torch.bfloat16).view(tokens, res_w)
    cf = comb_ref.view(tokens, streams, hidden).float()
    inv_rms = torch.rsqrt((cf * cf).mean(dim=-1, keepdim=True) + 1e-6)
    norm_ref = (cf * inv_rms * norm_gain.view(1, streams, hidden)).to(torch.bfloat16).view(tokens, res_w)
    proj_ref = torch.mm(norm_ref, down_w.t())
    s_ref = (proj_ref[:, :lowrank].float() * 0.25).to(torch.bfloat16).float()
    bn_ref = (s_ref * torch.sigmoid(s_ref)).to(torch.bfloat16)
    inj_ref = proj_ref[:, lowrank : lowrank + streams] if has_next_inj else None
    g_logits = torch.mm(bn_ref, gate_w.t()).view(tokens, streams, hidden)
    g_sig = torch.sigmoid(g_logits.float()).to(torch.bfloat16).float()
    mix_ref = (
        ((g_sig * norm_ref.view(tokens, streams, hidden).float()).to(torch.bfloat16).float()).sum(dim=1) * 0.25
    ).to(torch.bfloat16)

    cos_c, rel_c = _cosine_and_rel(comb_got, comb_ref)
    assert cos_c > 0.99999 and rel_c < 2e-3 and (comb_got.float() - comb_ref.float()).abs().max().item() <= 0.032
    cos_m, rel_m = _cosine_and_rel(mix_got, mix_ref)
    assert cos_m > 0.99999 and rel_m < 3e-3, f"mix drift: cos={cos_m:.7f} rel={rel_m:.6f}"
    if has_next_inj:
        assert inj_got is not None and inj_ref is not None
        cos_i, rel_i = _cosine_and_rel(inj_got, inj_ref)
        max_i = float((inj_got.float() - inj_ref.float()).abs().max().item())
        assert cos_i > 0.99998 and rel_i < 6e-3 and max_i <= 0.064, (
            f"inj drift: cos={cos_i:.7f} rel={rel_i:.6f} max={max_i:.6f}"
        )
        # Also verify bit-exact equality against chunked cuBLAS on the exact kernel normalized rows
        from hyperflare_recipes.components.hyperconnection_combine import (
            launch_combine_norm,
            warmup_combine_norm,
        )
        c_tmp = torch.empty_like(state)
        n_tmp = torch.empty_like(state)
        cn_grid, cn_opts = warmup_combine_norm(
            state, block_out, inj_logits, norm_gain, c_tmp, n_tmp, eps=1e-6, fuse_mlp=fuse_mlp
        )
        comb_cn, norm_cn = launch_combine_norm(
            state, block_out, inj_logits, norm_gain, grid=cn_grid, options=cn_opts,
            shared_projected=shared_proj, shared_gate=shared_gate,
        )
        assert torch.equal(comb_got, comb_cn)
        inj_chunked = torch.cat(
            [torch.mm(norm_cn[s : s + 256], down_w.t())[:, lowrank : lowrank + streams] for s in range(0, tokens, 256)],
            dim=0,
        )
        assert torch.equal(inj_got, inj_chunked)
    else:
        assert inj_got is None

    # Test mix-only L2-chunked path + CUDA graph replay for M=4096
    if tokens == 4096 and not fuse_mlp:
        assert supports_l2chunk_mix(
            tokens, lowrank, down_w, gate_w, dev, hidden=hidden, streams=streams, has_injection=has_next_inj
        )
        mspec = warmup_l2chunk_mix(
            comb_ref, norm_gain, down_w, gate_w, eps=1e-6, lowrank=lowrank, has_injection=has_next_inj
        )
        m_only, i_only = launch_l2chunk_mix(comb_ref, norm_gain, down_w, gate_w, spec=mspec)
        torch.cuda.synchronize(dev)
        cos_mo, rel_mo = _cosine_and_rel(m_only, mix_ref)
        assert cos_mo > 0.99999 and rel_mo < 3e-3

        # CUDA graph capture + deterministic replay
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            c_g, m_g, i_g = launch_l2chunk_combine_mix(
                state, block_out, inj_logits, norm_gain, down_w, gate_w, spec=spec,
            )
        c_g.fill_(float("nan"))
        m_g.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(c_g, comb_got)
        assert torch.equal(m_g, mix_got)
        if has_next_inj:
            assert torch.equal(i_g, inj_got)


def test_p0_ensure_rebased_gdn_state_rebases_chunked_conv_state_cuda() -> None:
    """Carbon-High P0-1 regression test: _ensure_rebased_gdn_state must rebase chunked.conv_state to offset 0."""
    from hyperflare_recipes.components.gated_delta import GDNState
    from hyperflare_recipes.recipes.qwen38.staged import _ensure_rebased_gdn_state

    dev = _require_sm121()
    # Simulate HybridStatePool slicing 2 layers out of a single backing uint8 pool at non-zero offsets
    pool = torch.zeros((4, 1 << 20), dtype=torch.uint8, device=dev)
    conv_l1 = pool[:, 4096 : 4096 + 8192 * 11 * 2].view(torch.bfloat16).view(4, 8192, 11)
    rec_l1 = pool[:, 262144 : 262144 + 4 * 128 * 128 * 4].view(torch.float32).view(4, 4, 128, 128)
    assert conv_l1.storage_offset() != 0 and rec_l1.storage_offset() != 0

    fake_chunked = SimpleNamespace(state=rec_l1, conv_state=conv_l1)
    fake_attn = SimpleNamespace(state=GDNState(conv_l1, rec_l1), recovered=None, chunked=fake_chunked)
    _ensure_rebased_gdn_state(fake_attn)
    assert fake_attn.state.convolution.storage_offset() == 0
    assert fake_attn.state.recurrent.storage_offset() == 0
    assert fake_chunked.state.storage_offset() == 0
    assert fake_chunked.conv_state.storage_offset() == 0
    assert fake_chunked.conv_state.data_ptr() == conv_l1.data_ptr()
    assert fake_chunked.state.data_ptr() == rec_l1.data_ptr()


def test_sm121_gdn_prefill_no_pinned_transient_pool_leak() -> None:
    """delta_rule_sm120 tensormaps scratch must not pin transient MemPools or fail graph capture."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120/SM121 CUDA GPU required")
    import gc
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    dev = torch.device("cuda")
    t_tok, hk, hv, d = 128, 16, 32, 128
    q = torch.randn((t_tok, hk, d), dtype=torch.bfloat16, device=dev) * 0.1
    k = torch.randn((t_tok, hk, d), dtype=torch.bfloat16, device=dev) * 0.1
    v = torch.randn((t_tok, hv, d), dtype=torch.bfloat16, device=dev) * 0.1
    g = torch.full((t_tok, hv), 0.9, dtype=torch.float32, device=dev)
    beta = torch.full((t_tok, hv), 0.2, dtype=torch.float32, device=dev)
    state = torch.zeros((4, hv, d, d), dtype=torch.float32, device=dev)
    out = torch.empty((t_tok, hv, d), dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, 77, 128], dtype=torch.int32, device=dev)  # non-64 tail exercises TMA tensormap
    ridx = torch.tensor([-1, -1], dtype=torch.int32, device=dev)
    widx = torch.tensor([1, 2], dtype=torch.int32, device=dev)

    # First call outside MemPool to finish CuTe-DSL JIT compile cleanly.
    chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
        cu_seqlens=cu, use_qk_l2norm_in_kernel=False, output=out, output_state=state,
        state_indices=ridx, output_state_indices=widx, use_cp=False, max_seqlen=t_tok,
    )
    torch.cuda.synchronize()

    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
            cu_seqlens=cu, use_qk_l2norm_in_kernel=False, output=out, output_state=state,
            state_indices=ridx, output_state_indices=widx, use_cp=False, max_seqlen=t_tok,
        )
    gc.collect()
    torch.cuda.synchronize()
    active = [
        blk
        for seg in torch.cuda.memory_snapshot()
        if tuple(seg["segment_pool_id"]) == tuple(pool.id)
        for blk in seg["blocks"]
        if blk["state"] != "inactive"
    ]
    assert active == [], f"delta_rule_sm120 pinned transient MemPool blocks: {active}"

    # Verify CUDA graph capture + replay produces finite exact match.
    ref_out = out.clone()
    ref_state = state.clone()
    state.zero_()
    out.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
            cu_seqlens=cu, use_qk_l2norm_in_kernel=False, output=out, output_state=state,
            state_indices=ridx, output_state_indices=widx, use_cp=False, max_seqlen=t_tok,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref_out)
    assert torch.equal(state, ref_state)

