# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM89 numerical parity and contract tests for Gemma 4 Triton sliding/wide paged prefill and vision attention."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import sliding_paged_prefill as spp
from hyperflare_recipes.components import wide_paged_prefill as wpp
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from hyperflare_recipes.recipes.gemma4.vision import HEAD_DIM, HEADS
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit GPU assignment via FLARE_RUN_CUDA_TESTS=1",
)


def _require_sm89() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 9):
        pytest.skip("SM89 CUDA required")
    return torch.device("cuda", 0)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.dot(af, bf).item() / max(af.norm().item() * bf.norm().item(), 1e-30))


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af - bf).norm().item() / max(bf.norm().item(), 1e-30))


def _ref_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    window_left: int | None,
    softmax_scale: float,
    k_descale: float = 1.0,
    v_descale: float = 1.0,
) -> torch.Tensor:
    out = torch.zeros_like(q)
    page_size = k_cache.shape[1]
    n_q_heads = q.shape[1]
    n_kv_heads = k_cache.shape[2]
    group = n_q_heads // n_kv_heads
    for b in range(page_table.shape[0]):
        q_start = int(cu_seqlens_q[b].item())
        q_end = int(cu_seqlens_q[b + 1].item())
        q_len = q_end - q_start
        kv_len = int(cache_seqlens[b].item())
        if q_len == 0 or kv_len <= 0:
            continue
        k_seq = []
        v_seq = []
        for pos in range(kv_len):
            pg = int(page_table[b, pos // page_size].item())
            off = pos % page_size
            k_seq.append(k_cache[pg, off].float() * k_descale)
            v_seq.append(v_cache[pg, off].float() * v_descale)
        k_t = torch.stack(k_seq, dim=0).repeat_interleave(group, dim=1)  # [kv_len, hq, d]
        v_t = torch.stack(v_seq, dim=0).repeat_interleave(group, dim=1)
        q_t = q[q_start:q_end].float()  # [q_len, hq, d]
        scores = torch.einsum("qhd,khd->hqk", q_t, k_t) * softmax_scale
        q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device)[:, None]
        k_pos = torch.arange(kv_len, device=q.device)[None, :]
        mask = k_pos > q_pos
        if window_left is not None:
            mask = mask | (k_pos < q_pos - window_left)
        scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        res = torch.einsum("hqk,khd->qhd", probs, v_t)
        out[q_start:q_end] = res.to(q.dtype)
    return out


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_sliding_paged_prefill_d256_parity(kv_dtype: torch.dtype) -> None:
    dev = _require_sm89()
    gen = torch.Generator(device="cpu").manual_seed(11)
    q_len, kv_len, page_size = 96, 160, 64
    n_pages = 4
    hq, hkv, dim = 8, 4, 256
    window_left = 63
    rel_tol = 0.01 if kv_dtype == torch.bfloat16 else 0.035

    q = (torch.randn((q_len, hq, dim), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    k_cache = (torch.randn((n_pages, page_size, hkv, dim), generator=gen) * 0.4).to(kv_dtype).to(dev)
    v_cache = (torch.randn((n_pages, page_size, hkv, dim), generator=gen) * 0.4).to(kv_dtype).to(dev)
    page_table = torch.tensor([[2, 0, 1, 3]], dtype=torch.int32, device=dev)
    cache_seqlens = torch.tensor([kv_len], dtype=torch.int32, device=dev)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
    k_descale = torch.tensor([math.sqrt(dim) if kv_dtype == torch.float8_e4m3fn else 1.0], dtype=torch.float32, device=dev)
    v_descale = torch.tensor([1.0], dtype=torch.float32, device=dev)
    softmax_scale = 1.0 if kv_dtype == torch.bfloat16 else (dim ** -0.5)
    out = torch.empty_like(q)

    tensors = (q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, k_descale, v_descale, out)
    query = spp.Query(tuple(spp.tensor_facts(x) for x in tensors), window_left, softmax_scale)
    tactic = spp._tactics(query)[0]
    payload = spp.CONTRACT.encode_query(query)
    programs = spp.compile_prefill(payload, tactic, dev.index)
    spp.load_programs(programs)
    state = spp.attach_programs(spp.State(query, tactic, programs), *programs.values())
    state.run(tensors)
    torch.cuda.synchronize(dev)

    ref = _ref_paged_attention(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=window_left,
        softmax_scale=softmax_scale,
        k_descale=float(k_descale.item()),
        v_descale=float(v_descale.item()),
    )
    cos = _cosine(out, ref)
    rel_l2 = _rel_l2(out, ref)
    assert torch.isfinite(out).all()
    assert cos >= 0.9999, f"sliding paged prefill ({kv_dtype}) cos={cos:.7f}"
    assert rel_l2 < rel_tol, f"sliding paged prefill ({kv_dtype}) rel_l2={rel_l2:.6f}"


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_wide_paged_prefill_d512_parity(kv_dtype: torch.dtype) -> None:
    dev = _require_sm89()
    gen = torch.Generator(device="cpu").manual_seed(23)
    q_len, kv_len, page_size = 64, 144, 64
    n_pages = 4
    hq, hkv, dim = 8, 2, 512
    half = dim // 2
    rel_tol = 0.01 if kv_dtype == torch.bfloat16 else 0.035

    q = (torch.randn((q_len, hq, dim), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    k_cache = (torch.randn((n_pages, page_size, hkv, dim), generator=gen) * 0.4).to(kv_dtype).to(dev)
    v_lo = (torch.randn((n_pages, page_size, hkv, half), generator=gen) * 0.4).to(kv_dtype).to(dev)
    v_hi = (torch.randn((n_pages, page_size, hkv, half), generator=gen) * 0.4).to(kv_dtype).to(dev)
    page_table = torch.tensor([[3, 1, 0, 2]], dtype=torch.int32, device=dev)
    cache_seqlens = torch.tensor([kv_len], dtype=torch.int32, device=dev)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
    k_descale = torch.tensor([math.sqrt(dim) if kv_dtype == torch.float8_e4m3fn else 1.0], dtype=torch.float32, device=dev)
    v_descale = torch.tensor([1.0], dtype=torch.float32, device=dev)
    softmax_scale = 1.0 if kv_dtype == torch.bfloat16 else (dim ** -0.5)
    out = torch.empty_like(q)

    tensors = (q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, k_descale, v_descale, out)
    query = wpp.Query(tuple(wpp.tensor_facts(x) for x in tensors), softmax_scale)
    tactic = wpp._tactics(query)[0]
    payload = wpp.CONTRACT.encode_query(query)
    programs = wpp.compile_prefill(payload, tactic, dev.index)
    wpp.load_programs(programs)
    state = wpp.attach_programs(wpp.State(query, tactic, programs), *programs.values())
    state.run(tensors)
    torch.cuda.synchronize(dev)

    v_full = torch.cat((v_lo, v_hi), dim=-1)
    ref = _ref_paged_attention(
        q,
        k_cache,
        v_full,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=None,
        softmax_scale=softmax_scale,
        k_descale=float(k_descale.item()),
        v_descale=float(v_descale.item()),
    )
    cos = _cosine(out, ref)
    rel_l2 = _rel_l2(out, ref)
    assert torch.isfinite(out).all()
    assert cos >= 0.9999, f"wide paged prefill ({kv_dtype}) cos={cos:.7f}"
    assert rel_l2 < rel_tol, f"wide paged prefill ({kv_dtype}) rel_l2={rel_l2:.6f}"


def test_prepared_sliding_paged_prefill_functional_zeros_padded_rows() -> None:
    dev = _require_sm89()
    gen = torch.Generator(device="cpu").manual_seed(31)
    tokens, active_q, kv_len, page_size, n_pages = 96, 60, 128, 64, 4
    hq, hkv, dim = 8, 4, 256
    window_left = 63

    q = (torch.randn((tokens, hq, dim), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    k_cache = (torch.randn((n_pages, page_size, hkv, dim), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    v_cache = (torch.randn((n_pages, page_size, hkv, dim), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    page_table = torch.tensor([[2, 0, 1, 3]], dtype=torch.int32, device=dev)
    cache_seqlens = torch.tensor([kv_len], dtype=torch.int32, device=dev)
    cu_seqlens_q = torch.tensor([0, active_q], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)

    arena = ScratchArena(dev)
    with RecordedPreparationSession(
        device=dev,
        checkpoint="test-sliding-prefill",
        workload_schema="test",
        numerical_policy="default",
        compile_workers=1,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        op = spp.PreparedSlidingPagedPrefill(
            q,
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            out,
            window=window_left,
            softmax_scale=1.0,
            session=session,
            workspace=arena,
            name="sliding_prefill_fn_test",
        )
        fn = op.functional(session=session)
        session.tune(show_progress=False)
        session.freeze()

        actual = fn(
            q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        torch.cuda.synchronize(dev)

        # Functional validation must reject mismatched V cache dtype and non-unit inner stride.
        with pytest.raises(ValueError, match="KV cache"):
            fn(
                q,
                k_cache=k_cache,
                v_cache=v_cache.to(torch.float8_e4m3fn),
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
        with pytest.raises(ValueError, match="KV cache"):
            fn(
                q,
                k_cache=k_cache,
                v_cache=v_cache.transpose(1, 3).contiguous().transpose(1, 3),
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )

        # Exact outer-stride equality is required even when shape, dtype and inner stride match.
        padded = torch.empty(
            (n_pages, page_size, hkv, dim + 8), dtype=torch.bfloat16, device=dev
        )[..., :dim]
        assert padded.shape == k_cache.shape and padded.stride(-1) == 1
        assert padded.stride() != k_cache.stride()
        with pytest.raises(ValueError, match="KV cache"):
            fn(
                q,
                k_cache=padded,
                v_cache=v_cache,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )

    ref = _ref_paged_attention(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=window_left,
        softmax_scale=1.0,
    )
    assert torch.equal(actual[active_q:], torch.zeros_like(actual[active_q:]))
    assert _cosine(actual[:active_q], ref[:active_q]) >= 0.9999
    assert _rel_l2(actual[:active_q], ref[:active_q]) < 0.01


def test_prepared_wide_paged_prefill_functional_zeros_padded_rows() -> None:
    dev = _require_sm89()
    gen = torch.Generator(device="cpu").manual_seed(41)
    tokens, active_q, kv_len, page_size, n_pages = 64, 37, 128, 64, 4
    hq, hkv, dim = 8, 2, 512
    half = dim // 2

    q = (torch.randn((tokens, hq, dim), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    k_cache = (torch.randn((n_pages, page_size, hkv, dim), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    v_lo = (torch.randn((n_pages, page_size, hkv, half), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    v_hi = (torch.randn((n_pages, page_size, hkv, half), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    page_table = torch.tensor([[3, 1, 0, 2]], dtype=torch.int32, device=dev)
    cache_seqlens = torch.tensor([kv_len], dtype=torch.int32, device=dev)
    cu_seqlens_q = torch.tensor([0, active_q], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)

    arena = ScratchArena(dev)
    with RecordedPreparationSession(
        device=dev,
        checkpoint="test-wide-prefill",
        workload_schema="test",
        numerical_policy="default",
        compile_workers=1,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        op = wpp.PreparedWidePagedPrefill(
            q,
            k_cache,
            v_lo,
            v_hi,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            out,
            softmax_scale=1.0,
            session=session,
            workspace=arena,
            name="wide_prefill_fn_test",
        )
        fn = op.functional(session=session)
        session.tune(show_progress=False)
        session.freeze()

        actual = fn(
            q,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        torch.cuda.synchronize(dev)

    ref = _ref_paged_attention(
        q,
        k_cache,
        torch.cat((v_lo, v_hi), dim=-1),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=None,
        softmax_scale=1.0,
    )
    assert torch.equal(actual[active_q:], torch.zeros_like(actual[active_q:]))
    assert _cosine(actual[:active_q], ref[:active_q]) >= 0.9999
    assert _rel_l2(actual[:active_q], ref[:active_q]) < 0.01


def test_gemma4_vision_varlen_attention_sm89_bound_and_functional() -> None:
    dev = _require_sm89()
    gen = torch.Generator(device="cpu").manual_seed(7)
    t_len = 48
    q = (torch.randn((t_len, HEADS, HEAD_DIM), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    k = (torch.randn((t_len, HEADS, HEAD_DIM), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    v = (torch.randn((t_len, HEADS, HEAD_DIM), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    cu = torch.tensor([0, 20, t_len], dtype=torch.int32, device=dev)
    out_buf = torch.empty_like(q)

    ref = torch.empty_like(q)
    for start, end in ((0, 20), (20, t_len)):
        scores = torch.einsum("qhd,khd->hqk", q[start:end].float(), k[start:end].float()) * 1.0
        probs = torch.softmax(scores, dim=-1)
        ref[start:end] = torch.einsum("hqk,khd->qhd", probs, v[start:end].float()).to(q.dtype)

    # Bound mode (no arguments) via PreparedVarlenAttention with softmax_scale=1.0 on SM89.
    attn_bound = PreparedVarlenAttention(
        q, k, v, cu, out_buf, session=None, workspace=None, name="gemma4.vision.test", softmax_scale=1.0
    )
    assert attn_bound.sm89 is True
    assert attn_bound.softmax_scale == 1.0
    bound_out = attn_bound()
    torch.cuda.synchronize(dev)
    assert bound_out is out_buf
    assert _cosine(bound_out, ref) >= 0.9999
    assert _rel_l2(bound_out, ref) < 0.01

    # Non-contiguous output buffer in bound mode.
    strided_storage = torch.empty((t_len, HEADS, HEAD_DIM * 2), dtype=q.dtype, device=dev)
    strided_out = strided_storage[:, :, :HEAD_DIM]
    assert not strided_out.is_contiguous()
    attn_strided = PreparedVarlenAttention(
        q, k, v, cu, strided_out, session=None, workspace=None, name="gemma4.vision.strided", softmax_scale=1.0
    )
    assert attn_strided() is strided_out
    torch.cuda.synchronize(dev)
    assert _cosine(strided_out, ref) >= 0.9999
    assert _rel_l2(strided_out, ref) < 0.01

    # Functional mode: detaches bound buffers on finalization and allocates fresh output per call.
    finalizers = []
    session = SimpleNamespace(register_finalizer=lambda fn, **kw: finalizers.append(fn))
    import hyperflare_recipes.components.varlen_attention as varlen_mod

    orig_reg = varlen_mod.register_finalizer
    try:
        varlen_mod.register_finalizer = lambda _sess, fn, **kw: finalizers.append(fn)
        attn_fn = PreparedVarlenAttention(
            q, k, v, cu, out_buf, session=session, workspace=None, name="gemma4.vision.fn", softmax_scale=1.0
        ).functional(session=session)
    finally:
        varlen_mod.register_finalizer = orig_reg
    for fn in finalizers:
        fn()
    assert attn_fn.out is None
    assert attn_fn.q is None and attn_fn.k is None and attn_fn.v is None and attn_fn.cu is None

    fn_out = attn_fn(q, k, v, cu)
    torch.cuda.synchronize(dev)
    assert fn_out is not out_buf
    assert _cosine(fn_out, ref) >= 0.9999
    assert _rel_l2(fn_out, ref) < 0.01


def test_gemma4_attention_sm89_bf16_kv_preserves_unit_softmax_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: on SM89 with BF16 KV, both sliding & wide prefill must pass softmax_scale=1.0 and not pre-scale Q."""
    dev = _require_sm89()
    import hyperflare_recipes.recipes.gemma4.attention as gemma4_attn

    captured: list[tuple[str, dict]] = []

    class _FakeAttn:
        def __init__(self, tag, kwargs):
            self.tag = tag
            self.kwargs = kwargs

        def functional(self, **kw):
            return self

    class _FakeProj:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kw):
            return self

    monkeypatch.setattr(gemma4_attn, "prepare_projection", lambda *a, **kw: _FakeProj())
    monkeypatch.setattr(gemma4_attn, "PreparedAllReduce", lambda *a, **kw: _FakeProj())
    monkeypatch.setattr(gemma4_attn, "PreparedWindowStaging", lambda *a, **kw: _FakeProj())
    monkeypatch.setattr(gemma4_attn, "PreparedPagedKVWriter", lambda *a, **kw: _FakeProj())
    monkeypatch.setattr(
        gemma4_attn,
        "PreparedSlidingPagedPrefill",
        lambda *a, **kw: (captured.append(("sliding", kw)) or _FakeAttn("sliding", kw)),
    )
    monkeypatch.setattr(
        gemma4_attn,
        "PreparedWidePagedPrefill",
        lambda *a, **kw: (captured.append(("wide", kw)) or _FakeAttn("wide", kw)),
    )

    class _FakeConfig:
        rms_norm_eps = 1e-6
        sliding_window = 512
        sliding_donor_layer = 0
        hidden = 256

        def is_sliding(self, layer: int) -> bool:
            return layer == 0

        def is_kv_shared(self, layer: int) -> bool:
            return False

        def local_heads(self, shard) -> int:
            return 8

        def local_kv_heads(self, layer: int, shard) -> int:
            return 4

        def layer_head_dim(self, layer: int) -> int:
            return 256 if layer == 0 else 512

    class _FakePool:
        kv_dtype = torch.bfloat16
        memory_capacity = torch.tensor([1, 4], dtype=torch.int32)

        def attention(self, layer: int, cfg, shard=None):
            if layer == 0:
                return (
                    torch.zeros((2, 128, 4, 256), dtype=torch.bfloat16, device=dev),
                    torch.zeros((2, 128, 4, 256), dtype=torch.bfloat16, device=dev),
                )
            return (
                torch.zeros((4, 128, 4, 512), dtype=torch.bfloat16, device=dev),
                torch.zeros((4, 128, 4, 256), dtype=torch.bfloat16, device=dev),
                torch.zeros((4, 128, 4, 256), dtype=torch.bfloat16, device=dev),
            )

    cfg = _FakeConfig()
    pool = _FakePool()
    src = torch.zeros((32, 256), dtype=torch.bfloat16, device=dev)
    meta = SimpleNamespace(
        lengths=torch.tensor([32], dtype=torch.int32, device=dev),
        page_table=torch.zeros((1, 4), dtype=torch.int32, device=dev),
        query_start_loc=torch.tensor([0, 32], dtype=torch.int32, device=dev),
        positions=torch.arange(32, dtype=torch.int32, device=dev),
    )
    cache_meta = SimpleNamespace(
        slots=torch.arange(32, dtype=torch.int64, device=dev),
        lengths=torch.tensor([32], dtype=torch.int32, device=dev),
    )
    unit = torch.ones(1, dtype=torch.float32, device=dev)
    kd_s = torch.tensor([16.0], dtype=torch.float32, device=dev)
    kd_f = torch.tensor([math.sqrt(512.0)], dtype=torch.float32, device=dev)
    dummy_weights = {
        "q_norm": torch.ones(256, dtype=torch.bfloat16, device=dev),
        "k_norm": torch.ones(256, dtype=torch.bfloat16, device=dev),
        "q_proj": torch.zeros((1, 1), dtype=torch.bfloat16, device=dev),
        "k_proj": torch.zeros((1, 1), dtype=torch.bfloat16, device=dev),
        "v_proj": torch.zeros((1, 1), dtype=torch.bfloat16, device=dev),
        "o_proj": torch.zeros((1, 1), dtype=torch.bfloat16, device=dev),
    }

    attn_s = gemma4_attn.PreparedAttention(
        0, dummy_weights, cfg, src, meta, pool, mode="prefill", session=None, name="l0",
        workspace=None, examples={}, cache_metadata=cache_meta, unit_scale=unit, k_descale=kd_s,
    )
    attn_w = gemma4_attn.PreparedAttention(
        1, dummy_weights, cfg, src, meta, pool, mode="prefill", session=None, name="l1",
        workspace=None, examples={}, cache_metadata=cache_meta, unit_scale=unit, k_descale=kd_f,
    )
    assert attn_s.prefill_query_scale is None
    assert attn_w.prefill_query_scale is None
    assert [tag for tag, _ in captured] == ["sliding", "wide"]
    for _tag, kw in captured:
        assert kw["softmax_scale"] == 1.0
        assert kw["k_descale"] is None
        assert kw["v_descale"] is None


def test_prefill_admission_rejections() -> None:
    dev = _require_sm89()
    session = SimpleNamespace(prepare=lambda _reqs: None)

    # Sliding prefill rejections.
    q = torch.zeros((32, 6, 256), dtype=torch.bfloat16, device=dev)
    kc = torch.zeros((2, 64, 4, 256), dtype=torch.bfloat16, device=dev)
    vc = torch.zeros_like(kc)
    pt = torch.zeros((1, 2), dtype=torch.int32, device=dev)
    lens = torch.zeros((1,), dtype=torch.int32, device=dev)
    cu = torch.tensor([0, 32], dtype=torch.int32, device=dev)
    out = torch.zeros_like(q)

    with pytest.raises(ValueError, match="divisible"):
        spp.PreparedSlidingPagedPrefill(q, kc, vc, pt, lens, cu, out, window=32, session=session, name="bad.heads")

    q_ok = torch.zeros((32, 8, 256), dtype=torch.bfloat16, device=dev)
    out_ok = torch.zeros_like(q_ok)
    kc_p0 = torch.zeros((2, 0, 4, 256), dtype=torch.bfloat16, device=dev)
    with pytest.raises(ValueError, match="page_size"):
        spp.PreparedSlidingPagedPrefill(q_ok, kc_p0, kc_p0, pt, lens, cu, out_ok, window=32, session=session, name="bad.p0")

    pt_b0 = torch.zeros((0, 2), dtype=torch.int32, device=dev)
    lens_b0 = torch.zeros((0,), dtype=torch.int32, device=dev)
    cu_b0 = torch.zeros((1,), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="positive"):
        spp.PreparedSlidingPagedPrefill(q_ok, kc, vc, pt_b0, lens_b0, cu_b0, out_ok, window=32, session=session, name="bad.b0")

    pt_m0 = torch.zeros((1, 0), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="positive"):
        spp.PreparedSlidingPagedPrefill(q_ok, kc, vc, pt_m0, lens, cu, out_ok, window=32, session=session, name="bad.m0")

    # Wide prefill rejections.
    qw = torch.zeros((32, 6, 512), dtype=torch.bfloat16, device=dev)
    kw = torch.zeros((2, 64, 4, 512), dtype=torch.bfloat16, device=dev)
    vlo = torch.zeros((2, 64, 4, 256), dtype=torch.bfloat16, device=dev)
    vhi = torch.zeros_like(vlo)
    ow = torch.zeros_like(qw)
    with pytest.raises(ValueError, match="divisible"):
        wpp.PreparedWidePagedPrefill(qw, kw, vlo, vhi, pt, lens, cu, ow, session=session, name="bad.wheads")

    qw_ok = torch.zeros((32, 8, 512), dtype=torch.bfloat16, device=dev)
    ow_ok = torch.zeros_like(qw_ok)
    kw_p0 = torch.zeros((2, 0, 4, 512), dtype=torch.bfloat16, device=dev)
    vlo_p0 = torch.zeros((2, 0, 4, 256), dtype=torch.bfloat16, device=dev)
    with pytest.raises(ValueError, match="page_size"):
        wpp.PreparedWidePagedPrefill(qw_ok, kw_p0, vlo_p0, vlo_p0, pt, lens, cu, ow_ok, session=session, name="bad.wp0")

    with pytest.raises(ValueError, match="positive"):
        wpp.PreparedWidePagedPrefill(qw_ok, kw, vlo, vhi, pt_b0, lens_b0, cu_b0, ow_ok, session=session, name="bad.wb0")

    with pytest.raises(ValueError, match="positive"):
        wpp.PreparedWidePagedPrefill(qw_ok, kw, vlo, vhi, pt_m0, lens, cu, ow_ok, session=session, name="bad.wm0")

    bad_scale = torch.ones((2,), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="k_descale"):
        wpp.PreparedWidePagedPrefill(
            qw_ok, kw, vlo, vhi, pt, lens, cu, ow_ok, k_descale=bad_scale, session=session, name="bad.kd"
        )
    with pytest.raises(ValueError, match="v_descale"):
        wpp.PreparedWidePagedPrefill(
            qw_ok, kw, vlo, vhi, pt, lens, cu, ow_ok, v_descale=torch.ones((1,), dtype=torch.float16, device=dev),
            session=session, name="bad.vd"
        )
