# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU coverage for DeepSeek V4.1 Wave 3 Pass A (CF_MLP, coupled Gumbel, CERT=2)."""

from __future__ import annotations

import ast
import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PICO_CFMLP: Path | None = Path(p) if (p := os.environ.get("FLARE_TEST_CFMLP_PATH")) else None


def _sm12_gpus(capability, count=4):
    from ignition import planning

    return tuple(
        planning.Gpu(i, "GPU", f"GPU-{i}", 96 << 30, 90 << 30, capability)
        for i in range(count)
    )


def _reference_load_bin(path):
    words = np.fromfile(path, dtype=np.float32)
    assert len(words) == 1384, f"expected 1384 words, got {len(words)}"
    offset = 0

    def take(n):
        nonlocal offset
        values = words[offset : offset + n]
        offset += n
        return values

    return {
        "mu": take(15),
        "sd": take(15),
        "w1": take(64 * 15).reshape(64, 15),
        "b1": take(64),
        "w2": take(5 * 64).reshape(5, 64),
        "b2": take(5),
        "a": take(5),
    }


def _reference_eval_bin(weights, x):
    c = x[:, :5]
    h = np.maximum(((x - weights["mu"]) / weights["sd"]) @ weights["w1"].T + weights["b1"], 0.0)
    return weights["a"] * c + h @ weights["w2"].T + weights["b2"]


def _reference_mul32(left, right):
    mask = 0xFFFFFFFF
    left = left & mask
    right = right & mask
    left_lo = left & 0xFFFF
    left_hi = (left >> 16) & 0xFFFF
    right_lo = right & 0xFFFF
    right_hi = (right >> 16) & 0xFFFF
    low_lo = left_lo * right_lo
    cross = left_lo * right_hi + left_hi * right_lo + (low_lo >> 16)
    low = (low_lo & 0xFFFF) | ((cross & 0xFFFF) << 16)
    high = left_hi * right_hi + (cross >> 16)
    return low & mask, high & mask


def _independent_gumbel_noise(seeds, positions, token_ids):
    seeds_t = torch.as_tensor(seeds, dtype=torch.int64)
    positions_t = torch.as_tensor(positions, dtype=torch.int64)
    tokens_t = torch.as_tensor(token_ids, dtype=torch.int64)
    seed, position, token = torch.broadcast_tensors(seeds_t, positions_t, tokens_t)
    mask = 0xFFFFFFFF
    key0 = seed & mask
    key1 = (seed >> 32) & mask
    c0 = token & mask
    c1 = position & mask
    c2 = (position >> 32) & mask
    c3 = torch.full_like(c0, 0x47554D42)
    for _ in range(10):
        low0, high0 = _reference_mul32(c0, 0xD2511F53)
        low1, high1 = _reference_mul32(c2, 0xCD9E8D57)
        c0, c1, c2, c3 = (
            (high1 ^ c1 ^ key0) & mask,
            low1,
            (high0 ^ c3 ^ key1) & mask,
            low0,
        )
        key0 = (key0 + 0x9E3779B9) & mask
        key1 = (key1 + 0xBB67AE85) & mask
    bits = c0 & mask
    uniform = (
        (bits >> 16).to(torch.float32) * 65536.0
        + (bits & 0xFFFF).to(torch.float32)
        + 0.5
    ) * 2.3283064365386963e-10
    uniform = torch.clamp(uniform, max=0.9999999403953552)
    return -torch.log(-torch.log1p(-uniform))


def _regularized_gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) without SciPy."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        n = 1
        while True:
            term *= x / (a + n)
            total += term
            n += 1
            if abs(term) <= abs(total) * 1e-15 or n > 10000:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))
    b = x + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for n in range(1, 10001):
        an = -n * (n - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h))


def _chi_square_p(observed: torch.Tensor, probabilities: torch.Tensor) -> tuple[float, float]:
    counts = observed.to(torch.float64)
    total = float(counts.sum().item())
    expected = probabilities.to(torch.float64) * total
    chi2 = float(((counts - expected) ** 2 / expected).sum().item())
    df = int(counts.numel()) - 1
    return chi2, _regularized_gamma_q(df / 2.0, chi2 / 2.0)


def _install_certified_head_fakes(monkeypatch, *, coarse_fn=None, remote_bad=False):
    from hyperflare_recipes.components import vocabulary

    records = {
        "coarse": [],
        "gemv": [],
        "gemv_tiles": [],
        "gather": [],
        "remote_bad": [bool(remote_bad)],
    }

    class _FakeQuantizedProjection:
        def __init__(self, source_arg, coarse_weight, output, *, session=None, name="",
                     workspace=None, activation_mode=None, **kwargs):
            self.source_arg = source_arg
            self.weight = coarse_weight
            self.output = output
            self.name = name
            self.activation_mode = activation_mode
            self.plan = SimpleNamespace(name=name)
            records["coarse"].append(
                ("init", tuple(source_arg.shape), tuple(output.shape), output.dtype, activation_mode)
            )

        def functional(self, **kwargs):
            self.output = None
            return self

        def __call__(self, source_arg):
            if coarse_fn is None:
                value = source_arg.float() @ self.weight.float().T
            else:
                value = coarse_fn(source_arg, self.weight, self.output)
            value = value.to(torch.float32)
            records["coarse"].append(("call", tuple(source_arg.shape), tuple(value.shape)))
            if self.output is not None:
                self.output.copy_(value)
                return self.output
            return value

    class _FakeGather:
        def __init__(self, source_arg, output, *, runtime=None, session=None, coordinator=None,
                     name="", **kwargs):
            self.output = output
            self.runtime = runtime
            self.source_shape = tuple(source_arg.shape)
            self.output_shape = tuple(output.shape)
            records["gather"].append(("init", self.source_shape, self.output_shape))

        def functional(self, **kwargs):
            return self

        def __call__(self, source_arg, output=None):
            out = self.output if output is None else output
            cols = int(source_arg.shape[1])
            world = int(out.shape[1]) // cols
            view = out.view(source_arg.shape[0], world, cols)
            view.zero_()
            view[:, :, 0].fill_(-float("inf"))
            view[:, 0, :].copy_(source_arg)
            if records["remote_bad"][0] and world > 1:
                view[:, 1, 1].fill_(1.0)
            records["gather"].append(("call", tuple(source_arg.shape), tuple(out.shape)))
            return out

    class _FakeGemv:
        def query_from_call(self, source_arg, weight_arg, out=None, cta_mask=None):
            records["gemv"].append(
                ("query", tuple(source_arg.shape), tuple(weight_arg.shape), tuple(out.shape),
                 tuple(cta_mask.shape), cta_mask.dtype)
            )
            return SimpleNamespace(cta_mask=cta_mask)

        def plan(self, query):
            records["gemv"].append(("plan",))
            return SimpleNamespace()

        def bf16_gemv_masked(self, source_arg, weight_arg, cta_mask, *, out=None, plan=None,
                             flags=None):
            from torch.fx.experimental.proxy_tensor import get_proxy_mode

            true = source_arg.float() @ weight_arg.float().T
            tile_mask = cta_mask.to(torch.bool).repeat_interleave(vocabulary.CERT_TILE_N)
            out.copy_(torch.where(tile_mask[None, :], true, torch.full_like(true, -float("inf"))))
            if get_proxy_mode() is None and not torch.compiler.is_compiling():
                active = int(cta_mask.sum().item())
                records["gemv"].append(("gemv", active, tuple(out.shape), flags is not None))
                records["gemv_tiles"].append((active, int(cta_mask.numel())))
            return out

    fake_gemv = _FakeGemv()
    monkeypatch.setattr(vocabulary, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(vocabulary, "PreparedAllGather", _FakeGather)
    monkeypatch.setattr(vocabulary, "bf16_gemv", fake_gemv)
    return records


def _build_certified_head(
    monkeypatch,
    *,
    rows,
    local_vocab=1024,
    hidden=64,
    weight=None,
    source=None,
    bounds=None,
    certified_rows=None,
    cert_sampled=True,
    seed=0,
):
    from hyperflare_recipes.components import vocabulary

    records = _install_certified_head_fakes(monkeypatch)
    if source is None:
        generator = torch.Generator().manual_seed(seed)
        source = torch.randn(rows, hidden, generator=generator).bfloat16()
    if weight is None:
        generator = torch.Generator().manual_seed(seed + 1)
        weight = torch.randn(local_vocab, hidden, generator=generator).bfloat16()
    if bounds is None:
        bounds = torch.zeros(local_vocab, dtype=torch.float32)
    local_output = torch.empty(rows, local_vocab, dtype=torch.float32)
    output = torch.empty(rows, local_vocab, dtype=torch.float32)
    head = vocabulary.PreparedCertifiedVocabularyHead(
        source,
        weight,
        weight,
        bounds,
        local_output,
        output,
        runtime=None,
        session=None,
        coordinator=None,
        name="head",
        gather=False,
        cert_sampled=cert_sampled,
    )
    return SimpleNamespace(
        head=head,
        source=source,
        weight=weight,
        bounds=bounds,
        dense=source.float() @ weight.float().T,
        records=records,
        local_output=local_output,
    )


# ---------------------------------------------------------------------------
# Item 4A: CF_MLP residual confidence gate + second_max summary
# ---------------------------------------------------------------------------


def _cfmlp_sidecar_path(tmp_path: Path) -> Path:
    if PICO_CFMLP is not None and PICO_CFMLP.is_file():
        return PICO_CFMLP
    gen = torch.Generator().manual_seed(20261220)
    words = torch.randn(1384, generator=gen, dtype=torch.float32) * 0.1
    words[15:30] = words[15:30].abs() + 0.5
    fallback = tmp_path / "cfmlp_synth.bin"
    fallback.write_bytes(words.numpy().astype("<f4").tobytes())
    return fallback


def test_wave3_cfmlp_bit_exact_parity_against_pico_reference_and_validation(monkeypatch, tmp_path):
    from hyperflare_recipes.components import split_draft as sd
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from hyperflare_recipes.components.vocabulary import cert_token_noise_cpu

    sidecar_path = _cfmlp_sidecar_path(tmp_path)
    assert sd.CF_MLP_DEPTH == 5 and sd.CF_MLP_INPUTS == 15 and sd.CF_MLP_HIDDEN == 64
    assert sd.CF_MLP_WORDS == 1384 and sd.CF_MLP_BYTES == 5536
    assert sd.DEFAULT_COUPLE_CF_A == 0.835 and sd.DEFAULT_COUPLE_CF_B == -0.044
    assert sd.DEFAULT_CF_TAIL_A == 1.0 and sd.DEFAULT_CF_TAIL_B == 0.0
    assert vs.SUMMARY_WORDS == 32 and vs.SUMMARY_SECOND_MAX_WORD == 6

    weights = sd.load_confidence_mlp_weights(sidecar_path)
    assert weights.dtype == torch.float32 and weights.is_contiguous() and weights.shape == (1384,)
    reference = _reference_load_bin(sidecar_path)
    generator = torch.Generator().manual_seed(20261220)
    max_error = 0.0
    for batch in (1, 4, 16):
        for depth in (5, 7):
            for extreme in (False, True):
                raw = torch.randn(batch, 15, generator=generator)
                if extreme:
                    raw = raw * 30.0
                first = raw[:, :5]
                if depth > 5:
                    first = torch.cat(
                        [first, torch.randn(batch, depth - 5, generator=generator) * 30.0], dim=1
                    )
                coupled = torch.tensor(
                    [(index % 2) == 0 for index in range(batch)], dtype=torch.bool
                )
                for use_coupled in (None, coupled, True):
                    cal, probs = sd.eval_cf_mlp_cpu(
                        first, raw[:, 5:10], raw[:, 10:15], weights,
                        tail_a=1.25, tail_b=-0.125, coupled=use_coupled,
                    )
                    reference_logits = torch.from_numpy(
                        _reference_eval_bin(reference, raw.numpy().astype(np.float32))
                    )
                    expected = reference_logits.clone()
                    if depth > 5:
                        expected = torch.cat(
                            [expected, 1.25 * first[:, 5:] - 0.125], dim=1
                        )
                    if use_coupled is not None:
                        mask = (
                            torch.ones(batch, dtype=torch.bool)
                            if use_coupled is True
                            else use_coupled
                        )
                        expected = torch.where(
                            mask[:, None],
                            sd.DEFAULT_COUPLE_CF_A * expected + sd.DEFAULT_COUPLE_CF_B,
                            expected,
                        )
                    error = float((cal - expected).abs().max().item())
                    max_error = max(max_error, error)
                    assert error <= 1e-6, (batch, depth, extreme, use_coupled, error)
                    assert bool(torch.isfinite(cal).all())
                    assert bool(torch.isfinite(probs).all())
                    assert float(probs.min().item()) >= 0.0
                    assert float(probs.max().item()) <= 1.0
    assert max_error <= 1e-6

    # Invalid sidecar rejection: exact byte size, finite values, strictly positive sd.
    original = sidecar_path.read_bytes()
    for bad_size in (5532, 5540):
        path = tmp_path / f"bad_size_{bad_size}.bin"
        path.write_bytes(original[:bad_size] if bad_size < len(original) else original + b"\x00")
        with pytest.raises(ValueError, match="bytes"):
            sd.load_confidence_mlp_weights(path)
    with pytest.raises(ValueError, match="exist"):
        sd.load_confidence_mlp_weights(tmp_path / "missing.bin")
    mutated = weights.clone()
    mutated[100] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        sd.validate_confidence_mlp_weights(mutated)
    mutated = weights.clone()
    mutated[70] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        sd.validate_confidence_mlp_weights(mutated)
    for bad_sd in (0.0, -1.0):
        mutated = weights.clone()
        mutated[15] = bad_sd
        with pytest.raises(ValueError, match="sd"):
            sd.validate_confidence_mlp_weights(mutated)
        path = tmp_path / f"bad_sd_{bad_sd}.bin"
        path.write_bytes(mutated.numpy().astype("<f4").tobytes())
        with pytest.raises(ValueError, match="sd"):
            sd.load_confidence_mlp_weights(path)
    with pytest.raises(ValueError, match="contiguous"):
        sd.validate_confidence_mlp_weights(torch.zeros(2768)[::2])
    with pytest.raises(ValueError, match="float32"):
        sd.validate_confidence_mlp_weights(weights.to(torch.float64))
    with pytest.raises(ValueError, match="shape"):
        sd.validate_confidence_mlp_weights(weights[:100])

    # Rank-ordered reduction determinism across TP4 with ties and an empty -inf rank.
    world, local, batch, steps = 4, 32, 4, 3
    rank_logits = [torch.randn(batch, steps, local, generator=generator) * 0.5 for _ in range(world)]
    rank_logits[0][0, 0, 0] = 5.0
    rank_logits[0][0, 0, 1] = 5.0  # tied maximum inside one rank
    rank_logits[0][1, 0, 0] = 5.0
    rank_logits[1][1, 0, 2] = 5.0  # tied maximum across ranks
    rank_logits[2][1, 0, 3] = 4.0
    rank_logits[3][1, 0, 4] = 4.25
    rank_logits[0][2, :, :] = -float("inf")
    rank_logits[1][2, :, :] = -float("inf")
    rank_logits[2][2, :, :] = -float("inf")
    rank_logits[3][2, :, :] = -float("inf")  # all-empty row
    gathered = vs.score_tiles_cf_summary_cpu(
        rank_logits,
        temperature=torch.tensor([0.0, 0.0, 0.0, 0.0]),
        summary_words=32,
        second_max_word=6,
    )
    assert gathered.shape == (steps, batch, world * 32)
    margin_a, logp_a = sd.reduce_cf_summary_cpu(
        gathered, world=world, summary_words=32, second_max_word=6
    )
    normalized = gathered.reshape(steps, batch, world, 32).permute(1, 0, 2, 3).contiguous()
    margin_b, logp_b = sd.reduce_cf_summary_cpu(
        normalized, world=world, summary_words=32, second_max_word=6
    )
    assert margin_a.shape == (batch, steps) and logp_a.shape == (batch, steps)
    assert torch.equal(margin_a, margin_b) and torch.equal(logp_a, logp_b)
    assert torch.isfinite(margin_a).all() and torch.isfinite(logp_a).all()
    assert int(torch.isnan(margin_a).sum().item()) == 0
    assert int(torch.isnan(logp_a).sum().item()) == 0
    # Row 0 step 0: tied maximum inside rank 0 => zero margin.
    assert float(margin_a[0, 0].item()) == 0.0
    # Row 1 step 0: tied maximum across ranks => zero margin.
    assert float(margin_a[1, 0].item()) == 0.0
    # Row 1 steps 1/2 are ordinary non-empty/empty ranks.
    assert float(margin_a[1, 1].item()) > 0.0
    # All-empty row yields guarded zero features.
    assert float(margin_a[2, 0].item()) == 0.0
    assert float(margin_a[2, 1].item()) == 0.0
    assert float(logp_a[2, 0].item()) == 0.0
    # Every rank observes bit-identical calibrated probabilities from the same summary.
    raw_logits = rank_logits[0][:, :, 0].contiguous()
    shuffled = torch.randn(batch, steps, generator=generator)
    _, p0 = sd.eval_cf_mlp_cpu(raw_logits, margin_a, logp_a, weights)
    _, p1 = sd.eval_cf_mlp_cpu(raw_logits, margin_a, logp_a, weights)
    assert torch.equal(p0, p1)

    # Full logits -> summary -> reduce -> eval end-to-end CPU parity.
    dense_ranks = [torch.randn(batch, local, generator=generator) for _ in range(world)]
    dense_summary = vs.score_tiles_cf_summary_cpu(
        dense_ranks, temperature=torch.full((batch,), 0.7)
    )
    dense_margin, dense_logp = sd.reduce_cf_summary_cpu(dense_summary, world=world)
    dense_logits = dense_ranks[0][:, :1]
    _, probs = sd.eval_cf_mlp_cpu(dense_logits, dense_margin, dense_logp, weights)
    assert bool(torch.isfinite(probs).all())
    assert bool(((probs >= 0.0) & (probs <= 1.0)).all())

    # PreparedDraftConfidence legacy path stays bit-identical; CF_MLP path matches CPU eval.
    import hyperflare_recipes.components.embedding as emb_mod
    import hyperflare_recipes.components.split_draft as split_mod

    class _FakeEmbed:
        def __init__(self, weight, tokens, out, **kwargs):
            self.weight = weight

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids):
            return self.weight[token_ids.long()]

    class _FakeLinear:
        def __init__(self, features, weight, logits, *, bias=None, **kwargs):
            self.weight = weight
            self.bias = bias

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            bias = None if self.bias is None else self.bias.float()
            return torch.nn.functional.linear(x.float(), self.weight.float(), bias)

    monkeypatch.setattr(emb_mod, "PreparedEmbedding", _FakeEmbed)
    monkeypatch.setattr(split_mod, "UnquantizedProjection", _FakeLinear)

    torch.manual_seed(33)
    b_round, width, hidden, rank_dim, vocab = 2, 4, 8, 4, 16
    depth = width - 1
    full_hidden = torch.randn((b_round, 7, hidden), dtype=torch.bfloat16)
    markov_emb = torch.randn((vocab, rank_dim), dtype=torch.bfloat16)
    confidence_weight = torch.randn((1, hidden + rank_dim), dtype=torch.bfloat16) * 0.1
    confidence_bias = torch.tensor([0.25], dtype=torch.float32)
    owner = SimpleNamespace(logit_offset=0, session=SimpleNamespace())
    source = SimpleNamespace(
        owner=owner,
        batch=b_round,
        width=width,
        draft=SimpleNamespace(head_hidden_shape=(b_round * 7, hidden), head_hidden_pre_sliced=False),
        markov=SimpleNamespace(embed=SimpleNamespace(weight=markov_emb)),
    )
    legacy = sd.PreparedDraftConfidence(
        source, confidence_weight, torch.empty((b_round, depth)),
        name="legacy", bias=confidence_bias,
    )
    calibrated = sd.PreparedDraftConfidence(
        source, confidence_weight, torch.empty((b_round, depth)),
        name="calibrated", bias=confidence_bias, confidence_mlp=weights, world=world,
    )
    active = torch.tensor([True, True])
    candidates = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=torch.int64)
    drafts = candidates[:, 1:]
    proposal = SimpleNamespace(
        active=active,
        candidates=candidates,
        drafts=drafts,
        features={"head_hidden": full_hidden},
    )
    expected_legacy = legacy(proposal)
    # Compute expected raw logits from reconstructed features.
    preceding = torch.cat((torch.where(active[:, None], candidates[:, :1], 0), drafts[:, : depth - 1]), dim=1)
    expected_features = torch.cat(
        (full_hidden[:, :depth], markov_emb[preceding]), dim=-1
    ).to(confidence_weight.dtype)
    expected_raw = torch.nn.functional.linear(
        expected_features.float(), confidence_weight.float(), confidence_bias.float()
    ).squeeze(-1)
    assert torch.equal(expected_legacy, expected_raw.sigmoid())
    assert torch.equal(
        legacy(SimpleNamespace(active=active, candidates=candidates, drafts=drafts,
                               features={"head_hidden": full_hidden})),
        expected_legacy,
    )

    cf_summaries = []
    for step in range(depth):
        step_ranks = [torch.randn(b_round, 32, generator=generator) for _ in range(world)]
        cf_summaries.append(vs.score_tiles_cf_summary_cpu(step_ranks, summary_words=32)[0])
    cf_summary = torch.stack(cf_summaries, dim=0).contiguous()
    cf_margin, cf_logp = sd.reduce_cf_summary_cpu(cf_summary, world=world)
    _, expected_probs = sd.eval_cf_mlp_cpu(expected_raw, cf_margin, cf_logp, weights)
    proposal_cf = SimpleNamespace(
        active=active,
        candidates=candidates,
        drafts=drafts,
        features={"head_hidden": full_hidden, "cf_summary": cf_summary},
    )
    got_probs = calibrated(proposal_cf)
    assert torch.allclose(got_probs, expected_probs, atol=1e-6, rtol=0.0)
    assert not torch.allclose(got_probs, expected_legacy)
    proposal_pre = SimpleNamespace(
        active=active,
        candidates=candidates,
        drafts=drafts,
        features={"head_hidden": full_hidden, "cf_margin": cf_margin, "cf_logp": cf_logp},
    )
    assert torch.allclose(calibrated(proposal_pre), expected_probs, atol=1e-6, rtol=0.0)
    _, expected_coupled = sd.eval_cf_mlp_cpu(
        expected_raw, cf_margin, cf_logp, weights, coupled=torch.tensor([True, False])
    )
    assert torch.allclose(
        calibrated(proposal_cf, coupled=torch.tensor([True, False])),
        expected_coupled,
        atol=1e-6,
        rtol=0.0,
    )
    # Fail-safe: no summary falls back to raw sigmoid.
    assert torch.equal(calibrated(proposal), expected_legacy)

    # annotate_deepseek41_weights marks the replicated confidence MLP sidecar.
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.deepseek41.weights import (
        DSparkWeights as RealDSparkWeights,
        annotate_deepseek41_weights,
        ModelWeights,
    )
    from ignition.preparation.rebuild_manifest import Replicated, lookup_partition

    shard = TensorParallelShard(0, 4)
    draft_weights = RealDSparkWeights(
        layers=(),
        main_projection=torch.ones(64, 64, dtype=torch.bfloat16),
        context_kv=None,
        main_norm=torch.ones(64),
        norm=torch.ones(64),
        markov_embedding=torch.ones(128, 16),
        markov_head=torch.ones(128, 64),
        confidence_head=torch.ones(1, 80),
        confidence_mlp=weights.clone(),
    )
    config = SimpleNamespace(
        text={
            "vocab_size": 128,
            "hidden_size": 64,
            "o_groups": 1,
            "o_lora_rank": 16,
            "moe_intermediate_size": 128,
            "n_routed_experts": 4,
            "rms_norm_eps": 1e-6,
        },
        quantization={"weight_block_size": [32, 32]},
    )
    model_weights = ModelWeights(
        config=config,
        shard=shard,
        embedding=torch.ones(128, 64),
        norm=torch.ones(64),
        head=torch.ones(128, 64),
        layers=(),
        draft=draft_weights,
        allocated_bytes=0,
    )
    annotate_deepseek41_weights(model_weights, lcm_shards=4)
    assert isinstance(lookup_partition(draft_weights.confidence_mlp), Replicated)
    assert isinstance(lookup_partition(draft_weights.confidence_head), Replicated)

    # AST checks: second_max tracking without widening SUMMARY_WORDS; static CFR reductions.
    source_text = Path(vs.__file__).read_text()
    tree = ast.parse(source_text)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    score = functions["_score_tiles"]
    kw_defaults = dict(
        zip(
            [arg.arg for arg in score.args.kwonlyargs],
            [None] * len(score.args.kwonlyargs),
        )
    )
    all_args = [arg.arg for arg in (*score.args.args, *score.args.kwonlyargs)]
    assert "HAS_SECOND_MAX" in all_args
    assert "HAS_SECOND_MAX" in ast.unparse(score)
    assert "_SECOND_MAX_WORD" in ast.unparse(score) or any(
        isinstance(node, ast.Name) and node.id == "_SECOND_MAX_WORD"
        for node in ast.walk(score)
    )
    assert vs.SUMMARY_WORDS == 32 and vs.SUMMARY_SECOND_MAX_WORD == 6
    split_tree = ast.parse(Path(sd.__file__).read_text())
    split_functions = {
        node.name: node for node in split_tree.body if isinstance(node, ast.FunctionDef)
    }
    cf_kernel = split_functions["cf_mlp_kernel"]
    static_ranges = []
    for node in ast.walk(cf_kernel):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "tl"
            and node.func.attr == "static_range"
            and node.args
        ):
            arg = node.args[0]
            if isinstance(arg, ast.Name):
                static_ranges.append(arg.id)
            elif isinstance(arg, ast.Constant):
                static_ranges.append(arg.value)
    assert 15 in static_ranges and 64 in static_ranges
    assert "WORLD" in static_ranges or any(
        isinstance(node, ast.Name) and node.id == "WORLD"
        for node in ast.walk(cf_kernel)
    )
    del kw_defaults


def test_wave3_coupled_gumbel_chi2_exactness_50k_draws():
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.vocabulary import cert_token_noise_cpu

    draws, width, vocab = 50000, 5, 16
    generator = torch.Generator().manual_seed(42007)
    shared_target = torch.randn(1, 1, vocab, generator=generator) * 0.18
    target_base = shared_target.expand(1, width, vocab).clone()
    draft_base = (target_base[:, 0, :] + 0.75 * torch.randn(1, vocab, generator=generator) * 0.18)
    seeds = torch.arange(draws, dtype=torch.int64)
    consumed = torch.zeros(draws, dtype=torch.int64)
    token_ids = torch.arange(vocab, dtype=torch.int64)
    positions = torch.arange(width, dtype=torch.int64)
    target_noise = cert_token_noise_cpu(
        seeds[:, None, None], positions[None, :, None], token_ids[None, None, :]
    )
    assert target_noise.shape == (draws, width, vocab)
    # The shared noise coordinate means draft step noise at position k equals target noise at k.
    target_full = target_base.expand(draws, width, vocab).contiguous()
    draft_full = draft_base.expand(draws, vocab).contiguous()
    target_logits = [target_full]
    pair_ps = []
    coupled_match = None
    uncoupled_match = None
    for temperature in (0.3, 0.7, 1.0):
        temp_t = torch.full((draws,), temperature, dtype=torch.float32)
        for couple_td in (0.5, 0.8, 1.0, 2.0):
            draft_columns = []
            for step in range(width - 1):
                def noise_for_step(_seeds, _positions, _tokens, _step=step):
                    return target_noise[:, _step, :]
                draft_columns.append(
                    vs.coupled_gumbel_draft_step_cpu(
                        [draft_full],
                        seeds=seeds,
                        consumed_tokens=consumed,
                        step=step,
                        temperature=temp_t,
                        couple_td=couple_td,
                        noise_fn=noise_for_step,
                    )
                )
            drafts = torch.stack(draft_columns, dim=1)
            result = vs.coupled_gumbel_verify_cpu(
                target_logits,
                drafts,
                seeds=seeds,
                consumed_tokens=consumed,
                temperature=temp_t,
                noise_fn=lambda _s, _p, _t: target_noise,
            )
            probs = torch.softmax(target_base[0, 0].to(torch.float64) / temperature, dim=-1)
            first_counts = torch.bincount(result["token_ids"][:, 0], minlength=vocab)
            _, p_first = _chi_square_p(first_counts, probs)
            emitted = result["token_ids"][result["token_ids"] >= 0]
            emitted_counts = torch.bincount(emitted, minlength=vocab)
            _, p_emitted = _chi_square_p(emitted_counts, probs)
            assert p_first > 0.05, (temperature, couple_td, p_first)
            assert p_emitted > 0.05, (temperature, couple_td, p_emitted)
            assert int(result["accepted_drafts"].min().item()) >= 0
            assert int(result["proposed_count"].min().item()) >= 1
            assert bool((result["rng_increment"] == 0).all())
            assert float(result["survival"].min().item()) >= -1.0
            assert float(result["survival"].max().item()) <= 1.0
            pair_ps.append((temperature, couple_td, p_first, p_emitted))
            if temperature == 0.7 and couple_td == 0.8:
                coupled_match = float(
                    (drafts[:, 0] == result["token_ids"][:, 0]).to(torch.float32).mean().item()
                )
                # Independent (uncoupled) draft noise with the same marginal proposal distribution.
                alt_seed = seeds ^ 0x5A5A5A5A5A5A5A5A
                alt_noise = cert_token_noise_cpu(
                    alt_seed[:, None], torch.zeros((draws, 1), dtype=torch.int64), token_ids[None, :]
                )
                independent_drafts = vs.coupled_gumbel_draft_step_cpu(
                    [draft_full],
                    seeds=alt_seed,
                    consumed_tokens=consumed,
                    step=0,
                    temperature=temp_t,
                    couple_td=0.8,
                    noise_fn=lambda _s, _p, _t: alt_noise,
                )
                uncoupled_match = float(
                    (independent_drafts == result["token_ids"][:, 0]).to(torch.float32).mean().item()
                )
    assert len(pair_ps) == 12
    assert coupled_match is not None and uncoupled_match is not None
    assert coupled_match > uncoupled_match + 0.005, (coupled_match, uncoupled_match)

    # Acceptance rate on strongly correlated mismatched draft/target logits.
    accept_gen = torch.Generator().manual_seed(7711)
    accept_target = torch.randn(1, 1, vocab, generator=accept_gen) * 1.8
    accept_draft = accept_target[:, 0, :] + 0.6 * torch.randn(1, vocab, generator=accept_gen)
    accept_seeds = torch.arange(50000, dtype=torch.int64)
    accept_consumed = torch.zeros(50000, dtype=torch.int64)
    accept_temp = torch.full((50000,), 0.7)
    accept_noise = cert_token_noise_cpu(
        accept_seeds[:, None, None],
        torch.zeros((1, 1, 1), dtype=torch.int64),
        token_ids[None, None, :],
    )
    accept_logits = accept_target.expand(50000, 1, vocab).contiguous()
    accept_result = vs.coupled_gumbel_verify_cpu(
        [accept_logits],
        torch.zeros(50000, 0, dtype=torch.int64),
        seeds=accept_seeds,
        consumed_tokens=accept_consumed,
        temperature=accept_temp,
        noise_fn=lambda _s, _p, _t: accept_noise,
    )
    accept_draft_full = accept_draft.expand(50000, vocab).contiguous()
    coupled_accept_draft = vs.coupled_gumbel_draft_step_cpu(
        [accept_draft_full],
        seeds=accept_seeds,
        consumed_tokens=accept_consumed,
        step=0,
        temperature=accept_temp,
        couple_td=0.8,
        noise_fn=lambda _s, _p, _t: accept_noise[:, 0, :],
    )
    alt_accept_seeds = accept_seeds ^ 0x5A5A5A5A5A5A5A5A
    alt_accept_noise = cert_token_noise_cpu(
        alt_accept_seeds[:, None], torch.zeros((50000, 1), dtype=torch.int64), token_ids[None, :]
    )
    uncoupled_accept_draft = vs.coupled_gumbel_draft_step_cpu(
        [accept_draft_full],
        seeds=alt_accept_seeds,
        consumed_tokens=accept_consumed,
        step=0,
        temperature=accept_temp,
        couple_td=0.8,
        noise_fn=lambda _s, _p, _t: alt_accept_noise,
    )
    winners = accept_result["token_ids"][:, 0]
    coupled_rate = float((coupled_accept_draft == winners).to(torch.float32).mean().item())
    uncoupled_rate = float((uncoupled_accept_draft == winners).to(torch.float32).mean().item())
    assert coupled_rate > uncoupled_rate + 0.02, (coupled_rate, uncoupled_rate)


def test_wave3_coupled_gumbel_noise_parity_and_cert2_unlock(monkeypatch, tmp_path):
    from hyperflare_recipes.components import parallel_draft as pd
    from hyperflare_recipes.components import vocabulary, vocabulary_sampling as vs
    from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN
    from hyperflare_recipes.components.vocabulary import CertifiedSamplingContext
    from hyperflare_recipes.recipes.deepseek41 import bootstrap, decoder as decoder_module
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, DeepSeek41Parameters
    from ignition.components.sampling import DeviceRequestState, RequestAdmission
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams

    monkeypatch.setattr(pd, "save_hidden", lambda *a, **k: None)
    monkeypatch.setattr(seams, "loaded_if_ready", lambda device: None)

    # Bit-exact Philox noise parity across 65,536 (seed, pos, token) triples.
    raw_seed_ints = [
        0,
        1,
        0x7FFFFFFFFFFFFFFF,
        0x8000000000000003,
        0xFFFFFFFFFFFFFFFF,
        0x123456789ABCDEF0,
        0x0000000100000000,
        0xFEDCBA9876543210,
    ]
    raw_u64 = torch.tensor(
        [raw_seed_ints[i % len(raw_seed_ints)] for i in range(65536)], dtype=torch.uint64
    )
    seed_bits = raw_u64.contiguous().view(torch.int64)
    target_seeds = seed_bits ^ TARGET_RNG_DOMAIN
    consumed = torch.arange(65536, dtype=torch.int64) % 37
    steps = torch.arange(65536, dtype=torch.int64) % 5
    positions = consumed + steps
    tokens = torch.arange(65536, dtype=torch.int64) % 129280
    noise_cert = vocabulary.cert_token_noise_cpu(target_seeds, positions, tokens)
    noise_independent = _independent_gumbel_noise(target_seeds, positions, tokens)
    assert torch.equal(noise_cert, noise_independent)
    assert torch.isfinite(noise_cert).all()
    assert int((target_seeds[3] == (seed_bits[3] ^ TARGET_RNG_DOMAIN)).item()) == 1

    # CPU direct draft/target/verify share the exact same noise coordinates and formula.
    batch, width_cpu, local_cpu = 3, 4, 8
    logits_draft = torch.randn(batch, local_cpu)
    logits_target = torch.randn(batch, width_cpu, local_cpu)
    seeds_cpu = raw_u64[:batch].contiguous().view(torch.int64) ^ TARGET_RNG_DOMAIN
    consumed_cpu = torch.tensor([11, 23, 5], dtype=torch.int64)
    temp_cpu = torch.full((batch,), 0.7)
    draft_choice = vs.coupled_gumbel_draft_step_cpu(
        [logits_draft],
        seeds=seeds_cpu,
        consumed_tokens=consumed_cpu,
        step=0,
        temperature=temp_cpu,
        couple_td=0.8,
        noise_fn=_independent_gumbel_noise,
    )
    ids = torch.arange(local_cpu)
    inv_td = torch.ones(batch) / (temp_cpu * 0.8)
    dense_draft = logits_draft * inv_td[:, None] + _independent_gumbel_noise(
        seeds_cpu[:, None], (consumed_cpu + 0)[:, None], ids[None, :]
    )
    assert torch.equal(draft_choice, dense_draft.argmax(dim=1))
    drafts_cpu = torch.stack(
        [
            vs.coupled_gumbel_draft_step_cpu(
                [logits_draft],
                seeds=seeds_cpu,
                consumed_tokens=consumed_cpu,
                step=step,
                temperature=temp_cpu,
                couple_td=0.8,
                noise_fn=_independent_gumbel_noise,
            )
            for step in range(width_cpu - 1)
        ],
        dim=1,
    )
    verified = vs.coupled_gumbel_verify_cpu(
        [logits_target],
        drafts_cpu,
        seeds=seeds_cpu,
        consumed_tokens=consumed_cpu,
        temperature=temp_cpu,
        noise_fn=_independent_gumbel_noise,
    )
    pos_grid = consumed_cpu[:, None] + torch.arange(width_cpu)[None, :]
    dense_target = logits_target * (1.0 / temp_cpu)[:, None, None] + _independent_gumbel_noise(
        seeds_cpu[:, None, None], pos_grid[:, :, None], ids[None, None, :]
    )
    dense_winners = dense_target.argmax(dim=-1)
    assert torch.equal(verified["target_winners"], dense_winners)
    for row in range(batch):
        accepted = 0
        for step in range(width_cpu - 1):
            if int(drafts_cpu[row, step].item()) == int(dense_winners[row, step].item()):
                accepted += 1
            else:
                break
        assert int(verified["accepted_drafts"][row].item()) == accepted
        assert int(verified["proposed_count"][row].item()) == accepted + 1
        expected_tokens = [
            int(dense_winners[row, j].item()) if j <= accepted else -1
            for j in range(width_cpu)
        ]
        assert verified["token_ids"][row].tolist() == expected_tokens

    # Full PreparedParallelDraftRound.verify + PreparedCertifiedVocabularyHead CERT=2 integration.
    local_vocab, hidden = 1024, 64
    torch.manual_seed(909)
    weight = torch.randn(local_vocab, hidden).bfloat16()
    batch_size, width, capacity = 1, 4, 4
    source_rows = batch_size * width
    source = torch.randn(source_rows, hidden).bfloat16()
    stack = _build_certified_head(
        monkeypatch, rows=source_rows, local_vocab=local_vocab, hidden=hidden,
        weight=weight, source=source, cert_sampled=True,
    )
    head = stack.head
    assert head.cert_sampled is True and head.cert_mode == 2
    state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=local_vocab, capacity=capacity)
    state.admit(
        0,
        RequestAdmission(
            generation=7,
            seed=0x8000000000000003,
            max_new_tokens=8,
            temperature=0.7,
            top_k=-1,
            top_p=1.0,
            min_p=0.0,
        ),
        [0],
    )
    state.generation.fill_(7)
    state.status.fill_(1)
    for row in range(capacity):
        state.parameters[row].copy_(
            torch.tensor([0.7, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        )
    state.consumed_tokens[0] = 23
    slots = torch.tensor([0], dtype=torch.int32)
    generations = torch.full((batch_size,), 7, dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    inputs = SimpleNamespace(
        row_slot_ids=slots,
        row_generations=generations,
        live_rows=live_rows,
        query_lengths=torch.full((batch_size,), width, dtype=torch.int32),
        page_tables=torch.zeros((capacity, 2), dtype=torch.int32),
        request_state_rows=torch.ones((capacity, 8), dtype=torch.int64),
        token_ids=torch.zeros(batch_size * width, dtype=torch.int64),
    )
    owner = SimpleNamespace(
        inputs=inputs,
        requests=state,
        sequence=torch.zeros(1, dtype=torch.int64),
        pool=SimpleNamespace(last_hidden=torch.zeros((batch_size * width, hidden), dtype=torch.bfloat16)),
        completion=None,
        weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": hidden})),
        scratch=SimpleNamespace(),
        vocabulary_parallel_sampling=True,
    )

    # Expected direct Gumbel winners from the dense certified-head logits.
    raw_seed_int = 0x8000000000000003
    expected_seed = raw_seed_int ^ TARGET_RNG_DOMAIN
    if expected_seed >= 1 << 63:
        expected_seed -= 1 << 64
    positions_ctx = torch.tensor([23, 24, 25, 26], dtype=torch.int64)
    noise = _independent_gumbel_noise(
        torch.full((batch_size * width,), expected_seed, dtype=torch.int64)[:, None],
        positions_ctx[:, None],
        torch.arange(local_vocab, dtype=torch.int64)[None, :],
    )
    dense_scores = stack.dense / 0.7 + noise
    expected_winners = dense_scores.argmax(dim=1).tolist()

    captured = {}

    class _Decoder:
        use_certified_head = True
        accepts_draft_ctx = False
        accepts_draft_surv = False
        supports_early_embed_prefetch = False
        commits_hidden = False
        returns_context_angles = False

        def __init__(self):
            self.compact_head = False
            self.head = head

        def __call__(self, metadata, cert_context=None, **kwargs):
            captured["cert_context"] = cert_context
            result = head(source, cert_context=cert_context)
            captured["head_output"] = result.clone()
            return source, result.view(batch_size, width, local_vocab), None, ()

        def commit(self, counts, records, metadata):
            pass

    proposal_drafts = torch.tensor(
        [[expected_winners[0], expected_winners[1], (expected_winners[2] + 7) % local_vocab]],
        dtype=torch.int64,
    )
    proposal = SimpleNamespace(
        before=torch.zeros(batch_size, dtype=torch.int64),
        active=torch.ones(batch_size, dtype=torch.bool),
        candidates=torch.zeros((batch_size, width), dtype=torch.int64),
        drafts=proposal_drafts,
        valid=torch.ones((batch_size, width - 1), dtype=torch.bool),
        rotary_offsets=None,
        features=None,
        confidence=None,
        early_embed_prefetched=False,
        tile_masses=torch.zeros((batch_size, width, (local_vocab + 255) // 256), dtype=torch.float32),
        norm_stats=None,
    )

    class _Target:
        grammar_delivery = None
        has_raw_lse = False

        def run(self, logits, drafts, **kwargs):
            return (
                torch.zeros((batch_size, width, local_vocab)),
                torch.ones((batch_size, width), dtype=torch.bool),
                None,
            )

    class _Verify:
        grammar_delivery = None
        layout = {}

        def __init__(self):
            self.rng = SimpleNamespace(
                generation=torch.full((capacity,), 7, dtype=torch.int64),
                target_offset=torch.full((capacity,), 13, dtype=torch.int64),
            )

        def run(self, *args, **kwargs):
            return SimpleNamespace(valid=torch.ones(batch_size, dtype=torch.bool))

    commit_seen = {}

    class _Commit:
        logprobs = None

        def __call__(self, logits, *, acceptance, inputs, **kwargs):
            for name in (
                "token_ids",
                "proposed_count",
                "accepted_drafts",
                "offered_drafts",
                "valid",
                "rng_increment",
                "survival",
            ):
                commit_seen[name] = getattr(acceptance, name).clone()
            return SimpleNamespace(emitted_count=torch.ones(batch_size, dtype=torch.int64))

    operation = pd.PreparedParallelDraftRound.__new__(pd.PreparedParallelDraftRound)
    operation.owner = owner
    operation.batch = batch_size
    operation.width = width
    operation.vocabulary_parallel = True
    operation.operations = (_Target(), None, _Verify(), _Commit())
    operation.decoder = _Decoder()
    operation.context = None
    operation.use_compact_target_logits = False
    operation.sparse_verification = False
    operation.point_mass_proposal = False
    operation.deferred_vocab_norm = False
    operation.overlap_context = False
    operation.overlap_context_main = False
    operation.target_token_capacity = batch_size * width
    operation.fuse_decode_prologue = False
    operation.draft = None
    operation.target_mass_shape = (batch_size, width, (local_vocab + 255) // 256)
    operation.draft_mass_shape = (batch_size, width - 1, (local_vocab + 255) // 256)
    operation.name = "round"
    operation.coupled_gumbel = True
    operation.couple_td = 0.8

    operation.verify(probabilities=None, proposal=proposal)
    ctx = captured["cert_context"]
    assert isinstance(ctx, CertifiedSamplingContext)
    assert ctx.eligible.tolist() == [1, 1, 1, 1]
    assert ctx.use_gumbel.tolist() == [1, 1, 1, 1]
    assert ctx.force_all.tolist() == [0]
    assert ctx.positions.tolist() == [23, 24, 25, 26]
    assert ctx.active.tolist() == [1, 1, 1, 1]
    assert int(head.force_all_buf.item()) == 0
    active_tiles = int(head.cta_mask.sum().item())
    assert 0 < active_tiles < head.mask_tiles
    assert stack.records["gemv_tiles"][-1] == (active_tiles, head.mask_tiles)
    head_output = captured["head_output"]
    for row in range(width):
        assert int(head_output[row].argmax().item()) == expected_winners[row]
        assert bool(head.cta_mask[expected_winners[row] // 16].item())
    assert commit_seen["accepted_drafts"].tolist() == [2]
    assert commit_seen["proposed_count"].tolist() == [3]
    assert commit_seen["offered_drafts"].tolist() == [3]
    assert commit_seen["token_ids"].tolist() == [
        [expected_winners[0], expected_winners[1], expected_winners[2], -1]
    ]
    assert commit_seen["survival"].tolist() == [[1.0, 1.0, 0.0]]
    assert commit_seen["rng_increment"].tolist() == [0]
    assert bool(commit_seen["valid"].all())

    # Fail-closed fallback on every ineligible sampling condition.
    def make_state(**updates):
        st = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=local_vocab, capacity=capacity)
        st.admit(
            0,
            RequestAdmission(
                generation=7, seed=0x8000000000000003, max_new_tokens=8,
                temperature=0.7, top_k=-1, top_p=1.0, min_p=0.0,
            ),
            [0],
        )
        st.generation.fill_(7)
        st.status.fill_(1)
        for row in range(capacity):
            st.parameters[row].copy_(torch.tensor([0.7, 1.0, 0.0, 1.0, 0.0, 0.0]))
        st.consumed_tokens[0] = 23
        for key, value in updates.items():
            if key == "top_p":
                st.parameters[:, 1] = value
            elif key == "top_k":
                st.top_k.fill_(value)
            elif key == "min_p":
                st.parameters[:, 2] = value
            elif key == "repeat":
                st.parameters[:, 3] = value
            elif key == "presence":
                st.parameters[:, 4] = value
            elif key == "frequency":
                st.parameters[:, 5] = value
            elif key == "grammar":
                st.grammar_enabled.fill_(value)
        return st

    ineligible_cases = (
        {"top_p": 0.9},
        {"top_k": 50},
        {"min_p": 0.05},
        {"repeat": 1.1},
        {"presence": -0.0},
        {"frequency": 1e-5},
        {"grammar": 1},
    )
    for case in ineligible_cases:
        st = make_state(**case)
        ctx_bad = vocabulary.build_cert_context_from_requests(
            st, slots, generations, live_rows, width, batch_size,
            width=width, consumer="vocabulary_parallel",
            allow_gumbel=True, allow_multiwidth_gumbel=True, use_consumed_tokens_pos=True,
        )
        assert ctx_bad.eligible.tolist() == [0, 0, 0, 0], case
        assert ctx_bad.force_all.tolist() == [1], case
        eligible_cpu = vs.coupled_gumbel_row_eligible_cpu(st, slots, width=width)
        assert eligible_cpu.shape == (1, width) and not bool(eligible_cpu.any()), case
        head.local_output.fill_(float("nan"))
        out = head(stack.source, cert_context=ctx_bad)
        assert int(head.force_all_buf.item()) == 1
        assert int(head.cta_mask.sum().item()) == head.mask_tiles
        assert torch.equal(out, stack.dense)
    st_logprobs = make_state()
    ctx_lp = vocabulary.build_cert_context_from_requests(
        st_logprobs, slots, generations, live_rows, width, batch_size,
        width=width, consumer="vocabulary_parallel",
        logprobs_requested=torch.ones(capacity, dtype=torch.int32),
        allow_gumbel=True, allow_multiwidth_gumbel=True, use_consumed_tokens_pos=True,
    )
    assert ctx_lp.eligible.tolist() == [0, 0, 0, 0]
    assert ctx_lp.force_all.tolist() == [1]
    assert not bool(
        vs.coupled_gumbel_row_eligible_cpu(
            st_logprobs, slots, logprobs_requested=torch.ones(capacity, dtype=torch.int32), width=width
        ).any()
    )

    # Recipe parameter validation on both SM89 TP8 and SM121 TP4, plus decoder wiring.
    assert DeepSeek41Parameters().coupled_gumbel_speculation is False
    assert DeepSeek41Parameters().confidence_mlp_path is None
    assert DeepSeek41Parameters().coupled_gumbel_draft_temperature == 0.8
    decoder_tree = ast.parse(Path(decoder_module.__file__).read_text())
    head_calls = [
        node
        for node in ast.walk(decoder_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "PreparedCertifiedVocabularyHead"
    ]
    assert len(head_calls) == 1
    cert_arg = next(kw for kw in head_calls[0].keywords if kw.arg == "cert_sampled")
    assert ast.unparse(cert_arg.value) == "bool(self.coupled_gumbel_speculation)"
    sidecar_path = _cfmlp_sidecar_path(tmp_path)
    sidecar = str(sidecar_path)
    import hashlib

    expected_digest = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
    for capability, count in (((8, 9), 8), ((12, 1), 4)):
        context = ParameterContext(
            gpus=_sm12_gpus(capability, count),
            world_size=count,
            checkpoint=RECIPE.checkpoints[0],
        )
        base = replace(
            RECIPE.parameters,
            mla_compute_mode="auto",
            vocabulary_parallel_sampling=True,
        )
        params = replace(
            base,
            coupled_gumbel_speculation=True,
            coupled_gumbel_draft_temperature=0.8,
            confidence_mlp_path=sidecar,
        )
        params.validate(context)
        manifest = {
            key: (scope, value)
            for key, scope, value in params.manifest_parameters(context)
        }
        from ignition.parameters import ParameterScope

        assert manifest["deepseek41.confidence_mlp_sha256"] == (
            ParameterScope.TARGET_WEIGHT,
            expected_digest,
        )
        with pytest.raises(UsageError, match="coupled-gumbel"):
            replace(base, coupled_gumbel_draft_temperature=0.0).validate(context)
        with pytest.raises(UsageError, match="coupled-gumbel"):
            replace(base, coupled_gumbel_draft_temperature=float("nan")).validate(context)
        with pytest.raises(UsageError, match="confidence-mlp-path"):
            replace(base, confidence_mlp_path="/nonexistent/cf.bin").validate(context)
        with pytest.raises(UsageError, match="coupled-gumbel"):
            replace(
                RECIPE.parameters, mla_compute_mode="auto", coupled_gumbel_speculation=True
            ).validate(context)
        with pytest.raises(TypeError):
            DeepSeek41Parameters(coupled_gumbel_speculation=1)
        boot = bootstrap.PreparationConfig(
            parameters=params,
            devices=tuple(range(count)),
            preparation_capabilities=(capability,),
        )
        assert boot.confidence_mlp_path == sidecar
        assert boot.coupled_gumbel_speculation is True
        assert boot.coupled_gumbel_draft_temperature == 0.8
        with pytest.raises(ValueError, match="confidence-mlp-path"):
            bootstrap.PreparationConfig(
                parameters=replace(base, confidence_mlp_path="/nonexistent/cf.bin"),
                devices=tuple(range(count)),
                preparation_capabilities=(capability,),
            )
    sm103_context = ParameterContext(
        gpus=_sm12_gpus((10, 3), 4),
        world_size=4,
        checkpoint=RECIPE.checkpoints[0],
    )
    with pytest.raises(UsageError, match="SM103"):
        replace(
            RECIPE.parameters,
            mla_compute_mode="auto",
            vocabulary_parallel_sampling=True,
            coupled_gumbel_speculation=True,
        ).validate(sm103_context)
    with pytest.raises(ValueError, match="SM103"):
        bootstrap.PreparationConfig(
            parameters=replace(
                RECIPE.parameters,
                mla_compute_mode="auto",
                vocabulary_parallel_sampling=True,
                coupled_gumbel_speculation=True,
            ),
            devices=(0,),
            sm103=SimpleNamespace(),
            preparation_capabilities=((10, 3),),
        )


def _pb_copy_state(capacity=4, vocab=128):
    from ignition.components.sampling import DeviceRequestState, RUNNING

    state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=capacity)
    state.status[:] = RUNNING
    state.generation[:] = 5
    state.consumed_tokens[:] = 10
    state.pending_token[:] = 7
    state.parameters[:] = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    state.top_k[:] = 0
    state.grammar_enabled[:] = 0
    return state


def _pb_set_params(state, row, *, temp=0.0, top_p=1.0, min_p=0.0, repeat=1.0,
                   presence_bits=0, frequency_bits=0, top_k=0):
    tail = torch.tensor([presence_bits, frequency_bits], dtype=torch.int32).view(torch.float32)
    state.parameters[row].copy_(
        torch.cat(
            (
                torch.tensor([temp, top_p, min_p, repeat], dtype=torch.float32),
                tail,
            )
        )
    )
    state.top_k[row] = top_k


def _pb_make_packed_source(lengths, starts, *, blocks=4, steering=True, vocab=None,
                           state_rows=None, capacity=None):
    from hyperflare_recipes.components.paged_batch import Metadata

    batch = len(lengths)
    total = sum(lengths)
    if capacity is None:
        capacity = max(total, batch * 128 + 64)
    if vocab is not None and vocab < 2:
        raise ValueError("packed source vocab must be at least two")
    width = max(max(lengths, default=1), 1)
    meta = Metadata.allocate(
        capacity, batch, blocks, torch.device("cpu"), max_query_tokens=width, steering=steering
    )
    if batch == 1:
        # Metadata.allocate aliases the one-row page table; keep the token table writable.
        meta = replace(meta, token_page_table=meta.token_page_table.clone())
    meta.starts.copy_(torch.tensor(starts, dtype=torch.int64))
    meta.lengths.copy_(torch.tensor(lengths, dtype=torch.int32))
    ends = [sum(lengths[: i + 1]) for i in range(batch)]
    meta.query_start_loc.zero_()
    meta.query_start_loc[1:].copy_(torch.tensor(ends, dtype=torch.int32))
    meta.state_rows.copy_(
        torch.tensor(
            [i + 2 for i in range(batch)] if state_rows is None else state_rows,
            dtype=torch.int64,
        )
    )
    meta.live_counts.copy_(
        torch.tensor([total, sum(1 for length in lengths if length > 0)], dtype=torch.int32)
    )
    pages = torch.arange(1, 1 + batch * blocks, dtype=torch.int32).view(batch, blocks)
    meta.page_table.copy_(pages)
    meta.token_page_table.zero_()
    meta.positions.fill_(-1)
    meta.token_ids.zero_()
    meta.requests.zero_()
    meta.sample_indices.zero_()
    row_start = 0
    for index, (length, start) in enumerate(zip(lengths, starts)):
        sl = slice(row_start, row_start + length)
        meta.positions[sl] = torch.arange(start, start + length, dtype=torch.int64)
        if vocab is None:
            meta.token_ids[sl] = torch.arange(
                1000 + index * 1000, 1000 + index * 1000 + length, dtype=torch.int64
            )
        else:
            offsets = torch.arange(length, dtype=torch.int64)
            meta.token_ids[sl] = (
                (index * 17 + offsets * 7 + 1) % (vocab - 1)
            ) + 1
        meta.requests[sl] = index
        if length:
            meta.token_page_table[sl] = pages[index].expand(length, -1)
        meta.sample_indices[index] = row_start + max(0, length - 1)
        if steering and length:
            meta.steering_scale[sl, 0] = (
                torch.arange(length, dtype=torch.float32) * 0.001 + 0.1 * (index + 1)
            )
        row_start += length
    return meta


def _pb_make_solo_source(packed, lengths, starts, index, *, blocks=4, steering=True):
    from hyperflare_recipes.components.paged_batch import Metadata

    length = lengths[index]
    start = starts[index]
    capacity = max(256, length)
    meta = Metadata.allocate(
        capacity, 1, blocks, torch.device("cpu"),
        max_query_tokens=max(length, 1), steering=steering,
    )
    meta.starts[0] = start
    meta.lengths[0] = length
    meta.query_start_loc.zero_()
    meta.query_start_loc[1] = length
    meta.state_rows[0] = packed.state_rows[index]
    meta.live_counts.copy_(torch.tensor([length, 1 if length > 0 else 0], dtype=torch.int32))
    meta.page_table.copy_(packed.page_table[index:index + 1])
    meta.positions.fill_(-1)
    meta.token_ids.zero_()
    meta.requests.zero_()
    meta.sample_indices.zero_()
    row_start = sum(lengths[:index])
    sl = slice(row_start, row_start + length)
    if length:
        meta.positions[:length] = packed.positions[sl]
        meta.token_ids[:length] = packed.token_ids[sl]
        if steering:
            meta.steering_scale[:length] = packed.steering_scale[sl]
    meta.sample_indices[0] = max(0, length - 1)
    return meta


def test_wave3_copy_drafting_staleness_mask_contract_and_greedy_parity(monkeypatch):
    from google.protobuf.json_format import ParseDict
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from ignition.preparation import contract as c
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.components import packed_speculation, parallel_draft
    from hyperflare_recipes.components.copy_draft import (
        COPY_INPUT_NAMES,
        DEFAULT_COPY_DRAFT_WIDTHS,
        CopyDraftInputs,
        apply_copy_override_to_proposal,
        bind_copy_contract,
        compute_copy_override,
        copy_offered_mask_from_count,
    )
    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from hyperflare_recipes.components.vocabulary_sampling import (
        coupled_gumbel_verify_cpu,
        copy_verify_greedy_cpu,
    )
    from hyperflare_recipes.recipes.deepseek41 import bootstrap, contract, decoder
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        _prepare_speculation_catalog,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, DeepSeek41Parameters

    # 1. CopyDraftInputs allocation shapes, dtypes, initial padding, and buffers.
    allocated = CopyDraftInputs.allocate(4, 63, torch.device("cpu"))
    assert allocated.copy_token_ids.shape == (4, 63)
    assert allocated.copy_token_ids.dtype == torch.int64
    assert allocated.copy_token_ids.eq(-1).all()
    assert allocated.copy_token_count.shape == (4,)
    assert allocated.copy_token_count.dtype == torch.int32
    assert allocated.copy_token_count.eq(0).all()
    assert allocated.copy_consumed_tokens.shape == (4,)
    assert allocated.copy_consumed_tokens.dtype == torch.int64
    assert allocated.copy_consumed_tokens.eq(-1).all()
    assert allocated.copy_generation.shape == (4,)
    assert allocated.copy_generation.dtype == torch.int64
    assert allocated.copy_generation.eq(0).all()
    assert tuple(allocated.buffers()) == COPY_INPUT_NAMES
    assert all(allocated.buffers()[name] is getattr(allocated, name) for name in COPY_INPUT_NAMES)
    assert DEFAULT_COPY_DRAFT_WIDTHS == (16, 32, 64)
    with pytest.raises(ValueError):
        CopyDraftInputs.allocate(0, 63, torch.device("cpu"))
    with pytest.raises(ValueError):
        CopyDraftInputs.allocate(4, 0, torch.device("cpu"))

    # 2. bind_copy_contract attaches all four submission-row copy bindings.
    inputs = {
        "speculative": c.text_inputs("speculative"),
        "mixed": c.text_inputs("mixed"),
        "decode": c.text_inputs("decode"),
    }
    bind_copy_contract(inputs, enabled=False)
    assert all(name not in inputs["speculative"] for name in COPY_INPUT_NAMES)
    bind_copy_contract(inputs, enabled=True)
    expected_bindings = {
        "copy_token_ids": (p.COPY_TOKEN_IDS, -1),
        "copy_token_count": (p.COPY_TOKEN_COUNT, 0),
        "copy_consumed_tokens": (p.COPY_CONSUMED_TOKENS, -1),
        "copy_generation": (p.COPY_GENERATION, 0),
    }
    for kind in ("speculative", "mixed"):
        for name, (source, padding) in expected_bindings.items():
            binding_value = inputs[kind][name]
            assert binding_value["source"] == source
            assert binding_value["indexing"] == p.SUBMISSION_ROW
            assert binding_value["padding"] == padding
    assert all(name not in inputs["decode"] for name in COPY_INPUT_NAMES)
    with pytest.raises(TypeError):
        bind_copy_contract(inputs, enabled=1)

    # 3. Overflow-safe low-bit mask, including 63 bits (no signed shift overflow).
    counts = torch.tensor([0, 1, 2, 3, 16, 31, 32, 62, 63, 70, -1], dtype=torch.int64)
    masks = copy_offered_mask_from_count(counts)
    assert masks.dtype == torch.int64
    assert masks.tolist() == [
        0, 1, 3, 7, (1 << 16) - 1, (1 << 31) - 1, (1 << 32) - 1,
        (1 << 62) - 1, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0,
    ]
    assert copy_offered_mask_from_count(
        torch.tensor([63]), offered_limit=torch.tensor([10])
    ).item() == (1 << 10) - 1
    assert copy_offered_mask_from_count(
        torch.tensor([5]), offered_limit=torch.tensor([-3])
    ).item() == 0

    # 4. compute_copy_override staleness, eligibility, and prefix truncation.
    state = _pb_copy_state(4, 128)
    slots = torch.arange(4, dtype=torch.int32)
    generations = torch.full((4,), 5, dtype=torch.int64)
    live_rows = torch.tensor([4], dtype=torch.int32)
    copy_inputs = CopyDraftInputs.allocate(4, 8, torch.device("cpu"))
    copy_inputs.copy_token_ids[:, :4] = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
    copy_inputs.copy_token_count.fill_(3)
    copy_inputs.copy_consumed_tokens.fill_(10)
    copy_inputs.copy_generation.fill_(5)

    applied, mask, overrides = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8
    )
    assert applied.dtype == torch.int32 and mask.dtype == torch.int64 and overrides.dtype == torch.int64
    assert applied.tolist() == [3, 3, 3, 3]
    assert mask.tolist() == [7, 7, 7, 7]
    assert overrides[:, :3].tolist() == [[10, 11, 12]] * 4
    assert overrides[:, 3:].eq(0).all()

    # Stale consumed_tokens, stale generation, and zero count each fail closed.
    stale_consumed = CopyDraftInputs(
        copy_inputs.copy_token_ids.clone(),
        copy_inputs.copy_token_count.clone(),
        copy_inputs.copy_consumed_tokens.clone(),
        copy_inputs.copy_generation.clone(),
    )
    stale_consumed.copy_consumed_tokens[1] = 9
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, stale_consumed, max_drafts=8
    )
    assert applied.tolist() == [3, 0, 3, 3] and mask.tolist() == [7, 0, 7, 7]
    stale_gen = CopyDraftInputs(
        copy_inputs.copy_token_ids.clone(),
        copy_inputs.copy_token_count.clone(),
        copy_inputs.copy_consumed_tokens.clone(),
        copy_inputs.copy_generation.clone(),
    )
    stale_gen.copy_generation[2] = 4
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, stale_gen, max_drafts=8
    )
    assert applied.tolist() == [3, 3, 0, 3] and mask.tolist() == [7, 7, 0, 7]
    zero_count = CopyDraftInputs(
        copy_inputs.copy_token_ids.clone(),
        copy_inputs.copy_token_count.clone(),
        copy_inputs.copy_consumed_tokens.clone(),
        copy_inputs.copy_generation.clone(),
    )
    zero_count.copy_token_count[0] = 0
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, zero_count, max_drafts=8
    )
    assert applied[0].item() == 0 and mask[0].item() == 0

    # Eligible greedy shape: T == 0 (all rows) and T > 0 with top_k == 1.
    _pb_set_params(state, 0, temp=0.0, top_k=0)
    _pb_set_params(state, 1, temp=0.0, top_k=-1)
    _pb_set_params(state, 2, temp=2.0, top_k=1)
    _pb_set_params(state, 3, temp=2.0, top_k=0)
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8
    )
    assert applied.tolist() == [3, 3, 3, 0] and mask.tolist() == [7, 7, 7, 0]
    # Coupled-Gumbel eligibility at T > 0 requires stochastic_exact.
    _pb_set_params(state, 2, temp=2.0, top_k=-1)
    _pb_set_params(state, 3, temp=2.0, top_k=0)
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8, stochastic_exact=True
    )
    assert applied.tolist() == [3, 3, 3, 3] and mask.tolist() == [7, 7, 7, 7]
    _pb_set_params(state, 3, temp=2.0, top_k=0, top_p=0.9)
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8, stochastic_exact=True
    )
    assert applied[3].item() == 0 and mask[3].item() == 0
    _pb_set_params(state, 3, temp=2.0, top_k=0, min_p=0.1)
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8, stochastic_exact=True
    )
    assert applied[3].item() == 0 and mask[3].item() == 0

    # Penalties, sync grammar, async grammar mask indices, and logprobs fail closed.
    _pb_set_params(state, 0, temp=0.0, repeat=1.5)
    _pb_set_params(state, 1, temp=0.0, presence_bits=1)
    _pb_set_params(state, 2, temp=0.0, frequency_bits=1)
    _pb_set_params(state, 3, temp=0.0)
    state.grammar_enabled[3] = 1
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8
    )
    assert applied.tolist() == [0, 0, 0, 0] and mask.tolist() == [0, 0, 0, 0]
    for row in range(4):
        _pb_set_params(state, row, temp=0.0)
    state.grammar_enabled.zero_()
    rmi = torch.full((128,), -1, dtype=torch.int32)
    rmi[23] = 0
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs,
        max_drafts=8, grammar_row_mask_index=rmi,
        row_offsets=torch.tensor([10, 20, 30, 40], dtype=torch.int64),
    )
    assert applied.tolist() == [3, 0, 3, 3] and mask.tolist() == [7, 0, 7, 7]
    rmi2 = torch.full((128,), -1, dtype=torch.int32)
    rmi2[10 + 8] = 0
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs,
        max_drafts=8, grammar_row_mask_index=rmi2,
        row_offsets=torch.tensor([10, 20, 30, 40], dtype=torch.int64),
    )
    assert applied[0].item() == 0 and applied[1].item() == 3
    logprobs = torch.zeros(4, dtype=torch.int32)
    logprobs[2] = 1
    applied, mask, _ = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8,
        logprobs_requested=logprobs,
    )
    assert applied.tolist() == [3, 3, 0, 3] and mask.tolist() == [7, 7, 0, 7]

    # Offered limit caps the copied prefix and overflow-safe mask.
    applied, mask, overrides = compute_copy_override(
        state, slots, generations, live_rows, copy_inputs, max_drafts=8,
        offered_limits=torch.tensor([2, 1, 0, 2], dtype=torch.int32),
    )
    assert applied.tolist() == [2, 1, 0, 2]
    assert mask.tolist() == [3, 1, 0, 3]
    assert overrides[0, :2].tolist() == [10, 11]
    assert overrides[0, 2:].eq(0).all()

    # Partial invalid/padding prefix truncates cleanly.
    bad = CopyDraftInputs.allocate(2, 8, torch.device("cpu"))
    bad.copy_token_ids[0, :5] = torch.tensor([10, 11, 12, -1, 14], dtype=torch.int64)
    bad.copy_token_ids[1, :5] = torch.tensor([10, 11, 12, 128, 14], dtype=torch.int64)
    bad.copy_token_count[:] = 5
    bad.copy_consumed_tokens[:] = 10
    bad.copy_generation[:] = 5
    state2 = _pb_copy_state(2, 128)
    applied, mask, overrides = compute_copy_override(
        state2, torch.tensor([0, 1], dtype=torch.int32),
        torch.full((2,), 5, dtype=torch.int64), torch.tensor([2], dtype=torch.int32),
        bad, max_drafts=8,
    )
    assert applied.tolist() == [3, 3]
    assert mask.tolist() == [7, 7]
    assert overrides[:, :3].tolist() == [[10, 11, 12], [10, 11, 12]]
    assert overrides[:, 3:].eq(0).all()

    # 63-draft copy prefix produces the Helios i64::MAX mask without overflow.
    wide_state = _pb_copy_state(1, 128)
    wide_inputs = CopyDraftInputs.allocate(1, 63, torch.device("cpu"))
    wide_tokens = torch.arange(1, 64, dtype=torch.int64)
    wide_inputs.copy_token_ids[0, :63] = wide_tokens
    wide_inputs.copy_token_count[0] = 63
    wide_inputs.copy_consumed_tokens[0] = 10
    wide_inputs.copy_generation[0] = 5
    applied, mask, overrides = compute_copy_override(
        wide_state, torch.tensor([0], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int64), torch.tensor([1], dtype=torch.int32),
        wide_inputs, max_drafts=63,
    )
    assert applied.tolist() == [63]
    assert mask.tolist() == [0x7FFFFFFFFFFFFFFF]
    assert torch.equal(overrides[0], wide_tokens)

    # 5. PreparedSpeculativeCommit CPU path writes field 11 and field 13 invariants.
    class _NoLogprobs:
        def prepare(self):
            pass

        def functional(self, *, session=None, dynamic_inputs=False):
            return self

        def __call__(self):
            pass

        def run(self, logits, *, slots=None, generations=None, live_rows=None):
            pass

    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import RequestAdmission
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeCommit,
        SpeculativeAcceptance,
        SpeculativeRngState,
    )

    def _run_commit(width, *, offered, emulated_tokens, raw_copy_mask, lag):
        slot = 1
        request_state = _pb_copy_state(4, 256)
        request_state.admit(
            slot,
            RequestAdmission(
                generation=5, seed=101, max_new_tokens=128,
                temperature=1.0, top_k=0, top_p=1.0,
            ),
            [1, 2],
            consumed_tokens=2,
        )
        request_state.generated_tokens[slot] = 1
        request_state.pending_token[slot] = 3
        request_state.histogram[slot, 3] = 1
        request_state.rng_counter[slot] = 1
        commit_slots = torch.tensor([slot], dtype=torch.int32)
        commit_gens = torch.tensor([5], dtype=torch.int64)
        commit_live = torch.tensor([1], dtype=torch.int32)
        commit_inputs = torch.arange(3, 3 + width, dtype=torch.int64).unsqueeze(0)
        acceptance = SpeculativeAcceptance.allocate(1, width, torch.device("cpu"))
        acceptance.token_ids.copy_(commit_inputs + 1)
        acceptance.proposed_count.fill_(width)
        acceptance.accepted_drafts.fill_(width - 1)
        acceptance.offered_drafts.fill_(offered)
        acceptance.valid.fill_(True)
        acceptance.rng_increment.fill_(8)
        completion = CompletionOutputs.allocate(
            (2, 4, 16 + max(width, 8)), device=torch.device("cpu")
        )
        frame = torch.tensor([0], dtype=torch.int32)
        sequence = torch.tensor([11], dtype=torch.int64)
        rng = SpeculativeRngState.allocate(torch.device("cpu"), capacity=4)
        rng.generation[slot] = 5
        rng.target_offset[slot] = 24
        op = PreparedSpeculativeCommit(
            request_state, acceptance, commit_inputs, commit_slots, commit_gens,
            commit_live, completion, frame, sequence,
            logprobs=_NoLogprobs(), rng=rng, draft_context_lag=lag,
        )
        op.prepare()
        op(copy_offered_mask=raw_copy_mask)
        row = completion.records[0, slot]
        return (
            int(row[11].item()),
            int(row[13].item()),
            int(request_state.consumed_tokens[slot].item()),
        )

    field_11, field_13, _ = _run_commit(
        4, offered=3, emulated_tokens=3,
        raw_copy_mask=torch.tensor([0b1111], dtype=torch.int64), lag=None,
    )
    assert field_11 == 0b111
    assert 0 <= field_11 < (1 << 3)
    assert field_13 == -1
    field_11_lag, field_13_lag, consumed_lag = _run_commit(
        4, offered=3, emulated_tokens=3,
        raw_copy_mask=torch.tensor([0], dtype=torch.int64), lag=0,
    )
    assert field_11_lag == 0
    assert field_13_lag == consumed_lag
    field_11_63, field_13_63, _ = _run_commit(
        64, offered=63, emulated_tokens=63,
        raw_copy_mask=torch.tensor([0x7FFFFFFFFFFFFFFF], dtype=torch.int64), lag=None,
    )
    assert field_11_63 == 0x7FFFFFFFFFFFFFFF
    assert field_13_63 == -1

    # 6. apply_copy_override_to_proposal updates copied rows and preserves stale rows.
    proposal = DraftProposalState(
        before=torch.tensor([10, 20, 30], dtype=torch.int64),
        active=torch.tensor([True, True, True]),
        candidates=torch.tensor(
            [[7, 1, 2, 3], [8, 4, 5, 6], [9, 7, 8, 9]], dtype=torch.int64
        ),
        drafts=torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.int64),
        valid=torch.tensor([[True, True, True], [False, True, True], [True, True, True]]),
        base_offset=torch.tensor([0, 0, 0], dtype=torch.int64),
        metadata=None,
        features={"layer": torch.ones((3, 2))},
        rotary_offsets=torch.tensor([5, 0, 9], dtype=torch.int64),
    )
    confidence = torch.full((3, 3), 0.5, dtype=torch.float32)
    new_proposal, new_confidence = apply_copy_override_to_proposal(
        proposal,
        torch.tensor([2, 0, 3], dtype=torch.int32),
        torch.tensor([[10, 11, 0], [0, 0, 0], [20, 21, 22]], dtype=torch.int64),
        confidence=confidence,
    )
    assert new_proposal.drafts.tolist() == [[10, 11, 3], [4, 5, 6], [20, 21, 22]]
    assert new_proposal.candidates.tolist() == [
        [7, 10, 11, 3], [8, 4, 5, 6], [9, 20, 21, 22]
    ]
    assert new_proposal.valid.tolist() == [
        [True, True, True], [False, True, True], [True, True, True]
    ]
    assert torch.equal(new_confidence[0], torch.tensor([1.0, 1.0, 0.0]))
    assert torch.equal(new_confidence[1], confidence[1])
    assert torch.equal(new_confidence[2], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.equal(proposal.drafts, torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    assert new_proposal.features is proposal.features
    assert torch.equal(new_proposal.before, proposal.before)
    assert torch.equal(new_proposal.rotary_offsets, proposal.rotary_offsets)

    # 7. Tier 1 hybrid and Tier 2 copy-only greedy verification parity vs copy-off.
    vocab = 16
    for copy_only, width in ((False, 6), (True, 16), (True, 32), (True, 64)):
        depth = width - 1
        batch = 4
        winners = (
            torch.arange(batch)[:, None] * 7 + torch.arange(width)[None, :] * 3
        ) % vocab
        target_logits = torch.full((batch, width, vocab), -8.0, dtype=torch.float32)
        target_logits.scatter_(2, winners.unsqueeze(-1), 8.0)
        base_drafts = (winners[:, :depth] + 2) % vocab
        copy_tokens = (winners[:, :depth] + 2) % vocab
        copy_tokens[0] = winners[0, :depth]
        partial = max(1, depth // 2)
        copy_tokens[1, :partial] = winners[1, :partial]
        # row 2 stays all-wrong; row 3 tests stale GPU-side copy provenance.
        state_p = _pb_copy_state(batch, vocab)
        copy_in = CopyDraftInputs.allocate(batch, depth, torch.device("cpu"))
        copy_in.copy_token_ids[:, :depth] = copy_tokens.to(torch.int64)
        copy_in.copy_token_count[:] = depth
        copy_in.copy_consumed_tokens[:] = 10
        copy_in.copy_generation[:] = 5
        copy_in.copy_consumed_tokens[3] = 9
        slots_p = torch.arange(batch, dtype=torch.int32)
        gens_p = torch.full((batch,), 5, dtype=torch.int64)
        live_p = torch.tensor([batch], dtype=torch.int32)
        limits = torch.full((batch,), width, dtype=torch.int32)
        applied, offered_mask, override_tokens = compute_copy_override(
            state_p, slots_p, gens_p, live_p, copy_in, max_drafts=depth,
            offered_limits=(limits - 1).clamp(min=0),
        )
        assert applied.tolist() == [depth, depth, depth, 0]
        assert offered_mask.tolist() == [
            (1 << depth) - 1, (1 << depth) - 1, (1 << depth) - 1, 0
        ]
        before = state_p.consumed_tokens[:batch].clone()
        candidates0 = torch.zeros((batch, width), dtype=torch.int64)
        candidates0[:, 0] = state_p.pending_token[:batch]
        candidates0[:, 1:] = base_drafts
        proposal_p = DraftProposalState(
            before=before,
            active=torch.ones((batch,), dtype=torch.bool),
            candidates=candidates0,
            drafts=base_drafts,
            valid=torch.ones((batch, depth), dtype=torch.bool),
            base_offset=torch.zeros((batch,), dtype=torch.int64),
            metadata=None,
            confidence=torch.full((batch, depth), 0.5, dtype=torch.float32),
        )
        final_proposal, final_conf = apply_copy_override_to_proposal(
            proposal_p, applied, override_tokens, confidence=proposal_p.confidence
        )
        effective_limits = torch.where(
            proposal_p.active,
            torch.minimum(limits, applied + 1),
            torch.zeros_like(limits),
        )
        if copy_only:
            verify_limits = effective_limits
        else:
            verify_limits = limits
        baseline = copy_verify_greedy_cpu(target_logits, base_drafts, token_limits=limits)
        result = copy_verify_greedy_cpu(
            target_logits, final_proposal.drafts, token_limits=verify_limits
        )
        for row in range(batch):
            emitted = result["token_ids"][row][result["token_ids"][row] >= 0]
            baseline_emitted = baseline["token_ids"][row][baseline["token_ids"][row] >= 0]
            assert emitted.tolist() == winners[row, : len(emitted)].tolist()
            assert len(emitted) >= 1
            if row < 3:
                overlap = min(len(emitted), len(baseline_emitted))
                assert torch.equal(emitted[:overlap], baseline_emitted[:overlap])
        assert result["accepted_drafts"].tolist() == [depth, partial, 0, 0]
        assert result["proposed_count"].tolist() == [width, partial + 1, 1, 1]
        if copy_only:
            assert final_conf[0].tolist() == [1.0] * depth
            assert final_conf[1].tolist() == [1.0] * depth
            assert torch.equal(final_conf[3], proposal_p.confidence[3])
        assert final_proposal.candidates[0, 0].item() == proposal_p.candidates[0, 0].item()
        assert torch.equal(
            final_proposal.candidates[0, 1 : depth + 1], winners[0, :depth]
        )
        assert torch.equal(final_proposal.candidates[3, 1:], base_drafts[3])

    # Coupled-Gumbel copy eligibility and verification parity.
    width_g, depth_g, batch_g, vocab_g = 8, 7, 2, 32
    target_g = torch.randn((batch_g, width_g, vocab_g), generator=torch.Generator().manual_seed(7))
    seeds_g = torch.tensor([0x1234, 0x5678], dtype=torch.int64)
    consumed_g = torch.tensor([4, 9], dtype=torch.int64)
    base_g = torch.zeros((batch_g, depth_g), dtype=torch.int64)
    baseline_g = coupled_gumbel_verify_cpu(
        target_g, base_g, seeds=seeds_g, consumed_tokens=consumed_g, temperature=2.0
    )
    winners_g = baseline_g["target_winners"]
    state_g = _pb_copy_state(batch_g, vocab_g)
    for row in range(batch_g):
        _pb_set_params(state_g, row, temp=2.0, top_p=1.0, min_p=0.0, top_k=-1)
    copy_g = CopyDraftInputs.allocate(batch_g, depth_g, torch.device("cpu"))
    copy_g.copy_token_ids[:, :depth_g] = winners_g[:, :depth_g]
    copy_g.copy_token_count[:] = depth_g
    copy_g.copy_consumed_tokens[:] = 10
    copy_g.copy_generation[:] = 5
    slots_g = torch.arange(batch_g, dtype=torch.int32)
    gens_g = torch.full((batch_g,), 5, dtype=torch.int64)
    live_g = torch.tensor([batch_g], dtype=torch.int32)
    limits_g = torch.full((batch_g,), width_g, dtype=torch.int32)
    applied_false, mask_false, _ = compute_copy_override(
        state_g, slots_g, gens_g, live_g, copy_g, max_drafts=depth_g,
        offered_limits=(limits_g - 1).clamp(min=0), stochastic_exact=False,
    )
    assert applied_false.eq(0).all() and mask_false.eq(0).all()
    applied_true, mask_true, override_true = compute_copy_override(
        state_g, slots_g, gens_g, live_g, copy_g, max_drafts=depth_g,
        offered_limits=(limits_g - 1).clamp(min=0), stochastic_exact=True,
    )
    assert applied_true.tolist() == [depth_g, depth_g]
    assert mask_true.tolist() == [(1 << depth_g) - 1] * batch_g
    assert torch.equal(override_true, winners_g[:, :depth_g])
    from dataclasses import replace as _replace_proposal

    proposal_g = DraftProposalState(
        before=torch.full((batch_g,), 4, dtype=torch.int64),
        active=torch.ones((batch_g,), dtype=torch.bool),
        candidates=torch.cat((torch.zeros((batch_g, 1), dtype=torch.int64), base_g), dim=1),
        drafts=base_g,
        valid=torch.ones((batch_g, depth_g), dtype=torch.bool),
        base_offset=torch.zeros((batch_g,), dtype=torch.int64),
        metadata=None,
    )
    proposal_g_new, _ = apply_copy_override_to_proposal(
        proposal_g, applied_true, override_true
    )
    proposal_g_new = _replace_proposal(proposal_g_new, confidence=None)
    result_g = coupled_gumbel_verify_cpu(
        target_g, proposal_g_new.drafts, seeds=seeds_g,
        consumed_tokens=consumed_g, temperature=2.0,
    )
    assert result_g["proposed_count"].tolist() == [width_g, width_g]
    for row in range(batch_g):
        emitted_g = result_g["token_ids"][row][result_g["token_ids"][row] >= 0]
        assert torch.equal(emitted_g, winners_g[row, :width_g])

    # 8. Tier 2 copy-only propose_copy builds candidates, limits, and mask cleanly.
    class _Validator:
        def validate(self):
            return torch.zeros(1), True

        def begin(self, reduced, *, present):
            del reduced, present
            return SimpleNamespace(
                lengths=torch.tensor([4, 4], dtype=torch.int32), rotary_positions=None
            )

    op_state = _pb_copy_state(2, 64)
    op_inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        row_generations=torch.tensor([5, 5], dtype=torch.int64),
        live_rows=torch.tensor([2], dtype=torch.int32),
        query_lengths=torch.tensor([4, 4], dtype=torch.int32),
    )
    op_copy = CopyDraftInputs.allocate(2, 3, torch.device("cpu"))
    op_copy.copy_token_ids[0, :3] = torch.tensor([1, 2, 3], dtype=torch.int64)
    op_copy.copy_token_ids[1, :3] = torch.tensor([4, 5, 6], dtype=torch.int64)
    op_copy.copy_token_count[:] = 3
    op_copy.copy_consumed_tokens[:] = 10
    op_copy.copy_generation[:] = 5
    op_copy.copy_consumed_tokens[1] = 9
    owner = SimpleNamespace(
        requests=op_state,
        inputs=op_inputs,
        copy_inputs=op_copy,
        generation=torch.tensor([5, 5], dtype=torch.int64),
        offset=torch.tensor([0, 0], dtype=torch.int64),
        completion=SimpleNamespace(requested=None),
    )
    op = parallel_draft.PreparedParallelDraftRound.__new__(parallel_draft.PreparedParallelDraftRound)
    op.owner = owner
    op.batch, op.width = 2, 4
    op.copy_only, op.copy_drafting = True, True
    op.point_mass_proposal, op.vocabulary_parallel = True, True
    op.coupled_gumbel = False
    op.validator = _Validator()
    op.validation = lambda value: value
    op.operations = (None, (), None, None)
    op.draft = None
    captured = {}

    def _capture_verify(**kwargs):
        captured.update(kwargs)
        return "meta", "acceptance", "commit"

    op.verify = _capture_verify
    copy_proposal, copy_result = op._round()
    assert copy_result == ("meta", "acceptance", "commit")
    assert copy_proposal.candidates.tolist() == [
        [7, 1, 2, 3], [7, 0, 0, 0]
    ]
    assert copy_proposal.drafts.tolist() == [[1, 2, 3], [0, 0, 0]]
    assert copy_proposal.valid.eq(True).all()
    assert copy_proposal.active.tolist() == [True, True]
    assert copy_proposal.before.tolist() == [10, 10]
    assert captured["probabilities"] is None
    assert captured["token_limits"].tolist() == [4, 1]
    assert captured["copy_offered_mask"].tolist() == [7, 0]
    assert proposal_g_new.features is None
    with pytest.raises(ValueError, match="copy_only"):
        parallel_draft.PreparedParallelDraftRound(
            owner, 1, 4, "bad-copy-only", generate_proposals=True, copy_only=True
        )
    with pytest.raises(TypeError):
        parallel_draft.PreparedParallelDraftRound(
            owner, 1, 4, "bad-copy-type", generate_proposals=False, copy_drafting=1
        )
    # Tier 2 copy-only skips DSpark drafter AND DSpark context KV capture (draft_cursor=None).
    init_decoder_weights = []
    from dataclasses import dataclass as _copy_dc

    @_copy_dc
    class _CopyWeights:
        config: object
        draft: object
        shard: object

    from hyperflare_recipes.components.paged_batch import BatchInputs as _CopyBatchInputs

    copy_init_inputs = _CopyBatchInputs.allocate(64, 2, torch.device("cpu"), capacity=4)
    copy_init_inputs.query_lengths.fill_(16)
    copy_init_owner = SimpleNamespace(
        requests=_pb_copy_state(4, 64),
        inputs=copy_init_inputs,
        pool=SimpleNamespace(
            backing=torch.zeros(1), last_hidden=torch.zeros((1, 8)), page_tokens=128
        ),
        page_tokens=128,
        weights=_CopyWeights(
            config=SimpleNamespace(
                text={"hidden_size": 8}, draft=SimpleNamespace(noise_token=0)
            ),
            draft=SimpleNamespace(confidence_head=None),
            shard=SimpleNamespace(world_size=1, rank=0),
        ),
        tables=None,
        scratch=SimpleNamespace(
            rows=lambda *a, **k: SimpleNamespace(),
            local_logits=torch.zeros((16, 64), dtype=torch.float32),
        ),
        draft_scratch=SimpleNamespace(rows=lambda *a, **k: SimpleNamespace()),
        session=None,
        workspace=None,
        collectives={"runtime": None, "coordinator": None},
        block_size=7,
        logit_offset=0,
        vocabulary_parallel_sampling=True,
        policy=None,
        forwards=SimpleNamespace(
            decoder=lambda weights, *a, **k: (
                init_decoder_weights.append(weights.draft),
                SimpleNamespace(auxiliary=None, compact_logits=False),
            )[1],
            context=lambda *a, **k: SimpleNamespace(tag="copy-only-dspark-context"),
            draft=lambda *a, **k: pytest.fail("copy-only round must not construct DSpark drafter"),
            markov=None,
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            parallel_draft,
            "prepare_batch",
            lambda *a, **k: SimpleNamespace(
                validation_input=torch.zeros(1), validation_sum=torch.zeros(1)
            ),
        )
        mp.setattr(
            parallel_draft,
            "PreparedAllReduce",
            lambda *a, **k: SimpleNamespace(functional=lambda **fk: (lambda x: x)),
        )
        copy_only_round = parallel_draft.PreparedParallelDraftRound(
            copy_init_owner, 1, 16, "copy-only-check",
            generate_proposals=False, point_mass_proposal=True, copy_only=True,
        )
    assert copy_only_round.context is not None
    assert copy_only_round.draft is None
    assert copy_only_round.point_mass_proposal is True
    assert copy_only_round.probabilities is None
    assert init_decoder_weights == [copy_init_owner.weights.draft]

    # 9. Catalog signatures + contract bindings for Tier 1 hybrid and Tier 2 graphs.
    constructed = []

    class _FakeDraftRound:
        def __init__(self, owner, batch, width, name, **options):
            self.owner, self.batch, self.width, self.name = owner, batch, width, name
            self.options, self.prepared = options, False
            self.draft = SimpleNamespace(tag=(batch, width)) if options.get("proposal_only") else None
            constructed.append(self)

        def prepare(self):
            self.prepared = True

    class _FakePacked:
        def __init__(self, source, target, prefix_limits, confidence_output, **options):
            self.source, self.target = source, target
            self.prefix_limits, self.options = prefix_limits, options
            assert source.prepared and target.prepared
            assert confidence_output.shape[0] == 2

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", _FakeDraftRound)
    monkeypatch.setattr(packed_speculation, "PreparedPackedSpeculativeRound", _FakePacked)
    base_params = PreparationConfig().parameters
    copy_params = replace(
        base_params,
        max_concurrency=4,
        copy_drafting=True,
        vocabulary_parallel_sampling=True,
        coupled_gumbel_speculation=True,
    )
    new_cfg = PreparationConfig(parameters=copy_params)
    records = []
    catalog_buffers = {}
    host_allocations = []

    def _host_allocate(name, shape, dtype):
        host_allocations.append((name, shape, dtype))
        value = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(device_view=value, host_view=value)

    add_cursor_kwarg = {}
    _cursor_missing = object()
    catalog_tree = ast.parse(
        (
            Path(__file__).resolve().parents[2]
            / "hyperflare_recipes"
            / "recipes"
            / "deepseek41"
            / "bootstrap.py"
        ).read_text()
    )
    bootstrap_add = next(
        node
        for node in ast.walk(catalog_tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "add"
        and any(
            arg.arg == "copy_only"
            for arg in (*node.args.args, *node.args.kwonlyargs)
        )
    )
    graph_signature_calls = [
        node
        for node in ast.walk(bootstrap_add)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "GraphSignature"
    ]
    assert len(graph_signature_calls) == 1
    assert all(
        keyword.arg != "maintains_draft_cursor"
        for keyword in graph_signature_calls[0].keywords
    )
    assert any(keyword.arg is None for keyword in graph_signature_calls[0].keywords)
    assert any(
        isinstance(stmt, ast.If)
        and "copy_only" in ast.unparse(stmt.test)
        and "maintains_draft_cursor" in ast.unparse(stmt.test)
        for stmt in bootstrap_add.body
    )

    def _add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0,
             draft_tokens=None, copy_proposals_supported=False, copy_only=False,
             stochastic_copy_exact=False, maintains_draft_cursor=_cursor_missing):
        add_cursor_kwarg[name] = maintains_draft_cursor is not _cursor_missing
        signature_kwargs = {}
        if copy_only and maintains_draft_cursor is not _cursor_missing and maintains_draft_cursor is not None:
            signature_kwargs["maintains_draft_cursor"] = maintains_draft_cursor
        sig = GraphSignature(
            kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
            packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
            confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
            copy_proposals_supported=copy_proposals_supported,
            copy_only=copy_only, stochastic_copy_exact=stochastic_copy_exact,
            **signature_kwargs,
        )
        records.append((name, forward, sig))

    confidence = _prepare_speculation_catalog(
        new_cfg, SimpleNamespace(vocabulary_parallel_sampling=True), add=_add, buffers=catalog_buffers,
        forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
        host_allocate=_host_allocate, device="cpu",
    )
    assert confidence is not None
    by_name = {name: (forward, sig) for name, forward, sig in records}
    for name, _, sig in records:
        if not sig.copy_only:
            assert add_cursor_kwarg[name] is False, name
            assert sig.maintains_draft_cursor is None, name
    for copy_width in (16, 32, 64):
        name = f"copy-speculative1x{copy_width}"
        assert name in by_name
        assert add_cursor_kwarg[name] is True
        forward, sig = by_name[name]
        assert sig.kind == "speculative" and sig.batch_capacity == 1
        assert sig.token_capacity == copy_width and sig.packed_token_capacity == copy_width
        assert sig.draft_tokens == copy_width - 1 and sig.confidence_width == 0
        assert sig.copy_proposals_supported is True and sig.copy_only is True
        assert sig.stochastic_copy_exact is True
        assert sig.maintains_draft_cursor is True
        assert "query_lengths" in sig.inputs and "speculative_prefix_limits" not in sig.inputs
        assert all(field in sig.inputs for field in COPY_INPUT_NAMES)
        assert forward.options["copy_only"] is True and forward.options["copy_drafting"] is True
        assert forward.options["point_mass_proposal"] is True
        assert forward.options["generate_proposals"] is False
    hybrid = [
        (name, forward, sig) for name, forward, sig in records
        if name.startswith("packed-speculative") and sig.copy_proposals_supported
    ]
    assert hybrid
    for name, forward, sig in hybrid:
        assert sig.copy_only is False and sig.stochastic_copy_exact is True
        assert "speculative_prefix_limits" in sig.inputs
        assert all(field in sig.inputs for field in COPY_INPUT_NAMES)
        assert forward.options["copy_drafting"] is True
        assert forward.target.options["copy_drafting"] is True
    assert len(hybrid) == sum(
        1 for name, _, sig in records if name.startswith("packed-speculative")
    )
    pool = SimpleNamespace(
        pages={},
        layout=SimpleNamespace(row_bytes=32, region=lambda name: SimpleNamespace(offset=24, nbytes=8)),
    )
    doc = contract.prepare(
        {name: sig for name, _, sig in records},
        {"page_tables": None, "draft_page_tables": None},
        pool, page_tokens=128, draft_lag=0, copy_drafting=True, steering=True,
    )
    ParseDict(doc, p.ModelContract())
    raw_by_name = {graph["graph"]: graph for graph in doc["graphs"]}
    for copy_width in (16, 32, 64):
        name = f"copy-speculative1x{copy_width}"
        raw = raw_by_name[name]
        assert raw["copy_proposals"] == {"copy_only": True, "stochastic_exact": True}
        assert raw["draft_cursor"] is not None
        assert raw["draft_cursor"]["lag_tokens"] == 0
        sources = {entry["source"]: entry for entry in raw["inputs"]}
        assert p.QUERY_LENGTH in sources and p.SPECULATIVE_PREFIX_LIMIT not in sources
        for source, padding in expected_bindings.values():
            assert sources[source]["indexing"] == p.SUBMISSION_ROW
            assert sources[source]["padding"] == padding
    raw_copy_sig = GraphSignature(
        "speculative", 1, 16, tuple(by_name["copy-speculative1x16"][1].inputs),
        speculation_enabled=True, packed_token_capacity=16, draft_tokens=15,
        copy_proposals_supported=True, copy_only=True, stochastic_copy_exact=True,
    )
    raw_copy_name = "copy-speculative1x16-default-cursor"
    raw_copy_doc = contract.prepare(
        {raw_copy_name: raw_copy_sig},
        {"page_tables": None, "draft_page_tables": None},
        pool, page_tokens=128, draft_lag=0, copy_drafting=True, steering=True,
    )
    ParseDict(raw_copy_doc, p.ModelContract())
    raw_copy_graph = raw_copy_doc["graphs"][0]
    assert raw_copy_graph["copy_proposals"] == {"copy_only": True, "stochastic_exact": True}
    assert raw_copy_graph["draft_cursor"] is None
    for name, _, sig in hybrid:
        raw = raw_by_name[name]
        assert raw["copy_proposals"] == {"copy_only": False, "stochastic_exact": True}
        assert raw["draft_cursor"] is not None
        sources = {entry["source"]: entry for entry in raw["inputs"]}
        assert p.SPECULATIVE_PREFIX_LIMIT in sources
        assert all(source in sources for source, _ in expected_bindings.values())
    assert any(param["name"] == "steering_scale" for param in doc["core_parameters"])

    # 10. CLI/config validation on SM89 TP8 and SM121 TP4, rejection on SM103.
    spec = DeepSeek41Parameters.__dataclass_fields__["copy_drafting"].metadata["ignition_param_spec"]
    assert spec.default_label == "off"
    assert spec.status_label(False) is None
    assert spec.status_label(True) == "copy drafting"
    with pytest.raises(TypeError):
        DeepSeek41Parameters(copy_drafting=1)
    from ignition.parameters import ParameterScope

    assert DeepSeek41Parameters.__dataclass_fields__["copy_drafting"].metadata[
        "ignition_param_spec"
    ].scope == ParameterScope.COMBINE
    for count, capability in ((8, (8, 9)), (4, (12, 1))):
        context = ParameterContext(
            gpus=_sm12_gpus(capability, count),
            world_size=count,
            checkpoint=RECIPE.checkpoints[0],
        )
        base = replace(
            RECIPE.parameters,
            mla_compute_mode="auto",
            vocabulary_parallel_sampling=True,
            max_concurrency=4,
        )
        params = replace(base, copy_drafting=True)
        params.validate(context)
        boot = bootstrap.PreparationConfig(
            parameters=params,
            devices=tuple(range(count)),
            preparation_capabilities=(capability,),
        )
        assert boot.copy_drafting is True
        assert boot.copy_draft_widths == DEFAULT_COPY_DRAFT_WIDTHS
        assert boot.completion_token_capacity == 64
        assert boot.decode_tokens >= 64
        with pytest.raises(UsageError, match="copy-drafting"):
            replace(params, vocabulary_parallel_sampling=False).validate(context)
        with pytest.raises(UsageError, match="copy-drafting"):
            replace(
                params, speculation=None, vocabulary_parallel_sampling=False
            ).validate(context)
    sm103_context = ParameterContext(
        gpus=_sm12_gpus((10, 3), 4), world_size=4, checkpoint=RECIPE.checkpoints[0]
    )
    with pytest.raises(UsageError, match="SM103"):
        replace(
            RECIPE.parameters,
            mla_compute_mode="auto",
            vocabulary_parallel_sampling=True,
            copy_drafting=True,
        ).validate(sm103_context)
    with pytest.raises(ValueError, match="SM103"):
        PreparationConfig(
            parameters=replace(
                RECIPE.parameters,
                mla_compute_mode="auto",
                vocabulary_parallel_sampling=True,
                copy_drafting=True,
            ),
            devices=(0,),
            sm103=SimpleNamespace(),
            preparation_capabilities=((10, 3),),
        )
    assert contract.VISION["features_per_request"] == 4096
    steering = SimpleNamespace(layers=(1, 2), sha256=bytes(range(32)))
    assert bootstrap.build_forward_namespace(SimpleNamespace(steering=steering), None)[
        "steering"
    ] == ((1, 2), steering.sha256.hex())

    # 11. AST check: per-position copy point-mass support defaults off in all four kernels.
    source_path = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes"
        / "components"
        / "vocabulary_sampling.py"
    )
    tree = ast.parse(source_path.read_text())
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    for kernel_name in (
        "_selected_records",
        "_selected_records_deferred",
        "_correction_tiles",
        "_correction_tiles_deferred",
    ):
        node = functions[kernel_name]
        arg_names = [arg.arg for arg in node.args.args]
        defaults = dict(
            zip(arg_names[len(arg_names) - len(node.args.defaults):], node.args.defaults)
        )
        assert "CopyMask" in arg_names
        assert isinstance(defaults["CopyMask"], ast.Constant) and defaults["CopyMask"].value is None
        assert "HAS_COPY_MASK" in arg_names
        assert (
            isinstance(defaults["HAS_COPY_MASK"], ast.Constant)
            and defaults["HAS_COPY_MASK"].value is False
        )
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        assert {"CopyMask", "is_copy"} <= names
        if kernel_name.startswith("_correction_tiles"):
            assert "Drafts" in arg_names
            assert isinstance(defaults["Drafts"], ast.Constant) and defaults["Drafts"].value is None
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    verification = classes["PreparedVocabularyBlockVerification"]
    init_fn = next(
        node for node in verification.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    positional_init_args = [arg.arg for arg in init_fn.args.args]
    init_args = positional_init_args + [arg.arg for arg in init_fn.args.kwonlyargs]
    init_defaults = dict(
        zip(
            positional_init_args[
                len(positional_init_args) - len(init_fn.args.defaults):
            ],
            init_fn.args.defaults,
        )
    )
    init_defaults.update(
        {
            arg.arg: default
            for arg, default in zip(init_fn.args.kwonlyargs, init_fn.args.kw_defaults)
            if default is not None
        }
    )
    assert "copy_offered_mask_supported" in init_args
    assert init_defaults["copy_offered_mask_supported"].value is False


def test_wave3_packed_ced_multi_request_parity_isolation_and_catalog(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.components.packed_prefill import (
        DEFAULT_PACKED_PREFILL_CANDIDATES,
        MEDIUM_PACKED_PREFILL_CANDIDATES,
    )
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.vocabulary_sampling import copy_verify_greedy_cpu
    from hyperflare_recipes.components.window_indices import PreparedWindowIndices
    from hyperflare_recipes.recipes.deepseek41 import bootstrap, decoder
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        _prefill_dma_tokens,
    )
    from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    # 1. PreparedDecoderSuffix B > 1 packed metadata, gather, and SWA isolation.
    cases = [
        ([300, 50], [0, 1000]),
        ([512, 128, 129, 0], [0, 7, 40, 999]),
        ([1024, 64, 512, 128, 200, 1, 700, 0], [0, 11, 23, 5, 77, 3, 9, 1000]),
    ]
    for lengths, starts in cases:
        batch = len(lengths)
        packed = _pb_make_packed_source(lengths, starts)
        suffix_op = PreparedDecoderSuffix(packed)
        suffix = suffix_op.begin(packed)
        kept = torch.tensor([min(length, 128) for length in lengths], dtype=torch.int64)
        qsl_expected = torch.cat((torch.zeros(1, dtype=torch.int64), kept.cumsum(0))).int()
        assert torch.equal(suffix.metadata.query_start_loc, qsl_expected)
        assert suffix_op.batch == batch and suffix_op.suffix_tokens == batch * 128
        values = torch.arange(packed.token_ids.numel() * 6, dtype=torch.float32).view(-1, 2, 3)
        gathered = suffix.gather(values)
        packed_win_op = PreparedWindowIndices(
            suffix.metadata,
            mode="prefill",
            tokens=batch * 128,
            page_size=256,
            width=128,
            replay_start=suffix.replay_start,
        ).functional()
        packed_win = packed_win_op(suffix.metadata, replay_start=suffix.replay_start)
        total_kept = int(qsl_expected[-1].item())
        assert suffix.metadata.positions[total_kept:].eq(-1).all()
        assert suffix.metadata.token_ids[total_kept:].eq(0).all()
        assert gathered[total_kept:].eq(0).all()
        for index, (length, start) in enumerate(zip(lengths, starts)):
            solo_meta = _pb_make_solo_source(packed, lengths, starts, index)
            solo_suffix = PreparedDecoderSuffix(solo_meta).begin(solo_meta)
            solo_vals = torch.zeros(
                (solo_meta.token_ids.numel(), 2, 3), dtype=torch.float32
            )
            row_start = sum(lengths[:index])
            sl = slice(row_start, row_start + length)
            solo_vals[:length] = values[sl]
            solo_gathered = solo_suffix.gather(solo_vals)
            kept_i = min(length, 128)
            qsl_start = int(qsl_expected[index].item())
            packed_sl = slice(qsl_start, qsl_start + kept_i)
            assert suffix.metadata.lengths[index].item() == solo_suffix.metadata.lengths[0].item()
            assert suffix.metadata.starts[index].item() == solo_suffix.metadata.starts[0].item()
            assert torch.equal(
                suffix.metadata.state_rows[index:index + 1],
                solo_suffix.metadata.state_rows,
            )
            assert suffix.metadata.live_counts[1].item() == sum(
                1 for value in lengths if value > 0
            )
            assert torch.equal(
                suffix.metadata.token_ids[packed_sl], solo_suffix.metadata.token_ids[:kept_i]
            )
            assert torch.equal(
                suffix.metadata.positions[packed_sl], solo_suffix.metadata.positions[:kept_i]
            )
            assert torch.equal(gathered[packed_sl], solo_gathered[:kept_i])
            assert torch.equal(
                suffix.metadata.token_page_table[packed_sl],
                solo_suffix.metadata.token_page_table[:kept_i],
            )
            assert torch.equal(
                suffix.metadata.steering_scale[packed_sl],
                solo_suffix.metadata.steering_scale[:kept_i],
            )
            assert suffix.replay_start[index].item() == solo_suffix.replay_start[0].item()
            if kept_i > 0:
                assert length > 128 if suffix.replay_start[index].item() else length <= 128
                assert suffix.metadata.sample_indices[index].item() == qsl_start + int(
                    solo_suffix.metadata.sample_indices[0].item()
                )
            else:
                assert suffix.replay_start[index].item() == 0
            assert torch.equal(
                suffix.metadata.live_counts[:1],
                torch.tensor(
                    [sum(min(value, 128) for value in lengths)], dtype=torch.int32
                ),
            )
            solo_win_op = PreparedWindowIndices(
                solo_suffix.metadata,
                mode="prefill",
                tokens=128,
                page_size=256,
                width=128,
                replay_start=solo_suffix.replay_start,
            ).functional()
            solo_win = solo_win_op(solo_suffix.metadata, replay_start=solo_suffix.replay_start)
            assert torch.equal(
                packed_win.window_lengths[packed_sl], solo_win.window_lengths[:kept_i]
            )
            expected_slots = solo_win.window_slots[:kept_i] + index * 256
            assert torch.equal(packed_win.window_slots[packed_sl], expected_slots)
            expected_indices = torch.where(
                solo_win.window_indices[:kept_i] >= 0,
                solo_win.window_indices[:kept_i] + index * 256,
                -1,
            )
            assert torch.equal(packed_win.window_indices[packed_sl], expected_indices)
            if length > 128:
                assert packed_win.window_lengths[qsl_start].item() == 1
            elif length > 0:
                assert suffix.replay_start[index].item() == 0
        assert torch.equal(
            torch.tensor(lengths, dtype=torch.int32).clamp(max=128),
            suffix.metadata.lengths,
        )

    # 2. make_fx traces PreparedDecoderSuffix.begin on B = 4 without host sync.
    trace_lengths = [300, 64, 200, 16]
    trace_starts = [0, 11, 23, 5]
    trace_packed = _pb_make_packed_source(trace_lengths, trace_starts)
    trace_op = PreparedDecoderSuffix(trace_packed)
    fields = (
        "token_ids", "sample_indices", "query_start_loc", "state_rows", "starts",
        "lengths", "requests", "positions", "page_table", "token_page_table",
        "live_counts", "steering_scale",
    )
    trace_tensors = tuple(getattr(trace_packed, name).detach().clone() for name in fields)

    def _trace_begin(
        token_ids, sample_indices, query_start_loc, state_rows, starts, lengths,
        requests, positions, page_table, token_page_table, live_counts, steering_scale,
    ):
        source = Metadata(
            token_ids, sample_indices, query_start_loc, state_rows, starts, lengths,
            requests, positions, page_table, token_page_table, live_counts,
            trace_packed.max_query_tokens, steering_scale=steering_scale,
        )
        return trace_op.begin(source).metadata.positions

    for tracing_mode in ("real", "fake"):
        traced = make_fx(_trace_begin, tracing_mode=tracing_mode)(*trace_tensors)
        node_targets = [str(node.target) for node in traced.graph.nodes]
        assert not any("item" in target or "_local_scalar_dense" in target for target in node_targets)
        assert torch.equal(
            traced(*trace_tensors), trace_op.begin(trace_packed).metadata.positions
        )

    # 3. End-to-end synthetic multi-request CED equivalence vs solo B = 1.
    hidden_dim = 16
    vocab = 64
    generator = torch.Generator().manual_seed(123)
    embed_table = torch.randn((vocab, hidden_dim), generator=generator)
    head_weight = torch.randn((vocab, hidden_dim), generator=generator)
    head_bias = torch.randn((vocab,), generator=generator)

    def _encode(token_ids, positions):
        pos = positions.to(torch.float32).unsqueeze(-1) * 0.001
        hidden = torch.tanh(embed_table[token_ids] + 0.1 * torch.sin(pos))
        kv = hidden * 0.5 + torch.cos(pos)
        return hidden, kv

    def _swa_decode(cache, hidden, win_indices, win_lengths, width=128):
        offsets = torch.arange(width, device=hidden.device)
        mask = offsets[None, :] < win_lengths[:, None]
        safe_idx = win_indices.clamp(min=0).long()
        vals = cache[safe_idx]
        q = hidden[:, None, :]
        scores = (vals * q).sum(dim=-1) * (hidden_dim ** -0.5)
        scores = torch.where(mask, scores, torch.full_like(scores, -1.0e30))
        weights = torch.softmax(scores, dim=-1) * mask.to(scores.dtype)
        return (weights[:, :, None] * vals).sum(dim=1)

    for lengths, starts in (([300, 90], [0, 0]), ([200, 64, 180, 16], [0, 0, 0, 0])):
        batch = len(lengths)
        packed = _pb_make_packed_source(lengths, starts, vocab=vocab)
        assert (packed.token_ids >= 0).all() and (packed.token_ids < vocab).all()
        for req_index in range(batch):
            req_slice = packed.token_ids[
                int(packed.query_start_loc[req_index]):int(packed.query_start_loc[req_index + 1])
            ]
            if lengths[req_index] > 1:
                assert torch.unique(req_slice).numel() > 1
        suffix = PreparedDecoderSuffix(packed).begin(packed)
        packed_hidden, packed_kv = _encode(packed.token_ids, packed.positions)
        packed_gathered = suffix.gather(packed_hidden)
        packed_win_op = PreparedWindowIndices(
            suffix.metadata,
            mode="prefill",
            tokens=batch * 128,
            page_size=256,
            width=128,
            replay_start=suffix.replay_start,
        ).functional()
        packed_win = packed_win_op(suffix.metadata, replay_start=suffix.replay_start)
        cache_live = suffix.metadata.positions >= 0
        packed_cache = torch.zeros((batch * 256, hidden_dim), dtype=torch.float32)
        packed_cache.index_copy_(
            0,
            packed_win.window_slots[cache_live].long(),
            packed_gathered[cache_live],
        )
        packed_swa = _swa_decode(
            packed_cache, packed_gathered, packed_win.window_indices, packed_win.window_lengths
        )
        qsl = suffix.metadata.query_start_loc.long()
        for index, (length, start) in enumerate(zip(lengths, starts)):
            solo_meta = _pb_make_solo_source(packed, lengths, starts, index)
            solo_suffix = PreparedDecoderSuffix(solo_meta).begin(solo_meta)
            solo_hidden, solo_kv = _encode(solo_meta.token_ids, solo_meta.positions)
            row_start = sum(lengths[:index])
            sl = slice(row_start, row_start + length)
            kept_i = min(length, 128)
            assert torch.equal(solo_kv[:length], packed_kv[sl])
            solo_gathered = solo_suffix.gather(solo_hidden)
            packed_sl = slice(int(qsl[index]), int(qsl[index + 1]))
            assert torch.equal(packed_gathered[packed_sl], solo_gathered[:kept_i])
            solo_win_op = PreparedWindowIndices(
                solo_suffix.metadata,
                mode="prefill",
                tokens=128,
                page_size=256,
                width=128,
                replay_start=solo_suffix.replay_start,
            ).functional()
            solo_win = solo_win_op(solo_suffix.metadata, replay_start=solo_suffix.replay_start)
            solo_cache = torch.zeros((256, hidden_dim), dtype=torch.float32)
            solo_live = solo_suffix.metadata.positions >= 0
            solo_cache.index_copy_(
                0,
                solo_win.window_slots[solo_live].long(),
                solo_gathered[solo_live],
            )
            solo_swa = _swa_decode(
                solo_cache, solo_gathered, solo_win.window_indices, solo_win.window_lengths
            )
            assert torch.equal(packed_swa[packed_sl], solo_swa[:kept_i])
            if kept_i > 0:
                global_ctx_packed = packed_kv[sl].mean(dim=0)
                global_ctx_solo = solo_kv[:length].mean(dim=0)
                sample_packed = int(suffix.metadata.sample_indices[index].item())
                sample_solo = int(solo_suffix.metadata.sample_indices[0].item())
                packed_final = packed_swa[sample_packed] + global_ctx_packed
                solo_final = solo_swa[sample_solo] + global_ctx_solo
                packed_logits = packed_final @ head_weight.T + head_bias
                solo_logits = solo_final @ head_weight.T + head_bias
                assert torch.equal(packed_logits, solo_logits)
                assert int(packed_logits.argmax().item()) == int(solo_logits.argmax().item())

    # 4. PreparedDecoder and PreparedDecoderBoundary wide packed construction.
    real_decoder_boundary = decoder.PreparedDecoderBoundary

    class _FakeTableRequests:
        def __init__(self, *args, **kwargs):
            self.supports_split_publish = False
            self.layer_ids = ()
            self.operations = ()

    class _FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class _FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

    class _FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.index = index
            self.packing = packing

    class _FakeLayer:
        def __init__(self, index, layer, *args, **kwargs):
            self.index = index
            self.engram = None
            self.attention = SimpleNamespace(plans=lambda: ())
            self.attention_hc = SimpleNamespace()
            self.cr_mlp_1 = None

    class _FakeHostRowGather:
        def __init__(self, *args, **kwargs):
            pass

    class _FakeRotary:
        def __init__(self, *args, **kwargs):
            pass

    from dataclasses import dataclass as _dc

    @_dc
    class _LayerSpec:
        attention: dict
        engram: object = None
        residual: object = None

    monkeypatch.setattr(decoder, "PreparedTableRequests", _FakeTableRequests)
    monkeypatch.setattr(decoder, "PreparedEmbedding", _FakeEmbedding)
    monkeypatch.setattr(decoder, "AttentionIndices", _FakeIndices)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", _FakeBoundary)
    monkeypatch.setattr(decoder, "PreparedLayer", _FakeLayer)
    monkeypatch.setattr(decoder, "Rotary", _FakeRotary)
    monkeypatch.setattr(decoder, "HostRowGather", _FakeHostRowGather)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "_link_fused_mhc_layers", lambda layers: None)
    monkeypatch.setattr(decoder, "_link_cute_megakernel_post_norm_layers", lambda layers: None)
    monkeypatch.setattr(decoder, "configure_engram_side", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "mma_pad_layouts", lambda *args, **kwargs: ())
    monkeypatch.setattr(decoder, "persistent_mma_pads", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        decoder.PreparedDecoder,
        "_prepare_head",
        lambda self, **kwargs: (
            setattr(self, "compact_head", False),
            setattr(self, "head", None),
            setattr(self, "head_hidden", None),
            setattr(self, "local_logits", self.scratch.local_logits),
            setattr(self, "compact_logits", False),
            setattr(self, "use_certified_head", False),
        ) and None,
    )
    allocated_scratch_tokens = []

    def _fake_scratch_allocate(tokens, *args, **kwargs):
        allocated_scratch_tokens.append(tokens)
        return SimpleNamespace(
            attention=SimpleNamespace(output=torch.zeros((tokens, 16), dtype=torch.bfloat16)),
            hidden=torch.zeros((tokens, 16), dtype=torch.bfloat16),
            embedding=torch.zeros((tokens, 16), dtype=torch.bfloat16),
            local_logits=torch.zeros((tokens, 16), dtype=torch.float32),
            logits=torch.zeros((tokens, 16), dtype=torch.float32),
        )

    monkeypatch.setattr(decoder.Scratch, "allocate", staticmethod(_fake_scratch_allocate))
    wide_weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=1,
            sources=(),
            draft=None,
            text={"compress_ratios": [1, 1], "vocab_size": 16},
        ),
        draft=None,
        layers=(_LayerSpec(attention={}), _LayerSpec(attention={})),
        shard=SimpleNamespace(rank=0, world_size=1),
        embedding=torch.zeros((16, 16), dtype=torch.bfloat16),
        residual={
            key: None
            for key in ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm.weight")
        },
        attention={},
    )
    wide_meta = Metadata.allocate(512, 2, 2, torch.device("cpu"), max_query_tokens=256)
    wide_scratch = SimpleNamespace(
        embedding=torch.zeros((512, 16), dtype=torch.bfloat16),
        attention=SimpleNamespace(output=torch.zeros((512, 16), dtype=torch.bfloat16)),
        attention_output=torch.zeros((512, 16), dtype=torch.bfloat16),
        attention_hc=SimpleNamespace(normalized=torch.zeros((512, 16), dtype=torch.bfloat16)),
        residual=torch.zeros((512, 16), dtype=torch.bfloat16),
        hidden=torch.zeros((512, 16), dtype=torch.bfloat16),
        local_logits=torch.zeros((512, 16), dtype=torch.float32),
        logits=torch.zeros((512, 16), dtype=torch.float32),
    )
    wide_pool = SimpleNamespace(
        config=SimpleNamespace(
            text={
                "compress_ratios": [1, 1],
                "rms_norm_eps": 1e-6,
                "hc_eps": 1e-6,
                "hc_sinkhorn_iters": 20,
                "vocab_size": 16,
            }
        ),
        pages={},
    )
    wide_decoder = decoder.PreparedDecoder(
        wide_weights,
        None,
        wide_scratch,
        wide_meta,
        wide_pool,
        mode="prefill",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="packed-wide",
        workspace=None,
    )
    assert wide_decoder.packing is not None
    assert wide_decoder.packing.suffix_tokens == 256
    assert wide_decoder.output_metadata.positions.numel() == 256
    assert wide_decoder.output_metadata.max_query_tokens == 128
    assert allocated_scratch_tokens == [256]

    class _FakeMHC:
        def __init__(self, *args, **kwargs):
            self.plan = None

        def functional(self):
            return self

    class _FakeGlobalKV:
        def __init__(self, *args, **kwargs):
            self.ratio = 1
            self.compressor = SimpleNamespace(project_values=SimpleNamespace(plan=None))

        def plans(self):
            return ()

    monkeypatch.setattr(decoder, "PreparedMHC", _FakeMHC)
    monkeypatch.setattr(decoder, "PreparedGlobalKV", _FakeGlobalKV)
    for batch, tokens in ((1, 256), (2, 512)):
        meta = Metadata.allocate(tokens, batch, 2, torch.device("cpu"), max_query_tokens=256)
        packing = PreparedDecoderSuffix(meta)
        boundary_source = SimpleNamespace(
            residual=torch.zeros((16, 8)),
            attention_hc=SimpleNamespace(normalized=torch.zeros((16, 8))),
            attention=object(),
            pre_mix=torch.zeros((16, 8)),
            attn_mix=torch.zeros((16, 8)),
        )
        boundary = real_decoder_boundary(
            0,
            SimpleNamespace(
                attention={},
                residual={
                    key: None
                    for key in ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm.weight")
                },
            ),
            boundary_source,
            None,
            packing,
            SimpleNamespace(
                config=SimpleNamespace(
                    text={
                        "compress_ratios": [1],
                        "rms_norm_eps": 1e-6,
                        "hc_eps": 1e-6,
                        "hc_sinkhorn_iters": 20,
                    }
                ),
                pages={},
            ),
            None,
            carry=False,
            session=None,
            name="boundary",
            workspace=None,
            window_metadata=None,
            source_indices=SimpleNamespace(metadata=meta, compressed=lambda ratio: None),
            examples=None,
        )
        assert boundary.suffix_tokens == batch * 128

    # Vision rejection on packed wide prefill and vision inputs in GraphSignature.
    def _wide_weights():
        return SimpleNamespace(
            config=SimpleNamespace(
                decoder_start=1,
                sources=(),
                draft=None,
                text={"compress_ratios": [1], "vocab_size": 16},
            ),
            draft=None,
            layers=(SimpleNamespace(engram=None, attention={}),),
            shard=SimpleNamespace(rank=0, world_size=1),
            embedding=torch.zeros((16, 16), dtype=torch.bfloat16),
        )

    with pytest.raises(ValueError, match="vision"):
        decoder.PreparedDecoder(
            _wide_weights(),
            None,
            wide_scratch,
            wide_meta,
            wide_pool,
            mode="prefill",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=None,
            name="packed-wide-vision",
            workspace=None,
            vision=object(),
        )
    vision_fields = (
        "request_state_rows", "token_ids", "query_lengths", "page_tables",
        "vision_token_indices", "vision_feature_slot",
    )
    with pytest.raises(ValueError, match="packed prefill graphs do not support vision inputs"):
        GraphSignature(
            "terminal_prefill",
            2,
            128,
            vision_fields,
            speculation_enabled=False,
            packed_token_capacity=256,
        )

    # 5. Expanded packed prefill catalog filtering and defaults.
    assert DEFAULT_PACKED_PREFILL_CANDIDATES == (
        (4, 128, 512), (8, 128, 1024), (16, 128, 1024), (16, 128, 2048)
    )
    assert max(tokens for _, _, tokens in DEFAULT_PACKED_PREFILL_CANDIDATES) == 2048
    assert MEDIUM_PACKED_PREFILL_CANDIDATES[-1] == (8, 1024, 8192)
    default_params = PreparationConfig().parameters
    roce_cfg = PreparationConfig(
        parameters=replace(
            default_params, max_concurrency=16, prefill_chunk=4096, packed_prefill=True
        )
    )
    roce_shapes = roce_cfg.packed_prefill_shapes_for(all_reduce_capable=True)
    assert {(4, 512, 2048), (8, 512, 4096), (8, 1024, 4096)} <= set(roce_shapes)
    assert max(tokens for _, _, tokens in roce_shapes) == 4096
    sm89_cfg = PreparationConfig(
        parameters=replace(
            default_params, max_concurrency=16, prefill_chunk=8192, packed_prefill=True
        )
    )
    sm89_shapes = sm89_cfg.packed_prefill_shapes_for(all_reduce_capable=True)
    assert (8, 1024, 8192) in sm89_shapes
    assert max(tokens for _, _, tokens in sm89_shapes) == 8192
    non_ar_shapes = roce_cfg.packed_prefill_shapes_for(all_reduce_capable=False)
    assert non_ar_shapes == ((4, 128, 512), (8, 128, 1024), (16, 128, 1024))
    assert max(tokens for _, _, tokens in non_ar_shapes) == 1024
    assert _prefill_dma_tokens(
        PreparationConfig(
            devices=(0, 1, 2, 3),
            parameters=replace(
                default_params, max_concurrency=32, prefill_chunk=4096,
                row_shard_prefill=True, packed_prefill=True,
            ),
        )
    ) == 4928

    # 6. Zero new os.environ reads in recipes/deepseek41/*.py.
    environ_lines = []
    for path in sorted(
        (Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "deepseek41").glob("*.py")
    ):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if "os.environ" in line:
                environ_lines.append((path.name, number))
    assert len(environ_lines) == 2
    assert {name for name, _ in environ_lines} == {"attention.py"}


# ---------------------------------------------------------------------------
# Wave 3.1 W3R-13 CPU behavioral integration helpers
# ---------------------------------------------------------------------------

_CFMLP_HIDDEN = 8


class _W3RCpuLinearProjection:
    """Row-deterministic BF16 linear stand-in for CPU PreparedContext tests."""

    def __init__(self, source, weight, output, *, session=None, name="", workspace=None,
                 activation_mode="auto", **kwargs):
        del session, workspace, activation_mode, kwargs
        assert source.dtype == torch.bfloat16 and output.dtype == torch.bfloat16
        out_features = weight.shape[0] if isinstance(weight, torch.Tensor) else weight.out_features
        assert tuple(output.shape) == (source.shape[0], out_features)
        self.weight = weight if isinstance(weight, torch.Tensor) else weight.matrix
        self.name = name

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, source):
        matrix = self.weight.float()
        rows = [torch.mv(matrix, source[row].float()) for row in range(source.shape[0])]
        return torch.stack(rows, dim=0).to(torch.bfloat16)


class _W3RCpuRMSNorm:
    def __init__(self, source, weight, output, *, eps, session=None, name=""):
        del session, name
        assert source.shape == output.shape and weight.shape == (source.shape[1],)
        self.weight = weight
        self.eps = float(eps)

    def functional(self):
        return self

    def __call__(self, source):
        x = source.float()
        inv = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x * inv * self.weight.float()).to(torch.bfloat16)


class _W3RCpuRotary:
    def __init__(self, config, device):
        del config
        pair = torch.arange(32, dtype=torch.float32, device=device)
        self.frequencies = 1.0 / (10000.0 ** (2.0 * pair / 64.0))

    def apply(self, values, positions, *, compressed=False):
        del compressed
        angle = positions.to(torch.float32)[:, None] * self.frequencies[None, :]
        cos, sin = torch.cos(angle), torch.sin(angle)
        tail = values[:, -64:]
        a = tail[:, 0::2].float()
        b = tail[:, 1::2].float()
        rot_a = (a * cos - b * sin).to(values.dtype)
        rot_b = (a * sin + b * cos).to(values.dtype)
        rotated = torch.stack((rot_a, rot_b), dim=-1).reshape(values.shape[0], 64)
        values[:, -64:].copy_(rotated)


class _W3RCpuSwaWriter:
    def __init__(self, values, window, slots, *, page_size, kind, session=None, name="",
                 cache_format="deepseek_v41"):
        del values, slots, session, name, cache_format
        assert page_size == 128 and kind == "swa"
        self.window = window
        self.writes = []

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, values, slots):
        record_bytes = self.window.shape[-1] // 128
        assert record_bytes == 528
        pages = self.window.view(self.window.shape[0], 128, record_bytes)
        payload = torch.cat((values[:, :200], values[:, -64:]), dim=-1).contiguous().view(torch.uint8)
        assert payload.shape[1] == record_bytes
        written = []
        for row in range(values.shape[0]):
            slot = int(slots[row].item())
            if slot >= 0:
                pages[slot // 128, slot % 128].copy_(payload[row])
                written.append(slot)
        self.writes.append(tuple(written))


class _W3RRingPool:
    """DSpark draft window storage with per-state-row 128-slot records."""

    def __init__(self, *, state_slots=12, layers=3, sentinel=0x5A,
                 hidden=8, last_hidden_rows=4):
        self.state_slots = state_slots
        self.layers = layers
        self.sentinel = sentinel
        self._backing = torch.full(
            (layers, state_slots, 128 * 528), sentinel, dtype=torch.uint8
        )
        self.last_hidden = torch.zeros((last_hidden_rows, hidden), dtype=torch.bfloat16)

    def window(self, index, draft=False):
        assert draft is True
        return self._backing[index]

    def is_untouched(self, state_row):
        sentinel = torch.full((128 * 528,), self.sentinel, dtype=torch.uint8)
        return all(torch.equal(self._backing[layer, state_row], sentinel)
                   for layer in range(self.layers))


def _w3r_install_dspark_cpu_ops(monkeypatch):
    from hyperflare_recipes.components import dspark

    monkeypatch.setattr(dspark, "QuantizedProjection", _W3RCpuLinearProjection)
    monkeypatch.setattr(dspark, "PreparedRMSNorm", _W3RCpuRMSNorm)
    monkeypatch.setattr(dspark, "Rotary", _W3RCpuRotary)
    monkeypatch.setattr(dspark, "PreparedCompressedCacheWriter", _W3RCpuSwaWriter)
    return dspark


def _w3r_context_weights(*, hidden=_CFMLP_HIDDEN, aux_width=8, layers=3, seed=4101):
    from dataclasses import dataclass

    @dataclass
    class _LayerSpec:
        attention: dict
        engram: object = None
        residual: object = None

    generator = torch.Generator().manual_seed(seed)
    main_weight = (torch.randn((hidden, aux_width), generator=generator) * 0.2).to(torch.bfloat16)
    kv_weight = (torch.randn((512 * layers, hidden), generator=generator) * 0.2).to(torch.bfloat16)
    main_norm = torch.ones(hidden, dtype=torch.bfloat16)
    kv_norms = tuple(torch.ones(512, dtype=torch.bfloat16) for _ in range(layers))
    draft = SimpleNamespace(
        main_projection=main_weight,
        context_kv=kv_weight,
        main_norm=main_norm,
        layers=tuple(SimpleNamespace(attention={"kv_norm": norm}) for norm in kv_norms),
    )
    config = SimpleNamespace(
        decoder_start=1,
        sources=(),
        draft=SimpleNamespace(target_layers=()),
        text={
            "hidden_size": hidden,
            "rms_norm_eps": 1e-6,
            "compress_ratios": [1, 1],
            "vocab_size": 64,
        },
    )
    weights = SimpleNamespace(
        config=config,
        draft=draft,
        layers=(_LayerSpec(attention={}), _LayerSpec(attention={})),
        shard=SimpleNamespace(rank=0, world_size=1),
        embedding=torch.zeros((64, hidden), dtype=torch.bfloat16),
        residual={
            key: None
            for key in ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm.weight")
        },
        attention={},
    )
    return weights


def _w3r_install_bare_prepared_decoder(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import decoder as decoder_module

    class _FakeTableRequests:
        def __init__(self, *args, **kwargs):
            self.supports_split_publish = False
            self.layer_ids = ()
            self.operations = ()

    class _FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class _FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

    class _FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.index = index
            self.packing = packing

    class _FakeLayer:
        def __init__(self, index, layer, *args, **kwargs):
            self.index = index
            self.engram = None
            self.attention = SimpleNamespace(plans=lambda: ())
            self.attention_hc = SimpleNamespace()
            self.cr_mlp_1 = None

    class _FakeHostRowGather:
        def __init__(self, *args, **kwargs):
            pass

    class _FakeRotary:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(decoder_module, "PreparedTableRequests", _FakeTableRequests)
    monkeypatch.setattr(decoder_module, "PreparedEmbedding", _FakeEmbedding)
    monkeypatch.setattr(decoder_module, "AttentionIndices", _FakeIndices)
    monkeypatch.setattr(decoder_module, "PreparedDecoderBoundary", _FakeBoundary)
    monkeypatch.setattr(decoder_module, "PreparedLayer", _FakeLayer)
    monkeypatch.setattr(decoder_module, "Rotary", _FakeRotary)
    monkeypatch.setattr(decoder_module, "HostRowGather", _FakeHostRowGather)
    monkeypatch.setattr(decoder_module, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder_module, "_link_fused_mhc_layers", lambda layers: None)
    monkeypatch.setattr(decoder_module, "_link_cute_megakernel_post_norm_layers", lambda layers: None)
    monkeypatch.setattr(decoder_module, "configure_engram_side", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder_module, "mma_pad_layouts", lambda *args, **kwargs: ())
    monkeypatch.setattr(decoder_module, "persistent_mma_pads", lambda *args, **kwargs: ())

    def _fake_prepare_head(self, **kwargs):
        del kwargs
        self.compact_head = False
        self.head = None
        self.head_hidden = None
        self.local_logits = self.scratch.local_logits
        self.compact_logits = False
        self.use_certified_head = False

    monkeypatch.setattr(decoder_module.PreparedDecoder, "_prepare_head", _fake_prepare_head)
    allocated = []

    def _fake_scratch_allocate(tokens, *args, **kwargs):
        del args, kwargs
        allocated.append(tokens)
        return SimpleNamespace(
            embedding=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16),
            attention=SimpleNamespace(
                output=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16)
            ),
            attention_output=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16),
            attention_hc=SimpleNamespace(
                normalized=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16)
            ),
            residual=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16),
            hidden=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16),
            local_logits=torch.zeros((tokens, 16), dtype=torch.float32),
            logits=torch.zeros((tokens, 16), dtype=torch.float32),
        )

    monkeypatch.setattr(decoder_module.Scratch, "allocate", staticmethod(_fake_scratch_allocate))

    def _make_decoder(metadata, *, name):
        tokens = metadata.token_ids.numel()
        scratch = SimpleNamespace(
            embedding=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16),
            attention=SimpleNamespace(
                output=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16)
            ),
            attention_output=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16),
            attention_hc=SimpleNamespace(
                normalized=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16)
            ),
            residual=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16),
            hidden=torch.zeros((tokens, _CFMLP_HIDDEN), dtype=torch.bfloat16),
            local_logits=torch.zeros((tokens, 16), dtype=torch.float32),
            logits=torch.zeros((tokens, 16), dtype=torch.float32),
        )
        pool = SimpleNamespace(
            config=SimpleNamespace(
                text={
                    "compress_ratios": [1, 1],
                    "rms_norm_eps": 1e-6,
                    "hc_eps": 1e-6,
                    "hc_sinkhorn_iters": 20,
                    "vocab_size": 16,
                }
            ),
            pages={},
        )
        return decoder_module.PreparedDecoder(
            _w3r_context_weights(),
            None,
            scratch,
            metadata,
            pool,
            mode="prefill",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=None,
            name=name,
            workspace=None,
        )

    return _make_decoder, allocated


def test_wave3_1_w3r01_packed_ced_b4_prepared_generation_dspark_kv_ring_parity(monkeypatch):
    from dataclasses import dataclass

    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.paged_generation import PreparedGeneration
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix

    dspark = _w3r_install_dspark_cpu_ops(monkeypatch)
    make_decoder, allocated = _w3r_install_bare_prepared_decoder(monkeypatch)

    lengths = [256, 128, 0, 0]
    starts = [0, 96, 0, 0]
    state_rows = [5, 2, 7, 9]
    vocab = 64
    packed = _pb_make_packed_source(
        lengths, starts, vocab=vocab, state_rows=state_rows, capacity=1024
    )
    # WARMIND steering applies to active requests 0 and 1, zero on inactive 2 and 3.
    packed.steering_scale.zero_()
    packed.steering_scale[:256, 0] = 0.75
    packed.steering_scale[256:384, 0] = 0.25
    assert packed.positions.numel() == 1024
    assert (packed.token_ids[:384] >= 1).all() and (packed.token_ids[:384] < vocab).all()
    for req_index in range(2):
        req_tokens = packed.token_ids[
            int(packed.query_start_loc[req_index]):int(packed.query_start_loc[req_index + 1])
        ]
        assert torch.unique(req_tokens).numel() > 1
    assert float(packed.steering_scale[384:].abs().sum().item()) == 0.0

    suffix = PreparedDecoderSuffix(packed).begin(packed)
    assert suffix.metadata.lengths.tolist() == [128, 128, 0, 0]
    assert suffix.metadata.starts.tolist() == [128, 96, 0, 0]
    assert suffix.metadata.state_rows.tolist() == state_rows
    assert suffix.metadata.positions.numel() == 512
    assert suffix.metadata.positions[:128].tolist() == list(range(128, 256))
    assert suffix.metadata.positions[128:256].tolist() == list(range(96, 224))
    assert suffix.metadata.positions[256:].eq(-1).all()
    assert torch.all(suffix.metadata.steering_scale[:128] == 0.75)
    assert torch.all(suffix.metadata.steering_scale[128:256] == 0.25)
    assert suffix.metadata.steering_scale[256:].eq(0).all()

    decoder_b4 = make_decoder(packed, name="packed-ced-b4")
    assert decoder_b4.suffix_batch_rows == 4
    assert decoder_b4.context_metadata is not None
    context_metadata = decoder_b4.context_metadata
    assert context_metadata.positions.numel() == 4 * 128 == 512
    assert context_metadata.token_ids.numel() == 512
    assert context_metadata.starts.numel() == 4
    resolved = decoder_b4.resolve_context_metadata(packed)
    assert resolved is not context_metadata
    assert resolved.lengths.tolist() == [128, 128, 0, 0]
    assert resolved.starts.tolist() == [128, 96, 0, 0]
    assert resolved.state_rows.tolist() == state_rows
    assert resolved.positions.numel() == 512
    assert resolved.positions[:128].tolist() == list(range(128, 256))
    assert resolved.positions[128:256].tolist() == list(range(96, 224))
    assert resolved.positions[256:].eq(-1).all()
    assert torch.equal(resolved.token_ids[:256], suffix.metadata.token_ids[:256])
    assert torch.all(resolved.steering_scale[:128] == 0.75)
    assert torch.all(resolved.steering_scale[128:256] == 0.25)
    assert resolved.steering_scale[256:].eq(0).all()
    assert suffix.metadata.positions.numel() == 512
    assert decoder_b4.output_metadata is context_metadata

    # B = 1 keeps Wave 4 RC compact=True metadata handling untouched.
    solo_b1_meta = _pb_make_packed_source(
        [256], [0], vocab=vocab, state_rows=[5], capacity=384, steering=True
    )
    decoder_b1 = make_decoder(solo_b1_meta, name="packed-ced-b1")
    assert decoder_b1.packing is not None and decoder_b1.packing.batch == 1
    assert decoder_b1.suffix_batch_rows == 1
    assert decoder_b1.context_metadata is None
    assert decoder_b1.resolve_context_metadata(solo_b1_meta) is solo_b1_meta
    assert decoder_b1.packing.begin(solo_b1_meta).metadata.positions.numel() == 128

    # Deterministic auxiliary (512 rows over the compacted suffix metadata).
    row_positions = resolved.positions.clamp_min(0).to(torch.float32)
    row_steering = resolved.steering_scale[:, 0]
    channel = (torch.arange(8, dtype=torch.float32) + 1.0) * 0.013
    packed_aux = torch.sin(
        row_positions[:, None] * channel[None, :] * 0.11
        + row_steering[:, None] * (torch.arange(8, dtype=torch.float32) + 1.0) * 0.17
        + resolved.token_ids.to(torch.float32)[:, None] * 0.001
    ).to(torch.bfloat16)
    assert packed_aux.shape == (512, 8)

    # Run the real PreparedGeneration with a real PreparedContext CPU commit.
    decoder_module = __import__(
        "hyperflare_recipes.recipes.deepseek41.decoder", fromlist=["PreparedDecoder"]
    )
    decoder_calls = []
    completion = SimpleNamespace()

    class _FakeSampling:
        def __init__(self, logits, *args, **kwargs):
            del logits, args, kwargs
            self.prepared = False
            self.functional_done = False
            self.run_calls = []

        def prepare(self):
            self.prepared = True

        def functional(self, *, session=None, dynamic_inputs=False):
            del session, dynamic_inputs
            self.functional_done = True
            return self

        def run(self, logits):
            self.run_calls.append(logits)

        def record_completion(self):
            pass

    monkeypatch.setattr(
        __import__("hyperflare_recipes.components.paged_generation", fromlist=["x"]),
        "PreparedSampling",
        _FakeSampling,
    )
    paged_generation_module = __import__(
        "hyperflare_recipes.components.paged_generation", fromlist=["x"]
    )
    monkeypatch.setattr(
        paged_generation_module,
        "prepare_sampling_broadcast",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        paged_generation_module,
        "publish_single_token_grammar_proposals",
        lambda *args, **kwargs: None,
    )
    hidden_calls = []

    def _fake_save_hidden(hidden, destination, slots, active):
        hidden_calls.append((hidden, destination, slots.clone(), active.clone()))

    monkeypatch.setattr(paged_generation_module, "save_hidden", _fake_save_hidden)

    def _fake_decoder_call(self, metadata, **kwargs):
        del kwargs
        decoder_calls.append(metadata)
        hidden = torch.zeros((512, 4), dtype=torch.bfloat16)
        logits = metadata.lengths.to(torch.float32).reshape(1, 4)
        return hidden, logits, packed_aux, None

    monkeypatch.setattr(decoder_module.PreparedDecoder, "__call__", _fake_decoder_call)

    context_factory_calls = []

    class _RecordingPreparedContext(dspark.PreparedContext):
        def __init__(self, weights, auxiliary, metadata, pool, **kwargs):
            super().__init__(weights, auxiliary, metadata, pool, **kwargs)
            self.ctor_metadata = metadata
            self.ctor_auxiliary = auxiliary
            self.call_args = None

        def __call__(self, auxiliary, counts, metadata, **kwargs):
            self.call_args = (auxiliary, counts, metadata)
            return super().__call__(auxiliary, counts, metadata, **kwargs)

    def _context_factory(weights, auxiliary, metadata, pool, *, session=None,
                         name="", workspace=None):
        context_factory_calls.append((weights, auxiliary, metadata, pool))
        return _RecordingPreparedContext(
            weights, auxiliary, metadata, pool,
            session=session, name=name, workspace=workspace, compact_prefill=True,
        )

    @dataclass
    class _Batch:
        metadata: object
        rows: int
        inputs: object
        requests: object
        validation_input: torch.Tensor
        validation_sum: torch.Tensor

        def validate(self):
            return self.validation_input.clone(), torch.ones((self.rows,), dtype=torch.bool)

        def begin(self, totals, *, present):
            del totals, present
            return self.metadata

        def finish(self, metadata):
            self.finish_metadata = metadata

        def functional(self):
            pass

    decoder_b4.weights = _w3r_context_weights()
    decoder_b4.auxiliary = packed_aux
    ring_pool = _W3RRingPool(state_slots=12, layers=3, sentinel=0x5A)
    decoder_b4.pool = ring_pool
    batch_inputs = SimpleNamespace(
        row_slot_ids=torch.arange(4, dtype=torch.int32),
        row_generations=torch.full((4,), 5, dtype=torch.int64),
        live_rows=torch.tensor([2], dtype=torch.int32),
        sample_enabled=torch.ones(4, dtype=torch.int32),
    )
    requests = _pb_copy_state(4, 64)
    batch = _Batch(
        packed, 4, batch_inputs, requests,
        torch.zeros((1, 8), dtype=torch.bfloat16),
        torch.zeros((1, 8), dtype=torch.bfloat16),
    )
    generation = PreparedGeneration(
        decoder_b4,
        batch,
        SimpleNamespace(requested=None),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int64),
        runtime=None,
        coordinator=None,
        session=None,
        name="ced-b4",
        workspace=None,
        context_factory=_context_factory,
    )
    assert len(context_factory_calls) == 1
    ctor_weights, ctor_auxiliary, ctor_metadata, ctor_pool = context_factory_calls[0]
    assert ctor_weights is decoder_b4.weights
    assert ctor_auxiliary is packed_aux and ctor_auxiliary.shape[0] == 512
    assert ctor_metadata is context_metadata
    assert ctor_metadata.positions.numel() == 512
    assert ctor_metadata is not packed and packed.positions.numel() == 1024
    assert ctor_pool is ring_pool
    assert isinstance(generation.context, _RecordingPreparedContext)
    assert generation.context.ctor_metadata is context_metadata
    assert generation.context.ctor_auxiliary is packed_aux
    assert decoder_calls == []
    assert hidden_calls == []

    generation()

    assert len(decoder_calls) == 1 and decoder_calls[0] is packed
    assert decoder_calls[0].lengths.tolist() == [256, 128, 0, 0]
    assert decoder_calls[0].positions.numel() == 1024
    assert batch.finish_metadata is packed
    assert batch.finish_metadata.lengths.tolist() == [256, 128, 0, 0]
    assert batch.finish_metadata.positions.numel() == 1024
    assert len(hidden_calls) == 1
    saved_hidden, saved_dest, saved_slots, saved_active = hidden_calls[0]
    assert saved_hidden.shape == (512, 4)
    assert saved_dest is ring_pool.last_hidden
    assert saved_slots.tolist() == state_rows
    assert saved_active.tolist() == [True, True, False, False]
    assert len(generation.completion.run_calls) == 1
    assert torch.equal(
        generation.completion.run_calls[0],
        torch.tensor([[256.0, 128.0, 0.0, 0.0]], dtype=torch.float32),
    )
    assert generation.context.call_args is not None
    call_auxiliary, call_counts, call_metadata = generation.context.call_args
    assert call_auxiliary is packed_aux
    assert call_counts.tolist() == [128, 128, 0, 0]
    assert call_metadata is not context_metadata
    assert call_metadata.lengths.tolist() == [128, 128, 0, 0]
    assert call_metadata.starts.tolist() == [128, 96, 0, 0]
    assert call_metadata.positions.numel() == 512
    assert torch.equal(call_metadata.positions, resolved.positions)
    assert torch.equal(call_metadata.steering_scale, resolved.steering_scale)

    # Solo B = 1 compact PreparedContext runs match packed ring contents bit-for-bit.
    solo_pools = []
    for index in (0, 1):
        solo_meta = _pb_make_solo_source(packed, lengths, starts, index)
        assert solo_meta.positions.numel() > 128  # Wave 4 RC compact preparation
        aux_slice = packed_aux[index * 128:(index + 1) * 128]
        assert aux_slice.shape == (128, 8)
        solo_pool = _W3RRingPool(state_slots=12, layers=3, sentinel=0x5A)
        solo_ctx = dspark.PreparedContext(
            _w3r_context_weights(),
            aux_slice,
            solo_meta,
            solo_pool,
            session=None,
            name=f"ced-solo-{index}",
            workspace=None,
            compact_prefill=True,
        )
        assert solo_ctx.compact is True
        solo_ctx(aux_slice, solo_meta.lengths, solo_meta)
        solo_pools.append(solo_pool)

    for layer in range(3):
        packed_window = ring_pool.window(layer, draft=True)
        for state_row, solo_pool in ((5, solo_pools[0]), (2, solo_pools[1])):
            solo_window = solo_pool.window(layer, draft=True)
            assert torch.equal(
                packed_window[state_row].view(torch.uint8),
                solo_window[state_row].view(torch.uint8),
            ), (layer, state_row)
            sentinel_row = torch.full_like(packed_window[state_row], 0x5A)
            assert not torch.equal(packed_window[state_row], sentinel_row)
        for untouched_row in (0, 1, 3, 4, 6, 7, 8, 9, 10, 11):
            assert ring_pool.is_untouched(untouched_row), (layer, untouched_row)


def test_wave3_1_w3r02_w3r06_w3r07_coupled_missing_logits_and_wrap_staged_exclusions(monkeypatch):
    from types import SimpleNamespace

    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from hyperflare_recipes.recipes.deepseek41 import staged
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
        DeepSeek41TP3Policy,
        PrefillSchedulePolicy,
    )

    # W3R-02: functional() drops stale preparation logits and run() requires live logits.
    class _FakePreparedTriton:
        def __init__(self, kernel, args, grid, **options):
            self.kernel = kernel
            self.compiled = None
            self.args = tuple(args)
            self.grid = grid
            self.options = options

    def _fake_prepare_triton(kernel, args, grid, **options):
        return _FakePreparedTriton(kernel, args, grid, **options)

    monkeypatch.setattr(vs, "prepare_triton", _fake_prepare_triton)

    b, w, local = 1, 3, 64
    state = _pb_copy_state(4, local)
    state.generation[0] = 5
    state.status[0] = 1
    _pb_set_params(state, 0, temp=1.0, top_p=1.0, min_p=0.0, repeat=1.0, top_k=-1)
    rng = SpeculativeRngState.allocate(torch.device("cpu"), capacity=4)
    rng.generation[0] = 5
    target_probs = torch.full((b, w, local), 1.0 / local, dtype=torch.float32)
    draft_probs = torch.full((b, w - 1, local), 1.0 / local, dtype=torch.float32)
    drafts = torch.zeros((b, w - 1), dtype=torch.int64)
    draft_valid = torch.ones((b, w - 1), dtype=torch.bool)
    target_valid = torch.ones((b, w), dtype=torch.bool)
    slots = torch.tensor([0], dtype=torch.int32)
    generations = torch.tensor([5], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    prep_raw = torch.randn((b, w, local), dtype=torch.float32).contiguous()
    verify = vs.PreparedVocabularyBlockVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        slots,
        generations,
        live_rows,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name="w3r02-verify",
        rng=rng,
        draft_valid=draft_valid,
        target_valid=target_valid,
        coupled_gumbel=True,
        raw_target_logits=prep_raw,
    )
    assert verify.raw_target_logits is prep_raw
    assert verify._coupled_raw_prepare is not None
    assert getattr(verify, "_coupled_raw_default", None) is None
    verify.prepare()
    verify.functional(session=None)
    assert verify.raw_target_logits is None
    assert verify._coupled_raw_prepare is None
    assert verify._coupled_raw_default is None
    with pytest.raises(ValueError, match="live raw_target_logits"):
        verify.run(
            draft_probs,
            drafts,
            target_probs,
            draft_valid,
            target_valid,
            raw_target_logits=None,
        )

    # W3R-02/06/07: staged compilation leaves coupled/copy/packed and B=4 graphs alone.
    policy = replace(
        DeepSeek41TP3Policy(
            world_size=4,
            prefill_chunk_size=4096,
            row_shard_prefill=False,
            row_shard_attention=False,
        ),
        prefill=replace(PrefillSchedulePolicy(), staged_compile=True),
    )
    assert policy.prefill.staged_compile is True

    created = []

    def _fake_wrapper_init(self, forward, *, name, policy=None):
        created.append((type(self).__name__, forward, name, policy))
        self.forward = forward
        self.staged_name = name
        self._policy = policy

    for wrapper_cls in (
        staged.StagedPackedSpeculativeForward,
        staged.StagedParallelDraftForward,
        staged.StagedNonDmaGenerationForward,
    ):
        monkeypatch.setattr(wrapper_cls, "__init__", _fake_wrapper_init)

    def _packed_round():
        obj = object.__new__(staged.PreparedPackedSpeculativeRound)
        obj.target = SimpleNamespace(decoder=SimpleNamespace())
        obj.source = SimpleNamespace()
        return obj

    def _parallel_round():
        obj = object.__new__(staged.PreparedParallelDraftRound)
        obj.proposal_only = False
        obj.decoder = SimpleNamespace()
        obj.sparse_verification = False
        obj.coupled_gumbel = False
        obj.copy_drafting = False
        obj.copy_only = False
        obj.generate_proposals = True
        return obj

    def _generation(*, suffix_batch_rows=1, packing_batch=1, batch_rows=1):
        obj = object.__new__(staged.PreparedGeneration)
        obj.decoder = SimpleNamespace(
            scoring=None,
            _offload_runtime=None,
            dfly2_indices=False,
            row_shard_roce=False,
            row_shard_dma=False,
            encoder_only=False,
            packing=SimpleNamespace(batch=packing_batch),
            suffix_batch_rows=suffix_batch_rows,
        )
        obj.batch = SimpleNamespace(rows=batch_rows)
        return obj

    baseline_packed = _packed_round()
    wrapped = staged.wrap_staged_forward(
        baseline_packed, kind="speculative", name="packed-base", policy=policy
    )
    assert isinstance(wrapped, staged.StagedPackedSpeculativeForward)
    assert created[-1][0] == "StagedPackedSpeculativeForward"
    assert created[-1][1] is baseline_packed

    baseline_parallel = _parallel_round()
    wrapped = staged.wrap_staged_forward(
        baseline_parallel, kind="speculative", name="parallel-base", policy=policy
    )
    assert isinstance(wrapped, staged.StagedParallelDraftForward)
    assert created[-1][0] == "StagedParallelDraftForward"
    assert created[-1][1] is baseline_parallel

    baseline_generation = _generation()
    wrapped = staged.wrap_staged_forward(
        baseline_generation, kind="prefill", name="gen-base", policy=policy
    )
    assert isinstance(wrapped, staged.StagedNonDmaGenerationForward)
    assert created[-1][0] == "StagedNonDmaGenerationForward"
    assert created[-1][1] is baseline_generation

    created_before = len(created)
    for subject_name in ("forward", "target", "source"):
        for attribute in ("coupled_gumbel", "copy_drafting", "copy_only"):
            candidate = _packed_round()
            subject = (
                candidate if subject_name == "forward" else getattr(candidate, subject_name)
            )
            setattr(subject, attribute, True)
            result = staged.wrap_staged_forward(
                candidate,
                kind="speculative",
                name=f"packed-{subject_name}-{attribute}",
                policy=policy,
            )
            assert result is candidate, (subject_name, attribute)

    for attribute, value in (
        ("coupled_gumbel", True),
        ("copy_drafting", True),
        ("copy_only", True),
        ("generate_proposals", False),
    ):
        candidate = _parallel_round()
        setattr(candidate, attribute, value)
        result = staged.wrap_staged_forward(
            candidate, kind="speculative", name=f"parallel-{attribute}", policy=policy
        )
        assert result is candidate, attribute

    for trigger in (
        {"suffix_batch_rows": 4},
        {"packing_batch": 4},
        {"batch_rows": 4},
    ):
        for kind in ("prefill", "decode", "terminal_prefill"):
            candidate = _generation(**trigger)
            result = staged.wrap_staged_forward(
                candidate, kind=kind, name=f"gen-{kind}-{trigger}", policy=policy
            )
            assert result is candidate, (kind, trigger)
    assert len(created) == created_before


def test_wave3_1_w3r03_w3r04_real_prepared_all_gather_channel_widths_and_slab(monkeypatch):
    from types import SimpleNamespace

    from b12x.comm import pcie
    from hyperflare_recipes.components import collectives
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    query_calls = []

    class _FakePlan:
        def request(self, *, name, prepare_call, collective=None, **kwargs):
            del prepare_call, kwargs
            return SimpleNamespace(name=name, collective=collective)

    def _fake_query_from_runtime(runtime, *, surface, call):
        query_calls.append(
            (
                runtime,
                surface,
                tuple(call["local_input"].shape),
                tuple(call["out"].shape),
            )
        )
        return SimpleNamespace(runtime=runtime, surface=surface, call=call)

    def _fake_plan(query, *, runtime):
        assert query.runtime is runtime
        return _FakePlan()

    monkeypatch.setattr(pcie, "query_from_runtime", _fake_query_from_runtime)
    monkeypatch.setattr(pcie, "plan", _fake_plan)
    monkeypatch.setattr(collectives, "declare", lambda *args, **kwargs: None)
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: (0, 1, 2, 3))

    def _runtime(*, heads_per_rank, max_batch_size=1024, world=4):
        return SimpleNamespace(
            world_size=world,
            device=torch.device("cpu"),
            max_batch_size=max_batch_size,
            heads_per_rank=heads_per_rank,
            query_head_dim=64,
            total_heads=world * heads_per_rank,
            exchange_group=object(),
        )

    # W3R-03: coupled summaries transport 32 FP32 words as 64 BF16 columns per rank.
    assert vs.COUPLED_SUMMARY_WORDS == 32
    sampling_runtime = _runtime(heads_per_rank=1)
    b_geom, w_geom = 1, 4
    rows = b_geom * w_geom
    coupled_summary = torch.zeros(
        (b_geom * w_geom, vs.COUPLED_SUMMARY_WORDS), dtype=torch.float32
    )
    coupled_gathered = torch.empty(
        (rows, vs.COUPLED_SUMMARY_WORDS * sampling_runtime.world_size),
        dtype=torch.float32,
    )
    assert tuple(coupled_summary.shape) == (b_geom * w_geom, 32)
    assert tuple(coupled_summary.view(torch.bfloat16).shape) == (rows, 64)
    assert tuple(coupled_gathered.view(torch.bfloat16).shape) == (rows, 64 * 4)
    assert coupled_summary.view(torch.bfloat16).shape[1] == (
        sampling_runtime.heads_per_rank * sampling_runtime.query_head_dim
    )
    gather = collectives.PreparedAllGather(
        coupled_summary,
        coupled_gathered,
        runtime=sampling_runtime,
        session=None,
        coordinator=None,
        name="sampling.coupled_summary",
    )
    assert gather.runtime is sampling_runtime
    assert query_calls[-1][0] is sampling_runtime
    assert query_calls[-1][2] == (rows, 1, 64)
    assert query_calls[-1][3] == (rows, 4, 64)
    wrong_runtime = _runtime(heads_per_rank=2)
    with pytest.raises(ValueError, match="collective channel"):
        collectives.PreparedAllGather(
            coupled_summary,
            coupled_gathered.clone(),
            runtime=wrong_runtime,
            session=None,
            coordinator=None,
            name="sampling.coupled_summary.wrong",
        )

    # Wide verification channels: summary words 64/128/256 -> 128/256/512 BF16 cols.
    expected_widths = {16: (64, 2), 32: (128, 4), 64: (256, 8)}
    for width in (16, 32, 64):
        summary_words, expected_heads = expected_widths[width]
        assert vs.verification_summary_words(width) == summary_words
        verify_runtime = _runtime(heads_per_rank=expected_heads)
        coupled_runtime = _runtime(heads_per_rank=1)
        assert verify_runtime.heads_per_rank * 64 == summary_words * 2
        assert coupled_runtime.heads_per_rank * 64 == vs.COUPLED_SUMMARY_WORDS * 2
        local = 64
        world = verify_runtime.world_size
        state = _pb_copy_state(4, local * world)
        state.generation[0] = 5
        state.status[0] = 1
        state.seed[0] = 101
        rng = SpeculativeRngState.allocate(torch.device("cpu"), capacity=4)
        rng.generation[0] = 5
        target_probs = torch.zeros((1, width, local), dtype=torch.float32)
        draft_probs = torch.zeros((1, width - 1, local), dtype=torch.float32)
        drafts = torch.zeros((1, width - 1), dtype=torch.int64)
        draft_valid = torch.ones((1, width - 1), dtype=torch.bool)
        target_valid = torch.ones((1, width), dtype=torch.bool)
        verify = vs.PreparedVocabularyBlockVerification(
            draft_probs,
            drafts,
            target_probs,
            state,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
            start=0,
            runtime=verify_runtime,
            coupled_runtime=coupled_runtime,
            session=None,
            coordinator=None,
            name=f"verify-w{width}",
            rng=rng,
            draft_valid=draft_valid,
            target_valid=target_valid,
            coupled_gumbel=True,
        )
        assert verify.selected_gather.runtime is verify_runtime
        assert verify.residual_gather.runtime is verify_runtime
        assert verify.coupled_gather.runtime is coupled_runtime
        assert verify.selected_gather.runtime is not coupled_runtime
        assert tuple(verify.scratch["coupled_summary"].shape) == (width, 32)
        assert verify.scratch["coupled_summary"].dtype == torch.float32
        assert verify.scratch["coupled_summary"].view(torch.bfloat16).shape[1] == 64
        assert tuple(verify.scratch["selected_summary"].shape) == (1, summary_words)
        assert tuple(verify.scratch["residual_summary"].shape) == (width, summary_words)
        assert verify.scratch["selected_summary"].view(torch.bfloat16).shape[1] == (
            verify_runtime.heads_per_rank * 64
        )
        assert verify.scratch["residual_summary"].view(torch.bfloat16).shape[1] == (
            verify_runtime.heads_per_rank * 64
        )
        selected_call, residual_call, coupled_call = query_calls[-3:]
        assert selected_call[0] is verify_runtime
        assert selected_call[2] == (1, expected_heads, 64)
        assert selected_call[3] == (1, world * expected_heads, 64)
        assert residual_call[0] is verify_runtime
        assert residual_call[2] == (width, expected_heads, 64)
        assert residual_call[3] == (width, world * expected_heads, 64)
        assert coupled_call[0] is coupled_runtime
        assert coupled_call[2] == (width, 1, 64)
        assert coupled_call[3] == (width, world, 64)
        assert coupled_call[0] is not residual_call[0]

    # W3R-04: copy-drafting slab growth accounts for all wide verification channels.
    policy = SimpleNamespace(
        memory=SimpleNamespace(trim_vocab_gather=True, skip_draft_vocab_gather=True),
        prefill=SimpleNamespace(defer_cr_mlp1_mode="off", row_shard_weights=None),
        decode=SimpleNamespace(
            use_cute_megakernel=True,
            cute_megakernel_full_layer=True,
            cute_megakernel_max_rows=8,
        ),
    )
    monkeypatch.setattr(bootstrap, "_push_v2_inbox_aligned_bytes", lambda pol, w: 0)

    def _slab_config(widths):
        return SimpleNamespace(
            policy=policy,
            vocabulary_parallel_sampling=True,
            dspark=True,
            mtp_only=False,
            is_dfly2=False,
            batch_capacities=(1, 2, 4, 8),
            devices=(0,) * 8,
            request_capacity=8,
            draft_block_size=8,
            decode_tokens=64,
            packed_prefill_max_tokens=128,
            row_shard_attention=False,
            prefill_chunk_size=512,
            copy_drafting=bool(widths),
            copy_draft_widths=tuple(widths),
        )

    world = 8
    samples = 64
    base_bytes = bootstrap._small_peer_slab_bytes(_slab_config(()), samples, world)
    full_widths = (16, 32, 64)
    copy_bytes = bootstrap._small_peer_slab_bytes(
        _slab_config(full_widths), samples, world
    )
    assert base_bytes % (2 << 20) == 0
    assert copy_bytes % (2 << 20) == 0
    assert copy_bytes > base_bytes
    for widths in ((16,), (32,), (64,)):
        single_bytes = bootstrap._small_peer_slab_bytes(_slab_config(widths), samples, world)
        assert single_bytes % (2 << 20) == 0
        assert single_bytes > base_bytes
    for widths in ((16, 32), (16, 64), (32, 64)):
        pair_bytes = bootstrap._small_peer_slab_bytes(_slab_config(widths), samples, world)
        assert pair_bytes % (2 << 20) == 0
        assert copy_bytes > pair_bytes > base_bytes


def _w3r_finalize_config(**overrides):
    values = dict(
        context=4096,
        prefill_chunk_size=4096,
        image_concurrency=0,
        dspark=True,
        devices=(0,),
        expert_scale_compression=None,
        mla_compute_mode="auto",
        row_shard_prefill=False,
        row_shard_attention=False,
        packed_prefill=False,
        packed_prefill_shapes=(),
        speculative_method="dspark",
        draft_body_quantization=None,
        draft_head_quantization=None,
        markov_head_quantization=None,
        prefill_capacities=(),
        headroom_bytes=0,
        compile_decoder=False,
        draft_prefix_selection=None,
        max_active=2,
        draft_tokens=5,
        speculative_widths=(1, 2, 4, 6),
        speculative_token_capacity=8,
        speculative_fixed_width=None,
        speculative_shapes=(),
        packed_speculative_shapes=(),
        speculative_graph_budget=0,
        copy_drafting=False,
        copy_draft_widths=(),
        coupled_gumbel_speculation=False,
        coupled_gumbel_draft_temperature=0.8,
        confidence_mlp_path=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _w3r_finalize_model(
    monkeypatch,
    tmp_path,
    config,
    *,
    weights_draft=None,
    confidence_mlp_sha256=None,
    verification_sampling_collectives=(),
):
    import contextlib

    from hyperflare_recipes.components import mxfp4_indexer
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1 << 30, 2 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(
        bootstrap, "guard_cuda_backing", lambda *args, **kwargs: contextlib.nullcontext()
    )
    monkeypatch.setattr(bootstrap, "release_unused", lambda: None)
    monkeypatch.setattr(bootstrap, "verified_file_asset", lambda path: {"path": str(path)})
    monkeypatch.setattr(
        bootstrap, "prepare_frontend", lambda *args, **kwargs: {"eos_token_ids": [1]}
    )
    monkeypatch.setattr(bootstrap, "prepare_contract", lambda *args, **kwargs: {"graphs": []})
    monkeypatch.setattr(bootstrap, "declare_weights", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "storage_ranges", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        mxfp4_indexer, "dsa_merge_state_zero_ranges", lambda device=None: ()
    )

    class _Model:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.server_config = dict(kwargs["server_config"])
            self.memory_report = dict(kwargs["memory_report"])
            self.resources = tuple(kwargs["resources"])
            self.close_resources = tuple(kwargs["close_resources"])

    monkeypatch.setattr(bootstrap, "PreparedModel", _Model)

    class _Session:
        def __init__(self):
            self.frozen = False

        def freeze(self):
            self.frozen = True

    tables = SimpleNamespace(
        sources=(),
        buffers=lambda: (),
        events=lambda: (),
        resident_catalog=lambda: {},
        partition=lambda ordinal, rank: SimpleNamespace(rows=0),
    )
    tiered = SimpleNamespace(
        zero_ranges=lambda: (),
        resources=lambda: (),
        close_resources=lambda: (),
    )
    pool = SimpleNamespace(
        clear_for_preparation=lambda: None,
        backing=SimpleNamespace(nbytes=1024),
        memory_capacity=(SimpleNamespace(item=lambda: 1),),
    )
    weights = SimpleNamespace(
        allocated_bytes=0,
        steering=None,
        replicated_attention=None,
        embedding_host_region=None,
        vision_host_region=None,
        draft=weights_draft,
    )
    completion = SimpleNamespace(nbytes=512, zero_ranges=lambda: ())
    l2_closer = object()
    l2_prefetch_guard = SimpleNamespace(
        build_closer=lambda: l2_closer, router_closer=None
    )
    session = _Session()
    return bootstrap._finalize_prepared_rank_model(
        l2_prefetch_guard=l2_prefetch_guard,
        config=config,
        rank=0,
        shard=SimpleNamespace(world_size=1, rank=0),
        group=None,
        device=torch.device("cpu"),
        snapshot=SimpleNamespace(name="snapshot"),
        metadata_path=tmp_path,
        session=session,
        backing=(),
        pool=pool,
        graphs={},
        compiled={},
        tiered_export={},
        repack_resources=(),
        repack_scratch=None,
        buffers={},
        signatures={},
        forwards={},
        requests=SimpleNamespace(pending_token=object()),
        identity="identity",
        pages=4,
        state_rows=2,
        snapshots=1,
        vision_state=None,
        vision_inputs=None,
        vision_prefill=None,
        feature_pool=None,
        extra_host_regions=[],
        tables=tables,
        has_steering=False,
        weights=weights,
        catalog_bytes={},
        load_engram_full=False,
        sharded_embedding=False,
        use_vp_sampling=False,
        layout=SimpleNamespace(row_bytes=256),
        bytes_per_page=1024,
        completion=completion,
        arena=SimpleNamespace(nbytes=2048),
        tuning={},
        scoring=None,
        policy=None,
        admission=object(),
        commands=object(),
        inputs=object(),
        collective=None,
        prefill_collective=None,
        vocabulary_collective=None,
        draft_vocabulary_collective=None,
        result_collective=None,
        sampling_collective=None,
        logprob_collective=None,
        kv_collective=None,
        context_collective=None,
        embedding_collective=None,
        small_peer_slab=None,
        push_v2_inbox=None,
        coordinator=None,
        speculation=None,
        confidence=None,
        grammar_delivery=None,
        h24_split_arrive=None,
        shared_mxfp8_head=False,
        packed_shapes=(),
        stream=object(),
        graph_pool=object(),
        tiered=tiered,
        confidence_mlp_sha256=confidence_mlp_sha256,
        verification_sampling_collectives=verification_sampling_collectives,
    )


def test_wave3_1_w3r05_exported_speculative_widths_and_capacity_union(monkeypatch, tmp_path):
    collectives = (object(), object())
    copy_config = _w3r_finalize_config(
        copy_drafting=True,
        copy_draft_widths=(16, 32, 64),
    )
    assert copy_config.draft_tokens == 5
    assert copy_config.speculative_widths == (1, 2, 4, 6)
    assert copy_config.max_active == 2
    assert copy_config.speculative_token_capacity < 64
    model = _w3r_finalize_model(
        monkeypatch,
        tmp_path,
        copy_config,
        verification_sampling_collectives=collectives,
    )
    assert model.server_config["speculative_widths"] == (1, 2, 4, 6, 16, 32, 64)
    assert model.server_config["speculative_token_capacity"] >= 64
    assert copy_config.draft_tokens == 5
    assert copy_config.speculative_widths == (1, 2, 4, 6)
    assert model.memory_report["copy_drafting"] is True
    assert model.memory_report["copy_draft_widths"] == (16, 32, 64)
    allowed_server_keys = {
        "model_id", "identity", "model_contract", "max_sequence_tokens",
        "prefill_chunk_size", "pages", "state_rows", "snapshots", "page_tokens",
        "speculative_widths", "speculative_fixed_width", "speculative_proposal_source",
        "max_new_tokens", "max_active", "served_names", "reserve_bytes",
        "queue_capacity", "frontend_workers", "max_body_bytes", "context_hint",
        "capacity_hint", "speculative_token_capacity", "decode_weight_bytes",
        # Popped by heliopause/src/export/binding.rs::serving_metadata before ServingContract parse:
        "assets", "sampling_defaults", "frontend", "preparation_manifest", "rebuild_manifest",
    }
    assert set(model.server_config) <= allowed_server_keys
    for collective in collectives:
        assert any(resource is collective for resource in model.resources)
        assert any(resource is collective for resource in model.close_resources)

    plain_config = _w3r_finalize_config(copy_drafting=False, copy_draft_widths=())
    plain_model = _w3r_finalize_model(monkeypatch, tmp_path, plain_config)
    assert plain_model.server_config["speculative_widths"] == (1, 2, 4, 6)
    assert plain_model.server_config["speculative_token_capacity"] == 8
    assert plain_model.memory_report["copy_drafting"] is False
    assert plain_model.memory_report["copy_draft_widths"] == ()
    assert set(plain_model.server_config) <= allowed_server_keys


def test_wave3_1_w3r08_cfmlp_poisoned_scratch_active_depth_rank_determinism(monkeypatch, tmp_path):
    import inspect

    from hyperflare_recipes.components import embedding as emb_mod
    from hyperflare_recipes.components import split_draft as sd

    batch, depth, world = 3, 5, 4
    summary_words = 32
    active_depth = torch.tensor([2, 5, 0], dtype=torch.int32)
    gated = torch.arange(depth)[None, :] >= active_depth[:, None]
    active = ~gated
    assert gated.tolist() == [
        [False, False, True, True, True],
        [False, False, False, False, False],
        [True, True, True, True, True],
    ]

    base_summary = torch.zeros((depth, batch, world * summary_words), dtype=torch.float32)
    for b in range(batch):
        for j in range(depth):
            if bool(active[b, j]):
                for rank in range(world):
                    base = rank * summary_words
                    top = 1.5 + 0.25 * rank + 0.1 * j - 0.05 * b
                    base_summary[j, b, base + 0] = top
                    base_summary[j, b, base + 1] = 0.75 + 0.2 * rank + 0.03 * j
                    base_summary[j, b, base + 6] = top - 0.5 - 0.05 * rank
    summary_clean = base_summary.clone()
    summary_a = base_summary.clone()
    summary_b = base_summary.clone()
    gated_summary = gated.transpose(0, 1)[:, :, None].expand(
        depth, batch, world * summary_words
    )
    gated_indices = torch.nonzero(gated_summary, as_tuple=False)
    poison_summary = (float("nan"), float("inf"), 1e20, -1e20)
    alternate_summary = (42.0, -7.5, 3.25, -100.0)
    for slots, values, target in (
        (gated_indices, poison_summary, summary_a),
        (gated_indices, alternate_summary, summary_b),
    ):
        for offset, value in enumerate(values):
            selected = slots[offset::len(values)]
            target[selected[:, 0], selected[:, 1], selected[:, 2]] = value
    assert torch.equal(summary_a[~gated_summary], summary_b[~gated_summary])
    assert torch.equal(summary_a[~gated_summary], summary_clean[~gated_summary])
    assert bool(torch.isnan(summary_a).any()) and bool(torch.isinf(summary_a).any())

    generator = torch.Generator().manual_seed(808)
    raw_base = torch.randn((batch, depth), generator=generator, dtype=torch.float32)
    raw_clean = raw_base.clone()
    raw_clean[gated] = 0.0
    raw_a = raw_base.clone()
    raw_b = raw_base.clone()
    poison_raw = (float("nan"), 999.0)
    for offset, value in enumerate(poison_raw):
        selected = torch.nonzero(gated, as_tuple=False)[offset::len(poison_raw)]
        raw_a[selected[:, 0], selected[:, 1]] = value
    raw_b[gated] = -50.0
    assert torch.equal(raw_a[active], raw_b[active])
    assert torch.equal(raw_a[active], raw_clean[active])
    assert bool(torch.isnan(raw_a).any())

    weights = sd.load_confidence_mlp_weights(_cfmlp_sidecar_path(tmp_path))
    margin_a, logp_a = sd.reduce_cf_summary_cpu(
        summary_a, world=world, active_depth=active_depth
    )
    margin_b, logp_b = sd.reduce_cf_summary_cpu(
        summary_b, world=world, active_depth=active_depth
    )
    margin_clean, logp_clean = sd.reduce_cf_summary_cpu(
        summary_clean, world=world, active_depth=active_depth
    )
    cal_a, prob_a = sd.eval_cf_mlp_cpu(
        raw_a, margin_a, logp_a, weights, active_depth=active_depth
    )
    cal_b, prob_b = sd.eval_cf_mlp_cpu(
        raw_b, margin_b, logp_b, weights, active_depth=active_depth
    )
    cal_clean, prob_clean = sd.eval_cf_mlp_cpu(
        raw_clean, margin_clean, logp_clean, weights, active_depth=active_depth
    )
    assert torch.equal(margin_a, margin_b)
    assert torch.equal(logp_a, logp_b)
    assert torch.equal(margin_a[active], margin_clean[active])
    assert torch.equal(logp_a[active], logp_clean[active])
    assert torch.equal(margin_a[gated], torch.zeros_like(margin_a[gated]))
    assert torch.equal(logp_a[gated], torch.zeros_like(logp_a[gated]))
    assert torch.equal(cal_a, cal_b)
    assert torch.equal(prob_a, prob_b)
    assert torch.equal(cal_a[active], cal_clean[active])
    assert torch.equal(prob_a[active], prob_clean[active])
    assert torch.equal(cal_a[gated], torch.zeros_like(cal_a[gated]))
    assert torch.equal(prob_a[gated], torch.zeros_like(prob_a[gated]))
    assert torch.equal(prob_b[gated], torch.zeros_like(prob_b[gated]))
    assert torch.equal(cal_a[2], torch.zeros((depth,), dtype=torch.float32))
    assert torch.equal(prob_a[2], torch.zeros((depth,), dtype=torch.float32))
    assert bool(torch.isfinite(prob_a).all())

    # Real PreparedDraftConfidence reads cf_active_depth from proposal features.
    class _FakeEmbed:
        def __init__(self, weight, tokens, out, **kwargs):
            del tokens, out, kwargs
            self.weight = weight

        def functional(self, **kwargs):
            del kwargs
            return self

        def __call__(self, *, token_ids):
            return self.weight[token_ids.long()]

    class _FakeLinear:
        def __init__(self, features, weight, logits, *, bias=None, **kwargs):
            del features, logits, kwargs
            self.weight = weight
            self.bias = bias

        def functional(self, **kwargs):
            del kwargs
            return self

        def __call__(self, x):
            bias = None if self.bias is None else self.bias.float()
            return torch.nn.functional.linear(x.float(), self.weight.float(), bias)

    monkeypatch.setattr(emb_mod, "PreparedEmbedding", _FakeEmbed)
    monkeypatch.setattr(sd, "UnquantizedProjection", _FakeLinear)

    hidden, rank_dim, markov_vocab = 8, 4, 16
    width = depth + 1
    torch.manual_seed(818)
    full_hidden = torch.randn((batch, width, hidden), dtype=torch.bfloat16)
    markov_embedding = torch.randn((markov_vocab, rank_dim), dtype=torch.bfloat16)
    confidence_weight = torch.randn((1, hidden + rank_dim), dtype=torch.bfloat16) * 0.1
    confidence_bias = torch.tensor([0.25], dtype=torch.float32)
    owner = SimpleNamespace(logit_offset=0, session=SimpleNamespace())
    source = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=width,
        draft=SimpleNamespace(
            head_hidden_shape=(batch * width, hidden),
            head_hidden_pre_sliced=False,
        ),
        markov=SimpleNamespace(embed=SimpleNamespace(weight=markov_embedding)),
    )

    class _FixedProjection:
        def __init__(self, raw):
            self.raw = raw.reshape(-1, 1)

        def __call__(self, x):
            del x
            return self.raw

    conf_a = sd.PreparedDraftConfidence(
        source, confidence_weight, torch.empty((batch, depth)),
        name="cf-a", bias=confidence_bias, confidence_mlp=weights.clone(), world=world,
    )
    conf_b = sd.PreparedDraftConfidence(
        source, confidence_weight, torch.empty((batch, depth)),
        name="cf-b", bias=confidence_bias, confidence_mlp=weights.clone(), world=world,
    )
    conf_clean = sd.PreparedDraftConfidence(
        source, confidence_weight, torch.empty((batch, depth)),
        name="cf-clean", bias=confidence_bias, confidence_mlp=weights.clone(), world=world,
    )
    conf_a.projection = _FixedProjection(raw_a)
    conf_b.projection = _FixedProjection(raw_b)
    conf_clean.projection = _FixedProjection(raw_clean)

    proposal_active = torch.ones((batch,), dtype=torch.bool)
    candidates = torch.tensor(
        [[2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9], [6, 7, 8, 9, 10, 11]],
        dtype=torch.int64,
    )
    drafts = candidates[:, 1:]
    proposal_a = SimpleNamespace(
        active=proposal_active,
        candidates=candidates,
        drafts=drafts,
        features={
            "head_hidden": full_hidden,
            "cf_summary": summary_a,
            "cf_active_depth": active_depth,
        },
    )
    proposal_b = SimpleNamespace(
        active=proposal_active,
        candidates=candidates,
        drafts=drafts,
        features={
            "head_hidden": full_hidden,
            "cf_summary": summary_b,
            "cf_active_depth": active_depth,
        },
    )
    proposal_clean = SimpleNamespace(
        active=proposal_active,
        candidates=candidates,
        drafts=drafts,
        features={
            "head_hidden": full_hidden,
            "cf_summary": summary_clean,
            "cf_active_depth": active_depth,
        },
    )
    conf_prob_a = conf_a(proposal_a)
    conf_prob_b = conf_b(proposal_b)
    conf_prob_clean = conf_clean(proposal_clean)
    assert torch.equal(conf_prob_a, conf_prob_b)
    assert torch.equal(conf_prob_a, conf_prob_clean)
    assert torch.equal(conf_prob_a[active], prob_a[active])
    assert torch.equal(conf_prob_a[gated], torch.zeros_like(conf_prob_a[gated]))
    assert torch.equal(conf_prob_a[2], torch.zeros((depth,), dtype=torch.float32))

    signature = inspect.signature(sd.cf_mlp_kernel.fn)
    assert "ActiveDepth" in signature.parameters
    assert "HAS_ACTIVE_DEPTH" in signature.parameters
    assert signature.parameters["HAS_ACTIVE_DEPTH"].default is False


def test_wave3_1_w3r09_coupled_gumbel_multirank_nonfinite_invalidation():
    from hyperflare_recipes.components.speculation import (
        TARGET_RNG_DOMAIN,
        SpeculativeAcceptance,
    )
    from hyperflare_recipes.components.vocabulary_sampling import (
        coupled_gumbel_merge_acceptance_torch,
        coupled_gumbel_verify_cpu,
    )

    world, local = 4, 16
    partition_vocab = world * local
    logical_vocab_size = 60
    assert partition_vocab == 64 and logical_vocab_size < partition_vocab
    batch, depth = 4, 2
    width = depth + 1
    ranks = []
    for _ in range(world):
        base = torch.zeros((batch, width, local), dtype=torch.float32)
        base += torch.linspace(-1.0, 1.0, local, dtype=torch.float32).view(1, 1, local) * 0.1
        ranks.append(base)
    ranks[0][0, :, 0] = float("nan")
    ranks[2][1, :, 0] = float("inf")
    ranks[0][2, :, 0] = -float("inf")
    ranks[0][2, :, 1] = 2.0
    ranks[3][3, :, 14] = float("nan")  # global_id 48 + 14 = 62 >= logical_vocab_size 60
    assert 48 + 14 >= logical_vocab_size

    state = _pb_copy_state(4, logical_vocab_size)
    for slot in range(4):
        _pb_set_params(state, slot, temp=1.0, top_p=1.0, min_p=0.0, repeat=1.0, top_k=-1)
        state.status[slot] = 1
        state.generation[slot] = 5
        state.consumed_tokens[slot] = 10
        state.seed[slot] = 101 + slot
    seeds_bits = state.seed.contiguous().view(torch.int64)
    seeds_target = seeds_bits ^ int(TARGET_RNG_DOMAIN)
    consumed = state.consumed_tokens[:4].to(torch.int64)
    temperature = state.parameters[:4, 0].to(torch.float32)
    drafts = torch.zeros((batch, depth), dtype=torch.int64)

    result = coupled_gumbel_verify_cpu(
        ranks,
        drafts,
        seeds=seeds_target,
        consumed_tokens=consumed,
        temperature=temperature,
        logical_vocab_size=logical_vocab_size,
    )
    assert result["valid"].tolist() == [False, False, True, True]
    assert result["proposed_count"][:2].tolist() == [0, 0]
    assert result["accepted_drafts"][:2].tolist() == [0, 0]
    assert result["token_ids"][:2].tolist() == [[-1] * width, [-1] * width]
    assert bool((result["proposed_count"][2:] >= 1).all())
    assert bool((result["token_ids"][2] >= 0).any())
    assert bool((result["token_ids"][3] >= 0).any())
    assert bool(torch.isfinite(result["token_ids"][2:].to(torch.float32)).all())
    # Row 2's intentional -inf mask stays valid; row 3's out-of-vocab NaN is ignored.
    for row in (2, 3):
        emitted = int(result["proposed_count"][row].item())
        assert bool((result["token_ids"][row, :emitted] >= 0).all())
        assert bool((result["token_ids"][row, emitted:] == -1).all())

    acceptance = SpeculativeAcceptance.allocate(batch, width, torch.device("cpu"))
    acceptance.token_ids.copy_(
        torch.tensor([[1, 2, 3]] * batch, dtype=torch.int64)
    )
    acceptance.proposed_count.fill_(3)
    acceptance.accepted_drafts.fill_(2)
    acceptance.offered_drafts.fill_(2)
    acceptance.valid.fill_(True)
    acceptance.rng_increment.fill_(0)
    acceptance.survival.fill_(1.0)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 5, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    merged = coupled_gumbel_merge_acceptance_torch(
        acceptance,
        ranks,
        drafts,
        state,
        slots,
        generations,
        live_rows,
        start=0,
    )
    assert merged is acceptance
    assert acceptance.valid[:2].tolist() == [False, False]
    assert acceptance.proposed_count[:2].tolist() == [0, 0]
    assert acceptance.accepted_drafts[:2].tolist() == [0, 0]
    assert acceptance.offered_drafts[:2].tolist() == [0, 0]
    assert acceptance.token_ids[:2].tolist() == [[-1] * width, [-1] * width]
    assert acceptance.rng_increment[:2].tolist() == [0, 0]
    assert acceptance.survival[:2].tolist() == [[-1.0] * depth, [-1.0] * depth]
    assert acceptance.valid[2:].tolist() == [True, True]
    assert bool((acceptance.proposed_count[2:] >= 1).all())
    assert torch.equal(acceptance.token_ids[2:], result["token_ids"][2:])
    assert torch.equal(acceptance.proposed_count[2:], result["proposed_count"][2:])
    assert torch.equal(acceptance.accepted_drafts[2:], result["accepted_drafts"][2:])
    assert torch.equal(acceptance.offered_drafts[2:], result["offered_drafts"][2:])
    assert torch.equal(acceptance.survival[2:], result["survival"][2:])


def test_wave3_1_w3r10_wide_copy_only_to_neural_dspark_kv_ring_wraparound(monkeypatch):
    from ignition.components.completion import CompletionOutputs
    from hyperflare_recipes.components import parallel_draft
    from hyperflare_recipes.components.copy_draft import CopyDraftInputs
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel_draft import (
        DraftProposalState,
        PreparedParallelDraftRound,
    )
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeCommit,
        SpeculativeAcceptance,
    )
    from hyperflare_recipes.components.vocabulary_sampling import copy_verify_greedy_cpu
    from hyperflare_recipes.components.window_indices import PreparedWindowIndices

    class _NoLogprobs:
        def prepare(self):
            pass

        def functional(self, *, session=None, dynamic_inputs=False):
            del session, dynamic_inputs
            return self

        def __call__(self):
            pass

        def run(self, logits, *, slots=None, generations=None, live_rows=None):
            del logits, slots, generations, live_rows
            pass

    dspark = _w3r_install_dspark_cpu_ops(monkeypatch)

    class _CpuValidator:
        page_tokens = 128
        validation_input = torch.zeros((1, 8), dtype=torch.bfloat16)
        validation_sum = torch.zeros((1, 8), dtype=torch.bfloat16)

        def __init__(self, width):
            self.width = width

        def validate(self):
            return self.validation_input, True

        def begin(self, reduced, *, present):
            del reduced, present
            return SimpleNamespace(
                lengths=torch.tensor([self.width], dtype=torch.int32),
                rotary_positions=None,
            )

        def functional(self):
            pass

    class _CpuAllReduce:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def functional(self, **kwargs):
            del kwargs
            return self

        def __call__(self, value):
            return value

    monkeypatch.setattr(
        parallel_draft,
        "prepare_batch",
        lambda *args, **kwargs: _CpuValidator(kwargs["verification_width"]),
    )
    monkeypatch.setattr(parallel_draft, "PreparedAllReduce", _CpuAllReduce)

    class _CpuDecoder:
        compact_logits = False
        supports_prepublished_raw_history = False
        accepts_draft_ctx = False
        accepts_draft_surv = False
        supports_early_embed_prefetch = False
        use_certified_head = False

        def __init__(self, weights, metadata, target_winners):
            self.weights = weights
            tokens = metadata.positions.numel()
            hidden = weights.config.text["hidden_size"]
            self.vocab = weights.config.text["vocab_size"]
            self.auxiliary = torch.zeros((tokens, 8), dtype=torch.bfloat16)
            self.hidden_width = hidden
            self.target_winners = target_winners
            self.committed_counts = None

        @staticmethod
        def auxiliary_for(metadata):
            positions = metadata.positions.to(torch.float32)
            token_ids = metadata.token_ids.to(torch.float32)
            channel = (torch.arange(8, dtype=torch.float32) + 1.0) * 0.017
            return torch.sin(
                positions[:, None] * channel[None, :] * 0.13
                + token_ids[:, None] * 0.003
            ).to(torch.bfloat16)

        def __call__(self, metadata, **kwargs):
            del kwargs
            tokens = metadata.positions.numel()
            auxiliary = self.auxiliary_for(metadata)
            hidden = torch.arange(
                tokens * self.hidden_width, dtype=torch.bfloat16
            ).view(tokens, self.hidden_width)
            winners = (
                self.target_winners(metadata)
                if callable(self.target_winners)
                else self.target_winners
            )
            logits = torch.full((tokens, self.vocab), -4.0, dtype=torch.float32)
            for idx, winner in enumerate(winners[:tokens]):
                logits[idx, int(winner)] = 12.0
            return hidden, logits, auxiliary, None

        def commit(self, counts, records, metadata):
            del records, metadata
            self.committed_counts = counts.clone()

    class _CpuTarget:
        grammar_delivery = None

        def __init__(self, batch, width, vocab):
            self.batch, self.width, self.vocab = batch, width, vocab
            self.layout = {
                "probabilities": ((batch, width, vocab), torch.float32),
                "valid": ((batch, width), torch.bool),
            }

        def run(self, scratch, logits, *, candidates=None, token_limits=None, **kwargs):
            del candidates, token_limits, kwargs
            probs = torch.softmax(
                logits.float().view(self.batch, self.width, self.vocab), dim=-1
            )
            scratch["probabilities"].copy_(probs)
            scratch["valid"].fill_(True)
            return scratch["probabilities"]

    class _CpuProposalSampler:
        has_shortlist_scores = False
        has_source_logits = False

        def __init__(self, batch):
            self.layout = {"valid": ((batch, 1), torch.bool)}

        def run(self, scratch, proposal_logits, *, sampled, **kwargs):
            del kwargs
            probs = torch.softmax(proposal_logits.float(), dim=-1)
            sampled.copy_(proposal_logits[:, 0].argmax(dim=-1))
            scratch["valid"].fill_(True)
            return probs

    class _CpuVerify:
        layout = {}

        def __init__(self, batch, width, vocab):
            self.batch, self.width, self.vocab = batch, width, vocab

        def run(
            self,
            scratch,
            probabilities,
            target_probs,
            target_valid,
            *,
            disjoint=False,
            drafts=None,
            draft_valid=None,
            token_limits=None,
            consume_inputs=False,
            **kwargs,
        ):
            del scratch, probabilities, target_valid, disjoint
            del draft_valid, consume_inputs, kwargs
            verified = copy_verify_greedy_cpu(
                target_probs,
                drafts,
                token_limits=token_limits,
                logical_vocab_size=self.vocab,
            )
            acc = SpeculativeAcceptance.allocate(self.batch, self.width, drafts.device)
            acc.valid.copy_(verified["valid"])
            acc.accepted_drafts.copy_(verified["accepted_drafts"])
            acc.proposed_count.copy_(verified["proposed_count"])
            acc.offered_drafts.copy_(verified["offered_drafts"])
            acc.token_ids.copy_(verified["token_ids"])
            acc.rng_increment.zero_()
            acc.survival.copy_(verified["survival"])
            return acc

    ring_proj_gen = torch.Generator().manual_seed(7771)
    ring_proj = torch.randn((5, 64, 3 * 264), generator=ring_proj_gen, dtype=torch.float32)

    def _ring_draft_logits_from_pool(pool, win_slots):
        active_slots = [slot for slot in win_slots if 0 <= slot < 128]
        assert active_slots
        layer_means = []
        for layer in range(3):
            ring_u8 = pool.window(layer, draft=True)[0].view(128, 528)
            gathered_u8 = ring_u8[torch.tensor(active_slots, dtype=torch.long)].contiguous()
            gathered_f32 = gathered_u8.view(torch.bfloat16).float()
            layer_means.append(gathered_f32.mean(dim=0))
        feature = torch.cat(layer_means, dim=0)
        assert feature.shape == (3 * 264,)
        step_logits = torch.einsum("svf,f->sv", ring_proj, feature)
        # Pad 6th column (width=6 block) so draft_logits has shape (1, 6, 64).
        padded = torch.cat((step_logits, torch.zeros((1, 64), dtype=torch.float32)), dim=0)
        return padded.unsqueeze(0).contiguous()

    for case_name, consumed_start, accepted1, emitted1 in (
        ("case_a", 128, 15, 16),
        ("case_b", 120, 10, 11),
    ):
        state = _pb_copy_state(4, 64)
        state.generation[0] = 5
        state.status[0] = 1
        state.consumed_tokens[0] = consumed_start
        state.generated_tokens[0] = consumed_start
        state.max_new_tokens[0] = 4096
        state.pending_token[0] = 3
        state.eos_count[0] = 0
        state.rng_counter[0] = 0
        _pb_set_params(state, 0, temp=0.0, top_k=0)

        ring_pool = _W3RRingPool(
            state_slots=2, layers=3, sentinel=0x3C, hidden=8, last_hidden_rows=4
        )
        ring_pool.backing = ring_pool._backing
        weights = _w3r_context_weights(seed=5101 if case_name == "case_a" else 5102)
        weights.config.draft.noise_token = 0

        # Pre-populate ring_pool slots 0..15 with stale positions 0..15 in case_a so
        # Round 1 must genuinely overwrite stale slots 0..15 with positions 128..143.
        if case_name == "case_a":
            stale_tokens = torch.arange(30, 46, dtype=torch.int64).view(1, 16)
            stale_meta = Metadata.pack(
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([16], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
                stale_tokens,
                torch.tensor([1], dtype=torch.int32),
                token_capacity=16,
                sample_count=16,
                max_query_tokens=16,
            )
            stale_aux = _CpuDecoder.auxiliary_for(stale_meta)
            stale_ctx = dspark.PreparedContext(
                weights, stale_aux, stale_meta, ring_pool,
                session=None, name="w3r13-stale-prefill", workspace=None,
            )
            stale_ctx(stale_aux, torch.tensor([16], dtype=torch.int32), stale_meta)
        stale_ring_snapshot = _W3RRingPool(
            state_slots=2, layers=3, sentinel=0x3C, hidden=8, last_hidden_rows=4
        )
        stale_ring_snapshot._backing.copy_(ring_pool._backing)
        stale_ring_snapshot.backing = stale_ring_snapshot._backing

        copy_inputs = CopyDraftInputs.allocate(1, 15, torch.device("cpu"))
        copy_inputs.copy_token_ids[0, :15] = torch.arange(4, 19, dtype=torch.int64)
        copy_inputs.copy_token_count[0] = 15
        copy_inputs.copy_consumed_tokens[0] = consumed_start
        copy_inputs.copy_generation[0] = 5

        if case_name == "case_a":
            # Target agrees with all 15 copy drafts (4..18) and emits bonus 45 at index 15.
            round1_winners = list(range(4, 19)) + [45]
        else:
            # Target agrees with first 10 copy drafts (4..13) and mismatches at step 10 -> 45.
            round1_winners = list(range(4, 14)) + [45] + list(range(15, 20))

        def _make_inputs(query_length, blocks=4):
            return SimpleNamespace(
                row_slot_ids=torch.tensor([0], dtype=torch.int32),
                row_generations=torch.tensor([5], dtype=torch.int64),
                live_rows=torch.tensor([1], dtype=torch.int32),
                query_lengths=torch.tensor([query_length], dtype=torch.int32),
                page_tables=torch.arange(1, 1 + blocks, dtype=torch.int32).view(1, blocks),
                request_state_rows=torch.zeros((1, 1), dtype=torch.int64),
                steering_scales=None,
            )

        def _context_factory(weights_arg, auxiliary, metadata, pool, *, session, name, workspace):
            return dspark.PreparedContext(
                weights_arg, auxiliary, metadata, pool,
                session=session, name=name, workspace=workspace,
            )

        decoder1_holder = {}

        def _decoder_factory1(weights_arg, tables, scratch, metadata, pool, **kwargs):
            del tables, scratch, pool, kwargs
            decoder = _CpuDecoder(weights_arg, metadata, round1_winners)
            decoder1_holder["decoder"] = decoder
            return decoder

        owner1 = SimpleNamespace(
            requests=state,
            inputs=_make_inputs(16),
            weights=weights,
            tables=None,
            scratch=SimpleNamespace(
                rows=lambda tokens, samples: SimpleNamespace(
                    tokens=tokens, samples=samples
                ),
                local_logits=torch.zeros((64, 64)),
            ),
            draft_scratch=SimpleNamespace(
                rows=lambda tokens, samples: SimpleNamespace(
                    tokens=tokens, samples=samples
                )
            ),
            pool=ring_pool,
            page_tokens=128,
            block_size=6,
            logit_offset=0,
            policy=None,
            vocabulary_parallel_sampling=False,
            copy_inputs=copy_inputs,
            session=None,
            workspace=None,
            collectives={
                "runtime": None, "vocabulary_runtime": None, "coordinator": None
            },
            forwards=SimpleNamespace(
                decoder=_decoder_factory1,
                context=_context_factory,
                draft=None,
                markov=None,
            ),
            frame=torch.tensor([0], dtype=torch.int32),
            sequence=torch.tensor([11], dtype=torch.int64),
            generation=torch.zeros(state.capacity, dtype=torch.int64),
            offset=torch.zeros(state.capacity, dtype=torch.int64),
            completion=SimpleNamespace(requested=None),
            rng=None,
        )
        round1 = PreparedParallelDraftRound(
            owner1, 1, 16, f"w3r13-copy-{case_name}",
            generate_proposals=False,
            point_mass_proposal=True,
            copy_drafting=True,
            copy_only=True,
        )
        assert round1.copy_only is True and round1.copy_drafting is True
        assert round1.draft is None
        decoder1 = decoder1_holder["decoder"]
        completion1 = CompletionOutputs.allocate(
            (2, state.capacity, 16 + max(16, 8)), device=torch.device("cpu")
        )
        target1 = _CpuTarget(1, 16, 64)
        verify1 = _CpuVerify(1, 16, 64)
        commit1 = PreparedSpeculativeCommit(
            state,
            SpeculativeAcceptance.allocate(1, 16, torch.device("cpu")),
            torch.zeros((1, 16), dtype=torch.int64),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
            completion1,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([11], dtype=torch.int64),
            logprobs=_NoLogprobs(),
            draft_context_lag=0,
        )
        commit1.prepare()
        round1.operations = (target1, (), verify1, commit1)
        captured1 = {}

        def _capture_verify(round_op, store):
            def wrapper(*args, **kwargs):
                result = PreparedParallelDraftRound.verify(
                    round_op, *args, **kwargs
                )
                store["result"] = result
                return result

            round_op.verify = wrapper

        _capture_verify(round1, captured1)
        round1()
        metadata1, acceptance1, committed1 = captured1["result"]
        counts1 = int(committed1.emitted_count[0].item())
        assert counts1 == emitted1
        assert int(acceptance1.accepted_drafts[0].item()) == accepted1
        assert decoder1.committed_counts is not None
        assert int(decoder1.committed_counts[0].item()) == counts1
        consumed_after = consumed_start + emitted1
        assert int(state.consumed_tokens[0].item()) == consumed_after
        record1 = completion1.records[0, 0]
        assert int(record1[2].item()) == consumed_after
        assert int(record1[13].item()) == consumed_after
        assert int(record1[13].item()) == int(record1[2].item())
        assert int(state.pending_token[0].item()) == 45
        assert metadata1.positions.tolist() == list(range(consumed_start, consumed_start + 16))

        written_slots = {
            (consumed_start + offset) % 128 for offset in range(counts1)
        }
        if case_name == "case_a":
            assert written_slots == set(range(16))
            assert consumed_after == 144
        else:
            assert written_slots == set(range(120, 128)) | {0, 1, 2}
            assert consumed_after == 131

        probe_tokens = metadata1.token_ids[:counts1].view(1, counts1)
        probe_meta = Metadata.pack(
            torch.tensor([consumed_start], dtype=torch.int64),
            torch.tensor([counts1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
            probe_tokens,
            torch.tensor([1], dtype=torch.int32),
            token_capacity=counts1,
            sample_count=counts1,
            max_query_tokens=counts1,
        )
        probe_pool = _W3RRingPool(
            state_slots=2, layers=3, sentinel=0x11, hidden=8, last_hidden_rows=4
        )
        probe_pool.backing = probe_pool._backing
        probe_aux = _CpuDecoder.auxiliary_for(probe_meta)
        probe_ctx = dspark.PreparedContext(
            weights, probe_aux, probe_meta, probe_pool,
            session=None, name=f"w3r13-probe-{case_name}", workspace=None,
        )
        probe_ctx(
            probe_aux, torch.tensor([counts1], dtype=torch.int32), probe_meta
        )
        expected_payloads = {}
        sentinel_record = torch.full((528,), 0x3C, dtype=torch.uint8)
        for layer in range(3):
            main_pages = ring_pool.window(layer, draft=True)[0].view(128, 528)
            probe_pages = probe_pool.window(layer, draft=True)[0].view(128, 528)
            stale_pages = stale_ring_snapshot.window(layer, draft=True)[0].view(128, 528)
            for slot in range(128):
                if slot in written_slots:
                    assert torch.equal(main_pages[slot], probe_pages[slot]), (
                        case_name, layer, slot,
                    )
                    assert not torch.equal(main_pages[slot], stale_pages[slot]), (
                        case_name, layer, slot,
                    )
                    expected_payloads[(layer, slot)] = probe_pages[slot].clone()
                else:
                    assert torch.equal(main_pages[slot], sentinel_record), (
                        case_name, layer, slot,
                    )
        if case_name == "case_b":
            main_layer0 = ring_pool.window(0, draft=True)[0].view(128, 528)
            for rejected_slot in range(3, 8):
                assert torch.equal(main_layer0[rejected_slot], sentinel_record)

        class _RingDraft:
            recurrent_only = False
            shortlist_output = False
            logit_pre_sliced = False
            selector_pre_sliced = False
            selector = None
            recurrent = None

            def __init__(self):
                self.observed = {}
                self.starts = []
                self.fresh_logits = None
                self.stale_logits = None
                self.win_slots = None

            def __call__(self, draft_metadata):
                start = int(draft_metadata.starts[0].item())
                self.starts.append(start)
                assert start == consumed_after
                assert int(draft_metadata.positions[0].item()) == consumed_after
                tokens = int(draft_metadata.positions.numel())
                page_size = 128 + draft_metadata.max_query_tokens
                window_indices = PreparedWindowIndices(
                    draft_metadata,
                    mode="draft",
                    tokens=tokens,
                    page_size=page_size,
                    width=page_size,
                )
                packet = window_indices(draft_metadata)
                win_len = int(packet.window_lengths[0].item())
                assert win_len >= 128
                win = packet.window_indices[0, :win_len].tolist()
                self.win_slots = win
                observed = {}
                for layer in range(3):
                    ring = ring_pool.window(layer, draft=True)[0].view(128, 528)
                    for slot in sorted(written_slots):
                        positions = [
                            index for index, value in enumerate(win) if value == slot
                        ]
                        assert positions, (case_name, layer, slot)
                        observed[(layer, slot)] = ring[win[positions[0]]].clone()
                self.observed = observed
                self.fresh_logits = _ring_draft_logits_from_pool(ring_pool, win)
                self.stale_logits = _ring_draft_logits_from_pool(stale_ring_snapshot, win)
                assert not torch.equal(self.fresh_logits, self.stale_logits)
                return (self.fresh_logits, None)

        draft_observer = _RingDraft()
        decoder2_holder = {}

        def _round2_winners(metadata):
            assert draft_observer.fresh_logits is not None
            fresh_tokens = draft_observer.fresh_logits[0, :5].argmax(dim=-1).tolist()
            # Match first 3 ring-derived neural drafts, then emit correction token 52.
            correction = 52 if fresh_tokens[3] != 52 else 53
            return fresh_tokens[:3] + [correction, fresh_tokens[4], 1]

        def _decoder_factory2(weights_arg, tables, scratch, metadata, pool, **kwargs):
            del tables, scratch, pool, kwargs
            decoder = _CpuDecoder(weights_arg, metadata, _round2_winners)
            decoder2_holder["decoder"] = decoder
            return decoder

        def _draft_factory(weights_arg, scratch, metadata, pool, **kwargs):
            del weights_arg, scratch, metadata, pool, kwargs
            return draft_observer

        owner2 = SimpleNamespace(
            requests=state,
            inputs=_make_inputs(6),
            weights=weights,
            tables=None,
            scratch=SimpleNamespace(
                rows=lambda tokens, samples: SimpleNamespace(
                    tokens=tokens, samples=samples
                ),
                local_logits=torch.zeros((64, 64)),
            ),
            draft_scratch=SimpleNamespace(
                rows=lambda tokens, samples: SimpleNamespace(
                    tokens=tokens, samples=samples
                )
            ),
            pool=ring_pool,
            page_tokens=128,
            block_size=6,
            logit_offset=0,
            policy=None,
            vocabulary_parallel_sampling=False,
            copy_inputs=None,
            session=None,
            workspace=None,
            collectives={
                "runtime": None, "vocabulary_runtime": None, "coordinator": None
            },
            forwards=SimpleNamespace(
                decoder=_decoder_factory2,
                context=_context_factory,
                draft=_draft_factory,
                markov=None,
            ),
            frame=torch.tensor([0], dtype=torch.int32),
            sequence=torch.tensor([12], dtype=torch.int64),
            generation=torch.zeros(state.capacity, dtype=torch.int64),
            offset=torch.zeros(state.capacity, dtype=torch.int64),
            completion=SimpleNamespace(requested=None),
            rng=None,
        )
        round2 = PreparedParallelDraftRound(
            owner2, 1, 6, f"w3r13-neural-{case_name}",
            generate_proposals=True,
        )
        assert round2.generate_proposals is True
        assert round2.draft is draft_observer
        decoder2 = decoder2_holder["decoder"]
        completion2 = CompletionOutputs.allocate(
            (2, state.capacity, 16 + max(6, 8)), device=torch.device("cpu")
        )
        target2 = _CpuTarget(1, 6, 64)
        proposals2 = tuple(_CpuProposalSampler(1) for _ in range(5))
        verify2 = _CpuVerify(1, 6, 64)
        commit2 = PreparedSpeculativeCommit(
            state,
            SpeculativeAcceptance.allocate(1, 6, torch.device("cpu")),
            torch.zeros((1, 6), dtype=torch.int64),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([5], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
            completion2,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([12], dtype=torch.int64),
            logprobs=_NoLogprobs(),
            draft_context_lag=0,
        )
        commit2.prepare()
        round2.operations = (target2, proposals2, verify2, commit2)
        captured2 = {}
        _capture_verify(round2, captured2)
        round2()
        metadata2, acceptance2, committed2 = captured2["result"]
        counts2 = int(committed2.emitted_count[0].item())
        assert counts2 == 4
        assert int(acceptance2.accepted_drafts[0].item()) == 3
        assert decoder2.committed_counts is not None
        assert int(decoder2.committed_counts[0].item()) == counts2
        assert draft_observer.starts == [consumed_after]
        fresh_draft_tokens = draft_observer.fresh_logits[0, :5].argmax(dim=-1).tolist()
        stale_draft_tokens = draft_observer.stale_logits[0, :5].argmax(dim=-1).tolist()
        assert fresh_draft_tokens != stale_draft_tokens
        assert metadata2.token_ids[1:6].tolist() == fresh_draft_tokens
        assert metadata2.positions[:4].tolist() == list(
            range(consumed_after, consumed_after + 4)
        )
        assert set(draft_observer.observed) == {
            (layer, slot) for layer in range(3) for slot in written_slots
        }
        for key, observed in draft_observer.observed.items():
            assert torch.equal(observed, expected_payloads[key]), (case_name, key)
        consumed2_after = consumed_after + counts2
        assert int(state.consumed_tokens[0].item()) == consumed2_after
        record2 = completion2.records[0, 0]
        assert int(record2[2].item()) == consumed2_after
        assert int(record2[13].item()) == consumed2_after
        assert int(record2[13].item()) == int(record2[2].item())
        draft_cache_consumed2 = int(record2[13].item())
        assert draft_cache_consumed2 == consumed2_after
        expected_correction = 52 if fresh_draft_tokens[3] != 52 else 53
        assert int(state.pending_token[0].item()) == expected_correction


def test_wave3_1_w3r11_confidence_mlp_validation_and_single_read_digest(monkeypatch, tmp_path):
    import hashlib

    from hyperflare_recipes.components import split_draft as sd
    from hyperflare_recipes.recipes.deepseek41 import bootstrap
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.weights import DSparkWeights
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope

    source_sidecar = _cfmlp_sidecar_path(tmp_path)
    raw_bytes = source_sidecar.read_bytes()
    sidecar = tmp_path / "confidence_mlp_sidecar.bin"
    sidecar.write_bytes(raw_bytes)
    expected_digest = hashlib.sha256(raw_bytes).hexdigest()

    context = ParameterContext(
        gpus=_sm12_gpus((12, 1), 4),
        world_size=4,
        checkpoint=RECIPE.checkpoints[0],
    )
    sm103_context = ParameterContext(
        gpus=_sm12_gpus((10, 3), 4),
        world_size=4,
        checkpoint=RECIPE.checkpoints[0],
    )
    base = replace(
        RECIPE.parameters,
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
    )
    valid_params = replace(base, confidence_mlp_path=str(sidecar))
    valid_params.validate(context)
    zero_depth_spec = replace(
        base.speculation,
        draft_tokens=0,
        mtp_only=False,
        graph_budget=None,
        draft_prefix_selection="cpu",
    )
    dfly2_spec = replace(base.speculation, method="dfly2")
    unsupported = (
        (
            replace(
                base,
                confidence_mlp_path=str(sidecar),
                speculation=None,
                vocabulary_parallel_sampling=False,
            ),
            "confidence-mlp-path",
        ),
        (
            replace(
                base,
                confidence_mlp_path=str(sidecar),
                speculation=zero_depth_spec,
                vocabulary_parallel_sampling=False,
            ),
            "confidence-mlp-path",
        ),
        (
            replace(base, confidence_mlp_path=str(sidecar), speculation=dfly2_spec),
            "dfly2",
        ),
        (
            replace(
                base,
                confidence_mlp_path=str(sidecar),
                vocabulary_parallel_sampling=False,
            ),
            "vocabulary-parallel-sampling",
        ),
    )
    for params, pattern in unsupported:
        with pytest.raises(UsageError, match=pattern):
            params.validate(context)
        with pytest.raises(ValueError, match="confidence-mlp-path"):
            bootstrap.PreparationConfig(
                parameters=params,
                devices=(0, 1, 2, 3),
                preparation_capabilities=((12, 1),),
            )
    with pytest.raises(UsageError, match="SM103"):
        valid_params.validate(sm103_context)
    with pytest.raises(ValueError, match="SM103"):
        bootstrap.PreparationConfig(
            parameters=valid_params,
            devices=(0,),
            sm103=SimpleNamespace(),
            preparation_capabilities=((12, 1),),
        )
    with pytest.raises(ValueError, match="SM103"):
        bootstrap.PreparationConfig(
            parameters=valid_params,
            devices=(0,),
            preparation_capabilities=((10, 3),),
        )

    # Single read for load_confidence_mlp_sidecar and manifest_parameters.
    original_read_bytes = Path.read_bytes
    reads = {"sidecar": 0}

    def _counting_read_bytes(self):
        path = Path(self)
        if path == sidecar or path.resolve() == sidecar.resolve():
            reads["sidecar"] += 1
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)
    reads["sidecar"] = 0
    loaded_weights, digest = sd.load_confidence_mlp_sidecar(sidecar)
    assert reads["sidecar"] == 1
    assert digest == expected_digest
    assert loaded_weights.shape == (1384,) and loaded_weights.dtype == torch.float32
    reads["sidecar"] = 0
    manifest = {
        key: (scope, value)
        for key, scope, value in valid_params.manifest_parameters(context)
    }
    assert reads["sidecar"] == 1
    assert manifest["deepseek41.confidence_mlp_sha256"] == (
        ParameterScope.TARGET_WEIGHT,
        expected_digest,
    )

    # DSparkWeights.load reads the sidecar once and carries its digest.
    class _Loader:
        device = torch.device("cpu")
        block_size = 32
        draft_body_quantization = None
        config = SimpleNamespace(
            text={"hidden_size": 128},
            draft=SimpleNamespace(layers=1),
        )
        shard = SimpleNamespace(
            world_size=1,
            padded_partition=lambda size, alignment=64: (0, size),
        )

        def __init__(self, sidecar_path):
            self.confidence_mlp_path = sidecar_path

        def load_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            del name, dtype, extent, temporary
            return torch.zeros((4, 4), dtype=torch.float32)

        def load_linear(self, prefix, rows=None):
            del prefix, rows
            return torch.zeros((128, 128), dtype=torch.float32)

        def load_linear_group(self, names):
            del names
            return torch.zeros((512, 128), dtype=torch.float32)

        def load_layer(self, layer, *, draft=False):
            del draft
            return SimpleNamespace(index=layer)

        def load_padded_tensor(self, name, *, rows, temporary=False):
            del name, rows, temporary
            return torch.zeros((4, 4), dtype=torch.float32)

    reads["sidecar"] = 0
    draft_weights = DSparkWeights.load(_Loader(sidecar))
    assert reads["sidecar"] == 1
    assert draft_weights.confidence_mlp_sha256 == expected_digest
    assert torch.equal(draft_weights.confidence_mlp, loaded_weights)

    # Modify then delete the sidecar after load: finalize must reuse the recorded digest
    # with zero file reads (no TOCTOU divergence).
    sidecar.write_bytes(bytes(len(raw_bytes)))
    config = _w3r_finalize_config(
        copy_drafting=True,
        copy_draft_widths=(16, 32, 64),
        confidence_mlp_path=str(sidecar),
    )
    cached_draft = SimpleNamespace(
        confidence_mlp=draft_weights.confidence_mlp,
        confidence_mlp_sha256=draft_weights.confidence_mlp_sha256,
    )
    reads["sidecar"] = 0
    model = _w3r_finalize_model(
        monkeypatch,
        tmp_path,
        config,
        weights_draft=cached_draft,
    )
    assert reads["sidecar"] == 0
    assert "confidence_mlp_sha256" not in model.server_config
    assert model.memory_report["confidence_mlp_sha256"] == expected_digest

    sidecar.unlink()
    reads["sidecar"] = 0
    model_after_delete = _w3r_finalize_model(
        monkeypatch,
        tmp_path,
        config,
        weights_draft=cached_draft,
    )
    assert reads["sidecar"] == 0
    assert "confidence_mlp_sha256" not in model_after_delete.server_config
    assert model_after_delete.memory_report["confidence_mlp_sha256"] == expected_digest


def test_wave3_2_w3rn01_cfmlp_causal_mask_stochastic_vs_greedy(monkeypatch, tmp_path):
    import inspect

    from hyperflare_recipes.components import embedding as emb_mod
    from hyperflare_recipes.components import packed_speculation as ps
    from hyperflare_recipes.components import split_draft as sd
    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from hyperflare_recipes.recipes.deepseek41 import staged
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
        DeepSeek41TP3Policy,
        PrefillSchedulePolicy,
    )

    weights = sd.load_confidence_mlp_weights(_cfmlp_sidecar_path(tmp_path))
    generator = torch.Generator().manual_seed(3201)
    batch, depth = 4, 5
    raw = torch.randn((batch, depth), generator=generator, dtype=torch.float32) * 0.5
    margin = torch.randn((batch, depth), generator=generator, dtype=torch.float32) * 0.1
    logp = torch.randn((batch, depth), generator=generator, dtype=torch.float32) * 0.1
    active_depth = torch.tensor([4, 5, 3, 5], dtype=torch.int32)
    active = torch.arange(depth)[None, :] < active_depth[:, None]

    # (a) Greedy rows keep the joint CF_MLP: changing step 1 shifts step 0.
    cal_base, prob_base = sd.eval_cf_mlp_cpu(raw, margin, logp, weights, causal_mask=False)
    raw_step1 = raw.clone()
    raw_step1[:, 1] += 50.0
    margin_step1 = margin.clone()
    margin_step1[:, 1] += 10.0
    logp_step1 = logp.clone()
    logp_step1[:, 1] -= 10.0
    cal_greedy, prob_greedy = sd.eval_cf_mlp_cpu(
        raw_step1, margin_step1, logp_step1, weights, causal_mask=False
    )
    p0_shift = (prob_greedy[:, 0] - prob_base[:, 0]).abs()
    assert bool((p0_shift > 1e-4).all()), p0_shift.tolist()
    if PICO_CFMLP is not None and PICO_CFMLP.is_file():
        assert float(p0_shift.min().item()) > 1e-4
    cal_coupled, _ = sd.eval_cf_mlp_cpu(
        raw, margin, logp, weights, coupled=torch.tensor([True, False, True, False])
    )
    assert torch.equal(
        cal_coupled[0], sd.DEFAULT_COUPLE_CF_A * cal_base[0] + sd.DEFAULT_COUPLE_CF_B
    )
    assert torch.equal(cal_coupled[1], cal_base[1])

    # (b) Stochastic rows use strictly causal per-step sigmoid(raw logit) with no
    # cross-position leakage from poisoned or extreme later steps.
    cal_causal, prob_causal = sd.eval_cf_mlp_cpu(
        raw, margin, logp, weights, causal_mask=True, active_depth=active_depth
    )
    expected_prob = torch.where(active, torch.sigmoid(raw), torch.zeros_like(raw))
    expected_cal = torch.where(active, raw, torch.zeros_like(raw))
    assert torch.equal(cal_causal, expected_cal)
    assert torch.equal(prob_causal, expected_prob)
    assert torch.equal(cal_causal[:, 0], raw[:, 0])
    assert torch.equal(prob_causal[:, 0], torch.sigmoid(raw[:, 0]))
    assert torch.equal(cal_causal[~active], torch.zeros_like(cal_causal[~active]))
    assert torch.equal(prob_causal[~active], torch.zeros_like(prob_causal[~active]))
    cal_causal_coupled, prob_causal_coupled = sd.eval_cf_mlp_cpu(
        raw, margin, logp, weights, coupled=True, causal_mask=True, active_depth=active_depth
    )
    assert torch.equal(cal_causal_coupled, expected_cal)
    assert torch.equal(prob_causal_coupled, expected_prob)
    for j in range(1, depth):
        for poison in (1e6, -1e6, float("nan"), float("inf"), -float("inf")):
            raw_mod = raw.clone()
            margin_mod = margin.clone()
            logp_mod = logp.clone()
            raw_mod[:, j] = poison
            margin_mod[:, j] = float("nan")
            logp_mod[:, j] = 1e30
            cal_mod, prob_mod = sd.eval_cf_mlp_cpu(
                raw_mod, margin_mod, logp_mod, weights,
                causal_mask=True, active_depth=active_depth,
            )
            assert torch.equal(cal_mod[:, 0], raw[:, 0])
            assert torch.equal(prob_mod[:, 0], torch.sigmoid(raw[:, 0]))
            assert torch.equal(cal_mod[:, 0], cal_causal[:, 0])
            assert torch.equal(prob_mod[:, 0], prob_causal[:, 0])
            assert torch.equal(cal_mod[~active], torch.zeros_like(cal_mod[~active]))
            assert torch.equal(prob_mod[~active], torch.zeros_like(prob_mod[~active]))
            finite_active = active & torch.isfinite(raw_mod)
            assert torch.equal(cal_mod[finite_active], raw_mod[finite_active])
            assert torch.equal(
                prob_mod[finite_active], torch.sigmoid(raw_mod[finite_active])
            )
            nonfinite_active = active & ~torch.isfinite(raw_mod)
            assert torch.equal(
                prob_mod[nonfinite_active], torch.zeros_like(prob_mod[nonfinite_active])
            )
    with pytest.raises(ValueError, match="causal mask"):
        sd.eval_cf_mlp_cpu(
            raw, margin, logp, weights,
            causal_mask=torch.ones((batch - 1,), dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="causal mask"):
        sd.eval_cf_mlp_cpu(raw, margin, logp, weights, causal_mask=1)

    # (c) Mixed batch: greedy rows match CF_MLP, stochastic rows match their own raw logits.
    mixed = torch.tensor([False, True, False, True], dtype=torch.bool)
    cal_full, prob_full = sd.eval_cf_mlp_cpu(
        raw, margin, logp, weights, active_depth=active_depth
    )
    cal_mixed, prob_mixed = sd.eval_cf_mlp_cpu(
        raw, margin, logp, weights, causal_mask=mixed, active_depth=active_depth
    )
    expected_mixed_cal = torch.where(
        mixed[:, None], torch.where(active, raw, torch.zeros_like(raw)), cal_full
    )
    expected_mixed_prob = torch.where(
        mixed[:, None],
        torch.where(active, torch.sigmoid(raw), torch.zeros_like(raw)),
        prob_full,
    )
    assert torch.equal(cal_mixed, expected_mixed_cal)
    assert torch.equal(prob_mixed, expected_mixed_prob)
    assert torch.equal(cal_mixed[~mixed], cal_full[~mixed])
    assert torch.equal(
        cal_mixed[mixed],
        torch.where(active[mixed], raw[mixed], torch.zeros_like(raw[mixed])),
    )
    raw_late = raw.clone()
    margin_late = margin.clone()
    logp_late = logp.clone()
    raw_late[:, 1:] = 1000.0
    margin_late[:, 1:] = 100.0
    logp_late[:, 1:] = -100.0
    cal_full_late, prob_full_late = sd.eval_cf_mlp_cpu(
        raw_late, margin_late, logp_late, weights, active_depth=active_depth
    )
    cal_mixed_late, prob_mixed_late = sd.eval_cf_mlp_cpu(
        raw_late, margin_late, logp_late, weights,
        causal_mask=mixed, active_depth=active_depth,
    )
    assert torch.equal(cal_mixed_late[mixed][:, 0], raw[mixed][:, 0])
    assert torch.equal(prob_mixed_late[mixed][:, 0], torch.sigmoid(raw[mixed][:, 0]))
    assert torch.equal(
        cal_mixed_late[mixed],
        torch.where(active[mixed], raw_late[mixed], torch.zeros_like(raw_late[mixed])),
    )
    assert torch.equal(cal_mixed_late[~mixed], cal_full_late[~mixed])
    assert torch.equal(prob_mixed_late[~mixed], prob_full_late[~mixed])
    assert bool(
        ((prob_full_late[~mixed][:, 0] - prob_full[~mixed][:, 0]).abs() > 1e-4).all()
    )

    # PreparedDraftConfidence wiring through both CPU feature paths.
    class _FakeEmbed:
        def __init__(self, weight, tokens, out, **kwargs):
            del tokens, out, kwargs
            self.weight = weight

        def functional(self, **kwargs):
            del kwargs
            return self

        def __call__(self, *, token_ids):
            return self.weight[token_ids.long()]

    class _FakeLinear:
        def __init__(self, features, weight, logits, *, bias=None, **kwargs):
            del features, logits, kwargs
            self.weight = weight
            self.bias = bias

        def functional(self, **kwargs):
            del kwargs
            return self

        def __call__(self, x):
            bias = None if self.bias is None else self.bias.float()
            return torch.nn.functional.linear(x.float(), self.weight.float(), bias)

    monkeypatch.setattr(emb_mod, "PreparedEmbedding", _FakeEmbed)
    monkeypatch.setattr(sd, "UnquantizedProjection", _FakeLinear)
    hidden, rank_dim, markov_vocab = 8, 4, 16
    width = depth + 1
    full_hidden = torch.randn(
        (batch, width, hidden), generator=generator, dtype=torch.bfloat16
    )
    markov_embedding = torch.randn(
        (markov_vocab, rank_dim), generator=generator, dtype=torch.bfloat16
    )
    confidence_weight = (
        torch.randn((1, hidden + rank_dim), generator=generator) * 0.1
    ).to(torch.bfloat16)
    confidence_bias = torch.tensor([0.25], dtype=torch.float32)
    source = SimpleNamespace(
        owner=SimpleNamespace(logit_offset=0, session=None),
        batch=batch,
        width=width,
        draft=SimpleNamespace(
            head_hidden_shape=(batch * width, hidden), head_hidden_pre_sliced=False
        ),
        markov=SimpleNamespace(embed=SimpleNamespace(weight=markov_embedding)),
    )
    confidence = sd.PreparedDraftConfidence(
        source, confidence_weight, torch.empty((batch, depth)),
        name="w3rn01-cf", bias=confidence_bias,
        confidence_mlp=weights.clone(), world=1,
    )

    class _FixedProjection:
        def __init__(self, values):
            self.values = values.reshape(-1, 1)

        def __call__(self, x):
            del x
            return self.values

    confidence.projection = _FixedProjection(raw)
    active_all = torch.ones((batch,), dtype=torch.bool)
    candidates = (
        torch.arange(1, width + 1, dtype=torch.int64).unsqueeze(0).expand(batch, -1).clone()
    )
    drafts = candidates[:, 1:]
    cf_summary = torch.zeros((depth, batch, 32), dtype=torch.float32)
    margin_zero, logp_zero = sd.reduce_cf_summary_cpu(cf_summary, world=1, summary_words=32)
    proposal_summary = SimpleNamespace(
        active=active_all,
        candidates=candidates,
        drafts=drafts,
        features={
            "head_hidden": full_hidden,
            "cf_summary": cf_summary,
            "cf_active_depth": active_depth,
        },
    )
    _, expected_summary = sd.eval_cf_mlp_cpu(
        raw, margin_zero, logp_zero, weights,
        causal_mask=mixed, active_depth=active_depth,
    )
    assert torch.equal(confidence(proposal_summary, causal_mask=mixed), expected_summary)
    proposal_margin = SimpleNamespace(
        active=active_all,
        candidates=candidates,
        drafts=drafts,
        features={
            "head_hidden": full_hidden,
            "cf_margin": margin_zero,
            "cf_logp": logp_zero,
            "cf_active_depth": active_depth,
        },
    )
    assert torch.equal(confidence(proposal_margin, causal_mask=mixed), expected_summary)

    # (d) Real PreparedPackedSpeculativeRound wiring passes exact per-row causal_mask.
    state = _pb_copy_state(4, 64)
    _pb_set_params(state, 0, temp=0.0, top_k=-1)
    _pb_set_params(state, 1, temp=0.7, top_k=1)
    _pb_set_params(state, 2, temp=0.7, top_k=-1)
    _pb_set_params(state, 3, temp=0.7, top_k=40)
    owner = SimpleNamespace(
        requests=state,
        inputs=SimpleNamespace(
            row_slot_ids=torch.arange(4, dtype=torch.int32),
            row_generations=torch.full((4,), 5, dtype=torch.int64),
            live_rows=torch.tensor([4], dtype=torch.int32),
            query_lengths=torch.full((4,), 2, dtype=torch.int32),
            page_tables=torch.zeros((4, 1), dtype=torch.int32),
            request_state_rows=torch.zeros((4, 1), dtype=torch.int64),
        ),
        frame=torch.tensor([0], dtype=torch.int32),
        copy_inputs=None,
        completion=SimpleNamespace(requested=None),
    )
    proposal = DraftProposalState(
        before=state.consumed_tokens[:4].clone(),
        active=torch.ones((4,), dtype=torch.bool),
        candidates=torch.zeros((4, 2), dtype=torch.int64),
        drafts=torch.zeros((4, 1), dtype=torch.int64),
        valid=torch.ones((4, 1), dtype=torch.bool),
        base_offset=torch.zeros((4,), dtype=torch.int64),
        metadata=None,
    )

    class _SpyConfidenceHead:
        def __init__(self):
            self.confidence_mlp = weights.clone()
            self.calls = []

        def __call__(self, proposal_arg, **kwargs):
            self.calls.append((proposal_arg, kwargs))
            return torch.full(
                (proposal_arg.before.numel(), proposal_arg.drafts.shape[1]),
                0.5, dtype=torch.float32,
            )

    spy = _SpyConfidenceHead()
    source_obj = SimpleNamespace(
        owner=owner,
        batch=4,
        width=2,
        probability_shape=(4, 1, 64),
        coupled_gumbel=True,
        propose=lambda **kwargs: proposal,
        commit_draft_rng=lambda **kwargs: None,
    )
    target = SimpleNamespace(
        width=2,
        verify=lambda admitted, **kwargs: ("verified", admitted, kwargs),
    )
    round_op = ps.PreparedPackedSpeculativeRound.__new__(ps.PreparedPackedSpeculativeRound)
    round_op.source, round_op.target = source_obj, target
    round_op.prefix_limits = torch.full((state.capacity,), 2, dtype=torch.int32)
    round_op.confidence_output = torch.zeros((2, state.capacity, 1), dtype=torch.float32)
    round_op.confidence_head = spy
    round_op.allocator = lambda confidence, slots, submitted, source_valid, prefix_lim, qlen: (
        torch.ones((4,), dtype=torch.bool)
    )
    round_op.world = 1
    round_op.fused_gather = False
    round_op.broadcast = None
    round_op.validation = None
    round_op.validation_shape = None
    round_op.copy_drafting = False
    round_op.coupled_gumbel = True
    round_op._can_defer_early_prefetch = False
    round_op()
    assert len(spy.calls) == 1
    called_proposal, called_kwargs = spy.calls[0]
    assert called_proposal is proposal
    assert "causal_mask" in called_kwargs
    causal_kw = called_kwargs["causal_mask"]
    assert causal_kw.dtype == torch.bool and causal_kw.tolist() == [
        False, False, True, True
    ]
    assert "coupled" in called_kwargs
    assert called_kwargs["coupled"].tolist() == [0, 0, 1, 0]
    temp_only = SimpleNamespace(
        requests=SimpleNamespace(
            capacity=4,
            temperature=torch.tensor([0.0, 0.7, 0.7, 0.7], dtype=torch.float32),
            top_k=torch.tensor([-1, 1, -1, 40], dtype=torch.int32),
        )
    )
    slots_t = torch.arange(4, dtype=torch.int32)
    mask = ps._stochastic_causal_mask_tensor(temp_only, slots_t)
    assert mask.dtype == torch.bool and mask.tolist() == [False, False, True, True]
    missing = SimpleNamespace(requests=SimpleNamespace(capacity=4))
    assert ps._stochastic_causal_mask_tensor(missing, slots_t).tolist() == [
        True, True, True, True
    ]
    no_topk = SimpleNamespace(
        requests=SimpleNamespace(
            capacity=2,
            parameters=torch.tensor(
                [[0.0, 1.0, 0.0, 1.0, 0.0, 0.0], [0.7, 1.0, 0.0, 1.0, 0.0, 0.0]],
                dtype=torch.float32,
            ),
        )
    )
    assert ps._stochastic_causal_mask_tensor(
        no_topk, torch.tensor([0, 1], dtype=torch.int32)
    ).tolist() == [False, True]

    # (e) Kernel signature and staged wrapper exclusion for CF_MLP packed rounds.
    signature = inspect.signature(sd.cf_mlp_kernel.fn)
    parameter_names = list(signature.parameters)
    assert "CausalMask" in parameter_names
    assert parameter_names.index("CausalMask") == parameter_names.index("ActiveDepth") + 1
    assert "HAS_CAUSAL_MASK" in signature.parameters
    assert signature.parameters["HAS_CAUSAL_MASK"].default is False
    policy = replace(
        DeepSeek41TP3Policy(
            world_size=4,
            prefill_chunk_size=4096,
            row_shard_prefill=False,
            row_shard_attention=False,
        ),
        prefill=replace(PrefillSchedulePolicy(), staged_compile=True),
    )
    assert policy.prefill.staged_compile is True
    wrapped_calls = []

    def _fake_wrapper_init(self, forward, *, name, policy=None):
        wrapped_calls.append((type(self).__name__, forward, name, policy))
        self.forward = forward
        self.staged_name = name
        self._policy = policy

    monkeypatch.setattr(
        staged.StagedPackedSpeculativeForward, "__init__", _fake_wrapper_init
    )
    cfmlp_round = object.__new__(staged.PreparedPackedSpeculativeRound)
    cfmlp_round.target = SimpleNamespace(decoder=SimpleNamespace())
    cfmlp_round.source = SimpleNamespace()
    cfmlp_round.confidence_head = SimpleNamespace(confidence_mlp=weights.clone())
    result = staged.wrap_staged_forward(
        cfmlp_round, kind="speculative", name="cfmlp-packed", policy=policy
    )
    assert result is cfmlp_round
    plain_round = object.__new__(staged.PreparedPackedSpeculativeRound)
    plain_round.target = SimpleNamespace(decoder=SimpleNamespace())
    plain_round.source = SimpleNamespace()
    plain_round.confidence_head = SimpleNamespace(confidence_mlp=None)
    result = staged.wrap_staged_forward(
        plain_round, kind="speculative", name="plain-packed", policy=policy
    )
    assert isinstance(result, staged.StagedPackedSpeculativeForward)
    assert wrapped_calls and wrapped_calls[-1][1] is plain_round


def test_wave3_2_w3rn02_reject_vp_dependent_flags_at_tp1(monkeypatch, tmp_path):
    from dataclasses import fields

    from hyperflare_recipes.recipes.deepseek41 import bootstrap
    from hyperflare_recipes.recipes.deepseek41.recipe import (
        DeepSeek41Checkpoint,
        RECIPE,
        DeepSeek41Parameters,
    )
    from ignition.declaration import Checkpoint
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    sidecar = str(_cfmlp_sidecar_path(tmp_path))
    base_checkpoint = RECIPE.checkpoints[0]
    trellis_checkpoint = DeepSeek41Checkpoint(
        **{field.name: getattr(base_checkpoint, field.name) for field in fields(Checkpoint)},
        trellismx_sidecar_bytes=1 << 30,
    )
    gpus4 = _sm12_gpus((12, 1), 4)
    gpus1 = _sm12_gpus((12, 1), 1)
    cases = (
        ("--copy-drafting", {"copy_drafting": True}),
        ("--coupled-gumbel-speculation", {"coupled_gumbel_speculation": True}),
        ("--confidence-mlp-path", {"confidence_mlp_path": sidecar}),
    )
    for flag, extra in cases:
        for tiered in (False, True):
            params = replace(
                RECIPE.parameters,
                mla_compute_mode="auto",
                vocabulary_parallel_sampling=True,
                max_concurrency=4,
                **extra,
            )
            if tiered:
                params = replace(
                    params,
                    tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True),
                )
            assert params._requires_multi_rank_vp_flags() == (flag,)
            filter_ctx = ParameterContext(
                recipe=RECIPE,
                checkpoint=trellis_checkpoint,
                gpus=gpus4,
                world_size=None,
            )
            assert params.filter_world_sizes((1, 2, 4), filter_ctx) == (2, 4)
            assert 1 not in params._allowed_vocabulary_parallel_world_sizes(filter_ctx)
            ctx_tp1 = ParameterContext(
                recipe=RECIPE,
                checkpoint=trellis_checkpoint,
                gpus=gpus4,
                world_size=1,
            )
            with pytest.raises(UsageError, match="TP >= 2"):
                params.validate(ctx_tp1)
            ctx_tp4 = ParameterContext(
                recipe=RECIPE,
                checkpoint=trellis_checkpoint,
                gpus=gpus4,
                world_size=4,
            )
            params.validate(ctx_tp4)
            # Explicit tensor_parallel=1 rejects with world_size unset.
            ctx_unset = ParameterContext(
                recipe=RECIPE,
                checkpoint=trellis_checkpoint,
                gpus=gpus4,
                world_size=None,
            )
            with pytest.raises(UsageError, match="TP >= 2"):
                replace(params, tensor_parallel=1).validate(ctx_unset)
            # Non-probe single-GPU context rejects.
            with monkeypatch.context() as mp:
                mp.setattr(
                    DeepSeek41Parameters,
                    "_is_single_gpu_probe",
                    staticmethod(lambda gpus_arg: False),
                )
                ctx_one = ParameterContext(
                    recipe=RECIPE,
                    checkpoint=trellis_checkpoint,
                    gpus=gpus1,
                    world_size=None,
                )
                with pytest.raises(UsageError, match="TP >= 2"):
                    params.validate(ctx_one)
            # PreparationConfig rejects TP1 devices.
            with pytest.raises(ValueError, match="TP >= 2"):
                bootstrap.PreparationConfig(parameters=params, devices=(0,))
            # SM103 single-GPU rejection still reports SM103 before the TP check.
            if not tiered:
                sm103_context = ParameterContext(
                    recipe=RECIPE,
                    checkpoint=base_checkpoint,
                    gpus=_sm12_gpus((10, 3), 1),
                    world_size=1,
                )
                with pytest.raises(UsageError, match="SM103"):
                    params.validate(sm103_context)
            # Direct rank implementation rejects before touching CUDA.
            config_stub = SimpleNamespace(
                devices=(0,),
                copy_drafting=extra.get("copy_drafting", False),
                coupled_gumbel_speculation=extra.get(
                    "coupled_gumbel_speculation", False
                ),
                confidence_mlp_path=extra.get("confidence_mlp_path"),
            )
            cuda_calls = []
            with monkeypatch.context() as mp:
                mp.setattr(
                    torch.cuda, "set_device",
                    lambda *args, **kwargs: cuda_calls.append((args, kwargs)),
                )
                with pytest.raises(UsageError, match="TP >= 2"):
                    bootstrap._prepare_rank_impl(
                        tmp_path, config_stub, rank=0, group=None, core_storage=object()
                    )
            assert not cuda_calls


def test_wave3_2_w3r11_post_prepare_manifest_parameters_zero_toctou(
    monkeypatch, tmp_path
):
    import hashlib

    from hyperflare_recipes.components import split_draft as sd
    from hyperflare_recipes.recipes.deepseek41 import recipe as recipe_mod
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.weights import DSparkWeights
    from ignition.parameters import ParameterContext, ParameterScope
    from ignition.preparation import rank_group

    sidecar = tmp_path / "confidence_mlp_sidecar.bin"
    original_bytes = _cfmlp_sidecar_path(tmp_path).read_bytes()
    sidecar.write_bytes(original_bytes)
    expected_digest = hashlib.sha256(original_bytes).hexdigest()
    sidecar_reads = {"count": 0}
    original_read_bytes = Path.read_bytes

    def _counting_read_bytes(self):
        if Path(self).resolve() == sidecar.resolve():
            sidecar_reads["count"] += 1
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)
    parameters = replace(
        RECIPE.parameters,
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
        max_concurrency=4,
        confidence_mlp_path=str(sidecar),
    )
    plan_recipe = replace(RECIPE, preparation_capabilities=((12, 1),))
    plan = SimpleNamespace(
        recipe=plan_recipe,
        checkpoint=RECIPE.checkpoints[0],
        gpus=_sm12_gpus((12, 1), 4),
        parameters=parameters,
        world_size=4,
        speculation=parameters.speculation,
        hub_cache=None,
        minimum_pages=8,
        sm103=None,
        tuning_replica=None,
        declared_context=4096,
        snapshots=1,
        costs=SimpleNamespace(state_row_bytes=3_043_840),
        headroom_bytes=4 << 30,
        reserve_bytes=0,
        parameter_context=None,
    )

    class _CpuDraftLoader:
        device = torch.device("cpu")
        block_size = 32
        draft_body_quantization = None
        config = SimpleNamespace(
            text={"hidden_size": 128},
            draft=SimpleNamespace(layers=1),
        )
        shard = SimpleNamespace(
            world_size=1,
            padded_partition=lambda size, alignment=64: (0, size),
        )

        def __init__(self, sidecar_path):
            self.confidence_mlp_path = sidecar_path

        def load_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            del name, dtype, extent, temporary
            return torch.zeros((4, 4), dtype=torch.float32)

        def load_linear(self, prefix, rows=None):
            del prefix, rows
            return torch.zeros((128, 128), dtype=torch.float32)

        def load_linear_group(self, names):
            del names
            return torch.zeros((512, 128), dtype=torch.float32)

        def load_layer(self, layer, *, draft=False):
            del draft
            return SimpleNamespace(index=layer)

        def load_padded_tensor(self, name, *, rows, temporary=False):
            del name, rows, temporary
            return torch.zeros((4, 4), dtype=torch.float32)

    prepare_calls = {}

    def _fake_prepare_group(
        snapshot_arg, config_arg, prepare_rank_arg, *,
        progress=None, core_storage=None, ranks=None, checkpoint=None,
    ):
        del prepare_rank_arg, progress, core_storage, ranks, checkpoint
        prepare_calls["snapshot"] = snapshot_arg
        assert len(config_arg.devices) == 4
        path = config_arg.parameters.confidence_mlp_path
        assert path is not None
        reads_before = sidecar_reads["count"]
        draft = DSparkWeights.load(_CpuDraftLoader(path))
        assert sidecar_reads["count"] - reads_before == 1
        assert draft.confidence_mlp_sha256 == expected_digest
        prepare_calls["digest"] = draft.confidence_mlp_sha256
        return SimpleNamespace(
            server_config={},
            memory_report={"confidence_mlp_sha256": draft.confidence_mlp_sha256},
        )

    monkeypatch.setattr(rank_group, "prepare_group", _fake_prepare_group)
    recipe_mod.clear_prepared_confidence_mlp_digest(sidecar, recipe=plan_recipe)
    try:
        prepared = recipe_mod.prepare(
            tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None
        )
        assert prepare_calls["digest"] == expected_digest
        assert prepared.memory_report["confidence_mlp_sha256"] == expected_digest
        # Overwrite the sidecar with different valid 5,536-byte weights.
        weights = sd.load_confidence_mlp_weights(sidecar)
        mutated = weights.clone()
        mutated[30:990] = mutated[30:990] + 0.01
        sd.validate_confidence_mlp_weights(mutated)
        mutated_bytes = mutated.numpy().astype("<f4").tobytes()
        assert len(mutated_bytes) == sd.CF_MLP_BYTES
        assert hashlib.sha256(mutated_bytes).hexdigest() != expected_digest
        sidecar.write_bytes(mutated_bytes)
        post_params = replace(plan.parameters, tensor_parallel=4)
        context = ParameterContext(
            recipe=plan_recipe,
            checkpoint=plan.checkpoint,
            root=post_params,
            defaults=plan_recipe.parameters,
            gpus=plan.gpus,
            world_size=4,
        )
        sidecar_reads["count"] = 0
        manifest = {
            key: (scope, value)
            for key, scope, value in post_params.manifest_parameters(context)
        }
        assert sidecar_reads["count"] == 0
        assert manifest["deepseek41.confidence_mlp_sha256"] == (
            ParameterScope.TARGET_WEIGHT,
            expected_digest,
        )
        sidecar.unlink()
        sidecar_reads["count"] = 0
        manifest_after_delete = {
            key: (scope, value)
            for key, scope, value in post_params.manifest_parameters(context)
        }
        assert sidecar_reads["count"] == 0
        assert manifest_after_delete["deepseek41.confidence_mlp_sha256"] == (
            ParameterScope.TARGET_WEIGHT,
            expected_digest,
        )

        # (a) Symlink retargeting after prepare() still hits logical path cache (0 reads).
        v1 = tmp_path / "v1.bin"
        v2 = tmp_path / "v2.bin"
        v1.write_bytes(original_bytes)
        v2.write_bytes(mutated_bytes)
        v1_digest = hashlib.sha256(original_bytes).hexdigest()
        v2_digest = hashlib.sha256(mutated_bytes).hexdigest()
        assert v1_digest != v2_digest
        link = tmp_path / "active_cfmlp.bin"
        link.symlink_to(v1)
        r1 = replace(RECIPE, preparation_capabilities=((12, 1),))
        r2 = replace(RECIPE, preparation_capabilities=((12, 1),))
        assert r1 is not r2 and r1 is not RECIPE and r2 is not RECIPE
        link_params = replace(parameters, confidence_mlp_path=str(link))
        plan_r1 = SimpleNamespace(**{**plan.__dict__, "recipe": r1, "parameters": link_params})
        link_reads = {"count": 0}
        link_targets = {v1.resolve(), v2.resolve()}

        def _counting_link_read_bytes(self):
            p = Path(self)
            try:
                resolved = p.resolve()
            except OSError:
                resolved = p
            if resolved in link_targets or p == link:
                link_reads["count"] += 1
            return original_read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", _counting_link_read_bytes)
        recipe_mod.clear_prepared_confidence_mlp_digest(link, recipe=r1)
        recipe_mod.clear_prepared_confidence_mlp_digest(link, recipe=r2)
        recipe_mod.clear_prepared_confidence_mlp_digest(link, recipe=RECIPE)
        try:
            # Override _fake_prepare_group's read counter assertion using link_reads.
            def _fake_prepare_group_link(
                snapshot_arg, config_arg, prepare_rank_arg, *,
                progress=None, core_storage=None, ranks=None, checkpoint=None,
            ):
                del snapshot_arg, prepare_rank_arg, progress, core_storage, ranks, checkpoint
                path = config_arg.parameters.confidence_mlp_path
                draft = DSparkWeights.load(_CpuDraftLoader(path))
                return SimpleNamespace(
                    server_config={},
                    memory_report={"confidence_mlp_sha256": draft.confidence_mlp_sha256},
                )

            monkeypatch.setattr(rank_group, "prepare_group", _fake_prepare_group_link)
            prepared_r1 = recipe_mod.prepare(
                tmp_path, plan_r1, compile_forwards=False, kernel_cache=None, progress=None
            )
            assert prepared_r1.memory_report["confidence_mlp_sha256"] == v1_digest
            # Retarget symlink link -> v2.bin after prepare().
            link.unlink()
            link.symlink_to(v2)
            post_link_params = replace(link_params, tensor_parallel=4)
            ctx_r1 = ParameterContext(
                recipe=r1, checkpoint=plan.checkpoint, root=post_link_params,
                defaults=r1.parameters, gpus=plan.gpus, world_size=4,
            )
            link_reads["count"] = 0
            manifest_r1 = {
                key: (scope, value)
                for key, scope, value in post_link_params.manifest_parameters(ctx_r1)
            }
            assert link_reads["count"] == 0
            assert manifest_r1["deepseek41.confidence_mlp_sha256"] == (
                ParameterScope.TARGET_WEIGHT, v1_digest,
            )

            # (b) Cross-instance isolation: r1's cached digest must NOT leak into r2 or RECIPE.
            ctx_r2 = ParameterContext(
                recipe=r2, checkpoint=plan.checkpoint, root=post_link_params,
                defaults=r2.parameters, gpus=plan.gpus, world_size=4,
            )
            link_reads["count"] = 0
            manifest_r2 = {
                key: (scope, value)
                for key, scope, value in post_link_params.manifest_parameters(ctx_r2)
            }
            assert link_reads["count"] == 1
            assert manifest_r2["deepseek41.confidence_mlp_sha256"] == (
                ParameterScope.TARGET_WEIGHT, v2_digest,
            )
            ctx_default = ParameterContext(
                recipe=RECIPE, checkpoint=plan.checkpoint, root=post_link_params,
                defaults=RECIPE.parameters, gpus=plan.gpus, world_size=4,
            )
            link_reads["count"] = 0
            manifest_default = {
                key: (scope, value)
                for key, scope, value in post_link_params.manifest_parameters(ctx_default)
            }
            assert link_reads["count"] == 1
            assert manifest_default["deepseek41.confidence_mlp_sha256"] == (
                ParameterScope.TARGET_WEIGHT, v2_digest,
            )
            # Clearing r1 must NOT clear r2's recorded entry.
            recipe_mod.record_prepared_confidence_mlp_digest(link, v2_digest, recipe=r2)
            recipe_mod.clear_prepared_confidence_mlp_digest(link, recipe=r1)
            assert recipe_mod._lookup_prepared_confidence_mlp_digest(link, recipe=r1) is None
            assert recipe_mod._lookup_prepared_confidence_mlp_digest(link, recipe=r2) == v2_digest
        finally:
            recipe_mod.clear_prepared_confidence_mlp_digest(link, recipe=r1)
            recipe_mod.clear_prepared_confidence_mlp_digest(link, recipe=r2)
            recipe_mod.clear_prepared_confidence_mlp_digest(link, recipe=RECIPE)
    finally:
        recipe_mod.clear_prepared_confidence_mlp_digest(sidecar)
        recipe_mod.clear_prepared_confidence_mlp_digest(sidecar, recipe=plan_recipe)


def test_preparation_config_accepts_full_recipe_capabilities_and_rejects_sm103_only(tmp_path):
    """Regression: RECIPE.preparation_capabilities includes (10, 3) alongside (8, 9)/(12, 0)/(12, 1).

    PreparationConfig.__post_init__ must allow Wave 3 flags when preparation_capabilities is the
    unmodified multi-arch RECIPE.preparation_capabilities tuple, while still failing closed on
    SM103-only capability tuples ((10, 3),).
    """
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    sidecar = _cfmlp_sidecar_path(tmp_path)
    assert (10, 3) in RECIPE.preparation_capabilities
    assert (8, 9) in RECIPE.preparation_capabilities
    assert (12, 1) in RECIPE.preparation_capabilities

    params = replace(
        RECIPE.parameters,
        mla_compute_mode="auto",
        max_concurrency=4,
        vocabulary_parallel_sampling=True,
        copy_drafting=True,
        coupled_gumbel_speculation=True,
        confidence_mlp_path=str(sidecar),
        certified_lm_head=True,
    )
    # Full multi-arch RECIPE.preparation_capabilities must succeed for TP4 and TP8.
    cfg_tp4 = PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=params,
        preparation_capabilities=RECIPE.preparation_capabilities,
    )
    assert cfg_tp4.copy_drafting is True
    assert cfg_tp4.coupled_gumbel_speculation is True
    assert cfg_tp4.confidence_mlp_path == str(sidecar)

    cfg_tp8 = PreparationConfig(
        devices=tuple(range(8)),
        parameters=params,
        preparation_capabilities=RECIPE.preparation_capabilities,
    )
    assert cfg_tp8.copy_drafting is True
    assert cfg_tp8.coupled_gumbel_speculation is True
    assert cfg_tp8.confidence_mlp_path == str(sidecar)

    # SM103-only capability tuples must still fail closed for each Wave 3 flag.
    for kw, msg in (
        ({"confidence_mlp_path": str(sidecar)}, "--confidence-mlp-path"),
        ({"coupled_gumbel_speculation": True}, "--coupled-gumbel-speculation"),
        ({"copy_drafting": True}, "--copy-drafting"),
    ):
        p_one = replace(
            RECIPE.parameters,
            mla_compute_mode="auto",
            max_concurrency=4,
            vocabulary_parallel_sampling=True,
            **kw,
        )
        with pytest.raises(ValueError, match=msg):
            PreparationConfig(
                devices=(0, 1, 2, 3),
                parameters=p_one,
                preparation_capabilities=((10, 3),),
            )


def test_live_device_sm103_guard_rejects_each_flag_and_accepts_sm89_sm120_sm121(
    monkeypatch, tmp_path
):
    """Exercise the live-device SM103 guard for each restricted flag independently."""
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        _validate_live_device_sm103_flags,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    import hyperflare_recipes.components.sm103 as sm103_mod

    sidecar = _cfmlp_sidecar_path(tmp_path)
    device = torch.device("cuda", 0)

    # When no restricted flag is enabled, is_sm103() must NOT be called (CPU-only tests safe).
    def _must_not_query(_dev):
        raise AssertionError("is_sm103 must not be queried when all restricted flags are off")

    monkeypatch.setattr(sm103_mod, "is_sm103", _must_not_query)
    plain_cfg = PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=replace(
            RECIPE.parameters,
            mla_compute_mode="auto",
            max_concurrency=4,
            vocabulary_parallel_sampling=True,
        ),
        preparation_capabilities=RECIPE.preparation_capabilities,
    )
    _validate_live_device_sm103_flags(plain_cfg, device)

    flag_cases = (
        ({"confidence_mlp_path": str(sidecar)}, "--confidence-mlp-path"),
        ({"coupled_gumbel_speculation": True}, "--coupled-gumbel-speculation"),
        ({"copy_drafting": True}, "--copy-drafting"),
        ({"certified_lm_head": True}, "--certified-lm-head"),
    )
    for cap in ((10, 3), (8, 9), (12, 0), (12, 1)):
        monkeypatch.setattr(
            sm103_mod,
            "is_sm103",
            lambda _dev, _cap=cap: _cap == (10, 3),
        )
        for kw, msg in flag_cases:
            cfg = PreparationConfig(
                devices=(0, 1, 2, 3),
                parameters=replace(
                    RECIPE.parameters,
                    mla_compute_mode="auto",
                    max_concurrency=4,
                    vocabulary_parallel_sampling=True,
                    **kw,
                ),
                preparation_capabilities=RECIPE.preparation_capabilities,
            )
            if cap == (10, 3):
                with pytest.raises(ValueError, match=msg):
                    _validate_live_device_sm103_flags(cfg, device)
            else:
                _validate_live_device_sm103_flags(cfg, device)


def test_coupled_gumbel_and_copy_greedy_survival_matches_helios_observed_prefix():
    """Verify survival != -1.0 iff depth < offered (Helios scheduler.rs:5223-5234)."""
    from hyperflare_recipes.components.vocabulary_sampling import (
        copy_verify_greedy_cpu,
        coupled_gumbel_verify_cpu,
    )

    vocab = 32
    depth = 7
    width = depth + 1
    # 5 rows covering: accepted < offered - 1, partial limit, all accepted, 0 accepted, limit == 1.
    batch = 5
    logits = torch.full((batch, width, vocab), -10.0, dtype=torch.float32)
    winners = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8],
        ],
        dtype=torch.int64,
    )
    for b in range(batch):
        for s in range(width):
            logits[b, s, int(winners[b, s])] = 100.0
    drafts = torch.tensor(
        [
            [1, 2, 9, 9, 9, 9, 9],  # limit=8 (offered=7), accepted=2 (< offered - 1)
            [1, 9, 9, 9, 9, 9, 9],  # limit=5 (offered=4), accepted=1 (< offered - 1)
            [1, 2, 3, 4, 5, 6, 7],  # limit=8 (offered=7), accepted=7 (all accepted)
            [9, 9, 9, 9, 9, 9, 9],  # limit=8 (offered=7), accepted=0
            [1, 2, 3, 4, 5, 6, 7],  # limit=1 (offered=0), accepted=0
        ],
        dtype=torch.int64,
    )
    limits = torch.tensor([8, 5, 8, 8, 1], dtype=torch.int32)
    expected_survival = [
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
    ]
    expected_accepted = [2, 1, 7, 0, 0]
    expected_offered = [7, 4, 7, 7, 0]

    greedy = copy_verify_greedy_cpu(logits, drafts, token_limits=limits)
    assert greedy["accepted_drafts"].tolist() == expected_accepted
    assert greedy["offered_drafts"].tolist() == expected_offered
    assert greedy["survival"].tolist() == expected_survival

    # With tiny T=1e-4 and +/-100 logit separation, Gumbel winners equal argmax deterministically.
    coupled = coupled_gumbel_verify_cpu(
        logits,
        drafts,
        temperature=torch.full((batch,), 1e-4, dtype=torch.float32),
        seeds=torch.arange(100, 100 + batch, dtype=torch.int64),
        consumed_tokens=torch.zeros((batch,), dtype=torch.int64),
        token_limits=limits,
    )
    assert coupled["accepted_drafts"].tolist() == expected_accepted
    assert coupled["offered_drafts"].tolist() == expected_offered
    assert coupled["survival"].tolist() == expected_survival

    # Invalid row (limit=0) must produce all -1.0 survival.
    bad_limits = torch.tensor([0, 8, 8, 8, 8], dtype=torch.int32)
    bad = coupled_gumbel_verify_cpu(
        logits,
        drafts,
        temperature=torch.full((batch,), 1e-4, dtype=torch.float32),
        seeds=torch.arange(100, 100 + batch, dtype=torch.int64),
        consumed_tokens=torch.zeros((batch,), dtype=torch.int64),
        token_limits=bad_limits,
    )
    assert bad["valid"][0].item() is False
    assert bad["survival"][0].tolist() == [-1.0] * depth


def test_sm89_policy_caps_packed_prefill_to_2048_while_sm121_keeps_full_chunk():
    """SM89 48 GB cards cap non-row-sharded packed prefill at P=2048; SM121 stays uncapped."""
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
        DeepSeek41TP3Policy,
        PrefillSchedulePolicy,
    )

    with pytest.raises(ValueError, match="packed_prefill_max_tokens"):
        PrefillSchedulePolicy(packed_prefill_max_tokens=0)
    with pytest.raises(ValueError, match="packed_prefill_max_tokens"):
        PrefillSchedulePolicy(packed_prefill_max_tokens=True)

    sm89_policy = DeepSeek41TP3Policy.resolve(
        world_size=8,
        prefill_chunk_size=8192,
        is_sm89=True,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    assert sm89_policy.prefill.packed_prefill_max_tokens == 2048

    sm89_cfg = PreparationConfig(
        devices=tuple(range(8)),
        parameters=replace(
            RECIPE.parameters,
            mla_compute_mode="auto",
            max_concurrency=32,
            prefill_chunk=8192,
            packed_prefill=True,
        ),
        policy=sm89_policy,
    )
    sm89_shapes = sm89_cfg.packed_prefill_shapes_for(all_reduce_capable=True)
    assert sm89_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
        (4, 512, 2048),
    )
    assert max(p for _, _, p in sm89_shapes) == 2048
    assert sm89_cfg.packed_prefill_shapes_for(all_reduce_capable=False) == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
    )

    sm121_policy = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=4096,
        is_sm121=True,
        is_roce=True,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    assert sm121_policy.prefill.packed_prefill_max_tokens is None
    sm121_cfg = PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=replace(
            RECIPE.parameters,
            max_concurrency=32,
            prefill_chunk=4096,
            packed_prefill=True,
        ),
        policy=sm121_policy,
    )
    sm121_shapes = sm121_cfg.packed_prefill_shapes_for(all_reduce_capable=True)
    assert (8, 1024, 4096) in sm121_shapes
    assert max(p for _, _, p in sm121_shapes) == 4096


def _philox4x32_10_u32(
    seeds: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact Philox4x32-10 matching Triton ``tl.philox`` (returns uint32 word 0 as int64)."""
    seed, x0, x1, x2, x3 = torch.broadcast_tensors(
        torch.as_tensor(seeds, dtype=torch.int64),
        torch.as_tensor(c0, dtype=torch.int64),
        torch.as_tensor(c1, dtype=torch.int64),
        torch.as_tensor(c2, dtype=torch.int64),
        torch.as_tensor(c3, dtype=torch.int64),
    )
    mask = 0xFFFFFFFF
    key0 = seed & mask
    key1 = (seed >> 32) & mask
    x0, x1, x2, x3 = x0 & mask, x1 & mask, x2 & mask, x3 & mask
    for _ in range(10):
        low0, high0 = _reference_mul32(x0, 0xD2511F53)
        low1, high1 = _reference_mul32(x2, 0xCD9E8D57)
        x0, x1, x2, x3 = (
            (high1 ^ x1 ^ key0) & mask,
            low1,
            (high0 ^ x3 ^ key1) & mask,
            low0,
        )
        key0 = (key0 + 0x9E3779B9) & mask
        key1 = (key1 + 0xBB67AE85) & mask
    return x0 & mask


def _block_verify_fp32_reference(
    target_probs: torch.Tensor,
    drafts: torch.Tensor,
    *,
    draft_probs: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    num_draws: int | None = None,
    offset: int = 0,
    world: int = 4,
    limit: int | None = None,
    target_valid: torch.Tensor | None = None,
    draft_valid: torch.Tensor | None = None,
    denom_mode: str = "fixed",
    has_target_fallback: bool = True,
    use_strict_lt: bool = False,
    from_raw_logits: bool = False,
    return_survivals: bool = False,
):
    """Strict FP32 + bit-exact Philox4x32-10 mirror of ``_distribution_masses`` + ``_selected_records`` + ``_correction_tiles`` + ``_correction_records`` + ``_complete_block``.

    Matches production validity checks (non-negative finite probabilities, aggregate mass
    tolerance ``1e-4``, token bounds ``0 <= tok < vocab``, ``target_valid``/``draft_valid``),
    target-supported fallback words 3..4, and output masking on invalid rows (``accepted=0``,
    ``next_token=-1``, ``survivals=-1.0``).
    """
    from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN

    width, vocab = target_probs.shape
    assert vocab % world == 0
    local = vocab // world
    eff_limit = width if limit is None else int(limit)
    assert 1 <= eff_limit <= width
    assert drafts.shape == (width - 1,)
    point_mass = draft_probs is None
    if not point_mass:
        assert draft_probs.shape == (width - 1, vocab)

    if seeds is None:
        assert num_draws is not None and num_draws >= 1
        raw_seeds = torch.arange(1, num_draws + 1, dtype=torch.int64)
    else:
        raw_seeds = torch.as_tensor(seeds, dtype=torch.int64).reshape(-1)
        num_draws = int(raw_seeds.numel())
    target_seeds = raw_seeds ^ int(TARGET_RNG_DOMAIN)

    t_valid = torch.ones((width,), dtype=torch.bool) if target_valid is None else target_valid.to(torch.bool)
    d_valid = torch.ones((width - 1,), dtype=torch.bool) if draft_valid is None else draft_valid.to(torch.bool)

    def _softmax_fp32_sharded(raw_logits: torch.Tensor) -> torch.Tensor:
        raw = raw_logits.to(torch.float32)
        p_max = raw.max(dim=-1, keepdim=True).values
        ex = torch.where(raw > -float("inf"), torch.exp(raw - p_max), torch.zeros_like(raw))
        p_total = ex.view(raw.shape[0], world, local).sum(dim=2).sum(dim=1, keepdim=True)
        return ex / torch.where(p_total > 0.0, p_total, torch.ones_like(p_total))

    if from_raw_logits:
        p = _softmax_fp32_sharded(target_probs)
        q_dist = None if point_mass else _softmax_fp32_sharded(draft_probs)
    else:
        p = target_probs.to(torch.float32)
        q_dist = None if point_mass else draft_probs.to(torch.float32)

    # Production distribution element checks (vocabulary_sampling.py:3234-3241):
    # reject negative, NaN, and +inf/-inf; upper bound is governed by aggregate mass tolerance.
    p_elem_ok = bool((torch.isfinite(p[:eff_limit]) & (p[:eff_limit] >= 0.0)).all())
    q_elem_ok = True if point_mass or eff_limit == 1 else bool(
        (torch.isfinite(q_dist[: eff_limit - 1]) & (q_dist[: eff_limit - 1] >= 0.0)).all()
    )

    # 1. _selected_records: FP32 shard mass & chosen p/q with strict token-bounds guard.
    p_shards = p.view(width, world, local)
    pmass = p_shards.sum(dim=2).sum(dim=1)  # [width], float32
    p_chosen = torch.zeros(width - 1, dtype=torch.float32)
    q_chosen = torch.zeros(width - 1, dtype=torch.float32)
    qmass = torch.zeros(width - 1, dtype=torch.float32)
    tokens_in_bounds = True
    for step in range(eff_limit - 1):
        tok = int(drafts[step].item())
        if not (0 <= tok < vocab):
            tokens_in_bounds = False
            continue
        owner = tok // local
        tok_off = tok % local
        p_chosen[step] = p_shards[step, owner, tok_off]
        if point_mass:
            q_chosen[step] = torch.tensor(1.0, dtype=torch.float32)
            qmass[step] = torch.tensor(1.0, dtype=torch.float32)
        else:
            q_shards = q_dist[step].view(world, local)
            q_chosen[step] = q_shards[owner, tok_off]
            qmass[step] = q_shards.sum(dim=1).sum(dim=0)

    # 2. Pure FP32 log_prefix / prefix matching _correction_tiles & _complete_block.
    zero_f = torch.tensor(0.0, dtype=torch.float32)
    one_f = torch.tensor(1.0, dtype=torch.float32)
    ninf_f = torch.tensor(-float("inf"), dtype=torch.float32)
    prefix_before = torch.zeros((width,), dtype=torch.float32)
    prefix_after = torch.zeros((width - 1,), dtype=torch.float32)
    log_prefix = zero_f.clone()
    for step in range(eff_limit):
        prefix_before[step] = torch.exp(log_prefix) if bool(log_prefix > ninf_f) else zero_f
        if step < eff_limit - 1:
            pv = p_chosen[step]
            qv = q_chosen[step]
            if bool((pv > zero_f) & (qv > zero_f)):
                log_prefix = torch.minimum(log_prefix + torch.log(pv) - torch.log(qv), zero_f)
            else:
                log_prefix = ninf_f
            prefix_after[step] = torch.exp(log_prefix) if bool(log_prefix > ninf_f) else zero_f

    # 3. _correction_tiles + _correction_records (pure FP32 + target-supported fallback words 3..4).
    correction = torch.zeros((eff_limit, vocab), dtype=torch.float32)
    for step in range(eff_limit):
        if step < eff_limit - 1:
            if point_mass:
                q_vec = torch.zeros(vocab, dtype=torch.float32)
                tok = int(drafts[step].item())
                if 0 <= tok < vocab:
                    q_vec[tok] = one_f
            else:
                q_vec = q_dist[step]
            correction[step] = torch.maximum(prefix_before[step] * p[step] - q_vec, zero_f)
        else:
            correction[step] = p[step]
    res_mass = correction.view(eff_limit, world, local).sum(dim=2).sum(dim=1)  # [eff_limit], float32

    pos_idx = torch.arange(eff_limit, dtype=torch.int64) + int(offset)
    tok_idx = torch.arange(vocab, dtype=torch.int64)
    gumbel = _independent_gumbel_noise(
        target_seeds[:, None, None],
        pos_idx[None, :, None],
        tok_idx[None, None, :],
    ).to(torch.float32)
    rank_offsets = (torch.arange(world, dtype=torch.int64) * local).view(1, 1, world)

    def _reduce_gumbel(dist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos_mask = dist > zero_f
        log_d = torch.where(pos_mask, torch.log(torch.where(pos_mask, dist, torch.ones_like(dist))), ninf_f)
        sc = torch.where(pos_mask.unsqueeze(0), log_d.unsqueeze(0) + gumbel, ninf_f)
        sh_sc = sc.view(num_draws, eff_limit, world, local)
        sh_max, sh_arg = sh_sc.max(dim=3)
        sh_tok = sh_arg + rank_offsets
        best_sc, best_rk = sh_max.max(dim=2)
        best_tok = sh_tok.gather(2, best_rk.unsqueeze(2)).squeeze(2)
        return best_sc, best_tok

    corr_score, corr_token = _reduce_gumbel(correction)
    fb_score, fb_token = _reduce_gumbel(p[:eff_limit])

    # 4. _complete_block forward acceptance loop in strict FP32 + exact Philox4x32-10.
    tol_f = torch.tensor(1e-4, dtype=torch.float32)
    valid_static = bool(
        p_elem_ok
        and q_elem_ok
        and tokens_in_bounds
        and bool(t_valid[:eff_limit].all())
        and (torch.abs(pmass[:eff_limit] - one_f) <= tol_f).all()
        and (
            eff_limit == 1
            or (
                bool(d_valid[: eff_limit - 1].all())
                and (torch.abs(qmass[: eff_limit - 1] - one_f) <= tol_f).all()
                and (q_chosen[: eff_limit - 1] > zero_f).all()
            )
        )
    )
    accepted = torch.zeros(num_draws, dtype=torch.int64)
    step_probs = torch.zeros((num_draws, width - 1), dtype=torch.float32)
    if eff_limit > 1:
        step_counters = torch.arange(eff_limit - 1, dtype=torch.int64) + int(offset)
        bits = _philox4x32_10_u32(
            target_seeds[:, None],
            step_counters[None, :] & 0xFFFFFFFF,
            (step_counters[None, :] >> 32) & 0xFFFFFFFF,
            torch.zeros((), dtype=torch.int64),
            torch.zeros((), dtype=torch.int64),
        )
        draws = (
            bits.to(torch.float32) + torch.tensor(0.5, dtype=torch.float32)
        ) * torch.tensor(2.3283064365386963e-10, dtype=torch.float32)
        for step in range(eff_limit - 1):
            pref = prefix_after[step]
            next_has_winner = corr_score[:, step + 1] > ninf_f
            if step < eff_limit - 2:
                mass_next = res_mass[step + 1]
                if denom_mode == "legacy_left_to_right":
                    denom = (mass_next + one_f) - pref
                    prob = torch.full((num_draws,), float((mass_next / denom) if bool(denom > zero_f) else one_f), dtype=torch.float32)
                else:
                    prefix_ok = bool((pref == pref) & (pref >= zero_f))
                    one_minus_prefix = (one_f - pref) if (prefix_ok and bool(pref < one_f)) else (zero_f if prefix_ok else one_f)
                    eff_mass = torch.where(next_has_winner & (mass_next > zero_f), mass_next, zero_f)
                    denom = eff_mass + one_minus_prefix
                    prob = torch.where(
                        torch.full((num_draws,), prefix_ok and bool(one_minus_prefix <= zero_f), dtype=torch.bool),
                        one_f,
                        torch.where(denom > zero_f, eff_mass / denom, one_f),
                    )
            else:
                prob = torch.full((num_draws,), float(pref), dtype=torch.float32)
            take = (draws[:, step] < prob) if use_strict_lt else (draws[:, step] <= prob)
            accepted = torch.where(take, torch.full_like(accepted, step + 1), accepted)
            step_probs[:, step] = torch.where(prob == prob, prob.clamp(0.0, 1.0), zero_f)

    survivals = torch.full((num_draws, width - 1), -1.0, dtype=torch.float32)
    suffix = torch.zeros(num_draws, dtype=torch.float32)
    for step in range(eff_limit - 2, -1, -1):
        h = step_probs[:, step]
        suffix = torch.minimum(suffix + h * (one_f - suffix), one_f)
        survivals[:, step] = suffix

    draw_idx = torch.arange(num_draws, dtype=torch.int64)
    chosen_corr = corr_score[draw_idx, accepted]
    chosen_corr_tok = corr_token[draw_idx, accepted]
    if has_target_fallback:
        use_corr = chosen_corr > ninf_f
        chosen_score = torch.where(use_corr, chosen_corr, fb_score[draw_idx, accepted])
        next_tokens = torch.where(use_corr, chosen_corr_tok, fb_token[draw_idx, accepted])
    else:
        chosen_score = chosen_corr
        next_tokens = chosen_corr_tok
    valid = torch.full((num_draws,), valid_static, dtype=torch.bool) & (chosen_score > ninf_f)
    # Mirror _complete_block output masking on invalid rows.
    accepted = torch.where(valid, accepted, torch.zeros_like(accepted))
    next_tokens = torch.where(valid, next_tokens, torch.full_like(next_tokens, -1))
    survivals = torch.where(valid[:, None], survivals, torch.full_like(survivals, -1.0))
    if return_survivals:
        return accepted, next_tokens, valid, survivals
    return accepted, next_tokens, valid


def _run_triton_full_pipeline_interpreted() -> dict[str, object]:
    """Execute the LITERAL 4-shard production verification kernels under ``TRITON_INTERPRET=1``.

    Runs BOTH materialized (``_selected_records`` + ``_correction_tiles``) AND deferred
    (``_selected_records_deferred`` + ``_correction_tiles_deferred``) pipelines through
    ``_correction_records`` and ``_complete_block`` with 4 vocabulary shards, multiple
    tiles (``local=519, BLOCK=256, BLOCKS=3``), NaN-poisoned 5-word scratch, inactive
    batch rows (``batch=2, live_rows=1``), partial position groups, and nonzero-rank
    recovery across ``W in (16, 32, 64)``, plus 3-word legacy behavioral parity on R2.
    """
    import json
    import subprocess
    import sys

    driver = r"""
import json, math, sys
import numpy as np
import torch, triton
import triton.language as tl
from triton.runtime.interpreter import TensorHandle

# CPU interpreter shim for CUDA libdevice.log1p used inside _token_noise.
def _cpu_log1p(x):
    if hasattr(x, "handle"):
        return tl.tensor(TensorHandle(np.log1p(x.handle.data).astype(np.float32), x.handle.dtype), x.type)
    if isinstance(x, TensorHandle):
        return TensorHandle(np.log1p(x.data).astype(np.float32), x.dtype)
    return np.log1p(np.asarray(x, dtype=np.float32)).astype(np.float32)

import hyperflare_recipes.components.markov_sampling as ms
import hyperflare_recipes.components.vocabulary_sampling as vs
from ignition.components.sampling import RUNNING

ms.libdevice.log1p = _cpu_log1p

WORLD = 4
LOCAL = 519  # 3 tiles of 256 (multi-tile with partial tail tile)
VOCAB = WORLD * LOCAL
BLOCKS = triton.cdiv(LOCAL, 256)
BLOCK = 256
CAP = 4
BATCH = 2  # row 0 active, row 1 inactive (live_rows = 1)


def _norm_stats_4shards(raw_logits):
    # raw_logits: [BATCH, S, VOCAB] -> per-rank [BATCH, S, 4] matching _score_tiles norm_stats.
    b, s, v = raw_logits.shape
    rmax = raw_logits.max(dim=-1).values  # [b, s]
    ex = torch.where(raw_logits > -float("inf"), torch.exp(raw_logits - rmax.unsqueeze(-1)), torch.zeros_like(raw_logits))
    rtot = ex.view(b, s, WORLD, LOCAL).sum(dim=3).sum(dim=2)  # [b, s]
    winner = raw_logits.argmax(dim=-1).to(torch.float32)  # [b, s]
    per_rank = []
    for rk in range(WORLD):
        sh = ex[:, :, rk * LOCAL : (rk + 1) * LOCAL]
        sh_mass = sh.sum(dim=-1) / torch.where(rtot > 0.0, rtot, torch.ones_like(rtot))
        ns = torch.stack((rmax, rtot, sh_mass, winner), dim=-1).to(torch.float32).contiguous()
        per_rank.append(ns)
    return per_rank, (ex / torch.where(rtot > 0.0, rtot, torch.ones_like(rtot)).unsqueeze(-1)).to(torch.float32)


def _run_case(
    *,
    width,
    limit,
    seed,
    t_logits,
    q_logits,
    drafts_row0,
    point_mass,
    deferred,
    partial_words=5,
    has_target_fallback=True,
    live_rows_val=1,
    draft_override_row0=None,
):
    words = vs.verification_summary_words(width)
    t_ns_ranks, t_probs = _norm_stats_4shards(t_logits)
    if not point_mass:
        q_ns_ranks, q_probs = _norm_stats_4shards(q_logits)
    else:
        q_ns_ranks, q_probs = None, None

    drafts = torch.zeros((BATCH, width - 1), dtype=torch.int64)
    drafts[0, : len(drafts_row0)] = torch.tensor(drafts_row0, dtype=torch.int64)
    if draft_override_row0 is not None:
        drafts[0, 0] = int(draft_override_row0)
    draft_valid = torch.ones((BATCH, width - 1), dtype=torch.bool)
    target_valid = torch.ones((BATCH, width), dtype=torch.bool)
    limits = torch.tensor([limit, 0], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    gens = torch.tensor([5, 5], dtype=torch.int64)
    live_rows = torch.tensor([live_rows_val], dtype=torch.int32)
    state_gen = torch.full((CAP,), 5, dtype=torch.int64)
    state_status = torch.full((CAP,), RUNNING, dtype=torch.int32)
    seeds = torch.full((CAP,), seed, dtype=torch.int64)
    rng_gen = torch.full((CAP,), 5, dtype=torch.int64)
    rng_off = torch.zeros((CAP,), dtype=torch.int64)
    params = torch.zeros((CAP, 6), dtype=torch.float32)
    params[:, 0] = 1.0  # T = 1.0
    params[:, 1] = 1.0  # top_p = 1.0
    params[:, 3] = 1.0  # repeat = 1.0

    selected_gathered = torch.zeros((BATCH, WORLD * words), dtype=torch.float32)
    for rk in range(WORLD):
        v_off = torch.tensor([rk * LOCAL], dtype=torch.int32)
        sel_rk = torch.full((BATCH, words), float("nan"), dtype=torch.float32)
        if deferred:
            p_sh = t_logits[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            q_sh = p_sh if point_mass else q_logits[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            vs._selected_records_deferred[(BATCH, 1, 1)](
                v_off, p_sh, q_sh, drafts,
                t_ns_ranks[rk], t_ns_ranks[rk] if point_mass else q_ns_ranks[rk],
                target_valid, draft_valid, params, slots, sel_rk, limits, None, None, drafts,
                CAPACITY=CAP, LOCAL=LOCAL, WIDTH=width, WORDS=words, PARAMETERS=6,
                HAS_LIMITS=True, HAS_INDICES=False, POINT_MASS_PROPOSAL=point_mass, HAS_COPY_MASK=False,
            )
        else:
            p_sh = t_probs[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            q_sh = p_sh if point_mass else q_probs[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            # Precompute tile masses per shard cleanly like _score_tiles.
            p_tm = torch.zeros((BATCH, width, BLOCKS), dtype=torch.float32)
            q_tm = None if point_mass else torch.zeros((BATCH, width - 1, BLOCKS), dtype=torch.float32)
            for blk in range(BLOCKS):
                c0, c1 = blk * BLOCK, min((blk + 1) * BLOCK, LOCAL)
                p_tm[:, :, blk] = p_sh[:, :, c0:c1].sum(dim=-1)
                if not point_mass:
                    q_tm[:, :, blk] = q_sh[:, :, c0:c1].sum(dim=-1)
            part_dummy = torch.full((BATCH, width, partial_words, BLOCKS), float("nan"), dtype=torch.float32)
            vs._selected_records[(BATCH, 1, 1)](
                v_off, p_sh, q_sh, drafts, part_dummy, p_tm, p_tm if point_mass else q_tm,
                sel_rk, limits, None, None, drafts,
                LOCAL=LOCAL, WIDTH=width, BLOCKS=BLOCKS, PAD=triton.next_power_of_2(BLOCKS),
                WORDS=words, PRECOMPUTED_MASSES=True, HAS_LIMITS=True, HAS_INDICES=False,
                POINT_MASS_PROPOSAL=point_mass, HAS_COPY_MASK=False, PARTIAL_WORDS=partial_words,
            )
        selected_gathered[:, rk * words : (rk + 1) * words] = sel_rk

    residual_gathered = torch.full((BATCH * width, WORLD * words), float("nan"), dtype=torch.float32)
    pos_pad = 2
    pos_groups = triton.cdiv(width, pos_pad)
    for rk in range(WORLD):
        v_off = torch.tensor([rk * LOCAL], dtype=torch.int32)
        # NaN-poisoned scratch verifies every active & inactive partial slot is overwritten cleanly.
        partials = torch.full((BATCH, width, partial_words, BLOCKS), float("nan"), dtype=torch.float32)
        if deferred:
            p_sh = t_logits[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            q_arg = drafts if point_mass else q_logits[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            vs._correction_tiles_deferred[(BLOCKS, BATCH, pos_groups)](
                v_off, p_sh, q_arg,
                t_ns_ranks[rk], t_ns_ranks[rk] if point_mass else q_ns_ranks[rk],
                target_valid, draft_valid, params, selected_gathered, partials, limits,
                seeds, rng_gen, rng_off, slots, gens, None, None, live_rows, drafts, drafts,
                CAPACITY=CAP, LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=width, POS_PAD=pos_pad,
                WORLD=WORLD, RANK_PAD=WORLD, BLOCKS=BLOCKS, BLOCK=BLOCK,
                HAS_LIMITS=True, WORDS=words, PARAMETERS=6, HAS_INDICES=False,
                POINT_MASS_PROPOSAL=point_mass, BATCH=BATCH, HAS_LIVE_ROWS=True,
                HAS_COPY_MASK=False, PARTIAL_WORDS=partial_words,
            )
        else:
            p_sh = t_probs[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            q_arg = drafts if point_mass else q_probs[:, :, rk * LOCAL : (rk + 1) * LOCAL].contiguous()
            vs._correction_tiles[(BLOCKS, BATCH, pos_groups)](
                v_off, p_sh, q_arg, selected_gathered, partials, limits,
                seeds, rng_gen, rng_off, slots, gens, None, None, drafts, drafts,
                CAPACITY=CAP, LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=width, POS_PAD=pos_pad,
                WORLD=WORLD, RANK_PAD=WORLD, BLOCKS=BLOCKS, BLOCK=BLOCK,
                HAS_LIMITS=True, WORDS=words, HAS_INDICES=False,
                POINT_MASS_PROPOSAL=point_mass, HAS_COPY_MASK=False, PARTIAL_WORDS=partial_words,
            )
        res_rk = torch.full((BATCH * width, words), float("nan"), dtype=torch.float32)
        vs._correction_records[(BATCH * width, 1, 1)](
            partials, res_rk,
            BLOCKS=BLOCKS, PAD=triton.next_power_of_2(BLOCKS), WORDS=words,
            PARTIAL_WORDS=partial_words,
        )
        residual_gathered[:, rk * words : (rk + 1) * words] = res_rk

    tokens = torch.full((BATCH, width), -1, dtype=torch.int64)
    count = torch.zeros((BATCH,), dtype=torch.int32)
    accepted = torch.zeros((BATCH,), dtype=torch.int32)
    offered = torch.zeros((BATCH,), dtype=torch.int32)
    valid = torch.zeros((BATCH,), dtype=torch.bool)
    incr = torch.zeros((BATCH,), dtype=torch.int64)
    surv = torch.full((BATCH, width - 1), -1.0, dtype=torch.float32)
    vs._complete_block[(BATCH, 1, 1)](
        selected_gathered, residual_gathered, drafts, draft_valid, target_valid, limits,
        slots, gens, live_rows, state_gen, state_status, seeds, rng_gen, rng_off,
        tokens, count, accepted, offered, valid, incr, surv,
        WIDTH=width, WORLD=WORLD, RANK_PAD=WORLD, CAPACITY=CAP, BATCH=BATCH, VOCAB=VOCAB,
        RUNNING=RUNNING, RESERVATION=4 * ((width + 4) // 4), HAS_LIMITS=True,
        WORDS=words, SURVIVAL=width - 1, POSITIONS=width,
        HAS_TARGET_FALLBACK=has_target_fallback,
    )
    return {
        "row0": [int(accepted[0]), int(count[0]), bool(valid[0]), tokens[0, :limit].tolist(), surv[0, :max(limit - 1, 0)].tolist()],
        "row1": [int(accepted[1]), int(count[1]), bool(valid[1]), tokens[1, :2].tolist(), surv[1, :2].tolist()],
    }


out = {}
eps_55 = float(55.0 * (2.0 ** -24))
# Nonzero-rank token IDs: rank 1 token 520 (= 519 + 1), rank 3 token 1801 (= 3*519 + 244).
ALT_RANK1 = LOCAL + 1
REC_RANK3 = 3 * LOCAL + 244

for width in (16, 32, 64):
    # R1 point-mass absorption (rank 1 alternative token 520, limit=3 -> partial pos group!).
    t_r1 = torch.full((BATCH, width, VOCAB), -float("inf"), dtype=torch.float32)
    t_r1[:, 0, 0] = 0.0
    t_r1[:, 1, 0] = 0.0
    t_r1[:, 1, ALT_RANK1] = float(math.log(eps_55 / (1.0 - eps_55)))
    t_r1[:, 2:, 7] = 0.0
    for mode, deferred in (("mat", False), ("def", True)):
        out[f"r1_w{width}_{mode}"] = _run_case(
            width=width, limit=3, seed=3730007, t_logits=t_r1, q_logits=None,
            drafts_row0=[0, 0], point_mass=True, deferred=deferred,
        )

    # R2 neural empty residual (both 5-word recovery AND 3-word legacy HEAD parity).
    t_r2 = torch.full((BATCH, width, VOCAB), -float("inf"), dtype=torch.float32)
    q_r2 = torch.full((BATCH, width - 1, VOCAB), -float("inf"), dtype=torch.float32)
    t_r2[:, 0, 0], t_r2[:, 0, 1] = float(-(2.0 ** -24)), 0.0
    q_r2[:, 0, 0], q_r2[:, 0, 1] = 0.0, 0.0
    t_r2[:, 1, 55], t_r2[:, 1, 143] = -4.0, float(2.0 ** -18)
    q_r2[:, 1, 55], q_r2[:, 1, 143] = -4.0, 0.0
    t_r2[:, 2:, 7] = 0.0
    q_r2[:, 2:, 7] = 0.0
    for mode, deferred in (("mat", False), ("def", True)):
        out[f"r2_w{width}_{mode}_5w"] = _run_case(
            width=width, limit=3, seed=3730007, t_logits=t_r2, q_logits=q_r2,
            drafts_row0=[0, 55], point_mass=False, deferred=deferred,
            partial_words=5, has_target_fallback=True,
        )
        out[f"r2_w{width}_{mode}_3w_legacy"] = _run_case(
            width=width, limit=3, seed=3730007, t_logits=t_r2, q_logits=q_r2,
            drafts_row0=[0, 55], point_mass=False, deferred=deferred,
            partial_words=3, has_target_fallback=False,
        )

    # R3 zero-target neural counterexample with recovery token on NONZERO RANK 3 (1801)
    # across BOTH limit=2 AND limit=4 (3 consecutive zero-target drafts [168, 9, 9]).
    t_r3 = torch.full((BATCH, width, VOCAB), -float("inf"), dtype=torch.float32)
    q_r3 = torch.full((BATCH, width - 1, VOCAB), -float("inf"), dtype=torch.float32)
    t_r3[:, 0, REC_RANK3] = 0.0  # p_0(168)=0, p_0(1801 on rank 3)=1
    q_r3[:, 0, 168], q_r3[:, 0, REC_RANK3] = -17.0, 0.0
    t_r3[:, 1:, 7] = 0.0
    q_r3[:, 1:, 9] = 0.0
    for mode, deferred in (("mat", False), ("def", True)):
        out[f"r3_l2_w{width}_{mode}"] = _run_case(
            width=width, limit=2, seed=14770, t_logits=t_r3, q_logits=q_r3,
            drafts_row0=[168], point_mass=False, deferred=deferred,
        )
        out[f"r3_l4_w{width}_{mode}"] = _run_case(
            width=width, limit=4, seed=14770, t_logits=t_r3, q_logits=q_r3,
            drafts_row0=[168, 9, 9], point_mass=False, deferred=deferred,
        )

# Max-draw endpoint (limit=2, seed=26730645 -> draw == 1.0f) + negative draft invalidation.
t_max = torch.full((BATCH, 16, VOCAB), -float("inf"), dtype=torch.float32)
t_max[:, 0, 0] = 0.0
t_max[:, 1:, 5] = 0.0
out["max_draw_l2"] = _run_case(
    width=16, limit=2, seed=26730645, t_logits=t_max, q_logits=None,
    drafts_row0=[0], point_mass=True, deferred=True,
)
out["neg_draft"] = _run_case(
    width=16, limit=2, seed=26730645, t_logits=t_max, q_logits=None,
    drafts_row0=[0], point_mass=True, deferred=False, draft_override_row0=-1,
)

print(json.dumps(out))
"""
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-c", driver],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_wave3_copy_only_leviathan_point_mass_block_verification_exact_and_edges():
    """Verify Sun-et-al. Leviathan POINT_MASS_PROPOSAL=True & shared _complete_block FP32 invariants across W=16/32/64."""
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN

    # 1. Summary-word sizing and _complete_block / _correction_records target-fallback invariants.
    for width, expected_words in ((16, 64), (32, 128), (64, 256)):
        words = vs.verification_summary_words(width)
        assert words == expected_words
        assert words >= 4 * width and (words % 4) == 0 and (words // 4) >= width

    vs_src = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes"
        / "components"
        / "vocabulary_sampling.py"
    ).read_text()
    vs_tree = ast.parse(vs_src)
    fn_by_name = {
        node.name: node for node in ast.walk(vs_tree) if isinstance(node, ast.FunctionDef)
    }
    complete_code = ast.unparse(fn_by_name["_complete_block"])
    assert "if HAS_TARGET_FALLBACK:" in complete_code
    assert "fb_winners" in complete_code and "fb_ids" in complete_code
    assert "one_minus_prefix" in complete_code and "prefix_ok" in complete_code
    assert "denominator = effective_mass + one_minus_prefix" in complete_code
    assert "must_advance" not in complete_code
    for kname in ("_correction_tiles", "_correction_tiles_deferred", "_correction_records"):
        kcode = ast.unparse(fn_by_name[kname])
        assert "PARTIAL_WORDS" in kcode and "fb_" in kcode
    for kname in ("_correction_tiles", "_correction_tiles_deferred"):
        kcode = ast.unparse(fn_by_name[kname])
        assert "fb_score = tl.log(p) + noise" in kcode

    # 2. Deterministic regression for R1 point-mass FP32 absorption counterexample:
    #    p_0(d_0) = 1.0, p_1(d_1) = 1.0 - 55 * 2^-24, request seed = 3730007, offset = 0.
    vocab = 8
    drafts16 = torch.zeros(15, dtype=torch.int64)
    p_fp32_bug = torch.zeros((16, vocab), dtype=torch.float32)
    p_fp32_bug[0, 0] = 1.0
    eps_55 = float(55.0 * (2.0 ** -24))
    p_fp32_bug[1, 0] = float(1.0 - eps_55)
    p_fp32_bug[1, 1] = eps_55
    p_fp32_bug[2:] = 1.0 / vocab
    seed_bug = torch.tensor([3730007], dtype=torch.int64)
    w0 = int(_philox4x32_10_u32(seed_bug ^ int(TARGET_RNG_DOMAIN), 0, 0, 0, 0).item())
    w1 = int(_philox4x32_10_u32(seed_bug ^ int(TARGET_RNG_DOMAIN), 1, 0, 0, 0).item())
    assert w0 == 0xFD2BE9A6 and w1 == 0xFFFFE5EC
    # Legacy (mass + 1.0) - prefix without target fallback fails into empty Residual[0] (valid=False).
    acc_old, nxt_old, valid_old = _block_verify_fp32_reference(
        p_fp32_bug, drafts16, seeds=seed_bug, limit=3,
        denom_mode="legacy_left_to_right", has_target_fallback=False,
    )
    assert acc_old.tolist() == [0] and nxt_old.tolist() == [-1] and valid_old.tolist() == [False]
    # Fixed _complete_block preserves probability == 1.0f and selects alt token 1 across W=16/32/64.
    for width_edge in (16, 32, 64):
        p_edge = torch.zeros((width_edge, vocab), dtype=torch.float32)
        p_edge[0, 0] = 1.0
        p_edge[1, 0] = float(1.0 - eps_55)
        p_edge[1, 1] = eps_55
        p_edge[2:] = 1.0 / vocab
        d_edge = torch.zeros(width_edge - 1, dtype=torch.int64)
        acc_new, nxt_new, valid_new = _block_verify_fp32_reference(
            p_edge, d_edge, seeds=seed_bug, limit=3, denom_mode="fixed", has_target_fallback=True,
        )
        assert acc_new.tolist() == [1] and nxt_new.tolist() == [1] and valid_new.tolist() == [True]

    # 2b. Deterministic regression for R2 neural FP32 empty-residual counterexample across
    #     W in (16, 32, 64) and BOTH materialized and raw-logit deferred normalization:
    #     step 0 target logits [-2^-24, 0] vs draft [0, 0] -> m_0 == 0 yet P_1 = 1 - 2^-24;
    #     step 1 target logits [-4, 2^-18] vs draft [-4, 0] -> m_1 = 2^-24; drafts [0, 55].
    n_vocab = 256
    for width_n in (16, 32, 64):
        t_logits = torch.full((width_n, n_vocab), -float("inf"), dtype=torch.float32)
        q_logits = torch.full((width_n - 1, n_vocab), -float("inf"), dtype=torch.float32)
        t_logits[0, 0], t_logits[0, 1] = float(-(2.0 ** -24)), 0.0
        q_logits[0, 0], q_logits[0, 1] = 0.0, 0.0
        t_logits[1, 55], t_logits[1, 143] = -4.0, float(2.0 ** -18)
        q_logits[1, 55], q_logits[1, 143] = -4.0, 0.0
        t_logits[2:, 7] = 0.0
        q_logits[2:, 7] = 0.0
        n_drafts = torch.zeros(width_n - 1, dtype=torch.int64)
        n_drafts[0], n_drafts[1] = 0, 55
        t_probs = torch.softmax(t_logits, dim=-1)
        q_probs = torch.softmax(q_logits, dim=-1)

        for use_raw in (False, True):
            t_in = t_logits if use_raw else t_probs
            q_in = q_logits if use_raw else q_probs
            # Legacy 3-word denominator preserves HEAD behavior (acc=1, nxt=143, valid=True).
            acc_leg, nxt_leg, val_leg = _block_verify_fp32_reference(
                t_in, n_drafts, draft_probs=q_in, seeds=seed_bug, limit=3,
                denom_mode="legacy_left_to_right", has_target_fallback=False, from_raw_logits=use_raw,
            )
            assert acc_leg.tolist() == [1] and nxt_leg.tolist() == [143] and val_leg.tolist() == [True]
            # 5-word target-supported fallback rejects at step 0 and recovers seeded token 0 in supp(p_0).
            acc_fb, nxt_fb, val_fb = _block_verify_fp32_reference(
                t_in, n_drafts, draft_probs=q_in, seeds=seed_bug, limit=3,
                denom_mode="fixed", has_target_fallback=True, from_raw_logits=use_raw,
            )
            assert acc_fb.tolist() == [0] and val_fb.tolist() == [True] and nxt_fb.tolist() == [0]

    # 2c. Deterministic regression for R3 neural zero-target-probability counterexample
    #     (limit=2 AND extended consecutive-empty limit=4, seed=14770, W=16/32/64, BOTH
    #     materialized and raw-logit deferred normalization + survival check):
    seed_r3 = torch.tensor([14770], dtype=torch.int64)
    for width_n in (16, 32, 64):
        for bad_logit in (-float("inf"), -200.0):
            t_l = torch.full((width_n, n_vocab), -float("inf"), dtype=torch.float32)
            q_l = torch.full((width_n - 1, n_vocab), -float("inf"), dtype=torch.float32)
            t_l[0, 168], t_l[0, 244] = bad_logit, 0.0
            q_l[0, 168], q_l[0, 244] = -17.0, 0.0
            t_l[1:, 7] = 0.0
            q_l[1:, 9] = 0.0
            d_r3 = torch.full((width_n - 1,), 9, dtype=torch.int64)
            d_r3[0] = 168
            t_p = torch.softmax(t_l, dim=-1)
            q_p = torch.softmax(q_l, dim=-1)
            for use_raw in (False, True):
                t_in = t_l if use_raw else t_p
                q_in = q_l if use_raw else q_p
                acc2, nxt2, val2, surv2 = _block_verify_fp32_reference(
                    t_in, d_r3, draft_probs=q_in, seeds=seed_r3, limit=2,
                    denom_mode="fixed", has_target_fallback=True, from_raw_logits=use_raw,
                    return_survivals=True,
                )
                assert acc2.tolist() == [0] and nxt2.tolist() == [244] and val2.tolist() == [True]
                assert surv2[0, 0].item() == 0.0

                acc4, nxt4, val4, surv4 = _block_verify_fp32_reference(
                    t_in, d_r3, draft_probs=q_in, seeds=seed_r3, limit=4,
                    denom_mode="fixed", has_target_fallback=True, from_raw_logits=use_raw,
                    return_survivals=True,
                )
                assert acc4.tolist() == [0] and nxt4.tolist() == [244] and val4.tolist() == [True]
                assert surv4[0, :3].tolist() == [0.0, 0.0, 0.0]

    # 2d. Execute the FULL 4-shard production pipeline (_selected_records[_deferred] ->
    #     _correction_tiles[_deferred] -> _correction_records -> _complete_block) under
    #     TRITON_INTERPRET=1 with NaN-poisoned 5-word scratch, multi-tile local=519,
    #     inactive batch row 1, partial position groups, and nonzero-rank recovery.
    triton_res = _run_triton_full_pipeline_interpreted()
    alt_rank1 = 519 + 1
    rec_rank3 = 3 * 519 + 244
    for width_k in (16, 32, 64):
        for mode in ("mat", "def"):
            r1 = triton_res[f"r1_w{width_k}_{mode}"]
            assert r1["row0"][:4] == [1, 2, True, [0, alt_rank1, -1]]
            assert r1["row0"][4][0] == 1.0
            assert r1["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

            r2_5w = triton_res[f"r2_w{width_k}_{mode}_5w"]
            assert r2_5w["row0"][:4] == [0, 1, True, [0, -1, -1]]
            assert r2_5w["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

            # Legacy 3-word callers preserve exact HEAD completion behavior.
            r2_3w = triton_res[f"r2_w{width_k}_{mode}_3w_legacy"]
            assert r2_3w["row0"][:4] == [1, 2, True, [0, 143, -1]]
            assert r2_3w["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

            # R3 zero-target drafts never accepted; recovery token 1801 on rank 3 emitted cleanly.
            r3_l2 = triton_res[f"r3_l2_w{width_k}_{mode}"]
            assert r3_l2["row0"] == [0, 1, True, [rec_rank3, -1], [0.0]]
            assert r3_l2["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

            r3_l4 = triton_res[f"r3_l4_w{width_k}_{mode}"]
            assert r3_l4["row0"] == [0, 1, True, [rec_rank3, -1, -1, -1], [0.0, 0.0, 0.0]]
            assert r3_l4["row1"] == [0, 0, False, [-1, -1], [-1.0, -1.0]]

    # 3. Exact Philox endpoint where draw rounds to 1.0f (word 0xffffffa7, seed 26730645):
    #    Use limit=2 so step 0 IS the sole acceptance test; strict '<' fails while '<=' passes!
    seed_max = torch.tensor([26730645], dtype=torch.int64)
    w_max = int(_philox4x32_10_u32(seed_max ^ int(TARGET_RNG_DOMAIN), 0, 0, 0, 0).item())
    assert w_max == 0xFFFFFFA7
    draw_max = (torch.tensor(w_max, dtype=torch.float32) + 0.5) * torch.tensor(2.3283064365386963e-10, dtype=torch.float32)
    assert float(draw_max.item()) == 1.0
    p_lim2_max = torch.zeros((16, vocab), dtype=torch.float32)
    p_lim2_max[0, 0] = 1.0
    p_lim2_max[1, 5] = 1.0
    p_lim2_max[2:] = 1.0 / vocab
    acc_lt, nxt_lt, val_lt = _block_verify_fp32_reference(
        p_lim2_max, drafts16, seeds=seed_max, limit=2, has_target_fallback=False, use_strict_lt=True
    )
    assert acc_lt.tolist() == [0] and nxt_lt.tolist() == [-1] and val_lt.tolist() == [False]
    acc_le, nxt_le, val_le = _block_verify_fp32_reference(
        p_lim2_max, drafts16, seeds=seed_max, limit=2, has_target_fallback=False, use_strict_lt=False
    )
    assert acc_le.tolist() == [1] and nxt_le.tolist() == [5] and val_le.tolist() == [True]
    # Also verify max-draw endpoint & negative draft rejection on literal 4-shard Triton pipeline.
    assert triton_res["max_draw_l2"]["row0"] == [1, 2, True, [0, 5], [1.0]]
    assert triton_res["neg_draft"]["row0"][:4] == [0, 0, False, [-1, -1]]

    # 3b. Reference validity & output-masking parity with production _distribution_masses /
    #     _complete_block: tolerate p > 1.0 within 1e-4 aggregate mass tolerance, reject
    #     negative elements, negative drafts, and target_valid=False with masked outputs.
    p_tol_ok = torch.zeros((16, vocab), dtype=torch.float32)
    p_tol_ok[0, 0] = float(1.0000499486923218)  # mass error ~5e-5 <= 1e-4 matches production
    p_tol_ok[1, 5] = 1.0
    p_tol_ok[2:] = 1.0 / vocab
    acc_ok, nxt_ok, val_ok = _block_verify_fp32_reference(p_tol_ok, drafts16, seeds=seed_max, limit=2)
    assert acc_ok.tolist() == [1] and nxt_ok.tolist() == [5] and val_ok.tolist() == [True]

    bad_drafts_ref = drafts16.clone()
    bad_drafts_ref[0] = -1
    acc_nd, nxt_nd, val_neg_d = _block_verify_fp32_reference(p_lim2_max, bad_drafts_ref, seeds=seed_max, limit=2)
    assert acc_nd.tolist() == [0] and nxt_nd.tolist() == [-1] and val_neg_d.tolist() == [False]
    bad_probs_ref = torch.full((16, vocab), 1.0 / vocab, dtype=torch.float32)
    bad_probs_ref[0] = torch.tensor([1.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    acc_bp, nxt_bp, val_bad_p = _block_verify_fp32_reference(bad_probs_ref, drafts16, seeds=seed_max, limit=2)
    assert acc_bp.tolist() == [0] and nxt_bp.tolist() == [-1] and val_bad_p.tolist() == [False]
    tv_false = torch.ones((16,), dtype=torch.bool)
    tv_false[0] = False
    acc_tv, nxt_tv, val_tv = _block_verify_fp32_reference(p_lim2_max, drafts16, seeds=seed_max, limit=2, target_valid=tv_false)
    assert acc_tv.tolist() == [0] and nxt_tv.tolist() == [-1] and val_tv.tolist() == [False]

    # 4. 50,000-draw chi-square statistical exactness across W in (16, 32, 64) at T=1.0
    #    using pure FP32 + Philox4x32-10, verifying deferred-norm & materialized logits
    #    and EVERY populated position step in range(width).
    num_draws = 50_000
    for width, use_raw in ((16, False), (32, True), (64, False)):
        gen = torch.Generator().manual_seed(1000 + width)
        drafts = torch.randint(0, vocab, (width - 1,), generator=gen, dtype=torch.int64)
        logits = torch.randn((width, vocab), generator=gen, dtype=torch.float32) * 0.6
        boost = 4.2 if width == 16 else (4.8 if width == 32 else 5.4)
        for step in range(width - 1):
            logits[step, int(drafts[step].item())] += boost
        probs = torch.softmax(logits, dim=-1)  # T = 1.0

        seeds = torch.arange(100_000 * width, 100_000 * width + num_draws, dtype=torch.int64)
        accepted, next_tokens, valid = _block_verify_fp32_reference(
            logits if use_raw else probs,
            drafts,
            seeds=seeds,
            world=4,
            from_raw_logits=use_raw,
        )
        assert bool(valid.all()), f"invalid verification draw at W={width}"

        theo_accept = torch.zeros(width, dtype=torch.float64)
        prefix = 1.0
        for step in range(width - 1):
            pk = float(probs[step, int(drafts[step].item())].item())
            theo_accept[step] = prefix * (1.0 - pk)
            prefix *= pk
        theo_accept[width - 1] = prefix
        assert abs(float(theo_accept.sum().item()) - 1.0) < 1e-6

        obs_accept = torch.bincount(accepted, minlength=width).to(torch.float64)
        keep = theo_accept * num_draws >= 20.0
        if bool((~keep).any()):
            obs_grouped = torch.cat((obs_accept[keep], obs_accept[~keep].sum().unsqueeze(0)))
            theo_grouped = torch.cat((theo_accept[keep], theo_accept[~keep].sum().unsqueeze(0)))
        else:
            obs_grouped, theo_grouped = obs_accept, theo_accept
        _, p_accept = _chi_square_p(obs_grouped, theo_grouped)
        assert p_accept > 0.01, f"W={width} acceptance distribution chi2 p={p_accept:.5f}"

        min_p = 1.0
        for step in range(width):
            reached = accepted >= step
            n_reached = int(reached.sum().item())
            assert n_reached >= 1000, f"W={width} step={step} under-populated ({n_reached})"
            if step < width - 1:
                emitted = torch.where(
                    accepted[reached] > step,
                    torch.full((n_reached,), int(drafts[step].item()), dtype=torch.int64),
                    next_tokens[reached],
                )
            else:
                emitted = next_tokens[reached]
            obs_tok = torch.bincount(emitted, minlength=vocab).to(torch.float64)
            exp_tok = probs[step].to(torch.float64)
            keep_tok = exp_tok * n_reached >= 15.0
            if bool((~keep_tok).any()):
                obs_t = torch.cat((obs_tok[keep_tok], obs_tok[~keep_tok].sum().unsqueeze(0)))
                exp_t = torch.cat((exp_tok[keep_tok], exp_tok[~keep_tok].sum().unsqueeze(0)))
            else:
                obs_t, exp_t = obs_tok, exp_tok
            _, p_tok = _chi_square_p(obs_t, exp_t)
            min_p = min(min_p, p_tok)
        assert min_p > 1e-4, f"W={width} min token marginal chi2 p={min_p:.6f}"

    # 5. Deterministic, zero-probability, sub-resolution, and limit=1 edge cases.
    # 5a. All draft steps p_j(d_j) == 1.0: always accepts all 15 drafts and samples bonus p_15.
    p_all1 = torch.zeros((16, vocab), dtype=torch.float32)
    p_all1[:15, 0] = 1.0
    p_all1[15] = torch.tensor([0.05, 0.10, 0.15, 0.20, 0.25, 0.12, 0.08, 0.05], dtype=torch.float32)
    acc, nxt, valid = _block_verify_fp32_reference(p_all1, drafts16, num_draws=20_000)
    assert bool(valid.all()) and int((acc == 15).sum().item()) == 20_000
    _, p_bonus = _chi_square_p(torch.bincount(nxt, minlength=vocab), p_all1[15])
    assert p_bonus > 0.01

    # 5b. Intermediate p_1(d_1) == 1.0 (m_1 == 0): accepted == 1 must NEVER occur.
    p_mid1 = torch.zeros((16, vocab), dtype=torch.float32)
    p_mid1[0] = torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    p_mid1[1] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    p_mid1[2] = torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    p_mid1[3:] = 1.0 / vocab
    acc, _, valid = _block_verify_fp32_reference(
        p_mid1, drafts16, num_draws=20_000, limit=4
    )
    assert bool(valid.all()) and int((acc == 1).sum().item()) == 0
    obs_mid = torch.tensor(
        [int((acc == 0).sum().item()), int((acc == 2).sum().item()), int((acc == 3).sum().item())],
        dtype=torch.float64,
    )
    _, p_mid = _chi_square_p(obs_mid, torch.tensor([0.5, 0.25, 0.25], dtype=torch.float64))
    assert p_mid > 0.01

    # 5c. p_0(d_0) == 0.0: always rejects at step 0 and emits exact sample from p_0.
    p_zero0 = torch.full((16, vocab), 1.0 / vocab, dtype=torch.float32)
    p_zero0[0] = torch.tensor([0.0, 0.25, 0.20, 0.15, 0.15, 0.10, 0.10, 0.05], dtype=torch.float32)
    acc, nxt, valid = _block_verify_fp32_reference(p_zero0, drafts16, num_draws=20_000)
    assert bool(valid.all()) and int((acc == 0).sum().item()) == 20_000
    assert int((nxt == 0).sum().item()) == 0
    _, p_z = _chi_square_p(torch.bincount(nxt, minlength=vocab)[1:], p_zero0[0, 1:])
    assert p_z > 0.01

    # 5d. Sub-resolution finite-precision boundary (p_0 = 2^-34 < u_min = 2^-33) and deep W=64
    #     tail (0.05^8 < u_min): cleanly stays valid=True without division-by-zero or empty residual.
    p_sub = torch.full((16, vocab), 0.0, dtype=torch.float32)
    p_sub[0] = torch.tensor([2.0 ** -34, 1.0 - 2.0 ** -34, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    p_sub[1:] = 1.0 / vocab
    acc_sub, nxt_sub, valid_sub = _block_verify_fp32_reference(p_sub, drafts16, num_draws=2_000, limit=2)
    assert bool(valid_sub.all()) and int((acc_sub == 0).sum().item()) == 2_000 and int((nxt_sub == 1).sum().item()) == 2_000

    p_under = torch.full((64, vocab), (1.0 - 0.05) / (vocab - 1), dtype=torch.float32)
    p_under[:, 0] = 0.05
    drafts64 = torch.zeros(63, dtype=torch.int64)
    acc, _, valid = _block_verify_fp32_reference(p_under, drafts64, num_draws=10_000)
    assert bool(valid.all()) and int(acc.max().item()) < 8

    # 5e. limit == 1 fallback (applied_count == 0 for penalized/ineligible T>0 request): exact p_0 sample.
    p_lim1 = torch.full((16, vocab), 1.0 / vocab, dtype=torch.float32)
    p_lim1[0] = torch.tensor([0.30, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05], dtype=torch.float32)
    acc, nxt, valid = _block_verify_fp32_reference(
        p_lim1, drafts16, num_draws=20_000, limit=1
    )
    assert bool(valid.all()) and int((acc == 0).sum().item()) == 20_000
    _, p_l1 = _chi_square_p(torch.bincount(nxt, minlength=vocab), p_lim1[0])
    assert p_l1 > 0.01


def test_wave3_copy_only_stochastic_exact_without_coupled_gumbel_contract(monkeypatch):
    """Copy-only graphs advertise & enforce exact Leviathan T>0 copy drafting without coupled Gumbel."""
    from google.protobuf.json_format import ParseDict
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.execution import GraphSignature

    from hyperflare_recipes.components import packed_speculation, parallel_draft
    from hyperflare_recipes.components.copy_draft import COPY_INPUT_NAMES, CopyDraftInputs
    from hyperflare_recipes.recipes.deepseek41 import contract
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig,
        _prepare_speculation_catalog,
    )

    class _FakeDraftRound:
        def __init__(self, owner, batch, width, name, **options):
            self.owner, self.batch, self.width, self.name = owner, batch, width, name
            self.options, self.prepared = options, False
            self.vocabulary_parallel = bool(getattr(owner, "vocabulary_parallel_sampling", False))
            self.point_mass_proposal = (
                bool(self.vocabulary_parallel)
                if options.get("copy_only", False)
                else bool(
                    options.get("point_mass_proposal", False)
                    and self.vocabulary_parallel
                    and not options.get("generate_proposals", True)
                )
            )
            self.draft = SimpleNamespace(tag=(batch, width)) if options.get("proposal_only") else None

        def prepare(self):
            self.prepared = True

    class _FakePacked:
        def __init__(self, source, target, prefix_limits, confidence_output, **options):
            self.source, self.target = source, target
            self.prefix_limits, self.options = prefix_limits, options

    def _run_catalog(*, vp_config: bool, coupled_gumbel: bool, speculation_owner):
        base_params = PreparationConfig().parameters
        params = replace(
            base_params,
            max_concurrency=4,
            copy_drafting=True,
            vocabulary_parallel_sampling=vp_config,
            coupled_gumbel_speculation=coupled_gumbel,
        )
        cfg = PreparationConfig(parameters=params)
        records = []

        def _host_allocate(name, shape, dtype):
            del name
            value = torch.zeros(shape, dtype=dtype)
            return SimpleNamespace(device_view=value, host_view=value)

        def _add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0,
                 draft_tokens=None, copy_proposals_supported=False, copy_only=False,
                 stochastic_copy_exact=False, maintains_draft_cursor=None):
            kwargs = {}
            if copy_only and maintains_draft_cursor is not None:
                kwargs["maintains_draft_cursor"] = maintains_draft_cursor
            sig = GraphSignature(
                kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
                copy_proposals_supported=copy_proposals_supported,
                copy_only=copy_only, stochastic_copy_exact=stochastic_copy_exact,
                **kwargs,
            )
            records.append((name, forward, sig))

        with monkeypatch.context() as mp:
            mp.setattr(parallel_draft, "PreparedParallelDraftRound", _FakeDraftRound)
            mp.setattr(packed_speculation, "PreparedPackedSpeculativeRound", _FakePacked)
            _prepare_speculation_catalog(
                cfg, speculation_owner, add=_add, buffers={},
                forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
                host_allocate=_host_allocate, device="cpu",
            )
        return {name: (forward, sig) for name, forward, sig in records}

    # 1. VP=True, coupled_gumbel=False: copy-only graphs are stochastic_exact=True,
    #    while hybrid neural packed-speculative graphs stay stochastic_exact=False.
    by_name = _run_catalog(
        vp_config=True,
        coupled_gumbel=False,
        speculation_owner=SimpleNamespace(vocabulary_parallel_sampling=True),
    )
    for width in (16, 32, 64):
        name = f"copy-speculative1x{width}"
        forward, sig = by_name[name]
        assert sig.copy_only is True and sig.copy_proposals_supported is True
        assert sig.stochastic_copy_exact is True
        assert sig.maintains_draft_cursor is True
        assert forward.options["point_mass_proposal"] is True
        assert forward.options["coupled_gumbel"] is False
    hybrid = [
        (name, forward, sig)
        for name, (forward, sig) in by_name.items()
        if name.startswith("packed-speculative")
    ]
    assert hybrid
    for name, forward, sig in hybrid:
        assert sig.copy_only is False and sig.copy_proposals_supported is True
        assert sig.stochastic_copy_exact is False, name
        assert forward.options["coupled_gumbel"] is False

    pool = SimpleNamespace(
        pages={},
        layout=SimpleNamespace(row_bytes=32, region=lambda name: SimpleNamespace(offset=24, nbytes=8)),
    )
    doc = contract.prepare(
        {name: sig for name, (_, sig) in by_name.items()},
        {"page_tables": None, "draft_page_tables": None},
        pool, page_tokens=128, draft_lag=0, copy_drafting=True, steering=True,
    )
    ParseDict(doc, p.ModelContract())
    raw_by_name = {graph["graph"]: graph for graph in doc["graphs"]}
    for width in (16, 32, 64):
        assert raw_by_name[f"copy-speculative1x{width}"]["copy_proposals"] == {
            "copy_only": True,
            "stochastic_exact": True,
        }
    for name, _, _ in hybrid:
        assert raw_by_name[name]["copy_proposals"] == {
            "copy_only": False,
            "stochastic_exact": False,
        }

    # 2. Fail-closed when runtime speculation has vocabulary_parallel_sampling=False
    #    (e.g. TP=1) OR lacks the attribute (matching PreparedParallelDraftRound.__init__),
    #    and PreparationConfig itself rejects copy_drafting without VP.
    for bad_owner in (
        SimpleNamespace(vocabulary_parallel_sampling=False),
        SimpleNamespace(),
    ):
        closed_by_name = _run_catalog(
            vp_config=True,
            coupled_gumbel=False,
            speculation_owner=bad_owner,
        )
        for width in (16, 32, 64):
            assert closed_by_name[f"copy-speculative1x{width}"][1].stochastic_copy_exact is False

    with pytest.raises(ValueError, match="vocabulary-parallel-sampling"):
        _run_catalog(
            vp_config=False,
            coupled_gumbel=False,
            speculation_owner=SimpleNamespace(),
        )

    # 3. propose_copy() enables exact T>0 copy override on copy_only + point_mass_proposal
    #    + vocabulary_parallel even with coupled_gumbel=False, and still fails closed for
    #    filtered/penalized requests or when point_mass_proposal/vocabulary_parallel is False.
    class _Validator:
        def validate(self):
            return torch.zeros(1), True

        def begin(self, reduced, *, present):
            del reduced, present
            return SimpleNamespace(
                lengths=torch.tensor([4, 4, 4, 4], dtype=torch.int32), rotary_positions=None
            )

    state = _pb_copy_state(4, 64)
    _pb_set_params(state, 0, temp=1.0, top_p=1.0, top_k=-1, min_p=0.0)  # eligible T=1.0
    _pb_set_params(state, 1, temp=1.0, top_p=0.95, top_k=-1, min_p=0.0)  # filtered -> fail closed
    _pb_set_params(state, 2, temp=1.0, top_p=1.0, top_k=-1, min_p=0.0, repeat=1.05)  # penalized -> fail closed
    _pb_set_params(state, 3, temp=0.0, top_p=1.0, top_k=0, min_p=0.0)  # greedy -> eligible
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        row_generations=torch.tensor([5, 5, 5, 5], dtype=torch.int64),
        live_rows=torch.tensor([4], dtype=torch.int32),
        query_lengths=torch.tensor([4, 4, 4, 4], dtype=torch.int32),
    )
    copy_in = CopyDraftInputs.allocate(4, 3, torch.device("cpu"))
    for row in range(4):
        copy_in.copy_token_ids[row, :3] = torch.tensor([1 + row * 3, 2 + row * 3, 3 + row * 3], dtype=torch.int64)
    copy_in.copy_token_count[:] = 3
    copy_in.copy_consumed_tokens[:] = 10
    copy_in.copy_generation[:] = 5
    owner = SimpleNamespace(
        requests=state,
        inputs=inputs,
        copy_inputs=copy_in,
        generation=torch.tensor([5, 5, 5, 5], dtype=torch.int64),
        offset=torch.tensor([0, 0, 0, 0], dtype=torch.int64),
        completion=SimpleNamespace(requested=None),
    )

    def _run_copy_only(*, point_mass: bool, vp: bool, coupled: bool):
        op = parallel_draft.PreparedParallelDraftRound.__new__(parallel_draft.PreparedParallelDraftRound)
        op.owner = owner
        op.batch, op.width = 4, 4
        op.copy_only, op.copy_drafting = True, True
        op.point_mass_proposal, op.vocabulary_parallel = point_mass, vp
        op.coupled_gumbel = coupled
        op.validator = _Validator()
        op.validation = lambda value: value
        op.operations = (None, (), None, None)
        op.draft = None
        captured = {}

        def _capture_verify(**kwargs):
            captured.update(kwargs)
            return "ok"

        op.verify = _capture_verify
        proposal, _ = op._round()
        return proposal, captured

    prop_vp, cap_vp = _run_copy_only(point_mass=True, vp=True, coupled=False)
    assert cap_vp["token_limits"].tolist() == [4, 1, 1, 4]
    assert cap_vp["copy_offered_mask"].tolist() == [7, 0, 0, 7]
    assert prop_vp.drafts[0].tolist() == [1, 2, 3]
    assert prop_vp.drafts[1].tolist() == [0, 0, 0]
    assert prop_vp.drafts[2].tolist() == [0, 0, 0]
    assert prop_vp.drafts[3].tolist() == [10, 11, 12]

    _, cap_novp = _run_copy_only(point_mass=False, vp=False, coupled=False)
    assert cap_novp["token_limits"].tolist() == [1, 1, 1, 4]
    assert cap_novp["copy_offered_mask"].tolist() == [0, 0, 0, 7]

    # 4. Neural _round() (copy_only=False) keeps stochastic_exact gated on coupled_gumbel=True.
    neural_op = parallel_draft.PreparedParallelDraftRound.__new__(parallel_draft.PreparedParallelDraftRound)
    neural_op.owner = owner
    neural_op.batch, neural_op.width = 4, 4
    neural_op.copy_only, neural_op.copy_drafting = False, True
    neural_op.point_mass_proposal, neural_op.vocabulary_parallel = False, True
    neural_op.coupled_gumbel = False
    neural_op.sparse_verification = True
    neural_op.probability_shape = (4, 3, 16)
    neural_op.operations = (None, (), None, None)
    orig_drafts = torch.full((4, 3), 42, dtype=torch.int64)
    neural_prop = parallel_draft.DraftProposalState(
        before=torch.full((4,), 10, dtype=torch.int64),
        active=torch.ones(4, dtype=torch.bool),
        candidates=torch.cat((torch.full((4, 1), 7, dtype=torch.int64), orig_drafts), dim=1),
        drafts=orig_drafts.clone(),
        valid=torch.ones((4, 3), dtype=torch.bool),
        base_offset=torch.zeros(4, dtype=torch.int64),
        metadata=None,
        features=None,
        rotary_offsets=None,
        confidence=None,
    )
    neural_op.propose = lambda probabilities=None: neural_prop
    neural_cap = {}

    def _capture_neural_verify(**kwargs):
        neural_cap.update(kwargs)
        return "ok"

    neural_op.verify = _capture_neural_verify
    got_neural_prop, _ = neural_op._round()
    # Row 0 (T=1.0) must NOT receive stochastic copy override when coupled_gumbel=False;
    # Row 3 (greedy T=0.0) still receives greedy copy override.
    assert neural_cap["copy_offered_mask"].tolist() == [0, 0, 0, 7]
    assert got_neural_prop.drafts[0].tolist() == [42, 42, 42]
    assert got_neural_prop.drafts[3].tolist() == [10, 11, 12]

    # 5. packed_speculation.py preserves coupled_gumbel gating on neural packed rounds.
    packed_src = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes"
        / "components"
        / "packed_speculation.py"
    ).read_text()
    packed_tree = ast.parse(packed_src)
    packed_override_calls = [
        node
        for node in ast.walk(packed_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "compute_copy_override"
    ]
    assert len(packed_override_calls) == 1
    se_kw = next(kw for kw in packed_override_calls[0].keywords if kw.arg == "stochastic_exact")
    assert "coupled_gumbel" in ast.unparse(se_kw.value)


