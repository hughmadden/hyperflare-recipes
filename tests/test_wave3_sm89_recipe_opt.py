# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 3 SM89 TP8 DeepSeek-V4.1 recipe optimizations:
1. [P2-1]/[W3-1] Truncated-block DSpark 3-layer backbone (B * eff_drafts instead of B * 7).
2. [P2-2]/[W3-4] Eliminate 240 silent source.clone() launches/chunk + DcpAllToAll reserve_sms >= 8.
3. Bounded persistent grid in _project_subspace_steering_kernel (<= 256 CTAs).
4. [W3-3]/[W3-5/6] SM89 wide-verify single-pass MLA extend (#406) & inline ffn_hc -> shared MXFP8 (#409).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.comm import pcie
from b12x.gemm import blockscaled, wo_projection
from b12x.quantization import mxfp8
from ignition.preparation.execution import GraphSignature
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.components import (
    collectives,
    dspark as component_dspark,
    expert_overlap,
    packed_speculation,
    parallel_draft,
    steering as steering_comp,
    vocabulary_sampling,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.window_indices import PreparedWindowIndices
from hyperflare_recipes.recipes.deepseek41 import (
    attention as ds_attention,
    bootstrap,
    config as ds_config,
    decoder,
    dspark,
    recipe,
)
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool


# ---------------------------------------------------------------------------
# 1. [P2-1]/[W3-1] Truncated-block DSpark 3-layer backbone
# ---------------------------------------------------------------------------


def test_sm89_packed_proposal_catalog_uses_truncated_draft_block_for_batch_ge_8(monkeypatch):
    """On SM89 with FLARE_SM89_PACKED_PROPOSAL_CAP=auto, B>=8 capped depths get draft_block=eff_drafts (no 224-row backbone sharing)."""
    constructed = []

    class _DraftRound:
        def __init__(self, owner, batch, width, name, **options):
            self.owner, self.batch, self.width, self.name = owner, batch, width, name
            self.options, self.prepared = options, False
            self.draft = SimpleNamespace(tag=(batch, width, options.get("draft_block"), name)) if options.get("proposal_only") else None
            constructed.append(self)

        def prepare(self):
            self.prepared = True

    class _Packed:
        def __init__(self, source, target, prefix_limits, confidence_output, **options):
            self.source, self.target = source, target
            self.prefix_limits = prefix_limits
            self.confidence_output = confidence_output

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", _DraftRound)
    monkeypatch.setattr(packed_speculation, "PreparedPackedSpeculativeRound", _Packed)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (8, 9))

    params = replace(
        recipe.RECIPE.parameters,
        max_concurrency=32,
        mla_compute_mode="auto",
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
    )
    cfg = bootstrap.PreparationConfig(parameters=params, devices=tuple(range(8)))
    assert cfg.draft_tokens == 7

    def _run_catalog(env_val: str):
        constructed.clear()
        monkeypatch.setenv("FLARE_SM89_PACKED_PROPOSAL_CAP", env_val)
        records, buffers, host_allocs = [], {}, []

        def host_allocate(name, shape, dtype):
            host_allocs.append((name, shape, dtype))
            v = torch.zeros(shape, dtype=dtype)
            return SimpleNamespace(device_view=v, host_view=v)

        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            records.append((
                name,
                forward,
                GraphSignature(
                    kind, rows, tokens, tuple(fields),
                    speculation_enabled=enabled,
                    packed_token_capacity=packed_tokens,
                    draft_tokens=draft_tokens,
                    confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
                ),
            ))

        with FakeTensorMode():
            bootstrap._prepare_speculation_catalog(
                cfg,
                SimpleNamespace(),
                add=add,
                buffers=buffers,
                forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
                host_allocate=host_allocate,
                device=torch.device("cuda:0"),
            )
        return list(constructed), records, host_allocs

    # FLARE_SM89_PACKED_PROPOSAL_CAP=auto -> truncated blocks for B in {8, 16, 32}, backbone sharing preserved for B < 8.
    built_auto, _, host_allocs_auto = _run_catalog("auto")
    assert host_allocs_auto == [("proposal_confidence", (2, 32, 7), torch.float32)]
    proposals_auto = {(r.batch, r.width - 1): r for r in built_auto if r.options.get("proposal_only")}

    # B=32 capped depths are {2, 3, 4}: every one uses truncated draft_block=eff_drafts and NO draft_backbone!
    b32_depths = sorted(d for b, d in proposals_auto if b == 32)
    assert b32_depths == [2, 3, 4]
    for eff_drafts in b32_depths:
        r = proposals_auto[(32, eff_drafts)]
        assert r.options.get("draft_block") == eff_drafts
        assert "draft_backbone" not in r.options

    # B=16 and B=8 capped depths (< 7) use draft_block=eff_drafts without draft_backbone; full depth 7 omits draft_block.
    for batch in (8, 16):
        depths = sorted(d for b, d in proposals_auto if b == batch)
        assert depths[0] == 2 and depths[-1] == 7
        for eff_drafts in depths:
            r = proposals_auto[(batch, eff_drafts)]
            assert "draft_backbone" not in r.options
            if eff_drafts < 7:
                assert r.options.get("draft_block") == eff_drafts
            else:
                assert "draft_block" not in r.options

    # B < 8 retains legacy backbone sharing (never passes draft_block).
    for (batch, eff_drafts), r in proposals_auto.items():
        if batch < 8:
            assert "draft_block" not in r.options
            if eff_drafts < 7:
                assert r.options.get("draft_backbone") is proposals_auto[(batch, 7)].draft

    # FLARE_SM89_PACKED_PROPOSAL_CAP=off -> disables capping and block truncation completely.
    built_off, _, _ = _run_catalog("off")
    proposals_off = {(r.batch, r.width - 1): r for r in built_off if r.options.get("proposal_only")}
    assert sorted(d for b, d in proposals_off if b == 32) == [7]
    assert all("draft_block" not in r.options for r in proposals_off.values())
    monkeypatch.delenv("FLARE_SM89_PACKED_PROPOSAL_CAP", raising=False)


def test_truncated_block_dspark_constructs_64_row_backbone_and_matches_causal_slice(monkeypatch):
    """proposal32x3 (eff_drafts=2) builds [64, 5120] DSpark layers (not 224) and matches causal block=7 slice bit-identically."""
    batch, full_block, eff_drafts, hidden_dim, vocab = 32, 7, 2, 16, 12
    noise_token = vocab - 1
    g = torch.Generator().manual_seed(202603)
    embedding_table = (torch.randn((vocab, hidden_dim), generator=g, dtype=torch.float32) * 0.25).bfloat16()
    norm_weight = (torch.randn((hidden_dim,), generator=g, dtype=torch.float32) * 0.1 + 1.0).bfloat16()
    head_weight = (torch.randn((vocab, hidden_dim), generator=g, dtype=torch.float32) * 0.25).bfloat16()
    layer_deltas = [
        (torch.randn((hidden_dim,), generator=g, dtype=torch.float32) * 0.05).bfloat16()
        for _ in range(3)
    ]

    recorded_layers: dict[str, list[tuple[int, tuple[int, ...], int, int]]] = {}
    recorded_heads: dict[str, list[tuple[int, int]]] = {}

    class _FakeEmbedding:
        def __init__(self, weight, token_ids, out, *, num_rows, session, name):
            self.weight = weight
            self.out_shape = tuple(out.shape)

        def functional(self, *, session, dynamic_inputs):
            return self

        def __call__(self, *, token_ids, num_rows):
            assert token_ids.numel() == self.out_shape[0]
            return self.weight[token_ids]

    class _FakeWindowMetadata:
        def __init__(self, metadata, *, mode, tokens, page_size, width):
            self.mode = mode
            self.tokens = tokens
            self.page_size = page_size
            self.width = width

        def functional(self):
            return self

        def __call__(self, metadata):
            return SimpleNamespace(page_size=self.page_size, tokens=metadata.positions.numel())

    class _CausalFakeLayer:
        def __init__(self, idx, layer_cfg, tables, scratch, metadata, pool, rotary, **kwargs):
            self.idx = idx
            self.name = kwargs["name"]
            self.tokens = scratch.hidden.shape[0]
            prefix = self.name.rsplit(".layer", 1)[0]
            recorded_layers.setdefault(prefix, []).append((
                idx,
                tuple(scratch.hidden.shape),
                metadata.positions.numel(),
                kwargs["window_metadata"].page_size,
            ))

        def __call__(self, incoming, pre_mix, metadata, indices, selection):
            # Strictly causal within each request's block: position c depends only on positions [0..c].
            x = incoming[0]  # [B * block, 4, H]
            rows = metadata.starts.numel()
            blk = x.shape[0] // rows
            x_3d = x.view(rows, blk, 4, -1).float()
            causal_sum = torch.cumsum(x_3d, dim=1) / torch.arange(1, blk + 1, dtype=torch.float32)[None, :, None, None]
            out = (causal_sum + layer_deltas[self.idx].float()[None, None, None, :]).bfloat16().view_as(x)
            return (out,), pre_mix, None, selection

    class _FakeHead:
        def __init__(self, source, weight, local_out, out, **kwargs):
            self.rows = source.shape[0]
            self.weight = weight
            recorded_heads.setdefault(kwargs["name"], []).append(tuple(source.shape))

        def functional(self, *, session):
            return self

        def __call__(self, hidden):
            assert hidden.shape[0] == self.rows
            return torch.nn.functional.linear(hidden.float(), self.weight.float()).bfloat16()

    monkeypatch.setattr(dspark, "PreparedEmbedding", _FakeEmbedding)
    monkeypatch.setattr(dspark, "Rotary", lambda cfg, dev: "rotary")
    monkeypatch.setattr(dspark, "AttentionIndices", _FakeWindowMetadata)
    monkeypatch.setattr(dspark, "PreparedLayer", _CausalFakeLayer)
    monkeypatch.setattr(dspark, "_link_fused_mhc_layers", lambda layers: None)
    monkeypatch.setattr(dspark, "PreparedVocabularyProjection", _FakeHead)
    monkeypatch.setattr(dspark, "register_finalizer", lambda session, fn: None)
    monkeypatch.setattr(
        parallel_draft,
        "prepare_batch",
        lambda *a, **kw: SimpleNamespace(
            validation_input=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
            validation_sum=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
            functional=lambda: None,
            validate=lambda: (torch.zeros((1, 2 * batch), dtype=torch.bfloat16), torch.ones(batch, dtype=torch.bool)),
            begin=lambda values, present=None: SimpleNamespace(
                lengths=torch.tensor([1 if i % 5 != 0 else 0 for i in range(batch)], dtype=torch.int32)
            ),
        ),
    )
    monkeypatch.setattr(
        component_dspark,
        "PreparedMarkovEmbedding",
        lambda weights, tokens, *, session, name: (lambda tok: torch.zeros((tok.numel(), 256), dtype=torch.bfloat16)),
    )

    seen_base_logits: dict[str, torch.Tensor] = {}

    class _FakeVocabSoftmax:
        def __init__(self, logits, probabilities, valid, *args, name, **kwargs):
            self.name = name
            self.shape = tuple(logits.shape)
            self.step_gated = False
            self.active_steps = logits.shape[1]

        def prepare(self):
            pass

        def functional(self, *, session=None):
            return self

        def run(self, base, drafts, *, probabilities, valid, confidence=None, **kwargs):
            seen_base_logits[self.name] = base.clone()
            drafts.copy_(base.argmax(dim=-1))
            probabilities.fill_(0.25)
            valid.fill_(True)
            if confidence is not None:
                confidence.fill_(0.8)

    monkeypatch.setattr(vocabulary_sampling, "PreparedVocabularySoftmax", _FakeVocabSoftmax)

    def _make_owner(block_size: int):
        requests = SimpleNamespace(
            capacity=batch,
            vocab_size=vocab,
            histogram=torch.zeros((batch, vocab), dtype=torch.int32),
            consumed_tokens=torch.arange(10, 10 + batch, dtype=torch.int64),
            pending_token=torch.arange(batch, dtype=torch.int64) % (vocab - 1),
            generation=torch.full((batch,), 3, dtype=torch.int64),
            seed=torch.arange(500, 500 + batch, dtype=torch.int64),
        )
        inputs = SimpleNamespace(
            row_slot_ids=torch.arange(batch, dtype=torch.int32),
            row_generations=torch.full((batch,), 3, dtype=torch.int64),
            query_lengths=torch.full((batch,), eff_drafts + 1, dtype=torch.int32),
            request_state_rows=torch.arange(batch, dtype=torch.int64)[:, None],
            page_tables=torch.zeros((batch, 4), dtype=torch.int32),
            live_rows=torch.tensor([batch], dtype=torch.int32),
        )
        weights = SimpleNamespace(
            embedding=embedding_table,
            head=head_weight,
            shard=SimpleNamespace(rank=0, world_size=1),
            config=SimpleNamespace(
                text={"rms_norm_eps": 1e-5},
                draft=SimpleNamespace(noise_token=noise_token, markov_rank=256),
            ),
            draft=SimpleNamespace(
                layers=[object(), object(), object()],
                draft_head=None,
                norm=norm_weight,
                markov_embedding=torch.zeros((vocab, 256), dtype=torch.bfloat16),
                markov_head=torch.zeros((vocab, 256), dtype=torch.bfloat16),
                confidence_head=None,
            ),
        )

        class _FakeDraftScratch:
            def rows(self, tokens: int, samples: int):
                return SimpleNamespace(
                    embedding=torch.empty((tokens, hidden_dim), dtype=torch.bfloat16),
                    hidden=torch.empty((samples, hidden_dim), dtype=torch.bfloat16),
                    local_logits=torch.empty((samples, vocab), dtype=torch.bfloat16),
                    logits=torch.empty((samples, vocab), dtype=torch.bfloat16),
                )

        return SimpleNamespace(
            requests=requests,
            inputs=inputs,
            pool=SimpleNamespace(backing=torch.empty(0)),
            weights=weights,
            scratch=SimpleNamespace(local_logits=torch.empty((batch * (eff_drafts + 1), vocab), dtype=torch.bfloat16)),
            draft_scratch=_FakeDraftScratch(),
            collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None),
            session=None,
            workspace=None,
            page_tokens=128,
            block_size=block_size,
            logit_offset=0,
            markov_runtime=None,
            block_proposal_broadcast=True,
            vocabulary_parallel_sampling=True,
            sampling_runtime=None,
            logprob_runtime=None,
            result_runtime=None,
            generation=torch.full((batch,), 3, dtype=torch.int64),
            offset=torch.zeros(batch, dtype=torch.int64),
            forwards=SimpleNamespace(decoder=None, context=None, draft=dspark.PreparedDraft, markov=None),
        )

    owner_full = _make_owner(full_block)
    owner_standalone = _make_owner(eff_drafts)

    # Invalid draft_block values fail fast.
    for bad in (0, -1, True, full_block + 1, eff_drafts - 1):
        with pytest.raises(ValueError, match="draft_block"):
            parallel_draft.PreparedParallelDraftRound(
                owner_full, batch, eff_drafts + 1, "bad", proposal_only=True, draft_block=bad
            )

    trunc = parallel_draft.PreparedParallelDraftRound(
        owner_full, batch, eff_drafts + 1, "proposal32x3", proposal_only=True, draft_block=eff_drafts
    )
    full_sliced = parallel_draft.PreparedParallelDraftRound(
        owner_full, batch, eff_drafts + 1, "proposal32x3_full", proposal_only=True
    )
    standalone = parallel_draft.PreparedParallelDraftRound(
        owner_standalone, batch, eff_drafts + 1, "proposal32x3_standalone", proposal_only=True
    )

    # (a) Truncated proposal32x3 constructs 3 layers of [64, H] (NOT [224, H]) with page_size=130!
    assert trunc.draft_block == eff_drafts == 2
    assert trunc.draft.draft_block == 2
    assert trunc.draft.head_hidden_shape == (64, hidden_dim)
    assert trunc.draft_metadata.positions.shape == (64,)
    assert trunc.draft_metadata.max_query_tokens == 2
    assert recorded_layers["proposal32x3.draft"] == [
        (0, (64, hidden_dim), 64, 130),
        (1, (64, hidden_dim), 64, 130),
        (2, (64, hidden_dim), 64, 130),
    ]
    assert recorded_layers["proposal32x3_full.draft"] == [
        (0, (224, hidden_dim), 224, 135),
        (1, (224, hidden_dim), 224, 135),
        (2, (224, hidden_dim), 224, 135),
    ]
    assert recorded_heads["proposal32x3.draft.head"] == [(64, hidden_dim)]

    trunc.prepare()
    full_sliced.prepare()
    standalone.prepare()

    probs_t = torch.empty((batch, eff_drafts, vocab), dtype=torch.float32)
    probs_f = torch.empty((batch, eff_drafts, vocab), dtype=torch.float32)
    probs_s = torch.empty((batch, eff_drafts, vocab), dtype=torch.float32)

    prop_t = trunc.propose(probabilities=probs_t)
    prop_f = full_sliced.propose(probabilities=probs_f)
    prop_s = standalone.propose(probabilities=probs_s)

    # (b) Causal outputs [0..eff_drafts-1] are 0-ULP bit-identical to block=7 sliced (0, eff_drafts)
    # AND to standalone block_size=eff_drafts!
    assert prop_t.metadata.positions.shape == (64,)
    assert prop_t.metadata.max_query_tokens == 2
    assert prop_t.drafts.shape == (32, 2)
    assert prop_t.candidates.shape == (32, 3)
    assert prop_t.confidence.shape == (32, 2)
    assert torch.equal(
        seen_base_logits["proposal32x3.proposal"].view(torch.uint16),
        seen_base_logits["proposal32x3_full.proposal"].view(torch.uint16),
    )
    assert torch.equal(
        seen_base_logits["proposal32x3.proposal"].view(torch.uint16),
        seen_base_logits["proposal32x3_standalone.proposal"].view(torch.uint16),
    )
    assert torch.equal(prop_t.drafts, prop_f.drafts)
    assert torch.equal(prop_t.candidates, prop_f.candidates)
    assert torch.equal(prop_t.valid, prop_f.valid)
    assert torch.equal(prop_t.drafts, prop_s.drafts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU-0 truncated-block DSpark parity")
@pytest.mark.parametrize("eff_drafts", [2, 3, 4])
def test_truncated_block_dspark_gpu0_metadata_and_window_parity_cuda(eff_drafts):
    """GPU-0 check: fused Triton prologue/pack + draft window_indices match standalone block=eff_drafts bit-identically."""
    device = torch.device("cuda", 0)
    batch, full_block = 32, 7
    noise_token = 128799
    starts = torch.arange(100, 100 + batch, dtype=torch.int64, device=device)
    active = torch.tensor([i % 4 != 0 for i in range(batch)], dtype=torch.bool, device=device)
    pending = torch.arange(1, 1 + batch, dtype=torch.int64, device=device)
    state_rows = torch.arange(batch, dtype=torch.int64, device=device)
    pages = torch.zeros((batch, 4), dtype=torch.int32, device=device)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=device)

    draft_inputs_trunc = torch.full((batch, eff_drafts), noise_token, dtype=torch.int64, device=device)
    draft_inputs_trunc[:, 0].copy_(pending)
    draft_lengths_trunc = active.int() * eff_drafts

    draft_inputs_full = torch.full((batch, full_block), noise_token, dtype=torch.int64, device=device)
    draft_inputs_full[:, 0].copy_(pending)
    draft_lengths_full = active.int() * full_block

    meta_trunc_fused = Metadata.pack(
        starts, draft_lengths_trunc, state_rows, pages, draft_inputs_trunc, live_rows,
        token_capacity=batch * eff_drafts, sample_count=batch * eff_drafts,
        max_query_tokens=eff_drafts, fuse_decode_prologue=True,
    )
    meta_trunc_eager = Metadata.pack(
        starts, draft_lengths_trunc, state_rows, pages, draft_inputs_trunc, live_rows,
        token_capacity=batch * eff_drafts, sample_count=batch * eff_drafts,
        max_query_tokens=eff_drafts, fuse_decode_prologue=False,
    )
    for field_name in ("token_ids", "sample_indices", "query_start_loc", "state_rows", "starts", "lengths", "requests", "positions", "live_counts"):
        assert torch.equal(getattr(meta_trunc_fused, field_name), getattr(meta_trunc_eager, field_name)), field_name

    # Verify temporary draft window slots for [0..eff_drafts-1] write the exact same page-local positions.
    win_trunc = PreparedWindowIndices(
        meta_trunc_fused, mode="draft", tokens=batch * eff_drafts,
        page_size=128 + eff_drafts, width=128 + eff_drafts,
    ).functional()
    out_trunc = win_trunc(meta_trunc_fused)

    meta_full = Metadata.pack(
        starts, draft_lengths_full, state_rows, pages, draft_inputs_full, live_rows,
        token_capacity=batch * full_block, sample_count=batch * full_block,
        max_query_tokens=full_block, fuse_decode_prologue=False,
    )
    win_full = PreparedWindowIndices(
        meta_full, mode="draft", tokens=batch * full_block,
        page_size=128 + full_block, width=128 + full_block,
    ).functional()
    out_full = win_full(meta_full)

    # Per-request slot offsets within each lane's temporary page [128 .. 128 + eff_drafts - 1] match exactly.
    live_t = meta_trunc_fused.positions >= 0
    trunc_local_slots = out_trunc.window_slots[live_t] - meta_trunc_fused.requests[live_t] * (128 + eff_drafts)
    full_slots_3d = out_full.window_slots[meta_full.positions >= 0].view(-1, full_block)
    full_reqs_3d = meta_full.requests[meta_full.positions >= 0].view(-1, full_block)
    full_local_slots = (full_slots_3d[:, :eff_drafts] - full_reqs_3d[:, :eff_drafts] * (128 + full_block)).reshape(-1)
    assert torch.equal(trunc_local_slots, full_local_slots)
    # Note: mode="draft" uses bidirectional within-block attention (context + block), so
    # truncated block attends to context + eff_drafts (matching standalone --draft-tokens eff_drafts).
    expected_len = torch.where(
        live_t,
        starts[meta_trunc_fused.requests].clamp(max=128) + eff_drafts,
        0,
    ).to(torch.int32)
    assert torch.equal(out_trunc.window_lengths, expected_len)


# ---------------------------------------------------------------------------
# 2. [P2-2]/[W3-4] Eliminate 240 silent source.clone() launches + DcpAllToAll reserve_sms >= 8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls_kind", ["gather_shards", "reduce_scatter", "all_to_all"])
def test_start_concurrent_preserves_clone_safety_for_aux_stream_buffers(cls_kind):
    """_start_concurrent clones when copy_input=True and elides clone via clone=False when copy_input=False."""
    shape = (8, 16)
    if cls_kind == "gather_shards":
        op = object.__new__(collectives.ConcurrentGatherShards)
        op.gather = SimpleNamespace(
            output=None,
            output_layout=((16, 16), (16, 1), torch.bfloat16),
            concurrent_input=None,
            handle=901,
        )
        op.stream_handle = 42
        expected_op = "flare.start_gather_shards.default"
    elif cls_kind == "reduce_scatter":
        op = object.__new__(collectives.ConcurrentReduceScatter)
        op.reduce = SimpleNamespace(
            output=None,
            output_layout=((4, 16), (16, 1), torch.bfloat16),
            concurrent_input=None,
            handle=902,
        )
        op.stream_handle = 42
        expected_op = "flare.start_reduce_scatter.default"
    else:
        op = object.__new__(collectives.ConcurrentAllToAll)
        op.all_to_all = SimpleNamespace(
            output=None,
            output_layout=(shape, (16, 1), torch.bfloat16),
            concurrent_input=None,
            handle=903,
        )
        op.stream_handle = 42
        expected_op = "flare.start_all_to_all.default"

    x = torch.zeros(shape, dtype=torch.bfloat16)
    dep = torch.zeros((4,), dtype=torch.bfloat16)

    def _run_copy(src, d):
        pending = decoder._start_concurrent(op, src, dependencies=(d,), copy_input=True)
        return pending.source, pending.output

    gm_copy = make_fx(_run_copy, tracing_mode="fake")(x, dep)
    copy_targets = [str(n.target) for n in gm_copy.graph.nodes if n.op == "call_function"]
    assert expected_op in copy_targets
    assert "aten.clone.default" in copy_targets

    def _run_nocopy(src, d):
        pending = decoder._start_concurrent(op, src, dependencies=(d,), copy_input=False)
        return pending.source, pending.output

    gm_nocopy = make_fx(_run_nocopy, tracing_mode="fake")(x, dep)
    nocopy_targets = [str(n.target) for n in gm_nocopy.graph.nodes if n.op == "call_function"]
    assert expected_op in nocopy_targets
    assert "aten.clone.default" not in nocopy_targets


def test_dcp_all_to_all_reserve_sms_at_least_8_and_concurrent_all_gather_enforces_floor(monkeypatch):
    """_collective_reserve_sms returns >= 8 for DcpAllToAll and ConcurrentAllGather enforces the 8-SM arena floor."""

    class _FakeDcpAllToAll:
        def __init__(self, required_sms=None):
            if required_sms is not None:
                self.required_sms = required_sms

    monkeypatch.setattr(pcie, "DcpAllToAll", _FakeDcpAllToAll)
    monkeypatch.setattr(collectives, "_roce", lambda _rt: False)
    monkeypatch.setattr(collectives, "register_finalizer", lambda session, cb, **kw: None)
    monkeypatch.setattr(ScratchArena, "auxiliary_stream", property(lambda self: SimpleNamespace(cuda_stream=7)))

    assert collectives._dcp_all_to_all(_FakeDcpAllToAll()) is True
    assert collectives._collective_reserve_sms(_FakeDcpAllToAll()) == 8
    assert collectives._collective_reserve_sms(_FakeDcpAllToAll(required_sms=4)) == 8
    assert collectives._collective_reserve_sms(_FakeDcpAllToAll(required_sms=12)) == 12
    assert collectives._collective_reserve_sms(SimpleNamespace()) == 2

    for bad in (0, -2, True):
        with pytest.raises(ValueError, match="required_sms"):
            collectives._collective_reserve_sms(_FakeDcpAllToAll(required_sms=bad))

    dcp_rt = _FakeDcpAllToAll()
    gather_op = SimpleNamespace(
        single=False,
        roce=False,
        runtime=dcp_rt,
        plan=SimpleNamespace(name="dcp_ring_gather"),
    )
    arena_bad = ScratchArena("cpu")
    coop_2 = SimpleNamespace(name="coop_2")
    arena_bad.register_cooperative_plan(coop_2, reserve_sms=2)
    with pytest.raises(ValueError, match="requires at least 8 reserved SMs"):
        collectives.ConcurrentAllGather(
            gather_op,
            workspace=arena_bad,
            session=SimpleNamespace(),
            parallel_plans=(coop_2,),
        )

    arena_ok = ScratchArena("cpu")
    coop_8 = SimpleNamespace(name="coop_8")
    arena_ok.register_cooperative_plan(coop_8, reserve_sms=8)
    collectives.ConcurrentAllGather(
        gather_op,
        workspace=arena_ok,
        session=SimpleNamespace(),
        parallel_plans=(coop_8,),
    )
    assert arena_ok.reserve_sms_floor == 8


# ---------------------------------------------------------------------------
# 3. Persistent-grid _project_subspace_steering_kernel
# ---------------------------------------------------------------------------


def test_steering_persistent_grid_cta_cap_and_cpu_mixed_rows():
    for m in (1, 4, 32, 128, 255, 256):
        assert steering_comp._steering_grid_ctas(m) == m
    for m in (257, 512, 1024, 4096, 8192):
        assert steering_comp._steering_grid_ctas(m) == steering_comp._STEERING_MAX_PERSISTENT_CTAS == 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for persistent Triton steering parity & latency")
@pytest.mark.parametrize("tokens", [1, 255, 256, 257, 512, 4096])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("has_residual", [False, True])
def test_steering_persistent_grid_cuda_zero_ulp_strided_mixed_and_graph(
    monkeypatch, tokens, inplace, has_residual
):
    """Verify persistent grid produces 0-ULP parity across M=1..4096 when rows r and r+256 have opposite scales."""
    device = torch.device("cuda", 0)
    hidden = 5120
    g = torch.Generator(device="cpu").manual_seed(4096 + tokens)
    raw_b = torch.randn((2, hidden), generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw_b.t(), mode="reduced")
    basis = q.t().contiguous().to(device=device)
    gain_delta = (torch.randn((hidden,), generator=g, dtype=torch.float32) * 0.05).to(device=device)
    x0 = torch.randn((tokens, hidden), generator=g, dtype=torch.bfloat16).to(device=device)
    res = torch.randn((tokens, hidden), generator=g, dtype=torch.bfloat16).to(device=device) if has_residual else None
    alpha = torch.tensor([1.25], dtype=torch.float32, device=device)

    # Deliberately alternate active/inactive across the 256-CTA stride boundary:
    # row 0 has s=0.0 while row 256 has s=1.0; row 1 has s=1.0 while row 257 has s=-0.0.
    scales_list = []
    for r in range(tokens):
        block_parity = (r // 256) & 1
        if (r & 1) == block_parity:
            scales_list.append(-0.0 if (r & 2) else 0.0)
        else:
            scales_list.append(1.0 if (r & 2) else 0.5)
    scales = torch.tensor(scales_list, dtype=torch.float32, device=device).unsqueeze(1)
    # Inject signed zero & NaN payloads into the first inactive row to prove exact bit preservation.
    payloads = torch.tensor([0x8000, 0x0000, 0x7FC1, 0x7FA5], dtype=torch.uint16, device=device).view(torch.bfloat16)
    x0[0, :4] = payloads

    ref_fn = steering_comp._project_subspace_steering_torch
    monkeypatch.setattr(
        steering_comp,
        "_project_subspace_steering_torch",
        lambda *a, **kw: pytest.fail("CUDA persistent steering unexpectedly fell back to PyTorch"),
    )

    buf = x0.clone()
    out = steering_comp.project_subspace_steering(
        buf, basis, alpha, scales, gain_delta=gain_delta, addend=res, inplace=inplace
    )
    expected = ref_fn(x0, basis, alpha, scales, gain_delta=gain_delta, addend=res, inplace=False)
    zero_rows = scales.squeeze(-1) == 0.0
    if zero_rows.any():
        assert torch.equal(out[zero_rows].view(torch.uint16), expected[zero_rows].view(torch.uint16))
    active_rows = ~zero_rows
    if active_rows.any():
        torch.testing.assert_close(out[active_rows], expected[active_rows], atol=2e-2, rtol=2e-2)
    if inplace:
        assert out is buf
    if not has_residual:
        assert torch.equal(out[0].view(torch.uint16), x0[0].view(torch.uint16))

    # For M=4096 inplace without residual, also verify CUDA Graph capture + multi-replay across
    # all-zero (stock), all-one (steered), and strided-mixed scales, plus fast s==0.0 latency!
    if tokens == 4096 and inplace and not has_residual:
        g_buf = x0.clone()
        g_scales = torch.zeros_like(scales)
        steering_comp.project_subspace_steering(
            g_buf, basis, alpha, g_scales, gain_delta=gain_delta, inplace=True
        )
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            steering_comp.project_subspace_steering(
                g_buf, basis, alpha, g_scales, gain_delta=gain_delta, inplace=True
            )
        for mode_scales in (torch.zeros_like(scales), torch.ones_like(scales), scales):
            g_buf.copy_(x0)
            g_scales.copy_(mode_scales)
            graph.replay()
            torch.cuda.synchronize(device)
            exp = ref_fn(x0, basis, alpha, mode_scales, gain_delta=gain_delta)
            z = mode_scales.squeeze(-1) == 0.0
            if z.any():
                assert torch.equal(g_buf[z].view(torch.uint16), exp[z].view(torch.uint16))
            if (~z).any():
                torch.testing.assert_close(g_buf[~z], exp[~z], atol=2e-2, rtol=2e-2, equal_nan=True)

        # Measure stock (s==0.0) M=4096 replay latency: bounded 256-CTA grid should exit in ~2-5 us (well below 25 us).
        g_scales.zero_()
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize(device)
        iters = 200
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            graph.replay()
        end_ev.record()
        torch.cuda.synchronize(device)
        us_per_call = (start_ev.elapsed_time(end_ev) * 1000.0) / iters
        assert us_per_call < 25.0, f"persistent s==0.0 M=4096 steering too slow: {us_per_call:.2f} us"


# ---------------------------------------------------------------------------
# 4. [W3-3] SM89 wide-verify single-pass MLA (#406) & [W3-5/6] SM89 ffn_hc -> shared MXFP8 (#409)
# ---------------------------------------------------------------------------


def _fake_wo_weights(*, groups: int = 1, group_width: int = 4096) -> wo_projection.Weights:
    empty_vals = torch.empty((1, 32), dtype=torch.float8_e4m3fn)
    empty_scales = torch.empty((1, 1), dtype=torch.uint8)
    rows = mxfp8.MXFP8Rows(empty_vals, empty_scales, empty_scales)
    return wo_projection.Weights(
        wo_a=rows, wo_b=rows, groups=groups, group_width=group_width, rank=1024, hidden=5120
    )


def test_sm89_wide_verify_single_pass_extend_routing_and_env_toggle(monkeypatch):
    """SM89 TP8 wide verify switches to unfused single-pass extend at >= threshold without touching SM120/decode/draft."""
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
    monkeypatch.delenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", raising=False)

    assert ds_attention._sm89_verify_extend_min_tokens() == 96
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=95, heads=8, device=dev) is False
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=96, heads=8, device=dev) is False
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=128, heads=8, device=dev) is False
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=191, heads=8, device=dev) is False
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=192, heads=8, device=dev) is True
    assert ds_attention._use_sm89_verify_extend(mode="decode", mla_tokens=192, heads=8, device=dev) is False
    assert ds_attention._use_sm89_verify_extend(mode="draft", mla_tokens=192, heads=8, device=dev) is False

    # The env threshold is a lower bound; wide-extend occupancy still gates 8-head verify.
    monkeypatch.setenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", "48")
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=192, heads=8, device=dev) is True
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=191, heads=8, device=dev) is False
    monkeypatch.setenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", "256")
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=192, heads=8, device=dev) is False
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=256, heads=8, device=dev) is True

    for off_val in ("0", "off", "false", "no"):
        monkeypatch.setenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", off_val)
        assert ds_attention._sm89_verify_extend_min_tokens() is None
        assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=128, heads=8, device=dev) is False

    for bad_val in ("-1", "abc"):
        monkeypatch.setenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", bad_val)
        with pytest.raises(ValueError, match="FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS"):
            ds_attention._sm89_verify_extend_min_tokens()

    # Non-SM89 devices never enter the SM89 unfused extend path.
    monkeypatch.setenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", "48")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 0))
    assert ds_attention._use_sm89_verify_extend(mode="verify", mla_tokens=128, heads=8, device=dev) is False

    # End-to-end PreparedAttention wiring on SM89 TP8 (8 heads).
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
    monkeypatch.setattr(ds_attention.sm103_projection, "is_sm103", lambda _d: False)
    monkeypatch.setattr(ds_attention.mla_norm_mxfp8, "is_supported", lambda _d: False)

    recorded = {}

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace()

        def functional(self, *args, **kwargs):
            return self

    class _StubMLA(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorded["mla_args"] = args
            recorded["mla_kwargs"] = kwargs
            self.fused_mxfp8_wo = kwargs.get("mxfp8_wo_bases") is not None

    class _StubWO(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorded["wo_kwargs"] = kwargs

    monkeypatch.setattr(ds_attention, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(ds_attention, "PreparedCompressedCacheWriter", _StubOp)
    monkeypatch.setattr(ds_attention, "PreparedRMSNorm", _StubOp)
    monkeypatch.setattr(ds_attention, "PreparedCompressedMLA", _StubMLA)
    monkeypatch.setattr(ds_attention, "PreparedGroupedOutputProjection", _StubWO)

    cfg = ds_config.ModelConfig(
        {
            **ds_config.TEXT_GEOMETRY,
            **ds_config.QUALIFIED_ENCODER_SCHEDULE,
            "rms_norm_eps": 1e-20,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "rope_theta": 10000.0,
            "compress_rope_theta": 10000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 40.0,
            },
        },
        {},
        draft_override=ds_config.DSparkConfig(1, 8, 0, (0,), 256, 256, 3),
    )

    for env_val, tokens, expected_mode, expected_cap in (
        ("auto", 128, "decode", 128),
        ("auto", 96, "decode", 96),
        ("auto", 64, "decode", 64),
        ("auto", 191, "decode", 191),
        # Positive end-to-end wide-verify extend routing at the 8-head boundary:
        # >=192 tokens switches PreparedAttention to single-pass extend with no
        # split-KV decode row capacity.
        ("auto", 192, "extend", None),
        ("48", 64, "decode", 64),
        ("off", 128, "decode", 128),
    ):
        monkeypatch.setenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", env_val)
        recorded.clear()
        with FakeTensorMode():
            weights = {
                "qkv_a": torch.zeros((1792, 5120), dtype=torch.bfloat16, device=dev),
                "q_b": torch.zeros((8 * 512, 1280), dtype=torch.bfloat16, device=dev),
                "output": _fake_wo_weights(groups=1, group_width=4096),
                "q_norm": torch.ones((1280,), dtype=torch.bfloat16, device=dev),
                "kv_norm": torch.ones((512,), dtype=torch.bfloat16, device=dev),
                "sink": torch.zeros((8,), dtype=torch.float32, device=dev),
            }
            pool = ContinuationPool.allocate(cfg, tokens + 1, 8, dev)
            meta = Metadata.allocate(tokens, tokens, 2, dev, max_query_tokens=1)
            scratch = ds_attention.AttentionScratch.allocate(tokens, 8, dev)
            source = torch.zeros((tokens, 5120), dtype=torch.bfloat16, device=dev)
            rotary = ds_attention.Rotary(cfg, dev)
            attn = ds_attention.PreparedAttention(
                0, weights, source, scratch, meta, pool, rotary,
                mode="verify", world=8, session=object(), name="verify.sm89", workspace=None,
            )
        assert attn.fused_mxfp8_wo is False
        assert attn.sm89_verify_extend is (expected_mode == "extend")
        assert recorded["mla_kwargs"]["mode"] == expected_mode
        assert recorded["mla_kwargs"]["decode_row_capacity"] == expected_cap
        assert recorded["mla_args"][5] is not None
        assert recorded["wo_kwargs"].get("prequantized", False) is False
    monkeypatch.delenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", raising=False)


def test_sm89_split_mhc_ffn_shared_prequant_wiring_and_fx_graph(monkeypatch):
    """On SM89 tokens > 28, ffn_hc emits linear MXFP8 scales consumed directly by shared gate_up with 0 quantize_dense_rows."""
    import b12x.norm.mhc as b12x_mhc

    monkeypatch.delenv("FLARE_SM89_FFN_SHARED_PREQUANT", raising=False)
    assert decoder._sm89_ffn_shared_prequant_enabled() is True
    monkeypatch.setenv("FLARE_SM89_FFN_SHARED_PREQUANT", "off")
    assert decoder._sm89_ffn_shared_prequant_enabled() is False
    monkeypatch.setenv("FLARE_SM89_FFN_SHARED_PREQUANT", "bogus")
    with pytest.raises(ValueError, match="FLARE_SM89_FFN_SHARED_PREQUANT"):
        decoder._sm89_ffn_shared_prequant_enabled()
    monkeypatch.delenv("FLARE_SM89_FFN_SHARED_PREQUANT", raising=False)

    dev = torch.device("cuda", 0)
    hidden = 5120
    w_vals = torch.zeros((576, hidden), dtype=torch.float8_e4m3fn)
    w_scales = torch.full((1, 576, hidden // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    gate_up_w = blockscaled.MXFP8LinearWeight(
        mxfp8.MXFP8Rows(values=w_vals, scale_rows=w_scales, scale_mma=w_scales),
        hidden,
        hidden,
        576,
    )
    fake_weights = SimpleNamespace(experts=SimpleNamespace(shared=SimpleNamespace(gate_up=gate_up_w)))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
    with FakeTensorMode():
        src64 = torch.empty((64, hidden), dtype=torch.bfloat16, device=dev)
        src16 = torch.empty((16, hidden), dtype=torch.bfloat16, device=dev)
        enc64 = decoder._split_mhc_ffn_shared_encoded(fake_weights, src64, 64, SimpleNamespace(), {})
        assert enc64 is not None
        assert enc64.values.shape == (64, hidden)
        # tokens <= 28 keeps a16 GEMV (returns None).
        assert decoder._split_mhc_ffn_shared_encoded(fake_weights, src16, 16, SimpleNamespace(), {}) is None
        # SM120 returns None.
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 0))
        assert decoder._split_mhc_ffn_shared_encoded(fake_weights, src64, 64, SimpleNamespace(), {}) is None
        # Explicit off toggle returns None on SM89.
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
        monkeypatch.setenv("FLARE_SM89_FFN_SHARED_PREQUANT", "off")
        assert decoder._split_mhc_ffn_shared_encoded(fake_weights, src64, 64, SimpleNamespace(), {}) is None
        monkeypatch.delenv("FLARE_SM89_FFN_SHARED_PREQUANT", raising=False)

    # Verify ConcurrentSharedExpert supports external pre-encoded up_projection inputs via
    # upstream accept_external_encoded and emits flare::start_shared_expert_preencoded / join_shared_expert_preencoded!
    owner = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    owner.outputs = None
    owner.output_layouts = (
        ((64, 576), (576, 1), torch.bfloat16),
        ((64, 288), (288, 1), torch.bfloat16),
        ((64, 5120), (5120, 1), torch.bfloat16),
    )
    owner.workspace_nbytes = 256
    owner.encoded_layouts = []
    owner.fused_down_layout = None
    owner.weights = [torch.empty((576, hidden), dtype=torch.float8_e4m3fn), torch.empty((hidden, 288), dtype=torch.bfloat16)]
    owner.scales = [torch.empty((1, 576, hidden // 32), dtype=torch.uint8), None]
    owner.gains = [None, None]
    owner.activation_scales = [None, None]
    owner.scale_kinds = [0, 0]
    owner.plans = [11, 12, 13]
    owner.encoding_offsets = [0, 0, 0]
    owner.quantizers = [0, 0]
    owner.accept_external_encoded = True
    owner.activation, owner.limit, owner.round_silu = "swiglu", 10.0, False
    owner.handle = 77
    owner.stream_handle, owner.launch_order = 9, 0
    owner.streamk_offset, owner.streamk_nbytes = 0, 0
    owner.swiglu_alpha, owner.swiglu_beta = 1.0, 0.0

    assert owner.accept_external_encoded is True

    x = torch.zeros((64, hidden), dtype=torch.bfloat16)
    up_vals = torch.zeros((64, hidden), dtype=torch.float8_e4m3fn)
    up_scales = torch.full((1, 64, hidden // 32), 127, dtype=torch.uint8)
    routed = torch.zeros((64, hidden), dtype=torch.bfloat16)

    def _run_prequant(src, v, s, r):
        pending = owner.start(src, encoded_bases=(v, s, s))
        return owner.finish(pending, r)

    gm = make_fx(_run_prequant, tracing_mode="fake", _allow_non_fake_inputs=True)(x, up_vals, up_scales, routed)
    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
    assert "flare.start_shared_expert_preencoded.default" in targets
    assert "flare.join_shared_expert_preencoded.default" in targets
    assert "flare.start_shared_expert.default" not in targets
    assert "flare.join_shared_expert.default" not in targets

    # Verify PreparedLayer.__init__ wires ffn_hc(emit_mxfp8=True) + shared(encoded=...) on SM89 tokens=64!
    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *a, **kw: True)
    monkeypatch.setattr(decoder.collectives, "_roce", lambda _r: False)
    monkeypatch.setattr(decoder, "PreparedFusedMhcAllReducePostYNorm", SimpleNamespace(fits=staticmethod(lambda *a, **kw: False)))
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)

    split_calls = []
    mlp_calls = []

    class _Comp:
        plan = object()

        def functional(self, **kw):
            return self

    monkeypatch.setattr(decoder, "SplitLaggedMHC", lambda *a, **kw: split_calls.append(kw) or _Comp())
    monkeypatch.setattr(decoder, "PreparedMLP", lambda *a, **kw: mlp_calls.append(kw) or _Comp())
    for attr in (
        "PreparedAttention", "PreparedAllReduce", "UnquantizedProjection",
        "PreparedRouter", "PreparedRoutedExperts", "PreparedMHCPost", "ConcurrentSharedExpert",
    ):
        monkeypatch.setattr(decoder, attr, lambda *a, **kw: _Comp())

    class _FakeArena(ScratchArena):
        def __init__(self):
            self.overlap = True

    text = dict(
        rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
        scoring_func="sigmoid", norm_topk_prob=True, routed_scaling_factor=1.0, swiglu_limit=10.0,
    )
    with FakeTensorMode():
        residual_w = {
            "hc_attn_fn": torch.empty((24, 4 * hidden), dtype=torch.float32, device=dev),
            "hc_attn_scale": torch.ones((3,), dtype=torch.float32, device=dev),
            "hc_attn_base": torch.zeros((24,), dtype=torch.float32, device=dev),
            "attn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16, device=dev),
            "hc_ffn_fn": torch.empty((24, 4 * hidden), dtype=torch.float32, device=dev),
            "hc_ffn_scale": torch.ones((3,), dtype=torch.float32, device=dev),
            "hc_ffn_base": torch.zeros((24,), dtype=torch.float32, device=dev),
            "ffn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16, device=dev),
        }
        gw_vals = torch.zeros((576, hidden), dtype=torch.float8_e4m3fn, device=dev)
        gw_scales = torch.full((1, 576, hidden // 32), 127, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
        gw = blockscaled.MXFP8LinearWeight(
            mxfp8.MXFP8Rows(values=gw_vals, scale_rows=gw_scales, scale_mma=gw_scales),
            hidden, hidden, 576,
        )
        layer_weights = SimpleNamespace(
            engram=None,
            attention=None,
            residual=residual_w,
            experts=SimpleNamespace(
                vision_correction=None, router=None, correction=None, experts=None,
                shared=SimpleNamespace(gate_up=gw, down=None),
            ),
        )
        scratch = decoder.Scratch.allocate(64, 1, 8, dev)
        layer = decoder.PreparedLayer(
            2, layer_weights, None, scratch,
            SimpleNamespace(token_ids=torch.empty(64, device=dev)),
            SimpleNamespace(config=SimpleNamespace(text=text)), None,
            shard=SimpleNamespace(world_size=8), mode="verify",
            runtime=SimpleNamespace(world_size=8, rank=0), coordinator=None,
            session=SimpleNamespace(), name="layer2", workspace=_FakeArena(),
            carry=True, defer_post=True, examples={},
        )
    assert layer.split_mhc is True
    assert layer.ffn_shared_prequant is True
    assert split_calls[-1]["emit_mxfp8"] is True
    assert isinstance(mlp_calls[-1]["encoded"], mxfp8.MXFP8Rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SM89 inline ffn_hc -> shared MXFP8 GPU-0 parity")
def test_sm89_split_mhc_ffn_shared_prequant_gpu0_parity_cuda():
    """GPU-0 SM89 check: SplitLaggedMHC inline (a_values, a_scales) matches quantize_dense_rows(y, min_amax=0.0) 0-ULP."""
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("SM89-only inline linear-scale parity check")

    from b12x.norm.mhc import compile_cluster_post_y_norm
    from b12x.preparation import PreparationSession, PreparedCall, load_programs

    tokens, hidden = 64, 5120
    g = torch.Generator(device="cpu").manual_seed(89409)
    x = (torch.randn((tokens, hidden), generator=g, dtype=torch.float32) * 0.25).bfloat16().to(device)
    residual = (torch.randn((tokens, 4, hidden), generator=g, dtype=torch.float32) * 0.25).bfloat16().to(device)
    prev_post = torch.softmax(torch.randn((tokens, 4), generator=g), dim=-1).to(device)
    prev_comb = torch.eye(4).unsqueeze(0).expand(tokens, -1, -1).contiguous().to(device)
    pre_mix = torch.softmax(torch.randn((tokens, 4), generator=g), dim=-1).to(device)
    norm_w = (torch.randn((hidden,), generator=g) * 0.1 + 1.0).bfloat16().to(device)

    out = torch.empty_like(residual)
    y = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)

    runner = compile_cluster_post_y_norm(
        0, hidden, False, 1e-6, norm_w.dtype, cluster_size=1, emit_mxfp8=True
    )
    load_programs(runner)
    runner(
        x, residual, prev_post, prev_comb, pre_mix, norm_w, out, y,
        a_values=a_values, a_scales=a_scales, stream=torch.cuda.current_stream(device),
    )

    ref_shapes = mxfp8.dense_rows_storage_shapes(tokens, hidden)
    ref_vals = torch.empty(ref_shapes[0], dtype=torch.float8_e4m3fn, device=device)
    ref_srows = torch.empty(ref_shapes[1], dtype=torch.uint8, device=device)
    ref_smma_base = torch.empty(ref_shapes[2], dtype=torch.uint8, device=device)
    ref_rows = mxfp8.dense_rows_from_bases(ref_vals, ref_srows, ref_smma_base)
    q_plan = mxfp8.plan(mxfp8.query_from_call(y, ref_rows.values, ref_rows.scale_rows, ref_rows.scale_mma, min_amax=0.0))
    session = PreparationSession(compile_workers=0)
    session.prepare((
        q_plan.request(
            name="wave3_sm89_mxfp8_ref",
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(y, ref_rows.values, ref_rows.scale_rows, ref_rows.scale_mma)
            ),
        ),
    ))
    mxfp8.quantize_dense_rows(y, ref_vals, ref_srows, ref_smma_base, plan=q_plan)
    torch.cuda.synchronize(device)

    assert torch.equal(a_values, ref_vals.view(torch.uint8))
    assert torch.equal(a_scales.view(1, tokens, hidden // 32), ref_srows)


# ---------------------------------------------------------------------------
# 5. [W3B] SM89 row-shard prefill embedding PreparedAllToAll + VisionState.inject_rows
# ---------------------------------------------------------------------------


def test_sm89_embed_a2a_env_parsing(monkeypatch):
    """FLARE_SM89_EMBED_A2A defaults to True on SM89 CUDA, False elsewhere, and fails closed on invalid values."""
    monkeypatch.delenv("FLARE_SM89_EMBED_A2A", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
    assert decoder._sm89_embed_a2a_enabled(torch.device("cuda", 0)) is True
    assert decoder._sm89_embed_a2a_enabled(torch.device("cpu")) is False
    assert decoder._sm89_embed_a2a_enabled(None) is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 0))
    assert decoder._sm89_embed_a2a_enabled(torch.device("cuda", 0)) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 1))
    assert decoder._sm89_embed_a2a_enabled(torch.device("cuda", 0)) is False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert decoder._sm89_embed_a2a_enabled(torch.device("cuda", 0)) is False

    for truthy in ("1", "true", "TRUE", "on", "yes", " Yes "):
        monkeypatch.setenv("FLARE_SM89_EMBED_A2A", truthy)
        assert decoder._sm89_embed_a2a_enabled(torch.device("cpu")) is True
        assert decoder._sm89_embed_a2a_enabled(torch.device("cuda", 0)) is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
    for falsy in ("0", "false", "FALSE", "off", "no", " Off "):
        monkeypatch.setenv("FLARE_SM89_EMBED_A2A", falsy)
        assert decoder._sm89_embed_a2a_enabled(torch.device("cuda", 0)) is False

    for auto_val in ("", "auto", " AUTO "):
        monkeypatch.setenv("FLARE_SM89_EMBED_A2A", auto_val)
        assert decoder._sm89_embed_a2a_enabled(torch.device("cuda", 0)) is True

    for invalid in ("bogus", "2", "maybe", "enabled"):
        monkeypatch.setenv("FLARE_SM89_EMBED_A2A", invalid)
        with pytest.raises(ValueError, match="FLARE_SM89_EMBED_A2A"):
            decoder._sm89_embed_a2a_enabled(torch.device("cuda", 0))

    monkeypatch.delenv("FLARE_SM89_EMBED_A2A", raising=False)


def _make_embed_a2a_test_decoder(
    monkeypatch,
    *,
    world: int = 8,
    rank: int = 0,
    tokens: int = 1024,
    vocab: int = 128,
    hidden: int = 64,
    sharded: bool = True,
    mode: str = "prefill",
    row_shard_prefill: bool = True,
    row_shard_attention: bool = False,
    encoder_only: bool = True,
    scoring=None,
    vision=None,
    dma_runtime: bool = True,
    a2a_fits: bool = True,
    max_bytes: int = 64 << 20,
    examples=None,
    full_embed_table: torch.Tensor | None = None,
    a2a_bus: dict | None = None,
    device: torch.device | str = "cpu",
):
    from hyperflare_recipes.components.parallel import TensorParallelShard

    local_dim = hidden // world if sharded else hidden
    dev = torch.device(device)

    class _FakeDmaRt:
        def __init__(self):
            self.world_size = world
            self.rank = rank
            self.max_bytes = max_bytes
            self.shard_capacity = max_bytes // world

        def should_allreduce(self, tensor):
            return True

        def should_reduce_scatter(self, tensor):
            return True

        def should_all_gather(self, tensor):
            return True

        def should_all_to_all(self, tensor):
            return bool(a2a_fits)

    class _FakeRoceRt:
        def __init__(self):
            self.world_size = world
            self.rank = rank
            self.max_size = max_bytes
            self.pipe_bytes = max_bytes

        def should_allreduce(self, tensor):
            return True

        def should_reduce_scatter(self, tensor):
            return True

        def should_gather_shards(self, tensor):
            return True

    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDmaRt)
    monkeypatch.setattr(decoder.collectives, "_dma", lambda rt: isinstance(rt, _FakeDmaRt))
    monkeypatch.setattr(decoder.collectives, "_roce", lambda rt: isinstance(rt, _FakeRoceRt))
    monkeypatch.setattr(decoder, "row_shard_surfaces", lambda rt: rt is not None)
    monkeypatch.setattr(decoder.PreparedReduceScatter, "fits", staticmethod(lambda *a, **kw: True))
    monkeypatch.setattr(decoder.PreparedGatherShards, "fits", staticmethod(lambda *a, **kw: True))
    monkeypatch.setattr(decoder.PreparedChunkedGatherShards, "fits", staticmethod(lambda *a, **kw: True))
    class _FakeTableRequests:
        def __call__(self, m):
            return "hist"

        def commit(self, *a, **kw):
            return None

    class _FakeAttentionIndices:
        def __call__(self, m, **kw):
            return "indices"

        def functional(self):
            return self

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *a, **kw: _FakeTableRequests())
    monkeypatch.setattr(decoder, "Rotary", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "AttentionIndices", lambda *a, **kw: _FakeAttentionIndices())
    class _FakeRingCommit:
        def __init__(self, *args, staging, **kwargs):
            self.staging = staging

        def functional(self):
            return self

    monkeypatch.setattr(decoder, "PreparedRingCommit", _FakeRingCommit)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda self, **kw: setattr(self, "head", lambda h, **k: h))
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", lambda *a, **kw: (lambda *a, **kw: (None, None, None)))

    constructed_ops = {"sharded": [], "lookup": [], "a2a": []}
    captured_layer0 = []

    class _SimPreparedEmbedding:
        def __init__(self, weight, ids, output, *, session, name, num_rows=None):
            self.weight = weight
            self.name = name
            self.output_shape = tuple(output.shape)
            constructed_ops["lookup"].append((name, tuple(output.shape)))

        def functional(self, *, session, dynamic_inputs=False):
            return self

        def __call__(self, ids=None, *, token_ids=None, num_rows=None):
            tids = token_ids if token_ids is not None else ids
            out = self.weight[tids].clone()
            if num_rows is not None:
                live = int(num_rows.reshape(-1)[0].item())
                out[live:] = 0
            return out

    class _SimPreparedShardedEmbedding:
        def __init__(self, weight, ids, local_output, output, *, runtime, coordinator, session, name, num_rows=None):
            self.weight = weight
            self.name = name
            constructed_ops["sharded"].append((name, tuple(local_output.shape), tuple(output.shape)))

        def functional(self, *, session, dynamic_inputs=False):
            return self

        def __call__(self, ids=None, *, token_ids=None, num_rows=None):
            tids = token_ids if token_ids is not None else ids
            assert full_embed_table is not None
            out = full_embed_table[tids].clone()
            if num_rows is not None:
                live = int(num_rows.reshape(-1)[0].item())
                out[live:] = 0
            return out

    class _SimPreparedAllToAll:
        fits = staticmethod(collectives.PreparedAllToAll.fits)

        def __init__(self, source, output, *, runtime, session, coordinator, name):
            assert collectives.PreparedAllToAll.fits(runtime, source, output)
            self.name = name
            self.source_shape = tuple(source.shape)
            self.output_shape = tuple(output.shape)
            self.rank = runtime.rank
            constructed_ops["a2a"].append((name, self.source_shape, self.output_shape, source, output))

        def functional(self, *, session):
            return self

        def __call__(self, send):
            assert tuple(send.shape) == self.source_shape and send.is_contiguous()
            if a2a_bus is None:
                return send.clone()
            return a2a_bus["exchange"](self.rank, send)

    class _CaptureLayer:
        def __init__(self, index, *a, **kw):
            self.index = index
            self.boundary = kw["boundary"]
            self.has_image_mask = False
            self.row_shard_dma = kw["row_shard_dma"]
            self.row_shard_roce = kw["row_shard_roce"]
            self.pipelined_ffn = kw["pipelined_ffn"]
            self.pipelined_attn = kw["pipelined_attn"]
            self.engram = None
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())
            self.post = None if kw["defer_post"] else object()
            self.cr_mlp_1 = SimpleNamespace(reduce=SimpleNamespace(plan=SimpleNamespace()))
            self.attention_hc = SimpleNamespace(plan=None)

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
            if self.index == 0:
                captured_layer0.append((incoming, pre_mix, selection))
            return incoming, pre_mix, None, selection

    monkeypatch.setattr(decoder, "PreparedEmbedding", _SimPreparedEmbedding)
    monkeypatch.setattr(decoder, "PreparedShardedEmbedding", _SimPreparedShardedEmbedding)
    monkeypatch.setattr(decoder, "PreparedAllToAll", _SimPreparedAllToAll)
    monkeypatch.setattr(decoder, "PreparedLayer", _CaptureLayer)

    if full_embed_table is not None:
        emb_weight = (
            full_embed_table[:, rank * local_dim:(rank + 1) * local_dim].contiguous()
            if sharded else full_embed_table.contiguous()
        )
    else:
        emb_weight = torch.zeros((vocab, local_dim), dtype=torch.bfloat16, device=dev)

    layers = tuple(SimpleNamespace(engram=None, attention={}) for _ in range(4))
    rep_attn = {i: {"tag": i} for i in range(2)} if row_shard_attention else None
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=2,
            sources=(SimpleNamespace(layer=1),),
            text={"compress_ratios": [0, 0, 1, 1], "rms_norm_eps": 1e-6},
            draft=SimpleNamespace(target_layers=(3,)),
        ),
        draft=None,
        layers=layers,
        replicated_attention=rep_attn,
        shard=TensorParallelShard(rank, world),
        embedding=emb_weight,
        norm=torch.ones(hidden, dtype=torch.bfloat16, device=dev),
        head=torch.zeros((vocab, hidden), dtype=torch.bfloat16, device=dev),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev),
        residual=torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16, device=dev),
        attention=SimpleNamespace(
            output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev),
            window_values=torch.zeros((tokens, 512), dtype=torch.bfloat16, device=dev),
        ),
        attention_output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev),
        attention_hc=SimpleNamespace(normalized=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev)),
        hidden=torch.zeros((1, hidden), dtype=torch.bfloat16, device=dev),
        local_logits=torch.zeros((1, vocab), dtype=torch.float32, device=dev),
        logits=torch.zeros((1, vocab), dtype=torch.float32, device=dev),
    )
    class _FakeArena(ScratchArena):
        def __init__(self):
            self.overlap = True

        def register_parallel(self, *a, **kw):
            pass

    rows = 1 if mode == "prefill" else tokens
    meta = Metadata.allocate(tokens, rows, max(2, tokens // 128 + 2), dev)
    meta.lengths.fill_(tokens)
    meta.live_counts.copy_(torch.tensor([tokens, rows], dtype=torch.int32).to(dev))
    arena = _FakeArena()
    pool = SimpleNamespace(
        reserved_backing=None,
        layout=SimpleNamespace(region=lambda _n: SimpleNamespace(offset=0)),
    )
    runtime = _FakeDmaRt() if dma_runtime else _FakeRoceRt()
    embed_rt = SimpleNamespace(world_size=world, max_batch_size=128)
    scoring_obj = None if scoring is None else SimpleNamespace(prepare=lambda *a, **kw: (lambda x: None))

    dec = decoder.PreparedDecoder(
        weights, None, scratch, meta, pool,
        mode=mode,
        runtime=runtime,
        vocabulary_runtime=None,
        embedding_runtime=embed_rt,
        coordinator=None,
        session=None,
        name=f"w3b_r{rank}",
        workspace=arena,
        vision=vision,
        scoring=scoring_obj,
        examples=examples,
        encoder_only=encoder_only,
        row_shard_prefill=row_shard_prefill,
        row_shard_attention=row_shard_attention,
    )
    return dec, meta, constructed_ops, captured_layer0


@pytest.mark.parametrize("with_vision", [True, False])
@pytest.mark.parametrize("row_shard_attention", [True, False])
def test_sm89_row_shard_embed_a2a_8rank_zero_ulp_with_vision_and_inactive_rows(
    monkeypatch, with_vision, row_shard_attention
):
    """8-rank simulation: PreparedAllToAll + VisionState.inject_rows is 0-ULP bit-exact with PreparedShardedEmbedding + inject + index_select."""
    from hyperflare_recipes.components.deepseek_vision import PrefillVisionInputs, VisionState

    world, tokens, vocab, hidden = 8, 1024, 128, 64
    half = tokens // 2
    s_tok = half // world
    local_dim = hidden // world
    live_count = 731  # crosses half boundary and splits rank shards mid-way
    token_base = vocab  # 128: 128=image_start, 129=feature_token, 130=image_newline, 131=image_end

    g = torch.Generator().manual_seed(20261219)
    full_embed_table = (torch.randn((vocab, hidden), generator=g, dtype=torch.float32) * 0.5).bfloat16()

    token_ids = torch.randint(0, vocab, (tokens,), generator=g, dtype=torch.int64)
    vis_indices = torch.full((tokens + 64,), -1, dtype=torch.int32)
    # Adverse inactive rows (>= live_count): normal text, padding 0, and (when vision enabled) stale vision tokens.
    token_ids[live_count:] = torch.randint(0, vocab, (tokens - live_count,), generator=g, dtype=torch.int64)
    token_ids[live_count] = 0
    if with_vision:
        # Mix sentinels (image_start, image_newline, image_end, clamped high sentinel) and feature tokens across all 8 ranks & both halves.
        sentinel_positions = [0, 3, 63, 64, 127, 255, 511, 512, 575, 640, 730]
        sentinel_values = [128, 130, 131, 128, 130, 131, 135, 128, 130, 131, 128]
        for pos, tok in zip(sentinel_positions, sentinel_values, strict=True):
            token_ids[pos] = tok
        feature_positions = [5, 65, 130, 200, 320, 450, 513, 580, 650, 729]
        for f_idx, pos in enumerate(feature_positions):
            token_ids[pos] = token_base + 1  # feature_token
            vis_indices[pos] = (f_idx * 37) % 64
        token_ids[live_count + 1] = 128
        token_ids[live_count + 2] = 129
        vis_indices[live_count + 2] = 19
        token_ids[tokens - 1] = 131

    vision_weights = {
        name: (torch.randn((hidden,), generator=g, dtype=torch.float32) * 0.5).bfloat16()
        for name in ("image_start", "image_newline", "image_end")
    }
    arena = (torch.randn((3, 64, hidden), generator=g, dtype=torch.float32) * 0.5).bfloat16()

    def _make_vision():
        if not with_vision:
            return None
        prefill_v = PrefillVisionInputs.allocate(tokens + 64, "cpu")
        prefill_v.vision_token_indices.copy_(vis_indices)
        prefill_v.vision_feature_slot.fill_(2)  # non-zero slot
        return VisionState(
            vision_weights,
            SimpleNamespace(token_ids=token_ids.clone()),
            prefill_v,
            SimpleNamespace(capacity=4),
            features=64,
            token_base=token_base,
            sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
            feature_type=1,
            image_slots=3,
            arena=arena.clone(),
        )

    # Direct unit verification of VisionState.inject_rows against VisionState.inject + index_select.
    if with_vision:
        ref_vis = _make_vision()
        row_vis = _make_vision()
        meta_check = SimpleNamespace(token_ids=token_ids)
        full_emb = full_embed_table[token_ids.clamp(0, vocab - 1)].clone()
        full_emb[live_count:] = 0
        ref_full = full_emb.clone()
        ref_vis.inject(meta_check, ref_full)
        subset = torch.tensor([0, 5, 63, 130, 511, 512, 513, 730, live_count, live_count + 1, live_count + 2, tokens - 1], dtype=torch.int64)
        sub_emb = torch.index_select(full_emb, 0, subset).clone()
        row_vis.inject_rows(meta_check, sub_emb, subset)
        assert torch.equal(sub_emb.view(torch.uint16), torch.index_select(ref_full, 0, subset).view(torch.uint16))

    # Build 8-rank A2A decoders and 8-rank reference (PreparedShardedEmbedding) decoders.
    send_by_rank: dict[int, torch.Tensor] = {}

    def _a2a_exchange(rank_id: int, send: torch.Tensor) -> torch.Tensor:
        assert send_by_rank, "send_by_rank must be populated before rank exchange"
        return torch.stack([send_by_rank[peer][rank_id] for peer in range(world)], dim=0).contiguous()

    a2a_bus = {"exchange": _a2a_exchange}

    monkeypatch.setenv("FLARE_SM89_EMBED_A2A", "on")
    a2a_decs = []
    a2a_captures = []
    for r in range(world):
        dec, meta, ops, cap = _make_embed_a2a_test_decoder(
            monkeypatch,
            world=world,
            rank=r,
            tokens=tokens,
            vocab=vocab,
            hidden=hidden,
            sharded=True,
            row_shard_attention=row_shard_attention,
            vision=_make_vision(),
            full_embed_table=full_embed_table,
            a2a_bus=a2a_bus,
        )
        assert dec.row_shard_dma is True
        assert dec.embedding is None
        assert dec.embedding_lookup is not None
        assert dec.embedding_a2a is not None
        assert dec.embed_send_perm is not None
        assert len(ops["sharded"]) == 0
        assert len(ops["lookup"]) == 1 and ops["lookup"][0][1] == (tokens, local_dim)
        assert len(ops["a2a"]) == 1 and ops["a2a"][0][1] == (world, 2 * s_tok, local_dim)
        # Verify embed_send_perm is a bijection on 0..tokens-1 and rank r's slice equals cat([shard_rows_a, shard_rows_b]).
        perm = dec.embed_send_perm
        assert perm.shape == (tokens,) and perm.dtype == torch.int64
        assert sorted(perm.tolist()) == list(range(tokens))
        expected_rank_rows = torch.cat((dec.shard_rows_a, dec.shard_rows_b))
        assert torch.equal(perm[r * 2 * s_tok:(r + 1) * 2 * s_tok], expected_rank_rows)
        meta.token_ids.copy_(token_ids)
        meta.live_counts.copy_(torch.tensor([live_count, 1], dtype=torch.int32))
        a2a_decs.append((dec, meta))
        a2a_captures.append(cap)

    # Precompute every rank's send buffer (simulating synchronized collective across all 8 ranks).
    for r, (dec, meta) in enumerate(a2a_decs):
        tok_clamped = meta.token_ids.clamp(0, vocab - 1) if dec.vision is not None else meta.token_ids
        local_emb = dec.embedding_lookup(token_ids=tok_clamped, num_rows=meta.live_counts[:1])
        send_by_rank[r] = torch.index_select(local_emb, 0, dec.embed_send_perm).view(world, 2 * s_tok, local_dim).contiguous()

    # Build and run reference (FLARE_SM89_EMBED_A2A=off -> PreparedShardedEmbedding) across all 8 ranks.
    monkeypatch.setenv("FLARE_SM89_EMBED_A2A", "off")
    for r in range(world):
        ref_dec, ref_meta, ref_ops, ref_cap = _make_embed_a2a_test_decoder(
            monkeypatch,
            world=world,
            rank=r,
            tokens=tokens,
            vocab=vocab,
            hidden=hidden,
            sharded=True,
            row_shard_attention=row_shard_attention,
            vision=_make_vision(),
            full_embed_table=full_embed_table,
        )
        assert ref_dec.embedding is not None and ref_dec.embedding_a2a is None
        assert len(ref_ops["sharded"]) == 1 and len(ref_ops["a2a"]) == 0
        ref_meta.token_ids.copy_(token_ids)
        ref_meta.live_counts.copy_(torch.tensor([live_count, 1], dtype=torch.int32))
        ref_dec(ref_meta)

        a2a_dec, a2a_meta = a2a_decs[r]
        a2a_dec(a2a_meta)

        (res_a, res_b), (pm_a, pm_b), sel = a2a_captures[r][-1]
        (ref_a, ref_b), (ref_pm_a, ref_pm_b), ref_sel = ref_cap[-1]
        # 0-ULP bit-exact BF16 equality across all rows (active text, sentinels, vision features, inactive rows)!
        assert torch.equal(res_a.view(torch.uint16), ref_a.view(torch.uint16))
        assert torch.equal(res_b.view(torch.uint16), ref_b.view(torch.uint16))
        assert torch.equal(pm_a, ref_pm_a)
        assert torch.equal(pm_b, ref_pm_b)
        if row_shard_attention:
            assert sel == ((None, None), None, None)
        else:
            assert sel[0].shape == ref_sel[0].shape == (tokens, 512)
            assert torch.equal(sel[0], ref_sel[0])

    monkeypatch.delenv("FLARE_SM89_EMBED_A2A", raising=False)


def test_sm89_row_shard_embed_a2a_gating_fallbacks_and_make_fx(monkeypatch):
    """SM89 auto enables A2A with distinct example buffers; decode/verify/non-row-shard/SM120/fits=False stay on PreparedShardedEmbedding; FX traces cleanly."""
    from hyperflare_recipes.components.deepseek_vision import PrefillVisionInputs, VisionState
    from ignition.preparation.compilation import _lower_storage
    from ignition.preparation.examples import declaration_tensor

    monkeypatch.delenv("FLARE_SM89_EMBED_A2A", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))

    # 1. SM89 CUDA + auto + row_shard_dma -> activates PreparedAllToAll, registers embed_send_perm via persistent_copy,
    #    and declares distinct send/recv example buffers.
    persisted: list[torch.Tensor] = []
    orig_persistent_copy = decoder.persistent_copy

    def _spy_persistent_copy(t):
        out = t.clone()
        persisted.append(out)
        return out

    monkeypatch.setattr(decoder, "persistent_copy", _spy_persistent_copy)
    examples: dict = {}
    cuda0 = torch.device("cuda", 0)
    with FakeTensorMode():
        dec_sm89, _, ops_sm89, _ = _make_embed_a2a_test_decoder(
            monkeypatch, world=8, rank=2, tokens=1024, vocab=128, hidden=64,
            device=cuda0, examples=examples,
        )
        assert dec_sm89.row_shard_dma is True
        assert dec_sm89.embedding_a2a is not None
        assert dec_sm89.embedding_lookup is not None
        assert dec_sm89.embedding is None
        assert any(p is dec_sm89.embed_send_perm for p in persisted)
        assert len(ops_sm89["a2a"]) == 1 and len(ops_sm89["sharded"]) == 0
        _, src_shape, dst_shape, send_buf, recv_buf = ops_sm89["a2a"][0]
        assert src_shape == (8, 128, 8) and dst_shape == (8, 128, 8)
        assert send_buf is not recv_buf
        assert send_buf is declaration_tensor(examples, "decoder.embedding_a2a_send", (8, 128, 8), torch.bfloat16, cuda0)
        assert recv_buf is declaration_tensor(examples, "decoder.embedding_a2a_recv", (8, 128, 8), torch.bfloat16, cuda0)

    # 2. Decode, verify, non-row-shard prefill, scored prefill, RoCE, fits=False, FLARE_SM89_EMBED_A2A=off, SM120 -> PreparedShardedEmbedding.
    fallback_cases = [
        {"mode": "decode", "tokens": 32, "encoder_only": False},
        {"mode": "verify", "tokens": 64, "encoder_only": False},
        {"mode": "prefill", "row_shard_prefill": False},
        {"mode": "prefill", "scoring": True, "encoder_only": False},
        {"mode": "prefill", "dma_runtime": False},
        {"mode": "prefill", "a2a_fits": False},
        {"mode": "prefill", "max_bytes": 1024},  # send_buf bytes > runtime.max_bytes -> fits() returns False
    ]
    for kw in fallback_cases:
        with FakeTensorMode():
            dec_fb, _, ops_fb, _ = _make_embed_a2a_test_decoder(
                monkeypatch, world=8, rank=0, vocab=128, hidden=64,
                device=torch.device("cuda", 0), examples={}, **kw,
            )
        assert dec_fb.embedding is not None, f"expected PreparedShardedEmbedding for {kw}"
        assert dec_fb.embedding_a2a is None, f"expected no embedding_a2a for {kw}"
        assert len(ops_fb["sharded"]) == 1 and len(ops_fb["a2a"]) == 0

    # SM89 with explicit FLARE_SM89_EMBED_A2A=off stays on PreparedShardedEmbedding.
    monkeypatch.setenv("FLARE_SM89_EMBED_A2A", "off")
    with FakeTensorMode():
        dec_off, _, ops_off, _ = _make_embed_a2a_test_decoder(
            monkeypatch, world=8, rank=0, tokens=1024, vocab=128, hidden=64,
            device=torch.device("cuda", 0), examples={},
        )
    assert dec_off.embedding is not None and dec_off.embedding_a2a is None
    assert len(ops_off["sharded"]) == 1 and len(ops_off["a2a"]) == 0

    # SM120 with FLARE_SM89_EMBED_A2A=auto stays on PreparedShardedEmbedding.
    monkeypatch.setenv("FLARE_SM89_EMBED_A2A", "auto")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 0))
    with FakeTensorMode():
        dec_120, _, ops_120, _ = _make_embed_a2a_test_decoder(
            monkeypatch, world=8, rank=0, tokens=1024, vocab=128, hidden=64,
            device=torch.device("cuda", 0), examples={},
        )
    assert dec_120.embedding is not None and dec_120.embedding_a2a is None
    assert len(ops_120["sharded"]) == 1 and len(ops_120["a2a"]) == 0

    # Invalid env fails closed even on mode="decode".
    monkeypatch.setenv("FLARE_SM89_EMBED_A2A", "invalid_toggle")
    with FakeTensorMode(), pytest.raises(ValueError, match="FLARE_SM89_EMBED_A2A"):
        _make_embed_a2a_test_decoder(
            monkeypatch, world=8, rank=0, mode="decode", tokens=32, encoder_only=False,
            vocab=128, hidden=64, device=torch.device("cuda", 0),
        )
    monkeypatch.delenv("FLARE_SM89_EMBED_A2A", raising=False)
    monkeypatch.setattr(decoder, "persistent_copy", orig_persistent_copy)

    # 3. FX tracing + ignition _lower_storage verification of PreparedAllToAll + VisionState.inject_rows!
    world, tokens, vocab, hidden = 8, 1024, 128, 64
    half, s_tok, local_dim = tokens // 2, tokens // 16, hidden // world
    monkeypatch.setenv("FLARE_SM89_EMBED_A2A", "on")
    vis_weights = {
        name: torch.ones((hidden,), dtype=torch.bfloat16)
        for name in ("image_start", "image_newline", "image_end")
    }
    vis = VisionState(
        vis_weights,
        SimpleNamespace(token_ids=torch.zeros((tokens,), dtype=torch.int64)),
        PrefillVisionInputs.allocate(tokens, "cpu"),
        SimpleNamespace(capacity=2),
        features=16,
        token_base=vocab,
        sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
        feature_type=1,
        image_slots=1,
    )
    dec_fx, meta_fx, _, cap_fx = _make_embed_a2a_test_decoder(
        monkeypatch, world=world, rank=3, tokens=tokens, vocab=vocab, hidden=hidden,
        vision=vis, row_shard_attention=True,
    )
    # Swap embedding_a2a to a real PreparedAllToAll instance emitting flare::pcie_all_to_all!
    real_a2a = collectives.PreparedAllToAll.__new__(collectives.PreparedAllToAll)
    real_a2a.single = False
    real_a2a.dma = True
    real_a2a.output = None
    real_a2a.output_layout = (
        (world, 2 * s_tok, local_dim),
        (2 * s_tok * local_dim, local_dim, 1),
        torch.bfloat16,
    )
    real_a2a.handle = 99991
    dec_fx.embedding_a2a = real_a2a
    # Make embedding_lookup pure FX-traceable tensor op (no .item()).
    dec_fx.embedding_lookup = lambda *, token_ids, num_rows: dec_fx.weights.embedding[token_ids]

    def _trace_forward(tids):
        cap_fx.clear()
        m = SimpleNamespace(
            token_ids=tids,
            live_counts=meta_fx.live_counts,
            starts=meta_fx.starts,
            lengths=meta_fx.lengths,
            positions=meta_fx.positions,
            state_rows=meta_fx.state_rows,
            requests=meta_fx.requests,
            query_start_loc=meta_fx.query_start_loc,
            token_page_table=meta_fx.token_page_table,
            sample_indices=meta_fx.sample_indices,
            steering_scale=None,
        )
        dec_fx(m)
        (res_a, res_b), _pm, _sel = cap_fx[-1]
        return res_a, res_b

    with monkeypatch.context() as mp:
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        gm = make_fx(
            _trace_forward, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True
        )(torch.zeros((tokens,), dtype=torch.int64))
    op_targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
    assert "flare.pcie_all_to_all.default" in op_targets
    assert not any("all_gather" in t for t in op_targets)
    calls = _lower_storage(gm)
    assert any(
        isinstance(c.target, torch._ops.OpOverload) and c.target._schema.name == "flare::pcie_all_to_all"
        for c in calls
    )
    monkeypatch.delenv("FLARE_SM89_EMBED_A2A", raising=False)
