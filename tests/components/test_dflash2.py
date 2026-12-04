# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 proposal scratch for attention widths distinct from model hidden widths."""

from dataclasses import replace
from types import SimpleNamespace
import copy

import pytest
import torch

from hyperflare_recipes.components.dflash2 import DraftScratch, _draft_templates
from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
from hyperflare_recipes.components.parallel import TensorParallelShard


@pytest.mark.parametrize('world', [1, 2, 4, 8])
def test_non_square_attention_scratch_and_proposal_views(world):
    config = SimpleNamespace(block_size=8,
        text=dict(hidden_size=5120, intermediate_size=12288, vocab_size=128),
        attention=DraftAttentionGeometry(32, 8, 128, 128, 128, 10000000., 2048))
    shard = TensorParallelShard(0, world)
    scratch = DraftScratch.allocate(config, shard, 32, 'meta')
    templates = _draft_templates(config, shard, scratch, 'meta')
    assert scratch.logit_shape == (32, 128)
    assert templates.embedding.shape == (32, 5120)
    assert templates.local_embedding.shape == (32, 5120 // world)
    assert templates.query.shape == templates.attended.shape == (32, 32 // world, 128)
    assert templates.key.shape == templates.value.shape == (32, 8 // world, 128)
    assert templates.qkv.shape == (32, 6144 // world)
    assert templates.partial.shape == templates.output.shape == (32, 5120)
    assert templates.window_key.shape == (68, 128, 8 // world, 128)
    assert templates.window_value.shape == (68, 128, 8 // world, 128)
    assert templates.local_logits.shape == (32, 128 if world == 1 else 64)
    assert templates.local_logits.dtype == torch.bfloat16
    view = scratch.rows(8, 8)
    view_templates = _draft_templates(config, shard, view, 'meta')
    assert view.logit_shape == (8, 128)
    assert view_templates.query.shape == (8, 32 // world, 128)
    assert view_templates.embedding.shape == (8, 5120)
    assert view_templates.window_key.shape == (17, 128, 8 // world, 128)
    assert view_templates.convolution["before"].shape == (8, 5120)
    assert scratch.scratch_tensors() == view.scratch_tensors() == ()
    with pytest.raises(ValueError, match='complete proposal blocks'):
        scratch.rows(7, 7)


@pytest.mark.parametrize("width", [8, 13, 16])
def test_effective_block_preserves_checkpoint_and_scratch_fields(width):
    config = SimpleNamespace(block_size=8,
        text=dict(hidden_size=5120, intermediate_size=17408, vocab_size=128),
        attention=DraftAttentionGeometry(32, 8, 128, 128, 128, 10000000., 2048))
    shard = TensorParallelShard(0, 1)
    scratch = DraftScratch.allocate(config, shard, width, "meta", block_size=width)
    view = scratch.rows(width, width)
    templates = _draft_templates(config, shard, view, "meta")
    assert config.block_size == 8
    assert view.block_size == width
    assert templates.query.shape == (width, 32, 128)
    assert templates.window_key.shape[0] == 17
    assert templates.mlp.intermediate.shape == (width, 17408)
    assert templates.local_logits.shape == (width, 128)
    assert templates.gathered_logits.dtype == torch.bfloat16
    assert view.scratch_tensors() == ()


@pytest.mark.parametrize("model", ["dense", "flash"])
@pytest.mark.parametrize("world", [1, 2, 4])
def test_checkpoint_geometry_drives_shared_context_storage(model, world):
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config, draft_context_specs
    from hyperflare_recipes.recipes.qwen38.draft_config import EXPECTED
    from hyperflare_recipes.recipes.qwen38_dense.draft_config import PROFILE

    profile = EXPECTED if model == "flash" else PROFILE
    text = dict(model_type="qwen3", architectures=["DFlash2DraftModel"], hidden_act="silu",
        dtype="bfloat16", attention_bias=False, attention_dropout=0., tie_word_embeddings=False,
        use_sliding_window=True, is_causal=False, rms_norm_eps=1e-6, sliding_window=2048,
        layer_types=["sliding_attention"] * 5) | copy.deepcopy(profile)
    hidden, layers = (2560, 48) if model == "flash" else (5120, 64)
    config = DFlash2Config.from_dict(text, target_hidden=hidden, target_vocabulary=248320,
        target_layers=layers, expected=profile)
    shard = TensorParallelShard(0, world)
    config.validate_shard(shard)
    regions = dict((name, (shape, dtype)) for name, shape, dtype in draft_context_specs(config, shard))
    assert set(regions) == {f"draft{i}.{part}" for i in range(5) for part in ("key", "value")}
    assert set(regions.values()) == {((2048, 8 // world, 128), torch.float8_e4m3fn)}
    scratch = DraftScratch.allocate(config, shard, 8, "meta")
    templates = _draft_templates(config, shard, scratch, "meta")
    assert scratch.hidden_size == hidden
    assert templates.embedding.shape == (8, hidden)
    assert templates.query.shape == (8, 32 // world, 128)
    assert templates.local_embedding.shape == (8, hidden // world)
    assert templates.qkv.shape == (8, 6144 // world)
    with pytest.raises(ValueError, match="does not match the target"):
        DFlash2Config.from_dict(text, target_hidden=hidden, target_vocabulary=248320,
            target_layers=layers + 1, expected=profile)


KEY, VALUE, WINDOW = 8, 4, 2048


def _context(compact):
    """A draft context whose projections are identities and whose writer records its inputs."""
    from hyperflare_recipes.components.dflash2 import PreparedContext

    written = []
    context = object.__new__(PreparedContext)
    context.compact, context.window = compact, WINDOW
    context.kv_heads, context.key_dim, context.value_dim = 1, KEY, VALUE
    context.project = context.gather = context.norm = context.project_kv = lambda value: value
    context.inverse = 1.0 / (10000 ** (torch.arange(0, KEY, 2, dtype=torch.float32) / KEY))
    context.layers = [(lambda value: value, lambda key, value, slots: written.append((key, value, slots)))]
    return context, written


def _chunk_metadata(chunk, three_axis):
    from hyperflare_recipes.components.paged_batch import Metadata

    metadata = Metadata.allocate(chunk, 1, 1, "cpu")
    metadata.set(torch.zeros(1, dtype=torch.int64), torch.full((1,), chunk, dtype=torch.int32),
        torch.ones(1, dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int32),
        torch.arange(chunk, dtype=torch.int64).reshape(1, chunk), torch.ones(1, dtype=torch.int32))
    if three_axis:
        positions = metadata.positions
        return replace(metadata, rotary_positions=torch.stack(
            (positions + 7, positions + 100, positions + 200), dim=1))
    return metadata


@pytest.mark.parametrize("chunk", [1024, 2560, 4096])
@pytest.mark.parametrize("metadata_type", ["paged", "plain", "three_axis"])
def test_context_rotates_and_places_retained_tokens(chunk, metadata_type):
    """Non-compact chunks write every token; compact chunks keep the trailing window.

    Each written row rotates at its own position: the token index for plain or
    paged metadata (even when a recipe-specific ``rope_positions`` attribute is
    present) and the temporal column when ``rotary_positions`` is supplied.
    """
    from hyperflare_recipes.components.dflash2 import _rotary

    compact = chunk > WINDOW
    rows = WINDOW if compact else chunk
    three_axis = metadata_type == "three_axis"
    metadata = _chunk_metadata(chunk, three_axis)
    if metadata_type == "plain":
        metadata = SimpleNamespace(positions=metadata.positions, starts=metadata.starts,
            requests=metadata.requests, state_rows=metadata.state_rows,
            query_start_loc=metadata.query_start_loc, rope_positions="recipe-specific")
    counts = torch.tensor([chunk], dtype=torch.int32)
    auxiliary = torch.randn((rows, KEY + VALUE), generator=torch.Generator().manual_seed(2)).bfloat16()
    context, written = _context(compact)
    context(auxiliary, counts, metadata)
    (key, value, slots), = written
    retained = torch.arange(chunk - rows, chunk)
    assert slots.tolist() == (WINDOW + retained.remainder(WINDOW)).tolist()
    source = auxiliary[:, :KEY].view(rows, 1, KEY)
    assert torch.equal(key, _rotary(source, retained + 7 if three_axis else retained, context.inverse))
    if compact:
        assert not torch.equal(key, _rotary(source, torch.arange(rows), context.inverse))
    assert torch.equal(value, auxiliary[:, KEY:].view(rows, 1, VALUE))


class _TensorWriter:
    def __init__(self, key, value, slots):
        self.key, self.value, self.slots = key, value, slots

    def __call__(self, key, value, slots):
        self.key.copy_(key)
        self.value.copy_(value)
        self.slots.copy_(slots)


class _ContextForward:
    def __init__(self, context, auxiliary, counts, metadata):
        self.context, self.auxiliary, self.counts, self.metadata = context, auxiliary, counts, metadata

    def __call__(self):
        self.context(self.auxiliary, self.counts, self.metadata)


def _execute_forward(forward):
    forward()


@pytest.mark.parametrize("chunk", [1024, 4096])
def test_context_aot_guards_match_across_tp_ranks(chunk):
    """AOT-compiled PreparedContext guards must not depend on TensorParallelShard.rank."""
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
    from hyperflare_recipes.components.dflash2 import PreparedContext

    compact = chunk > WINDOW
    rows = WINDOW if compact else chunk
    geometry = DraftAttentionGeometry(4, 2, KEY, VALUE, KEY, 10000., WINDOW)

    def build(rank):
        shard = TensorParallelShard(rank, 2)
        _, kv_heads = geometry.local(shard)
        out_key = torch.zeros((rows, kv_heads, KEY), dtype=torch.bfloat16)
        out_value = torch.zeros((rows, kv_heads, VALUE), dtype=torch.bfloat16)
        out_slots = torch.full((rows,), -1, dtype=torch.int64)
        context = object.__new__(PreparedContext)
        context.compact, context.window = compact, WINDOW
        context.kv_heads, context.key_dim, context.value_dim = kv_heads, KEY, VALUE
        context.weights = SimpleNamespace(shard=shard, config=SimpleNamespace(draft=SimpleNamespace(attention=geometry)))
        context.project = context.gather = context.norm = context.project_kv = lambda value: value
        context.inverse = 1.0 / (10000 ** (torch.arange(0, KEY, 2, dtype=torch.float32) / KEY))
        context.layers = [(lambda value: value, _TensorWriter(out_key, out_value, out_slots))]
        auxiliary = torch.randn((rows, kv_heads * (KEY + VALUE)),
                                generator=torch.Generator().manual_seed(11 + rank)).bfloat16()
        counts = torch.tensor([chunk], dtype=torch.int32)
        metadata = _chunk_metadata(chunk, three_axis=False)
        return _ContextForward(context, auxiliary, counts, metadata), (out_key, out_value, out_slots)

    rank0_forward, _ = build(0)
    rank1_forward, (out_key, out_value, out_slots) = build(1)
    compiled = torch.compile(
        _execute_forward,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((rank0_forward,), {}))
    assert compiled.guard_check(rank0_forward)
    assert compiled.guard_check(rank1_forward)

    rank1_forward()
    expected_key, expected_value, expected_slots = out_key.clone(), out_value.clone(), out_slots.clone()
    out_key.zero_()
    out_value.zero_()
    out_slots.fill_(-1)

    compiled(rank1_forward)
    assert torch.equal(out_key, expected_key)
    assert torch.equal(out_value, expected_value)
    assert torch.equal(out_slots, expected_slots)


class _FixedGather:
    def __init__(self, output):
        self.output = output

    def __call__(self, packet):
        return self.output


class _ShortlistForward:
    def __init__(self, draft, local_logits, out_u, out_i):
        self.draft, self.local_logits, self.out_u, self.out_i = draft, local_logits, out_u, out_i

    def __call__(self):
        u, i = self.draft._shortlist_from_local_logits(self.local_logits)
        self.out_u.copy_(u)
        self.out_i.copy_(i)


@pytest.mark.parametrize("vocab,local_vocab", [(256, 128), (250, 128)])
@pytest.mark.parametrize("softcap", [None, 20.0])
def test_distributed_shortlist_matches_full_topk_and_aot_guards_match_across_tp_ranks(vocab, local_vocab, softcap):
    """Distributed local top-k shortlist matches full-vocab top-k and shares AOT guards across TP ranks."""
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    batch, block, top_k, world = 2, 4, 16, 2
    tokens = batch * block
    gen = torch.Generator().manual_seed(173 + vocab)
    full_bf16 = torch.randn((tokens, vocab), generator=gen).bfloat16()
    padded = torch.zeros((tokens, local_vocab * world), dtype=torch.bfloat16)
    padded[:, :vocab] = full_bf16
    shards = padded.chunk(world, dim=-1)
    words_per_rank = ((top_k * 4 + 63) // 64) * 64 // 2

    def local_packet(rank):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = block, vocab
        draft.multiplier, draft.softcap = 0.5, softcap
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        captured = []
        draft.shortlist_gather = lambda pkt: (captured.append(pkt.clone()), torch.cat((pkt, pkt), dim=-1))[1]
        draft._shortlist_from_local_logits(shards[rank])
        return captured[0]

    packets = [local_packet(r) for r in range(world)]
    gathered_packet = torch.cat(packets, dim=-1)

    def build_forward(rank):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = block, vocab
        draft.multiplier, draft.softcap = 0.5, softcap
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        draft.shortlist_gather = _FixedGather(gathered_packet)
        out_u = torch.empty((batch, block, top_k), dtype=torch.float32)
        out_i = torch.empty((batch, block, top_k), dtype=torch.int64)
        return _ShortlistForward(draft, shards[rank].contiguous(), out_u, out_i), (out_u, out_i)

    f0, (u0, i0) = build_forward(0)
    f1, (u1, i1) = build_forward(1)
    compiled = torch.compile(
        _execute_forward,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((f0,), {}))
    assert compiled.guard_check(f0)
    assert compiled.guard_check(f1)
    compiled(f0)
    compiled(f1)
    assert torch.equal(u0, u1) and torch.equal(i0, i1)

    ref_scores = full_bf16.float() * 0.5
    if softcap is not None:
        ref_scores = (ref_scores / softcap).tanh() * softcap
    ref_u, _ = ref_scores.topk(top_k, dim=-1, sorted=True)
    got_u, order = u0.view(tokens, top_k).sort(dim=-1, descending=True)
    got_i = i0.view(tokens, top_k).gather(-1, order)
    assert torch.equal(got_u, ref_u)
    assert torch.equal(ref_scores.gather(-1, got_i), got_u)
    # Every selected token ID within a row must be distinct and in-bounds.
    for row in range(tokens):
        assert len(set(got_i[row].tolist())) == top_k
        assert int(got_i[row].min()) >= 0 and int(got_i[row].max()) < vocab


@pytest.mark.parametrize("multiplier,softcap,vocab,local_vocab", [
    (-0.5, None, 250, 128),
    (-0.5, 20.0, 250, 128),
    (0.0, None, 250, 128),
    (1.0, 5.0, 132, 128),
])
def test_distributed_shortlist_masks_padded_columns_for_nonmonotonic_and_softcap(
        multiplier, softcap, vocab, local_vocab):
    """Padded out-of-vocabulary columns never win top-k under negative/zero scaling or softcap."""
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    batch, block, top_k, world = 2, 4, 16, 2
    tokens = batch * block
    gen = torch.Generator().manual_seed(293 + vocab)
    # Shift logits negative so softcapped padded -inf (-softcap) would beat real logits if unmasked.
    full_bf16 = (torch.randn((tokens, vocab), generator=gen) - 20.0).bfloat16()
    padded = torch.full((tokens, local_vocab * world), 10.0, dtype=torch.bfloat16)
    padded[:, :vocab] = full_bf16
    shards = padded.chunk(world, dim=-1)
    words_per_rank = ((top_k * 4 + 63) // 64) * 64 // 2

    def make_draft(rank, gather):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = block, vocab
        draft.multiplier, draft.softcap = multiplier, softcap
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        draft.shortlist_gather = gather
        return draft

    packets = []
    for rank in range(world):
        captured = []
        draft = make_draft(rank, lambda pkt, c=captured: (c.append(pkt.clone()), torch.cat((pkt, pkt), dim=-1))[1])
        draft._shortlist_from_local_logits(shards[rank])
        packets.append(captured[0])
    gathered_packet = torch.cat(packets, dim=-1)
    got_u, got_i = make_draft(0, _FixedGather(gathered_packet))._shortlist_from_local_logits(shards[0])

    ref_scores = full_bf16.float() * multiplier
    if softcap is not None:
        ref_scores = (ref_scores / softcap).tanh() * softcap
    ref_u, _ = ref_scores.topk(top_k, dim=-1, sorted=True)
    sorted_u, order = got_u.view(tokens, top_k).sort(dim=-1, descending=True)
    sorted_i = got_i.view(tokens, top_k).gather(-1, order)
    assert torch.equal(sorted_u, ref_u)
    for row in range(tokens):
        assert int(sorted_i[row].min()) >= 0 and int(sorted_i[row].max()) < vocab
        assert len(set(sorted_i[row].tolist())) == top_k
    assert torch.equal(ref_scores.gather(-1, sorted_i), sorted_u)


@pytest.mark.parametrize("selector", [
    None,
    SimpleNamespace(top_k=65, score_shortlist=lambda *args: None),
    SimpleNamespace(top_k=16),
])
def test_parallel_draft_rejects_shortlist_output_without_direct_shortlist(selector):
    """shortlist_only draft output fails during preparation when direct shortlist scoring is unavailable."""
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from ignition.components.sampling import DeviceRequestState

    device = torch.device("cpu")
    state = DeviceRequestState.allocate(device, vocab_size=128, capacity=2)
    round_op = object.__new__(PreparedParallelDraftRound)
    round_op.operations = None
    round_op.vocabulary_parallel = False
    round_op.proposal_only = True
    round_op.generate_proposals = True
    round_op.batch, round_op.width = 1, 2
    round_op.name = "test"
    round_op.draft = SimpleNamespace(shortlist_output=True)
    round_op.selector = selector
    round_op.shortlisted_selector = selector
    round_op.markov = None
    round_op.draft_inputs = torch.zeros((1, 2), dtype=torch.int64, device=device)
    round_op.drafts = torch.zeros((1, 1), dtype=torch.int64, device=device)
    round_op.logits = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
    round_op.seed = torch.zeros(1, dtype=torch.int64, device=device)
    round_op.offset = torch.zeros(1, dtype=torch.int64, device=device)
    round_op.sampled = torch.zeros(1, dtype=torch.int64, device=device)
    round_op.owner = SimpleNamespace(
        requests=state,
        weights=SimpleNamespace(draft=SimpleNamespace()),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(2, dtype=torch.int32, device=device),
            row_generations=torch.zeros(2, dtype=torch.int64, device=device),
            live_rows=torch.zeros(1, dtype=torch.int32, device=device),
            query_lengths=torch.ones(2, dtype=torch.int32, device=device),
        ),
    )
    with pytest.raises(ValueError, match="direct shortlist proposal scoring"):
        round_op.prepare()


def test_score_shortlist_clamps_padded_out_of_bounds_ids():
    """Padded out-of-vocabulary shortlist IDs do not index past successor weights and score as -inf."""
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    batch, block, top_k, vocab, local_vocab, world, rank_dim = 2, 2, 16, 100, 64, 2, 8
    tokens = batch * block
    gen = torch.Generator().manual_seed(411)
    # Row 0 has only 4 finite real logits and row 1 is entirely -inf, so padded columns (id >= vocab)
    # tie at -inf and enter the merged top-k shortlist.
    padded = torch.full((tokens, local_vocab * world), -torch.inf, dtype=torch.bfloat16)
    padded[0, :4] = torch.tensor([1.5, -0.5, 2.0, 0.25], dtype=torch.bfloat16)
    padded[2, :2] = torch.tensor([0.75, -1.25], dtype=torch.bfloat16)
    shards = padded.chunk(world, dim=-1)
    words_per_rank = ((top_k * 4 + 63) // 64) * 64 // 2

    def make_draft(rank, gather):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = block, vocab
        draft.multiplier, draft.softcap = 1.0, None
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        draft.shortlist_gather = gather
        return draft

    packets = []
    for rank in range(world):
        captured = []
        draft = make_draft(rank, lambda pkt, c=captured: (c.append(pkt.clone()), torch.cat((pkt, pkt), dim=-1))[1])
        draft._shortlist_from_local_logits(shards[rank])
        packets.append(captured[0])
    unary, ids = make_draft(0, _FixedGather(torch.cat(packets, dim=-1)))._shortlist_from_local_logits(shards[0])
    assert bool((ids >= vocab).any())

    selector = object.__new__(PreparedCandidateSelector)
    selector.top_k = top_k
    selector.weights = {
        "predecessor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
        "successor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
    }
    features = torch.randn((batch, block, rank_dim), generator=gen, dtype=torch.bfloat16)
    predecessor = torch.tensor([3, 7], dtype=torch.int64)
    # Include an explicit negative ID as well as padded IDs >= vocab.
    ids_with_neg = ids.clone()
    ids_with_neg[1, 1, 0] = -1
    got = selector.score_shortlist(predecessor, 1, features, unary, ids_with_neg)

    row_ids = ids_with_neg[:, 1]
    in_bounds = (row_ids >= 0) & (row_ids < vocab)
    assert bool((~in_bounds).any())
    assert torch.all(got[~in_bounds] == -torch.inf)
    coded = selector.weights["predecessor"][predecessor] * features[:, 1]
    for b_idx in range(batch):
        for k_idx in range(top_k):
            if in_bounds[b_idx, k_idx]:
                tok = int(row_ids[b_idx, k_idx])
                expected = unary[b_idx, 1, k_idx] + torch.dot(
                    selector.weights["successor"][tok], coded[b_idx]
                ).float()
                assert torch.equal(got[b_idx, k_idx], expected)


def test_parallel_draft_prepare_binds_2d_shortlist_scores_example(monkeypatch):
    """Direct shortlist preparation binds a contiguous 2D score example matching score_shortlist output."""
    from hyperflare_recipes.components import draft_sampling, parallel_draft
    from ignition.components.sampling import DeviceRequestState

    device = torch.device("cpu")
    batch, width, block, top_k, vocab = 2, 3, 8, 12, 128
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=2)
    bound = []

    class FakeProposal:
        def __init__(self, *args, **kwargs):
            pass

        def bind_shortlist_scores(self, scores, ids):
            bound.append((tuple(scores.shape), tuple(scores.stride()), tuple(ids.shape), tuple(ids.stride())))

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(parallel_draft, "PreparedDraftDistribution", FakeProposal)
    monkeypatch.setattr(parallel_draft, "prepare_sampling_broadcasts", lambda *args, **kwargs: None)

    round_op = object.__new__(parallel_draft.PreparedParallelDraftRound)
    round_op.operations = None
    round_op.vocabulary_parallel = False
    round_op.proposal_only = True
    round_op.generate_proposals = True
    round_op.batch, round_op.width = batch, width
    round_op.name = "test"
    round_op.draft = SimpleNamespace(shortlist_output=True)
    selector = SimpleNamespace(top_k=top_k, score_shortlist=lambda *args: None)
    round_op.selector = round_op.shortlisted_selector = selector
    round_op.markov = None
    round_op.context = None
    round_op.full_proposal = None
    round_op.proposal_block = None
    round_op.validator = SimpleNamespace(functional=lambda: None)
    round_op.validation = SimpleNamespace(functional=lambda **kwargs: None)
    round_op.draft.release_outputs = lambda: None
    round_op.draft_inputs = torch.zeros((batch, block), dtype=torch.int64, device=device)
    round_op.drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
    round_op.logits = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
    round_op.seed = torch.zeros(batch, dtype=torch.int64, device=device)
    round_op.offset = torch.zeros(batch, dtype=torch.int64, device=device)
    round_op.sampled = torch.zeros(batch, dtype=torch.int64, device=device)
    round_op.owner = SimpleNamespace(
        requests=state,
        session=None,
        logit_offset=1,
        collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
        weights=SimpleNamespace(draft=SimpleNamespace()),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(batch, dtype=torch.int32, device=device),
            row_generations=torch.zeros(batch, dtype=torch.int64, device=device),
            live_rows=torch.zeros(1, dtype=torch.int32, device=device),
            query_lengths=torch.full((batch,), width, dtype=torch.int32, device=device),
        ),
    )
    round_op.prepare()
    assert len(bound) == width - 1
    for score_shape, score_stride, id_shape, id_stride in bound:
        assert score_shape == (batch, top_k)
        assert score_stride == (top_k, 1)
        assert id_shape == (batch, top_k)
        assert id_stride == (block * top_k, 1)
    kernel = draft_sampling._draft_shortlist_score_candidates
    assert {"candidate_stride", "score_stride", "id_stride"}.issubset(set(kernel.do_not_specialize))


def _valid_dflash2_dict():
    from hyperflare_recipes.recipes.qwen38.draft_config import EXPECTED

    return dict(
        model_type="qwen3", architectures=["DFlash2DraftModel"], hidden_act="silu",
        dtype="bfloat16", attention_bias=False, attention_dropout=0., tie_word_embeddings=False,
        use_sliding_window=True, is_causal=False, layer_types=["sliding_attention"] * 5,
    ) | copy.deepcopy(EXPECTED)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.__setitem__("dflash_config", None), "dflash_config mapping"),
    (lambda d: d.__setitem__("max_position_embeddings", 0), "max_position_embeddings"),
    (lambda d: d.__setitem__("max_position_embeddings", True), "max_position_embeddings"),
    (lambda d: d.__setitem__("sliding_window", 4), "block_size must not exceed sliding_window"),
    (lambda d: d["dflash_config"].__setitem__("conv_kernel_size", 9), "conv_kernel_size must not exceed block_size"),
    (lambda d: d["dflash_config"].__setitem__("conv_kernel_size", 0), "positive conv_kernel_size"),
    (lambda d: d["dflash_config"].__setitem__("conv_group_size", 3), "conv_group_size must divide hidden_size"),
    (lambda d: d["dflash_config"].__setitem__("selector_rank", 0), "positive selector_rank"),
    (lambda d: d["dflash_config"].__setitem__("selector_top_k", 0), "positive selector_top_k"),
    (lambda d: d["dflash_config"].__setitem__("mask_token_id", True), "mask token"),
    (lambda d: d.__setitem__("output_multiplier", True), "output transform"),
    (lambda d: d.__setitem__("input_embedding_scale", 2.0), "input embedding scale"),
    (lambda d: d["dflash_config"].__setitem__("input_embedding_scale", 0.5), "input embedding scale"),
    (lambda d: d.__setitem__("input_embedding_scale", True), "input embedding scale"),
])
def test_dflash2_config_enforces_window_conv_context_and_scale_contracts(mutate, match):
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    raw = _valid_dflash2_dict()
    mutate(raw)
    with pytest.raises(ValueError, match=match):
        DFlash2Config.from_dict(raw, target_hidden=2560, target_vocabulary=248320,
                                target_layers=48, expected={})


def test_dflash2_config_exposes_conv_and_validates_context():
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    raw = _valid_dflash2_dict()
    config = DFlash2Config.from_dict(raw, target_hidden=2560, target_vocabulary=248320,
                                     target_layers=48, expected={})
    assert (config.conv_kernel_size, config.conv_group_size) == (2, 16)
    assert config.max_position_embeddings == 262144
    config.validate_context(262144)
    with pytest.raises(ValueError, match="max_position_embeddings 262,144"):
        config.validate_context(262145)


def test_draft_convolution_geometry_follows_config():
    from hyperflare_recipes.components.dflash2 import PooledDraftScratch
    from hyperflare_recipes.components.grouped_convolution import PreparedGroupedConvolution
    from ignition.preparation.scratch import GraphBufferPool, GraphBuffers

    config = SimpleNamespace(
        block_size=8,
        text=dict(
            hidden_size=256, intermediate_size=512, vocab_size=128,
            dflash_config=dict(conv_kernel_size=3, conv_group_size=32),
        ),
        attention=DraftAttentionGeometry(4, 2, 64, 64, 64, 10000., 64),
    )
    shard = TensorParallelShard(0, 1)
    scratch = DraftScratch.allocate(config, shard, 8, "cpu")
    templates = _draft_templates(config, shard, scratch, "cpu")
    expected_channels = 2 * 3 * 256 // 32
    assert templates.convolution["coefficients"].shape == (8, expected_channels)

    pool = GraphBuffers(GraphBufferPool("cpu"))
    pooled = PooledDraftScratch.allocate(config, shard, 8, "cpu", buffers=pool)
    assert pooled.convolution["coefficients"].shape == (8, expected_channels)

    source = torch.zeros((8, 256), dtype=torch.bfloat16)
    weights = {
        "base": torch.zeros((2, 3, 256), dtype=torch.bfloat16),
        "projection": torch.zeros((expected_channels, 256), dtype=torch.bfloat16),
    }
    bad_buffers = {
        "coefficients": torch.zeros((8, expected_channels - 1), dtype=torch.bfloat16),
        "before": torch.zeros((8, 256), dtype=torch.bfloat16),
        "after": torch.zeros((8, 256), dtype=torch.bfloat16),
    }
    with pytest.raises(ValueError, match="dynamic convolution buffer coefficients"):
        PreparedGroupedConvolution(source, weights, block_size=8, group_size=32,
                                   session=None, name="conv", buffers=bad_buffers)
    for key, shape in (
        ("coefficients", (8, expected_channels, 1)),
        ("before", (4, 256)),
        ("after", (8, 128)),
    ):
        buffers = {
            "coefficients": torch.zeros((8, expected_channels), dtype=torch.bfloat16),
            "before": torch.zeros((8, 256), dtype=torch.bfloat16),
            "after": torch.zeros((8, 256), dtype=torch.bfloat16),
        }
        buffers[key] = torch.zeros(shape, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match=f"dynamic convolution buffer {key}"):
            PreparedGroupedConvolution(source, weights, block_size=8, group_size=32,
                                       session=None, name="conv", buffers=buffers)

    # Distributed convolution checks divisibility and local_coefficients shape.
    valid_buffers = {
        "coefficients": torch.zeros((8, expected_channels), dtype=torch.bfloat16),
        "before": torch.zeros((8, 256), dtype=torch.bfloat16),
        "after": torch.zeros((8, 256), dtype=torch.bfloat16),
    }
    with pytest.raises(ValueError, match="divisible by tensor-parallel world size"):
        PreparedGroupedConvolution(source, weights, block_size=8, group_size=32,
                                   session=None, name="conv", buffers=dict(valid_buffers),
                                   runtime=SimpleNamespace(world_size=5))
    bad_local = dict(valid_buffers, local_coefficients=torch.zeros((8, expected_channels // 2 - 1), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="dynamic convolution buffer local_coefficients"):
        PreparedGroupedConvolution(source, weights, block_size=8, group_size=32,
                                   session=None, name="conv", buffers=bad_local,
                                   runtime=SimpleNamespace(world_size=2))


def test_dflash2_preparation_rejects_block_exceeding_sliding_window():
    from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
    from ignition.components.sampling import DeviceRequestState

    draft = SimpleNamespace(
        block_size=8,
        text=dict(hidden_size=64, intermediate_size=128, vocab_size=128,
                  dflash_config=dict(conv_kernel_size=2, conv_group_size=16)),
        attention=DraftAttentionGeometry(2, 1, 32, 32, 32, 10000., 4),
    )
    weights = SimpleNamespace(config=SimpleNamespace(draft=draft), shard=TensorParallelShard(0, 1))
    pool = SimpleNamespace(backing=torch.zeros((2, 16), dtype=torch.uint8))
    requests = DeviceRequestState.allocate("cpu", vocab_size=128, capacity=2)
    with pytest.raises(ValueError, match="exceed the draft sliding window"):
        DFlash2Preparation(weights, pool, requests, None, None, decoder=None, embedding=None, head=None,
                           page_tokens=64, completion=None, frame=None, sequence=None, session=None,
                           workspace=None, verification_width=4, block_size=8)

    wide_conv = SimpleNamespace(
        block_size=4,
        text=dict(hidden_size=64, intermediate_size=128, vocab_size=128,
                  dflash_config=dict(conv_kernel_size=3, conv_group_size=16)),
        attention=DraftAttentionGeometry(2, 1, 32, 32, 32, 10000., 64),
    )
    wide_weights = SimpleNamespace(config=SimpleNamespace(draft=wide_conv), shard=TensorParallelShard(0, 1))
    with pytest.raises(ValueError, match="cover the draft convolution kernel size"):
        DFlash2Preparation(wide_weights, pool, requests, None, None, decoder=None, embedding=None, head=None,
                           page_tokens=64, completion=None, frame=None, sequence=None, session=None,
                           workspace=None, verification_width=2, block_size=2)
    # Verification-only width=1 builds no draft module and permits block_size=1.
    width_one = DFlash2Preparation(wide_weights, pool, requests, None, None, decoder=None, embedding=None, head=None,
                                   page_tokens=64, completion=None, frame=None, sequence=None, session=None,
                                   workspace=None, verification_width=1, block_size=1)
    assert width_one.block_size == 1


@pytest.mark.parametrize("chunk,count", [(1024, 1024), (2560, 2560), (2560, 512), (2560, 0)])
def test_pooled_context_uses_rotary_positions_and_asymmetric_kv_dims(chunk, count):
    from hyperflare_recipes.components.dflash2 import PooledPreparedContext, _rotary

    compact = chunk > WINDOW
    rows = WINDOW if compact else chunk
    num_layers = 2
    written = []
    context = object.__new__(PooledPreparedContext)
    context.window = WINDOW
    context.metadata = _chunk_metadata(chunk, three_axis=True)
    context.compact_offsets = torch.arange(rows) if compact else None
    context.compact_positions = torch.full((rows,), -1, dtype=torch.int64) if compact else None
    context.slots = torch.full((rows,), -1, dtype=torch.int64)
    context.projected = torch.zeros((rows, num_layers * (KEY + VALUE)), dtype=torch.bfloat16)
    context.kv = torch.zeros((rows, num_layers * (KEY + VALUE)), dtype=torch.bfloat16)
    context.key = torch.zeros((rows, 1, KEY), dtype=torch.bfloat16)
    context.value = torch.zeros((rows, 1, VALUE), dtype=torch.bfloat16)
    context.inverse = 1.0 / (10000 ** (torch.arange(0, KEY, 2, dtype=torch.float32) / KEY))
    context.project = context.gather = context.norm = lambda x: x
    context.project_kv = lambda x: context.kv.copy_(x)
    context.layers = [
        (lambda x: x, lambda idx=idx: written.append((idx, context.key.clone(), context.value.clone(), context.slots.clone())))
        for idx in range(num_layers)
    ]

    auxiliary = torch.randn((rows, num_layers * (KEY + VALUE)), generator=torch.Generator().manual_seed(5)).bfloat16()
    context(auxiliary, torch.tensor([count], dtype=torch.int32))
    assert len(written) == num_layers
    kept = min(count, rows)
    retained = torch.arange(count - kept, count)
    expected_slots = (
        [WINDOW + int(pos % WINDOW) for pos in retained] + [-1] * (rows - kept)
        if compact else
        [WINDOW + int(pos % WINDOW) if i < count else -1 for i, pos in enumerate(torch.arange(rows))]
    )
    chunks = auxiliary.view(rows, num_layers, KEY + VALUE)
    for idx, key, value, slots in written:
        assert slots.tolist() == expected_slots
        if kept > 0:
            assert torch.equal(key[:kept], _rotary(chunks[:kept, idx, :KEY].view(kept, 1, KEY), retained + 7, context.inverse))
        assert torch.equal(value, chunks[:, idx, KEY:].view(rows, 1, VALUE))


def test_pooled_draft_attention_uses_rotary_positions():
    from hyperflare_recipes.components.dflash2 import PooledDraftAttention, _rotary

    tokens = 4
    metadata = _chunk_metadata(tokens, three_axis=True)
    attention = object.__new__(PooledDraftAttention)
    attention.window = WINDOW
    attention.metadata = metadata
    attention.inverse = 1.0 / (10000 ** (torch.arange(0, KEY, 2, dtype=torch.float32) / KEY))
    attention.scratch = SimpleNamespace(
        query=torch.zeros((tokens, 1, KEY), dtype=torch.bfloat16),
        key=torch.zeros((tokens, 1, KEY), dtype=torch.bfloat16),
        value=torch.zeros((tokens, 1, VALUE), dtype=torch.bfloat16),
        attended=torch.zeros((tokens, 1, VALUE), dtype=torch.bfloat16),
    )
    qkv = torch.randn((tokens, KEY + KEY + VALUE), generator=torch.Generator().manual_seed(9)).bfloat16()
    attention.qkv = lambda source: qkv
    attention.q_norm = attention.k_norm = lambda x: x
    attention.staging = lambda: None
    attention.lengths = torch.zeros(1, dtype=torch.int32)
    attention.attention = lambda: None
    attention.output = attention.reduce = lambda x: x

    attention(torch.zeros((tokens, 4), dtype=torch.bfloat16))
    expected_pos = metadata.rotary_positions[:, 0]
    assert torch.equal(attention.scratch.query, _rotary(qkv[:, :KEY].view(tokens, 1, KEY), expected_pos, attention.inverse))
    assert torch.equal(attention.scratch.key, _rotary(qkv[:, KEY:2 * KEY].view(tokens, 1, KEY), expected_pos, attention.inverse))
    assert not torch.equal(attention.scratch.query, _rotary(qkv[:, :KEY].view(tokens, 1, KEY), metadata.positions, attention.inverse))


def test_candidate_selector_clamps_out_of_bounds_predecessor():
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector

    batch, block, top_k, vocab, rank_dim = 3, 2, 4, 16, 8
    gen = torch.Generator().manual_seed(73)
    selector = object.__new__(PreparedCandidateSelector)
    selector.top_k = top_k
    selector.weights = {
        "predecessor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
        "successor": torch.randn((vocab, rank_dim), generator=gen, dtype=torch.bfloat16),
    }
    features = torch.randn((batch, block, rank_dim), generator=gen, dtype=torch.bfloat16)
    selector.projected = features
    unary = torch.randn((batch, block, top_k), generator=gen, dtype=torch.float32)
    ids = torch.tensor([[[0, 1, 2, 3], [4, 5, 6, 7]]] * batch, dtype=torch.int64)
    predecessor = torch.tensor([-1, 5, vocab], dtype=torch.int64)

    scored = selector.score_shortlist(predecessor, 1, features, unary, ids)
    assert torch.all(scored[0] == -torch.inf)
    assert torch.all(scored[2] == -torch.inf)
    coded = selector.weights["predecessor"][5] * features[1, 1]
    expected_mid = unary[1, 1] + torch.matmul(selector.weights["successor"][ids[1, 1]], coded).float()
    assert torch.equal(scored[1], expected_mid)

    logits = torch.zeros((batch, vocab), dtype=torch.float32)
    selector._correct(logits, predecessor, 1, unary[:, 1], ids[:, 1])
    assert torch.all(logits[0] == -torch.inf)
    assert torch.all(logits[2] == -torch.inf)
    assert torch.equal(logits[1, ids[1, 1]], expected_mid)

    functional = selector._functional_correct(
        torch.zeros((batch, vocab), dtype=torch.float32), predecessor, 1, features[:, 1], unary[:, 1], ids[:, 1]
    )
    assert torch.equal(functional, logits)

    # Valid boundary tokens (0 and vocab - 1) must not be clobbered by colliding out-of-range IDs.
    mixed_ids = torch.tensor([
        [0, -1, vocab - 1, vocab],       # valid 0 followed by -1, valid vocab-1 followed by vocab
        [-1, 5, vocab, 7],               # no valid token 0; invalid entries must leave column 0 at -inf
        [vocab, 0, -2, 3],               # invalid before valid 0, then another invalid
    ], dtype=torch.int64)
    valid_pred = torch.tensor([2, 4, 6], dtype=torch.int64)
    mixed_unary = torch.tensor([
        [1.25, 9.0, -0.75, 8.0],
        [7.0, 2.5, 6.0, -1.5],
        [5.0, 0.5, 4.0, 1.0],
    ], dtype=torch.float32)
    mixed_logits = torch.zeros((batch, vocab), dtype=torch.float32)
    selector._correct(mixed_logits, valid_pred, 1, mixed_unary, mixed_ids)
    mixed_func = selector._functional_correct(
        torch.zeros((batch, vocab), dtype=torch.float32), valid_pred, 1, features[:, 1], mixed_unary, mixed_ids
    )
    assert torch.equal(mixed_logits, mixed_func)
    for row in range(batch):
        row_coded = selector.weights["predecessor"][valid_pred[row]] * features[row, 1]
        expected_row = torch.full((vocab,), -torch.inf, dtype=torch.float32)
        for col in range(top_k):
            tok = int(mixed_ids[row, col])
            if 0 <= tok < vocab:
                expected_row[tok] = mixed_unary[row, col] + torch.dot(
                    selector.weights["successor"][tok], row_coded
                ).float()
        assert torch.equal(mixed_logits[row], expected_row)
