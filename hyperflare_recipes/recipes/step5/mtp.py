# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Three causal MTP predictors with accepted-prefix feedback and private proposal KV."""

from dataclasses import replace

import torch

from ignition.components.collectives import PreparedAllReduceRMSNorm
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.rms_norm import PreparedPairedRMSNorm, PreparedRMSNorm
from ignition.components.state import gather_rows, save_hidden
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import PreparedAttention
from .decoder import PreparedDecoderLayer, PreparedFeedForward, Scratch, prefer_split_collectives


class PreparedPredictor:
    def __init__(self, index, weights, scratch, metadata, pool, output, *, mode, runtime, embedding_runtime,
                 vocabulary_runtime, coordinator, session, workspace, name, proposal=None, logits=None, vision=None,
                 embedded=None, cache_only=False, joined=None):
        self.vision = vision
        self.cache_only = cache_only
        w, c = weights.draft[index], weights.config
        self.embedding = None if embedded is not None else PreparedShardedEmbedding(weights.embedding, metadata.token_ids,
            scratch.local_embedding, scratch.embedding, runtime=embedding_runtime, coordinator=coordinator,
            session=session, name=name + ".embedding").functional(session=session, dynamic_inputs=True)
        joined_example = torch.zeros((output.shape[0], 2 * c.hidden), dtype=torch.bfloat16, device=output.device) if joined is None else joined
        self.join = PreparedPairedRMSNorm(output, output, (w["enorm"], w["hnorm"]), joined_example,
            eps=c.text["rms_norm_eps"], session=session, name=name + ".norm_concat", zero_centered=True).functional()
        self.project = prepare_projection(joined_example, w["projection"], scratch.embedding,
                                          session=session, name=name + ".eh", workspace=workspace,
                                          activation_mode="a16").functional(session=session)
        layer = c.layers + index
        common = {"runtime": runtime, "coordinator": coordinator, "session": session, "workspace": workspace}
        fused = (
            False
            if prefer_split_collectives(scratch.partial.device, weights.shard.world_size)
            else PreparedAllReduceRMSNorm.fits(runtime, scratch.partial)
        )
        attention = PreparedAttention(layer, w["layer"], c, weights.shard, scratch.normalized, scratch.attention,
            metadata, pool, mode=mode, name=name + ".attention", first_position=index + 1, proposal=proposal,
            reduce_output=not fused, **common)
        # FP8 activation rounding compounds through the predictor feedback chain.
        mlp = PreparedFeedForward(layer, w["layer"], c, scratch, name=name + ".mlp", overlap=False,
                                 activation_mode="a16", **common)
        self.layer = PreparedDecoderLayer(w["layer"], attention, mlp, scratch, c.text["rms_norm_eps"],
                                         session=session, name=name + ".layer", runtime=runtime,
                                         coordinator=coordinator).functional(session=session)
        self.head = None
        if logits is not None:
            sampled = scratch.hidden[:logits.shape[0]]
            normalized = scratch.embedding[:logits.shape[0]]
            self.norm = PreparedRMSNorm(sampled, w["norm"], normalized, eps=c.text["rms_norm_eps"],
                session=session, name=name + ".norm", zero_centered=True).functional()
            local_logits = scratch.local_logits[:logits.shape[0]]
            self.head = PreparedVocabularyProjection(normalized, w["head"], local_logits, logits,
                runtime=vocabulary_runtime, coordinator=coordinator, session=session,
                name=name + ".head", activation_mode="a16", workspace=workspace).functional(session=session)

    def __call__(self, previous, metadata, *, embedded=None, proposal=None):
        if embedded is None:
            local = self.embedding.lookup(token_ids=metadata.token_ids)
            if self.vision is not None:
                self.vision.inject(metadata, local)
            embedded = self.embedding.gather(local)
        joined = self.join(embedded, previous)
        residual = self.project(joined).float()
        if self.cache_only:
            self.layer.attention(self.layer.input_norm(residual), metadata, cache_only=True, proposal=proposal)
            return None, None, None
        update, record = self.layer(residual, None, metadata, proposal=proposal)
        residual.add_(update)
        output = torch.where((metadata.positions >= 0)[:, None], residual, 0).to(torch.bfloat16)
        logits = None
        if self.head is not None:
            logits = self.head(self.norm(output[metadata.sample_indices]))
        return output, logits, record


class PreparedFeedback:
    """Teacher-force all predictors using each preceding level's shifted hidden states."""

    def __init__(self, weights, auxiliary, metadata, pool, *, scratch, runtime, embedding_runtime,
                 vocabulary_runtime, coordinator, session, name, workspace, vision=None, joined_pool=None,
                 flush_runtime=None):
        self.pool = pool
        self.hidden = weights.config.hidden
        self.flush = PreparedProposals(weights, pool, scratch, metadata.starts.numel(), 0,
            runtime=runtime if flush_runtime is None else flush_runtime,
            embedding_runtime=embedding_runtime, vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator, session=session, workspace=workspace, name=name + ".pending",
            joined_pool=joined_pool)
        m = Metadata.allocate(auxiliary.shape[0], metadata.starts.numel(), metadata.page_table.shape[1],
                              auxiliary.device, samples=auxiliary.shape[0])
        output = scratch.embedding
        joined = (joined_pool[:auxiliary.shape[0]] if joined_pool is not None
                  else torch.zeros((auxiliary.shape[0], 2 * weights.config.hidden), dtype=torch.bfloat16, device=auxiliary.device))
        self.histories = (pool.reserved_region("draft.target_hidden"),
                          *(pool.reserved_region(f"draft{i}.hidden") for i in range(len(weights.draft) - 1)))
        self.predictors = tuple(PreparedPredictor(i, weights, scratch, m, pool, output,
            mode="prefill" if metadata.starts.numel() == 1 and auxiliary.shape[0] > 1 else "decode",
            runtime=runtime, embedding_runtime=embedding_runtime, vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator, session=session, workspace=workspace, name=f"{name}.{i}", vision=vision,
            cache_only=i == len(weights.draft) - 1, joined=joined)
            for i in range(len(weights.draft)))

    def functional(self):
        self.flush.release_outputs()
        return self

    def __call__(self, auxiliary, counts, source):
        device = auxiliary.device
        tokens = auxiliary.shape[0]
        batch = source.starts.numel()
        active = counts > 0
        safe_states = torch.where(active, source.state_rows, 0)
        draft_state = self.flush.begin(safe_states)
        self.flush.finish(draft_state, source.starts, safe_states, active)
        indices = torch.arange(tokens, device=device)
        offset = indices - source.query_start_loc[source.requests]
        token_active = (source.positions >= 0) & (offset < counts[source.requests])
        last = (source.query_start_loc[:-1] + counts - 1).clamp(0, tokens - 1).long()
        saved = tuple(
            gather_rows(history, source.state_rows, torch.empty((batch, self.hidden), dtype=torch.bfloat16, device=device))
            for history in self.histories
        )
        previous = auxiliary
        for index, predictor in enumerate(self.predictors):
            positions = torch.where(token_active & (source.positions >= index + 1), source.positions, -1)
            m = replace(source, lengths=counts, positions=positions, sample_indices=indices)
            prev_in = torch.where((offset == 0)[:, None], saved[index][source.requests],
                                  previous[(indices - 1).clamp_min(0)])
            previous, _, _ = predictor(prev_in, m)
            valid = (counts > 0) & (source.starts + counts > index + 1)
            if index + 1 < len(self.histories):
                save_hidden(previous[last], self.histories[index + 1], source.state_rows, valid)
        save_hidden(auxiliary[last], self.histories[0], source.state_rows, counts > 0)


class PreparedProposals:
    """Combine accepted teacher forcing and proposals in one packed pass per predictor.

    Continuations retain the accepted target rows not yet consumed by the draft.
    Each pass commits only those rows; candidate KV remains private until target
    verification supplies the accepted target states for the following round.
    """

    def __init__(self, weights, pool, scratch, batch, depth, *, runtime, embedding_runtime,
                 vocabulary_runtime, coordinator, session, workspace, name, joined_pool=None):
        self.batch, self.depth, self.pool = batch, depth, pool
        c, device = weights.config, pool.backing.device
        self.hidden = c.hidden
        self.pending_width = len(weights.draft) + 1
        self.pitch = self.pending_width + depth
        self.logit_shape = (batch, c.vocabulary)
        self.logit_dtype = torch.bfloat16
        tokens = batch * self.pitch
        if scratch.embedding.shape[0] < tokens or scratch.logits.shape[0] < batch:
            scratch = Scratch.allocate(c, weights.shard, max(tokens, batch), max(tokens, batch), 0, device)
        else:
            scratch = scratch.rows(tokens, max(batch, 1))
        output, embedded = scratch.embedding, scratch.normalized
        logits = scratch.logits[:batch]
        last_tokens = torch.zeros(batch, dtype=torch.int64, device=device)
        local_embedding = scratch.local_embedding[:batch]
        last_embedding = scratch.embedding[:batch]
        self.embedding = PreparedShardedEmbedding(weights.embedding, last_tokens, local_embedding,
            last_embedding, runtime=embedding_runtime, coordinator=coordinator, session=session,
            name=name + ".embedding").functional(session=session, dynamic_inputs=True)
        self.histories = (pool.reserved_region("draft.target_hidden"),
                          *(pool.reserved_region(f"draft{i}.hidden") for i in range(len(weights.draft) - 1)))
        joined = (joined_pool[:tokens] if joined_pool is not None and joined_pool.shape[0] >= tokens
                  else torch.zeros((tokens, 2 * c.hidden), dtype=torch.bfloat16, device=device))
        self.predictors = []
        for i in range(len(weights.draft)):
            m = Metadata.allocate(tokens, batch, 1, device, samples=batch)
            predictor = PreparedPredictor(i, weights, scratch, m, pool, output, mode="verify",
                runtime=runtime, embedding_runtime=embedding_runtime, vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator, session=session, workspace=workspace, name=f"{name}.{i}",
                logits=logits if i < depth else None, embedded=embedded,
                cache_only=i == len(weights.draft) - 1 and i >= depth, joined=joined)
            self.predictors.append(predictor)

    def release_outputs(self):
        return self

    def begin(self, states):
        device, b, h = states.device, self.batch, self.hidden
        pending_count = gather_rows(self.pool.reserved_region("draft.pending_count"), states,
                                    torch.empty((b, 1), dtype=torch.int32, device=device))
        pending_tokens = gather_rows(self.pool.reserved_region("draft.pending_tokens"), states,
                                     torch.empty((b, self.pending_width), dtype=torch.int64, device=device))
        pending_hidden = gather_rows(self.pool.reserved_region("draft.pending_hidden"), states,
                                     torch.empty((b, self.pending_width, h), dtype=torch.bfloat16, device=device))
        pending_embedding = gather_rows(self.pool.reserved_region("draft.pending_embedding"), states,
                                        torch.empty((b, self.pending_width, h), dtype=torch.bfloat16, device=device))
        saved = tuple(
            gather_rows(history, states, torch.empty((b, h), dtype=torch.bfloat16, device=device))
            for history in self.histories
        )
        ids = torch.zeros((b, self.pitch), dtype=torch.int64, device=device)
        ids[:, :self.pending_width].copy_(pending_tokens)
        embedded = torch.zeros((b, self.pitch, h), dtype=torch.bfloat16, device=device)
        embedded[:, :self.pending_width].copy_(pending_embedding)
        return pending_count, pending_hidden, ids, embedded, saved, None

    def _pass(self, state, index, before, states, active, proposing):
        pending_count, pending_hidden, ids, embedded, saved, prev_output = state
        device, b, pitch, h = before.device, self.batch, self.pitch, self.hidden
        tokens = b * pitch
        rows = torch.arange(b, device=device)
        columns = torch.arange(pitch, device=device)
        predictor = self.predictors[index]
        count = torch.where(active, pending_count[:, 0], 0)
        starts = before - count
        lengths = count + torch.where(proposing, index + 1, 0)
        positions = starts[:, None] + columns
        valid = (columns[None] < lengths[:, None]) & (positions >= index + 1)
        m = Metadata(
            token_ids=ids.flatten(),
            sample_indices=(rows * pitch + (count + index).clamp_max(pitch - 1)).to(torch.int64),
            query_start_loc=torch.arange(b + 1, dtype=torch.int32, device=device) * pitch,
            state_rows=torch.where(active, states, 0).to(torch.int64),
            starts=starts.to(torch.int64),
            lengths=lengths.to(torch.int32),
            requests=rows[:, None].expand(-1, pitch).flatten().to(torch.int64),
            positions=torch.where(valid, positions, -1).flatten().to(torch.int64),
            page_table=torch.full((b, 1), -1, dtype=torch.int32, device=device),
            token_page_table=torch.full((tokens, 1), -1, dtype=torch.int32, device=device),
            live_counts=torch.full((2,), tokens, dtype=torch.int32, device=device),
            max_query_tokens=pitch,
        )
        preceding = pending_hidden if index == 0 else prev_output
        previous = torch.zeros((b, pitch, h), dtype=torch.bfloat16, device=device)
        previous[:, 0].copy_(saved[index])
        if index == 0:
            previous[:, 1:self.pending_width + 1].copy_(preceding[:, :pitch - 1])
        else:
            previous[:, 1:].copy_(preceding[:, :-1])
        output_flat, logits, record = predictor(previous.view(tokens, h), m, embedded=embedded.view(tokens, h))
        if not predictor.cache_only:
            predictor.layer.attention.commit(count, record, m)
        output = None if output_flat is None else output_flat.view(b, pitch, h)
        if index + 1 < len(self.histories):
            last = output[rows, (count - 1).clamp_min(0).long()]
            save_hidden(last, self.histories[index + 1], states, (count > 0) & (before > index + 1))
        if index == len(self.predictors) - 1:
            target = pending_hidden[rows, (count - 1).clamp_min(0).long()]
            save_hidden(target, self.histories[0], states, count > 0)
            save_hidden(torch.zeros_like(pending_count), self.pool.reserved_region("draft.pending_count"), states, active)
        return logits, (pending_count, pending_hidden, ids, embedded, saved, output)

    def step(self, state, index, tokens, before, states, active, proposing=None):
        pending_count, pending_hidden, ids, embedded, saved, prev_output = state
        proposing = active if proposing is None else proposing
        device = before.device
        rows = torch.arange(self.batch, device=device)
        column = (pending_count[:, 0] + index).long()
        last_tokens = torch.where(proposing, tokens, 0)
        last_embedded = self.embedding(token_ids=last_tokens)
        ids = ids.clone()
        embedded = embedded.clone()
        ids[rows, column] = last_tokens
        embedded[rows, column] = last_embedded
        return self._pass((pending_count, pending_hidden, ids, embedded, saved, prev_output),
                          index, before, states, active, proposing)

    def finish(self, state, before, states, active):
        for index in range(self.depth, len(self.predictors)):
            _, state = self._pass(state, index, before, states, active, torch.zeros_like(active))


class PreparedAcceptedContext:
    """Save accepted target rows for the next packed predictor passes."""

    def __init__(self, weights, metadata, pool):
        self.pool = pool
        self.width = len(weights.draft) + 1

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata):
        hidden, embedded = auxiliary
        m = metadata
        columns = torch.arange(self.width, device=m.token_ids.device)
        indices = (m.query_start_loc[:-1, None] + columns).clamp_max(hidden.shape[0] - 1).long()
        valid = columns[None] < counts[:, None]
        for name, source in (("tokens", m.token_ids), ("hidden", hidden), ("embedding", embedded)):
            values = source[indices]
            values = torch.where(valid if name == "tokens" else valid[..., None], values, 0).flatten(1)
            destination = self.pool.reserved_region("draft.pending_" + name)
            save_hidden(values, destination.view(destination.shape[0], -1), m.state_rows, counts > 0)
        save_hidden(counts[:, None], self.pool.reserved_region("draft.pending_count"), m.state_rows, counts > 0)
