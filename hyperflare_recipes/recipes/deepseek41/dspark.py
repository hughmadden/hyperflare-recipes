# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block drafts conditioned on accepted target states, with sequential Markov logits."""

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.sm89 import is_sm89
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tuning import register_finalizer

from .attention import AttentionIndices, Rotary, normalize
from .decoder import PreparedLayer, _link_fused_mhc_layers


class PreparedDraft:
    logit_slice = None
    logit_pre_sliced = False
    draft_block = None

    def __init__(self, weights, scratch, metadata, pool, *, runtime, vocabulary_runtime,
                 coordinator, session, name, workspace, mla_compute_mode="auto", vocabulary_parallel=False,
                 examples=None, logit_slice: tuple[int, int] | None = None, backbone=None,
                 draft_block: int | None = None, embedding_runtime=None):
        if scratch.local_logits.dtype != torch.bfloat16 or scratch.logits.dtype != torch.bfloat16:
            raise ValueError("DSpark proposal vocabulary logits require BF16 storage")
        rows = metadata.starts.numel()
        if draft_block is not None:
            if type(draft_block) is not int or draft_block < 1:
                raise ValueError(f"draft_block must be a positive integer, got {draft_block!r}")
            if (rows <= 0 or metadata.positions.numel() != rows * draft_block
                    or metadata.max_query_tokens != draft_block):
                raise ValueError(
                    f"draft_block {draft_block} must match metadata ({rows} rows, "
                    f"{metadata.positions.numel()} positions, max_query_tokens={metadata.max_query_tokens})"
                )
        self.draft_block = metadata.positions.numel() // rows if rows > 0 and metadata.positions.numel() % rows == 0 else None
        self.weights, self.scratch, self.metadata = weights, scratch, metadata
        self.head_hidden_shape = tuple(scratch.hidden.shape)
        if backbone is not None:
            if (not isinstance(backbone, PreparedDraft)
                    or getattr(backbone, "head_hidden_shape", None) != self.head_hidden_shape
                    or getattr(backbone, "weights", None) is not weights):
                raise ValueError("draft backbone geometry must match caller scratch and weights")
            self.embedding = backbone.embedding
            self.window_metadata = backbone.window_metadata
            self.layers = backbone.layers
        else:
            if weights.embedding.shape[1] != scratch.embedding.shape[1]:
                if embedding_runtime is None:
                    raise ValueError("sharded token embedding requires an embedding collective runtime")
                local_shape = (scratch.embedding.shape[0], weights.embedding.shape[1])
                local_embedding = (
                    torch.zeros(local_shape, dtype=scratch.embedding.dtype, device=scratch.embedding.device)
                    if examples is None
                    else declaration_tensor(examples, "draft.local_embedding", local_shape,
                                            scratch.embedding.dtype, scratch.embedding.device)
                )
                self.embedding = PreparedShardedEmbedding(weights.embedding, metadata.token_ids, local_embedding,
                    scratch.embedding, runtime=embedding_runtime, coordinator=coordinator, session=session,
                    name=name + ".embedding", num_rows=metadata.live_counts[:1]).functional(session=session, dynamic_inputs=True)
            else:
                self.embedding = PreparedEmbedding(weights.embedding, metadata.token_ids, scratch.embedding,
                    num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding").functional(session=session, dynamic_inputs=True)
            rotary = Rotary(weights.config, scratch.embedding.device)
            page_size = 128 + metadata.max_query_tokens
            self.window_metadata = AttentionIndices(metadata, mode="draft",
                tokens=metadata.positions.numel(), page_size=page_size, width=page_size)
            self.layers = tuple(PreparedLayer(i, layer, None, scratch, metadata, pool, rotary,
                shard=weights.shard, mode="draft", runtime=runtime, coordinator=coordinator,
                session=session, name=f"{name}.layer{i}", workspace=workspace, carry=i > 0,
                defer_post=i + 1 < len(weights.draft.layers), mla_compute_mode=mla_compute_mode,
                window_metadata=self.window_metadata, examples=examples)
                for i, layer in enumerate(weights.draft.layers))
            _link_fused_mhc_layers(self.layers)
        if logit_slice is not None:
            rows = metadata.starts.numel()
            if rows <= 0 or metadata.positions.numel() % rows != 0:
                raise ValueError("draft logit_slice requires metadata positions divisible by batch rows")
            block = metadata.positions.numel() // rows
            if (not isinstance(logit_slice, tuple) or len(logit_slice) != 2
                    or type(logit_slice[0]) is not int or type(logit_slice[1]) is not int):
                raise ValueError("draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not (0 <= start < stop <= block):
                raise ValueError(f"draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {block}")
            active_per_row = stop - start
            head_rows = rows * active_per_row
            self.logit_slice = (start, stop)
            self.logit_pre_sliced = True
            head_scratch_in = scratch.hidden[:head_rows]
            head_local_out = scratch.local_logits[:head_rows]
            head_out = scratch.logits[:head_rows]
        else:
            self.logit_slice = None
            self.logit_pre_sliced = False
            head_scratch_in = scratch.hidden
            head_local_out = scratch.local_logits
            head_out = scratch.logits
        self.head_hidden = torch.zeros_like(scratch.hidden)
        self.logit_shape, self.logit_dtype = tuple(head_out.shape), head_out.dtype
        self.local_logit_shape, self.local_logit_dtype = tuple(head_local_out.shape), head_local_out.dtype
        head = weights.head if weights.draft.draft_head is None else weights.draft.draft_head
        head_activation_mode = (
            "auto" if (not isinstance(head, torch.Tensor) and is_sm89(head_scratch_in.device)) else "a16"
        )
        self.head = PreparedVocabularyProjection(head_scratch_in, head, head_local_out, head_out,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head",
            activation_mode=head_activation_mode, workspace=workspace, gather=not vocabulary_parallel).functional(session=session)
        if backbone is None:
            self.window_metadata.functional()
        register_finalizer(session, self.release_outputs)

    def release_outputs(self):
        self.scratch = self.metadata = self.head_hidden = None

    def __call__(self, metadata):
        embedding = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        incoming = (embedding[:, None, :].expand(-1, 4, -1).contiguous(),)
        pre_mix = torch.zeros((embedding.shape[0], 4), dtype=torch.float32, device=embedding.device)
        pre_mix[:, 0].fill_(1)
        indices = self.window_metadata(metadata)
        selection = (torch.full((embedding.shape[0], 512), -1, dtype=torch.int32, device=embedding.device), None, None)
        for layer in self.layers:
            incoming, pre_mix, _, selection = layer(incoming, pre_mix, metadata, indices, selection)
        residual, = incoming
        head_hidden = (residual[metadata.sample_indices].float()
                       * pre_mix[metadata.sample_indices, :, None]).sum(1).bfloat16()
        features = {"head_hidden": head_hidden.view(metadata.starts.numel(), -1, head_hidden.shape[-1])}
        logit_slice = getattr(self, "logit_slice", None)
        if logit_slice is not None and logit_slice != (0, features["head_hidden"].shape[1]):
            start, stop = logit_slice
            head_input = features["head_hidden"][:, start:stop].reshape(-1, head_hidden.shape[-1])
        else:
            head_input = head_hidden

        hidden = torch.empty_like(head_input)
        normalize(head_input, self.weights.draft.norm, hidden, self.weights.config.text["rms_norm_eps"])
        return self.head(hidden), None, features
