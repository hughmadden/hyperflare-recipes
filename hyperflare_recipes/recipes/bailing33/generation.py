# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compose a Ling-3.3-Flash rank's text/multimodal forward, consumption, and sampling completion."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce, prepare_sampling_broadcast
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import PreparedSampling
from ignition.components.state import save_hidden

from .batch import PreparedBatch
from .decoder import PreparedBailingDecoder
from .state import DecoderMetadata


@dataclass(frozen=True)
class ContextMetadata:
    positions: torch.Tensor
    requests: torch.Tensor
    starts: torch.Tensor
    state_rows: torch.Tensor


@dataclass(frozen=True)
class GenerationOutput:
    metadata: DecoderMetadata
    hidden: torch.Tensor | None
    logits: torch.Tensor | None
    tapped: tuple[torch.Tensor, ...]


class PreparedGeneration:
    """Gather GPU-owned tokens, inject vision embeddings on prefill, run 72 layers, and commit sampling."""

    def __init__(
        self,
        decoder: PreparedBailingDecoder,
        batch: PreparedBatch,
        completion,
        frame_index,
        submission_sequence,
        *,
        pool,
        runtime,
        coordinator,
        session,
        name: str,
        sample: bool = True,
        workspace=None,
        context_factory=None,
        absorb_context: bool = False,
    ):
        if decoder.metadata is not batch.metadata or decoder.weights.shard != batch.shard:
            raise ValueError("Ling-3.3-Flash generation requires the decoder's metadata and rank")
        if decoder.state is not pool.decoder:
            raise ValueError("Ling-3.3-Flash generation requires the decoder's continuation pool")
        if bool(sample) != decoder.sample:
            raise ValueError("Ling-3.3-Flash generation sample mode must match the decoder")

        self.decoder = decoder
        self.batch = batch
        self.pool = pool
        self.sequence = submission_sequence
        self._rows = batch.rows
        self.sample = bool(sample)

        validation = torch.empty(
            (1, max(8, 2 * batch.capacity)),
            dtype=torch.bfloat16,
            device=decoder.metadata.token_ids.device,
        )
        self.validation = PreparedAllReduce(
            validation,
            torch.empty_like(validation),
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        b, rows = batch.inputs, batch.rows
        arguments = (
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            completion,
            frame_index,
            submission_sequence,
        )
        self.completion = PreparedSampling(
            decoder.scratch.logits,
            *arguments,
            sample_enabled=b.sample_enabled[:rows],
            grammar_delivery=None if self.sample else False,
        )
        self.completion.prepare()
        if self.sample:
            prepare_sampling_broadcast(
                self.completion,
                runtime=decoder.lm_head.gather.runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.sampling",
            )

        indexed_metadata = batch.metadata.indexed
        auxiliary_example = decoder.auxiliary
        self.validation.functional(session=session)
        self.completion.functional(session=session)
        self.batch.functional()
        self.decoder.functional(session=session)
        self.absorb_context = bool(absorb_context and context_factory is not None and auxiliary_example is not None)
        self.context = (
            context_factory(
                decoder.weights,
                auxiliary_example,
                indexed_metadata,
                pool,
                session=session,
                name=f"{name}.context",
                workspace=workspace,
            ).functional()
            if self.absorb_context
            else None
        )
        self.compilation_variant = (
            "sample.g"
            if (self.sample and getattr(self.completion, "grammar_delivery", None) is not None)
            else ("sample" if self.sample else "record")
        )

    def rebind_pages(self, pages) -> None:
        del pages
        self.decoder.rebind_pages()
        self.batch.pages = self.pool.memory_capacity[1:]

    def __call__(self):
        self.forward()

    def forward(self) -> GenerationOutput:
        validation_input, present = self.batch.validate()
        slot = self.batch.inputs.row_slot_ids[: self._rows].long().clamp(0, self.batch.requests.capacity - 1)
        before = self.batch.requests.consumed_tokens[slot].clone() if self.absorb_context else None
        metadata = self.batch.begin(self.validation(validation_input), present)
        if self.sample:
            b = self.batch.inputs
            publish_single_token_grammar_proposals(
                self.batch.requests,
                b.row_slot_ids[: self._rows],
                b.row_generations[: self._rows],
                b.live_rows,
                self.sequence,
            )
        hidden, logits, tapped = self.decoder(metadata)
        if self.context is not None and tapped:
            auxiliary = torch.cat(tapped, dim=-1)
            indexed = metadata.indexed
            lengths = (indexed.query_start_loc[1:] - indexed.query_start_loc[:-1]).clamp_min(0)
            ctx_meta = ContextMetadata(
                positions=indexed.positions,
                requests=indexed.requests,
                starts=before,
                state_rows=indexed.state_slots,
            )
            self.context(auxiliary, lengths, ctx_meta, positions_3d=indexed.positions_3d)
        if hidden is not None:
            # Always persist post-model.norm hidden state so PreparedResume can sample later.
            save_hidden(
                hidden,
                self.pool.last_hidden,
                metadata.recurrent.convolution_slots,
                metadata.recurrent.convolution_slots >= 0,
            )
        self.batch.finish(metadata)
        if self.sample:
            self.completion.run(logits)
        else:
            self.completion.record_completion()
        return GenerationOutput(metadata=metadata, hidden=hidden, logits=logits, tapped=tapped)
