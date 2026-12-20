# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Collective text execution and request completion."""

from hyperflare_recipes.components.collectives import PreparedAllReduce, prepare_sampling_broadcast
from hyperflare_recipes.components.vocabulary import build_cert_context_from_requests
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import PreparedSampling
from ignition.components.state import save_hidden


class PreparedGeneration:
    def __init__(
        self,
        decoder,
        batch,
        records,
        frame,
        sequence,
        *,
        runtime,
        coordinator,
        session,
        name,
        workspace,
        context_factory=None,
        sample=True,
        absorb_context=None,
    ):
        self.decoder, self.batch = decoder, batch
        self._completion_outputs = records
        self.sequence = sequence
        self._rows = batch.rows
        self.sample = bool(sample)
        self.absorb_context = self.sample if absorb_context is None else bool(absorb_context)
        self.validation = PreparedAllReduce(
            batch.validation_input,
            batch.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".validation",
        )
        b, rows = batch.inputs, batch.rows
        args = (
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            records,
            frame,
            sequence,
        )
        self.completion = PreparedSampling(
            decoder.scratch.logits,
            *args,
            sample_enabled=b.sample_enabled[:rows],
            grammar_delivery=None if self.sample else False,
        )
        self.completion.prepare()
        if self.sample:
            sampling_runtime = getattr(getattr(decoder.head, "gather", None), "runtime", None)
            if sampling_runtime is None:
                sampling_runtime = getattr(decoder.head, "runtime", None)
            if sampling_runtime is None:
                sampling_runtime = getattr(decoder, "vocabulary_runtime", None)
            prepare_sampling_broadcast(self.completion, runtime=sampling_runtime, session=session,
                coordinator=coordinator, name=name + ".sampling")
        self.completion.functional(session=session)
        self.context = None
        if self.absorb_context and decoder.weights.draft is not None:
            if context_factory is None:
                raise ValueError("speculative generation requires a draft context factory")
            context_metadata = getattr(decoder, "context_metadata", None) or batch.metadata
            self.context = context_factory(
                decoder.weights,
                decoder.auxiliary,
                context_metadata,
                decoder.pool,
                session=session,
                name=name + ".context",
                workspace=workspace,
            )
        self.compilation_variant = (
            ("sample.g" if getattr(self.completion, "grammar_delivery", None) is not None else "sample")
            if self.sample
            else ("record_context" if self.context is not None else "record")
        )
        decoder.release_outputs()
        self.validation.functional(session=session)
        if self.context is not None:
            self.context.functional()
        self.batch.functional()

    def __call__(self):
        self._run()

    def observe(self):
        """Return forward-local outputs and packed metadata for diagnostic consumers."""
        return self._run(observe=True)

    def _run(self, *, observe=False):
        validation, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation), present=present)
        cert_context = None
        if self.sample:
            b = self.batch.inputs
            publish_single_token_grammar_proposals(
                self.batch.requests,
                b.row_slot_ids[:self._rows],
                b.row_generations[:self._rows],
                b.live_rows,
                self.sequence,
            )
            if getattr(self.decoder, "use_certified_head", False):
                logprobs_requested = getattr(
                    getattr(self.completion, "logprobs", None), "requested", None
                )
                if logprobs_requested is None:
                    logprobs_requested = getattr(self._completion_outputs, "requested", None)
                grammar_delivery = getattr(self.completion, "grammar_delivery", None)
                cert_context = build_cert_context_from_requests(
                    self.batch.requests,
                    b.row_slot_ids[:self._rows],
                    b.row_generations[:self._rows],
                    b.live_rows,
                    self.decoder.head.rows,
                    self._rows,
                    width=1,
                    consumer="prepared_sampling",
                    sample_enabled=b.sample_enabled[:self._rows],
                    logprobs_requested=logprobs_requested,
                    grammar_row_mask_index=getattr(grammar_delivery, "row_mask_index", None),
                    allow_gumbel=False,
                )
        if cert_context is not None:
            hidden, logits, auxiliary, _ = self.decoder(metadata, cert_context=cert_context)
        else:
            hidden, logits, auxiliary, _ = self.decoder(metadata)
        if self.sample:
            save_hidden(
                hidden,
                self.decoder.pool.last_hidden,
                metadata.state_rows,
                metadata.lengths > 0,
            )
            self.batch.finish(metadata)
            self.completion.run(logits)
        else:
            self.batch.finish(metadata)
            self.completion.record_completion()
        if self.context is not None:
            resolve_ctx = getattr(self.decoder, "resolve_context_metadata", None)
            ctx_meta = resolve_ctx(metadata) if callable(resolve_ctx) else metadata
            self.context(auxiliary, ctx_meta.lengths, ctx_meta)
        if observe:
            observed = {"target." + name: getattr(metadata, name) for name in
                        ("live_counts", "starts", "lengths", "query_start_loc", "token_ids", "positions")}
            if self.sample:
                observed["target.hidden"] = hidden
                observed["target.logits"] = logits
            return observed
