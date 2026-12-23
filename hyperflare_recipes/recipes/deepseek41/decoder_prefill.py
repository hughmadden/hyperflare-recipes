# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pack a prefill chunk's decoder suffix while preserving absolute cache positions.

Decoder SWA bounded replay is an approximation described in section 3.2.2 of
the DeepSeek V4.1 technical report. Global KV must be produced from every
encoder row before gathering the suffix. Chunks that fit the replay window
retain their complete continuation history; a truncated chunk establishes a
fresh SWA boundary at its first retained row.
"""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_batch import Metadata


@dataclass(frozen=True)
class DecoderSuffix:
    metadata: Metadata
    indices: torch.Tensor
    live: torch.Tensor
    replay_start: torch.Tensor

    def gather(self, source):
        live = self.live.view((-1,) + (1,) * (source.ndim - 1))
        return torch.where(live, source[self.indices], 0)


class PreparedDecoderSuffix:
    def __init__(self, metadata, *, window=128):
        batch = int(metadata.starts.numel())
        suffix_tokens = batch * window
        if batch < 1 or window <= 0 or metadata.positions.numel() <= suffix_tokens:
            raise ValueError("decoder suffix packing requires one prefill chunk larger than its window")
        self.window = window
        self.batch = batch
        self.suffix_tokens = suffix_tokens
        self.metadata = Metadata.allocate(
            suffix_tokens,
            batch,
            metadata.page_table.shape[1],
            metadata.positions.device,
            samples=metadata.sample_indices.numel(),
            max_query_tokens=window,
            steering=getattr(metadata, "steering_scale", None) is not None,
            request_slots=getattr(metadata, "request_slots", None) is not None,
        )
        self.replay_start = torch.zeros_like(metadata.starts)

    def functional(self):
        self.metadata = self.replay_start = None
        return self

    def begin(self, source):
        device = source.positions.device
        batch = int(source.starts.numel())
        total_out = batch * self.window
        t_in = int(source.positions.numel())
        counts = source.lengths.long()
        kept = counts.clamp(min=0, max=self.window)
        skipped = counts - kept
        starts = source.starts + skipped
        replay_start = torch.where(skipped > 0, starts, torch.zeros_like(starts))
        qsl_long = torch.cat(
            (torch.zeros(1, dtype=torch.int64, device=device), kept.cumsum(0))
        )
        total_kept = qsl_long[-1]
        if batch == 1:
            offsets = torch.arange(self.window, dtype=torch.int64, device=device)
            indices = (
                source.query_start_loc[0].long() + skipped[0] + offsets
            ).clamp(0, t_in - 1)
            live = (offsets < kept[0]) & (source.positions[indices] >= 0)
            requests_out = torch.zeros(self.window, dtype=torch.int64, device=device)
            token_page_table = source.page_table.expand(self.window, -1)
            sample_indices = (source.sample_indices - skipped[0]).clamp(0, self.window - 1)
        else:
            tokens = torch.arange(total_out, dtype=torch.int64, device=device)
            in_req = (tokens[:, None] >= qsl_long[:-1][None, :]) & (
                tokens[:, None] < qsl_long[1:][None, :]
            )
            in_any = in_req.any(dim=1)
            req_idx = in_req.to(torch.int64).argmax(dim=1)
            local_off = tokens - qsl_long[:-1][req_idx]
            indices = (
                source.query_start_loc[:-1].long()[req_idx]
                + skipped[req_idx]
                + local_off
            ).clamp(0, t_in - 1)
            live = in_any & (source.positions[indices] >= 0)
            requests_out = torch.where(live, req_idx, torch.zeros_like(req_idx))
            token_page_table = source.page_table[requests_out]
            if int(source.sample_indices.numel()) == batch:
                sample_indices = (
                    qsl_long[:-1]
                    + (
                        source.sample_indices.long()
                        - source.query_start_loc[:-1].long()
                        - skipped
                    )
                ).clamp(0, total_out - 1)
            else:
                src = source.sample_indices.long()
                safe_src = src.clamp(0, t_in - 1)
                ends = source.query_start_loc[1:].long()
                row = (safe_src[:, None] >= ends[None, :]).sum(dim=1).clamp(0, batch - 1)
                local = (
                    src
                    - source.query_start_loc[:-1].long()[row]
                    - skipped[row]
                )
                sample_indices = (qsl_long[:-1][row] + local).clamp(0, total_out - 1)
        metadata = Metadata(
            token_ids=torch.where(live, source.token_ids[indices], 0),
            sample_indices=sample_indices,
            query_start_loc=qsl_long.int(),
            state_rows=source.state_rows,
            starts=starts,
            lengths=kept.int(),
            requests=requests_out,
            positions=torch.where(live, source.positions[indices], -1),
            page_table=source.page_table,
            token_page_table=token_page_table,
            live_counts=torch.cat(
                (total_kept.view(1).int(), source.live_counts[1:])
            ),
            max_query_tokens=self.window,
            steering_scale=(
                None
                if getattr(source, "steering_scale", None) is None
                else torch.where(live[:, None], source.steering_scale[indices], 0.0)
            ),
            request_slots=(
                None
                if getattr(source, "request_slots", None) is None
                else torch.where(live, source.request_slots[indices], -1)
            ),
        )
        return DecoderSuffix(metadata, indices, live, replay_start)


def encoder_capacities(requested, prefill_capacities, *, chunk):
    """Return the prefill capacities that receive an encoder-only twin (``prefill_skip_suffix``)."""
    if not requested:
        return ()
    missing = [capacity for capacity in requested if capacity not in prefill_capacities or capacity <= 128]
    if missing:
        raise ValueError(
            f"prefill_skip_suffix {','.join(map(str, requested))}: "
            f"{','.join(map(str, missing))} not captured prefill capacities above 128 "
            f"(ladder {','.join(map(str, prefill_capacities))} for chunk {chunk})"
        )
    return tuple(sorted(requested, reverse=True))


class PreparedEncoderGeneration:
    """Encoder-only prefill graph wrapper (graph kind ``encoder_prefill``)."""

    def __init__(self, decoder, batch, records, frame, sequence, *, runtime, coordinator, session, name):
        from hyperflare_recipes.components.collectives import PreparedAllReduce
        from ignition.components.sampling import PreparedSampling

        if not getattr(decoder, "encoder_only", False):
            raise ValueError("encoder-only generation requires an encoder-only decoder")
        self.decoder, self.batch = decoder, batch
        self.validation = PreparedAllReduce(
            batch.validation_input, batch.validation_sum, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".validation",
        )
        b, rows = batch.inputs, batch.rows
        self.completion = PreparedSampling(
            decoder.scratch.logits, batch.requests, b.row_slot_ids[:rows],
            b.row_generations[:rows], b.live_rows, records, frame, sequence,
            sample_enabled=b.sample_enabled[:rows],
        )
        self.completion.prepare()
        self.completion.functional(session=session)
        decoder.release_outputs()
        self.validation.functional(session=session)
        self.batch.functional()

    def __call__(self):
        self._run()

    def observe(self):
        return self._run(observe=True)

    def _run(self, *, observe=False):
        validation, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation), present=present)
        self.decoder(metadata)
        self.batch.finish(metadata)
        self.completion.record_completion()
        if observe:
            return {
                "target." + name: getattr(metadata, name)
                for name in ("live_counts", "starts", "lengths", "query_start_loc", "token_ids", "positions")
            }
