# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed native uploads and captured request metadata for Ling-3.3-Flash (with centered 3D MRoPE)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.token_state import PreparedTokenState
from ignition.components.sampling import ERROR, RUNNING, DeviceRequestState

from .contract import VOCABULARY
from .state import DecoderMetadata


def update_mrope_position_delta(
    mrope_position_delta: torch.Tensor,
    state_slots: torch.Tensor,
    active: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    live_token: torch.Tensor,
    pos_3d: torch.Tensor,
) -> torch.Tensor:
    """Update per-slot Bailing centered 3D MRoPE ``mrope_position_delta`` during prefill.

    In Bailing centered 3D MRoPE (``modeling_bailing_moe_v3_3.py:2220`` and
    ``helios/src/frontend/images/bailing.rs:188``), spatial axes H and W are centered around
    each image's temporal coordinate T, so H/W can be negative or strictly greater than T.
    Only temporal axis 0 (``pos_3d[0]``) advances the next decode position:

    - ``old_next = where(positions > 0, positions + old_delta, 0)``
    - ``chunk_max_t = max(pos_3d[0] over live tokens, or -1 if none)``
    - ``next_t = max(old_next, chunk_max_t + 1)``
    - ``new_delta = next_t - (positions + lengths)``

    Inactive rows (or rows with ``state_slots < 0`` / ``lengths == 0``) preserve their existing
    ``mrope_position_delta`` unchanged. Fully CUDA-graph-safe (zero host syncs).
    """
    if mrope_position_delta.ndim != 2 or mrope_position_delta.shape[1] != 1:
        raise ValueError(
            f"mrope_position_delta must have shape [slots, 1], got {tuple(mrope_position_delta.shape)}"
        )
    if pos_3d.ndim != 2 or pos_3d.shape[0] != 3:
        raise ValueError(f"pos_3d must have shape [3, tokens], got {tuple(pos_3d.shape)}")
    safe_slots = state_slots.to(torch.int64).clamp(0, mrope_position_delta.shape[0] - 1)
    pos_i64 = positions.to(torch.int64)
    len_i64 = lengths.to(torch.int64)
    old_delta = mrope_position_delta[safe_slots, 0]
    old_next = torch.where(pos_i64 > 0, pos_i64 + old_delta, torch.zeros_like(old_delta))
    neg_one = torch.full((1,), -1, dtype=torch.int64, device=pos_3d.device)
    chunk_max_t = torch.where(live_token.bool(), pos_3d[0].to(torch.int64), neg_one).amax()
    next_t = torch.maximum(old_next, chunk_max_t + 1)
    new_delta = next_t - (pos_i64 + len_i64)
    write_mask = active.bool() & (state_slots >= 0) & (len_i64 > 0)
    updated = torch.where(write_mask, new_delta, old_delta)
    mrope_position_delta.index_copy_(0, safe_slots, updated.unsqueeze(1))
    return mrope_position_delta


@dataclass(frozen=True)
class BatchInputs:
    """Host-uploaded text/3D-MRoPE buffers (``PrefillVisionInputs`` owns vision token indices)."""

    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor
    prefill_positions: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        device,
        *,
        capacity: int = 4,
        vision: bool = True,
    ) -> BatchInputs:
        if any(type(value) is not int or value <= 0 for value in (tokens, blocks)):
            raise ValueError("Ling-3.3-Flash upload capacities require positive token and page counts")
        return cls(
            request_state_rows=torch.zeros((capacity, 8), dtype=torch.int64, device=device),
            row_slot_ids=torch.full((capacity,), -1, dtype=torch.int32, device=device),
            row_generations=torch.zeros(capacity, dtype=torch.int64, device=device),
            live_rows=torch.zeros(1, dtype=torch.int32, device=device),
            query_lengths=torch.zeros(capacity, dtype=torch.int32, device=device),
            token_ids=torch.zeros(tokens, dtype=torch.int64, device=device),
            page_tables=torch.full((capacity, blocks), -1, dtype=torch.int32, device=device),
            sample_enabled=torch.zeros(capacity, dtype=torch.int32, device=device),
            prefill_positions=torch.zeros((tokens, 3), dtype=torch.int64, device=device) if vision else None,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if getattr(self, name) is not None
        }


class PreparedBatch:
    """Map request slots to packed KDA, 3D-MRoPE CSA, and multimodal metadata inside a graph."""

    def __init__(
        self,
        inputs: BatchInputs,
        requests: DeviceRequestState,
        metadata: DecoderMetadata,
        *,
        mode: str,
        shard: TensorParallelShard,
        pages: torch.Tensor,
        page_tokens: int = 256,
        mrope_position_delta: torch.Tensor | None = None,
        validate_prefill=None,
        max_query_tokens: int | None = None,
    ):
        rows, tokens = int(metadata.sample_indices.numel()), int(metadata.token_ids.numel())
        self.capacity = requests.capacity
        if mode not in ("prefill", "decode") or not 1 <= rows <= self.capacity:
            raise ValueError("Ling-3.3-Flash batches require prefill/decode and rows within request capacity")
        if mode == "decode" and tokens != rows:
            raise ValueError("Ling-3.3-Flash decode has one token per row")
        if mode == "prefill" and rows > 1:
            if validate_prefill is not None:
                raise ValueError("Ling-3.3-Flash packed multi-request prefill does not support vision validation")
            if int(metadata.recurrent.query_start_loc.numel()) - 1 != rows:
                raise ValueError("Ling-3.3-Flash packed multi-request prefill requires matching row metadata")
        if tokens > inputs.token_ids.numel() or inputs.page_tables.shape[1] != metadata.indexed.block_table.shape[1]:
            raise ValueError("Ling-3.3-Flash upload and metadata capacities differ")
        if (
            not isinstance(pages, torch.Tensor)
            or pages.shape != (1,)
            or pages.dtype != torch.int64
            or requests.vocab_size != VOCABULARY
        ):
            raise ValueError(f"Ling-3.3-Flash batches require positive page count and {VOCABULARY}-token vocabulary")
        resolved_max_query = tokens if max_query_tokens is None else int(max_query_tokens)
        if not 1 <= resolved_max_query <= tokens:
            raise ValueError(
                f"Ling-3.3-Flash max_query_tokens must be in [1, {tokens}], got {resolved_max_query}"
            )

        self.inputs = inputs
        self.requests = requests
        self.metadata = metadata
        self.rows = rows
        self.tokens = tokens
        self.max_query_tokens = resolved_max_query
        self.pages = pages
        self.page_tokens = int(page_tokens)
        self.mode = mode
        self.shard = shard
        self.blocks = int(inputs.page_tables.shape[1])
        self.sample_count = int(metadata.sample_indices.numel())
        self.verification_columns = int(metadata.recurrent.state_indices.shape[1])
        self.mrope_position_delta = mrope_position_delta
        self.validate_prefill = validate_prefill

        self.token_state = PreparedTokenState(
            requests,
            metadata.token_ids,
            metadata.recurrent.query_start_loc,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
        )
        self.token_state.prepare()

    def functional(self):
        self.token_state.functional()
        self.metadata = None
        return self

    def validate(self):
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots = b.row_slot_ids[: self.rows].long()
        safe_slots = slots.clamp(0, self.capacity - 1)
        row_ids = torch.arange(self.rows, device=device)
        slot_ids = torch.arange(self.capacity, device=device)
        block_ids = torch.arange(b.page_tables.shape[1], device=device)
        token_offsets = torch.arange(self.tokens, device=device)
        submitted = row_ids < b.live_rows
        resident = submitted & (slots >= 0) & (slots < self.capacity)
        resident &= b.row_generations[: self.rows] == r.generation[safe_slots]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = b.query_lengths[: self.rows] if self.mode == "prefill" else torch.ones_like(safe_slots)
        lengths_i64 = lengths.long()
        nonneg_lengths = lengths_i64.clamp_min(0)
        positions = r.consumed_tokens[safe_slots]
        ends = positions + lengths_i64
        live_rows_valid = (b.live_rows >= 0) & (b.live_rows <= self.rows)
        per_row_limit = self.max_query_tokens if (self.mode == "prefill" and self.rows > 1) else self.tokens
        valid = ~duplicate & live_rows_valid & (lengths_i64 > 0) & (lengths_i64 <= per_row_limit)
        if self.mode == "prefill" and self.rows > 1:
            source_lengths = torch.where(submitted, nonneg_lengths, 0)
            source_ends = source_lengths.cumsum(0)
            source_starts = source_ends - source_lengths
            framing_ok = (
                live_rows_valid
                & ~(submitted & (lengths_i64 < 0)).any()
                & (source_ends[-1] <= self.tokens)
            )
            valid &= framing_ok
        valid &= (positions >= 0) & (ends <= b.page_tables.shape[1] * self.page_tokens)
        pages = b.page_tables[safe_slots]
        valid &= (
            ((pages >= 0) & (pages < self.pages))
            | (block_ids >= (ends[:, None] + self.page_tokens - 1) // self.page_tokens)
        ).all(1)
        pending = r.pending_token[safe_slots]
        uploaded = b.token_ids[: self.tokens]
        if self.mode == "prefill":
            token_invalid = (uploaded < 0) | (uploaded >= r.vocab_size)
            if self.rows > 1:
                bad_prefix = torch.cat(
                    (torch.zeros(1, dtype=torch.int32, device=device), token_invalid.to(torch.int32).cumsum(0))
                )
                s_clamped = source_starts.clamp(0, self.tokens)
                e_clamped = source_ends.clamp(0, self.tokens)
                lane_invalid = bad_prefix[e_clamped] > bad_prefix[s_clamped]
                valid &= (pending < 0) & ~lane_invalid
            else:
                invalid_tokens = token_invalid & (token_offsets < nonneg_lengths[0])
                valid &= (pending < 0) & ~invalid_tokens.any()
            if self.validate_prefill is not None:
                valid &= self.validate_prefill(uploaded, lengths)
        else:
            valid &= (pending >= 0) & (pending < r.vocab_size)
        present = resident & (r.status[safe_slots] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        present_slots = ((slot_ids[:, None] == slots[None, :]) & present[None, :]).any(1)
        validation_input = torch.zeros(
            (1, max(8, 2 * self.capacity)), dtype=torch.bfloat16, device=device
        )
        validation_input[0, : self.capacity].copy_(bad_slots)
        validation_input[0, self.capacity : 2 * self.capacity].copy_(present_slots)
        return validation_input, present_slots

    def begin(self, validation_sum, present) -> DecoderMetadata:
        participants = validation_sum[0, self.capacity : 2 * self.capacity]
        mismatch = (participants > 0) & (participants < self.shard.world_size)
        bad_slots = present & ((validation_sum[0, : self.capacity] > 0) | mismatch)
        self.requests.status.copy_(torch.where(bad_slots, ERROR, self.requests.status))
        self.requests.error_code.copy_(torch.where(bad_slots, 32, self.requests.error_code))
        pending_tokens, positions, _, active_rows = self.token_state.gather()
        b = self.inputs
        device = b.token_ids.device
        slots = b.row_slot_ids[: self.rows].long()
        active = active_rows.bool()
        raw_lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill"
            else torch.ones_like(b.query_lengths[: self.rows])
        )
        lengths = torch.where(active, raw_lengths, 0)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        token_offsets = torch.arange(self.tokens, device=ends.device)
        request = (token_offsets[:, None] >= ends[None, :]).sum(1).clamp(max=self.rows - 1)
        live_token = token_offsets < ends[-1]
        within = token_offsets - starts[request]
        position = positions[request] + within
        if self.mode == "prefill":
            if self.rows > 1:
                row_ids = torch.arange(self.rows, device=device)
                source_lengths = torch.where(row_ids < b.live_rows, raw_lengths.long().clamp_min(0), 0)
                source_starts = source_lengths.cumsum(0) - source_lengths
                source_offsets = (source_starts[request] + within).clamp(0, self.tokens - 1)
                tokens = b.token_ids[source_offsets]
            else:
                tokens = b.token_ids[: self.tokens]
        else:
            tokens = pending_tokens[request]

        metadata = DecoderMetadata.allocate(
            self.tokens,
            self.rows,
            self.blocks,
            device,
            samples=self.sample_count,
            verification_columns=self.verification_columns,
        )
        g, index = metadata.recurrent, metadata.indexed
        query_start_loc = torch.cat((torch.zeros((1,), dtype=torch.int32, device=ends.device), ends))
        state = b.request_state_rows[slots.clamp(0, self.capacity - 1), 0]
        pages = torch.where(active[:, None], b.page_tables[slots.clamp(0, self.capacity - 1)], -1)
        g.query_start_loc.copy_(query_start_loc)
        g.convolution_slots.copy_(torch.where(active, state, -1))
        g.fresh.copy_(active & (positions == 0))
        g.accepted_tokens.fill_(1)
        state_columns = torch.zeros_like(g.state_indices)
        state_columns[:, 0] = torch.where(active, state, 0)
        g.state_indices.copy_(state_columns)
        g.initial_state_indices.copy_(torch.where(active & (positions > 0), state, 0))
        g.final_state_indices.copy_(torch.where(active, state, 0))
        g.checkpoint_state_indices.zero_()
        g.checkpoint_offsets.zero_()
        g.num_seqs.copy_(b.live_rows.clamp(0, self.rows))
        g.num_tokens.copy_(ends[-1:])
        metadata.sample_indices.copy_((ends - 1).clamp(0, self.tokens - 1))
        index.query_start_loc.copy_(query_start_loc)
        index.state_slots.copy_(g.convolution_slots)
        index.block_table.copy_(pages)
        index.requests.copy_(torch.where(live_token, request, 0))
        index.positions.copy_(torch.where(live_token, position, -1))
        page_idx = (position // self.page_tokens).clamp(0, self.blocks - 1)
        phys_page = pages[request, page_idx].long()
        token_slot = phys_page * self.page_tokens + (position % self.page_tokens)
        index.token_slots.copy_(torch.where(live_token & (phys_page >= 0), token_slot, -1))

        # Populate 3D MRoPE positions: uploaded signed [tokens, 3] on single-sequence multimodal prefill,
        # updating persistent mrope_position_delta from temporal axis 0; delta-adjusted 1D on text-only
        # packed multi-sequence prefill (resetting delta=0 for fresh slots) and decode.
        if self.mode == "prefill" and self.rows == 1 and b.prefill_positions is not None:
            pos_3d = b.prefill_positions[: self.tokens].transpose(0, 1)
            index.positions_3d.copy_(torch.where(live_token.unsqueeze(0), pos_3d, -1))
            if self.mrope_position_delta is not None:
                update_mrope_position_delta(
                    self.mrope_position_delta,
                    state,
                    active,
                    positions,
                    lengths,
                    live_token,
                    pos_3d,
                )
        else:
            if self.mrope_position_delta is not None:
                safe_state = state.to(torch.int64).clamp(0, self.mrope_position_delta.shape[0] - 1)
                slot_delta = self.mrope_position_delta[safe_state, 0]
                if self.mode == "prefill":
                    effective_delta = torch.where(positions > 0, slot_delta, torch.zeros_like(slot_delta))
                    reset_mask = active & (state >= 0) & (lengths > 0) & (positions == 0)
                    state_ids = torch.arange(self.mrope_position_delta.shape[0], device=device)
                    reset_slots = ((state_ids[:, None] == state[None, :]) & reset_mask[None, :]).any(1)
                    self.mrope_position_delta[:, 0].copy_(
                        torch.where(
                            reset_slots,
                            torch.zeros_like(self.mrope_position_delta[:, 0]),
                            self.mrope_position_delta[:, 0],
                        )
                    )
                    delta = effective_delta[request]
                else:
                    delta = slot_delta[request]
            else:
                delta = 0
            pos_1d = torch.where(live_token, position + delta, -1)
            index.positions_3d.copy_(pos_1d.unsqueeze(0).expand(3, -1))

        metadata.token_ids.copy_(torch.where(live_token, tokens, 0))
        return metadata

    def finish(self, metadata: DecoderMetadata) -> None:
        self.token_state.consume(metadata.token_ids, metadata.recurrent.query_start_loc)
