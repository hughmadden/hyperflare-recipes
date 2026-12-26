# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prompt copy-drafting inputs, contract bindings, and device-side override helpers.

Tier 1 hybrid rounds reuse the DSpark proposal width while overriding eligible
greedy draft positions with prompt-copied tokens. Tier 2 solo wide copy-only
rounds replace DSpark proposals entirely with copied tokens over the wide
verification widths (``W = 16, 32, 64``) under exact Sun-et-al. Leviathan
point-mass verification at all ``T >= 0``.
"""

from __future__ import annotations

from dataclasses import dataclass, is_dataclass, replace
from types import SimpleNamespace

import torch

from ignition.components.sampling import RUNNING
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

DEFAULT_COPY_DRAFT_WIDTHS: tuple[int, ...] = (16, 32, 64)
COPY_INPUT_NAMES: tuple[str, ...] = (
    "copy_token_ids",
    "copy_token_count",
    "copy_consumed_tokens",
    "copy_generation",
)

_COPY_MASK_ALL_LOW_63 = 0x7FFFFFFFFFFFFFFF


@dataclass(frozen=True)
class CopyDraftInputs:
    """Per-submission-row prompt copy proposal uploads.

    Layout matches Helios ``ValueSource::Copy*`` bindings with
    ``InputIndexing::SUBMISSION_ROW``.
    """

    copy_token_ids: torch.Tensor
    copy_token_count: torch.Tensor
    copy_consumed_tokens: torch.Tensor
    copy_generation: torch.Tensor

    @classmethod
    def allocate(
        cls,
        capacity: int,
        max_drafts: int,
        device,
        *,
        persistent: bool = False,
    ) -> "CopyDraftInputs":
        if type(capacity) is not int or capacity < 1:
            raise ValueError("copy draft capacity must be a positive integer")
        if type(max_drafts) is not int or max_drafts < 1:
            raise ValueError("copy draft max_drafts must be a positive integer")
        device = torch.device(device)
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            def zeros(shape, dtype):
                return persistent_zeros(shape, dtype, device)

        else:
            def zeros(shape, dtype):
                return torch.zeros(shape, dtype=dtype, device=device)

        token_ids = zeros((capacity, max_drafts), torch.int64).fill_(-1)
        token_count = zeros((capacity,), torch.int32)
        consumed_tokens = zeros((capacity,), torch.int64).fill_(-1)
        generation = zeros((capacity,), torch.int64)
        return cls(
            copy_token_ids=token_ids,
            copy_token_count=token_count,
            copy_consumed_tokens=consumed_tokens,
            copy_generation=generation,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in COPY_INPUT_NAMES}


def bind_copy_contract(inputs: dict[str, dict], *, enabled: bool) -> None:
    """Attach all four copy-proposal bindings to speculative/mixed text inputs."""
    if type(enabled) is not bool:
        raise TypeError("copy drafting enabled must be a boolean")
    if not enabled:
        return
    bindings = {
        "copy_token_ids": c.binding(
            "copy_token_ids", p.COPY_TOKEN_IDS, p.SUBMISSION_ROW, padding=-1
        ),
        "copy_token_count": c.binding(
            "copy_token_count", p.COPY_TOKEN_COUNT, p.SUBMISSION_ROW, padding=0
        ),
        "copy_consumed_tokens": c.binding(
            "copy_consumed_tokens", p.COPY_CONSUMED_TOKENS, p.SUBMISSION_ROW, padding=-1
        ),
        "copy_generation": c.binding(
            "copy_generation", p.COPY_GENERATION, p.SUBMISSION_ROW, padding=0
        ),
    }
    for kind in ("speculative", "mixed"):
        if kind in inputs:
            inputs[kind].update(bindings)


def copy_offered_mask_from_count(
    applied_count: torch.Tensor,
    offered_limit: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a low-bit copy mask without signed Int64 shift overflow at 63 bits."""
    if not isinstance(applied_count, torch.Tensor):
        applied_count = torch.as_tensor(applied_count, dtype=torch.int64)
    bits = applied_count.to(torch.int64).clamp(min=0, max=63)
    if offered_limit is not None:
        if not isinstance(offered_limit, torch.Tensor):
            offered_limit = torch.as_tensor(offered_limit, dtype=torch.int64, device=bits.device)
        else:
            offered_limit = offered_limit.to(device=bits.device, dtype=torch.int64)
        bits = torch.minimum(bits, offered_limit.clamp(min=0, max=63))
    low_bits = (torch.ones_like(bits) << bits.clamp(max=62)) - 1
    return torch.where(
        bits >= 63,
        torch.full_like(bits, _COPY_MASK_ALL_LOW_63),
        low_bits,
    )


def _optional_flag_tensor(value, *, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    return torch.as_tensor(value, device=device)


def resolve_copy_valid_vocabulary(*sources) -> int | None:
    """Return the narrowest positive integer ``valid_vocabulary`` exposed by any source."""
    limits = [
        value
        for source in sources
        if source is not None
        for value in (getattr(source, "valid_vocabulary", None),)
        if type(value) is int and value >= 1
    ]
    return min(limits) if limits else None


def compute_copy_override(
    requests,
    slots,
    generations,
    live_rows,
    copy_inputs,
    *,
    max_drafts: int,
    offered_limits=None,
    logprobs_requested=None,
    grammar_row_mask_index=None,
    row_offsets=None,
    stochastic_exact: bool = False,
    valid_vocabulary: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute device-side copy eligibility, bitmask, and sanitized copied tokens."""
    if type(max_drafts) is not int or max_drafts < 1:
        raise ValueError("copy override max_drafts must be a positive integer")
    if type(stochastic_exact) is not bool:
        raise TypeError("stochastic_exact must be a boolean")
    if valid_vocabulary is not None and (type(valid_vocabulary) is not int or valid_vocabulary < 1):
        raise ValueError("copy override valid_vocabulary must be a positive integer")
    if not isinstance(slots, torch.Tensor):
        slots = torch.as_tensor(slots)
    if slots.ndim != 1:
        raise ValueError("copy override slots must be a 1D tensor")
    batch = int(slots.shape[0])
    if batch < 1:
        raise ValueError("copy override requires positive batch")
    device = slots.device
    if not isinstance(generations, torch.Tensor):
        generations = torch.as_tensor(generations)
    if generations.ndim != 1 or int(generations.shape[0]) < batch:
        raise ValueError("copy override generations must cover every batch row")
    if not isinstance(live_rows, torch.Tensor):
        live_rows = torch.as_tensor(live_rows)
    live_count = live_rows.reshape(-1)[0].to(device=device, dtype=torch.int64)

    ids_tensor = copy_inputs.copy_token_ids
    if not isinstance(ids_tensor, torch.Tensor) or ids_tensor.ndim != 2:
        raise ValueError("copy_token_ids must be a 2D tensor")
    if int(ids_tensor.shape[0]) < batch or int(ids_tensor.shape[1]) < max_drafts:
        raise ValueError("copy_token_ids must cover batch rows and max_drafts columns")
    for name, minimum in (
        ("copy_token_count", batch),
        ("copy_consumed_tokens", batch),
        ("copy_generation", batch),
    ):
        value = getattr(copy_inputs, name)
        if not isinstance(value, torch.Tensor) or value.ndim != 1 or int(value.shape[0]) < minimum:
            raise ValueError(f"{name} must cover every batch row")

    slots_l = slots.to(device=device, dtype=torch.int64)
    safe_slot = slots_l.clamp(0, int(requests.capacity) - 1)
    row_idx = torch.arange(batch, dtype=torch.int64, device=device)
    generations_l = generations[:batch].to(device=device, dtype=torch.int64)
    state_status = requests.status[safe_slot].to(device=device, dtype=torch.int32)
    state_generation = requests.generation[safe_slot].to(device=device, dtype=torch.int64)
    live_row = (
        (row_idx < live_count)
        & (live_count <= batch)
        & (slots_l >= 0)
        & (slots_l < int(requests.capacity))
        & (state_status == RUNNING)
        & (state_generation == generations_l)
    )

    raw_count = copy_inputs.copy_token_count[:batch].to(device=device, dtype=torch.int64)
    copy_consumed = copy_inputs.copy_consumed_tokens[:batch].to(device=device, dtype=torch.int64)
    copy_gen = copy_inputs.copy_generation[:batch].to(device=device, dtype=torch.int64)
    state_consumed = requests.consumed_tokens[safe_slot].to(device=device, dtype=torch.int64)
    fresh = (
        (raw_count > 0)
        & (copy_consumed == state_consumed)
        & (copy_gen == state_generation)
    )

    params = requests.parameters[safe_slot].to(device=device, dtype=torch.float32)
    if params.ndim != 2 or int(params.shape[1]) < 6:
        raise ValueError("request sampling parameters must provide six columns")
    temp = params[:, 0]
    top_p = params[:, 1]
    min_p = params[:, 2]
    repeat = params[:, 3]
    presence_bits = params[:, 4].contiguous().view(torch.int32)
    frequency_bits = params[:, 5].contiguous().view(torch.int32)
    top_k = requests.top_k[safe_slot].to(device=device, dtype=torch.int32)
    no_penalties = (repeat == 1.0) & (presence_bits == 0) & (frequency_bits == 0)

    no_grammar = requests.grammar_enabled[safe_slot].to(device=device, dtype=torch.int32) == 0
    if grammar_row_mask_index is not None:
        gm = _optional_flag_tensor(grammar_row_mask_index, device=device).reshape(-1)
        max_packed = int(gm.numel())
        if max_packed > 0:
            if row_offsets is not None:
                ro = _optional_flag_tensor(row_offsets, device=device).reshape(-1)
                if int(ro.numel()) < batch:
                    raise ValueError("copy override row_offsets must cover every batch row")
                base_row = ro[:batch].to(torch.int64)
            else:
                base_row = row_idx * (max_drafts + 1)
            steps = torch.arange(max_drafts + 1, dtype=torch.int64, device=device)
            packed_rows = base_row[:, None] + steps[None, :]
            in_range = (packed_rows >= 0) & (packed_rows < max_packed)
            safe_rows = packed_rows.clamp(0, max_packed - 1)
            indexed = gm[safe_rows].to(torch.int64)
            indexed = torch.where(in_range, indexed, torch.full_like(indexed, -1))
            no_grammar = no_grammar & (~(indexed >= 0).any(dim=1))

    if logprobs_requested is not None:
        lr = _optional_flag_tensor(logprobs_requested, device=device)
        lr_flat = lr.reshape(-1)
        lr_count = int(lr_flat.numel())
        if lr.ndim <= 1 and lr_count == int(requests.capacity):
            no_logprobs = lr_flat[safe_slot].to(torch.int64) == 0
        elif lr.ndim <= 1 and lr_count == 1:
            no_logprobs = torch.ones_like(live_row) & (lr_flat[0].to(torch.int64) == 0)
        elif lr.ndim == 1 and lr_count >= batch:
            no_logprobs = lr_flat[:batch].to(torch.int64) == 0
        elif lr.ndim == 2 and int(lr.shape[0]) >= batch:
            no_logprobs = (lr[:batch].to(torch.int64) == 0).all(dim=1)
        else:
            raise ValueError("logprobs_requested must cover request capacity or batch rows")
    else:
        no_logprobs = torch.ones_like(live_row)

    greedy_ok = torch.isfinite(temp) & (temp >= 0.0) & ((temp == 0.0) | (top_k == 1))
    if stochastic_exact:
        coupled_ok = (
            torch.isfinite(temp)
            & (temp > 0.0)
            & (top_p == 1.0)
            & ((top_k == 0) | (top_k == -1))
            & (min_p == 0.0)
        )
    else:
        coupled_ok = torch.zeros_like(live_row)
    eligible = (
        live_row
        & fresh
        & no_penalties
        & no_grammar
        & no_logprobs
        & (greedy_ok | coupled_ok)
    )

    raw_tokens = ids_tensor[:batch, :max_drafts].to(device=device, dtype=torch.int64)
    cap_k = raw_count.clamp(min=0, max=max_drafts)
    if offered_limits is not None:
        limit_t = _optional_flag_tensor(offered_limits, device=device)
        if limit_t.ndim == 0:
            limit_t = limit_t.expand(batch)
        else:
            limit_t = limit_t.reshape(-1)
            if int(limit_t.numel()) < batch:
                raise ValueError("copy override offered_limits must cover every batch row")
            limit_t = limit_t[:batch]
        cap_k = torch.minimum(cap_k, limit_t.to(torch.int64).clamp(min=0, max=max_drafts))
    col = torch.arange(max_drafts, dtype=torch.int64, device=device)[None, :]
    vocab_limit = (
        int(requests.vocab_size)
        if valid_vocabulary is None
        else min(int(requests.vocab_size), int(valid_vocabulary))
    )
    tok_ok = (raw_tokens >= 0) & (raw_tokens < vocab_limit)
    step_ok = (col < cap_k[:, None]) & tok_ok
    prefix_ok = step_ok.to(torch.int64).cumprod(dim=1).to(torch.bool)
    valid_prefix_len = prefix_ok.sum(dim=1)
    applied_count = torch.where(
        eligible, valid_prefix_len, torch.zeros_like(valid_prefix_len)
    ).to(torch.int32)
    copy_offered_mask = copy_offered_mask_from_count(
        applied_count, offered_limit=offered_limits
    )
    override_tokens = torch.where(
        eligible[:, None] & prefix_ok, raw_tokens, torch.zeros_like(raw_tokens)
    )
    return applied_count, copy_offered_mask, override_tokens


def apply_copy_override_to_proposal(
    proposal,
    applied_count: torch.Tensor,
    override_tokens: torch.Tensor,
    *,
    confidence: torch.Tensor | None = None,
):
    """Override the leading proposal prefix with copied tokens without host sync."""
    batch, depth = proposal.drafts.shape
    device = proposal.drafts.device
    col = torch.arange(depth, dtype=torch.int64, device=device)[None, :]
    applied = applied_count[:, None].to(device=device, dtype=torch.int64)
    take = col < applied
    has_copy = applied_count > 0
    copied = override_tokens[:, :depth].to(device=device, dtype=torch.int64)
    new_drafts = torch.where(take, copied, proposal.drafts)
    new_candidates = torch.cat(
        (proposal.candidates[:, :1], torch.where(take, copied, proposal.candidates[:, 1:])),
        dim=1,
    )
    new_valid = torch.where(take, proposal.active[:, None], proposal.valid)
    new_conf = None
    if confidence is not None:
        new_conf = torch.where(
            has_copy[:, None],
            torch.where(take, torch.ones_like(confidence), torch.zeros_like(confidence)),
            confidence,
        )
    updates = dict(drafts=new_drafts, candidates=new_candidates, valid=new_valid)
    if is_dataclass(proposal) and not isinstance(proposal, type):
        new_proposal = replace(proposal, **updates)
    else:
        values = dict(vars(proposal))
        values.update(updates)
        new_proposal = SimpleNamespace(**values)
    return new_proposal, new_conf
