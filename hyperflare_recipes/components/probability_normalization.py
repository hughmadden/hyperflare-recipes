# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Parallel min-p normalization with per-row validity."""

import torch
import triton
import triton.language as tl

_BLOCK = 4096
_MIN_STRIP_ROWS = 16
_MAX_STRIPS = 8


def _device_l2_bytes(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    return int(torch.cuda.get_device_properties(device).L2_cache_size)


def _l2_row_strip(rows: int, vocabulary: int, element_size: int, l2_bytes: int) -> int:
    """Choose rows per strip so active rows stay within one third of device L2 capacity.

    Enforces a minimum strip occupancy floor and caps total strip launches so small-L2
    devices avoid excessive serialized kernel launches.
    """
    if rows <= 1 or vocabulary <= 0 or element_size <= 0 or l2_bytes <= 0:
        return rows
    target_rows = (l2_bytes // 3) // (vocabulary * element_size)
    min_for_launch_cap = (rows + _MAX_STRIPS - 1) // _MAX_STRIPS
    return min(rows, max(_MIN_STRIP_ROWS, min_for_launch_cap, target_rows))


@triton.jit(do_not_specialize=("row_offset",))
def _maxima(Probabilities, Params, Maxima, row_offset, V: tl.constexpr, WIDTH: tl.constexpr,
            PARAM_STRIDE: tl.constexpr, BLOCKS: tl.constexpr, BLOCK: tl.constexpr):
    local_row, block = tl.program_id(0), tl.program_id(1)
    row = row_offset + local_row
    token = block * BLOCK + tl.arange(0, BLOCK)
    minimum = tl.load(Params + (row // WIDTH) * PARAM_STRIDE + 2)
    maximum = tl.full((), 0., tl.float32)
    if minimum != 0.:
        value = tl.load(Probabilities + row * V + token, token < V, other=-float("inf"))
        maximum = tl.max(value, 0)
    tl.store(Maxima + local_row * BLOCKS + block, maximum)


@triton.jit(do_not_specialize=("row_offset",))
def _filter(Probabilities, Params, Maxima, Masses, Output, row_offset,
            V: tl.constexpr, WIDTH: tl.constexpr, PARAM_STRIDE: tl.constexpr,
            BLOCKS: tl.constexpr, REDUCE: tl.constexpr, BLOCK: tl.constexpr,
            IN_PLACE: tl.constexpr):
    local_row, block = tl.program_id(0), tl.program_id(1)
    row = row_offset + local_row
    part = tl.arange(0, REDUCE)
    minimum = tl.load(Params + (row // WIDTH) * PARAM_STRIDE + 2)
    token = block * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Probabilities + row * V + token, token < V, other=0.)
    if minimum == 0.:
        filtered = tl.where(value > 0, value, 0.)
        # The positive predicate excludes NaNs and nonpositive values before reduction.
        mass = tl.sum(filtered, 0)
        if IN_PLACE:
            tl.store(Output + row * V + token, filtered, (token < V) & ~(value > 0))
        else:
            tl.store(Output + row * V + token, filtered, token < V)
    else:
        largest = tl.max(tl.load(Maxima + local_row * BLOCKS + part,
                                part < BLOCKS, other=-float("inf")), 0)
        filtered = tl.where((value > 0) & (value >= largest * minimum), value, 0.)
        tl.store(Output + row * V + token, filtered, token < V)
        mass = tl.sum(filtered, 0)
    tl.store(Masses + local_row * BLOCKS + block, mass)


@triton.jit(do_not_specialize=("row_offset",))
def _totals(Masses, Totals, Valid, row_offset, BLOCKS: tl.constexpr, REDUCE: tl.constexpr):
    local_row = tl.program_id(0)
    row = row_offset + local_row
    part = tl.arange(0, REDUCE)
    mass = tl.sum(tl.load(Masses + local_row * BLOCKS + part, part < BLOCKS, other=0.), 0)
    valid = (tl.load(Valid + row) != 0) & (mass > 0) & (mass == mass) & (mass < float("inf"))
    tl.store(Valid + row, valid)
    tl.store(Totals + local_row, tl.maximum(mass, 1.1754943508222875e-38))


@triton.jit(do_not_specialize=("row_offset",))
def _apply(Output, Valid, Totals, row_offset, V: tl.constexpr, BLOCK: tl.constexpr):
    local_row, block = tl.program_id(0), tl.program_id(1)
    row = row_offset + local_row
    token = block * BLOCK + tl.arange(0, BLOCK)
    valid = tl.load(Valid + row) != 0
    value = tl.load(Output + row * V + token, token < V, other=0.)
    value = tl.math.div_rn(value, tl.load(Totals + local_row))
    value = tl.where(valid, value, (token == 0).to(tl.float32))
    tl.store(Output + row * V + token, value, token < V)


class PreparedProbabilityNormalization:
    """Apply min-p and normalize without assigning an entire vocabulary to one CTA."""

    def __init__(self, output, valid):
        batch, self.width, self.vocabulary = output.shape
        self.rows = batch * self.width
        self.blocks = triton.cdiv(self.vocabulary, _BLOCK)
        self._device = output.device
        self._l2_bytes = _device_l2_bytes(output.device)
        self.strip_rows = _l2_row_strip(self.rows, self.vocabulary, output.element_size(), self._l2_bytes)
        self.output, self.valid = output, valid
        self.maxima = torch.empty((self.strip_rows, self.blocks), device=output.device, dtype=torch.float32)
        self.masses = torch.empty_like(self.maxima)
        self.totals = torch.empty((self.strip_rows,), device=output.device, dtype=torch.float32)

    def functional(self):
        self.output = self.valid = None
        self.maxima = self.masses = self.totals = None
        return self

    def __call__(self, probabilities, params):
        return self.run(probabilities, params, self.output, self.valid)

    def run(self, probabilities, params, output, valid):
        batch_cur, width_cur, _ = probabilities.shape
        rows_cur = batch_cur * width_cur
        if rows_cur == 0:
            return output
        in_place = probabilities is output
        l2_bytes = self._l2_bytes if probabilities.device == self._device else _device_l2_bytes(probabilities.device)
        strip_rows = _l2_row_strip(rows_cur, self.vocabulary, probabilities.element_size(), l2_bytes)
        maxima, masses, totals = self.maxima, self.masses, self.totals
        if maxima is None or maxima.shape[0] < strip_rows or maxima.device != probabilities.device:
            maxima = torch.empty((strip_rows, self.blocks), dtype=torch.float32, device=probabilities.device)
            masses = torch.empty_like(maxima)
            totals = torch.empty((strip_rows,), dtype=torch.float32, device=probabilities.device)
        reduce = triton.next_power_of_2(self.blocks)
        param_stride = params.stride(0)
        for row_offset in range(0, rows_cur, strip_rows):
            n_rows = min(strip_rows, rows_cur - row_offset)
            grid = (n_rows, self.blocks)
            torch.library.wrap_triton(_maxima)[grid](
                probabilities, params, maxima, row_offset, self.vocabulary, width_cur,
                param_stride, self.blocks, _BLOCK)
            torch.library.wrap_triton(_filter)[grid](
                probabilities, params, maxima, masses, output, row_offset,
                self.vocabulary, width_cur, param_stride, self.blocks, reduce, _BLOCK,
                in_place,
                enable_fp_fusion=False)
            torch.library.wrap_triton(_totals)[(n_rows,)](
                masses, totals, valid, row_offset, self.blocks, reduce)
            torch.library.wrap_triton(_apply)[grid](
                output, valid, totals, row_offset, self.vocabulary, _BLOCK)
        return output
