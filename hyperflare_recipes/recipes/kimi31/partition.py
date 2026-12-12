# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Preserve Kimi attention residuals when contiguous layer ranges run on separate TP groups."""

from dataclasses import dataclass

import torch

from ignition.preparation.execution import OutputReadback
from .exlr8_snapshot import RECEIVE_STAGES, SEND_STAGES, STAGES


PREFILL_ROWS = "pipeline_out_prefill_rows"


@dataclass(frozen=True)
class Boundary:
    """One BF16 vector per committed block followed by the running sum."""

    send: bool
    first_layer: int
    blocks: int
    data: torch.Tensor
    pending: torch.Tensor | None
    shared_prompt: bool = False

    @classmethod
    def allocate(cls, text, buffers, name, mode, rows, tokens, requests, *, prompt_capacity=None):
        quant = text.get("quantization_config", {})
        if quant.get("quant_method") != "exlr8":
            return None
        stage = quant["stage"]
        if stage not in SEND_STAGES | RECEIVE_STAGES:
            return None
        send = stage in SEND_STAGES
        first, stop = STAGES[stage]
        split = stop if send else first
        blocks = -(-split // text["attn_res_block_size"])
        if rows < 1 or tokens < rows or tokens % rows:
            raise ValueError("a boundary needs an integral number of tokens per row")
        device = requests.pending_token.device
        width = (blocks + 1) * text["hidden_size"]
        shared = send and mode == "prefill" and prompt_capacity is not None
        if shared:
            if rows != 1 or tokens > prompt_capacity:
                raise ValueError("shared prefill output needs one request within the prompt capacity")
            # The first stage completes readback before its next step. Helios
            # copies only this graph's leading rows, including for terminal steps.
            shape = (1, prompt_capacity, width)
            if PREFILL_ROWS not in buffers:
                buffers[PREFILL_ROWS] = torch.zeros(shape, device=device, dtype=torch.bfloat16)
            storage = buffers[PREFILL_ROWS]
            if (storage.shape != shape or storage.device != device or storage.dtype != torch.bfloat16
                    or not storage.is_contiguous()):
                raise ValueError("inconsistent shared prefill output layout")
            data = storage[:, :tokens]
        else:
            field = ("pipeline_out_" if send else "pipeline_in_") + name
            data = torch.zeros((rows, (tokens // rows) * width), device=device, dtype=torch.bfloat16)
            buffers[field] = data
        pending = None
        if send and mode == "decode":
            if "pipeline_pending" not in buffers:
                buffers["pipeline_pending"] = torch.full_like(requests.pending_token, -1)
            pending = buffers["pipeline_pending"]
        return cls(send, first, blocks, data.view(tokens, blocks + 1, text["hidden_size"]), pending, shared)

    def bindings(self, name):
        if self.send:
            fields = ("pipeline_pending",) if self.pending is not None else ()
            return fields, (OutputReadback(PREFILL_ROWS if self.shared_prompt else "pipeline_out_" + name),)
        return ("pipeline_in_" + name,), ()

    def publish(self, prefix, committed, delta):
        # The next attention step consumes ADD before it mixes the score.
        # Round once to BF16 at that same point, including a partial block.
        self.data[:, :self.blocks].copy_(committed[:, :self.blocks])
        self.data[:, self.blocks].copy_((prefix.float() + delta.float()).to(torch.bfloat16))

    def residual_input(self):
        """Continue the same ADD kernel as a local decoder with a zero prefix.

        The sender already rounded the sum to BF16. Changing the kernel
        specialization at a four-block boundary can reorder the following
        FP32 score reduction even with an identical running sum.
        """
        from ..kimi3.residual import ADD

        return self.data[:, self.blocks].contiguous(), ADD

    def receive_blocks(self, committed):
        committed[:, :self.blocks].copy_(self.data[:, :self.blocks])
