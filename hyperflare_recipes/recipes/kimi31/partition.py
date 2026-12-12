# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Preserve Kimi attention residuals when contiguous layer ranges run on separate TP groups."""

from dataclasses import dataclass

import torch

from ignition.preparation.execution import OutputReadback
from .exlr8_snapshot import RECEIVE_STAGES, SEND_STAGES, STAGES


@dataclass(frozen=True)
class Boundary:
    """One BF16 vector per committed block followed by the running sum."""

    send: bool
    first_layer: int
    blocks: int
    data: torch.Tensor
    pending: torch.Tensor | None

    @classmethod
    def allocate(cls, text, buffers, name, mode, rows, tokens, requests):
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
        field = ("pipeline_out_" if send else "pipeline_in_") + name
        device = requests.pending_token.device
        data = torch.zeros((rows, (tokens // rows) * (blocks + 1) * text["hidden_size"]),
                           device=device, dtype=torch.bfloat16)
        buffers[field] = data
        pending = None
        if send and mode == "decode":
            if "pipeline_pending" not in buffers:
                buffers["pipeline_pending"] = torch.full_like(requests.pending_token, -1)
            pending = buffers["pipeline_pending"]
        return cls(send, first, blocks, data.view(tokens, blocks + 1, text["hidden_size"]), pending)

    def bindings(self, name):
        if self.send:
            fields = ("pipeline_pending",) if self.pending is not None else ()
            return fields, (OutputReadback("pipeline_out_" + name),)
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
