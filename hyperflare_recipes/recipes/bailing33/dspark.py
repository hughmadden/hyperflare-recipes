# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 2 DSpark draft scaffold for ``inclusionAI/Ling-3.3-flash-dspark`` (off by default in Wave 1).

Architecture:
- Target conditioning: concatenates target hidden taps from layers ``[55, 63, 71]``
  (``3 x 4096 = 12288``) -> ``target_proj`` (``12288 -> 4096``) -> ``target_norm``.
- 3 decoder layers: SWA-2048 MLA (``q_lora_rank=1536, kv_lora_rank=512, qk_nope=128,
  qk_rope=64, v=128`` + head-wise sigmoid ``g_proj``) + 128E top-4 MoE + 1 shared expert.
- Output heads: ``final_layernorm`` -> rank-256 Markov head (``markov_w1`` / ``markov_w2``)
  + pre-norm confidence head (``confidence_head.proj``) over block size 5 (``mask_token_id=156894``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .dspark_config import BailingDSparkConfig
from .dspark_weights import BailingDSparkWeights


@dataclass(frozen=True)
class DSparkDraftOutput:
    """Outputs produced by one DSpark draft block step (block_size=5)."""

    hidden: torch.Tensor
    markov_hidden: torch.Tensor
    confidence_logits: torch.Tensor


class PreparedBailingDSpark:
    """Wave 2 scaffold for Ling-3.3-Flash DSpark speculative drafting.

    In Wave 1, ``--speculative-method dspark`` is disabled by default until silicon
    qualification of the 3-layer SWA-2048 MLA + 128E BF16/NVFP4 draft graph completes.
    The conditioning, Markov head, and confidence head math is wired here so Wave 2
    reuses the exact contract and target tap points ``[55, 63, 71]``.
    """

    def __init__(self, weights: BailingDSparkWeights, *, eps: float = 1e-6):
        self.weights = weights
        self.config: BailingDSparkConfig = weights.config
        self.eps = float(eps)

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return self.config.target_layer_ids

    @property
    def block_size(self) -> int:
        return self.config.block_size

    @property
    def mask_token_id(self) -> int:
        return self.config.mask_token_id

    def project_target_taps(self, tapped_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Fuse the 3 target hidden taps ``[55, 63, 71]`` via ``target_proj`` + RMSNorm ``target_norm``."""
        if len(tapped_states) != len(self.config.target_layer_ids):
            raise ValueError(
                f"Ling-3.3-Flash DSpark expects {len(self.config.target_layer_ids)} target taps "
                f"{self.config.target_layer_ids}, got {len(tapped_states)}"
            )
        concat = torch.cat(tapped_states, dim=-1)
        projected = F.linear(concat, self.weights.target_proj)
        return F.rms_norm(projected, (projected.shape[-1],), self.weights.target_norm, self.eps)

    def apply_heads(self, hidden: torch.Tensor) -> DSparkDraftOutput:
        """Apply ``final_layernorm``, rank-256 Markov head, and pre-norm confidence head."""
        normed = F.rms_norm(hidden, (hidden.shape[-1],), self.weights.final_layernorm, self.eps)
        markov_mid = F.linear(normed, self.weights.markov_w1)
        markov_hidden = normed + F.linear(markov_mid, self.weights.markov_w2)
        confidence_source = markov_hidden if self.config.raw["confidence_head_with_markov"] else normed
        confidence_logits = F.linear(
            confidence_source, self.weights.confidence_weight, self.weights.confidence_bias
        )
        return DSparkDraftOutput(
            hidden=normed,
            markov_hidden=markov_hidden,
            confidence_logits=confidence_logits,
        )
