# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local persistent Ling-3.3-Flash state and invocation-local text/3D-MRoPE metadata."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.recurrent import DeltaMetadata, DeltaState

from .config import SUPPORTED_WORLD_SIZES
from .indexer import IndexMetadata
from .mla import MLAState


@dataclass(frozen=True)
class DecoderState:
    layers: tuple[DeltaState | MLAState, ...]

    @classmethod
    def allocate(cls, layer_types, world_size: int, slots: int, pages: int, device) -> DecoderState:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(f"Ling-3.3-Flash state requires TP world size in {SUPPORTED_WORLD_SIZES}, got {world_size}")
        heads = 64 // world_size
        layers: list[DeltaState | MLAState] = []
        for kind in layer_types:
            if kind == "linear_attention":
                layers.append(DeltaState.allocate(slots, device, heads=heads, channels=3 * heads * 128))
            elif kind == "indexed_attention":
                layers.append(MLAState.allocate(pages, slots, device))
            else:
                raise ValueError(f"unsupported Ling-3.3-Flash attention layer type: {kind!r}")
        return cls(tuple(layers))

    def named_tensors(self):
        for index, state in enumerate(self.layers):
            if isinstance(state, DeltaState):
                values = {"convolution": state.convolution, "recurrent": state.recurrent}
            else:
                values = {
                    "latent_cache": state.cache,
                    "index_cache": state.index.cache,
                    "index_tail": state.index.tail,
                }
                if state.index.tail_positions is not None:
                    values["index_tail_positions"] = state.index.tail_positions
            for name, value in values.items():
                yield f"layer{index}.{name}", value

    def clear_for_preparation(self) -> None:
        for _, tensor in self.named_tensors():
            tensor.zero_()


@dataclass(frozen=True)
class DecoderMetadata:
    token_ids: torch.Tensor
    sample_indices: torch.Tensor
    recurrent: DeltaMetadata
    indexed: IndexMetadata

    @classmethod
    def allocate(
        cls,
        tokens: int,
        sequences: int,
        blocks: int,
        device,
        *,
        samples: int | None = None,
        verification_columns: int = 1,
    ) -> DecoderMetadata:
        recurrent = DeltaMetadata.allocate(sequences, device, verification_columns=verification_columns)
        indexed = IndexMetadata.allocate(tokens, sequences, blocks, device)
        return cls(
            token_ids=torch.zeros(tokens, dtype=torch.int64, device=device),
            sample_indices=torch.zeros(sequences if samples is None else samples, dtype=torch.int64, device=device),
            recurrent=recurrent,
            indexed=indexed,
        )
