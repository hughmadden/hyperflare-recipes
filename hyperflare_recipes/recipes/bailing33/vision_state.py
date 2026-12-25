# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-Flash vision patch uploads and generation-scoped feature publication (WIDTH=4096)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.vision_delivery import PreparedFeaturePublication

from .vision import VISION_PATCH_FEATURES, TEXT_HIDDEN, VisionMetadata

FEATURES = 16384
WIDTH = TEXT_HIDDEN  # 4096
PATCH_CAPACITIES: tuple[int, ...] = (256, 1024, 4096, 16384)
MAX_PATCHES = max(PATCH_CAPACITIES)


@dataclass(frozen=True)
class VisionInputs:
    """Host-uploaded vision tensors matching ``BAILING_IMAGE_SPEC`` (patch_size=16, pos_embed=48x48)."""

    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device) -> VisionInputs:
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            vision_pixel_values=zeros((MAX_PATCHES, VISION_PATCH_FEATURES), torch.float32),
            vision_interpolation_indices=zeros((MAX_PATCHES, 4), torch.int64),
            vision_interpolation_weights=zeros((MAX_PATCHES, 4), torch.float32),
            vision_position_ids=zeros((MAX_PATCHES, 2), torch.int64),
            vision_cu_seqlens=zeros(2, torch.int32),
            vision_num_patches=zeros(1, torch.int32),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=zeros(1, torch.int64),
            vision_feature_offset=zeros(1, torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedVisionGeneration:
    """Validate uploaded vision patches, execute the 27L encoder + linear_proj, and publish features."""

    def __init__(self, encoder, inputs: VisionInputs, state, completion, frame, sequence):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self):
        return self.forward()

    def forward(self):
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // 4
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        interp_idx = i.vision_interpolation_indices[:capacity]
        interp_w = i.vision_interpolation_weights[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((interp_idx >= 0) & (interp_idx < 2304))).all()
        valid &= (~live[:, None] | ((interp_w >= 0.0) & (interp_w <= 1.0))).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < MAX_PATCHES))).all()
        errors = (~valid).to(torch.int32)
        metadata = VisionMetadata(
            interpolation_indices=torch.where(valid & live[:, None], interp_idx, 0),
            interpolation_weights=torch.where(valid & live[:, None], interp_w, 0.0),
            position_ids=torch.where(valid & live[:, None], positions, 0),
            cu_seqlens=torch.where(valid, i.vision_cu_seqlens, 0),
            num_patches=torch.where(valid, count, 0),
        )
        output = e(torch.where(valid & live[:, None], pixels, 0.0).to(torch.bfloat16), metadata)
        feature_live = torch.arange(capacity // 4, device=count.device) < features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, metadata.num_patches // 4, errors)
        return output, errors
