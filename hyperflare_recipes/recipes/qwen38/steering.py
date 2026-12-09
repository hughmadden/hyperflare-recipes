# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared rank-2 attention-output steering constants for Qwen decoder layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re

import torch

from hyperflare_recipes.components.steering import load_sidecar_layers, project_subspace_steering
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

DEFAULT_HIDDEN_SIZE = 2560
SUBSPACE_RANK = 2
_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(strength|basis)$")


@weight_container(("basis",))
@dataclass(frozen=True)
class LayerSteering:
    strength: float
    basis: torch.Tensor


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecar:
    layers: Mapping[int, LayerSteering]
    sha256: bytes

    @property
    def allocated_bytes(self) -> int:
        return sum(layer.basis.numel() * layer.basis.element_size() for layer in self.layers.values())

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
    ) -> SteeringSidecar:
        any_effective = False

        def _validate_layer(layer: int, tensors: dict[str, torch.Tensor]) -> LayerSteering:
            nonlocal any_effective
            prefix = f"layers.{layer}"
            strength_t = tensors[f"{prefix}.strength"]
            basis_t = tensors[f"{prefix}.basis"]
            if strength_t.dtype != torch.float32 or strength_t.shape != torch.Size([]):
                raise ValueError(f"{prefix}.strength must be a scalar FP32 tensor")
            if basis_t.dtype not in (torch.float32, torch.bfloat16) or basis_t.shape != (SUBSPACE_RANK, hidden_size):
                raise ValueError(f"{prefix}.basis must be FP32/BF16[{SUBSPACE_RANK}, {hidden_size}]")
            strength = float(strength_t.item())
            basis_fp32 = basis_t.float()
            if not math.isfinite(strength) or strength < 0.0 or not bool(torch.isfinite(basis_fp32).all()):
                raise ValueError(f"{prefix} contains non-finite or negative-strength steering values")
            nonzero_rows = 0
            for r in range(SUBSPACE_RANK):
                row_norm = float(basis_fp32[r].norm().item())
                if row_norm > 0.0:
                    if abs(row_norm - 1.0) >= 2e-3:
                        raise ValueError(f"{prefix}.basis[{r}] must be zero or unit-norm (got {row_norm})")
                    nonzero_rows += 1
            if strength > 0.0 and nonzero_rows == 0:
                raise ValueError(f"{prefix} has positive strength ({strength}) with an all-zero basis")
            if strength > 0.0 and nonzero_rows > 0:
                any_effective = True
            dot = float((basis_fp32[0] @ basis_fp32[1]).abs().item())
            if dot >= 2e-3:
                raise ValueError(f"{prefix}.basis rows must be orthogonal (got |dot|={dot})")
            basis_dev = persistent_copy(basis_fp32.to(device=device, non_blocking=False).contiguous())
            record_numeric_tensor(basis_dev)
            return LayerSteering(strength=strength, basis=basis_dev)

        layers, digest = load_sidecar_layers(
            path,
            _KEY_RE,
            ("strength", "basis"),
            _validate_layer,
            label="Qwen",
            layer_count=layer_count,
        )
        if not any_effective:
            raise ValueError("Qwen steering sidecar must contain at least one positive-strength layer with a unit basis")
        return cls(layers, digest)


def steer_attention(
    output: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor
) -> torch.Tensor:
    """Apply scaled rank-2 subspace removal to replicated attention output.

    Operates exclusively on the post-AllReduce replicated ``[tokens, hidden_size]``
    attention output before hyper-connection residual injection, so steering is
    algebraically invariant to ``shard_hyperconnections`` across TP1, TP2, and TP4
    (``hc_lowrank // world_size``) and bit-identical when ``steering_scale == 0.0``.
    """
    if output.shape[-1] != steering.basis.shape[-1]:
        raise ValueError(
            f"steer_attention requires replicated hidden width {steering.basis.shape[-1]}, "
            f"got {output.shape[-1]}"
        )
    return project_subspace_steering(output, steering.basis, steering.strength, token_scale)
