# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Reusable per-request low-rank runtime overlay buffers and prepared hooks.

An exported core that enables runtime overlays reserves three zero-initialized,
unstored device buffers (taking zero bytes on disk inside ``model.safetensors``):

- ``runtime_overlay_meta``:   ``int32[max_overlays, NUM_SITES, num_layers, 4]``
  storing ``(a_offset, b_offset, rank, c_offset_plus1)`` per ``(overlay, site, layer)``.
- ``runtime_overlay_scales``: ``float32[max_overlays, NUM_SITES, num_layers]``
  storing per-layer scalar ``alpha``.
- ``runtime_overlay_pool``:   ``float32[pool_vectors, hidden_size]``
  storing shared FP32 direction/diagonal vectors.

Requests select an active overlay slot via the declared ``overlay_slot`` FP32
core parameter (``0.0`` = stock base model, ``1.0..max_overlays`` = loaded
runtime overlay). Helios populates the three device buffers once at ``flare run``
startup via ``--overlay <served-name>=<path>`` without re-exporting the core.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

SITE_WO_B = 0
SITE_SHARED_W2 = 1
SITE_RESIDUAL_4STREAM = 2
NUM_SITES = 3

OVERLAY_SLOT_PARAMETER = "overlay_slot"
OVERLAY_META_BUFFER = "runtime_overlay_meta"
OVERLAY_SCALES_BUFFER = "runtime_overlay_scales"
OVERLAY_POOL_BUFFER = "runtime_overlay_pool"
DEFAULT_POOL_VECTORS = 512
DEFAULT_MAX_RANK = 16


def overlay_state_bytes(
    max_overlays: int,
    num_layers: int,
    hidden_size: int,
    *,
    pool_vectors: int = DEFAULT_POOL_VECTORS,
    num_sites: int = NUM_SITES,
) -> int:
    """Device bytes reserved per rank for runtime overlay tables and vector pool."""
    if max_overlays <= 0:
        return 0
    meta_bytes = max_overlays * num_sites * num_layers * 4 * 4
    scales_bytes = max_overlays * num_sites * num_layers * 4
    pool_bytes = pool_vectors * hidden_size * 4
    return meta_bytes + scales_bytes + pool_bytes


@dataclass(frozen=True)
class RuntimeOverlayState:
    max_overlays: int
    num_layers: int
    hidden_size: int
    pool_vectors: int
    num_sites: int
    slot: torch.Tensor
    meta: torch.Tensor
    scales: torch.Tensor
    pool: torch.Tensor

    @classmethod
    def allocate(
        cls,
        *,
        max_overlays: int,
        num_layers: int,
        hidden_size: int,
        request_capacity: int,
        device,
        pool_vectors: int = DEFAULT_POOL_VECTORS,
        num_sites: int = NUM_SITES,
    ) -> RuntimeOverlayState:
        import torch

        if type(max_overlays) is not int or not 1 <= max_overlays <= 16:
            raise ValueError("max_overlays must be an integer in [1, 16]")
        if type(pool_vectors) is not int or not 1 <= pool_vectors <= 4096:
            raise ValueError("overlay_pool_vectors must be an integer in [1, 4096]")
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        if type(hidden_size) is not int or hidden_size < 4 or hidden_size % 4:
            raise ValueError("hidden_size must be a positive multiple of four")
        if type(request_capacity) is not int or request_capacity < 1:
            raise ValueError("request_capacity must be a positive integer")
        return cls(
            max_overlays=max_overlays,
            num_layers=num_layers,
            hidden_size=hidden_size,
            pool_vectors=pool_vectors,
            num_sites=num_sites,
            slot=torch.zeros(request_capacity, dtype=torch.float32, device=device),
            meta=torch.zeros((max_overlays, num_sites, num_layers, 4), dtype=torch.int32, device=device),
            scales=torch.zeros((max_overlays, num_sites, num_layers), dtype=torch.float32, device=device),
            pool=torch.zeros((pool_vectors, hidden_size), dtype=torch.float32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            OVERLAY_SLOT_PARAMETER: self.slot,
            OVERLAY_META_BUFFER: self.meta,
            OVERLAY_SCALES_BUFFER: self.scales,
            OVERLAY_POOL_BUFFER: self.pool,
        }

    def zero_ranges(self):
        """Omit overlay tables from on-disk weight storage; Helios populates them at serve time."""
        from ignition.preparation.disposable import storage_ranges

        return storage_ranges([self.meta, self.scales, self.pool])

    def core_parameters(self) -> tuple[dict, ...]:
        from ignition.preparation import contract as c

        return (
            c.core_parameter(
                OVERLAY_SLOT_PARAMETER,
                0.0,
                minimum=0.0,
                maximum=float(self.max_overlays),
            ),
        )

    def input_binding(self) -> dict:
        from ignition.preparation import contract as c
        from ignition.preparation import runtime_core_pb2 as p

        return c.binding(
            OVERLAY_SLOT_PARAMETER,
            p.CORE_PARAMETER,
            p.SUBMISSION_ROW,
            parameter=OVERLAY_SLOT_PARAMETER,
        )


class PreparedOverlayProjection:
    """Prepared per-layer low-rank projection hook backed by ``b12x.norm.overlay_project``."""

    def __init__(
        self,
        sample_x: torch.Tensor,
        sample_requests: torch.Tensor,
        state: RuntimeOverlayState,
        *,
        site: int,
        layer: int,
        session,
        name: str,
        max_rank: int = DEFAULT_MAX_RANK,
        single_request: bool = False,
    ):
        from b12x.norm import overlay_project
        from b12x.preparation import PreparedCall
        from ignition.preparation.tuning import declare

        self._overlay_project = overlay_project
        self.state = state
        self.site = int(site)
        self.layer = int(layer)
        self.single_request = bool(single_request)
        query = overlay_project.query_from_call(
            sample_x,
            sample_requests,
            state.slot,
            state.meta,
            state.scales,
            state.pool,
            site=self.site,
            layer=self.layer,
            max_rank=max_rank,
            single_request=self.single_request,
        )
        self.plan = overlay_project.plan(query, device=sample_x.device)
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda prepared_state: PreparedCall(
                        run=lambda: prepared_state.run(
                            sample_x,
                            sample_requests,
                            state.slot,
                            state.meta,
                            state.scales,
                            state.pool,
                            site=self.site,
                            layer=self.layer,
                        ),
                        output=sample_x,
                    ),
                ),
            ),
        )

    def functional(self):
        return self

    def __call__(self, x: torch.Tensor, requests: torch.Tensor) -> torch.Tensor:
        return self._overlay_project.run(
            x,
            requests,
            self.state.slot,
            self.state.meta,
            self.state.scales,
            self.state.pool,
            site=self.site,
            layer=self.layer,
            plan=self.plan,
        )
