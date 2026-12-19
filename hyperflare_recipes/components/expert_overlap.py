# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture shared-expert MLPs beside routing and routed-expert execution."""

import itertools
import weakref
from dataclasses import dataclass
from functools import partial

import torch

from hyperflare_recipes.components.dense_epilogues import (
    allocate_mxfp8_activation_bases,
    is_fused_swiglu_down_plan,
    mxfp8_bases_from_byte_buffer,
    run_fused_swiglu_down,
)
from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.linear import QuantizedProjection
from hyperflare_recipes.components.stream_fork import (
    StreamFork,
    cuda_work_quarantined,
    quarantine_cuda_work,
    retire_forward_abort,
)
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer


def _run_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                       workspace, plans, activation, limit, round_silu, auxiliary,
                       encoded, encoding_offsets, quantizers, prequant_up=None):
    from hyperflare_recipes.components.sm103_projection import bf16_out, packed_out_workspace

    def project(value, index, output):
        bases = encoded[encoding_offsets[index]:encoding_offsets[index + 1]]
        if index == 0 and prequant_up is not None:
            from b12x import gemm
            from b12x.preparation.types import plan_from_handle

            gemm.mxfp8_mm_bases(prequant_up[0], prequant_up[1], weights[index], scales[index],
                               output, workspace, plan=plan_from_handle(plans[index]))
            return
        if quantizers[index] > 0:
            from b12x import gemm
            from b12x.quantization import mxfp8
            from b12x.preparation.types import plan_from_handle

            mxfp8.quantize_dense_rows(value, *bases, plan=plan_from_handle(quantizers[index]))
            gemm.mxfp8_mm_bases(bases[0], bases[2], weights[index], scales[index],
                               output, workspace, plan=plan_from_handle(plans[index]))
            return
        if scales[index] is None:
            from b12x.preparation.types import plan_from_handle
            from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
            from hyperflare_recipes.components.sm103_projection import DENSE_COMPONENT, _dense_out_workspace

            if (plan_from_handle(plans[index]).component_id == DENSE_COMPONENT
                    and workspace.numel() >= DEFAULT_WORKSPACE_SIZE):
                _dense_out_workspace(value, weights[index], output, workspace, plans[index])
            else:
                bf16_out(value, weights[index], output, plans[index])
        elif scale_kinds[index] == 3 and bases:
            from hyperflare_recipes.components.block_fp8 import _project_out, _quantize_out

            _quantize_out(value, bases[0], bases[1])
            activation_scales_local = bases[1]
            weight_scales = scales[index]
            if len(bases) == 4:
                bases[2].copy_(activation_scales_local.T)
                bases[3].copy_(weight_scales.T)
                activation_scales_local = bases[2]
                weight_scales = bases[3]
            _project_out(bases[0], activation_scales_local, weights[index], weight_scales,
                         output, workspace, plans[index])
        elif scale_kinds[index] == 3:
            from b12x.preparation.types import plan_from_handle
            from hyperflare_recipes.components.block_fp8 import _project

            output.copy_(_project(value, weights[index], scales[index], plan_from_handle(plans[index])))
        else:
            packed_out_workspace(
                value, weights[index], scales[index], gains[index], activation_scales[index], output,
                workspace, ("none", "multiplier", "reciprocal")[scale_kinds[index]], None, plans[index], "any")

    gate_up, intermediate, projected = outputs[:3]
    fused_down = is_fused_swiglu_down_plan(plans[1])
    if not fused_down and plans[-1] == 0:
        raise ValueError("missing shared-expert activation plan")
    project(source, 0, gate_up)
    if fused_down:
        bases = encoded[encoding_offsets[1]:encoding_offsets[2]]
        run_fused_swiglu_down(
            gate_up, bases[0], bases[1], bases[2], weights[1], scales[1],
            projected, plans[1], stream=auxiliary,
        )
    else:
        if activation == "relu2":
            torch.ops.b12x.hyperconnection_relu2(gate_up, intermediate, plans[-1])
        else:
            torch.ops.b12x.hyperconnection_swiglu(gate_up, intermediate, limit, round_silu, plans[-1])
        project(intermediate, 1, projected)
    if len(weights) == 3:
        project(source, 2, outputs[3])


# A stream and its plans can be shared by several layers. Bind a distinct
# owner at runtime so cached forwards retain the executing rank's resources.
_SHARED_HANDLES = itertools.count(1)
_SHARED_OWNERS = weakref.WeakValueDictionary()
_PENDING_SHARED_WORK: dict[int, tuple[StreamFork, int]] = {}


def _abort_shared(handle, error):
    retire_forward_abort(_abort_shared, handle)
    work, _ = _PENDING_SHARED_WORK[handle]
    if work.drain_after_abort(error, "shared expert"):
        del _PENDING_SHARED_WORK[handle]


@torch.library.custom_op("flare::start_shared_expert", mutates_args=("outputs", "workspace", "encoded"))
def _start_shared_expert(
    source: torch.Tensor, weights: list[torch.Tensor],
    scales: list[torch.Tensor | None], gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int], outputs: list[torch.Tensor], workspace: torch.Tensor,
    plans: list[int], activation: str, limit: float, round_silu: bool, auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor], encoding_offsets: list[int], quantizers: list[int], handle: int,
) -> None:
    work = StreamFork(source.device, auxiliary_stream, _SHARED_OWNERS[handle], source,
                      weights, scales, gains, activation_scales, outputs, workspace, encoded)
    pending = (work, launch_order)
    if _PENDING_SHARED_WORK.setdefault(handle, pending) is not pending:
        raise RuntimeError("shared expert already has pending work")
    with work.submit(_abort_shared, handle, launch=not launch_order) as auxiliary:
        if not launch_order:
            _run_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                               workspace, plans, activation, limit, round_silu, auxiliary,
                               encoded, encoding_offsets, quantizers)


@_start_shared_expert.register_fake
def _fake_start_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                             workspace, plans, activation, limit, round_silu, auxiliary_stream, launch_order,
                             encoded, encoding_offsets, quantizers, handle):
    pass


@torch.library.custom_op("flare::join_shared_expert", mutates_args=("outputs", "workspace", "encoded"))
def _join_shared_expert(
    source: torch.Tensor, routed: torch.Tensor, weights: list[torch.Tensor],
    scales: list[torch.Tensor | None], gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int], outputs: list[torch.Tensor], workspace: torch.Tensor,
    plans: list[int], activation: str, limit: float, round_silu: bool, auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor], encoding_offsets: list[int], quantizers: list[int], handle: int,
) -> None:
    if handle not in _PENDING_SHARED_WORK:
        raise RuntimeError("shared expert has no pending work")
    work, expected_order = _PENDING_SHARED_WORK[handle]
    try:
        main, auxiliary = work.streams(source.device, auxiliary_stream)
        if launch_order != expected_order:
            raise RuntimeError("shared expert launch order changed before join")
        if launch_order:
            # Lowering can reconstruct fresh views for the deferred dispatch.
            work.owners += (source, weights, scales, gains, activation_scales, outputs, workspace, encoded)
            with work.submit(_abort_shared, handle, start=False):
                _run_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                                   workspace, plans, activation, limit, round_silu, auxiliary,
                                   encoded, encoding_offsets, quantizers)
        main.wait_stream(auxiliary)
    except BaseException as error:
        # A failed submission already ran the abort. Never retry a failed join.
        if handle in _PENDING_SHARED_WORK and not cuda_work_quarantined():
            quarantine_cuda_work(work)
            retire_forward_abort(_abort_shared, handle)
            error.add_note("shared expert join failed; process quarantined until exit")
        raise
    retire_forward_abort(_abort_shared, handle)
    del _PENDING_SHARED_WORK[handle]


@_join_shared_expert.register_fake
def _fake_join_shared_expert(source, routed, weights, scales, gains, activation_scales, scale_kinds, outputs,
                            workspace, plans, activation, limit, round_silu, auxiliary_stream, launch_order,
                            encoded, encoding_offsets, quantizers, handle):
    pass


@torch.library.custom_op("flare::start_shared_expert_prequant", mutates_args=("outputs", "workspace", "encoded"))
def _start_shared_expert_prequant(
    source: torch.Tensor, up_values: torch.Tensor, up_scale_mma: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None], gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int], outputs: list[torch.Tensor], workspace: torch.Tensor,
    plans: list[int], activation: str, limit: float, round_silu: bool, auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor], encoding_offsets: list[int], quantizers: list[int], handle: int,
) -> None:
    work = StreamFork(source.device, auxiliary_stream, _SHARED_OWNERS[handle], source,
                      up_values, up_scale_mma, weights, scales, gains, activation_scales,
                      outputs, workspace, encoded)
    pending = (work, launch_order)
    if _PENDING_SHARED_WORK.setdefault(handle, pending) is not pending:
        raise RuntimeError("shared expert already has pending work")
    with work.submit(_abort_shared, handle, launch=not launch_order) as auxiliary:
        if not launch_order:
            _run_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                               workspace, plans, activation, limit, round_silu, auxiliary,
                               encoded, encoding_offsets, quantizers,
                               prequant_up=(up_values, up_scale_mma))


@_start_shared_expert_prequant.register_fake
def _fake_start_shared_expert_prequant(
    source, up_values, up_scale_mma, weights, scales, gains, activation_scales, scale_kinds, outputs,
    workspace, plans, activation, limit, round_silu, auxiliary_stream, launch_order,
    encoded, encoding_offsets, quantizers, handle,
):
    pass


@torch.library.custom_op("flare::join_shared_expert_prequant", mutates_args=("outputs", "workspace", "encoded"))
def _join_shared_expert_prequant(
    source: torch.Tensor, up_values: torch.Tensor, up_scale_mma: torch.Tensor,
    routed: torch.Tensor, weights: list[torch.Tensor],
    scales: list[torch.Tensor | None], gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int], outputs: list[torch.Tensor], workspace: torch.Tensor,
    plans: list[int], activation: str, limit: float, round_silu: bool, auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor], encoding_offsets: list[int], quantizers: list[int], handle: int,
) -> None:
    if handle not in _PENDING_SHARED_WORK:
        raise RuntimeError("shared expert has no pending work")
    work, expected_order = _PENDING_SHARED_WORK[handle]
    try:
        main, auxiliary = work.streams(source.device, auxiliary_stream)
        if launch_order != expected_order:
            raise RuntimeError("shared expert launch order changed before join")
        if launch_order:
            work.owners += (source, up_values, up_scale_mma, weights, scales, gains,
                            activation_scales, outputs, workspace, encoded)
            with work.submit(_abort_shared, handle, start=False):
                _run_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                                   workspace, plans, activation, limit, round_silu, auxiliary,
                                   encoded, encoding_offsets, quantizers,
                                   prequant_up=(up_values, up_scale_mma))
        main.wait_stream(auxiliary)
    except BaseException as error:
        if handle in _PENDING_SHARED_WORK and not cuda_work_quarantined():
            quarantine_cuda_work(work)
            retire_forward_abort(_abort_shared, handle)
            error.add_note("shared expert join failed; process quarantined until exit")
        raise
    retire_forward_abort(_abort_shared, handle)
    del _PENDING_SHARED_WORK[handle]


@_join_shared_expert_prequant.register_fake
def _fake_join_shared_expert_prequant(
    source, up_values, up_scale_mma, routed, weights, scales, gains, activation_scales, scale_kinds, outputs,
    workspace, plans, activation, limit, round_silu, auxiliary_stream, launch_order,
    encoded, encoding_offsets, quantizers, handle,
):
    pass


@dataclass(frozen=True)
class PendingSharedExpert:
    source: torch.Tensor
    outputs: list[torch.Tensor]
    workspace: torch.Tensor
    encoded: list[torch.Tensor]
    up_values: torch.Tensor | None = None
    up_scale_mma: torch.Tensor | None = None

    @property
    def gate(self):
        return self.outputs[3] if len(self.outputs) > 3 else None


class ConcurrentSharedExpert:
    """Fork a prepared SwiGLU or ReLU-squared MLP and join before consumption.

    The recipe supplies every plan that can run concurrently on the main stream.
    Main-stream scratch occupies the arena prefix. MLP projections reuse one
    disjoint suffix, sized after autotuning. Explicit mutation operands keep the
    fork, join, and storage lifetimes ordered through forward compilation.
    An optional source projection computes a shared-expert gate on the same fork;
    the recipe applies its activation and combines outputs after ``finish``.
    With ``defer_launch``, ``start`` records the fork and ``finish`` enqueues the
    MLP before joining. The GPU branches still overlap, while main-stream kernels
    precede shared-expert kernels in graph construction order.
    Launch order is a rank-local integer binding during AOT compilation, so
    ranks can retain their configured order while sharing a compiled forward.
    """

    def __init__(self, mlp, *, parallel_plans, session, workspace: ScratchArena,
                 gate_projection=None, defer_launch=False):
        from b12x.gemm.blockscaled import weight_parts as _weight_parts
        from hyperflare_recipes.components.block_fp8 import BlockFP8Projection

        if not isinstance(workspace, ScratchArena) or not parallel_plans:
            raise ValueError("shared-expert overlap requires an arena and concurrent main-stream plans")
        self.activation = getattr(mlp, "activation", "swiglu")
        if self.activation not in ("swiglu", "relu2"):
            raise ValueError("shared-expert overlap requires SwiGLU or ReLU-squared activation")
        self.limit = getattr(mlp, "swiglu_limit", float("inf"))
        self.round_silu = getattr(mlp, "round_silu", True)
        self.mlp, self.parallel_plans, self.arena = mlp, tuple(parallel_plans), workspace
        self.defer_launch = bool(defer_launch)
        self.projections = (mlp.up_projection, mlp.down_projection)
        self.outputs = [mlp.up_projection.output, mlp.intermediate, mlp.down_projection.output]
        if gate_projection is not None:
            self.projections += (gate_projection,)
            self.outputs.append(gate_projection.output)
        self.weights, self.scales, self.gains, self.activation_scales, self.scale_kinds = [], [], [], [], []
        self.bound_encoded = []
        self.encoding_offsets = [0]
        for projection in self.projections:
            if projection.bias is not None:
                raise ValueError("shared-expert overlap requires unbiased projections")
            if getattr(projection, "is_fused_swiglu_down", False):
                values, scales = projection.parts[:2]
                gain, activation_scale, kind = None, None, "none"
                self.bound_encoded.extend(projection.encoded_bases)
            elif isinstance(projection, QuantizedProjection):
                values, scales, gain, fp4 = _weight_parts(projection.weight)
                if scales.dtype == torch.float8_e8m0fnu:
                    scales = scales.view(torch.uint8)
                kind = projection.weight.global_scale_kind if fp4 else "none"
                activation_scale = projection.activation_scale
            elif isinstance(projection, BlockFP8Projection):
                values, scales = projection.weight.values, projection.weight.scales
                gain, activation_scale, kind = None, None, "block_fp8"
            else:
                values, scales, gain, activation_scale, kind = projection.weight, None, None, None, "none"
            self.weights.append(values)
            self.scales.append(scales)
            self.gains.append(gain)
            self.activation_scales.append(activation_scale)
            self.scale_kinds.append(("none", "multiplier", "reciprocal", "block_fp8").index(kind))
            self.encoding_offsets.append(len(self.bound_encoded))
            for main_plan in self.parallel_plans:
                workspace.register_parallel(main_plan, projection.plan)
        activation_handle = 0 if mlp.activation_plan is None else mlp.activation_plan.handle
        self.plans = [projection.plan.handle for projection in self.projections] + [activation_handle]
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        self.handle = next(_SHARED_HANDLES)
        _SHARED_OWNERS[self.handle] = self
        self.quantizers = [0] * len(self.projections)
        self._supports_prequant_up = False
        up = self.projections[0]
        if getattr(up, "encoded", None) is not None and getattr(up, "quantizer_plan", None) is None:
            self._supports_prequant_up = True
            self.weights[0], self.scales[0] = up.parts[:2]
        self.fused_down_layout = None
        register_finalizer(session, partial(self.refresh, self.parallel_plans, workspace), workspace=workspace)

    @property
    def supports_prequant_up(self) -> bool:
        return bool(self._supports_prequant_up)

    def functional(self, *, session):
        """Carry the private branch's local storage explicitly through its join."""
        if self.outputs is not None:
            self.output_layouts = tuple((tuple(t.shape), t.stride(), t.dtype) for t in self.outputs)
            self.outputs = None
            self.bound_encoded = []
            self.mlp.functional(session=session)
            for projection in self.projections:
                projection.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.arena)
        return self

    def _finalize_functional(self):
        from hyperflare_recipes.components.block_fp8 import BlockFP8Projection, _workspace_bytes

        self.encoded_layouts = []
        self.encoding_offsets = [0]
        sizes = []
        for index, projection in enumerate(self.projections):
            if isinstance(projection, BlockFP8Projection):
                shape = self.output_layouts[1 if index == 1 else 0][0]
                rows = shape[0]
                columns = projection.weight.in_features
                self.encoded_layouts.extend((((rows, columns), torch.float8_e4m3fn),
                                            ((rows, columns // 128), torch.float32)))
                if projection.sm103 and rows <= 32:
                    self.encoded_layouts.append(((columns // 128, rows), torch.float32))
                    self.encoded_layouts.append((tuple(projection.weight.scales.T.shape), torch.float32))
                sizes.append(_workspace_bytes(projection.plan))
            elif getattr(projection, "is_fused_swiglu_down", False):
                self.fused_down_layout = (len(self.encoded_layouts), projection.encoded_layout)
                self.encoded_layouts.extend(projection.encoded_layout)
                self.weights[index], self.scales[index] = projection.parts[:2]
                sizes.append(0)
            else:
                layout = getattr(projection, "encoded_layout", None)
                if layout is not None:
                    if projection.quantizer_plan is None:
                        if index != 0:
                            raise ValueError("shared expert overlap requires projection-owned activation encoding")
                        self._supports_prequant_up = True
                        self.weights[index], self.scales[index] = projection.parts[:2]
                    else:
                        self.encoded_layouts.extend(layout)
                        self.quantizers[index] = projection.quantizer_plan.handle
                        self.weights[index], self.scales[index] = projection.parts[:2]
                if getattr(projection, "dense", False):
                    from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE

                    sizes.append(DEFAULT_WORKSPACE_SIZE)
                else:
                    sizes.append(projection.plan.memory_requirements().scratch_nbytes)
            self.encoding_offsets.append(len(self.encoded_layouts))
        self.workspace_nbytes = max(sizes, default=0)
        self.bound_encoded = []
        self.workspace = self.arena = self.mlp = self.parallel_plans = None

    @property
    def defer_launch(self):
        return bool(self.launch_order)

    @defer_launch.setter
    def defer_launch(self, value):
        self.launch_order = int(bool(value))

    def refresh(self, parallel_plans, arena):
        main_bytes = max(plan.memory_requirements().scratch_nbytes for plan in parallel_plans)
        shared_bytes = max(projection.plan.memory_requirements().scratch_nbytes for projection in self.projections)
        _, self.workspace = arena.views(((main_bytes,), torch.uint8), ((shared_bytes,), torch.uint8))
        if self.outputs is not None:
            refreshed = []
            for projection in self.projections:
                if getattr(projection, "is_fused_swiglu_down", False):
                    refreshed.extend(
                        mxfp8_bases_from_byte_buffer(
                            self.workspace, projection.encoded_layout, projection.rows
                        )
                    )
            if refreshed:
                self.bound_encoded = refreshed

    def start(self, source, *, anchors=(), up_encoded_bases=None):
        prequant_up = self.supports_prequant_up
        if prequant_up:
            if up_encoded_bases is None:
                raise ValueError("prequantized shared-expert overlap requires up_encoded_bases")
            if len(up_encoded_bases) == 3:
                up_values, _, up_scale_mma = up_encoded_bases
            elif len(up_encoded_bases) == 2:
                up_values, up_scale_mma = up_encoded_bases
            else:
                raise ValueError("up_encoded_bases must be a 2-tuple or 3-tuple of MXFP8 bases")
        elif up_encoded_bases is not None:
            raise ValueError("up_encoded_bases requires a prequantized shared-expert up projection")
        if self.outputs is None:
            outputs = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                       for shape, stride, dtype in self.output_layouts]
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            encoded = [torch.empty(shape, dtype=dtype, device=source.device) for shape, dtype in self.encoded_layouts]
            fused_down_layout = getattr(self, "fused_down_layout", None)
            if fused_down_layout is not None:
                offset, layout = fused_down_layout
                encoded[offset:offset + 3] = list(
                    allocate_mxfp8_activation_bases(layout, int(source.shape[0]), source.device)
                )
            if prequant_up:
                pending = PendingSharedExpert(
                    source, outputs, workspace, encoded, up_values=up_values, up_scale_mma=up_scale_mma
                )
                _start_shared_expert_prequant(
                    source, up_values, up_scale_mma, self.weights, self.scales, self.gains,
                    self.activation_scales, self.scale_kinds, outputs, workspace, self.plans,
                    self.activation, self.limit, self.round_silu, self.stream_handle, self.launch_order,
                    encoded, self.encoding_offsets, self.quantizers, self.handle,
                )
            else:
                pending = PendingSharedExpert(source, outputs, workspace, encoded)
                _start_shared_expert(source, self.weights, self.scales, self.gains, self.activation_scales,
                    self.scale_kinds, outputs, workspace, self.plans, self.activation, self.limit, self.round_silu,
                    self.stream_handle, self.launch_order, encoded, self.encoding_offsets, self.quantizers, self.handle)
            order_barrier(source, [outputs[2]])
            for anchor in anchors:
                order_barrier(anchor, [outputs[2]])
            return pending
        if prequant_up:
            self._bound_prequant_up = (up_values, up_scale_mma)
            _start_shared_expert_prequant(
                source, up_values, up_scale_mma, self.weights, self.scales, self.gains,
                self.activation_scales, self.scale_kinds, self.outputs, self.workspace, self.plans,
                self.activation, self.limit, self.round_silu, self.stream_handle, self.launch_order,
                self.bound_encoded, self.encoding_offsets, self.quantizers, self.handle,
            )
        else:
            _start_shared_expert(source, self.weights, self.scales, self.gains, self.activation_scales,
                                self.scale_kinds, self.outputs, self.workspace, self.plans, self.activation, self.limit,
                                self.round_silu, self.stream_handle, self.launch_order,
                                self.bound_encoded, self.encoding_offsets, self.quantizers, self.handle)
        order_barrier(source, [self.outputs[2]])
        for anchor in anchors:
            order_barrier(anchor, [self.outputs[2]])

    def finish(self, source, routed):
        from hyperflare_recipes.components.collectives import WeightedGroupSource

        if isinstance(routed, WeightedGroupSource):
            routed = routed.values
        if self.outputs is None:
            pending = source
            if pending.up_values is not None:
                _join_shared_expert_prequant(
                    pending.source, pending.up_values, pending.up_scale_mma, routed,
                    self.weights, self.scales, self.gains, self.activation_scales,
                    self.scale_kinds, pending.outputs, pending.workspace, self.plans, self.activation,
                    self.limit, self.round_silu, self.stream_handle, self.launch_order,
                    pending.encoded, self.encoding_offsets, self.quantizers, self.handle,
                )
            else:
                _join_shared_expert(pending.source, routed, self.weights, self.scales, self.gains, self.activation_scales,
                    self.scale_kinds, pending.outputs, pending.workspace, self.plans, self.activation,
                    self.limit, self.round_silu, self.stream_handle, self.launch_order,
                    pending.encoded, self.encoding_offsets, self.quantizers, self.handle)
            return pending.outputs[2]
        if self.supports_prequant_up:
            up_values, up_scale_mma = self._bound_prequant_up
            _join_shared_expert_prequant(
                source, up_values, up_scale_mma, routed,
                self.weights, self.scales, self.gains, self.activation_scales,
                self.scale_kinds, self.outputs, self.workspace, self.plans, self.activation, self.limit,
                self.round_silu, self.stream_handle, self.launch_order,
                self.bound_encoded, self.encoding_offsets, self.quantizers, self.handle,
            )
        else:
            _join_shared_expert(source, routed, self.weights, self.scales, self.gains, self.activation_scales,
                               self.scale_kinds, self.outputs, self.workspace, self.plans, self.activation, self.limit,
                               self.round_silu, self.stream_handle, self.launch_order,
                               self.bound_encoded, self.encoding_offsets, self.quantizers, self.handle)
        return self.mlp.down_projection.output

