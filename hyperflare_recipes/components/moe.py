# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared expert routing and packed expert execution with caller-owned storage."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import torch
from b12x.moe import fused_moe
from b12x.moe.fused_moe.workloads import TUNING_WORKLOAD_VERSION
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

from hyperflare_recipes.fixtures import fused_moe as moe_fixtures
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer


def _prepare_scale_expansion(state, *, ids, experts, workspace, route_expert_map=None, slot_to_expert=None):
    call = moe_fixtures.scale_expansion_call(state, ids=torch.zeros_like(ids), experts=experts,
        route_expert_map=route_expert_map, slot_to_expert=slot_to_expert)
    return replace(call, owners=prime_owners(workspace, *call.owners))


@dataclass(frozen=True)
class RouterScratch:
    """Caller-owned selected logits, expert IDs, and FP32 route weights."""

    selected_logits: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, experts: int, top_k: int, buffers=None) -> RouterScratch:
        if (any(type(value) is not int or value <= 0 for value in (tokens, experts, top_k))
                or top_k > experts or experts > 1024):
            raise ValueError("router requires positive integer dimensions and top_k <= experts <= 1024")
        def zeros(dtype):
            return (torch.zeros((tokens, top_k), dtype=dtype, device=device) if buffers is None
                    else buffers.zeros((tokens, top_k), dtype))
        return cls(zeros(torch.float32), zeros(torch.int32), zeros(torch.float32).fill_(1 / top_k))

    def rows(self, tokens: int) -> RouterScratch:
        if type(tokens) is not int or not 0 < tokens <= self.ids.shape[0]:
            raise ValueError("router rows exceed scratch capacity")
        return RouterScratch(*(getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


ROUTE_PACK_BYTES = 16


@dataclass(frozen=True)
class RouteRecord:
    """One row-interleaved record of selected expert IDs and FP32 route-weight bits."""

    words: torch.Tensor

    @classmethod
    def _validate_geometry(cls, rows: int, top_k: int) -> None:
        if type(rows) is not int or type(top_k) is not int or rows <= 0 or top_k <= 0 or 8 * top_k % ROUTE_PACK_BYTES:
            raise ValueError("a route record needs positive rows and a row of whole 16-byte packs")

    @classmethod
    def allocate(cls, rows: int, top_k: int, device, *, buffers=None) -> RouteRecord:
        cls._validate_geometry(rows, top_k)
        def zeros():
            return (torch.zeros((rows, 2 * top_k), dtype=torch.int32, device=device) if buffers is None
                    else buffers.zeros((rows, 2 * top_k), torch.int32))
        return cls(zeros())

    @classmethod
    def empty(cls, rows: int, top_k: int, device) -> RouteRecord:
        cls._validate_geometry(rows, top_k)
        return cls(torch.empty((rows, 2 * top_k), dtype=torch.int32, device=device))

    @property
    def top_k(self) -> int:
        return self.words.shape[1] // 2

    @property
    def packed(self) -> torch.Tensor:
        """The records as the contiguous BF16 rows a shard gather moves."""
        return self.words.view(torch.bfloat16)

    def router_scratch(self, selected_logits: torch.Tensor) -> RouterScratch:
        """The router outputs over this record's ID and weight words."""
        return RouterScratch(selected_logits, self.words[:, :self.top_k],
                             self.words[:, self.top_k:].view(torch.float32))

    def rows(self, count: int) -> RouteRecord:
        if type(count) is not int or not 0 < count <= self.words.shape[0]:
            raise ValueError("route record rows exceed capacity")
        return RouteRecord(self.words[:count])

    def read(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """Copy the records into the contiguous route buffers a consumer reads."""
        ids.copy_(self.words[:, :self.top_k])
        weights.copy_(self.words[:, self.top_k:].view(torch.float32))

    def write(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """Copy the routes a router produced into the records a gather sends."""
        self.words[:, :self.top_k].copy_(ids)
        self.words[:, self.top_k:].view(torch.float32).copy_(weights)


class PreparedRouter:
    """Native top-k routing, FP32 weights, and descending-ID ties.

    Route weights retain the library's FP32 precision without a BF16 roundtrip.
    The fixed route plan has no opaque scratch or mutable binding.
    A prepared image mask can select an image-specific correction bias per row
    within the same routing operation.
    A device-side valid-token count excludes the padded suffix of packed input;
    those rows receive expert ID -1 and zero weights.
    """

    def __init__(self, logits: torch.Tensor, scratch: RouterScratch, *,
                 session: PreparationSession, name: str, score_func="softmax",
                 renormalize=True, routed_scaling_factor=1.0, correction_bias=None,
                 image_correction_bias=None, image_mask=None, num_valid_tokens=None):
        if logits.ndim != 2 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(1) != 1:
            raise ValueError("router logits must be BF16 or FP32 [tokens, experts] with contiguous expert columns")
        tokens, experts = logits.shape
        shape = scratch.ids.shape
        if len(shape) != 2 or shape[0] != tokens or not 0 < shape[1] <= experts <= 1024:
            raise ValueError("router output geometry must match tokens and top_k <= experts <= 1024")
        for tensor, dtype in ((scratch.selected_logits, torch.float32),
                              (scratch.ids, torch.int32), (scratch.weights, torch.float32)):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != logits.device or tensor.stride(1) != 1:
                raise ValueError("router outputs require matched shapes, native dtypes/device, and contiguous top-k columns")
        self.logits = logits
        self.scratch, self.device = scratch, logits.device
        self.dtype = logits.dtype
        self.options = {key: value for key, value in (
            ("correction_bias", correction_bias), ("image_correction_bias", image_correction_bias),
            ("image_mask", image_mask), ("num_valid_tokens", num_valid_tokens)) if value is not None}
        self.shape, self.stride = logits.shape, logits.stride()
        self.plan = fused_moe.plan_route_topk(fused_moe.RouteTopKInvocation(
            num_tokens=tokens, num_experts=experts, top_k=shape[1], logits_dtype=str(logits.dtype).removeprefix("torch."),
            score_func=score_func, renormalize=renormalize, routed_scaling_factor=routed_scaling_factor,
            has_correction_bias=correction_bias is not None,
            has_image_correction_bias=image_correction_bias is not None,
            has_image_mask=image_mask is not None,
            has_valid_tokens=num_valid_tokens is not None,
            logits_row_stride=logits.stride(0), topk_row_stride=scratch.selected_logits.stride(0),
            ids_row_stride=scratch.ids.stride(0), weights_row_stride=scratch.weights.stride(0)))
        options = dict(self.options)

        def prepare(state, *, retain_owners):
            return PreparedCall(
                run=lambda: state.run(logits, scratch.selected_logits, scratch.ids, scratch.weights, **options),
                owners=(logits, scratch) if retain_owners else (),
            )

        declare(session, (self.plan.request(
            name=name,
            prepare_call=lambda state: prepare(state, retain_owners=False),
            benchmark_call=lambda state: prepare(state, retain_owners=True),
        ),))

    def functional(self, *, session):
        """Return route destinations allocated within the traced forward."""
        del session
        if self.scratch is not None:
            self.output_layouts = tuple((tuple(t.shape), t.stride(), t.dtype)
                                       for t in (self.scratch.selected_logits, self.scratch.ids, self.scratch.weights))
            self.dynamic_options = tuple(name for name in ("image_mask", "num_valid_tokens") if name in self.options)
            self.options = {name: value for name, value in self.options.items() if name not in self.dynamic_options}
            self.logits = self.scratch = None
        return self

    def empty_routes(self):
        return RouterScratch(*(torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                               for shape, stride, dtype in self.output_layouts))

    def runtime_options(self, *, image_mask=None, num_valid_tokens=None):
        options = dict(self.options)
        for name, value in (("image_mask", image_mask), ("num_valid_tokens", num_valid_tokens)):
            if name in self.dynamic_options:
                if value is None:
                    raise ValueError(f"functional router requires {name}")
                options[name] = value
            elif value is not None:
                raise ValueError(f"router was prepared without {name}")
        return options

    def __call__(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        if (logits.dtype != self.dtype or logits.shape != self.shape
                or logits.stride() != self.stride or logits.device != self.device):
            raise ValueError("router logits must preserve the prepared dtype, shape, strides, and device")
        scratch = self.scratch
        options = self.options
        if scratch is None:
            scratch = self.empty_routes()
            options = self.runtime_options(image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        fused_moe.route_topk(self.plan, logits, scratch.selected_logits,
                             scratch.ids, scratch.weights, **options)
        if self.scratch is None:
            return scratch


class PreparedRoutedExperts:
    """Prepared native expert execution with fixed source and route storage.

    Recipes supply expert geometry and enforce their complete model contract.
    Reduction order follows the execution plan selected by b12x.
    """

    def __new__(cls, source=None, experts=None, *args, **kwargs):
        # Experts loaded for SM103 execute through FlashInfer's native kernels. Unpickling, as compiler
        # workers do with a forward's metadata, creates the instance without arguments.
        from hyperflare_recipes.components.moe_sm103 import Sm103Experts, Sm103RoutedExperts

        if isinstance(experts, Sm103Experts):
            return Sm103RoutedExperts(source, experts, *args, **kwargs)
        return super().__new__(cls)

    def __init__(self, source, experts, ids, weights, output, *, session: PreparationSession, name: str,
                 workspace: ScratchArena | torch.Tensor | None = None, router_plan=None,
                 a4_prefill=False, routing=None, router=None, route_output=None, activation_mode=None,
                 a_scales=None, route_num_experts=None, route_expert_map=None, slot_to_expert=None):
        from b12x.moe.fused_moe._binding_ops import materialize_scale_templates

        materialize_scale_templates(experts)
        # b12x owns the final weight/scale planes after repacking. Classify those
        # exact tensors, not opaque execution scratch or the discarded source.
        for field in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
                      "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale"):
            record_numeric_tensor(getattr(experts._impl, field))
        representation = experts._impl.representation
        if representation is not None:
            # A plan can keep alternate scale layouts beside its canonical planes.
            for field in ("w13_scale", "w2_scale", "w13_sfb", "w2_sfb",
                          "w13_global_scale", "w2_global_scale", "micro_w13_scale", "micro_w2_scale",
                          "micro_w13_global_scale", "micro_w2_global_scale"):
                tensor = getattr(representation.value, field, None)
                if tensor is not None:
                    record_numeric_tensor(tensor)
        decoder = experts._impl.nvfp4_csf
        if decoder is not None:
            # Compressed records contain numeric offsets, not device pointers.
            for plane in (decoder.first, decoder.second):
                for tensor in (plane.fixed, plane.exceptions, plane.task_offsets, plane.value_lut):
                    if tensor is not None:
                        record_numeric_tensor(tensor)
            record_numeric_tensor(decoder.active)
            for plane in decoder.indexed_scales or ():
                record_numeric_tensor(plane.storage)
        if route_expert_map is not None:
            record_numeric_tensor(route_expert_map)
        if slot_to_expert is not None:
            record_numeric_tensor(slot_to_expert)
        # A16 experts prepared with A4 capability run large prefill calls with quantized activations.
        precision = {} if experts.plan.activation.outer_scale == "token" else {"a4_prefill": a4_prefill}
        self.source = source
        self.a_scales = a_scales
        self.prequantized_input = a_scales is not None
        self.experts = experts
        self.preparation_arena = workspace
        self.num_experts = experts.num_experts
        self.route_num_experts = route_num_experts
        self.route_expert_map = route_expert_map
        self.slot_to_expert = slot_to_expert
        self.precision = precision
        self.output = output
        self.output_source = output
        self.grouped_output = False
        if route_output is not None and experts.plan.activation.outer_scale == "token":
            from ignition.components.collectives import WeightedGroupSource

            output = route_output
            self.output = output
            self.output_source = WeightedGroupSource(output, weights, ids, experts.num_experts)
            self.grouped_output = True
        self.scratch = None
        self.router = router
        self.route_inputs = {}
        if router is not None and experts.plan.activation.outer_scale == "token":
            query = router.plan.query
            routing = replace(routing or fused_moe.RoutingSpec(),
                logits_dtype=router.dtype, score_func=query.score_func,
                renormalize=query.renormalize, routed_scaling_factor=query.routed_scaling_factor,
                has_correction_bias=query.has_correction_bias,
                has_image_correction_bias=query.has_image_correction_bias,
                has_image_mask=query.has_image_mask, has_valid_tokens=query.has_valid_tokens)
            self.route_inputs = dict(router_logits=router.logits,
                selected_logits=router.scratch.selected_logits, **router.options)
        integrated_query = router.plan.query if self.route_inputs else None
        invocation = FrozenMapping({**precision, "tuning_route_pattern": TUNING_WORKLOAD_VERSION,
            "tuning_route_source": "b12x",
            **({"tuning_execution": "cuda_graph"} if experts.has_csf_blocks else {})})
        self.scale_plan = fused_moe.plan_scale_expansion(
            experts, routes=ids.numel(), ids_dtype=ids.dtype, invocation=invocation,
        ) if experts.has_csf_blocks else None
        self.plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=source.shape[0], top_k=ids.shape[1],
                route_num_experts=(
                    route_num_experts if route_num_experts is not None
                    else (experts.num_experts if self.route_inputs else 0)
                ),
                output_layout="routes" if output.ndim == 3 else "token",
                input_format="mxfp8" if self.prequantized_input else "bf16"),
            scale_expansion=self.scale_plan, invocation=invocation, routing=routing,
            activation_mode=activation_mode,
        )
        route_input_templates = dict(self.route_inputs)
        scale_input_kwargs = {"a_scales": a_scales} if self.prequantized_input else {}
        map_kwargs = {}
        if route_expert_map is not None:
            map_kwargs["route_expert_map"] = route_expert_map
        if slot_to_expert is not None:
            map_kwargs["slot_to_expert"] = slot_to_expert

        def prepare_call(state):
            scratch = planned_scratch(state.scratch.scratch_specs(), workspace)
            self.scratch = scratch
            route_inputs = dict(route_input_templates)
            if route_inputs:
                route_inputs["router_logits"] = torch.zeros_like(route_inputs["router_logits"])
                route_inputs["selected_logits"] = torch.zeros_like(route_inputs["selected_logits"])
                if "num_valid_tokens" in route_inputs:
                    route_inputs["num_valid_tokens"] = torch.full_like(route_inputs["num_valid_tokens"], source.shape[0])
            binding = state.bind(a=source, topk_ids=torch.zeros_like(ids), topk_weights=torch.full_like(weights, 1 / ids.shape[1]),
                output=output, scratch=scratch, input_scales_static=True, **precision, **route_inputs,
                **scale_input_kwargs, **map_kwargs)
            return PreparedCall(run=lambda: state.run(binding), owners=prime_owners(workspace, scratch, binding))

        scale_requests = () if self.scale_plan is None else (self.scale_plan.request(
            name=f"{name}/scales",
            prepare_call=partial(_prepare_scale_expansion, ids=ids, experts=experts, workspace=workspace,
                route_expert_map=route_expert_map, slot_to_expert=slot_to_expert),
            benchmark_call=partial(moe_fixtures.scale_expansion_benchmark_call,
                source=source, experts=experts, top_k=ids.shape[1], session=session, name=name,
                allocate_router=RouterScratch.allocate, router_plan=router_plan,
                integrated_query=integrated_query, output_template=output, a_scales=a_scales,
                route_num_experts=route_num_experts, route_expert_map=route_expert_map,
                slot_to_expert=slot_to_expert)),)
        declare(session, (*scale_requests, self.plan.request(name=name, prepare_call=prepare_call,
            dependencies=tuple(request.name for request in scale_requests),
            benchmark_call=partial(moe_fixtures.benchmark_call, source=source, experts=experts,
                top_k=ids.shape[1], session=session, name=name, workspace=workspace,
                allocate_router=RouterScratch.allocate, router_plan=router_plan, precision=precision,
                integrated_query=integrated_query, output_template=output, a_scales=a_scales,
                route_num_experts=route_num_experts, route_expert_map=route_expert_map,
                slot_to_expert=slot_to_expert)),))

        def finalize():
            self.scratch = planned_scratch(self.plan.scratch_specs(), workspace)
            self.binding = fused_moe.bind(self.plan, a=source, topk_ids=ids, topk_weights=weights,
                output=output, scratch=self.scratch, input_scales_static=True, **precision,
                **route_input_templates, **scale_input_kwargs, **map_kwargs)

        register_finalizer(session, finalize, workspace=workspace)

    def functional(self, *, session):
        """Keep prepared kernels and allocate routed outputs and scratch in the forward."""
        if self.output is not None:
            if self.experts.has_csf_blocks and not isinstance(self.preparation_arena, ScratchArena):
                raise ValueError("functional compressed experts require an arena preparation-release boundary")
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.integrated_routing = bool(self.route_inputs)
            self.output = self.output_source = self.source = self.a_scales = None
            if self.router is not None:
                self.router.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self):
        from b12x.moe.fused_moe._binding_ops import (
            release_scale_templates, release_weight_views, scale_buffers, supports_prequant_mxfp8,
        )

        specs = self.plan.scratch_specs()
        if len(specs) != 1 or specs[0].dtype != torch.uint8:
            raise ValueError("functional experts require one prepared byte workspace")
        self.workspace_nbytes = specs[0].nbytes
        self.scale_inputs, storage = scale_buffers(self.binding)
        self.scale_layouts = tuple((tuple(t.shape), t.stride(), t.dtype) for t in storage)
        self.accepts_prequant_mxfp8 = (
            not self.integrated_routing and supports_prequant_mxfp8(self.plan, self.output_layout[0][0])
        )
        release_weight_views(self.experts._impl)
        if self.experts.has_csf_blocks and self.preparation_arena is not None:
            self.preparation_arena.register_preparation_release(
                partial(release_scale_templates, self.experts, self.plan))
        self.scratch = self.binding = None
        self.route_inputs = {}
        self.preparation_arena = None

    def route(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        if self.output is None:
            if self.integrated_routing:
                return self.router.empty_routes()
            return self.router(logits, image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        if self.route_inputs:
            if logits is not self.router.logits:
                raise ValueError("integrated expert routing requires the prepared logit storage")
        else:
            self.router(logits)

    def __call__(self, source=None, ids=None, weights=None, *, router_logits=None, selected_logits=None,
                 image_mask=None, num_valid_tokens=None, prequant_a_values=None, prequant_a_scales=None,
                 a_scales=None):
        if self.output is None:
            from b12x.moe.fused_moe._binding_ops import (
                prepared_moe_mxfp8_out, prepared_moe_out, prepared_moe_prequant_out, prepared_routed_moe_out,
            )

            if source is None or ids is None or weights is None:
                raise ValueError("functional experts require source, expert IDs, and route weights")
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            scratch = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            storage = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                       for shape, stride, dtype in self.scale_layouts]
            route_expert_map = getattr(self, "route_expert_map", None)
            slot_to_expert = getattr(self, "slot_to_expert", None)
            slot_args = () if slot_to_expert is None else (slot_to_expert,)
            if self.integrated_routing:
                if router_logits is None or selected_logits is None:
                    raise ValueError("integrated experts require router logits and selected-logit destinations")
                options = self.router.runtime_options(image_mask=image_mask, num_valid_tokens=num_valid_tokens)
                prepared_routed_moe_out(source, router_logits, selected_logits, weights, ids, output,
                    scratch, self.scale_inputs, storage, self.plan.handle,
                    options.get("correction_bias"), options.get("image_correction_bias"),
                    options.get("image_mask"), options.get("num_valid_tokens"), False)
            elif getattr(self, "prequantized_input", False):
                if a_scales is None:
                    raise ValueError("prequantized functional experts require a_scales")
                prepared_moe_mxfp8_out(source, a_scales, weights, ids, output, scratch, self.scale_inputs, storage,
                    self.plan.handle, True, None, None, None, route_expert_map, None, False,
                    self.precision.get("a4_prefill"), *slot_args)
            elif a_scales is not None:
                raise ValueError("a_scales requires prequantized MXFP8 expert preparation")
            elif prequant_a_values is not None and prequant_a_scales is not None:
                prepared_moe_prequant_out(source, prequant_a_values, prequant_a_scales, weights, ids, output,
                    scratch, self.scale_inputs, storage, self.plan.handle, True, None, None, None,
                    route_expert_map, None, False, self.precision.get("a4_prefill"), *slot_args)
            else:
                prepared_moe_out(source, weights, ids, output, scratch, self.scale_inputs, storage,
                    self.plan.handle, True, None, None, None, route_expert_map, None, False,
                    self.precision.get("a4_prefill"), *slot_args)
            if self.grouped_output:
                from ignition.components.collectives import WeightedGroupSource

                return WeightedGroupSource(output, weights, ids, self.num_experts)
            return output
        fused_moe.run(binding=self.binding)
        return self.output


@weight_container(("host_w13", "host_w2", "all_w13_gscale", "all_w2_gscale", "csf_scales"))
@dataclass(frozen=True)
class CachedRoutedExpertWeights:
    """Per-layer weights and dynamic GPU LRU cache state for W4A16 CSF experts.

    Immutable checkpoint-derived tensors (mapped-host ``host_w13``/``host_w2``,
    per-expert VRAM global scales ``all_w13_gscale``/``all_w2_gscale``, and
    compressed CSF planes ``csf_scales``) are declared in ``@weight_container``
    for Helios rebuild/export. Mutable VRAM cache slots and shared bounce
    buffers stay outside the container and are listed in ``export_zero_ranges``;
    LRU tables reset to ``-1 / 0`` after freeze so Helios's ``initial-state``
    cold-starts cleanly.
    """

    host_w13: torch.Tensor
    host_w2: torch.Tensor
    all_w13_gscale: torch.Tensor
    all_w2_gscale: torch.Tensor
    csf_scales: tuple[torch.Tensor, ...]
    vram_experts: object
    bounce_experts: object
    cache_state: object


class PreparedCachedRoutedExperts:
    """In-graph GPU-resident dynamic LRU expert cache for W4A16 CSF routed experts.

    Executes one of three regimes over per-layer VRAM slots (``vram_experts``)
    and a single shared overflow/bounce buffer (``bounce_experts``):
      - Regime 1 (pure 1-pass decode: ``mode != 'prefill'`` and
        ``max_tokens * top_k <= min_active_slots``): ``run_lru_admit_and_gather(..., allow_overflow=False)``
        followed by Pass 1 on ``vram_experts``.
      - Regime 2 (overflow-safe decode/verify: ``mode != 'prefill'`` and
        ``max_tokens * top_k > min_active_slots``): ``run_lru_admit_and_gather(..., allow_overflow=True)``
        followed by Pass 1 on ``vram_experts`` + Pass 2 on ``bounce_experts``.
      - Regime 3 (zero-thrash 2-pass prefill: ``mode == 'prefill'``):
        ``run_lru_prefill_split_and_gather`` followed by Pass 1 + Pass 2.
    """

    def __init__(self, source, cached_weights: CachedRoutedExpertWeights, ids, weights, output, *,
                 session: PreparationSession, name: str, workspace: ScratchArena | torch.Tensor | None = None,
                 router_plan=None, mode: str = "decode", activation_mode=None, gather_ctas: int | None = None):
        from b12x.moe._shared.kernels.w4a16.lru_cache import DEFAULT_GATHER_CTAS

        if not isinstance(cached_weights, CachedRoutedExpertWeights):
            raise TypeError("PreparedCachedRoutedExperts requires CachedRoutedExpertWeights")
        state = cached_weights.cache_state
        ws = state.workspace
        if ws is None:
            raise ValueError("CachedRoutedExpertWeights requires an attached GpuLruBounceWorkspace")
        for tensor in (
            state.host_w13, state.host_w2, state.all_w13_gscale, state.all_w2_gscale,
            state.vram_w13, state.vram_w2, state.vram_w13_gscale, state.vram_w2_gscale,
            state.expert_to_slot, state.slot_to_expert, state.slot_last_used, state.step_counter,
            ws.miss_expert_ids, ws.miss_slot_ids, ws.miss_count, ws.miss_is_bounce,
            ws.bounce_w13, ws.bounce_w2, ws.bounce_w13_gscale, ws.bounce_w2_gscale,
            ws.bounce_expert_map, ws.bounce_slot_to_expert,
        ):
            record_numeric_tensor(tensor)
        for optional in (
            getattr(state, "active_slots", None),
            getattr(ws, "bounce_has_work", None),
        ):
            if optional is not None:
                record_numeric_tensor(optional)

        num_experts = state.num_experts
        min_active_slots = getattr(state, "min_active_slots", state.num_slots)
        if min_active_slots is None:
            min_active_slots = state.num_slots
        min_active_slots = int(min_active_slots)
        max_tokens, top_k = int(source.shape[0]), int(ids.shape[1])
        self.cache_state = state
        self.workspace = ws
        self.is_prefill = mode == "prefill"
        self.use_pass2 = bool(self.is_prefill or (max_tokens * top_k > min_active_slots))
        self.gather_ctas = DEFAULT_GATHER_CTAS if gather_ctas is None else int(gather_ctas)
        self.ids = ids
        self.output = output
        self.vram_experts = PreparedRoutedExperts(
            source, cached_weights.vram_experts, ids, weights, output,
            session=session, name=f"{name}.vram" if self.use_pass2 else name,
            workspace=workspace, router_plan=router_plan, activation_mode=activation_mode,
            route_num_experts=num_experts, route_expert_map=state.expert_to_slot,
            slot_to_expert=state.slot_to_expert,
        )
        self.bounce_experts = (
            PreparedRoutedExperts(
                source, cached_weights.bounce_experts, ids, weights, output,
                session=session, name=f"{name}.bounce",
                workspace=workspace, router_plan=router_plan, activation_mode=activation_mode,
                route_num_experts=num_experts, route_expert_map=ws.bounce_expert_map,
                slot_to_expert=ws.bounce_slot_to_expert,
            )
            if self.use_pass2
            else None
        )

    @property
    def plan(self):
        return self.vram_experts.plan

    @property
    def parallel_plans(self):
        if self.bounce_experts is None:
            return (self.vram_experts.plan,)
        return (self.vram_experts.plan, self.bounce_experts.plan)

    @property
    def binding(self):
        return getattr(self.vram_experts, "binding", None)

    def functional(self, *, session):
        self.vram_experts.functional(session=session)
        if self.bounce_experts is not None:
            self.bounce_experts.functional(session=session)
        self.ids = self.output = None
        return self

    def __call__(self, source=None, ids=None, weights=None, **kwargs):
        from b12x.moe._shared.kernels.w4a16.lru_cache import (
            run_lru_admit_and_gather,
            run_lru_prefill_split_and_gather,
        )

        live_ids = self.ids if ids is None else ids
        if live_ids is None:
            raise ValueError("functional cached experts require route expert IDs")
        if self.is_prefill:
            run_lru_prefill_split_and_gather(
                self.cache_state,
                live_ids,
                gather_ctas=self.gather_ctas,
                workspace=self.workspace,
            )
        else:
            run_lru_admit_and_gather(
                self.cache_state,
                live_ids,
                allow_overflow=self.use_pass2,
                gather_ctas=self.gather_ctas,
                workspace=self.workspace,
            )
        if self.output is None:
            out_p1 = self.vram_experts(source, ids, weights, **kwargs)
            if self.bounce_experts is None:
                return out_p1
            out_p2 = self.bounce_experts(source, ids, weights, **kwargs)
            return out_p1.float() + out_p2.float()
        out_p1 = self.vram_experts()
        if self.bounce_experts is None:
            return out_p1
        out_p1_f32 = out_p1.float()
        out_p2 = self.bounce_experts()
        return out_p1_f32 + out_p2.float()


