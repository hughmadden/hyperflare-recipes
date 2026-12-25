# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-Flash dense MLPs (L0..3) and grouped top-8/512 MoE (L4..71, post-SiLU clamp on L64..71)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch

from .config import Bailing33Config, SUPPORTED_WORLD_SIZES
from .weights import MoEWeights


@dataclass(frozen=True)
class MoeScratch:
    """Caller-owned scratch for one rank's 512-expert MoE + 1280-dim shared expert (TP1/2/4/8)."""

    router_logits: torch.Tensor
    router: RouterScratch
    shared: MLPScratch
    routed: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, world_size: int, device) -> MoeScratch:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(f"Ling-3.3-Flash MoE requires TP world size in {SUPPORTED_WORLD_SIZES}, got {world_size}")
        return cls(
            router_logits=torch.zeros((tokens, 512), dtype=torch.float32, device=device),
            router=RouterScratch.allocate(tokens, device, experts=512, top_k=8),
            shared=MLPScratch.allocate(tokens, 4096, 1280 // world_size, device),
            routed=torch.zeros((tokens, 4096), dtype=torch.bfloat16, device=device),
            output=torch.zeros((tokens, 4096), dtype=torch.bfloat16, device=device),
        )

    def rows(self, tokens: int) -> MoeScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("Ling-3.3-Flash MoE rows exceed scratch capacity")
        return MoeScratch(
            router_logits=self.router_logits[:tokens],
            router=self.router.rows(tokens),
            shared=self.shared.rows(tokens),
            routed=self.routed[:tokens],
            output=self.output[:tokens],
        )


class PreparedBailingDenseMLP:
    """One rank's dense SwiGLU MLP for layers 0..3 (intermediate 10240 -> 10240/5120/2560/1280)."""

    def __init__(
        self,
        config: Bailing33Config,
        layer: int,
        source: torch.Tensor,
        weights,
        scratch: MLPScratch,
        *,
        session,
        name: str,
        workspace,
    ):
        if not config.is_dense_mlp(layer):
            raise ValueError(f"layer {layer} is not a dense MLP layer")
        self.mlp = PreparedMLP(
            source,
            weights,
            scratch.gate_up,
            scratch.intermediate,
            scratch.output,
            session=session,
            name=name,
            workspace=workspace,
            swiglu_limit=config.shared_expert_swiglu_limit(layer),
            clamp_after_silu=config.shared_expert_clamp_after_silu(layer),
        )

    def functional(self, *, session):
        self.mlp.functional(session=session)
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        return self.mlp(source)


class PreparedBailingMoe:
    """One rank's intermediate-sharded MoE layer (L4..71) before row-parallel all-reduce.

    - Grouped sigmoid top-8 of 512 experts: ``num_groups=8, topk_group=4``,
      ``renormalize=True``, ``routed_scaling_factor=2.5``, ``correction_bias=expert_bias``.
    - Post-SiLU SwiGLU clamp ``limit=10.0, clamp_after_silu=True`` on layers ``64..71`` ONLY
      (unclamped on layers ``4..63``) for both routed and shared experts.
    """

    def __init__(
        self,
        config: Bailing33Config,
        layer: int,
        source: torch.Tensor,
        weights: MoEWeights,
        scratch: MoeScratch,
        *,
        session,
        name: str,
        workspace,
        prefill: bool = False,
        reserve_sms: int = 0,
        num_valid_tokens: torch.Tensor | None = None,
    ):
        if config.is_dense_mlp(layer):
            raise ValueError(f"layer {layer} is a dense MLP layer, not MoE")
        if (
            weights.experts.num_experts != config.num_experts
            or weights.experts.hidden_size != config.hidden_size
            or weights.experts.intermediate_size not in (160, 320, 640, 1280)
        ):
            raise ValueError(
                "Ling-3.3-Flash MoE requires 512 experts, hidden_size=4096, and a TP1/2/4/8 intermediate partition"
            )
        if source.dtype != torch.bfloat16 or source.shape != scratch.output.shape or source.shape[1] != 4096:
            raise ValueError("Ling-3.3-Flash MoE input must match BF16 [tokens, 4096] scratch")

        self.config = config
        self.layer = layer
        self.source = source
        self.scratch = scratch
        self.output = scratch.output

        shared_limit = config.shared_expert_swiglu_limit(layer)
        shared_clamp = config.shared_expert_clamp_after_silu(layer)
        routed_limit = config.expert_swiglu_limit(layer)
        routed_clamp = config.expert_swiglu_clamp_after_silu(layer)

        self.router_projection = UnquantizedProjection(
            source,
            weights.router,
            scratch.router_logits,
            session=session,
            name=f"{name}.router",
        )
        self.routing = PreparedRouter(
            scratch.router_logits,
            scratch.router,
            session=session,
            name=f"{name}.route_topk",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=config.routed_scaling_factor,
            correction_bias=weights.correction,
            num_valid_tokens=num_valid_tokens,
            num_groups=config.n_group,
            topk_group=config.topk_group,
        )
        self.shared = PreparedMLP(
            source,
            weights.shared,
            scratch.shared.gate_up,
            scratch.shared.intermediate,
            scratch.shared.output,
            session=session,
            name=f"{name}.shared",
            workspace=workspace,
            swiglu_limit=shared_limit,
            clamp_after_silu=shared_clamp,
        )
        self.prefill = bool(prefill)
        # On decode, wire integrated grouped routing (eliminates 68 standalone route_topk launches/step).
        # On prefill, enable skip_zero_scatter (accumulate directly into shared output) and async CSF W1
        # decode when NVFP4-CSF is active.
        has_nvfp4_csf = getattr(getattr(weights.experts, "_impl", weights.experts), "nvfp4_csf", None) is not None
        self.experts = PreparedRoutedExperts(
            source,
            weights.experts,
            scratch.router.ids,
            scratch.router.weights,
            scratch.routed,
            session=session,
            name=f"{name}.experts",
            workspace=workspace,
            router_plan=self.routing.plan,
            router=None if self.prefill else self.routing,
            reserve_sms=reserve_sms,
            skip_zero_scatter=self.prefill,
            async_csf_decode=self.prefill and has_nvfp4_csf,
            swiglu_limit=routed_limit,
            swiglu_clamp_after_silu=routed_clamp,
        )
        self.concurrent_shared = None
        if source.shape[0] <= 256 and getattr(workspace, "overlap", False):
            self.concurrent_shared = ConcurrentSharedExpert(
                self.shared,
                parallel_plans=(self.routing.plan, self.experts.plan),
                session=session,
                workspace=workspace,
                defer_launch=source.shape[0] == 1,
            )

    def functional(self, *, session):
        self.router_projection.functional(session=session)
        self.routing.functional(session=session)
        self.shared.functional(session=session)
        self.experts.functional(session=session)
        if self.concurrent_shared is not None:
            self.concurrent_shared.functional(session=session)
        self.source = self.scratch = self.output = None
        return self

    def __call__(self, source: torch.Tensor, *, num_valid_tokens=None, combine_output: bool = True):
        pending_csf = (
            self.experts.launch_async_csf_w1(source)
            if getattr(self.experts, "supports_async_csf_decode", False)
            else None
        )
        logits = self.router_projection(source)
        pending = (
            None
            if self.concurrent_shared is None
            else self.concurrent_shared.start(source, anchors=(logits,))
        )
        if getattr(self.experts, "integrated_routing", False):
            routes = self.experts.route(logits, num_valid_tokens=num_valid_tokens)
            routed = self.experts(
                source,
                routes.ids,
                routes.weights,
                router_logits=logits,
                selected_logits=routes.selected_logits,
                num_valid_tokens=num_valid_tokens,
            )
        else:
            routes = (
                self.routing(logits)
                if num_valid_tokens is None
                else self.routing(logits, num_valid_tokens=num_valid_tokens)
            )
            if getattr(self.experts, "supports_preinit_scatter", False) and combine_output and pending is None:
                shared = self.shared(source)
                scale_storage = (
                    self.experts.join_async_csf_w1(pending_csf, shared)
                    if pending_csf is not None
                    else None
                )
                return self.experts(
                    source,
                    routes.ids,
                    routes.weights,
                    output=shared,
                    skip_zero_scatter=True,
                    scale_storage=scale_storage,
                    skip_w1_csf_decode=scale_storage is not None,
                    num_valid_tokens=num_valid_tokens,
                )
            scale_storage = (
                self.experts.join_async_csf_w1(pending_csf, routes.ids)
                if pending_csf is not None
                else None
            )
            routed = self.experts(
                source,
                routes.ids,
                routes.weights,
                scale_storage=scale_storage,
                skip_w1_csf_decode=scale_storage is not None,
                num_valid_tokens=num_valid_tokens,
            )
        if combine_output and pending is None and getattr(self.shared, "supports_residual", False):
            return self.shared(source, residual=routed)
        shared = self.shared(source) if pending is None else self.concurrent_shared.finish(pending, routed)
        if not combine_output:
            return routed, shared
        return torch.add(routed, shared)
