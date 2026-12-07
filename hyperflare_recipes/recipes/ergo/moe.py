# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo feed-forward layers: dense ReLU² MLP, Pure-TP MoE, and EP4/EP8 Mia-AiLab EXL3 MoE."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.route_finalizer import PreparedPerExpertRouteFinalizer
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.scratch import ScratchArena

from .ergo_exl3_ep import PreparedExl3EpRoutedExperts
from .exl3_loader import Exl3RoutedExpertsWeights
from .fused_router import PreparedFusedSigmoidRouter, can_use_fused_sigmoid_router


class _ZeroScratchPlan:
    """Placeholder plan for main-stream custom ops (EXL3 / fused router) that use 0 B of ScratchArena."""

    @staticmethod
    def memory_requirements():
        return SimpleNamespace(scratch_nbytes=0)


_ZERO_SCRATCH_PLAN = _ZeroScratchPlan()


class PreparedDenseMLP(torch.nn.Module):
    """Layer-0 TP-sharded ungated ReLU² dense MLP (supports BF16 and native SM120 MXFP8)."""

    def __init__(
        self,
        weights,
        config,
        shard,
        source: torch.Tensor,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        first, last = shard.partition(config.first_dense_intermediate_size, alignment=64)
        local_inter = last - first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.dense." + role, shape, dtype, device)

        projected_ex = example("projected", (tokens, local_inter))
        intermediate_ex = example("intermediate", (tokens, local_inter))
        partial_ex = example("partial", (tokens, config.hidden))
        reduced_ex = example("reduced", (tokens, config.hidden))

        self.mlp = PreparedUngatedMLP(
            source,
            weights.up,
            weights.down,
            projected_ex,
            intermediate_ex,
            partial_ex,
            activation="relu2",
            session=session,
            name=name + ".mlp",
            workspace=workspace,
        ).functional(session=session)
        self.reduce = PreparedChunkedAllReduce(
            partial_ex,
            reduced_ex,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        ).functional(session=session)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.mlp(hidden))


# Bound per-call MoE token rows during large Pure-TP prefill so b12x's FP32 raw-route workspace
# and [T, top_k, hidden] route buffers stay small instead of scaling with full prefill_chunk_size.
MOE_MAX_CHUNK_TOKENS = 512


class PreparedMoE(torch.nn.Module):
    """Ergo MoE supporting Pure-TP (MXFP4/MXFP8) and native EP4/EP8 Mia-AiLab EXL3."""

    def __init__(
        self,
        weights,
        config,
        shard,
        source: torch.Tensor,
        metadata,
        *,
        runtime,
        route_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
        overlap: bool = True,
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        self._is_exl3_ep = isinstance(weights.experts, Exl3RoutedExpertsWeights) and bool(weights.experts.is_ep)
        chunk = (
            tokens
            if (self._is_exl3_ep or tokens <= MOE_MAX_CHUNK_TOKENS)
            else math.gcd(tokens, MOE_MAX_CHUNK_TOKENS)
        )
        chunk_source = source if chunk == tokens else source[:chunk]
        hidden = config.hidden
        top_k = config.top_k
        num_experts = config.num_experts
        shared_first, shared_last = shard.partition(config.shared_intermediate_size, alignment=64)
        local_shared = shared_last - shared_first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.moe." + role, shape, dtype, device)

        routes_scratch = RouterScratch.allocate(chunk, device, experts=num_experts, top_k=top_k)

        use_fused_router = (
            device.type == "cuda"
            and can_use_fused_sigmoid_router(
                tokens=chunk,
                router_weight=weights.router,
                router_bias=weights.router_bias,
                hidden=hidden,
                num_experts=num_experts,
                top_k=top_k,
            )
        )
        if use_fused_router:
            self.fused_router = PreparedFusedSigmoidRouter(
                chunk_source,
                weights.router,
                weights.router_bias,
                top_k=top_k,
                routed_scaling_factor=config.routed_scaling_factor,
                has_valid_tokens=True,
            )
            self.router_proj = None
            self.router = None
        else:
            self.fused_router = None
            router_logits_ex = example("router_logits", (chunk, num_experts), torch.float32)
            self.router_proj = UnquantizedProjection(
                chunk_source,
                weights.router,
                router_logits_ex,
                session=session,
                name=name + ".router",
            ).functional(session=session)
            self.router = PreparedRouter(
                router_logits_ex,
                routes_scratch,
                session=session,
                name=name + ".routing",
                score_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=config.routed_scaling_factor,
                correction_bias=weights.router_bias,
                num_valid_tokens=metadata.live_counts[:1],
            ).functional(session=session)

        shared_up_ex = example("shared_up", (tokens, local_shared))
        shared_act_ex = example("shared_act", (tokens, local_shared))
        shared_partial_ex = example("shared_partial", (tokens, hidden))
        shared_mlp = PreparedUngatedMLP(
            source,
            weights.shared_up,
            weights.shared_down,
            shared_up_ex,
            shared_act_ex,
            shared_partial_ex,
            activation="relu2",
            session=session,
            name=name + ".shared",
            workspace=workspace,
        )

        if self._is_exl3_ep:
            self.experts = PreparedExl3EpRoutedExperts(
                source,
                weights.experts,
                weights.expert_output_norm,
                routes_scratch.ids,
                eps=config.eps,
            )
            self.route_reduce = None
            self.finalize = None
            self.shared_reduce = None

            if (
                overlap
                and tokens <= 256
                and isinstance(workspace, ScratchArena)
                and getattr(workspace, "overlap", False)
            ):
                parallel_plans = (self.router_proj.plan,) if self.router_proj is not None else (_ZERO_SCRATCH_PLAN,)
                self.shared_overlap = ConcurrentSharedExpert(
                    shared_mlp,
                    parallel_plans=parallel_plans,
                    session=session,
                    workspace=workspace,
                ).functional(session=session)
                self.shared_mlp = None
            else:
                self.shared_overlap = None
                self.shared_mlp = shared_mlp.functional(session=session)

            # Fuse [routed_local, shared_partial] into one AllReduce strictly after experts
            # (halves collective launches and guarantees zero P2P || H2D PCIe contention).
            packed_partial_ex = example("packed_partial", (2 * tokens, hidden))
            packed_reduced_ex = example("packed_reduced", (2 * tokens, hidden))
            self.moe_shared_reduce = PreparedChunkedAllReduce(
                packed_partial_ex,
                packed_reduced_ex,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".moe_shared_reduce",
            ).functional(session=session)
        else:
            raw_routes_ex = example("raw_routes", (chunk, top_k, hidden))
            reduced_routes_ex = example("reduced_routes", (chunk, top_k, hidden))
            routed_out_ex = example("routed_out", (chunk, hidden))
            self.experts = PreparedRoutedExperts(
                chunk_source,
                weights.experts,
                routes_scratch.ids,
                routes_scratch.weights,
                raw_routes_ex,
                session=session,
                name=name + ".experts",
                workspace=workspace,
                router_plan=None if self.router is None else self.router.plan,
            ).functional(session=session)

            route_width = top_k * hidden
            self.route_reduce = PreparedChunkedAllReduce(
                raw_routes_ex.view(chunk, route_width),
                reduced_routes_ex.view(chunk, route_width),
                runtime=route_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".route_reduce",
            ).functional(session=session)
            self.finalize = PreparedPerExpertRouteFinalizer(
                reduced_routes_ex,
                weights.expert_output_norm,
                routes_scratch.weights,
                routes_scratch.ids,
                metadata.live_counts[:1],
                routed_out_ex,
                eps=config.eps,
                num_experts=num_experts,
            ).functional()

            if overlap and tokens <= 256:
                parallel = (
                    (self.router_proj.plan, self.experts.plan)
                    if self.router_proj is not None
                    else (self.experts.plan,)
                )
                self.shared_overlap = ConcurrentSharedExpert(
                    shared_mlp,
                    parallel_plans=parallel,
                    session=session,
                    workspace=workspace,
                ).functional(session=session)
                self.shared_mlp = None
            else:
                self.shared_overlap = None
                self.shared_mlp = shared_mlp.functional(session=session)

            shared_reduced_ex = example("shared_reduced", (tokens, hidden))
            self.shared_reduce = PreparedChunkedAllReduce(
                shared_partial_ex,
                shared_reduced_ex,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".shared_reduce",
            ).functional(session=session)
            self.moe_shared_reduce = None

        self.tokens = tokens
        self.chunk = chunk
        self.top_k = top_k
        self.hidden = hidden

    def _route(self, hidden: torch.Tensor, live_count: torch.Tensor) -> RouterScratch:
        if self.fused_router is not None:
            return self.fused_router(hidden, num_valid_tokens=live_count)
        router_logits = self.router_proj(hidden)
        return self.router(router_logits, num_valid_tokens=live_count)

    def _forward_routed_chunk(self, hidden: torch.Tensor, live_count: torch.Tensor) -> torch.Tensor:
        routes = self._route(hidden, live_count)
        partial_routes = self.experts(hidden, routes.ids, routes.weights)
        reduced_routes = self.route_reduce(partial_routes.view(self.chunk, self.top_k * self.hidden)).view(
            self.chunk, self.top_k, self.hidden
        )
        return self.finalize.run(reduced_routes, routes.weights, routes.ids, live_count)

    def forward(
        self,
        hidden: torch.Tensor,
        metadata,
        *,
        stage_buf: torch.Tensor | None = None,
        dyn_plan_buf: torch.Tensor | None = None,
        accum_freq: bool = False,
        run_d2d_install: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        live = metadata.live_counts[:1]
        if self._is_exl3_ep:
            pending_shared = self.shared_overlap.start(hidden) if self.shared_overlap is not None else None
            routes = self._route(hidden, live)
            use_single_pass = bool(
                self.experts.is_elastic_ep and stage_buf is not None and dyn_plan_buf is not None
            )
            if use_single_pass:
                routed_local = self.experts.run_single_pass_all(
                    hidden,
                    routes.ids,
                    routes.weights,
                    live,
                    stage_buf=stage_buf,
                    dyn_plan_buf=dyn_plan_buf,
                    accum_freq=accum_freq,
                )
                if run_d2d_install:
                    self.experts.run_d2d_install(
                        routed_local, stage_buf=stage_buf, dyn_plan_buf=dyn_plan_buf
                    )
            else:
                routed_local = self.experts(hidden, routes.ids, routes.weights, live)
            if pending_shared is not None:
                shared_partial = self.shared_overlap.finish(pending_shared, routed_local)
            else:
                shared_partial = self.shared_mlp(hidden)
            packed = torch.cat((routed_local, shared_partial), dim=0)
            reduced = self.moe_shared_reduce(packed)
            routed, shared = reduced.split(self.tokens, dim=0)
            return routed, shared

        if self.chunk == self.tokens:
            pending_shared = self.shared_overlap.start(hidden) if self.shared_overlap is not None else None
            routes = self._route(hidden, live)
            partial_routes = self.experts(hidden, routes.ids, routes.weights)
            if pending_shared is not None:
                shared_partial = self.shared_overlap.finish(pending_shared, partial_routes)
            else:
                shared_partial = self.shared_mlp(hidden)
            reduced_routes = self.route_reduce(partial_routes.view(self.chunk, self.top_k * self.hidden)).view(
                self.chunk, self.top_k, self.hidden
            )
            routed = self.finalize.run(reduced_routes, routes.weights, routes.ids, live)
            shared = self.shared_reduce(shared_partial)
            return routed, shared
        routed_parts = []
        for start in range(0, self.tokens, self.chunk):
            slice_live = (live - start).clamp(0, self.chunk).to(live.dtype)
            routed_parts.append(self._forward_routed_chunk(hidden[start : start + self.chunk], slice_live))
        routed = torch.cat(routed_parts, dim=0)
        shared = self.shared_reduce(self.shared_mlp(hidden))
        return routed, shared
