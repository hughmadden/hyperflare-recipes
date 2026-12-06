# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-TP Ergo feed-forward layers: dense ReLU² MLP and routed + shared ReLU² MoE."""

from __future__ import annotations

import math
import os
import weakref

import torch

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce, PreparedChunkedReduceScatter
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.route_finalizer import PreparedPerExpertRouteFinalizer
from ignition.preparation.examples import declaration_tensor

from .row_fp8_sm89 import (
    PreparedRowFP8Projection,
    PreparedRowFP8Relu2MLP,
    RowFP8Weight,
)



class _PreparedMxfp8Relu2MLP:
    """Functional SM89 MXFP8 ungated ReLU^2 MLP using pre-encoded activation QuantizedProjection."""

    def __init__(
        self,
        source: torch.Tensor,
        up_weight,
        down_weight,
        projected: torch.Tensor,
        intermediate: torch.Tensor,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace,
        examples,
        role_prefix: str,
    ):
        self.up_projection = QuantizedProjection(
            source,
            up_weight,
            projected,
            session=session,
            name=name + ".up",
            workspace=workspace,
            activation_mode="quantized",
            mxfp8_min_amax=0.0,
            examples=examples,
            example_role=role_prefix + ".up",
        ).functional(session=session)
        self.down_projection = QuantizedProjection(
            intermediate,
            down_weight,
            output,
            session=session,
            name=name + ".down",
            workspace=workspace,
            activation_mode="quantized",
            mxfp8_min_amax=0.0,
            examples=examples,
            example_role=role_prefix + ".down",
        ).functional(session=session)
    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        value = self.up_projection(source)
        intermediate = torch.relu(value).square()
        return self.down_projection(intermediate)


class PreparedDenseMLP(torch.nn.Module):
    """Layer-0 TP-sharded ungated ReLU² dense MLP."""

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
        unit_scale: torch.Tensor | None = None,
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

        if isinstance(weights.up, RowFP8Weight):
            self.mlp = PreparedRowFP8Relu2MLP(
                source,
                weights.up,
                weights.down,
                projected_ex,
                intermediate_ex,
                partial_ex,
                unit_scale=unit_scale,
                session=session,
                name=name + ".mlp",
            ).functional(session=session)
        elif isinstance(weights.up, torch.Tensor):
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
        else:
            self.mlp = _PreparedMxfp8Relu2MLP(
                source,
                weights.up,
                weights.down,
                projected_ex,
                intermediate_ex,
                partial_ex,
                session=session,
                name=name + ".mlp",
                workspace=workspace,
                examples=examples,
                role_prefix="ergo.dense",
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


# Bound per-call MoE token rows during large prefill so b12x's FP32 raw-route workspace
# and [T, top_k, hidden] route buffers stay small instead of scaling with full prefill_chunk_size.
MOE_MAX_CHUNK_TOKENS = int(os.getenv("FLARE_ERGO_MOE_MAX_CHUNK_TOKENS", "512") or "512")

# Minimum route_reduce token count (`[T, top_k * hidden]` BF16 = 128 KiB/tok) routed to
# DmaAllReduce instead of OneShot when a companion DMA runtime is registered for `route_runtime`.
# Set FLARE_ERGO_DMA_ROUTE_MIN_TOKENS=0 to disable the split (stock single-OneShot A/B baseline).
DEFAULT_DMA_ROUTE_MIN_TOKENS = 36
_DMA_ROUTE_RUNTIMES: weakref.WeakKeyDictionary[object, object] = weakref.WeakKeyDictionary()


def dma_route_min_tokens() -> int:
    """Return `FLARE_ERGO_DMA_ROUTE_MIN_TOKENS` (default 36; 0 disables DMA split)."""
    raw = os.getenv("FLARE_ERGO_DMA_ROUTE_MIN_TOKENS", "").strip()
    if not raw:
        return DEFAULT_DMA_ROUTE_MIN_TOKENS
    value = int(raw)
    if value < 0:
        raise ValueError(
            f"FLARE_ERGO_DMA_ROUTE_MIN_TOKENS must be non-negative, got {raw!r}"
        )
    return value


def register_dma_route_runtime(oneshot_runtime, dma_runtime) -> None:
    """Associate a DmaAllReduce runtime with a OneShot channel for large route_reduce."""
    if oneshot_runtime is None or dma_runtime is None or oneshot_runtime is dma_runtime:
        return
    _DMA_ROUTE_RUNTIMES[oneshot_runtime] = dma_runtime


def resolve_route_runtime(route_runtime, chunk_tokens: int):
    """Select DmaAllReduce when `chunk_tokens >= FLARE_ERGO_DMA_ROUTE_MIN_TOKENS`."""
    if route_runtime is None:
        return None
    threshold = dma_route_min_tokens()
    if threshold <= 0 or chunk_tokens < threshold:
        return route_runtime
    try:
        dma_runtime = _DMA_ROUTE_RUNTIMES.get(route_runtime)
    except TypeError:
        return route_runtime
    return route_runtime if dma_runtime is None else dma_runtime


class PreparedMoE(torch.nn.Module):
    """Pure-TP Ergo MoE: sigmoid router, raw-route experts, route AllReduce, per-expert RMSNorm, and shared expert."""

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
        unit_scale: torch.Tensor | None = None,
        two_mb: bool = False,
        sock_rs_runtime=None,
        sock_oneshot_runtime=None,
        is_prefill: bool = False,
    ):
        super().__init__()
        from .ergo_tfq5_ep2tp4_sm89 import PreparedTfq5Ep2Tp4RoutedExperts, ep2tp4_route_cap
        from .ergo_tfq5_ep8_sm89 import PreparedTfq5Ep8RoutedExperts
        from .ergo_tfq5_sm89 import PreparedTfq5RoutedExperts
        from .exlr8_loader import Exlr8RoutedExpertsWeights
        from .tfq5_weights import (
            Tfq5Ep2Tp4RoutedExpertsWeights,
            Tfq5Ep8RoutedExpertsWeights,
            Tfq5RoutedExpertsWeights,
        )

        tokens, device = source.shape[0], source.device
        self._is_exlr8_ep8 = (
            isinstance(weights.experts, Exlr8RoutedExpertsWeights) and weights.experts.is_ep8
        )
        self._is_tfq5_ep2tp4 = isinstance(weights.experts, Tfq5Ep2Tp4RoutedExpertsWeights)
        self._is_tfq5_ep8 = isinstance(weights.experts, Tfq5Ep8RoutedExpertsWeights)
        self._is_tfq5 = isinstance(weights.experts, Tfq5RoutedExpertsWeights)
        if self._is_exlr8_ep8 or self._is_tfq5_ep8 or self._is_tfq5_ep2tp4:
            chunk = tokens
        else:
            chunk = tokens if tokens <= MOE_MAX_CHUNK_TOKENS else math.gcd(tokens, MOE_MAX_CHUNK_TOKENS)
        chunk_source = source if chunk == tokens else source[:chunk]
        hidden = config.hidden
        top_k = config.top_k
        num_experts = config.num_experts
        shared_first, shared_last = shard.partition(config.shared_intermediate_size, alignment=64)
        local_shared = shared_last - shared_first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.moe." + role, shape, dtype, device)

        router_logits_ex = example("router_logits", (chunk, num_experts), torch.float32)
        router_weights_ex = example("router_weights", (chunk, top_k), torch.float32)
        router_weights_ex.fill_(1.0 / top_k)
        routes_scratch = RouterScratch(
            example("router_selected_logits", (chunk, top_k), torch.float32),
            example("router_ids", (chunk, top_k), torch.int32),
            router_weights_ex,
        )

        from .fused_router_sm89 import PreparedFusedSigmoidRouter, can_use_fused_sigmoid_router

        if can_use_fused_sigmoid_router(
            tokens=chunk,
            router_weight=weights.router,
            router_bias=weights.router_bias,
            hidden=hidden,
            num_experts=num_experts,
            top_k=top_k,
        ):
            self.fused_router = PreparedFusedSigmoidRouter(
                chunk_source,
                weights.router,
                weights.router_bias,
                top_k=top_k,
                routed_scaling_factor=config.routed_scaling_factor,
            )
            # Keep zero-extra-weight b12x bf16_gemv projection for Wave 9A k=0.5 ZS prefetch
            # (avoids bare F.linear Inductor autotuner relocation failure across TP ranks!).
            self.router_proj = UnquantizedProjection(
                chunk_source,
                weights.router,
                router_logits_ex,
                session=session,
                name=name + ".router_pred",
            ).functional(session=session)
            self.router = None
        else:
            self.fused_router = None
            if isinstance(weights.router, RowFP8Weight):
                self.router_proj = PreparedRowFP8Projection(
                    chunk_source,
                    weights.router,
                    router_logits_ex,
                    unit_scale=unit_scale,
                    session=session,
                    name=name + ".router",
                ).functional(session=session)
            else:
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

        from .exlr8_loader import Exlr8SharedExpertWeights

        if isinstance(weights.shared_up, Exlr8SharedExpertWeights):
            from .ergo_exlr8_ep8_sm89 import PreparedExlr8SharedMLP

            shared_mlp = PreparedExlr8SharedMLP(source, weights.shared_up)
        elif isinstance(weights.shared_up, RowFP8Weight):
            shared_mlp = PreparedRowFP8Relu2MLP(
                source,
                weights.shared_up,
                weights.shared_down,
                shared_up_ex,
                shared_act_ex,
                shared_partial_ex,
                unit_scale=unit_scale,
                session=session,
                name=name + ".shared",
            )
        elif isinstance(weights.shared_up, torch.Tensor):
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
        else:
            shared_mlp = _PreparedMxfp8Relu2MLP(
                source,
                weights.shared_up,
                weights.shared_down,
                shared_up_ex,
                shared_act_ex,
                shared_partial_ex,
                session=session,
                name=name + ".shared",
                workspace=workspace,
                examples=examples,
                role_prefix="ergo.moe.shared",
            )

        if self._is_exlr8_ep8:
            try:
                from .ergo_exlr8_ep8_sm89 import PreparedExlr8Ep8RoutedExperts
            except ImportError as exc:
                raise NotImplementedError(
                    "EXLR8 EP8 CUDA runtime requires kernel module "
                    "'hyperflare_recipes.recipes.ergo.ergo_exlr8_ep8_sm89.PreparedExlr8Ep8RoutedExperts' "
                    "accepting (source, weights.experts: Exlr8RoutedExpertsWeights, "
                    "expert_output_norm [32, 8192] F32, routes_ids [T, top_k] I32, eps=config.eps)"
                ) from exc
            self.experts = PreparedExlr8Ep8RoutedExperts(
                source,
                weights.experts,
                weights.expert_output_norm,
                routes_scratch.ids,
                eps=config.eps,
            )
            self.route_reduce = None
            self.finalize = None
            self.shared_overlap = None
            self.shared_mlp = shared_mlp.functional(session=session)
            self._shared_supports_out = isinstance(weights.shared_up, (RowFP8Weight, Exlr8SharedExpertWeights))
            self._two_mb = bool(two_mb)
            self._overlap_shared_reduce_pass2 = bool(self._two_mb)
            overlap_dec_min = int(os.getenv("FLARE_ERGO_EXLR8_OVERLAP_SH_AR_MIN_TOKENS", "16"))
            is_all_vram = getattr(weights.experts, "host_w_up", None) is None
            self._overlap_shared_reduce_decode = bool(
                not self._two_mb
                and overlap_dec_min > 0
                and tokens >= overlap_dec_min
                and is_all_vram
            )
            if self._two_mb or self._overlap_shared_reduce_decode:
                self._ar_stream_handle = -1
                shared_reduced_ex = example("shared_reduced", (tokens, hidden))
                routed_partial_ex = example("routed_partial", (tokens, hidden))
                routed_reduced_ex = example("routed_reduced", (tokens, hidden))
                self.shared_reduce = PreparedChunkedAllReduce(
                    shared_partial_ex,
                    shared_reduced_ex,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".shared_reduce",
                ).functional(session=session)
                self.routed_reduce = PreparedChunkedAllReduce(
                    routed_partial_ex,
                    routed_reduced_ex,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".routed_reduce",
                ).functional(session=session)
                self.moe_shared_reduce = None
            else:
                self.shared_reduce = None
                self.routed_reduce = None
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
        elif self._is_tfq5_ep8:
            self.experts = PreparedTfq5Ep8RoutedExperts(
                source,
                weights.experts,
                weights.expert_output_norm,
                routes_scratch.ids,
                eps=config.eps,
            )
            self.route_reduce = None
            self.finalize = None
            self.shared_overlap = None
            self.shared_mlp = shared_mlp.functional(session=session)
            overlap_shared_env = os.getenv("FLARE_ERGO_EP8_OVERLAP_SHARED_REDUCE", "1").strip().lower() not in (
                "0", "false", "no", "off"
            )
            self._two_mb = bool(two_mb)
            self._overlap_shared_reduce_pass2 = bool(
                self._two_mb or (overlap_shared_env and tokens >= 512 and self.experts.has_cold_prefetch)
            )
            if self._overlap_shared_reduce_pass2:
                self._ar_stream_handle = -1
                shared_reduced_ex = example("shared_reduced", (tokens, hidden))
                routed_partial_ex = example("routed_partial", (tokens, hidden))
                routed_reduced_ex = example("routed_reduced", (tokens, hidden))
                self.shared_reduce = PreparedChunkedAllReduce(
                    shared_partial_ex,
                    shared_reduced_ex,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".shared_reduce",
                ).functional(session=session)
                self.routed_reduce = PreparedChunkedAllReduce(
                    routed_partial_ex,
                    routed_reduced_ex,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".routed_reduce",
                ).functional(session=session)
                self.moe_shared_reduce = None
            else:
                self.shared_reduce = None
                self.routed_reduce = None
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
        elif self._is_tfq5_ep2tp4:
            sock_world = int(weights.experts.sock_world)
            if sock_rs_runtime is not None:
                cap_rows = (int(sock_rs_runtime.max_bytes) // (hidden * 2)) // sock_world * sock_world
            else:
                cap_rows = tokens * top_k
            r_cap = ep2tp4_route_cap(
                tokens,
                top_k,
                sock_world=sock_world,
                is_prefill=bool(is_prefill),
                chunk_rows=max(sock_world, cap_rows),
            )
            partial_routes_ex = example("ep2tp4_partial_routes", (r_cap, hidden))
            use_sock_oneshot = bool(
                (not is_prefill)
                and (sock_oneshot_runtime is not None)
                and (r_cap * hidden * 2 <= int(sock_oneshot_runtime.max_size))
            )
            self._sock_rs_is_full_ar = use_sock_oneshot
            if use_sock_oneshot:
                reduced_routes_ex = example("ep2tp4_reduced_routes", (r_cap, hidden))
                self.sock_rs = PreparedChunkedAllReduce(
                    partial_routes_ex,
                    reduced_routes_ex,
                    runtime=sock_oneshot_runtime,
                    session=session,
                    coordinator=coordinator,
                    name=name + ".sock_ar",
                ).functional(session=session)
                sock_chunk_rows = r_cap
            else:
                recv_shard_ex = example("ep2tp4_recv_shard", (r_cap // sock_world, hidden))
                self.sock_rs = PreparedChunkedReduceScatter(
                    partial_routes_ex,
                    recv_shard_ex,
                    runtime=sock_rs_runtime,
                    session=session,
                    coordinator=coordinator,
                    name=name + ".sock_rs",
                ).functional(session=session)
                sock_chunk_rows = self.sock_rs.chunk_rows
            self.experts = PreparedTfq5Ep2Tp4RoutedExperts(
                weights.experts,
                weights.expert_output_norm,
                max_tokens=tokens,
                top_k=top_k,
                eps=config.eps,
                device=device,
                is_prefill=bool(is_prefill),
                r_cap=r_cap,
                chunk_rows=sock_chunk_rows,
                router_bias=weights.router_bias,
            )
            self.route_reduce = None
            self.finalize = None
            self.shared_overlap = None
            self.shared_mlp = shared_mlp.functional(session=session)
            self._two_mb = bool(two_mb)
            self._overlap_shared_reduce_ep2tp4 = bool(self._two_mb or self.experts.use_p5k)
            if self._overlap_shared_reduce_ep2tp4:
                self._ar_stream_handle = -1
                shared_reduced_ex = example("shared_reduced", (tokens, hidden))
                routed_partial_ex = example("routed_partial", (tokens, hidden))
                routed_reduced_ex = example("routed_reduced", (tokens, hidden))
                self.shared_reduce = PreparedChunkedAllReduce(
                    shared_partial_ex,
                    shared_reduced_ex,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".shared_reduce",
                ).functional(session=session)
                self.routed_reduce = PreparedChunkedAllReduce(
                    routed_partial_ex,
                    routed_reduced_ex,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".routed_reduce",
                ).functional(session=session)
                self.moe_shared_reduce = None
            else:
                self.shared_reduce = None
                self.routed_reduce = None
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
            if self._is_tfq5:
                self.experts = PreparedTfq5RoutedExperts(
                    chunk_source,
                    weights.experts,
                    routes_scratch.ids,
                    routes_scratch.weights,
                    raw_routes_ex,
                    session=session,
                    name=name + ".experts",
                    workspace=workspace,
                ).functional(session=session)
            else:
                self.experts = PreparedRoutedExperts(
                    chunk_source,
                    weights.experts,
                    routes_scratch.ids,
                    routes_scratch.weights,
                    raw_routes_ex,
                    session=session,
                    name=name + ".experts",
                    workspace=workspace,
                    router_plan=self.router.plan,
                ).functional(session=session)

            route_width = top_k * hidden
            selected_route_runtime = resolve_route_runtime(route_runtime, chunk)
            self.route_reduce = PreparedChunkedAllReduce(
                raw_routes_ex.view(chunk, route_width),
                reduced_routes_ex.view(chunk, route_width),
                runtime=selected_route_runtime,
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

            shared_reduced_ex = example("shared_reduced", (tokens, hidden))
            if overlap and tokens <= 256 and not self._is_tfq5:
                self.shared_overlap = ConcurrentSharedExpert(
                    shared_mlp,
                    parallel_plans=(self.router_proj.plan, self.experts.plan),
                    session=session,
                    workspace=workspace,
                ).functional(session=session)
                self.shared_mlp = None
            else:
                self.shared_overlap = None
                self.shared_mlp = shared_mlp.functional(session=session)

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

    def _route(self, h: torch.Tensor, live: torch.Tensor):
        if self.fused_router is not None:
            return self.fused_router(h)
        router_logits = self.router_proj(h)
        return self.router(router_logits, num_valid_tokens=live)

    def predict_router_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Compute BF16 router logits [T, E] for Wave 9A k=0.5 Zero-Shot prefetch (uses b12x projection, zero Inductor autotuner)."""
        return self.router_proj(h)

    def _forward_routed_chunk(
        self, hidden: torch.Tensor, live_count: torch.Tensor, *, staged_w=None, staged_e2s=None
    ) -> torch.Tensor:
        routes = self._route(hidden, live_count)
        partial_routes = (
            self.experts(
                hidden, routes.ids, routes.weights, live_count, staged_w=staged_w, staged_e2s=staged_e2s
            )
            if self._is_tfq5
            else self.experts(hidden, routes.ids, routes.weights)
        )
        reduced_routes = self.route_reduce(partial_routes.view(self.chunk, self.top_k * self.hidden)).view(
            self.chunk, self.top_k, self.hidden
        )
        return self.finalize.run(reduced_routes, routes.weights, routes.ids, live_count)

    def forward_2mb_pre_moe(self, hidden_m: torch.Tensor, live_m: torch.Tensor):
        """2-MB Ping-Pong pre-MoE: router + shared_mlp on microbatch M."""
        routes = self._route(hidden_m, live_m)
        shared_partial = self.shared_mlp(hidden_m)
        return routes, shared_partial

    def run_d2d_install(
        self,
        dep: torch.Tensor,
        *,
        stage_buf: torch.Tensor,
        dyn_plan_buf: torch.Tensor,
    ) -> None:
        if self._is_tfq5_ep8 or (self._is_exlr8_ep8 and getattr(self.experts, "is_elastic_ep8", False)):
            self.experts.run_d2d_install(dep, stage_buf=stage_buf, dyn_plan_buf=dyn_plan_buf)
        elif self._is_tfq5_ep2tp4:
            self.experts.run_d2d_install(dep, stage_buf=stage_buf, plan_buf=dyn_plan_buf)

    def forward_2mb_ep2tp4_moe(
        self,
        hidden_m: torch.Tensor,
        routes,
        live_m: torch.Tensor,
        *,
        stage_buf: torch.Tensor,
        dyn_plan_buf: torch.Tensor,
        accum_freq: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """2-MB Ping-Pong EP2xTP4 MoE on microbatch M returning (partial_routes, route_to_pos)."""
        return self.experts.run_prefill(
            hidden_m,
            routes.ids,
            live_m,
            stage_buf=stage_buf,
            plan_buf=dyn_plan_buf,
            accum_freq=accum_freq,
        )

    def forward_2mb_moe(
        self,
        hidden_m: torch.Tensor,
        routes,
        live_m: torch.Tensor,
        *,
        stage_buf: torch.Tensor | None = None,
        dyn_plan_buf: torch.Tensor | None = None,
        accum_freq: bool = False,
    ) -> torch.Tensor:
        """2-MB Ping-Pong single-pass 32-expert MoE on microbatch M."""
        if self._is_exlr8_ep8 and not getattr(self.experts, "is_elastic_ep8", False):
            return self.experts(hidden_m, routes.ids, routes.weights, live_m)
        return self.experts.run_single_pass_all(
            hidden_m,
            routes.ids,
            routes.weights,
            live_m,
            stage_buf=stage_buf,
            dyn_plan_buf=dyn_plan_buf,
            accum_freq=accum_freq,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        metadata,
        *,
        stage_buf: torch.Tensor | None = None,
        prefetch_tok_b: torch.Tensor | None = None,
        dyn_plan_buf: torch.Tensor | None = None,
        accum_freq: bool = False,
        run_d2d_install: bool = False,
        zs_plan_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        live = metadata.live_counts[:1]
        if self._is_tfq5_ep2tp4:
            routes = self._route(hidden, live)
            shared_partial = self.shared_mlp(hidden)
            if self.experts.use_p5k:
                pend_sh = self.shared_reduce.start_on_stream(
                    shared_partial, self._ar_stream_handle, dependencies=(routes.ids,)
                )
                partial_moe, route_to_pos = self.experts.run_prefill(
                    hidden,
                    routes.ids,
                    live,
                    stage_buf=stage_buf,
                    plan_buf=dyn_plan_buf,
                    accum_freq=accum_freq,
                )
                shared = self.shared_reduce.join_stream(pend_sh, partial_moe, self._ar_stream_handle)
                recv_shard = self.sock_rs(partial_moe)
                if run_d2d_install and stage_buf is not None and dyn_plan_buf is not None:
                    self.experts.run_d2d_install(recv_shard, stage_buf=stage_buf, plan_buf=dyn_plan_buf)
                routed_local = self.experts.run_finalize(
                    recv_shard, routes.ids, routes.weights, route_to_pos, live
                )
                routed = self.routed_reduce(routed_local)
                return routed, shared
            partial_moe, route_to_pos, num_active_routes = self.experts.run_decode(
                hidden,
                routes.ids,
                live,
                stage_buf=stage_buf,
                zs_plan_buf=zs_plan_buf,
            )
            recv_shard = self.sock_rs(partial_moe)
            routed_local = self.experts.run_finalize(
                recv_shard,
                routes.ids,
                routes.weights,
                route_to_pos,
                live,
                num_active_routes=num_active_routes,
                full_ar_mode=self._sock_rs_is_full_ar,
            )
            packed = torch.cat((routed_local, shared_partial), dim=0)
            reduced = self.moe_shared_reduce(packed)
            routed, shared = reduced.split(self.tokens, dim=0)
            return routed, shared
        if self._is_exlr8_ep8:
            routes = self._route(hidden, live)
            if self._overlap_shared_reduce_decode:
                shared_partial = self.shared_mlp(hidden)
                pend_sh = self.shared_reduce.start_on_stream(
                    shared_partial, self._ar_stream_handle, dependencies=(routes.ids,)
                )
                routed_local = self.experts(hidden, routes.ids, routes.weights, live)
                shared = self.shared_reduce.join_stream(pend_sh, routed_local, self._ar_stream_handle)
                routed = self.routed_reduce(routed_local)
                return routed, shared
            # M-10: Pre-allocate contiguous [2, T, H] to eliminate 63 torch.cat D2D copies/step.
            # Keep moe_shared_reduce strictly AFTER experts (ZERO P2P || cold-expert PCIe contention!).
            use_single_pass = bool(
                getattr(self.experts, "is_elastic_ep8", False)
                and stage_buf is not None
                and dyn_plan_buf is not None
            )
            if self._shared_supports_out:
                packed = torch.empty((2, self.tokens, hidden.shape[1]), dtype=hidden.dtype, device=hidden.device)
                self.shared_mlp(hidden, out=packed[1])
                if use_single_pass:
                    routed_local = self.experts.run_single_pass_all(
                        hidden,
                        routes.ids,
                        routes.weights,
                        live,
                        stage_buf=stage_buf,
                        dyn_plan_buf=dyn_plan_buf,
                        accum_freq=accum_freq,
                        out=packed[0],
                    )
                    if run_d2d_install:
                        self.experts.run_d2d_install(
                            routed_local, stage_buf=stage_buf, dyn_plan_buf=dyn_plan_buf
                        )
                else:
                    self.experts(hidden, routes.ids, routes.weights, live, out=packed[0])
                reduced = self.moe_shared_reduce(packed.view(2 * self.tokens, hidden.shape[1]))
            else:
                shared_partial = self.shared_mlp(hidden)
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
                packed = torch.cat((routed_local, shared_partial), dim=0)
                reduced = self.moe_shared_reduce(packed)
            routed, shared = reduced.split(self.tokens, dim=0)
            return routed, shared
        if self._is_tfq5_ep8:
            routes = self._route(hidden, live)
            shared_partial = self.shared_mlp(hidden)
            if self._overlap_shared_reduce_pass2 and stage_buf is not None:
                from .ergo_tfq5_ep8_sm89 import ep8_ce_prefetch_join

                # Pass 1 (resident experts) overlaps Half-B H2D SM-copy on copy_stream
                routed_hot = self.experts.run_pass1(
                    hidden, routes.ids, routes.weights, live, dyn_plan_buf=dyn_plan_buf, accum_freq=accum_freq
                )
                # Join H2D SM-copy BEFORE any P2P DmaAllReduce (strict H2D-vs-P2P isolation invariant!)
                if prefetch_tok_b is not None:
                    ep8_ce_prefetch_join(routed_hot, prefetch_tok_b, stage_buf)
                # Overlap shared_reduce on HIGH-PRIORITY (-3) ar_stream || Pass 2 on normal-priority (0) main_stream!
                ar_ptr = self._ar_stream_handle
                pend_sh = self.shared_reduce.start_on_stream(
                    shared_partial, ar_ptr, dependencies=(routed_hot,)
                )
                routed_local = self.experts.run_pass2_sync(
                    hidden,
                    routes.ids,
                    routes.weights,
                    live,
                    routed_hot,
                    stage_buf=stage_buf,
                    dyn_plan_buf=dyn_plan_buf,
                )
                if run_d2d_install and dyn_plan_buf is not None:
                    self.experts.run_d2d_install(routed_local, stage_buf=stage_buf, dyn_plan_buf=dyn_plan_buf)
                shared = self.shared_reduce.join_stream(pend_sh, routed_local, ar_ptr)
                routed = self.routed_reduce(routed_local)
                return routed, shared
            routed_local = self.experts(
                hidden,
                routes.ids,
                routes.weights,
                live,
                stage_buf=stage_buf,
                prefetch_tok_b=prefetch_tok_b,
                dyn_plan_buf=dyn_plan_buf,
                accum_freq=accum_freq,
            )
            if run_d2d_install and stage_buf is not None and dyn_plan_buf is not None:
                self.experts.run_d2d_install(routed_local, stage_buf=stage_buf, dyn_plan_buf=dyn_plan_buf)
            packed = torch.cat((routed_local, shared_partial), dim=0)
            reduced = self.moe_shared_reduce(packed)
            routed, shared = reduced.split(self.tokens, dim=0)
            return routed, shared
        if self.chunk == self.tokens:
            pending_shared = self.shared_overlap.start(hidden) if self.shared_overlap is not None else None
            routes = self._route(hidden, live)
            partial_routes = (
                self.experts(hidden, routes.ids, routes.weights, live)
                if self._is_tfq5
                else self.experts(hidden, routes.ids, routes.weights)
            )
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
        staged_w, staged_e2s = self.experts.stage_uncached_for_prefill() if self._is_tfq5 else (None, None)
        routed_parts = []
        for start in range(0, self.tokens, self.chunk):
            slice_live = (live - start).clamp(0, self.chunk).to(live.dtype)
            routed_parts.append(
                self._forward_routed_chunk(
                    hidden[start : start + self.chunk], slice_live, staged_w=staged_w, staged_e2s=staged_e2s
                )
            )
        del staged_w, staged_e2s
        routed = torch.cat(routed_parts, dim=0)
        shared = self.shared_reduce(self.shared_mlp(hidden))
        return routed, shared
