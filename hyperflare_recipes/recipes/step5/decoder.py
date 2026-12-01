# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Step-5 layers with FP32 residuals, expert overlap, and vocabulary sharding."""

from dataclasses import dataclass
import math
import os

import torch

from ignition.components.collectives import PreparedAllReduce, PreparedAllReduceRMSNorm
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import (
    CachedRoutedExpertWeights,
    PreparedCachedRoutedExperts,
    PreparedRoutedExperts,
    PreparedRouter,
    RouterScratch,
)
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.sm89 import is_sm89
from ignition.preparation.tuning import register_finalizer

from .attention import AttentionScratch, PreparedAttention


def prefer_split_collectives(device, world_size: int) -> bool:
    """Prefer split Hier-4+4 AllReduce + RMSNorm over flat fused pull on SM89 TP8."""
    raw = os.environ.get("FLARE_SM89_STEP5_SPLIT_AR", "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    return is_sm89(device) and int(world_size) == 8


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    local_embedding: torch.Tensor
    normalized: torch.Tensor
    residual: torch.Tensor
    attention: AttentionScratch
    dense: MLPScratch
    shared: MLPScratch
    router_logits: torch.Tensor
    router: RouterScratch
    experts: torch.Tensor
    partial: torch.Tensor
    reduced: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, samples, context, device, *, buffers=None, examples=None, dcp_size=1):
        from ignition.preparation.scratch import GraphBufferPool

        c = config.text
        width = config.vocabulary_partition(shard)[2]
        if examples is not None:
            def decl(role, *shape, dtype=torch.bfloat16):
                nbytes = math.prod(shape) * dtype.itemsize
                key = ("bytes", role, device)
                backing = examples.get(key)
                if backing is None or backing.numel() < nbytes:
                    backing = examples[key] = torch.zeros(nbytes, dtype=torch.uint8, device=device)
                return backing[:nbytes].view(dtype).view(shape)

            # Allocate attention first so selected_tokens/partial establish max role sizes.
            attention = AttentionScratch.allocate(config, shard, tokens, context, device, requests=samples,
                                                  examples=examples, dcp_size=dcp_size)
            normalized = decl("a", tokens, config.hidden)
            hidden = decl("a", samples, config.hidden)
            residual = decl("b", tokens, config.hidden, dtype=torch.float32)
            reduced = decl("b", tokens, config.hidden, dtype=torch.float32)
            embedding = decl("b", tokens, config.hidden)
            router_logits = decl("b", tokens, c["moe_num_experts"], dtype=torch.float32)
            partial = decl("c", tokens, config.hidden, dtype=torch.float32)
            local_embedding = decl("c", tokens, config.hidden // shard.world_size)
            logits = decl("c", samples, config.vocabulary)
            local_logits = decl("d", samples, width)
            experts = decl("e", tokens, config.hidden)
            dense_inter = c["intermediate_size"] // shard.world_size
            shared_inter = c["share_expert_dim"] // shard.world_size
            dense = MLPScratch(decl("b", tokens, 2 * dense_inter), decl("c", tokens, dense_inter),
                               decl("d", tokens, config.hidden))
            shared = MLPScratch(decl("b", tokens, 2 * shared_inter), decl("c", tokens, shared_inter),
                                decl("d", tokens, config.hidden))
            router = RouterScratch(
                decl("e", tokens, c["moe_top_k"], dtype=torch.float32),
                decl("c", tokens, c["moe_top_k"], dtype=torch.int32),
                decl("d", tokens, c["moe_top_k"], dtype=torch.float32),
            )
            return cls(embedding, local_embedding, normalized, residual, attention, dense, shared,
                router_logits, router, experts, partial, reduced, hidden, local_logits, logits)

        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()
        def zeros(rows, columns, dtype=torch.bfloat16, *, cursor=buffers):
            return cursor.zeros((rows, columns), dtype)
        embedding, local_embedding = zeros(tokens, config.hidden), zeros(tokens, config.hidden // shard.world_size)
        normalized, residual = zeros(tokens, config.hidden), zeros(tokens, config.hidden, torch.float32)
        reduced = zeros(tokens, config.hidden, torch.float32)
        attn, dense_stage, routed_stage = (buffers.fork() for _ in range(3))
        attention = AttentionScratch.allocate(config, shard, tokens, context, device, requests=samples,
                                              buffers=attn, dcp_size=dcp_size)
        dense = MLPScratch.allocate(tokens, config.hidden, c["intermediate_size"] // shard.world_size, device, buffers=dense_stage)
        shared = MLPScratch.allocate(tokens, config.hidden, c["share_expert_dim"] // shard.world_size, device, buffers=routed_stage)
        router_logits = zeros(tokens, c["moe_num_experts"], torch.float32, cursor=routed_stage)
        router = RouterScratch.allocate(tokens, device, experts=c["moe_num_experts"], top_k=c["moe_top_k"], buffers=routed_stage)
        experts = zeros(tokens, config.hidden, cursor=routed_stage)
        partial = zeros(tokens, config.hidden, torch.float32, cursor=routed_stage)
        buffers.join(attn, dense_stage, routed_stage)
        return cls(embedding, local_embedding, normalized, residual, attention, dense, shared,
            router_logits, router, experts, partial, reduced, zeros(samples, config.hidden),
            zeros(samples, width), zeros(samples, config.vocabulary))

    def rows(self, tokens, samples):
        return type(self)(*(getattr(self, field).rows(tokens) if field in ("attention", "dense", "shared", "router")
            else getattr(self, field)[:samples if field in ("hidden", "local_logits", "logits") else tokens]
            for field in self.__dataclass_fields__))


class PreparedFeedForward(torch.nn.Module):
    def __init__(self, layer, weights, config, scratch, *, runtime, coordinator, session, name, workspace, overlap,
                 reduce_output=True, activation_mode="auto", mode="decode"):
        super().__init__()
        self.scratch = scratch
        self.is_functional = False
        source = scratch.normalized
        source_rows = source.shape[0]
        routed = weights.experts is not None
        self.has_experts = routed
        mlp_scratch = scratch.shared if routed else scratch.dense
        self.mlp = PreparedMLP(source, weights.mlp, mlp_scratch.gate_up, mlp_scratch.intermediate, mlp_scratch.output,
            session=session, name=name + ".shared" if routed else name + ".dense", workspace=workspace,
            swiglu_limit=config.text["swiglu_limits_shared" if routed else "swiglu_limits"][layer],
            round_silu=False, clamp_after_silu=True, activation_mode=activation_mode)
        self.experts = self.concurrent = None
        if routed:
            c = config.text
            self.router_projection = UnquantizedProjection(source, weights.router, scratch.router_logits,
                                                           session=session, name=name + ".router")
            self.router = PreparedRouter(scratch.router_logits, scratch.router, session=session, name=name + ".route",
                score_func="sigmoid", renormalize=True, routed_scaling_factor=c["moe_router_scaling_factor"],
                correction_bias=weights.correction)
            if isinstance(weights.experts, CachedRoutedExpertWeights):
                self.experts = PreparedCachedRoutedExperts(
                    source, weights.experts, scratch.router.ids, scratch.router.weights,
                    scratch.experts, session=session, name=name + ".experts", workspace=workspace,
                    router_plan=self.router.plan, mode=mode)
            else:
                self.experts = PreparedRoutedExperts(source, weights.experts, scratch.router.ids, scratch.router.weights,
                    scratch.experts, session=session, name=name + ".experts", workspace=workspace,
                    router_plan=self.router.plan)
            if overlap and source_rows <= 256:
                self.concurrent = ConcurrentSharedExpert(self.mlp, parallel_plans=(self.router_projection.plan,
                    self.router.plan, *getattr(self.experts, "parallel_plans", (self.experts.plan,))),
                    session=session, workspace=workspace)
                def finalize_overlap():
                    binding = getattr(self.experts, "binding", None)
                    self.concurrent.defer_launch = (
                        source_rows <= 2 and binding is not None and binding.implementation == "micro")
                register_finalizer(session, finalize_overlap, workspace=workspace)
        self.bf16_reduce = bool(reduce_output and not routed and is_sm89(source.device))
        if reduce_output:
            if self.bf16_reduce:
                reduced_bf16 = (
                    scratch.reduced.reshape(-1)
                    .view(torch.bfloat16)[:scratch.dense.output.numel()]
                    .view_as(scratch.dense.output)
                )
                self.reduction = PreparedAllReduce(scratch.dense.output, reduced_bf16, runtime=runtime,
                                                   coordinator=coordinator, session=session, name=name + ".reduce")
            else:
                self.reduction = PreparedAllReduce(scratch.partial, scratch.reduced, runtime=runtime,
                                                   coordinator=coordinator, session=session, name=name + ".reduce")
        else:
            self.reduction = None

    def functional(self, *, session):
        if not self.is_functional:
            if self.concurrent is not None:
                self.concurrent.functional(session=session)
            else:
                self.mlp.functional(session=session)
            if self.experts is not None:
                self.router_projection.functional(session=session)
                self.router.functional(session=session)
                self.experts.functional(session=session)
            if self.reduction is not None:
                self.reduction.functional(session=session)
            self.scratch = None
            self.is_functional = True
        return self

    def forward(self, hidden):
        if self.is_functional:
            if not self.has_experts:
                projected = self.mlp(hidden)
                if self.reduction is None:
                    return projected
                if self.bf16_reduce:
                    return self.reduction(projected)
                return self.reduction(projected.float()).bfloat16()
            pending = None if self.concurrent is None else self.concurrent.start(hidden)
            routes = self.router(self.router_projection(hidden))
            routed = self.experts(hidden, routes.ids, routes.weights)
            shared = self.mlp(hidden) if pending is None else self.concurrent.finish(pending, routed)
            partial = shared.float() + routed.float()
            if self.reduction is None:
                return partial
            return self.reduction(partial)
        s = self.scratch
        s.normalized.copy_(hidden)
        if self.experts is None:
            projected = self.mlp(s.normalized)
            if self.reduction is None:
                return projected
            if self.bf16_reduce:
                return self.reduction(projected)
            s.partial.copy_(projected)
        else:
            if self.concurrent is not None:
                self.concurrent.start(s.normalized)
            self.router(self.router_projection(s.normalized))
            routed = self.experts()
            shared = self.mlp(s.normalized) if self.concurrent is None else self.concurrent.finish(s.normalized, routed)
            s.partial.copy_(shared.float() + routed.float())
        if self.reduction is None:
            return s.partial
        reduced = self.reduction(s.partial)
        return reduced.bfloat16() if self.experts is None else reduced


class PreparedDecoderLayer(torch.nn.Module):
    def __init__(self, weights, attention, feed_forward, scratch, epsilon, *, session, name, accumulate=False,
                 runtime=None, coordinator=None, input_normalized=False, next_norm=None):
        super().__init__()
        self.attention, self.feed_forward = attention, feed_forward
        self.is_functional = False
        self.input_norm = None if input_normalized else PreparedRMSNorm(scratch.residual, weights.input_norm, scratch.normalized,
            eps=epsilon, session=session, name=name + ".input_norm", zero_centered=True,
            residual=scratch.reduced if accumulate else None)
        self.fused_attention = attention.reduction is None
        if self.fused_attention:
            self.post_attention_norm = PreparedAllReduceRMSNorm(scratch.attention.projected_output, scratch.residual,
                weights.post_attention_norm, scratch.normalized, eps=epsilon, runtime=runtime, coordinator=coordinator,
                session=session, name=name + ".attention_reduce_norm", zero_centered=True, reduction_dtype=torch.bfloat16)
        else:
            self.post_attention_norm = PreparedRMSNorm(scratch.residual, weights.post_attention_norm, scratch.normalized,
                eps=epsilon, session=session, name=name + ".post_attention_norm", zero_centered=True,
                residual=scratch.attention.projected_output)
        mlp_output = scratch.dense.output if weights.experts is None else scratch.partial
        self.output_norm = None if next_norm is None else PreparedAllReduceRMSNorm(mlp_output, scratch.residual,
            next_norm, scratch.normalized, eps=epsilon, runtime=runtime, coordinator=coordinator, session=session,
            name=name + ".mlp_reduce_norm", zero_centered=True,
            reduction_dtype=torch.bfloat16 if weights.experts is None else None)

    def functional(self, *, session):
        if not self.is_functional:
            if self.input_norm is not None:
                self.input_norm = self.input_norm.functional()
            self.attention.functional(session=session)
            if self.fused_attention:
                self.post_attention_norm.functional(session=session)
            else:
                self.post_attention_norm = self.post_attention_norm.functional()
            self.feed_forward.functional(session=session)
            if self.output_norm is not None:
                self.output_norm.functional(session=session)
            self.is_functional = True
        return self

    def forward(self, residual, update=None, metadata=None, *, proposal=None):
        if self.is_functional:
            hidden = update if self.input_norm is None else self.input_norm(residual, update)
            attended, record = self.attention(hidden, metadata, proposal=proposal)
            normalized = (self.post_attention_norm(attended, residual) if self.fused_attention
                          else self.post_attention_norm(residual, attended))
            update = self.feed_forward(normalized)
            if self.output_norm is not None:
                update = self.output_norm(update, residual)
            return update, record
        hidden = update if self.input_norm is None else self.input_norm(residual, update)
        attended = self.attention(hidden)
        normalized = (self.post_attention_norm(attended, residual) if self.fused_attention
                      else self.post_attention_norm(residual, attended))
        update = self.feed_forward(normalized)
        return update if self.output_norm is None else self.output_norm(update, residual)


class PreparedDecoder:
    def __init__(self, weights, scratch, metadata, pool, *, mode, runtime, embedding_runtime, vocabulary_runtime,
                 coordinator, session, name, workspace, overlap=True, vision=None, scoring=None, return_embedded=False,
                 dcp=None):
        self.weights, self.scratch, self.pool = weights, scratch, pool
        self.vision = vision if mode == "prefill" else None
        self.return_embedded = bool(return_embedded)
        self.auxiliary = scratch.embedding if weights.draft is not None else None
        self.embedding = PreparedShardedEmbedding(weights.embedding, metadata.token_ids, scratch.local_embedding,
            scratch.embedding, runtime=embedding_runtime, coordinator=coordinator, session=session,
            name=name + ".embedding", num_rows=metadata.live_counts[:1]).functional(session=session, dynamic_inputs=True)
        self.layers = []
        fused = (
            False
            if prefer_split_collectives(scratch.partial.device, weights.shard.world_size)
            else PreparedAllReduceRMSNorm.fits(runtime, scratch.partial)
        )
        for index, w in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            common = {"runtime": runtime, "coordinator": coordinator, "session": session, "workspace": workspace}
            attention = PreparedAttention(index, w, weights.config, weights.shard, scratch.normalized,
                scratch.attention, metadata, pool, mode=mode, name=prefix + ".attention", reduce_output=not fused,
                dcp=dcp, **common)
            next_norm = weights.layers[index + 1].input_norm if fused and index + 1 < len(weights.layers) else None
            feed_forward = PreparedFeedForward(index, w, weights.config, scratch, name=prefix + ".mlp",
                                               overlap=overlap, reduce_output=next_norm is None, mode=mode, **common)
            self.layers.append(PreparedDecoderLayer(w, attention, feed_forward, scratch,
                weights.config.text["rms_norm_eps"], session=session, name=prefix, accumulate=index > 0,
                runtime=runtime, coordinator=coordinator, input_normalized=fused and index > 0,
                next_norm=next_norm).functional(session=session))
        self.norm = PreparedRMSNorm(scratch.hidden, weights.norm, scratch.hidden,
            eps=weights.config.text["rms_norm_eps"], session=session, name=name + ".norm", zero_centered=True).functional()
        self.scoring = None if scoring is None else scoring.prepare(scratch.embedding, weights.head,
            vocabulary=weights.config.text["vocab_size"], session=session, coordinator=coordinator,
            name=name + ".prompt", copy_source=True).functional(session=session)
        self.score_norm = None if self.scoring is None else PreparedRMSNorm(scratch.embedding, weights.norm,
            scratch.embedding, eps=weights.config.text["rms_norm_eps"], session=session,
            name=name + ".prompt_norm", zero_centered=True).functional()
        self.head = PreparedVocabularyProjection(scratch.hidden, weights.head, scratch.local_logits, scratch.logits,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head").functional(session=session)

    def release_outputs(self):
        self.scratch = self.auxiliary = None

    def __call__(self, metadata):
        local = self.embedding.lookup(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        if self.vision is not None:
            self.vision.inject(metadata, local)
        embedded = self.embedding.gather(local)
        residual = embedded.float()
        update = None
        records = []
        for layer in self.layers:
            update, record = layer(residual, update, metadata)
            records.append(record)
            if layer.output_norm is None:
                # Dense blocks narrow their reduced output before residual addition.
                update = update.float()
        residual.add_(update)
        if self.weights.draft is not None:
            aux_hidden = residual.to(torch.bfloat16)
            auxiliary = (aux_hidden, embedded) if self.return_embedded else aux_hidden
        else:
            auxiliary = None
        # The checkpoint narrows the residual before its final normalization.
        hidden = self.norm(residual[metadata.sample_indices].to(torch.bfloat16))
        if self.scoring is not None:
            self.scoring(self.score_norm(residual.to(torch.bfloat16)))
        logits = self.head(hidden)
        return hidden, logits, auxiliary, tuple(records)

    def commit(self, counts, records, metadata):
        for layer, record in zip(self.layers, records, strict=True):
            layer.attention.commit(counts, record, metadata)
