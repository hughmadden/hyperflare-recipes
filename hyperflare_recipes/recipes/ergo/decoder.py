# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared functional Ergo decoder with FP32 residual stream and TP/EP-sharded logits."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .attention import PreparedAttention, rotary_inv_freq
from .ergo_exl3_ep import PLAN_BUF_ELEMS, ep_prefetch_join
from .exl3_loader import Exl3RoutedExpertsWeights, resolve_exl3_stage_slots
from .moe import PreparedDenseMLP, PreparedMoE
from .residual import PreparedInitialRMSNorm, PreparedResidualBoundary


@dataclass(frozen=True)
class Scratch:
    logits: torch.Tensor
    local_logits: torch.Tensor
    tokens: int

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        tokens: int,
        samples: int,
        device,
        *,
        examples,
        logits_dtype: torch.dtype = torch.float32,
    ):
        width = config.vocabulary_partition(shard)[2]
        return cls(
            logits=declaration_tensor(examples, "ergo.decoder.logits", (samples, config.vocabulary), logits_dtype, device),
            local_logits=declaration_tensor(examples, "ergo.decoder.local_logits", (samples, width), logits_dtype, device),
            tokens=tokens,
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return Scratch(self.logits[:samples], self.local_logits[:samples], tokens)


class PreparedLayer(torch.nn.Module):
    def __init__(
        self,
        index: int,
        weights,
        next_norm_weight: torch.Tensor,
        config,
        shard,
        source: torch.Tensor,
        residual: torch.Tensor,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        route_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
        inv_freq: torch.Tensor,
        unit_scale: torch.Tensor,
        overlap: bool = True,
    ):
        super().__init__()
        self.index = index
        self.is_moe = config.is_moe_layer(index)
        self.attention = PreparedAttention(
            index,
            weights.attention,
            config,
            shard,
            source,
            metadata,
            pool,
            mode=mode,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".attention",
            workspace=workspace,
            examples=examples,
            inv_freq=inv_freq,
            unit_scale=unit_scale,
        )
        self.post_attention = PreparedResidualBoundary(
            source,
            residual,
            post_weight=weights.post_attention_norm,
            branch_coef=weights.post_attention_branch_coef,
            residual_coef=weights.post_attention_residual_coef,
            next_weight=weights.ffn_norm,
            eps=config.eps,
            examples=examples,
        )
        if self.is_moe:
            self.feed_forward = PreparedMoE(
                weights.feed_forward,
                config,
                shard,
                source,
                metadata,
                runtime=runtime,
                route_runtime=route_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".feed_forward",
                workspace=workspace,
                examples=examples,
                overlap=overlap,
            )
            shared_scale = weights.feed_forward.shared_output_norm
        else:
            self.feed_forward = PreparedDenseMLP(
                weights.feed_forward,
                config,
                shard,
                source,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".feed_forward",
                workspace=workspace,
                examples=examples,
            )
            shared_scale = None
        self.post_ffn = PreparedResidualBoundary(
            source,
            residual,
            post_weight=weights.post_ffn_norm,
            branch_coef=weights.post_ffn_branch_coef,
            residual_coef=weights.post_ffn_residual_coef,
            next_weight=next_norm_weight,
            eps=config.eps,
            shared_scale=shared_scale,
            examples=examples,
        )
        self._ep_prefetch = bool(
            self.is_moe
            and mode == "prefill"
            and getattr(self.feed_forward, "_is_exl3_ep", False)
            and self.feed_forward.experts.has_cold_prefetch
        )

    def forward(
        self,
        residual: torch.Tensor,
        hidden: torch.Tensor,
        metadata,
        *,
        accum_d2d_freq: bool = False,
        run_d2d_install: bool = False,
        stage_buf: torch.Tensor | None = None,
        plan_buf: torch.Tensor | None = None,
        kv_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        if kv_only:
            self.attention.write_kv_only(hidden, metadata)
            return residual, hidden, None

        if self._ep_prefetch and stage_buf is not None:
            dyn_plan_buf, tok_all = self.feed_forward.experts.start_dyn_prefetch_all(
                hidden, stage_buf, plan_buf=plan_buf
            )
            partial, retained = self.attention.forward_local(hidden, metadata)
            ep_prefetch_join(partial, tok_all, stage_buf, dyn_plan_buf)
            attn_out = self.attention.reduce(partial)
            residual, ffn_input = self.post_attention(attn_out, residual)
            routed, shared = self.feed_forward(
                ffn_input,
                metadata,
                stage_buf=stage_buf,
                dyn_plan_buf=dyn_plan_buf,
                accum_freq=accum_d2d_freq,
                run_d2d_install=run_d2d_install,
            )
            residual, next_input = self.post_ffn(routed, residual, shared=shared)
            return residual, next_input, retained

        attn_out, retained = self.attention(hidden, metadata)
        residual, ffn_input = self.post_attention(attn_out, residual)
        if self.is_moe:
            routed, shared = self.feed_forward(ffn_input, metadata)
            residual, next_input = self.post_ffn(routed, residual, shared=shared)
        else:
            dense_out = self.feed_forward(ffn_input)
            residual, next_input = self.post_ffn(dense_out, residual)
        return residual, next_input, retained

    def commit(self, retained, counts, metadata):
        self.attention.commit(retained, counts, metadata)


class PreparedDecoder:
    """Functional Ergo decoder returning sampled normalized BF16 hidden state and logits."""

    sample: bool = True

    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        route_runtime,
        embedding_runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples=None,
        overlap: bool = True,
        scoring=None,
        vocabulary_parallel: bool = False,
        compact_logits: bool = False,
        sample: bool = True,
    ):
        if compact_logits and not vocabulary_parallel:
            raise ValueError("Ergo compact_logits requires vocabulary_parallel=True")
        if not sample and mode != "prefill":
            raise ValueError("Ergo non-sampling decoder requires prefill mode")
        self.weights = weights
        self.scratch = scratch
        self.pool = pool
        self.mode = mode
        self.sample = bool(sample)
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.compact_logits = bool(compact_logits)
        config = weights.config
        shard = weights.shard
        tokens = scratch.tokens
        samples = scratch.logits.shape[0]
        device = weights.embedding.device
        examples = {} if examples is None else examples

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.decoder." + role, shape, dtype, device)

        local_emb_ex = example("local_embedding", (tokens, config.hidden // shard.world_size), torch.float32)
        residual_ex = example("residual", (tokens, config.hidden), torch.float32)
        hidden_ex = example("hidden", (tokens, config.hidden), torch.bfloat16)
        sampled_ex = example("sampled_hidden", (samples, config.hidden), torch.bfloat16)

        self.auxiliary_layers = () if weights.draft is None else config.draft.auxiliary_layers
        local_hidden = config.hidden // shard.world_size
        self.auxiliary = (
            example("auxiliary", (tokens, local_hidden), torch.bfloat16)
            if self.auxiliary_layers
            else None
        )
        self.auxiliary_projections = {}
        if self.auxiliary_layers:
            aux_part_ex = example("auxiliary_part", (tokens, local_hidden), torch.bfloat16)
            for slot, layer_index in enumerate(self.auxiliary_layers):
                self.auxiliary_projections[layer_index] = prepare_projection(
                    hidden_ex,
                    weights.draft.projection[slot],
                    aux_part_ex,
                    session=session,
                    name=f"{name}.aux_fc{slot}",
                    workspace=workspace,
                ).functional(session=session)

        self.embedding = PreparedShardedEmbedding(
            weights.embedding,
            metadata.token_ids,
            local_emb_ex,
            residual_ex,
            runtime=embedding_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".embedding",
            num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)
        self.initial_norm = PreparedInitialRMSNorm(
            residual_ex,
            weights.layers[0].attention_norm,
            eps=config.eps,
            examples=examples,
        )

        inv_freq = rotary_inv_freq(config.head_dim, config.rope_theta, device)
        unit_scale = persistent_empty((1,), torch.float32, device).fill_(1.0)
        record_numeric_tensor(inv_freq)
        record_numeric_tensor(unit_scale)

        self.layers = []
        for index, layer_weights in enumerate(weights.layers):
            next_norm = weights.layers[index + 1].attention_norm if index + 1 < config.layers else weights.norm
            self.layers.append(
                PreparedLayer(
                    index,
                    layer_weights,
                    next_norm,
                    config,
                    shard,
                    hidden_ex,
                    residual_ex,
                    metadata,
                    pool,
                    mode=mode,
                    runtime=runtime,
                    route_runtime=route_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.layer{index}",
                    workspace=workspace,
                    examples=examples,
                    inv_freq=inv_freq,
                    unit_scale=unit_scale,
                    overlap=overlap,
                )
            )

        # Transient prefill stage_buf in CUDA graph_pool (capped at 24 slots = 480 MiB; 0 B persistent VRAM).
        self._exl3_dynamic_stage_bytes = 0
        if mode == "prefill":
            for lw in weights.layers:
                ex_w = getattr(lw.feed_forward, "experts", None)
                if (
                    isinstance(ex_w, Exl3RoutedExpertsWeights)
                    and ex_w.is_ep
                    and (not ex_w.is_all_resident or ex_w.elastic_min_slots is not None)
                ):
                    el_min = int(ex_w.elastic_min_slots or getattr(weights, "elastic_min_slots", None) or 24)
                    st_slots = resolve_exl3_stage_slots(
                        num_local_experts=int(ex_w.num_local_experts),
                        max_slots=int(ex_w.max_slots),
                        min_slots=el_min,
                    )
                    self._exl3_dynamic_stage_bytes = st_slots * (int(ex_w.up_slot_bytes) + int(ex_w.down_slot_bytes))
                    break

        logits_dtype = scratch.logits.dtype
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                hidden_ex,
                weights.head,
                vocabulary=config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".prompt",
                logits_dtype=logits_dtype,
            )
        )
        if self.sample:
            head_source = hidden_ex if self.compact_logits else sampled_ex
            head_local = scratch.local_logits[:tokens] if self.compact_logits else scratch.local_logits
            head_output = head_local if self.vocabulary_parallel else scratch.logits
            self.local_logits = head_local
            self.head = PreparedVocabularyProjection(
                head_source,
                weights.head,
                head_local,
                head_output,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".head",
                workspace=workspace,
                gather=not self.vocabulary_parallel,
            ).functional(session=session)
        else:
            self.local_logits = None
            self.head = None

    def release_outputs(self):
        self.scratch = self.local_logits = self.auxiliary = None

    def __call__(self, metadata):
        residual = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        hidden = self.initial_norm(residual)
        records = []
        auxiliary_accum = None
        is_prefill = self.mode == "prefill"
        run_d2d = bool(is_prefill and self.sample)
        dyn_stage_buf = (
            torch.empty((self._exl3_dynamic_stage_bytes,), dtype=torch.uint8, device=residual.device)
            if self._exl3_dynamic_stage_bytes > 0
            else None
        )
        dyn_plan_buf = (
            torch.empty((PLAN_BUF_ELEMS,), dtype=torch.int32, device=residual.device)
            if dyn_stage_buf is not None
            else None
        )
        last_layer = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            kv_only = (
                is_prefill
                and not self.sample
                and self.scoring is None
                and index == last_layer
                and index not in self.auxiliary_projections
            )
            residual, hidden, retained = layer(
                residual,
                hidden,
                metadata,
                accum_d2d_freq=is_prefill,
                run_d2d_install=run_d2d,
                stage_buf=dyn_stage_buf,
                plan_buf=dyn_plan_buf,
                kv_only=kv_only,
            )
            if self.mode == "verify":
                records.append(retained)
            proj = self.auxiliary_projections.get(index)
            if proj is not None:
                part = proj(residual.to(torch.bfloat16)).float()
                auxiliary_accum = part if auxiliary_accum is None else auxiliary_accum + part
        auxiliary = None if auxiliary_accum is None else auxiliary_accum.to(torch.bfloat16)
        # After the final layer, post_ffn has already applied the final `norm` into BF16 `hidden`.
        if self.scoring is not None:
            self.scoring(hidden)
        if not self.sample:
            return None, None, auxiliary, tuple(records)
        if self.compact_logits:
            logits = self.head(hidden)
            return hidden, logits, auxiliary, tuple(records)
        sampled_hidden = hidden[metadata.sample_indices].contiguous()
        logits = self.head(sampled_hidden)
        return sampled_hidden, logits, auxiliary, tuple(records)

    def commit(self, counts, records, metadata):
        for layer, retained in zip(self.layers, records, strict=True):
            layer.commit(retained, counts, metadata)
