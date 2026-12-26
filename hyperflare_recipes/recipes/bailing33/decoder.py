# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Complete 72-layer Ling-3.3-Flash text decoder stack (63 KDA + 9 CSA, 4 dense + 68 MoE)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from flashinfer.triton.norm import fused_add_rms_norm, rms_norm

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.mlp import MLPScratch
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .config import Bailing33Config
from .contract import VOCABULARY
from .kda import KDAScratch, PreparedBailingKDA
from .mla import MLAScratch, PreparedBailingMLA
from .moe import MoeScratch, PreparedBailingDenseMLP, PreparedBailingMoe
from .state import DecoderMetadata, DecoderState
from .weights import Bailing33Weights, LayerWeights


@dataclass(frozen=True)
class DecoderScratch:
    embedding: torch.Tensor
    hidden: torch.Tensor
    normed: torch.Tensor
    selected_hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor
    kda: KDAScratch
    mla: MLAScratch
    dense: MLPScratch
    moe: MoeScratch
    attention_output: torch.Tensor
    mlp_output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        mode: str,
        device,
        *,
        shard: TensorParallelShard,
        sample_rows: int,
        context_ranks: int = 1,
        csa_input_width: int | None = None,
    ) -> DecoderScratch:
        if type(sample_rows) is not int or sample_rows <= 0:
            raise ValueError("Ling-3.3-Flash sampling capacity must be positive")

        def buf(*shape) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        heads = 64 // shard.world_size
        shared_page_table = mode == "prefill" and sample_rows == 1
        return cls(
            embedding=buf(tokens, 4096),
            hidden=buf(tokens, 4096),
            normed=buf(tokens, 4096),
            selected_hidden=buf(sample_rows, 4096),
            local_logits=buf(sample_rows, VOCABULARY // shard.world_size),
            logits=buf(sample_rows, VOCABULARY),
            kda=KDAScratch.allocate(tokens, heads, device),
            mla=MLAScratch.allocate(
                tokens,
                heads,
                blocks,
                mode,
                device,
                context_ranks=context_ranks,
                shared_page_table=shared_page_table,
                csa_input_width=csa_input_width,
            ),
            dense=MLPScratch.allocate(tokens, 4096, 10240 // shard.world_size, device),
            moe=MoeScratch.allocate(tokens, shard.world_size, device),
            attention_output=buf(tokens, 4096),
            mlp_output=buf(tokens, 4096),
        )

    def rows(self, tokens: int, mode: str, *, sample_rows: int | None = None) -> DecoderScratch:
        samples = tokens if sample_rows is None else sample_rows
        if type(tokens) is not int or not 0 < tokens <= self.hidden.shape[0]:
            raise ValueError("Ling-3.3-Flash decoder rows exceed scratch capacity")
        if type(samples) is not int or not 0 < samples <= self.selected_hidden.shape[0]:
            raise ValueError("Ling-3.3-Flash sampling rows exceed scratch capacity")
        shared_page_table = mode == "prefill" and samples == 1
        return DecoderScratch(
            embedding=self.embedding[:tokens],
            hidden=self.hidden[:tokens],
            normed=self.normed[:tokens],
            selected_hidden=self.selected_hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
            kda=self.kda.rows(tokens),
            mla=self.mla.rows(tokens, mode, shared_page_table=shared_page_table),
            dense=self.dense.rows(tokens),
            moe=self.moe.rows(tokens),
            attention_output=self.attention_output[:tokens],
            mlp_output=self.mlp_output[:tokens],
        )


class PreparedBailingLayer:
    """One Ling-3.3-Flash decoder layer (pre-RMSNorm + KDA/CSA + AllReduce + pre-RMSNorm + Dense/MoE + AllReduce)."""

    def __init__(
        self,
        config: Bailing33Config,
        layer: int,
        weights: LayerWeights,
        scratch: DecoderScratch,
        state,
        metadata: DecoderMetadata,
        *,
        mode: str,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        max_cache_pages: int | None = None,
        context=None,
        kda_record=None,
    ):
        self.layer = layer
        self.kind = weights.kind
        self.eps = config.rms_norm_eps
        self.in_norm_weight = weights.input_layernorm
        self.post_norm_weight = weights.post_attention_layernorm

        if weights.kind == "linear_attention":
            self.attention = PreparedBailingKDA(
                config,
                weights.attention,
                scratch.normed,
                scratch.kda,
                state,
                metadata.recurrent,
                mode=mode,
                session=session,
                name=f"{name}.kda",
                workspace=workspace,
                records=kda_record,
            )
            attn_out_buf = scratch.kda.output
        else:
            self.attention = PreparedBailingMLA(
                config,
                weights.attention,
                scratch.normed,
                scratch.mla,
                state,
                metadata.indexed,
                mode=mode,
                session=session,
                name=f"{name}.mla",
                workspace=workspace,
                max_cache_pages=max_cache_pages,
                context=context,
            )
            attn_out_buf = scratch.mla.output

        self.attention_reduce = PreparedAllReduce(
            attn_out_buf,
            scratch.attention_output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.attn_reduce",
        )

        if config.is_dense_mlp(layer):
            self.mlp = PreparedBailingDenseMLP(
                config,
                layer,
                scratch.normed,
                weights.mlp,
                scratch.dense,
                session=session,
                name=f"{name}.dense_mlp",
                workspace=workspace,
            )
            mlp_out_buf = scratch.dense.output
            use_moe_addend = False
        else:
            self.mlp = PreparedBailingMoe(
                config,
                layer,
                scratch.normed,
                weights.mlp,
                scratch.moe,
                session=session,
                name=f"{name}.moe",
                workspace=workspace,
                prefill=(mode == "prefill"),
                num_valid_tokens=metadata.recurrent.num_tokens,
            )
            # Fuse rank-partial (routed + shared) inside PreparedAllReduce (sum_r(routed_r + shared_r))
            # whenever MoE does not already fold shared+routed in-kernel via skip_zero_scatter (prefill)
            # or PreparedFusedSwiGLUDown residual epilogue. NEVER pass replicated `hidden` as addend.
            use_moe_addend = (
                (mode == "decode" or self.mlp.concurrent_shared is not None)
                and (
                    self.mlp.concurrent_shared is not None
                    or not getattr(self.mlp.shared, "supports_residual", False)
                )
            )
            mlp_out_buf = scratch.moe.routed if use_moe_addend else scratch.moe.output

        self.mlp_reduce = PreparedAllReduce(
            mlp_out_buf,
            scratch.mlp_output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.mlp_reduce",
            has_addend=use_moe_addend,
        )

    def rebind_pages(self) -> None:
        if isinstance(self.attention, PreparedBailingMLA):
            self.attention.rebind_pages()

    def functional(self, *, session):
        self.attention.functional(session=session)
        self.attention_reduce.functional(session=session)
        self.mlp.functional(session=session)
        self.mlp_reduce.functional(session=session)
        return self

    def forward_with_normed(
        self,
        hidden: torch.Tensor,
        normed: torch.Tensor,
        metadata: DecoderMetadata,
        *,
        kda_record=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run attention + fused (hidden + attn_out -> post_norm) + MLP, returning ``(hidden_after_attn, mlp_out)``."""
        attn_partial = (
            self.attention(normed, metadata.recurrent, records=kda_record)
            if self.kind == "linear_attention"
            else self.attention(normed, metadata.indexed)
        )
        attn_out = self.attention_reduce(attn_partial)
        hidden_after_attn = torch.empty_like(hidden)
        normed_mlp = torch.empty_like(hidden)
        fused_add_rms_norm(
            attn_out,
            hidden,
            self.post_norm_weight,
            hidden_after_attn,
            normed_mlp,
            self.eps,
            round_before_weight=True,
        )
        if isinstance(self.mlp, PreparedBailingMoe) and getattr(self.mlp_reduce, "fused_addend", False):
            # Both routed and shared are rank-partial; fuse sum_r(routed_r + shared_r) inside AllReduce
            # and add the replicated residual stream strictly post-reduce.
            routed, shared = self.mlp(
                normed_mlp,
                num_valid_tokens=metadata.recurrent.num_tokens,
                combine_output=False,
            )
            mlp_out = self.mlp_reduce(routed, addend=shared)
        else:
            mlp_partial = (
                self.mlp(normed_mlp, num_valid_tokens=metadata.recurrent.num_tokens)
                if isinstance(self.mlp, PreparedBailingMoe)
                else self.mlp(normed_mlp)
            )
            mlp_out = self.mlp_reduce(mlp_partial)
        return hidden_after_attn, mlp_out

    def __call__(self, hidden: torch.Tensor, metadata: DecoderMetadata, *, kda_record=None) -> torch.Tensor:
        normed = torch.empty_like(hidden)
        rms_norm(hidden, self.in_norm_weight, normed, self.eps, round_before_weight=True)
        hidden_after_attn, mlp_out = self.forward_with_normed(hidden, normed, metadata, kda_record=kda_record)
        return hidden_after_attn + mlp_out


class PreparedBailingDecoder:
    """Complete 72-layer Ling-3.3-Flash text decoder with optional multimodal VisionState injection."""

    def __init__(
        self,
        weights: Bailing33Weights,
        scratch: DecoderScratch,
        state: DecoderState,
        metadata: DecoderMetadata,
        *,
        mode: str,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        max_cache_pages: int | None = None,
        context=None,
        vision=None,
        sample: bool = True,
        tap_layers: tuple[int, ...] = (),
        kda_records=None,
        compact_logits: bool = False,
        vocabulary_parallel: bool = False,
    ):
        self.config = weights.config
        self.weights = weights
        self.scratch = scratch
        self.state = state
        self.metadata = metadata
        self.mode = mode
        self.sample = bool(sample)
        self.compact_logits = bool(compact_logits)
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.eps = weights.config.rms_norm_eps
        self.norm_weight = weights.norm
        if vision is not None and mode == "prefill" and int(metadata.sample_indices.numel()) != 1:
            raise ValueError("Ling-3.3-Flash multimodal vision prefill requires a single sequence")
        self.vision = vision if mode == "prefill" else None
        self.tap_layers = tuple(sorted(set(tap_layers)))
        self.auxiliary = (
            torch.zeros(
                (scratch.hidden.shape[0], weights.config.hidden_size * len(self.tap_layers)),
                dtype=torch.bfloat16,
                device=scratch.hidden.device,
            )
            if self.tap_layers
            else None
        )
        self.kda_records = kda_records

        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            scratch.embedding,
            session=session,
            name=f"{name}.embed",
            num_rows=metadata.recurrent.num_tokens,
        )
        self.layers = tuple(
            PreparedBailingLayer(
                weights.config,
                idx,
                weights.layers[idx],
                scratch,
                state.layers[idx],
                metadata,
                mode=mode,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.layer{idx}",
                workspace=workspace,
                max_cache_pages=max_cache_pages,
                context=context,
                kda_record=(
                    None
                    if kda_records is None or weights.layers[idx].kind != "linear_attention"
                    else kda_records.layer(idx)
                ),
            )
            for idx in range(weights.config.num_hidden_layers)
        )
        self.lm_head = (
            PreparedVocabularyProjection(
                scratch.selected_hidden,
                weights.head,
                scratch.local_logits,
                scratch.logits,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.lm_head",
                workspace=workspace,
                gather=not self.vocabulary_parallel,
            )
            if self.sample
            else None
        )

    def rebind_pages(self) -> None:
        for layer in self.layers:
            layer.rebind_pages()

    def functional(self, *, session):
        self.embedding.functional(session=session, dynamic_inputs=True)
        for layer in self.layers:
            layer.functional(session=session)
        if self.lm_head is not None:
            self.lm_head.functional(session=session)
        self.scratch = self.metadata = None
        return self

    def __call__(self, metadata: DecoderMetadata, *, kda_records=None):
        hidden = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.recurrent.num_tokens)
        if self.vision is not None:
            self.vision.inject(metadata, hidden)
        tapped: list[torch.Tensor] = []
        normed_in = torch.empty_like(hidden)
        rms_norm(hidden, self.layers[0].in_norm_weight, normed_in, self.eps, round_before_weight=True)
        num_layers = len(self.layers)
        normed_last = None
        for idx, layer in enumerate(self.layers):
            rec = (
                None
                if kda_records is None or layer.kind != "linear_attention"
                else kda_records.layer(idx)
            )
            hidden_after_attn, mlp_out = layer.forward_with_normed(
                hidden, normed_in, metadata, kda_record=rec
            )
            if idx + 1 < num_layers:
                hidden = torch.empty_like(hidden_after_attn)
                normed_in = torch.empty_like(hidden_after_attn)
                fused_add_rms_norm(
                    mlp_out,
                    hidden_after_attn,
                    self.layers[idx + 1].in_norm_weight,
                    hidden,
                    normed_in,
                    self.eps,
                    round_before_weight=True,
                )
            elif self.compact_logits:
                hidden = torch.empty_like(hidden_after_attn)
                normed_last = torch.empty_like(hidden_after_attn)
                fused_add_rms_norm(
                    mlp_out,
                    hidden_after_attn,
                    self.norm_weight,
                    hidden,
                    normed_last,
                    self.eps,
                    round_before_weight=True,
                )
            else:
                hidden = hidden_after_attn + mlp_out
            if idx in self.tap_layers:
                tapped.append(hidden)
        if normed_last is None:
            selected = hidden if self.compact_logits else hidden.index_select(0, metadata.sample_indices)
            normed_last = torch.empty_like(selected)
            rms_norm(selected, self.norm_weight, normed_last, self.eps, round_before_weight=True)
        if not self.sample:
            return normed_last, None, tuple(tapped)
        logits = self.lm_head(normed_last)
        return normed_last, logits, tuple(tapped)
