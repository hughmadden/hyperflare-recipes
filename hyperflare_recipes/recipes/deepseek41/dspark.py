# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block drafts conditioned on accepted target states, with sequential Markov logits."""

import dataclasses
from weakref import WeakKeyDictionary

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.host_embedding import HostRowGather
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from .attention import (
    AttentionGeometry,
    AttentionIndices,
    PAGE_TOKENS,
    Rotary,
    collapse_rmsnorm,
    resolve_split_swa_h24,
)
from .global_kv_tap import (
    GlobalKVIndexState,
    PreparedGlobalKVIndexSync,
    PreparedGlobalKVTap,
    _fast_rmsnorm_cuda,
)
from .solospec_weights import validate_target_global_kv_geometry
from .decoder import (
    PreparedLayer,
    _link_fused_mhc_layers,
    allocate_mma_pads,
    initial_mix,
    mma_pad_layouts,
    persistent_mma_pads,
)
from .tp3_policy import DeepSeek41TP3Policy


# Logit of a token outside a trimmed draft vocabulary (finite so block-wise max/LSE stay defined).
DRAFT_FILL = -1e30

_DRAFT_HEAD_ACT_SCALES: WeakKeyDictionary[object, dict[tuple[str, int | None, float], torch.Tensor]] = (
    WeakKeyDictionary()
)


def _persistent_draft_head_act_scale(device: torch.device, value: float) -> torch.Tensor:
    """Allocate a 4-byte persistent FP32 activation_global_scale tensor in CoreStorage (0 MiB KV impact)."""
    from ignition.preparation.persistent import active_core_storage, persistent_empty

    dev = torch.device(device)
    storage = active_core_storage()
    if storage is not None and dev.type == "cuda":
        by_key = _DRAFT_HEAD_ACT_SCALES.setdefault(storage, {})
        key = (dev.type, dev.index, float(value))
        cached = by_key.get(key)
        if cached is None:
            cached = persistent_empty((1,), torch.float32, dev)
            cached.fill_(float(value))
            by_key[key] = cached
        return cached
    return torch.full((1,), float(value), dtype=torch.float32, device=dev)


class PreparedDraft:
    host_rows = None
    glue_pass2 = False
    mma_pad_layouts = ()
    _mma_pads = None
    draft_columns = None
    logit_slice = None
    logit_pre_sliced = False
    _rotary = None
    global_kv_tap = None
    global_kv_index_state = None

    def __init__(self, weights, scratch, metadata, pool, *, runtime, vocabulary_runtime,
                 coordinator, session, name, workspace, mla_compute_mode="auto", vocabulary_parallel=False,
                 examples=None, logit_slice: tuple[int, int] | None = None, backbone=None,
                 policy: DeepSeek41TP3Policy | None = None,
                 use_global_kv_tap: bool = False,
                 global_kv_index_state: GlobalKVIndexState | None = None):
        if scratch.local_logits.dtype != torch.bfloat16 or scratch.logits.dtype != torch.bfloat16:
            raise ValueError("DSpark proposal vocabulary logits require BF16 storage")
        self.weights, self.scratch, self.metadata = weights, scratch, metadata
        self.policy = policy
        self._rotary = None
        self.global_kv_tap = None
        self.global_kv_index_state = global_kv_index_state
        self.head_hidden_shape = tuple(scratch.hidden.shape)
        if backbone is not None:
            if (not isinstance(backbone, PreparedDraft)
                    or getattr(backbone, "head_hidden_shape", None) != self.head_hidden_shape
                    or getattr(backbone, "weights", None) is not weights):
                raise ValueError("draft backbone geometry must match caller scratch and weights")
            self.host_rows = backbone.host_rows
            self.embedding = backbone.embedding
            self.split_swa_h24 = bool(getattr(backbone, "split_swa_h24", False))
            self.glue_pass2 = backbone.glue_pass2
            self.window_metadata = backbone.window_metadata
            self.layers = backbone.layers
            self.mma_pad_layouts = backbone.mma_pad_layouts
            self._mma_pads = backbone._mma_pads
            self._rotary = getattr(backbone, "_rotary", None)
        else:
            self.host_rows = (
                HostRowGather(
                    weights.embedding,
                    rows=metadata.token_ids.numel(),
                    noise_token=weights.config.draft.noise_token,
                )
                if policy is not None and policy.memory.embed_rows
                else None
            )
            self.embedding = None if self.host_rows is not None else PreparedEmbedding(
                weights.embedding, metadata.token_ids, scratch.embedding,
                num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding"
            ).functional(session=session, dynamic_inputs=True)
            rotary = Rotary(weights.config, scratch.embedding.device)
            self._rotary = rotary
            self.split_swa_h24 = resolve_split_swa_h24(
                scratch=scratch,
                tokens=metadata.positions.numel(),
                mode="draft",
                max_query_tokens=metadata.max_query_tokens,
                mla_compute_mode=mla_compute_mode,
                device=metadata.positions.device,
            )
            self.glue_pass2 = bool(policy is not None and policy.decode.glue_pass2)
            page_size = 128 + metadata.max_query_tokens
            self.window_metadata = AttentionIndices(metadata, mode="draft",
                tokens=metadata.positions.numel(), page_size=page_size, width=page_size,
                **({"compact_slots": True} if self.split_swa_h24 else {}))
            draft_layers: list[PreparedLayer] = []
            for i, layer in enumerate(weights.draft.layers):
                draft_layers.append(
                    PreparedLayer(
                        i,
                        layer,
                        None,
                        scratch,
                        metadata,
                        pool,
                        rotary,
                        shard=weights.shard,
                        mode="draft",
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.layer{i}",
                        workspace=workspace,
                        carry=i > 0,
                        defer_post=i + 1 < len(weights.draft.layers),
                        mla_compute_mode=mla_compute_mode,
                        window_metadata=self.window_metadata,
                        examples=examples,
                        policy=policy,
                    )
                )
            self.layers = tuple(draft_layers)
            _link_fused_mhc_layers(self.layers)
            self.mma_pad_layouts = (
                mma_pad_layouts(layer.attention for layer in self.layers)
                if policy is not None and policy.decode.mma_pad_once
                else ()
            )
            self._mma_pads = persistent_mma_pads(self.mma_pad_layouts, scratch.embedding.device)
        if logit_slice is not None:
            rows = metadata.starts.numel()
            if rows <= 0 or metadata.positions.numel() % rows != 0:
                raise ValueError("draft logit_slice requires metadata positions divisible by batch rows")
            block = metadata.positions.numel() // rows
            if (not isinstance(logit_slice, tuple) or len(logit_slice) != 2
                    or type(logit_slice[0]) is not int or type(logit_slice[1]) is not int):
                raise ValueError("draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not (0 <= start < stop <= block):
                raise ValueError(f"draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {block}")
            active_per_row = stop - start
            head_rows = rows * active_per_row
            self.logit_slice = (start, stop)
            self.logit_pre_sliced = True
            head_scratch_in = scratch.hidden[:head_rows]
            head_local_out = scratch.local_logits[:head_rows]
            head_out = scratch.logits[:head_rows]
        else:
            self.logit_slice = None
            self.logit_pre_sliced = False
            head_rows = int(scratch.hidden.shape[0])
            head_scratch_in = scratch.hidden
            head_local_out = scratch.local_logits
            head_out = scratch.logits
        tap_weights = (
            getattr(weights.draft, "global_kv_tap", None)
            if (use_global_kv_tap and weights.draft is not None)
            else None
        )
        self.global_kv_index_state = global_kv_index_state
        if tap_weights is not None:
            kv_page_key = f"layer{tap_weights.kv_source_layer}.latent_page"
            if kv_page_key not in pool.pages:
                raise KeyError(f"GlobalKVTap requires read-only target KV page {kv_page_key!r}")
            validate_target_global_kv_geometry(
                weights.config,
                tap_weights,
                latent_page=pool.pages[kv_page_key],
                page_size=PAGE_TOKENS,
            )
            backbone_tap = None if backbone is None else getattr(backbone, "global_kv_tap", None)
            if (
                backbone_tap is not None
                and getattr(backbone_tap, "_mla_rows", None) in (None, head_rows)
                and getattr(backbone_tap, "_mla_k_sel", None) in (None, tap_weights.k_sel)
            ):
                self.global_kv_tap = backbone_tap
            else:
                tap_rotary = (
                    self._rotary
                    if self._rotary is not None
                    else Rotary(weights.config, scratch.embedding.device)
                )
                self._rotary = tap_rotary
                self.global_kv_tap = PreparedGlobalKVTap(
                    tap_weights,
                    pool.pages[kv_page_key],
                    tap_rotary,
                    eps=weights.config.text["rms_norm_eps"],
                    page_size=PAGE_TOKENS,
                    session=session,
                    name=f"{name}.global_kv_tap",
                    workspace=workspace,
                    max_rows=head_rows,
                    k_sel=tap_weights.k_sel,
                    mla_compute_mode="bf16",
                    memory_capacity=None if global_kv_index_state is None else global_kv_index_state.memory_capacity,
                )
        else:
            self.global_kv_tap = None
        self.head_hidden = torch.zeros_like(scratch.hidden)
        self.logit_shape, self.logit_dtype = tuple(head_out.shape), head_out.dtype
        self.local_logit_shape, self.local_logit_dtype = tuple(head_local_out.shape), head_local_out.dtype
        record_numeric_tensor(weights.draft.norm)
        head = weights.head if weights.draft.draft_head is None else weights.draft.draft_head
        self.draft_columns = getattr(weights.draft, "draft_columns", None)
        local_logits = head_local_out
        if self.draft_columns is not None:
            if not vocabulary_parallel or local_logits.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError("trimmed draft_vocab requires vocabulary-parallel FP32/BF16 draft logits")
            local_logits = torch.empty(
                (local_logits.shape[0], self.draft_columns.numel()),
                dtype=local_logits.dtype,
                device=local_logits.device,
            )
        head_kwargs = {}
        if weights.draft.draft_head is not None and policy is not None and policy.decode.draft_head_auto_act:
            from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight

            head_kwargs["activation_mode"] = "auto"
            if isinstance(head, NVFP4LinearWeight) and head.activation_global_scale is None:
                head = dataclasses.replace(
                    head,
                    activation_global_scale=_persistent_draft_head_act_scale(
                        head_scratch_in.device, policy.decode.draft_head_act_scale
                    ),
                )
        self.head = PreparedVocabularyProjection(head_scratch_in, head, local_logits, head_out,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head",
            workspace=workspace, gather=not vocabulary_parallel, **head_kwargs).functional(session=session)
        if backbone is None:
            self.window_metadata.functional()
        register_finalizer(session, self.release_outputs)

    def release_outputs(self):
        self.scratch = self.metadata = self.head_hidden = None

    def __call__(self, metadata):
        if self.glue_pass2:
            metadata = dataclasses.replace(metadata, state_rows=torch.ops.flare.snapshot(metadata.state_rows))
        embedding = (
            self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
            if self.host_rows is None
            else self.host_rows(metadata.token_ids, metadata.live_counts[:1])
        )
        incoming = (embedding[:, None, :].expand(-1, 4, -1).contiguous(),)
        indices = (
            self.window_metadata(metadata, emit_pre_mix=True)
            if (embedding.is_cuda and isinstance(self.window_metadata, AttentionIndices))
            else self.window_metadata(metadata)
        )
        pre_mix = (
            indices.pre_mix
            if (isinstance(indices, AttentionGeometry) and indices.pre_mix is not None)
            else initial_mix(embedding.shape[0], embedding.device, functional=self.glue_pass2)
        )
        selection = (None, None, None)
        mma_pads = (
            self._mma_pads
            if self._mma_pads is not None
            else allocate_mma_pads(self.mma_pad_layouts, embedding.device)
        )
        for layer in self.layers:
            incoming, pre_mix, _, selection = layer(
                incoming, pre_mix, metadata, indices, selection,
                **({} if mma_pads is None else {"mma_pads": mma_pads}),
            )
        residual, = incoming
        rows = metadata.starts.numel()
        logit_slice = getattr(self, "logit_slice", None)
        slice_range = None
        if logit_slice is not None:
            start, stop = logit_slice
            if rows <= 0 or metadata.sample_indices.numel() % rows != 0:
                raise ValueError(
                    f"sample_indices length {metadata.sample_indices.numel()} is not divisible by rows {rows}"
                )
            block = metadata.sample_indices.numel() // rows
            slice_range = (start, stop, block)
        tap = getattr(self, "global_kv_tap", None)
        eps = float(self.weights.config.text["rms_norm_eps"])
        if tap is None:
            head_hidden, hidden = collapse_rmsnorm(
                residual,
                pre_mix,
                self.weights.draft.norm,
                eps,
                indices=metadata.sample_indices,
                write_unnormed=True,
                slice_range=slice_range,
            )
        else:
            if slice_range is not None:
                start, stop, _block = slice_range
                slice_idx = metadata.sample_indices.view(rows, -1)[:, start:stop].reshape(-1)
            else:
                slice_idx = metadata.sample_indices
            tap_positions = metadata.positions[slice_idx]
            idx_state = getattr(self, "global_kv_index_state", None)
            if (
                residual.is_cuda
                and idx_state is not None
                and tap._can_use_fused_draft_tail(int(slice_idx.numel()), int(idx_state.indices.shape[1]))
            ):
                head_hidden, hidden = tap.forward_fused_draft_tail(
                    residual[slice_idx],
                    pre_mix[slice_idx],
                    draft_norm_weight=self.weights.draft.norm,
                    positions=tap_positions,
                    starts=metadata.starts,
                    page_table=metadata.page_table,
                    selected_indices=None,
                    index_table=idx_state.indices,
                    state_rows=metadata.state_rows,
                    memory_capacity=idx_state.memory_capacity,
                )
            else:
                head_hidden = (
                    residual[slice_idx].float() * pre_mix[slice_idx, :, None]
                ).sum(1).bfloat16()
                if idx_state is not None:
                    kv_idx = idx_state.load(metadata.state_rows)
                    head_hidden = head_hidden + tap(
                        head_hidden,
                        positions=tap_positions,
                        starts=metadata.starts,
                        page_table=metadata.page_table,
                        selected_indices=kv_idx,
                    )
                if head_hidden.is_cuda:
                    hidden = _fast_rmsnorm_cuda(head_hidden, self.weights.draft.norm, eps)
                else:
                    hf = head_hidden.float()
                    hidden = (
                        hf
                        * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + eps)
                        * self.weights.draft.norm.float()
                    ).to(head_hidden.dtype)
        features = {"head_hidden": head_hidden.view(rows, -1, head_hidden.shape[-1])}
        logits = self.head(hidden)
        if self.draft_columns is not None:
            full = torch.full(
                (logits.shape[0], self.local_logit_shape[1]),
                DRAFT_FILL,
                dtype=logits.dtype,
                device=logits.device,
            )
            logits = full.index_copy(1, self.draft_columns, logits)
        return logits, None, features
