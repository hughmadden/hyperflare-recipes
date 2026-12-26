# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block drafts conditioned on accepted target states, with sequential Markov logits."""

from collections.abc import Mapping
import dataclasses
from weakref import WeakKeyDictionary

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.host_embedding import HostRowGather
from hyperflare_recipes.components.persistent_decode import link_persistent_decode_layers
from hyperflare_recipes.components.sm89 import is_sm89
from hyperflare_recipes.components.stream_fork import forward_execution
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor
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
    entry_l2_prefetch = None
    head_l2_prefetch = None
    layer_wo_l2_prefetches = ()
    _owns_backbone = True
    _rotary = None
    global_kv_tap = None
    global_kv_index_state = None
    draft_block = None

    def __init__(self, weights, scratch, metadata, pool, *, runtime, vocabulary_runtime,
                 coordinator, session, name, workspace, mla_compute_mode="auto", vocabulary_parallel=False,
                 examples=None, logit_slice: tuple[int, int] | None = None, backbone=None,
                 draft_block: int | None = None, embedding_runtime=None,
                 policy: DeepSeek41TP3Policy | None = None,
                 use_global_kv_tap: bool = False,
                 global_kv_index_state: GlobalKVIndexState | None = None):
        self._owns_backbone = backbone is None
        self.entry_l2_prefetch = None
        self.head_l2_prefetch = None
        self.layer_wo_l2_prefetches = ()
        self.layers = ()
        try:
            self._initialize(
                weights, scratch, metadata, pool,
                runtime=runtime, vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator, session=session, name=name, workspace=workspace,
                mla_compute_mode=mla_compute_mode, vocabulary_parallel=vocabulary_parallel,
                examples=examples, logit_slice=logit_slice, backbone=backbone,
                draft_block=draft_block, embedding_runtime=embedding_runtime,
                policy=policy, use_global_kv_tap=use_global_kv_tap,
                global_kv_index_state=global_kv_index_state,
            )
        except BaseException:
            self.close()
            raise

    def _initialize(self, weights, scratch, metadata, pool, *, runtime, vocabulary_runtime,
                    coordinator, session, name, workspace, mla_compute_mode="auto", vocabulary_parallel=False,
                    examples=None, logit_slice: tuple[int, int] | None = None, backbone=None,
                    draft_block: int | None = None, embedding_runtime=None,
                    policy: DeepSeek41TP3Policy | None = None,
                    use_global_kv_tap: bool = False,
                    global_kv_index_state: GlobalKVIndexState | None = None):
        if scratch.local_logits.dtype != torch.bfloat16 or scratch.logits.dtype != torch.bfloat16:
            raise ValueError("DSpark proposal vocabulary logits require BF16 storage")
        rows = metadata.starts.numel()
        if draft_block is not None:
            if type(draft_block) is not int or draft_block < 1:
                raise ValueError(f"draft_block must be a positive integer, got {draft_block!r}")
            if (rows <= 0 or metadata.positions.numel() != rows * draft_block
                    or metadata.max_query_tokens != draft_block):
                raise ValueError(
                    f"draft_block {draft_block} must match metadata ({rows} rows, "
                    f"{metadata.positions.numel()} positions, max_query_tokens={metadata.max_query_tokens})"
                )
        self.draft_block = metadata.positions.numel() // rows if rows > 0 and metadata.positions.numel() % rows == 0 else None
        self.weights, self.scratch, self.metadata = weights, scratch, metadata
        self.policy = policy
        self._rotary = None
        self.global_kv_tap = None
        self.global_kv_index_state = global_kv_index_state
        self.head_hidden_shape = tuple(scratch.hidden.shape)
        self.head_l2_prefetch = None
        if backbone is not None:
            if (not isinstance(backbone, PreparedDraft)
                    or getattr(backbone, "head_hidden_shape", None) != self.head_hidden_shape
                    or getattr(backbone, "weights", None) is not weights):
                raise ValueError("draft backbone geometry must match caller scratch and weights")
            self.host_rows = backbone.host_rows
            self.embedding = backbone.embedding
            backbone_entry = getattr(backbone, "entry_l2_prefetch", None)
            if backbone_entry is not None and getattr(backbone_entry, "active", False):
                self.entry_l2_prefetch = backbone_entry.clone(session=session)
            self.split_swa_h24 = bool(getattr(backbone, "split_swa_h24", False))
            self.glue_pass2 = backbone.glue_pass2
            self.window_metadata = backbone.window_metadata
            self.layers = backbone.layers
            cloned_wo = []
            for layer in self.layers:
                wo_pf = getattr(getattr(layer, "attention", None), "wo_l2_prefetch", None)
                cloned_wo.append(
                    wo_pf.clone(session=session)
                    if (wo_pf is not None and getattr(wo_pf, "active", False))
                    else None
                )
            self.layer_wo_l2_prefetches = (
                tuple(cloned_wo) if any(x is not None for x in cloned_wo) else ()
            )
            self.mma_pad_layouts = backbone.mma_pad_layouts
            self._mma_pads = backbone._mma_pads
            self._rotary = getattr(backbone, "_rotary", None)
        else:
            self.entry_l2_prefetch = None
            self.host_rows = (
                HostRowGather(
                    weights.embedding,
                    rows=metadata.token_ids.numel(),
                    noise_token=weights.config.draft.noise_token,
                )
                if policy is not None and policy.memory.embed_rows
                else None
            )
            if self.host_rows is not None:
                self.embedding = None
            elif weights.embedding.shape[1] != scratch.embedding.shape[1]:
                if embedding_runtime is None:
                    raise ValueError("sharded token embedding requires an embedding collective runtime")
                local_shape = (scratch.embedding.shape[0], weights.embedding.shape[1])
                local_embedding = (
                    torch.zeros(local_shape, dtype=scratch.embedding.dtype, device=scratch.embedding.device)
                    if examples is None
                    else declaration_tensor(examples, "draft.local_embedding", local_shape,
                                            scratch.embedding.dtype, scratch.embedding.device)
                )
                self.embedding = PreparedShardedEmbedding(
                    weights.embedding, metadata.token_ids, local_embedding,
                    scratch.embedding, runtime=embedding_runtime, coordinator=coordinator, session=session,
                    name=name + ".embedding", num_rows=metadata.live_counts[:1],
                ).functional(session=session, dynamic_inputs=True)
            else:
                self.embedding = PreparedEmbedding(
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
            carry = False
            for i, layer in enumerate(weights.draft.layers):
                prev_pd = None if i == 0 else getattr(draft_layers[i - 1], "persistent_decode", None)
                prev_persistent_fused = bool(
                    prev_pd is not None
                    and layer.engram is None
                    and isinstance(layer.residual, dict)
                    and "attn_norm.weight" in layer.residual
                    and layer.residual["attn_norm.weight"].dtype == prev_pd.norm_dtype
                    and layer.residual["attn_norm.weight"].device == prev_pd.device
                    and tuple(layer.residual["attn_norm.weight"].shape) == (prev_pd.hidden_size,)
                    and layer.residual["attn_norm.weight"].is_contiguous()
                )
                defer_post = i + 1 < len(weights.draft.layers)
                prepared_draft_layer = PreparedLayer(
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
                    carry=carry,
                    defer_post=defer_post,
                    mla_compute_mode=mla_compute_mode,
                    window_metadata=self.window_metadata,
                    examples=examples,
                    policy=policy,
                    prev_persistent_fused=prev_persistent_fused,
                    defer_persistent_link=True,
                )
                draft_layers.append(prepared_draft_layer)
                carry = defer_post and getattr(prepared_draft_layer, "persistent_decode", None) is None
            self.layers = tuple(draft_layers)
            # D0..D1 fuse the next layer's pre-attention mHC + RMSNorm (+ optional MXFP8);
            # D2 finishes with EPILOGUE_POST_ONLY so `PreparedDraft.__call__` computes the exact
            # `pre_mix @ residual` contraction for both unnormed `head_hidden` and normed/sliced
            # `hidden` via the single-launch Triton `collapse_rmsnorm`.
            link_persistent_decode_layers(
                self.layers,
                weights.draft.layers,
                session=session,
                workspace=workspace,
                name=name,
                aux_layers=(),
                final_norm_weight=None,
                final_epilogue_mode=None,
            )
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
        elif not isinstance(head, torch.Tensor) and is_sm89(head_scratch_in.device):
            head_kwargs["activation_mode"] = "auto"
        self.head = PreparedVocabularyProjection(head_scratch_in, head, local_logits, head_out,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head",
            workspace=workspace, gather=not vocabulary_parallel, **head_kwargs).functional(session=session)
        tokens = metadata.positions.numel()
        draft_l2pf = bool(
            policy is not None
            and getattr(policy.decode, "roce_l2_prefetch", False)
            and 1 <= tokens <= 16
        )
        if draft_l2pf:
            from hyperflare_recipes.components._l2_prefetch_cute import (
                PreparedL2Prefetch,
                extract_linear_prefetch_tensors,
            )

            def _is_mxfp4_weight(weight) -> bool:
                from hyperflare_recipes.components.vocabulary import MXFP4GroupedOutputWeight
                if isinstance(weight, MXFP4GroupedOutputWeight):
                    return True
                if not isinstance(weight, torch.Tensor) and isinstance(getattr(weight, "wo_a", None), tuple):
                    return True
                try:
                    from b12x.gemm.blockscaled import MXFP4LinearWeight
                except Exception:
                    try:
                        from b12x.gemm.blockscaled._a16 import MXFP4LinearWeight
                    except Exception:
                        return False
                return isinstance(weight, MXFP4LinearWeight)

            head_t = extract_linear_prefetch_tensors(head)
            if backbone is None and self.layers:
                last_ffn_fused = getattr(self.layers[-1], "ffn_fused_mhc", None)
                if (
                    last_ffn_fused is not None
                    and getattr(last_ffn_fused, "_is_roce", False)
                    and head_t
                ):
                    last_sh_t = extract_linear_prefetch_tensors(
                        getattr(
                            getattr(
                                getattr(weights.draft.layers[-1], "experts", None),
                                "shared",
                                None,
                            ),
                            "gate_up",
                            None,
                        )
                    )
                    last_ffn_fused.set_l2_prefetch_tensors((*head_t[:2], *last_sh_t[:1]))
                if head_scratch_in.device.type == "cuda":
                    first_attn = getattr(weights.draft.layers[0], "attention", None)
                    if isinstance(first_attn, Mapping):
                        qkv_a_t = extract_linear_prefetch_tensors(first_attn.get("qkv_a"))
                        q_b_t = extract_linear_prefetch_tensors(first_attn.get("q_b"))
                        entry_mxfp4 = _is_mxfp4_weight(first_attn.get("qkv_a")) or _is_mxfp4_weight(
                            first_attn.get("q_b")
                        )
                        entry_pf = PreparedL2Prefetch(
                            (*qkv_a_t[:2], *q_b_t[:1]),
                            device=head_scratch_in.device,
                            max_ns=4_000 if entry_mxfp4 else 8_000,
                            purpose="ds41-l2-prefetch",
                            session=session,
                        )
                        if entry_pf.active:
                            self.entry_l2_prefetch = entry_pf
            if head_t and head_scratch_in.device.type == "cuda":
                head_pf = PreparedL2Prefetch(
                    head_t,
                    device=head_scratch_in.device,
                    max_ns=4_000 if _is_mxfp4_weight(head) else 8_000,
                    purpose="ds41-l2-prefetch",
                    session=session,
                )
                if head_pf.active:
                    self.head_l2_prefetch = head_pf
        if backbone is None:
            self.window_metadata.functional()
        register_finalizer(session, self.release_outputs)

    def l2_prefetch_resources(self) -> tuple:
        out: list[object] = []
        seen: set[int] = set()

        def add(pf) -> None:
            if pf is not None and id(pf) not in seen:
                seen.add(id(pf))
                out.append(pf)

        add(getattr(self, "entry_l2_prefetch", None))
        add(getattr(self, "head_l2_prefetch", None))
        for pf in getattr(self, "layer_wo_l2_prefetches", ()) or ():
            add(pf)
        if getattr(self, "_owns_backbone", True):
            for layer in getattr(self, "layers", ()) or ():
                add(getattr(getattr(layer, "attention", None), "wo_l2_prefetch", None))
        return tuple(out)

    def close(self) -> None:
        first_error = None
        failed_ids: set[int] = set()
        for pf in self.l2_prefetch_resources():
            try:
                pf.close()
            except BaseException as error:
                failed_ids.add(id(pf))
                if first_error is None:
                    first_error = error
        if id(getattr(self, "entry_l2_prefetch", None)) not in failed_ids:
            self.entry_l2_prefetch = None
        if id(getattr(self, "head_l2_prefetch", None)) not in failed_ids:
            self.head_l2_prefetch = None
        remaining_wo = tuple(
            pf if (pf is not None and id(pf) in failed_ids) else None
            for pf in (getattr(self, "layer_wo_l2_prefetches", ()) or ())
        )
        self.layer_wo_l2_prefetches = (
            remaining_wo if any(pf is not None for pf in remaining_wo) else ()
        )
        if getattr(self, "_owns_backbone", True):
            for layer in getattr(self, "layers", ()) or ():
                attn = getattr(layer, "attention", None)
                if attn is None:
                    continue
                wo_pf = getattr(attn, "wo_l2_prefetch", None)
                if wo_pf is not None and id(wo_pf) in failed_ids:
                    continue
                try:
                    closer = getattr(layer, "close", None)
                    if callable(closer):
                        closer()
                        if getattr(attn, "wo_l2_prefetch", None) is not None:
                            attn.wo_l2_prefetch = None
                    else:
                        closer = getattr(attn, "close", None)
                        if callable(closer):
                            closer()
                            if getattr(attn, "wo_l2_prefetch", None) is not None:
                                attn.wo_l2_prefetch = None
                        elif wo_pf is not None:
                            wo_pf.close()
                            attn.wo_l2_prefetch = None
                except BaseException as error:
                    if first_error is None:
                        first_error = error
        if first_error is not None:
            raise first_error

    def release_outputs(self):
        self.scratch = self.metadata = self.head_hidden = None

    def __call__(self, metadata):
        has_pf = (
            getattr(self, "entry_l2_prefetch", None) is not None
            or getattr(self, "head_l2_prefetch", None) is not None
            or bool(getattr(self, "layer_wo_l2_prefetches", ()))
        )
        if torch.compiler.is_compiling() or not has_pf:
            return self._run_draft(metadata)
        with forward_execution(self, metadata):
            return self._run_draft(metadata)

    def _run_draft(self, metadata):
        if self.glue_pass2:
            metadata = dataclasses.replace(metadata, state_rows=torch.ops.flare.snapshot(metadata.state_rows))
        embedding = (
            self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
            if self.host_rows is None
            else self.host_rows(metadata.token_ids, metadata.live_counts[:1])
        )
        entry_pf = getattr(self, "entry_l2_prefetch", None)
        entry_pf_token = None if entry_pf is None else entry_pf.start(embedding)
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
        if entry_pf_token is not None:
            entry_pf.finish(entry_pf_token, embedding, (incoming[0], pre_mix))
        selection = (None, None, None)
        mma_pads = (
            self._mma_pads
            if self._mma_pads is not None
            else allocate_mma_pads(self.mma_pad_layouts, embedding.device)
        )
        layer_wo_pfs = getattr(self, "layer_wo_l2_prefetches", ())
        for idx, layer in enumerate(self.layers):
            layer_kwargs = {} if mma_pads is None else {"mma_pads": mma_pads}
            if idx < len(layer_wo_pfs) and layer_wo_pfs[idx] is not None:
                layer_kwargs["wo_l2_prefetch"] = layer_wo_pfs[idx]
            incoming, pre_mix, _, selection = layer(
                incoming, pre_mix, metadata, indices, selection,
                **layer_kwargs,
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
        head_pf = getattr(self, "head_l2_prefetch", None)
        head_pf_token = None if head_pf is None else head_pf.start(residual)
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
        if head_pf_token is not None:
            head_pf.finish(head_pf_token, residual, (hidden,))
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
