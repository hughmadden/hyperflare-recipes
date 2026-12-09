# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen hyperconnection features and target state for shared DFlash2 rounds."""

from dataclasses import dataclass
from functools import partial
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from b12x.norm import hyperconnection
from b12x.preparation import PreparedCall
from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedAllReduce, PreparedChunkedAllGather
from hyperflare_recipes.components.dflash2 import (
    PAGE_TOKENS,
    PreparedContext,
    _inverse,
    _norm,
    _rotary,
)
from hyperflare_recipes.components.dflash2_geometry import conv_channels, conv_geometry
from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.components.dflash2_weights import (
    has_plain8_weights,
    quantize_draft_weights_plain8,
    resolve_dflash_quantization,
)
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit
from hyperflare_recipes.components.grouped_convolution import (
    PreparedGroupedConvolution,
    can_qwen3_rmsnorm,
    qwen3_rmsnorm,
)
from hyperflare_recipes.components.head_norm_rope import (
    can_context_kv_qwen3_norm_rope_scatter,
    can_qkv_qwen3_norm_rope,
    context_kv_qwen3_norm_rope_scatter,
    qkv_qwen3_norm_rope,
    rotary_cos_sin as _rotary_cos_sin,
)
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_attention import (
    PreparedPagedAttention,
    PreparedPagedKVWriter,
    _FunctionalPagedKVWriter,
)
from hyperflare_recipes.components.paged_batch import rotary_positions
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.components.shortlist_topk import (
    can_shortlist_topk,
    shortlist_topk,
    shortlist_topk_merge,
    shortlist_topk_pack,
)
from hyperflare_recipes.components.token_state import PreparedTokenState
from hyperflare_recipes.components.vocabulary import (
    Plain8Projection,
    Plain8VocabularyShortlist,
    Plain8Weight,
    PreparedVocabularyProjection,
    is_sm89_device,
    plain8_draft_head,
    replace_lm_head_with_plain8,
)
from hyperflare_recipes.components.window_staging import PreparedWindowStaging
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare

from .attention import QSAMetadata
from .decoder import PreparedDecoder
from .loop_sidecar import active_gdn_layers
from .ple import PLEMetadata


def resolve_lm_head_quantization(
    *,
    lm_head_quantization: str | None = None,
    draft_head_quantization: str | None = None,
    device: torch.device | str | int | None = None,
    vocabulary_runtime=None,
    plain8_group_size: int | str = 128,
) -> tuple[str, int]:
    """Resolve effective SM89 Plain8 head quantization mode and group size.

    Returns ``(mode, group_size)`` where ``mode`` is one of:
      - ``'bf16'``: keep BF16 target and draft head untouched (or defer to
        standard MXFP8/NVFP4 draft-head paths).
      - ``'plain8_shared'``: replace ``weights.tree.lm_head`` in-place with one
        shared ``Plain8Weight`` used by BOTH target ``PreparedVocabularyProjection``
        and DFlash2 ``Plain8VocabularyShortlist`` (requires ``vocabulary_runtime``
        so target logits route through ``PreparedVocabularyProjection``; saves
        +508 MB across TP2/TP4 ranks).
      - ``'plain8_draft'``: quantize only the DFlash2 proposal head to
        ``Plain8Weight`` while leaving target ``lm_head`` in BF16.
    """
    from b12x.quantization.hexint._sm89_lmhead_dflash import normalize_plain8_group_size

    gs = normalize_plain8_group_size(plain8_group_size)
    if lm_head_quantization is not None:
        raw = str(lm_head_quantization).strip().lower()
        if raw in ("bf16", "none", "off", "0", "false", "mxfp8", "nvfp4"):
            return "bf16", gs
        if raw in ("plain8", "int8", "shared", "plain8_g128", "plain8_shared"):
            return ("plain8_shared" if vocabulary_runtime is not None else "plain8_draft"), gs
        if raw in ("plain8_row", "plain8-row", "per_row", "row", "shared_row"):
            return ("plain8_shared" if vocabulary_runtime is not None else "plain8_draft"), -1
        if raw in ("draft", "plain8_draft", "draft_g128"):
            return "plain8_draft", gs
        if raw in ("draft_row", "plain8_draft_row"):
            return "plain8_draft", -1
        raise ValueError(
            f"unsupported lm_head_quantization {lm_head_quantization!r}; "
            "expected None, 'bf16', 'plain8', 'plain8_row', 'draft', or 'draft_row'"
        )
    if draft_head_quantization is not None:
        raw = str(draft_head_quantization).strip().lower()
        if raw in ("bf16", "none", "off", "0", "false", "mxfp8", "nvfp4"):
            return "bf16", gs
        if raw in ("plain8", "int8", "plain8_g128", "draft"):
            return "plain8_draft", gs
        if raw in ("plain8_row", "plain8-row", "per_row", "row", "draft_row"):
            return "plain8_draft", -1
        if raw in ("shared", "plain8_shared"):
            return ("plain8_shared" if vocabulary_runtime is not None else "plain8_draft"), gs
        if raw in ("shared_row", "plain8_shared_row"):
            return ("plain8_shared" if vocabulary_runtime is not None else "plain8_draft"), -1
        raise ValueError(
            f"unsupported draft_head_quantization {draft_head_quantization!r}; "
            "expected None, 'bf16', 'mxfp8', 'nvfp4', 'plain8', or 'plain8_row'"
        )
    env = os.environ.get("FLARE_SM89_PLAIN8_LMHEAD", "").strip().lower()
    if env and is_sm89_device(device):
        if env in ("0", "false", "off", "none", "bf16"):
            return "bf16", gs
        if env in ("1", "true", "on", "plain8", "int8", "shared", "plain8_g128", "plain8_shared"):
            return ("plain8_shared" if vocabulary_runtime is not None else "plain8_draft"), gs
        if env in ("row", "per_row", "plain8_row", "plain8-row", "shared_row"):
            return ("plain8_shared" if vocabulary_runtime is not None else "plain8_draft"), -1
        if env in ("draft", "plain8_draft"):
            return "plain8_draft", gs
        if env in ("draft_row", "plain8_draft_row"):
            return "plain8_draft", -1
        raise ValueError(f"unsupported FLARE_SM89_PLAIN8_LMHEAD={env!r}")
    return "bf16", gs


def _prepare_draft_projection(source, weight, output, *, session, name, workspace):
    if isinstance(weight, Plain8Weight):
        return Plain8Projection(
            source, weight, output, session=session, name=name, workspace=workspace
        )
    return prepare_projection(
        source, weight, output, session=session, name=name, workspace=workspace
    )


class Plain8PreparedMLP:
    """SwiGLU MLP supporting ``Plain8Weight`` (unrotated SM89 INT8) alongside BF16/MXFP8."""

    def __init__(
        self,
        source,
        weights,
        gate_up,
        intermediate,
        output,
        *,
        session,
        name,
        workspace,
        swiglu_limit=float("inf"),
        round_silu=True,
    ):
        self.gate_up, self.intermediate, self.output = gate_up, intermediate, output
        self.swiglu_limit, self.round_silu = swiglu_limit, round_silu
        if source.ndim != 2 or intermediate.ndim != 2:
            raise ValueError("Plain8 MLP input and intermediate must be matrices")
        tokens, hidden = source.shape
        width = intermediate.shape[1]
        for tensor, shape in (
            (source, (tokens, hidden)),
            (gate_up, (tokens, 2 * width)),
            (intermediate, (tokens, width)),
            (output, (tokens, hidden)),
        ):
            if (
                tensor.dtype != torch.bfloat16
                or tensor.shape != shape
                or tensor.device != source.device
                or not tensor.is_contiguous()
            ):
                raise ValueError("Plain8 MLP buffers require contiguous BF16 storage with matching geometry and device")
        self.up_projection = _prepare_draft_projection(
            source, weights.gate_up, gate_up, session=session, name=f"{name}.gate_up", workspace=workspace
        )
        self.down_projection = _prepare_draft_projection(
            intermediate, weights.down, output, session=session, name=f"{name}.down", workspace=workspace
        )
        if source.device.type == "cuda" and session is not None:
            self.activation_plan = hyperconnection.plan(
                hyperconnection.Caps(device=source.device, max_tokens=tokens, hidden_size=width),
                invocation={
                    "operation": "swiglu",
                    "limit": swiglu_limit,
                    "round_silu": round_silu,
                    "clamp_after_silu": False,
                    "swiglu_alpha": 1.0,
                    "swiglu_beta": 0.0,
                },
            )
            declare(
                session,
                (
                    self.activation_plan.request(
                        name=f"{name}.swiglu",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.launch(gate_up, gate_up, intermediate),
                        ),
                    ),
                ),
            )
        else:
            self.activation_plan = None
        self._functional_layout = None

    def functional(self, *, session):
        if self._functional_layout is None:
            self._functional_layout = (
                tuple(self.gate_up.shape),
                self.gate_up.stride(),
                self.gate_up.dtype,
                tuple(self.intermediate.shape),
                self.intermediate.stride(),
                self.intermediate.dtype,
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.up_projection.functional(session=session)
            self.down_projection.functional(session=session)
            self.gate_up = self.intermediate = self.output = None
        return self

    def _run_swiglu(self, gate_up: torch.Tensor, intermediate: torch.Tensor) -> None:
        if self.activation_plan is not None:
            hyperconnection.run_swiglu(
                gate_up,
                limit=self.swiglu_limit,
                round_silu=self.round_silu,
                out=intermediate,
                plan=self.activation_plan,
            )
            return
        gate, up = gate_up.chunk(2, dim=-1)
        g = F.silu(gate.float())
        if self.round_silu:
            g = g.to(torch.bfloat16).float()
        if self.swiglu_limit != float("inf"):
            g = g.clamp(max=self.swiglu_limit)
            up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
        intermediate.copy_((g * up.float()).to(torch.bfloat16))

    def __call__(self, source, *, residual=None):
        if self._functional_layout is not None:
            _, _, _, intermediate_shape, intermediate_stride, intermediate_dtype, _, _, _ = self._functional_layout
            gate_up = self.up_projection(source)
            intermediate = torch.empty_strided(
                intermediate_shape, intermediate_stride, dtype=intermediate_dtype, device=source.device
            )
            self._run_swiglu(gate_up, intermediate)
            result = self.down_projection(intermediate)
            return result if residual is None else result + residual
        self.up_projection(source)
        self._run_swiglu(self.gate_up, self.intermediate)
        result = self.down_projection(self.intermediate)
        return result if residual is None else result + residual


class Plain8DraftAttention:
    """DFlash2 GQA attention using ``Plain8Projection`` for fused QKV and output projections."""

    def __init__(
        self,
        index,
        weights,
        source,
        config,
        shard,
        scratch,
        metadata,
        pool,
        *,
        runtime,
        coordinator,
        session,
        name,
        workspace,
        inverse=None,
    ):
        a, self.window = config.attention, config.attention.window
        self.block_size = scratch.block_size
        self.qkv = _prepare_draft_projection(
            source, weights.qkv, scratch.qkv, session=session, name=name + ".qkv", workspace=workspace
        ).functional(session=session)
        self.q_norm = _norm(weights.query_norm, config.text["rms_norm_eps"])
        self.k_norm = _norm(weights.key_norm, config.text["rms_norm_eps"])
        self.inverse = _inverse(a, source.device) if inverse is None else inverse
        self.history_key, self.history_value = (
            pool.reserved_region(f"draft{index}.{kind}") for kind in ("key", "value")
        )
        rows = metadata.lengths.numel()
        count = (a.window + self.block_size + PAGE_TOKENS - 1) // PAGE_TOKENS
        self.staging = PreparedWindowStaging(
            self.history_key,
            self.history_value,
            scratch.key,
            scratch.value,
            scratch.window_key[: rows * count],
            scratch.window_value[: rows * count],
            metadata,
            zero_pad=False,
            session=session,
            name=name + ".staging",
        ).functional(session=session)
        self.pages = persistent_copy(
            torch.arange(rows * count, device=source.device, dtype=torch.int32).view(rows, count)
        )
        staged_key = scratch.window_key[: rows * count]
        staged_value = scratch.window_value[: rows * count]
        self.attention = PreparedPagedAttention(
            scratch.query,
            staged_key,
            staged_value,
            self.pages,
            metadata.lengths,
            metadata.query_start_loc,
            scratch.attended,
            mode="verify",
            width=self.block_size,
            window=a.window - 1,
            causal=bool(getattr(config, "is_causal", False)),
            session=session,
            workspace=workspace,
            name=name + ".attention",
            caller_owned_placeholders=True,
        ).functional(
            session=session,
            k_cache=None,
            v_cache=None,
            cache_seqlens=None,
            cu_seqlens_q=None,
        )
        self.output = _prepare_draft_projection(
            scratch.attended.flatten(1),
            weights.output,
            scratch.partial,
            session=session,
            name=name + ".output",
            workspace=workspace,
        ).functional(session=session)
        self.reduce = PreparedAllReduce(
            scratch.partial,
            scratch.output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        ).functional(session=session)
        self.hidden_size = config.text["hidden_size"]
        self.query_shape = tuple(scratch.query.shape)
        self.key_shape = tuple(scratch.key.shape)
        self.value_shape = tuple(scratch.value.shape)

    def functional(self):
        return self

    def project(self, source, metadata, *, rotary_cos_sin=None):
        m = metadata
        q_heads, key_dim = self.query_shape[1], self.query_shape[2]
        kv_heads, value_dim = self.key_shape[1], self.value_shape[2]
        q_width = q_heads * key_dim
        kv_width = kv_heads * key_dim
        projected = self.qkv(source)
        if (
            isinstance(self.q_norm, Qwen3RMSNorm)
            and isinstance(self.k_norm, Qwen3RMSNorm)
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
            and projected.shape[0] == self.query_shape[0]
            and self.key_shape[2] == key_dim
            and self.value_shape[1] == kv_heads
            and self.inverse.ndim == 1
            and self.inverse.numel() * 2 == key_dim
            and projected.is_cuda
            and projected.dtype == torch.bfloat16
        ):
            cos_sin = rotary_cos_sin
            if cos_sin is None:
                rope_pos = rotary_positions(m)
                if (
                    rope_pos.device == projected.device
                    and self.inverse.device == projected.device
                    and rope_pos.ndim in (1, 2)
                    and rope_pos.shape[0] == projected.shape[0]
                ):
                    cos_sin = _rotary_cos_sin(rope_pos, self.inverse, projected.dtype)
            if cos_sin is not None and can_qkv_qwen3_norm_rope(
                projected,
                self.q_norm.weight,
                self.k_norm.weight,
                cos_sin,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=key_dim,
                value_dim=value_dim,
                eps=self.q_norm.variance_epsilon,
            ):
                query, key, value = qkv_qwen3_norm_rope(
                    projected,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos_sin,
                    q_heads=q_heads,
                    kv_heads=kv_heads,
                    head_dim=key_dim,
                    eps=self.q_norm.variance_epsilon,
                )
                return projected, query, key, value
        q, k, v = projected.split((q_width, kv_width, kv_heads * value_dim), -1)
        query = _rotary(self.q_norm(q.view(self.query_shape)), rotary_positions(m), self.inverse)
        key = _rotary(self.k_norm(k.view(self.key_shape)), rotary_positions(m), self.inverse)
        value = v.view(self.value_shape).contiguous()
        return projected, query, key, value

    def attend(self, query, key, value, metadata):
        m = metadata
        staged_key, staged_value = self.staging(key, value, metadata=m)
        lengths = torch.where(m.lengths > 0, m.starts.clamp(max=self.window) + m.lengths, 0).int()
        return self.attention(
            query,
            k_cache=staged_key,
            v_cache=staged_value,
            cache_seqlens=lengths,
            cu_seqlens_q=m.query_start_loc,
        )

    def __call__(self, source, metadata, *, rotary_cos_sin=None):
        _, query, key, value = self.project(source, metadata, rotary_cos_sin=rotary_cos_sin)
        attended = self.attend(query, key, value, metadata)
        return self.reduce(self.output(attended.flatten(1)))


class Plain8PreparedContext:
    """DFlash2 context writer supporting ``Plain8Weight`` for ``fc`` and fused 5L ``context_kv``."""

    def __init__(
        self,
        weights,
        auxiliary,
        metadata,
        pool,
        *,
        session,
        name,
        workspace,
        runtime,
        coordinator,
        compact_prefill=False,
        examples=None,
    ):
        c, a = weights.config.draft, weights.config.draft.attention
        self.window = a.window
        tokens, hidden = auxiliary.shape[0], c.text["hidden_size"]
        compact = compact_prefill and metadata.starts.numel() == 1 and metadata.positions.numel() > self.window
        if compact and tokens != self.window:
            raise ValueError("compact prefill context requires one retained window of auxiliary rows")
        self.compact = compact
        _, kv_heads = a.local(weights.shard)
        self.kv_heads, self.key_dim, self.value_dim = kv_heads, a.key_dim, a.value_dim
        self.inverse = _inverse(a, auxiliary.device)
        local = declaration_tensor(
            examples,
            "dflash.context.local",
            (tokens, hidden // weights.shard.world_size),
            torch.bfloat16,
            auxiliary.device,
        )
        projected = declaration_tensor(
            examples, "dflash.context.projected", (tokens, hidden), torch.bfloat16, auxiliary.device
        )
        self.project = _prepare_draft_projection(
            auxiliary,
            weights.draft.projection,
            local,
            session=session,
            name=name + ".project",
            workspace=workspace,
        ).functional(session=session)
        self.gather = PreparedChunkedAllGather(
            local, projected, runtime=runtime, coordinator=coordinator, session=session, name=name + ".gather"
        )
        self.gather.functional(session=session)
        self.norm = _norm(weights.draft.hidden_norm, c.text["rms_norm_eps"])
        kv_shape = (tokens, c.layers * kv_heads * (a.key_dim + a.value_dim))
        kv = declaration_tensor(examples, "dflash.context.kv", kv_shape, torch.bfloat16, auxiliary.device)
        self.project_kv = _prepare_draft_projection(
            projected,
            weights.draft.context_kv,
            kv,
            session=session,
            name=name + ".kv",
            workspace=workspace,
        ).functional(session=session)
        self.layers = []
        for index, layer in enumerate(weights.draft.layers):
            norm = _norm(layer.key_norm, c.text["rms_norm_eps"])
            key = declaration_tensor(
                examples, "dflash.context.key", (tokens, kv_heads, a.key_dim), torch.bfloat16, auxiliary.device
            )
            value = declaration_tensor(
                examples, "dflash.context.value", (tokens, kv_heads, a.value_dim), torch.bfloat16, auxiliary.device
            )
            slots = torch.full((tokens,), -1, dtype=torch.int64, device=auxiliary.device)
            writer = PreparedPagedKVWriter(
                key,
                value,
                pool.reserved_region(f"draft{index}.key"),
                pool.reserved_region(f"draft{index}.value"),
                slots,
                session=session,
                name=f"{name}.{index}.write",
                caller_owned_placeholders=True,
            ).functional()
            self.layers.append((norm, writer))
        self._fused_scatter = self._prepare_fused_scatter(pool)

    def _prepare_fused_scatter(self, pool):
        if not self.layers or self.value_dim != self.key_dim:
            return None
        base = getattr(pool, "reserved_backing", None)
        if base is None:
            base = getattr(pool, "backing", None)
        if (
            not isinstance(base, torch.Tensor)
            or not base.is_cuda
            or base.dtype != torch.uint8
            or base.ndim != 2
            or base.shape[0] <= 0
            or base.shape[1] <= 0
            or base.stride(0) <= 0
            or base.stride(1) != 1
        ):
            return None
        first_norm = self.layers[0][0]
        if not isinstance(first_norm, Qwen3RMSNorm):
            return None
        eps = first_norm.variance_epsilon
        base_ptr, storage_ptr = base.data_ptr(), base.untyped_storage().data_ptr()
        expected_shape = (base.shape[0], self.window, self.kv_heads, self.key_dim)
        tok_stride = head_stride = None
        k_weights_list, offset_pairs = [], []
        for norm, writer in self.layers:
            if (
                not isinstance(norm, Qwen3RMSNorm)
                or norm.variance_epsilon != eps
                or not norm.weight.is_cuda
                or norm.weight.device != base.device
                or norm.weight.dtype != torch.bfloat16
                or norm.weight.shape != (self.key_dim,)
                or not norm.weight.is_contiguous()
                or type(writer) is not _FunctionalPagedKVWriter
            ):
                return None
            for scale_name in ("k_scale", "v_scale"):
                scale = writer.arguments.get(scale_name)
                if scale is not None and (scale.numel() != 1 or float(scale.item()) != 1.0):
                    return None
            k_cache, v_cache = writer.arguments.get("k_cache"), writer.arguments.get("v_cache")
            if k_cache is None or v_cache is None:
                return None
            pair = []
            for cache in (k_cache, v_cache):
                if (
                    not cache.is_cuda
                    or cache.device != base.device
                    or cache.dtype != torch.float8_e4m3fn
                    or cache.shape != expected_shape
                    or cache.stride(0) != base.stride(0)
                    or cache.stride(3) != 1
                    or cache.stride(1) < 0
                    or cache.stride(2) < 0
                    or cache.untyped_storage().data_ptr() != storage_ptr
                ):
                    return None
                if tok_stride is None:
                    tok_stride, head_stride = cache.stride(1), cache.stride(2)
                elif (cache.stride(1), cache.stride(2)) != (tok_stride, head_stride):
                    return None
                ring_span = (self.window - 1) * tok_stride + (self.kv_heads - 1) * head_stride + self.key_dim
                offset = cache.data_ptr() - base_ptr
                if offset < 0 or offset + ring_span > base.shape[1]:
                    return None
                pair.append(offset)
            k_weights_list.append(norm.weight)
            offset_pairs.append(pair)
        k_weights = persistent_copy(torch.stack(k_weights_list, dim=0).contiguous())
        kv_offsets = persistent_copy(torch.tensor(offset_pairs, dtype=torch.int64, device=base.device))
        return (
            base,
            k_weights,
            kv_offsets,
            tok_stride,
            head_stride,
            eps,
            tuple(norm for norm, _ in self.layers),
            tuple(writer for _, writer in self.layers),
        )

    def _try_fused_kv_scatter(self, kv, rope, slots) -> bool:
        fused = getattr(self, "_fused_scatter", None)
        if (
            fused is None
            or not kv.is_cuda
            or kv.dtype != torch.bfloat16
            or self.inverse.ndim != 1
            or self.inverse.numel() * 2 != self.key_dim
            or rope.device != kv.device
            or self.inverse.device != kv.device
            or rope.ndim not in (1, 2)
            or rope.shape[0] != kv.shape[0]
        ):
            return False
        cache_base, k_weights, kv_offsets, tok_stride, head_stride, eps, orig_norms, orig_writers = fused
        if len(self.layers) != len(orig_norms):
            return False
        for (norm, writer), orig_norm, orig_writer in zip(self.layers, orig_norms, orig_writers, strict=True):
            if norm is not orig_norm or writer is not orig_writer or not isinstance(norm, Qwen3RMSNorm):
                return False
        if not can_context_kv_qwen3_norm_rope_scatter(
            kv,
            k_weights,
            None,
            slots,
            cache_base,
            kv_offsets,
            kv_heads=self.kv_heads,
            head_dim=self.key_dim,
            window=self.window,
            cache_tok_stride=tok_stride,
            cache_head_stride=head_stride,
            value_dim=self.value_dim,
            eps=eps,
        ):
            return False
        cos_sin = _rotary_cos_sin(rope, self.inverse, kv.dtype)
        context_kv_qwen3_norm_rope_scatter(
            kv,
            k_weights,
            cos_sin,
            slots,
            cache_base,
            kv_offsets,
            kv_heads=self.kv_heads,
            head_dim=self.key_dim,
            window=self.window,
            cache_tok_stride=tok_stride,
            cache_head_stride=head_stride,
            eps=eps,
        )
        return True

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        if not self.compact:
            positions = m.positions
            offset = positions - m.starts[m.requests]
            count = counts[m.requests]
            valid = (positions >= 0) & (offset >= 0) & (offset < count)
            valid &= offset >= (count - self.window).clamp_min(0)
            states = m.state_rows[m.requests]
        else:
            count = counts[0].long()
            kept = count.clamp(max=self.window)
            offsets = torch.arange(auxiliary.shape[0], device=auxiliary.device)
            indices = (m.query_start_loc[0] + count - kept + offsets).clamp(0, m.positions.numel() - 1)
            positions = m.positions[indices]
            valid = (offsets < kept) & (positions >= 0)
            states = m.state_rows[0]
        rope, axes = positions, rotary_positions(m)
        if axes is not m.positions:
            rope = axes[indices] if self.compact else axes
        slots = torch.where(valid, states * self.window + positions.remainder(self.window), -1)
        gathered = self.gather(self.project(auxiliary))
        if isinstance(self.norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(gathered, self.norm.weight):
            projected = qwen3_rmsnorm(gathered, self.norm.weight, self.norm.variance_epsilon)
        else:
            projected = self.norm(gathered)
        kv = self.project_kv(projected)
        if self._try_fused_kv_scatter(kv, rope, slots):
            return
        key_shape = (auxiliary.shape[0], self.kv_heads, self.key_dim)
        width = self.kv_heads * self.key_dim
        chunks = kv.view(auxiliary.shape[0], len(self.layers), width + self.kv_heads * self.value_dim)
        for index, (norm, writer) in enumerate(self.layers):
            key = _rotary(norm(chunks[:, index, :width].view(key_shape)), rope, self.inverse)
            value = chunks[:, index, width:].view(auxiliary.shape[0], self.kv_heads, self.value_dim).contiguous()
            writer(key, value, slots)

    def scratch_tensors(self):
        return ()


def _plain8_draft_templates(config, shard, scratch, device, *, examples=None, allocate_logits=True):
    attention, text = config.attention, config.text
    tokens, hidden, block = scratch.tokens, scratch.hidden_size, scratch.block_size
    coefficients_width = conv_channels(config)
    heads, kv_heads = attention.local(shard)
    rows = tokens // block
    pages = rows * ((attention.window + block + PAGE_TOKENS - 1) // PAGE_TOKENS)

    def empty(role, shape, dtype=torch.bfloat16):
        return declaration_tensor(examples, "dflash.draft." + role, shape, dtype, device)

    return SimpleNamespace(
        block_size=block,
        local_embedding=empty("local_embedding", (tokens, scratch.local_hidden_size)),
        embedding=empty("embedding", (tokens, hidden)),
        normalized=empty("normalized", (tokens, hidden)),
        qkv=empty("qkv", (tokens, heads * attention.key_dim + kv_heads * (attention.key_dim + attention.value_dim))),
        query=empty("query", (tokens, heads, attention.key_dim)),
        key=empty("key", (tokens, kv_heads, attention.key_dim)),
        value=empty("value", (tokens, kv_heads, attention.value_dim)),
        attended=empty("attended", (tokens, heads, attention.value_dim)),
        partial=empty("partial", (tokens, hidden)),
        output=empty("output", (tokens, hidden)),
        window_key=empty("window_key", (pages, PAGE_TOKENS, kv_heads, attention.key_dim), torch.float8_e4m3fn),
        window_value=empty("window_value", (pages, PAGE_TOKENS, kv_heads, attention.value_dim), torch.float8_e4m3fn),
        mlp=SimpleNamespace(
            gate_up=empty("mlp.gate_up", (tokens, 2 * text["intermediate_size"] // shard.world_size)),
            intermediate=empty("mlp.intermediate", (tokens, text["intermediate_size"] // shard.world_size)),
            output=empty("mlp.output", (tokens, hidden)),
        ),
        hidden=empty("hidden", (tokens, hidden)),
        local_logits=empty("local_logits", (tokens, scratch.local_vocabulary_size)) if allocate_logits else None,
        gathered_logits=(
            empty("gathered_logits", (tokens, scratch.local_vocabulary_size * shard.world_size))
            if allocate_logits
            else None
        ),
        convolution={
            "coefficients": empty("convolution.coefficients", (tokens, coefficients_width)),
            "before": empty("convolution.before", (tokens, hidden)),
            "after": empty("convolution.after", (tokens, hidden)),
        },
    )


class Plain8PreparedDraft:
    """DFlash2 draft forward with unrotated Plain8 projections and fused ``lm_head -> top-16`` shortlist.

    When ``shortlist_only=True``, ``isinstance(head, Plain8Weight)``, and
    ``selector_top_k == 16``, uses ``Plain8VocabularyShortlist`` (register-direct
    ``hx_plain8_lmhead_topk16_sm89``) to bypass allocating and writing the full
    ``[tokens, N_shard]`` BF16 logit tensor to HBM. Candidate-selector codebooks
    (242.5 MiB), grouped convolutions, and RMSNorms stay exact BF16.
    """

    logit_slice = None
    logit_pre_sliced = False
    selector_pre_sliced = False
    embedding_norm = None

    def __init__(
        self,
        weights,
        scratch,
        metadata,
        pool,
        *,
        runtime,
        vocabulary_runtime,
        embedding_runtime,
        coordinator,
        session,
        name,
        workspace,
        embedding,
        head,
        output_multiplier,
        final_logit_softcapping,
        examples=None,
        convolution_runtime=None,
        templates=None,
        attention_factory=Plain8DraftAttention,
        shortlist_only=False,
        shortlist_runtime=None,
        fused_shortlist=True,
        logit_slice: tuple[int, int] | None = None,
        selector_softcap_mode="before_correction",
        valid_vocabulary=None,
        embedding_norm_weight=None,
    ):
        if selector_softcap_mode not in ("before_correction", "after_correction"):
            raise ValueError(f"unsupported DFlash2 selector softcap mode: {selector_softcap_mode!r}")
        rows = metadata.starts.numel()
        if rows <= 0 or scratch.tokens != rows * scratch.block_size:
            raise ValueError("DFlash2 draft requires complete proposal blocks for every batch row")
        if logit_slice is not None:
            if metadata.sample_indices.numel() != scratch.tokens:
                raise ValueError("draft logit_slice requires sample indices covering every block position")
            if (
                not isinstance(logit_slice, tuple)
                or len(logit_slice) != 2
                or type(logit_slice[0]) is not int
                or type(logit_slice[1]) is not int
            ):
                raise ValueError("draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not 0 <= start < stop <= scratch.block_size:
                raise ValueError(
                    f"draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {scratch.block_size}"
                )
            self.logit_slice = (start, stop)
            self.logit_pre_sliced = True
            self.selector_pre_sliced = True
            output_positions = stop - start
        else:
            output_positions = scratch.block_size
        head_rows = rows * output_positions
        valid_vocab = scratch.vocabulary_size if valid_vocabulary is None else valid_vocabulary
        self.logit_shape = (head_rows, valid_vocab)
        self.logit_dtype, self.local_logit_dtype = torch.float32, torch.bfloat16
        self.local_logit_shape = (head_rows, scratch.local_vocabulary_size)
        c = weights.config.draft
        self.top_k = c.text["dflash_config"]["selector_top_k"]
        self.world_size = weights.shard.world_size
        self.shortlist_output = bool(shortlist_only)
        self.fused_plain8_shortlist = bool(
            self.shortlist_output
            and fused_shortlist
            and isinstance(head, Plain8Weight)
            and self.top_k == 16
        )
        s = (
            _plain8_draft_templates(
                c,
                weights.shard,
                scratch,
                embedding.device,
                examples=examples,
                allocate_logits=not self.fused_plain8_shortlist,
            )
            if templates is None
            else templates
        )
        self.embedding = PreparedShardedEmbedding(
            embedding,
            metadata.token_ids,
            s.local_embedding,
            s.embedding,
            runtime=embedding_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".embedding",
            num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)
        self.layers = []
        _, conv_group = conv_geometry(c)
        shared_inverse = (
            _inverse(c.attention, embedding.device)
            if attention_factory is Plain8DraftAttention and weights.draft.layers
            else None
        )
        for index, layer in enumerate(weights.draft.layers):
            prefix = f"{name}.layer{index}"
            attention_source, mlp_source = s.convolution["before"], s.convolution["before"]
            conv = {
                kind: PreparedGroupedConvolution(
                    s.normalized,
                    getattr(layer, kind),
                    block_size=scratch.block_size,
                    group_size=conv_group,
                    session=session,
                    name=prefix + "." + kind,
                    buffers=s.convolution,
                    token_capacity=s.convolution["before"].shape[0],
                    runtime=convolution_runtime,
                    coordinator=coordinator,
                )
                for kind in ("attention_conv", "mlp_conv")
            }
            for operation in conv.values():
                operation.functional(session=session)
            attention_kwargs = {"inverse": shared_inverse} if shared_inverse is not None else {}
            attention = attention_factory(
                index,
                layer,
                attention_source,
                c,
                weights.shard,
                s,
                metadata,
                pool,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".attention",
                workspace=workspace,
                **attention_kwargs,
            )
            mlp = Plain8PreparedMLP(
                mlp_source,
                layer.mlp,
                s.mlp.gate_up,
                s.mlp.intermediate,
                s.mlp.output,
                session=session,
                name=prefix + ".mlp",
                workspace=workspace,
            ).functional(session=session)
            reduction = PreparedAllReduce(
                s.mlp.output,
                s.output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".mlp.reduce",
            ).functional(session=session)
            self.layers.append(
                (
                    _norm(layer.input_norm, c.text["rms_norm_eps"]),
                    conv["attention_conv"],
                    attention,
                    _norm(layer.post_attention_norm, c.text["rms_norm_eps"]),
                    conv["mlp_conv"],
                    mlp,
                    reduction,
                )
            )
        self.norm = _norm(weights.draft.norm, c.text["rms_norm_eps"])
        self.embedding_norm = (
            None
            if embedding_norm_weight is None
            else _norm(embedding_norm_weight, c.text["rms_norm_eps"])
        )
        head_hidden = s.hidden[:head_rows]
        head_local_logits = None if s.local_logits is None else s.local_logits[:head_rows]
        head_gathered_logits = None if s.gathered_logits is None else s.gathered_logits[:head_rows]
        head_softcap = final_logit_softcapping if selector_softcap_mode == "before_correction" else None
        if self.shortlist_output:
            if self.world_size > 1 and shortlist_runtime is None:
                raise ValueError("distributed DFlash2 shortlist selection requires shortlist_runtime")
            self.vocab_offset = persistent_copy(
                torch.tensor(
                    weights.shard.rank * scratch.local_vocabulary_size,
                    dtype=torch.int32,
                    device=embedding.device,
                )
            )
            if self.fused_plain8_shortlist:
                self.head = Plain8VocabularyShortlist(
                    head_hidden,
                    head,
                    self.vocab_offset,
                    vocab_size=valid_vocab,
                    multiplier=output_multiplier,
                    softcap=head_softcap,
                    session=session,
                    name=name + ".head",
                    workspace=workspace,
                ).functional(session=session)
            else:
                self.head = PreparedVocabularyProjection(
                    head_hidden,
                    head,
                    head_local_logits,
                    head_local_logits,
                    runtime=None,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".head",
                    activation_mode="a16",
                    workspace=workspace,
                    gather=False,
                ).functional(session=session)
            if self.world_size > 1:
                self.shortlist_cols = ((self.top_k * 4 + 63) // 64) * 64
                send = declaration_tensor(
                    examples,
                    "dflash.draft.shortlist_send",
                    (head_rows, self.shortlist_cols),
                    torch.bfloat16,
                    embedding.device,
                )
                gathered = declaration_tensor(
                    examples,
                    "dflash.draft.shortlist_gathered",
                    (head_rows, self.shortlist_cols * self.world_size),
                    torch.bfloat16,
                    embedding.device,
                )
                self.shortlist_gather = PreparedAllGather(
                    send,
                    gathered,
                    runtime=shortlist_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".shortlist_gather",
                ).functional(session=session)
            else:
                self.shortlist_cols = 0
                self.shortlist_gather = None
        else:
            self.head = PreparedVocabularyProjection(
                head_hidden,
                head,
                head_local_logits,
                head_gathered_logits,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".head",
                activation_mode="a16",
                workspace=workspace,
            ).functional(session=session)
            self.vocab_offset = None
            self.shortlist_cols = 0
            self.shortlist_gather = None
        post_softcap = final_logit_softcapping if selector_softcap_mode == "after_correction" else None
        self.selector = PreparedCandidateSelector(
            head_hidden.view(rows, output_positions, s.hidden.shape[-1]),
            weights.draft.selector,
            top_k=self.top_k,
            session=session,
            name=name + ".selector",
            post_softcap=post_softcap,
            valid_vocabulary=valid_vocab,
        ).functional(session=session)
        self.block_size = scratch.block_size
        self.hidden_size = scratch.hidden_size
        self.vocabulary_size = valid_vocab
        self.multiplier = output_multiplier
        self.softcap = head_softcap

    @property
    def _output_positions(self) -> int:
        return self.block_size if self.logit_slice is None else self.logit_slice[1] - self.logit_slice[0]

    def release_outputs(self):
        return self

    def _merge_local_shortlist(
        self, unary: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = self._output_positions
        if self.shortlist_gather is not None:
            words_per_rank = self.shortlist_cols // 2
            if words_per_rank == 2 * self.top_k:
                packet = torch.cat((unary.view(torch.int32), ids), dim=-1).view(torch.bfloat16)
            else:
                pad = torch.zeros(
                    (unary.shape[0], words_per_rank - 2 * self.top_k),
                    dtype=torch.int32,
                    device=unary.device,
                )
                packet = torch.cat((unary.view(torch.int32), ids, pad), dim=-1).view(torch.bfloat16)
            gathered = self.shortlist_gather(packet)
            if (
                gathered.is_cuda
                and 1 <= self.top_k <= 32
                and self.shortlist_cols % 2 == 0
                and words_per_rank >= 2 * self.top_k
            ):
                unary, ids = shortlist_topk_merge(
                    gathered,
                    top_k=self.top_k,
                    world_size=self.world_size,
                    shortlist_cols=self.shortlist_cols,
                )
                return unary.view(-1, positions, self.top_k), ids.view(-1, positions, self.top_k)
            g_words = gathered.view(torch.int32).view(unary.shape[0], self.world_size, words_per_rank)
            all_vals = g_words[:, :, : self.top_k].reshape(
                unary.shape[0], self.world_size * self.top_k
            ).view(torch.float32)
            all_ids = g_words[:, :, self.top_k : 2 * self.top_k].reshape(
                unary.shape[0], self.world_size * self.top_k
            )
            # Deterministic cross-rank tie-breaking by lowest global token ID:
            # pack order-preserving signed IEEE-754 float32 bits in upper 32 bits
            # and inverted non-negative token ID in lower 31 bits (fits signed int64).
            raw_bits = torch.where(all_vals == 0, torch.zeros_like(all_ids), all_vals.view(torch.int32))
            ord_val = torch.where(raw_bits >= 0, raw_bits, raw_bits ^ 0x7FFFFFFF).to(torch.int64)
            inv_id = (0x7FFFFFFF - all_ids.to(torch.int64)) & 0x7FFFFFFF
            composite = (ord_val << 31) | inv_id
            _, best = composite.topk(self.top_k, dim=-1, sorted=True)
            unary = all_vals.gather(-1, best)
            ids = all_ids.gather(-1, best)
        return unary.view(-1, positions, self.top_k), ids.long().view(-1, positions, self.top_k)

    def _shortlist_from_local_logits(self, local_logits):
        local_vocab = local_logits.shape[-1]
        padded = local_vocab * self.world_size != self.vocabulary_size
        monotonic = self.multiplier > 0 and (self.softcap is None or self.softcap > 0)
        positions = self._output_positions
        if monotonic and can_shortlist_topk(
            local_logits,
            self.vocab_offset,
            top_k=self.top_k,
            vocabulary_size=self.vocabulary_size,
            world_size=self.world_size,
            shortlist_cols=self.shortlist_cols if self.shortlist_gather is not None else 0,
        ):
            if self.shortlist_gather is not None:
                packet = shortlist_topk_pack(
                    local_logits,
                    self.vocab_offset,
                    top_k=self.top_k,
                    vocabulary_size=self.vocabulary_size,
                    multiplier=self.multiplier,
                    softcap=self.softcap,
                    padded=padded,
                    shortlist_cols=self.shortlist_cols,
                )
                gathered = self.shortlist_gather(packet)
                unary, ids = shortlist_topk_merge(
                    gathered,
                    top_k=self.top_k,
                    world_size=self.world_size,
                    shortlist_cols=self.shortlist_cols,
                )
            else:
                unary, ids = shortlist_topk(
                    local_logits,
                    self.vocab_offset,
                    top_k=self.top_k,
                    vocabulary_size=self.vocabulary_size,
                    multiplier=self.multiplier,
                    softcap=self.softcap,
                    padded=padded,
                )
            return unary.view(-1, positions, self.top_k), ids.view(-1, positions, self.top_k)
        valid_col = None
        if padded:
            col_ids = torch.arange(local_vocab, device=local_logits.device, dtype=torch.int32) + self.vocab_offset
            valid_col = col_ids < self.vocabulary_size
        if monotonic:
            if padded:
                local_logits = torch.where(valid_col[None, :], local_logits, -torch.inf)
            local_vals, local_pos = local_logits.topk(self.top_k, dim=-1, sorted=False)
            ids = local_pos.to(torch.int32) + self.vocab_offset
            unary = local_vals.float() * self.multiplier
            if self.softcap is not None:
                unary = (unary / self.softcap).tanh() * self.softcap
                if padded:
                    unary = torch.where(ids < self.vocabulary_size, unary, -torch.inf)
        else:
            scores = local_logits.float() * self.multiplier
            if self.softcap is not None:
                scores = (scores / self.softcap).tanh() * self.softcap
            if padded:
                scores = torch.where(valid_col[None, :], scores, -torch.inf)
            unary, local_pos = scores.topk(self.top_k, dim=-1, sorted=False)
            ids = local_pos.to(torch.int32) + self.vocab_offset
        return self._merge_local_shortlist(unary, ids)

    def forward(self, metadata):
        m = metadata
        embedding = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1])
        if self.embedding_norm is not None:
            embedding = self.embedding_norm(embedding)
        sample_indices = m.sample_indices
        if self.logit_slice is not None:
            start, stop = self.logit_slice
            sample_indices = sample_indices.view(-1, self.block_size)[:, start:stop].reshape(-1)
        num_layers = len(self.layers)
        if num_layers == 0:
            if isinstance(self.norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(
                embedding, self.norm.weight, indices=sample_indices
            ):
                hidden = qwen3_rmsnorm(
                    embedding, self.norm.weight, self.norm.variance_epsilon, indices=sample_indices
                )
            else:
                hidden = self.norm(embedding[sample_indices])
        else:
            first_norm = self.layers[0][0]
            if isinstance(first_norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(embedding, first_norm.weight):
                normalized = qwen3_rmsnorm(embedding, first_norm.weight, first_norm.variance_epsilon)
            else:
                normalized = first_norm(embedding)
            cached_inverse = None
            cached_cos_sin = None
            rope_pos = None
            for layer_index, (_, conv, attention, post_norm, mlp_conv, mlp, reduce) in enumerate(self.layers):
                attention_input, attention_coefficients = conv.prepare(normalized)
                if type(attention) is Plain8DraftAttention:
                    inv = attention.inverse
                    if inv is cached_inverse:
                        cos_sin = cached_cos_sin
                    else:
                        cos_sin = None
                        if (
                            isinstance(attention.q_norm, Qwen3RMSNorm)
                            and isinstance(attention.k_norm, Qwen3RMSNorm)
                            and inv.is_cuda
                            and inv.ndim == 1
                            and attention_input.is_cuda
                            and attention_input.dtype == torch.bfloat16
                        ):
                            if rope_pos is None:
                                rope_pos = rotary_positions(m)
                            if (
                                rope_pos.device == inv.device
                                and rope_pos.ndim in (1, 2)
                                and rope_pos.shape[0] == attention_input.shape[0]
                            ):
                                cos_sin = _rotary_cos_sin(rope_pos, inv, attention_input.dtype)
                                cached_inverse = inv
                                cached_cos_sin = cos_sin
                    attention_output = attention(attention_input, metadata=m, rotary_cos_sin=cos_sin)
                else:
                    attention_output = attention(attention_input, metadata=m)
                if (
                    isinstance(conv, PreparedGroupedConvolution)
                    and isinstance(post_norm, Qwen3RMSNorm)
                    and conv.can_fuse_residual_norm(
                        attention_output, attention_coefficients, embedding, post_norm.weight
                    )
                ):
                    embedding, normalized = conv.finish_residual_norm(
                        attention_output,
                        attention_coefficients,
                        embedding,
                        post_norm.weight,
                        post_norm.variance_epsilon,
                    )
                else:
                    embedding = embedding + conv.finish(attention_output, attention_coefficients)
                    normalized = post_norm(embedding)
                mlp_input, mlp_coefficients = mlp_conv.prepare(normalized)
                mlp_output = reduce(mlp(mlp_input))
                if layer_index + 1 < num_layers:
                    next_norm = self.layers[layer_index + 1][0]
                    if (
                        isinstance(mlp_conv, PreparedGroupedConvolution)
                        and isinstance(next_norm, Qwen3RMSNorm)
                        and mlp_conv.can_fuse_residual_norm(
                            mlp_output, mlp_coefficients, embedding, next_norm.weight
                        )
                    ):
                        embedding, normalized = mlp_conv.finish_residual_norm(
                            mlp_output,
                            mlp_coefficients,
                            embedding,
                            next_norm.weight,
                            next_norm.variance_epsilon,
                        )
                    else:
                        embedding = embedding + mlp_conv.finish(mlp_output, mlp_coefficients)
                        normalized = next_norm(embedding)
                else:
                    if (
                        isinstance(mlp_conv, PreparedGroupedConvolution)
                        and isinstance(self.norm, Qwen3RMSNorm)
                        and mlp_conv.can_fuse_residual_norm(
                            mlp_output, mlp_coefficients, embedding, self.norm.weight, indices=sample_indices
                        )
                    ):
                        hidden = mlp_conv.finish_residual_norm(
                            mlp_output,
                            mlp_coefficients,
                            embedding,
                            self.norm.weight,
                            self.norm.variance_epsilon,
                            indices=sample_indices,
                        )
                    else:
                        embedding = embedding + mlp_conv.finish(mlp_output, mlp_coefficients)
                        hidden = self.norm(embedding[sample_indices])
        positions = self._output_positions
        if self.fused_plain8_shortlist:
            local_vals, local_ids = self.head(hidden)
            shortlist = self._merge_local_shortlist(local_vals, local_ids)
            selector_features = self.selector.prepare_features(hidden.view(-1, positions, self.hidden_size))
            return hidden, shortlist, selector_features
        if self.shortlist_output:
            local_logits = self.head(hidden)
            shortlist = self._shortlist_from_local_logits(local_logits)
            selector_features = self.selector.prepare_features(hidden.view(-1, positions, self.hidden_size))
            return hidden, shortlist, selector_features
        logits = self.head(hidden)
        unary = logits[:, : self.vocabulary_size].float() * self.multiplier
        logits = unary if self.softcap is None else (unary / self.softcap).tanh() * self.softcap
        selector_features = self.selector.prepare_features(hidden.view(-1, positions, self.hidden_size))
        return hidden, logits, selector_features

    def __call__(self, metadata):
        hidden, logits, selector_features = self.forward(metadata)
        return logits, selector_features, {"head_hidden": hidden.view(-1, self._output_positions, self.hidden_size)}

    def scratch_tensors(self):
        return ()


@dataclass
class TargetRuntime:
    gdn: object
    qsa: object
    ple: object
    capture_metadata: object
    metadata: object
    inputs: object = None


@dataclass(frozen=True)
class CaptureMetadata:
    positions: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    requests: torch.Tensor
    state_rows: torch.Tensor
    query_start_loc: torch.Tensor
    rotary_positions: torch.Tensor | None = None


def draft_embedding(embedding, shard):
    """Return this rank's draft embedding columns in storage that starts at offset zero.

    Tensor-parallel ranks bind one compiled forward whose input bindings include storage
    offsets. A column view of the replicated target table starts at a rank-dependent offset,
    so tensor-parallel ranks receive a contiguous copy of their columns in persistent core
    storage. One rank uses the target table directly.
    """
    first, last = shard.partition(embedding.shape[1], alignment=64)
    sliced = embedding[:, first:last]
    if shard.world_size == 1 and sliced.is_contiguous():
        return sliced
    target = persistent_empty(sliced.shape, sliced.dtype, sliced.device)
    target.copy_(sliced)
    record_numeric_tensor(target)
    return target


class PreparedTargetState:
    """Translate packed verification rows to QSA, GDN and PLE metadata."""

    def __init__(self, owner, metadata):
        self.owner, self.metadata = owner, metadata
        self.inputs, self.requests, self.pool = owner.inputs, owner.requests, owner.pool
        self.tokens, self.rows = metadata.token_ids.numel(), metadata.starts.numel()
        self.mode = "decode"
        device = metadata.token_ids.device
        self.gdn = DeltaMetadata.allocate(self.rows, device,
            verification_columns=metadata.max_query_tokens)
        self.qsa = QSAMetadata.allocate(tokens=self.tokens, batch=self.rows,
            context=owner.context, device=device)
        self.token_state = PreparedTokenState(owner.requests, metadata.token_ids,
            metadata.query_start_loc, owner.inputs.row_slot_ids[:self.rows],
            owner.inputs.row_generations[:self.rows], owner.inputs.live_rows,
            history=owner.requests.ple_history, history_pad_id=248044)
        self.token_state.prepare()
        self.ple = PLEMetadata(metadata.token_ids, self.gdn.query_start_loc,
            self.token_state.history, self.gdn.convolution_slots, self.gdn.fresh,
            self.gdn.accepted_tokens, self.gdn.num_seqs, self.gdn.num_tokens)
        self.slot_ids = torch.arange(owner.requests.capacity, device=device)

    def prepare_hidden(self, hidden, sample):
        expected_hidden = self.owner.target_weights.geometry.hidden_size
        if sample.shape != (self.metadata.sample_indices.numel(), expected_hidden):
            raise ValueError("Qwen DFlash2 sampling rows must match logical verification rows")
        self.hidden, self.sample = hidden, sample

    def prepare_residual(self, residual):
        pass

    def functional(self):
        if self.metadata is None:
            return self
        self.token_state.functional()
        self.gdn = self.qsa = self.ple = self.metadata = self.hidden = self.sample = None
        self.slot_ids = None
        return self

    def _delta(self, m):
        o = self.owner
        active = m.lengths > 0
        slots = o.inputs.row_slot_ids[:self.rows].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        state_indices = torch.zeros((self.rows, m.max_query_tokens), dtype=torch.int64, device=slots.device)
        state_indices[:, 0].copy_(m.state_rows)
        return DeltaMetadata(m.query_start_loc, torch.where(active, m.state_rows, -1),
            torch.zeros_like(active), torch.where(active, o.previous_accepted[safe], 1), state_indices,
            m.state_rows, m.state_rows, torch.zeros_like(m.state_rows), torch.zeros_like(m.lengths),
            m.live_counts[1:], m.live_counts[:1])

    def begin_runtime(self, m):
        _, _, history, _ = self.token_state.gather()
        g = self._delta(m)
        slots = self.owner.inputs.row_slot_ids[:self.rows].long()
        active = m.lengths > 0
        valid = m.positions >= 0
        if getattr(m, "rotary_positions", None) is not None:
            rope = torch.where(valid, m.rotary_positions[:, 0], -1)
        else:
            delta = self.owner.pool.reserved_region("rope_delta")[m.state_rows[m.requests], 0]
            rope = torch.where(valid, m.positions + delta, -1)
        page = m.page_table[m.requests, (m.positions // 64).clamp(0, m.page_table.shape[1] - 1)]
        q = QSAMetadata(m.page_table, m.page_table, torch.where(active, slots + 1, -1),
            torch.where(valid, m.requests, -1), m.positions, rope[:, None].expand(-1, 3).contiguous(),
            torch.where(active, m.starts + m.lengths, 0).to(torch.int32), m.query_start_loc,
            g.accepted_tokens, torch.zeros_like(active),
            torch.where(valid, page.long() * 64 + m.positions.remainder(64), -1))
        ple = PLEMetadata(m.token_ids, g.query_start_loc, history, g.convolution_slots, g.fresh,
                          g.accepted_tokens, g.num_seqs, g.num_tokens)
        return TargetRuntime(g, q, ple, m, m, inputs=self.owner.inputs)

    def finish_runtime(self, runtime, hidden, residual):
        m = runtime.metadata
        sample = hidden[m.sample_indices]
        if m.max_query_tokens == 1:
            self.retain_accepted(m.lengths)
        return sample

    def retain_accepted(self, counts):
        slots = self.inputs.row_slot_ids[:self.rows]
        slot_ids = self.slot_ids if self.slot_ids is not None else torch.arange(self.requests.capacity, device=slots.device)
        match = (slot_ids[:, None] == slots[None, :]) & (counts[None, :] > 0)
        accepted = torch.where(match, counts[None, :], 0).sum(1).to(torch.int32)
        self.owner.previous_accepted.copy_(torch.where(match.any(1), accepted,
            self.owner.previous_accepted))


class PreparedTarget:
    """Expose Qwen's target forward to the shared speculative round."""

    def __init__(self, owner, scratch, metadata, *, session, name, workspace, mode,
                 vocabulary_parallel=False, loop_passes: int = 1, **collectives):
        self.session = session
        self.state = PreparedTargetState(owner, metadata)
        wide = metadata.max_query_tokens > 1
        records = owner.records_for_depth(loop_passes) if wide else None
        qsa_shard = (
            dict(qsa_gather_runtime=owner.qsa_gather_runtime, qsa_shard_mode="group")
            if (getattr(owner, "qsa_gather_runtime", None) is not None
                and self.state.tokens <= 128
                and owner.context % (64 * owner.target_weights.shard.world_size) == 0)
            else {}
        )
        self.forward = PreparedDecoder(owner.target_weights, scratch, self.state,
            owner.cache, owner.rotary, owner.table, workspace,
            owner.completion, owner.frame, owner.sequence, session=session, name=name,
            max_cache_pages=owner.max_cache_pages, verification=True,
            gdn_records=records, gdn_in_place=not wide,
            vocabulary_parallel=vocabulary_parallel,
            loop_passes=loop_passes,
            loop_sidecar=owner.loop_sidecar if loop_passes > 1 else None,
            loop_cd_omega=owner.loop_cd_omega if loop_passes > 1 else None,
            **qsa_shard, **collectives)
        self.forward.capture_context(metadata, owner.weights.config.draft, examples=owner.examples)
        self.auxiliary = self.forward.auxiliary
        self.local_logits = self.forward.local_logits
        self.scratch = SimpleNamespace(logits=self.forward.scratch.logits,
            local_logits=self.forward.local_logits,
            hidden=self.forward.scratch.sample_hidden)
        self.commit_counts = torch.zeros_like(metadata.lengths)
        self.replay = None
        if wide:
            g = owner.target_weights.geometry
            heads = records.delta.shape[2]
            key_heads = g.linear_num_key_heads // owner.target_weights.shard.world_size
            active_states = {layer: owner.pool.gdn[layer].recurrent for layer in records.layers}
            self.replay = PreparedGDNCommit(owner.pool.backing,
                active_states,
                records, self.state.gdn, self.commit_counts,
                key_heads=key_heads, value_heads=heads)
        owner.decoders.append(self.forward)

    def release_outputs(self):
        self.forward.functional(session=self.session)
        self.forward.release_outputs()
        if self.replay is not None:
            self.replay.functional(session=self.session, dynamic_metadata=True)
        self.scratch = self.auxiliary = self.commit_counts = self.local_logits = None

    def __call__(self, metadata):
        runtime = self.state.begin_runtime(metadata)
        hidden, logits, auxiliary, records = self.forward(runtime)
        return hidden, logits, auxiliary.draft_features, records

    def commit(self, counts, records=None, metadata=None):
        if self.replay is not None:
            self.replay(counts, records=records, metadata=self.state._delta(metadata))
        self.state.retain_accepted(counts)


class PreparedQwenContextAbsorption:
    def __init__(self, decoder, context, *, session):
        self.decoder, self.context = decoder, context.functional()
        decoder.functional(session=session)
        decoder.release_outputs()

    def __call__(self):
        decoder = self.decoder
        errors = None if decoder.embedding_injection is None else decoder.embedding_injection.validate()
        runtime = decoder.state.begin_runtime()
        runtime.injection_errors = errors
        lengths = runtime.gdn.query_start_loc[1:] - runtime.gdn.query_start_loc[:-1]
        metadata = CaptureMetadata(positions=runtime.qsa.query_positions,
            starts=runtime.values["positions"], lengths=lengths,
            requests=runtime.qsa.request_ids, state_rows=runtime.gdn.convolution_slots,
            query_start_loc=runtime.gdn.query_start_loc,
            rotary_positions=runtime.qsa.rope_positions)
        runtime.capture_metadata = metadata
        _, _, auxiliary, _ = decoder(runtime)
        self.context(auxiliary.draft_features, metadata.lengths, metadata)


class SpeculativePreparation(DFlash2Preparation):
    def __init__(self, *, weights, draft_weights, draft_config, draft_embedding, pool, requests, inputs, scratch,
                 workspaces, rotary, cache, table, session, completion, frame, sequence,
                 context, prefill_capacity, max_cache_pages, draft_head=None,
                 runtime=None, vocabulary_runtime=None, coordinator=None, verification_width=8,
                 sampling_workspace=None, gather_runtime=None, result_runtime=None,
                 shortlist_runtime=None, qsa_gather_runtime=None,
                 block_proposal_broadcast=False, shortlist_only=False,
                 vocabulary_top_k=None, target_topk_runtime=None, logprob_runtime=None,
                 loop_sidecar=None, loop_cd_omega=None, loop_depths=(1,),
                 lm_head_quantization=None, draft_head_quantization=None,
                 dflash_quantization=None, plain8_group_size=128):
        self.target_weights, self.cache, self.rotary, self.table = weights, cache, rotary, table
        self.context, self.max_cache_pages = context, max_cache_pages
        self.qsa_gather_runtime = qsa_gather_runtime
        self.loop_sidecar = loop_sidecar
        self.loop_cd_omega = loop_cd_omega
        self.loop_depths = tuple(loop_depths)
        device = pool.backing.device
        self.decoders, self.owners = [], []
        self.previous_accepted = torch.ones(requests.capacity, dtype=torch.int32, device=device)
        self.draft_tables = None

        # Optional online Plain8 (rot_in=1, symmetric INT8) conversion for
        # 5-layer DFlash2 drafter linear projections (242.5 MiB codebooks stay BF16).
        if not has_plain8_weights(draft_weights):
            dflash_mode, dflash_gs = resolve_dflash_quantization(
                dflash_quantization=dflash_quantization,
                device=device,
                plain8_group_size=plain8_group_size,
            )
            if dflash_mode == "plain8":
                draft_weights = quantize_draft_weights_plain8(draft_weights, group_size=dflash_gs)
        self.draft_weights = draft_weights

        # Optional SM89 Plain8 lm_head (shared in-place or draft-only) for
        # +508 MB VRAM savings (shared TP2/TP4) and fused register-direct top-16.
        if draft_head is None:
            head_mode, head_gs = resolve_lm_head_quantization(
                lm_head_quantization=lm_head_quantization,
                draft_head_quantization=draft_head_quantization,
                device=device,
                vocabulary_runtime=vocabulary_runtime,
                plain8_group_size=plain8_group_size,
            )
            if head_mode == "plain8_shared":
                effective_head = replace_lm_head_with_plain8(weights.tree, group_size=head_gs)
            elif head_mode == "plain8_draft":
                effective_head = plain8_draft_head(weights.tree.lm_head.weight, group_size=head_gs)
            else:
                effective_head = weights.tree.lm_head.weight
                if isinstance(effective_head, Plain8Weight):
                    head_mode = "plain8_shared"
        else:
            head_mode = "plain8_draft" if isinstance(draft_head, Plain8Weight) else "custom"
            effective_head = draft_head
        self.lm_head_quantization_mode = head_mode
        self.draft_head = effective_head

        g = weights.geometry
        heads = next(iter(pool.gdn.values())).recurrent.shape[1]
        key_heads = g.linear_num_key_heads // weights.shard.world_size
        self.records_by_depth = {
            depth: GDNLayerRecords.allocate(
                active_gdn_layers(g, depth), requests.capacity, device,
                key_heads=key_heads, value_heads=heads, width=verification_width,
            )
            for depth in self.loop_depths
        }
        self.records = self.records_by_depth[1] if 1 in self.records_by_depth else next(iter(self.records_by_depth.values()))
        facade = SimpleNamespace(config=SimpleNamespace(
            text={"hidden_size": g.hidden_size, "vocab_size": g.vocab_size}, draft=draft_config),
            draft=draft_weights, shard=weights.shard)

        def decoder(weights, tables, scratch, metadata, pool, **kwargs):
            return PreparedTarget(self, scratch, metadata, **kwargs)

        super().__init__(facade, pool, requests, inputs, scratch, decoder=decoder,
            embedding=draft_embedding,
            head=effective_head,
            page_tokens=64, completion=completion, frame=frame, sequence=sequence,
            session=session, workspace=workspaces, verification_width=verification_width,
            runtime=runtime, vocabulary_runtime=vocabulary_runtime, coordinator=coordinator,
            block_size=draft_config.block_size, gather_runtime=gather_runtime,
            result_runtime=result_runtime, shortlist_runtime=shortlist_runtime,
            block_proposal_broadcast=block_proposal_broadcast, shortlist_only=shortlist_only,
            vocabulary_top_k=vocabulary_top_k, target_topk_runtime=target_topk_runtime,
            logprob_runtime=logprob_runtime)

        self._use_plain8_context = has_plain8_weights(draft_weights)
        self._use_plain8_draft = self._use_plain8_context or isinstance(effective_head, Plain8Weight)
        if self._use_plain8_context:
            self.forwards.context = partial(
                Plain8PreparedContext,
                runtime=gather_runtime,
                coordinator=coordinator,
                examples=self.examples,
            )
        if self._use_plain8_draft:
            self.forwards.draft = partial(
                Plain8PreparedDraft,
                embedding=draft_embedding,
                head=effective_head,
                output_multiplier=1.0,
                final_logit_softcapping=None,
                embedding_runtime=gather_runtime,
                examples=self.examples,
                shortlist_only=shortlist_only,
                shortlist_runtime=shortlist_runtime,
            )

    def records_for_depth(self, loop_passes: int):
        if self.records_by_depth is not None and loop_passes in self.records_by_depth:
            return self.records_by_depth[loop_passes]
        return self.records

    def round(self, batch, width, name, *, target_token_capacity=None, loop_passes: int = 1):
        if loop_passes == 1:
            return super().round(batch, width, name, target_token_capacity=target_token_capacity)
        from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

        def depth_decoder(weights, tables, scratch, metadata, pool, **kwargs):
            return PreparedTarget(self, scratch, metadata, loop_passes=loop_passes, **kwargs)

        forwards = SimpleNamespace(
            decoder=depth_decoder,
            context=self.forwards.context,
            draft=self.forwards.draft,
            markov=self.forwards.markov,
        )
        operation = PreparedParallelDraftRound(
            self, batch, width, name,
            target_token_capacity=target_token_capacity,
            forwards=forwards,
        )
        operation.prepare()
        self.owners.append(operation)
        return operation

    def buffers(self):
        return {}

    def prefill(self, decoder, name):
        s = decoder.state
        metadata = CaptureMetadata(positions=s.qsa.query_positions,
            starts=s.token_state.positions,
            lengths=s.gdn.query_start_loc[1:] - s.gdn.query_start_loc[:-1],
            requests=s.qsa.request_ids, state_rows=s.gdn.convolution_slots,
            query_start_loc=s.gdn.query_start_loc,
            rotary_positions=s.qsa.rope_positions)
        decoder.capture_context(metadata, self.weights.config.draft,
            compact_prefill=True, examples=self.examples)
        context_cls = Plain8PreparedContext if getattr(self, "_use_plain8_context", False) else PreparedContext
        context = context_cls(self.weights, decoder.auxiliary, metadata, self.pool,
            session=self.session, name=name + ".context", workspace=self.workspace,
            runtime=self.gather_runtime, coordinator=self.collectives["coordinator"],
            compact_prefill=True, examples=self.examples)
        operation = PreparedQwenContextAbsorption(decoder, context, session=self.session)
        self.owners.append(operation)
        return operation

    def resume(self, resume):
        return resume

    def rebind_pages_for_preparation(self, cache):
        self.cache = cache

    def release_examples(self):
        super().release_examples()
        self.records = None
        self.records_by_depth = None
