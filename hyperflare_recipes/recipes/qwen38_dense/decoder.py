# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Canonical Qwen dense layers with prepared projections and persistent GPU caches."""

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
import threading

import torch
import triton

from hyperflare_recipes.components.collectives import PreparedAllReduceAdd, PreparedAllReduceRMSNorm
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.dflash2 import PreparedContextCapture
from hyperflare_recipes.components.gated_delta import GDNScratch, PreparedGDN
from hyperflare_recipes.components.head_gate import PreparedHeadGate
from hyperflare_recipes.components.linear import QuantizedProjection, prepare_projection
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_batch import rotary_offset_region, rotary_positions
from hyperflare_recipes.components.recurrent import DeltaMetadata, _commit_convolution
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.head_norm_rope import head_norm_rope, qk_head_norm_rope_kv_write
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.quantization import linear_format
from ignition.preparation.tuning import register_finalizer

from .config import PAGE_TOKENS, rotary_axes, rotary_sections


@dataclass(frozen=True)
class Scratch:
    """Declaration and tuning examples released before forward compilation."""

    activations: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor
    gdn: GDNScratch
    quantized: torch.Tensor
    local_logits: torch.Tensor | None = None

    @classmethod
    def allocate(cls, tokens, rows, config, device):
        def zeros(shape):
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)
        quantized_width = (max(config.hidden, config.text["num_attention_heads"] * config.text["head_dim"], 6144)
            if any(linear_format(config.quantization, name) == "tensor_fp8" for name in config.quantization) else 0)
        quantized_shape = (tokens * quantized_width,)
        quantized = torch.zeros(quantized_shape, dtype=torch.uint8, device=device)
        return cls(zeros((tokens, config.hidden)), zeros((rows, config.hidden)),
                   zeros((rows, config.vocabulary)),
                   GDNScratch.allocate(
                       tokens, device, hidden_size=config.hidden,
                       key_heads=config.text.get("linear_num_key_heads", 16),
                       value_heads=config.text.get("linear_num_value_heads", 48),
                       pack_ba=config.pack_gdn_inputs,
                       contiguous_qkv_input=bool(
                           getattr(config, "is_exl3", False)
                           and not getattr(config, "trellis_fused_siblings", True)
                       ),
                   ), quantized,
                   zeros((rows, config.local_vocabulary)))

    def rows(self, tokens, rows):
        return Scratch(self.activations[:tokens], self.hidden[:rows], self.logits[:rows],
                       self.gdn.rows(tokens), self.quantized,
                       None if self.local_logits is None else self.local_logits[:rows])


_IEEE_FP32_MATMUL_LOCK = threading.Lock()


@contextmanager
def _ieee_fp32_matmul(device_type: str):
    """Disable autocast and TF32 lowering for a single FP32 affine call.

    PyTorch's CUDA matmul precision switches are process-global. Holding the
    module lock across the mutation and the yield keeps concurrent FP32 relay
    calls from observing a restored or partially updated precision context.
    Setter failures propagate so the call never degrades silently to TF32.
    """
    if device_type != "cuda":
        with torch.autocast(device_type=device_type, enabled=False):
            yield
        return
    matmul = torch.backends.cuda.matmul
    with _IEEE_FP32_MATMUL_LOCK:
        if hasattr(matmul, "fp32_precision"):
            previous = matmul.fp32_precision
            if previous != "ieee":
                matmul.fp32_precision = "ieee"
                if matmul.fp32_precision != "ieee":
                    matmul.fp32_precision = previous
                    raise RuntimeError("CUDA matmul precision setter did not select IEEE FP32")
            try:
                with torch.autocast(device_type="cuda", enabled=False):
                    yield
            finally:
                if previous != "ieee":
                    matmul.fp32_precision = previous
            return
        previous = matmul.allow_tf32
        if previous:
            matmul.allow_tf32 = False
            if matmul.allow_tf32:
                matmul.allow_tf32 = previous
                raise RuntimeError("CUDA matmul precision setter did not disable TF32")
        try:
            with torch.autocast(device_type="cuda", enabled=False):
                yield
        finally:
            if previous:
                matmul.allow_tf32 = previous


@torch.library.custom_op("flare::ieee_fp32_affine_out", mutates_args=("out",))
def _ieee_fp32_affine_out(
    source: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Compute ``out = source @ weight.T + bias`` in IEEE FP32 into caller-owned storage."""
    with _ieee_fp32_matmul(source.device.type):
        torch.addmm(bias, source, weight.t(), out=out)


@_ieee_fp32_affine_out.register_fake
def _fake_ieee_fp32_affine_out(source, weight, bias, out):
    pass


class RelayAffine(torch.nn.Module):
    """Apply an IEEE FP32 affine map to the complete residual stream and restore its dtype."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, *, hidden: int):
        super().__init__()
        if (weight.ndim != 2 or tuple(weight.shape) != (hidden, hidden)
                or weight.dtype != torch.float32 or not weight.is_contiguous()):
            raise ValueError(f"relay.weight must be a contiguous FP32 [{hidden}, {hidden}] tensor")
        if (bias.ndim != 1 or tuple(bias.shape) != (hidden,)
                or bias.dtype != torch.float32 or not bias.is_contiguous()
                or bias.device != weight.device):
            raise ValueError(f"relay.bias must be a contiguous FP32 [{hidden}] tensor matching relay.weight")
        # Plain tensors avoid duplicating nn.Parameter ownership already declared via weights.relay.
        self.weight = weight
        self.bias = bias

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        if (hidden_states.ndim != 2 or hidden_states.shape[1] != self.weight.shape[1]
                or hidden_states.device != self.weight.device):
            raise ValueError("relay input must be a 2D tensor matching relay.weight width and device")
        source = hidden_states.to(torch.float32)
        out = torch.empty(source.shape, dtype=torch.float32, device=source.device)
        _ieee_fp32_affine_out(source, self.weight, self.bias, out)
        return out.to(dtype)


class Projection(torch.nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, source):
        return self.operation(source)


def _is_exl3_weight(weight):
    return type(weight).__name__ in ("EXL3LinearWeight", "EXL3MultiLinearWeight")


def _is_exl3_multi_weight(weight):
    return type(weight).__name__ == "EXL3MultiLinearWeight"


class _TrellisProjection(torch.nn.Module):
    """Adapter from a dense PreparedTrellisLinear to a fixed or functional destination."""

    def __init__(self, operation, output, *, name=None):
        super().__init__()
        expected_out = getattr(operation, "logical_out_features", operation.out_features)
        if output.ndim != 2 or output.shape[1] != expected_out:
            raise ValueError(
                f"{name or 'trellis projection'}: output shape {tuple(output.shape)} does not cover "
                f"{expected_out} output channels"
            )
        self.operation = operation
        self.expected_out = expected_out
        self.output = output
        self.output_dtype = output.dtype
        self.name = name
        self.contiguous_output = output.is_contiguous()

    def functional(self, *, session=None):
        self.output = None
        return self

    def forward(self, source):
        if not source.is_contiguous():
            source = source.contiguous()
        if self.output is None:
            output = torch.empty(
                (source.shape[0], self.expected_out),
                dtype=self.output_dtype,
                device=source.device,
            )
            return self.operation(source, output=output)
        if self.contiguous_output:
            return self.operation(source, output=self.output)
        result = self.operation(source)
        self.output.copy_(result)
        return self.output


class _TrellisSplitProjection(torch.nn.Module):
    """Functional multi-A Trellis projection writing 2 or 3 contiguous output tensors."""

    def __init__(self, operation, *, name=None):
        super().__init__()
        if operation.post_mode != "split" or not operation.split_widths:
            raise ValueError(f"{name or 'trellis split'}: requires post_mode='split' PreparedTrellisLinear")
        self.operation = operation
        self.split_widths = operation.split_widths
        self.output_dtype = operation.output_dtype
        self.name = name

    def functional(self, *, session=None):
        return self

    def forward(self, source):
        if not source.is_contiguous():
            source = source.contiguous()
        outputs = tuple(
            torch.empty((source.shape[0], width), dtype=self.output_dtype, device=source.device)
            for width in self.split_widths
        )
        return self.operation(source, output=outputs)


class TrellisFusedMLP(torch.nn.Module):
    """Fused EXL3 multi-A gate+up -> SwiGLU+pre-Hadamard -> skip-input-Hadamard down_proj."""

    def __init__(
        self,
        gate_up_weight,
        down_weight,
        *,
        hidden: int,
        intermediate: int,
        row_buckets,
        trellis_cache,
        trellis_workspace,
        session,
        name: str,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden = hidden
        self.intermediate = intermediate
        self.compute_dtype = compute_dtype
        self.gate_up = _trellis_operation(
            None,
            name + ".gate_up",
            gate_up_weight,
            row_buckets,
            trellis_cache,
            workspace=trellis_workspace,
            session=session,
            post_mode="swiglu_pre",
            suh_down=down_weight.suh,
            input_dtype=torch.bfloat16,
            output_dtype=compute_dtype,
            params_dtype=compute_dtype,
        )
        self.down = _trellis_operation(
            None,
            name + ".down_proj",
            down_weight,
            row_buckets,
            trellis_cache,
            workspace=trellis_workspace,
            session=session,
            post_mode="flat",
            skip_input_hadamard=True,
            input_dtype=compute_dtype,
            output_dtype=torch.bfloat16,
            params_dtype=compute_dtype,
        )

    def forward(self, source):
        if not source.is_contiguous():
            source = source.contiguous()
        rot_down = torch.empty(
            (source.shape[0], self.intermediate),
            dtype=self.compute_dtype,
            device=source.device,
        )
        self.gate_up(source, output=rot_down)
        output = torch.empty(
            (source.shape[0], self.hidden),
            dtype=torch.bfloat16,
            device=source.device,
        )
        return self.down(rot_down, output=output)


def _trellis_compute_dtype(weights_or_config=None) -> torch.dtype:
    if isinstance(weights_or_config, torch.dtype):
        if weights_or_config in (torch.bfloat16, torch.float16):
            return weights_or_config
        raise ValueError(f"unsupported trellis compute dtype: {weights_or_config!r}")
    config = getattr(weights_or_config, "config", weights_or_config)
    raw = getattr(config, "trellis_compute_dtype", "bfloat16")
    if isinstance(raw, torch.dtype):
        return _trellis_compute_dtype(raw)
    text = str(raw).strip().lower() if raw is not None else "bfloat16"
    if text in ("fp16", "float16"):
        return torch.float16
    if text in ("bf16", "bfloat16", ""):
        return torch.bfloat16
    raise ValueError(f"unsupported trellis_compute_dtype={raw!r}; expected bfloat16 or float16")


def make_trellis_workspace(weights, row_buckets, *, device=None):
    exl3 = tuple(weight for weight in weights.projections.values() if _is_exl3_weight(weight))
    if not exl3:
        return None
    from hyperflare_recipes.components.trellis import TrellisWorkspace

    return TrellisWorkspace.from_weights(
        exl3, capacity=max(tuple(row_buckets)), row_buckets=tuple(row_buckets),
        device=device, params_dtype=_trellis_compute_dtype(weights),
    )


def _trellis_operation(
    weights,
    name,
    weight,
    row_buckets,
    cache,
    workspace=None,
    session=None,
    *,
    post_mode="flat",
    skip_input_hadamard=False,
    suh_down=None,
    input_dtype=torch.bfloat16,
    output_dtype=None,
    params_dtype=None,
):
    resolved_params_dtype = (
        _trellis_compute_dtype(weights)
        if params_dtype is None
        else _trellis_compute_dtype(params_dtype)
    )
    key = (
        id(weight),
        post_mode,
        bool(skip_input_hadamard),
        0 if suh_down is None else id(suh_down),
        input_dtype,
        output_dtype,
        resolved_params_dtype,
    )
    prepared = cache.get(key)
    if prepared is None:
        from hyperflare_recipes.components.trellis import PreparedTrellisLinear

        prepared = PreparedTrellisLinear(
            weight,
            row_buckets=row_buckets,
            params_dtype=resolved_params_dtype,
            input_dtype=input_dtype,
            output_dtype=output_dtype,
            workspace=workspace,
            session=session,
            name=name,
            post_mode=post_mode,
            skip_input_hadamard=skip_input_hadamard,
            suh_down=suh_down,
        )
        cache[key] = prepared
    return prepared


def _projection_operation(weights, name, source, output, *, row_buckets, trellis_cache,
                          session, workspace, staging=None, trellis_workspace=None):
    weight = weights.projections[name]
    if _is_exl3_weight(weight):
        operation = _trellis_operation(
            weights, name, weight, row_buckets, trellis_cache,
            workspace=trellis_workspace, session=session,
        )
        return _TrellisProjection(operation, output, name=name).functional(session=session)
    if isinstance(weight, TensorFP8Weight):
        return TensorFP8Projection(source, weight, output, session=session, name=name,
                                   staging=staging).functional(session=session)
    return prepare_projection(source, weight, output, activation_mode="auto", session=session,
                              workspace=workspace, name=name).functional(session=session)


def rotary_embeddings(positions, inverse_frequency, axes=None, position_axes=None):
    """Cosine and sine tables for token or per-axis rotary positions.

    One-dimensional ``positions`` hold one position per token, and every
    frequency pair rotates at it. Two-dimensional ``positions`` supply one column
    per declared axis, or one column that every axis reuses; ``axes`` names the
    axis of each frequency pair and ``position_axes`` counts the declared axes.
    """
    if positions.ndim == 1:
        frequency = positions.float()[:, None] * inverse_frequency[None, :]
    else:
        columns = positions.expand(-1, position_axes) if positions.shape[1] == 1 else positions
        frequency = columns[:, axes].float() * inverse_frequency[None, :]
    embedding = torch.cat((frequency, frequency), dim=-1)
    return embedding.cos().bfloat16(), embedding.sin().bfloat16()


def _uses_fused_swiglu(activation, down_weight, device):
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from transformers.activations import SiLUActivation
    from hyperflare_recipes.components import sm103_projection

    canonical_silu = (type(activation) is SiLUActivation
                      or type(activation) is torch.nn.SiLU and not activation.inplace)
    return canonical_silu and isinstance(down_weight, NVFP4LinearWeight) and not sm103_projection.is_sm103(device)


def _allocate_mlp_intermediate(weights, source):
    for index, layer in enumerate(weights.tree.layers):
        prefix = f"layers.{index}.mlp."
        gate_up = weights.projections.get(prefix + "gate_up")
        down = weights.projections.get(prefix + "down_proj")
        if _is_exl3_multi_weight(gate_up) and _is_exl3_weight(down):
            continue
        if (prefix + "gate_up" not in weights.projections
                or not _uses_fused_swiglu(layer.mlp.act_fn, down, source.device)):
            shape = (source.shape[0], weights.config.text["intermediate_size"])
            return torch.zeros(shape, dtype=torch.bfloat16, device=source.device)
    return None


class GroupedMLP(torch.nn.Module):
    """Concatenated gate/up projection with the canonical BF16 activation."""

    def __init__(self, canonical, source, gate_up_weight, down_weight, gate_up, intermediate, output,
                 *, session, name, workspace):
        super().__init__()
        self.activation = canonical.act_fn
        self.gate_up = prepare_projection(source, gate_up_weight, gate_up,
            activation_mode="auto", session=session, workspace=workspace, name=name + ".gate_up").functional(session=session)
        self.down_source_is_gate_up = _uses_fused_swiglu(self.activation, down_weight, source.device)
        if self.down_source_is_gate_up:
            self.down = QuantizedProjection(gate_up, down_weight, output,
                source_activation="swiglu_bf16", activation_mode="auto", session=session,
                workspace=workspace, name=name + ".down").functional(session=session)
        else:
            self.down = prepare_projection(intermediate, down_weight, output,
                activation_mode="auto", session=session, workspace=workspace, name=name + ".down").functional(session=session)

    def forward(self, source):
        projected = self.gate_up(source)
        if self.down_source_is_gate_up:
            return self.down(projected)
        gate, up = projected.chunk(2, dim=-1)
        return self.down(self.activation(gate) * up)


class RMSNorm(torch.nn.Module):
    def __init__(self, canonical, source, output, *, session, name, residual=None):
        super().__init__()
        self.operation = PreparedRMSNorm(source, canonical.weight, output, eps=canonical.eps,
            zero_centered=True, session=session, name=name, residual=residual).functional()

    def forward(self, source, residual=None):
        return self.operation(source, residual)


class ResidualNormalizedLayer(torch.nn.Module):
    """Compute attention and MLP branches with prepared residual normalization."""

    def __init__(self, layer, *, cache_only=False, post_attention_reduction=None,
                 next_input_reduction=None, mlp_output_reduction=None):
        super().__init__()
        self.layer = layer
        self.next_input_layernorm = None
        self.cache_only = bool(cache_only)
        self.post_attention_reduction = post_attention_reduction
        self.next_input_reduction = next_input_reduction
        self.mlp_output_reduction = mlp_output_reduction
        self.collective = post_attention_reduction is not None
        if self.collective and (post_attention_reduction is None):
            raise ValueError("collective residual layers require a post-attention reduction")

    def forward(self, hidden_states, normalized, position_embeddings, records=None, *, metadata, delta,
                slots=None, lengths=None, partitions=None):
        layer = self.layer
        if self.cache_only:
            layer.self_attn.write_cache(normalized, position_embeddings=position_embeddings,
                                        metadata=metadata, slots=slots, lengths=lengths)
            return hidden_states, None
        if layer.block_type == "linear_attention":
            attended = layer.linear_attn(normalized, records=records, metadata=delta, partitions=partitions)
        else:
            attended, _ = layer.self_attn(normalized, position_embeddings=position_embeddings,
                                          metadata=metadata, slots=slots, lengths=lengths)
        if self.collective:
            mlp_normalized = self.post_attention_reduction(attended, hidden_states)
            projected = layer.mlp(mlp_normalized)
            if self.next_input_reduction is not None:
                next_normalized = self.next_input_reduction(projected, hidden_states)
                return hidden_states, next_normalized
            if self.mlp_output_reduction is not None:
                self.mlp_output_reduction(projected, hidden_states)
            return hidden_states, None
        normalized = layer.post_attention_layernorm(attended, hidden_states)
        projected = layer.mlp(normalized)
        if self.next_input_layernorm is None:
            return attended + projected, None
        return projected, self.next_input_layernorm(projected, attended)


def module_copy(module):
    result = copy(module)
    result._modules = module._modules.copy()
    return result


class RecurrentAttention(torch.nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, hidden_states, records=None, *, metadata, partitions=None, **kwargs):
        return self.operation(hidden_states, records=records, metadata=metadata, partitions=partitions)


def _attention_query_dtype(source, metadata, mode, head_dim, *, nvfp4=False):
    if (not nvfp4 and mode == "prefill" and source.shape[0] >= 128 and head_dim == 256
            and metadata.page_table.shape[0] == 1
            and torch.cuda.get_device_capability(source.device) in ((12, 0), (12, 1))):
        return torch.float8_e4m3fn
    return torch.bfloat16


class FullAttention(torch.nn.Module):
    def __init__(self, module, weights, source, metadata, pool, layer, *, mode, session, workspace, name, buffers,
                 projection_staging=None, cache_only=False, row_buckets=None, trellis_cache=None,
                 trellis_workspace=None):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

        self.canonical = module
        self.cache_only = bool(cache_only)
        self.row_buckets = (source.shape[0],) if row_buckets is None else tuple(row_buckets)
        self.trellis_cache = {} if trellis_cache is None else trellis_cache
        self.trellis_workspace = trellis_workspace
        config = weights.config
        self.heads, self.kv_heads = config.text["num_attention_heads"], config.text["num_key_value_heads"]
        self.dim = config.text["head_dim"]
        kv_cache_dtype = getattr(pool, "kv_cache_dtype", "fp8_e4m3")
        self.nvfp4_kv = kv_cache_dtype in ("nvfp4_4o6kv", "nvfp4")
        self.nvfp4 = self.nvfp4_kv
        q_norm, k_norm = module.q_norm, module.k_norm
        if (not isinstance(q_norm, (Qwen3_5RMSNorm, torch.nn.RMSNorm))
                or type(q_norm) is not type(k_norm)
                or type(q_norm.eps) not in (int, float)
                or not (q_norm.eps >= 0)
                or q_norm.eps != k_norm.eps
                or q_norm.weight.shape != (self.dim,)
                or k_norm.weight.shape != (self.dim,)
                or not q_norm.weight.is_contiguous()
                or not k_norm.weight.is_contiguous()):
            raise ValueError(
                "FullAttention fused Q/K RMSNorm requires matching Qwen3_5RMSNorm or "
                "torch.nn.RMSNorm modules with contiguous head_dim weights and nonnegative eps"
            )
        self._qk_norm_zero_centered = isinstance(q_norm, Qwen3_5RMSNorm)
        if self.nvfp4_kv and not self._qk_norm_zero_centered:
            raise ValueError("NVFP4 4o6kv QK head normalization requires zero-centered Qwen3_5RMSNorm")
        tokens, device = source.shape[0], source.device
        self.tokens = tokens

        def empty(field, width, dtype=torch.bfloat16):
            if field not in buffers:
                buffers[field] = torch.zeros((tokens, width), dtype=dtype, device=device)
            return buffers[field][:tokens]

        prefix = f"layers.{layer}.self_attn."
        packed = prefix + "qgkv_proj" in weights.projections
        exl3_qkv = prefix + "qkv_proj" in weights.projections and _is_exl3_multi_weight(
            weights.projections[prefix + "qkv_proj"]
        )
        exl3_kv = (
            not exl3_qkv
            and prefix + "kv_proj" in weights.projections
            and _is_exl3_multi_weight(weights.projections[prefix + "kv_proj"])
        )
        self.packed = packed
        self.exl3_qkv = exl3_qkv
        self.exl3_kv = exl3_kv
        if packed:
            q_width, kv_width = self.heads * self.dim, self.kv_heads * self.dim
            qgkv = empty("qgkv", 2 * q_width + 2 * kv_width)
            query, gate, key, value = qgkv.split((q_width, q_width, kv_width, kv_width), dim=-1)
            query, gate = (part.view(tokens, self.heads, self.dim) for part in (query, gate))
            inputs = (("qgkv_proj", source, qgkv),)
        elif exl3_qkv:
            if not self.cache_only:
                qg = empty("qg", 2 * self.heads * self.dim)
                query, gate = qg.view(tokens, self.heads, 2 * self.dim).chunk(2, dim=-1)
                inputs = (("qkv_proj", source, None),)
            else:
                inputs = (("kv_proj", source, None),)
        else:
            if not self.cache_only:
                qg = empty("qg", 2 * self.heads * self.dim)
                query, gate = qg.view(tokens, self.heads, 2 * self.dim).chunk(2, dim=-1)
            if exl3_kv:
                inputs = (("kv_proj", source, None),)
            elif prefix + "kv_proj" in weights.projections:
                kv = empty("kv", 2 * self.kv_heads * self.dim)
                key, value = kv.chunk(2, dim=-1)
                inputs = (("kv_proj", source, kv),)
            else:
                key, value = (empty(field, self.kv_heads * self.dim) for field in ("k", "v"))
                inputs = (("k_proj", source, key), ("v_proj", source, value))
            if not self.cache_only:
                inputs = (("q_proj", source, qg), *inputs)
        query_dtype = (torch.bfloat16 if self.nvfp4_kv
                       else _attention_query_dtype(source, metadata, mode, self.dim))
        self.query_dtype = query_dtype

        def projection(field, inputs, output):
            proj_name = prefix + field
            if field == "qkv_proj" and exl3_qkv:
                weight = weights.projections[proj_name]
                op = _trellis_operation(
                    weights, proj_name, weight, self.row_buckets, self.trellis_cache,
                    workspace=self.trellis_workspace, session=session, post_mode="split",
                )
                return _TrellisSplitProjection(op, name=proj_name).functional(session=session)
            if field == "kv_proj" and (exl3_qkv or exl3_kv):
                weight = (
                    weights.projections[proj_name]
                    if proj_name in weights.projections
                    else weights.projections[prefix + "qkv_proj"].slice_siblings(1, 3)
                )
                op = _trellis_operation(
                    weights, proj_name, weight, self.row_buckets, self.trellis_cache,
                    workspace=self.trellis_workspace, session=session, post_mode="split",
                )
                return _TrellisSplitProjection(op, name=proj_name).functional(session=session)
            return _projection_operation(
                weights, proj_name, inputs, output, row_buckets=self.row_buckets,
                trellis_cache=self.trellis_cache, session=session, workspace=workspace,
                staging=projection_staging, trellis_workspace=self.trellis_workspace,
            )

        if self.nvfp4_kv:
            key_cache, k_scales, value_cache, v_scales = pool.attention(layer, config)
            if (key_cache.ndim != 4 or value_cache.shape != key_cache.shape
                    or value_cache.stride() != key_cache.stride()
                    or value_cache.dtype != key_cache.dtype
                    or key_cache.shape[1] != PAGE_TOKENS
                    or key_cache.shape[2:] != (self.kv_heads, self.dim // 2)
                    or key_cache.stride(3) != 1
                    or key_cache.dtype not in (torch.uint8,)
                    or k_scales.ndim != 4 or v_scales.shape != k_scales.shape
                    or k_scales.shape[1] != PAGE_TOKENS
                    or k_scales.shape[2:] != (self.kv_heads, self.dim // 16)
                    or k_scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
                    or v_scales.dtype != k_scales.dtype):
                raise ValueError(
                    "FullAttention requires matching 4D [pages, PAGE_TOKENS, kv_heads, head_dim//2] NVFP4 4o6kv KV caches"
                )
            self.key_scales, self.value_scales = k_scales, v_scales
        else:
            key_cache, value_cache = pool.attention(layer, config)
            if (key_cache.ndim != 4 or value_cache.shape != key_cache.shape
                    or value_cache.stride() != key_cache.stride()
                    or value_cache.dtype != key_cache.dtype
                    or key_cache.shape[1] != PAGE_TOKENS
                    or key_cache.shape[2:] != (self.kv_heads, self.dim)
                    or key_cache.stride(3) != 1
                    or key_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)):
                raise ValueError("FullAttention requires matching 4D [pages, PAGE_TOKENS, kv_heads, head_dim] FP8/BF16 KV caches")
            self.key_scales = self.value_scales = None
        self.key_cache, self.value_cache = key_cache, value_cache

        self.kv_writer = None
        if self.nvfp4_kv:
            from hyperflare_recipes.components.paged_attention import PreparedPagedKVWriter

            placeholder_key = torch.zeros((1, self.kv_heads, self.dim), dtype=torch.bfloat16, device=device)
            placeholder_value = torch.zeros_like(placeholder_key)
            placeholder_slots = torch.full((1,), -1, dtype=torch.int64, device=device)
            self._kv_placeholders = (placeholder_key, placeholder_value, placeholder_slots)
            self.kv_writer = PreparedPagedKVWriter(
                placeholder_key, placeholder_value, key_cache, value_cache, placeholder_slots,
                k_scales=k_scales, v_scales=v_scales, session=session, name=name + ".kv_write",
                nvfp4_kv_format="nvfp4_4o6kv", caller_owned_placeholders=True,
            ).functional()
            if session is not None:
                register_finalizer(session, lambda: setattr(self, "_kv_placeholders", None))

        if self.cache_only:
            self.input_projections = tuple(field for field, _, _ in inputs)
            self.projections = {
                field: projection(field, proj_in, proj_out)
                for field, proj_in, proj_out in inputs
            }
            self.lengths = None
            self.attention = None
            self.output_gate = None
            return

        q = empty("q", self.heads * self.dim, query_dtype).view(tokens, self.heads, self.dim)
        attended, output = empty("attended", self.heads * self.dim), empty("output", config.hidden)
        operands = (*inputs, ("o_proj", attended, output))
        self.input_projections = tuple(field for field, _, _ in operands[:-1])
        self.projections = {
            field: projection(field, proj_in, proj_out)
            for field, proj_in, proj_out in operands
        }
        self.lengths = torch.zeros_like(metadata.lengths)
        self.output_gate = None
        if self.nvfp4_kv:
            self.attention = PreparedPagedAttention(q, key_cache, value_cache, metadata.page_table,
                self.lengths, metadata.query_start_loc, attended.view(tokens, self.heads, self.dim),
                k_scales=k_scales, v_scales=v_scales,
                tuning_page_count=int(pool.memory_capacity[1].item()),
                mode=mode, width=metadata.max_query_tokens if mode == "verify" else 1,
                nvfp4_kv_format="nvfp4_4o6kv",
                session=session, workspace=workspace, name=name + ".attention", caller_owned_placeholders=True)
        else:
            self.attention = PreparedPagedAttention(q, key_cache, value_cache, metadata.page_table,
                self.lengths, metadata.query_start_loc, attended.view(tokens, self.heads, self.dim),
                output_gate=gate if mode == "prefill" else None,
                tuning_page_count=int(pool.memory_capacity[1].item()),
                mode=mode, width=metadata.max_query_tokens if mode == "verify" else 1,
                session=session, workspace=workspace, name=name + ".attention", caller_owned_placeholders=True)
            if query_dtype == torch.float8_e4m3fn and self.attention.tma is None:
                raise ValueError("FP8 Qwen prefill queries require the prepared TMA attention path")
        self.attention = self.attention.functional(session=session, cache_seqlens=None,
                                                    page_table=None, cu_seqlens_q=None)
        self.lengths = None
        if self.nvfp4_kv:
            if gate is not None:
                values = (attended.view(tokens, self.heads * self.dim, 1) if packed
                          else attended.view(tokens * self.heads, self.dim, 1))
                gates = (gate.view(tokens, self.heads * self.dim) if packed
                         else gate.view(tokens * self.heads, self.dim))
                self.output_gate = PreparedHeadGate(values, gates, session=session,
                    name=name + ".output_gate").functional(session=session)
        elif mode != "prefill":
            values = (attended.view(tokens, self.heads * self.dim, 1) if packed
                      else attended.view(tokens * self.heads, self.dim, 1))
            gates = (gate.view(tokens, self.heads * self.dim) if packed
                     else gate.view(tokens * self.heads, self.dim))
            self.output_gate = PreparedHeadGate(values, gates, session=session, name=name + ".output_gate").functional(session=session)

    def write_cache(self, hidden_states, position_embeddings, metadata, *, slots=None, lengths=None):
        projected = {field: self.projections[field](hidden_states) for field in self.input_projections}
        tokens, heads, kv_heads, dim = self.tokens, self.heads, self.kv_heads, self.dim
        if self.packed:
            query, gate, key, value = projected["qgkv_proj"].split(
                (heads * dim, heads * dim, kv_heads * dim, kv_heads * dim), dim=-1)
            if not self.cache_only:
                query, gate = (part.view(tokens, heads, dim) for part in (query, gate))
        elif self.exl3_qkv:
            if self.cache_only:
                key, value = projected["kv_proj"]
            else:
                qg, key, value = projected["qkv_proj"]
                query, gate = qg.view(tokens, heads, 2 * dim).chunk(2, dim=-1)
        else:
            if not self.cache_only:
                query, gate = projected["q_proj"].view(tokens, heads, 2 * dim).chunk(2, dim=-1)
            if self.exl3_kv:
                key, value = projected["kv_proj"]
            elif "kv_proj" in projected:
                key, value = projected["kv_proj"].chunk(2, dim=-1)
            else:
                key, value = projected["k_proj"], projected["v_proj"]
        m = metadata
        if slots is None:
            page = m.token_page_table.gather(1, (m.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
            slots = torch.where(m.positions >= 0, page.long() * PAGE_TOKENS + m.positions % PAGE_TOKENS, -1)
        cosine, sine = position_embeddings
        if self.nvfp4_kv:
            key_bf16 = key.view(tokens, kv_heads, dim)
            if not key_bf16.is_contiguous():
                key_bf16 = key_bf16.contiguous()
            value_bf16 = value.view(tokens, kv_heads, dim)
            if not value_bf16.is_contiguous():
                value_bf16 = value_bf16.contiguous()
            nvfp4_key = torch.empty((tokens, kv_heads, dim), dtype=torch.bfloat16, device=hidden_states.device)
            if self.cache_only:
                head_norm_rope(key_bf16, self.canonical.k_norm.weight, cosine, sine,
                               nvfp4_key, eps=self.canonical.k_norm.eps)
                self.kv_writer(nvfp4_key, value_bf16, slots)
                return None, None, None
            nvfp4_query = torch.empty((tokens, heads, dim), dtype=torch.bfloat16, device=hidden_states.device)
            head_norm_rope(query, self.canonical.q_norm.weight, cosine, sine,
                           nvfp4_query, eps=self.canonical.q_norm.eps)
            head_norm_rope(key_bf16, self.canonical.k_norm.weight, cosine, sine,
                           nvfp4_key, eps=self.canonical.k_norm.eps)
            self.kv_writer(nvfp4_key, value_bf16, slots)
            if lengths is None:
                lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).to(m.lengths.dtype)
            return nvfp4_query, gate, lengths
        if self.cache_only:
            qk_head_norm_rope_kv_write(
                None,
                key.view(tokens, kv_heads, dim),
                value.view(tokens, kv_heads, dim),
                None,
                self.canonical.k_norm.weight,
                cosine,
                sine,
                slots,
                None,
                self.key_cache,
                self.value_cache,
                eps=self.canonical.k_norm.eps,
                zero_centered=self._qk_norm_zero_centered,
            )
            return None, None, None
        q = torch.empty((tokens, heads, dim), dtype=self.query_dtype, device=hidden_states.device)
        qk_head_norm_rope_kv_write(
            query,
            key.view(tokens, kv_heads, dim),
            value.view(tokens, kv_heads, dim),
            self.canonical.q_norm.weight,
            self.canonical.k_norm.weight,
            cosine,
            sine,
            slots,
            q,
            self.key_cache,
            self.value_cache,
            eps=self.canonical.q_norm.eps,
            zero_centered=self._qk_norm_zero_centered,
        )
        if lengths is None:
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).to(m.lengths.dtype)
        return q, gate, lengths

    def forward(self, hidden_states, position_embeddings, *, metadata, slots=None, lengths=None, **kwargs):
        if self.cache_only:
            self.write_cache(hidden_states, position_embeddings, metadata, slots=slots, lengths=lengths)
            return None, None
        query, gate, lengths = self.write_cache(hidden_states, position_embeddings, metadata,
                                                slots=slots, lengths=lengths)
        if self.nvfp4_kv:
            attended = self.attention(query, page_table=metadata.page_table,
                                      cu_seqlens_q=metadata.query_start_loc, cache_seqlens=lengths)
            if self.output_gate is not None:
                if self.packed:
                    values = attended.view(self.tokens, self.heads * self.dim, 1)
                    gates = gate.view(self.tokens, self.heads * self.dim)
                else:
                    values = attended.view(self.tokens * self.heads, self.dim, 1)
                    gates = gate.view(self.tokens * self.heads, self.dim)
                self.output_gate(values, gates)
            return self.projections["o_proj"](attended.flatten(1)), None
        attended = self.attention(query, output_gate=gate if self.attention.gated else None,
                                  page_table=metadata.page_table, cu_seqlens_q=metadata.query_start_loc,
                                  cache_seqlens=lengths)
        if not self.attention.gated:
            if self.output_gate is None:
                attended.mul_(gate.reshape_as(attended).sigmoid())
            else:
                values = (attended.view(self.tokens, self.heads * self.dim, 1) if self.packed
                          else attended.view(self.tokens * self.heads, self.dim, 1))
                gates = (gate.view(self.tokens, self.heads * self.dim) if self.packed
                         else gate.view(self.tokens * self.heads, self.dim))
                self.output_gate(values, gates)
        return self.projections["o_proj"](attended.flatten(1)), None


class PreparedDecoder:
    """Decode dense Qwen layers with optional explicit hidden-state capture.

    ``capture_layers`` and ``return_all_final_hidden`` are opt-in diagnostic
    paths that do not require a draft model. Their defaults leave every layer,
    projection, and return value unchanged.
    """

    capture_layers = ()
    return_all_final_hidden = False

    def __init__(self, weights, scratch, metadata, pool, *, mode, vocabulary_runtime,
                 coordinator, session, name, workspace, scoring=None, records=None,
                 vision_state=None, sample=True, partitions=None, runtime=None,
                 all_reduce_runtime=None, row_buckets=None, trellis_cache=None,
                 trellis_workspace=None, capture_layers=(), return_all_final_hidden=False):
        if type(return_all_final_hidden) is not bool:
            raise TypeError("return_all_final_hidden must be a boolean")
        if not sample and (
            scoring is not None
            or mode not in ("prefill", "decode")
            or (mode == "decode" and not return_all_final_hidden)
        ):
            raise ValueError(
                "non-sampling decoders require unscored prefill mode or "
                "decode mode with return_all_final_hidden"
            )
        if mode == "extend" and partitions is None:
            raise ValueError("dense extend decoder requires role partitions for recurrent layers")
        if runtime is None:
            runtime = all_reduce_runtime
        if not isinstance(capture_layers, tuple):
            raise TypeError("capture_layers must be a tuple of layer indices")
        num_layers = len(weights.tree.layers)
        previous = -1
        for layer_index in capture_layers:
            if type(layer_index) is not int:
                raise TypeError("capture_layers must contain integer layer indices")
            if not 0 <= layer_index < num_layers:
                raise ValueError(
                    f"capture_layers index {layer_index} lies outside [0, {num_layers})"
                )
            if layer_index <= previous:
                raise ValueError("capture_layers must be strictly increasing and unique")
            previous = layer_index
        if capture_layers and weights.draft is not None:
            raise ValueError(
                "capture_layers selects layers independently of DFlash2 draft capture"
            )
        self.mode = mode
        self.sample = bool(sample)
        self.capture_layers = capture_layers
        self.return_all_final_hidden = return_all_final_hidden
        self.runtime = runtime
        self.all_reduce_runtime = runtime
        self.vocabulary_runtime = vocabulary_runtime
        self.weights, self.scratch, self.metadata, self.pool = weights, scratch, metadata, pool
        self.vision_state = vision_state if mode in ("prefill", "extend") else None
        self.row_buckets = ((scratch.activations.shape[0],) if row_buckets is None
                            else tuple(sorted(set(row_buckets))))
        self.trellis_cache = {} if trellis_cache is None else trellis_cache
        self.collective = runtime is not None
        if self.collective:
            world_size = weights.shard.world_size
            if world_size < 2:
                raise ValueError("fused all-reduce decoder requires tensor-parallel world_size > 1")
            if getattr(runtime, "world_size", world_size) != world_size:
                raise ValueError("all-reduce runtime world_size must match the weight shard world_size")
        self.embedding = PreparedEmbedding(weights.tree.embed_tokens.weight, metadata.token_ids,
            scratch.activations, num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding").functional(session=session, dynamic_inputs=True)
        self.delta = DeltaMetadata.allocate(metadata.starts.numel(), scratch.activations.device,
            verification_columns=metadata.max_query_tokens if mode == "verify" else 1)
        config, source = weights.config, scratch.activations
        if trellis_workspace is None:
            trellis_workspace = make_trellis_workspace(weights, self.row_buckets, device=source.device)
        elif trellis_workspace.device != source.device:
            raise ValueError("Trellis workspace device differs from the decoder device")
        self.trellis_workspace = trellis_workspace
        def zeros(shape, dtype=None):
            dtype = source.dtype if dtype is None else dtype
            return torch.zeros(shape, dtype=dtype, device=source.device)
        nvfp4_kv = getattr(pool, "kv_cache_dtype", "fp8_e4m3") in ("nvfp4_4o6kv", "nvfp4")
        query_dtype = _attention_query_dtype(source, metadata, mode, config.text["head_dim"], nvfp4=nvfp4_kv)
        attention_buffers = {field: zeros((source.shape[0], width), query_dtype if field == "q" else None)
                             for field, width in (
            ("q", config.text["num_attention_heads"] * config.text["head_dim"]),
            ("attended", config.text["num_attention_heads"] * config.text["head_dim"]),
            ("output", config.hidden))}
        attention_prefixes = tuple(f"layers.{i}.self_attn." for i, kind in enumerate(config.layers)
                                   if kind == "full_attention")
        packed = tuple(prefix + "qgkv_proj" in weights.projections for prefix in attention_prefixes)
        q_width = config.text["num_attention_heads"] * config.text["head_dim"]
        kv_width = config.text["num_key_value_heads"] * config.text["head_dim"]
        if any(packed):
            attention_buffers["qgkv"] = zeros((source.shape[0], 2 * q_width + 2 * kv_width))
        if not all(packed):
            attention_buffers["qg"] = zeros((source.shape[0], 2 * q_width))
        separate = tuple(
            prefix
            for prefix, is_packed in zip(attention_prefixes, packed, strict=True)
            if not is_packed and prefix + "qkv_proj" not in weights.projections
        )
        if any(
            prefix + "kv_proj" in weights.projections
            and not _is_exl3_multi_weight(weights.projections[prefix + "kv_proj"])
            for prefix in separate
        ):
            attention_buffers["kv"] = zeros((source.shape[0], 2 * kv_width))
        if any(prefix + "kv_proj" not in weights.projections for prefix in separate):
            for field in ("k", "v"):
                attention_buffers[field] = zeros((source.shape[0], kv_width))
        intermediate = config.text["intermediate_size"]
        def mlp_candidate(width):
            return torch.empty((source.shape[0], width), dtype=torch.bfloat16, device=source.device)
        mlp_buffers = {"down_proj": mlp_candidate(config.hidden)}
        exl3_fused_mlp = tuple(
            f"layers.{i}.mlp.gate_up" in weights.projections
            and _is_exl3_multi_weight(weights.projections[f"layers.{i}.mlp.gate_up"])
            and _is_exl3_weight(weights.projections.get(f"layers.{i}.mlp.down_proj"))
            for i in range(len(weights.tree.layers))
        )
        grouped = tuple(
            f"layers.{i}.mlp.gate_up" in weights.projections and not exl3_fused_mlp[i]
            for i in range(len(weights.tree.layers))
        )
        if any(grouped):
            mlp_buffers["gate_up"] = mlp_candidate(2 * intermediate)
        if any(not (g or f) for g, f in zip(grouped, exl3_fused_mlp, strict=True)):
            for field in ("gate_proj", "up_proj"):
                mlp_buffers[field] = mlp_candidate(intermediate)
        mlp_input = _allocate_mlp_intermediate(weights, source)
        normalized = mlp_candidate(config.hidden)
        taps = () if weights.draft is None else tuple(config.draft.target_layers)
        last_index = len(weights.tree.layers) - 1
        relay_after_layer = getattr(config, "relay_after_layer", None)
        relay_weights = getattr(weights, "relay", None)
        if (relay_after_layer is None) != (relay_weights is None):
            raise ValueError("relay_after_layer and weights.relay must both be set or both be None")
        if relay_after_layer is not None:
            if type(relay_after_layer) is not int or not 0 <= relay_after_layer <= last_index:
                raise ValueError("relay_after_layer must be an integer layer index")
            if relay_weights.weight.device != source.device:
                raise ValueError("relay weights must reside on the decoder device")
            self.relay = RelayAffine(relay_weights.weight, relay_weights.bias, hidden=config.hidden)
        else:
            self.relay = None
        self.relay_after_layer = relay_after_layer
        # A non-terminal chunk never samples or saves last_hidden. When the final layer
        # is a full-attention layer outside the DFlash2 tap set, only its KV cache update
        # persists; its attention read, o_proj, post-attention norm, and MLP are unused.
        cache_only_last = (
            not self.sample
            and not return_all_final_hidden
            and last_index >= 0
            and weights.tree.layers[last_index].block_type == "full_attention"
            and last_index not in taps
            and last_index not in capture_layers
            and last_index != relay_after_layer
        )
        self.layers = []
        previous_attended = None
        original_layers = weights.tree.layers
        for index, original in enumerate(weights.tree.layers):
            layer = module_copy(original)
            prefix = f"layers.{index}."
            is_cache_only = cache_only_last and index == last_index
            starts_residual = index == 0 or (relay_after_layer is not None and index == relay_after_layer + 1)
            if self.collective:
                if starts_residual:
                    layer.input_layernorm = RMSNorm(original.input_layernorm, source, normalized,
                        session=session, name=name + "." + prefix + "input_layernorm", residual=None)
                else:
                    layer.input_layernorm = None
            else:
                layer.input_layernorm = RMSNorm(original.input_layernorm,
                    source if starts_residual else mlp_buffers["down_proj"], normalized,
                    session=session, name=name + "." + prefix + "input_layernorm",
                    residual=None if starts_residual else previous_attended)
            if original.block_type == "linear_attention":
                inputs = (("in_proj_qkvzba",) if prefix + "linear_attn.in_proj_qkvzba" in weights.projections
                          else ("in_proj_qkvz", "in_proj_ba") if prefix + "linear_attn.in_proj_qkvz" in weights.projections
                          else ("in_proj_qkv", "in_proj_z", "in_proj_ba"))
                projections = {field: weights.projections[prefix + "linear_attn." + field]
                               for field in (*inputs, "out_proj")}
                gdn_mode = "decode" if mode == "verify" else ("prefill" if mode == "extend" else mode)
                exl3_gdn = any(_is_exl3_weight(weight) for weight in projections.values())
                contiguous_qkv_input = exl3_gdn and "in_proj_qkv" in inputs
                if exl3_gdn:
                    gdn = PreparedGDN(original.linear_attn, projections, source,
                        scratch.gdn, pool.recurrent(index), self.delta,
                        mode=gdn_mode, session=session,
                        records=records[index] if mode == "verify" else None,
                        partitions=partitions,
                        name=name + "." + prefix + "gdn", workspace=workspace, projection_workspace=workspace,
                        projection_staging=scratch.quantized, gdn_buffers=None, prepare_projections=False,
                        contiguous_qkv_input=contiguous_qkv_input)
                    # Functional GDN consumes the projection results directly. A
                    # contiguous QKV input buffer keeps the separate EXL3 QKV
                    # projection aligned with short_conv preparation without
                    # aliasing its output buffer.
                    qkv_target = (scratch.gdn.qkv_input if contiguous_qkv_input
                                  else scratch.gdn.convolved_qkv)
                    if contiguous_qkv_input and scratch.gdn.qkv_input.numel() == 0:
                        raise ValueError(
                            f"{name}.{prefix}gdn: EXL3 QKV projection requires a contiguous "
                            "qkv_input scratch buffer"
                        )
                    targets = {"in_proj_qkv": qkv_target,
                               "in_proj_z": scratch.gdn.gated,
                               "in_proj_ba": scratch.gdn.projected_ba,
                               "in_proj_qkvz": scratch.gdn.projected_qkvz,
                               "in_proj_qkvzba": scratch.gdn.projected_qkvz,
                               "out_proj": scratch.gdn.output}
                    bound = {}
                    for field in (*inputs, "out_proj"):
                        projection_name = prefix + "linear_attn." + field
                        weight = projections[field]
                        target = targets[field]
                        if _is_exl3_weight(weight):
                            operation = _trellis_operation(weights, projection_name, weight,
                                                           self.row_buckets, self.trellis_cache,
                                                           workspace=self.trellis_workspace,
                                                           session=session)
                            bound[field] = _TrellisProjection(operation, target, name=projection_name)
                        else:
                            bound[field] = prepare_projection(source, weight, target, activation_mode="auto",
                                session=session, workspace=workspace,
                                name=name + "." + projection_name)
                    gdn.projections = bound
                    gdn = gdn.functional(session=session, dynamic_metadata=True)
                else:
                    gdn = PreparedGDN(original.linear_attn, projections, source,
                        scratch.gdn, pool.recurrent(index), self.delta,
                        mode=gdn_mode, session=session,
                        records=records[index] if mode == "verify" else None,
                        partitions=partitions,
                        name=name + "." + prefix + "gdn", workspace=workspace, projection_workspace=workspace,
                        projection_staging=scratch.quantized,
                        gdn_buffers=None).functional(session=session, dynamic_metadata=True)
                layer.linear_attn = RecurrentAttention(gdn)
            else:
                layer.self_attn = FullAttention(original.self_attn, weights, source, metadata, pool, index,
                    mode=mode, session=session, workspace=workspace, name=name + "." + prefix + "attention",
                    buffers=attention_buffers, projection_staging=scratch.quantized,
                    cache_only=is_cache_only, row_buckets=self.row_buckets, trellis_cache=self.trellis_cache,
                    trellis_workspace=self.trellis_workspace)
            if is_cache_only:
                self.layers.append(ResidualNormalizedLayer(layer, cache_only=True))
                continue
            attended = (scratch.gdn.output if original.block_type == "linear_attention"
                        else attention_buffers["output"])
            post_reduction = None
            next_reduction = None
            mlp_reduction = None
            if self.collective:
                layer.post_attention_layernorm = None
                post_reduction = PreparedAllReduceRMSNorm(
                    attended, source, original.post_attention_layernorm.weight, normalized,
                    eps=original.post_attention_layernorm.eps, runtime=self.runtime, session=session,
                    coordinator=coordinator, name=name + "." + prefix + "post_attention_reduce_norm",
                    zero_centered=True, reduction_dtype=torch.bfloat16,
                ).functional(session=session)
                if index != last_index:
                    if index == relay_after_layer:
                        mlp_reduction = PreparedAllReduceAdd(
                            mlp_buffers["down_proj"], source, runtime=self.runtime,
                            session=session, coordinator=coordinator,
                            name=name + "." + prefix + "mlp_reduce_add",
                            reduction_dtype=torch.bfloat16,
                        ).functional(session=session)
                    else:
                        next_norm = original_layers[index + 1].input_layernorm
                        next_reduction = PreparedAllReduceRMSNorm(
                            mlp_buffers["down_proj"], source, next_norm.weight, normalized,
                            eps=next_norm.eps, runtime=self.runtime, session=session,
                            coordinator=coordinator,
                            name=name + "." + prefix + "mlp_reduce_norm",
                            zero_centered=True, reduction_dtype=torch.bfloat16,
                        ).functional(session=session)
                else:
                    mlp_reduction = PreparedAllReduceAdd(
                        mlp_buffers["down_proj"], source, runtime=self.runtime,
                        session=session, coordinator=coordinator,
                        name=name + "." + prefix + "mlp_reduce_add",
                        reduction_dtype=torch.bfloat16,
                    ).functional(session=session)
            else:
                layer.post_attention_layernorm = RMSNorm(original.post_attention_layernorm,
                    attended, normalized, session=session,
                    name=name + "." + prefix + "post_attention_layernorm",
                    residual=source)
            if exl3_fused_mlp[index]:
                layer.mlp = TrellisFusedMLP(
                    weights.projections[prefix + "mlp.gate_up"],
                    weights.projections[prefix + "mlp.down_proj"],
                    hidden=config.hidden,
                    intermediate=intermediate,
                    row_buckets=self.row_buckets,
                    trellis_cache=self.trellis_cache,
                    trellis_workspace=self.trellis_workspace,
                    session=session,
                    name=prefix + "mlp",
                    compute_dtype=_trellis_compute_dtype(weights),
                )
            elif grouped[index]:
                layer.mlp = GroupedMLP(original.mlp, source,
                    weights.projections[prefix + "mlp.gate_up"], weights.projections[prefix + "mlp.down_proj"],
                    mlp_buffers["gate_up"], mlp_input, mlp_buffers["down_proj"], session=session,
                    name=name + "." + prefix + "mlp", workspace=workspace)
            else:
                layer.mlp = module_copy(original.mlp)
                for field in ("gate_proj", "up_proj", "down_proj"):
                    projection_name = prefix + "mlp." + field
                    inputs = source if field != "down_proj" else mlp_input
                    output = mlp_buffers[field]
                    operation = _projection_operation(
                        weights, projection_name, inputs, output,
                        row_buckets=self.row_buckets, trellis_cache=self.trellis_cache,
                        session=session, workspace=workspace,
                        trellis_workspace=self.trellis_workspace,
                    )
                    setattr(layer.mlp, field, Projection(operation))
            if self.collective:
                self.layers.append(ResidualNormalizedLayer(layer,
                    post_attention_reduction=post_reduction,
                    next_input_reduction=next_reduction,
                    mlp_output_reduction=mlp_reduction))
            else:
                self.layers.append(ResidualNormalizedLayer(layer))
            previous_attended = attended
        if not self.collective:
            for index, (left, right) in enumerate(zip(self.layers, self.layers[1:])):
                if index != relay_after_layer:
                    left.next_input_layernorm = right.layer.input_layernorm
        rotary = config.text["rope_parameters"]
        dim = int(config.text["head_dim"] * rotary["partial_rotary_factor"])
        from ignition.preparation.persistent import persistent_copy, persistent_empty

        self.inverse_frequency = persistent_copy(1.0 / (rotary["rope_theta"] ** (
            torch.arange(0, dim, 2, device=source.device, dtype=torch.float32) / dim)))
        # Per-axis positions exist only for a pool that declares a rotary offset region;
        # a text-only preparation rotates at token positions and holds no axis table.
        self.rope_axes = self.position_axes = None
        if rotary_offset_region(pool) is not None:
            self.rope_axes = persistent_copy(rotary_axes(rotary, dim // 2).to(source.device))
            self.position_axes = len(rotary_sections(rotary))
        self.scoring = None if scoring is None else scoring.prepare(scratch.activations, weights.head,
            vocabulary=weights.config.text["vocab_size"],
            valid_vocabulary=getattr(weights.config, "valid_vocabulary", None),
            session=session, coordinator=coordinator,
            name=name + ".prompt")
        local_logits = getattr(scratch, "local_logits", None)
        if local_logits is None:
            local_logits = scratch.logits
        self.head = (
            PreparedVocabularyProjection(scratch.hidden, weights.head, local_logits, scratch.logits,
                runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head",
                activation_mode="auto", workspace=workspace).functional(session=session)
            if self.sample else None
        )
        if weights.draft is not None:
            self.context_capture = PreparedContextCapture(metadata,
                config.hidden * len(config.draft.target_layers), config.draft.attention.window,
                compact_prefill=mode == "prefill").functional()
        elif capture_layers:
            self.context_capture = PreparedContextCapture(metadata,
                config.hidden * len(capture_layers), metadata.positions.numel(),
                compact_prefill=False).functional()
        else:
            self.context_capture = None
        self.auxiliary = (
            torch.empty(self.context_capture.shape, dtype=torch.bfloat16, device=source.device)
            if (self.context_capture is not None and weights.draft is not None)
            else None
        )
        self.replay = None
        self.record_layers = ()
        if mode == "verify":
            self.record_layers = records.layers
            self.record_rows, self.record_width = records.delta.shape[1], records.delta.shape[3]
            counts = torch.zeros(metadata.starts.numel(), dtype=torch.int32, device=source.device)
            states = {i: pool.region(f"layer{i}.recurrent") for i in records.layers}
            self.replay = PreparedGDNCommit(pool.backing, states, records, self.delta, counts,
                key_heads=config.text["linear_num_key_heads"],
                value_heads=config.text["linear_num_value_heads"]).functional(session=session, dynamic_metadata=True)
            regions = [pool.layout.region(f"layer{i}.convolution") for i in records.layers]
            self.convolution_offsets = persistent_empty((len(regions),), torch.int64, source.device)
            self.convolution_offsets.copy_(torch.tensor([r.offset // 2 for r in regions], dtype=torch.int64))
            self.convolution_shape = regions[0].shape
        self.verification_columns = metadata.max_query_tokens if mode == "verify" else 1
        self.metadata = self.delta = None
        if session is not None:
            from ignition.preparation.tuning import RecordedPreparationSession

            if isinstance(session, RecordedPreparationSession):
                register_finalizer(session, self.release_outputs)

    def release_outputs(self):
        self.scratch = self.auxiliary = None

    def _delta_metadata(self, metadata):
        sequences = metadata.starts.numel()
        active = metadata.lengths > 0
        state_indices = torch.zeros((sequences, self.verification_columns), dtype=torch.int64,
                                    device=metadata.starts.device)
        state_indices[:, 0].copy_(metadata.state_rows)
        return DeltaMetadata(
            metadata.query_start_loc,
            torch.where(active, metadata.state_rows, -1),
            metadata.starts == 0,
            torch.ones((sequences,), dtype=torch.int32, device=metadata.starts.device),
            state_indices,
            torch.where(metadata.starts > 0, metadata.state_rows, 0),
            metadata.state_rows,
            torch.zeros((sequences,), dtype=torch.int64, device=metadata.starts.device),
            torch.zeros((sequences,), dtype=torch.int32, device=metadata.starts.device),
            metadata.live_counts[1:], metadata.live_counts[:1],
        )

    def commit(self, counts, records, metadata=None):
        if metadata is None:
            raise ValueError("dense decoder commit requires metadata")
        counts = counts.to(torch.int32)
        self.replay(counts, records=records, metadata=self._delta_metadata(metadata))
        channels, columns = self.convolution_shape
        torch.library.wrap_triton(_commit_convolution)[
            (self.convolution_offsets.numel(), counts.numel(), triton.cdiv(channels, 128))](
            self.pool.backing.view(torch.bfloat16), self.convolution_offsets, metadata.state_rows, counts,
            self.pool.layout.row_bytes // 2, channels, columns, 128)
        return counts

    def __call__(self, metadata=None, *, partitions=None):
        if metadata is None:
            raise ValueError("dense decoder requires metadata")
        m, d = metadata, self._delta_metadata(metadata)
        position_embeddings = rotary_embeddings(rotary_positions(m), self.inverse_frequency,
            self.rope_axes, self.position_axes)
        page = m.token_page_table.gather(1, (m.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
        slots = torch.where(m.positions >= 0, page.long() * PAGE_TOKENS + m.positions % PAGE_TOKENS, -1)
        lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).to(m.lengths.dtype)
        hidden = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1])
        if self.vision_state is not None:
            if self.mode == "extend":
                if partitions is None:
                    raise ValueError("dense extend vision injection requires runtime partitions")
                index = self.vision_state.prefill.vision_token_indices[: hidden.shape[0]]
                slot = self.vision_state.feature_slot.long().clamp(0, self.vision_state.arena.shape[0] - 1)
                indices = index.long().clamp(0, self.vision_state.arena.shape[1] - 1)
                visual = (
                    (m.positions >= 0)
                    & partitions.is_prompt
                    & (index >= 0)
                    & (index < self.vision_state.arena.shape[1])
                    & (self.vision_state.feature_slot >= 0)
                    & (self.vision_state.feature_slot < self.vision_state.arena.shape[0])
                )
                hidden.copy_(torch.where(visual[:, None], self.vision_state.arena[slot, indices], hidden))
            else:
                self.vision_state.inject(m, hidden)
        records = (GDNLayerRecords.allocate(self.record_layers, self.record_rows, hidden.device,
            key_heads=self.weights.config.text.get("linear_num_key_heads", 16),
            value_heads=self.weights.config.text.get("linear_num_value_heads", 48),
            width=self.record_width) if self.record_layers else None)
        capture_layers = self.capture_layers
        if self.context_capture is not None:
            capture = self.context_capture.begin(m)
        taps = (() if self.context_capture is None or capture_layers
                else self.weights.config.draft.target_layers)
        normalized = self.layers[0].layer.input_layernorm(hidden)
        for index, layer in enumerate(self.layers):
            layer_records = None if records is None or index not in records.layers else records[index]
            hidden, normalized = layer(hidden, normalized, position_embeddings=position_embeddings, records=layer_records,
                                       metadata=m, delta=d, slots=slots, lengths=lengths, partitions=partitions)
            if capture_layers and index in capture_layers:
                column = capture_layers.index(index) * hidden.shape[-1]
                self.context_capture(capture, hidden, column)
            if self.relay is not None and index == self.relay_after_layer:
                hidden = self.relay(hidden)
                if index + 1 < len(self.layers):
                    normalized = self.layers[index + 1].layer.input_layernorm(hidden)
            if index in taps:
                column = taps.index(index) * hidden.shape[-1]
                self.context_capture(capture, hidden, column)
        captured = None if self.context_capture is None else capture[0]
        if capture_layers:
            self.last_captured_taps = captured
        if self.return_all_final_hidden:
            final_hidden = self.weights.tree.norm(hidden)
            self.last_final_hidden = final_hidden
            if not self.sample:
                return final_hidden, None, captured, records
            if self.scoring is not None:
                self.scoring(final_hidden)
            sampled_hidden = final_hidden[m.sample_indices]
            return final_hidden, self.head(sampled_hidden), captured, records
        if not self.sample:
            return None, None, captured, records
        if self.scoring is not None:
            normalized_hidden = self.weights.tree.norm(hidden)
            self.scoring(normalized_hidden)
            sampled_hidden = normalized_hidden[m.sample_indices]
        else:
            sampled_hidden = self.weights.tree.norm(hidden[m.sample_indices])
        return sampled_hidden, self.head(sampled_hidden), captured, records
