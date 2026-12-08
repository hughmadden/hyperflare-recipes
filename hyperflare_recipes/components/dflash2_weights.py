# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 projections, grouped convolutions, candidate selector, and Plain8 online quantization."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.components.vocabulary import (
    Plain8Weight,
    is_sm89_device,
    quantize_bf16_linear_as_plain8,
)
from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights, quantize_bf16_linear_as_mxfp8
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container


if TYPE_CHECKING:
    from b12x.gemm.blockscaled import Weight


def resolve_dflash_quantization(
    *,
    online_mxfp8: bool = False,
    dflash_quantization: str | None = None,
    device: torch.device | str | int | None = None,
    plain8_group_size: int | str = 128,
) -> tuple[str, int]:
    """Resolve effective DFlash2 linear-projection format and Plain8 group size.

    Returns ``(mode, group_size)`` where ``mode`` is one of ``'bf16'``, ``'mxfp8'``,
    or ``'plain8'`` (unrotated ``rot_in=1`` symmetric INT8, keeping the 242.5 MiB
    candidate-selector codebooks exact BF16).
    """
    from b12x.quantization.hexint._sm89_lmhead_dflash import normalize_plain8_group_size

    gs = normalize_plain8_group_size(plain8_group_size)
    if dflash_quantization is not None:
        raw = str(dflash_quantization).strip().lower()
        if raw in ("bf16", "none", "off", "0", "false"):
            if online_mxfp8:
                raise ValueError("online_mxfp8=True conflicts with dflash_quantization='bf16'")
            return "bf16", gs
        if raw == "mxfp8":
            return "mxfp8", gs
        if raw in ("plain8", "int8", "plain8_g128"):
            if online_mxfp8:
                raise ValueError("online_mxfp8=True conflicts with dflash_quantization='plain8'")
            return "plain8", gs
        if raw in ("plain8_row", "plain8-row", "per_row", "row"):
            if online_mxfp8:
                raise ValueError("online_mxfp8=True conflicts with dflash_quantization='plain8_row'")
            return "plain8", -1
        raise ValueError(
            f"unsupported dflash_quantization {dflash_quantization!r}; "
            "expected None, 'bf16', 'mxfp8', 'plain8', or 'plain8_row'"
        )
    if online_mxfp8:
        return "mxfp8", gs
    env = os.environ.get("FLARE_SM89_PLAIN8_DFLASH", "").strip().lower()
    if env in ("1", "true", "on", "plain8", "int8", "plain8_g128") and is_sm89_device(device):
        return "plain8", gs
    if env in ("row", "per_row", "plain8_row", "plain8-row") and is_sm89_device(device):
        return "plain8", -1
    return "bf16", gs


def has_plain8_weights(draft_weights: "DraftWeights") -> bool:
    """Return True if any linear projection in ``draft_weights`` uses ``Plain8Weight``."""
    if isinstance(draft_weights.projection, Plain8Weight) or isinstance(draft_weights.context_kv, Plain8Weight):
        return True
    for layer in draft_weights.layers:
        if (
            isinstance(layer.qkv, Plain8Weight)
            or isinstance(layer.output, Plain8Weight)
            or isinstance(layer.mlp.gate_up, Plain8Weight)
            or isinstance(layer.mlp.down, Plain8Weight)
        ):
            return True
    return False


@torch.no_grad()
def quantize_draft_weights_plain8(
    draft_weights: "DraftWeights",
    *,
    group_size: int | str = 128,
) -> "DraftWeights":
    """Convert BF16 5-layer DFlash2 linear projections to unrotated Plain8 (``rot_in=1``).

    Preserves fused ``QKV``, fused ``Gate+Up``, and fused ``5L context K+V`` while
    keeping the 242.5 MiB candidate-selector codebooks (``predecessor``,
    ``successor``), ``hidden_projection``, ``attention_conv``, ``mlp_conv``, and
    all RMSNorm weights in exact BF16.
    """
    def convert(weight):
        if isinstance(weight, Plain8Weight):
            return weight
        if isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16:
            return quantize_bf16_linear_as_plain8(
                weight, group_size=group_size, allocate=persistent_empty
            )
        return weight

    layers = tuple(
        DraftLayerWeights(
            qkv=convert(layer.qkv),
            output=convert(layer.output),
            query_norm=layer.query_norm,
            key_norm=layer.key_norm,
            input_norm=layer.input_norm,
            post_attention_norm=layer.post_attention_norm,
            mlp=MLPWeights(convert(layer.mlp.gate_up), convert(layer.mlp.down)),
            attention_conv=layer.attention_conv,
            mlp_conv=layer.mlp_conv,
        )
        for layer in draft_weights.layers
    )
    return DraftWeights(
        projection=convert(draft_weights.projection),
        hidden_norm=draft_weights.hidden_norm,
        context_kv=convert(draft_weights.context_kv),
        norm=draft_weights.norm,
        layers=layers,
        selector=draft_weights.selector,
    )


@weight_container(('qkv', 'output', 'query_norm', 'key_norm', 'input_norm', 'post_attention_norm', 'mlp', 'attention_conv', 'mlp_conv'))
@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: Weight | Plain8Weight | torch.Tensor
    output: Weight | Plain8Weight | torch.Tensor
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights
    attention_conv: dict
    mlp_conv: dict


@weight_container(('projection', 'hidden_norm', 'context_kv', 'norm', 'layers', 'selector'))
@dataclass(frozen=True)
class DraftWeights:
    projection: Weight | Plain8Weight | torch.Tensor
    hidden_norm: torch.Tensor
    context_kv: Weight | Plain8Weight | torch.Tensor
    norm: torch.Tensor
    layers: tuple[DraftLayerWeights, ...]
    selector: dict

    @classmethod
    def load(
        cls,
        snapshot,
        config,
        device,
        shard,
        *,
        progress=None,
        online_mxfp8=False,
        dflash_quantization: str | None = None,
        plain8_group_size: int | str = 128,
    ):
        config.validate_shard(shard)
        manifest = inspect_indexed_checkpoint(snapshot)
        validate_metadata(manifest, config)
        mode, gs = resolve_dflash_quantization(
            online_mxfp8=online_mxfp8,
            dflash_quantization=dflash_quantization,
            device=device,
            plain8_group_size=plain8_group_size,
        )
        quantize_online = mode in ("mxfp8", "plain8")

        c, a = config.text, config.attention
        q_range = shard.partition(a.heads * a.key_dim, alignment=a.key_dim)
        first, last = shard.replicated_partition(a.kv_heads)
        kv_range = first * a.key_dim, last * a.key_dim
        intermediate = shard.partition(c["intermediate_size"], alignment=128)
        layers, context_parts = [], []

        def pack(weight):
            if mode == "mxfp8":
                return quantize_bf16_linear_as_mxfp8(weight)
            if mode == "plain8":
                return quantize_bf16_linear_as_plain8(
                    weight, group_size=gs, allocate=persistent_empty
                )
            return weight

        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            def matrix(prefix, rows=None, columns=None, *, temporary=None):
                return loader.load_tensor(prefix + ".weight", extent=(
                    slice(*(rows or (None, None))), slice(*(columns or (None, None)))),
                    temporary=quantize_online if temporary is None else temporary)

            projection = pack(matrix("fc", rows=shard.partition(c["hidden_size"], alignment=64)))
            hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
            for i in range(config.layers):
                p = f"layers.{i}"
                concatenate = torch.cat if quantize_online else persistent_cat
                qkv = concatenate([matrix(p + ".self_attn." + n + "_proj", rows=r, temporary=True)
                    for n, r in zip(("q", "k", "v"), (q_range, kv_range, kv_range), strict=True)])
                context_kv = qkv[q_range[1] - q_range[0]:]
                context_parts.append(context_kv.clone() if quantize_online else context_kv)
                del context_kv
                qkv = pack(qkv)
                output = pack(matrix(p + ".self_attn.o_proj", columns=q_range))
                qn, kn, inn, post = loader.load_tensors(tuple(p + n + ".weight" for n in
                    (".self_attn.q_norm", ".self_attn.k_norm", ".input_layernorm", ".post_attention_layernorm")))
                mlp = MLPWeights(pack(concatenate([matrix(p + ".mlp." + n + "_proj", rows=intermediate, temporary=True)
                    for n in ("gate", "up")])), pack(matrix(p + ".mlp.down_proj", columns=intermediate)))
                def conv(name):
                    base, projection = loader.load_tensors((p + "." + name + ".base_kernel",
                                                           p + "." + name + ".kernel_projection.weight"))
                    return dict(base=base, projection=projection)
                layers.append(DraftLayerWeights(qkv, output, qn, kn, inn, post, mlp,
                                                conv("attention_conv"), conv("mlp_conv")))
            # Keep the 242.5 MiB candidate-selector codebooks and hidden_projection in exact BF16.
            values = loader.load_tensors(("candidate_selector.hidden_projection.weight",
                "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"))
        context = pack((torch.cat if quantize_online else persistent_cat)(context_parts))
        return cls(projection, hidden_norm, context, norm, tuple(layers),
                   dict(zip(("projection", "predecessor", "successor"), values, strict=True)))


def validate_metadata(manifest, config):
    c = config.text
    h, i = c["hidden_size"], c["intermediate_size"]
    q, kv, head = c["num_attention_heads"] * c["head_dim"], c["num_key_value_heads"] * c["head_dim"], c["head_dim"]
    d = c["dflash_config"]
    expected = {"fc.weight": (h, h * len(config.target_layers)), "hidden_norm.weight": (h,), "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (d["selector_rank"], h),
        "candidate_selector.predecessor_codebook": (c["vocab_size"], d["selector_rank"]),
        "candidate_selector.successor_codebook": (c["vocab_size"], d["selector_rank"])}
    for layer in range(config.layers):
        p = f"layers.{layer}."
        for name, shape in {"self_attn.q_proj": (q, h), "self_attn.k_proj": (kv, h),
                "self_attn.v_proj": (kv, h), "self_attn.o_proj": (h, q), "self_attn.q_norm": (head,),
                "self_attn.k_norm": (head,), "input_layernorm": (h,), "post_attention_layernorm": (h,),
                "mlp.gate_proj": (i, h), "mlp.up_proj": (i, h), "mlp.down_proj": (h, i)}.items():
            expected[p + name + ".weight"] = shape
        for name in ("attention_conv", "mlp_conv"):
            expected[p + name + ".base_kernel"] = (2, d["conv_kernel_size"], h)
            expected[p + name + ".kernel_projection.weight"] = (2 * d["conv_kernel_size"] * (h // d["conv_group_size"]), h)
    if set(manifest.tensors) != set(expected):
        raise ValueError("DFlash2 checkpoint tensor names disagree with its architecture")
    for name, shape in expected.items():
        tensor = manifest.tensors[name]
        if tensor.shape != shape or tensor.dtype != "BF16":
            raise ValueError(f"{name}: DFlash2 requires BF16 storage with shape {shape}")
