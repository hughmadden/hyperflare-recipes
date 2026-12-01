# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel BF16 perception-encoder projections and convolution weights."""

from dataclasses import dataclass

import torch
from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('patch', 'position', 'norm', 'layers', 'first', 'second', 'projector'))
@dataclass(frozen=True)
class VisionWeights:
    config: dict
    patch: torch.Tensor
    position: torch.Tensor
    norm: tuple
    layers: tuple
    first: tuple
    second: tuple
    projector: object

    @classmethod
    def load(cls, loader):
        c, shard = loader.config.vision, loader.shard
        h = c["width"]
        first, last = shard.partition(h)
        m0, m1 = shard.partition(8960)
        d0, d1 = shard.partition(2 * h)
        mxfp8 = bool(getattr(loader, "online_mxfp8", False))

        def tensor(name, extent=None, *, temporary=False):
            value = loader.load_tensor("vision_model." + name, extent=extent, temporary=temporary)
            if value.dtype != torch.bfloat16:
                raise ValueError(f"vision_model.{name}: expected BF16 storage")
            return value

        def norm(name):
            return tensor(name + ".weight"), tensor(name + ".bias")

        def affine(name, rows=None, columns=None, *, quantize=False):
            weight = tensor(name + ".weight", (slice(None) if rows is None else slice(*rows),
                       slice(None) if columns is None else slice(*columns)), temporary=quantize)
            if quantize:
                weight = quantize_bf16_linear_as_mxfp8(weight)
            return (weight, tensor(name + ".bias", slice(None) if rows is None else slice(*rows)))

        layers = []
        for i in range(c["layers"]):
            prefix = f"transformer.resblocks.{i}."
            shape = (3 * (last - first), h)
            qkv = (torch.empty if mxfp8 else persistent_empty)(shape, dtype=torch.bfloat16, device=loader.device)
            bias = persistent_empty(shape[0], dtype=torch.bfloat16, device=loader.device)
            for j in range(3):
                output = slice(j * (last - first), (j + 1) * (last - first))
                source = slice(j * h + first, j * h + last)
                loader._copy(qkv[output], loader._sources["vision_model." + prefix + "attn.in_proj_weight"][source])
                loader._copy(bias[output], loader._sources["vision_model." + prefix + "attn.in_proj_bias"][source])
            loader._session.flush()
            if mxfp8:
                qkv = quantize_bf16_linear_as_mxfp8(qkv)
            layers.append({"norm1": norm(prefix + "ln_1"), "norm2": norm(prefix + "ln_2"),
                "scale1": tensor(prefix + "ls_1.gamma"), "scale2": tensor(prefix + "ls_2.gamma"),
                "qkv": (qkv, bias), "output": affine(prefix + "attn.out_proj", columns=(first, last)),
                "up": affine(prefix + "mlp.c_fc", rows=(m0, m1), quantize=mxfp8),
                "down": affine(prefix + "mlp.c_proj", columns=(m0, m1), quantize=mxfp8)})
        conv1 = tensor("vit_downsampler1.weight", (slice(d0, d1), slice(None)), temporary=mxfp8)
        bias1 = tensor("vit_downsampler1.bias", slice(d0, d1))
        conv2 = tensor("vit_downsampler2.weight", (slice(None), slice(d0, d1)), temporary=mxfp8)
        bias2 = tensor("vit_downsampler2.bias")
        first_weight = conv1.flatten(1)
        second_weight = conv2.flatten(1)
        if mxfp8:
            first_weight = quantize_bf16_linear_as_mxfp8(first_weight.contiguous())
            second_weight = quantize_bf16_linear_as_mxfp8(second_weight.contiguous())
            del conv1, conv2
        proj_weight = loader.load_tensor("vit_large_projector.weight",
            extent=(slice(*shard.partition(loader.config.hidden)), slice(None)), temporary=mxfp8)
        if mxfp8:
            proj_weight = quantize_bf16_linear_as_mxfp8(proj_weight)
        return cls(c, tensor("conv1.weight").flatten(1), tensor("positional_embedding"), norm("ln_pre"),
            tuple(layers), (first_weight, bias1), (second_weight, bias2), proj_weight)
