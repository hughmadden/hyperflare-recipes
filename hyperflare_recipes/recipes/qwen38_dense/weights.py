# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical dense decoder and vision parameters with checkpoint-calibrated projections."""

from dataclasses import dataclass, replace
from functools import cached_property
import re

import torch

from ignition.preparation.persistent import allocated_tensor_bytes, persistent_cat
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
from hyperflare_recipes.components.weights import DirectWeightLoader, quantize_bf16_linear_as_mxfp8

from .config import (
    ModelConfig,
    QUOKKA_ARCHITECTURE,
    QUOKKA_ARCHITECTURES,
    QUOKKA_LEGACY_ARCHITECTURE,
    QWEN38_DENSE_ARCHITECTURE,
)


@weight_container(("weight", "bias"))
@dataclass(frozen=True)
class RelayWeights:
    """Persistent FP32 affine parameters applied after ``relay_after_layer``."""

    weight: torch.Tensor
    bias: torch.Tensor


class _ExplicitQuantizationLoader(DirectWeightLoader):
    """DirectWeightLoader with a pre-validated quantization map and optional prefix exclusion."""

    def __init__(self, manifest, device, *, quantization, exclude_prefixes=(), **kwargs):
        super().__init__(manifest, device, **kwargs)
        self._quantization = quantization
        self._exclude_prefixes = tuple(exclude_prefixes)

    @cached_property
    def quantization(self):
        return self._quantization

    def _selected_names(self):
        names = super()._selected_names()
        if self._exclude_prefixes:
            names = {name for name in names if not name.startswith(self._exclude_prefixes)}
        return names


_QUOKKA_QUANTIZED_LINEAR = re.compile(
    r"layers\.\d+\.(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj))\.weight"
)
QUOKKA_EXL3_BITS = (4, 5, 6)
_QUOKKA_QUANTIZED_SUFFIXES = (
    ".self_attn.q_proj.weight", ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight", ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight",
)


def _quokka_quantized_linear(relative_name: str) -> bool:
    return any(relative_name.endswith(suffix) for suffix in _QUOKKA_QUANTIZED_SUFFIXES)


def _quokka_expected_vision_tensors(config) -> set[str]:
    vision = config.vision
    if not isinstance(vision, dict):
        return set()
    names = {"model.image_tower.patch_embed.proj.weight", "model.image_tower.patch_embed.proj.bias",
             "model.image_tower.pos_embed.weight"}
    for field in ("norm", "linear_fc1", "linear_fc2"):
        for part in ("weight", "bias"):
            names.add(f"model.image_tower.merger.{field}.{part}")
    for index in range(int(vision["depth"])):
        base = f"model.image_tower.blocks.{index}."
        for norm in ("norm1", "norm2"):
            names.update((base + norm + ".weight", base + norm + ".bias"))
        names.update((base + "attn.qkv.weight", base + "attn.qkv.bias",
                      base + "attn.proj.weight", base + "attn.proj.bias",
                      base + "mlp.linear_fc1.weight", base + "mlp.linear_fc1.bias",
                      base + "mlp.linear_fc2.weight", base + "mlp.linear_fc2.bias"))
    return names


def _mlp_projection_groups(config, loader):
    groups = {}
    if config.is_quokka and config.is_exl3:
        return groups
    for index in range(len(config.layers)):
        prefix = f"{config.text_prefix}.layers.{index}.mlp."
        gate, up = prefix + "gate_proj", prefix + "up_proj"
        formats = loader.linear_format(gate), loader.linear_format(up)
        if (config.is_quokka and formats == ("bfloat16", "bfloat16")) or (
            formats == ("nvfp4", "nvfp4") and loader._nvfp4_calibration(gate) == loader._nvfp4_calibration(up)
        ):
            groups[f"layers.{index}.mlp.gate_up"] = (gate, up)
    return groups


def _gdn_projection_groups(config, loader):
    groups = {}
    packed_inputs = config.pack_gdn_inputs
    is_quokka = config.is_quokka
    text_prefix = config.text_prefix
    for index, kind in enumerate(config.layers):
        if kind != "linear_attention":
            continue
        prefix = f"layers.{index}.linear_attn.in_proj_"
        qkvz = tuple(text_prefix + "." + prefix + field for field in ("qkv", "z"))
        ba = tuple(text_prefix + "." + prefix + field for field in ("b", "a"))
        if packed_inputs:
            groups[prefix + "qkvzba"] = (*qkvz, *ba)
        else:
            groups[prefix + "ba"] = ba
            formats = tuple(loader.linear_format(part) for part in qkvz)
            if all(fmt == "mxfp8" for fmt in formats) or (
                is_quokka and all(fmt == "bfloat16" for fmt in formats)
            ):
                groups[prefix + "qkvz"] = qkvz
    return groups


def _load_projection_group(loader, tree, config, name, parts, *, online_mxfp8, row_ranges=None):
    modules = [tree.get_submodule(part.removeprefix(config.text_prefix + ".")) for part in parts]
    widths = [module.out_features for module in modules]
    convert = online_mxfp8 and loader.linear_format(parts[0]) == "bfloat16"
    combined = loader.load_linear_group(parts, row_ranges=row_ranges, temporary=convert)
    shape = tuple(combined.shape) if isinstance(combined, torch.Tensor) else (
        combined.out_features, combined.in_features)
    if shape != (sum(widths), config.hidden):
        raise ValueError(f"{name}: checkpoint projection shape differs from the model")
    if isinstance(combined, torch.Tensor):
        if online_mxfp8:
            return quantize_bf16_linear_as_mxfp8(combined)
        # Canonical parameters and rebuild views share the persistent grouped storage.
        for module, tensor in zip(modules, combined.split(widths), strict=True):
            module.weight = torch.nn.Parameter(tensor, requires_grad=False)
    return combined


def _validate_quokka_manifest(manifest, config, tree, *, vision=False):
    prefix_dot = config.text_prefix + "."
    forbidden = sorted(name for name in manifest.tensors if name.startswith(("model.visual.", "mtp.")))
    if forbidden:
        raise ValueError(f"Matilda Quokka rejects legacy vision and MTP checkpoint tensors: {forbidden[:5]}")
    relay_prefix = f"{prefix_dot}relay"
    if relay_prefix in config.quantization:
        raise ValueError("Matilda Quokka relay layer must remain unquantized FP32")
    relay_weight_name = f"{relay_prefix}.weight"
    relay_bias_name = f"{relay_prefix}.bias"
    expected_relay = (
        (relay_weight_name, (config.hidden, config.hidden)),
        (relay_bias_name, (config.hidden,)),
    )
    for name, expected_shape in expected_relay:
        info = manifest.tensors.get(name)
        if info is None:
            raise ValueError(f"Matilda Quokka checkpoint is missing required tensor {name}")
        if getattr(info, "dtype", None) != "F32":
            raise ValueError(f"{name}: Matilda Quokka relay tensor must be FP32 (F32), got {getattr(info, 'dtype', None)!r}")
        if tuple(info.shape) != expected_shape:
            raise ValueError(f"{name}: expected relay shape {expected_shape}, got {tuple(info.shape)}")
    for index, kind in enumerate(config.layers):
        if kind != "linear_attention":
            continue
        for field in ("a", "b"):
            name = f"{prefix_dot}layers.{index}.linear_attn.in_proj_{field}.weight"
            info = manifest.tensors.get(name)
            if info is not None and getattr(info, "dtype", None) != "BF16":
                raise ValueError(
                    f"{name}: Matilda Quokka in_proj_{field} must be BF16 (BF16), "
                    f"got {getattr(info, 'dtype', None)!r}"
                )
    present = set(manifest.tensors)
    expected_names = set()
    for name, _ in tree.named_parameters():
        full = prefix_dot + name
        if config.is_exl3 and _quokka_quantized_linear(name):
            stem = full.removesuffix(".weight")
            expected_names.update((stem + ".trellis", stem + ".suh", stem + ".svh"))
            markers = [marker for marker in ("mul1", "mcg") if f"{stem}.{marker}" in present]
            if len(markers) != 1:
                raise ValueError(f"{stem}: EXL3 linear requires exactly one .mul1 or .mcg codebook marker")
            expected_names.add(f"{stem}.{markers[0]}")
        else:
            expected_names.add(full)
    expected_names.update((relay_weight_name, relay_bias_name, "lm_head.weight"))
    vision_expected = _quokka_expected_vision_tensors(config)
    vision_present = {name for name in present if name.startswith("model.image_tower.")}
    if vision and not vision_expected:
        raise ValueError("Matilda Quokka checkpoint declares no vision tower configuration")
    if vision_present:
        if vision_present != vision_expected:
            missing = sorted(vision_expected - vision_present)
            unexpected = sorted(vision_present - vision_expected)
            detail = (f"missing {missing[:3]}" if missing else f"unexpected {unexpected[:3]}")
            raise ValueError(f"Matilda Quokka image tower tensors disagree with the module: {detail}")
        for name in sorted(vision_expected):
            info = manifest.tensors[name]
            if getattr(info, "dtype", None) != "BF16":
                raise ValueError(f"{name}: Matilda Quokka image tower tensor must be BF16")
    elif vision:
        raise ValueError("image slots requested but the checkpoint has no model.image_tower.* weights")
    if "lm_head.weight" in manifest.tensors:
        head_info = manifest.tensors["lm_head.weight"]
        if getattr(head_info, "dtype", None) != "BF16":
            raise ValueError("Matilda Quokka lm_head.weight must remain BF16 in the checkpoint")
        if tuple(head_info.shape) != (config.vocabulary, config.hidden):
            raise ValueError("Matilda Quokka lm_head.weight shape differs from the model")
    missing = sorted(expected_names - present)
    if missing:
        raise ValueError(f"Matilda Quokka checkpoint is missing required tensors: {missing[:5]}")
    unexpected = sorted(present - expected_names - vision_expected)
    if unexpected:
        raise ValueError(f"Matilda Quokka checkpoint contains unexpected tensors: {unexpected[:5]}")
    return relay_weight_name, relay_bias_name


def _load_quokka_relay(loader, relay_names, config):
    relay_weight_name, relay_bias_name = relay_names
    relay_weight = loader.load_tensor(relay_weight_name)
    relay_bias = loader.load_tensor(relay_bias_name)
    if (relay_weight.dtype != torch.float32
            or tuple(relay_weight.shape) != (config.hidden, config.hidden)
            or not relay_weight.is_contiguous()):
        raise ValueError(f"{relay_weight_name}: expected contiguous FP32 [{config.hidden}, {config.hidden}]")
    if (relay_bias.dtype != torch.float32
            or tuple(relay_bias.shape) != (config.hidden,)
            or not relay_bias.is_contiguous()):
        raise ValueError(f"{relay_bias_name}: expected contiguous FP32 [{config.hidden}]")
    if not bool(torch.isfinite(relay_weight).all()) or not bool(torch.isfinite(relay_bias).all()):
        raise ValueError("Matilda Quokka relay weight and bias must contain finite FP32 values")
    return RelayWeights(weight=relay_weight, bias=relay_bias)


def _load_quokka_shared_tensors(loader, tree, global_config, config, rank, world_size):
    prefix = config.text_prefix + "."
    embed = loader.load_tensor(prefix + "embed_tokens.weight")
    if tuple(embed.shape) != (config.vocabulary, config.hidden):
        raise ValueError("Matilda Quokka embedding shape differs from the model")
    tree.embed_tokens.weight = torch.nn.Parameter(embed, requires_grad=False)
    norm = loader.load_tensor(prefix + "norm.weight")
    if tuple(norm.shape) != (config.hidden,):
        raise ValueError("Matilda Quokka final norm shape differs from the model")
    tree.norm.weight = torch.nn.Parameter(norm, requires_grad=False)
    global_text = global_config.text
    global_key_width = global_text["linear_num_key_heads"] * global_text["linear_key_head_dim"]
    global_value_width = global_text["linear_num_value_heads"] * global_text["linear_value_head_dim"]
    local_v_heads = config.text["linear_num_value_heads"]
    for index, (layer, kind) in enumerate(zip(tree.layers, config.layers, strict=True)):
        base = f"{prefix}layers.{index}."
        for field in ("input_layernorm", "post_attention_layernorm"):
            module = layer.get_submodule(field)
            tensor = loader.load_tensor(base + field + ".weight")
            if tuple(tensor.shape) != tuple(module.weight.shape):
                raise ValueError(f"layers.{index}.{field}.weight: checkpoint shape differs from the model")
            module.weight = torch.nn.Parameter(tensor, requires_grad=False)
        if kind == "full_attention":
            for field in ("q_norm", "k_norm"):
                module = layer.get_submodule("self_attn." + field)
                tensor = loader.load_tensor(base + "self_attn." + field + ".weight")
                if tuple(tensor.shape) != tuple(module.weight.shape):
                    raise ValueError(f"layers.{index}.self_attn.{field}.weight: checkpoint shape differs from the model")
                module.weight = torch.nn.Parameter(tensor, requires_grad=False)
            continue
        attention = layer.linear_attn
        base_attn = base + "linear_attn."
        if world_size == 1:
            conv = loader.load_tensor(base_attn + "conv1d.weight")
        else:
            pieces = []
            for offset, width in ((0, global_key_width), (global_key_width, global_key_width),
                                  (2 * global_key_width, global_value_width)):
                local = width // world_size
                if width % world_size:
                    raise ValueError("Matilda Quokka conv1d channels are not divisible by tensor parallel world_size")
                pieces.append(loader.load_tensor(
                    base_attn + "conv1d.weight",
                    extent=(slice(offset + rank * local, offset + (rank + 1) * local), slice(None), slice(None)),
                ))
            conv = persistent_cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]
        if tuple(conv.shape) != tuple(attention.conv1d.weight.shape):
            raise ValueError(f"layers.{index}.linear_attn.conv1d.weight: checkpoint shape differs from the model")
        attention.conv1d.weight = torch.nn.Parameter(conv, requires_grad=False)
        for field in ("A_log", "dt_bias"):
            source = loader._sources[base_attn + field]
            if world_size == 1:
                tensor = loader.load_tensor(base_attn + field)
            else:
                if source.shape[0] % world_size:
                    raise ValueError(f"Matilda Quokka {field} rows are not divisible by tensor parallel world_size")
                start = rank * (source.shape[0] // world_size)
                tensor = loader.load_tensor(
                    base_attn + field,
                    extent=(slice(start, start + source.shape[0] // world_size),),
                )
            expected = getattr(attention, field).shape
            if tuple(tensor.shape) != tuple(expected):
                raise ValueError(f"layers.{index}.linear_attn.{field}: checkpoint shape differs from the model")
            setattr(attention, field, torch.nn.Parameter(tensor, requires_grad=False))
        norm_tensor = loader.load_tensor(base_attn + "norm.weight")
        if tuple(norm_tensor.shape) != tuple(attention.norm.weight.shape):
            raise ValueError(f"layers.{index}.linear_attn.norm.weight: checkpoint shape differs from the model")
        attention.norm.weight = torch.nn.Parameter(norm_tensor, requires_grad=False)


def _projection_slices(config, layer_index, kind, world_size, rank):
    """Return output/input/multi-output EXL3/plain slices for one Quokka projection."""
    text = config.text
    hidden = config.hidden
    result = {}
    def out_slice(width):
        return (rank * width, width) if world_size > 1 else None
    def in_slice(width):
        return (rank * width, width) if world_size > 1 else None
    for field in ("gate_proj", "up_proj"):
        result[f"layers.{layer_index}.mlp.{field}"] = dict(
            key=f"{config.text_prefix}.layers.{layer_index}.mlp.{field}",
            module=f"layers.{layer_index}.mlp.{field}",
            out_slice=out_slice(text["intermediate_size"]),
        )
    result[f"layers.{layer_index}.mlp.down_proj"] = dict(
        key=f"{config.text_prefix}.layers.{layer_index}.mlp.down_proj",
        module=f"layers.{layer_index}.mlp.down_proj",
        in_slice=in_slice(text["intermediate_size"]),
    )
    if kind == "full_attention":
        heads, kv_heads, dim = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
        result[f"layers.{layer_index}.self_attn.q_proj"] = dict(
            key=f"{config.text_prefix}.layers.{layer_index}.self_attn.q_proj",
            module=f"layers.{layer_index}.self_attn.q_proj",
            out_slice=out_slice(2 * heads * dim),
        )
        for field in ("k_proj", "v_proj"):
            result[f"layers.{layer_index}.self_attn.{field}"] = dict(
                key=f"{config.text_prefix}.layers.{layer_index}.self_attn.{field}",
                module=f"layers.{layer_index}.self_attn.{field}",
                out_slice=out_slice(kv_heads * dim),
            )
        result[f"layers.{layer_index}.self_attn.o_proj"] = dict(
            key=f"{config.text_prefix}.layers.{layer_index}.self_attn.o_proj",
            module=f"layers.{layer_index}.self_attn.o_proj",
            in_slice=in_slice(heads * dim),
        )
    else:
        lin_k, lin_v = text["linear_num_key_heads"], text["linear_num_value_heads"]
        lkd, lvd = text["linear_key_head_dim"], text["linear_value_head_dim"]
        q_width = lin_k * lkd
        v_width = lin_v * lvd
        qkv_slices = None
        if world_size > 1:
            q_global = global_width = lin_k * lkd * world_size
            # The global fused projection is [Q(2048), K(2048), V(6144)].
            qkv_slices = (
                (rank * q_width, q_width),
                (global_width + rank * q_width, q_width),
                (2 * global_width + rank * v_width, v_width),
            )
            if any(start % 128 or length % 128 for start, length in qkv_slices):
                raise ValueError(f"Matilda Quokka in_proj_qkv TP{world_size} slices must be 128-aligned")
        result[f"layers.{layer_index}.linear_attn.in_proj_qkv"] = dict(
            key=f"{config.text_prefix}.layers.{layer_index}.linear_attn.in_proj_qkv",
            module=f"layers.{layer_index}.linear_attn.in_proj_qkv",
            multi_out_slices=qkv_slices,
        )
        result[f"layers.{layer_index}.linear_attn.in_proj_z"] = dict(
            key=f"{config.text_prefix}.layers.{layer_index}.linear_attn.in_proj_z",
            module=f"layers.{layer_index}.linear_attn.in_proj_z",
            out_slice=out_slice(v_width),
        )
        result[f"layers.{layer_index}.linear_attn.out_proj"] = dict(
            key=f"{config.text_prefix}.layers.{layer_index}.linear_attn.out_proj",
            module=f"layers.{layer_index}.linear_attn.out_proj",
            in_slice=in_slice(v_width),
        )
    return result


def _load_quokka_projection(loader, tree, config, spec, *, rank, world_size, exl3, temporary=False):
    key_prefix = spec["key"]
    module = tree.get_submodule(spec["module"])
    expected = (module.out_features, module.in_features)
    if exl3:
        from hyperflare_recipes.components.trellis import load_exl3_linear_weight

        weight = load_exl3_linear_weight(
            loader, key_prefix,
            out_slice=spec.get("out_slice"),
            in_slice=spec.get("in_slice"),
            multi_out_slices=spec.get("multi_out_slices"),
            temporary=temporary,
        )
        if weight.bits not in QUOKKA_EXL3_BITS:
            raise ValueError(
                f"{key_prefix}: Matilda Quokka EXL3 projections require bits in "
                f"{QUOKKA_EXL3_BITS}, got K{weight.bits}"
            )
        actual = (weight.out_features, weight.in_features)
    else:
        name = key_prefix + ".weight"
        out_slice, in_slice = spec.get("out_slice"), spec.get("in_slice")
        multi = spec.get("multi_out_slices")
        if multi is not None:
            parts = [loader.load_tensor(
                name, extent=(slice(start, start + length), slice(None)),
            ) for start, length in multi]
            weight = persistent_cat(parts, dim=0) if len(parts) > 1 else parts[0]
        elif out_slice is not None:
            weight = loader.load_tensor(name, extent=(slice(out_slice[0], out_slice[0] + out_slice[1]), slice(None)))
        elif in_slice is not None:
            weight = loader.load_tensor(name, extent=(slice(None), slice(in_slice[0], in_slice[0] + in_slice[1])))
        else:
            weight = loader.load_tensor(name)
        if tuple(weight.shape) != expected:
            raise ValueError(f"{key_prefix}: checkpoint projection shape differs from the model")
        actual = tuple(weight.shape)
    if actual != expected:
        raise ValueError(f"{key_prefix}: checkpoint projection shape {actual} differs from local model geometry {expected}")
    return weight


def _load_quokka_sharded_head(loader, config, rank, world_size):
    vocab, hidden = config.vocabulary, config.hidden
    local_rows = vocab // world_size
    if vocab % world_size or local_rows % 64:
        raise ValueError("Matilda Quokka vocabulary cannot be sharded across ranks at 64-row alignment")
    start = rank * local_rows
    local = loader.load_tensor(
        "lm_head.weight",
        extent=(slice(start, start + local_rows), slice(None)),
    )
    if tuple(local.shape) != (local_rows, hidden) or local.dtype != torch.bfloat16:
        raise ValueError("Matilda Quokka lm_head shard has wrong shape or precision")
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head

    return mxfp8_draft_head(local)


def _load_quokka_vision(manifest, config, device, progress, *, vision):
    if not vision:
        return None
    if not isinstance(config.vision, dict):
        raise ValueError("image slots requested but the checkpoint has no vision configuration")
    from transformers import Qwen3_5VisionConfig, Qwen3_5VisionModel
    from hyperflare_recipes.recipes.qwen38.vision import VisionWeights

    vision_config = {**config.vision, "model_type": "qwen3_5_vision"}
    with torch.device("meta"):
        module = Qwen3_5VisionModel(Qwen3_5VisionConfig.from_dict(vision_config))
    module.eval().requires_grad_(False)
    with _ExplicitQuantizationLoader(
        manifest, device, quantization={}, prefixes=("model.image_tower.",), progress=progress,
    ) as loader:
        return VisionWeights.load(module, loader, tensor_prefix="model.image_tower")


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    tree: torch.nn.Module
    projections: dict
    head: object
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    draft: object = None
    draft_head: object = None
    vision: object = None
    relay: RelayWeights | None = None

    @classmethod
    def load(cls, manifest, device, *, progress=None, mtp=False, draft_snapshot=None,
             online_mxfp8=False, draft_head_quantization=None, vision=False,
             architecture=QWEN38_DENSE_ARCHITECTURE, shard=None,
             trellis_compute_dtype="bfloat16", trellis_fused_siblings=True):
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        if shard is None:
            shard = TensorParallelShard(0, 1)
        if not isinstance(shard, TensorParallelShard) or shard.world_size not in (1, 2, 4):
            raise ValueError("Matilda Quokka tensor parallelism requires a TensorParallelShard with world_size in (1, 2, 4)")
        if trellis_compute_dtype not in ("bfloat16", "float16"):
            raise ValueError(
                f"trellis_compute_dtype must be 'bfloat16' or 'float16', got {trellis_compute_dtype!r}"
            )
        global_config = replace(
            ModelConfig.load(
                manifest.snapshot, vision=vision, architecture=architecture, world_size=shard.world_size,
            ),
            trellis_compute_dtype=trellis_compute_dtype,
            trellis_fused_siblings=bool(trellis_fused_siblings),
        )
        is_quokka = global_config.is_quokka
        if global_config.architecture not in (QWEN38_DENSE_ARCHITECTURE, *QUOKKA_ARCHITECTURES):
            raise ValueError(f"unsupported dense architecture: {global_config.architecture!r}")
        if not is_quokka and shard.world_size != 1:
            raise ValueError("Qwen dense tensor parallelism requires Quokka checkpoints")
        if is_quokka:
            if draft_head_quantization is not None:
                raise ValueError("Matilda Quokka does not support draft head quantization (lm_head is already MXFP8)")
            if mtp and draft_snapshot is None:
                raise ValueError("Matilda Quokka DFlash2 requires an explicit --draft-snapshot directory")
            config = global_config.for_rank(shard.rank, shard.world_size) if shard.world_size > 1 else global_config
            if mtp:
                from .draft_config import load as load_draft_config
                config = replace(config, draft=load_draft_config(draft_snapshot, global_config))
            text_config = {**config.text, "model_type": "qwen3_5_text"}
            tree = canonical_tree(Qwen3_5TextModel, Qwen3_5TextConfig.from_dict(text_config))
            prefix_dot = config.text_prefix + "."
            relay_names = _validate_quokka_manifest(manifest, config, tree, vision=bool(vision))
            before = allocated_tensor_bytes(device)
            projections = {}
            relay_weights = None
            loader_context = _ExplicitQuantizationLoader(
                manifest, device, quantization=config.quantization,
                prefixes=(prefix_dot, "lm_head."),
                exclude_prefixes=("model.image_tower.",),
                progress=progress,
            )
            old_bf16_single = not config.is_exl3 and shard.world_size == 1
            with loader_context as loader:
                if old_bf16_single:
                    # Preserve the single-GPU BF16 grouping path for legacy text-only
                    # checkpoints and online-MXFP8 conversion.
                    mlp_groups = _mlp_projection_groups(config, loader)
                    attention_groups = {
                        f"layers.{index}.self_attn.": tuple(prefix_dot + f"layers.{index}.self_attn." + field
                                                          for field in ("k_proj", "v_proj"))
                        for index, layer in enumerate(tree.layers)
                        if online_mxfp8 and layer.block_type == "full_attention"
                        and all(loader.linear_format(prefix_dot + f"layers.{index}.self_attn." + field) == "bfloat16"
                                for field in ("k_proj", "v_proj"))
                    }
                    attention_groups = {
                        prefix: ((prefix_dot + prefix + "q_proj", *parts)
                                 if loader.linear_format(prefix_dot + prefix + "q_proj") == "bfloat16" else parts)
                        for prefix, parts in attention_groups.items()
                    }
                    attention_names = {part.removeprefix(prefix_dot) + ".weight"
                                       for parts in attention_groups.values() for part in parts}
                    gdn_groups = _gdn_projection_groups(config, loader)
                    grouped_names = {
                        part.removeprefix(prefix_dot) + ".weight": part
                        for groups in (mlp_groups, gdn_groups) for parts in groups.values() for part in parts
                    }
                    for name, parameter in tree.named_parameters():
                        if name in grouped_names:
                            part = grouped_names[name]
                            stored = manifest.tensors[part + ".weight"].shape
                            fmt = loader.linear_format(part)
                            if fmt in ("iq2_xxs", "q8_0"):
                                from b12x.quantization import block_codec

                                codec = block_codec(fmt)
                                logical = ((stored[0], stored[1] * codec.block_weights)
                                           if len(stored) == 3 and stored[2] == codec.block_bytes else None)
                            else:
                                logical = ((stored[0], stored[1] * (2 if fmt in ("nvfp4", "mxfp4") else 1))
                                           if len(stored) == 2 else None)
                            if logical != tuple(parameter.shape):
                                raise ValueError(f"{part}: checkpoint projection shape differs from the model")
                            continue
                        if name in attention_names:
                            if tuple(manifest.tensors[prefix_dot + name].shape) != tuple(parameter.shape):
                                raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                            continue
                        prefix = prefix_dot + name.removesuffix(".weight")
                        if name.endswith(".weight") and prefix in config.quantization:
                            weight = loader.load_linear(prefix)
                            packed = weight.packed if isinstance(weight, TensorFP8Weight) else weight
                            if (packed.out_features, packed.in_features) != tuple(parameter.shape):
                                raise ValueError(f"{prefix}: checkpoint projection shape differs from the model")
                            projections[name.removesuffix(".weight")] = weight
                            continue
                        parent, _, field = name.rpartition(".")
                        convert = (online_mxfp8 and field == "weight"
                                   and isinstance(tree.get_submodule(parent), torch.nn.Linear)
                                   and manifest.tensors[prefix_dot + name].dtype == "BF16")
                        tensor = loader.load_tensor(prefix_dot + name, temporary=convert)
                        if tensor.shape != parameter.shape:
                            raise ValueError(f"{name}: checkpoint parameter shape differs from the model")
                        if field == "weight" and isinstance(tree.get_submodule(parent), torch.nn.Linear):
                            convert = online_mxfp8 and tensor.dtype == torch.bfloat16
                            projections[parent] = quantize_bf16_linear_as_mxfp8(tensor) if convert else tensor
                            if convert:
                                continue
                        setattr(tree.get_submodule(parent), field, torch.nn.Parameter(tensor, requires_grad=False))
                    for name, parts in mlp_groups.items():
                        projections[name] = _load_projection_group(
                            loader, tree, config, name, parts, online_mxfp8=online_mxfp8)
                    for prefix, parts in attention_groups.items():
                        combined = loader.load_linear_group(parts, temporary=True)
                        field = "kv_proj"
                        if len(parts) == 3:
                            heads, dim = config.text["num_attention_heads"], config.text["head_dim"]
                            query, gate = combined[:2 * heads * dim].view(heads, 2, dim, config.hidden).unbind(1)
                            combined = torch.cat((query.reshape(-1, config.hidden), gate.reshape(-1, config.hidden),
                                                  combined[2 * heads * dim:]))
                            del query, gate
                            field = "qgkv_proj"
                        projections[prefix + field] = quantize_bf16_linear_as_mxfp8(combined)
                        del combined
                    head = loader.load_linear("lm_head")
                    head_shape = tuple(head.shape) if isinstance(head, torch.Tensor) else (
                        head.out_features, head.in_features)
                    if head_shape != (config.vocabulary, config.hidden):
                        raise ValueError("Qwen vocabulary projection shape differs from the model")
                    for name, parts in gdn_groups.items():
                        projections[name] = _load_projection_group(
                            loader, tree, config, name, parts, online_mxfp8=online_mxfp8)
                    relay_weights = _load_quokka_relay(loader, relay_names, config)
                else:
                    # Native single-copy EXL3 (TP1/2/4), or BF16 tensor-parallel shards.
                    _load_quokka_shared_tensors(loader, tree, global_config, config, shard.rank, shard.world_size)
                    exl3 = bool(config.is_exl3)
                    fuse_exl3 = exl3 and bool(config.trellis_fused_siblings)
                    if fuse_exl3:
                        from hyperflare_recipes.components.trellis import EXL3MultiLinearWeight
                    for index, kind in enumerate(config.layers):
                        specs = _projection_slices(config, index, kind, shard.world_size, shard.rank)
                        if not fuse_exl3:
                            for name, spec in specs.items():
                                projections[name] = _load_quokka_projection(
                                    loader, tree, config, spec, rank=shard.rank, world_size=shard.world_size, exl3=exl3,
                                )
                        else:
                            prefix = f"layers.{index}."
                            sibling_groups = [
                                (prefix + "mlp.gate_up", (prefix + "mlp.gate_proj", prefix + "mlp.up_proj")),
                            ]
                            if kind == "linear_attention":
                                sibling_groups.append((
                                    prefix + "linear_attn.in_proj_qkvz",
                                    (prefix + "linear_attn.in_proj_qkv", prefix + "linear_attn.in_proj_z"),
                                ))
                            else:
                                sibling_groups.append((
                                    prefix + "self_attn.qkv_proj",
                                    (prefix + "self_attn.q_proj", prefix + "self_attn.k_proj", prefix + "self_attn.v_proj"),
                                ))
                            grouped_names = {
                                member for _, members in sibling_groups for member in members
                            }
                            for name, spec in specs.items():
                                if name not in grouped_names:
                                    projections[name] = _load_quokka_projection(
                                        loader, tree, config, spec, rank=shard.rank, world_size=shard.world_size, exl3=True,
                                    )
                            for fused_name, members in sibling_groups:
                                loaded_parts = [
                                    _load_quokka_projection(
                                        loader, tree, config, specs[m],
                                        rank=shard.rank, world_size=shard.world_size, exl3=True, temporary=True,
                                    )
                                    for m in members
                                ]
                                first = loaded_parts[0]
                                can_fuse_all = all(
                                    p.bits == first.bits
                                    and p.codebook == first.codebook
                                    and p.out_features % 128 == 0
                                    for p in loaded_parts
                                )
                                if can_fuse_all:
                                    projections[fused_name] = EXL3MultiLinearWeight.from_siblings(loaded_parts)
                                    if (
                                        kind == "full_attention"
                                        and index == len(config.layers) - 1
                                        and len(loaded_parts) == 3
                                    ):
                                        projections[prefix + "self_attn.kv_proj"] = (
                                            projections[fused_name].slice_siblings(1, 3)
                                        )
                                elif (
                                    len(loaded_parts) == 3
                                    and loaded_parts[1].bits == loaded_parts[2].bits
                                    and loaded_parts[1].codebook == loaded_parts[2].codebook
                                    and loaded_parts[1].out_features % 128 == 0
                                    and loaded_parts[2].out_features % 128 == 0
                                ):
                                    projections[members[0]] = loaded_parts[0].to_persistent()
                                    projections[prefix + "self_attn.kv_proj"] = EXL3MultiLinearWeight.from_siblings(
                                        loaded_parts[1:]
                                    )
                                else:
                                    for m, p in zip(members, loaded_parts, strict=True):
                                        projections[m] = p.to_persistent()
                                del loaded_parts
                        if kind == "linear_attention":
                            # in_proj_b/a stay unquantized BF16 and are grouped in (b, a) order.
                            ba_parts = tuple(
                                config.text_prefix + f".layers.{index}.linear_attn.in_proj_{field}"
                                for field in ("b", "a")
                            )
                            sources = getattr(loader, "_sources", None)
                            if isinstance(sources, dict):
                                for field, part in zip(("b", "a"), ba_parts, strict=True):
                                    tensor = sources.get(part + ".weight")
                                    if isinstance(tensor, torch.Tensor) and tensor.dtype != torch.bfloat16:
                                        raise ValueError(
                                            f"{part}.weight: Matilda Quokka in_proj_{field} must be BF16, "
                                            f"got {tensor.dtype}"
                                        )
                            local_rows = config.text["linear_num_value_heads"]
                            if shard.world_size > 1:
                                global_rows = global_config.text["linear_num_value_heads"]
                                if global_rows % shard.world_size:
                                    raise ValueError("Matilda Quokka in_proj_b/a rows are not divisible by TP")
                                start = shard.rank * local_rows
                                ranges = ((start, start + local_rows), (start, start + local_rows))
                            else:
                                ranges = None
                            projections[f"layers.{index}.linear_attn.in_proj_ba"] = _load_projection_group(
                                loader, tree, config, f"layers.{index}.linear_attn.in_proj_ba",
                                ba_parts, online_mxfp8=False, row_ranges=ranges,
                            )
                    if exl3 or shard.world_size > 1:
                        head = _load_quokka_sharded_head(loader, config, shard.rank, shard.world_size)
                    else:
                        head = loader.load_linear("lm_head")
                        head_shape = tuple(head.shape) if isinstance(head, torch.Tensor) else (
                            head.out_features, head.in_features)
                        if head_shape != (config.vocabulary, config.hidden):
                            raise ValueError("Qwen vocabulary projection shape differs from the model")
                    relay_weights = _load_quokka_relay(loader, relay_names, config)
            vision_weights = _load_quokka_vision(manifest, config, device, progress, vision=vision)
            draft = None
            if mtp:
                from hyperflare_recipes.components.dflash2_weights import DraftWeights
                draft = DraftWeights.load(
                    draft_snapshot,
                    config.draft,
                    device,
                    shard,
                    progress=progress,
                    online_mxfp8=online_mxfp8,
                )
            return cls(config, tree, projections, head, allocated_tensor_bytes(device) - before,
                       shard=shard, draft=draft, vision=vision_weights, relay=relay_weights)

        # Stock Qwen3.8-27B dense BF16/NVFP4 path.
        config = global_config
        if draft_head_quantization is not None and "lm_head" in config.quantization:
            raise ValueError("draft head conversion requires BF16 checkpoint vocabulary weights")
        if mtp:
            from .draft_config import load as load_draft_config
            config = replace(config, draft=load_draft_config(draft_snapshot, config))
        tree = canonical_tree(Qwen3_5TextModel, Qwen3_5TextConfig.from_dict(config.text))
        text_prefix = config.text_prefix
        prefix_dot = text_prefix + "."
        projections = {}
        before = allocated_tensor_bytes(device)
        with DirectWeightLoader(manifest, device, prefixes=(prefix_dot, "lm_head."),
                                progress=progress) as loader:
            mlp_groups = _mlp_projection_groups(config, loader)
            attention_groups = {
                f"layers.{index}.self_attn.": tuple(prefix_dot + f"layers.{index}.self_attn." + field
                                                  for field in ("k_proj", "v_proj"))
                for index, layer in enumerate(tree.layers)
                if online_mxfp8 and layer.block_type == "full_attention"
                and all(loader.linear_format(prefix_dot + f"layers.{index}.self_attn." + field) == "bfloat16"
                        for field in ("k_proj", "v_proj"))
            }
            attention_groups = {
                prefix: ((prefix_dot + prefix + "q_proj", *parts)
                         if loader.linear_format(prefix_dot + prefix + "q_proj") == "bfloat16" else parts)
                for prefix, parts in attention_groups.items()
            }
            attention_names = {part.removeprefix(prefix_dot) + ".weight"
                               for parts in attention_groups.values() for part in parts}
            gdn_groups = _gdn_projection_groups(config, loader)
            grouped_names = {
                part.removeprefix(prefix_dot) + ".weight": part
                for groups in (mlp_groups, gdn_groups) for parts in groups.values() for part in parts
            }
            for name, parameter in tree.named_parameters():
                if name in grouped_names:
                    part = grouped_names[name]
                    stored = manifest.tensors[part + ".weight"].shape
                    fmt = loader.linear_format(part)
                    if fmt in ("iq2_xxs", "q8_0"):
                        from b12x.quantization import block_codec

                        codec = block_codec(fmt)
                        logical = ((stored[0], stored[1] * codec.block_weights)
                                   if len(stored) == 3 and stored[2] == codec.block_bytes else None)
                    else:
                        logical = ((stored[0], stored[1] * (2 if fmt in ("nvfp4", "mxfp4") else 1))
                                   if len(stored) == 2 else None)
                    if logical != tuple(parameter.shape):
                        raise ValueError(f"{part}: checkpoint projection shape differs from the model")
                    continue
                if name in attention_names:
                    if tuple(manifest.tensors[prefix_dot + name].shape) != tuple(parameter.shape):
                        raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                    continue
                prefix = prefix_dot + name.removesuffix(".weight")
                if name.endswith(".weight") and prefix in config.quantization:
                    weight = loader.load_linear(prefix)
                    packed = weight.packed if isinstance(weight, TensorFP8Weight) else weight
                    if (packed.out_features, packed.in_features) != tuple(parameter.shape):
                        raise ValueError(f"{prefix}: checkpoint projection shape differs from the model")
                    projections[name.removesuffix(".weight")] = weight
                    continue
                parent, _, field = name.rpartition(".")
                convert = (online_mxfp8 and field == "weight"
                           and isinstance(tree.get_submodule(parent), torch.nn.Linear)
                           and manifest.tensors[prefix_dot + name].dtype == "BF16")
                tensor = loader.load_tensor(prefix_dot + name, temporary=convert)
                if tensor.shape != parameter.shape:
                    raise ValueError(f"{name}: checkpoint parameter shape differs from the model")
                if field == "weight" and isinstance(tree.get_submodule(parent), torch.nn.Linear):
                    convert = online_mxfp8 and tensor.dtype == torch.bfloat16
                    projections[parent] = quantize_bf16_linear_as_mxfp8(tensor) if convert else tensor
                    if convert:
                        continue
                setattr(tree.get_submodule(parent), field, torch.nn.Parameter(tensor, requires_grad=False))
            for name, parts in mlp_groups.items():
                projections[name] = _load_projection_group(
                    loader, tree, config, name, parts, online_mxfp8=online_mxfp8)
            for prefix, parts in attention_groups.items():
                combined = loader.load_linear_group(parts, temporary=True)
                field = "kv_proj"
                if len(parts) == 3:
                    heads, dim = config.text["num_attention_heads"], config.text["head_dim"]
                    query, gate = combined[:2 * heads * dim].view(heads, 2, dim, config.hidden).unbind(1)
                    combined = torch.cat((query.reshape(-1, config.hidden), gate.reshape(-1, config.hidden),
                                          combined[2 * heads * dim:]))
                    del query, gate
                    field = "qgkv_proj"
                projections[prefix + field] = quantize_bf16_linear_as_mxfp8(combined)
                del combined
            head = loader.load_linear("lm_head")
            head_shape = tuple(head.shape) if isinstance(head, torch.Tensor) else (
                head.out_features, head.in_features)
            if head_shape != (config.vocabulary, config.hidden):
                raise ValueError("Qwen vocabulary projection shape differs from the model")
            for name, parts in gdn_groups.items():
                projections[name] = _load_projection_group(
                    loader, tree, config, name, parts, online_mxfp8=online_mxfp8)
        vision_weights = None
        if vision:
            if not any(name.startswith("model.visual.") for name in manifest.tensors):
                raise ValueError("image slots requested but the checkpoint has no model.visual.* weights")
            from transformers import Qwen3_5VisionConfig, Qwen3_5VisionModel
            from hyperflare_recipes.recipes.qwen38.vision import VisionWeights

            with torch.device("meta"):
                module = Qwen3_5VisionModel(Qwen3_5VisionConfig.from_dict(config.vision))
            module.eval().requires_grad_(False)
            with DirectWeightLoader(manifest, device, prefixes=("model.visual.",),
                                    progress=progress) as loader:
                vision_weights = VisionWeights.load(module, loader)
        draft = None
        draft_head = None
        if mtp:
            from hyperflare_recipes.components.dflash2_weights import DraftWeights
            draft = DraftWeights.load(draft_snapshot, config.draft, device, TensorParallelShard(0, 1),
                                      progress=progress, online_mxfp8=online_mxfp8)
            if draft_head_quantization is not None:
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

                if not isinstance(head, torch.Tensor) or head.dtype != torch.bfloat16:
                    raise ValueError("draft head conversion requires BF16 checkpoint vocabulary weights")
                converters = {"mxfp8": mxfp8_draft_head, "nvfp4": nvfp4_draft_head}
                draft_head = converters[draft_head_quantization](head)
        return cls(config, tree, projections, head, allocated_tensor_bytes(device) - before,
                   draft=draft, draft_head=draft_head, vision=vision_weights)
