# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct Step-5 transfers, packed projections, and load-time weight conversion."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import cached_property
import os

import torch

from hyperflare_recipes.components.sm89 import is_sm89
from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    GroupedLinearWeights,
    MLPWeights,
    _aligned_range,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.packed_host_weights import PackedHostWeights
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_empty

from .config import ModelConfig
from ignition.preparation.rebuild_manifest import weight_container


ELASTIC_BAND_QUANTUM = 16
CUDA_VMM_GRANULARITY_BYTES = 2 << 20


def normalize_elastic_min_slots(min_slots: int | None, *, num_experts: int = 352) -> int | None:
    """Validate ``elastic_min_slots`` for Step-5's VMM-aliased elastic GPU LRU expert cache.

    Active elastic floors must satisfy ``num_experts // 2 <= min_slots < num_experts`` and
    ``(num_experts - min_slots) % 16 == 0`` so every yielded band (and pinned base) is an
    exact 2 MiB CUDA VMM multiple on Step-5 TP8 NVFP4-CSF (16 experts = 12 MiB W13 + 6 MiB W2).
    """
    if min_slots is None:
        return None
    if type(min_slots) is not int:
        raise ValueError("Step-5 elastic_min_slots must be an integer or None")
    lower = num_experts // 2
    if not lower <= min_slots < num_experts or (num_experts - min_slots) % ELASTIC_BAND_QUANTUM != 0:
        raise ValueError(
            f"Step-5 elastic_min_slots must be in [{lower}, {num_experts}) with "
            f"({num_experts} - min_slots) % {ELASTIC_BAND_QUANTUM} == 0, got {min_slots}"
        )
    return min_slots


def prefer_elastic_expert_cache(*, num_experts: int = 352) -> int | None:
    """Opt-in Step-5 VMM-aliased elastic GPU LRU expert cache (``FLARE_STEP5_ELASTIC_LRU=1``).

    Returns validated ``min_slots`` (default ``176`` via ``FLARE_ELASTIC_MIN_SLOTS``) when
    enabled, or ``None`` when disabled (default ``0``).
    """
    raw = os.environ.get("FLARE_STEP5_ELASTIC_LRU", "").strip().lower()
    if raw in ("", "0", "false", "off", "no"):
        return None
    if raw not in ("1", "true", "on", "yes"):
        raise ValueError(f"FLARE_STEP5_ELASTIC_LRU must be 0 or 1, got {raw!r}")
    raw_min = os.environ.get("FLARE_ELASTIC_MIN_SLOTS", "").strip()
    min_slots = int(raw_min) if raw_min else num_experts // 2
    return normalize_elastic_min_slots(min_slots, num_experts=num_experts)


def normalize_expert_cache_slots(
    slots: int | None,
    *,
    num_experts: int = 352,
    elastic_min_slots: int | None = None,
) -> int | None:
    """Validate and normalize ``expert_cache_slots`` for Step-5's GPU LRU expert cache.

    When ``elastic_min_slots`` is ``None`` (static mode), ``None`` and ``num_experts`` (352)
    both disable caching (all experts resident in VRAM), and active cache sizes must satisfy
    ``num_experts // 2 <= slots < num_experts`` so the bounce overflow pool
    (``num_experts - slots``) fits within the primary slot count.

    When ``elastic_min_slots`` is set (elastic VMM mode), the LRU cache is enabled with
    ``num_slots = num_experts`` (352) and ``min_active_slots = elastic_min_slots``; ``slots``
    must be ``None`` or ``num_experts``.
    """
    resolved_min = normalize_elastic_min_slots(elastic_min_slots, num_experts=num_experts)
    if resolved_min is not None:
        if slots is None or (type(slots) is int and slots == num_experts):
            return num_experts
        raise ValueError(
            f"Step-5 elastic LRU requires expert_cache_slots={num_experts} or None, got {slots}"
        )
    if slots is None:
        return None
    if type(slots) is not int:
        raise ValueError("Step-5 expert_cache_slots must be an integer or None")
    if slots == num_experts:
        return None
    min_slots = num_experts // 2
    if not min_slots <= slots < num_experts:
        raise ValueError(
            f"Step-5 expert_cache_slots must be in [{min_slots}, {num_experts}] or None, got {slots}"
        )
    return slots


def prefer_online_mxfp8(device, world_size: int) -> bool:
    """Use load-time MXFP8 on attention/MLP/MTP dense weights on SM89 TP8."""
    raw = os.environ.get("FLARE_SM89_STEP5_ONLINE_MXFP8", "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    return is_sm89(device) and int(world_size) == 8


def prefer_sm89_w4a8_moe(device) -> bool:
    """Opt-in SM89 native W4A8 NVFP4 MoE path (default off: W4A16 fused wins on Step-5 E=352, I=192)."""
    if not is_sm89(device):
        return False
    raw = os.environ.get("FLARE_SM89_STEP5_W4A8_MOE", "").strip().lower()
    return raw in ("1", "true", "on", "yes")


@weight_container(('qkvg', 'output', 'q_norm', 'k_norm', 'input_norm', 'post_attention_norm', 'mlp', 'router', 'correction', 'experts', 'indexer'))
@dataclass(frozen=True)
class LayerWeights:
    qkvg: object
    output: object
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights
    router: torch.Tensor | None
    correction: torch.Tensor | None
    experts: object | None
    indexer: dict | None


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: object | None = None
    vision: object | None = None
    scale_scratch: tuple[torch.Tensor, ...] = ()
    expert_cache_slots: int | None = None
    host_weights: object | None = None
    bounce_workspace: object | None = None
    mapped_host_bytes: int = 0
    elastic_min_slots: int | None = None

    def reset_expert_caches_for_export(self) -> None:
        """Reset all GPU LRU metadata tables to cold-boot ``-1 / 0`` state before export."""
        from hyperflare_recipes.components.moe import CachedRoutedExpertWeights

        for layer in self.layers:
            if isinstance(layer.experts, CachedRoutedExpertWeights):
                state = layer.experts.cache_state
                state.reset(zero_weights=False)
                active_slots = getattr(state, "active_slots", None)
                if active_slots is not None:
                    active_slots.fill_(state.num_slots)
        if self.bounce_workspace is not None:
            self.bounce_workspace.reset()
            bounce_has_work = getattr(self.bounce_workspace, "bounce_has_work", None)
            if bounce_has_work is not None:
                bounce_has_work.zero_()

    def expert_cache_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return ``(address, nbytes)`` zero-elision ranges for mutable cache slots and host tails."""
        from hyperflare_recipes.components.moe import CachedRoutedExpertWeights

        vram_buffers = []
        for layer in self.layers:
            if isinstance(layer.experts, CachedRoutedExpertWeights):
                state = layer.experts.cache_state
                vram_buffers.extend((state.vram_w13, state.vram_w2))
        if self.bounce_workspace is not None:
            vram_buffers.extend((self.bounce_workspace.bounce_w13, self.bounce_workspace.bounce_w2))
        ranges = list(storage_ranges(vram_buffers))
        if self.host_weights is not None:
            ranges.extend(
                (start, end - start)
                for start, end in self.host_weights.inactive_ranges()
                if end > start
            )
        return tuple(ranges)

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, mtp=True,
             expert_scale_compression=None, online_mxfp8=None, core_storage=None,
             expert_cache_slots=None, elastic_min_slots=None):
        before = allocated_tensor_bytes(device)
        loading = nullcontext if core_storage is None else core_storage.transient
        if online_mxfp8 is None:
            online_mxfp8 = prefer_online_mxfp8(device, shard.world_size)
        # Reuse conversion buffers across layers before retiring the loading pool.
        with loading(), Step5WeightLoader(manifest, device, shard=shard, progress=progress, mtp=mtp,
                                         expert_scale_compression=expert_scale_compression,
                                         online_mxfp8=online_mxfp8,
                                         expert_cache_slots=expert_cache_slots,
                                         elastic_min_slots=elastic_min_slots,
                                         core_storage=core_storage) as loader:
            config = loader.config
            scale_scratch = loader.scale_scratch
            first, last = shard.partition(config.hidden)
            embedding = loader.load_tensor("model.embed_tokens.weight", extent=(slice(None), slice(first, last)))
            norm = loader.norm("model.norm.weight", config.hidden)
            head = loader.head("lm_head.weight")
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
            draft = tuple(loader.load_predictor(i) for i in range(config.text["num_nextn_predict_layers"])) if mtp else None
            from .vision_weights import VisionWeights
            vision = VisionWeights.load(loader)
            if loader.host_weights is not None:
                loader.host_weights.freeze()
            loader._full_load_scale_scratch = None
            resolved_slots = loader.expert_cache_slots
            resolved_elastic_min = loader.elastic_min_slots
            host_weights = loader.host_weights
            bounce_workspace = loader.bounce_workspace
            mapped_host_bytes = 0 if host_weights is None else host_weights.used_bytes
        return cls(config, shard, embedding, norm, head, layers, allocated_tensor_bytes(device) - before,
                   draft, vision, scale_scratch, resolved_slots, host_weights, bounce_workspace, mapped_host_bytes,
                   resolved_elastic_min)


class Step5WeightLoader(DirectWeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None, mtp=True,
                 expert_scale_compression=None, online_mxfp8=False,
                 expert_cache_slots=None, elastic_min_slots=None, core_storage=None):
        super().__init__(manifest, device, progress=progress, prefixes=prefixes)
        self.config, self.shard = ModelConfig.load(manifest.snapshot), shard
        self.mtp = mtp
        self.online_mxfp8 = bool(online_mxfp8)
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("Step-5 expert scale compression must be None or 'csf'")
        self.expert_scale_compression = expert_scale_compression
        self.config.validate_shard(shard)
        num_experts = self.config.text["moe_num_experts"]
        self.elastic_min_slots = normalize_elastic_min_slots(
            elastic_min_slots, num_experts=num_experts
        )
        self.expert_cache_slots = normalize_expert_cache_slots(
            expert_cache_slots,
            num_experts=num_experts,
            elastic_min_slots=self.elastic_min_slots,
        )
        if self.expert_cache_slots is not None:
            if self.expert_scale_compression != "csf":
                raise ValueError("Step-5 GPU LRU expert cache requires expert_scale_compression='csf'")
            if prefer_sm89_w4a8_moe(device):
                raise ValueError("Step-5 GPU LRU expert cache requires W4A16 (incompatible with FLARE_SM89_STEP5_W4A8_MOE=1)")
        self.core_storage = core_storage
        self.host_weights = (
            PackedHostWeights(core_storage, alignment=4096, name_prefix="step5-experts")
            if self.expert_cache_slots is not None and core_storage is not None
            else None
        )
        self.bounce_workspace = None
        self._full_load_scale_scratch = None

    @cached_property
    def scale_scratch(self):
        if self.expert_scale_compression is None:
            return ()
        c = self.config.text
        first, last = self.shard.partition(c["moe_intermediate_size"], alignment=32)
        local = last - first
        padded = local if (is_sm89(self.device) and local % 64 == 0) else (local + 127) // 128 * 128
        count = getattr(self, "expert_cache_slots", None) or c["moe_num_experts"]
        # Routed layers run serially; A4, A8 and padded A16 layouts share these allocations.
        return tuple(persistent_empty(shape, dtype=torch.float8_e4m3fn, device=self.device)
            for shape in ((count, 2 * padded, c["hidden_size"] // 16),
                          (count, c["hidden_size"], padded // 16)))

    def expert_scale_scratch(self, intermediate):
        if not self.scale_scratch:
            return None
        c = self.config.text
        count = getattr(self, "expert_cache_slots", None) or c["moe_num_experts"]
        shapes = ((count, (2 * intermediate + 127) // 128 * 128, c["hidden_size"] // 16),
                  (count, c["hidden_size"], (intermediate // 16 + 3) // 4 * 4))
        return tuple(buffer.flatten()[:slots * rows * columns].view(slots, rows, columns)
                     for buffer, (slots, rows, columns) in zip(self.scale_scratch, shapes, strict=True))

    def _load_scale_scratch(self, intermediate):
        if getattr(self, "expert_cache_slots", None) is None:
            return self.expert_scale_scratch(intermediate)
        if self.expert_scale_compression is None:
            return None
        c = self.config.text
        count = c["moe_num_experts"]
        shapes = ((count, (2 * intermediate + 127) // 128 * 128, c["hidden_size"] // 16),
                  (count, c["hidden_size"], (intermediate // 16 + 3) // 4 * 4))
        if self._full_load_scale_scratch is None:
            first, last = self.shard.partition(c["moe_intermediate_size"], alignment=32)
            local = last - first
            padded = local if (is_sm89(self.device) and local % 64 == 0) else (local + 127) // 128 * 128
            self._full_load_scale_scratch = tuple(
                torch.empty(shape, dtype=torch.float8_e4m3fn, device=self.device)
                for shape in ((count, 2 * padded, c["hidden_size"] // 16),
                              (count, c["hidden_size"], padded // 16))
            )
        return tuple(buffer.flatten()[:slots * rows * columns].view(slots, rows, columns)
                     for buffer, (slots, rows, columns) in zip(self._full_load_scale_scratch, shapes, strict=True))

    def _selected_names(self):
        def selected(name):
            if name.startswith(("vision_model.", "vit_large_projector.")):
                return True
            if name in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
                return True
            parts = name.split(".")
            total = self.config.layers + (self.config.text["num_nextn_predict_layers"] if self.mtp else 0)
            return (parts[:2] == ["model", "layers"] and int(parts[2]) < total
                    and not name.endswith(".ssmax_s"))
        return {name for name in super()._selected_names() if selected(name)}

    @cached_property
    def quantization(self):
        return {name.removesuffix(".weight"): {"quant_algo": "NVFP4", "group_size": 16}
                for name in self._sources if name.endswith(".weight")
                and self.config.projection_format(name.removesuffix(".weight")) == "nvfp4"}

    def norm(self, name, width):
        source = self._sources[name]
        if source.shape != (width,) or source.dtype != torch.float32:
            raise ValueError(f"{name}: expected a {width}-element FP32 normalization parameter")
        return self.load_tensor(name)

    def head(self, name, *, temporary=False):
        source = self._sources[name]
        if source.dtype != torch.bfloat16 or source.shape != (self.config.vocabulary, self.config.hidden):
            raise ValueError(f"{name}: expected the checkpoint's BF16 vocabulary projection")
        first, last, width = self.config.vocabulary_partition(self.shard)
        alloc = torch.empty if temporary else persistent_empty
        output = alloc((width, self.config.hidden), dtype=torch.bfloat16, device=self.device)
        if last - first < width:
            output[last - first:].zero_()
        self._copy(output[:last-first], source[first:last])
        self._session.flush()
        return output

    def load_predictor(self, index):
        layer = self.config.layers + index
        prefix = f"model.layers.{layer}"
        if self.online_mxfp8:
            projection = quantize_bf16_linear_as_mxfp8(self.load_linear_group((prefix + ".eh_proj",), temporary=True))
            draft_head_mode = os.environ.get("FLARE_SM89_STEP5_DRAFT_HEAD", "mxfp8").strip().lower()
            raw_head = self.head(prefix + ".transformer.shared_head.output.weight", temporary=True)
            if draft_head_mode == "nvfp4":
                head = nvfp4_draft_head(raw_head)
            elif draft_head_mode == "mxfp8":
                head = mxfp8_draft_head(raw_head)
            else:
                head = self.head(prefix + ".transformer.shared_head.output.weight")
            del raw_head
        else:
            projection = self.load_linear(prefix + ".eh_proj")
            head = self.head(prefix + ".transformer.shared_head.output.weight")
        return {"layer": self.load_layer(layer),
            "enorm": self.norm(prefix + ".enorm.weight", self.config.hidden),
            "hnorm": self.norm(prefix + ".hnorm.weight", self.config.hidden),
            "projection": projection,
            "norm": self.norm(prefix + ".transformer.shared_head.norm.weight", self.config.hidden),
            "head": head}

    def load_linear_group(self, prefixes, *, row_ranges=None, column_range=None, temporary=False):
        prefixes = tuple(prefixes)
        formats = {self.config.projection_format(p) for p in prefixes}
        if formats != {"bf16"}:
            return super().load_linear_group(prefixes, row_ranges=row_ranges, column_range=column_range)
        ranges = (None,) * len(prefixes) if row_ranges is None else row_ranges
        views = []
        for prefix, rows in zip(prefixes, ranges, strict=True):
            source = self._sources[prefix + ".weight"]
            # The indexer's head-weight GEMM explicitly rounds its FP32 parameter to BF16.
            expected = torch.float32 if prefix.endswith(".sparse_indexer_w") else torch.bfloat16
            if source.ndim != 2 or source.dtype != expected:
                raise ValueError(f"{prefix}: projection storage disagrees with checkpoint metadata")
            r0, r1 = _aligned_range(rows, source.shape[0], 1)
            c0, c1 = _aligned_range(column_range, source.shape[1], 1)
            views.append(source[r0:r1, c0:c1])
        alloc = torch.empty if temporary else persistent_empty
        output = alloc((sum(v.shape[0] for v in views), views[0].shape[1]),
                       dtype=torch.bfloat16, device=self.device)
        offset = 0
        for source in views:
            self._copy(output[offset:offset + source.shape[0]], source)
            offset += source.shape[0]
        self._session.flush()
        return output

    def mlp(self, prefix, intermediate):
        interval = self.shard.partition(intermediate, alignment=32)
        gate_up = self.load_linear_group((prefix + ".gate_proj", prefix + ".up_proj"),
                                        row_ranges=(interval, interval), temporary=True)
        if isinstance(gate_up, torch.Tensor):
            gate_up = quantize_bf16_linear_as_mxfp8(gate_up)
        if self.online_mxfp8 and self.config.projection_format(prefix + ".down_proj") == "bf16":
            down = quantize_bf16_linear_as_mxfp8(
                self.load_linear_group((prefix + ".down_proj",), column_range=interval, temporary=True))
        else:
            down = self.load_linear(prefix + ".down_proj", columns=interval)
        return MLPWeights(gate_up, down)

    def load_layer(self, layer):
        c, shard = self.config.text, self.shard
        prefix = f"model.layers.{layer}"
        a = self.config.attention(layer)
        q0, q1 = shard.partition(a.heads)
        k0, k1 = shard.replicated_partition(a.kv_heads)
        attention = prefix + ".self_attn"
        rows = ((q0 * a.dimension, q1 * a.dimension), (k0 * a.dimension, k1 * a.dimension),
                (k0 * a.dimension, k1 * a.dimension), (q0, q1))
        projections = tuple(attention + "." + p + "_proj" for p in ("q", "k", "v"))
        projection_rows = rows[:3]
        if self.online_mxfp8 and self.config.projection_format(attention + ".o_proj") == "bf16":
            output = quantize_bf16_linear_as_mxfp8(
                self.load_linear_group((attention + ".o_proj",), column_range=rows[0], temporary=True))
        else:
            output = self.load_linear(attention + ".o_proj", columns=rows[0])
        indexer = None
        if a.window < 0:
            sparse = self.config.sparse
            dim = sparse["proxy_dim"]
            per_group = sparse["sparse_indexer_num_heads"] // sparse["num_provider_groups"]
            h0, h1 = k0 * per_group, k1 * per_group
            projections += tuple(attention + ".sparse_indexer_" + p for p in ("q", "k", "z"))
            projection_rows += ((h0 * dim, h1 * dim), None, None)
            mxfp8_count = 6
            projections += (attention + ".g_proj", attention + ".sparse_indexer_w")
            projection_rows += (rows[3], (h0, h1))
            indexer = {
                "q_norm": persistent_copy(self.norm(attention + ".sparse_indexer_q_norm.weight", dim).bfloat16()),
                "k_norm": persistent_copy(self.norm(attention + ".sparse_indexer_k_norm.weight", dim).bfloat16()),
                "k_bias": persistent_copy(self.norm(attention + ".sparse_indexer_k_norm.bias", dim).bfloat16()),
            }
        else:
            mxfp8_count = 3
            projections += (attention + ".g_proj",)
            projection_rows += (rows[3],)
        if self.online_mxfp8 and all(self.config.projection_format(p) == "bf16" for p in projections[:mxfp8_count]):
            qkv_raw = self.load_linear_group(projections[:mxfp8_count], row_ranges=projection_rows[:mxfp8_count], temporary=True)
            qkv_width = qkv_raw.shape[0]
            qkv_mxfp8 = quantize_bf16_linear_as_mxfp8(qkv_raw)
            del qkv_raw
            rest_bf16 = self.load_linear_group(projections[mxfp8_count:], row_ranges=projection_rows[mxfp8_count:])
            qkvg = GroupedLinearWeights((qkv_mxfp8, rest_bf16), (qkv_width, rest_bf16.shape[0]))
        else:
            qkvg = self.load_linear_group(projections, row_ranges=projection_rows)
        routed = layer in c["moe_layer_list"]
        mlp = self.mlp(prefix + (".share_expert" if routed else ".mlp"),
                       c["share_expert_dim"] if routed else c["intermediate_size"])
        router = correction = experts = None
        if routed:
            router = self.load_linear(prefix + ".moe.gate")
            correction = self.norm(prefix + ".moe.router_bias", c["moe_num_experts"])
            experts = self.load_experts(prefix + ".moe", c["swiglu_limits"][layer], layer=layer)
        return LayerWeights(qkvg, output, self.norm(attention + ".q_norm.weight", a.dimension),
            self.norm(attention + ".k_norm.weight", a.dimension), self.norm(prefix + ".input_layernorm.weight", c["hidden_size"]),
            self.norm(prefix + ".post_attention_layernorm.weight", c["hidden_size"]),
            mlp, router, correction, experts, indexer)

    def _build_cached_experts(self, full_experts, *, num_experts: int, e_slots: int, layer: int | None = None):
        from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
        from b12x.moe import fused_moe as moe
        from b12x.moe._shared.kernels.w4a16.lru_cache import (
            GpuLruBounceWorkspace,
            GpuLruExpertCacheState,
        )
        from b12x.moe.fused_moe._impl import (
            B12XFP4ExpertWeights,
            _PreparedWeightRepresentation,
        )
        from b12x.moe.fused_moe.planning import PreparedExperts
        from hyperflare_recipes.components.moe import CachedRoutedExpertWeights
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        full_impl = full_experts._impl
        full_rep = full_impl.representation
        if full_rep is None or full_rep.quant_mode != "w4a16":
            raise ValueError("GPU LRU expert cache requires prepared W4A16 expert weights")
        full_w4a16 = full_rep.value
        full_csf = full_impl.nvfp4_csf
        if full_csf is None:
            raise ValueError("GPU LRU expert cache requires NVFP4-CSF compressed scales")
        csf_first, csf_second = full_csf.first, full_csf.second
        all_w13_gscale = full_w4a16.w13_global_scale
        all_w2_gscale = full_w4a16.w2_global_scale
        if all_w13_gscale.shape != (num_experts,) or all_w2_gscale.shape != (num_experts,):
            raise ValueError("GPU LRU expert cache requires per-expert FP32 global scales")

        if self.host_weights is not None:
            _, host_w13 = self.host_weights.tensor(full_w4a16.w13, alignment=4096)
            _, host_w2 = self.host_weights.tensor(full_w4a16.w2, alignment=4096)
        else:
            host_w13 = full_w4a16.w13.clone()
            host_w2 = full_w4a16.w2.clone()

        min_active_slots = e_slots if self.elastic_min_slots is None else self.elastic_min_slots
        b_slots = max(num_experts - min_active_slots, 1)
        if self.bounce_workspace is None:
            ws = GpuLruBounceWorkspace.allocate(
                num_experts=num_experts,
                num_bounce_slots=b_slots,
                w13_expert_shape=tuple(int(d) for d in full_w4a16.w13.shape[1:]),
                w2_expert_shape=tuple(int(d) for d in full_w4a16.w2.shape[1:]),
                device=self.device,
                allocate=persistent_empty,
            )
            # Seed bounce slots with experts [0..b_slots-1] so session.tune() runs valid GEMMs
            # and CSF decodes; ModelWeights.reset_expert_caches_for_export() resets to -1/0 after freeze.
            ws.bounce_w13.copy_(full_w4a16.w13[:b_slots])
            ws.bounce_w2.copy_(full_w4a16.w2[:b_slots])
            ws.bounce_w13_gscale.copy_(all_w13_gscale[:b_slots])
            ws.bounce_w2_gscale.copy_(all_w2_gscale[:b_slots])
            arange_b = torch.arange(b_slots, dtype=torch.int32, device=self.device)
            ws.bounce_expert_map.fill_(-1)
            ws.bounce_expert_map[:b_slots].copy_(arange_b)
            ws.bounce_slot_to_expert.copy_(arange_b)
            bounce_has_work = getattr(ws, "bounce_has_work", None)
            if bounce_has_work is not None:
                bounce_has_work.fill_(1)
            for tensor in (
                ws.miss_expert_ids, ws.miss_slot_ids, ws.miss_count, ws.miss_is_bounce,
                ws.bounce_w13, ws.bounce_w2, ws.bounce_w13_gscale, ws.bounce_w2_gscale,
                ws.bounce_expert_map, ws.bounce_slot_to_expert,
            ):
                record_numeric_tensor(tensor)
            if bounce_has_work is not None:
                record_numeric_tensor(bounce_has_work)
            self.bounce_workspace = ws

        vram_w13 = vram_w2 = None
        if self.elastic_min_slots is not None and self.core_storage is not None:
            if layer is None:
                raise ValueError("Elastic GPU LRU expert cache requires an integer layer index")
            w13_slot_bytes = host_w13[0].nbytes
            w2_slot_bytes = host_w2[0].nbytes
            for label, slot_bytes in (("w13", w13_slot_bytes), ("w2", w2_slot_bytes)):
                quantum_bytes = ELASTIC_BAND_QUANTUM * slot_bytes
                base_bytes = self.elastic_min_slots * slot_bytes
                if (
                    quantum_bytes % CUDA_VMM_GRANULARITY_BYTES != 0
                    or base_bytes % CUDA_VMM_GRANULARITY_BYTES != 0
                ):
                    raise ValueError(
                        f"Elastic layer {layer} {label} requires 2 MiB-aligned {ELASTIC_BAND_QUANTUM}-expert "
                        f"bands and base (slot_bytes={slot_bytes}, min_slots={self.elastic_min_slots})"
                    )
            vram_w13 = self.core_storage.device_allocate_named(
                f"elastic-L{layer}-w13", (e_slots, *host_w13.shape[1:]), host_w13.dtype
            )
            vram_w2 = self.core_storage.device_allocate_named(
                f"elastic-L{layer}-w2", (e_slots, *host_w2.shape[1:]), host_w2.dtype
            )

        allocate_kwargs = {}
        if self.elastic_min_slots is not None:
            allocate_kwargs["min_active_slots"] = self.elastic_min_slots
            if vram_w13 is not None:
                allocate_kwargs["vram_w13"] = vram_w13
            if vram_w2 is not None:
                allocate_kwargs["vram_w2"] = vram_w2

        cache_state = GpuLruExpertCacheState.allocate(
            host_w13=host_w13,
            host_w2=host_w2,
            all_w13_gscale=all_w13_gscale,
            all_w2_gscale=all_w2_gscale,
            num_slots=e_slots,
            workspace=self.bounce_workspace,
            allocate_workspace=False,
            allocate_weights=persistent_empty,
            allocate_meta=persistent_empty,
            **allocate_kwargs,
        )
        # Seed VRAM slots [0..e_slots-1] via fast D2D copy from full_w4a16 before freeing it;
        # reset to cold -1/0 state after session.freeze() via reset_expert_caches_for_export().
        cache_state.vram_w13.copy_(full_w4a16.w13[:e_slots])
        cache_state.vram_w2.copy_(full_w4a16.w2[:e_slots])
        cache_state.vram_w13_gscale.copy_(all_w13_gscale[:e_slots])
        cache_state.vram_w2_gscale.copy_(all_w2_gscale[:e_slots])
        arange_e = torch.arange(e_slots, dtype=torch.int32, device=self.device)
        cache_state.expert_to_slot.fill_(-1)
        cache_state.expert_to_slot[:e_slots].copy_(arange_e)
        cache_state.slot_to_expert.copy_(arange_e)
        cache_state.slot_last_used.zero_()
        cache_state.step_counter.zero_()
        active_slots = getattr(cache_state, "active_slots", None)
        if active_slots is not None:
            active_slots.fill_(e_slots)
        for tensor in (
            host_w13, host_w2, all_w13_gscale, all_w2_gscale,
            cache_state.vram_w13, cache_state.vram_w2,
            cache_state.vram_w13_gscale, cache_state.vram_w2_gscale,
            cache_state.expert_to_slot, cache_state.slot_to_expert,
            cache_state.slot_last_used, cache_state.step_counter,
        ):
            record_numeric_tensor(tensor)
        if active_slots is not None:
            record_numeric_tensor(active_slots)

        def make_slot_experts(num_slots, slot_w13, slot_w2, slot_w13_gscale, slot_w2_gscale):
            slot_geometry = replace(full_experts.plan.geometry, num_experts=num_slots)
            slot_plan = moe.plan_weights(
                source=full_experts.plan.source,
                activation=full_experts.plan.activation,
                geometry=slot_geometry,
                constraints=moe.WeightPlanConstraints(scale_compression=full_experts.plan.scale_compression),
            )
            # Inline CSF reads by slot_id directly without slot_to_expert indirection.
            slot_impl_plan = replace(slot_plan._impl, csf_inline_scales=False)
            slot_plan = replace(slot_plan, _impl=slot_impl_plan)

            s13_shape = (num_slots, *full_w4a16.w13_scale.shape[1:])
            s2_shape = (num_slots, *full_w4a16.w2_scale.shape[1:])
            s13_bytes = torch.Size(s13_shape).numel() * full_w4a16.w13_scale.element_size()
            s2_bytes = torch.Size(s2_shape).numel() * full_w4a16.w2_scale.element_size()
            if s13_bytes > self.scale_scratch[0].nbytes or s2_bytes > self.scale_scratch[1].nbytes:
                raise ValueError("Cached expert scale_scratch cannot cover prepared slot scale layout")
            slot_s13 = (
                self.scale_scratch[0].view(torch.uint8).reshape(-1)[:s13_bytes]
                .view(full_w4a16.w13_scale.dtype).view(s13_shape)
            )
            slot_s2 = (
                self.scale_scratch[1].view(torch.uint8).reshape(-1)[:s2_bytes]
                .view(full_w4a16.w2_scale.dtype).view(s2_shape)
            )
            slot_s13.copy_(full_w4a16.w13_scale[:num_slots])
            slot_s2.copy_(full_w4a16.w2_scale[:num_slots])

            slot_w4a16 = replace(
                full_w4a16,
                w13=slot_w13,
                w13_scale=slot_s13,
                w13_global_scale=slot_w13_gscale,
                w2=slot_w2,
                w2_scale=slot_s2,
                w2_global_scale=slot_w2_gscale,
                num_experts=num_slots,
            )
            slot_decoder = Nvfp4CsfDecoder.prepare(
                csf_first, csf_second, slot_s13, slot_s2,
                allocate=persistent_empty,
                slot_to_expert=True,
            )
            a1_gs = (
                full_impl.a1_gscale[:num_slots]
                if full_impl.a1_gscale.ndim > 0 and full_impl.a1_gscale.shape[0] >= num_slots
                else full_impl.a1_gscale
            )
            a2_gs = (
                full_impl.a2_gscale[:num_slots]
                if full_impl.a2_gscale.ndim > 0 and full_impl.a2_gscale.shape[0] >= num_slots
                else full_impl.a2_gscale
            )
            slot_impl = B12XFP4ExpertWeights(
                plan=slot_impl_plan,
                a1_gscale=a1_gs,
                w1_fp4=slot_w13,
                w1_blockscale=slot_s13,
                w1_alphas=slot_w13_gscale,
                a2_gscale=a2_gs,
                w2_fp4=slot_w2,
                w2_blockscale=slot_s2,
                w2_alphas=slot_w2_gscale,
                representation=_PreparedWeightRepresentation(
                    quant_mode=full_rep.quant_mode,
                    layout=full_rep.layout,
                    value=slot_w4a16,
                ),
                immutable_input_scales=full_impl.immutable_input_scales,
                nvfp4_csf=slot_decoder,
                a4_prefill_scales=False,
            )
            return PreparedExperts(plan=slot_plan, _impl=slot_impl)

        vram_experts = make_slot_experts(
            e_slots,
            cache_state.vram_w13,
            cache_state.vram_w2,
            cache_state.vram_w13_gscale,
            cache_state.vram_w2_gscale,
        )
        bounce_experts = make_slot_experts(
            b_slots,
            self.bounce_workspace.bounce_w13,
            self.bounce_workspace.bounce_w2,
            self.bounce_workspace.bounce_w13_gscale,
            self.bounce_workspace.bounce_w2_gscale,
        )
        return CachedRoutedExpertWeights(
            host_w13=host_w13,
            host_w2=host_w2,
            all_w13_gscale=all_w13_gscale,
            all_w2_gscale=all_w2_gscale,
            csf_scales=(csf_first.fixed, csf_second.fixed),
            vram_experts=vram_experts,
            bounce_experts=bounce_experts,
            cache_state=cache_state,
        )

    def load_experts(self, prefix, limit, *, layer: int | None = None):
        if layer is None:
            parts = prefix.split(".")
            if len(parts) >= 3 and parts[:2] == ["model", "layers"] and parts[2].isdigit():
                layer = int(parts[2])
        c = self.config.text
        count = c["moe_num_experts"]
        interval = self.shard.partition(c["moe_intermediate_size"], alignment=32)
        local = interval[1] - interval[0]
        cached = self.expert_cache_slots is not None
        use_sm89_w4a8 = (
            not cached
            and prefer_sm89_w4a8_moe(self.device)
            and c["hidden_size"] % 64 == 0
            and local % 64 == 0
        )
        if self.config.expert_format(prefix) == "bf16":
            padded = local if (is_sm89(self.device) and local % 64 == 0) else (local + 127) // 128 * 128
            prepared = self.load_bf16_experts_as_nvfp4(prefix, num_experts=count,
                hidden_size=c["hidden_size"], intermediate_size=c["moe_intermediate_size"],
                intermediate_range=interval, swiglu_limit=limit, swiglu_clamp_after_silu=True,
                scale_compression=self.expert_scale_compression,
                scale_scratch=self._load_scale_scratch(padded),
                activation_mode="a8" if use_sm89_w4a8 else "a16",
                temporary_weights=cached)
            if not cached:
                return prepared
            result = self._build_cached_experts(
                prepared, num_experts=count, e_slots=self.expert_cache_slots, layer=layer
            )
            del prepared
            return result
        projections = ("up_proj", "gate_proj", "down_proj")
        vectors = {}
        for p in projections:
            for suffix in ("input_scale", "weight_scale_2"):
                value = self._sources[f"{prefix}.{p}.{suffix}"]
                if (value.dtype != torch.float32 or value.shape != (count,)
                        or not bool((torch.isfinite(value) & (value > 0)).all())):
                    raise ValueError(f"{prefix}.{p}.{suffix}: expected positive finite FP32 expert scales")
                vectors[p, suffix] = value
        for suffix in ("input_scale", "weight_scale_2"):
            if not torch.equal(vectors["up_proj", suffix], vectors["gate_proj", suffix]):
                raise ValueError(f"{prefix}: gate/up {suffix} differ; NVFP4 fusion would change calibration")
        aliases = []
        prefixes = tuple(f"{prefix}.experts.{i}" for i in range(count))
        try:
            for p in projections:
                for suffix in ("weight", "weight_scale", "weight_scale_2"):
                    value = self._sources[f"{prefix}.{p}.{suffix}"]
                    if value.shape[0] != count:
                        raise ValueError(f"{prefix}.{p}.{suffix}: wrong expert count")
                    for i, target in enumerate(prefixes):
                        name = f"{target}.{p}.{suffix}"
                        self._sources[name] = value[i]
                        aliases.append(name)
            expert_mode = "a16" if cached else (("a8" if use_sm89_w4a8 else "a16") if is_sm89(self.device) else "a4")
            prepared = self.load_fp4_experts(prefixes, hidden_size=c["hidden_size"],
                intermediate_size=c["moe_intermediate_size"],
                intermediate_range=interval,
                format="nvfp4", activation_mode=expert_mode,
                swiglu_limit=limit, swiglu_clamp_after_silu=True,
                scale_compression=self.expert_scale_compression,
                scale_scratch=self._load_scale_scratch(local),
                scale_vectors=(
                    (vectors["up_proj", "weight_scale_2"], vectors["down_proj", "weight_scale_2"],
                     vectors["up_proj", "input_scale"].reciprocal(), vectors["down_proj", "input_scale"].reciprocal())
                    if expert_mode == "a4" else None),
                temporary_weights=cached)
            if not cached:
                return prepared
            result = self._build_cached_experts(
                prepared, num_experts=count, e_slots=self.expert_cache_slots, layer=layer
            )
            del prepared
            return result
        finally:
            for name in aliases:
                del self._sources[name]
