# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native FP8/MXFP4 checkpoint transfers and tensor-parallel partitions."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import partial
from pathlib import Path
import sys

import torch

from hyperflare_recipes.components.weights import (
    MLPWeights,
    SharedColumnReads,
    fp4_down_staging_bytes,
    transient_storage_context,
)
from hyperflare_recipes.components.block_fp8_weights import BlockFP8WeightLoader
from hyperflare_recipes.components.dense_epilogues import should_pack_unpadded_k64
from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.vocabulary import (
    MXFP4GroupedOutputWeight,
    certified_head_bounds,
    mxfp4_draft_head,
    mxfp4_draft_projection,
    mxfp4_draft_wo_output,
    mxfp8_draft_head,
    nvfp4_draft_head,
)
from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight, fp8_markov_head
from hyperflare_recipes.components.split_draft import load_confidence_mlp_sidecar
from ignition.preparation.persistent import active_core_storage, persistent_copy, allocated_tensor_bytes
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig, row_shard_attention_encoder_layers
from .solospec_weights import (
    GlobalKVTapWeights,
    STAGE1_GLOBAL_KV_TAP_SPECS,
    STAGE1_MERGED_MTP_MODULES,
    STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS,
    load_verified_stage1_snapshot,
)
from .steering import SteeringSidecar
from ignition.preparation.rebuild_manifest import (
    CONTAINER_FIELDS,
    Opaque,
    PartitionPart,
    Partitioned,
    Replicated,
    annotate_partition,
    partition_dim0,
    partition_dim1,
    weight_container,
)

_UNSET = object()


def _park_on_host(host_allocator, name, tensor):
    """Copy a loaded device tensor into device-visible mapped host memory."""
    region = host_allocator(name, tuple(tensor.shape), tensor.dtype).device_view
    region.copy_(tensor)
    return region


def bypasses_backbone_scale_compression(
    *,
    offload_enabled: bool = False,
    share_expert_slabs: bool = False,
    lcm_shards: int | None = None,
    trellismx: bool = False,
) -> bool:
    """True when backbone routed experts bypass CSF scale compression and load native scales."""
    if trellismx or offload_enabled:
        return True
    is_canonical_lcm = lcm_shards is not None and int(lcm_shards) > 1
    return bool(share_expert_slabs and not is_canonical_lcm)


def effective_backbone_scale_compression(
    expert_scale_compression: str | None,
    *,
    offload_enabled: bool = False,
    share_expert_slabs: bool = False,
    lcm_shards: int | None = None,
    trellismx: bool = False,
) -> str | None:
    """Return the effective backbone routed-expert scale compression encoding."""
    if bypasses_backbone_scale_compression(
        offload_enabled=offload_enabled,
        share_expert_slabs=share_expert_slabs,
        lcm_shards=lcm_shards,
        trellismx=trellismx,
    ):
        return None
    return expert_scale_compression


@weight_container(('router', 'correction', 'experts', 'expert_trellis', 'shared', 'vision_correction'))
@dataclass(frozen=True)
class ExpertWeights:
    router: torch.Tensor
    correction: torch.Tensor
    experts: object
    shared: MLPWeights
    vision_correction: torch.Tensor | None = None
    expert_trellis: object = None


@weight_container(('attention', 'experts', 'residual', 'engram'))
@dataclass(frozen=True)
class LayerWeights:
    attention: dict
    experts: ExpertWeights
    residual: dict
    engram: dict | None


def main_projection_partition(hidden_size: int, shard, *, block_size: int = 32):
    """Return this rank's output-row slice for ``mtp.0.main_proj``, or ``None`` if replicated.

    Sharding output rows along ``dim=0`` keeps each rank's full ``K`` reduction intact so a
    subsequent column ``AllGather`` reproduces the replicated BF16 output bit-for-bit (0 ULP)
    while reducing per-rank weight storage and bandwidth by ``world_size``. Sharding requires
    ``world_size > 1`` and 64-column-aligned rank slices matching ``create_all_gather_runtime``
    and checkpoint block-scale alignment.
    """
    alignment = max(64, block_size)
    if shard.world_size > 1 and hidden_size % (shard.world_size * alignment) == 0:
        return shard.partition(hidden_size, alignment=alignment)
    return None


def _park_on_host(host_allocator, name, tensor):
    """Copy a loaded device tensor into device-visible mapped host memory."""
    region = host_allocator(name, tuple(tensor.shape), tensor.dtype).device_view
    region.copy_(tensor)
    return region


def _parking_pool():
    """Isolated transient pool for device copies parked on mapped host RAM right after loading."""
    return transient_storage_context(active_core_storage())


def vision_host_parked(vision: dict, host_regions) -> bool:
    """Whether every vision/aligner tensor lives in one of the package's mapped host regions."""
    spans = [(region.address, region.address + region.extent) for region in host_regions if not region.closed]
    tensors = [tensor for name, tensor in vision.items() if name.startswith(("vision.", "aligner."))]
    return bool(tensors) and all(any(start <= tensor.data_ptr() < end for start, end in spans) for tensor in tensors)


def _retain_wo_scale_rows() -> bool:
    """Retain WO ``scale_rows`` only when ``b12x`` lacks fused inv-RoPE ``run_inv_rope_out``."""
    from b12x.gemm import wo_projection

    return not hasattr(wo_projection, "run_inv_rope_out")


@weight_container(('layers', 'main_projection', 'context_kv', 'main_norm', 'norm', 'markov_embedding', 'markov_head', 'confidence_head', 'confidence_mlp', 'draft_head', 'global_kv_tap'))
@dataclass(frozen=True)
class DSparkWeights:
    layers: tuple[LayerWeights, ...]
    main_projection: object
    context_kv: object
    main_norm: torch.Tensor
    norm: torch.Tensor
    markov_embedding: torch.Tensor
    markov_head: object
    confidence_head: torch.Tensor | None = None
    confidence_mlp: torch.Tensor | None = None
    draft_head: object | None = None
    confidence_mlp_sha256: str | None = None
    global_kv_tap: GlobalKVTapWeights | None = None
    global_kv_tap_sha256: str | None = None

    @classmethod
    def load(cls, loader, *, confidence=False, vocabulary_parallel_sampling=False, markov_head_quantization=None,
             park_markov_embedding=None, draft_body_quantization=None, confidence_mlp_path=None):
        config = loader.config.draft
        text = loader.config.text
        last = f"mtp.{config.layers - 1}"
        markov_name = last + ".markov_head.head.weight"
        temporary = markov_head_quantization in ("nvfp4", "fp8")
        body_quantization = (
            getattr(loader, "draft_body_quantization", None)
            if draft_body_quantization is None
            else draft_body_quantization
        )
        main_rows = main_projection_partition(
            text["hidden_size"], loader.shard, block_size=loader.block_size
        )
        global_kv_tap_checkpoint = getattr(loader, "global_kv_tap_checkpoint", None)
        if global_kv_tap_checkpoint is not None:
            tap_info = getattr(loader, "_global_kv_tap_info", None)
            if not isinstance(tap_info, Mapping):
                raise RuntimeError(
                    "global_kv_tap_checkpoint is configured on loader without verified snapshot metadata"
                )
            tap_cfg = tap_info.get("global_kv_tap", {})
            global_kv_tap = GlobalKVTapWeights.load_from_loader(
                loader,
                prefix=str(tap_cfg["prefix"]),
                head_dim=int(tap_cfg["head_dim"]),
                kv_source_layer=int(tap_cfg["kv_source_layer"]),
                index_source_layer=int(tap_cfg["index_source_layer"]),
                k_sel=int(tap_cfg["k_sel"]),
            )
            global_kv_tap_sha256 = tap_info.get("checkpoint_sha256")
            if not isinstance(global_kv_tap_sha256, str) or not global_kv_tap_sha256:
                raise RuntimeError("GlobalKVTap checkpoint loaded without a verified SHA-256 digest")
        else:
            global_kv_tap = None
            global_kv_tap_sha256 = None
        embed_name = last + ".markov_head.embed.weight"
        if park_markov_embedding is None:
            markov_embedding = loader.load_tensor(embed_name)
        else:
            with _parking_pool():
                markov_embedding = _park_on_host(
                    park_markov_embedding, embed_name, loader.load_tensor(embed_name, temporary=True),
                )
        main_projection = loader.load_linear("mtp.0.main_proj", rows=main_rows)
        if body_quantization in ("mxfp4", "mxfp4-full"):
            main_projection = mxfp4_draft_projection(main_projection)
        if confidence_mlp_path is None:
            confidence_mlp_path = getattr(loader, "confidence_mlp_path", None)
        if confidence_mlp_path is not None:
            confidence_mlp, confidence_mlp_sha256 = load_confidence_mlp_sidecar(
                confidence_mlp_path, device=loader.device
            )
        else:
            confidence_mlp = confidence_mlp_sha256 = None
        loader_sources = getattr(loader, "_sources", ())
        verified_overlay_tensors = getattr(loader, "_global_kv_tap_tensors", None)
        fp8_vals_name = last + ".markov_head.head.fp8_values"
        fp8_scale_name = last + ".markov_head.head.fp8_scale"
        has_verified_fp8_markov = (
            isinstance(verified_overlay_tensors, Mapping)
            and fp8_vals_name in verified_overlay_tensors
            and fp8_scale_name in verified_overlay_tensors
            and fp8_vals_name in loader_sources
            and fp8_scale_name in loader_sources
        )
        if (
            markov_head_quantization == "fp8"
            and global_kv_tap_checkpoint is not None
            and has_verified_fp8_markov
        ):
            if vocabulary_parallel_sampling:
                mk_rows = loader.shard.padded_partition(129280, alignment=64)
                fp8_vals = loader.load_padded_tensor(fp8_vals_name, rows=mk_rows, temporary=False)
                fp8_scale = loader.load_padded_tensor(fp8_scale_name, rows=mk_rows, temporary=False)
                valid_rows = max(0, min(mk_rows[1], 129280) - mk_rows[0])
                if valid_rows < fp8_scale.shape[0]:
                    fp8_scale[valid_rows:].fill_(1.0)
            else:
                fp8_vals = loader.load_tensor(fp8_vals_name, dtype=torch.float8_e4m3fn)
                fp8_scale = loader.load_tensor(fp8_scale_name, dtype=torch.float32)
            markov_head = RowScaledFP8MarkovWeight(fp8_vals.contiguous(), fp8_scale.contiguous())
        elif vocabulary_parallel_sampling:
            markov_head = loader.load_padded_tensor(
                markov_name,
                rows=loader.shard.padded_partition(129280, alignment=64),
                temporary=temporary,
            )
        else:
            markov_head = loader.load_tensor(markov_name, temporary=temporary)
        return cls(tuple(loader.load_layer(i, draft=True) for i in range(config.layers)),
            main_projection,
            # Keep context_kv ([1536, 5120], ~8.1 MB weight read) replicated: TP4 would save
            # ~6.1 MB/rank (~3.7 us at 1.65 TB/s), less than a second AllGather (~4.5 us).
            loader.load_linear_group(tuple(f"mtp.{i}.attn.wkv" for i in range(config.layers))),
            loader.load_tensor("mtp.0.main_norm.weight"),
            loader.load_tensor(last + ".norm.weight"), markov_embedding,
            markov_head,
            confidence_head=loader.load_tensor(last + ".confidence_head.proj.weight") if confidence else None,
            confidence_mlp=confidence_mlp,
            confidence_mlp_sha256=confidence_mlp_sha256,
            global_kv_tap=global_kv_tap,
            global_kv_tap_sha256=global_kv_tap_sha256)


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[LayerWeights, ...]
    draft: DSparkWeights | None
    allocated_bytes: int
    vision: dict | None = None
    replicated_attention: dict | None = None
    steering: SteeringSidecar | None = None
    certified_head_coarse: object = None
    certified_head_bounds: torch.Tensor | None = None

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, dspark=False, confidence=False,
             expert_scale_compression=None, draft_head_quantization=None, markov_head_quantization=None,
             draft_body_quantization=None,
             vocabulary_parallel_sampling=False, engram_full_projection=None,
             row_shard_attention=False, tiered_packer=None, share_expert_slabs=False,
             sharded_embedding=False, shared_mxfp8_head=False,
             steering_sidecar=None, lcm_shards=None, trellismx_source=_UNSET,
             host_allocator=None, policy=None, peers=None, certified_lm_head=False,
             confidence_mlp_path=None, global_kv_tap_checkpoint=None):
        if type(certified_lm_head) is not bool:
            raise TypeError("certified_lm_head must be a boolean")
        if certified_lm_head and shared_mxfp8_head:
            raise ValueError("certified LM head requires a BF16 target head")
        config = ModelConfig.load(manifest.metadata_path)
        if row_shard_attention and shard.world_size > 1:
            config.require_planned_attention_schedule()
        mem = None if policy is None else policy.memory
        park_embedding = bool(mem is not None and mem.embed_host and host_allocator is not None)
        park_vision = bool(mem is not None and mem.vision_host and host_allocator is not None)
        park_markov = host_allocator if (mem is not None and mem.markov_embed_host and host_allocator is not None) else None
        zero_rep_attention = bool(mem is not None and mem.zero_rep_attention)
        before = allocated_tensor_bytes(device)
        with DeepSeekWeightLoader(manifest, device, shard=shard, progress=progress, dspark=dspark,
                                 expert_scale_compression=expert_scale_compression,
                                 draft_body_quantization=draft_body_quantization,
                                 engram_full_projection=engram_full_projection,
                                 tiered_packer=tiered_packer,
                                 share_expert_slabs=share_expert_slabs,
                                 lcm_shards=lcm_shards,
                                 trellismx_source=trellismx_source,
                                 host_allocator=host_allocator,
                                 policy=policy,
                                 row_shard_attention=row_shard_attention,
                                 peers=peers,
                                 confidence_mlp_path=confidence_mlp_path,
                                 global_kv_tap_checkpoint=global_kv_tap_checkpoint) as loader:
            if park_embedding:
                with _parking_pool():
                    embedding = _park_on_host(
                        host_allocator, "embed.weight", loader.load_tensor("embed.weight", temporary=True),
                    )
                norm = loader.load_tensor("norm.weight")
            elif sharded_embedding and shard.world_size > 1:
                columns = slice(*shard.partition(config.text["hidden_size"], alignment=64))
                embedding = loader.load_tensor("embed.weight", extent=(slice(None), columns))
                norm = loader.load_tensor("norm.weight")
            else:
                embedding, norm = loader.load_tensors(("embed.weight", "norm.weight"))
            if config.vision is not None and park_vision:
                vision = {}
                with _parking_pool():
                    for name in loader._sources:
                        if name.startswith(("vision.", "aligner.")):
                            tensor = loader.load_tensor(name, temporary=True)
                            vision[name] = _park_on_host(host_allocator, name, tensor)
                            del tensor
                # Keep the three tiny 10 KiB sentinel vectors resident instead of allocating 2 MiB HostRegions each.
                for name in loader._sources:
                    if name.startswith("image_"):
                        vision[name] = loader.load_tensor(name, temporary=False)
            else:
                vision = None
            if (park_embedding or park_vision) and torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
            head_rows = shard.padded_partition(129280, alignment=64)
            if shared_mxfp8_head:
                head = mxfp8_draft_head(
                    loader.load_padded_tensor("head.weight", rows=head_rows, temporary=True)
                )
            else:
                head = loader.load_padded_tensor("head.weight", rows=head_rows)
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
            draft = DSparkWeights.load(loader, confidence=confidence,
                vocabulary_parallel_sampling=vocabulary_parallel_sampling,
                markov_head_quantization=markov_head_quantization,
                park_markov_embedding=park_markov,
                draft_body_quantization=draft_body_quantization,
                confidence_mlp_path=confidence_mlp_path) if dspark else None
            if draft is not None:
                if not shared_mxfp8_head:
                    if draft_head_quantization == "nvfp4":
                        draft = replace(draft, draft_head=nvfp4_draft_head(head))
                    elif draft_head_quantization == "mxfp8":
                        draft = replace(draft, draft_head=mxfp8_draft_head(head))
                    elif draft_head_quantization == "mxfp4":
                        draft = replace(draft, draft_head=mxfp4_draft_head(head))
                if markov_head_quantization == "nvfp4":
                    draft = replace(draft, markov_head=nvfp4_draft_head(draft.markov_head))
                elif markov_head_quantization == "fp8" and not isinstance(
                    draft.markov_head, RowScaledFP8MarkovWeight
                ):
                    draft = replace(draft, markov_head=fp8_markov_head(draft.markov_head))
            certified_coarse = None
            certified_bounds = None
            if certified_lm_head:
                if not isinstance(head, torch.Tensor):
                    raise ValueError("certified LM head requires a BF16 target head")
                try:
                    from b12x.gemm.blockscaled import MXFP8LinearWeight
                except ImportError:
                    MXFP8LinearWeight = ()
                draft_head = getattr(draft, "draft_head", None) if draft is not None else None
                if isinstance(draft_head, MXFP8LinearWeight):
                    certified_coarse = draft_head
                else:
                    certified_coarse = mxfp8_draft_head(head)
                certified_bounds = certified_head_bounds(head, certified_coarse)
            if config.vision is not None and not park_vision:
                vision = {name: loader.load_tensor(name) for name in loader._sources
                          if name.startswith(("vision.", "aligner.", "image_"))}
            replicated_attention = None
            if row_shard_attention and shard.world_size > 1:
                if zero_rep_attention:
                    replicated_attention = {
                        i: loader.load_replicated_attention_sinks(i)
                        for i in row_shard_attention_encoder_layers(config)
                    }
                else:
                    replicated_attention = {
                        i: loader.load_replicated_attention(i)
                        for i in row_shard_attention_encoder_layers(config)
                    }
        steering = (
            None
            if steering_sidecar is None
            else SteeringSidecar.load(
                steering_sidecar,
                device,
                hidden_size=int(config.text["hidden_size"]),
                layer_count=len(layers),
            )
        )
        result = cls(config, shard, embedding, norm, head, layers, draft,
                     allocated_tensor_bytes(device) - before, vision, replicated_attention, steering,
                     certified_coarse, certified_bounds)
        annotate_deepseek41_weights(
            result, lcm_shards=lcm_shards, vocabulary_parallel_sampling=vocabulary_parallel_sampling,
        )
        return result


class DeepSeekWeightLoader(BlockFP8WeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None, dspark=False,
                 expert_scale_compression=None, draft_body_quantization=None,
                 engram_full_projection=None, tiered_packer=None,
                 share_expert_slabs=False, lcm_shards=None, trellismx_source=_UNSET,
                 host_allocator=None, policy=None, row_shard_attention=False, peers=None,
                 confidence_mlp_path=None, global_kv_tap_checkpoint=None):
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("DeepSeek V4.1 expert scale compression must be None or 'csf'")
        if draft_body_quantization not in (None, "mxfp8", "mxfp4-shared", "mxfp4", "mxfp4-full"):
            raise ValueError(
                "DeepSeek V4.1 draft body quantization must be None, 'mxfp8', "
                "'mxfp4-shared', 'mxfp4', or 'mxfp4-full'"
            )
        from .exl3 import Exl3DequantCache

        self.config = ModelConfig.load(manifest.metadata_path)
        self.dspark = dspark
        self.confidence_mlp_path = confidence_mlp_path
        self.global_kv_tap_checkpoint = (
            None if global_kv_tap_checkpoint is None else Path(global_kv_tap_checkpoint).expanduser()
        )
        self._global_kv_tap_info = None
        self._global_kv_tap_bf16_overrides = {}
        self._global_kv_tap_tensors = {}
        self._overlay_storage_ptrs = set()
        self.expert_scale_compression = expert_scale_compression
        self.draft_body_quantization = draft_body_quantization
        if self.config.is_exl3:
            self.trellismx_source = None
        elif trellismx_source is _UNSET:
            from .trellismx import resolve_trellismx_source

            self.trellismx_source = resolve_trellismx_source(manifest.snapshot, world_size=shard.world_size)
        else:
            self.trellismx_source = trellismx_source
        self.tiered_packer = tiered_packer
        self.share_expert_slabs = bool(share_expert_slabs)
        self.lcm_shards = lcm_shards
        self.policy = policy
        self._host_allocator = host_allocator
        self.peers, self.shared_columns = peers, None
        mem = None if policy is None else policy.memory
        pref = None if policy is None else policy.prefill
        self.engram_full_projection = (
            shard.world_size > 1 if engram_full_projection is None
            else bool(engram_full_projection) and shard.world_size > 1
        )
        self.engram_projection_gather = bool(
            self.engram_full_projection
            and shard.world_size > 1
            and mem is not None
            and mem.engram_projection_gather
        )
        self.shard = shard
        self._expert_scale_scratch = {}
        self._exl3_cache = Exl3DequantCache()
        super().__init__(
            manifest,
            device,
            progress=progress,
            prefixes=prefixes,
            retain_linear_scale_rows=bool(self.config.is_exl3),
        )
        tensors = getattr(manifest, "tensors", None)
        if tensors is not None:
            self._all_names: frozenset[str] = frozenset(tensors.keys()) | frozenset(self._sources)
        else:
            self._all_names = frozenset(self._sources)
        self._wo_a_sliced_prefixes: frozenset[str] = frozenset(
            name.split(".wo_a.slice.", 1)[0]
            for name in self._all_names
            if ".wo_a.slice." in name
        )
        self._contiguous_attn_layers = (
            frozenset(row_shard_attention_encoder_layers(self.config))
            if (
                row_shard_attention
                and shard.world_size > 1
                and mem is not None
                and mem.zero_rep_attention
                and (pref is None or pref.weight_prepack)
            )
            else frozenset()
        )

    def __enter__(self):
        snapshot = None
        if self.dspark and self.global_kv_tap_checkpoint is not None:
            # Single-read zero-TOCTOU verification BEFORE opening the base loader context so
            # any checkpoint/whitelist/digest failure leaves base resources & threads untouched.
            with torch.inference_mode(False):
                snapshot = load_verified_stage1_snapshot(
                    self.global_kv_tap_checkpoint, verify_sha256=True
                )
        super().__enter__()
        if snapshot is not None:
            try:
                info = snapshot.info
                output_dtype = info["output_dtype"]
                merged_mods = frozenset(STAGE1_MERGED_MTP_MODULES)
                self._global_kv_tap_info = info
                self._global_kv_tap_tensors = dict(snapshot.tensors)
                self._overlay_storage_ptrs = {
                    t.untyped_storage().data_ptr() for t in self._global_kv_tap_tensors.values()
                }
                for name, tensor in self._global_kv_tap_tensors.items():
                    if (
                        output_dtype == "bf16"
                        and name.endswith(".weight")
                        and name[: -len(".weight")] in merged_mods
                    ):
                        self._global_kv_tap_bf16_overrides[name[: -len(".weight")]] = tensor
                        continue
                    if (
                        name in STAGE1_GLOBAL_KV_TAP_SPECS
                        or name in STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS
                    ):
                        self._sources[name] = tensor
                        continue
                    if name in self._sources:
                        self._sources[name] = tensor
                    elif getattr(self, "prefixes", None) is None:
                        raise ValueError(
                            "Base checkpoint is missing expected Stage-1 MTP override target: "
                            f"{name!r}"
                        )
            except BaseException:
                self.close()
                super().__exit__(*sys.exc_info())
                raise
        return self

    def _copy(self, destination, source, *, numeric=True):
        overlay_ptrs = getattr(self, "_overlay_storage_ptrs", None)
        if (
            overlay_ptrs
            and isinstance(source, torch.Tensor)
            and source.device.type == "cpu"
            and source.untyped_storage().data_ptr() in overlay_ptrs
        ):
            src = source if source.dtype == destination.dtype else source.to(dtype=destination.dtype)
            if not src.is_contiguous():
                src = src.contiguous()
            destination.copy_(src)
            if numeric:
                record_numeric_tensor(destination)
            return
        super()._copy(destination, source, numeric=numeric)

    def close(self) -> None:
        """Release loader-scoped transient GPU helper caches."""
        self._exl3_cache.clear()
        self._expert_scale_scratch.clear()
        self._global_kv_tap_bf16_overrides.clear()
        self._global_kv_tap_tensors.clear()
        self._overlay_storage_ptrs.clear()

    def __exit__(self, *exc):
        shared, self.shared_columns = self.shared_columns, None
        try:
            if shared is not None:
                if exc[0] is None:
                    try:
                        shared.close()
                    except BaseException:
                        shared.close_local()
                        super().__exit__(*sys.exc_info())
                        raise
                else:
                    try:
                        shared.close_local()
                    except Exception:
                        pass
            return super().__exit__(*exc)
        finally:
            self.close()

    def _shared_reads(self):
        """Read column-sharded projections once per host via peer staging (``SharedColumnReads``)."""
        if self.peers is None or self.shard.world_size < 2:
            return None
        if self.shared_columns is None:
            group, peer_storage = self.peers
            c = self.config.text
            expert_cap = -(-c["n_routed_experts"] // self.shard.world_size) * fp4_down_staging_bytes(
                c["hidden_size"], c["moe_intermediate_size"], 32
            )
            min_dense = -(-max(c["o_groups"] * c["o_lora_rank"], 6144) // 4096) * 4096
            capacity = max(expert_cap, min_dense)
            self.shared_columns = SharedColumnReads(group, peer_storage, self.device, capacity)
        return self.shared_columns

    def _shared_column_reads(self):
        return self._shared_reads()

    @property
    def block_size(self):
        if getattr(self.config, "is_exl3", False):
            return 32
        return super().block_size

    def _manifest_names(self) -> frozenset[str]:
        all_names = getattr(self, "_all_names", None)
        if all_names is not None:
            return all_names
        return frozenset(self._sources)

    def _has_sliced_wo_a(self, attn_prefix: str) -> bool:
        cached = getattr(self, "_wo_a_sliced_prefixes", None)
        if cached is not None:
            return attn_prefix in cached
        slice_prefix = f"{attn_prefix}.wo_a.slice."
        return any(k.startswith(slice_prefix) for k in self._manifest_names())

    def _exl3_companion_keys(self, prefix: str) -> tuple[str, ...]:
        if not getattr(self.config, "is_exl3", False):
            return ()
        names = self._manifest_names()
        return tuple(
            f"{prefix}.{suffix}"
            for suffix in ("trellis", "suh", "svh", "mul1")
            if f"{prefix}.{suffix}" in names
        )

    def _has_exl3_linear(self, prefix: str) -> bool:
        return getattr(self.config, "is_exl3", False) and f"{prefix}.trellis" in self._sources

    def _reject_conflicting_exl3_weight(self, prefix: str) -> None:
        if not getattr(self.config, "is_exl3", False):
            return
        from .exl3 import _validate_exl3_representation_exclusivity

        _validate_exl3_representation_exclusivity(self, prefix)

    def _is_exl3_unquantized_float_linear(self, prefix: str) -> bool:
        if not getattr(self.config, "is_exl3", False):
            return False
        weight_key = f"{prefix}.weight"
        if weight_key not in self._sources:
            return False
        dtype = self._sources[weight_key].dtype
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        if f"{prefix}.scale" in self._manifest_names():
            raise ValueError(
                f"{prefix}: conflicting floating-point {weight_key} ({dtype}) and "
                f"{prefix}.scale on the same projection"
            )
        return True

    def load_linear_columns(self, prefix, column_ranges, *, rows=None, contiguous_pair: bool = False):
        if getattr(self.config, "is_exl3", False):
            self._reject_conflicting_exl3_weight(prefix)
            if self._is_exl3_unquantized_float_linear(prefix):
                from dataclasses import replace as _replace
                from hyperflare_recipes.components.block_fp8_weights import _pack_mxfp8_pair_persistent
                from .exl3 import quantize_float_source_to_mxfp8_blocks

                column_ranges = tuple(column_ranges)
                if not column_ranges:
                    raise ValueError("a projection requires at least one input-column range")
                part = quantize_float_source_to_mxfp8_blocks(
                    self,
                    prefix,
                    rows=rows,
                    columns=column_ranges,
                    temporary=contiguous_pair,
                )
                packed = self._pack_blocks([part], dim=1, temporary=contiguous_pair)
                if contiguous_pair:
                    return _replace(packed, weight=_pack_mxfp8_pair_persistent(packed.weight))
                return packed
        return super().load_linear_columns(
            prefix, column_ranges, rows=rows, contiguous_pair=contiguous_pair
        )

    def _dense_blocks(self, prefix, *, rows=None, columns=None, pad=False, temporary=True, k_alignment=128):
        if prefix in self._global_kv_tap_bf16_overrides:
            from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
            from hyperflare_recipes.components.weights import _aligned_range
            from ignition.preparation.persistent import persistent_empty

            self._require_open()
            src = self._global_kv_tap_bf16_overrides[prefix]
            n_dim, k_dim = int(src.shape[0]), int(src.shape[1])
            r0, r1 = _aligned_range(rows, max(n_dim, rows[1]) if pad and rows else n_dim, 1)
            c0, c1 = _aligned_range(columns, max(k_dim, columns[1]) if pad and columns else k_dim, 32)
            out_rows, out_cols = r1 - r0, c1 - c0
            allocate = torch.empty if temporary or out_cols % k_alignment else persistent_empty
            values = allocate((out_rows, out_cols), dtype=torch.float8_e4m3fn, device=self.device)
            scales = torch.empty((out_rows, out_cols // 32), dtype=torch.uint8, device=self.device)
            nr = max(0, min(r1, n_dim) - r0)
            nc = max(0, min(c1, k_dim) - c0)
            if nr != out_rows or nc != out_cols:
                values.zero_()
                scales.fill_(127)
            if nr > 0 and nc > 0:
                buf = torch.empty((nr, nc), dtype=torch.bfloat16, device=self.device)
                self._copy(buf, src[r0 : r0 + nr, c0 : c0 + nc])
                self._session.flush()
                block = quantize_mxfp8_rows_torch(buf)
                del buf
                values[:nr, :nc].copy_(block.values)
                scales[:nr, : nc // 32].copy_(
                    block.scale_rows.view(torch.uint8).reshape(nr, nc // 32)
                )
                del block
            return values, scales, 1, 32
        if getattr(self.config, "is_exl3", False):
            self._reject_conflicting_exl3_weight(prefix)
            weight_key = f"{prefix}.weight"
            exl3_keys = self._exl3_companion_keys(prefix)
            if weight_key not in self._sources and exl3_keys:
                from .exl3 import quantize_mul1_source_to_mxfp8_blocks

                return quantize_mul1_source_to_mxfp8_blocks(
                    self,
                    prefix,
                    rows=rows,
                    columns=columns,
                    pad=pad,
                    temporary=temporary,
                    k_alignment=k_alignment,
                )
            if self._is_exl3_unquantized_float_linear(prefix):
                from .exl3 import quantize_float_source_to_mxfp8_blocks

                return quantize_float_source_to_mxfp8_blocks(
                    self,
                    prefix,
                    rows=rows,
                    columns=columns,
                    pad=pad,
                    temporary=temporary,
                    k_alignment=k_alignment,
                )
            weight_src = self._sources.get(weight_key)
            if weight_src is not None and len(weight_src.shape) == 2:
                from .exl3 import _validate_expected_exl3_shape

                _validate_expected_exl3_shape(
                    self,
                    prefix,
                    int(weight_src.shape[0]),
                    int(weight_src.shape[1]),
                    None,
                )
        return super()._dense_blocks(
            prefix, rows=rows, columns=columns, pad=pad, temporary=temporary, k_alignment=k_alignment
        )

    def load_attention_output(self, prefix, groups, *, pad=False, **kwargs):
        if getattr(self.config, "is_exl3", False):
            names = self._manifest_names()
            has_sliced_wo_a = self._has_sliced_wo_a(prefix)
            unsliced_wo_a = [
                f"{prefix}.wo_a.{suffix}"
                for suffix in ("weight", "scale", "trellis", "suh", "svh", "mul1")
                if f"{prefix}.wo_a.{suffix}" in names
            ]
            if has_sliced_wo_a and unsliced_wo_a:
                raise ValueError(
                    f"{prefix}.wo_a: conflicting sliced ({prefix}.wo_a.slice.*) and unsliced "
                    f"({", ".join(unsliced_wo_a)}) representations on the same attention layer"
                )
            if has_sliced_wo_a:
                from .exl3 import load_exl3_attention_output

                return load_exl3_attention_output(self, prefix, groups, pad=pad)
        return super().load_attention_output(prefix, groups, pad=pad, **kwargs)

    def load_tensor(self, name: str, *, dtype: torch.dtype | None = None, extent=None, temporary=False) -> torch.Tensor:
        if getattr(self.config, "is_exl3", False) and name.endswith(".weight"):
            self._reject_conflicting_exl3_weight(name[:-7])
        if (
            getattr(self.config, "is_exl3", False)
            and name.endswith(".weight")
            and name not in self._sources
            and extent is None
            and self._has_exl3_linear(name[:-7])
        ):
            from .exl3 import dequantize_mul1_source_slice

            return dequantize_mul1_source_slice(
                self,
                name[:-7],
                out_dtype=torch.bfloat16 if dtype is None else dtype,
                temporary=temporary,
            )
        return super().load_tensor(name, dtype=dtype, extent=extent, temporary=temporary)

    def _exl3_fp16_promoted_dtype(self, name: str) -> torch.dtype | None:
        if (
            not getattr(self.config, "is_exl3", False)
            or name not in self._sources
            or self._sources[name].dtype != torch.float16
        ):
            return None
        if name.endswith((".gate.bias", ".gate.bias_vl", ".attn_sink")):
            return torch.float32
        return torch.bfloat16

    def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
        if getattr(self.config, "is_exl3", False) and name.endswith(".weight"):
            self._reject_conflicting_exl3_weight(name[:-7])
        if dtype is None:
            dtype = self._exl3_fp16_promoted_dtype(name)
        return super()._queue_tensor(name, dtype=dtype, extent=extent, temporary=temporary)

    def _validate_padded_source_shape(self, name: str, source) -> None:
        if name == "head.weight":
            expected = (
                int(self.config.text["vocab_size"]),
                int(self.config.text["hidden_size"]),
            )
            if tuple(source.shape) != expected:
                raise ValueError(
                    f"{name}: expected global shape {expected} before TP padding, got {tuple(source.shape)}"
                )
        elif name.endswith((".markov_head.head.weight", ".markov_head.head.fp8_values")):
            expected = (
                int(self.config.text["vocab_size"]),
                int(self.config.text.get("dspark_markov_rank", 256)),
            )
            if tuple(source.shape) != expected:
                raise ValueError(
                    f"{name}: expected global shape {expected} before TP padding, got {tuple(source.shape)}"
                )
        elif name.endswith(".markov_head.head.fp8_scale"):
            expected = (int(self.config.text["vocab_size"]),)
            if tuple(source.shape) != expected:
                raise ValueError(
                    f"{name}: expected global shape {expected} before TP padding, got {tuple(source.shape)}"
                )
        elif name.endswith(".attn_sink"):
            expected_rows = int(self.config.text["num_attention_heads"])
            if len(source.shape) != 1 or int(source.shape[0]) != expected_rows:
                raise ValueError(
                    f"{name}: expected {expected_rows} attention heads before TP padding, got {tuple(source.shape)}"
                )

    def load_padded_tensor(self, name: str, *, rows: tuple[int, int], temporary=False) -> torch.Tensor:
        if getattr(self.config, "is_exl3", False) and name.endswith(".weight"):
            self._reject_conflicting_exl3_weight(name[:-7])
        if (
            getattr(self.config, "is_exl3", False)
            and name.endswith(".weight")
            and name not in self._sources
            and self._has_exl3_linear(name[:-7])
        ):
            from .exl3 import dequantize_mul1_source_slice

            return dequantize_mul1_source_slice(
                self,
                name[:-7],
                rows=rows,
                pad=True,
                out_dtype=torch.bfloat16,
                temporary=temporary,
            )
        if name in self._sources:
            self._validate_padded_source_shape(name, self._sources[name])
        promoted_dtype = self._exl3_fp16_promoted_dtype(name)
        if promoted_dtype is not None:
            # Load FP16 padded weights as BF16 and FP16 attn_sink as FP32 to match native DeepSeek V4.1 contracts.
            from hyperflare_recipes.components.weights import _aligned_range
            from ignition.preparation.persistent import persistent_zeros

            self._require_open()
            source = self._sources[name]
            first, last = _aligned_range(rows, max(source.shape[0], rows[1]), 1)
            zeros = torch.zeros if temporary else persistent_zeros
            target = zeros((last - first, *source.shape[1:]), dtype=promoted_dtype, device=self.device)
            count = max(0, min(last, source.shape[0]) - first)
            if count:
                self._copy(target[:count], source[first:first + count])
            self._session.flush()
            return target
        return super().load_padded_tensor(name, rows=rows, temporary=temporary)

    def load_experts(self, prefixes, interval, *, scale_compression=..., layer=None, draft=False):
        text = self.config.text
        if getattr(self.config, "is_exl3", False):
            from .exl3 import load_exl3_mul1_experts

            return load_exl3_mul1_experts(
                self,
                prefixes,
                hidden_size=text["hidden_size"],
                intermediate_size=text["moe_intermediate_size"],
                intermediate_range=interval,
                swiglu_limit=text["swiglu_limit"],
                layer=layer,
                draft=draft,
            )
        if not draft and self.trellismx_source is not None:
            if layer is None:
                raise ValueError("load_experts requires layer index when loading TrellisMX sidecars")
            from .trellismx import load_ds41_trellis_experts

            return load_ds41_trellis_experts(
                self.trellismx_source,
                layer=layer,
                rank=self.shard.rank,
                world_size=self.shard.world_size,
                hidden_size=text["hidden_size"],
                global_intermediate_size=text["moe_intermediate_size"],
                num_experts=text["n_routed_experts"],
                top_k=text["num_experts_per_tok"],
                swiglu_limit=text["swiglu_limit"],
                device=self.device,
            )
        compression = self.expert_scale_compression if scale_compression is ... else scale_compression
        return self.load_mxfp4_experts(prefixes, hidden_size=text["hidden_size"],
            intermediate_size=text["moe_intermediate_size"], intermediate_range=interval,
            swiglu_limit=text["swiglu_limit"], scale_name="scale", projection_names=("w3", "w1", "w2"),
            scale_compression=compression, scale_scratch=self._expert_scale_scratch,
            shared_columns=self._shared_reads())

    def load_logical_experts(self, prefixes, interval):
        """Load raw packed logical MXFP4 expert slices ``(w3_u8, w1_u8, w2_u8)`` for canonical atom packing."""
        text = self.config.text
        return self.load_mxfp4_logical_experts(
            prefixes,
            hidden_size=text["hidden_size"],
            intermediate_size=text["moe_intermediate_size"],
            intermediate_range=interval,
            projection_names=("w3", "w1", "w2"),
        )

    def _selected_names(self):
        return {name for name in super()._selected_names()
                if (name.startswith("layers.") or (self.dspark and name.startswith("mtp."))
                    or name.startswith(("vision.", "aligner.", "image_"))
                    or name in ("embed.weight", "norm.weight", "head.weight",
                                "head.trellis", "head.suh", "head.svh", "head.mul1"))
                and ".engram.embed." not in name
                and ".global_kv_tap." not in name
                and not name.endswith((".markov_head.head.fp8_values", ".markov_head.head.fp8_scale"))
                and not (self.trellismx_source is not None
                         and name.startswith("layers.") and ".ffn.experts." in name)}

    def load_replicated_attention_sinks(self, layer):
        """Load the 256-byte FP32 ``attn_sink`` vector (plus static ``wo_b_full`` when ``policy.memory.rep_wob`` is set)."""
        text = self.config.text
        attn = f"layers.{layer}.attn"
        all_sink = (0, text["num_attention_heads"])
        result = {
            "sink_full": self.load_padded_tensor(attn + ".attn_sink", rows=all_sink),
        }
        mem = None if self.policy is None else self.policy.memory
        if mem is not None and mem.rep_wob and isinstance(self, BlockFP8WeightLoader):
            all_groups = (0, text["o_groups"] * text["o_lora_rank"])
            result["wo_b_full"] = self.load_attention_wo_b(
                attn, all_groups, pad=False, retain_scale_rows=_retain_wo_scale_rows(),
            )
        return result

    def load_replicated_attention(self, layer):
        text = self.config.text
        attn = f"layers.{layer}.attn"
        all_heads = (0, text["num_attention_heads"] * text["head_dim"])
        all_groups = (0, text["o_groups"] * text["o_lora_rank"])
        all_sink = (0, text["num_attention_heads"])
        wo_kw = {"pad": True}
        if isinstance(self, BlockFP8WeightLoader):
            wo_kw["retain_scale_rows"] = _retain_wo_scale_rows()
        return {
            "q_b_full": self.load_linear_group((attn + ".wq_b",), row_ranges=(all_heads,), pad=True),
            "output_full": self.load_attention_output(attn, all_groups, **wo_kw),
            "sink_full": self.load_padded_tensor(attn + ".attn_sink", rows=all_sink),
        }

    def load_layer(self, layer, *, draft=False):
        prefix = f"mtp.{layer}" if draft else f"layers.{layer}"
        text, shard = self.config.text, self.shard
        attn = prefix + ".attn"
        first, last = shard.padded_partition(8)
        heads = first * 8 * 512, last * 8 * 512
        groups = first * 1024, last * 1024
        prepack_attn = not draft and layer in getattr(self, "_contiguous_attn_layers", ())
        qb_kw = {"row_ranges": (heads,), "pad": True}
        wo_kw = {"pad": True}
        if isinstance(self, BlockFP8WeightLoader):
            wo_kw["retain_scale_rows"] = _retain_wo_scale_rows()
            policy = getattr(self, "policy", None)
            dec = None if policy is None else policy.decode
            is_offload = bool(
                getattr(policy, "tiered_offload", False)
                or getattr(self, "tiered_packer", None) is not None
            )
            if (
                shard.world_size == 2
                and dec is not None
                and dec.use_cute_megakernel
                and not is_offload
                and (dec.cute_megakernel_draft if draft else True)
            ):
                wo_kw["tiled"] = False
            if prepack_attn:
                qb_kw["contiguous_pair"] = True
                wo_kw["contiguous_pair"] = True
        result = {
            "qkv_a": self.load_linear_group((attn + ".wq_a", attn + ".wkv")),
            "q_b": self.load_linear_group((attn + ".wq_b",), **qb_kw),
            "output": self.load_attention_output(attn, groups, **wo_kw),
            "q_norm": self.load_tensor(attn + ".q_norm.weight"),
            "kv_norm": self.load_tensor(attn + ".kv_norm.weight"),
            "sink": self.load_padded_tensor(attn + ".attn_sink", rows=(first * 8, last * 8)),
        }
        draft_body_quant = self.draft_body_quantization if draft else None
        if draft_body_quant in ("mxfp4-shared", "mxfp4", "mxfp4-full"):
            if draft_body_quant in ("mxfp4", "mxfp4-full"):
                result["q_b"] = mxfp4_draft_projection(result["q_b"])
                result["output"] = mxfp4_draft_wo_output(result["output"])
            if draft_body_quant == "mxfp4-full":
                result["qkv_a"] = mxfp4_draft_projection(result["qkv_a"])
        if not draft and layer in text["kv_source_layer_ids"]:
            ratio = text["compress_ratios"][layer]
            result["compressor"] = {
                "values": self.load_tensor(attn + ".compressor.wkv.weight"),
                "norm": self.load_tensor(attn + ".compressor.norm.weight", dtype=torch.float32),
            }
            if ratio == 2:
                result["compressor"]["gates"] = self.load_tensor(attn + ".compressor.wgate.weight")
            result["index_k"] = self.load_tensor(attn + ".indexer.wk.weight")
            result["index_norm"] = self.load_tensor(attn + ".indexer.k_norm.weight")
        if not draft and layer in text["index_source_layer_ids"]:
            # Replicated index heads avoid a context-sized TP score reduction.
            result["index_q"] = self.load_linear(attn + ".indexer.wq_b")
            result["index_weights"] = self.load_tensor(attn + ".indexer.weights_proj.weight")
        ffn = prefix + ".ffn"
        interval = shard.partition(text["moe_intermediate_size"], alignment=32)
        if not draft and self.tiered_packer is not None:
            if self.trellismx_source is not None:
                from .trellismx import ds41_inline_csf_options, load_trellismx_layer_payload

                experts = self.tiered_packer.ingest_trellismx_layer(
                    layer,
                    partial(load_trellismx_layer_payload, self.trellismx_source, rank=shard.rank),
                    global_intermediate_size=text["moe_intermediate_size"],
                    swiglu_limit=text["swiglu_limit"],
                    device=self.device,
                    manifest_sha256=self.trellismx_source.manifest_sha256,
                    options=ds41_inline_csf_options(),
                )
            else:
                expert_prefixes = [f"{ffn}.experts.{i}" for i in range(text["n_routed_experts"])]
                experts = self.tiered_packer.load_or_ingest(
                    layer,
                    lambda: self.load_experts(
                        expert_prefixes,
                        interval,
                        scale_compression=None,
                    ),
                    device=self.device,
                    logical_loader=lambda: self.load_logical_experts(expert_prefixes, interval),
                )
        else:
            # Single-slab (non-canonical) shared extents pack uncompressed 4-tensor slabs
            # and therefore bypass CSF scale compression; canonical LCM resident sharing
            # (lcm_shards > 1) packs 2-tensor FP4 atoms and keeps per-TP CSF scales.
            bypass_scale_compression = not draft and bypasses_backbone_scale_compression(
                share_expert_slabs=self.share_expert_slabs,
                lcm_shards=self.lcm_shards,
                trellismx=self.trellismx_source is not None,
            )
            experts = self.load_experts(
                [f"{ffn}.experts.{i}" for i in range(self.config.draft.experts if draft else text["n_routed_experts"])],
                interval,
                scale_compression=None if bypass_scale_compression else ...,
                layer=layer,
                draft=draft,
            )
        shared_down = (
            self.load_linear_group((ffn + ".shared_experts.w2",), column_range=interval, k_alignment=64)
            if should_pack_unpadded_k64(interval[1] - interval[0], self.device)
            else self.load_linear(ffn + ".shared_experts.w2", columns=interval)
        )
        shared = MLPWeights(self.load_linear_group((ffn + ".shared_experts.w1", ffn + ".shared_experts.w3"),
            row_ranges=(interval, interval)), shared_down)
        if draft_body_quant in ("mxfp4-shared", "mxfp4", "mxfp4-full"):
            shared = MLPWeights(
                mxfp4_draft_projection(shared.gate_up),
                mxfp4_draft_projection(shared.down, k_alignment=256),
            )
        expert_trellis = None
        if getattr(self.config, "is_exl3", False):
            rep = getattr(experts, "representation", None)
            rep_val = None if rep is None else getattr(rep, "value", None)
            expert_trellis = None if rep_val is None else getattr(rep_val, "trellis", None)
            if expert_trellis is None:
                raise ValueError(f"{ffn}: EXL3 MUL1 preparation did not retain TrellisWeightState")
        routed = ExpertWeights(self.load_tensor(ffn + ".gate.weight"),
            self.load_tensor(ffn + ".gate.bias"), experts, shared,
            self.load_tensor(ffn + ".gate.bias_vl") if self.config.vision is not None else None,
            expert_trellis=expert_trellis)
        residual = {name: self.load_tensor(prefix + "." + name) for name in (
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
            "attn_norm.weight", "ffn_norm.weight")}
        engram = None
        if not draft and layer in text["engram_layer_ids"]:
            # At world_size=1 lookup stages all 24 heads in natural order 0..23 while row_mapping
            # addresses the multi-segment LCM table; sharded TP>1 compacts heads in rank_heads order.
            engram_heads = (
                range(24)
                if shard.world_size == 1
                else EmbeddingHeadPartition.rank_heads(
                    24, shard.rank, shard.world_size, lcm_shards=self.lcm_shards
                )
            )
            weight = persistent_copy(
                self.load_tensor(prefix + ".engram.q_weight", dtype=torch.float32, temporary=True)
                * self.load_tensor(prefix + ".engram.k_weight", dtype=torch.float32, temporary=True)
            )
            if self.engram_projection_gather and isinstance(self, BlockFP8WeightLoader):
                # Store only this rank's 1/W shard (51.56 MiB/layer vs 154.69 MiB replicated -> -206.25 MiB/GPU
                # across L1+L14) packed contiguously as (values, scale_mma) so prefill streams remote rank-blocks.
                local_proj = self.load_linear_columns(
                    prefix + ".engram.wkv",
                    ((head * 256, (head + 1) * 256) for head in engram_heads),
                    contiguous_pair=True,
                )
                engram = {
                    "projection": local_proj,
                    "projection_gather": True,
                    "weight": weight,
                }
            else:
                engram = {
                    "projection": self.load_linear_columns(
                        prefix + ".engram.wkv",
                        ((head * 256, (head + 1) * 256) for head in engram_heads),
                    ),
                    "weight": weight,
                }
                if self.engram_full_projection:
                    engram["projection_full"] = self.load_linear_columns(
                        prefix + ".engram.wkv",
                        (
                            (head * 256, (head + 1) * 256)
                            for r in range(shard.world_size)
                            for head in EmbeddingHeadPartition.rank_heads(
                                24, r, shard.world_size, lcm_shards=self.lcm_shards
                            )
                        ),
                    )
        return LayerWeights(result, routed, residual, engram)


def _annotate_tree(value, spec, *, seen=None) -> None:
    """Attach ``spec`` to every ``torch.Tensor`` reachable through declared weight containers."""
    if isinstance(value, torch.Tensor):
        annotate_partition(value, spec)
        return
    if value is None:
        return
    if seen is None:
        seen = set()
    obj_id = id(value)
    if obj_id in seen:
        return
    seen.add(obj_id)
    type_key = f"{type(value).__module__}.{type(value).__qualname__}"
    if type_key in CONTAINER_FIELDS:
        children = (getattr(value, name) for name in CONTAINER_FIELDS[type_key])
    elif isinstance(value, Mapping):
        children = (child for key, child in value.items() if isinstance(key, (str, int)))
    elif isinstance(value, (tuple, list)):
        children = iter(value)
    elif isinstance(value, torch.nn.Module):
        children = (
            *(value._parameters.values()),
            *(value._buffers.values()),
            *(value._modules.values()),
        )
    elif is_dataclass(value) and not isinstance(value, type):
        children = (getattr(value, f.name) for f in fields(value))
    else:
        return
    for child in children:
        _annotate_tree(child, spec, seen=seen)


def _partition_contiguous_bytes(
    tensor: torch.Tensor, lcm_shards: int, shard_indices: tuple[int, ...],
) -> Partitioned:
    """Build a contiguous physical-byte partition across ``shard_indices``."""
    count = len(shard_indices)
    total_bytes = tensor.numel() * tensor.element_size()
    if count <= 0 or total_bytes % count != 0:
        raise ValueError(f"tensor byte size {total_bytes} is not divisible by {count} shard indices")
    part_bytes = total_bytes // count
    return Partitioned(
        lcm_shards=lcm_shards,
        parts=tuple(
            PartitionPart(
                shard_index=shard_index,
                byte_offset=pos * part_bytes,
                outer_rows=1,
                outer_stride_bytes=part_bytes,
                atom_row_bytes=part_bytes,
            )
            for pos, shard_index in enumerate(shard_indices)
        ),
    )


def _partition_2d(
    tensor: torch.Tensor, lcm_shards: int, shard_indices: tuple[int, ...], *, outer_rows: int,
) -> Partitioned:
    """Build a 2D physical-byte partition splitting each of ``outer_rows`` across ``shard_indices``."""
    count = len(shard_indices)
    total_bytes = tensor.numel() * tensor.element_size()
    if outer_rows <= 0 or total_bytes % outer_rows != 0:
        raise ValueError(f"tensor byte size {total_bytes} is not divisible by outer_rows={outer_rows}")
    outer_stride_bytes = total_bytes // outer_rows
    if count <= 0 or outer_stride_bytes % count != 0:
        raise ValueError(
            f"outer_stride_bytes {outer_stride_bytes} is not divisible by {count} shard indices"
        )
    atom_row_bytes = outer_stride_bytes // count
    return Partitioned(
        lcm_shards=lcm_shards,
        parts=tuple(
            PartitionPart(
                shard_index=shard_index,
                byte_offset=pos * atom_row_bytes,
                outer_rows=outer_rows,
                outer_stride_bytes=outer_stride_bytes,
                atom_row_bytes=atom_row_bytes,
            )
            for pos, shard_index in enumerate(shard_indices)
        ),
    )


def _mxfp8_rows(linear):
    return getattr(linear, "weight", linear)


def _is_packed_mxfp4_linear(linear) -> bool:
    """Identify packed MXFP4 weights explicitly; NVFP4 stays opaque."""
    try:
        from b12x.gemm.blockscaled import MXFP4LinearWeight
    except ImportError:
        try:
            from b12x.gemm.blockscaled._a16 import MXFP4LinearWeight
        except ImportError:
            return False
    return isinstance(linear, MXFP4LinearWeight)


def _annotate_mxfp4_group_member(linear, *, spec: Opaque) -> None:
    rows = _mxfp8_rows(linear)
    for attr in ("values", "scale_mma", "scale_rows", "values_tiled"):
        tensor = getattr(rows, attr, None)
        if isinstance(tensor, torch.Tensor):
            annotate_partition(tensor, spec)


def _annotate_mxfp8_dim0(
    linear, lcm_shards: int, shard_indices: tuple[int, ...], *, unpadded: bool,
) -> None:
    rows = _mxfp8_rows(linear)
    count = len(shard_indices)
    values = rows.values
    scale_rows = getattr(rows, "scale_rows", None)
    scale_mma = getattr(rows, "scale_mma", None)
    values_tiled = getattr(rows, "values_tiled", None)
    if unpadded and values.is_contiguous() and values.shape[0] % count == 0:
        annotate_partition(values, partition_dim0(values, lcm_shards, shard_indices))
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        if (
            unpadded
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % count == 0
        ):
            annotate_partition(scale_rows, _partition_contiguous_bytes(scale_rows, lcm_shards, shard_indices))
        else:
            annotate_partition(scale_rows, Opaque())
    if scale_mma is scale_rows:
        # Ada reads the already annotated linear scale rows directly.
        if values_tiled is not None:
            annotate_partition(values_tiled, Opaque())
        return
    if scale_mma is not None:
        if scale_mma.ndim == 3:
            if (
                unpadded
                and scale_mma.is_contiguous()
                and (scale_mma.numel() * scale_mma.element_size()) % count == 0
            ):
                annotate_partition(
                    scale_mma, _partition_contiguous_bytes(scale_mma, lcm_shards, shard_indices)
                )
            else:
                annotate_partition(scale_mma, Opaque())
        else:
            # Physical scale_mma storage is [1, m_tiles, k_tiles, 32, 4, 4] viewed as [32, 4, m_tiles, 4, k_tiles, 1].
            m_local = int(values.shape[0])
            m_tiles = int(scale_mma.shape[2])
            if unpadded and m_local % 128 == 0 and m_tiles % count == 0:
                annotate_partition(
                    scale_mma, _partition_contiguous_bytes(scale_mma, lcm_shards, shard_indices)
                )
            else:
                annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


def _annotate_wo_a(
    wo_a, lcm_shards: int, shard_indices: tuple[int, ...], *, groups: int, unpadded: bool,
) -> None:
    count = len(shard_indices)
    can_split = unpadded and groups % count == 0
    # Physical storage is contiguous along the leading group axis for values, scale_rows, and scale_mma.
    scale_rows = getattr(wo_a, "scale_rows", None)
    scale_mma = None if wo_a.scale_mma is scale_rows else wo_a.scale_mma
    for tensor in (wo_a.values, scale_rows, scale_mma):
        if tensor is None:
            continue
        if can_split and (tensor.numel() * tensor.element_size()) % count == 0:
            annotate_partition(tensor, _partition_contiguous_bytes(tensor, lcm_shards, shard_indices))
        else:
            annotate_partition(tensor, Opaque())
    if getattr(wo_a, "values_tiled", None) is not None:
        annotate_partition(wo_a.values_tiled, Opaque())


def _annotate_mxfp8_dim1(
    linear,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    unpadded: bool,
    expected_k: int | None = None,
) -> None:
    rows = _mxfp8_rows(linear)
    count = len(shard_indices)
    values = rows.values
    scale_rows = getattr(rows, "scale_rows", None)
    scale_mma = getattr(rows, "scale_mma", None)
    values_tiled = getattr(rows, "values_tiled", None)
    m_rows = int(values.shape[0])
    values_columns = int(values.shape[1])
    is_mxfp4 = _is_packed_mxfp4_linear(linear)
    k_local = values_columns * 2 if is_mxfp4 else values_columns
    in_features = int(getattr(linear, "in_features", k_local))
    padded_in_features = int(getattr(linear, "padded_in_features", k_local))
    is_unpadded = (
        unpadded
        and padded_in_features == in_features
        and k_local == in_features
        and (expected_k is None or k_local == expected_k)
    )
    if is_unpadded and values.is_contiguous() and values_columns % count == 0:
        annotate_partition(values, partition_dim1(values, lcm_shards, shard_indices))
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        # scale_rows has shape [1, m_rows, k_local // 32], row-major across m_rows rows.
        if (
            is_unpadded
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % (m_rows * count) == 0
        ):
            annotate_partition(
                scale_rows, _partition_2d(scale_rows, lcm_shards, shard_indices, outer_rows=m_rows),
            )
        else:
            annotate_partition(scale_rows, Opaque())
    if scale_mma is scale_rows:
        # Ada reads the already annotated linear scale rows directly.
        if values_tiled is not None:
            annotate_partition(values_tiled, Opaque())
        return
    if scale_mma is not None:
        if scale_mma.ndim == 3:
            if (
                is_unpadded
                and scale_mma.is_contiguous()
                and (scale_mma.numel() * scale_mma.element_size()) % (m_rows * count) == 0
            ):
                annotate_partition(
                    scale_mma, _partition_2d(scale_mma, lcm_shards, shard_indices, outer_rows=m_rows),
                )
            else:
                annotate_partition(scale_mma, Opaque())
        else:
            # Physical scale_mma storage is [1, m_tiles, k_tiles, 32, 4, 4] viewed as [32, 4, m_tiles, 4, k_tiles, 1].
            # Splitting across `count` LCM shards along K must land on whole 128-element MMA k_tiles
            # (k_local % (128 * count) == 0), otherwise shards bisect swizzled [32, 4, 4] scale tiles
            # and diverge from TP ranks whose k_local is not a multiple of 128 (e.g. TP=4 on N=2304).
            m_tiles = int(scale_mma.shape[2])
            if (
                is_unpadded
                and k_local % (128 * count) == 0
                and (scale_mma.numel() * scale_mma.element_size()) % (m_tiles * count) == 0
            ):
                annotate_partition(
                    scale_mma, _partition_2d(scale_mma, lcm_shards, shard_indices, outer_rows=m_tiles),
                )
            else:
                annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


def _annotate_mxfp8_dual_half(
    linear, lcm_shards: int, shard_indices: tuple[int, ...], *, local_intermediate: int, unpadded: bool,
) -> None:
    rows = _mxfp8_rows(linear)
    count = len(shard_indices)
    values = rows.values
    scale_rows = getattr(rows, "scale_rows", None)
    scale_mma = getattr(rows, "scale_mma", None)
    values_tiled = getattr(rows, "values_tiled", None)
    if (
        unpadded
        and values.is_contiguous()
        and (values.numel() * values.element_size()) % (2 * count) == 0
    ):
        annotate_partition(values, _partition_2d(values, lcm_shards, shard_indices, outer_rows=2))
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        if (
            unpadded
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % (2 * count) == 0
        ):
            annotate_partition(
                scale_rows, _partition_2d(scale_rows, lcm_shards, shard_indices, outer_rows=2),
            )
        else:
            annotate_partition(scale_rows, Opaque())
    if scale_mma is scale_rows:
        if values_tiled is not None:
            annotate_partition(values_tiled, Opaque())
        return
    if scale_mma is not None:
        if scale_mma.ndim == 3:
            if (
                unpadded
                and scale_mma.is_contiguous()
                and (scale_mma.numel() * scale_mma.element_size()) % (2 * count) == 0
            ):
                annotate_partition(
                    scale_mma, _partition_2d(scale_mma, lcm_shards, shard_indices, outer_rows=2),
                )
            else:
                annotate_partition(scale_mma, Opaque())
        elif (
            unpadded
            and local_intermediate % (128 * count) == 0
            and (scale_mma.numel() * scale_mma.element_size()) % (2 * count) == 0
        ):
            annotate_partition(scale_mma, _partition_2d(scale_mma, lcm_shards, shard_indices, outer_rows=2))
        else:
            annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


_TRELLISMX_OPAQUE_ATTRS = (
    "w13_sfb",
    "w2_sfb",
    "w13_scale_mx",
    "w2_scale_mx",
    "scale_component_packed",
    "w13_stream",
    "w2_stream",
    "w13_dummy",
    "w2_dummy",
    "w13_expert_base",
    "w2_expert_base",
    "w13_expert_base_upload",
    "w1_fp4",
    "w2_fp4",
    "w1_blockscale",
    "w2_blockscale",
)
_TRELLISMX_REPLICATED_ATTRS = (
    "ones",
    "expert_rate",
    "expert_rate_u8",
    "expert_slot_u16",
    "sentinel",
    "zero_lut",
    "zero_rotation",
    "gate_suh",
    "up_suh",
    "down_svh",
    "gate_up_suh",
    "gate_up_suh_fp16",
    "down_svh_fp16",
    "coupled_sign_draw_u8",
    "a1_gscale",
    "w1_alphas",
    "a2_gscale",
    "w2_alphas",
)


def _is_resident_trellismx_experts(experts) -> bool:
    if getattr(experts, "_trellismx_p8_runtime", None) is not None:
        return True
    from .trellismx import has_trellismx_p8_attachment

    return has_trellismx_p8_attachment(experts)


def _annotate_trellismx_experts(
    experts,
    *,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    num_experts: int,
    local_intermediate: int,
    unpadded_intermediate: bool,
) -> None:
    """Attach LCM shard partition descriptors to resident or offloaded TrellisMX P8 experts."""
    opaque = Opaque()
    replicated = Replicated()
    _annotate_tree(experts, opaque)

    components: list[object] = [experts]
    impl = getattr(experts, "_impl", None)
    if impl is not None:
        components.append(impl)
    for attr in ("p8_runtime", "_trellismx_p8_runtime"):
        rt = getattr(experts, attr, None)
        if rt is not None:
            components.append(rt)
    try:
        from b12x.moe.fused_moe.trellismx_p8 import _record, trellismx_p8_attachment
    except ImportError:
        trellismx_p8_attachment = None
        _record = None
    if trellismx_p8_attachment is not None:
        att = trellismx_p8_attachment(experts)
        if att is not None and getattr(att, "runtime", None) is not None:
            components.append(att.runtime)
    if _record is not None:
        try:
            rec = _record(experts)
        except Exception:
            rec = None
        if rec is not None:
            components.append(rec)

    count = len(shard_indices)
    seen_ids: set[int] = set()
    for comp in components:
        if id(comp) in seen_ids:
            continue
        seen_ids.add(id(comp))
        for attr in _TRELLISMX_OPAQUE_ATTRS:
            tensor = getattr(comp, attr, None)
            if isinstance(tensor, torch.Tensor):
                annotate_partition(tensor, opaque)
        for payload_attr in ("w13_csf_payload", "w2_csf_payload"):
            payload = getattr(comp, payload_attr, None)
            storage = getattr(payload, "storage", None)
            if isinstance(storage, torch.Tensor):
                annotate_partition(storage, opaque)
        for attr in _TRELLISMX_REPLICATED_ATTRS:
            tensor = getattr(comp, attr, None)
            if isinstance(tensor, torch.Tensor):
                annotate_partition(tensor, replicated)
        inter = getattr(comp, "intermediate_scales_fp16", None)
        if isinstance(inter, torch.Tensor):
            valid_shape = tuple(inter.shape) in (
                (num_experts, 3 * local_intermediate),
                (num_experts, 3, local_intermediate),
            )
            if (
                unpadded_intermediate
                and valid_shape
                and inter.is_contiguous()
                and (inter.numel() * inter.element_size()) % (num_experts * 3 * count) == 0
            ):
                annotate_partition(
                    inter,
                    _partition_2d(inter, lcm_shards, shard_indices, outer_rows=num_experts * 3),
                )
            else:
                annotate_partition(inter, opaque)


def annotate_deepseek41_weights(
    weights: ModelWeights,
    *,
    lcm_shards: int | None,
    vocabulary_parallel_sampling: bool = False,
) -> None:
    """Attach generic LCM shard partition descriptors to every declared weight tensor."""
    if lcm_shards is None or lcm_shards <= 1 or lcm_shards % weights.shard.world_size != 0:
        return
    shard = weights.shard
    text = weights.config.text
    atoms_per_rank = lcm_shards // shard.world_size
    my_shards = tuple(range(shard.rank * atoms_per_rank, (shard.rank + 1) * atoms_per_rank))
    replicated = Replicated()
    opaque = Opaque()

    vocab_size = int(text["vocab_size"])
    head_rows = (
        int(weights.head.shape[0])
        if isinstance(weights.head, torch.Tensor)
        else int(weights.head.out_features)
    )
    unpadded_vocab = (
        vocab_size % (lcm_shards * 64) == 0
        and head_rows * shard.world_size == vocab_size
    )
    o_groups = int(text["o_groups"])
    unpadded_groups = o_groups % lcm_shards == 0
    intermediate_size = int(text["moe_intermediate_size"])
    unpadded_intermediate = intermediate_size % (lcm_shards * 32) == 0
    local_intermediate = intermediate_size // shard.world_size

    if shard.world_size > 1 and "hidden_size" in text and weights.embedding.shape[1] * shard.world_size == text["hidden_size"]:
        embedding_layout = (
            partition_dim1(weights.embedding, lcm_shards, my_shards)
            if weights.embedding.shape[1] % atoms_per_rank == 0 else opaque
        )
        annotate_partition(weights.embedding, embedding_layout)
    else:
        annotate_partition(weights.embedding, replicated)
    annotate_partition(weights.norm, replicated)
    if isinstance(weights.head, torch.Tensor):
        if unpadded_vocab and weights.head.is_contiguous() and weights.head.shape[0] % len(my_shards) == 0:
            annotate_partition(weights.head, partition_dim0(weights.head, lcm_shards, my_shards))
        else:
            annotate_partition(weights.head, opaque)
    elif hasattr(weights.head, "weight") and hasattr(weights.head.weight, "scale_mma"):
        _annotate_mxfp8_dim0(weights.head, lcm_shards, my_shards, unpadded=unpadded_vocab)
    elif _is_packed_mxfp4_linear(weights.head):
        _annotate_mxfp8_dim0(weights.head, lcm_shards, my_shards, unpadded=unpadded_vocab)
    else:
        _annotate_tree(weights.head, opaque)
    certified_coarse = getattr(weights, "certified_head_coarse", None)
    if certified_coarse is not None:
        _annotate_mxfp8_dim0(certified_coarse, lcm_shards, my_shards, unpadded=unpadded_vocab)
    certified_bounds = getattr(weights, "certified_head_bounds", None)
    if certified_bounds is not None:
        if (
            unpadded_vocab
            and isinstance(certified_bounds, torch.Tensor)
            and certified_bounds.is_contiguous()
            and certified_bounds.ndim == 1
            and certified_bounds.shape[0] % len(my_shards) == 0
        ):
            annotate_partition(certified_bounds, partition_dim0(certified_bounds, lcm_shards, my_shards))
        else:
            annotate_partition(certified_bounds, opaque)

    def _annotate_layer(layer: LayerWeights, *, draft: bool) -> None:
        attn = layer.attention
        _annotate_tree(attn["qkv_a"], replicated)
        _annotate_mxfp8_dim0(attn["q_b"], lcm_shards, my_shards, unpadded=unpadded_groups)
        output = attn["output"]
        if isinstance(output, MXFP4GroupedOutputWeight) or isinstance(
            getattr(output, "wo_a", None), tuple
        ):
            for group_weight in output.wo_a:
                _annotate_mxfp4_group_member(group_weight, spec=opaque)
            _annotate_mxfp8_dim1(
                output.wo_b,
                lcm_shards,
                my_shards,
                unpadded=unpadded_groups,
                expected_k=int(output.groups) * int(text["o_lora_rank"]),
            )
            if getattr(output, "wo_a_stacked", None) is not None:
                _annotate_tree(output.wo_a_stacked, opaque)
        else:
            _annotate_wo_a(
                output.wo_a, lcm_shards, my_shards, groups=int(output.groups), unpadded=unpadded_groups,
            )
            _annotate_mxfp8_dim1(
                output.wo_b,
                lcm_shards,
                my_shards,
                unpadded=unpadded_groups,
                expected_k=int(output.groups) * int(text["o_lora_rank"]),
            )
            if getattr(output, "wo_a_stacked", None) is not None:
                _annotate_tree(output.wo_a_stacked, opaque)
        annotate_partition(attn["q_norm"], replicated)
        annotate_partition(attn["kv_norm"], replicated)
        sink = attn["sink"]
        if unpadded_groups and sink.is_contiguous() and sink.shape[0] % len(my_shards) == 0:
            annotate_partition(sink, partition_dim0(sink, lcm_shards, my_shards))
        else:
            annotate_partition(sink, opaque)
        for key in ("compressor", "index_k", "index_norm", "index_q", "index_weights"):
            if key in attn:
                _annotate_tree(attn[key], replicated)

        exp = layer.experts
        annotate_partition(exp.router, replicated)
        annotate_partition(exp.correction, replicated)
        if exp.vision_correction is not None:
            annotate_partition(exp.vision_correction, replicated)
        _annotate_mxfp8_dual_half(
            exp.shared.gate_up,
            lcm_shards,
            my_shards,
            local_intermediate=local_intermediate,
            unpadded=unpadded_intermediate,
        )
        _annotate_mxfp8_dim1(
            exp.shared.down,
            lcm_shards,
            my_shards,
            unpadded=unpadded_intermediate,
            expected_k=local_intermediate,
        )
        def _annotate_mul1_trellis(expert_weights: ExpertWeights) -> bool:
            impl = getattr(expert_weights.experts, "_impl", None)
            rep = None if impl is None else getattr(impl, "representation", None)
            rep_val = None if rep is None else getattr(rep, "value", None)
            trellis = getattr(expert_weights, "expert_trellis", None)
            if trellis is None and rep_val is not None:
                trellis = getattr(rep_val, "trellis", None)
            is_mul1 = (
                getattr(trellis, "codebook", None) == "mul1"
                or getattr(rep_val, "trellis_codebook", None) == "mul1"
            )
            if not is_mul1:
                return False
            _annotate_tree(expert_weights.experts, opaque)
            if trellis is not None:
                _annotate_tree(trellis, opaque)
            if impl is not None:
                for attr in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"):
                    tensor = getattr(impl, attr, None)
                    if isinstance(tensor, torch.Tensor):
                        annotate_partition(tensor, replicated)
            scale_owner = trellis if trellis is not None else rep_val
            if scale_owner is not None:
                for attr in ("gate_suh", "up_suh", "down_svh"):
                    tensor = getattr(scale_owner, attr, None)
                    if isinstance(tensor, torch.Tensor):
                        annotate_partition(tensor, replicated)
            return True

        if draft:
            if not _annotate_mul1_trellis(exp):
                _annotate_tree(exp.experts, opaque)
        elif getattr(exp.experts, "_is_trellis_p8", False):
            _annotate_trellismx_experts(
                exp.experts,
                lcm_shards=lcm_shards,
                shard_indices=my_shards,
                num_experts=int(text["n_routed_experts"]),
                local_intermediate=local_intermediate,
                unpadded_intermediate=unpadded_intermediate,
            )
        elif getattr(exp.experts, "_is_offloaded_layer_scales", False):
            _annotate_tree(exp.experts, replicated)
        else:
            # Resident backbone experts keep replicated unit per-expert scales while packed
            # weights and block scales follow TP-specific layouts or StridedInitializer.
            if not _annotate_mul1_trellis(exp):
                _annotate_tree(exp.experts, opaque)
                impl = getattr(exp.experts, "_impl", None)
                if impl is not None:
                    for attr in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"):
                        tensor = getattr(impl, attr, None)
                        if isinstance(tensor, torch.Tensor):
                            annotate_partition(tensor, replicated)
            if _is_resident_trellismx_experts(exp.experts):
                _annotate_trellismx_experts(
                    exp.experts,
                    lcm_shards=lcm_shards,
                    shard_indices=my_shards,
                    num_experts=int(text["n_routed_experts"]),
                    local_intermediate=local_intermediate,
                    unpadded_intermediate=unpadded_intermediate,
                )

        _annotate_tree(layer.residual, replicated)
        if layer.engram is not None:
            annotate_partition(layer.engram["weight"], replicated)
            _annotate_tree(layer.engram["projection"], opaque)
            if "projection_full" in layer.engram:
                _annotate_tree(layer.engram["projection_full"], opaque)

    for layer in weights.layers:
        _annotate_layer(layer, draft=False)

    if weights.draft is not None and isinstance(weights.draft, DSparkWeights):
        draft = weights.draft
        for layer in draft.layers:
            _annotate_layer(layer, draft=True)
        hidden_size = int(text["hidden_size"])
        quant = getattr(weights.config, "quantization", None) or {}
        block_shape = quant.get("weight_block_size", [32, 32])
        block_size = int(block_shape[0]) if block_shape else 32
        main_rows = main_projection_partition(hidden_size, shard, block_size=block_size)
        alignment = max(64, block_size)
        if (main_rows is not None or shard.world_size == 1) and hidden_size % (lcm_shards * alignment) == 0:
            _annotate_mxfp8_dim0(draft.main_projection, lcm_shards, my_shards, unpadded=True)
        elif main_rows is None and all(
            hidden_size % (w * alignment) != 0 for w in (2, 3, 4, 6) if lcm_shards % w == 0
        ):
            _annotate_tree(draft.main_projection, replicated)
        else:
            _annotate_tree(draft.main_projection, opaque)
        _annotate_tree(draft.context_kv, replicated)
        annotate_partition(draft.main_norm, replicated)
        annotate_partition(draft.norm, replicated)
        annotate_partition(draft.markov_embedding, replicated)
        if draft.confidence_head is not None:
            annotate_partition(draft.confidence_head, replicated)
        if draft.confidence_mlp is not None:
            annotate_partition(draft.confidence_mlp, replicated)
        markov = draft.markov_head
        if vocabulary_parallel_sampling:
            if isinstance(markov, torch.Tensor):
                if unpadded_vocab and markov.is_contiguous() and markov.shape[0] % len(my_shards) == 0:
                    annotate_partition(markov, partition_dim0(markov, lcm_shards, my_shards))
                else:
                    annotate_partition(markov, opaque)
            elif (
                hasattr(markov, "values")
                and hasattr(markov, "scale")
                and isinstance(markov.values, torch.Tensor)
                and isinstance(markov.scale, torch.Tensor)
            ):
                if unpadded_vocab and markov.values.shape[0] % len(my_shards) == 0:
                    annotate_partition(markov.values, partition_dim0(markov.values, lcm_shards, my_shards))
                    annotate_partition(markov.scale, partition_dim0(markov.scale, lcm_shards, my_shards))
                else:
                    _annotate_tree(markov, opaque)
            else:
                _annotate_tree(markov, opaque)
        else:
            _annotate_tree(markov, replicated)
        if draft.draft_head is not None:
            # MXFP8/MXFP4 draft heads use row-local 32-element scales; NVFP4 draft heads derive a
            # shard-local global_scale from the rank's vocabulary slice and stay Opaque.
            if hasattr(draft.draft_head, "weight") and hasattr(draft.draft_head.weight, "scale_mma"):
                _annotate_mxfp8_dim0(draft.draft_head, lcm_shards, my_shards, unpadded=unpadded_vocab)
            elif _is_packed_mxfp4_linear(draft.draft_head):
                _annotate_mxfp8_dim0(draft.draft_head, lcm_shards, my_shards, unpadded=unpadded_vocab)
            else:
                _annotate_tree(draft.draft_head, opaque)
        if draft.global_kv_tap is not None:
            _annotate_tree(draft.global_kv_tap, replicated)
    elif weights.draft is not None:
        _annotate_tree(weights.draft, opaque)

    if weights.vision is not None:
        _annotate_tree(weights.vision, replicated)
    if weights.replicated_attention is not None:
        _annotate_tree(weights.replicated_attention, replicated)
    if weights.steering is not None:
        _annotate_tree(weights.steering, replicated)
