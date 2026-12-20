# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Flash checkpoint, parameters, and tensor-parallel memory geometry."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any
import warnings
import weakref

from ignition import planning
from ignition.components.capacity import request_capacity
from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.split_draft import load_confidence_mlp_sidecar

from .config import DFLY2_ALLOW_PATTERNS, DFLY2_DRAFT_DIRECTORY, DFLY2_REPOSITORY, DFLY2_REVISION, replicated_attention_bytes
from .solospec_weights import (
    GLOBAL_KV_TAP_DEVICE_BYTES,
    default_dspark_snapshot_capacity,
    global_kv_index_state_bytes,
    global_kv_tap_graph_overhead_bytes,
    inspect_global_kv_tap_checkpoint,
)
from .tp3_policy import DeepSeek41TP3Policy


def _steering_sidecar_fingerprint(path: str | Path | None) -> str | None:
    """Return full SHA-256 hex digest of ``steering_sidecar`` bytes (or missing marker)."""
    if path is None:
        return None
    resolved = Path(path).expanduser().resolve()
    if resolved.is_file():
        return hashlib.sha256(resolved.read_bytes()).hexdigest()
    return f"missing:{resolved}"

_PREPARED_CONFIDENCE_MLP_DIGESTS: dict[int, dict[str, str]] = {}
_PREPARED_CONFIDENCE_MLP_FINALIZERS: dict[int, weakref.finalize] = {}


def _logical_confidence_mlp_path(path: str | Path) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(str(path))))


def _confidence_mlp_recipe_key(recipe) -> tuple[int, object]:
    target = RECIPE if recipe is None else recipe
    return id(target), target


def record_prepared_confidence_mlp_digest(
    path: str | Path, digest: str, *, recipe=None
) -> None:
    """Record the digest of confidence-MLP weights actually loaded by preparation."""
    logical = _logical_confidence_mlp_path(path)
    key, target = _confidence_mlp_recipe_key(recipe)
    bucket = _PREPARED_CONFIDENCE_MLP_DIGESTS.get(key)
    if bucket is None:
        bucket = {}
        _PREPARED_CONFIDENCE_MLP_DIGESTS[key] = bucket
        if target is not RECIPE:
            try:
                _PREPARED_CONFIDENCE_MLP_FINALIZERS[key] = weakref.finalize(
                    target,
                    lambda k=key: (
                        _PREPARED_CONFIDENCE_MLP_DIGESTS.pop(k, None),
                        _PREPARED_CONFIDENCE_MLP_FINALIZERS.pop(k, None),
                    ),
                )
            except TypeError:
                pass
    bucket[logical] = digest


def clear_prepared_confidence_mlp_digest(
    path: str | Path | None = None, *, recipe=None
) -> None:
    """Clear cached loaded confidence-MLP digests for a recipe instance (or all when both are None)."""
    if recipe is None and path is None:
        _PREPARED_CONFIDENCE_MLP_DIGESTS.clear()
        for finalizer in _PREPARED_CONFIDENCE_MLP_FINALIZERS.values():
            finalizer.detach()
        _PREPARED_CONFIDENCE_MLP_FINALIZERS.clear()
        return
    key, _ = _confidence_mlp_recipe_key(recipe)
    bucket = _PREPARED_CONFIDENCE_MLP_DIGESTS.get(key)
    if bucket is None:
        return
    if path is None:
        _PREPARED_CONFIDENCE_MLP_DIGESTS.pop(key, None)
        finalizer = _PREPARED_CONFIDENCE_MLP_FINALIZERS.pop(key, None)
        if finalizer is not None:
            finalizer.detach()
        return
    bucket.pop(_logical_confidence_mlp_path(path), None)
    if not bucket:
        _PREPARED_CONFIDENCE_MLP_DIGESTS.pop(key, None)
        finalizer = _PREPARED_CONFIDENCE_MLP_FINALIZERS.pop(key, None)
        if finalizer is not None:
            finalizer.detach()


def _lookup_prepared_confidence_mlp_digest(
    path: str | Path, *, recipe=None
) -> str | None:
    logical = _logical_confidence_mlp_path(path)
    key, _ = _confidence_mlp_recipe_key(recipe)
    bucket = _PREPARED_CONFIDENCE_MLP_DIGESTS.get(key)
    return None if bucket is None else bucket.get(logical)


def _prepared_confidence_mlp_digest(prepared) -> str | None:
    def _mapping_digest(value):
        getter = getattr(value, "get", None)
        if getter is None:
            return None
        digest = getter("confidence_mlp_sha256")
        return digest if isinstance(digest, str) and digest else None

    for attribute in ("server_config", "memory_report"):
        digest = _mapping_digest(getattr(prepared, attribute, None))
        if digest is not None:
            return digest
    ranks = getattr(prepared, "ranks", None)
    if ranks:
        rank0 = ranks[0]
        digest = _mapping_digest(rank0)
        if digest is not None:
            return digest
        for attribute in ("server_config", "memory_report"):
            digest = _mapping_digest(getattr(rank0, attribute, None))
            if digest is not None:
                return digest
    model = getattr(prepared, "model", None)
    if model is not None:
        for attribute in ("server_config", "memory_report"):
            digest = _mapping_digest(getattr(model, attribute, None))
            if digest is not None:
                return digest
    memory_report = getattr(prepared, "memory_report", None)
    getter = getattr(memory_report, "get", None)
    ranks_report = None if getter is None else getter("ranks")
    if ranks_report:
        digest = _mapping_digest(ranks_report[0])
        if digest is not None:
            return digest
    return None


_PREPARED_GLOBAL_KV_TAP_DIGESTS: dict[int, dict[str, str]] = {}
_PREPARED_GLOBAL_KV_TAP_FINALIZERS: dict[int, weakref.finalize] = {}


def record_prepared_global_kv_tap_digest(
    path: str | Path, digest: str, *, recipe=None
) -> None:
    """Record the composite SHA-256 digest of GlobalKVTap checkpoint loaded by preparation."""
    logical = _logical_confidence_mlp_path(path)
    key, target = _confidence_mlp_recipe_key(recipe)
    bucket = _PREPARED_GLOBAL_KV_TAP_DIGESTS.get(key)
    if bucket is None:
        bucket = {}
        _PREPARED_GLOBAL_KV_TAP_DIGESTS[key] = bucket
        if target is not RECIPE:
            try:
                _PREPARED_GLOBAL_KV_TAP_FINALIZERS[key] = weakref.finalize(
                    target,
                    lambda k=key: (
                        _PREPARED_GLOBAL_KV_TAP_DIGESTS.pop(k, None),
                        _PREPARED_GLOBAL_KV_TAP_FINALIZERS.pop(k, None),
                    ),
                )
            except TypeError:
                pass
    bucket[logical] = digest


def clear_prepared_global_kv_tap_digest(
    path: str | Path | None = None, *, recipe=None
) -> None:
    """Clear cached loaded GlobalKVTap digests for a recipe instance."""
    if recipe is None and path is None:
        _PREPARED_GLOBAL_KV_TAP_DIGESTS.clear()
        for finalizer in _PREPARED_GLOBAL_KV_TAP_FINALIZERS.values():
            finalizer.detach()
        _PREPARED_GLOBAL_KV_TAP_FINALIZERS.clear()
        return
    key, _ = _confidence_mlp_recipe_key(recipe)
    bucket = _PREPARED_GLOBAL_KV_TAP_DIGESTS.get(key)
    if bucket is None:
        return
    if path is None:
        _PREPARED_GLOBAL_KV_TAP_DIGESTS.pop(key, None)
        finalizer = _PREPARED_GLOBAL_KV_TAP_FINALIZERS.pop(key, None)
        if finalizer is not None:
            finalizer.detach()
        return
    bucket.pop(_logical_confidence_mlp_path(path), None)
    if not bucket:
        _PREPARED_GLOBAL_KV_TAP_DIGESTS.pop(key, None)
        finalizer = _PREPARED_GLOBAL_KV_TAP_FINALIZERS.pop(key, None)
        if finalizer is not None:
            finalizer.detach()


def _lookup_prepared_global_kv_tap_digest(
    path: str | Path, *, recipe=None
) -> str | None:
    logical = _logical_confidence_mlp_path(path)
    key, _ = _confidence_mlp_recipe_key(recipe)
    bucket = _PREPARED_GLOBAL_KV_TAP_DIGESTS.get(key)
    return None if bucket is None else bucket.get(logical)


def _prepared_global_kv_tap_digest(prepared) -> str | None:
    def _mapping_digest(value):
        getter = getattr(value, "get", None)
        if getter is None:
            return None
        digest = getter("global_kv_tap_sha256")
        return digest if isinstance(digest, str) and digest else None

    def _rank_digest(entry):
        digest = _mapping_digest(entry)
        if digest is not None:
            return digest
        for attribute in ("server_config", "memory_report"):
            digest = _mapping_digest(getattr(entry, attribute, None))
            if digest is not None:
                return digest
        return None

    observed: list[tuple[str, str | None]] = []
    ranks = getattr(prepared, "ranks", None)
    if ranks:
        for idx, rank_obj in enumerate(ranks):
            observed.append((f"ranks[{idx}]", _rank_digest(rank_obj)))
    memory_report = getattr(prepared, "memory_report", None)
    getter = getattr(memory_report, "get", None)
    ranks_report = None if getter is None else getter("ranks")
    if ranks_report:
        for idx, rank_rep in enumerate(ranks_report):
            observed.append((f"memory_report.ranks[{idx}]", _rank_digest(rank_rep)))

    if observed:
        non_empty = {d for _, d in observed if d is not None}
        if not non_empty:
            return None
        missing = [label for label, d in observed if d is None]
        if len(non_empty) > 1 or missing:
            raise RuntimeError(
                f"GlobalKVTap checkpoint digest mismatch across prepared ranks: {observed!r}"
            )
        return next(iter(non_empty))

    top_digests = [
        d
        for attribute in ("server_config", "memory_report")
        if (d := _mapping_digest(getattr(prepared, attribute, None))) is not None
    ]
    if len(set(top_digests)) > 1:
        raise RuntimeError(
            "GlobalKVTap checkpoint digest mismatch between server_config and memory_report: "
            f"{top_digests!r}"
        )
    return top_digests[0] if top_digests else None

_TRELLISMX_HEADROOM_OVERHEAD = 4 << 30
_STANDARD_HEADROOM_OVERHEAD = 8 << 30
_DS41_WORLD_SIZES = (1, 2, 3, 4, 6)
_DSPARK_MXFP4_DRAFT_BODY_CHOICES = ("mxfp4-shared", "mxfp4", "mxfp4-full")


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def _mxfp4_matrix_bytes(rows: int, cols: int) -> int:
    """Physical bytes for packed MXFP4 values plus swizzled F8_128x4 UE8M0 scales."""
    if type(rows) is not int or type(cols) is not int or rows < 1 or cols < 32 or cols % 32:
        raise ValueError(
            f"MXFP4 matrix geometry requires positive rows and 32-aligned columns; got {(rows, cols)}"
        )
    return rows * (cols // 2) + _align_up(rows, 128) * _align_up(cols // 32, 4)


def _mxfp8_body_matrix_bytes(
    rows: int, cols: int, *, retain_scale_rows: bool = False
) -> int:
    """Physical bytes for MXFP8 values and swizzled scales, with optional row scale storage."""
    if type(rows) is not int or type(cols) is not int or rows < 1 or cols < 32 or cols % 32:
        raise ValueError(
            f"MXFP8 matrix geometry requires positive rows and 32-aligned columns; got {(rows, cols)}"
        )
    base = rows * cols + _align_up(rows, 128) * _align_up(cols // 32, 4)
    return base + (rows * (cols // 32) if retain_scale_rows else 0)


def _mxfp8_matrix_bytes(rows: int, cols: int) -> int:
    """Physical bytes for MXFP8 values, swizzled scales, and retained row scale storage."""
    return _mxfp8_body_matrix_bytes(rows, cols, retain_scale_rows=True)


def _mxfp8_head_bytes_exact(rows: int, cols: int) -> int:
    """Exact MXFP8 head bytes matching ``exl3._mxfp8_head_bytes``."""
    return _mxfp8_matrix_bytes(rows, cols)


def _nvfp4_head_bytes_exact(rows: int, cols: int) -> int:
    """Exact NVFP4 head bytes matching ``exl3._nvfp4_head_bytes``."""
    if type(rows) is not int or type(cols) is not int or rows < 1 or cols < 16 or cols % 16:
        raise ValueError(
            f"NVFP4 head geometry requires positive rows and 16-aligned columns; got {(rows, cols)}"
        )
    return rows * (cols // 2) + _align_up(rows, 128) * _align_up(cols // 16, 4) + 4


def dspark_draft_and_certified_bytes_delta(
    world_size: int,
    *,
    include_dspark: bool,
    draft_body_quantization: str | None,
    draft_head_quantization: str | None,
    certified_lm_head: bool,
    include_draft_head_extra: bool = True,
    shared_mxfp8_head: bool = False,
    retain_body_scale_rows: bool = False,
) -> int:
    """Return the exact per-rank byte delta for DSpark draft overrides and certified-head storage.

    The resident BF16 target head is already counted in the baseline. Additional quantized draft
    heads are added from physical tensor geometry (never subtracted); MXFP4 draft bodies replace
    MXFP8 storage, so their delta subtracts the baseline MXFP8 bytes from the MXFP4 bytes.
    When ``shared_mxfp8_head`` is True (SM89 TP8 without certified LM head), the BF16 target head
    is replaced in place by the shared MXFP8 head.
    """
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive integer, got {world_size!r}")
    if draft_body_quantization not in (None, "mxfp8", *_DSPARK_MXFP4_DRAFT_BODY_CHOICES):
        raise ValueError(
            f"unsupported DSpark draft body quantization {draft_body_quantization!r}"
        )
    if draft_head_quantization not in (None, "nvfp4", "mxfp8", "mxfp4"):
        raise ValueError(
            f"unsupported DSpark draft head quantization {draft_head_quantization!r}"
        )
    shard = TensorParallelShard(0, world_size)
    local_vocab_start, local_vocab_end = shard.padded_partition(129280, alignment=64)
    local_vocab = local_vocab_end - local_vocab_start
    hidden = 5120
    first_group, last_group = shard.padded_partition(8)
    local_groups = last_group - first_group
    local_heads = local_groups * 8
    head_dim = 512
    o_lora_rank = 1024
    q_lora_rank = 1280
    kv_lora_rank = 512
    inter_start, inter_end = shard.partition(2304, alignment=32)
    local_inter = inter_end - inter_start
    draft_layers = 3

    delta = 0
    if shared_mxfp8_head and not certified_lm_head:
        delta += _mxfp8_head_bytes_exact(local_vocab, hidden) - local_vocab * hidden * 2
    elif include_dspark and include_draft_head_extra:
        if draft_head_quantization == "mxfp4":
            delta += _mxfp4_matrix_bytes(local_vocab, hidden)
        elif draft_head_quantization == "mxfp8":
            delta += _mxfp8_head_bytes_exact(local_vocab, hidden)
        elif draft_head_quantization == "nvfp4":
            delta += _nvfp4_head_bytes_exact(local_vocab, hidden)
    if include_dspark and draft_body_quantization in _DSPARK_MXFP4_DRAFT_BODY_CHOICES:
        def matrix_delta(rows: int, cols: int) -> int:
            return _mxfp4_matrix_bytes(rows, cols) - _mxfp8_body_matrix_bytes(
                rows, cols, retain_scale_rows=retain_body_scale_rows
            )

        def wo_matrix_delta(rows: int, cols: int) -> int:
            # WO weights never retain baseline MXFP8 scale_rows (_retain_wo_scale_rows() is False).
            return _mxfp4_matrix_bytes(rows, cols) - _mxfp8_body_matrix_bytes(rows, cols)

        mxfp8_down_cols = _align_up(local_inter, 64)
        mxfp4_down_cols = _align_up(local_inter, 256)
        shared_down_delta = _mxfp4_matrix_bytes(hidden, mxfp4_down_cols) - (
            _mxfp8_body_matrix_bytes(
                hidden, mxfp8_down_cols, retain_scale_rows=retain_body_scale_rows
            )
        )
        body_delta = draft_layers * (
            matrix_delta(2 * local_inter, hidden) + shared_down_delta
        )
        if draft_body_quantization in ("mxfp4", "mxfp4-full"):
            main_alignment = 64
            if world_size > 1 and hidden % (world_size * main_alignment) == 0:
                main_rows = hidden // world_size
            else:
                main_rows = hidden
            body_delta += matrix_delta(main_rows, hidden)
            body_delta += draft_layers * (
                matrix_delta(local_heads * head_dim, q_lora_rank)
                + local_groups * wo_matrix_delta(o_lora_rank, 8 * head_dim)
                + wo_matrix_delta(hidden, local_groups * o_lora_rank)
            )
        if draft_body_quantization == "mxfp4-full":
            body_delta += draft_layers * matrix_delta(q_lora_rank + kv_lora_rank, hidden)
        delta += body_delta
    if certified_lm_head:
        delta += local_vocab * 4
        if not include_dspark or draft_head_quantization != "mxfp8":
            delta += _mxfp8_head_bytes_exact(local_vocab, hidden)
    return delta


def _is_sm12x_capability(capability) -> bool:
    """Return True only for SM120 or SM121 (the supported MXFP4 DSpark GPUs)."""
    try:
        return (int(capability[0]), int(capability[1])) in ((12, 0), (12, 1))
    except (TypeError, ValueError, IndexError):
        return False


def _rank_costs_table(
    state_row_bytes: int,
    *,
    low_overhead_worlds: tuple[int, ...] = (1,),
    worlds: tuple[int, ...] = _DS41_WORLD_SIZES,
    tp8_graph_bytes: int | None = None,
) -> MappingProxyType[int, RankCosts]:
    costs = {
        world: RankCosts(
            state_row_bytes,
            113_920,
            _TRELLISMX_HEADROOM_OVERHEAD if world in low_overhead_worlds else _STANDARD_HEADROOM_OVERHEAD,
        )
        for world in worlds
    }
    if tp8_graph_bytes is not None:
        costs[8] = RankCosts(state_row_bytes, 113_920, tp8_graph_bytes)
    return MappingProxyType(costs)


def _sm89_group(context: ParameterContext) -> bool:
    return bool(context.gpus) and all(gpu.capability == (8, 9) for gpu in context.gpus)


@dataclass(frozen=True)
class DeepSeek41Checkpoint(Checkpoint):
    """DeepSeek V4.1 checkpoint carrying authoritative TrellisMX, EXL3, or pre-encoded MXFP4 CSF metadata."""

    trellismx_sidecar_bytes: int | None = None
    preencoded_mxfp4_csf: bool = False
    exl3_codebook: str | None = None
    exl3_replicated_bytes: int = 0
    exl3_draft_replicated_bytes: int = 0
    exl3_estimate: Any | None = None


def _trellismx_sidecar_bytes(checkpoint: Checkpoint | None) -> int | None:
    return getattr(checkpoint, "trellismx_sidecar_bytes", None)


def _is_exl3_checkpoint(checkpoint: Checkpoint | None) -> bool:
    return getattr(checkpoint, "exl3_codebook", None) is not None


def _preencoded_mxfp4_csf(checkpoint: Checkpoint | None) -> bool:
    return bool(getattr(checkpoint, "preencoded_mxfp4_csf", False))


def _resolve_dfly2_checkpoint(snapshot, plan) -> tuple[str, bool]:
    from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

    local = Path(snapshot) / DFLY2_DRAFT_DIRECTORY
    if has_draft_checkpoint_files(local, allow_sharded=True):
        return str(local), True
    from huggingface_hub import snapshot_download

    return (
        str(
            snapshot_download(
                DFLY2_REPOSITORY,
                revision=DFLY2_REVISION,
                cache_dir=plan.hub_cache,
                allow_patterns=DFLY2_ALLOW_PATTERNS,
            )
        ),
        False,
    )


@dataclass(frozen=True)
class _DeepSeek41OffloadParameters(TieredMoeOffloadParameters):
    def _preserves_parent_offload_concurrency(self, context: ParameterContext) -> bool:
        return (
            context.root is not None
            and getattr(context.root, "resident_max_concurrency", None) is not None
            and self.offload_max_concurrency is None
        )

    def status_parts(self, context: ParameterContext) -> list[str]:
        if (
            self.enabled
            and self.default_multi_gpu_predictor is None
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            return replace(self, default_multi_gpu_predictor="none").status_parts(context)
        return super().status_parts(context)


@dataclass(frozen=True)
class _DeepSeek41ScaleCompressionParameters(ExpertScaleCompressionParameters):
    """Clear the implicit CSF default only when the checkpoint declares no scale-compressed encoding (EXL3)."""

    def is_implicit_default(self, context: ParameterContext) -> bool:
        return (
            super().is_implicit_default(context)
            and context.checkpoint is not None
            and not context.checkpoint.scale_compressed_device_bytes
        )


@dataclass(frozen=True)
class DeepSeek41Parameters(RecipeParameters):
    """Preparation parameters for DeepSeek V4.1 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = _DeepSeek41ScaleCompressionParameters(
        encoding="csf", implicit_default=True,
    )
    tiered_moe_offload: TieredMoeOffloadParameters = _DeepSeek41OffloadParameters(
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8", "mxfp4"),
        draft_body_choices=("mxfp8", "mxfp4-shared", "mxfp4", "mxfp4-full"),
        draft_body_methods=("dspark", "dflash2", "dfly2"),
        default_method="dspark",
        markov_head_choices=("nvfp4", "fp8"),
    )
    mla_compute_mode: str = param(
        "bf16",
        flag="--mla-compute-mode",
        group="advanced options",
        choices=("auto", "bf16"),
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="constrain MLA arithmetic while retaining packed KV storage and compatible kernel tuning",
    )
    vocabulary_parallel_sampling: bool = param(
        False,
        flag="--vocabulary-parallel-sampling",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.vocabulary_parallel_sampling",
        requires_speculation=True,
        default_label="full-vocabulary sampling",
        help="prepare vocabulary-sharded DSpark proposals and block rejection sampling",
        status_label=lambda v: "vocabulary-parallel block sampling" if v else None,
        in_dict=False,
    )
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible prefill branch outputs into one contiguous row shard per rank,"
             " run row-local residual mixing on that shard, and gather normalized branch inputs back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    row_shard_attention: bool = param(
        False,
        flag="--row-shard-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="also run eligible prefill attention layers on each rank's row shard using"
             " replicated attention projections and KV gathers; requires --row-shard-prefill",
        status_label=lambda v: "row-sharded attention" if v else None,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a safetensors steering sidecar removing a layer direction from attention and shared-expert outputs, scaled per request by core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    packed_prefill: bool = param(
        False,
        flag="--packed-prefill",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="prepare packed multi-request text-only terminal prefill graphs for concurrent"
             " short and prefix-warmed prompt bursts",
        status_label=lambda v: "packed prefill" if v else None,
    )
    certified_lm_head: bool = param(
        False,
        flag="--certified-lm-head",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="prepare a bit-exact Cauchy-Schwarz certified LM head using coarse MXFP8 pruning "
             "and CTA-masked BF16 GEMV on decode/verify (M <= 16)",
        status_label=lambda v: "certified LM head" if v else None,
    )
    confidence_mlp_path: str | None = param(
        None,
        flag="--confidence-mlp-path",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a 5,536-byte little-endian FP32 residual confidence MLP sidecar "
             "(mu[15], sd[15], w1[64x15], b1[64], w2[5x64], b2[5], a[5])",
        status_label=lambda v: f"confidence MLP ({Path(v).name})" if v else None,
    )
    coupled_gumbel_speculation: bool = param(
        False,
        flag="--coupled-gumbel-speculation",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="share the direct target Gumbel-max noise stream between DSpark draft proposals, "
             "speculative verification, and the certified LM head (CERT=2 at T > 0)",
        status_label=lambda v: "coupled Gumbel speculation" if v else None,
    )
    coupled_gumbel_draft_temperature: float = param(
        0.8,
        flag="--coupled-gumbel-draft-temperature",
        metavar="TD",
        value_type=float,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="positive finite draft temperature scale Td for coupled Gumbel proposal sampling",
        status_label=lambda v: f"coupled Gumbel draft Td {v:g}" if v != 0.8 else None,
    )
    copy_drafting: bool = param(
        False,
        flag="--copy-drafting",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="override eligible greedy or coupled-Gumbel speculative drafts with device-guarded "
             "prompt-copied tokens and prepare solo wide copy-only verification graphs",
        status_label=lambda v: "copy drafting" if v else None,
    )
    global_kv_tap_checkpoint: str | None = param(
        None,
        flag="--global-kv-tap-checkpoint",
        metavar="DIR",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a Stage-1 GlobalKVTap + distilled MTP checkpoint directory "
             "(mtp_merged.safetensors + global_kv_tap.safetensors + global_kv_tap_config.json)",
        status_label=lambda v: f"global KV tap ({Path(v).name})" if v else None,
    )
    resident_max_concurrency: int | None = param(
        None,
        flag="--resident-max-concurrency",
        metavar="N",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="override --max-concurrency (and scale explicit speculative budgets) on non-offload"
             " resident entries in a unified offload+resident export",
        status_label=lambda v: f"resident max concurrency {v}" if v is not None else None,
        in_dict=False,
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    # Single-host PCIe TP=3 requires TP=3 support in b12x DcpAllToAll; cross-host RoCE ranks
    # (multi_host=True, including SM121 GB10 hosts) use roce_oneshot collectives, which support
    # TP3 alongside TP4/TP6.
    vocabulary_parallel_world_sizes: tuple[int, ...] = (2, 4, 6)
    row_shard_prefill_world_sizes: tuple[int, ...] = (2, 4)

    @staticmethod
    def _pcie_dcp_supports_tp3() -> bool:
        try:
            from b12x.comm.pcie.pcie_dcp_a2a import SUPPORTED_WORLD_SIZES
            return 3 in SUPPORTED_WORLD_SIZES
        except Exception:
            return False

    def _requires_multi_rank_vp_flags(self) -> tuple[str, ...]:
        """Return active vocabulary-parallel flags that require TP >= 2."""
        flags: list[str] = []
        if self.copy_drafting:
            flags.append("--copy-drafting")
        if self.coupled_gumbel_speculation:
            flags.append("--coupled-gumbel-speculation")
        if self.confidence_mlp_path is not None:
            flags.append("--confidence-mlp-path")
        return tuple(flags)

    def _allowed_vocabulary_parallel_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        if _sm89_group(context):
            return (8,)
        sizes = list(self.vocabulary_parallel_world_sizes)
        if (
            self.multi_host
            or (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus))
            or self._pcie_dcp_supports_tp3()
        ):
            sizes.append(3)
        if (
            self.tiered_moe_offload.enabled
            and not self._requires_multi_rank_vp_flags()
            and not (self.speculation is not None and self.speculation.method == "dfly2")
        ):
            sizes.append(1)
        return tuple(sorted(set(sizes)))

    def _allowed_row_shard_prefill_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        if _sm89_group(context):
            return (8,)
        if (
            self.multi_host
            or (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus))
            or self._pcie_dcp_supports_tp3()
        ):
            return tuple(sorted({3, *self.row_shard_prefill_world_sizes}))
        return self.row_shard_prefill_world_sizes

    def _is_unified_offload_export(self, context: ParameterContext) -> bool:
        return (
            self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.offload_only
            and getattr(context, "command", None) == "export"
        )

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if type(self.packed_prefill) is not bool:
            raise TypeError("packed_prefill must be a boolean")
        if type(self.certified_lm_head) is not bool:
            raise TypeError("certified_lm_head must be a boolean")
        if type(self.coupled_gumbel_speculation) is not bool:
            raise TypeError("coupled_gumbel_speculation must be a boolean")
        if type(self.copy_drafting) is not bool:
            raise TypeError("copy_drafting must be a boolean")
        if self.confidence_mlp_path is not None and not isinstance(self.confidence_mlp_path, (str, Path)):
            raise TypeError("confidence_mlp_path must be a string, pathlib.Path, or None")
        if self.resident_max_concurrency is not None and (
            isinstance(self.resident_max_concurrency, bool)
            or not isinstance(self.resident_max_concurrency, int)
            or self.resident_max_concurrency < 1
        ):
            raise ValueError("resident_max_concurrency must be a positive integer")
        if self.vocabulary_parallel_sampling and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("vocabulary-parallel sampling requires positive learned draft depth")
        if self.vocabulary_parallel_sampling and self.draft_quantization.markov_head_quantization == "nvfp4":
            raise ValueError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")

    @staticmethod
    def _is_single_gpu_probe(gpus: tuple[Any, ...]) -> bool:
        """Return whether ``gpus`` is Ignition auto-selection probing one device (replicated or TP=1)."""
        return bool(gpus) and len({gpu.index for gpu in gpus}) == 1

    def resolve_policy(
        self,
        context: ParameterContext | None = None,
        *,
        world_size: int | None = None,
        trellismx: bool | None = None,
        is_sm121: bool | None = None,
        is_roce: bool | None = None,
    ) -> DeepSeek41TP3Policy:
        """Resolve the typed SM120 / TP=1..4 (MXFP4 & TrellisMX) memory, prefill, and decode policy."""
        world = world_size if world_size is not None else (
            context.world_size if context is not None and context.world_size is not None else 4
        )
        gpus = () if context is None else tuple(context.gpus or ())
        is_sm103 = bool(gpus and all(gpu.capability == (10, 3) for gpu in gpus))
        is_sm89 = bool(gpus and all(gpu.capability == (8, 9) for gpu in gpus)) or (not gpus and int(world) == 8)
        resolved_sm121 = (
            bool(gpus and all(gpu.capability == (12, 1) for gpu in gpus))
            if is_sm121 is None
            else bool(is_sm121)
        )
        if is_roce is None:
            gpu_hosts = {
                host
                for gpu in gpus
                if (host := getattr(gpu, "host", None)) is not None
            }
            resolved_roce = bool(self.multi_host) or len(gpu_hosts) > 1
        else:
            resolved_roce = bool(is_roce)
        is_trellismx = (
            bool(trellismx)
            if trellismx is not None
            else (
                context is not None
                and not _is_exl3_checkpoint(context.checkpoint)
                and _trellismx_sidecar_bytes(context.checkpoint) is not None
            )
        )
        resident_budget = min((gpu.total_bytes for gpu in gpus), default=None)
        lcm_shards = None if context is None else getattr(context, "lcm_shards", None)
        multi_tp = bool(lcm_shards is not None and int(lcm_shards) != int(world))
        offload_enabled = bool(self.tiered_moe_offload.enabled)
        shared_extents = bool(not offload_enabled and self.tiered_moe_offload.uses_shared_extents)
        spec = self.speculation
        return DeepSeek41TP3Policy.resolve(
            world_size=world,
            prefill_chunk_size=self.prefill_chunk,
            row_shard_prefill=self.row_shard_prefill,
            row_shard_attention=self.row_shard_attention,
            packed_prefill=self.packed_prefill,
            vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
            stream_overlap=self.stream_overlap.enabled,
            dspark=spec is not None,
            mtp_only=bool(spec and spec.mtp_only),
            is_dfly2=bool(spec and spec.method == "dfly2"),
            is_sm103=is_sm103,
            is_sm89=is_sm89,
            is_sm121=resolved_sm121,
            is_roce=resolved_roce,
            tiered_offload=offload_enabled,
            shared_extents=shared_extents,
            multi_tp=multi_tp,
            trellismx=is_trellismx,
            speculative_graph_budget=int(spec.graph_budget) if (spec is not None and spec.graph_budget is not None) else 64,
            resident_budget_bytes=resident_budget,
            certified_lm_head=self.certified_lm_head,
        )

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        is_trellismx = _trellismx_sidecar_bytes(context.checkpoint) is not None
        is_exl3 = _is_exl3_checkpoint(context.checkpoint)
        if any(gpu.capability == (8, 9) for gpu in context.gpus):
            if not _sm89_group(context):
                raise UsageError("DeepSeek V4.1 SM89 preparation requires a homogeneous TP8 group; select --gpus")
            sizes = tuple(size for size in sizes if size == 8)
        else:
            sizes = tuple(size for size in sizes if size != 8)
        is_sm103 = bool(context.gpus and all(gpu.capability == (10, 3) for gpu in context.gpus))
        if is_exl3:
            # EXL3 MUL1 Hadamard blocks (128 channels) require moe_intermediate_size (2304) % (size * 128) == 0.
            sizes = tuple(size for size in sizes if 2304 % (size * 128) == 0)
            if context.gpus:
                eligible_gpus = tuple(gpu for gpu in context.gpus if gpu.capability != (10, 3))
                if not eligible_gpus:
                    raise UsageError(
                        "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
                    )
                if len(eligible_gpus) < len(context.gpus):
                    # On mixed SM103 + SM120/SM121 hosts, cap automatic world sizes to the eligible
                    # non-SM103 devices and skip smaller sizes that cannot fit on any eligible subset
                    # so Ignition does not fall back to mixing an SM103 device into a smaller group.
                    sizes = tuple(size for size in sizes if size <= len(eligible_gpus))
                    if context.recipe is not None and context.checkpoint is not None:
                        viable: list[int] = []
                        for size in sizes:
                            fitting_count = 0
                            for gpu in eligible_gpus:
                                try:
                                    if planning.fit(
                                        context.recipe,
                                        context.checkpoint,
                                        (gpu,) * size,
                                        parameters=self,
                                        explicit_flags=context.explicit_flags,
                                    ).fits:
                                        fitting_count += 1
                                        if fitting_count >= size:
                                            viable.append(size)
                                            break
                                except UsageError:
                                    continue
                        if viable:
                            sizes = tuple(viable)
        if not self.tiered_moe_offload.enabled:
            if not is_sm103 and not is_exl3:
                sizes = tuple(size for size in sizes if size != 1)
            if not is_trellismx and not is_exl3:
                sizes = tuple(size for size in sizes if size != 2)
        if self.vocabulary_parallel_sampling:
            allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_vocab)
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_row_shard)
        if self._requires_multi_rank_vp_flags():
            sizes = tuple(size for size in sizes if size > 1)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.certified_lm_head and any(gpu.capability == (10, 3) for gpu in context.gpus):
            raise UsageError(
                "--certified-lm-head is not supported on SM103; select SM120, SM121, or SM89 GPUs"
            )
        if self.coupled_gumbel_speculation and any(
            gpu.capability == (10, 3) for gpu in context.gpus
        ):
            raise UsageError(
                "--coupled-gumbel-speculation is not supported on SM103 reference preparation; "
                "select SM120, SM121, or SM89 GPUs"
            )
        if (
            isinstance(self.coupled_gumbel_draft_temperature, bool)
            or not isinstance(self.coupled_gumbel_draft_temperature, (int, float))
            or not math.isfinite(float(self.coupled_gumbel_draft_temperature))
            or float(self.coupled_gumbel_draft_temperature) <= 0.0
        ):
            raise UsageError(
                "--coupled-gumbel-draft-temperature must be a finite positive number"
            )
        if self.coupled_gumbel_speculation:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError(
                    "--coupled-gumbel-speculation requires positive speculative draft depth"
                )
            if not self.vocabulary_parallel_sampling:
                raise UsageError(
                    "--coupled-gumbel-speculation requires --vocabulary-parallel-sampling"
                )
        if self.confidence_mlp_path is not None:
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError(
                    "--confidence-mlp-path is not supported on SM103; "
                    "select SM120, SM121, or SM89 GPUs"
                )
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError(
                    "--confidence-mlp-path requires positive speculative draft depth"
                )
            if self.speculation.method == "dfly2":
                raise UsageError(
                    "--confidence-mlp-path does not support --speculative-method dfly2"
                )
            if not self.vocabulary_parallel_sampling:
                raise UsageError(
                    "--confidence-mlp-path requires --vocabulary-parallel-sampling"
                )
            try:
                load_confidence_mlp_sidecar(Path(self.confidence_mlp_path).expanduser())
            except (ValueError, OSError, TypeError) as exc:
                raise UsageError(f"--confidence-mlp-path: {exc}") from exc
        if self.copy_drafting:
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError(
                    "--copy-drafting is not supported on SM103 reference preparation; "
                    "select SM120, SM121, or SM89 GPUs"
                )
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError(
                    "--copy-drafting requires positive speculative draft depth"
                )
            if not self.vocabulary_parallel_sampling:
                raise UsageError(
                    "--copy-drafting requires --vocabulary-parallel-sampling"
                )
        if self.global_kv_tap_checkpoint is not None:
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError(
                    "--global-kv-tap-checkpoint is not supported on SM103; "
                    "select SM120, SM121, or SM89 GPUs"
                )
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError(
                    "--global-kv-tap-checkpoint requires positive DSpark draft depth"
                )
            if self.speculation.method == "dfly2":
                raise UsageError(
                    "--global-kv-tap-checkpoint does not support --speculative-method dfly2"
                )
            try:
                inspect_global_kv_tap_checkpoint(
                    Path(self.global_kv_tap_checkpoint).expanduser(), verify_sha256=True
                )
            except (ValueError, OSError, TypeError, KeyError) as exc:
                raise UsageError(f"--global-kv-tap-checkpoint: {exc}") from exc
            if self.confidence_mlp_path is not None:
                warnings.warn(
                    "--confidence-mlp-path is combined with --global-kv-tap-checkpoint: stock "
                    "cfmlp_wave12.bin was calibrated on stock DSpark confidence_head logits, "
                    "whereas Stage-1 GlobalKVTap retrains mtp.2.confidence_head; omit "
                    "--confidence-mlp-path or supply a sidecar re-fitted on GlobalKVTap rollouts.",
                    UserWarning,
                    stacklevel=2,
                )
        vp_flags = self._requires_multi_rank_vp_flags()
        if vp_flags and (
            (context.world_size is not None and context.world_size <= 1)
            or (self.tensor_parallel is not None and self.tensor_parallel <= 1)
            or (
                context.gpus
                and len(context.gpus) <= 1
                and not self._is_single_gpu_probe(context.gpus)
            )
        ):
            raise UsageError(f"{', '.join(vp_flags)} requires tensor parallelism (TP >= 2)")
        if _is_exl3_checkpoint(context.checkpoint):
            # Reject multi-GPU selections that include any SM103 device. Single-GPU probes from
            # Ignition automatic selection are disqualified via adjust_headroom_bytes so mixed
            # SM120/SM121 + SM103 hosts can still select eligible GPUs; homogeneous or explicit
            # single-GPU SM103 selections are rejected in filter_world_sizes and prepare().
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not self._is_single_gpu_probe(context.gpus)
            ):
                raise UsageError(
                    "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
                )
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload is not supported for DeepSeek V4.1 EXL3 checkpoints")
            if self.tiered_moe_offload.extents_dir is not None:
                raise UsageError("--offload-extents-dir is not supported for DeepSeek V4.1 EXL3 checkpoints")
            exl3_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
            if exl3_world is not None and 2304 % (exl3_world * 128) != 0:
                raise UsageError(
                    f"DeepSeek V4.1 EXL3 requires world size dividing moe_intermediate_size/128 "
                    f"(got TP={exl3_world}; supported: 1, 2, 3, 6)"
                )
        if (
            self.draft_quantization.draft_body_quantization in _DSPARK_MXFP4_DRAFT_BODY_CHOICES
            or self.draft_quantization.draft_head_quantization == "mxfp4"
        ) and context.gpus and any(
            not _is_sm12x_capability(gpu.capability) for gpu in context.gpus
        ):
            raise UsageError("MXFP4 DSpark draft quantization requires SM120 or SM121 GPUs")
        tp8 = context.world_size == 8 or any(gpu.capability == (8, 9) for gpu in context.gpus)
        if tp8 and (context.world_size not in (None, 8) or not _sm89_group(context)):
            raise UsageError("DeepSeek V4.1 TP8 requires eight SM89 GPUs on one host")
        if tp8:
            if self.roce_ring or self.roce_chain:
                raise UsageError("DeepSeek V4.1 TP8 requires single-host PCIe collectives")
            if self.vision is None or self.vision.language_model_only:
                raise UsageError("DeepSeek V4.1 TP8 requires the MoonViT vision encoder")
            if self.speculation is not None and self.speculation.method == "dfly2":
                raise UsageError("DeepSeek V4.1 TP8 does not support DFly2")
            if (
                self.tiered_moe_offload.uses_shared_extents
                or _trellismx_sidecar_bytes(context.checkpoint) is not None
                or _is_exl3_checkpoint(context.checkpoint)
            ):
                raise UsageError("DeepSeek V4.1 TP8 requires resident experts without TrellisMX or EXL3")
            if self.draft_quantization.draft_head_quantization not in (None, "mxfp8"):
                raise UsageError("DeepSeek V4.1 SM89 TP8 requires a BF16 or MXFP8 draft head")
            if self.draft_quantization.draft_body_quantization is not None:
                raise UsageError("DeepSeek V4.1 SM89 TP8 does not support draft body quantization")
            if self.draft_quantization.markov_head_quantization not in (None, "fp8"):
                raise UsageError("DeepSeek V4.1 SM89 TP8 requires BF16 or FP8 Markov weights")
            if self.mla_compute_mode != "auto":
                raise UsageError("DeepSeek V4.1 SM89 TP8 requires --mla-compute-mode auto")
        method = self.draft_quantization.effective_method(self.speculation)
        if self.speculation is not None and method == "dfly2":
            if self.speculation.draft_tokens < 1:
                raise UsageError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if self.speculation.draft_tokens > 5:
                raise UsageError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.vocabulary_parallel_sampling:
                raise UsageError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.draft_quantization.markov_head_quantization is not None:
                raise UsageError("DeepSeek V4.1 DFly2 has no Markov transition head")
            if self.draft_quantization.draft_body_quantization not in (None, "mxfp8"):
                raise UsageError("DeepSeek V4.1 DFly2 draft body quantization must be None or 'mxfp8'")
            if self.draft_quantization.draft_head_quantization == "mxfp4":
                raise UsageError(
                    "DeepSeek V4.1 DFly2 does not support --draft-head-quantization mxfp4"
                )
        elif method in (None, "dspark"):
            if self.draft_quantization.draft_body_quantization not in (None, *_DSPARK_MXFP4_DRAFT_BODY_CHOICES):
                raise UsageError(
                    "DeepSeek V4.1 DSpark draft body quantization must be None, 'mxfp4-shared', "
                    "'mxfp4', or 'mxfp4-full'"
                )
        elif self.draft_quantization.draft_body_quantization is not None:
            raise UsageError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        if self.vocabulary_parallel_sampling:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("vocabulary-parallel sampling requires positive learned draft depth")
            if self.draft_quantization.markov_head_quantization == "nvfp4":
                raise UsageError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")
            if context.world_size is not None:
                allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
                if context.world_size not in allowed_vocab:
                    allowed = " or ".join(map(str, allowed_vocab))
                    raise UsageError(
                        f"--vocabulary-parallel-sampling has no TP{context.world_size} gather; select {allowed} GPUs"
                    )
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            if context.world_size == 1 and any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("reference SM103 preparation does not support --steering-sidecar")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise UsageError("--row-shard-attention requires --row-shard-prefill")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill and not self._is_unified_offload_export(context):
            raise UsageError("--enable-offload cannot accompany --row-shard-prefill")
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
                if context.world_size not in allowed_row_shard:
                    supported = ", ".join(map(str, allowed_row_shard))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not (_is_exl3_checkpoint(context.checkpoint) and self._is_single_gpu_probe(context.gpus))
            ):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")
        if self.resident_max_concurrency is not None and self.tiered_moe_offload.offload_max_concurrency is not None:
            raise UsageError("--resident-max-concurrency cannot accompany --offload-max-concurrency")
        if _preencoded_mxfp4_csf(context.checkpoint):
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload is not supported for pre-encoded MXFP4 CSF checkpoints")
            lcm_shards = getattr(context, "lcm_shards", None)
            if self.tiered_moe_offload.extents_dir is not None and (lcm_shards is None or int(lcm_shards) <= 1):
                raise UsageError("--offload-extents-dir is not supported for pre-encoded MXFP4 CSF checkpoints")

    def _supports_shared_extents_gpus(self, context: ParameterContext) -> bool:
        """True when context GPUs are unspecified or all support SM120/SM121 shared extents."""
        gpus = tuple(getattr(context, "gpus", None) or ())
        return not gpus or self.tiered_moe_offload.supports_gpus(gpus)

    def _uses_canonical_resident_csf(self, context: ParameterContext) -> bool:
        """True when resident canonical LCM shared-extent MXFP4 keeps per-TP CSF scales."""
        lcm_shards = getattr(context, "lcm_shards", None)
        is_resident_budget = (
            not self.tiered_moe_offload.enabled
            or self._is_unified_offload_export(context)
        )
        return (
            is_resident_budget
            and self.tiered_moe_offload.uses_shared_extents
            and self._supports_shared_extents_gpus(context)
            and lcm_shards is not None
            and int(lcm_shards) > 1
            and self.expert_scale_compression.encoding == "csf"
            and not _is_exl3_checkpoint(getattr(context, "checkpoint", None))
            and _trellismx_sidecar_bytes(getattr(context, "checkpoint", None)) is None
        )

    def unified_export_entries(
        self, context: ParameterContext, *, kernel_cache, staging_dir=None,
    ):
        entries = super().unified_export_entries(
            context, kernel_cache=kernel_cache, staging_dir=staging_dir,
        )
        if entries is None or (not self.row_shard_prefill and self.resident_max_concurrency is None):
            return entries
        adjusted = []
        for entry in entries:
            child_params = entry.parameters
            strip_flags = list(entry.strip_flags)
            extra_args = list(entry.extra_args)
            if self.resident_max_concurrency is not None:
                strip_flags.append("--resident-max-concurrency")
                child_params = replace(child_params, resident_max_concurrency=None)
            if child_params.tiered_moe_offload.enabled:
                if self.row_shard_prefill:
                    child_params = replace(
                        child_params,
                        row_shard_prefill=False,
                        row_shard_attention=False,
                    )
                    strip_flags.extend(("--row-shard-prefill", "--row-shard-attention"))
            elif self.resident_max_concurrency is not None:
                target_mc = int(self.resident_max_concurrency)
                base_mc = int(child_params.max_concurrency)
                spec = child_params.speculation
                if spec is not None and base_mc > 0 and target_mc != base_mc:
                    new_cap = (
                        max(spec.draft_tokens + 1, (spec.token_capacity * target_mc + base_mc - 1) // base_mc)
                        if spec.token_capacity is not None
                        else None
                    )
                    new_budget = (
                        max(1, (spec.graph_budget * target_mc + base_mc - 1) // base_mc)
                        if spec.graph_budget is not None
                        else None
                    )
                    spec = replace(spec, token_capacity=new_cap, graph_budget=new_budget)
                child_params = replace(child_params, max_concurrency=target_mc, speculation=spec)
                strip_flags.extend((
                    "--max-concurrency",
                    "--speculative-token-capacity",
                    "--speculative-graph-budget",
                ))
                extra_args.extend(("--max-concurrency", str(target_mc)))
                if spec is not None and spec.token_capacity is not None:
                    extra_args.extend(("--speculative-token-capacity", str(spec.token_capacity)))
                if spec is not None and spec.graph_budget is not None:
                    extra_args.extend(("--speculative-graph-budget", str(spec.graph_budget)))
            adjusted.append(replace(
                entry,
                parameters=child_params,
                strip_flags=tuple(dict.fromkeys(strip_flags)),
                extra_args=tuple(extra_args),
            ))
        return tuple(adjusted)

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        headroom_bytes = super().adjust_headroom_bytes(headroom_bytes, context)
        if (
            _is_exl3_checkpoint(context.checkpoint)
            and any(gpu.capability == (10, 3) for gpu in context.gpus)
        ):
            # Mark SM103 probes non-fitting during automatic selection on mixed hosts.
            return max(headroom_bytes, max(gpu.free_bytes for gpu in context.gpus) + 1)
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 2
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            # TP=2 resident 2.35 bpw TrellisMX keeps ~1.95 GiB free before tuning; _TUNING_GROWTH_BYTES
            # (1 GiB) already reserves physical headroom while plan.reserve_bytes still adds on top.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.uses_shared_extents
            and context.world_size == 3
            and self.expert_scale_compression.encoding == "csf"
            and _trellismx_sidecar_bytes(context.checkpoint) is None
            and self.resolve_policy(context).memory.tight_vram_export
        ):
            # TP=3 all-resident (HOT=384) CSF MXFP4 on 96 GiB SM120 GPUs reserves physical
            # headroom via tight tuning growth + VMM scratch splitting; drop base planning
            # headroom so large chunks (up to PREFILL=18432) preserve >= 2.1M KV tokens.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 4
            and self.tiered_moe_offload.uses_shared_extents
            and not self._uses_canonical_resident_csf(context)
            and not _preencoded_mxfp4_csf(context.checkpoint)
            and context.gpus
            and all(
                gpu.capability == (12, 0) and not getattr(gpu, "integrated", False)
                for gpu in context.gpus
            )
            and min(gpu.total_bytes for gpu in context.gpus) <= (100 << 30)
        ):
            # TP=4 shared-slab MXFP4 on 96 GiB discrete SM120 GPUs keeps ~2.72 GiB free before
            # tuning at concurrency 64; _TUNING_GROWTH_BYTES (1 GiB) reserves base physical
            # headroom while plan.reserve_bytes adds on top, so subtract only the base planning
            # headroom and preserve chunk-size headroom above 4,096 tokens.
            return max(0, headroom_bytes - planning.HEADROOM_BYTES)
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 8
            and context.gpus
            and all(
                gpu.capability == (8, 9) and not getattr(gpu, "integrated", False)
                for gpu in context.gpus
            )
            and min(gpu.total_bytes for gpu in context.gpus) <= (52 << 30)
            and self.prefill_chunk > planning.HEADROOM_CHUNK_TOKENS
        ):
            # TP=8 on 48 GiB discrete SM89 GPUs with prefill_chunk > 4096 (e.g. 8192) keeps
            # ~2.42 GiB free before tuning; _TUNING_GROWTH_BYTES (1 GiB) already reserves base
            # physical headroom while plan.reserve_bytes adds on top, so subtract only base
            # planning headroom and preserve chunk-size headroom above 4,096 tokens.
            return max(0, headroom_bytes - planning.HEADROOM_BYTES)
        return headroom_bytes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if (
            self.speculation is not None
            and self.speculation.method == "dspark"
            and context.checkpoint is not None
            and context.checkpoint.ranks is not None
            and context.world_size in context.checkpoint.ranks
        ):
            # Explicit --speculative-method dspark names the checkpoint integrated DSpark draft;
            # preserve checkpoint-specific rank costs (such as EXL3/TrellisMX TP1/TP2 graph budgets).
            costs = context.checkpoint.ranks[context.world_size]
        costs = super().adjust_rank_costs(costs, context)
        if context.world_size is None:
            return costs
        if not _is_exl3_checkpoint(context.checkpoint):
            policy = self.resolve_policy(context)
            if policy.memory.graph_overhead_bytes is not None:
                costs = replace(costs, graph_bytes=min(costs.graph_bytes, policy.memory.graph_overhead_bytes))
        method = self.draft_quantization.effective_method(self.speculation)
        include_dspark = self.speculation is not None and method in (None, "dspark")
        if include_dspark and self.global_kv_tap_checkpoint is not None:
            costs = replace(
                costs,
                graph_bytes=costs.graph_bytes
                + global_kv_tap_graph_overhead_bytes(
                    request_capacity=request_capacity(self.max_concurrency),
                    world_size=context.world_size,
                    multi_host=bool(self.multi_host),
                ),
            )
        return costs

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        shared_extents_active = (
            self.tiered_moe_offload.uses_shared_extents
            and self._supports_shared_extents_gpus(context)
        )
        if (
            shared_extents_active
            and not self._uses_canonical_resident_csf(context)
            and not _preencoded_mxfp4_csf(context.checkpoint)
            and context.recipe is not None
            and context.checkpoint is not None
            and context.world_size is not None
        ):
            # Single-slab shared and offloaded backbone routed experts bypass CSF scale
            # compression; start from native device bytes so CSF backbone scale savings are not subtracted.
            base = context.recipe.base_weights_bytes(
                context.checkpoint, context.world_size, self.speculation,
            )
            offload_params = self.tiered_moe_offload
            sidecar_bytes = _trellismx_sidecar_bytes(context.checkpoint)
            if sidecar_bytes is not None:
                offload_params = replace(offload_params, offloaded_expert_bytes=sidecar_bytes)
            weights_bytes = offload_params.adjust_weights_bytes(base, context)
        else:
            weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        exl3_estimate = getattr(context.checkpoint, "exl3_estimate", None)
        method = self.draft_quantization.effective_method(self.speculation)
        include_dspark = self.speculation is not None and method in (None, "dspark")
        if exl3_estimate is not None and context.world_size is not None:
            is_dfly2 = self.speculation is not None and self.speculation.method == "dfly2"
            include_engram_full = (
                context.world_size > 1
                and not self.tiered_moe_offload.enabled
                and self.prefill_chunk >= 512
                and (not self.multi_host or self.row_shard_prefill)
            )
            try:
                weights_bytes = exl3_estimate.rank_weights_bytes(
                    context.world_size,
                    include_dspark=include_dspark,
                    vocabulary_parallel_sampling=self.vocabulary_parallel_sampling and context.world_size > 1,
                    include_engram_full=include_engram_full,
                    draft_head_quantization=(
                        None if not include_dspark else self.draft_quantization.draft_head_quantization
                    ),
                    markov_head_quantization=(
                        None if not include_dspark else self.draft_quantization.markov_head_quantization
                    ),
                    include_confidence_head=bool(
                        include_dspark and self.speculation is not None and self.speculation.draft_tokens > 0
                    ),
                    include_vision=True,
                )
            except ValueError as exc:
                raise UsageError(str(exc)) from exc
            if is_dfly2:
                dfly2_draft = RECIPE.speculative_methods["dfly2"].draft_bytes
                assert dfly2_draft is not None
                weights_bytes += -(-dfly2_draft // context.world_size)
        if context.world_size is not None:
            weights_bytes += dspark_draft_and_certified_bytes_delta(
                context.world_size,
                include_dspark=include_dspark,
                draft_body_quantization=self.draft_quantization.draft_body_quantization,
                draft_head_quantization=self.draft_quantization.draft_head_quantization,
                certified_lm_head=bool(self.certified_lm_head),
                include_draft_head_extra=exl3_estimate is None,
                retain_body_scale_rows=exl3_estimate is not None,
            )
            if include_dspark and self.global_kv_tap_checkpoint is not None:
                slots = request_capacity(self.max_concurrency)
                max_spec_width = (
                    1 + self.speculation.draft_tokens
                    if (self.speculation is not None and self.speculation.draft_tokens > 0)
                    else 1
                )
                snapshots = max(
                    default_dspark_snapshot_capacity(),
                    planning.CACHE_STATES_PER_REQUEST * self.max_concurrency,
                )
                weights_bytes += GLOBAL_KV_TAP_DEVICE_BYTES + global_kv_index_state_bytes(
                    snapshots=snapshots,
                    request_capacity=slots,
                    max_speculative_width=max_spec_width,
                )
        policy = self.resolve_policy(context) if context.world_size is not None else None
        if exl3_estimate is None and policy is not None and policy.memory.host_offload_bytes:
            weights_bytes = max(0, weights_bytes - policy.memory.host_offload_bytes)
        if self.row_shard_attention and context.world_size is not None:
            replicated = replicated_attention_bytes(
                context.world_size,
                prompt_logprobs=bool(self.prompt_logprobs and self.prompt_logprobs.enabled),
                mtp_only=bool(self.speculation and self.speculation.mtp_only),
                zero_rep_attention=bool(policy is not None and policy.memory.zero_rep_attention),
                rep_wob=bool(policy is not None and policy.memory.rep_wob),
            )
            if type(replicated) is not int or replicated < 0:
                raise ValueError("replicated_attention_bytes must return a non-negative integer")
            return weights_bytes + replicated
        return weights_bytes

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        steering_sha: str | None = None
        if self.confidence_mlp_path is not None:
            confidence_path = Path(self.confidence_mlp_path).expanduser()
            digest = _lookup_prepared_confidence_mlp_digest(
                self.confidence_mlp_path, recipe=getattr(context, "recipe", None)
            )
            if digest is None:
                if not confidence_path.is_file():
                    raise UsageError(f"--confidence-mlp-path file does not exist: {confidence_path}")
                try:
                    _, digest = load_confidence_mlp_sidecar(confidence_path)
                except (OSError, ValueError, TypeError) as exc:
                    raise UsageError(
                        f"failed to read --confidence-mlp-path file {confidence_path}: {exc}"
                    ) from exc
            entries.append(
                ("deepseek41.confidence_mlp_sha256", ParameterScope.TARGET_WEIGHT, digest)
            )
        if self.global_kv_tap_checkpoint is not None:
            tap_digest = _lookup_prepared_global_kv_tap_digest(
                self.global_kv_tap_checkpoint, recipe=getattr(context, "recipe", None)
            )
            if tap_digest is None:
                try:
                    tap_digest = inspect_global_kv_tap_checkpoint(
                        Path(self.global_kv_tap_checkpoint).expanduser(), verify_sha256=True
                    )["checkpoint_sha256"]
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    raise UsageError(
                        f"failed to read --global-kv-tap-checkpoint {self.global_kv_tap_checkpoint}: {exc}"
                    ) from exc
            entries.append(
                ("deepseek41.global_kv_tap_sha256", ParameterScope.DRAFT_WEIGHT, tap_digest)
            )
        if self.steering_sidecar is not None:
            from hashlib import file_digest

            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            # Weight reuse compares target-weight parameters, not the sidecar path or tuning identity.
            try:
                with sidecar_path.open("rb") as sidecar:
                    digest = file_digest(sidecar, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --steering-sidecar file {sidecar_path}: {exc}") from exc
            steering_sha = digest
            entries.append(("deepseek41.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        policy = self.resolve_policy(context)
        if policy.has_non_legacy_target_weight_layout(steering_sidecar_sha256=steering_sha):
            entries.append((
                "deepseek41.target_weight_layout_fingerprint",
                ParameterScope.TARGET_WEIGHT,
                policy.target_weight_layout_fingerprint(steering_sidecar_sha256=steering_sha),
            ))
        if policy.has_non_legacy_draft_weight_layout():
            entries.append((
                "deepseek41.draft_weight_layout_fingerprint",
                ParameterScope.DRAFT_WEIGHT,
                policy.draft_weight_layout_fingerprint(),
            ))
        return entries

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        if self.speculation is not None and isinstance(result.get("speculation"), dict):
            result["speculation"] = {
                **result["speculation"],
                "vocabulary_parallel_sampling": self.vocabulary_parallel_sampling,
            }
        if self.global_kv_tap_checkpoint is None:
            result.pop("global_kv_tap_checkpoint", None)
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    confidence_mlp_path = plan.parameters.confidence_mlp_path
    if confidence_mlp_path is not None:
        clear_prepared_confidence_mlp_digest(
            confidence_mlp_path, recipe=getattr(plan, "recipe", None)
        )
    global_kv_tap_checkpoint = plan.parameters.global_kv_tap_checkpoint
    if global_kv_tap_checkpoint is not None:
        clear_prepared_global_kv_tap_digest(
            global_kv_tap_checkpoint, recipe=getattr(plan, "recipe", None)
        )
    if plan.speculation is not None and plan.speculation.method == "dfly2":
        draft_checkpoint, draft_is_embedded = _resolve_dfly2_checkpoint(snapshot, plan)
    else:
        draft_checkpoint, draft_is_embedded = None, False
    from .exl3 import is_exl3_quantization
    from .trellismx import resolve_trellismx_source, trellismx_predictor_model_tag

    is_exl3 = _is_exl3_checkpoint(plan.checkpoint)
    if not is_exl3:
        cfg_file = Path(snapshot) / "config.json"
        if cfg_file.is_file():
            import json
            is_exl3 = is_exl3_quantization(json.loads(cfg_file.read_text()).get("quantization_config"))
    if is_exl3 and any(gpu.capability == (10, 3) for gpu in plan.gpus):
        raise UsageError(
            "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
        )
    tmx_source = None if is_exl3 else resolve_trellismx_source(snapshot, world_size=plan.world_size)
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        model_tag = trellismx_predictor_model_tag(tmx_source)
        offload_params = plan.parameters.tiered_moe_offload
        if tmx_source is not None:
            offload_params = replace(
                offload_params,
                default_predictor_model=model_tag,
                default_multi_gpu_predictor="none",
            )
        resolved_offload = TieredMoeAttachment.resolve_parameters(
            offload_params,
            model_tag=model_tag,
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    extra_config = (
        {
            "trellismx_sidecar_sha256": tmx_source.manifest_sha256,
            "trellismx_source": tmx_source,
        }
        if tmx_source is not None
        else ({"is_exl3": True} if is_exl3 else {})
    )
    spans_hosts = ranks is not None and len(set(ranks.hosts)) > 1
    plan_gpus = tuple(getattr(plan, "gpus", ()) or ())
    is_sm121 = (
        bool(all(gpu.capability == (12, 1) for gpu in plan_gpus))
        if plan_gpus
        else None
    )
    param_ctx = getattr(plan, "parameter_context", None)
    if param_ctx is None and plan_gpus:
        param_ctx = ParameterContext(
            recipe=getattr(plan, "recipe", None),
            checkpoint=getattr(plan, "checkpoint", None),
            root=plan.parameters,
            gpus=plan_gpus,
            world_size=plan.world_size,
        )
    elif param_ctx is not None and not param_ctx.gpus and plan_gpus:
        param_ctx = replace(param_ctx, gpus=plan_gpus)
    policy = plan.parameters.resolve_policy(
        param_ctx,
        world_size=plan.world_size,
        trellismx=(tmx_source is not None),
        is_sm121=is_sm121,
        is_roce=spans_hosts if ranks is not None else None,
    )
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        draft_checkpoint=draft_checkpoint,
        draft_is_embedded=draft_is_embedded,
        sm103=getattr(plan, "sm103", None),
        is_sm121=is_sm121,
        lcm_shards=getattr(getattr(plan, "parameter_context", None), "lcm_shards", None),
        policy=policy,
        **extra_config,
    )
    if plan.world_size == 1:
        prepared = prepare_rank(
            snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage
        )
    else:
        prepared = prepare_group(
            snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
            ranks=ranks, checkpoint=plan.checkpoint,
        )
    try:
        if confidence_mlp_path is not None:
            loaded_digest = _prepared_confidence_mlp_digest(prepared)
            if loaded_digest is not None:
                record_prepared_confidence_mlp_digest(
                    confidence_mlp_path, loaded_digest, recipe=getattr(plan, "recipe", None)
                )
        if global_kv_tap_checkpoint is not None:
            loaded_tap_digest = _prepared_global_kv_tap_digest(prepared)
            if loaded_tap_digest is None:
                raise RuntimeError(
                    f"GlobalKVTap preparation completed for {global_kv_tap_checkpoint} "
                    "without a verified loaded checkpoint digest"
                )
            record_prepared_global_kv_tap_digest(
                global_kv_tap_checkpoint, loaded_tap_digest, recipe=getattr(plan, "recipe", None)
            )
    except BaseException:
        close = getattr(prepared, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        raise
    return prepared


def _inspect_exl3_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    import json

    from .exl3 import estimate_exl3_checkpoint_bytes, is_exl3_quantization

    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if not is_exl3_quantization(raw.get("quantization_config")):
        return None
    estimate = estimate_exl3_checkpoint_bytes(metadata, raw)
    device_bytes = estimate.device_bytes
    draft_bytes = estimate.draft_bytes
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=draft_bytes,
        scale_compressed_device_bytes={},
        ranks=_rank_costs_table(3_043_840, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
        plain_ranks=_rank_costs_table(2_841_088, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
    )
    return DeepSeek41Checkpoint(
        **base_fields,
        exl3_codebook=str(raw["quantization_config"]["codebook"]).strip().lower(),
        exl3_replicated_bytes=estimate.backbone_replicated_bytes,
        exl3_draft_replicated_bytes=estimate.draft_replicated_bytes,
        exl3_estimate=estimate,
    )


def _inspect_trellismx_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    exl3 = _inspect_exl3_replacement(metadata, replacement)
    if exl3 is not None:
        return exl3
    from .trellismx import resolve_trellismx_source

    source = resolve_trellismx_source(metadata)
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    if source is None:
        config_path = Path(metadata) / "config.json"
        if config_path.is_file():
            try:
                raw = json.loads(config_path.read_text())
            except Exception:
                raw = None
            quant = raw.get("quantization_config") if isinstance(raw, dict) else None
            if isinstance(quant, dict) and str(quant.get("quant_method", "")).lower() == "mxfp4_csf":
                return DeepSeek41Checkpoint(**base_fields, preencoded_mxfp4_csf=True)
        return None
    non_moe_bytes = max(
        0,
        replacement.device_bytes - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes,
    )
    device_bytes = source.total_sidecar_bytes + non_moe_bytes
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=replacement.draft_bytes,
        scale_compressed_device_bytes={"csf": device_bytes},
        ranks=_rank_costs_table(3_043_840, low_overhead_worlds=(1, 2)),
        plain_ranks=_rank_costs_table(2_841_088, low_overhead_worlds=(1, 2)),
    )
    return DeepSeek41Checkpoint(
        **base_fields,
        trellismx_sidecar_bytes=source.total_sidecar_bytes,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="deepseek41",
    preparation_capabilities=(*planning.SUPPORTED_CAPABILITIES, (8, 9)),
    served_model_name="DeepSeek-V4.1-Flash",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_trellismx_replacement,
    speculative_methods=MappingProxyType({
        "dspark": SpeculativeMethod(_rank_costs_table(3_043_840, tp8_graph_bytes=4 << 30), draft_bytes=None),
        "dfly2": SpeculativeMethod(
            _rank_costs_table(2_847_232, tp8_graph_bytes=4 << 30),
            draft_bytes=8_847_248_264, label="DFly2", mixed_prefill=False,
        ),
    }),
    # Recommended sampling, including top-p 1.0:
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference and
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#minimal-inference.
    # Repetition-penalty bounds enable measured use over prompt + output, matching vLLM/HF semantics.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=1., top_k=-1,
        ranges={"repetition_penalty": SamplingRange(1., 1.1)},
    ),
    checkpoints=(
        Checkpoint(
            alias="deepseek-v4.1-flash",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Real 1-bit CSF compresses ~12.6 GiB out of 15.82 GiB routed scales; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 293_028_307_272},
        ),
        Checkpoint(
            alias="deepseek-v4.1-flash-1214",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1214",
            revision="8108c1f477ea07125394e8be834696f6f9b13cfe",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Real 1-bit CSF compresses ~12.6 GiB out of 15.82 GiB routed scales; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 293_028_307_272},
        ),
    ),
    context=1048576,
    page_tokens=128,
    parameters=DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    max_images=4,
    image_bytes=32 << 20,
    ranks=_rank_costs_table(3_043_840, tp8_graph_bytes=4 << 30),
    plain_ranks=_rank_costs_table(2_841_088, tp8_graph_bytes=7 << 29),
)
