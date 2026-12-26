# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 GlobalKVTap + distilled MTP checkpoint inspection, validation, and weight loading.

Supports both the canonical extracted Stage-1 bundle layout
(``global_kv_tap_config.json`` + ``mtp_merged.safetensors`` + ``global_kv_tap.safetensors``)
and the native ``merge_stage1_mtp.py`` layout (``merge_manifest.json`` + ``mtp_merged.safetensors``
with embedded ``mtp.2.global_kv_tap.*`` tensors).

Enforces:
  - Exact Stage-1 DeepSeek-V4.1 geometry (``dim=5120``, ``head_dim=512``, ``num_heads=16``,
    ``q_rank=256``, ``o_rank=256``, ``k_sel=512``, ``kv_source_layer=20``, ``index_source_layer=36``).
  - Hardcoded Stage-1 overlay whitelist & completeness: all 13 merged MTP linears (with paired
    FP8 + UE8M0 scales for ``fp8`` mode, or BF16 weights for ``bf16`` mode), all 3 trained heads
    (plus optional paired lossless ``fp8_values``/``fp8_scale`` Markov head), and all 7
    ``mtp.2.global_kv_tap.*`` tensors. Frozen MTP weights can never be overridden.
  - Zero-TOCTOU single-read verified snapshot loading: every artifact file is read once into
    memory, verified against ``files_sha256`` and ``SHA256SUMS``, checked for duplicate/extra/
    missing keys, and deserialized directly from those verified bytes via ``safetensors.torch.load``.

Attribution:
  GlobalKVTap architecture and Stage-1 MTP distillation by Brandon M. Music
  (``brandonmmusic-max/LocalSpark``), building on DeepSeek-V4.1-Flash-1214,
  NVIDIA NVLabs SoloSpec, and NVIDIA Hyperflare.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Any

import torch

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

STAGE1_DIM = 5120
STAGE1_HEAD_DIM = 512
STAGE1_NUM_HEADS = 16
STAGE1_Q_RANK = 256
STAGE1_O_RANK = 256
STAGE1_K_SEL = 512
STAGE1_KV_SOURCE_LAYER = 20
STAGE1_INDEX_SOURCE_LAYER = 36
STAGE1_VOCAB_SIZE = 129280
STAGE1_MARKOV_RANK = 256
STAGE1_CONFIDENCE_IN_DIM = 5376
STAGE1_TAP_PREFIX = "mtp.2.global_kv_tap"

REQUIRED_GLOBAL_KV_TAP_SUFFIXES: tuple[str, ...] = (
    "in_norm.weight",
    "q_down.weight",
    "q_norm.weight",
    "q_up.weight",
    "attn_sink",
    "o_down.weight",
    "o_up.weight",
)

STAGE1_MERGED_MTP_SHAPES: dict[str, tuple[int, int]] = {
    "mtp.0.attn.wq_a": (1280, 5120),
    "mtp.0.attn.wq_b": (32768, 1280),
    "mtp.0.attn.wkv": (512, 5120),
    "mtp.0.attn.wo_b": (5120, 8192),
    "mtp.1.attn.wq_a": (1280, 5120),
    "mtp.1.attn.wq_b": (32768, 1280),
    "mtp.1.attn.wkv": (512, 5120),
    "mtp.1.attn.wo_b": (5120, 8192),
    "mtp.2.attn.wq_a": (1280, 5120),
    "mtp.2.attn.wq_b": (32768, 1280),
    "mtp.2.attn.wkv": (512, 5120),
    "mtp.2.attn.wo_b": (5120, 8192),
    "mtp.0.main_proj": (5120, 15360),
}

STAGE1_MERGED_MTP_MODULES: tuple[str, ...] = tuple(STAGE1_MERGED_MTP_SHAPES.keys())

STAGE1_TRAINED_HEAD_SPECS: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
    "mtp.2.confidence_head.proj.weight": ((1, STAGE1_CONFIDENCE_IN_DIM), torch.bfloat16),
    "mtp.2.markov_head.embed.weight": ((STAGE1_VOCAB_SIZE, STAGE1_MARKOV_RANK), torch.bfloat16),
    "mtp.2.markov_head.head.weight": ((STAGE1_VOCAB_SIZE, STAGE1_MARKOV_RANK), torch.bfloat16),
}

STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
    "mtp.2.markov_head.head.fp8_values": ((STAGE1_VOCAB_SIZE, STAGE1_MARKOV_RANK), torch.float8_e4m3fn),
    "mtp.2.markov_head.head.fp8_scale": ((STAGE1_VOCAB_SIZE,), torch.float32),
}

STAGE1_GLOBAL_KV_TAP_SPECS: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
    f"{STAGE1_TAP_PREFIX}.in_norm.weight": ((STAGE1_DIM,), torch.bfloat16),
    f"{STAGE1_TAP_PREFIX}.q_down.weight": ((STAGE1_Q_RANK, STAGE1_DIM), torch.bfloat16),
    f"{STAGE1_TAP_PREFIX}.q_norm.weight": ((STAGE1_Q_RANK,), torch.bfloat16),
    f"{STAGE1_TAP_PREFIX}.q_up.weight": ((STAGE1_NUM_HEADS * STAGE1_HEAD_DIM, STAGE1_Q_RANK), torch.bfloat16),
    f"{STAGE1_TAP_PREFIX}.attn_sink": ((STAGE1_NUM_HEADS,), torch.float32),
    f"{STAGE1_TAP_PREFIX}.o_down.weight": ((STAGE1_O_RANK, STAGE1_NUM_HEADS * STAGE1_HEAD_DIM), torch.bfloat16),
    f"{STAGE1_TAP_PREFIX}.o_up.weight": ((STAGE1_DIM, STAGE1_O_RANK), torch.bfloat16),
}

# Exact static per-rank device footprint of the 7 replicated GlobalKVTap tensors:
# in_norm [5120] BF16 (10,240) + q_down [256,5120] BF16 (2,621,440) + q_norm [256] BF16 (512)
# + q_up [8192,256] BF16 (4,194,304) + attn_sink [16] FP32 (64)
# + o_down [256,8192] BF16 (4,194,304) + o_up [5120,256] BF16 (2,621,440) = 13,642,304 B.
GLOBAL_KV_TAP_DEVICE_BYTES = 13_642_304
GLOBAL_KV_INDEX_ROW_BYTES = STAGE1_K_SEL * 4  # 512 int32 = 2,048 B per continuation state row
GLOBAL_KV_TAP_PCIE_SYNC_COLS_PER_RANK = STAGE1_K_SEL * 2  # 512 int32 = 1024 BF16 elems = 2048 B/req
GLOBAL_KV_TAP_WORKSPACE_BYTES = 8 << 20  # Conservative tap MLA/Triton workspace charge (graph_bytes)

_MTP_MERGED_SUBDIRS = ("", "stage1_v2_mtp_merged", "stage1_mtp_merged", "mtp_merged")

_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "F64": torch.float64,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I32": torch.int32,
    "I64": torch.int64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": torch.float8_e8m0fnu,
}


def default_dspark_snapshot_capacity(
    snapshot_budget_bytes: int | None = None,
    *,
    global_kv_tap: bool = False,
) -> int:
    """Derive snapshot row capacity from ``continuation_layout(..., dspark=True)``."""
    from ignition.preparation.bootstrap import BasePreparationConfig
    from .config import ModelConfig, QUALIFIED_ENCODER_SCHEDULE, TEXT_GEOMETRY
    from .pool import continuation_layout

    budget = (
        int(BasePreparationConfig.snapshot_budget_bytes)
        if snapshot_budget_bytes is None
        else int(snapshot_budget_bytes)
    )
    if budget < 0:
        raise ValueError(f"snapshot_budget_bytes must be non-negative, got {budget}")
    text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "compress_ratios": [*QUALIFIED_ENCODER_SCHEDULE["compress_ratios"], 0, 0, 0],
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 8,
        "dspark_noise_token_id": 0,
        "dspark_target_layer_ids": [0, 19, 39],
        "dspark_markov_rank": STAGE1_MARKOV_RANK,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    layout = continuation_layout(ModelConfig(text, {}), dspark=True, global_kv_tap=bool(global_kv_tap))
    return int(layout.snapshot_capacity(budget))


def pcie_dcp_staging_bytes(*, rows: int, cols: int, world_size: int) -> int:
    """Return 256B-aligned PCIe ``DcpAllToAll`` staging bytes matching ``bootstrap._small_peer_slab_bytes``."""
    rows = int(rows)
    cols = int(cols)
    world = int(world_size)
    if rows < 1 or cols < 1 or world < 2:
        return 0

    def _align256(nbytes: int) -> int:
        return ((int(nbytes) + 255) // 256) * 256

    try:
        from b12x.comm.pcie import pcie_dcp_a2a as _dcp_mod
    except ImportError:
        _dcp_mod = None

    if _dcp_mod is not None and hasattr(_dcp_mod, "_staging_layout") and cols % (world * 64) == 0:
        signal_bytes = int(getattr(_dcp_mod, "_SIGNAL_BYTES", 266240))
        try:
            from b12x.comm.pcie import pcie_oneshot as _oneshot_mod

            loader = getattr(_oneshot_mod, "_load_extension", None)
            if callable(loader):
                mod = loader()
                if mod is not None and hasattr(mod, "meta_size"):
                    signal_bytes = max(signal_bytes, int(mod.meta_size()))
        except Exception:
            pass
        layout = _dcp_mod._staging_layout(
            signal_bytes=signal_bytes,
            world_size=world,
            max_batch_size=rows,
            total_heads=cols // 64,
            head_dim=64,
        )
        return _align256(int(layout.slab_bytes))

    per_bank = rows * cols * 2 + rows * (cols // 64) * 4 + 4096
    local_elems = cols // world
    ex_words = min(8192 if world == 8 else 4096, rows * local_elems // 2) if world in (2, 3, 4, 8) else 0
    ex_chunks = (ex_words + 63) // 64
    per_bank += ex_chunks * world * 64 * 8
    counter_bytes = _align256(ex_chunks * 4) if ex_chunks else 0
    return _align256(2 * per_bank + counter_bytes + (288 << 10))


def global_kv_index_state_bytes(
    *,
    snapshots: int,
    request_capacity: int,
    max_speculative_width: int,
    k_sel: int = STAGE1_K_SEL,
) -> int:
    """Return total logical (live physical + snapshot virtual) ``draft_global_kv_indices`` bytes.

    ``GlobalKVIndexState.from_pool(pool)`` binds directly to ``ContinuationPool``'s VMM-backed
    ``STATE_ROWS`` region ``draft_global_kv_indices`` (``GLOBAL_KV_INDEX_ROW_BYTES = 2,048 B/row``):
    live/execution rows are physically backed in VRAM (matching ``plan.live_bytes``), while
    snapshot rows are virtually reserved in ``STATE_ROWS`` (matching ``plan.snapshot_virtual_bytes``)
    with zero separate eager physical GPU allocation.
    """
    if (
        type(snapshots) is not int
        or snapshots < 0
        or type(request_capacity) is not int
        or request_capacity < 1
        or type(max_speculative_width) is not int
        or max_speculative_width < 1
        or type(k_sel) is not int
        or k_sel < 1
    ):
        raise ValueError(
            "global_kv_index_state_bytes requires non-negative snapshots and positive "
            f"(request_capacity, max_speculative_width, k_sel); got "
            f"({snapshots!r}, {request_capacity!r}, {max_speculative_width!r}, {k_sel!r})"
        )
    total_rows = snapshots + request_capacity * max_speculative_width + 1
    return total_rows * k_sel * 4


def global_kv_tap_graph_overhead_bytes(
    *,
    request_capacity: int,
    world_size: int,
    multi_host: bool,
) -> int:
    """Return separate graph workspace + exact PCIe ``DcpAllToAll`` staging overhead for ``GlobalKVTap``."""
    overhead = GLOBAL_KV_TAP_WORKSPACE_BYTES
    if int(world_size) > 1 and not bool(multi_host):
        sync_rows = max(16, int(request_capacity))
        cols = GLOBAL_KV_TAP_PCIE_SYNC_COLS_PER_RANK * int(world_size)
        overhead += pcie_dcp_staging_bytes(rows=sync_rows, cols=cols, world_size=int(world_size))
    return overhead


def validate_target_global_kv_geometry(
    model_config,
    tap_weights: "GlobalKVTapWeights",
    *,
    latent_page: torch.Tensor | None = None,
    page_size: int = 128,
) -> None:
    """Enforce exact target KV source, ratio=1 schedule, selector source, and physical page geometry."""
    text = getattr(model_config, "text", None)
    if not isinstance(text, Mapping):
        raise ValueError("GlobalKVTap requires a target ModelConfig with text geometry metadata")
    kv_layer = int(tap_weights.kv_source_layer)
    idx_layer = int(tap_weights.index_source_layer)
    k_sel = int(tap_weights.k_sel)
    if kv_layer != STAGE1_KV_SOURCE_LAYER or idx_layer != STAGE1_INDEX_SOURCE_LAYER or k_sel != STAGE1_K_SEL:
        raise ValueError(
            f"Stage-1 GlobalKVTap requires (kv={STAGE1_KV_SOURCE_LAYER}, idx={STAGE1_INDEX_SOURCE_LAYER}, "
            f"k_sel={STAGE1_K_SEL}); got ({kv_layer}, {idx_layer}, {k_sel})"
        )
    kv_ids = tuple(text.get("kv_source_layer_ids") or ())
    idx_ids = tuple(text.get("index_source_layer_ids") or ())
    if kv_layer not in kv_ids:
        raise ValueError(
            f"Target model kv_source_layer_ids {kv_ids!r} does not contain GlobalKVTap source layer {kv_layer}"
        )
    if idx_layer not in idx_ids:
        raise ValueError(
            f"Target model index_source_layer_ids {idx_ids!r} does not contain GlobalKVTap selector layer {idx_layer}"
        )
    source_fn = getattr(model_config, "source", None)
    if not callable(source_fn):
        raise ValueError("GlobalKVTap requires ModelConfig.source(layer) to verify KV compression ratio")
    kv_src = source_fn(kv_layer)
    if kv_src is None or int(kv_src.layer) != kv_layer or int(kv_src.ratio) != 1:
        raise ValueError(
            f"GlobalKVTap requires target KV source layer {kv_layer} with compression ratio=1 "
            f"(128 latent records/page); got {kv_src!r}"
        )
    idx_src = source_fn(idx_layer)
    if idx_src is None or int(idx_src.layer) != kv_layer or int(idx_src.ratio) != 1:
        raise ValueError(
            f"GlobalKVTap requires selector layer {idx_layer} to index ratio=1 KV source layer {kv_layer}; "
            f"got {idx_src!r}"
        )
    index_topk = int(text.get("index_topk", STAGE1_K_SEL))
    if index_topk != k_sel:
        raise ValueError(
            f"Target model index_topk={index_topk} disagrees with GlobalKVTap k_sel={k_sel}"
        )
    if latent_page is not None:
        expected_row_bytes = int(page_size) * 288
        if int(page_size) != 128:
            raise ValueError(f"Stage-1 GlobalKVTap requires page_size=128, got {page_size!r}")
        if (
            getattr(latent_page, "ndim", None) != 2
            or getattr(latent_page, "dtype", None) != torch.uint8
            or int(latent_page.shape[0]) < 1
            or int(latent_page.shape[1]) != expected_row_bytes
        ):
            raise ValueError(
                f"GlobalKVTap requires 2D uint8 layer{kv_layer}.latent_page with width "
                f"{expected_row_bytes} B (128 ratio-1 NVFP4 records/page); got "
                f"shape={tuple(latent_page.shape)} dtype={getattr(latent_page, 'dtype', None)}"
            )


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@weight_container(("in_norm", "q_down", "q_norm", "q_up", "attn_sink", "o_down", "o_up"))
@dataclass(frozen=True)
class GlobalKVTapWeights:
    """Replicated zero-KV-overhead read-only Global-KV cross-attention tap weights for ``mtp.2``."""

    in_norm: torch.Tensor
    q_down: torch.Tensor
    q_norm: torch.Tensor
    q_up: torch.Tensor
    attn_sink: torch.Tensor
    o_down: torch.Tensor
    o_up: torch.Tensor
    num_heads: int
    head_dim: int
    q_rank: int
    o_rank: int
    kv_source_layer: int = STAGE1_KV_SOURCE_LAYER
    index_source_layer: int = STAGE1_INDEX_SOURCE_LAYER
    k_sel: int = STAGE1_K_SEL

    @property
    def dim(self) -> int:
        return int(self.in_norm.shape[0])

    @property
    def parameter_count(self) -> int:
        return sum(
            int(t.numel())
            for t in (
                self.in_norm,
                self.q_down,
                self.q_norm,
                self.q_up,
                self.attn_sink,
                self.o_down,
                self.o_up,
            )
        )

    @classmethod
    def _validate_and_build(
        cls,
        *,
        in_norm: torch.Tensor,
        q_down: torch.Tensor,
        q_norm: torch.Tensor,
        q_up: torch.Tensor,
        attn_sink: torch.Tensor,
        o_down: torch.Tensor,
        o_up: torch.Tensor,
        head_dim: int = STAGE1_HEAD_DIM,
        kv_source_layer: int = STAGE1_KV_SOURCE_LAYER,
        index_source_layer: int = STAGE1_INDEX_SOURCE_LAYER,
        k_sel: int = STAGE1_K_SEL,
    ) -> "GlobalKVTapWeights":
        if type(head_dim) is not int or head_dim != STAGE1_HEAD_DIM:
            raise ValueError(
                f"Stage-1 GlobalKVTap requires head_dim={STAGE1_HEAD_DIM}, got {head_dim!r}"
            )
        if type(kv_source_layer) is not int or kv_source_layer != STAGE1_KV_SOURCE_LAYER:
            raise ValueError(
                f"Stage-1 GlobalKVTap requires kv_source_layer={STAGE1_KV_SOURCE_LAYER}, "
                f"got {kv_source_layer!r}"
            )
        if type(index_source_layer) is not int or index_source_layer != STAGE1_INDEX_SOURCE_LAYER:
            raise ValueError(
                f"Stage-1 GlobalKVTap requires index_source_layer={STAGE1_INDEX_SOURCE_LAYER}, "
                f"got {index_source_layer!r}"
            )
        if type(k_sel) is not int or k_sel != STAGE1_K_SEL:
            raise ValueError(
                f"Stage-1 GlobalKVTap requires k_sel={STAGE1_K_SEL}, got {k_sel!r}"
            )

        expected = (
            ("in_norm", in_norm, (STAGE1_DIM,), torch.bfloat16),
            ("q_down", q_down, (STAGE1_Q_RANK, STAGE1_DIM), torch.bfloat16),
            ("q_norm", q_norm, (STAGE1_Q_RANK,), torch.bfloat16),
            ("q_up", q_up, (STAGE1_NUM_HEADS * STAGE1_HEAD_DIM, STAGE1_Q_RANK), torch.bfloat16),
            ("attn_sink", attn_sink, (STAGE1_NUM_HEADS,), torch.float32),
            ("o_down", o_down, (STAGE1_O_RANK, STAGE1_NUM_HEADS * STAGE1_HEAD_DIM), torch.bfloat16),
            ("o_up", o_up, (STAGE1_DIM, STAGE1_O_RANK), torch.bfloat16),
        )
        for name, tensor, exp_shape, exp_dtype in expected:
            if tuple(tensor.shape) != exp_shape:
                raise ValueError(
                    f"global_kv_tap.{name} must have Stage-1 shape {exp_shape}, got {tuple(tensor.shape)}"
                )
            if tensor.dtype != exp_dtype:
                raise ValueError(
                    f"global_kv_tap.{name} must have dtype {exp_dtype}, got {tensor.dtype}"
                )
            if not bool(torch.isfinite(tensor.float()).all()):
                raise ValueError(f"global_kv_tap.{name} contains non-finite values")
            record_numeric_tensor(tensor)

        return cls(
            in_norm=in_norm,
            q_down=q_down,
            q_norm=q_norm,
            q_up=q_up,
            attn_sink=attn_sink,
            o_down=o_down,
            o_up=o_up,
            num_heads=STAGE1_NUM_HEADS,
            head_dim=STAGE1_HEAD_DIM,
            q_rank=STAGE1_Q_RANK,
            o_rank=STAGE1_O_RANK,
            kv_source_layer=STAGE1_KV_SOURCE_LAYER,
            index_source_layer=STAGE1_INDEX_SOURCE_LAYER,
            k_sel=STAGE1_K_SEL,
        )

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, torch.Tensor],
        device: torch.device | str,
        *,
        prefix: str = STAGE1_TAP_PREFIX,
        head_dim: int = STAGE1_HEAD_DIM,
        kv_source_layer: int = STAGE1_KV_SOURCE_LAYER,
        index_source_layer: int = STAGE1_INDEX_SOURCE_LAYER,
        k_sel: int = STAGE1_K_SEL,
    ) -> "GlobalKVTapWeights":
        """Validate and upload ``GlobalKVTap`` tensors to persistent zero-offset device storage."""
        if prefix != STAGE1_TAP_PREFIX:
            raise ValueError(
                f"Stage-1 GlobalKVTap requires prefix={STAGE1_TAP_PREFIX!r}, got {prefix!r}"
            )
        dev = torch.device(device)
        key_prefix = f"{prefix}."
        missing = [f"{key_prefix}{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" not in tensors]
        if missing:
            raise KeyError(f"GlobalKVTap missing required tensors: {missing}")

        def _upload(suffix: str, exp_dtype: torch.dtype) -> torch.Tensor:
            key = f"{key_prefix}{suffix}"
            src = tensors[key]
            if src.dtype != exp_dtype:
                raise ValueError(f"{key} must have dtype {exp_dtype}, got {src.dtype}")
            return persistent_copy(src.detach().to(device=dev, dtype=exp_dtype).contiguous())

        return cls._validate_and_build(
            in_norm=_upload("in_norm.weight", torch.bfloat16),
            q_down=_upload("q_down.weight", torch.bfloat16),
            q_norm=_upload("q_norm.weight", torch.bfloat16),
            q_up=_upload("q_up.weight", torch.bfloat16),
            attn_sink=_upload("attn_sink", torch.float32),
            o_down=_upload("o_down.weight", torch.bfloat16),
            o_up=_upload("o_up.weight", torch.bfloat16),
            head_dim=head_dim,
            kv_source_layer=kv_source_layer,
            index_source_layer=index_source_layer,
            k_sel=k_sel,
        )

    @classmethod
    def load_from_loader(
        cls,
        loader,
        *,
        prefix: str = STAGE1_TAP_PREFIX,
        head_dim: int = STAGE1_HEAD_DIM,
        kv_source_layer: int = STAGE1_KV_SOURCE_LAYER,
        index_source_layer: int = STAGE1_INDEX_SOURCE_LAYER,
        k_sel: int = STAGE1_K_SEL,
    ) -> "GlobalKVTapWeights":
        """Load required Stage-1 ``GlobalKVTap`` tensors from an explicitly opted-in weight loader."""
        if prefix != STAGE1_TAP_PREFIX:
            raise ValueError(
                f"Stage-1 GlobalKVTap requires prefix={STAGE1_TAP_PREFIX!r}, got {prefix!r}"
            )
        sources = getattr(loader, "_sources", None)
        if not isinstance(sources, Mapping):
            raise RuntimeError("GlobalKVTapWeights.load_from_loader requires an open loader with _sources")
        key_prefix = f"{prefix}."
        missing = [f"{key_prefix}{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" not in sources]
        if missing:
            raise KeyError(f"Incomplete GlobalKVTap tensor set in checkpoint; missing: {missing}")
        return cls._validate_and_build(
            in_norm=loader.load_tensor(f"{key_prefix}in_norm.weight", dtype=torch.bfloat16),
            q_down=loader.load_tensor(f"{key_prefix}q_down.weight", dtype=torch.bfloat16),
            q_norm=loader.load_tensor(f"{key_prefix}q_norm.weight", dtype=torch.bfloat16),
            q_up=loader.load_tensor(f"{key_prefix}q_up.weight", dtype=torch.bfloat16),
            attn_sink=loader.load_tensor(f"{key_prefix}attn_sink", dtype=torch.float32),
            o_down=loader.load_tensor(f"{key_prefix}o_down.weight", dtype=torch.bfloat16),
            o_up=loader.load_tensor(f"{key_prefix}o_up.weight", dtype=torch.bfloat16),
            head_dim=head_dim,
            kv_source_layer=kv_source_layer,
            index_source_layer=index_source_layer,
            k_sel=k_sel,
        )


@dataclass(frozen=True)
class VerifiedStage1Snapshot:
    """Single-read, SHA-256-verified in-memory Stage-1 GlobalKVTap + distilled MTP snapshot."""

    info: dict[str, Any]
    tensors: dict[str, torch.Tensor]

    @property
    def checkpoint_sha256(self) -> str:
        return str(self.info["checkpoint_sha256"])


@dataclass(frozen=True)
class _ImmutableFileRecord:
    """Single-read immutable file snapshot binding logical relative path, raw bytes, and SHA-256."""

    rel_path: str
    raw: bytes
    sha256: str


def _json_loads_no_duplicate_keys(raw_text: str, label: str) -> Any:
    """Parse JSON while strictly rejecting duplicate keys in any object."""

    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"{label} contains duplicate JSON key {k!r}")
            out[k] = v
        return out

    return json.loads(raw_text, object_pairs_hook=_reject_dups)


def _logical_rel_within_root(root: Path, base_dir: Path, rel_path: str, *, source_label: str) -> str:
    """Compute a normalized logical POSIX relative path under ``root`` without resolving symlinks."""
    if not rel_path or os.path.isabs(rel_path):
        raise ValueError(f"{source_label} references absolute or empty path: {rel_path!r}")
    root_resolved = root.resolve()
    base_rel = base_dir.resolve().relative_to(root_resolved).as_posix()
    joined = rel_path if base_rel in ("", ".") else f"{base_rel}/{rel_path}"
    normalized = os.path.normpath(joined).replace("\\", "/")
    if normalized in (".", "..") or normalized.startswith("../") or os.path.isabs(normalized):
        raise ValueError(
            f"{source_label} references path outside checkpoint directory: {rel_path!r}"
        )
    return normalized


def _safe_child_path(root: Path, rel_path: str, *, source_label: str) -> Path:
    root_resolved = root.resolve()
    candidate = (root_resolved / rel_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"{source_label} references path outside checkpoint directory: {rel_path!r}"
        ) from exc
    return candidate


def _parse_safetensors_header(
    raw: bytes, label: str
) -> tuple[int, dict[str, tuple[tuple[int, ...], torch.dtype, tuple[int, int]]]]:
    if len(raw) < 8:
        raise ValueError(f"{label} is too short to be a valid safetensors file ({len(raw)} bytes)")
    (header_len,) = struct.unpack("<Q", raw[:8])
    if header_len == 0 or 8 + header_len > len(raw):
        raise ValueError(f"{label} has invalid safetensors header length {header_len}")
    header = _json_loads_no_duplicate_keys(raw[8 : 8 + header_len].decode("utf-8"), f"{label} safetensors header")
    if not isinstance(header, dict):
        raise ValueError(f"{label} safetensors header must be a JSON object")
    data_start = 8 + header_len
    payload_len = len(raw) - data_start
    entries: dict[str, tuple[tuple[int, ...], torch.dtype, tuple[int, int]]] = {}
    spans: list[tuple[int, int, str]] = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label} has malformed header entry for {name!r}")
        dtype_name = str(entry.get("dtype", ""))
        if dtype_name not in _SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"{label} tensor {name!r} has unsupported safetensors dtype {dtype_name!r}")
        dtype = _SAFETENSORS_DTYPE_MAP[dtype_name]
        shape = tuple(int(dim) for dim in entry.get("shape", ()))
        if any(dim < 0 for dim in shape):
            raise ValueError(f"{label} tensor {name!r} has negative shape dimension {shape}")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in offsets)
        ):
            raise ValueError(f"{label} tensor {name!r} has invalid data_offsets {offsets!r}")
        start, end = int(offsets[0]), int(offsets[1])
        expected_bytes = math.prod(shape) * dtype.itemsize
        if start < 0 or end < start or end > payload_len or (end - start) != expected_bytes:
            raise ValueError(
                f"{label} tensor {name!r} data_offsets {(start, end)} invalid for "
                f"shape {shape} dtype {dtype} (expected {expected_bytes} B, payload {payload_len} B)"
            )
        entries[str(name)] = (shape, dtype, (start, end))
        spans.append((start, end, str(name)))

    # Enforce strict non-overlapping, contiguous, complete payload coverage (no aliasing, holes, or trailer).
    spans.sort(key=lambda item: (item[0], item[1], item[2]))
    cursor = 0
    for start, end, name in spans:
        if start < cursor:
            raise ValueError(
                f"{label} tensor {name!r} overlaps preceding payload range ({start} < {cursor})"
            )
        if start > cursor:
            raise ValueError(
                f"{label} has unreferenced payload gap [{cursor}, {start}) before tensor {name!r}"
            )
        cursor = end
    if cursor != payload_len:
        raise ValueError(
            f"{label} has trailing unreferenced payload bytes [{cursor}, {payload_len})"
        )
    return data_start, entries


def _load_safetensors_from_bytes(raw: bytes, label: str) -> dict[str, torch.Tensor]:
    """Deserialize tensors directly from verified in-memory safetensors bytes (including F8_E8M0)."""
    data_start, entries = _parse_safetensors_header(raw, label)
    payload_view = memoryview(raw)[data_start:]
    tensors: dict[str, torch.Tensor] = {}
    for name, (shape, dtype, (start, end)) in entries.items():
        if start == end:
            tensors[name] = torch.empty(shape, dtype=dtype, device="cpu")
            continue
        # Copy into an owned writable bytearray so each tensor has independent storage,
        # triggers zero PyTorch non-writable buffer warnings, and allows raw bytes GC.
        raw_u8 = torch.frombuffer(bytearray(payload_view[start:end]), dtype=torch.uint8)
        tensors[name] = raw_u8.view(dtype).reshape(shape)
    return tensors


def _validate_stage1_config_dict(gkv_cfg: Mapping[str, Any]) -> dict[str, Any]:
    enabled = gkv_cfg.get("enabled", True)
    if enabled is not True:
        raise ValueError(f"Stage-1 GlobalKVTap config must have enabled=True, got {enabled!r}")
    prefix = str(gkv_cfg.get("prefix", STAGE1_TAP_PREFIX))
    if prefix != STAGE1_TAP_PREFIX:
        raise ValueError(f"Stage-1 GlobalKVTap requires prefix={STAGE1_TAP_PREFIX!r}, got {prefix!r}")

    def _require_int(field: str, expected: int) -> int:
        raw = gkv_cfg.get(field, expected)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw != expected:
            raise ValueError(f"Stage-1 GlobalKVTap requires {field}={expected}, got {raw!r}")
        return raw

    return {
        "enabled": True,
        "prefix": prefix,
        "kv_source_layer": _require_int("kv_source_layer", STAGE1_KV_SOURCE_LAYER),
        "index_source_layer": _require_int("index_source_layer", STAGE1_INDEX_SOURCE_LAYER),
        "k_sel": _require_int("k_sel", STAGE1_K_SEL),
        "num_heads": _require_int("num_heads", STAGE1_NUM_HEADS),
        "head_dim": _require_int("head_dim", STAGE1_HEAD_DIM),
        "q_rank": _require_int("q_rank", STAGE1_Q_RANK),
        "o_rank": _require_int("o_rank", STAGE1_O_RANK),
    }


def _validate_stage1_tensor_inventory(
    specs: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
    *,
    output_dtype: str,
) -> bool:
    """Validate exact hardcoded Stage-1 whitelist, completeness, shapes, and dtypes.

    Returns ``True`` when the optional lossless paired FP8+FP32 Markov head tensors are present.
    """
    required_keys: set[str] = set(STAGE1_TRAINED_HEAD_SPECS) | set(STAGE1_GLOBAL_KV_TAP_SPECS)
    for mod in STAGE1_MERGED_MTP_MODULES:
        required_keys.add(f"{mod}.weight")
        if output_dtype == "fp8":
            required_keys.add(f"{mod}.scale")
    allowed_keys = required_keys | set(STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS)

    present_keys = set(specs.keys())
    extra_keys = sorted(present_keys - allowed_keys)
    if extra_keys:
        raise ValueError(
            "Stage-1 GlobalKVTap checkpoint contains disallowed or frozen-weight keys "
            f"(outside hardcoded Stage-1 whitelist): {extra_keys[:10]}"
        )
    missing_keys = sorted(required_keys - present_keys)
    if missing_keys:
        raise ValueError(
            f"Stage-1 GlobalKVTap checkpoint is incomplete; missing required keys: {missing_keys[:10]}"
        )

    opt_present = sorted(set(STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS) & present_keys)
    if opt_present and len(opt_present) != len(STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS):
        opt_missing = sorted(set(STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS) - present_keys)
        raise ValueError(
            "Stage-1 GlobalKVTap checkpoint has partial lossless FP8 Markov head; "
            f"missing paired key(s): {opt_missing}"
        )
    has_lossless_fp8_markov = bool(opt_present)

    # Validate exact shapes and dtypes for all 13 merged MTP modules.
    for mod, (rows, cols) in STAGE1_MERGED_MTP_SHAPES.items():
        w_name = f"{mod}.weight"
        w_shape, w_dtype = specs[w_name]
        exp_w_dtype = torch.float8_e4m3fn if output_dtype == "fp8" else torch.bfloat16
        if w_shape != (rows, cols) or w_dtype != exp_w_dtype:
            raise ValueError(
                f"Stage-1 merged weight {w_name!r} must have shape {(rows, cols)} and dtype "
                f"{exp_w_dtype}, got shape {w_shape} and dtype {w_dtype}"
            )
        if output_dtype == "fp8":
            s_name = f"{mod}.scale"
            s_shape, s_dtype = specs[s_name]
            valid_scale_shapes = ((rows // 32, cols // 32), (rows, cols // 32))
            if s_dtype != torch.float8_e8m0fnu or s_shape not in valid_scale_shapes:
                raise ValueError(
                    f"Stage-1 merged scale {s_name!r} must have dtype torch.float8_e8m0fnu and "
                    f"shape in {valid_scale_shapes}, got shape {s_shape} and dtype {s_dtype}"
                )

    # Validate all 3 required trained heads + optional lossless FP8 Markov head + all 7 tap tensors.
    fixed_specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        **STAGE1_TRAINED_HEAD_SPECS,
        **STAGE1_GLOBAL_KV_TAP_SPECS,
    }
    if has_lossless_fp8_markov:
        fixed_specs.update(STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS)
    for name, (exp_shape, exp_dtype) in fixed_specs.items():
        shape, dtype = specs[name]
        if shape != exp_shape or dtype != exp_dtype:
            raise ValueError(
                f"Stage-1 tensor {name!r} must have shape {exp_shape} and dtype {exp_dtype}, "
                f"got shape {shape} and dtype {dtype}"
            )
    return has_lossless_fp8_markov


def resolve_mtp_merged_dir(checkpoint_dir: str | Path) -> Path | None:
    """Return the directory containing ``mtp_merged.safetensors`` under ``checkpoint_dir``, or ``None``."""
    root = Path(checkpoint_dir).expanduser()
    for rel in _MTP_MERGED_SUBDIRS:
        cand = root / rel if rel else root
        if (cand / "mtp_merged.safetensors").is_file():
            return cand
    return None


def _read_and_verify_bundle_bytes(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, Any], _ImmutableFileRecord, _ImmutableFileRecord | None]:
    """Read each logical Stage-1 file ONCE into an immutable ``(rel_path, raw, sha256)`` record."""
    root = Path(checkpoint_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"GlobalKVTap checkpoint directory does not exist: {root}")

    mtp_dir = resolve_mtp_merged_dir(root)
    if mtp_dir is None:
        raise FileNotFoundError(
            f"GlobalKVTap checkpoint requires mtp_merged.safetensors under {root}"
        )
    mtp_dir = mtp_dir.resolve()

    cfg_path = mtp_dir / "global_kv_tap_config.json"
    if not cfg_path.is_file():
        cfg_path = root / "global_kv_tap_config.json"
    manifest_logical = cfg_path if cfg_path.is_file() else (mtp_dir / "merge_manifest.json")
    has_manifest = manifest_logical.is_file()

    tap_logical: Path | None = mtp_dir / "global_kv_tap.safetensors"
    if not tap_logical.is_file():
        root_tap = root / "global_kv_tap.safetensors"
        tap_logical = root_tap if root_tap.is_file() else None

    records_by_rel: dict[str, _ImmutableFileRecord] = {}

    def _read_logical_record(base_dir: Path, rel_str: str, *, source_label: str) -> _ImmutableFileRecord:
        logical_rel = _logical_rel_within_root(root, base_dir, rel_str, source_label=source_label)
        cached = records_by_rel.get(logical_rel)
        if cached is not None:
            return cached
        target = _safe_child_path(root, logical_rel, source_label=source_label)
        if not target.is_file():
            raise FileNotFoundError(f"{source_label} references missing file: {target}")
        raw = target.read_bytes()
        rec = _ImmutableFileRecord(
            rel_path=logical_rel,
            raw=raw,
            sha256=hashlib.sha256(raw).hexdigest(),
        )
        records_by_rel[logical_rel] = rec
        return rec

    # Step 1: Single immutable read of payload files and optional manifest.
    mtp_rec = _read_logical_record(mtp_dir, "mtp_merged.safetensors", source_label="checkpoint")
    tap_rec = (
        _read_logical_record(tap_logical.parent, tap_logical.name, source_label="checkpoint")
        if tap_logical is not None
        else None
    )
    manifest_rec = (
        _read_logical_record(manifest_logical.parent, manifest_logical.name, source_label="checkpoint")
        if has_manifest
        else None
    )
    manifest: dict[str, Any] = {}
    if manifest_rec is not None:
        manifest = _json_loads_no_duplicate_keys(
            manifest_rec.raw.decode("utf-8"), manifest_rec.rel_path
        )
        if not isinstance(manifest, dict):
            raise ValueError(f"Expected JSON object in {manifest_rec.rel_path}")

    # Step 2: Verify checksum declarations strictly against the already-read immutable records.
    if verify_sha256:
        verified_payloads: set[str] = set()
        if manifest_rec is not None:
            digests = manifest.get("files_sha256")
            if isinstance(digests, Mapping):
                covered_by_manifest: set[str] = set()
                for rel_path, expected in digests.items():
                    rec = _read_logical_record(
                        manifest_logical.parent, str(rel_path), source_label=manifest_logical.name
                    )
                    if rec.sha256 != str(expected):
                        raise ValueError(
                            f"SHA-256 mismatch for {root / rec.rel_path}: "
                            f"expected {expected}, got {rec.sha256}"
                        )
                    covered_by_manifest.add(rec.rel_path)
                    verified_payloads.add(rec.rel_path)
                required_rels = {mtp_rec.rel_path} | ({tap_rec.rel_path} if tap_rec is not None else set())
                uncovered_manifest = sorted(required_rels - covered_by_manifest)
                if uncovered_manifest:
                    raise ValueError(
                        f"{manifest_logical.name} files_sha256 omits required payload file(s): "
                        f"{uncovered_manifest}"
                    )
        for sums_dir in dict.fromkeys((mtp_dir, root)):
            sums_path = sums_dir / "SHA256SUMS"
            if not sums_path.is_file():
                continue
            sums_rec = _read_logical_record(sums_dir, "SHA256SUMS", source_label="SHA256SUMS")
            for raw_line in sums_rec.raw.decode("utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2:
                    raise ValueError(f"Malformed SHA256SUMS line in {sums_path}: {raw_line!r}")
                expected, rel_name = parts[0].strip(), parts[1].strip().lstrip("*")
                rec = _read_logical_record(sums_dir, rel_name, source_label="SHA256SUMS")
                if rec.sha256 != expected:
                    raise ValueError(
                        f"SHA256SUMS mismatch for {root / rec.rel_path}: "
                        f"expected {expected}, got {rec.sha256}"
                    )
                verified_payloads.add(rec.rel_path)
        required_payloads = {mtp_rec.rel_path} | ({tap_rec.rel_path} if tap_rec is not None else set())
        uncovered = sorted(required_payloads - verified_payloads)
        if uncovered:
            raise ValueError(
                "GlobalKVTap checkpoint verification requires usable checksum coverage "
                f"(files_sha256 or SHA256SUMS) for all payload files; uncovered: {uncovered}"
            )

    output_dtype = str(manifest.get("output_dtype", "fp8")).strip().lower()
    if output_dtype not in ("fp8", "bf16"):
        raise ValueError(f"Unsupported GlobalKVTap checkpoint output_dtype {output_dtype!r}")

    merged_modules_raw = manifest.get("merged_modules")
    if merged_modules_raw is not None:
        if not isinstance(merged_modules_raw, (list, tuple)):
            raise ValueError("GlobalKVTap manifest merged_modules must be a list of module names")
        declared_mods = tuple(str(m) for m in merged_modules_raw)
        if len(declared_mods) != len(set(declared_mods)) or set(declared_mods) != set(STAGE1_MERGED_MTP_MODULES):
            raise ValueError(
                "Stage-1 GlobalKVTap manifest merged_modules must match the exact 13 Stage-1 modules; "
                f"got {declared_mods!r}"
            )
        merged_modules = STAGE1_MERGED_MTP_MODULES
    else:
        merged_modules = STAGE1_MERGED_MTP_MODULES

    gkv_cfg_raw = manifest.get("global_kv_tap") if isinstance(manifest, Mapping) else None
    gkv_cfg = _validate_stage1_config_dict(gkv_cfg_raw if isinstance(gkv_cfg_raw, Mapping) else {})

    # Step 3: Parse safetensors headers directly from immutable records and reject duplicates/overlaps.
    _, mtp_entries = _parse_safetensors_header(mtp_rec.raw, "mtp_merged.safetensors")
    combined_specs = {k: (shape, dtype) for k, (shape, dtype, _) in mtp_entries.items()}
    if tap_rec is not None:
        _, tap_entries = _parse_safetensors_header(tap_rec.raw, "global_kv_tap.safetensors")
        tap_specs = {k: (shape, dtype) for k, (shape, dtype, _) in tap_entries.items()}
        duplicates = sorted(set(combined_specs) & set(tap_specs))
        if duplicates:
            raise ValueError(
                "Stage-1 GlobalKVTap checkpoint contains duplicate tensor keys across "
                f"mtp_merged.safetensors and global_kv_tap.safetensors: {duplicates[:10]}"
            )
        combined_specs.update(tap_specs)

    has_lossless_fp8_markov = _validate_stage1_tensor_inventory(
        combined_specs, output_dtype=output_dtype
    )

    # Step 4: Construct composite identity EXCLUSIVELY from the immutable records (zero path re-resolution).
    identity_records: list[_ImmutableFileRecord] = [mtp_rec]
    if tap_rec is not None:
        identity_records.append(tap_rec)
    if manifest_rec is not None:
        identity_records.append(manifest_rec)

    h = hashlib.sha256()
    for rec in sorted(identity_records, key=lambda item: item.rel_path):
        h.update(rec.rel_path.encode("utf-8"))
        h.update(b"\0")
        h.update(rec.sha256.encode("ascii"))
        h.update(b"\n")
    checkpoint_sha256 = h.hexdigest()

    info: dict[str, Any] = {
        "checkpoint_dir": str(root),
        "mtp_merged_path": str(root / mtp_rec.rel_path),
        "global_kv_tap_path": None if tap_rec is None else str(root / tap_rec.rel_path),
        "config_path": None if manifest_rec is None else str(root / manifest_rec.rel_path),
        "checkpoint_sha256": checkpoint_sha256,
        "output_dtype": output_dtype,
        "merged_modules": merged_modules,
        "has_lossless_fp8_markov": has_lossless_fp8_markov,
        "global_kv_tap": gkv_cfg,
        "source_hf_repo": manifest.get("source_hf_repo"),
        "source_hf_revision": manifest.get("source_hf_revision"),
        "merge_manifest": manifest,
    }
    return info, mtp_rec, tap_rec


def inspect_global_kv_tap_checkpoint(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Validate a Stage-1 GlobalKVTap + distilled MTP checkpoint directory and compute its digest."""
    info, _, _ = _read_and_verify_bundle_bytes(checkpoint_dir, verify_sha256=verify_sha256)
    return info


def load_verified_stage1_snapshot(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
) -> VerifiedStage1Snapshot:
    """Single-read zero-TOCTOU verified loader returning CPU tensors + verified manifest metadata."""
    info, mtp_rec, tap_rec = _read_and_verify_bundle_bytes(
        checkpoint_dir, verify_sha256=verify_sha256
    )
    tensors: dict[str, torch.Tensor] = _load_safetensors_from_bytes(
        mtp_rec.raw, "mtp_merged.safetensors"
    )
    if tap_rec is not None:
        tap_tensors = _load_safetensors_from_bytes(
            tap_rec.raw, "global_kv_tap.safetensors"
        )
        duplicates = sorted(set(tensors) & set(tap_tensors))
        if duplicates:
            raise ValueError(
                "Stage-1 GlobalKVTap checkpoint contains duplicate tensor keys: "
                f"{duplicates[:10]}"
            )
        tensors.update(tap_tensors)

    # Re-verify loaded tensor shapes/dtypes and check full numerical integrity (0 NaNs/Infs).
    loaded_specs = {name: (tuple(t.shape), t.dtype) for name, t in tensors.items()}
    _validate_stage1_tensor_inventory(loaded_specs, output_dtype=info["output_dtype"])
    for name, tensor in tensors.items():
        if tensor.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            if not bool(torch.isfinite(tensor.float()).all()):
                raise ValueError(f"GlobalKVTap checkpoint tensor {name!r} contains non-finite values")
            if name == "mtp.2.markov_head.head.fp8_scale" and bool((tensor < 0).any()):
                raise ValueError(f"GlobalKVTap checkpoint scale {name!r} contains negative values")
        elif tensor.dtype == torch.float8_e8m0fnu:
            if bool((tensor.view(torch.uint8) == 255).any()):
                raise ValueError(f"GlobalKVTap checkpoint scale {name!r} contains UE8M0 NaN (0xFF)")
        elif tensor.dtype == torch.float8_e4m3fn:
            if bool(((tensor.view(torch.uint8) & 0x7F) == 0x7F).any()):
                raise ValueError(f"GlobalKVTap checkpoint FP8 tensor {name!r} contains E4M3 NaN")

    return VerifiedStage1Snapshot(info=info, tensors=tensors)


def load_mtp_merged_overrides(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load verified Stage-1 tensors on CPU via single-read snapshot validation."""
    snapshot = load_verified_stage1_snapshot(checkpoint_dir, verify_sha256=verify_sha256)
    return snapshot.tensors, snapshot.info


def unswizzle_f8_128x4_scale_mma_to_32x32(
    scale_mma_u8: torch.Tensor,
    *,
    rows: int,
    cols: int,
    nt: int,
    kt: int,
) -> torch.Tensor:
    """Unswizzle contiguous ``F8_128x4`` ``scale_mma`` bytes and validate exact 32x32 block constancy."""
    if rows % 32 != 0 or cols % 32 != 0:
        raise ValueError(f"rows/cols must be divisible by 32, got ({rows}, {cols})")
    phys = scale_mma_u8.contiguous().view(torch.uint8).reshape(-1)
    expected = nt * kt * 512
    if phys.numel() != expected:
        raise ValueError(f"Expected {expected} F8_128x4 bytes, got {phys.numel()}")
    unswizzled = (
        phys.reshape(1, nt, kt, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(nt * 128, kt * 4)[:rows, : cols // 32]
    )
    if bool((unswizzled == 255).any()):
        raise ValueError("F8_128x4 scale_mma contains UE8M0 NaN (0xFF)")
    blocks = unswizzled.reshape(rows // 32, 32, cols // 32)
    if not bool(torch.equal(blocks, blocks[:, 0:1, :].expand_as(blocks))):
        raise ValueError("F8_128x4 scale_mma is not constant across 32-row blocks")
    return blocks[:, 0, :].contiguous().view(torch.float8_e8m0fnu)
