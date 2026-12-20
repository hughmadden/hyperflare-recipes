# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 GlobalKVTap + distilled MTP checkpoint inspection, validation, and weight loading.

Supports both the canonical extracted Stage-1 bundle layout
(``global_kv_tap_config.json`` + ``mtp_merged.safetensors`` + ``global_kv_tap.safetensors``)
and the native ``merge_stage1_mtp.py`` layout (``merge_manifest.json`` + ``mtp_merged.safetensors``
with embedded ``mtp.2.global_kv_tap.*`` tensors).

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
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

REQUIRED_GLOBAL_KV_TAP_SUFFIXES: tuple[str, ...] = (
    "in_norm.weight",
    "q_down.weight",
    "q_norm.weight",
    "q_up.weight",
    "attn_sink",
    "o_down.weight",
    "o_up.weight",
)

STAGE1_MERGED_MTP_MODULES: tuple[str, ...] = (
    "mtp.0.attn.wq_a",
    "mtp.0.attn.wq_b",
    "mtp.0.attn.wkv",
    "mtp.0.attn.wo_b",
    "mtp.1.attn.wq_a",
    "mtp.1.attn.wq_b",
    "mtp.1.attn.wkv",
    "mtp.1.attn.wo_b",
    "mtp.2.attn.wq_a",
    "mtp.2.attn.wq_b",
    "mtp.2.attn.wkv",
    "mtp.2.attn.wo_b",
    "mtp.0.main_proj",
)

# Exact static per-rank device footprint of the 7 replicated GlobalKVTap tensors:
# in_norm [5120] BF16 (10,240) + q_down [256,5120] BF16 (2,621,440) + q_norm [256] BF16 (512)
# + q_up [8192,256] BF16 (4,194,304) + attn_sink [16] FP32 (64)
# + o_down [256,8192] BF16 (4,194,304) + o_up [5120,256] BF16 (2,621,440) = 13,642,304 B.
GLOBAL_KV_TAP_DEVICE_BYTES = 13_642_304
GLOBAL_KV_INDEX_STATE_OVERHEAD_BYTES = 131_072  # 64 slots * 512 * int32

_MTP_MERGED_SUBDIRS = ("", "stage1_v2_mtp_merged", "stage1_mtp_merged", "mtp_merged")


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
    kv_source_layer: int = 20
    index_source_layer: int = 36
    k_sel: int = 512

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
        head_dim: int,
        kv_source_layer: int,
        index_source_layer: int,
        k_sel: int = 512,
    ) -> "GlobalKVTapWeights":
        if in_norm.ndim != 1:
            raise ValueError(f"global_kv_tap.in_norm must be 1D, got {tuple(in_norm.shape)}")
        dim = int(in_norm.shape[0])
        if q_down.ndim != 2 or int(q_down.shape[1]) != dim:
            raise ValueError(f"global_kv_tap.q_down must have shape [q_rank, {dim}], got {tuple(q_down.shape)}")
        q_rank = int(q_down.shape[0])
        if q_norm.ndim != 1 or int(q_norm.shape[0]) != q_rank:
            raise ValueError(f"global_kv_tap.q_norm must have shape ({q_rank},), got {tuple(q_norm.shape)}")
        if q_up.ndim != 2 or int(q_up.shape[1]) != q_rank or int(q_up.shape[0]) % head_dim != 0:
            raise ValueError(
                f"global_kv_tap.q_up must have shape [H*{head_dim}, {q_rank}], got {tuple(q_up.shape)}"
            )
        num_heads = int(q_up.shape[0]) // head_dim
        if attn_sink.ndim != 1 or int(attn_sink.shape[0]) != num_heads:
            raise ValueError(
                f"global_kv_tap.attn_sink must have shape ({num_heads},), got {tuple(attn_sink.shape)}"
            )
        if o_down.ndim != 2 or int(o_down.shape[1]) != num_heads * head_dim:
            raise ValueError(
                f"global_kv_tap.o_down must have shape [o_rank, {num_heads * head_dim}], got {tuple(o_down.shape)}"
            )
        o_rank = int(o_down.shape[0])
        if o_up.ndim != 2 or tuple(o_up.shape) != (dim, o_rank):
            raise ValueError(
                f"global_kv_tap.o_up must have shape ({dim}, {o_rank}), got {tuple(o_up.shape)}"
            )
        if type(k_sel) is not int or k_sel < 1:
            raise ValueError(f"global_kv_tap.k_sel must be a positive integer, got {k_sel!r}")
        for name, tensor in (
            ("in_norm", in_norm),
            ("q_down", q_down),
            ("q_norm", q_norm),
            ("q_up", q_up),
            ("attn_sink", attn_sink),
            ("o_down", o_down),
            ("o_up", o_up),
        ):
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
            num_heads=num_heads,
            head_dim=head_dim,
            q_rank=q_rank,
            o_rank=o_rank,
            kv_source_layer=int(kv_source_layer),
            index_source_layer=int(index_source_layer),
            k_sel=int(k_sel),
        )

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, torch.Tensor],
        device: torch.device | str,
        *,
        prefix: str = "mtp.2.global_kv_tap",
        head_dim: int = 512,
        kv_source_layer: int = 20,
        index_source_layer: int = 36,
        k_sel: int = 512,
    ) -> "GlobalKVTapWeights":
        """Validate and upload ``GlobalKVTap`` tensors to persistent zero-offset device storage."""
        dev = torch.device(device)
        key_prefix = f"{prefix}." if prefix else ""
        missing = [f"{key_prefix}{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" not in tensors]
        if missing:
            raise KeyError(f"GlobalKVTap missing required tensors: {missing}")

        def _upload(suffix: str, dtype: torch.dtype) -> torch.Tensor:
            src = tensors[f"{key_prefix}{suffix}"]
            return persistent_copy(src.detach().to(device=dev, dtype=dtype).contiguous())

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
        prefix: str = "mtp.2.global_kv_tap",
        head_dim: int = 512,
        kv_source_layer: int = 20,
        index_source_layer: int = 36,
        k_sel: int = 512,
    ) -> "GlobalKVTapWeights | None":
        """Load optional ``GlobalKVTap`` tensors from a weight loader; return ``None`` when absent."""
        sources = getattr(loader, "_sources", None)
        if not isinstance(sources, Mapping):
            return None
        key_prefix = f"{prefix}."
        present = [s for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if f"{key_prefix}{s}" in sources]
        if not present:
            return None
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


def _verify_manifest_digests(root: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected JSON object in {manifest_path}")
    digests = manifest.get("files_sha256")
    if isinstance(digests, Mapping):
        for rel_path, expected in digests.items():
            target = root / str(rel_path)
            if not target.is_file():
                raise FileNotFoundError(f"{manifest_path.name} references missing file: {target}")
            actual = file_sha256(target)
            if actual != str(expected):
                raise ValueError(
                    f"SHA-256 mismatch for {target}: expected {expected}, got {actual}"
                )
    return manifest


def _verify_sha256sums(root: Path) -> None:
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file():
        return
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line in {sums_path}: {raw_line!r}")
        expected, rel_name = parts[0].strip(), parts[1].strip().lstrip("*")
        target = root / rel_name
        if not target.is_file():
            raise FileNotFoundError(f"SHA256SUMS references missing file: {target}")
        actual = file_sha256(target)
        if actual != expected:
            raise ValueError(f"SHA256SUMS mismatch for {target}: expected {expected}, got {actual}")


def _composite_directory_sha256(root: Path, rel_files: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for rel in sorted(set(rel_files)):
        target = root / rel
        if target.is_file():
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(file_sha256(target).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def resolve_mtp_merged_dir(checkpoint_dir: str | Path) -> Path | None:
    """Return the directory containing ``mtp_merged.safetensors`` under ``checkpoint_dir``, or ``None``."""
    root = Path(checkpoint_dir).expanduser()
    for rel in _MTP_MERGED_SUBDIRS:
        cand = root / rel if rel else root
        if (cand / "mtp_merged.safetensors").is_file():
            return cand
    return None


def inspect_global_kv_tap_checkpoint(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Validate a Stage-1 GlobalKVTap + distilled MTP checkpoint directory and compute its digest."""
    root = Path(checkpoint_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"GlobalKVTap checkpoint directory does not exist: {root}")

    mtp_dir = resolve_mtp_merged_dir(root)
    if mtp_dir is None:
        raise FileNotFoundError(
            f"GlobalKVTap checkpoint requires mtp_merged.safetensors under {root}"
        )
    mtp_path = mtp_dir / "mtp_merged.safetensors"

    # Prefer canonical `global_kv_tap_config.json`, falling back to `merge_manifest.json`.
    cfg_path = mtp_dir / "global_kv_tap_config.json"
    if not cfg_path.is_file():
        cfg_path = root / "global_kv_tap_config.json"
    manifest_path = cfg_path if cfg_path.is_file() else (mtp_dir / "merge_manifest.json")
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        if verify_sha256:
            manifest = _verify_manifest_digests(manifest_path.parent, manifest_path)
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify_sha256:
        _verify_sha256sums(mtp_dir)
        if mtp_dir != root:
            _verify_sha256sums(root)

    tap_path = mtp_dir / "global_kv_tap.safetensors"
    if not tap_path.is_file():
        root_tap = root / "global_kv_tap.safetensors"
        tap_path = root_tap if root_tap.is_file() else None

    gkv_cfg_raw = manifest.get("global_kv_tap") if isinstance(manifest, Mapping) else None
    gkv_cfg = dict(gkv_cfg_raw) if isinstance(gkv_cfg_raw, Mapping) else {}
    kv_source_layer = int(gkv_cfg.get("kv_source_layer", 20))
    index_source_layer = int(gkv_cfg.get("index_source_layer", 36))
    k_sel = int(gkv_cfg.get("k_sel", 512))
    num_heads = int(gkv_cfg.get("num_heads", 16))
    head_dim = int(gkv_cfg.get("head_dim", 512))
    q_rank = int(gkv_cfg.get("q_rank", 256))
    o_rank = int(gkv_cfg.get("o_rank", 256))
    prefix = str(gkv_cfg.get("prefix", "mtp.2.global_kv_tap"))

    output_dtype = str(manifest.get("output_dtype", "fp8")).strip().lower()
    if output_dtype not in ("fp8", "bf16"):
        raise ValueError(f"Unsupported GlobalKVTap checkpoint output_dtype {output_dtype!r}")

    merged_modules_raw = manifest.get("merged_modules")
    merged_modules = (
        tuple(str(m) for m in merged_modules_raw)
        if isinstance(merged_modules_raw, (list, tuple))
        else STAGE1_MERGED_MTP_MODULES
    )

    rel_files: list[str] = [mtp_path.relative_to(root).as_posix()]
    if tap_path is not None:
        rel_files.append(tap_path.relative_to(root).as_posix())
    if manifest_path.is_file():
        rel_files.append(manifest_path.relative_to(root).as_posix())

    checkpoint_sha256 = _composite_directory_sha256(root, tuple(rel_files))
    return {
        "checkpoint_dir": str(root),
        "mtp_merged_path": str(mtp_path),
        "global_kv_tap_path": None if tap_path is None else str(tap_path),
        "config_path": str(manifest_path) if manifest_path.is_file() else None,
        "checkpoint_sha256": checkpoint_sha256,
        "output_dtype": output_dtype,
        "merged_modules": merged_modules,
        "global_kv_tap": {
            "enabled": bool(gkv_cfg.get("enabled", True)),
            "prefix": prefix,
            "kv_source_layer": kv_source_layer,
            "index_source_layer": index_source_layer,
            "k_sel": k_sel,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "q_rank": q_rank,
            "o_rank": o_rank,
        },
        "source_hf_repo": manifest.get("source_hf_repo"),
        "source_hf_revision": manifest.get("source_hf_revision"),
        "merge_manifest": manifest,
    }


def load_mtp_merged_overrides(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load Stage-1 ``mtp_merged.safetensors`` (and optional separate ``global_kv_tap.safetensors``) on CPU."""
    info = inspect_global_kv_tap_checkpoint(checkpoint_dir, verify_sha256=verify_sha256)
    tensors: dict[str, torch.Tensor] = dict(load_file(info["mtp_merged_path"], device="cpu"))
    if info["global_kv_tap_path"] is not None:
        tap_tensors = load_file(info["global_kv_tap_path"], device="cpu")
        tensors.update(tap_tensors)
    for name, tensor in tensors.items():
        if tensor.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            if not bool(torch.isfinite(tensor.float()).all()):
                raise ValueError(f"GlobalKVTap checkpoint tensor {name!r} contains non-finite values")
        elif tensor.dtype == torch.float8_e8m0fnu:
            if bool((tensor.view(torch.uint8) == 255).any()):
                raise ValueError(f"GlobalKVTap checkpoint scale {name!r} contains UE8M0 NaN (0xFF)")
    return tensors, info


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
