# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ExLlamaV3 MUL1 checkpoint validation, dense dequantization, and routed expert loading for DeepSeek V4.1 Flash."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import torch
from ignition.progress import phase

from hyperflare_recipes.components.weights import (
    _aligned_range,
    prepare_experts_weights,
)
from hyperflare_recipes.parameters import mxfp8_packed_bytes
from ignition.preparation.persistent import persistent_empty, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

__all__ = [
    "EXL3_CODEBOOK_SENTINELS",
    "EXL3_DENSE_BITS",
    "EXL3_EXPERT_BITS",
    "EXL3_HADAMARD_BLOCK_SIZE",
    "EXL3_MCG_SENTINEL",
    "EXL3_MUL1_SENTINEL",
    "EXL3_SLOT_CHANNELS",
    "Exl3CheckpointBytes",
    "Exl3DequantCache",
    "dequantize_mul1_linear",
    "dequantize_mul1_source_slice",
    "dequantize_mul1_tiles",
    "estimate_exl3_checkpoint_bytes",
    "expected_exl3_linear_shape",
    "hadamard_128_matrix",
    "is_exl3_quantization",
    "load_exl3_attention_output",
    "load_exl3_mul1_experts",
    "mul1_codebook_lut",
    "quantize_mul1_source_to_mxfp8_blocks",
    "validate_exl3_quantization",
    "validate_exl3_sentinel",
    "validate_mul1_sentinel",
]

EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_MCG_SENTINEL = 0xCBAC1FED
EXL3_CODEBOOK_SENTINELS = {
    "mul1": EXL3_MUL1_SENTINEL,
    "mcg": EXL3_MCG_SENTINEL,
}
EXL3_HADAMARD_BLOCK_SIZE = 128
EXL3_SLOT_CHANNELS = 32
# Integer-rate b12x/EXL3 execution paths only.  Half-step widths (e.g. a 40-word
# K2.5 tile) are parsed by ``_exl3_tile_bits`` for diagnostics and rejected
# explicitly until the half-bit dequant path is available.
EXL3_EXPERT_BITS = (2, 3, 4, 5, 6)
EXL3_DENSE_BITS = (1, 2, 3, 4, 5, 6, 7, 8)


def _allowed_expert_bits(codebook: str | None = None) -> tuple[int, ...]:
    if codebook is None:
        return EXL3_EXPERT_BITS
    normalized = str(codebook).strip().lower()
    if normalized == "mul1":
        return EXL3_EXPERT_BITS
    if normalized == "mcg":
        return tuple(bits for bits in EXL3_EXPERT_BITS if bits >= 3)
    raise ValueError(
        f"unsupported EXL3 codebook {codebook!r}; "
        f"expected one of {tuple(EXL3_CODEBOOK_SENTINELS)}"
    )
_DEFAULT_CHUNK_N = 4096
_EXPERT_COPY_BATCH = 64

class Exl3DequantCache:
    """Loader-scoped cache for EXL3 MUL1 dequantization helper tables.

    Helper tensors are allocated inside ``CoreStorage.transient()`` during weight loading
    and must be released before exiting the transient pool so no allocation stays pinned.
    """

    def __init__(self) -> None:
        self._lut: dict[torch.device, torch.Tensor] = {}
        self._had128: dict[torch.device, torch.Tensor] = {}
        self._tile_indices: dict[tuple[torch.device, int], tuple[torch.Tensor, ...]] = {}

    def clear(self) -> None:
        self._lut.clear()
        self._had128.clear()
        self._tile_indices.clear()


def _nvfp4_head_bytes(rows: int, columns: int) -> int:
    """Return resident bytes for an NVFP4-packed [rows, columns] head (values + swizzled E4M3 scales + FP32 gain)."""
    scale_rows = -(-rows // 128) * 128
    scale_cols = -(-(columns // 16) // 4) * 4
    return rows * (columns // 2) + scale_rows * scale_cols + 4


def _mxfp8_head_bytes(rows: int, columns: int) -> int:
    """Return resident bytes for an MXFP8-packed [rows, columns] head (values + row scales + swizzled MMA scales)."""
    scale_rows = -(-rows // 128) * 128
    scale_cols = -(-(columns // 32) // 4) * 4
    return rows * columns + rows * (columns // 32) + scale_rows * scale_cols


def _wo_a_tiled_layer_bytes(
    local_groups: int, o_lora_rank: int, group_width: int
) -> int:
    """Extra resident bytes retained by ``b12x`` tiled WO-A decode storage for one layer."""
    # Matches b12x/gemm/_shared/wo_mxfp8.py:pack_fp8_block_scaled_weight_mxfp8.
    if (local_groups, o_lora_rank, group_width) == (4, 1024, 4096):
        return local_groups * o_lora_rank * group_width
    return 0


@dataclass(frozen=True)
class Exl3CheckpointBytes:
    """Resident device byte breakdown for a uniform EXL3 MUL1 DeepSeek V4.1 checkpoint.

    Separates tensors partitioned across tensor-parallel ranks (group-sharded attention,
    vocabulary-sharded output head, intermediate-sharded shared and routed experts, and
    head-sharded Engram projection) from tensors replicated on every rank (embeddings,
    norms, ``qkv_a``, routers, hyper-connection tables, KV compressors, indexers, vision
    encoder and aligner weights, and routed EXL3 Hadamard scale tables).
    """

    backbone_sharded_group_bytes: int
    backbone_sharded_head_bytes: int
    backbone_sharded_inter_bytes: int
    backbone_sharded_engram_bytes: int
    backbone_replicated_bytes: int
    backbone_routed_sharded_bytes: int
    backbone_routed_replicated_bytes: int
    draft_sharded_group_bytes: int
    draft_sharded_inter_bytes: int
    draft_main_proj_bytes: int
    draft_markov_head_bytes: int
    draft_replicated_bytes: int
    draft_routed_replicated_bytes: int
    num_layers: int
    draft_layers: int
    hidden_size: int
    vocab_size: int
    o_groups: int
    o_lora_rank: int
    group_width: int
    vision_replicated_bytes: int = 0
    draft_confidence_head_bytes: int = 0

    @property
    def backbone_non_moe_bytes(self) -> int:
        return (
            self.backbone_sharded_group_bytes
            + self.backbone_sharded_head_bytes
            + (self.backbone_sharded_inter_bytes - self.backbone_routed_sharded_bytes)
            + self.backbone_sharded_engram_bytes
            + (self.backbone_replicated_bytes - self.backbone_routed_replicated_bytes)
        )

    @property
    def draft_sharded_bytes(self) -> int:
        return (
            self.draft_sharded_group_bytes
            + self.draft_sharded_inter_bytes
            + self.draft_main_proj_bytes
            + self.draft_markov_head_bytes
        )

    @property
    def draft_bytes(self) -> int:
        return (
            self.draft_sharded_bytes
            + self.draft_replicated_bytes
            + self.draft_confidence_head_bytes
        )

    @property
    def device_bytes(self) -> int:
        return (
            self.backbone_sharded_group_bytes
            + self.backbone_sharded_head_bytes
            + self.backbone_sharded_inter_bytes
            + self.backbone_sharded_engram_bytes
            + self.backbone_replicated_bytes
            + self.vision_replicated_bytes
            + self.draft_bytes
        )

    def rank_weights_bytes(
        self,
        world_size: int,
        *,
        include_dspark: bool,
        vocabulary_parallel_sampling: bool = False,
        include_engram_full: bool = False,
        draft_head_quantization: str | None = None,
        markov_head_quantization: str | None = None,
        include_confidence_head: bool = True,
        include_vision: bool = True,
    ) -> int:
        """Return exact per-rank resident device weight bytes for ``world_size``."""
        if world_size < 1:
            raise ValueError(f"world_size must be positive, got {world_size}")
        local_groups = -(-self.o_groups // world_size)
        local_vocab = -(-self.vocab_size // (world_size * 64)) * 64
        wo_a_tiled = _wo_a_tiled_layer_bytes(
            local_groups, self.o_lora_rank, self.group_width
        )

        backbone = (
            self.backbone_sharded_group_bytes * local_groups // self.o_groups
            + self.backbone_sharded_head_bytes * local_vocab // self.vocab_size
            + -(-self.backbone_sharded_inter_bytes // world_size)
            + -(-self.backbone_sharded_engram_bytes // world_size)
            + (
                self.backbone_sharded_engram_bytes
                if world_size > 1 and include_engram_full
                else 0
            )
            + self.num_layers * wo_a_tiled
            + self.backbone_replicated_bytes
            + (self.vision_replicated_bytes if include_vision else 0)
        )
        if not include_dspark:
            return backbone

        main_sharded = world_size > 1 and self.hidden_size % (world_size * 64) == 0
        main_bytes = (
            -(-self.draft_main_proj_bytes // world_size)
            if main_sharded
            else self.draft_main_proj_bytes
        )
        markov_rows = local_vocab if vocabulary_parallel_sampling else self.vocab_size
        markov_rank = self.draft_markov_head_bytes // (self.vocab_size * 2)
        if markov_head_quantization == "fp8":
            markov_head_bytes = markov_rows * markov_rank + markov_rows * 4
        elif markov_head_quantization == "nvfp4":
            markov_head_bytes = _nvfp4_head_bytes(markov_rows, markov_rank)
        else:
            markov_head_bytes = markov_rows * markov_rank * 2
        draft_head_extra = 0
        if draft_head_quantization == "mxfp8":
            draft_head_extra = _mxfp8_head_bytes(local_vocab, self.hidden_size)
        elif draft_head_quantization == "nvfp4":
            draft_head_extra = _nvfp4_head_bytes(local_vocab, self.hidden_size)
        draft = (
            self.draft_sharded_group_bytes * local_groups // self.o_groups
            + -(-self.draft_sharded_inter_bytes // world_size)
            + main_bytes
            + markov_head_bytes
            + self.draft_layers * wo_a_tiled
            + self.draft_replicated_bytes
            + (self.draft_confidence_head_bytes if include_confidence_head else 0)
            + draft_head_extra
        )
        return backbone + draft


def is_exl3_quantization(quant: object) -> bool:
    """Return whether a checkpoint ``quantization_config`` declares EXL3 weights."""
    return isinstance(quant, dict) and quant.get("quant_method") == "exl3"


def validate_exl3_quantization(quant: object) -> None:
    """Validate DeepSeek V4.1 EXL3 checkpoint quantization metadata fail-closed."""
    if not is_exl3_quantization(quant):
        raise ValueError("expected EXL3 quantization_config with quant_method='exl3'")
    assert isinstance(quant, dict)
    codebook = str(quant.get("codebook", "")).strip().lower()
    if codebook not in EXL3_CODEBOOK_SENTINELS:
        raise ValueError(
            "DeepSeek V4.1 EXL3 requires codebook='mul1' or 'mcg'; "
            f"got {quant.get('codebook')!r}"
        )
    out_scales = quant.get("out_scales")
    if out_scales not in (None, "always", "never", "auto"):
        raise ValueError(
            f"unsupported DeepSeek V4.1 EXL3 out_scales setting: {out_scales!r}"
        )


def _validate_exl3_sentinel(
    value: torch.Tensor | int, *, name: str, expected: int, codebook: str
) -> None:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"{name}: expected scalar .{codebook} sentinel, got shape {tuple(value.shape)}"
            )
        if value.dtype not in (torch.int32, torch.uint32, torch.int64):
            raise TypeError(
                f"{name}: expected int32/uint32 .{codebook} sentinel, got {value.dtype}"
            )
        raw = int(value.item())
    elif isinstance(value, int) and not isinstance(value, bool):
        raw = int(value)
    else:
        raise TypeError(f"{name}: invalid .{codebook} sentinel type {type(value).__name__}")
    masked = raw & 0xFFFFFFFF
    if masked != expected:
        raise ValueError(
            f"{name}: expected EXL3 {codebook.upper()} sentinel {expected:#010x}, "
            f"got {masked:#010x}"
        )


def validate_mul1_sentinel(value: torch.Tensor | int, *, name: str) -> None:
    """Reject any EXL3 tensor whose codebook sentinel does not equal MUL1 ``0x83DCD12D``."""
    _validate_exl3_sentinel(
        value, name=name, expected=EXL3_MUL1_SENTINEL, codebook="mul1"
    )


def validate_exl3_sentinel(
    value: torch.Tensor | int, *, name: str, codebook: str = "mul1"
) -> None:
    """Reject any EXL3 tensor whose sentinel does not match its declared codebook."""
    normalized = str(codebook).strip().lower()
    expected = EXL3_CODEBOOK_SENTINELS.get(normalized)
    if expected is None:
        raise ValueError(
            f"unsupported EXL3 codebook {codebook!r}; "
            f"expected one of {tuple(EXL3_CODEBOOK_SENTINELS)}"
        )
    _validate_exl3_sentinel(value, name=name, expected=expected, codebook=normalized)


def mul1_codebook_lut(
    device: torch.device | str,
    *,
    cache: Exl3DequantCache | None = None,
) -> torch.Tensor:
    """Return the exact 65,536-entry FP16 LUT for ExLlamaV3 ``cb == 2`` (MUL1)."""
    dev = torch.device(device)
    if cache is not None:
        cached = cache._lut.get(dev)
        if cached is not None:
            return cached
    states = torch.arange(65536, dtype=torch.int64)
    product = (states * EXL3_MUL1_SENTINEL) & 0xFFFFFFFF
    byte_sum = (
        (product & 0xFF)
        + ((product >> 8) & 0xFF)
        + ((product >> 16) & 0xFF)
        + ((product >> 24) & 0xFF)
    )
    acc_fp16 = (byte_sum + 0x6400).to(torch.uint16).view(torch.float16)
    k_inv = (
        torch.tensor([0x1EEE], dtype=torch.uint16)
        .view(torch.float16)
        .to(torch.float64)[0]
    )
    k_bias = (
        torch.tensor([0xC931], dtype=torch.uint16)
        .view(torch.float16)
        .to(torch.float64)[0]
    )
    lut = (acc_fp16.to(torch.float64) * k_inv + k_bias).to(torch.float16).to(dev)
    if cache is not None:
        cache._lut[dev] = lut
    return lut


def hadamard_128_matrix(
    device: torch.device | str,
    *,
    cache: Exl3DequantCache | None = None,
) -> torch.Tensor:
    """Return the orthonormal 128x128 Sylvester Hadamard matrix in FP32."""
    dev = torch.device(device)
    if cache is not None:
        cached = cache._had128.get(dev)
        if cached is not None:
            return cached
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < EXL3_HADAMARD_BLOCK_SIZE:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    mat = (h / (EXL3_HADAMARD_BLOCK_SIZE**0.5)).to(device=dev, dtype=torch.float32)
    if cache is not None:
        cache._had128[dev] = mat
    return mat


def _tile_index_tables(
    device: torch.device,
    bits: int,
    *,
    cache: Exl3DequantCache | None = None,
) -> tuple[torch.Tensor, ...]:
    key = (device, bits)
    if cache is not None:
        cached = cache._tile_indices.get(key)
        if cached is not None:
            return cached
    width = 8 * bits
    idx = torch.arange(256, device=device, dtype=torch.int64)
    end_bit = (idx + 257) * bits
    start_bit = end_bit - 16
    first_word = (start_bit // 32) % width
    last_word = ((end_bit - 1) // 32) % width
    shift = (end_bit - 1) // 32 * 32 + 32 - end_bit
    lanes = idx // 8
    j = idx % 8
    r = lanes % 4
    n_local = 2 * (lanes // 8) + ((lanes >> 2) & 1) + torch.where(j >= 4, 8, 0)
    k_offsets = torch.stack((2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9), dim=-1)
    k_local = k_offsets[idx, j % 4]
    tables = (first_word, last_word, shift, k_local, n_local)
    if cache is not None:
        cache._tile_indices[key] = tables
    return tables


@torch.no_grad()
def dequantize_mul1_tiles(
    trellis: torch.Tensor,
    *,
    lut: torch.Tensor | None = None,
    cache: Exl3DequantCache | None = None,
) -> torch.Tensor:
    """Decode ``[K/16, N/16, 16*bits]`` int16 EXL3 MUL1 tiles to FP32 ``[K, N]``."""
    if trellis.ndim != 3 or trellis.dtype != torch.int16:
        raise ValueError(
            f"EXL3 trellis must be 3D int16 [K/16, N/16, 16*bits], got {trellis.dtype} {tuple(trellis.shape)}"
        )
    k_tiles, n_tiles, tile_i16 = trellis.shape
    bits = _exl3_tile_bits(
        int(tile_i16), name="EXL3 trellis", allowed=EXL3_DENSE_BITS
    )
    device = trellis.device
    table = mul1_codebook_lut(device, cache=cache) if lut is None else lut
    first_word, last_word, shift, k_local, n_local = _tile_index_tables(
        device, bits, cache=cache
    )
    width = 8 * bits
    words = (
        trellis.contiguous()
        .view(torch.uint16)
        .to(torch.int64)
        .reshape(k_tiles, n_tiles, width, 2)
    )
    tile_u32 = words[..., 0] | (words[..., 1] << 16)
    merged = (tile_u32[:, :, first_word] << 32) | tile_u32[:, :, last_word]
    states = (merged >> shift) & 0xFFFF
    vals = table[states].to(torch.float32)
    blocks = torch.empty((k_tiles, n_tiles, 16, 16), dtype=torch.float32, device=device)
    blocks[:, :, k_local, n_local] = vals
    return blocks.permute(0, 2, 1, 3).reshape(k_tiles * 16, n_tiles * 16).contiguous()


def _apply_h128_and_scales(
    q_kn: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    h128: torch.Tensor,
) -> torch.Tensor:
    """Compute exact PyTorch linear weight ``W_nk = diag(svh) @ H128 @ Q^T @ H128 @ diag(suh)``."""
    k_dim, n_dim = q_kn.shape
    w_kn = (q_kn.reshape(k_dim, n_dim // 128, 128) @ h128).reshape(k_dim, n_dim)
    w_kn.mul_(svh.to(torch.float32).unsqueeze(0))
    w_nk = w_kn.transpose(0, 1).contiguous()
    del w_kn
    w_nk = (w_nk.reshape(n_dim, k_dim // 128, 128) @ h128).reshape(n_dim, k_dim)
    w_nk.mul_(suh.to(torch.float32).unsqueeze(0))
    return w_nk


@torch.no_grad()
def dequantize_mul1_linear(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    mul1: torch.Tensor | int | None = None,
    name: str = "",
    out_dtype: torch.dtype = torch.bfloat16,
    chunk_n: int = _DEFAULT_CHUNK_N,
    cache: Exl3DequantCache | None = None,
) -> torch.Tensor:
    """Dequantize one EXL3 MUL1 linear layer into a dense ``[N, K]`` weight matrix.

    Follows ExLlamaV3 full-rotation convention ``y = ((x * suh) @ H128 @ Q @ H128) * svh``,
    producing ``W_nk`` such that ``y = x @ W_nk.T``. Processes ``N`` in 128-aligned chunks to
    bound peak transient memory.
    """
    if mul1 is not None:
        validate_mul1_sentinel(mul1, name=name or "exl3.linear")
    if trellis.ndim != 3 or trellis.dtype != torch.int16:
        raise ValueError(f"{name}: expected int16 [K/16, N/16, 16*bits] trellis")
    k_tiles, n_tiles, _ = trellis.shape
    k_dim, n_dim = k_tiles * 16, n_tiles * 16
    if k_dim % EXL3_HADAMARD_BLOCK_SIZE != 0 or n_dim % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(
            f"{name}: EXL3 MUL1 requires K and N divisible by 128, got K={k_dim}, N={n_dim}"
        )
    if suh.ndim != 1 or suh.shape[0] != k_dim or suh.dtype != torch.float16:
        raise ValueError(
            f"{name}: suh must be fp16[{k_dim}], got {suh.dtype} {tuple(suh.shape)}"
        )
    if svh.ndim != 1 or svh.shape[0] != n_dim or svh.dtype != torch.float16:
        raise ValueError(
            f"{name}: svh must be fp16[{n_dim}], got {svh.dtype} {tuple(svh.shape)}"
        )
    if chunk_n <= 0 or chunk_n % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError("chunk_n must be a positive multiple of 128")

    device = trellis.device
    lut = mul1_codebook_lut(device, cache=cache)
    h128 = hadamard_128_matrix(device, cache=cache)
    suh_dev = suh.to(device=device)
    svh_dev = svh.to(device=device)
    out = torch.empty((n_dim, k_dim), dtype=out_dtype, device=device)
    for n0 in range(0, n_dim, chunk_n):
        n1 = min(n0 + chunk_n, n_dim)
        q_kn = dequantize_mul1_tiles(
            trellis[:, n0 // 16 : n1 // 16, :], lut=lut, cache=cache
        )
        w_nk = _apply_h128_and_scales(q_kn, suh_dev, svh_dev[n0:n1], h128)
        out[n0:n1].copy_(w_nk.to(out_dtype))
        del q_kn, w_nk
    return out


_LAYER_PREFIX_RE = re.compile(r"^(layers|mtp)\.(\d+)\.(.+)$")


def expected_exl3_linear_shape(config, prefix: str) -> tuple[int, int] | None:
    """Return expected global ``(N, K)`` shape for a DeepSeek V4.1 EXL3 linear projection."""
    text = getattr(config, "text", None)
    if not isinstance(text, dict):
        return None
    hidden = int(text["hidden_size"])
    if prefix == "head":
        return (int(text["vocab_size"]), hidden)
    if prefix == "mtp.0.main_proj":
        targets = text.get("dspark_target_layer_ids")
        if not targets:
            return None
        return (hidden, len(targets) * hidden)
    match = _LAYER_PREFIX_RE.match(prefix)
    if match is None:
        return None
    kind, _layer_idx, suffix = match.groups()
    q_lora = int(text["q_lora_rank"])
    num_heads = int(text["num_attention_heads"])
    head_dim = int(text["head_dim"])
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    inter = int(text["moe_intermediate_size"])
    if suffix == "attn.wq_a":
        return (q_lora, hidden)
    if suffix == "attn.wkv":
        return (head_dim, hidden)
    if suffix == "attn.wq_b":
        return (num_heads * head_dim, q_lora)
    if suffix == "attn.wo_b":
        return (hidden, o_groups * o_rank)
    if suffix.startswith("attn.wo_a.slice."):
        group_str = suffix[len("attn.wo_a.slice.") :]
        if group_str.isdigit():
            return (o_rank, num_heads * head_dim // o_groups)
    if suffix in ("ffn.shared_experts.w1", "ffn.shared_experts.w3"):
        return (inter, hidden)
    if suffix == "ffn.shared_experts.w2":
        return (hidden, inter)
    if kind == "layers":
        if suffix in ("attn.compressor.wkv", "attn.compressor.wgate"):
            return (head_dim, hidden)
        if suffix == "attn.indexer.wk":
            return (int(text["index_head_dim"]), head_dim)
        if suffix == "attn.indexer.wq_b":
            return (int(text["index_n_heads"]) * int(text["index_head_dim"]), q_lora)
        if suffix == "engram.wkv":
            ngrams = int(text["engram_max_ngram_size"]) - 1
            engram_in = ngrams * int(text["engram_n_heads"]) * int(text["engram_head_dim"])
            engram_out = (int(text["hc_mult"]) + 1) * hidden
            return (engram_out, engram_in)
    if kind == "mtp" and suffix == "markov_head.head":
        return (int(text["vocab_size"]), int(text["dspark_markov_rank"]))
    return None


def _validate_expected_exl3_shape(
    loader,
    prefix: str,
    n_dim: int,
    k_dim: int,
    expected_shape: tuple[int, int] | None,
) -> None:
    expected = (
        expected_shape
        if expected_shape is not None
        else expected_exl3_linear_shape(getattr(loader, "config", None), prefix)
    )
    if expected is not None and (n_dim, k_dim) != expected:
        raise ValueError(
            f"{prefix}: expected global EXL3 source shape {expected}, got {(n_dim, k_dim)}"
        )


def _inspect_exl3_linear_sources(loader, prefix: str):
    has_mul1 = f"{prefix}.mul1" in loader._sources
    has_mcg = f"{prefix}.mcg" in loader._sources
    if has_mul1 and has_mcg:
        raise ValueError(
            f"{prefix}: EXL3 dense linear carries both .mul1 and .mcg markers"
        )
    if has_mcg and not has_mul1:
        raise ValueError(
            f"{prefix}: EXL3 MCG dense linear dequantization is unsupported; "
            "only MUL1 dense projections are executable (MCG is supported for routed experts)"
        )
    keys = (f"{prefix}.trellis", f"{prefix}.suh", f"{prefix}.svh", f"{prefix}.mul1")
    missing = [k for k in keys if k not in loader._sources]
    if missing:
        raise ValueError(f"{prefix}: missing EXL3 tensor(s): {', '.join(missing)}")
    trellis_src, suh_src, svh_src, mul1_src = (loader._sources[k] for k in keys)
    if trellis_src.dtype != torch.int16 or len(trellis_src.shape) != 3:
        raise ValueError(
            f"{prefix}.trellis: expected 3D int16, got {trellis_src.dtype} {tuple(trellis_src.shape)}"
        )
    k_tiles, n_tiles, tile_i16_raw = trellis_src.shape
    tile_i16 = int(tile_i16_raw)
    _exl3_tile_bits(
        tile_i16, name=f"{prefix}.trellis", allowed=EXL3_DENSE_BITS
    )
    k_dim, n_dim = k_tiles * 16, n_tiles * 16
    if k_dim % EXL3_HADAMARD_BLOCK_SIZE != 0 or n_dim % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(
            f"{prefix}: EXL3 MUL1 requires K and N divisible by 128, got K={k_dim}, N={n_dim}"
        )
    if suh_src.dtype != torch.float16 or tuple(suh_src.shape) != (k_dim,):
        raise ValueError(
            f"{prefix}.suh: expected fp16[{k_dim}], got {suh_src.dtype} {tuple(suh_src.shape)}"
        )
    if svh_src.dtype != torch.float16 or tuple(svh_src.shape) != (n_dim,):
        raise ValueError(
            f"{prefix}.svh: expected fp16[{n_dim}], got {svh_src.dtype} {tuple(svh_src.shape)}"
        )
    if mul1_src.dtype not in (torch.int32, torch.uint32, torch.int64):
        raise ValueError(
            f"{prefix}.mul1: expected integer scalar, got {mul1_src.dtype}"
        )
    return trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16


def _validate_source_mul1(loader, mul1_src, *, prefix: str) -> None:
    buf = torch.empty(mul1_src.shape, dtype=mul1_src.dtype, device=loader.device)
    loader._copy(buf, mul1_src, numeric=False)
    loader._session.flush()
    validate_mul1_sentinel(buf, name=f"{prefix}.mul1")


@torch.no_grad()
def dequantize_mul1_source_slice(
    loader,
    prefix: str,
    *,
    rows: tuple[int, int] | None = None,
    columns: tuple[int, int] | None = None,
    pad: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
    temporary: bool = False,
    chunk_n: int = _DEFAULT_CHUNK_N,
    expected_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Dequantize a requested ``(rows, columns)`` slice of an EXL3 MUL1 linear layer into dense storage.

    Reads only the enclosing 128-aligned Hadamard blocks from ``loader._sources`` and processes
    rows in bounded chunks so transient GPU memory stays small even for wide vocabulary heads.
    """
    loader._require_open()
    trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16 = (
        _inspect_exl3_linear_sources(loader, prefix)
    )
    _validate_expected_exl3_shape(loader, prefix, n_dim, k_dim, expected_shape)
    _validate_source_mul1(loader, mul1_src, prefix=prefix)

    r0, r1 = _aligned_range(rows, max(n_dim, rows[1]) if pad and rows else n_dim, 1)
    c0, c1 = _aligned_range(
        columns, max(k_dim, columns[1]) if pad and columns else k_dim, 1
    )
    alloc_zeros = torch.zeros if temporary else persistent_zeros
    out = alloc_zeros((r1 - r0, c1 - c0), dtype=out_dtype, device=loader.device)

    nr = max(0, min(r1, n_dim) - r0)
    nc = max(0, min(c1, k_dim) - c0)
    if nr == 0 or nc == 0:
        return out

    kb0 = (c0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    kb1 = (
        (c0 + nc + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE
    ) * EXL3_HADAMARD_BLOCK_SIZE
    kt0, kt1 = kb0 // 16, kb1 // 16
    nb0 = (r0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    nb1 = (
        (r0 + nr + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE
    ) * EXL3_HADAMARD_BLOCK_SIZE

    suh_blk = torch.empty((kb1 - kb0,), dtype=torch.float16, device=loader.device)
    loader._copy(suh_blk, suh_src[kb0:kb1], numeric=False)
    loader._session.flush()

    cache = getattr(loader, "_exl3_cache", None)
    lut = mul1_codebook_lut(loader.device, cache=cache)
    h128 = hadamard_128_matrix(loader.device, cache=cache)
    col_off = c0 - kb0

    for cn0 in range(nb0, nb1, chunk_n):
        cn1 = min(cn0 + chunk_n, nb1)
        nt0, nt1 = cn0 // 16, cn1 // 16
        trellis_chunk = torch.empty(
            (kt1 - kt0, nt1 - nt0, tile_i16), dtype=torch.int16, device=loader.device
        )
        svh_chunk = torch.empty((cn1 - cn0,), dtype=torch.float16, device=loader.device)
        loader._copy(trellis_chunk, trellis_src[kt0:kt1, nt0:nt1, :], numeric=False)
        loader._copy(svh_chunk, svh_src[cn0:cn1], numeric=False)
        loader._session.flush()

        q_kn = dequantize_mul1_tiles(trellis_chunk, lut=lut, cache=cache)
        del trellis_chunk
        w_nk = _apply_h128_and_scales(q_kn, suh_blk, svh_chunk, h128)
        del q_kn, svh_chunk

        ov0 = max(cn0, r0)
        ov1 = min(cn1, r0 + nr)
        if ov1 > ov0:
            out[ov0 - r0 : ov1 - r0, :nc].copy_(
                w_nk[ov0 - cn0 : ov1 - cn0, col_off : col_off + nc].to(out_dtype)
            )
        del w_nk

    del suh_blk
    if not temporary:
        record_numeric_tensor(out)
    return out


@torch.no_grad()
def quantize_mul1_source_to_mxfp8_blocks(
    loader,
    prefix: str,
    *,
    rows: tuple[int, int] | None = None,
    columns: tuple[int, int] | None = None,
    pad: bool = False,
    temporary: bool = True,
    k_alignment: int = 128,
    chunk_n: int = _DEFAULT_CHUNK_N,
    expected_shape: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Dequantize an EXL3 MUL1 dense projection slice and quantize it to native ``(1, 32)`` MXFP8 blocks.

    Returns ``(values_fp8, scales_u8, 1, 32)`` matching ``BlockFP8WeightLoader._dense_blocks`` so
    ``_pack_blocks`` and ``wo_projection.pack_weights`` consume it without downstream changes.
    """
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    loader._require_open()
    trellis_src, suh_src, svh_src, mul1_src, n_dim, k_dim, tile_i16 = (
        _inspect_exl3_linear_sources(loader, prefix)
    )
    _validate_expected_exl3_shape(loader, prefix, n_dim, k_dim, expected_shape)
    _validate_source_mul1(loader, mul1_src, prefix=prefix)

    r0, r1 = _aligned_range(rows, max(n_dim, rows[1]) if pad and rows else n_dim, 1)
    c0, c1 = _aligned_range(
        columns, max(k_dim, columns[1]) if pad and columns else k_dim, 32
    )
    out_rows, out_cols = r1 - r0, c1 - c0
    allocate = torch.empty if temporary or out_cols % k_alignment else persistent_empty
    values = allocate(
        (out_rows, out_cols), dtype=torch.float8_e4m3fn, device=loader.device
    )
    scales = torch.empty(
        (out_rows, out_cols // 32), dtype=torch.uint8, device=loader.device
    )

    nr = max(0, min(r1, n_dim) - r0)
    nc = max(0, min(c1, k_dim) - c0)
    if nr != out_rows or nc != out_cols:
        values.zero_()
        scales.fill_(127)
    if nr == 0 or nc == 0:
        return values, scales, 1, 32

    kb0 = (c0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    kb1 = (
        (c0 + nc + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE
    ) * EXL3_HADAMARD_BLOCK_SIZE
    kt0, kt1 = kb0 // 16, kb1 // 16
    nb0 = (r0 // EXL3_HADAMARD_BLOCK_SIZE) * EXL3_HADAMARD_BLOCK_SIZE
    nb1 = (
        (r0 + nr + EXL3_HADAMARD_BLOCK_SIZE - 1) // EXL3_HADAMARD_BLOCK_SIZE
    ) * EXL3_HADAMARD_BLOCK_SIZE

    suh_blk = torch.empty((kb1 - kb0,), dtype=torch.float16, device=loader.device)
    loader._copy(suh_blk, suh_src[kb0:kb1], numeric=False)
    loader._session.flush()

    cache = getattr(loader, "_exl3_cache", None)
    lut = mul1_codebook_lut(loader.device, cache=cache)
    h128 = hadamard_128_matrix(loader.device, cache=cache)
    col_off = c0 - kb0

    for cn0 in range(nb0, nb1, chunk_n):
        cn1 = min(cn0 + chunk_n, nb1)
        nt0, nt1 = cn0 // 16, cn1 // 16
        trellis_chunk = torch.empty(
            (kt1 - kt0, nt1 - nt0, tile_i16), dtype=torch.int16, device=loader.device
        )
        svh_chunk = torch.empty((cn1 - cn0,), dtype=torch.float16, device=loader.device)
        loader._copy(trellis_chunk, trellis_src[kt0:kt1, nt0:nt1, :], numeric=False)
        loader._copy(svh_chunk, svh_src[cn0:cn1], numeric=False)
        loader._session.flush()

        q_kn = dequantize_mul1_tiles(trellis_chunk, lut=lut, cache=cache)
        del trellis_chunk
        w_nk = _apply_h128_and_scales(q_kn, suh_blk, svh_chunk, h128)
        del q_kn, svh_chunk

        ov0 = max(cn0, r0)
        ov1 = min(cn1, r0 + nr)
        if ov1 > ov0:
            sub_bf16 = (
                w_nk[ov0 - cn0 : ov1 - cn0, col_off : col_off + nc]
                .to(torch.bfloat16)
                .contiguous()
            )
            del w_nk
            block = quantize_mxfp8_rows_torch(sub_bf16)
            del sub_bf16
            values[ov0 - r0 : ov1 - r0, :nc].copy_(block.values)
            scales[ov0 - r0 : ov1 - r0, : nc // 32].copy_(
                block.scale_rows.view(torch.uint8).reshape(ov1 - ov0, nc // 32)
            )
            del block
        else:
            del w_nk

    del suh_blk
    return values, scales, 1, 32


@torch.no_grad()
def load_exl3_attention_output(
    loader, prefix: str, groups: tuple[int, int], *, pad: bool = False
):
    """Reassemble sliced EXL3 ``wo_a.slice.{0..7}`` and ``wo_b`` into packed MXFP8 ``wo_projection`` weights."""
    from b12x.gemm import wo_projection

    loader._require_open()
    text = loader.config.text
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    group_width = int(text["num_attention_heads"]) * int(text["head_dim"]) // o_groups
    g0, g1 = groups
    if g0 < 0 or g1 <= g0 or g0 % o_rank != 0 or g1 % o_rank != 0:
        raise ValueError(
            f"{prefix}: attention output group range {groups} must align to o_lora_rank={o_rank}"
        )
    if not pad and g1 > o_groups * o_rank:
        raise ValueError(
            f"{prefix}: group range {groups} exceeds o_groups * o_lora_rank ({o_groups * o_rank})"
        )
    first_group = g0 // o_rank
    num_groups = (g1 - g0) // o_rank

    a = persistent_empty(
        (num_groups * o_rank, group_width),
        dtype=torch.float8_e4m3fn,
        device=loader.device,
    )
    sa = torch.empty(
        (num_groups * o_rank, group_width // 32),
        dtype=torch.uint8,
        device=loader.device,
    )
    for idx in range(num_groups):
        grp = first_group + idx
        r_start = idx * o_rank
        r_stop = r_start + o_rank
        if grp < o_groups:
            vals, sc, _, _ = quantize_mul1_source_to_mxfp8_blocks(
                loader,
                f"{prefix}.wo_a.slice.{grp}",
                temporary=True,
                expected_shape=(o_rank, group_width),
            )
            a[r_start:r_stop].copy_(vals)
            sa[r_start:r_stop].copy_(sc)
            del vals, sc
        else:
            a[r_start:r_stop].zero_()
            sa[r_start:r_stop].fill_(127)

    b, sb, _, _ = quantize_mul1_source_to_mxfp8_blocks(
        loader,
        f"{prefix}.wo_b",
        columns=groups,
        pad=pad,
        temporary=False,
        expected_shape=(int(text["hidden_size"]), o_groups * o_rank),
    )
    return wo_projection.pack_weights(
        a,
        sa.view(torch.float8_e8m0fnu),
        b,
        sb.view(torch.float8_e8m0fnu),
        groups=num_groups,
        group_width=group_width,
        rank=o_rank,
        hidden=int(text["hidden_size"]),
        block_size=(1, 32),
        allocate=persistent_empty,
    )


@torch.no_grad()
def load_exl3_mul1_experts(
    loader,
    prefixes: list[str] | tuple[str, ...],
    *,
    hidden_size: int,
    intermediate_size: int,
    intermediate_range: tuple[int, int] | None,
    swiglu_limit: float | None,
    layer: int | None = None,
    draft: bool = False,
):
    """Load uniform per-layer EXL3 MUL1 routed experts directly into ``b12x.moe.fused_moe`` without requantization."""
    from b12x.moe import fused_moe as moe

    loader._require_open()
    prefixes = tuple(prefixes)
    num_experts = len(prefixes)
    if num_experts <= 0:
        raise ValueError("EXL3 routed expert layer requires at least one expert")
    probe = f"{prefixes[0]}.w1"
    has_mul1 = f"{probe}.mul1" in loader._sources
    has_mcg = f"{probe}.mcg" in loader._sources
    if has_mul1 and has_mcg:
        raise ValueError(
            f"{prefixes[0]}: EXL3 expert carries both .mul1 and .mcg markers"
        )
    codebook = "mcg" if has_mcg and not has_mul1 else "mul1"
    expected_sentinel = EXL3_CODEBOOK_SENTINELS[codebook]
    cb_upper = codebook.upper()
    if hidden_size <= 0 or hidden_size % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(
            f"EXL3 experts require hidden_size divisible by 128, got {hidden_size}"
        )
    if intermediate_size <= 0 or intermediate_size % EXL3_HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(
            f"EXL3 experts require intermediate_size divisible by 128, got {intermediate_size}"
        )

    first, last = _aligned_range(
        intermediate_range, intermediate_size, EXL3_SLOT_CHANNELS
    )
    local_inter = last - first
    if (
        first % EXL3_HADAMARD_BLOCK_SIZE != 0
        or local_inter % EXL3_HADAMARD_BLOCK_SIZE != 0
    ):
        raise ValueError(
            f"EXL3 MUL1 intermediate_range {(first, last)} must start and span on "
            f"{EXL3_HADAMARD_BLOCK_SIZE}-channel Hadamard blocks (also divisible by {EXL3_SLOT_CHANNELS})"
        )
    if local_inter <= 0:
        raise ValueError(
            f"EXL3 MUL1 intermediate_range {(first, last)} must be non-empty"
        )

    hidden_tiles = hidden_size // 16
    global_inter_tiles = intermediate_size // 16
    first_tile, last_tile = first // 16, last // 16
    slots = local_inter // EXL3_SLOT_CHANNELS
    layer_label = (
        f"{'mtp' if draft else 'layers'}.{layer if layer is not None else '?'}"
    )

    # Fail-closed validation of presence, shapes, dtypes, and uniform bitrate across every expert/projection.
    layer_bits: int | None = None
    for exp_idx, prefix in enumerate(prefixes):
        for proj in ("w1", "w3", "w2"):
            base = f"{prefix}.{proj}"
            has_mul1 = f"{base}.mul1" in loader._sources
            has_mcg = f"{base}.mcg" in loader._sources
            if has_mul1 and has_mcg:
                raise ValueError(
                    f"{base}: EXL3 expert carries both .mul1 and .mcg markers"
                )
            if codebook == "mul1" and has_mcg:
                raise ValueError(
                    f"{base}: EXL3 expert uses .mcg marker but layer codebook is mul1"
                )
            if codebook == "mcg" and has_mul1:
                raise ValueError(
                    f"{base}: EXL3 expert uses .mul1 marker but layer codebook is mcg"
                )
            for suffix in ("trellis", "suh", "svh", codebook):
                key = f"{base}.{suffix}"
                if key not in loader._sources:
                    raise ValueError(f"{layer_label}: missing EXL3 expert tensor {key}")
            t_src = loader._sources[f"{base}.trellis"]
            suh_src = loader._sources[f"{base}.suh"]
            svh_src = loader._sources[f"{base}.svh"]
            m_src = loader._sources[f"{base}.{codebook}"]
            if t_src.dtype != torch.int16 or len(t_src.shape) != 3:
                raise ValueError(
                    f"{base}.trellis: expected 3D int16, got {t_src.dtype} {tuple(t_src.shape)}"
                )
            tile_i16 = int(t_src.shape[2])
            bits = _exl3_tile_bits(
                tile_i16,
                name=f"{base}.trellis",
                allowed=_allowed_expert_bits(codebook),
            )
            if layer_bits is None:
                layer_bits = bits
            elif bits != layer_bits:
                raise ValueError(
                    f"{layer_label}: mixed-bitrate EXL3 routed expert layer is unsupported "
                    f"(expected uniform K{layer_bits}, got K{bits} at expert {exp_idx} {proj})"
                )
            if proj in ("w1", "w3"):
                exp_t_shape = (hidden_tiles, global_inter_tiles, tile_i16)
                exp_suh, exp_svh = (hidden_size,), (intermediate_size,)
            else:
                exp_t_shape = (global_inter_tiles, hidden_tiles, tile_i16)
                exp_suh, exp_svh = (intermediate_size,), (hidden_size,)
            if tuple(t_src.shape) != exp_t_shape:
                raise ValueError(
                    f"{base}.trellis: expected shape {exp_t_shape}, got {tuple(t_src.shape)}"
                )
            if suh_src.dtype != torch.float16 or tuple(suh_src.shape) != exp_suh:
                raise ValueError(
                    f"{base}.suh: expected fp16{exp_suh}, got {suh_src.dtype} {tuple(suh_src.shape)}"
                )
            if svh_src.dtype != torch.float16 or tuple(svh_src.shape) != exp_svh:
                raise ValueError(
                    f"{base}.svh: expected fp16{exp_svh}, got {svh_src.dtype} {tuple(svh_src.shape)}"
                )
            if m_src.dtype not in (torch.int32, torch.uint32, torch.int64):
                raise ValueError(
                    f"{base}.{codebook}: expected integer scalar, got {m_src.dtype}"
                )

    assert layer_bits is not None
    tile_i16 = 16 * layer_bits

    with phase(
        loader.progress, f"Load EXL3 {cb_upper} K{layer_bits} experts ({layer_label})"
    ):
        codes_i16 = torch.empty(
            (slots, num_experts, 3, 2, hidden_tiles, tile_i16),
            dtype=torch.int16,
            device="cpu",
        )
        input_scales = torch.empty(
            (num_experts, 2, hidden_size), dtype=torch.float16, device=loader.device
        )
        intermediate_scales = torch.empty(
            (num_experts, 3, local_inter), dtype=torch.float16, device=loader.device
        )
        output_scales = torch.empty(
            (num_experts, hidden_size), dtype=torch.float16, device=loader.device
        )

        for start_e in range(0, num_experts, _EXPERT_COPY_BATCH):
            count = min(_EXPERT_COPY_BATCH, num_experts - start_e)
            g_buf = torch.empty(
                (count, hidden_tiles, 2 * slots, tile_i16),
                dtype=torch.int16,
                device=loader.device,
            )
            u_buf = torch.empty(
                (count, hidden_tiles, 2 * slots, tile_i16),
                dtype=torch.int16,
                device=loader.device,
            )
            d_buf = torch.empty(
                (count, 2 * slots, hidden_tiles, tile_i16),
                dtype=torch.int16,
                device=loader.device,
            )
            sent_buf = torch.empty((count, 3), dtype=torch.int32, device=loader.device)

            for offset in range(count):
                e = start_e + offset
                prefix = prefixes[e]
                # w1 = gate (matrix 0), w3 = up (matrix 1), w2 = down (matrix 2).
                loader._copy(
                    g_buf[offset],
                    loader._sources[f"{prefix}.w1.trellis"][:, first_tile:last_tile, :],
                    numeric=False,
                )
                loader._copy(
                    u_buf[offset],
                    loader._sources[f"{prefix}.w3.trellis"][:, first_tile:last_tile, :],
                    numeric=False,
                )
                loader._copy(
                    d_buf[offset],
                    loader._sources[f"{prefix}.w2.trellis"][first_tile:last_tile, :, :],
                    numeric=False,
                )
                loader._copy(
                    sent_buf[offset, 0],
                    loader._sources[f"{prefix}.w1.{codebook}"],
                    numeric=False,
                )
                loader._copy(
                    sent_buf[offset, 1],
                    loader._sources[f"{prefix}.w3.{codebook}"],
                    numeric=False,
                )
                loader._copy(
                    sent_buf[offset, 2],
                    loader._sources[f"{prefix}.w2.{codebook}"],
                    numeric=False,
                )
                loader._copy(
                    input_scales[e, 0],
                    loader._sources[f"{prefix}.w1.suh"],
                    numeric=False,
                )
                loader._copy(
                    input_scales[e, 1],
                    loader._sources[f"{prefix}.w3.suh"],
                    numeric=False,
                )
                loader._copy(
                    intermediate_scales[e, 0],
                    loader._sources[f"{prefix}.w1.svh"][first:last],
                    numeric=False,
                )
                loader._copy(
                    intermediate_scales[e, 1],
                    loader._sources[f"{prefix}.w3.svh"][first:last],
                    numeric=False,
                )
                loader._copy(
                    intermediate_scales[e, 2],
                    loader._sources[f"{prefix}.w2.suh"][first:last],
                    numeric=False,
                )
                loader._copy(
                    output_scales[e], loader._sources[f"{prefix}.w2.svh"], numeric=False
                )
            loader._session.flush()

            sent_masked = sent_buf.to(torch.int64) & 0xFFFFFFFF
            if not bool(torch.all(sent_masked == expected_sentinel)):
                bad_pos = torch.nonzero(
                    sent_masked != expected_sentinel, as_tuple=False
                )[0]
                bad_off, bad_proj_idx = int(bad_pos[0].item()), int(bad_pos[1].item())
                bad_proj = ("w1", "w3", "w2")[bad_proj_idx]
                bad_val = int(sent_masked[bad_off, bad_proj_idx].item())
                raise ValueError(
                    f"{prefixes[start_e + bad_off]}.{bad_proj}.{codebook}: expected EXL3 {cb_upper} sentinel "
                    f"{expected_sentinel:#010x}, got {bad_val:#010x}"
                )

            slot_chunk = torch.empty(
                (slots, count, 3, 2, hidden_tiles, tile_i16),
                dtype=torch.int16,
                device=loader.device,
            )
            slot_chunk[:, :, 0].copy_(
                g_buf.reshape(count, hidden_tiles, slots, 2, tile_i16).permute(
                    2, 0, 3, 1, 4
                )
            )
            slot_chunk[:, :, 1].copy_(
                u_buf.reshape(count, hidden_tiles, slots, 2, tile_i16).permute(
                    2, 0, 3, 1, 4
                )
            )
            slot_chunk[:, :, 2].copy_(
                d_buf.reshape(count, slots, 2, hidden_tiles, tile_i16).permute(
                    1, 0, 2, 3, 4
                )
            )
            codes_i16[:, start_e : start_e + count].copy_(slot_chunk.cpu())
            del g_buf, u_buf, d_buf, sent_buf, slot_chunk

        codes = codes_i16.view(torch.uint8).reshape(
            slots, num_experts * 3 * hidden_tiles * 64 * layer_bits
        )
        rate = torch.tensor([(layer_bits << 4) | layer_bits], dtype=torch.uint8)

        trellis_cfg = moe.TrellisConfig.from_dict(
            {
                "version": 2,
                "codebook": codebook,
                "rate": {"granularity": "uniform"},
                "scale": {
                    "input_scales": {"vectors": "per_expert", "gains": "none"},
                    "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                    "output_scales": {"vectors": "per_expert", "gains": "none"},
                },
                "transform": {
                    "projection": {
                        "kind": "scaled_hadamard",
                        "block_size": EXL3_HADAMARD_BLOCK_SIZE,
                    },
                    "expert": {"kind": "none"},
                },
            }
        )
        source = moe.TrellisSource(
            config=trellis_cfg,
            uniform_bits=layer_bits,
            extent=moe.TrellisExtent(
                global_intermediate_size=intermediate_size,
                first_slot=first // EXL3_SLOT_CHANNELS,
                slot_count=slots,
            ),
        )
        plan = moe.plan_weights(
            source=source,
            activation=moe.ActivationSpec(
                mode="a16",
                nonlinearity="silu",
                swiglu_limit=swiglu_limit,
                io_dtype=torch.bfloat16,
                rotation_dtype=torch.float16,
            ),
            geometry=moe.MoEGeometry(
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=local_inter,
            ),
        )
        weights = moe.TrellisWeights(
            codes=codes,
            rate=rate,
            input_scales=moe.ScaleFactors(vectors=input_scales),
            intermediate_scales=moe.ScaleFactors(vectors=intermediate_scales),
            output_scales=moe.ScaleFactors(vectors=output_scales),
        )
        prepared = prepare_experts_weights(
            plan=plan,
            weights=weights,
            device=loader.device,
            allocate=persistent_empty,
        )
        del codes, codes_i16, weights, input_scales, intermediate_scales, output_scales

    rep = getattr(prepared, "representation", None)
    rep_val = None if rep is None else getattr(rep, "value", None)
    trellis = None if rep_val is None else getattr(rep_val, "trellis", None)
    if trellis is None or getattr(trellis, "codebook", None) != codebook:
        raise ValueError(
            f"{layer_label}: EXL3 {cb_upper} preparation did not retain {cb_upper} TrellisWeightState"
        )
    for field in ("gate_suh", "up_suh", "intermediate_rotations", "down_svh"):
        tensor = getattr(trellis, field, None)
        if isinstance(tensor, torch.Tensor):
            record_numeric_tensor(tensor)
    return prepared


def _exl3_tile_bits(tile_words: int, *, name: str, allowed) -> int:
    """Parse an integer-rate trellis tile width, rejecting half-step widths explicitly."""
    if (type(tile_words) is not int or tile_words <= 0
            or tile_words % 8 != 0 or (tile_words // 8) % 2 != 1 and tile_words % 16 != 0):
        raise ValueError(f"{name}: invalid EXL3 trellis width {tile_words}")
    if tile_words % 16 == 0:
        bits = tile_words // 16
    else:
        half_bits = (tile_words // 8) / 2.0
        canonical = int(half_bits) if float(half_bits).is_integer() else half_bits
        raise ValueError(
            f"{name}: half-step EXL3 bitrate K{canonical} (tile width {tile_words} words) "
            f"is unsupported; only integer bitrates {tuple(allowed)} are executable"
        )
    if bits not in allowed:
        raise ValueError(
            f"{name}: unsupported EXL3 bitrate K{bits} (bitrate must be one of {tuple(allowed)})"
        )
    return bits


def _exl3_routed_weight_bytes(layers: int, experts: int, hidden: int, inter: int, bits) -> int:
    half_bits = int(round(float(bits) * 2))
    return 3 * int(layers) * int(experts) * int(hidden) * int(inter) * half_bits // 16


def _inspect_local_exl3_layer_bits(
    metadata: Path,
    num_layers: int,
    draft_layers: int,
    *,
    codebook: str | None = None,
    num_experts: int | None = None,
    draft_experts: int | None = None,
) -> tuple[list[int] | None, list[int] | None]:
    """Read and validate per-layer EXL3 expert trellis headers across every expert/projection.

    When a local checkpoint index and safetensors shards are present, every expected
    backbone/draft expert projection trellis and codebook marker is inspected: index and
    shard presence, dtype, rank, tile width, supported bitrate, marker presence and
    consistency, and layer-wide uniform bitrate must match the routed-expert loader's
    admission checks. The function returns ``(None, None)`` and falls back to the
    ``avg_bits``/``mtp_bits`` metadata estimate only when no local safetensors shards or
    EXL3 expert index entries exist. Malformed indexes, missing expected expert headers,
    missing or inconsistent markers, and unreadable local shards fail closed.
    """
    normalized_codebook = None if codebook is None else str(codebook).strip().lower()
    if (
        normalized_codebook is None or num_experts is None or draft_experts is None
    ) and (metadata / "config.json").is_file():
        try:
            local_config = json.loads((metadata / "config.json").read_text())
        except (OSError, ValueError):
            local_config = None
        if isinstance(local_config, dict):
            text = local_config.get("text_config", {})
            if isinstance(text, dict):
                if num_experts is None and "n_routed_experts" in text:
                    num_experts = int(text["n_routed_experts"])
                if draft_experts is None and "dspark_n_routed_experts" in text:
                    draft_experts = int(text["dspark_n_routed_experts"])
            quant = local_config.get("quantization_config", {})
            if (
                normalized_codebook is None
                and isinstance(quant, dict)
                and isinstance(quant.get("codebook"), str)
            ):
                normalized_codebook = quant["codebook"].strip().lower()
    allowed_bits = _allowed_expert_bits(normalized_codebook)
    index_path = metadata / "model.safetensors.index.json"
    shard_files = [path for path in metadata.glob("*.safetensors") if path.is_file()]
    if not index_path.is_file():
        if shard_files:
            raise ValueError(
                f"{metadata}: local EXL3 safetensors shards are present without "
                "model.safetensors.index.json; cannot inspect local layer headers"
            )
        return None, None
    try:
        index = json.loads(index_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"{index_path}: unreadable EXL3 checkpoint index: {exc}"
        ) from exc
    if not isinstance(index, dict):
        raise ValueError(f"{index_path}: EXL3 checkpoint index must be a JSON object")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"{index_path}: EXL3 checkpoint index has no weight_map object")

    expert_header_pattern = re.compile(
        r"^(?:layers|mtp)\.\d+\.ffn\.experts\.\d+\.(?:w1|w3|w2)\.(?:trellis|suh|svh|mul1|mcg)$"
    )
    has_expert_entries = any(
        expert_header_pattern.match(str(key)) for key in weight_map
    )
    referenced_shards = {
        metadata / shard
        for shard in weight_map.values()
        if isinstance(shard, str) and (metadata / shard).is_file()
    }
    if not shard_files and not referenced_shards:
        if not has_expert_entries:
            return None, None
        raise ValueError(
            f"{metadata}: EXL3 checkpoint index references expert tensors but no "
            "local safetensors shards are present"
        )

    from safetensors import safe_open

    selected_codebook = normalized_codebook

    def _layer_entries(kind: str, layer: int, expected_experts: int | None):
        nonlocal selected_codebook
        prefix = f"{'mtp' if kind == 'mtp' else 'layers'}.{layer}.ffn.experts"
        if expected_experts is not None:
            experts = list(range(expected_experts))
        else:
            pattern = re.compile(
                rf"^{re.escape(prefix)}\.(\d+)\.(?:w1|w3|w2)\.trellis$"
            )
            discovered = sorted({
                int(match.group(1))
                for key in weight_map
                if (match := pattern.match(str(key)))
            })
            if not discovered:
                raise ValueError(
                    f"{kind}.{layer}: missing EXL3 expert trellis headers under {prefix}"
                )
            experts = list(range(discovered[-1] + 1))
            missing_experts = sorted(set(experts) - set(discovered))
            if missing_experts:
                raise ValueError(
                    f"{kind}.{layer}: missing EXL3 expert trellis headers for "
                    f"experts {missing_experts} under {prefix}"
                )
        entries = []
        for expert in experts:
            for proj in ("w1", "w3", "w2"):
                base = f"{prefix}.{expert}.{proj}"
                trellis_key = f"{base}.trellis"
                if trellis_key not in weight_map:
                    raise ValueError(
                        f"{kind}.{layer}: missing EXL3 expert tensor {trellis_key} "
                        f"(expert {expert} {proj})"
                    )
                has_mul1 = f"{base}.mul1" in weight_map
                has_mcg = f"{base}.mcg" in weight_map
                if has_mul1 and has_mcg:
                    raise ValueError(
                        f"{base}: EXL3 expert carries both .mul1 and .mcg markers"
                    )
                if not has_mul1 and not has_mcg:
                    expected_marker = (
                        f".{selected_codebook}"
                        if selected_codebook is not None
                        else ".mul1 or .mcg"
                    )
                    raise ValueError(
                        f"{base}: missing EXL3 codebook marker (expected "
                        f"{expected_marker}); exactly one of .mul1 or .mcg is required"
                    )
                marker = "mcg" if has_mcg else "mul1"
                if selected_codebook is None:
                    selected_codebook = marker
                if selected_codebook == "mul1" and has_mcg and not has_mul1:
                    raise ValueError(
                        f"{base}: EXL3 expert uses .mcg marker but checkpoint codebook is mul1"
                    )
                if selected_codebook == "mcg" and has_mul1 and not has_mcg:
                    raise ValueError(
                        f"{base}: EXL3 expert uses .mul1 marker but checkpoint codebook is mcg"
                    )
                entries.append(
                    (expert, proj, base, f"{base}.trellis", f"{base}.{marker}")
                )
        return entries

    layer_entries: dict[
        tuple[str, int], list[tuple[int, str, str, str, str]]
    ] = {}
    for layer in range(num_layers):
        layer_entries[("layers", layer)] = _layer_entries("layers", layer, num_experts)
    for layer in range(draft_layers):
        layer_entries[("mtp", layer)] = _layer_entries("mtp", layer, draft_experts)

    # Marker-based inference can change the supported bitrate set (MCG requires
    # K3+). Recompute after all markers are validated so inferred MCG cannot
    # admit K2 headers that the routed loader would reject.
    allowed_bits = _allowed_expert_bits(selected_codebook)

    shard_keys: dict[str, list[tuple[str, str]]] = {}
    for (kind, layer), entries in layer_entries.items():
        layer_label = f"{kind}.{layer}"
        for expert, proj, base, key, marker_key in entries:
            for required_key in (key, marker_key):
                shard = weight_map.get(required_key)
                if not isinstance(shard, str):
                    raise ValueError(
                        f"{layer_label}: missing EXL3 expert tensor {required_key} "
                        f"(expert {expert} {proj})"
                    )
                shard_path = metadata / shard
                if not shard_path.is_file():
                    raise ValueError(
                        f"{layer_label}: missing EXL3 expert tensor {required_key} "
                        f"(expert {expert} {proj}; shard {shard} not found)"
                    )
                shard_keys.setdefault(str(shard_path), []).append((base, required_key))

    metadata_by_key: dict[str, tuple[str, tuple[int, ...]]] = {}
    for shard_path, entries in shard_keys.items():
        try:
            opened = safe_open(shard_path, framework="pt", device="cpu")
        except Exception as exc:
            raise ValueError(
                f"{shard_path}: unreadable EXL3 checkpoint shard: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        with opened as fh:
            try:
                present = set(fh.keys())
            except Exception as exc:
                raise ValueError(
                    f"{shard_path}: unreadable EXL3 checkpoint shard: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            for base, key in entries:
                if key not in present:
                    label = f"{base}.trellis" if key.endswith(".trellis") else key
                    raise ValueError(
                        f"{label}: missing EXL3 expert tensor {key} from shard"
                    )
                try:
                    sl = fh.get_slice(key)
                    metadata_by_key[key] = (
                        str(sl.get_dtype()),
                        tuple(int(dim) for dim in sl.get_shape()),
                    )
                except Exception as exc:
                    raise ValueError(
                        f"{key}: unreadable EXL3 tensor header in shard {shard_path}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc

    backbone_bits = [0] * num_layers
    draft_bits: list[int] | None = [0] * draft_layers
    for kind, layer_count in (("layers", num_layers), ("mtp", draft_layers)):
        for layer in range(layer_count):
            layer_label = f"{kind}.{layer}"
            layer_bits: int | None = None
            for expert, proj, base, key, _marker_key in layer_entries[(kind, layer)]:
                dtype_tag, shape = metadata_by_key[key]
                if dtype_tag != "I16" or len(shape) != 3:
                    raise ValueError(
                        f"{base}.trellis: expected 3D int16, got "
                        f"safetensors dtype {dtype_tag!r} {shape}"
                    )
                bits = _exl3_tile_bits(
                    int(shape[2]), name=f"{base}.trellis", allowed=allowed_bits
                )
                if layer_bits is None:
                    layer_bits = bits
                elif bits != layer_bits:
                    raise ValueError(
                        f"{layer_label}: mixed-bitrate EXL3 routed expert layer is "
                        f"unsupported (expected uniform K{layer_bits}, got K{bits} "
                        f"at expert {expert} {proj})"
                    )
            assert layer_bits is not None
            if kind == "mtp":
                assert draft_bits is not None
                draft_bits[layer] = layer_bits
            else:
                backbone_bits[layer] = layer_bits
    return backbone_bits, draft_bits


def _vision_replicated_bytes(vision_cfg: dict | None, hidden: int) -> int:
    """Resident device bytes for replicated ViT, spatial aligner, and image sentinel tensors."""
    if vision_cfg is None:
        return 0
    v_layers = int(vision_cfg["num_hidden_layers"])
    v_hidden = int(vision_cfg["hidden_size"])
    v_inter = int(vision_cfg["intermediate_size"])
    v_patch = int(vision_cfg["patch_size"])
    v_down = int(vision_cfg["downsample_ratio"])
    patch_in = 3 * v_patch * v_patch
    patch_bytes = (v_hidden * patch_in + v_hidden) * 2
    block_bytes = (
        2 * v_hidden
        + (3 * v_hidden * v_hidden + 3 * v_hidden)
        + (v_hidden * v_hidden + v_hidden)
        + (2 * v_inter * v_hidden)
        + (v_hidden * v_inter)
    ) * 2
    norm_bytes = v_hidden * 2
    align_in = v_down * v_down * v_hidden
    align_bytes = ((hidden * align_in + hidden) + (hidden * hidden + hidden)) * 2
    sentinel_bytes = 3 * hidden * 2
    return patch_bytes + v_layers * block_bytes + norm_bytes + align_bytes + sentinel_bytes


def estimate_exl3_checkpoint_bytes(
    metadata: Path, raw_config: dict
) -> Exl3CheckpointBytes:
    """Compute EXL3 resident device bytes directly from checkpoint geometry and shard headers.

    Avoids deriving non-MoE backbone or draft sizes from ``registry.py`` pre-scaled replacement
    totals. Uses ``mxfp8_packed_bytes`` (``34/32``, covering E4M3 values plus both ``scale_rows``
    and ``scale_mma`` UE8M0 layouts) and charges every replicated tensor at full per-rank size.
    When local checkpoint index entries or safetensors shards are present, validates every
    expected backbone/draft expert projection trellis and codebook marker for index/shard
    presence, 3D int16 encoding, supported integer bitrate, marker presence and consistency,
    and layer-uniform bitrate before summing exact per-layer bytes. Missing expected headers,
    missing markers, malformed indexes, and unreadable shards fail closed. Half-step K2.5
    execution remains blocked, and this inspection does not validate ``suh``/``svh`` shapes or
    sentinels. Falls back to ``quantization_config.avg_bits`` and ``mtp_bits`` only for
    metadata-only byte estimation when no local safetensors shards or EXL3 expert index entries
    are present; that fallback is not an execution-admission check.
    """
    text = raw_config["text_config"]
    quant = raw_config["quantization_config"]
    validate_exl3_quantization(quant)

    hidden = int(text["hidden_size"])
    inter = int(text["moe_intermediate_size"])
    vocab = int(text["vocab_size"])
    num_layers = int(text["num_hidden_layers"])
    num_experts = int(text["n_routed_experts"])
    num_heads = int(text["num_attention_heads"])
    head_dim = int(text["head_dim"])
    q_lora = int(text["q_lora_rank"])
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    group_width = num_heads * head_dim // o_groups
    hc_mult = int(text.get("hc_mult", 4))
    hc_rows = hc_mult * 6
    vision_cfg = raw_config.get("vision_config")
    has_vision = vision_cfg is not None
    draft_layers = int(text.get("num_nextn_predict_layers", 3))
    draft_experts = int(text.get("dspark_n_routed_experts", 128))
    draft_targets = len(text.get("dspark_target_layer_ids", (37, 38, 39)))
    markov_rank = int(text.get("dspark_markov_rank", 256))

    # Group-sharded attention projections (partitioned across o_groups via padded_partition).
    per_layer_group_sharded = (
        mxfp8_packed_bytes(num_heads * head_dim, q_lora)
        + mxfp8_packed_bytes(o_groups * o_rank, group_width)
        + mxfp8_packed_bytes(hidden, o_groups * o_rank)
        + num_heads * 4
    )
    # Intermediate-sharded shared expert projections (w1, w3, w2).
    per_layer_shared_inter = (
        2 * mxfp8_packed_bytes(inter, hidden) + mxfp8_packed_bytes(hidden, inter)
    )

    def _per_layer_replicated_non_moe(n_exp: int) -> int:
        bias_count = 2 if has_vision else 1
        return (
            mxfp8_packed_bytes(q_lora + head_dim, hidden)
            + (q_lora + head_dim) * 2
            + n_exp * hidden * 2
            + n_exp * 4 * bias_count
            + 2 * (hc_rows * hc_mult * hidden * 4 + hc_rows * 4 + 3 * 4)
            + 2 * hidden * 2
        )

    engram_layers = text.get("engram_layer_ids", ())
    engram_ngrams = int(text.get("engram_max_ngram_size", 4)) - 1
    engram_in = (
        engram_ngrams
        * int(text.get("engram_n_heads", 8))
        * int(text.get("engram_head_dim", 256))
    )
    engram_out = (hc_mult + 1) * hidden
    engram_sharded_bytes = len(engram_layers) * mxfp8_packed_bytes(engram_out, engram_in)
    engram_replicated_bytes = len(engram_layers) * (hc_mult * hidden * 4)

    kv_source_layers = text.get("kv_source_layer_ids", ())
    compress_ratios = text.get("compress_ratios", ())
    index_heads = int(text.get("index_n_heads", 32))
    index_dim = int(text.get("index_head_dim", 128))
    kv_source_bytes = 0
    for layer_id in kv_source_layers:
        kv_source_bytes += head_dim * hidden * 2 + head_dim * 4
        if layer_id < len(compress_ratios) and compress_ratios[layer_id] == 2:
            kv_source_bytes += head_dim * hidden * 2
        kv_source_bytes += index_dim * head_dim * 2 + index_dim * 2

    index_source_layers = text.get("index_source_layer_ids", ())
    index_source_bytes = len(index_source_layers) * (
        mxfp8_packed_bytes(index_heads * index_dim, q_lora) + index_heads * hidden * 2
    )

    backbone_bits, draft_bits = _inspect_local_exl3_layer_bits(
        metadata,
        num_layers,
        draft_layers,
        codebook=str(quant.get("codebook", "mul1")).strip().lower(),
        num_experts=num_experts,
        draft_experts=draft_experts,
    )
    if backbone_bits is not None:
        routed_w_bytes = sum(
            _exl3_routed_weight_bytes(1, num_experts, hidden, inter, b)
            for b in backbone_bits
        )
    else:
        avg_bits = float(quant.get("avg_bits", 3.0))
        routed_w_bytes = int(
            round(num_layers * 3 * num_experts * hidden * inter * avg_bits / 8.0)
        )

    # intermediate_rotations: [E, 3*I] fp16 (sharded across TP ranks).
    routed_inter_bytes = num_layers * num_experts * 3 * inter * 2
    # gate_suh, up_suh, down_svh: 3 * [E, H] fp16 plus per-expert global scale and unit tensors.
    routed_replicated_bytes = num_layers * (
        num_experts * 3 * hidden * 2 + num_experts * 4 + 8
    )
    backbone_routed_sharded = routed_w_bytes + routed_inter_bytes

    backbone_sharded_group_bytes = num_layers * per_layer_group_sharded
    backbone_sharded_head_bytes = vocab * hidden * 2
    backbone_sharded_inter_bytes = (
        num_layers * per_layer_shared_inter + backbone_routed_sharded
    )
    backbone_replicated_bytes = (
        vocab * hidden * 2
        + hidden * 2
        + num_layers * _per_layer_replicated_non_moe(num_experts)
        + routed_replicated_bytes
        + engram_replicated_bytes
        + kv_source_bytes
        + index_source_bytes
    )
    vision_replicated_bytes = _vision_replicated_bytes(vision_cfg, hidden)

    if draft_bits is not None:
        draft_w_bytes = sum(
            _exl3_routed_weight_bytes(1, draft_experts, hidden, inter, b)
            for b in draft_bits
        )
    else:
        mtp_bits = float(quant.get("mtp_bits", 4.0))
        draft_w_bytes = int(
            round(draft_layers * 3 * draft_experts * hidden * inter * mtp_bits / 8.0)
        )
    draft_inter_bytes = draft_layers * draft_experts * 3 * inter * 2
    draft_routed_replicated_bytes = draft_layers * (
        draft_experts * 3 * hidden * 2 + draft_experts * 4 + 8
    )
    draft_sharded_group_bytes = draft_layers * per_layer_group_sharded
    draft_sharded_inter_bytes = (
        draft_layers * per_layer_shared_inter + draft_w_bytes + draft_inter_bytes
    )
    draft_main_proj_bytes = mxfp8_packed_bytes(hidden, draft_targets * hidden)
    draft_markov_head_bytes = vocab * markov_rank * 2
    draft_replicated_bytes = (
        draft_layers * _per_layer_replicated_non_moe(draft_experts)
        + draft_routed_replicated_bytes
        + mxfp8_packed_bytes(draft_layers * head_dim, hidden)
        + 2 * hidden * 2
        + vocab * markov_rank * 2
    )
    draft_confidence_head_bytes = (hidden + markov_rank) * 2
    return Exl3CheckpointBytes(
        backbone_sharded_group_bytes=backbone_sharded_group_bytes,
        backbone_sharded_head_bytes=backbone_sharded_head_bytes,
        backbone_sharded_inter_bytes=backbone_sharded_inter_bytes,
        backbone_sharded_engram_bytes=engram_sharded_bytes,
        backbone_replicated_bytes=backbone_replicated_bytes,
        backbone_routed_sharded_bytes=backbone_routed_sharded,
        backbone_routed_replicated_bytes=routed_replicated_bytes,
        draft_sharded_group_bytes=draft_sharded_group_bytes,
        draft_sharded_inter_bytes=draft_sharded_inter_bytes,
        draft_main_proj_bytes=draft_main_proj_bytes,
        draft_markov_head_bytes=draft_markov_head_bytes,
        draft_replicated_bytes=draft_replicated_bytes,
        draft_routed_replicated_bytes=draft_routed_replicated_bytes,
        vision_replicated_bytes=vision_replicated_bytes,
        draft_confidence_head_bytes=draft_confidence_head_bytes,
        num_layers=num_layers,
        draft_layers=draft_layers,
        hidden_size=hidden,
        vocab_size=vocab,
        o_groups=o_groups,
        o_lora_rank=o_rank,
        group_width=group_width,
    )
