# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flare-PHOTON: Adaptive multi-resolution hierarchical KV & prefill primitives.

Implements three composable, hardware-first pillars validated against our
Qwen4-35B-A3B dual-4090D Flare fork and generalizable across full-attention,
global/SWA, and MLA recipes:

1. **Contract & Variant Binding (`PHOTON_PARAMETER` / `PhotonMode`):**
   Submission-row scalar ``photon_mode`` in ``{0.0 (off), 1.0 (index),
   2.0 (hybrid_kv), 3.0 (full)}`` with guaranteed ``0``-ULP stock bypass at
   ``0.0`` and strict ``D-03`` prefix-cache isolation across variants.
2. **PHOTON-HybridDiag (`HybridLayerPartition`, `HybridDiagonalKVCompressor`,
   `HybridPhotonKVCache`, `PhotonSidecar`):**
   Keeps entry/exit and final-pass anchor layers 100% uncompressed 1:1 while
   applying closed-loop, head-isolated block-diagonal ``B:1`` compression to
   aged far-context KV on intermediate looped/interior layers — with automatic
   per-head L2-norm restoration (eliminating the ``0.38x`` compressed key-norm
   collapse bug zero-shot), pre-RoPE / anchor-aligned block pooling, TP2 head
   sharding, and ``+log(B)`` attention multiplicity correction directly on
   QSA's sparse 4-token groups.
3. **PHOTON-Prefill (`GuardedSaliencePrefillCompactor`):**
   Chunked-prefill-aware (`chunk_start_pos`, `total_prompt_tokens`) compactor
   scoped strictly to **stateless token-wise sublayers in intermediate looped
   passes ``p0, p1`` (`256`-expert MoE + MLP HyperConnections)** so GDN
   ``conv1d``/delta-rule states, 3D MRoPE, and 64-token Helios QSA KV pages
   remain 100% exact. Guarantees exact ``0``-ULP bypass for prompts
   ``<= min_compress_len`` (default 16K), hard-protects Prefix Guard, Tail Guard,
   **100% of Vision tokens** (Vision ALWAYS ON), and top-salience causal-window
   novelty tokens (Hopfield dynamic boundary scoring with stable tie-breaking).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import math
from pathlib import Path
import re
from types import MappingProxyType

from safetensors.torch import load as load_safetensors
import torch
import torch.nn.functional as F

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.rebuild_manifest import weight_container
from hyperflare_recipes.components.steering import TEXT_FORWARD_GRAPH_KINDS

PHOTON_PARAMETER = "photon_mode"
PHOTON_BUFFER = "photon_modes"
VALID_PHOTON_MODES: tuple[str, ...] = ("off", "index", "hybrid-kv", "full")
VALID_KV_RATIOS: tuple[int, ...] = (2, 4, 8)
VALID_PREFILL_CHUNK_SIZES: tuple[int, ...] = (2, 4)

_SIDECAR_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(w_k|w_v|k_gamma|coarse_bias)$")
_MIN_SIDECAR_HEAD_NORM = 1e-6


class PhotonMode(IntEnum):
    """Numeric runtime encoding for ``core_parameters.photon_mode``."""

    OFF = 0
    INDEX = 1
    HYBRID_KV = 2
    FULL = 3

    @classmethod
    def from_name(cls, name: str) -> PhotonMode:
        normalized = str(name).strip().lower().replace("_", "-")
        mapping = {
            "off": cls.OFF,
            "index": cls.INDEX,
            "hybrid-kv": cls.HYBRID_KV,
            "full": cls.FULL,
        }
        if normalized not in mapping:
            raise ValueError(f"unsupported photon_mode {name!r}; expected one of {VALID_PHOTON_MODES}")
        return mapping[normalized]

    def to_name(self) -> str:
        return VALID_PHOTON_MODES[int(self)]


def bind_photon_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    enabled: bool,
    max_mode: PhotonMode = PhotonMode.FULL,
) -> tuple[dict, ...]:
    """Attach submission-row ``photon_mode`` core-parameter bindings to text-forward graphs."""
    if not enabled:
        return ()
    photon_binding = c.binding(
        PHOTON_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=PHOTON_PARAMETER,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[PHOTON_BUFFER] = photon_binding
    return (
        c.core_parameter(
            PHOTON_PARAMETER,
            float(PhotonMode.OFF),
            minimum=float(PhotonMode.OFF),
            maximum=float(max_mode),
        ),
    )


def gather_token_photon_mode(
    photon_modes: torch.Tensor,
    request_rows: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather one FP32 photon_mode per packed token row (0.0 on padded/inactive rows)."""
    if photon_modes.ndim != 1 or photon_modes.dtype != torch.float32:
        raise ValueError("photon_modes must be a 1D FP32 submission-row tensor")
    if request_rows.ndim != 1:
        raise ValueError("request_rows must be a 1D token-row tensor")
    in_bounds = (request_rows >= 0) & (request_rows < photon_modes.numel())
    active = in_bounds if valid_mask is None else (in_bounds & valid_mask)
    safe_rows = request_rows.long().clamp(0, max(0, photon_modes.numel() - 1))
    return torch.where(active, photon_modes[safe_rows], 0.0)


# ---------------------------------------------------------------------------
# Pillar 2A: Hybrid Anchor vs. Compressed-Far Layer Partitioning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridLayerPartition:
    """Partition of global/QSA virtual layers into exact 1:1 anchors vs ``B:1`` far-compressed layers."""

    exact_anchor_layers: tuple[int, ...]
    compressed_far_layers: tuple[int, ...]
    block_size: int = 4

    def __post_init__(self) -> None:
        if self.block_size not in VALID_KV_RATIOS:
            raise ValueError(f"block_size must be one of {VALID_KV_RATIOS}; got {self.block_size}")
        overlap = set(self.exact_anchor_layers).intersection(self.compressed_far_layers)
        if overlap:
            raise ValueError(f"layer partition overlap between exact and compressed sets: {sorted(overlap)}")

    @property
    def total_layers(self) -> int:
        return len(self.exact_anchor_layers) + len(self.compressed_far_layers)

    @property
    def effective_layer_equivalent(self) -> float:
        """Asymptotic far-context main-KV cost expressed in equivalent 1:1 layers."""
        return len(self.exact_anchor_layers) + (len(self.compressed_far_layers) / float(self.block_size))

    @property
    def kv_capacity_multiplier(self) -> float:
        if self.effective_layer_equivalent <= 0.0:
            return 1.0
        return self.total_layers / self.effective_layer_equivalent

    def is_compressed(self, virtual_layer_id: int) -> bool:
        return int(virtual_layer_id) in self.compressed_far_layers


def partition_qwen4_qsa_layers(
    qsa_layers: Sequence[int],
    *,
    loop_passes: int,
    core_start: int = 12,
    core_end: int = 28,
    block_size: int = 4,
    preserve_t1_p0_exact: bool = False,
) -> HybridLayerPartition:
    """Partition Qwen4-35B-A3B virtual QSA layers into exact anchors and ``B:1`` far-compressed passes.

    Virtual IDs follow ``loop_sidecar.virtual_layer_id``:
      - pass 0: ``lid`` (prelude, pass-0 core, exit tail)
      - pass ``p >= 1``: ``100 * p + lid`` for ``core_start <= lid < core_end``

    Anchor invariants:
      - Prelude (``lid < core_start``) and exit tail (``lid >= core_end``) are ALWAYS exact 1:1.
      - Final looped pass (``p == loop_passes - 1``, carrying final-pass WARMIND steering) is ALWAYS exact 1:1.
      - When ``preserve_t1_p0_exact=True`` (single static pool shared with stock ``T=1``), pass-0 core
        layers also remain exact 1:1 so stock ``T=1`` is 0-ULP untouched; only strictly intermediate passes
        ``1 <= p <= loop_passes - 2`` (``p1`` on ``T=3``) are compressed.
      - When ``preserve_t1_p0_exact=False`` (dedicated ``T>=2`` pool or Elastic VMM ``far_page_tables``),
        ALL intermediate passes ``0 <= p <= loop_passes - 2`` (``p0, p1`` on ``T=3`` = 8/18 QSA visits)
        compress ``main_k + main_v`` ``4:1`` -> ``1.38x`` total QSA page multiplier (accounting for QSA's
        already-4:1 ``compressed_k_cache`` + 780 B L2 BVH summary; ``1.50x`` on ``main_k + main_v`` alone).
    """
    if type(loop_passes) is not int or not 1 <= loop_passes <= 8:
        raise ValueError("loop_passes must be an integer in [1, 8]")
    base_layers = tuple(sorted(int(x) for x in qsa_layers))
    core_layers = tuple(lid for lid in base_layers if core_start <= lid < core_end)
    non_core_layers = tuple(lid for lid in base_layers if not (core_start <= lid < core_end))

    if loop_passes == 1:
        return HybridLayerPartition(
            exact_anchor_layers=base_layers,
            compressed_far_layers=(),
            block_size=block_size,
        )

    exact: list[int] = list(non_core_layers)
    compressed: list[int] = []
    final_pass = loop_passes - 1
    for p_idx in range(loop_passes):
        for lid in core_layers:
            vid = lid if p_idx == 0 else (100 * p_idx + lid)
            if p_idx == final_pass or (preserve_t1_p0_exact and p_idx == 0):
                exact.append(vid)
            else:
                compressed.append(vid)

    return HybridLayerPartition(
        exact_anchor_layers=tuple(exact),
        compressed_far_layers=tuple(compressed),
        block_size=block_size,
    )


def partition_global_layers(
    global_layers: Sequence[int],
    keep_exact_layers: Sequence[int],
    *,
    block_size: int = 4,
) -> HybridLayerPartition:
    """Generic anchor/compressed partition for full-attention or global/SWA Flare recipes."""
    keep_set = {int(x) for x in keep_exact_layers}
    all_layers = tuple(int(x) for x in global_layers)
    unknown = keep_set.difference(all_layers)
    if unknown:
        raise ValueError(f"keep_exact_layers contains layers not in global_layers: {sorted(unknown)}")
    exact = tuple(lid for lid in all_layers if lid in keep_set)
    compressed = tuple(lid for lid in all_layers if lid not in keep_set)
    return HybridLayerPartition(
        exact_anchor_layers=exact,
        compressed_far_layers=compressed,
        block_size=block_size,
    )


# ---------------------------------------------------------------------------
# Pillar 2B: Head-Isolated Block-Diagonal Norm-Calibrated KV Compressor
# ---------------------------------------------------------------------------


@weight_container(("w_k", "w_v", "k_gamma", "coarse_bias"))
@dataclass(frozen=True)
class LayerDiagonalPhotonWeights:
    """Strictly FP32 head-isolated block-diagonal ``B``-tap compressor parameters for one layer.

    Shapes:
      - ``w_k``, ``w_v``: ``[kv_heads, block_size, head_dim]`` FP32
      - ``k_gamma``: ``[kv_heads]`` FP32 (>= 0, 1.0 = exact pre-compression L2 norm restoration)
      - ``coarse_bias``: ``[kv_heads]`` FP32 (additive logit offset on top of ``+log(B)``)
    """

    w_k: torch.Tensor
    w_v: torch.Tensor
    k_gamma: torch.Tensor
    coarse_bias: torch.Tensor

    @property
    def nbytes(self) -> int:
        return (
            self.w_k.numel() * self.w_k.element_size()
            + self.w_v.numel() * self.w_v.element_size()
            + self.k_gamma.numel() * self.k_gamma.element_size()
            + self.coarse_bias.numel() * self.coarse_bias.element_size()
        )

    def shard(self, rank: int, world_size: int) -> LayerDiagonalPhotonWeights:
        """Slice KV-head dimension cleanly for TP execution (e.g. Qwen4 TP2: 2 -> 1 KV head/rank)."""
        if world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError(f"invalid TP rank={rank} for world_size={world_size}")
        kv_heads = int(self.w_k.shape[0])
        if kv_heads % world_size != 0:
            raise ValueError(f"kv_heads={kv_heads} is not divisible by world_size={world_size}")
        per_rank = kv_heads // world_size
        lo = rank * per_rank
        hi = lo + per_rank
        return LayerDiagonalPhotonWeights(
            w_k=self.w_k[lo:hi].contiguous(),
            w_v=self.w_v[lo:hi].contiguous(),
            k_gamma=self.k_gamma[lo:hi].contiguous(),
            coarse_bias=self.coarse_bias[lo:hi].contiguous(),
        )

    @classmethod
    def zero_shot(
        cls,
        kv_heads: int,
        block_size: int,
        head_dim: int,
        *,
        device: torch.device | str = "cpu",
    ) -> LayerDiagonalPhotonWeights:
        """Create zero-shot calibrated uniform diagonal weights (fixes 0.38x key-norm collapse)."""
        if kv_heads <= 0 or block_size not in VALID_KV_RATIOS or head_dim <= 0:
            raise ValueError("invalid kv_heads, block_size, or head_dim")
        w = torch.full((kv_heads, block_size, head_dim), 1.0 / float(block_size), dtype=torch.float32, device=device)
        return cls(
            w_k=w.clone(),
            w_v=w.clone(),
            k_gamma=torch.ones((kv_heads,), dtype=torch.float32, device=device),
            coarse_bias=torch.zeros((kv_heads,), dtype=torch.float32, device=device),
        )


@weight_container(("layers",))
@dataclass(frozen=True)
class PhotonSidecar:
    """Validated optional FP32/BF16 safetensors sidecar for trained Hybrid Diagonal PHOTON weights."""

    layers: Mapping[int, LayerDiagonalPhotonWeights]
    sha256: bytes
    block_size: int
    kv_heads: int
    head_dim: int

    @property
    def total_weight_bytes(self) -> int:
        return sum(layer.nbytes for layer in self.layers.values())

    def shard(self, rank: int, world_size: int) -> PhotonSidecar:
        """Return a TP-sharded ``PhotonSidecar`` matching per-rank KV heads (e.g., TP2 ``kv_heads=1``)."""
        if world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError(f"invalid TP rank={rank} for world_size={world_size}")
        if self.kv_heads % world_size != 0:
            raise ValueError(f"PhotonSidecar kv_heads={self.kv_heads} is not divisible by world_size={world_size}")
        sharded = {lid: weights.shard(rank, world_size) for lid, weights in self.layers.items()}
        return PhotonSidecar(
            layers=MappingProxyType(sharded),
            sha256=self.sha256,
            block_size=self.block_size,
            kv_heads=self.kv_heads // world_size,
            head_dim=self.head_dim,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device | str = "cpu",
        *,
        expected_kv_heads: int | None = None,
        expected_head_dim: int | None = None,
        expected_block_size: int | None = None,
    ) -> PhotonSidecar:
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"PHOTON sidecar is not a file: {path}")
        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).digest()
        tensors = load_safetensors(raw_bytes)
        layer_ids: set[int] = set()
        for key in tensors:
            m = _SIDECAR_KEY_RE.match(key)
            if m is None:
                raise ValueError(f"unexpected PHOTON sidecar tensor key: {key!r}")
            layer_ids.add(int(m.group(1)))
        if not layer_ids:
            raise ValueError("PHOTON sidecar contains no layer entries")

        required = {
            f"layers.{lid}.{field}"
            for lid in layer_ids
            for field in ("w_k", "w_v", "k_gamma", "coarse_bias")
        }
        if set(tensors) != required:
            missing = sorted(required - set(tensors))
            raise ValueError(f"PHOTON sidecar is missing required tensors: {missing}")

        inferred_shape: tuple[int, int, int] | None = None
        parsed: dict[int, LayerDiagonalPhotonWeights] = {}
        dev = torch.device(device)
        for lid in sorted(layer_ids):
            w_k = tensors[f"layers.{lid}.w_k"]
            w_v = tensors[f"layers.{lid}.w_v"]
            k_gamma = tensors[f"layers.{lid}.k_gamma"]
            coarse_bias = tensors[f"layers.{lid}.coarse_bias"]
            for name, t in (("w_k", w_k), ("w_v", w_v), ("k_gamma", k_gamma), ("coarse_bias", coarse_bias)):
                if t.dtype not in (torch.float32, torch.bfloat16):
                    raise ValueError(f"layers.{lid}.{name} must be FP32 or BF16; got {t.dtype}")
            if w_k.ndim != 3 or tuple(w_k.shape) != tuple(w_v.shape):
                raise ValueError(f"layers.{lid}.w_k and w_v must have identical 3D shape [H_kv, B, D]")
            h_kv, b_sz, d_h = (int(w_k.shape[0]), int(w_k.shape[1]), int(w_k.shape[2]))
            if b_sz not in VALID_KV_RATIOS:
                raise ValueError(f"layers.{lid} unsupported block_size={b_sz}; expected {VALID_KV_RATIOS}")
            if tuple(k_gamma.shape) != (h_kv,) or tuple(coarse_bias.shape) != (h_kv,):
                raise ValueError(f"layers.{lid} k_gamma/coarse_bias must have shape [{h_kv}]")
            if inferred_shape is None:
                inferred_shape = (h_kv, b_sz, d_h)
            elif inferred_shape != (h_kv, b_sz, d_h):
                raise ValueError(f"layers.{lid} shape {(h_kv, b_sz, d_h)} != {inferred_shape}")
            if expected_kv_heads is not None and h_kv != expected_kv_heads:
                raise ValueError(f"PHOTON sidecar kv_heads={h_kv} != expected {expected_kv_heads}")
            if expected_head_dim is not None and d_h != expected_head_dim:
                raise ValueError(f"PHOTON sidecar head_dim={d_h} != expected {expected_head_dim}")
            if expected_block_size is not None and b_sz != expected_block_size:
                raise ValueError(f"PHOTON sidecar block_size={b_sz} != expected {expected_block_size}")

            wk_f = w_k.float().to(device=dev).contiguous()
            wv_f = w_v.float().to(device=dev).contiguous()
            kg_f = k_gamma.float().to(device=dev).contiguous()
            cb_f = coarse_bias.float().to(device=dev).contiguous()
            for name, t in (("w_k", wk_f), ("w_v", wv_f), ("k_gamma", kg_f), ("coarse_bias", cb_f)):
                if not bool(torch.isfinite(t).all()):
                    raise ValueError(f"layers.{lid}.{name} contains non-finite values")
            if bool((kg_f < 0.0).any()):
                raise ValueError(f"layers.{lid}.k_gamma must be non-negative")
            # F-05: Fail closed if any per-head temporal filter is identically/near-zero.
            wk_head_norms = torch.linalg.vector_norm(wk_f.reshape(h_kv, -1), dim=-1)
            wv_head_norms = torch.linalg.vector_norm(wv_f.reshape(h_kv, -1), dim=-1)
            if bool((wk_head_norms <= _MIN_SIDECAR_HEAD_NORM).any()):
                raise ValueError(f"layers.{lid}.w_k contains a near-zero head slice")
            if bool((wv_head_norms <= _MIN_SIDECAR_HEAD_NORM).any()):
                raise ValueError(f"layers.{lid}.w_v contains a near-zero head slice")
            parsed[lid] = LayerDiagonalPhotonWeights(wk_f, wv_f, kg_f, cb_f)

        assert inferred_shape is not None
        return cls(
            layers=MappingProxyType(parsed),
            sha256=digest,
            kv_heads=inferred_shape[0],
            block_size=inferred_shape[1],
            head_dim=inferred_shape[2],
        )


def align_block_rope_to_anchor(
    keys_block: torch.Tensor,
    *,
    rope_dim: int = 64,
    theta: float = 10_000_000.0,
) -> torch.Tensor:
    """Inverse-rotate post-RoPE partial-rotary lanes of offsets ``1..B-1`` onto anchor offset ``0``.

    Qwen4 QSA uses partial RoPE (``rope_dim=64`` of ``head_dim=256``, ``theta_0 = 1.0 rad/tok``).
    Averaging post-RoPE keys across a 4-token block ``[4g..4g+3]`` without alignment suffers
    ``3 rad`` (``172 deg``) high-frequency phase cancellation (``|mean(e^{ij})| ~= 0.474``).
    Preferred runtime path: pool **pre-RoPE** keys and rotate once at anchor ``4g`` (matching
    Qwen4 QSA ``reference.py:118-121``). When only post-RoPE keys are available (e.g., aging
    out of the exact Near Ring), call this helper before ``compress_kv_blocks_diagonal`` so
    all ``B`` tokens share anchor ``4g``'s rotary frame cleanly.
    """
    if keys_block.ndim != 4:
        raise ValueError("keys_block must have shape [num_blocks, B, H_kv, D]")
    _, block_size, _, head_dim = keys_block.shape
    if rope_dim < 0 or rope_dim > head_dim or (rope_dim % 2) != 0:
        raise ValueError(f"rope_dim must be even and in [0, {head_dim}]; got {rope_dim}")
    if rope_dim == 0 or block_size <= 1:
        return keys_block

    out = keys_block.float().clone()
    half = rope_dim // 2
    device = keys_block.device
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / float(rope_dim)))
    offsets = torch.arange(block_size, dtype=torch.float32, device=device)  # [B]
    # Negative angle rotates position (anchor + j) back to anchor's exact rotary phase!
    angles = -offsets.unsqueeze(1) * inv_freq.unsqueeze(0)  # [B, half]
    cos_a = torch.cos(angles).view(1, block_size, 1, half)
    sin_a = torch.sin(angles).view(1, block_size, 1, half)

    x1 = out[..., :half].clone()
    x2 = out[..., half:rope_dim].clone()
    out[..., :half] = x1 * cos_a - x2 * sin_a
    out[..., half:rope_dim] = x2 * cos_a + x1 * sin_a
    return out.to(keys_block.dtype)


def compress_kv_blocks_diagonal(
    keys: torch.Tensor,
    values: torch.Tensor,
    weights: LayerDiagonalPhotonWeights,
    *,
    norm_eps: float = 1e-6,
    max_norm_gain: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress ``[num_blocks, B, H_kv, D]`` KV blocks into ``[num_blocks, H_kv, D]``.

    Key invariants (proven from ``Azcar15/Arcan`` ablations + F-05):
      1. Strictly head-isolated diagonal temporal weights (zero cross-head smearing).
      2. Callers on partial-RoPE models (Qwen4 ``rope_dim=64``) pass pre-RoPE keys
         (rotating once at block anchor ``4g``) or anchor-aligned keys via
         ``align_block_rope_to_anchor``.
      3. FP32 accumulation + continuous per-block, per-head L2-norm restoration on keys:
         ``k_hat = k_tilde * clamp(mean_j ||k_j|| / max(||k_tilde||, eps), max=max_norm_gain) * k_gamma``
         gated strictly on ``raw_norms > norm_eps`` (preserving all-zero blocks with zero
         discontinuity near ``comp_norms == norm_eps``).
    """
    if keys.ndim != 4 or values.ndim != 4 or keys.shape != values.shape:
        raise ValueError("keys and values must have identical shape [num_blocks, B, H_kv, D]")
    num_blocks, block_size, kv_heads, head_dim = keys.shape
    if tuple(weights.w_k.shape) != (kv_heads, block_size, head_dim):
        raise ValueError(
            f"weights shape {tuple(weights.w_k.shape)} does not match KV shape {(kv_heads, block_size, head_dim)}"
        )
    if num_blocks == 0:
        return (
            keys.new_empty((0, kv_heads, head_dim)),
            values.new_empty((0, kv_heads, head_dim)),
        )

    out_dtype = keys.dtype
    k_f = keys.float()  # [N, B, H, D]
    v_f = values.float()
    w_k = weights.w_k.transpose(0, 1).unsqueeze(0)  # [1, B, H, D]
    w_v = weights.w_v.transpose(0, 1).unsqueeze(0)

    k_tilde = (k_f * w_k).sum(dim=1)  # [N, H, D]
    v_hat = (v_f * w_v).sum(dim=1)  # [N, H, D]

    # Automatic per-block, per-head L2-norm restoration (continuous at comp_norms == norm_eps).
    raw_norms = torch.linalg.vector_norm(k_f, dim=-1).mean(dim=1)  # [N, H]
    comp_norms = torch.linalg.vector_norm(k_tilde, dim=-1)  # [N, H]
    gain = (raw_norms / comp_norms.clamp_min(norm_eps)).clamp_max(max_norm_gain)
    # Gate strictly on raw_norms > norm_eps so all-zero blocks stay zero while non-zero blocks
    # never experience a discontinuous cliff from max_norm_gain down to 1.0!
    gain = torch.where(raw_norms > norm_eps, gain, torch.ones_like(gain))
    k_hat = k_tilde * (gain * weights.k_gamma.unsqueeze(0)).unsqueeze(-1)
    return k_hat.to(out_dtype), v_hat.to(out_dtype)


class HybridPhotonKVCache:
    """CPU reference oracle for closed-loop three-region KV (Exact Sink + B:1 Far Bank + Exact Near Ring).

    Maintains strict closed-loop token fidelity: tokens enter the Exact Prefix Sink
    (first ``sink_tokens``) and Exact Near Ring (most recent ``near_window`` tokens).
    Only **committed** tokens aging out of the Near Ring are folded in contiguous
    blocks of ``block_size`` into the ``B:1`` Far Bank via ``compress_kv_blocks_diagonal``
    (optionally inverse-rotating partial RoPE lanes to anchor ``4g`` first).
    Wave 2 GPU serving operates directly over in-place paged FP8 KV planes without
    Python lists or ``repeat_interleave``.
    """

    def __init__(
        self,
        *,
        kv_heads: int,
        head_dim: int,
        block_size: int = 4,
        sink_tokens: int = 256,
        near_window: int = 1024,
        rope_dim: int = 0,
        rope_theta: float = 10_000_000.0,
        weights: LayerDiagonalPhotonWeights | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if block_size not in VALID_KV_RATIOS:
            raise ValueError(f"block_size must be one of {VALID_KV_RATIOS}")
        if sink_tokens < 0 or near_window < block_size:
            raise ValueError("sink_tokens must be >= 0 and near_window >= block_size")
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        self.sink_tokens = int(sink_tokens)
        self.near_window = int(near_window)
        self.rope_dim = int(rope_dim)
        self.rope_theta = float(rope_theta)
        self.device = torch.device(device)
        self.dtype = dtype
        self.weights = (
            LayerDiagonalPhotonWeights.zero_shot(kv_heads, block_size, head_dim, device=self.device)
            if weights is None
            else weights
        )

        self._sink_k: list[torch.Tensor] = []
        self._sink_v: list[torch.Tensor] = []
        self._near_k: list[torch.Tensor] = []
        self._near_v: list[torch.Tensor] = []
        self._far_k: list[torch.Tensor] = []
        self._far_v: list[torch.Tensor] = []
        # Exact logical token span [start, end) covered by each far block.
        self.far_block_spans: list[tuple[int, int]] = []
        self.total_tokens: int = 0

    @property
    def num_sink_tokens(self) -> int:
        return len(self._sink_k)

    @property
    def num_near_tokens(self) -> int:
        return len(self._near_k)

    @property
    def num_far_blocks(self) -> int:
        return len(self._far_k)

    @property
    def stored_kv_slots(self) -> int:
        return self.num_sink_tokens + self.num_far_blocks + self.num_near_tokens

    @property
    def compression_ratio_achieved(self) -> float:
        if self.stored_kv_slots == 0:
            return 1.0
        return self.total_tokens / float(self.stored_kv_slots)

    def append_committed(self, k: torch.Tensor, v: torch.Tensor) -> int:
        """Append committed ``[T, H_kv, D]`` KV pairs and fold aged blocks closed-loop."""
        if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
            raise ValueError("k and v must have identical shape [T, H_kv, D]")
        if int(k.shape[1]) != self.kv_heads or int(k.shape[2]) != self.head_dim:
            raise ValueError("KV head geometry mismatch")
        k_dev = k.to(device=self.device, dtype=self.dtype)
        v_dev = v.to(device=self.device, dtype=self.dtype)

        newly_compressed_blocks = 0
        for t in range(int(k_dev.shape[0])):
            if len(self._sink_k) < self.sink_tokens:
                self._sink_k.append(k_dev[t])
                self._sink_v.append(v_dev[t])
            else:
                self._near_k.append(k_dev[t])
                self._near_v.append(v_dev[t])
            self.total_tokens += 1

        excess = len(self._near_k) - self.near_window
        num_blocks = excess // self.block_size if excess >= self.block_size else 0
        if num_blocks > 0:
            consume = num_blocks * self.block_size
            k_blk = torch.stack(self._near_k[:consume], dim=0).view(
                num_blocks, self.block_size, self.kv_heads, self.head_dim
            )
            v_blk = torch.stack(self._near_v[:consume], dim=0).view(
                num_blocks, self.block_size, self.kv_heads, self.head_dim
            )
            if self.rope_dim > 0:
                k_blk = align_block_rope_to_anchor(k_blk, rope_dim=self.rope_dim, theta=self.rope_theta)
            k_comp, v_comp = compress_kv_blocks_diagonal(k_blk, v_blk, self.weights)
            base_pos = self.sink_tokens + len(self._far_k) * self.block_size
            for b in range(num_blocks):
                self._far_k.append(k_comp[b])
                self._far_v.append(v_comp[b])
                self.far_block_spans.append((base_pos + b * self.block_size, base_pos + (b + 1) * self.block_size))
            del self._near_k[:consume]
            del self._near_v[:consume]
            newly_compressed_blocks = num_blocks

        return newly_compressed_blocks

    def attend(self, query: torch.Tensor, *, softmax_scale: float | None = None) -> torch.Tensor:
        """Dense GQA oracle over ``[Exact Sink | B:1 Far (+log B bias) | Exact Near]``."""
        squeeze = query.ndim == 2
        q = query.unsqueeze(0) if squeeze else query
        if q.ndim != 3 or int(q.shape[2]) != self.head_dim:
            raise ValueError("query must have shape [R, Q_heads, D] or [Q_heads, D]")
        _, q_heads, head_dim = q.shape
        if q_heads % self.kv_heads != 0:
            raise ValueError("q_heads must be divisible by kv_heads")
        if self.stored_kv_slots == 0:
            out = torch.zeros_like(q)
            return out.squeeze(0) if squeeze else out

        scale = (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        bias_parts: list[torch.Tensor] = []

        if self._sink_k:
            k_parts.append(torch.stack(self._sink_k, dim=0))
            v_parts.append(torch.stack(self._sink_v, dim=0))
            bias_parts.append(torch.zeros((len(self._sink_k), self.kv_heads), dtype=torch.float32, device=self.device))

        if self._far_k:
            k_parts.append(torch.stack(self._far_k, dim=0))
            v_parts.append(torch.stack(self._far_v, dim=0))
            far_b = (math.log(float(self.block_size)) + self.weights.coarse_bias).unsqueeze(0).expand(len(self._far_k), -1)
            bias_parts.append(far_b)

        if self._near_k:
            k_parts.append(torch.stack(self._near_k, dim=0))
            v_parts.append(torch.stack(self._near_v, dim=0))
            bias_parts.append(torch.zeros((len(self._near_k), self.kv_heads), dtype=torch.float32, device=self.device))

        k_all = torch.cat(k_parts, dim=0).float()  # [S, H_kv, D]
        v_all = torch.cat(v_parts, dim=0).float()  # [S, H_kv, D]
        b_all = torch.cat(bias_parts, dim=0)  # [S, H_kv]

        group = q_heads // self.kv_heads
        k_exp = k_all.repeat_interleave(group, dim=1)
        v_exp = v_all.repeat_interleave(group, dim=1)
        b_exp = b_all.repeat_interleave(group, dim=1)

        logits = torch.einsum("rhd,shd->rhs", q.float(), k_exp) * scale + b_exp.T.unsqueeze(0)
        probs = torch.softmax(logits, dim=-1)
        out = torch.einsum("rhs,shd->rhd", probs, v_exp).to(query.dtype)
        return out.squeeze(0) if squeeze else out

    def attend_sparse_groups(
        self,
        query: torch.Tensor,
        selected_group_ids: Sequence[int] | torch.Tensor,
        *,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        """Sparse 4-token-group QSA oracle mapping each selected far group 1:1 to a compressed Far slot (F-05).

        Requires ``sink_tokens % block_size == 0``. Each selected group ``g`` covers logical
        tokens ``[g*B, (g+1)*B)``:
          - If inside Exact Sink: gathers its ``B`` exact 1:1 Sink tokens (bias ``0.0``).
          - If inside ``B:1`` Far Bank: gathers **1** compressed Far slot with ``+log(B) + coarse_bias``!
          - If inside Exact Near Ring: gathers its ``B`` exact 1:1 Near tokens (bias ``0.0``).
        """
        if self.sink_tokens % self.block_size != 0:
            raise ValueError("attend_sparse_groups requires sink_tokens divisible by block_size")
        squeeze = query.ndim == 2
        q = query.unsqueeze(0) if squeeze else query
        if q.ndim != 3 or int(q.shape[2]) != self.head_dim:
            raise ValueError("query must have shape [R, Q_heads, D] or [Q_heads, D]")
        _, q_heads, head_dim = q.shape
        if q_heads % self.kv_heads != 0:
            raise ValueError("q_heads must be divisible by kv_heads")

        groups = selected_group_ids.tolist() if isinstance(selected_group_ids, torch.Tensor) else list(selected_group_ids)
        far_start_pos = self.sink_tokens
        far_end_pos = self.sink_tokens + len(self._far_k) * self.block_size

        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        b_list: list[torch.Tensor] = []
        zero_b = torch.zeros((self.kv_heads,), dtype=torch.float32, device=self.device)
        far_b = math.log(float(self.block_size)) + self.weights.coarse_bias

        for g in groups:
            g_id = int(g)
            if g_id < 0:
                continue
            pos = g_id * self.block_size
            if pos + self.block_size > self.total_tokens:
                continue
            if pos < far_start_pos:
                for off in range(self.block_size):
                    k_list.append(self._sink_k[pos + off])
                    v_list.append(self._sink_v[pos + off])
                    b_list.append(zero_b)
            elif pos < far_end_pos:
                far_idx = (pos - far_start_pos) // self.block_size
                k_list.append(self._far_k[far_idx])
                v_list.append(self._far_v[far_idx])
                b_list.append(far_b)
            else:
                near_base = pos - far_end_pos
                for off in range(self.block_size):
                    k_list.append(self._near_k[near_base + off])
                    v_list.append(self._near_v[near_base + off])
                    b_list.append(zero_b)

        # Always include any partial causal tail (< block_size tokens at end of sequence).
        tail_start = (self.total_tokens // self.block_size) * self.block_size
        for pos in range(tail_start, self.total_tokens):
            if pos < far_start_pos:
                k_list.append(self._sink_k[pos])
                v_list.append(self._sink_v[pos])
                b_list.append(zero_b)
            else:
                near_idx = pos - far_end_pos
                k_list.append(self._near_k[near_idx])
                v_list.append(self._near_v[near_idx])
                b_list.append(zero_b)

        if not k_list:
            out = torch.zeros_like(q)
            return out.squeeze(0) if squeeze else out

        scale = (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)
        k_all = torch.stack(k_list, dim=0).float()
        v_all = torch.stack(v_list, dim=0).float()
        b_all = torch.stack(b_list, dim=0)

        group = q_heads // self.kv_heads
        k_exp = k_all.repeat_interleave(group, dim=1)
        v_exp = v_all.repeat_interleave(group, dim=1)
        b_exp = b_all.repeat_interleave(group, dim=1)

        logits = torch.einsum("rhd,shd->rhs", q.float(), k_exp) * scale + b_exp.T.unsqueeze(0)
        probs = torch.softmax(logits, dim=-1)
        out = torch.einsum("rhs,shd->rhd", probs, v_exp).to(query.dtype)
        return out.squeeze(0) if squeeze else out


# ---------------------------------------------------------------------------
# Pillar 3: Guarded Vision-Protected Salience-Aware Hierarchical Prefill
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefillCompactionPlan:
    """Deterministic mapping between full-resolution tokens ``[0..T)`` and compacted chunks ``[0..M)``.

    Scoped strictly to stateless token-wise sublayers in intermediate looped core passes
    ``p0, p1`` (``256``-expert MoE + MLP HyperConnections); GDN ``conv1d``/delta-rule states,
    3D MRoPE, and 64-token QSA KV pages execute at exact logical positions.
    """

    original_tokens: int
    compacted_tokens: int
    is_bypassed: bool
    pinned_mask: torch.Tensor  # [T] bool (guards + vision + top-salience novelty tokens)
    token_to_chunk: torch.Tensor  # [T] int64 in [0..M)
    chunk_sizes: torch.Tensor  # [M] int32 in [1..chunk_size]
    chunk_starts: torch.Tensor  # [M] int64
    vision_protected_count: int
    salience_pinned_count: int
    chunk_start_pos: int = 0
    total_prompt_tokens: int = 0

    @property
    def compression_ratio(self) -> float:
        if self.compacted_tokens <= 0:
            return 1.0
        return self.original_tokens / float(self.compacted_tokens)

    @property
    def token_reduction_fraction(self) -> float:
        if self.original_tokens <= 0:
            return 0.0
        return 1.0 - (self.compacted_tokens / float(self.original_tokens))


@dataclass(frozen=True)
class GuardedSaliencePrefillCompactor:
    """Chunked-prefill-aware, Vision-protected, causal-window Hopfield salience prefill compactor.

    Architectural scope (F-02):
      Applies strictly around stateless token-wise sublayers in intermediate looped passes
      ``p0, p1`` (``256``-expert MoE + MLP HyperConnections, which carry zero recurrent/positional/
      KV-page state and dominate ``L12..27`` FLOPs). GDN ``conv1d``/delta-rule layers and QSA
      KV writes remain 100% exact at logical token positions so 64-token Helios prefix checkpoints
      and 3D MRoPE stay bit-consistent across chunked prefills (``4096`` / ``1024`` tokens).

    Hard safety invariants:
      1. ``total_prompt_tokens <= min_compress_len`` -> ``0``-ULP exact bypass (identity plan).
      2. Global Prefix Guard ``[0, guard_head)`` and Global Tail Guard
         ``[total_prompt_tokens - guard_tail, total_prompt_tokens)`` remain 100% 1:1 exact
         across arbitrary Helios chunk slices ``[chunk_start_pos, chunk_start_pos + T)``.
      3. ALL Vision tokens (``vision_token_mask == True``) remain 100% 1:1 exact
         (Vision ALWAYS ON; image patches are never merged).
      4. Causal-window novelty ``1 - cos(h_t, norm(mean(h_{t-W:t})))`` (F-07) pins entities
         and semantic updates without wasting ~50% of budget on post-entity boilerplate, with
         median norm computed strictly over unpinned middle candidates (immune to BOS/Vision skew)
         and deterministic stable tie-breaking.
    """

    min_compress_len: int = 16384
    guard_head: int = 4096
    guard_tail: int = 4096
    chunk_size: int = 4
    salience_keep_ratio: float = 0.25
    norm_weight: float = 0.25
    novelty_window: int = 4

    def __post_init__(self) -> None:
        if self.min_compress_len < 0:
            raise ValueError("min_compress_len must be non-negative")
        if self.guard_head < 0 or self.guard_tail < 0:
            raise ValueError("guard_head and guard_tail must be non-negative")
        if self.chunk_size not in VALID_PREFILL_CHUNK_SIZES:
            raise ValueError(f"chunk_size must be one of {VALID_PREFILL_CHUNK_SIZES}; got {self.chunk_size}")
        if not (0.0 <= self.salience_keep_ratio <= 1.0):
            raise ValueError("salience_keep_ratio must lie in [0, 1]")
        if self.norm_weight < 0.0 or not math.isfinite(self.norm_weight):
            raise ValueError("norm_weight must be finite and non-negative")
        if self.novelty_window <= 0:
            raise ValueError("novelty_window must be positive")

    def compute_salience(
        self,
        hidden: torch.Tensor,
        *,
        candidate_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute causal-window boundary novelty + candidate-normalized norm-spike salience ``[T]``."""
        if hidden.ndim != 2:
            raise ValueError("hidden must have shape [T, D]")
        t_len, dim = int(hidden.shape[0]), int(hidden.shape[1])
        if t_len == 0:
            return torch.empty((0,), dtype=torch.float32, device=hidden.device)
        h = hidden.float()
        norms = torch.linalg.vector_norm(h, dim=-1)  # [T]
        h_unit = h / norms.clamp_min(1e-6).unsqueeze(-1)

        # F-07: Vectorized O(T*D) causal local-window baseline mean(h_unit[max(0, t-W):t]).
        # Prevents post-entity boilerplate at t+1 from spiking equally to the entity at t!
        novelty = torch.ones((t_len,), dtype=torch.float32, device=hidden.device)
        if t_len > 1:
            w = min(int(self.novelty_window), t_len)
            csum = torch.zeros((t_len + 1, dim), dtype=torch.float32, device=hidden.device)
            csum[1:] = torch.cumsum(h_unit, dim=0)
            idx = torch.arange(1, t_len, device=hidden.device)
            lo = (idx - w).clamp_min(0)
            win_sum = csum.index_select(0, idx) - csum.index_select(0, lo)
            win_norm = torch.linalg.vector_norm(win_sum, dim=-1, keepdim=True).clamp_min(1e-6)
            baseline_unit = win_sum / win_norm
            cos_win = (h_unit[1:] * baseline_unit).sum(dim=-1).clamp(-1.0, 1.0)
            novelty[1:] = 1.0 - cos_win

        # F-07: Compute median norm strictly over candidate middle tokens (excludes BOS/Vision skew!).
        if candidate_mask is not None and bool(candidate_mask.any()):
            med_norm = float(norms[candidate_mask].median().item())
        else:
            med_norm = float(norms.median().item())
        norm_ratio = norms / max(med_norm, 1e-6)
        return novelty + float(self.norm_weight) * norm_ratio

    def plan(
        self,
        hidden: torch.Tensor,
        *,
        vision_token_mask: torch.Tensor | None = None,
        chunk_start_pos: int = 0,
        total_prompt_tokens: int | None = None,
    ) -> PrefillCompactionPlan:
        """Build a deterministic compaction plan over ``hidden [T, D]`` at global offset ``chunk_start_pos``."""
        if hidden.ndim != 2:
            raise ValueError("hidden must have shape [T, D]")
        t_len = int(hidden.shape[0])
        total_tokens = t_len if total_prompt_tokens is None else int(total_prompt_tokens)
        start_pos = int(chunk_start_pos)
        if start_pos < 0 or start_pos + t_len > total_tokens:
            raise ValueError(
                f"invalid chunk slice [{start_pos}, {start_pos + t_len}) for total_prompt_tokens={total_tokens}"
            )

        device = hidden.device
        if vision_token_mask is not None:
            if vision_token_mask.ndim != 1 or int(vision_token_mask.shape[0]) != t_len:
                raise ValueError("vision_token_mask must have shape [T]")
            vis_mask = vision_token_mask.to(device=device, dtype=torch.bool)
        else:
            vis_mask = torch.zeros((t_len,), dtype=torch.bool, device=device)

        vis_count = int(vis_mask.sum().item())

        def _identity_plan() -> PrefillCompactionPlan:
            idx = torch.arange(t_len, dtype=torch.int64, device=device)
            return PrefillCompactionPlan(
                original_tokens=t_len,
                compacted_tokens=t_len,
                is_bypassed=True,
                pinned_mask=torch.ones((t_len,), dtype=torch.bool, device=device),
                token_to_chunk=idx,
                chunk_sizes=torch.ones((t_len,), dtype=torch.int32, device=device),
                chunk_starts=idx,
                vision_protected_count=vis_count,
                salience_pinned_count=0,
                chunk_start_pos=start_pos,
                total_prompt_tokens=total_tokens,
            )

        # Exact 0-ULP bypass when the full prompt fits within min_compress_len or global guards cover it.
        if t_len == 0 or total_tokens <= self.min_compress_len or (self.guard_head + self.guard_tail) >= total_tokens:
            return _identity_plan()

        pinned = torch.zeros((t_len,), dtype=torch.bool, device=device)
        # Map global prefix guard [0, guard_head) onto local chunk [start_pos, start_pos + t_len).
        head_local_end = min(t_len, max(0, self.guard_head - start_pos))
        if head_local_end > 0:
            pinned[:head_local_end] = True
        # Map global tail guard [total_tokens - guard_tail, total_tokens) onto local chunk.
        tail_global_start = max(0, total_tokens - self.guard_tail)
        tail_local_start = min(t_len, max(0, tail_global_start - start_pos))
        if tail_local_start < t_len:
            pinned[tail_local_start:] = True
        pinned |= vis_mask

        middle_candidates = torch.nonzero(~pinned, as_tuple=False).reshape(-1)
        if middle_candidates.numel() == 0:
            # Entire local chunk falls inside global prefix/tail/vision guards -> exact 0-ULP bypass!
            return _identity_plan()

        salience_pinned = 0
        if self.salience_keep_ratio > 0.0:
            salience = self.compute_salience(hidden, candidate_mask=~pinned)
            mid_scores = salience.index_select(0, middle_candidates)
            keep_k = min(int(middle_candidates.numel()), int(math.ceil(middle_candidates.numel() * self.salience_keep_ratio)))
            if keep_k > 0:
                # F-07: Deterministic stable tie-breaking (ascending local index on equal salience).
                top_idx = torch.argsort(mid_scores, descending=True, stable=True)[:keep_k]
                pinned[middle_candidates.index_select(0, top_idx)] = True
                salience_pinned = keep_k

        # Group contiguous unpinned runs into chunks of <= chunk_size; pinned tokens stay size 1.
        pinned_cpu = pinned.tolist()
        token_to_chunk_list: list[int] = [0] * t_len
        chunk_sizes_list: list[int] = []
        chunk_starts_list: list[int] = []

        pos = 0
        chunk_id = 0
        while pos < t_len:
            if pinned_cpu[pos]:
                token_to_chunk_list[pos] = chunk_id
                chunk_sizes_list.append(1)
                chunk_starts_list.append(pos)
                pos += 1
                chunk_id += 1
            else:
                run_end = pos + 1
                limit = min(t_len, pos + self.chunk_size)
                while run_end < limit and not pinned_cpu[run_end]:
                    run_end += 1
                for i in range(pos, run_end):
                    token_to_chunk_list[i] = chunk_id
                chunk_sizes_list.append(run_end - pos)
                chunk_starts_list.append(pos)
                pos = run_end
                chunk_id += 1

        return PrefillCompactionPlan(
            original_tokens=t_len,
            compacted_tokens=chunk_id,
            is_bypassed=False,
            pinned_mask=pinned,
            token_to_chunk=torch.tensor(token_to_chunk_list, dtype=torch.int64, device=device),
            chunk_sizes=torch.tensor(chunk_sizes_list, dtype=torch.int32, device=device),
            chunk_starts=torch.tensor(chunk_starts_list, dtype=torch.int64, device=device),
            vision_protected_count=vis_count,
            salience_pinned_count=salience_pinned,
            chunk_start_pos=start_pos,
            total_prompt_tokens=total_tokens,
        )

    def compact(self, hidden: torch.Tensor, plan: PrefillCompactionPlan) -> torch.Tensor:
        """Compact ``hidden [T, D]`` to ``[M, D]``; returns exact ``hidden`` on bypass."""
        if hidden.ndim != 2 or int(hidden.shape[0]) != plan.original_tokens:
            raise ValueError("hidden shape does not match PrefillCompactionPlan")
        if plan.is_bypassed:
            return hidden
        m = plan.compacted_tokens
        out_f = torch.zeros((m, int(hidden.shape[1])), dtype=torch.float32, device=hidden.device)
        out_f.index_add_(0, plan.token_to_chunk, hidden.float())
        out_f /= plan.chunk_sizes.float().clamp_min(1.0).unsqueeze(-1)
        size1_chunks = plan.chunk_sizes == 1
        if bool(size1_chunks.any()):
            starts = plan.chunk_starts[size1_chunks]
            out_cast = out_f.to(hidden.dtype)
            out_cast[size1_chunks] = hidden.index_select(0, starts)
            return out_cast
        return out_f.to(hidden.dtype)

    def scatter_residual(
        self,
        original_hidden: torch.Tensor,
        compacted_in: torch.Tensor,
        compacted_out: torch.Tensor,
        plan: PrefillCompactionPlan,
    ) -> torch.Tensor:
        """Broadcast chunk delta ``(compacted_out - compacted_in)`` onto original full-res residuals."""
        if plan.is_bypassed:
            return compacted_out
        if tuple(compacted_in.shape) != tuple(compacted_out.shape):
            raise ValueError("compacted_in and compacted_out shapes must match")
        if int(original_hidden.shape[0]) != plan.original_tokens:
            raise ValueError("original_hidden length does not match plan")

        delta = compacted_out.float() - compacted_in.float()
        expanded_delta = delta.index_select(0, plan.token_to_chunk)
        reconstructed = (original_hidden.float() + expanded_delta).to(original_hidden.dtype)

        pinned_rows = plan.pinned_mask
        if bool(pinned_rows.any()):
            pinned_chunks = plan.token_to_chunk[pinned_rows]
            reconstructed[pinned_rows] = compacted_out.index_select(0, pinned_chunks)
        return reconstructed


def estimate_looped_prefill_flop_ratio(
    plan: PrefillCompactionPlan,
    *,
    num_layers: int = 40,
    core_layers: int = 16,
    loop_passes: int = 3,
    compact_intermediate_passes_only: bool = True,
    moe_mlp_flop_share: float = 0.78,
) -> float:
    """Compute theoretical prefill FLOP ratio ``photon_flops / stock_flops`` when compacting MoE/MLP sublayers."""
    total_passes_layers = num_layers + (loop_passes - 1) * core_layers
    if plan.is_bypassed or total_passes_layers <= 0 or plan.original_tokens <= 0:
        return 1.0
    comp_frac = plan.compacted_tokens / float(plan.original_tokens)
    # Only the stateless MoE/MLP share of each compacted layer runs at reduced token count;
    # GDN conv1d/delta-rule and QSA KV writes remain exact 1:1 (F-02).
    layer_ratio = (1.0 - moe_mlp_flop_share) + moe_mlp_flop_share * comp_frac
    if compact_intermediate_passes_only:
        compacted_layers = max(0, loop_passes - 1) * core_layers
    else:
        compacted_layers = total_passes_layers
    full_layers = total_passes_layers - compacted_layers
    return (full_layers + compacted_layers * layer_ratio) / float(total_passes_layers)


__all__ = [
    "GuardedSaliencePrefillCompactor",
    "HybridLayerPartition",
    "HybridPhotonKVCache",
    "LayerDiagonalPhotonWeights",
    "PHOTON_BUFFER",
    "PHOTON_PARAMETER",
    "PhotonMode",
    "PhotonSidecar",
    "PrefillCompactionPlan",
    "VALID_KV_RATIOS",
    "VALID_PHOTON_MODES",
    "VALID_PREFILL_CHUNK_SIZES",
    "align_block_rope_to_anchor",
    "bind_photon_contract",
    "compress_kv_blocks_diagonal",
    "estimate_looped_prefill_flop_ratio",
    "gather_token_photon_mode",
    "partition_global_layers",
    "partition_qwen4_qsa_layers",
]
