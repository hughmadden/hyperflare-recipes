# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Looped-Qwen4-35B-A3B sidecar weights, Open-Channel v4 loop math, and variant helpers.

Implements the exact Open-Channel v4 looped architecture (`sliderforthewin/Looped-Qwen4-35B-A3B`)
on top of shared Qwen4-35B-A3B base weights:
  - Prelude: L0..11 once -> anchor [N, 4, 2048]
  - Core: L12..27 looped T times with isolated per-pass GDN/QSA state (virtual IDs 100*p + lid)
    - Pass p=0: runs directly on anchor -> s_0
    - Pass p>=1: HCWorkspaceEntry(anchor, s_{p-1}; T, p) before L12,
                 HCCrossPassMixer[lid](x, s_{p-1}; T, p) before lid in (15, 19, 23, 27)
  - Optional branchless LoopCD-Hidden(s_{T-1}, s_0, loop_cd_omega) right before Coda L28
  - Coda: L28..39 once -> final_mixer -> lm_head
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.photon import PHOTON_PARAMETER, PhotonMode
from hyperflare_recipes.components.steering import STEERING_PARAMETER
from ignition.preparation import contract as _contract
from ignition.preparation.rebuild_manifest import weight_container

from .checkpoint_schema import TEXT_PREFIX

# Macro architecture constants for Looped-Qwen4-35B-A3B (both Open-Channel v4 and Loop4-HC v3.0).
LOOP_CORE_START: int = 12
LOOP_CORE_END: int = 28
LOOP_MIXER_LAYERS: tuple[int, ...] = (15, 19, 23, 27)
LOOP_HC_COUNT: int = 4
LOOP_HIDDEN_SIZE: int = 2048
LOOP_STREAM_DIM: int = LOOP_HC_COUNT * LOOP_HIDDEN_SIZE
LOOP_PROJECTION_RANK: int = 128
LOOP4HC_V30_QUERY_DIM: int = 64
LOOP_RMS_EPS: float = 1e-6

# Runtime core_parameter name, valid range, and recommended per-variant LoopCD-Hidden defaults.
LOOP_CD_OMEGA_PARAM: str = "loop_cd_omega"
LOOP_CD_OMEGA_MAX: float = 0.5
LOOP_CD_DEFAULT_OMEGA_BY_DEPTH: Mapping[int, float] = MappingProxyType({
    2: 0.20,
    3: 0.15,
})
LOOP_CD_FALLBACK_OMEGA: float = 0.15

# Replicated BF16-proj / FP32-norm+gate sidecar weight bytes for legacy Open-Channel v4 T={2,3}:
#   Projections (BF16): entry_a_t (4 MiB) + entry_b_t (2 MiB) + 4 * (mix_a_t 2 MiB + mix_b_t 2 MiB) = 22.0 MiB
#   Norms (FP32):       6 * [4, 2048] * 4 B = 0.1875 MiB
#   Folded gates (FP32): 3 extra passes * 10 * [4, 2048] * 4 B = 0.9375 MiB
#   Total = 23.125 MiB = 24,248,320 bytes.
LOOP_SIDECAR_WEIGHT_BYTES: int = 24_248_320

# Replicated FP32 per-pass active weight bytes for Loop4-HC v3.0 (Depth-AttnRes bridges):
#   WorkspaceEntry shared FP32: q_proj (2 MiB) + k_proj (2 MiB) + norm_s/a (64 KiB)
#                               + entry_a_t (8 MiB) + entry_b_t (4 MiB) = 16,842,752 B
#   4 CrossPassMixers shared FP32: 4 * (q_proj 2 MiB + k_proj 2 MiB + norm 32 KiB
#                               + mix_a_t 4 MiB + mix_b_t 4 MiB) = 50,462,720 B
#   Per-pass pre-folded gates + horizon_emb + slot_biases: 332,960 B (p=1) / 333,040 B (p=2)
#   Total per-extra-pass active FP32 bytes = 67,638,432 B (~64.5 MiB).
LOOP4HC_V30_SIDECAR_WEIGHT_BYTES: int = 67_638_432


def virtual_layer_id(layer: int, pass_idx: int) -> int:
    """Return the virtual layer ID for base layer ``layer`` on core pass ``pass_idx``."""
    if pass_idx == 0:
        return layer
    if pass_idx < 0 or not (LOOP_CORE_START <= layer < LOOP_CORE_END):
        raise ValueError(
            f"extra-pass virtual layer requires pass_idx >= 1 and layer in [{LOOP_CORE_START}, {LOOP_CORE_END}); "
            f"got layer={layer}, pass_idx={pass_idx}"
        )
    return 100 * pass_idx + layer


def split_virtual_layer_id(layer_id: int) -> tuple[int, int]:
    """Return ``(pass_idx, base_layer)`` for a virtual or base layer ID."""
    if layer_id < 100:
        return 0, layer_id
    return divmod(layer_id, 100)


def gdn_region_prefix(layer_id: int) -> str:
    """Return the continuation-state region prefix for a base or extra-pass GDN layer."""
    pass_idx, base_layer = split_virtual_layer_id(layer_id)
    if pass_idx == 0:
        return f"gdn.{base_layer}."
    return f"gdn.p{pass_idx}.{base_layer}."


def qsa_region_prefix(layer_id: int) -> str:
    """Return the continuation-state region prefix for a base or extra-pass QSA layer."""
    pass_idx, base_layer = split_virtual_layer_id(layer_id)
    if pass_idx == 0:
        return f"qsa.{base_layer}."
    return f"qsa.p{pass_idx}.{base_layer}."


def cache_buffer_prefix(layer_id: int) -> str:
    """Return the KV history buffer prefix for a base or extra-pass QSA layer."""
    pass_idx, base_layer = split_virtual_layer_id(layer_id)
    if pass_idx == 0:
        return f"cache.{base_layer}."
    return f"cache.p{pass_idx}.{base_layer}."


def kv_storage_prefix(layer_id: int) -> str:
    """Return the core-storage allocation prefix for a base or extra-pass QSA layer."""
    pass_idx, base_layer = split_virtual_layer_id(layer_id)
    if pass_idx == 0:
        return f"kv-{base_layer}-"
    return f"kv-p{pass_idx}-{base_layer}-"


def core_gdn_layers(geometry) -> tuple[int, ...]:
    """Return the 12 core GDN layer indices inside ``[LOOP_CORE_START, LOOP_CORE_END)``."""
    return tuple(layer for layer in geometry.gdn_layers if LOOP_CORE_START <= layer < LOOP_CORE_END)


def core_qsa_layers(geometry) -> tuple[int, ...]:
    """Return the 4 core QSA layer indices inside ``[LOOP_CORE_START, LOOP_CORE_END)``."""
    return tuple(layer for layer in geometry.qsa_layers if LOOP_CORE_START <= layer < LOOP_CORE_END)


def active_gdn_layers(geometry, loop_passes: int) -> tuple[int, ...]:
    """Return base plus extra-pass virtual GDN layer IDs for ``loop_passes`` total passes."""
    if type(loop_passes) is not int or not 1 <= loop_passes <= 8:
        raise ValueError("loop_passes must be an integer in [1, 8]")
    if loop_passes == 1:
        return geometry.gdn_layers
    core = core_gdn_layers(geometry)
    extra = tuple(virtual_layer_id(layer, p) for p in range(1, loop_passes) for layer in core)
    return geometry.gdn_layers + extra


def active_qsa_layers(geometry, loop_passes: int) -> tuple[int, ...]:
    """Return base plus extra-pass virtual QSA layer IDs for ``loop_passes`` total passes."""
    if type(loop_passes) is not int or not 1 <= loop_passes <= 8:
        raise ValueError("loop_passes must be an integer in [1, 8]")
    if loop_passes == 1:
        return geometry.qsa_layers
    core = core_qsa_layers(geometry)
    extra = tuple(virtual_layer_id(layer, p) for p in range(1, loop_passes) for layer in core)
    return geometry.qsa_layers + extra


def graph_variant_for_depth(depth: int) -> str:
    """Return the graph variant label: ``""`` for stock T=1, ``"t2"``/``"t3"`` for T>=2."""
    if type(depth) is not int or not 1 <= depth <= 8:
        raise ValueError("loop depth must be an integer in [1, 8]")
    return "" if depth == 1 else f"t{depth}"


def pass_gate_key(total_passes: int, pass_idx: int) -> str:
    """Return the string dictionary key for folded gates at ``(total_passes, pass_idx)``."""
    return f"t{total_passes}_p{pass_idx}"


def parse_loop_depths(raw: str | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Parse and validate a sorted tuple of distinct loop depths in ``[1, 8]``."""
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            raise ValueError("loop depths must be a non-empty comma-separated list of integers")
        values: list[int] = []
        for part in parts:
            try:
                value = int(part)
            except ValueError as exc:
                raise ValueError(f"invalid loop depth {part!r}: expected integer in [1, 8]") from exc
            values.append(value)
    elif isinstance(raw, (tuple, list)):
        values = []
        for item in raw:
            if type(item) is not int:
                raise ValueError(f"loop depth must be an integer, got {type(item).__name__}")
            values.append(item)
        if not values:
            raise ValueError("loop depths must be non-empty")
    else:
        raise TypeError(f"loop depths must be a comma-separated string or sequence of ints, got {type(raw).__name__}")
    if any(not 1 <= v <= 8 for v in values):
        raise ValueError(f"loop depths must lie in [1, 8]; got {values}")
    if len(set(values)) != len(values):
        raise ValueError(f"loop depths must not contain duplicates; got {values}")
    return tuple(sorted(values))


def clamp_pass_slot(idx: int, n_slots: int, max_trained_slot: int | None = None) -> int:
    """Clamp a 0-based pass/remaining slot index to available trained slots."""
    if n_slots <= 0:
        return 0
    cap = n_slots - 1
    if max_trained_slot is not None:
        cap = min(cap, max(0, int(max_trained_slot)))
    return max(0, min(int(idx), cap))


def pass_indices(
    pass_idx: int,
    total_passes: int,
    *,
    max_extra_passes: int = 7,
    max_trained_passes: int = 3,
) -> tuple[int, int]:
    """Return clamped ``(p_eff, r_eff)`` for extra pass ``pass_idx in 1..total_passes-1``.

    Horizon conditioning depends on BOTH ``pass_idx`` and ``total_passes``:
      - ``T=2, p=1`` -> ``(0, 0)``
      - ``T=3, p=1`` -> ``(0, 1)``
      - ``T=3, p=2`` -> ``(1, 0)``
    """
    if not (1 <= pass_idx < total_passes):
        raise ValueError(f"pass_idx={pass_idx} invalid for total_passes={total_passes}")
    max_slot = max(0, int(max_trained_passes) - 2)
    p_raw = pass_idx - 1
    r_raw = total_passes - 1 - pass_idx
    return (
        clamp_pass_slot(p_raw, max_extra_passes, max_slot),
        clamp_pass_slot(r_raw, max_extra_passes, max_slot),
    )


def _persist_tensor(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    moved = tensor.to(device=device).contiguous()
    if device.type == "cuda":
        from ignition.preparation.persistent import persistent_copy

        return persistent_copy(moved)
    return moved


def _validate_norm_one_plus(tensor: torch.Tensor, label: str) -> None:
    if tuple(tensor.shape) != (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE) or tensor.dtype != torch.float32:
        raise ValueError(f"{label} must be FP32 [{LOOP_HC_COUNT}, {LOOP_HIDDEN_SIZE}]; got {tensor.dtype} {tuple(tensor.shape)}")
    mean = float(tensor.mean().item())
    if not (0.5 < mean < 1.5):
        raise ValueError(
            f"{label} effective (1 + w) mean={mean:.4f} is outside (0.5, 1.5); "
            "check 0-centered vs 1-centered RMSNorm conversion"
        )


def _resolve_sidecar_files(path: Path) -> tuple[Path, Path]:
    path = Path(path)
    if path.is_dir():
        candidates = (
            "loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors",
            "loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors",
            "loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors",
            "loop4hc/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors",
            "loop_adapter_mlx.safetensors",
            "ckpt_best.safetensors",
        )
        for rel in candidates:
            cand = path / rel
            if cand.is_file():
                return cand, cand.with_suffix(".json")
        raise FileNotFoundError(
            f"loop sidecar directory {path} contains no recognized Loop4-HC v3.0 or legacy sidecar safetensors"
        )
    if not path.is_file():
        raise FileNotFoundError(f"loop sidecar file not found: {path}")
    return path, path.with_suffix(".json")


def _assert_zero_loras(tensors: Mapping[str, torch.Tensor], source: Path) -> None:
    for key, value in tensors.items():
        if key.endswith((".lora_b", ".b_eff_t", ".pass_delta", ".rem_delta")):
            if int(torch.count_nonzero(value).item()) != 0:
                raise ValueError(
                    f"loop sidecar {source} contains non-zero LoRA tensor {key!r}; "
                    "only zero-LoRA loop sidecars are supported"
                )


@weight_container(("gs_tanh", "gm_tanh", "mixer_gamma_tanh", "mixer_one_plus_dkappa_tanh"))
@dataclass(frozen=True)
class LoopPassGates:
    """Pre-folded FP32 gates for one legacy Open-Channel v4 ``(total_passes, pass_idx)`` extra pass."""

    gs_tanh: torch.Tensor
    gm_tanh: torch.Tensor
    mixer_gamma_tanh: Mapping[int, torch.Tensor]
    mixer_one_plus_dkappa_tanh: Mapping[int, torch.Tensor]


@weight_container((
    "q_horizon_emb",
    "slot_biases",
    "g_open_eff",
    "g_mix_eff",
    "mixer_q_horizon_emb",
    "mixer_slot_biases",
    "mixer_g_state_eff",
    "mixer_gamma_eff",
))
@dataclass(frozen=True)
class Loop4HCPassWeights:
    """Pre-folded FP32 horizon tensors for one Loop4-HC v3.0 ``(total_passes, pass_idx)`` extra pass."""

    q_horizon_emb: torch.Tensor
    slot_biases: torch.Tensor
    g_open_eff: torch.Tensor
    g_mix_eff: torch.Tensor
    mixer_q_horizon_emb: Mapping[int, torch.Tensor]
    mixer_slot_biases: Mapping[int, torch.Tensor]
    mixer_g_state_eff: Mapping[int, torch.Tensor]
    mixer_gamma_eff: Mapping[int, torch.Tensor]


@weight_container((
    "norm_s_one_plus_w",
    "norm_a_one_plus_w",
    "entry_a_t",
    "entry_b_t",
    "mixer_norm_one_plus_w",
    "mixer_a_t",
    "mixer_b_t",
    "passes",
    "entry_q_proj",
    "entry_k_proj",
    "mixer_q_proj",
    "mixer_k_proj",
    "v3_passes",
))
@dataclass(frozen=True)
class LoopSidecarWeights:
    """Replicated loop sidecar weights supporting Loop4-HC v3.0 (primary) and legacy Open-Channel v4.

    Note: ``passes`` and ``v3_passes`` use string keys ``"t{T}_p{p}"`` (rather than tuple keys)
    so ``ignition.preparation.rebuild_manifest`` enumerates every tensor into core storage.
    """

    norm_s_one_plus_w: torch.Tensor
    norm_a_one_plus_w: torch.Tensor
    entry_a_t: torch.Tensor
    entry_b_t: torch.Tensor
    mixer_norm_one_plus_w: Mapping[int, torch.Tensor]
    mixer_a_t: Mapping[int, torch.Tensor]
    mixer_b_t: Mapping[int, torch.Tensor]
    passes: Mapping[str, LoopPassGates]
    source_format: str
    source_sha256: str
    depths: tuple[int, ...]
    s_hat_mode: str = "rms_match"
    mixer_source: str = "core_exit"
    delta_rms_match: bool = True
    allocated_bytes: int = 0
    entry_q_proj: torch.Tensor | None = None
    entry_k_proj: torch.Tensor | None = None
    mixer_q_proj: Mapping[int, torch.Tensor] | None = None
    mixer_k_proj: Mapping[int, torch.Tensor] | None = None
    v3_passes: Mapping[str, Loop4HCPassWeights] | None = None
    mixer_layers: tuple[int, ...] = LOOP_MIXER_LAYERS
    query_dim: int = LOOP4HC_V30_QUERY_DIM
    rms_eps: float = LOOP_RMS_EPS
    per_pass_bytes: int = 0

    @property
    def is_loop4hc_v3(self) -> bool:
        return self.v3_passes is not None

    @property
    def sidecar_pass_weight_bytes(self) -> int:
        return self.per_pass_bytes if self.per_pass_bytes > 0 else self.allocated_bytes

    def gates(self, total_passes: int, pass_idx: int) -> LoopPassGates | Loop4HCPassWeights:
        """Return the pre-folded pass weights for ``(total_passes, pass_idx)``."""
        key = pass_gate_key(total_passes, pass_idx)
        if self.v3_passes is not None:
            if key not in self.v3_passes:
                raise KeyError(
                    f"Loop4-HC v3.0 sidecar has no folded pass weights for T={total_passes}, p={pass_idx} "
                    f"(available keys: {sorted(self.v3_passes)})"
                )
            return self.v3_passes[key]
        if key not in self.passes:
            raise KeyError(
                f"loop sidecar has no folded gates for T={total_passes}, p={pass_idx} "
                f"(available keys: {sorted(self.passes)})"
            )
        return self.passes[key]

    def v3_pass(self, total_passes: int, pass_idx: int) -> Loop4HCPassWeights:
        """Return the pre-folded Loop4-HC v3.0 ``Loop4HCPassWeights`` for ``(total_passes, pass_idx)``."""
        if self.v3_passes is None:
            raise ValueError("v3_pass() requires a Loop4-HC v3.0 sidecar")
        key = pass_gate_key(total_passes, pass_idx)
        if key not in self.v3_passes:
            raise KeyError(
                f"Loop4-HC v3.0 sidecar has no folded pass weights for T={total_passes}, p={pass_idx} "
                f"(available keys: {sorted(self.v3_passes)})"
            )
        return self.v3_passes[key]

    @classmethod
    def _load_loop4hc_v30(
        cls,
        tensors: Mapping[str, torch.Tensor],
        meta: Mapping[str, object],
        *,
        source_sha256: str,
        parsed_depths: tuple[int, ...],
        extra_depths: tuple[int, ...],
        target_device: torch.device,
    ) -> LoopSidecarWeights:
        core_start = int(meta.get("core_start", LOOP_CORE_START))
        core_end = int(meta.get("core_end", LOOP_CORE_END))
        if core_start != LOOP_CORE_START or core_end != LOOP_CORE_END:
            raise ValueError(
                f"Loop4-HC v3.0 sidecar core range [{core_start}, {core_end}) does not match "
                f"[{LOOP_CORE_START}, {LOOP_CORE_END})"
            )
        mixer_layers = tuple(int(x) for x in meta.get("mixer_layers", LOOP_MIXER_LAYERS))
        if not mixer_layers or any(not (LOOP_CORE_START <= lid < LOOP_CORE_END) for lid in mixer_layers):
            raise ValueError(f"invalid Loop4-HC v3.0 mixer_layers: {mixer_layers}")
        rms_eps = float(meta.get("rms_eps", LOOP_RMS_EPS))

        q_proj_raw = tensors["workspace_entry.q_proj"].float().contiguous()
        k_proj_raw = tensors["workspace_entry.k_proj"].float().contiguous()
        if q_proj_raw.ndim != 3 or q_proj_raw.shape[:2] != (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE):
            raise ValueError(f"unexpected workspace_entry.q_proj shape {tuple(q_proj_raw.shape)}")
        query_dim = int(q_proj_raw.shape[2])
        if tuple(k_proj_raw.shape) != (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE, query_dim):
            raise ValueError(f"unexpected workspace_entry.k_proj shape {tuple(k_proj_raw.shape)}")

        norm_s_1p = 1.0 + tensors["workspace_entry.norm_s.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
        norm_a_1p = 1.0 + tensors["workspace_entry.norm_a.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
        _validate_norm_one_plus(norm_s_1p, "workspace_entry.norm_s")
        _validate_norm_one_plus(norm_a_1p, "workspace_entry.norm_a")

        entry_a_t = tensors["workspace_entry.entry_a"].float().t().contiguous()
        entry_b_t = tensors["workspace_entry.entry_b"].float().t().contiguous()
        entry_rank = int(entry_a_t.shape[1])
        if entry_a_t.shape[0] != 2 * LOOP_STREAM_DIM or tuple(entry_b_t.shape) != (entry_rank, LOOP_STREAM_DIM):
            raise ValueError(
                f"unexpected Loop4-HC v3.0 entry projection shapes {tuple(entry_a_t.shape)} / {tuple(entry_b_t.shape)}"
            )

        m_q_proj: dict[int, torch.Tensor] = {}
        m_k_proj: dict[int, torch.Tensor] = {}
        m_norm_1p: dict[int, torch.Tensor] = {}
        m_a_t: dict[int, torch.Tensor] = {}
        m_b_t: dict[int, torch.Tensor] = {}
        for lid in mixer_layers:
            pfx = f"cross_pass_mixers.{lid}."
            mq = tensors[f"{pfx}q_proj"].float().contiguous()
            mk = tensors[f"{pfx}k_proj"].float().contiguous()
            if tuple(mq.shape) != (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE, query_dim):
                raise ValueError(f"unexpected {pfx}q_proj shape {tuple(mq.shape)}")
            if tuple(mk.shape) != (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE, query_dim):
                raise ValueError(f"unexpected {pfx}k_proj shape {tuple(mk.shape)}")
            m_q_proj[lid] = mq
            m_k_proj[lid] = mk
            nw = 1.0 + tensors[f"{pfx}norm.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
            _validate_norm_one_plus(nw, f"cross_pass_mixers.{lid}.norm")
            m_norm_1p[lid] = nw
            ma = tensors[f"{pfx}mix_a"].float().t().contiguous()
            mb = tensors[f"{pfx}mix_b"].float().t().contiguous()
            m_rank = int(ma.shape[1])
            if ma.shape[0] != LOOP_STREAM_DIM or tuple(mb.shape) != (m_rank, LOOP_STREAM_DIM):
                raise ValueError(f"unexpected {pfx}mix_a/b shapes {tuple(ma.shape)} / {tuple(mb.shape)}")
            m_a_t[lid] = ma
            m_b_t[lid] = mb

        we_pfx = "workspace_entry."
        we_max_ep = int(tensors[f"{we_pfx}q_pass_emb"].shape[0])
        we_anchor_bias = tensors[f"{we_pfx}anchor_logit_bias"].float()
        we_slot_bias = tensors[f"{we_pfx}slot_bias"].float()

        v3_passes_cpu: dict[str, Loop4HCPassWeights] = {}
        for total_passes in extra_depths:
            for pass_idx in range(1, total_passes):
                p_idx = pass_idx - 1
                rem_idx = total_passes - 1 - pass_idx
                pi = clamp_pass_slot(p_idx, we_max_ep)
                ri = clamp_pass_slot(rem_idx, we_max_ep)
                num_candidates = pass_idx + 1

                q_hor = (
                    tensors[f"{we_pfx}q_pass_emb"][pi].float()
                    + tensors[f"{we_pfx}q_rem_emb"][ri].float()
                )
                we_biases = [we_anchor_bias]
                for j in range(num_candidates - 1):
                    we_biases.append(we_slot_bias[clamp_pass_slot(j, we_max_ep)])
                slot_biases = torch.stack(we_biases, dim=0)

                g_open = torch.tanh(
                    tensors[f"{we_pfx}g_open_base"].float()
                    + tensors[f"{we_pfx}g_open_pass"][pi].float()
                    + tensors[f"{we_pfx}g_open_rem"][ri].float()
                )
                g_mix = torch.tanh(
                    tensors[f"{we_pfx}g_mix_base"].float()
                    + tensors[f"{we_pfx}g_mix_pass"][pi].float()
                    + tensors[f"{we_pfx}g_mix_rem"][ri].float()
                )

                mq_hor: dict[int, torch.Tensor] = {}
                m_slot_biases: dict[int, torch.Tensor] = {}
                m_g_state: dict[int, torch.Tensor] = {}
                m_gamma: dict[int, torch.Tensor] = {}
                for lid in mixer_layers:
                    pfx = f"cross_pass_mixers.{lid}."
                    m_max_ep = int(tensors[f"{pfx}q_pass_emb"].shape[0])
                    mpi = clamp_pass_slot(p_idx, m_max_ep)
                    mri = clamp_pass_slot(rem_idx, m_max_ep)
                    mq_hor[lid] = (
                        tensors[f"{pfx}q_pass_emb"][mpi].float()
                        + tensors[f"{pfx}q_rem_emb"][mri].float()
                    )
                    sb_src = tensors[f"{pfx}slot_bias"].float()
                    mb_list = [tensors[f"{pfx}self_logit_bias"].float()]
                    for j in range(num_candidates - 1):
                        mb_list.append(sb_src[clamp_pass_slot(j, m_max_ep)])
                    m_slot_biases[lid] = torch.stack(mb_list, dim=0)
                    m_g_state[lid] = torch.tanh(
                        tensors[f"{pfx}g_state_base"].float()
                        + tensors[f"{pfx}g_state_pass"][mpi].float()
                        + tensors[f"{pfx}g_state_rem"][mri].float()
                    )
                    m_gamma[lid] = torch.tanh(
                        tensors[f"{pfx}gamma_base"].float()
                        + tensors[f"{pfx}gamma_pass"][mpi].float()
                        + tensors[f"{pfx}gamma_rem"][mri].float()
                    )

                v3_passes_cpu[pass_gate_key(total_passes, pass_idx)] = Loop4HCPassWeights(
                    q_horizon_emb=q_hor,
                    slot_biases=slot_biases,
                    g_open_eff=g_open,
                    g_mix_eff=g_mix,
                    mixer_q_horizon_emb=mq_hor,
                    mixer_slot_biases=m_slot_biases,
                    mixer_g_state_eff=m_g_state,
                    mixer_gamma_eff=m_gamma,
                )

        total_bytes = 0

        def move(t: torch.Tensor) -> torch.Tensor:
            nonlocal total_bytes
            out = _persist_tensor(t, target_device)
            total_bytes += out.numel() * out.element_size()
            return out

        d_entry_q = move(q_proj_raw)
        d_entry_k = move(k_proj_raw)
        d_norm_s = move(norm_s_1p)
        d_norm_a = move(norm_a_1p)
        d_entry_a = move(entry_a_t)
        d_entry_b = move(entry_b_t)
        d_m_q = MappingProxyType({lid: move(m_q_proj[lid]) for lid in mixer_layers})
        d_m_k = MappingProxyType({lid: move(m_k_proj[lid]) for lid in mixer_layers})
        d_m_norm = MappingProxyType({lid: move(m_norm_1p[lid]) for lid in mixer_layers})
        d_m_a = MappingProxyType({lid: move(m_a_t[lid]) for lid in mixer_layers})
        d_m_b = MappingProxyType({lid: move(m_b_t[lid]) for lid in mixer_layers})
        shared_bytes = total_bytes

        d_v3_passes: dict[str, Loop4HCPassWeights] = {}
        one_pass_folded_bytes = 0
        for key, pw in v3_passes_cpu.items():
            before_pass = total_bytes
            d_v3_passes[key] = Loop4HCPassWeights(
                q_horizon_emb=move(pw.q_horizon_emb),
                slot_biases=move(pw.slot_biases),
                g_open_eff=move(pw.g_open_eff),
                g_mix_eff=move(pw.g_mix_eff),
                mixer_q_horizon_emb=MappingProxyType(
                    {lid: move(pw.mixer_q_horizon_emb[lid]) for lid in mixer_layers}
                ),
                mixer_slot_biases=MappingProxyType(
                    {lid: move(pw.mixer_slot_biases[lid]) for lid in mixer_layers}
                ),
                mixer_g_state_eff=MappingProxyType(
                    {lid: move(pw.mixer_g_state_eff[lid]) for lid in mixer_layers}
                ),
                mixer_gamma_eff=MappingProxyType(
                    {lid: move(pw.mixer_gamma_eff[lid]) for lid in mixer_layers}
                ),
            )
            if one_pass_folded_bytes == 0:
                one_pass_folded_bytes = total_bytes - before_pass

        return cls(
            norm_s_one_plus_w=d_norm_s,
            norm_a_one_plus_w=d_norm_a,
            entry_a_t=d_entry_a,
            entry_b_t=d_entry_b,
            mixer_norm_one_plus_w=d_m_norm,
            mixer_a_t=d_m_a,
            mixer_b_t=d_m_b,
            passes=MappingProxyType({}),
            source_format="loop4hc_v30",
            source_sha256=source_sha256,
            depths=parsed_depths,
            s_hat_mode="rms_match",
            mixer_source="layer_taps",
            delta_rms_match=True,
            allocated_bytes=total_bytes,
            entry_q_proj=d_entry_q,
            entry_k_proj=d_entry_k,
            mixer_q_proj=d_m_q,
            mixer_k_proj=d_m_k,
            v3_passes=MappingProxyType(d_v3_passes),
            mixer_layers=mixer_layers,
            query_dim=query_dim,
            rms_eps=rms_eps,
            per_pass_bytes=shared_bytes + one_pass_folded_bytes,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        depths: tuple[int, ...] = (1, 2, 3),
        device: str | torch.device = "cpu",
        proj_dtype: torch.dtype = torch.bfloat16,
    ) -> LoopSidecarWeights:
        """Load Loop4-HC v3.0 (primary) or legacy Open-Channel v4 sidecars into canonical storage.

        Supported formats:
          - ``loop4hc_v30_*_zero_lora_{bf16,fp32}.safetensors`` (Loop4-HC v3.0 Depth-AttnRes, FP32 folded)
          - ``ckpt_best.safetensors`` (legacy canonical v1, 0-centered norms, multi-depth T=2/3/...)
          - ``ckpt_best_alesha_v3.safetensors`` (legacy alesha v3, 1-centered norms, multi-depth)
          - ``mlx/default_t{2,3}`` and ``sushi/default_t{2,3}`` (legacy pre-folded, single-depth)
        """
        import safetensors.torch as st_torch

        parsed_depths = parse_loop_depths(depths)
        extra_depths = tuple(d for d in parsed_depths if d >= 2)
        if not extra_depths:
            raise ValueError("LoopSidecarWeights.load requires at least one looped depth >= 2")

        st_path, js_path = _resolve_sidecar_files(Path(path))
        raw_bytes = st_path.read_bytes()
        source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        meta = json.loads(js_path.read_text(encoding="utf-8")) if js_path.is_file() else {}
        if "sha256" in meta and meta["sha256"] != source_sha256:
            raise ValueError(
                f"loop sidecar SHA-256 mismatch for {st_path}: expected {meta['sha256']}, got {source_sha256}"
            )

        tensors = st_torch.load_file(str(st_path), device="cpu")
        _assert_zero_loras(tensors, st_path)
        target_device = torch.device(device)

        if "workspace_entry.q_proj" in tensors:
            return cls._load_loop4hc_v30(
                tensors,
                meta,
                source_sha256=source_sha256,
                parsed_depths=parsed_depths,
                extra_depths=extra_depths,
                target_device=target_device,
            )

        lc = meta.get("loop_config", meta)
        is_mlx_sidecar = "workspace_entry.entry_a_t" in tensors
        is_alesha_v3 = (not is_mlx_sidecar) and any(k.startswith("core_steps.") for k in tensors)

        if is_mlx_sidecar:
            if "num_passes" not in meta:
                raise ValueError(f"pre-folded sidecar {st_path} requires companion JSON with num_passes")
            t_file = int(meta["num_passes"])
            if extra_depths != (t_file,):
                raise ValueError(
                    f"pre-folded sidecar {st_path} only supports T={t_file}, requested looped depths {extra_depths}; "
                    "pass canonical ckpt_best.safetensors for multi-depth serving or restrict --loop-depths"
                )
            sushi_compat = bool(meta.get("sushi_compat", False))
            delta_rms = bool(meta.get("delta_rms_match", True))
            s_hat_mode = str(meta.get("s_hat_mode", "rms_match"))
            mixer_source = str(meta.get("mixer_source", "core_exit"))
            source_format = "sushi" if sushi_compat else "mlx_v4"

            norm_s_1p = 1.0 + tensors["workspace_entry.norm_s.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
            norm_a_1p = 1.0 + tensors["workspace_entry.norm_a.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
            entry_a_t = tensors["workspace_entry.entry_a_t"].to(proj_dtype).contiguous()
            entry_b_t = tensors["workspace_entry.entry_b_t"].to(proj_dtype).contiguous()

            m_norm_1p: dict[int, torch.Tensor] = {}
            m_a_t: dict[int, torch.Tensor] = {}
            m_b_t: dict[int, torch.Tensor] = {}
            for lid in LOOP_MIXER_LAYERS:
                m_norm_1p[lid] = 1.0 + tensors[f"mixer.{lid}.norm.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                m_a_t[lid] = tensors[f"mixer.{lid}.mix_a_t"].to(proj_dtype).contiguous()
                m_b_t[lid] = tensors[f"mixer.{lid}.mix_b_t"].to(proj_dtype).contiguous()

            passes_cpu: dict[str, LoopPassGates] = {}
            for p in range(1, t_file):
                gs_t = tensors[f"pass.{p}.workspace_entry.gs_tanh"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                if f"pass.{p}.workspace_entry.gm_tanh" in tensors:
                    gm_t = tensors[f"pass.{p}.workspace_entry.gm_tanh"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                else:
                    raw_gm = tensors[f"pass.{p}.workspace_entry.gm"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                    gm_t = raw_gm if sushi_compat else (torch.tanh(raw_gm) if delta_rms else raw_gm)

                mg_t: dict[int, torch.Tensor] = {}
                mdk_t: dict[int, torch.Tensor] = {}
                for lid in LOOP_MIXER_LAYERS:
                    gk_tanh = f"pass.{p}.mixer.{lid}.gamma_tanh"
                    dk_tanh = f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"
                    if gk_tanh in tensors:
                        mg_t[lid] = tensors[gk_tanh].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                    else:
                        raw_g = tensors[f"pass.{p}.mixer.{lid}.gamma"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                        mg_t[lid] = raw_g if sushi_compat else (torch.tanh(raw_g) if delta_rms else raw_g)
                    if dk_tanh in tensors:
                        mdk_t[lid] = tensors[dk_tanh].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                    else:
                        raw_opdk = tensors[f"pass.{p}.mixer.{lid}.one_plus_dkappa"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                        mdk_t[lid] = raw_opdk if sushi_compat else (1.0 + torch.tanh(raw_opdk - 1.0) if delta_rms else raw_opdk)
                passes_cpu[pass_gate_key(t_file, p)] = LoopPassGates(
                    gs_tanh=gs_t,
                    gm_tanh=gm_t,
                    mixer_gamma_tanh=mg_t,
                    mixer_one_plus_dkappa_tanh=mdk_t,
                )
        else:
            max_trained_passes = int(lc.get("max_trained_passes", meta.get("T_max", 3)))
            delta_rms = bool(lc.get("delta_rms_match", True))
            s_hat_mode = str(lc.get("s_hat_mode", "rms_match"))
            mixer_source = str(lc.get("mixer_source", "core_exit"))
            source_format = "alesha_v3" if is_alesha_v3 else "canonical_v1"

            if is_alesha_v3:
                norm_s_1p = tensors["workspace_entry.norm_s.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                norm_a_1p = tensors["workspace_entry.norm_a.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
            else:
                norm_s_1p = 1.0 + tensors["workspace_entry.norm_s.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                norm_a_1p = 1.0 + tensors["workspace_entry.norm_a.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)

            entry_a_t = tensors["workspace_entry.entry_a"].to(proj_dtype).t().contiguous()
            entry_b_t = tensors["workspace_entry.entry_b"].to(proj_dtype).t().contiguous()

            m_norm_1p = {}
            m_a_t = {}
            m_b_t = {}
            for lid in LOOP_MIXER_LAYERS:
                pfx = f"core_steps.{lid - LOOP_CORE_START}.mixer" if is_alesha_v3 else f"cross_pass_mixers.{lid}"
                raw_nw = tensors[f"{pfx}.norm.weight"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                m_norm_1p[lid] = raw_nw if is_alesha_v3 else (1.0 + raw_nw)
                m_a_t[lid] = tensors[f"{pfx}.mix_a"].to(proj_dtype).t().contiguous()
                m_b_t[lid] = tensors[f"{pfx}.mix_b"].to(proj_dtype).t().contiguous()

            max_extra = int(tensors["workspace_entry.g_state_pass"].shape[0])
            passes_cpu = {}
            for total_passes in extra_depths:
                for p in range(1, total_passes):
                    pe, re = pass_indices(
                        p, total_passes, max_extra_passes=max_extra, max_trained_passes=max_trained_passes
                    )
                    gs = (
                        tensors["workspace_entry.g_state_base"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                        + tensors["workspace_entry.g_state_pass"][pe].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                        + tensors["workspace_entry.g_state_rem"][re].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                    )
                    gm = (
                        tensors["workspace_entry.g_mix_base"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                        + tensors["workspace_entry.g_mix_pass"][pe].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                        + tensors["workspace_entry.g_mix_rem"][re].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                    )
                    gs_t = torch.tanh(gs)
                    gm_t = torch.tanh(gm) if delta_rms else gm

                    mg_t = {}
                    mdk_t = {}
                    for lid in LOOP_MIXER_LAYERS:
                        pfx = f"core_steps.{lid - LOOP_CORE_START}.mixer" if is_alesha_v3 else f"cross_pass_mixers.{lid}"
                        g_val = (
                            tensors[f"{pfx}.gamma"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                            + tensors[f"{pfx}.gamma_pass"][pe].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                            + tensors[f"{pfx}.gamma_rem"][re].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                        )
                        dk_val = (
                            tensors[f"{pfx}.delta_kappa"].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                            + tensors[f"{pfx}.dkappa_pass"][pe].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                            + tensors[f"{pfx}.dkappa_rem"][re].float().reshape(LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
                        )
                        mg_t[lid] = torch.tanh(g_val) if delta_rms else g_val
                        mdk_t[lid] = (1.0 + torch.tanh(dk_val)) if delta_rms else (1.0 + dk_val)
                    passes_cpu[pass_gate_key(total_passes, p)] = LoopPassGates(
                        gs_tanh=gs_t,
                        gm_tanh=gm_t,
                        mixer_gamma_tanh=mg_t,
                        mixer_one_plus_dkappa_tanh=mdk_t,
                    )

        if s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"unsupported loop sidecar s_hat_mode {s_hat_mode!r}")
        if mixer_source != "core_exit":
            raise ValueError(f"unsupported loop sidecar mixer_source {mixer_source!r}; expected 'core_exit'")
        if tuple(entry_a_t.shape) != (2 * LOOP_STREAM_DIM, LOOP_PROJECTION_RANK):
            raise ValueError(f"unexpected entry_a_t shape {tuple(entry_a_t.shape)}")
        if tuple(entry_b_t.shape) != (LOOP_PROJECTION_RANK, LOOP_STREAM_DIM):
            raise ValueError(f"unexpected entry_b_t shape {tuple(entry_b_t.shape)}")

        _validate_norm_one_plus(norm_s_1p, "workspace_entry.norm_s")
        _validate_norm_one_plus(norm_a_1p, "workspace_entry.norm_a")
        for lid in LOOP_MIXER_LAYERS:
            _validate_norm_one_plus(m_norm_1p[lid], f"mixer.{lid}.norm")
            if tuple(m_a_t[lid].shape) != (LOOP_STREAM_DIM, LOOP_PROJECTION_RANK):
                raise ValueError(f"unexpected mixer.{lid}.mix_a_t shape {tuple(m_a_t[lid].shape)}")
            if tuple(m_b_t[lid].shape) != (LOOP_PROJECTION_RANK, LOOP_STREAM_DIM):
                raise ValueError(f"unexpected mixer.{lid}.mix_b_t shape {tuple(m_b_t[lid].shape)}")

        # Move to persistent device storage and sum exact byte footprint.
        total_bytes = 0

        def move(t: torch.Tensor) -> torch.Tensor:
            nonlocal total_bytes
            out = _persist_tensor(t, target_device)
            total_bytes += out.numel() * out.element_size()
            return out

        d_norm_s = move(norm_s_1p)
        d_norm_a = move(norm_a_1p)
        d_entry_a = move(entry_a_t)
        d_entry_b = move(entry_b_t)
        d_m_norm = MappingProxyType({lid: move(m_norm_1p[lid]) for lid in LOOP_MIXER_LAYERS})
        d_m_a = MappingProxyType({lid: move(m_a_t[lid]) for lid in LOOP_MIXER_LAYERS})
        d_m_b = MappingProxyType({lid: move(m_b_t[lid]) for lid in LOOP_MIXER_LAYERS})
        d_passes: dict[str, LoopPassGates] = {}
        for key, pg in passes_cpu.items():
            d_passes[key] = LoopPassGates(
                gs_tanh=move(pg.gs_tanh),
                gm_tanh=move(pg.gm_tanh),
                mixer_gamma_tanh=MappingProxyType({lid: move(pg.mixer_gamma_tanh[lid]) for lid in LOOP_MIXER_LAYERS}),
                mixer_one_plus_dkappa_tanh=MappingProxyType(
                    {lid: move(pg.mixer_one_plus_dkappa_tanh[lid]) for lid in LOOP_MIXER_LAYERS}
                ),
            )

        return cls(
            norm_s_one_plus_w=d_norm_s,
            norm_a_one_plus_w=d_norm_a,
            entry_a_t=d_entry_a,
            entry_b_t=d_entry_b,
            mixer_norm_one_plus_w=d_m_norm,
            mixer_a_t=d_m_a,
            mixer_b_t=d_m_b,
            passes=MappingProxyType(d_passes),
            source_format=source_format,
            source_sha256=source_sha256,
            depths=parsed_depths,
            s_hat_mode=s_hat_mode,
            mixer_source=mixer_source,
            delta_rms_match=delta_rms,
            allocated_bytes=total_bytes,
        )


def _unweighted_rmsnorm_fp32(x: torch.Tensor, eps: float = LOOP_RMS_EPS) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)


def _rms_match_per_stream(src_f: torch.Tensor, ref_f: torch.Tensor, eps: float = LOOP_RMS_EPS) -> torch.Tensor:
    src_rms = torch.sqrt(torch.mean(src_f * src_f, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(ref_f * ref_f, dim=-1, keepdim=True) + eps)
    return src_f * (ref_rms / src_rms)


def _grouped_rmsnorm(x4_f32: torch.Tensor, one_plus_w: torch.Tensor, eps: float = LOOP_RMS_EPS) -> torch.Tensor:
    inv_rms = torch.rsqrt(torch.mean(x4_f32 * x4_f32, dim=-1, keepdim=True) + eps)
    return x4_f32 * inv_rms * one_plus_w.float()


@torch.library.custom_op("hyperflare_loop4hc::fp32_mm", mutates_args=())
def _fp32_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Direct cuBLAS/ATen FP32 GEMM bypassing Inductor max-autotune Triton search."""
    return torch.mm(a, b)


@_fp32_mm.register_fake
def _fp32_mm_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.new_empty((a.shape[0], b.shape[1]))


@torch.library.custom_op("hyperflare_loop4hc::fp32_bmm", mutates_args=())
def _fp32_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Direct cuBLAS/ATen FP32 strided-batched GEMM bypassing Inductor max-autotune."""
    return torch.bmm(a, b)


@_fp32_bmm.register_fake
def _fp32_bmm_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.new_empty((a.shape[0], a.shape[1], b.shape[2]))


def hc_workspace_entry_v3(
    anchor: torch.Tensor,
    prev_states: Sequence[torch.Tensor],
    sidecar: LoopSidecarWeights,
    total_passes: int,
    pass_idx: int,
    *,
    eps: float | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe pre-folded Loop4-HC v3.0 Depth-AttnRes ``WorkspaceEntry`` (FP32 internal)."""
    pw = sidecar.v3_pass(total_passes, pass_idx)
    eff_eps = sidecar.rms_eps if eps is None else float(eps)
    orig_dtype = anchor.dtype
    orig_shape = anchor.shape
    is_4d = orig_shape[-2:] == (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
    prefix = orig_shape[:-2] if is_4d else orig_shape[:-1]
    n_tok = math.prod(prefix) if prefix else 1
    if n_tok == 0:
        return anchor

    af = anchor.reshape(n_tok, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
    cands = [af]
    for s_k in prev_states:
        sf = s_k.reshape(n_tok, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
        cands.append(_rms_match_per_stream(sf, af, eps=eff_eps))
    num_cands = len(cands)
    cand_stack = torch.stack(cands, dim=1)  # [N, K, H, D]

    a_unit = _unweighted_rmsnorm_fp32(af, eps=eff_eps)  # [N, H, D]
    q = (
        _fp32_bmm(a_unit.transpose(0, 1).contiguous(), sidecar.entry_q_proj).transpose(0, 1)
        + pw.q_horizon_emb
    )  # [N, H, Q]
    c_unit = _unweighted_rmsnorm_fp32(cand_stack, eps=eff_eps)  # [N, K, H, D]
    k = (
        _fp32_bmm(
            c_unit.reshape(n_tok * num_cands, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).transpose(0, 1).contiguous(),
            sidecar.entry_k_proj,
        )
        .transpose(0, 1)
        .reshape(n_tok, num_cands, LOOP_HC_COUNT, sidecar.query_dim)
    )

    logits = (q.unsqueeze(1) * k).sum(dim=-1) * (1.0 / math.sqrt(sidecar.query_dim))
    logits = logits + pw.slot_biases[:num_cands]
    alpha = F.softmax(logits, dim=1)  # [N, K, H]
    s_tilde = (alpha.unsqueeze(-1) * cand_stack).sum(dim=1)  # [N, H, D]

    ns = (_unweighted_rmsnorm_fp32(s_tilde, eps=eff_eps) * sidecar.norm_s_one_plus_w).flatten(1)
    na = (_unweighted_rmsnorm_fp32(af, eps=eff_eps) * sidecar.norm_a_one_plus_w).flatten(1)
    cat_flat = torch.cat((ns, na), dim=-1)
    delta4 = _fp32_mm(_fp32_mm(cat_flat, sidecar.entry_a_t), sidecar.entry_b_t).reshape(
        n_tok, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE
    )
    delta_matched = _rms_match_per_stream(delta4, af, eps=eff_eps)

    out4 = af + pw.g_open_eff * (s_tilde - af) + pw.g_mix_eff * delta_matched
    return out4.reshape(orig_shape).to(orig_dtype)


def hc_cross_pass_mixer_v3(
    x: torch.Tensor,
    prev_taps: Sequence[torch.Tensor],
    sidecar: LoopSidecarWeights,
    layer_id: int,
    total_passes: int,
    pass_idx: int,
    *,
    eps: float | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe pre-folded Loop4-HC v3.0 Depth-AttnRes ``CrossPassMixer`` (FP32 internal)."""
    pw = sidecar.v3_pass(total_passes, pass_idx)
    eff_eps = sidecar.rms_eps if eps is None else float(eps)
    orig_dtype = x.dtype
    orig_shape = x.shape
    is_4d = orig_shape[-2:] == (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
    prefix = orig_shape[:-2] if is_4d else orig_shape[:-1]
    n_tok = math.prod(prefix) if prefix else 1
    if n_tok == 0:
        return x

    xf = x.reshape(n_tok, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
    cands = [xf]
    for m_k in prev_taps:
        mf = m_k.reshape(n_tok, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
        cands.append(_rms_match_per_stream(mf, xf, eps=eff_eps))
    num_cands = len(cands)
    cand_stack = torch.stack(cands, dim=1)  # [N, K, H, D]

    x_unit = _unweighted_rmsnorm_fp32(xf, eps=eff_eps)  # [N, H, D]
    q = (
        _fp32_bmm(x_unit.transpose(0, 1).contiguous(), sidecar.mixer_q_proj[layer_id]).transpose(0, 1)
        + pw.mixer_q_horizon_emb[layer_id]
    )  # [N, H, Q]
    c_unit = _unweighted_rmsnorm_fp32(cand_stack, eps=eff_eps)  # [N, K, H, D]
    k = (
        _fp32_bmm(
            c_unit.reshape(n_tok * num_cands, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).transpose(0, 1).contiguous(),
            sidecar.mixer_k_proj[layer_id],
        )
        .transpose(0, 1)
        .reshape(n_tok, num_cands, LOOP_HC_COUNT, sidecar.query_dim)
    )

    logits = (q.unsqueeze(1) * k).sum(dim=-1) * (1.0 / math.sqrt(sidecar.query_dim))
    logits = logits + pw.mixer_slot_biases[layer_id][:num_cands]
    alpha = F.softmax(logits, dim=1)  # [N, K, H]
    m_tilde = (alpha.unsqueeze(-1) * cand_stack).sum(dim=1)  # [N, H, D]

    u_flat = (_unweighted_rmsnorm_fp32(m_tilde, eps=eff_eps) * sidecar.mixer_norm_one_plus_w[layer_id]).flatten(1)
    delta4 = _fp32_mm(_fp32_mm(u_flat, sidecar.mixer_a_t[layer_id]), sidecar.mixer_b_t[layer_id]).reshape(
        n_tok, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE
    )
    delta_matched = _rms_match_per_stream(delta4, xf, eps=eff_eps)

    out4 = xf + pw.mixer_g_state_eff[layer_id] * (m_tilde - xf) + pw.mixer_gamma_eff[layer_id] * delta_matched
    return out4.reshape(orig_shape).to(orig_dtype)


def hc_workspace_entry(
    anchor: torch.Tensor,
    s_prev: torch.Tensor,
    sidecar: LoopSidecarWeights,
    total_passes: int,
    pass_idx: int,
    *,
    eps: float = LOOP_RMS_EPS,
) -> torch.Tensor:
    """CUDA-graph-safe Open-Channel v4 ``HCWorkspaceEntry`` on ``[..., 8192]`` or ``[..., 4, 2048]``."""
    gates = sidecar.gates(total_passes, pass_idx)
    orig_dtype = anchor.dtype
    orig_shape = anchor.shape
    is_4d = orig_shape[-2:] == (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
    prefix = orig_shape[:-2] if is_4d else orig_shape[:-1]

    af = anchor.reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
    sf = s_prev.reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()

    ns = _grouped_rmsnorm(sf, sidecar.norm_s_one_plus_w, eps=eps)
    na = _grouped_rmsnorm(af, sidecar.norm_a_one_plus_w, eps=eps)

    if sidecar.s_hat_mode == "rms_match":
        s_hat = _rms_match_per_stream(ns, af, eps=eps)
    else:
        s_hat = ns * torch.sqrt(torch.mean(af * af, dim=-1, keepdim=True) + eps)

    cat_flat = torch.cat((ns.flatten(-2), na.flatten(-2)), dim=-1)
    cat_in = cat_flat.to(sidecar.entry_a_t.dtype)
    delta4 = ((cat_in @ sidecar.entry_a_t) @ sidecar.entry_b_t).float().reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)

    if sidecar.delta_rms_match:
        delta4 = _rms_match_per_stream(delta4, af, eps=eps)

    out4 = af + gates.gs_tanh.float() * (s_hat - af) + gates.gm_tanh.float() * delta4
    return out4.reshape(orig_shape).to(orig_dtype)


def hc_cross_pass_mixer(
    x: torch.Tensor,
    m_prev: torch.Tensor,
    sidecar: LoopSidecarWeights,
    layer_id: int,
    total_passes: int,
    pass_idx: int,
    *,
    eps: float = LOOP_RMS_EPS,
) -> torch.Tensor:
    """CUDA-graph-safe Open-Channel v4 ``HCCrossPassMixer`` before QSA layer ``layer_id``."""
    gates = sidecar.gates(total_passes, pass_idx)
    orig_dtype = x.dtype
    orig_shape = x.shape
    is_4d = orig_shape[-2:] == (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
    prefix = orig_shape[:-2] if is_4d else orig_shape[:-1]

    m4 = m_prev.reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
    x4 = x.reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()

    u_flat = _grouped_rmsnorm(m4, sidecar.mixer_norm_one_plus_w[layer_id], eps=eps).flatten(-2)
    mix_a_t = sidecar.mixer_a_t[layer_id]
    mix_b_t = sidecar.mixer_b_t[layer_id]
    delta4 = ((u_flat.to(mix_a_t.dtype) @ mix_a_t) @ mix_b_t).float().reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)

    if sidecar.delta_rms_match:
        delta4 = _rms_match_per_stream(delta4, x4, eps=eps)

    out4 = gates.mixer_one_plus_dkappa_tanh[layer_id].float() * x4 + gates.mixer_gamma_tanh[layer_id].float() * delta4
    return out4.reshape(orig_shape).to(orig_dtype)


def loop_cd_hidden(
    s_final: torch.Tensor,
    s_ref: torch.Tensor,
    omega: float | torch.Tensor,
    *,
    request_ids: torch.Tensor | None = None,
    rms_match_enabled: bool = True,
    rms_mode: str = "per_stream",
    eps: float = LOOP_RMS_EPS,
) -> torch.Tensor:
    """Branchless CUDA-graph-safe ``LoopCD-Hidden`` extrapolation right before Coda ``L28``.

    When ``omega`` is a 1-D FP32 per-submission-row tensor (bound via ``CoreParameter``) and
    ``request_ids`` maps each packed token to its submission row (or ``-1`` for padding),
    tokens with ``omega == 0.0`` (or ``request_ids < 0``) return ``s_final`` bit-identically.
    """
    if rms_mode not in ("per_stream", "global"):
        raise ValueError(f"unsupported LoopCD rms_mode {rms_mode!r}")

    if not isinstance(omega, torch.Tensor):
        omega_f = float(omega)
        if omega_f == 0.0:
            return s_final
        orig_dtype = s_final.dtype
        orig_shape = s_final.shape
        is_4d = orig_shape[-2:] == (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
        prefix = orig_shape[:-2] if is_4d else orig_shape[:-1]
        if rms_mode == "global":
            mf = s_final.reshape(*prefix, LOOP_STREAM_DIM).float()
            rf = s_ref.reshape(*prefix, LOOP_STREAM_DIM).float()
        else:
            mf = s_final.reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
            rf = s_ref.reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
        ext = mf + omega_f * (mf - rf)
        if rms_match_enabled:
            ext = _rms_match_per_stream(ext, mf, eps=eps)
        return ext.reshape(orig_shape).to(orig_dtype)

    orig_dtype = s_final.dtype
    orig_shape = s_final.shape
    is_4d = orig_shape[-2:] == (LOOP_HC_COUNT, LOOP_HIDDEN_SIZE)
    prefix = orig_shape[:-2] if is_4d else orig_shape[:-1]

    if request_ids is not None:
        safe_req = request_ids.long().clamp(0, omega.shape[0] - 1)
        omega_tok = torch.where(request_ids >= 0, omega[safe_req].float(), 0.0)
    else:
        omega_tok = omega.float()

    if rms_mode == "global":
        mf = s_final.reshape(*prefix, LOOP_STREAM_DIM).float()
        rf = s_ref.reshape(*prefix, LOOP_STREAM_DIM).float()
        w_view = omega_tok.reshape(*prefix, 1)
    else:
        mf = s_final.reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
        rf = s_ref.reshape(*prefix, LOOP_HC_COUNT, LOOP_HIDDEN_SIZE).float()
        w_view = omega_tok.reshape(*prefix, 1, 1)

    ext = mf + w_view * (mf - rf)
    if rms_match_enabled:
        ext = _rms_match_per_stream(ext, mf, eps=eps)
    out = ext.reshape(orig_shape).to(orig_dtype)
    zero_mask = (omega_tok == 0.0).reshape(*prefix, *([1] * (len(orig_shape) - len(prefix))))
    return torch.where(zero_mask, s_final, out)


def _layer_index_from_tensor_name(name: str) -> int | None:
    prefix = f"{TEXT_PREFIX}.layers."
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix):]
    head, sep, _ = rest.partition(".")
    if not sep or not head.isdigit():
        return None
    return int(head)


def manifest_decode_weight_bytes(manifest) -> tuple[int, int]:
    """Return ``(base_decode_weight_bytes, core_pass_decode_weight_bytes)`` for one T=1 decode step.

    Follows Ignition's ``decode_weight_bytes`` definition: dense text-decoder weights plus
    the active routed experts (``num_experts_per_tok / num_experts``) read for one token across
    every TP rank at their stored precision (excluding vision, MTP, host-resident PLE tables,
    and counting one embedding row rather than the full ``embed_tokens`` table).

    ``core_pass_decode_weight_bytes`` is the exact active weight footprint of the repeated
    core layers ``[LOOP_CORE_START, LOOP_CORE_END)`` so looped variants scale by true repeated
    core bytes rather than over-counting once-per-step ``lm_head`` or non-uniform prelude layers.
    """
    geometry = manifest.geometry
    dense_bytes = 0
    core_dense_bytes = 0
    expert_bytes = 0
    core_expert_bytes = 0
    embed_name = f"{TEXT_PREFIX}.embed_tokens.weight"
    for name, tensor in manifest.tensors.items():
        component = tensor.component
        if component == "decoder_other":
            if name == embed_name:
                dense_bytes += tensor.nbytes // max(1, geometry.vocab_size)
                continue
            dense_bytes += tensor.nbytes
            lid = _layer_index_from_tensor_name(name)
            if lid is not None and LOOP_CORE_START <= lid < LOOP_CORE_END:
                core_dense_bytes += tensor.nbytes
        elif component == "decoder_experts":
            expert_bytes += tensor.nbytes
            lid = _layer_index_from_tensor_name(name)
            if lid is not None and LOOP_CORE_START <= lid < LOOP_CORE_END:
                core_expert_bytes += tensor.nbytes
    active_expert_bytes = (expert_bytes * geometry.num_experts_per_tok) // max(1, geometry.num_experts)
    core_active_expert_bytes = (core_expert_bytes * geometry.num_experts_per_tok) // max(1, geometry.num_experts)
    return dense_bytes + active_expert_bytes, core_dense_bytes + core_active_expert_bytes


def build_loop_model_variants(
    base_model_name: str,
    depths: tuple[int, ...],
    *,
    loop_cd_enabled: bool = True,
    loop_cd_variants: bool | None = None,
    steering_enabled: bool = False,
    steering_sidecar_bytes: int = 0,
    base_decode_weight_bytes: int = 0,
    core_pass_decode_weight_bytes: int | None = None,
    sidecar_bytes: int = LOOP_SIDECAR_WEIGHT_BYTES,
) -> list[dict]:
    """Build ``server_config['model_variants']`` entries matching Ignition/Helios contract.

    When ``steering_enabled`` is False (loop-only):
      - With ``loop_cd_variants=True`` (default): emits stock + per-depth ``-Looped-T{d}``
        (and ``-Looped-T{d}-CD`` when ``loop_cd_enabled``).
      - With ``loop_cd_variants=False``: omits ``-CD`` variants and uses ``-Looped`` (with
        ``-Looped-T{d}`` alias) when a single looped depth is configured.

    When ``steering_enabled`` is True (unified Looped + WARMIND):
      - Emits the clean selectable models sharing one core:
        1. ``{base}`` (``steering_scale=0.0``)
        2. ``{base}-Looped`` (alias ``-Looped-T{d}`` when single depth; else ``-Looped-T{d}``)
        3. ``{base}-WARMIND`` (``steering_scale=1.0``)
        4. ``{base}-WARMIND-Looped`` (alias ``-WARMIND-Looped-T{d}`` when single depth; else ``-WARMIND-Looped-T{d}``)
      - Suppresses extra ``-CD`` entries by default while keeping ``loop_cd_omega`` available
        as a per-request core parameter (pass ``loop_cd_variants=True`` to also emit ``-CD``).
    """
    parsed = parse_loop_depths(depths)
    if core_pass_decode_weight_bytes is not None and core_pass_decode_weight_bytes <= 0:
        raise ValueError("core_pass_decode_weight_bytes must be a positive integer when provided")
    if steering_sidecar_bytes < 0:
        raise ValueError("steering_sidecar_bytes must be non-negative")

    def _dwb(depth: int, *, steered: bool) -> int | None:
        if base_decode_weight_bytes <= 0:
            return None
        if core_pass_decode_weight_bytes is not None:
            total = base_decode_weight_bytes + (depth - 1) * (core_pass_decode_weight_bytes + sidecar_bytes)
        else:
            total = (base_decode_weight_bytes * (40 + (depth - 1) * 16)) // 40 + (depth - 1) * sidecar_bytes
        if steered:
            total += steering_sidecar_bytes
        return total

    extra_depths = tuple(d for d in parsed if d >= 2)
    sole_looped = len(extra_depths) == 1
    emit_cd = (not steering_enabled) if loop_cd_variants is None else bool(loop_cd_variants)
    emit_cd = bool(emit_cd and loop_cd_enabled)

    variants: list[dict] = []
    if not steering_enabled:
        for depth in parsed:
            graph_variant = graph_variant_for_depth(depth)
            dwb = _dwb(depth, steered=False)
            if depth == 1:
                variants.append(_contract.model_variant(base_model_name, "", decode_weight_bytes=dwb))
                continue
            if not emit_cd and sole_looped:
                model_name = f"{base_model_name}-Looped"
                aliases = (f"{base_model_name}-Looped-T{depth}",)
            else:
                model_name = f"{base_model_name}-Looped-T{depth}"
                aliases = ()
            defaults = {LOOP_CD_OMEGA_PARAM: 0.0} if (loop_cd_enabled and not emit_cd) else None
            variants.append(
                _contract.model_variant(
                    model_name,
                    graph_variant,
                    aliases=aliases,
                    decode_weight_bytes=dwb,
                    default_core_parameters=defaults,
                )
            )
            if emit_cd:
                cd_omega = LOOP_CD_DEFAULT_OMEGA_BY_DEPTH.get(depth, LOOP_CD_FALLBACK_OMEGA)
                variants.append(
                    _contract.model_variant(
                        f"{model_name}-CD",
                        graph_variant,
                        decode_weight_bytes=dwb,
                        default_core_parameters={LOOP_CD_OMEGA_PARAM: cd_omega},
                    )
                )
        return variants

    for steered, stem in ((False, base_model_name), (True, f"{base_model_name}-WARMIND")):
        scale = 1.0 if steered else 0.0
        if 1 in parsed:
            variants.append(
                _contract.model_variant(
                    stem,
                    "",
                    decode_weight_bytes=_dwb(1, steered=steered),
                    default_core_parameters={STEERING_PARAMETER: scale},
                )
            )
        for depth in extra_depths:
            graph_variant = graph_variant_for_depth(depth)
            dwb = _dwb(depth, steered=steered)
            if sole_looped:
                model_name = f"{stem}-Looped"
                aliases = (f"{stem}-Looped-T{depth}",)
            else:
                model_name = f"{stem}-Looped-T{depth}"
                aliases = ()
            defaults: dict[str, float] = {STEERING_PARAMETER: scale}
            if loop_cd_enabled:
                defaults[LOOP_CD_OMEGA_PARAM] = 0.0
            variants.append(
                _contract.model_variant(
                    model_name,
                    graph_variant,
                    aliases=aliases,
                    decode_weight_bytes=dwb,
                    default_core_parameters=defaults,
                )
            )
            if emit_cd:
                cd_omega = LOOP_CD_DEFAULT_OMEGA_BY_DEPTH.get(depth, LOOP_CD_FALLBACK_OMEGA)
                cd_defaults = {STEERING_PARAMETER: scale, LOOP_CD_OMEGA_PARAM: cd_omega}
                variants.append(
                    _contract.model_variant(
                        f"{model_name}-CD",
                        graph_variant,
                        decode_weight_bytes=dwb,
                        default_core_parameters=cd_defaults,
                    )
                )
    return variants


def build_photon_model_variants(
    base_variants: Sequence[dict],
    *,
    photon_mode: PhotonMode,
    photon_sidecar_bytes: int = 0,
) -> list[dict]:
    """Augment unified OpenAI model variants with selectable Flare-PHOTON variants.

    Stock variants explicitly bind ``photon_mode = 0.0`` (guaranteed 0-ULP bypass);
    each primary stem (Official, Looped, WARMIND, WARMIND-Looped) gets a companion
    ``<name>-Photon`` variant:
      - ``T=1`` variants (``graph_variant == ""``) keep all 10 QSA layers 1:1 exact,
        so when ``photon_mode`` is ``HYBRID_KV`` or ``FULL`` in a unified T=1+T=3
        deployment, ``T=1`` ``-Photon`` variants truthfully bind ``PhotonMode.INDEX``
        (``1.0``, BVH indexer only) rather than falsely declaring HybridDiag far-KV.
      - Looped ``T>=2`` variants (``graph_variant != ""``) bind ``float(photon_mode)``
        and include any loaded ``photon_sidecar_bytes`` in ``decode_weight_bytes``.
    """
    if photon_mode == PhotonMode.OFF:
        return [dict(v) for v in base_variants]
    out: list[dict] = []
    for variant in base_variants:
        base_defaults = dict(variant.get("default_core_parameters") or {})
        stock_defaults = {**base_defaults, PHOTON_PARAMETER: float(PhotonMode.OFF)}
        out.append({**variant, "default_core_parameters": stock_defaults})

        model_name = str(variant["model_name"])
        if model_name.endswith("-CD"):
            continue
        is_looped_variant = bool(str(variant.get("graph_variant") or ""))
        effective_mode = (
            photon_mode
            if is_looped_variant or photon_mode == PhotonMode.INDEX
            else PhotonMode.INDEX
        )
        photon_defaults = {**base_defaults, PHOTON_PARAMETER: float(effective_mode)}
        photon_aliases = tuple(f"{alias}-Photon" for alias in (variant.get("aliases") or ()))
        photon_entry = {
            **variant,
            "model_name": f"{model_name}-Photon",
            "default_core_parameters": photon_defaults,
        }
        if is_looped_variant and photon_sidecar_bytes > 0 and photon_entry.get("decode_weight_bytes"):
            photon_entry["decode_weight_bytes"] = int(photon_entry["decode_weight_bytes"]) + int(photon_sidecar_bytes)
        if photon_aliases:
            photon_entry["aliases"] = list(photon_aliases)
        else:
            photon_entry.pop("aliases", None)
        out.append(photon_entry)
    return out


__all__ = [
    "LOOP4HC_V30_QUERY_DIM",
    "LOOP4HC_V30_SIDECAR_WEIGHT_BYTES",
    "LOOP_CD_DEFAULT_OMEGA_BY_DEPTH",
    "LOOP_CD_FALLBACK_OMEGA",
    "LOOP_CD_OMEGA_MAX",
    "LOOP_CD_OMEGA_PARAM",
    "LOOP_CORE_END",
    "LOOP_CORE_START",
    "LOOP_HC_COUNT",
    "LOOP_HIDDEN_SIZE",
    "LOOP_MIXER_LAYERS",
    "LOOP_PROJECTION_RANK",
    "LOOP_RMS_EPS",
    "LOOP_SIDECAR_WEIGHT_BYTES",
    "LOOP_STREAM_DIM",
    "Loop4HCPassWeights",
    "LoopPassGates",
    "LoopSidecarWeights",
    "active_gdn_layers",
    "active_qsa_layers",
    "build_loop_model_variants",
    "build_photon_model_variants",
    "cache_buffer_prefix",
    "clamp_pass_slot",
    "core_gdn_layers",
    "core_qsa_layers",
    "gdn_region_prefix",
    "graph_variant_for_depth",
    "hc_cross_pass_mixer",
    "hc_cross_pass_mixer_v3",
    "hc_workspace_entry",
    "hc_workspace_entry_v3",
    "kv_storage_prefix",
    "loop_cd_hidden",
    "manifest_decode_weight_bytes",
    "parse_loop_depths",
    "pass_gate_key",
    "pass_indices",
    "qsa_region_prefix",
    "split_virtual_layer_id",
    "virtual_layer_id",
]
