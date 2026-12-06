# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact lossless TP-sharded loader for TensorFold TFQ5 (3.0 bpw) Ergo checkpoints.

Supports:
  - All-VRAM placement (when ``vram_slots >= num_experts``, e.g. 2-box PP2xTP8 or synthetic tests)
  - Single-box In-Graph GPU LRU + 2 MiB-aligned NUMA-local ``MappedHost`` placement
    (via ``PackedHostWeights`` on ``CoreStorage``) with zero-copy Host overflow for large prefill!
"""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ignition.preparation.packed_host_weights import PackedHostWeights
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

MAGIC_PWV5 = 0x35565750
MAGIC_TFP5 = 0x35504654
FORMAT_VER = 5
RATE_X2 = 6
BLK_WORDS = 64 * 4 * RATE_X2  # 1536 uint32 words = 6144 bytes per 128x128 super-block

_TFP5_HDR_STRUCT = struct.Struct("<IIIIQQQQQQ")
_TFP5_META_STRUCT = struct.Struct("<56sIIIIIIIIIfQQQQ")
assert _TFP5_HDR_STRUCT.size == 64
assert _TFP5_META_STRUCT.size == 128


def is_tfq5_snapshot(snapshot: str | Path) -> bool:
    root = Path(snapshot)
    return (root / "pw_v5_tables.bin").is_file() and (
        (root / "moe_L01.tffp5").is_file() or (root / "moe_L00.tffp5").is_file()
    )


def is_ep8_parallax_lfu_enabled() -> bool:
    """Wave-7C/v7 Async Exact-32 TinyLFU + rotating spare slot decode cache."""
    return os.environ.get("FLARE_ERGO_EP8_PARALLAX_LFU", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def is_ep8_d2d_install_enabled() -> bool:
    """Wave-7C/v7 Zero-PCIe End-of-Prefill D2D working-set install (default on when Parallax LFU on)."""
    raw = os.environ.get("FLARE_ERGO_EP8_D2D_INSTALL", "").strip().lower()
    if raw == "":
        return is_ep8_parallax_lfu_enabled()
    return raw in ("1", "true", "yes", "on")


def resolve_ep8_k_spare(max_slots: int) -> int:
    """Rotating spare slots reserved inside [0..eff_slots-1] for async Parallax LFU decode."""
    if not is_ep8_parallax_lfu_enabled() or max_slots < 2:
        return 0
    raw = os.environ.get("FLARE_ERGO_EP8_K_SPARE", "1").strip()
    val = int(raw) if raw else 1
    return max(0, min(val, max_slots - 1))


def prefer_elastic_tfq5_min_slots(
    *, num_experts: int, max_slots: int, is_ep8: bool = False, is_ep2tp4: bool = False
) -> int | None:
    """Opt-in Wave-8 VMM-aliased elastic GPU LRU expert cache (``FLARE_ERGO_ELASTIC_LRU=1``).

    For TP8 (3 MiB/slot): default ``min_slots=64``, quantum 8 (24 MiB/L = 12 x 2 MiB VMM granules).
    For EP8 (24 MiB/slot): default ``min_slots=8``, quantum 1 (24 MiB/L = 12 x 2 MiB VMM granules).
    """
    raw = os.environ.get("FLARE_ERGO_ELASTIC_LRU", "").strip().lower()
    if raw in ("", "0", "false", "off", "no"):
        return None
    if raw not in ("1", "true", "on", "yes"):
        raise ValueError(f"FLARE_ERGO_ELASTIC_LRU must be 0 or 1, got {raw!r}")
    if max_slots > num_experts:
        raise ValueError(f"Ergo elastic max_slots={max_slots} exceeds num_experts={num_experts}")
    if max_slots >= num_experts:
        return None
    raw_min = os.environ.get("FLARE_ELASTIC_MIN_SLOTS", "").strip()
    if is_ep8:
        min_slots = int(raw_min) if raw_min else min(8, max(1, max_slots - 1))
        if not 1 <= min_slots < max_slots:
            raise ValueError(
                f"Ergo EP8 elastic min_slots={min_slots} must be in [1, {max_slots})"
            )
        return min_slots
    if is_ep2tp4:
        # EP2xTP4: 6 MiB/slot -> quantum 4 slots = 24 MiB/L/band (exact 12 x 2 MiB VMM granules, 16 bands for S=96<->32!)
        min_slots = int(raw_min) if raw_min else min(32, max(4, max_slots - 4))
        if not 4 <= min_slots < max_slots or min_slots % 4 != 0 or (max_slots - min_slots) % 4 != 0:
            raise ValueError(
                f"Ergo EP2xTP4 elastic min_slots={min_slots} must be a multiple of 4 in [4, {max_slots}) "
                f"with (max_slots - min_slots) % 4 == 0"
            )
        return min_slots
    min_slots = int(raw_min) if raw_min else 64
    if not 8 <= min_slots < max_slots or min_slots % 8 != 0 or (max_slots - min_slots) % 8 != 0:
        raise ValueError(
            f"Ergo TP8 elastic min_slots={min_slots} must be a multiple of 8 in [8, {max_slots}) "
            f"with (max_slots - min_slots) % 8 == 0"
        )
    return min_slots


def resolve_tfq5_vram_slots(
    *,
    num_experts: int,
    num_moe_layers: int,
    hidden: int,
    local_inter: int,
    device: torch.device,
    has_draft: bool = False,
) -> int:
    """Resolve per-layer VRAM expert cache slots (1..num_experts).

    Honors ``FLARE_ERGO_TFQ5_VRAM_SLOTS`` when set; otherwise picks all-VRAM when
    all MoE slabs fit comfortably beside non-MoE weights + KV headroom, or picks
    the largest 16-expert multiple leaving >= 7.0 GiB/GPU for live KV cache.
    """
    env_val = os.environ.get("FLARE_ERGO_TFQ5_VRAM_SLOTS")
    if env_val is not None and env_val.strip():
        slots = int(env_val.strip())
        if not 1 <= slots <= num_experts:
            raise ValueError(
                f"FLARE_ERGO_TFQ5_VRAM_SLOTS={slots} must be in [1, {num_experts}]"
            )
        return slots

    slab_bytes = 2 * (local_inter // 128) * (hidden // 128) * BLK_WORDS * 4
    total_moe_bytes = num_moe_layers * num_experts * slab_bytes
    total_vram = int(torch.cuda.get_device_properties(device).total_memory)
    # Non-MoE (6.7 GiB BF16/FP32) + TFQ5 metadata (0.54 GiB) + optional DSpark (1.0 GiB) + runtime/graphs (2.8 GiB)
    fixed_reserve = (11 << 30) if has_draft else (10 << 30)
    kv_target = 7 << 30
    if total_moe_bytes + fixed_reserve + kv_target <= total_vram:
        return num_experts
    if num_moe_layers <= 4 and total_moe_bytes + (4 << 30) <= total_vram:
        return num_experts
    avail = max(total_vram - fixed_reserve - kv_target, 0)
    per_slot_all_layers = num_moe_layers * slab_bytes
    raw_slots = avail // per_slot_all_layers
    # Align down to 16-expert Elastic VMM super-blocks (48 MiB/layer = 24 x 2 MiB VMM granules)
    slots = max(16, min(num_experts, (raw_slots // 16) * 16))
    return int(slots)


def load_tfq5_lut_fp16(snapshot: str | Path, device: torch.device) -> torch.Tensor:
    path = Path(snapshot) / "pw_v5_tables.bin"
    raw = path.read_bytes()
    if len(raw) != 16384:
        raise ValueError(f"{path}: expected 16384 bytes, got {len(raw)}")
    magic, ver, lut_size = struct.unpack_from("<III", raw, 0)
    if magic != MAGIC_PWV5 or ver != FORMAT_VER or lut_size != 2048:
        raise ValueError(f"{path}: invalid PWV5 header (magic={magic:#x}, ver={ver}, lut={lut_size})")
    lut_np = np.frombuffer(raw, dtype=np.int16, count=2048, offset=64).copy()
    lut = persistent_copy(torch.from_numpy(lut_np).to(device=device))
    record_numeric_tensor(lut)
    return lut


@weight_container((
    "vram_w_packed",
    "host_w_packed",
    "sc_up",
    "sc_dn",
    "su_up",
    "sv_up",
    "su_dn",
    "sv_dn",
    "lut_fp16",
    "expert_to_slot",
    "slot_to_expert",
    "slot_stamp",
    "lru_clock",
    "active_slots",
))
@dataclass(frozen=True)
class Tfq5RoutedExpertsWeights:
    num_experts: int
    max_slots: int
    hidden: int
    local_inter: int
    vram_w_packed: torch.Tensor
    host_w_packed: torch.Tensor | None
    sc_up: torch.Tensor
    sc_dn: torch.Tensor
    su_up: torch.Tensor
    sv_up: torch.Tensor
    su_dn: torch.Tensor
    sv_dn: torch.Tensor
    lut_fp16: torch.Tensor
    expert_to_slot: torch.Tensor | None
    slot_to_expert: torch.Tensor | None
    slot_stamp: torch.Tensor | None
    lru_clock: torch.Tensor | None
    active_slots: torch.Tensor | None

    def reset_lru_for_export(self) -> None:
        """Reset GPU LRU metadata to cold-boot ``-1 / 0`` state before export (pairs with zero-elided VRAM slots)."""
        if self.host_w_packed is None or self.expert_to_slot is None:
            return
        self.expert_to_slot.fill_(-1)
        self.slot_to_expert.fill_(-1)
        self.slot_stamp.zero_()
        self.lru_clock.zero_()
        self.active_slots.fill_(self.max_slots)


def _alloc_host_mapped_cpu(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Eager fallback (no CoreStorage): CUDA pinned+mapped host tensor accessible from device."""
    return torch.empty(shape, dtype=dtype, pin_memory=True)


def load_tfq5_layer_experts(
    *,
    snapshot: str | Path,
    layer: int,
    num_experts: int,
    hidden: int,
    inter: int,
    first: int,
    last: int,
    lut_fp16: torch.Tensor,
    device: torch.device,
    vram_slots: int,
    host_arena: PackedHostWeights | None = None,
    vram_cache_pool=None,
    core_storage=None,
    elastic_min_slots: int | None = None,
) -> Tfq5RoutedExpertsWeights:
    """Load exact TP-sharded TFQ5 experts for ``layer`` from ``moe_L{layer:02d}.tffp5``."""
    local_inter = last - first
    if hidden % 128 or inter % 128 or local_inter % 128 or first % 128:
        raise ValueError(
            f"TFQ5 requires 128-aligned hidden/inter/shard, got H={hidden} I={inter} [{first}:{last})"
        )

    n_br_up = local_inter // 128
    n_bc_up = hidden // 128
    n_br_dn = hidden // 128
    n_bc_dn = local_inter // 128
    full_nbc_dn = inter // 128
    br_start = first // 128

    up_words = n_br_up * n_bc_up * BLK_WORDS
    dn_words = n_br_dn * n_bc_dn * BLK_WORDS
    assert up_words == dn_words
    slab_words = up_words + dn_words

    shard_path = Path(snapshot) / f"moe_L{layer:02d}.tffp5"
    if not shard_path.is_file():
        raise FileNotFoundError(f"missing TFQ5 MoE shard: {shard_path}")

    with open(shard_path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            (
                magic,
                ver,
                num_tensors,
                _flags,
                off_meta,
                off_scales,
                off_susv,
                off_weights,
                total_scale_halfs,
                total_weight_words,
            ) = _TFP5_HDR_STRUCT.unpack_from(mm, 0)
            if magic != MAGIC_TFP5 or ver != FORMAT_VER:
                raise ValueError(f"{shard_path}: invalid TFP5 header (magic={magic:#x}, ver={ver})")

            metas: dict[str, tuple] = {}
            for i in range(num_tensors):
                rec = _TFP5_META_STRUCT.unpack_from(mm, off_meta + i * 128)
                name = rec[0].split(b"\x00", 1)[0].decode("ascii")
                metas[name] = rec

            # Zero-copy numpy views over mmap
            all_words = np.frombuffer(mm, dtype=np.int32, count=total_weight_words, offset=off_weights)
            all_scales = np.frombuffer(mm, dtype=np.float16, count=total_scale_halfs, offset=off_scales)
            susv_bytes = off_weights - off_susv
            all_susv = np.frombuffer(mm, dtype=np.float16, count=susv_bytes // 2, offset=off_susv)

            use_lru = vram_slots < num_experts

            # Allocate packed weight target directly in PackedHostWeights when using LRU + CoreStorage
            host_view = None
            host_device_view = None
            if use_lru:
                if host_arena is not None:
                    host_view, host_device_view = host_arena.allocate(
                        (num_experts, slab_words), torch.int32, alignment=4096
                    )
                    w_packed_np = host_view.numpy()
                else:
                    host_view = _alloc_host_mapped_cpu((num_experts, slab_words), torch.int32)
                    host_device_view = host_view
                    w_packed_np = host_view.numpy()
            else:
                w_packed_np = np.empty((num_experts, slab_words), dtype=np.int32)

            sc_up_np = np.empty((num_experts, n_br_up, n_bc_up), dtype=np.float16)
            sc_dn_np = np.empty((num_experts, n_br_dn, n_bc_dn), dtype=np.float16)
            su_up_np = np.empty((num_experts, hidden), dtype=np.float16)
            sv_up_np = np.empty((num_experts, local_inter), dtype=np.float16)
            su_dn_np = np.empty((num_experts, local_inter), dtype=np.float16)
            sv_dn_np = np.empty((num_experts, hidden), dtype=np.float16)

            for e in range(num_experts):
                mu = metas[f"e{e:03d}.up"]
                md = metas[f"e{e:03d}.down"]
                u_R, u_C, _, _, u_rate, _, u_sc_off, u_su_off, u_sv_off, _, u_w_off, _, _, _ = mu[1:]
                d_R, d_C, _, _, d_rate, _, d_sc_off, d_su_off, d_sv_off, _, d_w_off, _, _, _ = md[1:]
                if u_R != inter or u_C != hidden or d_R != hidden or d_C != inter:
                    raise ValueError(f"{shard_path} e{e:03d}: shape mismatch up=({u_R},{u_C}) down=({d_R},{d_C})")
                if u_rate != RATE_X2 or d_rate != RATE_X2:
                    raise ValueError(f"{shard_path} e{e:03d}: expected rate_x2={RATE_X2}, got {u_rate}/{d_rate}")

                # Up: exact contiguous row super-blocks [br_start .. br_start + n_br_up)
                u_w0 = u_w_off + br_start * n_bc_up * BLK_WORDS
                w_packed_np[e, :up_words] = all_words[u_w0 : u_w0 + up_words]
                u_sc0 = u_sc_off + br_start * n_bc_up
                sc_up_np[e] = all_scales[u_sc0 : u_sc0 + n_br_up * n_bc_up].reshape(n_br_up, n_bc_up)
                su_up_np[e] = all_susv[u_su_off : u_su_off + hidden]
                sv_up_np[e] = all_susv[u_sv_off + first : u_sv_off + last]

                # Down: exact column super-blocks [br_start .. br_start + n_bc_dn) for every br in 0..n_br_dn-1
                d_full_w = all_words[d_w_off : d_w_off + n_br_dn * full_nbc_dn * BLK_WORDS].reshape(
                    n_br_dn, full_nbc_dn, BLK_WORDS
                )
                w_packed_np[e, up_words:] = d_full_w[:, br_start : br_start + n_bc_dn, :].reshape(-1)
                d_full_sc = all_scales[d_sc_off : d_sc_off + n_br_dn * full_nbc_dn].reshape(n_br_dn, full_nbc_dn)
                sc_dn_np[e] = d_full_sc[:, br_start : br_start + n_bc_dn]
                su_dn_np[e] = all_susv[d_su_off + first : d_su_off + last]
                sv_dn_np[e] = all_susv[d_sv_off : d_sv_off + hidden]
                del d_full_w, d_full_sc
        finally:
            all_words = all_scales = all_susv = None
            mm.close()

    # Stage small per-expert metadata permanently in VRAM (indexed by expert_id: 0.54 GiB/GPU across 63L)
    sc_up = persistent_copy(torch.from_numpy(sc_up_np).to(device=device))
    sc_dn = persistent_copy(torch.from_numpy(sc_dn_np).to(device=device))
    su_up = persistent_copy(torch.from_numpy(su_up_np).to(device=device))
    sv_up = persistent_copy(torch.from_numpy(sv_up_np).to(device=device))
    su_dn = persistent_copy(torch.from_numpy(su_dn_np).to(device=device))
    sv_dn = persistent_copy(torch.from_numpy(sv_dn_np).to(device=device))
    for t in (sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn):
        record_numeric_tensor(t)

    if not use_lru:
        vram_w_packed = persistent_empty((num_experts, slab_words), dtype=torch.int32, device=device)
        vram_w_packed.copy_(torch.from_numpy(w_packed_np), non_blocking=False)
        record_numeric_tensor(vram_w_packed)
        return Tfq5RoutedExpertsWeights(
            num_experts=num_experts,
            max_slots=num_experts,
            hidden=hidden,
            local_inter=local_inter,
            vram_w_packed=vram_w_packed,
            host_w_packed=None,
            sc_up=sc_up,
            sc_dn=sc_dn,
            su_up=su_up,
            sv_up=sv_up,
            su_dn=su_dn,
            sv_dn=sv_dn,
            lut_fp16=lut_fp16,
            expert_to_slot=None,
            slot_to_expert=None,
            slot_stamp=None,
            lru_clock=None,
            active_slots=None,
        )

    # Single-box LRU + MappedHost mode: start cold (-1 / 0); populated lazily by In-Graph GPU LRU
    # and zero-elided on core export to avoid duplicating 236 GiB of VRAM expert slots on disk.
    if elastic_min_slots is not None and core_storage is not None:
        vram_w_packed = core_storage.device_allocate_named(
            f"elastic-L{layer}-w13", (vram_slots, slab_words), torch.int32
        )
    elif vram_cache_pool is not None:
        # Allocate inside a releasable ScratchPool so physical backing (~33-37 GiB) can be
        # unmapped during session.tune() + AOT Inductor compilation and re-materialized zeroed
        # at the exact same VAs before graph warmup/capture/export.
        with vram_cache_pool:
            vram_w_packed = torch.zeros((vram_slots, slab_words), dtype=torch.int32, device=device)
    else:
        vram_w_packed = persistent_zeros((vram_slots, slab_words), dtype=torch.int32, device=device)
    expert_to_slot = persistent_empty((num_experts,), dtype=torch.int32, device=device)
    expert_to_slot.fill_(-1)
    slot_to_expert = persistent_empty((vram_slots,), dtype=torch.int32, device=device)
    slot_to_expert.fill_(-1)
    slot_stamp = persistent_zeros((vram_slots,), dtype=torch.int64, device=device)
    lru_clock = persistent_zeros((1,), dtype=torch.int64, device=device)
    active_slots = persistent_empty((1,), dtype=torch.int32, device=device)
    active_slots.fill_(vram_slots)

    for t in (
        vram_w_packed,
        host_device_view,
        expert_to_slot,
        slot_to_expert,
        slot_stamp,
        lru_clock,
        active_slots,
    ):
        record_numeric_tensor(t)

    return Tfq5RoutedExpertsWeights(
        num_experts=num_experts,
        max_slots=vram_slots,
        hidden=hidden,
        local_inter=local_inter,
        vram_w_packed=vram_w_packed,
        host_w_packed=host_device_view,
        sc_up=sc_up,
        sc_dn=sc_dn,
        su_up=su_up,
        sv_up=sv_up,
        su_dn=su_dn,
        sv_dn=sv_dn,
        lut_fp16=lut_fp16,
        expert_to_slot=expert_to_slot,
        slot_to_expert=slot_to_expert,
        slot_stamp=slot_stamp,
        lru_clock=lru_clock,
        active_slots=active_slots,
    )


# ============================================================================
# Wave-5 Hybrid EP8 TFQ5 Loader (Static Hot VRAM + Dynamic Decode LRU + Contiguous Cold MappedHost)
# ============================================================================

_EP8_CENSUS_CACHE: dict[str, dict] = {}


def is_ep8_enabled(world_size: int) -> bool:
    """True when Wave-5 EP8 MoE mode is active (default ON for world_size > 1)."""
    if world_size <= 1:
        return False
    raw = os.environ.get("FLARE_ERGO_EP8", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def is_mxfp8_dense_enabled(world_size: int) -> bool:
    """True when online SM89 MXFP8 non-MoE quantization is active (default ON in EP8 mode)."""
    default = "1" if is_ep8_enabled(world_size) else "0"
    raw = os.environ.get("FLARE_ERGO_MXFP8_DENSE", default).strip().lower()
    return raw not in ("0", "false", "no", "off")


def resolve_ep8_slots(
    *,
    num_local_experts: int,
    num_moe_layers: int,
    hidden: int,
    inter: int,
    device: torch.device,
    has_draft: bool = False,
) -> tuple[int, int]:
    """Return ``(static_hot, decode_lru)`` slots per layer in VRAM for EP8 mode.

    - ``static_hot`` (R): pinned hottest local experts in VRAM ``[0..R-1]`` (never evicted).
    - ``decode_lru`` (D): dynamic decode LRU slots ``[R..R+D-1]`` (zero-elided on export).
    - Cold tail ``C = num_local_experts - R`` lives contiguously in ``MappedHost`` and is
      prefetched via split-half hardware Copy Engine DMA during prefill ``T > 256``.
    """
    env_r = os.environ.get("FLARE_ERGO_EP8_STATIC_HOT", "").strip()
    env_d = os.environ.get("FLARE_ERGO_EP8_DECODE_LRU", "").strip()
    if env_r or env_d:
        r = int(env_r) if env_r else num_local_experts
        d = int(env_d) if env_d else (0 if r >= num_local_experts else 2)
        if not 0 <= r <= num_local_experts:
            raise ValueError(f"FLARE_ERGO_EP8_STATIC_HOT={r} must be in [0, {num_local_experts}]")
        if d < 0 or r + d < 1 or r + d > num_local_experts:
            raise ValueError(
                f"FLARE_ERGO_EP8_STATIC_HOT={r} + DECODE_LRU={d} must be in [1, {num_local_experts}]"
            )
        return r, d

    slab_bytes = 2 * (inter // 128) * (hidden // 128) * BLK_WORDS * 4
    total_moe_bytes = num_moe_layers * num_local_experts * slab_bytes
    total_vram = int(torch.cuda.get_device_properties(device).total_memory)
    # Online MXFP8 non-MoE (~3.5 GiB) + EP8 metadata (~0.07 GiB) + optional DSpark (~1.0 GiB) + graphs/scratch (~3.8 GiB)
    fixed_reserve = (9 << 30) if has_draft else (8 << 30)
    kv_target = 6 << 30
    if num_moe_layers <= 4 and total_moe_bytes + (4 << 30) <= total_vram:
        return num_local_experts, 0
    if total_moe_bytes + fixed_reserve + kv_target <= total_vram:
        return num_local_experts, 0

    avail = max(total_vram - fixed_reserve - kv_target, 0)
    per_slot = num_moe_layers * slab_bytes
    total_slots = max(2, min(num_local_experts, int(avail // per_slot)))
    if total_slots >= num_local_experts:
        return num_local_experts, 0
    decode_lru = min(2, max(0, total_slots - 1))
    static_hot = total_slots - decode_lru
    return int(static_hot), int(decode_lru)


def _load_ep8_census() -> dict | None:
    import json

    path_str = os.environ.get("FLARE_ERGO_EP8_CENSUS_JSON", "").strip()
    if not path_str:
        return None
    if path_str in _EP8_CENSUS_CACHE:
        return _EP8_CENSUS_CACHE[path_str]
    p = Path(path_str)
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    _EP8_CENSUS_CACHE[path_str] = data
    return data


def resolve_ep8_local_experts(
    *,
    moe_layer_idx: int,
    num_experts: int,
    rank: int,
    world_size: int,
) -> list[int]:
    """Return the ordered list of ``num_experts // world_size`` global expert IDs owned by ``rank``.

    When Gate 5.1 census JSON is available for ``(num_experts, world_size == 8)``, applies
    popularity-striped 16-wide snake assignment so every rank gets balanced hot/warm/cold
    load AND its local experts ``0..E_local-1`` are ordered strictly hottest -> coldest!
    """
    if num_experts % world_size != 0:
        raise ValueError(f"EP{world_size} requires num_experts ({num_experts}) divisible by world_size")
    local_n = num_experts // world_size
    census = _load_ep8_census()
    if (
        census is not None
        and world_size == 8
        and "ep8_pop_order" in census
        and moe_layer_idx < len(census["ep8_pop_order"])
        and len(census["ep8_pop_order"][moe_layer_idx]) == num_experts
    ):
        pop_order = census["ep8_pop_order"][moe_layer_idx]
        snake = (0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0)
        owned = [int(eid) for idx, eid in enumerate(pop_order) if snake[idx % 16] == rank]
        if len(owned) == local_n:
            return owned
    # Fallback: contiguous partition (used in synthetic tests or non-8 world sizes)
    start = rank * local_n
    return list(range(start, start + local_n))


@weight_container((
    "vram_w_packed",
    "host_w_packed",
    "sc_up",
    "sc_dn",
    "su_up",
    "sv_up",
    "su_dn",
    "sv_dn",
    "lut_fp16",
    "lut_e4m3",
    "global_to_local",
    "g2l_resident",
    "g2l_cold",
    "expert_to_slot",
    "slot_to_expert",
    "slot_stamp",
    "lru_clock",
    "active_slots",
    "freq_table",
    "last_seen",
    "slot_born",
    "cooldown",
    "lfu_meta",
    "layer_epoch",
    "prefill_freq",
))
@dataclass(frozen=True)
class Tfq5Ep8RoutedExpertsWeights:
    num_global_experts: int
    num_local_experts: int
    static_hot: int
    decode_lru: int
    cold_experts: int
    max_slots: int
    hidden: int
    inter: int
    local_experts: tuple[int, ...]
    vram_w_packed: torch.Tensor
    host_w_packed: torch.Tensor | None
    sc_up: torch.Tensor
    sc_dn: torch.Tensor
    su_up: torch.Tensor
    sv_up: torch.Tensor
    su_dn: torch.Tensor
    sv_dn: torch.Tensor
    lut_fp16: torch.Tensor
    lut_e4m3: torch.Tensor
    global_to_local: torch.Tensor
    g2l_resident: torch.Tensor
    g2l_cold: torch.Tensor
    expert_to_slot: torch.Tensor | None
    slot_to_expert: torch.Tensor | None
    slot_stamp: torch.Tensor | None
    lru_clock: torch.Tensor | None
    active_slots: torch.Tensor | None = None
    freq_table: torch.Tensor | None = None
    last_seen: torch.Tensor | None = None
    slot_born: torch.Tensor | None = None
    cooldown: torch.Tensor | None = None
    lfu_meta: torch.Tensor | None = None
    layer_epoch: torch.Tensor | None = None
    prefill_freq: torch.Tensor | None = None

    def reset_lru_for_export(self) -> None:
        """Reset ONLY dynamic decode LRU slots [R..R+D-1]; static hot [0..R-1] stay intact!"""
        r = int(self.static_hot)
        c = int(self.cold_experts)
        if self.decode_lru > 0:
            self.vram_w_packed[r:].zero_()
        if self.expert_to_slot is not None and c > 0:
            if r == 0:
                self.expert_to_slot.fill_(-1)
            else:
                cold_vals = torch.arange(c, dtype=torch.int32, device=self.expert_to_slot.device)
                self.expert_to_slot[r:].copy_(-cold_vals - 2)
        if self.slot_to_expert is not None and self.decode_lru > 0:
            self.slot_to_expert[r:].fill_(-1)
        if self.slot_stamp is not None and self.decode_lru > 0:
            self.slot_stamp[r:].zero_()
        if self.lru_clock is not None:
            self.lru_clock.fill_(1)
        if self.active_slots is not None:
            self.active_slots.fill_(int(self.max_slots))
        for t in (
            self.freq_table,
            self.last_seen,
            self.slot_born,
            self.cooldown,
            self.lfu_meta,
            self.layer_epoch,
            self.prefill_freq,
        ):
            if t is not None:
                t.zero_()

    def decode_lru_zero_range(self) -> tuple[int, int] | None:
        """Return exact sub-allocation byte range of zero-elidable dynamic decode LRU slots."""
        if self.decode_lru <= 0:
            return None
        tail = self.vram_w_packed[self.static_hot :]
        return (int(tail.data_ptr()), int(tail.nbytes))


def load_tfq5_ep8_layer_experts(
    *,
    snapshot: str | Path,
    layer: int,
    moe_layer_idx: int,
    num_experts: int,
    hidden: int,
    inter: int,
    rank: int,
    world_size: int,
    lut_fp16: torch.Tensor,
    lut_e4m3: torch.Tensor,
    device: torch.device,
    static_hot: int,
    decode_lru: int,
    host_arena: PackedHostWeights | None = None,
    vram_cache_pool=None,
    core_storage=None,
    elastic_min_slots: int | None = None,
) -> Tfq5Ep8RoutedExpertsWeights:
    """Load one EP8 rank's ``num_experts // world_size`` full-intermediate TFQ5 experts."""
    local_experts = resolve_ep8_local_experts(
        moe_layer_idx=moe_layer_idx,
        num_experts=num_experts,
        rank=rank,
        world_size=world_size,
    )
    e_local = len(local_experts)
    r = int(static_hot)
    d = int(decode_lru)
    c = e_local - r
    max_slots = r + d

    n_br_up = inter // 128
    n_bc_up = hidden // 128
    n_br_dn = hidden // 128
    n_bc_dn = inter // 128
    up_words = n_br_up * n_bc_up * BLK_WORDS
    dn_words = n_br_dn * n_bc_dn * BLK_WORDS
    slab_words = up_words + dn_words

    hot_w_np = np.empty((r, slab_words), dtype=np.int32) if r > 0 else None
    cold_host_view = None
    cold_w_np = None
    if c > 0:
        if host_arena is not None:
            cold_host_cpu, cold_host_view = host_arena.allocate((c, slab_words), torch.int32, alignment=4096)
            cold_w_np = cold_host_cpu.numpy()
        else:
            cold_host_cpu = _alloc_host_mapped_cpu((c, slab_words), torch.int32)
            cold_host_view = cold_host_cpu
            cold_w_np = cold_host_cpu.numpy()

    sc_up_np = np.empty((e_local, n_br_up, n_bc_up), dtype=np.float16)
    sc_dn_np = np.empty((e_local, n_br_dn, n_bc_dn), dtype=np.float16)
    su_up_np = np.empty((e_local, hidden), dtype=np.float16)
    sv_up_np = np.empty((e_local, inter), dtype=np.float16)
    su_dn_np = np.empty((e_local, inter), dtype=np.float16)
    sv_dn_np = np.empty((e_local, hidden), dtype=np.float16)

    shard_path = Path(snapshot) / f"moe_L{layer:02d}.tffp5"
    with open(shard_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            (
                magic,
                ver,
                num_tensors,
                _flags,
                off_meta,
                off_scales,
                off_susv,
                off_weights,
                total_scale_halfs,
                total_weight_words,
            ) = _TFP5_HDR_STRUCT.unpack_from(mm, 0)
            if magic != MAGIC_TFP5 or ver != FORMAT_VER:
                raise ValueError(f"{shard_path}: invalid TFP5 header (magic={magic:#x}, ver={ver})")

            metas = {}
            for i in range(num_tensors):
                rec = _TFP5_META_STRUCT.unpack_from(mm, off_meta + i * 128)
                mname = rec[0].split(b"\x00", 1)[0].decode("ascii")
                metas[mname] = rec

            all_words = np.frombuffer(mm, dtype=np.int32, count=total_weight_words, offset=off_weights)
            all_scales = np.frombuffer(mm, dtype=np.float16, count=total_scale_halfs, offset=off_scales)
            susv_bytes = off_weights - off_susv
            all_susv = np.frombuffer(mm, dtype=np.float16, count=susv_bytes // 2, offset=off_susv)

            for le, gid in enumerate(local_experts):
                up_key = f"e{gid:03d}.up"
                dn_key = f"e{gid:03d}.down"
                mu = metas.get(up_key)
                md = metas.get(dn_key)
                if mu is None or md is None:
                    raise KeyError(f"{shard_path}: missing {up_key} or {dn_key}")

                u_R, u_C, _, _, u_rate, _, u_sc_off, u_su_off, u_sv_off, _, u_w_off, _, _, _ = mu[1:]
                d_R, d_C, _, _, d_rate, _, d_sc_off, d_su_off, d_sv_off, _, d_w_off, _, _, _ = md[1:]
                if u_R != inter or u_C != hidden or d_R != hidden or d_C != inter:
                    raise ValueError(f"{shard_path} e{gid:03d}: shape mismatch up=({u_R},{u_C}) down=({d_R},{d_C})")
                if u_rate != RATE_X2 or d_rate != RATE_X2:
                    raise ValueError(f"{shard_path} e{gid:03d}: expected rate_x2={RATE_X2}, got {u_rate}/{d_rate}")

                # Full un-sliced expert weights!
                dst_row = hot_w_np[le] if le < r else cold_w_np[le - r]
                dst_row[:up_words] = all_words[u_w_off : u_w_off + up_words]
                dst_row[up_words:] = all_words[d_w_off : d_w_off + dn_words]

                sc_up_np[le] = all_scales[u_sc_off : u_sc_off + n_br_up * n_bc_up].reshape(n_br_up, n_bc_up)
                su_up_np[le] = all_susv[u_su_off : u_su_off + hidden]
                sv_up_np[le] = all_susv[u_sv_off : u_sv_off + inter]

                sc_dn_np[le] = all_scales[d_sc_off : d_sc_off + n_br_dn * n_bc_dn].reshape(n_br_dn, n_bc_dn)
                su_dn_np[le] = all_susv[d_su_off : d_su_off + inter]
                sv_dn_np[le] = all_susv[d_sv_off : d_sv_off + hidden]
        finally:
            all_words = all_scales = all_susv = None
            mm.close()

    # Stage compact EP8 metadata in VRAM (only E_local=32 experts -> 0.068 GiB/GPU across 63L!)
    sc_up = persistent_copy(torch.from_numpy(sc_up_np).to(device=device))
    sc_dn = persistent_copy(torch.from_numpy(sc_dn_np).to(device=device))
    su_up = persistent_copy(torch.from_numpy(su_up_np).to(device=device))
    sv_up = persistent_copy(torch.from_numpy(sv_up_np).to(device=device))
    su_dn = persistent_copy(torch.from_numpy(su_dn_np).to(device=device))
    sv_dn = persistent_copy(torch.from_numpy(sv_dn_np).to(device=device))

    # Build global->local lookup tables
    g2l_all_np = np.full((num_experts,), -1, dtype=np.int32)
    g2l_res_np = np.full((num_experts,), -1, dtype=np.int32)
    g2l_cold_np = np.full((num_experts,), -1, dtype=np.int32)
    for le, gid in enumerate(local_experts):
        g2l_all_np[gid] = le
        if le < r:
            g2l_res_np[gid] = le
        else:
            g2l_cold_np[gid] = le - r
    global_to_local = persistent_copy(torch.from_numpy(g2l_all_np).to(device=device))
    g2l_resident = persistent_copy(torch.from_numpy(g2l_res_np).to(device=device))
    g2l_cold = persistent_copy(torch.from_numpy(g2l_cold_np).to(device=device))

    # VRAM packed slab: [0..R-1] static hot (populated!), [R..R+D-1] dynamic decode LRU (zeroed!)
    if r == 0 and elastic_min_slots is not None and core_storage is not None:
        vram_w_packed = core_storage.device_allocate_named(
            f"elastic-L{layer}-w13", (max_slots, slab_words), torch.int32
        )
    elif r == 0 and vram_cache_pool is not None:
        with vram_cache_pool:
            vram_w_packed = torch.zeros((max_slots, slab_words), dtype=torch.int32, device=device)
    else:
        vram_w_packed = persistent_zeros((max_slots, slab_words), dtype=torch.int32, device=device)
        if r > 0:
            vram_w_packed[:r].copy_(torch.from_numpy(hot_w_np), non_blocking=False)

    expert_to_slot = slot_to_expert = slot_stamp = lru_clock = None
    active_slots = freq_table = last_seen = slot_born = cooldown = lfu_meta = layer_epoch = prefill_freq = None
    if c > 0:
        e2s_np = np.empty((e_local,), dtype=np.int32)
        if r == 0:
            e2s_np[:] = -1
        else:
            e2s_np[:r] = np.arange(r, dtype=np.int32)
            e2s_np[r:] = -np.arange(c, dtype=np.int32) - 2
        s2e_np = np.full((max_slots,), -1, dtype=np.int32)
        s2e_np[:r] = np.arange(r, dtype=np.int32)
        st_np = np.zeros((max_slots,), dtype=np.int64)
        st_np[:r] = 1
        expert_to_slot = persistent_copy(torch.from_numpy(e2s_np).to(device=device))
        slot_to_expert = persistent_copy(torch.from_numpy(s2e_np).to(device=device))
        slot_stamp = persistent_copy(torch.from_numpy(st_np).to(device=device))
        lru_clock = persistent_copy(torch.ones((1,), dtype=torch.int64, device=device))
        active_slots = persistent_empty((1,), dtype=torch.int32, device=device)
        active_slots.fill_(max_slots)
        freq_table = persistent_zeros((e_local,), dtype=torch.int16, device=device)
        last_seen = persistent_zeros((e_local,), dtype=torch.int32, device=device)
        slot_born = persistent_zeros((max_slots,), dtype=torch.int32, device=device)
        cooldown = persistent_zeros((e_local,), dtype=torch.int32, device=device)
        lfu_meta = persistent_zeros((8,), dtype=torch.int32, device=device)
        layer_epoch = persistent_zeros((1,), dtype=torch.int32, device=device)
        prefill_freq = persistent_zeros((e_local,), dtype=torch.int32, device=device)

    for t in (
        vram_w_packed,
        cold_host_view,
        sc_up,
        sc_dn,
        su_up,
        sv_up,
        su_dn,
        sv_dn,
        lut_fp16,
        lut_e4m3,
        global_to_local,
        g2l_resident,
        g2l_cold,
        expert_to_slot,
        slot_to_expert,
        slot_stamp,
        lru_clock,
        active_slots,
        freq_table,
        last_seen,
        slot_born,
        cooldown,
        lfu_meta,
        layer_epoch,
        prefill_freq,
    ):
        if t is not None:
            record_numeric_tensor(t)

    return Tfq5Ep8RoutedExpertsWeights(
        num_global_experts=num_experts,
        num_local_experts=e_local,
        static_hot=r,
        decode_lru=d,
        cold_experts=c,
        max_slots=max_slots,
        hidden=hidden,
        inter=inter,
        local_experts=tuple(local_experts),
        vram_w_packed=vram_w_packed,
        host_w_packed=cold_host_view,
        sc_up=sc_up,
        sc_dn=sc_dn,
        su_up=su_up,
        sv_up=sv_up,
        su_dn=su_dn,
        sv_dn=sv_dn,
        lut_fp16=lut_fp16,
        lut_e4m3=lut_e4m3,
        global_to_local=global_to_local,
        g2l_resident=g2l_resident,
        g2l_cold=g2l_cold,
        expert_to_slot=expert_to_slot,
        slot_to_expert=slot_to_expert,
        slot_stamp=slot_stamp,
        lru_clock=lru_clock,
        active_slots=active_slots,
        freq_table=freq_table,
        last_seen=last_seen,
        slot_born=slot_born,
        cooldown=cooldown,
        lfu_meta=lfu_meta,
        layer_epoch=layer_epoch,
        prefill_freq=prefill_freq,
    )


# ============================================================================
# Wave 8 (Path C): Hybrid Attn=TP8 / MoE=EP2xTP4 (2 sockets x 4 GPUs/socket)
#   - Socket 0 (GPUs 0..3): 128 popularity-striped experts, TP4 (I_local=1024, 6.0 MiB/exp)
#   - Socket 1 (GPUs 4..7): 128 popularity-striped experts, TP4 (I_local=1024, 6.0 MiB/exp)
#   - S=96<->32 Elastic VMM v2 (16 bands x 4 slots x 6 MiB = 24 MiB/L/band = 24.192 GiB/GPU -> ~4.0M KV!)
# ============================================================================


def is_ep2tp4_enabled(world_size: int) -> bool:
    """True when Path C Hybrid Attn=TP8 / MoE=EP2xTP4 is requested on 8 GPUs (or 2/4 in synth tests)."""
    raw = os.environ.get("FLARE_ERGO_EP2TP4", "0").strip().lower()
    if raw not in ("1", "true", "yes", "on"):
        return False
    return world_size in (2, 4, 8)


def ep2tp4_topology(rank: int, world_size: int) -> tuple[int, int, int, int]:
    """Return ``(ep_size, sock_world, sock_id, sock_rank)`` for ``(rank, world_size)``."""
    if world_size == 8:
        return 2, 4, rank // 4, rank % 4
    if world_size == 4:
        return 2, 2, rank // 2, rank % 2
    if world_size == 2:
        return 2, 1, rank, 0
    raise ValueError(f"EP2xTP4 requires world_size in (2, 4, 8), got {world_size}")


def resolve_ep2tp4_slots(*, num_local_experts: int, num_moe_layers: int) -> tuple[int, int]:
    """Return ``(static_hot, decode_lru)`` slots per GPU for EP2xTP4 (default 0, 96 for full 63L)."""
    env_r = os.environ.get("FLARE_ERGO_EP2TP4_STATIC_HOT", "").strip()
    env_d = os.environ.get("FLARE_ERGO_EP2TP4_DECODE_LRU", "").strip()
    if env_r or env_d:
        r = max(0, min(num_local_experts, int(env_r))) if env_r else 0
        d = max(0, min(num_local_experts - r, int(env_d))) if env_d else (0 if r >= num_local_experts else 96)
        return r, d
    if num_moe_layers <= 4:
        return 0, num_local_experts
    return 0, min(num_local_experts, 96)


def resolve_ep2tp4_local_experts(
    *,
    moe_layer_idx: int,
    num_experts: int,
    sock_id: int,
    ep_size: int = 2,
) -> list[int]:
    """Popularity-striped alternating snake (0,1,1,0,...) partition of experts across 2 sockets."""
    if num_experts % ep_size != 0:
        raise ValueError(f"EP{ep_size} requires num_experts ({num_experts}) divisible by ep_size")
    local_n = num_experts // ep_size
    census = _load_ep8_census()
    if (
        census is not None
        and ep_size == 2
        and "ep8_pop_order" in census
        and moe_layer_idx < len(census["ep8_pop_order"])
        and len(census["ep8_pop_order"][moe_layer_idx]) == num_experts
    ):
        pop_order = census["ep8_pop_order"][moe_layer_idx]
        snake = (0, 1, 1, 0)
        owned = [int(eid) for idx, eid in enumerate(pop_order) if snake[idx % 4] == sock_id]
        if len(owned) == local_n:
            return owned
    # Alternating parity fallback for synthetic tests
    return [e for e in range(num_experts) if (e % ep_size) == sock_id]


@weight_container((
    "vram_w_packed",
    "host_w_packed",
    "sc_up",
    "sc_dn",
    "su_up",
    "sv_up",
    "su_dn",
    "sv_dn",
    "lut_fp16",
    "lut_e4m3",
    "global_to_local",
    "expert_to_slot",
    "slot_to_expert",
    "slot_stamp",
    "lru_clock",
    "active_slots",
    "freq_table",
    "last_seen",
    "slot_born",
    "cooldown",
    "lfu_meta",
    "layer_epoch",
    "prefill_freq",
))
@dataclass(frozen=True)
class Tfq5Ep2Tp4RoutedExpertsWeights:
    num_global_experts: int
    num_local_experts: int
    static_hot: int
    decode_lru: int
    cold_experts: int
    max_slots: int
    hidden: int
    inter: int
    local_inter: int
    ep_size: int
    sock_world: int
    sock_id: int
    sock_rank: int
    local_experts: tuple[int, ...]
    vram_w_packed: torch.Tensor
    host_w_packed: torch.Tensor | None
    sc_up: torch.Tensor
    sc_dn: torch.Tensor
    su_up: torch.Tensor
    sv_up: torch.Tensor
    su_dn: torch.Tensor
    sv_dn: torch.Tensor
    lut_fp16: torch.Tensor
    lut_e4m3: torch.Tensor
    global_to_local: torch.Tensor
    expert_to_slot: torch.Tensor | None
    slot_to_expert: torch.Tensor | None
    slot_stamp: torch.Tensor | None
    lru_clock: torch.Tensor | None
    active_slots: torch.Tensor | None = None
    freq_table: torch.Tensor | None = None
    last_seen: torch.Tensor | None = None
    slot_born: torch.Tensor | None = None
    cooldown: torch.Tensor | None = None
    lfu_meta: torch.Tensor | None = None
    layer_epoch: torch.Tensor | None = None
    prefill_freq: torch.Tensor | None = None

    def reset_lru_for_export(self) -> None:
        if self.cold_experts <= 0 or self.expert_to_slot is None:
            return
        r = self.static_hot
        if r == 0:
            self.expert_to_slot.fill_(-1)
            self.slot_to_expert.fill_(-1)
            self.slot_stamp.zero_()
            self.lru_clock.zero_()
        else:
            self.expert_to_slot[:r] = torch.arange(r, dtype=torch.int32, device=self.expert_to_slot.device)
            self.expert_to_slot[r:] = -1
            self.slot_to_expert[:r] = torch.arange(r, dtype=torch.int32, device=self.slot_to_expert.device)
            if self.decode_lru > 0:
                self.slot_to_expert[r:].fill_(-1)
                self.slot_stamp[r:].zero_()
            self.slot_stamp[:r].fill_(1)
            self.lru_clock.fill_(1)
        if self.active_slots is not None:
            self.active_slots.fill_(self.max_slots)
        for t in (self.freq_table, self.last_seen, self.slot_born, self.cooldown, self.lfu_meta, self.layer_epoch, self.prefill_freq):
            if t is not None:
                t.zero_()

    def decode_lru_zero_range(self) -> tuple[int, int] | None:
        if self.decode_lru <= 0:
            return None
        slot_bytes = int(self.vram_w_packed.shape[1]) * int(self.vram_w_packed.element_size())
        return (int(self.vram_w_packed.data_ptr()) + self.static_hot * slot_bytes, self.decode_lru * slot_bytes)


def load_tfq5_ep2tp4_layer_experts(
    *,
    snapshot: str | Path,
    layer: int,
    moe_layer_idx: int,
    num_experts: int,
    hidden: int,
    inter: int,
    rank: int,
    world_size: int,
    lut_fp16: torch.Tensor,
    lut_e4m3: torch.Tensor,
    device: torch.device,
    static_hot: int,
    decode_lru: int,
    host_arena: PackedHostWeights | None = None,
    vram_cache_pool=None,
    core_storage=None,
    elastic_min_slots: int | None = None,
) -> Tfq5Ep2Tp4RoutedExpertsWeights:
    """Load exact EP2xTP4 TFQ5 experts for ``layer`` (128 socket experts sharded TP4 along I)."""
    ep_size, sock_world, sock_id, sock_rank = ep2tp4_topology(rank, world_size)
    if inter % sock_world != 0:
        raise ValueError(f"EP2xTP4 requires inter={inter} divisible by sock_world={sock_world}")
    local_inter = inter // sock_world
    first = sock_rank * local_inter
    last = first + local_inter
    if hidden % 128 or inter % 128 or local_inter % 128 or first % 128:
        raise ValueError(f"EP2xTP4 TFQ5 requires 128-aligned H={hidden} I={inter} [{first}:{last})")

    local_experts = resolve_ep2tp4_local_experts(
        moe_layer_idx=moe_layer_idx,
        num_experts=num_experts,
        sock_id=sock_id,
        ep_size=ep_size,
    )
    e_local = len(local_experts)
    r = max(0, min(e_local, int(static_hot)))
    d = max(0, min(e_local - r, int(decode_lru)))
    c = e_local - r
    max_slots = r + d

    n_br_up = local_inter // 128
    n_bc_up = hidden // 128
    n_br_dn = hidden // 128
    n_bc_dn = local_inter // 128
    full_nbc_dn = inter // 128
    br_start = first // 128
    up_words = n_br_up * n_bc_up * BLK_WORDS
    dn_words = n_br_dn * n_bc_dn * BLK_WORDS
    assert up_words == dn_words
    slab_words = up_words + dn_words

    shard_path = Path(snapshot) / f"moe_L{layer:02d}.tffp5"
    if not shard_path.is_file():
        raise FileNotFoundError(f"missing TFQ5 MoE shard: {shard_path}")

    with open(shard_path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            (
                magic, ver, num_tensors, _flags, off_meta, off_scales, off_susv,
                off_weights, total_scale_halfs, total_weight_words,
            ) = _TFP5_HDR_STRUCT.unpack_from(mm, 0)
            if magic != MAGIC_TFP5 or ver != FORMAT_VER:
                raise ValueError(f"{shard_path}: invalid TFP5 header (magic={magic:#x}, ver={ver})")

            metas: dict[str, tuple] = {}
            for i in range(num_tensors):
                rec = _TFP5_META_STRUCT.unpack_from(mm, off_meta + i * 128)
                metas[rec[0].split(b"\x00", 1)[0].decode("ascii")] = rec

            all_words = np.frombuffer(mm, dtype=np.int32, count=total_weight_words, offset=off_weights)
            all_scales = np.frombuffer(mm, dtype=np.float16, count=total_scale_halfs, offset=off_scales)
            all_susv = np.frombuffer(mm, dtype=np.float16, count=(off_weights - off_susv) // 2, offset=off_susv)

            hot_w_np = np.empty((r, slab_words), dtype=np.int32) if r > 0 else None
            cold_host_view = None
            cold_w_np = None
            if c > 0:
                if host_arena is not None:
                    hv, cold_host_view = host_arena.allocate((c, slab_words), torch.int32, alignment=4096)
                    cold_w_np = hv.numpy()
                else:
                    hv = _alloc_host_mapped_cpu((c, slab_words), torch.int32)
                    cold_host_view = hv
                    cold_w_np = hv.numpy()

            sc_up_np = np.empty((e_local, n_br_up, n_bc_up), dtype=np.float16)
            sc_dn_np = np.empty((e_local, n_br_dn, n_bc_dn), dtype=np.float16)
            su_up_np = np.empty((e_local, hidden), dtype=np.float16)
            sv_up_np = np.empty((e_local, local_inter), dtype=np.float16)
            su_dn_np = np.empty((e_local, local_inter), dtype=np.float16)
            sv_dn_np = np.empty((e_local, hidden), dtype=np.float16)

            for le, ge in enumerate(local_experts):
                mu = metas[f"e{ge:03d}.up"][1:]
                md = metas[f"e{ge:03d}.down"][1:]
                u_w0 = mu[10] + br_start * n_bc_up * BLK_WORDS
                d_full_w = all_words[md[10] : md[10] + n_br_dn * full_nbc_dn * BLK_WORDS].reshape(
                    n_br_dn, full_nbc_dn, BLK_WORDS
                )
                d_slice_w = d_full_w[:, br_start : br_start + n_bc_dn, :].reshape(-1)
                if le < r:
                    hot_w_np[le, :up_words] = all_words[u_w0 : u_w0 + up_words]
                    hot_w_np[le, up_words:] = d_slice_w
                else:
                    ci = le - r
                    cold_w_np[ci, :up_words] = all_words[u_w0 : u_w0 + up_words]
                    cold_w_np[ci, up_words:] = d_slice_w

                u_sc0 = mu[6] + br_start * n_bc_up
                sc_up_np[le] = all_scales[u_sc0 : u_sc0 + n_br_up * n_bc_up].reshape(n_br_up, n_bc_up)
                su_up_np[le] = all_susv[mu[7] : mu[7] + hidden]
                sv_up_np[le] = all_susv[mu[8] + first : mu[8] + last]

                d_full_sc = all_scales[md[6] : md[6] + n_br_dn * full_nbc_dn].reshape(n_br_dn, full_nbc_dn)
                sc_dn_np[le] = d_full_sc[:, br_start : br_start + n_bc_dn]
                su_dn_np[le] = all_susv[md[7] + first : md[7] + last]
                sv_dn_np[le] = all_susv[md[8] : md[8] + hidden]

            del d_full_w, d_slice_w, d_full_sc, all_words, all_scales, all_susv
        finally:
            mm.close()

    sc_up = persistent_copy(torch.from_numpy(sc_up_np).to(device=device))
    sc_dn = persistent_copy(torch.from_numpy(sc_dn_np).to(device=device))
    su_up = persistent_copy(torch.from_numpy(su_up_np).to(device=device))
    sv_up = persistent_copy(torch.from_numpy(sv_up_np).to(device=device))
    su_dn = persistent_copy(torch.from_numpy(su_dn_np).to(device=device))
    sv_dn = persistent_copy(torch.from_numpy(sv_dn_np).to(device=device))

    g2l_np = np.full((num_experts,), -1, dtype=np.int32)
    for le, ge in enumerate(local_experts):
        g2l_np[ge] = le
    global_to_local = persistent_copy(torch.from_numpy(g2l_np).to(device=device))

    if r == 0 and elastic_min_slots is not None and core_storage is not None:
        vram_w_packed = core_storage.device_allocate_named(
            f"elastic-L{layer}-w13", (max_slots, slab_words), torch.int32
        )
    elif r == 0 and vram_cache_pool is not None:
        with vram_cache_pool:
            vram_w_packed = torch.zeros((max_slots, slab_words), dtype=torch.int32, device=device)
    else:
        vram_w_packed = persistent_zeros((max_slots, slab_words), dtype=torch.int32, device=device)
        if r > 0:
            vram_w_packed[:r].copy_(torch.from_numpy(hot_w_np), non_blocking=False)

    expert_to_slot = slot_to_expert = slot_stamp = lru_clock = None
    active_slots = freq_table = last_seen = slot_born = cooldown = lfu_meta = layer_epoch = prefill_freq = None
    if c > 0:
        e2s_np = np.full((e_local,), -1, dtype=np.int32)
        if r > 0:
            e2s_np[:r] = np.arange(r, dtype=np.int32)
        s2e_np = np.full((max_slots,), -1, dtype=np.int32)
        if r > 0:
            s2e_np[:r] = np.arange(r, dtype=np.int32)
        st_np = np.zeros((max_slots,), dtype=np.int64)
        if r > 0:
            st_np[:r] = 1
        expert_to_slot = persistent_copy(torch.from_numpy(e2s_np).to(device=device))
        slot_to_expert = persistent_copy(torch.from_numpy(s2e_np).to(device=device))
        slot_stamp = persistent_copy(torch.from_numpy(st_np).to(device=device))
        lru_clock = persistent_copy(torch.ones((1,), dtype=torch.int64, device=device))
        active_slots = persistent_empty((1,), dtype=torch.int32, device=device)
        active_slots.fill_(max_slots)
        freq_table = persistent_zeros((e_local,), dtype=torch.int16, device=device)
        last_seen = persistent_zeros((e_local,), dtype=torch.int32, device=device)
        slot_born = persistent_zeros((max_slots,), dtype=torch.int32, device=device)
        cooldown = persistent_zeros((e_local,), dtype=torch.int32, device=device)
        lfu_meta = persistent_zeros((8,), dtype=torch.int32, device=device)
        layer_epoch = persistent_zeros((1,), dtype=torch.int32, device=device)
        prefill_freq = persistent_zeros((e_local,), dtype=torch.int32, device=device)

    for t in (
        vram_w_packed, cold_host_view, sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn,
        lut_fp16, lut_e4m3, global_to_local, expert_to_slot, slot_to_expert,
        slot_stamp, lru_clock, active_slots, freq_table, last_seen, slot_born,
        cooldown, lfu_meta, layer_epoch, prefill_freq,
    ):
        if t is not None:
            record_numeric_tensor(t)

    return Tfq5Ep2Tp4RoutedExpertsWeights(
        num_global_experts=num_experts,
        num_local_experts=e_local,
        static_hot=r,
        decode_lru=d,
        cold_experts=c,
        max_slots=max_slots,
        hidden=hidden,
        inter=inter,
        local_inter=local_inter,
        ep_size=ep_size,
        sock_world=sock_world,
        sock_id=sock_id,
        sock_rank=sock_rank,
        local_experts=tuple(local_experts),
        vram_w_packed=vram_w_packed,
        host_w_packed=cold_host_view,
        sc_up=sc_up,
        sc_dn=sc_dn,
        su_up=su_up,
        sv_up=sv_up,
        su_dn=su_dn,
        sv_dn=sv_dn,
        lut_fp16=lut_fp16,
        lut_e4m3=lut_e4m3,
        global_to_local=global_to_local,
        expert_to_slot=expert_to_slot,
        slot_to_expert=slot_to_expert,
        slot_stamp=slot_stamp,
        lru_clock=lru_clock,
        active_slots=active_slots,
        freq_table=freq_table,
        last_seen=last_seen,
        slot_born=slot_born,
        cooldown=cooldown,
        lfu_meta=lfu_meta,
        layer_epoch=layer_epoch,
        prefill_freq=prefill_freq,
    )
