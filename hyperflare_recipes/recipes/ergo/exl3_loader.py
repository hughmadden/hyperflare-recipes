# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mia-AiLab ExLlamaV3 (``mcg`` 0xCBAC1FED) EP4 / EP8 loader for Amazon-FMR/Ergo.

Targets native SM120 Blackwell EP4 (``world_size=4, E_local=64``, ``S = 64 <-> 24``
100% All-VRAM default with Elastic VMM v2 shrink to ``24`` slots) and EP8
(``world_size=8, E_local=32``, ``S = 30 <-> 12``) with zero TFQ5 deadweight.

Per-layer dual-tensor Elastic VMM v2 contract:
  * ``elastic-L{L}-w13`` (``w_up``): uint8 ``[max_slots, up_slot_bytes]`` (``8 MiB/slot`` @ 2 bpw)
  * ``elastic-L{L}-w2``  (``w_dn``): uint8 ``[max_slots, down_slot_bytes]`` (``12 MiB/slot`` @ 3 bpw)
  * ``host_w_up`` / ``host_w_dn``: MappedHost 2 MiB THP-aligned uint8 ``[E_local, slot_bytes]``
  * ``suh_in`` (FP16 ``[H]``), ``svh_up`` (FP16 ``[E_local, I]``), ``suh_dn`` (FP16 ``[E_local, I]``),
    ``svh_dn`` (FP16 ``[E_local, H]``), ``out_norm`` (FP32 ``[E_local, H]``),
    ``global_to_local`` (int32 ``[E_global]``).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
import torch

from ignition.preparation.persistent import (
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

EXL3_MCG_CODEBOOK_NAME = "mcg"
EXL3_MCG_CODEBOOK_ID = 0xCBAC1FED
EXL3_HADAMARD_BLOCK = 128
EXL3_TILE_DIM = 16
EXL3_UP_ORDER = "grouped"
EXL3_DOWN_ORDER = "item128"
CUDA_VMM_GRANULARITY_BYTES = 2 << 20
DEFAULT_STAGE_SLOTS_CAP = 24


def is_exl3_mcg_snapshot(snapshot: str | Path) -> bool:
    """Return True if ``snapshot`` is a Mia-AiLab ExLlamaV3 v1.2.0 ``mcg`` Ergo checkpoint."""
    root = Path(snapshot)
    if not root.is_dir():
        return False
    cfg_path = root / "config.json"
    if not cfg_path.is_file() or not (root / "model-experts-01.safetensors").is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(cfg, dict) or cfg.get("model_type") != "ergo":
        return False
    quant = cfg.get("quantization_config")
    return (
        isinstance(quant, dict)
        and quant.get("quant_method") == "exl3"
        and str(quant.get("codebook", "")).strip().lower() == EXL3_MCG_CODEBOOK_NAME
    )


def resolve_exl3_elastic_slots(
    *,
    num_local_experts: int = 64,
    up_slot_bytes: int = 8 << 20,
    down_slot_bytes: int = 12 << 20,
) -> tuple[int, int]:
    """Resolve ``(max_slots, elastic_min_slots)`` for Mia-AiLab EXL3 EP4 / EP8 Elastic VMM v2.

    Defaults:
      * EP4 (``num_local_experts == 64``): ``max_slots = 64`` (100% ALL-VRAM!) and
        ``min_slots = 24`` (``S = 64 <-> 24``, ``band_quantum = 1``, exact 2 MiB VMM alignment).
      * EP8 (``num_local_experts == 32``): ``max_slots = 30``, ``min_slots = 12``.
      * Generic ``num_local_experts``: ``max_slots = num_local_experts``,
        ``min_slots = max(1, min(max_slots - 1, (num_local_experts * 3) // 8))``.

    Override via ``FLARE_ERGO_EXL3_HOT_SLOTS`` and ``FLARE_ERGO_EXL3_MIN_SLOTS``.
    """
    if type(num_local_experts) is not int or num_local_experts < 2:
        raise ValueError(f"num_local_experts must be int >= 2, got {num_local_experts!r}")
    raw_hot = (
        os.environ.get("FLARE_ERGO_EXL3_HOT_SLOTS", "").strip()
        or os.environ.get("FLARE_ERGO_EP_MAX_SLOTS", "").strip()
        or os.environ.get("FLARE_ERGO_EP8_MAX_SLOTS", "").strip()
    )
    raw_min = (
        os.environ.get("FLARE_ERGO_EXL3_MIN_SLOTS", "").strip()
        or os.environ.get("FLARE_ERGO_EP_MIN_SLOTS", "").strip()
        or os.environ.get("FLARE_ERGO_EP8_MIN_SLOTS", "").strip()
    )
    if num_local_experts == 64:
        default_max, default_min = 64, 24
    elif num_local_experts == 32:
        default_max, default_min = 30, 12
    else:
        default_max = num_local_experts
        default_min = max(1, min(default_max - 1, (num_local_experts * 3) // 8))

    max_slots = int(raw_hot) if raw_hot else default_max
    min_slots = int(raw_min) if raw_min else min(max_slots - 1, default_min)
    if not (0 < max_slots <= num_local_experts):
        raise ValueError(f"FLARE_ERGO_EXL3_HOT_SLOTS={max_slots} must be in (0, {num_local_experts}]")
    if not (0 < min_slots < max_slots):
        raise ValueError(f"FLARE_ERGO_EXL3_MIN_SLOTS={min_slots} must be in (0, {max_slots})")
    for label, sb in (("w_up", up_slot_bytes), ("w_dn", down_slot_bytes)):
        if (min_slots * sb) % CUDA_VMM_GRANULARITY_BYTES != 0:
            raise ValueError(f"EXL3 elastic {label} base bytes ({min_slots * sb}) must be 2 MiB-aligned")
        if sb % CUDA_VMM_GRANULARITY_BYTES != 0:
            raise ValueError(f"EXL3 elastic {label} band_quantum=1 bytes ({sb}) must be 2 MiB-aligned")
    return max_slots, min_slots


def resolve_exl3_stage_slots(
    *,
    num_local_experts: int = 64,
    max_slots: int = 64,
    min_slots: int = 24,
) -> int:
    """Transient cold-expert slots in prefill ``stage_buf`` (capped at 24 slots = 480 MiB in graph_pool).

    Overflow beyond the cap falls back cleanly to zero-copy ``W_host`` inside the MoE kernel.
    """
    del max_slots
    raw = os.environ.get("FLARE_ERGO_EXL3_STAGE_SLOTS", "").strip()
    default_slots = min(num_local_experts, DEFAULT_STAGE_SLOTS_CAP, max(1, num_local_experts - min_slots + 1))
    val = int(raw) if raw else default_slots
    return max(1, min(num_local_experts, val))


def _alloc_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    *,
    persistent: bool = True,
    zeros: bool = False,
) -> torch.Tensor:
    if device.type == "cuda" and persistent:
        return persistent_zeros(shape, dtype, device) if zeros else persistent_empty(shape, dtype, device)
    return torch.zeros(shape, dtype=dtype, device=device) if zeros else torch.empty(shape, dtype=dtype, device=device)


def _copy_tensor(tensor: torch.Tensor, device: torch.device, *, persistent: bool = True) -> torch.Tensor:
    on_dev = tensor.contiguous().to(device=device)
    if device.type == "cuda" and persistent:
        on_dev = persistent_copy(on_dev)
        record_numeric_tensor(on_dev)
    return on_dev


@dataclass(frozen=True)
class Exl3RoutedExpertsWeights:
    """Rank-local Mia-AiLab ExLlamaV3 (``mcg``) routed experts for EP4 / EP8 Elastic VMM v2."""

    layer_index: int
    num_global_experts: int
    num_local_experts: int
    max_slots: int
    hidden: int
    inter: int
    local_inter: int
    local_halves: int
    topology_mode: str  # "ep4" | "ep8" | "ep"
    ep_size: int
    tp_size: int
    ep_rank: int
    tp_rank: int
    local_experts: tuple[int, ...]
    bits_up: int
    bits_dn: int
    up_slot_bytes: int
    down_slot_bytes: int
    w_up: torch.Tensor  # uint8 [max_slots, up_slot_bytes]
    w_dn: torch.Tensor  # uint8 [max_slots, down_slot_bytes]
    suh_in: torch.Tensor  # float16 [H] (bit-identical shared per-layer up_proj.suh)
    svh_up: torch.Tensor  # float16 [E_local, local_inter]
    suh_dn: torch.Tensor  # float16 [E_local, local_inter]
    svh_dn: torch.Tensor  # float16 [E_local, H]
    out_norm: torch.Tensor | None  # float32 [E_local, H] (EP-sharded expert_output_norm.scale)
    global_to_local: torch.Tensor  # int32 [num_global_experts]
    codebook: str = EXL3_MCG_CODEBOOK_NAME
    codebook_id: int = EXL3_MCG_CODEBOOK_ID
    up_order: str = EXL3_UP_ORDER
    down_order: str = EXL3_DOWN_ORDER
    signs_in: torch.Tensor | None = None
    up_su_block: torch.Tensor | None = None
    static_hot: int = 0
    elastic_min_slots: int | None = None
    host_w_up: torch.Tensor | None = None
    host_w_dn: torch.Tensor | None = None
    expert_to_slot: torch.Tensor | None = None
    slot_to_expert: torch.Tensor | None = None
    slot_stamp: torch.Tensor | None = None
    active_slots: torch.Tensor | None = None
    lru_clock: torch.Tensor | None = None
    freq_table: torch.Tensor | None = None
    last_seen: torch.Tensor | None = None
    slot_born: torch.Tensor | None = None
    cooldown: torch.Tensor | None = None
    lfu_meta: torch.Tensor | None = None
    layer_epoch: torch.Tensor | None = None
    prefill_freq: torch.Tensor | None = None

    @property
    def slot_bytes(self) -> int:
        return self.up_slot_bytes + self.down_slot_bytes

    @property
    def effective_bits_up(self) -> int:
        return int(self.bits_up)

    @property
    def effective_bits_dn(self) -> int:
        return int(self.bits_dn)

    @property
    def is_ep(self) -> bool:
        return self.ep_size >= 2 and self.tp_size == 1

    @property
    def is_ep8(self) -> bool:
        return self.ep_size == 8 and self.tp_size == 1

    @property
    def is_all_resident(self) -> bool:
        """True only when static All-VRAM with zero Elastic shrink / host backing."""
        return (
            self.host_w_up is None
            and self.host_w_dn is None
            and self.elastic_min_slots is None
            and self.max_slots == self.num_local_experts
        )

    @property
    def is_initially_all_vram(self) -> bool:
        """True when startup slot capacity covers every local expert (e.g. EP4 S=64/64)."""
        return self.max_slots >= self.num_local_experts

    @property
    def vram_w13(self) -> torch.Tensor:
        return self.w_up

    @property
    def vram_w2(self) -> torch.Tensor:
        return self.w_dn

    @property
    def host_w13(self) -> torch.Tensor | None:
        return self.host_w_up

    @property
    def host_w2(self) -> torch.Tensor | None:
        return self.host_w_dn

    def reset_lru_for_export(self) -> None:
        if self.elastic_min_slots is None or self.expert_to_slot is None:
            return
        dev = self.w_up.device
        idx = torch.arange(self.max_slots, dtype=torch.int32, device=dev)
        self.expert_to_slot.fill_(-1)
        self.expert_to_slot[: self.max_slots].copy_(idx)
        self.slot_to_expert.copy_(idx)
        self.slot_stamp.fill_(1)
        self.active_slots.fill_(self.max_slots)
        if self.lru_clock is not None:
            self.lru_clock.fill_(1)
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

    def decode_lru_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        if self.host_w_up is None or self.host_w_dn is None:
            return ()
        return (
            (int(self.w_up.data_ptr()), int(self.w_up.nbytes)),
            (int(self.w_dn.data_ptr()), int(self.w_dn.nbytes)),
        )


def load_exl3_mcg_layer_experts(
    snapshot: str | Path,
    layer_index: int,
    config,
    *,
    shard,
    device: torch.device | str,
    max_slots: int,
    elastic_min_slots: int | None,
    out_norm_local: torch.Tensor | None = None,
    core_storage=None,
    host_arena=None,
) -> Exl3RoutedExpertsWeights:
    """Load rank-local Mia-AiLab ExLlamaV3 v1.2.0 ``mcg`` routed experts for EP4 or EP8.

    Repacks ``up_proj.trellis`` (``2 bpw``, ``8 MiB/expert``) and ``down_proj.trellis``
    (``3 bpw``, ``12 MiB/expert``) into grouped/item128 layouts, verifies bit-identical
    per-layer ``up_proj.suh`` across all rank-local experts, allocates dual-tensor VMM
    buffers ``elastic-L{L}-w13`` / ``elastic-L{L}-w2`` and MappedHost ``host_w_up`` /
    ``host_w_dn``, plus TinyLFU/Parallax metadata.
    """
    from safetensors import safe_open

    dev = torch.device(device)
    quant = config.quantization or {}
    bpp = quant.get("bits_per_projection") or {}
    bits_up = int(bpp.get("up_proj", 2))
    bits_dn = int(bpp.get("down_proj", 3))
    hidden = int(config.hidden)
    inter = int(config.moe_intermediate_size)
    num_global = int(config.num_experts)

    ep_size = int(shard.world_size)
    ep_rank = int(shard.rank)
    if ep_size < 2 or num_global % ep_size != 0:
        raise ValueError(f"EXL3 EP requires world_size >= 2 dividing num_experts, got ep_size={ep_size}, E={num_global}")
    e_local = num_global // ep_size
    if e_local > 64:
        raise ValueError(f"EXL3 EP supports up to 64 local experts per rank, got E_local={e_local}")
    local_experts = tuple(range(ep_rank * e_local, (ep_rank + 1) * e_local))
    local_halves = inter // EXL3_HADAMARD_BLOCK
    h_blocks = hidden // EXL3_HADAMARD_BLOCK

    up_slot_bytes = (inter * hidden * bits_up) // 8
    down_slot_bytes = (hidden * inter * bits_dn) // 8

    exp_path = Path(snapshot) / f"model-experts-{layer_index:02d}.safetensors"
    if not exp_path.is_file():
        raise FileNotFoundError(f"missing Mia-AiLab EXL3 expert shard: {exp_path}")

    use_elastic = elastic_min_slots is not None or max_slots < e_local
    hv_up = hv_dn = None
    host_w_up = host_w_dn = None
    if use_elastic and host_arena is not None:
        hv_up, host_w_up = host_arena.allocate((e_local, up_slot_bytes), torch.uint8, alignment=4096)
        hv_dn, host_w_dn = host_arena.allocate((e_local, down_slot_bytes), torch.uint8, alignment=4096)
        raw_up_np = hv_up.numpy()
        raw_dn_np = hv_dn.numpy()
    else:
        raw_up_np = np.empty((e_local, up_slot_bytes), dtype=np.uint8)
        raw_dn_np = np.empty((e_local, down_slot_bytes), dtype=np.uint8)
    svh_up_np = np.empty((e_local, inter), dtype=np.float16)
    suh_dn_np = np.empty((e_local, inter), dtype=np.float16)
    svh_dn_np = np.empty((e_local, hidden), dtype=np.float16)
    suh_in_np: np.ndarray | None = None

    with safe_open(str(exp_path), framework="numpy") as f:
        for le, ge in enumerate(local_experts):
            pfx = f"model.layers.{layer_index}.mlp.experts.{ge}"
            u_mcg = int(f.get_tensor(f"{pfx}.up_proj.mcg").item())
            d_mcg = int(f.get_tensor(f"{pfx}.down_proj.mcg").item())
            if (u_mcg & 0xFFFFFFFF) != EXL3_MCG_CODEBOOK_ID or (d_mcg & 0xFFFFFFFF) != EXL3_MCG_CODEBOOK_ID:
                raise ValueError(
                    f"layer {layer_index} expert {ge}: expected mcg=0xCBAC1FED, got {u_mcg}/{d_mcg}"
                )
            u_suh = f.get_tensor(f"{pfx}.up_proj.suh").astype(np.float16, copy=False)
            if suh_in_np is None:
                suh_in_np = np.array(u_suh, dtype=np.float16, copy=True)
            elif not np.array_equal(suh_in_np, u_suh):
                raise ValueError(f"layer {layer_index} expert {ge}: up_proj.suh differs from expert {local_experts[0]}")
            svh_up_np[le] = f.get_tensor(f"{pfx}.up_proj.svh").astype(np.float16, copy=False)
            suh_dn_np[le] = f.get_tensor(f"{pfx}.down_proj.suh").astype(np.float16, copy=False)
            svh_dn_np[le] = f.get_tensor(f"{pfx}.down_proj.svh").astype(np.float16, copy=False)

            # Vectorized 16x16 tile-block permutation (zero bit repacking):
            #   up:   [K/16, N/16, 16*bits_up] -> [N/128, K/128, 8_k16, 8_n16, 16*bits_up]
            #   down: [K/16, N/16, 16*bits_dn] -> [K/128, N/128, 8_k16, 8_n16, 16*bits_dn]
            up_t = f.get_tensor(f"{pfx}.up_proj.trellis")
            raw_up_np[le] = (
                np.ascontiguousarray(
                    up_t.reshape(h_blocks, 8, local_halves, 8, 16 * bits_up).transpose(2, 0, 1, 3, 4)
                )
                .view(np.uint8)
                .reshape(-1)
            )

            dn_t = f.get_tensor(f"{pfx}.down_proj.trellis")
            raw_dn_np[le] = (
                np.ascontiguousarray(
                    dn_t.reshape(local_halves, 8, h_blocks, 8, 16 * bits_dn).transpose(0, 2, 1, 3, 4)
                )
                .view(np.uint8)
                .reshape(-1)
            )

    assert suh_in_np is not None

    expert_to_slot = slot_to_expert = slot_stamp = active_slots = None
    lru_clock = freq_table = last_seen = slot_born = cooldown = lfu_meta = layer_epoch = prefill_freq = None

    if use_elastic:
        if (
            dev.type == "cuda"
            and core_storage is not None
            and elastic_min_slots is not None
            and hasattr(core_storage, "device_allocate_named")
        ):
            w_up = core_storage.device_allocate_named(
                f"elastic-L{layer_index}-w13", (max_slots, up_slot_bytes), torch.uint8
            )
            w_dn = core_storage.device_allocate_named(
                f"elastic-L{layer_index}-w2", (max_slots, down_slot_bytes), torch.uint8
            )
        else:
            w_up = _alloc_tensor((max_slots, up_slot_bytes), torch.uint8, dev, persistent=True)
            w_dn = _alloc_tensor((max_slots, down_slot_bytes), torch.uint8, dev, persistent=True)
        src_up = hv_up[:max_slots] if hv_up is not None else torch.from_numpy(raw_up_np[:max_slots])
        src_dn = hv_dn[:max_slots] if hv_dn is not None else torch.from_numpy(raw_dn_np[:max_slots])
        w_up.copy_(src_up, non_blocking=False)
        w_dn.copy_(src_dn, non_blocking=False)
        if dev.type == "cuda":
            record_numeric_tensor(w_up)
            record_numeric_tensor(w_dn)

        if host_arena is None:
            host_w_up = torch.from_numpy(raw_up_np.copy())
            host_w_dn = torch.from_numpy(raw_dn_np.copy())
            if dev.type == "cuda":
                host_w_up = host_w_up.pin_memory()
                host_w_dn = host_w_dn.pin_memory()

        e2s_np = np.full((e_local,), -1, dtype=np.int32)
        e2s_np[:max_slots] = np.arange(max_slots, dtype=np.int32)
        s2e_np = np.arange(max_slots, dtype=np.int32)
        expert_to_slot = _copy_tensor(torch.from_numpy(e2s_np), dev)
        slot_to_expert = _copy_tensor(torch.from_numpy(s2e_np), dev)
        slot_stamp = _copy_tensor(torch.ones((max_slots,), dtype=torch.int64), dev)
        active_slots = _copy_tensor(torch.tensor([max_slots], dtype=torch.int32), dev)
        lru_clock = _copy_tensor(torch.ones((1,), dtype=torch.int64), dev)
        freq_table = _alloc_tensor((e_local,), torch.int16, dev, persistent=True, zeros=True)
        last_seen = _alloc_tensor((e_local,), torch.int32, dev, persistent=True, zeros=True)
        slot_born = _alloc_tensor((max_slots,), torch.int32, dev, persistent=True, zeros=True)
        cooldown = _alloc_tensor((e_local,), torch.int32, dev, persistent=True, zeros=True)
        lfu_meta = _alloc_tensor((8,), torch.int32, dev, persistent=True, zeros=True)
        layer_epoch = _alloc_tensor((1,), torch.int32, dev, persistent=True, zeros=True)
        prefill_freq = _alloc_tensor((e_local,), torch.int32, dev, persistent=True, zeros=True)
        if dev.type == "cuda":
            for t in (freq_table, last_seen, slot_born, cooldown, lfu_meta, layer_epoch, prefill_freq):
                record_numeric_tensor(t)
    else:
        w_up = _copy_tensor(torch.from_numpy(raw_up_np), dev)
        w_dn = _copy_tensor(torch.from_numpy(raw_dn_np), dev)

    g2l_np = np.full((num_global,), -1, dtype=np.int32)
    for le, ge in enumerate(local_experts):
        g2l_np[ge] = le

    topo = f"ep{ep_size}" if ep_size in (4, 8) else "ep"
    return Exl3RoutedExpertsWeights(
        layer_index=layer_index,
        num_global_experts=num_global,
        num_local_experts=e_local,
        max_slots=max_slots,
        hidden=hidden,
        inter=inter,
        local_inter=inter,
        local_halves=local_halves,
        topology_mode=topo,
        ep_size=ep_size,
        tp_size=1,
        ep_rank=ep_rank,
        tp_rank=0,
        local_experts=local_experts,
        bits_up=bits_up,
        bits_dn=bits_dn,
        up_slot_bytes=up_slot_bytes,
        down_slot_bytes=down_slot_bytes,
        w_up=w_up,
        w_dn=w_dn,
        suh_in=_copy_tensor(torch.from_numpy(suh_in_np), dev),
        svh_up=_copy_tensor(torch.from_numpy(svh_up_np), dev),
        suh_dn=_copy_tensor(torch.from_numpy(suh_dn_np), dev),
        svh_dn=_copy_tensor(torch.from_numpy(svh_dn_np), dev),
        out_norm=out_norm_local,
        global_to_local=_copy_tensor(torch.from_numpy(g2l_np), dev),
        static_hot=0 if (elastic_min_slots is not None or max_slots < e_local) else e_local,
        elastic_min_slots=elastic_min_slots,
        host_w_up=host_w_up,
        host_w_dn=host_w_dn,
        expert_to_slot=expert_to_slot,
        slot_to_expert=slot_to_expert,
        slot_stamp=slot_stamp,
        active_slots=active_slots,
        lru_clock=lru_clock,
        freq_table=freq_table,
        last_seen=last_seen,
        slot_born=slot_born,
        cooldown=cooldown,
        lfu_meta=lfu_meta,
        layer_epoch=layer_epoch,
        prefill_freq=prefill_freq,
    )
