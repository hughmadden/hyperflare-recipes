# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native SM89 (RTX 4090 D) Hybrid Attn=TP8 / MoE=EP2xTP4 TFQ5 (3.0 bpw) runtime.

Architecture (Path C — Single-Box Unified Server):
  - Socket 0 (GPUs 0..3): 128 popularity-striped experts, TP4 (I_local=1024, 6.0 MiB/expert)
  - Socket 1 (GPUs 4..7): 128 popularity-striped experts, TP4 (I_local=1024, 6.0 MiB/expert)
  - Decode & small prefill (T<=512): Exact-128 TinyLFU + Coalesced 24 GB/s Stage-Gather ->
    v6.2 Champion HMMA + Resident-8 Down (I_local=1024, 677 GB/s) -> 4-GPU intra-socket NODE
    i6_ring Reduce-Scatter (ZERO xGMI!) -> sharded local finalize -> single 8-GPU [2*T, 8192] AR.
  - Large prefill (T>=1024): Window-A coalesced __ldcs SM-Copy of cold experts (strict H2D-vs-P2P
    isolation!) -> EngA-v4-FastPrep (p5k3_up_prep_fast_a64 + p5k_fused_{up,down}_bm{256,320}_f16acc)
    -> 4-GPU intra-socket NODE i6_ring Reduce-Scatter (chunked, overlapped on ar_hi stream!)
    -> sharded local finalize -> 8-GPU i4_ring AllReduce + Zero-PCIe End-of-Prefill D2D install.
  - Elastic VMM v2: S=96<->32 (16 bands x 4 slots x 6 MiB = 24 MiB/L/band = 24.192 GiB/GPU -> ~4.0M KV).
  - Pure ELF64 cubin compiled on-the-fly with disk caching (CUDA_DISABLE_JIT=1 native, 0 B spills).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import torch
from cuda.bindings import driver as cu

from .ergo_tfq5_ep8_sm89 import (
    _check_cu,
    _ptr,
    find_nvcc,
    get_ep8_ar_stream,
    get_ep8_copy_stream,
    launch,
)

_CU_DIR = Path(__file__).resolve().parent
_SOURCE = _CU_DIR / "ergo_tfq5_ep2tp4_sm89.cu"
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MOD_CACHE: dict[int, tuple[object, dict[str, object]]] = {}
_DUMMY_CACHE: dict[int, dict[str, torch.Tensor]] = {}
_SOCK_RANK_BY_DEVICE: dict[int, int] = {}

_KERNEL_NAMES = (
    "ep2tp4_route_group_bm8",
    "ep2tp4_route_group_bm16",
    "ep2tp4_route_group_bm32",
    "ep2tp4_route_group_bm64",
    "ep2tp4_route_group_bm128",
    "ep2tp4_route_group_bm256",
    "ep2tp4_route_group_bm320",
    "ep2tp4_local_finalize_bf16",
    "ep2tp4_rms_scales",
    "ep2tp4_rms_scale_mix",
    "ep2tp4_v6_up_bm8_sk",
    "ep2tp4_v6_up_bm16_sk",
    "ep2tp4_v6_up_bm16_nosk",
    "ep2tp4_v6_up_bm32_sk",
    "ep2tp4_v6_up_bm32_nosk",
    "ep2tp4_v6_down_bm16_br1",
    "ep2tp4_v6_down_bm32_br1",
    "ep2tp4_decode_lru_plan",
    "ep2tp4_decode_lru_gather",
    "ep2tp4_prefill_stage_plan",
    "ep2tp4_sm_copy_coalesced",
    "ep2tp4_p5k3_up_prep_fast_a64",
    "ep2tp4_p5k_fused_up_bm256_f16acc",
    "ep2tp4_p5k_fused_up_bm320_f16acc",
    "ep2tp4_p5k_fused_down_bm256_f16acc",
    "ep2tp4_p5k_fused_down_bm320_f16acc",
    "ep2tp4_prefill_accum_freq",
    "ep2tp4_prefill_d2d_install_plan",
    "ep2tp4_prefill_d2d_copy",
    "ep2tp4_parallax_lfu_plan",
    "ep2tp4_parallax_layer_exit",
    "ep2tp4_parallax_async_sm_copy_cs",
    "ep2tp4_parallax_dekker_commit",
    "ep2tp4_zeroshot_prefetch_plan",
    "ep2tp4_tinylfu_stage_gather_plan",
)

# 2048-int32 plan_buf offsets matching ep2tp4_prefill_stage_plan
_PLAN_PASS1_G2L = 0
_PLAN_PASS2_G2L = 256
_PLAN_PASS1_E2S = 512
_PLAN_PASS2_E2S = 640
_PLAN_ALL_E2S = 768
_PLAN_FILL_SRC = 896
_PLAN_FILL_DST = 1024
_PLAN_STAGE_A_SRC = 1152
_PLAN_STAGE_A_DST = 1280
_PLAN_STAGE_B_SRC = 1408
_PLAN_STAGE_B_DST = 1536
_PLAN_NUM_FILL = 1664
_PLAN_NUM_A = 1665
_PLAN_NUM_B = 1666

# 256-int32 zs_plan_buf offsets (single buffer kept live across copy_stream -> ep2tp4_ce_prefetch_join -> run_decode!)
_ZS_PREF_SLOT = 0
_ZS_PREF_SRC = 128
_ZS_PREF_DST = 160
_ZS_NUM_PREF = 192

_P5K_SMEM_BYTES = 15872 + 128 * 128 * 4  # 81,408 B


def _dummy_tensors(device: torch.device) -> dict[str, torch.Tensor]:
    """Per-device distinct 1-element dummy buffers so custom_ops never alias mutated args."""
    ordinal = int(device.index if device.index is not None else torch.cuda.current_device())
    cached = _DUMMY_CACHE.get(ordinal)
    if cached is None:
        from ignition.preparation.persistent import persistent_zeros

        cached = {
            "stage": persistent_zeros((1,), torch.int32, device),
            "host": persistent_zeros((1,), torch.int32, device),
            "e2s": persistent_zeros((1,), torch.int32, device),
            "s2e": persistent_zeros((1,), torch.int32, device),
            "stamp": persistent_zeros((1,), torch.int64, device),
            "clk": persistent_zeros((1,), torch.int64, device),
            "active": persistent_zeros((1,), torch.int32, device),
            "freq": persistent_zeros((1,), torch.int32, device),
            "lfu": persistent_zeros((1,), torch.int32, device),
            "plan": persistent_zeros((1,), torch.int32, device),
            "pfreq": persistent_zeros((1,), torch.int32, device),
            "zs_slot": persistent_zeros((1,), torch.int32, device),
            "zs_num": persistent_zeros((1,), torch.int32, device),
        }
        _DUMMY_CACHE[ordinal] = cached
    return cached


def compile_ep2tp4_cubin(capability: tuple[int, int] = (8, 9), *, force: bool = False) -> bytes:
    if not force:
        cached = _CUBIN_CACHE.get(capability)
        if cached is not None:
            return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing EP2xTP4 CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = find_nvcc()
    ver = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    arch = f"sm_{capability[0]}{capability[1]}a" if capability >= (12, 0) else f"sm_{capability[0]}{capability[1]}"
    digest = hashlib.sha256(arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes).hexdigest()[:24]

    cache_root = Path(os.environ.get("B12X_SM89_CUBIN_CACHE", Path.home() / ".cache" / "b12x_sm89_cubins"))
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"ergo_tfq5_ep2tp4_{arch}_{digest}.cubin"
    if not force and out_path.is_file():
        data = out_path.read_bytes()
        if data.startswith(b"\x7fELF"):
            _CUBIN_CACHE[capability] = data
            return data

    tmp_path = cache_root / f".{out_path.name}.{os.getpid()}.tmp"
    try:
        subprocess.run(
            [
                nvcc,
                "-O3",
                "--use_fast_math",
                "-std=c++17",
                "--cubin",
                f"-arch={arch}",
                "-o",
                str(tmp_path),
                str(_SOURCE),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = tmp_path.read_bytes()
        if not data.startswith(b"\x7fELF"):
            raise RuntimeError("nvcc did not produce an ELF64 cubin")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    _CUBIN_CACHE[capability] = data
    return data


def load_ep2tp4_functions(device: torch.device | int, *, force: bool = False) -> dict[str, object]:
    ordinal = int(device.index if isinstance(device, torch.device) else device)
    if not force:
        cached = _MOD_CACHE.get(ordinal)
        if cached is not None:
            return cached[1]
    with torch.cuda.device(ordinal):
        _ = torch.empty(1, device=f"cuda:{ordinal}")
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_ep2tp4_cubin(cap, force=force)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(ergo_tfq5_ep2tp4_sm89)")
        fns: dict[str, object] = {}
        for name in _KERNEL_NAMES:
            res_f, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(res_f, f"cuModuleGetFunction({name})")
            if "p5k_fused_" in name:
                (res_a,) = cu.cuFuncSetAttribute(
                    fn,
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    98304,
                )
                _check_cu(res_a, f"cuFuncSetAttribute({name})")
            fns[name] = fn
        _MOD_CACHE[ordinal] = (mod, fns)
        return fns


def ep2tp4_route_cap(tokens: int, top_k: int, *, sock_world: int, is_prefill: bool, chunk_rows: int = 4096) -> int:
    """Return static, sock_world-aligned (and chunk_rows-aligned when > chunk_rows) compacted route capacity."""
    full_cap = tokens * top_k
    if not is_prefill or tokens <= 512:
        cap = ((full_cap + sock_world - 1) // sock_world) * sock_world
        return max(cap, sock_world)
    raw_mult = os.environ.get("FLARE_ERGO_EP2TP4_PREFILL_ROUTE_MULT", "5.0").strip()
    mult = float(raw_mult) if raw_mult else 5.0
    cap = min(full_cap, int(round(tokens * mult)))
    align = chunk_rows if cap > chunk_rows else sock_world
    cap = ((cap + align - 1) // align) * align
    if cap > full_cap:
        cap = ((full_cap + align - 1) // align) * align
    return max(cap, sock_world)


def select_ep2tp4_decode_schedule(max_tokens: int, hidden: int, local_inter: int) -> tuple[int, int]:
    """Select optimal (bm, ksplit) for v6_dec at I_local=1024, E_local=128."""
    del local_inter
    n_bc = hidden // 128

    def _fit_div(target: int) -> int:
        k = min(target, n_bc)
        while k > 1 and n_bc % k != 0:
            k -= 1
        return max(1, k)

    if max_tokens <= 4:
        return 8, _fit_div(16)
    if max_tokens <= 18:
        return 16, _fit_div(16)
    if max_tokens <= 36:
        return 16, _fit_div(8)
    if max_tokens <= 72:
        return 32, _fit_div(8)
    if max_tokens <= 288:
        return 32, _fit_div(4)
    return 32, 1


def resolve_ep2tp4_admit_threshold(max_tokens: int) -> int:
    """Data-proven Stage 1B threshold: pure LRU (0) for T<=18, Exact-128 TinyLFU (4) for T>=36."""
    raw = os.environ.get("FLARE_ERGO_EP2TP4_ADMIT_THRESHOLD", "").strip()
    if raw:
        return max(0, int(raw))
    return 0 if max_tokens <= 18 else 4


def is_ep2tp4_d2d_install_enabled() -> bool:
    return os.environ.get("FLARE_ERGO_EP2TP4_D2D_INSTALL", "1").strip().lower() not in (
        "0", "false", "no", "off"
    )


def _resolve_prefill_bm() -> int:
    raw = os.environ.get("FLARE_ERGO_EP2TP4_PREFILL_BM", "320").strip()
    bm = int(raw) if raw else 320
    return 320 if bm >= 320 else 256


def is_ep2tp4_zs_prefetch_enabled() -> bool:
    return os.environ.get("FLARE_ERGO_EP2TP4_ZS_PREFETCH", "1").strip().lower() not in (
        "0", "false", "no", "off"
    )


def resolve_ep2tp4_zs_budget(max_tokens: int, stage_cap: int) -> int:
    """Data-proven Wave 9A k=0.5 budget: B=1 for T<=18 (B1W1/B1W9), B=2 for T>18 (B4W9/B16W9)."""
    raw = os.environ.get("FLARE_ERGO_EP2TP4_ZS_BUDGET", "").strip()
    if raw and raw.lower() != "auto":
        b = max(0, int(raw))
    else:
        b = 1 if max_tokens <= 18 else 2
    max_safe = max(0, stage_cap // 2)
    return min(b, max_safe)


def resolve_ep2tp4_zs_tau() -> float:
    raw = os.environ.get("FLARE_ERGO_EP2TP4_ZS_TAU", "0.02").strip()
    return float(raw) if raw else 0.02


def is_ep2tp4_zs_global_only() -> bool:
    return os.environ.get("FLARE_ERGO_EP2TP4_ZS_GLOBAL_ONLY", "1").strip().lower() not in (
        "0", "false", "no", "off"
    )


def resolve_ep2tp4_zs_copy_ctas() -> int:
    raw = os.environ.get("FLARE_ERGO_EP2TP4_ZS_COPY_CTAS", "4").strip()
    return max(1, int(raw)) if raw else 4


# ============================================================================
# Custom Ops (Dynamo / AOT / CUDA_DISABLE_JIT=1 safe — zero Optional mutates!)
# ============================================================================


@torch.library.custom_op(
    "flare::ergo_ep2tp4_dyn_prefetch_all",
    mutates_args=("dep", "plan_buf", "tok", "stage_buf", "vram_w_packed", "expert_to_slot", "slot_to_expert", "slot_stamp", "lru_clock"),
)
def _ergo_ep2tp4_dyn_prefetch_all_op(
    dep: torch.Tensor,
    plan_buf: torch.Tensor,
    tok: torch.Tensor,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    lru_clock: torch.Tensor,
    host_w_packed: torch.Tensor,
    vram_w_packed: torch.Tensor,
    stage_buf: torch.Tensor,
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    stage_cap: int,
    copy_ctas: int,
) -> None:
    del tok
    dev = dep.device
    fns = load_ep2tp4_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    main_ptr = int(main_stream.cuda_stream)
    _, copy_ext = get_ep8_copy_stream(dev)
    copy_ptr = int(copy_ext.cuda_stream)

    launch(
        fns["ep2tp4_prefill_stage_plan"],
        (1, 1, 1),
        (256, 1, 1),
        main_ptr,
        [
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(_ptr(active_slots)),
            ctypes.c_uint64(_ptr(expert_to_slot)),
            ctypes.c_uint64(_ptr(slot_to_expert)),
            ctypes.c_uint64(_ptr(slot_stamp)),
            ctypes.c_uint64(_ptr(lru_clock)),
            ctypes.c_uint64(_ptr(plan_buf)),
            ctypes.c_uint32(num_global_experts),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(stage_cap),
            ctypes.c_uint32(stage_cap),  # half_a_cap = stage_cap -> ALL cold experts in Window A!
            ctypes.c_uint32(0),          # k_spare = 0
        ],
    )
    copy_ext.wait_stream(main_stream)
    slab_words = int(vram_w_packed.shape[1])
    u4_per_expert = slab_words // 4
    base_plan = _ptr(plan_buf)
    # 1. Cold-boot / Elastic-grow VRAM fill (0 work once warm)
    launch(
        fns["ep2tp4_sm_copy_coalesced"],
        (copy_ctas, 1, 1),
        (256, 1, 1),
        copy_ptr,
        [
            ctypes.c_uint64(_ptr(host_w_packed)),
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(base_plan + _PLAN_FILL_SRC * 4),
            ctypes.c_uint64(base_plan + _PLAN_FILL_DST * 4),
            ctypes.c_uint64(base_plan + _PLAN_NUM_FILL * 4),
            ctypes.c_uint64(u4_per_expert),
        ],
    )
    # 2. Stage all cold experts into stage_buf (192 MiB = 32 x 6 MiB, overlapped with Attn!)
    launch(
        fns["ep2tp4_sm_copy_coalesced"],
        (copy_ctas, 1, 1),
        (256, 1, 1),
        copy_ptr,
        [
            ctypes.c_uint64(_ptr(host_w_packed)),
            ctypes.c_uint64(_ptr(stage_buf)),
            ctypes.c_uint64(base_plan + _PLAN_STAGE_A_SRC * 4),
            ctypes.c_uint64(base_plan + _PLAN_STAGE_A_DST * 4),
            ctypes.c_uint64(base_plan + _PLAN_NUM_A * 4),
            ctypes.c_uint64(u4_per_expert),
        ],
    )


@_ergo_ep2tp4_dyn_prefetch_all_op.register_fake
def _fake_ergo_ep2tp4_dyn_prefetch_all_op(
    dep, plan_buf, tok, global_to_local, active_slots, expert_to_slot, slot_to_expert, slot_stamp, lru_clock,
    host_w_packed, vram_w_packed, stage_buf,
    num_global_experts, num_local_experts, max_slots, stage_cap, copy_ctas,
):
    return None


@torch.library.custom_op("flare::ergo_ep2tp4_ce_prefetch_join", mutates_args=("dep", "stage_buf"))
def _ergo_ep2tp4_ce_prefetch_join_op(dep: torch.Tensor, tok: torch.Tensor, stage_buf: torch.Tensor) -> None:
    del tok, stage_buf
    _, copy_ext = get_ep8_copy_stream(dep.device)
    torch.cuda.current_stream(dep.device).wait_stream(copy_ext)


@_ergo_ep2tp4_ce_prefetch_join_op.register_fake
def _fake_ergo_ep2tp4_ce_prefetch_join_op(dep, tok, stage_buf):
    return None


def ep2tp4_ce_prefetch_join(dep: torch.Tensor, tok: torch.Tensor, stage_buf: torch.Tensor) -> None:
    _ergo_ep2tp4_ce_prefetch_join_op(dep, tok, stage_buf)


@torch.library.custom_op(
    "flare::ergo_ep2tp4_zs_prefetch_start",
    mutates_args=("dep", "zs_plan_buf", "stage_buf"),
)
def _ergo_ep2tp4_zs_prefetch_start_op(
    dep: torch.Tensor,
    pred_logits: torch.Tensor,
    router_bias: torch.Tensor,
    valid_tokens: torch.Tensor,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor,
    expert_to_slot: torch.Tensor,
    host_w_packed: torch.Tensor,
    stage_buf: torch.Tensor,
    zs_plan_buf: torch.Tensor,
    has_active_slots: bool,
    top_k: int,
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    budget_B: int,
    margin_tau: float,
    copy_ctas: int,
) -> None:
    dev = dep.device
    fns = load_ep2tp4_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    main_ptr = int(main_stream.cuda_stream)
    _, copy_ext = get_ep8_copy_stream(dev)
    copy_ptr = int(copy_ext.cuda_stream)
    if pred_logits.dtype != torch.float32:
        raise TypeError(f"ep2tp4_zeroshot_prefetch_plan requires FP32 pred_logits, got {pred_logits.dtype}")
    max_tokens = int(pred_logits.shape[0])
    active_ptr = _ptr(active_slots) if has_active_slots else 0
    base = _ptr(zs_plan_buf)
    slot_ptr = base + _ZS_PREF_SLOT * 4
    src_ptr = base + _ZS_PREF_SRC * 4
    dst_ptr = base + _ZS_PREF_DST * 4
    num_ptr = base + _ZS_NUM_PREF * 4

    launch(
        fns["ep2tp4_zeroshot_prefetch_plan"],
        (1, 1, 1),
        (256, 1, 1),
        main_ptr,
        [
            ctypes.c_uint64(_ptr(pred_logits)),
            ctypes.c_uint64(_ptr(router_bias)),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(active_ptr),
            ctypes.c_uint64(_ptr(expert_to_slot)),
            ctypes.c_uint64(slot_ptr),
            ctypes.c_uint64(src_ptr),
            ctypes.c_uint64(dst_ptr),
            ctypes.c_uint64(num_ptr),
            ctypes.c_uint32(max_tokens),
            ctypes.c_uint32(top_k),
            ctypes.c_uint32(num_global_experts),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(budget_B),
            ctypes.c_float(margin_tau),
        ],
    )
    copy_ext.wait_stream(main_stream)
    slab_words = int(host_w_packed.shape[1])
    u4_per_expert = slab_words // 4
    launch(
        fns["ep2tp4_parallax_async_sm_copy_cs"],
        (copy_ctas, 1, 1),
        (256, 1, 1),
        copy_ptr,
        [
            ctypes.c_uint64(_ptr(host_w_packed)),
            ctypes.c_uint64(_ptr(stage_buf)),
            ctypes.c_uint64(src_ptr),
            ctypes.c_uint64(dst_ptr),
            ctypes.c_uint64(num_ptr),
            ctypes.c_uint64(u4_per_expert),
        ],
    )


@_ergo_ep2tp4_zs_prefetch_start_op.register_fake
def _fake_ergo_ep2tp4_zs_prefetch_start_op(
    dep, pred_logits, router_bias, valid_tokens, global_to_local, active_slots, expert_to_slot,
    host_w_packed, stage_buf, zs_plan_buf,
    has_active_slots, top_k, num_global_experts, num_local_experts, max_slots, budget_B, margin_tau, copy_ctas,
):
    return None


@torch.library.custom_op(
    "flare::ergo_ep2tp4_decode_moe",
    mutates_args=(
        "partial_routes",
        "route_to_pos",
        "vram_w_packed",
        "stage_buf",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "lru_clock",
        "freq_table",
        "lfu_meta",
        "scratch",
    ),
)
def _ergo_ep2tp4_decode_moe_op(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    valid_tokens: torch.Tensor,
    global_to_local: torch.Tensor,
    vram_w_packed: torch.Tensor,
    stage_buf: torch.Tensor,
    host_w_packed: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    lru_clock: torch.Tensor,
    active_slots: torch.Tensor,
    freq_table: torch.Tensor,
    lfu_meta: torch.Tensor,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    zs_plan_buf: torch.Tensor,
    partial_routes: torch.Tensor,
    route_to_pos: torch.Tensor,
    scratch: list[torch.Tensor],
    has_host_cache: bool,
    has_stage_buf: bool,
    has_active_slots: bool,
    has_zs_prefetch: bool,
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    local_inter: int,
    r_cap: int,
    bm: int,
    ksplit: int,
    admit_threshold: int,
    reset_window: int,
) -> None:
    dev = x_bf16.device
    fns = load_ep2tp4_functions(dev)
    sp = int(torch.cuda.current_stream(dev).cuda_stream)
    max_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])

    (
        d_counts, d_offsets, d_total, sorted_tok, sorted_ridx, tasks, num_tasks,
        work_ctr, act_rot, act_bc_sc, sk_partials, sk_barrier,
        step_e2s, v_src, v_dst, n_v, s_src, s_dst, n_s, d2d_src, d2d_dst, n_d2d,
    ) = scratch

    active_ptr = _ptr(active_slots) if has_active_slots else 0
    stage_ptr = _ptr(stage_buf) if has_stage_buf else 0
    host_ptr = _ptr(host_w_packed) if has_host_cache else 0

    if has_host_cache:
        stage_cap = int(stage_buf.shape[0]) if has_stage_buf else 0
        slab_words = int(vram_w_packed.shape[1])
        u4_per_expert = slab_words // 4
        launch(
            fns["ep2tp4_tinylfu_stage_gather_plan"],
            (1, 1, 1),
            (256, 1, 1),
            sp,
            [
                ctypes.c_uint64(_ptr(topk_ids)),
                ctypes.c_uint64(_ptr(valid_tokens)),
                ctypes.c_uint64(_ptr(global_to_local)),
                ctypes.c_uint64(active_ptr),
                ctypes.c_uint64(_ptr(expert_to_slot)),
                ctypes.c_uint64(_ptr(slot_to_expert)),
                ctypes.c_uint64(_ptr(slot_stamp)),
                ctypes.c_uint64(_ptr(lru_clock)),
                ctypes.c_uint64(_ptr(freq_table)),
                ctypes.c_uint64(_ptr(lfu_meta)),
                ctypes.c_uint64(_ptr(step_e2s)),
                ctypes.c_uint64(_ptr(v_src)),
                ctypes.c_uint64(_ptr(v_dst)),
                ctypes.c_uint64(_ptr(n_v)),
                ctypes.c_uint64(_ptr(s_src)),
                ctypes.c_uint64(_ptr(s_dst)),
                ctypes.c_uint64(_ptr(n_s)),
                ctypes.c_uint64((_ptr(zs_plan_buf) + _ZS_PREF_SLOT * 4) if (has_zs_prefetch and has_stage_buf) else 0),
                ctypes.c_uint64((_ptr(zs_plan_buf) + _ZS_NUM_PREF * 4) if (has_zs_prefetch and has_stage_buf) else 0),
                ctypes.c_uint64(_ptr(d2d_src) if (has_zs_prefetch and has_stage_buf) else 0),
                ctypes.c_uint64(_ptr(d2d_dst) if (has_zs_prefetch and has_stage_buf) else 0),
                ctypes.c_uint64(_ptr(n_d2d) if (has_zs_prefetch and has_stage_buf) else 0),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(num_global_experts),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(max_slots),
                ctypes.c_uint32(stage_cap),
                ctypes.c_uint32(admit_threshold),
                ctypes.c_uint32(reset_window),
            ],
        )
        if has_zs_prefetch and has_stage_buf and stage_cap > 0:
            launch(
                fns["ep2tp4_prefill_d2d_copy"],
                (32, 1, 1),
                (256, 1, 1),
                sp,
                [
                    ctypes.c_uint64(stage_ptr),
                    ctypes.c_uint64(_ptr(vram_w_packed)),
                    ctypes.c_uint64(_ptr(d2d_src)),
                    ctypes.c_uint64(_ptr(d2d_dst)),
                    ctypes.c_uint64(_ptr(n_d2d)),
                    ctypes.c_uint64(u4_per_expert),
                ],
            )
        launch(
            fns["ep2tp4_decode_lru_gather"],
            (32, 1, 1),
            (256, 1, 1),
            sp,
            [
                ctypes.c_uint64(host_ptr),
                ctypes.c_uint64(_ptr(vram_w_packed)),
                ctypes.c_uint64(_ptr(v_src)),
                ctypes.c_uint64(_ptr(v_dst)),
                ctypes.c_uint64(_ptr(n_v)),
                ctypes.c_uint64(u4_per_expert),
            ],
        )
        if has_stage_buf and stage_cap > 0:
            launch(
                fns["ep2tp4_decode_lru_gather"],
                (32, 1, 1),
                (256, 1, 1),
                sp,
                [
                    ctypes.c_uint64(host_ptr),
                    ctypes.c_uint64(stage_ptr),
                    ctypes.c_uint64(_ptr(s_src)),
                    ctypes.c_uint64(_ptr(s_dst)),
                    ctypes.c_uint64(_ptr(n_s)),
                    ctypes.c_uint64(u4_per_expert),
                ],
            )
        e2s_ptr = _ptr(step_e2s)
    else:
        e2s_ptr = 0

    launch(
        fns[f"ep2tp4_route_group_bm{bm}"],
        (1, 1, 1),
        (256, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(topk_ids)),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(e2s_ptr),
            ctypes.c_uint64(active_ptr),
            ctypes.c_uint32(max_tokens),
            ctypes.c_uint32(top_k),
            ctypes.c_uint32(num_global_experts),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(r_cap),
            ctypes.c_uint64(_ptr(d_counts)),
            ctypes.c_uint64(_ptr(d_offsets)),
            ctypes.c_uint64(_ptr(d_total)),
            ctypes.c_uint64(_ptr(sorted_tok)),
            ctypes.c_uint64(_ptr(sorted_ridx)),
            ctypes.c_uint64(_ptr(route_to_pos)),
            ctypes.c_uint64(_ptr(tasks)),
            ctypes.c_uint64(_ptr(num_tasks)),
            ctypes.c_uint64(_ptr(work_ctr)),
        ],
    )

    sk_tag = "sk" if ksplit > 1 else "nosk"
    up_name = f"ep2tp4_v6_up_bm{bm}_{sk_tag}"
    dn_name = f"ep2tp4_v6_down_bm{16 if bm <= 16 else 32}_br1"
    u_ctas = 570 if bm == 8 else 456
    launch(
        fns[up_name],
        (u_ctas, 1, 1),
        (256, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(stage_ptr),
            ctypes.c_uint64(host_ptr),
            ctypes.c_uint64(_ptr(sc_up)),
            ctypes.c_uint64(_ptr(su_up)),
            ctypes.c_uint64(_ptr(sv_up)),
            ctypes.c_uint64(_ptr(su_dn)),
            ctypes.c_uint64(_ptr(lut_fp16)),
            ctypes.c_uint64(_ptr(x_bf16)),
            ctypes.c_uint64(_ptr(sorted_tok)),
            ctypes.c_uint64(_ptr(tasks)),
            ctypes.c_uint64(_ptr(num_tasks)),
            ctypes.c_uint64(_ptr(act_rot)),
            ctypes.c_uint64(_ptr(act_bc_sc)),
            ctypes.c_uint64(_ptr(sk_partials)),
            ctypes.c_uint64(_ptr(sk_barrier)),
            ctypes.c_uint64(_ptr(work_ctr)),
            ctypes.c_uint32(hidden),
            ctypes.c_uint32(local_inter),
            ctypes.c_uint32(r_cap),
            ctypes.c_uint32(ksplit),
        ],
    )
    launch(
        fns[dn_name],
        (456, 1, 1),
        (256, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(stage_ptr),
            ctypes.c_uint64(host_ptr),
            ctypes.c_uint64(_ptr(sc_dn)),
            ctypes.c_uint64(_ptr(sv_dn)),
            ctypes.c_uint64(_ptr(lut_fp16)),
            ctypes.c_uint64(_ptr(act_rot)),
            ctypes.c_uint64(_ptr(act_bc_sc)),
            ctypes.c_uint64(0),  # direct compact pos!
            ctypes.c_uint64(_ptr(tasks)),
            ctypes.c_uint64(_ptr(num_tasks)),
            ctypes.c_uint64(_ptr(partial_routes)),
            ctypes.c_uint64(_ptr(work_ctr)),
            ctypes.c_uint32(hidden),
            ctypes.c_uint32(local_inter),
        ],
    )


@_ergo_ep2tp4_decode_moe_op.register_fake
def _fake_ergo_ep2tp4_decode_moe_op(
    x_bf16, topk_ids, valid_tokens, global_to_local, vram_w_packed, stage_buf, host_w_packed,
    expert_to_slot, slot_to_expert, slot_stamp, lru_clock, active_slots, freq_table, lfu_meta,
    sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn, lut_fp16, zs_plan_buf,
    partial_routes, route_to_pos, scratch,
    has_host_cache, has_stage_buf, has_active_slots, has_zs_prefetch,
    num_global_experts, num_local_experts, max_slots, hidden, local_inter, r_cap, bm, ksplit,
    admit_threshold, reset_window,
):
    return None


@torch.library.custom_op(
    "flare::ergo_ep2tp4_prefill_moe",
    mutates_args=("partial_routes", "route_to_pos", "prefill_freq", "scratch"),
)
def _ergo_ep2tp4_prefill_moe_op(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    valid_tokens: torch.Tensor,
    global_to_local: torch.Tensor,
    vram_w_packed: torch.Tensor,
    stage_buf: torch.Tensor,
    host_w_packed: torch.Tensor,
    plan_buf: torch.Tensor,
    active_slots: torch.Tensor,
    prefill_freq: torch.Tensor,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_e4m3: torch.Tensor,
    partial_routes: torch.Tensor,
    route_to_pos: torch.Tensor,
    scratch: list[torch.Tensor],
    has_host_cache: bool,
    has_stage_buf: bool,
    has_plan_buf: bool,
    has_active_slots: bool,
    has_prefill_freq: bool,
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    local_inter: int,
    r_cap: int,
    bm: int,
    accum_freq: bool,
) -> None:
    dev = x_bf16.device
    fns = load_ep2tp4_functions(dev)
    sp = int(torch.cuda.current_stream(dev).cuda_stream)
    max_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])

    d_counts, d_offsets, d_total, sorted_tok, sorted_ridx, tasks, num_tasks, a_rot, a_sc, act_rot, act_sc = scratch
    e2s_ptr = (_ptr(plan_buf) + _PLAN_ALL_E2S * 4) if has_plan_buf else 0
    active_ptr = _ptr(active_slots) if has_active_slots else 0
    stage_ptr = _ptr(stage_buf) if has_stage_buf else 0
    host_ptr = _ptr(host_w_packed) if has_host_cache else 0

    launch(
        fns[f"ep2tp4_route_group_bm{bm}"],
        (1, 1, 1),
        (256, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(topk_ids)),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(e2s_ptr),
            ctypes.c_uint64(active_ptr),
            ctypes.c_uint32(max_tokens),
            ctypes.c_uint32(top_k),
            ctypes.c_uint32(num_global_experts),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(r_cap),
            ctypes.c_uint64(_ptr(d_counts)),
            ctypes.c_uint64(_ptr(d_offsets)),
            ctypes.c_uint64(_ptr(d_total)),
            ctypes.c_uint64(_ptr(sorted_tok)),
            ctypes.c_uint64(_ptr(sorted_ridx)),
            ctypes.c_uint64(_ptr(route_to_pos)),
            ctypes.c_uint64(_ptr(tasks)),
            ctypes.c_uint64(_ptr(num_tasks)),
            ctypes.c_uint64(0),
        ],
    )
    if accum_freq and has_prefill_freq:
        launch(
            fns["ep2tp4_prefill_accum_freq"],
            (1, 1, 1),
            (256, 1, 1),
            sp,
            [
                ctypes.c_uint64(_ptr(topk_ids)),
                ctypes.c_uint64(_ptr(valid_tokens)),
                ctypes.c_uint64(_ptr(global_to_local)),
                ctypes.c_uint64(_ptr(prefill_freq)),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(num_global_experts),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(0),
            ],
        )

    launch(
        fns["ep2tp4_p5k3_up_prep_fast_a64"],
        (456, 1, 1),
        (256, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(x_bf16)),
            ctypes.c_uint64(_ptr(su_up)),
            ctypes.c_uint64(_ptr(sorted_tok)),
            ctypes.c_uint64(_ptr(d_counts)),
            ctypes.c_uint64(_ptr(d_offsets)),
            ctypes.c_uint64(_ptr(a_rot)),
            ctypes.c_uint64(_ptr(a_sc)),
            ctypes.c_uint32(0),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(hidden),
        ],
    )

    max_tasks_grid = num_local_experts + (r_cap + bm - 1) // bm
    launch(
        fns[f"ep2tp4_p5k_fused_up_bm{bm}_f16acc"],
        (local_inter // 128, max_tasks_grid, 1),
        (512, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(stage_ptr),
            ctypes.c_uint64(host_ptr),
            ctypes.c_uint64(_ptr(sc_up)),
            ctypes.c_uint64(_ptr(sv_up)),
            ctypes.c_uint64(_ptr(su_dn)),
            ctypes.c_uint64(_ptr(lut_e4m3)),
            ctypes.c_uint64(_ptr(a_rot)),
            ctypes.c_uint64(_ptr(a_sc)),
            ctypes.c_uint64(_ptr(tasks)),
            ctypes.c_uint64(_ptr(num_tasks)),
            ctypes.c_uint64(_ptr(act_rot)),
            ctypes.c_uint64(_ptr(act_sc)),
            ctypes.c_uint32(local_inter),
            ctypes.c_uint32(hidden),
        ],
        smem_bytes=_P5K_SMEM_BYTES,
    )

    launch(
        fns[f"ep2tp4_p5k_fused_down_bm{bm}_f16acc"],
        (hidden // 128, max_tasks_grid, 1),
        (512, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(stage_ptr),
            ctypes.c_uint64(host_ptr),
            ctypes.c_uint64(_ptr(sc_dn)),
            ctypes.c_uint64(_ptr(sv_dn)),
            ctypes.c_uint64(_ptr(lut_e4m3)),
            ctypes.c_uint64(_ptr(act_rot)),
            ctypes.c_uint64(_ptr(act_sc)),
            ctypes.c_uint64(_ptr(tasks)),
            ctypes.c_uint64(_ptr(num_tasks)),
            ctypes.c_uint64(_ptr(partial_routes)),
            ctypes.c_uint32(hidden),
            ctypes.c_uint32(local_inter),
        ],
        smem_bytes=_P5K_SMEM_BYTES,
    )


@_ergo_ep2tp4_prefill_moe_op.register_fake
def _fake_ergo_ep2tp4_prefill_moe_op(
    x_bf16, topk_ids, valid_tokens, global_to_local, vram_w_packed, stage_buf, host_w_packed,
    plan_buf, active_slots, prefill_freq, sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn, lut_e4m3,
    partial_routes, route_to_pos, scratch,
    has_host_cache, has_stage_buf, has_plan_buf, has_active_slots, has_prefill_freq,
    num_global_experts, num_local_experts, max_slots, hidden, local_inter, r_cap, bm, accum_freq,
):
    return None


@torch.library.custom_op("flare::ergo_ep2tp4_local_finalize", mutates_args=("out", "rstd_buf"))
def _ergo_ep2tp4_local_finalize_op(
    recv_shard: torch.Tensor,
    expert_out_norm: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    global_to_local: torch.Tensor,
    route_to_pos: torch.Tensor,
    valid_tokens: torch.Tensor,
    num_active_routes: torch.Tensor,
    rstd_buf: torch.Tensor,
    out: torch.Tensor,
    has_active_routes: bool,
    use_split_h: bool,
    full_ar_mode: bool,
    max_tokens: int,
    top_k: int,
    hidden: int,
    r_cap: int,
    chunk_rows: int,
    sock_world: int,
    eps: float,
) -> None:
    dev = recv_shard.device
    ordinal = int(dev.index if dev.index is not None else torch.cuda.current_device())
    sock_rank = _SOCK_RANK_BY_DEVICE.get(ordinal, ordinal % max(1, sock_world))
    fns = load_ep2tp4_functions(dev)
    sp = int(torch.cuda.current_stream(dev).cuda_stream)
    if use_split_h or full_ar_mode:
        local_rows = max(1, r_cap // max(1, sock_world))
        bpr = max(1, hidden // 1024)
        n_act_ptr = _ptr(num_active_routes) if has_active_routes else 0
        mode_u = 1 if full_ar_mode else 0
        launch(
            fns["ep2tp4_rms_scales"],
            (local_rows, 1, 1),
            (256, 1, 1),
            sp,
            [
                ctypes.c_uint64(_ptr(recv_shard)),
                ctypes.c_uint64(n_act_ptr),
                ctypes.c_uint64(_ptr(rstd_buf)),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(chunk_rows),
                ctypes.c_uint32(sock_rank),
                ctypes.c_uint32(sock_world),
                ctypes.c_uint32(mode_u),
                ctypes.c_float(eps),
            ],
        )
        launch(
            fns["ep2tp4_rms_scale_mix"],
            (bpr, max_tokens, 1),
            (256, 1, 1),
            sp,
            [
                ctypes.c_uint64(_ptr(recv_shard)),
                ctypes.c_uint64(_ptr(rstd_buf)),
                ctypes.c_uint64(_ptr(expert_out_norm)),
                ctypes.c_uint64(_ptr(topk_weights)),
                ctypes.c_uint64(_ptr(topk_ids)),
                ctypes.c_uint64(_ptr(global_to_local)),
                ctypes.c_uint64(_ptr(route_to_pos)),
                ctypes.c_uint64(_ptr(valid_tokens)),
                ctypes.c_uint64(0),
                ctypes.c_uint64(_ptr(out)),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(chunk_rows),
                ctypes.c_uint32(sock_rank),
                ctypes.c_uint32(sock_world),
                ctypes.c_uint32(mode_u),
                ctypes.c_float(1.0),
            ],
        )
        return
    launch(
        fns["ep2tp4_local_finalize_bf16"],
        (max_tokens, 1, 1),
        (256, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(recv_shard)),
            ctypes.c_uint64(_ptr(expert_out_norm)),
            ctypes.c_uint64(_ptr(topk_weights)),
            ctypes.c_uint64(_ptr(topk_ids)),
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(_ptr(route_to_pos)),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(0),
            ctypes.c_uint64(_ptr(out)),
            ctypes.c_uint32(max_tokens),
            ctypes.c_uint32(top_k),
            ctypes.c_uint32(hidden),
            ctypes.c_uint32(chunk_rows),
            ctypes.c_uint32(sock_rank),
            ctypes.c_uint32(sock_world),
            ctypes.c_float(eps),
            ctypes.c_float(1.0),
        ],
    )


@_ergo_ep2tp4_local_finalize_op.register_fake
def _fake_ergo_ep2tp4_local_finalize_op(
    recv_shard, expert_out_norm, topk_weights, topk_ids, global_to_local, route_to_pos, valid_tokens,
    num_active_routes, rstd_buf, out, has_active_routes, use_split_h, full_ar_mode,
    max_tokens, top_k, hidden, r_cap, chunk_rows, sock_world, eps,
):
    return None


@torch.library.custom_op(
    "flare::ergo_ep2tp4_prefill_d2d_install",
    mutates_args=(
        "vram_w_packed",
        "prefill_freq",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "freq_table",
        "last_seen",
        "slot_born",
        "lfu_meta",
        "scratch",
    ),
)
def _ergo_ep2tp4_prefill_d2d_install_op(
    dep: torch.Tensor,
    stage_buf: torch.Tensor,
    plan_buf: torch.Tensor,
    vram_w_packed: torch.Tensor,
    active_slots: torch.Tensor,
    prefill_freq: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    freq_table: torch.Tensor,
    last_seen: torch.Tensor,
    slot_born: torch.Tensor,
    lfu_meta: torch.Tensor,
    scratch: list[torch.Tensor],
    num_local_experts: int,
    max_slots: int,
    d2d_seed_cap: int,
) -> None:
    dev = dep.device
    fns = load_ep2tp4_functions(dev)
    sp = int(torch.cuda.current_stream(dev).cuda_stream)
    d2d_src, d2d_dst, d2d_cnt = scratch
    launch(
        fns["ep2tp4_prefill_d2d_install_plan"],
        (1, 1, 1),
        (64, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(active_slots)),
            ctypes.c_uint64(_ptr(plan_buf) + _PLAN_ALL_E2S * 4),
            ctypes.c_uint64(_ptr(prefill_freq)),
            ctypes.c_uint64(_ptr(expert_to_slot)),
            ctypes.c_uint64(_ptr(slot_to_expert)),
            ctypes.c_uint64(_ptr(slot_stamp)),
            ctypes.c_uint64(_ptr(freq_table)),
            ctypes.c_uint64(_ptr(last_seen)),
            ctypes.c_uint64(_ptr(slot_born)),
            ctypes.c_uint64(_ptr(lfu_meta)),
            ctypes.c_uint64(_ptr(d2d_src)),
            ctypes.c_uint64(_ptr(d2d_dst)),
            ctypes.c_uint64(_ptr(d2d_cnt)),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(0),  # k_spare = 0
            ctypes.c_uint32(d2d_seed_cap),
        ],
    )
    u4_per_expert = int(vram_w_packed.shape[1]) // 4
    launch(
        fns["ep2tp4_prefill_d2d_copy"],
        (64, 1, 1),
        (256, 1, 1),
        sp,
        [
            ctypes.c_uint64(_ptr(stage_buf)),
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(_ptr(d2d_src)),
            ctypes.c_uint64(_ptr(d2d_dst)),
            ctypes.c_uint64(_ptr(d2d_cnt)),
            ctypes.c_uint64(u4_per_expert),
        ],
    )


@_ergo_ep2tp4_prefill_d2d_install_op.register_fake
def _fake_ergo_ep2tp4_prefill_d2d_install_op(
    dep, stage_buf, plan_buf, vram_w_packed, active_slots, prefill_freq,
    expert_to_slot, slot_to_expert, slot_stamp, freq_table, last_seen, slot_born, lfu_meta,
    scratch, num_local_experts, max_slots, d2d_seed_cap,
):
    return None


# ============================================================================
# Prepared Module Wrapper (for moe.py & decoder.py)
# ============================================================================


class PreparedTfq5Ep2Tp4RoutedExperts:
    """Prepared Path C EP2xTP4 TFQ5 routed MoE layer (128 experts/socket, I_local=1024, 6 MiB/expert)."""

    def __init__(
        self,
        weights,
        expert_output_norm: torch.Tensor,
        *,
        max_tokens: int,
        top_k: int,
        eps: float,
        device: torch.device,
        is_prefill: bool,
        r_cap: int,
        chunk_rows: int,
        router_bias: torch.Tensor | None = None,
    ):
        self.weights = weights
        self.expert_output_norm = expert_output_norm
        self.router_bias = router_bias
        self.max_tokens = int(max_tokens)
        self.top_k = int(top_k)
        self.eps = float(eps)
        self.device = device
        self.is_prefill = bool(is_prefill)
        p5k_min = int(os.environ.get("FLARE_ERGO_EP2TP4_P5K_MIN_TOKENS", "1024") or "1024")
        self.use_p5k = bool(self.is_prefill and self.max_tokens >= p5k_min)
        self.r_cap = int(r_cap)
        self.chunk_rows = int(chunk_rows)
        ordinal = int(device.index if device.index is not None else torch.cuda.current_device())
        _SOCK_RANK_BY_DEVICE[ordinal] = int(weights.sock_rank)
        self.sock_world = int(weights.sock_world)
        self.hidden = int(weights.hidden)
        self.local_inter = int(weights.local_inter)
        self.num_global_experts = int(weights.num_global_experts)
        self.num_local_experts = int(weights.num_local_experts)
        self.max_slots = int(weights.max_slots)

        # Eagerly load cubin and create copy/ar streams BEFORE graph capture.
        load_ep2tp4_functions(device)
        get_ep8_copy_stream(device)
        get_ep8_ar_stream(device)
        self._dummies = _dummy_tensors(device)

        if self.use_p5k:
            self.bm = _resolve_prefill_bm()
            self.ksplit = 1
            self.admit_threshold = 0
            self.reset_window = 4096
        else:
            self.bm, self.ksplit = select_ep2tp4_decode_schedule(
                self.max_tokens, self.hidden, self.local_inter
            )
            self.admit_threshold = resolve_ep2tp4_admit_threshold(self.max_tokens)
            self.reset_window = int(os.environ.get("FLARE_ERGO_EP2TP4_RESET_WINDOW", "4096") or "4096")

    def _alloc_prefill_scratch(self, dev: torch.device) -> list[torch.Tensor]:
        el = self.num_local_experts
        rc = self.r_cap
        max_tasks = el + (rc + self.bm - 1) // self.bm + 8
        return [
            torch.empty((el,), dtype=torch.int32, device=dev),
            torch.empty((el,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
            torch.empty((rc,), dtype=torch.int32, device=dev),
            torch.empty((rc,), dtype=torch.int32, device=dev),
            torch.empty((max_tasks * 4,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
            torch.empty((rc, self.hidden), dtype=torch.uint8, device=dev),
            torch.empty((rc, self.hidden // 128), dtype=torch.float32, device=dev),
            torch.empty((rc, self.local_inter), dtype=torch.uint8, device=dev),
            torch.empty((rc, self.local_inter // 128), dtype=torch.float32, device=dev),
        ]

    def _alloc_decode_scratch(self, dev: torch.device) -> list[torch.Tensor]:
        el = self.num_local_experts
        rc = self.r_cap
        max_tasks = el + (rc + self.bm - 1) // self.bm + 8
        n_br_up = self.local_inter // 128
        sk_part = (
            torch.empty((self.ksplit, rc, self.local_inter), dtype=torch.float32, device=dev)
            if self.ksplit > 1
            else torch.empty((1,), dtype=torch.float32, device=dev)
        )
        sk_bar = (
            torch.zeros((max_tasks * n_br_up,), dtype=torch.int32, device=dev)
            if self.ksplit > 1
            else torch.empty((1,), dtype=torch.int32, device=dev)
        )
        return [
            torch.empty((el,), dtype=torch.int32, device=dev),                     # d_counts
            torch.empty((el,), dtype=torch.int32, device=dev),                     # d_offsets
            torch.empty((1,), dtype=torch.int32, device=dev),                      # d_total
            torch.empty((rc,), dtype=torch.int32, device=dev),                     # sorted_tok
            torch.empty((rc,), dtype=torch.int32, device=dev),                     # sorted_ridx
            torch.empty((max_tasks * 4,), dtype=torch.int32, device=dev),          # tasks
            torch.empty((1,), dtype=torch.int32, device=dev),                      # num_tasks
            torch.empty((4,), dtype=torch.int32, device=dev),                      # work_ctr
            torch.empty((rc, self.local_inter), dtype=torch.float16, device=dev),  # act_rot
            torch.empty((rc, n_br_up), dtype=torch.float32, device=dev),           # act_bc_sc
            sk_part,                                                               # sk_partials
            sk_bar,                                                                # sk_barrier
            torch.empty((el,), dtype=torch.int32, device=dev),                     # step_e2s
            torch.empty((el,), dtype=torch.int32, device=dev),                     # v_src
            torch.empty((el,), dtype=torch.int32, device=dev),                     # v_dst
            torch.empty((1,), dtype=torch.int32, device=dev),                      # n_v
            torch.empty((el,), dtype=torch.int32, device=dev),                     # s_src
            torch.empty((el,), dtype=torch.int32, device=dev),                     # s_dst
            torch.empty((1,), dtype=torch.int32, device=dev),                      # n_s
            torch.empty((el,), dtype=torch.int32, device=dev),                     # d2d_src
            torch.empty((el,), dtype=torch.int32, device=dev),                     # d2d_dst
            torch.empty((1,), dtype=torch.int32, device=dev),                      # n_d2d
        ]

    @property
    def has_cold_prefetch(self) -> bool:
        w = self.weights
        return bool(
            self.use_p5k
            and w.host_w_packed is not None
            and int(w.static_hot) == 0
            and int(w.max_slots) < int(w.num_local_experts)
        )

    @property
    def has_decode_zs_prefetch(self) -> bool:
        w = self.weights
        return bool(
            (not self.use_p5k)
            and self.router_bias is not None
            and w.host_w_packed is not None
            and w.expert_to_slot is not None
            and int(w.static_hot) == 0
            and int(w.max_slots) < int(w.num_local_experts)
            and is_ep2tp4_zs_prefetch_enabled()
        )

    def start_zs_prefetch(
        self,
        dep: torch.Tensor,
        pred_logits: torch.Tensor,
        valid_tokens: torch.Tensor,
        *,
        stage_buf: torch.Tensor,
    ) -> torch.Tensor:
        w = self.weights
        dm = self._dummies
        stage_cap = int(stage_buf.shape[0])
        budget_B = min(resolve_ep2tp4_zs_budget(self.max_tokens, stage_cap), 32)
        tau = resolve_ep2tp4_zs_tau()
        copy_ctas = resolve_ep2tp4_zs_copy_ctas()
        has_active = bool(w.active_slots is not None)
        # Single packed buffer kept live through ep2tp4_ce_prefetch_join -> run_decode so
        # Inductor can NEVER alias/free src/dst/num while copy_stream executes asynchronously!
        zs_plan_buf = torch.empty((256,), dtype=torch.int32, device=dep.device)
        _ergo_ep2tp4_zs_prefetch_start_op(
            dep,
            pred_logits,
            self.router_bias,
            valid_tokens,
            w.global_to_local,
            w.active_slots if has_active else dm["active"],
            w.expert_to_slot,
            w.host_w_packed,
            stage_buf,
            zs_plan_buf,
            has_active,
            self.top_k,
            self.num_global_experts,
            self.num_local_experts,
            self.max_slots,
            budget_B,
            tau,
            copy_ctas,
        )
        return zs_plan_buf

    def start_dyn_prefetch_all(self, dep: torch.Tensor, stage_buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weights
        stage_cap = int(stage_buf.shape[0])
        copy_ctas = int(os.environ.get("FLARE_ERGO_EP2TP4_PREFILL_COPY_CTAS", "8") or "8")
        plan_buf = torch.empty((2048,), dtype=torch.int32, device=dep.device)
        tok = torch.empty((1,), dtype=torch.int32, device=dep.device)
        _ergo_ep2tp4_dyn_prefetch_all_op(
            dep,
            plan_buf,
            tok,
            w.global_to_local,
            w.active_slots,
            w.expert_to_slot,
            w.slot_to_expert,
            w.slot_stamp,
            w.lru_clock,
            w.host_w_packed,
            w.vram_w_packed,
            stage_buf,
            self.num_global_experts,
            self.num_local_experts,
            self.max_slots,
            stage_cap,
            copy_ctas,
        )
        return plan_buf, tok

    def run_decode(
        self,
        hidden: torch.Tensor,
        topk_ids: torch.Tensor,
        valid_tokens: torch.Tensor,
        *,
        stage_buf: torch.Tensor | None = None,
        zs_plan_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.weights
        dm = self._dummies
        has_host = bool(w.host_w_packed is not None and w.expert_to_slot is not None)
        has_stage = bool(stage_buf is not None)
        has_active = bool(w.active_slots is not None)
        has_zs = bool(has_host and has_stage and zs_plan_buf is not None)
        partial_routes = torch.empty((self.r_cap, self.hidden), dtype=torch.bfloat16, device=hidden.device)
        route_to_pos = torch.empty((self.max_tokens * self.top_k,), dtype=torch.int32, device=hidden.device)
        scratch = self._alloc_decode_scratch(hidden.device)
        _ergo_ep2tp4_decode_moe_op(
            hidden,
            topk_ids,
            valid_tokens,
            w.global_to_local,
            w.vram_w_packed,
            stage_buf if has_stage else dm["stage"],
            w.host_w_packed if has_host else dm["host"],
            w.expert_to_slot if has_host else dm["e2s"],
            w.slot_to_expert if has_host else dm["s2e"],
            w.slot_stamp if has_host else dm["stamp"],
            w.lru_clock if has_host else dm["clk"],
            w.active_slots if has_active else dm["active"],
            w.freq_table if (has_host and w.freq_table is not None) else dm["freq"],
            w.lfu_meta if (has_host and w.lfu_meta is not None) else dm["lfu"],
            w.sc_up,
            w.sc_dn,
            w.su_up,
            w.sv_up,
            w.su_dn,
            w.sv_dn,
            w.lut_fp16,
            zs_plan_buf if has_zs else dm["zs_slot"],
            partial_routes,
            route_to_pos,
            scratch,
            has_host,
            has_stage,
            has_active,
            has_zs,
            self.num_global_experts,
            self.num_local_experts,
            self.max_slots,
            self.hidden,
            self.local_inter,
            self.r_cap,
            self.bm,
            self.ksplit,
            self.admit_threshold,
            self.reset_window,
        )
        return partial_routes, route_to_pos, scratch[2]

    def run_prefill(
        self,
        hidden: torch.Tensor,
        topk_ids: torch.Tensor,
        valid_tokens: torch.Tensor,
        *,
        stage_buf: torch.Tensor | None = None,
        plan_buf: torch.Tensor | None = None,
        accum_freq: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weights
        dm = self._dummies
        has_host = bool(w.host_w_packed is not None)
        has_stage = bool(stage_buf is not None)
        has_plan = bool(plan_buf is not None)
        has_active = bool(w.active_slots is not None)
        has_freq = bool(w.prefill_freq is not None)
        partial_routes = torch.empty((self.r_cap, self.hidden), dtype=torch.bfloat16, device=hidden.device)
        route_to_pos = torch.empty((self.max_tokens * self.top_k,), dtype=torch.int32, device=hidden.device)
        scratch = self._alloc_prefill_scratch(hidden.device)
        _ergo_ep2tp4_prefill_moe_op(
            hidden,
            topk_ids,
            valid_tokens,
            w.global_to_local,
            w.vram_w_packed,
            stage_buf if has_stage else dm["stage"],
            w.host_w_packed if has_host else dm["host"],
            plan_buf if has_plan else dm["plan"],
            w.active_slots if has_active else dm["active"],
            w.prefill_freq if has_freq else dm["pfreq"],
            w.sc_up,
            w.sc_dn,
            w.su_up,
            w.sv_up,
            w.su_dn,
            w.sv_dn,
            w.lut_e4m3,
            partial_routes,
            route_to_pos,
            scratch,
            has_host,
            has_stage,
            has_plan,
            has_active,
            has_freq,
            self.num_global_experts,
            self.num_local_experts,
            self.max_slots,
            self.hidden,
            self.local_inter,
            self.r_cap,
            self.bm,
            bool(accum_freq and is_ep2tp4_d2d_install_enabled()),
        )
        return partial_routes, route_to_pos

    def run_finalize(
        self,
        recv_shard: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        route_to_pos: torch.Tensor,
        valid_tokens: torch.Tensor,
        *,
        num_active_routes: torch.Tensor | None = None,
        full_ar_mode: bool = False,
    ) -> torch.Tensor:
        use_split_h = bool(self.max_tokens <= 144 or full_ar_mode)
        rstd_len = max(1, self.r_cap // max(1, self.sock_world)) if use_split_h else 1
        rstd_buf = torch.empty((rstd_len,), dtype=torch.float32, device=recv_shard.device)
        out = torch.empty((self.max_tokens, self.hidden), dtype=torch.bfloat16, device=recv_shard.device)
        has_active_routes = num_active_routes is not None
        _ergo_ep2tp4_local_finalize_op(
            recv_shard,
            self.expert_output_norm,
            topk_weights,
            topk_ids,
            self.weights.global_to_local,
            route_to_pos,
            valid_tokens,
            num_active_routes if has_active_routes else self._dummies["active"],
            rstd_buf,
            out,
            has_active_routes,
            use_split_h,
            bool(full_ar_mode),
            self.max_tokens,
            self.top_k,
            self.hidden,
            self.r_cap,
            self.chunk_rows,
            self.sock_world,
            self.eps,
        )
        return out

    def run_d2d_install(
        self,
        dep: torch.Tensor,
        *,
        stage_buf: torch.Tensor,
        plan_buf: torch.Tensor,
    ) -> None:
        w = self.weights
        if not is_ep2tp4_d2d_install_enabled() or w.host_w_packed is None or w.prefill_freq is None:
            return
        d2d_cap = int(os.environ.get("FLARE_ERGO_EP2TP4_D2D_SEED_CAP", "32") or "32")
        el = self.num_local_experts
        scratch = [
            torch.empty((el,), dtype=torch.int32, device=dep.device),
            torch.empty((el,), dtype=torch.int32, device=dep.device),
            torch.empty((1,), dtype=torch.int32, device=dep.device),
        ]
        _ergo_ep2tp4_prefill_d2d_install_op(
            dep,
            stage_buf,
            plan_buf,
            w.vram_w_packed,
            w.active_slots,
            w.prefill_freq,
            w.expert_to_slot,
            w.slot_to_expert,
            w.slot_stamp,
            w.freq_table,
            w.last_seen,
            w.slot_born,
            w.lfu_meta,
            scratch,
            self.num_local_experts,
            self.max_slots,
            d2d_cap,
        )
