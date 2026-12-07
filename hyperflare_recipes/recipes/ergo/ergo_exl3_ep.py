# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 / SM89 Mia-AiLab EXL3 (``mcg``) EP4 / EP8 routed-experts & Elastic VMM v2 runtime.

Compiles ``ep_elastic_plan.cu`` on-the-fly into a cached ELF64 cubin (``sm_120a`` on
Blackwell SM120+, ``sm_89`` on Ada) with zero ``.cubin`` artifacts in git, and exposes
torch.compile- and CUDA-graph-safe custom ops for:
  - All-VRAM & Elastic VMM v2 single-pass MoE (VRAM + dynamic ``stage_buf`` + MappedHost)
  - Zero-tax ``S == E_local`` All-VRAM fast exit in decode/prefill/D2D planners
  - Single-copy synchronous TinyLFU (``k_spare == 0`` default) & optional Parallax async
  - End-of-prefill zero-PCIe D2D working-set installation
"""

from __future__ import annotations

import ctypes
import hashlib
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

import torch

from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import (
    ERGO_RMS_EPS,
    ERGO_ROUTED_SCALE,
    Exlr8Ep8Workspace,
    compile_exlr8_ep8_cubin,
    default_prefill_r_cap as _fi_default_prefill_r_cap,
    load_exlr8_ep8_functions,
    max_tasks_bound,
    run_exlr8_ep8_moe,
    select_default_plan as _fi_select_default_plan,
)

# Must match ep_elastic_plan.cu static_asserts 1:1.
MAX_LOCAL_EXPERTS = 64
PLAN_STRIDE = 64
PLAN_PASS1_G2L_OFF = 0
PLAN_PASS2_G2L_OFF = 256
PLAN_PASS1_E2S_OFF = 512
PLAN_PASS2_E2S_OFF = 576
PLAN_FILL_SRC_OFF = 640
PLAN_FILL_DST_OFF = 704
PLAN_STAGE_A_SRC_OFF = 768
PLAN_STAGE_A_DST_OFF = 832
PLAN_STAGE_B_SRC_OFF = 896
PLAN_STAGE_B_DST_OFF = 960
PLAN_ALL_E2S_OFF = 1024
PLAN_NUM_FILL_OFF = 1088
PLAN_NUM_STAGE_A_OFF = 1089
PLAN_NUM_STAGE_B_OFF = 1090
PLAN_BUF_ELEMS = 1536

_SOURCE = Path(__file__).with_name("ep_elastic_plan.cu")
_CUBIN_CACHE: dict[str, bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}
_COPY_STREAMS: dict[int, tuple[int, torch.cuda.ExternalStream]] = {}
_DEVICE_CAPS: dict[int, tuple[int, int]] = {}
_PDL_TLS = threading.local()

_PLAN_KERNELS: tuple[str, ...] = (
    "ep_sm_copy_coalesced",
    "ep_prefill_d2d_copy",
    "ep_prefill_stage_plan",
    "ep_prefill_accum_freq",
    "ep_prefill_d2d_install_plan",
    "ep_singlecopy_lfu_plan",
    "ep_parallax_lfu_plan",
    "ep_parallax_layer_exit",
    "ep_parallax_async_sm_copy_cs",
    "ep_parallax_dekker_commit",
    "ep_decode_lru_plan",
    "ep_decode_lru_gather",
)

__all__ = (
    "ERGO_RMS_EPS",
    "ERGO_ROUTED_SCALE",
    "MAX_LOCAL_EXPERTS",
    "PLAN_STRIDE",
    "PLAN_PASS1_G2L_OFF",
    "PLAN_PASS2_G2L_OFF",
    "PLAN_PASS1_E2S_OFF",
    "PLAN_PASS2_E2S_OFF",
    "PLAN_FILL_SRC_OFF",
    "PLAN_FILL_DST_OFF",
    "PLAN_STAGE_A_SRC_OFF",
    "PLAN_STAGE_A_DST_OFF",
    "PLAN_STAGE_B_SRC_OFF",
    "PLAN_STAGE_B_DST_OFF",
    "PLAN_ALL_E2S_OFF",
    "PLAN_NUM_FILL_OFF",
    "PLAN_NUM_STAGE_A_OFF",
    "PLAN_NUM_STAGE_B_OFF",
    "PLAN_BUF_ELEMS",
    "PreparedExl3EpRoutedExperts",
    "compile_ep_elastic_cubin",
    "compile_exlr8_ep8_cubin",
    "ep_default_prefill_r_cap",
    "ep_prefetch_join",
    "get_ep_copy_stream",
    "is_exl3_ep_d2d_install_enabled",
    "is_exl3_ep_parallax_lfu_enabled",
    "load_ep_elastic_functions",
    "load_exlr8_ep8_functions",
    "resolve_exl3_k_spare",
    "resolve_exl3_plan",
    "run_exlr8_ep8_moe",
)


def _arch_for_capability(capability: tuple[int, int]) -> str:
    major, minor = int(capability[0]), int(capability[1])
    if major >= 12:
        return f"sm_{major}{minor}a"
    return f"sm_{major}{minor}"


def _find_nvcc() -> str:
    candidates = []
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(Path(cuda_home) / "bin" / "nvcc")
    which = shutil.which("nvcc")
    if which:
        candidates.append(Path(which))
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise RuntimeError("nvcc not found")


def _cubin_cache_dir() -> Path:
    raw = (
        os.environ.get("FLARE_CUBIN_CACHE", "").strip()
        or os.environ.get("B12X_SM89_CUBIN_CACHE", "").strip()
    )
    return Path(raw) if raw else (Path.home() / ".cache" / "flare_cubins")


def compile_ep_elastic_cubin(capability: tuple[int, int] = (12, 0), *, force: bool = False) -> bytes:
    """Compile ``ep_elastic_plan.cu`` into an ELF64 cubin with atomic PID-scoped disk caching."""
    arch = _arch_for_capability(capability)
    if not force:
        cached = _CUBIN_CACHE.get(arch)
        if cached is not None:
            return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing Elastic EP CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = _find_nvcc()
    ver = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    digest = hashlib.sha256(arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes).hexdigest()[:24]

    cache_root = _cubin_cache_dir()
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"ep_elastic_plan_{arch}_{digest}.cubin"
    if not force and out_path.is_file():
        data = out_path.read_bytes()
        if data.startswith(b"\x7fELF"):
            _CUBIN_CACHE[arch] = data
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
            raise RuntimeError("nvcc did not produce an ELF64 cubin for ep_elastic_plan.cu")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    _CUBIN_CACHE[arch] = data
    return data


def _check_cu(res: Any, label: str) -> None:
    import cuda.bindings.driver as cu

    status = res[0] if isinstance(res, tuple) else res
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label} failed with CUresult={status}")


def load_ep_elastic_functions(device: torch.device | int, *, force: bool = False) -> dict[str, object]:
    import cuda.bindings.driver as cu

    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    if not force and ordinal in _MODULES:
        return _MODULES[ordinal][1]
    with torch.cuda.device(ordinal):
        torch.empty(0, device=f"cuda:{ordinal}")
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_ep_elastic_cubin(cap, force=force)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(ep_elastic_plan)")
        fns: dict[str, object] = {}
        for name in _PLAN_KERNELS:
            r2, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(r2, f"cuModuleGetFunction({name})")
            fns[name] = fn
        _MODULES[ordinal] = (mod, fns)
        return fns


def _device_capability(device: torch.device | int) -> tuple[int, int] | None:
    try:
        ordinal = device.index if isinstance(device, torch.device) else int(device)
        if ordinal is None:
            ordinal = torch.cuda.current_device()
        cap = _DEVICE_CAPS.get(ordinal)
        if cap is None:
            cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
            _DEVICE_CAPS[ordinal] = cap
        return cap
    except Exception:
        return None


def _ep_pdl_enabled(device: torch.device | int) -> bool:
    """Return True when SM90+/SM120 PDL launch is supported and enabled (``FLARE_ERGO_EP_PDL``)."""
    import cuda.bindings.driver as cu

    if not hasattr(cu, "cuLaunchKernelEx") or not hasattr(cu, "CUlaunchConfig"):
        return False
    cap = _device_capability(device)
    if cap is None or cap < (9, 0):
        return False
    raw = os.environ.get("FLARE_ERGO_EP_PDL", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return True


def _get_thread_pdl_config():
    import cuda.bindings.driver as cu

    cfg = getattr(_PDL_TLS, "cfg", None)
    if cfg is None:
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        attrs = [attr]
        cfg = cu.CUlaunchConfig()
        cfg.attrs = attrs
        cfg.numAttrs = 1
        _PDL_TLS.attrs = attrs
        _PDL_TLS.cfg = cfg
    return cfg


def _launch(
    fn: object,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    stream_ptr: int,
    c_args: list,
    *,
    smem_bytes: int = 0,
    use_pdl: bool = False,
) -> None:
    import cuda.bindings.driver as cu

    arr = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
    if use_pdl:
        cfg = _get_thread_pdl_config()
        cfg.gridDimX = int(grid[0])
        cfg.gridDimY = int(grid[1])
        cfg.gridDimZ = int(grid[2])
        cfg.blockDimX = int(block[0])
        cfg.blockDimY = int(block[1])
        cfg.blockDimZ = int(block[2])
        cfg.sharedMemBytes = int(smem_bytes)
        cfg.hStream = cu.CUstream(int(stream_ptr))
        res = cu.cuLaunchKernelEx(cfg, fn, ctypes.cast(arr, ctypes.c_void_p).value, 0)
        _check_cu(res, "cuLaunchKernelEx(ep_elastic_plan, PDL)")
        return
    res = cu.cuLaunchKernel(
        fn,
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        int(smem_bytes),
        cu.CUstream(int(stream_ptr)),
        ctypes.cast(arr, ctypes.c_void_p).value,
        0,
    )
    _check_cu(res, "cuLaunchKernel(ep_elastic_plan)")


def get_ep_copy_stream(device: torch.device | int) -> tuple[int, torch.cuda.ExternalStream]:
    """Return a per-device high-priority non-blocking CUDA stream for async H2D expert staging."""
    import cuda.bindings.driver as cu

    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    cached = _COPY_STREAMS.get(ordinal)
    if cached is not None:
        return cached
    with torch.cuda.device(ordinal):
        torch.empty(0, device=f"cuda:{ordinal}")
        r_prio, _least, greatest = cu.cuCtxGetStreamPriorityRange()
        if r_prio == cu.CUresult.CUDA_SUCCESS and greatest < 0:
            res, handle = cu.cuStreamCreateWithPriority(
                cu.CUstream_flags.CU_STREAM_NON_BLOCKING, greatest
            )
        else:
            res, handle = cu.cuStreamCreate(cu.CUstream_flags.CU_STREAM_NON_BLOCKING)
        _check_cu(res, "cuStreamCreate(ep_copy_stream)")
        ptr = int(handle)
        ext = torch.cuda.ExternalStream(ptr, device=torch.device("cuda", ordinal))
        _COPY_STREAMS[ordinal] = (ptr, ext)
        return ptr, ext


def _ptr(t: torch.Tensor | None) -> int:
    return 0 if t is None else int(t.data_ptr())


def _fill_ctas_for_device(device: torch.device) -> int:
    try:
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        return max(128, sm_count * 2)
    except Exception:
        return 256


def _d2d_ctas_for_device(device: torch.device) -> int:
    try:
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        return max(64, sm_count)
    except Exception:
        return 128


def _accepts_kwarg(fn: Any, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    return kw in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def ep_default_prefill_r_cap(max_tokens: int, top_k: int, *, ep_size: int = 4) -> int:
    """EP-generalized prefill route capacity (1.0 at EP<=4, min(1.0, 3.0 / ep_size) at EP>4)."""
    eff_ep = int(ep_size)
    if eff_ep <= 0:
        raise ValueError(f"ep_size must be positive, got {ep_size}")
    full = int(max_tokens) * int(top_k)
    raw = os.environ.get("FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC", "").strip()
    if _accepts_kwarg(_fi_default_prefill_r_cap, "ep_size"):
        if eff_ep <= 4 and not raw:
            return full
        return int(_fi_default_prefill_r_cap(max_tokens, top_k, ep_size=eff_ep))
    if max_tokens <= 128:
        return full
    default_frac = 1.0 if eff_ep <= 4 else min(1.0, 3.0 / float(eff_ep))
    frac = float(raw) if raw else default_frac
    if frac >= 1.0:
        return full
    cap = int((full * frac) + 63) // 64 * 64
    return max(min(full, 1024), min(full, cap))


def resolve_exl3_plan(
    max_tokens: int,
    bits: int,
    *,
    bits_up: int | None = None,
    bits_dn: int | None = None,
    codebook: str = "mcg",
    ep_size: int = 4,
) -> dict[str, Any]:
    """Select optimal dispatch plan for Mia-AiLab EXL3 on EP4 / EP8 (defaulting prefill to ``f32acc``)."""
    kwargs: dict[str, Any] = {
        "bits_up": bits_up,
        "bits_dn": bits_dn,
        "codebook": codebook,
    }
    if _accepts_kwarg(_fi_select_default_plan, "ep_size"):
        kwargs["ep_size"] = ep_size
    plan = dict(_fi_select_default_plan(max_tokens, bits, **kwargs))

    # Default prefill accumulation on SM120 to f32acc unless explicitly overridden in env.
    if (
        plan["mode"] in ("prefill_f16acc", "prefill_f32acc")
        and not os.environ.get("FLARE_ERGO_EXLR8_PREFILL_ACC", "").strip()
    ):
        plan["mode"] = "prefill_f32acc"

    raw_ks = os.environ.get("FLARE_ERGO_EXLR8_KSPLIT", "").strip()
    if raw_ks:
        parts = [int(p.strip()) for p in raw_ks.split(",") if p.strip()]
        if len(parts) == 1:
            plan["ksplit_up"] = parts[0]
            plan["ksplit_dn"] = parts[0]
        elif len(parts) == 2:
            plan["ksplit_up"] = parts[0]
            plan["ksplit_dn"] = parts[1]
    raw_br = os.environ.get("FLARE_ERGO_EXLR8_BR", "").strip()
    if raw_br:
        plan["br"] = int(raw_br)
    raw_bm = os.environ.get("FLARE_ERGO_EXLR8_BM", "").strip()
    if raw_bm:
        plan["bm"] = int(raw_bm)
    return plan


def is_exl3_ep_parallax_lfu_enabled() -> bool:
    raw = (
        os.environ.get("FLARE_ERGO_EP_PARALLAX_LFU", "").strip()
        or os.environ.get("FLARE_ERGO_EP8_PARALLAX_LFU", "1").strip()
    ).lower()
    return raw not in ("0", "false", "no", "off")


def is_exl3_ep_d2d_install_enabled() -> bool:
    raw = (
        os.environ.get("FLARE_ERGO_EP_PREFILL_D2D_INSTALL", "").strip()
        or os.environ.get("FLARE_ERGO_EP8_PREFILL_D2D_INSTALL", "").strip()
    ).lower()
    if not raw:
        return is_exl3_ep_parallax_lfu_enabled()
    return raw not in ("0", "false", "no", "off")


def resolve_exl3_k_spare(max_slots: int) -> int:
    if not is_exl3_ep_parallax_lfu_enabled() or max_slots < 2:
        return 0
    raw = (
        os.environ.get("FLARE_ERGO_EP_PARALLAX_K_SPARE", "").strip()
        or os.environ.get("FLARE_ERGO_EP8_PARALLAX_K_SPARE", "0").strip()
    )
    k = int(raw) if raw else 0
    return max(0, min(max_slots - 1, k))


def _split_dual_stage_buf(
    stage_buf: torch.Tensor,
    up_bytes: int,
    dn_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Split flat uint8 ``stage_buf`` into contiguous ``(stage_up, stage_dn, stage_cap)`` views."""
    slot_bytes = int(up_bytes) + int(dn_bytes)
    cap = int(stage_buf.nbytes) // slot_bytes
    if cap < 1:
        raise ValueError(
            f"ep_stage_buf ({stage_buf.nbytes} B) smaller than one dual slot ({slot_bytes} B)"
        )
    flat = stage_buf.view(torch.uint8).reshape(-1)
    up_span = cap * int(up_bytes)
    dn_span = cap * int(dn_bytes)
    stage_up = flat[:up_span].view(cap, int(up_bytes))
    stage_dn = flat[up_span : up_span + dn_span].view(cap, int(dn_bytes))
    return stage_up, stage_dn, cap


def _wrap_exl3_ws(
    scratch: list[torch.Tensor],
    *,
    max_tokens: int,
    top_k: int,
    hidden: int,
    inter: int,
    max_ksplit: int,
    fp8_only: bool,
) -> Exlr8Ep8Workspace:
    ws = object.__new__(Exlr8Ep8Workspace)
    ws.device = scratch[0].device
    ws.max_tokens = int(max_tokens)
    ws.top_k = int(top_k)
    ws.hidden = int(hidden)
    ws.inter = int(inter)
    ws.max_ksplit = int(max_ksplit)
    ws.fp8_only = bool(fp8_only)
    ws.r_cap = int(scratch[0].shape[0])
    ws.sorted_ridx = scratch[0]
    ws.route_to_pos = scratch[1]
    ws.tasks = scratch[2]
    ws.num_tasks = scratch[3]
    ws.num_local_routes = scratch[4]
    ws.x_rot_buf = scratch[5]
    ws.x_sc = scratch[6]
    ws.act_rot_buf = scratch[7]
    ws.act_sc = scratch[8]
    ws.down_out_bf16 = scratch[9]
    ws.sk_buf = scratch[10] if (max_ksplit > 1 and max_tokens <= 128) else None
    ws.overflow_cnt = scratch[11]
    ws.route_sq_blocks = (
        scratch[12] if (len(scratch) > 12 and int(max_tokens) < 512) else None
    )
    ws.sk_done = None
    return ws


# ---------------------------------------------------------------------------
# Custom Op 1: All-VRAM EP4 / EP8 EXL3 MoE
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exl3_ep_moe",
    mutates_args=("out_bf16", "scratch"),
)
def _ergo_exl3_ep_moe_op(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    signs_in: torch.Tensor | None,
    up_su_block: torch.Tensor | None,
    suh_in: torch.Tensor | None,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    out_norm: torch.Tensor,
    global_to_local: torch.Tensor,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    bits_up: int,
    bits_dn: int,
    codebook: str,
    eps: float,
    extra_scale: float,
    exec_mode: str,
    bm: int,
    br: int,
    ksplit_up: int,
    ksplit_dn: int,
    quant_cap: float,
) -> None:
    max_tokens = int(hidden.shape[0])
    max_ksplit = max(int(ksplit_up), int(ksplit_dn), 1)
    fp8_only = exec_mode != "dec_fp16" and max_tokens > 128
    ws = _wrap_exl3_ws(
        scratch,
        max_tokens=max_tokens,
        top_k=int(topk_ids.shape[1]),
        hidden=int(hidden.shape[1]),
        inter=int(svh_up.shape[1]),
        max_ksplit=max_ksplit,
        fp8_only=fp8_only,
    )
    run_exlr8_ep8_moe(
        hidden,
        topk_ids,
        topk_weights,
        w_up=w_up,
        w_dn=w_dn,
        signs_in=signs_in,
        up_su_block=up_su_block,
        suh_in=suh_in,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
        bits=int(bits_up),
        bits_up=int(bits_up),
        bits_dn=int(bits_dn),
        codebook=str(codebook),
        workspace=ws,
        valid_tokens=valid_tokens,
        out_bf16=out_bf16,
        eps=float(eps),
        extra_scale=float(extra_scale),
        mode=str(exec_mode),
        bm=int(bm),
        br=int(br),
        ksplit_up=int(ksplit_up),
        ksplit_dn=int(ksplit_dn),
        quant_cap=float(quant_cap),
    )


@_ergo_exl3_ep_moe_op.register_fake
def _fake_ergo_exl3_ep_moe_op(*args, **kwargs) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 2: Dual-Tensor Elastic EP Prefill Dynamic Plan + Async H2D Stage
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exl3_ep_dyn_prefetch_all",
    mutates_args=(
        "dep",
        "w_up",
        "w_dn",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "lru_clock",
        "stage_buf",
        "plan_buf",
        "tok",
    ),
)
def _ergo_exl3_ep_dyn_prefetch_all_op(
    dep: torch.Tensor,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    host_w_up: torch.Tensor,
    host_w_dn: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    lru_clock: torch.Tensor,
    stage_buf: torch.Tensor,
    plan_buf: torch.Tensor,
    tok: torch.Tensor,
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    up_bytes: int,
    dn_bytes: int,
    stage_cap: int,
    copy_ctas: int,
    k_spare: int,
) -> None:
    del tok
    dev = dep.device
    fns = load_ep_elastic_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    main_ptr = int(main_stream.cuda_stream)
    pbase = _ptr(plan_buf)
    u4_up = int(up_bytes) // 16
    u4_dn = int(dn_bytes) // 16
    fill_ctas = _fill_ctas_for_device(dev)

    # 1. Elastic-aware plan (zero-tax fast exit when S == E_local and all resident)
    _launch(
        fns["ep_prefill_stage_plan"],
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
            ctypes.c_uint64(pbase),
            ctypes.c_uint32(num_global_experts),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(stage_cap),
            ctypes.c_uint32(stage_cap),
            ctypes.c_uint32(k_spare),
        ],
    )
    # 2. Cold-boot / Elastic-grow fill into VRAM w_up & w_dn (1-branch no-op when num_fill == 0)
    for host_t, vram_t, u4 in ((host_w_up, w_up, u4_up), (host_w_dn, w_dn, u4_dn)):
        _launch(
            fns["ep_sm_copy_coalesced"],
            (fill_ctas, 1, 1),
            (256, 1, 1),
            main_ptr,
            [
                ctypes.c_uint64(_ptr(host_t)),
                ctypes.c_uint64(_ptr(vram_t)),
                ctypes.c_uint64(pbase + PLAN_FILL_SRC_OFF * 4),
                ctypes.c_uint64(pbase + PLAN_FILL_DST_OFF * 4),
                ctypes.c_uint64(pbase + PLAN_NUM_FILL_OFF * 4),
                ctypes.c_uint64(u4),
            ],
        )
    # 3. Fork high-priority copy_stream to stage cold experts into dual-view stage_buf
    if stage_cap > 0:
        stage_up, stage_dn, eff_cap = _split_dual_stage_buf(stage_buf, int(up_bytes), int(dn_bytes))
        if eff_cap < stage_cap:
            raise RuntimeError(f"stage_buf capacity {eff_cap} < stage_cap {stage_cap}")
        copy_cu, copy_ext = get_ep_copy_stream(dev)
        copy_ext.wait_stream(main_stream)
        # Lifetime of plan_buf & stage_buf across copy_ext is enforced by passing both in
        # mutates_args of flare::ergo_exl3_ep_prefetch_join (which executes main_stream.wait_stream(copy_ext)).
        # Do NOT call .record_stream(copy_ext) here: under Ignition CoreStorage.transient(), auxiliary-stream
        # record_stream pins the entire Inductor scratch slab as active_pending_free at transient() exit.
        for host_t, stage_t, u4 in ((host_w_up, stage_up, u4_up), (host_w_dn, stage_dn, u4_dn)):
            _launch(
                fns["ep_sm_copy_coalesced"],
                (int(copy_ctas), 1, 1),
                (256, 1, 1),
                int(copy_cu),
                [
                    ctypes.c_uint64(_ptr(host_t)),
                    ctypes.c_uint64(_ptr(stage_t)),
                    ctypes.c_uint64(pbase + PLAN_STAGE_A_SRC_OFF * 4),
                    ctypes.c_uint64(pbase + PLAN_STAGE_A_DST_OFF * 4),
                    ctypes.c_uint64(pbase + PLAN_NUM_STAGE_A_OFF * 4),
                    ctypes.c_uint64(u4),
                ],
            )


@_ergo_exl3_ep_dyn_prefetch_all_op.register_fake
def _fake_ergo_exl3_ep_dyn_prefetch_all_op(*args, **kwargs) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_exl3_ep_prefetch_join",
    mutates_args=("dep", "tok", "stage_buf", "plan_buf"),
)
def _ergo_exl3_ep_prefetch_join_op(
    dep: torch.Tensor,
    tok: torch.Tensor,
    stage_buf: torch.Tensor,
    plan_buf: torch.Tensor,
) -> None:
    del tok, stage_buf, plan_buf
    dev = dep.device
    main_stream = torch.cuda.current_stream(dev)
    _, copy_ext = get_ep_copy_stream(dev)
    main_stream.wait_stream(copy_ext)


@_ergo_exl3_ep_prefetch_join_op.register_fake
def _fake_ergo_exl3_ep_prefetch_join_op(dep, tok, stage_buf, plan_buf) -> None:
    return None


def ep_prefetch_join(
    dep: torch.Tensor,
    tok: torch.Tensor,
    stage_buf: torch.Tensor,
    plan_buf: torch.Tensor,
) -> None:
    """Join the async H2D copy_stream onto the main stream before MoE / P2P AllReduce."""
    _ergo_exl3_ep_prefetch_join_op(dep, tok, stage_buf, plan_buf)


# ---------------------------------------------------------------------------
# Custom Op 3: Prefill Per-Local-Expert Frequency Accumulator
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exl3_ep_prefill_accum_freq",
    mutates_args=("prefill_freq",),
)
def _ergo_exl3_ep_prefill_accum_freq_op(
    topk_ids: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor,
    prefill_freq: torch.Tensor,
    num_global_experts: int,
    num_local_experts: int,
    reset_before_accum: int,
) -> None:
    dev = topk_ids.device
    fns = load_ep_elastic_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    _launch(
        fns["ep_prefill_accum_freq"],
        (1, 1, 1),
        (256, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(topk_ids)),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(_ptr(prefill_freq)),
            ctypes.c_uint32(int(topk_ids.shape[0])),
            ctypes.c_uint32(int(topk_ids.shape[1])),
            ctypes.c_uint32(int(num_global_experts)),
            ctypes.c_uint32(int(num_local_experts)),
            ctypes.c_uint32(int(reset_before_accum)),
        ],
    )


@_ergo_exl3_ep_prefill_accum_freq_op.register_fake
def _fake_ergo_exl3_ep_prefill_accum_freq_op(*args, **kwargs) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 4: Dual-Tensor Elastic EP Single-Pass 3-Tier MoE
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exl3_ep_prefill_single_pass",
    mutates_args=("out_bf16", "scratch"),
)
def _ergo_exl3_ep_prefill_single_pass_op(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    stage_buf: torch.Tensor,
    host_w_up: torch.Tensor,
    host_w_dn: torch.Tensor,
    signs_in: torch.Tensor | None,
    up_su_block: torch.Tensor | None,
    suh_in: torch.Tensor | None,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    out_norm: torch.Tensor,
    global_to_local: torch.Tensor,
    all_e2s: torch.Tensor,
    active_slots: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    bits_up: int,
    bits_dn: int,
    codebook: str,
    max_slots: int,
    up_bytes: int,
    dn_bytes: int,
    eps: float,
    extra_scale: float,
    exec_mode: str,
    bm: int,
    br: int,
    ksplit_up: int,
    ksplit_dn: int,
    quant_cap: float,
) -> None:
    max_tokens = int(hidden.shape[0])
    max_ksplit = max(int(ksplit_up), int(ksplit_dn), 1)
    fp8_only = exec_mode != "dec_fp16" and max_tokens > 128
    ws = _wrap_exl3_ws(
        scratch,
        max_tokens=max_tokens,
        top_k=int(topk_ids.shape[1]),
        hidden=int(hidden.shape[1]),
        inter=int(svh_up.shape[1]),
        max_ksplit=max_ksplit,
        fp8_only=fp8_only,
    )
    stage_up, stage_dn, _ = _split_dual_stage_buf(stage_buf, int(up_bytes), int(dn_bytes))
    run_exlr8_ep8_moe(
        hidden,
        topk_ids,
        topk_weights,
        w_up=w_up,
        w_dn=w_dn,
        w_up_stage=stage_up,
        w_dn_stage=stage_dn,
        w_up_host=host_w_up,
        w_dn_host=host_w_dn,
        expert_to_slot=all_e2s,
        active_slots=active_slots,
        max_slots=int(max_slots),
        signs_in=signs_in,
        up_su_block=up_su_block,
        suh_in=suh_in,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
        bits=int(bits_up),
        bits_up=int(bits_up),
        bits_dn=int(bits_dn),
        codebook=str(codebook),
        workspace=ws,
        valid_tokens=valid_tokens,
        out_bf16=out_bf16,
        eps=float(eps),
        extra_scale=float(extra_scale),
        mode=str(exec_mode),
        bm=int(bm),
        br=int(br),
        ksplit_up=int(ksplit_up),
        ksplit_dn=int(ksplit_dn),
        quant_cap=float(quant_cap),
    )


@_ergo_exl3_ep_prefill_single_pass_op.register_fake
def _fake_ergo_exl3_ep_prefill_single_pass_op(*args, **kwargs) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 5: Zero-PCIe End-of-Prefill Dual-Tensor D2D Working-Set Install
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exl3_ep_prefill_d2d_install",
    mutates_args=(
        "w_up",
        "w_dn",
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
def _ergo_exl3_ep_prefill_d2d_install_op(
    dep: torch.Tensor,
    active_slots: torch.Tensor | None,
    stage_all_e2s: torch.Tensor,
    stage_buf: torch.Tensor,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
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
    up_bytes: int,
    dn_bytes: int,
    k_spare: int,
    d2d_seed_cap: int,
) -> None:
    dev = dep.device
    fns = load_ep_elastic_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    stage_up, stage_dn, _ = _split_dual_stage_buf(stage_buf, int(up_bytes), int(dn_bytes))
    u4_up = int(up_bytes) // 16
    u4_dn = int(dn_bytes) // 16
    d2d_ctas = _d2d_ctas_for_device(dev)

    _launch(
        fns["ep_prefill_d2d_install_plan"],
        (1, 1, 1),
        (64, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(active_slots)),
            ctypes.c_uint64(_ptr(stage_all_e2s)),
            ctypes.c_uint64(_ptr(prefill_freq)),
            ctypes.c_uint64(_ptr(expert_to_slot)),
            ctypes.c_uint64(_ptr(slot_to_expert)),
            ctypes.c_uint64(_ptr(slot_stamp)),
            ctypes.c_uint64(_ptr(freq_table)),
            ctypes.c_uint64(_ptr(last_seen)),
            ctypes.c_uint64(_ptr(slot_born)),
            ctypes.c_uint64(_ptr(lfu_meta)),
            ctypes.c_uint64(_ptr(scratch[0])),
            ctypes.c_uint64(_ptr(scratch[1])),
            ctypes.c_uint64(_ptr(scratch[2])),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(k_spare),
            ctypes.c_uint32(d2d_seed_cap),
        ],
    )
    for stage_t, vram_t, u4 in ((stage_up, w_up, u4_up), (stage_dn, w_dn, u4_dn)):
        _launch(
            fns["ep_prefill_d2d_copy"],
            (d2d_ctas, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(stage_t)),
                ctypes.c_uint64(_ptr(vram_t)),
                ctypes.c_uint64(_ptr(scratch[0])),
                ctypes.c_uint64(_ptr(scratch[1])),
                ctypes.c_uint64(_ptr(scratch[2])),
                ctypes.c_uint64(u4),
            ],
        )


@_ergo_exl3_ep_prefill_d2d_install_op.register_fake
def _fake_ergo_exl3_ep_prefill_d2d_install_op(*args, **kwargs) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 6: Dual-Tensor Elastic EP Decode TinyLFU (Single-Copy & Parallax)
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exl3_ep_decode_parallax",
    mutates_args=(
        "w_up",
        "w_dn",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "freq_table",
        "last_seen",
        "slot_born",
        "cooldown",
        "lfu_meta",
        "layer_epoch",
        "out_bf16",
        "scratch",
        "lfu_scratch",
    ),
)
def _ergo_exl3_ep_decode_parallax_op(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    host_w_up: torch.Tensor,
    host_w_dn: torch.Tensor,
    signs_in: torch.Tensor | None,
    up_su_block: torch.Tensor | None,
    suh_in: torch.Tensor | None,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    out_norm: torch.Tensor,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor | None,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    freq_table: torch.Tensor,
    last_seen: torch.Tensor,
    slot_born: torch.Tensor,
    cooldown: torch.Tensor,
    lfu_meta: torch.Tensor,
    layer_epoch: torch.Tensor,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    lfu_scratch: list[torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    up_bytes: int,
    dn_bytes: int,
    bits_up: int,
    bits_dn: int,
    codebook: str,
    k_spare: int,
    max_promote: int,
    reset_window: int,
    cooldown_steps: int,
    min_tenure: int,
    admit_threshold: int,
    eps: float,
    extra_scale: float,
    exec_mode: str,
    bm: int,
    br: int,
    ksplit_up: int,
    ksplit_dn: int,
    quant_cap: float,
) -> None:
    dev = hidden.device
    fns = load_ep_elastic_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    main_ptr = int(main_stream.cuda_stream)
    max_tokens = int(hidden.shape[0])
    top_k = int(topk_ids.shape[1])
    u4_up = int(up_bytes) // 16
    u4_dn = int(dn_bytes) // 16
    prom_src, prom_dst, num_prom, prom_vic_e, prom_vic_s = lfu_scratch

    if int(k_spare) == 0:
        use_pdl = _ep_pdl_enabled(dev)
        # Single-copy synchronous TinyLFU (zero-tax fast exit when S == E_local & all resident).
        _launch(
            fns["ep_singlecopy_lfu_plan"],
            (1, 1, 1),
            (256, 1, 1),
            main_ptr,
            [
                ctypes.c_uint64(_ptr(topk_ids)),
                ctypes.c_uint64(_ptr(valid_tokens)),
                ctypes.c_uint64(_ptr(global_to_local)),
                ctypes.c_uint64(_ptr(active_slots)),
                ctypes.c_uint64(_ptr(expert_to_slot)),
                ctypes.c_uint64(_ptr(slot_to_expert)),
                ctypes.c_uint64(_ptr(slot_stamp)),
                ctypes.c_uint64(_ptr(freq_table)),
                ctypes.c_uint64(_ptr(last_seen)),
                ctypes.c_uint64(_ptr(slot_born)),
                ctypes.c_uint64(_ptr(cooldown)),
                ctypes.c_uint64(_ptr(lfu_meta)),
                ctypes.c_uint64(_ptr(prom_src)),
                ctypes.c_uint64(_ptr(prom_dst)),
                ctypes.c_uint64(_ptr(num_prom)),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(num_global_experts),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(max_slots),
                ctypes.c_uint32(max_promote),
                ctypes.c_uint32(reset_window),
                ctypes.c_uint32(cooldown_steps),
                ctypes.c_uint32(min_tenure),
                ctypes.c_uint32(admit_threshold),
            ],
            use_pdl=use_pdl,
        )
        if int(max_promote) > 0:
            for host_t, vram_t, u4 in ((host_w_up, w_up, u4_up), (host_w_dn, w_dn, u4_dn)):
                _launch(
                    fns["ep_sm_copy_coalesced"],
                    (16, 1, 1),
                    (256, 1, 1),
                    main_ptr,
                    [
                        ctypes.c_uint64(_ptr(host_t)),
                        ctypes.c_uint64(_ptr(vram_t)),
                        ctypes.c_uint64(_ptr(prom_src)),
                        ctypes.c_uint64(_ptr(prom_dst)),
                        ctypes.c_uint64(_ptr(num_prom)),
                        ctypes.c_uint64(u4),
                    ],
                    use_pdl=use_pdl,
                )
    else:
        _launch(
            fns["ep_parallax_lfu_plan"],
            (1, 1, 1),
            (256, 1, 1),
            main_ptr,
            [
                ctypes.c_uint64(_ptr(topk_ids)),
                ctypes.c_uint64(_ptr(valid_tokens)),
                ctypes.c_uint64(_ptr(global_to_local)),
                ctypes.c_uint64(_ptr(active_slots)),
                ctypes.c_uint64(_ptr(expert_to_slot)),
                ctypes.c_uint64(_ptr(slot_to_expert)),
                ctypes.c_uint64(_ptr(slot_stamp)),
                ctypes.c_uint64(_ptr(freq_table)),
                ctypes.c_uint64(_ptr(last_seen)),
                ctypes.c_uint64(_ptr(slot_born)),
                ctypes.c_uint64(_ptr(cooldown)),
                ctypes.c_uint64(_ptr(lfu_meta)),
                ctypes.c_uint64(_ptr(layer_epoch)),
                ctypes.c_uint64(_ptr(prom_src)),
                ctypes.c_uint64(_ptr(prom_dst)),
                ctypes.c_uint64(_ptr(prom_vic_e)),
                ctypes.c_uint64(_ptr(prom_vic_s)),
                ctypes.c_uint64(_ptr(num_prom)),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(num_global_experts),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(max_slots),
                ctypes.c_uint32(k_spare),
                ctypes.c_uint32(max_promote),
                ctypes.c_uint32(reset_window),
                ctypes.c_uint32(cooldown_steps),
                ctypes.c_uint32(min_tenure),
                ctypes.c_uint32(admit_threshold),
            ],
        )
        copy_cu, copy_ext = get_ep_copy_stream(dev)
        copy_ext.wait_stream(main_stream)
        if int(max_promote) > 0:
            for host_t, vram_t, u4 in ((host_w_up, w_up, u4_up), (host_w_dn, w_dn, u4_dn)):
                _launch(
                    fns["ep_parallax_async_sm_copy_cs"],
                    (4, 1, 1),
                    (256, 1, 1),
                    int(copy_cu),
                    [
                        ctypes.c_uint64(_ptr(host_t)),
                        ctypes.c_uint64(_ptr(vram_t)),
                        ctypes.c_uint64(_ptr(prom_src)),
                        ctypes.c_uint64(_ptr(prom_dst)),
                        ctypes.c_uint64(_ptr(num_prom)),
                        ctypes.c_uint64(u4),
                    ],
                )

    max_ksplit = max(int(ksplit_up), int(ksplit_dn), 1)
    fp8_only = exec_mode != "dec_fp16" and max_tokens > 128
    ws = _wrap_exl3_ws(
        scratch,
        max_tokens=max_tokens,
        top_k=top_k,
        hidden=int(hidden.shape[1]),
        inter=int(svh_up.shape[1]),
        max_ksplit=max_ksplit,
        fp8_only=fp8_only,
    )
    run_exlr8_ep8_moe(
        hidden,
        topk_ids,
        topk_weights,
        w_up=w_up,
        w_dn=w_dn,
        w_up_host=host_w_up,
        w_dn_host=host_w_dn,
        expert_to_slot=expert_to_slot,
        active_slots=active_slots,
        max_slots=int(max_slots),
        signs_in=signs_in,
        up_su_block=up_su_block,
        suh_in=suh_in,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
        bits=int(bits_up),
        bits_up=int(bits_up),
        bits_dn=int(bits_dn),
        codebook=str(codebook),
        workspace=ws,
        valid_tokens=valid_tokens,
        out_bf16=out_bf16,
        eps=float(eps),
        extra_scale=float(extra_scale),
        mode=str(exec_mode),
        bm=int(bm),
        br=int(br),
        ksplit_up=int(ksplit_up),
        ksplit_dn=int(ksplit_dn),
        quant_cap=float(quant_cap),
    )

    if int(k_spare) > 0:
        _launch(
            fns["ep_parallax_layer_exit"],
            (1, 1, 1),
            (32, 1, 1),
            main_ptr,
            [ctypes.c_uint64(_ptr(layer_epoch))],
        )
        copy_cu, copy_ext = get_ep_copy_stream(dev)
        copy_ext.wait_stream(main_stream)
        if int(max_promote) > 0:
            _launch(
                fns["ep_parallax_dekker_commit"],
                (1, 1, 1),
                (32, 1, 1),
                int(copy_cu),
                [
                    ctypes.c_uint64(_ptr(active_slots)),
                    ctypes.c_uint64(_ptr(expert_to_slot)),
                    ctypes.c_uint64(_ptr(slot_to_expert)),
                    ctypes.c_uint64(_ptr(slot_stamp)),
                    ctypes.c_uint64(_ptr(last_seen)),
                    ctypes.c_uint64(_ptr(slot_born)),
                    ctypes.c_uint64(_ptr(cooldown)),
                    ctypes.c_uint64(_ptr(lfu_meta)),
                    ctypes.c_uint64(_ptr(layer_epoch)),
                    ctypes.c_uint64(_ptr(prom_src)),
                    ctypes.c_uint64(_ptr(prom_dst)),
                    ctypes.c_uint64(_ptr(prom_vic_e)),
                    ctypes.c_uint64(_ptr(prom_vic_s)),
                    ctypes.c_uint64(_ptr(num_prom)),
                    ctypes.c_uint32(num_local_experts),
                    ctypes.c_uint32(max_slots),
                ],
            )
        main_stream.wait_stream(copy_ext)


@_ergo_exl3_ep_decode_parallax_op.register_fake
def _fake_ergo_exl3_ep_decode_parallax_op(*args, **kwargs) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 7: Fallback Synchronous Decode LRU
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exl3_ep_decode_lru",
    mutates_args=(
        "w_up",
        "w_dn",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "lru_clock",
        "out_bf16",
        "scratch",
        "lru_scratch",
    ),
)
def _ergo_exl3_ep_decode_lru_op(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    host_w_up: torch.Tensor,
    host_w_dn: torch.Tensor,
    signs_in: torch.Tensor | None,
    up_su_block: torch.Tensor | None,
    suh_in: torch.Tensor | None,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    out_norm: torch.Tensor,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor | None,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    lru_clock: torch.Tensor,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    lru_scratch: list[torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    static_hot: int,
    max_slots: int,
    up_bytes: int,
    dn_bytes: int,
    bits_up: int,
    bits_dn: int,
    codebook: str,
    allow_evict: int,
    eps: float,
    extra_scale: float,
    exec_mode: str,
    bm: int,
    br: int,
    ksplit_up: int,
    ksplit_dn: int,
    quant_cap: float,
) -> None:
    dev = hidden.device
    fns = load_ep_elastic_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    max_tokens = int(hidden.shape[0])
    top_k = int(topk_ids.shape[1])
    u4_up = int(up_bytes) // 16
    u4_dn = int(dn_bytes) // 16

    if int(allow_evict) > 0:
        _launch(
            fns["ep_decode_lru_plan"],
            (1, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(topk_ids)),
                ctypes.c_uint64(_ptr(valid_tokens)),
                ctypes.c_uint64(_ptr(global_to_local)),
                ctypes.c_uint64(_ptr(active_slots)),
                ctypes.c_uint64(_ptr(expert_to_slot)),
                ctypes.c_uint64(_ptr(slot_to_expert)),
                ctypes.c_uint64(_ptr(slot_stamp)),
                ctypes.c_uint64(_ptr(lru_clock)),
                ctypes.c_uint64(_ptr(lru_scratch[0])),
                ctypes.c_uint64(_ptr(lru_scratch[1])),
                ctypes.c_uint64(_ptr(lru_scratch[2])),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(num_global_experts),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(static_hot),
                ctypes.c_uint32(max_slots),
                ctypes.c_int32(allow_evict),
            ],
        )
        for host_t, vram_t, u4 in ((host_w_up, w_up, u4_up), (host_w_dn, w_dn, u4_dn)):
            _launch(
                fns["ep_decode_lru_gather"],
                (64, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(_ptr(host_t)),
                    ctypes.c_uint64(_ptr(vram_t)),
                    ctypes.c_uint64(_ptr(lru_scratch[0])),
                    ctypes.c_uint64(_ptr(lru_scratch[1])),
                    ctypes.c_uint64(_ptr(lru_scratch[2])),
                    ctypes.c_uint64(u4),
                ],
            )

    max_ksplit = max(int(ksplit_up), int(ksplit_dn), 1)
    fp8_only = exec_mode != "dec_fp16" and max_tokens > 128
    ws = _wrap_exl3_ws(
        scratch,
        max_tokens=max_tokens,
        top_k=top_k,
        hidden=int(hidden.shape[1]),
        inter=int(svh_up.shape[1]),
        max_ksplit=max_ksplit,
        fp8_only=fp8_only,
    )
    run_exlr8_ep8_moe(
        hidden,
        topk_ids,
        topk_weights,
        w_up=w_up,
        w_dn=w_dn,
        w_up_host=host_w_up,
        w_dn_host=host_w_dn,
        expert_to_slot=expert_to_slot,
        active_slots=active_slots,
        max_slots=int(max_slots),
        signs_in=signs_in,
        up_su_block=up_su_block,
        suh_in=suh_in,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
        bits=int(bits_up),
        bits_up=int(bits_up),
        bits_dn=int(bits_dn),
        codebook=str(codebook),
        workspace=ws,
        valid_tokens=valid_tokens,
        out_bf16=out_bf16,
        eps=float(eps),
        extra_scale=float(extra_scale),
        mode=str(exec_mode),
        bm=int(bm),
        br=int(br),
        ksplit_up=int(ksplit_up),
        ksplit_dn=int(ksplit_dn),
        quant_cap=float(quant_cap),
    )


@_ergo_exl3_ep_decode_lru_op.register_fake
def _fake_ergo_exl3_ep_decode_lru_op(*args, **kwargs) -> None:
    return None


class PreparedExl3EpRoutedExperts:
    """Torch-compile- and CUDA-graph-safe EXL3 (``mcg``) EP4 / EP8 routed-experts module.

    Supports both static All-VRAM and Dual-Tensor Elastic VMM v2 (e.g., EP4 ``S = 64 <-> 24``
    with zero-tax All-VRAM fast exit at ``S == 64`` and seamless shrink/grow to ``24``, or
    EP8 ``S = 30 <-> 12``).
    """

    def __init__(
        self,
        source: torch.Tensor,
        experts,
        expert_output_norm: torch.Tensor | None,
        ids: torch.Tensor,
        *,
        eps: float = ERGO_RMS_EPS,
        extra_scale: float = 1.0,
        mode: str = "auto",
        bm: int | None = None,
        br: int | None = None,
        ksplit_up: int | None = None,
        ksplit_dn: int | None = None,
        quant_cap: float = 64.0,
    ) -> None:
        if not bool(getattr(experts, "is_ep", False)):
            raise ValueError("PreparedExl3EpRoutedExperts requires EP weights (is_ep=True)")
        self.experts = experts
        self.ep_size = int(getattr(experts, "ep_size", 4))
        self.is_elastic_ep = bool(
            (
                not bool(getattr(experts, "is_all_resident", True))
                or getattr(experts, "elastic_min_slots", None) is not None
            )
            and getattr(experts, "host_w_up", None) is not None
            and getattr(experts, "host_w_dn", None) is not None
            and getattr(experts, "expert_to_slot", None) is not None
        )
        if not self.is_elastic_ep and not bool(getattr(experts, "is_all_resident", False)):
            raise ValueError("PreparedExl3EpRoutedExperts requires All-VRAM or dual-tensor Elastic weights")

        self.out_norm = experts.out_norm if expert_output_norm is None else expert_output_norm
        if self.out_norm is None:
            raise ValueError("PreparedExl3EpRoutedExperts requires EP-sharded expert_output_norm [E_local, H] F32")
        self.eps = float(eps)
        self.extra_scale = float(extra_scale)
        self.quant_cap = float(quant_cap)

        self.max_tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.top_k = int(ids.shape[1])
        self.bits_up = int(experts.effective_bits_up)
        self.bits_dn = int(experts.effective_bits_dn)
        self.codebook = str(getattr(experts, "codebook", "mcg"))
        self.e_local = int(experts.num_local_experts)
        if self.e_local > MAX_LOCAL_EXPERTS:
            raise ValueError(f"PreparedExl3EpRoutedExperts supports E_local <= {MAX_LOCAL_EXPERTS}, got {self.e_local}")
        self.max_slots = int(experts.max_slots)
        self.up_bytes = int(experts.up_slot_bytes)
        self.dn_bytes = int(experts.down_slot_bytes)
        self.inter = int(experts.svh_up.shape[1])
        self.device = source.device

        # Eagerly load cubins and aux copy_stream BEFORE CUDA Graph capture when on CUDA.
        if self.device.type == "cuda":
            load_exlr8_ep8_functions(self.device)
            if self.is_elastic_ep:
                load_ep_elastic_functions(self.device)
                get_ep_copy_stream(self.device)

        plan = resolve_exl3_plan(
            self.max_tokens,
            self.bits_up,
            bits_up=self.bits_up,
            bits_dn=self.bits_dn,
            codebook=self.codebook,
            ep_size=self.ep_size,
        )
        self.eff_mode = str(plan["mode"] if mode == "auto" else mode)
        self.eff_bm = int(plan["bm"] if bm is None else bm)
        self.eff_br = int(plan["br"] if br is None else br)
        self.eff_ksplit_up = int(plan["ksplit_up"] if ksplit_up is None else ksplit_up)
        self.eff_ksplit_dn = int(plan["ksplit_dn"] if ksplit_dn is None else ksplit_dn)

        if self.eff_mode in ("dec_fp16", "dec_fp8"):
            self.eff_bm = 16
        elif self.eff_mode in ("prefill_f16acc", "prefill_f32acc"):
            self.eff_ksplit_up = 1
            self.eff_ksplit_dn = 1
        else:
            raise ValueError(f"unsupported EXL3 EP mode {self.eff_mode!r}")

        self.max_ksplit = max(self.eff_ksplit_up, self.eff_ksplit_dn, 1)
        self.fp8_only_ws = self.eff_mode != "dec_fp16" and self.max_tokens > 128
        self.r_cap = ep_default_prefill_r_cap(self.max_tokens, self.top_k, ep_size=self.ep_size)
        self.max_tasks = max_tasks_bound(self.max_tokens, self.top_k, self.e_local, self.eff_bm, r_cap=self.r_cap)

        self.parallax_lfu = bool(
            self.is_elastic_ep
            and is_exl3_ep_parallax_lfu_enabled()
            and int(getattr(experts, "static_hot", 0)) == 0
            and getattr(experts, "freq_table", None) is not None
        )
        self.d2d_install = bool(is_exl3_ep_d2d_install_enabled() and self.parallax_lfu)
        self.k_spare = resolve_exl3_k_spare(self.max_slots) if self.parallax_lfu else 0
        self.lfu_max_promote = int(os.environ.get("FLARE_ERGO_EP_LFU_MAX_PROMOTE", os.environ.get("FLARE_ERGO_EP8_LFU_MAX_PROMOTE", "1")) or "1")
        self.lfu_reset_window = int(os.environ.get("FLARE_ERGO_EP_LFU_RESET_WINDOW", os.environ.get("FLARE_ERGO_EP8_LFU_RESET_WINDOW", "1024")) or "1024")
        self.lfu_cooldown = int(os.environ.get("FLARE_ERGO_EP_LFU_COOLDOWN", os.environ.get("FLARE_ERGO_EP8_LFU_COOLDOWN", "4")) or "4")
        self.lfu_min_tenure = int(os.environ.get("FLARE_ERGO_EP_LFU_MIN_TENURE", os.environ.get("FLARE_ERGO_EP8_LFU_MIN_TENURE", "2")) or "2")
        self.lfu_admit_threshold = int(os.environ.get("FLARE_ERGO_EP_LFU_ADMIT_THRESHOLD", os.environ.get("FLARE_ERGO_EP8_LFU_ADMIT_THRESHOLD", "2")) or "2")
        self.d2d_seed_cap = int(os.environ.get("FLARE_ERGO_EP_D2D_SEED_CAP", os.environ.get("FLARE_ERGO_EP8_D2D_SEED_CAP", "16")) or "16")

        no_evict_min = int(os.environ.get("FLARE_ERGO_EP_NO_EVICT_MIN_TOKENS", "96") or "96")
        if self.max_tokens >= no_evict_min and no_evict_min > 0:
            raw_pe = os.environ.get("FLARE_ERGO_EP_PREFILL_EVICT", "2").strip()
            self.allow_evict = int(raw_pe) if raw_pe else 2
        else:
            self.allow_evict = 1
        self.plan = None

    @property
    def has_cold_prefetch(self) -> bool:
        """True whenever Elastic shrink or partial VRAM residency can require prefill cold staging."""
        return self.is_elastic_ep and (
            self.max_slots < self.e_local
            or getattr(self.experts, "elastic_min_slots", None) is not None
        )

    def _dyn_stage_cap(self, stage_buf: torch.Tensor) -> int:
        slot_bytes = self.up_bytes + self.dn_bytes
        buf_cap = int(stage_buf.nbytes) // slot_bytes
        return max(0, min(self.e_local, buf_cap))

    def _dyn_copy_ctas(self) -> int:
        raw = (
            os.environ.get("FLARE_ERGO_EP_PREFILL_COPY_CTAS", "").strip()
            or os.environ.get("FLARE_ERGO_EP8_PREFILL_COPY_CTAS", "8").strip()
        )
        return max(1, min(64, int(raw) if raw else 8))

    def _alloc_scratch(self, device: torch.device) -> list[torch.Tensor]:
        n_bc_h = self.hidden // 128
        n_bc_i = self.inter // 128
        rot_dtype = torch.uint8 if self.fp8_only_ws else torch.int16
        if self.max_ksplit > 1 and self.max_tokens <= 128:
            sk_buf = torch.empty(
                (self.r_cap * self.max_ksplit, max(self.hidden, self.inter)),
                dtype=torch.float32,
                device=device,
            )
        else:
            sk_buf = torch.empty((1,), dtype=torch.float32, device=device)
        return [
            torch.empty((self.r_cap,), dtype=torch.int32, device=device),
            torch.empty((self.max_tokens * self.top_k,), dtype=torch.int32, device=device),
            torch.empty((self.max_tasks, 4), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((self.max_tokens, self.hidden), dtype=rot_dtype, device=device),
            torch.empty((self.max_tokens, n_bc_h), dtype=torch.float32, device=device),
            torch.empty((self.r_cap, self.inter), dtype=rot_dtype, device=device),
            torch.empty((self.r_cap, n_bc_i), dtype=torch.float32, device=device),
            torch.empty((self.r_cap, self.hidden), dtype=torch.bfloat16, device=device),
            sk_buf,
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty(
                (self.r_cap, n_bc_h) if self.max_tokens < 512 else (1, 1),
                dtype=torch.float32,
                device=device,
            ),
        ]

    def _alloc_lfu_scratch(self, device: torch.device) -> list[torch.Tensor]:
        return [
            torch.empty((self.e_local,), dtype=torch.int32, device=device),
            torch.empty((self.e_local,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((self.e_local,), dtype=torch.int32, device=device),
            torch.empty((self.e_local,), dtype=torch.int32, device=device),
        ]

    def start_dyn_prefetch_all(
        self,
        dep: torch.Tensor,
        stage_buf: torch.Tensor,
        plan_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plan dynamic Elastic staging and async H2D-copy cold experts into dual-view ``stage_buf``."""
        ex = self.experts
        stage_cap = self._dyn_stage_cap(stage_buf)
        if plan_buf is None:
            plan_buf = torch.empty((PLAN_BUF_ELEMS,), dtype=torch.int32, device=dep.device)
        elif plan_buf.dtype != torch.int32 or plan_buf.numel() < PLAN_BUF_ELEMS:
            raise ValueError(
                f"plan_buf must be int32 with >= {PLAN_BUF_ELEMS} elems, "
                f"got dtype={plan_buf.dtype} shape={tuple(plan_buf.shape)}"
            )
        tok = torch.empty((1,), dtype=torch.int32, device=dep.device)
        _ergo_exl3_ep_dyn_prefetch_all_op(
            dep,
            ex.global_to_local,
            ex.active_slots,
            ex.w_up,
            ex.w_dn,
            ex.host_w_up,
            ex.host_w_dn,
            ex.expert_to_slot,
            ex.slot_to_expert,
            ex.slot_stamp,
            ex.lru_clock,
            stage_buf,
            plan_buf,
            tok,
            int(ex.num_global_experts),
            self.e_local,
            self.max_slots,
            self.up_bytes,
            self.dn_bytes,
            stage_cap,
            self._dyn_copy_ctas(),
            self.k_spare,
        )
        return plan_buf, tok

    def accum_prefill_freq(
        self,
        ids: torch.Tensor,
        valid_tokens: torch.Tensor | None,
        *,
        reset: bool = False,
    ) -> None:
        if not self.d2d_install or self.experts.prefill_freq is None:
            return
        ex = self.experts
        _ergo_exl3_ep_prefill_accum_freq_op(
            ids,
            valid_tokens,
            ex.global_to_local,
            ex.prefill_freq,
            int(ex.num_global_experts),
            self.e_local,
            1 if reset else 0,
        )

    def run_d2d_install(
        self,
        dep: torch.Tensor,
        *,
        stage_buf: torch.Tensor,
        dyn_plan_buf: torch.Tensor,
    ) -> None:
        if not self.d2d_install or self.experts.prefill_freq is None:
            return
        ex = self.experts
        stage_all_e2s = dyn_plan_buf[PLAN_ALL_E2S_OFF : PLAN_ALL_E2S_OFF + self.e_local]
        d2d_scratch = [
            torch.empty((self.e_local,), dtype=torch.int32, device=dep.device),
            torch.empty((self.e_local,), dtype=torch.int32, device=dep.device),
            torch.empty((1,), dtype=torch.int32, device=dep.device),
        ]
        _ergo_exl3_ep_prefill_d2d_install_op(
            dep,
            ex.active_slots,
            stage_all_e2s,
            stage_buf,
            ex.w_up,
            ex.w_dn,
            ex.prefill_freq,
            ex.expert_to_slot,
            ex.slot_to_expert,
            ex.slot_stamp,
            ex.freq_table,
            ex.last_seen,
            ex.slot_born,
            ex.lfu_meta,
            d2d_scratch,
            self.e_local,
            self.max_slots,
            self.up_bytes,
            self.dn_bytes,
            int(self.k_spare),
            int(self.d2d_seed_cap),
        )

    def run_single_pass_all(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None = None,
        *,
        stage_buf: torch.Tensor,
        dyn_plan_buf: torch.Tensor,
        accum_freq: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Elastic-safe single-pass EP MoE: VRAM + dual-view ``stage_buf`` + host zero-copy."""
        ex = self.experts
        all_e2s = dyn_plan_buf[PLAN_ALL_E2S_OFF : PLAN_ALL_E2S_OFF + self.e_local]
        if accum_freq:
            self.accum_prefill_freq(ids, valid_tokens, reset=False)
        out_bf16 = (
            out
            if out is not None
            else torch.empty((self.max_tokens, self.hidden), dtype=torch.bfloat16, device=hidden.device)
        )
        scratch = self._alloc_scratch(hidden.device)
        _ergo_exl3_ep_prefill_single_pass_op(
            hidden,
            ids,
            weights,
            valid_tokens,
            ex.w_up,
            ex.w_dn,
            stage_buf,
            ex.host_w_up,
            ex.host_w_dn,
            ex.signs_in,
            ex.up_su_block,
            ex.suh_in,
            ex.svh_up,
            ex.suh_dn,
            ex.svh_dn,
            self.out_norm,
            ex.global_to_local,
            all_e2s,
            ex.active_slots,
            out_bf16,
            scratch,
            self.bits_up,
            self.bits_dn,
            self.codebook,
            self.max_slots,
            self.up_bytes,
            self.dn_bytes,
            self.eps,
            self.extra_scale,
            self.eff_mode,
            self.eff_bm,
            self.eff_br,
            self.eff_ksplit_up,
            self.eff_ksplit_dn,
            self.quant_cap,
        )
        return out_bf16

    def __call__(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None = None,
        *,
        live_tokens: torch.Tensor | None = None,
        stage_buf: torch.Tensor | None = None,
        dyn_plan_buf: torch.Tensor | None = None,
        accum_freq: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vt = valid_tokens if valid_tokens is not None else live_tokens
        ex = self.experts

        if self.is_elastic_ep:
            if stage_buf is not None and dyn_plan_buf is not None:
                return self.run_single_pass_all(
                    hidden,
                    ids,
                    weights,
                    vt,
                    stage_buf=stage_buf,
                    dyn_plan_buf=dyn_plan_buf,
                    accum_freq=accum_freq,
                    out=out,
                )
            out_bf16 = (
                out
                if out is not None
                else torch.empty((self.max_tokens, self.hidden), dtype=torch.bfloat16, device=hidden.device)
            )
            scratch = self._alloc_scratch(hidden.device)
            if self.parallax_lfu:
                lfu_scratch = self._alloc_lfu_scratch(hidden.device)
                _ergo_exl3_ep_decode_parallax_op(
                    hidden,
                    ids,
                    weights,
                    vt,
                    ex.w_up,
                    ex.w_dn,
                    ex.host_w_up,
                    ex.host_w_dn,
                    ex.signs_in,
                    ex.up_su_block,
                    ex.suh_in,
                    ex.svh_up,
                    ex.suh_dn,
                    ex.svh_dn,
                    self.out_norm,
                    ex.global_to_local,
                    ex.active_slots,
                    ex.expert_to_slot,
                    ex.slot_to_expert,
                    ex.slot_stamp,
                    ex.freq_table,
                    ex.last_seen,
                    ex.slot_born,
                    ex.cooldown,
                    ex.lfu_meta,
                    ex.layer_epoch,
                    out_bf16,
                    scratch,
                    lfu_scratch,
                    int(ex.num_global_experts),
                    self.e_local,
                    self.max_slots,
                    self.up_bytes,
                    self.dn_bytes,
                    self.bits_up,
                    self.bits_dn,
                    self.codebook,
                    int(self.k_spare),
                    int(self.lfu_max_promote),
                    int(self.lfu_reset_window),
                    int(self.lfu_cooldown),
                    int(self.lfu_min_tenure),
                    int(self.lfu_admit_threshold),
                    self.eps,
                    self.extra_scale,
                    self.eff_mode,
                    self.eff_bm,
                    self.eff_br,
                    self.eff_ksplit_up,
                    self.eff_ksplit_dn,
                    self.quant_cap,
                )
                return out_bf16

            lru_scratch = [
                torch.empty((self.e_local,), dtype=torch.int32, device=hidden.device),
                torch.empty((self.e_local,), dtype=torch.int32, device=hidden.device),
                torch.empty((1,), dtype=torch.int32, device=hidden.device),
            ]
            _ergo_exl3_ep_decode_lru_op(
                hidden,
                ids,
                weights,
                vt,
                ex.w_up,
                ex.w_dn,
                ex.host_w_up,
                ex.host_w_dn,
                ex.signs_in,
                ex.up_su_block,
                ex.suh_in,
                ex.svh_up,
                ex.suh_dn,
                ex.svh_dn,
                self.out_norm,
                ex.global_to_local,
                ex.active_slots,
                ex.expert_to_slot,
                ex.slot_to_expert,
                ex.slot_stamp,
                ex.lru_clock,
                out_bf16,
                scratch,
                lru_scratch,
                int(ex.num_global_experts),
                self.e_local,
                int(getattr(ex, "static_hot", 0)),
                self.max_slots,
                self.up_bytes,
                self.dn_bytes,
                self.bits_up,
                self.bits_dn,
                self.codebook,
                int(self.allow_evict),
                self.eps,
                self.extra_scale,
                self.eff_mode,
                self.eff_bm,
                self.eff_br,
                self.eff_ksplit_up,
                self.eff_ksplit_dn,
                self.quant_cap,
            )
            return out_bf16

        out_bf16 = (
            out
            if out is not None
            else torch.empty((self.max_tokens, self.hidden), dtype=torch.bfloat16, device=hidden.device)
        )
        scratch = self._alloc_scratch(hidden.device)
        _ergo_exl3_ep_moe_op(
            hidden,
            ids,
            weights,
            vt,
            ex.w_up,
            ex.w_dn,
            ex.signs_in,
            ex.up_su_block,
            ex.suh_in,
            ex.svh_up,
            ex.suh_dn,
            ex.svh_dn,
            self.out_norm,
            ex.global_to_local,
            out_bf16,
            scratch,
            self.bits_up,
            self.bits_dn,
            self.codebook,
            self.eps,
            self.extra_scale,
            self.eff_mode,
            self.eff_bm,
            self.eff_br,
            self.eff_ksplit_up,
            self.eff_ksplit_dn,
            self.quant_cap,
        )
        return out_bf16
