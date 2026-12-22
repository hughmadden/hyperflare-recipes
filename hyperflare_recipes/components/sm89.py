# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compute capability detection for SM89 (Ada Lovelace) operators."""

import os

import torch

CAPABILITY = (8, 9)


def is_sm89(device) -> bool:
    """Whether ``device`` is a CUDA device of compute capability 8.9."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return torch.cuda.get_device_capability(index) == CAPABILITY


_ORIG_IS_SM89 = is_sm89
_ORIG_GET_DEVICE_CAPABILITY = torch.cuda.get_device_capability


def _is_synthetic_cuda_trace(tensor=None) -> bool:
    """Whether ``tensor`` or the active PyTorch trace is synthetic (FakeTensor / proxy / compile)."""
    if tensor is not None:
        try:
            from torch._subclasses.fake_tensor import FakeTensor

            if isinstance(tensor, FakeTensor):
                return True
        except Exception:
            pass
        if getattr(tensor, "fake_mode", None) is not None:
            return True
    try:
        from torch._guards import detect_fake_mode

        if detect_fake_mode(tensor) is not None:
            return True
    except Exception:
        pass
    try:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode

        if get_proxy_mode() is not None:
            return True
    except Exception:
        pass
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling"):
        try:
            if torch.compiler.is_compiling():
                return True
        except Exception:
            pass
    return False


def is_sm89_safe(device, *, tensor=None) -> bool:
    """Like ``is_sm89(device)``, returning False for synthetic CUDA traces on GPU-less hosts.

    On hosts with live CUDA GPUs (or when ``torch.cuda.get_device_capability`` /
    ``is_sm89`` is monkeypatched in unit tests), ``is_sm89(device)`` remains
    authoritative. Only when no CUDA device is available and execution is inside
    ``torch.compile`` / proxy tracing / ``FakeTensor`` does this fall back to
    ``False`` instead of raising ``No CUDA GPUs are available``.
    """
    if device is None:
        return False
    dev = torch.device(device)
    if (
        dev.type == "cuda"
        and hasattr(torch, "compiler")
        and hasattr(torch.compiler, "is_compiling")
        and torch.compiler.is_compiling()
        and not torch.cuda.is_available()
        and is_sm89 is _ORIG_IS_SM89
        and torch.cuda.get_device_capability is _ORIG_GET_DEVICE_CAPABILITY
    ):
        return False
    try:
        return bool(is_sm89(dev))
    except (RuntimeError, AssertionError):
        if dev.type == "cuda" and not torch.cuda.is_available() and _is_synthetic_cuda_trace(tensor):
            return False
        raise


def sm89_env_raw(name: str, default: str = "") -> str:
    """Read and normalize an SM89 environment toggle."""
    return os.environ.get(name, default).strip().lower()
