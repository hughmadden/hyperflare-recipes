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


def sm89_env_raw(name: str, default: str = "") -> str:
    """Read and normalize an SM89 environment toggle."""
    return os.environ.get(name, default).strip().lower()
