# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Load K3.1 PMUL1X-F16 experts by whole 128-channel transform units."""

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor
from .exlr8_snapshot import tensor_ranges


@dataclass(frozen=True)
class PackedExperts:
    codes: torch.Tensor
    blocks: torch.Tensor
    channels: torch.Tensor
    signs: torch.Tensor


def _validate(tensor, shape, dtype, key):
    if tuple(tensor.shape) != shape or tensor.dtype != dtype:
        raise ValueError(f"{key} must have shape {shape} and dtype {dtype}")
    return tensor


def _fixed(tensor, device):
    return persistent_empty(tensor.shape, dtype=tensor.dtype, device=device).copy_(tensor)


def _load(index, path, device, shard, *, shared):
    prefix, kind, experts, hidden, units, block_bytes = (
        ("shared.", "k2", 1, 7168, 48, 4096) if shared else ("", "k1p5", 896, 3584, 24, 3072))
    blocks = hidden // 128
    unit_bytes = blocks * block_bytes
    lo, hi = shard.partition(units)
    local = hi - lo
    label = prefix + kind
    names = ("gate", "up", "down")
    source = {key: (item["dtype"], item["shape"], offset, size)
              for key, item, offset, size in tensor_ranges(path) if not key.startswith("__")}
    if set(source) != {prefix + "trellis." + key + ".pmul1x-f16" for key in names}:
        raise ValueError(f"unexpected trellis planes for {path.name}")

    def read(key, shape, dtype=torch.float16):
        return _validate(index.get_tensor(key), shape, dtype, key)

    signs = torch.stack([read(prefix + "signs." + side, (hidden,), torch.int8) for side in ("in", "out")])
    if not torch.all((signs == 1) | (signs == -1)):
        raise ValueError("EXLR8 requires signed unit vectors")
    offsets = read(label + ".index", (experts, 3, units, 2), torch.int64)
    positions = torch.arange(experts * units).reshape(experts, units) * unit_bytes
    for i, plane in enumerate(names):
        key = prefix + "trellis." + plane + ".pmul1x-f16"
        dtype, shape, offset, nbytes = source[key]
        if (dtype != "U8" or shape != [experts * units * unit_bytes] or nbytes != shape[0]
                or not torch.equal(offsets[:, i, :, 0], positions + offset)
                or not torch.all(offsets[:, i, :, 1] == unit_bytes)):
            raise ValueError(f"{key} index does not cover contiguous expert units")

    outer = torch.stack([read(f"{label}.{field}", (experts, blocks)) for field in
                         ("gate.su_block", "up.su_block", "down.sv_block")])
    inner = torch.stack([read(f"{label}.{field}", (experts, units * 128))[:, 128 * lo:128 * hi] for field in
                         ("gate.svh", "up.svh", "down.suh")])
    if not (torch.isfinite(outer).all() and torch.isfinite(inner).all()):
        raise ValueError("non-finite EXLR8 scale")
    codes = persistent_empty((3, experts, local * unit_bytes), dtype=torch.uint8, device=device)
    # Read each assigned span once. Only one projection needs bounce storage,
    # including when converting down from unit-major to output-block-major.
    bounce = torch.empty((experts, local * unit_bytes), dtype=torch.uint8,
                         pin_memory=torch.device(device).type == "cuda")
    with safe_open(path, framework="pt", device="cpu") as f:
        for i, plane in enumerate(names):
            key = prefix + "trellis." + plane + ".pmul1x-f16"
            data = f.get_tensor(key).view(experts, units, blocks, block_bytes)[:, lo:hi]
            if plane == "down":
                data = data.transpose(1, 2)
            bounce.view(data.shape).copy_(data)
            codes[i].copy_(bounce)
    packed = PackedExperts(codes, _fixed(outer, device), _fixed(inner, device), _fixed(signs, device))
    # These byte arrays contain validated checkpoint data. Other persistent
    # integer storage may contain pointers and still requires relocation scans.
    for plane in (packed.codes, packed.blocks, packed.channels, packed.signs):
        record_numeric_tensor(plane)
    return packed


def load_experts(snapshot, global_index, device, shard):
    """Return routed and shared packed experts for one TP rank."""
    if shard.world_size not in (4, 8):
        raise ValueError("K3.1 PMUL1X requires TP4 or TP8")
    base = Path(snapshot) / "experts" / f"exlr8-layer-{global_index:03}"
    with safe_open(base.with_suffix(".index.safetensors"), framework="pt", device="cpu") as index:
        routed = _load(index, base.with_suffix(".k1p5.safetensors"), device, shard, shared=False)
        shared = _load(index, base.with_suffix(".k2.safetensors"), device, shard, shared=True)
    return routed, shared


@torch.library.custom_op("flare::kimi31_pmul1x", mutates_args=())
def _project(x: torch.Tensor, codes: torch.Tensor, blocks: torch.Tensor, channels: torch.Tensor,
             signs: torch.Tensor, ids: torch.Tensor | None, weights: torch.Tensor | None) -> torch.Tensor:
    from b12x.moe.pmul1x import pmul1x_moe_out, pmul1x_workspace

    specs = pmul1x_workspace(x.shape[0], codes.shape[1], blocks.shape[-1], channels.shape[-1] // 128,
                             shared=ids is None)[2]
    scratch = [torch.empty(shape, dtype=dtype, device=x.device) for shape, dtype in specs]
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    return pmul1x_moe_out(x.contiguous(), codes, blocks, channels, signs,
                          ids.contiguous() if ids is not None else None,
                          weights.contiguous() if weights is not None else None, out, scratch)


@_project.register_fake
def _shape(x, codes, blocks, channels, signs, ids, weights):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


class PreparedPMUL1X:
    """A packed projection owns no concurrent stream or persistent scratch."""

    concurrent = False

    def __init__(self, packed):
        from b12x.moe.pmul1x import prepare_pmul1x

        self.packed = packed
        prepare_pmul1x(packed.codes.device)

    def __call__(self, x, ids=None, weights=None):
        p = self.packed
        return _project(x, p.codes, p.blocks, p.channels, p.signs, ids, weights)
