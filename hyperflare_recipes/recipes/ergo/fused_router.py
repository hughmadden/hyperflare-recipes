# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch BF16-TC fused sigmoid top-k router wrapper for SM120 / SM89 Ergo.

Wraps ``b12x.moe._fused_sigmoid_router.compile_fused_sigmoid_router`` in a
CUDA-graph-safe, torch.compile-friendly custom op (``flare::ergo_fused_sigmoid_router``)
for decode/verify shapes ``1 <= tokens <= 16``, with automatic fallback to
``UnquantizedProjection + PreparedRouter`` when disabled or unavailable.
"""

from __future__ import annotations

import importlib.util
import inspect
import os

import torch

from hyperflare_recipes.components.moe import RouterScratch
from ignition.preparation.persistent import persistent_copy

_RUNNER_CACHE: dict[tuple, tuple[object, bool]] = {}


def _accepts_kwarg(fn: object, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    return kw in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def is_fused_router_enabled() -> bool:
    return os.environ.get("FLARE_ERGO_FUSED_ROUTER", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def fused_router_max_tokens() -> int:
    raw = os.environ.get("FLARE_ERGO_FUSED_ROUTER_MAX_TOKENS", "16").strip()
    return max(0, min(32, int(raw))) if raw else 16


def fused_router_split_k(hidden: int) -> int:
    raw = os.environ.get("FLARE_ERGO_FUSED_ROUTER_SPLIT_K", "4").strip()
    sk = int(raw) if raw else 4
    from b12x.gemm.bf16_gemv._tensor_core import tc_chunk_k

    chunks = hidden // tc_chunk_k(hidden)
    while sk > 1 and chunks % sk != 0:
        sk -= 1
    return max(1, sk)


def _has_b12x_fused_router() -> bool:
    try:
        return importlib.util.find_spec("b12x.moe._fused_sigmoid_router") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def can_use_fused_sigmoid_router(
    *,
    tokens: int,
    router_weight: object,
    router_bias: torch.Tensor | None,
    hidden: int,
    num_experts: int,
    top_k: int,
) -> bool:
    if not is_fused_router_enabled() or not _has_b12x_fused_router():
        return False
    if not isinstance(router_weight, torch.Tensor) or router_weight.dtype != torch.bfloat16:
        return False
    if router_weight.shape != (num_experts, hidden) or not router_weight.is_contiguous():
        return False
    if router_bias is not None and (
        router_bias.dtype != torch.float32
        or router_bias.shape != (num_experts,)
        or not router_bias.is_contiguous()
    ):
        return False
    max_t = fused_router_max_tokens()
    if not (1 <= tokens <= max_t <= 32):
        return False
    if hidden <= 0 or hidden % 32 != 0:
        return False
    if num_experts <= 0 or num_experts % 32 != 0 or num_experts > 1024:
        return False
    if not (1 <= top_k <= min(32, num_experts)):
        return False
    return True


def _get_runner(
    ordinal: int,
    hidden: int,
    experts: int,
    top_k: int,
    max_rows: int,
    split_k: int,
    has_bias: bool,
    routed_scaling_factor: float,
    has_valid_tokens: bool = False,
) -> tuple[object, bool]:
    key = (
        ordinal,
        hidden,
        experts,
        top_k,
        max_rows,
        split_k,
        has_bias,
        float(routed_scaling_factor),
        bool(has_valid_tokens),
    )
    entry = _RUNNER_CACHE.get(key)
    if entry is None:
        from b12x.moe._fused_sigmoid_router import compile_fused_sigmoid_router

        compile_kwargs = dict(
            device=torch.device("cuda", ordinal),
            hidden=hidden,
            experts=experts,
            top_k=top_k,
            max_rows=max_rows,
            split_k=split_k,
            has_correction_bias=has_bias,
            renormalize=True,
            routed_scaling_factor=float(routed_scaling_factor),
        )
        if _accepts_kwarg(compile_fused_sigmoid_router, "has_valid_tokens"):
            compile_kwargs["has_valid_tokens"] = bool(has_valid_tokens)
        runner = compile_fused_sigmoid_router(**compile_kwargs)
        entry = (runner, _accepts_kwarg(runner, "num_valid_tokens"))
        _RUNNER_CACHE[key] = entry
    return entry


@torch.library.custom_op(
    "flare::ergo_fused_sigmoid_router",
    mutates_args=("logits", "scratch", "flags", "selected", "ids", "weights"),
)
def _ergo_fused_sigmoid_router_op(
    source: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    logits: torch.Tensor,
    scratch: torch.Tensor,
    flags: torch.Tensor,
    selected: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    hidden: int,
    experts: int,
    top_k: int,
    split_k: int,
    routed_scaling_factor: float,
) -> None:
    ordinal = source.device.index if source.device.index is not None else torch.cuda.current_device()
    runner, accepts_valid_tokens = _get_runner(
        ordinal,
        int(hidden),
        int(experts),
        int(top_k),
        int(source.shape[0]),
        int(split_k),
        correction_bias is not None,
        float(routed_scaling_factor),
        num_valid_tokens is not None,
    )
    if accepts_valid_tokens:
        runner(
            source,
            weight,
            correction_bias,
            logits,
            scratch,
            flags,
            selected,
            ids,
            weights,
            num_valid_tokens=num_valid_tokens,
        )
    else:
        runner(source, weight, correction_bias, logits, scratch, flags, selected, ids, weights)
        if num_valid_tokens is not None:
            rows = torch.arange(source.shape[0], device=source.device, dtype=num_valid_tokens.dtype)
            invalid = (rows >= num_valid_tokens.reshape(())).unsqueeze(1)
            ids.masked_fill_(invalid, -1)
            weights.masked_fill_(invalid, 0.0)


@_ergo_fused_sigmoid_router_op.register_fake
def _fake_ergo_fused_sigmoid_router_op(*args, **kwargs) -> None:
    pass


class PreparedFusedSigmoidRouter(torch.nn.Module):
    """Single-launch fused BF16-TC GEMV + FP32 sigmoid top-k router for SM120 / SM89."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: torch.Tensor,
        correction_bias: torch.Tensor | None,
        *,
        top_k: int,
        routed_scaling_factor: float,
        split_k: int | None = None,
        has_valid_tokens: bool = False,
    ):
        super().__init__()
        from b12x.moe._fused_sigmoid_router import fused_router_scratch_shape

        self.tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.experts = int(weight.shape[0])
        self.top_k = int(top_k)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.split_k = fused_router_split_k(self.hidden) if split_k is None else int(split_k)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.weight = weight
        self.correction_bias = correction_bias

        rounded_rows = ((self.tokens + 7) // 8) * 8
        sc_elems, fl_elems = fused_router_scratch_shape(rounded_rows, self.experts, self.split_k)
        self.sc_elems = int(sc_elems)
        # Persistent zero-initialized flags (self-reset in-kernel for CUDA-graph replay).
        self.flags = persistent_copy(torch.zeros((fl_elems,), dtype=torch.uint32, device=source.device))

        ordinal = source.device.index if source.device.index is not None else torch.cuda.current_device()
        _get_runner(
            ordinal,
            self.hidden,
            self.experts,
            self.top_k,
            self.tokens,
            self.split_k,
            correction_bias is not None,
            self.routed_scaling_factor,
            self.has_valid_tokens,
        )

    def forward(
        self,
        source: torch.Tensor,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> RouterScratch:
        dev = source.device
        logits = torch.empty((self.tokens, self.experts), dtype=torch.float32, device=dev)
        scratch = torch.empty((self.sc_elems,), dtype=torch.float32, device=dev)
        selected = torch.empty((self.tokens, self.top_k), dtype=torch.float32, device=dev)
        ids = torch.empty((self.tokens, self.top_k), dtype=torch.int32, device=dev)
        weights = torch.empty((self.tokens, self.top_k), dtype=torch.float32, device=dev)
        _ergo_fused_sigmoid_router_op(
            source,
            self.weight,
            self.correction_bias,
            num_valid_tokens,
            logits,
            scratch,
            self.flags,
            selected,
            ids,
            weights,
            self.hidden,
            self.experts,
            self.top_k,
            self.split_k,
            self.routed_scaling_factor,
        )
        return RouterScratch(selected, ids, weights)
