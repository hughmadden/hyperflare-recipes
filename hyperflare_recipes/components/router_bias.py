# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-address mutable multi-profile MoE router logit bias socket.

Applies per-request, per-layer additive expert logit biases to router logits
immediately before Top-K routing. When ``obs_router_bias_enable[0] == 0`` (or a
request selects ``router_profile < 0`` or an inactive layer), the kernel exits
immediately with zero memory writes, preserving 0-ULP idle parity.
"""

from __future__ import annotations

from dataclasses import dataclass

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.overlay_spec import (
    ROUTER_BIAS_ACTIVE_BUFFER,
    ROUTER_BIAS_BUFFER_NAMES,
    ROUTER_BIAS_ENABLE_BUFFER,
    ROUTER_BIAS_INPUT_NAMES,
    ROUTER_BIAS_TABLE_BUFFER,
    ROUTER_PROFILE_DEFAULT,
    ROUTER_PROFILE_MIN,
    ROUTER_PROFILE_PARAMETER,
    ROUTER_PROFILES_BUFFER,
    _DEFAULT_NUM_LAYERS,
    _DEFAULT_NUM_ROUTED_EXPERTS,
    _check_nonbool_int,
    estimate_router_bias_bytes,
)
from hyperflare_recipes.components.steering import TEXT_FORWARD_GRAPH_KINDS
from hyperflare_recipes.components.untrusted_spans import gather_token_profile_ids


def bind_router_bias_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    profiles: int,
) -> tuple[dict, ...]:
    """Attach submission-row ``router_profiles`` binding to text-forward graphs."""
    profile_count = _check_nonbool_int(profiles, "profiles")
    if profile_count < 0:
        raise ValueError(f"router bias profiles must be non-negative, got {profile_count}")
    if profile_count == 0:
        return ()
    profile_binding = c.binding(
        ROUTER_PROFILES_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=ROUTER_PROFILE_PARAMETER,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[ROUTER_PROFILES_BUFFER] = profile_binding
    return (
        c.core_parameter(
            ROUTER_PROFILE_PARAMETER,
            ROUTER_PROFILE_DEFAULT,
            minimum=ROUTER_PROFILE_MIN,
            maximum=float(profile_count - 1),
        ),
    )


@dataclass(frozen=True)
class RouterBiasBuffers:
    """Fixed-address mutable GPU buffers for multi-profile MoE router logit bias."""

    num_profiles: int
    num_layers: int
    num_experts: int
    obs_router_bias_enable: torch.Tensor
    obs_router_bias_active: torch.Tensor
    obs_router_bias_table: torch.Tensor
    router_profiles: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        num_profiles: int,
        device: torch.device | str,
        *,
        num_layers: int = _DEFAULT_NUM_LAYERS,
        num_experts: int = _DEFAULT_NUM_ROUTED_EXPERTS,
        request_capacity: int | None = None,
        persistent: bool = False,
    ) -> RouterBiasBuffers:
        """Allocate zero-initialized fixed-address router bias buffers."""
        profiles = _check_nonbool_int(num_profiles, "num_profiles")
        layers = _check_nonbool_int(num_layers, "num_layers")
        experts = _check_nonbool_int(num_experts, "num_experts")
        if profiles < 1 or layers < 1 or experts < 1:
            raise ValueError("num_profiles, num_layers, and num_experts must be positive integers")
        if request_capacity is not None:
            rc = _check_nonbool_int(request_capacity, "request_capacity")
            if rc < 1:
                raise ValueError(f"request_capacity must be positive, got {rc}")
        dev = torch.device(device)
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return persistent_zeros(shape, dtype, dev)
        else:
            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return torch.zeros(shape, dtype=dtype, device=dev)

        router_profiles = None
        if request_capacity is not None:
            router_profiles = zeros((request_capacity,), torch.float32)
            router_profiles.fill_(ROUTER_PROFILE_DEFAULT)

        return cls(
            num_profiles=profiles,
            num_layers=layers,
            num_experts=experts,
            obs_router_bias_enable=zeros((1,), torch.int32),
            obs_router_bias_active=zeros((profiles, layers), torch.int32),
            obs_router_bias_table=zeros((profiles, layers, experts), torch.bfloat16),
            router_profiles=router_profiles,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        """Return all named fixed-address device tensors for prepared-model registration."""
        result: dict[str, torch.Tensor] = {
            ROUTER_BIAS_ENABLE_BUFFER: self.obs_router_bias_enable,
            ROUTER_BIAS_ACTIVE_BUFFER: self.obs_router_bias_active,
            ROUTER_BIAS_TABLE_BUFFER: self.obs_router_bias_table,
        }
        if self.router_profiles is not None:
            result[ROUTER_PROFILES_BUFFER] = self.router_profiles
        return result

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.buffers().values())

    def clear(self) -> None:
        """Disable all router biases (0-ULP idle state)."""
        self.obs_router_bias_enable.zero_()
        self.obs_router_bias_active.zero_()
        self.obs_router_bias_table.zero_()

    def set_profile_layer_bias(
        self,
        profile: int,
        layer_idx: int,
        bias: torch.Tensor,
        *,
        active: bool | None = None,
    ) -> None:
        """Write one ``[num_experts]`` bias vector for ``(profile, layer_idx)`` and refresh enable."""
        p_idx = _check_nonbool_int(profile, "profile")
        l_idx = _check_nonbool_int(layer_idx, "layer_idx")
        if not (0 <= p_idx < self.num_profiles):
            raise ValueError(f"profile {p_idx} out of range 0..{self.num_profiles - 1}")
        if not (0 <= l_idx < self.num_layers):
            raise ValueError(f"layer_idx {l_idx} out of range 0..{self.num_layers - 1}")
        if bias.ndim != 1 or bias.shape[0] != self.num_experts:
            raise ValueError(
                f"bias must be 1D [{self.num_experts}], got {tuple(bias.shape)}"
            )
        if not bool(torch.isfinite(bias).all()):
            raise ValueError("router bias values must be finite")
        bf16 = bias.to(device=self.obs_router_bias_table.device, dtype=torch.bfloat16)
        self.obs_router_bias_table[p_idx, l_idx].copy_(bf16)
        is_active = bool((bf16 != 0).any().item()) if active is None else bool(active)
        self.obs_router_bias_active[p_idx, l_idx] = 1 if is_active else 0
        any_active = bool((self.obs_router_bias_active != 0).any().item())
        self.obs_router_bias_enable[0] = 1 if any_active else 0


@triton.jit
def _router_bias_add_kernel(
    EnablePtr,
    ActivePtr,
    TablePtr,
    TokenProfilesPtr,
    LogitsPtr,
    active_prof_stride,
    table_prof_stride,
    table_layer_stride,
    logits_row_stride,
    layer_idx,
    NUM_PROFILES: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Add ``obs_router_bias_table[p, layer_idx, e]`` in FP32 to ``router_logits[t, e]``."""
    if tl.load(EnablePtr).to(tl.int32) == 0:
        return
    t = tl.program_id(0).to(tl.int64)
    p = tl.load(TokenProfilesPtr + t).to(tl.int32)
    if p < 0 or p >= NUM_PROFILES:
        return
    if tl.load(ActivePtr + p.to(tl.int64) * active_prof_stride + layer_idx).to(tl.int32) == 0:
        return
    e_blk = tl.program_id(1).to(tl.int64)
    cols = e_blk * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = cols < NUM_EXPERTS
    bias_base = (
        TablePtr
        + p.to(tl.int64) * table_prof_stride
        + tl.cast(layer_idx, tl.int64) * table_layer_stride
    )
    out_ptrs = LogitsPtr + t * logits_row_stride + cols
    cur = tl.load(out_ptrs, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_base + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptrs, (cur + bias).to(LogitsPtr.dtype.element_ty), mask=mask)


def _apply_router_bias_cpu(
    router_logits: torch.Tensor,
    router_bias: RouterBiasBuffers,
    layer_idx: int,
    token_profiles: torch.Tensor,
) -> torch.Tensor:
    if int(router_bias.obs_router_bias_enable[0].item()) == 0:
        return router_logits
    rows = int(router_logits.shape[0])
    num_profiles = router_bias.num_profiles
    for t in range(rows):
        p = int(token_profiles[t].item())
        if p < 0 or p >= num_profiles:
            continue
        if int(router_bias.obs_router_bias_active[p, layer_idx].item()) == 0:
            continue
        bias = router_bias.obs_router_bias_table[p, layer_idx].float()
        router_logits[t].copy_((router_logits[t].float() + bias).to(router_logits.dtype))
    return router_logits


def apply_router_bias(
    router_logits: torch.Tensor,
    router_bias: RouterBiasBuffers,
    *,
    layer_idx: int,
    token_profiles: torch.Tensor | None = None,
    request_rows: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply in-place gated per-profile MoE router logit biases before Top-K routing."""
    idx = _check_nonbool_int(layer_idx, "layer_idx")
    if not (0 <= idx < router_bias.num_layers):
        raise ValueError(f"layer_idx {idx} out of range 0..{router_bias.num_layers - 1}")
    if (
        router_logits.ndim != 2
        or router_logits.shape[1] != router_bias.num_experts
        or router_logits.stride(1) != 1
        or router_logits.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            f"apply_router_bias expects contiguous-inner FP32/BF16 router_logits [T, {router_bias.num_experts}], "
            f"got {router_logits.dtype}{tuple(router_logits.shape)}"
        )
    dev = router_bias.obs_router_bias_enable.device
    if router_logits.device != dev:
        raise ValueError("router_logits and router_bias buffers must reside on the same device")
    rows = int(router_logits.shape[0])
    if token_profiles is None:
        if request_rows is None or router_bias.router_profiles is None:
            raise ValueError(
                "apply_router_bias requires token_profiles or (router_bias.router_profiles and request_rows)"
            )
        token_profiles = gather_token_profile_ids(
            router_bias.router_profiles,
            request_rows,
            valid_mask,
        )
    if (
        token_profiles.ndim != 1
        or token_profiles.shape[0] != rows
        or token_profiles.dtype != torch.int32
        or token_profiles.stride(0) != 1
    ):
        raise ValueError(
            f"token_profiles must be contiguous int32[{rows}], got {token_profiles.dtype}{tuple(token_profiles.shape)}"
        )
    if token_profiles.device != dev:
        raise ValueError("token_profiles must reside on the same device as router_logits")
    if rows == 0:
        return router_logits
    if dev.type != "cuda":
        return _apply_router_bias_cpu(router_logits, router_bias, idx, token_profiles)

    block_e = min(512, triton.next_power_of_2(router_bias.num_experts))
    num_warps = 8 if block_e >= 512 else 4
    torch.library.wrap_triton(_router_bias_add_kernel)[
        (rows, triton.cdiv(router_bias.num_experts, block_e))
    ](
        router_bias.obs_router_bias_enable,
        router_bias.obs_router_bias_active,
        router_bias.obs_router_bias_table,
        token_profiles,
        router_logits,
        router_bias.obs_router_bias_active.stride(0),
        router_bias.obs_router_bias_table.stride(0),
        router_bias.obs_router_bias_table.stride(1),
        router_logits.stride(0),
        idx,
        NUM_PROFILES=router_bias.num_profiles,
        NUM_EXPERTS=router_bias.num_experts,
        BLOCK_E=block_e,
        num_warps=num_warps,
    )
    return router_logits


__all__ = [
    "ROUTER_BIAS_ACTIVE_BUFFER",
    "ROUTER_BIAS_BUFFER_NAMES",
    "ROUTER_BIAS_ENABLE_BUFFER",
    "ROUTER_BIAS_INPUT_NAMES",
    "ROUTER_BIAS_TABLE_BUFFER",
    "ROUTER_PROFILE_DEFAULT",
    "ROUTER_PROFILE_MIN",
    "ROUTER_PROFILE_PARAMETER",
    "ROUTER_PROFILES_BUFFER",
    "RouterBiasBuffers",
    "_router_bias_add_kernel",
    "apply_router_bias",
    "bind_router_bias_contract",
    "estimate_router_bias_bytes",
]
