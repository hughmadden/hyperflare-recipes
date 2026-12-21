# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM89 HexInt8 (HX8) linear projections and HexInt6 (HX6) routed experts."""

from dataclasses import dataclass
from typing import Optional

import torch
from b12x.preparation import CompileJob, PreparedCall

from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from .native_operator import native_contract, native_plan

HX8_LINEAR_COMPONENT = "flare.sm89.hexint8_linear"
HX6_LINEAR_COMPONENT = "flare.sm89.hexint6_linear"
HX6_MOE_COMPONENT = "flare.sm89.hexint6_moe"


@weight_container(("w_packed", "s_packed", "sign_bits"))
@dataclass(frozen=True)
class HexInt6Weight:
    """Prepared SM89 HexInt6 (INT6 g128 + RHT-128) dense linear projection weight."""

    w_packed: torch.Tensor
    s_packed: torch.Tensor
    sign_bits: torch.Tensor
    in_features: int
    out_features: int

    @property
    def device(self) -> torch.device:
        return self.w_packed.device


@weight_container(("w_packed", "s_packed", "sign_bits"))
@dataclass(frozen=True)
class HexInt8Weight:
    """Prepared SM89 HexInt8 (INT8 g128 + RHT-128) linear projection weight."""

    w_packed: torch.Tensor
    s_packed: torch.Tensor
    sign_bits: torch.Tensor
    in_features: int
    out_features: int

    @property
    def device(self) -> torch.device:
        return self.w_packed.device


@weight_container(("w13_packed", "s13_packed", "w2_packed", "s2_packed", "sign_gu", "sign_dn"))
@dataclass(frozen=True, eq=False)
class HexInt6Experts:
    """Prepared SM89 HexInt6 (INT6 g128 + RHT-128) routed SwiGLU experts."""

    w13_packed: torch.Tensor
    s13_packed: torch.Tensor
    w2_packed: torch.Tensor
    s2_packed: torch.Tensor
    sign_gu: torch.Tensor
    sign_dn: torch.Tensor
    num_experts: int
    hidden_size: int
    intermediate_size: int
    has_csf_blocks: bool = False

    @property
    def device(self) -> torch.device:
        return self.w13_packed.device


@torch.library.custom_op("flare::hx8_linear_out", mutates_args=("output", "workspace"))
def _hx8_linear_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    from b12x.quantization.hexint import hx8_linear_out

    hx8_linear_out(source, w_packed, s_packed, sign_bits, output, workspace)


@_hx8_linear_out.register_fake
def _fake_hx8_linear_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    pass


@torch.library.custom_op("flare::hx8_prep_rht128_int8", mutates_args=("x_q", "x_s"))
def _hx8_prep_rht128_int8(
    source: torch.Tensor,
    sign_bits: torch.Tensor,
    x_q: torch.Tensor,
    x_s: torch.Tensor,
) -> None:
    from b12x.quantization.hexint._sm89_hexint import hx8_prep_rht128_int8_out

    hx8_prep_rht128_int8_out(source, sign_bits, x_q, x_s)


@_hx8_prep_rht128_int8.register_fake
def _fake_hx8_prep_rht128_int8(
    source: torch.Tensor,
    sign_bits: torch.Tensor,
    x_q: torch.Tensor,
    x_s: torch.Tensor,
) -> None:
    pass


@torch.library.custom_op("flare::hx8_linear_prequant_out", mutates_args=("output", "workspace"))
def _hx8_linear_prequant_out(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    from b12x.quantization.hexint._sm89_hexint import hx8_linear_prequant_out

    hx8_linear_prequant_out(x_q, x_s, w_packed, s_packed, output, workspace)


@_hx8_linear_prequant_out.register_fake
def _fake_hx8_linear_prequant_out(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    pass


@torch.library.custom_op("flare::hx8_swiglu_down_out", mutates_args=("output", "workspace"))
def _hx8_swiglu_down_out(
    gate_up: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    round_silu: bool = True,
) -> None:
    from b12x.quantization.hexint._sm89_hexint import hx8_swiglu_down_out

    hx8_swiglu_down_out(
        gate_up,
        w_packed,
        s_packed,
        sign_bits,
        output,
        workspace,
        round_silu=bool(round_silu),
    )


@_hx8_swiglu_down_out.register_fake
def _fake_hx8_swiglu_down_out(
    gate_up: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    round_silu: bool = True,
) -> None:
    pass


@dataclass(frozen=True)
class HexInt8PrequantizedActivation:
    """Shared per-block RHT-128 + dynamic INT8 pre-quantized activation for HX8 dense prefill."""

    x_q: torch.Tensor
    x_s: torch.Tensor
    sign_bits: torch.Tensor


def prequantize_hx8_int8(
    source: torch.Tensor,
    sign_bits: torch.Tensor,
) -> HexInt8PrequantizedActivation:
    """Pre-quantize BF16 ``[M, K]`` activation once via RHT-128 + dynamic INT8 for shared HX8 projections."""
    if source.ndim != 2 or source.dtype != torch.bfloat16:
        raise ValueError("prequantize_hx8_int8 requires BF16 [M, K] source")
    if not source.is_contiguous():
        source = source.contiguous()
    m, k = int(source.shape[0]), int(source.shape[1])
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"prequantize_hx8_int8 requires K % 128 == 0, got K={k}")
    x_q = torch.empty((m, k), dtype=torch.int8, device=source.device)
    x_s = torch.empty((m, k // 128), dtype=torch.float32, device=source.device)
    _hx8_prep_rht128_int8(source, sign_bits, x_q, x_s)
    return HexInt8PrequantizedActivation(x_q=x_q, x_s=x_s, sign_bits=sign_bits)


def hx8_prefill_bm128_enabled() -> bool:
    """Return True when Wave 4 P1 BM=128 HX8 dense prefill is enabled (default off on AD102)."""
    from b12x.quantization.hexint._sm89_hexint import _hx8_prefill_bm128_enabled

    return _hx8_prefill_bm128_enabled()


def hx8_swiglu_fusion_enabled() -> bool:
    """Return True when Wave 4 P1b fused SwiGLU+RHT-128+INT8 -> HX8 down is enabled (default on)."""
    from b12x.quantization.hexint._sm89_hexint import hx8_swiglu_fusion_enabled as _b12x_swiglu_enabled

    return _b12x_swiglu_enabled()


def supports_fused_hx8_swiglu_down(
    tokens: int,
    gate_up_weight,
    down_weight,
    *,
    down_bias=None,
    swiglu_limit: float = float("inf"),
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> bool:
    """True when ``PreparedMLP`` should fuse ``SwiGLU + RHT-128 + INT8 -> HX8 down`` (Wave 4 P1b)."""
    return (
        hx8_swiglu_fusion_enabled()
        and isinstance(gate_up_weight, HexInt8Weight)
        and isinstance(down_weight, HexInt8Weight)
        and int(tokens) >= 256
        and int(down_weight.out_features) > 64
        and int(down_weight.in_features) > 0
        and (int(down_weight.in_features) % 128) == 0
        and down_bias is None
        and swiglu_limit == float("inf")
        and not clamp_after_silu
        and swiglu_alpha == 1.0
        and swiglu_beta == 0.0
    )


@torch.library.custom_op("flare::hx6_moe_out", mutates_args=("output", "workspace"))
def _hx6_moe_out(
    source: torch.Tensor,
    w13_packed: torch.Tensor,
    s13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    s2_packed: torch.Tensor,
    sign_gu: torch.Tensor,
    sign_dn: torch.Tensor,
    router_ids: torch.Tensor,
    router_weights: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    num_valid_tokens: Optional[torch.Tensor] = None,
) -> None:
    from b12x.quantization.hexint import hx6_moe_out

    hx6_moe_out(
        source,
        w13_packed,
        s13_packed,
        w2_packed,
        s2_packed,
        sign_gu,
        sign_dn,
        router_ids,
        router_weights,
        output,
        workspace,
        num_valid_tokens=num_valid_tokens,
    )


@_hx6_moe_out.register_fake
def _fake_hx6_moe_out(
    source: torch.Tensor,
    w13_packed: torch.Tensor,
    s13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    s2_packed: torch.Tensor,
    sign_gu: torch.Tensor,
    sign_dn: torch.Tensor,
    router_ids: torch.Tensor,
    router_weights: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    num_valid_tokens: Optional[torch.Tensor] = None,
) -> None:
    pass


def compile_sm89_hexint(ordinal: int):
    """Compile (or load from disk cache) the SM89 HexInt cubin carrier for ``ordinal``."""
    from b12x.quantization.hexint import prepare_sm89_hexint_program

    return prepare_sm89_hexint_program(ordinal)


@dataclass(frozen=True)
class HexInt8LinearQuery:
    max_tokens: int
    in_features: int
    out_features: int


@dataclass(frozen=True)
class HexInt6MoeQuery:
    max_tokens: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int


HX8_LINEAR_CONTRACT = native_contract(
    component_id=HX8_LINEAR_COMPONENT,
    query_type=HexInt8LinearQuery,
    tactics=lambda query: ("sm89_cubin",),
    semantic_version=1,
)

HX6_MOE_CONTRACT = native_contract(
    component_id=HX6_MOE_COMPONENT,
    query_type=HexInt6MoeQuery,
    tactics=lambda query: ("sm89_cubin",),
    semantic_version=1,
)


class _HexInt8LinearState:
    implementation = "sm89_hexint8"

    def __init__(self, device: torch.device, query: HexInt8LinearQuery):
        from b12x.quantization.hexint import (
            hx8_linear_workspace_bytes,
            load_sm89_hexint_functions,
            prepare_sm89_hexint_program,
        )

        self.device = device
        self.query = query
        self.program = prepare_sm89_hexint_program(device)
        # Pre-load the SM89 cubin CUmodule outside CUDA graph capture so heliopause
        # captures cuModuleLoadData and graph capture sees only cuLaunchKernel.
        # Do not store CUfunction handles on self: prepared state must stay picklable
        # for CompilePool forward_metadata serialization.
        load_sm89_hexint_functions(device)
        self.workspace_nbytes = int(
            hx8_linear_workspace_bytes(
                query.max_tokens, query.in_features, query.out_features, device=device
            )
        )


class _HexInt6MoeState:
    implementation = "sm89_hexint6"

    def __init__(self, device: torch.device, query: HexInt6MoeQuery):
        from b12x.quantization.hexint import (
            hx6_moe_workspace_bytes,
            load_sm89_hexint_functions,
            prepare_sm89_hexint_program,
        )

        self.device = device
        self.query = query
        self.program = prepare_sm89_hexint_program(device)
        # Pre-load outside CUDA graph capture without retaining unpicklable CUfunction handles.
        load_sm89_hexint_functions(device)
        self.workspace_nbytes = int(
            hx6_moe_workspace_bytes(
                query.max_tokens,
                query.hidden_size,
                query.intermediate_size,
                query.num_experts,
                query.top_k,
                device=device,
            )
        )


def plan_hx8_linear(max_tokens: int, in_features: int, out_features: int, device):
    """Declare one exact-shape SM89 HexInt8 linear operator."""
    from b12x.quantization.hexint import hx8_linear_workspace_bytes

    query = HexInt8LinearQuery(int(max_tokens), int(in_features), int(out_features))
    dev = torch.device(device)
    nbytes = int(
        hx8_linear_workspace_bytes(
            query.max_tokens, query.in_features, query.out_features, device=dev
        )
    )
    return native_plan(
        contract=HX8_LINEAR_CONTRACT,
        query=query,
        device=dev,
        scratch_bytes=lambda _tactic: nbytes,
        materialize=lambda _tactic: _HexInt8LinearState(dev, query),
    )


def plan_hx6_moe(
    max_tokens: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    device,
):
    """Declare one exact-shape SM89 HexInt6 routed-expert operator."""
    from b12x.quantization.hexint import hx6_moe_workspace_bytes

    query = HexInt6MoeQuery(
        int(max_tokens),
        int(num_experts),
        int(hidden_size),
        int(intermediate_size),
        int(top_k),
    )
    dev = torch.device(device)
    nbytes = int(
        hx6_moe_workspace_bytes(
            query.max_tokens,
            query.hidden_size,
            query.intermediate_size,
            query.num_experts,
            query.top_k,
            device=dev,
        )
    )
    return native_plan(
        contract=HX6_MOE_CONTRACT,
        query=query,
        device=dev,
        scratch_bytes=lambda _tactic: nbytes,
        materialize=lambda _tactic: _HexInt6MoeState(dev, query),
    )


def _validate_hx8_weight(weight: HexInt8Weight, device: torch.device) -> tuple[int, int]:
    if not isinstance(weight, HexInt8Weight):
        raise TypeError("HexInt8Projection requires a HexInt8Weight")
    k, n = int(weight.in_features), int(weight.out_features)
    if k <= 0 or n <= 0 or k % 128 or n % 16:
        raise ValueError(f"HexInt8Weight requires 128-aligned in_features and 16-aligned out_features; got ({k}, {n})")
    if (
        weight.w_packed.dtype != torch.uint32
        or tuple(weight.w_packed.shape) != (n // 16, k // 128, 4, 4, 32)
        or not weight.w_packed.is_contiguous()
    ):
        raise ValueError("HexInt8Weight.w_packed must be contiguous uint32 [N//16, K//128, 4, 4, 32]")
    if (
        weight.s_packed.dtype != torch.float16
        or tuple(weight.s_packed.shape) != (n // 16, k // 128, 16)
        or not weight.s_packed.is_contiguous()
    ):
        raise ValueError("HexInt8Weight.s_packed must be contiguous float16 [N//16, K//128, 16]")
    if (
        weight.sign_bits.dtype != torch.uint32
        or tuple(weight.sign_bits.shape) != (k // 32,)
        or not weight.sign_bits.is_contiguous()
    ):
        raise ValueError("HexInt8Weight.sign_bits must be contiguous uint32 [K//32]")
    if any(t.device != device for t in (weight.w_packed, weight.s_packed, weight.sign_bits)):
        raise ValueError("HexInt8Weight tensors must match the projection device")
    return k, n


def _validate_hx6_experts(experts: HexInt6Experts, device: torch.device) -> None:
    if not isinstance(experts, HexInt6Experts):
        raise TypeError("HexInt6RoutedExperts requires HexInt6Experts")
    if (
        experts.num_experts <= 0
        or experts.hidden_size <= 0
        or experts.intermediate_size <= 0
        or experts.hidden_size % 128
        or experts.intermediate_size % 128
    ):
        raise ValueError("HexInt6Experts require positive 128-aligned hidden_size and intermediate_size")
    for name, tensor, dtype in (
        ("w13_packed", experts.w13_packed, torch.uint32),
        ("s13_packed", experts.s13_packed, torch.float16),
        ("w2_packed", experts.w2_packed, torch.uint32),
        ("s2_packed", experts.s2_packed, torch.float16),
    ):
        if (
            tensor.dtype != dtype
            or tensor.ndim < 2
            or tensor.shape[0] != experts.num_experts
            or not tensor.is_contiguous()
            or tensor.device != device
        ):
            raise ValueError(f"HexInt6Experts.{name} must be contiguous {dtype} on {device} with axis 0 == num_experts")
    for name, tensor, expected_len in (
        ("sign_gu", experts.sign_gu, experts.hidden_size // 32),
        ("sign_dn", experts.sign_dn, experts.intermediate_size // 32),
    ):
        if (
            tensor.dtype != torch.uint32
            or tuple(tensor.shape) != (expected_len,)
            or not tensor.is_contiguous()
            or tensor.device != device
        ):
            raise ValueError(f"HexInt6Experts.{name} must be contiguous uint32 [{expected_len}] on {device}")


class HexInt8Projection:
    """Prepared SM89 HexInt8 projection with bound or forward-local storage."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: HexInt8Weight,
        output: Optional[torch.Tensor] = None,
        *,
        session,
        name: str,
        workspace: Optional[ScratchArena | torch.Tensor] = None,
    ) -> None:
        k, n = _validate_hx8_weight(weight, source.device)
        if source.ndim != 2 or source.shape[1] != k or source.dtype != torch.bfloat16:
            raise ValueError("HexInt8 projection requires BF16 [M, K] activations")
        if output is not None and (
            output.shape != (source.shape[0], n)
            or output.dtype != torch.bfloat16
            or output.device != source.device
        ):
            raise ValueError("HexInt8 output must be BF16 [M, N] on the source device")
        self.weight = weight
        self.in_features = k
        self.out_features = n
        self.bias = None
        self.output = output
        self.output_layout = None
        self.workspace = workspace
        self.preparation_arena = workspace if isinstance(workspace, ScratchArena) else None
        self.workspace_nbytes: Optional[int] = None
        self._functional_requested = False
        self._release_weight = False
        for tensor in (weight.w_packed, weight.s_packed, weight.sign_bits):
            record_numeric_tensor(tensor)

        self.plan = plan_hx8_linear(source.shape[0], k, n, source.device)
        plan = self.plan

        def prepare_call(_state):
            from b12x.quantization.hexint import hx8_linear_out

            storage = planned_scratch(plan.memory_requirements().scratch, workspace)
            src = source if source.is_contiguous() else source.contiguous()
            target = (
                output
                if output is not None and output.is_contiguous()
                else torch.empty((source.shape[0], n), dtype=torch.bfloat16, device=source.device)
            )
            return PreparedCall(
                run=lambda: hx8_linear_out(
                    src, weight.w_packed, weight.s_packed, weight.sign_bits, target, storage
                ),
                owners=prime_owners(workspace, storage, weight, src, target),
            )

        declare(session, (plan.request(name=name, prepare_call=prepare_call),))
        register_finalizer(session, self._finalize_bound, workspace=workspace)

    def _finalize_bound(self) -> None:
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        if self.output is not None:
            self.workspace = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session, release_weight: bool = False):
        """Allocate projection output and workspace inside the traced forward."""
        self._release_weight = self._release_weight or bool(release_weight)
        if self._functional_requested:
            return self
        self._functional_requested = True
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        self.workspace = None
        self.workspace_nbytes = None
        register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self) -> None:
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        self.workspace = None
        self.preparation_arena = None
        if self._release_weight:
            self.weight = None

    def __call__(
        self,
        source: torch.Tensor,
        output: Optional[torch.Tensor] = None,
        *,
        weight: Optional[HexInt8Weight] = None,
    ) -> torch.Tensor:
        rhs = self.weight if weight is None else weight
        if rhs is None:
            raise RuntimeError("HexInt8 projection requires weights")
        if source.ndim != 2 or source.shape[1] != rhs.in_features or source.dtype != torch.bfloat16:
            raise ValueError("HexInt8 projection input must be BF16 [M, in_features]")
        if not source.is_contiguous():
            source = source.contiguous()
        if self.output is None:
            if self.workspace_nbytes is None:
                raise RuntimeError("functional HexInt8 projection requires preparation before execution")
            if output is not None:
                if self.output_layout is not None:
                    shape, stride, dtype = self.output_layout
                    if (
                        tuple(output.shape) != shape
                        or output.stride() != stride
                        or output.dtype != dtype
                        or output.device != source.device
                    ):
                        raise ValueError("projection output must preserve the prepared shape, strides, dtype, and device")
                target = output
            elif self.output_layout is not None:
                shape, stride, dtype = self.output_layout
                target = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            else:
                target = torch.empty((source.shape[0], rhs.out_features), dtype=torch.bfloat16, device=source.device)
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        else:
            if output is not None and output is not self.output:
                raise ValueError("bound HexInt8 projection output cannot be overridden")
            target = self.output
            workspace = self.workspace
            if workspace is None:
                if self.workspace_nbytes is None:
                    raise RuntimeError("HexInt8 projection requires preparation before execution")
                workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        if target.is_contiguous():
            _hx8_linear_out(source, rhs.w_packed, rhs.s_packed, rhs.sign_bits, target, workspace)
            return target
        staged = torch.empty(target.shape, dtype=target.dtype, device=source.device)
        _hx8_linear_out(source, rhs.w_packed, rhs.s_packed, rhs.sign_bits, staged, workspace)
        target.copy_(staged)
        return target

    def forward_prequant(
        self,
        prequant: HexInt8PrequantizedActivation,
        output: Optional[torch.Tensor] = None,
        *,
        weight: Optional[HexInt8Weight] = None,
    ) -> torch.Tensor:
        """Execute W8A8 HX8 GEMM using a shared pre-quantized ``(x_q, x_s)`` activation."""
        rhs = self.weight if weight is None else weight
        if rhs is None:
            raise RuntimeError("HexInt8 projection requires weights")
        if rhs.out_features <= 64:
            raise ValueError(f"forward_prequant requires N > 64 (W8A8 regime), got N={rhs.out_features}")
        x_q = prequant.x_q if prequant.x_q.is_contiguous() else prequant.x_q.contiguous()
        x_s = prequant.x_s if prequant.x_s.is_contiguous() else prequant.x_s.contiguous()
        if x_q.ndim != 2 or x_q.shape[1] != rhs.in_features or x_q.dtype != torch.int8:
            raise ValueError("prequant.x_q must be int8 [M, in_features]")
        if self.output is None:
            if self.workspace_nbytes is None:
                raise RuntimeError("functional HexInt8 projection requires preparation before execution")
            if output is not None:
                target = output
            elif self.output_layout is not None:
                shape, stride, dtype = self.output_layout
                target = torch.empty_strided(shape, stride, dtype=dtype, device=x_q.device)
            else:
                target = torch.empty((x_q.shape[0], rhs.out_features), dtype=torch.bfloat16, device=x_q.device)
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=x_q.device)
        else:
            if output is not None and output is not self.output:
                raise ValueError("bound HexInt8 projection output cannot be overridden")
            target = self.output
            workspace = self.workspace
            if workspace is None:
                if self.workspace_nbytes is None:
                    raise RuntimeError("HexInt8 projection requires preparation before execution")
                workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=x_q.device)
        if target.is_contiguous():
            _hx8_linear_prequant_out(x_q, x_s, rhs.w_packed, rhs.s_packed, target, workspace)
            return target
        staged = torch.empty(target.shape, dtype=target.dtype, device=x_q.device)
        _hx8_linear_prequant_out(x_q, x_s, rhs.w_packed, rhs.s_packed, staged, workspace)
        target.copy_(staged)
        return target


class PreparedFusedHx8SwiGLUDown:
    """Fused ``SwiGLU + RHT-128 + dynamic INT8 -> HX8 W8A8 down`` projection (Wave 4 P1).

    Replaces separate ``hyperconnection.run_swiglu`` + ``hx_prep_rht128_int8_sm89`` +
    ``HexInt8Projection`` on ``L4..39`` shared-expert dense prefill (``M >= 256``),
    eliminating the intermediate ``[M, K]`` BF16 DRAM round-trip and one launch per layer.
    """

    is_fused_swiglu_down = True
    supports_residual = False

    def __init__(
        self,
        gate_up: torch.Tensor,
        weight: HexInt8Weight,
        output: Optional[torch.Tensor] = None,
        *,
        session,
        name: str,
        workspace: Optional[ScratchArena | torch.Tensor] = None,
        round_silu: bool = True,
    ) -> None:
        k, n = _validate_hx8_weight(weight, gate_up.device)
        if n <= 64:
            raise ValueError(f"PreparedFusedHx8SwiGLUDown requires out_features > 64, got {n}")
        if gate_up.ndim != 2 or gate_up.shape[1] != 2 * k or gate_up.dtype != torch.bfloat16:
            raise ValueError(f"PreparedFusedHx8SwiGLUDown requires BF16 [M, {2 * k}] gate_up")
        if output is not None and (
            output.shape != (gate_up.shape[0], n)
            or output.dtype != torch.bfloat16
            or output.device != gate_up.device
        ):
            raise ValueError("HexInt8 fused SwiGLU down output must be BF16 [M, N] on gate_up device")
        self.weight = weight
        self.in_features = k
        self.out_features = n
        self.round_silu = bool(round_silu)
        self.bias = None
        self.quantizer_plan = None
        self.output = output
        self.output_layout = None
        self.workspace = workspace
        self.preparation_arena = workspace if isinstance(workspace, ScratchArena) else None
        self.workspace_nbytes: Optional[int] = None
        self._functional_requested = False
        self._release_weight = False
        for tensor in (weight.w_packed, weight.s_packed, weight.sign_bits):
            record_numeric_tensor(tensor)

        self.plan = plan_hx8_linear(gate_up.shape[0], k, n, gate_up.device)
        plan = self.plan
        round_flag = self.round_silu

        def prepare_call(_state):
            from b12x.quantization.hexint._sm89_hexint import hx8_swiglu_down_out

            storage = planned_scratch(plan.memory_requirements().scratch, workspace)
            src = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
            target = (
                output
                if output is not None and output.is_contiguous()
                else torch.empty((gate_up.shape[0], n), dtype=torch.bfloat16, device=gate_up.device)
            )
            return PreparedCall(
                run=lambda: hx8_swiglu_down_out(
                    src,
                    weight.w_packed,
                    weight.s_packed,
                    weight.sign_bits,
                    target,
                    storage,
                    round_silu=round_flag,
                ),
                owners=prime_owners(workspace, storage, weight, src, target),
            )

        declare(session, (plan.request(name=name, prepare_call=prepare_call),))
        register_finalizer(session, self._finalize_bound, workspace=workspace)

    def _finalize_bound(self) -> None:
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        if self.output is not None:
            self.workspace = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session, release_weight: bool = False):
        self._release_weight = self._release_weight or bool(release_weight)
        if self._functional_requested:
            return self
        self._functional_requested = True
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        self.workspace = None
        self.workspace_nbytes = None
        register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self) -> None:
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        self.workspace = None
        self.preparation_arena = None
        if self._release_weight:
            self.weight = None

    def __call__(
        self,
        gate_up: torch.Tensor,
        output: Optional[torch.Tensor] = None,
        *,
        residual: Optional[torch.Tensor] = None,
        weight: Optional[HexInt8Weight] = None,
    ) -> torch.Tensor:
        rhs = self.weight if weight is None else weight
        if rhs is None:
            raise RuntimeError("PreparedFusedHx8SwiGLUDown requires weights")
        if gate_up.ndim != 2 or gate_up.shape[1] != 2 * rhs.in_features or gate_up.dtype != torch.bfloat16:
            raise ValueError("PreparedFusedHx8SwiGLUDown input must be BF16 [M, 2 * in_features]")
        if not gate_up.is_contiguous():
            gate_up = gate_up.contiguous()
        if self.output is None:
            if self.workspace_nbytes is None:
                raise RuntimeError("functional PreparedFusedHx8SwiGLUDown requires preparation before execution")
            if output is not None:
                target = output
            elif self.output_layout is not None:
                shape, stride, dtype = self.output_layout
                target = torch.empty_strided(shape, stride, dtype=dtype, device=gate_up.device)
            else:
                target = torch.empty((gate_up.shape[0], rhs.out_features), dtype=torch.bfloat16, device=gate_up.device)
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=gate_up.device)
        else:
            if output is not None and output is not self.output:
                raise ValueError("bound PreparedFusedHx8SwiGLUDown output cannot be overridden")
            target = self.output
            workspace = self.workspace
            if workspace is None:
                if self.workspace_nbytes is None:
                    raise RuntimeError("PreparedFusedHx8SwiGLUDown requires preparation before execution")
                workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=gate_up.device)
        if target.is_contiguous():
            _hx8_swiglu_down_out(
                gate_up, rhs.w_packed, rhs.s_packed, rhs.sign_bits, target, workspace, self.round_silu
            )
            return target if residual is None else target + residual
        staged = torch.empty(target.shape, dtype=target.dtype, device=gate_up.device)
        _hx8_swiglu_down_out(
            gate_up, rhs.w_packed, rhs.s_packed, rhs.sign_bits, staged, workspace, self.round_silu
        )
        target.copy_(staged)
        return target if residual is None else target + residual


@dataclass(frozen=True)
class _HexInt6Binding:
    implementation: str = "sm89_hexint6"


class HexInt6RoutedExperts:
    """Prepared SM89 HexInt6 routed SwiGLU experts matching ``PreparedRoutedExperts``."""

    reduces_into_shared: bool = False
    grouped_output: bool = False

    def __init__(
        self,
        source: torch.Tensor,
        experts: HexInt6Experts,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace: Optional[ScratchArena | torch.Tensor] = None,
        router_plan=None,
        a4_prefill: bool = False,
        a4_prefill_terms: Optional[int] = None,
        routing=None,
        router=None,
        route_output=None,
        activation_mode=None,
        a_scales=None,
        reserve_sms: int = 0,
    ) -> None:
        del router_plan, routing, route_output, activation_mode
        if isinstance(reserve_sms, bool) or not isinstance(reserve_sms, int) or reserve_sms < 0:
            raise ValueError("reserve_sms must be a non-negative integer")
        if a4_prefill or a4_prefill_terms is not None:
            raise ValueError("HexInt6 routed experts do not support A4 prefill")
        if a_scales is not None:
            raise ValueError("HexInt6 routed experts require BF16 activations, not prequantized MXFP8")
        if isinstance(workspace, ScratchArena):
            reserve_sms = workspace.resolve_reserve_sms(reserve_sms)
        _validate_hx6_experts(experts, source.device)
        if (
            source.ndim != 2
            or source.shape[1] != experts.hidden_size
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
        ):
            raise ValueError("HexInt6 routed experts require contiguous BF16 [tokens, hidden] source")
        tokens = source.shape[0]
        if (
            ids.ndim != 2
            or ids.shape[0] != tokens
            or ids.dtype != torch.int32
            or not ids.is_contiguous()
            or ids.device != source.device
        ):
            raise ValueError("HexInt6 routes require contiguous int32 [tokens, top_k] expert IDs")
        if (
            weights.shape != ids.shape
            or weights.dtype != torch.float32
            or not weights.is_contiguous()
            or weights.device != source.device
        ):
            raise ValueError("HexInt6 routes require contiguous FP32 [tokens, top_k] route weights")
        if (
            output.shape != source.shape
            or output.dtype != torch.bfloat16
            or not output.is_contiguous()
            or output.device != source.device
        ):
            raise ValueError("HexInt6 routed output must be contiguous BF16 matching source")

        for tensor in (
            experts.w13_packed,
            experts.s13_packed,
            experts.w2_packed,
            experts.s2_packed,
            experts.sign_gu,
            experts.sign_dn,
        ):
            record_numeric_tensor(tensor)

        self.experts = experts
        self.num_experts = experts.num_experts
        self.router = router
        self.source = source
        self.ids = ids
        self.weights = weights
        self.output = output
        self.output_source = output
        self.output_layout = None
        self.preparation_arena = workspace if isinstance(workspace, ScratchArena) else None
        self.workspace = workspace
        self.workspace_nbytes: Optional[int] = None
        self.binding: Optional[_HexInt6Binding] = _HexInt6Binding()

        self.plan = plan_hx6_moe(
            tokens,
            experts.num_experts,
            experts.hidden_size,
            experts.intermediate_size,
            ids.shape[1],
            source.device,
        )
        plan = self.plan

        def prepare_call(_state):
            from b12x.quantization.hexint import hx6_moe_out

            storage = planned_scratch(plan.memory_requirements().scratch, workspace)
            zero_ids = torch.zeros_like(ids)
            uniform_weights = torch.full_like(weights, 1.0 / ids.shape[1])
            return PreparedCall(
                run=lambda: hx6_moe_out(
                    source,
                    experts.w13_packed,
                    experts.s13_packed,
                    experts.w2_packed,
                    experts.s2_packed,
                    experts.sign_gu,
                    experts.sign_dn,
                    zero_ids,
                    uniform_weights,
                    output,
                    storage,
                    num_valid_tokens=None,
                ),
                owners=prime_owners(workspace, storage, experts, source, output, zero_ids, uniform_weights),
            )

        declare(session, (plan.request(name=name, prepare_call=prepare_call),))
        register_finalizer(session, self._finalize_bound, workspace=workspace)

    def _finalize_bound(self) -> None:
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        if self.output is not None:
            self.workspace = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session):
        """Allocate routed outputs and workspace inside the traced forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = self.output_source = self.source = self.ids = self.weights = None
            self.workspace = None
            self.workspace_nbytes = None
            if self.router is not None:
                self.router.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self) -> None:
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        self.workspace = None
        self.binding = None
        self.preparation_arena = None

    def route(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        return self.router(logits, image_mask=image_mask, num_valid_tokens=num_valid_tokens)

    def __call__(
        self,
        source: Optional[torch.Tensor] = None,
        route_ids: Optional[torch.Tensor] = None,
        route_weights: Optional[torch.Tensor] = None,
        *,
        num_valid_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        e = self.experts
        if self.output is None:
            if source is None or route_ids is None or route_weights is None:
                raise ValueError("functional HexInt6 experts require source, route_ids, and route_weights")
            if self.workspace_nbytes is None:
                raise RuntimeError("functional HexInt6 experts require preparation before execution")
            if not source.is_contiguous():
                source = source.contiguous()
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            _hx6_moe_out(
                source,
                e.w13_packed,
                e.s13_packed,
                e.w2_packed,
                e.s2_packed,
                e.sign_gu,
                e.sign_dn,
                route_ids,
                route_weights,
                output,
                workspace,
                num_valid_tokens,
            )
            return output
        src = self.source if source is None else source
        if not src.is_contiguous():
            src = src.contiguous()
        ids = self.ids if route_ids is None else route_ids
        wts = self.weights if route_weights is None else route_weights
        workspace = self.workspace
        if workspace is None:
            if self.workspace_nbytes is None:
                raise RuntimeError("HexInt6 experts require preparation before execution")
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=src.device)
        _hx6_moe_out(
            src,
            e.w13_packed,
            e.s13_packed,
            e.w2_packed,
            e.s2_packed,
            e.sign_gu,
            e.sign_dn,
            ids,
            wts,
            self.output,
            workspace,
            num_valid_tokens,
        )
        return self.output



@torch.library.custom_op("flare::hx6_linear_out", mutates_args=("output", "workspace"))
def _hx6_linear_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    from b12x.quantization.hexint import hx6_linear_out

    hx6_linear_out(source, w_packed, s_packed, sign_bits, output, workspace)


@_hx6_linear_out.register_fake
def _fake_hx6_linear_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    pass


@dataclass(frozen=True)
class HexInt6LinearQuery:
    max_tokens: int
    in_features: int
    out_features: int


HX6_LINEAR_CONTRACT = native_contract(
    component_id=HX6_LINEAR_COMPONENT,
    query_type=HexInt6LinearQuery,
    tactics=lambda query: ("sm89_cubin",),
    semantic_version=1,
)


class _HexInt6LinearState:
    implementation = "sm89_hexint6_linear"

    def __init__(self, device: torch.device, query: HexInt6LinearQuery):
        from b12x.quantization.hexint import (
            hx6_linear_workspace_bytes,
            load_sm89_hexint_functions,
            prepare_sm89_hexint_program,
        )

        self.device = device
        self.query = query
        self.program = prepare_sm89_hexint_program(device)
        load_sm89_hexint_functions(device)
        self.workspace_nbytes = int(
            hx6_linear_workspace_bytes(
                query.max_tokens, query.in_features, query.out_features, device=device
            )
        )


def plan_hx6_linear(max_tokens: int, in_features: int, out_features: int, device):
    """Declare one exact-shape SM89 HexInt6 dense linear operator."""
    from b12x.quantization.hexint import hx6_linear_workspace_bytes

    query = HexInt6LinearQuery(int(max_tokens), int(in_features), int(out_features))
    dev = torch.device(device)
    nbytes = int(
        hx6_linear_workspace_bytes(
            query.max_tokens, query.in_features, query.out_features, device=dev
        )
    )
    return native_plan(
        contract=HX6_LINEAR_CONTRACT,
        query=query,
        device=dev,
        scratch_bytes=lambda _tactic: nbytes,
        materialize=lambda _tactic: _HexInt6LinearState(dev, query),
    )


def _validate_hx6_weight(weight: HexInt6Weight, device: torch.device) -> tuple[int, int]:
    if not isinstance(weight, HexInt6Weight):
        raise TypeError("HexInt6Projection requires a HexInt6Weight")
    k, n = int(weight.in_features), int(weight.out_features)
    if k <= 0 or n <= 0 or k % 128 or n % 16:
        raise ValueError(f"HexInt6Weight requires 128-aligned in_features and 16-aligned out_features; got ({k}, {n})")
    if (
        weight.w_packed.dtype != torch.uint32
        or tuple(weight.w_packed.shape) != (n // 16, k // 128, 4, 3, 32)
        or not weight.w_packed.is_contiguous()
    ):
        raise ValueError("HexInt6Weight.w_packed must be contiguous uint32 [N//16, K//128, 4, 3, 32]")
    if (
        weight.s_packed.dtype != torch.float16
        or tuple(weight.s_packed.shape) != (n // 16, k // 128, 16)
        or not weight.s_packed.is_contiguous()
    ):
        raise ValueError("HexInt6Weight.s_packed must be contiguous float16 [N//16, K//128, 16]")
    if (
        weight.sign_bits.dtype != torch.uint32
        or tuple(weight.sign_bits.shape) != (k // 32,)
        or not weight.sign_bits.is_contiguous()
    ):
        raise ValueError("HexInt6Weight.sign_bits must be contiguous uint32 [K//32]")
    if any(t.device != device for t in (weight.w_packed, weight.s_packed, weight.sign_bits)):
        raise ValueError("HexInt6Weight tensors must match the projection device")
    return k, n


class HexInt6Projection:
    """Prepared SM89 HexInt6 dense linear projection with bound or forward-local storage."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: HexInt6Weight,
        output: Optional[torch.Tensor] = None,
        *,
        session,
        name: str,
        workspace: Optional[ScratchArena | torch.Tensor] = None,
    ) -> None:
        k, n = _validate_hx6_weight(weight, source.device)
        if source.ndim != 2 or source.shape[1] != k or source.dtype != torch.bfloat16:
            raise ValueError("HexInt6 projection requires BF16 [M, K] activations")
        if output is not None and (
            output.shape != (source.shape[0], n)
            or output.dtype != torch.bfloat16
            or output.device != source.device
        ):
            raise ValueError("HexInt6 output must be BF16 [M, N] on the source device")
        self.weight = weight
        self.in_features = k
        self.out_features = n
        self.bias = None
        self.output = output
        self.output_layout = None
        self.workspace = workspace
        self.preparation_arena = workspace if isinstance(workspace, ScratchArena) else None
        self.workspace_nbytes: Optional[int] = None
        self._functional_requested = False
        self._release_weight = False
        for tensor in (weight.w_packed, weight.s_packed, weight.sign_bits):
            record_numeric_tensor(tensor)

        self.plan = plan_hx6_linear(source.shape[0], k, n, source.device)
        plan = self.plan

        def prepare_call(_state):
            from b12x.quantization.hexint import hx6_linear_out

            storage = planned_scratch(plan.memory_requirements().scratch, workspace)
            src = source if source.is_contiguous() else source.contiguous()
            target = (
                output
                if output is not None and output.is_contiguous()
                else torch.empty((source.shape[0], n), dtype=torch.bfloat16, device=source.device)
            )
            return PreparedCall(
                run=lambda: hx6_linear_out(
                    src, weight.w_packed, weight.s_packed, weight.sign_bits, target, storage
                ),
                owners=prime_owners(workspace, storage, weight, src, target),
            )

        declare(session, (plan.request(name=name, prepare_call=prepare_call),))
        register_finalizer(session, self._finalize_bound, workspace=workspace)

    def _finalize_bound(self) -> None:
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        if self.output is not None:
            self.workspace = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session, release_weight: bool = False):
        self._release_weight = self._release_weight or bool(release_weight)
        if self._functional_requested:
            return self
        self._functional_requested = True
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        self.workspace = None
        self.workspace_nbytes = None
        register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self) -> None:
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        self.workspace = None
        self.preparation_arena = None
        if self._release_weight:
            self.weight = None

    def __call__(
        self,
        source: torch.Tensor,
        output: Optional[torch.Tensor] = None,
        *,
        weight: Optional[HexInt6Weight] = None,
    ) -> torch.Tensor:
        rhs = self.weight if weight is None else weight
        if rhs is None:
            raise RuntimeError("HexInt6 projection requires weights")
        if source.ndim != 2 or source.shape[1] != rhs.in_features or source.dtype != torch.bfloat16:
            raise ValueError("HexInt6 projection input must be BF16 [M, in_features]")
        if not source.is_contiguous():
            source = source.contiguous()
        if self.output is None:
            if self.workspace_nbytes is None:
                raise RuntimeError("functional HexInt6 projection requires preparation before execution")
            if output is not None:
                if self.output_layout is not None:
                    shape, stride, dtype = self.output_layout
                    if (
                        tuple(output.shape) != shape
                        or output.stride() != stride
                        or output.dtype != dtype
                        or output.device != source.device
                    ):
                        raise ValueError("projection output must preserve the prepared shape, strides, dtype, and device")
                target = output
            elif self.output_layout is not None:
                shape, stride, dtype = self.output_layout
                target = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            else:
                target = torch.empty((source.shape[0], rhs.out_features), dtype=torch.bfloat16, device=source.device)
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        else:
            if output is not None and output is not self.output:
                raise ValueError("bound HexInt6 projection output cannot be overridden")
            target = self.output
            workspace = self.workspace
            if workspace is None:
                if self.workspace_nbytes is None:
                    raise RuntimeError("HexInt6 projection requires preparation before execution")
                workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        if target.is_contiguous():
            _hx6_linear_out(source, rhs.w_packed, rhs.s_packed, rhs.sign_bits, target, workspace)
            return target
        staged = torch.empty(target.shape, dtype=target.dtype, device=source.device)
        _hx6_linear_out(source, rhs.w_packed, rhs.s_packed, rhs.sign_bits, staged, workspace)
        target.copy_(staged)
        return target


__all__ = [
    "HX6_LINEAR_COMPONENT",
    "HX6_LINEAR_CONTRACT",
    "HX6_MOE_COMPONENT",
    "HX6_MOE_CONTRACT",
    "HX8_LINEAR_COMPONENT",
    "HX8_LINEAR_CONTRACT",
    "HexInt6Experts",
    "HexInt6LinearQuery",
    "HexInt6Projection",
    "HexInt6Weight",
    "HexInt6MoeQuery",
    "HexInt6RoutedExperts",
    "HexInt8LinearQuery",
    "HexInt8PrequantizedActivation",
    "HexInt8Projection",
    "HexInt8Weight",
    "PreparedFusedHx8SwiGLUDown",
    "compile_sm89_hexint",
    "hx8_prefill_bm128_enabled",
    "plan_hx6_linear",
    "plan_hx6_moe",
    "plan_hx8_linear",
    "prequantize_hx8_int8",
    "supports_fused_hx8_swiglu_down",
]
