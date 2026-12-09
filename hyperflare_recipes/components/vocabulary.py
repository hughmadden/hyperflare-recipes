# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-sharded projection, Plain8 (INT8) lm_head / DFlash2 projections,
and fused register-direct SM89 lm_head -> exact top-16 shortlist selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import weakref

import torch
from b12x.preparation import PreparedCall

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_module_buffers, weight_container
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from hyperflare_recipes.components.collectives import PreparedAllGather
from .linear import QuantizedProjection, UnquantizedProjection
from .native_operator import native_contract, native_plan

PLAIN8_LINEAR_COMPONENT = "flare.sm89.plain8_linear"
PLAIN8_LMHEAD_TOPK16_COMPONENT = "flare.sm89.plain8_lmhead_topk16"

# Cache online BF16 -> Plain8 conversions keyed by source tensor identity so
# repeated graph instantiations (prefill, decode, resume, verify) share ONE
# packed weight without duplicating VRAM.
_ONLINE_PLAIN8_CACHE: weakref.WeakKeyDictionary[torch.Tensor, dict[int, "Plain8Weight"]] = weakref.WeakKeyDictionary()


def is_sm89_device(device: torch.device | str | int | None) -> bool:
    """Return True iff ``device`` refers to an attached SM89 (Ada Lovelace) CUDA GPU."""
    if device is None:
        return False
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    return tuple(int(x) for x in torch.cuda.get_device_capability(dev)) == (8, 9)


@weight_container(("w_packed", "s_packed"))
@dataclass(frozen=True)
class Plain8Weight:
    """Prepared unrotated (``rot_in=1``) SM89 Plain8 symmetric INT8 weight.

    Unified MMA-aligned SoA layout with ZERO input Hadamard rotation:
      - ``w_packed``: ``uint32 [N//16, K//128, 4, 4, 32]``
      - ``s_packed``: ``float16 [N//16, scale_num_kb, 16]`` where
        ``scale_num_kb == K//128`` (block-128) or ``1`` (per-row).
    """

    w_packed: torch.Tensor
    s_packed: torch.Tensor
    in_features: int
    out_features: int
    group_size: int = 128

    @property
    def device(self) -> torch.device:
        return self.w_packed.device

    @property
    def scale_num_kb(self) -> int:
        return int(self.s_packed.shape[1])

    @property
    def nbytes(self) -> int:
        return int(self.w_packed.nbytes + self.s_packed.nbytes)


class Plain8LinearModule(torch.nn.Module):
    """Module container allowing in-place replacement of ``tree.lm_head``.

    Stores ``w_packed`` and ``s_packed`` as registered buffers declared via
    ``declare_module_buffers`` so ``rebuild_manifest.declare_weights`` exports
    them under the ``'head'`` component group while releasing the original
    BF16 ``lm_head.weight`` storage.
    """

    def __init__(self, plain8: Plain8Weight) -> None:
        super().__init__()
        self.register_buffer("w_packed", plain8.w_packed, persistent=True)
        self.register_buffer("s_packed", plain8.s_packed, persistent=True)
        self.in_features = int(plain8.in_features)
        self.out_features = int(plain8.out_features)
        self.group_size = int(plain8.group_size)
        self._plain8 = plain8

    @property
    def weight(self) -> Plain8Weight:
        if (
            self._plain8.w_packed is not self.w_packed
            or self._plain8.s_packed is not self.s_packed
        ):
            self._plain8 = Plain8Weight(
                w_packed=self.w_packed,
                s_packed=self.s_packed,
                in_features=self.in_features,
                out_features=self.out_features,
                group_size=self.group_size,
            )
        return self._plain8


declare_module_buffers(
    f"{Plain8LinearModule.__module__}.{Plain8LinearModule.__qualname__}",
    ("w_packed", "s_packed"),
)


@torch.library.custom_op("flare::plain8_linear_out", mutates_args=("output", "workspace"))
def _plain8_linear_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    from b12x.quantization.hexint._sm89_lmhead_dflash import (
        plain8_linear_out,
        plain8_linear_reference,
        unpack_plain8_reference,
    )

    if source.device.type == "cuda":
        plain8_linear_out(source, w_packed, s_packed, output, workspace)
        return
    w_i8, scale_f16 = unpack_plain8_reference(w_packed, s_packed)
    output.copy_(plain8_linear_reference(source, w_i8, scale_f16, out_dtype=output.dtype))


@_plain8_linear_out.register_fake
def _fake_plain8_linear_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    pass


@torch.library.custom_op(
    "flare::plain8_lmhead_topk16_out",
    mutates_args=("out_vals", "out_ids", "workspace"),
)
def _plain8_lmhead_topk16_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    vocab_offset: Optional[torch.Tensor],
    out_vals: torch.Tensor,
    out_ids: torch.Tensor,
    workspace: torch.Tensor,
    vocab_size: int,
    multiplier: float = 1.0,
    softcap: float = 0.0,
) -> None:
    from b12x.quantization.hexint._sm89_lmhead_dflash import (
        hx_plain8_lmhead_topk16_sm89,
        plain8_lmhead_topk16_reference,
        unpack_plain8_reference,
    )

    cap = None if softcap <= 0.0 else float(softcap)
    if source.device.type == "cuda":
        hx_plain8_lmhead_topk16_sm89(
            source,
            w_packed,
            s_packed,
            vocab_offset,
            out_vals,
            out_ids,
            workspace,
            vocab_size=int(vocab_size),
            multiplier=float(multiplier),
            softcap=cap,
        )
        return
    w_i8, scale_f16 = unpack_plain8_reference(w_packed, s_packed)
    offset_i = 0 if vocab_offset is None else int(vocab_offset.reshape(-1)[0].item())
    vals, ids = plain8_lmhead_topk16_reference(
        source,
        w_i8,
        scale_f16,
        vocab_offset=offset_i,
        vocab_size=int(vocab_size),
        multiplier=float(multiplier),
        softcap=cap,
    )
    out_vals.copy_(vals)
    out_ids.copy_(ids)


@_plain8_lmhead_topk16_out.register_fake
def _fake_plain8_lmhead_topk16_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    vocab_offset: Optional[torch.Tensor],
    out_vals: torch.Tensor,
    out_ids: torch.Tensor,
    workspace: torch.Tensor,
    vocab_size: int,
    multiplier: float = 1.0,
    softcap: float = 0.0,
) -> None:
    pass


@dataclass(frozen=True)
class Plain8LinearQuery:
    max_tokens: int
    in_features: int
    out_features: int


@dataclass(frozen=True)
class Plain8LmheadTopK16Query:
    max_tokens: int
    in_features: int
    out_features: int


PLAIN8_LINEAR_CONTRACT = native_contract(
    component_id=PLAIN8_LINEAR_COMPONENT,
    query_type=Plain8LinearQuery,
    tactics=lambda query: ("sm89_cubin",),
    semantic_version=1,
)

PLAIN8_LMHEAD_TOPK16_CONTRACT = native_contract(
    component_id=PLAIN8_LMHEAD_TOPK16_COMPONENT,
    query_type=Plain8LmheadTopK16Query,
    tactics=lambda query: ("sm89_cubin",),
    semantic_version=1,
)


class _Plain8LinearState:
    implementation = "sm89_plain8"

    def __init__(self, device: torch.device, query: Plain8LinearQuery):
        from b12x.quantization.hexint._sm89_lmhead_dflash import (
            load_sm89_lmhead_dflash_functions,
            plain8_linear_workspace_bytes,
            prepare_sm89_lmhead_dflash_program,
        )

        self.device = device
        self.query = query
        self.program = prepare_sm89_lmhead_dflash_program(device)
        if device.type == "cuda":
            # Pre-load SM89 cubin outside CUDA graph capture without storing CUfunction on self.
            load_sm89_lmhead_dflash_functions(device)
        self.workspace_nbytes = int(
            plain8_linear_workspace_bytes(query.max_tokens, query.in_features, query.out_features)
        )


class _Plain8LmheadTopK16State:
    implementation = "sm89_plain8_topk16"

    def __init__(self, device: torch.device, query: Plain8LmheadTopK16Query):
        from b12x.quantization.hexint._sm89_lmhead_dflash import (
            hx_plain8_lmhead_topk16_workspace_bytes,
            load_sm89_lmhead_dflash_functions,
            prepare_sm89_lmhead_dflash_program,
        )

        self.device = device
        self.query = query
        self.program = prepare_sm89_lmhead_dflash_program(device)
        if device.type == "cuda":
            load_sm89_lmhead_dflash_functions(device)
        self.workspace_nbytes = int(
            hx_plain8_lmhead_topk16_workspace_bytes(
                query.max_tokens, query.in_features, query.out_features
            )
        )


def plan_plain8_linear(max_tokens: int, in_features: int, out_features: int, device):
    """Declare one exact-shape SM89 unrotated Plain8 linear operator."""
    from b12x.quantization.hexint._sm89_lmhead_dflash import plain8_linear_workspace_bytes

    query = Plain8LinearQuery(int(max_tokens), int(in_features), int(out_features))
    nbytes = int(plain8_linear_workspace_bytes(query.max_tokens, query.in_features, query.out_features))
    dev = torch.device(device)
    return native_plan(
        contract=PLAIN8_LINEAR_CONTRACT,
        query=query,
        device=dev,
        scratch_bytes=lambda _tactic: nbytes,
        materialize=lambda _tactic: _Plain8LinearState(dev, query),
    )


def plan_plain8_lmhead_topk16(max_tokens: int, in_features: int, out_features: int, device):
    """Declare one exact-shape SM89 fused Plain8 lm_head -> exact top-16 operator."""
    from b12x.quantization.hexint._sm89_lmhead_dflash import hx_plain8_lmhead_topk16_workspace_bytes

    query = Plain8LmheadTopK16Query(int(max_tokens), int(in_features), int(out_features))
    nbytes = int(
        hx_plain8_lmhead_topk16_workspace_bytes(
            query.max_tokens, query.in_features, query.out_features
        )
    )
    dev = torch.device(device)
    return native_plan(
        contract=PLAIN8_LMHEAD_TOPK16_CONTRACT,
        query=query,
        device=dev,
        scratch_bytes=lambda _tactic: nbytes,
        materialize=lambda _tactic: _Plain8LmheadTopK16State(dev, query),
    )


def _validate_plain8_weight(weight: Plain8Weight, device: torch.device) -> tuple[int, int]:
    if not isinstance(weight, Plain8Weight):
        raise TypeError("Plain8Projection requires a Plain8Weight")
    k, n = int(weight.in_features), int(weight.out_features)
    if k <= 0 or n <= 0 or k % 128 or n % 16:
        raise ValueError(
            f"Plain8Weight requires 128-aligned in_features and 16-aligned out_features; got ({k}, {n})"
        )
    if (
        weight.w_packed.dtype != torch.uint32
        or tuple(weight.w_packed.shape) != (n // 16, k // 128, 4, 4, 32)
        or not weight.w_packed.is_contiguous()
    ):
        raise ValueError("Plain8Weight.w_packed must be contiguous uint32 [N//16, K//128, 4, 4, 32]")
    expected_sk = (1, k // 128)
    if (
        weight.s_packed.dtype != torch.float16
        or weight.s_packed.ndim != 3
        or weight.s_packed.shape[0] != n // 16
        or weight.s_packed.shape[1] not in expected_sk
        or weight.s_packed.shape[2] != 16
        or not weight.s_packed.is_contiguous()
    ):
        raise ValueError(
            f"Plain8Weight.s_packed must be contiguous float16 [{n // 16}, 1|{k // 128}, 16]"
        )
    if weight.w_packed.device != device or weight.s_packed.device != device:
        raise ValueError("Plain8Weight tensors must match the projection device")
    return k, n


class Plain8Projection:
    """Prepared SM89 unrotated Plain8 projection with bound or forward-local storage."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: Plain8Weight,
        output: Optional[torch.Tensor] = None,
        *,
        session,
        name: str,
        workspace: Optional[ScratchArena | torch.Tensor] = None,
    ) -> None:
        from b12x.quantization.hexint._sm89_lmhead_dflash import plain8_linear_workspace_bytes

        k, n = _validate_plain8_weight(weight, source.device)
        if source.ndim != 2 or source.shape[1] != k or source.dtype != torch.bfloat16:
            raise ValueError("Plain8 projection requires BF16 [M, K] activations")
        if output is not None and (
            output.shape != (source.shape[0], n)
            or output.dtype != torch.bfloat16
            or output.device != source.device
        ):
            raise ValueError("Plain8 output must be BF16 [M, N] on the source device")
        self.weight = weight
        self.in_features = k
        self.out_features = n
        self.bias = None
        self.output = output
        self.output_layout = None
        self.workspace = workspace
        self.preparation_arena = workspace if isinstance(workspace, ScratchArena) else None
        self.workspace_nbytes: Optional[int] = int(plain8_linear_workspace_bytes(source.shape[0], k, n))
        self._functional_requested = False
        self._release_weight = False
        for tensor in (weight.w_packed, weight.s_packed):
            record_numeric_tensor(tensor)

        if session is None or source.device.type != "cuda":
            self.plan = None
            return

        self.plan = plan_plain8_linear(source.shape[0], k, n, source.device)
        plan = self.plan

        def prepare_call(_state):
            from b12x.quantization.hexint._sm89_lmhead_dflash import plain8_linear_out

            storage = planned_scratch(plan.memory_requirements().scratch, workspace)
            src = source if source.is_contiguous() else source.contiguous()
            target = (
                output
                if output is not None and output.is_contiguous()
                else torch.empty((source.shape[0], n), dtype=torch.bfloat16, device=source.device)
            )
            return PreparedCall(
                run=lambda: plain8_linear_out(src, weight.w_packed, weight.s_packed, target, storage),
                owners=prime_owners(workspace, storage, weight, src, target),
            )

        declare(session, (plan.request(name=name, prepare_call=prepare_call),))
        register_finalizer(session, self._finalize_bound, workspace=workspace)

    def _finalize_bound(self) -> None:
        if self.plan is not None:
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
        if self.plan is not None and session is not None:
            self.workspace_nbytes = None
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self) -> None:
        if self.plan is not None:
            self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        self.workspace = None
        self.preparation_arena = None
        if getattr(self, "_release_weight", False):
            self.weight = None

    def __call__(
        self,
        source: torch.Tensor,
        output: Optional[torch.Tensor] = None,
        *,
        weight: Optional[Plain8Weight] = None,
    ) -> torch.Tensor:
        rhs = self.weight if weight is None else weight
        if rhs is None:
            raise RuntimeError("Plain8 projection requires weights")
        if source.ndim != 2 or source.shape[1] != rhs.in_features or source.dtype != torch.bfloat16:
            raise ValueError("Plain8 projection input must be BF16 [M, in_features]")
        if not source.is_contiguous():
            source = source.contiguous()
        if self.output is None:
            if self.workspace_nbytes is None:
                raise RuntimeError("functional Plain8 projection requires preparation before execution")
            if output is not None:
                if self.output_layout is not None:
                    shape, stride, dtype = self.output_layout
                    if (
                        tuple(output.shape) != shape
                        or output.stride() != stride
                        or output.dtype != dtype
                        or output.device != source.device
                    ):
                        raise ValueError(
                            "projection output must preserve the prepared shape, strides, dtype, and device"
                        )
                target = output
            elif self.output_layout is not None:
                shape, stride, dtype = self.output_layout
                target = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            else:
                target = torch.empty((source.shape[0], rhs.out_features), dtype=torch.bfloat16, device=source.device)
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        else:
            if output is not None and output is not self.output:
                raise ValueError("bound Plain8 projection output cannot be overridden")
            target = self.output
            workspace = self.workspace
            if workspace is None:
                if self.workspace_nbytes is None:
                    raise RuntimeError("Plain8 projection requires preparation before execution")
                workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        if target.is_contiguous():
            _plain8_linear_out(source, rhs.w_packed, rhs.s_packed, target, workspace)
            return target
        staged = torch.empty(target.shape, dtype=target.dtype, device=source.device)
        _plain8_linear_out(source, rhs.w_packed, rhs.s_packed, staged, workspace)
        target.copy_(staged)
        return target


class Plain8VocabularyShortlist:
    """Fused register-direct SM89 ``plain8 lm_head -> exact top-16`` shortlist operator.

    Eliminates allocating and writing the full ``[tokens, N_shard]`` BF16 logit
    tensor to HBM, returning exact rank-local ``(vals_f32 [M, 16], ids_i32 [M, 16])``
    ready for ``shortlist_gather_collective``.
    """

    top_k: int = 16

    def __init__(
        self,
        source: torch.Tensor,
        weight: Plain8Weight,
        vocab_offset: Optional[torch.Tensor],
        *,
        vocab_size: int,
        multiplier: float = 1.0,
        softcap: Optional[float] = None,
        session,
        name: str,
        workspace: Optional[ScratchArena | torch.Tensor] = None,
    ) -> None:
        from b12x.quantization.hexint._sm89_lmhead_dflash import hx_plain8_lmhead_topk16_workspace_bytes

        k, n = _validate_plain8_weight(weight, source.device)
        if source.ndim != 2 or source.shape[1] != k or source.dtype != torch.bfloat16:
            raise ValueError("Plain8VocabularyShortlist requires BF16 [M, K] hidden states")
        if softcap is not None and float(softcap) <= 0.0:
            raise ValueError(f"softcap must be positive or None, got {softcap!r}")
        if vocab_offset is not None and (
            vocab_offset.dtype != torch.int32
            or vocab_offset.numel() != 1
            or vocab_offset.device != source.device
        ):
            raise ValueError("vocab_offset must be a 1-element int32 tensor on source.device")

        self.weight = weight
        self.vocab_offset = vocab_offset
        self.vocab_size = int(vocab_size)
        self.multiplier = float(multiplier)
        self.softcap = 0.0 if softcap is None else float(softcap)
        self.in_features = k
        self.out_features = n
        self.preparation_arena = workspace if isinstance(workspace, ScratchArena) else None
        self.workspace = workspace
        self.workspace_nbytes: Optional[int] = int(
            hx_plain8_lmhead_topk16_workspace_bytes(source.shape[0], k, n)
        )
        self._functional_requested = False
        for tensor in (weight.w_packed, weight.s_packed):
            record_numeric_tensor(tensor)

        if session is None or source.device.type != "cuda":
            self.plan = None
            return

        self.plan = plan_plain8_lmhead_topk16(source.shape[0], k, n, source.device)
        plan = self.plan
        cap_opt = None if self.softcap <= 0.0 else self.softcap

        def prepare_call(_state):
            from b12x.quantization.hexint._sm89_lmhead_dflash import hx_plain8_lmhead_topk16_sm89

            storage = planned_scratch(plan.memory_requirements().scratch, workspace)
            src = source if source.is_contiguous() else source.contiguous()
            vals = torch.empty((source.shape[0], 16), dtype=torch.float32, device=source.device)
            ids = torch.empty((source.shape[0], 16), dtype=torch.int32, device=source.device)
            return PreparedCall(
                run=lambda: hx_plain8_lmhead_topk16_sm89(
                    src,
                    weight.w_packed,
                    weight.s_packed,
                    vocab_offset,
                    vals,
                    ids,
                    storage,
                    vocab_size=self.vocab_size,
                    multiplier=self.multiplier,
                    softcap=cap_opt,
                ),
                owners=prime_owners(workspace, storage, weight, src, vals, ids),
            )

        declare(session, (plan.request(name=name, prepare_call=prepare_call),))
        register_finalizer(session, self._finalize_bound, workspace=workspace)

    def _finalize_bound(self) -> None:
        if self.plan is not None:
            self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
            self.workspace = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session):
        """Allocate shortlist outputs and workspace inside the traced forward."""
        if self._functional_requested:
            return self
        self._functional_requested = True
        self.workspace = None
        if self.plan is not None and session is not None:
            self.workspace_nbytes = None
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self) -> None:
        if self.plan is not None:
            self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        self.workspace = None
        self.preparation_arena = None

    def __call__(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if source.ndim != 2 or source.shape[1] != self.in_features or source.dtype != torch.bfloat16:
            raise ValueError("Plain8VocabularyShortlist input must be BF16 [M, in_features]")
        if not source.is_contiguous():
            source = source.contiguous()
        if self.workspace_nbytes is None:
            raise RuntimeError("Plain8VocabularyShortlist requires preparation before execution")
        m = source.shape[0]
        out_vals = torch.empty((m, 16), dtype=torch.float32, device=source.device)
        out_ids = torch.empty((m, 16), dtype=torch.int32, device=source.device)
        workspace = (
            torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            if self._functional_requested or self.workspace is None
            else self.workspace
        )
        _plain8_lmhead_topk16_out(
            source,
            self.weight.w_packed,
            self.weight.s_packed,
            self.vocab_offset,
            out_vals,
            out_ids,
            workspace,
            self.vocab_size,
            self.multiplier,
            self.softcap,
        )
        return out_vals, out_ids


@torch.no_grad()
def quantize_bf16_linear_as_plain8(
    weight: torch.Tensor,
    *,
    group_size: int | str = 128,
    rows_per_chunk: int = 4096,
    allocate=persistent_empty,
) -> Plain8Weight:
    """Online conversion of a contiguous BF16 ``[N, K]`` matrix to unrotated SM89 ``Plain8Weight``."""
    from b12x.quantization.hexint._sm89_lmhead_dflash import (
        normalize_plain8_group_size,
        quantize_bf16_to_plain8_weight,
    )

    gs = normalize_plain8_group_size(group_size)
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        raise ValueError(
            f"Plain8 conversion requires a 2D BF16 weight matrix, got {weight.dtype} {tuple(weight.shape)}"
        )
    if not weight.is_contiguous():
        weight = weight.contiguous()
    rows, columns = map(int, weight.shape)
    alloc_fn = None if weight.device.type != "cuda" else allocate
    w_packed, s_packed = quantize_bf16_to_plain8_weight(
        weight, group_size=gs, rows_per_chunk=rows_per_chunk, allocate=alloc_fn
    )
    for tensor in (w_packed, s_packed):
        record_numeric_tensor(tensor)
    return Plain8Weight(
        w_packed=w_packed,
        s_packed=s_packed,
        in_features=columns,
        out_features=rows,
        group_size=gs,
    )


@torch.no_grad()
def plain8_draft_head(
    weight: torch.Tensor | Plain8Weight,
    *,
    group_size: int | str = 128,
    rows_per_chunk: int = 4096,
) -> Plain8Weight:
    """Quantize a BF16 ``[vocab_shard, hidden]`` head to unrotated Plain8 (INT8).

    Supports both TP2 (``N_shard=124,160``) and TP4 (``N_shard=62,080``) as well
    as TP1 (``N=248,320``). When ``weight`` is already a ``Plain8Weight``, returns
    it directly with zero extra allocation.
    """
    if isinstance(weight, Plain8Weight):
        return weight
    return quantize_bf16_linear_as_plain8(
        weight, group_size=group_size, rows_per_chunk=rows_per_chunk, allocate=persistent_empty
    )


plain8_lm_head = plain8_draft_head


def _cached_online_plain8(weight: torch.Tensor, *, group_size: int | str = 128) -> Plain8Weight:
    from b12x.quantization.hexint._sm89_lmhead_dflash import normalize_plain8_group_size

    gs = normalize_plain8_group_size(group_size)
    per_gs = _ONLINE_PLAIN8_CACHE.get(weight)
    if per_gs is not None and gs in per_gs:
        return per_gs[gs]
    packed = plain8_draft_head(weight, group_size=gs)
    if per_gs is None:
        per_gs = {}
        _ONLINE_PLAIN8_CACHE[weight] = per_gs
    per_gs[gs] = packed
    return packed


@torch.no_grad()
def replace_lm_head_with_plain8(
    tree,
    *,
    group_size: int | str = 128,
    rows_per_chunk: int = 4096,
) -> Plain8Weight:
    """Convert ``tree.lm_head.weight`` from BF16 to ``Plain8Weight`` in-place.

    Replaces ``tree.lm_head`` with ``Plain8LinearModule`` so the original BF16
    ``lm_head.weight`` storage (508.5 MB/rank on TP2, 254.3 MB/rank on TP4) is
    immediately released before KV cache allocation, while both target
    ``PreparedVocabularyProjection`` and DFlash2 ``Plain8VocabularyShortlist``
    share the single quantized head.
    """
    current = getattr(tree.lm_head, "weight", None)
    if isinstance(current, Plain8Weight):
        return current
    if not isinstance(current, torch.Tensor) or current.dtype != torch.bfloat16:
        raise ValueError("replace_lm_head_with_plain8 requires a BF16 tree.lm_head.weight tensor")
    plain8 = plain8_draft_head(current, group_size=group_size, rows_per_chunk=rows_per_chunk)
    holder = Plain8LinearModule(plain8)
    tree.lm_head = holder
    del current
    if plain8.device.type == "cuda":
        torch.cuda.empty_cache()
    return plain8


class WidenedQuantizedProjection:
    """A b12x projection of BF16 rows by a packed weight, delivered as FP32 rows.

    b12x's packed-weight kernels accumulate in FP32 and store BF16. This projection
    widens that BF16 result, so a consumer of FP32 logits binds a quantized vocabulary
    shard with the output layout it gives an unquantized one. `rounded` is the BF16
    declaration storage of the kernel's output, `[rows, weight.out_features]`.
    """

    def __init__(self, source, weight, output, *, session, name, activation_mode="a16", workspace=None,
                 rounded=None):
        if output.dtype != torch.float32 or output.shape != (source.shape[0], weight.out_features):
            raise ValueError("widened projection requires an FP32 [rows, out_features] output")
        if rounded is None:
            rounded = torch.empty(output.shape, dtype=torch.bfloat16, device=output.device)
        elif rounded.shape != output.shape or rounded.dtype != torch.bfloat16 or rounded.device != output.device:
            raise ValueError("widened projection requires BF16 kernel output storage of the FP32 output's shape")
        self.output = output
        self.projection = QuantizedProjection(source, weight, rounded, session=session, name=name,
                                              activation_mode=activation_mode, workspace=workspace)

    def functional(self, *, session):
        """Allocate the kernel's BF16 output and the FP32 result inside each forward."""
        self.projection.functional(session=session)
        self.output = None
        return self

    def __call__(self, source):
        projected = self.projection(source)
        return projected.float() if self.output is None else self.output.copy_(projected)


class PreparedVocabularyProjection:
    """Project replicated hidden rows with a contiguous vocabulary weight shard.

    Local and full-vocabulary outputs are caller-owned. Every rank participates
    in the gather; the recipe chooses which rank samples from the full logits.
    A quantized shard, such as an NVFP4 draft head, runs as a b12x A16 projection.
    A shorter gathered output takes the leading rows of the complete local projection.
    Unquantized shards honor the output buffer's arithmetic contract; BF16
    checkpoint weights can accumulate and produce logits in FP32.
    Optional row indices expand gathered physical rows into caller-owned sample
    slots after communication, avoiding repeated projection and transfer. With
    ``gather=False``, consumers receive the local projection directly and own
    any distributed normalization or sampling. Indexed local projections require
    a disjoint caller-owned local output with one row per logical sample.
    """

    def __init__(self, source, weight, local_output, output, *, runtime, session,
                 coordinator, name, activation_mode="a16", buffers=None, row_indices=None,
                 workspace=None, gather=True, online_plain8=False, plain8_group_size=128):
        rows = source.shape[0]
        if row_indices is None and (not 0 < output.shape[0] <= rows or not gather and output.shape[0] != rows):
            raise ValueError("vocabulary output must cover the projected rows or a gathered prefix")
        if row_indices is not None and (row_indices.dtype != torch.int64
                or row_indices.device != source.device or row_indices.shape != (output.shape[0],)
                or output.shape[0] < rows):
            raise ValueError("vocabulary row indices require one device int64 index per expanded output row")
        from .tensor_fp8 import TensorFP8Projection, TensorFP8Weight

        if online_plain8 and isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16:
            weight = _cached_online_plain8(weight, group_size=plain8_group_size)

        self.row_indices = row_indices
        if isinstance(weight, Plain8Weight):
            self.projection = Plain8Projection(source, weight, local_output,
                session=session, name=f"{name}.projection", workspace=workspace)
        elif isinstance(weight, torch.Tensor):
            self.projection = UnquantizedProjection(source, weight, local_output,
                session=session, name=f"{name}.projection")
        elif isinstance(weight, TensorFP8Weight):
            self.projection = TensorFP8Projection(source, weight, local_output,
                session=session, name=f"{name}.projection")
        else:
            projection = WidenedQuantizedProjection if local_output.dtype == torch.float32 else QuantizedProjection
            self.projection = projection(source, weight, local_output,
                session=session, name=f"{name}.projection", activation_mode=activation_mode, workspace=workspace)
        self.local_only = not gather
        if self.local_only:
            self.output = local_output if row_indices is None else output
            if row_indices is not None:
                if (output.shape != (row_indices.numel(), local_output.shape[1])
                        or output.dtype != local_output.dtype or output.device != local_output.device
                        or not output.is_contiguous() or not local_output.is_contiguous()):
                    raise ValueError("local vocabulary row expansion requires contiguous matching local-column outputs")
                if (output.data_ptr() < local_output.data_ptr() + local_output.nbytes
                        and local_output.data_ptr() < output.data_ptr() + output.nbytes):
                    raise ValueError("local vocabulary row expansion requires disjoint physical and logical storage")
            return
        world = 1 if runtime is None else runtime.world_size
        columns = local_output.shape[1] * world
        if columns < output.shape[1]:
            raise ValueError("vocabulary shards must cover every output token")
        self.gather_rows = min(rows, output.shape[0])
        self.gathered = output[:self.gather_rows] if columns == output.shape[1] else (
            torch.empty((self.gather_rows, columns), dtype=output.dtype, device=output.device) if buffers is None
            else buffers.zeros((self.gather_rows, columns), output.dtype))
        self.gather = PreparedAllGather(local_output[:self.gather_rows], self.gathered, runtime=runtime,
            session=session, coordinator=coordinator, name=f"{name}.gather")
        self.output = output
        self.padded = columns != output.shape[1]

    def functional(self, *, session, dynamic_indices=False):
        """Return local or gathered logits without retaining projection destinations."""
        if dynamic_indices:
            self.row_indices = None
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.projection.functional(session=session)
            self.output = None
            if not self.local_only:
                self.gather.functional(session=session)
                self.gathered = None
        return self

    def __call__(self, source, *, row_indices=None):
        row_indices = self.row_indices if row_indices is None else row_indices
        if self.output is None:
            projected = self.projection(source)
            if self.local_only:
                return projected if row_indices is None else projected[row_indices]
            gathered = self.gather(projected[:self.gather_rows])
            if row_indices is None and not self.padded:
                return gathered
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            selected = gathered[:, :shape[1]] if row_indices is None else gathered[row_indices, :shape[1]]
            return output.copy_(selected)
        if self.local_only:
            projected = self.projection(source)
            if row_indices is not None:
                self.output.copy_(projected[row_indices])
            return self.output
        gathered = self.gather(self.projection(source)[:self.gather_rows])
        if row_indices is not None:
            # Indexed reads materialize before the overlapping destination write.
            self.output.copy_(gathered[row_indices, :self.output.shape[1]])
        elif self.padded:
            self.output.copy_(gathered[:, :self.output.shape[1]])
        return self.output


_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _quantize_nvfp4_blocks(rows: int, columns: int, *, device, rows_per_chunk: int, max_abs: torch.Tensor, read_chunk):
    """Pack chunk-dequantized FP32 [chunk, columns] rows into an uncalibrated NVFP4LinearWeight."""
    from b12x.gemm.blockscaled import pack_weight
    from b12x.quantization import swizzle_block_scale

    global_scale = (6.0 * 448.0) / max_abs.float().clamp_min(1e-8)
    values = persistent_empty((rows, columns // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, columns // 16), dtype=torch.float8_e4m3fn, device=device)
    bounds = torch.tensor(_E2M1_BOUNDS, device=device)
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        block = read_chunk(start, end).view(-1, columns // 16, 16)
        scale = (block.abs().amax(-1) / 6.0 * global_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
        effective = scale.float() / global_scale
        quantized = block / torch.where(effective > 0, effective, torch.ones_like(effective)).unsqueeze(-1)
        codes = (
            torch.bucketize(quantized.abs(), bounds, out_int32=True).to(torch.uint8)
            | ((quantized < 0).to(torch.uint8) << 3)
        )
        codes = codes.view(-1, columns)
        values[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[start:end] = scale.view(-1, columns // 16)
    gain = persistent_empty((1,), dtype=torch.float32, device=device)
    gain.copy_((1.0 / global_scale).reshape(1).float())
    return pack_weight(values, swizzle_block_scale(scales, allocate=persistent_empty), recipe="nvfp4",
                       global_scale=gain, global_scale_kind="multiplier", allocate=persistent_empty)


@torch.no_grad()
def nvfp4_draft_head(weight: torch.Tensor, *, rows_per_chunk: int = 1024):
    """Quantize a BF16 [vocab, hidden] head or vocabulary shard to NVFP4 for draft proposals.

    E4M3 scales cover 16 values and one amax-derived FP32 gain covers the shard. A
    proposal distribution only has to be the q that generated it, so verification
    keeps the BF16 head and stays exact.
    """
    if rows_per_chunk < 1:
        raise ValueError("NVFP4 draft head conversion requires a positive chunk size")
    rows, columns = weight.shape
    # Swizzled scales pad rows to 128; a TP4 vocabulary shard holds 38,720.
    if weight.dtype != torch.bfloat16 or columns % 128 or rows % 64 or not weight.is_contiguous():
        raise ValueError("NVFP4 draft head requires a contiguous BF16 head of 64-aligned rows and 128-aligned columns")
    max_abs = torch.zeros((), dtype=weight.dtype, device=weight.device)
    for start in range(0, rows, rows_per_chunk):
        max_abs = torch.maximum(max_abs, weight[start:start + rows_per_chunk].abs().amax())
    return _quantize_nvfp4_blocks(
        rows, columns, device=weight.device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
        read_chunk=lambda start, end: weight[start:end].float(),
    )


@torch.no_grad()
def nvfp4_draft_projection(weight, *, rows_per_chunk: int = 1024):
    """Quantize a BF16, MXFP8, or block-FP8 draft projection weight to NVFP4 without full BF16 materialization."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from .block_fp8 import BlockFP8Weight

    if rows_per_chunk < 1:
        raise ValueError("NVFP4 draft projection conversion requires a positive chunk size")
    if isinstance(weight, torch.Tensor):
        if (weight.ndim != 2 or weight.dtype != torch.bfloat16
                or weight.shape[1] % 128 or weight.shape[0] % 64 or not weight.is_contiguous()):
            raise ValueError(
                "NVFP4 draft projection requires a contiguous BF16 matrix with 64-aligned rows and 128-aligned columns"
            )
        rows, columns = weight.shape
        max_abs = torch.zeros((), dtype=weight.dtype, device=weight.device)
        for start in range(0, rows, rows_per_chunk):
            max_abs = torch.maximum(max_abs, weight[start:start + rows_per_chunk].abs().amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=weight.device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: weight[start:end].float(),
        )
    if isinstance(weight, MXFP8LinearWeight):
        vals_fp8 = weight.weight.values
        if vals_fp8.ndim != 2:
            raise ValueError("NVFP4 draft projection requires 2D MXFP8 values")
        rows, columns = vals_fp8.shape
        device = vals_fp8.device
        if (vals_fp8.dtype != torch.float8_e4m3fn or columns % 128 or rows % 64
                or not vals_fp8.is_contiguous() or weight.padded_in_features != columns
                or weight.in_features != columns):
            raise ValueError(
                "NVFP4 draft projection requires contiguous MXFP8 storage of 64-aligned rows and 128-aligned columns"
            )
        if weight.weight.scale_rows is None:
            raise ValueError("NVFP4 draft projection requires MXFP8 weights with retained scale_rows")
        scales_e8m0 = weight.weight.scale_rows.view(torch.uint8).reshape(rows, columns // 32)
        max_abs = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            block_max = vals_fp8[start:end].float().view(-1, columns // 32, 32).abs().amax(-1)
            scale = torch.exp2(scales_e8m0[start:end].to(torch.float32) - 127.0)
            max_abs = torch.maximum(max_abs, (block_max * scale).amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: (
                vals_fp8[start:end].float().view(-1, columns // 32, 32)
                * torch.exp2(scales_e8m0[start:end].to(torch.float32) - 127.0).unsqueeze(-1)
            ),
        )
    if isinstance(weight, BlockFP8Weight):
        vals_fp8 = weight.values
        scales_fp32 = weight.scales
        if vals_fp8.ndim != 2:
            raise ValueError("NVFP4 draft projection requires 2D block-FP8 values")
        rows, columns = vals_fp8.shape
        device = vals_fp8.device
        if (vals_fp8.dtype != torch.float8_e4m3fn or scales_fp32.dtype != torch.float32
                or rows % 128 or columns % 128
                or not vals_fp8.is_contiguous() or not scales_fp32.is_contiguous()
                or scales_fp32.device != device
                or scales_fp32.shape != (rows // 128, columns // 128)):
            raise ValueError(
                "NVFP4 draft projection requires contiguous block-FP8 storage with 128-aligned dimensions and FP32 scales"
            )
        max_abs = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            block_max = vals_fp8[start:end].float().view(-1, columns // 128, 128).abs().amax(-1)
            row_blocks = torch.arange(start, end, device=device) // 128
            scale = scales_fp32[row_blocks].abs()
            max_abs = torch.maximum(max_abs, (block_max * scale).amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: (
                vals_fp8[start:end].float().view(-1, columns // 128, 128)
                * scales_fp32[torch.arange(start, end, device=device) // 128].unsqueeze(-1)
            ),
        )
    raise ValueError(
        f"NVFP4 draft projection requires BF16, MXFP8LinearWeight, or BlockFP8Weight; got {type(weight).__name__}"
    )


@torch.no_grad()
def mxfp8_draft_head(weight: torch.Tensor, *, rows_per_chunk: int = 1024):
    """Quantize a BF16 [vocab, hidden] vocabulary or proposal head shard to MXFP8.

    Each 32-value input block uses E4M3 values and a power-of-two scale rounded
    upward from its maximum magnitude. Chunking bounds conversion storage.
    """
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
    from b12x.gemm.blockscaled import pack_weight

    if (weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
            or weight.shape[0] % 64 or weight.shape[1] % 128):
        raise ValueError("MXFP8 draft head requires contiguous BF16 storage with 64-aligned rows and 128-aligned columns")
    if rows_per_chunk < 1:
        raise ValueError("MXFP8 draft head conversion requires a positive chunk size")
    rows, columns = weight.shape
    values = persistent_empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    scales = persistent_empty((rows, columns // 32), dtype=torch.uint8, device=weight.device)
    for start in range(0, rows, rows_per_chunk):
        block = quantize_mxfp8_rows_torch(weight[start:start + rows_per_chunk])
        values[start:start + rows_per_chunk].copy_(block.values)
        scales[start:start + rows_per_chunk].copy_(block.scale_rows.view(torch.uint8).reshape(-1, columns // 32))
    return pack_weight(values, scales, recipe="mxfp8", allocate=persistent_empty)
