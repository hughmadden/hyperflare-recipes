# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-address mutable 4-stream Sinkhorn mHC dynamic steering and directional ablation.

Executes at the post-layer 4-stream residual point (after layer ``L`` post-mix,
before layer ``L+1`` pre-norm or final norm after the last layer) in three
ordered stages:
1. Directional ablation (optional ``positive_only`` with BOS attention-sink
   guard ``CoordRMS > 10.0``, optional ``untrusted_only`` / ``trusted_only``
   span gating, and per-stream ``beta`` + ``stream_mask``).
2. Plain additive steering (with optional ``untrusted_only`` span gating).
3. Live per-stream CoordRMS-matched additive steering with BOS attention-sink
   guard ``CoordRMS > 10.0`` (and optional ``untrusted_only`` span gating).

Supports single-profile (``num_profiles == 1``, Wave 1/2 buffer layout) and
multi-profile (``num_profiles > 1``, leading profile dimension ``P`` plus
1-word global gate ``obs_steer_global_active``). When idle or bypassed
(``steer_profile < 0``), kernels exit immediately without touching the residual
tensor, preserving 0-ULP parity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.overlay_spec import (
    ABLATE_FLAG_POSITIVE_ONLY,
    ABLATE_FLAG_TRUSTED_ONLY,
    ABLATE_FLAG_UNTRUSTED_ONLY,
    ADD_MASK_PLAIN_BIT,
    ADD_MASK_PLAIN_UNTRUSTED_ONLY,
    ADD_MASK_RMS_BIT,
    ADD_MASK_RMS_UNTRUSTED_ONLY,
    BOS_SINK_MEAN_SQ_THRESHOLD,
    BOS_SINK_RMS_THRESHOLD,
    DYNAMIC_STEERING_BUFFER_NAMES,
    DYNAMIC_STEERING_MULTI_PROFILE_BUFFER_NAMES,
    DYNAMIC_STEERING_RMS_EPS,
    DYNAMIC_STEERING_STREAMS,
    MAX_DYNAMIC_ABLATE,
    STEER_GLOBAL_ACTIVE_BUFFER,
    STEER_INPUT_NAMES,
    STEER_PROFILE_DEFAULT,
    STEER_PROFILE_MIN,
    STEER_PROFILE_PARAMETER,
    STEER_PROFILES_BUFFER,
    _DEFAULT_HIDDEN_SIZE,
    _DEFAULT_NUM_LAYERS,
    _check_nonbool_int,
    estimate_dynamic_steering_bytes,
)
from hyperflare_recipes.components.steering import TEXT_FORWARD_GRAPH_KINDS
from hyperflare_recipes.components.untrusted_spans import (
    UntrustedSpansBuffers,
    compute_untrusted_token_mask,
    gather_token_profile_ids,
)


def bind_dynamic_steering_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    profiles: int,
) -> tuple[dict, ...]:
    """Attach submission-row ``steer_profiles`` binding to text-forward graphs."""
    profile_count = _check_nonbool_int(profiles, "profiles")
    if profile_count < 0:
        raise ValueError(f"steering profiles must be non-negative, got {profile_count}")
    if profile_count == 0:
        return ()
    profile_binding = c.binding(
        STEER_PROFILES_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=STEER_PROFILE_PARAMETER,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[STEER_PROFILES_BUFFER] = profile_binding
    return (
        c.core_parameter(
            STEER_PROFILE_PARAMETER,
            STEER_PROFILE_DEFAULT,
            minimum=STEER_PROFILE_MIN,
            maximum=float(profile_count - 1),
        ),
    )


@dataclass(frozen=True)
class DynamicSteeringBuffers:
    """Fixed-address mutable GPU buffers for 4-stream Sinkhorn mHC dynamic steering."""

    num_layers: int
    hidden_size: int
    obs_steer_flags: torch.Tensor
    obs_steer_ablate_dirs: torch.Tensor
    obs_steer_ablate_meta: torch.Tensor
    obs_steer_ablate_betas: torch.Tensor
    obs_steer_add_mask: torch.Tensor
    obs_steer_add_plain: torch.Tensor
    obs_steer_add_rms: torch.Tensor
    num_profiles: int = 1
    obs_steer_global_active: torch.Tensor | None = None
    steer_profiles: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        num_layers: int = _DEFAULT_NUM_LAYERS,
        hidden_size: int = _DEFAULT_HIDDEN_SIZE,
        num_profiles: int = 1,
        request_capacity: int | None = None,
        persistent: bool = False,
    ) -> DynamicSteeringBuffers:
        """Allocate zero-initialized fixed-address dynamic steering buffers."""
        layers = _check_nonbool_int(num_layers, "num_layers")
        hidden = _check_nonbool_int(hidden_size, "hidden_size")
        profiles = _check_nonbool_int(num_profiles, "num_profiles")
        if layers < 1 or hidden < 1 or profiles < 1:
            raise ValueError("num_layers, hidden_size, and num_profiles must be positive integers")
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

        steer_profiles = None
        if request_capacity is not None:
            steer_profiles = zeros((request_capacity,), torch.float32)
            steer_profiles.fill_(STEER_PROFILE_DEFAULT)

        if profiles == 1:
            return cls(
                num_layers=layers,
                hidden_size=hidden,
                num_profiles=1,
                obs_steer_global_active=None,
                obs_steer_flags=zeros((2,), torch.int32),
                obs_steer_ablate_dirs=zeros((MAX_DYNAMIC_ABLATE, hidden), torch.float32),
                obs_steer_ablate_meta=zeros((MAX_DYNAMIC_ABLATE, 4), torch.int32),
                obs_steer_ablate_betas=zeros((MAX_DYNAMIC_ABLATE, DYNAMIC_STEERING_STREAMS), torch.float32),
                obs_steer_add_mask=zeros((layers,), torch.int32),
                obs_steer_add_plain=zeros((layers, DYNAMIC_STEERING_STREAMS, hidden), torch.float32),
                obs_steer_add_rms=zeros((layers, DYNAMIC_STEERING_STREAMS, hidden), torch.float32),
                steer_profiles=steer_profiles,
            )

        return cls(
            num_layers=layers,
            hidden_size=hidden,
            num_profiles=profiles,
            obs_steer_global_active=zeros((1,), torch.int32),
            obs_steer_flags=zeros((profiles, 2), torch.int32),
            obs_steer_ablate_dirs=zeros((profiles, MAX_DYNAMIC_ABLATE, hidden), torch.float32),
            obs_steer_ablate_meta=zeros((profiles, MAX_DYNAMIC_ABLATE, 4), torch.int32),
            obs_steer_ablate_betas=zeros(
                (profiles, MAX_DYNAMIC_ABLATE, DYNAMIC_STEERING_STREAMS), torch.float32
            ),
            obs_steer_add_mask=zeros((profiles, layers), torch.int32),
            obs_steer_add_plain=zeros((profiles, layers, DYNAMIC_STEERING_STREAMS, hidden), torch.float32),
            obs_steer_add_rms=zeros((profiles, layers, DYNAMIC_STEERING_STREAMS, hidden), torch.float32),
            steer_profiles=steer_profiles,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        """Return all named fixed-address device tensors for prepared-model registration."""
        result: dict[str, torch.Tensor] = {}
        if self.obs_steer_global_active is not None:
            result[STEER_GLOBAL_ACTIVE_BUFFER] = self.obs_steer_global_active
        result.update({
            "obs_steer_flags": self.obs_steer_flags,
            "obs_steer_ablate_dirs": self.obs_steer_ablate_dirs,
            "obs_steer_ablate_meta": self.obs_steer_ablate_meta,
            "obs_steer_ablate_betas": self.obs_steer_ablate_betas,
            "obs_steer_add_mask": self.obs_steer_add_mask,
            "obs_steer_add_plain": self.obs_steer_add_plain,
            "obs_steer_add_rms": self.obs_steer_add_rms,
        })
        if self.steer_profiles is not None:
            result[STEER_PROFILES_BUFFER] = self.steer_profiles
        return result

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.buffers().values())

    def clear(self) -> None:
        """Reset all steering and ablation state to inactive (0-ULP)."""
        if self.obs_steer_global_active is not None:
            self.obs_steer_global_active.zero_()
        self.obs_steer_flags.zero_()
        self.obs_steer_ablate_dirs.zero_()
        self.obs_steer_ablate_meta.zero_()
        self.obs_steer_ablate_betas.zero_()
        self.obs_steer_add_mask.zero_()
        self.obs_steer_add_plain.zero_()
        self.obs_steer_add_rms.zero_()


@triton.jit
def _dynamic_steering_4stream_kernel(
    FlagsPtr,
    SuppressPtr,
    AblateDirsPtr,
    AblateMetaPtr,
    AblateBetasPtr,
    AddMaskPtr,
    AddPlainPtr,
    AddRmsPtr,
    ResidualPtr,
    res_row_stride,
    res_stream_stride,
    layer_idx,
    HIDDEN: tl.constexpr,
    MAX_ABLATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SUPPRESS: tl.constexpr = False,
):
    if HAS_SUPPRESS:
        if tl.load(SuppressPtr).to(tl.int32) != 0:
            return
    num_ablate = tl.load(FlagsPtr).to(tl.int32)
    any_add = tl.load(FlagsPtr + 1).to(tl.int32)
    if num_ablate <= 0 and any_add == 0:
        return

    s = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    stream_bit = 1 << s.to(tl.int32)
    add_mask = tl.load(AddMaskPtr + layer_idx).to(tl.int32) if any_add != 0 else 0
    do_plain = ((add_mask & 1) != 0) and ((add_mask & 4) == 0)
    do_rms = ((add_mask & 2) != 0) and ((add_mask & 8) == 0)
    capped_ablate = tl.minimum(tl.maximum(num_ablate, 0), MAX_ABLATE)

    has_ablate_here = False
    for k in range(0, MAX_ABLATE):
        if k < capped_ablate:
            l_start = tl.load(AblateMetaPtr + k * 4).to(tl.int32)
            l_end = tl.load(AblateMetaPtr + k * 4 + 1).to(tl.int32)
            s_mask = tl.load(AblateMetaPtr + k * 4 + 2).to(tl.int32)
            flags = tl.load(AblateMetaPtr + k * 4 + 3).to(tl.int32)
            untrusted_only = (flags & 2) != 0
            beta = tl.load(AblateBetasPtr + k * 4 + s).to(tl.float32)
            if (
                layer_idx >= l_start
                and layer_idx <= l_end
                and (s_mask & stream_bit) != 0
                and beta != 0.0
                and not untrusted_only
            ):
                has_ablate_here = True

    if not has_ablate_here and not do_plain and not do_rms:
        return

    row_base = ResidualPtr + m * res_row_stride + s * res_stream_stride

    # Stage 1: directional ablation (sequential across active entries).
    if has_ablate_here:
        for k in range(0, MAX_ABLATE):
            if k < capped_ablate:
                l_start = tl.load(AblateMetaPtr + k * 4).to(tl.int32)
                l_end = tl.load(AblateMetaPtr + k * 4 + 1).to(tl.int32)
                s_mask = tl.load(AblateMetaPtr + k * 4 + 2).to(tl.int32)
                flags = tl.load(AblateMetaPtr + k * 4 + 3).to(tl.int32)
                pos_only = (flags & 1) != 0
                untrusted_only = (flags & 2) != 0
                beta = tl.load(AblateBetasPtr + k * 4 + s).to(tl.float32)
                if (
                    layer_idx >= l_start
                    and layer_idx <= l_end
                    and (s_mask & stream_bit) != 0
                    and beta != 0.0
                    and not untrusted_only
                ):
                    dir_base = AblateDirsPtr + tl.cast(k, tl.int64) * HIDDEN
                    dot = tl.full((), 0.0, tl.float32)
                    sq = tl.full((), 0.0, tl.float32)
                    for d0 in range(0, HIDDEN, BLOCK_D):
                        cols = d0 + tl.arange(0, BLOCK_D)
                        mask = cols < HIDDEN
                        hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
                        uv = tl.load(dir_base + cols, mask=mask, other=0.0).to(tl.float32)
                        dot += tl.sum(hv * uv, axis=0)
                        if pos_only:
                            sq += tl.sum(hv * hv, axis=0)
                    is_sink = pos_only and (sq > 100.0 * HIDDEN)
                    skip = is_sink or (pos_only and dot <= 0.0) or (dot == 0.0)
                    if not skip:
                        sc = -beta * dot
                        for d0 in range(0, HIDDEN, BLOCK_D):
                            cols = d0 + tl.arange(0, BLOCK_D)
                            mask = cols < HIDDEN
                            hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
                            uv = tl.load(dir_base + cols, mask=mask, other=0.0).to(tl.float32)
                            tl.store(
                                row_base + cols,
                                (hv + sc * uv).to(ResidualPtr.dtype.element_ty),
                                mask=mask,
                            )

    # Stage 2: plain additive steering.
    if do_plain:
        plain_base = AddPlainPtr + (tl.cast(layer_idx, tl.int64) * 4 + s) * HIDDEN
        for d0 in range(0, HIDDEN, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            dv = tl.load(plain_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(row_base + cols, (hv + dv).to(ResidualPtr.dtype.element_ty), mask=mask)

    # Stage 3: live per-stream CoordRMS-matched additive steering with BOS-sink guard.
    if do_rms:
        sq_rms = tl.full((), 0.0, tl.float32)
        for d0 in range(0, HIDDEN, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            sq_rms += tl.sum(hv * hv, axis=0)
        rms = tl.sqrt(sq_rms / HIDDEN + 1e-6)
        if rms <= 10.0:
            rms_base = AddRmsPtr + (tl.cast(layer_idx, tl.int64) * 4 + s) * HIDDEN
            for d0 in range(0, HIDDEN, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
                dv = tl.load(rms_base + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(row_base + cols, (hv + rms * dv).to(ResidualPtr.dtype.element_ty), mask=mask)


@triton.jit
def _dynamic_steering_lab_4stream_kernel(
    GlobalActivePtr,
    FlagsPtr,
    SuppressPtr,
    TokenProfilesPtr,
    UntrustedMaskPtr,
    AblateDirsPtr,
    AblateMetaPtr,
    AblateBetasPtr,
    AddMaskPtr,
    AddPlainPtr,
    AddRmsPtr,
    ResidualPtr,
    flags_prof_stride,
    dirs_prof_stride,
    meta_prof_stride,
    betas_prof_stride,
    add_mask_prof_stride,
    add_plain_prof_stride,
    add_rms_prof_stride,
    res_row_stride,
    res_stream_stride,
    layer_idx,
    NUM_PROFILES: tl.constexpr,
    HIDDEN: tl.constexpr,
    MAX_ABLATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MULTI_PROFILE: tl.constexpr = False,
    HAS_SUPPRESS: tl.constexpr = False,
    HAS_TOKEN_PROFILES: tl.constexpr = False,
    HAS_UNTRUSTED_MASK: tl.constexpr = False,
):
    """Multi-profile & span-masked 4-stream Sinkhorn mHC dynamic steering kernel."""
    if HAS_SUPPRESS:
        if tl.load(SuppressPtr).to(tl.int32) != 0:
            return
    if MULTI_PROFILE:
        if tl.load(GlobalActivePtr).to(tl.int32) == 0:
            return

    s = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)

    if HAS_TOKEN_PROFILES:
        prof = tl.load(TokenProfilesPtr + m).to(tl.int32)
        if prof < 0 or prof >= NUM_PROFILES:
            return
    else:
        prof = 0

    prof_i64 = prof.to(tl.int64) if MULTI_PROFILE else tl.cast(0, tl.int64)
    flags_base = FlagsPtr + prof_i64 * flags_prof_stride
    num_ablate = tl.load(flags_base).to(tl.int32)
    any_add = tl.load(flags_base + 1).to(tl.int32)
    if num_ablate <= 0 and any_add == 0:
        return

    is_untrusted = (
        tl.load(UntrustedMaskPtr + m).to(tl.int32) != 0
        if HAS_UNTRUSTED_MASK
        else False
    )

    stream_bit = 1 << s.to(tl.int32)
    add_mask = (
        tl.load(AddMaskPtr + prof_i64 * add_mask_prof_stride + layer_idx).to(tl.int32)
        if any_add != 0
        else 0
    )
    do_plain = ((add_mask & 1) != 0) and (((add_mask & 4) == 0) or is_untrusted)
    do_rms = ((add_mask & 2) != 0) and (((add_mask & 8) == 0) or is_untrusted)
    capped_ablate = tl.minimum(tl.maximum(num_ablate, 0), MAX_ABLATE)

    meta_prof_base = AblateMetaPtr + prof_i64 * meta_prof_stride
    betas_prof_base = AblateBetasPtr + prof_i64 * betas_prof_stride
    dirs_prof_base = AblateDirsPtr + prof_i64 * dirs_prof_stride

    has_ablate_here = False
    for k in range(0, MAX_ABLATE):
        if k < capped_ablate:
            l_start = tl.load(meta_prof_base + k * 4).to(tl.int32)
            l_end = tl.load(meta_prof_base + k * 4 + 1).to(tl.int32)
            s_mask = tl.load(meta_prof_base + k * 4 + 2).to(tl.int32)
            flags = tl.load(meta_prof_base + k * 4 + 3).to(tl.int32)
            untrusted_only = (flags & 2) != 0
            trusted_only = (flags & 4) != 0
            span_ok = (not untrusted_only or is_untrusted) and (not trusted_only or not is_untrusted)
            beta = tl.load(betas_prof_base + k * 4 + s).to(tl.float32)
            if (
                layer_idx >= l_start
                and layer_idx <= l_end
                and (s_mask & stream_bit) != 0
                and beta != 0.0
                and span_ok
            ):
                has_ablate_here = True

    if not has_ablate_here and not do_plain and not do_rms:
        return

    row_base = ResidualPtr + m * res_row_stride + s * res_stream_stride

    # Stage 1: directional ablation (sequential across active entries).
    if has_ablate_here:
        for k in range(0, MAX_ABLATE):
            if k < capped_ablate:
                l_start = tl.load(meta_prof_base + k * 4).to(tl.int32)
                l_end = tl.load(meta_prof_base + k * 4 + 1).to(tl.int32)
                s_mask = tl.load(meta_prof_base + k * 4 + 2).to(tl.int32)
                flags = tl.load(meta_prof_base + k * 4 + 3).to(tl.int32)
                pos_only = (flags & 1) != 0
                untrusted_only = (flags & 2) != 0
                trusted_only = (flags & 4) != 0
                span_ok = (not untrusted_only or is_untrusted) and (not trusted_only or not is_untrusted)
                beta = tl.load(betas_prof_base + k * 4 + s).to(tl.float32)
                if (
                    layer_idx >= l_start
                    and layer_idx <= l_end
                    and (s_mask & stream_bit) != 0
                    and beta != 0.0
                    and span_ok
                ):
                    dir_base = dirs_prof_base + tl.cast(k, tl.int64) * HIDDEN
                    dot = tl.full((), 0.0, tl.float32)
                    sq = tl.full((), 0.0, tl.float32)
                    for d0 in range(0, HIDDEN, BLOCK_D):
                        cols = d0 + tl.arange(0, BLOCK_D)
                        mask = cols < HIDDEN
                        hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
                        uv = tl.load(dir_base + cols, mask=mask, other=0.0).to(tl.float32)
                        dot += tl.sum(hv * uv, axis=0)
                        if pos_only:
                            sq += tl.sum(hv * hv, axis=0)
                    is_sink = pos_only and (sq > 100.0 * HIDDEN)
                    skip = is_sink or (pos_only and dot <= 0.0) or (dot == 0.0)
                    if not skip:
                        sc = -beta * dot
                        for d0 in range(0, HIDDEN, BLOCK_D):
                            cols = d0 + tl.arange(0, BLOCK_D)
                            mask = cols < HIDDEN
                            hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
                            uv = tl.load(dir_base + cols, mask=mask, other=0.0).to(tl.float32)
                            tl.store(
                                row_base + cols,
                                (hv + sc * uv).to(ResidualPtr.dtype.element_ty),
                                mask=mask,
                            )

    # Stage 2: plain additive steering.
    if do_plain:
        plain_base = (
            AddPlainPtr
            + prof_i64 * add_plain_prof_stride
            + (tl.cast(layer_idx, tl.int64) * 4 + s) * HIDDEN
        )
        for d0 in range(0, HIDDEN, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            dv = tl.load(plain_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(row_base + cols, (hv + dv).to(ResidualPtr.dtype.element_ty), mask=mask)

    # Stage 3: live per-stream CoordRMS-matched additive steering with BOS-sink guard.
    if do_rms:
        sq_rms = tl.full((), 0.0, tl.float32)
        for d0 in range(0, HIDDEN, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            sq_rms += tl.sum(hv * hv, axis=0)
        rms = tl.sqrt(sq_rms / HIDDEN + 1e-6)
        if rms <= 10.0:
            rms_base = (
                AddRmsPtr
                + prof_i64 * add_rms_prof_stride
                + (tl.cast(layer_idx, tl.int64) * 4 + s) * HIDDEN
            )
            for d0 in range(0, HIDDEN, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                hv = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
                dv = tl.load(rms_base + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(row_base + cols, (hv + rms * dv).to(ResidualPtr.dtype.element_ty), mask=mask)


def _apply_dynamic_steering_cpu(
    residual: torch.Tensor,
    steering: DynamicSteeringBuffers,
    layer_idx: int,
    *,
    suppress_flag: torch.Tensor | None = None,
    token_profiles: torch.Tensor | None = None,
    untrusted_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if suppress_flag is not None and int(suppress_flag[0].item()) != 0:
        return residual
    multi = steering.num_profiles > 1
    if multi:
        assert steering.obs_steer_global_active is not None
        if int(steering.obs_steer_global_active[0].item()) == 0:
            return residual
    else:
        num_ablate_0 = int(steering.obs_steer_flags[0].item())
        any_add_0 = int(steering.obs_steer_flags[1].item())
        if num_ablate_0 <= 0 and any_add_0 == 0:
            return residual

    rows, _, hidden = residual.shape
    num_profiles = steering.num_profiles

    for m in range(rows):
        if token_profiles is not None:
            prof = int(token_profiles[m].item())
            if prof < 0 or prof >= num_profiles:
                continue
        else:
            prof = 0

        if multi:
            flags_row = steering.obs_steer_flags[prof]
            dirs_p = steering.obs_steer_ablate_dirs[prof]
            meta_p = steering.obs_steer_ablate_meta[prof]
            betas_p = steering.obs_steer_ablate_betas[prof]
            add_mask_p = steering.obs_steer_add_mask[prof]
            add_plain_p = steering.obs_steer_add_plain[prof]
            add_rms_p = steering.obs_steer_add_rms[prof]
        else:
            flags_row = steering.obs_steer_flags
            dirs_p = steering.obs_steer_ablate_dirs
            meta_p = steering.obs_steer_ablate_meta
            betas_p = steering.obs_steer_ablate_betas
            add_mask_p = steering.obs_steer_add_mask
            add_plain_p = steering.obs_steer_add_plain
            add_rms_p = steering.obs_steer_add_rms

        num_ablate = int(flags_row[0].item())
        any_add = int(flags_row[1].item())
        if num_ablate <= 0 and any_add == 0:
            continue

        is_untrusted = (
            int(untrusted_mask[m].item()) != 0
            if untrusted_mask is not None
            else False
        )
        add_mask = int(add_mask_p[layer_idx].item()) if any_add != 0 else 0
        do_plain = (
            (add_mask & ADD_MASK_PLAIN_BIT) != 0
            and (((add_mask & ADD_MASK_PLAIN_UNTRUSTED_ONLY) == 0) or is_untrusted)
        )
        do_rms = (
            (add_mask & ADD_MASK_RMS_BIT) != 0
            and (((add_mask & ADD_MASK_RMS_UNTRUSTED_ONLY) == 0) or is_untrusted)
        )
        capped_ablate = min(max(num_ablate, 0), MAX_DYNAMIC_ABLATE)

        for s in range(DYNAMIC_STEERING_STREAMS):
            stream_bit = 1 << s
            stream_ablate: list[tuple[torch.Tensor, bool, float]] = []
            for k in range(capped_ablate):
                l_start, l_end, s_mask, flags = [int(v) for v in meta_p[k].tolist()]
                if not (l_start <= layer_idx <= l_end) or (s_mask & stream_bit) == 0:
                    continue
                untrusted_only = (flags & ABLATE_FLAG_UNTRUSTED_ONLY) != 0
                trusted_only = (flags & ABLATE_FLAG_TRUSTED_ONLY) != 0
                if (untrusted_only and not is_untrusted) or (trusted_only and is_untrusted):
                    continue
                beta = float(betas_p[k, s].item())
                if beta == 0.0:
                    continue
                stream_ablate.append((dirs_p[k].float(), (flags & ABLATE_FLAG_POSITIVE_ONLY) != 0, beta))

            if not stream_ablate and not do_plain and not do_rms:
                continue
            row = residual[m, s]
            # Stage 1: directional ablation.
            for u, pos_only, beta in stream_ablate:
                h_f = row.float()
                dot = float(torch.dot(h_f, u).item())
                if pos_only:
                    tot_sq = float(torch.dot(h_f, h_f).item())
                    if tot_sq > BOS_SINK_MEAN_SQ_THRESHOLD * hidden or dot <= 0.0:
                        continue
                elif dot == 0.0:
                    continue
                row.copy_((h_f - (beta * dot) * u).to(row.dtype))

            # Stage 2: plain additive steering.
            if do_plain:
                h_f = row.float()
                delta = add_plain_p[layer_idx, s].float()
                row.copy_((h_f + delta).to(row.dtype))

            # Stage 3: live per-stream CoordRMS-matched additive steering with BOS-sink guard.
            if do_rms:
                h_f = row.float()
                rms = math.sqrt(float(torch.dot(h_f, h_f).item()) / float(hidden) + DYNAMIC_STEERING_RMS_EPS)
                if rms <= BOS_SINK_RMS_THRESHOLD:
                    delta = add_rms_p[layer_idx, s].float()
                    row.copy_((h_f + rms * delta).to(row.dtype))

    return residual


def apply_dynamic_steering(
    residual: torch.Tensor,
    steering: DynamicSteeringBuffers,
    *,
    layer_idx: int,
    suppress_flag: torch.Tensor | None = None,
    token_profiles: torch.Tensor | None = None,
    untrusted_mask: torch.Tensor | None = None,
    request_rows: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    untrusted_spans: UntrustedSpansBuffers | None = None,
) -> torch.Tensor:
    """Apply in-place dynamic directional ablation and 4-stream steering at layer ``layer_idx``.

    When ``suppress_flag`` is provided (a 1-element ``int32`` device tensor, such as
    the observatory ``suppress_steering`` control word on scored-prefill graphs) and
    its value is non-zero, steering is bypassed without touching ``obs_steer_flags``.
    """
    idx = _check_nonbool_int(layer_idx, "layer_idx")
    if not (0 <= idx < steering.num_layers):
        raise ValueError(f"layer_idx {idx} out of range 0..{steering.num_layers - 1}")
    if (
        residual.ndim != 3
        or residual.shape[1] != DYNAMIC_STEERING_STREAMS
        or residual.shape[2] != steering.hidden_size
    ):
        raise ValueError(
            f"apply_dynamic_steering expects residual [M, 4, {steering.hidden_size}], "
            f"got {tuple(residual.shape)}"
        )
    if residual.stride(2) != 1:
        raise ValueError("apply_dynamic_steering requires unit inner stride on residual")
    dev = steering.obs_steer_flags.device
    if residual.device != dev:
        raise ValueError("residual and steering buffers must reside on the same device")
    if suppress_flag is not None:
        if suppress_flag.ndim != 1 or suppress_flag.numel() < 1 or suppress_flag.dtype != torch.int32:
            raise ValueError(
                f"suppress_flag must be int32[>=1], got {suppress_flag.dtype}{tuple(suppress_flag.shape)}"
            )
        if suppress_flag.device != dev:
            raise ValueError("suppress_flag must reside on the same device as residual")

    rows = int(residual.shape[0])
    if token_profiles is None and request_rows is not None and steering.steer_profiles is not None:
        valid_mask = None if positions is None else (positions >= 0)
        token_profiles = gather_token_profile_ids(steering.steer_profiles, request_rows, valid_mask)
    if steering.num_profiles > 1 and token_profiles is None:
        raise ValueError(
            "multi-profile dynamic steering requires token_profiles or (steer_profiles and request_rows)"
        )
    if token_profiles is not None:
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
            raise ValueError("token_profiles must reside on the same device as residual")

    if untrusted_mask is None and untrusted_spans is not None:
        if request_rows is None or positions is None:
            raise ValueError(
                "apply_dynamic_steering with untrusted_spans requires request_rows and positions"
            )
        untrusted_mask = compute_untrusted_token_mask(untrusted_spans, request_rows, positions)
    if untrusted_mask is not None:
        if (
            untrusted_mask.ndim != 1
            or untrusted_mask.shape[0] != rows
            or untrusted_mask.dtype != torch.int32
            or untrusted_mask.stride(0) != 1
        ):
            raise ValueError(
                f"untrusted_mask must be contiguous int32[{rows}], got {untrusted_mask.dtype}{tuple(untrusted_mask.shape)}"
            )
        if untrusted_mask.device != dev:
            raise ValueError("untrusted_mask must reside on the same device as residual")

    if rows == 0:
        return residual
    if residual.device.type != "cuda":
        return _apply_dynamic_steering_cpu(
            residual,
            steering,
            idx,
            suppress_flag=suppress_flag,
            token_profiles=token_profiles,
            untrusted_mask=untrusted_mask,
        )

    block_d = min(1024, triton.next_power_of_2(steering.hidden_size))
    num_warps = 8 if block_d >= 1024 else 4
    has_suppress = suppress_flag is not None
    suppress_ptr = suppress_flag if has_suppress else steering.obs_steer_flags

    if steering.num_profiles == 1 and token_profiles is None and untrusted_mask is None:
        torch.library.wrap_triton(_dynamic_steering_4stream_kernel)[(DYNAMIC_STEERING_STREAMS, rows)](
            steering.obs_steer_flags,
            suppress_ptr,
            steering.obs_steer_ablate_dirs,
            steering.obs_steer_ablate_meta,
            steering.obs_steer_ablate_betas,
            steering.obs_steer_add_mask,
            steering.obs_steer_add_plain,
            steering.obs_steer_add_rms,
            residual,
            residual.stride(0),
            residual.stride(1),
            idx,
            HIDDEN=steering.hidden_size,
            MAX_ABLATE=MAX_DYNAMIC_ABLATE,
            BLOCK_D=block_d,
            HAS_SUPPRESS=has_suppress,
            num_warps=num_warps,
        )
        return residual

    multi = steering.num_profiles > 1
    global_ptr = steering.obs_steer_global_active if multi else steering.obs_steer_flags
    assert global_ptr is not None
    has_prof = token_profiles is not None
    prof_ptr = token_profiles if has_prof else steering.obs_steer_flags
    has_untr = untrusted_mask is not None
    untr_ptr = untrusted_mask if has_untr else steering.obs_steer_flags

    torch.library.wrap_triton(_dynamic_steering_lab_4stream_kernel)[(DYNAMIC_STEERING_STREAMS, rows)](
        global_ptr,
        steering.obs_steer_flags,
        suppress_ptr,
        prof_ptr,
        untr_ptr,
        steering.obs_steer_ablate_dirs,
        steering.obs_steer_ablate_meta,
        steering.obs_steer_ablate_betas,
        steering.obs_steer_add_mask,
        steering.obs_steer_add_plain,
        steering.obs_steer_add_rms,
        residual,
        steering.obs_steer_flags.stride(0) if multi else 0,
        steering.obs_steer_ablate_dirs.stride(0) if multi else 0,
        steering.obs_steer_ablate_meta.stride(0) if multi else 0,
        steering.obs_steer_ablate_betas.stride(0) if multi else 0,
        steering.obs_steer_add_mask.stride(0) if multi else 0,
        steering.obs_steer_add_plain.stride(0) if multi else 0,
        steering.obs_steer_add_rms.stride(0) if multi else 0,
        residual.stride(0),
        residual.stride(1),
        idx,
        NUM_PROFILES=steering.num_profiles,
        HIDDEN=steering.hidden_size,
        MAX_ABLATE=MAX_DYNAMIC_ABLATE,
        BLOCK_D=block_d,
        MULTI_PROFILE=multi,
        HAS_SUPPRESS=has_suppress,
        HAS_TOKEN_PROFILES=has_prof,
        HAS_UNTRUSTED_MASK=has_untr,
        num_warps=num_warps,
    )
    return residual
