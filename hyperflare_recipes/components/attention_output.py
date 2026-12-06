# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared grouped low-rank attention output projection through b12x."""

import torch
from b12x.gemm import wo_projection
from b12x.preparation import PreparedCall

from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer


def _apply_inv_rope_unfused(source, positions, cos_sin_cache, *, nope_dim, inplace=False):
    angles = cos_sin_cache if positions is None else cos_sin_cache.index_select(0, positions.long())
    rotated = source if inplace else source.clone()
    if rotated.is_cuda:
        from hyperflare_recipes.components.rotary import _rotate_grouped

        heads = rotated.shape[1]
        per_cta = 8 if heads % 8 == 0 else 4
        torch.library.wrap_triton(_rotate_grouped)[(rotated.shape[0], (heads + per_cta - 1) // per_cta)](
            rotated, angles, rotated.stride(0), rotated.stride(1), nope_dim, heads,
            -1, angles.ndim == 2, per_cta, num_warps=1)
        return rotated
    if angles.ndim == 2:
        cos = angles[:, :32].to(torch.float32).unsqueeze(1)
        sin = -angles[:, 32:].to(torch.float32).unsqueeze(1)
    else:
        cos = angles[:, :, 0].to(torch.float32).unsqueeze(1)
        sin = -angles[:, :, 1].to(torch.float32).unsqueeze(1)
    tail = rotated[..., nope_dim:].to(torch.float32)
    a = tail[..., 0::2]
    b = tail[..., 1::2]
    out_tail = torch.empty_like(tail)
    out_tail[..., 0::2] = a * cos - b * sin
    out_tail[..., 1::2] = a * sin + b * cos
    rotated[..., nope_dim:] = out_tail.to(rotated.dtype)
    return rotated


class PreparedGroupedOutputProjection:
    def __init__(self, source, weights, output, *, session, name, workspace,
                 inv_rope=False, heads_per_group=None, nope_dim=448, rope_dim=64,
                 positions=None, cos_sin_cache=None, split_lora=False, inplace_inv_rope=False):
        self.weights, self.output, self.workspace = weights, output, workspace
        self.inv_rope = bool(inv_rope)
        self.split_lora = bool(split_lora)
        self.inplace_inv_rope = bool(inplace_inv_rope)
        self._fused_inv_rope = (
            self.inv_rope and not self.split_lora and hasattr(wo_projection, "run_inv_rope_out")
        )
        if self.inv_rope:
            if (heads_per_group is None or positions is None or cos_sin_cache is None
                    or source.ndim != 3
                    or source.shape[1:] != (weights.groups * heads_per_group, nope_dim + rope_dim)
                    or heads_per_group * (nope_dim + rope_dim) != weights.group_width):
                raise ValueError("inverse-RoPE attention output geometry does not match packed WO weights")
            self.positions = positions
            self.cos_sin_cache = cos_sin_cache
            self.heads_per_group = int(heads_per_group)
            self.nope_dim = int(nope_dim)
            self.rope_dim = int(rope_dim)
            if not self._fused_inv_rope and self.rope_dim != 64:
                raise ValueError("unfused inverse-RoPE fallback requires rope_dim == 64")
            if self._fused_inv_rope:
                invocation = {
                    "operation": "inv_rope",
                    "heads_per_group": int(heads_per_group),
                    "nope_dim": int(nope_dim),
                    "rope_dim": int(rope_dim),
                    "positions_dtype": str(positions.dtype).removeprefix("torch."),
                    "cos_sin_dtype": str(cos_sin_cache.dtype).removeprefix("torch."),
                }
            elif self.split_lora:
                invocation = {"split_lora": True}
            else:
                invocation = {}
        else:
            if source.shape[1:] != (weights.groups, weights.group_width):
                raise ValueError("attention output must match the packed projection groups and head width")
            invocation = {"split_lora": True} if self.split_lora else {}
        self.plan = wo_projection.plan(
            wo_projection.Caps(device=source.device, max_tokens=source.shape[0],
                groups=weights.groups, group_width=weights.group_width, rank=weights.rank, hidden=weights.hidden),
            invocation=invocation,
        )
        self.operands = [tensor for packed in (weights.wo_a, weights.wo_b)
                         for tensor in (
                             packed.values,
                             *((packed.scale_rows.view(torch.uint8),) if packed.scale_rows is not None else ()),
                             packed.scale_mma.view(torch.uint8),
                         )]
        for tensor in self.operands:
            record_numeric_tensor(tensor)

        if self._fused_inv_rope:
            def call(state, values, pos, cs, out, *, produce=None, owners=()):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                binding = state.bind_inv_rope(o=values, positions=pos, cos_sin_cache=cs,
                    weights=weights, heads_per_group=self.heads_per_group,
                    nope_dim=self.nope_dim, rope_dim=self.rope_dim, scratch=scratch, out=out)
                return PreparedCall(run=lambda: state.run_inv_rope(binding), output=out, produce=produce,
                    owners=(*owners, weights, *prime_owners(workspace, scratch, binding)))

            def benchmark(state):
                generator = torch.Generator(device=source.device).manual_seed(4121)
                seed = torch.randn(source.shape, dtype=source.dtype, device=source.device, generator=generator) * .125
                values, out = torch.empty_like(source), torch.empty_like(output)
                pos = torch.arange(source.shape[0], dtype=positions.dtype, device=source.device)
                cs = torch.zeros(cos_sin_cache.shape, dtype=cos_sin_cache.dtype, device=source.device)
                cs[:, :self.rope_dim // 2].fill_(1.0)
                return call(state, values, pos, cs, out, produce=lambda: values.copy_(seed),
                    owners=(values, out, seed, pos, cs))

            declare(session, (self.plan.request(name=name,
                prepare_call=lambda state: call(state, source, positions, cos_sin_cache, output),
                benchmark_call=benchmark),))
        else:
            plain_source = (source.view(source.shape[0], weights.groups, weights.group_width)
                            if self.inv_rope else source)

            def call(state, values, out, *, produce=None, owners=()):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                binding = state.bind(source_tgd=values, weights=weights, scratch=scratch, out=out)
                if self.split_lora and hasattr(state, "run_with_lora"):
                    delta = torch.zeros((values.shape[0], weights.groups, weights.rank),
                                        dtype=values.dtype, device=values.device)
                    z_out = torch.empty((values.shape[0], weights.groups * weights.rank),
                                        dtype=out.dtype, device=out.device)
                    return PreparedCall(run=lambda: state.run_with_lora(binding, delta, z_out),
                        output=out, produce=produce,
                        owners=(*owners, delta, z_out, weights, *prime_owners(workspace, scratch, binding)))
                return PreparedCall(run=lambda: state.run(binding), output=out, produce=produce,
                    owners=(*owners, weights, *prime_owners(workspace, scratch, binding)))

            def benchmark(state):
                generator = torch.Generator(device=plain_source.device).manual_seed(4121)
                seed = torch.randn(plain_source.shape, dtype=plain_source.dtype,
                                   device=plain_source.device, generator=generator) * .125
                values, out = torch.empty_like(plain_source), torch.empty_like(output)
                return call(state, values, out, produce=lambda: values.copy_(seed), owners=(values, out, seed))

            declare(session, (self.plan.request(name=name,
                prepare_call=lambda state: call(state, plain_source, output), benchmark_call=benchmark),))
        register_finalizer(session, self.rebind, workspace=workspace)

    def rebind(self):
        self.scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session):
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.output = self.workspace = self.scratch = None
        if self.inv_rope:
            self.positions = self.cos_sin_cache = None

    def __call__(self, source, *, positions=None, cos_sin_cache=None,
                 wo_a_lora=None, wo_b_lora=None, overlay=None, requests=None,
                 inplace_inv_rope=None):
        output, scratch = self.output, self.scratch
        inplace = self.inplace_inv_rope if inplace_inv_rope is None else bool(inplace_inv_rope)
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            if len(self.scratch_layout) == 1:
                s_shape, s_dtype = self.scratch_layout[0]
                scratch = torch.empty(s_shape, dtype=s_dtype, device=source.device)
            elif not self.scratch_layout:
                scratch = None
            else:
                scratch = tuple(torch.empty(s_shape, dtype=s_dtype, device=source.device)
                                for s_shape, s_dtype in self.scratch_layout)
        if self.split_lora:
            from hyperflare_recipes.recipes.deepseek41.loop_sidecar import (
                grouped_wo_a_lora_delta,
                lora_addmm,
            )

            tokens = source.shape[0]
            if self.inv_rope:
                pos = self.positions if positions is None else positions
                cs = self.cos_sin_cache if cos_sin_cache is None else cos_sin_cache
                rotated = _apply_inv_rope_unfused(
                    source, pos, cs, nope_dim=self.nope_dim, inplace=inplace
                )
                if not rotated.is_contiguous():
                    rotated = rotated.contiguous()
                x_tgd = rotated.view(tokens, self.weights.groups, self.weights.group_width)
            else:
                x_tgd = source
            wo_a_delta = (
                grouped_wo_a_lora_delta(x_tgd, wo_a_lora[0], wo_a_lora[1])
                if wo_a_lora is not None
                else x_tgd.new_zeros((tokens, self.weights.groups, self.weights.rank))
            )
            z_out = torch.empty(
                (tokens, self.weights.groups * self.weights.rank),
                dtype=output.dtype,
                device=output.device,
            )
            wo_projection.run_with_lora_out(
                x_tgd, wo_a_delta, self.weights, out=output, z_out=z_out, scratch=scratch, plan=self.plan,
            )
            if overlay is not None:
                output = overlay(output, requests)
            if wo_b_lora is not None:
                output = lora_addmm(output, z_out, wo_b_lora[0], wo_b_lora[1])
            return output
        if wo_a_lora is not None or wo_b_lora is not None:
            raise ValueError("wo_a_lora/wo_b_lora require PreparedGroupedOutputProjection(split_lora=True)")
        if self._fused_inv_rope:
            pos = self.positions if positions is None else positions
            cs = self.cos_sin_cache if cos_sin_cache is None else cos_sin_cache
            wo_projection.run_inv_rope_out(source, pos, cs, self.weights, out=output, scratch=scratch, plan=self.plan)
        elif self.inv_rope:
            pos = self.positions if positions is None else positions
            cs = self.cos_sin_cache if cos_sin_cache is None else cos_sin_cache
            rotated = _apply_inv_rope_unfused(
                source, pos, cs, nope_dim=self.nope_dim, inplace=inplace
            )
            if not rotated.is_contiguous():
                rotated = rotated.contiguous()
            wo_projection.run_out(
                rotated.view(rotated.shape[0], self.weights.groups, self.weights.group_width),
                self.weights, out=output, scratch=scratch, plan=self.plan)
        else:
            wo_projection.run_out(source, self.weights, out=output, scratch=scratch, plan=self.plan)
        if overlay is not None:
            output = overlay(output, requests)
        return output
