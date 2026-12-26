# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Ling-3.3-Flash KDA attention (63 layers, no_kda_lora=True, TP1/2/4/8)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from types import SimpleNamespace

import torch
from b12x.preparation import PreparedCall
from b12x.sequence import gdn_decode, kda_prefill, short_conv
from b12x.sequence.gdn_decode import gdn_decode_out as kda_decode_out
from b12x.sequence.kda_prefill import kda_prefill_out

from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.kda_speculation import (
    KDARecords as KDARecords,
    _record,
    _record_fused,
    register_recording,
)
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.recurrent import (
    DeltaMetadata,
    DeltaState,
    prepare_sequence_binding,
    run_short_conv,
)
from ignition.preparation.tuning import declare, register_finalizer

from .config import Bailing33Config

VALID_KDA_HEADS: tuple[int, ...] = (8, 16, 32, 64)


@dataclass(frozen=True)
class KDAScratch:
    """Caller-owned scratch buffers for one rank's fused 5-way KDA layer (TP1/2/4/8).

    - ``projected_input`` holds the fused ``[tokens, 5 * width]`` output of ``(q, k, v, f, g)``.
    - For ``tokens == 1`` (single-stream decode), ``projected_qkv``, ``raw_g``, and ``z`` are
      zero-copy contiguous views directly inside ``projected_input`` (zero split-copy kernels).
    - For ``tokens > 1`` (batched decode / prefill), ``projected_qkv``, ``raw_g``, and ``z`` are
      separate contiguous buffers so ``short_conv``, ``gdn_decode``, ``kda_prefill``, and
      ``PreparedGatedRMSNorm`` always bind genuinely contiguous inputs.
    """

    projected_input: torch.Tensor
    projected_qkv: torch.Tensor
    convolved_qkv: torch.Tensor
    raw_g: torch.Tensor
    z: torch.Tensor
    raw_beta: torch.Tensor
    recurrence: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, heads: int, device) -> KDAScratch:
        if type(tokens) is not int or tokens <= 0 or heads not in VALID_KDA_HEADS:
            raise ValueError(
                f"Ling-3.3-Flash KDA scratch requires positive tokens and TP1/2/4/8 heads {VALID_KDA_HEADS}, "
                f"got tokens={tokens!r}, heads={heads!r}"
            )
        width = heads * 128

        def buf(channels: int) -> torch.Tensor:
            return torch.zeros((tokens, channels), dtype=torch.bfloat16, device=device)

        projected_input = buf(5 * width)
        if tokens == 1:
            projected_qkv, raw_g, z = projected_input.split((3 * width, width, width), dim=-1)
        else:
            projected_qkv = buf(3 * width)
            raw_g = buf(width)
            z = buf(width)
        return cls(
            projected_input=projected_input,
            projected_qkv=projected_qkv,
            convolved_qkv=buf(3 * width),
            raw_g=raw_g,
            z=z,
            raw_beta=buf(heads),
            recurrence=buf(width),
            gated=buf(width),
            output=buf(4096),
        )

    def rows(self, tokens: int) -> KDAScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("Ling-3.3-Flash KDA rows exceed scratch capacity")
        projected_input = self.projected_input[:tokens]
        width = self.gated.shape[1]
        if tokens == 1:
            projected_qkv, raw_g, z = projected_input.split((3 * width, width, width), dim=-1)
        else:
            projected_qkv = self.projected_qkv[:tokens]
            raw_g = self.raw_g[:tokens]
            z = self.z[:tokens]
        return KDAScratch(
            projected_input=projected_input,
            projected_qkv=projected_qkv,
            convolved_qkv=self.convolved_qkv[:tokens],
            raw_g=raw_g,
            z=z,
            raw_beta=self.raw_beta[:tokens],
            recurrence=self.recurrence[:tokens],
            gated=self.gated[:tokens],
            output=self.output[:tokens],
        )


class PreparedBailingKDA:
    """One rank's Ling-3.3-Flash KDA branch before row-parallel output all-reduce.

    Fuses ``(q_proj, k_proj, v_proj, f_proj, g_proj)`` into a single ``[5 * width, 4096]``
    Block-FP8 ``input_proj`` (saving 126 input quantizations + 126 GEMM launches per forward).
    At ``tokens == 1``, split slices are natively contiguous with zero copies; at ``tokens > 1``,
    contiguous staging views feed ``short_conv``, ``gdn_decode``/``kda_prefill``, and ``o_norm``.
    """

    def __init__(
        self,
        config: Bailing33Config,
        weights: dict[str, object],
        source: torch.Tensor,
        scratch: KDAScratch,
        state: DeltaState,
        metadata: DeltaMetadata,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        checkpoint_export: bool = False,
        records=None,
    ):
        if (
            source.ndim != 2
            or source.shape[1] != config.hidden_size
            or source.dtype != torch.bfloat16
            or source.device.type != "cuda"
        ):
            raise ValueError("Ling-3.3-Flash KDA requires BF16 [token_capacity, 4096] CUDA input")
        if mode not in ("decode", "prefill"):
            raise ValueError("KDA mode must be 'decode' or 'prefill'")
        if records is not None and mode != "decode":
            raise ValueError("KDA verification records belong to decode rounds")

        self.config = config
        self.weights = weights
        self.scratch = scratch
        self.state = state
        self.metadata = metadata
        self.mode = mode
        self.arena = workspace
        self.tokens = int(source.shape[0])
        self.device = source.device
        self.sequences = int(metadata.query_start_loc.numel() - 1)
        self.columns = int(metadata.state_indices.shape[1])
        self.drafts = int(state.convolution.shape[-1] - 3)
        self.heads = int(state.recurrent.shape[1])
        self.width = self.heads * 128
        self.eps = config.rms_norm_eps
        self.lower_bound = float(config.text["kda_lower_bound"])
        self.recording = records is not None
        self.records = self.fused_plan = self.fused = None

        if (
            self.heads not in VALID_KDA_HEADS
            or state.recurrent.shape[2:] != (128, 128)
            or state.convolution.shape[:2] != (state.recurrent.shape[0], 3 * self.width)
        ):
            raise ValueError("Ling-3.3-Flash KDA state must match a TP1/TP2/TP4/TP8 head partition")
        if metadata.num_tokens.item() or metadata.num_seqs.item():
            raise ValueError("KDA preparation requires zero live counts")
        if mode == "decode" and (
            self.tokens > self.sequences * self.columns or self.columns > self.drafts + 1
        ):
            raise ValueError("KDA decode capacity exceeds metadata or convolution history")

        self.o_norm_weight = weights["o_norm.weight"]
        self.projections = {
            "input_proj": prepare_projection(
                source,
                weights["input_proj"],
                scratch.projected_input,
                session=session,
                name=f"{name}.input_proj",
                workspace=workspace,
                activation_mode="auto",
            ),
            "b_proj": UnquantizedProjection(
                source,
                weights["b_proj"],
                scratch.raw_beta,
                session=session,
                name=f"{name}.b_proj",
            ),
            "o_proj": prepare_projection(
                scratch.gated,
                weights["o_proj"],
                scratch.output,
                session=session,
                name=f"{name}.o_proj",
                workspace=workspace,
                activation_mode="auto",
            ),
        }

        conv_args = {
            "x": scratch.projected_qkv,
            "conv_weight": weights["conv1d.weight"],
            "query_start_loc": metadata.query_start_loc,
            "state_slot_ids": metadata.convolution_slots,
            "state_is_fresh": metadata.fresh,
            "num_accepted_tokens": metadata.accepted_tokens,
            "num_seqs": metadata.num_seqs,
            "num_tokens": metadata.num_tokens,
            "conv_state": state.convolution,
            "out": scratch.convolved_qkv,
        }
        conv_caps = short_conv.Caps(
            device=self.device,
            mode=mode,
            channels=3 * self.width,
            kernel_size=4,
            max_tokens=self.tokens,
            max_seqs=self.sequences,
            max_state_slots=state.convolution.shape[0],
            max_speculative_tokens=self.drafts,
        )
        self.conv_plan = short_conv.plan(conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args))
        self.conv_binding = prepare_sequence_binding(
            self.conv_plan,
            conv_args,
            session=session,
            name=f"{name}.short_conv",
            public_bind=short_conv.bind,
            mode=mode,
            bind_plan=True,
            workspace=workspace,
            set_binding=lambda binding: setattr(self, "conv_binding", binding),
        )

        recurrent = state.recurrent if records is None else state.recurrent[: records[0].shape[0]]
        self.recurrent_state = recurrent
        common = {
            "raw_g": scratch.raw_g.view(self.tokens, self.heads, 128),
            "raw_beta": scratch.raw_beta,
            "A_log": weights["A_log"],
            "dt_bias": weights["dt_bias"].view(self.heads, 128),
            "recurrent_state": recurrent,
            "num_seqs": metadata.num_seqs,
            "num_tokens": metadata.num_tokens,
            "output": (scratch.gated if mode == "decode" else scratch.recurrence).view(
                self.tokens, self.heads, 128
            ),
        }
        self.options = {"lower_bound": self.lower_bound}
        if mode == "decode":
            self.options["eps"] = self.eps
            caps = gdn_decode.Caps(
                device=self.device,
                max_tokens=self.tokens,
                max_seqs=self.sequences,
                max_state_slots=recurrent.shape[0],
                key_heads=self.heads,
                value_heads=self.heads,
                state_index_columns=self.columns,
                gate_activation="sigmoid",
                null_state_index=0,
                recover_speculative_state=records is not None,
            )
            args = dict(
                common,
                mixed_qkv=scratch.convolved_qkv,
                z=scratch.z.view(self.tokens, self.heads, 128),
                norm_weight=self.o_norm_weight,
                query_start_loc=metadata.query_start_loc,
                num_accepted_tokens=metadata.accepted_tokens,
                state_indices=metadata.state_indices,
            )
            if records is not None:
                args.update(correction_cache=records[0], kg_cache=records[1])
                self.records = records
                self.handle = register_recording(self)
            self.recurrent_plan = gdn_decode.plan(
                caps, invocation=gdn_decode.invocation_from_tensors(caps, **args)
            )
            self.record_scratch_bytes = sum(spec.nbytes for spec in self.recurrent_plan.scratch_specs())
            public_bind, bind_method = gdn_decode.bind_kda, "bind_kda"
        else:
            caps = kda_prefill.Caps(
                device=self.device,
                max_tokens=self.tokens,
                max_seqs=self.sequences,
                max_state_slots=state.recurrent.shape[0],
                heads=self.heads,
                null_state_index=0,
                checkpoint_export=checkpoint_export,
            )
            q, k, v = (t.view(self.tokens, self.heads, 128) for t in scratch.convolved_qkv.split(self.width, dim=-1))
            args = dict(
                common,
                q=q,
                k=k,
                v=v,
                cu_seqlens=metadata.query_start_loc,
                initial_state_indices=metadata.initial_state_indices,
                final_state_indices=metadata.final_state_indices,
                checkpoint_state_indices=metadata.checkpoint_state_indices,
                checkpoint_offsets=metadata.checkpoint_offsets,
            )
            self.recurrent_plan = kda_prefill.plan(caps, invocation=kda_prefill.invocation_from_tensors(**args))
            public_bind, bind_method = kda_prefill.bind, "bind"

        self.recurrence = prepare_sequence_binding(
            self.recurrent_plan,
            args,
            session=session,
            name=f"{name}.{mode}",
            public_bind=public_bind,
            bind_method=bind_method,
            mode=mode,
            workspace=workspace,
            run_options=self.options,
            set_binding=lambda binding: setattr(self, "recurrence", binding),
        )
        if self.recording:
            try:
                self.fused_plan = gdn_decode.plan_kda_fused_verify(
                    self.recurrent_plan,
                    self.conv_plan,
                    conv_weight=weights["conv1d.weight"],
                    norm_weight=self.o_norm_weight,
                    conv_state=state.convolution,
                )
            except ValueError:
                self.fused_plan = None
            else:
                declare(
                    session,
                    (
                        self.fused_plan.request(
                            name=f"{name}.fused_verify",
                            prepare_call=lambda _state: PreparedCall(run=lambda: None),
                        ),
                    ),
                )
                register_finalizer(session, self._finalize_fused, workspace=workspace)
        if mode == "prefill":
            shape = (self.tokens, self.heads, 128)
            self.output_norm = PreparedGatedRMSNorm(
                scratch.recurrence.view(shape),
                scratch.z.view(shape),
                self.o_norm_weight,
                scratch.gated.view(shape),
                metadata.num_tokens,
                eps=self.eps,
            )

    def _finalize_fused(self) -> None:
        if (
            self.recording
            and self.fused_plan is not None
            and self.recurrence is not None
            and self.conv_binding is not None
        ):
            try:
                self.fused = gdn_decode.prepare_kda_fused_verify(
                    self.recurrence,
                    self.conv_binding,
                    retain_examples=False,
                    plan=self.fused_plan,
                )
            except ValueError:
                self.fused = None

    def functional(self, *, session):
        for proj in self.projections.values():
            proj.functional(session=session)
        if self.mode == "prefill":
            self.output_norm.functional(session=session, dynamic_live=True)
        self.scratch = self.metadata = self.records = None
        if self.arena is not None:
            self.arena.register_preparation_release(self._release_bindings)
        return self

    def _release_bindings(self) -> None:
        self.conv_binding = self.recurrence = self.arena = None

    def __call__(self, source: torch.Tensor, metadata: DeltaMetadata, *, records=None) -> torch.Tensor:
        if self.recording and records is None:
            raise ValueError("recording KDA execution requires invocation-local records")
        tokens = int(source.shape[0])
        device = source.device
        projected = self.projections["input_proj"](source)
        projected_qkv, raw_g_2d, z_2d = projected.split((3 * self.width, self.width, self.width), dim=-1)
        if tokens > 1:
            projected_qkv = projected_qkv.contiguous()
            raw_g_2d = raw_g_2d.contiguous()
            z_2d = z_2d.contiguous()
        raw_g = raw_g_2d.view(tokens, self.heads, 128)
        z = z_2d.view(tokens, self.heads, 128)
        raw_beta = self.projections["b_proj"](source)

        gated = torch.empty((tokens, self.heads, 128), dtype=torch.bfloat16, device=device)
        if self.mode == "decode" and self.recording and self.fused is not None:
            _record_fused(
                [
                    projected_qkv,
                    raw_g,
                    raw_beta,
                    z,
                    self.weights["A_log"],
                    self.weights["dt_bias"].view(self.heads, 128),
                    self.o_norm_weight,
                    self.weights["conv1d.weight"],
                    metadata.query_start_loc,
                    metadata.convolution_slots,
                    metadata.fresh,
                    metadata.accepted_tokens,
                    metadata.state_indices,
                    metadata.num_seqs,
                    metadata.num_tokens,
                ],
                self.recurrent_state,
                gated,
                *records,
                self.state.convolution,
                self.handle,
            )
            return self.projections["o_proj"](gated.view(tokens, self.width))

        convolved_qkv = torch.empty((tokens, 3 * self.width), dtype=torch.bfloat16, device=device)
        conv_scratch = torch.empty(
            self.conv_plan.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
        )
        run_short_conv(
            self.conv_plan,
            scratch=conv_scratch,
            x=projected_qkv,
            conv_weight=self.weights["conv1d.weight"],
            query_start_loc=metadata.query_start_loc,
            state_slot_ids=metadata.convolution_slots,
            state_is_fresh=metadata.fresh,
            num_accepted_tokens=metadata.accepted_tokens,
            num_seqs=metadata.num_seqs,
            num_tokens=metadata.num_tokens,
            conv_state=self.state.convolution,
            out=convolved_qkv,
        )
        if self.mode == "decode" and self.recording:
            record_scratch = torch.empty((self.record_scratch_bytes,), dtype=torch.uint8, device=device)
            _record(
                [
                    convolved_qkv,
                    raw_g,
                    raw_beta,
                    z,
                    self.weights["A_log"],
                    self.weights["dt_bias"].view(self.heads, 128),
                    self.o_norm_weight,
                    metadata.query_start_loc,
                    metadata.accepted_tokens,
                    metadata.state_indices,
                    metadata.num_seqs,
                    metadata.num_tokens,
                ],
                self.recurrent_state,
                gated,
                *records,
                record_scratch,
                self.handle,
            )
            return self.projections["o_proj"](gated.view(tokens, self.width))
        if self.mode == "decode":
            kda_decode_out(
                convolved_qkv,
                raw_g,
                raw_beta,
                z,
                self.weights["A_log"],
                self.weights["dt_bias"].view(self.heads, 128),
                self.o_norm_weight,
                self.state.recurrent,
                metadata.query_start_loc,
                metadata.accepted_tokens,
                metadata.state_indices,
                metadata.num_seqs,
                metadata.num_tokens,
                gated,
                self.eps,
                128**-0.5,
                self.lower_bound,
                self.recurrent_plan.handle,
            )
            return self.projections["o_proj"](gated.view(tokens, self.width))

        recurrence_scratch = torch.empty(
            self.recurrent_plan.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
        )
        q, k, v = (value.view(tokens, self.heads, 128) for value in convolved_qkv.split(self.width, dim=-1))
        recurrence = torch.empty((tokens, self.heads, 128), dtype=torch.bfloat16, device=device)
        kda_prefill_out(
            [
                q,
                k,
                v,
                raw_g,
                raw_beta,
                self.weights["A_log"],
                self.weights["dt_bias"].view(self.heads, 128),
                metadata.query_start_loc,
                metadata.initial_state_indices,
                metadata.final_state_indices,
                metadata.checkpoint_state_indices,
                metadata.checkpoint_offsets,
                metadata.num_seqs,
                metadata.num_tokens,
            ],
            recurrence_scratch,
            self.state.recurrent,
            recurrence,
            self.recurrent_plan.handle,
            self.lower_bound,
            None,
            self.eps,
            None,
            None,
        )
        normed = self.output_norm(recurrence, z, live=metadata.num_tokens)
        return self.projections["o_proj"](normed.view(tokens, self.width))

    def run_fused(self, reads, recurrent_state, output, corrections, keys_gates, convolution_state):
        (
            qkv,
            raw_g,
            raw_beta,
            z,
            A_log,
            dt_bias,
            norm_weight,
            conv_weight,
            query_start_loc,
            convolution_slots,
            fresh,
            accepted_tokens,
            state_indices,
            num_seqs,
            num_tokens,
        ) = reads
        binding = SimpleNamespace(
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            num_accepted_tokens=accepted_tokens,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=output,
            z=z,
            norm_weight=norm_weight,
            correction_cache=corrections,
            kg_cache=keys_gates,
        )
        convolution = SimpleNamespace(
            x=qkv,
            conv_weight=conv_weight,
            state_slot_ids=convolution_slots,
            state_is_fresh=fresh,
            num_accepted_tokens=accepted_tokens,
            conv_state=convolution_state,
            query_start_loc=query_start_loc,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )
        self.fused.run_dynamic(binding, convolution, scale=128**-0.5, lower_bound=self.lower_bound, eps=self.eps)

    def run_recorded(self, reads, recurrent_state, output, corrections, keys_gates, scratch):
        (
            mixed_qkv,
            raw_g,
            raw_beta,
            z,
            A_log,
            dt_bias,
            norm_weight,
            query_start_loc,
            num_accepted_tokens,
            state_indices,
            num_seqs,
            num_tokens,
        ) = reads
        binding = gdn_decode.bind_kda(
            self.recurrent_plan,
            scratch=scratch,
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=raw_beta,
            z=z,
            A_log=A_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            recurrent_state=recurrent_state,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            state_indices=state_indices,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=output,
            correction_cache=corrections,
            kg_cache=keys_gates,
        )
        gdn_decode.run_kda(binding, lower_bound=self.lower_bound, eps=self.eps)
