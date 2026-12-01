# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gated GQA over sliding continuations and selected eight-token cache regions."""

from dataclasses import dataclass
import math

import torch

from ignition.components.collectives import PreparedAllGather, PreparedAllReduce
from hyperflare_recipes.components.gated_compression import commit_gated
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter
from hyperflare_recipes.components.head_gate import PreparedHeadGate
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.qk_norm_rope import PreparedQKNormRoPE
from hyperflare_recipes.components.region_selection import PreparedRegionSelection
from hyperflare_recipes.components.selected_attention import PreparedSelectedAttention
from hyperflare_recipes.components.window_attention import PreparedWindowAttention
from hyperflare_recipes.components.sm89 import is_sm89
from hyperflare_recipes.components.weights import GroupedLinearWeights

from .compression import compress
from .dcp import SLICE_ROWS, write_dcp_kv
from .model import rotary_inverse


@dataclass(frozen=True)
class AttentionScratch:
    projected: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    partial: torch.Tensor
    output: torch.Tensor
    projected_output: torch.Tensor
    index_query: torch.Tensor
    index_key: torch.Tensor
    index_gate: torch.Tensor
    index_weight: torch.Tensor
    selected: torch.Tensor
    selected_tokens: torch.Tensor
    dcp_query: torch.Tensor | None = None
    dcp_partial: torch.Tensor | None = None
    dcp_lse: torch.Tensor | None = None

    @classmethod
    def allocate(cls, config, shard, tokens, context, device, *, requests=1, buffers=None, examples=None, dcp_size=1):
        a = config.attention(0)
        heads, groups = a.local(shard)
        ih = config.sparse["sparse_indexer_num_heads"] // config.sparse["num_provider_groups"]
        index_width = (groups * ih + 2) * 256 + groups * ih
        slice_rows = min(tokens, SLICE_ROWS) if dcp_size > 1 else 0
        gathered_heads = heads * dcp_size if dcp_size > 1 else 0
        if examples is not None:
            def decl(role, *shape, dtype=torch.bfloat16):
                nbytes = math.prod(shape) * dtype.itemsize
                key = ("bytes", role, device)
                backing = examples.get(key)
                if backing is None or backing.numel() < nbytes:
                    backing = examples[key] = torch.zeros(nbytes, dtype=torch.uint8, device=device)
                return backing[:nbytes].view(dtype).view(shape)

            selected_tokens = decl("a", tokens, groups, (config.sparse["topk"] + 1) * 8, dtype=torch.int32)
            projected_output = decl("a", tokens, config.hidden)
            projected = decl("b", tokens, (heads + 2 * groups) * a.dimension + heads + index_width)
            selected = decl("b", tokens, groups, config.sparse["topk"], dtype=torch.int32)
            partial = decl("c", tokens, config.hidden, dtype=torch.float32)
            output = partial if is_sm89(device) else decl("d", tokens, config.hidden, dtype=torch.float32)
            index_query = decl("c", tokens, groups, ih, 256, dtype=torch.float8_e4m3fn)
            key = decl("c", tokens, groups, a.dimension)
            value = decl("d", tokens, groups, a.dimension)
            index_key = decl("d", tokens, 256)
            query = decl("e", tokens, heads, a.dimension)
            index_gate = decl("e", tokens, 256)
            attended = decl("f", tokens, heads, a.dimension)
            index_weight = decl("f", tokens, groups, ih, dtype=torch.float32)
            # Disjoint role assignments across all 4 DCP2 ops:
            # gather_q (e -> c), attention (c, a -> d, e), combine (d, e -> f), head_gate (f, b -> f).
            dcp_query = decl("c", slice_rows, gathered_heads, a.dimension) if dcp_size > 1 else None
            dcp_partial = decl("d", slice_rows, gathered_heads, a.dimension) if dcp_size > 1 else None
            dcp_lse = decl("e", slice_rows, gathered_heads, dtype=torch.float32) if dcp_size > 1 else None
            return cls(projected, query, key, value, attended, partial, output, projected_output,
                index_query, index_key, index_gate, index_weight, selected, selected_tokens,
                dcp_query, dcp_partial, dcp_lse)

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)
        partial = zeros(tokens, config.hidden, dtype=torch.float32)
        output = partial if is_sm89(device) else zeros(tokens, config.hidden, dtype=torch.float32)
        dcp_query = zeros(slice_rows, gathered_heads, a.dimension) if dcp_size > 1 else None
        dcp_partial = zeros(slice_rows, gathered_heads, a.dimension) if dcp_size > 1 else None
        dcp_lse = zeros(slice_rows, gathered_heads, dtype=torch.float32) if dcp_size > 1 else None
        return cls(zeros(tokens, (heads + 2 * groups) * a.dimension + heads + index_width),
            zeros(tokens, heads, a.dimension), zeros(tokens, groups, a.dimension), zeros(tokens, groups, a.dimension),
            zeros(tokens, heads, a.dimension), partial,
            output, zeros(tokens, config.hidden),
            zeros(tokens, groups, ih, 256, dtype=torch.float8_e4m3fn), zeros(tokens, 256), zeros(tokens, 256),
            zeros(tokens, groups, ih, dtype=torch.float32),
            zeros(tokens, groups, config.sparse["topk"], dtype=torch.int32),
            zeros(tokens, groups, (config.sparse["topk"] + 1) * 8, dtype=torch.int32),
            dcp_query, dcp_partial, dcp_lse)

    def rows(self, tokens):
        return type(self)(*(
            None if getattr(self, field) is None
            else getattr(self, field)[:min(tokens, getattr(self, field).shape[0])]
            for field in self.__dataclass_fields__
        ))


class PreparedAttention(torch.nn.Module):
    def __init__(self, layer, weights, config, shard, source, scratch, metadata, pool, *, mode,
                 runtime, coordinator, session, name, workspace, first_position=0, proposal=None,
                 reduce_output=True, buffers=None, dcp=None):
        super().__init__()
        self.scratch, self.metadata, self.mode = scratch, metadata, mode
        self.geometry = a = config.attention(layer)
        self.first_position, self.proposal = first_position, proposal
        self.heads, self.groups = scratch.query.shape[1], scratch.key.shape[1]
        self.index_heads = scratch.index_weight.shape[2]
        self.dcp = dcp if (a.window < 0 and dcp is not None and dcp.shards.world > 1) else None
        self.gather_q = self.combine = self.head_gate = None
        self.slice_rows = 0
        self.is_functional = False
        self.retained = None
        if mode == "verify":
            shapes = (scratch.key, scratch.value) if a.window > 0 else (scratch.index_key, scratch.index_gate)
            self.retained = tuple(torch.zeros_like(x) if buffers is None else buffers.zeros(x.shape, x.dtype)
                                  for x in shapes)
        qkvg_width = (sum(weights.qkvg.widths) if isinstance(weights.qkvg, GroupedLinearWeights)
                      else weights.qkvg.shape[0] if isinstance(weights.qkvg, torch.Tensor)
                      else weights.qkvg.out_features)
        self.projected = scratch.projected.flatten()[:source.shape[0] * qkvg_width].view(
            source.shape[0], qkvg_width)
        self.projection = prepare_projection(source, weights.qkvg, self.projected, session=session,
            name=name + ".qkvg", workspace=workspace, staging=scratch.projected.flatten())
        heads, groups = self.heads, self.groups
        qkv_width = (heads + 2 * groups) * a.dimension
        idx_qkz_width = (groups * self.index_heads + 2) * 256 if a.window < 0 else 0
        gate_offset = qkv_width + idx_qkz_width
        self.gate = self.projected[:, gate_offset:gate_offset + heads]
        self.output_projection = prepare_projection(scratch.attended.flatten(1), weights.output,
            scratch.projected_output, session=session, name=name + ".output", workspace=workspace)
        self.bf16_reduce = bool(reduce_output and is_sm89(source.device))
        if reduce_output:
            if self.bf16_reduce:
                reduced_bf16 = (
                    scratch.output.reshape(-1)
                    .view(torch.bfloat16)[:scratch.projected_output.numel()]
                    .view_as(scratch.projected_output)
                )
                self.reduction = PreparedAllReduce(scratch.projected_output, reduced_bf16, runtime=runtime,
                    coordinator=coordinator, session=session, name=name + ".reduce")
            else:
                self.reduction = PreparedAllReduce(scratch.partial, scratch.output, runtime=runtime,
                    coordinator=coordinator, session=session, name=name + ".reduce")
        else:
            self.reduction = None
        scaling = config.text.get("rope_scaling") if a.window < 0 else None
        self.inverse = rotary_inverse(a.rotary, a.theta, scaling, source.device)
        self.key, self.value = pool.cache(layer, "key"), pool.cache(layer, "value")
        self.prepare_qkv = PreparedQKNormRoPE(self.projected, weights.q_norm, weights.k_norm,
            self.inverse, metadata, scratch.query, scratch.key, value=scratch.value,
            key_cache=self.key if a.window < 0 and self.dcp is None else None,
            value_cache=self.value if a.window < 0 and self.dcp is None else None,
            epsilon=config.text["rms_norm_eps"], session=session, name=name + ".qk_norm_rope")
        self.indexer = a.window < 0
        if a.window < 0:
            self.index_inverse = rotary_inverse(config.sparse["sparse_indexer_rope_dim"], a.theta, scaling, source.device)
            self.prepare_index = PreparedQKNormRoPE(self.projected[:, qkv_width:gate_offset], weights.indexer["q_norm"],
                weights.indexer["k_norm"], self.index_inverse, metadata,
                scratch.index_query.flatten(1, 2), scratch.index_key[:, None], bias=weights.indexer["k_bias"],
                epsilon=config.text["rms_norm_eps"], session=session, name=name + ".index_norm_rope")
            self.summaries = pool.cache(layer, "index")
            self.pending_key, self.pending_gate = pool.cache(layer, "pending_key"), pool.cache(layer, "pending_gate")
            self.selection = PreparedRegionSelection(scratch.index_query, scratch.index_weight, self.summaries,
                metadata, scratch.selected, ratio=8, session=session, workspace=workspace, name=name + ".selection", buffers=buffers)
            if self.dcp is not None:
                if scratch.dcp_query is None or scratch.dcp_partial is None or scratch.dcp_lse is None:
                    raise ValueError("DCP2 attention requires AttentionScratch allocated with dcp_size > 1")
                rows = source.shape[0]
                self.slice_rows = rows if rows <= SLICE_ROWS else math.gcd(rows, SLICE_ROWS)
                gathered_heads = heads * self.dcp.shards.world
                dcp_query = scratch.dcp_query[:self.slice_rows]
                dcp_partial = scratch.dcp_partial[:self.slice_rows]
                dcp_lse = scratch.dcp_lse[:self.slice_rows]
                self.gather_q = PreparedAllGather(
                    scratch.query[:self.slice_rows].reshape(self.slice_rows, heads * a.dimension),
                    dcp_query.reshape(self.slice_rows, gathered_heads * a.dimension),
                    runtime=self.dcp.heads, session=session, coordinator=self.dcp.coordinator,
                    name=name + ".gather_q")
                self.attention = PreparedSelectedAttention(
                    dcp_query, self.key, self.value, metadata.page_table,
                    metadata.requests[:self.slice_rows], metadata.positions[:self.slice_rows],
                    scratch.selected_tokens[:self.slice_rows], dcp_partial,
                    output_lse=dcp_lse, output_gate=None,
                    session=session, workspace=workspace, name=name + ".attention")
                self.combine = PreparedLseReduceScatter(
                    dcp_partial, dcp_lse, scratch.attended[:self.slice_rows],
                    runtime=self.dcp.heads, session=session, coordinator=self.dcp.coordinator,
                    name=name + ".combine")
                self.head_gate = PreparedHeadGate(
                    scratch.attended[:self.slice_rows], self.gate[:self.slice_rows],
                    session=session, name=name + ".head_gate")
            else:
                self.attention = PreparedSelectedAttention(scratch.query, self.key, self.value, metadata.page_table,
                    metadata.requests, metadata.positions, scratch.selected_tokens, scratch.attended, output_gate=self.gate,
                    session=session, workspace=workspace, name=name + ".attention")
        else:
            self.attention = PreparedWindowAttention(scratch.query, scratch.key, scratch.value, self.key, self.value,
                metadata, scratch.attended, first_position=first_position,
                proposal=proposal, output_gate=self.gate, session=session, workspace=workspace, name=name + ".attention")

    def _dcp_selection(self, selected_regions, positions):
        owner = self.dcp.shards.index.to(torch.int32)
        world = self.dcp.shards.world
        current = torch.where(positions >= 0, positions // 8, -1).to(torch.int32)
        regions = torch.cat((selected_regions, current[:, None, None].expand(-1, self.groups, 1)), -1)
        if world == 2:
            owned = (regions >= 0) & ((regions & 1) == owner)
            local_regions = torch.where(owned, regions >> 1, -1)
        else:
            owned = (regions >= 0) & ((regions % world) == owner)
            local_regions = torch.where(owned, regions // world, -1)
        selected = local_regions[..., None] * 8 + torch.arange(8, dtype=torch.int32, device=regions.device)
        selected_tokens = torch.where(local_regions[..., None] >= 0, selected, -1).to(torch.int32).flatten(2)
        local_positions = self.dcp.shards.local_tokens(positions + 1) - 1
        return selected_tokens, local_positions

    def functional(self, *, session):
        if not self.is_functional:
            self.projection.functional(session=session)
            self.output_projection.functional(session=session)
            if self.reduction is not None:
                self.reduction.functional(session=session)
            self.prepare_qkv.functional(session=session)
            if self.indexer:
                self.prepare_index.functional(session=session)
                self.selection.functional(session=session)
            if self.dcp is not None:
                self.gather_q.functional(session=session)
                self.combine.functional(session=session)
                self.head_gate.functional(session=session)
            self.attention.functional(session=session)
            self.scratch = self.metadata = self.projected = self.gate = self.retained = None
            self.is_functional = True
        return self

    def forward(self, hidden, metadata=None, *, cache_only=False, proposal=None):
        if self.is_functional:
            m, a = metadata, self.geometry
            projected = self.projection(hidden)
            q_width, k_width = self.heads * a.dimension, self.groups * a.dimension
            qkv_width = q_width + 2 * k_width
            ih_total = self.groups * self.index_heads
            gate_offset = qkv_width + ((ih_total + 2) * 256 if self.indexer else 0)
            gate = projected[:, gate_offset:gate_offset + self.heads]
            query, key, value = self.prepare_qkv(projected, m)
            if cache_only:
                if proposal is None:
                    commit_gated(key.flatten(1), value.flatten(1), self.key, self.value, m, m.lengths)
                else:
                    p_key, p_value, step = proposal
                    p_key[:, step].copy_(key)
                    p_value[:, step].copy_(value)
                return None, None
            if self.indexer:
                index = projected[:, qkv_width:gate_offset]
                _, _, iz = index.split((ih_total * 256, 256, 256), -1)
                iw = projected[:, gate_offset + self.heads:gate_offset + self.heads + ih_total]
                index_query, index_key_3d, _ = self.prepare_index(index, m)
                index_query = index_query.view(-1, self.groups, self.index_heads, 256)
                index_key = index_key_3d[:, 0]
                index_gate = iz.contiguous()
                index_weight = iw.reshape(-1, self.groups, self.index_heads).float() * (self.index_heads ** -.5)
                if self.dcp is not None:
                    write_dcp_kv(key, value, self.key, self.value, m.requests, m.positions, m.page_table,
                                 self.dcp.shards.index, world=self.dcp.shards.world)
                    compress(index_key, index_gate, self.pending_key, self.pending_gate, m, self.summaries,
                             logical_page_tokens=self.dcp.shards.page_tokens,
                             dcp_rank=self.dcp.shards.index if self.dcp.shard_index else None,
                             dcp_world=self.dcp.shards.world if self.dcp.shard_index else 1)
                    selected_regions = self.selection(index_query, index_weight, m)
                    selected_tokens, local_positions = self._dcp_selection(selected_regions, m.positions)
                    rows = query.shape[0]
                    gathered_heads = self.heads * self.dcp.shards.world
                    chunks = []
                    for start in range(0, rows, self.slice_rows):
                        end = start + self.slice_rows
                        deps = (chunks[-1],) if chunks else ()
                        q_all = self.gather_q(
                            query[start:end].reshape(self.slice_rows, -1), dependencies=deps
                        ).view(self.slice_rows, gathered_heads, a.dimension)
                        partial, lse = self.attention(
                            q_all, m.page_table, m.requests[start:end],
                            local_positions[start:end], selected_tokens[start:end])
                        combined = self.combine(partial, lse)
                        combined = self.head_gate(combined, gate[start:end])
                        chunks.append(combined)
                    attended = chunks[0] if len(chunks) == 1 else torch.cat(chunks, 0)
                else:
                    compress(index_key, index_gate, self.pending_key, self.pending_gate, m, self.summaries)
                    selected_regions = self.selection(index_query, index_weight, m)
                    regions = torch.cat((selected_regions, (m.positions // 8).to(torch.int32)[:, None, None].expand(-1, self.groups, 1)), -1)
                    selected = regions[..., None] * 8 + torch.arange(8, dtype=torch.int32, device=regions.device)
                    selected_tokens = torch.where(regions[..., None] >= 0, selected, -1).to(torch.int32).flatten(2)
                    attended = self.attention(query, m.page_table, m.requests, m.positions, selected_tokens, output_gate=gate)
                record = (index_key, index_gate)
            else:
                attended = self.attention(query, key, value, m, output_gate=gate, proposal=proposal)
                record = (key, value)
            if self.mode != "verify" and proposal is None:
                self.commit(m.lengths, record, m)
                record = None
            out = self.output_projection(attended.flatten(1))
            if self.reduction is None:
                return out, record
            if self.bf16_reduce:
                return self.reduction(out), record
            return self.reduction(out.float()).bfloat16(), record
        s, m, a = self.scratch, self.metadata, self.geometry
        projected = self.projection(hidden)
        q_width, k_width = s.query.shape[1] * a.dimension, s.key.shape[1] * a.dimension
        qkv_width = q_width + 2 * k_width
        self.prepare_qkv()
        if cache_only:
            if self.proposal is None:
                commit_gated(s.key.flatten(1), s.value.flatten(1), self.key, self.value, m, m.lengths)
            else:
                key, value, step = self.proposal
                key[:, step].copy_(s.key)
                value[:, step].copy_(s.value)
            return None
        if self.indexer:
            index_heads = s.index_weight.shape[1] * s.index_weight.shape[2]
            gate_offset = qkv_width + (index_heads + 2) * 256
            index = projected[:, qkv_width:gate_offset]
            _, _, iz = index.split((index_heads * 256, 256, 256), -1)
            iw = projected[:, gate_offset + s.query.shape[1]:gate_offset + s.query.shape[1] + index_heads]
            self.prepare_index()
            s.index_gate.copy_(iz)
            s.index_weight.copy_(iw.reshape(s.index_weight.shape).float() * (s.index_weight.shape[2] ** -.5))
            if self.dcp is not None:
                write_dcp_kv(s.key, s.value, self.key, self.value, m.requests, m.positions, m.page_table,
                             self.dcp.shards.index, world=self.dcp.shards.world)
                compress(s.index_key, s.index_gate, self.pending_key, self.pending_gate, m, self.summaries,
                         logical_page_tokens=self.dcp.shards.page_tokens,
                         dcp_rank=self.dcp.shards.index if self.dcp.shard_index else None,
                         dcp_world=self.dcp.shards.world if self.dcp.shard_index else 1)
                self.selection()
                selected_tokens, local_positions = self._dcp_selection(s.selected, m.positions)
                rows = s.query.shape[0]
                gathered_heads = self.heads * self.dcp.shards.world
                chunks = []
                for start in range(0, rows, self.slice_rows):
                    end = start + self.slice_rows
                    deps = (chunks[-1],) if chunks else ()
                    q_all = self.gather_q(
                        s.query[start:end].reshape(self.slice_rows, -1), dependencies=deps
                    ).view(self.slice_rows, gathered_heads, a.dimension)
                    partial, lse = self.attention(
                        q_all, m.page_table, m.requests[start:end],
                        local_positions[start:end], selected_tokens[start:end])
                    combined = self.combine(partial, lse)
                    combined = self.head_gate(combined, self.gate[start:end])
                    chunks.append(combined if rows == self.slice_rows else combined.clone())
                if rows > self.slice_rows:
                    s.attended.copy_(torch.cat(chunks, 0))
            else:
                compress(s.index_key, s.index_gate, self.pending_key, self.pending_gate, m, self.summaries)
                self.selection()
                regions = torch.cat((s.selected, (m.positions // 8)[:, None, None].expand(-1, s.selected.shape[1], 1)), -1)
                selected = regions[..., None] * 8 + torch.arange(8, device=regions.device)
                s.selected_tokens.copy_(torch.where(regions[..., None] >= 0, selected, -1).flatten(2))
                self.attention()
        else:
            self.attention()
        if self.retained is not None:
            values = (s.key, s.value) if a.window > 0 else (s.index_key, s.index_gate)
            for destination, value in zip(self.retained, values, strict=True):
                destination.copy_(value)
        elif self.proposal is None:
            self.commit(m.lengths)
        projected = self.output_projection(s.attended.flatten(1))
        if self.reduction is None:
            return projected
        if self.bf16_reduce:
            return self.reduction(projected)
        s.partial.copy_(projected)
        return self.reduction(s.partial).bfloat16()

    def commit(self, counts, record=None, metadata=None):
        if record is not None:
            if self.geometry.window > 0:
                key, value = record
                commit_gated(key.flatten(1), value.flatten(1), self.key, self.value, metadata, counts)
            else:
                key, gate = record
                commit_gated(key, gate, self.pending_key, self.pending_gate, metadata, counts)
            return
        s = self.scratch
        if self.geometry.window > 0:
            key, value = (s.key, s.value) if self.retained is None else self.retained
            commit_gated(key.flatten(1), value.flatten(1), self.key, self.value, self.metadata, counts)
        else:
            key, gate = (s.index_key, s.index_gate) if self.retained is None else self.retained
            commit_gated(key, gate, self.pending_key, self.pending_gate, self.metadata, counts)

    def scratch_tensors(self):
        temporary = ((self.selection.requests, self.selection.positions, self.selection.lengths)
                     if self.indexer else self.attention.scratch_tensors())
        return self.retained, temporary
