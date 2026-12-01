# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared perception encoder with canonical transformer blocks and strided convolutions."""

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.step3p7.modeling_step3p7 import Step3p7VisionEncoderLayer

from ignition.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention

PATCH_CAPACITIES = (4096, 8192, 16384, 32768, 65536)
VISION_CHUNK = 16384
SECOND_CHUNK = 4096
FEATURES = PATCH_CAPACITIES[-1] // 16
MAX_VIEWS = (PATCH_CAPACITIES[-1] - 2704) // 1296 + 1


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_downsample1_indices: torch.Tensor
    vision_downsample2_indices: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device):
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)
        n = PATCH_CAPACITIES[-1]
        return cls(zeros((n, 588), torch.float32), zeros((n, 2), torch.int64),
            zeros((n, 4), torch.int64), zeros((n, 4), torch.float32), zeros((n // 4, 9)), zeros((n // 16, 9)),
            zeros(MAX_VIEWS + 1), zeros(1), zeros(1), zeros(1) - 1, zeros(1, torch.int64), zeros(1))

    def buffers(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    hidden: torch.Tensor
    normalized: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    projected: torch.Tensor
    reduced: torch.Tensor
    mlp_up: torch.Tensor
    activated: torch.Tensor
    first_input: torch.Tensor
    first_output: torch.Tensor
    second_input: torch.Tensor
    second_output: torch.Tensor
    second_reduced: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches, shard, device, *, buffers=None, examples=None, first_input=None):
        world = shard.world_size
        heads = 16 // world
        if examples is not None:
            def decl(role, *shape):
                elements = math.prod(shape)
                nbytes = elements * 2
                key = ("bytes", role, device)
                backing = examples.get(key)
                if backing is None or backing.numel() < nbytes:
                    backing = examples[key] = torch.zeros(nbytes, dtype=torch.uint8, device=device)
                return backing[:nbytes].view(torch.bfloat16).view(shape)

            row_chunk = min(patches, VISION_CHUNK)
            first_rows = min(patches // 4, 4096)
            second_rows = min(patches // 16, SECOND_CHUNK)
            first_in = decl("a", first_rows, 1536 * 9) if first_input is None else first_input
            # Allocate largest tensors per role first so every Vision op has disjoint inputs/outputs.
            normalized = decl("a", row_chunk, 1536)
            projected = decl("a", row_chunk, 1536)
            pixels = decl("a", row_chunk, 588)
            second_reduced = decl("a", second_rows, 6144)
            second_input = decl("a", second_rows, 3072 // world * 9)
            query = decl("a", patches, heads, 96)

            hidden = decl("b", row_chunk, 1536)
            reduced = decl("b", row_chunk, 1536)
            mlp_up = decl("b", row_chunk, 8960 // world)
            activated = decl("b", row_chunk, 8960 // world)
            qkv = decl("b", row_chunk, 3 * heads * 96)
            second_output = decl("b", second_rows, 6144)
            key = decl("b", patches, heads, 96)
            first_output = decl("b", patches // 4, 3072 // world)
            output = decl("b", second_rows, 4096 // world)

            value = decl("c", patches, heads, 96)
            attended = decl("f", patches, heads, 96)
            return cls(pixels, hidden, normalized, qkv, query, key, value, attended, projected,
                       reduced, mlp_up, activated, first_in, first_output, second_input,
                       second_output, second_reduced, output)

        def zeros(cursor, *shape):
            return (torch.zeros(shape, dtype=torch.bfloat16, device=device) if cursor is None
                    else cursor.zeros(shape, torch.bfloat16))
        hidden = zeros(buffers, patches, 1536)
        if buffers is not None:
            patch_stage, block_stage, merger = (buffers.fork() for _ in range(3))
            # Allocate largest sequential tensors first so smaller stages pack into
            # existing GraphBufferPool chunks without fragmentation.
            first_input = zeros(merger, patches // 4, 1536 * 9)
            projected = zeros(block_stage, patches, 1536)
            norm_stage, reduce_stage = block_stage.fork(), block_stage.fork()
            normalized = zeros(norm_stage, patches, 1536)
            attention, feedforward = norm_stage.fork(), norm_stage.fork()
            mlp_up, activated = (zeros(feedforward, patches, 8960 // world) for _ in range(2))
            qkv = zeros(attention, patches, 3 * heads * 96)
            query, key, value, attended = (zeros(attention, patches, heads, 96) for _ in range(4))
            norm_stage.join(attention, feedforward)
            reduced = zeros(reduce_stage, patches, 1536)
            block_stage.join(norm_stage, reduce_stage)
            first_output = zeros(merger, patches // 4, 3072 // world)
            second_input = zeros(merger, patches // 16, 3072 // world * 9)
            second_output, second_reduced = (zeros(merger, patches // 16, 6144) for _ in range(2))
            output = zeros(merger, patches // 16, 4096 // world)
            pixels = zeros(patch_stage, patches, 588)
            buffers.join(patch_stage, block_stage, merger)
        else:
            pixels = zeros(None, patches, 588)
            normalized, projected, reduced = (zeros(None, patches, 1536) for _ in range(3))
            mlp_up, activated = (zeros(None, patches, 8960 // world) for _ in range(2))
            qkv = zeros(None, patches, 3 * heads * 96)
            query, key, value, attended = (zeros(None, patches, heads, 96) for _ in range(4))
            first_input = zeros(None, patches // 4, 1536 * 9)
            first_output = zeros(None, patches // 4, 3072 // world)
            second_input = zeros(None, patches // 16, 3072 // world * 9)
            second_output, second_reduced = (zeros(None, patches // 16, 6144) for _ in range(2))
            output = zeros(None, patches // 16, 4096 // world)
        return cls(pixels, hidden, normalized, qkv, query, key, value, attended, projected,
                   reduced, mlp_up, activated, first_input, first_output, second_input,
                   second_output, second_reduced, output)

    def rows(self, patches):
        def slice_tensor(name):
            tensor = getattr(self, name)
            if name in ("patches", "hidden", "normalized", "qkv", "projected", "reduced", "mlp_up", "activated"):
                return tensor[:min(patches, tensor.shape[0])]
            if name == "first_input":
                return tensor[:min(patches // 4, tensor.shape[0])]
            if name in ("second_input", "second_output", "second_reduced", "output"):
                return tensor[:min(patches // 16, tensor.shape[0])]
            divisor = 4 if name.startswith("first_") else 16 if name.startswith("second_") or name == "output" else 1
            return tensor[:patches // divisor]
        return type(self)(*(slice_tensor(name) for name in self.__dataclass_fields__))


def layer_norm(weights):
    weight, bias = weights
    module = nn.LayerNorm(weight.numel(), eps=1e-5, device="meta", dtype=weight.dtype)
    module.weight, module.bias = nn.Parameter(weight, requires_grad=False), nn.Parameter(bias, requires_grad=False)
    return module


def rotate(source, cosine, sine):
    pairs = source.unflatten(-1, (-1, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), -1).flatten(-2)
    return source * cosine + rotated * sine


def _interpolate_position(table, indices, weights):
    return (
        table[indices[:, 0]].float() * weights[:, 0:1]
        + table[indices[:, 1]].float() * weights[:, 1:2]
        + table[indices[:, 2]].float() * weights[:, 2:3]
        + table[indices[:, 3]].float() * weights[:, 3:4]
    ).bfloat16()


class VisionAttention(nn.Module):
    def __init__(self, weights, scratch, cu, *, runtime, coordinator, session, workspace, name):
        super().__init__()
        self.heads = scratch.query.shape[1]
        self.chunk = min(scratch.query.shape[0], VISION_CHUNK)
        self.qkv = prepare_projection(scratch.normalized[:self.chunk], weights["qkv"][0], scratch.qkv[:self.chunk],
                                      session=session, name=name + ".qkv", workspace=workspace).functional(session=session)
        self.qkv_bias = weights["qkv"][1]
        self.attention = PreparedVarlenAttention(scratch.query, scratch.key, scratch.value, cu, scratch.attended, max_seqlen=2704,
                                                 session=session, workspace=workspace, name=name + ".attention").functional(session=session)
        self.output = UnquantizedProjection(scratch.attended[:self.chunk].flatten(1), weights["output"][0],
                                            scratch.projected[:self.chunk],
                                            session=session, name=name + ".output").functional(session=session)
        self.reduction = PreparedAllReduce(scratch.projected[:self.chunk], scratch.reduced[:self.chunk],
                                           runtime=runtime, coordinator=coordinator,
                                           session=session, name=name + ".reduce").functional(session=session)
        self.bias = weights["output"][1]

    def forward(self, hidden_states, *, attention_mask=None, position_embeddings=None, **kwargs):
        n = hidden_states.shape[0]
        cosine, sine = position_embeddings
        if n <= self.chunk:
            q, k, v = (self.qkv(hidden_states) + self.qkv_bias).chunk(3, -1)
            shape = (n, self.heads, 96)
            query = rotate(q.view(shape), cosine, sine).contiguous()
            key = rotate(k.view(shape), cosine, sine).contiguous()
            value = v.view(shape).contiguous()
            attended = self.attention(query, key, value, attention_mask)
            return self.reduction(self.output(attended.flatten(1))) + self.bias, None
        qs, ks, vs = [], [], []
        for start in range(0, n, self.chunk):
            end = start + self.chunk
            q, k, v = (self.qkv(hidden_states[start:end]) + self.qkv_bias).chunk(3, -1)
            shape = (end - start, self.heads, 96)
            qs.append(rotate(q.view(shape), cosine[start:end], sine[start:end]))
            ks.append(rotate(k.view(shape), cosine[start:end], sine[start:end]))
            vs.append(v.view(shape))
        attended = self.attention(
            torch.cat(qs, dim=0).contiguous(),
            torch.cat(ks, dim=0).contiguous(),
            torch.cat(vs, dim=0).contiguous(),
            attention_mask,
        )
        parts = [
            self.reduction(self.output(attended[start:start + self.chunk].flatten(1))) + self.bias
            for start in range(0, n, self.chunk)
        ]
        return torch.cat(parts, dim=0), None


class VisionMLP(nn.Module):
    def __init__(self, weights, scratch, *, runtime, coordinator, session, workspace, name):
        super().__init__()
        self.chunk = min(scratch.query.shape[0], VISION_CHUNK)
        self.up = prepare_projection(scratch.normalized[:self.chunk], weights["up"][0], scratch.mlp_up[:self.chunk],
                                     session=session, name=name + ".up", workspace=workspace).functional(session=session)
        self.up_bias = weights["up"][1]
        self.down = prepare_projection(scratch.activated[:self.chunk], weights["down"][0], scratch.projected[:self.chunk],
                                       session=session, name=name + ".down", workspace=workspace).functional(session=session)
        self.reduction = PreparedAllReduce(scratch.projected[:self.chunk], scratch.reduced[:self.chunk],
                                           runtime=runtime, coordinator=coordinator,
                                           session=session, name=name + ".reduce").functional(session=session)
        self.bias, self.activation = weights["down"][1], ACT2FN["quick_gelu"]

    def forward(self, hidden_states):
        n = hidden_states.shape[0]
        if n <= self.chunk:
            activated = self.activation(self.up(hidden_states) + self.up_bias)
            return self.reduction(self.down(activated)) + self.bias
        parts = []
        for start in range(0, n, self.chunk):
            end = start + self.chunk
            activated = self.activation(self.up(hidden_states[start:end]) + self.up_bias)
            parts.append(self.reduction(self.down(activated)) + self.bias)
        return torch.cat(parts, dim=0)


@triton.jit
def _gather_neighborhood(Source, Indices, Output, CHANNELS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    neighbor = tl.load(Indices + row * 9 + column % 9, column < CHANNELS * 9, other=-1)
    value = tl.load(Source + neighbor * CHANNELS + column // 9,
                    (column < CHANNELS * 9) & (neighbor >= 0), other=0)
    tl.store(Output + row * CHANNELS * 9 + column, value, column < CHANNELS * 9)


def neighborhood(source, indices, output):
    torch.library.wrap_triton(_gather_neighborhood)[(output.shape[0], triton.cdiv(output.shape[1], 256))](
        source, indices, output, source.shape[1], 256)


class PreparedVision:
    def __init__(self, weights, scratch, inputs, *, runtime, coordinator, session, workspace, name):
        self.weights, self.inputs = weights, inputs
        s = scratch
        n, device = s.query.shape[0], s.query.device
        self.patch_capacity = n
        self.row_chunk = min(n, VISION_CHUNK)
        self.first_width = s.first_output.shape[1]
        self.out_width = s.output.shape[1]
        cu = torch.zeros((MAX_VIEWS + 1,), dtype=torch.int32, device=device)
        self.inverse = 10000 ** (-torch.arange(0, 48, 2, dtype=torch.float32, device=device) / 48)
        self.patch = UnquantizedProjection(s.patches[:self.row_chunk], weights.patch, s.hidden[:self.row_chunk],
                                           session=session, name=name + ".patch").functional(session=session)
        self.norm = layer_norm(weights.norm)
        self.blocks = []
        common = {"runtime": runtime, "coordinator": coordinator, "session": session}
        for i, w in enumerate(weights.layers):
            block = Step3p7VisionEncoderLayer.__new__(Step3p7VisionEncoderLayer)
            nn.Module.__init__(block)
            block.layernorm_before, block.layernorm_after = layer_norm(w["norm1"]), layer_norm(w["norm2"])
            block.lambda_1, block.lambda_2 = (nn.Parameter(w[key], requires_grad=False) for key in ("scale1", "scale2"))
            block.self_attn = VisionAttention(w, s, cu, workspace=workspace, name=f"{name}.{i}.attention", **common)
            block.mlp = VisionMLP(w, s, workspace=workspace, name=f"{name}.{i}.mlp", **common)
            self.blocks.append(block)
        self.first_chunk = min(n // 4, 4096)
        self.first = prepare_projection(s.first_input[:self.first_chunk], weights.first[0], s.first_output[:self.first_chunk],
                                        session=session, name=name + ".downsample1", workspace=workspace).functional(session=session)
        self.first_bias = weights.first[1]
        self.second_chunk = min(n // 16, SECOND_CHUNK)
        self.second = prepare_projection(s.second_input[:self.second_chunk], weights.second[0],
                                         s.second_output[:self.second_chunk],
                                         session=session, name=name + ".downsample2", workspace=workspace).functional(session=session)
        self.reduce_second = PreparedAllReduce(s.second_output[:self.second_chunk], s.second_reduced[:self.second_chunk],
                                               name=name + ".downsample_reduce", **common).functional(session=session)
        self.projector = prepare_projection(s.second_reduced[:self.second_chunk], weights.projector,
                                            s.output[:self.second_chunk],
                                            session=session, name=name + ".projector", workspace=workspace).functional(session=session)

    def __call__(self, patches, positions, interpolation_indices, interpolation_weights,
                 first_indices, second_indices, cu):
        w = self.weights
        n, chunk = self.patch_capacity, self.row_chunk
        if n <= chunk:
            patched = self.patch(patches) + _interpolate_position(w.position, interpolation_indices, interpolation_weights)
            hidden = self.norm(patched)
            del patched
        else:
            hidden = torch.empty((n, 1536), dtype=torch.bfloat16, device=patches.device)
            for start in range(0, n, chunk):
                end = start + chunk
                patched = (self.patch(patches[start:end])
                           + _interpolate_position(w.position, interpolation_indices[start:end], interpolation_weights[start:end]))
                hidden[start:end].copy_(self.norm(patched))
                del patched
        angles = (positions.flip(-1).float()[..., None] * self.inverse).repeat_interleave(2, -1).flatten(1).bfloat16()[:, None]
        cosine, sine = angles.cos(), angles.sin()
        del angles
        heads = self.blocks[0].self_attn.heads
        if n <= chunk:
            for block in self.blocks:
                attn, mlp = block.self_attn, block.mlp
                q, k, v = (attn.qkv(block.layernorm_before(hidden)) + attn.qkv_bias).chunk(3, -1)
                shape = (n, heads, 96)
                query = rotate(q.view(shape), cosine, sine).contiguous()
                key = rotate(k.view(shape), cosine, sine).contiguous()
                value = v.view(shape).contiguous()
                del q, k, v
                attended = attn.attention(query, key, value, cu)
                del query, key, value
                attn_out = (attn.reduction(attn.output(attended.flatten(1))) + attn.bias) * block.lambda_1
                del attended
                hidden = hidden + attn_out
                del attn_out
                activated = mlp.activation(mlp.up(block.layernorm_after(hidden)) + mlp.up_bias)
                mlp_out = (mlp.reduction(mlp.down(activated)) + mlp.bias) * block.lambda_2
                del activated
                hidden = hidden + mlp_out
                del mlp_out
        else:
            for block in self.blocks:
                attn, mlp = block.self_attn, block.mlp
                q_buf = torch.empty((n, heads, 96), dtype=hidden.dtype, device=hidden.device)
                k_buf = torch.empty((n, heads, 96), dtype=hidden.dtype, device=hidden.device)
                v_buf = torch.empty((n, heads, 96), dtype=hidden.dtype, device=hidden.device)
                for start in range(0, n, chunk):
                    end = start + chunk
                    q, k, v = (attn.qkv(block.layernorm_before(hidden[start:end])) + attn.qkv_bias).chunk(3, -1)
                    shape = (end - start, heads, 96)
                    q_buf[start:end].copy_(rotate(q.view(shape), cosine[start:end], sine[start:end]))
                    k_buf[start:end].copy_(rotate(k.view(shape), cosine[start:end], sine[start:end]))
                    v_buf[start:end].copy_(v.view(shape))
                    del q, k, v
                attended = attn.attention(q_buf, k_buf, v_buf, cu)
                del q_buf, k_buf, v_buf
                for start in range(0, n, chunk):
                    end = start + chunk
                    attn_out = (attn.reduction(attn.output(attended[start:end].flatten(1))) + attn.bias) * block.lambda_1
                    hidden[start:end].add_(attn_out)
                    del attn_out
                del attended
                for start in range(0, n, chunk):
                    end = start + chunk
                    activated = mlp.activation(mlp.up(block.layernorm_after(hidden[start:end])) + mlp.up_bias)
                    mlp_out = (mlp.reduction(mlp.down(activated)) + mlp.bias) * block.lambda_2
                    del activated
                    hidden[start:end].add_(mlp_out)
                    del mlp_out
        del cosine, sine
        hidden = hidden.contiguous()
        first_rows = n // 4
        if first_rows <= self.first_chunk:
            first_input = torch.empty((first_rows, 1536 * 9), dtype=hidden.dtype, device=hidden.device)
            neighborhood(hidden, first_indices, first_input)
            first_output = self.first(first_input) + self.first_bias
        else:
            first_input = torch.empty((self.first_chunk, 1536 * 9), dtype=hidden.dtype, device=hidden.device)
            first_output = torch.empty((first_rows, self.first_width), dtype=hidden.dtype, device=hidden.device)
            for start in range(0, first_rows, self.first_chunk):
                end = start + self.first_chunk
                neighborhood(hidden, first_indices[start:end], first_input)
                first_output[start:end].copy_(self.first(first_input) + self.first_bias)
            del first_input
        del hidden
        second_rows = n // 16
        if second_rows <= self.second_chunk:
            second_input = torch.empty((second_rows, self.first_width * 9),
                                       dtype=first_output.dtype, device=first_output.device)
            neighborhood(first_output, second_indices, second_input)
            reduced = self.reduce_second(self.second(second_input)) + w.second[1]
            return self.projector(reduced)
        second_input = torch.empty((self.second_chunk, self.first_width * 9),
                                   dtype=first_output.dtype, device=first_output.device)
        projected_out = torch.empty((second_rows, self.out_width), dtype=first_output.dtype, device=first_output.device)
        for start in range(0, second_rows, self.second_chunk):
            end = start + self.second_chunk
            neighborhood(first_output, second_indices[start:end], second_input)
            reduced = self.reduce_second(self.second(second_input)) + w.second[1]
            projected_out[start:end].copy_(self.projector(reduced))
        return projected_out
