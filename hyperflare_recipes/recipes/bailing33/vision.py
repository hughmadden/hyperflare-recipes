# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-Flash 27-layer qwen3_moe_vit + linear_proj vision encoder (VISION ALWAYS ON)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer

from .config import Bailing33Config

VISION_DEPTH = 27
VISION_HIDDEN = 1152
VISION_INTERMEDIATE = 4304
VISION_HEADS = 16
VISION_HEAD_DIM = VISION_HIDDEN // VISION_HEADS  # 72
VISION_PATCH_FEATURES = 3 * 2 * 16 * 16  # 1536
VISION_MERGER_WIDTH = VISION_HIDDEN * 4  # 4608
VISION_POS_EMBEDDINGS = 2304  # 48 x 48
MAX_VISION_PATCHES = 16384
TEXT_HIDDEN = 4096


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_vision_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D vision RoPE to ``[patches, heads, head_dim]`` query and key tensors."""
    q_f32 = query.float()
    k_f32 = key.float()
    c = cos.unsqueeze(1).float()
    s = sin.unsqueeze(1).float()
    q_out = (q_f32 * c + _rotate_half(q_f32) * s).to(query.dtype)
    k_out = (k_f32 * c + _rotate_half(k_f32) * s).to(key.dtype)
    return q_out, k_out


def build_vision_rotary_embeddings(
    position_ids: torch.Tensor,
    *,
    head_dim: int = VISION_HEAD_DIM,
    theta: float = 10_000.0,
    inv_freq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 2D vision RoPE ``(cos, sin)`` of shape ``[patches, head_dim]`` from ``[patches, 2]`` IDs.

    Pass precomputed persistent ``inv_freq`` during CUDA graph capture to avoid dynamic allocations.
    """
    rotary_dim = head_dim // 2  # 36 -> 18 freqs per spatial axis
    if inv_freq is None:
        device = position_ids.device
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
        )
    pos = position_ids.clamp_min(0).to(torch.float32)  # [patches, 2]
    freqs_h = pos[:, 0:1] * inv_freq.unsqueeze(0)  # [patches, 18]
    freqs_w = pos[:, 1:2] * inv_freq.unsqueeze(0)  # [patches, 18]
    freqs = torch.cat((freqs_h, freqs_w), dim=-1)  # [patches, 36]
    emb = torch.cat((freqs, freqs), dim=-1)  # [patches, 72]
    return emb.cos(), emb.sin()


@dataclass(frozen=True)
class VisionMetadata:
    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, images: int, device) -> VisionMetadata:
        if patches <= 0 or patches % 4 or images <= 0:
            raise ValueError("Ling-3.3-Flash vision requires positive images and patch capacity divisible by 4")

        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            interpolation_indices=zeros((patches, 4), torch.int64),
            interpolation_weights=zeros((patches, 4), torch.float32),
            position_ids=zeros((patches, 2), torch.int64),
            cu_seqlens=zeros((images + 1,), torch.int32),
            num_patches=zeros((1,), torch.int32),
        )


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    hidden: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attention: torch.Tensor
    projected: torch.Tensor
    intermediate: torch.Tensor
    merged: torch.Tensor
    linear_proj_hidden: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, device) -> VisionScratch:
        if patches <= 0 or patches % 4:
            raise ValueError("Ling-3.3-Flash vision patch capacity must be positive and divisible by 4")

        def zeros(*shape):
            return torch.zeros(shape, device=device, dtype=torch.bfloat16)

        return cls(
            patches=zeros(patches, VISION_PATCH_FEATURES),
            hidden=zeros(patches, VISION_HIDDEN),
            qkv=zeros(patches, 3 * VISION_HIDDEN),
            query=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            key=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            value=zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            attention=zeros(patches, VISION_HIDDEN),
            projected=zeros(patches, VISION_HIDDEN),
            intermediate=zeros(patches, VISION_INTERMEDIATE),
            merged=zeros(patches // 4, VISION_MERGER_WIDTH),
            linear_proj_hidden=zeros(patches // 4, TEXT_HIDDEN),
            output=zeros(patches // 4, TEXT_HIDDEN),
        )

    def rows(self, patches: int) -> VisionScratch:
        if patches <= 0 or patches % 4 or patches > self.patches.shape[0]:
            raise ValueError("Ling-3.3-Flash vision view exceeds scratch capacity")
        return VisionScratch(
            patches=self.patches[:patches],
            hidden=self.hidden[:patches],
            qkv=self.qkv[:patches],
            query=self.query[:patches],
            key=self.key[:patches],
            value=self.value[:patches],
            attention=self.attention[:patches],
            projected=self.projected[:patches],
            intermediate=self.intermediate[:patches],
            merged=self.merged[: patches // 4],
            linear_proj_hidden=self.linear_proj_hidden[: patches // 4],
            output=self.output[: patches // 4],
        )


@weight_container(("parameters", "blocks", "linear_proj"))
@dataclass(frozen=True)
class BailingVisionWeights:
    """Complete BF16 weights for 27-layer ``model.visual.*`` + ``linear_proj.{0,2}.*``."""

    parameters: dict[str, torch.Tensor]
    blocks: tuple[dict[str, torch.Tensor], ...]
    linear_proj: dict[str, torch.Tensor]

    @classmethod
    def load(cls, config: Bailing33Config, loader) -> BailingVisionWeights:
        depth = int(config.vision["depth"])
        top_names = (
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
        )
        top_tensors = loader.load_tensors(top_names)
        parameters = {
            name.removeprefix("model.visual."): tensor
            for name, tensor in zip(top_names, top_tensors, strict=True)
        }
        blocks = []
        block_fields = (
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
            "attn.qkv.weight",
            "attn.qkv.bias",
            "attn.proj.weight",
            "attn.proj.bias",
            "mlp.linear_fc1.weight",
            "mlp.linear_fc1.bias",
            "mlp.linear_fc2.weight",
            "mlp.linear_fc2.bias",
        )
        for idx in range(depth):
            names = tuple(f"model.visual.blocks.{idx}.{field}" for field in block_fields)
            tensors = loader.load_tensors(names)
            blocks.append(dict(zip(block_fields, tensors, strict=True)))

        proj_names = (
            "linear_proj.0.weight",
            "linear_proj.0.bias",
            "linear_proj.2.weight",
            "linear_proj.2.bias",
        )
        proj_tensors = loader.load_tensors(proj_names)
        linear_proj = dict(zip(("0.weight", "0.bias", "2.weight", "2.bias"), proj_tensors, strict=True))
        return cls(parameters=parameters, blocks=tuple(blocks), linear_proj=linear_proj)


class _PreparedVisionBlock:
    """One prepared ``qwen3_moe_vit`` transformer block."""

    def __init__(
        self,
        block_weights: dict[str, torch.Tensor],
        scratch: VisionScratch,
        metadata: VisionMetadata,
        *,
        session: PreparationSession,
        name: str,
        shared_attention=None,
        attention_workspace: ScratchArena | torch.Tensor | None = None,
        math_mode: str = "flash",
    ):
        self.norm1_weight = block_weights["norm1.weight"]
        self.norm1_bias = block_weights["norm1.bias"]
        self.norm2_weight = block_weights["norm2.weight"]
        self.norm2_bias = block_weights["norm2.bias"]
        self.qkv = UnquantizedProjection(
            scratch.hidden,
            block_weights["attn.qkv.weight"],
            scratch.qkv,
            session=session,
            name=f"{name}.attn.qkv",
            bias=block_weights["attn.qkv.bias"],
        )
        self.proj = UnquantizedProjection(
            scratch.attention,
            block_weights["attn.proj.weight"],
            scratch.projected,
            session=session,
            name=f"{name}.attn.proj",
            bias=block_weights["attn.proj.bias"],
        )
        self.fc1 = UnquantizedProjection(
            scratch.hidden,
            block_weights["mlp.linear_fc1.weight"],
            scratch.intermediate,
            session=session,
            name=f"{name}.mlp.linear_fc1",
            bias=block_weights["mlp.linear_fc1.bias"],
        )
        self.fc2 = UnquantizedProjection(
            scratch.intermediate,
            block_weights["mlp.linear_fc2.weight"],
            scratch.projected,
            session=session,
            name=f"{name}.mlp.linear_fc2",
            bias=block_weights["mlp.linear_fc2.bias"],
        )
        if shared_attention is not None:
            self.attention = shared_attention
        else:
            self.attention = PreparedVarlenAttention(
                scratch.query,
                scratch.key,
                scratch.value,
                metadata.cu_seqlens,
                scratch.attention.view_as(scratch.query),
                session=session,
                workspace=attention_workspace,
                name=f"{name}.attn",
                math_mode=math_mode,
            )

    def functional(self, *, session):
        self.qkv.functional(session=session)
        self.proj.functional(session=session)
        self.fc1.functional(session=session)
        self.fc2.functional(session=session)
        return self

    def __call__(
        self,
        hidden: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        normed = F.layer_norm(hidden, (VISION_HIDDEN,), self.norm1_weight, self.norm1_bias, eps=1e-6)
        qkv = self.qkv(normed).view(-1, 3, VISION_HEADS, VISION_HEAD_DIM)
        q, k = apply_vision_rope(qkv[:, 0], qkv[:, 1], cos, sin)
        v = qkv[:, 2].contiguous()
        attn_out = self.attention(q.contiguous(), k.contiguous(), v, cu_seqlens).view(-1, VISION_HIDDEN)
        hidden = hidden + self.proj(attn_out)

        normed2 = F.layer_norm(hidden, (VISION_HIDDEN,), self.norm2_weight, self.norm2_bias, eps=1e-6)
        mlp_mid = F.gelu(self.fc1(normed2), approximate="tanh")
        return hidden + self.fc2(mlp_mid)


class PreparedBailingVision:
    """Prepared 27L ``qwen3_moe_vit`` + ``merger.norm`` + ``linear_proj`` (4608->4096->4096 GELU)."""

    def __init__(
        self,
        config: Bailing33Config,
        scratch: VisionScratch,
        metadata: VisionMetadata,
        weights: BailingVisionWeights,
        *,
        session: PreparationSession,
        name: str = "vision",
        attention_workspace: ScratchArena | torch.Tensor | None = None,
        math_mode: str = "flash",
    ):
        if math_mode not in ("flash", "eager_bf16"):
            raise ValueError(f"unsupported Ling-3.3-Flash vision math_mode: {math_mode!r}")
        if len(weights.blocks) != VISION_DEPTH:
            raise ValueError(f"Ling-3.3-Flash vision requires {VISION_DEPTH} blocks, got {len(weights.blocks)}")
        capacity = int(scratch.hidden.shape[0])
        if metadata.interpolation_indices.shape[0] != capacity:
            raise ValueError("vision metadata and scratch capacities differ")
        if metadata.num_patches.item() != 0 or bool(metadata.cu_seqlens.any().item()):
            raise ValueError("vision preparation requires inactive metadata")

        self.config = config
        self.capacity = capacity
        self.scratch = scratch
        self.metadata = metadata
        self.pos_embed = weights.parameters["pos_embed.weight"]
        self.merger_norm_weight = weights.parameters["merger.norm.weight"]
        self.merger_norm_bias = weights.parameters["merger.norm.bias"]
        rotary_dim = VISION_HEAD_DIM // 2
        self.rotary_inv_freq = persistent_copy(
            1.0
            / (
                10_000.0
                ** (
                    torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=scratch.hidden.device)
                    / rotary_dim
                )
            )
        )
        self.output_rows = persistent_copy(
            torch.arange(max(capacity, MAX_VISION_PATCHES) // 4, dtype=torch.int64, device=scratch.hidden.device)
        )

        patch_weight = weights.parameters["patch_embed.proj.weight"].flatten(1)
        patch_bias = weights.parameters["patch_embed.proj.bias"]
        self.patch_embed = UnquantizedProjection(
            scratch.patches,
            patch_weight,
            scratch.hidden,
            session=session,
            name=f"{name}.patch_embed",
            bias=patch_bias,
        )

        blocks = []
        shared_attention = None
        for idx, block_w in enumerate(weights.blocks):
            block = _PreparedVisionBlock(
                block_w,
                scratch,
                metadata,
                session=session,
                name=f"{name}.blocks.{idx}",
                shared_attention=shared_attention,
                attention_workspace=attention_workspace,
                math_mode=math_mode,
            )
            if shared_attention is None:
                shared_attention = block.attention
            blocks.append(block)
        self.blocks = tuple(blocks)
        self.shared_attention = shared_attention

        self.linear_proj_0 = UnquantizedProjection(
            scratch.merged,
            weights.linear_proj["0.weight"],
            scratch.linear_proj_hidden,
            session=session,
            name=f"{name}.linear_proj.0",
            bias=weights.linear_proj["0.bias"],
        )
        self.linear_proj_2 = UnquantizedProjection(
            scratch.linear_proj_hidden,
            weights.linear_proj["2.weight"],
            scratch.output,
            session=session,
            name=f"{name}.linear_proj.2",
            bias=weights.linear_proj["2.bias"],
        )

        def refresh_attention_workspace():
            if self.scratch is not None:
                self.attention_workspace = self.shared_attention.scratch

        register_finalizer(session, refresh_attention_workspace, workspace=attention_workspace)

    def functional(self, *, session):
        self.patch_embed.functional(session=session)
        self.shared_attention.functional(session=session)
        for block in self.blocks:
            block.functional(session=session)
        self.linear_proj_0.functional(session=session)
        self.linear_proj_2.functional(session=session)
        self.scratch = self.metadata = None
        return self

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        hidden = self.patch_embed(pixels.to(torch.bfloat16))
        pos = F.embedding(metadata.interpolation_indices, self.pos_embed)
        pos = (pos * metadata.interpolation_weights.to(pos.dtype).unsqueeze(-1)).sum(dim=1).to(hidden.dtype)
        hidden = hidden + pos
        cos, sin = build_vision_rotary_embeddings(metadata.position_ids, inv_freq=self.rotary_inv_freq)
        for block in self.blocks:
            hidden = block(hidden, metadata.cu_seqlens, cos, sin)
        # Pre-shuffle LayerNorm(1152) -> spatial 2x2 merge (4608) -> linear_proj.{0,2} (4608->4096->4096)
        normed_hidden = F.layer_norm(
            hidden, (VISION_HIDDEN,), self.merger_norm_weight, self.merger_norm_bias, eps=1e-6
        )
        out_tokens = pixels.shape[0] // 4
        merged = normed_hidden.view(out_tokens, VISION_MERGER_WIDTH)
        projected = F.gelu(self.linear_proj_0(merged))
        result = self.linear_proj_2(projected)
        output_rows = self.output_rows[:out_tokens]
        result.masked_fill_((output_rows >= metadata.num_patches // 4)[:, None], 0)
        return result
