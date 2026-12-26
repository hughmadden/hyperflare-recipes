# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-Flash checkpoint weights across TP1/TP2/TP4/TP8 with Vision always on."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    _aligned_range,
    quantize_bf16_linear_as_mxfp8,
    retained_storage_context,
)
from ignition.planning import SUPPORTED_ARCHITECTURES, SUPPORTED_CAPABILITIES
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_cat,
    persistent_copy,
    persistent_empty,
)
from ignition.preparation.rebuild_manifest import weight_container

from .config import Bailing33Config

if TYPE_CHECKING:
    from b12x.moe.fused_moe import PreparedExperts


def dequantize_block_fp8(
    values: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a 2D E4M3 weight matrix using FP32 ``128x128`` ``weight_scale_inv``.

    Supports dimensions that are not multiples of ``block_size`` (such as CSA
    ``kv_a_proj_with_mqa`` ``[576, 4096]`` whose scale grid is ``[5, 32]``).
    """
    if values.ndim != 2 or values.dtype != torch.float8_e4m3fn:
        raise ValueError(f"expected 2D float8_e4m3fn values, got {values.dtype} {tuple(values.shape)}")
    rows, cols = map(int, values.shape)
    expected_scales = ((rows + block_size - 1) // block_size, (cols + block_size - 1) // block_size)
    if scale_inv.ndim != 2 or tuple(scale_inv.shape) != expected_scales:
        raise ValueError(
            f"expected scale_inv shape {expected_scales} for weight {(rows, cols)}, got {tuple(scale_inv.shape)}"
        )
    if rows % block_size == 0 and cols % block_size == 0:
        rb, cb = rows // block_size, cols // block_size
        dequant = values.view(rb, block_size, cb, block_size).to(torch.float32) * scale_inv.to(torch.float32)[
            :, None, :, None
        ]
        return dequant.reshape(rows, cols).to(out_dtype).contiguous()
    expanded = (
        scale_inv.to(torch.float32)
        .repeat_interleave(block_size, dim=0)
        .repeat_interleave(block_size, dim=1)[:rows, :cols]
    )
    return (values.to(torch.float32) * expanded).to(out_dtype).contiguous()


def should_convert_dense_block_fp8_to_mxfp8(capability: tuple[int, int] | None) -> bool:
    """Convert dense 128x128 Block-FP8 projections to native MXFP8 (1x32 UE8M0) on SM120/SM121.

    On SM120/SM121, native MXFP8 eliminates ``BlockFP8Gemv``'s ``MAX_OUT_FEATURES=4096`` /
    ``MAX_ROWS=8`` fallback onto untuned ``DenseGemmKernel`` (which causes 33-75% SM starvation
    on 48-SM GB10 for ``kda.input_proj``, ``dense_mlp.gate_up``, and ``M=9..32`` C2..C4 verify),
    runs single-launch W8A16 ``MXFP8MultiRowTCGemvKernel`` at ``M=1..28`` with zero activation
    quant launch, and uses ``Prefill128x256`` BK64 TMA v1.5 at prefill ``M=4096``.
    """
    return capability in ((12, 0), (12, 1))


def resolve_scale_compression(
    requested: str | None,
    *,
    capability: tuple[int, int] | None,
    expert_format: str,
) -> str | None:
    """Resolve expert scale compression policy, enabling inline CSF by default on SM121 (GB10).

    On SM121 (4x DGX Spark 128 GiB UMA TP4), lossless inline CSF compression keeps resident
    MXFP4/NVFP4 weights at ~74 GiB/rank, preserving ~40 GiB/rank for live UMA KV + NVMe L3.
    """
    if requested not in (None, "auto", "csf", "none"):
        raise ValueError(f"unsupported scale_compression {requested!r}; expected None, 'auto', 'csf', or 'none'")
    if requested == "none":
        return None
    if expert_format not in ("mxfp4", "nvfp4"):
        return None
    if requested == "csf":
        return "csf"
    if requested == "auto" and capability == (12, 1):
        return "csf"
    return None


def resolve_mxfp4_expert_activation_mode(*, swiglu_limit: float | None, swiglu_clamp_after_silu: bool) -> str:
    """Select ``'a8'`` when b12x supports the requested SwiGLU clamp mode, else fall back to ``'a16'``.

    Ling-3.3-Flash enables post-SiLU clamping (``limit=10, clamp_after_silu=True``) on layers
    64..71 only. When the installed b12x rejects ``ActivationSpec(mode='a8', swiglu_clamp_after_silu=True)``,
    layers 64..71 execute through MXFP4 W4A16 while layers 4..63 retain full W4A8 speed.
    """
    if not swiglu_clamp_after_silu:
        return "a8"
    try:
        from b12x.moe import fused_moe as moe

        moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=True,
        )
        return "a8"
    except ValueError:
        return "a16"


@weight_container(("router", "correction", "experts", "shared", "trellis"))
@dataclass(frozen=True)
class MoEWeights:
    router: torch.Tensor
    correction: torch.Tensor
    experts: PreparedExperts
    shared: MLPWeights
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    experts_activation_mode: str = "a8"
    trellis: object | None = None


@weight_container(("attention", "mlp", "input_layernorm", "post_attention_layernorm"))
@dataclass(frozen=True)
class LayerWeights:
    kind: str  # "linear_attention" (KDA) or "indexed_attention" (CSA)
    attention: dict[str, object]
    mlp: MLPWeights | MoEWeights
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor


@weight_container(("embedding", "norm", "head", "layers", "vision", "dspark"))
@dataclass(frozen=True)
class Bailing33Weights:
    """One rank's complete Ling-3.3-Flash weights across TP1/TP2/TP4/TP8."""

    config: Bailing33Config
    shard: TensorParallelShard
    embedding: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    layers: tuple[LayerWeights, ...]
    expert_scale_scratch: dict
    allocated_bytes: int
    vision: object | None = None
    dspark: object | None = None

    @property
    def draft(self):
        return self.dspark

    @classmethod
    def load(
        cls,
        manifest,
        device,
        *,
        shard: TensorParallelShard,
        progress=None,
        language_model_only: bool = False,
        expert_activation: str = "auto",
        scale_compression: str | None = None,
        dspark_manifest=None,
        dspark_config=None,
        vocabulary_parallel_sampling: bool = False,
    ) -> Bailing33Weights:
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Ling-3.3-Flash weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        capability = torch.cuda.get_device_capability(device)
        if capability not in SUPPORTED_CAPABILITIES:
            raise ValueError(f"Ling-3.3-Flash prepared execution requires {SUPPORTED_ARCHITECTURES}")

        config = Bailing33Config.load(manifest.snapshot)
        config.validate_shard(shard)
        resolved_compression = resolve_scale_compression(
            scale_compression, capability=capability, expert_format=config.expert_format
        )
        before = allocated_tensor_bytes(device)
        scale_scratch: dict = {}
        layers: list[LayerWeights] = []

        with BailingWeightLoader(
            manifest,
            device,
            config=config,
            shard=shard,
            progress=progress if shard.rank == 0 else None,
            expert_activation=expert_activation,
            scale_compression=resolved_compression,
            capability=capability,
        ) as loader:
            embedding = loader.load_tensor("model.word_embeddings.weight")
            norm = loader.load_tensor("model.norm.weight")
            vocab_rows = shard.partition(config.vocab_size, alignment=64)
            head = loader.load_tensor("lm_head.weight", extent=(slice(*vocab_rows), slice(None)))
            for layer in range(config.num_hidden_layers):
                layers.append(loader.load_layer(layer, scale_scratch=scale_scratch))

        vision = None
        if not language_model_only:
            from .vision import BailingVisionWeights

            with DirectWeightLoader(
                manifest,
                device,
                prefixes=("model.visual.", "linear_proj."),
                progress=progress if shard.rank == 0 else None,
                progress_label="Load vision weights",
            ) as vloader:
                vision = BailingVisionWeights.load(config, vloader)

        dspark = None
        if dspark_manifest is not None:
            from .dspark_weights import load_dspark_weights

            dspark = load_dspark_weights(
                dspark_manifest,
                device,
                target_config=config,
                dspark_config=dspark_config,
                shard=shard,
                target_embedding=embedding,
                target_head=head,
                vocabulary_parallel_sampling=vocabulary_parallel_sampling,
                progress=progress if shard.rank == 0 else None,
            )
            from dataclasses import replace as _replace

            config = _replace(config, draft=dspark.config)

        torch.cuda.synchronize(device)
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=tuple(layers),
            expert_scale_scratch=scale_scratch,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            vision=vision,
            dspark=dspark,
        )


class BailingWeightLoader(DirectWeightLoader):
    """Direct checkpoint loader for ``bailing_moe_v3_vl`` with Block-FP8 dense + MXFP4/NVFP4/MXFP8/EXL3 experts."""

    def __init__(
        self,
        manifest,
        device,
        *,
        config: Bailing33Config,
        shard: TensorParallelShard,
        progress=None,
        expert_activation: str = "auto",
        scale_compression: str | None = None,
        capability: tuple[int, int] | None = None,
    ):
        super().__init__(
            manifest,
            device,
            prefixes=("model.word_embeddings.", "model.norm.", "model.layers.", "lm_head."),
            progress=progress,
        )
        self.config = config
        self.shard = shard
        self.expert_activation = expert_activation
        self.scale_compression = scale_compression
        if capability is None and torch.device(device).type == "cuda":
            capability = torch.cuda.get_device_capability(device)
        self.capability = capability
        self.dense_mxfp8 = should_convert_dense_block_fp8_to_mxfp8(capability)

    def load_block_fp8_group(
        self,
        prefixes: tuple[str, ...] | list[str],
        *,
        row_ranges=None,
        column_range=None,
        temporary: bool = False,
    ) -> BlockFP8Weight:
        """Load one or more 128x128 Block-FP8 matrices (using ``.weight_scale_inv``) concatenated on dim 0."""
        self._require_open()
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        if not prefixes or len(prefixes) != len(ranges):
            raise ValueError("Block-FP8 group requires matching prefixes and row ranges")

        empty = torch.empty if temporary else persistent_empty
        weight_slices, scale_slices = [], []
        for prefix, row_range in zip(prefixes, ranges, strict=True):
            source = self._sources[f"{prefix}.weight"]
            scale = self._sources[f"{prefix}.weight_scale_inv"]
            if source.ndim != 2 or source.dtype != torch.float8_e4m3fn:
                raise ValueError(f"{prefix}.weight: expected 2D float8_e4m3fn, got {source.dtype} {tuple(source.shape)}")
            n, k = map(int, source.shape)
            r0, r1 = _aligned_range(row_range, n, 128)
            c0, c1 = _aligned_range(column_range, k, 128)
            expected_scale_shape = (n // 128, k // 128)
            if scale.dtype != torch.float32 or tuple(scale.shape) != expected_scale_shape:
                raise ValueError(
                    f"{prefix}.weight_scale_inv: expected float32 {expected_scale_shape}, "
                    f"got {scale.dtype} {tuple(scale.shape)}"
                )
            weight_slices.append(source[r0:r1, c0:c1])
            scale_slices.append(scale[r0 // 128 : r1 // 128, c0 // 128 : c1 // 128])

        cols = weight_slices[0].shape[1]
        if any(part.shape[1] != cols for part in weight_slices):
            raise ValueError("fused Block-FP8 projections must share input width")
        total_rows = sum(part.shape[0] for part in weight_slices)
        values = empty((total_rows, cols), dtype=torch.float8_e4m3fn, device=self.device)
        scales = empty((total_rows // 128, cols // 128), dtype=torch.float32, device=self.device)
        offset = 0
        for w_src, s_src in zip(weight_slices, scale_slices, strict=True):
            stop = offset + w_src.shape[0]
            self._copy(values[offset:stop], w_src, numeric=not temporary)
            self._copy(scales[offset // 128 : stop // 128], s_src, numeric=not temporary)
            offset = stop
        self._session.flush()
        return BlockFP8Weight(values, scales)

    def load_block_fp8_group_as_mxfp8(
        self,
        prefixes: tuple[str, ...] | list[str],
        *,
        row_ranges=None,
        column_range=None,
        temporary: bool = False,
        retain_scale_rows: bool = False,
        rows_per_chunk: int = 2048,
    ):
        """Load 128x128 Block-FP8 slice(s), dequantize transiently to BF16, and pack as native MXFP8.

        All temporary Block-FP8/BF16/scale staging uses transient ``torch.empty`` so
        ``CoreStorage.transient()`` never pins temporary allocations; the returned
        ``MXFP8LinearWeight`` stores ``values`` and ``scale_mma`` in ``persistent_empty``
        (when ``temporary=False``) with ``record_numeric_tensor`` applied to every retained plane.
        """
        block_fp8 = self.load_block_fp8_group(
            prefixes,
            row_ranges=row_ranges,
            column_range=column_range,
            temporary=True,
        )
        bf16 = dequantize_block_fp8(block_fp8.values, block_fp8.scales)
        del block_fp8
        packed = quantize_bf16_linear_as_mxfp8(
            bf16,
            retain_scale_rows=retain_scale_rows,
            allocate=torch.empty if temporary else persistent_empty,
            rows_per_chunk=rows_per_chunk,
        )
        del bf16
        return packed

    def load_dense_block_fp8_group(
        self,
        prefixes: tuple[str, ...] | list[str],
        *,
        row_ranges=None,
        column_range=None,
        temporary: bool = False,
    ):
        """Load dense 128x128 Block-FP8 projections as native MXFP8 on SM120/SM121 or Block-FP8 elsewhere."""
        if self.dense_mxfp8:
            return self.load_block_fp8_group_as_mxfp8(
                prefixes,
                row_ranges=row_ranges,
                column_range=column_range,
                temporary=temporary,
            )
        return self.load_block_fp8_group(
            prefixes,
            row_ranges=row_ranges,
            column_range=column_range,
            temporary=temporary,
        )

    def load_block_fp8_as_bf16(
        self,
        prefix: str,
        *,
        rows=None,
        columns=None,
        temporary: bool = False,
    ) -> torch.Tensor:
        """Load a Block-FP8 matrix slice and dequantize it cleanly to BF16.

        Handles non-128-multiple dimensions (such as ``kv_a_proj_with_mqa`` ``[576, 4096]``
        and TP4/TP8 ``shared_experts`` slices ``320`` / ``160``) by transferring only the
        overlapping 128x128 scale tiles and slicing after expansion.
        """
        self._require_open()
        source = self._sources[f"{prefix}.weight"]
        scale = self._sources[f"{prefix}.weight_scale_inv"]
        if source.ndim != 2 or source.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{prefix}.weight: expected 2D float8_e4m3fn, got {source.dtype} {tuple(source.shape)}")
        n, k = map(int, source.shape)
        r0, r1 = _aligned_range(rows, n, 1)
        c0, c1 = _aligned_range(columns, k, 1)
        expected_scale_shape = ((n + 127) // 128, (k + 127) // 128)
        if scale.dtype != torch.float32 or tuple(scale.shape) != expected_scale_shape:
            raise ValueError(
                f"{prefix}.weight_scale_inv: expected float32 {expected_scale_shape}, "
                f"got {scale.dtype} {tuple(scale.shape)}"
            )
        sr0, sr1 = r0 // 128, (r1 + 127) // 128
        sc0, sc1 = c0 // 128, (c1 + 127) // 128
        w_tmp = torch.empty((r1 - r0, c1 - c0), dtype=torch.float8_e4m3fn, device=self.device)
        s_tmp = torch.empty((sr1 - sr0, sc1 - sc0), dtype=torch.float32, device=self.device)
        self._copy(w_tmp, source[r0:r1, c0:c1], numeric=False)
        self._copy(s_tmp, scale[sr0:sr1, sc0:sc1], numeric=False)
        self._session.flush()
        expanded = (
            s_tmp.repeat_interleave(128, dim=0)
            .repeat_interleave(128, dim=1)[r0 - sr0 * 128 : r1 - sr0 * 128, c0 - sc0 * 128 : c1 - sc0 * 128]
        )
        bf16 = (w_tmp.to(torch.float32) * expanded).to(torch.bfloat16)
        return bf16.contiguous() if temporary else persistent_copy(bf16)

    def load_layer(self, layer: int, *, scale_scratch: dict) -> LayerWeights:
        prefix = f"model.layers.{layer}"
        kind = "linear_attention" if self.config.is_kda_layer(layer) else "indexed_attention"
        in_norm, post_norm = self.load_tensors((
            f"{prefix}.input_layernorm.weight",
            f"{prefix}.post_attention_layernorm.weight",
        ))
        attention = self.load_kda_attention(layer) if kind == "linear_attention" else self.load_csa_attention(layer)
        mlp = self.load_dense_mlp(layer) if self.config.is_dense_mlp(layer) else self.load_moe(layer, scale_scratch=scale_scratch)
        return LayerWeights(
            kind=kind,
            attention=attention,
            mlp=mlp,
            input_layernorm=in_norm,
            post_attention_layernorm=post_norm,
        )

    def load_kda_attention(self, layer: int) -> dict[str, object]:
        """Load one KDA layer with fused 5-way ``input_proj`` (q, k, v, f, g) and ``o_proj`` (MXFP8 on SM12x)."""
        prefix = f"model.layers.{layer}.attention"
        h0, h1 = self.shard.partition(self.config.num_attention_heads, alignment=1)
        w0, w1 = h0 * self.config.head_dim, h1 * self.config.head_dim
        # Fuse q/k/v/f/g into one [5*width, 4096] projection (189 -> 63 GEMM/GEMV launches; MXFP8 on SM12x).
        input_proj = self.load_dense_block_fp8_group(
            (
                f"{prefix}.q_proj",
                f"{prefix}.k_proj",
                f"{prefix}.v_proj",
                f"{prefix}.f_proj",
                f"{prefix}.g_proj",
            ),
            row_ranges=((w0, w1),) * 5,
        )
        o_proj = self.load_dense_block_fp8_group((f"{prefix}.o_proj",), column_range=(w0, w1))
        b_proj = self.load_tensor(f"{prefix}.b_proj.weight", extent=slice(h0, h1))
        conv_parts = self.load_tensors(
            (f"{prefix}.q_conv1d.weight", f"{prefix}.k_conv1d.weight", f"{prefix}.v_conv1d.weight"),
            extents=(slice(w0, w1), slice(w0, w1), slice(w0, w1)),
            temporary=True,
        )
        conv1d = persistent_cat(tuple(t.squeeze(1) if t.ndim == 3 else t for t in conv_parts), dim=0)
        o_norm = self.load_tensor(f"{prefix}.o_norm.weight")
        a_log = self.load_tensor(f"{prefix}.A_log", extent=slice(h0, h1))
        dt_bias = self.load_tensor(f"{prefix}.dt_bias", extent=slice(w0, w1))
        return {
            "input_proj": input_proj,
            "o_proj": o_proj,
            "b_proj": b_proj,
            "conv1d.weight": conv1d,
            "o_norm.weight": o_norm,
            "A_log": a_log,
            "dt_bias": dt_bias,
        }

    def load_csa_attention(self, layer: int) -> dict[str, object]:
        """Load one CSA Sparse MLA layer with fused 5-way BF16 ``csa_input_proj``."""
        prefix = f"model.layers.{layer}.attention"
        h0, h1 = self.shard.partition(self.config.num_attention_heads, alignment=1)
        q_rows = (h0 * self.config.qk_head_dim, h1 * self.config.qk_head_dim)
        v_cols = (h0 * self.config.v_head_dim, h1 * self.config.v_head_dim)

        q_a_proj = self.load_dense_block_fp8_group((f"{prefix}.q_a_proj",))
        q_b_proj = self.load_dense_block_fp8_group((f"{prefix}.q_b_proj",), row_ranges=(q_rows,))
        dense = self.load_dense_block_fp8_group((f"{prefix}.dense",), column_range=v_cols)

        # Fuse all 5 hidden->CSA/indexer projections (kv_a[576], g_proj[H], wk[128], wk_gate[128],
        # weights_proj[32]) into one [864 + H, 4096] GEMM (45 -> 9 launches across 9 CSA layers).
        # On SM120/SM121, zero-pad rows to the next multiple of 32 (e.g. 880 -> 896 at TP4) and
        # quantize to MXFP8 (retain_scale_rows=False) for native W8A16/W8A8 throughput.
        idx_prefix = f"{prefix}.indexer"
        kv_a_proj = self.load_block_fp8_as_bf16(f"{prefix}.kv_a_proj_with_mqa", temporary=True)
        g_proj = self.load_tensor(f"{prefix}.g_proj.weight", extent=slice(h0, h1), temporary=True)
        idx_wk, idx_wk_gate, idx_weights_proj = self.load_tensors(
            (
                f"{idx_prefix}.wk.weight",
                f"{idx_prefix}.wk_gate.weight",
                f"{idx_prefix}.weights_proj.weight",
            ),
            temporary=True,
        )
        csa_parts = (
            kv_a_proj,
            g_proj.to(torch.bfloat16),
            idx_wk.to(torch.bfloat16),
            idx_wk_gate.to(torch.bfloat16),
            idx_weights_proj.to(torch.bfloat16),
        )
        if self.dense_mxfp8:
            csa_bf16 = torch.cat(csa_parts, dim=0)
            del kv_a_proj, g_proj, idx_wk, idx_wk_gate, idx_weights_proj, csa_parts
            unpadded_rows = int(csa_bf16.shape[0])
            padded_rows = ((unpadded_rows + 31) // 32) * 32
            if padded_rows > unpadded_rows:
                csa_bf16 = torch.nn.functional.pad(csa_bf16, (0, 0, 0, padded_rows - unpadded_rows))
            csa_input_proj: object = quantize_bf16_linear_as_mxfp8(csa_bf16, retain_scale_rows=False)
            del csa_bf16
        else:
            csa_input_proj = persistent_cat(csa_parts, dim=0)

        w_kc = self.load_tensor(f"{prefix}.w_kc", extent=slice(h0, h1))
        w_vc = self.load_tensor(f"{prefix}.w_vc", extent=slice(h0, h1))
        q_norm, kv_norm = self.load_tensors((
            f"{prefix}.q_a_layernorm.weight",
            f"{prefix}.kv_a_layernorm.weight",
        ))
        idx_wq_b, idx_wk_gate_ape, idx_kn_w, idx_kn_b = self.load_tensors((
            f"{idx_prefix}.wq_b.weight",
            f"{idx_prefix}.wk_gate_ape",
            f"{idx_prefix}.k_norm.weight",
            f"{idx_prefix}.k_norm.bias",
        ))
        return {
            "q_a_proj": q_a_proj,
            "q_b_proj": q_b_proj,
            "csa_input_proj": csa_input_proj,
            "dense": dense,
            "w_kc": w_kc,
            "w_vc": w_vc,
            "q_a_layernorm.weight": q_norm,
            "kv_a_layernorm.weight": kv_norm,
            "indexer.wq_b": idx_wq_b,
            "indexer.wk_gate_ape": idx_wk_gate_ape,
            "indexer.k_norm.weight": idx_kn_w,
            "indexer.k_norm.bias": idx_kn_b,
        }

    def load_dense_mlp(self, layer: int) -> MLPWeights:
        """Load one dense SwiGLU MLP (layers 0..3, intermediate 10240 -> 10240/5120/2560/1280; MXFP8 on SM12x)."""
        prefix = f"model.layers.{layer}.mlp"
        r0, r1 = self.shard.partition(self.config.intermediate_size, alignment=128)
        gate_up = self.load_dense_block_fp8_group(
            (f"{prefix}.gate_proj", f"{prefix}.up_proj"),
            row_ranges=((r0, r1), (r0, r1)),
        )
        down = self.load_dense_block_fp8_group((f"{prefix}.down_proj",), column_range=(r0, r1))
        return MLPWeights(gate_up=gate_up, down=down)

    def load_shared_expert(self, layer: int) -> MLPWeights:
        """Load one MoE shared expert (online MXFP8 on SM12x when 32-aligned; Block-FP8 TP1/2 or BF16 elsewhere)."""
        prefix = f"model.layers.{layer}.mlp.shared_experts"
        r0, r1 = self.shard.partition(self.config.shared_expert_intermediate_size, alignment=16)
        if self.config.shared_expert_uses_block_fp8(self.shard):
            gate_up = self.load_dense_block_fp8_group(
                (f"{prefix}.gate_proj", f"{prefix}.up_proj"),
                row_ranges=((r0, r1), (r0, r1)),
            )
            down = self.load_dense_block_fp8_group((f"{prefix}.down_proj",), column_range=(r0, r1))
            return MLPWeights(gate_up=gate_up, down=down)
        use_mxfp8 = self.dense_mxfp8 and (r1 - r0) % 32 == 0 and self.config.hidden_size % 32 == 0
        gate = self.load_block_fp8_as_bf16(f"{prefix}.gate_proj", rows=(r0, r1), temporary=True)
        up = self.load_block_fp8_as_bf16(f"{prefix}.up_proj", rows=(r0, r1), temporary=True)
        down_bf16 = self.load_block_fp8_as_bf16(f"{prefix}.down_proj", columns=(r0, r1), temporary=use_mxfp8)
        if use_mxfp8:
            gu_bf16 = torch.cat((gate, up), dim=0)
            gate_up = quantize_bf16_linear_as_mxfp8(gu_bf16, retain_scale_rows=False)
            del gu_bf16, gate, up
            down = quantize_bf16_linear_as_mxfp8(down_bf16, retain_scale_rows=False)
            del down_bf16
            return MLPWeights(gate_up=gate_up, down=down)
        gate_up = persistent_cat((gate, up), dim=0)
        return MLPWeights(gate_up=gate_up, down=down_bf16)

    def load_moe(self, layer: int, *, scale_scratch: dict) -> MoEWeights:
        """Load one MoE layer (layers 4..71: 512 routed experts + 1 shared expert)."""
        prefix = f"model.layers.{layer}.mlp"
        # Keep router weights in native checkpoint dtype (BF16 in Ling-3.3-flash: saves 272 MiB/rank
        # and ~1.1-1.2 ms/tok on GB10 while UnquantizedProjection accumulates directly to FP32 logits).
        router_w = self.load_tensor(f"{prefix}.gate.weight")
        if router_w.dtype not in (torch.bfloat16, torch.float32):
            router_w = persistent_copy(router_w.to(torch.bfloat16))
        correction = self.load_tensor(f"{prefix}.gate.expert_bias")
        if correction.dtype != torch.float32:
            correction = persistent_copy(correction.to(torch.float32))
        shared = self.load_shared_expert(layer)

        swiglu_limit = self.config.expert_swiglu_limit(layer)
        clamp_after_silu = self.config.expert_swiglu_clamp_after_silu(layer)
        fmt = self.config.expert_format
        expert_align = 16 if fmt == "nvfp4" else 32
        inter_range = self.shard.partition(self.config.moe_intermediate_size, alignment=expert_align)
        expert_prefixes = tuple(f"{prefix}.experts.{e}" for e in range(self.config.num_experts))

        trellis = None
        if fmt == "mxfp4":
            act_mode = (
                resolve_mxfp4_expert_activation_mode(
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=clamp_after_silu,
                )
                if self.expert_activation == "auto"
                else self.expert_activation
            )
            experts = self.load_mxfp4_experts(
                expert_prefixes,
                hidden_size=self.config.hidden_size,
                intermediate_size=self.config.moe_intermediate_size,
                intermediate_range=inter_range,
                scale_scratch=scale_scratch,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=clamp_after_silu,
                scale_compression=self.scale_compression,
                projection_names=("up_proj", "gate_proj", "down_proj"),
                activation_mode=act_mode,
            )
        elif fmt == "nvfp4":
            act_mode = "a16" if self.expert_activation == "auto" else self.expert_activation
            nvfp4_scratch = None
            if self.scale_compression == "csf":
                local = inter_range[1] - inter_range[0]
                count = self.config.num_experts
                key = ("nvfp4", count, self.config.hidden_size, local)
                if key not in scale_scratch:
                    with retained_storage_context():
                        scale_scratch[key] = (
                            torch.empty(
                                (count, (2 * local + 127) // 128 * 128, self.config.hidden_size // 16),
                                dtype=torch.float8_e4m3fn,
                                device=self.device,
                            ),
                            torch.empty(
                                (count, self.config.hidden_size, (local // 16 + 3) // 4 * 4),
                                dtype=torch.float8_e4m3fn,
                                device=self.device,
                            ),
                        )
                nvfp4_scratch = scale_scratch[key]
            experts = self.load_fp4_experts(
                expert_prefixes,
                hidden_size=self.config.hidden_size,
                intermediate_size=self.config.moe_intermediate_size,
                format="nvfp4",
                activation_mode=act_mode,
                intermediate_range=inter_range,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=clamp_after_silu,
                scale_compression=self.scale_compression,
                scale_scratch=nvfp4_scratch,
                projection_names=("up_proj", "gate_proj", "down_proj"),
                w13_layout="w13",
                global_scale_name="weight_scale_2",
                global_scale_kind="multiplier",
            )
        elif fmt == "mxfp8":
            act_mode = "a8"
            experts = self.load_mxfp8_experts(
                expert_prefixes,
                hidden_size=self.config.hidden_size,
                intermediate_size=self.config.moe_intermediate_size,
                intermediate_range=inter_range,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=clamp_after_silu,
                projection_names=("up_proj", "gate_proj", "down_proj"),
            )
        elif fmt == "exl3":
            act_mode = "a16"
            experts, trellis = self.load_exl3_experts(
                layer,
                num_experts=self.config.num_experts,
                hidden_size=self.config.hidden_size,
                intermediate_size=self.config.moe_intermediate_size,
                intermediate_range=inter_range,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=clamp_after_silu,
            )
        else:
            raise ValueError(
                f"Ling-3.3-Flash routed experts require quantized storage (mxfp4/nvfp4/mxfp8/exl3); "
                f"got {fmt!r}. Run scripts/quantize_bailing33.py first."
            )
        return MoEWeights(
            router=router_w,
            correction=correction,
            experts=experts,
            shared=shared,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=clamp_after_silu,
            experts_activation_mode=act_mode,
            trellis=trellis,
        )

    @staticmethod
    def validate_checkpoint_schema(
        tensors: dict[str, tuple[tuple[int, ...], str]],
        *,
        hidden_size: int,
        intermediate_size: int,
        moe_intermediate_size: int,
        num_experts: int,
        expert_format: str,
        layer_group_size: tuple[int, ...] | list[int],
        first_k_dense_replace: int,
    ) -> None:
        """Pure-CPU checkpoint tensor schema validator usable without CUDA hardware."""
        if expert_format not in ("mxfp4", "nvfp4", "mxfp8", "block_fp8"):
            raise ValueError(f"unsupported schema validation format: {expert_format!r}")

        def _require(name: str, expected_shape: tuple[int, ...], allowed_dtypes: tuple[str, ...]) -> None:
            entry = tensors.get(name)
            if entry is None:
                raise ValueError(f"missing required tensor: {name}")
            shape, dtype = entry
            if tuple(shape) != tuple(expected_shape):
                raise ValueError(f"{name}: expected shape {expected_shape}, got {tuple(shape)}")
            if dtype not in allowed_dtypes:
                raise ValueError(f"{name}: expected dtype in {allowed_dtypes}, got {dtype!r}")

        for layer, is_kda in enumerate(layer_group_size):
            prefix = f"model.layers.{layer}"
            _require(f"{prefix}.input_layernorm.weight", (hidden_size,), ("BF16", "F32", "torch.bfloat16", "torch.float32"))
            _require(f"{prefix}.post_attention_layernorm.weight", (hidden_size,), ("BF16", "F32", "torch.bfloat16", "torch.float32"))
            if is_kda == 1:
                for proj in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
                    _require(f"{prefix}.attention.{proj}.weight", (8192, hidden_size), ("F8_E4M3", "torch.float8_e4m3fn"))
                    _require(
                        f"{prefix}.attention.{proj}.weight_scale_inv",
                        (8192 // 128, hidden_size // 128),
                        ("F32", "torch.float32"),
                    )
                _require(f"{prefix}.attention.o_proj.weight", (hidden_size, 8192), ("F8_E4M3", "torch.float8_e4m3fn"))
                _require(
                    f"{prefix}.attention.o_proj.weight_scale_inv",
                    (hidden_size // 128, 8192 // 128),
                    ("F32", "torch.float32"),
                )
            else:
                _require(f"{prefix}.attention.kv_a_proj_with_mqa.weight", (576, hidden_size), ("F8_E4M3", "torch.float8_e4m3fn"))
                _require(
                    f"{prefix}.attention.kv_a_proj_with_mqa.weight_scale_inv",
                    ((576 + 127) // 128, hidden_size // 128),
                    ("F32", "torch.float32"),
                )
            if layer < first_k_dense_replace:
                for proj, shape in (
                    ("gate_proj", (intermediate_size, hidden_size)),
                    ("up_proj", (intermediate_size, hidden_size)),
                    ("down_proj", (hidden_size, intermediate_size)),
                ):
                    _require(f"{prefix}.mlp.{proj}.weight", shape, ("F8_E4M3", "torch.float8_e4m3fn"))
                    _require(
                        f"{prefix}.mlp.{proj}.weight_scale_inv",
                        ((shape[0] + 127) // 128, (shape[1] + 127) // 128),
                        ("F32", "torch.float32"),
                    )
            else:
                _require(f"{prefix}.mlp.gate.weight", (num_experts, hidden_size), ("BF16", "F32", "torch.bfloat16", "torch.float32"))
                _require(f"{prefix}.mlp.gate.expert_bias", (num_experts,), ("BF16", "F32", "torch.bfloat16", "torch.float32"))
                for e in range(num_experts):
                    for proj, rows, cols in (
                        ("gate_proj", moe_intermediate_size, hidden_size),
                        ("up_proj", moe_intermediate_size, hidden_size),
                        ("down_proj", hidden_size, moe_intermediate_size),
                    ):
                        base = f"{prefix}.mlp.experts.{e}.{proj}"
                        if expert_format == "mxfp4":
                            _require(f"{base}.weight", (rows, cols // 2), ("U8", "torch.uint8"))
                            _require(f"{base}.weight_scale", (rows, cols // 32), ("U8", "F8_E8M0", "torch.uint8", "torch.float8_e8m0fnu"))
                        elif expert_format == "mxfp8":
                            _require(f"{base}.weight", (rows, cols), ("F8_E4M3", "torch.float8_e4m3fn"))
                            _require(f"{base}.weight_scale", (rows, cols // 32), ("U8", "F8_E8M0", "torch.uint8", "torch.float8_e8m0fnu"))
                        elif expert_format == "nvfp4":
                            _require(f"{base}.weight", (rows, cols // 2), ("U8", "torch.uint8"))
                            _require(f"{base}.weight_scale", (rows, cols // 16), ("F8_E4M3", "torch.float8_e4m3fn"))
                            _require(f"{base}.weight_scale_2", (), ("F32", "torch.float32"))
                        elif expert_format == "block_fp8":
                            _require(f"{base}.weight", (rows, cols), ("F8_E4M3", "torch.float8_e4m3fn"))
                            _require(
                                f"{base}.weight_scale_inv",
                                ((rows + 127) // 128, (cols + 127) // 128),
                                ("F32", "torch.float32"),
                            )
