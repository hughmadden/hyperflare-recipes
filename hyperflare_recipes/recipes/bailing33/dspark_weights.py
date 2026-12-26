# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 2 DSpark draft weight loader for ``inclusionAI/Ling-3.3-flash-dspark`` (12.86 GB BF16 -> MXFP8 on SM12x)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch

from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight, fp8_markov_head
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    prepare_experts_weights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.persistent import persistent_cat, persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import Bailing33Config
from .dspark_config import BailingDSparkConfig


def inspect_dspark_checkpoint(snapshot: str | Path):
    """Inspect a Ling-3.3-flash-dspark checkpoint (``draft_model.safetensors[.index.json]`` or standard)."""
    from ignition.preparation.checkpoint import (
        IndexedCheckpoint,
        _inspect_indexed_checkpoint,
        _parse_json,
        _read_header,
        inspect_indexed_checkpoint,
    )

    root = Path(snapshot).expanduser().absolute()
    draft_idx = root / "draft_model.safetensors.index.json"
    if draft_idx.is_file():
        return _inspect_indexed_checkpoint(
            root,
            _parse_json(draft_idx.read_bytes(), draft_idx.name),
            source=draft_idx.name,
        )
    draft_single = root / "draft_model.safetensors"
    if draft_single.is_file():
        shard, tensors = _read_header(draft_single, draft_single.name)
        return IndexedCheckpoint(root, MappingProxyType(tensors), (shard,))
    return inspect_indexed_checkpoint(root)


@weight_container(
    (
        "attention",
        "router",
        "correction",
        "shared",
        "experts",
        "input_layernorm",
        "post_attention_layernorm",
    )
)
@dataclass(frozen=True)
class DSparkLayerWeights:
    attention: dict[str, object]
    router: torch.Tensor
    correction: torch.Tensor
    shared: MLPWeights
    experts: object
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor


@weight_container(
    (
        "target_proj",
        "target_norm",
        "context_kv_proj",
        "norm",
        "markov_embedding",
        "markov_head",
        "confidence_head",
        "confidence_bias",
        "layers",
    )
)
@dataclass(frozen=True)
class BailingDSparkWeights:
    """Complete weights for the 3-layer DSpark SWA-2048 MLA + 128E MoE draft model.

    Attribute names match ``PreparedParallelDraftRound`` / ``PreparedPackedSpeculativeRound``:
    - ``embedding`` / ``head``: shared references to the target's embedding and sharded ``lm_head``
    - ``norm``: ``dspark.final_layernorm.weight``
    - ``context_kv_proj``: fused 3-layer ``[3 * 576, 4096]`` BF16 target-context KV projection
    - ``markov_embedding`` / ``markov_head``: replicated BF16 ``[157184, 256]`` Markov transition matrices
    - ``confidence_head`` / ``confidence_bias``: BF16 ``[1, 4352]`` + FP32 ``[1]`` confidence head
    """

    config: BailingDSparkConfig
    shard: TensorParallelShard
    target_proj: object
    target_norm: torch.Tensor
    context_kv_proj: object
    norm: torch.Tensor
    embedding: torch.Tensor | None
    head: torch.Tensor | None
    markov_embedding: torch.Tensor
    markov_head: torch.Tensor | RowScaledFP8MarkovWeight
    confidence_head: torch.Tensor
    confidence_bias: torch.Tensor
    layers: tuple[DSparkLayerWeights, ...]


def _load_bf16_experts_as_mxfp8(
    loader: DirectWeightLoader,
    layer_prefix: str,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_range: tuple[int, int],
    device: torch.device,
):
    """Online-quantize 128 BF16 DSpark experts into native SM120/SM121 ``mxfp8_e8m0_k32`` (W8A8).

    Matches Ling-3.3-flash-dspark's FP8 mixed-precision training while shrinking 3L x 128E from
    ~3.02 GiB/GPU BF16 to ~1.51 GiB/GPU MXFP8 at TP4 and running on native b12x SM121 MoE kernels.
    """
    from b12x.moe import fused_moe as moe
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    r0, r1 = intermediate_range
    local = r1 - r0
    if local % 32 != 0 or hidden_size % 32 != 0:
        raise ValueError(
            f"DSpark MXFP8 experts require 32-aligned hidden/local dims, got hidden={hidden_size}, local={local}"
        )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="mxfp8_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=local,
        ),
    )
    w13 = persistent_empty((num_experts, 2 * local, hidden_size), dtype=torch.float8_e4m3fn, device=device)
    w2 = persistent_empty((num_experts, hidden_size, local), dtype=torch.float8_e4m3fn, device=device)
    s13 = torch.empty((num_experts, 2 * local, hidden_size // 32), dtype=torch.uint8, device=device)
    s2 = torch.empty((num_experts, hidden_size, local // 32), dtype=torch.uint8, device=device)

    for e in range(num_experts):
        ep = f"{layer_prefix}.mlp.experts.{e}"
        # w13_layout="w13" packs [up_proj, gate_proj] on rows [0:local] and [local:2*local].
        eu = loader.load_tensor(f"{ep}.up_proj.weight", extent=(slice(r0, r1), slice(None)), temporary=True)
        eg = loader.load_tensor(f"{ep}.gate_proj.weight", extent=(slice(r0, r1), slice(None)), temporary=True)
        ed = loader.load_tensor(f"{ep}.down_proj.weight", extent=(slice(None), slice(r0, r1)), temporary=True)
        q_u = quantize_mxfp8_rows_torch(eu)
        q_g = quantize_mxfp8_rows_torch(eg)
        q_d = quantize_mxfp8_rows_torch(ed)
        w13[e, :local].copy_(q_u.values)
        s13[e, :local].copy_(q_u.scale_rows.view(torch.uint8).reshape(local, hidden_size // 32))
        w13[e, local:].copy_(q_g.values)
        s13[e, local:].copy_(q_g.scale_rows.view(torch.uint8).reshape(local, hidden_size // 32))
        w2[e].copy_(q_d.values)
        s2[e].copy_(q_d.scale_rows.view(torch.uint8).reshape(hidden_size, local // 32))

    for plane in (w13, w2):
        record_numeric_tensor(plane)
    prepared = prepare_experts_weights(
        plan=plan,
        weights=moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=None,
            w2_global_scales=None,
        ),
        allocate=persistent_empty,
    )
    impl = getattr(prepared, "_impl", None)
    if impl is not None:
        for attr in ("w1_blockscale", "w2_blockscale", "w1_alphas", "w2_alphas"):
            tensor = getattr(impl, attr, None)
            if isinstance(tensor, torch.Tensor):
                record_numeric_tensor(tensor)
    return prepared


def load_dspark_weights(
    manifest,
    device,
    *,
    target_config: Bailing33Config,
    dspark_config: BailingDSparkConfig | None = None,
    shard: TensorParallelShard,
    target_embedding: torch.Tensor | None = None,
    target_head: torch.Tensor | None = None,
    vocabulary_parallel_sampling: bool = False,
    progress=None,
) -> BailingDSparkWeights:
    """Load ``dspark.*`` weights across TP1/TP2/TP4/TP8 (online MXFP8 on SM120/SM121)."""
    device = torch.device(device)
    cfg = BailingDSparkConfig.load(manifest.snapshot, target_config) if dspark_config is None else dspark_config
    cfg.validate_shard(shard)
    h0, h1 = shard.partition(cfg.num_attention_heads, alignment=1)
    local_heads = h1 - h0
    q_rows = (
        h0 * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim),
        h1 * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim),
    )
    kv_b_rows = (
        h0 * (cfg.qk_nope_head_dim + cfg.v_head_dim),
        h1 * (cfg.qk_nope_head_dim + cfg.v_head_dim),
    )
    v_cols = (h0 * cfg.v_head_dim, h1 * cfg.v_head_dim)
    r0, r1 = shard.partition(cfg.moe_intermediate_size, alignment=16)
    is_sm12x = (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
    )
    use_mxfp8_experts = is_sm12x and (r1 - r0) % 32 == 0

    with DirectWeightLoader(
        manifest,
        device,
        prefixes=("dspark.",),
        progress=progress,
        progress_label="Load DSpark draft weights",
    ) as loader:
        (
            target_norm,
            final_layernorm,
            markov_embedding,
            confidence_head,
            confidence_bias_raw,
        ) = loader.load_tensors(
            (
                "dspark.target_norm.weight",
                "dspark.final_layernorm.weight",
                "dspark.markov_head.markov_w1.weight",
                "dspark.confidence_head.proj.weight",
                "dspark.confidence_head.proj.bias",
            )
        )
        # On SM120/SM121, quantize target_proj [4096, 12288] (100.7 MB -> 51.9 MB MXFP8) and
        # markov_head (sharded [39296, 256] -> 10.06 MB E4M3 under VP TP4, or full [157184, 256]
        # -> 40.9 MB E4M3 when gathered) from transient BF16 loads.
        target_proj_raw = loader.load_tensor("dspark.target_proj.weight", temporary=is_sm12x)
        if is_sm12x:
            target_proj: object = quantize_bf16_linear_as_mxfp8(target_proj_raw, retain_scale_rows=False)
            del target_proj_raw
        else:
            target_proj = target_proj_raw
        shard_markov_head = bool(vocabulary_parallel_sampling and shard.world_size > 1)
        markov_extent = None
        if shard_markov_head:
            v0, v1 = shard.partition(cfg.vocab_size, alignment=64)
            markov_extent = (slice(v0, v1), slice(None))
        markov_head_raw = loader.load_tensor(
            "dspark.markov_head.markov_w2.weight",
            extent=markov_extent,
            temporary=is_sm12x,
        )
        if is_sm12x:
            markov_head: torch.Tensor | RowScaledFP8MarkovWeight = fp8_markov_head(markov_head_raw.contiguous())
            del markov_head_raw
            record_numeric_tensor(markov_head.values)
            record_numeric_tensor(markov_head.scale)
        else:
            markov_head = markov_head_raw
        confidence_bias = persistent_copy(confidence_bias_raw.to(torch.float32))
        record_numeric_tensor(confidence_bias)

        layers = []
        ctx_kv_parts: list[torch.Tensor] = []
        for idx in range(cfg.num_hidden_layers):
            lp = f"dspark.layers.{idx}"
            in_norm, post_norm = loader.load_tensors(
                (
                    f"{lp}.input_layernorm.weight",
                    f"{lp}.post_attention_layernorm.weight",
                )
            )
            # Fuse q_a_proj [1536, 4096] + kv_a_proj_with_mqa [576, 4096] + g_proj [H_local, 4096]
            # into ONE projection (9 -> 3 GEMMs). On SM120/SM121, zero-pad rows to the next
            # multiple of 32 (e.g. 2128/2120 -> 2144) and quantize to MXFP8 (retain_scale_rows=False).
            q_a_raw = loader.load_tensor(f"{lp}.attention.q_a_proj.weight", temporary=True)
            kv_a_raw = loader.load_tensor(f"{lp}.attention.kv_a_proj_with_mqa.weight", temporary=True)
            g_proj_raw = loader.load_tensor(
                f"{lp}.attention.g_proj.weight",
                extent=(slice(h0, h1), slice(None)),
                temporary=True,
            )
            ctx_kv_parts.append(kv_a_raw)
            if is_sm12x:
                qkvg_bf16 = torch.cat((q_a_raw, kv_a_raw, g_proj_raw), dim=0)
                del q_a_raw, g_proj_raw
                unpadded_rows = int(qkvg_bf16.shape[0])
                padded_rows = ((unpadded_rows + 31) // 32) * 32
                if padded_rows > unpadded_rows:
                    qkvg_bf16 = torch.nn.functional.pad(qkvg_bf16, (0, 0, 0, padded_rows - unpadded_rows))
                qkvg_proj: object = quantize_bf16_linear_as_mxfp8(qkvg_bf16, retain_scale_rows=False)
                del qkvg_bf16
            else:
                qkvg_proj = persistent_cat((q_a_raw, kv_a_raw, g_proj_raw), dim=0)
            use_mxfp8_q_b = is_sm12x and (q_rows[1] - q_rows[0]) % 32 == 0 and cfg.q_lora_rank % 32 == 0
            q_b_raw = loader.load_tensor(
                f"{lp}.attention.q_b_proj.weight",
                extent=(slice(*q_rows), slice(None)),
                temporary=use_mxfp8_q_b,
            )
            if use_mxfp8_q_b:
                q_b_proj: object = quantize_bf16_linear_as_mxfp8(q_b_raw, retain_scale_rows=False)
                del q_b_raw
            else:
                q_b_proj = q_b_raw
            use_mxfp8_dense = is_sm12x and (v_cols[1] - v_cols[0]) % 32 == 0 and cfg.hidden_size % 32 == 0
            dense_raw = loader.load_tensor(
                f"{lp}.attention.dense.weight",
                extent=(slice(None), slice(*v_cols)),
                temporary=use_mxfp8_dense,
            )
            if use_mxfp8_dense:
                dense: object = quantize_bf16_linear_as_mxfp8(dense_raw, retain_scale_rows=False)
                del dense_raw
            else:
                dense = dense_raw
            # Pre-absorb kv_b_proj [H_local * 256, 512] into w_kc [H_local, 128, 512] and w_vc [H_local, 512, 128]
            # matching LingV3ForCausalLMDSparkMLA._post_load_mla_weights() and PreparedBailingMLA.
            kv_b = loader.load_tensor(
                f"{lp}.attention.kv_b_proj.weight",
                extent=(slice(*kv_b_rows), slice(None)),
                temporary=True,
            )
            kv_b_unflat = kv_b.view(local_heads, cfg.qk_nope_head_dim + cfg.v_head_dim, cfg.kv_lora_rank)
            w_kc_raw = kv_b_unflat[:, : cfg.qk_nope_head_dim, :].contiguous()
            w_vc_raw = kv_b_unflat[:, cfg.qk_nope_head_dim :, :].transpose(1, 2).contiguous()
            w_kc = persistent_copy(w_kc_raw)
            w_vc = persistent_copy(w_vc_raw)
            record_numeric_tensor(w_kc)
            record_numeric_tensor(w_vc)

            attn = {
                "qkvg_proj": qkvg_proj,
                "q_a_layernorm.weight": loader.load_tensor(f"{lp}.attention.q_a_layernorm.weight"),
                "q_b_proj": q_b_proj,
                "kv_a_layernorm.weight": loader.load_tensor(f"{lp}.attention.kv_a_layernorm.weight"),
                "w_kc": w_kc,
                "w_vc": w_vc,
                "dense": dense,
            }
            router, correction = loader.load_tensors(
                (
                    f"{lp}.mlp.gate.weight",
                    f"{lp}.mlp.gate.expert_bias",
                )
            )
            if correction.dtype != torch.float32:
                correction = persistent_copy(correction.to(torch.float32))
            use_mxfp8_shared = is_sm12x and (r1 - r0) % 32 == 0 and cfg.hidden_size % 32 == 0
            sh_gate = loader.load_tensor(
                f"{lp}.mlp.shared_experts.gate_proj.weight",
                extent=(slice(r0, r1), slice(None)),
                temporary=True,
            )
            sh_up = loader.load_tensor(
                f"{lp}.mlp.shared_experts.up_proj.weight",
                extent=(slice(r0, r1), slice(None)),
                temporary=True,
            )
            sh_down_raw = loader.load_tensor(
                f"{lp}.mlp.shared_experts.down_proj.weight",
                extent=(slice(None), slice(r0, r1)),
                temporary=use_mxfp8_shared,
            )
            if use_mxfp8_shared:
                sh_gu_bf16 = torch.cat((sh_gate, sh_up), dim=0)
                sh_gu = quantize_bf16_linear_as_mxfp8(sh_gu_bf16, retain_scale_rows=False)
                del sh_gu_bf16, sh_gate, sh_up
                sh_down = quantize_bf16_linear_as_mxfp8(sh_down_raw, retain_scale_rows=False)
                del sh_down_raw
                shared = MLPWeights(gate_up=sh_gu, down=sh_down)
            else:
                shared = MLPWeights(gate_up=persistent_cat((sh_gate, sh_up), dim=0), down=sh_down_raw)
            if use_mxfp8_experts:
                experts = _load_bf16_experts_as_mxfp8(
                    loader,
                    lp,
                    num_experts=cfg.num_experts,
                    hidden_size=cfg.hidden_size,
                    intermediate_range=(r0, r1),
                    device=device,
                )
            else:
                gate_up_list, down_list = [], []
                for e in range(cfg.num_experts):
                    ep = f"{lp}.mlp.experts.{e}"
                    eg = loader.load_tensor(f"{ep}.gate_proj.weight", extent=(slice(r0, r1), slice(None)), temporary=True)
                    eu = loader.load_tensor(f"{ep}.up_proj.weight", extent=(slice(r0, r1), slice(None)), temporary=True)
                    ed = loader.load_tensor(f"{ep}.down_proj.weight", extent=(slice(None), slice(r0, r1)), temporary=True)
                    gate_up_list.append(torch.cat((eg, eu), dim=0))
                    down_list.append(ed)
                experts = (
                    persistent_cat([t.unsqueeze(0) for t in gate_up_list], dim=0),
                    persistent_cat([t.unsqueeze(0) for t in down_list], dim=0),
                )

            layers.append(
                DSparkLayerWeights(
                    attention=attn,
                    router=router,
                    correction=correction,
                    shared=shared,
                    experts=experts,
                    input_layernorm=in_norm,
                    post_attention_layernorm=post_norm,
                )
            )
        if is_sm12x:
            # Quantize fused context_kv_proj [1728, 4096] (14.2 MB -> 7.3 MB MXFP8) on SM120/SM121.
            ctx_kv_bf16 = torch.cat(tuple(ctx_kv_parts), dim=0)
            context_kv_proj: object = quantize_bf16_linear_as_mxfp8(ctx_kv_bf16, retain_scale_rows=False)
            del ctx_kv_bf16
        else:
            context_kv_proj = persistent_cat(tuple(ctx_kv_parts), dim=0)

    return BailingDSparkWeights(
        config=cfg,
        shard=shard,
        target_proj=target_proj,
        target_norm=target_norm,
        context_kv_proj=context_kv_proj,
        norm=final_layernorm,
        embedding=target_embedding,
        head=target_head,
        markov_embedding=markov_embedding,
        markov_head=markov_head,
        confidence_head=confidence_head,
        confidence_bias=confidence_bias,
        layers=tuple(layers),
    )
