# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 2 DSpark draft weight loader for ``inclusionAI/Ling-3.3-flash-dspark`` (12.86 GB BF16)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.persistent import persistent_cat
from ignition.preparation.rebuild_manifest import weight_container

from .config import Bailing33Config
from .dspark_config import BailingDSparkConfig


@weight_container(("attention", "router", "correction", "shared", "experts_gate_up", "experts_down", "input_layernorm", "post_attention_layernorm"))
@dataclass(frozen=True)
class DSparkLayerWeights:
    attention: dict[str, torch.Tensor]
    router: torch.Tensor
    correction: torch.Tensor
    shared: MLPWeights
    experts_gate_up: torch.Tensor
    experts_down: torch.Tensor
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor


@weight_container(("target_proj", "target_norm", "final_layernorm", "markov_w1", "markov_w2", "confidence_weight", "confidence_bias", "layers"))
@dataclass(frozen=True)
class BailingDSparkWeights:
    """Complete BF16 weights for the 3-layer DSpark SWA-2048 MLA + 128E MoE draft model."""

    config: BailingDSparkConfig
    shard: TensorParallelShard
    target_proj: torch.Tensor
    target_norm: torch.Tensor
    final_layernorm: torch.Tensor
    markov_w1: torch.Tensor
    markov_w2: torch.Tensor
    confidence_weight: torch.Tensor
    confidence_bias: torch.Tensor
    layers: tuple[DSparkLayerWeights, ...]


def load_dspark_weights(
    manifest,
    device,
    *,
    target_config: Bailing33Config,
    dspark_config: BailingDSparkConfig | None = None,
    shard: TensorParallelShard,
    progress=None,
) -> BailingDSparkWeights:
    """Load ``dspark.*`` BF16 tensors across TP1/TP2/TP4/TP8."""
    cfg = BailingDSparkConfig.load(manifest.snapshot, target_config) if dspark_config is None else dspark_config
    cfg.validate_shard(shard)
    h0, h1 = shard.partition(cfg.num_attention_heads, alignment=1)
    q_rows = (h0 * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), h1 * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim))
    kv_b_rows = (h0 * (cfg.qk_nope_head_dim + cfg.v_head_dim), h1 * (cfg.qk_nope_head_dim + cfg.v_head_dim))
    v_cols = (h0 * cfg.v_head_dim, h1 * cfg.v_head_dim)
    r0, r1 = shard.partition(cfg.moe_intermediate_size, alignment=16)

    with DirectWeightLoader(
        manifest,
        device,
        prefixes=("dspark.",),
        progress=progress,
        progress_label="Load DSpark draft weights",
    ) as loader:
        (
            target_proj,
            target_norm,
            final_layernorm,
            markov_w1,
            markov_w2,
            confidence_weight,
            confidence_bias,
        ) = loader.load_tensors((
            "dspark.target_proj.weight",
            "dspark.target_norm.weight",
            "dspark.final_layernorm.weight",
            "dspark.markov_head.markov_w1.weight",
            "dspark.markov_head.markov_w2.weight",
            "dspark.confidence_head.proj.weight",
            "dspark.confidence_head.proj.bias",
        ))

        layers = []
        for idx in range(cfg.num_hidden_layers):
            lp = f"dspark.layers.{idx}"
            in_norm, post_norm = loader.load_tensors((
                f"{lp}.input_layernorm.weight",
                f"{lp}.post_attention_layernorm.weight",
            ))
            attn = {
                "q_a_proj": loader.load_tensor(f"{lp}.attention.q_a_proj.weight"),
                "q_a_layernorm.weight": loader.load_tensor(f"{lp}.attention.q_a_layernorm.weight"),
                "q_b_proj": loader.load_tensor(f"{lp}.attention.q_b_proj.weight", extent=(slice(*q_rows), slice(None))),
                "kv_a_proj_with_mqa": loader.load_tensor(f"{lp}.attention.kv_a_proj_with_mqa.weight"),
                "kv_a_layernorm.weight": loader.load_tensor(f"{lp}.attention.kv_a_layernorm.weight"),
                "kv_b_proj": loader.load_tensor(f"{lp}.attention.kv_b_proj.weight", extent=(slice(*kv_b_rows), slice(None))),
                "g_proj": loader.load_tensor(f"{lp}.attention.g_proj.weight", extent=(slice(h0, h1), slice(None))),
                "dense": loader.load_tensor(f"{lp}.attention.dense.weight", extent=(slice(None), slice(*v_cols))),
            }
            router, correction = loader.load_tensors((
                f"{lp}.mlp.gate.weight",
                f"{lp}.mlp.gate.expert_bias",
            ))
            sh_gate = loader.load_tensor(
                f"{lp}.mlp.shared_experts.gate_proj.weight", extent=(slice(r0, r1), slice(None)), temporary=True
            )
            sh_up = loader.load_tensor(
                f"{lp}.mlp.shared_experts.up_proj.weight", extent=(slice(r0, r1), slice(None)), temporary=True
            )
            sh_down = loader.load_tensor(
                f"{lp}.mlp.shared_experts.down_proj.weight", extent=(slice(None), slice(r0, r1))
            )
            shared = MLPWeights(gate_up=persistent_cat((sh_gate, sh_up), dim=0), down=sh_down)

            gate_up_list, down_list = [], []
            for e in range(cfg.num_experts):
                ep = f"{lp}.mlp.experts.{e}"
                eg = loader.load_tensor(f"{ep}.gate_proj.weight", extent=(slice(r0, r1), slice(None)), temporary=True)
                eu = loader.load_tensor(f"{ep}.up_proj.weight", extent=(slice(r0, r1), slice(None)), temporary=True)
                ed = loader.load_tensor(f"{ep}.down_proj.weight", extent=(slice(None), slice(r0, r1)), temporary=True)
                gate_up_list.append(torch.cat((eg, eu), dim=0))
                down_list.append(ed)
            experts_gate_up = persistent_cat([t.unsqueeze(0) for t in gate_up_list], dim=0)
            experts_down = persistent_cat([t.unsqueeze(0) for t in down_list], dim=0)

            layers.append(
                DSparkLayerWeights(
                    attention=attn,
                    router=router,
                    correction=correction,
                    shared=shared,
                    experts_gate_up=experts_gate_up,
                    experts_down=experts_down,
                    input_layernorm=in_norm,
                    post_attention_layernorm=post_norm,
                )
            )

    return BailingDSparkWeights(
        config=cfg,
        shard=shard,
        target_proj=target_proj,
        target_norm=target_norm,
        final_layernorm=final_layernorm,
        markov_w1=markov_w1,
        markov_w2=markov_w2,
        confidence_weight=confidence_weight,
        confidence_bias=confidence_bias,
        layers=tuple(layers),
    )
