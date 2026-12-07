# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local checkpoint loading for Amazon-FMR/Ergo-dspark BF16 / SM120 MXFP8 draft weights."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import torch

from hyperflare_recipes.components.markov_sampling import fp8_markov_head
from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.checkpoint import IndexedCheckpoint, _read_header, inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .dspark_config import DSparkConfig


class _SingleFileCheckpoint(IndexedCheckpoint):
    @property
    def index_path(self):
        return None


def _inspect_draft_checkpoint(snapshot: Path) -> IndexedCheckpoint:
    snapshot = Path(snapshot)
    if (snapshot / "model.safetensors.index.json").is_file():
        return inspect_indexed_checkpoint(snapshot)
    single = snapshot / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"Ergo DSpark checkpoint requires model.safetensors in {snapshot}")
    shard, tensors = _read_header(single, "model.safetensors")
    return _SingleFileCheckpoint(snapshot, tensors, (shard,))


def _validate_checkpoint(manifest: IndexedCheckpoint, config: DSparkConfig) -> None:
    hidden = config.hidden
    q_width = config.heads * config.head_dim
    kv_width = config.kv_heads * config.head_dim
    expected: dict[str, tuple[int, ...]] = {
        "fc.weight": (hidden, len(config.auxiliary_layers) * hidden),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
        "markov_head.markov_w1.weight": (config.text["vocab_size"], config.markov_rank),
        "markov_head.markov_w2.weight": (config.text["vocab_size"], config.markov_rank),
    }
    if config.enable_confidence_head:
        conf_in = hidden + (config.markov_rank if config.confidence_head_with_markov else 0)
        expected["confidence_head.proj.weight"] = (1, conf_in)
        expected["confidence_head.proj.bias"] = (1,)
    for index in range(config.layers):
        prefix = f"layers.{index}"
        expected[f"{prefix}.self_attn.q_proj.weight"] = (q_width, hidden)
        expected[f"{prefix}.self_attn.k_proj.weight"] = (kv_width, hidden)
        expected[f"{prefix}.self_attn.v_proj.weight"] = (kv_width, hidden)
        expected[f"{prefix}.self_attn.o_proj.weight"] = (hidden, q_width)
        expected[f"{prefix}.self_attn.q_norm.weight"] = (config.head_dim,)
        expected[f"{prefix}.self_attn.k_norm.weight"] = (config.head_dim,)
        expected[f"{prefix}.input_layernorm.weight"] = (hidden,)
        expected[f"{prefix}.post_attention_layernorm.weight"] = (hidden,)
        expected[f"{prefix}.mlp.gate_proj.weight"] = (config.intermediate, hidden)
        expected[f"{prefix}.mlp.up_proj.weight"] = (config.intermediate, hidden)
        expected[f"{prefix}.mlp.down_proj.weight"] = (hidden, config.intermediate)

    missing = expected.keys() - manifest.tensors.keys()
    extra = manifest.tensors.keys() - expected.keys()
    if missing or extra:
        raise ValueError(
            f"Ergo DSpark tensor coverage differs from its configuration: "
            f"missing={sorted(missing)}, unexpected={sorted(extra)}"
        )
    for name, shape in expected.items():
        tensor = manifest.tensors[name]
        if tensor.dtype != "BF16" or tuple(tensor.shape) != shape:
            raise ValueError(
                f"Ergo DSpark {name} requires BF16 shape {shape}, found {tensor.dtype} {tuple(tensor.shape)}"
            )


@weight_container(("qkv", "output", "query_norm", "key_norm", "input_norm", "post_attention_norm", "mlp"))
@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: object
    output: object
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container((
    "projection",
    "hidden_norm",
    "context_kv",
    "norm",
    "markov_embedding",
    "markov_head",
    "confidence_head",
    "confidence_bias",
    "layers",
))
@dataclass(frozen=True)
class DraftWeights:
    """Rank-local Ergo DSpark weights sharing target embedding and vocabulary head."""

    projection: tuple[object, ...]
    hidden_norm: torch.Tensor
    context_kv: object
    norm: torch.Tensor
    markov_embedding: torch.Tensor
    markov_head: object
    confidence_head: torch.Tensor | None
    confidence_bias: torch.Tensor | None
    layers: tuple[DraftLayerWeights, ...]
    draft_head: object | None = None

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        config,
        device,
        shard,
        *,
        progress=None,
        host_arena=None,
        dense_mxfp8: bool | None = None,
    ) -> DraftWeights:
        from .weights import is_dense_mxfp8_enabled, maybe_quantize_mxfp8

        d = config.draft
        if d is None:
            raise ValueError("Ergo ModelConfig has no attached DSparkConfig")
        d.validate_shard(shard)
        manifest = _inspect_draft_checkpoint(Path(snapshot))
        _validate_checkpoint(manifest, d)

        dev = torch.device(device)
        use_dense_mxfp8 = (
            is_dense_mxfp8_enabled(default=False, device=dev) if dense_mxfp8 is None else bool(dense_mxfp8 and dev.type == "cuda")
        )
        raw_fp8_markov = os.environ.get("FLARE_ERGO_FP8_MARKOV", "").strip().lower()
        use_fp8_markov = (
            (use_dense_mxfp8 if not raw_fp8_markov else (raw_fp8_markov not in ("0", "false", "no", "off")))
            and dev.type == "cuda"
        )

        hidden = config.hidden
        local_q, local_kv = d.local_heads(shard)
        q_start = shard.rank * local_q * d.head_dim
        q_rows = (q_start, q_start + local_q * d.head_dim)
        kv_h0, kv_h1 = d.kv_head_range(shard)
        kv_rows = (kv_h0 * d.head_dim, kv_h1 * d.head_dim)
        hidden_rows = shard.partition(hidden, alignment=64)
        intermediate = shard.partition(d.intermediate, alignment=32)

        layers: list[DraftLayerWeights] = []
        context_rows: list[torch.Tensor] = []
        with DirectWeightLoader(manifest, dev, progress=progress, progress_label="Load draft weights") as loader:
            def matrix(name: str, rows=None, columns=None, *, temporary: bool = False) -> torch.Tensor:
                value = loader.load_tensor(
                    name + ".weight",
                    extent=(slice(*(rows or (None, None))), slice(*(columns or (None, None)))),
                    temporary=temporary,
                )
                if value.dtype != torch.bfloat16 or value.ndim != 2:
                    raise ValueError(f"Ergo DSpark requires BF16 matrix {name}")
                return value

            def pack_linear(w: torch.Tensor):
                return maybe_quantize_mxfp8(w) if use_dense_mxfp8 else w

            # Slice fc.weight per auxiliary tap so PreparedDecoder accumulates each tap
            # immediately into [tokens, local_hidden] instead of retaining all 5 [tokens, hidden] taps.
            projection = tuple(
                pack_linear(
                    matrix("fc", rows=hidden_rows, columns=(slot * hidden, (slot + 1) * hidden), temporary=use_dense_mxfp8)
                )
                for slot in range(len(d.auxiliary_layers))
            )
            hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
            for vec in (hidden_norm, norm):
                record_numeric_tensor(vec)

            for index in range(d.layers):
                prefix = f"layers.{index}"
                q = matrix(f"{prefix}.self_attn.q_proj", rows=q_rows, temporary=True)
                k = matrix(f"{prefix}.self_attn.k_proj", rows=kv_rows, temporary=True)
                v = matrix(f"{prefix}.self_attn.v_proj", rows=kv_rows, temporary=True)
                qkv = pack_linear(torch.cat((q, k, v), dim=0) if use_dense_mxfp8 else persistent_cat((q, k, v)))
                context_rows.extend((k, v))
                output = pack_linear(matrix(f"{prefix}.self_attn.o_proj", columns=q_rows, temporary=use_dense_mxfp8))
                query_norm, key_norm, input_norm, post_norm = loader.load_tensors((
                    f"{prefix}.self_attn.q_norm.weight",
                    f"{prefix}.self_attn.k_norm.weight",
                    f"{prefix}.input_layernorm.weight",
                    f"{prefix}.post_attention_layernorm.weight",
                ))
                for vec in (query_norm, key_norm, input_norm, post_norm):
                    record_numeric_tensor(vec)
                gate = matrix(f"{prefix}.mlp.gate_proj", rows=intermediate, temporary=True)
                up = matrix(f"{prefix}.mlp.up_proj", rows=intermediate, temporary=True)
                gate_up = pack_linear(
                    torch.cat((gate, up), dim=0) if use_dense_mxfp8 else persistent_cat((gate, up))
                )
                down = pack_linear(matrix(f"{prefix}.mlp.down_proj", columns=intermediate, temporary=use_dense_mxfp8))
                layers.append(
                    DraftLayerWeights(
                        qkv=qkv,
                        output=output,
                        query_norm=query_norm,
                        key_norm=key_norm,
                        input_norm=input_norm,
                        post_attention_norm=post_norm,
                        mlp=MLPWeights(gate_up, down),
                    )
                )
            context_kv = pack_linear(
                torch.cat(context_rows, dim=0) if use_dense_mxfp8 else persistent_cat(context_rows)
            )
            context_rows.clear()

            if host_arena is not None:
                me_tmp = matrix("markov_head.markov_w1", temporary=True)
                _, markov_embedding = host_arena.tensor(me_tmp, alignment=4096)
                del me_tmp
            else:
                markov_embedding = matrix("markov_head.markov_w1")

            # Keep markov_w2 on RowScaledFP8MarkovWeight (upstream fp8_markov_head) so fused Markov
            # sampling in parallel_draft.py remains active with exact FP32 transition logits.
            if use_fp8_markov:
                mh_tmp = matrix("markov_head.markov_w2", temporary=True)
                markov_head = fp8_markov_head(mh_tmp.contiguous())
                del mh_tmp
            else:
                markov_head = matrix("markov_head.markov_w2")

            # confidence_head has shape (1, 8448) (N=1, not 64-aligned) -> always stays BF16.
            confidence_head = confidence_bias = None
            if d.enable_confidence_head:
                confidence_head = matrix("confidence_head.proj")
                confidence_bias = loader.load_tensor("confidence_head.proj.bias")
                record_numeric_tensor(confidence_head)
                record_numeric_tensor(confidence_bias)

        return cls(
            projection=projection,
            hidden_norm=hidden_norm,
            context_kv=context_kv,
            norm=norm,
            markov_embedding=markov_embedding,
            markov_head=markov_head,
            confidence_head=confidence_head,
            confidence_bias=confidence_bias,
            layers=tuple(layers),
        )
