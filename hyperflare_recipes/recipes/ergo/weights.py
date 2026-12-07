# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local checkpoint loading for Amazon-FMR/Ergo (MXFP4, MXFP8, and Mia-AiLab EXL3)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property
import json
import os
from pathlib import Path

import torch

from hyperflare_recipes.components.vocabulary import mxfp8_draft_head
from hyperflare_recipes.components.weights import DirectWeightLoader, quantize_bf16_linear_as_mxfp8
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig
from .exl3_loader import (
    Exl3RoutedExpertsWeights,
    load_exl3_mcg_layer_experts,
    resolve_exl3_elastic_slots,
)
from .residual import residual_coefficients

try:
    from ignition.preparation.packed_host_weights import PackedHostWeights
except ImportError:  # pragma: no cover - fallback when running against older ignition
    PackedHostWeights = None


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def is_dense_mxfp8_enabled(*, default: bool = False, device: torch.device | str | None = None) -> bool:
    """Return whether native SM120 MXFP8 quantization is enabled for dense/attention/shared/DSpark weights."""
    raw = os.environ.get("FLARE_ERGO_DENSE_MXFP8", "").strip().lower()
    explicit = bool(raw)
    enabled = default if not explicit else (raw not in ("0", "false", "no", "off"))
    if not enabled:
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(dev))
        if cap < (12, 0):
            if explicit:
                raise ValueError(f"FLARE_ERGO_DENSE_MXFP8=1 requires SM120+ GPU, got sm_{cap[0]}{cap[1]}")
            return False
    return True


def is_mxfp8_head_enabled(*, default: bool = False, device: torch.device | str | None = None) -> bool:
    """Return whether optional MXFP8 lm_head quantization (``FLARE_ERGO_MXFP8_HEAD=1``) is enabled."""
    raw = os.environ.get("FLARE_ERGO_MXFP8_HEAD", "").strip().lower()
    explicit = bool(raw)
    enabled = default if not explicit else (raw not in ("0", "false", "no", "off"))
    if not enabled:
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(dev))
        if cap < (12, 0):
            if explicit:
                raise ValueError(f"FLARE_ERGO_MXFP8_HEAD=1 requires SM120+ GPU, got sm_{cap[0]}{cap[1]}")
            return False
    return True


def is_host_embedding_enabled(*, default: bool = False) -> bool:
    return _parse_bool_env("FLARE_ERGO_HOST_EMBEDDING", default)


def is_host_markov_embedding_enabled(*, default: bool = False) -> bool:
    return _parse_bool_env("FLARE_ERGO_HOST_MARKOV_EMBEDDING", default)


def maybe_quantize_mxfp8(weight: torch.Tensor):
    """Quantize an aligned 2D BF16 CUDA linear weight to native SM120 MXFP8, or retain BF16."""
    if (
        weight.is_cuda
        and weight.ndim == 2
        and weight.dtype == torch.bfloat16
        and weight.shape[0] >= 64
        and weight.shape[0] % 64 == 0
        and weight.shape[1] >= 32
        and weight.shape[1] % 32 == 0
    ):
        return quantize_bf16_linear_as_mxfp8(weight.contiguous())
    out = persistent_copy(weight.contiguous()) if weight.is_cuda else weight.contiguous()
    if weight.is_cuda:
        record_numeric_tensor(out)
    return out


@weight_container(("wqkv", "wo", "q_norm", "k_norm"))
@dataclass(frozen=True)
class AttentionWeights:
    wqkv: object
    wo: object
    q_norm: torch.Tensor
    k_norm: torch.Tensor


@weight_container(("up", "down"))
@dataclass(frozen=True)
class DenseFeedForwardWeights:
    up: object
    down: object


@weight_container(("router", "router_bias", "experts", "expert_output_norm", "shared_up", "shared_down", "shared_output_norm"))
@dataclass(frozen=True)
class MoEFeedForwardWeights:
    router: torch.Tensor
    router_bias: torch.Tensor
    experts: object
    expert_output_norm: torch.Tensor
    shared_up: object
    shared_down: object
    shared_output_norm: torch.Tensor


@weight_container((
    "attention",
    "feed_forward",
    "attention_norm",
    "post_attention_norm",
    "post_attention_branch_coef",
    "post_attention_residual_coef",
    "ffn_norm",
    "post_ffn_norm",
    "post_ffn_branch_coef",
    "post_ffn_residual_coef",
))
@dataclass(frozen=True)
class LayerWeights:
    attention: AttentionWeights
    feed_forward: DenseFeedForwardWeights | MoEFeedForwardWeights
    attention_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    post_attention_branch_coef: torch.Tensor
    post_attention_residual_coef: torch.Tensor
    ffn_norm: torch.Tensor
    post_ffn_norm: torch.Tensor
    post_ffn_branch_coef: torch.Tensor
    post_ffn_residual_coef: torch.Tensor


@weight_container(("embedding", "norm", "head", "layers", "draft"))
@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: object | None = None
    host_weights: object | None = None
    mapped_host_bytes: int = 0
    elastic_min_slots: int | None = None

    @property
    def is_exl3(self) -> bool:
        return any(
            isinstance(layer.feed_forward, MoEFeedForwardWeights)
            and isinstance(layer.feed_forward.experts, Exl3RoutedExpertsWeights)
            for layer in self.layers
        )

    @property
    def is_ep(self) -> bool:
        return any(
            isinstance(layer.feed_forward, MoEFeedForwardWeights)
            and bool(getattr(layer.feed_forward.experts, "is_ep", False))
            for layer in self.layers
        )

    @property
    def is_ep8(self) -> bool:
        return any(
            isinstance(layer.feed_forward, MoEFeedForwardWeights)
            and bool(getattr(layer.feed_forward.experts, "is_ep8", False))
            for layer in self.layers
        )

    def reset_expert_caches_for_export(self) -> None:
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and hasattr(ffn.experts, "reset_lru_for_export"):
                ffn.experts.reset_lru_for_export()

    def expert_cache_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        ranges: list[tuple[int, int]] = []
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and hasattr(ffn.experts, "decode_lru_zero_ranges"):
                ranges.extend(ffn.experts.decode_lru_zero_ranges())
        return tuple(ranges)

    @classmethod
    def _load_exl3_mcg(cls, manifest, device, *, shard, progress=None, core_storage=None, draft_snapshot=None):
        from safetensors import safe_open

        dev = torch.device(device)
        before = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
        snapshot = Path(manifest.snapshot)
        config = ModelConfig.load(snapshot, draft_snapshot=draft_snapshot)
        config.validate_shard(shard)

        ep_size = int(shard.world_size)
        if ep_size < 2 or config.num_experts % ep_size != 0:
            raise ValueError(
                f"Mia-AiLab EXL3 requires EP world_size >= 2 dividing num_experts={config.num_experts}, got {ep_size}"
            )
        e_local = config.num_experts // ep_size
        quant = config.quantization or {}
        bpp = quant.get("bits_per_projection") or {}
        bits_up = int(bpp.get("up_proj", 2))
        bits_dn = int(bpp.get("down_proj", 3))
        up_slot_bytes = (config.moe_intermediate_size * config.hidden * bits_up) // 8
        down_slot_bytes = (config.hidden * config.moe_intermediate_size * bits_dn) // 8
        max_slots, elastic_min_slots = resolve_exl3_elastic_slots(
            num_local_experts=e_local,
            up_slot_bytes=up_slot_bytes,
            down_slot_bytes=down_slot_bytes,
        )

        use_dense_mxfp8 = is_dense_mxfp8_enabled(default=True, device=dev)
        use_mxfp8_head = is_mxfp8_head_enabled(default=False, device=dev)
        use_host_emb = is_host_embedding_enabled(default=True) and core_storage is not None and PackedHostWeights is not None
        use_host_markov = (
            is_host_markov_embedding_enabled(default=True)
            and core_storage is not None
            and PackedHostWeights is not None
        )

        host_arena = None
        if core_storage is not None and PackedHostWeights is not None:
            host_arena = PackedHostWeights(
                core_storage,
                chunk_bytes=3 << 30,
                alignment=4096,
                name_prefix="ergo-exl3-mia-host",
            )

        def _pack_dense(w_cpu: torch.Tensor):
            w_dev = w_cpu.contiguous().to(device=dev)
            if use_dense_mxfp8:
                return maybe_quantize_mxfp8(w_dev)
            t = persistent_copy(w_dev) if dev.type == "cuda" else w_dev
            if dev.type == "cuda":
                record_numeric_tensor(t)
            return t

        def _pack_head(w_cpu: torch.Tensor):
            w_dev = w_cpu.contiguous().to(device=dev)
            if use_mxfp8_head:
                return mxfp8_draft_head(w_dev)
            t = persistent_copy(w_dev) if dev.type == "cuda" else w_dev
            if dev.type == "cuda":
                record_numeric_tensor(t)
            return t

        def _copy_f32(w_cpu: torch.Tensor) -> torch.Tensor:
            t = w_cpu.to(device=dev, dtype=torch.float32).contiguous()
            if dev.type == "cuda":
                t = persistent_copy(t)
                record_numeric_tensor(t)
            return t

        wm = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        open_cache: dict[str, object] = {}

        def _open_shard(key: str):
            fname = wm[key]
            f = open_cache.get(fname)
            if f is None:
                f = safe_open(str(snapshot / fname), framework="pt", device="cpu")
                open_cache[fname] = f
            return f

        loading = nullcontext if (core_storage is None or dev.type != "cuda") else core_storage.transient
        try:
            with loading():
                h0, h1 = shard.partition(config.hidden)
                v0, v1, v_width = config.vocabulary_partition(shard)

                emb_s = _open_shard("tok_embeddings.weight").get_slice("tok_embeddings.weight")
                emb_cpu = torch.empty((config.vocabulary, h1 - h0), dtype=torch.float32)
                for r0 in range(0, config.vocabulary, 16384):
                    r1 = min(config.vocabulary, r0 + 16384)
                    emb_cpu[r0:r1].copy_(emb_s[r0:r1, h0:h1].to(torch.float32))
                if use_host_emb and host_arena is not None:
                    hv_emb, embedding = host_arena.allocate(tuple(emb_cpu.shape), torch.float32, alignment=4096)
                    hv_emb.copy_(emb_cpu)
                else:
                    embedding = _copy_f32(emb_cpu)
                del emb_cpu

                norm = _copy_f32(_open_shard("norm.weight").get_tensor("norm.weight"))

                head_s = _open_shard("output.weight").get_slice("output.weight")
                head_cpu = torch.zeros((v_width, config.hidden), dtype=torch.bfloat16)
                head_cpu[: v1 - v0].copy_(head_s[v0:v1, :].to(torch.bfloat16))
                head = _pack_head(head_cpu)
                del head_cpu

                layers_list: list[LayerWeights] = []
                for layer_idx in range(config.layers):
                    pfx = f"layers.{layer_idx}"
                    a = config.attention(layer_idx)
                    dim = a.key_dim
                    q0, q1 = shard.partition(a.heads)
                    k0, k1 = shard.replicated_partition(a.kv_heads)
                    q_total = a.heads * dim
                    kv_total = a.kv_heads * dim

                    wqkv_s = _open_shard(f"{pfx}.attention.wqkv.weight").get_slice(f"{pfx}.attention.wqkv.weight")
                    wqkv_cpu = torch.cat((
                        wqkv_s[q0 * dim : q1 * dim, :],
                        wqkv_s[q_total + k0 * dim : q_total + k1 * dim, :],
                        wqkv_s[q_total + kv_total + k0 * dim : q_total + kv_total + k1 * dim, :],
                    ), dim=0)
                    wo_s = _open_shard(f"{pfx}.attention.wo.weight").get_slice(f"{pfx}.attention.wo.weight")
                    wo_cpu = wo_s[:, q0 * dim : q1 * dim]

                    attn = AttentionWeights(
                        wqkv=_pack_dense(wqkv_cpu),
                        wo=_pack_dense(wo_cpu),
                        q_norm=_copy_f32(_open_shard(f"{pfx}.attention.q_norm.weight").get_tensor(f"{pfx}.attention.q_norm.weight")),
                        k_norm=_copy_f32(_open_shard(f"{pfx}.attention.k_norm.weight").get_tensor(f"{pfx}.attention.k_norm.weight")),
                    )
                    del wqkv_cpu, wo_cpu

                    attn_norm = _copy_f32(_open_shard(f"{pfx}.attention_norm.weight").get_tensor(f"{pfx}.attention_norm.weight"))
                    post_attn_norm = _copy_f32(_open_shard(f"{pfx}.post_attention_norm.weight").get_tensor(f"{pfx}.post_attention_norm.weight"))
                    ffn_norm = _copy_f32(_open_shard(f"{pfx}.ffn_norm.weight").get_tensor(f"{pfx}.ffn_norm.weight"))
                    post_ffn_norm = _copy_f32(_open_shard(f"{pfx}.post_ffn_norm.weight").get_tensor(f"{pfx}.post_ffn_norm.weight"))

                    pa_b, pa_r = residual_coefficients(
                        _open_shard(f"{pfx}.post_attention_residual.scale").get_tensor(f"{pfx}.post_attention_residual.scale")
                    )
                    pf_b, pf_r = residual_coefficients(
                        _open_shard(f"{pfx}.post_ffn_residual.scale").get_tensor(f"{pfx}.post_ffn_residual.scale")
                    )
                    pa_b_dev = _copy_f32(pa_b)
                    pa_r_dev = _copy_f32(pa_r)
                    pf_b_dev = _copy_f32(pf_b)
                    pf_r_dev = _copy_f32(pf_r)
                    del pa_b, pa_r, pf_b, pf_r

                    if not config.is_moe_layer(layer_idx):
                        d0, d1 = shard.partition(config.first_dense_intermediate_size, alignment=64)
                        up_s = _open_shard(f"{pfx}.feed_forward.up.weight").get_slice(f"{pfx}.feed_forward.up.weight")
                        dn_s = _open_shard(f"{pfx}.feed_forward.down.weight").get_slice(f"{pfx}.feed_forward.down.weight")
                        ffn = DenseFeedForwardWeights(
                            up=_pack_dense(up_s[d0:d1, :]),
                            down=_pack_dense(dn_s[:, d0:d1]),
                        )
                    else:
                        # gate_kernel, shared_up_proj, and shared_down_proj are stored [in, out] in Ergo checkpoints.
                        gate_raw = _open_shard(f"{pfx}.feed_forward.gate_kernel").get_tensor(f"{pfx}.feed_forward.gate_kernel")
                        router_tmp = gate_raw.t().contiguous().to(device=dev)
                        if dev.type == "cuda":
                            router_t = persistent_copy(router_tmp)
                            record_numeric_tensor(router_t)
                            del router_tmp
                        else:
                            router_t = router_tmp
                        router_bias = _copy_f32(_open_shard(f"{pfx}.feed_forward.router_bias").get_tensor(f"{pfx}.feed_forward.router_bias"))

                        s0, s1 = shard.partition(config.shared_intermediate_size, alignment=64)
                        sh_up_s = _open_shard(f"{pfx}.feed_forward.shared_up_proj").get_slice(f"{pfx}.feed_forward.shared_up_proj")
                        sh_dn_s = _open_shard(f"{pfx}.feed_forward.shared_down_proj").get_slice(f"{pfx}.feed_forward.shared_down_proj")
                        shared_up = _pack_dense(sh_up_s[:, s0:s1].t())
                        shared_down = _pack_dense(sh_dn_s[s0:s1, :].t())
                        shared_out_norm = _copy_f32(
                            _open_shard(f"{pfx}.feed_forward.shared_expert_output_norm.scale").get_tensor(
                                f"{pfx}.feed_forward.shared_expert_output_norm.scale"
                            )
                        )

                        # EP-sharded expert_output_norm: [256, 8192] -> [E_local, 8192] (saves 378 MiB/GPU at EP4).
                        eon_s = _open_shard(f"{pfx}.feed_forward.expert_output_norm.scale").get_slice(
                            f"{pfx}.feed_forward.expert_output_norm.scale"
                        )
                        eon_local = _copy_f32(eon_s[shard.rank * e_local : (shard.rank + 1) * e_local, :])

                        experts = load_exl3_mcg_layer_experts(
                            snapshot,
                            layer_idx,
                            config,
                            shard=shard,
                            device=dev,
                            max_slots=max_slots,
                            elastic_min_slots=elastic_min_slots,
                            out_norm_local=eon_local,
                            core_storage=core_storage,
                            host_arena=host_arena,
                        )
                        ffn = MoEFeedForwardWeights(
                            router=router_t,
                            router_bias=router_bias,
                            experts=experts,
                            expert_output_norm=eon_local,
                            shared_up=shared_up,
                            shared_down=shared_down,
                            shared_output_norm=shared_out_norm,
                        )

                    layers_list.append(
                        LayerWeights(
                            attention=attn,
                            feed_forward=ffn,
                            attention_norm=attn_norm,
                            post_attention_norm=post_attn_norm,
                            post_attention_branch_coef=pa_b_dev,
                            post_attention_residual_coef=pa_r_dev,
                            ffn_norm=ffn_norm,
                            post_ffn_norm=post_ffn_norm,
                            post_ffn_branch_coef=pf_b_dev,
                            post_ffn_residual_coef=pf_r_dev,
                        )
                    )
        finally:
            open_cache.clear()

        mapped_host_bytes = 0
        if use_host_emb and host_arena is not None:
            mapped_host_bytes += int(embedding.nbytes)
        for layer in layers_list:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and isinstance(ffn.experts, Exl3RoutedExpertsWeights):
                if ffn.experts.host_w_up is not None:
                    mapped_host_bytes += int(ffn.experts.host_w_up.nbytes)
                if ffn.experts.host_w_dn is not None:
                    mapped_host_bytes += int(ffn.experts.host_w_dn.nbytes)

        draft = None
        if draft_snapshot is not None:
            from .dspark_weights import DraftWeights

            with loading():
                draft = DraftWeights.load(
                    draft_snapshot,
                    config,
                    dev,
                    shard,
                    progress=progress,
                    host_arena=host_arena if use_host_markov else None,
                    dense_mxfp8=use_dense_mxfp8,
                )
            if use_host_markov and host_arena is not None:
                mapped_host_bytes += int(draft.markov_embedding.nbytes)

        if host_arena is not None:
            host_arena.freeze()

        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=tuple(layers_list),
            allocated_bytes=(allocated_tensor_bytes(dev) - before) if dev.type == "cuda" else 0,
            draft=draft,
            host_weights=host_arena,
            mapped_host_bytes=mapped_host_bytes,
            elastic_min_slots=elastic_min_slots,
        )

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, core_storage=None, draft_snapshot=None):
        cfg_probe = ModelConfig.load(manifest.snapshot, draft_snapshot=draft_snapshot)
        if cfg_probe.expert_quantization == "exl3":
            return cls._load_exl3_mcg(
                manifest,
                device,
                shard=shard,
                progress=progress,
                core_storage=core_storage,
                draft_snapshot=draft_snapshot,
            )

        dev = torch.device(device)
        before = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
        use_dense_mxfp8 = is_dense_mxfp8_enabled(default=False, device=dev)
        use_mxfp8_head = is_mxfp8_head_enabled(default=False, device=dev)
        use_host_emb = is_host_embedding_enabled(default=False) and core_storage is not None and PackedHostWeights is not None
        use_host_markov = (
            is_host_markov_embedding_enabled(default=False)
            and core_storage is not None
            and PackedHostWeights is not None
        )
        host_arena = None
        if (use_host_emb or use_host_markov) and core_storage is not None and PackedHostWeights is not None:
            host_arena = PackedHostWeights(
                core_storage,
                chunk_bytes=2 << 30,
                alignment=4096,
                name_prefix="ergo-host",
            )

        loading = nullcontext if (core_storage is None or dev.type != "cuda") else core_storage.transient
        with loading(), ErgoWeightLoader(
            manifest,
            dev,
            shard=shard,
            progress=progress,
            draft_snapshot=draft_snapshot,
            dense_mxfp8=use_dense_mxfp8,
        ) as loader:
            config = loader.config
            h0, h1 = shard.partition(config.hidden)
            if use_host_emb and host_arena is not None:
                emb_tmp = loader.load_tensor("tok_embeddings.weight", extent=(slice(None), slice(h0, h1)), temporary=True)
                if emb_tmp.dtype != torch.float32:
                    raise ValueError(f"Ergo tok_embeddings.weight must be FP32, got {emb_tmp.dtype}")
                _, embedding = host_arena.tensor(emb_tmp, alignment=4096)
                del emb_tmp
            else:
                embedding = loader.load_tensor("tok_embeddings.weight", extent=(slice(None), slice(h0, h1)))
                if embedding.dtype != torch.float32:
                    raise ValueError(f"Ergo tok_embeddings.weight must be FP32, got {embedding.dtype}")
            norm = loader.load_tensor("norm.weight")
            if norm.dtype != torch.float32 or norm.shape != (config.hidden,):
                raise ValueError("Ergo final norm.weight must be FP32 [hidden_size]")
            v0, v1, width = config.vocabulary_partition(shard)
            head_src = loader._sources["output.weight"]
            if head_src.dtype != torch.bfloat16 or head_src.shape != (config.vocabulary, config.hidden):
                raise ValueError("Ergo output.weight must be BF16 [vocab_size, hidden_size]")
            if use_mxfp8_head:
                head_tmp = torch.zeros((width, config.hidden), dtype=torch.bfloat16, device=dev)
                loader._copy(head_tmp[: v1 - v0], head_src[v0:v1])
                loader._session.flush()
                head = mxfp8_draft_head(head_tmp)
                del head_tmp
            else:
                head = persistent_zeros((width, config.hidden), dtype=torch.bfloat16, device=dev)
                loader._copy(head[: v1 - v0], head_src[v0:v1])
                loader._session.flush()
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
        draft = None
        mapped_host_bytes = int(embedding.nbytes) if (use_host_emb and host_arena is not None) else 0
        if draft_snapshot is not None:
            from .dspark_weights import DraftWeights

            with loading():
                draft = DraftWeights.load(
                    draft_snapshot,
                    config,
                    dev,
                    shard,
                    progress=progress,
                    host_arena=host_arena if use_host_markov else None,
                    dense_mxfp8=use_dense_mxfp8,
                )
            if use_host_markov and host_arena is not None:
                mapped_host_bytes += int(draft.markov_embedding.nbytes)
        if host_arena is not None:
            host_arena.freeze()
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=layers,
            allocated_bytes=(allocated_tensor_bytes(dev) - before) if dev.type == "cuda" else 0,
            draft=draft,
            host_weights=host_arena,
            mapped_host_bytes=mapped_host_bytes,
        )


class ErgoWeightLoader(DirectWeightLoader):
    def __init__(
        self,
        manifest,
        device,
        *,
        shard,
        progress=None,
        prefixes=None,
        draft_snapshot=None,
        dense_mxfp8: bool = False,
    ):
        super().__init__(manifest, device, progress=progress, prefixes=prefixes)
        self.config = ModelConfig.load(manifest.snapshot, draft_snapshot=draft_snapshot)
        self.shard = shard
        self.dense_mxfp8 = bool(dense_mxfp8)
        self.config.validate_shard(shard)

    @cached_property
    def quantization(self):
        return {}

    def _load_fp32_vector(self, name: str, width: int) -> torch.Tensor:
        tensor = self.load_tensor(name)
        if tensor.dtype != torch.float32 or tensor.shape != (width,):
            raise ValueError(f"{name}: expected FP32 [{width}], got {tensor.dtype} {tuple(tensor.shape)}")
        return tensor

    def _load_residual_coefs(self, name: str, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.load_tensor(name, temporary=True)
        if scale.dtype != torch.float32 or scale.shape != (width,):
            raise ValueError(f"{name}: expected FP32 [{width}], got {scale.dtype} {tuple(scale.shape)}")
        branch_coef, residual_coef = residual_coefficients(scale)
        branch_coef = persistent_copy(branch_coef)
        residual_coef = persistent_copy(residual_coef)
        record_numeric_tensor(branch_coef)
        record_numeric_tensor(residual_coef)
        return branch_coef, residual_coef

    def _load_attention(self, layer: int) -> AttentionWeights:
        prefix = f"layers.{layer}.attention"
        a = self.config.attention(layer)
        dim = a.key_dim
        hidden = self.config.hidden
        q0, q1 = self.shard.partition(a.heads)
        k0, k1 = self.shard.replicated_partition(a.kv_heads)
        q_total = a.heads * dim
        kv_total = a.kv_heads * dim
        local_q = (q1 - q0) * dim
        local_kv = (k1 - k0) * dim

        wqkv_src = self._sources[prefix + ".wqkv.weight"]
        if wqkv_src.dtype != torch.bfloat16 or wqkv_src.shape != (q_total + 2 * kv_total, hidden):
            raise ValueError(f"{prefix}.wqkv.weight: unexpected dtype/shape {wqkv_src.dtype} {tuple(wqkv_src.shape)}")
        alloc_fn = torch.empty if self.dense_mxfp8 else persistent_empty
        wqkv_bf = alloc_fn((local_q + 2 * local_kv, hidden), dtype=torch.bfloat16, device=self.device)
        self._copy(wqkv_bf[:local_q], wqkv_src[q0 * dim : q1 * dim])
        self._copy(wqkv_bf[local_q : local_q + local_kv], wqkv_src[q_total + k0 * dim : q_total + k1 * dim])
        self._copy(
            wqkv_bf[local_q + local_kv :],
            wqkv_src[q_total + kv_total + k0 * dim : q_total + kv_total + k1 * dim],
        )

        wo_src = self._sources[prefix + ".wo.weight"]
        if wo_src.dtype != torch.bfloat16 or wo_src.shape != (hidden, q_total):
            raise ValueError(f"{prefix}.wo.weight: unexpected dtype/shape {wo_src.dtype} {tuple(wo_src.shape)}")
        wo_bf = alloc_fn((hidden, local_q), dtype=torch.bfloat16, device=self.device)
        self._copy(wo_bf, wo_src[:, q0 * dim : q1 * dim])
        self._session.flush()
        if self.dense_mxfp8:
            wqkv = maybe_quantize_mxfp8(wqkv_bf)
            wo = maybe_quantize_mxfp8(wo_bf)
            del wqkv_bf, wo_bf
        else:
            wqkv, wo = wqkv_bf, wo_bf

        q_norm = self._load_fp32_vector(prefix + ".q_norm.weight", dim)
        k_norm = self._load_fp32_vector(prefix + ".k_norm.weight", dim)
        return AttentionWeights(wqkv=wqkv, wo=wo, q_norm=q_norm, k_norm=k_norm)

    def _load_dense_ffn(self, layer: int) -> DenseFeedForwardWeights:
        prefix = f"layers.{layer}.feed_forward"
        hidden = self.config.hidden
        inter = self.config.first_dense_intermediate_size
        first, last = self.shard.partition(inter, alignment=64)
        local = last - first

        up_src = self._sources[prefix + ".up.weight"]
        down_src = self._sources[prefix + ".down.weight"]
        if up_src.dtype != torch.bfloat16 or up_src.shape != (inter, hidden):
            raise ValueError(f"{prefix}.up.weight: unexpected dtype/shape")
        if down_src.dtype != torch.bfloat16 or down_src.shape != (hidden, inter):
            raise ValueError(f"{prefix}.down.weight: unexpected dtype/shape")
        alloc_fn = torch.empty if self.dense_mxfp8 else persistent_empty
        up_bf = alloc_fn((local, hidden), dtype=torch.bfloat16, device=self.device)
        down_bf = alloc_fn((hidden, local), dtype=torch.bfloat16, device=self.device)
        self._copy(up_bf, up_src[first:last])
        self._copy(down_bf, down_src[:, first:last])
        self._session.flush()
        if self.dense_mxfp8:
            up = maybe_quantize_mxfp8(up_bf)
            down = maybe_quantize_mxfp8(down_bf)
            del up_bf, down_bf
        else:
            up, down = up_bf, down_bf
        return DenseFeedForwardWeights(up=up, down=down)

    def _load_moe_ffn(self, layer: int) -> MoEFeedForwardWeights:
        prefix = f"layers.{layer}.feed_forward"
        c = self.config
        hidden = c.hidden
        num_experts = c.num_experts
        shared_inter = c.shared_intermediate_size

        # gate_kernel, shared_up_proj, and shared_down_proj are stored [in, out] in Ergo checkpoints.
        gate_raw = self.load_tensor(prefix + ".gate_kernel", temporary=True)
        if gate_raw.dtype != torch.bfloat16 or gate_raw.shape != (hidden, num_experts):
            raise ValueError(f"{prefix}.gate_kernel: expected BF16 [{hidden}, {num_experts}]")
        router = persistent_copy(gate_raw.t().contiguous())
        record_numeric_tensor(router)
        del gate_raw

        router_bias = self._load_fp32_vector(prefix + ".router_bias", num_experts)

        s0, s1 = self.shard.partition(shared_inter, alignment=64)
        shared_up_raw = self.load_tensor(prefix + ".shared_up_proj", extent=(slice(None), slice(s0, s1)), temporary=True)
        if shared_up_raw.dtype != torch.bfloat16 or shared_up_raw.shape != (hidden, s1 - s0):
            raise ValueError(f"{prefix}.shared_up_proj: unexpected dtype/shape")
        if self.dense_mxfp8:
            shared_up = maybe_quantize_mxfp8(shared_up_raw.t())
        else:
            shared_up = persistent_copy(shared_up_raw.t().contiguous())
            record_numeric_tensor(shared_up)
        del shared_up_raw

        shared_down_raw = self.load_tensor(prefix + ".shared_down_proj", extent=(slice(s0, s1), slice(None)), temporary=True)
        if shared_down_raw.dtype != torch.bfloat16 or shared_down_raw.shape != (s1 - s0, hidden):
            raise ValueError(f"{prefix}.shared_down_proj: unexpected dtype/shape")
        if self.dense_mxfp8:
            shared_down = maybe_quantize_mxfp8(shared_down_raw.t())
        else:
            shared_down = persistent_copy(shared_down_raw.t().contiguous())
            record_numeric_tensor(shared_down)
        del shared_down_raw

        shared_output_norm = self._load_fp32_vector(prefix + ".shared_expert_output_norm.scale", hidden)
        expert_output_norm = self.load_tensor(prefix + ".expert_output_norm.scale")
        if expert_output_norm.dtype != torch.float32 or expert_output_norm.shape != (num_experts, hidden):
            raise ValueError(f"{prefix}.expert_output_norm.scale: expected FP32 [{num_experts}, {hidden}]")

        experts = self._load_routed_experts(layer)
        return MoEFeedForwardWeights(
            router=router,
            router_bias=router_bias,
            experts=experts,
            expert_output_norm=expert_output_norm,
            shared_up=shared_up,
            shared_down=shared_down,
            shared_output_norm=shared_output_norm,
        )

    def _load_routed_experts(self, layer: int):
        prefix = f"layers.{layer}.feed_forward"
        c = self.config
        hidden = c.hidden
        inter = c.moe_intermediate_size
        count = c.num_experts
        first, last = self.shard.partition(inter, alignment=64)
        fmt = c.expert_quantization
        if fmt == "bf16":
            raise NotImplementedError(
                "Ergo BF16 routed experts are not yet implemented; prepare Amazon-FMR/Ergo (MXFP4), "
                "Amazon-FMR/Ergo-mxfp8 (MXFP8), or Mia-AiLab EXL3"
            )

        up_src = self._sources[prefix + ".up_proj"]
        up_scale_src = self._sources[prefix + ".up_proj_scale"]
        down_src = self._sources[prefix + ".down_proj"]
        down_scale_src = self._sources[prefix + ".down_proj_scale"]

        prefixes = tuple(f"{prefix}.experts.{i}" for i in range(count))
        aliases = {}
        for i, expert_prefix in enumerate(prefixes):
            aliases[f"{expert_prefix}.up_proj.weight"] = up_src[i]
            aliases[f"{expert_prefix}.up_proj.weight_scale"] = up_scale_src[i]
            aliases[f"{expert_prefix}.down_proj.weight"] = down_src[i]
            aliases[f"{expert_prefix}.down_proj.weight_scale"] = down_scale_src[i]
        self._sources.update(aliases)
        try:
            if fmt == "mxfp4":
                return self.load_fp4_experts(
                    prefixes,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    intermediate_range=(first, last),
                    format="mxfp4",
                    activation_mode="a8",
                    activation="relu2",
                    projection_names=("up_proj", "down_proj"),
                )
            if fmt == "mxfp8":
                return self.load_mxfp8_experts(
                    prefixes,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    intermediate_range=(first, last),
                    activation="relu2",
                    projection_names=("up_proj", "down_proj"),
                )
            raise ValueError(f"unsupported Ergo expert quantization: {fmt!r}")
        finally:
            for name in aliases:
                del self._sources[name]

    def load_layer(self, layer: int) -> LayerWeights:
        prefix = f"layers.{layer}"
        hidden = self.config.hidden
        attention = self._load_attention(layer)
        ffn = self._load_moe_ffn(layer) if self.config.is_moe_layer(layer) else self._load_dense_ffn(layer)
        attention_norm = self._load_fp32_vector(prefix + ".attention_norm.weight", hidden)
        post_attention_norm = self._load_fp32_vector(prefix + ".post_attention_norm.weight", hidden)
        attn_branch_coef, attn_res_coef = self._load_residual_coefs(prefix + ".post_attention_residual.scale", hidden)
        ffn_norm = self._load_fp32_vector(prefix + ".ffn_norm.weight", hidden)
        post_ffn_norm = self._load_fp32_vector(prefix + ".post_ffn_norm.weight", hidden)
        ffn_branch_coef, ffn_res_coef = self._load_residual_coefs(prefix + ".post_ffn_residual.scale", hidden)
        return LayerWeights(
            attention=attention,
            feed_forward=ffn,
            attention_norm=attention_norm,
            post_attention_norm=post_attention_norm,
            post_attention_branch_coef=attn_branch_coef,
            post_attention_residual_coef=attn_res_coef,
            ffn_norm=ffn_norm,
            post_ffn_norm=post_ffn_norm,
            post_ffn_branch_coef=ffn_branch_coef,
            post_ffn_residual_coef=ffn_res_coef,
        )
