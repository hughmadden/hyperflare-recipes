# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Flash checkpoint, parameters, and tensor-parallel memory geometry."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any
import weakref

from ignition import planning
from ignition.components.capacity import request_capacity
from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.components.overlay_spec import (
    LoraOverlayConfig,
    estimate_dynamic_steering_bytes,
    estimate_lexotomy_bytes,
    estimate_observatory_bytes,
    estimate_router_bias_bytes,
    estimate_untrusted_spans_bytes,
    parse_lora_layers,
)
from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .config import (
    DFLY2_ALLOW_PATTERNS,
    DFLY2_DRAFT_DIRECTORY,
    DFLY2_REPOSITORY,
    DFLY2_REVISION,
    ModelConfig,
    QUALIFIED_ENCODER_SCHEDULE,
    TEXT_GEOMETRY,
    replicated_attention_bytes,
    row_shard_attention_encoder_layers,
)
from .solospec_weights import (
    GLOBAL_KV_INDEX_ROW_BYTES,
    GLOBAL_KV_TAP_DEVICE_BYTES,
    global_kv_tap_graph_overhead_bytes,
    inspect_global_kv_tap_checkpoint,
)
from .tp3_policy import (
    DeepSeek41TP3Policy,
    SUPPORTED_DCP_DEGREES,
    dcp_page_tokens,
    is_dcp_roce_topology,
    is_sm121_topology,
    validate_dcp_degree,
    validate_dcp_topology,
)


_PREPARED_GLOBAL_KV_TAP_DIGESTS: dict[int, dict[str, str]] = {}
_PREPARED_GLOBAL_KV_TAP_FINALIZERS: dict[int, weakref.finalize] = {}


def _logical_global_kv_tap_path(path: str | Path) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(str(path))))


def _global_kv_tap_recipe_key(recipe) -> tuple[int, object]:
    target = RECIPE if recipe is None else recipe
    return id(target), target


def record_prepared_global_kv_tap_digest(
    path: str | Path, digest: str, *, recipe=None
) -> None:
    """Record the composite SHA-256 digest of the GlobalKVTap checkpoint loaded by preparation."""
    logical = _logical_global_kv_tap_path(path)
    key, target = _global_kv_tap_recipe_key(recipe)
    bucket = _PREPARED_GLOBAL_KV_TAP_DIGESTS.get(key)
    if bucket is None:
        bucket = {}
        _PREPARED_GLOBAL_KV_TAP_DIGESTS[key] = bucket
        if target is not RECIPE:
            try:
                _PREPARED_GLOBAL_KV_TAP_FINALIZERS[key] = weakref.finalize(
                    target,
                    lambda k=key: (
                        _PREPARED_GLOBAL_KV_TAP_DIGESTS.pop(k, None),
                        _PREPARED_GLOBAL_KV_TAP_FINALIZERS.pop(k, None),
                    ),
                )
            except TypeError:
                pass
    bucket[logical] = digest


def clear_prepared_global_kv_tap_digest(
    path: str | Path | None = None, *, recipe=None
) -> None:
    """Clear cached loaded GlobalKVTap digests for a recipe instance."""
    if recipe is None and path is None:
        _PREPARED_GLOBAL_KV_TAP_DIGESTS.clear()
        for finalizer in _PREPARED_GLOBAL_KV_TAP_FINALIZERS.values():
            finalizer.detach()
        _PREPARED_GLOBAL_KV_TAP_FINALIZERS.clear()
        return
    key, _ = _global_kv_tap_recipe_key(recipe)
    bucket = _PREPARED_GLOBAL_KV_TAP_DIGESTS.get(key)
    if bucket is None:
        return
    if path is None:
        _PREPARED_GLOBAL_KV_TAP_DIGESTS.pop(key, None)
        finalizer = _PREPARED_GLOBAL_KV_TAP_FINALIZERS.pop(key, None)
        if finalizer is not None:
            finalizer.detach()
        return
    bucket.pop(_logical_global_kv_tap_path(path), None)
    if not bucket:
        _PREPARED_GLOBAL_KV_TAP_DIGESTS.pop(key, None)
        finalizer = _PREPARED_GLOBAL_KV_TAP_FINALIZERS.pop(key, None)
        if finalizer is not None:
            finalizer.detach()


def _lookup_prepared_global_kv_tap_digest(
    path: str | Path, *, recipe=None
) -> str | None:
    logical = _logical_global_kv_tap_path(path)
    key, _ = _global_kv_tap_recipe_key(recipe)
    bucket = _PREPARED_GLOBAL_KV_TAP_DIGESTS.get(key)
    return None if bucket is None else bucket.get(logical)


def _prepared_global_kv_tap_digest(prepared) -> str | None:
    def _mapping_digest(value):
        getter = getattr(value, "get", None)
        if getter is None:
            return None
        digest = getter("global_kv_tap_sha256")
        return digest if isinstance(digest, str) and digest else None

    def _rank_digest(entry):
        digest = _mapping_digest(entry)
        if digest is not None:
            return digest
        found = [
            d
            for attribute in ("memory_report", "server_config")
            if (d := _mapping_digest(getattr(entry, attribute, None))) is not None
        ]
        if len(set(found)) > 1:
            raise RuntimeError(
                "GlobalKVTap checkpoint digest mismatch between memory_report and server_config: "
                f"{found!r}"
            )
        return found[0] if found else None

    observed: list[tuple[str, str | None]] = []
    ranks = getattr(prepared, "ranks", None)
    if ranks:
        for idx, rank_obj in enumerate(ranks):
            observed.append((f"ranks[{idx}]", _rank_digest(rank_obj)))
    memory_report = getattr(prepared, "memory_report", None)
    getter = getattr(memory_report, "get", None)
    ranks_report = None if getter is None else getter("ranks")
    if ranks_report:
        for idx, rank_rep in enumerate(ranks_report):
            observed.append((f"memory_report.ranks[{idx}]", _rank_digest(rank_rep)))

    if observed:
        non_empty = {d for _, d in observed if d is not None}
        if not non_empty:
            return None
        missing = [label for label, d in observed if d is None]
        if len(non_empty) > 1 or missing:
            raise RuntimeError(
                f"GlobalKVTap checkpoint digest mismatch across prepared ranks: {observed!r}"
            )
        return next(iter(non_empty))

    top_digests = [
        d
        for attribute in ("memory_report", "server_config")
        if (d := _mapping_digest(getattr(prepared, attribute, None))) is not None
    ]
    model = getattr(prepared, "model", None)
    if model is not None:
        top_digests.extend(
            d
            for attribute in ("memory_report", "server_config")
            if (d := _mapping_digest(getattr(model, attribute, None))) is not None
        )
    if len(set(top_digests)) > 1:
        raise RuntimeError(
            "GlobalKVTap checkpoint digest mismatch between memory_report and server_config: "
            f"{top_digests!r}"
        )
    return top_digests[0] if top_digests else None


def _steering_sidecar_fingerprint(path: str | Path | None) -> str | None:
    """Return full SHA-256 hex digest of ``steering_sidecar`` bytes (or missing marker)."""
    if path is None:
        return None
    resolved = Path(path).expanduser().resolve()
    if resolved.is_file():
        return hashlib.sha256(resolved.read_bytes()).hexdigest()
    return f"missing:{resolved}"

_TRELLISMX_HEADROOM_OVERHEAD = 4 << 30
_STANDARD_HEADROOM_OVERHEAD = 8 << 30
_DS41_WORLD_SIZES = (1, 2, 3, 4, 6)


def _rank_costs_table(
    state_row_bytes: int,
    *,
    low_overhead_worlds: tuple[int, ...] = (1,),
    worlds: tuple[int, ...] = _DS41_WORLD_SIZES,
    tp8_graph_bytes: int | None = None,
) -> MappingProxyType[int, RankCosts]:
    costs = {
        world: RankCosts(
            state_row_bytes,
            113_920,
            _TRELLISMX_HEADROOM_OVERHEAD if world in low_overhead_worlds else _STANDARD_HEADROOM_OVERHEAD,
        )
        for world in worlds
    }
    if tp8_graph_bytes is not None:
        costs[8] = RankCosts(state_row_bytes, 113_920, tp8_graph_bytes)
    return MappingProxyType(costs)


def _sm89_group(context: ParameterContext) -> bool:
    return bool(context.gpus) and all(gpu.capability == (8, 9) for gpu in context.gpus)


@dataclass(frozen=True)
class DeepSeek41Checkpoint(Checkpoint):
    """DeepSeek V4.1 checkpoint carrying authoritative TrellisMX, EXL3, or pre-encoded MXFP4 CSF metadata."""

    trellismx_sidecar_bytes: int | None = None
    preencoded_mxfp4_csf: bool = False
    exl3_codebook: str | None = None
    exl3_replicated_bytes: int = 0
    exl3_draft_replicated_bytes: int = 0
    exl3_estimate: Any | None = None


def _trellismx_sidecar_bytes(checkpoint: Checkpoint | None) -> int | None:
    return getattr(checkpoint, "trellismx_sidecar_bytes", None)


def _is_exl3_checkpoint(checkpoint: Checkpoint | None) -> bool:
    return getattr(checkpoint, "exl3_codebook", None) is not None


def _preencoded_mxfp4_csf(checkpoint: Checkpoint | None) -> bool:
    return bool(getattr(checkpoint, "preencoded_mxfp4_csf", False))


def _resolve_dfly2_checkpoint(snapshot, plan) -> tuple[str, bool]:
    from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

    local = Path(snapshot) / DFLY2_DRAFT_DIRECTORY
    if has_draft_checkpoint_files(local, allow_sharded=True):
        return str(local), True
    from huggingface_hub import snapshot_download

    return (
        str(
            snapshot_download(
                DFLY2_REPOSITORY,
                revision=DFLY2_REVISION,
                cache_dir=plan.hub_cache,
                allow_patterns=DFLY2_ALLOW_PATTERNS,
            )
        ),
        False,
    )


@dataclass(frozen=True)
class _DeepSeek41OffloadParameters(TieredMoeOffloadParameters):
    def _preserves_parent_offload_concurrency(self, context: ParameterContext) -> bool:
        return (
            context.root is not None
            and getattr(context.root, "resident_max_concurrency", None) is not None
            and self.offload_max_concurrency is None
        )

    def status_parts(self, context: ParameterContext) -> list[str]:
        if (
            self.enabled
            and self.default_multi_gpu_predictor is None
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            return replace(self, default_multi_gpu_predictor="none").status_parts(context)
        return super().status_parts(context)


@dataclass(frozen=True)
class _DeepSeek41ScaleCompressionParameters(ExpertScaleCompressionParameters):
    """Clear the implicit CSF default only when the checkpoint declares no scale-compressed encoding (EXL3)."""

    def is_implicit_default(self, context: ParameterContext) -> bool:
        return (
            super().is_implicit_default(context)
            and context.checkpoint is not None
            and not context.checkpoint.scale_compressed_device_bytes
        )


@dataclass(frozen=True)
class DeepSeek41Parameters(RecipeParameters):
    """Preparation parameters for DeepSeek V4.1 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = _DeepSeek41ScaleCompressionParameters(
        encoding="csf", implicit_default=True,
    )
    tiered_moe_offload: TieredMoeOffloadParameters = _DeepSeek41OffloadParameters(
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("mxfp8",),
        markov_head_choices=("nvfp4", "fp8"),
    )
    mla_compute_mode: str = param(
        "bf16",
        flag="--mla-compute-mode",
        group="advanced options",
        choices=("auto", "bf16"),
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="constrain MLA arithmetic while retaining packed KV storage and compatible kernel tuning",
    )
    vocabulary_parallel_sampling: bool = param(
        False,
        flag="--vocabulary-parallel-sampling",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.vocabulary_parallel_sampling",
        requires_speculation=True,
        default_label="full-vocabulary sampling",
        help="prepare vocabulary-sharded DSpark proposals and block rejection sampling",
        status_label=lambda v: "vocabulary-parallel block sampling" if v else None,
        in_dict=False,
    )
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible prefill branch outputs into one contiguous row shard per rank,"
             " run row-local residual mixing on that shard, and gather normalized branch inputs back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    row_shard_attention: bool = param(
        False,
        flag="--row-shard-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="also run eligible prefill attention layers on each rank's row shard using"
             " replicated attention projections and KV gathers; requires --row-shard-prefill",
        status_label=lambda v: "row-sharded attention" if v else None,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a safetensors steering sidecar removing a layer direction from attention and shared-expert outputs, scaled per request by core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    lora_slots: int = param(
        0,
        flag="--lora-slots",
        metavar="K",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="allocate K fixed-address hot-swappable GPU LoRA overlay slots",
        status_label=lambda v: f"{v} LoRA overlay slots" if v else None,
    )
    lora_max_rank: int = param(
        64,
        flag="--lora-max-rank",
        metavar="R",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="64",
        help="maximum LoRA adapter rank per slot (multiple of 8 in [8, 128])",
        status_label=lambda v: f"LoRA max rank {v}" if v != 64 else None,
    )
    lora_layers: str = param(
        "0-39",
        flag="--lora-layers",
        metavar="START-END",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="0-39",
        help="inclusive layer range covered by LoRA overlay slots (e.g. '0-39' or '30-37')",
        status_label=lambda v: f"LoRA layers {v}" if v != "0-39" else None,
    )
    dynamic_overlays: bool = param(
        False,
        flag="--dynamic-overlays",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="allocate fixed-address mutable dynamic 4-stream steering/ablation and Lexotomy logit-bias tables",
        status_label=lambda v: "dynamic overlays" if v else None,
    )
    steering_profiles: int = param(
        1,
        flag="--steering-profiles",
        metavar="P",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="1",
        help="number of concurrent 4-stream dynamic steering profiles (P > 1 enables --dynamic-overlays)",
        status_label=lambda v: f"{v} steering profiles" if v > 1 else None,
    )
    router_bias_profiles: int = param(
        0,
        flag="--router-bias-profiles",
        metavar="P",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="allocate P fixed-address hot MoE router logit bias profiles",
        status_label=lambda v: f"{v} router bias profiles" if v else None,
    )
    observatory: bool = param(
        False,
        flag="--observatory",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="allocate fixed-address observatory probe, patch, live 8-depth tap, and residual-to-logit projection buffers (enables --prompt-logprobs)",
        status_label=lambda v: "observatory" if v else None,
    )
    packed_prefill: bool = param(
        False,
        flag="--packed-prefill",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="prepare packed multi-request text-only terminal prefill graphs for concurrent"
             " short and prefix-warmed prompt bursts",
        status_label=lambda v: "packed prefill" if v else None,
    )
    dcp: bool = param(
        False,
        flag="--dcp",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="enable grouped-superpage decode context parallelism (defaults to DCP=TP on single-host PCIe TP=2/3/4;"
             " combine with --dcp-degree 2 on TP=4 for paired 2-GPU DCP subgroups)",
        status_label=None,
    )
    dcp_degree: int | None = param(
        None,
        flag="--dcp-degree",
        metavar="N",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="explicit grouped-superpage DCP shard degree (1 to disable, or 2, 3, 4;"
             " must divide TP world size, e.g. 2 or 4 on TP=4)",
        status_label=None,
    )
    copy_drafting: bool = param(
        False,
        flag="--copy-drafting",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="override eligible greedy speculative drafts with device-guarded prompt-copied "
             "tokens and prepare solo wide copy-only verification graphs",
        status_label=lambda v: "copy drafting" if v else None,
    )
    global_kv_tap_checkpoint: str | None = param(
        None,
        flag="--global-kv-tap-checkpoint",
        metavar="DIR",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a Stage-1 GlobalKVTap + distilled MTP checkpoint directory "
             "(mtp_merged.safetensors + global_kv_tap.safetensors + global_kv_tap_config.json)",
        status_label=lambda v: f"global KV tap ({Path(v).name})" if v else None,
    )
    resident_max_concurrency: int | None = param(
        None,
        flag="--resident-max-concurrency",
        metavar="N",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="override --max-concurrency (and scale explicit speculative budgets) on non-offload"
             " resident entries in a unified offload+resident export",
        status_label=lambda v: f"resident max concurrency {v}" if v is not None else None,
        in_dict=False,
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    # Single-host PCIe TP=3 requires TP=3 support in b12x DcpAllToAll; cross-host RoCE ranks
    # (multi_host=True, including SM121 GB10 hosts) use roce_oneshot collectives, which support
    # TP3 alongside TP4/TP6.
    vocabulary_parallel_world_sizes: tuple[int, ...] = (2, 4, 6)
    row_shard_prefill_world_sizes: tuple[int, ...] = (2, 4)
    hub_spoke_peers: int = param(
        0,
        flag="--hub-spoke-peers",
        metavar="N",
        value_type=int,
        group="multi-host tensor parallelism",
        scope=ParameterScope.DEPLOYMENT,
        enabled_fn=lambda _g, ctx: ctx.command in (None, "export"),
        default_label="0",
        help="number of disaggregated routed-expert compute peers in a hub-and-spoke deployment "
             "(physical world = 1 + N; 0 disables)",
        status_label=lambda v: f"hub-spoke ({v} peers)" if v else None,
        in_dict=False,
    )
    hub_spoke_wire_dtype: str = param(
        "bf16",
        flag="--hub-spoke-wire-dtype",
        choices=("bf16", "fp8"),
        group="multi-host tensor parallelism",
        scope=ParameterScope.DEPLOYMENT,
        enabled_fn=lambda _g, ctx: ctx.command in (None, "export"),
        default_label="bf16",
        help="wire activation dtype for hub-and-spoke RoCE scatter/gather",
        status_label=lambda v: f"hub-spoke wire {v}" if v != "bf16" else None,
        in_dict=False,
    )
    hub_spoke_only: bool = param(
        False,
        flag="--hub-spoke-only",
        group="multi-host tensor parallelism",
        scope=ParameterScope.DEPLOYMENT,
        enabled_fn=lambda _g, ctx: ctx.command in (None, "export"),
        default_label="dual co-packaged export",
        help="export only the hub-and-spoke AFD deployment without co-packaging a symmetric TP2 fallback",
        status_label=lambda v: "hub-spoke only" if v else None,
        in_dict=False,
    )
    # Internal per-rank role metadata (never CLI flags).
    hub_spoke_role: str | None = None
    hub_spoke_rank: int | None = None
    hub_spoke_coordinator_arch: tuple[int, int] | None = None
    hub_spoke_peer_arch: tuple[int, int] | None = None

    @staticmethod
    def _pcie_dcp_supports_tp3() -> bool:
        try:
            from b12x.comm.pcie.pcie_dcp_a2a import SUPPORTED_WORLD_SIZES
            return 3 in SUPPORTED_WORLD_SIZES
        except Exception:
            return False

    def _requires_multi_rank_vp_flags(self) -> tuple[str, ...]:
        """Return active vocabulary-parallel flags that require TP >= 2."""
        flags: list[str] = []
        if self.copy_drafting:
            flags.append("--copy-drafting")
        return tuple(flags)

    def _allowed_vocabulary_parallel_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        if _sm89_group(context):
            return (8,)
        sizes = list(self.vocabulary_parallel_world_sizes)
        if (
            self.multi_host
            or (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus))
            or self._pcie_dcp_supports_tp3()
        ):
            sizes.append(3)
        if (
            (self.hub_spoke_peers > 0 and self.hub_spoke_role != "RANK_ROLE_COMPUTE_PEER")
            or (
                self.tiered_moe_offload.enabled
                and not (self.speculation is not None and self.speculation.method == "dfly2")
                and not self._requires_multi_rank_vp_flags()
            )
        ):
            sizes.append(1)
        return tuple(sorted(set(sizes)))

    def _allowed_row_shard_prefill_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        if _sm89_group(context):
            return (8,)
        if (
            self.multi_host
            or (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus))
            or self._pcie_dcp_supports_tp3()
        ):
            return tuple(sorted({3, *self.row_shard_prefill_world_sizes}))
        return self.row_shard_prefill_world_sizes

    def _is_unified_offload_export(self, context: ParameterContext) -> bool:
        return (
            self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.offload_only
            and getattr(context, "command", None) == "export"
        )

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if type(self.packed_prefill) is not bool:
            raise TypeError("packed_prefill must be a boolean")
        if type(self.dcp) is not bool:
            raise TypeError("dcp must be a boolean")
        validate_dcp_degree(self.dcp_degree, allow_none=True)
        if type(self.copy_drafting) is not bool:
            raise TypeError("copy_drafting must be a boolean")
        if (
            isinstance(self.hub_spoke_peers, bool)
            or not isinstance(self.hub_spoke_peers, int)
            or not 0 <= self.hub_spoke_peers <= 15
        ):
            raise ValueError("hub_spoke_peers must be an integer in 0..15 (physical world <= 16)")
        if self.hub_spoke_wire_dtype not in ("bf16", "fp8"):
            raise ValueError(
                f"hub_spoke_wire_dtype must be 'bf16' or 'fp8', got {self.hub_spoke_wire_dtype!r}"
            )
        if self.hub_spoke_role is not None and self.hub_spoke_role not in (
            "RANK_ROLE_COORDINATOR",
            "RANK_ROLE_COMPUTE_PEER",
        ):
            raise ValueError(f"unsupported hub_spoke_role {self.hub_spoke_role!r}")
        if self.hub_spoke_role is not None and self.hub_spoke_peers == 0:
            raise ValueError("hub_spoke_role requires hub_spoke_peers > 0")
        if (
            self.hub_spoke_peers > 0
            and self.hub_spoke_role != "RANK_ROLE_COMPUTE_PEER"
            and (
                self.vision is None
                or self.vision.language_model_only
                or (
                    getattr(self.vision, "image_concurrency", None) is not None
                    and self.vision.image_concurrency < 1
                )
            )
        ):
            raise ValueError(
                "Vision must remain enabled when hub_spoke_peers > 0 "
                "(vision.language_model_only=False, image_concurrency >= 1)"
            )
        if type(self.dynamic_overlays) is not bool:
            raise TypeError("dynamic_overlays must be a boolean")
        if type(self.observatory) is not bool:
            raise TypeError("observatory must be a boolean")
        if (
            isinstance(self.steering_profiles, bool)
            or not isinstance(self.steering_profiles, int)
            or self.steering_profiles < 1
        ):
            raise ValueError("steering_profiles must be a positive integer")
        if (
            isinstance(self.router_bias_profiles, bool)
            or not isinstance(self.router_bias_profiles, int)
            or self.router_bias_profiles < 0
        ):
            raise ValueError("router_bias_profiles must be a non-negative integer")
        if self.steering_profiles > 1 and not self.dynamic_overlays:
            object.__setattr__(self, "dynamic_overlays", True)
        if self.observatory and not (self.prompt_logprobs and self.prompt_logprobs.enabled):
            object.__setattr__(self, "prompt_logprobs", PromptLogprobsParameters(enabled=True))
        if isinstance(self.lora_slots, bool) or not isinstance(self.lora_slots, int) or self.lora_slots < 0:
            raise ValueError("lora_slots must be a non-negative integer")
        layer_start, layer_end = parse_lora_layers(self.lora_layers)
        LoraOverlayConfig(
            slots=self.lora_slots,
            max_rank=self.lora_max_rank,
            layer_start=layer_start,
            layer_end=layer_end,
        )
        if self.resident_max_concurrency is not None and (
            isinstance(self.resident_max_concurrency, bool)
            or not isinstance(self.resident_max_concurrency, int)
            or self.resident_max_concurrency < 1
        ):
            raise ValueError("resident_max_concurrency must be a positive integer")
        if self.vocabulary_parallel_sampling and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("vocabulary-parallel sampling requires positive learned draft depth")
        if self.vocabulary_parallel_sampling and self.draft_quantization.markov_head_quantization == "nvfp4":
            raise ValueError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")

    @property
    def dcp_enabled(self) -> bool:
        if self.dcp_degree is not None:
            return self.dcp_degree > 1
        return bool(self.dcp)

    def effective_dcp_degree(
        self,
        world_size: int | None = None,
        *,
        error_cls: type[Exception] = UsageError,
    ) -> int:
        if self.dcp_degree is not None:
            return int(self.dcp_degree)
        if not self.dcp:
            return 1
        if world_size is None:
            raise error_cls(
                "DeepSeek V4.1 --dcp requires a known TP world size in (2, 3, 4) or an explicit --dcp-degree"
            )
        world = int(world_size)
        if world not in SUPPORTED_DCP_DEGREES:
            raise error_cls(f"DeepSeek V4.1 DCP requires TP in (2, 3, 4), got TP={world}")
        return world

    def status_parts(self, context: ParameterContext) -> list[str]:
        parts = super().status_parts(context)
        if self.dcp_enabled:
            if self.dcp_degree is not None or context.world_size in SUPPORTED_DCP_DEGREES:
                parts.append(f"DCP={self.effective_dcp_degree(context.world_size)}")
            else:
                parts.append("DCP")
        return parts

    def adjust_page_tokens(self, page_tokens: int, context: ParameterContext) -> int:
        base = super().adjust_page_tokens(page_tokens, context)
        if not self.dcp_enabled or (self.dcp_degree is None and context.world_size is None):
            return base
        return dcp_page_tokens(self.effective_dcp_degree(context.world_size))

    def adjust_context(self, context_tokens: int, context: ParameterContext) -> int:
        base = super().adjust_context(context_tokens, context)
        if not self.dcp_enabled or (self.dcp_degree is None and context.world_size is None):
            return base
        pt = dcp_page_tokens(self.effective_dcp_degree(context.world_size))
        if base < pt:
            raise UsageError(f"context ({base}) must be at least one DCP superpage ({pt} tokens)")
        return (base // pt) * pt

    @property
    def effective_dynamic_overlays(self) -> bool:
        """True when dynamic 4-stream steering and Lexotomy tables are enabled."""
        return bool(self.dynamic_overlays) or self.steering_profiles > 1

    @property
    def effective_steering_profiles(self) -> int:
        """Number of dynamic steering profiles to bind (0 when dynamic overlays are disabled)."""
        return self.steering_profiles if self.effective_dynamic_overlays else 0

    @property
    def needs_untrusted_spans(self) -> bool:
        """True when fixed-address per-token untrusted-span buffers must be allocated."""
        return (
            self.lora_slots > 0
            or self.effective_dynamic_overlays
            or self.router_bias_profiles > 0
        )

    @property
    def lora_config(self) -> LoraOverlayConfig | None:
        """Return validated ``LoraOverlayConfig`` when ``lora_slots > 0``, else ``None``."""
        if self.lora_slots <= 0:
            return None
        layer_start, layer_end = parse_lora_layers(self.lora_layers)
        return LoraOverlayConfig(
            slots=self.lora_slots,
            max_rank=self.lora_max_rank,
            layer_start=layer_start,
            layer_end=layer_end,
        )
    @staticmethod
    def _is_single_gpu_probe(gpus: tuple[Any, ...]) -> bool:
        """Return whether ``gpus`` is Ignition auto-selection probing one device (replicated or TP=1)."""
        return bool(gpus) and len({gpu.index for gpu in gpus}) == 1

    def resolve_policy(
        self,
        context: ParameterContext | None = None,
        *,
        world_size: int | None = None,
        trellismx: bool | None = None,
        is_sm121: bool | None = None,
        is_roce: bool | None = None,
    ) -> DeepSeek41TP3Policy:
        """Resolve the typed SM120 / TP=1..4 (MXFP4 & TrellisMX) memory, prefill, and decode policy."""
        default_world = int(self.dcp_degree) if (self.dcp_enabled and self.dcp_degree is not None) else 4
        world = world_size if world_size is not None else (
            context.world_size if context is not None and context.world_size is not None else default_world
        )
        gpus = () if context is None else tuple(context.gpus or ())
        is_sm103 = bool(gpus and all(gpu.capability == (10, 3) for gpu in gpus))
        is_sm89 = bool(gpus and all(gpu.capability == (8, 9) for gpu in gpus))
        resolved_sm121 = (
            is_sm121_topology(tuple(gpu.capability for gpu in gpus))
            if is_sm121 is None
            else bool(is_sm121)
        )
        if is_roce is None:
            gpu_hosts = {
                host
                for gpu in gpus
                if (host := getattr(gpu, "host", None)) is not None
            }
            resolved_roce = is_dcp_roce_topology(
                spans_hosts=bool(self.multi_host) or len(gpu_hosts) > 1,
                roce_ring=self.roce_ring,
                roce_chain=self.roce_chain,
            )
        else:
            resolved_roce = bool(is_roce)
        is_trellismx = (
            bool(trellismx)
            if trellismx is not None
            else (
                context is not None
                and not _is_exl3_checkpoint(context.checkpoint)
                and _trellismx_sidecar_bytes(context.checkpoint) is not None
            )
        )
        resident_budget = min((gpu.total_bytes for gpu in gpus), default=None)
        lcm_shards = None if context is None else getattr(context, "lcm_shards", None)
        multi_tp = bool(lcm_shards is not None and int(lcm_shards) != int(world))
        offload_enabled = bool(self.tiered_moe_offload.enabled)
        shared_extents = bool(not offload_enabled and self.tiered_moe_offload.uses_shared_extents)
        spec = self.speculation
        return DeepSeek41TP3Policy.resolve(
            world_size=world,
            prefill_chunk_size=self.prefill_chunk,
            row_shard_prefill=self.row_shard_prefill,
            row_shard_attention=self.row_shard_attention,
            packed_prefill=self.packed_prefill,
            vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
            stream_overlap=self.stream_overlap.enabled,
            dspark=spec is not None,
            mtp_only=bool(spec and spec.mtp_only),
            is_dfly2=bool(spec and spec.method == "dfly2"),
            is_sm103=is_sm103,
            is_sm121=resolved_sm121,
            is_sm89=is_sm89,
            is_roce=resolved_roce,
            tiered_offload=offload_enabled,
            shared_extents=shared_extents,
            multi_tp=multi_tp,
            trellismx=is_trellismx,
            dcp=self.dcp_enabled,
            dcp_degree=self.dcp_degree,
            speculative_graph_budget=int(spec.graph_budget) if (spec is not None and spec.graph_budget is not None) else 64,
            resident_budget_bytes=resident_budget,
            hub_spoke=self.hub_spoke_peers > 0,
        )

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        is_trellismx = _trellismx_sidecar_bytes(context.checkpoint) is not None
        is_exl3 = _is_exl3_checkpoint(context.checkpoint)
        if any(gpu.capability == (8, 9) for gpu in context.gpus):
            if not _sm89_group(context):
                raise UsageError("DeepSeek V4.1 SM89 preparation requires a homogeneous TP8 group; select --gpus")
            sizes = tuple(size for size in sizes if size == 8)
        else:
            sizes = tuple(size for size in sizes if size != 8)
        is_sm103 = bool(context.gpus and all(gpu.capability == (10, 3) for gpu in context.gpus))
        if is_exl3:
            # EXL3 MUL1 Hadamard blocks (128 channels) require moe_intermediate_size (2304) % (size * 128) == 0.
            sizes = tuple(size for size in sizes if 2304 % (size * 128) == 0)
            if context.gpus:
                eligible_gpus = tuple(gpu for gpu in context.gpus if gpu.capability != (10, 3))
                if not eligible_gpus:
                    raise UsageError(
                        "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
                    )
                if len(eligible_gpus) < len(context.gpus):
                    # On mixed SM103 + SM120/SM121 hosts, cap automatic world sizes to the eligible
                    # non-SM103 devices and skip smaller sizes that cannot fit on any eligible subset
                    # so Ignition does not fall back to mixing an SM103 device into a smaller group.
                    sizes = tuple(size for size in sizes if size <= len(eligible_gpus))
                    if context.recipe is not None and context.checkpoint is not None:
                        viable: list[int] = []
                        for size in sizes:
                            fitting_count = 0
                            for gpu in eligible_gpus:
                                try:
                                    if planning.fit(
                                        context.recipe,
                                        context.checkpoint,
                                        (gpu,) * size,
                                        parameters=self,
                                        explicit_flags=context.explicit_flags,
                                    ).fits:
                                        fitting_count += 1
                                        if fitting_count >= size:
                                            viable.append(size)
                                            break
                                except UsageError:
                                    continue
                        if viable:
                            sizes = tuple(viable)
        if not self.tiered_moe_offload.enabled:
            if not is_sm103 and not is_exl3:
                sizes = tuple(size for size in sizes if size != 1)
            if not is_trellismx and not is_exl3:
                sizes = tuple(size for size in sizes if size != 2)
        if self.vocabulary_parallel_sampling:
            allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_vocab)
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_row_shard)
        if self.dcp_enabled:
            req_d = self.dcp_degree
            if req_d is not None:
                sizes = tuple(size for size in sizes if size in (2, 3, 4) and size % req_d == 0)
            else:
                sizes = tuple(size for size in sizes if size in (2, 3, 4))
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if _is_exl3_checkpoint(context.checkpoint):
            # Reject multi-GPU selections that include any SM103 device. Single-GPU probes from
            # Ignition automatic selection are disqualified via adjust_headroom_bytes so mixed
            # SM120/SM121 + SM103 hosts can still select eligible GPUs; homogeneous or explicit
            # single-GPU SM103 selections are rejected in filter_world_sizes and prepare().
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not self._is_single_gpu_probe(context.gpus)
            ):
                raise UsageError(
                    "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
                )
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload is not supported for DeepSeek V4.1 EXL3 checkpoints")
            if self.tiered_moe_offload.extents_dir is not None:
                raise UsageError("--offload-extents-dir is not supported for DeepSeek V4.1 EXL3 checkpoints")
            exl3_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
            if self.hub_spoke_peers == 0 and exl3_world is not None and 2304 % (exl3_world * 128) != 0:
                raise UsageError(
                    f"DeepSeek V4.1 EXL3 requires world size dividing moe_intermediate_size/128 "
                    f"(got TP={exl3_world}; supported: 1, 2, 3, 6)"
                )
            if (
                self.hub_spoke_peers == 0
                and exl3_world == 2
                and (
                    self.vision is None
                    or self.vision.language_model_only
                    or (
                        getattr(self.vision, "image_concurrency", None) is not None
                        and self.vision.image_concurrency < 1
                    )
                )
            ):
                raise UsageError(
                    "DeepSeek V4.1 EXL3 TP2 serving deployment requires MoonViT vision enabled "
                    "with positive image_concurrency"
                )
        if self.hub_spoke_peers == 0 and self.hub_spoke_wire_dtype != "bf16":
            raise UsageError("--hub-spoke-wire-dtype requires --hub-spoke-peers > 0")
        if self.hub_spoke_only and self.hub_spoke_peers == 0:
            raise UsageError("--hub-spoke-only requires --hub-spoke-peers > 0")
        if self.hub_spoke_peers > 0:
            from .afd import HubSpokeTopology, validate_afd_capability

            if _is_exl3_checkpoint(context.checkpoint):
                hs_quant = "exl3"
            elif _trellismx_sidecar_bytes(context.checkpoint) is not None:
                hs_quant = "trellismx"
            else:
                hs_quant = "mxfp4"
            hs_topo = HubSpokeTopology(expert_tp=self.hub_spoke_peers)
            hs_gpus = tuple(context.gpus or ())
            if self.hub_spoke_coordinator_arch is not None:
                coord_arch = self.hub_spoke_coordinator_arch
            elif hs_gpus:
                coord_arch = hs_gpus[0].capability
            else:
                coord_arch = (12, 0)
            if self.hub_spoke_peer_arch is not None:
                peer_arch = self.hub_spoke_peer_arch
            elif len(hs_gpus) >= hs_topo.physical_world:
                peer_arch = hs_gpus[1].capability
            elif hs_gpus and self.hub_spoke_role == "RANK_ROLE_COMPUTE_PEER":
                peer_arch = hs_gpus[0].capability
            else:
                peer_arch = (12, 1)
            hs_arches = (
                tuple(g.capability for g in hs_gpus)
                if len(hs_gpus) == hs_topo.physical_world
                else (coord_arch, *(peer_arch,) * hs_topo.expert_tp)
            )
            hs_spec_method = None if self.speculation is None else self.speculation.method
            hs_draft_tokens = None if self.speculation is None else self.speculation.draft_tokens
            hs_image_conc = (
                None if self.vision is None else getattr(self.vision, "image_concurrency", None)
            )
            hs_vision_enabled = self.vision is not None and not self.vision.language_model_only
            if hs_vision_enabled and hs_image_conc is not None and hs_image_conc < 1:
                hs_vision_enabled = False
            try:
                validate_afd_capability(
                    topology_kind="hub_spoke",
                    quant_format=hs_quant,
                    speculative_method=hs_spec_method,
                    draft_tokens=hs_draft_tokens,
                    vision_enabled=hs_vision_enabled,
                    image_concurrency=hs_image_conc,
                    world_size=hs_topo.physical_world,
                    expert_tp=hs_topo.expert_tp,
                    rank_architectures=hs_arches,
                    rank_role=self.hub_spoke_role,
                )
            except ValueError as exc:
                raise UsageError(str(exc)) from exc
            if (
                context.world_size is not None
                and context.world_size not in (1, hs_topo.physical_world)
            ):
                raise UsageError(
                    f"hub-spoke rank world_size must be 1 (per-rank) or {hs_topo.physical_world} "
                    f"(physical world), got {context.world_size}"
                )
        explicit_flags = getattr(context, "explicit_flags", frozenset()) or frozenset()
        if (
            ("--no-dcp" in explicit_flags or "dcp" in explicit_flags)
            and not self.dcp
            and self.dcp_degree is not None
            and self.dcp_degree > 1
        ):
            raise UsageError("cannot combine --no-dcp with --dcp-degree > 1")
        if ("--dcp" in explicit_flags or "dcp" in explicit_flags) and self.dcp and self.dcp_degree == 1:
            raise UsageError("cannot combine --dcp with --dcp-degree 1")
        if self.dcp_enabled:
            dcp_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
            gpu_hosts = {host for gpu in context.gpus if (host := getattr(gpu, "host", None)) is not None}
            validate_dcp_topology(
                dcp=self.dcp_enabled,
                dcp_degree=self.dcp_degree,
                world_size=dcp_world,
                is_dfly2=bool(self.speculation is not None and self.speculation.method == "dfly2"),
                is_sm103=any(gpu.capability == (10, 3) for gpu in context.gpus),
                is_sm121=is_sm121_topology(tuple(gpu.capability for gpu in context.gpus)),
                is_roce=is_dcp_roce_topology(
                    spans_hosts=bool(self.multi_host) or len(gpu_hosts) > 1,
                    roce_ring=self.roce_ring,
                    roce_chain=self.roce_chain,
                ),
                check_b12x=True,
                error_cls=UsageError,
            )
        tp8 = context.world_size == 8 or any(gpu.capability == (8, 9) for gpu in context.gpus)
        if tp8 and (context.world_size not in (None, 8) or not _sm89_group(context)):
            raise UsageError("DeepSeek V4.1 TP8 requires eight SM89 GPUs on one host")
        if tp8:
            if self.roce_ring or self.roce_chain:
                raise UsageError("DeepSeek V4.1 TP8 requires single-host PCIe collectives")
            if self.vision is None or self.vision.language_model_only:
                raise UsageError("DeepSeek V4.1 TP8 requires the MoonViT vision encoder")
            if self.speculation is not None and self.speculation.method == "dfly2":
                raise UsageError("DeepSeek V4.1 TP8 does not support DFly2")
            if (
                self.tiered_moe_offload.uses_shared_extents
                or _trellismx_sidecar_bytes(context.checkpoint) is not None
                or _is_exl3_checkpoint(context.checkpoint)
            ):
                raise UsageError("DeepSeek V4.1 TP8 requires resident experts without TrellisMX or EXL3")
            if self.draft_quantization.draft_head_quantization not in (None, "mxfp8"):
                raise UsageError("DeepSeek V4.1 SM89 TP8 requires a BF16 or MXFP8 draft head")
            if self.draft_quantization.markov_head_quantization not in (None, "fp8"):
                raise UsageError("DeepSeek V4.1 SM89 TP8 requires BF16 or FP8 Markov weights")
            if self.mla_compute_mode != "auto":
                raise UsageError("DeepSeek V4.1 SM89 TP8 requires --mla-compute-mode auto")
        if self.speculation is not None and self.speculation.method == "dfly2":
            if self.speculation.draft_tokens < 1:
                raise UsageError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if self.speculation.draft_tokens > 5:
                raise UsageError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.vocabulary_parallel_sampling:
                raise UsageError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.draft_quantization.markov_head_quantization is not None:
                raise UsageError("DeepSeek V4.1 DFly2 has no Markov transition head")
        elif self.draft_quantization.draft_body_quantization is not None:
            raise UsageError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        if self.vocabulary_parallel_sampling:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("vocabulary-parallel sampling requires positive learned draft depth")
            if self.draft_quantization.markov_head_quantization == "nvfp4":
                raise UsageError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")
            if context.world_size is not None:
                allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
                if context.world_size not in allowed_vocab:
                    allowed = " or ".join(map(str, allowed_vocab))
                    raise UsageError(
                        f"--vocabulary-parallel-sampling has no TP{context.world_size} gather; select {allowed} GPUs"
                    )
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            if context.world_size == 1 and any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("reference SM103 preparation does not support --steering-sidecar")
        if (
            self.effective_dynamic_overlays
            or self.lora_slots > 0
            or self.observatory
            or self.router_bias_profiles > 0
        ):
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError(
                    "reference SM103 preparation does not support --dynamic-overlays, --lora-slots, "
                    "--steering-profiles, --router-bias-profiles, or --observatory"
                )
        if self.copy_drafting:
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError(
                    "--copy-drafting is not supported on SM103 reference preparation; "
                    "select SM120, SM121, or SM89 GPUs"
                )
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError(
                    "--copy-drafting requires positive speculative draft depth"
                )
            if not self.vocabulary_parallel_sampling:
                raise UsageError(
                    "--copy-drafting requires --vocabulary-parallel-sampling"
                )
            if (
                context.world_size is not None
                and context.world_size < 2
                and (
                    self.hub_spoke_peers == 0
                    or self.hub_spoke_role == "RANK_ROLE_COMPUTE_PEER"
                )
            ):
                raise UsageError("--copy-drafting requires tensor parallelism (TP >= 2)")
        if self.global_kv_tap_checkpoint is not None:
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError(
                    "--global-kv-tap-checkpoint is not supported on SM103; "
                    "select SM120, SM121, or SM89 GPUs"
                )
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError(
                    "--global-kv-tap-checkpoint requires positive DSpark draft depth"
                )
            if self.speculation.method == "dfly2":
                raise UsageError(
                    "--global-kv-tap-checkpoint does not support --speculative-method dfly2"
                )
            try:
                inspect_global_kv_tap_checkpoint(
                    Path(self.global_kv_tap_checkpoint).expanduser(), verify_sha256=True
                )
            except (ValueError, OSError, TypeError, KeyError) as exc:
                raise UsageError(f"--global-kv-tap-checkpoint: {exc}") from exc
        if self.row_shard_attention and not self.row_shard_prefill:
            raise UsageError("--row-shard-attention requires --row-shard-prefill")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill and not self._is_unified_offload_export(context):
            raise UsageError("--enable-offload cannot accompany --row-shard-prefill")
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
                if context.world_size not in allowed_row_shard:
                    supported = ", ".join(map(str, allowed_row_shard))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not (_is_exl3_checkpoint(context.checkpoint) and self._is_single_gpu_probe(context.gpus))
            ):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")
        if self.resident_max_concurrency is not None and self.tiered_moe_offload.offload_max_concurrency is not None:
            raise UsageError("--resident-max-concurrency cannot accompany --offload-max-concurrency")
        if _preencoded_mxfp4_csf(context.checkpoint):
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload is not supported for pre-encoded MXFP4 CSF checkpoints")
            lcm_shards = getattr(context, "lcm_shards", None)
            if self.tiered_moe_offload.extents_dir is not None and (lcm_shards is None or int(lcm_shards) <= 1):
                raise UsageError("--offload-extents-dir is not supported for pre-encoded MXFP4 CSF checkpoints")

    def _supports_shared_extents_gpus(self, context: ParameterContext) -> bool:
        """True when context GPUs are unspecified or all support SM120/SM121 shared extents."""
        gpus = tuple(getattr(context, "gpus", None) or ())
        return not gpus or self.tiered_moe_offload.supports_gpus(gpus)

    def _uses_canonical_resident_csf(self, context: ParameterContext) -> bool:
        """True when resident canonical LCM shared-extent MXFP4 keeps per-TP CSF scales."""
        lcm_shards = getattr(context, "lcm_shards", None)
        is_resident_budget = (
            not self.tiered_moe_offload.enabled
            or self._is_unified_offload_export(context)
        )
        return (
            is_resident_budget
            and self.tiered_moe_offload.uses_shared_extents
            and self._supports_shared_extents_gpus(context)
            and lcm_shards is not None
            and int(lcm_shards) > 1
            and self.expert_scale_compression.encoding == "csf"
            and not _is_exl3_checkpoint(getattr(context, "checkpoint", None))
            and _trellismx_sidecar_bytes(getattr(context, "checkpoint", None)) is None
        )

    def without_speculation(self):
        return replace(
            super().without_speculation(),
            copy_drafting=False,
            vocabulary_parallel_sampling=False,
        )

    def unified_export_entries(
        self, context: ParameterContext, *, kernel_cache, staging_dir=None,
    ):
        if (
            self.hub_spoke_peers > 0
            and not self.hub_spoke_only
            and self.hub_spoke_role != "RANK_ROLE_COMPUTE_PEER"
        ):
            from ignition.parameters import UnifiedExportPlanEntry
            from .afd import DeepSeek41AfdPolicy, plan_dual_deployment

            if _is_exl3_checkpoint(context.checkpoint):
                hs_quant = "exl3"
            elif _trellismx_sidecar_bytes(context.checkpoint) is not None:
                hs_quant = "trellismx"
            else:
                hs_quant = "mxfp4"
            gpus = tuple(context.gpus or ())
            coord_arch = (
                self.hub_spoke_coordinator_arch
                if self.hub_spoke_coordinator_arch is not None
                else (gpus[0].capability if gpus else (12, 0))
            )
            peer_arch = (
                self.hub_spoke_peer_arch
                if self.hub_spoke_peer_arch is not None
                else (gpus[1].capability if len(gpus) >= 2 else (12, 1))
            )
            image_conc = (
                int(self.vision.image_concurrency)
                if (self.vision is not None and self.vision.image_concurrency is not None)
                else 4
            )
            if self.vision is None or self.vision.language_model_only or image_conc < 1:
                raise UsageError(
                    "unified hub-spoke dual export requires MoonViT vision enabled "
                    "with positive image_concurrency"
                )
            spec_method = None if self.speculation is None else self.speculation.method
            draft_tokens = None if self.speculation is None else self.speculation.draft_tokens
            try:
                afd_policy = DeepSeek41AfdPolicy.resolve(
                    expert_tp=self.hub_spoke_peers,
                    coordinator_arch=coord_arch,
                    peer_arch=peer_arch,
                    prefill_chunk_size=self.prefill_chunk,
                    image_concurrency=image_conc,
                    quant_format=hs_quant,
                    speculative_method=spec_method,
                    draft_tokens=draft_tokens,
                )
                ckpt_id = (
                    getattr(context.checkpoint, "repository", None)
                    or getattr(context.checkpoint, "alias", None)
                    or "deepseek41"
                )
                ckpt_rev = getattr(context.checkpoint, "revision", None) or "unknown"
                dual = plan_dual_deployment(
                    checkpoint_id=ckpt_id,
                    checkpoint_revision=ckpt_rev,
                    afd_policy=afd_policy,
                    tp2_arch=peer_arch,
                )
            except ValueError as exc:
                raise UsageError(str(exc)) from exc
            afd_dep, tp2_dep = dual.deployments
            afd_params = replace(
                self,
                hub_spoke_peers=afd_policy.topology.expert_tp,
                hub_spoke_role="RANK_ROLE_COORDINATOR",
                hub_spoke_coordinator_arch=coord_arch,
                hub_spoke_peer_arch=peer_arch,
                tensor_parallel=None,
            )
            tp2_params = replace(
                self,
                hub_spoke_peers=0,
                hub_spoke_wire_dtype="bf16",
                hub_spoke_role=None,
                hub_spoke_rank=None,
                hub_spoke_coordinator_arch=None,
                hub_spoke_peer_arch=None,
                tensor_parallel=2,
            )
            return (
                UnifiedExportPlanEntry(
                    label=afd_dep.deployment_id,
                    parameters=afd_params,
                    strip_flags=("--tensor-parallel",),
                    extra_args=(),
                ),
                UnifiedExportPlanEntry(
                    label=tp2_dep.deployment_id,
                    parameters=tp2_params,
                    strip_flags=("--hub-spoke-peers", "--hub-spoke-wire-dtype"),
                    extra_args=("--tensor-parallel", "2"),
                ),
            )
        entries = super().unified_export_entries(
            context, kernel_cache=kernel_cache, staging_dir=staging_dir,
        )
        if entries is None or (not self.row_shard_prefill and self.resident_max_concurrency is None):
            return entries
        adjusted = []
        for entry in entries:
            child_params = entry.parameters
            strip_flags = list(entry.strip_flags)
            extra_args = list(entry.extra_args)
            if self.resident_max_concurrency is not None:
                strip_flags.append("--resident-max-concurrency")
                child_params = replace(child_params, resident_max_concurrency=None)
            if child_params.tiered_moe_offload.enabled:
                if self.row_shard_prefill:
                    child_params = replace(
                        child_params,
                        row_shard_prefill=False,
                        row_shard_attention=False,
                    )
                    strip_flags.extend(("--row-shard-prefill", "--row-shard-attention"))
            elif self.resident_max_concurrency is not None:
                target_mc = int(self.resident_max_concurrency)
                base_mc = int(child_params.max_concurrency)
                spec = child_params.speculation
                if spec is not None and base_mc > 0 and target_mc != base_mc:
                    new_cap = (
                        max(spec.draft_tokens + 1, (spec.token_capacity * target_mc + base_mc - 1) // base_mc)
                        if spec.token_capacity is not None
                        else None
                    )
                    new_budget = (
                        max(1, (spec.graph_budget * target_mc + base_mc - 1) // base_mc)
                        if spec.graph_budget is not None
                        else None
                    )
                    spec = replace(spec, token_capacity=new_cap, graph_budget=new_budget)
                child_params = replace(child_params, max_concurrency=target_mc, speculation=spec)
                strip_flags.extend((
                    "--max-concurrency",
                    "--speculative-token-capacity",
                    "--speculative-graph-budget",
                ))
                extra_args.extend(("--max-concurrency", str(target_mc)))
                if spec is not None and spec.token_capacity is not None:
                    extra_args.extend(("--speculative-token-capacity", str(spec.token_capacity)))
                if spec is not None and spec.graph_budget is not None:
                    extra_args.extend(("--speculative-graph-budget", str(spec.graph_budget)))
            adjusted.append(replace(
                entry,
                parameters=child_params,
                strip_flags=tuple(dict.fromkeys(strip_flags)),
                extra_args=tuple(extra_args),
            ))
        return tuple(adjusted)

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        headroom_bytes = super().adjust_headroom_bytes(headroom_bytes, context)
        if (
            _is_exl3_checkpoint(context.checkpoint)
            and any(gpu.capability == (10, 3) for gpu in context.gpus)
        ):
            # Mark SM103 probes non-fitting during automatic selection on mixed hosts.
            return max(headroom_bytes, max(gpu.free_bytes for gpu in context.gpus) + 1)
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 2
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            # TP=2 resident 2.35 bpw TrellisMX keeps ~1.95 GiB free before tuning on 96 GiB
            # discrete GPUs, where _TUNING_GROWTH_BYTES (1 GiB) reserves physical headroom; on
            # unified-memory GPUs (>16 GiB), tight integrated preparation zeroes that 1 GiB
            # growth reserve while host_memory retains the 8 GiB OS headroom, checkpoint and
            # sidecar page cache is dropped after load, and plan.reserve_bytes still adds on top.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.uses_shared_extents
            and context.world_size == 3
            and self.expert_scale_compression.encoding == "csf"
            and _trellismx_sidecar_bytes(context.checkpoint) is None
            and self.resolve_policy(context).memory.tight_vram_export
        ):
            # TP=3 all-resident (HOT=384) CSF MXFP4 on 96 GiB SM120 GPUs reserves physical
            # headroom via tight tuning growth + VMM scratch splitting; drop base planning
            # headroom so large chunks (up to PREFILL=18432) preserve >= 2.1M KV tokens.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 4
            and self.tiered_moe_offload.uses_shared_extents
            and not self._uses_canonical_resident_csf(context)
            and not _preencoded_mxfp4_csf(context.checkpoint)
            and context.gpus
            and all(
                gpu.capability == (12, 0) and not getattr(gpu, "integrated", False)
                for gpu in context.gpus
            )
            and min(gpu.total_bytes for gpu in context.gpus) <= (100 << 30)
        ):
            # TP=4 shared-slab MXFP4 on 96 GiB discrete SM120 GPUs keeps ~2.72 GiB free before
            # tuning at concurrency 64; _TUNING_GROWTH_BYTES (1 GiB) reserves base physical
            # headroom while plan.reserve_bytes adds on top, so subtract only the base planning
            # headroom and preserve chunk-size headroom above 4,096 tokens.
            return max(0, headroom_bytes - planning.HEADROOM_BYTES)
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 8
            and context.gpus
            and all(
                gpu.capability == (8, 9) and not getattr(gpu, "integrated", False)
                for gpu in context.gpus
            )
            and min(gpu.total_bytes for gpu in context.gpus) <= (52 << 30)
            and self.prefill_chunk > planning.HEADROOM_CHUNK_TOKENS
        ):
            # TP=8 on 48 GiB discrete SM89 GPUs with prefill_chunk > 4096 (e.g. 8192) keeps
            # ~2.42 GiB free before tuning; _TUNING_GROWTH_BYTES (1 GiB) already reserves base
            # physical headroom while plan.reserve_bytes adds on top, so subtract only base
            # planning headroom and preserve chunk-size headroom above 4,096 tokens.
            return max(0, headroom_bytes - planning.HEADROOM_BYTES)
        return headroom_bytes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if (
            self.speculation is not None
            and self.speculation.method == "dspark"
            and context.checkpoint is not None
            and context.checkpoint.ranks is not None
            and context.world_size in context.checkpoint.ranks
        ):
            # Explicit --speculative-method dspark names the checkpoint integrated DSpark draft;
            # preserve checkpoint-specific rank costs (such as EXL3/TrellisMX TP1/TP2 graph budgets).
            costs = context.checkpoint.ranks[context.world_size]
        costs = super().adjust_rank_costs(costs, context)
        if self.hub_spoke_peers > 0 and self.hub_spoke_role == "RANK_ROLE_COMPUTE_PEER":
            return RankCosts(0, costs.page_bytes, costs.graph_bytes)
        if context.world_size is None:
            return costs
        if not _is_exl3_checkpoint(context.checkpoint):
            policy = self.resolve_policy(context)
            if policy.memory.graph_overhead_bytes is not None:
                costs = replace(costs, graph_bytes=min(costs.graph_bytes, policy.memory.graph_overhead_bytes))
        method = self.draft_quantization.effective_method(self.speculation)
        include_dspark = self.speculation is not None and method in (None, "dspark")
        if include_dspark and self.global_kv_tap_checkpoint is not None:
            costs = replace(
                costs,
                state_row_bytes=costs.state_row_bytes + GLOBAL_KV_INDEX_ROW_BYTES,
                graph_bytes=costs.graph_bytes
                + global_kv_tap_graph_overhead_bytes(
                    request_capacity=request_capacity(self.max_concurrency),
                    world_size=context.world_size,
                    multi_host=bool(self.multi_host),
                ),
            )
        req_cap = request_capacity(self.max_concurrency)
        overlay_bytes = 0
        if self.effective_dynamic_overlays:
            overlay_bytes += (
                estimate_dynamic_steering_bytes(
                    num_profiles=self.steering_profiles,
                    request_capacity=req_cap,
                )
                + estimate_lexotomy_bytes()
            )
        if self.router_bias_profiles > 0:
            overlay_bytes += estimate_router_bias_bytes(
                self.router_bias_profiles,
                request_capacity=req_cap,
            )
        if self.needs_untrusted_spans:
            overlay_bytes += estimate_untrusted_spans_bytes(req_cap)
        if self.observatory:
            overlay_bytes += estimate_observatory_bytes(req_cap)
        lora_cfg = self.lora_config
        if lora_cfg is not None:
            rsa_covered = 0
            if self.row_shard_attention and context.world_size > 1:
                default_cfg = ModelConfig({**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE}, {})
                rsa_covered = sum(
                    1
                    for layer_idx in row_shard_attention_encoder_layers(default_cfg)
                    if lora_cfg.contains_layer(layer_idx)
                )
            overlay_bytes += lora_cfg.estimate_device_bytes(
                world_size=context.world_size,
                row_shard_attention_layers=rsa_covered,
                request_capacity=req_cap,
            )
        if overlay_bytes > 0:
            costs = replace(costs, graph_bytes=costs.graph_bytes + overlay_bytes)
        return costs

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        shared_extents_active = (
            self.tiered_moe_offload.uses_shared_extents
            and self._supports_shared_extents_gpus(context)
        )
        if (
            shared_extents_active
            and not self._uses_canonical_resident_csf(context)
            and not _preencoded_mxfp4_csf(context.checkpoint)
            and context.recipe is not None
            and context.checkpoint is not None
            and context.world_size is not None
        ):
            # Single-slab shared and offloaded backbone routed experts bypass CSF scale
            # compression; start from native device bytes so CSF backbone scale savings are not subtracted.
            base = context.recipe.base_weights_bytes(
                context.checkpoint, context.world_size, self.speculation,
            )
            offload_params = self.tiered_moe_offload
            sidecar_bytes = _trellismx_sidecar_bytes(context.checkpoint)
            if sidecar_bytes is not None:
                offload_params = replace(offload_params, offloaded_expert_bytes=sidecar_bytes)
            weights_bytes = offload_params.adjust_weights_bytes(base, context)
        else:
            weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        exl3_estimate = getattr(context.checkpoint, "exl3_estimate", None)
        if self.hub_spoke_peers > 0:
            if exl3_estimate is not None:
                is_dfly2 = self.speculation is not None and self.speculation.method == "dfly2"
                include_dspark = self.speculation is not None and not is_dfly2
                try:
                    if self.hub_spoke_role == "RANK_ROLE_COMPUTE_PEER":
                        return exl3_estimate.compute_peer_weights_bytes(self.hub_spoke_peers)
                    coord_bytes = exl3_estimate.coordinator_weights_bytes(
                        include_dspark=include_dspark,
                        vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
                        include_engram_full=False,
                        draft_head_quantization=(
                            None if not include_dspark else self.draft_quantization.draft_head_quantization
                        ),
                        markov_head_quantization=(
                            None if not include_dspark else self.draft_quantization.markov_head_quantization
                        ),
                        include_confidence_head=bool(
                            include_dspark and self.speculation is not None and self.speculation.draft_tokens > 0
                        ),
                        include_vision=True,
                    )
                except ValueError as exc:
                    raise UsageError(str(exc)) from exc
                if is_dfly2:
                    dfly2_draft = RECIPE.speculative_methods["dfly2"].draft_bytes
                    assert dfly2_draft is not None
                    coord_bytes += dfly2_draft
                if include_dspark and self.global_kv_tap_checkpoint is not None:
                    coord_bytes += GLOBAL_KV_TAP_DEVICE_BYTES
                return coord_bytes
            routed_bytes = (
                _trellismx_sidecar_bytes(context.checkpoint)
                or self.tiered_moe_offload.offloaded_expert_bytes
            )
            if self.hub_spoke_role == "RANK_ROLE_COMPUTE_PEER":
                return -(-int(routed_bytes) // self.hub_spoke_peers)
            return max(0, weights_bytes - int(routed_bytes))
        if exl3_estimate is not None and context.world_size is not None:
            is_dfly2 = self.speculation is not None and self.speculation.method == "dfly2"
            include_dspark = self.speculation is not None and not is_dfly2
            include_engram_full = (
                context.world_size > 1
                and not self.tiered_moe_offload.enabled
                and self.prefill_chunk >= 512
                and (not self.multi_host or self.row_shard_prefill)
            )
            try:
                weights_bytes = exl3_estimate.rank_weights_bytes(
                    context.world_size,
                    include_dspark=include_dspark,
                    vocabulary_parallel_sampling=self.vocabulary_parallel_sampling and context.world_size > 1,
                    include_engram_full=include_engram_full,
                    draft_head_quantization=(
                        None if not include_dspark else self.draft_quantization.draft_head_quantization
                    ),
                    markov_head_quantization=(
                        None if not include_dspark else self.draft_quantization.markov_head_quantization
                    ),
                    include_confidence_head=bool(
                        include_dspark and self.speculation is not None and self.speculation.draft_tokens > 0
                    ),
                    include_vision=True,
                )
            except ValueError as exc:
                raise UsageError(str(exc)) from exc
            if is_dfly2:
                dfly2_draft = RECIPE.speculative_methods["dfly2"].draft_bytes
                assert dfly2_draft is not None
                weights_bytes += -(-dfly2_draft // context.world_size)
        method = self.draft_quantization.effective_method(self.speculation)
        include_dspark = self.speculation is not None and method in (None, "dspark")
        if include_dspark and self.global_kv_tap_checkpoint is not None:
            weights_bytes += GLOBAL_KV_TAP_DEVICE_BYTES
        policy = self.resolve_policy(context) if context.world_size is not None else None
        if exl3_estimate is None and policy is not None and policy.memory.host_offload_bytes:
            weights_bytes = max(0, weights_bytes - policy.memory.host_offload_bytes)
        if self.row_shard_attention and context.world_size is not None:
            replicated = replicated_attention_bytes(
                context.world_size,
                prompt_logprobs=bool(self.prompt_logprobs and self.prompt_logprobs.enabled),
                mtp_only=bool(self.speculation and self.speculation.mtp_only),
                zero_rep_attention=bool(policy is not None and policy.memory.zero_rep_attention),
                rep_wob=bool(policy is not None and policy.memory.rep_wob),
            )
            if type(replicated) is not int or replicated < 0:
                raise ValueError("replicated_attention_bytes must return a non-negative integer")
            return weights_bytes + replicated
        return weights_bytes

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        dcp_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
        entries = [item for item in entries if item[0] not in ("dcp", "dcp_degree")]
        if self.dcp_enabled:
            entries.append(("dcp", ParameterScope.DEPLOYMENT, True))
            if self.dcp_degree is not None or dcp_world in SUPPORTED_DCP_DEGREES:
                entries.append(
                    ("dcp_degree", ParameterScope.DEPLOYMENT, int(self.effective_dcp_degree(dcp_world)))
                )
        else:
            entries.append(("dcp", ParameterScope.DEPLOYMENT, False))
        if self.global_kv_tap_checkpoint is not None:
            tap_digest = _lookup_prepared_global_kv_tap_digest(
                self.global_kv_tap_checkpoint, recipe=getattr(context, "recipe", None)
            )
            if tap_digest is None:
                try:
                    tap_digest = inspect_global_kv_tap_checkpoint(
                        Path(self.global_kv_tap_checkpoint).expanduser(), verify_sha256=True
                    )["checkpoint_sha256"]
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    raise UsageError(
                        f"failed to read --global-kv-tap-checkpoint {self.global_kv_tap_checkpoint}: {exc}"
                    ) from exc
            entries.append(
                ("deepseek41.global_kv_tap_sha256", ParameterScope.DRAFT_WEIGHT, tap_digest)
            )
        steering_sha: str | None = None
        if self.steering_sidecar is not None:
            from hashlib import file_digest

            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            # Weight reuse compares target-weight parameters, not the sidecar path or tuning identity.
            try:
                with sidecar_path.open("rb") as sidecar:
                    digest = file_digest(sidecar, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --steering-sidecar file {sidecar_path}: {exc}") from exc
            steering_sha = digest
            entries.append(("deepseek41.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        if not self.effective_dynamic_overlays:
            entries = [item for item in entries if item[0] != "dynamic_overlays"]
        if self.steering_profiles == 1:
            entries = [item for item in entries if item[0] != "steering_profiles"]
        if self.router_bias_profiles == 0:
            entries = [item for item in entries if item[0] != "router_bias_profiles"]
        if not self.observatory:
            entries = [item for item in entries if item[0] != "observatory"]
        if self.lora_slots == 0:
            entries = [
                item for item in entries if item[0] not in ("lora_slots", "lora_max_rank", "lora_layers")
            ]
        policy = self.resolve_policy(context)
        if self.hub_spoke_peers > 0:
            entries = [
                item for item in entries
                if item[0] not in ("hub_spoke_peers", "hub_spoke_wire_dtype")
            ]
            entries.append(("topology_kind", ParameterScope.DEPLOYMENT, "hub_spoke"))
            entries.append(("hub_spoke_peers", ParameterScope.DEPLOYMENT, int(self.hub_spoke_peers)))
            entries.append(("expert_tp", ParameterScope.DEPLOYMENT, int(self.hub_spoke_peers)))
            entries.append((
                "hub_spoke_role",
                ParameterScope.DEPLOYMENT,
                self.hub_spoke_role or "RANK_ROLE_COORDINATOR",
            ))
            entries.append(("roce_shape", ParameterScope.DEPLOYMENT, "star"))
            entries.append(("roce_proxy_abi", ParameterScope.DEPLOYMENT, 16))
            entries.append(("hub_spoke_wire_dtype", ParameterScope.DEPLOYMENT, self.hub_spoke_wire_dtype))
            if self.hub_spoke_coordinator_arch is not None:
                entries.append((
                    "coordinator_arch",
                    ParameterScope.DEPLOYMENT,
                    list(self.hub_spoke_coordinator_arch),
                ))
            if self.hub_spoke_peer_arch is not None:
                entries.append((
                    "peer_arch",
                    ParameterScope.DEPLOYMENT,
                    list(self.hub_spoke_peer_arch),
                ))
        if policy.has_non_legacy_target_weight_layout(steering_sidecar_sha256=steering_sha):
            entries.append((
                "deepseek41.target_weight_layout_fingerprint",
                ParameterScope.TARGET_WEIGHT,
                policy.target_weight_layout_fingerprint(steering_sidecar_sha256=steering_sha),
            ))
        if policy.has_non_legacy_draft_weight_layout():
            entries.append((
                "deepseek41.draft_weight_layout_fingerprint",
                ParameterScope.DRAFT_WEIGHT,
                policy.draft_weight_layout_fingerprint(),
            ))
        return entries

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        dcp_world = (
            self.tensor_parallel
            if self.tensor_parallel is not None
            else (None if context is None else context.world_size)
        )
        if self.dcp_enabled:
            result["dcp"] = True
            if self.dcp_degree is not None or dcp_world in SUPPORTED_DCP_DEGREES:
                result["dcp_degree"] = int(self.effective_dcp_degree(dcp_world))
        else:
            result["dcp"] = False
            result["dcp_degree"] = None
        if self.speculation is not None and isinstance(result.get("speculation"), dict):
            result["speculation"] = {
                **result["speculation"],
                "vocabulary_parallel_sampling": self.vocabulary_parallel_sampling,
            }
        if self.global_kv_tap_checkpoint is None:
            result.pop("global_kv_tap_checkpoint", None)
        if not self.effective_dynamic_overlays:
            result.pop("dynamic_overlays", None)
        if self.steering_profiles == 1:
            result.pop("steering_profiles", None)
        if self.router_bias_profiles == 0:
            result.pop("router_bias_profiles", None)
        if not self.observatory:
            result.pop("observatory", None)
        if self.lora_slots == 0:
            for key in ("lora_slots", "lora_max_rank", "lora_layers"):
                result.pop(key, None)
        if self.hub_spoke_peers > 0:
            result["topology_kind"] = "hub_spoke"
            result["hub_spoke_peers"] = int(self.hub_spoke_peers)
            result["expert_tp"] = int(self.hub_spoke_peers)
            result["hub_spoke_role"] = self.hub_spoke_role or "RANK_ROLE_COORDINATOR"
            result["roce_shape"] = "star"
            result["roce_proxy_abi"] = 16
            result["hub_spoke_wire_dtype"] = self.hub_spoke_wire_dtype
            if self.hub_spoke_coordinator_arch is not None:
                result["coordinator_arch"] = list(self.hub_spoke_coordinator_arch)
            if self.hub_spoke_peer_arch is not None:
                result["peer_arch"] = list(self.hub_spoke_peer_arch)
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    import inspect
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_compute_peer_rank, prepare_rank

    global_kv_tap_checkpoint = plan.parameters.global_kv_tap_checkpoint
    if global_kv_tap_checkpoint is not None:
        clear_prepared_global_kv_tap_digest(
            global_kv_tap_checkpoint, recipe=getattr(plan, "recipe", None)
        )
    if plan.speculation is not None and plan.speculation.method == "dfly2":
        draft_checkpoint, draft_is_embedded = _resolve_dfly2_checkpoint(snapshot, plan)
    else:
        draft_checkpoint, draft_is_embedded = None, False
    from .exl3 import is_exl3_quantization
    from .trellismx import resolve_trellismx_source, trellismx_predictor_model_tag

    is_exl3 = _is_exl3_checkpoint(plan.checkpoint)
    if not is_exl3:
        cfg_file = Path(snapshot) / "config.json"
        if cfg_file.is_file():
            import json
            is_exl3 = is_exl3_quantization(json.loads(cfg_file.read_text()).get("quantization_config"))
    if is_exl3 and any(gpu.capability == (10, 3) for gpu in plan.gpus):
        raise UsageError(
            "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
        )
    tmx_world_size = (
        plan.parameters.hub_spoke_peers
        if plan.parameters.hub_spoke_peers > 0
        else plan.world_size
    )
    tmx_source = None if is_exl3 else resolve_trellismx_source(snapshot, world_size=tmx_world_size)
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        model_tag = trellismx_predictor_model_tag(tmx_source)
        offload_params = plan.parameters.tiered_moe_offload
        if tmx_source is not None:
            offload_params = replace(
                offload_params,
                default_predictor_model=model_tag,
                default_multi_gpu_predictor="none",
            )
        resolved_offload = TieredMoeAttachment.resolve_parameters(
            offload_params,
            model_tag=model_tag,
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    extra_config = (
        {
            "trellismx_sidecar_sha256": tmx_source.manifest_sha256,
            "trellismx_source": tmx_source,
        }
        if tmx_source is not None
        else ({"is_exl3": True} if is_exl3 else {})
    )
    spans_hosts = ranks is not None and len(set(ranks.hosts)) > 1
    plan_gpus = tuple(getattr(plan, "gpus", ()) or ())
    is_sm121 = (
        is_sm121_topology(tuple(gpu.capability for gpu in plan_gpus))
        if plan_gpus
        else None
    )
    param_ctx = getattr(plan, "parameter_context", None)
    if param_ctx is None and plan_gpus:
        param_ctx = ParameterContext(
            recipe=getattr(plan, "recipe", None),
            checkpoint=getattr(plan, "checkpoint", None),
            root=plan.parameters,
            gpus=plan_gpus,
            world_size=plan.world_size,
        )
    elif param_ctx is not None and not param_ctx.gpus and plan_gpus:
        param_ctx = replace(param_ctx, gpus=plan_gpus)
    policy = plan.parameters.resolve_policy(
        param_ctx,
        world_size=plan.world_size,
        trellismx=(tmx_source is not None),
        is_sm121=is_sm121,
        is_roce=(
            is_dcp_roce_topology(
                spans_hosts=spans_hosts,
                roce_ring=plan.parameters.roce_ring,
                roce_chain=plan.parameters.roce_chain,
            )
            if ranks is not None
            else None
        ),
    )
    if plan.parameters.hub_spoke_peers > 0:
        from .afd import (
            DeepSeek41AfdPolicy,
            RANK_ROLE_COMPUTE_PEER,
            RANK_ROLE_COORDINATOR,
            build_hub_spoke_rank_assignments,
        )

        hs_peers = plan.parameters.hub_spoke_peers
        hs_quant = "exl3" if is_exl3 else ("trellismx" if tmx_source is not None else "mxfp4")
        hs_gpus = tuple(plan_gpus)
        coord_arch = (
            plan.parameters.hub_spoke_coordinator_arch
            if plan.parameters.hub_spoke_coordinator_arch is not None
            else (hs_gpus[0].capability if hs_gpus else (12, 0))
        )
        peer_arch = (
            plan.parameters.hub_spoke_peer_arch
            if plan.parameters.hub_spoke_peer_arch is not None
            else (hs_gpus[1].capability if len(hs_gpus) >= 2 else (12, 1))
        )
        hs_vision = plan.parameters.vision
        hs_image_conc = (
            int(hs_vision.image_concurrency)
            if (hs_vision is not None and hs_vision.image_concurrency is not None)
            else 4
        )
        hs_spec = plan.parameters.speculation
        afd_policy = DeepSeek41AfdPolicy.resolve(
            expert_tp=hs_peers,
            coordinator_arch=coord_arch,
            peer_arch=peer_arch,
            prefill_chunk_size=plan.parameters.prefill_chunk,
            image_concurrency=hs_image_conc,
            language_model_only=bool(hs_vision is None or hs_vision.language_model_only),
            quant_format=hs_quant,
            speculative_method=None if hs_spec is None else hs_spec.method,
            draft_tokens=None if hs_spec is None else hs_spec.draft_tokens,
        )
        phys_world = afd_policy.topology.physical_world
        if plan.world_size != phys_world:
            raise UsageError(
                f"hub-spoke preparation requires physical world_size={phys_world} "
                f"(1 coordinator + {hs_peers} peers), got {plan.world_size}"
            )
        if "rank_assignments" not in inspect.signature(prepare_group).parameters:
            raise RuntimeError(
                "heterogeneous hub-spoke preparation requires Ignition prepare_group(..., rank_assignments=...) support"
            )
        all_devices = tuple(range(phys_world)) if ranks is None else (0,) * phys_world
        all_hosts = None if ranks is None else ranks.hosts
        coord_params = replace(
            plan.parameters,
            hub_spoke_peers=hs_peers,
            hub_spoke_role=RANK_ROLE_COORDINATOR,
            hub_spoke_coordinator_arch=coord_arch,
            hub_spoke_peer_arch=peer_arch,
        )
        peer_vision = replace(hs_vision, language_model_only=True, image_concurrency=0) if hs_vision is not None else None
        peer_params = replace(
            plan.parameters,
            hub_spoke_peers=hs_peers,
            hub_spoke_role=RANK_ROLE_COMPUTE_PEER,
            hub_spoke_coordinator_arch=coord_arch,
            hub_spoke_peer_arch=peer_arch,
            vision=peer_vision,
        )
        coord_config = PreparationConfig(
            **{**prep_kwargs, "parameters": coord_params},
            devices=(all_devices[0],),
            hosts=None if all_hosts is None else (all_hosts[0],),
            minimum_pages=plan.minimum_pages,
            draft_checkpoint=draft_checkpoint,
            draft_is_embedded=draft_is_embedded,
            sm103=None,
            is_sm121=(coord_arch == (12, 1)),
            is_sm89=False,
            lcm_shards=getattr(getattr(plan, "parameter_context", None), "lcm_shards", None),
            policy=afd_policy.base,
            hub_spoke_role=RANK_ROLE_COORDINATOR,
            hub_spoke_rank=0,
            hub_spoke_expert_tp=hs_peers,
            physical_world_size=phys_world,
            **extra_config,
        )
        peer_config = PreparationConfig(
            **{**prep_kwargs, "parameters": peer_params},
            devices=(all_devices[1],),
            hosts=None if all_hosts is None else (all_hosts[1],),
            minimum_pages=0,
            draft_checkpoint=None,
            draft_is_embedded=False,
            sm103=None,
            is_sm121=(peer_arch == (12, 1)),
            is_sm89=False,
            lcm_shards=None,
            policy=afd_policy.base,
            hub_spoke_role=RANK_ROLE_COMPUTE_PEER,
            hub_spoke_rank=1,
            hub_spoke_expert_rank=0,
            hub_spoke_expert_tp=hs_peers,
            physical_world_size=phys_world,
            **extra_config,
        )
        rank_assignments = build_hub_spoke_rank_assignments(
            coord_config,
            peer_config,
            afd_policy,
            devices=all_devices,
            hosts=all_hosts,
            coordinator_prepare=prepare_rank,
            peer_prepare=prepare_compute_peer_rank,
        )
        prepared = prepare_group(
            snapshot,
            coord_config,
            prepare_rank,
            progress=progress,
            core_storage=core_storage,
            ranks=ranks,
            checkpoint=plan.checkpoint,
            rank_assignments=rank_assignments,
        )
    else:
        config = PreparationConfig(
            **prep_kwargs,
            devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
            hosts=None if ranks is None else ranks.hosts,
            minimum_pages=plan.minimum_pages,
            draft_checkpoint=draft_checkpoint,
            draft_is_embedded=draft_is_embedded,
            sm103=getattr(plan, "sm103", None),
            is_sm121=is_sm121,
            is_sm89=(
                all(gpu.capability == (8, 9) for gpu in plan_gpus)
                if plan_gpus
                else None
            ),
            lcm_shards=getattr(getattr(plan, "parameter_context", None), "lcm_shards", None),
            policy=policy,
            **extra_config,
        )
        if plan.world_size == 1:
            prepared = prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
        else:
            prepared = prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                                     ranks=ranks, checkpoint=plan.checkpoint)
    try:
        if global_kv_tap_checkpoint is not None:
            loaded_tap_digest = _prepared_global_kv_tap_digest(prepared)
            if loaded_tap_digest is None:
                raise RuntimeError(
                    f"GlobalKVTap preparation completed for {global_kv_tap_checkpoint} "
                    "without a verified loaded checkpoint digest"
                )
            record_prepared_global_kv_tap_digest(
                global_kv_tap_checkpoint, loaded_tap_digest, recipe=getattr(plan, "recipe", None)
            )
    except BaseException:
        close = getattr(prepared, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        raise
    return prepared


def _inspect_exl3_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    import json

    from .exl3 import estimate_exl3_checkpoint_bytes, is_exl3_quantization

    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if not is_exl3_quantization(raw.get("quantization_config")):
        return None
    estimate = estimate_exl3_checkpoint_bytes(metadata, raw)
    device_bytes = estimate.device_bytes
    draft_bytes = estimate.draft_bytes
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=draft_bytes,
        scale_compressed_device_bytes={},
        ranks=_rank_costs_table(3_043_840, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
        plain_ranks=_rank_costs_table(2_841_088, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
    )
    return DeepSeek41Checkpoint(
        **base_fields,
        exl3_codebook=str(raw["quantization_config"]["codebook"]).strip().lower(),
        exl3_replicated_bytes=estimate.backbone_replicated_bytes,
        exl3_draft_replicated_bytes=estimate.draft_replicated_bytes,
        exl3_estimate=estimate,
    )


def _inspect_trellismx_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    exl3 = _inspect_exl3_replacement(metadata, replacement)
    if exl3 is not None:
        return exl3
    from .trellismx import resolve_trellismx_source

    source = resolve_trellismx_source(metadata)
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    if source is None:
        config_path = Path(metadata) / "config.json"
        if config_path.is_file():
            try:
                raw = json.loads(config_path.read_text())
            except Exception:
                raw = None
            quant = raw.get("quantization_config") if isinstance(raw, dict) else None
            if isinstance(quant, dict) and str(quant.get("quant_method", "")).lower() == "mxfp4_csf":
                return DeepSeek41Checkpoint(**base_fields, preencoded_mxfp4_csf=True)
        return None
    non_moe_bytes = max(
        0,
        replacement.device_bytes - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes,
    )
    device_bytes = source.total_sidecar_bytes + non_moe_bytes
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=replacement.draft_bytes,
        scale_compressed_device_bytes={"csf": device_bytes},
        ranks=_rank_costs_table(3_043_840, low_overhead_worlds=(1, 2)),
        plain_ranks=_rank_costs_table(2_841_088, low_overhead_worlds=(1, 2)),
    )
    return DeepSeek41Checkpoint(
        **base_fields,
        trellismx_sidecar_bytes=source.total_sidecar_bytes,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="deepseek41",
    preparation_capabilities=(*planning.SUPPORTED_CAPABILITIES, (8, 9)),
    served_model_name="DeepSeek-V4.1-Flash",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_trellismx_replacement,
    speculative_methods=MappingProxyType({
        "dspark": SpeculativeMethod(_rank_costs_table(3_043_840, tp8_graph_bytes=4 << 30), draft_bytes=None),
        "dfly2": SpeculativeMethod(
            _rank_costs_table(2_847_232, tp8_graph_bytes=4 << 30),
            draft_bytes=8_847_248_264, label="DFly2", mixed_prefill=False,
        ),
    }),
    # Recommended sampling, including top-p 1.0:
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference and
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#minimal-inference.
    # Repetition-penalty bounds enable measured use over prompt + output, matching vLLM/HF semantics.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=1., top_k=-1,
        ranges={
            "temperature": SamplingRange(0.0, 2.0),
            "top_p": SamplingRange(0.01, 1.0),
            "top_k": SamplingRange(-1, 100000),
            "min_p": SamplingRange(0.0, 1.0),
            "repetition_penalty": SamplingRange(1.0, 1.1),
            "presence_penalty": SamplingRange(-2.0, 2.0),
            "frequency_penalty": SamplingRange(-2.0, 2.0),
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="deepseek-v4.1-flash",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Real 1-bit CSF compresses ~12.6 GiB out of 15.82 GiB routed scales; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 293_028_307_272},
        ),
        Checkpoint(
            alias="deepseek-v4.1-flash-1214",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1214",
            revision="8108c1f477ea07125394e8be834696f6f9b13cfe",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Real 1-bit CSF compresses ~12.6 GiB out of 15.82 GiB routed scales; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 293_028_307_272},
        ),
    ),
    context=1048576,
    page_tokens=128,
    parameters=DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    max_images=4,
    image_bytes=32 << 20,
    ranks=_rank_costs_table(3_043_840, tp8_graph_bytes=4 << 30),
    plain_ranks=_rank_costs_table(2_841_088, tp8_graph_bytes=7 << 29),
)
