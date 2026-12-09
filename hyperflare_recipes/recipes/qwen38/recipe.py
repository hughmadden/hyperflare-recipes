# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoint, parameters, serving range, and memory costs of the Qwen 3.8 recipe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
    SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.components.photon import (
    PHOTON_PARAMETER,
    PhotonMode,
    VALID_KV_RATIOS,
    VALID_PHOTON_MODES,
    partition_qwen4_qsa_layers,
)
from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .checkpoint_schema import ARCHITECTURE, MODEL_ID, PLE_PREFIX, REVISION, TEXT_GEOMETRY
from .draft_config import draft_spec
from .geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY, geometry_for_config

# Twelve target sparse-attention layers each store one page; learned drafts add the draft layer's.
_TARGET_PAGE_LAYERS = 12
# Rough estimates of what a rank holds beyond stored weights, state rows, and
# pages: prepared weight layouts, replicated tensors, operator scratch, graphs, and
# the CUDA context. They serve every speculation setting.
# Conservative 40% estimate of NVFP4 routed-expert block-scale bytes saved by CSF; loading measures actual CSF size.
_CSF_ESTIMATED_SCALE_SAVING_NUM = 2
_CSF_ESTIMATED_SCALE_SAVING_DEN = 5

_GRAPH_BYTES = {1: 7168 << 20, 2: 8000 << 20, 4: 8576 << 20}
# TP1 reserve reflects measured SM120 Qwen4-35B capture pool (~710 MiB); TP2/TP4 retain conservative defaults.
_GRAPH_BYTES_QWEN4_35B = {1: 2560 << 20, 2: 5632 << 20, 4: 6144 << 20}
_MOE_DECODE_A16_INTERMEDIATE_WIDTH = 640

# Measured per-extra-pass continuation state bytes and KV page bytes for Looped-Qwen4-35B-A3B
# (12 core GDN + 4 core QSA layers per extra pass; verified against HybridStateLayout.build).
_LOOP_EXTRA_PASS_STATE_BYTES_PLAIN = {1: 26_041_344, 2: 13_032_448, 4: 6_593_536}
_LOOP_EXTRA_PASS_STATE_BYTES_DFLASH2 = {1: 27_430_912, 2: 13_733_888, 4: 6_950_912}
_LOOP_EXTRA_PASS_PAGE_BYTES = {1: 4 * 69_632, 2: 4 * 36_864, 4: 4 * 36_864}
_LOOP_EXTRA_DEPTH_GRAPH_BYTES = 512 << 20
_LOOP_SIDECAR_WEIGHT_BYTES = 72 << 20
_B12X_ENVIRONMENT = MappingProxyType({
    "B12X_HX6_MOE_PREFILL_THRESHOLD": os.environ.get("B12X_HX6_MOE_PREFILL_THRESHOLD") or "auto",
    "B12X_HX6_MOE_W6A8_VERIFY_MIN_M": os.environ.get("B12X_HX6_MOE_W6A8_VERIFY_MIN_M") or "auto",
    "B12X_SM89_GDN_PRELOAD": os.environ.get("B12X_SM89_GDN_PRELOAD") or "1",
    "B12X_SM89_PIGEONHOLE_TOPK": os.environ.get("B12X_SM89_PIGEONHOLE_TOPK") or "1",
})

# Flare-PHOTON per-page accounting constants (aligned with b12x.attention.qsa.photon_bvh & Helios PhotonPageBudget):
# - L2 BVH outward-rounded BF16 page summary (3*128*2 B BF16 + 12 B radius/max_norm/valid) = 780 B per QSA page.
# - Compressible FP8 main_k + main_v bytes per 64-token QSA page per rank:
#     TP1 (kv_heads=2): 2 * 64 * 2 * 256 = 65,536 B (plus 4,096 B already-4:1 compressed_k_cache = 69,632 B total)
#     TP2/TP4 (kv_heads=1): 2 * 64 * 1 * 256 = 32,768 B (plus 4,096 B already-4:1 compressed_k_cache = 36,864 B total)
#   HybridDiag compresses ONLY main_k + main_v, NEVER double-compressing compressed_k_cache (F-03).
_PHOTON_BVH_BYTES_PER_QSA_PAGE = 780
_PHOTON_QSA_MAIN_KV_BYTES_PER_LAYER = {1: 65_536, 2: 32_768, 4: 32_768}
_PHOTON_SINK_TOKENS = 256
_PHOTON_NEAR_WINDOW = 1024
_PHOTON_PAGE_TOKENS = 64
_PHOTON_SIDECAR_WEIGHT_BYTES = 8 << 20


def _parse_loop_depths_pure(raw: str) -> tuple[int, ...]:
    parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not parts:
        raise UsageError("--loop-depths must be a non-empty comma-separated list of integers in 1..8")
    values: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as error:
            raise UsageError(f"--loop-depths contains invalid integer {part!r}") from error
        if not 1 <= value <= 8:
            raise UsageError(f"--loop-depths values must lie in 1..8; got {value}")
        values.append(value)
    if len(set(values)) != len(values):
        raise UsageError(f"--loop-depths must not contain duplicate depths: {raw!r}")
    return tuple(sorted(values))


@dataclass(frozen=True)
class LoopParameters(ParameterGroup):
    """Multi-depth looped core execution sharing base Qwen4-35B-A3B weights."""

    default_group: ClassVar[str | None] = "advanced options"

    sidecar: str | None = param(
        None,
        flag="--loop-sidecar",
        metavar="PATH",
        value_type=str,
        manifest_key="loop_sidecar",
        dict_key="loop_sidecar",
        scope=ParameterScope.TARGET_WEIGHT,
        help="path to a Looped-Qwen4-35B-A3B sidecar checkpoint (.safetensors or directory) enabling "
             "shared-weight T=1/T=2/T=3 serving variants",
    )
    depths: str = param(
        "1,2,3",
        flag="--loop-depths",
        metavar="LIST",
        value_type=str,
        manifest_key="loop_depths",
        dict_key="loop_depths",
        scope=ParameterScope.DEPLOYMENT,
        default_label="1,2,3",
        help="comma-separated pass depths to prepare with --loop-sidecar (must include 1 and a depth >= 2)",
    )
    loop_cd: bool = param(
        True,
        negated_flag="--no-loop-cd",
        manifest_key="loop_cd",
        dict_key="loop_cd",
        scope=ParameterScope.DEPLOYMENT,
        default_label="enabled",
        help="disable LoopCD-Hidden per-request core parameter and -CD model variants",
    )
    loop_cd_variants: bool = param(
        True,
        negated_flag="--no-loop-cd-variants",
        manifest_key="loop_cd_variants",
        dict_key="loop_cd_variants",
        scope=ParameterScope.DEPLOYMENT,
        default_label="enabled",
        help="suppress separate -CD model variants while keeping the loop_cd_omega core parameter active",
    )

    def parsed_depths(self) -> tuple[int, ...]:
        if self.sidecar is None:
            return (1,)
        return _parse_loop_depths_pure(self.depths)

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.sidecar is None:
            if self.depths != "1,2,3" or not self.loop_cd or not self.loop_cd_variants:
                raise UsageError("--loop-depths, --no-loop-cd, and --no-loop-cd-variants require --loop-sidecar")
            return
        if _geometry_for_context(context) is not QWEN4_35B_GEOMETRY:
            raise UsageError("--loop-sidecar is supported only for qwen4_35b")
        depths = self.parsed_depths()
        if 1 not in depths or max(depths) < 2:
            raise UsageError("--loop-depths must include 1 (stock non-looped) and at least one depth >= 2")
        root = context.root
        if root is not None:
            if root.mixed_prefill is not None and root.mixed_prefill.enabled:
                raise UsageError("--loop-sidecar cannot accompany --mixed-prefill")
            if root.speculation is not None and root.speculation.method != "dflash2":
                raise UsageError("--loop-sidecar supports plain serving or --speculative-method dflash2, not classic mtp")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        if self.sidecar is None:
            return weights_bytes
        return weights_bytes + _LOOP_SIDECAR_WEIGHT_BYTES

    def adjust_rank_costs(self, costs, context: ParameterContext):
        if self.sidecar is None or context.world_size is None:
            return costs
        depths = self.parsed_depths()
        extra_passes = max(depths) - 1
        extra_depths = len(depths) - 1
        spec = None if context.root is None else context.root.speculation
        is_dflash2 = spec is not None and spec.method == "dflash2"
        state_table = _LOOP_EXTRA_PASS_STATE_BYTES_DFLASH2 if is_dflash2 else _LOOP_EXTRA_PASS_STATE_BYTES_PLAIN
        ws = context.world_size
        if ws not in state_table:
            return costs
        return replace(
            costs,
            state_row_bytes=costs.state_row_bytes + extra_passes * state_table[ws],
            page_bytes=costs.page_bytes + extra_passes * _LOOP_EXTRA_PASS_PAGE_BYTES[ws],
            graph_bytes=costs.graph_bytes + extra_depths * _LOOP_EXTRA_DEPTH_GRAPH_BYTES,
        )

    def manifest_parameters(self, context: ParameterContext):
        if self.sidecar is None:
            return []
        depths = self.parsed_depths()
        items = [
            ("loop_sidecar", ParameterScope.TARGET_WEIGHT, self.sidecar),
            ("loop_depths", ParameterScope.DEPLOYMENT, ",".join(str(d) for d in depths)),
            ("loop_cd", ParameterScope.DEPLOYMENT, bool(self.loop_cd)),
        ]
        if not self.loop_cd_variants:
            items.append(("loop_cd_variants", ParameterScope.DEPLOYMENT, False))
        return items

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if self.sidecar is None:
            return []
        depths = self.parsed_depths()
        args = ["--loop-sidecar", self.sidecar]
        if depths != (1, 2, 3):
            args.extend(["--loop-depths", ",".join(str(d) for d in depths)])
        if not self.loop_cd:
            args.append("--no-loop-cd")
        if not self.loop_cd_variants:
            args.append("--no-loop-cd-variants")
        return args

    def to_dict(self, context: ParameterContext | None = None) -> dict:
        if self.sidecar is None:
            return {}
        result = {
            "loop_sidecar": self.sidecar,
            "loop_depths": list(self.parsed_depths()),
            "loop_cd": bool(self.loop_cd),
        }
        if not self.loop_cd_variants:
            result["loop_cd_variants"] = False
        return result

    def status_parts(self, context: ParameterContext) -> list[str]:
        if self.sidecar is None:
            return []
        depths = ",".join(str(d) for d in self.parsed_depths())
        suffix = " + LoopCD" if self.loop_cd else ""
        return [f"looped T={depths}{suffix}"]


@dataclass(frozen=True)
class PhotonParameters(ParameterGroup):
    """Flare-PHOTON adaptive hierarchical QSA index, HybridDiag looped KV, and guarded prefill."""

    default_group: ClassVar[str | None] = "advanced options"

    mode: str = param(
        "off",
        flag="--photon-mode",
        metavar="MODE",
        choices=VALID_PHOTON_MODES,
        manifest_key="photon_mode",
        dict_key="photon_mode",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="Flare-PHOTON execution mode: off (0-ULP stock), index (PHOTON-BVH L2 QSA index), "
             "hybrid-kv (BVH + norm-calibrated 4:1 looped far-KV), or full (+ guarded salience prefill)",
    )
    bvh_budget: int = param(
        256,
        flag="--photon-bvh-budget",
        metavar="PAGES",
        value_type=int,
        manifest_key="photon_bvh_budget",
        dict_key="photon_bvh_budget",
        scope=ParameterScope.DEPLOYMENT,
        default_label="256",
        help="PHOTON-BVH max coarse pages per query (0 = exact branch-and-bound; >=32 = static CUDA-graph budget)",
    )
    kv_ratio: int = param(
        4,
        flag="--photon-kv-ratio",
        metavar="RATIO",
        value_type=int,
        choices=VALID_KV_RATIOS,
        manifest_key="photon_kv_ratio",
        dict_key="photon_kv_ratio",
        scope=ParameterScope.DEPLOYMENT,
        default_label="4",
        help="HybridDiag far-KV block compression ratio on intermediate looped core QSA layers (2, 4, or 8)",
    )
    prefill_guard_head: int = param(
        4096,
        flag="--photon-prefill-guard-head",
        metavar="TOKENS",
        value_type=int,
        manifest_key="photon_prefill_guard_head",
        dict_key="photon_prefill_guard_head",
        scope=ParameterScope.DEPLOYMENT,
        default_label="4096",
        help="leading prompt tokens permanently kept 1:1 exact during guarded salience prefill",
    )
    prefill_guard_tail: int = param(
        4096,
        flag="--photon-prefill-guard-tail",
        metavar="TOKENS",
        value_type=int,
        manifest_key="photon_prefill_guard_tail",
        dict_key="photon_prefill_guard_tail",
        scope=ParameterScope.DEPLOYMENT,
        default_label="4096",
        help="trailing prompt tokens permanently kept 1:1 exact during guarded salience prefill",
    )
    preserve_t1_exact: bool = param(
        True,
        negated_flag="--no-photon-preserve-t1-exact",
        manifest_key="photon_preserve_t1_exact",
        dict_key="photon_preserve_t1_exact",
        scope=ParameterScope.DEPLOYMENT,
        default_label="enabled",
        help="keep pass-0 core QSA buffers 1:1 exact when sharing one static pool with stock T=1 "
             "(disable for dedicated T>=2 or per-variant Elastic VMM far pools to unlock full 1.50x KV)",
    )
    sidecar: str | None = param(
        None,
        flag="--photon-sidecar",
        metavar="PATH",
        value_type=str,
        manifest_key="photon_sidecar",
        dict_key="photon_sidecar",
        scope=ParameterScope.TARGET_WEIGHT,
        help="optional safetensors path containing trained FP32 head-isolated HybridDiag PHOTON weights",
    )

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def parsed_mode(self) -> PhotonMode:
        return PhotonMode.from_name(self.mode)

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not self.enabled:
            if (
                self.bvh_budget != 256
                or self.kv_ratio != 4
                or self.prefill_guard_head != 4096
                or self.prefill_guard_tail != 4096
                or not self.preserve_t1_exact
                or self.sidecar is not None
            ):
                raise UsageError("PHOTON tuning flags and --photon-sidecar require --photon-mode != off")
            return
        if self.bvh_budget < 0 or (0 < self.bvh_budget < 32):
            raise UsageError("--photon-bvh-budget must be 0 (exact branch-and-bound) or >= 32 pages")
        if self.prefill_guard_head < 0 or self.prefill_guard_tail < 0:
            raise UsageError("--photon-prefill-guard-head and --photon-prefill-guard-tail must be non-negative")
        if self.sidecar is not None:
            sidecar_path = Path(self.sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--photon-sidecar file does not exist: {sidecar_path}")
        root = context.root
        has_loop = root is not None and getattr(root, "loop", None) is not None and root.loop.sidecar is not None
        if not self.preserve_t1_exact and not has_loop:
            raise UsageError("--no-photon-preserve-t1-exact requires --loop-sidecar (T>=2)")
        if self.mode == "hybrid-kv":
            if not has_loop:
                raise UsageError(
                    "--photon-mode hybrid-kv on Qwen4 requires --loop-sidecar (T>=2) so anchor T=1 QSA layers stay exact; "
                    "use --photon-mode index or full for T=1"
                )
            if self.preserve_t1_exact and max(root.loop.parsed_depths()) < 3:
                raise UsageError(
                    "--photon-mode hybrid-kv with --photon-preserve-t1-exact requires max loop depth >= 3 "
                    "(or pass --no-photon-preserve-t1-exact for per-variant Elastic VMM far-pool compression on T=2)"
                )
        if self.mode == "full" and has_loop and self.preserve_t1_exact and max(root.loop.parsed_depths()) < 3:
            raise UsageError(
                "--photon-mode full with --loop-sidecar and --photon-preserve-t1-exact requires max loop depth >= 3 "
                "(or pass --no-photon-preserve-t1-exact for per-variant Elastic VMM far-pool compression on T=2)"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        if not self.enabled or self.sidecar is None:
            return weights_bytes
        return weights_bytes + _PHOTON_SIDECAR_WEIGHT_BYTES

    def adjust_rank_costs(self, costs, context: ParameterContext):
        if not self.enabled or context.world_size is None:
            return costs
        ws = context.world_size
        if ws not in _PHOTON_QSA_MAIN_KV_BYTES_PER_LAYER:
            return costs
        geometry = _geometry_for_context(context)
        root = context.root
        loop_group = None if root is None else getattr(root, "loop", None)
        max_depth = max(loop_group.parsed_depths()) if (loop_group is not None and loop_group.sidecar is not None) else 1

        partition = partition_qwen4_qsa_layers(
            geometry.qsa_layers,
            loop_passes=max_depth,
            block_size=self.kv_ratio,
            preserve_t1_p0_exact=self.preserve_t1_exact,
        )
        # Level-2 BVH outward-rounded BF16 page summary metadata per active QSA layer (780 B/page).
        bvh_overhead = partition.total_layers * _PHOTON_BVH_BYTES_PER_QSA_PAGE

        # HybridDiag compresses ONLY main_k + main_v (32,768 B TP2 / 65,536 B TP1); QSA's 4,096 B
        # Level-1 compressed_k_cache is already 4:1 and NEVER double-compressed (F-03).
        kv_savings = 0
        ring_state_bytes = 0
        if self.mode in ("hybrid-kv", "full") and partition.compressed_far_layers:
            main_kv_bytes = _PHOTON_QSA_MAIN_KV_BYTES_PER_LAYER[ws]
            compressed_layers = len(partition.compressed_far_layers)
            kv_savings = (compressed_layers * main_kv_bytes * (self.kv_ratio - 1)) // self.kv_ratio
            # Exact 1:1 Sink + Near ring per concurrent active request row (2.5 MiB for 4L / 5.0 MiB for 8L on TP2).
            bytes_per_tok_layer = main_kv_bytes // _PHOTON_PAGE_TOKENS
            ring_state_bytes = (_PHOTON_SINK_TOKENS + _PHOTON_NEAR_WINDOW) * compressed_layers * bytes_per_tok_layer

        adjusted_page_bytes = max(1, costs.page_bytes + bvh_overhead - kv_savings)
        return replace(
            costs,
            state_row_bytes=costs.state_row_bytes + ring_state_bytes,
            page_bytes=adjusted_page_bytes,
        )

    def manifest_parameters(self, context: ParameterContext):
        if not self.enabled:
            return []
        items = [
            ("photon_mode", ParameterScope.DEPLOYMENT, self.mode),
            ("photon_bvh_budget", ParameterScope.DEPLOYMENT, int(self.bvh_budget)),
            ("photon_kv_ratio", ParameterScope.DEPLOYMENT, int(self.kv_ratio)),
            ("photon_prefill_guard_head", ParameterScope.DEPLOYMENT, int(self.prefill_guard_head)),
            ("photon_prefill_guard_tail", ParameterScope.DEPLOYMENT, int(self.prefill_guard_tail)),
            ("photon_preserve_t1_exact", ParameterScope.DEPLOYMENT, bool(self.preserve_t1_exact)),
        ]
        if self.sidecar is not None:
            items.append(("photon_sidecar", ParameterScope.TARGET_WEIGHT, self.sidecar))
        return items

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.enabled:
            return []
        args = ["--photon-mode", self.mode]
        if self.bvh_budget != 256:
            args.extend(["--photon-bvh-budget", str(self.bvh_budget)])
        if self.kv_ratio != 4:
            args.extend(["--photon-kv-ratio", str(self.kv_ratio)])
        if self.prefill_guard_head != 4096:
            args.extend(["--photon-prefill-guard-head", str(self.prefill_guard_head)])
        if self.prefill_guard_tail != 4096:
            args.extend(["--photon-prefill-guard-tail", str(self.prefill_guard_tail)])
        if not self.preserve_t1_exact:
            args.append("--no-photon-preserve-t1-exact")
        if self.sidecar is not None:
            args.extend(["--photon-sidecar", self.sidecar])
        return args

    def to_dict(self, context: ParameterContext | None = None) -> dict:
        if not self.enabled:
            return {}
        result = {
            "photon_mode": self.mode,
            "photon_bvh_budget": int(self.bvh_budget),
            "photon_kv_ratio": int(self.kv_ratio),
            "photon_prefill_guard_head": int(self.prefill_guard_head),
            "photon_prefill_guard_tail": int(self.prefill_guard_tail),
            "photon_preserve_t1_exact": bool(self.preserve_t1_exact),
        }
        if self.sidecar is not None:
            result["photon_sidecar"] = self.sidecar
        return result

    def status_parts(self, context: ParameterContext) -> list[str]:
        if not self.enabled:
            return []
        bvh_label = "exact-BVH" if self.bvh_budget == 0 else f"BVH@{self.bvh_budget}"
        root = context.root
        has_loop = root is not None and getattr(root, "loop", None) is not None and root.loop.sidecar is not None
        kv_label = f"{self.kv_ratio}:1" if (self.mode in ("hybrid-kv", "full") and has_loop) else "exact-KV"
        return [f"PHOTON={self.mode} ({bvh_label}, {kv_label})"]


def _costs(state_row_bytes, page_layer_bytes, graph_bytes, *, speculating, target_layers=_TARGET_PAGE_LAYERS):
    layers = target_layers + int(speculating)
    return RankCosts(state_row_bytes, layers * page_layer_bytes, graph_bytes)


def _geometry_for_context(context: ParameterContext):
    if ((context.checkpoint is not None and context.checkpoint.architecture == QWEN4_35B_GEOMETRY.architecture)
            or (context.recipe is not None and context.recipe.name == QWEN4_35B_GEOMETRY.name)):
        return QWEN4_35B_GEOMETRY
    return QWEN38_GEOMETRY


@dataclass(frozen=True)
class Qwen38Checkpoint(Checkpoint):
    """Qwen3.8 checkpoint carrying the checkpoint configuration's validated rotary parameters."""

    rope_parameters: Mapping[str, object] | None = None
    bf16_mtp_experts: bool = False
    is_hexint: bool = False


@dataclass(frozen=True)
class Qwen38Parameters(RecipeParameters):
    """Preparation parameters for Qwen3.8 Flash Next."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(requires_speculation=True)
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("mxfp8", "nvfp4"),
    )
    tiered_moe_offload: TieredMoeOffloadParameters = TieredMoeOffloadParameters(
        offloaded_expert_bytes=67_947_724_800,
        default_predictor_model="qwen38",
    )
    loop: LoopParameters = LoopParameters()
    photon: PhotonParameters = PhotonParameters()
    force_moe_decode_a16: bool = param(
        False,
        flag="--force-moe-decode-a16",
        group="advanced options",
        boolean_optional=True,
        scope=ParameterScope.DEPLOYMENT,
        help="use W4A16 target routed experts for decode and verification, with calibrated A4 prefill;"
             " requires SM120/121 and separate prefill graphs",
        status_label=lambda v: "MoE decode A16 / prefill A4" if v else None,
    )
    shard_hyperconnections: bool = param(
        False,
        flag="--shard-hyperconnections",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="replicated",
        help="shard hyperconnection bottlenecks across TP ranks with BF16 gate-logit reduction",
        status_label=lambda v: "BF16 sharded hyperconnections" if v else None,
    )
    mtp_expert_quantization: str | None = param(
        None,
        flag="--mtp-expert-quantization",
        choices=("nvfp4",),
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        manifest_key="mtp_expert_quantization",
        requires_speculation=True,
        default_label="checkpoint precision",
        help="quantize fused BF16 MTP routed experts online to NVFP4 W4A16",
        status_label=lambda v: f"MTP experts {v.upper()}" if v else None,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a safetensors steering sidecar removing up to two orthonormal directions from attention outputs, scaled per request by core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )

    def validate(self, context: ParameterContext) -> None:
        if isinstance(context.checkpoint, Qwen38Checkpoint) and context.checkpoint.is_hexint:
            if self.tiered_moe_offload.enabled:
                raise UsageError("--tiered-moe-offload is not supported for HEXINT6/HEXINT8 (HX6/HX8) checkpoints")
            if (
                self.speculation is not None
                and self.speculation.method == "mtp"
                and any(gpu.capability < (10, 0) for gpu in context.gpus)
            ):
                raise UsageError(
                    "classic MTP speculation is not supported on SM89 (capability < 10.0) for "
                    "HEXINT6/HEXINT8 checkpoints; pass --speculative-method dflash2 or --no-mtp"
                )
        super().validate(context)
        geometry = _geometry_for_context(context)
        if (context.checkpoint is not None and context.checkpoint.context is not None
                and context.checkpoint.context > geometry.max_position_embeddings
                and any(gpu.capability == (10, 3) for gpu in context.gpus)):
            raise UsageError("a rope-scaled context is not measured on SM103")
        draft_limit = draft_spec(geometry).expected.get("max_position_embeddings")
        if (self.speculation is not None and self.speculation.method == "dflash2"
                and draft_limit is not None
                and context.checkpoint is not None and context.checkpoint.context is not None
                and context.checkpoint.context > draft_limit):
            raise UsageError(
                f"context {context.checkpoint.context:,} exceeds DFlash2 draft "
                f"max_position_embeddings {draft_limit:,}"
            )
        if self.expert_scale_compression.encoding is not None:
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--expert-scale-compression requires SM120/121 GPUs")
            if self.tiered_moe_offload.uses_shared_extents:
                raise UsageError("--expert-scale-compression cannot accompany tiered MoE offload")
        if self.force_moe_decode_a16:
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--force-moe-decode-a16 requires SM120/121 packed NVFP4 experts")
            if context.world_size is not None and (geometry.moe_intermediate_size // context.world_size) % 64:
                raise UsageError(
                    "--force-moe-decode-a16 requires rank-local expert intermediate width divisible by 64"
                )
            if self.mixed_prefill is not None and self.mixed_prefill.enabled:
                raise UsageError(
                    "--force-moe-decode-a16 cannot accompany --mixed-prefill: combined rows share one expert precision"
                )
        if self.shard_hyperconnections and context.world_size is not None and context.world_size < 2:
            raise UsageError("--shard-hyperconnections requires tensor parallelism")
        if (
            self.shard_hyperconnections
            and context.world_size is not None
            and geometry.hc_lowrank % (16 * context.world_size) != 0
        ):
            raise UsageError(
                f"--shard-hyperconnections requires hc_lowrank ({geometry.hc_lowrank}) "
                f"divisible by 16 * world_size ({16 * context.world_size})"
            )
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
        if (
            self.online_mxfp8.enabled
            or self.draft_quantization.draft_head_quantization is not None
        ) and (self.speculation is None or self.speculation.method != "dflash2"):
            raise UsageError("Flash Next online MXFP8 and draft head conversion require --speculative-method dflash2")
        if self.mtp_expert_quantization is not None and (
            self.speculation is None or (self.speculation.method or "mtp") != "mtp"
        ):
            raise UsageError("--mtp-expert-quantization requires --speculative-method mtp")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        checkpoint = context.checkpoint
        if (
            self.mtp_expert_quantization == "nvfp4"
            and isinstance(checkpoint, Qwen38Checkpoint)
            and checkpoint.bf16_mtp_experts
            and context.world_size
        ):
            g = _geometry_for_context(context)
            bf16_bytes = g.num_experts * 3 * g.hidden_size * g.moe_intermediate_size * 2
            nvfp4_bytes = g.num_experts * 3 * g.hidden_size * g.moe_intermediate_size * 9 // 16
            weights_bytes = max(1, weights_bytes - (bf16_bytes - nvfp4_bytes) // context.world_size)
        return weights_bytes

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        if (
            _geometry_for_context(context) is QWEN4_35B_GEOMETRY
            and context.world_size == 1
            and context.gpus
            and min(gpu.total_bytes for gpu in context.gpus) <= (36 << 30)
        ):
            headroom_bytes = min(headroom_bytes, 384 << 20)
        return super().adjust_headroom_bytes(headroom_bytes, context)

    def to_dict(self, context: ParameterContext | None = None) -> dict:
        result = super().to_dict(context)
        checkpoint = None if context is None else context.checkpoint
        if isinstance(checkpoint, Qwen38Checkpoint) and checkpoint.rope_parameters is not None:
            result["rope_parameters"] = dict(checkpoint.rope_parameters)
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False, core_storage=None,
            ranks=None):
    """Prepare the plan's catalog and speculation settings on process-local GPUs 0 through N-1.

    With `ranks`, rank zero's multi-host rendezvous, each rank uses its own host's GPU 0.
    Preparation backs a bounded KV working set; Helios sizes the serving cache.
    """
    from .bootstrap import PreparationConfig, prepare_model, prepare_rank

    geometry = (
        QWEN4_35B_GEOMETRY
        if plan.checkpoint.architecture == QWEN4_35B_GEOMETRY.architecture
        else QWEN38_GEOMETRY
    )
    speculation = plan.speculation
    draft_snapshot = None
    if speculation is not None and speculation.method == "dflash2":
        local_draft = os.environ.get("FLARE_DFLASH_SNAPSHOT", "").strip()
        if local_draft:
            draft_snapshot = Path(local_draft)
        else:
            from huggingface_hub import snapshot_download
            spec = draft_spec(geometry)
            draft_repo, draft_rev = spec.repository, spec.revision
            draft_snapshot = Path(snapshot_download(
                draft_repo, revision=draft_rev, cache_dir=plan.hub_cache,
                allow_patterns=("config.json", "model.safetensors"),
            ))
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        resolved_offload = TieredMoeAttachment.resolve_parameters(
            plan.parameters.tiered_moe_offload, model_tag=geometry.name, hub_cache=plan.hub_cache,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        draft_snapshot=draft_snapshot,
        geometry=geometry,
    )
    if plan.world_size == 1:
        storage = {} if core_storage is None else {"core_storage": core_storage}
        return prepare_model(snapshot, config, progress=progress, compile_decoder=compile_forwards,
                             **storage)
    from ignition.preparation.rank_group import prepare_group

    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def inspect_replacement(metadata, replacement):
    """Serve the context and true device weight footprint of a replacement Qwen checkpoint."""
    from .checkpoint import (
        CheckpointError,
        is_compressed_tensors_quantization,
        qwen38_quantized_layers,
        serving_context,
    )

    raw = json.loads((metadata / "config.json").read_text())
    text = raw.get("text_config")
    if not isinstance(text, dict) or "rope_parameters" not in text:
        return None  # Preparation validates the whole configuration.
    geometry = geometry_for_config(raw) if "architectures" in raw or "model_type" in raw else QWEN38_GEOMETRY
    try:
        context = serving_context(text, geometry=geometry)
    except CheckpointError as error:
        raise UsageError(str(error)) from error
    original = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    values = dict(original)
    if context != geometry.max_position_embeddings:
        values["context"] = context
    # Host-RAM FP8 PLE tables inflate total checkpoint file size without consuming GPU VRAM,
    # and non-CSF NVFP4 checkpoints need no scale expansion buffer.
    has_qcfg = isinstance(raw.get("quantization_config"), dict)
    qcfg = raw.get("quantization_config") or {}
    is_compressed = is_compressed_tensors_quantization(raw)
    if is_compressed:
        try:
            qlayers = qwen38_quantized_layers(raw, geometry)
        except ValueError as error:
            raise UsageError(str(error)) from error
    else:
        qlayers = qcfg.get("quantized_layers") or {}
    is_hexint = any(
        isinstance(entry, dict) and entry.get("quant_algo") in ("HEXINT6", "HEXINT8")
        for entry in qlayers.values()
    )
    ple_fp8 = qlayers.get(f"{PLE_PREFIX}.ngram_embedding", {}).get("quant_algo") == "FP8"
    layer_experts = tuple(
        qlayers.get(f"model.language_model.layers.{layer}.mlp.experts") or {}
        for layer in range(geometry.num_hidden_layers)
    )
    all_nvfp4 = all(entry.get("quant_algo") in ("NVFP4", "W4A16_NVFP4") for entry in layer_experts)
    is_csf = all(
        entry.get("quant_algo") in ("NVFP4", "W4A16_NVFP4")
        and entry.get("weight_scale_encoding") in ("csf", "csf_32x2_v1")
        for entry in layer_experts
    )
    all_plain_nvfp4 = all_nvfp4 and all(
        entry.get("weight_scale_encoding") not in ("csf", "csf_32x2_v1")
        for entry in layer_experts
    )
    bf16_mtp_experts = (
        (geometry is QWEN4_35B_GEOMETRY or is_compressed)
        and bool(qlayers)
        and "mtp.layers.0.mlp.experts" not in qlayers
    )
    if has_qcfg or geometry is QWEN4_35B_GEOMETRY:
        if ple_fp8 or not is_csf:
            ple_bytes = geometry.ple_fp8_bytes if ple_fp8 else geometry.ple_table_bytes
            values["device_bytes"] = max(1, replacement.stored_bytes - ple_bytes)
        if not is_csf:
            values["expansion_bytes"] = 0
        if is_csf:
            values["scale_compressed_device_bytes"] = MappingProxyType({
                "csf": max(1, values["device_bytes"] - values["expansion_bytes"]),
            })
        elif all_plain_nvfp4:
            csf_saving = (
                geometry.routed_expert_scale_bytes
                * _CSF_ESTIMATED_SCALE_SAVING_NUM
                // _CSF_ESTIMATED_SCALE_SAVING_DEN
            )
            values["scale_compressed_device_bytes"] = MappingProxyType({
                "csf": max(1, values["device_bytes"] - csf_saving),
            })
        else:
            values["scale_compressed_device_bytes"] = MappingProxyType({})
    if values == original and not bf16_mtp_experts and not is_hexint:
        return None
    return Qwen38Checkpoint(
        **values,
        rope_parameters=MappingProxyType(dict(text["rope_parameters"])),
        bf16_mtp_experts=bf16_mtp_experts,
        is_hexint=is_hexint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="qwen38",
    served_model_name="Qwen3.8-Flash-Next",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    # Thinking defaults; bounds span thinking/instruct presets: https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20,
        ranges={"temperature": SamplingRange(.7, 1.), "top_p": SamplingRange(.8, .95),
                "presence_penalty": SamplingRange(0., 2.)},
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3.8-flash", repository=MODEL_ID, revision=REVISION, architecture=ARCHITECTURE,
            stored_bytes=102_329_644_144,
            # Decoder, vision, and draft tensors; PLE rows are delivered through compact inputs.
            device_bytes=73_529_505_900,
            # The MTP module's tensors.
            draft_bytes=1_596_720_640,
            # Routed-expert block scales expand at load from 4,156,604,564 CSF bytes to
            # 48 layers x 512 experts x 307,200 bytes.
            expansion_bytes=3_393_142_636,
            # Keeping CSF scales compressed avoids the load-time scale expansion.
            scale_compressed_device_bytes={"csf": 73_529_505_900 - 3_393_142_636},
        ),
    ),
    context=262144,
    page_tokens=64,
    parameters=Qwen38Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            method="mtp",
            supported_methods=("mtp", "dflash2"),
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    ),
    verification_rows=0,
    ranks=MappingProxyType({
        1: _costs(122_014_720, 69_632, _GRAPH_BYTES[1], speculating=True),
        2: _costs(61_246_464, 36_864, _GRAPH_BYTES[2], speculating=True),
        4: _costs(31_091_712, 36_864, _GRAPH_BYTES[4], speculating=True),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(116_505_344, 69_632, _GRAPH_BYTES[1], speculating=False),
        2: _costs(58_383_104, 36_864, _GRAPH_BYTES[2], speculating=False),
        4: _costs(29_518_592, 36_864, _GRAPH_BYTES[4], speculating=False),
    }),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(MappingProxyType({
            1: _costs(142_821_120, 69_632, _GRAPH_BYTES[1] + (1 << 30), speculating=False),
            2: _costs(71_632_640, 36_864, _GRAPH_BYTES[2] + (1 << 30), speculating=False),
            4: _costs(36_235_008, 36_864, _GRAPH_BYTES[4] + (1 << 30), speculating=False),
        }), draft_bytes=draft_spec(QWEN38_GEOMETRY).weight_bytes, label="DFlash2", mixed_prefill=False),
    }),
    max_images=4,
    image_bytes=32 << 20,
    b12x_environment=_B12X_ENVIRONMENT,
)

QWEN4_35B_RECIPE = Recipe(
    name="qwen4_35b",
    served_model_name="Qwen4-35B-A3B",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20,
        ranges={"temperature": SamplingRange(.7, 1.), "top_p": SamplingRange(.8, .95),
                "presence_penalty": SamplingRange(0., 2.)},
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen4-35b-a3b",
            repository="/data/models/Qwen4-35B-A3B-NVFP4",
            revision="local",
            architecture=QWEN4_35B_GEOMETRY.architecture,
            stored_bytes=34_996_217_972,
            device_bytes=23_475_959_640,
            draft_bytes=559_624_704,
            expansion_bytes=904_761_704,
            scale_compressed_device_bytes={"csf": 23_475_959_640 - 904_761_704},
        ),
    ),
    context=QWEN4_35B_GEOMETRY.max_position_embeddings,
    page_tokens=64,
    parameters=Qwen38Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            method="mtp",
            supported_methods=("mtp", "dflash2"),
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
        tiered_moe_offload=TieredMoeOffloadParameters(
            offloaded_expert_bytes=18_119_393_280,
        ),
    ),
    verification_rows=0,
    ranks=MappingProxyType({
        1: _costs(69_005_312, 69_632, _GRAPH_BYTES_QWEN4_35B[1], speculating=True, target_layers=10),
        2: _costs(34_697_216, 36_864, _GRAPH_BYTES_QWEN4_35B[2], speculating=True, target_layers=10),
        4: _costs(17_739_776, 36_864, _GRAPH_BYTES_QWEN4_35B[4], speculating=True, target_layers=10),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(65_255_680, 69_632, _GRAPH_BYTES_QWEN4_35B[1], speculating=False, target_layers=10),
        2: _costs(32_733_440, 36_864, _GRAPH_BYTES_QWEN4_35B[2], speculating=False, target_layers=10),
        4: _costs(16_636_160, 36_864, _GRAPH_BYTES_QWEN4_35B[4], speculating=False, target_layers=10),
    }),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(MappingProxyType({
            1: _costs(74_087_168, 69_632, _GRAPH_BYTES_QWEN4_35B[1] + (1 << 30), speculating=False, target_layers=10),
            2: _costs(37_223_168, 36_864, _GRAPH_BYTES_QWEN4_35B[2] + (1 << 30), speculating=False, target_layers=10),
            4: _costs(20_265_728, 36_864, _GRAPH_BYTES_QWEN4_35B[4] + (1 << 30), speculating=False, target_layers=10),
        }), draft_bytes=draft_spec(QWEN4_35B_GEOMETRY).weight_bytes, label="DFlash2", mixed_prefill=False),
    }),
    max_images=4,
    image_bytes=32 << 20,
    b12x_environment=_B12X_ENVIRONMENT,
)
