# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Flash checkpoint, parameters, and tensor-parallel memory geometry."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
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

from hyperflare_recipes.components.runtime_overlay import DEFAULT_POOL_VECTORS, overlay_state_bytes
from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .config import DFLY2_REPOSITORY, DFLY2_REVISION, replicated_attention_bytes


def parse_max_overlays(value) -> int:
    """Parse and validate runtime overlay slot count (0 disables; 1..16 enables)."""
    if value is None:
        return 0
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ("off", "none"):
            return 0
        try:
            value = int(text)
        except ValueError as error:
            raise ValueError("max_overlays must be an integer in [0, 16]") from error
    if type(value) is not int or not 0 <= value <= 16:
        raise ValueError("max_overlays must be an integer in [0, 16]")
    return value


def parse_overlay_pool_vectors(value) -> int:
    """Parse and validate shared 5120-d FP32 direction vector pool capacity (1..4096)."""
    if value is None:
        return DEFAULT_POOL_VECTORS
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return DEFAULT_POOL_VECTORS
        try:
            value = int(text)
        except ValueError as error:
            raise ValueError("overlay_pool_vectors must be an integer in [1, 4096]") from error
    if type(value) is not int or not 1 <= value <= 4096:
        raise ValueError("overlay_pool_vectors must be an integer in [1, 4096]")
    return value


def _resolve_dfly2_checkpoint(snapshot, plan):
    local = Path(snapshot) / "dfly2"
    if (local / "config.json").is_file():
        return str(local)
    from huggingface_hub import snapshot_download

    return str(snapshot_download(
        DFLY2_REPOSITORY,
        revision=DFLY2_REVISION,
        cache_dir=plan.hub_cache,
        allow_patterns=("config.json", "model.safetensors*", "*.index.json"),
    ))


_LOOP_EXTRA_PASS_STATE_BYTES = 12 * 128 * 528  # 811,008 B/slot per extra pass (0 global KV pages)
_LOOP_EXTRA_DEPTH_GRAPH_BYTES = 512 << 20
_LOOP_CD_MAX_OMEGA = 2.0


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


def _sidecar_weight_bytes_pure(world_size: int) -> int:
    ws = max(1, int(world_size))
    local_groups = ((8 + ws - 1) // ws)
    local_inter = (72 // ws) * 32 if 72 % ws == 0 else ((2304 + ws - 1) // ws)
    entry_elems = 2 * 4 * 5120 + 2 * 5120 * 128 + 128 * 5120
    entry_bytes = 2 * entry_elems * 4
    qkv_a_elems = 5120 * 32 + 32 * 1792
    wq_b_elems = 1280 * 16 + 16 * (local_groups * 4096)
    wo_a_elems = local_groups * (4096 * 16 + 16 * 1024)
    wo_b_elems = (local_groups * 1024) * 16 + 16 * 5120
    w13_elems = 5120 * 32 + 32 * (2 * local_inter)
    w2_elems = local_inter * 16 + 16 * 5120
    layer_bytes = (qkv_a_elems + wq_b_elems + wo_a_elems + wo_b_elems + w13_elems + w2_elems) * 2
    return entry_bytes + 14 * layer_bytes


@dataclass(frozen=True)
class LoopParameters(ParameterGroup):
    """Multi-depth recurrent-depth loop adapter sharing base DeepSeek-V4.1 weights."""

    default_group: ClassVar[str | None] = "advanced options"

    sidecar: str | None = param(
        None,
        flag="--loop-sidecar",
        metavar="PATH",
        value_type=str,
        manifest_key="loop_sidecar",
        dict_key="loop_sidecar",
        scope=ParameterScope.TARGET_WEIGHT,
        help="path to a Looped-DeepSeek-V4.1-Flash sidecar checkpoint directory enabling "
             "shared-weight stock (T=1) and looped (T>1) serving variants",
    )
    depths: str = param(
        "1,3",
        flag="--loop-depths",
        metavar="LIST",
        value_type=str,
        manifest_key="loop_depths",
        dict_key="loop_depths",
        scope=ParameterScope.DEPLOYMENT,
        default_label="1,3",
        help="comma-separated pass depths to prepare with --loop-sidecar (must include 1 and a depth >= 2)",
    )
    loop_cd: bool = param(
        True,
        negated_flag="--no-loop-cd",
        manifest_key="loop_cd",
        dict_key="loop_cd",
        scope=ParameterScope.DEPLOYMENT,
        default_label="enabled",
        help="disable LoopCD-Hidden per-request core parameter and contrast on looped variants",
    )
    loop_cd_omega: float = param(
        0.3,
        flag="--loop-cd-omega",
        metavar="FLOAT",
        value_type=float,
        manifest_key="loop_cd_omega",
        dict_key="loop_cd_omega",
        scope=ParameterScope.DEPLOYMENT,
        default_label="0.3",
        help="default LoopCD-Hidden strength omega in [0.0, 2.0] for -Looped / -CD variants",
    )
    loop_cd_ref: str = param(
        "prev",
        flag="--loop-cd-ref",
        choices=("prev", "p0", "first"),
        manifest_key="loop_cd_ref",
        dict_key="loop_cd_ref",
        scope=ParameterScope.DEPLOYMENT,
        default_label="prev",
        help="LoopCD-Hidden reference pass ('prev' for pass T-2, or 'p0'/'first' for pass 0)",
    )
    expose_all_loop_variants: bool = param(
        False,
        flag="--expose-all-loop-variants",
        manifest_key="expose_all_loop_variants",
        dict_key="expose_all_loop_variants",
        scope=ParameterScope.DEPLOYMENT,
        default_label="compact (base + -Looped)",
        help="expose per-depth -Looped-T{d} and -Looped-T{d}-CD model variants alongside -Looped",
    )

    def parsed_depths(self) -> tuple[int, ...]:
        if self.sidecar is None:
            return (1,)
        return _parse_loop_depths_pure(self.depths)

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.sidecar is None:
            if (
                self.depths != "1,3"
                or not self.loop_cd
                or float(self.loop_cd_omega) != 0.3
                or self.loop_cd_ref != "prev"
                or self.expose_all_loop_variants
            ):
                raise UsageError(
                    "--loop-depths, --no-loop-cd, --loop-cd-omega, --loop-cd-ref, and "
                    "--expose-all-loop-variants require --loop-sidecar"
                )
            return
        if any(gpu.capability == (10, 3) for gpu in context.gpus):
            raise UsageError("--loop-sidecar is not supported on reference SM103 preparation")
        depths = self.parsed_depths()
        if 1 not in depths or max(depths) < 2:
            raise UsageError("--loop-depths must include 1 (stock non-looped) and at least one depth >= 2")
        if not 0.0 <= float(self.loop_cd_omega) <= _LOOP_CD_MAX_OMEGA:
            raise UsageError(f"--loop-cd-omega must lie in [0.0, {_LOOP_CD_MAX_OMEGA}]; got {self.loop_cd_omega}")
        if self.loop_cd_ref not in ("prev", "p0", "first"):
            raise UsageError(f"--loop-cd-ref must be 'prev', 'p0', or 'first'; got {self.loop_cd_ref!r}")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        if self.sidecar is None:
            return weights_bytes
        world = context.world_size if context.world_size is not None else 4
        return weights_bytes + _sidecar_weight_bytes_pure(world)

    def adjust_rank_costs(self, costs, context: ParameterContext):
        if self.sidecar is None:
            return costs
        depths = self.parsed_depths()
        extra_passes = max(depths) - 1
        extra_depths = len(depths) - 1
        return replace(
            costs,
            state_row_bytes=costs.state_row_bytes + extra_passes * _LOOP_EXTRA_PASS_STATE_BYTES,
            graph_bytes=costs.graph_bytes + extra_depths * _LOOP_EXTRA_DEPTH_GRAPH_BYTES,
        )

    def manifest_parameters(self, context: ParameterContext):
        if self.sidecar is None:
            return []
        depths = self.parsed_depths()
        return [
            ("loop_sidecar", ParameterScope.TARGET_WEIGHT, self.sidecar),
            ("loop_depths", ParameterScope.DEPLOYMENT, ",".join(str(d) for d in depths)),
            ("loop_cd", ParameterScope.DEPLOYMENT, bool(self.loop_cd)),
            ("loop_cd_omega", ParameterScope.DEPLOYMENT, float(self.loop_cd_omega)),
            ("loop_cd_ref", ParameterScope.DEPLOYMENT, self.loop_cd_ref),
            ("expose_all_loop_variants", ParameterScope.DEPLOYMENT, bool(self.expose_all_loop_variants)),
        ]

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if self.sidecar is None:
            return []
        depths = self.parsed_depths()
        args = ["--loop-sidecar", self.sidecar]
        if depths != (1, 3):
            args.extend(["--loop-depths", ",".join(str(d) for d in depths)])
        if not self.loop_cd:
            args.append("--no-loop-cd")
        elif float(self.loop_cd_omega) != 0.3:
            args.extend(["--loop-cd-omega", str(float(self.loop_cd_omega))])
        if self.loop_cd_ref != "prev":
            args.extend(["--loop-cd-ref", self.loop_cd_ref])
        if self.expose_all_loop_variants:
            args.append("--expose-all-loop-variants")
        return args

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        if self.sidecar is None:
            return {}
        return {
            "loop_sidecar": self.sidecar,
            "loop_depths": list(self.parsed_depths()),
            "loop_cd": bool(self.loop_cd),
            "loop_cd_omega": float(self.loop_cd_omega),
            "loop_cd_ref": self.loop_cd_ref,
            "expose_all_loop_variants": bool(self.expose_all_loop_variants),
        }

    def status_parts(self, context: ParameterContext) -> list[str]:
        if self.sidecar is None:
            return []
        depths = ",".join(str(d) for d in self.parsed_depths())
        suffix = f" + LoopCD(omega={float(self.loop_cd_omega):g})" if self.loop_cd else ""
        return [f"looped T={depths}{suffix}"]


@dataclass(frozen=True)
class DeepSeek41Parameters(RecipeParameters):
    """Preparation parameters for DeepSeek V4.1 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(encoding="csf")
    tiered_moe_offload: TieredMoeOffloadParameters = TieredMoeOffloadParameters(
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("mxfp8",),
        markov_head_choices=("nvfp4", "fp8"),
    )
    loop: LoopParameters = LoopParameters()
    mla_compute_mode: str = param(
        "bf16",
        flag="--mla-compute-mode",
        group="advanced options",
        choices=("auto", "bf16", "fp8"),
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
    max_overlays: int = param(
        0,
        flag="--max-overlays",
        group="advanced options",
        value_type=int,
        scope=ParameterScope.DEPLOYMENT,
        default_label="0 (disabled)",
        help="reserve zero-copy runtime overlay slots for serve-time loading via --overlay (0..16)",
        status_label=lambda v: f"{v} runtime overlay slots" if v else None,
    )
    overlay_pool_vectors: int = param(
        DEFAULT_POOL_VECTORS,
        flag="--overlay-pool-vectors",
        group="advanced options",
        value_type=int,
        scope=ParameterScope.DEPLOYMENT,
        default_label=str(DEFAULT_POOL_VECTORS),
        help="shared 5120-d FP32 direction vector pool capacity for runtime overlays (1..4096)",
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    vocabulary_parallel_world_sizes: tuple[int, ...] = (4, 6, 8)
    row_shard_prefill_world_sizes: tuple[int, ...] = (4, 8)

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        parse_max_overlays(self.max_overlays)
        parse_overlay_pool_vectors(self.overlay_pool_vectors)
        if self.vocabulary_parallel_sampling and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("vocabulary-parallel sampling requires positive learned draft depth")
        if self.vocabulary_parallel_sampling and self.draft_quantization.markov_head_quantization == "nvfp4":
            raise ValueError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if not self.tiered_moe_offload.enabled:
            sizes = tuple(size for size in sizes if size != 2)
        if self.vocabulary_parallel_sampling:
            sizes = tuple(size for size in sizes if size in self.vocabulary_parallel_world_sizes)
        if self.row_shard_prefill:
            sizes = tuple(size for size in sizes if size in self.row_shard_prefill_world_sizes)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.speculation is not None and self.speculation.method == "dfly2":
            if self.loop.sidecar is not None:
                raise UsageError(
                    "--loop-sidecar currently requires DSpark or plain serving (not --speculative-method dfly2)"
                )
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
            if context.recipe is not None:
                sampling = context.recipe.sampling_defaults
                if (
                    sampling.top_p != 1 or sampling.top_k > 0 or sampling.min_p != 0
                    or {"top_p", "top_k", "min_p"} & sampling.ranges.keys()
                ):
                    raise UsageError(
                        "--vocabulary-parallel-sampling requires a sampling policy without"
                        " top-k, top-p, or min-p filtering"
                    )
            if context.world_size is not None and context.world_size not in self.vocabulary_parallel_world_sizes:
                allowed = " or ".join(map(str, self.vocabulary_parallel_world_sizes))
                raise UsageError(
                    f"--vocabulary-parallel-sampling has no TP{context.world_size} gather; select {allowed} GPUs"
                )
        if self.row_shard_attention and not self.row_shard_prefill:
            raise UsageError("--row-shard-attention requires --row-shard-prefill")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill:
            raise UsageError("--tiered-moe-offload cannot accompany --row-shard-prefill")
        if self.row_shard_prefill:
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                if context.world_size not in self.row_shard_prefill_world_sizes:
                    supported = ", ".join(map(str, self.row_shard_prefill_world_sizes))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        if (
            self.tiered_moe_offload.enabled
            and context.recipe is not None
            and context.checkpoint is not None
            and context.world_size is not None
        ):
            # Offloaded backbone routed experts bypass CSF scale compression; start from
            # native device bytes to avoid double-subtracting CSF backbone scale savings.
            base = context.recipe.base_weights_bytes(
                context.checkpoint, context.world_size, self.speculation,
            )
            weights_bytes = self.tiered_moe_offload.adjust_weights_bytes(base, context)
            weights_bytes = self.loop.adjust_weights_bytes(weights_bytes, context)
        else:
            weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.row_shard_attention and context.world_size is not None:
            replicated = replicated_attention_bytes(
                context.world_size,
                prompt_logprobs=bool(self.prompt_logprobs and self.prompt_logprobs.enabled),
                mtp_only=bool(self.speculation and self.speculation.mtp_only),
            )
            if type(replicated) is not int or replicated < 0:
                raise ValueError("replicated_attention_bytes must return a non-negative integer")
            return weights_bytes + replicated + overlay_state_bytes(
                self.max_overlays, 40, 5120, pool_vectors=self.overlay_pool_vectors
            )
        return weights_bytes + overlay_state_bytes(
            self.max_overlays, 40, 5120, pool_vectors=self.overlay_pool_vectors
        )

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        return entries

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        if self.speculation is not None and isinstance(result.get("speculation"), dict):
            result["speculation"] = {
                **result["speculation"],
                "vocabulary_parallel_sampling": self.vocabulary_parallel_sampling,
            }
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    if any(gpu.capability == (8, 9) for gpu in plan.gpus):
        # Prevent RTX 4090 D 4-stream copy-engine parking deadlocks before worker processes
        # initialize CUDA. Recipe.b12x_environment accepts only B12X_* variables.
        os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")

    draft_checkpoint = (
        _resolve_dfly2_checkpoint(snapshot, plan)
        if plan.speculation is not None and plan.speculation.method == "dfly2"
        else None
    )
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        resolved_offload = TieredMoeAttachment.resolve_parameters(
            plan.parameters.tiered_moe_offload, model_tag="deepseek41", hub_cache=plan.hub_cache,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    params = prep_kwargs["parameters"]
    plan_max_overlays = getattr(plan, "max_overlays", None)
    if plan_max_overlays is not None and not (type(plan_max_overlays) is int and plan_max_overlays == 0):
        resolved_max_overlays = parse_max_overlays(plan_max_overlays)
    elif params.max_overlays > 0:
        resolved_max_overlays = params.max_overlays
    else:
        resolved_max_overlays = parse_max_overlays(os.environ.get("FLARE_MAX_OVERLAYS"))
    plan_pool_vectors = getattr(plan, "overlay_pool_vectors", None)
    if (
        plan_pool_vectors is not None
        and not (type(plan_pool_vectors) is int and plan_pool_vectors == DEFAULT_POOL_VECTORS)
    ):
        resolved_pool_vectors = parse_overlay_pool_vectors(plan_pool_vectors)
    elif params.overlay_pool_vectors != DEFAULT_POOL_VECTORS:
        resolved_pool_vectors = params.overlay_pool_vectors
    else:
        resolved_pool_vectors = parse_overlay_pool_vectors(os.environ.get("FLARE_OVERLAY_POOL_VECTORS"))
    if (resolved_max_overlays != params.max_overlays
            or resolved_pool_vectors != params.overlay_pool_vectors):
        prep_kwargs["parameters"] = replace(
            params,
            max_overlays=resolved_max_overlays,
            overlay_pool_vectors=resolved_pool_vectors,
        )
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        draft_checkpoint=draft_checkpoint,
        sm103=getattr(plan, "sm103", None),
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="deepseek41",
    served_model_name="DeepSeek-V4.1-Flash",
    prepare=prepare,
    usage=usage,
    speculative_methods=MappingProxyType({
        "dspark": SpeculativeMethod(MappingProxyType({
            **{world: RankCosts(3_043_840, 113_920, 8 << 30) for world in (2, 3, 4, 6)},
            # TP8 targets 48 GB cards (44.988 GiB usable); Lean TP8 keeps graph/runtime overhead <= 4.0 GiB.
            8: RankCosts(3_043_840, 113_920, 4 << 30),
        }), draft_bytes=7_932_874_632),
        "dfly2": SpeculativeMethod(MappingProxyType({
            **{world: RankCosts(2_847_232, 113_920, 8 << 30) for world in (2, 3, 4, 6)},
            8: RankCosts(2_847_232, 113_920, 4 << 30),
        }), draft_bytes=8_847_248_264, label="DFly2", mixed_prefill=False),
    }),
    # Recommended sampling, including top-p 1.0: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference.
    # Repetition-penalty bounds enable measured use over prompt + output, matching vLLM/HF semantics.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=1., top_k=-1,
        ranges={"repetition_penalty": SamplingRange(1., 1.1)},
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
            # Estimate half of backbone scale bytes saved; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 298_063_988_040},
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
    ranks=MappingProxyType({
        **{world: RankCosts(3_043_840, 113_920, 8 << 30) for world in (2, 3, 4, 6)},
        # TP8 targets 48 GB cards (44.988 GiB usable); Lean TP8 keeps graph/runtime overhead <= 4.0 GiB.
        8: RankCosts(3_043_840, 113_920, 4 << 30),
    }),
    plain_ranks=MappingProxyType({
        **{world: RankCosts(2_841_088, 113_920, 8 << 30) for world in (2, 3, 4, 6)},
        8: RankCosts(2_841_088, 113_920, 7 << 29),
    }),
)
