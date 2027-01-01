# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hub-and-spoke disaggregated compute (AFD) policy and adapters for DeepSeek-V4.1.

Separates physical cluster world size, coordinator dense tensor-parallel degree,
and compute-peer expert tensor-parallel degree, validates resolved topologies
against the capability matrix (mandatory Vision on serving deployments,
Hadamard alignment, prepared W4A16 BF16 EP plans, and architecture boundaries),
provides a substitutable coordinator-side MoE adapter matching
``PreparedRoutedExperts``, defines the five compute-peer CED graph specifications
(including ``encoder_prefill``, ``terminal_prefill``, and ``scored_prefill``),
wires Ignition ``race_compositions`` for prefill and decode/verify overlap
races, and describes co-packaged dual deployments using bare deployment IDs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import torch

from .tp3_policy import DeepSeek41TP3Policy

# DeepSeek-V4.1 geometry and cluster bounds.
DEEPSEEK41_MODEL_FAMILY = "deepseek41"
DEEPSEEK41_MOE_INTERMEDIATE = 2304
DEEPSEEK41_HADAMARD_BLOCK = 128
DEEPSEEK41_NUM_LAYERS = 40
DEEPSEEK41_DECODER_START = 20
DEEPSEEK41_SLIDING_WINDOW = 128
MAX_CLUSTER_WORLD = 16

# Core v2 protobuf enum names and numeric values matching runtime_core.proto.
CLUSTER_TOPOLOGY_UNSPECIFIED = 0
CLUSTER_TOPOLOGY_TENSOR_PARALLEL = 1
CLUSTER_TOPOLOGY_HUB_SPOKE = 2
RANK_ROLE_UNSPECIFIED = "RANK_ROLE_UNSPECIFIED"
RANK_ROLE_COORDINATOR = "RANK_ROLE_COORDINATOR"
RANK_ROLE_COMPUTE_PEER = "RANK_ROLE_COMPUTE_PEER"

# Bare deployment identifiers (matching helios/src/core/export.rs safe_id rules).
DEFAULT_AFD_DEPLOYMENT_ID = "afd-sm120-2xsm121"
DEFAULT_TP2_DEPLOYMENT_ID = "sm121-tp2"

ALLOWED_PREFILL_OVERLAP_ARMS: tuple[str, ...] = ("sequential", "two_stream_overlap")
REQUIRED_DECODE_VERIFY_OVERLAP_ARMS: tuple[str, ...] = (
    "serial",
    "shared_expert_overlap",
    "shared_expert_l2_prefetch",
)
ALLOWED_DECODE_VERIFY_OVERLAP_ARMS: tuple[str, ...] = (
    *REQUIRED_DECODE_VERIFY_OVERLAP_ARMS,
    "shared_overlaps_afd_roundtrip",
)
SPLIT_PHASE_DECODE_VERIFY_ARMS: tuple[str, ...] = (
    "serial",
    "shared_overlaps_afd_roundtrip",
)
ALLOWED_CACHE_POLICIES: tuple[str, ...] = ("off", "default", "audit")
REQUIRED_CED_PREFILL_FAMILIES: tuple[str, ...] = (
    "encoder_prefill",
    "terminal_prefill",
    "scored_prefill",
)
REQUIRED_CED_GRAPH_FAMILIES: tuple[str, ...] = (
    "decode",
    "verify",
    *REQUIRED_CED_PREFILL_FAMILIES,
)
SUPPORTED_EP_BIT_WIDTHS: tuple[int | float, ...] = (2, 2.5, 3, 3.5, 4)

# Explicit capability matrix keyed by (topology_kind, quant_format).
# Expert parallelism qualification is never assumed from quant_format alone;
# callers must pass a prepared W4A16 + BF16 weight plan to ``supports_expert_parallel``.
CAPABILITY_MATRIX: dict[tuple[str, str], dict[str, Any]] = {
    ("hub_spoke", "exl3"): {
        "requires_hadamard_alignment": True,
        "allowed_arches": ((12, 0), (12, 1)),
        "allowed_speculative": (None, "dspark", "dfly2"),
    },
    ("hub_spoke", "trellismx"): {
        "requires_hadamard_alignment": True,
        "allowed_arches": ((12, 0), (12, 1)),
        "allowed_speculative": (None, "dspark", "dfly2"),
    },
    ("hub_spoke", "mxfp4"): {
        "requires_hadamard_alignment": False,
        "allowed_arches": ((12, 0), (12, 1)),
        "allowed_speculative": (None, "dspark", "dfly2"),
    },
    ("tensor_parallel", "exl3"): {
        "requires_hadamard_alignment": True,
        "allowed_arches": ((12, 0), (12, 1)),
        "allowed_speculative": (None, "dspark", "dfly2"),
    },
    ("tensor_parallel", "trellismx"): {
        "requires_hadamard_alignment": True,
        "allowed_arches": ((12, 0), (12, 1)),
        "allowed_speculative": (None, "dspark", "dfly2"),
    },
    ("tensor_parallel", "mxfp4"): {
        "requires_hadamard_alignment": False,
        "allowed_arches": ((12, 0), (12, 1), (8, 9), (10, 3)),
        "allowed_speculative": (None, "dspark", "dfly2"),
    },
}


def validate_deployment_id(value: str, what: str = "deployment id") -> str:
    """Validate a bare deployment identifier against the native exporter ``safe_id`` rule."""
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 128
        or value.startswith(".")
        or not all(ch.isascii() and (ch.isalnum() or ch in "._-") for ch in value)
    ):
        raise ValueError(
            f"{what} {value!r} is not a safe bare path component "
            "(ASCII [A-Za-z0-9._-], len 1..128, no leading '.', no '/')"
        )
    return value


def is_w4a16_ep_plan_qualified(
    weight_plan: Any,
    *,
    quant_format: str | None = None,
    full_rotation: bool = False,
    bit_width: int | float | None = None,
) -> bool:
    """Return whether a prepared MoE weight plan qualifies for b12x W4A16 BF16 EP.

    Matches ``b12x/moe/ep_moe/_impl.py``: requires ``"w4a16"`` in ``quant_modes``
    and ``io_dtype == "bfloat16"``, rejects A8/W4A8 plans, incompatible rotations,
    TrellisMX, and unsupported bit widths.
    """
    if weight_plan is None:
        return False
    if full_rotation:
        return False
    if quant_format is not None and quant_format.lower() == "trellismx":
        return False
    impl = getattr(weight_plan, "_impl", weight_plan)
    if bool(getattr(impl, "full_rotation", False)):
        return False
    quant_modes = getattr(impl, "quant_modes", ())
    if isinstance(quant_modes, str) or "w4a16" not in quant_modes:
        return False
    activation_mode = getattr(impl, "activation_mode", None)
    if activation_mode is not None and str(activation_mode).lower() not in ("a16", "w4a16", "bf16", "bfloat16"):
        return False
    io_dtype = getattr(impl, "io_dtype", None)
    if io_dtype != "bfloat16":
        return False
    resolved_bits = bit_width
    if resolved_bits is None:
        resolved_bits = getattr(impl, "bit_width", None)
    if resolved_bits is None:
        resolved_bits = getattr(impl, "weight_bits", None)
    if resolved_bits is not None:
        if isinstance(resolved_bits, bool) or resolved_bits not in SUPPORTED_EP_BIT_WIDTHS:
            return False
    return True


def supports_expert_parallel(
    quant_format: str,
    *,
    full_rotation: bool = False,
    weight_plan: Any = None,
    bit_width: int | float | None = None,
) -> bool:
    """Return whether the prepared plan qualifies for expert-parallel execution.

    Format and rotation alone never establish eligibility: callers must provide
    a prepared W4A16 weight plan with BF16 activations (MXFP4's default loader
    produces A8 plans and returns ``False``).
    """
    quant = quant_format.lower()
    if quant not in ("exl3", "trellismx", "mxfp4"):
        return False
    return is_w4a16_ep_plan_qualified(
        weight_plan,
        quant_format=quant,
        full_rotation=full_rotation,
        bit_width=bit_width,
    )


def _resolve_rank_architectures(
    *,
    topology_kind: str,
    world_size: int,
    device_arch: tuple[int, int] | None,
    coordinator_arch: tuple[int, int] | None,
    peer_arch: tuple[int, int] | None,
    rank_architectures: Sequence[tuple[int, int]] | None,
) -> tuple[tuple[int, int], ...]:
    if rank_architectures is not None:
        arches = tuple(tuple(a) for a in rank_architectures)
        if len(arches) != world_size:
            raise ValueError(
                f"rank_architectures length ({len(arches)}) must equal world_size ({world_size})"
            )
    elif topology_kind == "hub_spoke":
        coord = coordinator_arch if coordinator_arch is not None else (device_arch or (12, 0))
        peer = peer_arch if peer_arch is not None else (device_arch or (12, 1))
        arches = (tuple(coord), *(tuple(peer),) * (world_size - 1))
    else:
        arch = device_arch if device_arch is not None else (12, 1)
        arches = (tuple(arch),) * world_size
    for idx, arch in enumerate(arches):
        if (
            len(arch) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in arch)
            or arch[0] <= 0
            or arch[1] < 0
        ):
            raise ValueError(f"rank {idx} has invalid compute capability {arch!r}")
    return arches


def validate_afd_capability(
    *,
    topology_kind: str,
    quant_format: str,
    speculative_method: str | None = "dspark",
    draft_tokens: int | None = None,
    vision_enabled: bool = True,
    image_concurrency: int | None = None,
    world_size: int = 3,
    expert_tp: int | None = None,
    device_arch: tuple[int, int] = (12, 1),
    coordinator_arch: tuple[int, int] | None = None,
    peer_arch: tuple[int, int] | None = None,
    rank_architectures: Sequence[tuple[int, int]] | None = None,
    rank_role: str | None = None,
    model_family: str = DEEPSEEK41_MODEL_FAMILY,
    moe_intermediate_size: int = DEEPSEEK41_MOE_INTERMEDIATE,
    hadamard_block_size: int = DEEPSEEK41_HADAMARD_BLOCK,
) -> None:
    """Validate one resolved topology against the capability matrix and fail closed."""
    if model_family != DEEPSEEK41_MODEL_FAMILY:
        raise ValueError(
            f"model family {model_family!r} is not supported by DeepSeek41AfdPolicy; "
            "parameterize other model architectures separately"
        )
    if isinstance(world_size, bool) or not isinstance(world_size, int):
        raise ValueError(f"world_size must be an integer, got {world_size!r}")
    if not 1 <= world_size <= MAX_CLUSTER_WORLD:
        raise ValueError(
            f"cluster world_size ({world_size}) must be in 1..{MAX_CLUSTER_WORLD}"
        )
    if rank_role is not None and rank_role not in (RANK_ROLE_COORDINATOR, RANK_ROLE_COMPUTE_PEER):
        raise ValueError(f"unsupported rank_role {rank_role!r}")

    topo = topology_kind.lower()
    quant = quant_format.lower()
    entry = CAPABILITY_MATRIX.get((topo, quant))
    if entry is None:
        raise ValueError(
            f"unsupported (topology={topology_kind!r}, quant={quant_format!r}) combination"
        )

    is_compute_peer = rank_role == RANK_ROLE_COMPUTE_PEER
    if not is_compute_peer:
        if not vision_enabled:
            raise ValueError("Vision tower must remain enabled for DeepSeek V4.1 serving deployments")
        if image_concurrency is not None and (
            isinstance(image_concurrency, bool) or not isinstance(image_concurrency, int) or image_concurrency < 1
        ):
            raise ValueError(
                f"Vision tower requires positive image_concurrency on serving deployments, got {image_concurrency!r}"
            )

    if topo == "hub_spoke":
        resolved_expert_tp = world_size - 1 if expert_tp is None else expert_tp
        if isinstance(resolved_expert_tp, bool) or not isinstance(resolved_expert_tp, int) or resolved_expert_tp < 1:
            raise ValueError(f"hub-spoke requires expert_tp >= 1, got {resolved_expert_tp!r}")
        if world_size != 1 + resolved_expert_tp:
            raise ValueError(
                f"hub-spoke world_size ({world_size}) must equal 1 + expert_tp ({1 + resolved_expert_tp})"
            )
        shard_tp = resolved_expert_tp
    else:
        if expert_tp is not None:
            if isinstance(expert_tp, bool) or not isinstance(expert_tp, int) or expert_tp != world_size:
                raise ValueError(
                    f"tensor_parallel expert_tp ({expert_tp!r}) must match world_size ({world_size})"
                )
        shard_tp = world_size

    if speculative_method not in entry["allowed_speculative"]:
        raise ValueError(
            f"speculative method {speculative_method!r} is not supported for {(topo, quant)}"
        )
    if speculative_method == "dfly2" and draft_tokens is not None:
        if isinstance(draft_tokens, bool) or not isinstance(draft_tokens, int) or not 1 <= draft_tokens <= 5:
            raise ValueError(
                f"DeepSeek V4.1 DFly2-B6 requires draft_tokens in 1..5, got {draft_tokens!r}"
            )

    arches = _resolve_rank_architectures(
        topology_kind=topo,
        world_size=world_size,
        device_arch=device_arch,
        coordinator_arch=coordinator_arch,
        peer_arch=peer_arch,
        rank_architectures=rank_architectures,
    )
    allowed_arches = entry["allowed_arches"]
    for idx, arch in enumerate(arches):
        if arch not in allowed_arches:
            raise ValueError(
                f"rank {idx} architecture {arch!r} is not supported for "
                f"(topology={topo!r}, quant={quant!r}); allowed: {allowed_arches}"
            )
    if any(arch == (8, 9) for arch in arches):
        if topo != "tensor_parallel" or world_size != 8 or not all(a == (8, 9) for a in arches):
            raise ValueError("SM89 requires a homogeneous tensor-parallel TP8 deployment")
        if quant in ("exl3", "trellismx") or speculative_method == "dfly2":
            raise ValueError(
                f"SM89 TP8 does not support quant={quant!r} or speculative_method={speculative_method!r}"
            )
    if any(arch == (10, 3) for arch in arches):
        if topo != "tensor_parallel" or world_size != 1:
            raise ValueError("SM103 reference preparation supports tensor-parallel TP1 only")
        if quant in ("exl3", "trellismx") or speculative_method == "dfly2":
            raise ValueError(
                f"SM103 TP1 does not support quant={quant!r} or speculative_method={speculative_method!r}"
            )

    if entry["requires_hadamard_alignment"]:
        if moe_intermediate_size <= 0 or hadamard_block_size <= 0:
            raise ValueError("moe_intermediate_size and hadamard_block_size must be positive")
        divisor = hadamard_block_size * shard_tp
        if moe_intermediate_size % divisor != 0:
            raise ValueError(
                f"{quant.upper()} requires moe_intermediate_size ({moe_intermediate_size}) divisible by "
                f"hadamard_block_size * shard_tp ({hadamard_block_size} * {shard_tp} = {divisor})"
            )


def validate_runtime_core_proto_bindings(pb2_module: Any | None = None) -> None:
    """Verify the installed ``runtime_core_pb2`` exposes Core v2 hub-spoke fields."""
    if pb2_module is None:
        from ignition.preparation import runtime_core_pb2 as pb2_module

    missing: list[str] = []
    if not hasattr(pb2_module, "ClusterTopology"):
        missing.append("ClusterTopology")
    elif getattr(pb2_module.ClusterTopology, "TOPOLOGY_HUB_SPOKE", None) != CLUSTER_TOPOLOGY_HUB_SPOKE:
        missing.append(f"ClusterTopology.TOPOLOGY_HUB_SPOKE={CLUSTER_TOPOLOGY_HUB_SPOKE}")
    if not hasattr(pb2_module, "RankRole"):
        missing.append("RankRole")
    cluster_desc = getattr(getattr(pb2_module, "Cluster", None), "DESCRIPTOR", None)
    cluster_fields = set() if cluster_desc is None else set(cluster_desc.fields_by_name)
    for field_name in ("topology", "peer_group_size", "rank_roles"):
        if field_name not in cluster_fields:
            missing.append(f"Cluster.{field_name}")
    engram_desc = getattr(getattr(pb2_module, "Engram", None), "DESCRIPTOR", None)
    engram_fields = set() if engram_desc is None else set(engram_desc.fields_by_name)
    if "owner_ranks" not in engram_fields:
        missing.append("Engram.owner_ranks")
    if missing:
        raise RuntimeError(
            "runtime_core_pb2 is missing Core v2 hub-spoke schema bindings: "
            + ", ".join(missing)
        )


@dataclass(frozen=True)
class HubSpokeTopology:
    """Three-quantity hub-and-spoke topology separating world, dense TP, and expert TP."""

    expert_tp: int
    model_tp: int = 1
    moe_intermediate_size: int = DEEPSEEK41_MOE_INTERMEDIATE
    hadamard_block_size: int = DEEPSEEK41_HADAMARD_BLOCK

    def __post_init__(self) -> None:
        if type(self.model_tp) is not int or self.model_tp != 1:
            raise ValueError(f"hub-spoke coordinator requires model_tp == 1, got {self.model_tp!r}")
        if type(self.expert_tp) is not int or self.expert_tp < 1:
            raise ValueError(f"hub-spoke requires expert_tp >= 1, got {self.expert_tp!r}")
        if self.physical_world > MAX_CLUSTER_WORLD:
            raise ValueError(
                f"hub-spoke physical_world ({self.physical_world}) exceeds {MAX_CLUSTER_WORLD}"
            )
        if self.moe_intermediate_size <= 0 or self.hadamard_block_size <= 0:
            raise ValueError("moe_intermediate_size and hadamard_block_size must be positive")

    @property
    def physical_world(self) -> int:
        return self.model_tp + self.expert_tp

    @property
    def peer_intermediate_size(self) -> int:
        if self.moe_intermediate_size % self.expert_tp != 0:
            raise ValueError(
                f"moe_intermediate_size ({self.moe_intermediate_size}) is not divisible by "
                f"expert_tp ({self.expert_tp})"
            )
        return self.moe_intermediate_size // self.expert_tp

    @property
    def engram_owner_ranks(self) -> tuple[int, ...]:
        return (0,)

    @property
    def hadamard_aligned(self) -> bool:
        return self.moe_intermediate_size % (self.hadamard_block_size * self.expert_tp) == 0

    def is_coordinator(self, rank: int) -> bool:
        if not 0 <= rank < self.physical_world:
            raise ValueError(f"rank {rank} out of range for physical_world={self.physical_world}")
        return rank == 0

    def rank_role(self, rank: int) -> str:
        return RANK_ROLE_COORDINATOR if self.is_coordinator(rank) else RANK_ROLE_COMPUTE_PEER

    def expert_rank(self, rank: int) -> int:
        if not 1 <= rank < self.physical_world:
            raise ValueError(
                f"rank {rank} is not a compute peer in 1..{self.physical_world - 1}"
            )
        return rank - 1

    def to_cluster_metadata(self, export_id: str) -> dict[str, Any]:
        """Emit Core v2 ``Cluster`` fields only (Engram ownership lives on ``Engram``)."""
        if not isinstance(export_id, str) or not export_id:
            raise ValueError("export_id must be a non-empty string")
        return {
            "topology": "TOPOLOGY_HUB_SPOKE",
            "world": self.physical_world,
            "peer_group_size": self.expert_tp,
            "rank_roles": tuple(self.rank_role(r) for r in range(self.physical_world)),
            "export_id": export_id,
        }

    def to_engram_metadata(self) -> dict[str, Any]:
        """Emit Core v2 ``Engram.owner_ranks`` metadata."""
        return {"owner_ranks": list(self.engram_owner_ranks)}

    def to_deployment_metadata(self, rank_architectures: Sequence[tuple[int, int]]) -> dict[str, Any]:
        """Emit Core v2 ``DeploymentBody.rank_architectures`` metadata."""
        arches = tuple(tuple(a) for a in rank_architectures)
        if len(arches) != self.physical_world:
            raise ValueError(
                f"rank_architectures length ({len(arches)}) must equal physical_world ({self.physical_world})"
            )
        return {
            "rank_architectures": [{"architecture": list(arch)} for arch in arches],
        }

    def to_rank_metadata(self, rank: int) -> dict[str, Any]:
        """Emit Core v2 ``RankBody.role`` / ``BundleIndex.role`` metadata."""
        return {"role": self.rank_role(rank)}


@dataclass(frozen=True)
class HubSpokeWeightOwnership:
    """Role-specific tensor ownership rules separating coordinator and peer residency."""

    rank_role: str
    expert_tp: int
    num_layers: int = DEEPSEEK41_NUM_LAYERS
    moe_intermediate_size: int = DEEPSEEK41_MOE_INTERMEDIATE

    def __post_init__(self) -> None:
        if self.rank_role not in (RANK_ROLE_COORDINATOR, RANK_ROLE_COMPUTE_PEER):
            raise ValueError(f"unsupported rank_role {self.rank_role!r}")
        if type(self.expert_tp) is not int or self.expert_tp < 1:
            raise ValueError(f"expert_tp must be >= 1, got {self.expert_tp!r}")

    @property
    def owns_backbone_routed_experts(self) -> bool:
        return self.rank_role == RANK_ROLE_COMPUTE_PEER

    @property
    def owns_dense(self) -> bool:
        return self.rank_role == RANK_ROLE_COORDINATOR

    @property
    def owns_shared_experts(self) -> bool:
        return self.rank_role == RANK_ROLE_COORDINATOR

    @property
    def owns_vision(self) -> bool:
        return self.rank_role == RANK_ROLE_COORDINATOR

    @property
    def owns_engram(self) -> bool:
        return self.rank_role == RANK_ROLE_COORDINATOR

    @property
    def owns_kv_cache(self) -> bool:
        return self.rank_role == RANK_ROLE_COORDINATOR

    @property
    def owns_draft(self) -> bool:
        return self.rank_role == RANK_ROLE_COORDINATOR

    @property
    def owns_lm_head(self) -> bool:
        return self.rank_role == RANK_ROLE_COORDINATOR

    @property
    def expert_intermediate_channels(self) -> int:
        if not self.owns_backbone_routed_experts:
            return 0
        if self.moe_intermediate_size % self.expert_tp != 0:
            raise ValueError(
                f"moe_intermediate_size ({self.moe_intermediate_size}) not divisible by expert_tp ({self.expert_tp})"
            )
        return self.moe_intermediate_size // self.expert_tp

    def owns_tensor(self, tensor_name: str) -> bool:
        """Return whether this rank role owns the named checkpoint tensor."""
        is_backbone_routed = False
        if tensor_name.startswith("layers.") and ".ffn.experts." in tensor_name:
            parts = tensor_name.split(".")
            if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) < self.num_layers:
                is_backbone_routed = True
        if self.rank_role == RANK_ROLE_COMPUTE_PEER:
            return is_backbone_routed
        return not is_backbone_routed


def role_weight_plan(
    rank_role: str,
    *,
    expert_tp: int,
    num_layers: int = DEEPSEEK41_NUM_LAYERS,
    moe_intermediate_size: int = DEEPSEEK41_MOE_INTERMEDIATE,
) -> HubSpokeWeightOwnership:
    """Construct the explicit tensor-ownership plan for a hub-and-spoke rank role."""
    return HubSpokeWeightOwnership(
        rank_role=rank_role,
        expert_tp=expert_tp,
        num_layers=num_layers,
        moe_intermediate_size=moe_intermediate_size,
    )


@dataclass(frozen=True)
class DeepSeek41AfdPolicy:
    """Typed policy for hub-and-spoke disaggregated DeepSeek-V4.1 serving."""

    topology: HubSpokeTopology
    base: DeepSeek41TP3Policy
    coordinator_arch: tuple[int, int]
    peer_arch: tuple[int, int]
    image_concurrency: int
    quant_format: str
    speculative_method: str | None = "dspark"
    draft_tokens: int | None = None
    prefill_overlap_arms: tuple[str, ...] = ALLOWED_PREFILL_OVERLAP_ARMS
    decode_verify_overlap_arms: tuple[str, ...] = REQUIRED_DECODE_VERIFY_OVERLAP_ARMS
    ced_graph_families: tuple[str, ...] = REQUIRED_CED_GRAPH_FAMILIES

    def __post_init__(self) -> None:
        if self.image_concurrency < 1:
            raise ValueError(
                f"Vision must remain enabled; image_concurrency must be >= 1, got {self.image_concurrency}"
            )
        if self.base.decode.pin_small_qproj or self.base.decode.pin_mid_qkv_norm:
            raise ValueError(
                "DeepSeek41AfdPolicy forbids hardcoded qproj/qkv_norm pins; defer to autotuning"
            )
        if not set(self.prefill_overlap_arms).issubset(ALLOWED_PREFILL_OVERLAP_ARMS):
            raise ValueError(
                f"unsupported prefill_overlap_arms {self.prefill_overlap_arms!r}; "
                f"allowed: {ALLOWED_PREFILL_OVERLAP_ARMS}"
            )
        if tuple(self.decode_verify_overlap_arms) != REQUIRED_DECODE_VERIFY_OVERLAP_ARMS:
            raise ValueError(
                f"decode_verify_overlap_arms must equal {REQUIRED_DECODE_VERIFY_OVERLAP_ARMS!r}, "
                f"got {self.decode_verify_overlap_arms!r}"
            )
        if tuple(self.ced_graph_families) != REQUIRED_CED_GRAPH_FAMILIES:
            raise ValueError(
                f"ced_graph_families must equal {REQUIRED_CED_GRAPH_FAMILIES!r}, "
                f"got {self.ced_graph_families!r}"
            )

    @property
    def rank_architectures(self) -> tuple[tuple[int, int], ...]:
        return (self.coordinator_arch, *(self.peer_arch,) * self.topology.expert_tp)

    @classmethod
    def resolve(
        cls,
        *,
        expert_tp: int = 2,
        coordinator_arch: tuple[int, int] = (12, 0),
        peer_arch: tuple[int, int] = (12, 1),
        prefill_chunk_size: int = 4096,
        image_concurrency: int = 4,
        language_model_only: bool = False,
        quant_format: str = "exl3",
        speculative_method: str | None = "dspark",
        draft_tokens: int | None = None,
        model_family: str = DEEPSEEK41_MODEL_FAMILY,
        **base_kwargs: Any,
    ) -> "DeepSeek41AfdPolicy":
        if language_model_only or image_concurrency < 1:
            raise ValueError(
                "Vision must remain enabled for DeepSeek41AfdPolicy "
                "(language_model_only=False, image_concurrency >= 1)"
            )
        topology = HubSpokeTopology(expert_tp=expert_tp)
        validate_afd_capability(
            topology_kind="hub_spoke",
            quant_format=quant_format,
            speculative_method=speculative_method,
            draft_tokens=draft_tokens,
            vision_enabled=True,
            image_concurrency=image_concurrency,
            world_size=topology.physical_world,
            expert_tp=topology.expert_tp,
            coordinator_arch=coordinator_arch,
            peer_arch=peer_arch,
            model_family=model_family,
            moe_intermediate_size=topology.moe_intermediate_size,
            hadamard_block_size=topology.hadamard_block_size,
        )
        base = DeepSeek41TP3Policy.resolve(
            world_size=1,
            prefill_chunk_size=prefill_chunk_size,
            hub_spoke=True,
            trellismx=(quant_format.lower() == "trellismx"),
            is_sm121=(coordinator_arch == (12, 1)),
            dspark=(speculative_method is not None and speculative_method != "dfly2"),
            is_dfly2=(speculative_method == "dfly2"),
            **base_kwargs,
        )
        if base.decode.pin_small_qproj or base.decode.pin_mid_qkv_norm:
            raise ValueError(
                "DeepSeek41TP3Policy.resolve returned hardcoded qproj/qkv_norm pins under hub_spoke=True"
            )
        return cls(
            topology=topology,
            base=base,
            coordinator_arch=tuple(coordinator_arch),
            peer_arch=tuple(peer_arch),
            image_concurrency=image_concurrency,
            quant_format=quant_format.lower(),
            speculative_method=speculative_method,
            draft_tokens=draft_tokens,
        )


@dataclass(frozen=True)
class RemoteMoeEvent:
    """Matched rendezvous metadata carried by coordinator and peer MoE steps."""

    sequence_id: int
    layer_idx: int
    phase: str
    t_live: int
    bucket_tokens: int

    def __post_init__(self) -> None:
        if type(self.sequence_id) is not int or self.sequence_id < 0:
            raise ValueError(f"sequence_id must be a non-negative integer, got {self.sequence_id!r}")
        if type(self.layer_idx) is not int or self.layer_idx < 0:
            raise ValueError(f"layer_idx must be a non-negative integer, got {self.layer_idx!r}")
        if not isinstance(self.phase, str) or not self.phase:
            raise ValueError(f"phase must be a non-empty string, got {self.phase!r}")
        if type(self.bucket_tokens) is not int or self.bucket_tokens < 0:
            raise ValueError(f"bucket_tokens must be a non-negative integer, got {self.bucket_tokens!r}")
        if type(self.t_live) is not int or not 0 <= self.t_live <= self.bucket_tokens:
            raise ValueError(
                f"t_live ({self.t_live!r}) must be an integer in 0..{self.bucket_tokens}"
            )


class HubSpokeScatterGatherTransport(Protocol):
    """Protocol for star-topology routed-expert scatter/gather transports."""

    def scatter_gather(
        self,
        payload: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        scales: torch.Tensor | None,
        peer_group_size: int,
        router_logits: torch.Tensor | None,
        selected_logits: torch.Tensor | None,
        image_mask: torch.Tensor | None,
        has_draft_ctx: bool,
        event: RemoteMoeEvent | None = None,
    ) -> torch.Tensor: ...


def run_peer_moe_step(
    *,
    peer_expert_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    payload: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    event: RemoteMoeEvent,
    peer_events: list[RemoteMoeEvent] | None = None,
) -> torch.Tensor:
    """Execute one compute-peer routed-expert step with matched rendezvous echo.

    When ``event.t_live == 0`` on a padded bucket, the peer still records the
    rendezvous event and returns a zero partial tensor so neither side skips
    the collective handshake.
    """
    if peer_events is not None:
        peer_events.append(event)
    if event.t_live == 0 or event.bucket_tokens == 0:
        return torch.zeros(payload.shape, dtype=torch.float32, device=payload.device)
    live_n = event.t_live
    live_out = peer_expert_fn(
        payload[:live_n],
        topk_ids[:live_n],
        topk_weights[:live_n],
    ).to(torch.float32)
    if live_n == payload.shape[0]:
        return live_out
    out = torch.zeros(payload.shape, dtype=torch.float32, device=payload.device)
    out[:live_n].copy_(live_out)
    return out


class ReferenceHubSpokeTransport:
    """CPU/in-process numerical reference for hub-spoke routed-expert scatter/gather.

    Records every coordinator event and every peer's matched echo event, splits
    routed expert computation across the configured peer shards (including
    ``t_live == 0`` zero-live echoes), and reduces peer partials in ascending
    peer rank order in FP32.
    """

    def __init__(
        self,
        peer_expert_fns: Sequence[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]],
        *,
        output_dtype: torch.dtype | None = None,
    ) -> None:
        if not peer_expert_fns:
            raise ValueError("ReferenceHubSpokeTransport requires at least one compute peer")
        self.peer_expert_fns = tuple(peer_expert_fns)
        self.output_dtype = output_dtype
        self.coordinator_events: list[RemoteMoeEvent] = []
        self.peer_events: list[list[RemoteMoeEvent]] = [[] for _ in self.peer_expert_fns]
        self._auto_sequence = 0

    def scatter_gather(
        self,
        payload: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        scales: torch.Tensor | None = None,
        peer_group_size: int,
        router_logits: torch.Tensor | None = None,
        selected_logits: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        has_draft_ctx: bool = False,
        event: RemoteMoeEvent | None = None,
    ) -> torch.Tensor:
        del scales, router_logits, selected_logits, image_mask, has_draft_ctx
        if peer_group_size != len(self.peer_expert_fns):
            raise ValueError(
                f"peer_group_size ({peer_group_size}) does not match configured peers "
                f"({len(self.peer_expert_fns)})"
            )
        if event is None:
            event = RemoteMoeEvent(
                sequence_id=self._auto_sequence,
                layer_idx=0,
                phase="decode",
                t_live=int(payload.shape[0]),
                bucket_tokens=int(payload.shape[0]),
            )
            self._auto_sequence += 1
        self.coordinator_events.append(event)
        acc = torch.zeros(payload.shape, dtype=torch.float32, device=payload.device)
        for peer_idx, peer_fn in enumerate(self.peer_expert_fns):
            partial = run_peer_moe_step(
                peer_expert_fn=peer_fn,
                payload=payload,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                event=event,
                peer_events=self.peer_events[peer_idx],
            )
            acc = acc + partial
        if self.output_dtype is not None and acc.dtype != self.output_dtype:
            return acc.to(self.output_dtype)
        return acc


@dataclass(frozen=True)
class _PendingRemoteScatter:
    """In-flight coordinator scatter handle returned by ``begin_scatter``."""

    is_split_phase: bool
    layer_idx: int
    phase: str
    bucket_tokens: int
    source_shape: tuple[int, ...]
    source_dtype: torch.dtype
    device: torch.device
    num_valid_tokens: Any = None
    stream: Any = None
    event: RemoteMoeEvent | None = None
    payload: torch.Tensor | None = None
    ids: torch.Tensor | None = None
    weights: torch.Tensor | None = None
    scales: torch.Tensor | None = None
    router_logits: torch.Tensor | None = None
    selected_logits: torch.Tensor | None = None
    image_mask: torch.Tensor | None = None
    has_draft_ctx: bool = False


class PreparedRemoteRoutedExperts:
    """Coordinator-side MoE adapter routing expert computation to compute peers.

    Matches the ``PreparedRoutedExperts`` preparation lifecycle and call
    signature in ``components/moe.py`` and strictly returns routed partials only
    (``shared_out`` is always added by the caller).
    """

    is_remote: bool = True
    accepts_draft_ctx: bool = True
    accepts_prequant_mxfp8: bool = True
    supports_preinit_scatter: bool = False
    supports_strided_a: bool = False
    supports_w1_scale_reuse: bool = False
    supports_async_csf_decode: bool = False

    def __init__(
        self,
        *,
        transport: HubSpokeScatterGatherTransport,
        topology: HubSpokeTopology,
        quant_format: str = "exl3",
        full_rotation: bool = False,
        weight_plan: Any = None,
        bit_width: int | float | None = None,
        ep_mode: bool = False,
        layer_idx: int = 0,
        phase: str = "decode",
        sequence_id: int = 0,
        output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None,
        output: torch.Tensor | None = None,
    ) -> None:
        if transport is None:
            raise RuntimeError(
                "PreparedRemoteRoutedExperts requires a hub-spoke scatter_gather transport "
                "(no silent fallback to local experts)"
            )
        if type(layer_idx) is not int or layer_idx < 0:
            raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
        if not isinstance(phase, str) or not phase:
            raise ValueError(f"phase must be a non-empty string, got {phase!r}")
        if type(sequence_id) is not int or sequence_id < 0:
            raise ValueError(f"sequence_id must be a non-negative integer, got {sequence_id!r}")
        self.transport = transport
        self.topology = topology
        self.quant_format = quant_format.lower()
        self.full_rotation = bool(full_rotation)
        self.weight_plan = weight_plan
        self.plan = weight_plan
        self.bit_width = bit_width
        self.ep_mode = bool(ep_mode)
        self.layer_idx = layer_idx
        self.phase = phase
        self._sequence_id = sequence_id
        self.output = output
        self.output_layout = output_layout
        self._functional = False
        self.supports_ep = supports_expert_parallel(
            self.quant_format,
            full_rotation=self.full_rotation,
            weight_plan=self.weight_plan,
            bit_width=self.bit_width,
        )
        if self.ep_mode and not self.supports_ep:
            raise ValueError(
                "expert-parallel mode requires a prepared W4A16 weight plan with BF16 activations "
                f"(got quant_format={self.quant_format!r}, full_rotation={self.full_rotation!r})"
            )

    def functional(self, *, session: Any = None) -> "PreparedRemoteRoutedExperts":
        """Transition into functional mode matching ``PreparedRoutedExperts.functional()``."""
        del session
        if self.output is not None:
            raise ValueError("functional remote routed experts cannot retain bound output storage")
        self._functional = True
        return self

    def route(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        """Reject integrated routing calls that belong on the coordinator's local router."""
        del logits, image_mask, num_valid_tokens
        raise NotImplementedError(
            "PreparedRemoteRoutedExperts executes remote MoE only; run the coordinator's local router first"
        )

    def release_examples(self) -> None:
        """No-op matching ``PreparedRoutedExperts.release_examples()``."""

    def _resolve_t_live(self, bucket_tokens: int, num_valid_tokens: Any) -> int:
        if num_valid_tokens is None:
            return bucket_tokens
        if isinstance(num_valid_tokens, torch.Tensor):
            if num_valid_tokens.numel() != 1:
                raise ValueError(
                    f"num_valid_tokens tensor must contain one scalar, got shape {tuple(num_valid_tokens.shape)}"
                )
            raw = int(num_valid_tokens.reshape(-1)[0].item())
        elif isinstance(num_valid_tokens, bool) or not isinstance(num_valid_tokens, int):
            raise TypeError(f"num_valid_tokens must be int or 1-element tensor, got {type(num_valid_tokens).__name__}")
        else:
            raw = int(num_valid_tokens)
        if not 0 <= raw <= bucket_tokens:
            raise ValueError(f"num_valid_tokens ({raw}) must be in 0..{bucket_tokens}")
        return raw

    @property
    def supports_split_phase(self) -> bool:
        """Return True when the underlying transport exposes non-blocking scatter/gather."""
        return callable(getattr(self.transport, "begin_scatter", None)) and callable(
            getattr(self.transport, "finish_gather", None)
        )

    def _is_cuda_tensor(self, value: Any) -> bool:
        return isinstance(value, torch.Tensor) and bool(getattr(value, "is_cuda", False))

    def _validate_output_buffer(
        self,
        target_out: torch.Tensor,
        *,
        source_shape: tuple[int, ...],
        source_device: torch.device,
    ) -> None:
        if self.output_layout is not None:
            shape, stride, dtype = self.output_layout
            if (
                tuple(target_out.shape) != shape
                or target_out.stride() != stride
                or target_out.dtype != dtype
                or target_out.device != source_device
            ):
                raise ValueError(
                    "caller-provided expert output must match prepared output_layout and device"
                )
        elif tuple(target_out.shape) != source_shape or target_out.device != source_device:
            raise ValueError(
                "caller-provided expert output must match source shape and device"
            )

    def _allocate_output_buffer(
        self,
        *,
        source_shape: tuple[int, ...],
        source_dtype: torch.dtype,
        source_device: torch.device,
    ) -> torch.Tensor:
        if self.output_layout is not None:
            shape, stride, dtype = self.output_layout
            return torch.empty_strided(shape, stride, dtype=dtype, device=source_device)
        return torch.empty(source_shape, dtype=source_dtype, device=source_device)

    def _validate_scatter_inputs(
        self,
        source: torch.Tensor | None,
        ids: torch.Tensor | None,
        weights: torch.Tensor | None,
        *,
        prequant_a_values: torch.Tensor | None,
        prequant_a_scales: torch.Tensor | None,
        a_scales: torch.Tensor | None,
        skip_zero_scatter: bool,
        scale_storage: list[torch.Tensor] | None,
        skip_w1_csf_decode: bool,
        return_scale_storage: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if skip_zero_scatter:
            raise ValueError("PreparedRemoteRoutedExperts does not support skip_zero_scatter=True")
        if skip_w1_csf_decode:
            raise ValueError("PreparedRemoteRoutedExperts does not support skip_w1_csf_decode=True")
        if return_scale_storage:
            raise ValueError("PreparedRemoteRoutedExperts does not support return_scale_storage=True")
        if scale_storage is not None:
            raise ValueError("PreparedRemoteRoutedExperts does not accept local scale_storage")
        if (prequant_a_values is None) != (prequant_a_scales is None):
            raise ValueError("prequant_a_values and prequant_a_scales must both be supplied")
        if prequant_a_values is not None and a_scales is not None:
            raise ValueError("prequant_a_values/prequant_a_scales cannot be combined with a_scales")
        if source is None or ids is None or weights is None:
            raise ValueError("remote routed experts require source, expert IDs, and route weights")
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError(
                f"topk_ids must be integer tensor (int32 or int64), got {ids.dtype}"
            )
        if weights.dtype != torch.float32:
            raise TypeError(
                f"topk_weights must remain float32 for routing precision, got {weights.dtype}"
            )
        return source, ids, weights

    def _invoke_sync_scatter_gather(
        self,
        payload: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        scales: torch.Tensor | None,
        router_logits: torch.Tensor | None,
        selected_logits: torch.Tensor | None,
        image_mask: torch.Tensor | None,
        has_draft_ctx: bool,
        event: RemoteMoeEvent,
        target_out: torch.Tensor | None,
    ) -> torch.Tensor:
        try:
            routed = self.transport.scatter_gather(
                payload,
                ids,
                weights,
                scales=scales,
                peer_group_size=self.topology.expert_tp,
                router_logits=router_logits,
                selected_logits=selected_logits,
                image_mask=image_mask,
                has_draft_ctx=has_draft_ctx,
                event=event,
            )
        except TypeError as exc:
            if "event" not in str(exc):
                raise
            routed = self.transport.scatter_gather(
                payload,
                ids,
                weights,
                scales=scales,
                peer_group_size=self.topology.expert_tp,
                router_logits=router_logits,
                selected_logits=selected_logits,
                image_mask=image_mask,
                has_draft_ctx=has_draft_ctx,
            )
        if target_out is not None:
            if routed is not target_out:
                target_out.copy_(routed.to(target_out.dtype))
            return target_out
        return routed

    def begin_scatter(
        self,
        source: torch.Tensor | None = None,
        ids: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        *,
        router_logits: torch.Tensor | None = None,
        selected_logits: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: Any = None,
        prequant_a_values: torch.Tensor | None = None,
        prequant_a_scales: torch.Tensor | None = None,
        a_scales: torch.Tensor | None = None,
        skip_zero_scatter: bool = False,
        pre_phase2_stream: int = 0,
        pre_phase2_event_slot: int = 0,
        scale_storage: list[torch.Tensor] | None = None,
        skip_w1_csf_decode: bool = False,
        return_scale_storage: bool = False,
        has_draft_ctx: bool = False,
        layer_idx: int | None = None,
        phase: str | None = None,
        sequence_id: int | None = None,
        stream: Any = None,
    ) -> _PendingRemoteScatter:
        """Start a split-phase scatter so coordinator shared experts overlap the round-trip.

        Forwards directly to ``transport.begin_scatter(...)`` without reading CUDA
        ``num_valid_tokens`` scalars back to the host (CUDA-graph safe). When the
        transport lacks split-phase methods, captures inputs so ``finish_gather``
        falls back transparently to synchronous ``scatter_gather``.
        """
        del pre_phase2_stream, pre_phase2_event_slot
        src, validated_ids, validated_weights = self._validate_scatter_inputs(
            source,
            ids,
            weights,
            prequant_a_values=prequant_a_values,
            prequant_a_scales=prequant_a_scales,
            a_scales=a_scales,
            skip_zero_scatter=skip_zero_scatter,
            scale_storage=scale_storage,
            skip_w1_csf_decode=skip_w1_csf_decode,
            return_scale_storage=return_scale_storage,
        )
        bucket_tokens = int(src.shape[0])
        resolved_layer = self.layer_idx if layer_idx is None else layer_idx
        resolved_phase = self.phase if phase is None else phase
        seq = self._sequence_id if sequence_id is None else sequence_id
        if sequence_id is None:
            self._sequence_id += 1
        if self.supports_split_phase:
            self.transport.begin_scatter(
                src,
                validated_ids,
                validated_weights,
                num_valid_tokens=num_valid_tokens,
                layer_idx=resolved_layer,
                stream=stream,
            )
            return _PendingRemoteScatter(
                is_split_phase=True,
                layer_idx=resolved_layer,
                phase=resolved_phase,
                bucket_tokens=bucket_tokens,
                source_shape=tuple(src.shape),
                source_dtype=src.dtype,
                device=src.device,
                num_valid_tokens=num_valid_tokens,
                stream=stream,
            )
        t_live = self._resolve_t_live(bucket_tokens, num_valid_tokens)
        event = RemoteMoeEvent(
            sequence_id=seq,
            layer_idx=resolved_layer,
            phase=resolved_phase,
            t_live=t_live,
            bucket_tokens=bucket_tokens,
        )
        payload = src if prequant_a_values is None else prequant_a_values
        scales = a_scales if prequant_a_values is None else prequant_a_scales
        return _PendingRemoteScatter(
            is_split_phase=False,
            layer_idx=resolved_layer,
            phase=resolved_phase,
            bucket_tokens=bucket_tokens,
            source_shape=tuple(src.shape),
            source_dtype=src.dtype,
            device=src.device,
            num_valid_tokens=num_valid_tokens,
            stream=stream,
            event=event,
            payload=payload,
            ids=validated_ids,
            weights=validated_weights,
            scales=scales,
            router_logits=router_logits,
            selected_logits=selected_logits,
            image_mask=image_mask,
            has_draft_ctx=has_draft_ctx,
        )

    def finish_gather(
        self,
        pending: _PendingRemoteScatter,
        *,
        output: torch.Tensor | None = None,
        addend: torch.Tensor | None = None,
        num_valid_tokens: Any = None,
        layer_idx: int | None = None,
        bucket_tokens: int | None = None,
        stream: Any = None,
    ) -> torch.Tensor:
        """Complete a split-phase scatter/gather started by ``begin_scatter``."""
        if not isinstance(pending, _PendingRemoteScatter):
            raise TypeError(
                f"finish_gather requires a pending handle from begin_scatter, got {type(pending).__name__}"
            )
        target_out = self.output if output is None else output
        if target_out is not None:
            self._validate_output_buffer(
                target_out,
                source_shape=pending.source_shape,
                source_device=pending.device,
            )
        if pending.is_split_phase:
            out_buf = (
                target_out
                if target_out is not None
                else self._allocate_output_buffer(
                    source_shape=pending.source_shape,
                    source_dtype=pending.source_dtype,
                    source_device=pending.device,
                )
            )
            fg_kwargs: dict[str, Any] = {
                "num_valid_tokens": pending.num_valid_tokens if num_valid_tokens is None else num_valid_tokens,
                "layer_idx": pending.layer_idx if layer_idx is None else layer_idx,
                "bucket_tokens": pending.bucket_tokens if bucket_tokens is None else bucket_tokens,
                "stream": pending.stream if stream is None else stream,
            }
            if addend is not None and getattr(self.transport, "supports_gather_addend", False):
                fg_kwargs["addend"] = addend
                routed = self.transport.finish_gather(out_buf, **fg_kwargs)
                if routed is not out_buf:
                    out_buf.copy_(routed.to(out_buf.dtype))
                    return out_buf
                return routed
            routed = self.transport.finish_gather(out_buf, **fg_kwargs)
            if routed is not out_buf:
                out_buf.copy_(routed.to(out_buf.dtype))
                routed = out_buf
            if addend is not None:
                return routed + addend
            return routed
        assert pending.event is not None and pending.payload is not None
        assert pending.ids is not None and pending.weights is not None
        routed = self._invoke_sync_scatter_gather(
            pending.payload,
            pending.ids,
            pending.weights,
            scales=pending.scales,
            router_logits=pending.router_logits,
            selected_logits=pending.selected_logits,
            image_mask=pending.image_mask,
            has_draft_ctx=pending.has_draft_ctx,
            event=pending.event,
            target_out=target_out,
        )
        if addend is not None:
            return routed + addend
        return routed

    def __call__(
        self,
        source: torch.Tensor | None = None,
        ids: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        *,
        router_logits: torch.Tensor | None = None,
        selected_logits: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: Any = None,
        prequant_a_values: torch.Tensor | None = None,
        prequant_a_scales: torch.Tensor | None = None,
        a_scales: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
        skip_zero_scatter: bool = False,
        pre_phase2_stream: int = 0,
        pre_phase2_event_slot: int = 0,
        scale_storage: list[torch.Tensor] | None = None,
        skip_w1_csf_decode: bool = False,
        return_scale_storage: bool = False,
        has_draft_ctx: bool = False,
        layer_idx: int | None = None,
        phase: str | None = None,
        sequence_id: int | None = None,
    ) -> torch.Tensor:
        del pre_phase2_stream, pre_phase2_event_slot
        src, validated_ids, validated_weights = self._validate_scatter_inputs(
            source,
            ids,
            weights,
            prequant_a_values=prequant_a_values,
            prequant_a_scales=prequant_a_scales,
            a_scales=a_scales,
            skip_zero_scatter=skip_zero_scatter,
            scale_storage=scale_storage,
            skip_w1_csf_decode=skip_w1_csf_decode,
            return_scale_storage=return_scale_storage,
        )
        target_out = self.output if output is None else output
        if target_out is not None:
            self._validate_output_buffer(
                target_out,
                source_shape=tuple(src.shape),
                source_device=src.device,
            )
        # Avoid host sync via .item() when num_valid_tokens is a CUDA tensor on a split-phase runtime.
        if self.supports_split_phase and self._is_cuda_tensor(num_valid_tokens):
            pending = self.begin_scatter(
                src,
                validated_ids,
                validated_weights,
                router_logits=router_logits,
                selected_logits=selected_logits,
                image_mask=image_mask,
                num_valid_tokens=num_valid_tokens,
                has_draft_ctx=has_draft_ctx,
                layer_idx=layer_idx,
                phase=phase,
                sequence_id=sequence_id,
            )
            return self.finish_gather(pending, output=target_out)
        bucket_tokens = int(src.shape[0])
        t_live = self._resolve_t_live(bucket_tokens, num_valid_tokens)
        seq = self._sequence_id if sequence_id is None else sequence_id
        if sequence_id is None:
            self._sequence_id += 1
        event = RemoteMoeEvent(
            sequence_id=seq,
            layer_idx=self.layer_idx if layer_idx is None else layer_idx,
            phase=self.phase if phase is None else phase,
            t_live=t_live,
            bucket_tokens=bucket_tokens,
        )
        payload = src if prequant_a_values is None else prequant_a_values
        scales = a_scales if prequant_a_values is None else prequant_a_scales
        return self._invoke_sync_scatter_gather(
            payload,
            validated_ids,
            validated_weights,
            scales=scales,
            router_logits=router_logits,
            selected_logits=selected_logits,
            image_mask=image_mask,
            has_draft_ctx=has_draft_ctx,
            event=event,
            target_out=target_out,
        )


@dataclass(frozen=True)
class PeerGraphSpec:
    """Compute-peer graph specification for one CED family (zero KV/Engram/Vision/LM head)."""

    family: str
    max_tokens: int
    layer_ranges: tuple[tuple[int, int], ...]
    stage_capacities: tuple[int, ...]
    zero_kv: bool = True
    owns_engram: bool = False
    owns_vision: bool = False
    owns_lm_head: bool = False

    def __post_init__(self) -> None:
        if self.family not in REQUIRED_CED_GRAPH_FAMILIES:
            raise ValueError(
                f"peer graph family must be one of {REQUIRED_CED_GRAPH_FAMILIES}, got {self.family!r}"
            )
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError(f"peer graph max_tokens must be >= 1, got {self.max_tokens!r}")
        if not self.layer_ranges or len(self.layer_ranges) != len(self.stage_capacities):
            raise ValueError("layer_ranges and stage_capacities must be non-empty and equal length")
        for (start, end), cap in zip(self.layer_ranges, self.stage_capacities, strict=True):
            if type(start) is not int or type(end) is not int or start < 0 or end <= start:
                raise ValueError(f"invalid layer range ({start!r}, {end!r})")
            if type(cap) is not int or not 1 <= cap <= self.max_tokens:
                raise ValueError(
                    f"stage capacity ({cap!r}) must be in 1..{self.max_tokens}"
                )
        if not self.zero_kv or self.owns_engram or self.owns_vision or self.owns_lm_head:
            raise ValueError("compute-peer CED graphs must stay zero-KV and routed-expert-only")

    def layer_schedule(self) -> tuple[tuple[str, int, int], ...]:
        """Return ordered ``(family, layer_idx, token_capacity)`` rendezvous entries."""
        entries: list[tuple[str, int, int]] = []
        for (start, end), cap in zip(self.layer_ranges, self.stage_capacities, strict=True):
            for layer_idx in range(start, end):
                entries.append((self.family, layer_idx, cap))
        return tuple(entries)


def build_peer_ced_catalog(
    policy: DeepSeek41AfdPolicy,
    *,
    decode_tokens: int,
    verify_tokens: int,
    prefill_chunk_size: int,
    batch_size: int = 1,
    num_layers: int = DEEPSEEK41_NUM_LAYERS,
    decoder_start: int = DEEPSEEK41_DECODER_START,
    sliding_window: int = DEEPSEEK41_SLIDING_WINDOW,
) -> tuple[PeerGraphSpec, ...]:
    """Return the exact CED graph family specs for hub-and-spoke compute peers.

    Defines ``encoder_prefill`` (layers ``0..decoder_start`` at
    ``prefill_chunk_size``), ``terminal_prefill`` (encoder layers at
    ``prefill_chunk_size`` and decoder layers at
    ``min(prefill_chunk_size, batch_size * sliding_window)``),
    ``scored_prefill`` (all layers at ``prefill_chunk_size``), ``decode``, and
    ``verify``.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if not 1 <= decoder_start < num_layers:
        raise ValueError(
            f"decoder_start ({decoder_start}) must be in 1..{num_layers - 1}"
        )
    if type(sliding_window) is not int or sliding_window < 1:
        raise ValueError(f"sliding_window must be >= 1, got {sliding_window!r}")
    terminal_tokens = min(prefill_chunk_size, batch_size * sliding_window)
    definitions = {
        "decode": (decode_tokens, ((0, num_layers),), (decode_tokens,)),
        "verify": (verify_tokens, ((0, num_layers),), (verify_tokens,)),
        "encoder_prefill": (
            prefill_chunk_size,
            ((0, decoder_start),),
            (prefill_chunk_size,),
        ),
        "terminal_prefill": (
            prefill_chunk_size,
            ((0, decoder_start), (decoder_start, num_layers)),
            (prefill_chunk_size, terminal_tokens),
        ),
        "scored_prefill": (
            prefill_chunk_size,
            ((0, num_layers),),
            (prefill_chunk_size,),
        ),
    }
    return tuple(
        PeerGraphSpec(
            family=family,
            max_tokens=definitions[family][0],
            layer_ranges=definitions[family][1],
            stage_capacities=definitions[family][2],
        )
        for family in policy.ced_graph_families
    )


def assert_coordinator_has_no_routed_experts(weights: Any) -> None:
    """Assert zero backbone routed-expert tensors are allocated on the hub-spoke coordinator."""
    layers = getattr(weights, "layers", ()) or ()
    offenders: list[int] = []
    for idx, layer in enumerate(layers):
        exp_group = getattr(layer, "experts", None)
        if exp_group is None:
            continue
        if (
            getattr(exp_group, "experts", None) is not None
            or getattr(exp_group, "expert_trellis", None) is not None
        ):
            offenders.append(idx)
    if offenders:
        raise AssertionError(
            "hub-spoke coordinator rank must allocate zero backbone routed-expert tensors; "
            f"found routed experts on layers {offenders}"
        )


def assert_compute_peer_owns_only_routed_experts(weights: Any) -> None:
    """Assert a hub-spoke compute peer owns only backbone routed-expert tensors."""
    forbidden = [
        name
        for name in ("embedding", "norm", "head", "vision", "draft", "steering")
        if getattr(weights, name, None) is not None
    ]
    if forbidden:
        raise AssertionError(
            f"hub-spoke compute peer must not own non-routed model components: {forbidden}"
        )
    layers = getattr(weights, "layers", ()) or ()
    if not layers:
        raise AssertionError("hub-spoke compute peer must load backbone routed-expert layers")
    for idx, layer in enumerate(layers):
        if getattr(layer, "attention", None):
            raise AssertionError(f"compute peer layer {idx} must not own attention weights")
        if getattr(layer, "residual", None):
            raise AssertionError(f"compute peer layer {idx} must not own residual/mHC weights")
        if getattr(layer, "engram", None) is not None:
            raise AssertionError(f"compute peer layer {idx} must not own Engram weights")
        exp_group = getattr(layer, "experts", None)
        if exp_group is None or getattr(exp_group, "experts", None) is None:
            raise AssertionError(f"compute peer layer {idx} is missing routed expert weights")
        for attr in ("router", "correction", "shared", "vision_correction"):
            if getattr(exp_group, attr, None) is not None:
                raise AssertionError(
                    f"compute peer layer {idx} must not own non-routed expert field {attr!r}"
                )


def extract_roce_descriptor(transport: Any) -> dict[str, Any] | None:
    """Extract a serializable RoCE descriptor from a hub-spoke runtime if available."""
    if transport is None:
        return None
    for method_name in ("roce_spec", "native_description"):
        fn = getattr(transport, method_name, None)
        if callable(fn):
            desc = fn()
            if desc is not None:
                return dict(desc)
    return None


@dataclass(frozen=True)
class HubSpokeGraphEntry:
    """Exact 1-to-1 MoE graph name, signature geometry, and CED layer schedule."""

    name: str
    kind: str
    batch_rows: int
    token_capacity: int
    packed_tokens: int
    draft_tokens: int | None
    enabled: bool | None
    encoder_only: bool
    layer_ranges: tuple[tuple[int, int], ...]
    stage_capacities: tuple[int, ...]
    ping_pong_halves: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("graph name must be non-empty")
        if not self.layer_ranges or len(self.layer_ranges) != len(self.stage_capacities):
            raise ValueError("layer_ranges and stage_capacities must be non-empty and equal length")
        if not self.ping_pong_halves:
            object.__setattr__(self, "ping_pong_halves", (False,) * len(self.layer_ranges))
        elif len(self.ping_pong_halves) != len(self.layer_ranges):
            raise ValueError("ping_pong_halves must match layer_ranges length when specified")
        for (start, end), cap, pp in zip(
            self.layer_ranges, self.stage_capacities, self.ping_pong_halves, strict=True
        ):
            if start < 0 or end <= start:
                raise ValueError(f"invalid layer range ({start}, {end}) for graph {self.name!r}")
            if cap < 1:
                raise ValueError(f"invalid stage capacity {cap} for graph {self.name!r}")
            if pp and (cap < 512 or cap % 256 != 0):
                raise ValueError(
                    f"ping-pong stage capacity {cap} for graph {self.name!r} must be >= 512 and divisible by 256"
                )

    def peer_stage_capacities(self) -> tuple[int, ...]:
        """Return per-stage MoE buffer capacity executed on compute peers."""
        return tuple(
            cap // 2 if pp else cap
            for cap, pp in zip(self.stage_capacities, self.ping_pong_halves, strict=True)
        )


def resolve_hub_spoke_prefill_ping_pong_min_cap(quant_format: str | None = None) -> int:
    """Minimum chunk size that enables 2-microbatch ping-pong prefill halving.

    For TrellisMX on unified-memory peers, halving a <=8192 chunk doubles
    routed-expert weight reads per layer and regresses prefill throughput, so
    default to 16384.
    """
    return 16384 if str(quant_format or "").lower() == "trellismx" else 512


def hub_spoke_prefill_ping_pong_eligible(
    capacity: int, *, batch_rows: int = 1, kind: str = "prefill", min_capacity: int = 512
) -> bool:
    """Return True when a hub-spoke prefill stage uses 2-microbatch ping-pong overlap."""
    return (
        kind in ("prefill", "terminal_prefill", "scored_prefill")
        and int(batch_rows) == 1
        and int(capacity) >= max(512, int(min_capacity))
        and int(capacity) % 256 == 0
    )


def build_hub_spoke_graph_schedule(
    *,
    prefill_capacities: Sequence[int],
    batch_capacities: Sequence[int],
    terminal_capacities: Sequence[int] = (),
    scored_capacities: Sequence[int] = (),
    packed_prefill_shapes: Sequence[tuple[int, int, int]] = (),
    speculative_shapes: Sequence[tuple[int, int]] = (),
    packed_speculative_shapes: Sequence[tuple[int, int]] = (),
    speculative_widths: Sequence[int] = (1,),
    draft_tokens: int = 0,
    dspark: bool = False,
    mtp_only: bool = False,
    is_dfly2: bool = False,
    prompt_logprobs: bool = False,
    copy_drafting: bool = False,
    copy_draft_widths: Sequence[int] = (),
    packed_proposal_depth_fn: Callable[[int, int, int], int] | None = None,
    num_layers: int = DEEPSEEK41_NUM_LAYERS,
    decoder_start: int = DEEPSEEK41_DECODER_START,
    sliding_window: int = DEEPSEEK41_SLIDING_WINDOW,
    prefill_ping_pong: bool = False,
    ping_pong_min_capacity: int = 512,
) -> tuple[HubSpokeGraphEntry, ...]:
    """Generate the exact MoE-calling graph catalog shared by Coordinator and Compute Peers.

    Mirrors ``bootstrap.py`` graph naming and ``decoder.py`` ``PreparedDecoderSuffix`` rules:
    - ``prefill*`` encoder-only splits run layers ``0..decoder_start`` at ``capacity``.
    - ``terminal_prefill*`` (``batch == 1, capacity > sliding_window``) runs
      ``0..decoder_start @ capacity`` + ``decoder_start..num_layers @ sliding_window``.
    - ``packed-terminal-prefill-b{B}-w{W}-p{P}*`` packs the decoder suffix when
      ``B > 1 and W > sliding_window`` (``0..decoder_start @ P`` +
      ``decoder_start..num_layers @ B * sliding_window``), and runs ``0..num_layers @ P``
      when ``W <= sliding_window``.
    - ``scored_prefill*``, ``decode*``, ``speculative*``, ``packed-speculative*``, and
      ``copy-speculative*`` run all layers ``0..num_layers`` at their token capacity.
    """
    terminal_set = frozenset(int(c) for c in terminal_capacities)
    modes = (True,) if mtp_only else ((True, False) if dspark else (False,))
    entries: list[HubSpokeGraphEntry] = []

    def _pp_flags(kind: str, batch_rows: int, caps: tuple[int, ...]) -> tuple[bool, ...]:
        if not prefill_ping_pong:
            return (False,) * len(caps)
        return tuple(
            hub_spoke_prefill_ping_pong_eligible(
                c, batch_rows=batch_rows, kind=kind, min_capacity=ping_pong_min_capacity
            )
            for c in caps
        )

    for enabled in modes:
        suffix = "-no-mtp" if dspark and not enabled else ""
        for capacity in reversed(tuple(int(c) for c in prefill_capacities)):
            if capacity in terminal_set:
                entries.append(
                    HubSpokeGraphEntry(
                        name=f"prefill{capacity}{suffix}",
                        kind="prefill",
                        batch_rows=1,
                        token_capacity=capacity,
                        packed_tokens=0,
                        draft_tokens=None,
                        enabled=enabled,
                        encoder_only=True,
                        layer_ranges=((0, decoder_start),),
                        stage_capacities=(capacity,),
                        ping_pong_halves=_pp_flags("prefill", 1, (capacity,)),
                    )
                )
                if capacity > sliding_window:
                    term_ranges = ((0, decoder_start), (decoder_start, num_layers))
                    term_caps = (capacity, sliding_window)
                else:
                    term_ranges = ((0, num_layers),)
                    term_caps = (capacity,)
                entries.append(
                    HubSpokeGraphEntry(
                        name=f"terminal_prefill{capacity}{suffix}",
                        kind="terminal_prefill",
                        batch_rows=1,
                        token_capacity=capacity,
                        packed_tokens=0,
                        draft_tokens=None,
                        enabled=enabled,
                        encoder_only=False,
                        layer_ranges=term_ranges,
                        stage_capacities=term_caps,
                        ping_pong_halves=_pp_flags("terminal_prefill", 1, term_caps),
                    )
                )
            else:
                entries.append(
                    HubSpokeGraphEntry(
                        name=f"prefill{capacity}{suffix}",
                        kind="prefill",
                        batch_rows=1,
                        token_capacity=capacity,
                        packed_tokens=0,
                        draft_tokens=None,
                        enabled=enabled,
                        encoder_only=False,
                        layer_ranges=((0, num_layers),),
                        stage_capacities=(capacity,),
                        ping_pong_halves=_pp_flags("prefill", 1, (capacity,)),
                    )
                )
        if prompt_logprobs:
            for capacity in reversed(tuple(int(c) for c in scored_capacities)):
                entries.append(
                    HubSpokeGraphEntry(
                        name=f"scored_prefill{capacity}{suffix}",
                        kind="scored_prefill",
                        batch_rows=1,
                        token_capacity=capacity,
                        packed_tokens=0,
                        draft_tokens=None,
                        enabled=enabled,
                        encoder_only=False,
                        layer_ranges=((0, num_layers),),
                        stage_capacities=(capacity,),
                        ping_pong_halves=_pp_flags("scored_prefill", 1, (capacity,)),
                    )
                )
        if not enabled:
            for capacity in tuple(int(c) for c in batch_capacities):
                entries.append(
                    HubSpokeGraphEntry(
                        name=f"decode{capacity}",
                        kind="decode",
                        batch_rows=capacity,
                        token_capacity=1,
                        packed_tokens=0,
                        draft_tokens=None,
                        enabled=enabled,
                        encoder_only=False,
                        layer_ranges=((0, num_layers),),
                        stage_capacities=(capacity,),
                    )
                )
        for batch_rows, req_tokens, packed_tokens in packed_prefill_shapes:
            b = int(batch_rows)
            w = int(req_tokens)
            p = int(packed_tokens)
            if b > 1 and w > sliding_window:
                ranges = ((0, decoder_start), (decoder_start, num_layers))
                caps = (p, b * sliding_window)
            else:
                ranges = ((0, num_layers),)
                caps = (p,)
            entries.append(
                HubSpokeGraphEntry(
                    name=f"packed-terminal-prefill-b{b}-w{w}-p{p}{suffix}",
                    kind="terminal_prefill",
                    batch_rows=b,
                    token_capacity=w,
                    packed_tokens=p,
                    draft_tokens=None,
                    enabled=enabled,
                    encoder_only=False,
                    layer_ranges=ranges,
                    stage_capacities=caps,
                )
            )

    if dspark:
        for batch, _width in reversed(tuple(speculative_shapes)):
            b = int(batch)
            entries.append(
                HubSpokeGraphEntry(
                    name=f"speculative{b}x1",
                    kind="speculative",
                    batch_rows=b,
                    token_capacity=1,
                    packed_tokens=b,
                    draft_tokens=0,
                    enabled=True,
                    encoder_only=False,
                    layer_ranges=((0, num_layers),),
                    stage_capacities=(b,),
                )
            )
        if packed_speculative_shapes:
            logical_width = max(int(w) for w in speculative_widths)
            for batch, packed_tokens in sorted(
                packed_speculative_shapes,
                key=lambda shape: (shape[1], shape[0]),
                reverse=True,
            ):
                b = int(batch)
                p = int(packed_tokens)
                if is_dfly2:
                    eff_drafts = int(draft_tokens)
                elif packed_proposal_depth_fn is not None:
                    eff_drafts = int(packed_proposal_depth_fn(b, p, int(draft_tokens)))
                else:
                    eff_drafts = min(int(draft_tokens), p - 1)
                entries.append(
                    HubSpokeGraphEntry(
                        name=f"packed-speculative{b}x{logical_width}-drafts{eff_drafts}-tokens{p}",
                        kind="speculative",
                        batch_rows=b,
                        token_capacity=logical_width,
                        packed_tokens=p,
                        draft_tokens=eff_drafts,
                        enabled=True,
                        encoder_only=False,
                        layer_ranges=((0, num_layers),),
                        stage_capacities=(p,),
                    )
                )
        if copy_drafting:
            for copy_width in sorted((int(w) for w in copy_draft_widths), reverse=True):
                entries.append(
                    HubSpokeGraphEntry(
                        name=f"copy-speculative1x{copy_width}",
                        kind="speculative",
                        batch_rows=1,
                        token_capacity=copy_width,
                        packed_tokens=copy_width,
                        draft_tokens=copy_width - 1,
                        enabled=True,
                        encoder_only=False,
                        layer_ranges=((0, num_layers),),
                        stage_capacities=(copy_width,),
                    )
                )

    return tuple(entries)


def verify_hub_spoke_graph_names(
    coordinator_graph_names: Sequence[str],
    peer_graph_names: Sequence[str],
) -> None:
    """Assert exact 1-to-1 graph name parity between Coordinator MoE graphs and Compute Peer graphs."""
    coord_set = set(coordinator_graph_names)
    peer_set = set(peer_graph_names)
    if coord_set != peer_set:
        missing_on_peer = sorted(coord_set - peer_set)
        extra_on_peer = sorted(peer_set - coord_set)
        raise ValueError(
            "hub-spoke graph name mismatch between coordinator and compute peer: "
            f"missing_on_peer={missing_on_peer}, extra_on_peer={extra_on_peer}"
        )


def verify_ced_schedule_match(
    coordinator_specs: Sequence[PeerGraphSpec],
    peer_specs: Sequence[PeerGraphSpec],
) -> None:
    """Assert exact ``(family, layer_idx, token_capacity)`` rendezvous parity."""
    coord_sched = tuple(spec.layer_schedule() for spec in coordinator_specs)
    peer_sched = tuple(spec.layer_schedule() for spec in peer_specs)
    if coord_sched != peer_sched:
        raise ValueError(
            f"CED rendezvous schedule mismatch between coordinator and peer: "
            f"coordinator families={[s.family for s in coordinator_specs]} vs "
            f"peer families={[s.family for s in peer_specs]}"
        )


def build_hub_spoke_rank_assignments(
    coordinator_config: Any,
    peer_config: Any,
    policy: DeepSeek41AfdPolicy,
    *,
    devices: Sequence[int],
    hosts: Sequence[str] | None = None,
    coordinator_prepare: Callable[..., Any],
    peer_prepare: Callable[..., Any],
) -> dict[int, tuple[Any, Callable[..., Any]]]:
    """Build per-rank ``(config, prepare_fn)`` assignments for heterogeneous preparation.

    Separates physical world (``1 + expert_tp``), coordinator dense TP (``1``),
    and compute-peer expert TP (``expert_tp``), matching Ignition's
    ``HostRendezvous.prepare(..., rank_assignments=...)`` contract.
    """
    world = policy.topology.physical_world
    device_tuple = tuple(devices)
    if len(device_tuple) != world:
        raise ValueError(
            f"hub-spoke rank assignments require {world} devices "
            f"(1 coordinator + {policy.topology.expert_tp} peers), got {len(device_tuple)}"
        )
    host_tuple = None if hosts is None else tuple(hosts)
    if host_tuple is not None and len(host_tuple) != world:
        raise ValueError(f"hosts length ({len(host_tuple)}) must match physical_world ({world})")

    assignments: dict[int, tuple[Any, Callable[..., Any]]] = {}
    for rank in range(world):
        rank_host = None if host_tuple is None else (host_tuple[rank],)
        if policy.topology.is_coordinator(rank):
            cfg = replace(
                coordinator_config,
                devices=(device_tuple[rank],),
                hosts=rank_host,
                hub_spoke_role=RANK_ROLE_COORDINATOR,
                hub_spoke_rank=rank,
                hub_spoke_expert_tp=policy.topology.expert_tp,
                physical_world_size=world,
            )
            assignments[rank] = (cfg, coordinator_prepare)
        else:
            expert_rank = policy.topology.expert_rank(rank)
            cfg = replace(
                peer_config,
                devices=(device_tuple[rank],),
                hosts=rank_host,
                hub_spoke_role=RANK_ROLE_COMPUTE_PEER,
                hub_spoke_rank=rank,
                hub_spoke_expert_rank=expert_rank,
                hub_spoke_expert_tp=policy.topology.expert_tp,
                physical_world_size=world,
            )
            assignments[rank] = (cfg, peer_prepare)
    return assignments


def _validate_race_candidates(candidates: Mapping[str, Any], allowed_arms: tuple[str, ...]) -> None:
    if not candidates:
        raise ValueError("candidates must be non-empty")
    arm_names = set(candidates.keys())
    if not arm_names.issubset(allowed_arms):
        unexpected = sorted(arm_names - set(allowed_arms))
        raise ValueError(
            f"unsupported schedule arm(s) {unexpected!r}; allowed: {allowed_arms}"
        )
    for name, candidate in candidates.items():
        if not callable(getattr(candidate, "identity", None)) or not callable(
            getattr(candidate, "prepared_call", None)
        ):
            raise TypeError(
                f"composition candidate {name!r} must implement Ignition's "
                "PreparedComposition contract (identity() and prepared_call())"
            )
        call = candidate.prepared_call()
        if getattr(call, "validate", None) is None or not getattr(call, "benchmark_producers", ()):
            raise ValueError(
                f"composition candidate {name!r} requires representative benchmark_producers and validate"
            )


def _run_composition_race(
    candidates: Mapping[str, Any],
    *,
    allowed_arms: tuple[str, ...],
    operation: str,
    session: Any,
    coordinator: Any,
    cache_policy: str,
    geometry: Any,
    numerics: Any,
    workload: Any,
    default: str,
    race_session: Any = None,
) -> str:
    if cache_policy not in ALLOWED_CACHE_POLICIES:
        raise ValueError(
            f"unsupported cache_policy {cache_policy!r}; allowed: {ALLOWED_CACHE_POLICIES}"
        )
    _validate_race_candidates(candidates, allowed_arms)
    fallback = default if default in candidates else next(iter(candidates))
    if cache_policy == "off" or not getattr(session, "autotune", True) or len(candidates) == 1:
        return fallback
    from ignition.preparation.composition_tuning import race_compositions

    selected = race_compositions(
        candidates,
        operation=operation,
        geometry=geometry,
        numerics=numerics,
        workload=workload,
        default=fallback,
        session=session,
        coordinator=coordinator,
        cache_policy=cache_policy,
        race_session=race_session,
    )
    if not isinstance(selected, Mapping) or "implementation" not in selected:
        raise ValueError(
            f"race_compositions({operation!r}) must return a mapping containing 'implementation', "
            f"got {selected!r}"
        )
    winner = selected["implementation"]
    if winner not in candidates:
        raise ValueError(
            f"race_compositions({operation!r}) selected unknown implementation {winner!r}; "
            f"expected one of {sorted(candidates)}"
        )
    return str(winner)


def select_afd_prefill_schedule(
    candidates: Mapping[str, Any],
    *,
    session: Any,
    coordinator: Any,
    cache_policy: str,
    geometry: Any,
    numerics: Any,
    workload: Any,
    default: str = "two_stream_overlap",
    race_session: Any = None,
) -> str:
    """Race prepared hub-spoke prefill overlap compositions via Ignition's ``race_compositions``."""
    return _run_composition_race(
        candidates,
        allowed_arms=ALLOWED_PREFILL_OVERLAP_ARMS,
        operation="deepseek41.hub_spoke_prefill_overlap",
        session=session,
        coordinator=coordinator,
        cache_policy=cache_policy,
        geometry=geometry,
        numerics=numerics,
        workload=workload,
        default=default,
        race_session=race_session,
    )


def select_afd_decode_verify_schedule(
    candidates: Mapping[str, Any],
    *,
    session: Any,
    coordinator: Any,
    cache_policy: str,
    geometry: Any,
    numerics: Any,
    workload: Any,
    default: str | None = None,
    cold_l2: bool = True,
    holdout_verified: bool = True,
    reference_validated: bool = True,
    race_session: Any = None,
) -> str:
    """Race decode/verify overlap compositions via Ignition's ``race_compositions``.

    Accepts either the legacy three-arm set
    ``("serial", "shared_expert_overlap", "shared_expert_l2_prefetch")`` or the
    split-phase hub-spoke arm pair ``("serial", "shared_overlaps_afd_roundtrip")``.
    When ``default`` is omitted, defaults to ``"shared_overlaps_afd_roundtrip"``
    if present in ``candidates``, otherwise ``"serial"``.
    """
    arm_names = set(candidates.keys())
    has_legacy_three = set(REQUIRED_DECODE_VERIFY_OVERLAP_ARMS).issubset(arm_names)
    has_split_pair = set(SPLIT_PHASE_DECODE_VERIFY_ARMS).issubset(arm_names)
    if cache_policy != "off" and not (has_legacy_three or has_split_pair):
        missing = sorted(set(REQUIRED_DECODE_VERIFY_OVERLAP_ARMS) - arm_names)
        raise ValueError(
            "decode/verify overlap race requires either all three legacy arms "
            f"{REQUIRED_DECODE_VERIFY_OVERLAP_ARMS!r} or split-phase pair "
            f"{SPLIT_PHASE_DECODE_VERIFY_ARMS!r}; missing {missing!r}"
        )
    resolved_default = (
        default
        if default is not None
        else ("shared_overlaps_afd_roundtrip" if "shared_overlaps_afd_roundtrip" in candidates else "serial")
    )
    race_numerics = {**dict(numerics), "reference_validated": bool(reference_validated)}
    race_workload = {
        **dict(workload),
        "cold_l2": bool(cold_l2),
        "holdout_verified": bool(holdout_verified),
    }
    return _run_composition_race(
        candidates,
        allowed_arms=ALLOWED_DECODE_VERIFY_OVERLAP_ARMS,
        operation="deepseek41.hub_spoke_decode_verify_overlap",
        session=session,
        coordinator=coordinator,
        cache_policy=cache_policy,
        geometry=geometry,
        numerics=race_numerics,
        workload=race_workload,
        default=resolved_default,
        race_session=race_session,
    )


@dataclass(frozen=True)
class DeploymentEntry:
    """One co-packaged deployment record sharing a single prepared checkpoint."""

    deployment_id: str
    topology: str
    world: int
    peer_group_size: int
    rank_architectures: tuple[tuple[int, int], ...]
    engram_owner_ranks: tuple[int, ...]
    roce_shape: str
    roce_proxy_abi: int
    image_concurrency: int
    speculative_method: str | None = "dspark"

    def __post_init__(self) -> None:
        validate_deployment_id(self.deployment_id)
        if self.image_concurrency < 1:
            raise ValueError(
                f"deployment {self.deployment_id!r} requires image_concurrency >= 1, "
                f"got {self.image_concurrency}"
            )

    def cluster_metadata(self, export_id: str) -> dict[str, Any]:
        """Emit Core v2 ``Cluster`` fields only (Engram ownership lives on ``Engram``)."""
        if self.topology == "TOPOLOGY_HUB_SPOKE":
            roles = (RANK_ROLE_COORDINATOR, *(RANK_ROLE_COMPUTE_PEER,) * self.peer_group_size)
        else:
            roles = ()
        meta: dict[str, Any] = {
            "topology": self.topology,
            "world": self.world,
            "peer_group_size": self.peer_group_size,
            "export_id": export_id,
        }
        if roles:
            meta["rank_roles"] = roles
        return meta

    def engram_metadata(self) -> dict[str, Any]:
        """Emit Core v2 ``Engram.owner_ranks`` metadata."""
        return {"owner_ranks": list(self.engram_owner_ranks)}


@dataclass(frozen=True)
class DualDeploymentPlan:
    """Co-packaged hub-and-spoke and symmetric TP2 deployments for one checkpoint."""

    checkpoint_id: str
    checkpoint_revision: str
    deployments: tuple[DeploymentEntry, DeploymentEntry]

    def select(self, deployment_id: str) -> DeploymentEntry:
        """Select a co-packaged deployment by bare identifier."""
        validate_deployment_id(deployment_id)
        for entry in self.deployments:
            if entry.deployment_id == deployment_id:
                return entry
        raise KeyError(
            f"deployment {deployment_id!r} is absent from plan; available: "
            f"{[d.deployment_id for d in self.deployments]}"
        )


def plan_dual_deployment(
    *,
    checkpoint_id: str,
    checkpoint_revision: str,
    afd_policy: DeepSeek41AfdPolicy,
    tp2_arch: tuple[int, int] = (12, 1),
    tp2_image_concurrency: int | None = None,
    afd_deployment_id: str = DEFAULT_AFD_DEPLOYMENT_ID,
    tp2_deployment_id: str = DEFAULT_TP2_DEPLOYMENT_ID,
) -> DualDeploymentPlan:
    """Describe co-packaged hub-and-spoke and symmetric TP2 deployments sharing one checkpoint."""
    if not checkpoint_id or not checkpoint_revision:
        raise ValueError("checkpoint_id and checkpoint_revision must be non-empty")
    validate_deployment_id(afd_deployment_id, "afd_deployment_id")
    validate_deployment_id(tp2_deployment_id, "tp2_deployment_id")
    if afd_deployment_id == tp2_deployment_id:
        raise ValueError("co-packaged deployment IDs must be distinct")
    tp2_slots = afd_policy.image_concurrency if tp2_image_concurrency is None else tp2_image_concurrency
    if afd_policy.image_concurrency < 1 or tp2_slots < 1:
        raise ValueError("image_concurrency must be >= 1 for both deployments")
    validate_afd_capability(
        topology_kind="tensor_parallel",
        quant_format=afd_policy.quant_format,
        speculative_method=afd_policy.speculative_method,
        draft_tokens=afd_policy.draft_tokens,
        vision_enabled=True,
        image_concurrency=tp2_slots,
        world_size=2,
        expert_tp=2,
        device_arch=tp2_arch,
    )
    afd_entry = DeploymentEntry(
        deployment_id=afd_deployment_id,
        topology="TOPOLOGY_HUB_SPOKE",
        world=afd_policy.topology.physical_world,
        peer_group_size=afd_policy.topology.expert_tp,
        rank_architectures=afd_policy.rank_architectures,
        engram_owner_ranks=afd_policy.topology.engram_owner_ranks,
        roce_shape="star",
        roce_proxy_abi=16,
        image_concurrency=afd_policy.image_concurrency,
        speculative_method=afd_policy.speculative_method,
    )
    tp2_entry = DeploymentEntry(
        deployment_id=tp2_deployment_id,
        topology="TOPOLOGY_TENSOR_PARALLEL",
        world=2,
        peer_group_size=0,
        rank_architectures=(tuple(tp2_arch), tuple(tp2_arch)),
        engram_owner_ranks=(0, 1),
        roce_shape="mesh",
        roce_proxy_abi=16,
        image_concurrency=tp2_slots,
        speculative_method=afd_policy.speculative_method,
    )
    return DualDeploymentPlan(
        checkpoint_id=checkpoint_id,
        checkpoint_revision=checkpoint_revision,
        deployments=(afd_entry, tp2_entry),
    )


__all__ = [
    "ALLOWED_CACHE_POLICIES",
    "ALLOWED_DECODE_VERIFY_OVERLAP_ARMS",
    "ALLOWED_PREFILL_OVERLAP_ARMS",
    "CAPABILITY_MATRIX",
    "CLUSTER_TOPOLOGY_HUB_SPOKE",
    "CLUSTER_TOPOLOGY_TENSOR_PARALLEL",
    "CLUSTER_TOPOLOGY_UNSPECIFIED",
    "DEEPSEEK41_DECODER_START",
    "DEEPSEEK41_HADAMARD_BLOCK",
    "DEEPSEEK41_MODEL_FAMILY",
    "DEEPSEEK41_MOE_INTERMEDIATE",
    "DEEPSEEK41_NUM_LAYERS",
    "DEEPSEEK41_SLIDING_WINDOW",
    "DEFAULT_AFD_DEPLOYMENT_ID",
    "DEFAULT_TP2_DEPLOYMENT_ID",
    "DeploymentEntry",
    "DeepSeek41AfdPolicy",
    "DualDeploymentPlan",
    "HubSpokeGraphEntry",
    "HubSpokeScatterGatherTransport",
    "HubSpokeTopology",
    "HubSpokeWeightOwnership",
    "MAX_CLUSTER_WORLD",
    "PeerGraphSpec",
    "PreparedRemoteRoutedExperts",
    "RANK_ROLE_COMPUTE_PEER",
    "RANK_ROLE_COORDINATOR",
    "RANK_ROLE_UNSPECIFIED",
    "REQUIRED_CED_GRAPH_FAMILIES",
    "REQUIRED_CED_PREFILL_FAMILIES",
    "REQUIRED_DECODE_VERIFY_OVERLAP_ARMS",
    "SPLIT_PHASE_DECODE_VERIFY_ARMS",
    "ReferenceHubSpokeTransport",
    "RemoteMoeEvent",
    "SUPPORTED_EP_BIT_WIDTHS",
    "assert_compute_peer_owns_only_routed_experts",
    "assert_coordinator_has_no_routed_experts",
    "build_hub_spoke_graph_schedule",
    "build_hub_spoke_rank_assignments",
    "build_peer_ced_catalog",
    "extract_roce_descriptor",
    "hub_spoke_prefill_ping_pong_eligible",
    "resolve_hub_spoke_prefill_ping_pong_min_cap",
    "is_w4a16_ep_plan_qualified",
    "plan_dual_deployment",
    "role_weight_plan",
    "run_peer_moe_step",
    "select_afd_decode_verify_schedule",
    "select_afd_prefill_schedule",
    "supports_expert_parallel",
    "validate_afd_capability",
    "validate_deployment_id",
    "validate_runtime_core_proto_bindings",
    "verify_ced_schedule_match",
    "verify_hub_spoke_graph_names",
]
