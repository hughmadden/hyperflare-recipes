# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python specifications, bounds, and byte-size estimators for runtime overlays.

Kept free of ``torch`` and ``triton`` imports so CLI parameter validation and
memory planning run without initializing CUDA or PyTorch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from types import MappingProxyType

from hyperflare_recipes.components.parallel import TensorParallelShard

# ---------------------------------------------------------------------------
# LoRA overlay constants and geometry
# ---------------------------------------------------------------------------

LORA_SLOT_PARAMETER = "lora_slot"
LORA_SCALE_PARAMETER = "lora_scale"
LORA_SLOTS_BUFFER = "lora_slots"
LORA_SCALES_BUFFER = "lora_scales"
SPAN_LORA_SLOT_PARAMETER = "span_lora_slot"
SPAN_LORA_SCALE_PARAMETER = "span_lora_scale"
SPAN_LORA_SLOTS_BUFFER = "span_lora_slots"
SPAN_LORA_SCALES_BUFFER = "span_lora_scales"
LORA_INPUT_NAMES: tuple[str, ...] = (
    LORA_SLOTS_BUFFER,
    LORA_SCALES_BUFFER,
    SPAN_LORA_SLOTS_BUFFER,
    SPAN_LORA_SCALES_BUFFER,
)

LORA_SLOT_DEFAULT = -1.0
LORA_SCALE_DEFAULT = 0.0
LORA_SCALE_MIN = -4.0
LORA_SCALE_MAX = 4.0

LORA_RANK_ALIGNMENT = 8
LORA_MAX_RANK_LIMIT = 128

PROJ_WQ_A = 0
PROJ_WKV = 1
PROJ_WQ_B = 2
PROJ_WO_A = 3
PROJ_WO_B = 4
PROJ_SHARED_W1 = 5
PROJ_SHARED_W3 = 6
PROJ_SHARED_W2 = 7
LORA_PROJECTION_COUNT = 8

LORA_PROJECTION_NAMES: tuple[str, ...] = (
    "wq_a",
    "wkv",
    "wq_b",
    "wo_a",
    "wo_b",
    "shared_w1",
    "shared_w3",
    "shared_w2",
)

PEFT_SUFFIX_TO_PROJ: Mapping[str, int] = MappingProxyType({
    "attn.linears.wq_a": PROJ_WQ_A,
    "self_attn.q_a_proj": PROJ_WQ_A,
    "attn.wq_a": PROJ_WQ_A,
    "attn.linears.wkv": PROJ_WKV,
    "self_attn.kv_a_proj_with_mqa": PROJ_WKV,
    "attn.wkv": PROJ_WKV,
    "attn.linears.wq_b": PROJ_WQ_B,
    "self_attn.q_b_proj": PROJ_WQ_B,
    "attn.wq_b": PROJ_WQ_B,
    "attn.linears.wo_a": PROJ_WO_A,
    "self_attn.o_a_proj": PROJ_WO_A,
    "attn.wo_a": PROJ_WO_A,
    "attn.linears.wo_b": PROJ_WO_B,
    "self_attn.o_b_proj": PROJ_WO_B,
    "self_attn.o_proj": PROJ_WO_B,
    "attn.wo_b": PROJ_WO_B,
    "ffn.shared_experts.w1": PROJ_SHARED_W1,
    "ffn.shared_experts.gate_proj": PROJ_SHARED_W1,
    "mlp.shared_experts.gate_proj": PROJ_SHARED_W1,
    "mlp.shared_experts.w1": PROJ_SHARED_W1,
    "ffn.shared_experts.w3": PROJ_SHARED_W3,
    "ffn.shared_experts.up_proj": PROJ_SHARED_W3,
    "mlp.shared_experts.up_proj": PROJ_SHARED_W3,
    "mlp.shared_experts.w3": PROJ_SHARED_W3,
    "ffn.shared_experts.w2": PROJ_SHARED_W2,
    "ffn.shared_experts.down_proj": PROJ_SHARED_W2,
    "mlp.shared_experts.down_proj": PROJ_SHARED_W2,
    "mlp.shared_experts.w2": PROJ_SHARED_W2,
})

_DEFAULT_HIDDEN_SIZE = 5120
_DEFAULT_Q_LORA_RANK = 1280
_DEFAULT_KV_DIM = 512
_DEFAULT_NUM_HEADS = 64
_DEFAULT_HEAD_DIM = 512
_DEFAULT_O_GROUPS = 8
_DEFAULT_O_LORA_RANK = 1024
_DEFAULT_SHARED_INTERMEDIATE = 2304
_DEFAULT_NUM_LAYERS = 40
_DEFAULT_NUM_ROUTED_EXPERTS = 384

_LAYER_RANGE_RE = re.compile(r"^\s*([0-9]+)(?:\s*-\s*([0-9]+))?\s*$")

# ---------------------------------------------------------------------------
# Per-token untrusted-span interval constants
# ---------------------------------------------------------------------------

MAX_UNTRUSTED_SPANS = 64
UNTRUSTED_ACTIVE_BUFFER = "obs_untrusted_active"
UNTRUSTED_SPAN_COUNTS_BUFFER = "obs_untrusted_span_counts"
UNTRUSTED_SPANS_BUFFER = "obs_untrusted_spans"
UNTRUSTED_SPANS_BUFFER_NAMES: tuple[str, ...] = (
    UNTRUSTED_ACTIVE_BUFFER,
    UNTRUSTED_SPAN_COUNTS_BUFFER,
    UNTRUSTED_SPANS_BUFFER,
)

# ---------------------------------------------------------------------------
# Dynamic 4-stream steering constants
# ---------------------------------------------------------------------------

MAX_DYNAMIC_ABLATE = 16
DYNAMIC_STEERING_STREAMS = 4
BOS_SINK_RMS_THRESHOLD = 10.0
BOS_SINK_MEAN_SQ_THRESHOLD = BOS_SINK_RMS_THRESHOLD * BOS_SINK_RMS_THRESHOLD
DYNAMIC_STEERING_RMS_EPS = 1e-6

STEER_PROFILE_PARAMETER = "steer_profile"
STEER_PROFILES_BUFFER = "steer_profiles"
STEER_PROFILE_DEFAULT = 0.0
STEER_PROFILE_MIN = -1.0
STEER_GLOBAL_ACTIVE_BUFFER = "obs_steer_global_active"
STEER_INPUT_NAMES: tuple[str, ...] = (STEER_PROFILES_BUFFER,)

ABLATE_FLAG_POSITIVE_ONLY = 1
ABLATE_FLAG_UNTRUSTED_ONLY = 2
ABLATE_FLAG_TRUSTED_ONLY = 4

ADD_MASK_PLAIN_BIT = 1
ADD_MASK_RMS_BIT = 2
ADD_MASK_PLAIN_UNTRUSTED_ONLY = 4
ADD_MASK_RMS_UNTRUSTED_ONLY = 8

DYNAMIC_STEERING_BUFFER_NAMES: tuple[str, ...] = (
    "obs_steer_flags",
    "obs_steer_ablate_dirs",
    "obs_steer_ablate_meta",
    "obs_steer_ablate_betas",
    "obs_steer_add_mask",
    "obs_steer_add_plain",
    "obs_steer_add_rms",
)

DYNAMIC_STEERING_MULTI_PROFILE_BUFFER_NAMES: tuple[str, ...] = (
    STEER_GLOBAL_ACTIVE_BUFFER,
    *DYNAMIC_STEERING_BUFFER_NAMES,
)

# ---------------------------------------------------------------------------
# Hot MoE router logit bias constants
# ---------------------------------------------------------------------------

ROUTER_PROFILE_PARAMETER = "router_profile"
ROUTER_PROFILES_BUFFER = "router_profiles"
ROUTER_PROFILE_DEFAULT = -1.0
ROUTER_PROFILE_MIN = -1.0
ROUTER_BIAS_ENABLE_BUFFER = "obs_router_bias_enable"
ROUTER_BIAS_ACTIVE_BUFFER = "obs_router_bias_active"
ROUTER_BIAS_TABLE_BUFFER = "obs_router_bias_table"
ROUTER_BIAS_INPUT_NAMES: tuple[str, ...] = (ROUTER_PROFILES_BUFFER,)
ROUTER_BIAS_BUFFER_NAMES: tuple[str, ...] = (
    ROUTER_BIAS_ENABLE_BUFFER,
    ROUTER_BIAS_ACTIVE_BUFFER,
    ROUTER_BIAS_TABLE_BUFFER,
)

# ---------------------------------------------------------------------------
# Lexotomy sparse logit bias constants
# ---------------------------------------------------------------------------

MAX_LEXOTOMY = 1024
LEXOTOMY_COUNT_BUFFER = "obs_lexotomy_count"
LEXOTOMY_IDS_BUFFER = "obs_lexotomy_ids"
LEXOTOMY_BIASES_BUFFER = "obs_lexotomy_biases"

# ---------------------------------------------------------------------------
# Observatory probe, patch, live tap, and residual-to-logit projection constants
# ---------------------------------------------------------------------------

OBS_NUM_LAYERS = _DEFAULT_NUM_LAYERS
OBS_HIDDEN_DIM = _DEFAULT_HIDDEN_SIZE
OBS_VOCAB_SIZE = 129280
OBS_PROBE_MAX_TOKENS = 512
OBS_LIVE_TAP_LAYERS: tuple[int, ...] = (4, 9, 14, 19, 24, 29, 34)
OBS_NUM_LIVE_TAPS = len(OBS_LIVE_TAP_LAYERS) + 1
OBS_LIVE_TAP_INDEX_BY_LAYER: Mapping[int, int] = MappingProxyType({
    layer_idx: tap_idx for tap_idx, layer_idx in enumerate(OBS_LIVE_TAP_LAYERS)
})

OBS_PATCH_MODE_NONE = 0
OBS_PATCH_MODE_ADDITIVE = 1
OBS_PATCH_MODE_RMS_MATCHED = 2
OBS_PATCH_MODE_DIRECTIONAL_ABLATE = 3

OBSERVATORY_BUFFER_NAMES: tuple[str, ...] = (
    "obs_tap_enable",
    "obs_tap_written_seq",
    "obs_tap_buf",
    "obs_probe_enable",
    "obs_probe_pos_start",
    "obs_probe_layer_mask",
    "obs_probe_capture_final",
    "obs_probe_layers",
    "obs_probe_final",
    "obs_patch_enable",
    "obs_patch_meta",
    "obs_patch_params",
    "obs_patch_vec",
    "obs_proj_enable",
    "obs_proj_in",
    "obs_proj_logits",
)


def _check_nonbool_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def parse_lora_layers(spec: str, *, num_layers: int = _DEFAULT_NUM_LAYERS) -> tuple[int, int]:
    """Parse an inclusive ``START-END`` (or single-layer ``N``) LoRA layer range."""
    if not isinstance(spec, str):
        raise TypeError(f"lora_layers must be a string, got {type(spec).__name__}")
    total_layers = _check_nonbool_int(num_layers, "num_layers")
    if total_layers < 1:
        raise ValueError("num_layers must be positive")
    match = _LAYER_RANGE_RE.match(spec)
    if match is None:
        raise ValueError(f"invalid lora_layers specification {spec!r}; expected 'START-END' or 'N'")
    start = int(match.group(1))
    end = start if match.group(2) is None else int(match.group(2))
    if start > end or start < 0 or end >= total_layers:
        raise ValueError(
            f"lora_layers range {start}-{end} must satisfy 0 <= start <= end < {total_layers}"
        )
    return start, end


@dataclass(frozen=True)
class LoraOverlayConfig:
    """Geometry and slot bounds for fixed-address GPU LoRA overlay buffers."""

    slots: int = 0
    max_rank: int = 64
    layer_start: int = 0
    layer_end: int = _DEFAULT_NUM_LAYERS - 1

    def __post_init__(self) -> None:
        slots = _check_nonbool_int(self.slots, "slots")
        max_rank = _check_nonbool_int(self.max_rank, "max_rank")
        layer_start = _check_nonbool_int(self.layer_start, "layer_start")
        layer_end = _check_nonbool_int(self.layer_end, "layer_end")
        if slots < 0:
            raise ValueError(f"lora slots must be non-negative, got {slots}")
        if max_rank < LORA_RANK_ALIGNMENT or max_rank > LORA_MAX_RANK_LIMIT or max_rank % LORA_RANK_ALIGNMENT != 0:
            raise ValueError(
                f"lora max_rank must be a multiple of {LORA_RANK_ALIGNMENT} in "
                f"[{LORA_RANK_ALIGNMENT}, {LORA_MAX_RANK_LIMIT}], got {max_rank}"
            )
        if layer_start < 0 or layer_end < layer_start:
            raise ValueError(
                f"lora layer bounds must satisfy 0 <= layer_start <= layer_end, got {layer_start}..{layer_end}"
            )

    @property
    def enabled(self) -> bool:
        return self.slots > 0

    @property
    def num_layers(self) -> int:
        return self.layer_end - self.layer_start + 1

    def contains_layer(self, layer_idx: int) -> bool:
        return self.enabled and self.layer_start <= layer_idx <= self.layer_end

    def layer_offset(self, layer_idx: int) -> int:
        if not self.contains_layer(layer_idx):
            raise ValueError(
                f"layer {layer_idx} is outside LoRA overlay range {self.layer_start}..{self.layer_end}"
            )
        return layer_idx - self.layer_start

    def estimate_device_bytes(
        self,
        *,
        world_size: int,
        row_shard_attention_layers: int = 0,
        request_capacity: int = 0,
        hidden_size: int = _DEFAULT_HIDDEN_SIZE,
        q_lora_rank: int = _DEFAULT_Q_LORA_RANK,
        kv_dim: int = _DEFAULT_KV_DIM,
        num_heads: int = _DEFAULT_NUM_HEADS,
        head_dim: int = _DEFAULT_HEAD_DIM,
        o_groups: int = _DEFAULT_O_GROUPS,
        o_lora_rank: int = _DEFAULT_O_LORA_RANK,
        shared_intermediate: int = _DEFAULT_SHARED_INTERMEDIATE,
    ) -> int:
        """Return exact per-rank persistent device bytes for all LoRA overlay buffers."""
        if not self.enabled:
            return 0
        ws = _check_nonbool_int(world_size, "world_size")
        rsa_count = _check_nonbool_int(row_shard_attention_layers, "row_shard_attention_layers")
        req_cap = _check_nonbool_int(request_capacity, "request_capacity")
        if ws < 1:
            raise ValueError(f"world_size must be positive, got {ws}")
        if rsa_count < 0:
            raise ValueError(f"row_shard_attention_layers must be non-negative, got {rsa_count}")
        if req_cap < 0:
            raise ValueError(f"request_capacity must be non-negative, got {req_cap}")

        shard0 = TensorParallelShard(0, ws)
        g_start, g_end = shard0.padded_partition(o_groups)
        local_groups = g_end - g_start
        s_start, s_end = shard0.partition(shared_intermediate, alignment=32)
        local_shared = s_end - s_start

        full_q_out = num_heads * head_dim
        group_width = full_q_out // o_groups
        local_q_out = local_groups * group_width
        local_o_in = local_groups * group_width
        local_o_mid = local_groups * o_lora_rank
        full_o_mid = o_groups * o_lora_rank

        k = self.slots
        layers = self.num_layers
        r = self.max_rank

        meta_bytes = (
            4  # lora_global_active: int32[1]
            + 2 * 4  # lora_layer_range: int32[2]
            + k * layers * LORA_PROJECTION_COUNT * 4  # lora_active_mask: int32[K, L, 8]
            + k * layers * LORA_PROJECTION_COUNT * 4  # lora_slot_peft_scale: float32[K, L, 8]
        )
        per_layer_bf16_elems = r * (
            (hidden_size + q_lora_rank)  # wq_a
            + (hidden_size + kv_dim)  # wkv
            + (q_lora_rank + local_q_out)  # wq_b
            + (local_o_in + local_o_mid)  # wo_a
            + (local_o_mid + hidden_size)  # wo_b
            + (hidden_size + local_shared)  # shared_w1
            + (hidden_size + local_shared)  # shared_w3
            + (local_shared + hidden_size)  # shared_w2
        )
        weight_bytes = k * layers * per_layer_bf16_elems * 2

        rsa_bytes = 0
        if rsa_count > 0:
            rsa_elems_per_layer = r * (
                full_q_out  # lora_wq_b_full_b
                + (full_q_out + full_o_mid)  # lora_wo_a_full_a/b
                + (full_o_mid + hidden_size)  # lora_wo_b_full_a/b
            )
            rsa_bytes = k * rsa_count * rsa_elems_per_layer * 2

        input_bytes = req_cap * 4 * 4  # lora_slots + lora_scales + span_lora_slots + span_lora_scales (FP32)
        return meta_bytes + weight_bytes + rsa_bytes + input_bytes


def estimate_untrusted_spans_bytes(request_capacity: int) -> int:
    """Return exact per-rank persistent device bytes for per-token untrusted-span buffers."""
    req_cap = _check_nonbool_int(request_capacity, "request_capacity")
    if req_cap < 1:
        raise ValueError(f"request_capacity must be positive, got {req_cap}")
    return (
        4  # obs_untrusted_active: int32[1]
        + req_cap * 4  # obs_untrusted_span_counts: int32[request_capacity]
        + req_cap * MAX_UNTRUSTED_SPANS * 2 * 4  # obs_untrusted_spans: int32[request_capacity, 64, 2]
    )


def estimate_dynamic_steering_bytes(
    *,
    num_layers: int = _DEFAULT_NUM_LAYERS,
    hidden_size: int = _DEFAULT_HIDDEN_SIZE,
    num_profiles: int = 1,
    request_capacity: int = 0,
) -> int:
    """Return exact per-rank persistent device bytes for dynamic 4-stream steering buffers."""
    layers = _check_nonbool_int(num_layers, "num_layers")
    hidden = _check_nonbool_int(hidden_size, "hidden_size")
    profiles = _check_nonbool_int(num_profiles, "num_profiles")
    req_cap = _check_nonbool_int(request_capacity, "request_capacity")
    if layers < 1 or hidden < 1 or profiles < 1:
        raise ValueError("num_layers, hidden_size, and num_profiles must be positive integers")
    if req_cap < 0:
        raise ValueError(f"request_capacity must be non-negative, got {req_cap}")
    per_profile = (
        2 * 4  # obs_steer_flags: int32[(P,) 2]
        + MAX_DYNAMIC_ABLATE * hidden * 4  # obs_steer_ablate_dirs: float32[(P,) 16, H]
        + MAX_DYNAMIC_ABLATE * 4 * 4  # obs_steer_ablate_meta: int32[(P,) 16, 4]
        + MAX_DYNAMIC_ABLATE * DYNAMIC_STEERING_STREAMS * 4  # obs_steer_ablate_betas: float32[(P,) 16, 4]
        + layers * 4  # obs_steer_add_mask: int32[(P,) L]
        + layers * DYNAMIC_STEERING_STREAMS * hidden * 4  # obs_steer_add_plain: float32[(P,) L, 4, H]
        + layers * DYNAMIC_STEERING_STREAMS * hidden * 4  # obs_steer_add_rms: float32[(P,) L, 4, H]
    )
    global_active_bytes = 4 if profiles > 1 else 0  # obs_steer_global_active: int32[1]
    input_bytes = req_cap * 4  # steer_profiles: float32[request_capacity]
    return global_active_bytes + profiles * per_profile + input_bytes


def estimate_router_bias_bytes(
    num_profiles: int,
    *,
    num_layers: int = _DEFAULT_NUM_LAYERS,
    num_experts: int = _DEFAULT_NUM_ROUTED_EXPERTS,
    request_capacity: int = 0,
) -> int:
    """Return exact per-rank persistent device bytes for hot MoE router logit bias buffers."""
    profiles = _check_nonbool_int(num_profiles, "num_profiles")
    layers = _check_nonbool_int(num_layers, "num_layers")
    experts = _check_nonbool_int(num_experts, "num_experts")
    req_cap = _check_nonbool_int(request_capacity, "request_capacity")
    if profiles < 0:
        raise ValueError(f"num_profiles must be non-negative, got {profiles}")
    if profiles == 0:
        return 0
    if layers < 1 or experts < 1:
        raise ValueError("num_layers and num_experts must be positive integers")
    if req_cap < 0:
        raise ValueError(f"request_capacity must be non-negative, got {req_cap}")
    return (
        4  # obs_router_bias_enable: int32[1]
        + profiles * layers * 4  # obs_router_bias_active: int32[P, L]
        + profiles * layers * experts * 2  # obs_router_bias_table: bfloat16[P, L, E]
        + req_cap * 4  # router_profiles: float32[request_capacity]
    )


def estimate_lexotomy_bytes() -> int:
    """Return exact per-rank persistent device bytes for Lexotomy buffers."""
    return 4 + MAX_LEXOTOMY * 4 + MAX_LEXOTOMY * 4


def estimate_observatory_bytes(
    request_capacity: int,
    *,
    num_layers: int = OBS_NUM_LAYERS,
    hidden_size: int = OBS_HIDDEN_DIM,
    vocab_size: int = OBS_VOCAB_SIZE,
    probe_max_tokens: int = OBS_PROBE_MAX_TOKENS,
) -> int:
    """Return exact per-rank persistent device bytes for all observatory buffers."""
    req_cap = _check_nonbool_int(request_capacity, "request_capacity")
    layers = _check_nonbool_int(num_layers, "num_layers")
    hidden = _check_nonbool_int(hidden_size, "hidden_size")
    vocab = _check_nonbool_int(vocab_size, "vocab_size")
    max_toks = _check_nonbool_int(probe_max_tokens, "probe_max_tokens")
    if req_cap < 1 or layers < 1 or hidden < 1 or vocab < 1 or max_toks < 1:
        raise ValueError(
            "observatory geometry parameters must all be positive integers"
        )
    tap_bytes = (
        4  # obs_tap_enable: int32[1]
        + 8  # obs_tap_written_seq: int64[1]
        + req_cap * OBS_NUM_LIVE_TAPS * hidden * 2  # obs_tap_buf: bf16[B, 8, H]
    )
    probe_bytes = (
        4  # obs_probe_enable: int32[1]
        + 4  # obs_probe_pos_start: int32[1]
        + layers * 4  # obs_probe_layer_mask: int32[L]
        + 4  # obs_probe_capture_final: int32[1]
        + layers * max_toks * hidden * 2  # obs_probe_layers: bf16[L, 512, H]
        + max_toks * hidden * 2  # obs_probe_final: bf16[512, H]
    )
    patch_bytes = (
        4  # obs_patch_enable: int32[1]
        + 5 * 4  # obs_patch_meta: int32[5]
        + 2 * 4  # obs_patch_params: float32[2]
        + hidden * 4  # obs_patch_vec: float32[H]
    )
    proj_bytes = (
        4  # obs_proj_enable: int32[1]
        + req_cap * hidden * 4  # obs_proj_in: float32[B, H]
        + req_cap * vocab * 4  # obs_proj_logits: float32[B, V]
    )
    return tap_bytes + probe_bytes + patch_bytes + proj_bytes
