# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and regression tests for Wave 4A Stage-1 GlobalKVTap + Distilled MTP.

Covers all Wave 4A invariants and explicit regressions for every independent-review finding (P0 #1–3,
P1 #4–8, P2 #9–13) under exact Stage-1 DeepSeek-V4.1 geometry.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import struct
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention, Rotary
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _MaintenanceWithGlobalKVReset,
    _finalize_prepared_rank_model,
    _global_kv_index_sync_runtime,
    _preparation_identity_payload,
    _prepare_draft,
    _validate_live_device_sm103_flags,
)
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder, PreparedLayer
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.global_kv_tap import (
    GlobalKVIndexState,
    PreparedGlobalKVIndexSync,
    PreparedGlobalKVTap,
    UNOWNED_INDEX_SENTINEL,
    _global_kv_index_clear_admitted_kernel,
    _global_kv_index_extract_term_kernel,
    _global_kv_index_scatter_from_allgather_kernel,
    build_global_to_local_row_map,
    dequantize_dsv41_global_kv_cpu,
    supports_fused_q_angles,
)
from hyperflare_recipes.recipes.deepseek41.recipe import (
    DeepSeek41Parameters,
    RECIPE,
    _prepared_global_kv_tap_digest,
)
from hyperflare_recipes.recipes.deepseek41.solospec_weights import (
    GLOBAL_KV_INDEX_ROW_BYTES,
    GLOBAL_KV_TAP_DEVICE_BYTES,
    GLOBAL_KV_TAP_PCIE_SYNC_COLS_PER_RANK,
    GlobalKVTapWeights,
    STAGE1_DIM,
    STAGE1_GLOBAL_KV_TAP_SPECS,
    STAGE1_HEAD_DIM,
    STAGE1_INDEX_SOURCE_LAYER,
    STAGE1_K_SEL,
    STAGE1_KV_SOURCE_LAYER,
    STAGE1_MERGED_MTP_MODULES,
    STAGE1_MERGED_MTP_SHAPES,
    STAGE1_NUM_HEADS,
    STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS,
    STAGE1_O_RANK,
    STAGE1_Q_RANK,
    STAGE1_TRAINED_HEAD_SPECS,
    _parse_safetensors_header,
    _validate_stage1_tensor_inventory,
    default_dspark_snapshot_capacity,
    global_kv_index_state_bytes,
    global_kv_tap_graph_overhead_bytes,
    inspect_global_kv_tap_checkpoint,
    load_mtp_merged_overrides,
    load_verified_stage1_snapshot,
    pcie_dcp_staging_bytes,
    unswizzle_f8_128x4_scale_mma_to_32x32,
    validate_target_global_kv_geometry,
)
from hyperflare_recipes.recipes.deepseek41.staged import wrap_staged_forward
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DeepSeek41TP3Policy,
    PrefillSchedulePolicy,
)
from hyperflare_recipes.recipes.deepseek41.weights import DSparkWeights, DeepSeekWeightLoader
from ignition import planning
from ignition.components.capacity import request_capacity
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters, VisionParameters

CANONICAL_STAGE1_DIR: Path | None = Path(p) if (p := os.environ.get("FLARE_TEST_STAGE1_DIR")) else None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_stage1_tap_tensors(*, seed: int = 42) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "mtp.2.global_kv_tap.in_norm.weight": torch.ones((STAGE1_DIM,), dtype=torch.bfloat16),
        "mtp.2.global_kv_tap.q_down.weight": (
            torch.randn((STAGE1_Q_RANK, STAGE1_DIM), generator=g, dtype=torch.bfloat16) * 0.05
        ),
        "mtp.2.global_kv_tap.q_norm.weight": torch.ones((STAGE1_Q_RANK,), dtype=torch.bfloat16),
        "mtp.2.global_kv_tap.q_up.weight": (
            torch.randn((STAGE1_NUM_HEADS * STAGE1_HEAD_DIM, STAGE1_Q_RANK), generator=g, dtype=torch.bfloat16)
            * 0.05
        ),
        "mtp.2.global_kv_tap.attn_sink": torch.full((STAGE1_NUM_HEADS,), 0.5, dtype=torch.float32),
        "mtp.2.global_kv_tap.o_down.weight": (
            torch.randn((STAGE1_O_RANK, STAGE1_NUM_HEADS * STAGE1_HEAD_DIM), generator=g, dtype=torch.bfloat16)
            * 0.05
        ),
        "mtp.2.global_kv_tap.o_up.weight": (
            torch.randn((STAGE1_DIM, STAGE1_O_RANK), generator=g, dtype=torch.bfloat16) * 0.05
        ),
    }


def _sign_bundle_dir(
    root: Path,
    *,
    cfg_overrides: dict | None = None,
    separate_tap_file: bool = True,
) -> Path:
    mtp_path = root / "mtp_merged.safetensors"
    files_sha256 = {"mtp_merged.safetensors": _sha256_file(mtp_path)}
    tap_path = root / "global_kv_tap.safetensors"
    if separate_tap_file and tap_path.is_file():
        files_sha256["global_kv_tap.safetensors"] = _sha256_file(tap_path)

    cfg = {
        "schema_version": "1.0",
        "output_dtype": "fp8",
        "merged_modules": list(STAGE1_MERGED_MTP_MODULES),
        "global_kv_tap": {
            "enabled": True,
            "prefix": "mtp.2.global_kv_tap",
            "kv_source_layer": STAGE1_KV_SOURCE_LAYER,
            "index_source_layer": STAGE1_INDEX_SOURCE_LAYER,
            "k_sel": STAGE1_K_SEL,
            "num_heads": STAGE1_NUM_HEADS,
            "head_dim": STAGE1_HEAD_DIM,
            "q_rank": STAGE1_Q_RANK,
            "o_rank": STAGE1_O_RANK,
        },
        "files_sha256": files_sha256,
    }
    if cfg_overrides:
        for k, v in cfg_overrides.items():
            if k == "global_kv_tap" and isinstance(v, dict):
                cfg["global_kv_tap"].update(v)
            else:
                cfg[k] = v

    cfg_name = "global_kv_tap_config.json" if separate_tap_file else "merge_manifest.json"
    cfg_path = root / cfg_name
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    sums = [f"{sha}  {fname}" for fname, sha in sorted(files_sha256.items())]
    sums.append(f"{_sha256_file(cfg_path)}  {cfg_name}")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return root


def _clone_bundle_dir(src_bundle: Path, dst_dir: Path) -> Path:
    """Fast hardlink clone (falling back to copy across mount boundaries) for isolated tamper tests."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_bundle.iterdir():
        if item.is_file():
            target = dst_dir / item.name
            if item.suffix == ".safetensors":
                try:
                    os.link(item, target)
                except OSError:
                    shutil.copy2(item, target)
            else:
                target.write_bytes(item.read_bytes())
    return dst_dir


@pytest.fixture(scope="module")
def stage1_bundle(tmp_path_factory) -> Path:
    """Stage one local copy in tmpfs so hardlink clones across all negative tests take <1 ms."""
    root = tmp_path_factory.mktemp("stage1_real_geom")
    if CANONICAL_STAGE1_DIR is not None and CANONICAL_STAGE1_DIR.is_dir():
        for item in CANONICAL_STAGE1_DIR.iterdir():
            if item.is_file():
                shutil.copy2(item, root / item.name)
        return root
    mtp_tensors: dict[str, torch.Tensor] = {}
    for mod, (rows, cols) in STAGE1_MERGED_MTP_SHAPES.items():
        mtp_tensors[f"{mod}.weight"] = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
        mtp_tensors[f"{mod}.scale"] = torch.full((rows // 32, cols // 32), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
    for name, (shape, dtype) in STAGE1_TRAINED_HEAD_SPECS.items():
        mtp_tensors[name] = torch.zeros(shape, dtype=dtype)
    mtp_tensors["mtp.2.markov_head.head.fp8_values"] = torch.zeros((129280, 256), dtype=torch.float8_e4m3fn)
    mtp_tensors["mtp.2.markov_head.head.fp8_scale"] = torch.ones((129280,), dtype=torch.float32)
    save_file(mtp_tensors, str(root / "mtp_merged.safetensors"))
    save_file(_make_stage1_tap_tensors(seed=42), str(root / "global_kv_tap.safetensors"))
    return _sign_bundle_dir(root, separate_tap_file=True)


def _swizzle_32x32_to_f8_128x4(scale_32x32_u8: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    r_blk, c_blk = scale_32x32_u8.shape
    rows = r_blk * 32
    cols_k = c_blk
    nt = (rows + 127) // 128
    kt = (cols_k + 3) // 4
    expanded = scale_32x32_u8.repeat_interleave(32, dim=0)
    padded = torch.full((nt * 128, kt * 4), 127, dtype=torch.uint8)
    padded[:rows, :cols_k] = expanded
    swizzled = (
        padded.reshape(1, nt, 4, 32, kt, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(-1)
    )
    return swizzled, nt, kt


# ---------------------------------------------------------------------------
# 1. Checkpoint inspection, SHA-256 tamper checks, F8_128x4 unswizzle & TP4/TP8 sharding
# ---------------------------------------------------------------------------


def test_checkpoint_inspection_and_tamper_rejection(stage1_bundle, tmp_path):
    info = inspect_global_kv_tap_checkpoint(stage1_bundle, verify_sha256=True)
    assert info["global_kv_tap_path"] is not None
    assert info["global_kv_tap"]["kv_source_layer"] == 20
    assert info["global_kv_tap"]["index_source_layer"] == 36
    assert info["global_kv_tap"]["k_sel"] == 512
    assert len(info["checkpoint_sha256"]) == 64
    assert info["has_lossless_fp8_markov"] is True

    # Tamper detection on isolated copy: flip 1 byte of global_kv_tap.safetensors -> fail closed.
    tampered = _clone_bundle_dir(stage1_bundle, tmp_path / "tampered")
    tap_file = tampered / "global_kv_tap.safetensors"
    raw = bytearray(tap_file.read_bytes())
    tap_file.unlink()
    raw[-1] ^= 0x01
    tap_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inspect_global_kv_tap_checkpoint(tampered, verify_sha256=True)


def test_f8_128x4_unswizzle_round_trip_and_invariant_guards():
    for rows, cols in ((1792, 5120), (8192, 1280), (5120, 2048), (1280, 15360)):
        scale_u8 = torch.randint(110, 130, (rows // 32, cols // 32), dtype=torch.uint8)
        swizzled, nt, kt = _swizzle_32x32_to_f8_128x4(scale_u8)
        recovered = unswizzle_f8_128x4_scale_mma_to_32x32(
            swizzled, rows=rows, cols=cols, nt=nt, kt=kt
        )
        assert recovered.dtype == torch.float8_e8m0fnu
        assert torch.equal(recovered.view(torch.uint8), scale_u8)

    scale_u8 = torch.full((4, 4), 120, dtype=torch.uint8)
    swizzled, nt, kt = _swizzle_32x32_to_f8_128x4(scale_u8)
    bad = swizzled.clone()
    bad[16] = 121
    with pytest.raises(ValueError, match="not constant across 32-row blocks"):
        unswizzle_f8_128x4_scale_mma_to_32x32(bad, rows=128, cols=128, nt=nt, kt=kt)

    bad_nan = swizzled.clone()
    bad_nan[0] = 255
    with pytest.raises(ValueError, match="NaN"):
        unswizzle_f8_128x4_scale_mma_to_32x32(bad_nan, rows=128, cols=128, nt=nt, kt=kt)


def test_tp4_and_tp8_resharding_alignment_for_canonical_stage1_shapes():
    for world in (4, 8):
        for rank in range(world):
            shard = TensorParallelShard(rank, world)
            qb_lo, qb_hi = shard.partition(32768, alignment=32)
            wob_lo, wob_hi = shard.partition(8192, alignment=32)
            mp_lo, mp_hi = shard.partition(5120, alignment=64)
            mk_lo, mk_hi = shard.padded_partition(129280, alignment=64)
            assert (qb_hi - qb_lo) == 32768 // world and (qb_hi - qb_lo) % 32 == 0
            assert (wob_hi - wob_lo) == 8192 // world and (wob_hi - wob_lo) % 32 == 0
            assert (mp_hi - mp_lo) == 5120 // world and (mp_hi - mp_lo) % 64 == 0
            expected_mk = (((129280 + world - 1) // world) + 63) // 64 * 64
            assert (mk_hi - mk_lo) == expected_mk and (mk_hi - mk_lo) % 64 == 0
            assert world * (mk_hi - mk_lo) >= 129280


@pytest.mark.skipif(CANONICAL_STAGE1_DIR is None or not CANONICAL_STAGE1_DIR.is_dir(), reason="canonical Stage-1 bundle not staged (set FLARE_TEST_STAGE1_DIR)")
def test_real_extracted_stage1_canonical_bundle_integrity():
    info = inspect_global_kv_tap_checkpoint(CANONICAL_STAGE1_DIR, verify_sha256=True)
    assert info["global_kv_tap"]["kv_source_layer"] == 20
    assert info["global_kv_tap"]["index_source_layer"] == 36
    assert info["global_kv_tap"]["k_sel"] == 512
    assert tuple(info["merged_modules"]) == STAGE1_MERGED_MTP_MODULES
    assert info["has_lossless_fp8_markov"] is True

    tensors, _ = load_mtp_merged_overrides(CANONICAL_STAGE1_DIR, verify_sha256=True)
    tap = GlobalKVTapWeights.from_tensors(tensors, "cpu")
    assert tap.dim == 5120
    assert tap.num_heads == 16
    assert tap.head_dim == 512
    assert tap.q_rank == 256 and tap.o_rank == 256
    assert abs(float(tap.o_up.float().norm().item()) - 1.4177) < 0.002
    assert abs(float(tap.attn_sink.float().mean().item()) - 0.5013) < 0.002

    assert tuple(tensors["mtp.0.main_proj.weight"].shape) == (5120, 15360)
    assert tuple(tensors["mtp.0.main_proj.scale"].shape) == (160, 480)
    assert tensors["mtp.0.main_proj.scale"].dtype == torch.float8_e8m0fnu
    for i in range(3):
        assert tuple(tensors[f"mtp.{i}.attn.wq_a.weight"].shape) == (1280, 5120)
        assert tuple(tensors[f"mtp.{i}.attn.wkv.weight"].shape) == (512, 5120)
        assert tuple(tensors[f"mtp.{i}.attn.wq_b.weight"].shape) == (32768, 1280)
        assert tuple(tensors[f"mtp.{i}.attn.wo_b.weight"].shape) == (5120, 8192)
    assert tuple(tensors["mtp.2.confidence_head.proj.weight"].shape) == (1, 5376)
    assert tuple(tensors["mtp.2.markov_head.embed.weight"].shape) == (129280, 256)
    assert tuple(tensors["mtp.2.markov_head.head.weight"].shape) == (129280, 256)
    assert tuple(tensors["mtp.2.markov_head.head.fp8_values"].shape) == (129280, 256)
    assert tensors["mtp.2.markov_head.head.fp8_values"].dtype == torch.float8_e4m3fn
    assert tuple(tensors["mtp.2.markov_head.head.fp8_scale"].shape) == (129280,)
    assert tensors["mtp.2.markov_head.head.fp8_scale"].dtype == torch.float32

    receipt = json.loads((CANONICAL_STAGE1_DIR / "extraction_receipt.json").read_text(encoding="utf-8"))
    assert receipt["markov_head_lossless_fp8_preserved"] is True
    audit = receipt["markov_head_bf16_conversion_audit"]
    assert audit["bf16_vs_fp8_max_abs_err"] > 0.0
    assert audit["bf16_vs_fp8_rel_frob_err"] < 0.01


# ---------------------------------------------------------------------------
# P0 #1: Slot reset with production 2D [capacity, 8] request_state_rows
# ---------------------------------------------------------------------------


def test_p0_1_slot_reset_production_2d_request_state_rows():
    """Verify [capacity, 8] row stride, non-identity slots >= 8, failures, concurrent restores, aliases."""
    # Source/AST check: CUDA kernel must use RSR_STRIDE (`slot * RSR_STRIDE`).
    kernel_src = inspect.getsource(_global_kv_index_clear_admitted_kernel.fn)
    assert "RSR_STRIDE" in kernel_src
    assert "slot * RSR_STRIDE" in kernel_src

    capacity = 16
    state_cap = 64
    state = GlobalKVIndexState.allocate(state_cap, "cpu", topk=512)
    assert bool((state.indices == -1).all())

    # Populate all state rows with unique fingerprints (state_row * 1000).
    for sr in range(state_cap):
        state.indices[sr].fill_(sr * 1000)

    # Production 2D [capacity, 8] int64 table: col 0 is active state row; cols 1..7 hold active
    # speculative/WARMIND alias rows that MUST NOT be confused with col 0 of later slots.
    request_state_rows = torch.zeros((capacity, 8), dtype=torch.int64)
    for slot in range(capacity):
        request_state_rows[slot, 0] = 40 - slot  # non-identity descending map: slot 1->39, slot 8->32, slot 12->28
        for col in range(1, 8):
            request_state_rows[slot, col] = 1 + (slot * 7 + col) % 20  # distinct live alias rows (1..20)

    # Specifically verify the two failure cases from review P0 #1:
    # - slot=1 previously read [0, 1] instead of [1, 0] (39)
    # - slot=8 previously read [1, 0] instead of [8, 0] (32)
    # Batch 1: concurrent restore/init of slots [1, 8, 12, 3, 5] where:
    # - cmd 0 (slot 1 -> row 39): OK -> MUST clear row 39
    # - cmd 1 (slot 8 -> row 32): OK -> MUST clear row 32
    # - cmd 2 (slot 12 -> row 28): cmd_errors=8 -> MUST NOT clear row 28
    # - cmd 3 (slot 3 -> row 37): adm_errors=1 -> MUST NOT clear row 37
    # - cmd 4 (slot 5 -> row 35): beyond admission_count=4 -> MUST NOT clear row 35
    admission_slots = torch.tensor([1, 8, 12, 3, 5] + [0] * (capacity - 5), dtype=torch.int32)
    admission_count = torch.tensor([4], dtype=torch.int32)
    cmd_errors = torch.tensor([0, 0, 8, 0, 0] + [0] * (capacity - 5), dtype=torch.int32)
    adm_errors = torch.tensor([0, 0, 0, 1, 0] + [0] * (capacity - 5), dtype=torch.int32)

    applied = []
    fake_state = SimpleNamespace(
        validate=lambda: ("val", adm_errors),
        apply=lambda totals, admission_errors: applied.append((totals, admission_errors)),
    )
    fake_fwd = SimpleNamespace(state=fake_state, validation=lambda v: "totals")
    wrapped = _MaintenanceWithGlobalKVReset(
        fake_fwd,
        state,
        admission_buffers=SimpleNamespace(admission_slots=admission_slots, admission_count=admission_count),
        commands=SimpleNamespace(errors=cmd_errors),
        inputs=SimpleNamespace(request_state_rows=request_state_rows),
        capacity=capacity,
    )
    wrapped()
    assert len(applied) == 1

    cleared_expected = {39, 32}
    for sr in range(state_cap):
        if sr in cleared_expected:
            assert bool((state.indices[sr] == -1).all()), f"admitted state row {sr} must be cleared to -1"
        else:
            assert bool((state.indices[sr] == sr * 1000).all()), (
                f"unadmitted/failed/alias state row {sr} was contaminated!"
            )

    # Alternating WARMIND alias rotation: slot 1 swaps col 0 from 39 -> 50 while col 1 keeps 39.
    state.indices[39].fill_(39000)
    state.indices[50].fill_(50000)
    request_state_rows[1, 0] = 50
    request_state_rows[1, 1] = 39
    admission_slots_2 = torch.tensor([1] + [0] * (capacity - 1), dtype=torch.int32)
    admission_count_2 = torch.tensor([1], dtype=torch.int32)
    zero_err = torch.zeros((capacity,), dtype=torch.int32)
    state.clear_admitted_rows(
        admission_slots_2, admission_count_2, request_state_rows, zero_err, zero_err, capacity=capacity
    )
    assert bool((state.indices[50] == -1).all()), "newly bound WARMIND alias col 0 must be cleared"
    assert bool((state.indices[39] == 39000).all()), "previous alias in col 1 must remain intact"


# ---------------------------------------------------------------------------
# P0 #2: Packed 4x512 prefill uses compacted suffix metadata for tap commit
# ---------------------------------------------------------------------------


def test_p0_2_packed_prefill_4x512_compacted_suffix_metadata():
    """Reproduce review P0 #2 (A=256->128, B=128, C=128, D=128) with distinct fingerprints per request."""
    # Build real packed source_metadata (total 640 tokens -> compacted to 4x128 = 512 tokens).
    lengths = torch.tensor([256, 128, 128, 128], dtype=torch.int32)
    qsl = torch.tensor([0, 256, 384, 512, 640], dtype=torch.int32)
    state_rows = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
    starts = torch.tensor([1000, 2000, 3000, 4000], dtype=torch.int32)
    positions = torch.cat([
        torch.arange(1000, 1256, dtype=torch.int32),
        torch.arange(2000, 2128, dtype=torch.int32),
        torch.arange(3000, 3128, dtype=torch.int32),
        torch.arange(4000, 4128, dtype=torch.int32),
    ])
    source_meta = SimpleNamespace(
        token_ids=torch.arange(640, dtype=torch.int64),
        sample_indices=torch.tensor([255, 383, 511, 639], dtype=torch.int32),
        query_start_loc=qsl,
        state_rows=state_rows,
        starts=starts,
        lengths=lengths,
        requests=torch.repeat_interleave(torch.arange(4, dtype=torch.int64), lengths.long()),
        positions=positions,
        page_table=torch.zeros((4, 16), dtype=torch.int32),
        token_page_table=torch.zeros((640, 16), dtype=torch.int32),
        live_counts=torch.tensor([640, 4], dtype=torch.int32),
        max_query_tokens=256,
        steering_scale=None,
    )

    packing = PreparedDecoderSuffix(source_meta, window=128)
    suffix = packing.begin(source_meta)
    assert suffix.metadata.positions.numel() == 512
    assert suffix.metadata.lengths.tolist() == [128, 128, 128, 128]
    assert suffix.metadata.query_start_loc.tolist() == [0, 128, 256, 384, 512]

    # Build distinct per-row logical selection fingerprints in compacted 512-row coordinates:
    # Terminal rows are 127 (A), 255 (B), 383 (C), 511 (D).
    topk = 512
    compacted_sel = (
        torch.arange(512, dtype=torch.int32)[:, None] * 10000
        + torch.arange(topk, dtype=torch.int32)[None, :]
    )

    # Wire minimal PreparedDecoder running boundary at layer 0 (decoder_start=0) and selector at layer 1.
    tap_state = GlobalKVIndexState.allocate(20, "cpu", topk=topk)
    engram_commits = []

    class _FakeBoundaryLayer:
        has_image_mask = False

        def __init__(self):
            self.attention = SimpleNamespace(selectors=(None,))
            self.boundary = lambda incoming, pre_mix, metadata, indices, sel0: (
                suffix,
                "state",
                "attn_mix",
            )

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
            return (torch.zeros((metadata.positions.numel(), 4, 8), dtype=torch.bfloat16),), torch.ones(
                (metadata.positions.numel(), 4), dtype=torch.float32
            ), ("rec0",), selection

    class _FakeSelectorLayer:
        boundary = None
        has_image_mask = False

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
            # Layer 36 runs in compacted suffix coordinates (512 rows).
            assert metadata.positions.numel() == 512
            cap = kw.get("committed_selected_capture")
            assert cap is not None
            cap.append((compacted_sel,))
            return incoming, pre_mix, ("rec1",), selection

    dec = object.__new__(PreparedDecoder)
    dec.mode = "prefill"
    dec.encoder_only = False
    dec.packing = packing
    dec.vision = None
    dec.scoring = None
    dec.compact_head = False
    dec.compact_logits = False
    dec.dfly2_indices = False
    dec.concatenated_feedback = False
    dec.fused_feedback = False
    dec.aux_layers = ()
    dec.index_capture_layers = ()
    dec.engram_consumers = {}
    dec.engram_overlaps = {}
    dec.ffn_engram_overlaps = {}
    dec.engram_projects = {}
    dec.auxiliary = None
    dec.staging_shape = None
    dec.auxiliary_shape = (1, 0)
    dec.auxiliary_dtype = torch.bfloat16
    dec.global_kv_index_layer = 1
    dec.global_kv_index_state = tap_state
    dec.global_kv_index_sync = None
    dec._global_kv_to_local_row = None
    dec._mma_pads = None
    dec.mma_pad_layouts = ()
    dec._defer_l15_publish_layer = None
    dec.defer_l15_engram_publish = False
    dec.row_shard_dma = False
    dec.row_shard_roce = False
    dec.zero_rep_attention = False
    dec.host_rows = None
    dec._host_rows_task = None
    dec.glue_pass2 = False
    dec.embedding = lambda token_ids, num_rows=None: torch.zeros((token_ids.numel(), 8), dtype=torch.bfloat16)
    dec.shard_host_rows = False
    class _FakeTableRequests:
        def __call__(self, m):
            return "raw_history"

        def commit(self, lens, raw, m):
            engram_commits.append((lens.clone(), m))

    dec.table_requests = _FakeTableRequests()
    dec.window_metadata = lambda m: SimpleNamespace(image_mask=None, angles={})
    dec.suffix_window_metadata = lambda m, replay_start=None: SimpleNamespace(image_mask=None, angles={})
    dec.weights = SimpleNamespace(
        config=SimpleNamespace(decoder_start=0, text={"rms_norm_eps": 1e-6}),
        embedding=torch.zeros((1024, 8), dtype=torch.bfloat16),
        norm=torch.ones((8,), dtype=torch.bfloat16),
        shard=TensorParallelShard(0, 1),
    )
    dec.head = lambda hidden, row_indices=None: torch.zeros((hidden.shape[0], 16), dtype=torch.float32)
    dec.layers = [_FakeBoundaryLayer(), _FakeSelectorLayer()]

    with patch(
        "hyperflare_recipes.recipes.deepseek41.decoder._collapse_and_normalize",
        side_effect=lambda res, pm, norm, eps, samples=None, **kw: torch.zeros(
            (len(samples) if samples is not None else res.shape[0], 8), dtype=torch.bfloat16
        ),
    ):
        dec(source_meta)

    # Verify GlobalKVIndexState committed each request's EXACT compacted terminal row (127, 255, 383, 511)!
    assert torch.equal(tap_state.indices[10], compacted_sel[127]), "Req A must commit compacted row 127, not 255"
    assert torch.equal(tap_state.indices[11], compacted_sel[255]), "Req B must commit compacted row 255, not 383"
    assert torch.equal(tap_state.indices[12], compacted_sel[383]), "Req C must commit compacted row 383, not 511"
    assert torch.equal(tap_state.indices[13], compacted_sel[511]), "Req D must commit compacted row 511"
    # Verify Engram history commit STILL received original uncompacted source_metadata!
    assert len(engram_commits) == 1
    assert engram_commits[0][0].tolist() == [256, 128, 128, 128]
    assert engram_commits[0][1] is source_meta


# ---------------------------------------------------------------------------
# P0 #3: Rank-invariant shared AOT compilation (ZERO IS_RANK0 / rank constexpr)
# ---------------------------------------------------------------------------


def test_p0_3_rank_invariant_aot_sync_no_is_rank0():
    """Verify zero rank-specific Triton constexprs and rank-0 slice selection on unsharded TP."""
    extract_src = inspect.getsource(_global_kv_index_extract_term_kernel.fn)
    scatter_src = inspect.getsource(_global_kv_index_scatter_from_allgather_kernel.fn)
    assert "IS_RANK0" not in extract_src
    assert "IS_RANK0" not in scatter_src
    assert "USE_OWNERSHIP_SCAN" in scatter_src
    assert "rank" not in inspect.signature(GlobalKVIndexState.commit).parameters

    # Unsharded TP4: every rank executes IDENTICAL extraction (no rank parameter at all).
    # Give ranks distinct values so we prove every rank selects rank 0's authoritative slice.
    world = 4
    batch = 3
    topk = 512
    lengths = torch.tensor([4, 2, 5], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 6, 11], dtype=torch.int32)
    state_rows = torch.tensor([2, 5, 7], dtype=torch.int32)
    meta = SimpleNamespace(query_start_loc=qsl, state_rows=state_rows)

    rank_sels = [
        torch.full((11, topk), r * 1000, dtype=torch.int32) + torch.arange(11, dtype=torch.int32)[:, None]
        for r in range(world)
    ]
    extracted = []
    for r in range(world):
        st = GlobalKVIndexState.allocate(10, "cpu", topk=topk)
        st.commit(
            rank_sels[r],
            lengths,
            meta,
            sync_indices_fn=lambda t: (extracted.append(t.clone()), t)[1],
            global_to_local_row=None,
            world_size=world,
        )
    # Every rank extracted its own real local terminal selection (NOT UNOWNED_INDEX_SENTINEL!).
    assert all(not bool((t == UNOWNED_INDEX_SENTINEL).any()) for t in extracted)
    stacked = torch.stack(extracted, dim=0)  # [4, 3, 512]
    for r in range(world):
        st = GlobalKVIndexState.allocate(10, "cpu", topk=topk)
        st.commit(
            rank_sels[r],
            lengths,
            meta,
            sync_indices_fn=lambda _t: stacked,
            global_to_local_row=None,
            world_size=world,
        )
        # All ranks MUST converge identically to rank 0's terminal rows [3, 5, 10]!
        assert torch.equal(st.indices[2], rank_sels[0][3])
        assert torch.equal(st.indices[5], rank_sels[0][5])
        assert torch.equal(st.indices[7], rank_sels[0][10])


@pytest.mark.parametrize("world_size,tbo_halves", [(4, False), (4, True), (8, False), (8, True)])
def test_multi_rank_row_sharded_owning_rank_sync(world_size, tbo_halves):
    """Simulate TP4 (SM121 RoCE) & TP8 (SM89 DMA TBO) owning-rank terminal-index sync."""
    batch = 6
    topk = 512
    lengths = torch.tensor([5, 3, 7, 1, 4, 6], dtype=torch.int32)
    total_tokens = int(lengths.sum().item())
    pad = (-total_tokens) % (world_size * 2)
    total_padded = total_tokens + pad
    qsl = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).to(torch.int32)))
    state_rows = torch.tensor([2, 0, 5, 7, 1, 3], dtype=torch.int32)
    meta = SimpleNamespace(query_start_loc=qsl, state_rows=state_rows)

    full_selected = (
        torch.arange(total_padded, dtype=torch.int32)[:, None] * 1000
        + torch.arange(topk, dtype=torch.int32)[None, :]
    )
    expected = torch.stack(
        [full_selected[int(qsl[b].item()) + int(lengths[b].item()) - 1] for b in range(batch)],
        dim=0,
    )

    half = total_padded // 2
    rank_maps, rank_sels = [], []
    for r in range(world_size):
        if tbo_halves:
            per_r = half // world_size
            rows_a = torch.arange(r * per_r, (r + 1) * per_r, dtype=torch.int64)
            rows_b = torch.arange(half + r * per_r, half + (r + 1) * per_r, dtype=torch.int64)
            parts = (rows_a, rows_b)
            sel_local = torch.cat((full_selected[rows_a], full_selected[rows_b]), dim=0)
        else:
            per_r = total_padded // world_size
            rows_r = torch.arange(r * per_r, (r + 1) * per_r, dtype=torch.int64)
            parts = (rows_r,)
            sel_local = full_selected[rows_r]
        rank_maps.append(build_global_to_local_row_map(parts, total_padded, "cpu"))
        rank_sels.append(sel_local)

    rank_terms = [None] * world_size
    states = [GlobalKVIndexState.allocate(10, "cpu", topk=topk) for _ in range(world_size)]
    for r in range(world_size):
        def _capture_term(t, _r=r):
            rank_terms[_r] = t.clone()
            return t

        states[r].commit(
            rank_sels[r],
            lengths,
            meta,
            sync_indices_fn=_capture_term,
            global_to_local_row=rank_maps[r],
            world_size=world_size,
        )

    stacked = torch.stack(rank_terms, dim=0)
    for b in range(batch):
        owners = [r for r in range(world_size) if int(stacked[r, b, 0].item()) != UNOWNED_INDEX_SENTINEL]
        assert len(owners) == 1

    for r in range(world_size):
        states[r].reset()
        states[r].commit(
            rank_sels[r],
            lengths,
            meta,
            sync_indices_fn=lambda _t: stacked,
            global_to_local_row=rank_maps[r],
            world_size=world_size,
        )
        for b in range(batch):
            sr = int(state_rows[b].item())
            assert torch.equal(states[r].indices[sr], expected[b])
        assert bool((states[r].indices[9] == -1).all())


# ---------------------------------------------------------------------------
# P1 #4: Staged compilation excludes GlobalKVTap decoders across all 3 paths
# ---------------------------------------------------------------------------


def test_p1_4_staged_wrap_excludes_global_kv_tap_forwards():
    pol = DeepSeek41TP3Policy(
        world_size=8,
        prefill_chunk_size=4096,
        row_shard_prefill=True,
        row_shard_attention=True,
        prefill=PrefillSchedulePolicy(staged_compile=True),
    )
    tap_dec = SimpleNamespace(
        _offload_runtime=None,
        dfly2_indices=False,
        scoring=None,
        row_shard_roce=False,
        row_shard_dma=False,
        packing=None,
        encoder_only=False,
        global_kv_index_layer=36,
        global_kv_index_state=GlobalKVIndexState.allocate(4, "cpu", topk=512),
    )

    gen = object.__new__(PreparedGeneration)
    gen.decoder = tap_dec
    for kind in ("prefill", "decode", "terminal_prefill"):
        assert wrap_staged_forward(gen, kind=kind, name=f"test_{kind}", policy=pol) is gen

    par = object.__new__(PreparedParallelDraftRound)
    par.decoder = tap_dec
    par.proposal_only = False
    par.sparse_verification = False
    assert wrap_staged_forward(par, kind="speculative", name="test_par", policy=pol) is par

    packed = object.__new__(PreparedPackedSpeculativeRound)
    packed.target = SimpleNamespace(decoder=tap_dec)
    packed.source = SimpleNamespace()
    packed._can_defer_early_prefetch = False
    packed.confidence_head = None
    assert wrap_staged_forward(packed, kind="speculative", name="test_packed", policy=pol) is packed


# ---------------------------------------------------------------------------
# P1 #5: Strict Stage-1 geometry enforcement + no silent synthetic all-(-1)
# ---------------------------------------------------------------------------


def test_p1_5_strict_stage1_geometry_and_no_silent_synthetic_fallback(stage1_bundle, tmp_path):
    valid_tap = _make_stage1_tap_tensors(seed=1)

    # Reject non-Stage-1 k_sel, kv_source_layer, index_source_layer, head_dim, prefix.
    for kw in (
        {"k_sel": 1024},
        {"k_sel": 256},
        {"kv_source_layer": 21},
        {"index_source_layer": 35},
        {"head_dim": 256},
        {"prefix": "mtp.1.global_kv_tap"},
    ):
        with pytest.raises(ValueError, match="Stage-1 GlobalKVTap"):
            GlobalKVTapWeights.from_tensors(valid_tap, "cpu", **kw)

    # Reject wrong tensor shapes and wrong dtypes (e.g., BF16 attn_sink, FP16 in_norm, wrong q_rank).
    bad_sink = dict(valid_tap)
    bad_sink["mtp.2.global_kv_tap.attn_sink"] = torch.zeros((16,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="dtype"):
        GlobalKVTapWeights.from_tensors(bad_sink, "cpu")

    bad_qrank = dict(valid_tap)
    bad_qrank["mtp.2.global_kv_tap.q_down.weight"] = torch.zeros((128, STAGE1_DIM), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Stage-1 shape"):
        GlobalKVTapWeights.from_tensors(bad_qrank, "cpu")

    # Reject k_sel=1024 in checkpoint config before allocation.
    bad_cfg_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "bad_ksel")
    _sign_bundle_dir(bad_cfg_dir, cfg_overrides={"global_kv_tap": {"k_sel": 1024}}, separate_tap_file=True)
    with pytest.raises(ValueError, match="k_sel=512"):
        inspect_global_kv_tap_checkpoint(bad_cfg_dir, verify_sha256=True)

    # Reject selected width mismatch in GlobalKVIndexState.commit (prevents CUDA OOB read).
    state = GlobalKVIndexState.allocate(4, "cpu", topk=512)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        state_rows=torch.tensor([0], dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="width 512"):
        state.commit(torch.zeros((1, 256), dtype=torch.int32), torch.tensor([1], dtype=torch.int32), meta)

    # PreparedDecoder.__call__ must raise RuntimeError (NOT synthesize -1) if layer 36 captures nothing.
    class _SilentLayer:
        boundary = None
        has_image_mask = False

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
            return incoming, pre_mix, ("rec",), selection  # intentionally never appends to capture

    dec = object.__new__(PreparedDecoder)
    dec.mode = "prefill"
    dec.encoder_only = False
    dec.packing = None
    dec.vision = None
    dec.scoring = None
    dec.compact_head = False
    dec.compact_logits = False
    dec.dfly2_indices = False
    dec.concatenated_feedback = False
    dec.fused_feedback = False
    dec.aux_layers = ()
    dec.index_capture_layers = ()
    dec.engram_consumers = {}
    dec.engram_overlaps = {}
    dec.ffn_engram_overlaps = {}
    dec.engram_projects = {}
    dec.auxiliary = None
    dec.staging_shape = None
    dec.auxiliary_shape = (1, 0)
    dec.auxiliary_dtype = torch.bfloat16
    dec.global_kv_index_layer = 0
    dec.global_kv_index_state = state
    dec._mma_pads = None
    dec.mma_pad_layouts = ()
    dec._defer_l15_publish_layer = None
    dec.defer_l15_engram_publish = False
    dec.row_shard_dma = False
    dec.row_shard_roce = False
    dec.zero_rep_attention = False
    dec.host_rows = None
    dec._host_rows_task = None
    dec.glue_pass2 = False
    dec.embedding = lambda token_ids, num_rows=None: torch.zeros((token_ids.numel(), 8), dtype=torch.bfloat16)
    dec.shard_host_rows = False
    dec.table_requests = lambda m: "raw"
    dec.window_metadata = lambda m: SimpleNamespace(image_mask=None, angles={})
    dec.weights = SimpleNamespace(
        config=SimpleNamespace(decoder_start=None, text={"rms_norm_eps": 1e-6}),
        embedding=torch.zeros((16, 8), dtype=torch.bfloat16),
        norm=torch.ones((8,), dtype=torch.bfloat16),
        shard=TensorParallelShard(0, 1),
    )
    dec.layers = [_SilentLayer()]
    meta_1 = SimpleNamespace(
        token_ids=torch.tensor([1], dtype=torch.int64),
        positions=torch.tensor([0], dtype=torch.int32),
        lengths=torch.tensor([1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        state_rows=torch.tensor([0], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int32),
        sample_indices=torch.tensor([0], dtype=torch.int32),
        live_counts=torch.tensor([1, 1], dtype=torch.int32),
    )
    with pytest.raises(RuntimeError, match="did not capture sparse selector indices"):
        dec(meta_1)


# ---------------------------------------------------------------------------
# P1 #6: Strict default-off isolation (embedded complete & incomplete tap + metadata)
# ---------------------------------------------------------------------------


def test_p1_6_strict_default_off_isolation_embedded_tap_and_metadata():
    """Base checkpoint with complete or incomplete embedded tap tensors MUST stay default-off."""
    full_tap = _make_stage1_tap_tensors(seed=3)
    partial_tap = {k: v for i, (k, v) in enumerate(full_tap.items()) if i < 3}

    for label, embedded in (("complete_embedded", full_tap), ("incomplete_embedded", partial_tap)):
        class _FakeLoader:
            def __init__(self, emb):
                self.config = SimpleNamespace(
                    draft=SimpleNamespace(layers=3),
                    text={"hidden_size": 5120, "kv_source_layer_ids": [20], "index_source_layer_ids": [36]},
                )
                self.shard = TensorParallelShard(0, 1)
                self.block_size = 32
                self.device = torch.device("cpu")
                self.global_kv_tap_checkpoint = None
                self._global_kv_tap_info = None
                self._sources = dict(emb)

            def load_tensor(self, name, **kw):
                assert "global_kv_tap" not in name, f"{label}: default-off must never load {name}"
                return torch.zeros((4,), dtype=torch.bfloat16)

            def load_padded_tensor(self, name, **kw):
                return torch.zeros((4, 4), dtype=torch.bfloat16)

            def load_linear(self, name, **kw):
                return f"linear:{name}"

            def load_linear_group(self, names, **kw):
                return f"group:{names}"

            def load_layer(self, i, draft=False):
                return f"layer:{i}:{draft}"

        draft = DSparkWeights.load(_FakeLoader(embedded))
        assert draft.global_kv_tap is None, f"{label}: default-off must leave global_kv_tap=None"
        assert draft.global_kv_tap_sha256 is None, f"{label}: default-off must leave sha256=None"

    # Verify _finalize_prepared_rank_model emits ZERO global_kv_tap* keys when tap_enabled is False.
    fin_src = inspect.getsource(_finalize_prepared_rank_model)
    assert "tap_report_fields" in fin_src
    assert "**tap_report_fields" in fin_src


# ---------------------------------------------------------------------------
# P1 #7: Hardcoded Stage-1 overlay whitelist, completeness & frozen-weight rejection
# ---------------------------------------------------------------------------


def test_p1_7_hardcoded_whitelist_completeness_and_frozen_rejection(stage1_bundle, tmp_path):
    valid_specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    for mod, (r, c) in STAGE1_MERGED_MTP_SHAPES.items():
        valid_specs[f"{mod}.weight"] = ((r, c), torch.float8_e4m3fn)
        valid_specs[f"{mod}.scale"] = ((r // 32, c // 32), torch.float8_e8m0fnu)
    valid_specs.update(STAGE1_TRAINED_HEAD_SPECS)
    valid_specs.update(STAGE1_GLOBAL_KV_TAP_SPECS)
    assert _validate_stage1_tensor_inventory(valid_specs, output_dtype="fp8") is False

    # Reject frozen MTP weights (wo_a, norms, experts, attn_sink).
    for frozen_key in (
        "mtp.0.attn.wo_a.weight",
        "mtp.2.norm.weight",
        "mtp.0.attn.q_norm.weight",
        "mtp.0.ffn.experts.0.w1.scale",
        "mtp.0.attn.attn_sink",
        "layers.0.attn.wq_a.weight",
    ):
        bad = dict(valid_specs)
        bad[frozen_key] = ((32, 32), torch.bfloat16)
        with pytest.raises(ValueError, match="disallowed or frozen-weight keys"):
            _validate_stage1_tensor_inventory(bad, output_dtype="fp8")

    # Reject missing FP8 scale on any merged module.
    no_scale = dict(valid_specs)
    del no_scale["mtp.1.attn.wo_b.scale"]
    with pytest.raises(ValueError, match="incomplete"):
        _validate_stage1_tensor_inventory(no_scale, output_dtype="fp8")

    # Reject missing trained head.
    no_head = dict(valid_specs)
    del no_head["mtp.2.confidence_head.proj.weight"]
    with pytest.raises(ValueError, match="incomplete"):
        _validate_stage1_tensor_inventory(no_head, output_dtype="fp8")

    # Reject missing tap tensor.
    no_tap = dict(valid_specs)
    del no_tap["mtp.2.global_kv_tap.o_up.weight"]
    with pytest.raises(ValueError, match="incomplete"):
        _validate_stage1_tensor_inventory(no_tap, output_dtype="fp8")

    # Reject half-present lossless FP8 Markov head.
    half_mk = dict(valid_specs)
    half_mk["mtp.2.markov_head.head.fp8_values"] = ((129280, 256), torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="partial lossless FP8 Markov head"):
        _validate_stage1_tensor_inventory(half_mk, output_dtype="fp8")

    # End-to-end file test: inject frozen key into global_kv_tap.safetensors (re-signed) -> rejected!
    frozen_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "frozen_inject")
    tap_p = frozen_dir / "global_kv_tap.safetensors"
    tap_d = dict(load_file(str(tap_p)))
    tap_p.unlink()
    tap_d["mtp.0.attn.wo_a.weight"] = torch.zeros((32, 32), dtype=torch.bfloat16)
    save_file(tap_d, str(tap_p))
    _sign_bundle_dir(frozen_dir, separate_tap_file=True)
    with pytest.raises(ValueError, match="disallowed or frozen-weight keys"):
        inspect_global_kv_tap_checkpoint(frozen_dir, verify_sha256=True)

    # End-to-end file test: duplicate key across mtp_merged & global_kv_tap -> rejected!
    dup_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "dup_key")
    tap_p2 = dup_dir / "global_kv_tap.safetensors"
    tap_d2 = dict(load_file(str(tap_p2)))
    tap_p2.unlink()
    tap_d2["mtp.2.confidence_head.proj.weight"] = torch.zeros((1, 5376), dtype=torch.bfloat16)
    save_file(tap_d2, str(tap_p2))
    _sign_bundle_dir(dup_dir, separate_tap_file=True)
    with pytest.raises(ValueError, match="duplicate tensor keys"):
        inspect_global_kv_tap_checkpoint(dup_dir, verify_sha256=True)

    # End-to-end file test: manifest merged_modules missing a module -> rejected!
    bad_mods_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "bad_mods")
    _sign_bundle_dir(
        bad_mods_dir,
        cfg_overrides={"merged_modules": list(STAGE1_MERGED_MTP_MODULES[:-1])},
        separate_tap_file=True,
    )
    with pytest.raises(ValueError, match="exact 13 Stage-1 modules"):
        inspect_global_kv_tap_checkpoint(bad_mods_dir, verify_sha256=True)


# ---------------------------------------------------------------------------
# P1 #8: Single-read zero-TOCTOU snapshot + cross-rank digest agreement
# ---------------------------------------------------------------------------


def test_p1_8_zero_toctou_single_read_and_cross_rank_digest_agreement(stage1_bundle, tmp_path):
    # Clone bundle into tmp_path so we can mutate/delete files AFTER __enter__!
    work_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "toctou")
    expected_info = inspect_global_kv_tap_checkpoint(work_dir, verify_sha256=True)

    base_sources: dict[str, object] = {
        "layers.0.attn.wq_a.weight": "BASE_TARGET_L0",
        "mtp.0.attn.wo_a.weight": "BASE_FROZEN_WOA",
    }
    for mod in STAGE1_MERGED_MTP_MODULES:
        base_sources[f"{mod}.weight"] = f"BASE_{mod}_W"
        base_sources[f"{mod}.scale"] = f"BASE_{mod}_S"
    for name in STAGE1_TRAINED_HEAD_SPECS:
        base_sources[name] = f"BASE_{name}"

    loader = object.__new__(DeepSeekWeightLoader)
    loader.dspark = True
    loader.global_kv_tap_checkpoint = work_dir
    loader._global_kv_tap_info = None
    loader._global_kv_tap_bf16_overrides = {}
    loader._global_kv_tap_tensors = {}
    loader._overlay_storage_ptrs = set()
    loader._sources = dict(base_sources)
    loader._session = SimpleNamespace(flush=lambda: None)
    loader.prefixes = None
    loader.device = torch.device("cpu")
    loader._exl3_cache = SimpleNamespace(clear=lambda: None)
    loader._expert_scale_scratch = {}

    with patch(
        "hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader.__enter__",
        return_value=loader,
    ):
        DeepSeekWeightLoader.__enter__(loader)

    # Preserve expected verified tensor value, then DESTROY files on disk before reading via _copy!
    expected_sink = loader._sources["mtp.2.global_kv_tap.attn_sink"].clone()
    (work_dir / "global_kv_tap.safetensors").unlink()
    (work_dir / "mtp_merged.safetensors").unlink()

    # Copy through loader._copy MUST succeed directly from verified in-memory bytes (zero TOCTOU).
    dst_sink = torch.empty_like(expected_sink)
    loader._copy(dst_sink, loader._sources["mtp.2.global_kv_tap.attn_sink"])
    assert torch.equal(dst_sink, expected_sink)
    # Frozen base weights stay untouched.
    assert loader._sources["layers.0.attn.wq_a.weight"] == "BASE_TARGET_L0"
    assert loader._sources["mtp.0.attn.wo_a.weight"] == "BASE_FROZEN_WOA"
    assert loader._global_kv_tap_info["checkpoint_sha256"] == expected_info["checkpoint_sha256"]
    loader.close()
    assert not loader._global_kv_tap_tensors and not loader._overlay_storage_ptrs

    # Cross-rank digest agreement checks on _prepared_global_kv_tap_digest (canonical memory_report):
    d_a = "a" * 64
    d_b = "b" * 64
    ok_prep = SimpleNamespace(
        ranks=[
            SimpleNamespace(server_config={}, memory_report={"global_kv_tap_sha256": d_a}),
            SimpleNamespace(server_config={}, memory_report={"global_kv_tap_sha256": d_a}),
        ]
    )
    assert _prepared_global_kv_tap_digest(ok_prep) == d_a

    mismatch_prep = SimpleNamespace(
        ranks=[
            SimpleNamespace(server_config={}, memory_report={"global_kv_tap_sha256": d_a}),
            SimpleNamespace(server_config={}, memory_report={"global_kv_tap_sha256": d_b}),
        ]
    )
    with pytest.raises(RuntimeError, match="digest mismatch across prepared ranks"):
        _prepared_global_kv_tap_digest(mismatch_prep)

    missing_rank_prep = SimpleNamespace(
        ranks=[
            SimpleNamespace(server_config={}, memory_report={"global_kv_tap_sha256": d_a}),
            SimpleNamespace(server_config={}, memory_report={}),
        ]
    )
    with pytest.raises(RuntimeError, match="digest mismatch across prepared ranks"):
        _prepared_global_kv_tap_digest(missing_rank_prep)

    split_report_prep = SimpleNamespace(
        server_config={"global_kv_tap_sha256": d_a},
        memory_report={"global_kv_tap_sha256": d_b},
    )
    with pytest.raises(RuntimeError, match="digest mismatch between memory_report and server_config"):
        _prepared_global_kv_tap_digest(split_report_prep)

    empty_prep = SimpleNamespace(server_config={}, memory_report={})
    assert _prepared_global_kv_tap_digest(empty_prep) is None

    # Internal symlink inside checkpoint directory works cleanly and loads via single-read snapshot.
    sym_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "internal_symlink")
    (sym_dir / "global_kv_tap.safetensors").rename(sym_dir / "tap_payload.safetensors")
    (sym_dir / "global_kv_tap.safetensors").symlink_to("tap_payload.safetensors")
    sym_snap = load_verified_stage1_snapshot(sym_dir, verify_sha256=True)
    assert sym_snap.checkpoint_sha256 == expected_info["checkpoint_sha256"]

    # Escaping symlink outside checkpoint root MUST be rejected.
    esc_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "escape_symlink")
    outside = tmp_path / "outside_tap.safetensors"
    (esc_dir / "global_kv_tap.safetensors").rename(outside)
    (esc_dir / "global_kv_tap.safetensors").symlink_to(outside)
    with pytest.raises(ValueError, match="outside checkpoint directory"):
        inspect_global_kv_tap_checkpoint(esc_dir, verify_sha256=True)

    # files_sha256 omitting a payload file MUST be rejected.
    omit_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "omit_sha")
    cfg_p = omit_dir / "global_kv_tap_config.json"
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    del cfg_d["files_sha256"]["global_kv_tap.safetensors"]
    cfg_p.write_text(json.dumps(cfg_d, indent=2), encoding="utf-8")
    (omit_dir / "SHA256SUMS").unlink()
    with pytest.raises(ValueError, match="omits required payload file"):
        inspect_global_kv_tap_checkpoint(omit_dir, verify_sha256=True)

    # recipe.prepare MUST fail closed if _prepared_global_kv_tap_digest returns None.
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe_mod

    prep_src = inspect.getsource(ds41_recipe_mod.prepare)
    assert "without a verified loaded checkpoint digest" in prep_src


# ---------------------------------------------------------------------------
# P2 #9: Lossless FP8+FP32 Markov head direct resharding (TP4 & TP8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [4, 8])
def test_p2_9_lossless_fp8_markov_head_direct_resharding(stage1_bundle, world_size):
    """Verify direct lossless RowScaledFP8MarkovWeight loading matches raw FP8+FP32 bit-for-bit."""
    snap = load_verified_stage1_snapshot(stage1_bundle, verify_sha256=True)
    raw_vals = snap.tensors["mtp.2.markov_head.head.fp8_values"]
    raw_scale = snap.tensors["mtp.2.markov_head.head.fp8_scale"]

    for rank in (0, world_size - 1):
        shard = TensorParallelShard(rank, world_size)
        lo, hi = shard.padded_partition(129280, alignment=64)

        class _LosslessLoader:
            def __init__(self):
                self.config = SimpleNamespace(
                    draft=SimpleNamespace(layers=3),
                    text={"hidden_size": 5120},
                )
                self.shard = shard
                self.block_size = 32
                self.device = torch.device("cpu")
                self.global_kv_tap_checkpoint = stage1_bundle
                self._global_kv_tap_info = snap.info
                self._global_kv_tap_tensors = snap.tensors
                self._sources = snap.tensors

            def load_tensor(self, name, *, dtype=None, **kw):
                t = self._sources.get(name)
                if t is None:
                    return torch.zeros((4,), dtype=torch.bfloat16)
                return t.to(dtype=dtype) if dtype is not None else t.clone()

            def load_padded_tensor(self, name, *, rows, temporary=False):
                src = self._sources[name]
                r0, r1 = rows
                out = torch.zeros((r1 - r0, *src.shape[1:]), dtype=src.dtype)
                cnt = max(0, min(r1, src.shape[0]) - r0)
                if cnt > 0:
                    out[:cnt].copy_(src[r0 : r0 + cnt])
                return out

            def load_linear(self, name, **kw):
                return f"linear:{name}"

            def load_linear_group(self, names, **kw):
                return f"group:{names}"

            def load_layer(self, i, draft=False):
                return f"layer:{i}:{draft}"

        draft = DSparkWeights.load(
            _LosslessLoader(),
            vocabulary_parallel_sampling=True,
            markov_head_quantization="fp8",
        )
        assert isinstance(draft.markov_head, RowScaledFP8MarkovWeight)
        valid = max(0, min(hi, 129280) - lo)
        assert torch.equal(
            draft.markov_head.values[:valid].view(torch.uint8),
            raw_vals[lo : lo + valid].view(torch.uint8),
        )
        assert torch.equal(draft.markov_head.scale[:valid], raw_scale[lo : lo + valid])
        if valid < (hi - lo):
            assert bool((draft.markov_head.values[valid:].view(torch.uint8) == 0).all())
            assert bool((draft.markov_head.scale[valid:] == 1.0).all())


# ---------------------------------------------------------------------------
# P2 #10: PreparedCompressedMLA fused q_angles extend branch passes q_angles_present=True
# ---------------------------------------------------------------------------


def test_p2_10_fused_q_angles_extend_uses_q_angles_present():
    tap_w = GlobalKVTapWeights.from_tensors(_make_stage1_tap_tensors(seed=5), "cpu")
    fake_rotary = SimpleNamespace(frequencies={True: torch.linspace(0.01, 0.5, 32, dtype=torch.float32)})
    captured_kwargs: dict = {}

    class _FakeMLA:
        def __init__(self, *args, **kwargs):
            captured_kwargs.update(kwargs)

        def functional(self, *, session):
            return self

    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cpu")
        ndim = 2
        dtype = torch.uint8
        shape = (2, 128 * 288)

    with (
        patch("hyperflare_recipes.recipes.deepseek41.global_kv_tap.supports_fused_q_angles", return_value=True),
        patch("hyperflare_recipes.recipes.deepseek41.global_kv_tap.persistent_copy", side_effect=lambda x: x),
        patch("hyperflare_recipes.recipes.deepseek41.global_kv_tap.PreparedCompressedMLA", _FakeMLA),
    ):
        tap = PreparedGlobalKVTap(
            tap_w,
            _FakeCudaTensor(),
            fake_rotary,
            session=SimpleNamespace(),
            workspace=SimpleNamespace(),
            max_rows=64,
            k_sel=512,
        )
    assert tap._mla_fused_q_rope is True
    assert captured_kwargs.get("mode") == "extend"
    assert captured_kwargs.get("q_angles_present") is True
    assert "q_angles" not in captured_kwargs


# ---------------------------------------------------------------------------
# P2 #11: Compact dedicated PCIe sync channel + max_batch_size check
# ---------------------------------------------------------------------------


def test_p2_11_compact_pcie_sync_channel_and_max_batch_size():
    spec = SpeculationParameters(
        draft_tokens=7,
        max_draft_tokens=7,
        packed_verification=True,
        draft_prefix_selection="gpu",
    )
    cfg_off = PreparationConfig(
        parameters=DeepSeek41Parameters(
            speculation=spec,
            vision=VisionParameters(),
            max_concurrency=16,
            mla_compute_mode="auto",
        ),
        devices=(0, 1, 2, 3),
        preparation_capabilities=((8, 9),),
    )
    assert (
        _global_kv_index_sync_runtime(
            cfg_off, "grp", torch.device("cpu"),
            coordinator=SimpleNamespace(spans_hosts=False),
            core_storage=SimpleNamespace(peer_storage="ipc"),
            collective="roce_coll",
        )
        is None
    )

    cfg_on = SimpleNamespace(
        global_kv_tap_checkpoint="fake-global-kv-tap-ckpt",
        dspark=True,
        devices=(0, 1, 2, 3, 4, 5, 6, 7),
        request_capacity=16,
    )
    # RoCEv2 reuses collective.
    assert (
        _global_kv_index_sync_runtime(
            cfg_on, "grp", torch.device("cpu"),
            coordinator=SimpleNamespace(spans_hosts=True),
            core_storage=SimpleNamespace(peer_storage="ipc"),
            collective="roce_coll",
        )
        == "roce_coll"
    )
    # PCIe TP8 creates compact 1024 BF16 cols/rank (columns = 8192 -> 2048 B/req, 0 padding).
    created = {}
    with patch(
        "hyperflare_recipes.recipes.deepseek41.bootstrap.create_all_gather_runtime",
        side_effect=lambda grp, dev, **kw: (created.update(kw), "compact_pcie_rt")[1],
    ):
        rt = _global_kv_index_sync_runtime(
            cfg_on, "grp", torch.device("cpu"),
            coordinator=SimpleNamespace(spans_hosts=False),
            core_storage=SimpleNamespace(peer_storage="ipc"),
            collective="roce_coll",
            small_ipc="small_ipc",
        )
    assert rt == "compact_pcie_rt"
    assert created["max_rows"] == 16
    assert created["columns"] == GLOBAL_KV_TAP_PCIE_SYNC_COLS_PER_RANK * 8 == 8192
    assert created["ipc"] == "small_ipc"

    # PreparedGlobalKVIndexSync checks runtime.max_batch_size (not just max_rows).
    used_classes = []

    class _TrackAG:
        def __init__(self, *a, **kw):
            used_classes.append("allgather")

        def functional(self, *, session):
            return self

    class _TrackChunkedAG:
        def __init__(self, *a, **kw):
            used_classes.append("chunked")

        def functional(self, *, session):
            return self

    pcie_rt = SimpleNamespace(world_size=8, heads_per_rank=16, query_head_dim=64, max_batch_size=8)
    with (
        patch("hyperflare_recipes.components.collectives._roce", return_value=False),
        patch("hyperflare_recipes.components.collectives.PreparedAllGather", _TrackAG),
        patch("hyperflare_recipes.components.collectives.PreparedChunkedAllGather", _TrackChunkedAG),
    ):
        s_fit = PreparedGlobalKVIndexSync(
            4, 512, "cpu", runtime=pcie_rt, coordinator=None, session=None, name="fit"
        )
        assert s_fit._rows == 4 and s_fit._cols_bf16 == 1024 and s_fit.row_words == 512
        s_chunk = PreparedGlobalKVIndexSync(
            16, 512, "cpu", runtime=pcie_rt, coordinator=None, session=None, name="chunk"
        )
        assert s_chunk._rows == 16
    assert used_classes == ["allgather", "chunked"]


# ---------------------------------------------------------------------------
# P2 #12: Exact index-state VRAM planning + separate workspace/collective graph charge
# ---------------------------------------------------------------------------


def test_p2_12_exact_index_state_vram_and_separate_graph_overhead(stage1_bundle):
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )
    from hyperflare_recipes.recipes.deepseek41.pool import continuation_layout
    from ignition.planning import Gpu
    from ignition.preparation.bootstrap import common_preparation_kwargs

    full_text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "compress_ratios": [*QUALIFIED_ENCODER_SCHEDULE["compress_ratios"], 0, 0, 0],
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 8,
        "dspark_noise_token_id": 0,
        "dspark_target_layer_ids": [0, 19, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    full_cfg = ModelConfig(full_text, {})
    layout_off = continuation_layout(full_cfg, dspark=True, global_kv_tap=False)
    layout_on = continuation_layout(full_cfg, dspark=True, global_kv_tap=True)
    assert layout_off.row_bytes == 3_043_840
    assert layout_on.row_bytes == 3_043_840 + GLOBAL_KV_INDEX_ROW_BYTES == 3_045_888

    ckpt_1214 = next(c for c in RECIPE.checkpoints if c.alias == "deepseek-v4.1-flash-1214")
    gpus_sm121 = tuple(
        Gpu(index=i, name="GB10", uuid=f"GPU-sm121-{i}", capability=(12, 1),
            total_bytes=128 << 30, free_bytes=120 << 30, integrated=True)
        for i in range(4)
    )
    spec = SpeculationParameters(
        draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
    )
    params_off_roce = DeepSeek41Parameters(
        max_concurrency=16, speculation=spec, vision=VisionParameters(), mla_compute_mode="auto",
        vocabulary_parallel_sampling=True, multi_host=True,
    )
    params_on_roce = DeepSeek41Parameters(
        max_concurrency=16, speculation=spec, vision=VisionParameters(), mla_compute_mode="auto",
        vocabulary_parallel_sampling=True, multi_host=True, global_kv_tap_checkpoint=str(stage1_bundle),
    )

    exp_roce_ov = global_kv_tap_graph_overhead_bytes(request_capacity=16, world_size=4, multi_host=True)
    live_rows = 1 + request_capacity(16) * 8  # null row + execution_rows = 129
    exp_live_physical_delta = live_rows * GLOBAL_KV_INDEX_ROW_BYTES  # 264,192 B (snapshot-invariant!)

    # Verify physical VRAM accounting separately from virtual STATE_ROWS reservation across
    # default (128), 256, and 2,048 snapshots: 0 physical snapshot bytes charged or allocated!
    for requested_snaps, expected_total_logical in (
        (None, 526_336),    # 128 snapshots: 264,192 physical live + 262,144 virtual snapshot
        (256, 788_480),     # 256 snapshots: 264,192 physical live + 524,288 virtual snapshot
        (2048, 4_458_496),  # 2048 snapshots: 264,192 physical live + 4,194,304 virtual snapshot
    ):
        p_off = planning.fit(
            RECIPE, ckpt_1214, gpus_sm121, parameters=params_off_roce, cache_states=requested_snaps
        )
        p_on = planning.fit(
            RECIPE, ckpt_1214, gpus_sm121, parameters=params_on_roce, cache_states=requested_snaps
        )
        assert p_on.snapshots == p_off.snapshots
        assert p_off.costs.state_row_bytes == layout_off.row_bytes
        assert p_on.costs.state_row_bytes == layout_on.row_bytes
        # Physical VRAM deltas (strictly separate from virtual snapshot reservation):
        assert p_on.weights_bytes - p_off.weights_bytes == GLOBAL_KV_TAP_DEVICE_BYTES
        assert p_on.live_bytes - p_off.live_bytes == exp_live_physical_delta
        assert p_on.graph_bytes - p_off.graph_bytes == exp_roce_ov
        assert (p_on.fixed_bytes - p_off.fixed_bytes) == (
            GLOBAL_KV_TAP_DEVICE_BYTES + exp_live_physical_delta + exp_roce_ov
        )
        # Virtual STATE_ROWS reservation delta (excluded from physical fixed_bytes):
        virt_delta = (
            p_on.to_dict()["snapshot_virtual_bytes"] - p_off.to_dict()["snapshot_virtual_bytes"]
        )
        assert virt_delta == p_on.snapshots * GLOBAL_KV_INDEX_ROW_BYTES
        assert (
            exp_live_physical_delta + virt_delta
            == global_kv_index_state_bytes(
                snapshots=p_on.snapshots,
                request_capacity=request_capacity(16),
                max_speculative_width=8,
            )
            == expected_total_logical
        )
        # Verify ContinuationPool layout recovers exact plan.snapshots with 0-row drift!
        prep_kw = common_preparation_kwargs(p_on, kernel_cache=None, retain_graphs=False)
        assert layout_on.snapshot_capacity(prep_kw["snapshot_budget_bytes"]) == p_on.snapshots

    # Verify the b12x TP8 PCIe staging layout and separate graph-overhead formula still
    # calculate cleanly even though DeepSeek V4.1 preparation no longer admits an 8-GPU plan.
    assert pcie_dcp_staging_bytes(rows=16, cols=8192, world_size=8) == 1_856_000
    exp_pcie_ov = global_kv_tap_graph_overhead_bytes(request_capacity=16, world_size=8, multi_host=False)
    assert p_on.graph_bytes - p_off.graph_bytes == exp_roce_ov
    assert exp_pcie_ov > exp_roce_ov > 0


# ---------------------------------------------------------------------------
# P2 #13: Overlay failure unwinds base loader context (no leaked ExitStack/threads)
# ---------------------------------------------------------------------------


def test_p2_13_overlay_failure_unwinds_base_loader_context(stage1_bundle, tmp_path):
    # Case A: invalid overlay fails BEFORE entering base loader.
    enter_calls, exit_calls = [], []

    def _enter(self):
        enter_calls.append(1)
        return self

    def _exit(self, *exc):
        exit_calls.append(exc)
        return False

    loader_pre = object.__new__(DeepSeekWeightLoader)
    loader_pre.dspark = True
    loader_pre.global_kv_tap_checkpoint = tmp_path / "does_not_exist"
    loader_pre._global_kv_tap_info = None
    loader_pre._global_kv_tap_bf16_overrides = {}
    loader_pre._global_kv_tap_tensors = {}
    loader_pre._overlay_storage_ptrs = set()
    loader_pre._exl3_cache = SimpleNamespace(clear=lambda: None)
    loader_pre._expert_scale_scratch = {}

    with (
        patch("hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader.__enter__", _enter),
        patch("hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader.__exit__", _exit),
    ):
        with pytest.raises(FileNotFoundError):
            DeepSeekWeightLoader.__enter__(loader_pre)
    assert len(enter_calls) == 0 and len(exit_calls) == 0

    # Case B: post-enter error (missing base checkpoint target key) MUST unwind base __exit__ & close().
    loader_post = object.__new__(DeepSeekWeightLoader)
    loader_post.dspark = True
    loader_post.global_kv_tap_checkpoint = stage1_bundle
    loader_post._global_kv_tap_info = None
    loader_post._global_kv_tap_bf16_overrides = {}
    loader_post._global_kv_tap_tensors = {}
    loader_post._overlay_storage_ptrs = set()
    loader_post._sources = {}  # intentionally missing base MTP targets
    loader_post.prefixes = None
    loader_post._exl3_cache = SimpleNamespace(clear=lambda: None)
    loader_post._expert_scale_scratch = {}

    with (
        patch("hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader.__enter__", _enter),
        patch("hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader.__exit__", _exit),
    ):
        with pytest.raises(ValueError, match="missing expected Stage-1 MTP override target"):
            DeepSeekWeightLoader.__enter__(loader_post)
    assert len(enter_calls) == 1
    assert len(exit_calls) == 1
    assert not loader_post._global_kv_tap_tensors
    assert not loader_post._overlay_storage_ptrs


# ---------------------------------------------------------------------------
# Existing invariants: capture before _map_indexed_once, records[4], SM89 guard,
# full 512-index Stage-1 cold/warm CPU tap, SM103 guard, batch<16 gate
# ---------------------------------------------------------------------------


def test_prepared_layer_forwards_capture_in_all_three_paths():
    for name, fn in (
        ("__call__", PreparedLayer.__call__),
        ("_run", PreparedLayer._run),
        ("_run_row_shard_roce", PreparedLayer._run_row_shard_roce),
        ("_run_row_shard_dma", PreparedLayer._run_row_shard_dma),
    ):
        assert "committed_selected_capture" in inspect.signature(fn).parameters, f"{name} missing capture"

    for method_name in ("__call__", "_run", "run_prefix", "run_shard_mla_wo_source"):
        sig = inspect.signature(getattr(PreparedAttention, method_name))
        assert "committed_selected_capture" in sig.parameters

    attn_src = Path(inspect.getsourcefile(PreparedAttention)).read_text(encoding="utf-8")
    for method_name in ("def run_shard_mla_wo_source", "def run_prefix", "def _run("):
        start = attn_src.index(method_name)
        nxt = attn_src.find("\n    def ", start + len(method_name))
        body = attn_src[start:] if nxt < 0 else attn_src[start:nxt]
        assert body.index("committed_selected_capture.append(") < body.index("self._map_indexed_once(")


def test_prepared_decoder_commit_preserves_records3_and_handles_copy_draft_verify():
    state = GlobalKVIndexState.allocate(8, "cpu", topk=512)
    dec = object.__new__(PreparedDecoder)
    dec.window_commit = lambda *a, **kw: None
    dec.layers = ()
    dec.table_requests = SimpleNamespace(commit=lambda *a, **kw: None)
    dec.global_kv_index_state = state
    dec.global_kv_index_sync = None
    dec._global_kv_to_local_row = None
    dec.weights = SimpleNamespace(shard=TensorParallelShard(0, 1))

    qsl = torch.tensor([0, 32, 64], dtype=torch.int32)
    counts = torch.tensor([19, 3], dtype=torch.int32)
    state_rows = torch.tensor([4, 1], dtype=torch.int32)
    meta = SimpleNamespace(query_start_loc=qsl, state_rows=state_rows, starts=torch.tensor([100, 200]))
    logical_sel = torch.arange(64, dtype=torch.int32)[:, None].repeat(1, 512) + 10
    sentinel_angles = torch.ones((64, 64), dtype=torch.float32)

    records_5 = ("staging", (), "raw_history", sentinel_angles, logical_sel)
    assert records_5[3] is sentinel_angles
    dec.commit(counts, records_5, meta)
    assert torch.equal(state.indices[4], logical_sel[18])
    assert torch.equal(state.indices[1], logical_sel[34])

    state.reset()
    records_4 = ("staging", (), "raw_history", sentinel_angles)
    dec.commit(counts, records_4, meta)
    assert bool((state.indices == -1).all())


def test_sm89_rejects_fused_q_angles_while_sm120_sm121_allow():
    with patch("torch.cuda.get_device_capability", return_value=(8, 9)):
        assert supports_fused_q_angles(device="cuda:0") is False
    with patch("torch.cuda.get_device_capability", return_value=(12, 0)):
        assert supports_fused_q_angles(device="cuda:0") is True
    with patch("torch.cuda.get_device_capability", return_value=(12, 1)):
        assert supports_fused_q_angles(device="cuda:0") is True
    assert supports_fused_q_angles(device="cpu") is False


def test_full_stage1_512_index_cold_and_warm_cpu_tap():
    """Run exact Stage-1 (dim=5120, H=16, D=512, k_sel=512) CPU tap on all-(-1) cold and warm KV."""
    tap_w = GlobalKVTapWeights.from_tensors(_make_stage1_tap_tensors(seed=7), "cpu")
    fake_rotary = SimpleNamespace(frequencies={True: torch.linspace(0.01, 0.5, 32, dtype=torch.float32)})
    latent_page = torch.zeros((2, 128 * 288), dtype=torch.uint8)
    rec_off = 3 * 288
    latent_page[0, rec_off : rec_off + 256] = 0x22
    latent_page[0, rec_off + 256 : rec_off + 288] = 0x38

    tap = PreparedGlobalKVTap(tap_w, latent_page, fake_rotary, page_size=128)
    hidden = torch.randn((2, STAGE1_DIM), dtype=torch.bfloat16)
    positions = torch.tensor([10, 11], dtype=torch.int64)
    starts = torch.tensor([10], dtype=torch.int64)
    page_table = torch.tensor([[0, 1]], dtype=torch.int32)

    cold_idx = torch.full((1, 512), -1, dtype=torch.int32)
    delta_cold = tap(hidden, positions=positions, starts=starts, page_table=page_table, selected_indices=cold_idx)
    assert bool(torch.isfinite(delta_cold).all())
    assert float(delta_cold.abs().max().item()) == 0.0

    warm_idx = torch.full((1, 512), -1, dtype=torch.int32)
    warm_idx[0, 0] = 3
    kv, kv_valid = dequantize_dsv41_global_kv_cpu(latent_page, page_table, warm_idx, starts, page_size=128)
    assert bool(kv_valid[0, 0].item()) and not bool(kv_valid[0, 1:].any().item())
    assert float(kv[0, 0].float().mean().item()) == pytest.approx(1.0, abs=1e-3)
    delta_warm = tap(hidden, positions=positions, starts=starts, page_table=page_table, selected_indices=warm_idx)
    assert bool(torch.isfinite(delta_warm).all())
    assert float(delta_warm.abs().max().item()) > 0.0


def test_sm103_guards_manifest_and_default_off_invariance(stage1_bundle):
    spec = SpeculationParameters(
        draft_tokens=7,
        max_draft_tokens=7,
        packed_verification=True,
        draft_prefix_selection="gpu",
    )

    base_payload = _preparation_identity_payload({"a": 1}, ["h0"], world_size=4)
    assert "global_kv_tap_sha256" not in base_payload
    tap_payload = _preparation_identity_payload({"a": 1}, ["h0"], world_size=4, global_kv_tap_sha256="abc123")
    assert tap_payload["global_kv_tap_sha256"] == "abc123"

    params_tap = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
        global_kv_tap_checkpoint=str(stage1_bundle),
    )
    with pytest.raises(ValueError, match="SM103.*--global-kv-tap-checkpoint"):
        PreparationConfig(
            parameters=params_tap,
            devices=(0, 1, 2, 3),
            preparation_capabilities=((10, 3),),
        )

    cfg_ok = PreparationConfig(
        parameters=params_tap,
        devices=(0, 1, 2, 3),
        preparation_capabilities=((8, 9), (10, 3), (12, 0), (12, 1)),
    )
    assert cfg_ok.global_kv_tap_checkpoint == str(stage1_bundle)

    with patch("hyperflare_recipes.components.sm103.is_sm103", return_value=True):
        with pytest.raises(ValueError, match="--global-kv-tap-checkpoint"):
            _validate_live_device_sm103_flags(cfg_ok, torch.device("cpu"))
    with patch("hyperflare_recipes.components.sm103.is_sm103", return_value=False):
        _validate_live_device_sm103_flags(cfg_ok, torch.device("cpu"))

    gpu_sm103 = SimpleNamespace(capability=(10, 3), total_bytes=180 << 30, free_bytes=170 << 30, integrated=False)
    gpu_sm121 = SimpleNamespace(capability=(12, 1), total_bytes=120 << 30, free_bytes=110 << 30, integrated=True)
    gpu_sm89 = SimpleNamespace(capability=(8, 9), total_bytes=48 << 30, free_bytes=45 << 30, integrated=False)
    ctx_sm103 = ParameterContext(recipe=RECIPE, checkpoint=None, root=params_tap, gpus=(gpu_sm103,) * 4, world_size=4)
    with pytest.raises(UsageError, match="SM103"):
        params_tap.validate(ctx_sm103)

    ctx_sm121 = ParameterContext(recipe=RECIPE, checkpoint=None, root=params_tap, gpus=(gpu_sm121,) * 4, world_size=4)
    params_tap.validate(ctx_sm121)

    params_sm89 = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(),
        mla_compute_mode="auto",
        global_kv_tap_checkpoint=str(stage1_bundle),
    )
    ctx_sm89 = ParameterContext(recipe=RECIPE, checkpoint=None, root=params_sm89, gpus=(gpu_sm89,) * 8, world_size=8)
    params_sm89.validate(ctx_sm89)

    params_off = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
    )
    entries_off = dict((k, (s, v)) for k, s, v in params_off.manifest_parameters(ctx_sm121))
    assert "deepseek41.global_kv_tap_sha256" not in entries_off

    entries_on = dict((k, (s, v)) for k, s, v in params_tap.manifest_parameters(ctx_sm121))
    assert "deepseek41.global_kv_tap_sha256" in entries_on
    assert entries_on["deepseek41.global_kv_tap_sha256"][0] == ParameterScope.DRAFT_WEIGHT
    assert entries_on["deepseek41.global_kv_tap_sha256"][1] == inspect_global_kv_tap_checkpoint(stage1_bundle)["checkpoint_sha256"]


def test_prepare_draft_batch_gate_and_default_off():
    captured = []

    def _fake_draft(*args, **kwargs):
        captured.append(kwargs)
        return "ok"

    idx_state = GlobalKVIndexState.allocate(32, "cpu", topk=512)
    with patch("hyperflare_recipes.recipes.deepseek41.bootstrap.PreparedDraft", side_effect=_fake_draft):
        for batch in (1, 2, 4, 8, 16, 32):
            meta = SimpleNamespace(starts=torch.zeros(batch, dtype=torch.int32))
            _prepare_draft(
                "w", "s", meta, "p",
                draft_vocabulary_runtime="rt",
                global_kv_index_state=idx_state,
            )
            assert captured[-1]["use_global_kv_tap"] is (batch < 16)
        meta1 = SimpleNamespace(starts=torch.zeros(1, dtype=torch.int32))
        _prepare_draft(
            "w", "s", meta1, "p",
            draft_vocabulary_runtime="rt",
            global_kv_index_state=None,
        )
        assert captured[-1]["use_global_kv_tap"] is False


# ---------------------------------------------------------------------------
# Independent review Round 2 targeted regressions (P1 #1–5, P2 #6–8)
# ---------------------------------------------------------------------------


def test_r2_p1_1_base_model_kv_geometry_and_ratio2_rejection():
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )

    tap_w = GlobalKVTapWeights.from_tensors(_make_stage1_tap_tensors(seed=11), "cpu")
    base_text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "compress_ratios": [*QUALIFIED_ENCODER_SCHEDULE["compress_ratios"], 0, 0, 0],
    }
    good_cfg = ModelConfig(base_text, {})
    good_page = torch.zeros((2, 128 * 288), dtype=torch.uint8)
    validate_target_global_kv_geometry(good_cfg, tap_w, latent_page=good_page, page_size=128)

    # Ratio-2 at layers 20..39 produces 64 records/page (18,432 B) -> MUST be rejected.
    ratio2_text = {
        **base_text,
        "compress_ratios": [0, 0] + [2] * 38 + [0, 0, 0],
    }
    ratio2_cfg = ModelConfig(ratio2_text, {})
    with pytest.raises(ValueError, match="compression ratio=1"):
        validate_target_global_kv_geometry(ratio2_cfg, tap_w)

    # Layer 36 indexing a different KV source (layer 30 instead of layer 20) -> MUST be rejected.
    split_kv_text = {
        **base_text,
        "kv_source_layer_ids": [2, 8, 14, 20, 30],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 30, 32, 36],
    }
    with pytest.raises(ValueError, match="selector layer 36 to index ratio=1 KV source layer 20"):
        validate_target_global_kv_geometry(ModelConfig(split_kv_text, {}), tap_w)

    # Mismatched index_topk -> MUST be rejected.
    bad_topk_text = {**base_text, "index_topk": 256}
    with pytest.raises(ValueError, match="index_topk=256"):
        validate_target_global_kv_geometry(ModelConfig(bad_topk_text, {}), tap_w)

    # Physical ratio-2 page width (64 * 288) rejected by BOTH validator and PreparedGlobalKVTap.
    ratio2_page = torch.zeros((2, 64 * 288), dtype=torch.uint8)
    with pytest.raises(ValueError, match="width 36864 B"):
        validate_target_global_kv_geometry(good_cfg, tap_w, latent_page=ratio2_page, page_size=128)
    fake_rotary = SimpleNamespace(frequencies={True: torch.linspace(0.01, 0.5, 32, dtype=torch.float32)})
    with pytest.raises(ValueError, match="width 36864 B"):
        PreparedGlobalKVTap(tap_w, ratio2_page, fake_rotary, page_size=128)


def test_r2_p1_2_safetensors_rejects_duplicate_json_keys_overlaps_holes_trailer():
    def _pack(header_json: str, payload: bytes) -> bytes:
        hb = header_json.encode("utf-8")
        return struct.pack("<Q", len(hb)) + hb + payload

    # Valid contiguous [0, 8] + [8, 16] passes.
    ok_raw = _pack(
        '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
        '"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}',
        b"\x00" * 16,
    )
    _, entries = _parse_safetensors_header(ok_raw, "ok")
    assert set(entries) == {"a", "b"}

    # Duplicate JSON key within one header -> rejected.
    dup_json = _pack(
        '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
        '"a":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}',
        b"\x00" * 16,
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        _parse_safetensors_header(dup_json, "dup")

    # Overlapping payload ranges (identical offsets [0, 8]) -> rejected.
    overlap_raw = _pack(
        '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
        '"b":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}',
        b"\x00" * 8,
    )
    with pytest.raises(ValueError, match="overlaps preceding payload range"):
        _parse_safetensors_header(overlap_raw, "overlap")

    # Unreferenced gap/hole [8, 16) -> rejected.
    hole_raw = _pack(
        '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
        '"b":{"dtype":"F32","shape":[2],"data_offsets":[16,24]}}',
        b"\x00" * 24,
    )
    with pytest.raises(ValueError, match="unreferenced payload gap"):
        _parse_safetensors_header(hole_raw, "hole")

    # Trailing unreferenced bytes [16, 24) -> rejected.
    trailer_raw = _pack(
        '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
        '"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}',
        b"\x00" * 24,
    )
    with pytest.raises(ValueError, match="trailing unreferenced payload bytes"):
        _parse_safetensors_header(trailer_raw, "trailer")


def test_r2_p1_3_immutable_record_no_reresolve_and_require_checksums(stage1_bundle, tmp_path):
    # Bundle with NO checksum declarations (no files_sha256 and no SHA256SUMS) MUST fail closed.
    no_cs_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "no_checksums")
    cfg_p = no_cs_dir / "global_kv_tap_config.json"
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    del cfg_d["files_sha256"]
    cfg_p.write_text(json.dumps(cfg_d, indent=2), encoding="utf-8")
    (no_cs_dir / "SHA256SUMS").unlink()
    with pytest.raises(ValueError, match="usable checksum coverage"):
        inspect_global_kv_tap_checkpoint(no_cs_dir, verify_sha256=True)

    # Even if a file is replaced by a symlink mid-verification (after first read), composite digest
    # and deserialized tensors MUST come strictly from the single-read immutable record.
    race_dir = _clone_bundle_dir(stage1_bundle, tmp_path / "race")
    expected_snap = load_verified_stage1_snapshot(race_dir, verify_sha256=True)
    decoy_path = race_dir / "decoy.safetensors"
    decoy_path.write_bytes(b"DECOY_BYTES_NEVER_READ")

    orig_read_bytes = Path.read_bytes
    swapped = {"done": False}

    def _swap_after_tap_read(self: Path):
        data = orig_read_bytes(self)
        if not swapped["done"] and self.name == "global_kv_tap.safetensors":
            swapped["done"] = True
            self.unlink()
            self.symlink_to(decoy_path.name)
        return data

    with patch.object(Path, "read_bytes", _swap_after_tap_read):
        raced_snap = load_verified_stage1_snapshot(race_dir, verify_sha256=True)
    assert swapped["done"] is True
    assert raced_snap.checkpoint_sha256 == expected_snap.checkpoint_sha256
    assert torch.equal(
        raced_snap.tensors["mtp.2.global_kv_tap.attn_sink"],
        expected_snap.tensors["mtp.2.global_kv_tap.attn_sink"],
    )


def test_r2_p1_4_fp8_markov_ignores_unverified_base_checkpoint_tensors(stage1_bundle):
    """When verified overlay omits fp8_values/fp8_scale, base checkpoint FP8 pair MUST be ignored."""
    snap = load_verified_stage1_snapshot(stage1_bundle, verify_sha256=True)
    # Build overlay tensors WITHOUT the optional lossless FP8 Markov pair.
    overlay_no_fp8 = {
        k: v
        for k, v in snap.tensors.items()
        if k not in STAGE1_OPTIONAL_LOSSLESS_MARKOV_SPECS
    }
    # Combined _sources contains stray unverified base FP8 Markov tensors with sentinel values.
    poison_vals = torch.full((129280, 256), 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn)
    poison_scale = torch.full((129280,), 999.0, dtype=torch.float32)
    combined_sources = {
        **overlay_no_fp8,
        "mtp.2.markov_head.head.fp8_values": poison_vals,
        "mtp.2.markov_head.head.fp8_scale": poison_scale,
    }
    shard = TensorParallelShard(0, 4)

    class _OverlayNoFp8Loader:
        def __init__(self):
            self.config = SimpleNamespace(draft=SimpleNamespace(layers=3), text={"hidden_size": 5120})
            self.shard = shard
            self.block_size = 32
            self.device = torch.device("cpu")
            self.global_kv_tap_checkpoint = stage1_bundle
            self._global_kv_tap_info = snap.info
            self._global_kv_tap_tensors = overlay_no_fp8
            self._sources = combined_sources

        def load_tensor(self, name, *, dtype=None, **kw):
            assert "fp8_values" not in name and "fp8_scale" not in name
            t = self._sources.get(name)
            if t is None:
                return torch.zeros((4,), dtype=torch.bfloat16)
            return t.to(dtype=dtype) if dtype is not None else t.clone()

        def load_padded_tensor(self, name, *, rows, temporary=False):
            assert "fp8_values" not in name and "fp8_scale" not in name
            src = self._sources[name]
            r0, r1 = rows
            out = torch.zeros((r1 - r0, *src.shape[1:]), dtype=src.dtype)
            cnt = max(0, min(r1, src.shape[0]) - r0)
            if cnt > 0:
                out[:cnt].copy_(src[r0 : r0 + cnt])
            return out

        def load_linear(self, name, **kw):
            return f"linear:{name}"

        def load_linear_group(self, names, **kw):
            return f"group:{names}"

        def load_layer(self, i, draft=False):
            return f"layer:{i}:{draft}"

    draft = DSparkWeights.load(
        _OverlayNoFp8Loader(),
        vocabulary_parallel_sampling=True,
        markov_head_quantization="fp8",
    )
    # Must return the verified overlay BF16 tensor (to be quantized by ModelWeights.load), NOT poison FP8!
    assert isinstance(draft.markov_head, torch.Tensor)
    assert draft.markov_head.dtype == torch.bfloat16


def test_r2_p1_5_prepare_closes_prepared_group_on_digest_error(stage1_bundle, tmp_path):
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe

    spec = SpeculationParameters(
        draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
    )
    params = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
        global_kv_tap_checkpoint=str(stage1_bundle),
    )
    gpu_sm121 = SimpleNamespace(capability=(12, 1), total_bytes=120 << 30, free_bytes=110 << 30, integrated=True)
    plan = SimpleNamespace(
        parameters=params,
        speculation=spec,
        checkpoint=None,
        gpus=(gpu_sm121,) * 4,
        world_size=4,
        minimum_pages=8,
        declared_context=1048576,
        snapshots=128,
        costs=SimpleNamespace(state_row_bytes=3_043_840),
        headroom_bytes=0,
        reserve_bytes=0,
        tuning_replica=0,
        recipe=RECIPE,
        parameter_context=ParameterContext(recipe=RECIPE, checkpoint=None, root=params, gpus=(gpu_sm121,) * 4, world_size=4),
    )

    for bad_ranks, match in (
        (
            [
                SimpleNamespace(server_config={}, memory_report={"global_kv_tap_sha256": "a" * 64}),
                SimpleNamespace(server_config={}, memory_report={"global_kv_tap_sha256": "b" * 64}),
            ],
            "digest mismatch across prepared ranks",
        ),
        (
            [
                SimpleNamespace(server_config={}, memory_report={}),
                SimpleNamespace(server_config={}, memory_report={}),
            ],
            "without a verified loaded checkpoint digest",
        ),
    ):
        closed = []
        fake_prepared = SimpleNamespace(ranks=bad_ranks, close=lambda: closed.append(True))
        with (
            patch("ignition.preparation.rank_group.prepare_group", return_value=fake_prepared),
            patch(
                "hyperflare_recipes.recipes.deepseek41.recipe.common_preparation_kwargs",
                return_value={
                    "parameters": params,
                    "preparation_capabilities": ((12, 1),),
                    "tuning_replica": 0,
                    "context": 1048576,
                    "snapshot_budget_bytes": 128 * 3_043_840,
                    "headroom_bytes": 0,
                    "retain_graphs": False,
                    "kernel_cache": None,
                },
            ),
        ):
            with pytest.raises(RuntimeError, match=match):
                ds41_recipe.prepare(
                    tmp_path,
                    plan,
                    compile_forwards=False,
                    kernel_cache=None,
                    progress=None,
                )
        assert closed == [True], f"prepared.close() must be called on error ({match})"


def test_r2_p2_6_default_off_selected_names_and_plan_to_dict(stage1_bundle):
    # 1. Base checkpoint _selected_names MUST filter out embedded global_kv_tap & fp8 Markov tensors.
    base_names = {
        "layers.0.attn.wq_a.weight",
        "mtp.0.main_proj.weight",
        "mtp.2.markov_head.head.weight",
        "mtp.2.markov_head.head.fp8_values",
        "mtp.2.markov_head.head.fp8_scale",
        "mtp.2.global_kv_tap.in_norm.weight",
        "mtp.2.global_kv_tap.attn_sink",
    }
    loader = object.__new__(DeepSeekWeightLoader)
    loader.dspark = True
    loader.trellismx_source = None
    with patch(
        "hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader._selected_names",
        return_value=base_names,
    ):
        selected = DeepSeekWeightLoader._selected_names(loader)
    assert "mtp.0.main_proj.weight" in selected
    assert "mtp.2.markov_head.head.weight" in selected
    assert not any(".global_kv_tap." in n for n in selected)
    assert "mtp.2.markov_head.head.fp8_values" not in selected
    assert "mtp.2.markov_head.head.fp8_scale" not in selected

    # 2. Serialized plan to_dict() omits global_kv_tap_checkpoint when None, retains when set.
    p_off = DeepSeek41Parameters()
    assert "global_kv_tap_checkpoint" not in p_off.to_dict()
    p_on = DeepSeek41Parameters(global_kv_tap_checkpoint=str(stage1_bundle))
    assert p_on.to_dict()["global_kv_tap_checkpoint"] == str(stage1_bundle)


def test_r2_p2_8_extractor_cache_key_separates_revisions_and_index():
    env_script = os.environ.get("FLARE_TEST_STAGE1_EXTRACTOR")
    script_path = Path(env_script) if env_script else None
    if script_path is None or not script_path.is_file():
        pytest.skip("external extractor script not mounted (set FLARE_TEST_STAGE1_EXTRACTOR)")
    import importlib.util

    spec = importlib.util.spec_from_file_location("extract_localspark_stage1", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Mutable branch/tag/short refs MUST be rejected before cache key or URL construction.
    for bad_rev in ("gb202", "main", "HEAD", "fd61330db966", "g" * 40, ""):
        with pytest.raises(ValueError, match="immutable 40-hex commit SHA"):
            mod.validate_pinned_commit_sha(bad_rev)
        with pytest.raises(ValueError, match="immutable 40-hex commit SHA"):
            mod.range_cache_namespace("org/repo-a", bad_rev, "idxhash1")

    rev1 = "fd61330db9663c027c82c19da7f3bbd8cb89b7c1"
    rev2 = "0123456789abcdef0123456789abcdef01234567"
    assert mod.validate_pinned_commit_sha(rev1.upper()) == rev1
    ns_base = mod.range_cache_namespace("org/repo-a", rev1, "idxhash1")
    ns_repo = mod.range_cache_namespace("org/repo-b", rev1, "idxhash1")
    ns_rev = mod.range_cache_namespace("org/repo-a", rev2, "idxhash1")
    ns_idx = mod.range_cache_namespace("org/repo-a", rev1, "idxhash2")
    assert len({ns_base, ns_repo, ns_rev, ns_idx}) == 4
    assert ns_base == mod.range_cache_namespace("org/repo-a", rev1.upper(), "idxhash1")


# ---------------------------------------------------------------------------
# Round 5 (P2 #7): GlobalKVIndexState VMM-backed natively in ContinuationPool
# ---------------------------------------------------------------------------


def test_r5_p2_7_global_kv_index_state_vmm_backed_in_continuation_pool():
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_bootstrap
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool, continuation_layout
    from ignition.components.state import gather_rows

    full_text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "compress_ratios": [*QUALIFIED_ENCODER_SCHEDULE["compress_ratios"], 0, 0, 0],
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 8,
        "dspark_noise_token_id": 0,
        "dspark_target_layer_ids": [0, 19, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    cfg = ModelConfig(full_text, {})

    # 1. continuation_layout guards & exact 2,048 B region geometry + draft-prefix naming.
    with pytest.raises(ValueError, match="requires dspark=True"):
        continuation_layout(cfg, dspark=False, global_kv_tap=True)
    layout_off = continuation_layout(cfg, dspark=True, global_kv_tap=False)
    layout_on = continuation_layout(cfg, dspark=True, global_kv_tap=True)
    assert layout_off.row_bytes == 3_043_840
    assert layout_on.row_bytes == 3_045_888 == layout_off.row_bytes + GLOBAL_KV_INDEX_ROW_BYTES
    region = layout_on.region("draft_global_kv_indices")
    assert region.name.startswith("draft")  # Excluded automatically on -no-mtp maintenance graphs.
    assert region.shape == (512,) and region.dtype == torch.int32 and region.nbytes == 2048
    assert region.offset % 256 == 0
    assert default_dspark_snapshot_capacity(global_kv_tap=True) == layout_on.snapshot_capacity()

    # 2. ContinuationPool allocation aliases reserved_backing directly (zero separate GPU allocation).
    pool = ContinuationPool.allocate(cfg, slots=24, pages=4, device="cpu", dspark=True, global_kv_tap=True)
    view = pool.global_kv_indices()
    assert view.shape == (24, 512)
    assert view.dtype == torch.int32
    assert view.stride(1) == 1
    assert view.stride(0) == layout_on.row_bytes // 4
    assert view.untyped_storage().data_ptr() == pool.reserved_backing.untyped_storage().data_ptr()

    # 3. Simulate partial VMM backing (memory_capacity[0] = 6 of 24 reserved rows) with canary
    #    values in unbacked rows 6..23; verify zero unbacked-row touches across all operations.
    canary = 777_777
    view.fill_(canary)
    pool.memory_capacity[0] = 6

    # reset=False (tight_tp3_resident unmapped-dynamic-during-compile mode) performs zero writes.
    state_deferred = GlobalKVIndexState.from_pool(pool, reset=False)
    assert torch.all(view == canary)

    # reset=True (and pool.clear_for_preparation()) initialize ONLY rows 0..5 to -1.
    state = GlobalKVIndexState.from_pool(pool, reset=True)
    assert torch.all(state.indices[:6] == -1)
    assert torch.all(state.indices[6:] == canary)
    pool.backing[:6].fill_(42)
    pool.clear_for_preparation()
    assert torch.all(pool.backing[:6, :region.offset] == 0)
    assert torch.all(state.indices[:6] == -1)
    assert torch.all(state.indices[6:] == canary)

    # commit() writes backed row 3 and refuses to touch unbacked row 10 (>= memory_capacity[0]).
    selected = torch.arange(2 * 512, dtype=torch.int32).view(2, 512)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        state_rows=torch.tensor([3, 10], dtype=torch.int64),
    )
    counts = torch.tensor([1, 1], dtype=torch.int32)
    state.commit(selected, counts, meta)
    assert torch.equal(state.indices[3], selected[0])
    assert torch.all(state.indices[10] == canary)

    # load() returns row 3's committed indices and -1 for unbacked row 10 and OOB row -1.
    loaded = state.load(torch.tensor([3, 10, -1], dtype=torch.int64))
    assert torch.equal(loaded[0], selected[0])
    assert torch.all(loaded[1] == -1)
    assert torch.all(loaded[2] == -1)

    # gather_rows works cleanly on the strided 2D ContinuationPool view.
    gathered = torch.empty((1, 512), dtype=torch.int32)
    gather_rows(pool.global_kv_indices(), torch.tensor([3], dtype=torch.int64), gathered)
    assert torch.equal(gathered[0], selected[0])

    # clear_admitted_rows() clears backed row 3 and refuses to touch unbacked row 15.
    state.clear_admitted_rows(
        admission_slots=torch.tensor([0, 1], dtype=torch.int64),
        admission_count=torch.tensor([2], dtype=torch.int32),
        request_state_rows=torch.tensor([[3, 0], [15, 0]], dtype=torch.int64),
        command_errors=torch.tensor([0, 0], dtype=torch.int32),
        admission_errors=torch.tensor([0, 0], dtype=torch.int32),
        capacity=2,
    )
    assert torch.all(state.indices[3] == -1)
    assert torch.all(state.indices[15] == canary)

    # Simulate Helios runtime VMM STATE_ROWS growth (memory_capacity[0]: 6 -> 12):
    # row 10 immediately becomes writable and readable without reallocation!
    pool.memory_capacity[0] = 12
    state.commit(selected, counts, meta)
    loaded_grown = state.load(torch.tensor([3, 10, 15], dtype=torch.int64))
    assert torch.equal(loaded_grown[0], selected[0])
    assert torch.equal(loaded_grown[1], selected[1])
    assert torch.all(loaded_grown[2] == -1)

    # 4. Bootstrap wiring contract: from_pool only, zero eager GlobalKVIndexState.allocate,
    #    zero duplicate benchmark resource registration aliasing ContinuationPool.
    boot_src = inspect.getsource(ds41_bootstrap)
    assert "GlobalKVIndexState.from_pool(pool, reset=not bool(unbacked_dynamic))" in boot_src
    assert "GlobalKVIndexState.allocate(" not in boot_src
    assert 'register_benchmark_resource(\n                "global_kv_indices"' not in boot_src
    assert '"global_kv_indices"' not in boot_src
    assert state_deferred.indices.data_ptr() == state.indices.data_ptr()


# ---------------------------------------------------------------------------
# Round 6: Fused map_slots_table kernel & PreparedGlobalKVTap memory_capacity guard
# ---------------------------------------------------------------------------


def test_r6_fused_map_slots_enforces_memory_capacity_on_both_launch_paths():
    from hyperflare_recipes.recipes.deepseek41 import dspark as ds41_dspark
    from hyperflare_recipes.recipes.deepseek41 import global_kv_tap as gkt_mod
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

    # 1. GlobalKVIndexState.memory_capacity property exposure.
    standalone = GlobalKVIndexState.allocate(8, "cpu", topk=512)
    assert standalone.memory_capacity is None

    full_text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "compress_ratios": [*QUALIFIED_ENCODER_SCHEDULE["compress_ratios"], 0, 0, 0],
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 8,
        "dspark_noise_token_id": 0,
        "dspark_target_layer_ids": [0, 19, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    cfg = ModelConfig(full_text, {})
    pool = ContinuationPool.allocate(cfg, slots=24, pages=4, device="cpu", dspark=True, global_kv_tap=True)
    pool.memory_capacity[0] = 6
    pooled_state = GlobalKVIndexState.from_pool(pool)
    assert pooled_state.memory_capacity is pool.memory_capacity

    # 2. PreparedGlobalKVTap validates and stores memory_capacity.
    tap_w = GlobalKVTapWeights.from_tensors(_make_stage1_tap_tensors(seed=7), "cpu")
    latent_page = torch.zeros((4, 128 * 288), dtype=torch.uint8)
    fake_rotary = SimpleNamespace(frequencies={True: torch.ones((32,), dtype=torch.float32)})
    with pytest.raises(ValueError, match="memory_capacity"):
        PreparedGlobalKVTap(
            tap_w, latent_page, fake_rotary, page_size=128, memory_capacity=torch.tensor([6], dtype=torch.int32)
        )
    tap = PreparedGlobalKVTap(
        tap_w, latent_page, fake_rotary, page_size=128, memory_capacity=pooled_state.memory_capacity
    )
    assert tap._memory_capacity is pool.memory_capacity

    # 3. Verify BOTH launch paths (_has_aux_stream=True and _has_aux_stream=False) forward
    #    memory_capacity and HAS_CAPACITY=True (and False when use_state_table=False or None).
    class _StopAfterMapSlots(RuntimeError):
        pass

    x_norm = torch.zeros((2, tap.dim), dtype=torch.bfloat16)
    positions = torch.tensor([10, 11], dtype=torch.int64)
    starts = torch.tensor([10], dtype=torch.int64)
    page_table = torch.zeros((1, 4), dtype=torch.int32)
    state_rows = torch.tensor([3], dtype=torch.int64)

    # Path A: aux-stream custom op path (_has_aux_stream = True).
    aux_calls = []

    def _fake_start(*args):
        aux_calls.append(args)
        raise _StopAfterMapSlots()

    tap._has_aux_stream = True
    tap._aux_stream_handle = 12345
    with patch.object(gkt_mod, "_start_global_kv_tap_map_slots", side_effect=_fake_start):
        with pytest.raises(_StopAfterMapSlots):
            tap._forward_b12x_mla_fused(
                x_norm,
                positions=positions,
                starts=starts,
                page_table=page_table,
                index_src=pooled_state.indices,
                state_rows=state_rows,
                use_state_table=True,
                batch=1,
                k_sel=512,
            )
        # Call-time memory_capacity override (e.g. from forward_fused_draft_tail when tap._memory_capacity is None).
        tap._memory_capacity = None
        override_cap = torch.tensor([9, 4], dtype=torch.int64)
        with pytest.raises(_StopAfterMapSlots):
            tap._forward_b12x_mla_fused(
                x_norm,
                positions=positions,
                starts=starts,
                page_table=page_table,
                index_src=pooled_state.indices,
                state_rows=state_rows,
                use_state_table=True,
                batch=1,
                k_sel=512,
                memory_capacity=override_cap,
            )
        # Direct selected_indices (use_state_table=False) -> has_capacity=False.
        with pytest.raises(_StopAfterMapSlots):
            tap._forward_b12x_mla_fused(
                x_norm,
                positions=positions,
                starts=starts,
                page_table=page_table,
                index_src=torch.full((1, 512), -1, dtype=torch.int32),
                state_rows=None,
                use_state_table=False,
                batch=1,
                k_sel=512,
                memory_capacity=override_cap,
            )

    assert len(aux_calls) == 3
    # args layout: (idx_c, srows_c, cap_c, pt_c, starts_c, ..., use_state_table[-3], has_capacity[-2], handle[-1])
    assert aux_calls[0][2] is pool.memory_capacity and aux_calls[0][-3] is True and aux_calls[0][-2] is True
    assert aux_calls[1][2] is override_cap and aux_calls[1][-3] is True and aux_calls[1][-2] is True
    assert aux_calls[2][-3] is False and aux_calls[2][-2] is False

    # Path B: direct Triton launch path (_has_aux_stream = False).
    triton_calls = []

    class _FakeGridLauncher:
        def __init__(self, kernel):
            self._kernel = kernel

        def __getitem__(self, _grid):
            def _launch(*args, **kwargs):
                triton_calls.append((self._kernel, args, kwargs))
                raise _StopAfterMapSlots()
            return _launch

    tap._has_aux_stream = False
    tap._memory_capacity = pool.memory_capacity
    with patch("torch.library.wrap_triton", side_effect=_FakeGridLauncher):
        with pytest.raises(_StopAfterMapSlots):
            tap._forward_b12x_mla_fused(
                x_norm,
                positions=positions,
                starts=starts,
                page_table=page_table,
                index_src=pooled_state.indices,
                state_rows=state_rows,
                use_state_table=True,
                batch=1,
                k_sel=512,
            )
        tap._memory_capacity = None
        with pytest.raises(_StopAfterMapSlots):
            tap._forward_b12x_mla_fused(
                x_norm,
                positions=positions,
                starts=starts,
                page_table=page_table,
                index_src=pooled_state.indices,
                state_rows=state_rows,
                use_state_table=True,
                batch=1,
                k_sel=512,
            )

    assert len(triton_calls) == 2
    assert triton_calls[0][0] is gkt_mod._global_kv_tap_map_slots_table_kernel
    assert triton_calls[0][1][2] is pool.memory_capacity
    assert triton_calls[0][2]["USE_STATE_TABLE"] is True
    assert triton_calls[0][2]["HAS_CAPACITY"] is True
    assert triton_calls[1][2]["USE_STATE_TABLE"] is True
    assert triton_calls[1][2]["HAS_CAPACITY"] is False

    # 4. Source & signature contracts: Triton kernel + custom op + dspark wiring.
    kernel_src = inspect.getsource(gkt_mod._global_kv_tap_map_slots_table_kernel.fn)
    assert "HAS_CAPACITY: tl.constexpr" in kernel_src
    assert "tl.minimum(tl.load(MemoryCapacity).to(tl.int64), cap_i64)" in kernel_src
    assert "valid_srow = (srow >= 0) & (srow < limit)" in kernel_src
    start_src = inspect.getsource(gkt_mod._start_global_kv_tap_map_slots._init_fn)
    assert "HAS_CAPACITY=bool(has_capacity)" in start_src
    dspark_src = inspect.getsource(ds41_dspark)
    assert "memory_capacity=None if global_kv_index_state is None else global_kv_index_state.memory_capacity" in dspark_src
    assert "memory_capacity=idx_state.memory_capacity" in dspark_src


# ---------------------------------------------------------------------------
# Round 7: ServingContract allowlist — zero global_kv_tap* / Wave-3 keys in server_config
# ---------------------------------------------------------------------------


def test_r7_serving_contract_excludes_global_kv_tap_and_wave3_keys(monkeypatch, tmp_path, stage1_bundle):
    from hyperflare_recipes.components import mxfp4_indexer
    from hyperflare_recipes.recipes.deepseek41 import bootstrap
    from hyperflare_recipes.recipes.deepseek41 import recipe as ds41_recipe
    from ignition.planning import Gpu

    allowed_server_keys = {
        "model_id", "identity", "model_contract", "max_sequence_tokens",
        "prefill_chunk_size", "pages", "state_rows", "snapshots", "page_tokens",
        "speculative_widths", "speculative_fixed_width", "speculative_proposal_source",
        "max_new_tokens", "max_active", "served_names", "reserve_bytes",
        "queue_capacity", "frontend_workers", "max_body_bytes", "context_hint",
        "capacity_hint", "speculative_token_capacity", "decode_weight_bytes",
        # Popped by heliopause/src/export/binding.rs::serving_metadata before ServingContract parse:
        "assets", "sampling_defaults", "frontend", "preparation_manifest", "rebuild_manifest",
    }

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1 << 30, 2 << 30))
    monkeypatch.setattr(bootstrap, "device_memory_info", lambda device=None: (1 << 30, 2 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(bootstrap, "release_unused", lambda: None)
    monkeypatch.setattr(bootstrap, "verified_file_asset", lambda path: {"path": str(path)})
    monkeypatch.setattr(bootstrap, "prepare_frontend", lambda *a, **kw: {"eos_token_ids": [1]})
    monkeypatch.setattr(bootstrap, "prepare_contract", lambda *a, **kw: {"graphs": []})
    monkeypatch.setattr(bootstrap, "declare_weights", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "storage_ranges", lambda *a, **kw: ())
    monkeypatch.setattr(mxfp4_indexer, "dsa_merge_state_zero_ranges", lambda device=None: ())

    class _FakeModel:
        def __init__(self, **kwargs):
            self.server_config = dict(kwargs["server_config"])
            self.memory_report = dict(kwargs["memory_report"])

    monkeypatch.setattr(bootstrap, "PreparedModel", _FakeModel)

    expected_tap_sha = inspect_global_kv_tap_checkpoint(stage1_bundle)["checkpoint_sha256"]
    tap_w = GlobalKVTapWeights.from_tensors(_make_stage1_tap_tensors(seed=11), "cpu")

    def _run_finalize(*, tap_path):
        cfg = SimpleNamespace(
            context=1048576,
            prefill_chunk_size=8192,
            image_concurrency=0,
            dspark=True,
            is_dfly2=False,
            global_kv_tap_checkpoint=tap_path,
            devices=(0,),
            expert_scale_compression="none",
            mla_compute_mode="auto",
            row_shard_prefill=False,
            row_shard_attention=False,
            packed_prefill=False,
            speculative_method="dspark",
            draft_body_quantization=None,
            draft_head_quantization="nvfp4",
            markov_head_quantization="fp8",
            prefill_capacities=(1,),
            headroom_bytes=0,
            compile_decoder=False,
            draft_prefix_selection="gpu",
            max_active=2,
            speculative_widths=(1, 2, 4, 8),
            speculative_token_capacity=16,
            speculative_fixed_width=None,
            speculative_shapes=(),
            packed_speculative_shapes=(),
            speculative_graph_budget=0,
        )
        tables = SimpleNamespace(
            sources=(),
            buffers=lambda: (),
            events=lambda: (),
            resident_catalog=lambda: {},
            partition=lambda ordinal, rank: SimpleNamespace(rows=0),
        )
        tiered = SimpleNamespace(zero_ranges=lambda: (), resources=lambda: (), close_resources=lambda: ())
        pool = SimpleNamespace(
            clear_for_preparation=lambda: None,
            backing=SimpleNamespace(nbytes=1024),
            memory_capacity=(SimpleNamespace(item=lambda: 1),),
        )
        draft_obj = SimpleNamespace(
            global_kv_tap_sha256=expected_tap_sha if tap_path is not None else None,
            global_kv_tap=tap_w if tap_path is not None else None,
        )
        weights = SimpleNamespace(
            allocated_bytes=0,
            steering=None,
            replicated_attention=None,
            embedding_host_region=None,
            vision_host_region=None,
            draft=draft_obj,
        )
        return bootstrap._finalize_prepared_rank_model(
            config=cfg,
            rank=0,
            shard=SimpleNamespace(world_size=1, rank=0),
            group=None,
            device=torch.device("cpu"),
            snapshot=SimpleNamespace(name="snapshot"),
            metadata_path=tmp_path,
            session=SimpleNamespace(freeze=lambda: None),
            pool=pool,
            graphs={},
            compiled={},
            tiered_export={},
            repack_resources=(),
            repack_scratch=None,
            buffers={},
            signatures={},
            forwards={},
            requests=SimpleNamespace(pending_token=object()),
            identity="identity",
            pages=4,
            state_rows=2,
            snapshots=1,
            vision_state=None,
            vision_inputs=None,
            vision_prefill=None,
            feature_pool=None,
            extra_host_regions=[],
            tables=tables,
            has_steering=False,
            weights=weights,
            catalog_bytes={},
            use_vp_sampling=False,
            layout=SimpleNamespace(row_bytes=3_045_888),
            bytes_per_page=1024,
            completion=SimpleNamespace(nbytes=512, zero_ranges=lambda: ()),
            arena=SimpleNamespace(nbytes=2048),
            tuning={},
            scoring=None,
            policy=None,
            admission=object(),
            commands=object(),
            inputs=object(),
            collective=None,
            prefill_collective=None,
            vocabulary_collective=None,
            draft_vocabulary_collective=None,
            result_collective=None,
            sampling_collective=None,
            logprob_collective=None,
            kv_collective=None,
            context_collective=None,
            small_peer_slab=None,
            coordinator=None,
            speculation=None,
            confidence=None,
            grammar_delivery=None,
            h24_split_arrive=None,
            packed_shapes=(),
            stream=object(),
            graph_pool=object(),
            tiered=tiered,
            global_kv_tap_sha256=expected_tap_sha if tap_path is not None else None,
        )

    # Tap-on: server_config strictly within ServingContract allowlist; diagnostics in memory_report.
    model_on = _run_finalize(tap_path=str(stage1_bundle))
    assert set(model_on.server_config) <= allowed_server_keys, (
        f"Non-ServingContract keys leaked into server_config: "
        f"{sorted(set(model_on.server_config) - allowed_server_keys)}"
    )
    for forbidden in (
        "global_kv_tap_sha256",
        "global_kv_tap",
    ):
        assert forbidden not in model_on.server_config
    assert model_on.memory_report["global_kv_tap_sha256"] == expected_tap_sha
    assert model_on.memory_report["global_kv_tap"]["k_sel"] == 512
    assert model_on.memory_report["global_kv_tap"]["kv_source_layer"] == 20
    assert model_on.memory_report["global_kv_tap"]["index_source_layer"] == 36
    assert model_on.memory_report["draft_body_quantization"] is None
    assert model_on.memory_report["draft_head_quantization"] == "nvfp4"
    assert model_on.memory_report["markov_head_quantization"] == "fp8"
    assert _prepared_global_kv_tap_digest(SimpleNamespace(ranks=[model_on])) == expected_tap_sha

    # Tap-off: server_config strictly within ServingContract allowlist; zero global_kv_tap* anywhere.
    model_off = _run_finalize(tap_path=None)
    assert set(model_off.server_config) <= allowed_server_keys
    assert not any(k.startswith("global_kv_tap") for k in model_off.server_config)
    assert not any(k.startswith("global_kv_tap") for k in model_off.memory_report)

    # End-to-end recipe.prepare() records digest from memory_report even with empty server_config.
    spec = SpeculationParameters(
        draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
    )
    params = DeepSeek41Parameters(
        max_concurrency=4,
        speculation=spec,
        vision=VisionParameters(),
        mla_compute_mode="auto",
        global_kv_tap_checkpoint=str(stage1_bundle),
    )
    gpus_sm121 = tuple(
        Gpu(
            index=i, name="GB10", uuid=f"GPU-sm121-{i}", capability=(12, 1),
            total_bytes=128 << 30, free_bytes=120 << 30, integrated=True,
        )
        for i in range(4)
    )
    plan = SimpleNamespace(
        parameters=params,
        speculation=spec,
        checkpoint=None,
        gpus=gpus_sm121,
        world_size=4,
        minimum_pages=8,
        declared_context=1048576,
        snapshots=128,
        costs=SimpleNamespace(state_row_bytes=3_045_888),
        headroom_bytes=0,
        reserve_bytes=0,
        tuning_replica=0,
        recipe=RECIPE,
        parameter_context=ParameterContext(
            recipe=RECIPE, checkpoint=None, root=params, gpus=gpus_sm121, world_size=4
        ),
    )
    fake_prepared = SimpleNamespace(
        ranks=[
            SimpleNamespace(server_config={}, memory_report={"global_kv_tap_sha256": expected_tap_sha})
            for _ in range(4)
        ],
        close=lambda: None,
    )
    ds41_recipe.clear_prepared_global_kv_tap_digest(recipe=RECIPE)
    try:
        with (
            patch("ignition.preparation.rank_group.prepare_group", return_value=fake_prepared),
            patch(
                "hyperflare_recipes.recipes.deepseek41.recipe.common_preparation_kwargs",
                return_value={
                    "parameters": params,
                    "preparation_capabilities": ((12, 1),),
                    "tuning_replica": 0,
                    "context": 1048576,
                    "snapshot_budget_bytes": 128 * 3_045_888,
                    "headroom_bytes": 0,
                    "retain_graphs": False,
                    "kernel_cache": None,
                },
            ),
        ):
            ds41_recipe.prepare(
                tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None
            )
        mp = dict((name, (scope, val)) for name, scope, val in params.manifest_parameters(plan.parameter_context))
        assert mp["deepseek41.global_kv_tap_sha256"] == (ParameterScope.DRAFT_WEIGHT, expected_tap_sha)
    finally:
        ds41_recipe.clear_prepared_global_kv_tap_digest(recipe=RECIPE)


def test_global_kv_tap_compatible_with_stock_mxfp8_body_and_nvfp4_norm_weighted_head(stage1_bundle):
    from hyperflare_recipes.components import vocabulary as vocab_mod
    from hyperflare_recipes.parameters import DraftQuantizationParameters
    from hyperflare_recipes.recipes.deepseek41 import weights as ds41_weights

    spec = SpeculationParameters(
        draft_tokens=7,
        max_draft_tokens=7,
        packed_verification=True,
        draft_prefix_selection="gpu",
    )
    draft_quantization = DraftQuantizationParameters(
        draft_head_quantization="nvfp4",
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("mxfp8",),
        markov_head_choices=("nvfp4", "fp8"),
    )
    assert draft_quantization.draft_body_quantization is None
    params = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(),
        mla_compute_mode="auto",
        draft_quantization=draft_quantization,
        global_kv_tap_checkpoint=str(stage1_bundle),
    )
    gpu_sm121 = SimpleNamespace(capability=(12, 1), total_bytes=128 << 30, free_bytes=120 << 30, integrated=True)
    ctx = ParameterContext(recipe=RECIPE, checkpoint=None, root=params, gpus=(gpu_sm121,) * 4, world_size=4)
    params.validate(ctx)
    cfg = PreparationConfig(
        parameters=params,
        devices=(0, 1, 2, 3),
        preparation_capabilities=((12, 1),),
    )
    assert cfg.draft_body_quantization is None
    assert cfg.draft_head_quantization == "nvfp4"
    assert cfg.global_kv_tap_checkpoint == str(stage1_bundle)

    # The port carries no MXFP4 drafter body or draft-head quantization dependency.
    assert "mxfp4" not in RECIPE.parameters.draft_quantization.draft_head_choices
    assert "mxfp4-shared" not in RECIPE.parameters.draft_quantization.draft_body_choices
    assert "draft_body_quantization" not in inspect.signature(ds41_weights.ModelWeights.load).parameters
    for invalid_kwargs, match in (
        ({"draft_body_quantization": "mxfp4-shared"}, "does not prepare this draft body format"),
        ({"draft_head_quantization": "mxfp4"}, "does not prepare this proposal head format"),
    ):
        invalid_params = DeepSeek41Parameters(
            speculation=spec,
            vision=VisionParameters(),
            mla_compute_mode="auto",
            draft_quantization=DraftQuantizationParameters(
                draft_head_choices=("nvfp4", "mxfp8"),
                draft_body_choices=("mxfp8",),
                markov_head_choices=("nvfp4", "fp8"),
                **invalid_kwargs,
            ),
            global_kv_tap_checkpoint=str(stage1_bundle),
        )
        invalid_ctx = ParameterContext(
            recipe=RECIPE, checkpoint=None, root=invalid_params, gpus=(gpu_sm121,) * 4, world_size=4,
        )
        with pytest.raises(UsageError, match=match):
            invalid_params.validate(invalid_ctx)
    with pytest.raises(ValueError, match="requires --speculative-method dfly2"):
        PreparationConfig(
            parameters=DeepSeek41Parameters(
                speculation=spec,
                vision=VisionParameters(),
                mla_compute_mode="auto",
                draft_quantization=DraftQuantizationParameters(
                    draft_head_choices=("nvfp4", "mxfp8"),
                    draft_body_choices=("mxfp8",),
                    markov_head_choices=("nvfp4", "fp8"),
                    draft_body_quantization="mxfp4-shared",
                ),
                global_kv_tap_checkpoint=str(stage1_bundle),
            ),
            devices=(0, 1, 2, 3),
            preparation_capabilities=((12, 1),),
        )

    snapshot = load_verified_stage1_snapshot(stage1_bundle, verify_sha256=True)
    expected_tap_sha = snapshot.info["checkpoint_sha256"]
    snap_tensors = snapshot.tensors
    draft_norm = torch.linspace(0.5, 6.0, STAGE1_DIM, dtype=torch.bfloat16)

    base_sources: dict[str, torch.Tensor] = {}
    for module in STAGE1_MERGED_MTP_MODULES:
        base_sources[f"{module}.weight"] = torch.zeros((4, 4), dtype=torch.bfloat16)
        base_sources[f"{module}.scale"] = torch.ones((1, 1), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    for name, (shape, dtype) in STAGE1_TRAINED_HEAD_SPECS.items():
        base_sources[name] = torch.zeros(shape, dtype=dtype)
    base_sources.update({
        "embed.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
        "norm.weight": torch.ones((STAGE1_DIM,), dtype=torch.bfloat16),
        "mtp.0.main_norm.weight": torch.ones((STAGE1_DIM,), dtype=torch.bfloat16),
        "mtp.2.norm.weight": draft_norm,
    })

    class _CpuSession:
        payload_bytes = 0

        def flush(self):
            return None

        def __call__(self, destination, source):
            destination.copy_(source)
            return True

    loader = object.__new__(DeepSeekWeightLoader)
    loader.config = SimpleNamespace(
        layers=0,
        draft=SimpleNamespace(layers=3, experts=128),
        text={
            "hidden_size": STAGE1_DIM,
            "vocab_size": 129280,
            "dspark_markov_rank": 256,
            "num_attention_heads": 64,
            "o_groups": 8,
            "o_lora_rank": 1024,
            "head_dim": 512,
            "moe_intermediate_size": 2304,
            "n_routed_experts": 384,
        },
        quantization={"weight_block_size": [32, 32]},
        is_exl3=False,
        vision=None,
    )
    loader.shard = TensorParallelShard(0, 4)
    loader.device = torch.device("cpu")
    loader.dspark = True
    loader.global_kv_tap_checkpoint = stage1_bundle
    loader._global_kv_tap_info = None
    loader._global_kv_tap_bf16_overrides = {}
    loader._global_kv_tap_tensors = {}
    loader._overlay_storage_ptrs = set()
    loader._sources = base_sources
    loader._session = _CpuSession()
    loader._display = None
    loader._load_stats = None
    loader._stack = None
    loader.prefixes = None
    loader._exl3_cache = SimpleNamespace(clear=lambda: None)
    loader._expert_scale_scratch = {}
    loader.peers = None
    loader.shared_columns = None
    loader.retain_linear_scale_rows = True
    loader._contiguous_attn_layers = frozenset()
    loader.trellismx_source = None
    loader.tiered_packer = None
    loader.share_expert_slabs = False
    loader.lcm_shards = None
    loader.policy = None

    with patch(
        "hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader.__enter__",
        return_value=loader,
    ):
        DeepSeekWeightLoader.__enter__(loader)
    assert loader._global_kv_tap_info["checkpoint_sha256"] == expected_tap_sha
    assert loader._global_kv_tap_bf16_overrides == {}
    for module in STAGE1_MERGED_MTP_MODULES:
        assert loader._sources[f"{module}.weight"].dtype == torch.float8_e4m3fn
        assert loader._sources[f"{module}.scale"].dtype == torch.float8_e8m0fnu

    def _load_draft_layer(layer, *, draft=True):
        assert draft
        attn = f"mtp.{layer}.attn"
        return SimpleNamespace(
            qkv_a=loader.load_linear_group((f"{attn}.wq_a", f"{attn}.wkv")),
            q_b=loader.load_linear_group((f"{attn}.wq_b",)),
            wo_b=loader.load_linear_group((f"{attn}.wo_b",)),
        )

    loader.load_layer = _load_draft_layer
    small_head = (
        torch.randn((64, STAGE1_DIM), generator=torch.Generator().manual_seed(17)) * 0.02
    ).to(torch.bfloat16)

    def _load_padded_tensor(name, *, rows, temporary=False):
        if name == "head.weight":
            return small_head
        return DeepSeekWeightLoader.load_padded_tensor(loader, name, rows=rows, temporary=temporary)

    loader.load_padded_tensor = _load_padded_tensor

    import b12x.gemm.blockscaled as blockscaled_mod
    import b12x.quantization as quant_mod

    recipes: list[str] = []
    mxfp8_calls: list[tuple[tuple[int, ...], torch.dtype, tuple[int, ...], torch.dtype]] = []

    def fake_pack_weight(values, scales, *, recipe, allocate=None, global_scale=None, global_scale_kind=None):
        recipes.append(recipe)
        if recipe == "mxfp8":
            mxfp8_calls.append((tuple(values.shape), values.dtype, tuple(scales.shape), scales.dtype))
            return SimpleNamespace(
                weight=SimpleNamespace(values=values, scales=scales),
                values=values,
                scales=scales,
                recipe=recipe,
            )
        if recipe == "nvfp4":
            return SimpleNamespace(
                values=values,
                scales=scales,
                global_scale=global_scale,
                global_scale_kind=global_scale_kind,
                recipe=recipe,
            )
        raise AssertionError(f"unexpected pack recipe {recipe!r}")

    def fake_swizzle_block_scale(scales, *, allocate):
        return scales.clone()

    head_calls: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    real_nvfp4_draft_head = vocab_mod.nvfp4_draft_head

    def spy_nvfp4_draft_head(weight, *, rows_per_chunk=1024, channel_importance=None):
        head_calls.append((weight, channel_importance))
        return real_nvfp4_draft_head(
            weight, rows_per_chunk=rows_per_chunk, channel_importance=channel_importance
        )

    class _OpenedStage1Loader:
        def __init__(self, *args, **kwargs):
            assert kwargs.get("global_kv_tap_checkpoint") == str(stage1_bundle)

        def __enter__(self):
            return loader

        def __exit__(self, *exc):
            return False

    try:
        with (
            patch.object(blockscaled_mod, "pack_weight", fake_pack_weight),
            patch.object(quant_mod, "swizzle_block_scale", fake_swizzle_block_scale),
            patch.object(ds41_weights, "nvfp4_draft_head", spy_nvfp4_draft_head),
            patch.object(ds41_weights, "DeepSeekWeightLoader", _OpenedStage1Loader),
            patch.object(ds41_weights.ModelConfig, "load", staticmethod(lambda _path: loader.config)),
            patch.object(ds41_weights, "allocated_tensor_bytes", lambda _device: 0),
        ):
            loaded = ds41_weights.ModelWeights.load(
                SimpleNamespace(metadata_path=stage1_bundle),
                "cpu",
                shard=TensorParallelShard(0, 4),
                dspark=True,
                draft_head_quantization="nvfp4",
                markov_head_quantization="fp8",
                global_kv_tap_checkpoint=str(stage1_bundle),
            )

        assert set(recipes) == {"mxfp8", "nvfp4"}
        assert recipes.count("mxfp8") == 11
        assert recipes.count("nvfp4") == 1
        assert [shape for shape, _, _, _ in mxfp8_calls] == [
            (1792, STAGE1_DIM), (32768, 1280), (5120, 8192),
            (1792, STAGE1_DIM), (32768, 1280), (5120, 8192),
            (1792, STAGE1_DIM), (32768, 1280), (5120, 8192),
            (1280, 15360), (1536, STAGE1_DIM),
        ]
        assert all(dtype == torch.float8_e4m3fn for _, dtype, _, _ in mxfp8_calls)
        assert all(scale_dtype == torch.uint8 for _, _, _, scale_dtype in mxfp8_calls)
        assert loaded.draft is not None
        assert loaded.draft.main_projection.values.shape == (1280, 15360)
        assert torch.equal(
            loaded.draft.main_projection.values,
            snap_tensors["mtp.0.main_proj.weight"][:1280],
        )
        assert loaded.draft.context_kv.values.shape == (3 * 512, STAGE1_DIM)
        assert torch.equal(
            loaded.draft.context_kv.values,
            torch.cat([snap_tensors[f"mtp.{i}.attn.wkv.weight"] for i in range(3)], dim=0),
        )
        for layer in range(3):
            lay = loaded.draft.layers[layer]
            attn = f"mtp.{layer}.attn"
            assert torch.equal(
                lay.qkv_a.values,
                torch.cat(
                    (snap_tensors[f"{attn}.wq_a.weight"], snap_tensors[f"{attn}.wkv.weight"]),
                    dim=0,
                ),
            )
            assert torch.equal(lay.q_b.values, snap_tensors[f"{attn}.wq_b.weight"])
            assert torch.equal(lay.wo_b.values, snap_tensors[f"{attn}.wo_b.weight"])
        assert isinstance(loaded.draft.global_kv_tap, GlobalKVTapWeights)
        tap = loaded.draft.global_kv_tap
        assert tap.dim == STAGE1_DIM
        assert tap.num_heads == STAGE1_NUM_HEADS
        assert tap.head_dim == STAGE1_HEAD_DIM
        assert tap.k_sel == STAGE1_K_SEL
        assert tap.kv_source_layer == STAGE1_KV_SOURCE_LAYER
        assert tap.index_source_layer == STAGE1_INDEX_SOURCE_LAYER
        assert loaded.draft.global_kv_tap_sha256 == expected_tap_sha
        assert torch.equal(tap.attn_sink, snap_tensors["mtp.2.global_kv_tap.attn_sink"])
        assert isinstance(loaded.draft.markov_head, RowScaledFP8MarkovWeight)
        assert torch.equal(
            loaded.draft.markov_head.values,
            snap_tensors["mtp.2.markov_head.head.fp8_values"],
        )
        assert torch.equal(
            loaded.draft.markov_head.scale,
            snap_tensors["mtp.2.markov_head.head.fp8_scale"],
        )
        assert torch.equal(loaded.draft.norm, draft_norm)
        assert len(head_calls) == 1
        head_weight, head_importance = head_calls[0]
        assert head_weight is small_head
        expected_importance = vocab_mod.norm_channel_importance(draft_norm)
        assert float(expected_importance.max()) > float(expected_importance.min())
        assert head_importance is not None
        torch.testing.assert_close(head_importance, expected_importance)
        assert loaded.draft.draft_head is not None
        assert loaded.draft.draft_head.recipe == "nvfp4"
        assert loaded.draft.draft_head.values.shape == (64, STAGE1_DIM // 2)
        assert loaded.draft.draft_head.values.dtype == torch.uint8
    finally:
        loader.close()


def test_global_kv_tap_triton_kernels_asymmetric_block_m_block_n_masks():
    """Verify all 3 split-K / epilogue Triton kernels use 2D `m_mask[:, None] & n_mask[None, :]` masks."""
    import os
    import subprocess
    import sys

    probe = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from hyperflare_recipes.recipes.deepseek41.global_kv_tap import (
    _global_kv_tap_o_down_inv_rope_splitk_kernel,
    _global_kv_tap_o_up_epilogue_kernel,
    _global_kv_tap_q_down_splitk_kernel,
)

torch.manual_seed(0)
# 1. q_down split-K with BLOCK_M=16 != BLOCK_N=32 and M=7, N=48 (non-multiples of block dims)
M, N, K, SPLIT_K = 7, 48, 64, 2
x_f32 = torch.randn((M, K), dtype=torch.float32)
w_f32 = torch.randn((N, K), dtype=torch.float32)
partials = torch.full((SPLIT_K, M, N), -999.0, dtype=torch.float32)
_global_kv_tap_q_down_splitk_kernel[(2, SPLIT_K, 1)](
    x_f32, w_f32, partials,
    M=M, N=N, K=K, BLOCK_M=16, BLOCK_N=32, BLOCK_K=32, SPLIT_K=SPLIT_K,
)
torch.testing.assert_close(partials.sum(dim=0), x_f32 @ w_f32.T, rtol=1e-3, atol=1e-3)

# 2. o_down inverse-RoPE split-K with BLOCK_M=16 != BLOCK_N=32, M=7, O_RANK=48, NUM_HEADS=1, HEAD_DIM=512
O_RANK, NUM_HEADS, HEAD_DIM = 48, 1, 512
att = torch.randn((M, NUM_HEADS * HEAD_DIM), dtype=torch.bfloat16)
wod = torch.randn((O_RANK, NUM_HEADS * HEAD_DIM), dtype=torch.bfloat16)
angles = torch.zeros((M, 64), dtype=torch.float32)
angles[:, :32] = 1.0
opart = torch.full((NUM_HEADS * 2, M, O_RANK), -999.0, dtype=torch.float32)
_global_kv_tap_o_down_inv_rope_splitk_kernel[(2, NUM_HEADS * 2, 1)](
    att, wod, angles, opart,
    M=M, O_RANK=O_RANK, NUM_HEADS=NUM_HEADS, HEAD_DIM=HEAD_DIM, BLOCK_M=16, BLOCK_N=32,
)
assert bool((opart != -999.0).all())

# 3. o_up epilogue with BLOCK_M=16 != BLOCK_N=32, M=7, DIM=64, ADD_RESIDUAL=True, EMIT_SS=True
DIM = 64
olow = torch.randn((M, 32), dtype=torch.bfloat16)
woup = torch.randn((DIM, 32), dtype=torch.bfloat16)
res = torch.randn((M, DIM), dtype=torch.bfloat16)
out = torch.full((M, DIM), -999.0, dtype=torch.bfloat16)
ss = torch.full((M, DIM // 32), -1.0, dtype=torch.float32)
_global_kv_tap_o_up_epilogue_kernel[(DIM // 32, 1)](
    olow, woup, res, out, ss,
    M=M, O_RANK=32, DIM=DIM, BLOCK_M=16, BLOCK_N=32, BLOCK_K=32,
    ADD_RESIDUAL=True, EMIT_SS=True,
)
assert bool((out != -999.0).all())
assert bool((ss >= 0.0).all())
print("TRITON_INTERPRET_ALL_3_KERNELS_OK")
"""
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "TRITON_INTERPRET_ALL_3_KERNELS_OK" in proc.stdout
