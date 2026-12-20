# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and unit tests for Wave 4A Stage-1 GlobalKVTap + Distilled MTP."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention, Rotary
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _MaintenanceWithGlobalKVReset,
    _preparation_identity_payload,
    _prepare_draft,
    _validate_live_device_sm103_flags,
)
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder, PreparedLayer
from hyperflare_recipes.recipes.deepseek41.global_kv_tap import (
    GlobalKVIndexState,
    PreparedGlobalKVTap,
    UNOWNED_INDEX_SENTINEL,
    build_global_to_local_row_map,
    dequantize_dsv41_global_kv_cpu,
    supports_fused_q_angles,
)
from hyperflare_recipes.recipes.deepseek41.recipe import (
    DeepSeek41Parameters,
    RECIPE,
)
from hyperflare_recipes.recipes.deepseek41.solospec_weights import (
    GLOBAL_KV_INDEX_STATE_OVERHEAD_BYTES,
    GLOBAL_KV_TAP_DEVICE_BYTES,
    GlobalKVTapWeights,
    STAGE1_MERGED_MTP_MODULES,
    inspect_global_kv_tap_checkpoint,
    load_mtp_merged_overrides,
    unswizzle_f8_128x4_scale_mma_to_32x32,
)
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters, VisionParameters

CANONICAL_STAGE1_DIR: Path | None = Path(p) if (p := os.environ.get("FLARE_TEST_STAGE1_DIR")) else None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_dummy_cfmlp(path: Path) -> Path:
    # 5,536-byte little-endian FP32 sidecar: mu[15], sd[15], w1[64*15], b1[64], w2[5*64], b2[5], a[5]
    vals = [0.0] * 15 + [1.0] * 15 + [0.01] * (64 * 15 + 64 + 5 * 64 + 5 + 5)
    path.write_bytes(struct.pack(f"<{len(vals)}f", *vals))
    return path


def _make_synthetic_stage1_bundle(
    root: Path,
    *,
    separate_tap_file: bool = True,
    dim: int = 64,
    head_dim: int = 64,
    num_heads: int = 2,
    q_rank: int = 16,
    o_rank: int = 16,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    mtp_tensors: dict[str, torch.Tensor] = {}
    for mod in STAGE1_MERGED_MTP_MODULES:
        w = torch.zeros((32, 32), dtype=torch.float8_e4m3fn)
        s = torch.full((1, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        mtp_tensors[f"{mod}.weight"] = w
        mtp_tensors[f"{mod}.scale"] = s
    mtp_tensors["mtp.2.confidence_head.proj.weight"] = torch.randn((1, 32), dtype=torch.bfloat16) * 0.02
    mtp_tensors["mtp.2.markov_head.embed.weight"] = torch.randn((64, 16), dtype=torch.bfloat16) * 0.02
    mtp_tensors["mtp.2.markov_head.head.weight"] = torch.randn((64, 16), dtype=torch.bfloat16) * 0.02

    tap_tensors = {
        "mtp.2.global_kv_tap.in_norm.weight": torch.ones((dim,), dtype=torch.bfloat16),
        "mtp.2.global_kv_tap.q_down.weight": torch.randn((q_rank, dim), dtype=torch.bfloat16) * 0.05,
        "mtp.2.global_kv_tap.q_norm.weight": torch.ones((q_rank,), dtype=torch.bfloat16),
        "mtp.2.global_kv_tap.q_up.weight": torch.randn((num_heads * head_dim, q_rank), dtype=torch.bfloat16) * 0.05,
        "mtp.2.global_kv_tap.attn_sink": torch.full((num_heads,), 0.5, dtype=torch.float32),
        "mtp.2.global_kv_tap.o_down.weight": torch.randn((o_rank, num_heads * head_dim), dtype=torch.bfloat16) * 0.05,
        "mtp.2.global_kv_tap.o_up.weight": torch.randn((dim, o_rank), dtype=torch.bfloat16) * 0.05,
    }
    if not separate_tap_file:
        mtp_tensors.update(tap_tensors)

    mtp_path = root / "mtp_merged.safetensors"
    save_file(mtp_tensors, str(mtp_path))
    files_sha256 = {"mtp_merged.safetensors": _sha256_file(mtp_path)}

    if separate_tap_file:
        tap_path = root / "global_kv_tap.safetensors"
        save_file(tap_tensors, str(tap_path))
        files_sha256["global_kv_tap.safetensors"] = _sha256_file(tap_path)

    cfg = {
        "schema_version": "1.0",
        "output_dtype": "fp8",
        "merged_modules": list(STAGE1_MERGED_MTP_MODULES),
        "global_kv_tap": {
            "enabled": True,
            "prefix": "mtp.2.global_kv_tap",
            "kv_source_layer": 20,
            "index_source_layer": 36,
            "k_sel": 512,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "q_rank": q_rank,
            "o_rank": o_rank,
        },
        "files_sha256": files_sha256,
    }
    cfg_name = "global_kv_tap_config.json" if separate_tap_file else "merge_manifest.json"
    cfg_path = root / cfg_name
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    sums = [f"{sha}  {fname}" for fname, sha in sorted(files_sha256.items())]
    sums.append(f"{_sha256_file(cfg_path)}  {cfg_name}")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return root


def _swizzle_32x32_to_f8_128x4(scale_32x32_u8: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    r_blk, c_blk = scale_32x32_u8.shape
    rows = r_blk * 32
    cols_k = c_blk
    nt = (rows + 127) // 128
    kt = (cols_k + 3) // 4
    expanded = scale_32x32_u8.repeat_interleave(32, dim=0)
    padded = torch.full((nt * 128, kt * 4), 127, dtype=torch.uint8)
    padded[:rows, :cols_k] = expanded
    # Inverse of unswizzle: [nt*128, kt*4] -> [1, nt, 4, 32, kt, 4] -> permute(0,1,4,3,2,5) -> [1, nt, kt, 32, 4, 4]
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


def test_checkpoint_inspection_both_layouts_and_tamper_rejection(tmp_path):
    sep = _make_synthetic_stage1_bundle(tmp_path / "canonical", separate_tap_file=True)
    emb = _make_synthetic_stage1_bundle(tmp_path / "embedded", separate_tap_file=False)

    info_sep = inspect_global_kv_tap_checkpoint(sep, verify_sha256=True)
    assert info_sep["global_kv_tap_path"] is not None
    assert info_sep["global_kv_tap"]["kv_source_layer"] == 20
    assert info_sep["global_kv_tap"]["index_source_layer"] == 36
    assert len(info_sep["checkpoint_sha256"]) == 64

    info_emb = inspect_global_kv_tap_checkpoint(emb, verify_sha256=True)
    assert info_emb["global_kv_tap_path"] is None
    tensors_emb, _ = load_mtp_merged_overrides(emb, verify_sha256=True)
    assert "mtp.2.global_kv_tap.attn_sink" in tensors_emb

    # Tamper detection: corrupt 1 byte of global_kv_tap.safetensors -> must fail closed.
    tap_file = sep / "global_kv_tap.safetensors"
    raw = bytearray(tap_file.read_bytes())
    raw[-1] ^= 0x01
    tap_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inspect_global_kv_tap_checkpoint(sep, verify_sha256=True)


def test_f8_128x4_unswizzle_round_trip_and_invariant_guards():
    for rows, cols in ((1792, 5120), (8192, 1280), (5120, 2048), (1280, 15360)):
        scale_u8 = torch.randint(110, 130, (rows // 32, cols // 32), dtype=torch.uint8)
        swizzled, nt, kt = _swizzle_32x32_to_f8_128x4(scale_u8)
        recovered = unswizzle_f8_128x4_scale_mma_to_32x32(
            swizzled, rows=rows, cols=cols, nt=nt, kt=kt
        )
        assert recovered.dtype == torch.float8_e8m0fnu
        assert torch.equal(recovered.view(torch.uint8), scale_u8)

    # Non-constant 32-row block must fail closed.
    scale_u8 = torch.full((4, 4), 120, dtype=torch.uint8)
    swizzled, nt, kt = _swizzle_32x32_to_f8_128x4(scale_u8)
    bad = swizzled.clone()
    bad[16] = 121  # row 1 inside first 32-row block
    with pytest.raises(ValueError, match="not constant across 32-row blocks"):
        unswizzle_f8_128x4_scale_mma_to_32x32(bad, rows=128, cols=128, nt=nt, kt=kt)

    # UE8M0 NaN (0xFF) must fail closed.
    bad_nan = swizzled.clone()
    bad_nan[0] = 255
    with pytest.raises(ValueError, match="NaN"):
        unswizzle_f8_128x4_scale_mma_to_32x32(bad_nan, rows=128, cols=128, nt=nt, kt=kt)


def test_tp4_and_tp8_resharding_alignment_for_canonical_stage1_shapes():
    # Prove unsharded canonical Stage-1 MTP shapes partition cleanly with 32x32 UE8M0 alignment
    # for both SM121 TP4 and SM89 TP8.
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

    tensors, _ = load_mtp_merged_overrides(CANONICAL_STAGE1_DIR, verify_sha256=True)
    tap = GlobalKVTapWeights.from_tensors(tensors, "cpu")
    assert tap.dim == 5120
    assert tap.num_heads == 16
    assert tap.head_dim == 512
    assert tap.q_rank == 256 and tap.o_rank == 256
    assert abs(float(tap.o_up.float().norm().item()) - 1.4177) < 0.002
    assert abs(float(tap.attn_sink.float().mean().item()) - 0.5013) < 0.002

    # Check exact unsharded FP8+UE8M0 shapes for all 13 merged modules + heads.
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


# ---------------------------------------------------------------------------
# 2. DeepSeekWeightLoader MTP override routing & default-off invariance
# ---------------------------------------------------------------------------


def test_deepseek_weight_loader_mtp_override_routing_and_default_off(tmp_path):
    bundle = _make_synthetic_stage1_bundle(tmp_path / "stage1", separate_tap_file=True)
    base_sources: dict[str, object] = {
        "layers.0.attn.wq_a.weight": "BASE_TARGET_L0",
        "mtp.0.attn.wo_a.weight": "BASE_FROZEN_WOA",
        "mtp.2.confidence_head.proj.weight": "BASE_CONF",
        "mtp.2.markov_head.embed.weight": "BASE_MK_EMB",
        "mtp.2.markov_head.head.weight": "BASE_MK_HEAD",
    }
    for mod in STAGE1_MERGED_MTP_MODULES:
        base_sources[f"{mod}.weight"] = f"BASE_{mod}_W"
        base_sources[f"{mod}.scale"] = f"BASE_{mod}_S"

    class _FakeSession:
        def weights(self, paths):
            out = {}
            for p in paths:
                from safetensors.torch import load_file

                out.update(load_file(str(p), device="cpu"))
            return out

    # Default off: zero modification to _sources.
    loader_off = object.__new__(DeepSeekWeightLoader)
    loader_off.dspark = True
    loader_off.global_kv_tap_checkpoint = None
    loader_off._global_kv_tap_info = None
    loader_off._global_kv_tap_bf16_overrides = {}
    loader_off._sources = dict(base_sources)
    loader_off._session = _FakeSession()
    loader_off.prefixes = None
    with patch("hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader.__enter__", return_value=loader_off):
        DeepSeekWeightLoader.__enter__(loader_off)
    assert loader_off._sources == base_sources

    # Enabled: overrides ONLY the 13 merged modules + heads + global_kv_tap, preserves frozen keys.
    loader_on = object.__new__(DeepSeekWeightLoader)
    loader_on.dspark = True
    loader_on.global_kv_tap_checkpoint = bundle
    loader_on._global_kv_tap_info = None
    loader_on._global_kv_tap_bf16_overrides = {}
    loader_on._sources = dict(base_sources)
    loader_on._session = _FakeSession()
    loader_on.prefixes = None
    with patch("hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader.__enter__", return_value=loader_on):
        DeepSeekWeightLoader.__enter__(loader_on)
    assert loader_on._sources["layers.0.attn.wq_a.weight"] == "BASE_TARGET_L0"
    assert loader_on._sources["mtp.0.attn.wo_a.weight"] == "BASE_FROZEN_WOA"
    assert isinstance(loader_on._sources["mtp.0.main_proj.weight"], torch.Tensor)
    assert isinstance(loader_on._sources["mtp.2.global_kv_tap.attn_sink"], torch.Tensor)
    assert loader_on._global_kv_tap_info is not None

    # Unrecognized MTP key in overlay must fail closed.
    bad_bundle = _make_synthetic_stage1_bundle(tmp_path / "bad_key", separate_tap_file=True)
    from safetensors.torch import load_file

    bad_t = dict(load_file(str(bad_bundle / "mtp_merged.safetensors")))
    bad_t["mtp.2.unknown_bogus.weight"] = torch.zeros((4,), dtype=torch.bfloat16)
    save_file(bad_t, str(bad_bundle / "mtp_merged.safetensors"))
    # Re-sign config & SHA256SUMS so digest passes and key check triggers.
    cfg_p = bad_bundle / "global_kv_tap_config.json"
    cfg = json.loads(cfg_p.read_text())
    cfg["files_sha256"]["mtp_merged.safetensors"] = _sha256_file(bad_bundle / "mtp_merged.safetensors")
    cfg_p.write_text(json.dumps(cfg, indent=2))
    (bad_bundle / "SHA256SUMS").unlink()

    loader_bad = object.__new__(DeepSeekWeightLoader)
    loader_bad.dspark = True
    loader_bad.global_kv_tap_checkpoint = bad_bundle
    loader_bad._global_kv_tap_info = None
    loader_bad._global_kv_tap_bf16_overrides = {}
    loader_bad._sources = dict(base_sources)
    loader_bad._session = _FakeSession()
    loader_bad.prefixes = None
    with patch("hyperflare_recipes.components.block_fp8_weights.BlockFP8WeightLoader.__enter__", return_value=loader_bad):
        with pytest.raises(ValueError, match="unrecognized MTP keys"):
            DeepSeekWeightLoader.__enter__(loader_bad)


# ---------------------------------------------------------------------------
# 3. Bug Fix #1: Logical obs_selected capture across ALL 3 paths & multi-rank sync
# ---------------------------------------------------------------------------


def test_prepared_layer_forwards_capture_in_all_three_paths():
    """Verify standard _run, _run_row_shard_roce, and _run_row_shard_dma all forward committed_selected_capture."""
    import inspect

    sig_call = inspect.signature(PreparedLayer.__call__)
    sig_run = inspect.signature(PreparedLayer._run)
    sig_roce = inspect.signature(PreparedLayer._run_row_shard_roce)
    sig_dma = inspect.signature(PreparedLayer._run_row_shard_dma)
    for name, sig in (
        ("__call__", sig_call),
        ("_run", sig_run),
        ("_run_row_shard_roce", sig_roce),
        ("_run_row_shard_dma", sig_dma),
    ):
        assert "committed_selected_capture" in sig.parameters, f"{name} missing committed_selected_capture"

    # Also verify PreparedAttention's 3 selector entrypoints accept committed_selected_capture
    # and capture logical indices BEFORE _map_indexed_once.
    for method_name in ("__call__", "_run_attention", "run_prefix", "run_shard_mla_wo_source"):
        sig = inspect.signature(getattr(PreparedAttention, method_name))
        assert "committed_selected_capture" in sig.parameters, f"PreparedAttention.{method_name} missing kwarg"

    attn_src = Path(inspect.getsourcefile(PreparedAttention)).read_text(encoding="utf-8")
    for method_name in ("def run_shard_mla_wo_source", "def run_prefix", "def _run_attention"):
        start = attn_src.index(method_name)
        nxt = attn_src.find("\n    def ", start + len(method_name))
        body = attn_src[start:] if nxt < 0 else attn_src[start:nxt]
        cap_pos = body.index("committed_selected_capture.append(")
        map_pos = body.index("self._map_indexed_once(")
        assert cap_pos < map_pos, f"{method_name} must capture logical indices BEFORE _map_indexed_once"


@pytest.mark.parametrize("world_size,tbo_halves", [(4, False), (4, True), (8, False), (8, True)])
def test_multi_rank_row_sharded_and_unsharded_terminal_index_sync(world_size, tbo_halves):
    """Simulate TP4 (SM121 RoCE) & TP8 (SM89 DMA TBO) owning-rank terminal-index sync."""
    batch = 6
    topk = 16
    lengths = torch.tensor([5, 3, 7, 1, 4, 6], dtype=torch.int32)
    total_tokens = int(lengths.sum().item())
    # Round total_tokens up to multiple of (world_size * 2) for clean even sharding.
    pad = (-total_tokens) % (world_size * 2)
    total_padded = total_tokens + pad
    qsl = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).to(torch.int32)))
    state_rows = torch.tensor([2, 0, 5, 7, 1, 3], dtype=torch.int32)
    meta = SimpleNamespace(query_start_loc=qsl, state_rows=state_rows)

    # Full logical index table [total_padded, topk] with unique per-token entries >= 0.
    full_selected = (
        torch.arange(total_padded, dtype=torch.int32)[:, None] * 100
        + torch.arange(topk, dtype=torch.int32)[None, :]
    )
    # Expected terminal row for each request b.
    expected = torch.stack(
        [full_selected[int(qsl[b].item()) + int(lengths[b].item()) - 1] for b in range(batch)],
        dim=0,
    )

    # Partition global tokens across ranks (either single contiguous RoCE shard or 2-half DMA TBO).
    half = total_padded // 2
    rank_maps = []
    rank_sels = []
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

    # Simulate exact AllGather across all ranks.
    rank_terms = [None] * world_size
    states = [GlobalKVIndexState.allocate(10, "cpu", topk=topk) for _ in range(world_size)]

    # Pass 1: collect each rank's local term_sel via commit's sync callback.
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
            rank=r,
            world_size=world_size,
        )

    # Verify each request b is owned by EXACTLY ONE rank (others hold UNOWNED_INDEX_SENTINEL).
    stacked = torch.stack(rank_terms, dim=0)  # [world, batch, topk]
    for b in range(batch):
        owners = [r for r in range(world_size) if int(stacked[r, b, 0].item()) != UNOWNED_INDEX_SENTINEL]
        assert len(owners) == 1

    # Pass 2: run real AllGather resolution on all ranks -> every rank gets exact expected rows.
    for r in range(world_size):
        states[r].reset()
        states[r].commit(
            rank_sels[r],
            lengths,
            meta,
            sync_indices_fn=lambda _t: stacked,
            global_to_local_row=rank_maps[r],
            rank=r,
            world_size=world_size,
        )
        for b in range(batch):
            sr = int(state_rows[b].item())
            assert torch.equal(states[r].indices[sr], expected[b])
        # Unallocated/untouched state rows must remain -1 sentinel.
        assert bool((states[r].indices[9] == -1).all())


# ---------------------------------------------------------------------------
# 4. Bug Fix #2: records[4] preservation (records[3] == context_angles) + Copy-Drafting verify
# ---------------------------------------------------------------------------


def test_prepared_decoder_commit_preserves_records3_and_handles_copy_draft_verify():
    """Verify records[3] (context_angles) stays intact and PreparedDecoder.commit updates GlobalKVIndexState."""
    state = GlobalKVIndexState.allocate(8, "cpu", topk=8)
    dec = object.__new__(PreparedDecoder)
    dec.window_commit = lambda *a, **kw: None
    dec.layers = ()
    dec.table_requests = SimpleNamespace(commit=lambda *a, **kw: None)
    dec.global_kv_index_state = state
    dec.global_kv_index_sync = None
    dec._global_kv_to_local_row = None
    dec.weights = SimpleNamespace(shard=TensorParallelShard(0, 1))

    # Simulate wide Copy-Drafting verify (W=32, B=2 -> 64 verify tokens, accepted counts [19, 3]).
    qsl = torch.tensor([0, 32, 64], dtype=torch.int32)
    counts = torch.tensor([19, 3], dtype=torch.int32)
    state_rows = torch.tensor([4, 1], dtype=torch.int32)
    meta = SimpleNamespace(query_start_loc=qsl, state_rows=state_rows, starts=torch.tensor([100, 200]))
    logical_sel = torch.arange(64, dtype=torch.int32)[:, None].repeat(1, 8) + 10
    sentinel_angles = torch.ones((64, 64), dtype=torch.float32)

    records_5 = ("staging", (), "raw_history", sentinel_angles, logical_sel)
    assert records_5[3] is sentinel_angles
    dec.commit(counts, records_5, meta)
    assert torch.equal(state.indices[4], logical_sel[18])
    assert torch.equal(state.indices[1], logical_sel[34])

    # Default-off 4-tuple records (no records[4]) must cleanly no-op GlobalKVIndexState.
    state.reset()
    records_4 = ("staging", (), "raw_history", sentinel_angles)
    dec.commit(counts, records_4, meta)
    assert bool((state.indices == -1).all())


# ---------------------------------------------------------------------------
# 5. Bug Fix #3: SM89 capability guard on supports_fused_q_angles
# ---------------------------------------------------------------------------


def test_sm89_rejects_fused_q_angles_while_sm120_sm121_allow():
    # Test against the real installed b12x.attention.compressed_sparse_mla module.
    with patch("torch.cuda.get_device_capability", return_value=(8, 9)):
        assert supports_fused_q_angles(device="cuda:0") is False
    with patch("torch.cuda.get_device_capability", return_value=(12, 0)):
        assert supports_fused_q_angles(device="cuda:0") is True
    with patch("torch.cuda.get_device_capability", return_value=(12, 1)):
        assert supports_fused_q_angles(device="cuda:0") is True
    assert supports_fused_q_angles(device="cpu") is False


# ---------------------------------------------------------------------------
# 6. Defensive cold-slot invariant: allocate, admission/restore clear, all-(-1) zero-delta tap
# ---------------------------------------------------------------------------


def test_cold_slot_maintenance_clear_and_zero_delta_tap():
    state = GlobalKVIndexState.allocate(6, "cpu", topk=16)
    assert bool((state.indices == -1).all())

    # Populate slots 0..3 with stale indices, then admit slot 1 (ok) and slot 2 (failed command).
    state.indices[:4] = 42
    admission_slots = torch.tensor([1, 2, 3, 0], dtype=torch.int32)
    admission_count = torch.tensor([2], dtype=torch.int32)
    request_state_rows = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    cmd_errors = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
    adm_errors = torch.tensor([0, 0, 0, 0], dtype=torch.int32)

    # Test via _MaintenanceWithGlobalKVReset wrapper.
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
        capacity=4,
    )
    wrapped()
    assert len(applied) == 1
    assert bool((state.indices[1] == -1).all()), "admitted slot 1 must be cleared to -1"
    assert bool((state.indices[2] == 42).all()), "failed command slot 2 must be preserved"
    assert bool((state.indices[3] == 42).all()), "slot 3 beyond admission_count must be preserved"

    # Now run real PreparedGlobalKVTap on CPU: all-(-1) cold slot -> exact zero delta, 0 NaNs!
    torch.manual_seed(7)
    dim, num_heads, head_dim, q_rank, o_rank = 64, 2, 512, 16, 16
    tap_w = GlobalKVTapWeights._validate_and_build(
        in_norm=torch.ones((dim,), dtype=torch.bfloat16),
        q_down=torch.randn((q_rank, dim), dtype=torch.bfloat16) * 0.1,
        q_norm=torch.ones((q_rank,), dtype=torch.bfloat16),
        q_up=torch.randn((num_heads * head_dim, q_rank), dtype=torch.bfloat16) * 0.1,
        attn_sink=torch.full((num_heads,), 0.5, dtype=torch.float32),
        o_down=torch.randn((o_rank, num_heads * head_dim), dtype=torch.bfloat16) * 0.1,
        o_up=torch.randn((dim, o_rank), dtype=torch.bfloat16) * 0.1,
        head_dim=head_dim,
        kv_source_layer=20,
        index_source_layer=36,
        k_sel=8,
    )
    fake_rotary = SimpleNamespace(frequencies={True: torch.linspace(0.01, 0.5, 32, dtype=torch.float32)})
    # 2 pages of 128 tokens * 288 bytes each (NVFP4 records).
    latent_page = torch.zeros((2, 128 * 288), dtype=torch.uint8)
    # Write a valid non-zero NVFP4 record at page 0, token 3 (packed=0x22 -> +1.0, scale=1.0 in e4m3fn=0x38).
    rec_off = 3 * 288
    latent_page[0, rec_off : rec_off + 256] = 0x22
    latent_page[0, rec_off + 256 : rec_off + 288] = 0x38

    tap = PreparedGlobalKVTap(tap_w, latent_page, fake_rotary, page_size=128)
    hidden = torch.randn((2, dim), dtype=torch.bfloat16)
    positions = torch.tensor([10, 11], dtype=torch.int64)
    starts = torch.tensor([10], dtype=torch.int64)
    page_table = torch.tensor([[0, 1]], dtype=torch.int32)

    # Cold slot: all -1 indices -> exact bit-zero delta!
    cold_idx = torch.full((1, 8), -1, dtype=torch.int32)
    delta_cold = tap(hidden, positions=positions, starts=starts, page_table=page_table, selected_indices=cold_idx)
    assert bool(torch.isfinite(delta_cold).all())
    assert float(delta_cold.abs().max().item()) == 0.0

    # Active slot pointing at valid record token 3 -> finite non-zero delta!
    warm_idx = torch.full((1, 8), -1, dtype=torch.int32)
    warm_idx[0, 0] = 3
    kv, kv_valid = dequantize_dsv41_global_kv_cpu(latent_page, page_table, warm_idx, starts, page_size=128)
    assert bool(kv_valid[0, 0].item()) and not bool(kv_valid[0, 1:].any().item())
    assert float(kv[0, 0].float().mean().item()) == pytest.approx(1.0, abs=1e-3)
    delta_warm = tap(hidden, positions=positions, starts=starts, page_table=page_table, selected_indices=warm_idx)
    assert bool(torch.isfinite(delta_warm).all())
    assert float(delta_warm.abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# 7. SM103 rejection, CF_MLP warning, manifest/identity, weight delta, & default-off invariance
# ---------------------------------------------------------------------------


def test_sm103_guards_cfmlp_warning_manifest_and_default_off_invariance(tmp_path):
    bundle = _make_synthetic_stage1_bundle(tmp_path / "stage1", separate_tap_file=True)
    cfmlp = _make_dummy_cfmlp(tmp_path / "cfmlp_wave12.bin")
    spec = SpeculationParameters(
        draft_tokens=7,
        max_draft_tokens=7,
        packed_verification=True,
        draft_prefix_selection="gpu",
    )

    # Default-off identity payload must NOT contain global_kv_tap_sha256.
    base_payload = _preparation_identity_payload({"a": 1}, ["h0"], world_size=4)
    assert "global_kv_tap_sha256" not in base_payload
    tap_payload = _preparation_identity_payload({"a": 1}, ["h0"], world_size=4, global_kv_tap_sha256="abc123")
    assert tap_payload["global_kv_tap_sha256"] == "abc123"

    # SM103 rejection in PreparationConfig.
    params_tap = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
        global_kv_tap_checkpoint=str(bundle),
    )
    with pytest.raises(ValueError, match="SM103.*--global-kv-tap-checkpoint"):
        PreparationConfig(
            parameters=params_tap,
            devices=(0, 1, 2, 3),
            preparation_capabilities=((10, 3),),
        )

    # Multi-arch capabilities including SM89/SM120/SM121 must be ACCEPTED.
    cfg_ok = PreparationConfig(
        parameters=params_tap,
        devices=(0, 1, 2, 3),
        preparation_capabilities=((8, 9), (10, 3), (12, 0), (12, 1)),
    )
    assert cfg_ok.global_kv_tap_checkpoint == str(bundle)

    # Live SM103 device guard rejects SM103, accepts SM89 & SM121.
    with patch("hyperflare_recipes.components.sm103.is_sm103", return_value=True):
        with pytest.raises(ValueError, match="--global-kv-tap-checkpoint"):
            _validate_live_device_sm103_flags(cfg_ok, torch.device("cpu"))
    with patch("hyperflare_recipes.components.sm103.is_sm103", return_value=False):
        _validate_live_device_sm103_flags(cfg_ok, torch.device("cpu"))

    # Combining --confidence-mlp-path with --global-kv-tap-checkpoint emits explicit warning.
    params_both = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
        confidence_mlp_path=str(cfmlp),
        global_kv_tap_checkpoint=str(bundle),
    )
    with pytest.warns(UserWarning, match="confidence-mlp-path"):
        PreparationConfig(
            parameters=params_both,
            devices=(0, 1, 2, 3),
            preparation_capabilities=((12, 1),),
        )

    # DeepSeek41Parameters.validate: rejects SM103, accepts SM89 TP8 & SM121 TP4, emits warning with CF_MLP.
    gpu_sm103 = SimpleNamespace(capability=(10, 3), total_bytes=180 << 30, free_bytes=170 << 30, integrated=False)
    gpu_sm121 = SimpleNamespace(capability=(12, 1), total_bytes=120 << 30, free_bytes=110 << 30, integrated=True)
    gpu_sm89 = SimpleNamespace(capability=(8, 9), total_bytes=48 << 30, free_bytes=45 << 30, integrated=False)
    ctx_sm103 = ParameterContext(recipe=RECIPE, checkpoint=None, root=params_tap, gpus=(gpu_sm103,) * 4, world_size=4)
    with pytest.raises(UsageError, match="SM103"):
        params_tap.validate(ctx_sm103)

    ctx_sm121 = ParameterContext(recipe=RECIPE, checkpoint=None, root=params_tap, gpus=(gpu_sm121,) * 4, world_size=4)
    params_tap.validate(ctx_sm121)

    ctx_sm89 = ParameterContext(recipe=RECIPE, checkpoint=None, root=params_tap, gpus=(gpu_sm89,) * 8, world_size=8)
    params_tap.validate(ctx_sm89)

    ctx_both = ParameterContext(recipe=RECIPE, checkpoint=None, root=params_both, gpus=(gpu_sm121,) * 4, world_size=4)
    with pytest.warns(UserWarning, match="confidence-mlp-path"):
        params_both.validate(ctx_both)

    # Manifest parameters include global_kv_tap_sha256 ONLY when enabled.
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
    assert entries_on["deepseek41.global_kv_tap_sha256"][1] == inspect_global_kv_tap_checkpoint(bundle)["checkpoint_sha256"]

    # adjust_weights_bytes adds exact GLOBAL_KV_TAP_DEVICE_BYTES + GLOBAL_KV_INDEX_STATE_OVERHEAD_BYTES.
    base_bytes = params_off.adjust_weights_bytes(100 << 30, ctx_sm121)
    tap_bytes = params_tap.adjust_weights_bytes(100 << 30, ctx_sm121)
    assert tap_bytes - base_bytes == GLOBAL_KV_TAP_DEVICE_BYTES + GLOBAL_KV_INDEX_STATE_OVERHEAD_BYTES


def test_prepare_draft_batch_gate_and_default_off():
    """Verify _prepare_draft enables GlobalKVTap only for 0 < batch < 16 when index state exists."""
    captured = []

    def _fake_draft(*args, **kwargs):
        captured.append(kwargs)
        return "ok"

    idx_state = GlobalKVIndexState.allocate(32, "cpu", topk=16)
    with patch("hyperflare_recipes.recipes.deepseek41.bootstrap.PreparedDraft", side_effect=_fake_draft):
        for batch in (1, 2, 4, 8, 16, 32):
            meta = SimpleNamespace(starts=torch.zeros(batch, dtype=torch.int32))
            _prepare_draft(
                "w", "s", meta, "p",
                draft_vocabulary_runtime="rt",
                global_kv_index_state=idx_state,
            )
            assert captured[-1]["use_global_kv_tap"] is (batch < 16)
        # Default-off (global_kv_index_state=None): always False even at batch=1.
        meta1 = SimpleNamespace(starts=torch.zeros(1, dtype=torch.int32))
        _prepare_draft(
            "w", "s", meta1, "p",
            draft_vocabulary_runtime="rt",
            global_kv_index_state=None,
        )
        assert captured[-1]["use_global_kv_tap"] is False
