# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T067 / DSF-B067: EXL3 half-bit mcg admission and mixed MTP routed/shared widths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.recipes.deepseek41 import config as ds_config
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.exl3 import (
    EXL3_EXPERT_BITS,
    _exl3_tile_bits,
    _inspect_exl3_linear_sources,
    _inspect_local_exl3_layer_bits,
    estimate_exl3_checkpoint_bytes,
    load_exl3_mul1_experts,
    validate_exl3_quantization,
)


def _exl3_config(*, codebook: str = "mul1", avg_bits: float = 2.5,
                 mtp_bits: float = 4.0) -> dict:
    text = {
        **ds_config.TEXT_GEOMETRY,
        **ds_config.QUALIFIED_ENCODER_SCHEDULE,
        "swiglu_limit": 10.0,
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    text["compress_ratios"] = list(text["compress_ratios"]) + [0, 0, 0]
    return {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": text,
        "quantization_config": {
            "quant_method": "exl3",
            "version": "1.6.1",
            "avg_bits": avg_bits,
            "head_bits": 6,
            "out_scales": "always",
            "codebook": codebook,
            "mtp_bits": mtp_bits,
        },
    }


def _tile_words(bits: int | float) -> int:
    return int(round(float(bits) * 16))


def _write_exl3_header(
    metadata: Path,
    *,
    backbone_bits: int,
    mtp_bits: list[int | float],
    shared_mtp_bits: int | None = None,
    backbone_experts: int = 384,
    draft_experts: int = 128,
    backbone_overrides: dict[tuple[int, int, str], int | float] | None = None,
    mtp_overrides: dict[tuple[int, int, str], int | float] | None = None,
    omit_trellis: set[tuple[str, int, int, str]] | None = None,
    codebook: str = "mul1",
    marker_overrides: dict[tuple[str, int, int, str], tuple[str, ...]] | None = None,
    omit_draft_layers: set[int] | None = None,
) -> None:
    """Write a full per-expert/per-projection EXL3 trellis and codebook-marker header fixture."""
    metadata.mkdir(parents=True, exist_ok=True)
    backbone_overrides = backbone_overrides or {}
    mtp_overrides = mtp_overrides or {}
    omit_trellis = omit_trellis or set()
    marker_overrides = marker_overrides or {}
    omit_draft_layers = omit_draft_layers or set()
    sentinels = {
        "mul1": torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32),
        "mcg": torch.tensor(0xCBAC1FED - 2**32, dtype=torch.int32),
    }
    tensors: dict[str, torch.Tensor] = {}

    def _add_header(kind: str, layer: int, expert: int, proj: str, bits: int | float):
        key = (kind, layer, expert, proj)
        base = f"{'mtp' if kind == 'mtp' else 'layers'}.{layer}.ffn.experts.{expert}.{proj}"
        if key not in omit_trellis:
            tensors[f"{base}.trellis"] = torch.zeros(
                (1, 1, _tile_words(bits)), dtype=torch.int16
            )
        for marker in marker_overrides.get(key, (codebook,)):
            tensors[f"{base}.{marker}"] = sentinels[marker].clone()

    for layer in range(40):
        for expert in range(backbone_experts):
            for proj in ("w1", "w3", "w2"):
                bits = backbone_overrides.get((layer, expert, proj), backbone_bits)
                _add_header("layers", layer, expert, proj, bits)
    for layer, bits in enumerate(mtp_bits):
        if layer in omit_draft_layers:
            continue
        for expert in range(draft_experts):
            for proj in ("w1", "w3", "w2"):
                expert_bits = mtp_overrides.get((layer, expert, proj), bits)
                _add_header("mtp", layer, expert, proj, expert_bits)
    if shared_mtp_bits is not None:
        tensors["mtp.0.ffn.shared_experts.w1.trellis"] = torch.zeros(
            (1, 1, _tile_words(shared_mtp_bits)), dtype=torch.int16
        )
        tensors[f"mtp.0.ffn.shared_experts.w1.{codebook}"] = sentinels[codebook].clone()
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(metadata / shard))
    (metadata / "config.json").write_text(json.dumps(_exl3_config(codebook=codebook)))
    (metadata / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {name: shard for name in sorted(tensors)},
    }))


def _fake_expert_loader(
    prefixes: list[str],
    *,
    bits_by_expert_proj: dict[tuple[int, str], int | float] | None = None,
    default_bits: int = 4,
    codebook: str = "mul1",
    hidden: int = 128,
    inter: int = 128,
    omit_keys: set[str] | None = None,
):
    bits_by_expert_proj = bits_by_expert_proj or {}
    omit_keys = omit_keys or set()
    hidden_tiles, inter_tiles = hidden // 16, inter // 16
    sentinel_value = 0x83DCD12D if codebook == "mul1" else 0xCBAC1FED
    sentinel = torch.tensor([sentinel_value - 2**32], dtype=torch.int32)
    sources: dict[str, torch.Tensor] = {}
    for idx, prefix in enumerate(prefixes):
        for proj in ("w1", "w3", "w2"):
            bits = bits_by_expert_proj.get((idx, proj), default_bits)
            tile_words = _tile_words(bits)
            if proj in ("w1", "w3"):
                t_shape = (hidden_tiles, inter_tiles, tile_words)
                suh_shape, svh_shape = (hidden,), (inter,)
            else:
                t_shape = (inter_tiles, hidden_tiles, tile_words)
                suh_shape, svh_shape = (inter,), (hidden,)
            base = f"{prefix}.{proj}"
            entries = {
                f"{base}.trellis": torch.zeros(t_shape, dtype=torch.int16),
                f"{base}.suh": torch.zeros(suh_shape, dtype=torch.float16),
                f"{base}.svh": torch.zeros(svh_shape, dtype=torch.float16),
                f"{base}.{codebook}": sentinel,
            }
            for key, tensor in entries.items():
                if key not in omit_keys:
                    sources[key] = tensor
    return type(
        "Loader",
        (),
        {
            "_sources": sources,
            "_require_open": lambda self: None,
            "device": torch.device("cpu"),
        },
    )()


def test_t067_half_bit_mcg_exl3_quantization_admitted():
    quant = {
        "quant_method": "exl3",
        "codebook": "mcg",
        "out_scales": "always",
        "avg_bits": 2.5,
        "mtp_bits": 2.5,
        "head_bits": 6,
        "version": "1.6.1",
    }
    validate_exl3_quantization(quant)
    loaded = ModelConfig.from_dict(_exl3_config(codebook="mcg", avg_bits=2.5, mtp_bits=2.5))
    assert loaded.is_exl3
    assert loaded.quantization["codebook"] == "mcg"

    for bad_codebook in ("3inst", "lut_e4m3"):
        with pytest.raises(ValueError, match=bad_codebook):
            validate_exl3_quantization({
                "quant_method": "exl3", "codebook": bad_codebook, "out_scales": "always",
            })


def test_t067_mixed_mtp_routed_k4_shared_k8_accepted_and_accounted(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    metadata = tmp_path / "mixed_mtp"
    # MTP routed experts at K4 with shared experts at K8 (convert.py -mb 4 -hq 2).
    delta = (tmp_path / "melted_mtp")
    _write_exl3_header(metadata, backbone_bits=3, mtp_bits=[4, 4, 4], shared_mtp_bits=8)
    _write_exl3_header(delta, backbone_bits=3, mtp_bits=[6, 6, 6], shared_mtp_bits=8)

    backbone_bits, draft_bits = _inspect_local_exl3_layer_bits(metadata, 40, 3)
    assert backbone_bits == [3] * 40
    assert draft_bits == [4, 4, 4]
    assert (metadata / "model.safetensors.index.json").is_file()
    # Routed MTP K4 with dense shared-expert K8 must be admitted; the K6 delta
    # measures routed-width accounting without asking the loader to execute K8.
    estimate = estimate_exl3_checkpoint_bytes(metadata, cfg)
    estimate_k6 = estimate_exl3_checkpoint_bytes(delta, cfg)
    text = cfg["text_config"]
    draft_experts = int(text["dspark_n_routed_experts"])
    hidden = int(text["hidden_size"])
    inter = int(text["moe_intermediate_size"])
    expected_delta = 3 * 3 * draft_experts * hidden * inter * (6 - 4) // 8
    assert estimate_k6.draft_sharded_inter_bytes - estimate.draft_sharded_inter_bytes == expected_delta


def test_t067_mixed_mtp_unsupported_k17_rejected_with_diagnostics(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    metadata = tmp_path / "bad_k17"
    _write_exl3_header(metadata, backbone_bits=3, mtp_bits=[4, 4, 17], shared_mtp_bits=8)
    with pytest.raises(ValueError, match=r"(?i)(k2|bitrate|K17|mtp\.)"):
        estimate_exl3_checkpoint_bytes(metadata, cfg)


def test_t067_half_step_40_word_tile_is_explicitly_unsupported(tmp_path):
    # A genuine K2.5 half-step trellis has 40 int16 words; it must be parsed as
    # K2.5 (not "invalid width") and rejected with a clear unsupported message
    # consistently by estimator/inspection and both dense/expert loaders.
    with pytest.raises(ValueError, match=r"(?i)half-step.*K2\.5|K2\.5.*unsupported"):
        _exl3_tile_bits(
            40, name="mtp.0.ffn.experts.0.w1.trellis", allowed=EXL3_EXPERT_BITS
        )

    metadata = tmp_path / "k25_routed"
    _write_exl3_header(
        metadata, backbone_bits=3, mtp_bits=[4, 4, 2.5], shared_mtp_bits=8
    )
    with pytest.raises(ValueError, match=r"(?i)(K2\.5|half-step).*unsupported"):
        _inspect_local_exl3_layer_bits(metadata, 40, 3)
    with pytest.raises(ValueError, match=r"(?i)(K2\.5|half-step).*unsupported"):
        estimate_exl3_checkpoint_bytes(metadata, _exl3_config(mtp_bits=4.0))

    hidden, inter = 128, 128
    hidden_tiles, inter_tiles = hidden // 16, inter // 16
    sentinel = torch.tensor([0x83DCD12D - 2**32], dtype=torch.int32)

    def _dense_loader(marker: str, tile_words: int):
        prefix = "layers.0.attn.wkv"
        sources = {
            f"{prefix}.trellis": torch.zeros(
                (hidden_tiles, inter_tiles, tile_words), dtype=torch.int16
            ),
            f"{prefix}.suh": torch.zeros((hidden,), dtype=torch.float16),
            f"{prefix}.svh": torch.zeros((inter,), dtype=torch.float16),
            f"{prefix}.{marker}": sentinel,
        }
        return type("Loader", (), {"_sources": sources})()

    with pytest.raises(ValueError, match=r"(?i)MCG dense.*unsupported"):
        _inspect_exl3_linear_sources(_dense_loader("mcg", 40), "layers.0.attn.wkv")
    with pytest.raises(ValueError, match=r"(?i)(K2\.5|half-step).*unsupported"):
        _inspect_exl3_linear_sources(_dense_loader("mul1", 40), "layers.0.attn.wkv")
    trellis, suh, svh, mul1, n_dim, k_dim, tile_i16 = _inspect_exl3_linear_sources(
        _dense_loader("mul1", 96), "layers.0.attn.wkv"
    )
    assert (n_dim, k_dim, tile_i16) == (128, 128, 96)

    expert_sources: dict[str, torch.Tensor] = {}
    prefix = "layers.0.ffn.experts.0"
    for proj in ("w1", "w3", "w2"):
        base = f"{prefix}.{proj}"
        expert_sources[f"{base}.trellis"] = torch.zeros(
            (hidden_tiles, inter_tiles, 40), dtype=torch.int16
        )
        expert_sources[f"{base}.suh"] = torch.zeros((hidden,), dtype=torch.float16)
        expert_sources[f"{base}.svh"] = torch.zeros((inter,), dtype=torch.float16)
        expert_sources[f"{base}.mul1"] = sentinel
    expert_loader = type(
        "Loader",
        (),
        {
            "_sources": expert_sources,
            "_require_open": lambda self: None,
            "device": torch.device("cpu"),
        },
    )()
    with pytest.raises(ValueError, match=r"(?i)(K2\.5|half-step).*unsupported"):
        load_exl3_mul1_experts(
            expert_loader,
            [prefix],
            hidden_size=hidden,
            intermediate_size=inter,
            intermediate_range=None,
            swiglu_limit=None,
            layer=0,
        )


def test_t067_routed_expert_inspection_matches_loader_bitrates(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    for bits in (1, 7, 8):
        metadata = tmp_path / f"routed_k{bits}"
        _write_exl3_header(
            metadata, backbone_bits=3, mtp_bits=[4, 4, bits], shared_mtp_bits=8
        )
        with pytest.raises(ValueError, match=rf"(?i)(K{bits}|bitrate)"):
            _inspect_local_exl3_layer_bits(metadata, 40, 3)
        with pytest.raises(ValueError, match=rf"(?i)(K{bits}|bitrate)"):
            estimate_exl3_checkpoint_bytes(metadata, cfg)

    # MCG routed experts require K3+ (b12x TrellisSource rejects MCG below K3).
    mcg_k2 = tmp_path / "mcg_k2"
    _write_exl3_header(
        mcg_k2,
        backbone_bits=3,
        mtp_bits=[4, 4, 2],
        shared_mtp_bits=8,
        codebook="mcg",
    )
    with pytest.raises(ValueError, match=r"(?i)(K2|bitrate)"):
        _inspect_local_exl3_layer_bits(mcg_k2, 40, 3, codebook="mcg")
    # Shared-expert dense K8 does not make routed K4 inspection fail.
    mixed = tmp_path / "routed_k4_shared_k8"
    _write_exl3_header(
        mixed, backbone_bits=3, mtp_bits=[4, 4, 4], shared_mtp_bits=8
    )
    backbone_bits, draft_bits = _inspect_local_exl3_layer_bits(mixed, 40, 3)
    assert backbone_bits == [3] * 40
    assert draft_bits == [4, 4, 4]


def test_t067_local_inferred_mcg_codebook_rejects_k2_bitrate(tmp_path):
    cfg = _exl3_config(codebook="mcg", mtp_bits=4.0)
    cfg["quantization_config"].pop("codebook")

    # No explicit or config codebook: infer MCG from the .mcg markers. Supported
    # K3+ headers still inspect cleanly.
    valid = tmp_path / "inferred_mcg_valid"
    _write_exl3_header(
        valid,
        backbone_bits=3,
        mtp_bits=[4, 3, 3],
        shared_mtp_bits=8,
        codebook="mcg",
    )
    (valid / "config.json").write_text(json.dumps(cfg))
    backbone_bits, draft_bits = _inspect_local_exl3_layer_bits(valid, 40, 3)
    assert backbone_bits == [3] * 40
    assert draft_bits == [4, 3, 3]

    # An inferred MCG codebook must not permit K2: recompute allowed bitrates after
    # marker-based codebook inference so estimator/loader admission stays aligned.
    reject = tmp_path / "inferred_mcg_k2"
    _write_exl3_header(
        reject,
        backbone_bits=3,
        mtp_bits=[4, 4, 2],
        shared_mtp_bits=8,
        codebook="mcg",
    )
    (reject / "config.json").unlink()
    with pytest.raises(ValueError, match=r"(?i)(K2|bitrate)"):
        _inspect_local_exl3_layer_bits(reject, 40, 3)

    # Loader parity: MCG K2 is rejected by the routed loader as well.
    loader = _fake_expert_loader(
        ["layers.0.ffn.experts.0"],
        bits_by_expert_proj={(0, "w1"): 2},
        default_bits=3,
        codebook="mcg",
    )
    with pytest.raises(ValueError, match=r"(?i)(K2|bitrate)"):
        load_exl3_mul1_experts(
            loader,
            ["layers.0.ffn.experts.0"],
            hidden_size=128,
            intermediate_size=128,
            intermediate_range=None,
            swiglu_limit=None,
            layer=0,
        )


def test_t067_estimator_and_loader_reject_mismatched_expert_and_projection(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    cases = [
        ("expert_mismatch_k6", {(0, 1, "w2"): 6}, {}, r"mixed-bitrate.*expert 1 w2"),
        ("projection_mismatch_k6", {(0, 0, "w2"): 6}, {}, r"mixed-bitrate.*expert 0 w2"),
        ("expert_mismatch_k25", {}, {(0, 1, "w1"): 2.5}, r"(?i)(K2\.5|half-step).*unsupported"),
    ]
    for name, backbone_overrides, mtp_overrides, pattern in cases:
        metadata = tmp_path / name
        _write_exl3_header(
            metadata,
            backbone_bits=3,
            mtp_bits=[4, 4, 4],
            backbone_overrides=backbone_overrides,
            mtp_overrides=mtp_overrides,
        )
        with pytest.raises(ValueError, match=pattern):
            _inspect_local_exl3_layer_bits(metadata, 40, 3)
        with pytest.raises(ValueError, match=pattern):
            estimate_exl3_checkpoint_bytes(metadata, cfg)

    # Loader rejects the same per-expert/projection mismatches.
    prefixes = ["layers.0.ffn.experts.0", "layers.0.ffn.experts.1"]
    loader_mismatch = _fake_expert_loader(
        prefixes, bits_by_expert_proj={(0, "w2"): 6}, default_bits=4
    )
    with pytest.raises(ValueError, match=r"mixed-bitrate.*expert 0 w2"):
        load_exl3_mul1_experts(
            loader_mismatch,
            prefixes,
            hidden_size=128,
            intermediate_size=128,
            intermediate_range=None,
            swiglu_limit=None,
            layer=0,
        )
    loader_k25 = _fake_expert_loader(
        prefixes, bits_by_expert_proj={(1, "w1"): 2.5}, default_bits=4
    )
    with pytest.raises(ValueError, match=r"(?i)(K2\.5|half-step).*unsupported"):
        load_exl3_mul1_experts(
            loader_k25,
            prefixes,
            hidden_size=128,
            intermediate_size=128,
            intermediate_range=None,
            swiglu_limit=None,
            layer=0,
        )


def test_t067_estimator_and_loader_require_every_expert_projection_trellis(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    metadata = tmp_path / "missing_expert_projection"
    _write_exl3_header(
        metadata,
        backbone_bits=3,
        mtp_bits=[4, 4, 4],
        omit_trellis={("layers", 0, 5, "w3")},
    )
    with pytest.raises(ValueError, match=r"missing EXL3 expert tensor .*experts\.5\.w3\.trellis"):
        _inspect_local_exl3_layer_bits(metadata, 40, 3)
    with pytest.raises(ValueError, match=r"missing EXL3 expert tensor .*experts\.5\.w3\.trellis"):
        estimate_exl3_checkpoint_bytes(metadata, cfg)

    prefixes = ["layers.0.ffn.experts.0"]
    loader = _fake_expert_loader(
        prefixes, default_bits=4, omit_keys={"layers.0.ffn.experts.0.w3.trellis"}
    )
    with pytest.raises(ValueError, match=r"missing EXL3 expert tensor .*w3\.trellis"):
        load_exl3_mul1_experts(
            loader,
            prefixes,
            hidden_size=128,
            intermediate_size=128,
            intermediate_range=None,
            swiglu_limit=None,
            layer=0,
        )


def test_t067_estimator_accepts_supported_k6_routed_headers(tmp_path):
    cfg = _exl3_config(mtp_bits=6.0)
    metadata = tmp_path / "routed_k6"
    _write_exl3_header(metadata, backbone_bits=6, mtp_bits=[6, 6, 6])
    backbone_bits, draft_bits = _inspect_local_exl3_layer_bits(metadata, 40, 3)
    assert backbone_bits == [6] * 40
    assert draft_bits == [6, 6, 6]
    estimate = estimate_exl3_checkpoint_bytes(metadata, cfg)
    assert estimate.backbone_routed_sharded_bytes > 0


def test_t067_local_missing_probe_fails_closed(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    metadata = tmp_path / "missing_probe"
    _write_exl3_header(
        metadata,
        backbone_bits=3,
        mtp_bits=[4, 4, 4],
        shared_mtp_bits=8,
        omit_trellis={("layers", 0, 0, "w1")},
    )
    pattern = r"missing EXL3 expert tensor .*layers\.0\.ffn\.experts\.0\.w1\.trellis"
    with pytest.raises(ValueError, match=pattern):
        _inspect_local_exl3_layer_bits(metadata, 40, 3)
    with pytest.raises(ValueError, match=pattern):
        estimate_exl3_checkpoint_bytes(metadata, cfg)


def test_t067_local_missing_marker_fails_closed(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    metadata = tmp_path / "missing_marker"
    _write_exl3_header(
        metadata,
        backbone_bits=3,
        mtp_bits=[4, 4, 4],
        shared_mtp_bits=8,
        marker_overrides={("layers", 0, 5, "w3"): ()},
    )
    pattern = r"layers\.0\.ffn\.experts\.5\.w3: missing EXL3 codebook marker"
    with pytest.raises(ValueError, match=pattern):
        _inspect_local_exl3_layer_bits(metadata, 40, 3)
    with pytest.raises(ValueError, match=pattern):
        estimate_exl3_checkpoint_bytes(metadata, cfg)

    prefixes = ["layers.0.ffn.experts.0"]
    loader = _fake_expert_loader(
        prefixes,
        default_bits=4,
        omit_keys={"layers.0.ffn.experts.0.w3.mul1"},
    )
    with pytest.raises(ValueError, match=r"missing EXL3 expert tensor .*w3\.mul1"):
        load_exl3_mul1_experts(
            loader,
            prefixes,
            hidden_size=128,
            intermediate_size=128,
            intermediate_range=None,
            swiglu_limit=None,
            layer=0,
        )


def test_t067_local_marker_mismatch_and_ambiguity_rejected(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    mismatch = tmp_path / "marker_mismatch"
    _write_exl3_header(
        mismatch,
        backbone_bits=3,
        mtp_bits=[4, 4, 4],
        marker_overrides={("mtp", 0, 1, "w2"): ("mcg",)},
    )
    pattern = r"mtp\.0\.ffn\.experts\.1\.w2: EXL3 expert uses \.mcg marker but checkpoint codebook is mul1"
    with pytest.raises(ValueError, match=pattern):
        _inspect_local_exl3_layer_bits(mismatch, 40, 3)
    with pytest.raises(ValueError, match=pattern):
        estimate_exl3_checkpoint_bytes(mismatch, cfg)

    ambiguous = tmp_path / "marker_ambiguous"
    _write_exl3_header(
        ambiguous,
        backbone_bits=3,
        mtp_bits=[4, 4, 4],
        marker_overrides={("mtp", 0, 1, "w2"): ("mul1", "mcg")},
    )
    pattern = r"mtp\.0\.ffn\.experts\.1\.w2: EXL3 expert carries both \.mul1 and \.mcg markers"
    with pytest.raises(ValueError, match=pattern):
        _inspect_local_exl3_layer_bits(ambiguous, 40, 3)
    with pytest.raises(ValueError, match=pattern):
        estimate_exl3_checkpoint_bytes(ambiguous, cfg)


def test_t067_local_partial_draft_fails_closed(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    metadata = tmp_path / "partial_draft"
    _write_exl3_header(
        metadata,
        backbone_bits=3,
        mtp_bits=[4, 4, 4],
        shared_mtp_bits=8,
        omit_draft_layers={2},
    )
    pattern = r"missing EXL3 expert tensor .*mtp\.2\.ffn\.experts\.0\.w1\.trellis"
    with pytest.raises(ValueError, match=pattern):
        _inspect_local_exl3_layer_bits(metadata, 40, 3)
    with pytest.raises(ValueError, match=pattern):
        estimate_exl3_checkpoint_bytes(metadata, cfg)


def test_t067_local_unreadable_shard_fails_closed(tmp_path):
    cfg = _exl3_config(mtp_bits=4.0)
    metadata = tmp_path / "unreadable_shard"
    _write_exl3_header(metadata, backbone_bits=3, mtp_bits=[4, 4, 4])
    shard = metadata / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"not a safetensors archive\n")
    pattern = r"unreadable EXL3 checkpoint shard"
    with pytest.raises(ValueError, match=pattern):
        _inspect_local_exl3_layer_bits(metadata, 40, 3)
    with pytest.raises(ValueError, match=pattern):
        estimate_exl3_checkpoint_bytes(metadata, cfg)

    malformed_index = tmp_path / "malformed_index"
    malformed_index.mkdir()
    (malformed_index / "config.json").write_text(json.dumps(cfg))
    (malformed_index / "model.safetensors.index.json").write_text("{not json")
    with pytest.raises(ValueError, match=r"unreadable EXL3 checkpoint index"):
        _inspect_local_exl3_layer_bits(malformed_index, 40, 3)
    with pytest.raises(ValueError, match=r"unreadable EXL3 checkpoint index"):
        estimate_exl3_checkpoint_bytes(malformed_index, cfg)
