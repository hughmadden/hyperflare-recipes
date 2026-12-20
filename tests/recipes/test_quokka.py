# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Contract, planning, weight loading, template, and relay tests for Matilda Quokka 1 40B."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ignition.errors import UsageError
from ignition.parameters import MixedPrefillParameters, SpeculationParameters, VisionParameters

from hyperflare_recipes.recipes.qwen38_dense.recipe import (
    QUOKKA_ARCHITECTURE,
    QUOKKA_DEFAULT_KV_CACHE_DTYPE,
    QUOKKA_FP8_KV_BYTES_PER_TOKEN,
    QUOKKA_IMAGE_STATE_ROW_BYTES,
    QUOKKA_KV_BYTES_PER_TOKEN,
    QUOKKA_LEGACY_ARCHITECTURE,
    QUOKKA_LEGACY_STORED_BYTES,
    QUOKKA_MODEL_ID,
    QUOKKA_ONLINE_MXFP8_SAVED_BYTES,
    QUOKKA_PAGE_BYTES,
    QUOKKA_RECIPE,
    QUOKKA_REVISION,
    QUOKKA_STATE_ROW_BYTES,
    QUOKKA_STORED_BYTES,
    QUOKKA_VALID_VOCABULARY,
    RECIPE as QWEN38_DENSE_RECIPE,
    quokka_state_row_bytes,
)

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30


def _quokka_vision_config(*, out_hidden_size: int = 5120) -> dict:
    return {
        "model_type": "quokka_image_tower",
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": out_hidden_size,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    }


def _quokka_raw_config(*, layers: int = 96, relay_after_layer: int = 43, hidden_size: int = 5120,
                       intermediate_size: int = 17408, vocab_size: int = 248320,
                       num_attention_heads: int = 24, num_key_value_heads: int = 4,
                       vision: bool = True) -> dict:
    layer_types = [
        "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
        for index in range(layers)
    ]
    raw = {
        "architectures": [QUOKKA_ARCHITECTURE],
        "model_type": "quokka",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "bos_token_id": min(248044, vocab_size - 1),
        "dtype": "bfloat16",
        "eos_token_id": min(248044, vocab_size - 1),
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "layer_types": layer_types,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "mtp_num_hidden_layers": 0,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": num_attention_heads,
        "num_hidden_layers": layers,
        "num_key_value_heads": num_key_value_heads,
        "output_gate_type": "swish",
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": vocab_size,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "relay_after_layer": relay_after_layer,
    }
    if vision:
        raw["vision_config"] = _quokka_vision_config(out_hidden_size=hidden_size)
    return raw


def _stock_qwen38_dense_raw_config() -> dict:
    text = _quokka_raw_config(layers=4, relay_after_layer=1)
    text["model_type"] = "qwen3_5_text"
    text.pop("architectures")
    text.pop("relay_after_layer")
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": text,
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {},
        },
    }


def test_quokka_recipe_imports_without_model_dependencies():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.qwen38_dense.recipe import QUOKKA_RECIPE;"
            " assert QUOKKA_RECIPE.name == 'quokka';"
            " assert QUOKKA_RECIPE.served_model_name == 'Matilda-Quokka-1';"
            " assert not {'torch', 'transformers', 'flare_heliopause', 'b12x'} & set(sys.modules)",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_quokka_recipe_declaration_and_registry(tmp_path):
    pytest.importorskip("google.protobuf")
    from hyperflare_recipes.recipes import aliases, resolve

    assert "matilda-quokka-1" in aliases()
    resolved = resolve("matilda-quokka-1")
    assert resolved.recipe is QUOKKA_RECIPE
    assert resolved.recipe is not QWEN38_DENSE_RECIPE
    assert resolved.recipe.served_name(resolved.checkpoint) == "Matilda-Quokka-1"
    checkpoint = resolved.checkpoint
    assert checkpoint.repository == QUOKKA_MODEL_ID
    assert checkpoint.revision == QUOKKA_REVISION
    assert checkpoint.architecture == QUOKKA_ARCHITECTURE
    assert checkpoint.stored_bytes == QUOKKA_STORED_BYTES == 79_171_531_744
    assert checkpoint.device_bytes == QUOKKA_STORED_BYTES
    assert resolve(f"{QUOKKA_MODEL_ID}@{QUOKKA_REVISION}").checkpoint is checkpoint
    legacy = QUOKKA_RECIPE.checkpoints[1]
    assert legacy.architecture == QUOKKA_LEGACY_ARCHITECTURE
    assert legacy.stored_bytes == QUOKKA_LEGACY_STORED_BYTES == 78_250_071_552

    # Local directory resolution matches QuokkaForCausalLM without touching Qwen3.8 dense.
    local_dir = tmp_path / "quokka-local"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(json.dumps({"architectures": [QUOKKA_ARCHITECTURE]}))
    (local_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": QUOKKA_STORED_BYTES}})
    )
    local = resolve(str(local_dir))
    assert local.recipe is QUOKKA_RECIPE
    assert local.checkpoint.architecture == QUOKKA_ARCHITECTURE

    # Capacity and cache geometry: 262,144 tokens, 128-token pages, 16 concurrent, Vision-ON, TP1/2/4.
    assert QUOKKA_RECIPE.context == 262_144
    assert QUOKKA_RECIPE.page_tokens == 128
    assert QUOKKA_RECIPE.concurrency == 16
    assert QUOKKA_RECIPE.speculation == SpeculationParameters(
        draft_tokens=7,
        max_draft_tokens=7,
        token_capacity=128,
        packed_verification=True,
        graph_budget=64,
        method="dflash2",
        supported_methods=("dflash2",),
    )
    assert checkpoint.draft_bytes == 0
    assert QUOKKA_RECIPE.verification_rows == 0
    assert QUOKKA_RECIPE.benchmark_world_sizes == (1, 2, 4)
    assert QUOKKA_RECIPE.speculation_study is True
    assert QUOKKA_RECIPE.benchmark_language_model_only is False
    assert QUOKKA_RECIPE.live_rows(16, QUOKKA_RECIPE.speculation) == 17
    assert QUOKKA_RECIPE.parameters.vision is not None
    assert QUOKKA_RECIPE.parameters.vision.language_model_only is False
    assert QUOKKA_RECIPE.parameters.vision.effective_image_concurrency(2) == 2
    assert (QUOKKA_RECIPE.max_images, QUOKKA_RECIPE.image_bytes) == (4, 32 << 20)
    assert QUOKKA_RECIPE.tensor_parallel == (1, 2, 4)
    costs = QUOKKA_RECIPE.costs(1, None)
    assert QUOKKA_DEFAULT_KV_CACHE_DTYPE == "nvfp4_4o6kv"
    assert costs.page_bytes == QUOKKA_PAGE_BYTES == 24 * 2 * 128 * 4 * (128 + 16)
    assert costs.page_bytes * 16 == 24 * 2 * 128 * 4 * 256 * 9
    assert costs.state_row_bytes == QUOKKA_STATE_ROW_BYTES
    assert costs.image_state_row_bytes == QUOKKA_IMAGE_STATE_ROW_BYTES
    for world in (1, 2, 4):
        assert QUOKKA_RECIPE.ranks[world].state_row_bytes == quokka_state_row_bytes(
            world, mtp=True, verification_width=8,
        )
        assert QUOKKA_RECIPE.ranks[world].image_state_row_bytes == quokka_state_row_bytes(
            world, rotary_offset=True, mtp=True, verification_width=8,
        )
        assert QUOKKA_RECIPE.plain_ranks[world].state_row_bytes == quokka_state_row_bytes(
            world, mtp=False, verification_width=8,
        )
        assert QUOKKA_RECIPE.plain_ranks[world].image_state_row_bytes == quokka_state_row_bytes(
            world, rotary_offset=True, mtp=False, verification_width=8,
        )
    assert QUOKKA_KV_BYTES_PER_TOKEN == 27_648
    assert QUOKKA_FP8_KV_BYTES_PER_TOKEN == 49_152
    assert (QUOKKA_FP8_KV_BYTES_PER_TOKEN - QUOKKA_KV_BYTES_PER_TOKEN) / QUOKKA_FP8_KV_BYTES_PER_TOKEN == 0.4375

    # Stock Qwen3.8 dense remains unchanged.
    assert QWEN38_DENSE_RECIPE.speculation is not None
    assert QWEN38_DENSE_RECIPE.parameters.vision is not None
    assert QWEN38_DENSE_RECIPE.concurrency == 32


def test_quokka_model_card_defaults_allow_explicit_greedy_requests():
    defaults = QUOKKA_RECIPE.sampling_defaults
    assert defaults.as_dict() == {
        "seed": 0,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "ranges": {
            "temperature": {"min": 0.6, "max": 1.0},
            "top_p": {"min": 0.95, "max": 1.0},
            "top_k": {"min": -1, "max": QUOKKA_VALID_VOCABULARY},
        },
    }
    assert QUOKKA_VALID_VOCABULARY == 248_077


def test_quokka_sampling_defaults_accept_full_vocabulary_and_greedy_top_k():
    defaults = QUOKKA_RECIPE.sampling_defaults
    assert defaults.top_k == 20
    assert replace(defaults, top_k=-1).top_k == -1
    assert replace(defaults, top_k=1).top_k == 1
    with pytest.raises(ValueError, match="invalid sampling range"):
        replace(defaults, top_k=QUOKKA_VALID_VOCABULARY + 1)


def test_quokka_valid_vocabulary_reaches_prepared_sampling(monkeypatch):
    torch = pytest.importorskip("torch")
    from hyperflare_recipes.components import paged_generation as pg

    observed = {}

    class DummyAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class DummySampling:
        def __init__(self, logits, *args, valid_vocabulary=None, sample_enabled=None):
            observed["valid_vocabulary"] = valid_vocabulary

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

        def record_completion(self):
            pass

    class DummyBatch:
        rows = 1
        validation_input = torch.zeros(1)
        validation_sum = torch.zeros(1)
        requests = object()
        metadata = SimpleNamespace(
            state_rows=torch.tensor([1], dtype=torch.int64),
            lengths=torch.tensor([4], dtype=torch.int32),
            live_counts=torch.tensor([4, 1], dtype=torch.int32),
            starts=torch.tensor([0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            token_ids=torch.zeros(4, dtype=torch.int64),
            positions=torch.arange(4, dtype=torch.int32),
        )
        inputs = SimpleNamespace(
            row_slot_ids=torch.zeros(1, dtype=torch.int32),
            row_generations=torch.zeros(1, dtype=torch.int64),
            live_rows=torch.ones(1, dtype=torch.int32),
            sample_enabled=torch.ones(1, dtype=torch.bool),
        )

        def functional(self):
            pass

    class DummyDecoder:
        weights = SimpleNamespace(draft=None)
        scratch = SimpleNamespace(logits=torch.zeros((1, 16)))
        auxiliary = None
        pool = SimpleNamespace(last_hidden=torch.zeros((2, 8)))
        head = None

        def release_outputs(self):
            pass

    monkeypatch.setattr(pg, "PreparedAllReduce", DummyAllReduce)
    monkeypatch.setattr(pg, "PreparedSampling", DummySampling)
    pg.PreparedGeneration(
        DummyDecoder(), DummyBatch(), object(),
        torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int64),
        runtime=None, coordinator=None, session=None,
        name="prefill.generation", workspace=None, sample=False,
        valid_vocabulary=QUOKKA_VALID_VOCABULARY,
    )
    assert observed == {"valid_vocabulary": 248_077}
    assert pg.sampling_vocabulary_kwargs(None) == {}
    with pytest.raises(ValueError, match="positive integer"):
        pg.sampling_vocabulary_kwargs(0)

    class OldSampling:
        def __init__(self, logits, *args, sample_enabled=None):
            pass

    monkeypatch.setattr(pg, "PreparedSampling", OldSampling)
    with pytest.raises(RuntimeError, match="does not support valid_vocabulary"):
        pg.sampling_vocabulary_kwargs(QUOKKA_VALID_VOCABULARY)


def test_quokka_cli_and_single_gb10_planning():
    pytest.importorskip("google.protobuf")
    from ignition import planning
    from ignition.cli import parse_args
    from hyperflare_recipes.recipes import recipes
    from hyperflare_recipes.recipes.qwen38_dense import recipe as quokka_recipe

    quokka_weight_accounting = quokka_recipe.quokka_weight_accounting
    _quokka_default_text = quokka_recipe._quokka_default_text
    _quokka_default_vision = quokka_recipe._quokka_default_vision

    all_recipes = recipes()
    args_bf16 = parse_args(["export", "matilda-quokka-1", "--gpus", "0"], recipes=all_recipes)
    assert args_bf16.model == "matilda-quokka-1"
    assert args_bf16.kv_cache_dtype is None
    args_mxfp8 = parse_args(
        ["export", "matilda-quokka-1", "--gpus", "0", "--online-mxfp8"],
        recipes=all_recipes,
    )
    assert args_mxfp8.online_mxfp8 is True
    args_kv = parse_args(
        ["export", "matilda-quokka-1", "--gpus", "0", "--kv-cache-dtype", "fp8_e4m3"],
        recipes=all_recipes,
    )
    assert args_kv.kv_cache_dtype == "fp8_e4m3"

    # Wave 4 enables DFlash2 flags while keeping unsupported draft head quantization and KV dtypes rejected.
    args_no_mtp = parse_args(["export", "matilda-quokka-1", "--no-mtp"], recipes=all_recipes)
    assert args_no_mtp.no_mtp is True
    args_draft = parse_args(["export", "matilda-quokka-1", "--draft-snapshot", "/tmp/draft"], recipes=all_recipes)
    assert args_draft.draft_snapshot == "/tmp/draft"
    args_mixed = parse_args(
        ["export", "matilda-quokka-1", "--mixed-prefill", "--no-mtp"], recipes=all_recipes,
    )
    assert args_mixed.mixed_prefill is True and args_mixed.no_mtp is True
    with pytest.raises((SystemExit, UsageError)):
        parse_args(["export", "matilda-quokka-1", "--draft-head-quantization", "mxfp8"], recipes=all_recipes)
    with pytest.raises((SystemExit, UsageError)):
        parse_args(["export", "matilda-quokka-1", "--kv-cache-dtype", "int4"], recipes=all_recipes)

    gb10 = (planning.Gpu(0, "NVIDIA GB10", "GPU-0", 128 * GIB, 115 * GIB, (12, 1), integrated=True),)
    checkpoint = QUOKKA_RECIPE.checkpoints[0]
    expected_weights = quokka_weight_accounting(
        checkpoint.device_bytes, 1, text=_quokka_default_text(),
        vision_config=_quokka_default_vision(), is_exl3=True, head_quantization="mxfp8",
    )["total_bytes"]
    plain_params = replace(QUOKKA_RECIPE.parameters, speculation=None)
    plan = planning.fit(QUOKKA_RECIPE, checkpoint, gb10, parameters=plain_params)
    assert plan.fits
    assert plan.weights_bytes == expected_weights
    assert plan.concurrency == 16
    assert plan.page_tokens == 128
    assert plan.pages >= 2048
    assert plan.context == 262_144
    assert (plan.image_concurrency, plan.max_images) == (4, 4)

    # Wave 4 DFlash2 adds exact draft weight bytes via quokka_dflash2_weight_bytes and fits on TP1/TP2/TP4 GB10.
    assert quokka_recipe.quokka_dflash2_weight_bytes(1) == 3_953_666_560
    assert quokka_recipe.quokka_dflash2_weight_bytes(2) == 2_171_087_360
    assert quokka_recipe.quokka_dflash2_weight_bytes(4) == 1_279_797_760
    assert quokka_recipe.quokka_dflash2_weight_bytes(1, online_mxfp8=True) < quokka_recipe.quokka_dflash2_weight_bytes(1)
    tp1_dflash = planning.fit(QUOKKA_RECIPE, checkpoint, gb10)
    assert tp1_dflash.fits is True
    assert tp1_dflash.weights_bytes == expected_weights + quokka_recipe.quokka_dflash2_weight_bytes(1)
    assert tp1_dflash.costs.state_row_bytes == quokka_state_row_bytes(1, rotary_offset=True, mtp=True)
    for world in (2, 4):
        cluster = tuple(
            planning.Gpu(i, "NVIDIA GB10", f"GPU-{i}", 128 * GIB, 115 * GIB, (12, 1), integrated=True)
            for i in range(world)
        )
        tp_plan = planning.fit(QUOKKA_RECIPE, checkpoint, cluster)
        assert tp_plan.fits
        expected_tp_weights = quokka_weight_accounting(
            checkpoint.device_bytes, world, text=_quokka_default_text(),
            vision_config=_quokka_default_vision(), is_exl3=True, head_quantization="mxfp8",
        )["total_bytes"]
        assert tp_plan.weights_bytes == expected_tp_weights + quokka_recipe.quokka_dflash2_weight_bytes(world)
        assert tp_plan.costs.state_row_bytes == quokka_state_row_bytes(world, rotary_offset=True, mtp=True)

    # FP8 E4M3 adds 7/16 to every KV page and continuation partial page.
    fp8_plan = planning.fit(
        QUOKKA_RECIPE, checkpoint, gb10,
        parameters=replace(plain_params, kv_cache_dtype="fp8_e4m3"),
    )
    assert fp8_plan.fits
    assert fp8_plan.costs.page_bytes == 24 * 2 * 128 * 4 * 256
    assert fp8_plan.costs.page_bytes - plan.costs.page_bytes == fp8_plan.costs.page_bytes * 7 // 16
    assert fp8_plan.pages < plan.pages

    # Language-model-only drops image slots, vision graph storage, and vision tower weights.
    lm_only = planning.fit(
        QUOKKA_RECIPE, checkpoint, gb10,
        parameters=replace(
            plain_params,
            vision=replace(plain_params.vision, language_model_only=True),
        ),
    )
    assert lm_only.fits
    assert lm_only.image_concurrency == 0 and lm_only.max_images == 0
    assert lm_only.graph_bytes < plan.graph_bytes
    assert plan.weights_bytes - lm_only.weights_bytes == quokka_recipe.quokka_vision_tower_bytes(_quokka_default_vision())
    assert lm_only.costs.state_row_bytes == QUOKKA_STATE_ROW_BYTES

    # --mixed-prefill fails closed with speculation enabled and passes with speculation disabled.
    with pytest.raises(UsageError, match="--mixed-prefill"):
        planning.fit(
            QUOKKA_RECIPE,
            checkpoint,
            gb10,
            parameters=replace(QUOKKA_RECIPE.parameters, mixed_prefill=MixedPrefillParameters(enabled=True)),
        )
    mixed_plain = planning.fit(
        QUOKKA_RECIPE,
        checkpoint,
        gb10,
        parameters=replace(plain_params, mixed_prefill=MixedPrefillParameters(enabled=True)),
    )
    assert mixed_plain.fits

    # --draft-snapshot without speculation fails closed.
    with pytest.raises(UsageError, match="--draft-snapshot"):
        planning.fit(
            QUOKKA_RECIPE,
            checkpoint,
            gb10,
            parameters=replace(plain_params, draft_snapshot="/tmp/draft"),
        )


def test_quokka_prepare_rejects_multi_gpu(tmp_path):
    plan = SimpleNamespace(world_size=3, parameters=QUOKKA_RECIPE.parameters)
    with pytest.raises(ValueError, match="tensor parallel world sizes 1, 2, or 4"):
        QUOKKA_RECIPE.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)

    # Speculation enabled without --draft-snapshot or pointing at a non-directory fails closed in prepare().
    missing_draft = SimpleNamespace(
        world_size=1,
        speculation=QUOKKA_RECIPE.speculation,
        parameters=replace(QUOKKA_RECIPE.parameters, draft_snapshot=None),
    )
    with pytest.raises(UsageError, match="--draft-snapshot"):
        QUOKKA_RECIPE.prepare(tmp_path, missing_draft, compile_forwards=False, kernel_cache=None, progress=None)

    bad_draft = SimpleNamespace(
        world_size=1,
        speculation=QUOKKA_RECIPE.speculation,
        parameters=replace(QUOKKA_RECIPE.parameters, draft_snapshot=str(tmp_path / "does-not-exist")),
    )
    with pytest.raises(UsageError, match="must be a directory containing config.json and model.safetensors"):
        QUOKKA_RECIPE.prepare(tmp_path, bad_draft, compile_forwards=False, kernel_cache=None, progress=None)

    empty_draft_dir = tmp_path / "empty-draft"
    empty_draft_dir.mkdir()
    empty_draft = SimpleNamespace(
        world_size=1,
        speculation=QUOKKA_RECIPE.speculation,
        parameters=replace(QUOKKA_RECIPE.parameters, draft_snapshot=str(empty_draft_dir)),
    )
    with pytest.raises(UsageError, match="must be a directory containing config.json and model.safetensors"):
        QUOKKA_RECIPE.prepare(tmp_path, empty_draft, compile_forwards=False, kernel_cache=None, progress=None)


def test_quokka_config_validation_and_stock_isolation(tmp_path):
    pytest.importorskip("torch")
    from hyperflare_recipes.recipes.qwen38_dense.config import (
        DEFAULT_SECTIONS,
        ModelConfig,
        QUOKKA_IMAGE_TOKEN_ID,
        QUOKKA_TEXT_PREFIX,
        rotary_sections,
    )

    path = tmp_path / "config.json"
    raw = _quokka_raw_config()
    path.write_text(json.dumps(raw))
    loaded = ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE, vision=True)
    assert loaded.architecture == QUOKKA_ARCHITECTURE
    assert loaded.text_prefix == QUOKKA_TEXT_PREFIX == "model"
    assert loaded.relay_after_layer == 43
    assert loaded.layers.count("linear_attention") == 72
    assert loaded.layers.count("full_attention") == 24
    assert loaded.quantization == {}
    assert loaded.vision is not None and loaded.vision["model_type"] == "quokka_image_tower"
    assert loaded.vision["out_hidden_size"] == 5120
    assert loaded.text["image_token_id"] == QUOKKA_IMAGE_TOKEN_ID == 248056
    assert loaded.valid_vocabulary == QUOKKA_VALID_VOCABULARY == 248_077
    sections = rotary_sections(loaded.text["rope_parameters"])
    assert sections == DEFAULT_SECTIONS == (11, 11, 10)
    assert loaded.pack_gdn_inputs is False

    # Stock Qwen3.8 dense loader rejects Quokka configs.
    with pytest.raises(ValueError, match="Qwen3_5ForConditionalGeneration"):
        ModelConfig.load(tmp_path)

    # Stock Qwen3.8 dense config still loads via the default path and is rejected by Quokka.
    stock_dir = tmp_path / "stock"
    stock_dir.mkdir()
    (stock_dir / "config.json").write_text(json.dumps(_stock_qwen38_dense_raw_config()))
    stock = ModelConfig.load(stock_dir)
    assert stock.text_prefix == "model.language_model"
    assert stock.relay_after_layer is None
    assert stock.valid_vocabulary == stock.vocabulary == 248_320
    with pytest.raises(ValueError, match="QuokkaForConditionalGeneration"):
        ModelConfig.load(stock_dir, architecture=QUOKKA_ARCHITECTURE)

    # A Vision-ON architecture requires its vision tower; legacy QuokkaForCausalLM remains text-only.
    text_only_raw = _quokka_raw_config(vision=False)
    path.write_text(json.dumps(text_only_raw))
    with pytest.raises(ValueError, match="vision_config"):
        ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE, vision=True)
    plain = ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE, vision=False)
    assert plain.vision is None
    legacy = dict(text_only_raw, architectures=[QUOKKA_LEGACY_ARCHITECTURE])
    path.write_text(json.dumps(legacy))
    legacy_config = ModelConfig.load(tmp_path, architecture=QUOKKA_LEGACY_ARCHITECTURE, vision=False)
    assert legacy_config.architecture == QUOKKA_LEGACY_ARCHITECTURE
    assert legacy_config.relay_after_layer == 43
    assert legacy_config.vision is None
    with pytest.raises(ValueError, match="legacy QuokkaForCausalLM"):
        ModelConfig.load(tmp_path, architecture=QUOKKA_LEGACY_ARCHITECTURE, vision=True)

    invalid_cases = [
        ({"architectures": ["Qwen3_5ForCausalLM"]}, "QuokkaForConditionalGeneration"),
        ({"model_type": "qwen3_5_text"}, "model_type"),
        ({"text_config": {}}, "root of config.json"),
        ({"vision_config": {"model_type": "qwen3_5_vision"}}, "hidden_size"),
        ({"vision_config": {"model_type": "unsupported"}}, "quokka_image_tower"),
        ({"image_token_id": 1}, "image_token_id"),
        ({"video_token_id": 1}, "video_token_id"),
        ({"vision_start_token_id": 1}, "vision_start_token_id"),
        ({"vision_end_token_id": 1}, "vision_end_token_id"),
        ({"relay_after_layer": None}, "relay_after_layer"),
        ({"relay_after_layer": True}, "relay_after_layer"),
        ({"relay_after_layer": -1}, "relay_after_layer"),
        ({"relay_after_layer": 96}, "relay_after_layer"),
        ({"mtp_num_hidden_layers": 1}, "MTP"),
        ({"mamba_ssm_dtype": "bfloat16"}, "mamba_ssm_dtype"),
        ({"dtype": "float16"}, "dtype"),
        ({"attn_output_gate": False}, "attn_output_gate"),
        ({"output_gate_type": "gelu"}, "output_gate_type"),
        ({"eos_token_id": -1}, "eos_token_id"),
        ({"eos_token_id": 248320}, "eos_token_id"),
        ({"eos_token_id": True}, "eos_token_id"),
        ({"quantization_config": {"quant_method": "unsupported"}}, "modelopt"),
        ({"rms_norm_eps": float("inf")}, "positive"),
        ({"rope_parameters": {**raw["rope_parameters"], "mrope_section": [10, 11, 11]}}, r"\[11,11,10\]"),
        ({"rope_parameters": {**raw["rope_parameters"], "mrope_interleaved": False}}, "interleaved"),
    ]
    for overrides, pattern in invalid_cases:
        bad = {**raw, **overrides}
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=pattern):
            ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE, vision=True)

    missing_relay = dict(raw)
    missing_relay.pop("relay_after_layer")
    path.write_text(json.dumps(missing_relay))
    with pytest.raises(ValueError, match="relay_after_layer"):
        ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE)


def test_quokka_continuation_layout_and_page_bytes_match_declaration(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    from google.protobuf.json_format import ParseDict
    from ignition.preparation.contract import CodecEncoding
    from ignition.preparation.runtime_core_pb2 import ModelContract
    from hyperflare_recipes.recipes.qwen38_dense import contract
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
    from hyperflare_recipes.recipes.qwen38_dense.pool import continuation_layout, page_bytes, page_specs

    (tmp_path / "config.json").write_text(json.dumps(_quokka_raw_config()))
    config = ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE)
    layout = continuation_layout(config, mtp=False, rotary_offset=False)
    assert layout.row_bytes == QUOKKA_STATE_ROW_BYTES
    assert page_bytes(config, mtp=False) == QUOKKA_PAGE_BYTES
    assert layout.rotary_region is None
    assert layout.region("layer0.convolution").dtype == torch.bfloat16
    assert layout.region("layer0.convolution").shape == (10240, 3)
    assert layout.region("layer0.recurrent").dtype == torch.float32
    assert layout.region("layer0.recurrent").shape == (48, 128, 128)
    image_layout = continuation_layout(config, mtp=False, rotary_offset=True)
    assert image_layout.row_bytes == QUOKKA_IMAGE_STATE_ROW_BYTES == QUOKKA_STATE_ROW_BYTES + 256

    data_bytes = 128 * 4 * (256 // 2)
    scale_bytes = 128 * 4 * (256 // 16)
    planes = dict(page_specs(config, kv_cache_dtype="nvfp4_4o6kv"))
    assert planes == {
        f"layer{i}.{field}": (length,)
        for i in range(3, 96, 4)
        for field, length in (("key", data_bytes), ("key_scales", scale_bytes),
                              ("value", data_bytes), ("value_scales", scale_bytes))
    }
    assert sum(shape[0] for shape in planes.values()) == 24 * 2 * (data_bytes + scale_bytes)
    assert page_bytes(config, kv_cache_dtype="nvfp4_4o6kv") == QUOKKA_PAGE_BYTES

    pages = {
        name: torch.empty((2, *shape), device="meta", dtype=torch.uint8)
        for name, shape in planes.items()
    }
    pool = SimpleNamespace(layout=layout, pages=pages, backing=torch.zeros(3, dtype=torch.uint8),
                           kv_cache_dtype="nvfp4_4o6kv")
    prepared = contract.prepare({}, {}, pool, vocabulary=config.vocabulary)
    fields = ParseDict(prepared, ModelContract()).cache.codec_layout.fields
    expected = {(f"cache.{name}", 0, shape[0]) for name, shape in planes.items()}
    for name, shape in planes.items():
        region = layout.region(name)
        assert region.shape == shape
        assert region.dtype == torch.uint8
        expected.add(("state_pool", region.offset, shape[0]))
    actual = [(f.buffer, f.offset, f.length) for f in fields
              if f.encoding == CodecEncoding.BYTES and f.length in (data_bytes, scale_bytes)]
    assert len(actual) == 192 and set(actual) == expected
    # The continuation row also declares its int64 consumed_tokens cursor as BYTES.
    assert any(f.encoding == CodecEncoding.BYTES and f.length == 8 for f in fields)
    for name, dtype, shape in (
        ("cache.layer3.key", torch.uint8, (data_bytes,)),
        ("layer3.value_scales", torch.uint8, (scale_bytes,)),
        ("layer3.key_scales", torch.uint8, (scale_bytes,)),
    ):
        assert contract.checkpoint_encoding(
            name, dtype, shape, kv_cache_dtype="nvfp4_4o6kv",
        ) == CodecEncoding.BYTES

    # FP8 E4M3 keeps the two-plane FP8 page encoding for the same head geometry.
    fp8_planes = dict(page_specs(config, kv_cache_dtype="fp8_e4m3"))
    fp8_plane_bytes = 128 * 4 * 256
    assert fp8_planes == {
        f"layer{i}.{field}": (fp8_plane_bytes,)
        for i in range(3, 96, 4) for field in ("key", "value")
    }
    assert page_bytes(config, kv_cache_dtype="fp8_e4m3") == QUOKKA_PAGE_BYTES * 16 // 9
    fp8_layout = continuation_layout(config, mtp=False, kv_cache_dtype="fp8_e4m3")
    fp8_pages = {name: torch.empty((2, *shape), device="meta", dtype=torch.uint8)
                 for name, shape in fp8_planes.items()}
    fp8_pool = SimpleNamespace(layout=fp8_layout, pages=fp8_pages,
                               backing=torch.zeros(3, dtype=torch.uint8), kv_cache_dtype="fp8_e4m3")
    fp8_prepared = contract.prepare({}, {}, fp8_pool, vocabulary=config.vocabulary)
    fp8_fields = ParseDict(fp8_prepared, ModelContract()).cache.codec_layout.fields
    encoding = CodecEncoding.FP8_PAGE_512
    assert fp8_plane_bytes == 4 * encoding.block_bytes
    assert sum(1 for f in fp8_fields if f.encoding == encoding) == 96
    assert contract.checkpoint_encoding("cache.layer3.key", torch.uint8, (128 * 512,)) == encoding
    assert contract.checkpoint_encoding("cache.layer3.key", torch.uint8, (128 * 256,)) == encoding


def test_quokka_nvfp4_kv_pool_geometry_and_selene_offload_planes(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
    try:
        from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool
    except (ImportError, AttributeError) as error:
        pytest.skip(f"pool optional dependencies unavailable: {error}")
    from hyperflare_recipes.recipes.qwen38_dense.recipe import (
        quokka_kv_bytes_per_token, quokka_page_bytes, quokka_state_row_bytes,
    )

    (tmp_path / "config.json").write_text(json.dumps(_quokka_raw_config()))
    for world in (1, 2, 4):
        config = ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE).for_rank(0, world)
        pool = ContinuationPool.for_model(
            config, slots=2, pages=3, device="cpu", kv_cache_dtype="nvfp4_4o6kv",
            world_size=world,
        )
        assert pool.kv_cache_dtype == "nvfp4_4o6kv"
        assert pool.world_size == world
        # 24 full-attention layers * 4 planes (key, key_scales, value, value_scales).
        assert len(pool.pages) == 24 * 4
        assert sum(tensor[0].numel() for tensor in pool.pages.values()) == quokka_page_bytes(world)
        assert pool.layout.row_bytes == quokka_state_row_bytes(world)
        assert all(tensor.dtype == torch.uint8 for tensor in pool.pages.values())
        assert all(pool.layout.region(name).dtype == torch.uint8 for name in pool.pages)
        layer = 3
        key, key_scales, value, value_scales = pool.attention(layer, config)
        kv_heads = 4 // world
        assert key.shape == (3, 128, kv_heads, 128) and key.dtype == torch.uint8
        assert value.shape == key.shape and value.dtype == torch.uint8
        assert key_scales.shape == (3, 128, kv_heads, 16)
        assert value_scales.shape == key_scales.shape
        assert key_scales.dtype == value_scales.dtype == torch.float8_e4m3fn
        assert key_scales.untyped_storage().data_ptr() == pool.pages[f"layer{layer}.key_scales"].untyped_storage().data_ptr()
        assert value_scales.untyped_storage().data_ptr() == pool.pages[f"layer{layer}.value_scales"].untyped_storage().data_ptr()
        assert key.data_ptr() == pool.pages[f"layer{layer}.key"].data_ptr()
        assert key_scales.data_ptr() == pool.pages[f"layer{layer}.key_scales"].data_ptr()
        assert quokka_kv_bytes_per_token(world) == 27_648 // world
        assert quokka_kv_bytes_per_token(world, kv_cache_dtype="fp8_e4m3") == 49_152 // world


def test_quokka_tp_weight_accounting_and_mxfp8_head_sizes():
    from hyperflare_recipes.parameters import mxfp8_packed_bytes
    from hyperflare_recipes.recipes.qwen38_dense import recipe as quokka_recipe

    text = quokka_recipe._quokka_default_text()
    vision = quokka_recipe._quokka_default_vision()
    assert quokka_recipe.quokka_vision_tower_bytes(vision) == 921_460_192
    expected_heads = {1: 1_350_860_800, 2: 675_430_400, 4: 337_715_200}
    for world, expected_head in expected_heads.items():
        accounting = quokka_recipe.quokka_weight_accounting(
            QUOKKA_STORED_BYTES, world, text=text, vision_config=vision,
            is_exl3=True, head_quantization="mxfp8",
        )
        assert accounting["lm_head_local_bytes"] == expected_head
        assert expected_head == mxfp8_packed_bytes(248_320 // world, 5_120)
        assert accounting["replicated_bytes"] == 3_647_859_168
        assert accounting["vision_tower_bytes"] == 921_460_192
        # Replicated embedding, relay, norms, GDN small tensors, and ViT weights are unchanged.
        assert accounting["embedding_bytes"] == 248_320 * 5_120 * 2
        assert accounting["relay_bytes"] == 5_120 * 5_120 * 4 + 5_120 * 4
    assert expected_heads[1] == 1_350_860_800 and expected_heads[2] == expected_heads[1] // 2
    assert expected_heads[4] * 4 == expected_heads[1]


def test_quokka_relay_affine_numerical_precision_and_guards():
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    from hyperflare_recipes.recipes.qwen38_dense.decoder import RelayAffine

    hidden = 16
    # Use high-mantissa FP32 weights and cancelling rows so BF16/TF32 rounding would diverge.
    generator = torch.Generator().manual_seed(2026)
    base = torch.randn((hidden, hidden), dtype=torch.float32, generator=generator)
    weight = (base + torch.linspace(1e-4, 9e-4, hidden * hidden, dtype=torch.float32).view(hidden, hidden)).contiguous()
    bias = torch.linspace(-0.75, 1.25, hidden, dtype=torch.float32)
    relay = RelayAffine(weight, bias, hidden=hidden)

    x_bf16 = torch.randn((4, hidden), dtype=torch.bfloat16, generator=generator)
    out_bf16 = relay(x_bf16)
    assert out_bf16.dtype == torch.bfloat16
    ref_bf16 = (x_bf16.double() @ weight.double().t() + bias.double()).float().to(torch.bfloat16)
    assert torch.equal(out_bf16, ref_bf16)

    # FP32 input preserves FP32 output and stays close to exact FP64 (exposing TF32/BF16 truncation).
    x_f32 = torch.zeros((2, hidden), dtype=torch.float32)
    x_f32[0, 0] = 1024.0
    x_f32[0, 1] = -1024.0
    x_f32[1, 0] = 512.0
    x_f32[1, 1] = 256.0
    w_cancel = torch.zeros((hidden, hidden), dtype=torch.float32)
    w_cancel[:, 0] = 1.0 + 2.0 ** -20
    w_cancel[:, 1] = 1.0
    b_cancel = torch.full((hidden,), 0.125, dtype=torch.float32)
    out_f32 = RelayAffine(w_cancel, b_cancel, hidden=hidden)(x_f32)
    assert out_f32.dtype == torch.float32
    expected_row0 = torch.full((hidden,), 1024.0 * (2.0 ** -20) + 0.125, dtype=torch.float32)
    assert torch.allclose(out_f32[0], expected_row0, atol=1e-6, rtol=0.0)

    # Inactive/poisoned rows never influence active rows.
    poisoned = x_bf16.clone()
    poisoned[3] = float("nan")
    poisoned_out = relay(poisoned)
    assert torch.equal(poisoned_out[:3], out_bf16[:3])

    # Malformed Relay parameters are rejected.
    with pytest.raises(ValueError, match="relay.weight"):
        RelayAffine(weight.to(torch.bfloat16), bias, hidden=hidden)
    with pytest.raises(ValueError, match="relay.weight"):
        RelayAffine(weight[:, :-1].contiguous(), bias, hidden=hidden)
    with pytest.raises(ValueError, match="relay.weight"):
        RelayAffine(weight.t(), bias, hidden=hidden)
    with pytest.raises(ValueError, match="relay.bias"):
        RelayAffine(weight, bias.to(torch.bfloat16), hidden=hidden)
    with pytest.raises(ValueError, match="relay.bias"):
        RelayAffine(weight, bias[:-1], hidden=hidden)
    with pytest.raises(ValueError, match="relay input"):
        relay(torch.zeros((2, hidden - 1), dtype=torch.bfloat16))


@pytest.mark.parametrize(("num_layers", "relay_after_layer"), [(3, 1), (96, 43)])
def test_quokka_decoder_applies_relay_to_complete_residual_and_restarts_stream(num_layers, relay_after_layer):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    from hyperflare_recipes.recipes.qwen38_dense import decoder

    hidden = 8
    tokens = 3

    def rms_norm(x: torch.Tensor, scale: float) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + 1e-6) * scale).to(torch.bfloat16)

    def make_norm(scale: float, *, with_residual: bool):
        def _run(source: torch.Tensor, residual: torch.Tensor | None = None):
            if with_residual:
                assert residual is not None
                source.add_(residual)
            else:
                assert residual is None
            return rms_norm(source, scale)
        return _run

    def make_linear(mat: torch.Tensor):
        return lambda x, **kwargs: (x.float() @ mat.float().t()).to(torch.bfloat16)

    gen = torch.Generator().manual_seed(77)
    x0 = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen)
    attn_mats = [torch.randn((hidden, hidden), dtype=torch.bfloat16, generator=gen) * 0.25 for _ in range(num_layers)]
    mlp_mats = [torch.randn((hidden, hidden), dtype=torch.bfloat16, generator=gen) * 0.25 for _ in range(num_layers)]
    in_scales = [(1.1, 0.9, 1.3)[i % 3] for i in range(num_layers)]
    post_scales = [(0.8, 1.2, 0.95)[i % 3] for i in range(num_layers)]
    relay_w = torch.randn((hidden, hidden), dtype=torch.float32, generator=gen) * 0.5
    relay_b = torch.randn((hidden,), dtype=torch.float32, generator=gen) * 0.3

    raw_layers = []
    for i in range(num_layers):
        raw_layers.append(SimpleNamespace(
            block_type="linear_attention",
            input_layernorm=make_norm(in_scales[i], with_residual=i not in (0, relay_after_layer + 1)),
            post_attention_layernorm=make_norm(post_scales[i], with_residual=True),
            linear_attn=make_linear(attn_mats[i]),
            mlp=make_linear(mlp_mats[i]),
        ))
    wrapped = [decoder.ResidualNormalizedLayer(layer) for layer in raw_layers]
    # The relay consumes the complete residual before the next block normalizes it.
    for i, (left, right) in enumerate(zip(wrapped, wrapped[1:])):
        if i != relay_after_layer:
            left.next_input_layernorm = right.layer.input_layernorm

    instance = object.__new__(decoder.PreparedDecoder)
    instance.sample = True
    instance.vision_state = None
    instance.record_layers = ()
    instance.context_capture = None
    instance.scoring = None
    instance.layers = wrapped
    instance.relay_after_layer = relay_after_layer
    instance.relay = decoder.RelayAffine(relay_w, relay_b, hidden=hidden)
    events = []
    for i, layer in enumerate(wrapped):
        layer.register_forward_hook(lambda module, args, output, index=i: events.append(index))
    instance.relay.register_forward_hook(lambda module, args, output: events.append("relay"))
    instance.inverse_frequency = torch.ones((4,), dtype=torch.float32)
    instance.rope_axes = None
    instance.position_axes = None
    instance.verification_columns = 1
    instance.embedding = lambda *, token_ids, num_rows: x0.clone()
    instance.weights = SimpleNamespace(
        config=SimpleNamespace(draft=None),
        tree=SimpleNamespace(norm=lambda h: rms_norm(h, 1.0)),
    )
    instance.head = lambda h: h

    meta = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int64),
        token_page_table=torch.zeros((tokens, 2), dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int32),
        token_ids=torch.arange(tokens, dtype=torch.int32),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        state_rows=torch.tensor([0], dtype=torch.int64),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        max_query_tokens=tokens,
    )
    actual, _, _, _ = instance(meta)
    expected_order = list(range(num_layers))
    expected_order.insert(relay_after_layer + 1, "relay")
    assert events == expected_order

    # The reference materializes the full residual after every block.
    h = x0.clone()
    for i in range(num_layers):
        a = (rms_norm(h, in_scales[i]).float() @ attn_mats[i].float().t()).to(torch.bfloat16)
        h = a + h
        m = (rms_norm(h, post_scales[i]).float() @ mlp_mats[i].float().t()).to(torch.bfloat16)
        h = m + h
        if i == relay_after_layer:
            h = (h.double() @ relay_w.double().t() + relay_b.double()).float().to(torch.bfloat16)
    expected = rms_norm(h, 1.0)
    assert torch.equal(actual, expected)


def test_quokka_prepared_decoder_decode_capture_guard_rejections():
    pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    from hyperflare_recipes.recipes.qwen38_dense.decoder import PreparedDecoder

    def build(mode="decode", **options):
        return PreparedDecoder(
            None, None, None, None, mode=mode, vocabulary_runtime=None,
            coordinator=None, session=None, name="bad", workspace=None, sample=False,
            **options,
        )

    with pytest.raises(ValueError, match="non-sampling decoders require"):
        build(return_all_final_hidden=False)
    with pytest.raises(ValueError, match="non-sampling decoders require"):
        build(return_all_final_hidden=True, scoring=object())
    with pytest.raises(ValueError, match="non-sampling decoders require"):
        build(mode="extend", return_all_final_hidden=True)
    with pytest.raises(ValueError, match="non-sampling decoders require"):
        build(mode="prefill", scoring=object())
    with pytest.raises(TypeError, match="return_all_final_hidden"):
        build(return_all_final_hidden="yes")


@pytest.mark.parametrize(
    ("layers", "relay_after_layer", "capture_layers", "mode"),
    [
        (4, 1, (0, 1, 2), "prefill"),
        (96, 43, (5, 19, 33, 79, 93), "prefill"),
        (96, 43, (5, 19, 33, 79, 93), "decode"),
    ],
)
def test_quokka_prepared_decoder_opt_in_capture_and_full_final_hidden(
    monkeypatch, layers, relay_after_layer, capture_layers, mode,
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    from hyperflare_recipes.components.parallel import TensorParallelShard
    try:
        from hyperflare_recipes.recipes.qwen38_dense import decoder
    except (ImportError, AttributeError) as error:
        pytest.skip(f"decoder optional dependencies unavailable: {error}")

    hidden, tokens, vocab = 8, 3, 16
    generator = torch.Generator().manual_seed(123)
    x0 = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=generator)
    attn_mats = [torch.randn((hidden, hidden), dtype=torch.bfloat16, generator=generator) * 0.25
                 for _ in range(layers)]
    mlp_mats = [torch.randn((hidden, hidden), dtype=torch.bfloat16, generator=generator) * 0.25
                for _ in range(layers)]
    in_weights = [torch.full((hidden,), 1.0 + index / 100.0) for index in range(layers)]
    post_weights = [torch.full((hidden,), 0.8 + index / 200.0) for index in range(layers)]
    final_weight = torch.full((hidden,), 1.25)
    relay_w = torch.randn((hidden, hidden), dtype=torch.float32, generator=generator) * 0.5
    relay_b = torch.randn((hidden,), dtype=torch.float32, generator=generator) * 0.3

    def rms_norm(x, weight):
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(variance + 1e-6) * weight.float()).to(torch.bfloat16)

    def linear(x, matrix):
        return (x.float() @ matrix.float().t()).to(torch.bfloat16)

    def relay_ref(x):
        source = x.float()
        out = torch.empty_like(source)
        torch.addmm(relay_b, source, relay_w.t(), out=out)
        return out.to(torch.bfloat16)

    final_calls = []
    def final_norm(x):
        final_calls.append(x.clone())
        return rms_norm(x, final_weight)

    class FakeProjection:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, source):
            return source

    class FakeRMSNormOp:
        def __init__(self, source, weight, output, *, eps, zero_centered, session, name, residual=None):
            self.weight = weight

        def functional(self):
            return self

        def __call__(self, source, residual=None):
            total = source if residual is None else source + residual
            return rms_norm(total, self.weight)

    class FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids, num_rows):
            return x0.clone()

    class FakeGDN:
        def __init__(self, module, projections, source, *args, **kwargs):
            self.matrix = module.matrix

        def functional(self, **kwargs):
            return self

        def __call__(self, hidden_states, records=None, *, metadata, partitions=None, **kwargs):
            return linear(hidden_states, self.matrix)

    class FakeMLP:
        def __init__(self, matrix):
            self._modules = {}
            self.matrix = matrix

        def __call__(self, source):
            return linear(source, self.matrix)

    class FakeDeltaMetadata:
        @staticmethod
        def allocate(*args, **kwargs):
            return None

        def __init__(self, *args, **kwargs):
            self.args = args

    monkeypatch.setattr(decoder, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(decoder, "PreparedGDN", FakeGDN)
    monkeypatch.setattr(decoder, "DeltaMetadata", FakeDeltaMetadata)
    monkeypatch.setattr(decoder, "PreparedRMSNorm", FakeRMSNormOp)
    monkeypatch.setattr(decoder, "prepare_projection", lambda *a, **k: FakeProjection())

    raw_layers = []
    projections = {}
    for index in range(layers):
        prefix = f"layers.{index}."
        for field in ("in_proj_qkv", "in_proj_z", "in_proj_ba", "out_proj"):
            projections[prefix + "linear_attn." + field] = torch.zeros(1)
        for field in ("gate_proj", "up_proj", "down_proj"):
            projections[prefix + "mlp." + field] = torch.zeros(1)
        raw_layers.append(SimpleNamespace(
            _modules={},
            block_type="linear_attention",
            input_layernorm=SimpleNamespace(
                weight=torch.nn.Parameter(in_weights[index].clone(), requires_grad=False), eps=1e-5,
            ),
            post_attention_layernorm=SimpleNamespace(
                weight=torch.nn.Parameter(post_weights[index].clone(), requires_grad=False), eps=1e-5,
            ),
            linear_attn=SimpleNamespace(matrix=attn_mats[index]),
            mlp=FakeMLP(mlp_mats[index]),
        ))

    text = {
        "hidden_size": hidden, "head_dim": 4, "num_attention_heads": 1,
        "num_key_value_heads": 1, "intermediate_size": 2, "vocabulary": vocab,
        "layer_types": ["linear_attention"] * layers,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
    }
    config = SimpleNamespace(
        text=text, hidden=hidden, hidden_size=hidden, vocabulary=vocab,
        local_vocabulary=vocab, local_vocabulary_size=vocab,
        layers=("linear_attention",) * layers, draft=None,
        relay_after_layer=relay_after_layer,
    )
    tree = SimpleNamespace(
        embed_tokens=SimpleNamespace(weight=torch.zeros((vocab, hidden), dtype=torch.bfloat16)),
        norm=final_norm,
        layers=raw_layers,
    )
    relay_weights = SimpleNamespace(
        weight=relay_w.clone(), bias=relay_b.clone(),
    )
    weights = SimpleNamespace(
        config=config, tree=tree, projections=projections, head=None, draft=None,
        relay=relay_weights, shard=TensorParallelShard(0, 1),
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        starts=torch.zeros((1,), dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        positions=torch.arange(tokens, dtype=torch.int64),
        token_page_table=torch.zeros((tokens, 2), dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        state_rows=torch.tensor([0], dtype=torch.int64),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        max_query_tokens=tokens,
    )
    scratch = SimpleNamespace(
        activations=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16),
        local_logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16),
        gdn=SimpleNamespace(output=torch.zeros((tokens, hidden), dtype=torch.bfloat16)),
        quantized=torch.zeros(0, dtype=torch.uint8),
    )
    pool = SimpleNamespace(recurrent=lambda index: None)

    def build(**options):
        return decoder.PreparedDecoder(
            weights, scratch, metadata, pool, mode=mode, vocabulary_runtime=None,
            coordinator=None, session=None, name="test", workspace=None, sample=False,
            runtime=None, row_buckets=(tokens,), **options,
        )

    for invalid in ((-1,), (layers,), (0, 0), (2, 1)):
        with pytest.raises(ValueError):
            build(capture_layers=invalid, return_all_final_hidden=True)
    for invalid in ([0], (0, "1")):
        with pytest.raises(TypeError):
            build(capture_layers=invalid, return_all_final_hidden=True)
    with pytest.raises(TypeError):
        build(return_all_final_hidden=1)

    if mode == "prefill":
        default = build()
        assert default.capture_layers == ()
        assert default.return_all_final_hidden is False
        assert default.context_capture is None
        assert default.auxiliary is None
        assert default(metadata) == (None, None, None, None)
        assert not hasattr(default, "last_captured_taps")
        assert not hasattr(default, "last_final_hidden")
        assert final_calls == []

    prepared = build(capture_layers=capture_layers, return_all_final_hidden=True)
    assert prepared.mode == mode
    assert prepared.sample is False
    assert prepared.capture_layers == capture_layers
    assert prepared.return_all_final_hidden is True
    assert prepared.context_capture is not None
    assert prepared.auxiliary is None
    assert prepared.head is None

    class FailHead:
        def __call__(self, *args, **kwargs):
            raise AssertionError("lm_head must not run for sample=False replay")

    prepared.head = FailHead()
    final_hidden, logits, taps, records = prepared(metadata)
    assert logits is None and records is None
    assert prepared.head is not None
    assert final_hidden.shape == (tokens, hidden)
    assert final_hidden.dtype == torch.bfloat16
    assert taps.shape == (tokens, len(capture_layers) * hidden)
    assert taps.dtype == torch.bfloat16
    assert prepared.last_captured_taps is taps
    assert prepared.last_final_hidden is final_hidden

    hidden_ref = x0.clone()
    normalized_ref = rms_norm(hidden_ref, in_weights[0])
    post_block = {}
    relay_input = None
    for index in range(layers):
        attended = linear(normalized_ref, attn_mats[index])
        post_norm = rms_norm(attended + hidden_ref, post_weights[index])
        projected = linear(post_norm, mlp_mats[index])
        at_relay = index == relay_after_layer
        if index == layers - 1 or at_relay:
            hidden_ref = attended + projected
            normalized_ref = None
        else:
            hidden_ref = projected
            normalized_ref = rms_norm(projected + attended, in_weights[index + 1])
        post_block[index] = hidden_ref.clone()
        if at_relay:
            relay_input = hidden_ref.clone()
            hidden_ref = relay_ref(hidden_ref)
            if index + 1 < layers:
                normalized_ref = rms_norm(hidden_ref, in_weights[index + 1])
    expected_final = rms_norm(hidden_ref, final_weight)
    assert len(final_calls) == 1
    assert torch.equal(final_calls[0], hidden_ref)
    assert torch.equal(final_hidden, expected_final)
    for column, index in enumerate(capture_layers):
        actual = taps[:, column * hidden:(column + 1) * hidden]
        assert torch.equal(actual, post_block[index])
    if relay_after_layer in capture_layers:
        relay_column = capture_layers.index(relay_after_layer)
        tap = taps[:, relay_column * hidden:(relay_column + 1) * hidden]
        assert torch.equal(tap, relay_input)
        assert not torch.equal(tap, relay_ref(relay_input))


QUOKKA_CHAT_TEMPLATE_SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"


def test_quokka_pinned_chat_template_patch_and_mismatch_rejection():
    from ignition.preparation.frontend import annotated_template_asset

    patch_path = ROOT / "hyperflare_recipes/recipes/qwen38/assets/chat_template.patch.json"
    patch = json.loads(patch_path.read_text())
    assert patch["source_sha256"] == QUOKKA_CHAT_TEMPLATE_SHA256

    for payload in (
        b"{{- messages[0].content -}}",
        b"{%- for message in messages -%}{%- generation -%}{{- message.content -}}{%- endgeneration -%}{%- endfor -%}",
        b"\xff\xfe",
    ):
        digest = hashlib.sha256(payload).hexdigest()
        with pytest.raises(ValueError, match="checkpoint chat template does not match") as error:
            annotated_template_asset(payload, patch_path)
        assert digest in str(error.value)
        assert QUOKKA_CHAT_TEMPLATE_SHA256 in str(error.value)

    cached = (
        Path.home() / ".cache/huggingface/hub"
        / ("models--" + QUOKKA_MODEL_ID.replace("/", "--"))
        / "snapshots" / QUOKKA_REVISION / "chat_template.jinja"
    )
    if cached.is_file():
        source = cached.read_bytes()
        asset = annotated_template_asset(source, patch_path)
        assert asset["sha256"] == patch["result_sha256"]
        assert asset["text"].encode("utf-8").replace(b"{%- mark -%}", b"") == source


def test_quokka_session_identity_and_preparation_config(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    try:
        from hyperflare_recipes.recipes.qwen38_dense import bootstrap
    except (ImportError, AttributeError) as error:
        pytest.skip(f"bootstrap optional dependencies unavailable: {error}")

    assert not hasattr(bootstrap, "_quokka_template_asset")
    assert not hasattr(bootstrap, "_strip_generation_tags")

    base = dict(
        config={"hidden_size": 5120}, headers=["h1"], draft=None, draft_headers=[],
        draft_block_size=None, study_widths=(), online_mxfp8=False, draft_head_quantization=None,
    )
    stock_id = bootstrap.session_identity(**base)
    quokka_bf16 = bootstrap.session_identity(**base, architecture=QUOKKA_ARCHITECTURE, relay_after_layer=43)
    quokka_mxfp8 = bootstrap.session_identity(
        **{**base, "online_mxfp8": True}, architecture=QUOKKA_ARCHITECTURE, relay_after_layer=43
    )
    quokka_other_relay = bootstrap.session_identity(**base, architecture=QUOKKA_ARCHITECTURE, relay_after_layer=42)
    quokka_legacy = bootstrap.session_identity(
        **base, architecture=QUOKKA_LEGACY_ARCHITECTURE, relay_after_layer=43,
    )
    quokka_fp8 = bootstrap.session_identity(
        **base, architecture=QUOKKA_ARCHITECTURE, relay_after_layer=43, kv_cache_dtype="fp8_e4m3",
    )
    assert len({stock_id, quokka_bf16, quokka_mxfp8, quokka_other_relay,
                quokka_legacy, quokka_fp8}) == 6

    plain_params = replace(QUOKKA_RECIPE.parameters, speculation=None)
    # Speculation enabled without draft_snapshot fails closed in PreparationConfig.
    with pytest.raises(ValueError, match="draft_snapshot"):
        bootstrap.PreparationConfig(parameters=QUOKKA_RECIPE.parameters)
    # Speculation disabled with draft_snapshot fails closed in PreparationConfig.
    with pytest.raises(ValueError, match="draft_snapshot"):
        bootstrap.PreparationConfig(parameters=plain_params, draft_snapshot=tmp_path)

    spec_cfg = bootstrap.PreparationConfig(parameters=QUOKKA_RECIPE.parameters, draft_snapshot=tmp_path)
    assert spec_cfg.is_quokka and spec_cfg.mtp and spec_cfg.draft_snapshot == tmp_path

    cfg = bootstrap.PreparationConfig(parameters=plain_params)
    assert cfg.is_quokka and cfg.architecture == QUOKKA_ARCHITECTURE
    assert not cfg.mtp and cfg.image_concurrency == 4
    assert QUOKKA_RECIPE.parameters.vision.language_model_only is False
    assert cfg.draft_head_quantization is None
    assert cfg.kv_cache_dtype == "nvfp4_4o6kv"
    assert cfg.world_size == 1
    # Captured graph row buckets cover decode, prefill, scored and packed/mixed capacities.
    buckets = set(cfg.row_buckets)
    assert {1, 2, 256, 512, 1024, 2048, 3072, 4096} <= buckets
    with pytest.raises(ValueError, match="requires positive image slots"):
        bootstrap.PreparationConfig(
            parameters=replace(
                plain_params,
                vision=replace(plain_params.vision, language_model_only=True),
            ),
        )

    legacy_cfg = bootstrap.PreparationConfig(
        parameters=plain_params,
        checkpoint_architecture=QUOKKA_LEGACY_ARCHITECTURE,
        devices=(0,),
    )
    assert legacy_cfg.architecture == QUOKKA_LEGACY_ARCHITECTURE
    legacy_text = bootstrap.PreparationConfig(
        parameters=replace(
            plain_params,
            vision=replace(plain_params.vision, language_model_only=True),
        ),
        checkpoint_architecture=QUOKKA_LEGACY_ARCHITECTURE,
    )
    assert legacy_text.image_concurrency == 0
    with pytest.raises(ValueError, match="distinct placements"):
        bootstrap.PreparationConfig(parameters=plain_params, devices=(0, 0))
    with pytest.raises(ValueError, match="one local GPU"):
        bootstrap.PreparationConfig(
            parameters=QWEN38_DENSE_RECIPE.parameters,
            devices=(0, 1),
        )


def test_quokka_weight_mapping_hybrid_precision_online_mxfp8_and_guards(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from hyperflare_recipes.components.model import canonical_tree
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.qwen38_dense import bootstrap, weights

    raw = _quokka_raw_config(
        layers=4, relay_after_layer=1, hidden_size=128, intermediate_size=256,
        vocab_size=128, num_attention_heads=1, num_key_value_heads=1,
    )
    (tmp_path / "config.json").write_text(json.dumps(raw))
    text_cfg = transformers.Qwen3_5TextConfig.from_dict({**raw, "model_type": "qwen3_5_text"})
    tree = canonical_tree(transformers.Qwen3_5TextModel, text_cfg)
    sources = {}
    for index, (name, parameter) in enumerate(tree.named_parameters()):
        # Exercise hybrid precision: A_log stays FP32 while dense projections stay BF16.
        dtype = torch.float32 if name.endswith(".A_log") else torch.bfloat16
        sources["model." + name] = torch.full(parameter.shape, (index + 1) / 64.0, dtype=dtype)
    sources["lm_head.weight"] = torch.ones((128, 128), dtype=torch.bfloat16)
    sources["model.relay.weight"] = torch.eye(128, dtype=torch.float32) * 1.25
    sources["model.relay.bias"] = torch.linspace(-1.0, 1.0, 128, dtype=torch.float32)

    def make_manifest(tensor_map):
        return SimpleNamespace(
            snapshot=tmp_path,
            metadata_path=tmp_path,
            tensors={
                name: SimpleNamespace(
                    shape=tensor.shape,
                    dtype="F32" if tensor.dtype == torch.float32 else "BF16",
                )
                for name, tensor in tensor_map.items()
            },
        )

    def enter(loader):
        loader._sources = active_sources
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)

    active_sources = dict(sources)
    loaded = weights.ModelWeights.load(make_manifest(active_sources), "cpu", architecture=QUOKKA_ARCHITECTURE)
    assert loaded.config.relay_after_layer == 1
    assert loaded.relay is not None
    assert loaded.relay.weight.dtype == torch.float32
    assert loaded.relay.bias.dtype == torch.float32
    assert torch.equal(loaded.relay.weight, sources["model.relay.weight"])
    assert torch.equal(loaded.relay.bias, sources["model.relay.bias"])
    assert loaded.tree.layers[0].linear_attn.A_log.dtype == torch.float32
    assert loaded.head.dtype == torch.bfloat16

    roots, components = bootstrap._declared_weight_roots(loaded)
    assert "relay" in roots and components["relay"] == "relay"
    views = {name: tensor for name, _, tensor, _, _ in declared_views(declare_weights(roots, components=components, layers=()))}
    assert views["relay.weight"].dtype == torch.float32
    assert views["relay.bias"].dtype == torch.float32
    grouped = views["layer-000[1]['layers.0.mlp.gate_up']"]
    for field, part in zip(("gate_proj", "up_proj"), grouped.chunk(2), strict=True):
        view = views[f"layer-000[0].mlp.{field}.weight"]
        assert view.data_ptr() == part.data_ptr()
        assert torch.equal(view, sources[f"model.layers.0.mlp.{field}.weight"])

    # online_mxfp8 converts eligible BF16 dense layer matrices and preserves FP32 relay and BF16 head/embed.
    converted_shapes = []

    def fake_quantize(tensor):
        converted_shapes.append(tuple(tensor.shape))
        return SimpleNamespace(out_features=tensor.shape[0], in_features=tensor.shape[1], source=tensor)

    monkeypatch.setattr(weights, "quantize_bf16_linear_as_mxfp8", fake_quantize)
    loaded_mxfp8 = weights.ModelWeights.load(
        make_manifest(active_sources), "cpu", online_mxfp8=True, architecture=QUOKKA_ARCHITECTURE
    )
    assert loaded_mxfp8.relay.weight.dtype == torch.float32
    assert loaded_mxfp8.relay.bias.dtype == torch.float32
    assert loaded_mxfp8.head.dtype == torch.bfloat16
    assert loaded_mxfp8.tree.embed_tokens.weight.dtype == torch.bfloat16
    assert loaded_mxfp8.tree.layers[0].linear_attn.A_log.dtype == torch.float32
    assert "layers.3.self_attn.qgkv_proj" in loaded_mxfp8.projections
    assert "layers.0.linear_attn.in_proj_ba" in loaded_mxfp8.projections
    assert converted_shapes.count((512, 128)) == 4
    assert (256, 128) not in converted_shapes

    # The combined row count alone cannot detect a misplaced gate/up boundary.
    for field, rows in (("gate_proj", 255), ("up_proj", 257)):
        active_sources[f"model.layers.0.mlp.{field}.weight"] = torch.zeros((rows, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"mlp\.gate_proj: checkpoint projection shape differs"):
        weights.ModelWeights.load(make_manifest(active_sources), "cpu", architecture=QUOKKA_ARCHITECTURE)

    # Malformed Relay and unexpected/forbidden tensor guards.
    for mutator, pattern in (
        (lambda d: d.pop("model.relay.weight"), r"missing required tensor model\.relay\.weight"),
        (lambda d: d.pop("model.relay.bias"), r"missing required tensor model\.relay\.bias"),
        (lambda d: d.__setitem__("model.relay.weight", d["model.relay.weight"].to(torch.bfloat16)), "FP32"),
        (lambda d: d.__setitem__("model.relay.bias", d["model.relay.bias"].to(torch.bfloat16)), "FP32"),
        (lambda d: d.__setitem__("model.relay.weight", torch.zeros((64, 128), dtype=torch.float32)), "relay shape"),
        (lambda d: d.__setitem__("model.relay.bias", torch.zeros((64,), dtype=torch.float32)), "relay shape"),
        (lambda d: d["model.relay.weight"].__setitem__((0, 0), float("nan")), "finite FP32"),
        (lambda d: d["model.relay.bias"].__setitem__(0, float("inf")), "finite FP32"),
        (lambda d: d.__setitem__("model.visual.patch_embed.weight", torch.zeros((1,), dtype=torch.bfloat16)), "vision and MTP"),
        (lambda d: d.__setitem__("mtp.layers.0.weight", torch.zeros((1,), dtype=torch.bfloat16)), "vision and MTP"),
        (lambda d: d.__setitem__("model.unexpected.weight", torch.zeros((1,), dtype=torch.bfloat16)), "unexpected tensors"),
    ):
        active_sources = {k: v.clone() for k, v in sources.items()}
        mutator(active_sources)
        with pytest.raises(ValueError, match=pattern):
            weights.ModelWeights.load(make_manifest(active_sources), "cpu", architecture=QUOKKA_ARCHITECTURE)

    active_sources = dict(sources)
    for kwargs in (dict(mtp=True), dict(vision=True), dict(draft_head_quantization="mxfp8")):
        with pytest.raises(ValueError):
            weights.ModelWeights.load(make_manifest(active_sources), "cpu", architecture=QUOKKA_ARCHITECTURE, **kwargs)


@pytest.fixture
def projection_loader():
    pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    from hyperflare_recipes.components.weights import DirectWeightLoader

    return DirectWeightLoader(SimpleNamespace(), "meta")


def test_quokka_bf16_mlp_grouping_preserves_qwen_calibration_rules(projection_loader):
    import torch
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, QUOKKA_TEXT_PREFIX, TEXT_PREFIX
    from hyperflare_recipes.recipes.qwen38_dense.weights import _mlp_projection_groups

    loader = projection_loader
    loader.quantization = {}
    config = ModelConfig(_quokka_raw_config(), {}, architecture=QUOKKA_ARCHITECTURE, text_prefix=QUOKKA_TEXT_PREFIX)
    expected = {
        f"layers.{i}.mlp.gate_up": (f"model.layers.{i}.mlp.gate_proj", f"model.layers.{i}.mlp.up_proj")
        for i in range(96)
    }
    loader._sources = {
        name + ".weight": torch.empty((17_408, 5_120), dtype=torch.bfloat16, device="meta")
        for parts in expected.values() for name in parts
    }
    assert _mlp_projection_groups(config, loader) == expected
    for field in ("gate_proj", "up_proj"):
        name = f"model.layers.0.mlp.{field}.weight"
        original = loader._sources[name]
        loader._sources[name] = original.float()
        assert "layers.0.mlp.gate_up" not in _mlp_projection_groups(config, loader)
        loader._sources[name] = original

    stock = ModelConfig(_stock_qwen38_dense_raw_config()["text_config"], {})
    loader._sources = {name.replace("model.", TEXT_PREFIX + "."): tensor for name, tensor in loader._sources.items()}
    assert _mlp_projection_groups(stock, loader) == {}
    parts = tuple(f"{TEXT_PREFIX}.layers.0.mlp.{field}" for field in ("gate_proj", "up_proj"))
    for part in parts:
        loader.quantization[part] = dict(quant_algo="NVFP4", group_size=16)
        loader._sources[part + ".weight"] = torch.empty((17_408, 2_560), dtype=torch.uint8, device="meta")
        loader._sources[part + ".weight_scale_2"] = torch.tensor(1.)
        loader._sources[part + ".input_scale"] = torch.tensor(.5)
    assert _mlp_projection_groups(stock, loader) == {"layers.0.mlp.gate_up": parts}
    loader._sources[parts[1] + ".input_scale"] = torch.tensor(.25)
    assert _mlp_projection_groups(stock, loader) == {}


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA GPU")
def test_quokka_gate_up_preserves_bf16_rows_and_independent_mxfp8_scales(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    safetensors = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")

    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.components.model import canonical_tree
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.qwen38_dense import weights
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, QUOKKA_TEXT_PREFIX

    device = torch.device("cuda", torch.cuda.current_device())
    raw = _quokka_raw_config(layers=1, relay_after_layer=0)
    config = ModelConfig(raw, {}, architecture=QUOKKA_ARCHITECTURE, text_prefix=QUOKKA_TEXT_PREFIX)
    text = transformers.Qwen3_5TextConfig.from_dict({**raw, "model_type": "qwen3_5_text"})
    rows = (1 + torch.arange(17_408) % 251).bfloat16().view(-1, 1)
    blocks = torch.tensor([.25, 1., 4., 16.], dtype=torch.bfloat16).repeat(40).repeat_interleave(32)
    sources = {
        "model.layers.0.mlp.gate_proj.weight": rows * blocks,
        "model.layers.0.mlp.up_proj.weight": -rows * blocks.flip(0),
    }
    safetensors.save_file(sources, str(tmp_path / "model.safetensors"))
    manifest = inspect_indexed_checkpoint(tmp_path)
    name = "layers.0.mlp.gate_up"
    with torch.no_grad(), weights._ExplicitQuantizationLoader(manifest, device, quantization={}) as loader:
        parts = weights._mlp_projection_groups(config, loader)[name]
        for online in (False, True):
            tree = canonical_tree(transformers.Qwen3_5TextModel, text)
            combined = weights._load_projection_group(loader, tree, config, name, parts, online_mxfp8=online)
            if not online:
                assert combined.device == device
                assert combined.dtype == torch.bfloat16 and combined.shape == (34_816, 5_120)
                for actual, source in zip(combined.chunk(2), sources.values(), strict=True):
                    assert torch.equal(actual.cpu(), source)
                continue
            assert (combined.out_features, combined.in_features) == (34_816, 5_120)
            packed = combined.weight
            assert packed.values.dtype == torch.float8_e4m3fn
            assert packed.scale_rows.shape == (1, 34_816, 5_120 // 32)
            # Each projection occupies whole 128-row tiles on axis 2 of the MMA scales.
            assert packed.scale_mma.shape == (32, 4, 34_816 // 128, 4, 5_120 // 128, 1)
            for index, source in enumerate(sources.values()):
                reference = quantize_bf16_linear_as_mxfp8(source.to(device)).weight
                for field, axis in (("values", 0), ("scale_rows", 1), ("scale_mma", 2)):
                    actual = getattr(packed, field).chunk(2, dim=axis)[index]
                    expected = getattr(reference, field)
                    assert actual.device == expected.device == device
                    assert actual.dtype == expected.dtype
                    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_quokka_gdn_projection_group_plan_scopes_bf16_qkvz_to_quokka(projection_loader):
    import torch
    from hyperflare_recipes.recipes.qwen38_dense.config import (
        ModelConfig,
        QUOKKA_TEXT_PREFIX,
        QWEN38_DENSE_ARCHITECTURE,
        TEXT_PREFIX,
    )
    from hyperflare_recipes.recipes.qwen38_dense import weights

    shapes = {"qkv": (10_240, 5_120), "z": (6_144, 5_120), "b": (48, 5_120), "a": (48, 5_120)}
    cases = (
        (QUOKKA_ARCHITECTURE, QUOKKA_TEXT_PREFIX, (None, None, None, None), torch.bfloat16, ("ba", "qkvz")),
        (QUOKKA_ARCHITECTURE, QUOKKA_TEXT_PREFIX, (None, None, None, None), torch.float32, ("ba",)),
        (QUOKKA_ARCHITECTURE, QUOKKA_TEXT_PREFIX, ("MXFP8", "MXFP8", None, None), torch.bfloat16, ("ba", "qkvz")),
        (QUOKKA_ARCHITECTURE, QUOKKA_TEXT_PREFIX, ("MXFP8", None, None, None), torch.bfloat16, ("ba",)),
        (QUOKKA_ARCHITECTURE, QUOKKA_TEXT_PREFIX, ("FP8", "FP8", None, None), torch.bfloat16, ("ba",)),
        (QUOKKA_ARCHITECTURE, QUOKKA_TEXT_PREFIX, ("MXFP8", "MXFP8", "MXFP8", "MXFP8"), torch.bfloat16, ("qkvzba",)),
        (QWEN38_DENSE_ARCHITECTURE, TEXT_PREFIX, (None, None, None, None), torch.bfloat16, ("ba",)),
    )
    for architecture, text_prefix, formats, plain_dtype, expected in cases:
        prefix = f"{text_prefix}.layers.0.linear_attn.in_proj_"
        quantization = {
            prefix + field: dict(quant_algo=fmt, **({"group_size": 32} if fmt == "MXFP8" else {}))
            for field, fmt in zip(("qkv", "z", "b", "a"), formats, strict=True)
            if fmt is not None
        }
        config = ModelConfig(
            dict(layer_types=["linear_attention", "full_attention"]),
            quantization,
            architecture=architecture,
            text_prefix=text_prefix,
        )
        loader = projection_loader
        loader.quantization = quantization
        loader._sources = {
            prefix + field + ".weight": torch.empty(shape, device="meta", dtype=plain_dtype)
            for field, shape in shapes.items()
        }
        groups = weights._gdn_projection_groups(config, loader)
        assert tuple(groups) == tuple("layers.0.linear_attn.in_proj_" + field for field in expected)
        if "qkvz" in expected:
            qkvz_parts = groups["layers.0.linear_attn.in_proj_qkvz"]
            assert qkvz_parts == (prefix + "qkv", prefix + "z")
            assert sum(loader._sources[part + ".weight"].shape[0] for part in qkvz_parts) == 16_384
            assert {loader._sources[part + ".weight"].shape[1] for part in qkvz_parts} == {5_120}
        if "ba" in expected:
            assert groups["layers.0.linear_attn.in_proj_ba"] == (prefix + "b", prefix + "a")
        assert "layers.1.linear_attn.in_proj_qkvz" not in groups


def test_quokka_grouped_mlp_and_gdn_order_shapes_and_keys_both_paths(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    from hyperflare_recipes.components.model import canonical_tree
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.qwen38_dense import weights

    hidden = 128
    raw = _quokka_raw_config(
        layers=4, relay_after_layer=1, hidden_size=hidden, intermediate_size=256,
        vocab_size=128, num_attention_heads=1, num_key_value_heads=1,
    )
    (tmp_path / "config.json").write_text(json.dumps(raw))
    text_cfg = transformers.Qwen3_5TextConfig.from_dict({**raw, "model_type": "qwen3_5_text"})
    tree = canonical_tree(transformers.Qwen3_5TextModel, text_cfg)
    sources = {}
    for index, (name, parameter) in enumerate(tree.named_parameters()):
        dtype = torch.float32 if name.endswith(".A_log") else torch.bfloat16
        sources["model." + name] = torch.full(parameter.shape, (index + 1) / 64.0, dtype=dtype)
    # Assign disjoint signed row ramps so concatenation order is checked across both matrices.
    gdn_prefix = "layers.0.linear_attn.in_proj_"
    qkv_name = f"model.{gdn_prefix}qkv.weight"
    z_name = f"model.{gdn_prefix}z.weight"
    b_name = f"model.{gdn_prefix}b.weight"
    a_name = f"model.{gdn_prefix}a.weight"
    sources[qkv_name] = (
        torch.arange(10_240, dtype=torch.bfloat16).unsqueeze(1).expand(10_240, hidden).contiguous()
    )
    sources[z_name] = (
        (-1.0 - torch.arange(6_144, dtype=torch.bfloat16)).unsqueeze(1).expand(6_144, hidden).contiguous()
    )
    sources[b_name] = (
        (1.0 + torch.arange(48, dtype=torch.bfloat16)).unsqueeze(1).expand(48, hidden).contiguous()
    )
    sources[a_name] = (
        (-100.0 - torch.arange(48, dtype=torch.bfloat16)).unsqueeze(1).expand(48, hidden).contiguous()
    )
    gate_rows = torch.arange(1, 257).view(-1, 1) / 256
    block_scales = torch.tensor([1., 2., 4., 8.]).repeat_interleave(32)
    sources["model.layers.0.mlp.gate_proj.weight"] = (gate_rows * block_scales).bfloat16()
    sources["model.layers.0.mlp.up_proj.weight"] = (-gate_rows * block_scales.flip(0)).bfloat16()
    sources["lm_head.weight"] = torch.ones((128, hidden), dtype=torch.bfloat16)
    sources["model.relay.weight"] = torch.eye(hidden, dtype=torch.float32)
    sources["model.relay.bias"] = torch.zeros((hidden,), dtype=torch.float32)

    manifest = SimpleNamespace(
        snapshot=tmp_path,
        metadata_path=tmp_path,
        tensors={
            name: SimpleNamespace(
                shape=tensor.shape,
                dtype="F32" if tensor.dtype == torch.float32 else "BF16",
            )
            for name, tensor in sources.items()
        },
    )
    copies = []
    group_calls = []
    original_load_group = DirectWeightLoader.load_linear_group

    def enter(loader):
        loader._sources = sources
        loader._session = SimpleNamespace(flush=lambda: None)

        def copy(dst, src, **kwargs):
            copies.append(
                next(
                    name
                    for name, tensor in sources.items()
                    if tensor.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()
                )
            )
            dst.copy_(src)

        loader._copy = copy
        return loader

    def record_load_group(loader, prefixes, *args, **kwargs):
        group_calls.append((tuple(prefixes), bool(kwargs.get("temporary", False))))
        return original_load_group(loader, prefixes, *args, **kwargs)

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)
    monkeypatch.setattr(DirectWeightLoader, "load_linear_group", record_load_group)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)

    expected_qkvz = torch.cat((sources[qkv_name], sources[z_name]), dim=0)
    expected_ba = torch.cat((sources[b_name], sources[a_name]), dim=0)
    qkvz_group = (f"model.{gdn_prefix}qkv", f"model.{gdn_prefix}z")
    ba_group = (f"model.{gdn_prefix}b", f"model.{gdn_prefix}a")

    def check_mlp(loaded, *, online):
        for index, layer in enumerate(loaded.tree.layers):
            prefix = f"layers.{index}.mlp."
            parts = ("model." + prefix + "gate_proj", "model." + prefix + "up_proj")
            assert group_calls.count((parts, online)) == 1
            assert {key.removeprefix(prefix) for key in loaded.projections if key.startswith(prefix)} == {
                "gate_up", "down_proj",
            }
            weight = loaded.projections[prefix + "gate_up"]
            if online:
                assert (weight.out_features, weight.in_features) == (512, hidden)
                weight = weight.source
            assert weight.shape == (512, hidden) and weight.is_contiguous() and weight.dtype == torch.bfloat16
            for name, part in zip(parts, weight.chunk(2), strict=True):
                assert copies.count(name + ".weight") == 1
                assert torch.equal(part, sources[name + ".weight"])
                parameter = layer.mlp.get_submodule(name.removeprefix("model." + prefix)).weight
                if online:
                    assert parameter.is_meta
                else:
                    assert parameter.dtype == torch.bfloat16 and parameter.data_ptr() == part.data_ptr()

    # BF16 path keeps persistent contiguous tensors and shares canonical views without extra copies.
    loaded_bf16 = weights.ModelWeights.load(manifest, "cpu", architecture=QUOKKA_ARCHITECTURE)
    check_mlp(loaded_bf16, online=False)
    assert loaded_bf16.config.pack_gdn_inputs is False
    assert (qkvz_group, False) in group_calls
    assert (ba_group, False) in group_calls
    for layer_index in (0, 1, 2):
        lp = f"layers.{layer_index}.linear_attn.in_proj_"
        assert lp + "qkvz" in loaded_bf16.projections
        assert lp + "ba" in loaded_bf16.projections
        for removed in ("qkv", "z", "b", "a", "qkvzba"):
            assert lp + removed not in loaded_bf16.projections
    qkvz_bf16 = loaded_bf16.projections[gdn_prefix + "qkvz"]
    ba_bf16 = loaded_bf16.projections[gdn_prefix + "ba"]
    assert isinstance(qkvz_bf16, torch.Tensor)
    assert qkvz_bf16.dtype == torch.bfloat16 and qkvz_bf16.is_contiguous()
    assert tuple(qkvz_bf16.shape) == (16_384, hidden)
    assert torch.equal(qkvz_bf16, expected_qkvz)
    assert isinstance(ba_bf16, torch.Tensor)
    assert ba_bf16.dtype == torch.bfloat16 and ba_bf16.is_contiguous()
    assert tuple(ba_bf16.shape) == (96, hidden)
    assert torch.equal(ba_bf16, expected_ba)
    for field, source_name in (("qkv", qkv_name), ("z", z_name)):
        param = getattr(loaded_bf16.tree.layers[0].linear_attn, f"in_proj_{field}").weight
        assert torch.equal(param, sources[source_name])
        assert param.untyped_storage().data_ptr() == qkvz_bf16.untyped_storage().data_ptr()
    assert all(copies.count(name) == 1 for name in (qkv_name, z_name, b_name, a_name))

    # Online MXFP8 path loads (qkv, z) once into a temporary contiguous matrix and quantizes it as one unit.
    copies.clear()
    group_calls.clear()
    converted_shapes = []

    def fake_quantize(tensor):
        converted_shapes.append(tuple(tensor.shape))
        return SimpleNamespace(
            out_features=tensor.shape[0],
            in_features=tensor.shape[1],
            source=tensor,
        )

    monkeypatch.setattr(weights, "quantize_bf16_linear_as_mxfp8", fake_quantize)
    loaded_mxfp8 = weights.ModelWeights.load(
        manifest, "cpu", online_mxfp8=True, architecture=QUOKKA_ARCHITECTURE
    )
    check_mlp(loaded_mxfp8, online=True)
    assert loaded_mxfp8.config.pack_gdn_inputs is False
    assert (qkvz_group, True) in group_calls
    assert (ba_group, True) in group_calls
    for layer_index in (0, 1, 2):
        lp = f"layers.{layer_index}.linear_attn.in_proj_"
        assert lp + "qkvz" in loaded_mxfp8.projections
        assert lp + "ba" in loaded_mxfp8.projections
        for removed in ("qkv", "z", "b", "a", "qkvzba"):
            assert lp + removed not in loaded_mxfp8.projections
    qkvz_mxfp8 = loaded_mxfp8.projections[gdn_prefix + "qkvz"]
    ba_mxfp8 = loaded_mxfp8.projections[gdn_prefix + "ba"]
    assert (qkvz_mxfp8.out_features, qkvz_mxfp8.in_features) == (16_384, hidden)
    assert qkvz_mxfp8.source.dtype == torch.bfloat16 and qkvz_mxfp8.source.is_contiguous()
    assert torch.equal(qkvz_mxfp8.source, expected_qkvz)
    assert (ba_mxfp8.out_features, ba_mxfp8.in_features) == (96, hidden)
    assert ba_mxfp8.source.dtype == torch.bfloat16 and ba_mxfp8.source.is_contiguous()
    assert torch.equal(ba_mxfp8.source, expected_ba)
    assert converted_shapes.count((16_384, hidden)) == 3
    assert converted_shapes.count((10_240, hidden)) == 0
    assert converted_shapes.count((6_144, hidden)) == 0
    assert converted_shapes.count((96, hidden)) == 3
    assert loaded_mxfp8.tree.layers[0].linear_attn.in_proj_qkv.weight.is_meta
    assert loaded_mxfp8.tree.layers[0].linear_attn.in_proj_z.weight.is_meta
    assert all(copies.count(name) == 1 for name in (qkv_name, z_name, b_name, a_name))


def test_quokka_vision_on_config_parses_image_tower_relay_and_mrope():
    pytest.importorskip("torch")
    from ignition.preparation.frontend import image_settings
    from hyperflare_recipes.components.image_specs import (
        QWEN38_DENSE_IMAGE_SPEC,
        QUOKKA_IMAGE_SPEC,
    )
    from hyperflare_recipes.recipes.qwen38_dense.config import (
        DEFAULT_SECTIONS,
        ModelConfig,
        QUOKKA_IMAGE_TOKEN_ID,
        rotary_sections,
    )
    from hyperflare_recipes.recipes.qwen38_dense.weights import _quokka_expected_vision_tensors

    fixture = Path(__import__("os").environ.get("QUOKKA_TEST_META_DIR", "/nonexistent/quokka-meta"))
    if not (fixture / "config.json").is_file():
        pytest.skip("requires the pinned Matilda Quokka checkpoint metadata")
    config = ModelConfig.load(fixture, architecture=QUOKKA_ARCHITECTURE, vision=True)
    assert config.architecture == QUOKKA_ARCHITECTURE
    assert config.vision["model_type"] == "quokka_image_tower"
    assert config.vision["out_hidden_size"] == 5120
    assert config.relay_after_layer == 43
    assert config.text["image_token_id"] == QUOKKA_IMAGE_TOKEN_ID == 248056
    assert config.text["video_token_id"] == 248057
    assert config.text["vision_start_token_id"] == 248053
    assert config.text["vision_end_token_id"] == 248054
    assert rotary_sections(config.text["rope_parameters"]) == DEFAULT_SECTIONS == (11, 11, 10)
    assert config.text["rope_parameters"]["mrope_interleaved"] is True

    index = json.loads((fixture / "model.safetensors.index.json").read_text())
    image_tower_keys = {
        name for name in index["weight_map"] if name.startswith("model.image_tower.")
    }
    assert len(image_tower_keys) == 333
    assert _quokka_expected_vision_tensors(config) == image_tower_keys
    assert "model.image_tower.patch_embed.proj.weight" in image_tower_keys
    assert "model.image_tower.merger.linear_fc2.bias" in image_tower_keys
    assert "model.relay.weight" in index["weight_map"]
    assert "model.relay.bias" in index["weight_map"]

    processor = json.loads((fixture / "preprocessor_config.json").read_text())
    raw_config = json.loads((fixture / "config.json").read_text())
    settings = image_settings(processor, raw_config, QUOKKA_IMAGE_SPEC)
    assert settings["qwen"]["image_token_id"] == 248056
    assert settings["qwen"]["video_token_id"] == 248057
    with pytest.raises(ValueError, match="unsupported"):
        image_settings(processor, raw_config, QWEN38_DENSE_IMAGE_SPEC)
    with pytest.raises(ValueError, match="unsupported image processor"):
        image_settings(processor, raw_config, QWEN38_DENSE_IMAGE_SPEC)
    with pytest.raises(ValueError, match="model configuration"):
        image_settings(processor, {**raw_config, "model_type": "qwen3_5"}, QUOKKA_IMAGE_SPEC)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_quokka_projection_slices_are_128_aligned_and_preserve_qkv_order(tmp_path, world):
    pytest.importorskip("torch")
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
    from hyperflare_recipes.recipes.qwen38_dense.weights import _projection_slices

    (tmp_path / "config.json").write_text(json.dumps(_quokka_raw_config()))
    config = ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE)
    local = config.for_rank(0, world) if world > 1 else config
    q_width = (16 // world) * 128
    v_width = (48 // world) * 128
    heads = 24 // world
    kv_heads = 4 // world
    intermediate = 17408 // world
    for rank in range(world):
        linear = _projection_slices(local, 0, "linear_attention", world, rank)
        qkv = linear["layers.0.linear_attn.in_proj_qkv"]["multi_out_slices"]
        if world == 1:
            assert qkv is None
        else:
            assert qkv == (
                (rank * q_width, q_width),
                (2048 + rank * q_width, q_width),
                (4096 + rank * v_width, v_width),
            )
            for start, length in qkv:
                assert start % 128 == 0 and length % 128 == 0
        aligned = (
            linear["layers.0.linear_attn.in_proj_z"]["out_slice"],
            linear["layers.0.linear_attn.out_proj"]["in_slice"],
            linear["layers.0.mlp.gate_proj"]["out_slice"],
            linear["layers.0.mlp.up_proj"]["out_slice"],
            linear["layers.0.mlp.down_proj"]["in_slice"],
        )
        if world > 1:
            assert linear["layers.0.linear_attn.in_proj_z"]["out_slice"] == (rank * v_width, v_width)
            assert linear["layers.0.linear_attn.out_proj"]["in_slice"] == (rank * v_width, v_width)
            assert linear["layers.0.mlp.gate_proj"]["out_slice"] == (rank * intermediate, intermediate)
            assert linear["layers.0.mlp.down_proj"]["in_slice"] == (rank * intermediate, intermediate)
        for pair in aligned:
            if world == 1:
                assert pair is None
            else:
                assert pair[0] % 128 == 0 and pair[1] % 128 == 0

        attention = _projection_slices(local, 3, "full_attention", world, rank)
        for projection, width in (
            ("q_proj", 2 * heads * 256),
            ("k_proj", kv_heads * 256),
            ("v_proj", kv_heads * 256),
        ):
            spec = attention[f"layers.3.self_attn.{projection}"]["out_slice"]
            if world == 1:
                assert spec is None
            else:
                assert spec == (rank * width, width)
                assert spec[0] % 128 == 0 and spec[1] % 128 == 0
        o_spec = attention["layers.3.self_attn.o_proj"]["in_slice"]
        if world == 1:
            assert o_spec is None
        else:
            assert o_spec == (rank * heads * 256, heads * 256)
            assert o_spec[0] % 128 == 0 and o_spec[1] % 128 == 0


@pytest.mark.parametrize("world", [1, 2, 4])
def test_quokka_sharded_mxfp8_head_loading_uses_64_row_aligned_slices(world, monkeypatch):
    torch = pytest.importorskip("torch")
    from hyperflare_recipes.components import vocabulary
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, QUOKKA_TEXT_PREFIX
    from hyperflare_recipes.recipes.qwen38_dense.weights import _load_quokka_sharded_head

    raw = _quokka_raw_config()
    text = dict(raw)
    # Local config is only used for vocabulary and dimensions here.
    config = ModelConfig(
        text, {}, architecture=QUOKKA_ARCHITECTURE,
        text_prefix=QUOKKA_TEXT_PREFIX, is_exl3=True, world_size=world,
    ).for_rank(0, world) if world > 1 else ModelConfig(
        text, {}, architecture=QUOKKA_ARCHITECTURE,
        text_prefix=QUOKKA_TEXT_PREFIX, is_exl3=True,
    )
    full = torch.arange(248_320 * 5120, dtype=torch.float32).reshape(248_320, 5120).bfloat16()
    calls = []

    class Loader:
        def load_tensor(self, name, *, extent=None, **kwargs):
            assert name == "lm_head.weight"
            calls.append((extent, kwargs))
            return full[extent].contiguous()

    monkeypatch.setattr(vocabulary, "mxfp8_draft_head", lambda shard: ("mxfp8", shard))
    local_rows = 248_320 // world
    for rank in range(world):
        result = _load_quokka_sharded_head(Loader(), config, rank, world)
        assert result[0] == "mxfp8"
        shard = result[1]
        assert shard.shape == (local_rows, 5120) and shard.dtype == torch.bfloat16
        assert torch.equal(shard, full[rank * local_rows:(rank + 1) * local_rows])
    assert len(calls) == world
    assert all(extent == (slice(rank * local_rows, (rank + 1) * local_rows), slice(None))
               for rank, (extent, _) in enumerate(calls))


@pytest.mark.parametrize("world", [1, 2, 4])
def test_quokka_relay_boundary_seam_preserves_layer44_input_layernorm(world, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    from hyperflare_recipes.components.parallel import TensorParallelShard
    try:
        from hyperflare_recipes.recipes.qwen38_dense import decoder
    except (ImportError, AttributeError) as error:
        pytest.skip(f"decoder optional dependencies unavailable: {error}")

    hidden, tokens, vocab, layers = 8, 4, 16, 4
    relay_after_layer = 1
    records = []

    class FakeProjection:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, source):
            return source

    class RecordingRMSNorm:
        def __init__(self, source, weight, output, *, eps, zero_centered, session, name, residual=None):
            records.append(("rms", name, weight, source, residual))
            self.name, self.weight, self.source = name, weight, source
            self.residual_is_none = residual is None

        def functional(self):
            return self

    collective_instances = []

    class RecordingCollectiveRMSNorm:
        def __init__(self, source, residual, weight, output, *, eps, runtime, session, coordinator,
                     name, zero_centered=False, reduction_dtype=None, input_addend=None):
            records.append(("ar_rms_norm", name, weight, source, residual))
            self.name, self.weight = name, weight
            self.functional_called = False
            collective_instances.append(self)

        def functional(self, **kwargs):
            self.functional_called = True
            return self

    class RecordingCollectiveAdd:
        def __init__(self, source, residual, *, runtime, session, coordinator, name,
                     reduction_dtype=None, input_addend=None):
            records.append(("ar_add", name, None, source, residual))
            self.name = name
            self.functional_called = False
            collective_instances.append(self)

        def functional(self, **kwargs):
            self.functional_called = True
            return self

    class FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class FakeGDN:
        def __init__(self, module, projections, source, *args, **kwargs):
            self.projections = projections

        def functional(self, **kwargs):
            return self

    class FakeDeltaMetadata:
        @staticmethod
        def allocate(*args, **kwargs):
            return None

        def __init__(self, *args, **kwargs):
            self.args = args

    monkeypatch.setattr(decoder, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(decoder, "PreparedGDN", FakeGDN)
    monkeypatch.setattr(decoder, "DeltaMetadata", FakeDeltaMetadata)
    monkeypatch.setattr(decoder, "PreparedRMSNorm", RecordingRMSNorm)
    monkeypatch.setattr(decoder, "PreparedAllReduceRMSNorm", RecordingCollectiveRMSNorm)
    monkeypatch.setattr(decoder, "PreparedAllReduceAdd", RecordingCollectiveAdd)
    monkeypatch.setattr(decoder, "prepare_projection", lambda *a, **k: FakeProjection())

    def make_norm(layer, kind):
        weight = torch.full((hidden,), 1.0 + layer / 100 + (0.5 if kind == "post" else 0.0))
        return SimpleNamespace(weight=torch.nn.Parameter(weight, requires_grad=False), eps=1e-5)

    raw_layers = []
    projections = {}
    for index in range(layers):
        name = f"layers.{index}.linear_attn."
        projections[name + "in_proj_qkv"] = torch.zeros(1)
        projections[name + "in_proj_z"] = torch.zeros(1)
        projections[name + "in_proj_ba"] = torch.zeros(1)
        projections[name + "out_proj"] = torch.zeros(1)
        for field in ("gate_proj", "up_proj", "down_proj"):
            projections[f"layers.{index}.mlp.{field}"] = torch.zeros(1)
        raw_layers.append(SimpleNamespace(
            _modules={},
            block_type="linear_attention",
            input_layernorm=make_norm(index, "in"),
            post_attention_layernorm=make_norm(index, "post"),
            linear_attn=SimpleNamespace(),
            mlp=SimpleNamespace(_modules={}),
        ))

    text = {
        "hidden_size": hidden, "head_dim": 4, "num_attention_heads": 1,
        "num_key_value_heads": 1, "intermediate_size": 2, "vocabulary": vocab,
        "layer_types": ["linear_attention"] * layers,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
    }
    config = SimpleNamespace(
        text=text, hidden=hidden, hidden_size=hidden, vocabulary=vocab,
        local_vocabulary=vocab // world, local_vocabulary_size=vocab // world,
        layers=("linear_attention",) * layers, draft=None,
        relay_after_layer=relay_after_layer,
    )
    tree = SimpleNamespace(
        embed_tokens=SimpleNamespace(weight=torch.zeros((vocab, hidden), dtype=torch.bfloat16)),
        norm=torch.nn.Identity(), layers=raw_layers,
    )
    relay_weights = SimpleNamespace(
        weight=torch.eye(hidden, dtype=torch.float32),
        bias=torch.zeros((hidden,), dtype=torch.float32),
    )
    weights = SimpleNamespace(
        config=config, tree=tree, projections=projections, head=None, draft=None,
        relay=relay_weights, shard=TensorParallelShard(0, world),
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        starts=torch.zeros((1,), dtype=torch.int32),
        max_query_tokens=1,
        page_table=torch.zeros((1, 1), dtype=torch.int32),
    )
    scratch = SimpleNamespace(
        activations=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16),
        local_logits=torch.zeros((tokens, vocab // world), dtype=torch.bfloat16),
        gdn=SimpleNamespace(output=torch.zeros((tokens, hidden), dtype=torch.bfloat16)),
        quantized=torch.zeros(0, dtype=torch.uint8),
    )
    pool = SimpleNamespace(recurrent=lambda index: None)
    runtime = None if world == 1 else SimpleNamespace(world_size=world)
    prepared = decoder.PreparedDecoder(
        weights, scratch, metadata, pool, mode="prefill", vocabulary_runtime=runtime,
        coordinator=None, session=None, name="test", workspace=None, sample=False,
        runtime=runtime, row_buckets=(tokens,),
    )

    layer44_norm_weight = raw_layers[relay_after_layer + 1].input_layernorm.weight
    assert prepared.layers[relay_after_layer + 1].layer.input_layernorm is not None
    if world == 1:
        assert prepared.layers[relay_after_layer].next_input_layernorm is None
        layer44 = prepared.layers[relay_after_layer + 1].layer.input_layernorm.operation
        assert layer44.residual_is_none
        assert layer44.source is scratch.activations
        assert layer44.weight is layer44_norm_weight
        assert not any(kind == "ar_rms_norm" for kind, *_ in records)
    else:
        assert prepared.layers[relay_after_layer].next_input_reduction is None
        assert prepared.layers[relay_after_layer].mlp_output_reduction is not None
        assert prepared.layers[relay_after_layer].mlp_output_reduction.name.endswith(
            f"layers.{relay_after_layer}.mlp_reduce_add")
        layer44 = prepared.layers[relay_after_layer + 1].layer.input_layernorm.operation
        assert layer44.residual_is_none
        assert layer44.weight is layer44_norm_weight
        assert layer44.source is scratch.activations
        # No fused post-attention+MLP reduction may span the relay boundary into layer 44.
        assert not any(kind == "ar_rms_norm" and weight is layer44_norm_weight
                       for kind, _, weight, *_ in records)
        assert not any(kind == "ar_rms_norm" and f"layers.{relay_after_layer + 1}.input_layernorm" in name
                       for kind, name, *_ in records)
        assert any(kind == "ar_add" and f"layers.{relay_after_layer}.mlp_reduce_add" in name
                   for kind, name, *_ in records)
        assert collective_instances and all(inst.functional_called for inst in collective_instances)


@pytest.mark.parametrize("world_size", [2, 4])
def test_quokka_tp_bootstrap_collective_sample_rows_uses_slots(tmp_path, monkeypatch, world_size):
    pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    try:
        from hyperflare_recipes.recipes.qwen38_dense import bootstrap
    except (ImportError, AttributeError) as error:
        pytest.skip(f"bootstrap optional dependencies unavailable: {error}")
    from ignition.components.capacity import request_capacity

    config = bootstrap.PreparationConfig(
        parameters=replace(QUOKKA_RECIPE.parameters, speculation=None),
        devices=tuple(range(world_size)),
        checkpoint_architecture=QUOKKA_ARCHITECTURE,
    )
    slots = request_capacity(config.max_active)
    expected_sample_rows = max(slots, config.decode_samples, config.mixed_max_samples, 1)
    calls = {}

    class StopAtGather(Exception):
        pass

    class FakeCoordinator:
        spans_hosts = False

        def __init__(self, group):
            self.group = group

    class FakeWeights:
        config = SimpleNamespace(hidden=128, local_vocabulary=128)

    class FakeLayout:
        row_bytes = 1

        def snapshot_capacity(self, budget):
            return 1

    monkeypatch.setattr(bootstrap.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(bootstrap.torch.cuda, "get_device_capability", lambda device: (12, 0))
    monkeypatch.setattr(bootstrap.torch.cuda, "mem_get_info", lambda device: (1 << 30, 1 << 30))
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint",
                        lambda snapshot: SimpleNamespace(shards=[]))
    monkeypatch.setattr(bootstrap.ModelWeights, "load",
                        classmethod(lambda cls, *args, **kwargs: FakeWeights()))
    monkeypatch.setattr(bootstrap, "release_unused", lambda: None)
    monkeypatch.setattr(bootstrap, "continuation_layout", lambda *args, **kwargs: FakeLayout())
    monkeypatch.setattr(bootstrap, "page_bytes", lambda *args, **kwargs: 1)
    monkeypatch.setattr(bootstrap, "minimum_across_ranks", lambda value, group: value)
    monkeypatch.setattr(bootstrap, "CollectivePreparation", FakeCoordinator)
    monkeypatch.setattr(bootstrap, "create_all_reduce_runtime", lambda *args, **kwargs: object())

    def fake_gather(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        raise StopAtGather

    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", fake_gather)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    with pytest.raises(StopAtGather):
        bootstrap.prepare_rank(snapshot, config, rank=0, group=object())
    assert calls["kwargs"]["max_rows"] == expected_sample_rows
    assert calls["kwargs"]["columns"] == 128 * world_size


def test_quokka_exl3_prepared_gdn_manual_binding_functional(monkeypatch):
    torch = pytest.importorskip("torch")
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
        import hyperflare_recipes.components.gated_delta as gated_delta
        from hyperflare_recipes.components.gated_delta import GDNScratch, GDNState, PreparedGDN
        from hyperflare_recipes.components.recurrent import DeltaMetadata
        from hyperflare_recipes.recipes.qwen38_dense.decoder import _TrellisProjection
    except (ImportError, AttributeError) as error:
        pytest.skip(f"PreparedGDN optional dependencies unavailable: {error}")

    monkeypatch.setattr(gated_delta.sm103, "is_sm103", lambda device: False)
    monkeypatch.setattr(gated_delta, "prepare_sequence_binding", lambda *args, **kwargs: None)

    class ZeroScalar:
        def item(self):
            return 0

    metadata = DeltaMetadata.allocate(1, torch.device("cpu"))
    metadata = SimpleNamespace(**{
        field: getattr(metadata, field) for field in metadata.__dataclass_fields__
    })
    metadata.num_tokens = ZeroScalar()
    metadata.num_seqs = ZeroScalar()

    class ProjectionStub:
        def __init__(self, out_features):
            self.out_features = out_features

        def __call__(self, source, *, output=None):
            if output is not None:
                output.zero_()
                return output
            return torch.zeros(
                (source.shape[0], self.out_features), dtype=source.dtype, device=source.device
            )

    with FakeTensorMode():
        device = torch.device("cuda", 0)
        hidden, tokens, slots = 128, 1, 3
        key_heads, value_heads = 2, 4
        conv_dim = (2 * key_heads + value_heads) * 128
        v_dim = value_heads * 128
        module = SimpleNamespace(
            num_k_heads=key_heads,
            num_v_heads=value_heads,
            head_k_dim=128,
            head_v_dim=128,
            conv_dim=conv_dim,
            conv_kernel_size=4,
            hidden_size=hidden,
            activation="silu",
            conv1d=SimpleNamespace(
                weight=torch.zeros((conv_dim, 1, 4), dtype=torch.bfloat16, device=device),
                bias=None,
            ),
            norm=SimpleNamespace(
                weight=torch.ones((128,), dtype=torch.bfloat16, device=device),
                eps=1e-6,
                variance_epsilon=1e-6,
                activation="silu",
            ),
            A_log=torch.zeros((value_heads,), dtype=torch.float32, device=device),
            dt_bias=torch.zeros((value_heads,), dtype=torch.bfloat16, device=device),
        )
        scratch = GDNScratch.allocate(
            tokens, device, world_size=1, hidden_size=hidden,
            key_heads=key_heads, value_heads=value_heads, pack_ba=False,
        )
        state = GDNState.allocate(
            slots, device, world_size=1, key_heads=key_heads, value_heads=value_heads,
            speculative_tokens=0,
        )
        source = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        raw_projections = {
            name: torch.zeros((1, 1))
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_ba", "out_proj")
        }
        op = PreparedGDN(
            module, raw_projections, source, scratch, state, metadata,
            mode="decode", session=None, name="quokka_exl3_gdn_manual",
            prepare_projections=False,
        )
        assert op.parallel_projections is None
        targets = {
            "in_proj_qkv": scratch.convolved_qkv,
            "in_proj_z": scratch.gated,
            "in_proj_ba": scratch.projected_ba,
            "out_proj": scratch.output,
        }
        op.projections = {
            name: _TrellisProjection(
                ProjectionStub(target.shape[1]), target, name=f"quokka_exl3_gdn_manual.{name}"
            )
            for name, target in targets.items()
        }
        op.functional(session=None, dynamic_metadata=True)
        assert op._functional_ready
        assert op.parallel_projections is None
        projected, z, a, b, qkvz, ba = op.project_input_runtime(source)
        assert projected.shape == (tokens, conv_dim)
        assert z.shape == (tokens, v_dim)
        assert a.shape == b.shape == (tokens, value_heads)
        assert qkvz is None and ba.shape == (tokens, 2 * value_heads)


@pytest.mark.parametrize(
    ("world_size", "conv_dim"),
    [(1, 10240), (2, 5120), (4, 2560)],
)
def test_quokka_exl3_gdn_short_conv_stride_and_input_output_disjoint(
    monkeypatch, world_size, conv_dim
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    from dataclasses import fields
    from types import SimpleNamespace

    import hyperflare_recipes.components.gated_delta as gated_delta
    from hyperflare_recipes.components.gated_delta import GDNScratch, PreparedGDN
    from b12x.sequence.short_conv._preparation import OPERANDS, PreparedShortConv

    class FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

        @property
        def is_cuda(self):
            return True

    def fake_cuda(tensor):
        return None if tensor is None else tensor.as_subclass(FakeCudaTensor)

    monkeypatch.setattr(gated_delta.sm103, "is_sm103", lambda device: False)
    captured = []

    def capture_binding(plan, args, **kwargs):
        captured.append((plan, args, kwargs))
        return None

    monkeypatch.setattr(gated_delta, "prepare_sequence_binding", capture_binding)
    tokens, hidden, slots = 4, 32, 3
    key_heads, value_heads = 16, 48
    local_k, local_v = key_heads // world_size, value_heads // world_size
    assert conv_dim == (2 * local_k + local_v) * 128
    raw = GDNScratch.allocate(
        tokens,
        torch.device("cpu"),
        world_size=world_size,
        hidden_size=hidden,
        key_heads=key_heads,
        value_heads=value_heads,
        pack_ba=False,
        contiguous_qkv_input=True,
    )
    scratch = GDNScratch(*(fake_cuda(getattr(raw, field.name)) for field in fields(raw)))
    module = SimpleNamespace(
        num_k_heads=local_k,
        num_v_heads=local_v,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=conv_dim,
        conv_kernel_size=4,
        hidden_size=hidden,
        activation="silu",
        conv1d=SimpleNamespace(
            weight=fake_cuda(torch.zeros((conv_dim, 1, 4), dtype=torch.bfloat16)),
            bias=None,
        ),
        norm=SimpleNamespace(
            weight=fake_cuda(torch.ones((128,), dtype=torch.bfloat16)),
            eps=1e-6,
            variance_epsilon=1e-6,
            activation="silu",
        ),
        A_log=fake_cuda(torch.zeros((local_v,), dtype=torch.float32)),
        dt_bias=fake_cuda(torch.zeros((local_v,), dtype=torch.bfloat16)),
    )
    state = SimpleNamespace(
        convolution=fake_cuda(torch.zeros((slots, conv_dim, 3), dtype=torch.bfloat16)),
        recurrent=fake_cuda(torch.zeros((slots, local_v, 128, 128), dtype=torch.float32)),
    )
    metadata = SimpleNamespace(
        query_start_loc=fake_cuda(torch.arange(tokens + 1, dtype=torch.int32)),
        state_indices=fake_cuda(torch.zeros((tokens, 1), dtype=torch.int64)),
        num_tokens=fake_cuda(torch.zeros((), dtype=torch.int32)),
        num_seqs=fake_cuda(torch.zeros((), dtype=torch.int32)),
        convolution_slots=fake_cuda(torch.full((tokens,), -1, dtype=torch.int64)),
        fresh=fake_cuda(torch.zeros((tokens,), dtype=torch.bool)),
        accepted_tokens=fake_cuda(torch.ones((tokens,), dtype=torch.int32)),
    )
    source = fake_cuda(torch.zeros((tokens, hidden), dtype=torch.bfloat16))
    raw_projections = {
        name: torch.zeros((1, 1))
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_ba", "out_proj")
    }
    prepared = PreparedGDN(
        module,
        raw_projections,
        source,
        scratch,
        state,
        metadata,
        mode="decode",
        session=None,
        name=f"quokka_exl3_gdn_tp{world_size}",
        prepare_projections=False,
        contiguous_qkv_input=True,
    )
    conv_calls = [
        call for call in captured
        if call[0].component_id == "sequence.short_conv"
    ]
    assert len(conv_calls) == 1
    conv_plan, conv_args, _ = conv_calls[0]
    assert conv_plan.query.input_row_stride == conv_dim
    assert conv_args["x"] is scratch.qkv_input
    assert conv_args["out"] is scratch.convolved_qkv

    class ProjectionStub:
        def __init__(self, target):
            self.target = target
            self.out_features = target.shape[1]

        def functional(self, *, session=None, **kwargs):
            return self

        def __call__(self, source, **kwargs):
            self.target.zero_()
            return self.target

    targets = {
        "in_proj_qkv": scratch.qkv_input,
        "in_proj_z": scratch.gated,
        "in_proj_ba": scratch.projected_ba,
        "out_proj": scratch.output,
    }
    prepared.projections = {
        name: ProjectionStub(target) for name, target in targets.items()
    }
    prepared.functional(session=None, dynamic_metadata=True)
    projected, z, a, b, qkvz, ba = prepared.project_input_runtime(source)
    assert projected is scratch.qkv_input
    assert projected.stride() == (conv_dim, 1)
    assert projected.data_ptr() != scratch.convolved_qkv.data_ptr()
    assert not torch._C._overlaps(projected, scratch.convolved_qkv)
    assert qkvz is None

    real_short_conv = PreparedShortConv(
        query=conv_plan.query, device=torch.device("cuda", 0), programs=()
    )
    operands = {
        "x": projected,
        "conv_weight": conv_args["conv_weight"],
        "query_start_loc": conv_args["query_start_loc"],
        "state_slot_ids": conv_args["state_slot_ids"],
        "state_is_fresh": conv_args["state_is_fresh"],
        "num_accepted_tokens": conv_args["num_accepted_tokens"],
        "request_is_prefill": conv_args["state_is_fresh"],
        "num_seqs": conv_args["num_seqs"],
        "num_tokens": conv_args["num_tokens"],
        "conv_state": conv_args["conv_state"],
        "out": conv_args["out"],
        "gathered_state": fake_cuda(torch.zeros((tokens, conv_dim, 3), dtype=torch.bfloat16)),
        "request_ids": fake_cuda(torch.zeros((tokens,), dtype=torch.int32)),
        "conv_bias": None,
    }
    real_short_conv._check(tuple(operands[name] for name in OPERANDS))
    stale = dict(operands, x=scratch.projected_qkv)
    with pytest.raises(ValueError, match="input strides differ"):
        real_short_conv._check(tuple(stale[name] for name in OPERANDS))


def test_quokka_relay_precision_context_is_locked_and_fails_closed(monkeypatch):
    import threading

    pytest.importorskip("torch")
    try:
        from hyperflare_recipes.recipes.qwen38_dense import decoder
    except (ImportError, AttributeError) as error:
        pytest.skip(f"decoder optional dependencies unavailable: {error}")

    assert hasattr(decoder, "_IEEE_FP32_MATMUL_LOCK")
    assert hasattr(decoder._IEEE_FP32_MATMUL_LOCK, "acquire")

    class FailingMatmul:
        @property
        def fp32_precision(self):
            return "tf32"

        @fp32_precision.setter
        def fp32_precision(self, value):
            raise RuntimeError("precision setter failed")

    monkeypatch.setattr(decoder.torch.backends.cuda, "matmul", FailingMatmul())
    with pytest.raises(RuntimeError, match="precision setter failed"):
        with decoder._ieee_fp32_matmul("cuda"):
            pass

    class LockedMatmul:
        def __init__(self):
            self._precision = "tf32"

        @property
        def fp32_precision(self):
            return self._precision

        @fp32_precision.setter
        def fp32_precision(self, value):
            self._precision = value

    monkeypatch.setattr(decoder.torch.backends.cuda, "matmul", LockedMatmul())
    entered, release, second_entered = threading.Event(), threading.Event(), threading.Event()
    errors = []

    def first():
        with decoder._ieee_fp32_matmul("cuda"):
            entered.set()
            if not release.wait(3):
                errors.append("release timeout")

    def second():
        with decoder._ieee_fp32_matmul("cuda"):
            second_entered.set()

    first_thread = threading.Thread(target=first, daemon=True)
    first_thread.start()
    assert entered.wait(3)
    second_thread = threading.Thread(target=second, daemon=True)
    second_thread.start()
    assert not second_entered.wait(0.1)
    release.set()
    first_thread.join(3)
    second_thread.join(3)
    assert not first_thread.is_alive() and not second_thread.is_alive()
    assert second_entered.is_set() and not errors


def test_quokka_exl3_model_weights_bits_and_in_proj_ba_dtype(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path / "flashinfer"))
    try:
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
        from hyperflare_recipes.components.model import canonical_tree
        from hyperflare_recipes.components.weights import DirectWeightLoader
        from hyperflare_recipes.recipes.qwen38_dense import weights
    except (ImportError, AttributeError) as error:
        pytest.skip(f"quokka weight loading optional dependencies unavailable: {error}")

    root = tmp_path / "snapshot"
    root.mkdir()
    raw = _quokka_raw_config(
        layers=4, relay_after_layer=1, hidden_size=128, intermediate_size=256,
        vocab_size=128, num_attention_heads=1, num_key_value_heads=1,
    )
    raw["quantization_config"] = {"quant_method": "exl3"}
    (root / "config.json").write_text(json.dumps(raw))
    text_config = Qwen3_5TextConfig.from_dict({**raw, "model_type": "qwen3_5_text"})
    template_tree = canonical_tree(Qwen3_5TextModel, text_config)
    template_parameters = dict(template_tree.named_parameters())

    active_sources = {}
    calls = {"sources": active_sources}

    def enter(loader):
        loader._sources = calls["sources"]
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    import hyperflare_recipes.components.vocabulary as vocabulary
    monkeypatch.setattr(vocabulary, "mxfp8_draft_head", lambda shard: ("mxfp8", shard))

    def build(*, bits, ba_dtype=torch.bfloat16, ba_metadata_dtype=None):
        sources = {}
        for index, (name, parameter) in enumerate(template_parameters.items()):
            full = "model." + name
            if weights._quokka_quantized_linear(name):
                stem = full.removesuffix(".weight")
                out_features, in_features = parameter.shape
                generator = torch.Generator().manual_seed(index + 1)
                sources[stem + ".trellis"] = torch.randint(
                    -32768, 32768,
                    (in_features // 16, out_features // 16, 16 * bits),
                    dtype=torch.int16, generator=generator,
                )
                sources[stem + ".suh"] = torch.ones((in_features,), dtype=torch.float16)
                sources[stem + ".svh"] = torch.ones((out_features,), dtype=torch.float16)
                sources[stem + ".mul1"] = torch.tensor(0x83DCD12D - (1 << 32), dtype=torch.int32)
            else:
                if name.endswith((".in_proj_a.weight", ".in_proj_b.weight")):
                    dtype = ba_dtype
                elif name.endswith(".A_log"):
                    dtype = torch.float32
                else:
                    dtype = torch.bfloat16
                sources[full] = torch.full(parameter.shape, 0.125, dtype=dtype)
        sources["lm_head.weight"] = torch.ones((128, 128), dtype=torch.bfloat16)
        sources["model.relay.weight"] = torch.eye(128, dtype=torch.float32)
        sources["model.relay.bias"] = torch.zeros((128,), dtype=torch.float32)
        metadata = {}
        for name, tensor in sources.items():
            if name.endswith((".in_proj_a.weight", ".in_proj_b.weight")):
                dtype = ba_metadata_dtype
                if dtype is None:
                    dtype = "BF16" if tensor.dtype == torch.bfloat16 else "F16"
            elif tensor.dtype == torch.float32:
                dtype = "F32"
            elif tensor.dtype == torch.float16:
                dtype = "F16"
            elif tensor.dtype == torch.int16:
                dtype = "I16"
            elif tensor.dtype == torch.int32:
                dtype = "I32"
            else:
                dtype = "BF16"
            metadata[name] = SimpleNamespace(shape=tensor.shape, dtype=dtype)
        manifest = SimpleNamespace(snapshot=root, metadata_path=root, tensors=metadata)
        calls["sources"] = sources
        return manifest, sources

    for bits in (4, 5, 6):
        manifest, sources = build(bits=bits)
        loaded = weights.ModelWeights.load(manifest, "cpu", architecture=QUOKKA_ARCHITECTURE)
        assert loaded.config.is_exl3
        combined = loaded.projections["layers.0.linear_attn.in_proj_ba"]
        assert combined.shape == (96, 128) and combined.dtype == torch.bfloat16
        assert loaded.tree.layers[0].linear_attn.in_proj_a.weight.dtype == torch.bfloat16
        assert loaded.tree.layers[0].linear_attn.in_proj_b.weight.dtype == torch.bfloat16
        assert loaded.projections["layers.0.mlp.gate_up"].bits == bits
        assert loaded.projections["layers.0.mlp.gate_up"].multi_a_n_bounds == (256,)
        assert loaded.projections["layers.0.linear_attn.in_proj_qkvz"].bits == bits
        assert loaded.projections["layers.0.mlp.down_proj"].bits == bits

    for bits in (2, 3):
        manifest, _ = build(bits=bits)
        with pytest.raises(ValueError, match=rf"require bits in \(4, 5, 6\), got K{bits}"):
            weights.ModelWeights.load(manifest, "cpu", architecture=QUOKKA_ARCHITECTURE)

    for field in ("a", "b"):
        manifest, sources = build(bits=4)
        name = f"model.layers.0.linear_attn.in_proj_{field}.weight"
        sources[name] = sources[name].to(torch.float16)
        manifest.tensors[name].dtype = "F16"
        with pytest.raises(ValueError, match=rf"in_proj_{field} must be BF16"):
            weights.ModelWeights.load(manifest, "cpu", architecture=QUOKKA_ARCHITECTURE)
        manifest, sources = build(bits=4)
        sources[name] = sources[name].to(torch.float16)
        with pytest.raises(ValueError, match=rf"in_proj_{field} must be BF16"):
            weights.ModelWeights.load(manifest, "cpu", architecture=QUOKKA_ARCHITECTURE)


def test_quokka_dflash2_state_row_bytes_matches_continuation_layout_matrix(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("b12x")
    pytest.importorskip("triton")
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
    from hyperflare_recipes.recipes.qwen38_dense.draft_config import QUOKKA_PROFILE, from_dict
    from hyperflare_recipes.recipes.qwen38_dense.pool import continuation_layout

    (tmp_path / "config.json").write_text(json.dumps(_quokka_raw_config()))
    global_cfg = ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE, vision=True)
    draft_dict = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * QUOKKA_PROFILE["num_hidden_layers"],
        **QUOKKA_PROFILE,
    }
    draft = from_dict(draft_dict, global_cfg)
    for world in (1, 2, 4):
        cfg = global_cfg.for_rank(0, world) if world > 1 else global_cfg
        cfg = replace(cfg, draft=draft)
        for dtype in ("fp8_e4m3", "nvfp4_4o6kv"):
            for rot in (False, True):
                for mtp in (False, True):
                    expected = quokka_state_row_bytes(
                        world, kv_cache_dtype=dtype, rotary_offset=rot, mtp=mtp, verification_width=8,
                    )
                    actual = continuation_layout(
                        cfg,
                        mtp=mtp,
                        verification_width=8,
                        rotary_offset=rot,
                        kv_cache_dtype=dtype,
                        world_size=world,
                    ).row_bytes
                    assert actual == expected, (
                        f"world={world} dtype={dtype} rot={rot} mtp={mtp}: "
                        f"continuation_layout={actual} != quokka_state_row_bytes={expected}"
                    )


def test_quokka_dflash2_loads_real_assembled_config(tmp_path):
    pytest.importorskip("torch")
    draft_dir = Path(__import__("os").environ.get("QUOKKA_TEST_DRAFT_DIR", "/nonexistent/quokka-dflash2-snapshot"))
    config_path = draft_dir / "config.json"
    if not config_path.is_file():
        pytest.skip(f"assembled draft config not present: {config_path}")

    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
    from hyperflare_recipes.recipes.qwen38_dense.draft_config import (
        QUOKKA_PROFILE,
        from_dict as draft_from_dict,
        load as load_draft,
    )

    (tmp_path / "config.json").write_text(json.dumps(_quokka_raw_config()))
    target = ModelConfig.load(tmp_path, architecture=QUOKKA_ARCHITECTURE, vision=True)
    loaded = load_draft(draft_dir, target)
    parsed = draft_from_dict(json.loads(config_path.read_text()), target)
    assert loaded == parsed
    assert loaded.block_size == 8
    assert loaded.target_layers == tuple(QUOKKA_PROFILE["dflash_config"]["target_layer_ids"])
    assert loaded.target_layers == (5, 19, 33, 79, 93)
    assert loaded.text["num_target_layers"] == 96


def test_quokka_dflash2_weight_bytes_and_vision_accounting():
    from hyperflare_recipes.recipes.qwen38_dense import recipe as quokka_recipe

    assert quokka_recipe.quokka_dflash2_weight_bytes(1) == 3_953_666_560
    assert quokka_recipe.quokka_dflash2_weight_bytes(2) == 2_171_087_360
    assert quokka_recipe.quokka_dflash2_weight_bytes(4) == 1_279_797_760
    for world in (1, 2, 4):
        assert quokka_recipe.quokka_dflash2_weight_bytes(world, online_mxfp8=True) < (
            quokka_recipe.quokka_dflash2_weight_bytes(world)
        )
    with pytest.raises(ValueError, match="world_size"):
        quokka_recipe.quokka_dflash2_weight_bytes(3)

    # F-1 / vision accounting: vision_bytes holds only VISION_INPUT_BYTES (no tower double-count).
    costs = quokka_recipe._quokka_rank_costs(1)
    assert costs.vision_bytes == quokka_recipe.VISION_INPUT_BYTES
    assert costs.vision_bytes != quokka_recipe.VISION_BYTES
    assert costs.vision_bytes < quokka_recipe.VISION_TOWER_BYTES


def test_quokka_draft_snapshot_scope_repro_sanitization_and_manifest_digest(tmp_path):
    pytest.importorskip("google.protobuf")
    from ignition import planning
    from ignition.parameters import ParameterContext, ParameterScope
    from hyperflare_recipes.recipes.qwen38_dense import recipe as quokka_recipe

    spec = quokka_recipe.QuokkaParameters.__dataclass_fields__["draft_snapshot"].metadata["ignition_param_spec"]
    assert spec.scope is ParameterScope.NONE
    assert spec.in_dict is False

    gb10 = (planning.Gpu(0, "NVIDIA GB10", "GPU-0", 128 * GIB, 115 * GIB, (12, 1), integrated=True),)

    # Host path prefix is sanitized out of reproduction_args.
    host_path = "/opt/local/cache/quokka-dflash2-snapshot"
    params_host = replace(QUOKKA_RECIPE.parameters, draft_snapshot=host_path)
    ctx_host = ParameterContext(
        recipe=QUOKKA_RECIPE,
        checkpoint=QUOKKA_RECIPE.checkpoints[0],
        root=params_host,
        defaults=QUOKKA_RECIPE.parameters,
        gpus=gb10,
        world_size=1,
    )
    repro = params_host.reproduction_args(ctx_host)
    idx = repro.index("--draft-snapshot")
    assert repro[idx : idx + 2] == ["--draft-snapshot", "quokka-dflash2-snapshot"]
    assert "/opt/local/cache" not in " ".join(repro)

    # Synthetic valid single-file draft directory produces a 64-hex SHA-256 digest and no host path.
    safetensors = pytest.importorskip("safetensors.torch")
    torch = pytest.importorskip("torch")
    synth_dir = tmp_path / "synth-quokka-draft"
    synth_dir.mkdir()
    (synth_dir / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"]}))
    safetensors.save_file({"w": torch.zeros((2,), dtype=torch.bfloat16)}, str(synth_dir / "model.safetensors"))

    params_synth = replace(QUOKKA_RECIPE.parameters, draft_snapshot=str(synth_dir))
    ctx_synth = ParameterContext(
        recipe=QUOKKA_RECIPE,
        checkpoint=QUOKKA_RECIPE.checkpoints[0],
        root=params_synth,
        defaults=QUOKKA_RECIPE.parameters,
        gpus=gb10,
        world_size=1,
    )
    manifest_entries = params_synth.manifest_parameters(ctx_synth)
    assert all(str(synth_dir) not in str(val) for _, _, val in manifest_entries)
    assert all(not key.endswith("draft_snapshot") for key, _, _ in manifest_entries)
    digest_entries = [(k, s, v) for k, s, v in manifest_entries if k == "speculation.draft_headers_sha256"]
    assert len(digest_entries) == 1
    _, scope, digest = digest_entries[0]
    assert scope is ParameterScope.DRAFT_WEIGHT
    assert isinstance(digest, str) and len(digest) == 64
    int(digest, 16)
    assert digest == quokka_recipe._draft_snapshot_manifest_digest(synth_dir.resolve())

    # Empty directory emits no draft_headers_sha256 entry.
    empty_dir = tmp_path / "empty-draft"
    empty_dir.mkdir()
    params_empty = replace(QUOKKA_RECIPE.parameters, draft_snapshot=str(empty_dir))
    ctx_empty = ParameterContext(
        recipe=QUOKKA_RECIPE,
        checkpoint=QUOKKA_RECIPE.checkpoints[0],
        root=params_empty,
        defaults=QUOKKA_RECIPE.parameters,
        gpus=gb10,
        world_size=1,
    )
    assert not any(k == "speculation.draft_headers_sha256" for k, _, _ in params_empty.manifest_parameters(ctx_empty))

    # Also verify against an optional locally assembled draft directory if configured via env.
    env_draft = __import__("os").environ.get("QUOKKA_TEST_DRAFT_DIR")
    real_dir = Path(env_draft) if env_draft else None
    if real_dir is not None and (real_dir / "config.json").is_file() and (real_dir / "model.safetensors").is_file():
        params_real = replace(QUOKKA_RECIPE.parameters, draft_snapshot=str(real_dir))
        ctx_real = ParameterContext(
            recipe=QUOKKA_RECIPE,
            checkpoint=QUOKKA_RECIPE.checkpoints[0],
            root=params_real,
            defaults=QUOKKA_RECIPE.parameters,
            gpus=gb10,
            world_size=1,
        )
        real_entries = params_real.manifest_parameters(ctx_real)
        assert all(str(real_dir) not in str(val) for _, _, val in real_entries)
        assert all(str(real_dir.parent) not in str(val) for _, _, val in real_entries)
        real_digests = [(k, s, v) for k, s, v in real_entries if k == "speculation.draft_headers_sha256"]
        assert len(real_digests) == 1
        assert real_digests[0][1] is ParameterScope.DRAFT_WEIGHT
        assert len(real_digests[0][2]) == 64
        int(real_digests[0][2], 16)


def test_quokka_dflash_speculative_preparation_uses_auto_head_activation_mode(monkeypatch):
    pytest.importorskip("torch")
    from hyperflare_recipes.recipes.qwen38_dense import dflash as dense_dflash

    captured = {}

    def fake_base_init(self, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(dense_dflash.GDNLayerRecords, "allocate", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(dense_dflash.DFlash2Preparation, "__init__", fake_base_init)

    weights = SimpleNamespace(
        config=SimpleNamespace(layers=("linear_attention",), text={}),
        tree=SimpleNamespace(embed_tokens=SimpleNamespace(weight=object())),
        head=object(),
        draft_head=object(),
    )
    pool = SimpleNamespace(backing=SimpleNamespace(device="cpu"))
    requests = SimpleNamespace(capacity=2)
    dense_dflash.SpeculativePreparation(
        weights, pool, requests, SimpleNamespace(), SimpleNamespace(),
        completion=SimpleNamespace(), frame=SimpleNamespace(), sequence=SimpleNamespace(),
        session=SimpleNamespace(), workspace=SimpleNamespace(),
        valid_vocabulary=QUOKKA_VALID_VOCABULARY,
    )
    assert captured["head_activation_mode"] == "auto"
    assert captured["shortlist_only"] is True
    assert captured["block_proposal_broadcast"] is True
    assert captured["valid_vocabulary"] == QUOKKA_VALID_VOCABULARY


def test_parallel_draft_valid_vocabulary_guard(monkeypatch):
    torch = pytest.importorskip("torch")
    from hyperflare_recipes.components import parallel_draft as pd

    monkeypatch.setattr(pd, "prepare_batch", lambda *a, **kw: SimpleNamespace(
        validation_input=torch.zeros(1), validation_sum=torch.zeros(1),
    ))
    monkeypatch.setattr(pd, "PreparedAllReduce", lambda *a, **kw: SimpleNamespace())

    def make_owner(*, shortlist_output: bool, vocab_top_k: int | None, vocab_parallel: bool, valid_vocab: int):
        vocab = 64
        draft = SimpleNamespace(
            shortlist_output=shortlist_output,
            logit_pre_sliced=False,
            selector_pre_sliced=False,
            recurrent=object(),
            selector=None,
        )
        requests = SimpleNamespace(vocab_size=vocab, capacity=2)
        scratch = SimpleNamespace(
            local_logits=torch.zeros((2, vocab)),
            rows=lambda *a, **kw: SimpleNamespace(local_logits=torch.zeros((2, vocab))),
        )
        forwards = SimpleNamespace(
            decoder=lambda *a, **kw: SimpleNamespace(auxiliary=None),
            context=lambda *a, **kw: SimpleNamespace(),
            draft=lambda *a, **kw: draft,
            markov=None,
        )
        return SimpleNamespace(
            requests=requests,
            scratch=scratch,
            draft_scratch=scratch,
            pool=SimpleNamespace(backing=torch.zeros((1,), dtype=torch.uint8)),
            inputs=SimpleNamespace(page_tables=torch.zeros((2, 1), dtype=torch.int32)),
            tables=None,
            page_tokens=16,
            block_size=4,
            logit_offset=0,
            forwards=forwards,
            vocabulary_top_k=vocab_top_k,
            vocabulary_parallel_sampling=vocab_parallel,
            valid_vocabulary=valid_vocab,
            collectives={"coordinator": None, "runtime": None, "vocabulary_runtime": None},
            session=None,
            workspace=None,
            weights=SimpleNamespace(
                shard=SimpleNamespace(rank=0, world_size=1),
                config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
            ),
            policy=None,
        )

    # Reject non-shortlist, sparse (vocabulary_top_k), or vocabulary-parallel verification when valid_vocabulary < vocab_size.
    for kwargs in (
        dict(shortlist_output=False, vocab_top_k=None, vocab_parallel=False, valid_vocab=48),
        dict(shortlist_output=True, vocab_top_k=4, vocab_parallel=False, valid_vocab=48),
        dict(shortlist_output=True, vocab_top_k=None, vocab_parallel=True, valid_vocab=48),
    ):
        with pytest.raises(ValueError, match="shortlist_only=True"):
            pd.PreparedParallelDraftRound(make_owner(**kwargs), 1, 2, "guard.test", generate_proposals=True)

    # Dense, non-sparse, shortlist_output=True passes the valid_vocabulary guard (check with mock stopping past guard).
    class _PassedGuard(Exception):
        pass

    orig_zeros = pd.torch.zeros

    def stop_after_guard(shape, *args, **kwargs):
        if shape == (1, 2):
            raise _PassedGuard()
        return orig_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(pd.torch, "zeros", stop_after_guard)
    with pytest.raises(_PassedGuard):
        pd.PreparedParallelDraftRound(
            make_owner(shortlist_output=True, vocab_top_k=None, vocab_parallel=False, valid_vocab=48),
            1, 2, "guard.pass", generate_proposals=True,
        )


def test_paged_batch_decode_validates_against_input_vocabulary():
    torch = pytest.importorskip("torch")
    from hyperflare_recipes.components.paged_batch import PreparedBatch, RUNNING

    def run_validate(pending_id: int, *, vocab_size: int, input_vocabulary: int) -> bool:
        batch = object.__new__(PreparedBatch)
        batch.rows = 1
        batch.tokens = 1
        batch.mode = "decode"
        batch.verification_width = 1
        batch.target_token_capacity = 1
        batch.page_tokens = 4
        batch.input_vocabulary = input_vocabulary
        batch.validate_prefill = None
        batch.functional_validation = True
        batch.requests = SimpleNamespace(
            vocab_size=vocab_size,
            capacity=1,
            generation=torch.tensor([1], dtype=torch.int64),
            consumed_tokens=torch.tensor([0], dtype=torch.int64),
            status=torch.tensor([RUNNING], dtype=torch.int32),
            pending_token=torch.tensor([pending_id], dtype=torch.int64),
        )
        batch.pool = SimpleNamespace(memory_capacity=torch.tensor([4, 4], dtype=torch.int64))
        inputs = SimpleNamespace(
            live_rows=torch.tensor([1], dtype=torch.int32),
            row_slot_ids=torch.tensor([0], dtype=torch.int32),
            row_generations=torch.tensor([1], dtype=torch.int64),
            query_lengths=torch.tensor([1], dtype=torch.int32),
            page_tables=torch.tensor([[0]], dtype=torch.int32),
            request_state_rows=torch.tensor([[1]], dtype=torch.int64),
            token_ids=torch.tensor([0], dtype=torch.int64),
        )
        validation, _ = batch.validate(inputs)
        # validation[0, 0] is bad_slots[0]; validation[0, 1] is present_slots[0].
        return bool(validation[0, 0].item() == 0)

    # input_vocabulary < vocab_size rejects tokens in [input_vocabulary, vocab_size).
    assert run_validate(47, vocab_size=64, input_vocabulary=48) is True
    assert run_validate(48, vocab_size=64, input_vocabulary=48) is False
    # input_vocabulary > vocab_size accepts multimodal tokens in [vocab_size, input_vocabulary).
    assert run_validate(65, vocab_size=64, input_vocabulary=68) is True
    assert run_validate(68, vocab_size=64, input_vocabulary=68) is False


def test_dflash2_prepared_draft_selects_embedding_for_replicated_vs_sharded(monkeypatch):
    torch = pytest.importorskip("torch")
    from hyperflare_recipes.components import dflash2

    calls = []

    class _StopAfterEmbedding(Exception):
        pass

    def _record_replicated(*args, **kwargs):
        calls.append(("replicated", args, kwargs))
        raise _StopAfterEmbedding()

    def _record_sharded(*args, **kwargs):
        calls.append(("sharded", args, kwargs))
        raise _StopAfterEmbedding()

    monkeypatch.setattr(dflash2, "PreparedEmbedding", _record_replicated)
    monkeypatch.setattr(dflash2, "PreparedShardedEmbedding", _record_sharded)

    hidden, local_hidden, rows, block_size, vocab = 5120, 2560, 1, 8, 64
    templates = SimpleNamespace(
        embedding=torch.empty((rows * block_size, hidden), dtype=torch.bfloat16),
        local_embedding=torch.empty((rows * block_size, local_hidden), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace(
        tokens=rows * block_size,
        block_size=block_size,
        vocabulary_size=vocab,
        local_vocabulary_size=vocab,
    )
    metadata = SimpleNamespace(
        starts=torch.zeros((rows,), dtype=torch.int32),
        token_ids=torch.zeros((rows * block_size,), dtype=torch.int64),
        live_counts=torch.tensor([rows * block_size], dtype=torch.int32),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=SimpleNamespace()),
        shard=SimpleNamespace(rank=0, world_size=2),
    )
    embedding_runtime = object()
    coordinator = object()
    session = object()

    # Quokka TP2/TP4 replicated embedding [V, H] selects PreparedEmbedding directly (zero AllGather).
    replicated_weight = torch.empty((vocab, hidden), dtype=torch.bfloat16)
    with pytest.raises(_StopAfterEmbedding):
        dflash2.PreparedDraft(
            weights, scratch, metadata, None,
            runtime=None, vocabulary_runtime=None, embedding_runtime=embedding_runtime,
            coordinator=coordinator, session=session, name="quokka.tp2", workspace=None,
            embedding=replicated_weight, head=None,
            output_multiplier=1.0, final_logit_softcapping=None,
            templates=templates,
        )
    assert len(calls) == 1
    kind, args, kwargs = calls[0]
    assert kind == "replicated"
    assert args == (replicated_weight, metadata.token_ids, templates.embedding)
    assert kwargs["session"] is session
    assert kwargs["name"] == "quokka.tp2.embedding"
    assert "runtime" not in kwargs and "coordinator" not in kwargs

    # Column-sharded embedding [V, H // TP] keeps PreparedShardedEmbedding.
    calls.clear()
    sharded_weight = torch.empty((vocab, local_hidden), dtype=torch.bfloat16)
    with pytest.raises(_StopAfterEmbedding):
        dflash2.PreparedDraft(
            weights, scratch, metadata, None,
            runtime=None, vocabulary_runtime=None, embedding_runtime=embedding_runtime,
            coordinator=coordinator, session=session, name="sharded.tp2", workspace=None,
            embedding=sharded_weight, head=None,
            output_multiplier=1.0, final_logit_softcapping=None,
            templates=templates,
        )
    assert len(calls) == 1
    kind, args, kwargs = calls[0]
    assert kind == "sharded"
    assert args == (sharded_weight, metadata.token_ids, templates.local_embedding, templates.embedding)
    assert kwargs["runtime"] is embedding_runtime
    assert kwargs["coordinator"] is coordinator
    assert kwargs["session"] is session
    assert kwargs["name"] == "sharded.tp2.embedding"

