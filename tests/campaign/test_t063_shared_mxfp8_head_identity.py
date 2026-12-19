# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T063 / DSF-B063: shared MXFP8 target+draft head must be part of export identity."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import model, tiered_moe_offload, vocabulary
from hyperflare_recipes.recipes.deepseek41 import bootstrap
from hyperflare_recipes.recipes.deepseek41 import recipe


class _StopBeforeGraphs(Exception):
    pass


class _Owner(SimpleNamespace):
    def buffers(self):
        return {}


@dataclass
class _Tables:
    readiness_runtime: object = None
    prefetch_mailboxes: tuple = ()

    def buffers(self):
        return {}


def _sm89_tp8_config():
    parameters = replace(
        recipe.RECIPE.parameters,
        max_concurrency=32,
        mla_compute_mode="auto",
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=False,
    )
    return bootstrap.PreparationConfig(
        parameters=parameters,
        devices=tuple(range(8)),
        preparation_capabilities=((8, 9),),
    )


def _install_prepare_rank_mocks(monkeypatch, tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text("{}")
    manifest = SimpleNamespace(metadata_path=tmp_path, snapshot=tmp_path, shards=[])
    load_calls = []
    weights = SimpleNamespace(
        config=SimpleNamespace(decoder_start=None),
        vision={"image_start": torch.ones(1)},
        allocated_bytes=0,
        steering=None,
    )
    pool = _Owner(backing=None, memory_capacity=None, clear_for_preparation=lambda: None)
    storage = _Owner(transient=nullcontext, host_allocate=None, peer_storage=None,
                     scratch_pool=lambda: nullcontext(), graph_pool=_Owner(id=(0, 1)))
    zeros = torch.zeros

    monkeypatch.setattr(torch, "zeros", lambda shape, *, device, dtype: zeros(shape, dtype=dtype))
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: None)
    monkeypatch.setattr(model, "validate_max_position_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "is_sm89", lambda _device: True)
    monkeypatch.setattr(bootstrap, "engram_allgather_min_tokens", lambda *a, **kw: 512)
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda path: manifest)
    monkeypatch.setattr(bootstrap, "Tables", SimpleNamespace(prepare=lambda *a, **kw: _Tables()))
    monkeypatch.setattr(bootstrap, "continuation_layout", lambda *a, **kw: _Owner(
        snapshot_capacity=lambda n: 1, row_bytes=1))
    monkeypatch.setattr(bootstrap, "page_bytes", lambda config: 1)
    monkeypatch.setattr(bootstrap, "virtual_device_memory", lambda *a, **kw: 1 << 30)
    monkeypatch.setattr(bootstrap.ContinuationPool, "allocate", lambda *a, **kw: pool)
    for cls in (bootstrap.DeviceRequestState, bootstrap.BatchInputs, bootstrap.AdmissionBuffers,
                bootstrap.StateCommands, bootstrap.CompletionOutputs, bootstrap.VisionInputs,
                bootstrap.PrefillVisionInputs, bootstrap.Scratch, bootstrap.VisionScratch):
        monkeypatch.setattr(cls, "allocate", lambda *a, **kw: _Owner(
            grammar_mask=None, __dataclass_fields__={}, rows=lambda *args: None))
    for name in ("_embedding_gather_runtime", "_context_gather_runtime", "_kv_gather_runtime"):
        monkeypatch.setattr(bootstrap, name, lambda *a, **kw: None)
    for name in ("create_all_gather_runtime",):
        monkeypatch.setattr(bootstrap, name, lambda *a, **kw: None)
    for name in ("VisionState", "PreparedVision", "PreparedVisionGeneration"):
        monkeypatch.setattr(bootstrap, name, lambda *a, **kw: _Owner(
            grammar_mask=None, __dataclass_fields__={}, rows=lambda *args: None))
    monkeypatch.setattr(bootstrap, "_collective_runtimes", lambda *a, **kw: (None,) * 5)
    monkeypatch.setattr(bootstrap, "ScratchArena", lambda *a, **kw: _Owner())
    monkeypatch.setattr(bootstrap, "release_unused", lambda: None)

    def configure(_cls, *args, **kwargs):
        return _Owner(packer=None, shares_resident_slabs=False, identity_fields=dict,
                      bind_weights=lambda *a, **kw: None,
                      register_buffers=lambda buffers: None,
                      export_kwargs=lambda **kw: None, close=lambda: None)

    monkeypatch.setattr(tiered_moe_offload.TieredMoeAttachment, "configure", configure)

    def load_weights(*args, **kwargs):
        load_calls.append(dict(kwargs))
        return weights

    monkeypatch.setattr(bootstrap.ModelWeights, "load", staticmethod(load_weights))

    captured_digests = []
    captured_payloads = []

    class Session:
        def __init__(self, **kwargs):
            captured_digests.append(kwargs["checkpoint"])

        def __enter__(self):
            raise _StopBeforeGraphs()

    monkeypatch.setattr(bootstrap, "RecordedPreparationSession", Session)

    real_dumps = bootstrap.json.dumps

    def capture_dumps(obj, *args, **kwargs):
        if isinstance(obj, dict) and obj.get("contract") == "deepseek41.graph-inputs.v1":
            captured_payloads.append(dict(obj))
        return real_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(bootstrap.json, "dumps", capture_dumps)

    def run(env_value):
        monkeypatch.setenv("FLARE_SM89_SHARED_MXFP8_HEAD", env_value)
        captured_digests.clear()
        captured_payloads.clear()
        load_calls.clear()
        config = _sm89_tp8_config()
        with pytest.raises(_StopBeforeGraphs):
            bootstrap.prepare_rank(tmp_path, config, rank=0, group=None, core_storage=storage)
        assert captured_digests, "prepare_rank did not reach tuning/session identity construction"
        return captured_digests[-1], captured_payloads[-1], load_calls[-1]

    return run


def test_t063_shared_mxfp8_head_changes_tuning_identity(monkeypatch, tmp_path):
    run = _install_prepare_rank_mocks(monkeypatch, tmp_path)
    bf16_digest, bf16_payload, bf16_load = run("0")
    shared_digest, shared_payload, shared_load = run("1")
    assert bf16_load.get("shared_mxfp8_head") is False
    assert shared_load.get("shared_mxfp8_head") is True
    assert bf16_digest != shared_digest, (
        "BF16-head and shared-MXFP8-head exports share one tuning identity; "
        "tuning_payload does not record the head variant"
    )
    assert bf16_payload != shared_payload, (
        "tuning_payload is identical for BF16 and shared-MXFP8 head exports: "
        f"{sorted(shared_payload)}"
    )
    assert "shared_mxfp8_head" in shared_payload


def test_t063_reference_draft_heads_bind_shared_mxfp8_head(monkeypatch):
    sentinel = object()
    quantized_weights = []

    def fake_mxfp8_head(weight):
        quantized_weights.append(weight)
        return sentinel

    monkeypatch.setattr(vocabulary, "mxfp8_draft_head", fake_mxfp8_head)
    monkeypatch.setenv("FLARE_SM89_SHARED_MXFP8_HEAD", "1")
    weight = torch.ones((64, 128), dtype=torch.bfloat16)
    model = SimpleNamespace(
        draft=SimpleNamespace(markov_w2=SimpleNamespace(weight=torch.ones((64, 32), dtype=torch.bfloat16))),
        draft_head=None, target_head=None, markov_head=None,
        lm_head=SimpleNamespace(weight=weight),
    )

    def bind_draft_heads(*, draft_head=None, target_head=None, markov_head=None):
        model.draft_head = draft_head
        model.target_head = target_head
        model.markov_head = markov_head

    model.bind_draft_heads = bind_draft_heads
    config = SimpleNamespace(
        draft_head_quantization=None,
        markov_head_quantization=None,
        shared_mxfp8_head=True,
    )
    try:
        bootstrap._bind_reference_draft_heads(model, config)
    except TypeError:
        bootstrap._bind_reference_draft_heads(model, config, shared_mxfp8_head=True)
    except ValueError as error:
        message = str(error).lower()
        assert "shared" in message or "mxp8" in message, (
            f"refusing reference qualification must name the shared MXFP8 head: {error}"
        )
        return
    assert model.target_head is sentinel, (
        "reference qualification left the target head unbound/BF16 while the served core "
        "uses the shared MXFP8 head"
    )
    assert model.draft_head is sentinel, (
        "reference qualification left the draft head unbound/BF16 while the served core "
        "uses the shared MXFP8 head"
    )
    assert quantized_weights and quantized_weights[0] is weight
