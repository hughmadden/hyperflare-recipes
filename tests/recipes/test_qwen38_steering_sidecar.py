# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for Qwen3.8 per-request steering sidecar + codec_layout."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
import pytest
from safetensors.torch import save_file
import torch

from ignition.components.state import StateLayout
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as wire

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.components.steering import (
    STEERING_BUFFER,
    STEERING_PARAMETER,
    gather_token_steering_scale,
)
from hyperflare_recipes.recipes.qwen38 import contract as qwen38_contract
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs
from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters
from hyperflare_recipes.recipes.qwen38.steering import (
    LayerSteering,
    SteeringSidecar,
    steer_attention,
)


def _write_valid_sidecar(path: Path, *, hidden_size: int = 16, layers=(0, 3)) -> bytes:
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        basis = torch.zeros((2, hidden_size), dtype=torch.float32)
        basis[0, 0] = 1.0
        basis[1, 1] = 1.0
        tensors[f"layers.{layer}.strength"] = torch.tensor(1.0, dtype=torch.float32)
        tensors[f"layers.{layer}.basis"] = basis
    save_file(tensors, str(path))
    return hashlib.sha256(path.read_bytes()).digest()


def _qwen38_contract_fixture(*, kv_heads: int = 2, steering: bool = True):
    layout = StateLayout.from_specs([
        ("gdn.0.recurrent", (24, 128, 128), torch.float32),
        ("gdn.0.convolution", (5120, 10), torch.bfloat16),
        ("ple_convolution", (10240, 16), torch.bfloat16),
        ("last_hidden", (2560,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pool = SimpleNamespace(layout=layout)
    buffers: dict[str, torch.Tensor] = {}
    regions = [
        c.history_region(
            buffers,
            "cache.3.main_k_cache",
            torch.zeros((2, 64, kv_heads, 256), dtype=torch.float8_e4m3fn),
            wire.PAGED_KEY_VALUE,
        ),
        c.history_region(
            buffers,
            "cache.3.main_v_cache",
            torch.zeros((2, 64, kv_heads, 256), dtype=torch.float8_e4m3fn),
            wire.PAGED_KEY_VALUE,
        ),
        c.history_region(
            buffers,
            "cache.3.compressed_k_cache",
            torch.zeros((2, 16, 128), dtype=torch.bfloat16),
            wire.PAGED_KEY_VALUE,
        ),
    ]
    steering_field = (STEERING_BUFFER,) if steering else ()
    signatures = {
        "prefill4096": SimpleNamespace(
            kind="prefill",
            max_active=1,
            token_capacity=4096,
            inputs=("token_ids", "live_rows", *steering_field),
            outputs=(),
            speculative_width=0,
            speculation_enabled=False,
        ),
        "terminal_prefill4096": SimpleNamespace(
            kind="terminal_prefill",
            max_active=1,
            token_capacity=4096,
            inputs=("token_ids", "live_rows", *steering_field),
            outputs=(),
            speculative_width=0,
            speculation_enabled=False,
        ),
        "decode16": SimpleNamespace(
            kind="decode",
            max_active=16,
            token_capacity=16,
            inputs=("live_rows", *steering_field),
            outputs=(),
            speculative_width=0,
            speculation_enabled=False,
        ),
        "speculative16x6": SimpleNamespace(
            kind="speculative",
            max_active=16,
            token_capacity=96,
            inputs=("live_rows", *steering_field),
            outputs=(),
            speculative_width=6,
            speculation_enabled=True,
        ),
        "snapshot16": SimpleNamespace(
            kind="snapshot",
            max_active=16,
            token_capacity=16,
            inputs=("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens"),
            outputs=(),
            speculative_width=0,
            speculation_enabled=False,
        ),
        "restore16": SimpleNamespace(
            kind="restore",
            max_active=16,
            token_capacity=16,
            inputs=("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens"),
            outputs=(),
            speculative_width=0,
            speculation_enabled=False,
        ),
    }
    return qwen38_contract.prepare(
        signatures,
        buffers,
        pool,
        page_tokens=64,
        draft_lag=1,
        regions=regions,
        steering=steering,
    )


def test_steering_sidecar_parameter_validation(tmp_path):
    sidecar = tmp_path / "steering.safetensors"
    _write_valid_sidecar(sidecar)

    params = Qwen38Parameters(steering_sidecar=str(sidecar))
    params.validate(ParameterContext(world_size=1))
    params.validate(ParameterContext(world_size=2))

    missing = Qwen38Parameters(steering_sidecar=str(tmp_path / "missing.safetensors"))
    with pytest.raises(UsageError, match="does not exist"):
        missing.validate(ParameterContext(world_size=1))

    sharded = Qwen38Parameters(steering_sidecar=str(sidecar), shard_hyperconnections=True)
    sharded.validate(ParameterContext(world_size=2))
    sharded.validate(ParameterContext(world_size=4))
    assert PreparationConfig(devices=(0, 1), parameters=sharded).parameters.shard_hyperconnections
    assert PreparationConfig(devices=(0, 1, 2, 3), parameters=sharded).parameters.shard_hyperconnections
    with pytest.raises(UsageError, match="requires tensor parallelism"):
        sharded.validate(ParameterContext(world_size=1))


@pytest.mark.parametrize("kv_heads,expected_page_enc", [
    (2, c.CodecEncoding.FP8_PAGE_512),
    (1, c.CodecEncoding.BYTES),
])
def test_qwen38_steering_contract_preserves_codec_layout(kv_heads, expected_page_enc):
    contract_dict = _qwen38_contract_fixture(kv_heads=kv_heads, steering=True)
    parsed = ParseDict(contract_dict, wire.ModelContract())

    assert len(parsed.core_parameters) == 1
    param = parsed.core_parameters[0]
    assert param.name == STEERING_PARAMETER
    assert param.default_value == 0.0
    assert param.range.min == 0.0
    assert param.range.max == 1.0

    graphs_by_name = {g.graph: g for g in parsed.graphs}
    for name in ("prefill4096", "terminal_prefill4096", "decode16", "speculative16x6"):
        bindings = {b.buffer: b for b in graphs_by_name[name].inputs}
        assert STEERING_BUFFER in bindings, f"{name} missing steering_scales binding"
        b = bindings[STEERING_BUFFER]
        assert b.source == wire.CORE_PARAMETER
        assert b.indexing == wire.SUBMISSION_ROW
        assert b.parameter == STEERING_PARAMETER
    for name in ("snapshot16", "restore16"):
        bindings = {b.buffer: b for b in graphs_by_name[name].inputs}
        assert STEERING_BUFFER not in bindings

    assert parsed.cache.HasField("codec_layout")
    assert parsed.cache.codec_layout.revision == 1
    k_fields = [f for f in parsed.cache.codec_layout.fields if f.buffer == "cache.3.main_k_cache"]
    assert len(k_fields) == 1
    assert c.CodecEncoding(k_fields[0].encoding) == expected_page_enc


def test_qwen38_contract_without_steering_emits_no_core_parameters():
    contract_dict = _qwen38_contract_fixture(kv_heads=2, steering=False)
    parsed = ParseDict(contract_dict, wire.ModelContract())
    assert len(parsed.core_parameters) == 0
    assert parsed.cache.HasField("codec_layout")
    for graph in parsed.graphs:
        assert STEERING_BUFFER not in {b.buffer for b in graph.inputs}


def test_steering_sidecar_load_and_math_cpu(tmp_path):
    sidecar_path = tmp_path / "sidecar.safetensors"
    expected_digest = _write_valid_sidecar(sidecar_path, hidden_size=8, layers=(0, 3))
    sidecar = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=8)
    assert sidecar.sha256 == expected_digest
    assert set(sidecar.layers) == {0, 3}

    x = torch.tensor(
        [
            [3.0, -4.0, 1.5, 2.5, 0.25, -0.5, 7.0, -8.0],
            [3.0, -4.0, 1.5, 2.5, 0.25, -0.5, 7.0, -8.0],
            [3.0, -4.0, 1.5, 2.5, 0.25, -0.5, 7.0, -8.0],
            [3.0, -4.0, 1.5, 2.5, 0.25, -0.5, 7.0, -8.0],
        ],
        dtype=torch.bfloat16,
    )
    scales = torch.tensor([0.0, 1.0, 0.5, -0.0], dtype=torch.float32)
    req_rows = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    token_scale = gather_token_steering_scale(scales, req_rows)
    out = steer_attention(x, sidecar.layers[0], token_scale)

    assert torch.equal(out[0].view(torch.int16), x[0].view(torch.int16))
    assert torch.equal(out[3].view(torch.int16), x[3].view(torch.int16))
    assert torch.allclose(out[1, :2].float(), torch.zeros(2), atol=1e-3)
    assert torch.equal(out[1, 2:], x[1, 2:])
    assert torch.allclose(out[2, :2].float(), torch.tensor([1.5, -2.0]), atol=2e-2)
    assert torch.equal(out[2, 2:], x[2, 2:])

    bad = tmp_path / "bad.safetensors"
    basis = torch.zeros((2, 8), dtype=torch.float32)
    basis[0, 0] = 1.0
    basis[1, 0] = 1.0
    save_file(
        {"layers.0.strength": torch.tensor(1.0, dtype=torch.float32), "layers.0.basis": basis},
        str(bad),
    )
    with pytest.raises(ValueError, match="orthogonal"):
        SteeringSidecar.load(bad, torch.device("cpu"), hidden_size=8)


def test_decoder_inputs_and_metadata_steering_buffers_cpu():
    plain = DecoderInputs.allocate(torch.device("cpu"), context=1024, tokens=32, capacity=4, steering=False)
    assert plain.steering_scales is None
    assert STEERING_BUFFER not in plain.buffers()

    steered = DecoderInputs.allocate(torch.device("cpu"), context=1024, tokens=32, capacity=4, steering=True)
    assert steered.steering_scales is not None
    assert tuple(steered.steering_scales.shape) == (4,)
    assert steered.steering_scales.dtype == torch.float32
    assert STEERING_BUFFER in steered.buffers()

    batch_inputs = BatchInputs.allocate(16, 4, torch.device("cpu"), capacity=4, steering=True)
    assert batch_inputs.steering_scales is not None
    assert STEERING_BUFFER in batch_inputs.buffers()

    scales = torch.tensor([0.0, 1.0], dtype=torch.float32)
    packed = Metadata.pack(
        starts=torch.tensor([0, 0], dtype=torch.int64),
        lengths=torch.tensor([2, 3], dtype=torch.int32),
        state_rows=torch.tensor([0, 1], dtype=torch.int64),
        pages=torch.zeros((2, 4), dtype=torch.int32),
        tokens=torch.ones((2, 3), dtype=torch.int64),
        live_rows=torch.tensor(2, dtype=torch.int32),
        token_capacity=6,
        steering_scales=scales,
    )
    assert packed.steering_scale is not None
    assert packed.steering_scale.squeeze(1).tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]

    meta = Metadata.allocate(6, 2, 4, torch.device("cpu"), steering=True)
    meta.set(
        starts=torch.tensor([0, 0], dtype=torch.int64),
        lengths=torch.tensor([2, 3], dtype=torch.int32),
        state_rows=torch.tensor([0, 1], dtype=torch.int64),
        pages=torch.zeros((2, 4), dtype=torch.int32),
        tokens=torch.ones((2, 3), dtype=torch.int64),
        live_rows=torch.tensor(2, dtype=torch.int32),
        steering_scales=scales,
    )
    assert meta.steering_scale is not None
    assert meta.steering_scale.squeeze(1).tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]


def test_gather_token_steering_scale_clamps_inactive_and_oob_rows():
    scales = torch.tensor([0.25, 0.75], dtype=torch.float32)
    req_rows = torch.tensor([0, 1, -1, 5, 1], dtype=torch.int64)
    valid_mask = torch.tensor([True, True, True, True, False])
    out = gather_token_steering_scale(scales, req_rows, valid_mask)
    assert out.shape == (5, 1)
    assert out.squeeze(1).tolist() == [0.25, 0.75, 0.0, 0.0, 0.0]


def test_prepared_decoder_applies_steering_in_nonpipelined_and_pipelined_cpu():
    """Verify PreparedDecoder steers attention outputs per-token on CPU in both paths."""
    basis = torch.zeros((2, 2560), dtype=torch.float32)
    basis[0, 0] = 1.0
    basis[1, 1] = 1.0
    steering = SteeringSidecar(layers={0: LayerSteering(strength=1.0, basis=basis)}, sha256=b"\x00" * 32)
    seen_attn_blocks: list[torch.Tensor] = []

    class _FakeHC:
        has_combine_mix = False
        has_combine_mix_mlp = False
        _triton_combine_norm_mlp = None
        def mix_runtime(self, res, norm):
            return res[:, :2560], torch.zeros((res.shape[0], 4), dtype=res.dtype)

        def combine_norm_runtime(self, res, block, inj):
            seen_attn_blocks.append(block.clone())
            return res, block

        def combine_runtime(self, res, block, inj):
            return res

    class _FakeAttn:
        sharded = None

        def __call__(self, mixed, **kwargs):
            return mixed.clone()

    class _FakeMoe:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __call__(self, mixed, **kwargs):
            return torch.zeros_like(mixed)

    class _FakeCR:
        def start(self, x, dependencies=()):
            return x

        def finish(self, pending, dep):
            return pending

    tokens = 4
    emb = torch.zeros((tokens, 2560), dtype=torch.bfloat16)
    emb[:, 0] = 4.0
    emb[:, 1] = -6.0
    emb[:, 2] = 3.0

    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata

    def _make_runtime(scales):
        gdn = DeltaMetadata.allocate(1, torch.device("cpu"))
        gdn.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32))
        gdn.num_seqs.fill_(1)
        gdn.num_tokens.fill_(tokens)
        qsa = QSAMetadata.allocate(tokens=tokens, batch=1, context=256, device=torch.device("cpu"))
        qsa.request_ids.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
        qsa.query_positions.copy_(torch.tensor([0, 1, 0, 1], dtype=torch.int32))
        qsa.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32))
        ple = SimpleNamespace(token_ids=torch.arange(tokens, dtype=torch.int64))
        inputs = SimpleNamespace(steering_scales=scales)
        return SimpleNamespace(gdn=gdn, qsa=qsa, ple=ple, inputs=inputs, injection_errors=None, capture_metadata=None)

    def _make_decoder(*, pipelined: bool):
        dec = object.__new__(PreparedDecoder)
        dec.geometry = QWEN38_GEOMETRY
        dec._tiered_moe = None
        dec.weights = SimpleNamespace(steering=steering)
        dec.ple = SimpleNamespace(publish_lookahead=lambda *_: None, embedding_lookup=SimpleNamespace(publish=lambda *_: None))
        dec.embedding = lambda token_ids, num_rows: emb.clone()
        dec.embedding_injection = None
        dec.record_layout = None
        dec.context_capture = None
        dec.context_layers = ()
        dec.layer_outputs = None
        dec.layers = [(_FakeHC(), _FakeAttn(), _FakeHC(), _FakeMoe())]
        dec.reductions = ()
        dec.row_shard_dma = False
        dec.pipelined_prefill = pipelined
        dec.last_layer_single_row_tail = False
        dec._single_row_final_mixer = False
        dec.tokens = tokens
        dec.half_tokens = tokens // 2
        dec.pipelined_reductions = [(_FakeCR(), _FakeCR(), _FakeCR(), _FakeCR())] if pipelined else []
        dec.sample = False
        dec.state = SimpleNamespace(finish_runtime=lambda *_: None)
        dec.completion_recorder = None
        return dec

    scales = torch.tensor([0.0, 1.0], dtype=torch.float32)

    # 1. Non-pipelined path
    seen_attn_blocks.clear()
    _make_decoder(pipelined=False)(_make_runtime(scales))
    blk = seen_attn_blocks[0]
    assert torch.equal(blk[:2], emb[:2])
    assert torch.allclose(blk[2:, :2].float(), torch.zeros((2, 2)), atol=1e-3)
    assert torch.equal(blk[2:, 2], emb[2:, 2])

    # 2. Pipelined path (half A = scale 0.0, half B = scale 1.0)
    seen_attn_blocks.clear()
    _make_decoder(pipelined=True)(_make_runtime(scales))
    assert len(seen_attn_blocks) == 2
    att_a, att_b = seen_attn_blocks
    assert torch.equal(att_a, emb[:2])
    assert torch.allclose(att_b[:, :2].float(), torch.zeros((2, 2)), atol=1e-3)
    assert torch.equal(att_b[:, 2], emb[2:, 2])


def test_metadata_pack_seams_fast_path_propagates_steering_scale(monkeypatch):
    """Verify Metadata.pack SM103 seams fast path propagates per-token steering_scale."""
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams_mod

    called = {"count": 0}

    class _FakeSeams:
        def launch_fused_metadata_pack_pdl(
            self,
            starts, lengths, state_rows, pages, tokens, live_rows, rotary_offset,
            out_token_ids, out_sample_indices, out_query_start_loc, out_state_rows,
            out_starts, out_lengths, out_requests, out_positions, out_page_table,
            out_token_page_table, out_live_counts, out_rotary_positions,
        ):
            called["count"] += 1
            out_requests.copy_(torch.tensor([0, 0, 1, 1, 1, 0], dtype=torch.int64))
            out_positions.copy_(torch.tensor([0, 1, 0, 1, 2, -1], dtype=torch.int64))

    class _FakeCudaTokens(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    monkeypatch.setattr(seams_mod, "loaded_if_ready", lambda device: _FakeSeams())
    tokens = torch.ones((2, 3), dtype=torch.int64).as_subclass(_FakeCudaTokens)
    scales = torch.tensor([0.25, 0.75], dtype=torch.float32)

    packed = Metadata.pack(
        starts=torch.tensor([0, 0], dtype=torch.int64),
        lengths=torch.tensor([2, 3], dtype=torch.int32),
        state_rows=torch.tensor([0, 1], dtype=torch.int64),
        pages=torch.zeros((2, 4), dtype=torch.int32),
        tokens=tokens,
        live_rows=torch.tensor(2, dtype=torch.int32),
        token_capacity=6,
        steering_scales=scales,
    )
    assert called["count"] == 1
    assert packed.steering_scale is not None
    assert packed.steering_scale.squeeze(1).tolist() == [0.25, 0.25, 0.75, 0.75, 0.75, 0.0]

    packed_none = Metadata.pack(
        starts=torch.tensor([0, 0], dtype=torch.int64),
        lengths=torch.tensor([2, 3], dtype=torch.int32),
        state_rows=torch.tensor([0, 1], dtype=torch.int64),
        pages=torch.zeros((2, 4), dtype=torch.int32),
        tokens=tokens,
        live_rows=torch.tensor(2, dtype=torch.int32),
        token_capacity=6,
        steering_scales=None,
    )
    assert called["count"] == 2
    assert packed_none.steering_scale is None


def test_prepared_decoder_single_row_tail_steering_nonpipelined_and_pipelined_cpu():
    """Verify PR #145 single-row tail slices token_scale by last_idx before steer_attention."""
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata

    basis = torch.zeros((2, 2560), dtype=torch.float32)
    basis[0, 0] = 1.0
    basis[1, 1] = 1.0
    steering = SteeringSidecar(layers={0: LayerSteering(strength=1.0, basis=basis)}, sha256=b"\x00" * 32)
    seen_tail_blocks: list[torch.Tensor] = []

    class _FakeHC:
        has_combine_mix = False
        has_combine_mix_mlp = False
        _triton_combine_norm_mlp = None

        def mix_runtime(self, res, norm):
            return res[:, :2560], torch.zeros((res.shape[0], 4), dtype=res.dtype)

        def combine_norm_runtime(self, res, block, inj):
            seen_tail_blocks.append(block.clone())
            return res, block

        def combine_runtime(self, res, block, inj):
            return res

    class _FakeAttn:
        sharded = None

        def __call__(self, mixed, *args, **kwargs):
            return mixed.clone()

    class _FakeMoe:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __call__(self, mixed, **kwargs):
            return torch.zeros_like(mixed)

    class _FakeCR:
        def start(self, x, dependencies=()):
            return x

        def finish(self, pending, dep):
            return pending

    tokens = 4
    emb = torch.zeros((tokens, 2560), dtype=torch.bfloat16)
    emb[:, 0] = 5.0
    emb[:, 1] = -3.0
    emb[:, 2] = 7.0

    def _make_runtime(end_tok: int):
        gdn = DeltaMetadata.allocate(1, torch.device("cpu"))
        gdn.query_start_loc.copy_(torch.tensor([0, end_tok], dtype=torch.int32))
        gdn.num_seqs.fill_(1)
        gdn.num_tokens.fill_(end_tok)
        qsa = QSAMetadata.allocate(tokens=tokens, batch=1, context=256, device=torch.device("cpu"))
        qsa.request_ids.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
        qsa.query_positions.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int32))
        qsa.query_start_loc.copy_(torch.tensor([0, end_tok], dtype=torch.int32))
        ple = SimpleNamespace(token_ids=torch.arange(tokens, dtype=torch.int64))
        inputs = SimpleNamespace(steering_scales=torch.tensor([0.0, 1.0], dtype=torch.float32))
        return SimpleNamespace(gdn=gdn, qsa=qsa, ple=ple, inputs=inputs, injection_errors=None, capture_metadata=None)

    def _make_decoder(*, pipelined: bool):
        dec = object.__new__(PreparedDecoder)
        dec.geometry = QWEN38_GEOMETRY
        dec._tiered_moe = None
        dec.weights = SimpleNamespace(steering=steering)
        dec.ple = SimpleNamespace(publish_lookahead=lambda *_: None, embedding_lookup=SimpleNamespace(publish=lambda *_: None))
        dec.embedding = lambda token_ids, num_rows: emb.clone()
        dec.embedding_injection = None
        dec.record_layout = None
        dec.context_capture = None
        dec.context_layers = ()
        dec.layer_outputs = None
        dec.layers = [(_FakeHC(), _FakeAttn(), _FakeHC(), _FakeMoe())]
        dec.reductions = ()
        dec.row_shard_dma = False
        dec.pipelined_prefill = pipelined
        dec.last_layer_single_row_tail = True
        dec._single_row_final_mixer = True
        dec.tokens = tokens
        dec.half_tokens = tokens // 2
        dec.pipelined_reductions = [(_FakeCR(), _FakeCR(), _FakeCR(), _FakeCR())] if pipelined else []
        dec._tail_reductions = (lambda x: x, lambda x, **kw: x)
        dec.final_mixer = _FakeHC()
        dec.sample = True
        dec.scoring = None
        dec.state = SimpleNamespace(finish_runtime=lambda rt, hidden, res: hidden)
        dec.lm_head = lambda x: x
        dec.sampler = None
        dec.completion_recorder = None
        return dec

    for pipelined in (False, True):
        seen_tail_blocks.clear()
        _make_decoder(pipelined=pipelined)(_make_runtime(end_tok=3))
        assert len(seen_tail_blocks) == 1
        assert seen_tail_blocks[0].shape == (1, 2560)
        assert torch.allclose(seen_tail_blocks[0][0, :2].float(), torch.zeros(2), atol=1e-3)
        assert float(seen_tail_blocks[0][0, 2]) == 7.0

        seen_tail_blocks.clear()
        _make_decoder(pipelined=pipelined)(_make_runtime(end_tok=2))
        assert len(seen_tail_blocks) == 1
        assert torch.equal(seen_tail_blocks[0][0], emb[1])


def test_prepared_decoder_has_combine_mix_steering_cpu():
    """Verify non-pipelined __call__ steers attention output before attn_hc.combine_mix_runtime."""
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata

    basis = torch.zeros((2, 2560), dtype=torch.float32)
    basis[0, 0] = 1.0
    basis[1, 1] = 1.0
    steering = SteeringSidecar(layers={0: LayerSteering(strength=1.0, basis=basis)}, sha256=b"\x00" * 32)
    seen_combine_mix: list[torch.Tensor] = []

    class _CombineMixHC:
        has_combine_mix = True
        has_combine_mix_mlp = False
        _triton_combine_norm_mlp = None

        def mix_runtime(self, res, norm):
            return res[:, :2560].clone(), torch.zeros((res.shape[0], 4), dtype=res.dtype)

        def combine_mix_runtime(self, res, block, inj):
            seen_combine_mix.append(block.clone())
            return res, block, inj

        def combine_runtime(self, res, block, inj):
            return res

    class _FakeAttn:
        sharded = None

        def __call__(self, mixed, *args, **kwargs):
            return mixed.clone()

    class _FakeMoe:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __call__(self, mixed, **kwargs):
            return torch.zeros_like(mixed)

    tokens = 4
    emb = torch.zeros((tokens, 2560), dtype=torch.bfloat16)
    emb[:, 0] = 8.0
    emb[:, 1] = -4.0
    emb[:, 2] = 6.0

    def _run(*, single_row_tail: bool, end_tok: int):
        seen_combine_mix.clear()
        dec = object.__new__(PreparedDecoder)
        dec.geometry = QWEN38_GEOMETRY
        dec._tiered_moe = None
        dec.weights = SimpleNamespace(steering=steering)
        dec.ple = SimpleNamespace(publish_lookahead=lambda *_: None, embedding_lookup=SimpleNamespace(publish=lambda *_: None))
        dec.embedding = lambda token_ids, num_rows: emb.clone()
        dec.embedding_injection = None
        dec.record_layout = None
        dec.context_capture = None
        dec.context_layers = ()
        dec.layer_outputs = None
        dec.layers = [(_CombineMixHC(), _FakeAttn(), _CombineMixHC(), _FakeMoe())]
        dec.reductions = ()
        dec.row_shard_dma = False
        dec.pipelined_prefill = False
        dec.last_layer_single_row_tail = single_row_tail
        dec._single_row_final_mixer = single_row_tail
        dec.tokens = tokens
        dec.half_tokens = 0
        dec.pipelined_reductions = []
        dec.final_mixer = _CombineMixHC()
        dec.sample = single_row_tail
        dec.scoring = None
        dec.state = SimpleNamespace(finish_runtime=lambda rt, hidden, res: hidden)
        dec.lm_head = lambda x: x
        dec.sampler = None
        dec.completion_recorder = None

        gdn = DeltaMetadata.allocate(1, torch.device("cpu"))
        gdn.query_start_loc.copy_(torch.tensor([0, end_tok], dtype=torch.int32))
        gdn.num_seqs.fill_(1)
        gdn.num_tokens.fill_(end_tok)
        qsa = QSAMetadata.allocate(tokens=tokens, batch=1, context=256, device=torch.device("cpu"))
        qsa.request_ids.copy_(torch.tensor([0, 1, 2, 0], dtype=torch.int32))
        qsa.query_positions.copy_(torch.arange(tokens, dtype=torch.int32))
        qsa.query_start_loc.copy_(torch.tensor([0, end_tok], dtype=torch.int32))
        ple = SimpleNamespace(token_ids=torch.arange(tokens, dtype=torch.int64))
        inputs = SimpleNamespace(steering_scales=torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32))
        rt = SimpleNamespace(gdn=gdn, qsa=qsa, ple=ple, inputs=inputs, injection_errors=None, capture_metadata=None)
        dec(rt)
        return seen_combine_mix[0]

    # Full-batch has_combine_mix=True: row0=0.0, row1=0.5, row2=1.0, row3=0.0
    blk = _run(single_row_tail=False, end_tok=4)
    assert blk.shape == (4, 2560)
    assert torch.equal(blk[0], emb[0])
    assert torch.allclose(blk[1, :2].float(), torch.tensor([4.0, -2.0]), atol=5e-2)
    assert float(blk[1, 2]) == 6.0
    assert torch.allclose(blk[2, :2].float(), torch.zeros(2), atol=1e-3)
    assert float(blk[2, 2]) == 6.0
    assert torch.equal(blk[3], emb[3])

    # Single-row tail with has_combine_mix=True: last_idx=2 (scale=1.0) and last_idx=0 (scale=0.0)
    blk_tail_1 = _run(single_row_tail=True, end_tok=3)
    assert blk_tail_1.shape == (1, 2560)
    assert torch.allclose(blk_tail_1[0, :2].float(), torch.zeros(2), atol=1e-3)
    assert float(blk_tail_1[0, 2]) == 6.0

    blk_tail_0 = _run(single_row_tail=True, end_tok=1)
    assert blk_tail_0.shape == (1, 2560)
    assert torch.equal(blk_tail_0[0], emb[0])


def test_prepared_decoder_row_shard_dma_steering_cpu():
    """Verify PR #145 _run_row_shard_dma steers layer 0, GDN, QSA (has_row_gather=True & False), and DMA tail (1.0 & 0.0)."""
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata

    basis = torch.zeros((2, 2560), dtype=torch.float32)
    basis[0, 0] = 1.0
    basis[1, 1] = 1.0
    num_layers = 9  # 0: GDN unsharded, 1..2: GDN, 3: QSA row_gather=True, 4..6: GDN, 7: QSA row_gather=False, 8: DMA tail
    steering = SteeringSidecar(
        layers={i: LayerSteering(strength=1.0, basis=basis) for i in range(num_layers)},
        sha256=b"\x00" * 32,
    )
    seen_by_layer: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_layers)}
    qsa_branch_hits = {"row_gather": 0, "direct": 0}

    class _LayerHC:
        def __init__(self, layer_idx: int, *, record: bool = False):
            self.layer_idx = layer_idx
            self.record = record

        def mix_runtime(self, res, norm):
            return res[:, :2560].clone(), torch.zeros((res.shape[0], 4), dtype=res.dtype)

        def combine_norm_runtime(self, res, block, inj):
            if self.record:
                seen_by_layer[self.layer_idx].append(block.clone())
            return res, block

        def combine_runtime(self, res, block, inj):
            return res

    class _FakeGDN:
        sharded = None

        def __call__(self, mixed, **kwargs):
            return mixed.clone()

        def project_input_runtime(self, x):
            return (x.clone(), None, None, None, None, None)

        def finish_sequence_runtime(self, *args, **kwargs):
            return args[0].clone()

    class _FakeQSARowGather:
        sharded = SimpleNamespace(mode="row")

        def pre_gather_runtime(self, mixed, qsa_meta):
            return SimpleNamespace(send=mixed.clone())

        def gather_row_runtime(self, stage, *, gather_dependencies=()):
            qsa_branch_hits["row_gather"] += 1
            return stage.send

        def attend_project_runtime(self, stage, gathered):
            return gathered.clone()

    class _FakeQSADirect:
        sharded = None

        def __call__(self, mixed, qsa_meta):
            qsa_branch_hits["direct"] += 1
            return mixed.clone()

    class _FakeMoe:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __call__(self, mixed, **kwargs):
            return torch.zeros_like(mixed)

        def route_shard_runtime(self, mixed_shard):
            st = mixed_shard.shape[0]
            return (
                torch.zeros((st, 10), dtype=torch.int32),
                torch.zeros((st, 10), dtype=torch.float32),
                torch.zeros((st, 1), dtype=mixed_shard.dtype),
            )

        def run_gathered_runtime(self, mixed_full, route_ids, route_weights, gate_full):
            return torch.zeros_like(mixed_full)

    class _PassCR:
        def start(self, x, dependencies=()):
            return x

        def finish(self, pending, dep):
            return pending

    class _ShardReduceCR:
        def __init__(self, rows: torch.Tensor):
            self.rows = rows

        def start(self, x, dependencies=()):
            return x

        def finish(self, pending, dep):
            return torch.index_select(pending, 0, self.rows)

    class _GatherCR:
        def __init__(self, repeat: int):
            self.repeat = repeat

        def start(self, x, dependencies=()):
            return x

        def finish(self, pending, dep):
            return pending.repeat(self.repeat, 1)

    # 8 tokens = 2 halves of 4; rank 1 owns shard_rows_a=[2,3] and shard_rows_b=[6,7].
    # Asymmetric per-token scales via request_ids=[0, 1, 2, 3, 1, 0, 3, 2]
    # with scales=[0.0, 0.25, 0.75, 1.0]:
    #   global 0: 0.0, global 1: 0.25, global 2: 0.75, global 3: 1.0
    #   global 4: 0.25, global 5: 0.0, global 6: 1.0,  global 7: 0.75
    # So on rank 1:
    #   shard_rows_a=[2, 3] -> scales [0.75, 1.0]
    #   shard_rows_b=[6, 7] -> scales [1.0, 0.75]
    tokens = 8
    half = 4
    st = 2
    emb = torch.zeros((tokens, 2560), dtype=torch.bfloat16)
    emb[:, 0] = 8.0
    emb[:, 1] = -4.0
    emb[:, 2] = 2.0

    def _run_dma(end_tok: int):
        for v in seen_by_layer.values():
            v.clear()
        qsa_branch_hits["row_gather"] = 0
        qsa_branch_hits["direct"] = 0

        dec = object.__new__(PreparedDecoder)
        dec.geometry = QWEN38_GEOMETRY
        dec._tiered_moe = None
        dec.weights = SimpleNamespace(steering=steering)
        dec.ple = SimpleNamespace(
            publish_lookahead=lambda *_: None,
            embedding_lookup=SimpleNamespace(publish=lambda *_: None),
            add_to_residual=lambda res, *_: (res, None),
        )
        dec.embedding = lambda token_ids, num_rows: emb.clone()
        dec.embedding_injection = None
        dec.record_layout = None
        dec.context_capture = None
        dec.context_layers = ()
        dec.sharded_context_layers = ()
        dec.context_capture_reduce = None
        dec.layer_outputs = None
        dec.row_shard_dma = True
        dec.pipelined_prefill = True
        dec.last_layer_single_row_tail = True
        dec._single_row_final_mixer = True
        dec._single_row_residual = True
        dec.tokens = tokens
        dec.half_tokens = half
        dec.shard_tokens = st
        dec.shard_offset_a = torch.tensor([2], dtype=torch.int64)
        dec.shard_offset_b = torch.tensor([6], dtype=torch.int64)
        dec.shard_rows_a = torch.tensor([2, 3], dtype=torch.int64)
        dec.shard_rows_b = torch.tensor([6, 7], dtype=torch.int64)
        dec._tail_pack_cols = 2560 + 10240 + 32
        dec._tail_reductions = (lambda x, dependencies=(): x, lambda x, **kw: x)
        dec.final_res_gather_a = dec.final_res_gather_b = None
        dec.final_row_reduce = None
        dec.final_mixer = _LayerHC(num_layers - 1)
        dec.sample = True
        dec.scoring = None
        dec.state = SimpleNamespace(finish_runtime=lambda rt, hidden, res: hidden)
        dec.lm_head = lambda x: x
        dec.sampler = None
        dec.completion_recorder = None

        layers = []
        for idx in range(num_layers):
            if idx == 3:
                attn = _FakeQSARowGather()
            elif idx == 7 or idx == num_layers - 1:
                attn = _FakeQSADirect()
            else:
                attn = _FakeGDN()
            layers.append((_LayerHC(idx, record=True), attn, _LayerHC(idx), _FakeMoe()))
        dec.layers = layers

        local_idx = torch.tensor([2, 3], dtype=torch.int64)
        dec.pipelined_reductions = [(_PassCR(), _PassCR(), _PassCR(), _PassCR())] + [
            (_GatherCR(2), _GatherCR(2), _ShardReduceCR(local_idx), _ShardReduceCR(local_idx),
             _GatherCR(2), _GatherCR(2), _ShardReduceCR(local_idx), _ShardReduceCR(local_idx))
            for _ in range(1, num_layers)
        ]

        gdn = DeltaMetadata.allocate(1, torch.device("cpu"))
        gdn.query_start_loc.copy_(torch.tensor([0, end_tok], dtype=torch.int32))
        gdn.num_seqs.fill_(1)
        gdn.num_tokens.fill_(end_tok)
        qsa = QSAMetadata.allocate(tokens=tokens, batch=1, context=256, device=torch.device("cpu"))
        qsa.request_ids.copy_(torch.tensor([0, 1, 2, 3, 1, 0, 3, 2], dtype=torch.int32))
        qsa.query_positions.copy_(torch.arange(tokens, dtype=torch.int32))
        qsa.query_start_loc.copy_(torch.tensor([0, end_tok], dtype=torch.int32))
        ple = SimpleNamespace(token_ids=torch.arange(tokens, dtype=torch.int64))
        inputs = SimpleNamespace(steering_scales=torch.tensor([0.0, 0.25, 0.75, 1.0], dtype=torch.float32))
        rt = SimpleNamespace(gdn=gdn, qsa=qsa, ple=ple, inputs=inputs, injection_errors=None, capture_metadata=None)
        dec(rt)

    # Run 1: end_tok=7 -> last_idx=6 (scale=1.0)
    _run_dma(end_tok=7)
    assert qsa_branch_hits["row_gather"] == 2  # layer 3 half A + half B
    assert qsa_branch_hits["direct"] >= 2      # layer 7 half A + half B (+ layer 8 tail)

    # Layer 0 (unsharded): check asymmetric scales [0.0, 0.25, 0.75, 1.0] and [0.25, 0.0, 1.0, 0.75]
    l0_a, l0_b = seen_by_layer[0]
    assert torch.equal(l0_a[0], emb[0])
    assert torch.allclose(l0_a[1, :2].float(), torch.tensor([6.0, -3.0]), atol=5e-2)
    assert torch.allclose(l0_a[2, :2].float(), torch.tensor([2.0, -1.0]), atol=5e-2)
    assert torch.allclose(l0_a[3, :2].float(), torch.zeros(2), atol=1e-3)
    assert torch.equal(l0_b[1], emb[5])
    assert torch.allclose(l0_b[2, :2].float(), torch.zeros(2), atol=1e-3)

    # Verify GDN (layer 1), QSA has_row_gather=True (layer 3), and QSA has_row_gather=False (layer 7)
    # ALL receive exact asymmetric shard scales: shard_rows_a=[2,3]->[0.75, 1.0], shard_rows_b=[6,7]->[1.0, 0.75]
    for layer_idx in (1, 3, 7):
        la, lb = seen_by_layer[layer_idx]
        assert la.shape == (2, 2560) and lb.shape == (2, 2560)
        assert torch.allclose(la[0, :2].float(), torch.tensor([2.0, -1.0]), atol=5e-2)
        assert float(la[0, 2]) == 2.0
        assert torch.allclose(la[1, :2].float(), torch.zeros(2), atol=1e-3)
        assert float(la[1, 2]) == 2.0
        assert torch.allclose(lb[0, :2].float(), torch.zeros(2), atol=1e-3)
        assert float(lb[0, 2]) == 2.0
        assert torch.allclose(lb[1, :2].float(), torch.tensor([2.0, -1.0]), atol=5e-2)
        assert float(lb[1, 2]) == 2.0

    # Layer 8 DMA tail at last_idx=6 (scale=1.0 -> fully steered)
    assert len(seen_by_layer[8]) == 1
    assert torch.allclose(seen_by_layer[8][0][0, :2].float(), torch.zeros(2), atol=1e-3)
    assert float(seen_by_layer[8][0][0, 2]) == 2.0

    # Run 2: end_tok=6 -> last_idx=5 (req 0 -> scale=0.0 -> bit-exact passthrough on DMA tail!)
    _run_dma(end_tok=6)
    assert len(seen_by_layer[8]) == 1
    assert torch.equal(seen_by_layer[8][0][0], emb[5])
