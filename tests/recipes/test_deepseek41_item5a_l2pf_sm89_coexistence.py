# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for DeepSeek-V4.1 draft L2 prefetch, SM89 gates, and staged coexistence."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from ignition.parameters import ParameterContext


def _sm89_gpus(count: int = 8):
    from ignition import planning

    return tuple(
        planning.Gpu(i, "NVIDIA GeForce RTX 4090 D", f"GPU-{i}", 1 << 30, 1 << 30, (8, 9))
        for i in range(count)
    )


def _live_roce_runtime(*, world_size=4, rank=0, device="cpu"):
    import threading

    from ignition.components import roce
    from ignition.components.roce._proxy import Layout
    from ignition.components.roce.roce_oneshot import default_pipe_threshold

    rt = object.__new__(roce.AllReduce)
    rt.world_size = world_size
    rt.rank = rank
    rt.rail_count = 2
    rt.max_size = 2 * 1024 * 1024
    rt._slot_bytes = rt.max_size
    rt.pipe_bytes = 16 * 1024 * 1024
    rt.ring = False
    rt.ring_open = False
    rt.ring_rs_ag = False
    rt.ring_rsag_allreduce = False
    rt._pipe_threshold_explicit = False
    try:
        rt.pipe_threshold = default_pipe_threshold(world_size, ring=False, ring_open=False)
    except TypeError:
        rt.pipe_threshold = default_pipe_threshold(world_size)
    rt.device = torch.device(device)
    rt._closed = False
    rt._proxy = object()
    rt._lock = threading.Lock()
    rt._layout = Layout(world_size, rt.max_size, rt.pipe_bytes, 0)
    rt._blocks = 8
    rt._counter_classes = rt._blocks.bit_length()
    rt.spin_limit = 20_000_000
    rt._recv_base = 0x10000
    rt._flag_base = 0x20000
    rt._send_base = 0x30000
    rt._ctrl_base = 0x40000
    rt._epoch_address = 0x1FF0
    rt._poison_address = 0x1FF8
    rt._oneshot_ready_address = 0x2000
    return rt


def _tensor_ids(tensors):
    return tuple(id(t) for t in tensors)


def _fake_linear_prefetch_weight(device):
    values = torch.empty((8, 32), dtype=torch.uint8, device=device)
    scale_mma = torch.empty((64,), dtype=torch.uint8, device=device)
    return SimpleNamespace(weight=SimpleNamespace(values=values, scale_mma=scale_mma))


def _fake_collect_prefetch(candidates, *, device, max_count=3):
    dev = torch.device(device)
    out = []
    seen = set()
    for tensor in candidates:
        if not isinstance(tensor, torch.Tensor) or tensor.device != dev:
            continue
        if not tensor.is_contiguous():
            continue
        key = id(tensor)
        if key in seen:
            continue
        seen.add(key)
        out.append(tensor)
        if len(out) >= max_count:
            break
    return tuple(out)


# ---------------------------------------------------------------------------
# 1. SM121 RoCE TP3/TP4 policy and draft L2 prefetch wiring
# ---------------------------------------------------------------------------


def test_sm121_roce_tp3_and_tp4_policy_prefetch_flags():
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    pol4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=4096,
        dspark=True,
        is_sm121=True,
        is_roce=True,
    )
    assert pol4.decode.roce_l2_prefetch is True
    assert pol4.decode.cute_megakernel_draft is True
    assert pol4.decode.cute_megakernel_target is False

    pol3 = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=4096,
        dspark=True,
        is_sm121=True,
        is_roce=True,
    )
    assert pol3.decode.roce_l2_prefetch is True
    assert pol3.decode.cute_megakernel_target is True
    assert pol3.decode.cute_megakernel_draft is True


def test_draft_prepared_layer_binds_qkv_qb_and_router_shared_prefetch(monkeypatch):
    from b12x.norm import mhc as split_lagged

    from hyperflare_recipes.components import mhc_overlap
    from hyperflare_recipes.recipes.deepseek41 import decoder
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    monkeypatch.setattr(
        split_lagged,
        "supports_split_lagged",
        lambda device, max_tokens, hidden, dtype: 1 <= int(max_tokens) <= 128,
    )
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(
        decoder,
        "_runtime_accepts",
        lambda rt, t: 0 < t.numel() * t.element_size() <= max(rt.max_size, rt.pipe_bytes),
    )
    monkeypatch.setattr(
        decoder.PreparedDS41Mxfp4Megakernel,
        "fits",
        staticmethod(lambda *a, **kw: False),
    )

    class Component:
        plan = object()

        def functional(self, **kwargs):
            return self

    for name in (
        "PreparedMHC",
        "PreparedAttention",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedRoutedExperts",
        "PreparedMLP",
        "PreparedMHCPost",
        "ConcurrentSharedExpert",
        "PreparedEngram",
    ):
        monkeypatch.setattr(decoder, name, lambda *a, **kw: Component())
    monkeypatch.setattr(decoder, "SplitLaggedMHC", lambda *a, **kw: Component())
    monkeypatch.setattr(decoder, "PreparedAllReduce", lambda *a, **kw: Component())

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    tokens, hidden = 4, 5120
    qkv_weight = _fake_linear_prefetch_weight("cpu")
    qb_weight = _fake_linear_prefetch_weight("cpu")
    router_weight = _fake_linear_prefetch_weight("cpu")
    shared_weight = _fake_linear_prefetch_weight("cpu")
    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    residual = {
        "hc_attn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_attn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_attn_base": torch.zeros((24,), dtype=torch.float32),
        "attn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "hc_ffn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_ffn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_ffn_base": torch.zeros((24,), dtype=torch.float32),
        "ffn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }
    weights = SimpleNamespace(
        engram=None,
        attention={"qkv_a": qkv_weight, "q_b": qb_weight},
        residual=residual,
        experts=SimpleNamespace(
            vision_correction=None,
            router=router_weight,
            correction=None,
            experts=None,
            shared=SimpleNamespace(gate_up=shared_weight),
        ),
    )
    policy = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=4096,
        dspark=True,
        is_sm121=True,
        is_roce=True,
    )
    runtime = _live_roce_runtime(world_size=4, rank=0, device="cpu")
    scratch = decoder.Scratch.allocate(tokens, 1, 4, "cpu")
    layer = decoder.PreparedLayer(
        3,
        weights,
        None,
        scratch,
        SimpleNamespace(token_ids=torch.zeros(tokens, dtype=torch.int64)),
        SimpleNamespace(config=SimpleNamespace(text=text)),
        None,
        shard=SimpleNamespace(world_size=4),
        mode="draft",
        runtime=runtime,
        coordinator=None,
        session=object(),
        name="draft.layer3",
        workspace=FakeArena(),
        carry=True,
        defer_post=True,
        policy=policy,
    )

    assert layer.attn_fused_mhc is not None
    assert layer.ffn_fused_mhc is not None
    assert layer.attn_fused_mhc.has_l2_prefetch is True
    assert layer.ffn_fused_mhc.has_l2_prefetch is True
    assert _tensor_ids(layer.attn_fused_mhc.prefetch_tensors) == _tensor_ids((
        qkv_weight.weight.values,
        qkv_weight.weight.scale_mma,
        qb_weight.weight.values,
    ))
    assert _tensor_ids(layer.ffn_fused_mhc.prefetch_tensors) == _tensor_ids((
        router_weight.weight.values,
        shared_weight.weight.values,
        shared_weight.weight.scale_mma,
    ))

    fused = layer.ffn_fused_mhc
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    pre_mix = torch.zeros((tokens, 4), dtype=torch.float32)

    def _traced(x_in, res_in, post_in, comb_in, pre_in):
        return fused(x_in, res_in, post_in, comb_in, pre_mix=pre_in)

    gm = make_fx(
        _traced,
        tracing_mode="fake",
        _allow_non_fake_inputs=True,
        _disable_torch_fn_metadata_mode=True,
    )(x, res, post, comb, pre_mix)
    schema = torch.ops.flare.cluster_mhc_allreduce_post_y_norm.default._schema
    mutated = {arg.name for arg in schema.arguments if arg.alias_info and arg.alias_info.is_write}
    assert not (mutated & {"pf0", "pf1", "pf2"})
    assert {"pf0", "pf1", "pf2"} <= {arg.name for arg in schema.arguments}
    op_names = [
        n.target._schema.name
        for n in gm.graph.nodes
        if n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload)
    ]
    assert "flare::cluster_mhc_allreduce_post_y_norm" in op_names


def _build_prepared_attention(monkeypatch, *, mode, tokens, capability, real_tasks=False):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import _l2_prefetch_cute as l2pf
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention
    from hyperflare_recipes.recipes.deepseek41 import config as ds_config
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
    monkeypatch.setattr(ds_attention.sm103_projection, "is_sm103", lambda _device: False)
    monkeypatch.setattr(ds_attention.mla_norm_mxfp8, "is_supported", lambda _device: False)
    monkeypatch.setattr(ds_attention, "supports_fused_mxfp8_wo", lambda: False)
    monkeypatch.setattr(ds_attention, "supports_prefill_mg_mxfp8_inv_rope_out", lambda: False)
    monkeypatch.setattr(ds_attention, "supports_wo_prequantized_out", lambda: False)
    monkeypatch.setattr(ds_attention, "supports_prefill_mg_q_angles", lambda: False)
    monkeypatch.setattr(ds_attention, "_mla_norm_supports_swa_mxfp8", lambda: False)
    monkeypatch.setattr(ds_attention, "supports_split_swa_h24", lambda: False)

    class StubOp:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace(handle=0)
            self.args = args
            self.kwargs = kwargs

        def functional(self, *args, **kwargs):
            return self

    monkeypatch.setattr(ds_attention, "UnquantizedProjection", StubOp)
    monkeypatch.setattr(ds_attention, "PreparedCompressedCacheWriter", StubOp)
    monkeypatch.setattr(ds_attention, "PreparedRMSNorm", StubOp)
    monkeypatch.setattr(ds_attention, "PreparedCompressedMLA", StubOp)
    monkeypatch.setattr(ds_attention, "PreparedGroupedOutputProjection", StubOp)

    reg_calls = []

    monkeypatch.setattr(l2pf, "collect_prefetch_tensors", _fake_collect_prefetch)
    monkeypatch.setattr(l2pf, "register_finalizer", lambda *args, **kwargs: None)
    if real_tasks:
        monkeypatch.setattr(side_streams, "side_stream", lambda *a, **kw: SimpleNamespace(cuda_stream=91))
        monkeypatch.setattr(side_streams, "_TASKS", {})
        monkeypatch.setattr(side_streams, "_EVENTS", {})
        monkeypatch.setattr(side_streams, "_PENDING_WORK", {})
        from hyperflare_recipes.components.side_streams import Task as SideTask

        def recording_register(run, purpose, device, **kwargs):
            reg_calls.append((purpose, device, kwargs))
            return SideTask(run, purpose, device, **kwargs)

        monkeypatch.setattr(side_streams, "register", recording_register)
    else:
        def fake_register(run, purpose, device, **kwargs):
            reg_calls.append((purpose, device, kwargs))
            return SimpleNamespace(purpose=purpose, low_priority=kwargs.get("low_priority", False))

        monkeypatch.setattr(side_streams, "register", fake_register)

    policy = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=4096,
        dspark=True,
        is_sm121=True,
        is_roce=True,
    )
    assert policy.decode.roce_l2_prefetch is True
    world = 4
    heads = 64 // world
    device = torch.device("cuda", 0)
    config = ds_config.ModelConfig(
        {
            **ds_config.TEXT_GEOMETRY,
            **ds_config.QUALIFIED_ENCODER_SCHEDULE,
            "rms_norm_eps": 1e-20,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "rope_theta": 10000.0,
            "compress_rope_theta": 10000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 40.0,
            },
        },
        {},
        draft_override=ds_config.DSparkConfig(1, 8, 0, (0,), 256, 256, 3),
    )
    with FakeTensorMode():
        wo_a = SimpleNamespace(
            values=torch.empty((8, 32), dtype=torch.float8_e4m3fn, device=device),
            scale_mma=torch.empty((64,), dtype=torch.uint8, device=device),
        )
        wo_b = SimpleNamespace(
            values=torch.empty((8, 32), dtype=torch.uint8, device=device),
            scale_mma=torch.empty((64,), dtype=torch.uint8, device=device),
        )
        output_weight = SimpleNamespace(
            wo_a=wo_a,
            wo_b=wo_b,
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
        )
        weights = {
            "qkv_a": torch.zeros((1792, 5120), dtype=torch.bfloat16, device=device),
            "q_b": torch.zeros((heads * 512, 1280), dtype=torch.bfloat16, device=device),
            "output": output_weight,
            "q_norm": torch.ones((1280,), dtype=torch.bfloat16, device=device),
            "kv_norm": torch.ones((512,), dtype=torch.bfloat16, device=device),
            "sink": torch.zeros((heads,), dtype=torch.float32, device=device),
        }
        pool = ContinuationPool.allocate(
            config, tokens + 1, 8, device, dspark=mode == "draft"
        )
        metadata = Metadata.allocate(tokens, tokens, 2, device, max_query_tokens=1)
        scratch = ds_attention.AttentionScratch.allocate(tokens, world, device)
        source = torch.zeros((tokens, 5120), dtype=torch.bfloat16, device=device)
        rotary = ds_attention.Rotary(config, device)
        attention = ds_attention.PreparedAttention(
            0,
            weights,
            source,
            scratch,
            metadata,
            pool,
            rotary,
            mode=mode,
            world=world,
            session=object(),
            name=f"{mode}.attn",
            workspace=None,
            policy=policy,
        )
        expected_wo = l2pf.extract_wo_prefetch_tensors(output_weight)
    return attention, expected_wo, reg_calls


def test_draft_prepared_attention_wo_l2_prefetch_budget_and_sm89_guard(monkeypatch):
    draft, expected_wo, reg_calls = _build_prepared_attention(
        monkeypatch, mode="draft", tokens=4, capability=(12, 1)
    )
    pf = draft.wo_l2_prefetch
    assert pf is not None
    assert pf.max_ns == 8_000
    assert pf.purpose == "ds41-l2-prefetch"
    assert pf.low_priority is True
    assert _tensor_ids(pf.tensors) == _tensor_ids(expected_wo)
    assert reg_calls and reg_calls[0][0] == "ds41-l2-prefetch"
    assert reg_calls[0][2]["low_priority"] is True

    decode, decode_wo, _ = _build_prepared_attention(
        monkeypatch, mode="decode", tokens=4, capability=(12, 1)
    )
    assert decode.wo_l2_prefetch is not None
    assert decode.wo_l2_prefetch.max_ns == 10_000
    assert _tensor_ids(decode.wo_l2_prefetch.tensors) == _tensor_ids(decode_wo)

    large, _, _ = _build_prepared_attention(
        monkeypatch, mode="draft", tokens=32, capability=(12, 1)
    )
    assert large.wo_l2_prefetch is None

    sm89, _, _ = _build_prepared_attention(
        monkeypatch, mode="draft", tokens=4, capability=(8, 9)
    )
    assert sm89.policy.decode.roce_l2_prefetch is True
    assert sm89.wo_l2_prefetch is None


def _exercise_prepared_draft(monkeypatch, *, head_kind, capability, expect_l2pf):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import _l2_prefetch_cute as l2pf
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.recipes.deepseek41 import dspark
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
    monkeypatch.setattr(l2pf, "collect_prefetch_tensors", _fake_collect_prefetch)
    monkeypatch.setattr(l2pf, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(side_streams, "side_stream", lambda *a, **kw: SimpleNamespace(cuda_stream=91))
    monkeypatch.setattr(side_streams, "_TASKS", {})
    monkeypatch.setattr(side_streams, "_EVENTS", {})
    monkeypatch.setattr(side_streams, "_PENDING_WORK", {})

    class SpyTask(side_streams.Task):
        instances = []

        def __init__(self, run, purpose, device, **kwargs):
            super().__init__(run, purpose, device, **kwargs)
            self.launch_calls = []
            self.join_calls = []
            SpyTask.instances.append(self)

        def launch(self, anchor, inputs, outputs):
            label = task_labels.get(id(self))
            events.append("launch:" + label if label else "launch")
            self.launch_calls.append((anchor, tuple(inputs), tuple(outputs)))
            return super().launch(anchor, inputs, outputs)

        def join(self, dependency, inputs, outputs):
            label = task_labels.get(id(self))
            events.append("join:" + label if label else "join")
            self.join_calls.append((dependency, tuple(inputs), tuple(outputs)))
            return super().join(dependency, inputs, outputs)

    monkeypatch.setattr(
        side_streams,
        "register",
        lambda run, purpose, device, **kwargs: SpyTask(run, purpose, device, **kwargs),
    )

    events = []
    task_labels = {}
    built_layers = []

    class FakeFused:
        _is_roce = True

        def __init__(self):
            self.prefetch_tensors = ()
            self.set_calls = []

        def set_l2_prefetch_tensors(self, tensors):
            self.set_calls.append(tuple(tensors))
            self.prefetch_tensors = tuple(tensors)
            return True

    class FakeLayer:
        def __init__(self, idx, *args, **kwargs):
            self.idx = idx
            self.mode = kwargs.get("mode")
            self.ffn_fused_mhc = FakeFused() if idx == 2 else None
            built_layers.append(self)

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            events.append(f"layer{self.idx}")
            return ((incoming[0] + 1).bfloat16(),), pre_mix, None, selection

    class FakeEmbedding:
        def __init__(self, weight, token_ids, out, *, num_rows, session, name):
            self.weight = weight

        def functional(self, *, session, dynamic_inputs):
            return self

        def __call__(self, *, token_ids, num_rows):
            events.append("embed")
            return self.weight[token_ids]

    class FakeWindowMetadata:
        def __init__(self, metadata, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, metadata, emit_pre_mix=False):
            return "indices"

    class FakeHead:
        def __init__(self, source, weight, local_out, out, **kwargs):
            self.weight = weight
            self.out_shape = tuple(local_out.shape)

        def functional(self, *, session):
            return self

        def __call__(self, hidden):
            events.append("head")
            return torch.zeros(self.out_shape, dtype=torch.bfloat16, device=hidden.device)

    def fake_collapse(residual, pre_mix, weight, eps, **kwargs):
        events.append("collapse")
        flat = residual[:, 0, :]
        return torch.zeros_like(flat), torch.zeros_like(flat)

    monkeypatch.setattr(dspark, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(dspark, "Rotary", lambda cfg, dev: "rotary")
    monkeypatch.setattr(dspark, "AttentionIndices", FakeWindowMetadata)
    monkeypatch.setattr(dspark, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(dspark, "_link_fused_mhc_layers", lambda layers: None)
    monkeypatch.setattr(dspark, "_link_cute_megakernel_post_norm_layers", lambda layers: None)
    monkeypatch.setattr(dspark, "PreparedVocabularyProjection", FakeHead)
    monkeypatch.setattr(dspark, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(dspark, "mma_pad_layouts", lambda *a, **kw: ())
    monkeypatch.setattr(dspark, "persistent_mma_pads", lambda *a, **kw: None)
    monkeypatch.setattr(dspark, "resolve_split_swa_h24", lambda **kw: False)
    monkeypatch.setattr(dspark, "collapse_rmsnorm", fake_collapse)
    monkeypatch.setattr(
        dspark,
        "initial_mix",
        lambda rows, device, functional=False: torch.zeros(
            (rows, 4), dtype=torch.float32, device=device
        ),
    )

    policy = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=4096,
        dspark=True,
        is_sm121=True,
        is_roce=True,
    )
    tokens, hidden, vocab, rows = 4, 64, 16, 1
    device = torch.device("cuda", 0)
    with FakeTensorMode():
        if head_kind == "bf16":
            head_weight = torch.zeros((vocab, hidden), dtype=torch.bfloat16, device=device)
        elif head_kind == "mxfp8":
            from b12x.gemm.blockscaled import MXFP8LinearWeight

            head_weight = MXFP8LinearWeight(
                weight=SimpleNamespace(
                    values=torch.empty((vocab, hidden), dtype=torch.float8_e4m3fn, device=device),
                    scale_mma=torch.empty((64,), dtype=torch.uint8, device=device),
                ),
                out_features=vocab,
                in_features=hidden,
                padded_in_features=hidden,
            )
        elif head_kind == "nvfp4":
            from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight

            head_weight = NVFP4LinearWeight(
                values=torch.empty((vocab, hidden // 2), dtype=torch.uint8, device=device),
                scale_mma=torch.empty((64,), dtype=torch.uint8, device=device),
                global_scale=torch.ones((1,), dtype=torch.float32, device=device),
                global_scale_kind="multiplier",
                in_features=hidden,
                out_features=vocab,
                activation_global_scale=torch.ones((1,), dtype=torch.float32, device=device),
            )
        else:
            raise AssertionError(head_kind)

        first_qkv = _fake_linear_prefetch_weight(device)
        first_qb = _fake_linear_prefetch_weight(device)
        shared_gate_up = _fake_linear_prefetch_weight(device)
        draft_layers = [
            SimpleNamespace(attention={"qkv_a": first_qkv, "q_b": first_qb}),
            SimpleNamespace(),
            SimpleNamespace(
                experts=SimpleNamespace(
                    shared=SimpleNamespace(gate_up=shared_gate_up)
                )
            ),
        ]
        weights = SimpleNamespace(
            embedding=torch.zeros((vocab, hidden), dtype=torch.bfloat16, device=device),
            head=None,
            shard=SimpleNamespace(rank=0, world_size=4),
            config=SimpleNamespace(text={"rms_norm_eps": 1e-5}),
            draft=SimpleNamespace(
                layers=draft_layers,
                draft_head=head_weight,
                norm=torch.ones((hidden,), dtype=torch.bfloat16, device=device),
            ),
        )
        scratch = SimpleNamespace(
            embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
            hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
            local_logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16, device=device),
            logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16, device=device),
        )
        metadata = SimpleNamespace(
            starts=torch.zeros((rows,), dtype=torch.int64, device=device),
            positions=torch.zeros((tokens,), dtype=torch.int64, device=device),
            token_ids=torch.zeros((tokens,), dtype=torch.int64, device=device),
            live_counts=torch.ones((rows,), dtype=torch.int32, device=device),
            max_query_tokens=tokens,
            sample_indices=torch.arange(tokens, dtype=torch.int64, device=device),
        )
        draft = dspark.PreparedDraft(
            weights,
            scratch,
            metadata,
            pool=None,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=object(),
            name="draft",
            workspace=None,
            policy=policy,
        )
        head_t = l2pf.extract_linear_prefetch_tensors(head_weight)
        qkv_t = l2pf.extract_linear_prefetch_tensors(first_qkv)
        qb_t = l2pf.extract_linear_prefetch_tensors(first_qb)
        shared_t = l2pf.extract_linear_prefetch_tensors(shared_gate_up)
        last_fused = built_layers[-1].ffn_fused_mhc

        draft.glue_pass2 = False
        if not expect_l2pf:
            assert draft.entry_l2_prefetch is None
            assert draft.head_l2_prefetch is None
            assert last_fused.prefetch_tensors == ()
            assert last_fused.set_calls == []
            assert SpyTask.instances == []
            logits, _, features = draft(metadata)
            assert logits.shape == (tokens, vocab)
            assert features["head_hidden"].shape == (rows, tokens, hidden)
            draft.close()
            return

        assert len(last_fused.set_calls) == 1
        assert _tensor_ids(last_fused.set_calls[0]) == _tensor_ids(
            (*head_t[:2], *shared_t[:1])
        )
        assert _tensor_ids(last_fused.prefetch_tensors) == _tensor_ids(
            (*head_t[:2], *shared_t[:1])
        )
        assert head_t and len(head_t) == (1 if head_kind == "bf16" else 2)

        entry_pf = draft.entry_l2_prefetch
        head_pf = draft.head_l2_prefetch
        assert entry_pf is not None and head_pf is not None
        assert entry_pf.max_ns == 8_000 and head_pf.max_ns == 8_000
        assert entry_pf.purpose == "ds41-l2-prefetch"
        assert head_pf.purpose == "ds41-l2-prefetch"
        assert entry_pf.low_priority is True and head_pf.low_priority is True
        assert _tensor_ids(entry_pf.tensors) == _tensor_ids((*qkv_t[:2], *qb_t[:1]))
        assert _tensor_ids(head_pf.tensors) == _tensor_ids(head_t)
        assert len(SpyTask.instances) == 2
        task_labels[id(entry_pf.task)] = "entry"
        task_labels[id(head_pf.task)] = "head"

        logits, _, features = draft(metadata)
        assert logits.shape == (tokens, vocab)
        assert features["head_hidden"].shape == (rows, tokens, hidden)
        assert entry_pf.task.launch_calls and entry_pf.task.join_calls
        assert head_pf.task.launch_calls and head_pf.task.join_calls
        assert _tensor_ids(entry_pf.task.launch_calls[0][1]) == _tensor_ids(entry_pf.tensors)
        assert _tensor_ids(entry_pf.task.join_calls[0][1]) == _tensor_ids(entry_pf.tensors)
        assert _tensor_ids(head_pf.task.launch_calls[0][1]) == _tensor_ids(head_pf.tensors)
        assert _tensor_ids(head_pf.task.join_calls[0][1]) == _tensor_ids(head_pf.tensors)
        assert all(isinstance(t, torch.Tensor) for t in entry_pf.tensors)
        assert all(isinstance(t, torch.Tensor) for t in head_pf.tensors)
        assert events.index("embed") < events.index("launch:entry")
        assert events.index("join:entry") < events.index("layer0")
        assert events.index("layer2") < events.index("launch:head")
        assert events.index("launch:head") < events.index("collapse")
        assert events.index("collapse") < events.index("join:head") < events.index("head")
        assert all(
            isinstance(arg, torch.Tensor)
            for call in entry_pf.task.launch_calls + head_pf.task.launch_calls
            for arg in call[1]
        )
        draft.close()


@pytest.mark.parametrize("head_kind", ["bf16", "mxfp8", "nvfp4"])
def test_prepared_draft_draft_head_and_layer_l2_prefetch_on_sm121(monkeypatch, head_kind):
    _exercise_prepared_draft(
        monkeypatch, head_kind=head_kind, capability=(12, 1), expect_l2pf=True
    )


@pytest.mark.parametrize("head_kind", ["bf16", "mxfp8", "nvfp4"])
def test_prepared_draft_l2_prefetch_disabled_on_sm89(monkeypatch, head_kind):
    _exercise_prepared_draft(
        monkeypatch, head_kind=head_kind, capability=(8, 9), expect_l2pf=False
    )


def test_side_stream_task_launch_join_trace_prefetched_weight_inputs(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import side_streams

    monkeypatch.setattr(
        side_streams, "side_stream", lambda *a, **kw: SimpleNamespace(cuda_stream=91)
    )
    monkeypatch.setattr(side_streams, "_TASKS", {})
    monkeypatch.setattr(side_streams, "_EVENTS", {})
    task = side_streams.register(
        lambda inputs, outputs: None,
        "ds41-l2-prefetch",
        torch.device("cuda", 0),
        low_priority=True,
    )
    with FakeTensorMode():
        anchor = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda:0")
        pf0 = torch.empty((16, 64), dtype=torch.uint8, device="cuda:0")
        pf1 = torch.empty((16, 64), dtype=torch.uint8, device="cuda:0")
        token = torch.empty((1,), dtype=torch.uint8, device="cuda:0")

        def traced(anchor_t, pf0_t, pf1_t, token_t):
            task.launch(anchor_t, [pf0_t, pf1_t], [token_t])
            task.join(anchor_t, [pf0_t, pf1_t], [token_t])

        gm = make_fx(traced)(anchor, pf0, pf1, token)
        op_names = [
            n.target._schema.name
            for n in gm.graph.nodes
            if n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload)
        ]
    assert "flare::side_stream_launch" in op_names
    assert "flare::side_stream_join" in op_names
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    assert len(placeholders) == 4

    def _nodes(value):
        if isinstance(value, torch.fx.Node):
            return {value}
        if isinstance(value, (list, tuple)):
            out = set()
            for item in value:
                out.update(_nodes(item))
            return out
        return set()

    for op_name in ("flare::side_stream_launch", "flare::side_stream_join"):
        node = next(
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and isinstance(n.target, torch._ops.OpOverload)
            and n.target._schema.name == op_name
        )
        args = _nodes(node.args)
        assert placeholders[1] in args
        assert placeholders[2] in args
    task.close()


# ---------------------------------------------------------------------------
# 2. Strict SM89 TP8 gates and ConcurrentSharedExpert split_down/StreamFork
# ---------------------------------------------------------------------------


def test_sm89_policy_strict_gates_across_adversarial_flags():
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    adversarial = (
        {},
        {"is_roce": True},
        {"is_sm121": True},
        {"trellismx": True},
        {"tiered_offload": True},
        {"is_roce": True, "is_sm121": True},
        {"is_roce": True, "is_sm121": True, "trellismx": True, "tiered_offload": True},
    )
    for world in (3, 4, 8):
        for flags in adversarial:
            pol = DeepSeek41TP3Policy.resolve(
                world_size=world,
                prefill_chunk_size=4096,
                dspark=True,
                is_sm89=True,
                **flags,
            )
            assert pol.decode.roce_l2_prefetch is False
            assert pol.decode.use_cute_megakernel is False
            assert pol.decode.cute_megakernel_target is False
            assert pol.decode.cute_megakernel_draft is False
            assert pol.decode.defer_aux_mhc is True


def test_sm89_recipe_and_preparation_config_disable_l2pf_and_target_megakernel(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import bootstrap, recipe

    params = recipe.RECIPE.parameters
    gpus = _sm89_gpus(8)
    ctx = ParameterContext(
        world_size=8,
        gpus=gpus,
        checkpoint=recipe.RECIPE.checkpoints[0],
    )
    for candidate in (params, replace(params, multi_host=True)):
        resolved = candidate.resolve_policy(ctx)
        assert resolved.decode.roce_l2_prefetch is False
        assert resolved.decode.cute_megakernel_target is False
        assert resolved.decode.use_cute_megakernel is False
    adversarial = params.resolve_policy(
        ctx, world_size=8, is_sm121=True, is_roce=True
    )
    assert adversarial.decode.roce_l2_prefetch is False
    assert adversarial.decode.cute_megakernel_target is False

    monkeypatch.setattr(bootstrap, "_devices_are_sm121", lambda devices: False)
    config = bootstrap.PreparationConfig(
        parameters=replace(params, mla_compute_mode="auto"),
        devices=tuple(range(8)),
    )
    assert config.policy.decode.roce_l2_prefetch is False
    assert config.policy.decode.cute_megakernel_target is False
    assert config.policy.decode.use_cute_megakernel is False


def test_concurrent_shared_expert_split_down_phase_stream_and_abort(monkeypatch):
    from b12x.preparation import types

    from hyperflare_recipes.components import expert_overlap as overlap
    from hyperflare_recipes.components import sm103_projection
    from hyperflare_recipes.components.stream_fork import forward_execution
    from hyperflare_recipes.components.stream_fork import cuda_work_quarantined
    from ignition.preparation.scratch import ScratchArena

    class Abort(BaseException):
        pass

    class Stream:
        def __init__(self, name, *, query=True):
            self.name = name
            self.query_result = query

        def wait_stream(self, other):
            assert other is not self

        def query(self):
            return self.query_result

    class Projection:
        bias = None

        def __init__(self, rows, handle):
            self.weight = torch.ones((8, 8))
            self.output = torch.empty((rows, 8))
            self.plan = SimpleNamespace(
                handle=handle,
                memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64),
            )
            if handle == 12:
                self.is_fused_swiglu_down = True
                self.parts = (self.weight, torch.ones(8))
                self.encoded_bases = ()
                self.encoded_layout = (
                    ((rows, 8), torch.float8_e4m3fn),
                    ((1, rows, 1), torch.uint8),
                    ((128,), torch.uint8),
                )

        def functional(self, *, session):
            self.output = None

    class FakeArena(ScratchArena):
        def __init__(self):
            self.overlap = True
            self._aux = SimpleNamespace(cuda_stream=81)

        @property
        def auxiliary_stream(self):
            return self._aux

        def register_parallel(self, main_plan, shared_plan):
            pass

    main = Stream("main", query=True)
    side = Stream("side")
    side.cuda_stream = 81
    phases = []
    stream_depth = [0]
    stream_enters = []

    @contextmanager
    def fake_stream_context(stream):
        assert stream is side
        stream_depth[0] += 1
        stream_enters.append(stream_depth[0])
        try:
            yield
        finally:
            stream_depth[0] -= 1

    monkeypatch.setattr(overlap, "_PENDING_SHARED_WORK", {})
    monkeypatch.setattr(overlap, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(types, "_DRAIN_QUARANTINE", [])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: main)
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda *a, **kw: side)
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(types, "plan_from_handle", lambda h: SimpleNamespace(component_id="cpu"))
    monkeypatch.setattr(sm103_projection, "bf16_out", lambda src, w, out, plan: out.fill_(3))
    monkeypatch.setattr(overlap, "is_fused_swiglu_down_plan", lambda plan: True)
    monkeypatch.setattr(overlap, "run_fused_swiglu_down", lambda *a, **kw: None)
    real_run = overlap._run_shared_expert

    def observe(*args, **kwargs):
        phases.append((kwargs.get("phase", 0), stream_depth[0]))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(overlap, "_run_shared_expert", observe)

    rows = 4
    mlp = SimpleNamespace(
        up_projection=Projection(rows, 11),
        down_projection=Projection(rows, 12),
        intermediate=torch.empty((rows, 8)),
        activation_plan=None,
        functional=lambda **kwargs: None,
        activation="swiglu",
        swiglu_limit=float("inf"),
        round_silu=True,
    )
    owner = overlap.ConcurrentSharedExpert(
        mlp,
        parallel_plans=(mlp.up_projection.plan,),
        session=None,
        workspace=FakeArena(),
        split_down=True,
    ).functional(session=None)
    owner._finalize_functional()
    assert owner.launch_order == 2
    assert owner.defer_launch is False
    handle = owner.handle

    source = torch.ones((rows, 8))
    pending = owner.start(source, anchors=(source,))
    assert phases == [(1, 1)]
    assert stream_enters == [1]
    result = owner.finish(pending, torch.ones((rows, 8)))
    assert result.shape == (rows, 8)
    assert phases == [(1, 1), (2, 1)]
    assert stream_enters == [1, 1]
    assert handle not in overlap._PENDING_SHARED_WORK
    assert not cuda_work_quarantined()

    # Confirmed main-stream drain before join retires the pending shared work.
    phases.clear()
    stream_enters.clear()
    main.query_result = True
    with pytest.raises(Abort, match="confirmed abort"):
        with forward_execution(owner):
            owner.start(source, anchors=(source,))
            raise Abort("confirmed abort")
    assert handle not in overlap._PENDING_SHARED_WORK
    assert not cuda_work_quarantined()

    # Unconfirmed drain quarantines and retains pending work.
    phases.clear()
    stream_enters.clear()
    main.query_result = False
    with pytest.raises(Abort, match="unconfirmed abort"):
        with forward_execution(owner):
            owner.start(source, anchors=(source,))
            raise Abort("unconfirmed abort")
    assert handle in overlap._PENDING_SHARED_WORK
    assert cuda_work_quarantined()


# ---------------------------------------------------------------------------
# 3. staged.py W0 SM89 + f81cedd2 coexistence
# ---------------------------------------------------------------------------


def test_staged_signatures_cover_sm89_and_l2_prefetch_fields():
    from hyperflare_recipes.recipes.deepseek41 import staged

    compressor = SimpleNamespace(
        ratio=2,
        deferred=False,
        skip_deferred_commit=False,
        _dual_proj=None,
    )
    base_attn = SimpleNamespace(
        mode="decode",
        ratio=0,
        window_page_size=128,
        global_kv=SimpleNamespace(compressor=compressor),
        selectors=(),
        is_candidate_producer=False,
        uses_candidates=False,
        indexer_query_rows=None,
        dedup_map_indexed=False,
        mla_uses_request_page_table=False,
        mla_fuses_mxfp8_wo=False,
        fused_mxfp8_wo=False,
        sm89_verify_extend=False,
        mla_fused_q_rope=False,
        external_tail=False,
        split_swa_h24=False,
        concurrent_query=None,
        use_attn_micro_tiling=False,
        output_projection=SimpleNamespace(scratch=None),
        wo_l2_prefetch=None,
    )
    baseline = staged._attention_sig(base_attn)
    variants = [
        {**vars(base_attn), "fused_mxfp8_wo": True},
        {**vars(base_attn), "sm89_verify_extend": True},
        {
            **vars(base_attn),
            "global_kv": SimpleNamespace(
                compressor=SimpleNamespace(
                    ratio=2,
                    deferred=False,
                    skip_deferred_commit=False,
                    _dual_proj=object(),
                )
            ),
        },
        {
            **vars(base_attn),
            "wo_l2_prefetch": SimpleNamespace(tensors=(object(),)),
        },
        {
            **vars(base_attn),
            "wo_l2_prefetch": SimpleNamespace(tensors=(object(), object())),
        },
    ]
    for variant in variants:
        assert staged._attention_sig(SimpleNamespace(**variant)) != baseline
    assert staged._attention_sig(SimpleNamespace(**variants[-1])) != staged._attention_sig(
        SimpleNamespace(**variants[-2])
    )

    layer = SimpleNamespace(
        attn_fused_mhc=SimpleNamespace(wait_sinkhorn_flag=False, prefetch_tensors=()),
        ffn_fused_mhc=SimpleNamespace(wait_sinkhorn_flag=False, prefetch_tensors=()),
        _split_shared_after_route=False,
    )
    base_sig = staged._layer_structural_signature(layer, in_mode="single", out_mode="single")
    attn_pf = SimpleNamespace(
        **{
            **vars(layer),
            "attn_fused_mhc": SimpleNamespace(
                wait_sinkhorn_flag=False, prefetch_tensors=(object(), object())
            ),
        }
    )
    ffn_pf = SimpleNamespace(
        **{
            **vars(layer),
            "ffn_fused_mhc": SimpleNamespace(
                wait_sinkhorn_flag=False, prefetch_tensors=(object(),)
            ),
        }
    )
    split_after_route = SimpleNamespace(**{**vars(layer), "_split_shared_after_route": True})
    assert staged._layer_structural_signature(
        attn_pf, in_mode="single", out_mode="single"
    ) != base_sig
    assert staged._layer_structural_signature(
        ffn_pf, in_mode="single", out_mode="single"
    ) != base_sig
    assert staged._layer_structural_signature(
        split_after_route, in_mode="single", out_mode="single"
    ) != base_sig


def test_staged_preserves_w0_sm89_fixes_alongside_upstream_l2_prefetch_fields():
    from hyperflare_recipes.recipes.deepseek41 import staged

    source = Path(staged.__file__).read_text()
    for marker in (
        "shard_inputs",
        "image_mask_dma",
        "engram_overlaps",
        "fused_mxfp8_wo",
        "sm89_verify_extend",
        "embedding_a2a",
        "shard_host_rows",
        "needs_token_pt",
        "_dual_proj",
        "wo_l2_prefetch",
        "prefetch_tensors",
        "_split_shared_after_route",
    ):
        assert marker in source, marker


# ---------------------------------------------------------------------------
# 4. Wave 1.1 repair regressions: W1-03 abort isolation, W1-04 teardown, W1-10 schedule
# ---------------------------------------------------------------------------


def _install_fake_side_stream_env(monkeypatch):
    import weakref as _weakref

    from b12x.preparation import types as lifecycle_types
    from hyperflare_recipes.components import _l2_prefetch_cute as l2pf
    from hyperflare_recipes.components import side_streams

    monkeypatch.setattr(lifecycle_types, "_DRAIN_QUARANTINE", [])
    if hasattr(lifecycle_types, "_DRAIN_OWNERS"):
        monkeypatch.setattr(lifecycle_types, "_DRAIN_OWNERS", _weakref.WeakSet())
    monkeypatch.setattr(l2pf, "collect_prefetch_tensors", _fake_collect_prefetch)
    monkeypatch.setattr(l2pf, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(l2pf, "launch_l2_prefetch_tma", lambda *args, **kwargs: None)
    monkeypatch.setattr(l2pf, "prepare_l2_prefetch", lambda device: (lambda *a, **kw: None))
    monkeypatch.setattr(
        side_streams, "side_stream", lambda *args, **kwargs: SimpleNamespace(cuda_stream=91)
    )
    monkeypatch.setattr(side_streams, "_TASKS", {})
    monkeypatch.setattr(side_streams, "_EVENTS", {})
    monkeypatch.setattr(side_streams, "_PENDING_WORK", {})

    class FakeStream:
        def __init__(self, handle):
            self.cuda_stream = handle
            self.query_result = True
            self.fail_wait_event = False
            self.wait_stream_calls = []
            self.wait_event_calls = []

        def wait_stream(self, other):
            self.wait_stream_calls.append(other)

        def wait_event(self, event):
            if self.fail_wait_event:
                raise RuntimeError("injected wait_event failure")
            self.wait_event_calls.append(event)

        def query(self):
            return self.query_result

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    main_stream = FakeStream(0)
    aux_stream = FakeStream(91)
    stream_state = {"capturing": False}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main_stream)

    def external_stream(handle, device=None):
        return aux_stream if int(handle) == 91 else FakeStream(int(handle))

    monkeypatch.setattr(torch.cuda, "ExternalStream", external_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: stream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device=None: FakeStream(0))

    class FakeEvent:
        def __init__(self):
            self.recorded_on = []

        def record(self, stream):
            self.recorded_on.append(stream)

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: stream_state["capturing"]
    )

    real_launch = side_streams._launch._init_fn
    real_join = side_streams._join._init_fn

    def launch_proxy(anchor, inputs, outputs, handle, stream):
        return real_launch(anchor, inputs, outputs, handle, stream)

    def join_proxy(dependency, inputs, outputs, handle):
        return real_join(dependency, inputs, outputs, handle)

    monkeypatch.setattr(side_streams, "_launch", launch_proxy)
    monkeypatch.setattr(side_streams, "_join", join_proxy)
    return SimpleNamespace(
        side_streams=side_streams,
        l2pf=l2pf,
        main_stream=main_stream,
        aux_stream=aux_stream,
        stream_state=stream_state,
    )


def _make_draft_fixture(
    monkeypatch,
    *,
    capability=(12, 1),
    wo_layers=(),
    raise_on_layer=None,
    raise_on_head=False,
    allow_init_error=False,
    session=None,
):
    import weakref as _weakref

    from hyperflare_recipes.components import _l2_prefetch_cute as l2pf
    from hyperflare_recipes.recipes.deepseek41 import dspark
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    env = _install_fake_side_stream_env(monkeypatch)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
    pf_refs = []
    tensor_refs = []

    if session is None:
        class _Session:
            pass

        session = _Session()

    def track_weight(weight):
        tensor_refs.append(_weakref.ref(weight.weight.values))
        tensor_refs.append(_weakref.ref(weight.weight.scale_mma))
        return weight

    events = []
    layer_call_wo_ids = []

    class FakeFused:
        _is_roce = True

        def __init__(self):
            self.prefetch_tensors = ()
            self.set_calls = []

        def set_l2_prefetch_tensors(self, tensors):
            self.set_calls.append(tuple(tensors))
            self.prefetch_tensors = tuple(tensors)
            return True

    class FakeLayer:
        def __init__(self, idx, layer_weights, *args, **kwargs):
            if raise_on_layer is not None and idx == raise_on_layer:
                raise RuntimeError("injected layer creation failure")
            self.idx = idx
            self.mode = kwargs.get("mode")
            self.ffn_fused_mhc = FakeFused() if idx == 2 else None
            self.attention = SimpleNamespace(wo_l2_prefetch=None)
            if getattr(layer_weights, "wo_prefetch_tensors", None):
                pf = l2pf.PreparedL2Prefetch(
                    layer_weights.wo_prefetch_tensors,
                    device=torch.device("cuda", 0),
                    max_ns=8_000,
                    purpose="ds41-l2-prefetch",
                    session=kwargs.get("session"),
                )
                if pf.active:
                    self.attention.wo_l2_prefetch = pf
                pf_refs.append(_weakref.ref(pf))

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            wo = kwargs.get("wo_l2_prefetch")
            events.append(f"layer{self.idx}")
            layer_call_wo_ids.append((self.idx, None if wo is None else id(wo)))
            return ((incoming[0] + 1).bfloat16(),), pre_mix, None, selection

    class FakeEmbedding:
        def __init__(self, weight, token_ids, out, *, num_rows, session, name):
            self.weight = weight

        def functional(self, *, session, dynamic_inputs):
            return self

        def __call__(self, *, token_ids, num_rows):
            events.append("embed")
            return self.weight[token_ids]

    class FakeWindowMetadata:
        def __init__(self, metadata, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, metadata, emit_pre_mix=False):
            return "indices"

    class FakeHead:
        def __init__(self, source, weight, local_out, out, **kwargs):
            self.weight = weight
            self.out_shape = tuple(local_out.shape)

        def functional(self, *, session):
            return self

        def __call__(self, hidden):
            events.append("head")
            return torch.zeros(self.out_shape, dtype=torch.bfloat16, device=hidden.device)

    def fake_collapse(residual, pre_mix, weight, eps, **kwargs):
        events.append("collapse")
        flat = residual[:, 0, :]
        return torch.zeros_like(flat), torch.zeros_like(flat)

    monkeypatch.setattr(dspark, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(dspark, "Rotary", lambda cfg, dev: "rotary")
    monkeypatch.setattr(dspark, "AttentionIndices", FakeWindowMetadata)
    monkeypatch.setattr(dspark, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(dspark, "_link_fused_mhc_layers", lambda layers: None)
    monkeypatch.setattr(dspark, "_link_cute_megakernel_post_norm_layers", lambda layers: None)
    if raise_on_head:
        def raising_head(*args, **kwargs):
            raise RuntimeError("injected vocabulary projection failure")

        monkeypatch.setattr(dspark, "PreparedVocabularyProjection", raising_head)
    else:
        monkeypatch.setattr(dspark, "PreparedVocabularyProjection", FakeHead)
    monkeypatch.setattr(dspark, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(dspark, "mma_pad_layouts", lambda *a, **kw: ())
    monkeypatch.setattr(dspark, "persistent_mma_pads", lambda *a, **kw: None)
    monkeypatch.setattr(dspark, "resolve_split_swa_h24", lambda **kw: False)
    monkeypatch.setattr(dspark, "collapse_rmsnorm", fake_collapse)
    monkeypatch.setattr(
        dspark,
        "initial_mix",
        lambda rows, device, functional=False: torch.zeros(
            (rows, 4), dtype=torch.float32, device=device
        ),
    )

    policy = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=4096,
        dspark=True,
        is_sm121=True,
        is_roce=True,
    )
    tokens, hidden, vocab, rows = 4, 64, 16, 1
    device = torch.device("cuda", 0)
    embedding = torch.zeros((vocab, hidden), dtype=torch.bfloat16, device=device)
    norm = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    tensor_refs.append(_weakref.ref(embedding))
    tensor_refs.append(_weakref.ref(norm))
    head_weight = track_weight(_fake_linear_prefetch_weight(device))
    first_qkv = track_weight(_fake_linear_prefetch_weight(device))
    first_qb = track_weight(_fake_linear_prefetch_weight(device))
    shared_gate_up = track_weight(_fake_linear_prefetch_weight(device))
    draft_layers = [
        SimpleNamespace(attention={"qkv_a": first_qkv, "q_b": first_qb}),
        SimpleNamespace(),
        SimpleNamespace(experts=SimpleNamespace(shared=SimpleNamespace(gate_up=shared_gate_up))),
    ]
    for idx in wo_layers:
        wo_weight = track_weight(_fake_linear_prefetch_weight(device))
        draft_layers[idx].wo_weight = wo_weight
        draft_layers[idx].wo_prefetch_tensors = l2pf.extract_linear_prefetch_tensors(wo_weight)
    weights = SimpleNamespace(
        embedding=embedding,
        head=None,
        shard=SimpleNamespace(rank=0, world_size=4),
        config=SimpleNamespace(text={"rms_norm_eps": 1e-5}),
        draft=SimpleNamespace(
            layers=draft_layers,
            draft_head=head_weight,
            norm=norm,
        ),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        local_logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16, device=device),
        logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16, device=device),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros((rows,), dtype=torch.int64, device=device),
        positions=torch.zeros((tokens,), dtype=torch.int64, device=device),
        token_ids=torch.zeros((tokens,), dtype=torch.int64, device=device),
        live_counts=torch.ones((rows,), dtype=torch.int32, device=device),
        max_query_tokens=tokens,
        sample_indices=torch.arange(tokens, dtype=torch.int64, device=device),
    )
    fixture = SimpleNamespace(
        env=env,
        side_streams=env.side_streams,
        l2pf=env.l2pf,
        dspark=dspark,
        main_stream=env.main_stream,
        aux_stream=env.aux_stream,
        stream_state=env.stream_state,
        session=session,
        policy=policy,
        weights=weights,
        draft_layers=draft_layers,
        scratch=scratch,
        metadata=metadata,
        pf_refs=pf_refs,
        tensor_refs=tensor_refs,
        events=events,
        layer_call_wo_ids=layer_call_wo_ids,
        draft=None,
        error=None,
    )
    try:
        draft = dspark.PreparedDraft(
            weights,
            scratch,
            metadata,
            pool=None,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="draft",
            workspace=None,
            policy=policy,
        )
    except BaseException as error:
        fixture.error = error
        if not allow_init_error:
            raise
    else:
        draft.glue_pass2 = False
        fixture.draft = draft
        for pf in draft.l2_prefetch_resources():
            pf_refs.append(_weakref.ref(pf))
    return fixture


def _boom_type():
    class Boom(BaseException):
        pass

    return Boom


@pytest.mark.parametrize("failure_point", ["entry", "head"])
def test_w1_03_draft_abort_retires_side_work_and_retries(monkeypatch, failure_point):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.stream_fork import cuda_work_quarantined

    Boom = _boom_type()
    with FakeTensorMode():
        fx = _make_draft_fixture(monkeypatch, wo_layers=())
        draft = fx.draft
        assert draft.entry_l2_prefetch is not None
        assert draft.head_l2_prefetch is not None
        state = {"fail": True}
        if failure_point == "entry":
            class FlakyWindow:
                def __call__(self, metadata, *args, **kwargs):
                    if state["fail"]:
                        state["fail"] = False
                        raise Boom("entry abort")
                    return "indices"

            draft.window_metadata = FlakyWindow()
            abort_handle = draft.entry_l2_prefetch.task.handle
        else:
            base_collapse = fx.dspark.collapse_rmsnorm

            def flaky_collapse(*args, **kwargs):
                if state["fail"]:
                    state["fail"] = False
                    raise Boom("head abort")
                return base_collapse(*args, **kwargs)

            monkeypatch.setattr(fx.dspark, "collapse_rmsnorm", flaky_collapse)
            abort_handle = draft.head_l2_prefetch.task.handle

        with pytest.raises(Boom, match="abort"):
            draft(fx.metadata)
        assert abort_handle not in side_streams._EVENTS
        assert abort_handle not in side_streams._PENDING_WORK
        assert not cuda_work_quarantined()
        assert abort_handle in side_streams._TASKS

        logits, _, features = draft(fx.metadata)
        assert logits.shape == (4, 16)
        assert features["head_hidden"].shape == (1, 4, 64)
        assert not side_streams._EVENTS
        assert not side_streams._PENDING_WORK
        assert not cuda_work_quarantined()
        assert state["fail"] is False
        draft.close()
        assert not side_streams._TASKS


def test_w1_03_prepared_attention_abort_retires_side_work_and_retries(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.stream_fork import cuda_work_quarantined
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention

    Boom = _boom_type()
    with FakeTensorMode():
        fx = _make_draft_fixture(monkeypatch, wo_layers=(1,))
        draft = fx.draft
        pf = draft.layers[1].attention.wo_l2_prefetch
        assert pf is not None and pf.active
        attn = object.__new__(PreparedAttention)
        attn.concurrent_query = None
        attn.wo_l2_prefetch = pf
        state = {"fail": True}
        state_calls = []

        def fake_run_attention(source, metadata, selection, **kwargs):
            chosen = kwargs.get("wo_l2_prefetch") or attn.wo_l2_prefetch
            token = chosen.start(source)
            state_calls.append(id(chosen))
            if state["fail"]:
                state["fail"] = False
                raise Boom("mla abort")
            chosen.finish(token, source, (source,))
            return source, None, selection, {}

        attn._run_attention = fake_run_attention
        selection = (None, None, None)
        with pytest.raises(Boom, match="mla abort"):
            attn(fx.scratch.embedding, fx.metadata, selection)
        handle = pf.task.handle
        assert handle not in side_streams._EVENTS
        assert handle not in side_streams._PENDING_WORK
        assert not cuda_work_quarantined()
        assert handle in side_streams._TASKS
        out, records, sel = attn(fx.scratch.embedding, fx.metadata, selection)
        assert out is fx.scratch.embedding
        assert records is None and sel is selection
        assert state_calls[-1] == id(pf)
        assert not side_streams._EVENTS and not side_streams._PENDING_WORK
        assert attn.l2_prefetch_resources() == (pf,)

        override = pf.clone(session=fx.session)
        assert override.task.handle != pf.task.handle
        attn.wo_l2_prefetch = None
        seen_override = []

        def fake_override_run(source, metadata, selection, **kwargs):
            chosen = kwargs.get("wo_l2_prefetch")
            seen_override.append(chosen)
            token = chosen.start(source)
            chosen.finish(token, source, (source,))
            return source, None, selection, {}

        attn._run_attention = fake_override_run
        attn(
            fx.scratch.embedding,
            fx.metadata,
            selection,
            wo_l2_prefetch=override,
        )
        assert seen_override == [override]
        assert not side_streams._EVENTS and not side_streams._PENDING_WORK
        override.close()
        attn.close()
        assert attn.wo_l2_prefetch is None
        attn.close()
        draft.close()


def test_w1_03_join_wait_event_failure_quarantines_and_pins_operands(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.stream_fork import cuda_work_quarantined

    with FakeTensorMode():
        fx = _make_draft_fixture(monkeypatch, wo_layers=())
        draft = fx.draft
        pf = draft.entry_l2_prefetch
        anchor = fx.scratch.embedding
        token = pf.start(anchor)
        assert token is not None
        handle = pf.task.handle
        assert handle in side_streams._EVENTS
        assert handle in side_streams._PENDING_WORK
        work = side_streams._PENDING_WORK[handle]
        event = side_streams._EVENTS[handle]

        fx.main_stream.fail_wait_event = True
        with pytest.raises(RuntimeError, match="injected wait_event failure") as info:
            pf.finish(token, anchor, (fx.scratch.hidden,))
        assert cuda_work_quarantined()
        assert any("quarantined" in note for note in getattr(info.value, "__notes__", ()))
        assert side_streams._EVENTS.get(handle) is event
        assert side_streams._PENDING_WORK.get(handle) is work
        assert handle in side_streams._TASKS
        assert work.event is event
        assert any(x is event for x in work.owners)
        assert any(x is anchor for x in work.owners)
        nested_owners = tuple(
            item for entry in work.owners if isinstance(entry, tuple) for item in entry
        )
        assert any(x is token for x in nested_owners)
        assert any(x is fx.scratch.hidden for x in nested_owners)
        assert any(x is pf.task for x in work.owners)
        assert pf.task is not None and pf.tensors
        with pytest.raises(RuntimeError, match="quarantin"):
            pf.start(anchor)


@pytest.mark.parametrize("mode", ["query_false", "capture_true"])
def test_w1_03_unconfirmed_abort_drain_quarantines_and_pins_work(monkeypatch, mode):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.stream_fork import (
        cuda_work_quarantined,
        forward_execution,
    )

    Boom = _boom_type()
    with FakeTensorMode():
        fx = _make_draft_fixture(monkeypatch, wo_layers=())
        draft = fx.draft
        pf = draft.entry_l2_prefetch
        anchor = fx.scratch.embedding
        if mode == "query_false":
            fx.main_stream.query_result = False
        else:
            fx.stream_state["capturing"] = True
        with pytest.raises(Boom, match="unconfirmed abort") as info:
            with forward_execution(pf):
                pf.start(anchor)
                raise Boom("unconfirmed abort")
        assert cuda_work_quarantined()
        handle = pf.task.handle
        assert handle in side_streams._EVENTS
        assert handle in side_streams._PENDING_WORK
        assert handle in side_streams._TASKS
        work = side_streams._PENDING_WORK[handle]
        assert work.event is side_streams._EVENTS[handle]
        assert pf.tensors and pf.task is not None
        assert any("quarantined" in note for note in getattr(info.value, "__notes__", ()))
        with pytest.raises(RuntimeError, match="quarantin"):
            pf.start(anchor)


def test_w1_03_shared_backbone_drafts_isolate_prefetch_task_handles(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.recipes.deepseek41 import dspark

    with FakeTensorMode():
        fx = _make_draft_fixture(monkeypatch, wo_layers=(1,))
        draft_a = fx.draft
        draft_b = dspark.PreparedDraft(
            fx.weights,
            fx.scratch,
            fx.metadata,
            pool=None,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=fx.session,
            name="draft_b",
            workspace=None,
            backbone=draft_a,
            policy=fx.policy,
        )
        try:
            assert draft_b._owns_backbone is False
            entry_a = draft_a.entry_l2_prefetch
            head_a = draft_a.head_l2_prefetch
            wo_a = draft_a.layers[1].attention.wo_l2_prefetch
            entry_b = draft_b.entry_l2_prefetch
            head_b = draft_b.head_l2_prefetch
            wo_b = draft_b.layer_wo_l2_prefetches[1]
            assert all(pf is not None and pf.active for pf in (entry_a, head_a, wo_a, entry_b, head_b, wo_b))
            assert entry_b is not entry_a and head_b is not head_a and wo_b is not wo_a
            pfs = [entry_a, wo_a, head_a, entry_b, wo_b, head_b]
            handles = [pf.task.handle for pf in pfs]
            assert len(set(handles)) == 6
            assert set(handles) <= set(side_streams._TASKS)

            tokens = [pf.start(fx.scratch.embedding) for pf in pfs]
            assert all(token is not None for token in tokens)
            assert set(side_streams._EVENTS) == set(handles)
            assert set(side_streams._PENDING_WORK) == set(handles)
            assert len({id(side_streams._PENDING_WORK[h]) for h in handles}) == 6
            for pf, token in zip(pfs, tokens, strict=True):
                pf.finish(token, fx.scratch.embedding, (fx.scratch.hidden,))
            assert not side_streams._EVENTS and not side_streams._PENDING_WORK

            logits, _, features = draft_b(fx.metadata)
            assert logits.shape == (4, 16)
            assert features["head_hidden"].shape == (1, 4, 64)
            assert (1, id(wo_b)) in fx.layer_call_wo_ids
            assert not side_streams._EVENTS and not side_streams._PENDING_WORK

            draft_b.close()
            assert len(side_streams._TASKS) == 3
            draft_b.close()
            assert len(side_streams._TASKS) == 3
            assert not draft_b.layer_wo_l2_prefetches
        finally:
            draft_b.close()
            draft_a.close()
        assert not side_streams._TASKS


def test_w1_04_draft_close_releases_shared_backbone_tasks_and_gc_collects(monkeypatch):
    import gc
    import weakref

    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.recipes.deepseek41 import dspark

    with FakeTensorMode():
        fx = _make_draft_fixture(monkeypatch, wo_layers=(1,))
        draft_a = fx.draft
        draft_b = dspark.PreparedDraft(
            fx.weights,
            fx.scratch,
            fx.metadata,
            pool=None,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=fx.session,
            name="draft_b",
            workspace=None,
            backbone=draft_a,
            policy=fx.policy,
        )
        pf_refs = list(fx.pf_refs)
        pf_refs.extend(weakref.ref(pf) for pf in draft_b.l2_prefetch_resources())
        tensor_refs = list(fx.tensor_refs)
        assert len(side_streams._TASKS) == 6
        draft_b.close()
        assert len(side_streams._TASKS) == 3
        draft_b.close()
        assert len(side_streams._TASKS) == 3
        draft_a.close()
        assert len(side_streams._TASKS) == 0
        draft_a.close()
        assert len(side_streams._TASKS) == 0
        del draft_b, draft_a, fx
    gc.collect()
    gc.collect()
    assert pf_refs and all(ref() is None for ref in pf_refs)
    assert tensor_refs and all(ref() is None for ref in tensor_refs)


def test_w1_04_prepared_attention_close_releases_tasks_and_gc_collects(monkeypatch):
    import gc
    import weakref

    from hyperflare_recipes.components import side_streams

    attn1, wo1, _ = _build_prepared_attention(
        monkeypatch, mode="draft", tokens=4, capability=(12, 1), real_tasks=True
    )
    assert attn1.wo_l2_prefetch is not None
    assert len(side_streams._TASKS) == 1
    pf_ref1 = weakref.ref(attn1.wo_l2_prefetch)
    tensor_refs1 = [weakref.ref(t) for t in wo1]
    attn1.close()
    assert len(side_streams._TASKS) == 0
    assert attn1.wo_l2_prefetch is None
    assert attn1.l2_prefetch_resources() == ()
    attn1.close()
    del attn1, wo1
    gc.collect()
    assert pf_ref1() is None
    assert tensor_refs1 and all(ref() is None for ref in tensor_refs1)

    attn2, wo2, _ = _build_prepared_attention(
        monkeypatch, mode="draft", tokens=4, capability=(12, 1), real_tasks=True
    )
    assert attn2.wo_l2_prefetch is not None
    assert len(side_streams._TASKS) == 1
    attn2.close()
    assert len(side_streams._TASKS) == 0
    attn2.close()
    del attn2, wo2
    gc.collect()
    assert len(side_streams._TASKS) == 0


@pytest.mark.parametrize("scenario", ["head_projection", "layer_creation"])
def test_w1_04_failed_draft_init_releases_tasks_and_gc_collects(monkeypatch, scenario):
    import gc

    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import side_streams

    with FakeTensorMode():
        if scenario == "head_projection":
            fx = _make_draft_fixture(
                monkeypatch, wo_layers=(1,), raise_on_head=True, allow_init_error=True
            )
        else:
            fx = _make_draft_fixture(
                monkeypatch, wo_layers=(0,), raise_on_layer=1, allow_init_error=True
            )
        assert fx.draft is None
        assert isinstance(fx.error, RuntimeError)
        assert "injected" in str(fx.error)
        assert len(side_streams._TASKS) == 0
        assert fx.pf_refs
        pf_refs = list(fx.pf_refs)
        tensor_refs = list(fx.tensor_refs)
        del fx
    gc.collect()
    gc.collect()
    assert all(ref() is None for ref in pf_refs)
    assert tensor_refs and all(ref() is None for ref in tensor_refs)


def test_w1_04_l2_prefetch_closer_closes_resources_and_drops_references(monkeypatch):
    import gc
    import weakref

    from torch._subclasses.fake_tensor import FakeTensorMode

    env = _install_fake_side_stream_env(monkeypatch)
    l2pf = env.l2pf
    side_streams = env.side_streams

    class Session:
        pass

    session = Session()
    with FakeTensorMode():
        device = torch.device("cuda", 0)
        weights = [_fake_linear_prefetch_weight(device) for _ in range(2)]
        pf_refs = []
        tensor_refs = []
        pfs = []
        for weight in weights:
            tensor_refs.append(weakref.ref(weight.weight.values))
            tensor_refs.append(weakref.ref(weight.weight.scale_mma))
            pf = l2pf.PreparedL2Prefetch(
                l2pf.extract_linear_prefetch_tensors(weight),
                device=device,
                max_ns=8_000,
                purpose="ds41-l2-prefetch",
                session=session,
            )
            assert pf.active
            pfs.append(pf)
            pf_refs.append(weakref.ref(pf))
        assert len(side_streams._TASKS) == 2
        assert set(map(id, l2pf.session_l2_prefetch_resources(session))) == set(map(id, pfs))
        root = SimpleNamespace(entry_l2_prefetch=pfs[0], head_l2_prefetch=pfs[1])
        root.decoder = SimpleNamespace(source=root)
        wrapper = SimpleNamespace(forward=root)
        collected = l2pf.collect_l2_prefetch_resources(wrapper)
        assert len(collected) == 2
        assert set(map(id, collected)) == set(map(id, pfs))
        closer = l2pf.L2PrefetchCloser(session=session, resources=collected)
        closer.close()
        assert len(side_streams._TASKS) == 0
        assert l2pf.session_l2_prefetch_resources(session) == ()
        assert l2pf.collect_l2_prefetch_resources(closer) == ()
        closer.close()
        del pfs, collected, closer, wrapper, root, weights, pf, weight
    gc.collect()
    gc.collect()
    assert pf_refs and all(ref() is None for ref in pf_refs)
    assert tensor_refs and all(ref() is None for ref in tensor_refs)


def test_w1_04_close_session_l2_prefetches_closes_registered_tasks(monkeypatch):
    import gc
    import weakref

    from torch._subclasses.fake_tensor import FakeTensorMode

    env = _install_fake_side_stream_env(monkeypatch)
    l2pf = env.l2pf
    side_streams = env.side_streams

    class Session:
        pass

    session = Session()
    with FakeTensorMode():
        device = torch.device("cuda", 0)
        weight = _fake_linear_prefetch_weight(device)
        tensor_refs = [
            weakref.ref(weight.weight.values),
            weakref.ref(weight.weight.scale_mma),
        ]
        pf = l2pf.PreparedL2Prefetch(
            l2pf.extract_linear_prefetch_tensors(weight),
            device=device,
            max_ns=8_000,
            purpose="ds41-l2-prefetch",
            session=session,
        )
        pf_ref = weakref.ref(pf)
        assert pf.active and len(side_streams._TASKS) == 1
        assert l2pf.session_l2_prefetch_resources(session) == (pf,)
        l2pf.close_session_l2_prefetches(session)
        assert len(side_streams._TASKS) == 0
        assert l2pf.session_l2_prefetch_resources(session) == ()
        l2pf.close_session_l2_prefetches(session)
        del pf, weight
    gc.collect()
    gc.collect()
    assert pf_ref() is None
    assert tensor_refs and all(ref() is None for ref in tensor_refs)


def test_w1_04_failed_forward_confirmed_drain_then_close_releases_and_collects(monkeypatch):
    import gc
    import weakref

    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import side_streams

    Boom = _boom_type()
    with FakeTensorMode():
        fx = _make_draft_fixture(monkeypatch, wo_layers=(1,))
        draft = fx.draft
        pf_refs = list(fx.pf_refs)
        tensor_refs = list(fx.tensor_refs)

        class FlakyWindow:
            def __call__(self, metadata, *args, **kwargs):
                raise Boom("drain then close")

        draft.window_metadata = FlakyWindow()
        with pytest.raises(Boom, match="drain then close"):
            draft(fx.metadata)
        assert not side_streams._EVENTS
        assert not side_streams._PENDING_WORK
        assert len(side_streams._TASKS) == 3
        draft.close()
        assert len(side_streams._TASKS) == 0
        draft.close()
        del draft, fx, FlakyWindow
    gc.collect()
    gc.collect()
    assert pf_refs and all(ref() is None for ref in pf_refs)
    assert tensor_refs and all(ref() is None for ref in tensor_refs)


def test_w1_10_simulate_l2_prefetch_schedule_covers_ds41_ranges():
    from hyperflare_recipes.components._l2_prefetch_cute import simulate_l2_prefetch_schedule

    entry = simulate_l2_prefetch_schedule(
        (6_553_600, 204_800, 10_485_760), max_ns=8_000
    )
    assert all(value > 0 for value in entry["per_range_bytes"])
    assert entry["per_range_bytes"][1] == 204_800
    assert entry["per_range_chunks"][1] == 13
    assert entry["total_bytes"] == sum(entry["per_range_bytes"])
    assert entry["total_chunks"] == sum(entry["per_range_chunks"])

    entry_alt = simulate_l2_prefetch_schedule(
        (1792 * 5120, 204_800, 10_485_760), max_ns=8_000
    )
    assert all(value > 0 for value in entry_alt["per_range_bytes"])
    assert entry_alt["per_range_bytes"][1] == 204_800

    for max_ns in (8_000, 10_000):
        wo = simulate_l2_prefetch_schedule(
            (8_388_608, 10_485_760, 327_680), max_ns=max_ns
        )
        assert all(value > 0 for value in wo["per_range_bytes"])
        assert wo["per_range_bytes"][2] == 327_680
        assert wo["per_range_chunks"][2] == 20

    head = simulate_l2_prefetch_schedule(
        (88 * 1024 * 1024, 5 * 1024 * 1024, 0), max_ns=8_000
    )
    assert head["per_range_bytes"][0] > 0
    assert head["per_range_bytes"][1] > 0
    assert head["per_range_bytes"][2] == 0
    assert head["per_range_chunks"][2] == 0

    for ranges, max_ns in (
        ((6_553_600, 204_800, 10_485_760), 8_000),
        ((8_388_608, 10_485_760, 327_680), 10_000),
        ((88 * 1024 * 1024, 5 * 1024 * 1024, 0), 8_000),
    ):
        overhead = simulate_l2_prefetch_schedule(
            ranges, max_ns=max_ns, issue_overhead_ns=40
        )
        assert all(
            overhead["per_range_bytes"][idx] > 0
            for idx, nbytes in enumerate(ranges)
            if nbytes > 0
        )

    single = simulate_l2_prefetch_schedule((65_536, 0, 0), max_ns=8_000)
    assert single == {
        "per_range_bytes": (65_536, 0, 0),
        "per_range_chunks": (4, 0, 0),
        "total_bytes": 65_536,
        "total_chunks": 4,
    }


def test_w1_10_kernel_round_robin_ast_and_roce_poll_prefetch_file_unchanged():
    import ast
    import hashlib
    from pathlib import Path

    from hyperflare_recipes.components import _l2_prefetch_cute as l2pf

    source_path = Path(l2pf.__file__)
    source = source_path.read_text()
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {
        "prefetch_range_paced_bounded",
        "_align_prefetch_range",
        "_prefetch_chunk_paced_bounded",
        "simulate_l2_prefetch_schedule",
    } <= set(functions)
    prefetch_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "L2WeightPrefetchLaunch"
    )
    kernel = next(
        node
        for node in prefetch_cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "kernel"
    )
    kernel_calls = [
        call.func.id
        for call in ast.walk(kernel)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    ]
    assert kernel_calls.count("_align_prefetch_range") == 3
    assert "prefetch_range_paced_bounded" not in kernel_calls
    outer_loops = [node for node in ast.walk(kernel) if isinstance(node, ast.While)]
    assert outer_loops
    round_robin_loop = max(outer_loops, key=lambda node: node.end_lineno - node.lineno)
    loop_calls = [
        call.func.id
        for call in ast.walk(round_robin_loop)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    ]
    assert loop_calls.count("_prefetch_chunk_paced_bounded") == 3

    poll_path = source_path.with_name("_roce_mhc_post_y_norm_cute.py")
    poll_source = poll_path.read_text()
    assert "cp_async_bulk_prefetch_l2" in poll_source
    assert hashlib.sha256(poll_source.encode()).hexdigest() == (
        "52781f4b4b6d3d80ff97ef3d3aee99e1dec86e2b0e1665a93077c81877f38f6a"
    )


def test_w1_03_prepared_layer_forwards_wo_override_only_when_present(monkeypatch):
    from contextlib import contextmanager

    from hyperflare_recipes.recipes.deepseek41 import decoder

    layer = object.__new__(decoder.PreparedLayer)
    layer.concurrent_shared = None
    calls = []

    def fake_run(incoming, pre_mix, metadata, indices, selection, **kwargs):
        calls.append(kwargs.get("wo_l2_prefetch"))
        return incoming, pre_mix, None, selection, {}

    layer._run = fake_run
    scopes = []

    @contextmanager
    def fake_forward_execution(*owners):
        scopes.append(owners)
        yield

    monkeypatch.setattr(decoder, "forward_execution", fake_forward_execution)
    incoming = (torch.zeros(1),)
    pre_mix = torch.zeros(1)
    metadata = SimpleNamespace()
    layer(incoming, pre_mix, metadata, None, None)
    assert calls == [None]
    assert scopes == []

    override = SimpleNamespace(name="wo")
    layer(incoming, pre_mix, metadata, None, None, wo_l2_prefetch=override)
    assert calls[-1] is override
    assert len(scopes) == 1
    assert scopes[0][0] is layer

    closed = []

    class FakeAttention:
        def __init__(self):
            self.wo_l2_prefetch = SimpleNamespace(close=lambda: closed.append("closed"))

        def close(self):
            self.wo_l2_prefetch.close()
            self.wo_l2_prefetch = None

    layer.attention = FakeAttention()
    pf = layer.attention.wo_l2_prefetch
    assert layer.l2_prefetch_resources() == (pf,)
    layer.close()
    assert layer.attention.wo_l2_prefetch is None
    assert layer.l2_prefetch_resources() == ()
    assert closed == ["closed"]

    fallback_closed = []

    class FallbackAttention:
        def __init__(self):
            self.wo_l2_prefetch = SimpleNamespace(
                close=lambda: fallback_closed.append("closed")
            )

    layer.attention = FallbackAttention()
    layer.close()
    assert layer.attention.wo_l2_prefetch is None
    assert fallback_closed == ["closed"]


# ---------------------------------------------------------------------------
# 5. Wave 1.2 surgical remediation: W1.1-N01, W1-03 reservation, W1-04 teardown
# ---------------------------------------------------------------------------


def test_w1_1_n01_cute_functions_have_no_dynamic_early_exit():
    import ast
    from pathlib import Path

    from hyperflare_recipes.components import _l2_prefetch_cute as l2pf

    tree = ast.parse(Path(l2pf.__file__).read_text())

    def decorator_name(decorator):
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            return f"{target.value.id}.{target.attr}"
        if isinstance(target, ast.Name):
            return target.id
        return None

    cute_decorators = {"cute.jit", "cute.kernel"}
    cute_functions = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if any(decorator_name(dec) in cute_decorators for dec in node.decorator_list):
            cute_functions.setdefault(node.name, []).append(node)
    assert {
        "prefetch_range_paced_bounded",
        "_align_prefetch_range",
        "_prefetch_chunk_paced_bounded",
        "__call__",
        "kernel",
    } <= set(cute_functions)
    for name, functions in cute_functions.items():
        for function in functions:
            for node in ast.walk(function):
                if isinstance(node, (ast.If, ast.For, ast.While)):
                    for child in ast.walk(node):
                        assert not isinstance(child, (ast.Return, ast.Break, ast.Continue)), (
                            f"{name} has a dynamic early exit at line {child.lineno}"
                        )

    align_functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_align_prefetch_range"
    ]
    assert len(align_functions) == 1
    align = align_functions[0]
    top_level_returns = [node for node in align.body if isinstance(node, ast.Return)]
    assert len(top_level_returns) == 1
    assert align.body[-1] is top_level_returns[0]
    assert sum(isinstance(node, ast.Return) for node in ast.walk(align)) == 1


def test_w1_1_n01_l2_weight_prefetch_launch_compiles_with_cute_dsl():
    try:
        import cutlass
    except ImportError:
        pytest.skip("cutlass CuTe DSL is unavailable")
    from cutlass import DSLUserCodeError, Int32, Int64, Uint8, Uint64
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda
    from b12x._lib.utils.pointers import make_ptr
    from hyperflare_recipes.components._l2_prefetch_cute import L2WeightPrefetchLaunch

    launch = L2WeightPrefetchLaunch()

    def gmem_ptr():
        return make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)

    try:
        compiled = cute.compile(
            launch,
            gmem_ptr(),
            Int64(0),
            gmem_ptr(),
            Int64(0),
            gmem_ptr(),
            Int64(0),
            Uint64(250),
            Uint64(0),
            Int32(4),
            cuda.CUstream(0),
            options="--gpu-arch sm_121a --enable-tvm-ffi",
        )
    except DSLUserCodeError as error:
        pytest.fail(f"cute.compile rejected L2WeightPrefetchLaunch: {error}")
    assert compiled is not None
    assert callable(compiled)


def test_w1_03_same_handle_concurrent_launch_reservation_is_atomic(monkeypatch):
    import threading

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.stream_fork import cuda_work_quarantined

    launch_impl = side_streams._launch._init_fn
    join_impl = side_streams._join._init_fn
    env = _install_fake_side_stream_env(monkeypatch)
    assert not cuda_work_quarantined()

    entered = threading.Event()
    release = threading.Event()
    block_first = {"pending": True}

    def external_stream(handle, device=None):
        if int(handle) == 91 and block_first["pending"]:
            block_first["pending"] = False
            entered.set()
            if not release.wait(timeout=10):
                raise RuntimeError("timed out waiting to release stream setup")
        if int(handle) == 91:
            return env.aux_stream
        return env.aux_stream.__class__(int(handle))

    monkeypatch.setattr(torch.cuda, "ExternalStream", external_stream)

    run_calls = []

    def run(inputs, outputs):
        run_calls.append((tuple(inputs), tuple(outputs)))

    baseline = len(side_streams._TASKS)
    task = side_streams.register(
        run,
        "w1-03-reservation",
        torch.device("cuda", 0),
        low_priority=True,
    )
    handle = task.handle
    stream = task.stream_handle
    assert stream == 91
    anchor = torch.zeros((1,), dtype=torch.bfloat16)
    x = torch.zeros((4,), dtype=torch.bfloat16)
    y = torch.zeros((4,), dtype=torch.bfloat16)
    t1_errors = []
    t2_errors = []

    def thread1():
        try:
            launch_impl(anchor, [x], [y], handle, stream)
        except BaseException as error:
            t1_errors.append(error)

    def thread2():
        try:
            launch_impl(anchor, [x], [y], handle, stream)
        except BaseException as error:
            t2_errors.append(error)

    t1 = threading.Thread(target=thread1)
    t2 = threading.Thread(target=thread2)
    t1.start()
    try:
        assert entered.wait(timeout=10)
        assert handle in side_streams._PENDING_WORK
        assert isinstance(
            side_streams._PENDING_WORK[handle], side_streams._LaunchReservation
        )
        assert t1.is_alive()
        t2.start()
        t2.join(timeout=10)
        assert not t2.is_alive()
        assert len(t2_errors) == 1
        assert isinstance(t2_errors[0], RuntimeError)
        assert "still in flight" in str(t2_errors[0])
        assert not release.is_set()
        assert t1.is_alive()
    finally:
        release.set()
        t1.join(timeout=10)
        if t2.is_alive():
            t2.join(timeout=10)

    assert not t1.is_alive()
    assert not t1_errors
    assert len(run_calls) == 1
    work = side_streams._PENDING_WORK[handle]
    event = side_streams._EVENTS[handle]
    assert isinstance(work, side_streams._SideWork)
    assert work.event is event
    assert len(side_streams._TASKS) == baseline + 1
    with pytest.raises(RuntimeError, match="still in flight"):
        task.close()
    assert handle in side_streams._TASKS

    join_impl(anchor, [x], [y], handle)
    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS
    assert handle in side_streams._TASKS

    launch_impl(anchor, [x], [y], handle, stream)
    assert len(run_calls) == 2
    assert isinstance(side_streams._PENDING_WORK[handle], side_streams._SideWork)
    assert handle in side_streams._EVENTS
    join_impl(anchor, [x], [y], handle)
    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS
    task.close()
    assert handle not in side_streams._TASKS
    assert not cuda_work_quarantined()


def test_w1_03_launch_reservation_rolls_back_on_stream_acquisition_failure(monkeypatch):
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.stream_fork import cuda_work_quarantined

    launch_impl = side_streams._launch._init_fn
    join_impl = side_streams._join._init_fn
    env = _install_fake_side_stream_env(monkeypatch)
    assert not cuda_work_quarantined()

    fail = {"active": True}

    def external_stream(handle, device=None):
        if fail["active"]:
            raise RuntimeError("injected ExternalStream failure")
        if int(handle) == 91:
            return env.aux_stream
        return env.aux_stream.__class__(int(handle))

    monkeypatch.setattr(torch.cuda, "ExternalStream", external_stream)

    run_calls = []

    def run(inputs, outputs):
        run_calls.append((tuple(inputs), tuple(outputs)))

    baseline = len(side_streams._TASKS)
    task = side_streams.register(
        run,
        "w1-03-rollback",
        torch.device("cuda", 0),
        low_priority=True,
    )
    handle = task.handle
    stream = task.stream_handle
    assert stream == 91
    anchor = torch.zeros((1,), dtype=torch.bfloat16)
    x = torch.zeros((4,), dtype=torch.bfloat16)
    y = torch.zeros((4,), dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="injected ExternalStream failure"):
        launch_impl(anchor, [x], [y], handle, stream)
    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS
    assert handle in side_streams._TASKS
    assert len(run_calls) == 0
    assert not cuda_work_quarantined()

    fail["active"] = False
    launch_impl(anchor, [x], [y], handle, stream)
    assert isinstance(side_streams._PENDING_WORK[handle], side_streams._SideWork)
    assert handle in side_streams._EVENTS
    assert len(run_calls) == 1
    join_impl(anchor, [x], [y], handle)
    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS
    assert handle in side_streams._TASKS
    assert not cuda_work_quarantined()
    task.close()
    assert len(side_streams._TASKS) == baseline


@pytest.mark.parametrize("failure_point", ["frontend", "contract", "model"])
def test_w1_04_prepare_rank_post_try_finalization_failure_releases_l2_prefetches(
    monkeypatch, tmp_path, failure_point
):
    import gc
    import weakref

    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import mxfp4_indexer
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    env = _install_fake_side_stream_env(monkeypatch)
    l2pf = env.l2pf
    assert len(side_streams._TASKS) == 0

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1 << 30, 2 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(bootstrap, "release_unused", lambda: None)
    monkeypatch.setattr(bootstrap, "verified_file_asset", lambda path: {"path": str(path)})
    monkeypatch.setattr(mxfp4_indexer, "dsa_merge_state_zero_ranges", lambda device=None: ())
    monkeypatch.setattr(bootstrap, "declare_weights", lambda *args, **kwargs: object())

    injected = RuntimeError(f"{failure_point} boom")

    def fake_prepare_frontend(*args, **kwargs):
        if failure_point == "frontend":
            raise injected
        return {"eos_token_ids": [1]}

    def fake_prepare_contract(*args, **kwargs):
        if failure_point == "contract":
            raise injected
        return {"ok": True}

    def fake_prepared_model(*args, **kwargs):
        if failure_point == "model":
            raise injected
        return SimpleNamespace()

    monkeypatch.setattr(bootstrap, "prepare_frontend", fake_prepare_frontend)
    monkeypatch.setattr(bootstrap, "prepare_contract", fake_prepare_contract)
    monkeypatch.setattr(bootstrap, "PreparedModel", fake_prepared_model)

    class FinalizeSession:
        def __init__(self):
            self.frozen = False

        def freeze(self):
            self.frozen = True

    device = torch.device("cuda", 0)
    config = SimpleNamespace(
        context=4096,
        prefill_chunk_size=4096,
        image_concurrency=0,
        dspark=False,
        devices=(0,),
        expert_scale_compression=None,
        mla_compute_mode="auto",
        row_shard_prefill=False,
        row_shard_attention=False,
        packed_prefill=False,
        speculative_method=None,
        draft_body_quantization=None,
        draft_head_quantization=None,
        markov_head_quantization=None,
        prefill_capacities=(),
        headroom_bytes=0,
        compile_decoder=False,
        draft_prefix_selection=None,
        max_active=1,
        speculative_widths=(),
        speculative_token_capacity=0,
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
    tiered = SimpleNamespace(
        zero_ranges=lambda: (),
        resources=lambda: (),
        close_resources=lambda: (),
    )
    pool = SimpleNamespace(
        clear_for_preparation=lambda: None,
        backing=SimpleNamespace(nbytes=1024),
        memory_capacity=(SimpleNamespace(item=lambda: 1),),
    )
    weights = SimpleNamespace(
        allocated_bytes=0,
        steering=None,
        replicated_attention=None,
        embedding_host_region=None,
        vision_host_region=None,
    )
    completion = SimpleNamespace(nbytes=512, zero_ranges=lambda: ())
    arena = SimpleNamespace(nbytes=2048)
    layout = SimpleNamespace(row_bytes=256)
    requests = SimpleNamespace(pending_token="pending-token")
    snapshot = SimpleNamespace(name="snapshot")
    shard = SimpleNamespace(world_size=1, rank=0)
    metadata_path = tmp_path

    with FakeTensorMode():
        session = FinalizeSession()
        weight_session = _fake_linear_prefetch_weight(device)
        weight_forward = _fake_linear_prefetch_weight(device)
        tensor_refs = [
            weakref.ref(weight_session.weight.values),
            weakref.ref(weight_session.weight.scale_mma),
            weakref.ref(weight_forward.weight.values),
            weakref.ref(weight_forward.weight.scale_mma),
        ]
        pf_session = l2pf.PreparedL2Prefetch(
            l2pf.extract_linear_prefetch_tensors(weight_session),
            device=device,
            max_ns=8_000,
            purpose="ds41-l2-prefetch",
            session=session,
        )
        pf_forward = l2pf.PreparedL2Prefetch(
            l2pf.extract_linear_prefetch_tensors(weight_forward),
            device=device,
            max_ns=8_000,
            purpose="ds41-l2-prefetch",
            session=None,
        )
        assert pf_session.active and pf_forward.active
        handles = [pf_session.task.handle, pf_forward.task.handle]
        assert len(side_streams._TASKS) == 2
        forwards = {"decode": SimpleNamespace(entry_l2_prefetch=pf_forward)}
        guard = bootstrap._PreparedL2PrefetchGuard()
        guard.arm_session(session)
        guard.arm_forwards(forwards)
        finalize_kwargs = dict(
            l2_prefetch_guard=guard,
            config=config,
            rank=0,
            shard=shard,
            group=None,
            device=device,
            snapshot=snapshot,
            metadata_path=metadata_path,
            session=session,
            backing=(session,),
            pool=pool,
            graphs={},
            compiled={},
            tiered_export={},
            repack_resources=(),
            repack_scratch=None,
            buffers={},
            signatures={},
            forwards=forwards,
            requests=requests,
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
            load_engram_full=False,
            sharded_embedding=False,
            use_vp_sampling=False,
            layout=layout,
            bytes_per_page=1024,
            completion=completion,
            arena=arena,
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
            embedding_collective=None,
            small_peer_slab=None,
            push_v2_inbox=None,
            coordinator=None,
            speculation=None,
            confidence=None,
            grammar_delivery=None,
            h24_split_arrive=None,
            shared_mxfp8_head=False,
            packed_shapes=(),
            stream=object(),
            graph_pool=object(),
            tiered=tiered,
        )

        with pytest.raises(RuntimeError) as info:
            with guard:
                bootstrap._finalize_prepared_rank_model(**finalize_kwargs)
        assert info.value is injected
        assert session.frozen is True
        assert (guard.closer is not None) is (failure_point == "model")
        assert len(side_streams._TASKS) == 0
        assert all(handle not in side_streams._TASKS for handle in handles)
        assert l2pf.session_l2_prefetch_resources(session) == ()
        pf_session.close()
        pf_forward.close()
        del (
            weight_session,
            weight_forward,
            pf_session,
            pf_forward,
            forwards,
            guard,
            finalize_kwargs,
            session,
        )

    gc.collect()
    gc.collect()
    assert tensor_refs and all(ref() is None for ref in tensor_refs)


def test_w1_04_prepare_rank_guard_preserves_quarantine_and_transfers_ownership_on_success(
    monkeypatch,
):
    import gc
    import weakref

    from torch._subclasses.fake_tensor import FakeTensorMode

    from b12x.preparation import types as lifecycle_types
    from ignition.preparation.tuning_replicas import TuningComplete
    from hyperflare_recipes.components.stream_fork import (
        cuda_work_quarantined,
        quarantine_cuda_work,
    )
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    env = _install_fake_side_stream_env(monkeypatch)
    l2pf = env.l2pf
    side_streams = env.side_streams
    config = SimpleNamespace(
        sm103=None,
        autotune_effort="off",
        preparation_capabilities=None,
    )
    state = {}

    def fake_prepare_rank_impl(
        snapshot,
        config,
        *,
        rank,
        group,
        progress=None,
        core_storage=None,
        l2_prefetch_guard=None,
    ):
        assert l2_prefetch_guard is not None
        state["guard"] = l2_prefetch_guard
        l2_prefetch_guard.arm_session(state["session"])
        l2_prefetch_guard.arm_forwards(state["forwards"])
        if state["action"] == "raise":
            raise state["error"]
        closer = l2_prefetch_guard.build_closer()
        return SimpleNamespace(close_resources=(closer,))

    monkeypatch.setattr(bootstrap, "_prepare_rank_impl", fake_prepare_rank_impl)

    def make_case():
        class Session:
            pass

        session = Session()
        device = torch.device("cuda", 0)
        weight = _fake_linear_prefetch_weight(device)
        refs = [weakref.ref(weight.weight.values), weakref.ref(weight.weight.scale_mma)]
        pf = l2pf.PreparedL2Prefetch(
            l2pf.extract_linear_prefetch_tensors(weight),
            device=device,
            max_ns=8_000,
            purpose="ds41-l2-prefetch",
            session=session,
        )
        del weight
        forwards = {"decode": SimpleNamespace(entry_l2_prefetch=pf)}
        return session, pf, forwards, refs

    all_refs = []
    with FakeTensorMode():
        baseline = len(side_streams._TASKS)
        assert baseline == 0

        session1, pf1, forwards1, refs1 = make_case()
        all_refs.extend(refs1)
        handle1 = pf1.task.handle
        error1 = RuntimeError("quarantined failure")
        state.update(
            session=session1,
            forwards=forwards1,
            action="raise",
            error=error1,
        )
        quarantine_cuda_work("w1-04-quarantined")
        assert cuda_work_quarantined()
        try:
            with pytest.raises(RuntimeError) as info1:
                bootstrap.prepare_rank(Path("/unused"), config, rank=0, group=None)
            assert info1.value is error1
            assert handle1 in side_streams._TASKS
            assert len(side_streams._TASKS) == baseline + 1
            assert l2pf.session_l2_prefetch_resources(session1) == (pf1,)
            assert state["guard"]._disarmed is False
            assert state["guard"].closer is None
        finally:
            lifecycle_types._DRAIN_QUARANTINE.clear()
            owners = getattr(lifecycle_types, "_DRAIN_OWNERS", None)
            if owners is not None:
                owners.clear()
            if pf1.task is not None:
                try:
                    pf1.close()
                except BaseException:
                    pass
            side_streams._TASKS.pop(handle1, None)
            side_streams._EVENTS.pop(handle1, None)
            side_streams._PENDING_WORK.pop(handle1, None)
        assert not cuda_work_quarantined()
        assert handle1 not in side_streams._TASKS
        state.clear()
        del session1, pf1, forwards1, info1, error1

        session2, pf2, forwards2, refs2 = make_case()
        all_refs.extend(refs2)
        handle2 = pf2.task.handle
        error2 = TuningComplete("tuning complete")
        state.update(
            session=session2,
            forwards=forwards2,
            action="raise",
            error=error2,
        )
        with pytest.raises(TuningComplete) as info2:
            bootstrap.prepare_rank(Path("/unused"), config, rank=0, group=None)
        assert info2.value is error2
        assert not cuda_work_quarantined()
        assert handle2 not in side_streams._TASKS
        assert handle2 not in side_streams._EVENTS
        assert handle2 not in side_streams._PENDING_WORK
        assert len(side_streams._TASKS) == baseline
        assert l2pf.session_l2_prefetch_resources(session2) == ()
        assert state["guard"]._disarmed is False
        state.clear()
        del session2, pf2, forwards2, info2, error2

        session3, pf3, forwards3, refs3 = make_case()
        all_refs.extend(refs3)
        handle3 = pf3.task.handle
        state.update(session=session3, forwards=forwards3, action="success")
        model = bootstrap.prepare_rank(Path("/unused"), config, rank=0, group=None)
        assert state["guard"]._disarmed is True
        assert handle3 in side_streams._TASKS
        assert len(side_streams._TASKS) == baseline + 1
        assert l2pf.session_l2_prefetch_resources(session3) == (pf3,)
        assert len(model.close_resources) == 1
        for resource in model.close_resources:
            resource.close()
        assert handle3 not in side_streams._TASKS
        assert len(side_streams._TASKS) == baseline
        assert l2pf.session_l2_prefetch_resources(session3) == ()
        state.clear()
        del model, session3, pf3, forwards3

    gc.collect()
    gc.collect()
    assert all_refs and all(ref() is None for ref in all_refs)


def test_w1_04_prepare_rank_ast_enforces_guard_through_model_return():
    import ast
    from pathlib import Path

    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    tree = ast.parse(Path(bootstrap.__file__).read_text())
    top_level = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    prepare = top_level["prepare_rank"]
    impl = top_level["_prepare_rank_impl"]

    guard_with = None
    for node in ast.walk(prepare):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            context = item.context_expr
            if (
                isinstance(context, ast.Call)
                and isinstance(context.func, ast.Name)
                and context.func.id == "_PreparedL2PrefetchGuard"
                and isinstance(item.optional_vars, ast.Name)
            ):
                guard_with = (node, item)
                break
        if guard_with is not None:
            break
    assert guard_with is not None
    with_node, guard_item = guard_with
    guard_name = guard_item.optional_vars.id

    impl_calls = [
        node
        for node in ast.walk(with_node)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_prepare_rank_impl"
    ]
    assert len(impl_calls) == 1
    impl_call = impl_calls[0]
    guard_kwargs = {kw.arg: kw.value for kw in impl_call.keywords if kw.arg is not None}
    assert isinstance(guard_kwargs.get("l2_prefetch_guard"), ast.Name)
    assert guard_kwargs["l2_prefetch_guard"].id == guard_name

    assignments = [
        node
        for node in ast.walk(with_node)
        if isinstance(node, ast.Assign) and node.value is impl_call
    ]
    assert len(assignments) == 1
    assert isinstance(assignments[0].targets[0], ast.Name)
    model_name = assignments[0].targets[0].id

    disarm_calls = [
        node
        for node in ast.walk(prepare)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == guard_name
        and node.func.attr == "disarm"
    ]
    assert len(disarm_calls) == 1
    disarm_call = disarm_calls[0]
    assert disarm_call.lineno > impl_call.lineno
    assert any(
        isinstance(node, ast.Return)
        and isinstance(node.value, ast.Name)
        and node.value.id == model_name
        and node.lineno > disarm_call.lineno
        for node in ast.walk(prepare)
    )

    arm_calls = []
    impl_disarm_calls = []
    for node in ast.walk(impl):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr == "disarm":
            impl_disarm_calls.append(node)
        if node.func.attr in {"arm_session", "arm_forwards"}:
            arg_names = [
                arg.id for arg in node.args if isinstance(arg, ast.Name)
            ]
            arm_calls.append((node.func.attr, arg_names))
    assert not impl_disarm_calls
    assert ("arm_session", ["session"]) in arm_calls
    assert ("arm_forwards", ["forwards"]) in arm_calls


def test_w1_03_competing_terminal_joins_and_waits_are_rejected_while_retiring(monkeypatch):
    import threading

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.stream_fork import cuda_work_quarantined

    launch_impl = side_streams._launch._init_fn
    join_impl = side_streams._join._init_fn
    wait_on_impl = side_streams._wait_on._init_fn
    env = _install_fake_side_stream_env(monkeypatch)
    monkeypatch.setattr(side_streams, "_RETIRING_EVENTS", set())
    assert not cuda_work_quarantined()

    baseline = len(side_streams._TASKS)
    task = side_streams.register(
        lambda inputs, outputs: None,
        "w1-03-retiring-races",
        torch.device("cuda", 0),
        low_priority=True,
    )
    handle = task.handle
    stream = task.stream_handle
    assert stream == 91
    anchor = torch.zeros((1,), dtype=torch.bfloat16)
    x = torch.zeros((4,), dtype=torch.bfloat16)
    y = torch.zeros((4,), dtype=torch.bfloat16)
    cuda_dep = SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))

    launch_impl(anchor, [x], [y], handle, stream)
    ev_a = side_streams._EVENTS[handle]
    assert isinstance(side_streams._PENDING_WORK[handle], side_streams._SideWork)

    join_entered = threading.Event()
    join_release = threading.Event()
    paused_join_events = []
    pause_join = {"active": True}
    real_main_wait_event = env.main_stream.wait_event

    def gated_main_wait_event(event):
        if pause_join["active"]:
            pause_join["active"] = False
            paused_join_events.append(event)
            join_entered.set()
            if not join_release.wait(timeout=10):
                raise RuntimeError("timed out waiting to release join")
        real_main_wait_event(event)

    monkeypatch.setattr(env.main_stream, "wait_event", gated_main_wait_event)

    t1_errors = []

    def thread1():
        try:
            join_impl(anchor, [x], [y], handle)
        except BaseException as error:
            t1_errors.append(error)

    t1 = threading.Thread(target=thread1)
    t1.start()
    try:
        assert join_entered.wait(timeout=10)
        assert t1.is_alive()
        assert paused_join_events == [ev_a]
        work_a = side_streams._PENDING_WORK[handle]
        assert work_a.retiring is True

        t2_errors = []

        def thread2():
            try:
                join_impl(anchor, [x], [y], handle)
            except BaseException as error:
                t2_errors.append(error)

        t2 = threading.Thread(target=thread2)
        t2.start()
        t2.join(timeout=10)
        assert not t2.is_alive()
        assert len(t2_errors) == 1
        assert isinstance(t2_errors[0], RuntimeError)
        assert "already retiring" in str(t2_errors[0])

        for retire in (True, False):
            with pytest.raises(RuntimeError, match="already retiring"):
                wait_on_impl(cuda_dep, [y], handle, 4321, retire)

        with pytest.raises(RuntimeError, match="still in flight"):
            launch_impl(anchor, [x], [y], handle, stream)
    finally:
        join_release.set()
        t1.join(timeout=10)

    assert not t1.is_alive()
    assert not t1_errors
    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS
    assert handle in side_streams._TASKS
    assert not cuda_work_quarantined()

    # Launch B uses the same handle, then a terminal wait_on retires it while a
    # competing join observes the retiring guard.
    launch_impl(anchor, [x], [y], handle, stream)
    ev_b = side_streams._EVENTS[handle]
    work_b = side_streams._PENDING_WORK[handle]
    assert isinstance(work_b, side_streams._SideWork)
    assert ev_b is not ev_a

    wait_target = env.aux_stream.__class__(4321)
    wait_entered = threading.Event()
    wait_release = threading.Event()
    paused_wait_events = []
    pause_wait = {"active": True}
    real_wait_target_wait_event = wait_target.wait_event

    def gated_wait_target_wait_event(event):
        if pause_wait["active"]:
            pause_wait["active"] = False
            paused_wait_events.append(event)
            wait_entered.set()
            if not wait_release.wait(timeout=10):
                raise RuntimeError("timed out waiting to release wait_on")
        real_wait_target_wait_event(event)

    wait_target.wait_event = gated_wait_target_wait_event

    def external_stream(stream_handle, device=None):
        if int(stream_handle) == 4321:
            return wait_target
        if int(stream_handle) == 91:
            return env.aux_stream
        return env.aux_stream.__class__(int(stream_handle))

    monkeypatch.setattr(torch.cuda, "ExternalStream", external_stream)

    wait_errors = []

    def wait_thread():
        try:
            wait_on_impl(cuda_dep, [y], handle, 4321, True)
        except BaseException as error:
            wait_errors.append(error)

    wt = threading.Thread(target=wait_thread)
    wt.start()
    try:
        assert wait_entered.wait(timeout=10)
        assert wt.is_alive()
        assert paused_wait_events == [ev_b]
        assert side_streams._PENDING_WORK[handle] is work_b
        assert work_b.retiring is True

        with pytest.raises(RuntimeError, match="already retiring"):
            join_impl(anchor, [x], [y], handle)
        for retire in (True, False):
            with pytest.raises(RuntimeError, match="already retiring"):
                wait_on_impl(cuda_dep, [y], handle, 4321, retire)
        with pytest.raises(RuntimeError, match="still in flight"):
            launch_impl(anchor, [x], [y], handle, stream)
    finally:
        wait_release.set()
        wt.join(timeout=10)

    assert not wt.is_alive()
    assert not wait_errors
    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS
    assert handle in side_streams._TASKS
    assert not cuda_work_quarantined()
    task.close()
    assert len(side_streams._TASKS) == baseline


def test_w1_03_stale_retirement_cannot_erase_reused_handle_launch(monkeypatch):
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components import stream_fork
    from hyperflare_recipes.components.stream_fork import (
        cuda_work_quarantined,
        forward_execution,
    )

    launch_impl = side_streams._launch._init_fn
    join_impl = side_streams._join._init_fn
    _install_fake_side_stream_env(monkeypatch)
    monkeypatch.setattr(side_streams, "_RETIRING_EVENTS", set())
    assert not cuda_work_quarantined()

    baseline = len(side_streams._TASKS)
    task = side_streams.register(
        lambda inputs, outputs: None,
        "w1-03-stale-retirement",
        torch.device("cuda", 0),
        low_priority=True,
    )
    handle = task.handle
    stream = task.stream_handle
    assert stream == 91
    anchor = torch.zeros((1,), dtype=torch.bfloat16)
    x = torch.zeros((4,), dtype=torch.bfloat16)
    y = torch.zeros((4,), dtype=torch.bfloat16)

    launch_impl(anchor, [x], [y], handle, stream)
    work_a = side_streams._PENDING_WORK[handle]
    ev_a = side_streams._EVENTS[handle]
    assert isinstance(work_a, side_streams._SideWork)
    join_impl(anchor, [x], [y], handle)
    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS

    abort_context = getattr(stream_fork, "_FORWARD_ABORTS", None)
    if abort_context is None:
        from ignition.preparation import compilation

        abort_context = compilation._FORWARD_ABORTS

    with forward_execution(task):
        launch_impl(anchor, [x], [y], handle, stream)
        work_b = side_streams._PENDING_WORK[handle]
        ev_b = side_streams._EVENTS[handle]
        assert isinstance(work_b, side_streams._SideWork)
        assert work_b is not work_a
        assert ev_b is not ev_a

        assert side_streams._retire_task(
            handle, expected_work=work_a, expected_event=ev_a
        ) is False
        assert side_streams._retire_task(
            handle, expected_work=None, expected_event=ev_a
        ) is False
        assert len(side_streams._EVENTS) == 1
        assert side_streams._EVENTS[handle] is ev_b
        assert len(side_streams._PENDING_WORK) == 1
        assert side_streams._PENDING_WORK[handle] is work_b
        pending = abort_context.get()
        assert pending is not None
        assert (side_streams._abort_task, (handle, work_b)) in pending

        join_impl(anchor, [x], [y], handle)
        assert (side_streams._abort_task, (handle, work_b)) not in pending

    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS
    assert handle in side_streams._TASKS
    assert not cuda_work_quarantined()
    task.close()
    assert len(side_streams._TASKS) == baseline


def test_w1_03_delayed_stream_exit_failure_cannot_abort_reused_handle_launch(monkeypatch):
    import threading

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components import stream_fork
    from hyperflare_recipes.components.stream_fork import (
        cuda_work_quarantined,
        forward_execution,
    )

    launch_impl = side_streams._launch._init_fn
    join_impl = side_streams._join._init_fn
    _install_fake_side_stream_env(monkeypatch)
    monkeypatch.setattr(side_streams, "_RETIRING_EVENTS", set())
    assert not cuda_work_quarantined()

    stream_exit_configs = []

    class ControlledStreamContext:
        def __init__(self, stream, config):
            self.stream = stream
            self.config = config

        def __enter__(self):
            return self.stream

        def __exit__(self, *exc):
            config = self.config
            if config.get("pause"):
                config["entered"].set()
                if not config["release"].wait(timeout=10):
                    raise RuntimeError("timed out waiting to release stream exit")
            error = config.get("error")
            if error is not None:
                raise error
            return False

    def make_stream_context(stream):
        config = stream_exit_configs.pop(0) if stream_exit_configs else {}
        return ControlledStreamContext(stream, config)

    monkeypatch.setattr(torch.cuda, "stream", make_stream_context)

    baseline = len(side_streams._TASKS)
    task = side_streams.register(
        lambda inputs, outputs: None,
        "w1-03-delayed-stream-exit",
        torch.device("cuda", 0),
        low_priority=True,
    )
    handle = task.handle
    stream = task.stream_handle
    assert stream == 91
    anchor = torch.zeros((1,), dtype=torch.bfloat16)
    x = torch.zeros((4,), dtype=torch.bfloat16)
    y = torch.zeros((4,), dtype=torch.bfloat16)

    # Sub-case A: the event stays hidden until stream exit succeeds, so a
    # failing stream exit aborts only its own launch and drains cleanly.
    entered_a = threading.Event()
    release_a = threading.Event()
    stream_exit_configs.append(
        {
            "pause": True,
            "entered": entered_a,
            "release": release_a,
            "error": RuntimeError("stream exit boom"),
        }
    )
    errors_a = []

    def launch_a():
        try:
            launch_impl(anchor, [x], [y], handle, stream)
        except BaseException as error:
            errors_a.append(error)

    t_a = threading.Thread(target=launch_a)
    t_a.start()
    try:
        assert entered_a.wait(timeout=10)
        assert t_a.is_alive()
        assert handle not in side_streams._EVENTS
        assert handle in side_streams._PENDING_WORK
        work_a = side_streams._PENDING_WORK[handle]
        assert isinstance(work_a, side_streams._SideWork)
        with pytest.raises(RuntimeError, match="without a preceding launch"):
            join_impl(anchor, [x], [y], handle)
        with pytest.raises(RuntimeError, match="still in flight"):
            launch_impl(anchor, [x], [y], handle, stream)
    finally:
        release_a.set()
        t_a.join(timeout=10)

    assert not t_a.is_alive()
    assert len(errors_a) == 1
    assert isinstance(errors_a[0], RuntimeError)
    assert "stream exit boom" in str(errors_a[0])
    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS
    assert handle in side_streams._TASKS
    assert not cuda_work_quarantined()

    launch_impl(anchor, [x], [y], handle, stream)
    assert handle in side_streams._EVENTS
    assert isinstance(side_streams._PENDING_WORK[handle], side_streams._SideWork)
    join_impl(anchor, [x], [y], handle)
    assert handle not in side_streams._PENDING_WORK
    assert handle not in side_streams._EVENTS
    assert not cuda_work_quarantined()

    # Sub-case B: a competing retirement lets Launch B reuse the handle before
    # Launch A's delayed stream exit fails; neither the stale expected_work
    # abort nor the stale bound tuple abort may drain or retire Launch B.
    entered_b_a = threading.Event()
    release_b_a = threading.Event()
    stream_exit_configs.append(
        {
            "pause": True,
            "entered": entered_b_a,
            "release": release_b_a,
            "error": RuntimeError("delayed stream exit boom"),
        }
    )
    errors_a.clear()

    t_a = threading.Thread(target=launch_a)
    t_a.start()
    try:
        assert entered_b_a.wait(timeout=10)
        assert t_a.is_alive()
        assert handle not in side_streams._EVENTS
        work_a = side_streams._PENDING_WORK[handle]
        assert isinstance(work_a, side_streams._SideWork)
        assert work_a.event is not None
        assert side_streams._retire_task(
            handle, expected_work=work_a, expected_event=work_a.event
        ) is True
        assert handle not in side_streams._PENDING_WORK
        assert handle not in side_streams._EVENTS

        abort_context = getattr(stream_fork, "_FORWARD_ABORTS", None)
        if abort_context is None:
            from ignition.preparation import compilation

            abort_context = compilation._FORWARD_ABORTS

        with forward_execution(task):
            launch_impl(anchor, [x], [y], handle, stream)
            work_b = side_streams._PENDING_WORK[handle]
            ev_b = side_streams._EVENTS[handle]
            assert isinstance(work_b, side_streams._SideWork)
            assert work_b is not work_a
            assert ev_b is not work_a.event
            pending = abort_context.get()
            assert pending is not None
            assert (side_streams._abort_task, (handle, work_b)) in pending

            release_b_a.set()
            t_a.join(timeout=10)
            assert not t_a.is_alive()
            assert len(errors_a) == 1
            assert isinstance(errors_a[0], RuntimeError)
            assert "delayed stream exit boom" in str(errors_a[0])

            side_streams._abort_task(
                (handle, work_a), RuntimeError("stale bound abort")
            )

            assert len(side_streams._EVENTS) == 1
            assert side_streams._EVENTS[handle] is ev_b
            assert len(side_streams._PENDING_WORK) == 1
            assert side_streams._PENDING_WORK[handle] is work_b
            assert (side_streams._abort_task, (handle, work_b)) in pending
            assert not cuda_work_quarantined()

            join_impl(anchor, [x], [y], handle)
            assert (side_streams._abort_task, (handle, work_b)) not in pending

        assert handle not in side_streams._PENDING_WORK
        assert handle not in side_streams._EVENTS
        assert handle in side_streams._TASKS
        assert not cuda_work_quarantined()
    finally:
        release_b_a.set()
        t_a.join(timeout=10)

    task.close()
    assert len(side_streams._TASKS) == baseline
