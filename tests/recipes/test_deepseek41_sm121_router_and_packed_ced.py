# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for SM121 48-SM FusedRouterTopK wiring and B>1 packed CED prefill."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import moe as moe_mod
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41 import decoder as decoder_mod
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy


def test_sm121_roce_tp4_policy_enables_fused_router_and_uncapped_packed_prefill():
    policy = DeepSeek41TP3Policy.resolve(
        world_size=4,
        is_sm121=True,
        is_roce=True,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=False,
        dspark=True,
        vocabulary_parallel_sampling=True,
    )
    assert policy.decode.roce_l2_prefetch is True
    assert policy.decode.fused_router_topk is True
    assert policy.prefill.packed_prefill_max_tokens is None


def test_supports_and_can_use_fused_router_topk_guards(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 1))
    assert moe_mod.supports_fused_router_topk("cuda:0", max_rows=16, hidden=5120, experts=256, top_k=8) is True
    assert moe_mod.supports_fused_router_topk("cpu") is False
    assert moe_mod.supports_fused_router_topk("cuda:0", max_rows=33) is False
    assert moe_mod.supports_fused_router_topk("cuda:0", hidden=60) is False

    policy = DeepSeek41TP3Policy.resolve(
        world_size=4,
        is_sm121=True,
        is_roce=True,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=False,
        dspark=True,
        vocabulary_parallel_sampling=True,
    )
    weights_experts = SimpleNamespace(router=torch.zeros((256, 5120), dtype=torch.bfloat16))
    assert decoder_mod._can_use_fused_router_topk(
        policy=policy,
        use_ffn_fused_mhc=True,
        tokens=8,
        device=torch.device("cuda:0"),
        experts=256,
        top_k=8,
        weights_experts=weights_experts,
    ) is True
    assert decoder_mod._can_use_fused_router_topk(
        policy=policy,
        use_ffn_fused_mhc=True,
        tokens=17,
        device=torch.device("cuda:0"),
        experts=256,
        top_k=8,
        weights_experts=weights_experts,
    ) is False
    assert decoder_mod._can_use_fused_router_topk(
        policy=policy,
        use_ffn_fused_mhc=False,
        tokens=8,
        device=torch.device("cuda:0"),
        experts=256,
        top_k=8,
        weights_experts=weights_experts,
    ) is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 9))
    assert moe_mod.supports_fused_router_topk("cuda:0") is False
    assert decoder_mod._can_use_fused_router_topk(
        policy=policy,
        use_ffn_fused_mhc=True,
        tokens=8,
        device=torch.device("cuda:0"),
        experts=256,
        top_k=8,
        weights_experts=weights_experts,
    ) is False


def test_fused_router_closer_and_session_cleanup_are_idempotent():
    class _Session:
        pass

    sess = _Session()
    handle = 777_701
    with moe_mod._FUSED_ROUTER_TOPK_LOCK:
        moe_mod._FUSED_ROUTER_TOPK_RUNNERS[handle] = object()
        moe_mod._register_session_fused_router_handle_locked(sess, handle)

    closed_flags: list[int] = []

    class _FakeRouter:
        def close(self):
            closed_flags.append(1)

    closer = moe_mod.FusedRouterCloser(session=sess, resources=(_FakeRouter(),))
    closer.close()
    closer.close()  # idempotent
    assert handle not in moe_mod._FUSED_ROUTER_TOPK_RUNNERS
    assert len(closed_flags) == 1


def test_b4_packed_ced_suffix_compacts_per_request_metadata_and_steering():
    batch = 4
    total_tokens = 2048
    lengths = [512, 80, 300, 128]
    starts = [1000, 200, 5000, 0]
    meta = Metadata.allocate(total_tokens, batch, 16, "cpu", samples=batch, max_query_tokens=512, steering=True)
    meta.starts.copy_(torch.tensor(starts, dtype=torch.int32))
    meta.lengths.copy_(torch.tensor(lengths, dtype=torch.int32))
    qsl = torch.tensor([0, 512, 592, 892, 1020], dtype=torch.int32)
    meta.query_start_loc.copy_(qsl)
    meta.page_table.copy_(torch.arange(batch * 16, dtype=torch.int32).view(batch, 16))
    for req in range(batch):
        lo, hi = int(qsl[req]), int(qsl[req + 1])
        meta.token_ids[lo:hi] = torch.arange(req * 10000, req * 10000 + (hi - lo), dtype=torch.int64)
        meta.positions[lo:hi] = torch.arange(starts[req], starts[req] + (hi - lo), dtype=torch.int32)
        meta.steering_scale[lo:hi] = float(req + 1)
    meta.sample_indices.copy_(torch.tensor([511, 591, 891, 1019], dtype=torch.int64))
    meta.live_counts.copy_(torch.tensor([1020, batch], dtype=torch.int32))

    packing = PreparedDecoderSuffix(meta, window=128)
    suffix = packing.begin(meta)
    sm = suffix.metadata

    assert packing.batch == 4
    assert packing.suffix_tokens == 512
    assert sm.lengths.tolist() == [128, 80, 128, 128]
    assert sm.query_start_loc.tolist() == [0, 128, 208, 336, 464]
    assert sm.starts.tolist() == [1000 + 384, 200, 5000 + 172, 0]
    assert suffix.replay_start.tolist() == [1000 + 384, 0, 5000 + 172, 0]
    assert sm.sample_indices.tolist() == [127, 207, 335, 463]
    assert int(sm.live_counts[0]) == 464
    # Verify per-request token & steering isolation across compacted suffix slices.
    assert sm.token_ids[0].item() == 384
    assert sm.token_ids[127].item() == 511
    assert sm.token_ids[128].item() == 10000
    assert sm.token_ids[207].item() == 10079
    assert sm.token_ids[208].item() == 20000 + 172
    assert sm.steering_scale[0].item() == pytest.approx(1.0)
    assert sm.steering_scale[128].item() == pytest.approx(2.0)
    assert sm.steering_scale[208].item() == pytest.approx(3.0)
    assert sm.steering_scale[336].item() == pytest.approx(4.0)
    assert sm.positions[464:].eq(-1).all()
    assert sm.steering_scale[464:].eq(0.0).all()
