# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU tests for DeepSeek-V4.1 hub-and-spoke (AFD) policy, adapters, and contracts."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters, VisionParameters
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.speculation import PreparedStochasticVerification
from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularyBlockVerification
from hyperflare_recipes.recipes.deepseek41 import afd
from hyperflare_recipes.recipes.deepseek41 import bootstrap
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _has_real_moonvit_weights,
    _preparation_identity_payload,
    build_forward_namespace,
)
from hyperflare_recipes.recipes.deepseek41.dfly2 import PreparedDFly2Draft
from hyperflare_recipes.recipes.deepseek41.exl3 import Exl3CheckpointBytes
from hyperflare_recipes.recipes.deepseek41.recipe import (
    RECIPE,
    DeepSeek41Checkpoint,
    DeepSeek41Parameters,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy


def _sm12_gpus(capability: tuple[int, int], count: int = 1):
    from ignition import planning

    return tuple(
        planning.Gpu(i, "GPU", f"GPU-{i}", 96 << 30, 90 << 30, capability)
        for i in range(count)
    )


def _sample_exl3_estimate() -> Exl3CheckpointBytes:
    routed_sharded = 158 << 30
    routed_replicated = 256 << 20
    return Exl3CheckpointBytes(
        backbone_sharded_group_bytes=4 << 30,
        backbone_sharded_head_bytes=1 << 30,
        backbone_sharded_inter_bytes=routed_sharded + (2 << 30),
        backbone_sharded_engram_bytes=2 << 30,
        backbone_replicated_bytes=routed_replicated + (6 << 30),
        backbone_routed_sharded_bytes=routed_sharded,
        backbone_routed_replicated_bytes=routed_replicated,
        draft_sharded_group_bytes=512 << 20,
        draft_sharded_inter_bytes=512 << 20,
        draft_main_proj_bytes=128 << 20,
        draft_markov_head_bytes=129280 * 256 * 2,
        draft_replicated_bytes=512 << 20,
        draft_routed_replicated_bytes=16 << 20,
        num_layers=40,
        draft_layers=3,
        hidden_size=5120,
        vocab_size=129280,
        o_groups=8,
        o_lora_rank=1024,
        group_width=4096,
        vision_replicated_bytes=1 << 30,
        draft_confidence_head_bytes=4 << 20,
    )


def _exl3_checkpoint() -> DeepSeek41Checkpoint:
    est = _sample_exl3_estimate()
    return DeepSeek41Checkpoint(
        alias="ds41-exl3",
        repository="org/ds41-exl3",
        revision="1de5e12afe36",
        architecture="DeepseekV41ForCausalLM",
        stored_bytes=est.device_bytes,
        device_bytes=est.device_bytes,
        draft_bytes=est.draft_bytes,
        scale_compressed_device_bytes={},
        exl3_codebook="mul1",
        exl3_replicated_bytes=est.backbone_replicated_bytes,
        exl3_draft_replicated_bytes=est.draft_replicated_bytes,
        exl3_estimate=est,
    )


class _PreparedFakeComposition:
    """Minimal object satisfying Ignition's PreparedComposition contract."""

    def __init__(self, name: str):
        self._name = name
        self._call = SimpleNamespace(
            run=object(),
            benchmark_producers=(lambda: None,),
            validate=lambda _ref, _out: True,
            close=None,
            restore=None,
        )

    def identity(self):
        return {"forward": self._name, "children": ()}

    def prepared_call(self):
        return self._call


def test_hub_spoke_topology_core_v2_metadata_and_proto_validation():
    topo = afd.HubSpokeTopology(expert_tp=2)
    assert topo.physical_world == 3
    assert topo.model_tp == 1
    assert topo.expert_tp == 2
    assert topo.peer_intermediate_size == 1152
    assert topo.engram_owner_ranks == (0,)
    assert topo.hadamard_aligned is True
    assert topo.rank_role(0) == afd.RANK_ROLE_COORDINATOR
    assert topo.rank_role(1) == afd.RANK_ROLE_COMPUTE_PEER
    assert topo.rank_role(2) == afd.RANK_ROLE_COMPUTE_PEER
    assert topo.expert_rank(1) == 0
    assert topo.expert_rank(2) == 1
    with pytest.raises(ValueError, match="not a compute peer"):
        topo.expert_rank(0)

    # Core v2 Cluster metadata omits engram_owner_ranks; Engram carries owner_ranks separately.
    cluster_meta = topo.to_cluster_metadata("exp-1")
    assert "engram_owner_ranks" not in cluster_meta
    assert cluster_meta == {
        "topology": "TOPOLOGY_HUB_SPOKE",
        "world": 3,
        "peer_group_size": 2,
        "rank_roles": (
            "RANK_ROLE_COORDINATOR",
            "RANK_ROLE_COMPUTE_PEER",
            "RANK_ROLE_COMPUTE_PEER",
        ),
        "export_id": "exp-1",
    }
    assert topo.to_engram_metadata() == {"owner_ranks": [0]}
    assert topo.to_deployment_metadata(((12, 0), (12, 1), (12, 1))) == {
        "rank_architectures": [
            {"architecture": [12, 0]},
            {"architecture": [12, 1]},
            {"architecture": [12, 1]},
        ]
    }
    assert topo.to_rank_metadata(0) == {"role": "RANK_ROLE_COORDINATOR"}
    assert topo.to_rank_metadata(1) == {"role": "RANK_ROLE_COMPUTE_PEER"}

    # Proto binding validator rejects stale bindings and accepts matching Core v2 bindings.
    stale_pb2 = SimpleNamespace(
        Cluster=SimpleNamespace(DESCRIPTOR=SimpleNamespace(fields_by_name={"world": object()})),
        Engram=SimpleNamespace(DESCRIPTOR=SimpleNamespace(fields_by_name={"tables": object()})),
    )
    with pytest.raises(RuntimeError, match="missing Core v2 hub-spoke schema bindings"):
        afd.validate_runtime_core_proto_bindings(stale_pb2)

    valid_pb2 = SimpleNamespace(
        ClusterTopology=SimpleNamespace(TOPOLOGY_HUB_SPOKE=2),
        RankRole=SimpleNamespace(RANK_ROLE_COORDINATOR=1, RANK_ROLE_COMPUTE_PEER=2),
        Cluster=SimpleNamespace(
            DESCRIPTOR=SimpleNamespace(
                fields_by_name={"world": object(), "topology": object(), "peer_group_size": object(), "rank_roles": object()}
            )
        ),
        Engram=SimpleNamespace(
            DESCRIPTOR=SimpleNamespace(fields_by_name={"tables": object(), "owner_ranks": object()})
        ),
    )
    afd.validate_runtime_core_proto_bindings(valid_pb2)

    with pytest.raises(ValueError, match="model_tp == 1"):
        afd.HubSpokeTopology(expert_tp=2, model_tp=2)
    with pytest.raises(ValueError, match="expert_tp >= 1"):
        afd.HubSpokeTopology(expert_tp=0)
    with pytest.raises(ValueError, match="exceeds 16"):
        afd.HubSpokeTopology(expert_tp=16)


def test_strict_capability_validation_and_w4a16_ep_plan_qualification():
    # Symmetric EXL3 TP4 rejected both with default expert_tp=None and mismatched expert_tp=2.
    with pytest.raises(ValueError, match="divisible"):
        afd.validate_afd_capability(
            topology_kind="tensor_parallel",
            quant_format="exl3",
            world_size=4,
            device_arch=(12, 1),
        )
    with pytest.raises(ValueError, match="must match world_size"):
        afd.validate_afd_capability(
            topology_kind="tensor_parallel",
            quant_format="exl3",
            world_size=4,
            expert_tp=2,
            device_arch=(12, 1),
        )
    # Hub-spoke EXL3 with 4 peers (2304 % 512 != 0) and 16 peers (world 17 > 16) rejected.
    with pytest.raises(ValueError, match="divisible"):
        afd.validate_afd_capability(
            topology_kind="hub_spoke",
            quant_format="exl3",
            world_size=5,
            expert_tp=4,
        )
    with pytest.raises(ValueError, match="must be in 1..16"):
        afd.validate_afd_capability(
            topology_kind="hub_spoke",
            quant_format="mxfp4",
            world_size=17,
            expert_tp=16,
        )
    # SM89 coordinator with SM103 EXL3 peers rejected.
    with pytest.raises(ValueError, match="architecture"):
        afd.validate_afd_capability(
            topology_kind="hub_spoke",
            quant_format="exl3",
            world_size=3,
            expert_tp=2,
            coordinator_arch=(8, 9),
            peer_arch=(10, 3),
        )
    # SM89 TP8 rejects EXL3 and DFly2.
    with pytest.raises(ValueError, match="architecture|SM89 TP8"):
        afd.validate_afd_capability(
            topology_kind="tensor_parallel",
            quant_format="exl3",
            world_size=8,
            expert_tp=8,
            device_arch=(8, 9),
        )
    with pytest.raises(ValueError, match="SM89 TP8"):
        afd.validate_afd_capability(
            topology_kind="tensor_parallel",
            quant_format="mxfp4",
            speculative_method="dfly2",
            world_size=8,
            expert_tp=8,
            device_arch=(8, 9),
        )
    # Model family guard.
    with pytest.raises(ValueError, match="parameterize other model architectures"):
        afd.DeepSeek41AfdPolicy.resolve(model_family="other_family")

    # Recipe validate rejects 4 EXL3 peers and 16 peers.
    ckpt = _exl3_checkpoint()
    base = DeepSeek41Parameters(
        speculation=SpeculationParameters(
            draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
        ),
        vision=VisionParameters(),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
    )
    with pytest.raises(UsageError, match="divisible"):
        replace(base, hub_spoke_peers=4).validate(
            ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=replace(base, hub_spoke_peers=4), gpus=_sm12_gpus((12, 0), 1), world_size=1)
        )
    with pytest.raises(ValueError, match="0..15"):
        replace(base, hub_spoke_peers=16)

    # EP qualification requires an actual prepared W4A16 + BF16 weight plan.
    assert afd.supports_expert_parallel("mxfp4") is False
    assert afd.supports_expert_parallel("exl3") is False
    assert afd.supports_expert_parallel("trellismx") is False

    w4a16_plan = SimpleNamespace(quant_modes=("w4a16",), io_dtype="bfloat16", bit_width=3)
    a8_plan = SimpleNamespace(quant_modes=("w4a8",), io_dtype="bfloat16", bit_width=4)
    fp8_act_plan = SimpleNamespace(quant_modes=("w4a16",), io_dtype="float8_e4m3fn", bit_width=4)
    rot_plan = SimpleNamespace(quant_modes=("w4a16",), io_dtype="bfloat16", bit_width=4, full_rotation=True)
    bad_bits_plan = SimpleNamespace(quant_modes=("w4a16",), io_dtype="bfloat16", bit_width=1.5)

    assert afd.supports_expert_parallel("exl3", weight_plan=w4a16_plan) is True
    assert afd.supports_expert_parallel("mxfp4", weight_plan=w4a16_plan) is True
    assert afd.supports_expert_parallel("exl3", full_rotation=True, weight_plan=w4a16_plan) is False
    assert afd.supports_expert_parallel("trellismx", weight_plan=w4a16_plan) is False
    assert afd.supports_expert_parallel("mxfp4", weight_plan=a8_plan) is False
    assert afd.supports_expert_parallel("exl3", weight_plan=fp8_act_plan) is False
    assert afd.supports_expert_parallel("exl3", weight_plan=rot_plan) is False
    assert afd.supports_expert_parallel("exl3", weight_plan=bad_bits_plan) is False


def test_role_specific_rank_assignments_and_weight_ownership(monkeypatch):
    policy = afd.DeepSeek41AfdPolicy.resolve(
        expert_tp=2,
        coordinator_arch=(12, 0),
        peer_arch=(12, 1),
        image_concurrency=4,
        quant_format="exl3",
    )
    ckpt = _exl3_checkpoint()
    est = ckpt.exl3_estimate
    spec = SpeculationParameters(
        draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
    )
    coord_params = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(image_concurrency=4),
        mla_compute_mode="auto",
        copy_drafting=True,
        vocabulary_parallel_sampling=True,
        hub_spoke_peers=2,
        hub_spoke_role=afd.RANK_ROLE_COORDINATOR,
        hub_spoke_coordinator_arch=(12, 0),
        hub_spoke_peer_arch=(12, 1),
    )
    peer_params = replace(
        coord_params,
        hub_spoke_role=afd.RANK_ROLE_COMPUTE_PEER,
        vision=VisionParameters(language_model_only=True, image_concurrency=0),
    )

    # Multi-device tuple rejected by single-rank PreparationConfig.
    with pytest.raises(ValueError, match="build_hub_spoke_rank_assignments"):
        PreparationConfig(
            parameters=coord_params,
            devices=(0, 1, 2),
            preparation_capabilities=((12, 0), (12, 1), (12, 1)),
        )

    coord_cfg = PreparationConfig(
        parameters=coord_params,
        devices=(0,),
        is_exl3=True,
        preparation_capabilities=((12, 0),),
        policy=policy.base,
        hub_spoke_role=afd.RANK_ROLE_COORDINATOR,
        hub_spoke_expert_tp=2,
        physical_world_size=3,
    )
    peer_cfg = PreparationConfig(
        parameters=peer_params,
        devices=(1,),
        is_exl3=True,
        preparation_capabilities=((12, 1),),
        policy=policy.base,
        hub_spoke_role=afd.RANK_ROLE_COMPUTE_PEER,
        hub_spoke_expert_rank=0,
        hub_spoke_expert_tp=2,
        physical_world_size=3,
    )
    assignments = afd.build_hub_spoke_rank_assignments(
        coord_cfg,
        peer_cfg,
        policy,
        devices=(0, 1, 2),
        coordinator_prepare=bootstrap.prepare_rank,
        peer_prepare=bootstrap.prepare_compute_peer_rank,
    )
    assert sorted(assignments) == [0, 1, 2]
    assert assignments[0][0].hub_spoke_role == afd.RANK_ROLE_COORDINATOR
    assert assignments[0][0].hub_spoke_rank == 0
    assert assignments[0][0].physical_world_size == 3
    assert assignments[0][0].hub_spoke_expert_tp == 2
    assert assignments[0][1] is bootstrap.prepare_rank
    for peer_idx in (1, 2):
        cfg_p, fn_p = assignments[peer_idx]
        assert cfg_p.hub_spoke_role == afd.RANK_ROLE_COMPUTE_PEER
        assert cfg_p.hub_spoke_rank == peer_idx
        assert cfg_p.hub_spoke_expert_rank == peer_idx - 1
        assert cfg_p.hub_spoke_expert_tp == 2
        assert cfg_p.physical_world_size == 3
        assert fn_p is bootstrap.prepare_compute_peer_rank

    # Weight ownership & byte budgets keep routed matrices off coordinator and dense/KV/Vision/Engram/draft off peers.
    coord_own = afd.role_weight_plan(afd.RANK_ROLE_COORDINATOR, expert_tp=2)
    peer_own = afd.role_weight_plan(afd.RANK_ROLE_COMPUTE_PEER, expert_tp=2)
    assert peer_own.expert_intermediate_channels == 1152
    assert coord_own.owns_tensor("layers.0.ffn.experts.0.w1.weight") is False
    assert peer_own.owns_tensor("layers.0.ffn.experts.0.w1.weight") is True
    assert coord_own.owns_tensor("layers.0.ffn.shared_experts.w1.weight") is True
    assert peer_own.owns_tensor("layers.0.ffn.shared_experts.w1.weight") is False
    assert coord_own.owns_tensor("vision.blocks.0.attn.qkv.weight") is True
    assert peer_own.owns_tensor("vision.blocks.0.attn.qkv.weight") is False
    assert coord_own.owns_tensor("layers.1.engram.wkv.weight") is True
    assert peer_own.owns_tensor("layers.1.engram.wkv.weight") is False
    assert coord_own.owns_tensor("mtp.0.ffn.experts.0.w1.weight") is True
    assert peer_own.owns_tensor("mtp.0.ffn.experts.0.w1.weight") is False

    coord_bytes = coord_params.adjust_weights_bytes(
        est.device_bytes,
        ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=coord_params, gpus=_sm12_gpus((12, 0), 1), world_size=1),
    )
    peer_bytes = peer_params.adjust_weights_bytes(
        est.device_bytes,
        ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=peer_params, gpus=_sm12_gpus((12, 1), 1), world_size=1),
    )
    assert coord_bytes == est.coordinator_weights_bytes(include_dspark=True, vocabulary_parallel_sampling=True, include_vision=True)
    assert coord_bytes < (est.backbone_routed_sharded_bytes)  # ~158 GiB routed matrices excluded
    assert peer_bytes == est.compute_peer_weights_bytes(2)
    assert peer_bytes == (-(-est.backbone_routed_sharded_bytes // 2)) + est.backbone_routed_replicated_bytes
    base_cost = RECIPE.ranks[1]
    peer_cost = peer_params.adjust_rank_costs(
        base_cost,
        ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=peer_params, gpus=_sm12_gpus((12, 1), 1), world_size=1),
    )
    assert peer_cost.state_row_bytes == 0

    # recipe.prepare() fails closed when Ignition prepare_group lacks rank_assignments support.
    import ignition.preparation.rank_group as rg

    fake_plan = SimpleNamespace(
        parameters=coord_params,
        speculation=spec,
        checkpoint=ckpt,
        gpus=(*_sm12_gpus((12, 0), 1), *_sm12_gpus((12, 1), 2)),
        world_size=3,
        hub_cache=None,
        minimum_pages=8,
        declared_context=1024,
        snapshots=1,
        costs=SimpleNamespace(state_row_bytes=1024),
        context=1024,
        max_active=1,
        prefill_chunk=4096,
        recipe=RECIPE,
        parameter_context=None,
        prompt_logprobs=False,
        sm103=None,
        kv_pages=None,
        roce_ring=False,
        roce_chain=False,
        multi_host=False,
        page_tokens=128,
        autotune_effort="default",
        compile_workers=0,
        lock_gpu_clocks=False,
        headroom_bytes=0,
        reserve_bytes=0,
        tuning_replica=None,
        request_capacity=1,
    )
    monkeypatch.setattr(rg, "prepare_group", lambda snapshot, config, prepare, **kw: None)
    with pytest.raises(RuntimeError, match="rank_assignments"):
        RECIPE.prepare(
            "/nonexistent",
            fake_plan,
            compile_forwards=False,
            kernel_cache="/tmp",
            progress=None,
        )


def test_remote_routed_experts_lifecycle_numerical_parity_and_zero_live_echo():
    torch.manual_seed(0)
    hidden = torch.randn(4, 8, dtype=torch.bfloat16)
    shared_out = torch.randn(4, 8, dtype=torch.float32)
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=torch.int32)
    weights = torch.full((4, 2), 0.5, dtype=torch.float32)

    # Split 2 peers along intermediate dimension (expert_tp=2).
    w_up = torch.randn(4, 16, 8)
    w_down = torch.randn(4, 8, 16)

    def _run_shard(x, e_ids, e_w, lo, hi):
        out = torch.zeros(x.shape, dtype=torch.float32)
        for t in range(x.shape[0]):
            for k in range(e_ids.shape[1]):
                e = int(e_ids[t, k].item())
                h = torch.relu(x[t].float() @ w_up[e, lo:hi].T)
                out[t] += e_w[t, k] * (h @ w_down[e, :, lo:hi].T)
        return out

    mono = _run_shard(hidden, ids, weights, 0, 16)
    transport = afd.ReferenceHubSpokeTransport(
        (
            lambda x, i, w: _run_shard(x, i, w, 0, 8),
            lambda x, i, w: _run_shard(x, i, w, 8, 16),
        )
    )
    topo = afd.HubSpokeTopology(expert_tp=2)
    adapter = afd.PreparedRemoteRoutedExperts(
        transport=transport,
        topology=topo,
        quant_format="exl3",
        layer_idx=0,
        phase="decode",
        output_layout=(tuple(hidden.shape), hidden.stride(), torch.float32),
    )
    assert adapter.is_remote is True
    assert adapter.plan is None
    assert adapter.functional(session=None) is adapter
    assert adapter.supports_ep is False

    # Routed partials only: caller adds shared_out once.
    out_buf = torch.empty(hidden.shape, dtype=torch.float32)
    routed = adapter(
        hidden,
        ids,
        weights,
        num_valid_tokens=torch.tensor([4], dtype=torch.int32),
        output=out_buf,
        has_draft_ctx=True,
    )
    assert routed is out_buf
    assert torch.allclose(routed, mono, atol=1e-5, rtol=1e-4)
    assert torch.allclose(routed + shared_out, mono + shared_out, atol=1e-5, rtol=1e-4)
    assert len(transport.coordinator_events) == 1
    assert transport.peer_events[0] == transport.coordinator_events
    assert transport.peer_events[1] == transport.coordinator_events
    assert transport.coordinator_events[0].layer_idx == 0
    assert transport.coordinator_events[0].phase == "decode"
    assert transport.coordinator_events[0].t_live == 4

    # Padded bucket with t_live == 0 still executes matched rendezvous echo on both peers.
    zero_routed = adapter(
        hidden,
        ids,
        weights,
        num_valid_tokens=torch.tensor([0], dtype=torch.int32),
        layer_idx=19,
        phase="terminal_prefill",
    )
    assert torch.equal(zero_routed, torch.zeros_like(hidden, dtype=torch.float32))
    assert len(transport.coordinator_events) == 2
    ev = transport.coordinator_events[-1]
    assert (ev.layer_idx, ev.phase, ev.t_live, ev.bucket_tokens) == (19, "terminal_prefill", 0, 4)
    assert transport.peer_events[0][-1] == ev
    assert transport.peer_events[1][-1] == ev

    # Unsupported modes and contract violations fail closed.
    with pytest.raises(ValueError, match="skip_zero_scatter"):
        adapter(hidden, ids, weights, skip_zero_scatter=True)
    with pytest.raises(ValueError, match="skip_w1_csf_decode"):
        adapter(hidden, ids, weights, skip_w1_csf_decode=True)
    with pytest.raises(ValueError, match="return_scale_storage"):
        adapter(hidden, ids, weights, return_scale_storage=True)
    with pytest.raises(ValueError, match="scale_storage"):
        adapter(hidden, ids, weights, scale_storage=[])
    with pytest.raises(ValueError, match="prequant_a_values and prequant_a_scales"):
        adapter(hidden, ids, weights, prequant_a_values=hidden.to(torch.uint8))
    with pytest.raises(ValueError, match="cannot be combined with a_scales"):
        adapter(
            hidden,
            ids,
            weights,
            prequant_a_values=hidden.to(torch.uint8),
            prequant_a_scales=torch.ones(4, 1, dtype=torch.uint8),
            a_scales=torch.ones(4, 1, dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="output_layout"):
        adapter(hidden, ids, weights, output=torch.empty(4, 8, dtype=torch.float16))
    with pytest.raises(TypeError, match="float32"):
        adapter(hidden, ids, weights.to(torch.bfloat16))
    with pytest.raises(TypeError, match="integer"):
        adapter(hidden, ids.to(torch.float32), weights)
    with pytest.raises(ValueError, match="W4A16"):
        afd.PreparedRemoteRoutedExperts(transport=transport, topology=topo, ep_mode=True)
    with pytest.raises(NotImplementedError):
        adapter.route(torch.zeros(4, 384))
    adapter.release_examples()


def test_ced_five_family_catalog_and_composition_races(monkeypatch):
    policy = afd.DeepSeek41AfdPolicy.resolve(expert_tp=2, image_concurrency=4)
    assert policy.ced_graph_families == (
        "decode",
        "verify",
        "encoder_prefill",
        "terminal_prefill",
        "scored_prefill",
    )
    for chunk in (512, 1024, 4096):
        for batch in (1, 2, 4, 32):
            coord_cat = afd.build_peer_ced_catalog(
                policy,
                decode_tokens=batch,
                verify_tokens=max(batch, 64),
                prefill_chunk_size=chunk,
                batch_size=batch,
            )
            peer_cat = afd.build_peer_ced_catalog(
                policy,
                decode_tokens=batch,
                verify_tokens=max(batch, 64),
                prefill_chunk_size=chunk,
                batch_size=batch,
            )
            afd.verify_ced_schedule_match(coord_cat, peer_cat)
            by_family = {spec.family: spec for spec in peer_cat}
            assert all(
                s.zero_kv and not s.owns_engram and not s.owns_vision and not s.owns_lm_head
                for s in peer_cat
            )
            assert by_family["encoder_prefill"].layer_ranges == ((0, 20),)
            assert by_family["encoder_prefill"].stage_capacities == (chunk,)
            assert by_family["terminal_prefill"].layer_ranges == ((0, 20), (20, 40))
            assert by_family["terminal_prefill"].stage_capacities == (
                chunk,
                min(chunk, batch * 128),
            )
            assert by_family["scored_prefill"].layer_ranges == ((0, 40),)
            assert by_family["scored_prefill"].stage_capacities == (chunk,)

    # Raw lambdas rejected by PreparedComposition contract.
    with pytest.raises(TypeError, match="PreparedComposition"):
        afd.select_afd_prefill_schedule(
            {"sequential": lambda: None, "two_stream_overlap": lambda: None},
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="default",
            geometry={},
            numerics={},
            workload={},
        )

    race_calls = []

    def _fake_race(candidates, **kwargs):
        # Verify Ignition's PreparedComposition hooks are callable.
        for name, cand in candidates.items():
            assert isinstance(cand.identity(), dict)
            call = cand.prepared_call()
            assert call.validate is not None and call.benchmark_producers
        race_calls.append(
            (tuple(candidates.keys()), kwargs["operation"], kwargs["cache_policy"], kwargs["workload"])
        )
        winner = "shared_expert_l2_prefetch" if "shared_expert_l2_prefetch" in candidates else "sequential"
        return {
            "implementation": winner,
            "source": "cache" if kwargs["cache_policy"] == "audit" else "benchmark",
            "cache_hits": 1 if kwargs["cache_policy"] == "audit" else 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 0,
            "coverage": {},
        }

    import ignition.preparation.composition_tuning as ct

    monkeypatch.setattr(ct, "race_compositions", _fake_race)
    prefill_cands = {
        "sequential": _PreparedFakeComposition("seq"),
        "two_stream_overlap": _PreparedFakeComposition("tso"),
    }
    assert (
        afd.select_afd_prefill_schedule(
            prefill_cands,
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="default",
            geometry={},
            numerics={},
            workload={},
        )
        == "sequential"
    )
    assert (
        afd.select_afd_prefill_schedule(
            prefill_cands,
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="off",
            geometry={},
            numerics={},
            workload={},
        )
        == "two_stream_overlap"
    )

    dv_cands = {
        "serial": _PreparedFakeComposition("serial"),
        "shared_expert_overlap": _PreparedFakeComposition("seo"),
        "shared_expert_l2_prefetch": _PreparedFakeComposition("sel2"),
    }
    assert (
        afd.select_afd_decode_verify_schedule(
            dv_cands,
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="default",
            geometry={},
            numerics={},
            workload={},
        )
        == "shared_expert_l2_prefetch"
    )
    assert (
        afd.select_afd_decode_verify_schedule(
            dv_cands,
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="audit",
            geometry={},
            numerics={},
            workload={},
        )
        == "shared_expert_l2_prefetch"
    )
    assert race_calls[-1][1] == "deepseek41.hub_spoke_decode_verify_overlap"
    assert race_calls[-1][2] == "audit"
    assert race_calls[-1][3]["cold_l2"] is True
    assert race_calls[-1][3]["holdout_verified"] is True

    # Deterministic off policy skips racing.
    prev_len = len(race_calls)
    assert (
        afd.select_afd_decode_verify_schedule(
            dv_cands,
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="off",
            geometry={},
            numerics={},
            workload={},
        )
        == "serial"
    )
    assert len(race_calls) == prev_len

    # Deferred arm rejected.
    with pytest.raises(ValueError, match="2mb_afd_pingpong"):
        afd.select_afd_prefill_schedule(
            {
                "sequential": _PreparedFakeComposition("seq"),
                "2mb_afd_pingpong": _PreparedFakeComposition("bad"),
            },
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="default",
            geometry={},
            numerics={},
            workload={},
        )

    # Bad return mapping fails closed instead of silently picking fallback.
    monkeypatch.setattr(ct, "race_compositions", lambda *_a, **_kw: {"implementation": "missing"})
    with pytest.raises(ValueError, match="unknown implementation"):
        afd.select_afd_prefill_schedule(
            prefill_cands,
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="default",
            geometry={},
            numerics={},
            workload={},
        )


def test_dual_deployment_bare_ids_unified_export_and_mandatory_vision():
    ckpt = _exl3_checkpoint()
    policy = afd.DeepSeek41AfdPolicy.resolve(
        expert_tp=2, image_concurrency=4, quant_format="exl3", speculative_method="dfly2", draft_tokens=5
    )
    dual = afd.plan_dual_deployment(
        checkpoint_id="owner/ds41-exl3",
        checkpoint_revision="1de5e12afe36",
        afd_policy=policy,
    )
    afd_dep, tp2_dep = dual.deployments
    assert afd_dep.deployment_id == "afd-sm120-2xsm121"
    assert tp2_dep.deployment_id == "sm121-tp2"
    assert afd_dep.speculative_method == tp2_dep.speculative_method == "dfly2"
    assert dual.select("afd-sm120-2xsm121") is afd_dep
    assert dual.select("sm121-tp2") is tp2_dep
    assert "engram_owner_ranks" not in afd_dep.cluster_metadata("exp-1")
    assert afd_dep.engram_metadata() == {"owner_ranks": [0]}
    assert tp2_dep.engram_metadata() == {"owner_ranks": [0, 1]}

    with pytest.raises(ValueError, match="bare path component"):
        afd.plan_dual_deployment(
            checkpoint_id="owner/ds41-exl3",
            checkpoint_revision="1de5e12afe36",
            afd_policy=policy,
            afd_deployment_id="deployments/afd-sm120-2xsm121",
        )
    with pytest.raises(ValueError, match="image_concurrency"):
        afd.plan_dual_deployment(
            checkpoint_id="owner/ds41-exl3",
            checkpoint_revision="1de5e12afe36",
            afd_policy=policy,
            tp2_image_concurrency=0,
        )

    # Unified export entries wire both deployments over the shared checkpoint.
    hs_params = DeepSeek41Parameters(
        speculation=SpeculationParameters(
            draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
        ),
        vision=VisionParameters(image_concurrency=4),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
        hub_spoke_peers=2,
        hub_spoke_coordinator_arch=(12, 0),
        hub_spoke_peer_arch=(12, 1),
    )
    entries = hs_params.unified_export_entries(
        ParameterContext(
            recipe=RECIPE,
            checkpoint=ckpt,
            root=hs_params,
            gpus=(*_sm12_gpus((12, 0), 1), *_sm12_gpus((12, 1), 2)),
            world_size=3,
        ),
        kernel_cache="/tmp",
    )
    assert entries is not None and len(entries) == 2
    assert [e.label for e in entries] == ["afd-sm120-2xsm121", "sm121-tp2"]
    assert entries[0].parameters.hub_spoke_peers == 2
    assert entries[1].parameters.hub_spoke_peers == 0
    assert entries[1].parameters.tensor_parallel == 2

    # Mandatory Vision checks: real MoonViT weights required (sentinels alone rejected).
    assert _has_real_moonvit_weights(SimpleNamespace(config=SimpleNamespace(vision=None), vision={"vision.w": 1})) is False
    assert _has_real_moonvit_weights(SimpleNamespace(config=SimpleNamespace(vision={}), vision={"image_start": 1})) is False
    assert _has_real_moonvit_weights(SimpleNamespace(config=SimpleNamespace(vision={}), vision={"vision.w": 1})) is True

    # EXL3 TP2 with zero image slots rejected.
    tp2_no_vision = DeepSeek41Parameters(
        speculation=SpeculationParameters(
            draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
        ),
        vision=VisionParameters(image_concurrency=0),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
        tensor_parallel=2,
    )
    with pytest.raises(UsageError, match="Vision|vision"):
        tp2_no_vision.validate(
            ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=tp2_no_vision, gpus=_sm12_gpus((12, 1), 2), world_size=2)
        )
    with pytest.raises(ValueError, match="vision"):
        PreparationConfig(parameters=tp2_no_vision, devices=(0, 1), is_exl3=True, preparation_capabilities=((12, 1), (12, 1)))


def test_tp1_copy_drafting_dfly2_role_gates_and_pin_policy():
    spec_dspark = SpeculationParameters(
        draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
    )
    base = DeepSeek41Parameters(
        speculation=spec_dspark,
        vision=VisionParameters(image_concurrency=4),
        mla_compute_mode="auto",
        copy_drafting=True,
        vocabulary_parallel_sampling=True,
    )
    # Legacy symmetric TP=1 remains rejected.
    with pytest.raises(UsageError, match="TP1|TP >= 2|tensor parallelism"):
        base.validate(ParameterContext(recipe=RECIPE, checkpoint=None, root=base, gpus=_sm12_gpus((12, 0), 1), world_size=1))
    with pytest.raises(ValueError, match="TP >= 2|tensor parallelism"):
        PreparationConfig(parameters=base, devices=(0,), preparation_capabilities=((12, 0),))

    # Hub-and-spoke coordinator lifts TP=1 copy-drafting gate with pins disabled.
    afd_params = replace(base, hub_spoke_peers=2)
    afd_params.validate(ParameterContext(recipe=RECIPE, checkpoint=None, root=afd_params, gpus=_sm12_gpus((12, 0), 1), world_size=1))
    cfg = PreparationConfig(parameters=afd_params, devices=(0,), preparation_capabilities=((12, 0),))
    assert cfg.copy_drafting is True
    assert cfg.copy_draft_widths == (16, 32, 64)
    assert cfg.completion_token_capacity == 64
    assert cfg.policy.decode.pin_small_qproj is False
    assert cfg.policy.decode.pin_mid_qkv_norm is False

    # Dense stochastic verification rejects probabilities=None cleanly before touching draft_source.device.
    fake_self = SimpleNamespace(
        _prepared=True,
        _functional=False,
        slots=None,
        generations=None,
        live_rows=None,
        token_limits=None,
        _has_token_limits=False,
        output=None,
        drafts=None,
        draft_valid=None,
        rows=None,
        columns=None,
        dummy=None,
        state=None,
    )
    with pytest.raises(ValueError, match="draft_probabilities"):
        PreparedStochasticVerification.run(
            fake_self,
            {},
            None,
            torch.zeros((1, 2, 4), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.bool),
        )

    # Coordinator-local TP1 point-mass verification initializes cleanly with runtime=None at W=16, 32, 64.
    state = SimpleNamespace(vocab_size=256, capacity=4, parameters=torch.zeros((4, 8), dtype=torch.float32))
    for w in (16, 32, 64):
        verify = PreparedVocabularyBlockVerification(
            None,
            torch.zeros((1, w - 1), dtype=torch.int64),
            torch.full((1, w, 256), 1.0 / 256.0, dtype=torch.float32),
            state,
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.ones(1, dtype=torch.bool),
            start=0,
            runtime=None,
            session=None,
            coordinator=None,
            name=f"copy-verify-{w}",
            rng=torch.zeros((4, 4), dtype=torch.uint64),
            draft_valid=torch.ones((1, w - 1), dtype=torch.bool),
            target_valid=torch.ones((1, w), dtype=torch.bool),
            point_mass_proposal=True,
            copy_offered_mask_supported=False,
        )
        assert verify.world == 1
        assert verify.point_mass_proposal is True
        assert verify._has_target_fallback is True
        mixed = PreparedVocabularyBlockVerification(
            torch.full((1, w - 1, 256), 1.0 / 256.0, dtype=torch.float32),
            torch.zeros((1, w - 1), dtype=torch.int64),
            torch.full((1, w, 256), 1.0 / 256.0, dtype=torch.float32),
            state,
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.ones(1, dtype=torch.bool),
            start=0,
            runtime=None,
            session=None,
            coordinator=None,
            name=f"mixed-verify-{w}",
            rng=torch.zeros((4, 4), dtype=torch.uint64),
            draft_valid=torch.ones((1, w - 1), dtype=torch.bool),
            target_valid=torch.ones((1, w), dtype=torch.bool),
            point_mass_proposal=False,
            copy_offered_mask_supported=True,
        )
        assert mixed.world == 1
        assert mixed._use_copy_mask is True

    # DFly2 gates: draft_tokens > 5 rejected, explicit coordinator role required when coordinator is None.
    with pytest.raises(ValueError, match="1..5"):
        afd.DeepSeek41AfdPolicy.resolve(speculative_method="dfly2", draft_tokens=6)
    with pytest.raises(ValueError, match="vocabulary_parallel_sampling"):
        PreparedDFly2Draft(
            SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), SimpleNamespace(),
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="d", workspace=None, vocabulary_parallel=False,
        )
    with pytest.raises(ValueError, match="rank_role='RANK_ROLE_COORDINATOR'"):
        PreparedDFly2Draft(
            SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), SimpleNamespace(),
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="d", workspace=None, vocabulary_parallel=True,
        )

    # Pin bypass fixed for PCIe SM121 TP2 TrellisMX and TP1 TrellisMX hub_spoke=True; TP3/TP4 SM120 retained.
    sm121_tp2_tmx = DeepSeek41TP3Policy.resolve(
        world_size=2, is_sm121=True, is_roce=False, trellismx=True
    )
    assert sm121_tp2_tmx.decode.pin_small_qproj is False
    assert sm121_tp2_tmx.decode.pin_mid_qkv_norm is False

    sm121_tp1_hs_tmx = DeepSeek41TP3Policy.resolve(
        world_size=1, is_sm121=False, is_roce=False, trellismx=True, hub_spoke=True
    )
    assert sm121_tp1_hs_tmx.decode.pin_small_qproj is False
    assert sm121_tp1_hs_tmx.decode.pin_mid_qkv_norm is False

    hs_resolved = replace(base, hub_spoke_peers=2).resolve_policy(
        ParameterContext(recipe=RECIPE, checkpoint=None, root=replace(base, hub_spoke_peers=2), gpus=_sm12_gpus((12, 0), 1), world_size=1),
        trellismx=True,
    )
    assert hs_resolved.decode.pin_small_qproj is False
    assert hs_resolved.decode.pin_mid_qkv_norm is False

    sm120_tp3 = DeepSeek41TP3Policy.resolve(world_size=3, is_sm121=False, is_roce=False, trellismx=False)
    sm120_tp4 = DeepSeek41TP3Policy.resolve(world_size=4, is_sm121=False, is_roce=False, trellismx=False)
    assert sm120_tp3.decode.pin_small_qproj is True and sm120_tp3.decode.pin_mid_qkv_norm is True
    assert sm120_tp4.decode.pin_small_qproj is True and sm120_tp4.decode.pin_mid_qkv_norm is True


def test_preparation_and_cache_identity_distinguish_hub_spoke_topologies():
    spec = SpeculationParameters(
        draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
    )
    p2 = DeepSeek41Parameters(
        speculation=spec,
        vision=VisionParameters(image_concurrency=4),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
        hub_spoke_peers=2,
        hub_spoke_coordinator_arch=(12, 0),
        hub_spoke_peer_arch=(12, 1),
    )
    p3 = replace(p2, hub_spoke_peers=3)
    ctx2 = ParameterContext(recipe=RECIPE, checkpoint=None, root=p2, gpus=_sm12_gpus((12, 0), 1), world_size=1)
    ctx3 = ParameterContext(recipe=RECIPE, checkpoint=None, root=p3, gpus=_sm12_gpus((12, 0), 1), world_size=1)

    assert p2.to_dict(ctx2)["hub_spoke_peers"] == 2
    assert p3.to_dict(ctx3)["hub_spoke_peers"] == 3
    assert p2.to_dict(ctx2) != p3.to_dict(ctx3)
    assert dict((k, v) for k, _, v in p2.manifest_parameters(ctx2)) != dict(
        (k, v) for k, _, v in p3.manifest_parameters(ctx3)
    )

    id2 = _preparation_identity_payload(
        {"hidden_size": 5120}, ["h0"], world_size=1,
        topology_kind="hub_spoke", rank_role=afd.RANK_ROLE_COORDINATOR,
        hub_spoke_peers=2, expert_tp=2,
        rank_architectures=((12, 0), (12, 1), (12, 1)),
        roce_shape="star", roce_proxy_abi=16,
    )
    id2_dup = _preparation_identity_payload(
        {"hidden_size": 5120}, ["h0"], world_size=1,
        topology_kind="hub_spoke", rank_role=afd.RANK_ROLE_COORDINATOR,
        hub_spoke_peers=2, expert_tp=2,
        rank_architectures=((12, 0), (12, 1), (12, 1)),
        roce_shape="star", roce_proxy_abi=16,
    )
    id3 = _preparation_identity_payload(
        {"hidden_size": 5120}, ["h0"], world_size=1,
        topology_kind="hub_spoke", rank_role=afd.RANK_ROLE_COORDINATOR,
        hub_spoke_peers=3, expert_tp=3,
        rank_architectures=((12, 0), (12, 1), (12, 1), (12, 1)),
        roce_shape="star", roce_proxy_abi=16,
    )
    assert id2 == id2_dup
    assert id2 != id3

    ns2 = build_forward_namespace(SimpleNamespace(steering=None), None, config=SimpleNamespace(parameters=p2, hub_spoke_expert_tp=2, hub_spoke_role=afd.RANK_ROLE_COORDINATOR))
    ns3 = build_forward_namespace(SimpleNamespace(steering=None), None, config=SimpleNamespace(parameters=p3, hub_spoke_expert_tp=3, hub_spoke_role=afd.RANK_ROLE_COORDINATOR))
    assert ns2 != ns3
    assert ns2["expert_tp"] == 2 and ns3["expert_tp"] == 3
    assert ns2["roce_shape"] == "star" and ns2["roce_proxy_abi"] == 16


def test_prepare_rank_body_has_is_sm103_and_usage_error_bound():
    import ast
    import inspect

    assert bootstrap.UsageError is UsageError
    src = inspect.getsource(bootstrap._prepare_rank_body)
    assert "from hyperflare_recipes.components.sm103 import is_sm103" in src
    tree = ast.parse(inspect.getsource(bootstrap))
    names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    assert "is_sm103" in names
    assert "UsageError" in names


def test_exl3_markov_alias_and_draft_bias_vl_guard():
    import inspect
    from hyperflare_recipes.recipes.deepseek41 import exl3, weights

    dspark_src = inspect.getsource(weights.DSparkWeights.load)
    assert "markov_head.markov_w2.weight" in dspark_src
    assert "markov_head.markov_w1.weight" in dspark_src
    val_src = inspect.getsource(weights.DeepSeekWeightLoader._validate_padded_source_shape)
    assert "markov_head.markov_w2.weight" in val_src
    layer_src = inspect.getsource(weights.DeepSeekWeightLoader.load_layer)
    assert 'not draft or f"{ffn}.gate.bias_vl" in self._sources' in layer_src
    exl3_cfg = SimpleNamespace(
        text={
            "vocab_size": 129280,
            "dspark_markov_rank": 256,
            "hidden_size": 5120,
            "q_lora_rank": 1536,
            "num_attention_heads": 64,
            "head_dim": 128,
            "o_groups": 4,
            "o_lora_rank": 512,
            "moe_intermediate_size": 1536,
        }
    )
    assert exl3.expected_exl3_linear_shape(exl3_cfg, "mtp.2.markov_head.head") == (129280, 256)
    assert exl3.expected_exl3_linear_shape(exl3_cfg, "mtp.2.markov_head.markov_w2") == (129280, 256)


class _RecordingSplitPhaseTransport:
    """Mock ABI-16 hub-spoke transport recording split-phase and peer call order."""

    abi_version = 16
    topology = "hub_spoke"

    def __init__(self, trace: list[tuple], *, peer_scale: float = 2.0) -> None:
        self.trace = trace
        self.peer_scale = peer_scale
        self.sync_calls = 0

    def begin_scatter(
        self,
        hidden,
        topk_ids,
        topk_weights,
        *,
        num_valid_tokens=None,
        layer_idx=0,
        stream=None,
    ):
        self.trace.append(("begin_scatter", layer_idx, tuple(hidden.shape), num_valid_tokens, stream))
        self._last_hidden = hidden
        self._last_ids = topk_ids
        self._last_weights = topk_weights

    def finish_gather(
        self,
        out,
        *,
        num_valid_tokens=None,
        layer_idx=0,
        bucket_tokens=None,
        stream=None,
    ):
        self.trace.append(("finish_gather", layer_idx, bucket_tokens, num_valid_tokens, stream))
        out.copy_(self._last_hidden.to(out.dtype) * self.peer_scale)
        return out

    def scatter_gather(self, *args, **kwargs):
        self.sync_calls += 1
        self.trace.append(("scatter_gather", kwargs.get("event")))
        return args[0] * self.peer_scale

    def peer_recv(
        self,
        hidden_out,
        topk_ids_out,
        topk_weights_out,
        num_valid_tokens_out=None,
        *,
        layer_idx=0,
        max_tokens=None,
        stream=None,
    ):
        self.trace.append(("peer_recv", layer_idx, max_tokens, num_valid_tokens_out is not None))
        hidden_out.fill_(1.0)
        topk_ids_out.fill_(0)
        topk_weights_out.fill_(0.5)
        if num_valid_tokens_out is not None:
            num_valid_tokens_out.fill_(min(2, max_tokens or int(hidden_out.shape[0])))

    def peer_gather_send(self, partial_out, *, num_valid_tokens=None, layer_idx=0, stream=None):
        self.trace.append(("peer_gather_send", layer_idx, int(num_valid_tokens[0].item())))

    def roce_spec(self):
        return {"proxy_abi": 16, "topology": "hub_spoke", "world_size": 3, "rank": 0}


def test_split_phase_overlap_ordering_fallback_and_decode_verify_race(monkeypatch):
    trace: list[tuple] = []
    hidden = torch.ones((4, 8), dtype=torch.bfloat16)
    ids = torch.zeros((4, 6), dtype=torch.int32)
    weights = torch.full((4, 6), 1.0 / 6.0, dtype=torch.float32)
    t_live = torch.tensor([2], dtype=torch.int32)

    split_transport = _RecordingSplitPhaseTransport(trace)
    topo = afd.HubSpokeTopology(expert_tp=2)
    adapter = afd.PreparedRemoteRoutedExperts(
        transport=split_transport,
        topology=topo,
        layer_idx=7,
        phase="decode",
        output_layout=((4, 8), (8, 1), torch.bfloat16),
    )
    assert adapter.supports_split_phase is True
    pending = adapter.begin_scatter(hidden, ids, weights, num_valid_tokens=t_live, layer_idx=7)
    trace.append(("shared_experts", 7))
    routed = adapter.finish_gather(pending)
    assert [step[0] for step in trace] == ["begin_scatter", "shared_experts", "finish_gather"]
    assert trace[0][1] == 7 and trace[2][1] == 7 and trace[2][2] == 4
    assert split_transport.sync_calls == 0
    assert torch.equal(routed, hidden * 2.0)

    # Fallback to synchronous scatter_gather when transport lacks split-phase hooks.
    sync_transport = afd.ReferenceHubSpokeTransport(
        (lambda x, i, w: x.float(), lambda x, i, w: x.float())
    )
    sync_adapter = afd.PreparedRemoteRoutedExperts(
        transport=sync_transport,
        topology=topo,
        layer_idx=3,
        phase="decode",
    )
    assert sync_adapter.supports_split_phase is False
    pending_sync = sync_adapter.begin_scatter(hidden, ids, weights, num_valid_tokens=2, layer_idx=3)
    out_sync = sync_adapter.finish_gather(pending_sync)
    assert torch.allclose(out_sync[:2], hidden[:2].float() * 2.0)
    assert torch.equal(out_sync[2:], torch.zeros_like(out_sync[2:]))
    assert len(sync_transport.coordinator_events) == 1
    assert sync_transport.coordinator_events[0].t_live == 2

    # Decode/verify overlap race accepts ("serial", "shared_overlaps_afd_roundtrip")
    # and defaults safely to "shared_overlaps_afd_roundtrip" when cache_policy == "off".
    pair_cands = {
        "serial": _PreparedFakeComposition("serial"),
        "shared_overlaps_afd_roundtrip": _PreparedFakeComposition("overlap"),
    }
    assert (
        afd.select_afd_decode_verify_schedule(
            pair_cands,
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="off",
            geometry={},
            numerics={},
            workload={},
        )
        == "shared_overlaps_afd_roundtrip"
    )
    import ignition.preparation.composition_tuning as ct

    captured_race = []
    monkeypatch.setattr(
        ct,
        "race_compositions",
        lambda cands, **kw: (
            captured_race.append((tuple(cands.keys()), kw["default"])),
            {"implementation": "shared_overlaps_afd_roundtrip"},
        )[1],
    )
    assert (
        afd.select_afd_decode_verify_schedule(
            pair_cands,
            session=SimpleNamespace(autotune=True),
            coordinator=object(),
            cache_policy="default",
            geometry={},
            numerics={},
            workload={},
        )
        == "shared_overlaps_afd_roundtrip"
    )
    assert captured_race == [(("serial", "shared_overlaps_afd_roundtrip"), "shared_overlaps_afd_roundtrip")]

    # Decoder source guard: split-phase executes shared_experts between begin_scatter and finish_gather.
    import inspect
    from hyperflare_recipes.recipes.deepseek41 import decoder

    dec_src = inspect.getsource(decoder)
    assert "shared_overlaps_afd_roundtrip" in dec_src
    assert "ALLOWED_DECODE_VERIFY_OVERLAP_ARMS" in dec_src
    idx_begin = dec_src.index("pending_remote = self.experts.begin_scatter(")
    idx_shared = dec_src.index("precomputed_shared = (", idx_begin)
    idx_finish = dec_src.index("routed = self.experts.finish_gather(pending_remote)", idx_shared)
    assert idx_begin < idx_shared < idx_finish


def test_role_weight_ownership_assertions_and_roce_descriptor():
    coord_ok = SimpleNamespace(
        layers=(
            SimpleNamespace(experts=SimpleNamespace(experts=None, expert_trellis=None)),
            SimpleNamespace(experts=SimpleNamespace(experts=None, expert_trellis=None)),
        ),
        draft=SimpleNamespace(layers=(SimpleNamespace(experts=SimpleNamespace(experts=object())),)),
    )
    afd.assert_coordinator_has_no_routed_experts(coord_ok)

    coord_bad = SimpleNamespace(
        layers=(
            SimpleNamespace(experts=SimpleNamespace(experts=None, expert_trellis=None)),
            SimpleNamespace(experts=SimpleNamespace(experts=object(), expert_trellis=None)),
        )
    )
    with pytest.raises(AssertionError, match=r"layers \[1\]"):
        afd.assert_coordinator_has_no_routed_experts(coord_bad)

    peer_ok = SimpleNamespace(
        embedding=None,
        norm=None,
        head=None,
        vision=None,
        draft=None,
        steering=None,
        layers=(
            SimpleNamespace(
                attention={},
                residual={},
                engram=None,
                experts=SimpleNamespace(
                    router=None, correction=None, shared=None, vision_correction=None, experts=object()
                ),
            ),
        ),
    )
    afd.assert_compute_peer_owns_only_routed_experts(peer_ok)

    peer_bad_head = SimpleNamespace(**{**peer_ok.__dict__, "head": object()})
    with pytest.raises(AssertionError, match="head"):
        afd.assert_compute_peer_owns_only_routed_experts(peer_bad_head)

    peer_bad_shared = SimpleNamespace(
        **{
            **peer_ok.__dict__,
            "layers": (
                SimpleNamespace(
                    attention={},
                    residual={},
                    engram=None,
                    experts=SimpleNamespace(
                        router=None, correction=None, shared=object(), vision_correction=None, experts=object()
                    ),
                ),
            ),
        }
    )
    with pytest.raises(AssertionError, match="shared"):
        afd.assert_compute_peer_owns_only_routed_experts(peer_bad_shared)

    trace: list[tuple] = []
    rt = _RecordingSplitPhaseTransport(trace)
    assert afd.extract_roce_descriptor(rt) == {
        "proxy_abi": 16,
        "topology": "hub_spoke",
        "world_size": 3,
        "rank": 0,
    }


def test_hub_spoke_graph_schedule_ced_parity_and_peer_moe_graph():
    schedule = afd.build_hub_spoke_graph_schedule(
        prefill_capacities=(128, 512, 4096),
        batch_capacities=(8, 4, 2, 1),
        terminal_capacities=(512, 4096),
        scored_capacities=(128, 512),
        packed_prefill_shapes=((4, 128, 512), (4, 512, 2048)),
        speculative_shapes=((1, 1), (4, 1)),
        packed_speculative_shapes=((1, 8), (4, 32)),
        speculative_widths=(1, 2, 4, 8),
        draft_tokens=7,
        dspark=True,
        mtp_only=False,
        prompt_logprobs=True,
        copy_drafting=True,
        copy_draft_widths=(16, 32),
    )
    by_name = {entry.name: entry for entry in schedule}
    # Encoder-only prefill runs 0..20 at prefill capacity.
    assert by_name["prefill4096"].layer_ranges == ((0, 20),)
    assert by_name["prefill4096"].stage_capacities == (4096,)
    assert by_name["prefill512-no-mtp"].layer_ranges == ((0, 20),)
    # Terminal prefill (>128) runs 0..20 @ cap + 20..40 @ 128.
    assert by_name["terminal_prefill4096"].layer_ranges == ((0, 20), (20, 40))
    assert by_name["terminal_prefill4096"].stage_capacities == (4096, 128)
    # Packed terminal prefill matches decoder.py PreparedDecoderSuffix rules:
    # W <= 128 keeps full P across 0..40; W > 128 packs decoder suffix to B * 128.
    assert by_name["packed-terminal-prefill-b4-w128-p512"].layer_ranges == ((0, 40),)
    assert by_name["packed-terminal-prefill-b4-w128-p512"].stage_capacities == (512,)
    assert by_name["packed-terminal-prefill-b4-w512-p2048"].layer_ranges == ((0, 20), (20, 40))
    assert by_name["packed-terminal-prefill-b4-w512-p2048"].stage_capacities == (2048, 512)
    # Speculative / packed-speculative / copy-speculative / decode / scored_prefill run 0..40.
    assert by_name["speculative1x1"].layer_ranges == ((0, 40),)
    assert by_name["packed-speculative1x8-drafts7-tokens8"].layer_ranges == ((0, 40),)
    assert by_name["packed-speculative1x8-drafts7-tokens8"].stage_capacities == (8,)
    assert by_name["copy-speculative1x32"].layer_ranges == ((0, 40),)
    assert by_name["decode8"].layer_ranges == ((0, 40),)
    assert by_name["scored_prefill512"].layer_ranges == ((0, 40),)

    afd.verify_hub_spoke_graph_names(list(by_name.keys()), [e.name for e in schedule])
    with pytest.raises(ValueError, match="missing_on_peer"):
        afd.verify_hub_spoke_graph_names(["prefill4096", "extra"], ["prefill4096"])

    # PreparedPeerMoEGraph executes peer_recv -> routed_moe[L](..., num_valid_tokens=t_live) -> peer_gather_send.
    trace: list[tuple] = []
    transport = _RecordingSplitPhaseTransport(trace)
    entry = by_name["packed-speculative1x8-drafts7-tokens8"]
    stage_buffers = {
        8: bootstrap._PeerStageBuffers(
            hidden=torch.zeros((8, 16), dtype=torch.bfloat16),
            ids=torch.zeros((8, 6), dtype=torch.int32),
            weights=torch.zeros((8, 6), dtype=torch.float32),
            t_live=torch.zeros((1,), dtype=torch.int32),
            out=torch.zeros((8, 16), dtype=torch.bfloat16),
        )
    }

    def _fake_moe(layer_idx):
        def _call(hidden, ids, weights, *, output=None, num_valid_tokens=None):
            trace.append(("routed_moe", layer_idx, tuple(hidden.shape), int(num_valid_tokens[0].item())))
            output.fill_(float(layer_idx))
            return output
        return _call

    routed_moe = {(8, layer_idx): _fake_moe(layer_idx) for layer_idx in range(40)}
    peer_graph = bootstrap.PreparedPeerMoEGraph(
        entry, transport=transport, stage_buffers=stage_buffers, routed_moe=routed_moe
    )
    peer_graph()
    assert len(trace) == 120
    assert [trace[i][0] for i in range(0, 120, 3)] == ["peer_recv"] * 40
    assert [trace[i][0] for i in range(1, 120, 3)] == ["routed_moe"] * 40
    assert [trace[i][0] for i in range(2, 120, 3)] == ["peer_gather_send"] * 40
    assert all(trace[i][3] == 2 for i in range(1, 120, 3))

    # Static check: prepare_compute_peer_rank returns a real PreparedModel (no stub dict).
    import inspect

    peer_src = inspect.getsource(bootstrap.prepare_compute_peer_rank)
    assert "PreparedModel(" in peer_src
    assert "create_hub_spoke_runtime" in peer_src
    assert "assert_compute_peer_owns_only_routed_experts" in peer_src
    assert "capture_forwards(" in peer_src

    # Verify _attach_hub_spoke_metadata keeps ServingContract (server_config) clean.
    server_cfg = {"max_active": 8}
    memory_rep = {}
    fake_model = SimpleNamespace(package_sidecars={})
    topo = afd.HubSpokeTopology(expert_tp=2)
    bootstrap._attach_hub_spoke_metadata(
        fake_model,
        server_cfg,
        memory_rep,
        topology=topo,
        role=afd.RANK_ROLE_COORDINATOR,
        architecture=(12, 0),
        roce_desc={"proxy_abi": 16},
        export_id="exp-clean",
    )
    for forbidden in ("cluster", "role", "architecture", "engram"):
        assert forbidden not in server_cfg
    assert memory_rep["cluster"]["topology"] == "TOPOLOGY_HUB_SPOKE"
    assert fake_model.cluster_metadata["topology"] == "TOPOLOGY_HUB_SPOKE"
    assert fake_model.engram_owner_ranks == [0]
    assert "hub-spoke-cluster.json" in fake_model.package_sidecars

    # Verify coordinator Phase A / Phase B split uses exact peer remote graph names.
    coord_src = inspect.getsource(bootstrap._prepare_rank_body)
    assert "hs_remote_names = tuple(e.name for e in expected_schedule)" in coord_src
    assert "local_names = tuple(n for n in forwards if n not in remote_set)" in coord_src
    assert "torch.distributed.barrier(group=group)" in peer_src
    assert 'entry.name.startswith("copy-speculative")' in peer_src
    assert '"copy_proposals_supported": True' in peer_src


def test_cli_hub_spoke_flags_parsing_and_validation():
    from hyperflare_recipes.recipes import recipes as load_recipes
    from ignition.cli import parse_args

    args = parse_args(
        ["export", "deepseek-v4.1-flash", "--hub-spoke-peers", "2", "--hub-spoke-wire-dtype", "fp8"],
        recipes=load_recipes(),
    )
    assert args.hub_spoke_peers == 2
    assert args.hub_spoke_wire_dtype == "fp8"

    ckpt = _exl3_checkpoint()
    base = DeepSeek41Parameters(
        speculation=SpeculationParameters(
            draft_tokens=7, max_draft_tokens=7, packed_verification=True, draft_prefix_selection="gpu"
        ),
        vision=VisionParameters(image_concurrency=4),
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=True,
    )
    with pytest.raises(ValueError, match="hub_spoke_wire_dtype"):
        replace(base, hub_spoke_wire_dtype="int4")
    with pytest.raises(UsageError, match="--hub-spoke-wire-dtype requires --hub-spoke-peers > 0"):
        replace(base, hub_spoke_wire_dtype="fp8").validate(
            ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=replace(base, hub_spoke_wire_dtype="fp8"), gpus=_sm12_gpus((12, 0), 1), world_size=1)
        )
    hs_fp8 = replace(base, hub_spoke_peers=2, hub_spoke_wire_dtype="fp8")
    ctx_fp8 = ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=hs_fp8, gpus=(*_sm12_gpus((12, 0), 1), *_sm12_gpus((12, 1), 2)), world_size=3)
    hs_fp8.validate(ctx_fp8)
    assert hs_fp8.to_dict(ctx_fp8)["hub_spoke_wire_dtype"] == "fp8"
    assert dict((k, v) for k, _, v in hs_fp8.manifest_parameters(ctx_fp8))["hub_spoke_wire_dtype"] == "fp8"
    entries = hs_fp8.unified_export_entries(ctx_fp8, kernel_cache="/tmp")
    assert entries is not None
    assert entries[0].parameters.hub_spoke_wire_dtype == "fp8"
    assert entries[1].parameters.hub_spoke_wire_dtype == "bf16"
    assert "--hub-spoke-peers" in entries[1].strip_flags
    assert "--hub-spoke-wire-dtype" in entries[1].strip_flags


def test_hub_spoke_coordinator_arch_decode_policy_flags():
    sm120 = afd.DeepSeek41AfdPolicy.resolve(
        expert_tp=2,
        coordinator_arch=(12, 0),
        peer_arch=(12, 1),
        image_concurrency=4,
        quant_format="trellismx",
    ).base.decode
    assert sm120.a16_qkv is False
    assert sm120.persistent_decode is True
    assert sm120.persistent_decode_max_tokens == 128
    assert sm120.persistent_decode_wire_mode == "bf16"
    assert sm120.hoist_decode_l1_engram is True
    assert sm120.engram_side_layers == frozenset({1, 14})
    assert sm120.engram_side_split is False
    assert sm120.engram2_dsa_overlap is True
    assert sm120.engram2_stage1_layer is None
    assert sm120.engram2_stage2_layer == 13
    assert sm120.engram_low_prio_mode == "stream_only"
    assert sm120.overlap_host_embed is True
    assert sm120.roce_l2_prefetch is True
    assert sm120.fused_router_topk is True
    assert sm120.pin_small_qproj is False
    assert sm120.pin_mid_qkv_norm is False

    sm121 = afd.DeepSeek41AfdPolicy.resolve(
        expert_tp=2,
        coordinator_arch=(12, 1),
        peer_arch=(12, 1),
        image_concurrency=4,
        quant_format="trellismx",
    ).base.decode
    assert sm121.a16_qkv is True
    assert sm121.persistent_decode is False
    assert sm121.pin_small_qproj is False
    assert sm121.pin_mid_qkv_norm is False


def test_fused_router_topk_single_rank_remote_gate(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    monkeypatch.setattr(ds41_decoder, "supports_fused_router_topk", lambda _dev: True)
    pol = SimpleNamespace(decode=SimpleNamespace(fused_router_topk=True))
    w_exp = SimpleNamespace(router=torch.empty((384, 5120), dtype=torch.bfloat16))
    assert (
        ds41_decoder._can_use_fused_router_topk(
            policy=pol,
            use_ffn_fused_mhc=False,
            tokens=32,
            device=torch.device("cpu"),
            experts=384,
            top_k=6,
            weights_experts=w_exp,
            allow_single_rank_remote=True,
        )
        is True
    )
    assert (
        ds41_decoder._can_use_fused_router_topk(
            policy=pol,
            use_ffn_fused_mhc=False,
            tokens=33,
            device=torch.device("cpu"),
            experts=384,
            top_k=6,
            weights_experts=w_exp,
            allow_single_rank_remote=True,
        )
        is False
    )
    assert (
        ds41_decoder._can_use_fused_router_topk(
            policy=pol,
            use_ffn_fused_mhc=False,
            tokens=8,
            device=torch.device("cpu"),
            experts=384,
            top_k=6,
            weights_experts=w_exp,
            allow_single_rank_remote=False,
        )
        is False
    )
    assert (
        ds41_decoder._can_use_fused_router_topk(
            policy=pol,
            use_ffn_fused_mhc=True,
            tokens=17,
            device=torch.device("cpu"),
            experts=384,
            top_k=6,
            weights_experts=w_exp,
            allow_single_rank_remote=False,
        )
        is False
    )


def test_configure_engram_side_unsharded_l0_l1_and_l13_l14():
    from hyperflare_recipes.recipes.deepseek41.decoder import configure_engram_side

    class _FakeUnshardedEngram:
        def __init__(self):
            self.sharded = False
            self.enabled_calls = []

        def enable_side(self, **kw):
            self.enabled_calls.append(kw)
            return self

    layers = [
        SimpleNamespace(
            boundary=None,
            engram=None,
            engram_side=None,
            engram_side_consumer=None,
            engram_side_stage1=None,
            engram_side_stage1_consumer=None,
            engram_side_stage2=None,
            engram_side_stage2_consumer=None,
        )
        for _ in range(16)
    ]
    eng1 = _FakeUnshardedEngram()
    eng14 = _FakeUnshardedEngram()
    layers[1].engram = eng1
    layers[14].engram = eng14

    configure_engram_side(
        layers,
        frozenset({1, 14}),
        "decode",
        split=False,
        dsa_overlap=True,
        tokens=8,
        stage1_layer=None,
        stage2_layer=13,
        runtime=None,
    )
    assert layers[0].engram_side is eng1
    assert layers[0].engram_side_consumer == 1
    assert layers[13].engram_side is eng14
    assert layers[13].engram_side_consumer == 14
    assert eng1.enabled_calls == [{}]
    assert eng14.enabled_calls == [{}]
    for idx, lyr in enumerate(layers):
        if idx not in (0, 13):
            assert lyr.engram_side is None
        assert lyr.engram_side_stage1 is None
        assert lyr.engram_side_stage2 is None



