# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-host RoCE GPU parity, ForwardCache rebinding, and priming-reuse test for fused reduce-scatter addend.

Run on assigned RoCE hosts with FLARE_RUN_ROCE_TESTS=1, FLARE_TEST_RANK=0..W-1,
and the same FLARE_TEST_RENDEZVOUS=tcp://ADDRESS:PORT. Optional environment
variables: FLARE_TEST_WORLD_SIZE (default 2), FLARE_TEST_RING (default 0), and
FLARE_TEST_RING_OPEN (default 0).
"""

from datetime import timedelta
import gc
import os
import socket
from urllib.parse import urlsplit

import pytest
import torch
import torch.distributed as dist

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import (
    AsyncOrderedCollective,
    PreparedReduceScatter,
    StreamEventSlot,
)
from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer
from ignition.preparation.aot import ForwardCache
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_ranks import _use_interface
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_ROCE_TESTS") != "1",
    reason="requires assigned RoCE hosts and FLARE_RUN_ROCE_TESTS=1",
)


class _ReduceScatterPairForward:
    """Compiled test forward comparing unfused torch.add + reduce-scatter against fused addend."""

    def __init__(self, op_unfused, op_fused, async_fused, rows: int, hidden: int, shard_rows: int, device: torch.device):
        self.op_unfused = op_unfused
        self.op_fused = op_fused
        self.async_fused = async_fused
        self.routed = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        self.shared = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        self.channel_u = torch.zeros(1, dtype=torch.int32, device=device)
        self.channel_f = torch.zeros(1, dtype=torch.int32, device=device)
        self.channel_a = torch.zeros(1, dtype=torch.int32, device=device)
        self.out_unfused = torch.empty((shard_rows, hidden), dtype=torch.bfloat16, device=device)
        self.out_fused_sync = torch.empty((shard_rows, hidden), dtype=torch.bfloat16, device=device)
        self.out_fused_direct = torch.empty((shard_rows, hidden), dtype=torch.bfloat16, device=device)
        self.out_fused_async = torch.empty((shard_rows, hidden), dtype=torch.bfloat16, device=device)

    def __call__(self):
        combined = torch.add(self.routed, self.shared)
        self.out_unfused.copy_(PreparedGlmLayer._sync_reduce(self.op_unfused, combined, self.channel_u))
        if self.op_fused.fused_addend:
            self.out_fused_sync.copy_(
                PreparedGlmLayer._sync_reduce(self.op_fused, self.routed, self.channel_f, addend=self.shared)
            )
            self.out_fused_direct.copy_(self.op_fused(self.routed, addend=self.shared))
        else:
            self.out_fused_sync.copy_(
                PreparedGlmLayer._sync_reduce(self.op_fused, combined, self.channel_f)
            )
            self.out_fused_direct.copy_(self.op_fused(self.routed, addend=self.shared))
        pending_async = self.async_fused.start(self.routed, self.channel_a, addend=self.shared)
        self.out_fused_async.copy_(self.async_fused.finish(pending_async, (self.routed, self.shared)))


@torch.no_grad()
def test_roce_reduce_scatter_addend_forward_cache_and_cudagraph_parity(tmp_path):
    rank = int(os.environ["FLARE_TEST_RANK"])
    world_size = int(os.environ.get("FLARE_TEST_WORLD_SIZE", "2"))
    ring = os.environ.get("FLARE_TEST_RING", "0") == "1"
    ring_open = os.environ.get("FLARE_TEST_RING_OPEN", "0") == "1"
    rendezvous = os.environ["FLARE_TEST_RENDEZVOUS"]

    address = urlsplit(rendezvous)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect((address.hostname, address.port))
        _use_interface(route.getsockname()[0])

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(minutes=5),
    )

    hidden = 4096
    shapes = (384, 1536, 3072) if world_size == 3 else (256, 1024, 4096)
    max_rows = max(shapes)
    runtime = None
    graphs = []
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        assert coordinator.spans_hosts
        runtime = create_roce_runtime(
            dist.group.WORLD, device,
            max_tokens=128, pipe_tokens=max_rows, hidden_size=hidden,
            gather_bytes=max_rows * hidden * 2,
            ring=ring, ring_open=ring_open,
        )

        # 1. Session-scoped shared zero-addend priming buffer reuse across 42 layers and finalizer release.
        priming_rows = max_rows
        expect_priming_fused = collectives._roce_supports_reduce_scatter_addend(
            runtime, torch.empty((priming_rows, hidden), dtype=torch.bfloat16, device=device),
        )
        seen_ptrs = []
        seen_numels = []
        orig_shared_zero = collectives._shared_zero_addend

        def _spy_shared_zero(scope, source):
            buf = orig_shared_zero(scope, source)
            seen_ptrs.append(buf.untyped_storage().data_ptr())
            seen_numels.append(buf.numel())
            return buf

        collectives._shared_zero_addend = _spy_shared_zero
        try:
            with RecordedPreparationSession(
                device=device, checkpoint="roce-rs-addend-priming",
                workload_schema="rs-addend-v1", numerical_policy="default",
                coordinator=coordinator, compile_workers=1,
            ) as priming_session:
                src42 = torch.zeros((priming_rows, hidden), dtype=torch.bfloat16, device=device)
                dst42 = torch.zeros((priming_rows // world_size, hidden), dtype=torch.bfloat16, device=device)
                ops42 = [
                    PreparedReduceScatter(
                        src42, dst42, runtime=runtime, session=priming_session,
                        coordinator=coordinator, name=f"layer{i}.mlp_scatter", has_addend=True,
                    )
                    for i in range(42)
                ]
                assert all(op.fused_addend is expect_priming_fused for op in ops42)
                assert priming_session not in collectives._ZERO_ADDENDS
                priming_session.tune(show_progress=False)
                # Session finalizer releases shared priming storage before tune() exits.
                assert priming_session not in collectives._ZERO_ADDENDS
                assert priming_session not in collectives._ZERO_ADDEND_MAX
                if expect_priming_fused:
                    assert len(seen_ptrs) >= 1
                    assert len(set(seen_ptrs)) == 1
                    assert all(n == priming_rows * hidden for n in seen_numels)
                else:
                    assert seen_ptrs == []
        finally:
            collectives._shared_zero_addend = orig_shared_zero
        del ops42, priming_session
        gc.collect()
        assert len(collectives._ZERO_ADDENDS) == 0

        # 2. ForwardCache AOT compile + cache-hit rebinding + CUDAGraph capture & replay parity.
        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device, checkpoint="roce-rs-addend-parity",
            workload_schema="rs-addend-v1", numerical_policy="default",
            coordinator=coordinator, compile_workers=1,
        ) as session:
            session.register_scratch(arena)
            ops = {}
            for rows in shapes:
                shard_rows = rows // world_size
                src = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
                dst_u = torch.empty((shard_rows, hidden), dtype=torch.bfloat16, device=device)
                dst_f = torch.empty((shard_rows, hidden), dtype=torch.bfloat16, device=device)
                op_u = PreparedReduceScatter(
                    src, dst_u, runtime=runtime, session=session,
                    coordinator=coordinator, name=f"rs_u_{rows}", has_addend=False,
                ).functional(session=session)
                op_f = PreparedReduceScatter(
                    src, dst_f, runtime=runtime, session=session,
                    coordinator=coordinator, name=f"rs_f_{rows}", has_addend=True,
                ).functional(session=session)
                assert op_u.fused_addend is False
                assert op_f.fused_addend is collectives._roce_supports_reduce_scatter_addend(runtime, src)
                async_f = AsyncOrderedCollective(
                    op_f, kind="reduce", stream_handle=arena.auxiliary_stream.cuda_stream, handoff_ev=StreamEventSlot(),
                )
                ops[rows] = (op_u, op_f, async_f)

            session.tune(show_progress=False)
            arena.release_preparation()

            cache = ForwardCache(
                namespace={"test": "roce-rs-addend", "world": world_size, "ring": ring, "ring_open": ring_open},
                device=device, root=tmp_path, compile_workers=1,
            )
            signatures = {f"rs_{rows}": GraphSignature("prefill", 1, rows) for rows in shapes}
            pool = torch.cuda.graph_pool_handle()

            for restored in (False, True):
                forwards = {
                    f"rs_{rows}": _ReduceScatterPairForward(
                        ops[rows][0], ops[rows][1], ops[rows][2], rows, hidden, rows // world_size, device,
                    )
                    for rows in shapes
                }
                bound = cache.prepare_many(
                    forwards, signatures, coordinator=coordinator, materialize=lambda: None,
                )
                for key, rows in ((f"rs_{r}", r) for r in shapes):
                    assert bound[key].cache_hit is restored
                    fwd = forwards[key]
                    stream = torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    dist.barrier()
                    graph = torch.cuda.CUDAGraph()
                    with runtime.capture(stream=stream), session.capture(), torch.cuda.graph(
                        graph, pool=pool, stream=stream,
                    ):
                        bound[key]()
                    graphs.append((graph, bound[key], fwd))

                    shard_rows = rows // world_size
                    lo, hi = rank * shard_rows, (rank + 1) * shard_rows
                    for seed in (101, 211):
                        gen = torch.Generator(device=device).manual_seed(seed + rows + rank * 1009)
                        fwd.routed.copy_(
                            torch.randn((rows, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
                        )
                        fwd.shared.copy_(
                            torch.randn((rows, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
                        )
                        fwd.out_unfused.zero_()
                        fwd.out_fused_sync.zero_()
                        fwd.out_fused_direct.zero_()
                        fwd.out_fused_async.zero_()
                        torch.cuda.synchronize(device)
                        dist.barrier()
                        before = torch.cuda.memory_stats(device)
                        with torch.cuda.stream(stream):
                            graph.replay()
                        torch.cuda.synchronize(device)
                        after = torch.cuda.memory_stats(device)
                        runtime.check_health()

                        torch.testing.assert_close(fwd.out_fused_sync, fwd.out_unfused, rtol=0, atol=0)
                        torch.testing.assert_close(fwd.out_fused_direct, fwd.out_unfused, rtol=0, atol=0)
                        torch.testing.assert_close(fwd.out_fused_async, fwd.out_unfused, rtol=0, atol=0)
                        for counter in (
                            "allocation.all.allocated", "allocation.all.freed",
                            "segment.all.allocated", "segment.all.freed",
                        ):
                            assert before[counter] == after[counter]

                        local_sum = (fwd.routed + fwd.shared).float().cpu()
                        dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
                        ref_f32 = local_sum[lo:hi].to(torch.bfloat16)
                        max_diff = (fwd.out_fused_sync.cpu().float() - ref_f32.float()).abs().max().item()
                        if ops[rows][1].fused_addend:
                            assert max_diff == 0.0
                        else:
                            assert max_diff < 0.1
    finally:
        for graph, _, _ in graphs:
            graph.reset()
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()
