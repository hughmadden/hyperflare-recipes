"""Compare captured, row-owned Kimi selection with a full eight-rank gather."""

import os
from datetime import timedelta
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
                              reason="requires eight explicitly assigned peer GPUs")


def _run(selection, data, shards, implementation):
    from hyperflare_recipes.recipes.kimi31.dcp import ordered_pairs

    pairs = ordered_pairs(data.indices, data.scores, data.positions, shards)
    result = selection.exchange(implementation, packed=pairs, positions=data.positions)
    data.output.copy_(result)


def _worker(rank, rendezvous, receipt):
    from ignition import runtime_patches
    runtime_patches.apply()
    import torch.distributed as dist
    from hyperflare_recipes.components.candidate_selection import PreparedCandidateSelection
    from hyperflare_recipes.components.collectives import create_all_reduce_runtime
    from hyperflare_recipes.components.head_exchange import create_head_exchange
    from hyperflare_recipes.components.published_candidates import PublishedCandidateStorage
    from hyperflare_recipes.recipes.kimi3.dcp import ContextShards
    from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers
    from hyperflare_recipes.recipes.kimi31.selection_tuning import _candidate_pattern
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.tuning import RecordedPreparationSession

    world = 8
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(minutes=4))
    try:
        with CoreStorage(rank=rank, world=world, device=rank) as storage:
            group = dist.group.WORLD
            coordinator = CollectivePreparation(group)
            gather = create_head_exchange(group, device, max_rows=64, heads=world, head_dim=8192,
                                          ipc=storage.peer_storage, threads=0, block_limit=0)
            reduction = create_all_reduce_runtime(group, device, max_tokens=256, hidden_size=7168,
                ipc=storage.peer_storage, algorithm_override="island_rs",
                hierarchical_deferred_consumption=True, hierarchical_threads=256)
            id_gather = create_head_exchange(group, device, max_rows=8, heads=world, head_dim=4096,
                                             ipc=storage.peer_storage, threads=0, block_limit=0)
            published = PublishedCandidateStorage(group, device, 64, 2048, ipc=storage.peer_storage,
                                                  id_gather=id_gather)
            shards = ContextShards.on(rank, world, device)
            graphs = {}
            try:
                with RecordedPreparationSession(device=device, checkpoint="ordered-candidate-exchange",
                        workload_schema="tp8-ordered-rows", numerical_policy="ordered-fp32",
                        coordinator=coordinator, compile_workers=world, autotune_effort="off") as session:
                    ops, forwards, signatures, arena = {}, {}, {}, {}
                    for rows in (64, 32, 24, 16, 12, 8, 6, 4, 2, 1):
                        buffers = SharedBuffers(arena, device)
                        op = PreparedCandidateSelection(
                            buffers.buffer("ids", (rows, 2048), torch.int32),
                            buffers.buffer("scores", (rows, 2048), torch.float32),
                            buffers.buffer("positions", (rows,), torch.int64), shards.index,
                            buffers.buffer("selected", (rows, 2048), torch.int32),
                            world=world, gather_runtime=gather, owner_runtime=None,
                            reduction_runtime=reduction, session=session, coordinator=coordinator,
                            name=f"selection{rows}", buffers=SharedBuffers(arena, device, prefix="merge."),
                            alternatives=("replicated", "published"), published=published,
                            published_buffers=SharedBuffers(arena, device, prefix="published."))
                        # Functional preparation drops example references once tuned.
                        # Keep the actual graph inputs and readback alive for replay.
                        ops[rows] = SimpleNamespace(indices=op.indices, scores=op.scores, positions=op.positions,
                                                    output=op.output, alternatives=op.alternatives)
                        op.functional(session=session)
                        for impl in op.alternatives:
                            name = f"{impl}{rows}"
                            forwards[name] = partial(_run, op, ops[rows], shards, impl)
                            signatures[name] = GraphSignature("prefill", 1, rows)
                    session.tune(show_progress=False)
                    graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device,
                        stream=torch.cuda.Stream(device=device), pool=torch.cuda.graph_pool_handle(),
                        coordinator=coordinator, report_catalog=False, compile_decoder=False)
                    _check(ops, graphs, rank, receipt, _candidate_pattern)
            finally:
                for graph in graphs.values():
                    graph.reset()
                for resource in (published, reduction, gather):
                    resource.close()
    finally:
        dist.destroy_process_group()


def _check(ops, graphs, rank, receipt, pattern):
    import torch.distributed as dist

    counts = (0, 256, 2048, 8192, 32768, 131072)
    results = {}
    for i, count in enumerate(counts):
        for rows in (ops if i % 2 else reversed(ops)):
            op = ops[rows]
            ids, scores, positions, _ = pattern(rows, 8, 2048, rank, 1227 + i, count, partial_rows=i % 2 == 1)
            if count >= 32768:
                # Deliberately vary both the arrival order and the scores tied at the cutoff.
                ids, scores = ids.flip(1), scores.flip(1)
                scores = (scores * (16 if count == 32768 else 0)).floor()
            op.indices.copy_(ids)
            op.scores.copy_(scores)
            op.positions.copy_(positions)
            torch.cuda.synchronize()
            dist.barrier()
            graphs[f"replicated{rows}"].replay()
            control = op.output.clone()
            op.output.fill_(-99)
            if rank == i:
                torch.cuda._sleep(100000)
            graphs[f"published{rows}"].replay()
            torch.cuda.synchronize()
            assert torch.equal(op.output, control), (rank, rows, count)
            assert (op.output[0] >= 0).sum().item() == min(count, 2048)
            if i % 2 and rows > 1:
                assert (op.output[-1] < 0).all()
            if count != 32768:
                continue
            for turn in range(9):
                for impl in (op.alternatives if turn % 2 else reversed(op.alternatives)):
                    before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    dist.barrier()
                    before.record()
                    for _ in range(10):
                        graphs[f"{impl}{rows}"].replay()
                    after.record()
                    after.synchronize()
                    if turn:
                        results.setdefault(f"{impl}{rows}", []).append(100 * before.elapsed_time(after))
    reports = [None] * 8
    dist.all_gather_object(reports, results)
    if rank == 0:
        slowest = {k: [max(t) for t in zip(*(r[k] for r in reports), strict=True)] for k in results}
        Path(receipt).write_text(json.dumps(dict(exact_cases=len(counts)*len(ops), slowest_us=slowest)))


def test_ordered_published_tp8(tmp_path):
    import torch.multiprocessing as mp

    path = tmp_path / "selections.json"
    mp.spawn(_worker, args=((tmp_path / "init").as_uri(), str(path)), nprocs=8, join=True)
    results = json.loads(path.read_text())
    assert results["exact_cases"] == 60
    print(json.dumps(results))
