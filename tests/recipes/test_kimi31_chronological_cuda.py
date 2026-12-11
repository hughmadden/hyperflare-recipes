# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Replay identical selections in a different order across 64-record tiles."""

import pytest
import torch

from hyperflare_recipes.recipes.kimi3.dcp import ContextShards
from hyperflare_recipes.recipes.kimi31.dcp import TOPK, selection_slots


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rank", [0, 7])
def test_chronological_decode(rank):
    device = torch.device("cuda")
    shards = ContextShards.on(rank, 8, device)
    torch.manual_seed(711)
    ids = torch.full((6, TOPK), -1, dtype=torch.int32, device=device)
    lengths = [0, 512, 513, 1031, 2048, 8192]
    for row, n in enumerate(lengths):
        ids[row, :min(n, TOPK)] = torch.randperm(n, device=device)[:TOPK]
    positions = torch.tensor(lengths, device=device) - 1
    owners, slots = torch.empty_like(ids), torch.empty_like(ids)
    pages = torch.randperm(8, device=device, dtype=torch.int32).repeat(len(ids), 1)
    counts = torch.empty_like(positions, dtype=torch.int32)

    def run():
        selection_slots(ids, positions, pages, owners, slots, counts, shards, 8,
                        local=True, chronological=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for _ in range(5):
            ids.copy_(ids[:, torch.randperm(TOPK, device=device)])
            graph.replay()
            for i, count in enumerate(counts.cpu().tolist()):
                live = ids[i][(ids[i] >= 0) & (ids[i] % 8 == rank)].sort().values // 8
                assert count == live.numel()
                assert torch.equal(slots[i, :count], pages[i, live // 128] * 128 + live % 128)
                assert (owners[i, :count] == rank).all()
                assert (slots[i, count:] == -1).all()
                assert (owners[i, count:] == -1).all()
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("local,logical,global_records",
                         [(True, False, False), (False, True, False), (False, False, True), (False, False, False)])
def test_dense_prefix_and_sparse_tail_share_graph(local, logical, global_records):
    device = torch.device("cuda")
    shards = ContextShards.on(4, 8, device)
    ids = torch.full((5, TOPK), -1, dtype=torch.int32, device=device)
    positions = torch.tensor([-1, 27, 2047, 2048, 8192], device=device)
    pages = torch.tensor([[4, 2, 5, 1, 0, 3, 6, 8, 7]], device=device, dtype=torch.int32).repeat(len(ids), 1)
    ids[3] = torch.arange(2048, 0, -1, dtype=torch.int32, device=device)
    ids[4] = torch.arange(8192, 0, -4, dtype=torch.int32, device=device)
    owners, slots = torch.empty_like(ids), torch.empty_like(ids)
    counts = torch.empty_like(positions, dtype=torch.int32)

    def run():
        selection_slots(ids, positions, pages, owners, slots, counts, shards, 9, local=local,
                        chronological=True, dense_prefix=True, logical_ids=logical, global_records=global_records)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for n in (1, 2049, 2048, 0):
            ids[2].copy_(ids[3])
            positions[2] = n - 1
            graph.replay()
            for i, end in enumerate(positions.tolist()):
                chosen = torch.arange(end + 1, device=device) if end < TOPK else ids[i].sort().values
                if local:
                    chosen = chosen[chosen % 8 == 4]
                count = chosen.numel()
                assert counts[i].item() == count
                physical = pages[i, chosen // 1024] * 128 + chosen // 8 % 128
                expected = torch.zeros_like(chosen) if global_records else (chosen if logical else chosen % 8)
                assert torch.equal(owners[i, :count], expected)
                assert torch.equal(slots[i, :count], chosen if global_records else physical)
                assert (slots[i, count:] == -1).all() and (owners[i, count:] == -1).all()
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("world,rank", [(4, 0), (8, 7)])
def test_merged_pairs_have_stable_input_order_and_exact_score_bits(world, rank):
    from hyperflare_recipes.recipes.kimi31.dcp import ordered_pairs

    device = torch.device("cuda")
    shards = ContextShards.on(rank, world, device)
    seeds = torch.arange(TOPK, device=device, dtype=torch.int32).expand(4, -1).clone()
    seeds[0, 13:] = -1
    seeds[3, 1800:] = -1
    positions = torch.tensor([100, TOPK * world - 1, TOPK * world, 100000], device=device)
    scores = (seeds % 17).float() - 6
    scores[:, 2] = -0.0
    ids = seeds.clone()
    values = scores.clone()
    expected_ids = torch.where(seeds >= 0, seeds * world + rank, -1)
    expected_scores = torch.where(seeds >= 0, scores, -torch.inf).view(torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ordered_pairs(ids, values, positions, shards)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            packed = ordered_pairs(ids, values, positions, shards)
        for _ in range(5):
            perm = torch.randperm(TOPK, device=device)
            ids[2:] = seeds[2:, perm]
            values[2:] = scores[2:, perm]
            graph.replay()
            assert torch.equal(packed.view(torch.int32)[:, :, 0], expected_scores)
            assert torch.equal(packed.view(torch.int32)[:, :, 1], expected_ids)
    torch.cuda.current_stream().wait_stream(stream)
