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
