# SPDX-License-Identifier: Apache-2.0

"""Select complete query rows via posted-write candidate exchange or peer reads."""

from dataclasses import dataclass

import torch

from b12x.comm.peer_record_gather import (
    PublishedBufferLayout,
    build_published_layout,
    prepare_posted_kernels,
    published_candidate_exchange,
)
from hyperflare_recipes.components.candidate_rows import PreparedCandidateRows
from hyperflare_recipes.components.collectives import PreparedAllReduce, _all_reduce
from hyperflare_recipes.components.ordered_row_topk import PreparedOrderedRowTopK
from hyperflare_recipes.components.peer_record_gather import PreparedPeerRecordGather
from hyperflare_recipes.components.row_ownership import PreparedGatheredRows
from hyperflare_recipes.components.shared_pages import SharedPages


@dataclass(frozen=True)
class PublishedExchangePlan:
    """Plan identity for posted-write candidate exchange."""

    rows: int
    topk: int
    world: int
    max_rows: int
    chunk_records: int


class PublishedCandidateStorage:
    """One reusable peer-visible exchange and record-staging buffer per rank in a context group."""

    def __init__(self, group, device, rows, topk, *, ipc, id_gather=None):
        self.id_gather = id_gather
        self.rows = rows
        self.topk = topk
        self.world = group.size()
        self.rank = group.rank()
        self.layout: PublishedBufferLayout = build_published_layout(rows, topk, self.world)
        self.pages = SharedPages(group, device, self.layout.total_bytes, ipc=ipc)
        self.zero = torch.zeros((1, 8), device=device, dtype=torch.bfloat16)
        self.ready = torch.zeros_like(self.zero)

    def gather_for_ids(self, selected, runtime):
        """Prefer full packets, using one ID row per packet for odd owner counts."""
        for channel in (runtime, self.id_gather):
            if PreparedGatheredRows.fits(selected, channel):
                return channel
        return None

    def close(self):
        if self.id_gather is not None:
            self.id_gather.close()
        self.pages.close()


@torch.library.custom_op("flare::publish_candidate_rows", mutates_args=("stage", "ready"))
def _publish(packed: torch.Tensor, stage: torch.Tensor, zero: torch.Tensor, ready: torch.Tensor,
             dependencies: list[torch.Tensor], handle: int) -> None:
    # Every reader drains the preceding slice before any publisher reuses its
    # bank. The second group reduction publishes all local copies to their peers.
    _all_reduce(zero, ready, handle)
    stage[:packed.nbytes].copy_(packed.view(torch.uint8).view(-1))
    _all_reduce(zero, ready, handle)


@_publish.register_fake
def _fake_publish(packed, stage, zero, ready, dependencies, handle):
    pass


class PreparedPublishedTopK:
    """Gather, order, and replicate rank-major score/ID rows via posted P2P writes."""

    def __init__(self, packed, active, rank, output, *, storage, gather_runtime, reduction_runtime,
                 session, coordinator, name, buffers):
        rows, topk = output.shape
        world = gather_runtime.world_size
        layout = getattr(storage, "layout", None)
        self.stage = storage.pages.tensor
        if self.stage.numel() < packed.nbytes:
            raise ValueError("published candidate storage must hold every local score and ID")

        if layout is not None and rows <= layout.max_rows and topk <= 2048 and world <= 16:
            self._use_posted = True
            self.storage = storage
            self.output = output
            self.rank_index = int(getattr(storage, "rank", getattr(gather_runtime, "rank", 0)))
            self.rows, self.topk, self.world = rows, topk, world
            self.posted_plan = PublishedExchangePlan(
                rows=rows,
                topk=topk,
                world=world,
                max_rows=layout.max_rows,
                chunk_records=layout.record_stage_chunk_records,
            )
            if output.is_cuda:
                prepare_posted_kernels(output.device)
            return

        self._use_posted = False
        owned = -(-rows // world)
        self.zero, self.ready = storage.zero, storage.ready
        self.fence = PreparedAllReduce(self.zero, self.ready, runtime=reduction_runtime,
            session=session, coordinator=coordinator, name=name+".publication")
        device = output.device
        self.global_rows = torch.arange(owned, device=device) + rank * owned
        self.rows, self.topk, self.world, self.owned = rows, topk, world, owned
        self.sources = torch.arange(world, dtype=torch.int32, device=device).expand(owned, -1).contiguous()
        self.slots = self.global_rows.int()[:, None].expand(-1, world).contiguous()
        self.counts = torch.where(self.global_rows < rows, world, 0).int()
        raw = buffers.zeros((owned, world, topk * 8), torch.uint8)
        self.read = PreparedPeerRecordGather(storage.pages.addresses, self.sources, self.slots,
            self.counts, raw, peer_records=rows, session=session, name=name+".read")
        values = buffers.zeros((owned, world * topk), torch.float32)
        ids = buffers.zeros((owned, world * topk), torch.int32)
        lengths = buffers.zeros((owned,), torch.int32)
        self.candidates = PreparedCandidateRows(raw.view(torch.float32).view(owned, world * topk, 2),
            active[:owned], values, ids, lengths, topk=topk, buffers=buffers)
        selected = buffers.zeros((owned, topk), torch.int32)
        self.fold = PreparedOrderedRowTopK(values, lengths, ids,
            buffers.zeros((owned, topk), torch.float32), selected, session=session, name=name+".fold", buffers=buffers)
        channel = storage.gather_for_ids(selected, gather_runtime)
        self.replicate = PreparedGatheredRows(selected, output, runtime=channel,
            session=session, coordinator=coordinator, name=name+".ids", buffers=buffers)

        self.read.functional(session=session)
        self.candidates.functional()
        self.fold.functional(session=session)
        self.replicate.functional(session=session)

    def plans(self):
        if self._use_posted:
            return (("published_posted", self.posted_plan),)
        return (("publication", self.fence.plan), ("transport", self.read.plan),
                ("selection", self.fold.plan), ("replication", self.replicate.gather.plan))

    def __call__(self, packed, active, *, dependencies):
        if self._use_posted:
            if not packed.is_cuda:
                raise RuntimeError("posted candidate exchange requires CUDA")
            published_candidate_exchange(
                packed,
                active[:self.rows],
                self.storage.pages.addresses,
                self.output,
                rank=self.rank_index,
                layout=self.storage.layout,
            )
            return self.output
        _publish(packed, self.stage, self.zero, self.ready, list(dependencies), self.fence.handle)
        raw = self.read(self.sources, self.slots, self.counts, dependencies=(self.stage, self.ready))
        mine = active[self.global_rows.clamp_max(self.rows - 1)] & (self.global_rows < self.rows)
        values, ids, lengths = self.candidates(raw.view(torch.float32).view(self.owned, self.world * self.topk, 2), mine)
        return self.replicate(self.fold(values, lengths, ids))
