# SPDX-License-Identifier: Apache-2.0

"""Select complete query rows via posted-write candidate exchange or peer reads."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch

try:
    from b12x.comm.peer_record_gather import (
        PublishedBufferLayout,
        build_published_layout,
        prepare_posted_kernels,
        published_candidate_exchange,
    )
    from b12x.comm.peer_record_gather import _posted as _posted_mod
except ImportError:
    PublishedBufferLayout = None
    build_published_layout = None
    prepare_posted_kernels = None
    published_candidate_exchange = None
    _posted_mod = None

from b12x.preparation import FrozenMapping, Knob, Selection, TuningContract
from ignition.preparation.tuning import register_finalizer
from hyperflare_recipes.components.candidate_rows import PreparedCandidateRows
from hyperflare_recipes.components.collectives import PreparedAllReduce, _all_reduce
from hyperflare_recipes.components.ordered_row_topk import PreparedOrderedRowTopK
from hyperflare_recipes.components.peer_record_gather import PreparedPeerRecordGather
from hyperflare_recipes.components.row_ownership import PreparedGatheredRows
from hyperflare_recipes.components.shared_pages import SharedPages


def _posted_program_key() -> str:
    if _posted_mod is None:
        return "unavailable"
    cu = Path(_posted_mod.__file__).with_name("posted_kernels.cu")
    if cu.is_file():
        return hashlib.sha256(cu.read_bytes()).hexdigest()
    return "builtin"


_POSTED_PROGRAM_KEY = _posted_program_key()
_POSTED_CONTRACT = TuningContract(
    component_id="flare.published_candidate_exchange",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(("rows", "topk", "world", "max_rows", "chunk_records")),
    config_fields=frozenset(("implementation",)),
    encode_query=lambda q: q,
    encode_config=lambda c: c,
    decode_config=FrozenMapping,
    validate_query=lambda q, device: None,
    validate_config=lambda q, c, device: None,
    default_config=lambda q, device: FrozenMapping({"implementation": "posted"}),
    knobs=(Knob(name="implementation", values=("posted",)),),
)


@dataclass(frozen=True)
class PublishedExchangePlan:
    """Plan identity for posted-write candidate exchange."""

    rows: int
    topk: int
    world: int
    max_rows: int
    chunk_records: int

    @property
    def component_id(self) -> str:
        return _POSTED_CONTRACT.component_id

    @property
    def contract(self) -> TuningContract:
        return _POSTED_CONTRACT

    @property
    def selection(self) -> Selection:
        q = FrozenMapping({
            "rows": self.rows,
            "topk": self.topk,
            "world": self.world,
            "max_rows": self.max_rows,
            "chunk_records": self.chunk_records,
        })
        return Selection(
            component_id=self.component_id,
            query=q,
            config=FrozenMapping({"implementation": "posted"}),
            source="fixed",
        )

    @property
    def invocation(self) -> FrozenMapping:
        return FrozenMapping({
            "rows": self.rows,
            "topk": self.topk,
            "world": self.world,
            "max_rows": self.max_rows,
            "chunk_records": self.chunk_records,
        })

    @property
    def prepared(self) -> SimpleNamespace:
        return SimpleNamespace(
            programs=(SimpleNamespace(dialect="cuda", key=_POSTED_PROGRAM_KEY),)
        )


class PublishedCandidateStorage:
    """One reusable peer-visible exchange and record-staging buffer per rank in a context group."""

    def __init__(self, group, device, rows, topk, *, ipc, id_gather=None):
        self.id_gather = id_gather
        self.rows = rows
        self.topk = topk
        self.world = group.size()
        self.rank = group.rank()
        if build_published_layout is not None and topk <= 2048 and self.world <= 16:
            self.layout: PublishedBufferLayout | None = build_published_layout(rows, topk, self.world)
            nbytes = self.layout.total_bytes
        else:
            self.layout = None
            nbytes = rows * topk * 8
        self.pages = SharedPages(group, device, nbytes, ipc=ipc)
        # Keep the fallback publication fence a multiple of 4 16B packs for base socket_pairs compatibility.
        self.zero = torch.zeros((4, 8), device=device, dtype=torch.bfloat16)
        self.ready = torch.zeros_like(self.zero)
        self._dedup_state_buffers = {}
        self._output_buffers = {}

    def gather_for_ids(self, selected, runtime):
        """Prefer full packets, using one ID row per packet for odd owner counts."""
        for channel in (runtime, self.id_gather):
            if PreparedGatheredRows.fits(selected, channel):
                return channel
        return None

    def close(self):
        self._dedup_state_buffers.clear()
        self._output_buffers.clear()
        if self.id_gather is not None:
            self.id_gather.close()
        self.pages.close()


def validate_rank_arg(
    rank: int | torch.Tensor,
    world: int,
    device: torch.device,
    *,
    expected_rank: int | None = None,
) -> int | torch.Tensor:
    """Validate scalar or 1-element device rank descriptor against group world and expected rank."""
    if isinstance(rank, torch.Tensor):
        if (
            rank.ndim not in (0, 1)
            or rank.numel() != 1
            or rank.dtype != torch.int64
            or rank.device != device
            or not rank.is_contiguous()
        ):
            raise ValueError("rank tensor must be a contiguous 1-element int64 tensor on target device")
        if type(rank) is torch.Tensor and not rank.is_meta:
            rank_val = int(rank.item())
            if rank_val < 0 or rank_val >= world:
                raise ValueError(f"rank={rank_val} must be in [0, {world})")
            if expected_rank is not None and rank_val != int(expected_rank):
                raise ValueError(f"rank tensor value {rank_val} disagrees with group rank {int(expected_rank)}")
        return rank
    rank_int = int(rank)
    if rank_int < 0 or rank_int >= world:
        raise ValueError(f"rank={rank_int} must be in [0, {world})")
    if expected_rank is not None and rank_int != int(expected_rank):
        raise ValueError(f"rank={rank_int} disagrees with group rank {int(expected_rank)}")
    return rank_int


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
        if output.ndim != 2 or packed.ndim != 3:
            raise ValueError("packed and output must have shapes [rows, topk, 2] and [rows, topk]")
        rows, topk = output.shape
        if rows <= 0 or topk <= 0 or packed.shape != (rows, topk, 2):
            raise ValueError(f"packed shape {tuple(packed.shape)} incompatible with output shape {(rows, topk)}")
        if active.ndim != 1 or active.shape[0] < rows:
            raise ValueError(f"active must have at least {rows} entries")
        world = gather_runtime.world_size
        storage_rank = getattr(storage, "rank", None)
        runtime_rank = getattr(gather_runtime, "rank", None)
        if storage_rank is not None and runtime_rank is not None and int(storage_rank) != int(runtime_rank):
            raise ValueError(
                f"Published storage rank={storage_rank} does not match gather runtime rank={runtime_rank}"
            )
        expected_rank = storage_rank if storage_rank is not None else runtime_rank
        self.rank_arg = validate_rank_arg(rank, world, output.device, expected_rank=expected_rank)
        layout = getattr(storage, "layout", None)
        raw_stage = storage.pages.tensor
        self._functional = False
        self.rows, self.topk, self.world = rows, topk, world
        self.storage = storage
        self.output = output

        posted_eligible = False
        if layout is not None:
            if layout.world != world:
                raise ValueError(f"Published storage world={layout.world} does not match group world={world}")
            padded_slots = ((rows + world - 1) // world) * world
            posted_eligible = (
                published_candidate_exchange is not None
                and rows <= layout.max_rows
                and topk <= layout.topk
                and topk <= 2048
                and world <= 16
                and padded_slots * topk * 8 <= layout.p1_bank_bytes
                and rows * topk * 4 <= layout.p2_bank_bytes
                and padded_slots * 8 <= layout.meta_bank_bytes
                and rows * 4 <= layout.p2_len_bank_bytes
                and raw_stage.numel() >= layout.total_bytes
            )

        if posted_eligible:
            self._use_posted = True
            self.stage = raw_stage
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
        if layout is not None:
            if layout.p1_off0 != 0:
                raise ValueError("Fallback published read requires layout.p1_off0 == 0")
            # Restrict fallback writes strictly to Phase-1 bank 0 so posted signals and dedup staging stay untouched.
            self.stage = raw_stage[layout.p1_off0 : layout.p1_off0 + layout.p1_bank_bytes]
            peer_records_cap = layout.p1_bank_bytes // (topk * 8)
            if self.stage.numel() < packed.nbytes or rows > peer_records_cap:
                raise ValueError("published fallback buffer too small for payload without overlapping posted regions")
        else:
            self.stage = raw_stage
            if self.stage.numel() < packed.nbytes:
                raise ValueError("published candidate storage must hold every local score and ID")

        owned = -(-rows // world)
        self.zero, self.ready = storage.zero, storage.ready
        self.fence = PreparedAllReduce(self.zero, self.ready, runtime=reduction_runtime,
            session=session, coordinator=coordinator, name=name+".publication")
        device = output.device
        self.global_rows = torch.arange(owned, device=device) + rank * owned
        self.owned = owned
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

    def functional(self, *, session=None):
        self._functional = True
        if session is not None:
            register_finalizer(session, self._release_examples)
        else:
            self._release_examples()
        return self

    def _release_examples(self):
        self.output = None

    def plans(self):
        if self._use_posted:
            return (("published_posted", self.posted_plan),)
        return (("publication", self.fence.plan), ("transport", self.read.plan),
                ("selection", self.fold.plan), ("replication", self.replicate.gather.plan))

    def __call__(self, packed, active, *, dependencies, output=None):
        if self._use_posted:
            if not packed.is_cuda:
                raise RuntimeError("posted candidate exchange requires CUDA")
            if output is None:
                out = torch.empty((self.rows, self.topk), dtype=torch.int32, device=packed.device)
            else:
                out = output
            published_candidate_exchange(
                packed,
                active[:self.rows],
                self.storage.pages.addresses,
                out,
                rank=self.rank_arg,
                layout=self.storage.layout,
                stage=self.stage,
                dependencies=dependencies,
            )
            return out
        _publish(packed, self.stage, self.zero, self.ready, list(dependencies), self.fence.handle)
        raw = self.read(self.sources, self.slots, self.counts, dependencies=(self.stage, self.ready))
        mine = active[self.global_rows.clamp_max(self.rows - 1)] & (self.global_rows < self.rows)
        values, ids, lengths = self.candidates(raw.view(torch.float32).view(self.owned, self.world * self.topk, 2), mine)
        result = self.replicate(self.fold(values, lengths, ids))
        if output is not None:
            output.copy_(result)
            return output
        return result
