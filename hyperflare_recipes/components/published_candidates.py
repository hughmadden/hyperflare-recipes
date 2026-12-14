# SPDX-License-Identifier: Apache-2.0

"""Select complete query rows via posted-write candidate exchange or peer reads."""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path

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

from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    PreparedCall,
    custom_plan,
    make_fixed_contract,
)
from ignition.preparation.tuning import declare, register_finalizer
from hyperflare_recipes.components.candidate_rows import PreparedCandidateRows
from hyperflare_recipes.components.collectives import PreparedAllReduce, _all_reduce
from hyperflare_recipes.components.ordered_row_topk import PreparedOrderedRowTopK
from hyperflare_recipes.components.peer_record_gather import PreparedPeerRecordGather
from hyperflare_recipes.components.row_ownership import PreparedGatheredRows
from hyperflare_recipes.components.shared_pages import SharedPages


_EXCHANGE_KERNELS = (
    "posted_push_candidates",
    "fused_owner_topk_push_selected",
    "wait_and_unpack_selected",
    "advance_candidate_step",
)


def _posted_program_key() -> str:
    if _posted_mod is None:
        return "unavailable"
    cu = Path(_posted_mod.__file__).with_name("posted_kernels.cu")
    if cu.is_file():
        return hashlib.sha256(cu.read_bytes()).hexdigest()
    return "builtin"


@dataclass(frozen=True, kw_only=True)
class PublishedExchangePlan:
    """Fixed-contract query metadata for posted-write candidate exchange."""

    rows: int
    topk: int
    world: int
    max_rows: int
    chunk_records: int
    program_key: str = ""

    def __post_init__(self):
        if not self.program_key:
            object.__setattr__(self, "program_key", _posted_program_key())


_POSTED_CONTRACT = make_fixed_contract(
    component_id="flare.published_candidate_exchange",
    query_type=PublishedExchangePlan,
    backend="posted",
)


@dataclass(frozen=True)
class _PostedKernelState:
    """Retains the loaded CUDA module owner and entrypoints for one device."""

    device_index: int | None
    module: object
    kernels: dict[str, object]
    required_kernels: tuple[str, ...]
    program_key: str
    __b12x_dependencies__: tuple[object, ...] = ()

    def verify(self) -> None:
        if self.device_index is not None:
            missing = [name for name in self.required_kernels if name not in self.kernels]
            if missing:
                raise RuntimeError(
                    f"posted CUDA kernels missing on device {self.device_index}: {missing}"
                )


def _is_symbolic_tensor(tensor: torch.Tensor) -> bool:
    from torch._subclasses.fake_tensor import FakeTensor

    return isinstance(tensor, FakeTensor) or bool(tensor.is_meta)


def _materialize_posted_state(
    ordinal: int | None,
    *,
    required_kernels: tuple[str, ...],
    prepare_fn=None,
) -> _PostedKernelState:
    fn = prepare_posted_kernels if prepare_fn is None else prepare_fn
    if fn is None:
        raise RuntimeError("posted FlashInfer kernels unavailable")
    if ordinal is None:
        return _PostedKernelState(
            device_index=None,
            module=None,
            kernels={},
            required_kernels=tuple(required_kernels),
            program_key=_posted_program_key(),
        )
    funcs = fn(ordinal)
    loaded = None if _posted_mod is None else getattr(_posted_mod, "_LOADED_MODULES", {}).get(ordinal)
    module = None if loaded is None else loaded[0]
    if not isinstance(funcs, dict):
        funcs = {} if funcs is None else dict(funcs)
    return _PostedKernelState(
        device_index=ordinal,
        module=module,
        kernels=funcs,
        required_kernels=tuple(required_kernels),
        program_key=_posted_program_key(),
    )


def declare_posted_plan(
    *,
    contract,
    query,
    invocation: Mapping | FrozenMapping,
    device: torch.device,
    required_kernels: tuple[str, ...],
    session,
    name: str | None,
    prepare_fn=None,
) -> Plan:
    """Register one fixed posted-CUDA operation via b12x custom_plan without eager compilation."""
    resolved_device = torch.device(device)
    req_kernels = tuple(required_kernels)

    def materialize(selection, detected):
        del selection
        return _materialize_posted_state(
            detected.ordinal,
            required_kernels=req_kernels,
            prepare_fn=prepare_fn,
        )

    plan = custom_plan(
        contract=contract,
        query=query,
        invocation=FrozenMapping(invocation),
        compile_jobs=lambda config, detected: (),
        memory_requirements=lambda config, detected: MemoryRequirements(),
        materialize=materialize,
        device=resolved_device,
    )
    if session is not None:
        request_name = name if name is not None else f"{contract.component_id}.{id(plan)}"
        declare(
            session,
            (
                plan.request(
                    name=request_name,
                    prepare_call=lambda state: PreparedCall(run=state.verify, owners=(state,)),
                ),
            ),
        )
    return plan


def ensure_posted_kernels_prepared(
    posted_plan: Plan | None,
    standalone_cache: dict[int, _PostedKernelState],
    *tensors: torch.Tensor,
    required_kernels: tuple[str, ...],
    prepare_fn=None,
) -> _PostedKernelState | None:
    """Verify prepared session state or lazily bind posted kernels once per device without session."""
    if any(_is_symbolic_tensor(t) for t in tensors):
        return None
    prepared = None if posted_plan is None else posted_plan.prepared
    if prepared is not None:
        return prepared.state
    ref = next((t for t in tensors if t.is_cuda), None)
    if ref is None:
        return None
    idx = ref.device.index
    if idx is None:
        idx = torch.cuda.current_device()
    state = standalone_cache.get(idx)
    if state is None:
        state = _materialize_posted_state(
            idx,
            required_kernels=tuple(required_kernels),
            prepare_fn=prepare_fn,
        )
        standalone_cache[idx] = state
    return state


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
        if not _is_symbolic_tensor(rank):
            rank_val = int(rank.as_subclass(torch.Tensor).item())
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

        self._standalone_states: dict[int, _PostedKernelState] = {}
        if posted_eligible:
            self._use_posted = True
            self.stage = raw_stage
            program_key = _posted_program_key()
            query = PublishedExchangePlan(
                rows=rows,
                topk=topk,
                world=world,
                max_rows=layout.max_rows,
                chunk_records=layout.record_stage_chunk_records,
                program_key=program_key,
            )
            self.posted_plan = declare_posted_plan(
                contract=_POSTED_CONTRACT,
                query=query,
                invocation={
                    "rows": rows,
                    "topk": topk,
                    "world": world,
                    "max_rows": layout.max_rows,
                    "chunk_records": layout.record_stage_chunk_records,
                    "program_key": program_key,
                },
                device=output.device,
                required_kernels=_EXCHANGE_KERNELS,
                session=session,
                name=f"{name}.posted",
                prepare_fn=lambda dev: prepare_posted_kernels(dev),
            )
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
            ensure_posted_kernels_prepared(
                self.posted_plan,
                self._standalone_states,
                packed,
                output if output is not None else packed,
                required_kernels=_EXCHANGE_KERNELS,
                prepare_fn=lambda dev: prepare_posted_kernels(dev),
            )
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
