# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run independent prepared work on a dedicated side stream inside captured graphs.

A *task* is a Python callable registered once at preparation (``register``) that launches prepared kernels on the
current stream, reading ``inputs`` and writing only ``outputs`` (every buffer it touches is allocated by the traced
forward on the main stream and passed in, never allocated inside the task). The traced forward calls ``launch``: the
side stream waits for the main stream (fork), the task runs there, and an event is recorded after it. ``join`` makes
the main stream wait for that event only (not the side stream's tail, so later tasks on the same stream keep
running). Both operators take every input and output, so Inductor keeps all of them alive until the join and orders
every reader of an output after it; a tensor listed in ``join``'s outputs that the task never touched (an anchor) is
only declared written, which orders its later readers after the join too.

Streams are created with ``cuStreamCreate`` (non-blocking), one per device and purpose, never from PyTorch's
round-robin pool (it can alias a later capture stream; same reason as ``ScratchArena.auxiliary_stream``).
"""

import itertools
import threading

import torch

from hyperflare_recipes.components.stream_fork import (
    check_cuda_work,
    cuda_work_quarantined,
    quarantine_cuda_work,
    register_forward_abort,
    retire_forward_abort,
)

_STREAMS = {}  # (device index, purpose, low_priority, high_priority) -> torch.cuda.ExternalStream
_TASKS = {}    # handle -> Task
_EVENTS = {}   # handle -> torch.cuda.Event recorded after the task's last launch
_PENDING_WORK: dict[int, "_SideWork | _LaunchReservation"] = {}  # handle -> in-flight work ownership
_RETIRING_EVENTS: set[int] = set()  # id(event) for retiring legacy direct-_EVENTS entries
_HANDLES = itertools.count(1)
_LOCK = threading.Lock()
# Test hook: launch order as ("launch" | "join" | "wait_on", handle, purpose) tuples; None = not recorded.
TRACE = None


def _same_stream(a, b) -> bool:
    if a == b:
        return True
    sa = getattr(a, "cuda_stream", None)
    sb = getattr(b, "cuda_stream", None)
    return sa is not None and sa == sb


class _LaunchReservation:
    """Sentinel reserving ``_PENDING_WORK[handle]`` atomically before stream setup."""

    def __init__(self, device, stream, *owners):
        self.device = device
        self.stream = int(stream)
        self.owners = owners


class _SideWork:
    """Own a side-stream launch until its originating stream joins or aborts it."""

    def __init__(self, device, stream, *owners):
        check_cuda_work()
        self.device = device
        self.stream = int(stream)
        self.main = torch.cuda.current_stream(device)
        self.auxiliary = torch.cuda.ExternalStream(stream, device=device)
        self.owners = owners
        self.event = None
        self.retiring: bool = False

    def verify_originating_stream(self, device) -> object:
        check_cuda_work()
        if device != self.device or not _same_stream(torch.cuda.current_stream(device), self.main):
            raise RuntimeError("side stream must join its original stream")
        return self.main

    def drain_after_abort(self, error: BaseException) -> bool:
        try:
            check_cuda_work()
            if self.event is not None:
                self.main.wait_event(self.event)
            else:
                self.main.wait_stream(self.auxiliary)
            if not _same_stream(torch.cuda.current_stream(), self.main):
                raise RuntimeError("cannot check capture outside the originating stream")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("cannot confirm a CUDA drain during capture")
            if not self.main.query():
                raise RuntimeError("side stream drain still pending")
        except BaseException as drain:
            quarantine_cuda_work(self)
            error.add_note(f"side stream drain failed; process quarantined: {drain!r}")
            return False
        return True


def _retire_task(
    handle: int,
    *,
    expected_work: "_SideWork | None" = None,
    expected_event: object = None,
) -> bool:
    with _LOCK:
        retired = False
        work = None
        if expected_work is not None:
            if _PENDING_WORK.get(handle) is expected_work:
                _PENDING_WORK.pop(handle, None)
                retired = True
            ev = expected_event if expected_event is not None else expected_work.event
            if ev is not None and _EVENTS.get(handle) is ev:
                _EVENTS.pop(handle, None)
                retired = True
            expected_work.retiring = False
            if retired:
                retire_forward_abort(_abort_task, (handle, expected_work))
        elif expected_event is not None:
            if _EVENTS.get(handle) is expected_event:
                _EVENTS.pop(handle, None)
                retired = True
            _RETIRING_EVENTS.discard(id(expected_event))
            if retired:
                retire_forward_abort(_abort_task, handle)
        else:
            ev = _EVENTS.pop(handle, None)
            if ev is not None:
                _RETIRING_EVENTS.discard(id(ev))
                retired = True
            work = _PENDING_WORK.pop(handle, None)
            if work is not None:
                if isinstance(work, _SideWork):
                    work.retiring = False
                retired = True
            if retired:
                if isinstance(work, _SideWork):
                    retire_forward_abort(_abort_task, (handle, work))
                retire_forward_abort(_abort_task, handle)
        return retired


def _abort_task(
    target: "int | tuple[int, _SideWork]",
    error: BaseException,
    *,
    expected_work: "_SideWork | None" = None,
) -> None:
    if isinstance(target, tuple):
        handle, bound_work = target
        if expected_work is None:
            expected_work = bound_work
    else:
        handle = target
    with _LOCK:
        current = _PENDING_WORK.get(handle)
        if expected_work is not None:
            if current is not expected_work:
                retire_forward_abort(_abort_task, (handle, expected_work))
                return
            if current.retiring:
                return
            current.retiring = True
            work = current
            retire_forward_abort(_abort_task, (handle, expected_work))
        else:
            if current is None or isinstance(current, _LaunchReservation):
                ev = _EVENTS.pop(handle, None)
                if ev is not None:
                    _RETIRING_EVENTS.discard(id(ev))
                if isinstance(current, _LaunchReservation):
                    _PENDING_WORK.pop(handle, None)
                retire_forward_abort(_abort_task, handle)
                return
            if current.retiring:
                return
            current.retiring = True
            work = current
            retire_forward_abort(_abort_task, (handle, work))
            retire_forward_abort(_abort_task, handle)
    if work.drain_after_abort(error):
        _retire_task(handle, expected_work=work, expected_event=work.event)


def _cuda_device_index(device) -> int:
    device = torch.device(device)
    if device.type != "cuda" or device.index is None:
        raise ValueError(f"side_stream requires an explicit CUDA device index (e.g. 'cuda:0'), got {device!r}")
    return device.index


def side_stream(device, purpose, *, low_priority: bool = False, high_priority: bool = False):
    """Return the dedicated side stream of ``purpose`` on ``device`` (created on first use)."""
    if low_priority and high_priority:
        raise ValueError("side_stream cannot set both low_priority and high_priority")
    index = _cuda_device_index(device)
    key = (index, purpose, bool(low_priority), bool(high_priority))
    stream = _STREAMS.get(key)
    if stream is None:
        from cuda.bindings import driver as cuda

        with torch.cuda.device(index):
            handle = None
            if (
                (low_priority or high_priority)
                and hasattr(cuda, "cuCtxGetStreamPriorityRange")
                and hasattr(cuda, "cuStreamCreateWithPriority")
            ):
                try:
                    p_status, least_prio, greatest_prio = cuda.cuCtxGetStreamPriorityRange()
                    if p_status == cuda.CUresult.CUDA_SUCCESS:
                        target_prio = int(greatest_prio) if high_priority else int(least_prio)
                        c_status, c_handle = cuda.cuStreamCreateWithPriority(
                            cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, target_prio
                        )
                        if c_status == cuda.CUresult.CUDA_SUCCESS:
                            handle = c_handle
                except Exception:
                    handle = None
            if handle is None:
                status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
                if status != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cannot create the {purpose} side stream: {status}")
            stream = torch.cuda.ExternalStream(int(handle), device=torch.device("cuda", index))
        _STREAMS[key] = stream
    return stream


def streams_on(device, purposes=None):
    """Return registered side streams created on ``device`` (optionally filtered by ``purposes``)."""
    index = _cuda_device_index(device)
    allowed = None if purposes is None else frozenset(purposes)
    return tuple(
        stream
        for (dev_idx, purpose, _, _), stream in _STREAMS.items()
        if dev_idx == index and (allowed is None or purpose in allowed)
    )


def _validate_stream_handle(target_stream, *, allow_symint: bool) -> None:
    if isinstance(target_stream, bool):
        raise ValueError(
            f"side-stream wait_on requires a non-negative integer stream handle, got {target_stream!r}"
        )
    if allow_symint and isinstance(target_stream, torch.SymInt):
        return
    if type(target_stream) is not int or target_stream < 0:
        raise ValueError(
            f"side-stream wait_on requires a non-negative integer stream handle, got {target_stream!r}"
        )


class Task:
    """A registered side-stream task: ``run(inputs, outputs)`` on the stream named ``purpose`` of ``device``."""

    def __init__(self, run, purpose, device, *, low_priority: bool = False, high_priority: bool = False):
        if not callable(run) or not isinstance(purpose, str) or not purpose:
            raise ValueError("a side-stream task needs a callable and a purpose name")
        self.run, self.purpose = run, purpose
        self.low_priority = bool(low_priority)
        self.high_priority = bool(high_priority)
        self.stream_handle = int(
            side_stream(device, purpose, low_priority=self.low_priority, high_priority=self.high_priority).cuda_stream
        )
        self.handle = next(_HANDLES)
        self._closed = False
        with _LOCK:
            _TASKS[self.handle] = self

    def _require_open(self) -> None:
        if torch.compiler.is_compiling() or isinstance(self.handle, torch.SymInt):
            # Under TorchDynamo/AOT unbacked_sources tracing, ``self.handle`` is an unbacked
            # SymInt, compile_pool workers have an empty process-local ``_TASKS`` dict, and
            # ``forward_metadata`` pickles local/lambda ``self.run`` closures into ``_Unavailable``
            # (so touching ``self.run`` emits a ``___check_type_id(..., _Unavailable)`` guard that
            # fails binding on live ranks). Check only ``_closed`` while tracing; eager calls and
            # runtime ``_launch``/``_join``/``_wait_on`` verify ``_TASKS`` and ``run`` on execution.
            if getattr(self, "_closed", False):
                raise RuntimeError(f"side-stream task ({self.purpose}) is closed")
            return
        with _LOCK:
            closed = getattr(self, "_closed", False)
            unregistered = self.handle not in _TASKS
            stopped = self.run is None
        if closed or unregistered or stopped:
            raise RuntimeError(f"side-stream task {self.handle} ({self.purpose}) is closed")

    def launch(self, anchor, inputs, outputs):
        """Traced: fork after ``anchor`` (read only) and the inputs' producers; run the task on the side stream."""
        self._require_open()
        _check_disjoint(anchor, inputs, outputs, check_storage=not torch.compiler.is_compiling())
        _launch(anchor, list(inputs), list(outputs), self.handle, self.stream_handle)
        return outputs

    def join(self, dependency, inputs, outputs):
        """Traced: the main stream waits for this task; ``dependency`` (read only) pins the join after its producer."""
        self._require_open()
        _check_disjoint(dependency, inputs, outputs, check_storage=not torch.compiler.is_compiling())
        _join(dependency, list(inputs), list(outputs), self.handle)
        return outputs

    def wait_on(self, target_stream_handle: int, dependency, outputs, *, retire: bool = False):
        """Traced: ``target_stream_handle`` waits for this task's completion event without stalling main stream.

        By default (``retire=False``), this is a mid-flight cross-stream wait that must be followed by
        a trailing :meth:`join` to retire the in-flight event. Pass ``retire=True`` for a terminal
        handoff when no trailing ``join`` will follow.
        """
        self._require_open()
        _validate_stream_handle(target_stream_handle, allow_symint=True)
        _check_disjoint(dependency, (), outputs, check_storage=not torch.compiler.is_compiling())
        _wait_on(dependency, list(outputs), self.handle, target_stream_handle, bool(retire))
        return outputs

    def close(self) -> None:
        """Deregister this task so its closure no longer pins device tensors in module globals.

        Fails closed if a previous launch has not been joined or retired yet.
        Standalone callers that retire a launch via cross-stream ``wait_on(..., retire=True)``
        without a trailing ``join`` must synchronize the device before calling ``close``.
        """
        with _LOCK:
            if self.handle in _EVENTS or self.handle in _PENDING_WORK:
                raise RuntimeError(
                    f"cannot close side-stream task {self.handle} ({self.purpose}) while a launch is still in flight; "
                    "join or retire the task before closing"
                )
            _TASKS.pop(self.handle, None)
            self.run = None
            self._closed = True


def register(run, purpose, device, *, low_priority: bool = False, high_priority: bool = False):
    return Task(run, purpose, device, low_priority=low_priority, high_priority=high_priority)


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[object, object, object] | None:
    """Return ``(space_key, byte_lo, byte_hi)`` for a non-empty tensor, safe under FakeTensorMode."""
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    shape = tensor.shape
    if any(statically_known_true(dim == 0) for dim in shape):
        return None
    storage = tensor.untyped_storage()
    is_symbolic_storage = isinstance(tensor, FakeTensor) or tensor.is_meta
    base_ptr = 0 if is_symbolic_storage else int(storage.data_ptr())
    if base_ptr != 0:
        space_key: object = ("addr", tensor.device)
    else:
        space_key = ("storage", int(storage._cdata))

    itemsize = int(tensor.element_size())
    offset = tensor.storage_offset()
    strides = tensor.stride()
    lo_elem = offset
    hi_elem = offset
    for dim, stride in zip(shape, strides, strict=True):
        if isinstance(dim, int) and isinstance(stride, int):
            if dim > 1:
                delta = (dim - 1) * stride
                if delta >= 0:
                    hi_elem = hi_elem + delta
                else:
                    lo_elem = lo_elem + delta
        elif statically_known_true(dim >= 0) and statically_known_true(stride >= 0):
            hi_elem = hi_elem + torch.sym_max(dim - 1, 0) * stride
        elif statically_known_true(dim >= 0) and statically_known_true(stride < 0):
            lo_elem = lo_elem + torch.sym_max(dim - 1, 0) * stride
        else:
            nbytes = storage.nbytes()
            hi_bytes = 1 if statically_known_true(nbytes <= 0) else nbytes
            return (space_key, base_ptr, base_ptr + hi_bytes)
    return (space_key, base_ptr + lo_elem * itemsize, base_ptr + (hi_elem + 1) * itemsize)


def _spans_may_overlap(lo: object, hi: object, prev_lo: object, prev_hi: object) -> bool:
    if (
        isinstance(lo, int)
        and isinstance(hi, int)
        and isinstance(prev_lo, int)
        and isinstance(prev_hi, int)
    ):
        return lo < prev_hi and prev_lo < hi
    from torch.fx.experimental.symbolic_shapes import statically_known_false

    return not statically_known_false(lo < prev_hi) and not statically_known_false(prev_lo < hi)


def _check_disjoint(anchor, inputs, outputs, *, check_storage: bool = True):
    # A mutated operand may not alias another operand of the same call (functionalization); fail at trace time.
    seen_tensors: list[tuple[torch.Tensor, str]] = []
    seen_spans: dict[object, list[tuple[object, object, str]]] = {}
    for role, group in (("anchor", (anchor,)), ("input", inputs), ("output", outputs)):
        for tensor in group:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"side-stream {role} must be a tensor")
            for prev_tensor, prev_role in seen_tensors:
                if prev_tensor is tensor and "output" in (prev_role, role):
                    raise ValueError("a side-stream output may not also be passed as another operand")
            seen_tensors.append((tensor, role))

            if not check_storage:
                continue
            span = _tensor_byte_span(tensor)
            if span is None:
                continue
            space_key, lo, hi = span
            bucket = seen_spans.setdefault(space_key, [])
            for prev_lo, prev_hi, prev_role in bucket:
                if "output" in (prev_role, role) and _spans_may_overlap(lo, hi, prev_lo, prev_hi):
                    raise ValueError(
                        "a side-stream output may not alias or overlap storage with another operand"
                    )
            bucket.append((lo, hi, role))


def _record(kind, handle):
    if TRACE is not None:
        task = _TASKS.get(handle)
        if task is None:
            raise RuntimeError(f"side-stream {kind} on closed or unregistered task {handle}")
        TRACE.append((kind, handle, task.purpose))


@torch.library.custom_op("flare::side_stream_launch", mutates_args=("outputs",))
def _launch(anchor: torch.Tensor, inputs: list[torch.Tensor], outputs: list[torch.Tensor],
            handle: int, stream: int) -> None:
    check_cuda_work()
    reservation = _LaunchReservation(anchor.device, stream, anchor, tuple(inputs), tuple(outputs))
    with _LOCK:
        if handle in _EVENTS or handle in _PENDING_WORK:
            task = _TASKS.get(handle)
            purpose = task.purpose if task is not None else "<unknown>"
            raise RuntimeError(
                f"side-stream launch while a previous launch of task {handle} ({purpose}) is still in flight"
            )
        task = _TASKS.get(handle)
        if task is None or task.run is None:
            raise RuntimeError(f"side-stream launch on closed or unregistered task {handle}")
        _PENDING_WORK[handle] = reservation
    device = anchor.device
    work = None
    registered = False
    submitted = False
    producer_error = None
    exit_handled = False
    try:
        work = _SideWork(device, stream, task, anchor, tuple(inputs), tuple(outputs))
        with _LOCK:
            if _PENDING_WORK.get(handle) is not reservation:
                raise RuntimeError(
                    f"side-stream launch reservation for task {handle} was lost before stream setup"
                )
            _PENDING_WORK[handle] = work
        register_forward_abort(_abort_task, (handle, work))
        registered = True
        try:
            submitted = True
            work.auxiliary.wait_stream(work.main)
            _record("launch", handle)
            with torch.cuda.stream(work.auxiliary):
                try:
                    task.run(inputs, outputs)
                    event = torch.cuda.Event()
                    event.record(work.auxiliary)
                except BaseException as error:
                    producer_error = error
                    raise
                work.event = event
                work.owners = (*work.owners, event)
            with _LOCK:
                if _PENDING_WORK.get(handle) is not work:
                    raise RuntimeError(
                        f"side-stream launch ownership for task {handle} was lost before event publication"
                    )
                _EVENTS[handle] = event
        except BaseException as error:
            if producer_error is not None and producer_error is not error:
                # Restoring the caller's stream also failed. Do not enqueue a join
                # from an unknown context or replace the original producer error.
                quarantine_cuda_work(work)
                retire_forward_abort(_abort_task, (handle, work))
                producer_error.add_note(f"stream exit failed; process quarantined: {error!r}")
                exit_handled = True
                raise producer_error from None
            raise
    except BaseException as error:
        if not exit_handled:
            if not submitted:
                if registered:
                    retire_forward_abort(_abort_task, (handle, work))
                with _LOCK:
                    current = _PENDING_WORK.get(handle)
                    if current is reservation or (work is not None and current is work):
                        _PENDING_WORK.pop(handle, None)
            else:
                _abort_task(handle, error, expected_work=work)
        raise


@_launch.register_fake
def _fake_launch(anchor, inputs, outputs, handle, stream):
    _check_disjoint(anchor, inputs, outputs, check_storage=True)


@torch.library.custom_op("flare::side_stream_join", mutates_args=("outputs",))
def _join(dependency: torch.Tensor, inputs: list[torch.Tensor], outputs: list[torch.Tensor], handle: int) -> None:
    with _LOCK:
        if handle not in _TASKS:
            raise RuntimeError(f"side-stream join on closed or unregistered task {handle}")
        event = _EVENTS.get(handle)
        work = _PENDING_WORK.get(handle)
        if isinstance(work, _LaunchReservation):
            event = None
            work = None
        if event is None:
            raise RuntimeError("side-stream join without a preceding launch of the same task")
        if work is not None:
            if work.retiring:
                raise RuntimeError(f"side-stream join while task {handle} is already retiring")
            work.retiring = True
        else:
            if id(event) in _RETIRING_EVENTS:
                raise RuntimeError(f"side-stream join while task {handle} is already retiring")
            _RETIRING_EVENTS.add(id(event))
    if work is not None:
        try:
            main = work.verify_originating_stream(dependency.device)
            work.owners = (*work.owners, dependency, tuple(inputs), tuple(outputs))
            main.wait_event(event)
        except BaseException as error:
            with _LOCK:
                pending = _PENDING_WORK.get(handle) is work or _EVENTS.get(handle) is event
            if pending and not cuda_work_quarantined():
                quarantine_cuda_work(work, event, dependency, tuple(inputs), tuple(outputs))
                retire_forward_abort(_abort_task, (handle, work))
                error.add_note("side stream join failed; process quarantined until exit")
            raise
        _retire_task(handle, expected_work=work, expected_event=event)
        _record("join", handle)
        return
    try:
        torch.cuda.current_stream(dependency.device).wait_event(event)
    except BaseException:
        with _LOCK:
            _RETIRING_EVENTS.discard(id(event))
        raise
    _retire_task(handle, expected_work=None, expected_event=event)
    _record("join", handle)


@_join.register_fake
def _fake_join(dependency, inputs, outputs, handle):
    _check_disjoint(dependency, inputs, outputs, check_storage=True)


@torch.library.custom_op("flare::side_stream_wait_on", mutates_args=("outputs",))
def _wait_on(
    dependency: torch.Tensor,
    outputs: list[torch.Tensor],
    handle: int,
    target_stream: int,
    retire: bool = False,
) -> None:
    _validate_stream_handle(target_stream, allow_symint=False)
    if not dependency.is_cuda:
        raise ValueError(f"side-stream wait_on requires a CUDA dependency tensor, got {dependency.device}")
    with _LOCK:
        if handle not in _TASKS:
            raise RuntimeError(f"side-stream wait_on on closed or unregistered task {handle}")
        event = _EVENTS.get(handle)
        work = _PENDING_WORK.get(handle)
        if isinstance(work, _LaunchReservation):
            event = None
            work = None
        if event is None:
            raise RuntimeError("side-stream wait_on without a preceding launch of the same task")
        if work is not None:
            if work.retiring:
                raise RuntimeError(f"side-stream wait_on while task {handle} is already retiring")
            if retire:
                work.retiring = True
        else:
            if id(event) in _RETIRING_EVENTS:
                raise RuntimeError(f"side-stream wait_on while task {handle} is already retiring")
            if retire:
                _RETIRING_EVENTS.add(id(event))
    try:
        if target_stream == 0:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "side-stream wait_on(target_stream=0) cannot target the legacy default stream during CUDA graph capture"
                )
            stream = torch.cuda.default_stream(dependency.device)
        else:
            stream = torch.cuda.ExternalStream(target_stream, device=dependency.device)
        if work is not None:
            check_cuda_work()
    except BaseException:
        if retire:
            with _LOCK:
                if work is not None:
                    work.retiring = False
                else:
                    _RETIRING_EVENTS.discard(id(event))
        raise
    try:
        stream.wait_event(event)
    except BaseException as error:
        if work is not None:
            if not cuda_work_quarantined():
                quarantine_cuda_work(work, event, dependency, tuple(outputs))
                retire_forward_abort(_abort_task, (handle, work))
                error.add_note("side stream wait_on failed; process quarantined until exit")
        elif retire:
            with _LOCK:
                _RETIRING_EVENTS.discard(id(event))
        raise
    if retire:
        _retire_task(handle, expected_work=work, expected_event=event)
    _record("wait_on", handle)


@_wait_on.register_fake
def _fake_wait_on(dependency, outputs, handle, target_stream, retire=False):
    _validate_stream_handle(target_stream, allow_symint=True)
    _check_disjoint(dependency, (), outputs, check_storage=True)
    if not dependency.is_cuda:
        raise ValueError(f"side-stream wait_on requires a CUDA dependency tensor, got {dependency.device}")
