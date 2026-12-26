# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Own a split CUDA submission until the originating stream joins it."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

import torch
from b12x.preparation import types as lifecycle

def _fallback_quarantine() -> list[object]:
    quarantine = getattr(lifecycle, "_DRAIN_QUARANTINE", None)
    if quarantine is None:
        quarantine = []
        setattr(lifecycle, "_DRAIN_QUARANTINE", quarantine)
    return quarantine


def quarantine_cuda_work(*owners):
    fn = getattr(lifecycle, "quarantine_cuda_work", None)
    if fn is not None:
        return fn(*owners)
    _fallback_quarantine().extend(owners)


def cuda_work_quarantined() -> bool:
    fn = getattr(lifecycle, "cuda_work_quarantined", None)
    if fn is not None:
        return bool(fn())
    return bool(getattr(lifecycle, "_DRAIN_QUARANTINE", None))


def check_cuda_work():
    fn = getattr(lifecycle, "check_cuda_work", None)
    if fn is not None:
        return fn()
    if getattr(lifecycle, "_DRAIN_QUARANTINE", None):
        raise RuntimeError("CUDA work quarantined after unconfirmed drain; process must exit")


try:
    from ignition.preparation.compilation import (
        forward_execution,
        register_forward_abort,
        retire_forward_abort,
    )
except ImportError:
    _FORWARD_ABORTS: ContextVar[dict | None] = ContextVar("flare_forward_aborts", default=None)

    def register_forward_abort(abort, handle):
        """Register an opaque fork before submission, until its full join."""
        pending = _FORWARD_ABORTS.get()
        if pending is not None:
            pending[abort, handle] = None

    def retire_forward_abort(abort, handle):
        pending = _FORWARD_ABORTS.get()
        if pending is not None:
            pending.pop((abort, handle), None)

    @contextmanager
    def forward_execution(*owners):
        """Abort only this invocation's unjoined work, before its owners unwind."""
        check_cuda_work()
        pending = {}
        token = _FORWARD_ABORTS.set(pending)
        try:
            yield
            if pending:
                raise RuntimeError("forward returned with unjoined auxiliary work")
        except BaseException as error:
            while pending:
                (abort, handle), _ = pending.popitem()
                try:
                    abort(handle, error)
                except BaseException as failure:
                    quarantine_cuda_work(abort, handle)
                    error.add_note(f"forward abort failed; process quarantined: {failure!r}")
            if cuda_work_quarantined():
                quarantine_cuda_work(*owners)
            raise
        finally:
            _FORWARD_ABORTS.reset(token)


try:
    from ignition.preparation.core_storage import guard_cuda_backing
except ImportError:
    @contextmanager
    def guard_cuda_backing(*owners, storage=None):
        """Pin owners if a CUDA drain or submission with no safe recovery fails."""
        try:
            check_cuda_work()
            if storage is not None and getattr(storage, "error", None) is not None:
                raise RuntimeError("native core allocator failed") from storage.error
            yield
            check_cuda_work()
            if storage is not None and getattr(storage, "error", None) is not None:
                raise RuntimeError("native core allocator failed") from storage.error
        except BaseException as error:
            quarantine_cuda_work(*owners, storage)
            error.add_note("CUDA work unconfirmed; backing retained until process exit")
            raise


class StreamFork:
    def __init__(self, device, stream, *owners):
        check_cuda_work()
        self.device, self.stream = device, stream
        self.main = torch.cuda.current_stream(device)
        self.auxiliary = torch.cuda.ExternalStream(stream, device=device)
        self.owners = owners

    def streams(self, device, stream):
        check_cuda_work()
        if stream != self.stream or device != self.device or torch.cuda.current_stream(device) != self.main:
            raise RuntimeError("auxiliary work must join its original streams")
        return self.main, self.auxiliary

    @contextmanager
    def submit(self, abort, handle, *, start=True, launch=True):
        """Register before ordering, even if the worker runs only at join."""
        producer_error = None
        try:
            if start:
                register_forward_abort(abort, handle)
                self.auxiliary.wait_stream(self.main)
            with torch.cuda.stream(self.auxiliary) if launch else nullcontext():
                try:
                    yield self.auxiliary
                except BaseException as error:
                    producer_error = error
                    raise
        except BaseException as error:
            if producer_error is not None and producer_error is not error:
                # Restoring the caller's stream also failed. Do not enqueue a join
                # from an unknown context or replace the original producer error.
                quarantine_cuda_work(self)
                retire_forward_abort(abort, handle)
                producer_error.add_note(f"stream exit failed; process quarantined: {error!r}")
                raise producer_error from None
            abort(handle, error)
            raise

    def drain_after_abort(self, error, branch):
        """Never stall on a benchmark gate that the caller may still hold."""
        try:
            check_cuda_work()
            self.main.wait_stream(self.auxiliary)
            if torch.cuda.current_stream() != self.main:
                raise RuntimeError("cannot check capture outside the originating stream")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("cannot confirm a CUDA drain during capture")
            if not self.main.query():
                raise RuntimeError(f"{branch} drain still pending")
        except BaseException as drain:
            quarantine_cuda_work(self)
            error.add_note(f"{branch} drain failed; process quarantined: {drain!r}")
            return False
        return True
