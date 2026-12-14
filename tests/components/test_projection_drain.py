# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Indexed projection ownership, including partial enqueue and failed joins."""

import gc
import os
import weakref
from contextlib import contextmanager

import pytest
import torch
from b12x.preparation import types

from hyperflare_recipes.components import projection_overlap as overlap, sm103_projection


class Owner:
    def __init__(self, event):
        self.index_ready_event = event


class IndexedProjection:
    def __init__(self, handle, event, stream=91, device="cpu"):
        self.handle = handle
        self.owner = Owner(event)
        overlap._AUX_INDEXED_OWNERS[handle] = self.owner
        self.stream = stream
        self.x = torch.ones((1, 128), device=device)
        self.iq = torch.empty((1, 32 * 128), device=device)
        self.iw = torch.empty((1, 32), device=device)
        self.q = torch.empty((1, 512), device=device)
        self.packed = [torch.empty(32, device=device)]
        self.scales = [torch.empty(4, device=device)]
        self.scratch = torch.empty(16, device=device)

    def start(self):
        x = self.x
        overlap._start_attn_aux_indexed(
            x, x, x, x, x, x, None, None, 0, 11, None, None,
            x, x, None, None, 0, 22, x, 33, self.q, self.iq, self.iw,
            self.packed, self.scales, [44], [0], [1], self.scratch,
            512, 128, 64, 0.125, self.stream, self.handle,
        )

    def index(self):
        overlap._join_attn_aux_indexer(
            self.x, self.x, self.x, self.x, self.x, self.iq, self.iw,
            self.packed, self.scales, self.stream, self.handle,
        )

    def join(self):
        overlap._join_attn_aux_indexed(
            self.x, self.x, self.x, None, None, None, self.q, self.scratch,
            self.stream, self.handle,
        )

    def refs(self):
        return tuple(weakref.ref(t) for t in (
            self.owner, self.owner.index_ready_event, self.scratch, self.q,
            self.iq, self.iw, self.x, self.packed[0], self.scales[0],
        ))


@pytest.fixture
def streams(monkeypatch):
    # Synthetic streams have no device users after test teardown.
    monkeypatch.setattr(types, "_DRAIN_QUARANTINE", [], raising=False)
    monkeypatch.setattr(overlap, "_PENDING_INDEX_EVENTS", {})
    monkeypatch.setattr(overlap, "_PENDING_INDEX_WORK", {}, raising=False)
    log, faults = [], {}

    def step(name):
        log.append(name)
        if name in faults:
            raise faults[name](name)

    class Stream:
        def wait_stream(self, other):
            step("join" if self is main else "fork")

        def wait_event(self, event):
            step("wait")

        def query(self):
            step("completion")
            return "pending" not in faults

    class Event:
        def record(self, stream):
            step("record")

    main, side = Stream(), Stream()

    @contextmanager
    def scope(stream):
        try:
            yield
        finally:
            step("exit")

    def launch(*args):
        args[6].fill_(2.0)
        step("query" if args[8] == 11 else "index")

    from b12x.attention import dsa_indexer

    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda *a, **k: side)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: main)
    monkeypatch.setattr(torch.cuda, "stream", scope)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: "capture" in faults)
    monkeypatch.setattr(overlap, "_run_mxfp8_with_rope", launch)
    monkeypatch.setattr(sm103_projection, "bf16_out", lambda src, weight, out, plan: out.fill_(8.0))
    monkeypatch.setattr(types, "plan_from_handle", lambda h: h)
    monkeypatch.setattr(dsa_indexer, "quantize_q_mxfp4", lambda *a, **k: step("quantize"))
    return Event, log, faults


@pytest.mark.parametrize("where", ("index", "quantize", "record", "query", "exit", "wait"))
def test_failed_enqueue_drains_whole_branch_before_reuse(streams, where):
    event, log, faults = streams
    p = IndexedProjection(101, event())
    faults[where] = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt, match=where):
        p.start()
        p.index()
    assert log[-2:] == ["join", "completion"]
    assert not overlap._PENDING_INDEX_EVENTS
    faults.clear()
    log.clear()
    p.start()
    p.index()
    p.join()
    assert log == ["fork", "index", "quantize", "record", "query", "exit", "wait", "join"]
    assert p.iw.eq(1).all() and p.q.eq(2).all()
    refs = p.refs()
    del p
    gc.collect()
    assert not any(ref() is not None for ref in refs)


@pytest.mark.parametrize("primary, secondary", (
    ("query", "join"), ("record", "completion"), ("wait", "completion"),
    ("query", "capture"), ("query", "exit"), ("join", None), ("wait", "pending"),
))
def test_uncertain_join_quarantines_event_scratch_and_plans(streams, primary, secondary):
    event, log, faults = streams
    p = IndexedProjection(102, event())
    refs = p.refs()
    faults[primary] = ValueError
    if secondary:
        faults[secondary] = RuntimeError
    with pytest.raises(ValueError, match=primary) as exc:
        p.start()
        p.index()
        p.join()
    if secondary:
        assert secondary in str(exc.value.__notes__)
    del exc
    if secondary == "capture":
        assert "completion" not in log
    before = list(log)
    with pytest.raises(RuntimeError, match="quarantin"):
        IndexedProjection(103, event()).start()
    assert before == log
    del p
    gc.collect()
    assert all(ref() is not None for ref in refs)


def test_foreign_stream_cannot_retire_pending_query(streams):
    event, log, _ = streams
    p = IndexedProjection(107, event())
    p.start()
    refs = p.refs()
    p.stream += 1
    with pytest.raises(RuntimeError, match="original streams"):
        p.join()
    with pytest.raises(RuntimeError, match="quarantin"):
        p.start()
    assert "join" not in log
    del p
    gc.collect()
    assert all(ref() is not None for ref in refs)


def test_early_event_does_not_release_scratch_or_permit_handle_reentry(streams):
    event, log, _ = streams
    p = IndexedProjection(104, event())
    p.start()
    p.index()
    before = list(log)
    with pytest.raises(RuntimeError, match="pending"):
        p.start()
    assert log == before
    other = IndexedProjection(105, event())
    other.start()
    other.join()
    refs = p.refs()
    del p.owner
    gc.collect()
    assert all(ref() is not None for ref in refs)
    p.join()
    assert log.count("join") == 2 and "completion" not in log


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned CUDA device")
def test_device_producer_failure_protects_queued_writes(monkeypatch):
    from b12x.attention import dsa_indexer

    monkeypatch.setattr(types, "_DRAIN_QUARANTINE", [])
    monkeypatch.setattr(overlap, "_PENDING_INDEX_WORK", {})
    monkeypatch.setattr(overlap, "_PENDING_INDEX_EVENTS", {})
    stream = torch.cuda.Stream()
    p = IndexedProjection(106, torch.cuda.Event(), stream.cuda_stream, "cuda")
    complete = torch.cuda.Event()

    def launch(*args):
        args[6].fill_(3)
        if args[8] == 11:
            complete.record()
            raise RuntimeError("after enqueue")

    monkeypatch.setattr(overlap, "_run_mxfp8_with_rope", launch)
    monkeypatch.setattr(sm103_projection, "bf16_out", lambda src, weight, out, plan: out.fill_(8))
    monkeypatch.setattr(types, "plan_from_handle", lambda h: h)
    monkeypatch.setattr(dsa_indexer, "quantize_q_mxfp4", lambda *a, **k: k["q_scales"].zero_())
    with pytest.raises(RuntimeError, match="after enqueue"):
        p.start()
    if types.cuda_work_quarantined():
        assert p.handle in overlap._PENDING_INDEX_WORK
        assert p.handle in overlap._PENDING_INDEX_EVENTS
    else:
        assert complete.query()
        assert p.handle not in overlap._PENDING_INDEX_WORK
    # Drain the isolated test streams before their owners go out of scope.
    torch.cuda.synchronize()
    assert p.q.eq(3).all()
