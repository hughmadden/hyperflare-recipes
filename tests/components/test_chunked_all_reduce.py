# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PreparedChunkedAllReduce range dispatch and ConcurrentChunkedAllReduce."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives


def test_prepared_chunked_all_reduce_ranges_and_dependencies():
    calls = []

    class FakePart:
        def __init__(self, idx):
            self.idx = idx
            self.output_layout = ((4, 8), (8, 1), torch.bfloat16)

        def __call__(self, source, output=None, *, dependencies=()):
            calls.append((self.idx, tuple(source.shape), len(dependencies)))
            output.copy_(source + self.idx + 1)
            return output

    chunked = object.__new__(collectives.PreparedChunkedAllReduce)
    chunked.bounds = [(0, 4), (4, 8), (8, 12)]
    chunked.parts = [FakePart(0), FakePart(1), FakePart(2)]
    chunked.output = None
    chunked.output_layout = ((12, 8), (8, 1), torch.bfloat16)

    dep = torch.zeros(1)
    inp = torch.zeros((8, 8), dtype=torch.bfloat16)
    out = chunked(inp, parts=(1, 3), dependencies=(dep,))
    assert out.shape == (8, 8)
    assert torch.equal(out[:4], torch.full((4, 8), 2, dtype=torch.bfloat16))
    assert torch.equal(out[4:], torch.full((4, 8), 3, dtype=torch.bfloat16))
    # First chunk carries caller dep; second chunk chains prior chunk output as dependency.
    assert calls == [(1, (4, 8), 1), (2, (4, 8), 2)]

    with pytest.raises(ValueError, match="out of bounds"):
        chunked(inp, parts=(2, 4))
    with pytest.raises(ValueError, match="expected 8"):
        chunked(torch.zeros((4, 8), dtype=torch.bfloat16), parts=(1, 3))


def test_concurrent_chunked_all_reduce_chains_starts_and_joins(monkeypatch):
    started = []
    joined = []

    class FakeReduce:
        def __init__(self, handle, rows):
            self.handle = handle
            self.output = None
            self.output_layout = ((rows, 8), (8, 1), torch.bfloat16)
            self.concurrent_input = None

        def functional(self, *, session):
            return self

    class FakeConcurrent:
        def __init__(self, part, *, workspace, session, parallel_plans, send_buffer=None):
            self.reduce = part
            self.stream_handle = workspace.auxiliary_stream.cuda_stream
            self.send_buffer = send_buffer
            self.validated = False

        def validate_scratch(self):
            self.validated = True

        def functional(self, *, session):
            self.reduce.functional(session=session)
            return self

    monkeypatch.setattr(collectives, "ConcurrentAllReduce", FakeConcurrent)
    monkeypatch.setattr(
        collectives,
        "_start_all_reduce",
        lambda send, out, deps, handle, stream: started.append((handle, tuple(send.shape), len(deps), stream)),
    )
    monkeypatch.setattr(
        collectives,
        "_join_all_reduce",
        lambda send, out, deps, dep, stream: joined.append((tuple(out.shape), len(deps), stream)),
    )

    workspace = SimpleNamespace(auxiliary_stream=SimpleNamespace(cuda_stream=77))
    parts = [FakeReduce(10, 4), FakeReduce(11, 4)]
    cc = collectives.ConcurrentChunkedAllReduce(
        parts, [(4, 8), (8, 12)], workspace=workspace, session=None, parallel_plans=()
    ).functional(session=None)
    cc.validate_scratch()
    assert all(p.validated for p in cc.parts)

    src = torch.randn((8, 8), dtype=torch.bfloat16)
    dep = torch.zeros(1)
    pending = cc.start(src, dependencies=(dep,))
    assert started == [(10, (4, 8), 1, 77), (11, (4, 8), 2, 77)]
    res = cc.finish(pending, torch.zeros(1))
    assert res.shape == (8, 8)
    assert joined == [((8, 8), 2, 77)]

    with pytest.raises(ValueError, match="contiguous bounds"):
        collectives.ConcurrentChunkedAllReduce(
            parts, [(0, 4), (5, 8)], workspace=workspace, session=None, parallel_plans=()
        )


def test_concurrent_all_reduce_and_chunked_support_clone_false(monkeypatch):
    from ignition.preparation.scratch import ScratchArena

    started = []

    class FakePlan:
        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=0)

    class FakeReduce:
        def __init__(self, handle, rows):
            self.handle = handle
            self.single = False
            self.runtime = None
            self.plan = FakePlan()
            self.output = None
            self.output_layout = ((rows, 8), (8, 1), torch.bfloat16)
            self.concurrent_input = None

        def functional(self, *, session):
            return self

    class FakeWorkspace(ScratchArena):
        overlap = True

        def __init__(self):
            pass

        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=77)

        def register_parallel(self, *args, **kwargs):
            pass

    monkeypatch.setattr(collectives, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        collectives,
        "_start_all_reduce",
        lambda send, out, deps, handle, stream: started.append((handle, send.data_ptr(), out.data_ptr())),
    )

    workspace = FakeWorkspace()
    single = collectives.ConcurrentAllReduce(
        FakeReduce(1, 4), workspace=workspace, session=None, parallel_plans=(object(),)
    ).functional(session=None)
    src = torch.randn((8, 8), dtype=torch.bfloat16)
    out = torch.empty_like(src)

    single.start(src[:4], out[:4])
    assert started[-1][1] != src[:4].data_ptr()
    single.start(src[:4], out[:4], clone=False)
    assert started[-1][1] == src[:4].data_ptr()

    cc = collectives.ConcurrentChunkedAllReduce(
        [FakeReduce(10, 4), FakeReduce(11, 4)],
        [(0, 4), (4, 8)],
        workspace=workspace,
        session=None,
        parallel_plans=(object(),),
    ).functional(session=None)

    started.clear()
    cc.start(src, out)
    assert started[0][1] != src[:4].data_ptr()
    assert started[1][1] != src[4:8].data_ptr()

    started.clear()
    cc.start(src, out, clone=False)
    assert started == [
        (10, src[:4].data_ptr(), out[:4].data_ptr()),
        (11, src[4:8].data_ptr(), out[4:8].data_ptr()),
    ]


def test_prepared_chunked_all_reduce_honors_max_rows_for_dma_and_oneshot(monkeypatch):
    from types import SimpleNamespace
    from b12x.comm import pcie
    import torch
    from hyperflare_recipes.components import collectives

    class FakeDma(pcie.DmaAllReduce):
        def __init__(self, max_bytes):
            self.max_bytes = max_bytes

        def should_allreduce(self, tensor):
            return tensor.nbytes <= self.max_bytes

    seen = []

    class FakePart:
        def __init__(self, source, output, *, runtime, **kwargs):
            seen.append((source.shape[0], runtime))
            self.fused_addend = False
            self.bounds = (0, source.shape[0])

    monkeypatch.setattr(collectives, "PreparedAllReduce", FakePart)

    hidden = 7168
    dma = FakeDma(1024 * hidden * 2)
    src_2304 = torch.empty((2304, hidden), dtype=torch.bfloat16)
    out_2304 = torch.empty_like(src_2304)
    chunked = collectives.PreparedChunkedAllReduce(
        src_2304, out_2304, runtime=dma, session=None, coordinator=None, name="dma2304", max_rows=576
    )
    assert chunked.bounds == [(0, 576), (576, 1152), (1152, 1728), (1728, 2304)]
    assert seen == [(576, dma)] * 4

    seen.clear()
    oneshot = SimpleNamespace(
        algorithm="oneshot",
        for_stream=lambda: SimpleNamespace(should_allreduce=lambda t: t.shape[0] <= 1024),
    )
    src_2560 = torch.empty((2560, hidden), dtype=torch.bfloat16)
    out_2560 = torch.empty_like(src_2560)
    chunked_os = collectives.PreparedChunkedAllReduce(
        src_2560, out_2560, runtime=oneshot, session=None, coordinator=None, name="os2560", max_rows=640
    )
    assert chunked_os.bounds == [(0, 640), (640, 1280), (1280, 1920), (1920, 2560)]
    assert seen == [(640, oneshot)] * 4

    with pytest.raises(ValueError, match="max_rows"):
        collectives.PreparedChunkedAllReduce(
            src_2304, out_2304, runtime=dma, session=None, coordinator=None, name="bad", max_rows=0
        )
