# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek shared-expert lifetime across eager and lowered decoder failures."""

import gc
import weakref
from collections import namedtuple
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import types
from ignition.preparation import aot, compilation
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components import expert_overlap as overlap, sm103_projection
from hyperflare_recipes.components.stream_fork import forward_execution
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer


class Abort(BaseException):
    pass


def _step(name):
    _log.append(name)
    if name in _faults:
        raise _faults[name]


class Stream:
    def __init__(self, name):
        self.name = name

    def wait_stream(self, other):
        assert other is not self
        _step(self.name)

    def query(self):
        _step('query')
        return 'pending' not in _faults


@contextmanager
def _stream(stream):
    try:
        yield
    finally:
        _step('exit')


# A fault in the trace would never exercise the compiled fork.
@torch.library.custom_op('test_shared_expert::stage', mutates_args=('out',))
def _stage(source: torch.Tensor, out: torch.Tensor, name: str) -> None:
    out.copy_(source)
    _step(name)


@_stage.register_fake
def _fake_stage(source, out, name):
    pass


def _router_projection(x):
    return x.clone()


def _router(logits, **kwargs):
    out = torch.empty_like(logits)
    _stage(logits, out, 'router')
    return Route(out, out, out)


def _experts(x, ids, weights, *, router_logits, **kwargs):
    out = torch.empty_like(x)
    _stage(ids, out, 'routed')
    return out


def _launch(gate, values, rows, mma, weight, scales, out, plan, *, stream, **kwargs):
    out.fill_(2)
    _step('shared')


@pytest.fixture
def arena(monkeypatch):
    global _log, _faults, _refs
    _log, _faults, _refs = [], {}, []
    main, side = Stream('join'), Stream('fork')
    side.cuda_stream = 81
    monkeypatch.setattr(types, '_DRAIN_QUARANTINE', [])
    monkeypatch.setattr(overlap, '_PENDING_SHARED_WORK', {}, raising=False)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a: side if not a and 'foreign' in _faults else main)
    monkeypatch.setattr(torch.cuda, 'ExternalStream', lambda *a, **kw: side)
    monkeypatch.setattr(torch.cuda, 'stream', _stream)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: 'capture' in _faults)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: pytest.fail('device synchronization'))
    monkeypatch.setattr(ScratchArena, 'auxiliary_stream', property(lambda self: side))
    monkeypatch.setattr(overlap, 'register_finalizer', lambda *a, **kw: None)
    monkeypatch.setattr(types, 'plan_from_handle', lambda h: SimpleNamespace(component_id='cpu'))
    monkeypatch.setattr(sm103_projection, 'bf16_out', lambda src, w, out, plan: out.fill_(3))
    monkeypatch.setattr(overlap, 'is_fused_swiglu_down_plan', lambda plan: True)
    monkeypatch.setattr(overlap, 'run_fused_swiglu_down', _launch)
    run = overlap._run_shared_expert

    def observe(*args, **kwargs):
        source, weights, scales, _, _, _, outputs, workspace = args[:8]
        encoded = args[-3]
        _refs.extend(weakref.ref(t) for t in (source, *weights, *scales, *outputs, workspace, *encoded) if t is not None)
        return run(*args, **kwargs)

    monkeypatch.setattr(overlap, '_run_shared_expert', observe)
    return ScratchArena('cpu')


class Projection:
    bias = None

    def __init__(self, rows, handle):
        self.weight = torch.ones(8, 8)
        self.output = torch.empty(rows, 8)
        self.plan = SimpleNamespace(handle=handle, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64))
        if handle == 12:
            self.is_fused_swiglu_down = True
            self.parts = (self.weight, torch.ones(8))
            self.encoded_bases = ()
            self.encoded_layout = (((rows, 8), torch.float8_e4m3fn), ((1, rows, 1), torch.uint8), ((128,), torch.uint8))

    def functional(self, *, session):
        self.output = None


PendingMix = namedtuple('PendingMix', 'pre_out')
Route = namedtuple('Route', 'ids weights selected_logits')


class Mix:
    def __call__(self, x, *args, **kwargs):
        return x, x, x, x.clone()

    def post_y_norm(self, x, *args, **kwargs):
        return x, x.clone(), None, None

    def start_sinkhorn(self, residual, *deps, anchors=()):
        assert not anchors
        return PendingMix(residual)

    def finish_sinkhorn(self, pending, output):
        return output, output, pending.pre_out


class Forward:
    def __init__(self, arena, rows, split):
        self.x = torch.ones(rows, 8)
        self.metadata = SimpleNamespace(live_counts=torch.tensor([rows - 1, 1], dtype=torch.int32))
        layer = self.layer = object.__new__(PreparedLayer)
        layer.engram = layer.post = None
        layer.has_image_mask = False
        layer.has_valid_tokens = True
        layer.split_mhc = split
        layer.attention_hc = layer.ffn_hc = Mix()
        layer.attention = lambda x, m, selected, **kw: (x, None, selected)
        layer.attention_reduce = layer.mlp_reduce = lambda x, **kw: x
        layer.router_projection = _router_projection
        layer.router = _router
        layer.experts = _experts
        mlp = SimpleNamespace(up_projection=Projection(rows, 11), down_projection=Projection(rows, 12),
                              intermediate=torch.empty_like(self.x), activation_plan=None, functional=lambda **kw: None)
        layer.concurrent_shared = overlap.ConcurrentSharedExpert(
            mlp, parallel_plans=(mlp.up_projection.plan,), workspace=arena, session=None,
            defer_launch=rows <= 4 or rows > 64).functional(session=None)
        layer.concurrent_shared._finalize_functional()

    def __call__(self):
        return self.layer((self.x,), self.x, self.metadata, None, (None, None, None))[0][0]


def _fail(run, where, secondary):
    primary = _faults[where] = Abort(where)
    if secondary:
        _faults[secondary] = ValueError(secondary)
    try:
        run()
    except Abort as error:
        assert error is primary
        if secondary or where == 'join':
            assert types.cuda_work_quarantined(), _log
            assert 'quarantin' in str(error.__notes__)
        error.__traceback__ = error.__cause__ = error.__context__ = None
    else:
        pytest.fail('missing runtime fault')
    _faults.clear()


def _check_pinned(owner):
    gc.collect()
    assert owner() is not None and all(ref() is not None for ref in _refs)
    assert types.cuda_work_quarantined()
    before = list(_log)
    with pytest.raises(RuntimeError, match='quarantin'):
        owner().start(torch.ones(8, 8))
    assert _log == before


@pytest.mark.parametrize('rows,split', [(8, True), (4, False)])
@pytest.mark.parametrize('where,secondary', [
    ('router', 'pending'), ('routed', 'capture'), ('router', 'foreign'), ('router', 'join'),
    ('fork', 'pending'), ('shared', 'pending'), ('shared', 'exit'), ('exit', 'query'), ('join', None),
])
def test_abort_retains_unconfirmed_operands(arena, rows, split, where, secondary):
    run = Forward(arena, rows, split)
    owner = weakref.ref(run.layer.concurrent_shared)
    _fail(run, where, secondary)
    if where == 'shared':
        assert _refs
    assert _log.count('join') == int(not (where == 'shared' and secondary == 'exit'))
    assert _log.count('query') == int('join' not in (where, secondary) and secondary not in ('capture', 'foreign', 'exit'))
    del run
    _check_pinned(owner)


@pytest.mark.parametrize('rows,split', [(8, False), (4, True), (96, False)])
def test_confirmed_abort_releases_scratch_and_allows_reuse(arena, rows, split):
    run = Forward(arena, rows, split)
    _fail(run, 'router' if rows == 8 else 'shared', None)
    assert _log[-2:] == ['join', 'query'] and not types.cuda_work_quarantined()
    workspace = _refs[-4]
    gc.collect()
    assert workspace() is None
    _log.clear()
    for _ in range(2):
        assert run().eq(3).all()
    ordered = ['shared', 'exit', 'router', 'routed'] if rows == 8 else ['router', 'routed', 'shared', 'exit']
    assert _log == (['fork', *ordered, 'join'] * 2)
    del run
    gc.collect()
    assert all(ref() is None for ref in _refs)


@pytest.mark.parametrize('rows', [8, 4])
def test_compiled_rebind_aborts_runtime_dispatch(arena, rows):
    template = Forward(arena, rows, True)
    template.layer.concurrent_shared.defer_launch = rows == 8
    artifact = aot.aot_forward(template, options={'compile_threads': 1, 'max_autotune': False})
    run = Forward(arena, rows, True)
    bound = aot.BoundForward(artifact, run, True)
    assert isinstance(bound.backend, aot.StorageBackend) and not _log
    assert bound().eq(3).all()
    assert _log.index('shared') < _log.index('router') if rows == 8 else _log.index('shared') > _log.index('routed')
    assert _log.count('join') == 1 and 'query' not in _log
    gc.collect()
    assert _refs[-4]() is None
    _refs.clear()
    _log.clear()
    owner = weakref.ref(run.layer.concurrent_shared)
    _fail(bound, 'router' if rows == 8 else 'shared', 'pending')
    assert _log[-2:] == ['join', 'query'] and _refs
    del bound, run, artifact
    _check_pinned(owner)


def test_independent_handles_and_reentry(arena):
    first, second = Forward(arena, 8, False), Forward(arena, 8, False)
    shared = first.layer.concurrent_shared
    with forward_execution(first):
        pending = shared.start(first.x)
        with pytest.raises(RuntimeError, match='pending'):
            shared.start(first.x)
        assert _log == ['fork', 'shared', 'exit']
        assert second().eq(3).all()
        assert shared.finish(pending, first.x).eq(2).all()
    assert _log.count('join') == 2 and 'query' not in _log


@pytest.mark.parametrize('rows', [8, 4])
def test_barrier_failure_in_fused_layer_retains_pending_views(arena, rows, monkeypatch):
    run = Forward(arena, rows, True)
    run.layer.ffn_fused_mhc = run.layer.ffn_hc.post_y_norm
    run.layer.defer_mlp_reduce = True
    owner = weakref.ref(run.layer.concurrent_shared)

    def barrier(source, dependencies):
        _refs.extend(weakref.ref(t) for t in (source, *dependencies))
        _step('barrier')

    monkeypatch.setattr(overlap, 'order_barrier', barrier)
    _fail(run, 'barrier', 'pending')
    assert _log[-3:] == ['barrier', 'join', 'query'] and _refs
    assert ('shared' in _log) == (rows == 8)
    del run
    _check_pinned(owner)


@pytest.mark.parametrize('deferred', [False, True])
def test_bound_step5_expert_keeps_launch_order_and_returns_bound_output(arena, deferred):
    from hyperflare_recipes.recipes.step5.decoder import PreparedFeedForward

    rows = 2
    x = torch.ones(rows, 8)
    mlp = SimpleNamespace(up_projection=Projection(rows, 11), down_projection=Projection(rows, 12),
                          intermediate=torch.empty_like(x), activation_plan=None)
    mlp.down_projection.encoded_bases = tuple(torch.empty(shape, dtype=dtype)
                                             for shape, dtype in mlp.down_projection.encoded_layout)
    block = PreparedFeedForward.__new__(PreparedFeedForward)
    torch.nn.Module.__init__(block)
    block.concurrent = overlap.ConcurrentSharedExpert(
        mlp, parallel_plans=(mlp.up_projection.plan,), workspace=arena, session=None, defer_launch=deferred)
    block.concurrent.workspace = torch.empty(64, dtype=torch.uint8)
    block.scratch = SimpleNamespace(normalized=torch.empty_like(x), partial=torch.empty_like(x))
    block.router_projection = lambda x: _router(x).ids
    block.router = lambda logits: None
    block.experts = lambda: x
    block.reduction = None
    assert block(x).eq(3).all()
    assert mlp.down_projection.output.eq(2).all()
    expected = ['router', 'shared', 'exit'] if deferred else ['shared', 'exit', 'router']
    assert _log == ['fork', *expected, 'join']


def test_foreign_stream_cannot_submit_deferred_work_or_retire_fork(arena):
    run = Forward(arena, 4, False)
    shared = run.layer.concurrent_shared
    pending = shared.start(run.x)
    shared.stream_handle += 1
    with pytest.raises(RuntimeError, match='original streams'):
        shared.finish(pending, run.x)
    assert _log == ['fork'] and types.cuda_work_quarantined()
