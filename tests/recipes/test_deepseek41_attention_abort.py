# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Attention must not abandon an auxiliary query when a later dispatch fails."""

import gc
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from b12x.attention import dsa_indexer
from b12x.preparation import types
from ignition.preparation import aot, capture, compilation
from ignition.preparation.inductor_tuning import InductorSelections
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components import projection_overlap as overlap, sm103_projection
from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention


class Abort(BaseException):
    pass


class Stream:
    def __init__(self, name):
        self.name = name

    def wait_stream(self, other):
        _step(self.name)

    def wait_event(self, event):
        _step('early')

    def query(self):
        _step('completion')
        return 'pending' not in _faults


class Event:
    def record(self, stream):
        _step('record')


def _step(name):
    _log.append(name)
    if name in _faults:
        raise _faults[name]


# Keep the fault inside an opaque runtime op, never in the Python trace.
@torch.library.custom_op('test_attention::stage', mutates_args=('out',))
def _stage(source: torch.Tensor, out: torch.Tensor, name: str) -> None:
    out.fill_(1)
    _step(name)


@_stage.register_fake
def _fake_stage(source, out, name):
    pass


@contextmanager
def _stream(stream):
    try:
        yield
    finally:
        _step('exit')


def _launch(*args, **kwargs):
    encoded = 'stream' in kwargs
    out, scratch, plan = args[4:7] if encoded else args[6:9]
    out.fill_(2)
    _scratch_refs.append(weakref.ref(scratch))
    _refs.extend(weakref.ref(arg) for arg in args if isinstance(arg, torch.Tensor))
    _step('query' if plan == 11 else 'index')


@pytest.fixture
def arena(monkeypatch):
    global _log, _refs, _scratch_refs, _faults
    _log, _refs, _scratch_refs, _faults = [], [], [], {}
    main, side = Stream('join'), Stream('fork')
    side.cuda_stream = 81
    monkeypatch.setattr(types, '_DRAIN_QUARANTINE', [])
    monkeypatch.setattr(overlap, '_PENDING_INDEX_WORK', {})
    monkeypatch.setattr(overlap, '_PENDING_INDEX_EVENTS', {})
    def current(*args):
        return side if 'foreign' in _faults and not args else main

    monkeypatch.setattr(torch.cuda, 'current_stream', current)
    monkeypatch.setattr(torch.cuda, 'ExternalStream', lambda *a, **kw: side)
    monkeypatch.setattr(torch.cuda, 'stream', _stream)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: 'capture' in _faults)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: pytest.fail('device synchronization'))
    monkeypatch.setattr(ScratchArena, 'auxiliary_stream', property(lambda self: side))
    monkeypatch.setattr(overlap, 'register_finalizer', lambda *a, **kw: None)
    monkeypatch.setattr(overlap, 'register_tc_gemv_rope', lambda *a, **kw: True)
    monkeypatch.setattr(overlap, 'register_dense_gemm_rope', lambda *a, **kw: True)
    monkeypatch.setattr(overlap.blockscaled, 'weight_parts', lambda w: (*w, None, False))
    monkeypatch.setattr(overlap, '_run_mxfp8_with_rope', _launch)
    monkeypatch.setattr(overlap, '_run_encoded_with_rope', _launch)
    monkeypatch.setattr(sm103_projection, 'bf16_out', lambda src, w, out, plan: out.fill_(3))
    monkeypatch.setattr(types, 'plan_from_handle', lambda h: h)
    monkeypatch.setattr(dsa_indexer, 'quantize_q_mxfp4', lambda *a, **kw: _step('pack'))
    return ScratchArena(torch.device('cpu'), overlap=True)


class Projection:
    bias = activation_scale = quantizer_plan = None

    def __init__(self, handle, width, encoded=False):
        self.output = torch.empty(2, width)
        self.parts = (torch.ones(8), torch.ones(4))
        self.weight = self.parts[0] if handle == 33 else self.parts
        self.plan = SimpleNamespace(handle=handle, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64))
        self.encoded = self.parts if encoded else None

    def functional(self, *, session):
        return self


class Selector(Projection):
    layouts = {'q_mxfp4': ((2, 8), (8, 1), torch.uint8), 'q_scales': ((2, 4), (4, 1), torch.uint8)}

    def __call__(self, query, weights, pages, lengths, active, *, quantized, **kwargs):
        selected = torch.empty_like(pages)
        _stage(quantized[0], selected, 'selector')
        return selected


def _write(values, slots, *, history_rows, cache):
    _stage(values, cache, 'writer')


def _encoded(x, **kwargs):
    return x[:, :1280], x[:, 1280:], (x.clone(), x.clone(), x.clone())


class Forward:
    """Bind the production attention caller and real fork operators to CPU tensors."""

    def __init__(self, arena, encoded=False, indexed=False):
        self.source = torch.ones(2, 1792)
        a = self.layer = object.__new__(PreparedAttention)
        a.owns_window_metadata = a.dfly_indexed = a.fused_qkv_norm_rope = False
        a.mode = 'verify' if indexed else 'draft'
        a.ratio = 2 if indexed else 0
        a.layer, a.candidate_source = 1, 20
        a.window_page_size = 130
        a.use_compressed_rope = indexed
        a.projections = {'qkv_a': lambda x: x.clone()}
        a.norm_quant = _encoded if encoded else None
        a.norm_quant_fused_kv_rope = encoded
        a.query_norm = a.window_norm = lambda x: x.clone()
        a.angles = SimpleNamespace(apply=lambda *a: None)
        a.global_kv = None
        a.selectors = (Selector(44, 8),) if indexed else ()
        aux = a.concurrent_query = overlap.ConcurrentAttentionAux(
            Projection(11, 512, encoded), parallel_plans=(Projection(10, 1).plan,), session=None,
            workspace=arena, index_query=Projection(22, 4096) if indexed else None,
            index_weight=Projection(33, 32) if indexed else None, selectors=a.selectors)
        if indexed:
            aux.index_ready_event = Event()
        aux.functional(session=None)
        aux._finalize_functional()
        a.window_writer = _write
        a.token_offsets = torch.arange(2)
        a.query_shape = (2, 1, 512)
        a.attention = lambda q, *a, **kw: q
        a.output_projection = lambda q, **kw: q
        rows = torch.arange(2)
        self.metadata = SimpleNamespace(starts=rows, state_rows=rows, token_page_table=rows.view(2, 1))
        geometry = SimpleNamespace(lengths=rows, active_width=rows, index_lengths=rows)
        self.indices = SimpleNamespace(window_slots=rows, window_indices=rows, window_lengths=rows,
                                       angles={(indexed, 0): torch.ones(2, 64)}, compressed=lambda r: geometry)

    def __call__(self):
        return self.layer(self.source, self.metadata, (None, None, None), indices=self.indices)[0]


def _fail(run, fault, secondary='pending', exception=Abort):
    primary = exception(fault)
    _faults[fault] = primary
    if secondary:
        _faults[secondary] = ValueError(secondary)
    try:
        run()
    except exception as error:
        assert error is primary
        if secondary:
            assert types.cuda_work_quarantined(), _log
            assert 'quarantin' in str(getattr(error, '__notes__', ()))
        error.__traceback__ = error.__context__ = error.__cause__ = None
    else:
        pytest.fail('runtime fault did not fire')
    _faults.clear()


def _check_poison(arena):
    assert types.cuda_work_quarantined()
    gc.collect()
    assert _refs and all(ref() is not None for ref in _refs)
    before = list(_log)
    with pytest.raises(RuntimeError, match='quarantined'):
        Forward(arena, indexed=True)()
    assert _log == before


@pytest.mark.parametrize('encoded,indexed', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('secondary', ['pending', 'capture', 'completion', 'foreign', 'join', None])
def test_caller_aborts_after_submission(arena, encoded, indexed, secondary):
    fn = Forward(arena, encoded, indexed)
    aux = fn.layer.concurrent_query
    _refs.append(weakref.ref(aux))
    if indexed:
        _refs.append(weakref.ref(aux.index_ready_event))
    _fail(fn, 'selector' if indexed else 'writer', secondary)
    assert _log.count('join') == 1
    assert _log.count('completion') == int(secondary not in ('join', 'capture', 'foreign'))
    if indexed:
        assert _log.index('record') < _log.index('query') < _log.index('early') < _log.index('selector')
    del fn, aux
    if secondary:
        _check_poison(arena)
    else:
        gc.collect()
        assert all(ref() is None for ref in _refs)
        assert not types.cuda_work_quarantined()
        Forward(arena, encoded, indexed)()


@pytest.mark.parametrize('encoded', [False, True])
@pytest.mark.parametrize('where', ['fork', 'query', 'exit', 'join', 'barrier'])
def test_nonindexed_partial_failure(arena, monkeypatch, encoded, where):
    if where == 'barrier':
        monkeypatch.setattr(overlap, 'order_barrier', lambda *a: _step('barrier'))
    fn = Forward(arena, encoded)
    _refs.append(weakref.ref(fn.layer.concurrent_query))
    _fail(fn, where, 'exit' if where == 'query' else 'pending')
    del fn
    _check_poison(arena)


@pytest.mark.parametrize('encoded,indexed', [(False, False), (True, False), (False, True), (True, True)])
def test_success_keeps_the_original_wait_sequence_only(arena, encoded, indexed):
    fn = Forward(arena, encoded, indexed)
    _refs.append(weakref.ref(fn.layer.concurrent_query))
    for _ in range(2):
        assert fn().eq(2).all()
    expected = ['fork', 'index', 'pack', 'record'] if indexed else ['fork']
    expected += ['query', 'exit', 'writer']
    if indexed:
        expected += ['early', 'selector']
    assert _log == (expected + ['join']) * 2
    assert not overlap._PENDING_INDEX_WORK and not overlap._PENDING_INDEX_EVENTS
    del fn
    gc.collect()
    assert all(ref() is None for ref in _refs)


@pytest.mark.parametrize('encoded,indexed', [(False, False), (True, False), (True, True)])
def test_compiled_storage_backend_aborts_later_dispatch(arena, encoded, indexed):
    fn = Forward(arena, encoded, indexed)
    artifact = aot.aot_forward(fn, options={'compile_threads': 1, 'max_autotune': False})
    bound = aot.BoundForward(artifact, fn, False)
    assert isinstance(bound.backend, aot.StorageBackend)
    assert not _log
    assert bound().eq(2).all()
    assert _log.count('join') == 1 and 'completion' not in _log
    assert not overlap._PENDING_INDEX_WORK and not overlap._PENDING_INDEX_EVENTS
    gc.collect()
    assert _scratch_refs and all(ref() is None for ref in _scratch_refs)
    _log.clear()
    _refs.clear()
    _refs.append(weakref.ref(fn.layer.concurrent_query))
    if indexed:
        selections = InductorSelections('cpu')
        # CPU artifacts have no CUDA tuning inventory.
        selections.forwards[id(bound)] = bound.backend, None, {}
        _fail(lambda: selections.warm(bound, nullcontext), 'selector', exception=ValueError)
        del selections
    else:
        _fail(bound, 'writer')
    assert _log[-2:] == ['join', 'completion']
    del fn, bound, artifact
    _check_poison(arena)


@pytest.mark.parametrize('warm', [True, False])
def test_compile_forward_warmup_and_invocation(arena, monkeypatch, tmp_path, warm):
    # Only the device identity in the cache key is synthetic. Trace, lower,
    # compile and execute the caller with real CPU storage and opaque dispatch.
    monkeypatch.setattr(compilation, 'DEFAULT_CACHE_ROOT', tmp_path)
    monkeypatch.setitem(compilation._OPTIONS, 'compile_threads', 1)
    monkeypatch.setitem(compilation._OPTIONS, 'max_autotune', False)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (0, 0))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'CPU')
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    fn = Forward(arena, encoded=True, indexed=True)
    if warm:
        run = lambda: compilation.compile_forward(fn)
    else:
        run = compilation.compile_forward(fn)
        assert isinstance(run, compilation.CompiledForward)
        assert _log[-1] == 'join' and 'completion' not in _log
        _log.clear()
        _refs.clear()
    _fail(run, 'selector')
    assert _log[-2:] == ['join', 'completion']
    del run, fn
    _check_poison(arena)


@pytest.mark.parametrize('compiled', [False, True])
def test_capture_forwards_preserves_primary_through_broken_graph_exit(arena, monkeypatch, compiled):
    fn = Forward(arena, indexed=True)
    if compiled:
        artifact = aot.aot_forward(fn, options={'compile_threads': 1, 'max_autotune': False})
        bound = aot.BoundForward(artifact, fn, False)
        bound.backend._cuda_allocation_sizes = ()
        cache = SimpleNamespace(prepare_many=lambda *a, **kw: {'verify': bound})
        monkeypatch.setattr(capture, 'ForwardCache', lambda **kw: cache)

    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    session = SimpleNamespace(capture=nullcontext, namespace=SimpleNamespace(to_dict=dict))
    primary = ValueError('selector')

    @contextmanager
    def graph_scope(*args, **kwargs):
        _refs.clear()
        _log.clear()
        _faults.update(capture=True, selector=primary)
        try:
            yield
        finally:
            raise RuntimeError('invalid capture')

    monkeypatch.setattr(capture, '_warmup_stream', lambda device: stream)
    monkeypatch.setattr(capture, '_seed_warmup_workspaces', lambda *a: None)
    monkeypatch.setattr(capture, 'capture_graph', lambda **kw: object())
    monkeypatch.setattr(torch.cuda, 'graph', graph_scope)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda *a: pytest.fail('CUDA diagnostics during quarantine'))
    with pytest.raises(ValueError, match='selector') as raised:
        capture.capture_forwards({'verify': fn}, {'verify': SimpleNamespace(kind='decode')},
                                 session=session, device='cpu', stream=stream, pool=None,
                                 compile_decoder=compiled)
    assert raised.value is primary
    assert 'invalid capture' in str(primary.__notes__)
    assert _log[-3:] == ['early', 'selector', 'join']
    assert 'completion' not in _log
    primary.__traceback__ = primary.__context__ = primary.__cause__ = None
    _faults.clear()
    del raised, fn
    if compiled:
        del artifact, bound, cache
    _check_poison(arena)
