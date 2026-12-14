# SPDX-License-Identifier: Apache-2.0
"""Exercise DeepSeek's rank ownership boundary with CPU tensors and a tiny vision catalog."""

import gc
import weakref
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import types as lifecycle

from hyperflare_recipes.components import model, tiered_moe_offload
from hyperflare_recipes.recipes.deepseek41 import bootstrap as boot


class Owner(SimpleNamespace):
    def buffers(self):
        return {}


@dataclass
class Tables:
    readiness_runtime: object = None
    prefetch_mailboxes: tuple = ()

    def buffers(self):
        return {}


@pytest.fixture
def rank(monkeypatch, tmp_path):
    monkeypatch.setattr(lifecycle, '_DRAIN_QUARANTINE', [])
    events, refs = [], []
    case = SimpleNamespace(events=events, refs=refs, failure=None, primary=ValueError('producer'),
                           poison=True, cleanup_error=None)

    def mark(event):
        events.append(event)
        if event == case.cleanup_error:
            raise RuntimeError(f'cleanup: {event}')
        if event == case.failure:
            if case.poison and event in ('tune', 'capture'):
                lifecycle.quarantine_cuda_work(object())
            raise case.primary

    def track(owner):
        refs.append(weakref.ref(owner))
        return owner

    def tier(*args, **kwargs):
        return track(Owner(packer=None, shares_resident_slabs=False, identity_fields=dict,
                           bind_weights=lambda *a, **kw: None, register_buffers=lambda buffers: None,
                           export_kwargs=lambda **kw: mark('tier export'), close=lambda: mark('tier close')))

    def features():
        class Features(nullcontext):
            def release_backing(self):
                mark('release')

            def materialize(self):
                mark('materialize')

        return track(Features())

    class Session:
        def __init__(self, **kwargs):
            track(self)

        def __enter__(self):
            return self

        def register_benchmark_resource(self, *args, **kwargs):
            pass

        def register_scratch(self, arena):
            pass

        def tune(self, **kwargs):
            mark('tune')

        def freeze(self):
            mark('freeze')

    def capture(functions, *args, **kwargs):
        assert functions and all(name.startswith('vision') for name in functions)
        kwargs['materialize']()
        mark('capture')
        return {}, {}

    def buffers(*args, **kwargs):
        return Owner(grammar_mask=None, __dataclass_fields__={}, rows=lambda *args: None)

    config = boot.PreparationConfig(parameters=replace(boot.PreparationConfig().parameters,
                                                        speculation=None, vocabulary_parallel_sampling=False))
    assert config.image_concurrency
    (tmp_path / 'config.json').write_text('{}')
    manifest = SimpleNamespace(metadata_path=tmp_path, snapshot=tmp_path, shards=[])
    weights = SimpleNamespace(config=SimpleNamespace(decoder_start=None), vision={'image_start': torch.ones(1)})
    pool = Owner(backing=None, memory_capacity=None, clear_for_preparation=lambda: mark('clear'))
    storage = Owner(transient=nullcontext, host_allocate=None, peer_storage=None,
                    scratch_pool=features, graph_pool=Owner(id=(0, 1)))
    zeros = torch.zeros
    monkeypatch.setattr(torch, 'zeros', lambda shape, *, device, dtype: zeros(shape, dtype=dtype))
    monkeypatch.setattr(torch.cuda, 'set_device', lambda dev: None)
    monkeypatch.setattr(torch.cuda, 'Stream', lambda **kw: object())
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda dev: 0)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: mark('empty'))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda dev: mark('sync'))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda dev: mark('done'))
    monkeypatch.setattr(model, 'validate_max_position_embeddings', lambda *a, **kw: None)
    monkeypatch.setattr(tiered_moe_offload.TieredMoeAttachment, 'configure', tier)
    monkeypatch.setattr(boot, 'inspect_indexed_checkpoint', lambda path: manifest)
    monkeypatch.setattr(boot.ModelWeights, 'load', lambda *a, **kw: weights)
    monkeypatch.setattr(boot.Tables, 'prepare', lambda *a, **kw: Tables())
    monkeypatch.setattr(boot, 'continuation_layout', lambda *a, **kw: Owner(snapshot_capacity=lambda n: 1, row_bytes=1))
    monkeypatch.setattr(boot, 'page_bytes', lambda config: 1)
    monkeypatch.setattr(boot, 'virtual_device_memory', lambda *a, **kw: 1 << 30)
    monkeypatch.setattr(boot.ContinuationPool, 'allocate', lambda *a, **kw: pool)
    for cls in (boot.DeviceRequestState, boot.BatchInputs, boot.AdmissionBuffers, boot.StateCommands,
                boot.CompletionOutputs, boot.VisionInputs, boot.PrefillVisionInputs, boot.Scratch, boot.VisionScratch):
        monkeypatch.setattr(cls, 'allocate', buffers)
    for name in ('_embedding_gather_runtime', '_context_gather_runtime', '_kv_gather_runtime'):
        monkeypatch.setattr(boot, name, lambda *a, **kw: None)
    for name in ('VisionState', 'PreparedVision', 'PreparedVisionGeneration'):
        monkeypatch.setattr(boot, name, buffers)
    monkeypatch.setattr(boot, '_collective_runtimes', lambda *a, **kw: (None,) * 5)
    monkeypatch.setattr(boot, 'ScratchArena', lambda *a, **kw: Owner(release_preparation=lambda: mark('arena')))
    monkeypatch.setattr(boot, 'RecordedPreparationSession', Session)
    monkeypatch.setattr(boot.PromptScoring, 'allocate', lambda *a, **kw: None)
    monkeypatch.setattr(boot, 'serving_modes', lambda *a: ())
    monkeypatch.setattr(boot, 'release_unused', lambda: mark('collect'))
    monkeypatch.setattr(boot, 'capture_forwards', capture)
    case.prepare = lambda: boot.prepare_rank(tmp_path, config, rank=0, group=None, core_storage=storage)
    return case


@pytest.mark.parametrize('failure', ['tune', 'capture', 'materialize', 'tier export', 'sync'])
def test_rank_retains_tier_features_and_session_until_exit(rank, failure):
    rank.failure = failure
    with pytest.raises(ValueError) as caught:
        rank.prepare()
    assert caught.value is rank.primary
    assert rank.events[-1] == failure
    assert lifecycle.cuda_work_quarantined()
    del caught, rank.primary
    gc.collect()
    assert len(rank.refs) == 3 and all(ref() is not None for ref in rank.refs)


@pytest.mark.parametrize('cleanup_error', ['tier close', 'materialize', None])
def test_drained_rank_cleanup_preserves_primary(rank, cleanup_error):
    rank.failure, rank.poison, rank.cleanup_error = 'tune', False, cleanup_error
    with pytest.raises(ValueError) as caught:
        rank.prepare()
    assert caught.value is rank.primary
    assert rank.events[-3:] == ['tune', 'tier close', 'materialize']
    if cleanup_error:
        assert f'cleanup: {cleanup_error}' in str(rank.primary.__notes__)
    assert lifecycle.cuda_work_quarantined() == (cleanup_error == 'materialize')


def test_rank_healthy_order_through_device_drain(rank):
    rank.failure = 'done'  # Stop before frontend construction.
    with pytest.raises(ValueError) as caught:
        rank.prepare()
    assert caught.value is rank.primary
    assert not lifecycle.cuda_work_quarantined()
    assert rank.events == ['collect', 'collect', 'empty', 'release', 'tune', 'arena', 'collect',
                           'materialize', 'clear', 'capture', 'tier export', 'materialize',
                           'freeze', 'clear', 'sync', 'empty', 'collect', 'done']
