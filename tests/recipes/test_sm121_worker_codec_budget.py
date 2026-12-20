# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe persistent-worker geometry respects the active export KV-codec SM budget."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from hyperflare_recipes.components import megamoe
from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms


def _install_green_context_geometry(monkeypatch, *, total_sms: int = 148) -> SimpleNamespace:
    from hyperflare_recipes.components import sm103_expert_mover

    def get_dev_resource(device: int, resource, kind: int) -> int:
        del device, kind
        resource._obj.sm_count = total_sms
        resource._obj.min_sm_partition_size = 8
        resource._obj.sm_coscheduled_alignment = 8
        return 0

    def split_by_count(worker, count, source, compute, flags: int, requested_worker_sms: int) -> int:
        del count, flags
        worker._obj.sm_count = requested_worker_sms.value
        compute._obj.sm_count = source._obj.sm_count - requested_worker_sms.value
        return 0

    library = SimpleNamespace(
        cuDeviceGetDevResource=get_dev_resource,
        cuDevSmResourceSplitByCount=split_by_count,
    )
    monkeypatch.setattr(sm103_expert_mover.C, "CDLL", lambda *args, **kwargs: library)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    return library


def _install_active_sm_limit_api(monkeypatch):
    """Load the SM121-FI-02 active-cap API, supplying equivalent behavior on baseline b12x."""

    from b12x._lib.utils import device as b12x_device

    if not hasattr(b12x_device, "limit_active_sm_count"):
        stacks: dict[int, list[int]] = {}

        @contextmanager
        def limit_active_sm_count(max_sms: int, *, device=None):
            key = int(device)
            stacks.setdefault(key, []).append(int(max_sms))
            try:
                yield min(stacks[key])
            finally:
                stacks[key].pop()

        def active_sm_count_limit(device=None):
            stack = stacks.get(int(device)) if device is not None else None
            return min(stack) if stack else None

        monkeypatch.setattr(
            b12x_device, "limit_active_sm_count", limit_active_sm_count, raising=False
        )
        monkeypatch.setattr(
            b12x_device, "active_sm_count_limit", active_sm_count_limit, raising=False
        )
    return b12x_device


@contextmanager
def _bound_worker_storage(monkeypatch, tmp_path: Path, *, worker_sm_count: int = 8, total_sms: int = 148):
    from ignition.preparation import kv_codec
    from ignition.preparation.core_snapshot import export_options
    from ignition.preparation.core_storage import CoreStorage

    def query_budget(device=None, *, worker_sm_count: int = 0):
        del device
        return kv_codec.compute_codec_sm_partition_budget(
            total_sms,
            min_sm_partition_size=8,
            sm_coscheduled_alignment=8,
            worker_sm_count=worker_sm_count,
        )

    monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", query_budget)
    storage = object.__new__(CoreStorage)
    storage.device = 0
    storage._scope = nullcontext()
    storage.numeric_storage = nullcontext()
    storage._device_constant_allocator_cm = lambda: None
    storage._enter_stacks = []
    storage._persistent_arena = None
    storage._persistent_model_owned = False
    storage.library = SimpleNamespace(flare_core_error=lambda: None)
    storage._persistent_closed = True
    with export_options(tmp_path, reserve_kv_codec_sms=True):
        with storage:
            storage.bind_worker_sm_count(worker_sm_count)
            yield storage


def test_recipe_green_context_helper_clamps_to_combined_worker_and_codec_budget(monkeypatch, tmp_path):
    from ignition.preparation import kv_codec

    _install_green_context_geometry(monkeypatch)
    b12x_device = _install_active_sm_limit_api(monkeypatch)

    # Worker-only geometry remains unchanged when no export codec budget is active.
    assert kv_codec.active_sm_cap(0) is None
    assert b12x_device.active_sm_count_limit(0) is None
    assert query_green_context_compute_sms(0, 8) == (8, 140)

    with _bound_worker_storage(monkeypatch, tmp_path, worker_sm_count=8):
        budget = kv_codec.active_codec_sm_budget(0)
        assert budget is not None
        assert (budget.worker_sms, budget.codec_sms, budget.target_compute_sms) == (8, 8, 132)
        assert b12x_device.active_sm_count_limit(0) == 132
        assert kv_codec.effective_device_sm_count(0, 140) == 132
        assert query_green_context_compute_sms(0, 8) == (8, 132)

    assert b12x_device.active_sm_count_limit(0) is None
    assert query_green_context_compute_sms(0, 8) == (8, 140)


def test_explicit_megamoe_and_deepseek_sm_consumers_receive_clamped_count(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.deepseek41.reference_model import _restore_reference_process_globals

    _install_green_context_geometry(monkeypatch)
    _install_active_sm_limit_api(monkeypatch)
    with _bound_worker_storage(monkeypatch, tmp_path, worker_sm_count=8):
        _, compute_sm_count = query_green_context_compute_sms(0, 8)
        assert compute_sm_count == 132

        mega_calls: list[int] = []

        class _MegaLibrary:
            def get_num_sms(self) -> int:
                return 148

            def set_num_sms(self, value: int) -> None:
                mega_calls.append(("set", value))

            def fp8_fp4_mega_moe_tiered(self, *args, **kwargs) -> None:
                del args
                mega_calls.append(kwargs["num_sms"])

        class _FakeBuffer:
            def data_ptr(self) -> int:
                return 0x1000

        workspace = SimpleNamespace(
            library=_MegaLibrary(), device_sms=148, buffer=_FakeBuffer()
        )
        query = megamoe.MegaMoeQuery(
            rows=16,
            experts=8,
            capacity=64,
            top_k=2,
            hidden=128,
            intermediate=128,
            shared_experts=0,
            x_sf_stride=(1, 64),
            shared_sf_stride=(0, 0),
            shared_block_m=1,
            clamp=7.0,
            compute_sm_count=compute_sm_count,
        )
        state = object.__new__(megamoe._State)
        state.query = query
        state.workspace = workspace
        state.mover_binding = None
        state.run_encoded(
            matrices=[object()] * 4,
            output=object(),
            buffer=_FakeBuffer(),
        )
        assert mega_calls == [132]

        deep_gemm_calls: list[tuple[str, object]] = []
        fake_deep_gemm = SimpleNamespace(
            set_pdl=lambda value: deep_gemm_calls.append(("pdl", value)),
            set_num_sms=lambda value: deep_gemm_calls.append(("num_sms", value)),
        )
        monkeypatch.setitem(sys.modules, "deep_gemm", fake_deep_gemm)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        # Block optional DeepInfer patching so this regression checks DeepGEMM forwarding only.
        monkeypatch.setitem(sys.modules, "deepinfer", None)
        _restore_reference_process_globals(compute_sm_count)
        assert deep_gemm_calls == [("pdl", True), ("num_sms", 132)]


def test_inkling_parallax_decoder_receives_clamped_compute_sms(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.inkling2_parallax import decoder as pdec

    _install_green_context_geometry(monkeypatch)
    _install_active_sm_limit_api(monkeypatch)
    with _bound_worker_storage(monkeypatch, tmp_path, worker_sm_count=8):
        _, compute_sms = query_green_context_compute_sms(0, 8)
        assert compute_sms == 132

        hidden, experts, vocab, tokens = 64, 4, 64, 4

        class _FakeMix:
            def __call__(self, inputs):
                return (inputs[0],)

        class _FakeLayer(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                del args, kwargs
                self.attention = SimpleNamespace(local=False)

            def forward(self, state, metadata, **kwargs):
                del metadata, kwargs
                return state, None

            def commit(self, *args, **kwargs):
                del args, kwargs

        class _NoopSoftcapKernel:
            def __getitem__(self, grid):
                del grid

                def call(*args, **kwargs):
                    del kwargs
                    if len(args) >= 3 and isinstance(args[2], torch.Tensor):
                        args[2].zero_()

                return call

        deep_gemm_calls: list[tuple[str, object]] = []

        class _FakeDeepGemm:
            def get_num_sms(self) -> int:
                return 148

            def set_num_sms(self, value: int) -> None:
                deep_gemm_calls.append(("num_sms", value))

            def get_pdl(self) -> bool:
                return False

            def set_pdl(self, value: bool) -> None:
                deep_gemm_calls.append(("pdl", value))

            def use_deterministic_algorithms(self, value: bool) -> None:
                deep_gemm_calls.append(("deterministic", value))

            def bf16_gemm_nt(self, source, weight, output) -> None:
                del source, weight
                output.zero_()

        monkeypatch.setattr(pdec, "PreparedResidualMix", lambda *a, **kw: _FakeMix())
        monkeypatch.setattr(pdec, "PreparedParallaxLayer", _FakeLayer)
        monkeypatch.setattr(pdec, "PreparedSm103Nvfp4CsfMoE", lambda *a, **kw: SimpleNamespace())
        monkeypatch.setattr(pdec, "fi_rmsnorm", lambda x, w, eps=1e-6: x)
        monkeypatch.setattr(pdec, "_softcap_slice_logits_kernel", _NoopSoftcapKernel())
        monkeypatch.setattr(pdec, "_softcap_mask_logits_inplace_kernel", _NoopSoftcapKernel())
        monkeypatch.setattr(pdec, "_DEEP_GEMM", _FakeDeepGemm())
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

        text = SimpleNamespace(
            layers=1,
            hidden=hidden,
            intermediate=32,
            experts=experts,
            experts_per_token=2,
            local_layers=set(),
            heads=2,
            kv_heads=1,
            head_dim=8,
            eps=1e-6,
            route_scale=1.0,
            residual_block=6,
            window=128,
            valid_vocabulary=vocab,
            softcap=30.0,
        )
        weights = SimpleNamespace(
            config=SimpleNamespace(text=text, draft=None),
            parallax=SimpleNamespace(hbm_slots=4),
            embedding=torch.randn((vocab, hidden), dtype=torch.bfloat16),
            embedding_norm=torch.ones((hidden,), dtype=torch.bfloat16),
            final_norm=torch.ones((hidden,), dtype=torch.bfloat16),
            output_query=None,
            head=torch.randn((vocab, hidden), dtype=torch.bfloat16),
            residual=torch.ones((1, 2), dtype=torch.float32),
            layers=(
                SimpleNamespace(
                    attention=None,
                    experts=None,
                    router=torch.zeros((experts, hidden), dtype=torch.bfloat16),
                    correction=torch.zeros((experts,)),
                    attention_convolution=None,
                    mlp_convolution=None,
                    input_norms=None,
                    mlp_norm=None,
                    attention_query=None,
                    mlp_query=None,
                ),
            ),
            draft=None,
        )
        pool = SimpleNamespace(
            history=lambda layer, kind: torch.zeros((2, 3, hidden), dtype=torch.bfloat16),
            ring_row_pages=4,
        )
        scratch = SimpleNamespace(
            hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            residual=torch.zeros((tokens, hidden), dtype=torch.float32),
            mlp_residual_sources=(torch.zeros((tokens, hidden), dtype=torch.bfloat16),),
            mlp_residual_out=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            local_logits=torch.zeros((tokens, vocab), dtype=torch.float32),
        )
        shared_scratch = {
            "mm_workspace": torch.zeros((64,), dtype=torch.uint8),
            "cold_mm_workspace": torch.zeros((64,), dtype=torch.uint8),
            "res_source_ex": torch.zeros((16, hidden), dtype=torch.bfloat16),
        }
        metadata = SimpleNamespace(
            positions=torch.arange(tokens, dtype=torch.int32),
            token_ids=torch.zeros((tokens,), dtype=torch.int64),
            lengths=torch.ones((1,), dtype=torch.int32),
            starts=torch.zeros((1,), dtype=torch.int64),
            sample_indices=torch.tensor([0, 1, 1, 2, 3, 3, 3, 0], dtype=torch.int64),
        )
        decoder = pdec.PreparedParallaxDecoder(
            weights,
            None,
            scratch,
            metadata,
            pool,
            mode="verify",
            session=None,
            workspace=None,
            name="worker_codec_budget",
            scale_scratch=None,
            kernel_cache=Path("."),
            queue_header=torch.zeros((16,), dtype=torch.int32),
            shared_scratch=shared_scratch,
            compute_sms=compute_sms,
        )
        decoder(metadata)
        assert deep_gemm_calls[0] == ("num_sms", 132)
        assert [value for name, value in deep_gemm_calls if name == "num_sms"] == [132, 148]
