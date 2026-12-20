# SPDX-License-Identifier: Apache-2.0
"""Check actual per-launch recipe allocations without a CUDA driver."""

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import mhc_overlap


class _Arena(mhc_overlap.ScratchArena):
    def __init__(self):
        self.overlap = True

    @property
    def auxiliary_stream(self):
        return SimpleNamespace(cuda_stream=1234)


@pytest.mark.parametrize("rows", [1, 8, 9, 16, 17, 32, 33, 41, 42, 64, 65, 256])
@pytest.mark.parametrize("adaptive", [True, False])
def test_split_mhc_recipe_owns_sufficient_partials_for_each_execution(monkeypatch, rows, adaptive):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda *a: None)
    monkeypatch.setattr(mhc_overlap, "record_numeric_tensor", lambda *a: None)
    from hyperflare_recipes.components import side_streams

    monkeypatch.setattr(side_streams, "side_stream", lambda *a, **kw: SimpleNamespace(cuda_stream=1234))
    launches = []
    monkeypatch.setattr(mhc_overlap, "_start_mhc_fn_sinkhorn", lambda *args: launches.append(args))
    monkeypatch.setenv("B12X_MHC_SPLIT_W11B", str(int(adaptive)))
    hidden = 5120
    with FakeTensorMode(), torch.device("cuda:0"):
        weights = mhc_overlap.MHCWeights(
            fn=torch.empty((24, hidden * 4)),
            scale=torch.empty(3),
            base=torch.empty(24),
            norm=torch.empty(hidden, dtype=torch.bfloat16),
        )
        residual = torch.empty((rows, 4, hidden), dtype=torch.bfloat16)
        runner = mhc_overlap.SplitLaggedMHC(
            (residual,),
            weights,
            session=object(),
            workspace=_Arena(),
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6,
        )
        first, second = (runner.start_sinkhorn(residual, weights.base) for _ in range(2))
    expected_splits = hidden // 64 if adaptive else hidden // 32
    assert runner.partials_shape == (rows, expected_splits, 32)
    assert first.partials is not second.partials
    for args, pending in zip(launches, (first, second), strict=True):
        assert args[6] is pending.partials
        assert pending.partials.dtype == torch.float32
        assert pending.partials.device == residual.device
        assert pending.partials.shape == runner.partials_shape
        assert pending.partials.nbytes == rows * expected_splits * 32 * 4
    assert runner.arrive_counter is None


@pytest.mark.parametrize(
    ("capability", "expect_fused_m18", "expect_done_flag"),
    [((8, 9), False, False), ((12, 0), True, True), ((12, 1), True, True)],
)
def test_split_mhc_sm89_disables_arrive_counter_and_done_flag_while_sm12x_enables(
    monkeypatch, capability, expect_fused_m18, expect_done_flag
):
    """SM89 _build_sm89_readonly_fn_sinkhorn does not accept arrive_counter or done_flag."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda *a: None)
    monkeypatch.setattr(mhc_overlap, "record_numeric_tensor", lambda *a: None)
    from hyperflare_recipes.components import side_streams

    monkeypatch.setattr(side_streams, "side_stream", lambda *a, **kw: SimpleNamespace(cuda_stream=1234))

    dev = torch.device("cuda", 0)
    assert mhc_overlap._supports_readonly_fn_fused_m18(dev) is expect_fused_m18
    assert mhc_overlap._supports_readonly_fn_done_flag(dev) is expect_done_flag

    hidden = 5120
    with FakeTensorMode(), torch.device("cuda:0"):
        weights = mhc_overlap.MHCWeights(
            fn=torch.empty((24, hidden * 4)),
            scale=torch.empty(3),
            base=torch.empty(24),
            norm=torch.empty(hidden, dtype=torch.bfloat16),
        )
        residual = torch.empty((16, 4, hidden), dtype=torch.bfloat16)
        runner = mhc_overlap.SplitLaggedMHC(
            (residual,),
            weights,
            session=object(),
            workspace=_Arena(),
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6,
        )
        assert (runner.arrive_counter is not None) is expect_fused_m18
        if not expect_done_flag:
            with pytest.raises(ValueError, match="has_done_flag"):
                mhc_overlap.SplitLaggedMHC(
                    (residual,),
                    weights,
                    session=object(),
                    workspace=_Arena(),
                    rms_eps=1e-20,
                    hc_eps=1e-6,
                    sinkhorn_iters=20,
                    norm_eps=1e-6,
                    emit_done_flag=True,
                )
            with pytest.raises(ValueError, match="has_done_flag"):
                runner.enable_done_flag()
        else:
            runner.enable_done_flag()
            assert runner.emit_done_flag is True
            assert runner.arrive_counter is not None

