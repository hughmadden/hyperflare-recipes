# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed forwarding of the prepared sampler's valid vocabulary."""

from __future__ import annotations

import pytest


def test_sampling_vocabulary_kwargs_forwards_supported_vocabulary(monkeypatch):
    pytest.importorskip("torch")
    from hyperflare_recipes.components import paged_generation as pg

    class SupportedSampling:
        def __init__(self, logits, *args, valid_vocabulary=None, sample_enabled=None):
            pass

    monkeypatch.setattr(pg, "PreparedSampling", SupportedSampling)
    assert pg.sampling_vocabulary_kwargs(248_077) == {"valid_vocabulary": 248_077}
    assert pg.sampling_vocabulary_kwargs(None) == {}

    class KwargsSampling:
        def __init__(self, logits, *args, **kwargs):
            pass

    monkeypatch.setattr(pg, "PreparedSampling", KwargsSampling)
    assert pg.sampling_vocabulary_kwargs(248_077) == {"valid_vocabulary": 248_077}


def test_sampling_vocabulary_kwargs_fails_closed_for_unsupported_sampler(monkeypatch):
    pytest.importorskip("torch")
    from hyperflare_recipes.components import paged_generation as pg

    class LegacySampling:
        def __init__(self, logits, *args, sample_enabled=None):
            pass

    monkeypatch.setattr(pg, "PreparedSampling", LegacySampling)
    with pytest.raises(
        RuntimeError,
        match="PreparedSampling does not support valid_vocabulary; upgrade hyperflare-inference",
    ):
        pg.sampling_vocabulary_kwargs(248_077)
    assert pg.sampling_vocabulary_kwargs(None) == {}
