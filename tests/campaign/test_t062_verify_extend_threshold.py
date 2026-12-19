# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T062 / DSF-B062: SM89 verify-extend threshold must not fire below wide-extend occupancy."""

from __future__ import annotations

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention


def _sm89_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (8, 9))
    return torch.device("cuda", 0)


@pytest.mark.parametrize("tokens", [96, 128, 191, 192])
def test_t062_sm89_verify_extend_matches_wide_extend_stage_at_eight_heads(monkeypatch, tokens):
    monkeypatch.delenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", raising=False)
    device = _sm89_device(monkeypatch)
    assert ds_attention._sm89_verify_extend_min_tokens() == 96
    wide = ds_attention._is_wide_extend_stage(mode="verify", mla_tokens=tokens, heads=8)
    sm89 = ds_attention._use_sm89_verify_extend(
        mode="verify", mla_tokens=tokens, heads=8, device=device
    )
    assert sm89 == wide, (
        f"SM89 single-pass verify extend disagrees with _is_wide_extend_stage at "
        f"mla_tokens={tokens}, heads=8: sm89={sm89}, wide_extend={wide}"
    )


def test_t062_sm89_verify_extend_never_activates_outside_wide_extend_envelope(monkeypatch):
    monkeypatch.delenv("FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS", raising=False)
    device = _sm89_device(monkeypatch)
    violations = []
    for heads in (8, 16, 24, 32):
        for tokens in (33, 48, 64, 96, 127, 128, 150, 191, 192, 256):
            wide = ds_attention._is_wide_extend_stage(mode="verify", mla_tokens=tokens, heads=heads)
            sm89 = ds_attention._use_sm89_verify_extend(
                mode="verify", mla_tokens=tokens, heads=heads, device=device
            )
            if sm89 and not wide:
                violations.append((heads, tokens))
    assert not violations, (
        "SM89 verify extend activates below the documented wide-extend envelope "
        f"at (heads, mla_tokens)={violations}"
    )
