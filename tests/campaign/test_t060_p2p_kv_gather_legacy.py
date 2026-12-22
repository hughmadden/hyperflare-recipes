# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T060 / DSF-B060: FLARE_SM89_P2P_KV_GATHER=1 legacy sync contract."""

from __future__ import annotations

import pytest


def test_t060_legacy_p2p_kv_gather_one_means_sync(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import decoder

    monkeypatch.delenv("FLARE_SM89_P2P_KV_GATHER", raising=False)
    assert decoder._p2p_kv_gather_mode() == "auto"
    assert decoder._resolve_p2p_kv_gather_mode() == "sync"

    for legacy in ("1", "true", "on", "yes"):
        monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", legacy)
        assert decoder._resolve_p2p_kv_gather_mode() == "sync", (
            f"legacy FLARE_SM89_P2P_KV_GATHER={legacy!r} silently became "
            f"{decoder._resolve_p2p_kv_gather_mode()!r}; it must remain sync and "
            "overlap must be strictly opt-in"
        )
        assert decoder._p2p_kv_gather_overlap_enabled() is False

    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", "overlap")
    assert decoder._resolve_p2p_kv_gather_mode() == "overlap"
    assert decoder._p2p_kv_gather_overlap_enabled() is True
