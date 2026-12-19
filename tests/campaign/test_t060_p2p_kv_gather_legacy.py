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

    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", "1")
    try:
        mode = decoder._resolve_p2p_kv_gather_mode()
    except ValueError as error:
        message = str(error).lower()
        assert any(word in message for word in ("overlap", "migration", "legacy")), (
            f"legacy =1 rejection must explain the overlap migration, got: {error}"
        )
    else:
        assert mode == "sync", (
            f"legacy FLARE_SM89_P2P_KV_GATHER=1 silently became {mode!r}; "
            "it must remain sync or fail closed with a migration error"
        )
        assert decoder._p2p_kv_gather_overlap_enabled() is False

    monkeypatch.setenv("FLARE_SM89_P2P_KV_GATHER", "overlap")
    assert decoder._resolve_p2p_kv_gather_mode() == "overlap"
    assert decoder._p2p_kv_gather_overlap_enabled() is True
