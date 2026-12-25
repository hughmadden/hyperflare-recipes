# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-Flash (BailingMoeV3VL) hybrid KDA + CSA Sparse MLA recipe."""

__all__ = [
    "Bailing33Config",
    "Bailing33Parameters",
    "BailingDSparkConfig",
    "RECIPE",
]

_EXPORTS = {
    "Bailing33Config": (".config", "Bailing33Config"),
    "Bailing33Parameters": (".recipe", "Bailing33Parameters"),
    "BailingDSparkConfig": (".dspark_config", "BailingDSparkConfig"),
    "RECIPE": (".recipe", "RECIPE"),
}


def __getattr__(name: str):
    # Recipe declarations must import without loading torch / model dependencies.
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name, __name__)
    return getattr(module, attr_name)
