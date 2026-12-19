# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T052 / DSF-B052: mHC Sinkhorn join op must declare its dependency mutation."""

from __future__ import annotations

import torch


def test_t052_join_mhc_fn_sinkhorn_mutates_dependency():
    import hyperflare_recipes.components.mhc_overlap  # noqa: F401 - registers flare:: custom ops

    schema = torch.ops.flare.join_mhc_fn_sinkhorn.default._schema
    arguments = {argument.name: argument for argument in schema.arguments}

    dependency = arguments["dependency"]
    assert dependency.alias_info is not None and dependency.alias_info.is_write, (
        "flare::join_mhc_fn_sinkhorn must list 'dependency' in mutates_args (schema alias "
        f"write) so TorchInductor cannot DCE the stream join; schema is {schema}"
    )
    for name in ("partials", "pre_out", "post_out", "comb_out"):
        argument = arguments[name]
        assert argument.alias_info is not None and argument.alias_info.is_write, (
            f"{name} must remain a mutated output argument in {schema}"
        )
