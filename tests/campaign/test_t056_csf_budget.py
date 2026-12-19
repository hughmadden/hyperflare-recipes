# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T056 / DSF-B056: DeepSeek-V4.1 1-bit CSF scale-compressed budget is stale."""

from __future__ import annotations

from dataclasses import replace

from ignition import planning
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from hyperflare_recipes.recipes.deepseek41 import recipe

EXPECTED_CSF_DEVICE_BYTES = 293_028_307_272
STALE_CSF_DEVICE_BYTES = 298_063_988_040
TOTAL_SAVING_BYTES = STALE_CSF_DEVICE_BYTES - EXPECTED_CSF_DEVICE_BYTES


def _sm89_gpus():
    return tuple(
        planning.Gpu(i, "NVIDIA GeForce RTX 4090 D", f"GPU-{i}", 48 << 30, 46 << 30, (8, 9))
        for i in range(8)
    )


def test_t056_deepseek41_csf_budget_and_tp8_plan_weights():
    checkpoints = {
        checkpoint.alias: checkpoint for checkpoint in recipe.RECIPE.checkpoints
    }
    for alias in ("deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"):
        checkpoint = checkpoints[alias]
        assert checkpoint.device_bytes == 306_557_453_640
        assert checkpoint.scale_compressed_device_bytes == {"csf": EXPECTED_CSF_DEVICE_BYTES}, (
            f"{alias} declares stale scale_compressed_device_bytes="
            f"{checkpoint.scale_compressed_device_bytes!r}; expected {EXPECTED_CSF_DEVICE_BYTES}"
        )

    checkpoint = checkpoints["deepseek-v4.1-flash-1214"]
    parameters = replace(
        recipe.RECIPE.parameters,
        mla_compute_mode="auto",
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    gpus = _sm89_gpus()
    stale_checkpoint = replace(
        checkpoint, scale_compressed_device_bytes={"csf": STALE_CSF_DEVICE_BYTES}
    )
    stale_plan = planning.fit(recipe.RECIPE, stale_checkpoint, gpus, parameters=parameters)
    fixed_plan = planning.fit(recipe.RECIPE, checkpoint, gpus, parameters=parameters)
    per_rank_delta = stale_plan.weights_bytes - fixed_plan.weights_bytes
    assert per_rank_delta == TOTAL_SAVING_BYTES // 8 == 629_460_096, (
        "TP8 plan weights must drop by 5,035,680,768 bytes total (629,460,096 per rank) "
        f"with the measured 1-bit CSF budget; got per-rank delta {per_rank_delta}"
    )
    assert per_rank_delta * 8 == 5_035_680_768
