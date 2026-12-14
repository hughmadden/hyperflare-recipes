"""Tuning namespaces remain stable when draft operators join a target model."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from hyperflare_recipes.recipes.kimi3.bootstrap import target_tuning_identity


def fixture():
    return (SimpleNamespace(text={"hidden_size": 7168, "num_hidden_layers": 93},
                            vision={"hidden_size": 1024}, draft=None),
            {"projection": {"shape": [224, 7168], "dtype": "BF16"}})


def test_target_namespace_retains_existing_selection_records():
    config, headers = fixture()
    assert target_tuning_identity(config, headers, 16) == (
        "a79c785a1af74005a487917102ebf1487fa5ea65de6607539be14a62ababf6d8")


@pytest.mark.parametrize("draft", [
    {"architectures": ["K3DSparkModel"], "num_hidden_layers": 5},
    {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}},
])
def test_attached_draft_retains_target_namespace_and_provenance(draft):
    config, headers = fixture()
    expected = target_tuning_identity(config, headers, 16)
    config.draft = SimpleNamespace(raw=deepcopy(draft))
    assert target_tuning_identity(config, headers, 16) == expected
    assert config.draft.raw == draft


@pytest.mark.parametrize("field", ["config", "headers", "vision", "world"])
def test_target_geometry_changes_selection_namespace(field):
    config, headers = fixture()
    before = target_tuning_identity(config, headers, 16)
    world = 16
    if field == "config":
        config.text["hidden_size"] = 8192
    elif field == "headers":
        headers["projection"]["dtype"] = "F32"
    elif field == "vision":
        config.vision["hidden_size"] = 1280
    else:
        world = 8
    assert target_tuning_identity(config, headers, world) != before


def test_projection_scopes_separate_tuning_namespaces():
    config, headers = fixture()
    default = target_tuning_identity(config, headers, 16)
    assert target_tuning_identity(config, headers, 16, online_mxfp8_scope="all") == default
    assert target_tuning_identity(config, headers, 16, online_mxfp8_scope="kda-input") != default


@pytest.mark.parametrize("scope,online", [("unsupported", True), ("kda-input", False)])
def test_preparation_rejects_inconsistent_conversion_scope(scope, online):
    from dataclasses import replace
    from hyperflare_recipes.parameters import OnlineMXFP8Parameters
    from hyperflare_recipes.recipes.kimi3.bootstrap import PreparationConfig

    base = PreparationConfig().parameters
    params = replace(
        base,
        online_mxfp8=OnlineMXFP8Parameters(
            enabled=online, scope=scope, default_scope="all", supported_scopes=("all", "kda-input"),
        ),
    )
    with pytest.raises(ValueError, match="scope"):
        PreparationConfig(parameters=params)


def test_exlr8_prefixes_track_the_residual_contract_and_the_pinned_tower(monkeypatch):
    from hyperflare_recipes.recipes.kimi3.bootstrap import target_state_identity
    from hyperflare_recipes.recipes.kimi31.exlr8_snapshot import VISION

    config, headers = fixture()
    kwargs = {"online_mxfp8_scope": "all", "context_parallel_size": 8, "extra_fields": {"tier": "a"}}

    def identity():
        return target_state_identity(config, headers, 8, **kwargs)

    # Existing cores use the same namespace for state and tuning.
    assert identity() == target_tuning_identity(config, headers, 8, **kwargs)
    q = {"quant_method": "exlr8", "stage": "back", "bundle_sha256": "a" * 64}
    config.text["quantization_config"] = q
    old = target_tuning_identity(config, headers, 8, **kwargs)
    current = identity()
    assert current != old
    assert identity() == current
    assert kwargs["extra_fields"] == {"tier": "a"}
    q["stage"] = "front"
    assert identity() != current
    q["stage"] = "back"
    q["bundle_sha256"] = "b" * 64
    assert identity() != current
    q["bundle_sha256"] = "a" * 64
    monkeypatch.setitem(VISION, next(iter(VISION)), "0" * 64)
    assert identity() != current
    assert target_tuning_identity(config, headers, 8, **kwargs) == old



def test_exlr8_continuation_includes_draft_layout_and_digests_only_if_active(monkeypatch):
    from hyperflare_recipes.recipes.kimi3.bootstrap import target_state_identity
    from hyperflare_recipes.recipes.kimi31 import exlr8_snapshot

    config, headers = fixture()
    config.text["quantization_config"] = {"quant_method": "exlr8", "stage": "full"}
    kwargs = {"online_mxfp8_scope": "all", "context_parallel_size": 8, "extra_fields": {}}

    def state(layout=None):
        return target_state_identity(config, headers, 8, draft_layout=layout, **kwargs)

    layout = (4, None, None)
    plain = state()
    drafted = state(layout)
    tuning = target_tuning_identity(config, headers, 8, **kwargs)
    assert len({plain, drafted, state((4, "mxfp8", None)), state((8, None, None))}) == 4
    for name in ("DRAFT_CONFIG", "DRAFT_WEIGHTS"):
        with monkeypatch.context() as m:
            m.setattr(exlr8_snapshot, name, "f" * 64)
            assert state(layout) != drafted
            assert state() == plain
            assert target_tuning_identity(config, headers, 8, **kwargs) == tuning


def test_exlr8_continuation_separates_target_arithmetic_and_active_draft_settings():
    from hyperflare_recipes.recipes.kimi3.bootstrap import target_state_identity
    from hyperflare_recipes.recipes.kimi3.decoder import prefill_reduction_contract

    config, headers = fixture()

    def identity(**settings):
        return target_state_identity(config, headers, 8, online_mxfp8_scope="all",
                                     context_parallel_size=8, extra_fields={}, **settings)

    assert identity() == identity(native_dense_activations=True, compute_capability=(8, 9))
    config.text["quantization_config"] = {"quant_method": "exlr8", "stage": "full"}
    assert identity(compute_capability=(8, 9), row_shard_prefill=False, dma_prefill=True) != identity(
        compute_capability=(8, 9), row_shard_prefill=False, dma_prefill=False
    )
    assert identity(compute_capability=(8, 9), row_shard_prefill=False, dma_prefill=False) != identity(
        compute_capability=(8, 9), row_shard_prefill=True, dma_prefill=False
    )
    assert prefill_reduction_contract(
        {"quant_method": "exlr8"}, 8, compute_capability=(8, 9), row_shard_prefill=False, dma_prefill=True
    ) == "kimi31.exlr8.dma-bf16.v1"
    assert prefill_reduction_contract(
        {"quant_method": "exlr8"}, 8, compute_capability=(8, 9), row_shard_prefill=False, dma_prefill=False
    ) == "kimi31.exlr8.fp32.v1"
    assert len({
        identity(), identity(native_dense_activations=True), identity(online_mxfp8=True),
        identity(compute_capability=(8, 9), dma_prefill=True),
        identity(compute_capability=(8, 9), dma_prefill=False),
        identity(compute_capability=(12, 0)),
        identity(row_shard_prefill=True),
        identity(draft_layout=(4, None, None, None, "dspark")),
        identity(draft_layout=(4, None, None, "fp8", "dspark")),
        identity(draft_layout=(4, None, None, None, "mtp")),
    }) == 10


def test_only_paired_ada_prefill_with_larger_slabs_changes_the_continuation_namespace():
    from dataclasses import replace

    from hyperflare_recipes.recipes.kimi3.bootstrap import PreparationConfig, _stage_prefill_storage, target_state_identity

    config, headers = fixture()
    preparation = PreparationConfig(devices=tuple(range(8)))

    def fields(stage="back", world=8, capability=(8, 9), method="exlr8", plan=preparation):
        return _stage_prefill_storage({"stage": stage, "quant_method": method}, world, capability, plan)

    for stage in ("front", "back", "probe-front", "probe-back"):
        assert fields(stage) == {"prefill_prefix_records": 327680}
    for stage in ("full", "probe-full", "probe"):
        assert fields(stage) == {}
    assert fields(world=4) == fields(world=16) == fields(capability=(12, 0)) == {}
    assert fields(method="exl3") == fields(method="mxfp4") == {}
    assert fields(plan=replace(preparation, parameters=replace(preparation.parameters, prefill_chunk=128))) == {}
    config.text["quantization_config"] = {"stage": "back", "quant_method": "exlr8"}

    def identity(storage):
        return target_state_identity(config, headers, 8, online_mxfp8_scope="all", context_parallel_size=8,
                                     extra_fields=storage, compute_capability=(8, 9))

    assert identity(fields(plan=replace(preparation, context=262144))) == identity({})
    assert len({identity({}), identity(fields(plan=replace(preparation, context=307200))), identity(fields())}) == 3
    assert identity(fields(plan=replace(preparation, context=327680))) == identity(fields())
