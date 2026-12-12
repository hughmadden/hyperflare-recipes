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
