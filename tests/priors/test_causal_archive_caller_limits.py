"""Archived causal limits cannot enlarge the caller's resource contract."""

from dataclasses import asdict, replace

import pytest

from r0.modules import priors as p


@pytest.mark.parametrize(
    "profile", ["causal-affine-v1", "causal-preferences-v1", "causal-matrices-v1"]
)
@pytest.mark.parametrize(
    "axis", ["nodes", "node_channels", "total_channels", "parameters", "working_bytes"]
)
def test_causal_archive_refuses_declared_limits_above_caller(profile: str, axis: str):
    controls = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    recipe = p.sample_recipe("forward", task=controls, seed=28, task_id=0, profile=profile)
    assert isinstance(recipe, p.CausalRecipe)
    caller = replace(recipe.limits, **{axis: getattr(recipe.limits, axis) - 1})
    with pytest.raises(ValueError, match="declared limits exceed caller"):
        p.recipe_from_dict(asdict(recipe), limits=caller)


@pytest.mark.parametrize(
    "profile", ["causal-affine-v1", "causal-preferences-v1", "causal-matrices-v1"]
)
def test_causal_archive_preserves_bytes_under_equal_explicit_limits(profile: str):
    controls = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    recipe = p.sample_recipe("forward", task=controls, seed=28, task_id=0, profile=profile)
    assert isinstance(recipe, p.CausalRecipe)
    decoded = p.recipe_from_dict(asdict(recipe), limits=recipe.limits)
    assert decoded == recipe
    assert (
        p.generate_task(decoded, seed=28, task_id=0).recipe_json
        == p.generate_task(recipe, seed=28, task_id=0).recipe_json
    )
