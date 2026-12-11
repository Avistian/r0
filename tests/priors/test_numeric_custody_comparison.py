"""Public custody replay checks every numeric value without per-scalar dispatch."""

import copy
import cProfile
from dataclasses import asdict
from typing import Any, cast

import numpy as np
import pytest

from r0.modules import priors as p


def _recipe() -> Any:
    function = p.JointFunctionPrior(functions="lin")
    request = p.GeometryGraphRequest(
        topology=p.CauchyGraphPrior(nodes=2, offset=1e100),
        task=p.LinearRecipe(
            rows=32, context_rows=16, features=2, signal_features=2, active_features=2
        ),
        subsample=False,
        width_prior=p.JointWidthPrior(low=16, high=17),
        calibration_rows=32,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        function_prior=function,
    )
    streams = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    return p.sample_geometry_graph(
        request,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    )


def _numeric_rows(value: Any) -> list[list[Any]]:
    kind = cast("type[Any]", type(value))
    if kind is list and len(value) >= 8 and all(type(v) is float for v in value):
        return [value]
    if kind is dict:
        return [row for child in value.values() for row in _numeric_rows(child)]
    if kind in (tuple, list):
        return [row for child in value for row in _numeric_rows(child)]
    return []


def test_public_reconstruction_avoids_scalar_comparison_dispatch() -> None:
    recipe = _recipe()
    document = asdict(recipe)
    profile = cProfile.Profile()
    with profile:
        restored = p.recipe_from_dict(document)
    assert restored == recipe
    calls = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str) and stat.code.co_name == "construction_matches"
    )
    # Scalar baseline: 10,867 calls; unrelated structural checks remain.
    assert calls < 5000


@pytest.mark.parametrize("replacement", [0.125, 1, True, float("nan"), float("inf")])
def test_public_reconstruction_rejects_altered_last_numeric_leaf(replacement: object) -> None:
    import json

    recipe = _recipe()
    document = json.loads(json.dumps(asdict(recipe)))
    rows = _numeric_rows(document)
    assert rows
    changed = copy.deepcopy(document)
    _numeric_rows(changed)[-1][-1] = replacement
    with pytest.raises(ValueError, match="geometry graph archive differs from complete replay"):
        p.recipe_from_dict(changed)
    assert p.recipe_from_dict(document) == recipe
