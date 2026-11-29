"""Literal latent-Gaussian factors, distinct grouping and replayed driver metadata."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.probability_forest import probability_forest_values


def structure(row_owned: bool = False):
    plan = p.RecursiveForestPlan(
        estimators=2,
        min_depth=1,
        max_depth=1,
        leaf_scale=(0.0,),
        source="r0-extension-v1",
        lifecycle="fresh-forest-per-row" if row_owned else "frozen-function",
        populations=16 if row_owned else 1,
    )
    return p.sample_recursive_forest(plan, rng=np.random.default_rng(19))


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.Philox, np.random.SFC64, np.random.MT19937, np.random.PCG64DXSM],
)
@pytest.mark.parametrize("rho", [0.0, 0.35, 1.0])
def test_literal_factor_equation_matches_independent_draws(
    engine: type[np.random.BitGenerator], rho: float
):
    prior = g.CorrelatedProbabilityLeafPrior(
        classes=3, parameters=(0.2, -0.4, 0.1), scale=0.7, correlation=rho, scope="task"
    )
    reference = np.random.Generator(engine(11))
    shared = reference.normal(size=3)
    expected: list[NDArray[Any]] = []
    for _ in range(4):
        noise = reference.normal(size=3)
        logits = np.array(prior.parameters) + prior.scale * (
            math.sqrt(rho) * shared + math.sqrt(1 - rho) * noise
        )
        values = np.exp(logits - logits.max())
        expected.append(values / values.sum())
    rng = np.random.Generator(engine(11))
    _, receipt = probability_forest_values(
        structure(),
        np.zeros((16, 2), dtype=np.float64),
        prior,
        rng=rng,
        weights=(1.0, 1.0),
        reduction="probability-mean",
        limits=p.CausalLimits(),
        raw_limits=p.RawDrawLimits(),
    )
    actual = [values for _, values in receipt["leaves"]]
    np.testing.assert_array_equal(actual, expected)
    assert json.dumps(rng.bit_generator.state, default=lambda v: v.tolist()) == json.dumps(
        reference.bit_generator.state, default=lambda v: v.tolist()
    )


@pytest.mark.parametrize("scope", ["task", "population", "tree", "leaf-rank"])
@pytest.mark.parametrize("row_owned", [False, True])
def test_group_factors_are_shared_only_within_declared_scope(scope: str, row_owned: bool):
    prior = g.CorrelatedProbabilityLeafPrior(correlation=1.0, scope=scope)
    _, receipt = probability_forest_values(
        structure(row_owned),
        np.zeros((16, 2), dtype=np.float64),
        prior,
        rng=np.random.default_rng(23),
        weights=(1.0, 1.0),
        reduction="probability-mean",
        limits=p.CausalLimits(),
        raw_limits=p.RawDrawLimits(),
    )
    groups: dict[tuple[int, ...], tuple[float, ...]] = {}
    for (population, tree, node), values in receipt["leaves"]:
        rank = node - 1  # These literal depth-one trees have terminal indices 1 and 2.
        key = (
            ()
            if scope == "task"
            else (population,)
            if scope == "population"
            else (population, tree)
            if scope == "tree"
            else (population, rank)
        )
        if key in groups:
            np.testing.assert_array_equal(values, groups[key])
        groups[key] = values
    assert len({tuple(v) for v in groups.values()}) == len(groups)
    factors = [draw for draw in receipt["raw"] if draw["role"] == "factor"]
    assert len(factors) == len(groups)


def test_public_run_json_archive_and_resume(tmp_path: Path):
    request = g.request_from_dict(
        json.loads(Path("configs/generation/probability-forest-cpu.json").read_text())
    )
    assert isinstance(request.recipe, g.ProbabilityForestRecipe)
    prior = g.CorrelatedProbabilityLeafPrior(
        classes=3, parameters=(0.0, 0.5, -0.5), correlation=0.6, scope="leaf-rank"
    )
    request = replace(request, count=2, recipe=replace(request.recipe, leaves=prior))
    assert g.request_from_dict(asdict(request)) == request
    run = g.run_guarded(request, tmp_path)
    assert run.returncode == 0, run.stderr
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
    archives = list(tmp_path.rglob("data-*.zip"))
    loaded = list(g.load_group(archives[0]))
    assert len(loaded) == 2
    task = loaded[0]
    card = json.loads(task.mechanism_json)
    card["leaf_draws"]["raw"][0]["values"][0] += 1
    with pytest.raises(ValueError, match="source replay"):
        replace(task, mechanism_json=json.dumps(card, sort_keys=True, separators=(",", ":")))


@pytest.mark.parametrize("rho", [-0.01, 1.01, float("nan"), True])
def test_invalid_correlation_rejected(rho: float):
    with pytest.raises(ValueError, match="correlated probability"):
        g.CorrelatedProbabilityLeafPrior(correlation=rho)


def test_factor_budget_rejects_before_rng_change():
    rng = np.random.default_rng(9)
    before = json.dumps(rng.bit_generator.state)
    with pytest.raises(ValueError, match="workspace"):
        probability_forest_values(
            structure(),
            np.zeros((16, 2), dtype=np.float64),
            g.CorrelatedProbabilityLeafPrior(),
            rng=rng,
            weights=(1.0, 1.0),
            reduction="probability-mean",
            limits=p.CausalLimits(parameters=3),
            raw_limits=p.RawDrawLimits(),
        )
    assert json.dumps(rng.bit_generator.state) == before
