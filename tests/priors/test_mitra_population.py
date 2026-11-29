"""Fresh mixed-population generation against independent fitted backends."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
from sklearn import ensemble, tree  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import priors as p


def generate(family: str = "rf", task: str = "classification") -> p.MitraPredictionPopulation:
    return p.generate_mitra_population(
        p.PopulationTreePlan(
            family=family, task=task, rows=64, input_width=5, depth=4, estimators=3, classes=3
        ),
        mixed=p.MixedFitPopulation(
            categorical_fraction=(0.4, 0.4), probabilities="dirichlet-r0", geometric_probability=0.3
        ),
        rows=128,
        input_rng=np.random.default_rng(102),
        target_rng=np.random.default_rng(202),
        backend_rng=np.random.default_rng(302),
        prediction_rng=np.random.default_rng(402),
    )


@pytest.mark.parametrize("family", ["dt", "extra_trees", "rf", "gbdt"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_fresh_predictions_match_backend_and_preserve_category_laws(family: str, task: str) -> None:
    result = generate(family, task)
    names = {
        "dt": "DecisionTree",
        "extra_trees": "ExtraTrees",
        "rf": "RandomForest",
        "gbdt": "GradientBoosting",
    }
    constructor: Any = getattr(
        tree if family == "dt" else ensemble,
        names[family] + ("Classifier" if task == "classification" else "Regressor"),
    )
    fit = result.fit
    model = constructor(**json.loads(fit.backend_parameters[0])).fit(
        np.asarray(fit.inputs), np.asarray(fit.targets)[:, 0]
    )
    actual = np.asarray(result.predictions)[:, 0]
    expected = model.predict(np.asarray(result.inputs))
    if task == "classification":
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    choices = {r.role: r.parameters for r in fit.raw_draws if r.distribution == "choice"}
    rng = result.initial_rng.restore()
    for column, record in enumerate(result.raw_draws):
        if fit.cardinalities[column]:
            assert record.parameters == choices[f"feature-{column}"]
            params = dict(record.parameters)
            expected_x = rng.choice(params["count"], size=128, p=params["probabilities"])
        else:
            expected_x = rng.normal(size=128)
        np.testing.assert_array_equal(np.asarray(result.inputs)[:, column], expected_x)
    assert result.inputs[:64] != fit.inputs


def test_json_replay_never_refits_and_rejects_changed_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = generate()
    raw = json.loads(json.dumps(asdict(result)))

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("replay attempted fitting")

    monkeypatch.setattr(ensemble.RandomForestClassifier, "fit", forbidden)
    restored = p.mitra_population_from_dict(raw)
    assert restored == result
    fresh = p.predict_mitra_population(result.fit, rows=128, rng=result.initial_rng.restore())
    assert fresh == result
    raw["inputs"][0][0] += 1
    with pytest.raises(ValueError, match="custody"):
        p.mitra_population_from_dict(raw)
    with pytest.raises(ValueError, match="invalid Mitra"):
        replace(result, feature_policy="unrecorded-law")


def test_rejection_does_not_advance_any_stream() -> None:
    streams = [np.random.default_rng(i) for i in range(4)]
    before = [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams]
    # Geometric p=1 gives one target class: GB rejects after population draws.
    with pytest.raises(ValueError, match="two observed classes"):
        p.generate_mitra_population(
            p.PopulationTreePlan(family="gbdt", task="classification", rows=32, input_width=2),
            mixed=p.MixedFitPopulation(target_cardinality="geometric", geometric_probability=1),
            rows=32,
            input_rng=streams[0],
            target_rng=streams[1],
            backend_rng=streams[2],
            prediction_rng=streams[3],
        )
    assert [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams] == before


def test_caller_budget_rejects_before_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("resource rejection happened after backend fitting")

    monkeypatch.setattr(tree.DecisionTreeRegressor, "fit", forbidden)
    with pytest.raises(ValueError, match="limit"):
        p.generate_mitra_population(
            p.PopulationTreePlan(input_width=5),
            mixed=p.MixedFitPopulation(),
            rows=20000,
            input_rng=np.random.default_rng(1),
            target_rng=np.random.default_rng(2),
            backend_rng=np.random.default_rng(3),
            prediction_rng=np.random.default_rng(4),
            limits=p.CausalLimits(parameters=1000),
        )


def test_prediction_failure_rolls_back_successful_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    from r0.modules.priors.lib import mitra_population

    streams = [np.random.default_rng(i) for i in range(4)]
    before = [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams]

    def fail_prediction(*args: Any, **kwargs: Any) -> None:
        raise ValueError("prediction-stage-counterexample")

    monkeypatch.setattr(mitra_population, "evaluate_fitted_tree", fail_prediction)
    with pytest.raises(ValueError, match="prediction-stage-counterexample"):
        p.generate_mitra_population(
            p.PopulationTreePlan(rows=32, input_width=2),
            mixed=p.MixedFitPopulation(),
            rows=32,
            input_rng=streams[0],
            target_rng=streams[1],
            backend_rng=streams[2],
            prediction_rng=streams[3],
        )
    assert [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams] == before
