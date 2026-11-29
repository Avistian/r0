"""Actual fitting populations retain resampling semantics through public delivery."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.ensemble import (  # pyright: ignore[reportMissingTypeStubs]
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("family", ["rf", "extra_trees"])
@pytest.mark.parametrize("classes", [0, 5])
@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "mixed-independent"]
)
@pytest.mark.parametrize(
    ("rows", "bootstrap", "samples"), [(1, True, 0.5), (7, False, None), (17, True, 6)]
)
def test_literal_backend_and_population_custody(
    family: str, classes: int, population: str, rows: int, bootstrap: bool, samples: Any
):
    plan = p.PopulationForestSamplingPlan(
        family=family,
        task="classification" if classes else "regression",
        classes=classes or 2,
        rows=rows,
        input_width=3,
        estimators=3,
        depth=3,
        bootstrap=bootstrap,
        max_samples=samples,
        max_features="log2",
    )
    inputs = np.random.default_rng(17).normal(size=(rows, 3))
    fit = p.fit_population_tree(
        plan,
        population=population,
        inputs=None if population == "mixed-independent" else inputs,
        mixed=p.MixedFitPopulation() if population == "mixed-independent" else None,
        input_rng=np.random.default_rng(1),
        target_rng=np.random.default_rng(2),
        backend_rng=np.random.default_rng(3),
    )
    cls: Any = {
        ("rf", False): RandomForestRegressor,
        ("rf", True): RandomForestClassifier,
        ("extra_trees", False): ExtraTreesRegressor,
        ("extra_trees", True): ExtraTreesClassifier,
    }[(family, bool(classes))]
    model = cls(
        n_estimators=3,
        max_depth=3,
        criterion="gini" if classes else "squared_error",
        bootstrap=bootstrap,
        max_samples=samples,
        max_features="log2",
        n_jobs=1,
        random_state=fit.backend_seeds[0],
    ).fit(np.asarray(fit.inputs), np.asarray(fit.targets)[:, 0])
    probes = np.random.default_rng(18).normal(size=(13, 3))
    actual = p.evaluate_frozen_function(fit.function, torch.tensor(probes)).numpy()[:, 0]
    np.testing.assert_allclose(actual, model.predict(probes), atol=1e-13, rtol=1e-13)
    if classes:
        np.testing.assert_allclose(
            p.inspect_fitted_tree_scores(fit.function, torch.tensor(probes))[0].numpy(),
            model.predict_proba(probes),
            atol=1e-13,
            rtol=1e-13,
        )
    if population != "mixed-independent":
        np.testing.assert_array_equal(fit.inputs, inputs)
    assert len(fit.inputs) == rows
    for indices in model.estimators_samples_:
        assert len(indices) == (1 if rows == 1 else 6 if bootstrap else rows)
        assert max(indices) < rows
    assert p.population_fit_from_dict(json.loads(json.dumps(asdict(fit)))) == fit
    changed = json.loads(json.dumps(asdict(fit)))
    changed["plan"]["max_features"] = 1
    with pytest.raises(ValueError, match="backend parameters differ"):
        p.population_fit_from_dict(changed)


@pytest.mark.parametrize(
    "fields",
    [
        {"rows": 1, "max_samples": 2},
        {"rows": 0},
        {"rows": 7, "max_samples": 8},
        {"bootstrap": False, "max_samples": 0.5},
        {"max_features": True},
        {"family": "dt"},
    ],
)
def test_controls_use_actual_population_bounds(fields: dict[str, Any]):
    with pytest.raises(ValueError, match="rows|max_samples|max_features|forest"):
        p.PopulationForestSamplingPlan(**fields)


@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "mixed-independent"]
)
def test_public_construction_archive_and_resume(population: str, tmp_path: Path):
    raw = json.loads(Path("configs/generation/population-forest-resampling-cpu.json").read_text())
    controls = json.loads(raw["construction"]["controls_json"])
    controls["population"] = population
    controls["mixed"] = (
        asdict(p.MixedFitPopulation()) if population == "mixed-independent" else None
    )
    if population != "mixed-independent":
        controls["fits"][0]["plan"].pop("rows")
    raw["construction"]["controls_json"] = json.dumps(controls)
    request = g.request_from_dict(raw)
    run = g.run_guarded(request, tmp_path)
    assert run.returncode == 0, run.stderr
    saved = [t for archive in tmp_path.rglob("data-*.zip") for t in g.load_group(archive)]
    assert len(saved) == 2
    assert all("population-forest-resampling-r0-v1" in t.recipe_json for t in saved)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_standalone_mixed_recipe_roundtrip():
    request = p.MitraRecipe(p.PopulationForestSamplingPlan(rows=7, input_width=2, max_samples=0.5))
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(request))))
    assert decoded == request
    task = p.generate_task(decoded, seed=9, task_id=11)
    assert "population-forest-resampling-r0-v1" in task.recipe_json
