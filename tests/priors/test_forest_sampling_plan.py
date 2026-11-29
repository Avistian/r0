"""Literal backend oracles for shared-table forest resampling and export custody."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from sklearn import ensemble  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("family", ["rf", "extra_trees"])
@pytest.mark.parametrize("classes", [0, 2, 5])
@pytest.mark.parametrize(
    ("bootstrap", "samples"), [(False, None), (True, None), (True, 0.5), (True, 17)]
)
def test_explicit_sampling_matches_literal_backend(
    family: str, classes: int, bootstrap: bool, samples: int | float | None
):
    plan = p.ForestSamplingPlan(
        family=family,
        task="classification" if classes else "regression",
        classes=max(2, classes),
        input_width=3,
        rows=64,
        depth=3,
        estimators=3,
        bootstrap=bootstrap,
        max_samples=samples,
        max_features="log2",
    )
    fit = p.fit_fitted_tree(
        plan,
        input_rng=np.random.default_rng(31),
        target_rng=np.random.default_rng(32),
        backend_rng=np.random.default_rng(33),
    )
    constructor: Any = getattr(
        ensemble,
        ("RandomForest" if family == "rf" else "ExtraTrees")
        + ("Classifier" if classes else "Regressor"),
    )
    model = constructor(
        n_estimators=3,
        max_depth=3,
        criterion="gini" if classes else "squared_error",
        n_jobs=1,
        bootstrap=bootstrap,
        max_samples=samples,
        max_features="log2",
        random_state=fit.backend_seeds[0],
    ).fit(np.asarray(fit.inputs), np.asarray(fit.targets)[:, 0])
    probes = np.random.default_rng(34).normal(size=(20, 3))
    actual = p.evaluate_frozen_function(fit.function, torch.tensor(probes)).numpy()[:, 0]
    np.testing.assert_allclose(actual, model.predict(probes), rtol=1e-13, atol=1e-13)
    if classes:
        np.testing.assert_allclose(
            p.inspect_fitted_tree_scores(fit.function, torch.tensor(probes))[0].numpy(),
            model.predict_proba(probes),
            rtol=1e-13,
            atol=1e-13,
        )
    expected_count = 64 if samples is None else 32 if samples == 0.5 else 17
    for indices in model.estimators_samples_:
        assert len(indices) == expected_count
        assert min(indices) >= 0
        assert max(indices) < 64
        if not bootstrap:
            np.testing.assert_array_equal(indices, np.arange(64))
    from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_realization

    assert decode_fitted_realization(json.loads(json.dumps(asdict(fit)))) == fit
    assert p.fitted_plan_from_dict(json.loads(json.dumps(asdict(plan)))) == plan


@pytest.mark.parametrize("features", [None, "sqrt", "log2", 1, 0.5, 1.0])
def test_feature_subsampling_controls_are_retained(features: Any):
    plan = p.ForestSamplingPlan(input_width=3, max_features=features)
    fit = p.fit_fitted_tree(
        plan,
        input_rng=np.random.default_rng(1),
        target_rng=np.random.default_rng(2),
        backend_rng=np.random.default_rng(3),
    )
    assert json.loads(fit.backend_parameters[0])["max_features"] == features


@pytest.mark.parametrize(
    "fields",
    [
        {"bootstrap": 1},
        {"bootstrap": False, "max_samples": 0.5},
        {"max_samples": True},
        {"max_samples": 0},
        {"max_samples": 129},
        {"max_samples": float("nan")},
        {"max_features": True},
        {"max_features": 0},
        {"max_features": "invalid"},
        {"family": "dt"},
    ],
)
def test_invalid_controls_are_rejected(fields: dict[str, Any]):
    with pytest.raises(ValueError, match="forest|max_samples|max_features"):
        p.ForestSamplingPlan(**fields)


def test_public_cli_archive_and_resume(tmp_path: Path):
    request = g.request_from_dict(
        json.loads(Path("configs/generation/forest-resampling-cpu.json").read_text())
    )
    run = g.run_guarded(request, tmp_path)
    assert run.returncode == 0, run.stderr
    saved = [t for archive in tmp_path.rglob("data-*.zip") for t in g.load_group(archive)]
    assert len(saved) == 2
    assert all("explicit-forest-resampling-r0-v1" in t.recipe_json for t in saved)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_changed_resampling_plan_cannot_reuse_old_fit_metadata():
    from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_realization

    fit = p.fit_fitted_tree(
        p.ForestSamplingPlan(max_samples=0.5),
        input_rng=np.random.default_rng(1),
        target_rng=np.random.default_rng(2),
        backend_rng=np.random.default_rng(3),
    )
    data = json.loads(json.dumps(asdict(fit)))
    data["plan"]["max_samples"] = 0.75
    with pytest.raises(ValueError, match="backend parameters differ"):
        decode_fitted_realization(data)
