"""Standalone batch-tree pipeline, source laws, independent oracle and frozen replay."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.preprocessing import QuantileTransformer  # pyright: ignore[reportMissingTypeStubs]
from sklearn.tree import DecisionTreeRegressor  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import record_matches
from r0.modules.priors.lib.tabforest_recipe import sample_tabforest_shape, tabforest_stream


def small(**kwargs: Any) -> p.TabForestRecipe:
    return p.TabForestRecipe(
        rows=64, context_rows=32, min_features=5, max_features=5, base_size=64, **kwargs
    )


def test_complete_pipeline_matches_separate_backend_and_bucket_oracle() -> None:
    request = small()
    task = p.generate_task(request, seed=3, task_id=7)
    realized = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert isinstance(realized, p.RealizedTabForestRecipe)
    assert realized.columns
    backend: Any = DecisionTreeRegressor(**json.loads(realized.fit.backend_parameters[0]))
    backend.fit(np.asarray(realized.fit.inputs), np.asarray(realized.fit.targets)[:, 0])
    x = tabforest_stream(3, 7, "fresh-input").normal(size=(64, 5))
    raw_x = x.copy()
    for column, mapping in zip(realized.columns, realized.feature_maps, strict=True):
        quantile: Any = QuantileTransformer(n_quantiles=64)
        uniform = quantile.fit_transform(x[:, column, None])[:, 0]
        x[:, column] = np.argmax(uniform[:, None] <= np.asarray(mapping.cuts), axis=1)
    expected_scores = backend.predict(x)
    quantile = QuantileTransformer(n_quantiles=64)
    uniform = quantile.fit_transform(expected_scores[:, None])[:, 0]
    expected_y = np.argmax(uniform[:, None] <= np.asarray(realized.target_map.cuts), axis=1)
    np.testing.assert_array_equal(task.inputs.numpy(), x)
    np.testing.assert_array_equal(task.scores.numpy()[:, 0], expected_scores)
    np.testing.assert_array_equal(task.targets.numpy(), expected_y)
    assert not np.array_equal(backend.predict(raw_x), expected_scores)
    assert task.probabilities is None
    assert task.target_origin == "native-variable-v1"
    assert [i for i, f in enumerate(task.feature_schema) if f.kind == "categorical"] == sorted(
        realized.columns
    )
    assert len(realized.fit.function.outputs[0].trees) == 1
    assert task.episode().task_type == task.task_type


def test_archive_replay_never_refits_and_binds_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = small()
    task = p.generate_task(request, seed=4, task_id=2)
    record = json.loads(task.recipe_json)
    run = g.RunRequest(request, seed=4, count=1, start=2, max_seconds=60, max_bytes=16000000)
    assert record_matches(record, run, 2)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("archive replay refitted a backend")

    monkeypatch.setattr(DecisionTreeRegressor, "fit", forbidden)
    monkeypatch.setattr(QuantileTransformer, "fit", forbidden)
    reopened = p.recipe_from_dict(record["recipe"])
    replay = p.generate_task(reopened, seed=4, task_id=2)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)
    assert task.recipe_json == replay.recipe_json
    archive = tmp_path / "batch.zip"
    g.save_group(archive, [(2, task)], max_bytes=16000000)
    loaded = list(g.load_group(archive))
    assert len(loaded) == 1
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(reopened, seed=4, task_id=3)
    assert not record_matches(record, replace(run, seed=5), 2)


def test_source_shape_draw_order_exclusive_bounds_and_singleton_bypass() -> None:
    for categorical in (False, True):
        request = small(categorical_x=categorical, min_depth=2, max_depth=2)
        rng = np.random.default_rng(42)
        expected = np.random.default_rng(42)
        classes = int(expected.integers(2, 10))
        fraction = float(expected.uniform()) if categorical else 0.0
        cardinalities = tuple(int(expected.geometric(0.5)) + 1 for _ in range(int(fraction * 6)))
        shape = sample_tabforest_shape(request, rng)
        assert (shape.classes, shape.features, shape.depth, shape.cardinalities) == (
            classes,
            5,
            2,
            cardinalities,
        )
        assert shape.categorical_fraction == fraction
        np.testing.assert_array_equal(rng.random(8), expected.random(8))
    request = p.TabForestRecipe(
        rows=32, context_rows=16, min_features=3, max_features=7, min_depth=1, max_depth=5
    )
    shapes = [sample_tabforest_shape(request, np.random.default_rng(i)) for i in range(100)]
    assert {s.features for s in shapes} == {3, 4, 5, 6}
    assert {s.depth for s in shapes} == {1, 2, 3, 4}
    assert {s.classes for s in shapes} == set(range(2, 10))


def test_retained_map_and_fit_identity_tampering_rejected() -> None:
    record = json.loads(p.generate_task(small(), seed=3, task_id=7).recipe_json)["recipe"]
    for path in ("seed", "shape", "target_map"):
        bad = json.loads(json.dumps(record))
        if path == "seed":
            bad["seed"] = True
        elif path == "shape":
            bad["shape"]["features"] = 6
        else:
            bad["target_map"]["quantiles"] = [q + 1 for q in bad["target_map"]["quantiles"]]
        with pytest.raises(ValueError, match="identit|shape|batch map"):
            p.recipe_from_dict(bad)


def test_split_changes_only_episode_and_no_category_option() -> None:
    request = small(categorical_x=False, estimators=8)
    first = p.generate_task(request, seed=1, task_id=1)
    other = p.generate_task(replace(request, split=1, context_rows=24), seed=1, task_id=1)
    assert first.source_task_id == other.source_task_id
    assert first.episode_id != other.episode_id
    assert torch.equal(first.inputs, other.inputs)
    assert torch.equal(first.targets, other.targets)
    assert all(f.kind == "continuous" for f in first.feature_schema)
    decoded = p.recipe_from_dict(json.loads(first.recipe_json)["recipe"])
    assert isinstance(decoded, p.RealizedTabForestRecipe)
    assert decoded.columns == ()
    assert len(decoded.fit.function.outputs[0].trees) == 1
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(request)))) == request


def test_run_persists_and_resumes_dynamic_shapes(tmp_path: Path) -> None:
    request = g.RunRequest(
        p.TabForestRecipe(rows=32, context_rows=16, min_features=3, max_features=7, base_size=32),
        seed=34,
        count=3,
        max_seconds=60,
        max_bytes=16000000,
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 3
    assert result.failed == 0
    before = {p.name: p.read_bytes() for p in tmp_path.rglob("*.zip")}
    resumed = g.run_generation(request, tmp_path)
    assert resumed.attempted == 0
    assert {p.name: p.read_bytes() for p in tmp_path.rglob("*.zip")} == before


def test_admission_and_device_fail_before_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    request = small()

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("invalid request reached backend")

    monkeypatch.setattr(DecisionTreeRegressor, "fit", forbidden)
    with pytest.raises(ValueError, match="parameter limit"):
        replace(request, limits=p.CausalLimits(parameters=1))
    with pytest.raises(ValueError, match="CPU"):
        p.generate_task(request, seed=1, task_id=1, device="cuda")


def test_run_rejects_tight_caller_limits_and_changed_frozen_identity() -> None:
    request = small()
    with pytest.raises(p.GenerationResourceError, match="parameter limit"):
        g.RunRequest(request, 1, 1, 60, 16000000, causal_limits=p.CausalLimits(parameters=1))
    task = p.generate_task(request, seed=1, task_id=3)
    realized = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    with pytest.raises(ValueError, match="single retained identity"):
        g.RunRequest(realized, 1, 2, 60, 16000000, start=3)
    with pytest.raises(ValueError, match="single retained identity"):
        g.RunRequest(realized, 1, 1, 60, 16000000, start=4)
