"""Automatic source-shaped trees fit actual incoming populations transactionally."""

import importlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p


class Streams(TypedDict):
    architecture_rng: np.random.Generator
    parameter_rng: np.random.Generator
    target_rng: np.random.Generator
    backend_rng: np.random.Generator


def streams(seed: int = 28) -> Streams:
    return {
        "architecture_rng": np.random.default_rng(seed),
        "parameter_rng": np.random.default_rng(seed + 1),
        "target_rng": np.random.default_rng(seed + 2),
        "backend_rng": np.random.default_rng(seed + 3),
    }


def snapshots(rngs: Streams):
    return tuple(
        json.dumps(rng.bit_generator.state)
        for rng in (
            rngs["architecture_rng"],
            rngs["parameter_rng"],
            rngs["target_rng"],
            rngs["backend_rng"],
        )
    )


def task():
    return p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)


@pytest.mark.parametrize("seed", [1, 28])
@pytest.mark.parametrize(("kind", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 3)])
@pytest.mark.parametrize("presample", [False, True])
def test_source_geometry_noise_actual_batch_and_parameter_custody(
    seed: int, kind: Any, classes: int, presample: bool
):
    controls = replace(task(), task_type=kind, classes=classes)
    rngs = streams(seed)
    graph = p.sample_tabicl_population_tree_graph(
        controls,
        seed=47,
        task_id=59,
        pre_sample_noise_std=presample,
        **rngs,
    )
    assert graph.population == "batch-refit-reference"
    assert isinstance(graph.base, p.FunctionalCausalRecipe)
    oracle = np.random.default_rng(seed)
    depth, width = int(oracle.integers(1, 3)), int(oracle.integers(3, 10))
    outputs = classes if kind == "multiclass" else 1
    assert len(graph.base.nodes) == depth + 2
    assert graph.base.observed == ((0, 0), (0, 1))
    assert graph.base.target == tuple((depth + 1, i) for i in range(outputs))
    assert graph.base.nodes[1].noise_scale == (0.0,) * width
    for index in range(2, depth + 2):
        channels = width if index <= depth else outputs
        expected = (
            tuple(float(v) for v in np.abs(oracle.normal(0, 0.01, channels)))
            if presample
            else (0.01,) * channels
        )
        assert graph.base.nodes[index].noise_scale == expected
    assert rngs["architecture_rng"].random() == oracle.random()
    assert len(graph.parameter_samples) == len(graph.fits) == depth + 1
    sample = p.generate_task(graph, seed=47, task_id=59)
    np.testing.assert_array_equal(graph.fits[0].realization.inputs, sample.inputs)
    for (_, parameters), fit in zip(graph.parameter_samples, graph.fits, strict=True):
        assert fit.realization.plan == parameters.plan
        assert fit.realization.plan.rows == 16
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(graph)))) == graph


@pytest.mark.parametrize("population", ["support-only", "independent-ancestors"])
def test_alternative_populations_root_and_archive(population: str, tmp_path: Path):
    root = p.SourceRootBase(p.SourceRootLaw((p.SourceRootCoordinate("unit_uniform"),) * 2))
    graph = p.sample_tabicl_population_tree_graph(
        task(),
        population=population,
        seed=47,
        task_id=59,
        fit_rows=8 if population == "support-only" else 32,
        root=root,
        noise_std=0,
        **streams(1),
    )
    query_seed = 48 if population == "independent-ancestors" else 47
    generated = p.generate_task(graph, seed=query_seed, task_id=59)
    assert isinstance(graph.base, p.FunctionalCausalRecipe)
    assert graph.base.nodes[0].root == root
    first = graph.fits[0]
    assert np.all(np.asarray(first.realization.inputs) >= 0)
    assert np.all(np.asarray(first.realization.inputs) <= 1)
    if population == "support-only":
        assert first.row_ids == tuple(map(int, generated.context_indices))
        np.testing.assert_array_equal(
            first.realization.inputs, generated.inputs[generated.context_indices]
        )
    else:
        assert len(first.row_ids) == 32
        with pytest.raises(ValueError, match="identity"):
            p.generate_task(graph, seed=47, task_id=59)
    for left, right in zip(graph.fits, graph.fits[1:], strict=False):
        expected = p.evaluate_xgboost_vector(
            left.realization.function, np.asarray(left.realization.inputs)
        )
        np.testing.assert_array_equal(right.realization.inputs, expected)
    path = tmp_path / "population-tree.zip"
    g.save_group(path, [(59, generated)], max_bytes=8 * 1024**2)
    saved = next(g.load_group(path))
    assert p.validate_xgboost_population_task(saved, limits=p.CausalLimits()) == graph
    assert p.explain_generation(saved, [15, 0, 15])["signal_max_error"] == 0


def test_root_changes_actual_fits_without_changing_parameter_draws():
    gaussian = p.sample_tabicl_population_tree_graph(task(), seed=47, task_id=59, **streams(1))
    uniform = p.sample_tabicl_population_tree_graph(
        task(), seed=47, task_id=59, root=p.JointRootBase("uniform", 2), **streams(1)
    )
    assert gaussian.parameter_samples == uniform.parameter_samples
    assert gaussian.fits[0].realization.inputs != uniform.fits[0].realization.inputs


def test_late_failure_rolls_back_architecture_and_all_fit_streams(monkeypatch: pytest.MonkeyPatch):
    backend = importlib.import_module("xgboost")
    original = backend.train
    calls = 0

    def fail_second(*args: Any, **kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("late TabICL fit failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, "train", fail_second)
    rngs = streams(1)
    before = snapshots(rngs)
    with pytest.raises(RuntimeError, match="late TabICL"):
        p.sample_tabicl_population_tree_graph(task(), seed=47, task_id=59, **rngs)
    assert calls == 2
    assert snapshots(rngs) == before


@pytest.mark.parametrize(
    "options",
    [
        {"population": "unknown"},
        {"fit_rows": 8},
        {"population": "independent-ancestors", "fit_rows": 8},
        {"seed": True},
        {"noise_std": -1},
        {"root": p.JointRootBase("uniform", 3)},
        {"limits": p.CausalLimits(node_channels=1)},
    ],
)
def test_invalid_controls_and_admission_preserve_all_streams(options: dict[str, Any]):
    rngs = streams()
    before = snapshots(rngs)
    controls: dict[str, Any] = {"seed": 47, "task_id": 59, **options}
    with pytest.raises(ValueError, match="TabICL|limit|channel"):
        p.sample_tabicl_population_tree_graph(task(), **controls, **rngs)
    assert snapshots(rngs) == before


def test_single_row_support_and_oversized_batch_bounds():
    graph = p.sample_tabicl_population_tree_graph(
        replace(task(), context_rows=1),
        population="support-only",
        seed=47,
        task_id=59,
        **streams(1),
    )
    assert all(f.realization.plan.rows == 1 for f in graph.fits)
    generated = p.generate_task(graph, seed=47, task_id=59)
    np.testing.assert_array_equal(
        graph.fits[0].realization.inputs, generated.inputs[generated.context_indices]
    )
    rngs = streams()
    before = snapshots(rngs)
    with pytest.raises(ValueError, match="1..1024"):
        p.sample_tabicl_population_tree_graph(
            replace(task(), rows=1025), seed=47, task_id=59, **rngs
        )
    assert snapshots(rngs) == before
