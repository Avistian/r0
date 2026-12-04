"""The retained compatibility verifier must detect incorrect emitted predictions."""

import importlib.util
from pathlib import Path

import pytest
import torch

from r0.modules import priors as p

HERE = Path(__file__).resolve().parents[1] / "scripts" / "verify_tree_compatibility"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_oracle_rejects_wrong_predictions(monkeypatch: pytest.MonkeyPatch):
    cases, oracle = load("cases"), load("oracle")
    source, pool, plans, sampling = cases.build("dt", "regression", "mixed-coded", "full")
    graph = p.fit_shared_population_graph(source, pool, plans, resampling=sampling, seed=19)
    assert oracle.compare(graph.fits[0])["passed"]
    original = p.evaluate_frozen_function

    def incorrect(function: p.FrozenFittedTreeFunction, inputs: torch.Tensor) -> torch.Tensor:
        return original(function, inputs) + 1

    monkeypatch.setattr(p, "evaluate_frozen_function", incorrect)
    result = oracle.compare(graph.fits[0])
    assert not result["passed"]
    assert result["max_prediction_error"] > 0.9


def test_saved_recipe_replays_when_backend_fitting_is_disabled():
    cases, oracle = load("cases"), load("oracle")
    source, pool, plans, sampling = cases.build(
        "xgboost", "binary", "mixed-coded", "shared-bootstrap"
    )
    graph = p.fit_shared_population_graph(source, pool, plans, resampling=sampling, seed=19)
    before = p.generate_task(graph, seed=31, task_id=29)
    with oracle.fitting_disabled():
        after = p.generate_task(graph, seed=31, task_id=29)
    assert torch.equal(before.inputs, after.inputs)
    assert torch.equal(before.targets, after.targets)
