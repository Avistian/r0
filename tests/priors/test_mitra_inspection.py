"""Mitra saved-task inspection uses frozen estimators and verifies emitted rows."""

import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def task_for(family: str = "dt", classes: int = 0):
    return p.generate_task(
        p.MitraRecipe(
            p.PopulationTreePlan(
                family=family,
                task="classification" if classes else "regression",
                classes=classes or 2,
                rows=32,
                input_width=3,
                estimators=2,
            ),
            p.MixedFitPopulation(categorical_fraction=(0.0, 0.0)),
            rows=16,
            context_rows=8,
        ),
        seed=23,
        task_id=4,
    )


@pytest.mark.parametrize("family", ["dt", "rf", "extra_trees", "gbdt"])
@pytest.mark.parametrize("classes", [0, 2, 3])
def test_saved_mitra_inspection_never_fits(
    family: str, classes: int, monkeypatch: pytest.MonkeyPatch
):
    task = task_for(family, classes)

    def forbidden(*args: Any, **kwargs: Any):
        pytest.fail("inspection attempted backend fitting")

    for module, names in [
        ("sklearn.tree", ["DecisionTreeClassifier", "DecisionTreeRegressor"]),
        (
            "sklearn.ensemble",
            [
                "RandomForestClassifier",
                "RandomForestRegressor",
                "ExtraTreesClassifier",
                "ExtraTreesRegressor",
                "GradientBoostingClassifier",
                "GradientBoostingRegressor",
            ],
        ),
    ]:
        for name in names:
            monkeypatch.setattr(getattr(import_module(module), name), "fit", forbidden)
    graph = p.explain_generation(task, [0, 7, 15], column_start=1)
    assert graph["kind"] == "mitra"
    assert graph["target_max_error"] == 0
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert torch.equal(
        torch.tensor(nodes["inputs"]["values"], dtype=torch.float64), task.inputs[[0, 7, 15], 1:]
    )
    assert torch.equal(
        torch.tensor(nodes["target"]["values"], dtype=task.targets.dtype),
        task.targets[[0, 7, 15]].reshape(-1, 1),
    )
    assert "backend-scores" in nodes
    assert task.probabilities is None


@pytest.mark.parametrize("field", ["inputs", "targets", "scores", "context_indices"])
def test_mitra_inspection_rejects_mutated_table(field: str):
    task = task_for()
    value = getattr(task, field).clone()
    value[0] += 1
    with pytest.raises(ValueError, match="differs"):
        p.explain_generation(replace(task, **{field: value}), [15])


def test_mitra_inspection_rejects_metadata_and_component():
    task = task_for()
    card = json.loads(task.mechanism_json)
    card["rng_policy"] = "changed"
    with pytest.raises(ValueError, match="differs"):
        p.explain_generation(replace(task, mechanism_json=json.dumps(card)), [0])
    with pytest.raises(ValueError, match="composite"):
        p.explain_generation(task, [0], component=0)
    with pytest.raises(ValueError, match="row index"):
        p.explain_generation(task, [16])
    assert torch.equal(task.inputs, task_for().inputs)


def test_mitra_inspection_after_archive_reload(tmp_path: Path):
    task = task_for("rf", 3)
    archive = tmp_path / "saved.zip"
    g.save_group(archive, [(4, task)], max_bytes=16000000)
    loaded = list(g.load_group(archive))[0]
    assert p.explain_generation(loaded, [1, 9]) == p.explain_generation(task, [1, 9])
