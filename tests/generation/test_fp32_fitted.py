"""Public Mitra family generation and replay at explicit FP32 precision."""

import json
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.tree import DecisionTreeRegressor  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType


@pytest.mark.parametrize("family", ["dt", "extra_trees", "rf", "gbdt"])
@pytest.mark.parametrize(("kind", "classes"), [("regression", 0), ("multiclass", 3)])
def test_fp32_fitted_generation(family: str, kind: TaskType, classes: int) -> None:
    request = g.dataset_family_request(
        task=p.LinearRecipe(version="linear-fp32-v1", task_type=kind, classes=classes),
        shape=p.TabICLShapeOptions(
            min_features=4, max_features=4, max_seq_len=32, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=g.dataset_family_components()[f"fitted-tree/{family}"]["mechanism"],
        seed=3,
        count=1,
    )
    task = g.generate_requested_task(request, 0).task
    assert task.inputs.dtype == task.scores.dtype == torch.float32
    assert task.targets.dtype == (torch.long if classes else torch.float32)
    population = json.loads(task.recipe_json)["recipe"]["population"]
    fit = population["fit"]
    assert fit["plan"]["family"] == family
    assert fit["plan"]["version"] == "population-tree-fp32-v1"
    assert torch.equal(
        torch.tensor(population["predictions"], dtype=torch.float64), task.scores.double()
    )
    assert fit["function"]["traversal"] == "finite-float32-leq-float32-v1"
    for record in fit["raw_draws"] + population["raw_draws"]:
        assert record["dtype"] in ("<f4", "<i8")
    restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    replay = p.generate_task(restored, seed=3, task_id=0)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.scores, replay.scores)
    assert torch.equal(task.targets, replay.targets)
    assert g.explain_requested_task(request, task, [0])["nodes"]


def test_fp32_frozen_thresholds_keep_sklearn_routes() -> None:
    recipe = p.MitraRecipe(
        plan=p.PopulationTreePlan(version="population-tree-fp32-v1", input_width=4),
        mixed=p.MixedFitPopulation(categorical_fraction=(0.4, 0.4), probabilities="dirichlet-r0"),
    )
    task = p.generate_task(recipe, seed=3, task_id=0)
    restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert isinstance(restored, p.RealizedMitraRecipe)
    fit = restored.population.fit
    model: Any = DecisionTreeRegressor(**json.loads(fit.backend_parameters[0]))
    model.fit(
        np.asarray(fit.inputs, dtype=np.float32), np.asarray(fit.targets, dtype=np.float32)[:, 0]
    )
    original = model.tree_.threshold
    exported = np.asarray(fit.function.outputs[0].trees[0].thresholds, dtype=np.float32)
    # The last FP32 point below the sklearn boundary goes left, its successor right.
    assert (exported <= original).all()
    assert (np.nextafter(exported, np.float32(np.inf)) > original).all()
    prediction = model.predict(task.inputs.numpy())
    np.testing.assert_array_equal(prediction.astype(np.float32), task.targets.numpy())
