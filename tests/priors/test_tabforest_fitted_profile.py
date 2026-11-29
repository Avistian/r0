"""The source square-root split search stays separate from legacy DT defaults."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.tree import DecisionTreeRegressor  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.fitted_backend_contract import fitted_backend_contract
from r0.modules.priors.lib.fitted_tree_evaluation import evaluate_fitted_tree


def test_sqrt_profile_matches_backend_and_keeps_single_tree() -> None:
    plan = p.FittedTreePlan(
        version="tabforest-sqrt-fitted-tree-plan-v1",
        rows=1000,
        input_width=9,
        depth=25,
        splitter="best",
        estimators=7,
    )
    fit = p.fit_fitted_tree(
        plan,
        input_rng=np.random.default_rng(1),
        target_rng=np.random.default_rng(2),
        backend_rng=np.random.default_rng(3),
    )
    settings = json.loads(fit.backend_parameters[0])
    assert settings["max_features"] == "sqrt"
    assert len(fit.function.outputs[0].trees) == 1
    model: Any = DecisionTreeRegressor(**settings)
    model.fit(np.asarray(fit.inputs), np.asarray(fit.targets)[:, 0])
    inputs = np.random.default_rng(4).normal(size=(64, 9))
    actual = evaluate_fitted_tree(fit.function, torch.tensor(inputs, dtype=torch.float64))
    np.testing.assert_array_equal(actual.numpy()[:, 0], model.predict(inputs))
    assert "max_features" not in fitted_backend_contract(
        replace(plan, version="independent-fitted-tree-plan-v1"), 0
    )
    tampered = dict(settings, max_features=1.0)
    with pytest.raises(ValueError, match="backend parameters"):
        replace(fit, backend_parameters=(json.dumps(tampered),))


@pytest.mark.parametrize(
    "fields", [{"family": "rf"}, {"task": "classification"}, {"splitter": "random"}]
)
def test_source_profile_rejects_conflicting_backend_controls(fields: dict[str, Any]) -> None:
    controls: dict[str, Any] = {
        "version": "tabforest-sqrt-fitted-tree-plan-v1",
        "splitter": "best",
        **fields,
    }
    with pytest.raises(ValueError, match="square-root"):
        p.FittedTreePlan(**controls)


def test_source_profile_graph_archive_replay(tmp_path: Path) -> None:
    task = p.LinearRecipe(
        rows=32, context_rows=16, features=4, signal_features=4, active_features=4
    )
    identity = tuple(tuple(float(i == j) for j in range(4)) for i in range(4))
    skeleton = p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(identity), root=p.JointRootBase("gaussian", 4)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0,) * 4,))),
        ),
        tuple((0, j) for j in range(4)),
        ((1, 0),),
    )
    plan = p.FittedTreePlan(
        version="tabforest-sqrt-fitted-tree-plan-v1",
        input_width=4,
        rows=64,
        depth=12,
        splitter="best",
    )
    recipe = p.sample_fitted_graph(
        skeleton,
        ((1, plan),),
        prefix_rng=np.random.default_rng(10),
        input_rng=np.random.default_rng(11),
        target_rng=np.random.default_rng(12),
        backend_rng=np.random.default_rng(13),
    )
    reopened = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert reopened == recipe
    generated = p.generate_task(reopened, seed=3, task_id=8)
    archive = tmp_path / "source-tree.zip"
    g.save_group(archive, [(8, generated)], max_bytes=16_000_000)
    loaded = list(g.load_group(archive))
    assert len(loaded) == 1
    assert g.task_content_signature(loaded[0]) == g.task_content_signature(generated)
