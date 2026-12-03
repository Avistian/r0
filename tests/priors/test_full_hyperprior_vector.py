"""Versioned whole-function redraws preserve vector equations and public delivery."""

from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import priors as p

V2 = "full-hyperprior-intervention-r0-v2"


def vector_graph():
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, active_features=2, signal_features=2)
    return p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode(
                (),
                p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))),
                p.JointRootBase("gaussian", 2),
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((-1.0, 2.0),))),
        ),
        ((0, 0), (0, 1)),
        ((1, 0),),
    )


def test_vector_redraw_preserves_width_and_literal_descendant():
    base = vector_graph()
    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    recipe = p.sample_full_hyperprior_intervention(base, (prior,), seed=3, version=V2)
    assert recipe.version == V2
    assert recipe.selected == (0,)
    assert recipe.realizations[0].function.output_width == 2
    assert recipe.runtime.effective_runtime().nodes[1] == base.nodes[1]
    task = p.generate_task(recipe, seed=11, task_id=13)
    torch.testing.assert_close(task.targets, -task.inputs[:, 0] + 2 * task.inputs[:, 1])
    reopened = p.generate_task(p.recipe_from_dict(asdict(recipe)), seed=11, task_id=13)
    assert task.recipe_json == reopened.recipe_json
    assert torch.equal(task.inputs, reopened.inputs)
    assert p.explain_generation(task, [0, 4])["selected_nodes"] == (0,)


def test_vector_redraw_keeps_pipeline_stages_and_node_importance():
    from dataclasses import replace

    base = vector_graph()
    pipe = p.CausalNodePipeline(
        2,
        stages=(p.CausalActivation("tanh"),),
        node_importance=3.0,
    )
    base = replace(base, nodes=(replace(base.nodes[0], pipeline=pipe), base.nodes[1]))
    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    recipe = p.sample_full_hyperprior_intervention(base, (prior,), seed=3, version=V2)
    runtime = recipe.runtime.effective_runtime()
    assert isinstance(runtime, p.FunctionalCausalRecipe)
    assert runtime.nodes[0].pipeline == pipe
    task = p.generate_task(recipe, seed=11, task_id=13)
    # Both observed values and descendants consume the importance-scaled tanh state.
    torch.testing.assert_close(task.targets, -task.inputs[:, 0] + 2 * task.inputs[:, 1])
    assert torch.all(task.inputs.abs() <= 3)
    assert p.recipe_from_dict(asdict(recipe)) == recipe


def test_multiclass_targets_on_distinct_nodes_are_all_protected():
    from dataclasses import replace

    base = vector_graph()
    base = replace(
        base,
        task=replace(base.task, task_type="multiclass", classes=3),
        nodes=(
            base.nodes[0],
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0, 0.0),))),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((0.0, 1.0),))),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((-1.0, -1.0),))),
        ),
        target=((1, 0), (2, 0), (3, 0)),
    )
    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    recipe = p.sample_full_hyperprior_intervention(base, (prior,), seed=3, version=V2)
    assert recipe.selected == (0,)
    assert recipe.runtime.effective_runtime().nodes[1:] == base.nodes[1:]
    task = p.generate_task(recipe, seed=11, task_id=13)
    x, y = task.inputs.T
    torch.testing.assert_close(task.scores, torch.stack((x, y, -x - y), dim=1))
    assert p.recipe_from_dict(asdict(recipe)) == recipe


def test_fresh_vector_constructor_saved_online_and_resume(tmp_path: Path):
    import json
    from dataclasses import replace

    from r0.modules import generation as g

    base = vector_graph()
    base = replace(
        base, nodes=(replace(base.nodes[0], pipeline=p.CausalNodePipeline(2)), base.nodes[1])
    )
    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    construction = g.GraphConstruction(
        json.dumps(
            {
                "topology": "full-hyperprior-intervention",
                "base": asdict(base),
                "priors": [asdict(prior)],
                "calibration_rows": 16,
                "version": V2,
            }
        ),
        31,
    )
    request = g.RunRequest(
        base.task, seed=41, count=2, max_seconds=60, max_bytes=8_000_000, construction=construction
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 2
    assert result.failed == 0
    saved = [task for path in sorted(tmp_path.rglob("*.zip")) for task in g.load_group(path)]
    assert len(saved) == 2
    assert saved[0].source_task_id != saved[1].source_task_id
    with g.OnlineDatasetStream(request) as stream:
        for item, expected in zip(stream, saved, strict=True):
            assert item.task.recipe_json == expected.recipe_json
            assert torch.equal(item.task.inputs, expected.inputs)
            torch.testing.assert_close(
                item.task.targets, -item.task.inputs[:, 0] + 2 * item.task.inputs[:, 1]
            )
            p.explain_generation(item.task, [0])
            stream.acknowledge(item.task_id, used_for_training=False)
    assert g.run_generation(request, tmp_path).attempted == 0


def test_legacy_version_refuses_generalized_shapes_and_unknown_versions():
    import pytest

    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    for version in ("full-hyperprior-intervention-r0-v1", "unknown"):
        with pytest.raises(ValueError, match="version|scalar"):
            p.sample_full_hyperprior_intervention(vector_graph(), (prior,), seed=3, version=version)
    recipe = p.sample_full_hyperprior_intervention(vector_graph(), (prior,), seed=3, version=V2)
    forged = asdict(recipe)
    forged["version"] = "full-hyperprior-intervention-r0-v1"
    with pytest.raises(ValueError, match="scalar"):
        p.recipe_from_dict(forged)
