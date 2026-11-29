"""Literal probability pooling, stochastic leaves and complete standalone task custody."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def recipe(family: str = "dirichlet", emission: str = "sample", lifecycle: str = "frozen-function"):
    plan = p.RecursiveForestPlan(
        estimators=2,
        max_depth=2,
        leaf_scale=(0.0,),
        source="r0-extension-v1",
        lifecycle=lifecycle,
        populations=16 if lifecycle == "fresh-forest-per-row" else 1,
    )
    base = p.DirectForestRecipe(plan=plan, rows=16, context_rows=8)
    prior = g.ProbabilityLeafPrior(
        3, family, (0.0, 1.0, -1.0) if family == "logistic-normal" else (0.2, 0.3, 0.5)
    )
    return g.ProbabilityForestRecipe(base, prior, emission=emission)


def test_pooling_has_distinct_literal_mean_geometric_and_vote():
    values = np.array([[[0.8, 0.2], [0.4, 0.6]]], dtype=np.float64)
    np.testing.assert_allclose(
        g.pool_leaf_probabilities(values, (1.0, 3.0), "probability-mean"),
        [[0.5, 0.5]],
        rtol=0,
        atol=1e-15,
    )
    geometric = np.power(values[0, 0], 0.25) * np.power(values[0, 1], 0.75)
    geometric /= geometric.sum()
    np.testing.assert_allclose(
        g.pool_leaf_probabilities(values, (1.0, 3.0), "log-probability-mean"),
        geometric[None],
        rtol=1e-14,
    )
    np.testing.assert_array_equal(
        g.pool_leaf_probabilities(values, (1.0, 3.0), "hard-vote"), [[0.25, 0.75]]
    )
    zeros = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    with pytest.raises(ValueError, match="empty common support"):
        g.pool_leaf_probabilities(zeros, (1.0, 1.0), "log-probability-mean")
    np.testing.assert_array_equal(
        g.pool_leaf_probabilities(zeros, (1.0, 0.0), "log-probability-mean"), [[1.0, 0.0]]
    )


@pytest.mark.parametrize("family", ["dirichlet", "logistic-normal", "fixed", "one-hot"])
@pytest.mark.parametrize("emission", ["sample", "argmax"])
def test_probability_leaf_task_and_archive(family: str, emission: str, tmp_path: Path):
    specification = recipe(family, emission)
    task = p.generate_task(specification, seed=9, task_id=3)
    assert task.probabilities is not None
    torch.testing.assert_close(
        task.probabilities.sum(1), torch.ones(16, dtype=torch.float64), rtol=0, atol=1e-14
    )
    if emission == "argmax":
        assert torch.equal(task.targets, task.probabilities.argmax(1))
    else:
        uniforms = json.loads(task.mechanism_json)["emission_draws"][0]["values"]
        expected = [
            int(cast(Any, np.searchsorted(np.cumsum(row), uniform, side="right")))
            for row, uniform in zip(task.probabilities.numpy(), uniforms, strict=True)
        ]
        np.testing.assert_array_equal(task.targets.numpy(), expected)
    if family == "fixed":
        torch.testing.assert_close(
            task.probabilities,
            torch.tensor([[0.2, 0.3, 0.5]] * 16, dtype=torch.float64),
            rtol=0,
            atol=1e-15,
        )
    path = tmp_path / "tasks.zip"
    g.save_group(path, [(3, task)], max_bytes=16_000_000)
    loaded = next(g.load_group(path))
    assert loaded.recipe_json == task.recipe_json
    decoded = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert decoded == specification
    with pytest.raises(ValueError, match="source replay"):
        replace(loaded, targets=(loaded.targets + 1) % 3)


def test_row_owned_forests_and_guarded_resume(tmp_path: Path):
    specification = recipe(lifecycle="fresh-forest-per-row")
    request = g.RunRequest(
        specification, seed=7, count=2, group_size=1, max_seconds=60, max_bytes=32_000_000
    )
    assert g.request_from_dict(asdict(request)) == request
    first = g.run_guarded(request, tmp_path)
    assert first.returncode == 0, first.stderr
    again = g.run_guarded(request, tmp_path)
    assert again.returncode == 0, again.stderr
    assert again.summary is not None
    assert again.summary["generated"] == 0
    plan = g.CoveragePlan((g.CoverageStratum("probability", replace(request, count=1)),), 2)
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()


@pytest.mark.parametrize("family", ["dirichlet", "logistic-normal", "one-hot"])
@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
def test_leaf_draws_match_independent_numpy(family: str, engine: type[np.random.BitGenerator]):
    from r0.modules.priors.lib.probability_forest import probability_forest_values

    plan = p.RecursiveForestPlan(
        estimators=1, min_depth=0, max_depth=0, leaf_scale=(0.0,), source="r0-extension-v1"
    )
    structure = p.sample_recursive_forest(plan, rng=np.random.default_rng(4))
    prior = recipe(family).leaves
    rng = np.random.Generator(engine(7))
    reference = np.random.Generator(engine(7))
    result, _ = probability_forest_values(
        structure,
        np.zeros((16, 2), dtype=np.float64),
        prior,
        rng=rng,
        weights=(1.0,),
        reduction="probability-mean",
        limits=p.CausalLimits(),
        raw_limits=p.RawDrawLimits(),
    )
    if family == "dirichlet":
        raw = reference.gamma(prior.parameters, size=(3,))
    elif family == "logistic-normal":
        logits = np.asarray(prior.parameters) + reference.normal(size=(3,))
        raw = np.exp(logits - logits.max())
    else:
        index = reference.choice(3, size=(1,), p=prior.parameters)[0]
        raw = np.eye(3)[index]
    expected = raw / raw.sum()
    np.testing.assert_allclose(result, np.tile(expected, (16, 1)), rtol=0, atol=1e-15)
    assert json.dumps(rng.bit_generator.state, default=lambda v: v.tolist()) == json.dumps(
        reference.bit_generator.state, default=lambda v: v.tolist()
    )


def test_exact_zero_classes_and_absent_classes_are_retained():
    specification = replace(
        recipe("fixed"), leaves=g.ProbabilityLeafPrior(3, "fixed", (0.0, 1.0, 0.0))
    )
    task = p.generate_task(specification, seed=19, task_id=5)
    assert task.classes == ("0", "1", "2")
    assert bool(torch.all(task.targets == 1))
    assert task.probabilities is not None
    assert bool(torch.all(task.probabilities[:, (0, 2)] == 0))
    with pytest.raises(ValueError, match="independent-source"):
        g.CoveragePlan(
            (
                g.CoverageStratum(
                    "fixed",
                    g.RunRequest(
                        specification, seed=19, count=1, max_seconds=30, max_bytes=8_000_000
                    ),
                ),
            ),
            1,
        )


def test_probability_forest_composes_with_observation():
    source = p.generate_task(recipe(), seed=13, task_id=2)
    observation = g.ObservationRequest(p.MissingnessPlan("mcar", (0,), probability=0.2))
    observed = observation.apply(source, p.CausalLimits())
    restored = p.restore_observation_source(observed)
    assert restored.recipe_json == source.recipe_json
    torch.testing.assert_close(restored.probabilities, source.probabilities, rtol=0, atol=0)


def test_headless_trace_reconstructs_original_row_probabilities():
    task = p.generate_task(recipe(), seed=23, task_id=7)
    graph = p.explain_generation(task, [15, 0, 15], column_start=1)
    assert graph["rows"] == [15, 0, 15]
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert task.probabilities is not None
    np.testing.assert_array_equal(
        nodes["probabilities"]["values"], task.probabilities[[15, 0, 15], 1:].numpy()
    )
    assert (
        nodes["probability-tree-0"]["parameters"]["paths"][0]
        == nodes["probability-tree-0"]["parameters"]["paths"][2]
    )
    assert all(parent in nodes for node in nodes.values() for parent in node["parents"])


def test_empty_geometric_support_rolls_back_leaf_rng():
    from r0.modules.priors.lib.probability_forest import probability_forest_values

    plan = p.RecursiveForestPlan(
        estimators=2, min_depth=0, max_depth=0, leaf_scale=(0.0,), source="r0-extension-v1"
    )
    structure = p.sample_recursive_forest(plan, rng=np.random.default_rng(4))
    rng = np.random.default_rng(0)  # Literal categorical draws are class 1, then class 0.
    before = json.dumps(rng.bit_generator.state)
    with pytest.raises(ValueError, match="empty common support"):
        probability_forest_values(
            structure,
            np.zeros((16, 2), dtype=np.float64),
            g.ProbabilityLeafPrior(2, "one-hot", (0.5, 0.5)),
            rng=rng,
            weights=(1.0, 1.0),
            reduction="log-probability-mean",
            limits=p.CausalLimits(),
            raw_limits=p.RawDrawLimits(),
        )
    assert json.dumps(rng.bit_generator.state) == before


def test_context_split_changes_episode_only():
    original = recipe()
    changed = replace(original, structure=replace(original.structure, context_rows=7, split=2))
    first = p.generate_task(original, seed=13, task_id=4)
    second = p.generate_task(changed, seed=13, task_id=4)
    assert first.source_task_id == second.source_task_id
    assert first.episode_id != second.episode_id
    torch.testing.assert_close(first.targets, second.targets, rtol=0, atol=0)
    torch.testing.assert_close(first.probabilities, second.probabilities, rtol=0, atol=0)


@pytest.mark.parametrize("classes", [2, 32, 100])
def test_declared_class_range(classes: int):
    specification = recipe()
    specification = replace(
        specification, leaves=g.ProbabilityLeafPrior(classes, "dirichlet", (1.0,) * classes)
    )
    task = p.generate_task(specification, seed=37, task_id=9)
    assert task.probabilities is not None
    assert task.probabilities.shape == (16, classes)
    assert len(task.classes) == classes
    assert bool(torch.all((task.targets >= 0) & (task.targets < classes)))


def test_positive_underflowed_weight_keeps_geometric_support_constraint():
    values = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float64)
    with pytest.raises(ValueError, match="empty common support"):
        g.pool_leaf_probabilities(values, (1e-320, 1e308), "log-probability-mean")
