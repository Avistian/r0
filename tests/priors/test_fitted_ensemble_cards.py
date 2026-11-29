"""Hand-derived fitted-ensemble cards: probability averaging, hard votes and boosting stages."""

import json
import math
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation import load_group, save_group

CARDS = sorted((Path(__file__).parents[1] / "fixtures" / "tree_extremes" / "fitted").glob("*.json"))


def card(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def tables(data: dict[str, Any]) -> tuple[p.FittedSplitTable, ...]:
    return tuple(
        p.FittedSplitTable(
            tuple(t["features"]),
            tuple(t["thresholds"]),
            tuple(t["left"]),
            tuple(t["right"]),
            tuple(tuple(v) for v in t["values"]),
        )
        for t in data["trees"]
    )


def output(data: dict[str, Any], combiner: str) -> p.FittedTreeOutput:
    if combiner.startswith("boost_"):
        return p.FittedTreeOutput(
            tables(data),
            combiner,
            tuple(data["classes"]),
            tuple(data["initial"]),
            data["learning_rate"],
        )
    return p.FittedTreeOutput(tables(data), combiner, tuple(data["classes"]))


def function(data: dict[str, Any]) -> p.FrozenFittedTreeFunction:
    return p.FrozenFittedTreeFunction(
        data["input_width"], tuple(output(data, c) for c in data["combiners"])
    )


def walk(tree: dict[str, Any], row: list[float]) -> int:
    node = 0
    while tree["features"][node] != -2:
        feature: int = tree["features"][node]
        value = float(np.float32(row[feature]))
        go_left = value <= tree["thresholds"][node]
        node = tree["left"][node] if go_left else tree["right"][node]
    return node


@pytest.mark.parametrize("path", CARDS, ids=[c.stem for c in CARDS])
def test_independent_walk_reaches_hand_derived_leaves(path: Path):
    data = card(path)
    leaves = [[walk(t, row) for t in data["trees"]] for row in data["probes"]]
    assert leaves == data["expected_leaves"]


@pytest.mark.parametrize("path", CARDS, ids=[c.stem for c in CARDS])
def test_scores_and_labels_match_hand_derivation(path: Path):
    data = card(path)
    x = torch.tensor(data["probes"], dtype=torch.float64)
    restored = p.frozen_function_from_dict(json.loads(json.dumps(asdict(function(data)))))
    assert isinstance(restored, p.FrozenFittedTreeFunction)
    assert restored == function(data)
    labels = p.evaluate_frozen_function(restored, x).numpy()
    scores = p.inspect_fitted_tree_scores(restored, x)
    for column, combiner in enumerate(data["combiners"]):
        assert labels[:, column].tolist() == data["expected_labels"][combiner]
        if combiner in data.get("expected_scores", {}):
            np.testing.assert_allclose(
                scores[column].numpy(), data["expected_scores"][combiner], rtol=1e-15, atol=0
            )
        for i in range(len(x)):
            assert (
                p.evaluate_frozen_function(restored, x[i : i + 1])[0, column] == labels[i, column]
            )
        np.testing.assert_array_equal(
            p.evaluate_frozen_function(restored, x.flip(0))[:, column].numpy(),
            labels[::-1, column],
        )


def test_averaged_probabilities_and_votes_are_exact_rationals():
    data = card(CARDS[0].with_name("probability-vs-vote.json"))
    trees, classes = data["trees"], len(data["classes"])
    for row, leaves in enumerate(data["expected_leaves"]):
        members = [t["values"][leaf] for t, leaf in zip(trees, leaves, strict=True)]
        mean = [sum(Fraction(m[k]) for m in members) / len(members) for k in range(classes)]
        votes = [max(range(classes), key=lambda k, m=m: (m[k], -k)) for m in members]
        vote = [Fraction(votes.count(k), len(votes)) for k in range(classes)]
        assert mean == [Fraction(v) for v in data["expected_scores"]["probability_mean"][row]]
        assert vote == [Fraction(v) for v in data["expected_scores"]["majority"][row]]


def test_standalone_pooling_matches_the_fitted_counterexample():
    data = card(CARDS[0].with_name("probability-vs-vote.json"))
    members = np.array(
        [
            [t["values"][leaf] for t, leaf in zip(data["trees"], leaves, strict=True)]
            for leaves in data["expected_leaves"]
        ],
        dtype=np.float64,
    )
    weights = (1.0,) * len(data["trees"])
    for reduction, combiner in (
        ("probability-mean", "probability_mean"),
        ("hard-vote", "majority"),
    ):
        pooled = g.pool_leaf_probabilities(members, weights, reduction)
        np.testing.assert_array_equal(pooled, data["expected_scores"][combiner])
    geometric = g.pool_leaf_probabilities(members, weights, "log-probability-mean")
    np.testing.assert_allclose(geometric, data["expected_log_probability_mean"], rtol=1e-15)
    assert geometric.argmax(axis=1).tolist() == data["expected_labels"]["probability_mean"]


def stage_contributions(data: dict[str, Any], x: torch.Tensor) -> np.ndarray:
    """Rows x trees x score columns, each from a one-tree, zero-initial boosted output."""
    width = len(data["initial"])
    result = np.zeros((len(x), len(data["trees"]), width))
    for index, tree in enumerate(tables(data)):
        single = p.FittedTreeOutput((tree,), "boost_identity", (), (0.0,), data["learning_rate"])
        scores = p.inspect_fitted_tree_scores(
            p.FrozenFittedTreeFunction(data["input_width"], (single,)), x
        )[0]
        result[:, index, index % width] = scores[:, 0].numpy()
    return result


BOOSTED = [c for c in CARDS if "expected_margins" in card(c)]


@pytest.mark.parametrize("path", BOOSTED, ids=[c.stem for c in BOOSTED])
def test_boosted_prediction_is_initial_score_plus_stage_contributions(path: Path):
    data = card(path)
    x = torch.tensor(data["probes"], dtype=torch.float64)
    contributions = stage_contributions(data, x)
    np.testing.assert_array_equal(contributions, data["expected_contributions"])
    rate = Fraction(data["learning_rate"])
    width = len(data["initial"])
    for row, leaves in enumerate(data["expected_leaves"]):
        exact = [Fraction(v) for v in data["initial"]]
        for index, (tree, leaf) in enumerate(zip(data["trees"], leaves, strict=True)):
            exact[index % width] += rate * Fraction(tree["values"][leaf][0])
        assert exact == [Fraction(v) for v in data["expected_margins"][row]]
    margins = np.array(data["initial"]) + contributions.sum(axis=1)
    np.testing.assert_array_equal(margins, data["expected_margins"])
    per_class = tuple(
        p.FittedTreeOutput(
            tables(data)[k::width],
            "boost_identity",
            (),
            (data["initial"][k],),
            data["learning_rate"],
        )
        for k in range(width)
    )
    identity = p.FrozenFittedTreeFunction(data["input_width"], per_class)
    np.testing.assert_array_equal(
        p.evaluate_frozen_function(identity, x).numpy(), data["expected_margins"]
    )
    probabilities = p.inspect_fitted_tree_scores(function(data), x)[0].numpy()
    for row, margin in enumerate(data["expected_margins"]):
        if width == 1:
            positive = 1 / (1 + math.exp(-margin[0]))
            expected = [1 - positive, positive]
        else:
            top = max(margin)
            total = math.fsum(math.exp(m - top) for m in margin)
            expected = [math.exp(m - top) / total for m in margin]
        np.testing.assert_allclose(probabilities[row], expected, rtol=1e-15, atol=0)
        label = data["classes"][max(range(len(expected)), key=lambda k: (expected[k], -k))]
        assert label == data["expected_labels"][data["combiners"][0]][row]


def test_averaging_boosting_stages_is_not_boosting():
    data = card(CARDS[0].with_name("boosting-sigmoid.json"))
    x = torch.tensor(data["probes"], dtype=torch.float64)
    averaged = p.FrozenFittedTreeFunction(
        data["input_width"], (p.FittedTreeOutput(tables(data), "mean"),)
    )
    mean = p.evaluate_frozen_function(averaged, x).numpy()
    np.testing.assert_array_equal(mean, data["expected_stage_mean"])
    assert (mean != np.array(data["expected_margins"])).any()


def recipe(data: dict[str, Any]) -> p.FunctionalCausalRecipe:
    width = data["input_width"]
    identity = tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(identity), p.JointRootBase("gaussian", width)
    )
    return p.FunctionalCausalRecipe(
        p.LinearRecipe(
            rows=16, context_rows=8, features=width, signal_features=width, active_features=width
        ),
        (root, p.FunctionalCausalNode((0,), function(data))),
        tuple((0, j) for j in range(width)),
        ((1, 0),),
    )


@pytest.mark.parametrize("path", CARDS, ids=[c.stem for c in CARDS])
def test_generated_task_archive_replays_fitted_labels(path: Path, tmp_path: Path):
    data = card(path)
    built = recipe(data)
    task = p.generate_task(built, seed=7, task_id=29)
    labels = p.evaluate_frozen_function(function(data), task.inputs.to(torch.float64))
    np.testing.assert_array_equal(task.targets.numpy(), labels[:, 0].numpy())
    archive = tmp_path / f"{data['case']}.zip"
    save_group(archive, [(29, task)], max_bytes=4 * 1024**2)
    loaded = next(load_group(archive))
    assert loaded.episode() == task.episode()
    reopened = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
    assert reopened == built
    replay = p.generate_task(reopened, seed=7, task_id=29)
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.targets, task.targets)
