"""Retain observed fitted-ensemble scores, boosting stages and saved replay beside hand answers."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r0.modules import priors as p
from r0.modules.generation import load_group, save_group

CARDS = Path(__file__).parents[1] / "tests" / "fixtures" / "tree_extremes" / "fitted"


def tables(card: dict[str, Any]) -> tuple[p.FittedSplitTable, ...]:
    return tuple(
        p.FittedSplitTable(
            tuple(t["features"]),
            tuple(t["thresholds"]),
            tuple(t["left"]),
            tuple(t["right"]),
            tuple(tuple(v) for v in t["values"]),
        )
        for t in card["trees"]
    )


def function(card: dict[str, Any]) -> p.FrozenFittedTreeFunction:
    classes = tuple(card["classes"])
    outputs = tuple(
        p.FittedTreeOutput(tables(card), c, classes, tuple(card["initial"]), card["learning_rate"])
        if c.startswith("boost_")
        else p.FittedTreeOutput(tables(card), c, classes)
        for c in card["combiners"]
    )
    return p.FrozenFittedTreeFunction(card["input_width"], outputs)


def stages(card: dict[str, Any], x: torch.Tensor) -> list[list[list[float]]]:
    width = len(card["initial"])
    result = np.zeros((len(x), len(card["trees"]), width))
    for index, tree in enumerate(tables(card)):
        single = p.FittedTreeOutput((tree,), "boost_identity", (), (0.0,), card["learning_rate"])
        scores = p.inspect_fitted_tree_scores(
            p.FrozenFittedTreeFunction(card["input_width"], (single,)), x
        )[0]
        result[:, index, index % width] = scores[:, 0].numpy()
    return result.tolist()


def recipe(card: dict[str, Any]) -> p.FunctionalCausalRecipe:
    width = card["input_width"]
    identity = tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(identity), p.JointRootBase("gaussian", width)
    )
    return p.FunctionalCausalRecipe(
        p.LinearRecipe(
            rows=16, context_rows=8, features=width, signal_features=width, active_features=width
        ),
        (root, p.FunctionalCausalNode((0,), function(card))),
        tuple((0, j) for j in range(width)),
        ((1, 0),),
    )


def run_card(card: dict[str, Any], out: Path) -> dict[str, Any]:
    x = torch.tensor(card["probes"], dtype=torch.float64)
    frozen = function(card)
    labels = p.evaluate_frozen_function(frozen, x).numpy()
    scores = p.inspect_fitted_tree_scores(frozen, x)
    observed_labels = {
        c: labels[:, i].astype(int).tolist() for i, c in enumerate(card["combiners"])
    }
    result: dict[str, Any] = {
        "case": card["case"],
        "probes": card["probes"],
        "observed_scores": {c: scores[i].tolist() for i, c in enumerate(card["combiners"])},
        "observed_labels": observed_labels,
        "expected_labels": card["expected_labels"],
        "labels_match": observed_labels == card["expected_labels"],
    }
    if "expected_margins" in card:
        contributions = stages(card, x)
        margins = (np.array(card["initial"]) + np.array(contributions).sum(axis=1)).tolist()
        result |= {
            "initial": card["initial"],
            "observed_contributions": contributions,
            "observed_margins": margins,
            "expected_margins": card["expected_margins"],
            "stages_match": contributions == card["expected_contributions"]
            and margins == card["expected_margins"],
        }
    task = p.generate_task(recipe(card), seed=7, task_id=29)
    archive = out / f"{card['case']}.zip"
    save_group(archive, [(29, task)], max_bytes=4 * 1024**2)
    loaded = next(load_group(archive))
    replay = p.generate_task(
        p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"]), seed=7, task_id=29
    )
    result |= {
        "task_rows": task.inputs.tolist(),
        "task_targets": task.targets.tolist(),
        "archive": archive.name,
        "archive_episode_matches": loaded.episode() == task.episode(),
        "archive_replay_matches": torch.equal(replay.inputs, task.inputs)
        and torch.equal(replay.targets, task.targets),
    }
    (out / f"{card['case']}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    results = [run_card(json.loads(path.read_text()), out) for path in sorted(CARDS.glob("*.json"))]
    checks = ("labels_match", "stages_match", "archive_episode_matches", "archive_replay_matches")
    summary = {r["case"]: {k: r[k] for k in checks if k in r} for r in results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not all(v for s in summary.values() for v in s.values()):
        raise SystemExit("fitted-ensemble evidence differs from the hand-derived cards")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
