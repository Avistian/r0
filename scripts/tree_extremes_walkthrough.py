"""Retain observed tree extreme-case paths, task rows and saved replay beside hand answers."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from r0.modules import priors as p
from r0.modules.generation import load_group, save_group

CARDS = Path(__file__).parents[1] / "tests" / "fixtures" / "tree_extremes"


def native(forest: p.RecursiveForest) -> p.NativeCausalRecipe:
    width, classes = forest.input_width, forest.classes
    controls = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=width,
        signal_features=width,
        active_features=width,
        task_type="regression" if classes == 0 else "binary" if classes == 2 else "multiclass",
        classes=classes,
    )
    identity = tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
    root = p.NativeCausalNode(
        p.FunctionalCausalNode(
            (), p.FrozenLinearFunction(identity), p.JointRootBase("gaussian", width)
        )
    )
    node = p.recursive_forest_native_node(
        p.FrozenRecursiveForestFunction(forest),
        parents=(0,),
        vocabulary=tuple(f"class-{k}" for k in range(classes)),
    )
    return p.NativeCausalRecipe(controls, (root, node), tuple((0, j) for j in range(width)), (1, 0))


def run_card(card: dict, out: Path) -> dict:
    forest = p.recursive_forest_from_dict(card["forest"])
    probes = np.array(card["probes"], dtype=np.float64)
    paths = [[list(path) for path in row] for row in p.inspect_recursive_forest(forest, probes)]
    expected = card.get("expected_labels", {forest.tie_break: card.get("expected_outputs")})
    observed = {
        policy: p.evaluate_recursive_forest(replace(forest, tie_break=policy), probes).tolist()
        for policy in expected
    }
    recipe = native(forest)
    task = p.generate_task(recipe, seed=7, task_id=29)
    rows = task.inputs.numpy()
    task_paths = p.inspect_recursive_forest(forest, rows)
    archive = out / f"{card['case']}.zip"
    save_group(archive, [(29, task)], max_bytes=4 * 1024**2)
    loaded = next(load_group(archive))
    replay = p.generate_task(
        p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"]), seed=7, task_id=29
    )
    result = {
        "case": card["case"],
        "probes": card["probes"],
        "observed_paths": paths,
        "expected_paths": card["expected_paths"],
        "observed_outputs": observed,
        "expected_outputs": expected,
        "paths_match": paths == card["expected_paths"],
        "outputs_match": observed == expected,
        "task_rows": rows.tolist(),
        "task_targets": task.targets.tolist(),
        "task_paths": [[list(path) for path in row] for row in task_paths],
        "task_leaf_counts": [
            dict(sorted(Counter(row[t][-1] for row in task_paths).items()))
            for t in range(len(forest.trees))
        ],
        "task_class_counts": np.bincount(task.targets.numpy(), minlength=forest.classes).tolist()
        if forest.classes
        else None,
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
    checks = ("paths_match", "outputs_match", "archive_episode_matches", "archive_replay_matches")
    kept = (*checks, "task_leaf_counts", "task_class_counts")
    summary = {r["case"]: {k: r[k] for k in kept} for r in results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not all(r[k] for r in results for k in checks):
        raise SystemExit("tree extreme-case evidence differs from the hand-derived cards")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
