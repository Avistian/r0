"""Retain explicit L2-inspired task-design selection and archive/online evidence."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import math
import platform
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def candidates() -> tuple[p.FunctionalCausalRecipe, ...]:
    controls = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
    )
    copied = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0, 0.0), (1.0, 0.0))))
    target = p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((1.0, 1.0),)))
    duplicate = p.FunctionalCausalRecipe(
        controls, (root, copied, target), ((1, 0), (1, 1)), ((2, 0),)
    )
    independent = replace(duplicate, observed=((0, 0), (0, 1)))
    direct_target = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0, 1.0),)))
    simple = p.FunctionalCausalRecipe(controls, (root, direct_target), ((0, 0), (0, 1)), ((1, 0),))
    return duplicate, independent, simple


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    sources = candidates()
    plan = p.TaskDescriptorPlan(
        2,
        ("subgraph-edge-density", "mean-absolute-feature-correlation"),
        ("maximize", "minimize"),
        (2.0, 1.0),
        (1.0, 1.0),
        16,
    )
    write(out / "candidates.json", [asdict(c) for c in sources])
    write(out / "plan.json", asdict(plan))
    receipt = p.select_descriptor_tasks(sources, plan, seed=71)
    write(out / "receipt.json", asdict(receipt))
    reopened = p.measured_task_selection_from_dict(
        json.loads((out / "receipt.json").read_text()), sources
    )
    reopened.validate_replay(sources)
    # Independent scalar Pearson and literal known graph counts, not the descriptor evaluator.
    oracle: list[dict[str, Any]] = []
    expected_structure = ((2 / 3, 1.0), (2 / 3, 1.0), (1.0, 1.0))
    for i, measured in enumerate(receipt.measurements):
        rows = measured.calibration_features
        a, b = zip(*rows, strict=True)
        am, bm = sum(a) / len(a), sum(b) / len(b)
        numerator = sum((x - am) * (y - bm) for x, y in rows)
        denominator = math.sqrt(sum((x - am) ** 2 for x in a) * sum((y - bm) ** 2 for y in b))
        expected = (*expected_structure[i], abs(numerator / denominator), 0.0)
        oracle.append(
            dict(
                candidate=i,
                expected=expected,
                observed=measured.descriptor.values,
                matches=all(
                    math.isclose(x, y, abs_tol=1e-14)
                    for x, y in zip(expected, measured.descriptor.values, strict=True)
                ),
            )
        )
    write(out / "independent-oracle.json", oracle)
    archives: list[dict[str, Any]] = []
    for index in receipt.selection.indices:
        recipe = sources[index]
        task = p.generate_task(recipe, seed=13, task_id=0)
        archive = out / f"candidate-{index}.zip"
        g.save_group(archive, [(0, task)], max_bytes=1024**2)
        loaded = next(g.load_group(archive))
        replay = p.generate_task(
            p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"]), seed=13, task_id=0
        )
        request = g.RunRequest(
            recipe, seed=13, start=0, count=2, max_seconds=30, max_bytes=4 * 1024**2
        )
        with g.OnlineDatasetStream(request, workers=1) as stream:
            first = next(stream)
            stream.acknowledge(first.task_id, used_for_training=False)
            state = stream.state_dict()
        with g.OnlineDatasetStream(
            request, workers=1, state=g.OnlineStreamState.from_dict(state)
        ) as resumed:
            following = next(resumed)
            expected_following = p.generate_task(recipe, seed=13, task_id=1)
            resumed.acknowledge(following.task_id, used_for_training=False)
        archives.append(
            dict(
                candidate=index,
                archive_replay=torch.equal(task.inputs, replay.inputs)
                and torch.equal(task.targets, replay.targets),
                online=torch.equal(task.inputs, first.task.inputs)
                and torch.equal(task.targets, first.task.targets),
                resume=following.task_id == 1
                and torch.equal(following.task.inputs, expected_following.inputs)
                and torch.equal(following.task.targets, expected_following.targets),
            )
        )
    summary: dict[str, Any] = dict(
        requested_candidates=len(sources),
        retained_candidates=len(receipt.measurements),
        selected=receipt.selection.indices,
        pareto_ranks=receipt.selection.pareto_ranks,
        weighted_scores=receipt.selection.weighted_scores,
        oracle=all(r["matches"] for r in oracle),
        archives=archives,
        source_equivalence="UNKNOWN_OBJECTIVES_R0_ADAPTATION",
        source="https://arxiv.org/html/2609.17488v1#S4.SS4",
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_baseline=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        implementation_sha256={
            Path(inspect.getfile(obj)).name: hashlib.sha256(
                Path(inspect.getfile(obj)).read_bytes()
            ).hexdigest()
            for obj in (p.TaskDescriptorPlan, p.select_descriptor_tasks)
        },
        environment=dict(
            python=platform.python_version(),
            numpy=importlib.metadata.version("numpy"),
            torch=importlib.metadata.version("torch"),
        ),
    )
    write(out / "summary.json", summary)
    print(json.dumps(summary))
    if not summary["oracle"] or not all(
        r[k] for r in archives for k in ("archive_replay", "online", "resume")
    ):
        raise SystemExit("descriptor evidence differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
