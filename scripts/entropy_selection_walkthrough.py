"""Retain independent scalar entropy arithmetic and actual saved/online selection delivery."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from scipy.special import digamma

from r0.modules import generation as g
from r0.modules import priors as p

ROOT = Path(__file__).resolve().parents[1]


def expected_scores(graph: p.DiverseObservationRecipe) -> list[float | None]:
    assert isinstance(graph.plan, p.EntropySelectionPlan)
    plan = graph.plan
    values = graph.calibration
    result = []
    for index in range(len(values[0])):
        column = [row[index] for row in values]
        if plan.scaling == "standardize":
            mean = math.fsum(column) / len(column)
            scale = math.sqrt(math.fsum((value - mean) ** 2 for value in column) / len(column))
            column = [(value - mean) / (scale or 1) for value in column]
        radii = [
            sorted(abs(value - other) for j, other in enumerate(column) if j != i)[
                plan.neighbors - 1
            ]
            for i, value in enumerate(column)
        ]
        score = None
        if min(radii) > 0:
            score = float(digamma(len(column)) - digamma(plan.neighbors)) + math.fsum(
                math.log(2 * radius) for radius in radii
            ) / len(column)
        result.append(score)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    config = ROOT / "configs/generation/entropy-observations-cpu.json"
    request = g.load_request(config)
    run = g.run_generation(request, args.out / "archives")
    assert run.completed == 2
    assert run.failed == 0
    rows = []
    with g.OnlineDatasetStream(request) as stream:
        for path in sorted((args.out / "archives").rglob("data-*.zip")):
            task = next(g.load_group(path))
            graph = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
            assert isinstance(graph, p.DiverseObservationRecipe)
            assert isinstance(graph.selection, p.EntropySelection)
            expected = expected_scores(graph)
            residuals = []
            for actual, reference in zip(graph.selection.entropies, expected, strict=True):
                if reference is None:
                    assert actual is None
                else:
                    assert actual is not None
                    assert math.isclose(actual, reference, abs_tol=1e-12, rel_tol=1e-12)
                    residuals.append(abs(actual - reference))
            indices = sorted(
                range(len(expected)), key=lambda i: (expected[i] is None, -(expected[i] or 0), i)
            )
            assert tuple(indices[: len(graph.selection.indices)]) == graph.selection.indices
            item = next(stream)
            torch.testing.assert_close(item.task.inputs, task.inputs, rtol=0, atol=0)
            torch.testing.assert_close(item.task.targets, task.targets, rtol=0, atol=0)
            assert item.task.recipe_json == task.recipe_json
            stream.acknowledge(item.task_id, used_for_training=False)
            rows.append(
                {
                    "task_id": item.task_id,
                    "plan": asdict(graph.plan),
                    "selection": asdict(graph.selection),
                    "independent_entropies": expected,
                    "max_error": max(residuals, default=0),
                    "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "saved_online_identity": "PASS",
                }
            )
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, args.out / "archives").attempted == 0
    report = {
        "inventory_id": "OP.selection.03",
        "implementation": "implemented_verified",
        "scope": "explicit r0 conditional one-dimensional entropy ranking and delivery",
        "paper_fidelity": "adapted; source k, scaling, ties and degeneracy settings undisclosed",
        "tasks": rows,
        "resume_new_tasks": 0,
        "trained_tasks": 0,
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
