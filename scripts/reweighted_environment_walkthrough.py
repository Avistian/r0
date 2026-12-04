"""Nine saved/online environments checked against scalar KL and SciPy root finding."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from scipy.optimize import brentq

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType

ROOT = Path(__file__).resolve().parents[1]


def recipe_for(task_type: TaskType, method: str) -> p.ReweightedEnvironmentRecipe:
    classes = 0 if task_type == "regression" else (2 if task_type == "binary" else 3)
    task = p.LinearRecipe(
        rows=32,
        context_rows=16,
        features=2,
        signal_features=2,
        active_features=2,
        task_type=task_type,
        classes=classes,
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), root=p.JointRootBase("gaussian", 2)
    )
    weights = ((1.0, 0.0), (0.0, 1.0), (-1.0, -1.0)) if classes == 3 else ((1.0, 0.5),)
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(weights))
    source = p.FunctionalCausalRecipe(
        task, (root, child), ((0, 0), (0, 1)), tuple((1, i) for i in range(len(weights)))
    )
    return p.ReweightedEnvironmentRecipe(
        source, p.EnvironmentWeightPlan(method=method, pool_rows=128, seed=31)
    )


def oracle(receipt: dict[str, Any]) -> dict[str, object]:
    scores: list[float] = receipt["scores"]
    labels: list[int] = receipt["strata"]
    groups = labels if receipt["plan"]["method"] == "conditional" else [0] * len(scores)
    indices = [[i for i, g in enumerate(groups) if g == group] for group in sorted(set(groups))]

    def probabilities(tau: float) -> list[float]:
        result = [0.0] * len(scores)
        for group in indices:
            maximum = max(scores[i] for i in group)
            raw = [math.exp(tau * (scores[i] - maximum)) for i in group]
            total = math.fsum(raw)
            for i, value in zip(group, raw, strict=True):
                result[i] = value / total * len(group) / len(scores)
        return result

    def divergence(tau: float) -> float:
        return math.fsum(w * math.log(len(scores) * w) for w in probabilities(tau) if w)

    reference_tau = brentq(lambda tau: divergence(tau) - 0.1, 0.0, 1e6, xtol=1e-12)
    expected = probabilities(reference_tau)
    error = max(abs(a - b) for a, b in zip(expected, receipt["weights"], strict=True))
    assert error < 1e-8
    assert abs(divergence(receipt["tau"]) - 0.1) <= 1e-8
    masses = {
        str(label): math.fsum(
            w for w, y in zip(receipt["weights"], labels, strict=True) if y == label
        )
        for label in sorted(set(labels))
    }
    if receipt["plan"]["method"] == "conditional":
        assert all(
            abs(masses[str(label)] - labels.count(label) / len(labels)) < 1e-12
            for label in set(labels)
        )
    return {
        "reference_tau": reference_tau,
        "actual_tau": receipt["tau"],
        "scalar_kl": divergence(receipt["tau"]),
        "max_weight_error": error,
        "stratum_masses": masses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    records = []
    types: tuple[TaskType, ...] = ("regression", "binary", "multiclass")
    for task_type in types:
        for method in ("label", "covariate", "conditional"):
            recipe = recipe_for(task_type, method)
            config = {
                "recipe": asdict(recipe),
                "seed": 47,
                "count": 1,
                "max_seconds": 30,
                "max_bytes": 8_000_000,
            }
            folder = out / f"{task_type}-{method}"
            folder.mkdir()
            config_path = folder / "config.json"
            config_path.write_text(json.dumps(config, indent=2) + "\n")
            request = g.load_request(config_path)
            run = g.run_generation(request, folder / "saved")
            assert run.completed == 1
            assert run.failed == 0
            path = next((folder / "saved").rglob("data-*.zip"))
            task = next(g.load_group(path))
            card = json.loads(task.mechanism_json)
            result = oracle(card["environment_weights"])
            trace = p.explain_generation(task, (0, 1))
            assert trace["target_max_error"] == 0
            with g.OnlineDatasetStream(request, workers=1) as stream:
                item = next(stream)
                assert torch.equal(item.task.inputs, task.inputs)
                assert torch.equal(item.task.targets, task.targets)
                assert item.task.recipe_json == task.recipe_json
                stream.acknowledge(item.task_id, used_for_training=False)
                assert stream.state_dict()["trained"] == 0
            assert g.run_generation(request, folder / "saved").attempted == 0
            records.append(
                {
                    **result,
                    "task_type": task_type,
                    "method": method,
                    "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                    "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "duplicates": card["duplicates"],
                    "saved_online_identity": "PASS",
                }
            )
    files = [
        Path(__file__),
        ROOT / "src/r0/modules/priors/lib/environment_weights.py",
        ROOT / "src/r0/modules/priors/lib/reweighted_environment.py",
        ROOT / "src/r0/modules/priors/lib/environment_inspection.py",
    ]
    report = {
        "inventory_ids": ["TA.boundary.01", "TA.boundary.02", "TA.boundary.03", "TA.boundary.04"],
        "tasks": records,
        "trained_tasks": 0,
        "resume_new_tasks": 0,
        "files": {
            str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
