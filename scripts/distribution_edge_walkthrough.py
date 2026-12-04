"""Independent scalar checks of finite-population edge standard deviations and delivery."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    records = []
    types: tuple[TaskType, ...] = ("regression", "binary", "multiclass")
    for task_type in types:
        classes = {"regression": 0, "binary": 2, "multiclass": 3}[task_type]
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
            (),
            p.FrozenLinearFunction(((1.0, 0.0), (0.0, 2.0))),
            root=p.JointRootBase("gaussian", 2),
        )
        weights = ((1.0, 0.5), (-1.0, 1.0), (0.5, -2.0)) if classes == 3 else ((1.0, 0.5),)
        child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(weights))
        source = p.FunctionalCausalRecipe(
            task, (root, child), ((0, 0), (0, 1)), tuple((1, i) for i in range(len(weights)))
        )
        recipe = p.DistributionScaledEdgeRecipe(
            source,
            p.EdgeInnovationPrior(0.2, 0.2, "constant"),
            calibration_rows=64,
            calibration_seed=17,
        )
        request = g.RunRequest(recipe, seed=3, count=2, max_seconds=30, max_bytes=16_000_000)
        folder = out / task_type
        result = g.run_generation(request, folder)
        assert result.completed == 2
        assert result.failed == 0
        with g.OnlineDatasetStream(request, workers=1) as stream:
            for path in sorted(folder.rglob("data-*.zip")):
                for saved in g.load_group(path):
                    item = next(stream)
                    card = json.loads(saved.mechanism_json)
                    population = card["calibration_edge_outputs"][1][0]
                    deviations = []
                    for column in zip(*population, strict=True):
                        mean = math.fsum(column) / len(column)
                        deviations.append(
                            math.sqrt(math.fsum((x - mean) ** 2 for x in column) / len(column))
                        )
                    error = max(
                        abs(a - b)
                        for a, b in zip(deviations, card["standard_deviations"][1][0], strict=True)
                    )
                    assert error < 1e-12
                    assert (
                        max(
                            abs(0.2 * a - b)
                            for a, b in zip(deviations, card["scales"][1][0], strict=True)
                        )
                        < 1e-12
                    )
                    assert torch.equal(saved.inputs, item.task.inputs)
                    assert torch.equal(saved.targets, item.task.targets)
                    assert saved.recipe_json == item.task.recipe_json
                    assert p.explain_generation(saved, (0, 1))["target_max_error"] == 0
                    stream.acknowledge(item.task_id, used_for_training=False)
                    records.append(
                        {
                            "task_type": task_type,
                            "task_id": item.task_id,
                            "max_scalar_std_error": error,
                            "saved_online": "PASS",
                            "inspection": "PASS",
                        }
                    )
            assert stream.state_dict()["trained"] == 0
        assert g.run_generation(request, folder).attempted == 0
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        root / "src/r0/modules/priors/lib/distribution_edge_noise.py",
        root / "src/r0/modules/priors/lib/distribution_edge_inspection.py",
    ]
    (out / "report.json").write_text(
        json.dumps(
            {
                "inventory_ids": ["L1.graph.13"],
                "tasks": records,
                "trained_tasks": 0,
                "resume_new_tasks": 0,
                "files": {
                    str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in files
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
