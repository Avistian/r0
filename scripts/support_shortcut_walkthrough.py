"""Retain literal synthetic shortcut equations and real saved/online delivery."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    x = torch.zeros((4, 2), dtype=torch.float64)
    y = torch.tensor([1.0, 3.0, 5.0, 7.0], dtype=torch.float64)
    plan = p.SupportShortcutPlan(columns=(1,), strength=2.0, query_multiplier=-0.5, noise_scale=0.0)
    observed, receipt = p.apply_support_shortcuts(
        plan,
        x,
        y,
        torch.tensor([0, 1]),
        torch.tensor([2, 3]),
        rng=np.random.default_rng(7),
        task_type="regression",
    )
    expected = [-2.0, 2.0, -3.0, -5.0]
    actual = [float(v) for v in observed[:, 1]]
    assert actual == expected
    config = Path(__file__).resolve().parents[1] / "configs/generation/support-shortcuts-cpu.json"
    request = g.load_request(config)
    result = g.run_generation(request, args.out / "archives")
    assert result.completed == 2
    assert result.failed == 0
    rows = []
    with g.OnlineDatasetStream(request) as stream:
        for path in sorted((args.out / "archives").rglob("data-*.zip")):
            task = next(g.load_group(path))
            p.validate_observation_sequence(task)
            restored = p.restore_observation_source(task)
            assert not restored.feature_schema or restored.feature_schema[2].kind == "continuous"
            item = next(stream)
            torch.testing.assert_close(item.task.inputs, task.inputs, rtol=0, atol=0)
            torch.testing.assert_close(item.task.targets, task.targets, rtol=0, atol=0)
            assert item.task.recipe_json == task.recipe_json
            stream.acknowledge(item.task_id, used_for_training=False)
            rows.append(
                {
                    "task_id": item.task_id,
                    "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "saved_online_identity": "PASS",
                    "source_restore": "PASS",
                }
            )
    assert g.run_generation(request, args.out / "archives").attempted == 0
    classification = []
    assert isinstance(request.recipe, p.LinearRecipe)
    for task_type, classes in (("binary", 2), ("multiclass", 3)):
        concrete = replace(
            request, recipe=replace(request.recipe, task_type=task_type, classes=classes), count=1
        )
        folder = args.out / task_type
        run = g.run_generation(concrete, folder)
        assert run.completed == 1
        task = next(g.load_group(next(folder.rglob("data-*.zip"))))
        restored = p.restore_observation_source(task)
        assert task.probabilities is None
        assert restored.probabilities is not None
        torch.testing.assert_close(task.targets, restored.targets, rtol=0, atol=0)
        with g.OnlineDatasetStream(concrete) as stream:
            item = next(stream)
            torch.testing.assert_close(item.task.inputs, task.inputs, rtol=0, atol=0)
            assert item.task.probabilities is None
            stream.acknowledge(item.task_id, used_for_training=False)
        classification.append(
            {
                "task_type": task_type,
                "class_vocabulary": task.classes,
                "source_probabilities_custody": "PASS",
                "labels_unchanged": "PASS",
                "saved_online": "PASS",
            }
        )
    report = {
        "scope": "OP.observation.47 eq9/10; classification uses source class codes",
        "classification": classification,
        "source_law": "UNDISCLOSED",
        "literal_expected": expected,
        "literal_actual": actual,
        "receipt": receipt,
        "delivery": rows,
        "resume": "PASS",
        "trained": 0,
        "difficulty": "NOT_MEASURED",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"literal_equation": "PASS", "delivery_tasks": len(rows), "resume": "PASS"}))


if __name__ == "__main__":
    main()
