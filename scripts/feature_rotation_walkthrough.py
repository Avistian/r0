"""Save/replay cyclically permuted tasks and compare every column to source tensors."""

import argparse
import hashlib
import json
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
        recipe = p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=4,
            signal_features=4,
            active_features=4,
            task_type=task_type,
            classes={"regression": 0, "binary": 2, "multiclass": 3}[task_type],
        )
        sequence = p.ObservationSequence(
            (p.FeatureRotationObservationStage(p.FeatureRotationPlan(2)),)
        )
        request = g.RunRequest(
            recipe,
            seed=3,
            count=2,
            max_seconds=30,
            max_bytes=8_000_000,
            observation=g.OrderedObservationRequest.from_sequence(sequence, seed=7),
        )
        folder = out / task_type
        result = g.run_generation(request, folder)
        assert result.completed == 2
        assert result.failed == 0
        with g.OnlineDatasetStream(request, workers=1) as stream:
            for path in sorted(folder.rglob("data-*.zip")):
                for saved in g.load_group(path):
                    item = next(stream)
                    original = p.generate_task(recipe, seed=3, task_id=item.task_id)
                    assert torch.equal(saved.inputs, original.inputs[:, [2, 3, 0, 1]])
                    assert torch.equal(saved.targets, original.targets)
                    assert torch.equal(saved.inputs, item.task.inputs)
                    assert saved.recipe_json == item.task.recipe_json
                    p.validate_observation_sequence(saved)
                    stream.acknowledge(item.task_id, used_for_training=False)
                    records.append(
                        {
                            "task_type": task_type,
                            "task_id": item.task_id,
                            "literal_permutation": [2, 3, 0, 1],
                            "source_columns": "PASS",
                            "saved_online": "PASS",
                            "labels_unchanged": "PASS",
                        }
                    )
            assert stream.state_dict()["trained"] == 0
        assert g.run_generation(request, folder).attempted == 0
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        root / "src/r0/modules/priors/lib/feature_rotation.py",
        root / "src/r0/modules/priors/lib/observation_sequence_evaluation.py",
    ]
    (out / "report.json").write_text(
        json.dumps(
            {
                "inventory_ids": ["P1.boundary.06"],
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
