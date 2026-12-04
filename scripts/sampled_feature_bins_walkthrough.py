"""Check sampled-edge membership and scalar bucket assignments on saved/online tasks."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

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
    scopes: tuple[Literal["context", "population"], ...] = ("context", "population")
    for task_type in types:
        for scope in scopes:
            recipe = p.LinearRecipe(
                rows=32,
                context_rows=16,
                features=3,
                signal_features=3,
                active_features=3,
                task_type=task_type,
                classes={"regression": 0, "binary": 2, "multiclass": 3}[task_type],
            )
            sequence = p.ObservationSequence(
                (
                    p.SampledBinsObservationStage(
                        p.SampledBinsPlan((0, 2), (2, 3, 5), fit_scope=scope)
                    ),
                )
            )
            request = g.RunRequest(
                recipe,
                seed=3,
                count=4,
                max_seconds=120,
                max_bytes=16_000_000,
                observation=g.OrderedObservationRequest.from_sequence(sequence, seed=7),
            )
            folder = out / f"{task_type}-{scope}"
            result = g.run_generation(request, folder)
            assert result.completed == 4
            assert result.failed == 0
            with g.OnlineDatasetStream(request, workers=1) as stream:
                for path in sorted(folder.rglob("data-*.zip")):
                    for saved in g.load_group(path):
                        item = next(stream)
                        original = p.generate_task(recipe, seed=3, task_id=item.task_id)
                        assert saved.observation_truth is not None
                        fit = json.loads(saved.observation_truth.record_json)["stages"][0]["fit"]
                        allowed = (
                            [int(v) for v in original.context_indices]
                            if scope == "context"
                            else list(range(32))
                        )
                        assert fit["fit_rows"] == allowed
                        for column in fit["columns"]:
                            c = column["column"]
                            rows = column["sampled_rows"]
                            assert set(rows) <= set(allowed)
                            assert column["sampled_edges"] == [
                                float(v) for v in original.inputs[rows, c]
                            ]
                            assert sorted(column["sampled_edges"]) == column["edges"]
                            cuts = column["edges"][1:-1]
                            expected = [
                                sum(float(v) >= cut for cut in cuts) for v in original.inputs[:, c]
                            ]
                            assert [float(v) for v in saved.inputs[:, c]] == expected
                            assert len(saved.feature_schema[c].vocabulary) == column["cardinality"]
                        assert torch.equal(saved.inputs[:, 1], original.inputs[:, 1])
                        assert torch.equal(saved.targets, original.targets)
                        if task_type != "regression":
                            assert saved.probabilities is None
                            assert saved.observation_truth.source_probabilities is not None
                            assert original.probabilities is not None
                            assert torch.equal(
                                saved.observation_truth.source_probabilities, original.probabilities
                            )
                        assert torch.equal(saved.inputs, item.task.inputs)
                        assert saved.recipe_json == item.task.recipe_json
                        p.validate_observation_sequence(saved)
                        stream.acknowledge(item.task_id, used_for_training=False)
                        records.append(
                            {
                                "task_type": task_type,
                                "fit_scope": scope,
                                "task_id": item.task_id,
                                "cardinalities": [c["cardinality"] for c in fit["columns"]],
                                "scalar_membership": "PASS",
                                "sampled_value_provenance": "PASS",
                                "saved_online": "PASS",
                                "unchanged_targets_and_unselected_column": "PASS",
                            }
                        )
                assert stream.state_dict()["trained"] == 0
            assert g.run_generation(request, folder).attempted == 0
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        root / "src/r0/modules/priors/lib/sampled_bins.py",
        root / "src/r0/modules/priors/lib/observation_sequence_evaluation.py",
    ]
    (out / "report.json").write_text(
        json.dumps(
            {
                "inventory_ids": ["P2.boundary.02"],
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
