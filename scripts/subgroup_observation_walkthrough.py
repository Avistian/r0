"""Retain literal subgroup equations and real saved/online delivery."""

import argparse
import hashlib
import json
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
    x = torch.tensor([[1.0, 99.0], [2.0, 99.0], [3.0, 99.0], [4.0, 99.0]], dtype=torch.float64)
    y = torch.full((4,), 10.0, dtype=torch.float64)
    plan = p.SubgroupObservationPlan(
        column=1,
        weights=(0, 1),
        intercepts=(3.0, 5.0),
        interaction_columns=(0,),
        interaction_weights=((1.0,), (2.0,)),
    )
    observed, targets, schema, receipt = p.apply_subgroup_observation(
        plan, x, y, rng=np.random.default_rng(7), task_type="regression"
    )
    expected = [10.0 + 5.0 + 2.0 * row[0] for row in x.tolist()]
    assert targets.tolist() == expected
    assert observed[:, 1].tolist() == [1.0] * 4
    assert receipt["counts"] == [0, 4]
    config = (
        Path(__file__).resolve().parents[1] / "configs/generation/subgroup-observations-cpu.json"
    )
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
    report = {
        "scope": "OP.observation.40–45 authored regression adaptation",
        "source_law": "UNDISCLOSED",
        "literal_expected": expected,
        "literal_actual": targets.tolist(),
        "vocabulary": schema[1].vocabulary,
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
