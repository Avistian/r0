"""Retain support-only rank boundaries, independent order statistics and delivery."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    request = g.load_request(
        Path(__file__).resolve().parents[1] / "configs/generation/support-rank-classes-cpu.json"
    )
    result = g.run_generation(request, args.out / "archives")
    assert result.completed == 2
    assert result.failed == 0
    rows = []
    with g.OnlineDatasetStream(request) as stream:
        for path in sorted((args.out / "archives").rglob("data-*.zip")):
            task = next(g.load_group(path))
            p.validate_class_frequency_task(task)
            card = json.loads(task.mechanism_json)
            fit = card["frequency_fit"]
            calibration = sorted(fit["calibration"])
            expected = [
                calibration[max(0, math.ceil(len(calibration) * sum(fit["probabilities"][:i])) - 1)]
                for i in range(1, len(fit["probabilities"]))
            ]
            assert expected == fit["thresholds"]
            assert card["fit_indices"] == [int(i) for i in task.context_indices]
            labels = [
                sum(v >= threshold for threshold in expected) for v in card["regression_targets"]
            ]
            assert labels == [int(v) for v in task.targets]
            item = next(stream)
            torch.testing.assert_close(item.task.inputs, task.inputs, rtol=0, atol=0)
            torch.testing.assert_close(item.task.targets, task.targets, rtol=0, atol=0)
            assert item.task.recipe_json == task.recipe_json
            stream.acknowledge(item.task_id, used_for_training=False)
            rows.append(
                {
                    "task_id": item.task_id,
                    "support_indices": card["fit_indices"],
                    "probabilities": fit["probabilities"],
                    "support": fit["calibration"],
                    "expected_thresholds": expected,
                    "actual_thresholds": fit["thresholds"],
                    "expected_labels": labels,
                    "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "saved_online": "PASS",
                }
            )
    assert g.run_generation(request, args.out / "archives").attempted == 0
    report = {
        "scope": "OP.observation.37 authored support-order-statistic adaptation",
        "source_defaults": "UNDISCLOSED",
        "rows": rows,
        "resume": "PASS",
        "trained": 0,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("2 support-rank independent arithmetic, archive and online cases passed")


if __name__ == "__main__":
    main()
