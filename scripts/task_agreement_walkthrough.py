"""Print retained, literal target-agreement evidence without fitting or random draws."""

import json
from dataclasses import replace

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def task(values: list[float]) -> p.TrainingTask:
    """Explicit four-row query fixture; targets are authored, not sampled."""
    return p.TrainingTask(
        source_task_id="literal",
        episode_id="literal",
        task_type="regression",
        recipe_json="{}",
        mechanism_json="{}",
        inputs=torch.arange(4).double().reshape(4, 1),
        targets=torch.tensor(values, dtype=torch.float64),
        scores=torch.tensor(values),
        probabilities=None,
        context_indices=torch.tensor([], dtype=torch.int64),
        query_indices=torch.arange(4),
        classes=(),
        feature_schema=(p.TrainingFeature("continuous"),),
    )


def main() -> None:
    a = task([-3.0, -1.0, 1.0, 3.0])
    b = task([3.0, 1.0, -1.0, -3.0])
    constant = task([2.0, 2.0, 2.0, 2.0])
    c = replace(task([0.0, 0.0, 1.0, 1.0]), task_type="binary", classes=("no", "yes"))
    d = replace(c, targets=torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float64))
    print(
        json.dumps(
            {
                "fixture": "authored four-row labels; no generator or source equivalence",
                "regression_targets": [
                    a.targets.tolist(),
                    b.targets.tolist(),
                    constant.targets.tolist(),
                ],
                "regression": g.task_agreement_report([a, b, constant]),
                "classification_targets": [c.targets.tolist(), d.targets.tolist()],
                "classification": g.task_agreement_report([c, d]),
                "unaligned": g.task_agreement_report([a, replace(a, inputs=a.inputs + 1)]),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
