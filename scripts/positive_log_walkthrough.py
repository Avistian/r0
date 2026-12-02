"""Finite positive-domain log measurement; literal scalar and public delivery checks."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
request = g.RunRequest(
    p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
    seed=3,
    count=2,
    max_seconds=60,
    max_bytes=8_000_000,
    observation=g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0),
        seed=5,
        measurements=(p.MeasurementStage("exp", (0,)), p.MeasurementStage("log", (0,))),
    ),
)
(args.out / "request.json").write_text(json.dumps(asdict(request), indent=2) + "\n")
result = g.run_generation(request, args.out / "saved")
assert result.completed == 2
assert result.failed == 0
saved = [
    task for path in sorted((args.out / "saved").rglob("data-*.zip")) for task in g.load_group(path)
]
rows = []
with g.OnlineDatasetStream(request) as stream:
    for original in saved:
        item = next(stream)
        assert torch.equal(original.inputs, item.task.inputs)
        assert original.recipe_json == item.task.recipe_json
        source = p.restore_observation_source(original)
        expected = np.array([math.log(math.exp(float(v))) for v in source.inputs[:, 0]])
        error = float(np.max(np.abs(original.inputs[:, 0].numpy() - expected)))
        assert error < 1e-14
        rows.append(
            {
                "task_id": item.task_id,
                "source_column": source.inputs[:, 0].tolist(),
                "observed_column": original.inputs[:, 0].tolist(),
                "max_scalar_error": error,
            }
        )
        stream.acknowledge(item.task_id, used_for_training=False)
assert g.run_generation(request, args.out / "saved").attempted == 0
report = {
    "scope": "Two explicit exp-then-log observation tasks, not a sampled LimiX profile",
    "cases": rows,
    "saved_online": "PASS",
    "resume_new_attempts": 0,
    "training": "NOT_RUN",
    "source_law": "caller-declared positive-domain binding",
}
(args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print("Two scalar log and saved/online/archive/resume cases PASS")
