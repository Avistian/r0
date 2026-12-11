"""Run the issue-33 delivery comparison locally or in a user-started Colab runtime."""

import argparse
import json
from pathlib import Path
from typing import Any

from r0.modules.delivery import Manifest, run_delivery_experiment
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--target-run",
        type=Path,
        help="Explicit manifest, learner, batch and storage configuration",
    )
    args = parser.parse_args()
    settings: dict[str, Any] = {}
    if args.target_run:
        document = json.loads(args.target_run.read_text())
        values = document["training"]
        if args.device is not None and args.device != values["device"]:
            parser.error("--device conflicts with target-run training device")
        values["model"] = LearnerConfig(**values["model"])
        settings = {
            "manifest": Manifest.from_document(document["manifest"]),
            "training_config": TrainingConfig(**values),
            "batch_datasets": document["batch_datasets"],
            "storage_bytes": document["storage_bytes"],
            "attempt_budgets": document.get("benchmark_budgets", {}).get("delivery"),
        }
    result = run_delivery_experiment(
        args.out,
        device=args.device or "cpu",
        max_seconds=args.seconds,
        repetitions=args.repetitions,
        **settings,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("status", "seconds", "recommendation", "hosted_execution")
            },
            indent=2,
        )
    )
    raise SystemExit(0 if result["status"] == "COMPLETED" else 1)
