"""Measure whether fresh CPU generation keeps up with the current GPU trainer."""

import argparse
import json
import logging
from pathlib import Path

from r0.modules.delivery import Manifest, run_supply_experiment
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--target-run",
        type=Path,
        help="Prepared-training run JSON: exact manifest/model and resource limits",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--min-datasets", type=int, default=256)
    args = parser.parse_args()
    manifest = training = None
    attempt_budgets = None
    storage = 5 * 2**30
    if args.target_run is not None:
        document = json.loads(args.target_run.read_text())
        manifest = Manifest.from_document(document["manifest"])
        values = document["training"]
        values["model"] = LearnerConfig(**values["model"])
        training = TrainingConfig(**values)
        storage = document["storage_bytes"]
        attempt_budgets = document.get("benchmark_budgets", {}).get("supply")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = run_supply_experiment(
        args.out,
        device=args.device,
        max_seconds=args.seconds,
        repetitions=args.repetitions,
        manifest=manifest,
        training_config=training,
        batch_sizes=tuple(args.batch_sizes) if args.batch_sizes is not None else None,
        min_datasets=args.min_datasets,
        storage_bytes=storage,
        attempt_budgets=attempt_budgets,
    )
    print((args.out / "report.md").read_text(), flush=True)
    raise SystemExit(0 if result["status"] == "COMPLETED" else 1)
