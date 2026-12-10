"""Run the issue-33 delivery comparison locally or in a user-started Colab runtime."""

import argparse
import json
from pathlib import Path

from r0.modules.delivery import run_delivery_experiment

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    result = run_delivery_experiment(
        args.out, device=args.device, max_seconds=args.seconds, repetitions=args.repetitions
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
