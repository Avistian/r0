"""Measure whether fresh CPU generation keeps up with the current GPU trainer."""

import argparse
import logging
from pathlib import Path

from r0.modules.delivery import run_supply_experiment

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = run_supply_experiment(
        args.out, device=args.device, max_seconds=args.seconds, repetitions=args.repetitions
    )
    print((args.out / "report.md").read_text(), flush=True)
    raise SystemExit(0 if result["status"] == "COMPLETED" else 1)
