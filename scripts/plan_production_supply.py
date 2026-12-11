"""Compare finite GPU supply scenarios using caller-provided rates and prices.

Usage: PYTHONPATH=src python scripts/plan_production_supply.py scenario.json --out plan.json
No hardware is allocated, and estimates are never labeled as qualification.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from r0.modules.delivery import (
    ProductionSupplyBudget,
    ProductionSupplyRates,
    plan_production_supply,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    document = json.loads(args.scenario.read_text())
    plan = plan_production_supply(
        ProductionSupplyRates(**document["rates"]), ProductionSupplyBudget(**document["budget"])
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(asdict(plan), indent=2, allow_nan=False) + "\n")
    print(f"{plan.status}: selected={plan.selected_mode or 'none'}")
    print("mode | feasible | prefill datasets | prepare seconds | disk GiB | estimated cost")
    for candidate in plan.candidates:
        print(
            f"{candidate.mode} | {candidate.feasible} | {candidate.prefill_datasets} | "
            f"{candidate.preparation_seconds:.1f} | {candidate.storage_bytes / 1024**3:.2f} | "
            f"{candidate.estimated_cost:.4f}"
        )
        for reason in candidate.reasons:
            print(f"  {reason}")


if __name__ == "__main__":
    main()
