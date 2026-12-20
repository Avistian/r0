"""Measure real BF16 training. This CLI is separate from the CPU supply test."""

import argparse
import json
from pathlib import Path

from . import gpu_budget, modal_cpu

PAYLOAD = (
    *modal_cpu.PAYLOAD,
    "scripts/mixture367/tabicl_optimization.py",
    "scripts/mixture367/tabicl_recompute.py",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-ledger", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--phase",
        choices=(
            "resident",
            "stages",
            "operators",
            "storage",
            "sizes",
            "lengths",
            "coverage",
            "batch4",
            "batch25",
            "batch60",
            "live",
            "live25",
            "live60",
            "mixed4",
            "mixed25",
            "mixed60",
            "flex4",
            "reuse4",
            "tail4",
            "exact4",
            "sweep",
            "law",
            "queries",
            "regional",
            "candidate",
            *gpu_budget.CHAINS,
            *gpu_budget.STREAM,
            *gpu_budget.LONG,
            "packed24",
            "feeder",
            "gate",
            "variable16",
            "variable24",
            "variable32",
            "shared24",
            "rates4",
            "ramp4",
        ),
        required=True,
    )
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args(argv)
    if not args.submit:
        print(
            json.dumps(
                dict(
                    resources=gpu_budget.resources(args.phase),
                    usd=str(gpu_budget.maximum_usd(args.phase)),
                )
            )
        )
        return 0
    return modal_cpu.launch(
        args,
        gpu_budget.reserve,
        name="r0-graph-supply-a100",
        payload=PAYLOAD,
        module="graph_supply.a100",
        environment=gpu_budget.environment(
            compile_graphs=args.phase
            in (
                "sweep",
                "feeder",
                "gate",
                "law",
                "packed24",
                "queries",
                "regional",
                "candidate",
                *gpu_budget.CHAINS,
                *gpu_budget.STREAM,
                *gpu_budget.LONG,
            )
        ),
        torch_spec="torch==2.15.0",
    )


if __name__ == "__main__":
    raise SystemExit(main())
