"""Read an explicitly bounded local coverage pilot; never select/filter its tasks."""

import argparse
import json
from pathlib import Path

from r0.modules import generation as g


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="existing local coverage output directory")
    parser.add_argument("--shards", type=int, nargs="+", required=True)
    parser.add_argument("--max-tasks", type=int, default=256)
    parser.add_argument("--max-bytes", type=int, default=64 * 1024**2)
    args = parser.parse_args()
    plan_path = args.output / "coverage-plan.json"
    if plan_path.stat().st_size > 8 * 1024**2:
        raise ValueError("coverage manifest exceeds the 8 MiB limit")
    plan = g.coverage_plan_from_json(plan_path.read_text())
    report = g.inspect_coverage_pilot(
        plan, args.output, tuple(args.shards), max_tasks=args.max_tasks, max_bytes=args.max_bytes
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
