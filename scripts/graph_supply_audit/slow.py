"""Reproduce the slowest typed-binary frames from the production profile at full width."""

import argparse
import json
from pathlib import Path

from graph_supply import graph, plan, scheduled
from graph_supply.measure import isolate


def prompts(path):
    with path.open() as f:
        samples = [r for r in map(json.loads, f) if r["section"] == "attempt" and "profile" in r]

    def cost(row):
        return sum(own for key, _, own, _ in row["profile"]["hot"] if "method torch.cdist" in key)

    for row in sorted(samples, key=cost, reverse=True)[:32]:
        yield plan.Job(row["slot"], row["group"], row["classes"], 4096, row["address"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    args = parser.parse_args()
    graph.install(args.upstream)
    for job, record in isolate(
        scheduled.paired, prompts(args.measurements), workers=1, memory=2200, timeout=1400
    ):
        print(
            json.dumps(dict(**vars(job), version=graph.VERSION, **record), allow_nan=False),
            flush=True,
        )
