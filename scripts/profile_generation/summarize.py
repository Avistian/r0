"""Summarize retained diagnostic events without hiding refusals or skipped cases."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    events = [json.loads(line) for line in (args.source / "events.jsonl").read_text().splitlines()]
    stages = [row for row in events if "case" in row and row["device"] in ("cpu", "cuda")]
    summary = {
        "scope": "single diagnostic timing per case; not sustained throughput",
        "route_statuses": {
            device: dict(Counter(r["status"] for r in stages if r["device"] == device))
            for device in ("cpu", "cuda")
        },
        "cpu_profiles": dict(Counter(r["status"] for r in events if r["device"] == "cpu-profile")),
        "parallel": [r for r in events if r.get("stage") == "parallel"],
        "kernel_profiles": [
            {k: v for k, v in r.items() if k != "operators"}
            for r in events
            if r.get("stage") == "kernel-profile"
        ],
        "errors": dict(Counter(r.get("error", "") for r in events if r["status"] == "ERROR")),
    }
    (args.destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = [
        "case",
        "name",
        "device",
        "status",
        "stage",
        "admission_seconds",
        "generation_seconds",
        "validation_seconds",
        "save_seconds",
        "reload_seconds",
        "archive_bytes",
        "cuda_peak_allocated",
        "error",
    ]
    # Keep each reviewer-readable shard below the repository's text file limit.
    for i in range(0, len(stages), 50):
        with (args.destination / f"matrix-{i // 50:02d}.csv").open("w") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(stages[i : i + 50])
    for name in ("events.jsonl", "schedule.json"):
        (args.destination / (name + ".gz")).write_bytes(
            gzip.compress((args.source / name).read_bytes(), mtime=0)
        )
    for name in ("environment.json", "completion.json"):
        path = args.source / name
        if path.exists():
            (args.destination / name).write_bytes(path.read_bytes())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
