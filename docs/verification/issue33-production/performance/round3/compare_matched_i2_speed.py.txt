"""Alternate one retained successful I2 draw across two unchanged source trees."""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

from r0_i2_comparison_request import source_identity


def write(path: Path, value: object) -> None:
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=174)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--schema-report", type=Path)
    parser.add_argument("--native-reference", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    packet = json.loads(args.baseline_report.read_text())
    selected = [row for row in packet["results"] if row["seed"] == args.seed]
    if len(selected) != 1 or selected[0]["status"] != "ACCEPTED":
        parser.error("requires exactly one previously accepted baseline seed")
    reference = selected[0]
    roots = {"before": args.before.resolve(), "after": args.after.resolve()}
    identities = {name: source_identity(root) for name, root in roots.items()}
    if identities["before"] != packet["r0_source_sha256"]:
        parser.error("before source differs from the retained baseline")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "RUNNING",
        "source_trees": identities,
        "source_heads": {
            name: subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip()
            for name, root in roots.items()
        },
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "baseline_report_sha256": hashlib.sha256(args.baseline_report.read_bytes()).hexdigest(),
        "seed": args.seed,
        "task": packet["task"],
        "scope": "One fixed successful draw repeated, not all seeds or a prior-equivalence claim",
        "results": [],
    }
    write(args.out / "report.json", report)
    timings: dict[str, list[float]] = {name: [] for name in roots}
    for repeat in range(args.repeats):
        for variant in ("before", "after") if repeat % 2 == 0 else ("after", "before"):
            target = args.out / f"{repeat}-{variant}"
            command = [
                sys.executable,
                str(Path(__file__).with_name("benchmark_tabicl_reference.py")),
                "--checkout",
                packet["source_checkout"],
                "--r0-checkout",
                str(roots[variant]),
                "--out",
                str(target),
                "--task",
                packet["task"],
                "--seeds",
                str(args.seed),
                "--rows",
                str(packet["requested_rows"]),
                "--features",
                str(packet["requested_features"]),
                "--timeout",
                str(packet["worker_timeout_includes_setup_seconds"]),
                "--rss-mib",
                str(packet["rss_limit_bytes"] // 1024**2),
                "--schema-report",
                str(args.schema_report or packet["schema_alignment"]["traced_report"]),
                "--schema-reference",
                str(args.native_reference or packet["schema_alignment"]["untraced_report"]),
            ]
            for option, value in packet["r0_declared_admission_budgets"].items():
                command += ["--" + option, str(value)]
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=packet["worker_timeout_includes_setup_seconds"] + 60,
            )
            (args.out / f"{repeat}-{variant}.log").write_text(process.stdout + process.stderr)
            if not (target / "report.json").exists():
                report["status"] = "HARNESS_FAILED"
                write(args.out / "report.json", report)
                raise SystemExit("No worker packet; harness log retained")
            result = json.loads((target / "report.json").read_text())
            if len(result["results"]) != 1:
                report["status"] = "HARNESS_FAILED"
                write(args.out / "report.json", report)
                raise SystemExit("Expected one retained worker result")
            row = result["results"][0]
            same = all(
                row.get(key) == reference.get(key)
                for key in (
                    "arrays_sha256",
                    "source_task_id",
                    "shape",
                    "target_shape",
                    "dtype",
                    "active_features",
                    "target_unique",
                    "class_coverage",
                )
            )
            report["results"].append(
                {
                    "variant": variant,
                    "repeat": repeat,
                    "packet": str(target),
                    "status": result["status"],
                    "identity_equal": same,
                    "generation_seconds": row.get("generation_wall_seconds"),
                }
            )
            if process.returncode or result["status"] != "COMPLETED" or not same:
                report["status"] = "FAILED_OR_CHANGED_OUTPUT"
                write(args.out / "report.json", report)
                raise SystemExit("Stopped; failed or changed output retained")
            elapsed = row["generation_wall_seconds"]
            timings[variant].append(elapsed)
            write(args.out / "report.json", report)
            print(f"{repeat} {variant}: {elapsed:.6f}s, identical", flush=True)
    if identities != {name: source_identity(root) for name, root in roots.items()}:
        report["status"] = "SOURCE_CHANGED"
    else:
        report.update(status="COMPLETED", timings=timings)
        medians = {name: statistics.median(values) for name, values in timings.items()}
        report.update(medians=medians, speedup=medians["before"] / medians["after"])
    write(args.out / "report.json", report)
    if report["status"] != "COMPLETED":
        raise SystemExit("Source changed; measurement rejected")


if __name__ == "__main__":
    main()
