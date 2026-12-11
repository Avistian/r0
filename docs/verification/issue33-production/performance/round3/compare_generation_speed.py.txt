"""Alternate identical generation draws across two checkouts using the bounded worker.

Each result retains arrays and archive-member hashes. Timings include generation
and validation, not imports or archive serialization. No hardware is allocated.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


def identity(root: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "python_tree_sha256": digest.hexdigest(),
        "worker_sha256": hashlib.sha256(
            (root / "scripts/bench_family_speed.py").read_bytes()
        ).hexdigest(),
    }


def write(path: Path, value: object) -> None:
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--families", nargs="+", required=True)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0 or args.rows < 2 or args.features < 2:
        parser.error("positive repeats/timeout and dimensions >=2 required")
    roots = {"before": args.before.resolve(), "after": args.after.resolve()}
    sources = {name: identity(root) for name, root in roots.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "RUNNING",
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "visible_cpu_count": os.cpu_count(),
        "sources": sources,
        "families": args.families,
        "rows": args.rows,
        "features": args.features,
        "seed": args.seed,
        "repeats": args.repeats,
        "threads": 1,
        "rss_limit_bytes": 4 * 2**30,
        "timeout_seconds_per_worker": args.timeout,
        "results": [],
        "summary": [],
        "scope": "Fixed draw repeated with alternating order, CPU generation plus full validation; "
        "not different seeds, GPU supply, or a production throughput guarantee.",
    }
    write(args.out / "report.json", report)
    code = (
        "import json,sys; from bench_family_speed import run_case; "
        "print(json.dumps(run_case(json.loads(sys.argv[1]),float(sys.argv[2]))))"
    )
    equality = (
        "training_eligible",
        "actual_shape",
        "array_hashes",
        "recipe_sha256",
        "source_task_id",
    )
    for index, family in enumerate(args.families):
        times: dict[str, list[float]] = {"before": [], "after": []}
        reference: dict[str, Any] | None = None
        for repeat in range(args.repeats):
            for variant in ("before", "after") if repeat % 2 == 0 else ("after", "before"):
                root = roots[variant]
                case = dict(
                    family=family,
                    rows=args.rows,
                    features=args.features,
                    seed=args.seed,
                    limits="production",
                    hash_only=False,
                    rss_bytes=4 * 2**30,
                )
                environment = {
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join([str(root / "scripts"), str(root / "src")]),
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                }
                result = subprocess.run(
                    [sys.executable, "-c", code, json.dumps(case), str(args.timeout)],
                    cwd=root,
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=args.timeout + 30,
                )
                raw = json.loads(result.stdout)
                raw.update(variant=variant, repeat=repeat)
                filename = f"{index:02d}-{repeat}-{variant}.json"
                write(args.out / filename, raw)
                report["results"].append(filename)
                if raw["status"] != "COMPLETED":
                    report["status"] = "INCOMPLETE"
                    write(args.out / "report.json", report)
                    raise SystemExit(f"Stopped at {family}: {raw['status']}; evidence retained")
                fingerprint = {key: raw[key] for key in equality}
                fingerprint["archive_members"] = raw["archive"]["members"]
                reference = fingerprint if reference is None else reference
                if fingerprint != reference:
                    report["status"] = "IDENTITY_MISMATCH"
                    write(args.out / "report.json", report)
                    raise SystemExit(f"Stopped at {family}: output or archive changed")
                elapsed = raw["stage_seconds"]["generation_validation"]
                times[variant].append(elapsed)
                print(f"{family} repeat={repeat} {variant}: {elapsed:.6f}s, identical", flush=True)
                write(args.out / "report.json", report)
        before, after = (statistics.median(times[name]) for name in ("before", "after"))
        report["summary"].append(
            {
                "family": family,
                "before_seconds": times["before"],
                "after_seconds": times["after"],
                "median_before": before,
                "median_after": after,
                "speedup": before / after,
                "every_after_below_one_second": max(times["after"]) < 1,
                "ranges_separated": max(times["after"]) < min(times["before"]),
                "output_and_archive_equality": True,
            }
        )
        write(args.out / "report.json", report)
    if {name: identity(root) for name, root in roots.items()} != sources:
        report["status"] = "SOURCE_CHANGED"
    else:
        report["status"] = "COMPLETED"
    write(args.out / "report.json", report)
    raise SystemExit(0 if report["status"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
