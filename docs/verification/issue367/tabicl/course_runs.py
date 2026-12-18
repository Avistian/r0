"""Reconcile retained training work and gross reservations from checked run histories."""

import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

EARLY = ("10000", "native45", "history-nine")
NEW = ("typed", "blend", "more", "pair", "search")
ALL = (*EARLY, *NEW)
SEEDS = dict(a=36701, b=36702)
STEPS = 10000
BATCH = 4


def amount(attempt):
    value = Decimal(attempt["modeled_usd"])
    if not value.is_finite() or not 0 < value < 2:
        raise ValueError("unbounded reservation")
    return value


def check_run(run, name, letter):
    if (
        run["diagnostic_only"] is not True
        or run["condition"] != f"v2-{name}-{letter}"
        or run["seed"] != SEEDS[letter]
    ):
        raise ValueError("different experiment or seed")
    if (
        run["steps"] != STEPS
        or run["total_steps"] != STEPS
        or [s["step"] for s in run["curve"]] != list(range(0, STEPS + 1, 500))
        or not all(-1 <= v["macro"] <= 1 for v in run["curve"])
    ):
        raise ValueError("incomplete monitor trajectory")
    boundary = 2500 if name in EARLY else 5000
    position = 0
    exports = []
    reservations = run["reservations"]
    if len({step["revision"] for step in reservations}) != 1:
        raise ValueError("inconsistent training revision")
    for step in reservations:
        end = step["end"]
        next_export = (position // boundary + 1) * boundary
        if (
            step["start"] != position
            or position >= STEPS
            or not position <= end <= next_export
            or end % 500
            or step["planned"] is not (end == next_export)
        ):
            raise ValueError("inconsistent segment sequence")
        if step["planned"]:
            tables = BATCH * (end - position)
            if (
                step["measured_tables"] != tables
                or not math.isfinite(step["seconds"])
                or not 0 < step["seconds"] <= 1800
                or not 0 <= step["staging_seconds"] <= 1800
                or not 0 < step["peak_gib"] <= 80
                or not math.isclose(
                    step["tables_per_second"], tables / step["seconds"], abs_tol=0.000001
                )
            ):
                raise ValueError("invalid measured segment")
            if not math.isclose(
                run["curve"][end // 500]["macro"], step["cpu_replay"], abs_tol=0.000001
            ):
                raise ValueError("different endpoint monitor")
            exports.append(step)
        position = end
    if position != STEPS or len(exports) != STEPS // boundary:
        raise ValueError("incomplete inference exports")
    charges = reservations + run["rejected_submissions"]
    if sum(amount(item) for item in charges) != Decimal(run["modeled_total_usd"]):
        raise ValueError("inconsistent run total")
    return exports


def summarize(checked):
    runs = [r for r, _ in checked]
    segments = [s for _, parts in checked for s in parts]
    attempts = [s for r in runs for s in r["reservations"]]
    failed = sum(len(r["rejected_submissions"]) for r in runs)
    measured = sum(s["measured_tables"] for s in segments)
    duration = sum(s["seconds"] for s in segments)
    return dict(
        runs=len(runs),
        total_views=len(runs) * STEPS * BATCH,
        exports=len(segments),
        attempts=len(attempts) + failed,
        rejected=failed,
        partial=len(attempts) - len(segments),
        no_progress=sum(s["start"] == s["end"] for s in attempts),
        measured_views=measured,
        staging_seconds=sum(s["staging_seconds"] for s in segments),
        measured_seconds=duration,
        views_per_second=measured / duration,
        peak_gib=max(s["peak_gib"] for s in segments),
        modeled_total_usd=str(sum(Decimal(r["modeled_total_usd"]) for r in runs)),
    )


def resources(root, names=ALL):
    if not names or len(set(names)) != len(names) or not set(names) <= set(ALL):
        raise ValueError("unknown or repeated populations")
    groups, hashes, first = {}, {}, {}
    validation = set()
    for name in names:
        pair = groups[name] = []
        for letter in SEEDS:
            path = root / f"paper-v2-{name}-{letter}-learning-10000.json"
            raw = path.read_bytes()
            hashes[path.name] = hashlib.sha256(raw).hexdigest()
            run = json.loads(raw)
            pair.append((run, check_run(run, name, letter)))
            validation.add(run["balanced_validation_sha256"])
            if run["initial"] != first.setdefault(letter, run["initial"]):
                raise ValueError("different starting weights for same seed")
    if len(validation) != 1 or len(set(first.values())) != 2:
        raise ValueError("inconsistent monitor or initial weights")
    return dict(
        diagnostic_only=True,
        reported_segments_only=True,
        hashes=hashes,
        populations={k: summarize(v) for k, v in groups.items()},
        combined=summarize([entry for pair in groups.values() for entry in pair]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = resources(args.root)
    with args.out.open("x", encoding="utf-8") as file:
        print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False), file=file)
