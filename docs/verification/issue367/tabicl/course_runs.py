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


def linked(record, reports, names):
    required = {f"paper-v2-{name}-{letter}" for name in names for letter in SEEDS}
    if set(reports) - {"released"} != required:
        raise ValueError("unexpected set of paired reports")
    for run in required:
        if record["hashes"][run + "-learning-10000.json"] != reports[run]["training"]:
            raise ValueError("inconsistent training identity")


def paired(trial, count):
    point = trial.get("mean", trial.get("gain"))
    seeds = trial["per_seed"]
    a, b = trial["interval"]
    if (
        trial.get("tables", count) != count
        or len(seeds) != 2
        or not -2 <= a <= b <= 2
        or not all(-2 <= v <= 2 for v in seeds)
        or not math.isclose(sum(seeds) / 2, point, abs_tol=0.00000002)
    ):
        raise ValueError("inconsistent paired effects")
    return dict(count=count, change=point, seeds=seeds, interval=[a, b])


def transfer(full, subset, effects):
    if (
        not all(r["diagnostic_only"] is True for r in (full, subset, effects))
        or any(r["split"] != "synthetic development" for r in (full, subset))
        or effects["split"] != "development"
        or effects["frozen_primary"] is not None
        or effects["scale"] != "paper"
        or effects["seeds"] != list(SEEDS.values())
        or effects["candidate"] != "typed"
        or effects["control"] != "10000"
    ):
        raise ValueError("expected paired development analysis")
    if (
        set(full["reports"]) != {"released", *effects["reports"]}
        or full["reports"] != subset["reports"]
        or full["receipt_sha256"] != subset["receipt_sha256"]
    ):
        raise ValueError("compared different graphs")
    key = "paper-v2-typed-minus-10000"
    return dict(
        same=paired(full["paired"][key]["overall"], 192),
        unseen=paired(
            subset["paired"][key]["no_matches"], subset["groups"]["no_matches"]["tables"]
        ),
        other=paired(effects["independent_mechanisms"], 192),
        real=paired(effects["development_effects"]["10000"], 48),
    )


def load(folder, files, measured=None):
    """Build the teaching appendix without reading any private predictions or provider IDs."""

    def read(name):
        raw = (folder / name).read_bytes()
        files[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    results = resources(folder, ALL if measured is not None else (*EARLY, "typed"))
    files.update(results["hashes"])
    effects = read("paper-typed-effect.json")
    linked(results, effects["reports"], ("10000", "typed"))
    results["transfer"] = transfer(
        read("graph-contrast-typed.json"), read("graph-overlap-typed.json"), effects
    )
    if measured is not None:
        linked(results, measured["reports"], ("10000", *NEW))
        contrast = measured["decision"]["scores"]["typed"]["vs_control"]["gain"]
        if not math.isclose(contrast, results["transfer"]["real"]["change"], abs_tol=1e-8):
            raise ValueError("different development effect for all graphs")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = resources(args.root)
    with args.out.open("x", encoding="utf-8") as file:
        print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False), file=file)
