"""Pair the two local 1M rehearsals and the earlier TabICL-like 15k checkpoints."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from graph_supply import on_track, review_rules

from . import curve, paired, paired_metrics, price_run, roc, scorecard

EARLIER = (36701, 36702)


def overlap(left, right):
    """Report source and feature overlap on different axes. Never sum as one trajectory."""
    a, b = set(left.values()), set(right.values())
    if not left or not len(left) == len(right) == len(a) == len(b):
        raise ValueError("unmatched or repeated input inventory")
    shared = len(a & b)
    addresses = sum(k in left for k in right)
    exact = sum(left.get(k) == v for k, v in right.items())
    return dict(
        tables_each=len(left),
        shared_addresses=addresses,
        shared_features=shared,
        same_address_and_features=exact,
        same_address_changed_features=addresses - exact,
        same_features_changed_address=shared - exact,
        distinct_features_across_runs=len(a) + len(b) - shared,
    )


def inputs(root, summary):
    """Read each cumulative stage journal only once, after authenticating the final call."""
    attempts = price_run.table(summary, "attempts")
    out = {}
    for s in "ABC":
        jobs = [q for q in attempts if q["stage"] == s and not int(q["exit_code"])]
        job = jobs[-1]["job"]
        expected = sum(int(q["delivered"]) for q in jobs)
        folder = root / job
        outcome = json.loads((folder / "result.json").read_bytes())
        log = folder / "events.jsonl"
        if (
            outcome["exit_code"] != 0
            or outcome["app"] != jobs[-1]["app"]
            or on_track.file_digest(log) != outcome["files"][job + "/events.jsonl"]
        ):
            raise ValueError("changed stage journal")
        applied = seen = 0
        with log.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["section"] != "update":
                    continue
                seen += row["count"]
                if row["stage"] != s or row["cursor"] != seen:
                    raise ValueError("unverified chronological prefix")
                for a, digest in zip(row["addresses"], row["features"], strict=True):
                    if a in out or len(digest) != 64:
                        raise ValueError("invalid input address or digest")
                    out[a] = bytes.fromhex(digest)
                if row["stepped"]:
                    applied += row["window"]
        if seen != expected or applied != expected:
            raise ValueError("incomplete learner count")
    if len(out) != 1_000_000:
        raise ValueError("incomplete input inventory")
    return out


def aligned(left, right, anchors=paired.ANCHORS):
    def keyed(rows):
        ref = {int(r["tables"]): r for r in rows}
        if len(ref) != len(rows) or not set(anchors) <= ref.keys():
            raise ValueError("missing or duplicate anchor")
        return ref

    a, b = keyed(left), keyed(right)
    panel = a[0]["panel_sha256"]
    if not panel or a[0]["weights_sha256"] != b[0]["weights_sha256"]:
        raise ValueError("mismatched initial weights")
    for n in anchors:
        if panel != a[n]["panel_sha256"] or panel != b[n]["panel_sha256"]:
            raise ValueError("mismatched development panel")
        yield a[n], b[n]


def observation(folder, name, reference=None):
    """Only derived per-split statistics are read. Return an aggregate and the private pairs."""
    d = json.loads((folder / "A.json").read_bytes())
    sha = d["sha256"]
    rows = scorecard.details(folder, sha)
    q = d["scores"]
    metrics = scorecard.aggregate(rows)
    rank = roc.read(folder, sha)
    rows = paired_metrics.with_rank(rows, rank["rows"])
    flat = {f"{t}_{k}": v for t, f in q["by_task"].items() for k, v in f.items()}
    for t in roc.TASKS:
        flat[t + "_auc"] = rank[t]["auc"]
    if reference is not None and (
        sha != reference["snapshot_sha256"]
        or d["weights"] != reference["weights_sha256"]
        or q["panel"] != reference["panel_sha256"]
        or not math.isclose(q["loss"], float(reference["relative_loss"]))
        or any(not math.isclose(v, float(reference[k])) for k, v in flat.items())
    ):
        raise ValueError("scores differ from the frozen reference")
    return dict(
        arm=name,
        tables=int(reference["tables"]) if reference else None,
        updates=int(reference["updates"]) if reference else 15000,
        relative_loss=q["loss"],
        **flat,
        **metrics,
        weights=d["weights"],
        panel=q["panel"],
    ), rows


def _readings(rows, baseline):
    groups = paired.index(rows)[1]
    other = paired.index(baseline)[1]
    return {
        t: [v - other[key] for key, v in groups.items() if key[0] == t] for t in review_rules.TASKS
    }


def contrast(a, b):
    """Later minus earlier. Keep the resampling unit at the dataset level."""
    x, left = a
    y, right = b
    if x["panel"] != y["panel"]:
        raise ValueError("unmatched contrast")
    by_dataset = paired.contrast(left, right)
    if not math.isclose(
        by_dataset[-1]["delta"], y["relative_loss"] - x["relative_loss"], abs_tol=2e-6
    ):
        raise ValueError("reconstructed loss differs from aggregate")
    data = _readings(right, left)
    for record in by_dataset:
        ds = data.get(record["task"]) or [v for part in data.values() for v in part]
        yield dict(
            earlier=x["arm"],
            later=y["arm"],
            before=x["tables"],
            after=y["tables"],
            **record,
            median=float(np.median(ds)),
            largest_improvement=min(ds),
            largest_decline=max(ds),
        )


def dataset_changes(a, b):
    """Expose anonymized changes, including difficult cases in both directions."""
    _, left = a
    _, right = b
    splits, base = paired.index(left)
    check, test = paired.index(right)
    if check != splits:
        raise ValueError("different development splits")
    for task, num in sorted(base):
        k = task, num
        yield dict(task=task, number=num, control=base[k], rising=test[k], delta=test[k] - base[k])


def emit(folder, name, records):
    points = list(records)
    with (folder / (name + ".csv")).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=points[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)


def compare(control, rising, left, right, out):
    reference = price_run.table(left, "reference")
    changed = price_run.table(right, "reference")
    matches = list(aligned(reference, changed))
    observations = []
    paired_rows = []
    for base, new in matches:
        readings = []
        for r, root, label in ((base, control, "control"), (new, rising, "rising")):
            folder = curve.location(root, r["stage"], int(r["stage_tables"]))
            item = observation(folder, label, r)
            observations.append(item[0])
            readings.append(item)
        paired_rows.extend(contrast(*readings))
    by_table = list(dataset_changes(*readings))
    secondary = list(paired_metrics.compare(*readings))
    for seed in EARLIER:
        previous = observation(control / "previous" / str(seed), "15k-" + str(seed))
        observations.append(previous[0])
        for final in readings:
            paired_rows.extend(contrast(previous, final))
            secondary.extend(paired_metrics.compare(previous, final))
    for s in ("control", "rising"):
        pts = [x for x in observations if x["arm"] == s]
        if len(pts) != len(paired.ANCHORS) or any(
            x["tables"] != n for x, n in zip(pts, paired.ANCHORS, strict=True)
        ):
            raise ValueError("incomplete anchors")
    emit(out, "anchors", observations)
    emit(out, "differences", paired_rows)
    emit(out, "metrics", secondary)
    emit(out, "datasets", by_table)
    emit(out, "costs", price_run.estimate(left, right))
    emit(out, "overlap", [overlap(inputs(control, left), inputs(rising, right))])
    files = [
        out / f"{n}.csv"
        for n in ("anchors", "differences", "metrics", "datasets", "costs", "overlap")
    ]
    digest = dict(
        control=on_track.file_digest(left / "summary.json"),
        rising=on_track.file_digest(right / "summary.json"),
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )
    with (out / "comparison.json").open("x") as stream:
        json.dump(digest, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "rising", "left", "right", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    compare(**vars(args))


if __name__ == "__main__":
    main()
