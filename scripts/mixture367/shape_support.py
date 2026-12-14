"""Measure checkpoint exposure and E2 matching capacity without selecting a new pool."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .producer_sizing import checked
from .verify_supply import context_labels

EVIDENCE = Path(__file__).resolve().parents[2] / "docs/verification/issue367/producer-sizing/final"
ARMS = ("native", "history", "revised-split", "nine-wide", "equal-weight")
IDENTITIES = ("identity", "source_sha256", "sha256")


def shape(row):
    return row["task_type"], row["classes"], row["active"], row["shape"]


def compare(reference, candidate):
    """Count maximum exact matches in disjoint shape bins, using each slot once."""
    if not reference or len(reference) != len(candidate):
        raise ValueError("unmatched exposure")
    for group in (reference, candidate):
        if any(len({row[k] for row in group}) != len(group) for k in IDENTITIES):
            raise ValueError("duplicate identity, source or payload")
    known = {row[k] for row in reference for k in IDENTITIES}
    eligible = [row for row in candidate if not any(row[k] in known for k in IDENTITIES)]
    capacity = Counter(map(shape, reference))

    def matches(rows):
        return (capacity & Counter(map(shape, rows))).total()

    def observed(r):
        return (*shape(r), r["observed"])

    detailed = Counter(map(observed, reference))

    def strict_matches(rows):
        return (detailed & Counter(map(observed, rows))).total()

    widths = Counter(row["active"] for row in candidate)
    widths.subtract(row["active"] for row in reference)
    delta = sum(w * n for w, n in widths.items())
    shared = {r["source_sha256"] for r in reference} & {r["source_sha256"] for r in candidate}
    families = sorted({r["family"] for r in candidate})
    return dict(
        query_targets=1024 * len(candidate),
        feature_cells_delta=4096 * delta,
        excess_by_width={str(k): n for k, n in widths.items() if n},
        regression=sum(r["task_type"] == "regression" for r in candidate),
        above_256=sum(r["active"] > 256 for r in candidate),
        reference_feature_cells=4096 * sum(r["active"] for r in reference),
        reference_regression=sum(r["task_type"] == "regression" for r in reference),
        matched_shapes=matches(candidate),
        matched_observed=strict_matches(candidate),
        eligible_observed=strict_matches(eligible),
        observed_by_family={
            f: strict_matches(r for r in eligible if r["family"] == f) for f in families
        },
        shared_sources=len(shared),
        eligible_replacements=matches(eligible),
        by_family={f: matches(r for r in eligible if r["family"] == f) for f in families},
    )


def scheduled(root, arm):
    """Read exactly the ledger pinned by the published S1 CPU evidence."""
    published = (EVIDENCE / f"{arm}-published.json").read_bytes()
    receipt = json.loads(published)
    folder = root / arm / "pool"
    if (
        (folder / "published.json").read_bytes() != published
        or receipt["arm"] != arm
        or receipt["seed"] != 36701
        or receipt["status"] != "READY"
        or receipt["tasks"] != 10000
        or receipt["examples"] != 10240000
        or any((b["rows"], b["context"]) != (4096, 3072) for b in receipt["blocks"])
    ):
        raise ValueError("unexpected S1 receipt")
    raw = checked(folder / "selection.jsonl", receipt["ledger"])
    tasks = json.loads(checked(folder / "ready/schedule.json", receipt["schedule"]))["tasks"]
    rows = sorted(
        (r for r in map(json.loads, raw.splitlines()) if r["decision"] == "scheduled"),
        key=lambda r: r["slot"],
    )
    if (
        len(rows) != 10000
        or len(tasks) != 10000
        or any(
            r["slot"] != i
            or not r["accepted"]
            or not r["selected"]
            or (r["identity"], r["sha256"], r["family"])
            != (t["identity"], t["sha256"], t["stratum"])
            for i, (r, t) in enumerate(zip(rows, tasks, strict=True))
        )
    ):
        raise ValueError("unexpected scheduled order")
    for row in rows:
        row["observed"] = context_labels(folder / "ready", row)
    return rows


def report(root):
    base = scheduled(root, "native")
    if {r["family"] for r in base} != {"graph-augmented"}:
        raise ValueError("expected single native reference family")
    comparisons = {}
    for arm in ARMS[1:]:
        donor = scheduled(root, arm)
        comparisons[arm] = {
            str(step): compare(base[: step * 4], donor[: step * 4])
            for step in (625, 1250, 1875, 2500)
        }
    return dict(
        version="issue367-shapes-v1",
        reference="native",
        seed=36701,
        status="SCHEDULE_ONLY",
        launch_authorized=False,
        comparisons=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.root)
    args.out.mkdir()
    for arm, steps in result.pop("comparisons").items():
        with (args.out / f"{arm}.json").open("x") as stream:
            print(
                json.dumps(
                    dict(**result, arm=arm, steps=steps), sort_keys=True, indent=2, allow_nan=False
                ),
                file=stream,
            )
