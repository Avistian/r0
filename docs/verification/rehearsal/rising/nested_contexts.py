"""Repeat only the development classification tasks that can supply 60,000 labels.

Hold questions and dataset membership fixed at all three lengths. Work locally,
outside the validation gates. Keep row and split fingerprints out of the report.
"""

import argparse
import json
import math
import time
from pathlib import Path
from statistics import fmean

import torch
from comparison_lesson import csv_rows
from graph_supply import dev_panel, dev_worker, on_track, review_rules
from reference_export import COUNTS, metadata
from rehearsal import curve, scorecard

CAPS = tuple(review_rules.CAPS[s] for s in "ABC")
METRICS = ("relative_loss", "log_loss")
IDENTITY = (
    "number",
    "task",
    "split",
    "questions",
    "context",
    "support",
    "identity",
    "constant_loss",
)


def reduce_points(rows, expected):
    """Match the official long-context aggregate before reporting differences."""
    ordered = sorted(rows, key=lambda r: (r["context"], r["number"], r["split"]))
    numbers = sorted({r["number"] for r in rows})
    layout = [(cap, i, s) for cap in CAPS for i in numbers for s in (0, 1)]
    if (
        len(numbers) != 5
        or [(r["context"], r["number"], r["split"]) for r in ordered] != layout
        or len({r["identity"] for r in ordered}) != len(layout)
    ):
        raise ValueError("unmatched long-context grids")
    longest = {(r["number"], r["split"]): r for r in ordered if r["context"] == CAPS[-1]}
    if (
        len({r["questions"] for r in longest.values()}) != 10
        or sum(r["task"] == "binary" for r in longest.values()) != 8
    ):
        raise ValueError("unexpected question sets or tasks")
    for r in ordered:
        ref = longest[r["number"], r["split"]]
        prefixes = {str(n): ref["support"][str(n)] for n in CAPS if n <= r["context"]}
        if (
            r["questions"] != ref["questions"]
            or r["support"] != prefixes
            or r["task"] != ref["task"]
            or r["task"] not in ("binary", "multiclass")
            or not 0 <= r["log_loss"] < math.inf
            or not 0 < r["constant_loss"] < math.inf
            or not math.isclose(r["relative_loss"], r["log_loss"] / r["constant_loss"])
        ):
            raise ValueError("unmatched nested context or invalid loss")
    full = fmean(r["relative_loss"] for r in longest.values())
    if not math.isclose(full, expected, rel_tol=1e-6, abs_tol=1e-7):
        raise ValueError("60k split scores disagree with review")
    out = []
    for a, b in zip(ordered[::2], ordered[1::2], strict=True):
        if a["task"] != b["task"]:
            raise ValueError("different tasks across splits")
        out.append(
            dict(
                context=a["context"],
                number=a["number"],
                task=a["task"],
                **{k: (a[k] + b[k]) / 2 for k in METRICS},
            )
        )
    return out


def compare(control, rising, expected):
    """One vote per dataset. Report sensitivity to dropping any one of the five."""
    a = reduce_points(control, expected["control"])
    b = reduce_points(rising, expected["rising"])
    for x, y in zip(
        sorted(control, key=lambda q: q["identity"]),
        sorted(rising, key=lambda q: q["identity"]),
        strict=True,
    ):
        if any(x[k] != y[k] for k in IDENTITY):
            raise ValueError("unpaired contexts across runs")
    result = []
    for cap in CAPS:
        for metric in reversed(METRICS):
            first = [q[metric] for q in a if q["context"] == cap]
            last = [q[metric] for q in b if q["context"] == cap]
            change = [y - x for x, y in zip(first, last, strict=True)]
            loo = [fmean(change[:i] + change[i + 1 :]) for i in range(len(change))]
            result.append(
                dict(
                    context=cap,
                    metric=metric,
                    control=fmean(first),
                    rising=fmean(last),
                    delta=fmean(change),
                    better=sum(x < 0 for x in change),
                    worse=sum(x > 0 for x in change),
                    tied=change.count(0.0),
                    drop_one=[min(loo), max(loo)],
                    by_dataset=change,
                )
            )
    return result


def source(arm, summary):
    meta = metadata(arm, summary)
    manifest = json.loads((summary / "summary.json").read_bytes())["files"]
    rows = csv_rows(summary, manifest, "transfer")
    [reading] = [r for r in rows if r["stage"] == r["scope"] == "C"]
    if (
        reading["weights"] != meta["weights"]
        or reading["panel"] != review_rules.PANELS["C"]
        or int(reading["datasets_at_cap"]) != 5
    ):
        raise ValueError("incorrect long-context endpoint")
    return meta, float(reading["at_cap"])


def measure(arm, root, summary, tables):
    meta, expected = source(arm, summary)
    folder = curve.location(root, "C", COUNTS[arm][-1])
    heads = dev_worker.restore(folder / "init.pt", meta["snapshot"])
    states = {name: heads[k].state_dict() for k, name in on_track.HEADS.items()}
    if on_track.fingerprint(states) != meta["weights"]:
        raise ValueError("changed final model")
    known = {q["identity"]: q for q in scorecard.details(folder, meta["snapshot"])}
    selected = {
        i for i, s in dev_panel.descriptors("C") if s.rows >= CAPS[-1] + review_rules.QUERIES
    }
    if len(selected) != 5:
        raise ValueError("changed panel sizes")
    start = time.monotonic()
    rows = []
    for scope in "ABC":
        keys = []
        for i, k, e in dev_panel.episodes(tables, scope):
            keys.append((i, k, e.episode_id))
            if i not in selected:
                continue
            view = e.predictor_view()
            if view.context_count != review_rules.CAPS[scope] or not view.classes:
                raise ValueError("changed long task")
            if scope == "A":
                saved = known[e.episode_id]
                scores = {s: saved[s] for s in (*METRICS, "constant_loss")}
            else:
                x = dev_panel.predict(heads[True], view)
                scores = dev_panel.metrics(view.context_targets, view.classes, e.query_targets, x)
            support = {
                str(n): review_rules.digest([r.id for r in view.context[:n]])
                for n in CAPS
                if n <= view.context_count
            }
            questions = review_rules.digest([i, view.query_ids, view.classes])
            rows.append(
                dict(
                    number=i,
                    task=view.task_type,
                    split=k,
                    identity=e.episode_id,
                    questions=questions,
                    support=support,
                    context=view.context_count,
                    **scores,
                )
            )
            print(
                f"{arm} {scope} dataset={i} split={k} seconds={time.monotonic() - start:.1f}",
                flush=True,
            )
        if review_rules.digest([review_rules.VERSION, scope, keys]) != review_rules.PANELS[scope]:
            raise ValueError("changed development identities")
    reduce_points(rows, expected)
    return dict(model=meta, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    collect = sub.add_parser("measure")
    collect.add_argument("--arm", choices=COUNTS, required=True)
    collect.add_argument("--threads", type=int, choices=range(1, 13), default=4)
    for p, names in (
        (collect, "root summary tables"),
        (sub.add_parser("report"), "control rising left right"),
    ):
        for k in (names + " out").split():
            p.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    if a.action == "measure":
        torch.set_num_threads(a.threads)
        result = measure(a.arm, a.root, a.summary, a.tables)
    else:
        expected = {}
        reports = {}
        models = {}
        for arm, summary, path in (("control", a.left, a.control), ("rising", a.right, a.rising)):
            meta, expected[arm] = source(arm, summary)
            report = json.loads(path.read_bytes())
            if report["model"] != meta:
                raise ValueError("different weights")
            reports[arm] = report["rows"]
            models[arm] = meta
        result = dict(
            split="development",
            datasets=5,
            models=models,
            comparisons=compare(**reports, expected=expected),
        )
    with a.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
