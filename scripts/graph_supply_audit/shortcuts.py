"""Confirm short-support binary shortcuts on a third disjoint synthetic slice.

Use the same one-feature fit as #367. Freeze the first fitted rule and
evaluate it on a third slice never used to fit either primary rule.
The entire labeled prefix already contributed to the admission screen.
None of these results should be treated as independent evaluation data.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from mixture367.mixture_validation import relative_skill

from . import contexts, quality, quality_cycle, report


def score(rule, prior, x, y):
    baseline = float(np.sum(np.square(np.eye(2)[y.astype(int)] - prior)) / len(y))
    return float(relative_skill(2 * np.mean((rule.predict(x) - y) ** 2), baseline))


def inspect(x, y, classes, categories, *, key, slot, support):
    if len(x) != len(y):
        raise ValueError("unlabeled rows reached shortcut diagnostic")
    parts = quality.slices(len(y), support, key)
    stats = dict(
        simple=False,
        confirmed=False,
        feature=None,
        check=None,
        shuffled=None,
        same_feature=False,
        two_level=False,
        full_two_level=False,
    )
    if classes == 0:
        stats.update(
            two_level=bool(np.unique(y[parts.ravel()]).size <= 2),
            full_two_level=bool(np.unique(y).size <= 2),
        )
    if classes != 2:
        return stats
    import binary_signal

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    first = None
    n = 3 * parts.shape[1] // 5
    for fold in parts[:2]:
        fit, test = fold[:n], fold[n:]
        if len(np.unique(y[fit])) != 2:
            return stats
        rule = binary_signal.fit(x[fit], y[fit], categories)
        prior = np.bincount(y[fit].astype(int), minlength=2) / len(fit)
        if score(rule, prior, x[test], y[test]) < 0.8:
            return stats
        if first is None:
            first = rule, prior
    # Freeze the first rule. The third slice can challenge but never select it.
    fixed, prior = first
    held = parts[2]
    control = np.random.default_rng([36798, slot]).permutation(y[held])
    checked = score(fixed, prior, x[held], y[held])
    return dict(
        stats,
        simple=True,
        confirmed=checked >= 0.8,
        feature=int(fixed.column),
        same_feature=bool(fixed.column == rule.column),
        check=checked,
        shuffled=score(fixed, prior, x[held], control),
    )


def compare(root, folder, trace):
    for slot, x, y, cats, job, original in quality_cycle.pairs(root, folder, trace):
        k = job["classes"]
        start = time.process_time()
        fresh = inspect(
            x, y, k, cats, key=quality_cycle.key(slot, job["address"]), slot=slot, support=len(y)
        )
        cpu = time.process_time() - start
        a, b, schema, _ = quality_cycle.archived(root, original)
        matched = inspect(
            a, b, k, schema, key=original[0]["source_sha256"], slot=slot, support=len(y)
        )
        yield dict(
            slot=slot,
            address=job["address"],
            arm=job.get("mask_group", job["group"]),
            classes=k,
            rows=job["rows"],
            width=job["width"],
            balance=job.get("balance"),
            fresh=fresh,
            matched=matched,
            fresh_cpu_s=cpu,
        )


def tally(rows):
    groups = defaultdict(list)
    for row in rows:
        k = row["classes"]
        task = "regression" if not k else "binary" if k == 2 else "multiclass"
        for section in ("all", task, row["arm"]):
            for pop in ("matched", "fresh"):
                groups[section, pop].append(row[pop])
    for (name, pop), items in sorted(groups.items()):
        yield dict(
            stratum=name,
            population=pop,
            tables=len(items),
            simple=sum(t["simple"] for t in items),
            same_feature=sum(t["same_feature"] for t in items),
            third_confirms=sum(t["confirmed"] for t in items),
            shuffled_confirms=sum(
                t["shuffled"] is not None and t["shuffled"] >= 0.8 for t in items
            ),
            two_level=sum(t["two_level"] for t in items),
            full_two_level=sum(t["full_two_level"] for t in items),
        )


def records(folder):
    stream = folder / "shortcuts.jsonl"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if contexts.digest(stream) != receipt["digest"]:
        raise ValueError("changed shortcut diagnosis")
    rows = list(map(json.loads, stream.read_bytes().splitlines()))
    if len(rows) != 10000 or {r["slot"] for r in rows} != set(range(10000)):
        raise ValueError("incomplete shortcut cycle")
    return rows


def verify(rows, signal):
    checked = list(map(json.loads, (signal / "signal.jsonl").read_bytes().splitlines()))
    for r, s in zip(rows, checked, strict=True):
        if any(s[k] != r[k] for k in ("slot", "address", "classes", "rows", "arm")) or any(
            s[pop][stat] != r[pop][stat]
            for pop in ("fresh", "matched")
            for stat in ("simple", "two_level")
        ):
            raise ValueError("different primary shortcut flag")
    return len(checked)


def run(root, folder, trace, out):
    out.mkdir(exist_ok=False, parents=True)
    stream = out / "shortcuts.jsonl"
    with stream.open("x") as f:
        for i, row in enumerate(compare(root, folder, trace), 1):
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=f, flush=True)
            if i % 1000 == 0:
                print(f"stage=shortcuts pairs={i}/10000", flush=True)
    with (out / "receipt.json").open("x") as f:
        json.dump(dict(trace=contexts.digest(trace), digest=contexts.digest(stream)), f)
    report._write(out, "shortcuts", list(tally(records(out))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "contexts", "trace", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.contexts, args.trace, args.out)
