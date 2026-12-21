"""Measure the effect of longer context separately from the effect of extra training."""

import argparse
import csv
import json
import math
from pathlib import Path

from graph_supply import checkpoint_store, dev_worker, on_track, review_rules

from . import curve, plan, review

EXTRA = {"AC", "CB"}


def compare(rows):
    by_key = {(r["stage"], r["scope"]): r for r in rows}
    keys = [(s, k) for s in "ABC" for k in "ABC"]
    if (
        len(rows) != 9
        or set(keys) != by_key.keys()
        or len({r["weights"] for r in rows}) != 3
        or len({r["panel"] for r in rows}) != 3
        or any(
            r["context_cap"] != review_rules.CAPS[k]
            or r["weights"] != by_key[s, "A"]["weights"]
            or r["panel"] != by_key["A", k]["panel"]
            or not 0 <= r["loss"] < math.inf
            or not 0 <= r["at_cap"] < math.inf
            for (s, k), r in by_key.items()
        )
    ):
        raise ValueError("incomplete or inconsistent transfer grid")
    return [
        dict(
            **by_key[s, k],
            vs_a_weights=by_key[s, k]["loss"] - by_key["A", k]["loss"],
            vs_4k_context=by_key[s, k]["loss"] - by_key[s, "A"]["loss"],
            at_cap_vs_a_weights=by_key[s, k]["at_cap"] - by_key["A", k]["at_cap"],
        )
        for s, k in keys
    ]


def _exit(root, stage):
    state = checkpoint_store._load(root / stage, previous=False)
    marker = state["journal"]["validation"]
    states = {key: v["model"] for key, v in state["heads"].items()}
    on_track.verify(marker, stage, state["step"], states=states)
    if state["cursor"] != plan.COUNTS["ABC".index(stage)] or not marker.get("final"):
        raise ValueError("unapproved transfer endpoint")
    path = review.snapshot(curve.location(root, stage, state["cursor"]), stage, state)
    return path, marker


def _record(stage, scope, weights, scores, source):
    loss = review_rules.validate(scores, scope)
    tasks = scores["by_task"]
    return dict(
        stage=stage,
        scope=scope,
        context_cap=scores["context_cap"],
        loss=loss,
        at_cap=scores["full_length_relative_loss"],
        under_cap=scores["short_length_relative_loss"],
        datasets_at_cap=sum(scores["full_length"].values()),
        binary=tasks["binary"]["relative_loss"],
        multiclass=tasks["multiclass"]["relative_loss"],
        regression=tasks["regression"]["relative_loss"],
        regression_r2=tasks["regression"]["r2"],
        source=source,
        weights=weights,
        panel=scores["panel"],
    )


def build(root):
    """Reuse seven existing measurements. The two extra local evaluations never enter the gates."""
    rows = []
    for i, stage in enumerate("ABC"):
        snapshot, marker = _exit(root, stage)
        weights = marker["final"]["weights"]
        sha = on_track.file_digest(snapshot)
        if i:
            entry = marker["history"][0]
            rows.append(_record("ABC"[i - 1], stage, entry["weights"], entry["entry"], "entry"))
        rows.append(_record(stage, stage, weights, marker["final"]["result"], "exit"))
        for scope in "ABC":
            extra = stage + scope in EXTRA
            if not (extra or scope == "A"):
                continue
            score = json.loads((snapshot.parent / (scope + ".json")).read_bytes())
            if score["weights"] != weights or score["sha256"] != sha:
                raise ValueError("unmatched transfer evaluation")
            r = _record(stage, scope, weights, score["scores"], "additional" if extra else "curve")
            if stage == scope:
                if not math.isclose(r["loss"], marker["final"]["result"]["loss"], abs_tol=1e-6):
                    raise ValueError("different stage A reading")
            else:
                rows.append(r)
    return compare(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--at", choices=sorted(EXTRA))
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.at:
        if not a.tables or a.out:
            parser.error("use --tables for a single additional assessment")
        stage, scope = a.at
        snapshot, _ = _exit(a.root, stage)
        review.score(snapshot, scope, dev_worker.LocalReviewer(a.tables, threads=a.threads))
    else:
        if not a.out or a.tables:
            parser.error("use --out to join all nine assessments")
        rows = build(a.root)
        with a.out.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
