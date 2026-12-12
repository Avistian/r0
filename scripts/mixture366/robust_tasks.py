"""Reopen the three synthetic panels for task-specific selection. Reserve 36740."""

import argparse
import json
import warnings
from pathlib import Path

from confirm import digest
from report import LIMITS, TASKS
from robust_control import PANELS, generate
from robust_draws import generate as draw
from robust_report import finalists, metrics, save, shortlist
from robust_search import CENSUS, screen

TEST = 36740
OFFSET = 43200


def select(root):
    shortlist(root)
    packet = json.loads((root / "review/best.json").read_bytes())
    if any(digest(root / p) != sha for p, sha in packet["hashes"].items()):
        raise ValueError("changed input")
    panels = [screen(root, s) for s in PANELS]

    def objective(name, task):
        records = [d[name] for d in panels]
        floor = min(r["low_" + task] for r in records)
        margin = floor - LIMITS[TASKS[int(task == "reg")]]
        if task == "clf":
            margin = min(
                margin,
                min(r["et"] - LIMITS["pass_rate"] for r in records),
                min(LIMITS["weak"] - r["weak"] for r in records),
            )
        return margin, floor, min(r["mean_" + task] for r in records)

    picks = {}
    for task in ("clf", "reg"):
        choices = {name: objective(name, task) for name in panels[0]}
        best = max(choices, key=choices.get)
        picks[task] = dict(
            recipe=best, score=choices[best], nonnegative=sum(v[0] >= 0 for v in choices.values())
        )
    save(
        root / "tasks.json",
        dict(
            picks=picks,
            previous=packet["fallback"],
            source=digest(root / "review/best.json"),
            test=TEST,
            branches=CENSUS,
            proposals=len(panels[0]),
        ),
    )


def split(clf, reg):
    if any(
        x["task"] != y["task"] or x["width"] != y["width"] for x, y in zip(clf, reg, strict=True)
    ):
        raise ValueError("unmatched tasks")
    rows = [x if x["task"] == TASKS[0] else y for x, y in zip(clf, reg, strict=True)]
    if len({r["address"] for r in rows}) != len(rows):
        raise ValueError("repeated address")
    return rows


def test_panel(root):
    plan = json.loads((root / "tasks.json").read_bytes())
    if plan["source"] != digest(root / "review/best.json") or plan["test"] != TEST:
        raise ValueError("selection mismatch")
    old = plan["previous"]
    recipes = [plan["picks"][t]["recipe"] for t in ("clf", "reg")]
    anchor, panel = finalists(
        root / "next", TEST, [old, "balanced6/0000000", *recipes], {TEST: OFFSET}
    )
    panel["split"] = split(*(panel[k] for k in recipes))
    return anchor, panel


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("step", choices=("select", "draw", "test"))
    args = parser.parse_args()
    root = args.root
    if args.step == "select":
        select(root)
    else:
        if args.step == "draw":
            generate(root / "next", {TEST: OFFSET})
            draw(root / "next", {TEST: OFFSET})
        else:
            anchor, panel = test_panel(root)
            save(
                root / "review/tasks-test.json",
                dict(
                    selection=digest(root / "tasks.json"),
                    hashes={
                        p.name: digest(p)
                        for p in sorted((root / "next" / str(TEST)).glob("*.jsonl"))
                    },
                    results=metrics(panel, anchor),
                ),
            )
