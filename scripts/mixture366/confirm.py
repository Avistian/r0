"""Audit frozen plans against independent reference data and paired native tasks."""

import argparse
import hashlib
import json
from pathlib import Path

from report import LIMITS, breadth, gates, groups, summary, support
from screen import schedule


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(root, name, repeat_offset=0):
    offset = json.loads((root / "plans" / "compact.json").read_bytes()).get("offset", 0)
    jobs = schedule(
        name if name in ("anchor", "baseline", "paired") else root / "plans" / f"{name}.json",
        max(offset, repeat_offset),
    )
    rows = list(map(json.loads, (root / f"{name}.jsonl").read_text().splitlines()))
    for r, (i, family, k) in zip(rows, jobs, strict=True):
        if (
            r["index"] != i
            or r["address"] != i
            or r["family"] != family
            or r["setting"] != k
            or r["task"] != ("classification" if i % 3 else "regression")
            or r["accepted"] != r["delivered"]
            or r["accepted"] != (r["reason"] == "accepted")
        ):
            raise ValueError(f"{name} receipt mismatch at {i}")
    return sorted(rows, key=lambda r: r["address"])


def paired_effect(rows, original):
    matched = []
    for r, b in zip(rows, original, strict=True):
        if r["sha256"] != b["sha256"]:
            raise ValueError("unmatched upstream source")
        if r["task"] == "classification":
            matched.append((r, b))
    return dict(
        pairs=len(matched),
        same_features=sum(r["features"] == b["features"] for r, b in matched),
        gained=sum(r["accepted"] and not b["accepted"] for r, b in matched),
        lost=sum(b["accepted"] and not r["accepted"] for r, b in matched),
        weak_recovered=sum(b["scores"]["gbdt"] < 0.02 <= r["scores"]["gbdt"] for r, b in matched),
        weak_introduced=sum(r["scores"]["gbdt"] < 0.02 <= b["scores"]["gbdt"] for r, b in matched),
    )


def audit(root, real_path, out, repeat_offset=0):
    panel = {n: read(root, n, repeat_offset) for n in ("baseline", "paired", "compact", "diverse")}
    anchor = read(root, "anchor", repeat_offset)
    real = json.loads(real_path.read_bytes())
    if set(real) != {"1590", "1461", "37", "31", "1489", "40701", "40975", "1067", "1464"}:
        raise ValueError("unexpected local real sample")
    before = support(panel, anchor, real, False)
    after = support(panel, anchor, real, True)
    result = {}
    for name, rows in panel.items():
        stats = summary(rows)
        if name in ("compact", "diverse"):
            plan = json.loads((root / "plans" / f"{name}.json").read_bytes())
            if plan["discovery_sha256"] != digest(root / "discovery.jsonl"):
                raise ValueError("discovery digest mismatch")
        accepted = [r for r in rows if r["accepted"]]
        result[name] = dict(
            counts=stats,
            before=before[name],
            after=after[name],
            checks=gates(stats, after[name]),
            breadth=breadth(accepted),
            hard_reg=sum(r["task"] == "regression" and r["scores"]["gbdt"] < 0.15 for r in rows),
            easy_clf=sum(
                r["task"] == "classification" and r["scores"]["gbdt"] > 0.98 for r in rows
            ),
        )
        if name in ("compact", "diverse"):
            result[name]["paired_effect"] = paired_effect(rows, panel["paired"])
            result[name]["cc18_subset"] = (
                "PASS"
                if len(after[name]["classification"]["cc18_hits"])
                > len(after["baseline"]["classification"]["cc18_hits"])
                else "HOLD"
            )
    files = [root / f"{n}.jsonl" for n in (*panel, "anchor", "discovery")]
    files.extend(root / "plans" / f"{n}.json" for n in ("compact", "diverse"))
    packet = dict(
        profiles=result,
        limits=LIMITS,
        anchor=summary(anchor),
        full_real="NOT_RUN",
        reconstructed_i2="NOT_RUN in this search",
        decision="HOLD",
        sha256={str(p.relative_to(root)): digest(p) for p in files},
    )
    out.mkdir(parents=True)
    (out / "result.json").write_text(json.dumps(packet, indent=1, allow_nan=False) + "\n")
    groups(panel, out / "responses.csv", ["family"])
    groups(panel, out / "shapes.csv", ["task", "width"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("real", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeat-offset", type=int, choices=(0, 3600), default=0)
    args = parser.parse_args()
    audit(args.root, args.real, args.out, args.repeat_offset)
