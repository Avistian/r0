"""Summarize complete inventories only and preserve gaps and paired comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
from allocation_decision import gates
from confirm import digest
from effective import write_csv
from joint_open import flags
from joint_rank import verify
from joint_reliability import reliability
from joint_validation import BLOCKS, DEVELOPMENT, SIZE, config, disjoint, lock, partition
from robust_report import save


def paired(control, other):
    if control.keys() != other.keys() or not control:
        raise ValueError("unmatched inventories")
    diff = np.array([other[i] - control[i] for i in control])
    if not np.isfinite(diff).all():
        raise ValueError("invalid score")
    return dict(delta=float(diff.mean()), wins=int((diff > 0).sum()), ties=int((diff == 0).sum()))


def read(o, w, j, seen):
    root = o / f"bank{j}"
    folder = root / "audit"
    cfg = config(w, j)
    if (root / "frozen.json").read_text() != json.dumps(cfg, indent=1):
        raise ValueError("different panel schedule")
    disjoint(seen, (root / "hashes").read_text().splitlines(), SIZE)
    seeds = list(cfg["confirmation"])
    stats = json.loads((folder / "stats.json").read_bytes())
    reports = [json.loads((folder / f"{s}.json").read_bytes()) for s in seeds]
    if any(set(report) != {"native", *stats} for report in reports):
        raise ValueError("different candidates")
    finished = (folder / "open.done").exists()
    opened = (
        [json.loads((folder / f"{s}-open.json").read_bytes()) for s in seeds] if finished else []
    )
    for name, r in stats.items():
        expected = gates([r["counts"]], [report[name] for report in reports])
        if any(expected[k] != r[k] for k in expected):
            raise ValueError("unmatched gates")
        r["open"] = (
            {k: float(np.mean([values[name][k] for values in opened])) for k in opened[0][name]}
            if opened
            else {}
        )
    return stats


def summarize(blocks):
    names = list(next(iter(blocks.values())))
    if any(s.keys() != set(names) for s in blocks.values()):
        raise ValueError("unmatched challengers")
    rows = []
    done = [j for j, s in blocks.items() if s["control"]["open"]]
    for name in names:
        data = {j: s[name] for j, s in blocks.items()}
        values = list(data.values())
        record = dict(
            policy=name,
            inventories=len(data),
            passed=sum(v["pass"] for v in values),
            et=min(v["et"] for v in values),
            weak=max(v["weak"] for v in values),
        )
        for t in ("classification", "regression"):
            for field in ("primary", "lower", "behavior"):
                key = t + "_" + field
                record[key] = min(v[t][field] for v in values)
                record["mean_" + key] = float(np.mean([v[t][field] for v in values]))
            delta = paired(
                {
                    j: min(b["control"][t]["primary"], b["control"][t]["lower"])
                    for j, b in blocks.items()
                },
                {j: min(v[t]["primary"], v[t]["lower"]) for j, v in data.items()},
            )
            record.update({t + "_" + k: v for k, v in delta.items()})
        for field in ("hard", "useful", "pairs"):
            record[field] = float(np.mean([v[field] for v in values]))
        record["min_hard"] = min(v["hard"] for v in values)
        record["pair_reduction"] = float(
            np.mean([1 - v["pairs"] / blocks[j]["control"]["pairs"] for j, v in data.items()])
        )
        record["open_inventories"] = len(done)
        if done:
            keys = list(data[done[0]]["open"])
            for k in keys:
                record[k] = float(np.mean([data[j]["open"][k] for j in done]))
        rows.append(record)
    if done:
        selected = [k for k in keys if not k.startswith("native_")]
        coords = np.rint([[r[k] * 200 * len(done) for k in selected] for r in rows]).astype(int)
        frontier = flags(coords, np.ones(len(rows), bool))
        for row, keep in zip(rows, frontier, strict=True):
            row["open_frontier"] = int(keep)
    return rows


def run(o, w, out):
    verify(o)
    seen = set()
    disjoint(
        seen, [json.loads(p.read_bytes())["sha256"] for p in (w / "native").glob("*.json")], 14400
    )
    out.mkdir()
    receipt = {}
    for start, stop in [(0, DEVELOPMENT), (DEVELOPMENT, BLOCKS)]:
        phase, _ = partition(start)
        blocks = {}
        for j in range(start, stop):
            folder = o / f"bank{j}/audit"
            if not (folder / "stats.json").exists():
                continue
            if start and not blocks:
                lock(o)
            blocks[j] = read(o, w, j, seen)
        if not blocks:
            continue
        if start:
            save(out / "reliability.json", reliability(blocks))
        rows = summarize(blocks)
        path = out / f"{phase}.csv"
        write_csv(path, rows)
        receipt[phase] = dict(
            inventories=list(blocks),
            missing=sorted(set(range(start, stop)) - blocks.keys()),
            open=[j for j, v in blocks.items() if v["control"]["open"]],
            digest=digest(path),
        )
    save(out / "progress.json", dict(distinct_including_prior=len(seen), phases=receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["root", "numeric", "out"]:
        p.add_argument(field, type=Path)
    args = p.parse_args()
    run(args.root, args.numeric, args.out)
