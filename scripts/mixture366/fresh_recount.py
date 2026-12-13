"""Recount all locked support diagnostics via independent dense and KD-tree paths."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from direct_coverage import counts, matrix
from report import TASKS, support


def load(p):
    return json.loads(p.read_bytes())


def read(p):
    a = [json.loads(line) for line in p.read_text().splitlines()]
    assert len(a) == 1200
    assert len({r["identity"] for r in a}) == 1200
    for r in a:
        assert bool(r["address"] % 3) == r["classification"]
        r.update(
            task=TASKS[int(not r["classification"])],
            scores=dict(gbdt=r["gbdt"] if r["gbdt"] is not None else -1.0),
        )
        assert np.isfinite(r["scores"]["gbdt"])
    return a


def trial(chosen, anchor, baseline):
    panels = dict(candidate=chosen, native=baseline)
    outcomes = [support(panels, anchor, None, True, seed=s) for s in range(366, 386)]
    record = {}
    for task, floor in zip(TASKS, (0.85, 0.80), strict=True):
        prefix = task[:3]
        n = outcomes[0]["candidate"][task]["n"]
        record[prefix + "_n"] = n
        x = matrix(anchor, task)
        for k, v in panels.items():
            hits = counts(x, matrix(v, task), n)
            frac = np.array(hits) / n
            assert np.allclose(
                frac, [r[k][task]["coverage"] for r in outcomes], rtol=0, atol=0.000000501
            )
            label = prefix + "_" + k
            record[label] = frac[0]
            record[label + "_q10"] = np.quantile(frac, 0.1)
            record[label + "_outside_learnable"] = outcomes[0][k][task]["outside_learnable"]
            record[label + "_passes"] = int(min(frac[0], np.quantile(frac, 0.1)) >= floor)
    record["passed"] = min(record["cla_candidate_passes"], record["reg_candidate_passes"])
    return record


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def recount(y, j, seen):
    dest = y / "audit" / str(j)
    m = load(dest / "result.json")
    receipt = y / "raw" / str(j) / "receipt.json"
    if m.get("refusal"):
        return [dict(block=j, refusal=str(m["refusal"]), passed=0)], []
    assert m["block"] == j
    assert digest(receipt) == m["receipt"]
    assert set(m["files"]) == {
        "candidate.jsonl",
        "decisions.json",
        *(f"panel{k}.jsonl" for k in range(4)),
    }
    assert all(digest(dest / k) == v for k, v in m["files"].items())
    proposals = read(dest / "candidate.jsonl")
    lists = [read(dest / f"panel{k}.jsonl") for k in range(4)]
    flattened = [r for group in [proposals, *lists] for r in group]
    hashes = [r["source"] for r in flattened]
    assert hashlib.sha256(json.dumps(hashes).encode()).hexdigest() == load(receipt)["source_hash"]
    assert len(set(hashes)) == 6000
    assert not set(hashes) & seen
    seen.update(hashes)
    assert [r["address"] for group in lists for r in group] == list(
        range(12000000 + 4800 * (j - 70), 12000000 + 4800 * (j - 69))
    )
    cls = [r for r in proposals if r["classification"]]
    assert len(cls) == 824
    measurements = []
    decisions = []
    cache = {}
    for name, p in load(dest / "decisions.json").items():
        addresses = set(p.get("addresses", []))
        selected = sorted(
            [r for r in proposals if r["address"] in addresses], key=lambda r: r["address"]
        )
        assert len(selected) == len(addresses) == p["delivered"]
        assert all(r["accepted"] for r in selected)
        record = dict(
            block=j,
            policy=name,
            accepted=sum(r["accepted"] for r in proposals),
            delivered=len(selected),
            clf_pass=sum(r["accepted"] for r in cls),
            weak=sum(r["gbdt"] < 0.02 for r in cls),
            hard_reg=sum(not r["classification"] and r["gbdt"] < 0.15 for r in selected),
            max_width=max([r["width"] for r in selected], default=0),
        )
        if selected:
            assert len(selected) == 1008
            assert Counter(r["role"] for r in selected) == {
                0: 504,
                1: 96,
                2: 408,
            }
            key = tuple(sorted(addresses))
            if key not in cache:
                cache[key] = [trial(selected, lists[2 * k], lists[2 * k + 1]) for k in range(2)]
            record["passed"] = sum(r["passed"] for r in cache[key])
            for i, res in enumerate(cache[key]):
                measurements.append(dict(block=j, policy=name, panel=i, **res))
        else:
            record.update(passed=0, refusal=p["error"])
        decisions.append(record)
    return decisions, measurements


def save(path, rows):
    if not rows:
        return
    with path.open("w") as f:
        writer = csv.DictWriter(
            f, lineterminator="\n", fieldnames=sorted(set.union(*(set(r) for r in rows)))
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    y = Path(sys.argv[1])
    seen = set()
    stats = []
    details = []
    for j in range(70, 86):
        a, b = recount(y, j, seen)
        stats.extend(a)
        details.extend(b)
        print(j, a, flush=True)
    save(y / "measurements.csv", details)
    save(y / "blocks.csv", stats)
