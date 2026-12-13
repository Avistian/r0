"""Reconcile the locked blocks without counting shared selector inputs twice."""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

POLICIES = {
    "original": "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f",
    "feasible": "187445e6a74ef74e320c58f933e436724e29425441d50795b46265a5e92c0013",
}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root):
    assert (
        sha(root / "plan.md") == "af793c521abb7739a74ac8a13de61c0a0dfadc74799dc7ae142afcea465a0423"
    )
    blocks = rows(root / "blocks.csv")
    measures = rows(root / "measurements.csv")
    observed = sorted({int(row["block"]) for row in blocks})
    assert observed == list(range(70, 86))
    summary = {"observed_blocks": observed, "planned_blocks": 16}
    cells = defaultdict(Counter)
    seen = set()
    refused = {}
    changed = []
    fingerprints = []
    totals = {p: Counter() for p in POLICIES}
    for j in observed:
        folder = root / "audit" / str(j)
        receipt = root / "raw" / str(j) / "receipt.json"
        meta = read(receipt)
        assert meta["recipe"] == POLICIES["original"]
        assert meta["attempts"] == 6000
        assert meta["block"] == j
        assert meta["first"] == 12000000 + (j - 70) * 4800
        result = read(folder / "result.json")
        assert result["block"] == j
        fingerprints.append([j, sha(receipt), sha(folder / "result.json")])
        if result.get("refusal"):
            refused[j] = result["refusal"]
            continue
        assert not meta["errors"]
        assert result["receipt"] == sha(receipt)
        assert all(sha(folder / file) == checksum for file, checksum in result["files"].items())
        records = [
            json.loads(line) for line in (folder / "candidate.jsonl").read_text().splitlines()
        ]
        by_id = {r["address"]: r for r in records}
        assert len(by_id) == len(records) == 1200
        assert not (seen & by_id.keys())
        seen.update(by_id)
        clf = [r for r in records if r["classification"]]
        assert len(clf) == 824
        assert sum(r["role"] < 2 for r in records) == 720
        decisions = read(folder / "decisions.json")
        assert decisions.keys() == POLICIES.keys()
        if decisions["original"].get("addresses") != decisions["feasible"].get("addresses"):
            changed.append(j)
        for policy, d in decisions.items():
            assert d["recipe"] == POLICIES[policy]
            ids = d.get("addresses", [])
            assert len(ids) == len(set(ids)) == d["delivered"]
            delivered = [by_id[i] for i in ids]
            selected = set(ids)
            for r in records:
                width = r["width"]
                group = next((str(t) for t in (8, 32, 64, 96, 128) if width <= t), "above128")
                task = "classification" if r["classification"] else "regression"
                counts = cells[policy, r["family"], task, group]
                for stage, included in (
                    ("proposed", True),
                    ("accepted", r["accepted"]),
                    ("delivered", r["address"] in selected),
                ):
                    if included:
                        counts[stage] += 1
                        counts[stage + "_low_lift"] += int(
                            r["gbdt"] < (0.02 if r["classification"] else 0.15)
                        )
                        counts[stage + "_missing"] += int(r["features"]["missing"] > 0)
            (row,) = [r for r in blocks if int(r["block"]) == j and r["policy"] == policy]
            stats = dict(
                accepted=sum(r["accepted"] for r in records),
                delivered=len(ids),
                clf_pass=sum(r["accepted"] for r in clf),
                weak=sum(r["gbdt"] < 0.02 for r in clf),
                hard_reg=sum(not r["classification"] and r["gbdt"] < 0.15 for r in delivered),
            )
            assert all(int(row[k]) == v for k, v in stats.items())
            totals[policy].update(stats)
            totals[policy].update(proposals=1200, clf_proposals=len(clf))
            comparisons = [r for r in measures if int(r["block"]) == j and r["policy"] == policy]
            assert int(row["passed"]) == sum(int(r["passed"]) for r in comparisons)
            assert int(row["max_width"]) == max((r["width"] for r in delivered), default=0)
            assert {int(r["panel"]) for r in comparisons} == ({0, 1} if ids else set())
            if not ids:
                assert d["error"]
                assert row["refusal"] == d["error"]
                continue
            assert len(ids) == 1008
            assert all(r["accepted"] for r in delivered)
            assert sum(r["classification"] for r in delivered) == 654
            assert Counter(r["role"] for r in delivered) == {0: 504, 1: 96, 2: 408}
            totals[policy].update(
                delivered_blocks=1,
                weak_delivered=sum(r["classification"] and r["gbdt"] < 0.02 for r in delivered),
                hard_before=sum(not r["classification"] and r["gbdt"] < 0.15 for r in records),
                hard_accepted=sum(
                    not r["classification"] and r["accepted"] and r["gbdt"] < 0.15 for r in records
                ),
            )
    summary.update(both_refused=refused, differing_schedules=changed, selectors={})
    for policy, acc in totals.items():
        subset = [r for r in measures if r["policy"] == policy]
        assert (
            len({(r["block"], r["panel"]) for r in subset})
            == len(subset)
            == acc["delivered_blocks"] * 2
        )
        report = {"counts": dict(acc), "assigned": 2 * len(observed), "measured": len(subset)}
        summary["selectors"][policy] = report
        if not subset:
            continue
        for arm in ("candidate", "native"):
            report[arm] = {}
            passes = []
            for r in subset:
                ok = all(
                    min(float(r[f"{task}_{arm}{s}"]) for s in ("", "_q10")) >= floor
                    for task, floor in (("cla", 0.85), ("reg", 0.8))
                )
                if arm == "candidate":
                    assert ok == int(r["passed"])
                passes.append(ok)
            report[arm]["passes"] = sum(passes)
            report[arm]["misses"] = [
                [int(r["block"]), int(r["panel"])]
                for r, ok in zip(subset, passes, strict=True)
                if not ok
            ]
            for task in ("cla", "reg"):
                for suffix in ("", "_q10", "_outside_learnable"):
                    values = [float(r[f"{task}_{arm}{suffix}"]) for r in subset]
                    report[arm][task + suffix] = dict(
                        min=min(values), mean=mean(values), max=max(values)
                    )
    with (root / "hashes.csv").open("w") as stream:
        csv.writer(stream, lineterminator="\n").writerows(
            [["block", "receipt_sha256", "result_sha256"], *fingerprints]
        )
    with (root / "cells.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        fields = [
            s + suffix
            for s in ("proposed", "accepted", "delivered")
            for suffix in ("", "_low_lift", "_missing")
        ]
        writer.writerow(["policy", "family", "task", "width_upper", *fields])
        for key, counts in sorted(cells.items()):
            writer.writerow([*key, *(counts[k] for k in fields)])
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    root = Path(sys.argv[1])
    (root / "summary.json").write_text(json.dumps(summarize(root), indent=2, sort_keys=True) + "\n")
