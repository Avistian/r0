"""Reproduce the v6 Native measurements using the original 32 synthetic panels."""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from behavior import compare
from official_reference import no_network
from report import LIMITS, TASKS, support

DOC = Path(__file__).resolve().parent
REFERENCE = DOC.parents[1] / "issue366/search/strata/paired-results"
BANK = "7007c8a26893df541983e52b81977bd16f92c5a609d1e0e93c101f1461093b3e"
NATIVE = "52cd72143f15b3717c4eee337bf0835439da620860ca471554dc4cfe9a24c010"
CATALOG = "5fddf846a01b643671d58399fd94f52dd00f071355293aab7d73818c886dd6aa"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def catalogue():
    targets = {t: defaultdict(list) for t in TASKS}
    files = sorted((REFERENCE / "catalog").glob("*.csv"))
    if sha(b"".join(p.read_bytes() for p in files)) != CATALOG:
        raise ValueError("unrecognized v6 catalogues")
    seen = set()
    for path in files:
        group, task, _ = path.stem.split("-")
        with path.open() as f:
            for entry in csv.DictReader(f):
                seen.add((group, task, entry["dataset"]))
                key = (int(entry["band"]), int(entry["criterion"]))
                targets[task][group].append((3 if group == "TabArena" else 2, key))
    if len(seen) != 762:
        raise ValueError("incomplete catalogue")
    return targets


def catalogue_counts(rows, size, targets):
    if not 0 < size <= len(rows):
        raise ValueError("unexpected sample size")
    # Same 100 permutations and refined bins as the #382 catalogues.
    # Preserve repeated catalogue entries even when they share the same bin.
    bands = np.searchsorted(
        [4, 8, 16, 32, 64, 128, 256, 512], [r["features"]["width"] for r in rows]
    )
    missing = np.searchsorted([0, 0.01, 0.05, 0.2], [r["features"]["missing"] for r in rows])
    labels = [r["classes"] for r in rows]
    samples = np.stack(
        [np.random.default_rng(seed).permutation(len(rows))[:size] for seed in range(366, 466)]
    )
    counts = {}
    for kind, criteria in ((2, missing), (3, labels)):
        values, bins = np.unique(np.column_stack((bands, criteria)), axis=0, return_inverse=True)
        picked = bins.reshape(-1)[samples]
        thresholds = np.vstack([np.bincount(ids, minlength=len(values)) for ids in picked]) >= 5
        for key, number in zip(values, thresholds.sum(0), strict=True):
            counts[kind, tuple(key)] = int(number)
    return {group: sum(counts.get(k, 0) for k in keys) / 100 for group, keys in targets.items()}


def pass_shape(result):
    fields = {k: result[k] for k in ("clf", "clf_q10", "reg", "reg_q10")}
    if not all(0 <= v <= 1 for v in fields.values()):
        raise ValueError("invalid coverage")
    return all(
        min(fields[tag], fields[tag + "_q10"]) >= LIMITS[task]
        for tag, task in zip(("clf", "reg"), TASKS, strict=True)
    )


def disjoint(rows, seen):
    for k in ("identity", "sha256"):
        if len({r[k] for r in rows}) != len(rows):
            raise ValueError("repeated table")
    if any(r["sha256"] in seen for r in rows):
        raise ValueError("overlap with earlier inputs")


def load_pairs(root):
    path = REFERENCE / "native-panels.csv"
    if sha(path.read_bytes()) != NATIVE:
        raise ValueError("unexpected v6 report")
    with path.open() as f:
        panels = list(csv.DictReader(f))
    seen = set()
    checksums = []
    pairs = []
    for row in panels:
        folder = root / ("bank" + row["block"])
        source = folder / row["seed"]
        receipt = json.loads((source / "receipt.json").read_bytes())
        if receipt["frozen"] != sha((folder / "frozen.json").read_bytes()):
            raise ValueError("changed reference plan")
        members = []
        for name in ("anchor.jsonl", "baseline.jsonl"):
            raw = (source / name).read_bytes()
            if receipt["files"][name] != sha(raw):
                raise ValueError("changed v6 data")
            checksums.append(sha(raw))
            rows = list(map(json.loads, raw.splitlines()))
            if len(rows) != 1200:
                raise ValueError("unexpected reference size")
            disjoint(rows, seen)
            seen.update(r["sha256"] for r in rows)
            members.append(rows)
        pairs.append((row, *members))
    if len(pairs) != 32 or len(seen) != 76800 or sha("".join(checksums).encode()) != BANK:
        raise ValueError("different v6 reference panels")
    return pairs, seen


def measure(anchor, baseline, candidates, targets):
    panel = {"native": baseline, **candidates}
    repeats = [support(panel, anchor, {}, True, seed=seed) for seed in range(366, 386)]
    result = {k: {} for k in panel}
    for task, tag in zip(TASKS, ("clf", "reg"), strict=True):
        probes = compare({**panel, "narrow/anchor": anchor}, task)
        size = sum(r["task"] == task and r["accepted"] for r in baseline)
        for key, rows in panel.items():
            first = repeats[0][key][task]
            values = [r[key][task]["coverage"] for r in repeats]
            pool = [r for r in rows if r["accepted"] and r["task"] == task]
            data = result[key]
            data[tag] = first["coverage"]
            data[tag + "_q10"] = float(np.quantile(values, 0.1))
            data[tag + "_outside"] = first["outside_learnable"]
            data[tag + "_behavior"] = probes[key]["behavior"]
            data[tag + "_joint"] = probes[key]["joint"]
            counts = catalogue_counts(pool, size, targets[task])
            data.update({group + "_" + task: value for group, value in counts.items()})
    return result


def verify(record, measured):
    checked = 0
    for field, value in measured.items():
        if field in ("clf_joint", "reg_joint"):
            continue
        if float(record[field]) != value:
            raise ValueError(f"{record['seed']}: different {field}: {record[field]} vs {value}")
        checked += 1
    if checked != 15:
        raise ValueError("missing verification fields")


def summarize(results):
    if len(results) != 32:
        raise ValueError("incomplete reference comparison")
    return dict(
        panels=len(results),
        both=sum(pass_shape(row) for row in results),
        primary={k: round(float(np.mean([r[k] for r in results])), 8) for k in results[0]},
        worst={k: min(r[k] for r in results) for k in ("clf", "reg", "clf_q10", "reg_q10")},
    )


def reproduce(root):
    pairs, _ = load_pairs(root)
    targets = catalogue()
    values = []
    for record, anchor, baseline in pairs:
        data = measure(anchor, baseline, {}, targets)["native"]
        verify(record, data)
        values.append(data)
        print(f"verified={len(values)}/32 seed={record['seed']}", flush=True)
    return dict(
        diagnostic_only=True,
        bank=BANK,
        native=NATIVE,
        catalogues=CATALOG,
        proposals=76800,
        matched_fields=32 * 15,
        native_results=summarize(values),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = reproduce(args.bank)
    with args.out.open("x") as f:
        print(json.dumps(result, allow_nan=False), file=f)
