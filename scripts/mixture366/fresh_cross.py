"""Cross retained schedules with the 32 new synthetic anchors without reranking."""

import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
from direct_coverage import counts, matrix, selection
from fresh_recount import digest, load, read
from joint_validation import checked
from open_challengers import policies
from open_transport import align, hashed, selected
from paired_report import csv_rows
from report import TASKS

RESERVE = ("concentrated", "dense", "exposure", "history", "route", "strata")


def schedules(o, w, y, i):
    block = i + 70
    folder = y / "audit" / str(block)
    ids = load(folder / "decisions.json")["original"]["addresses"]
    index = {r["address"]: r for r in read(folder / "candidate.jsonl")}
    yield "fresh", block, "primary", 1200, [index[k] for k in ids]
    j = i + 48
    _, _, raw = checked(o / f"bank{j}", w, j)
    _, pools = policies(raw, w)
    root = o / "open-challengers" / str(j)
    expected = {*pools, "primary", "nine"}
    if {p.name.removesuffix("-delivery.csv") for p in root.glob("*-delivery.csv")} != expected:
        raise ValueError("unmatched open policy set")
    for name in sorted(expected):
        path = root / f"{name}-delivery.csv"
        if name in pools:
            rows = align(pools[name], csv_rows(path))
            attempts = len(pools[name])
        else:
            rows = selection(o, j, root, name)
            attempts = 1200
        yield "extension", j, name, attempts, rows
    book = csv_rows(o / f"history{j}" / "primary-delivery.csv")
    yield "extension", j, "history", 2400, selected(o, w, j, "history", book)
    k = i + 32
    root = o / "open-preserved"
    if digest(root / "ledgers.csv") != load(root / "arms.json")["ledgers"]:
        raise ValueError("changed historical ledgers")
    for item in csv_rows(root / "ledgers.csv"):
        if int(item["block"]) != k:
            continue
        name = item["name"]
        path = root / name / f"{k}.csv"
        if name not in RESERVE or digest(path) != item["ledger"]:
            raise ValueError("changed historical schedule")
        rows = selected(o, w, k, name, csv_rows(path))
        if hashed([r["identity"] for r in rows]) != item["ordered_ids"]:
            raise ValueError("changed historical order")
        yield "historical", k, name, int(item["attempts"]), rows


@lru_cache(maxsize=1)
def references(y):
    refs = []
    for r in csv_rows(y / "measurements.csv"):
        if r["policy"] != "original":
            continue
        j, p = int(r["block"]), int(r["panel"])
        folder = y / "audit" / str(j)
        path = folder / f"panel{2 * p}.jsonl"
        if digest(path) != load(folder / "result.json")["files"][path.name]:
            raise ValueError("changed anchor")
        anchor = read(path)
        refs.append((j, p, r, [matrix(anchor, t) for t in TASKS]))
    if [(j, p) for j, p, _, _ in refs] != [(j, p) for j in range(70, 86) for p in range(2)]:
        raise ValueError("incomplete anchor list")
    return refs


def evaluate(job):
    o, w, y, out, i = job
    results = []
    for cohort, j, name, budget, rows in schedules(o, w, y, i):
        if (
            len(rows) != 1008
            or len({r["identity"] for r in rows}) != 1008
            or not all(r["accepted"] for r in rows)
        ):
            raise ValueError("unmatched delivery")
        rows = sorted(rows, key=lambda r: r["address"])
        signature = hashlib.sha256(json.dumps([r["identity"] for r in rows]).encode()).hexdigest()
        deliveries = [matrix(rows, t) for t in TASKS]
        np.savez_compressed(
            out / f"{cohort}-{j}-{name}.npz",
            cla=deliveries[0],
            reg=deliveries[1],
            ids=np.array([r["identity"] for r in rows]),
        )
        for k, p, r, anchors in references(y):
            entry = dict(cohort=cohort, block=j, arm=name, proposals=budget, reference=k, panel=p)
            for task, x, z, floor in zip(
                ("cla", "reg"), anchors, deliveries, (0.85, 0.80), strict=True
            ):
                n = int(r[task + "_n"])
                if len(z) < n:
                    raise ValueError((cohort, j, name, "insufficient support", task, n, len(z)))
                values = np.asarray(counts(x, z, n)) / n
                point = float(values[0])
                q = float(np.quantile(values, 0.1))
                if (
                    cohort == "fresh"
                    and j == k
                    and (
                        point != float(r[task + "_candidate"])
                        or q != float(r[task + "_candidate_q10"])
                    )
                ):
                    raise ValueError("failed to reproduce assigned comparison")
                entry[task] = point
                entry[task + "_q10"] = q
                entry[task + "_pass"] = int(min(point, q) >= floor)
            entry["passed"] = min(entry["cla_pass"], entry["reg_pass"])
            results.append((signature, entry))
    return results


def write(path, rows):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(o, w, y, out, workers):
    out.mkdir()
    groups = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(evaluate, [(o, w, y, out, i) for i in range(16)])):
            print(i, len(batch), flush=True)
            write(out / f"pairings-{i}.csv", [r for _, r in batch])
            for signature, r in batch:
                key = r["cohort"], r["arm"], r["proposals"], r["block"], signature
                groups.setdefault(key, []).append(r)
    summaries = []
    combined = {}
    for (cohort, name, budget, j, signature), rows in sorted(groups.items()):
        if len(rows) != 32:
            raise ValueError("incomplete panel")
        failures = [f"{r['reference']}/{r['panel']}" for r in rows if not r["passed"]]
        summaries.append(
            dict(
                cohort=cohort,
                arm=name,
                proposals=budget,
                block=j,
                identities_sha256=signature,
                passes=32 - len(failures),
                misses=" ".join(failures),
            )
        )
        combined.setdefault((cohort, name, budget), []).extend(rows)
    totals = []
    for (cohort, name, budget), rows in sorted(combined.items()):
        if len(rows) != 512:
            raise ValueError("incomplete cohort")
        totals.append(
            dict(
                cohort=cohort,
                arm=name,
                proposals=budget,
                passes=sum(r["passed"] for r in rows),
                clf_pass=sum(r["cla_pass"] for r in rows),
                reg_pass=sum(r["reg_pass"] for r in rows),
                **{k + "_mean": mean(r[k] for r in rows) for k in ("cla", "reg")},
                **{
                    k + "_min": min(r[k] for r in rows)
                    for k in ("cla", "reg", "cla_q10", "reg_q10")
                },
            )
        )
    if len(totals) != 27:
        raise ValueError("missing retained arm")
    write(out / "cross-blocks.csv", summaries)
    write(out / "cross.csv", totals)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), int(sys.argv[5]))
