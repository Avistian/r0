"""Recount feature coverage on frozen deliveries without fitting or selecting mixtures."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmark_report import ARMS, POOLS, report
from benchmark_sources import ROOT, inputs, verify
from dense import inventory
from effective import write_csv
from extra_real import compare
from history_compare import PAIRED
from joint_validation import checked
from local_recount import direct, selected
from paired_breadth import decisions
from paired_report import csv_rows
from report import KEYS

PAIRED_INDEX = "756645cbe86b9b5bd3e0298928f704107efc3740722d0c4c19571e38c4e320a3"
HISTORY = "213f329f37817d9c0b0d213907af7cdbbdb9d3792601c1d8c876c1947574cab5"


def references(o, w, j):
    path = o / "paired-reserved-summary/sources.json"
    verify(path, PAIRED_INDEX)
    pins = json.loads(path.read_bytes())
    for name in ("primary", "nine", "control"):
        key = f"paired{j}/{name}-delivery.csv"
        verify(o / key, pins[key])
    offsets, panels, raw = checked(o / f"bank{j}", w, j)
    chosen = selected(o, j, raw)
    index = PAIRED / "history/ledgers.csv"
    verify(index, HISTORY)
    book = o / f"history{j}/primary-delivery.csv"
    verify(book, next(r["ledger"] for r in csv_rows(index) if int(r["block"]) == j))
    proposals = [r for part in inventory(o, w, j)[2:] for r in part]
    rows = decisions(proposals, csv_rows(book))
    chosen["history"] = sorted((r for r in rows if r["delivered"]), key=lambda r: r["address"])
    if any(
        len(group) != 1008 or not all(r["accepted"] for r in group) for group in chosen.values()
    ):
        raise ValueError("unexpected delivery")
    for seed, (anchor, baseline) in zip(offsets, panels, strict=True):
        pools = dict(anchor=anchor, baseline=baseline, best=chosen["control"], **chosen)
        values = {
            k: [[r["task"], r["accepted"], *[r["features"][key] for key in KEYS]] for r in group]
            for k, group in pools.items()
        }
        pin = hashlib.sha256(
            json.dumps(values, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        yield seed, pools, pin


def measure(job):
    o, w, j, tables = job
    rows = []
    hashes = []
    verify(ROOT / "pools.csv", POOLS)
    expected = {int(r["seed"]): r for r in csv_rows(ROOT / "pools.csv")}
    for seed, pools, pin in references(o, w, j):
        if pin != expected[seed]["pools"]:
            raise ValueError("unmatched synthetic pool")
        sizes = {
            t: min(sum(r["task"] == t and r["accepted"] for r in group) for group in pools.values())
            for t in ("classification", "regression")
        }
        hashes.append(dict(block=j, seed=seed, pools=pin, **sizes))
        for task, group in tables.items():
            kd = compare(pools, task, group)
            dense = direct(pools, task, group)
            for i, did in enumerate(group):
                scores = kd["by_table"][did]["hits"]
                if any(scores[k] != counts[i] for k, counts in dense.items()):
                    raise ValueError("dense recount disagrees")
                rows.append(
                    dict(
                        block=j,
                        seed=seed,
                        dataset=did,
                        matched=kd["matched"],
                        native=scores["baseline"],
                        primary=scores["primary"],
                        nine=scores["nine"],
                        history=scores["history"],
                        candidate6=scores["control"],
                    )
                )
    print(j, flush=True)
    return rows, hashes


def run(o, w, pack, pin, out):
    scope, tables = inputs(pack, pin)
    out.mkdir()
    shutil.copyfile(pack / "manifest.csv", out / "manifest.csv")
    if tables:
        with ProcessPoolExecutor(max_workers=2) as pool:
            groups = list(pool.map(measure, [(o, w, j, tables) for j in range(48, 64)]))
        write_csv(out / "pools.csv", [r for _, hashes in groups for r in hashes])
        verify(out / "pools.csv", POOLS)
        write_csv(out / "hits.csv", [r for rows, _ in groups for r in rows])
    else:
        (out / "hits.csv").write_text(
            ",".join(("block", "seed", "dataset", "matched", *ARMS)) + "\n"
        )
    write_csv(out / "availability.csv", scope)
    summary = report(out, pin)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["decision"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("o", "w", "pack", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--pin", required=True)
    run(**vars(p.parse_args()))
