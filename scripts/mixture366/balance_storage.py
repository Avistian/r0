"""Reconcile all three regular quota schedules against one regenerated compact spool."""

import argparse
import csv
import os
from pathlib import Path

from balance_audit import OFFSETS, PAIRS, packet
from balance_verify import choose
from breadth_audit import TASKS, load_test
from confirm import digest
from diversity_inventory import verify
from diversity_storage import prepare
from portfolio import ledger
from robust_report import save
from upstream import install


def run(args):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    install(args.source.resolve())
    frozen = packet(args.out)
    pair = next(p for p in PAIRS if p[0] == args.pair)
    _, raw = load_test(args.out / "validation", pair, frozen["plans"], offsets=OFFSETS)
    rows = raw["breadth"]
    variant = {t: frozen["plans"]["breadth"][t][:3] for t in TASKS}
    folder = args.out / str(args.pair)
    out = args.out / f"storage-{args.pair}"
    delivery = folder / "regular-margin-delivery.csv"
    prepare(
        out,
        rows,
        delivery,
        variant=variant,
        selector=lambda records: choose(records, frozen["core"]["margin"]),
    )
    verify(out, delivery, {r["address"]: r for r in rows})
    trace = sorted(ledger(out / "trace.jsonl"), key=lambda r: r["address"])
    receipts = {}
    for name in ("margin", "behavior", "native"):
        selected = choose(trace, frozen["core"][name])
        path = folder / f"regular-{name}-delivery.csv"
        with path.open() as stream:
            ids = [r["identity"] for r in csv.DictReader(stream) if int(r["delivered"])]
        if len(set(ids)) != 1008 or ids != [r["identity"] for r in selected]:
            raise ValueError("changed delivery")
        sizes = [r["payload"] for r in selected]
        receipts[name] = dict(
            delivery=digest(path),
            selected_bytes=sum(sizes),
            peak_bytes={
                k: max(sum(sizes[j : j + k]) for j in range(len(sizes) - k + 1))
                for k in (4, 8, 16, 32)
            },
        )
    save(out / "plans.json", receipts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pair", type=int, choices=[p[0] for p in PAIRS], required=True)
    run(p.parse_args())
