"""Reopen the frozen ready inventories using only the public delivery interface."""

import argparse
import hashlib
import json
from pathlib import Path

from effective import write_csv
from paired_report import csv_rows

from r0.modules.delivery import open_prepared_mixture

RECIPE = "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f"


def audit(root, record, out):
    first = int(record["first"])
    ids = [
        r["identity"]
        for block in (first, first + 1)
        for r in csv_rows(root / f"paired{block}/primary-delivery.csv")
        if r["delivered"] == "1"
    ]
    if len(ids) != 2016 or len(set(ids)) != 2016:
        raise ValueError("invalid original ledger")
    consumed = []
    state = None
    for attempt in range(2):
        source = open_prepared_mixture(
            root / f"split-final-{first}/ready",
            schedule_sha256=record["schedule"],
            recipe_sha256=RECIPE,
            consumption_out=out / f"{first}-{attempt}",
            storage_bytes=600 * 2**20,
            workers=1 + attempt,
            batch_datasets=8,
            prefetch=4,
        )
        try:
            if attempt:
                source.restore(state)
            while source.cursor < len(ids):
                batch = source.next_batch()
                if [e.episode_id for e in batch] != ids[source.cursor : source.cursor + 8] or any(
                    e.context_count != 614 or len(e.query_ids) != 410 for e in batch
                ):
                    raise ValueError("different task or shape")
                if not attempt and source.cursor == 1000:
                    state = source.state_dict()
                    if state["cursor"] != 1000:
                        raise ValueError("pending delivery was acknowledged")
                    break
                consumed.extend(e.episode_id for e in batch)
                source.acknowledge()
        finally:
            source.close()
    if consumed != ids or state is None:
        raise ValueError("changed consumed sequence")
    return dict(
        first=first,
        source=state["identity"],
        acknowledged=len(ids),
        targets=len(ids) * 410,
        sequence=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "receipts", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir()
    pairs = csv_rows(args.receipts)
    if [int(r["first"]) for r in pairs] != list(range(48, 64, 2)):
        raise ValueError("incomplete replay receipts")
    write_csv(args.out / "recovery.csv", [audit(args.root, r, args.out) for r in pairs])
