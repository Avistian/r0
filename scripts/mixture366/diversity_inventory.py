"""Reconcile generation, admission and storage against the frozen fresh panel."""

import argparse
import csv
import json
from pathlib import Path

from confirm import digest
from diversity_audit import fresh
from portfolio import ledger
from robust_report import save

from r0.modules.delivery import read_compact_episode


def reconcile(root, out):
    refs = {r["address"]: r for _, _, rows in fresh(root, 1) for r in rows}
    verify(out, root / "fresh/36810-delivery.csv", refs)


def verify(out, delivery, refs):
    info = json.loads((out / "storage.json").read_bytes())
    trace = out / "trace.jsonl"
    if info["trace"] != digest(trace) or info["delivery"] != digest(delivery):
        raise ValueError("unmatched receipt")
    previous = 0
    sizes = {}
    files = set()
    for r in ledger(trace):
        i = r["address"]
        if i not in refs or not previous <= r["elapsed_s"] <= info["generation_s"]:
            raise ValueError("invalid timeline")
        previous = r["elapsed_s"]
        expected = refs.pop(i)
        if any(
            r[k] != expected[k]
            for k in ("identity", "accepted", "reason", "family", "task", "features")
        ):
            raise ValueError("wrong record")
        if not r["accepted"]:
            if "payload" in r or "sha256" in r:
                raise ValueError("saved rejection")
            continue
        file = out / "spool" / f"{i}.npz"
        files.add(file)
        if file.stat().st_size != r["payload"] or digest(file) != r["sha256"]:
            raise ValueError("changed payload")
        episode = read_compact_episode(file)
        if (episode.episode_id, episode.source_task_id, len(episode.query_targets)) != (
            r["identity"],
            r["identity"],
            410,
        ):
            raise ValueError("wrong episode")
        sizes[r["identity"]] = r["payload"]
    with delivery.open() as stream:
        chosen = [sizes[r["identity"]] for r in csv.DictReader(stream) if int(r["delivered"])]
    if refs or files != set((out / "spool").iterdir()) or len(sizes) != len(files):
        raise ValueError("incomplete inventory")
    if (len(sizes), sum(sizes.values()), len(chosen), sum(chosen), 410 * len(chosen)) != tuple(
        info[k] for k in ("accepted", "spool_bytes", "delivered", "selected_bytes", "targets")
    ):
        raise ValueError("incorrect totals")
    for n in (8, 16, 32, 64):
        payloads = [sum(chosen[i : i + n]) for i in range(len(chosen) - n + 1)]
        if info["windows"][str(n)] != dict(first=payloads[0], max=max(payloads)):
            raise ValueError("wrong queue size")
    if not 0 < info["generation_s"] <= info["ready_s"] or info["attempts"] != 2400:
        raise ValueError("incorrect run scope")
    save(
        out / "inventory.json",
        dict(
            storage=digest(out / "storage.json"),
            verified=len(files),
            selected=len(chosen),
            discarded_bytes=sum(sizes.values()) - sum(chosen),
            bytes_per_target=sum(chosen) / (410 * len(chosen)),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    reconcile(args.root, args.out)
