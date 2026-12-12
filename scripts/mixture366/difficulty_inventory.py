"""Audit the local storage receipt against the proposal ledger, file hashes and IDs."""

import argparse
import json
from pathlib import Path

from confirm import digest
from portfolio import ledger
from robust_report import save
from robust_tasks import test_panel

from r0.modules.delivery import read_compact_episode


def reconcile(prior, out):
    summary = json.loads((out / "storage.json").read_bytes())
    trace = out / "trace.jsonl"
    if digest(trace) != summary["trace"]:
        raise ValueError("trace changed")
    _, panel = test_panel(prior)
    scheduled = {r["address"]: r for r in panel["none/2212110"]}
    elapsed = 0
    expected = set()
    sizes = []
    ready = {}
    targets = 0
    ids = []
    for r in ledger(trace):
        i = r["index"]
        ref = scheduled.pop(i)
        if (r["identity"], r["reason"], r["family"], r["task"]) != (
            ref["identity"],
            ref["reason"],
            ref["family"],
            ref["task"],
        ):
            raise ValueError("unmatched trace row")
        if not elapsed <= r["elapsed_s"] <= summary["elapsed_s"]:
            raise ValueError("invalid timeline")
        elapsed = r["elapsed_s"]
        if not ref["accepted"]:
            if "bytes" in r or "sha256" in r:
                raise ValueError("rejected task was saved")
            continue
        file = out / f"{i}.npz"
        expected.add(file)
        sizes.append(file.stat().st_size)
        if sizes[-1] != r["bytes"] or digest(file) != r["sha256"]:
            raise ValueError("wrong file")
        item = read_compact_episode(file)
        if (item.episode_id, item.source_task_id, len(item.features)) != (
            ref["identity"],
            ref["identity"],
            r["width"],
        ):
            raise ValueError("wrong content")
        targets += len(item.query_targets)
        ids.append(item.episode_id)
        if len(ids) in (8, 16, 32, 64):
            ready[str(len(ids))] = dict(bytes=sum(sizes), seconds=elapsed)
    if (
        scheduled
        or expected != set(out.glob("*.npz"))
        or any(out.glob("*.pending"))
        or len(set(ids)) != len(ids)
        or summary["attempted"] != 1200
        or (len(ids), sum(sizes), max(sizes), targets, ready)
        != (
            summary["delivered"],
            summary["bytes"],
            summary["largest"],
            summary["targets"],
            summary["ready"],
        )
    ):
        raise ValueError("inventory mismatch")
    windows = {}
    for n in (8, 16, 32, 64):
        payloads = [sum(sizes[i : i + n]) for i in range(len(sizes) - n + 1)]
        windows[n] = dict(minimum=min(payloads), maximum=max(payloads))
    save(
        out / "audit.json",
        dict(
            summary=digest(out / "storage.json"),
            episodes=len(ids),
            total_bytes=sum(sizes),
            targets=targets,
            mean_bytes=sum(sizes) / len(sizes),
            payload_gib=sum(sizes) / 2**30,
            per_million_targets_gib=sum(sizes) * 1e6 / targets / 2**30,
            observed_windows=windows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    reconcile(args.prior, args.out)
