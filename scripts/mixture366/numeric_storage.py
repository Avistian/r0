"""Rebuild regular candidate 6 from pinned source and verify every compact file."""

import argparse
import json
import os
from pathlib import Path

from breadth_audit import TASKS, load_test
from confirm import digest
from core_audit import fill
from diversity_inventory import verify
from diversity_storage import prepare
from numeric_validation import FREEZE, OFFSETS, PAIRS, choose, packet
from robust_control import SOURCE
from upstream import ARCHIVE, PIN, install


def delivery(root, seed):
    replay = FREEZE.parent / "replay.json"
    manifest = json.loads(replay.read_bytes())
    key = f"audit-{seed}/mix-6-delivery.csv"
    checks = [
        (root / "replay.json", digest(replay)),
        (root / "decision.json", manifest["decision"]),
        (root / "frozen.json", manifest["freeze"]),
        (SOURCE / "incumbent.json", manifest["weights"]),
        (root / key, manifest["files"][key]),
    ]
    if any(digest(path) != sha for path, sha in checks) or (
        manifest["source_commit"],
        manifest["source_archive"],
        manifest["selection"],
    ) != (PIN, ARCHIVE, "mix-6"):
        raise ValueError("unmatched candidate 6 evidence")
    return root / key


def run(args):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    install(args.source.resolve())
    frozen = packet(args.root)
    for pair in PAIRS:
        path = delivery(args.root, pair[0])
        _, raw = load_test(args.root, pair, frozen["plans"], offsets=OFFSETS)
        rows = raw["breadth"]
        variant = {t: frozen["plans"]["breadth"][t][:3] for t in TASKS}
        out = args.out / str(pair[0])

        def pick(records):
            c = choose(records, frozen["core"], frozen["weights"][5])
            r = fill(records, "regression", frozen["core"]["regression"], [])
            return sorted(c + r, key=lambda item: item["address"])

        prepare(out, rows, path, variant=variant, selector=pick)
        verify(out, path, {r["address"]: r for r in rows})
        print(pair[0], "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
