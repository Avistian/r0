"""Recompute the selection, synthetic reports and ledger chain from retained evidence."""

import argparse
import json
import tempfile
from pathlib import Path

from confirm import digest
from difficulty_confirm import confirm
from difficulty_draw import DISCOVERY, FRESH
from difficulty_search import select
from robust_control import SOURCE


def check(root, prior):
    expected = json.loads((SOURCE.parent / "robust/decision.json").read_bytes())
    if expected["fallback"] != "none/2212110":
        raise ValueError("unexpected base")
    for path in ("best.json", "decision.json", "tasks-test.json"):
        if digest(prior / "review" / path) != digest(SOURCE.parent / "robust" / path):
            raise ValueError("prior changed")
    for seed in DISCOVERY:
        if seed == 36740:
            hashes = json.loads((prior / "review/tasks-test.json").read_bytes())["hashes"]
            bank = prior / "next" / str(seed)
        else:
            hashes = json.loads((prior / "review/best.json").read_bytes())["hashes"]
            bank = prior
        if any(digest(bank / path) != sha for path, sha in hashes.items()):
            raise ValueError("changed reference")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for seed in (*DISCOVERY, *FRESH):
            (scratch / str(seed)).symlink_to((root / str(seed)).resolve(), target_is_directory=True)
            if seed in DISCOVERY:
                p = f"screen-{seed}.json"
                (scratch / p).symlink_to((root / p).resolve())
        select(scratch)
        confirm(scratch, prior)
        for f in scratch.iterdir():
            if not f.is_symlink() and digest(f) != digest(root / f.name):
                raise ValueError(f"mismatch in {f.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    args = p.parse_args()
    check(args.root, args.prior)
