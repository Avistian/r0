"""Recompute the selection receipt and replay every fallback table from raw inputs."""

import argparse
import json
import multiprocessing as mp
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import torch
from catalog import evaluate
from confirm import digest
from response import native, response
from robust_control import PANELS
from robust_draws import curved
from robust_report import confirm, finalists, save

from r0.modules.generation import TrainingMixture


def replay(job):
    root, seed, laws, r = job
    i, f = r["address"], r["family"]
    if i < 1152:
        result = evaluate((root / str(seed), seed, i, "argmax"))
    else:
        info, x, y = native(root, i)
        if info["sha256"] != r["sha256"]:
            raise ValueError("wrong raw input")
        if laws[f] == "curved":
            y = curved(x, y, i, f)
        else:
            features, y = response(x, y, i, f, r["setting"])
            if laws[f] == "incumbent":
                x = features
        t = TrainingMixture("reference", core="official").observe(i, x, y)
        if t.accepted:
            t.episode()
        result = dict(family=f, identity=t.identity, reason=t.reason, accepted=t.accepted)
    for k in ("family", "error", "identity", "reason", "accepted"):
        if r.get(k) != result.get(k):
            raise ValueError(f"replay mismatch {seed} {i} {k}")
    return result.get("identity")


def audit(root, out):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "confirmation"
        confirm(root, folder)
        for file in folder.iterdir():
            if digest(file) != digest(out / file.name):
                raise ValueError(f"changed evidence {file.name}")
    plan = json.loads((out / "best.json").read_bytes())
    name = plan["fallback"]
    records = {}
    seen = set()
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(7) as workers:
        for seed in PANELS:
            _, panel = finalists(root, seed, [name])
            rows = panel[name]
            jobs = ((root, seed, plan["laws"], r) for r in rows)
            ids = [i for i in workers.imap(replay, jobs, chunksize=8) if i is not None]
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError("repeated identity")
            seen.update(ids)
            records[seed] = dict(
                proposed=len(rows),
                materialized=len(ids),
                delivered=sum(r["accepted"] for r in rows),
                errors=Counter(r["error"] for r in rows if "error" in r),
            )
    save(
        out / "replay.json",
        dict(best=digest(out / "best.json"), distinct=len(seen), panels=records),
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.root, args.out)
