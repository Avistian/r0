"""Reconcile repeat receipts, replay changed targets and report benchmark diagnostics."""

import argparse
import csv
import json
import multiprocessing as mp
import warnings
from pathlib import Path

from arena366 import audit
from confirm import digest
from extra_real import compare, contexts
from frontier_repeat import NEW, PICKS, panel, proposal
from open_profiles import metadata, review
from portfolio import ledger
from report import TASKS
from robust_control import SOURCE
from robust_report import metrics, save


def replay(job):
    root, old, changed, patch = job
    r, s, t = proposal((root, old["address"], old["family"], old["setting"]))

    def key(a):
        if a is None:
            return None
        return a["identity"], a["reason"], a["accepted"]

    if (key(old), key(changed), list(map(key, patch or []))) != (
        key(r),
        key(s),
        list(map(key, t or [])),
    ):
        raise ValueError("changed response")
    return [v["identity"] for v in (r, s, *(t or [])) if v is not None]


def verify(root):
    plan = json.loads((root / "repeat-plan.json").read_bytes())
    if plan["selection"] != digest(root / "selection.json") or plan["picks"] != list(PICKS):
        raise ValueError("changed shortlist")
    identities = []
    with mp.get_context("fork").Pool(6) as pool:
        for seed in NEW:
            data = json.loads((root / f"{seed}.json").read_bytes())
            folder = root / str(seed)
            if any(digest(folder / f) != sha for f, sha in data["hashes"].items()):
                raise ValueError("changed ledger")
            anchor, profiles = panel(root, seed)
            if metrics(profiles, anchor) != data["metrics"]:
                raise ValueError("changed metrics")
            jobs = ((root, *r) for r in ledger(folder / "choices.jsonl"))
            for keys in pool.imap(replay, jobs, chunksize=4):
                identities.extend(keys)
    save(
        root / "replay.json",
        dict(
            repeat=digest(root / "repeat-plan.json"),
            replayed=len(identities),
            distinct=len(set(identities)),
        ),
    )


def external(root, cache, openml, *paths):
    desc = SOURCE.parent / "robust/tabarena.csv"
    files = {p.name: digest(p) for p in (desc, *paths)}
    if files != json.loads((SOURCE.parent / "difficulty/profiles.json").read_bytes())["files"]:
        raise ValueError("changed metadata")
    with desc.open() as f:
        arena = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    tables = {t: {} for t in TASKS}
    for t, name, draws in contexts(cache, openml):
        tables[t][name] = draws
    if [len(tables[t]) for t in TASKS] != [14, 3]:
        raise ValueError("changed table count")
    for seed in NEW:
        anchor, profiles = panel(root, seed)
        real = {}
        for name, rows in profiles.items():
            if name == "native":
                continue
            real[name] = {}
            for t in TASKS:
                rec = compare(
                    dict(anchor=anchor, baseline=profiles["native"], best=rows), t, tables[t]
                )
                if name != "00000":
                    rec.pop("by_table")
                real[name][t] = rec
        save(root / f"real-{seed}.json", real)
        save(root / f"open-{seed}.json", review(metadata(paths), profiles))
        save(root / f"arena-{seed}.json", audit(arena, profiles))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--external", type=Path, nargs=5)
    args = p.parse_args()
    if args.external:
        external(args.root, *args.external)
    else:
        verify(args.root)
