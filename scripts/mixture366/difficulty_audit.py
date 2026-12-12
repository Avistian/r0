"""Reconstruct confirmation draws and audit external coverage only after the decision."""

import argparse
import csv
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from arena366 import audit
from confirm import digest
from difficulty_confirm import eligible, panel_for, selection
from difficulty_draw import FRESH, pair
from difficulty_search import OLD
from extra_real import compare, contexts
from open_profiles import metadata, review
from report import TASKS
from response import FAMILIES, N, native
from robust_control import SOURCE
from robust_report import save

from r0.modules.generation import TrainingMixture


def replay(job):
    root, code, r = job
    i = r["address"]
    f = r["family"]
    level = int(code[FAMILIES.index(f)])
    info, x, y = native(root, i)
    if info["sha256"] != r["sha256"]:
        raise ValueError("unexpected source")
    x, y = pair(x, y, i, f, r["setting"], level)
    t = TrainingMixture("reference", core="official").observe(i, x, y)
    if (t.reason, t.accepted, t.identity) != (r["reason"], r["accepted"], r["identity"]):
        raise ValueError("changed observation")
    if t.accepted:
        t.episode()
    return dict(
        identity=t.identity,
        accepted=t.accepted,
        reason=t.reason,
        width=x.shape[1],
        classification=bool(i % 3),
        missing=bool(np.isnan(x).any()),
        unseen=bool(i % 3 and set(y[N:]) - set(y[:N])),
        minority=min(np.unique(y[:N], return_counts=True)[1]) / N if i % 3 else None,
    )


def verify(root, prior):
    decision = json.loads((root / "decision.json").read_bytes())
    leader = selection(root)
    if (
        decision["leader"] != leader
        or decision["prior"] != digest(prior / "review/decision.json")
        or decision["freeze"] != digest(root / "frozen.json")
        or any(digest(root / p) != sha for p, sha in decision["hashes"].items())
    ):
        raise ValueError("changed evidence")
    checks = {
        str(seed): eligible(json.loads((root / f"{seed}.json").read_bytes()), leader)
        for seed in FRESH
    }
    chosen = leader if all(all(r.values()) for r in checks.values()) else OLD
    if checks != decision["checks"] or chosen != decision["fallback"]:
        raise ValueError("changed decision")
    return leader, chosen


def reconstruct(root, prior):
    leader, chosen = verify(root, prior)
    records = {}
    seen = set()
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(6) as pool:
        for seed in FRESH:
            _, panel = panel_for(root, prior, seed, leader)
            records[seed] = {}
            for code in dict.fromkeys([OLD, leader]):
                rows = list(pool.imap(replay, ((root, code, r) for r in panel[code]), chunksize=6))
                ids = {r["identity"] for r in rows}
                if len(ids) != len(rows) or seen.intersection(ids):
                    raise ValueError("duplicate within or across panels")
                records[seed][code] = {}
                for key, subset in (
                    ("observed", rows),
                    ("accepted", [r for r in rows if r["accepted"]]),
                ):
                    clf = [r for r in subset if r["classification"]]
                    records[seed][code][key] = dict(
                        tables=len(subset),
                        rows=len(subset) * 1024,
                        targets=len(subset) * (1024 - N),
                        reason=Counter(r["reason"] for r in subset),
                        narrow=sum(r["width"] <= 4 for r in subset),
                        missing=sum(r["missing"] for r in subset),
                        classification=len(clf),
                        unseen_query_class=sum(r["unseen"] for r in clf),
                        minority_quantiles=np.quantile(
                            [r["minority"] for r in clf], [0.1, 0.5, 0.9]
                        ).tolist(),
                    )
            seen.update(r["identity"] for code in (OLD, leader) for r in panel[code])
    save(
        root / "replay.json",
        dict(
            decision=digest(root / "decision.json"),
            fallback=chosen,
            unique=len(seen),
            records=records,
        ),
    )


def external(root, prior, cache, openml, *paths):
    leader, chosen = verify(root, prior)
    tables = {task: {} for task in TASKS}
    for task, name, draws in contexts(cache, openml):
        tables[task][name] = draws
    if [len(tables[t]) for t in TASKS] != [14, 3]:
        raise ValueError("incomplete real audit")
    desc = SOURCE.parent / "robust/tabarena.csv"
    manifest = json.loads((SOURCE.parent / "robust/arena.json").read_bytes())
    if digest(desc) != manifest["table"]:
        raise ValueError("changed TabArena inventory")
    with desc.open() as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    for seed in FRESH:
        anchor, panel = panel_for(root, prior, seed, leader)
        scores = {}
        for code in panel:
            if code == "native":
                continue
            scores[code] = {}
            for t in TASKS:
                rec = compare(
                    dict(best=panel[code], baseline=panel["native"], anchor=anchor), t, tables[t]
                )
                if code != chosen:
                    rec.pop("by_table")
                scores[code][t] = rec
        save(root / f"real-{seed}.json", scores)
        save(root / f"arena-{seed}.json", dict(table=digest(desc), results=audit(rows, panel)))
        save(
            root / f"open-{seed}.json",
            dict(sha256={p.name: digest(p) for p in paths}, panels=review(metadata(paths), panel)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("--external", type=Path, nargs=5)
    args = p.parse_args()
    if args.external:
        external(args.root, args.prior, *args.external)
    else:
        reconstruct(args.root, args.prior)
