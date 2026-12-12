"""Recheck a synthetic shortlist on two independent, disjoint address ranges."""

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np
from confirm import digest
from difficulty_draw import pair
from difficulty_visible import visible
from frontier_panels import assemble, variations
from response import native
from robust_control import SOURCE
from robust_report import metrics, save
from screen import observation, schedule, score

from r0.modules.generation import TrainingMixture

NEW = {36770: 55248, 36780: 58848}
PICKS = ("00000", "00402", "00404", "30503", "30505", "44444", "55555")


def proposal(job):
    bank, i, f, k = job
    start = time.monotonic()
    info, x, y = native(bank, i)
    a, u = pair(x, y, i, f, k, 0)
    plan = TrainingMixture("reference", core="official")
    old = observation(info.copy(), plan.observe(i, a, u), i, f, k, start)
    if f in ("factor", "graph-augmented"):
        return old, None, None
    start = time.monotonic()
    b, _ = pair(x, y, i, f, k, 2)
    if np.array_equal(a, b, equal_nan=True):
        return old, None, None
    if a.shape != b.shape:
        return old, None, visible((bank, old))
    changed = observation(info.copy(), plan.observe(i, b, u), i, f, k, start)
    return old, changed, None


def panel(root, seed):
    folder = root / str(seed)
    old = []
    crossed = []
    exposed = []
    for base, r, patch in map(json.loads, (folder / "choices.jsonl").read_text().splitlines()):
        old.append(base)
        crossed.append((r or base, None, "narrow" if patch else "other"))
        if patch:
            exposed.append(patch)
    if len(old) != 1200 or {r["address"] for r in old} != set(
        range(NEW[seed] + 6000, NEW[seed] + 7200)
    ):
        raise ValueError("unexpected address set")
    arms = variations(old, crossed, exposed)

    def read(name):
        return list(map(json.loads, (folder / f"{name}.jsonl").read_text().splitlines()))

    return read("anchor"), dict(
        native=read("baseline"), **{code: assemble(arms, code) for code in PICKS}
    )


def run(root):
    save(
        root / "repeat-plan.json",
        dict(selection=digest(root / "selection.json"), picks=PICKS, panels=NEW),
    )
    with mp.get_context("fork").Pool(10) as workers:
        for seed, offset in NEW.items():
            folder = root / str(seed)
            folder.mkdir()
            for name in ("anchor", "baseline", "choices"):
                source = SOURCE / "incumbent.json" if name == "choices" else name
                jobs = ((root, *j) for j in schedule(source, offset))
                with (folder / f"{name}.jsonl").open("x") as stream:
                    for record in workers.imap(
                        proposal if name == "choices" else score, jobs, chunksize=4
                    ):
                        print(json.dumps(record, allow_nan=False), file=stream)
                print(seed, name, flush=True)
            a, profiles = panel(root, seed)
            save(
                root / f"{seed}.json",
                dict(
                    hashes={p.name: digest(p) for p in folder.glob("*.jsonl")},
                    metrics=metrics(profiles, a),
                ),
            )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
