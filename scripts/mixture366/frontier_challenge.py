"""Reopen the six synthetic panels and replay tied response leaders on two more panels."""

import argparse
import multiprocessing as mp
import warnings
from pathlib import Path

from confirm import digest
from frontier_panels import PANELS
from frontier_repeat import NEW, panel
from frontier_synthetic import margins, read
from response import FAMILIES
from robust_draws import variants
from robust_report import metrics, save
from robust_search import LAWS

BASE = "2212110"


def shortlist(root):
    paths = [root / "full" / f"synthetic-{s}.csv" for s in PANELS]
    data = list(map(read, paths))
    if len(data[0]) != 12881 or any(d.keys() != data[0].keys() for d in data):
        raise ValueError("unmatched panels")

    def rank(name):
        rows = [d[name] for d in data]
        return min(map(margins, rows)), min(min(r["qclf"] - 0.85, r["qreg"] - 0.80) for r in rows)

    ranks = {k: rank(k) for k in data[0]}
    best = max(ranks.values())
    tied = sorted(k for k, v in ranks.items() if v == best)
    if any(not k.startswith("none/") for k in tied):
        raise ValueError("unexpected winning schedule")
    save(
        root / "challenge.json",
        dict(
            files={p.name: digest(p) for p in paths},
            best=best,
            tied=tied,
            incumbent=ranks["visible/00000"],
        ),
    )
    return [k.split("/")[1] for k in tied]


def run(root):
    codes = shortlist(root)
    changed = {f for j, f in enumerate(FAMILIES) if any(c[j] != BASE[j] for c in codes)}
    with mp.get_context("fork").Pool(6) as pool:
        for seed in NEW:
            anchor, previous = panel(root, seed)
            old = previous["00000"]
            jobs = [
                (root, r["address"], r["family"], r["setting"])
                for r in old
                if r["family"] in changed
            ]
            patch = {
                j[1]: x for j, x in zip(jobs, pool.map(variants, jobs, chunksize=4), strict=True)
            }

            def choose(r, code, patch=patch):
                if r["family"] not in changed:
                    return r
                i = FAMILIES.index(r["family"])
                bank = patch[r["address"]]
                if bank[LAWS[int(BASE[i])]]["identity"] != r["identity"]:
                    raise ValueError("failed incumbent replay")
                return bank[LAWS[int(code[i])]]

            profiles = {"native": previous["native"], BASE: old}
            profiles.update({code: [choose(r, code) for r in old] for code in codes})
            scores = metrics(profiles, anchor)
            save(
                root / f"challenge-{seed}.json",
                dict(
                    replayed=len(jobs),
                    metrics={
                        k: {f: v[f] for f in ("counts", "after", "sensitivity", "checks")}
                        for k, v in scores.items()
                        if k != "native"
                    },
                ),
            )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
