"""Recompute paired response identities and reconcile delivered inventory from raw records."""

import argparse
import csv
import multiprocessing as mp
import warnings
from pathlib import Path

from confirm import digest
from diversity366 import PAIRS, RECIPES, banks, selections
from diversity_audit import TEST, fresh
from diversity_draw import choices
from robust_report import save


def replay(job):
    root, r, s = job
    computed = choices((root, r["address"], r["family"], r["setting"]))
    fields = ("address", "sha256", "identity", "reason", "accepted", "features", "classes")
    for old, new in zip((r, s), computed, strict=True):
        if any(old[k] != new[k] for k in fields):
            raise ValueError("replay mismatch")
    return r["address"]


def verify(root, prior, frontier):
    old, panels = [fresh(root, i) for i in range(2)]
    jobs = [
        (root, r, s)
        for (_, _, a), (_, _, b) in zip(old, panels, strict=True)
        for r, s in zip(a, b, strict=True)
    ]
    with mp.get_context("fork").Pool(6) as pool:
        replayed = set(pool.imap(replay, jobs, chunksize=4))
    if len(replayed) != 2400:
        raise ValueError("missing replay")
    hashes = {}
    for pair in (*PAIRS, tuple(TEST)):
        folder = root / ("fresh" if pair == tuple(TEST) else "development")
        data = panels if pair == tuple(TEST) else banks(prior, frontier, pair, RECIPES[1])
        raw = [r for _, _, rows in data for r in rows]
        chosen = {r["identity"] for r in dict(selections(raw, "relative"))[1008]}
        if len(chosen) != 1008:
            raise ValueError("duplicate identity")
        path = folder / f"{pair[0]}-delivery.csv"
        with path.open() as stream:
            for r, row in zip(raw, csv.DictReader(stream), strict=True):
                if (
                    int(row["address"]),
                    row["identity"],
                    int(row["accepted"]),
                    int(row["delivered"]),
                ) != (r["address"], r["identity"], r["accepted"], r["identity"] in chosen):
                    raise ValueError("delivery mismatch")
        hashes[path.name] = digest(path)
        for group in ("family", "shape"):
            with (folder / f"{pair[0]}-{group}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
                for field, total in (
                    ("attempts", 2400),
                    ("delivered", 1008),
                    ("accepted", sum(r["accepted"] for r in raw)),
                ):
                    if sum(int(r[field]) for r in rows) != total:
                        raise ValueError("group totals differ")
    save(
        root / "replay.json",
        dict(
            addresses=len(replayed),
            responses=2 * len(replayed),
            delivery=hashes,
            ranking=digest(root / "expanded/ranking.json"),
        ),
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "frontier"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    verify(args.root, args.prior, args.frontier)
