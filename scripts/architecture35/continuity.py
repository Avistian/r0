"""Verify that the continuation begins with every prediction of the original 10k run."""

import csv
import hashlib

from mixture367 import tabicl_queries as queries

from . import continuation as follow
from . import train, watch


def snapshots(folder, step):
    with (folder / "identities.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) == step]
    if [(r["arm"], int(r["seed"])) for r in rows] != list(follow.PARENTS):
        raise ValueError("unmatched opening snapshot grid")
    return rows


def reencode(arm, seed, predictions):
    """The recipe and relative step changed. Restore just those fields before hashing."""
    recipe = train.Recipe(arm, seed, "medium", follow.PARENT_STEPS, "muon")
    parent = dict(
        recipe=recipe.record(), step=recipe.steps, fingerprint=follow.PARENTS[arm, seed][1]
    )
    return hashlib.sha256(queries.encode(parent, predictions)).hexdigest()


def match(reports, files):
    result = []
    for row in snapshots(watch.PARENT, follow.PARENT_STEPS):
        arm, seed = row["arm"], int(row["seed"])
        report = reports[arm, seed]
        recipe = train.Recipe(arm, seed, "medium", follow.STEPS, "muon", extend=True)
        expected = dict(recipe=recipe.record(), step=0, fingerprint=row["fingerprint"])
        if report["model"] != expected:
            raise ValueError("wrong identity at opening")
        raw = queries.read(files[arm, seed], expected, report["private_sha256"])
        n = sum(len(r["query_ids"]) for r in raw)
        parent_sha = reencode(arm, seed, raw)
        if len(raw) != 48 or n != 40837 or parent_sha != row["queries_sha256"]:
            raise ValueError("different development predictions at opening")
        result.append(
            dict(
                arm=arm,
                seed=seed,
                queries=n,
                opening_sha256=report["private_sha256"],
                with_parent_metadata=parent_sha,
            )
        )
    return result


def verify(folder):
    """The anonymous errors and claimed private digests must match both public snapshots."""
    if (folder / "errors-0.csv").read_bytes() != (watch.PARENT / "errors-10000.csv").read_bytes():
        raise ValueError("changed public opening errors")
    expected = []
    parents = snapshots(watch.PARENT, follow.PARENT_STEPS)
    for old, new in zip(parents, snapshots(folder, 0), strict=True):
        expected.append(
            dict(
                arm=old["arm"],
                seed=int(old["seed"]),
                queries=40837,
                opening_sha256=new["queries_sha256"],
                with_parent_metadata=old["queries_sha256"],
            )
        )
    if watch.read(folder / "continuity.json") != expected:
        raise ValueError("unmatched continuity proof")
