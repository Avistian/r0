"""Cross-check transformed columns against a second replay of the original S1 recipe."""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_origins import SCRIPT, Origin, inventory, offline, sha, trace

PROJECT = SCRIPT.parents[1]
OPERATIONS = ("masked", "narrow", "quantized", "tail")


def narrow(row, source, table):
    """Use column identity when two graph nodes produced identical values."""
    i = row["address"]
    if row["shape"] == "narrow":
        # Replay the archived S1 permutation and width draw independently of
        # the generator. Identical columns can have different categorical origins.
        rng = np.random.default_rng([37205, i])
        indices = rng.permutation(source.shape[1])[: int(rng.integers(2, 5))]
    elif row["shape"] == "ordinary" and row["arm"] == "history":
        # The History response keeps the most varied columns, breaking ties by seed.
        order = np.random.default_rng([36752, i]).permutation(source.shape[1])
        indices = sorted(order, key=lambda j: -len(np.unique(source[:3072, j])))[:4]
    else:
        raise ValueError("unrecognized column selection")
    if len(set(indices)) != len(indices) or not np.array_equal(source[:, indices], table):
        raise ValueError("width reduction did not reproduce the observed features")
    return indices


def replay(row, args, monitor, prior, recipe):
    """Regenerate the target and feature transform, including all of their randomness."""
    i, w = row["address"], row["width"]
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        prior.produce((Path(tmp), i, 4096, 3072), widths=(w,) * 4)
        with np.load(Path(tmp) / f"{i}.npz", allow_pickle=False) as table:
            x, y = table["x"], table["y"]
    if sha(x.tobytes() + y.tobytes()) != row["source_sha256"]:
        raise ValueError(f"{i}: different raw source")
    categories = monitor.take(x)
    observed = trace(args.pool, row, x, categories)
    again = dict(row)
    table = recipe.render(row["arm"], again, x, y)
    op = row["operation"]
    if again["operation"] != op or table.identity != row["identity"]:
        raise ValueError(f"{i}: different transformed features, response or operation")
    if op == "narrow":
        indices = narrow(row, x, table.x)
        provenance = "".join("C" if categories[j] else "N" for j in indices)
        if any(a not in (b, "?") for a, b in zip(observed, provenance, strict=True)):
            raise ValueError("column identity disagrees with values")
        return observed, provenance
    # In the archived History recipe a width reduction can have the same shape
    # only at widths <=4. These would require reconstructing a permutation.
    if table.x.shape != x.shape or x.shape[1] <= 4 or len(categories) != len(observed):
        raise ValueError("unexpected possible reordering")
    provenance = "".join("C" if cat else "N" for cat in categories)
    for j, (before, after) in enumerate(zip(provenance, observed, strict=True)):
        if after == "?":
            # Tails and quantile bins change marginal values. Both operations
            # preserve weak order within the same column over every row.
            if op not in ("quantized", "tail"):
                raise ValueError("unexpected unobserved values")
            order = np.argsort(x[:, j])
            source, values = x[order, j], table.x[order, j]
            if (
                not np.isfinite(values).all()
                or np.any(np.diff(values) < 0)
                or np.any((np.diff(source) == 0) & (np.diff(values) != 0))
            ):
                raise ValueError("unexpected change in value order or ties")
        elif before != after:
            raise ValueError("replayed graph and observed columns disagree")
    return observed, provenance


def main(args):
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.ignore_environment:
        raise ValueError("use PYTHONHASHSEED=0 without environment isolation")
    sys.addaudithook(offline)
    sys.path[:0] = [str(SCRIPT), str(PROJECT / "scripts/mixture367"), str(PROJECT / "src")]
    import upstream

    upstream.install(args.upstream.resolve())
    import pilot_recipe
    from tabicl.prior._graph_scm import GraphSCM

    monitor = Origin(GraphSCM)
    records, hashes = inventory(args.pool)
    rows = sorted(
        (r for group in records.values() for r in group if r["operation"] in OPERATIONS),
        key=lambda r: r["identity"],
    )
    for arm in {row["arm"] for row in rows}:
        publication = json.loads((args.pool / arm / "pool/published.json").read_bytes())
        if publication["recipe"] != pilot_recipe.recipe(arm):
            raise ValueError("different pool recipe")
    if args.sample:
        examples = [r for op in OPERATIONS for r in [x for x in rows if x["operation"] == op][:3]]
        rows = examples + [r for r in rows if r["address"] == 3794536 and r not in examples]
    counts = Counter()
    start = time.monotonic()
    with args.out.open("x") as stream:
        header = dict(
            selection=hashes,
            archive=upstream.ARCHIVE,
            recipe=sha(Path(pilot_recipe.__file__).read_bytes()),
            source=sha(Path(__file__).read_bytes()),
            rows=len(rows),
        )
        print(json.dumps(header, sort_keys=True), file=stream)
        for pos, row in enumerate(rows, 1):
            observed, provenance = replay(row, args, monitor, upstream, pilot_recipe)
            op = row["operation"]
            counts[op] += 1
            result = dict(identity=row["identity"], observed=observed, provenance=provenance)
            print(json.dumps(result, sort_keys=True), file=stream, flush=True)
            if args.sample or not pos % 50 or pos == len(rows):
                print(
                    f"rewrites={pos}/{len(rows)} operation={op} "
                    f"seconds={time.monotonic() - start:.1f}",
                    flush=True,
                )
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", action="store_true")
    main(parser.parse_args())
