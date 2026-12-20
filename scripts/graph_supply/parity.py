"""Matched distribution and OOB checks. Include every attempted address."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from r0.modules.generation import mixture_gate as gate
from r0.modules.generation import mixture_numeric

from . import forest, graph
from .demand import ROWS
from .measure import isolate
from .reference import original as _original


def ks(x, z):
    if np.array_equal(x, z):
        return 0.0
    a, b = np.sort(x), np.sort(z)
    points = np.union1d(a, b)
    delta = np.searchsorted(a, points, side="right") - np.searchsorted(b, points, side="right")
    return int(np.abs(delta).max()) / len(x)


def compare(x, y, z, t, classes, before, after, *, masked=False):
    if (
        x.ndim != 2
        or x.shape != z.shape
        or y.shape != t.shape
        or y.shape != (len(x),)
        or not len(x)
        or not x.shape[1]
        or not all(np.isfinite(a).all() for a in (y, t))
        or any(np.isinf(a).any() if masked else not np.isfinite(a).all() for a in (x, z))
    ):
        raise ValueError("parity requires matching finite arrays")
    if masked:
        missing = np.isnan(x)
        if missing.all(axis=0).any() or not np.array_equal(missing, np.isnan(z)):
            raise ValueError("unmatched or entirely missing predictor column")
    identical = np.array_equal(x, z, equal_nan=masked)
    diffs = []
    if not identical:
        for u, v in zip(x.T, z.T, strict=True):
            if masked:
                keep = ~np.isnan(u)
                u, v = u[keep], v[keep]
            diffs.append(ks(u, v))
    maximum = max(diffs, default=0.0)
    gap = 0.0
    if classes:
        a, b = (np.bincount(v, minlength=classes) for v in (y, t))
        if a.size != classes or b.size != classes:
            raise ValueError("labels outside declared vocabulary")
        gap = int(np.abs(a - b).max()) / len(y)
    target = 0.0 if classes else ks(y, t)
    return dict(
        columns=x.shape[1],
        max_ks=maximum,
        target_ks=target,
        class_gap=gap,
        failed_columns=sum(d >= 0.02 for d in diffs),
        original=before,
        optimized=after,
        identical=identical and np.array_equal(y, t),
        passed=maximum < 0.02 and target < 0.02 and gap <= 0.01 and before == after,
    )


def _sample(q, reference):
    try:
        if reference:
            return _original(q), None
        table = graph.draw(q)
        return (table.x, table.y), None
    except graph.Refused as error:
        return None, str(error)


def _oob(q, x, y, method):
    n = q.fit_rows
    return method(mixture_numeric(x[:n], n), y[:n], bool(q.classes), fp32=True)


def paired(case):
    name, n, seed, index = case
    # Cover 0, 25, 50 and 75 percent categorical predictors and all three tasks.
    rng = np.random.default_rng([8442, seed])
    levels = [int(i) for i in rng.integers(2, 10, 128 * (index % 4))]
    levels.extend([0] * (512 - len(levels)))
    rng.shuffle(levels)
    q = graph.Request(seed, n, tuple(levels), (2, 0, 4)[index % 3], name)
    start = time.monotonic()
    original, old_error = _sample(q, True)
    baseline = time.monotonic() - start
    start = time.monotonic()
    optimized, new_error = _sample(q, False)
    revised = time.monotonic() - start
    details = dict(
        reference_s=baseline,
        optimized_s=revised,
        classes=q.classes,
        categorical=sum(k > 0 for k in q.levels),
        fit_rows=q.fit_rows,
    )
    if original is None or optimized is None:
        return dict(**details, passed=False, before_refused=old_error, after_refused=new_error)
    try:
        p, old = _oob(q, *original, gate)
        r, new = _oob(q, *optimized, forest.gate)
    except ValueError as exc:
        if str(exc) != "filter error arithmetic overflow":
            raise
        return dict(**details, passed=False, filter_error=str(exc))
    return dict(
        **details,
        pvalue=p,
        filter_engine=forest.backend(optimized[1][: q.fit_rows], bool(q.classes)),
        new_pvalue=r,
        **compare(*original, *optimized, q.classes, old == "accepted", new == "accepted"),
    )


def run(
    *, repeats, workers, rows=(4096,), names=graph.MECHANISMS, first=0, memory=4096, timeout=600
):
    tasks = (
        (m, n, 71000000 + i, i) for i in range(first, first + repeats) for m in names for n in rows
    )
    for (m, n, seed, i), row in isolate(
        paired, tasks, workers=workers, timeout=timeout, memory=memory
    ):
        yield dict(version=graph.VERSION, mechanism=m, rows=n, width=512, seed=seed, index=i, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--memory", type=int, default=4096)
    parser.add_argument("--rows", nargs="+", type=int, choices=ROWS, default=(4096,))
    parser.add_argument(
        "--names",
        nargs="+",
        choices=(*graph.MECHANISMS, "default"),
        default=(*graph.MECHANISMS, "default"),
    )
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    graph.install(args.upstream)
    for result in run(
        repeats=args.repeat,
        workers=args.workers,
        rows=args.rows,
        first=args.first,
        names=args.names,
        memory=args.memory,
        timeout=args.timeout,
    ):
        print(json.dumps(result, allow_nan=False), flush=True)
