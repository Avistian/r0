"""Audit table uniqueness under permutations and trace repeated query vectors to the source."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from architecture35 import frozen, monitors, stability
from mixture367 import tabicl_train, training_windows


def key(x):
    """Forget the split, row order and even separate feature orders per row."""
    sorted_rows = np.sort(x, axis=1)
    records = sorted_rows.view(f"V{4 * x.shape[1]}").ravel()
    return hashlib.sha256(np.sort(records)).digest()


def matches(x):
    rows = x.view(f"V{x.strides[0]}").ravel()
    return np.isin(rows[frozen.CONTEXT :], rows[: frozen.CONTEXT])


def sources(pool, monitor):
    if monitor:
        path = pool / "monitors.json"
        if frozen.sha(path) != monitors.SOURCE:
            raise ValueError("unexpected monitor sources")
        return json.loads(path.read_text())["balanced_validation"]
    return frozen.schedules(pool)[0]


def windows(pool, record, size):
    x, y = tabicl_train.sample(pool, record, size * frozen.CONTEXT, size * frozen.QUERIES)
    if size == 1:
        return [(x, y)]
    return list(training_windows.views(x, y, range(size)))


def original(view, labels, raw):
    stream = io.BytesIO()
    frozen.write(stream, view, labels)
    if stream.getvalue() != raw:
        raise ValueError("different source encoding")
    if len(set(view.row_ids)) != len(view.row_ids):
        raise ValueError("duplicate row identity")
    values = view.values.copy()
    values[values == 0] = 0
    return matches(np.column_stack((view.tags, values.view(np.uint8))))


def scan(pool, path, entries, expected, *, monitor):
    stats = {task: Counter() for task in monitors.COUNTS}
    seen = set()
    checksum = hashlib.sha256()
    size = 1 if monitor else 4
    records = sources(pool, monitor)
    if len(records) * size != len(entries):
        raise ValueError("wrong source count")
    with path.open("rb") as stream:
        for i, (start, width, classes) in enumerate(entries):
            if stream.tell() != 4 * start:
                raise ValueError("wrong offset")
            if i % size == 0:
                views = None
            raw = stream.read(4096 * (width + 1))
            checksum.update(raw)
            x = np.frombuffer(raw, "<f4", count=1024 * width).reshape(1024, width).copy()
            if not np.isfinite(x).all():
                raise ValueError("nonfinite predictors")
            x[x == 0] = 0
            seen.add(key(x))
            equal = matches(x)
            n = int(equal.sum())
            before = 0
            same_target = 0
            if n:
                if views is None:
                    views = windows(pool, records[i // size], size)
                original_equal = original(*views[i % size], raw)
                if (original_equal & ~equal).any():
                    raise ValueError("raw match missing from prepared pairs")
                before = int(original_equal.sum())
                y = np.frombuffer(raw, "<f4", offset=x.nbytes)
                xy = np.column_stack((x, y))
                xy[xy == 0] = 0
                same_target = int(matches(xy).sum())
            counts = stats[stability.kind(classes)]
            counts.update(
                views=1,
                queries=frozen.QUERIES,
                matches=n,
                raw_matches=before,
                also_same_target=same_target,
                any_match=int(n > 0),
                all_match=int(n == frozen.QUERIES),
            )
            counts["maximum"] = max(counts["maximum"], n)
            if (i + 1) % 5000 == 0:
                print(i + 1, "keys", len(seen), flush=True)
        if stream.read(1) or checksum.hexdigest() != expected:
            raise ValueError("wrong file digest")
    return seen, {"keys": len(seen), "tasks": stats}


def run(pool, cache):
    train = frozen.verify(cache)
    held = monitors.verify(cache)
    y, b = scan(pool, cache / "monitor.bin", held, monitors.DATA, monitor=True)
    print("monitor", b, flush=True)
    x, a = scan(pool, cache / "ranks.bin", train["entries"], train["data"], monitor=False)
    return dict(training=a, monitor=b, cross_set_matches=len(x & y))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    summary = json.dumps(run(args.pool, args.cache), indent=2, sort_keys=True)
    with args.out.open("x") as stream:
        stream.write(summary + "\n")
    print(summary)
