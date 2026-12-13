"""Preserve separate classification and regression frontiers without changing selection."""

from pathlib import Path

import numpy as np
from allocation import PAIRS, controls, variants
from allocation_external import check
from breadth_audit import inputs
from confirm import digest
from frontier_external import measure
from frontier_save import skyline, write
from joint_grid import arguments, classification, quotas, settings
from numeric_screen import EVERY, TASKS
from robust_report import save


def flags(values, mask):
    result = np.zeros(len(values), dtype=bool)
    if mask.any():
        result[mask] = skyline(values[mask])
    return result


def compare(task, a, b, pool, ids, local):
    tables, metadata, arena = local
    native = [r for r in b if r["task"] == task]
    index = np.zeros((len(ids) + 1, len(native)), dtype=np.int32)
    index[0] = np.arange(1, len(native) + 1)
    index[1:, : ids.shape[1]] = ids + len(native) + 1
    pad = dict(task="padding", accepted=False, classes=0)
    names, hits = measure(
        task, a, [pad, *native, *pool], index, metadata, arena, list(tables[task].values())
    )
    return names, hits[1:]


def run(args):
    root = args.out
    out = root / "external"
    out.mkdir(exist_ok=True)
    local = inputs(args)
    for task, pairs in zip(TASKS, (EVERY, PAIRS), strict=True):
        for pair in pairs:
            if task == TASKS[0]:
                panels, pool, ids = classification(args, pair)
            else:
                panels, records = controls(
                    args.root / "grid", args.prior, args.difficulty, args.frontier, pair
                )
                pool, keys, ids = variants(
                    [c for c in records if c[0]["task"] == task], allocation_grid=quotas
                )
            for seed, (a, b, *_) in zip(pair, panels, strict=True):
                path = out / f"{task}-{seed}.npz"
                if path.exists():
                    continue
                if task == TASKS[1]:
                    source = root / "grid1" / f"{seed}.csv"
                    data = np.loadtxt(source, delimiter=",", skiprows=1)
                    if not np.array_equal(data[:, :4], keys):
                        raise ValueError("unmatched regression keys")
                else:
                    source = root / "clf1" / f"{seed}.npz"
                    if np.load(source)["values"].shape != (len(ids), 20):
                        raise ValueError("incomplete screen")
                names, hits = compare(task, a, b, pool, ids, local)
                if task == TASKS[1]:
                    for j in (1, keys.index((0, 100, 12, 914)), len(ids) - 1):
                        if not np.allclose(
                            check([pool[i] for i in ids[j]], a, b, local),
                            hits[j] / 100,
                            rtol=0,
                            atol=1e-8,
                        ):
                            raise ValueError("scalar regression mismatch")
                with path.with_suffix(".partial").open("wb") as h:
                    np.savez(h, names=names, hits=hits, source=digest(source))
                path.with_suffix(".partial").rename(path)
                print(task, seed, flush=True)
        summarize(root, task, pairs)


def summarize(root, task, pairs):
    out = root / "external"
    panels = []
    synthetic = []
    files = {}
    names = []
    for pair in pairs:
        for seed in pair:
            path = out / f"{task}-{seed}.npz"
            files[path.name] = digest(path)
            data = np.load(path)
            if panels and names != list(data["names"]):
                raise ValueError("changed fields")
            names = list(data["names"])
            if task == TASKS[0]:
                source = root / "clf1" / f"{seed}.npz"
                x = np.load(source)["values"]
                values = np.minimum(x[:, 0], np.quantile(x, 0.1, axis=1))
                keys = settings()
                cols = [
                    "k",
                    "numeric",
                    "mid",
                    "wide",
                    "categorical",
                    "low_rank",
                    "correlation",
                    "wide_categorical",
                ]
                take = np.ones(len(keys), bool)
                floor = 0.85
            else:
                source = root / "grid1" / f"{seed}.csv"
                x = np.loadtxt(source, delimiter=",", skiprows=1)
                values = x[:, 4:6].min(1)
                keys = x[:, :4].astype(int)
                cols = ["shape", "noise", "k", "quota"]
                take = keys[:, -1] >= 0
                floor = 0.8
            if digest(source) != str(data["source"]):
                raise ValueError("changed synthetic input")
            panels.append(data["hits"][take])
            synthetic.append(values[take])
    keys = keys[take]
    worst = np.min(synthetic, axis=0)
    passing = worst >= floor
    fields = [*cols, "minimum", "passing"]
    parts = [keys, worst[:, None], passing.astype(int)[:, None]]
    counts = {}
    for prefix, x, n in [
        ("mean", np.sum(panels, axis=0), 100 * len(panels)),
        ("floor", np.min(panels, axis=0), 100),
    ]:
        parts.append(np.round(x / n, 6))
        fields.extend(prefix + "_" + k for k in names)
        for label, mask in [("all", np.ones(len(keys), bool)), ("passing", passing)]:
            tag = prefix + "_" + label
            keep = flags(x, mask)
            fields.append(tag)
            parts.append(keep.astype(int)[:, None])
            counts[tag] = int(keep.sum())
    board = out / f"{task}.csv"
    write(board, fields, np.hstack(parts))
    save(
        out / f"{task}.json",
        dict(
            files=files,
            rows=len(keys),
            passing=int(passing.sum()),
            counts=counts,
            board=digest(board),
        ),
    )


if __name__ == "__main__":
    p = arguments()
    for arg in ("cache", "openml"):
        p.add_argument(arg, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    run(p.parse_args())
