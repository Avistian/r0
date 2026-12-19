"""Audit one support-only 1,024-row draw per physical synthetic training table."""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from context_study import read
from graph_pool import published
from measure import descriptors, scores
from mixture367 import mixture_schedule as schedules
from mixture367 import training_windows
from official_reference import no_network
from plan_mixtures import inventory
from walkthrough_reference import DOC, sha

FIT = 614
OBSERVATIONS = 1024
CONTEXT = 3072
VERSION = "support-614-v1"


def sample_rows(key):
    """Use the same subset of a source when a second arm changes its response."""
    return np.random.default_rng([36776, int(key[:16], 16)]).permutation(CONTEXT)[:OBSERVATIONS]


def numeric(values, tags, strings, categorical):
    x = values.astype(np.float64, copy=True)
    mask = np.array(categorical, dtype=bool)
    if (
        x.shape != tags.shape
        or x.shape[1] != len(mask)
        or not np.all((tags == 0) | (tags == np.where(mask, 3, 1)))
    ):
        raise ValueError("unexpected feature tags")
    x[tags == 0] = np.nan
    active = tags == 3
    if np.any(active):
        levels = np.asarray(strings, dtype=np.float64)
        ids = x[active].astype(np.intp)
        if (
            np.any(ids < 0)
            or np.any(ids >= len(levels))
            or not np.array_equal(ids, x[active])
            or not np.isfinite(levels).all()
            or len(np.unique(levels)) != len(levels)
        ):
            raise ValueError("invalid category dictionary or index")
        x[active] = levels[ids]
    return x


def response(labels, classes, task):
    if task == "regression" and not classes:
        return 0, task, np.asarray(labels, dtype=np.float64)
    if task not in ("binary", "multiclass") or set(labels) - set(classes):
        raise ValueError("invalid classification labels")
    count = 2 if task == "binary" else len(classes)
    _, encoded = np.unique(labels, return_inverse=True)
    if (task == "multiclass" and count < 3) or len(set(labels)) not in range(2, count + 1):
        raise ValueError("invalid classification vocabulary")
    return count, task, encoded.reshape(-1)


def difficulty(rows):
    result = {}
    for task in ("classification", "regression"):
        values = [r["scores"]["gbdt"] for r in rows if r["task"] == task]
        if not values or not np.all(np.isfinite(values)):
            raise ValueError("missing or nonfinite difficulty")
        group = dict(
            tables=len(values),
            weak=sum(v < 0.02 for v in values),
            above_98=sum(v > 0.98 for v in values),
            useful=sum(0.02 <= v <= 0.98 for v in values),
        )
        if task == "regression":
            group["hard"] = sum(v < 0.15 for v in values)
        result[task] = group
    return result


def sources(root, pool, arm):
    if arm == "fresh":
        pool = root / "typed-10000"
        receipt, rows = published(pool)
        return pool, receipt["index_sha256"], rows
    pools, pins = schedules.read_pools(pool)
    prior = read(DOC / "supply.json")
    records = inventory(root / "window-inventory.jsonl", prior)
    if pins != prior["published"]:
        raise ValueError("changed synthetic publications")
    rows = []
    for r in schedules.eligible(pools, "shared", range(86, 94))[arm]:
        match = records.get((arm, r["source_sha256"]))
        if match is not None:
            rows.append(dict(r, effective=match["task"]))
    if len(rows) != sum(prior["per_arm"][arm]["tasks"].values()):
        raise ValueError("wrong number of eligible sources")
    return pool / arm / "pool", pins[arm], rows


def support(pool, row):
    raw = (pool / "ready" / (row["identity"] + ".npz")).read_bytes()
    if sha(raw) != row["sha256"]:
        raise ValueError("changed training table")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        if (
            meta["episode_id"] != row["identity"]
            or meta["task_type"] != row["task_type"]
            or meta["context_count"] != CONTEXT
            or len(meta["context_targets"]) != CONTEXT
            or len(meta["features"]) != row["active"]
        ):
            raise ValueError("unexpected table layout")
        categorical = [f["kind"] == "categorical" for f in meta["features"]]
        x = numeric(
            archive["values"][:CONTEXT], archive["tags"][:CONTEXT], meta["strings"], categorical
        )
        labels = meta["context_targets"]
        task = row.get("effective", row["task_type"])
        vocabulary = meta["classes"]
        if row.get("arm") in ("history", "native", "nine-wide"):
            seen = set(labels)
            vocabulary = [c for c in vocabulary if c in seen]
        count, task, y = response(labels, vocabulary, task)
    return x, y, sum(categorical), count, task


def unique_rows(x, y, classes):
    """Identical full rows include the observed missingness pattern."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    x[x == 0] = 0
    x[np.isnan(x)] = np.nan
    keys = x.view(np.dtype((np.void, x.shape[1] * x.itemsize))).ravel()
    values, ids = np.unique(keys, return_inverse=True)
    windows = training_windows.partition(y, classes)
    return len(values), min(len(np.unique(ids[g])) for g in windows)


def measure(pool, row):
    x, y, categories, count, task = support(pool, row)
    n, m = unique_rows(x, y, count)
    idx = sample_rows(row["source_sha256"])
    sample = x[idx]
    if not np.all(np.isfinite(sample[:FIT]).any(axis=0)):
        raise ValueError("all missing column in 614 measured rows")
    features = descriptors(sample, FIT)
    probes = scores(sample, y[idx], FIT, bool(count))
    if not all(np.isfinite(v) for v in (*features.values(), *probes.values())):
        raise ValueError("nonfinite audit measurement")
    minority = int(min(np.bincount(y))) if task == "binary" else None
    return dict(
        identity=row["identity"],
        source_sha256=row["source_sha256"],
        sha256=row["sha256"],
        accepted=True,
        task="classification" if count else "regression",
        effective=task,
        classes=count,
        observed_classes=len(np.unique(y)) if count else 0,
        categorical=categories,
        minority=minority,
        distinct=n,
        window_min=m,
        support_missing=int(np.isnan(x).sum()),
        features=features,
        scores=probes,
    )


def plan(root, pool, arm, parts, rank):
    if not 0 <= rank < parts <= 16:
        raise ValueError("unexpected partition")
    folder, receipt, rows = sources(root, pool, arm)
    group = rows[rank::parts]
    header = dict(
        diagnostic_only=True,
        version=VERSION,
        arm=arm,
        parts=parts,
        rank=rank,
        implementation=sha(Path(__file__).read_bytes()),
        receipt=receipt,
        size=len(group),
        inputs=schedules.digest(group),
    )
    return folder, header, group


def verify(records, rows):
    if len(records) > len(rows) or any(
        any(r[k] != s[k] for k in ("identity", "sha256", "source_sha256"))
        for r, s in zip(records, rows[: len(records)], strict=True)
    ):
        raise ValueError("unexpected training inputs")


def run(args):
    folder, header, rows = plan(args.root, args.pool, args.arm, args.parts, args.rank)
    if args.resume:
        lines = args.out.read_bytes().splitlines()
        if json.loads(lines[0]) != header or not args.out.read_bytes().endswith(b"\n"):
            raise ValueError("unexpected partial file")
        records = list(map(json.loads, lines[1:]))
        verify(records, rows)
        start = len(records)
    else:
        start = 0
    before = time.monotonic()
    with args.out.open("a" if args.resume else "x") as f:
        if not args.resume:
            print(json.dumps(header, sort_keys=True), file=f, flush=True)
        for i, row in enumerate(rows[start:], start + 1):
            item = measure(folder, row)
            print(json.dumps(item, sort_keys=True, allow_nan=False), file=f, flush=True)
            if i % 64 == 0 or i in (start + 1, len(rows)):
                print(
                    f"source={args.arm} checked={i}/{len(rows)} "
                    f"seconds={time.monotonic() - before:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--arm", choices=(*schedules.ARMS, "fresh"), required=True)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
