"""Estimate task difficulty twice on distinct labeled rows and keep a third check."""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import binary_signal
import numpy as np
import walkthrough_inputs as inputs
from lightgbm import LGBMClassifier, LGBMRegressor
from mixture367 import mixture_schedule as schedules
from mixture367.mixture_validation import relative_skill
from official_reference import no_network
from walkthrough_reference import sha

from r0.modules.generation import mixture_numeric

ORIGINS = "4838d6e96f6b30988b0fa666ba3d119298508f61dbc70454f79ffd9da26a1d55"


def indices(key):
    return np.random.default_rng([36776, int(key[:16], 16)]).permutation(3072).reshape(3, 1024)


def evaluate(x, y, classes, categories):
    """Brier or mean squared error reduction on 410 rows after fitting on 614 others."""
    if (
        x.shape != (1024, len(categories))
        or y.shape != (1024,)
        or not np.isfinite(y).all()
        or np.isinf(x).any()
    ):
        raise ValueError("unexpected probe sample")
    n = 614
    train, test = y[:n], y[n:]
    options = dict(
        n_estimators=24, num_leaves=12, n_jobs=1, verbosity=-1, random_state=0, force_col_wise=True
    )
    present = np.isfinite(x[:n]).any(axis=0)
    # A missing column cannot help prediction when no fit row observes it.
    fit = np.unique(train).size >= 2 and present.any()
    z = mixture_numeric(x[:, present], n) if fit else None
    split = None
    if classes:
        if np.any((y < 0) | (y >= classes)) or not np.all(y == y.astype(int)):
            raise ValueError("classification outside vocabulary")
        truth = np.eye(classes)[test.astype(int)]
        simple = np.bincount(train.astype(int), minlength=classes) / n
        baseline = float(np.mean(np.square(truth - simple).sum(axis=1)))
        loss = baseline
        if fit:
            model = LGBMClassifier(**options).fit(z[:n], train)
            predicted = np.zeros_like(truth)
            predicted[:, model.classes_.astype(int)] = model.predict_proba(z[n:])
            loss = float(np.mean(np.square(truth - predicted).sum(axis=1)))
            if classes == 2:
                rule = binary_signal.fit(x[:n], train.astype(float), categories)
                brier = 2 * np.mean((rule.predict(x[n:]) - test) ** 2)
                split = float(relative_skill(brier, baseline))
    else:
        baseline = float(np.mean(np.square(test - train.mean())))
        loss = baseline
        if fit:
            prediction = LGBMRegressor(**options).fit(z[:n], train).predict(z[n:])
            loss = float(np.mean(np.square(test - prediction)))
    reduction = 1 - loss / baseline if baseline > 0 else None
    if not np.isfinite([loss, baseline, reduction or 0, split or 0]).all():
        raise ValueError("nonfinite error estimate")
    return dict(loss=loss, baseline=baseline, reduction=reduction, split=split)


def samples(x, y, classes, categories, key):
    if x.shape != (3072, len(categories)) or y.shape != (3072,):
        raise ValueError("only the labeled rows may enter the comparison")
    return [evaluate(x[ids], y[ids], classes, categories) for ids in indices(key)]


def aggregate(values):
    """Only the first two samples can influence selection."""
    if len(values) != 3:
        raise ValueError("expected three disjoint samples")
    primary = values[:2]
    base = sum(r["baseline"] for r in primary)
    reductions = [r["reduction"] for r in primary]
    return dict(
        reduction=1 - sum(r["loss"] for r in primary) / base if base > 0 else None,
        both_useful=all(v is not None and 0.02 <= v <= 0.98 for v in reductions),
        both_hard=all(v is not None and 0.02 <= v < 0.15 for v in reductions),
        simple=all(r["split"] is not None and r["split"] >= 0.80 for r in primary),
    )


def origins(root):
    data = (root / "source-positions.json").read_bytes()
    if sha(data) != ORIGINS:
        raise ValueError("unexpected source replay")
    return json.loads(data)


def categories(pool, row, masks):
    if row["identity"] in masks:
        mask = masks[row["identity"]]
        if len(mask) != row["active"] or set(mask) - {"C", "N"}:
            raise ValueError("unexpected origin mask")
        return [v == "C" for v in mask]
    if row.get("arm") in ("history", "native", "nine-wide"):
        raise ValueError("missing origin mask")
    payload = (pool / "ready" / (row["identity"] + ".npz")).read_bytes()
    if sha(payload) != row["sha256"]:
        raise ValueError("changed synthetic file")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
    return [v["kind"] == "categorical" for v in meta["features"]]


def probe(pool, row, masks):
    x, y, _, count, task = inputs.support(pool, row)
    kinds = categories(pool, row, masks)
    key = row["source_sha256"]
    values = samples(x, y, count, kinds, key)
    return dict(
        identity=row["identity"],
        sha256=row["sha256"],
        source_sha256=key,
        task=task,
        categories=sum(kinds),
        targets=len(np.unique(y)),
        samples=values,
        primary=aggregate(values),
    )


def plan(root, pool, arm):
    location, meta, rows = inputs.plan(root, pool, arm, 1, 0)
    header = dict(
        diagnostic_only=True,
        observations=meta,
        origins=ORIGINS,
        program=sha(Path(__file__).read_bytes()),
        stump=sha(Path(binary_signal.__file__).read_bytes()),
    )
    return location, header, rows


def load(file, header, rows, partial=False):
    raw = file.read_bytes()
    meta, *records = map(json.loads, raw.splitlines())
    if meta != header or not raw.endswith(b"\n") or (not partial and len(records) != len(rows)):
        raise ValueError("incomplete or different sample audit")
    inputs.verify(records, rows)
    for result, row in zip(records, rows[: len(records)], strict=True):
        if result["task"] != row.get("effective", row["task_type"]) or result[
            "primary"
        ] != aggregate(result["samples"]):
            raise ValueError("changed probe result")
    return records, sha(raw)


def run(args):
    masks = origins(args.root)
    location, header, rows = plan(args.root, args.pool, args.arm)
    records = load(args.out, header, rows, partial=True)[0] if args.resume else []
    start = time.monotonic()
    with args.out.open("a" if args.resume else "x") as f:
        if not args.resume:
            print(json.dumps(header, sort_keys=True), file=f, flush=True)
        for i, row in enumerate(rows[len(records) :], len(records) + 1):
            result = probe(location, row, masks)
            print(json.dumps(result, sort_keys=True, allow_nan=False), file=f, flush=True)
            if i % 64 == 0 or i in (1, len(rows)):
                print(
                    f"arm={args.arm} tested={i}/{len(rows)} seconds={time.monotonic() - start:.1f}",
                    flush=True,
                )
    replay, digest = load(args.out, header, rows)
    print(f"verified={len(replay)} sha256={digest}", flush=True)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--arm", choices=(*schedules.ARMS, "fresh"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
