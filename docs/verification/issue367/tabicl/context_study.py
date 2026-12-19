"""Audit the fixed synthetic and local development replays for the context-length study."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from mixture367 import mixture_schedule as schedules
from mixture367.tabicl_transfer import load_run

TASKS = ("binary", "multiclass", "regression")
ARMS = ("native", "history", "nine-wide", "equal-weight")
STEPS = {"prefix": 768, "short": 896, "long": 896, "base": 1536}
SEEDS = {"a": 36701, "b": 36702}


def read(path):
    return json.loads(path.read_bytes())


def recipe(key, seed):
    spec = dict(
        mixture=",".join(ARMS),
        schedule_version=2,
        profile="small",
        task="shared",
        init="labels",
        seed=seed,
        steps=STEPS[key],
        batch=4,
        context=96,
        queries=32,
        lr=0.0005,
        interval=128,
        validation=64,
    )
    if key == "long":
        spec["context_stage"] = [768, 512]
    return spec


def verify_seed(root, pool, letter):
    seed = SEEDS[letter]
    spec = recipe("base", seed)
    full = schedules.manifest(pool, spec)
    panel = schedules.extra_validation(pool, spec, full, 1088)
    all_rows = full["training"] + full["test"] + full["validation"] + panel
    assert len({r["source_sha256"] for r in all_rows}) == len(all_rows)
    panel = panel[704:]
    assert Counter(row["arm"] for row in panel) == dict.fromkeys(ARMS, 96)
    assert {row["block"] for row in panel} == {94}
    parent = root / f"prefix-{letter}"
    parent_sha = hashlib.sha256((parent / "checkpoint.pt").read_bytes()).hexdigest()
    prefix_log = (parent / "metrics.jsonl").read_bytes()
    reports = {}
    for key in STEPS:
        name = f"{key}-{letter}"
        run = root / name
        _, plan, metadata = load_run(run)
        assert metadata["spec"] == recipe(key, seed)
        expected = dict(full, training=full["training"][: STEPS[key] * 4])
        if key == "long":
            expected["context_stage"] = [768, 512]
        assert plan == expected
        log = (run / "metrics.jsonl").read_bytes()
        assert log.startswith(prefix_log)
        events = list(map(json.loads, log.splitlines()))
        assert [e["step"] for e in events] == list(range(0, STEPS[key] + 1, 128))
        assert events[-1]["query_targets"] == STEPS[key] * 4 * 32
        if key == "long":
            assert events[-1]["context_rows"] == 4 * (768 * 96 + 128 * 512)
        if key != "prefix":
            (origin,) = metadata["extensions"]
            assert origin["checkpoint_sha256"] == parent_sha
            assert origin["fingerprint"] == reports["prefix"]["synthetic"]["fingerprint"]
            assert origin["step"] == 768
        else:
            assert metadata["extensions"] == []
        reports[key] = {}
        for part in ("synthetic", "dev"):
            score = read(root / f"{name}-{part}.json")
            for field, value in metadata.items():
                assert value == score[field]
            if part == "synthetic":
                assert score["split"] == "validation"
                assert score["panel_sha256"] == schedules.digest(panel)
                assert [score[k] for k in ("short", "long", "start")] == [96, 512, 768]
                assert [(r["identity"], r["arm"]) for r in panel] == [
                    (r["identity"], r["arm"]) for r in score["rows"]
                ]
            else:
                assert score["split"] == "development"
                assert len(score["rows"]) == 48
                assert len({r["did"] for r in score["rows"]}) == 48
            reports[key][part] = score
    assert (
        (root / f"base-{letter}" / "metrics.jsonl")
        .read_bytes()
        .startswith((root / f"short-{letter}" / "metrics.jsonl").read_bytes())
    )
    return reports, {r["source_sha256"] for r in full["training"]}


def table_values(rows, field, task):
    values = np.asarray([r[field] for r in rows if r["task"] == task], dtype=np.float64)
    if not values.size or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("invalid or empty score slice")
    return values


def contrast(before, after, relative, draws):
    """First pair each table and seed. Resample tables, retaining both seeds."""
    if before.shape != after.shape or before.shape != (2, draws.shape[1]):
        raise ValueError("expected two complete paired seeds")
    differences = before - after
    if relative:
        if np.any(before <= 0):
            raise ValueError("zero development regression denominator")
        differences /= before
    estimate = np.median if relative else np.mean
    per_table = differences.mean(0)
    interval = np.quantile(estimate(per_table[draws], axis=1), [0.025, 0.975])
    return dict(
        gain=float(estimate(per_table)),
        interval=interval.tolist(),
        per_seed=estimate(differences, axis=1).tolist(),
        wins=int((per_table > 0).sum()),
    )


def summarize(reports, part):
    anchor = reports["a"]["prefix"][part]
    fields = (
        ("did", "source_sha256", "split_sha256", "task")
        if part == "dev"
        else ("identity", "arm", "task", "constant")
    )
    rows = {}
    for letter, seed in reports.items():
        for key, run in seed.items():
            score = run[part]
            assert score["panel_sha256"] == anchor["panel_sha256"]
            for a, b in zip(anchor["rows"], score["rows"], strict=True):
                if any(a[f] != b[f] for f in fields):
                    raise ValueError("unpaired evaluation inputs")
            rows[f"{key}-{letter}"] = score["rows"]
    metrics = ("error",) if part == "dev" else ("short", "long", "shuffled", "constant")
    means = {
        name: {
            field: [float(table_values(values, field, t).mean()) for t in TASKS]
            for field in metrics
        }
        for name, values in rows.items()
    }
    paired = {}
    rng = np.random.default_rng(36701)
    for task in TASKS:
        count = sum(r["task"] == task for r in anchor["rows"])
        draws = rng.integers(count, size=(10000, count))
        relative = part == "dev" and task == "regression"
        for field in metrics[: 1 if part == "dev" else 2]:
            group = paired.setdefault(field, {})

            def values(key, field=field, task=task):
                return np.stack([table_values(rows[f"{key}-{s}"], field, task) for s in SEEDS])

            for start, end in (("short", "long"), ("prefix", "base")):
                group.setdefault(f"{start}_to_{end}", {})[task] = contrast(
                    values(start), values(end), relative, draws
                )
    return dict(
        panel_sha256=anchor["panel_sha256"],
        counts=Counter(r["task"] for r in anchor["rows"]),
        means=means,
        paired=paired,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    torch.set_num_threads(1)
    reports, sources = {}, {}
    for letter in SEEDS:
        reports[letter], sources[letter] = verify_seed(args.runs, args.pool, letter)
    result = dict(
        order=TASKS,
        seeds=SEEDS,
        steps=STEPS,
        shared_training_sources=len(sources["a"] & sources["b"]),
        weights={
            f"{k}-{s}": d["synthetic"]["fingerprint"]
            for s, runs in reports.items()
            for k, d in runs.items()
        },
        schedules={
            f"{k}-{s}": d["synthetic"]["schedule_sha256"]
            for s, runs in reports.items()
            for k, d in runs.items()
        },
        synthetic=summarize(reports, "synthetic"),
        development=summarize(reports, "dev"),
    )
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
