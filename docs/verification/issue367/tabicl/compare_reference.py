"""Paired development analysis for released and fresh weights, never a selection gate."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from context_study import TASKS, read
from encoding_study import breakdown, save, skill
from mixture367 import reference_resume
from mixture367 import tabicl_queries as queries
from official_reference import CHECKPOINTS, CLASS_OPTIONS, OPTIONS, REVISION
from panel_study import development

IDENTITY = ("did", "task", "source_sha256", "split_sha256", "classes", "query_ids")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official(root, reference):
    path = root / "reference.json"
    data = read(path)
    meta = data["model"]
    if (
        data["split"] != "development"
        or not data["diagnostic_only"]
        or meta["panel_sha256"] != reference["panel_sha256"]
        or meta["versions"]["tabicl"] != "2.2.1"
        or meta["checkpoints"] != CHECKPOINTS
        or meta["release"] != REVISION
        or meta["options"] != OPTIONS
        or meta["classification"] != CLASS_OPTIONS
    ):
        raise ValueError("unexpected released predictor or evaluation protocol")
    records = []
    for row, expected in zip(data["rows"], data["hashes"], strict=True):
        local = root / "private" / f"{row['did']}.json"
        [item] = queries.read(local, meta, expected)
        if (
            row["queries"] != len(item["query_ids"])
            or any(item[k] != row[k] for k in IDENTITY[:4])
            or row["error"] != row["brier" if item["classes"] else "rmse"]
        ):
            raise ValueError("inconsistent official evidence")
        records.append(item)
    return data["rows"], records, dict(sha256=digest(path), **meta)


def estimate(rows, delta, *, by_task=False, comparisons=1):
    """Stratify by task. In a multi-seed comparison, resample each whole dataset once."""
    if delta.ndim != 2 or delta.shape[1] != len(rows) or not np.isfinite(delta).all():
        raise ValueError("missing matched dataset")
    if type(comparisons) is not int or comparisons < 1:
        raise ValueError("expected a positive comparison count")
    rng = np.random.default_rng(36709)
    draws = np.zeros(10000)
    grouped = {}
    intervals = {}
    for task in TASKS:
        indices = [i for i, r in enumerate(rows) if r["task"] == task]
        if not indices:
            raise ValueError("missing development task")
        task_values = delta[:, indices]
        ids = rng.integers(len(indices), size=(len(draws), len(indices)))
        task_draws = task_values.mean(0)[ids].mean(1)
        draws += task_draws / len(TASKS)
        grouped[task] = task_values.mean(1).tolist()
        if by_task:
            intervals[task] = np.quantile(task_draws, (0.025, 0.975)).tolist()
    per_seed = np.mean(list(grouped.values()), axis=0)
    result = dict(
        gain=float(per_seed.mean()),
        per_seed=per_seed.tolist(),
        task=grouped,
        interval=np.quantile(draws, (0.025, 0.975)).tolist(),
        wins_each_seed=(delta > 0).sum(axis=1).tolist(),
        wins_every_seed=int((delta.min(0) > 0).sum()),
    )
    if by_task:
        result["task_intervals"] = intervals
    if comparisons > 1:
        tail = 0.025 / comparisons
        result["bonferroni"] = dict(
            comparisons=comparisons, interval=np.quantile(draws, (tail, 1 - tail)).tolist()
        )
    return result


def matched(root, name, reference, records):
    path = root / f"{name}-dev.json"
    private = root / f"{name}-private.json"
    if name.startswith("initial/"):
        path = root / name / "dev.json"
        private = path.with_name("private.json")
    data = read(path)
    if (
        data["split"] != "development"
        or not data["diagnostic_only"]
        or data["panel_sha256"] != reference["panel_sha256"]
    ):
        raise ValueError("unexpected scratch development report")
    meta = {k: data[k] for k in ("spec", "fingerprint", "schedule_sha256")}
    if name.startswith("initial/"):
        if data.get("step") != 0:
            raise ValueError("expected step zero")
        meta["step"] = 0
    else:
        meta["extensions"] = data["extensions"]
        if "step" in data:
            step = data["step"]
            spec = meta["spec"]
            if type(step) is not int or not 0 < step < spec["steps"]:
                raise ValueError("invalid intermediate step")
            boundary = (
                "segment_steps" in spec
                and reference_resume.segment(spec, step - 1)["end_step"] == step
            )
            if step != spec.get("snapshot_step") and not boundary:
                raise ValueError("unrecognized intermediate checkpoint")
            meta["step"] = step
    raw = queries.read(private, meta, data["private_sha256"])
    for row, saved, base in zip(data["rows"], raw, records, strict=True):
        if (
            any(base[k] != saved[k] for k in IDENTITY)
            or any(saved[k] != row[k] for k in IDENTITY[:4])
            or len(saved["query_ids"]) != row["queries"]
            or row["error"] != row["brier" if base["classes"] else "rmse"]
        ):
            raise ValueError("mismatched queries or class order")
    return data["rows"], dict(
        report_sha256=digest(path), weights=meta["fingerprint"], schedule=meta["schedule_sha256"]
    )


def compare(root, reference, names):
    if reference["frozen_primary"] is not None:
        raise ValueError("this analysis uses diagnostic controls only")
    ref, raw, meta = official(root / "official" / "single", reference)
    controls = reference["rows"]
    tree = [dict(r, error=r["boosted_tree"]) for r in controls]
    official_score = breakdown(ref, controls)
    if official_score["queries"] != sum(len(r["query_ids"]) for r in raw):
        raise ValueError("incomplete official evidence")
    cases = {"released": ref, "tree": tree}
    score = {"released": official_score, "tree": development(tree, controls)}
    for name in names:
        rows, evidence = matched(root, name, reference, raw)
        score[name] = dict(evidence, **breakdown(rows, controls))
        cases[name] = rows
    values = {k: skill(group, "dev", controls) for k, group in cases.items()}
    contrast = {}
    for candidate in ["released", *names]:
        for base in ["tree", "released", *names]:
            if (
                base == candidate
                or base in names
                and (candidate == "released" or names.index(base) >= names.index(candidate))
            ):
                continue
            gain = values[candidate] - values[base]
            contrast[f"{candidate}_minus_{base}"] = estimate(ref, gain[None, :])
    return dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        released_model=meta,
        scores=score,
        comparisons=contrast,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--names", nargs="*", default=[])
    args = parser.parse_args()
    save(args.out, compare(args.root, read(args.reference), args.names))
