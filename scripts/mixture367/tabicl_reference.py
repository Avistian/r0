"""Plan matched standalone #367 transformer runs and verify the actual input views offline."""

import argparse
import json
import shlex
from collections import Counter
from pathlib import Path

import numpy as np

from r0.modules import model

from . import mixture_schedule as schedules
from . import nominal, tabicl_train

ARMS = ("native", "history", "nine-wide", "equal-weight")
SEEDS = (36701, 36702)


def recipe(arm, seed, observation=None, *, schedule_version=3, encoding=None):
    spec = dict(
        mixture=arm,
        schedule_version=schedule_version,
        profile="small",
        task="shared",
        init="labels",
        seed=seed,
        steps=896,
        batch=4,
        context=96,
        context_stage=[768, 512],
        queries=32,
        lr=0.0005,
        interval=128,
        validation=64,
    )
    if observation:
        spec["observation"] = observation
    if encoding:
        spec["encoding"] = encoding
    return spec


def command(spec):
    args = []
    for k, v in spec.items():
        if v is False:
            continue
        args.append("--" + k.replace("_", "-"))
        if v is not True:
            args.extend(map(str, v) if isinstance(v, list) else [str(v)])
    start = ' --initial "$PARENT"' if "context_policy" in spec and not spec.get("resume") else ""
    return (
        'python -m mixture367.tabicl_train --pool "$S1" --out "$RUN"'
        + start
        + " "
        + shlex.join(args)
    )


def coverage(counts, view):
    n = view.context_count
    cats = [i for i, f in enumerate(view.features) if f.kind == "categorical"]
    counts["tables"] += 1
    counts[view.task_type] += 1
    counts["features"] += len(view.features)
    counts["categorical_features"] += len(cats)
    counts["categorical_tables"] += int(bool(cats))
    counts["mixed_tables"] += int(0 < len(cats) < len(view.features))
    counts["with_missing"] += int((view.tags == 0).any())
    counts["context_rows"] += n
    counts["queries"] += len(view.query_ids)
    counts["wide_above_64"] += int(len(view.features) > 64)
    counts["wide_above_256"] += int(len(view.features) > 256)
    unseen = False
    high = False
    for j in cats:
        column = view.values[:, j]
        valid = view.tags[:, j] == 3
        known = set(column[:n][valid[:n]])
        high |= len(known) > 256
        unseen |= bool(set(column[n:][valid[n:]]) - known)
    counts["with_unseen_level"] += int(unseen)
    counts["above_256_levels"] += int(high)


def audit(pool, plan, spec):
    """Use the same views that reach forward(). This check never alters a draw."""
    policy = spec.get("observation", "nominal-v1")
    counts = {name: Counter() for name in ("original", policy)}
    for i, record in enumerate(plan["training"]):
        n = schedules.training_context(spec, i // spec["batch"] + 1)
        x, y = tabicl_train.sample(pool, record, n, spec["queries"])
        z = nominal.apply(x, i, policy)
        if (
            len(x.features) != record["active"]
            or len(y) != spec["queries"]
            or x.context_count != n
            or x.row_ids != z.row_ids
            or x.classes != z.classes
            or x.context_targets != z.context_targets
            or not np.array_equal(x.tags == 0, z.tags == 0)
            or (x.classes and not set(y) <= set(x.classes))
        ):
            raise ValueError(f"mismatched training example at position {i}")
        coverage(counts["original"], x)
        coverage(counts[policy], z)
        if (i + 1) % 512 == 0:
            print(
                f"stage=inspection seed={spec['seed']} mixture={spec['mixture']} tables={i + 1}",
                flush=True,
            )
    return counts


def summarize(plan, spec):
    rows = plan["training"]
    counts = Counter(r["arm"] for r in rows)
    shares = schedules.weights(spec["mixture"])
    total = sum(shares.values())
    if (
        len(rows) != spec["batch"] * spec["steps"]
        or set(counts) != set(shares)
        or any(counts[arm] * total != share * len(rows) for arm, share in shares.items())
    ):
        raise ValueError("unmatched exposure")
    if spec.get("support_screen") == "windows-v1":
        from . import training_windows

        physical = training_windows.sources(rows, spec)
    else:
        physical = rows
    all_rows = physical + plan["validation"] + plan["test"] + plan.get("balanced_validation", [])
    if len({r["source_sha256"] for r in all_rows}) != len(all_rows):
        raise ValueError("duplicate training or evaluation source")
    return dict(
        schedule_sha256=schedules.digest(plan),
        train_order=tabicl_train.training_order(rows),
        **({"distinct_training_tables": len(physical)} if physical is not rows else {}),
        tables=counts,
        queries=len(rows) * spec["queries"],
        context_rows=spec["batch"]
        * sum(schedules.training_context(spec, i + 1) for i in range(spec["steps"])),
        classification=sum(r["task_type"] != "regression" for r in rows),
        wide_above_256=sum(r["active"] > 256 for r in rows),
        rejected=Counter(r["reason"] for r in plan["rejected"]),
        command=command(spec),
    )


def check(
    pool, *, runs=None, inspect_views=False, observation=None, schedule_version=3, encoding=None
):
    """With --runs, verify the two paired mixed schedules. Otherwise plan each arm afresh."""
    if runs and (observation is not None or schedule_version != 3 or encoding is not None):
        raise ValueError("--runs requires the archived schedule v3 and default encoding")
    result = dict(publications=None, held=None, seeds={}, diagnostic_only=True)
    arms = [",".join(ARMS)] if runs else ARMS
    for seed, letter in zip(SEEDS, "ab", strict=True):
        base = recipe(
            arms[0], seed, observation, schedule_version=schedule_version, encoding=encoding
        )
        init = tabicl_train.build(base, "cpu")
        entry = dict(initial_weights=model.weight_fingerprint(init), plans={})
        for arm in arms:
            spec = dict(base, mixture=arm)
            plan = schedules.manifest(pool, spec)
            held = {part: schedules.digest(plan[part]) for part in ("validation", "test")}
            if result["held"] is None:
                result.update(held=held, publications=plan["publications"])
            if held != result["held"] or plan["publications"] != result["publications"]:
                raise ValueError("different evaluation split or publication")
            summary = summarize(plan, spec)
            if runs:
                for name, expected in (
                    ("screen", plan),
                    ("nominal", dict(plan, observation="nominal-v1")),
                ):
                    saved = json.loads((runs / f"{name}-{letter}" / "schedule.json").read_bytes())
                    if saved != expected:
                        raise ValueError("unpaired observations")
                summary["nominal_schedule_sha256"] = schedules.digest(saved)
            if inspect_views or runs:
                summary["coverage"] = audit(pool, plan, spec)
            entry["plans"][arm] = summary
            print(
                f"stage=plan seed={seed} mixture={arm} sha256={summary['schedule_sha256']}",
                flush=True,
            )
        result["seeds"][str(seed)] = entry
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--schedule-version", choices=(3, 4), type=int, default=3)
    parser.add_argument("--encoding", choices=tabicl_train.ENCODINGS)
    parser.add_argument(
        "--inspect-views", action="store_true", help="also replay both observation policies"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--runs",
        type=Path,
        help="verify the paired mixed experiment instead of planning single arms",
    )
    mode.add_argument("--observation", choices=nominal.POLICIES)
    args = parser.parse_args()
    report = check(
        args.pool,
        runs=args.runs,
        inspect_views=args.inspect_views,
        observation=args.observation,
        schedule_version=args.schedule_version,
        encoding=args.encoding,
    )
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
