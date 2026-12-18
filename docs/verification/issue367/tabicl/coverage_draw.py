"""Generate and screen a separate synthetic supplement without reading real examples."""

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def difficulty(x, y, seed, check=False):
    """Two separate 614/410 samples of labeled rows. Selection uses the first only."""
    from lightgbm import LGBMRegressor
    from mixture367 import coverage_policy as policy

    from r0.modules.generation import mixture_numeric

    if x.shape[0] != policy.N or y.shape != (policy.N,):
        raise ValueError("use only labeled rows for the difficulty check")
    ids = policy.splits(seed)[int(check)]
    values = x[ids].astype(np.float64)
    if not np.all(np.isfinite(values[:614]).any(0)):
        return None
    z = mixture_numeric(values, 614)
    targets = y[ids].astype(np.float64)
    train, test = targets[:614], targets[614:]
    baseline = np.mean((test - train.mean()) ** 2)
    if baseline <= 0:
        return None
    model = LGBMRegressor(
        n_estimators=24, num_leaves=12, n_jobs=1, verbosity=-1, random_state=0, force_col_wise=True
    )
    predicted = model.fit(z[:614], train).predict(z[614:])
    value = float(1 - np.mean((test - predicted) ** 2) / baseline)
    if not np.isfinite(value):
        raise ValueError("nonfinite difficulty")
    return value


def masked_reason(x, y, req):
    from mixture367 import coverage_policy as policy
    from mixture367 import training_windows
    from mixture367.context_screen import screen

    if len(x) != policy.N or len(y) != policy.N:
        raise ValueError("unexpected labeled sample")
    missing = np.isnan(x)
    if not np.isfinite(x).any(0).all() or np.any(np.nanmin(x, 0) == np.nanmax(x, 0)):
        return "constant_after_mask"
    categories = np.asarray(req.levels) > 0
    if req.rate and (not missing.any() or (categories.any() and not missing[:, categories].any())):
        return "missingness_absent"
    if not policy.diverse(x, y, req.classes):
        return "repeated_after_mask"
    values = np.where(missing, 0, x)
    tags = np.where(missing, 0, np.where(categories, 3, 1)).astype(np.uint8)
    strings = tuple(map(str, range(max(req.levels))))
    labels = y.tolist()
    classes = tuple(range(req.classes))
    why = screen(values, tags, strings, labels, 768, bool(classes), aliases=True)
    return why or training_windows.inspect(values, tags, strings, labels, classes, screen)


def sample(req):
    import typed_graph as raw
    from mixture367 import coverage_policy as policy

    from r0.modules.generation.lib.mixture_table import observe
    from r0.modules.priors.lib.tabicl_filter import filter_statistics

    x, y = raw.generate(req)
    key = digest(x.tobytes() + y.tobytes())
    row = dict(request=asdict(req), source_sha256=key)

    def reject(why):
        return dict(row, reason=why), None

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return reject("nonfinite_graph")
    active, keep = raw.active(req, x)
    row.update(active=len(keep), kept=keep)
    low, high = policy.RANGES[req.band]
    if not low <= active.width <= high:
        return reject("lost_width")
    x = x[:, keep]
    reason = raw.reason(active, x, y)
    if reason:
        return reject(reason)
    n = policy.N
    if req.rare and not policy.rare_enough(y[:n]):
        return reject("minority_outside_range")
    if not policy.diverse(x[:n], y[:n], req.classes):
        return reject("repeated_before_mask")
    x = policy.mask(x, active.levels, req.mode, req.rate, req.seed)
    reason = masked_reason(x[:n], y[:n], active)
    if reason:
        return reject(reason)
    y = y.astype(np.int64 if req.classes else np.float32)
    if req.hard:
        value = difficulty(x[:n], y[:n], req.seed)
        row.update(difficulty=value)
        if value is None or not policy.hard_enough(value):
            return reject("difficulty_outside_range")
    try:
        table = observe(
            x=x,
            y=y,
            probabilities=None,
            context=n,
            categories=active.levels,
            seed=req.seed,
            index=req.slot,
            classification=bool(req.classes),
            class_count=req.classes,
            transform="unchanged",
            temperature=None,
            identity=f"{policy.VERSION}-{req.seed}-{key}",
            fp32=True,
        )
    except ValueError as exc:
        trace = exc.__traceback__
        while trace.tb_next is not None:
            trace = trace.tb_next
        if (
            req.classes
            or exc.args != ("filter error arithmetic overflow",)
            or trace.tb_frame.f_code != filter_statistics.__code__
        ):
            raise
        return reject("filter_overflow")
    row.update(identity=table.identity, pvalue=table.pvalue)
    if not table.accepted:
        return reject(table.reason)
    if not np.array_equal(table.x, x, equal_nan=True) or not np.array_equal(table.y, y):
        raise ValueError("unexpected change to observations")
    if not req.classes:
        row.update(recheck=difficulty(x[:n], y[:n], req.seed, True))
    return dict(row, reason="accepted", task_type=req.task, vocabulary="declared"), table.episode()


def run(args):
    import typed_graph as raw
    import upstream
    from mixture367 import coverage_policy as policy
    from replay_origins import offline

    from r0.modules import delivery

    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.ignore_environment:
        raise ValueError("set PYTHONHASHSEED=0")
    if not (0 <= args.start < args.stop <= 80000 and 1 <= args.attempts <= 256):
        raise ValueError("unexpected range or proposal cap")
    sys.addaudithook(offline)
    upstream.install(args.upstream.resolve())
    start = time.monotonic()
    ready = args.out / "ready"
    args.out.mkdir(exist_ok=False)
    ready.mkdir()
    engine = [Path(p) for p in (__file__, raw.__file__, policy.__file__)]
    header = dict(
        version=policy.VERSION,
        archive=upstream.ARCHIVE,
        start=args.start,
        stop=args.stop,
        attempts=args.attempts,
        programs={p.name: digest(p.read_bytes()) for p in engine},
        torch=torch.__version__,
        numpy=np.__version__,
        hash_seed=0,
    )
    accepted = proposals = 0
    with (args.out / "selection.jsonl").open("x") as f:
        print(json.dumps(header, sort_keys=True), file=f, flush=True)
        for i in range(args.start, args.stop):
            for attempt in range(args.attempts):
                req = policy.request(i, attempt)
                row, episode = sample(req)
                proposals += 1
                if episode is not None:
                    path = ready / (row["identity"] + ".npz")
                    delivery.write_episode(
                        path, episode, available_bytes=32 << 20, version="compact-episode-fp32-v1"
                    )
                    row.update(sha256=digest(path.read_bytes()))
                    accepted += 1
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=f, flush=True)
                if episode is not None:
                    break
            print(
                f"position={i} admitted={accepted} proposed={proposals} reason={row['reason']} "
                f"seconds={time.monotonic() - start:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    project = HERE.parents[3]
    sys.path[:0] = [
        str(HERE),
        str(project / "scripts/mixture366"),
        str(project / "scripts"),
        str(project / "scripts/mixture367"),
        str(project / "src"),
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--attempts", type=int, required=True)
    run(parser.parse_args())
