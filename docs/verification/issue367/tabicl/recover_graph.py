"""Repeat a failed draw without admitting proposals whose FP32 quality gate overflowed."""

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


def guarded_sample(req):
    """Preserve all original outcomes. Only an overflow in the filter becomes a rejection."""
    import typed_graph as trial

    from r0.modules.priors.lib.tabicl_filter import filter_statistics

    try:
        return trial.sample(req)
    except ValueError as exc:
        trace = exc.__traceback__
        while trace.tb_next is not None:
            trace = trace.tb_next
        if (
            req.task != "regression"
            or exc.args != ("filter error arithmetic overflow",)
            or trace.tb_frame.f_code != filter_statistics.__code__
        ):
            raise
    # The original generator seeds each proposal independently. Reconstruct the
    # raw digest and report the context-only numerical failure without a payload.
    x, y = trial.generate(req)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite replay after a finite filter input")
    support = y[: trial.N].astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        errors = (support - support.mean()) ** 2
    return dict(
        request=asdict(req),
        source_sha256=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
        reason="filter_overflow",
        max_context_abs=float(np.max(np.abs(support))),
        nonfinite_baseline_squares=int((~np.isfinite(errors)).sum()),
    ), None


def draw(args):
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.ignore_environment:
        raise ValueError("set PYTHONHASHSEED=0 without isolated mode")
    if not (0 <= args.start < args.stop <= 1_000_000 and 1 <= args.attempts <= 256):
        raise ValueError("invalid trial size")
    import typed_graph as trial
    import upstream
    from replay_origins import offline, sha

    sys.addaudithook(offline)
    upstream.install(args.upstream.resolve())
    from r0.modules import delivery

    ready = args.out / "ready"
    args.out.mkdir(exist_ok=False)
    ready.mkdir()
    header = dict(
        version=trial.VERSION,
        archive=upstream.ARCHIVE,
        start=args.start,
        stop=args.stop,
        attempts=args.attempts,
        program=sha(Path(trial.__file__).read_bytes()),
        overflow_driver=sha(Path(__file__).read_bytes()),
        hash_seed=0,
        numpy=np.__version__,
        torch=torch.__version__,
    )
    start = time.monotonic()
    hits = count = 0
    with (args.out / "selection.jsonl").open("x") as stream:
        print(json.dumps(header, sort_keys=True), file=stream, flush=True)
        for slot in range(args.start, args.stop):
            for attempt in range(args.attempts):
                req = trial.proposal(slot, attempt)
                row, episode = guarded_sample(req)
                count += 1
                if episode is not None:
                    path = ready / (row["identity"] + ".npz")
                    delivery.write_episode(
                        path, episode, available_bytes=16 << 20, version="compact-episode-fp32-v1"
                    )
                    row.update(
                        sha256=sha(path.read_bytes()),
                        vocabulary="declared",
                        task_type=episode.task_type,
                    )
                    hits += 1
                elif row["reason"] == "filter_overflow":
                    print(f"rejected=filter_overflow slot={slot} attempt={attempt}", flush=True)
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream, flush=True)
                if episode is not None:
                    break
            if (slot + 1) % 12 == 0 or slot + 1 == args.stop:
                print(
                    f"slots={slot + 1}/{args.stop} accepted={hits} proposals={count} "
                    f"seconds={time.monotonic() - start:.1f}",
                    flush=True,
                )


if __name__ == "__main__":
    # Use the same offline import roots and prior installation as the pinned original.
    here = Path(__file__).resolve().parent
    project = here.parents[3]
    sys.path[:0] = [
        str(here),
        str(project / "scripts/mixture366"),
        str(project / "scripts"),
        str(project / "scripts/mixture367"),
        str(project / "src"),
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--attempts", type=int, required=True)
    draw(parser.parse_args())
