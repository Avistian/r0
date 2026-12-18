"""Additional independent rare-class positions using the same synthetic graph sampler."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PLAN = "rare-binary-367-v1"


def positions(start, stop):
    """Use every designated rare binary request in complete four-block periods."""
    from mixture367 import coverage_policy as policy

    if (
        type(start) is not int
        or type(stop) is not int
        or not 9600 <= start < stop <= 14208
        or start % 384
        or stop % 384
    ):
        raise ValueError("invalid rare-class range")
    selected = [i for i in range(start, stop, 3) if policy.request(i, 0).rare]
    if len(selected) != (stop - start) // 6:
        raise ValueError("different request schedule")
    return selected


def run(args):
    import coverage_draw as draw
    import typed_graph
    import upstream
    from mixture367 import coverage_policy as policy
    from replay_origins import offline

    from r0.modules import delivery

    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.ignore_environment:
        raise ValueError("set PYTHONHASHSEED=0")
    sys.addaudithook(offline)
    jobs = positions(args.start, args.stop)
    upstream.install(args.upstream.resolve())
    start = time.monotonic()
    ready = args.out / "ready"
    args.out.mkdir(exist_ok=False)
    ready.mkdir()
    programs = [Path(p) for p in (draw.__file__, typed_graph.__file__, policy.__file__, __file__)]
    header = dict(
        version=policy.VERSION,
        plan=PLAN,
        archive=upstream.ARCHIVE,
        start=args.start,
        stop=args.stop,
        attempts=128,
        programs={p.name: draw.digest(p.read_bytes()) for p in programs},
        torch=torch.__version__,
        numpy=np.__version__,
        hash_seed=0,
    )
    accepted = proposals = 0
    with (args.out / "selection.jsonl").open("x") as f:
        print(json.dumps(header, sort_keys=True), file=f, flush=True)
        for n, i in enumerate(jobs, 1):
            for attempt in range(header["attempts"]):
                req = policy.request(i, attempt)
                if not req.rare or req.task != "binary":
                    raise ValueError("unexpected proposal")
                row, episode = draw.sample(req)
                proposals += 1
                if episode is not None:
                    path = ready / (row["identity"] + ".npz")
                    delivery.write_episode(
                        path, episode, available_bytes=32 << 20, version="compact-episode-fp32-v1"
                    )
                    row.update(sha256=draw.digest(path.read_bytes()))
                    accepted += 1
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=f, flush=True)
                if episode is not None:
                    break
            print(
                f"positions={n}/{len(jobs)} admitted={accepted} proposed={proposals} "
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
    run(parser.parse_args())
