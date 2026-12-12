"""Retain every raw r0 attempt, including resource limits and rejected draws."""

import argparse
import hashlib
import json
import multiprocessing as mp
import resource
import signal
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules.generation import TrainingMixture


def timeout(*_):
    raise TimeoutError("per-table CPU wall deadline")


def produce(job):
    profile, i, root, seconds, seed, *shape = job
    proposal = TrainingMixture(profile, seed, *shape).proposal(i)
    if profile == "diverse" and proposal.family == "graph/source-i2-tabiclv2":
        return "external"
    info = asdict(proposal)
    path = root / f"{i:05d}"
    start = time.monotonic()
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(seconds)
    try:
        task = proposal.raw()
        order = torch.cat((task.context_indices, task.query_indices)).numpy()
        x = task.inputs.numpy()[order]
        y = task.targets.numpy()[order]
        if (
            x.shape != (proposal.rows, proposal.width)
            or len(task.context_indices) != proposal.context
        ):
            raise ValueError("unexpected raw dimensions")
        prob = task.probabilities
        classes = np.array([f.kind for f in task.feature_schema] or ["continuous"] * x.shape[1])
        info.update(
            seconds=time.monotonic() - start,
            source=task.source_task_id,
            mechanism=hashlib.sha256(task.mechanism_json.encode()).hexdigest(),
            recipe=hashlib.sha256(task.recipe_json.encode()).hexdigest(),
        )
        with path.with_suffix(".npz").open("xb") as f:
            np.savez(
                f,
                x=x,
                y=y,
                types=classes,
                probs=np.empty((len(x), 0)) if prob is None else prob.numpy()[order],
            )
    except Exception as error:
        info.update(
            seconds=time.monotonic() - start, error=f"{type(error).__name__}: {error}"[:350]
        )
    finally:
        signal.alarm(0)
    info["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with path.with_suffix(".json").open("x") as f:
        json.dump(info, f)
    return "error" if "error" in info else "generated"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["compact", "control", "diverse", "reference"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=366)
    parser.add_argument("--deadline", type=int, default=60)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    jobs = (
        (args.profile, i, args.out, args.deadline, args.seed)
        for i in range(args.start, args.start + args.count * args.stride, args.stride)
    )
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=100) as pool:
        for i, status in enumerate(pool.imap_unordered(produce, jobs), 1):
            if i % 50 == 0:
                print(i, status, flush=True)
