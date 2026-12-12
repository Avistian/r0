"""Re-score the complete 48-family control with source-preserving argmax labels."""

import argparse
import json
import multiprocessing as mp
import resource
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from measure import descriptors, scores

from r0.modules.generation import TrainingMixture


def evaluate(job):
    root, seed, i, *option = job
    hard = not option or option[0] == "argmax"
    plan = TrainingMixture("control", seed, *option[1:])
    proposal = plan.proposal(i)
    path = root / "control" / f"{i:05d}"
    info = json.loads(path.with_suffix(".json").read_bytes())
    if (
        info["seed"] != seed
        or info["index"] != i
        or info["family"] != proposal.family
        or info["rows"] != proposal.rows
        or info["context"] != proposal.context
        or info["width"] != proposal.width
        or info["classes"] != proposal.classes
    ):
        raise ValueError(f"source mismatch {i}")
    info.update(
        address=i,
        task="classification" if i % 3 else "regression",
        delivered=False,
        accepted=False,
        changed=0,
    )
    if "error" in info:
        return info
    start = time.monotonic()
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        x, y, prob = data["x"], data["y"], data["probs"]
        cats = tuple(
            int(np.nanmax(c)) + 1 if k in ("categorical", "ordinal", "binary") else 0
            for k, c in zip(data["types"], x.T, strict=True)
        )
    if hard and i % 3 and prob.size:
        if prob.shape[0] != len(y) or np.any(prob < 0) or not np.allclose(prob.sum(1), 1):
            raise ValueError("invalid probability array")
        target = prob.argmax(1)
        info["changed"] = int(np.sum(y != target))
        y = target
    try:
        table = plan.observe(i, x, y, prob, cats)
    except ValueError as exc:
        if "overflow" not in str(exc):
            raise
        info.update(error=f"observation: {exc}", postprocess_s=time.monotonic() - start)
        return info
    if table.accepted:
        table.episode()
    info.update(
        postprocess_s=time.monotonic() - start,
        features=descriptors(table.x, table.context),
        identity=table.identity,
        reason=table.reason,
        accepted=table.accepted,
        delivered=table.accepted,
        raw_ceiling=table.original_ceiling,
        ceiling=1.0 if hard and table.original_ceiling is not None else table.original_ceiling,
        scores=scores(table.x, table.y, table.context, table.classification),
        pvalue=table.pvalue,
        audit_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return info


def validate(rows, seed):
    blocks = 2 if seed != 36640 else 1
    counts = Counter((r["family"], r["address"] % 12) for r in rows)
    expected = {(f, slot): blocks for f in TrainingMixture("control").weights for slot in range(12)}
    if counts != expected or any(
        r["seed"] != seed or r["address"] != i for i, r in enumerate(rows)
    ):
        raise ValueError("incomplete or duplicated family census")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=(366, 36640, 36650), required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--mode", choices=("argmax", "source"), default="argmax")
    args = parser.parse_args()
    jobs = (
        (args.root, args.seed, i, args.mode) for i in range(1152 if args.seed != 36640 else 576)
    )
    with args.out.open("x") as f, mp.get_context("fork").Pool(args.workers) as pool:
        for record in pool.imap(evaluate, jobs):
            print(json.dumps(record, allow_nan=False), file=f, flush=True)
    validate(list(map(json.loads, args.out.read_text().splitlines())), args.seed)
