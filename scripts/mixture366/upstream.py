"""Generate an external CPU reference bank from an already present TabICL source archive."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import resource
import sys
import tarfile
import time
import types
from pathlib import Path

import numpy as np
import torch

PIN = "0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3"
ARCHIVE = "468df4deffffb6f386d16915a989dee93acd9f3373262a5ddf6927ca59952831"


def install(root):
    archive = root.parent / "upstream.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("unrecognized upstream snapshot")
    folder = root / "src/tabicl/prior"
    with tarfile.open(archive) as tar:
        expected = {
            m.name.split("/src/tabicl/prior/")[1]: tar.extractfile(m).read()
            for m in tar
            if m.name.endswith(".py") and "/src/tabicl/prior/" in m.name
        }
    if not expected or expected != {
        str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*.py")
    }:
        raise ValueError("local prior differs from archive")
    # Avoid loading unrelated inference and model hub clients.
    package = types.ModuleType("tabicl")
    package.__path__ = [str(folder.parent)]
    sys.modules["tabicl"] = package
    __import__("tabicl.prior")
    torch.set_num_threads(1)


def produce(job, *, widths=(8, 16, 32, 64)):
    from tabicl.prior import PriorDataset
    from tabicl.prior.graph_lib._config import PriorConfig

    out, i, *shape = job
    rows, context = shape or (1024, 614)
    path = out / f"{i:05d}"
    seed = 3660000 + i
    np.random.seed(seed)  # noqa: NPY002 - external sampler uses legacy global state
    random.seed(seed)
    torch.manual_seed(seed)
    width = widths[i % 4]
    regression = i % 3 == 0
    start = time.monotonic()
    info = dict(index=i, seed=seed, source=PIN, width=width, regression=regression)
    if shape:
        info.update(rows=rows, context=context)
    try:
        # Keep the first returned table before ET selection. Internal graph retries are opaque.
        p = PriorDataset(
            config=PriorConfig(
                filter_unpredictable_graphs=True, filter_unpredictable_datasets=False
            ),
            regression=regression,
            prior_type="graph_scm",
            batch_size=1,
            batch_size_per_gp=1,
            min_features=width,
            max_features=width,
            max_classes=10,
            max_seq_len=rows,
            min_train_size=context,
            max_train_size=context + 1,
            n_jobs=1,
            num_threads_per_generate=1,
            device="cpu",
        )
        x, y, a, lengths, t = p.get_batch()
        x = x[0, :, : int(a[0])].numpy()
        y = y[0].numpy()
        if (
            int(lengths[0]) != rows
            or int(t[0]) != context
            or not (np.isfinite(x).all() and np.isfinite(y).all())
        ):
            raise ValueError("invalid native shape or values")
        info.update(
            seconds=time.monotonic() - start,
            active=x.shape[1],
            sha256=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
        )
        with path.with_suffix(".npz").open("xb") as f:
            np.savez(f, x=x, y=y)
    except (RuntimeError, ValueError, ArithmeticError) as error:
        info.update(error=str(error), seconds=time.monotonic() - start)
    info["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with path.with_suffix(".json").open("x") as f:
        json.dump(info, f)
    return i


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--count", type=int, default=3600)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--short-context", type=int, choices=(192, 256, 384))
    args = parser.parse_args()
    shape = (args.short_context + 64, args.short_context) if args.short_context else ()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0 before starting Python for upstream replay")
    args.out.mkdir(parents=True)
    install(args.source.resolve())
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, _ in enumerate(
            pool.imap_unordered(
                produce, ((args.out, i, *shape) for i in range(args.start, args.start + args.count))
            ),
            1,
        ):
            if i % 100 == 0:
                print(i, flush=True)
