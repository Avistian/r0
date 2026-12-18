"""An offline, separately seeded trial of requested graph tasks and typed observations."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
N = 3072
ROWS = 4096
WIDTHS = (8, 16, 32, 64)
TASKS = ("binary", "multiclass", "regression")
VERSION = "typed-graph-trial-3"


@dataclass(frozen=True)
class Request:
    slot: int
    attempt: int
    seed: int
    task: str
    classes: int
    width: int
    quarters: int
    levels: tuple[int, ...]


def proposal(slot, attempt):
    """One block of 48 crosses target family, width and categorical fraction."""
    if (
        type(slot) is not int
        or type(attempt) is not int
        or not (0 <= slot < 1_000_000 and 0 <= attempt < 256)
    ):
        raise ValueError("invalid graph proposal address")
    seed = 604_000_000 + slot * 256 + attempt
    draw, cell = divmod(slot, 48)
    width = WIDTHS[cell // 12]
    task = TASKS[cell % 3]
    q = (cell // 3) % 4
    rng = np.random.default_rng([36741, slot])
    count = width * q // 4
    sizes = [int(k) for k in rng.integers(2, 10, count)]
    if q >= 2:
        sizes[0] = int(rng.integers(10, 33))
    if q == 3:
        sizes[1] = int(rng.choice((64, 128, 192, 320)))
    codes = sizes + [0] * (width - count)
    rng.shuffle(codes)
    classes = (2, 3 + (draw + cell // 3) % 8, 0)[cell % 3]
    return Request(slot, attempt, seed, task, classes, width, q, tuple(codes))


def active(req, x):
    """Keep the original graph types in the exact order of the surviving columns."""
    keep = np.flatnonzero((x[:N] != x[0]).any(0)).tolist()
    sizes = tuple(req.levels[j] for j in keep)
    return replace(req, levels=sizes, width=len(keep)), keep


def reason(req, x, y):
    """Check all values for integrity. Make all selection decisions on context alone."""
    from mixture367 import training_windows
    from mixture367.context_screen import screen

    if x.shape != (ROWS, req.width) or y.shape != (ROWS,):
        raise ValueError("unexpected generated shape")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite graph output")
    tags = np.ones((N, req.width), dtype=np.uint8)
    for i, size in enumerate(req.levels):
        if size:
            col = x[:, i]
            if np.any(col != np.floor(col)) or col.min() < 0 or col.max() >= size:
                raise ValueError("invalid categorical code")
            tags[:, i] = 3
    if req.classes and (np.any(y != np.floor(y)) or y.min() < 0 or y.max() >= req.classes):
        raise ValueError("invalid target code")
    if not req.width:
        return "constant_features"
    if req.quarters and not any(req.levels):
        return "no_categories"
    if np.any(np.ptp(x[:N], axis=0) == 0):
        return "constant_feature"
    labels = y[:N].tolist()
    classes = tuple(range(req.classes))
    if classes and set(classes) != set(labels):
        return "missing_context_class"
    strings = tuple(map(str, range(max(req.levels))))
    failure = screen(x[:N], tags, strings, labels, 768, bool(classes), aliases=True)
    return failure or training_windows.inspect(x[:N], tags, strings, labels, classes, screen)


def generate(req):
    """Ask the pinned prior to generate categorical variables at their graph nodes."""
    # The upstream package requires process-wide RNGs. Each worker samples one
    # graph at a time. Save state before imports and restore even on rejection.
    python_state = random.getstate()
    numpy_state = np.random.get_state()  # noqa: NPY002
    with torch.random.fork_rng(devices=[]):
        try:
            return _sample_prior(req)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)  # noqa: NPY002


def _sample_prior(req):
    from tabicl.prior.graph_lib._base import Context, DatasetProperties, FeatureSpec
    from tabicl.prior.graph_lib._config import PriorConfig
    from tabicl.prior.graph_lib._dataset import RandomDataset

    np.random.seed(req.seed)  # noqa: NPY002 - external sampler consumes the global state
    torch.default_generator.manual_seed(req.seed)
    random.seed(req.seed)
    features = {f"x{i}": FeatureSpec(group="x", cat_size=k) for i, k in enumerate(req.levels)}
    features["y"] = FeatureSpec(group="y", cat_size=req.classes)
    shape = DatasetProperties(n_train=N, n_test=ROWS - N, feature_specs=features)
    options = PriorConfig(filter_unpredictable_graphs=True, ensure_iid=True)
    graph = RandomDataset(Context(config=options, device="cpu")).sample(shape)
    data = graph.tensors
    x = np.column_stack([data[f"x{i}"].reshape(-1).numpy() for i in range(req.width)])
    y = data["y"].reshape(-1).numpy()
    return x.astype(np.float32), y


def sample(req):
    from r0.modules.generation.lib.mixture_table import observe

    x, y = generate(req)
    raw = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return dict(
            request=asdict(req),
            source_sha256=raw,
            reason="nonfinite_graph",
            invalid_cells=int((~np.isfinite(x)).sum()),
            invalid_targets=int((~np.isfinite(y)).sum()),
        ), None
    original = req
    req, keep = active(original, x)
    x = x[:, keep]
    why = reason(req, x, y)
    result = dict(
        request=asdict(original),
        source_sha256=raw,
        reason=why,
        kept=keep,
        active=req.width,
        levels=[len(np.unique(x[:N, i])) if k else 0 for i, k in enumerate(req.levels)],
    )
    if why:
        return result, None
    y = y.astype(np.int64 if req.classes else np.float32)
    table = observe(
        x=x,
        y=y,
        probabilities=None,
        context=N,
        categories=req.levels,
        seed=req.seed,
        index=req.slot,
        classification=bool(req.classes),
        class_count=req.classes,
        transform="unchanged",
        temperature=None,
        identity=f"{VERSION}-{req.seed}-{raw}",
        fp32=True,
    )
    result.update(reason=table.reason, pvalue=table.pvalue, identity=table.identity)
    if not table.accepted:
        return result, None
    if not np.array_equal(table.x, x) or not np.array_equal(table.y, y):
        raise ValueError("changed generated observations")
    return result, table.episode()


def main(args):
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.ignore_environment:
        raise ValueError("set PYTHONHASHSEED=0 without isolated mode")
    if not (0 <= args.start < args.stop <= 1_000_000 and 1 <= args.attempts <= 256):
        raise ValueError("invalid trial size")
    sys.path[:0] = [
        str(HERE),
        str(PROJECT / "scripts/mixture366"),
        str(PROJECT / "scripts"),
        str(PROJECT / "scripts/mixture367"),
        str(PROJECT / "src"),
    ]
    import upstream
    from replay_origins import offline, sha

    sys.addaudithook(offline)
    upstream.install(args.upstream.resolve())
    from r0.modules import delivery

    ready = args.out / "ready"
    args.out.mkdir(exist_ok=False)
    ready.mkdir()
    header = dict(
        version=VERSION,
        archive=upstream.ARCHIVE,
        start=args.start,
        stop=args.stop,
        attempts=args.attempts,
        program=sha(Path(__file__).read_bytes()),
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
                req = proposal(slot, attempt)
                row, episode = sample(req)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--attempts", type=int, default=1)
    main(parser.parse_args())
