"""Continue only synthetic training slots with too few distinct labeled inputs."""

import argparse
import hashlib
import io
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def coverage(view):
    """Count complete feature vectors before preprocessing. Never index a query."""
    from mixture367.training_windows import partition

    labels = view.context_targets
    groups = partition(labels, view.classes)
    if hasattr(view, "values"):
        # In the compact representation categorical indices identify strings
        # bijectively and all columns have constant tags across rows.
        support = view.values[: len(labels)]
    else:
        # The source graph stores integer categories as decimal strings.
        support = np.array([r.values for r in view.context], dtype=np.float64)
    if (
        support.ndim != 2
        or len(support) != 3072
        or not support.shape[1]
        or not np.isfinite(support).all()
    ):
        raise ValueError("unexpected labeled feature matrix")
    _, indices = np.unique(support, axis=0, return_inverse=True)
    ids = indices.ravel()
    return [int(ids.max()) + 1, *(int(np.unique(ids[g]).size) for g in groups)]


def enough(counts):
    sizes = [3072] + [768] * 4
    if (
        not isinstance(counts, list)
        or len(counts) != 5
        or any(
            type(n) is not int or not 1 <= n <= size for n, size in zip(counts, sizes, strict=True)
        )
        or not max(counts[1:]) <= counts[0] <= sum(counts[1:])
    ):
        raise ValueError("invalid distinct support counts")
    return all(2 * n >= size for n, size in zip(counts, sizes, strict=True))


def decide(row, counts):
    if row["reason"] != "accepted" or "support_distinct" in row:
        raise ValueError("expected an accepted original graph")
    result = dict(row, support_distinct=counts)
    if not enough(counts):
        result.pop("sha256", None)
        result["reason"] = "support_repetition"
    return result


def remaining(req, limit):
    from typed_graph import proposal

    for attempt in range(req.attempt + 1, limit):
        yield proposal(req.slot, attempt)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parent(root, archive):
    import recover_graph
    import typed_graph as trial

    raw = (root / "selection.jsonl").read_bytes()
    receipt = json.loads(root.with_suffix(".json").read_bytes())
    header, *rows = map(json.loads, raw.splitlines())
    first, stop = header["start"], header["stop"]
    guard = sha(Path(recover_graph.__file__).read_bytes())
    if (
        header != receipt["header"]
        or sha(raw) != receipt["selection_sha256"]
        or receipt["split"] != "synthetic training"
        or receipt["diagnostic_only"] is not True
        or not (first >= 768 or (first, stop) == (48, 432))
        or not 0 <= first < stop
        or header["version"] != trial.VERSION
        or header["hash_seed"] != 0
        or header["program"] != sha(Path(trial.__file__).read_bytes())
        or header["archive"] != archive
        or header.get("overflow_driver", guard) != guard
        or "diversity_driver" in header
        or header["numpy"] != np.__version__
        or header["torch"] != torch.__version__
        or not 1 <= header["attempts"] <= 256
        or receipt["accepted"]["tables"] != stop - first
    ):
        raise ValueError("expected a complete original synthetic training batch")
    revised = dict(
        header,
        overflow_driver=guard,
        diversity_driver=sha(Path(__file__).read_bytes()),
        parent_selection_sha256=sha(raw),
    )
    return revised, rows


def previous(root, row):
    from r0.modules import delivery

    file = root / "ready" / (row["identity"] + ".npz")
    if file.is_symlink() or file.resolve().parent != (root / "ready").resolve():
        raise ValueError("invalid parent payload")
    payload = file.read_bytes()
    if sha(payload) != row["sha256"]:
        raise ValueError("changed parent graph")
    view = delivery.read_compact_episode(io.BytesIO(payload)).predictor_view()
    return decide(row, coverage(view)), payload


def refill(req, limit, ready):
    from recover_graph import guarded_sample

    from r0.modules import delivery

    for next_request in remaining(req, limit):
        row, episode = guarded_sample(next_request)
        if episode is not None:
            row = decide(row, coverage(episode.predictor_view()))
            if row["reason"] == "accepted":
                output = ready / (row["identity"] + ".npz")
                delivery.write_episode(
                    output, episode, available_bytes=16 << 20, version="compact-episode-fp32-v1"
                )
                row.update(
                    sha256=sha(output.read_bytes()),
                    vocabulary="declared",
                    task_type=episode.task_type,
                )
                yield row
                return
        yield row
    raise ValueError(f"exhausted attempts for training slot {req.slot}")


def draw(root, out, archive):
    from typed_graph import proposal

    header, rows = parent(root, archive)
    out.mkdir(exist_ok=False)
    ready = out / "ready"
    ready.mkdir()
    start = time.monotonic()
    slot = header["start"]
    attempt = replaced = 0

    with (out / "selection.jsonl").open("x") as stream:

        def emit(record):
            print(json.dumps(record, sort_keys=True, allow_nan=False), file=stream, flush=True)

        emit(header)
        for row in rows:
            req = proposal(slot, attempt)
            if row["request"] != json.loads(json.dumps(asdict(req))) or slot >= header["stop"]:
                raise ValueError("changed parent proposal address")
            if row["reason"] != "accepted":
                emit(row)
                attempt += 1
                continue
            revised, data = previous(root, row)
            if revised["reason"] == "accepted":
                with (ready / (row["identity"] + ".npz")).open("xb") as target:
                    target.write(data)
                emit(revised)
            else:
                emit(revised)
                for extra in refill(req, header["attempts"], ready):
                    emit(extra)
                replaced += 1
            slot += 1
            attempt = 0
            if (slot - header["start"]) % 24 == 0 or slot == header["stop"]:
                print(
                    f"slots={slot}/{header['stop']} replaced={replaced} "
                    f"seconds={time.monotonic() - start:.1f}",
                    flush=True,
                )
        if slot != header["stop"] or attempt:
            raise ValueError("incomplete original selection")


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.ignore_environment:
        raise ValueError("set PYTHONHASHSEED=0 without isolated mode")
    project = HERE.parents[3]
    sys.path[:0] = [
        str(HERE),
        str(project / "scripts/mixture366"),
        str(project / "scripts"),
        str(project / "scripts/mixture367"),
        str(project / "src"),
    ]
    import upstream
    from replay_origins import offline

    sys.addaudithook(offline)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    upstream.install(args.upstream.resolve())
    draw(args.source, args.out, upstream.ARCHIVE)
