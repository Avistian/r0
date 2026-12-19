"""Recover generator-side column types only when the entire original source replays."""

import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parents[3] / "scripts" / "mixture366"
ARMS = ("native", "history", "nine-wide")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def offline(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        raise RuntimeError("local replay only")


def inventory(root):
    records = {}
    files = {}
    for arm in ARMS:
        data = (root / arm / "pool" / "selection.jsonl").read_bytes()
        files[arm] = sha(data)
        for row in map(json.loads, data.splitlines()):
            if row["slot"] is None or row["block"] not in range(86, 94):
                continue
            key = row["source_sha256"]
            records.setdefault(key, []).append(dict(arm=arm, **row))
    for group in records.values():
        if len({(r["address"], r["width"]) for r in group}) != 1:
            raise ValueError("ambiguous request for a physical source")
    return records, files


class Origin:
    """Observe the final graph return without changing draws or the pinned prior."""

    def __init__(self, graph):
        self.columns = None
        self.code = graph.__call__.__code__
        monitor = sys.monitoring
        self.tool = monitor.PROFILER_ID
        monitor.use_tool_id(self.tool, "r0-367-source-audit")
        monitor.register_callback(self.tool, monitor.events.PY_RETURN, self.capture)
        monitor.set_local_events(self.tool, self.code, monitor.events.PY_RETURN)

    def capture(self, code, offset, result):
        frame = sys._getframe(1)
        if frame.f_code is not self.code or code is not self.code:
            raise ValueError("unexpected generator frame")
        local = frame.f_locals
        nc = 0 if local["X_cat"] is None else local["X_cat"].size(-1)
        nn = 0 if local["X_num"] is None else local["X_num"].size(-1)
        perm = local.get("feat_perm")
        order = np.arange(nc + nn) if perm is None else perm.cpu().numpy()
        if not np.array_equal(np.sort(order), np.arange(nc + nn)):
            raise ValueError("unexpected raw feature order")
        values = result[0][:, : nc + nn].detach().cpu().numpy().copy()
        keep = (values != values[:1]).any(axis=0)
        self.columns = (values[:, keep], (order < nc)[keep])

    def take(self, x):
        if self.columns is None:
            raise ValueError("no graph output")
        values, categories = self.columns
        self.columns = None
        # The prior can shuffle rows while checking class support.
        if not np.array_equal(values, x) and not np.array_equal(
            np.sort(values, axis=0), np.sort(x, axis=0)
        ):
            raise ValueError("active source columns did not replay")
        return categories


def trace(root, row, x, categories):
    path = root / row["arm"] / "pool" / "ready" / (row["identity"] + ".npz")
    raw = path.read_bytes()
    if sha(raw) != row["sha256"]:
        raise ValueError("changed delivered table")
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        metadata = json.loads(arrays["metadata"].tobytes())
        values = arrays["values"].astype(np.float32)
        tags = arrays["tags"]
    if (
        metadata["episode_id"] != row["identity"]
        or values.shape != (4096, row["active"])
        or any(f["kind"] != "continuous" for f in metadata["features"])
        or not np.isin(tags, (0, 1)).all()
    ):
        raise ValueError("unexpected delivered feature layout")
    if np.array_equal(values, x) and (tags == 1).all():
        return "".join("C" if cat else "N" for cat in categories)
    if row["operation"] in ("native", "curved", "unmasked"):
        raise ValueError(f"unexplained change to {row['operation']} inputs")
    result = []
    for j in range(values.shape[1]):
        observed = tags[:, j] == 1
        if not observed.any():
            result.append("?")
            continue
        if row["operation"] == "narrow":
            # A width reduction can reorder columns. Count only unambiguous matches.
            same = (x[observed] == values[observed, j, None]).all(axis=0)
            kinds = set(categories[same])
        elif values.shape == x.shape and np.array_equal(values[observed, j], x[observed, j]):
            kinds = {categories[j]}
        else:
            kinds = set()
        result.append(("C" if kinds.pop() else "N") if len(kinds) == 1 else "?")
    return "".join(result)


def replay(root, upstream, origin, folder, key, group):
    i, w = group[0]["address"], group[0]["width"]
    with TemporaryDirectory(dir=folder) as tmp:
        base = Path(tmp)
        upstream.produce((base, i, 4096, 3072), widths=(w,) * 4)
        meta = json.loads((base / f"{i}.json").read_bytes())
        if meta.get("sha256") != key:
            raise ValueError(f"source digest mismatch at {i} width {w}")
        with np.load(base / f"{i}.npz", allow_pickle=False) as table:
            x, y = table["x"], table["y"]
        if sha(x.tobytes() + y.tobytes()) != key:
            raise ValueError("source arrays did not reproduce the archived digest")
        categories = origin.take(x)
        masks = {r["identity"]: trace(root, r, x, categories) for r in group}
        return dict(
            source=key, width=len(categories), categorical=int(categories.sum()), delivered=masks
        )


def run(args):
    sys.addaudithook(offline)
    sys.path.insert(0, str(SCRIPT))
    import upstream

    upstream.install(args.upstream.resolve())
    from tabicl.prior._graph_scm import GraphSCM

    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.ignore_environment:
        raise ValueError("start the isolated interpreter with PYTHONHASHSEED=0")
    if list(set(["x", "y"])) != ["y", "x"]:
        raise ValueError("unexpected upstream graph iteration order")
    origin = Origin(GraphSCM)
    records, files = inventory(args.pool)
    if not 0 <= args.shard < args.parts or (args.limit is not None and args.limit < 1):
        raise ValueError("invalid shard")
    keys = sorted(records)[args.shard :: args.parts]
    if args.limit:
        keys = keys[: args.limit]
    header = dict(
        archive=upstream.ARCHIVE,
        source=sha(Path(__file__).read_bytes()),
        generator=sha(Path(upstream.__file__).read_bytes()),
        selection=files,
        hash_seed=0,
        python=sys.version.split()[0],
        torch=torch.__version__,
        numpy=np.__version__,
        shard=args.shard,
        parts=args.parts,
        requests=len(keys),
    )
    out = args.out
    done = 0
    resume = out.exists()
    if resume:
        with out.open() as stream:
            if json.loads(next(stream)) != header:
                raise ValueError("replay settings changed")
            for item in map(json.loads, stream):
                if item["source"] != keys[done]:
                    raise ValueError("invalid replay prefix")
                done += 1
    started = time.monotonic()
    with out.open("a" if resume else "x") as stream:
        if not resume:
            print(json.dumps(header, sort_keys=True), file=stream, flush=True)
        for pos, key in enumerate(keys[done:], done + 1):
            item = replay(args.pool, upstream, origin, out.parent, key, records[key])
            print(json.dumps(item, sort_keys=True), file=stream, flush=True)
            if pos % 50 == 0 or pos == len(keys):
                print(
                    f"shard={args.shard} verified={pos}/{len(keys)} "
                    f"seconds={time.monotonic() - started:.1f}",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
