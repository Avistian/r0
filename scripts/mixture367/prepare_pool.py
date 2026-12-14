"""Prepare one finite CPU inventory for #367, preserving all proposals and failures."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pilot_recipe as p
import torch

from r0.modules import delivery as d
from r0.modules.generation.lib.split_ranking import _features, _library

KEYS = ("width", "rank", "categorical", "unique", "missing", "tail", "skew", "corr")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_source(path, r):
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    clf = r["task"] == "classification"
    if (
        x.shape != (p.ROWS, r["active"])
        or not 1 <= r["active"] <= r["width"] <= 512
        or y.shape != (p.ROWS,)
        or x.dtype != np.float32
        or y.dtype != (np.int64 if clf else np.float32)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or (clf and (y.min() < 0 or y.max() >= 10))
        or digest(x.tobytes() + y.tobytes()) != r["source_sha256"]
    ):
        raise ValueError(f"invalid source table {r['address']}")
    return x, y


def collect(args, folder, rows, stats):
    for r in rows:
        i, w = r["address"], r["width"]
        reserve = p.ROWS * (4 * w + 8) + 8192
        if stats["raw_bytes"] + reserve > args.storage_bytes:
            raise ValueError("raw proposal exceeds storage allowance")
        start = time.monotonic()
        r["attempted"] = True
        try:
            p.upstream.produce((folder, i, p.ROWS, p.CONTEXT), widths=(w,) * 4)
        except (RuntimeError, ValueError, ArithmeticError, TimeoutError) as error:
            r.update(reason=str(error), failure="source", seconds=time.monotonic() - start)
            continue
        meta = folder / f"{i}.json"
        info = json.loads(meta.read_bytes())
        meta.unlink()
        r["seconds"] = time.monotonic() - start
        if (
            info["index"],
            info["seed"],
            info["width"],
            info["source"],
            info["regression"],
            info["rows"],
            info["context"],
        ) != (i, i + 3660000, w, p.upstream.PIN, i % 3 == 0, p.ROWS, p.CONTEXT):
            raise ValueError("unexpected upstream request")
        if "error" in info:
            r.update(reason=info["error"], failure="source")
            continue
        path = folder / f"{i}.npz"
        r.update(active=info["active"], source_sha256=info["sha256"], reason="pending selection")
        stats["raw_bytes"] += path.stat().st_size
        stats["peak_bytes"] = max(stats["peak_bytes"], stats["raw_bytes"])
        x, y = read_source(path, r)
        if r["shape"] == "ordinary" and (
            args.arm in p.SPLIT
            or (args.arm == "history" and r["family"] == "graph-augmented" and i % 3)
        ):
            r["signal"] = p.signal(r, x, y, fp32=args.fp32)
        r["seconds"] = time.monotonic() - start
    if args.arm in p.RANKED and any(r["failure"] for r in rows):
        raise ValueError("incomplete upstream inventory")
    p.route(args.arm, args.block, rows)


def stage(args, folder, rows, stats):
    control = args.arm == "equal-weight"
    for r in rows:
        if r["failure"]:
            continue
        start = time.monotonic()
        i = r["address"]
        r.update(attempted=True, reason="processing")
        try:
            if control:
                r["operation"] = "control"
                table = (p.CONTROL_FP32 if args.fp32 else p.CONTROL).draw(i)
                r["source_sha256"] = digest(table.x.tobytes() + table.y.tobytes())
            else:
                source = folder / f"{i}.npz"
                x, y = read_source(source, r)
                stats["raw_bytes"] -= source.stat().st_size
                source.unlink()
                table = p.render(args.arm, r, x, y, fp32=args.fp32)
            if args.fp32 and (
                table.x.dtype != np.float32
                or table.y.dtype != (np.int64 if table.classification else np.float32)
            ):
                raise ValueError("pilot requires FP32 features and regression targets")
            if (
                table.x.shape[0] != p.ROWS
                or table.context != p.CONTEXT
                or not 1 <= table.x.shape[1] <= 512
            ):
                raise ValueError("table outside pilot envelope")
            r.update(
                active=table.x.shape[1],
                identity=table.identity,
                reason=table.reason,
                pvalue=table.pvalue,
                accepted=table.accepted,
            )
            if not table.accepted:
                r["failure"] = "quality"
                continue
            if args.arm in p.RANKED:
                if args.fp32:
                    from pilot_rank import features

                    r["features"] = features(table)
                else:
                    r["features"] = dict(zip(KEYS, _features(table), strict=True))
            episode = table.episode()
            r.update(task_type=episode.task_type, classes=len(episode.classes))
        except (ValueError, RuntimeError, ArithmeticError, TimeoutError) as error:
            r.update(accepted=False, failure="generation", reason=str(error))
            continue
        finally:
            r["seconds"] += time.monotonic() - start
        start = time.monotonic()
        path = folder / f"{table.identity}.npz"
        used = stats["raw_bytes"] + stats["staged_bytes"]
        d.write_episode(
            path,
            episode,
            available_bytes=args.storage_bytes - used,
            version="compact-episode-fp32-v1" if args.fp32 else None,
        )
        r.update(sha256=digest(path.read_bytes()), size=path.stat().st_size)
        stats["staged_bytes"] += r["size"]
        stats["peak_bytes"] = max(stats["peak_bytes"], used + r["size"])
        r["seconds"] += time.monotonic() - start


def prepare(args):
    started = time.monotonic()
    recipe = p.recipe(args.arm, fp32=args.fp32)
    rows = p.plan(args.arm, args.block)
    for r in rows:
        r.update(
            attempted=False,
            operation=None,
            identity=None,
            source_sha256=None,
            active=None,
            accepted=False,
            selected=False,
            reason="not attempted",
            failure=None,
            seconds=0.0,
            sha256=None,
            size=0,
        )
    args.out.mkdir(parents=True, exist_ok=False)
    payloads = args.out / "payloads"
    payloads.mkdir()
    stats = dict(raw_bytes=0, staged_bytes=0, peak_bytes=0)
    reason = None
    with TemporaryDirectory(dir=args.out) as folder:
        root = Path(folder)
        try:
            panels = None
            if args.arm in p.RANKED:
                _library(args.library)
            if args.arm != "equal-weight":
                p.upstream.install(args.upstream.resolve())
                collect(args, root, rows, stats)
            if args.arm in p.RANKED:
                panels = p.reference(
                    args.arm, args.library, [r["source_sha256"] for r in rows], fp32=args.fp32
                )
            stage(args, root, rows, stats)
            hashes = [r["source_sha256"] for r in rows if r["source_sha256"]]
            if len(set(hashes)) != len(hashes):
                raise ValueError("duplicate source within inventory")
            selected = p.select(args.arm, rows, panels, fp32=args.fp32)
            for r in rows:
                if r["address"] in selected:
                    name = r["identity"] + ".npz"
                    (root / name).rename(payloads / name)
                    r["selected"] = True
        except (ValueError, RuntimeError, ArithmeticError, OSError, ImportError) as error:
            reason = str(error)
    ledger = args.out / "ledger.jsonl"
    with ledger.open("x") as stream:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=stream)
    receipt = dict(
        arm=args.arm,
        **({"version": p.FP32_VERSION} if args.fp32 else {}),
        block=args.block,
        recipe=recipe,
        status="READY" if reason is None else "HOLD",
        reason=reason,
        rows=p.ROWS,
        context=p.CONTEXT,
        source=(p.CONTROL_FP32 if args.fp32 else p.CONTROL).identity
        if args.arm == "equal-weight"
        else p.upstream.ARCHIVE,
        library_sha256=p.LIBRARY_SHA256 if args.arm in p.RANKED else None,
        proposals=len(rows),
        attempts=sum(r["attempted"] for r in rows),
        accepted=sum(r["accepted"] for r in rows),
        refused=sum(bool(r["failure"]) for r in rows),
        selected=sum(r["selected"] for r in rows),
        ledger_sha256=digest(ledger.read_bytes()),
        seconds=time.monotonic() - started,
        storage_bytes=args.storage_bytes,
        peak_bytes=stats["peak_bytes"],
        payload_bytes=sum(r["size"] for r in rows if r["selected"]),
    )
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="prepare a fresh FP32 inventory outside the frozen pilot",
    )
    parser.add_argument("--arm", choices=p.ARMS, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--storage-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args(argv)
    if args.fp32 and args.arm == "revised-split":
        parser.error("revised-split is excluded from FP32 preparation")
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0")
    if args.arm != "equal-weight" and not args.upstream:
        parser.error("provide a local --upstream")
    if args.arm in p.RANKED and not args.library:
        parser.error("provide a local --library")
    torch.set_num_threads(1)
    receipt = prepare(args)
    print(json.dumps(receipt))
    return 0 if receipt["status"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
