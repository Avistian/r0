"""Generate matched size requests offline. These pilot tables cannot authorize training."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import coverage_draw
import torch
import typed_graph
import upstream
from mixture367 import coverage_policy, level_policy
from official_reference import no_network

from r0.modules import delivery

MODES = {"reference": coverage_policy.request, "expanded": level_policy.request}
ATTEMPTS = 32


def positions(smoke):
    return [60000, 60002, 60009, 60013, 60020] if smoke else list(level_policy.PILOT)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def header(smoke):
    programs = (coverage_policy, level_policy, typed_graph, coverage_draw, upstream)
    paths = [Path(m.__file__) for m in programs] + [Path(__file__)]
    return dict(
        diagnostic_only=True,
        smoke=smoke,
        positions=positions(smoke),
        attempts=ATTEMPTS,
        archive=upstream.ARCHIVE,
        versions=[sys.version.split()[0], torch.__version__, coverage_policy.np.__version__],
        code={p.name: sha(p) for p in paths},
    )


def last(mode, index, history):
    if mode not in MODES or not 1 <= len(history) <= ATTEMPTS:
        raise ValueError("unrecognized condition or attempt count")
    for n, row in enumerate(history):
        q = MODES[mode](index, n)
        if (
            row["request"] != json.loads(json.dumps(asdict(q)))
            or not re.fullmatch("[0-9a-f]{64}", row["source_sha256"])
            or not row["reason"]
        ):
            raise ValueError("different request, source or decision")
        if row["reason"] == "accepted":
            if (
                n + 1 != len(history)
                or type(row.get("size")) is not int
                or not 0 < row["size"] <= (32 << 20)
                or not all(
                    re.fullmatch("[0-9a-f]{64}", row.get(k, "")) for k in ("identity", "sha256")
                )
            ):
                raise ValueError("bad payload or retry after acceptance")
            return row
        if "sha256" in row or "size" in row:
            raise ValueError("payload from rejected proposal")
    if len(history) != ATTEMPTS:
        raise ValueError("incomplete proposal log")
    return None


def generate(mode, i, ready):
    rows = []
    for n in range(ATTEMPTS):
        q = MODES[mode](i, n)
        row, table = coverage_draw.sample(q)
        rows.append(row)
        if table is not None:
            dest = ready / (row["identity"] + ".npz")
            if dest.exists() or dest.is_symlink():
                raise ValueError("duplicate table")
            delivery.write_episode(
                dest, table, available_bytes=32 << 20, version="compact-episode-fp32-v1"
            )
            row.update(sha256=sha(dest), size=dest.stat().st_size)
            break
    return json.loads(json.dumps(rows, allow_nan=False))


def run(out, source, smoke, volume):
    if sys.flags.ignore_environment or os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("require PYTHONHASHSEED=0")
    torch.set_num_threads(1)
    upstream.install(source.resolve())
    info = header(smoke)
    out.mkdir()
    for mode in MODES:
        (out / mode / "ready").mkdir(parents=True)
    file = out / "requests.jsonl"
    start = time.monotonic()
    with file.open("x") as stream:
        print(json.dumps(info, sort_keys=True), file=stream, flush=True)
        for k, i in enumerate(info["positions"], 1):
            # Alternate execution order to distribute cache warmup.
            modes = list(MODES)
            decisions = {}
            for mode in modes if k % 2 else reversed(modes):
                if shutil.disk_usage(out).free < (384 << 20) or (
                    volume and shutil.disk_usage(volume).free < (2400 << 20)
                ):
                    raise ValueError("insufficient free disk space")
                began = time.monotonic()
                history = generate(mode, i, out / mode / "ready")
                seconds = time.monotonic() - began
                final = last(mode, i, history)
                data = dict(mode=mode, index=i, seconds=seconds, history=history)
                print(json.dumps(data, sort_keys=True, allow_nan=False), file=stream, flush=True)
                decisions[mode] = history
                print(
                    f"cell={k}/{len(info['positions'])} mode={mode} attempts={len(history)} "
                    f"accepted={int(final is not None)} seconds={time.monotonic() - start:.1f}",
                    flush=True,
                )
            if (
                coverage_policy.request(i, 0) == level_policy.request(i, 0)
                and decisions["reference"] != decisions["expanded"]
            ):
                raise ValueError("identical requests did not reproduce")
    print("verified", sha(file))


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--volume", type=Path)
    run(**vars(parser.parse_args()))
