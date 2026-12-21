"""Count shared physical sources and check the same requests across partitionings."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

PARENT = "35d3d02d96e092df8e61f9416507edfd0e5d5e8ab702159a6a269fe12be4c778"
ALTERNATE = "8aa85cab356d8bd1f8dfea7c97be0b593fb126a4f4817e536be64c1c6aec01d3"
# Zero-based local offsets in the four ongoing partitions at the second launch.
OFFSETS = {1: 233, 3: 252, 4: 269, 6: 258}


def index(path, expected):
    with ZipFile(path) as archive:
        raw = archive.read("index.json")
    rows = json.loads(raw)
    if (
        hashlib.sha256(raw).hexdigest() != expected
        or len(rows) != 10000
        or any(len({r[k] for r in rows}) != 10000 for k in ("identity", "sha256", "source_sha256"))
    ):
        raise ValueError("different source inventory")
    return {r["source_sha256"]: r for r in rows}


def compare(first, other):
    common = first.keys() & other.keys()
    unseen = Counter()
    for key in common:
        a, b = first[key], other[key]
        if a["sha256"] != b["sha256"]:
            unseen[a["task_type"] + " to " + b["task_type"]] += 1
    return dict(
        first=len(first),
        alternative=len(other),
        same_source=len(common),
        same_identity=len(
            {r["identity"] for r in first.values()} & {r["identity"] for r in other.values()}
        ),
        same_payload=len(
            {r["sha256"] for r in first.values()} & {r["sha256"] for r in other.values()}
        ),
        different_payload_same_source=unseen,
    )


def attempts(paths, *, partial=False):
    """Preserve refusal lines too. An interrupted writer may leave an incomplete final line."""
    result = {}
    for path in paths:
        with path.open("rb") as stream:
            if path.name == "selection.jsonl":
                next(stream)
            for raw in stream:
                if partial and not raw.endswith(b"\n"):
                    break
                record = json.loads(raw)
                slot = record["request"]["slot"]
                rows = result.setdefault(slot, [])
                if record["request"]["attempt"] != len(rows) or len(rows) >= 128:
                    raise ValueError("repeated or misordered attempts")
                rows.append(raw)
    return result


def compare_attempts(current, previous):
    matched = 0
    complete = 0
    for slot, records in previous.items():
        if current.get(slot, [])[: len(records)] != records:
            raise ValueError("different binary attempts at the same address")
        matched += len(records)
        complete += len(records) == 128 or json.loads(records[-1])["reason"] == "accepted"
    return dict(slots=len(previous), completed=complete, matched_attempts=matched)


def replay(folder, root, rerun):
    main = index(root / "repeat/search-repeat-10000.zip", PARENT)
    other = index(root / "search-10000.zip", ALTERNATE)
    history = root / "operations/improve"
    old = attempts(sorted(history.glob("binary214-scale-*-1/selection.jsonl")), partial=True)
    parts = [folder / f"binary-{i}" / "selection.jsonl" for i in range(11)]
    full = attempts(parts)
    expected = [slot for p, first in OFFSETS.items() for slot in list(attempts([parts[p]]))[first:]]
    paths = [
        rerun / f"{p}-{i:03d}" / "attempts.jsonl"
        for p, first in OFFSETS.items()
        for i in range(first, len(range(p, 3008, 11)))
    ]
    duplicate = attempts(paths)
    if len(full) != 3008 or len(duplicate) != 83 or list(duplicate) != expected or not old:
        raise ValueError("missing request history")
    for path in paths:
        record = json.loads(path.read_bytes().splitlines()[-1])
        if record["reason"] == "accepted":
            raw = (path.parent / "ready" / (record["identity"] + ".npz")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["sha256"] or len(raw) != record["size"]:
                raise ValueError("different independently generated payload")
    result = compare_attempts(full, duplicate)
    if result["completed"] != len(paths):
        raise ValueError("incomplete second execution")
    return dict(
        archives=compare(main, other), historical=compare_attempts(full, old), fresh_replay=result
    )


def generate(rerun, upstream_root):
    """Optional serial reproduction of exactly the 83 isolated CPU jobs."""
    import os
    import sys

    import scale_binary
    import torch
    import upstream
    from official_reference import no_network

    sys.addaudithook(no_network)
    if sys.flags.ignore_environment or os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("use PYTHONHASHSEED=0")
    torch.set_num_threads(1)
    upstream.install(upstream_root.resolve())
    rerun.mkdir()
    for p, first in OFFSETS.items():
        jobs = scale_binary.requests()[p::11]
        for i in range(first, len(jobs)):
            path = rerun / f"{p}-{i:03d}"
            path.mkdir()
            ready = path / "ready"
            ready.mkdir()
            with (path / "attempts.jsonl").open("x") as stream:
                count, row = scale_binary.one(jobs[i], ready, stream)
            print(f"part={p} position={i} attempts={count} accepted={row is not None}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--regenerate-from", type=Path, help="checked upstream for a fresh CPU replay")
    for name in ("identity", "folder", "rerun", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    args = cli.parse_args()
    if args.regenerate_from:
        generate(args.rerun, args.regenerate_from)
    summary = replay(args.folder, args.identity, args.rerun)
    with args.out.open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
