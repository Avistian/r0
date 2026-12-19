"""Verify the wider, independent local parity panel including resource-limit replays."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from graph_supply import graph, scheduled
from graph_supply.demand import ROWS

from . import profile, report


def _key(row):
    if "mechanism" in row:
        keys = ("version", "rows", "width", "mechanism", "seed", "index")
    else:
        keys = ("version", "rows", "slot", "group", "address", "classes")
    return tuple(row[k] for k in keys)


def resolve(specs, observations, replays):
    """Allow a new observation only if the previous measurement failed to complete."""
    expected = set(map(_key, specs))
    received = {}
    for row in observations:
        key = _key(row)
        if key not in expected or key in received:
            raise ValueError("unexpected proposal or duplicate observation")
        received[key] = row
    if received.keys() != expected:
        raise ValueError("missing observations")
    for row in replays:
        key = _key(row)
        if key not in received:
            raise ValueError("unexpected replay address or version")
        if received[key]["status"] == "ok":
            raise ValueError("cannot repeat a completed comparison")
        received[key] = row
    return list(received.values())


def panel(repeat):
    cases = [
        dict(version=graph.VERSION, mechanism=m, rows=n, width=512, seed=71000000 + i, index=i)
        for i in range(repeat)
        for m in (*graph.MECHANISMS, "default")
        for n in ROWS
    ]
    cases.extend(dict(version=graph.VERSION, **asdict(job)) for job in scheduled.panel(ROWS))
    return cases


def build(out, inputs, replays, repeat):
    records = []

    def load(paths):
        rows = []
        for path in paths:
            data = path.read_bytes()
            compared = [json.loads(line) for line in data.splitlines()]
            records.append(
                dict(
                    name=path.name,
                    sha256=hashlib.sha256(data).hexdigest(),
                    **profile.parity(compared),
                )
            )
            rows.extend(compared)
        return rows

    resolved = resolve(panel(repeat), load(inputs), load(replays))
    out.mkdir(parents=True, exist_ok=False)
    report._write(out, "inputs", records)
    items = profile.comparisons(resolved)
    report._write(out, "local-parity", items)
    print("Combined local evidence", profile.parity(resolved))
    return all(r["comparable"] and not r["failed"] and not r["incomplete"] for r in items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--replays", nargs="*", type=Path, default=[])
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args()
    raise SystemExit(0 if build(args.out, args.inputs, args.replays, args.repeat) else 1)
