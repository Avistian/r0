"""Rank every frozen challenger on one common panel. Preserve historical panels on disk."""

import argparse
import hashlib
import json
from pathlib import Path

from confirm import digest
from report import LIMITS, TASKS, gates


def ranking(entry):
    # Positive margins are better. Compare failed gates before optimizing surplus.
    m = entry["margins"]
    return (
        min(m),
        sum(min(0, x) for x in m),
        min(m[:2]),
        entry["novelty"],
        -entry["seconds_per_delivery"],
        entry["recipe_sha256"],
    )


def challenger(directory, packet, name):
    plan_path = directory / f"{name}.json"
    if packet["sha256"][f"plans/{name}.json"] != digest(plan_path):
        raise ValueError("recipe digest mismatch")
    d = packet["profiles"][name]
    s = d["counts"]
    if s["scored"] < LIMITS["tables"] or not s["clf"] or not s["delivered"]:
        raise ValueError("insufficient scored or delivered evidence")
    after = d["after"]
    if gates(s, after) != d["checks"]:
        raise ValueError("inconsistent validation gates")
    coverage = [after[t]["coverage"] for t in TASKS]
    et = s["clf_pass"] / s["clf"]
    weak = s["weak"] / s["clf"]
    margins = [
        coverage[0] - LIMITS["classification"],
        coverage[1] - LIMITS["regression"],
        et - LIMITS["pass_rate"],
        LIMITS["weak"] - weak,
    ]
    return dict(
        name=f"{directory.name}/{name}",
        recipe_sha256=digest(plan_path),
        scored=s["scored"],
        delivered=s["delivered"],
        coverage=coverage,
        et=et,
        weak=weak,
        margins=margins,
        novelty=sum(after[t]["outside_learnable"] for t in TASKS) / 2,
        seconds_per_delivery=s["worker_s"] / s["delivered"],
        failed=[k for k, v in d["checks"].items() if v != "PASS"],
        cc18_hits=len(after["classification"]["cc18_hits"]),
    )


def build(directories, out):
    reference = None
    entries = []
    for directory in directories:
        packet = json.loads((directory / "result.json").read_bytes())
        key = tuple(packet["sha256"][n + ".jsonl"] for n in ("baseline", "anchor", "paired"))
        if packet["limits"] != LIMITS or (reference is not None and reference != key):
            raise ValueError("mismatched comparison panel or thresholds")
        reference = key
        entries.extend(challenger(directory, packet, n) for n in ("compact", "diverse"))
    if len({r["recipe_sha256"] for r in entries}) != len(entries):
        raise ValueError("duplicate contender")
    entries.sort(key=ranking, reverse=True)
    winner = entries[0]
    board = dict(
        leader=winner["name"],
        status="FALLBACK",
        eligibility="HOLD",
        unresolved=["full benchmark coverage", "reconstructed I2 speed"],
        panel=reference,
        ranking=entries,
    )
    out.mkdir(parents=True)
    payload = json.dumps(board, indent=1, allow_nan=False) + "\n"
    (out / "standings.json").write_text(payload)
    selected = next(p for p in directories if p.name == winner["name"].split("/")[0])
    source = selected / (winner["name"].split("/")[1] + ".json")
    (out / "best.json").write_bytes(source.read_bytes())
    print(winner["name"], hashlib.sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    build(args.directories, args.out)
