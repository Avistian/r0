"""Generate disjoint inventories and freeze a paired comparison from 12 development blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
from breadth_audit import load_test
from breadth_confirm import generate
from confirm import digest
from joint_rank import RESPONSES
from numeric_validation import packet

DEVELOPMENT = 12
BLOCKS = 48
SIZE = 7200


def partition(j):
    if j in range(48, 64):
        start = 720000 + SIZE * (j - 48)
        return "extension", {37200 + 20 * j + 10 * i: start - 3600 + 3600 * i for i in range(2)}
    if j not in range(BLOCKS):
        raise ValueError("invalid block")
    seeds = [37200 + j * 20, 37210 + j * 20]
    return ("development" if j < DEVELOPMENT else "reserved"), {
        s: 201600 + SIZE * j - 3600 + 3600 * i for i, s in enumerate(seeds)
    }


def disjoint(seen, items, n):
    values = set(items)
    if (
        len(items) != n
        or len(values) != n
        or seen.intersection(values)
        or any(len(h) != 64 or set(h) - set("0123456789abcdef") for h in values)
    ):
        raise ValueError("invalid or reused source hashes")
    seen.update(values)


def config(w, j):
    phase, offsets = partition(j)
    f = packet(w)
    plans = {key: f["plans"][key] for key in ["incumbent", "breadth"]}
    for shape, noise in RESPONSES[:-1]:
        plans[f"r{shape}_{noise}"] = dict(
            classification=plans["breadth"]["classification"],
            regression=[200, shape, noise, 12, 1008],
        )
    return dict(
        plans=plans, confirmation=offsets, partition=phase, source=digest(w / "frozen.json")
    )


def checked(root, w, j, *, build=False):
    cfg = config(w, j)
    offsets = cfg["confirmation"]
    path = root / "frozen.json"
    expected = json.dumps(cfg, indent=1)
    if build and not path.exists():
        with path.open("x") as stream:
            stream.write(expected)
    if path.read_text() != expected:
        raise ValueError("unmatched validation plan")
    if build:
        for seed in offsets:
            if not (root / str(seed) / "receipt.json").exists():
                generate(root, seed, offsets=offsets)
    panels, raw = load_test(root, list(offsets), cfg["plans"], offsets=offsets)
    hashes = [r["sha256"] for a, b in panels for r in a + b] + [r["sha256"] for r in raw["breadth"]]
    disjoint(set(), hashes, SIZE)
    index = root / "hashes"
    if build and not index.exists():
        with index.open("x") as stream:
            stream.write("\n".join(hashes) + "\n")
    if index.read_text().splitlines() != hashes:
        raise ValueError("changed source list")
    return offsets, panels, raw


def freeze(stats, hashes):
    if len(stats) != DEVELOPMENT or not all(s.keys() == stats[0].keys() for s in stats):
        raise ValueError("unmatched development series")

    def vals(key, t):
        rows = [s[key] for s in stats]
        m = np.array([min(r[t]["primary"], r[t]["lower"]) for r in rows])
        return dict(
            worst=float(m.min()),
            avg=float(m.mean()),
            passes=int((m >= (0.85 if t == "classification" else 0.8)).sum()),
            probe=float(np.mean([r[t]["behavior"] for r in rows])),
            pairs=float(np.mean([r["pairs"] for r in rows])),
            hard=min(r["hard"] for r in rows),
            useful=float(np.mean([r["useful"] for r in rows])),
        )

    cs = {key: vals(key, "classification") for key in stats[0] if key.startswith("c")}
    rs = {
        key: vals(key, "regression") for key in stats[0] if key.startswith("r") or key == "control"
    }
    b = rs["control"]
    c = max(
        cs, key=lambda key: (cs[key]["passes"], cs[key]["worst"], cs[key]["avg"], cs[key]["probe"])
    )

    def score(key):
        r = rs[key]
        return (
            r["passes"],
            r["hard"] > 0,
            r["probe"] >= b["probe"] - 0.005,
            r["avg"] + 0.4 * r["probe"] + 0.0007 * r["useful"] - 0.000055 * r["pairs"],
        )

    r = max(rs, key=score)
    d = min((k for k in rs if k != "control"), key=lambda k: (-rs[k]["passes"], rs[k]["pairs"]))
    classifier = "0" if c == "control" else c[1:]
    reg = "base" if r == "control" else r[1:]
    choices = dict(
        balanced=[classifier, reg],
        diversity=[classifier, d[1:]],
        paired=["0", reg],
        pilot=["0", "pilot"],
    )
    return dict(hashes=hashes, choices=choices, classification=cs, regression=rs)


def lock(root, *, build=False):
    stats = [
        json.loads((root / f"bank{j}/audit/stats.json").read_bytes()) for j in range(DEVELOPMENT)
    ]
    hashes = {p: digest(root / p) for p in ["reg.json", "clf.json"]}
    result = freeze(stats, hashes)
    path = root / "locked.json"
    if build and not path.exists():
        with path.open("x") as stream:
            json.dump(result, stream, indent=1)
    if json.loads(path.read_bytes()) != result:
        raise ValueError("changed confirmation choices")
    return result["choices"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(BLOCKS))
    args = p.parse_args()
    if args.block >= DEVELOPMENT:
        lock(args.out, build=True)
    checked(args.out / f"bank{args.block}", args.numeric, args.block, build=True)
