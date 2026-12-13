"""Reconcile recorded preparation costs without regenerating or timing the policies."""

import argparse
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import median

PIN = "0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3"
NINE = [9, 3, 3, 6, 264, 2, 4]
PAIRED = {"primary": [*NINE, "split"], "nine": NINE}
HISTORY = {"primary": [48, 15, 12, 24, 0, 5]}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def routing(o, j):
    d = o / f"balanced{j}"
    receipt = read(d / "receipt.json")
    route = receipt["route_s"]
    if (
        not 0 < route <= receipt["elapsed_s"]
        or hashlib.sha256((d / "probe.jsonl").read_bytes()).hexdigest() != receipt["records"]
    ):
        raise ValueError("invalid routing receipt")
    return route


def source_times(o, j, book):
    times = []
    for row in book:
        i = int(row["address"])
        prefix = (
            "wide"
            if 0 <= i - 600000 - 120 * j < 120
            else "shape"
            if 0 <= i - 650400 - 120 * j < 120
            else "bank"
        )
        info = read(o / f"{prefix}{j}/native/{i}.json")
        if (
            (info["index"], info["seed"], info["source"]) != (i, 3660000 + i, PIN)
            or not isfinite(info["seconds"])
            or info["seconds"] <= 0
        ):
            raise ValueError("unmatched upstream timer")
        times.append(info["seconds"])
    return times


def audit(o, j, paired):
    d = o / f"{'paired' if paired else 'history'}{j}"
    policies = PAIRED if paired else HISTORY
    if not (d / "done").exists() or read(d / "choices.json") != dict(
        policies=policies, unavailable=[]
    ):
        raise ValueError("incomplete or changed policy")
    stats = read(d / "stats.json")
    n = 1200 if paired else 2400
    proposals = None
    route = routing(o, j) if paired else 0
    result = []
    for key in policies:
        profile = stats[key]
        counts = profile["counts"]
        book = rows(d / f"{key}-delivery.csv")
        accepted = sum(r["accepted"] == "1" for r in book)
        delivered = sum(r["delivered"] == "1" for r in book)
        if (
            len(book) != n
            or len({int(r["address"]) for r in book}) != n
            or len({r["identity"] for r in book}) != n
            or any(
                r["accepted"] not in ("0", "1")
                or r["delivered"] not in ("0", "1")
                or r["delivered"] > r["accepted"]
                for r in book
            )
            or counts["attempts"] != n
            or counts["scored"] != n
            or counts["accepted"] != accepted
            or counts["delivered"] != delivered
            or delivered != 1008
        ):
            raise ValueError("unmatched proposal ledger")
        ids = {(r["address"], r["identity"], r["accepted"]) for r in book}
        if proposals is None:
            proposals = ids
            times = source_times(o, j, book)
        elif proposals != ids:
            raise ValueError("different paired proposals")
        worker = counts["worker_s"]
        if (
            not isfinite(worker)
            or worker < sum(times)
            or median(times) != profile["native_median_s"]
            or abs(delivered / worker - counts["delivered_per_worker_s"]) > 0.000051
        ):
            raise ValueError("inconsistent timing")
        for group in ("operation", "family", "shape"):
            parts = rows(d / f"{key}-{group}.csv")
            if (
                not parts
                or any(r["profile"] != key for r in parts)
                or any(
                    sum(int(r[field]) for r in parts) != counts[field]
                    for field in ("attempts", "accepted", "delivered")
                )
                or abs(sum(float(r["worker_s"]) for r in parts) - worker)
                > (len(parts) + 1) * 0.000051
            ):
                raise ValueError("inconsistent group totals")
        result.append(
            dict(
                policy=key if paired else "history",
                block=j,
                attempts=n,
                accepted=accepted,
                delivered=delivered,
                upstream_s=round(sum(times), 6),
                postprocess_s=round(worker - sum(times), 6),
                worker_s=worker,
                per_delivery_s=round(worker / delivered, 8),
                deliveries_per_worker_s=round(delivered / worker, 8),
                separate_route_s=round(route, 6) if paired else "",
                including_route_s=round(worker + route, 6),
                upstream_median_s=round(median(times), 6),
            )
        )
    if paired and dict(result[0], policy="nine") != result[1]:
        raise ValueError("paired timing mismatch")
    return result


def run(o, out):
    records = [
        row for j in range(48, 64) for paired in (True, False) for row in audit(o, j, paired)
    ]
    for name in ("primary", "nine", "history"):
        selected = [r for r in records if r["policy"] == name]
        totals = {
            k: round(sum(r[k] for r in selected), 6)
            for k in (
                "attempts",
                "accepted",
                "delivered",
                "upstream_s",
                "postprocess_s",
                "worker_s",
                "including_route_s",
            )
        }
        print(
            name, totals, "deliveries per worker-second", totals["delivered"] / totals["worker_s"]
        )
    with out.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
