"""Matched typed-binary replay. No changes to the scheduler or to the price forecast.

Uniform sample of eligible bundles, never chosen by runtime, class counts or outcome.
Keep the original address grants for this paired sensitivity. The experimental arm
can extend that ledger, and must publish any additional grants and all refusals.
"""

import gzip
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from graph_supply import graph, variable
from graph_supply_audit import later, report, soak
from height_cost import check


def choose(series):
    candidates = []
    for gid, g in enumerate(series.groups):
        c = series.cases[series.index(gid)]
        for batch in variable.bundles(g, role=c.role, size=4):
            if len(batch.slots) < 2:
                continue
            key = json.dumps([367915, c.seed, gid, *batch.slots]).encode()
            candidates.append((hashlib.sha256(key).hexdigest(), gid, batch))
    check(len(candidates) >= 48, "insufficient eligible bundles")
    return sorted(candidates)[:48]


def footprint(example):
    h = hashlib.sha256()
    for part in (example.values, example.support, example.labels):
        h.update(part.tobytes())
    return h.hexdigest()


def evaluate(variant, source, gid, batch, ledger, comparison, send):
    rows = []

    def record(row):
        send(dict(event="attempt", variant=variant, gid=gid, **row))
        rows.append(row)

    bundles = [batch] if variant == "four" else [replace(batch, slots=(s,)) for s in batch.slots]
    before = time.monotonic()
    cpu = time.process_time()
    samples = []
    for group in bundles:
        samples.extend(
            variable.make(
                group,
                count=source.count,
                offset=source.offset,
                emit=record,
                role=source.role,
                overflow=ledger.grant,
            )
        )
    elapsed = time.monotonic() - before
    used = time.process_time() - cpu
    success = [r for r in rows if r["status"] == "accepted"]
    rejected = [r for r in rows if r["status"] == "refused"]
    check(
        len(rows) == len(success) + len(rejected) and all(r.get("reason") for r in rejected),
        "hidden rejection",
    )
    check(
        tuple(r["slot"] for r in success) == batch.slots and len(samples) == len(success),
        "unfilled slot",
    )
    check(
        all(
            r["balance"] == r["selected"] == source.role(r["slot"])[2]
            and r["oob"] == "accepted"
            and r["fit_rows"] <= 4096
            for r in success
        ),
        "changed acceptance",
    )
    if variant == "fresh":
        for slot in batch.slots:
            history = [r for r in rows if r["slot"] == slot]
            prior = comparison[gid, slot]
            check(len(history) == len(prior), "different attempt count")
            for x, y in zip(history, prior, strict=True):
                for field in (
                    "address",
                    "attempt",
                    "status",
                    "reason",
                    "pvalue",
                    "min_class",
                    "fit_rows",
                    "selected",
                    "oob",
                ):
                    check(x.get(field) == y.get(field), f"changed control {field}")
    fingerprints = {r["address"]: footprint(s) for r, s in zip(success, samples, strict=True)}
    check(len(set(fingerprints.values())) == len(success), "duplicated input")
    reused = [r for r in success if "origin" in r]
    check(all(1 <= r["part"] <= 3 for r in reused), "too many graph continuations")
    tally = Counter(r.get("origin", r["address"]) for r in success)
    check(max(tally.values()) <= 4 and len(tally) + len(reused) == len(success), "draw accounting")
    return (
        dict(
            variant=variant,
            rows=batch.rows,
            width=batch.width,
            tag=success[0]["selected"],
            tables=len(success),
            fits=len(tally),
            disjoint=len(reused),
            refused=len(rejected),
            continuation_refused=sum("origin" in r for r in rejected),
            worker_cpu_s=used,
            wall_s=elapsed,
        ),
        fingerprints,
        {r["address"] for r in reused},
    )


def run(upstream, layout, audit, stage, folder, out):
    graph.install(upstream)
    series, _ = later.selected(layout, audit, stage, "initial", 3, balanced=True)
    reference = folder / "supply.jsonl.gz"
    comparison = defaultdict(list)
    grants = []
    for r in soak.stream(reference):
        if r["section"] == "grant":
            grants.append(r)
        if r["section"] == "attempt":
            comparison[r["gid"], r["slot"]].append(r)
    trials = choose(series)
    out.mkdir()
    outcomes = []
    with gzip.open(out / "replay.jsonl.gz", "xt", compresslevel=1) as stream:

        def send(r):
            print(json.dumps(r, allow_nan=False), file=stream)

        def grant(r):
            send(dict(event="grant", **r))

        banks = {
            "fresh": series.ledgers(None, grants, True),
            "four": series.ledgers(grant, grants, False),
        }
        for i, (tag, gid, batch) in enumerate(trials):
            index = series.index(gid)
            source = series.cases[index]
            variants = ("fresh", "four") if i % 2 == 0 else ("four", "fresh")
            sample = {}
            for arm in variants:
                entry, marks, siblings = evaluate(
                    arm, source, gid, batch, banks[arm][index], comparison, send
                )
                sample[arm] = (marks, siblings)
                outcomes.append(dict(number=i, seed=source.seed, gid=gid, selection=tag, **entry))
            a = sample["fresh"][0]
            b, used = sample["four"]
            check(
                not sample["fresh"][1] and any(k in a for k in b if k not in used), "missing anchor"
            )
            check(
                all(a[k] == v for k, v in b.items() if k in a and k not in used),
                "changed fresh table",
            )
            print(
                "pair",
                i + 1,
                "tables",
                sum(x["tables"] for x in outcomes if x["variant"] == "four"),
                "cpu_s",
                round(sum(x["worker_cpu_s"] for x in outcomes), 2),
                flush=True,
            )
    report._write(out, "draw-pairs-" + stage.lower(), outcomes)
    for arm in ("fresh", "four"):
        print(
            arm,
            {
                key: sum(x[key] for x in outcomes if x["variant"] == arm)
                for key in (
                    "tables",
                    "fits",
                    "disjoint",
                    "refused",
                    "continuation_refused",
                    "worker_cpu_s",
                    "wall_s",
                )
            },
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), sys.argv[4], *map(Path, sys.argv[5:]))
