"""Recheck each mechanism, filter and Equal-weight family at the current revision.

Use the original closed CPU packet only for a separate, cross-host comparison.
All new measurements are local fresh-process calls with the same worker count.
"""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from graph_supply import equal, graph, profile
from graph_supply.demand import ROWS
from graph_supply_audit import profile as audit
from height_cost import check, read, write

PREVIOUS = "equal-weight-512-fp32-v5"


def key(r):
    return r["index"], r["seed"], r["family"], r["classes"], r["width"], r["context"], r["rows"]


def checked(rows, version):
    expected = {key(asdict(r)) for i in range(2) for r in equal.census(i)}
    records = {key(r): r for r in rows}
    check(
        len(expected) == len(records) == len(rows) == 288 and records.keys() == expected,
        "wrong Equal-weight census",
    )
    summaries = audit.equal_weight(rows)
    check(
        len(summaries) == 144
        and all(r["attempts"] == 2 and not r["incomplete"] for r in summaries),
        "incomplete census",
    )
    for r in rows:
        check(
            r["version"] == version and r["wall"] > 0 and r["cpu"] >= 0 and r["peak_kib"] > 0,
            "invalid census identity",
        )
        if r["status"] == "refused":
            check(bool(r.get("reason")), "unexplained raw refusal")
        else:
            check(len(r["sha256"]) == 64 and bool(r["outcome"]), "missing raw identity")
            if r["outcome"] == "accepted":
                check(
                    r["fit_rows"] == 3072 and r["oob"] == "accepted" and 1 <= r["active"] <= 512,
                    "invalid admission",
                )
    return records, summaries


def changes(older, newer):
    def reason(r):
        return r["outcome"] if r["status"] == "ok" else r["reason"]

    rows = {}
    for address in sorted(older):
        a, b = older[address], newer[address]
        label = a["family"]
        totals = rows.setdefault(label, Counter())
        comparable = a["status"] == b["status"] == "ok"
        old = reason(a) == "accepted"
        new = reason(b) == "accepted"
        totals.update(
            attempts=1,
            both_generated=int(comparable),
            raw_changed=int(comparable and a["sha256"] != b["sha256"]),
            status_changed=int(a["status"] != b["status"]),
            dispositions_changed=int(reason(a) != reason(b)),
            previous=int(old),
            current=int(new),
            flips=int(old != new),
            previous_cpu_s=a["cpu"],
            current_cpu_s=b["cpu"],
            previous_wall_s=a["wall"],
            current_wall_s=b["wall"],
        )
    return [dict(family=family, **r) for family, r in sorted(rows.items())]


def matrix_check(rows):
    expected = set(profile.cases(("kernel", "filter", "graph"), 4))
    got = {(r["kind"], r["mechanism"], r["rows"], r["seed"], r["optimized"]) for r in rows}
    check(len(rows) == len(got) == 400 and got == expected, "wrong profile cases")
    for r in rows:
        check(
            r["version"] == graph.VERSION and r["peak_kib"] > 0 and r["wall"] > 0 and r["cpu"] >= 0,
            "wrong profile scope",
        )
        if r["status"] != "ok":
            check(r["status"] == "refused" and r["reason"], "unresolved profile")
    return audit.matrix(rows)


def compare(rows):
    expected = {(m, n, i) for m in (*graph.MECHANISMS, "default") for n in ROWS for i in range(4)}
    got = {(r["mechanism"], r["rows"], r["index"]) for r in rows}
    check(len(rows) == len(got) == 180 and got == expected, "wrong paired sample")
    for r in rows:
        i = r["index"]
        check(
            r["version"] == graph.VERSION
            and r["seed"] == 71000000 + i
            and r["width"] == 512
            and r["classes"] == (2, 0, 4)[i % 3]
            and r["categorical"] == 128 * i
            and r["fit_rows"] == min(3 * r["rows"] // 4, 4096),
            "wrong case",
        )
    summaries = audit.comparisons(rows)
    check(
        len(summaries) == 45
        and all(r["attempts"] == 4 and not r["incomplete"] and not r["failed"] for r in summaries),
        "failed comparisons",
    )
    return summaries


def run(previous, current, original, measurements, paired, receipts, out):
    inputs = []

    def load(name, path):
        with path.open("rb") as f:
            identity = hashlib.file_digest(f, "sha256").hexdigest()
        with path.open() as f:
            records = list(map(json.loads, f))
        inputs.append(dict(name=name, records=len(records), sha256=identity))
        return records

    remote = load("profile-v5", original)
    matches = [r for r in read(receipts, "packets") if r["phase"] == "profile"]
    check(
        len(matches) == 1 and matches[0]["measurements_sha256"] == inputs[-1]["sha256"],
        "different CPU record",
    )
    modal, _ = checked([r for r in remote if r["section"] == "equal"], PREVIOUS)
    old, _ = checked(load("local-v5", previous), PREVIOUS)
    new, times = checked(load("local-latest", current), equal.VERSION)
    matrix = matrix_check(load("current-profile", measurements))
    panel = compare(load("current-pairs", paired))
    out.mkdir(exist_ok=False)
    write(out, "recent-inputs", inputs)
    write(out, "recent-equal", times)
    write(out, "recent-changes", changes(old, new))
    write(out, "equal-hosts", changes(modal, old))
    write(out, "recent-times", matrix)
    write(out, "recent-comparison", panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("previous", "current", "original", "measurements", "paired", "receipts", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    run(**vars(parser.parse_args()))
