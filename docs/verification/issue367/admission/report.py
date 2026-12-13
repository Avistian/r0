"""Reconcile raw Step 0b worker receipts into paired comparisons without dropping failures."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from base import ADDRESS, FAMILIES
from census import LIMITS, SIZES, cases

GROUPS = ("analytic", "causal", "graph", "network", "tree")


def write(path, items):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def expected():
    for item in cases():
        yield "catalog", item
    for kind in ("base", "component"):
        for rows, width in SIZES:
            for family in FAMILIES[int(kind == "component") :]:
                for k, limits in enumerate(LIMITS):
                    yield (
                        kind,
                        dict(
                            family=family,
                            rows=rows,
                            features=width,
                            limits=limits,
                            seed=3660000 + ADDRESS if kind == "base" else 367,
                            rss_bytes=(2 + k * 2) * 2**30,
                        ),
                    )


def read_records(root):
    if (root / "raw").is_dir():
        for path in sorted((root / "raw").glob("*.jsonl")):
            for line in path.read_text().splitlines():
                yield json.loads(line)
    else:
        for kind in ("catalog", "base", "component"):
            for path in sorted((root / kind).glob("*.json")):
                yield {"probe": kind, **json.loads(path.read_bytes())}


def verify(kind, spec, r):
    if kind != r["probe"] or any(r.get(k) != v for k, v in spec.items()):
        raise ValueError(f"unmatched case {kind} {spec}")
    if (
        not math.isfinite(r["process_seconds"])
        or r["process_seconds"] <= 0
        or r["peak_rss_bytes"] <= 0
    ):
        raise ValueError("missing timing or RSS")
    status = r["status"]
    if status == "COMPLETED":
        n, f = r["actual_shape"]
        if n != r["rows"] or not 1 <= f <= r["features"] or r["peak_rss_bytes"] > r["rss_bytes"]:
            raise ValueError("inconsistent completed case")
        if kind == "catalog":
            if r["array_hashes"]["inputs"]["shape"] != [n, f]:
                raise ValueError("input shape mismatch")
            if not r["training_eligible"]:
                return "INELIGIBLE"
        if f != r["features"]:
            return "NARROW"
        return "COMPONENT_ONLY" if kind == "component" else "ADMITTED"
    if status not in {"TIMEOUT", "RSS_LIMIT", "REFUSED", "ERROR", "FAILED"}:
        raise ValueError("unknown worker outcome")
    if status == "REFUSED" and not r.get("error"):
        raise ValueError("lost refusal")
    return status


def capture(raw, items):
    raw.mkdir()
    part = 0
    batch = ""
    for item in items:
        line = json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        if len((batch + line).encode()) > 18000:
            (raw / f"{part:03}.jsonl").write_text(batch)
            batch = ""
            part += 1
        batch += line
    (raw / f"{part:03}.jsonl").write_text(batch)


def run(root, out):
    evidence = list(read_records(root))
    results = {}
    for (kind, spec), r in zip(expected(), evidence, strict=True):
        status = verify(kind, spec, r)
        key = kind, r["rows"], r["features"], r["family"]
        row = results.setdefault(
            key, dict(probe=kind, family=r["family"], rows=r["rows"], features=r["features"])
        )
        mode = r["limits"]
        if mode + "_status" in row:
            raise ValueError("duplicate observation")
        generation = r.get("stage_seconds", {}).get("generation_validation", r.get("seconds", ""))
        row.update(
            {
                mode + "_" + k: v
                for k, v in dict(
                    status=status,
                    active=r.get("actual_shape", ["", ""])[1],
                    table_s=generation,
                    process_s=r["process_seconds"],
                    peak_rss_bytes=r["peak_rss_bytes"],
                    error=r.get("error", ""),
                ).items()
            }
        )
    if len(results) != 378:
        raise ValueError("incomplete matrix")
    out.mkdir()
    capture(out / "raw", evidence)
    summary = []
    for n, f in SIZES:
        batch = [v for (_, rows, width, _), v in results.items() if (rows, width) == (n, f)]
        if len(batch) != 63:
            raise ValueError("incomplete size")
        write(out / f"{n}x{f}.csv", batch)
        for mode in LIMITS:
            rows = [r for r in batch if r["probe"] == "catalog"]
            admitted = [r for r in rows if r[mode + "_status"] == "ADMITTED"]
            groups = {r["family"].split("/")[0].removeprefix("fitted-") for r in admitted}
            if not groups.issubset(GROUPS):
                raise ValueError("unrecognized group")
            summary.append(
                dict(
                    rows=n,
                    features=f,
                    limits=mode,
                    admitted=len(admitted),
                    refused=sum(r[mode + "_status"] == "REFUSED" for r in rows),
                    other=sum(r[mode + "_status"] not in ("ADMITTED", "REFUSED") for r in rows),
                    groups=len(groups),
                    **{
                        g: sum(
                            r["family"].split("/")[0].removeprefix("fitted-") == g for r in admitted
                        )
                        for g in GROUPS
                    },
                )
            )
    write(out / "summary.csv", summary)
    with (out / "SHA256SUMS").open("x") as stream:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                print(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    path.relative_to(out),
                    sep="  ",
                    file=stream,
                )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
