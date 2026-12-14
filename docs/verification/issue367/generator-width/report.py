"""Reconcile each catalog request with one retained worker result."""

import csv
import hashlib
import json
import sys
from pathlib import Path

from measure import cases


def receipts(source):
    if (source / "raw").is_dir():
        for file in sorted((source / "raw").glob("*.jsonl")):
            for line in file.read_text().splitlines():
                yield json.loads(line)
    else:
        for file in sorted(source.glob("*.json")):
            yield json.loads(file.read_bytes())


def observation(r):
    status = r["status"]
    if status == "COMPLETED":
        shape = [r["rows"], r["features"]]
        if r["actual_shape"] != shape or r["array_hashes"]["inputs"]["shape"] != shape:
            raise ValueError("unexpected actual shape")
        if not r["training_eligible"]:
            status = "INELIGIBLE"
    elif status == "REFUSED" and not r.get("error"):
        raise ValueError("lost refusal")
    return dict(
        status=status,
        table_s=r.get("stage_seconds", {}).get("generation_validation", ""),
        process_s=r["process_seconds"],
        peak_rss_bytes=r["peak_rss_bytes"],
        error=r.get("error", ""),
    )


def write_csv(path, rows):
    with path.open("x") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(source, out):
    tables = {}
    shards = [""]
    for case, r in zip(cases(), receipts(source), strict=True):
        if any(r[k] != v for k, v in case.items()):
            raise ValueError(f"mismatched receipt for {case}")
        line = json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        if len(shards[-1]) + len(line) > 19000:
            shards.append("")
        shards[-1] += line
        table = tables.setdefault((r["rows"], r["features"]), {})
        family = r["family"]
        row = table.setdefault(family, {"family": family})
        row.update({r["limits"] + "_" + k: v for k, v in observation(r).items()})

    out.mkdir()
    raw = out / "raw"
    raw.mkdir()
    for i, contents in enumerate(shards):
        (raw / f"{i:03}.jsonl").write_text(contents)
    summary = []
    for (n, f), table in tables.items():
        write_csv(out / f"{n}x{f}.csv", list(table.values()))
        for mode in ("default", "production"):
            status = {name: row[mode + "_status"] for name, row in table.items()}
            admitted = [
                name.split("/")[0].removeprefix("fitted-")
                for name, value in status.items()
                if value == "COMPLETED"
            ]
            refused = list(status.values()).count("REFUSED")
            summary.append(
                dict(
                    rows=n,
                    features=f,
                    limits=mode,
                    admitted=len(admitted),
                    refused=refused,
                    other=len(table) - len(admitted) - refused,
                    groups=len(set(admitted)),
                    **{
                        g: admitted.count(g)
                        for g in ("analytic", "causal", "graph", "network", "tree")
                    },
                )
            )
    write_csv(out / "summary.csv", summary)
    with (out / "SHA256SUMS").open("x") as manifest:
        for file in sorted(out.rglob("*")):
            if file.is_file() and file.name != "SHA256SUMS":
                print(
                    hashlib.sha256(file.read_bytes()).hexdigest(),
                    file.relative_to(out),
                    sep="  ",
                    file=manifest,
                )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
