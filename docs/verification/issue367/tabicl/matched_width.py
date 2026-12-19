"""Verify every wide request, including rejected proposals, before mixture selection."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import coverage_receipt as receipt
import coverage_width
import matched_bank as bank
import matched_table as table
from official_reference import no_network


def catalog(root):
    entries = []
    draws = {}
    counts = Counter()
    seen = set()
    for part in range(2):
        folder = root / "supplement" / f"wide-{part}-1"
        positions = coverage_width.positions(part)
        if {p.name for p in folder.iterdir()} != set(map(str, positions)):
            raise ValueError("unexpected set of wide inputs")
        for i in positions:
            location = folder / str(i)
            record, rows = receipt.intake(location)
            if (record["start"], record["stop"]) != (i, i + 2):
                raise ValueError("unexpected range of wide inputs")
            draws[str(i)] = record["sha256"]
            counts.update(record["outcomes"])
            for row in rows:
                req = row["request"]
                if (
                    req["task"] not in ("multiclass", "regression")
                    or req["band"] != 3
                    or not 65 <= row["active"] <= 192
                    or row["source_sha256"] in seen
                ):
                    raise ValueError("invalid or repeated supplemental task")
                seen.add(row["source_sha256"])
                entries.append((location, row, None))
    code = bank.code()
    for file in (Path(__file__), Path(coverage_width.__file__)):
        code[file.name] = table.sha(file.read_bytes())
    header = dict(
        arm="wide",
        inputs=draws,
        programs=code,
        proposals=counts,
        diagnostic_only=True,
        size=len(entries),
    )
    return header, entries


def inspect(root, folder):
    header, entries = catalog(root)
    (folder / "ready").mkdir(parents=True)
    records = []
    counts = Counter()
    hard = []
    with (folder / "items.jsonl").open("x") as f:
        print(json.dumps(header, sort_keys=True), file=f, flush=True)
        for i, entry in enumerate(entries, 1):
            location, row, _ = entry
            counts.update(receipt.inspect(location, row))
            if row["request"]["hard"]:
                hard.append(row["recheck"])
            record = bank.prepare(folder, "supplement", entry, {})
            print(json.dumps(record, sort_keys=True, allow_nan=False), file=f, flush=True)
            records.append(record)
            if i % 16 == 0 or i == len(entries):
                print(f"verified={i}/{len(entries)}", flush=True)
    info = bank.digest(folder, header, records)
    results = dict(
        diagnostic_only=True,
        split="synthetic supplement",
        requested=512,
        unfilled=512 - len(entries),
        draws_sha256=table.sha(json.dumps(header["inputs"], sort_keys=True).encode()),
        outcomes=header["proposals"],
        accepted=counts,
        eligible=info["eligible"],
        extra_difficulty_check=receipt.recheck(hard),
    )
    for name, value in (("receipt", info), ("audit", results)):
        with (folder / (name + ".json")).open("x") as f:
            print(json.dumps(value, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.addaudithook(no_network)
    inspect(args.root, args.out)
