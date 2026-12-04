"""Check retained inventory integrity; this does not verify semantic claims."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs/research/issue-28-30-semantic-coverage"


def inspect_coverage():
    summary = json.loads((BASE / "summary.json").read_text())
    originals = []
    for item in summary["original_inputs"]:
        path = ROOT / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"original inventory changed: {path}")
        originals.extend(json.loads(path.read_text()))
    rows = [
        row for path in sorted(BASE.glob("options-*.csv")) for row in csv.DictReader(path.open())
    ]
    scopes = {}
    for path in sorted(BASE.glob("scopes-*.json")):
        chunk = json.loads(path.read_text())
        if scopes.keys() & chunk.keys():
            raise ValueError("duplicate scope group")
        scopes.update(chunk)
    if len(rows) != 723 or len({row["id"] for row in rows}) != 723:
        raise ValueError("expected exactly 723 unique inventory records")
    if [
        {key: row[key] for key in original} for row, original in zip(rows, originals, strict=True)
    ] != originals:
        raise ValueError("original requirements or record ordering changed")
    if dict(Counter(row["status"] for row in rows)) != summary["counts"]:
        raise ValueError("summary status counts differ")
    if set(scopes) != {row["scope_group"] for row in rows}:
        raise ValueError("missing or unused scope group")
    if len(scopes) != summary["scope_groups"]:
        raise ValueError("scope count differs")
    required = ("verified_scope", "remaining", "next_owner", "source_fidelity")
    for row in rows:
        if row["status"] not in summary["semantics"]:
            raise ValueError("unknown status")
        scope = scopes[row["scope_group"]]
        if any(not scope.get(key) for key in required):
            raise ValueError(f"incomplete semantic qualification: {row['id']}")
        if scope["independent_final_acceptance"] != "PENDING":
            raise ValueError("scoped evidence must not imply whole-requirement acceptance")
    return rows, scopes, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", help="show a requirement with its exact scoped qualification")
    args = parser.parse_args()
    rows, scopes, summary = inspect_coverage()
    if args.id:
        matches = [row for row in rows if row["id"] == args.id]
        if not matches:
            parser.error(f"unknown inventory ID: {args.id}")
        row = matches[0]
        result = {**row, **scopes[row["scope_group"]]}
    else:
        result = {
            "integrity": "PASS",
            "records": len(rows),
            "counts": summary["counts"],
            "semantic_reverification": "NOT_PERFORMED_BY_THIS_CHECK",
            "whole_requirement_acceptance": "PENDING",
        }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
