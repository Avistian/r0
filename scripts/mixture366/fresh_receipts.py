"""Reconcile CPU packing against the assigned audit and both reader event streams."""

import csv
import hashlib
import json
import sys
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair(y, root, first):
    folder = root / f"ready{first}"
    receipt = load(folder / "published.json")
    path = folder / "ready" / "schedule.json"
    manifest = load(path)
    reader = root / f"read{first}"
    outcome = load(reader / "result.json")
    assert receipt["schedule"] == outcome["schedule"] == sha(path)
    assert receipt["first"] == manifest["first"] == first
    assert receipt["recipe"] == outcome["recipe"] == manifest["recipe"]
    assert receipt["occupied"] == sum(r["size"] for r in manifest["tasks"]) + path.stat().st_size
    assert receipt["occupied"] <= receipt["cap"] == 600 * 2**20
    ids = []
    for j in (first, first + 1):
        audit = y / "audit" / str(j)
        policy = load(audit / "decisions.json")["original"]
        assert policy["recipe"] == manifest["recipe"]
        addresses = set(policy["addresses"])
        ids.extend(
            r["identity"] for r in lines(audit / "candidate.jsonl") if r["address"] in addresses
        )
    assert len(set(ids)) == len(ids) == 2016
    assert [r["identity"] for r in manifest["tasks"]] == ids
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == outcome["sequence"]
    seen = []
    widths = []
    fingerprints = []
    for i, (start, stop) in enumerate(((0, 1000), (1000, 2016))):
        events = reader / str(i) / "events.jsonl"
        fingerprints.append(sha(events))
        log = lines(events)
        if i:
            assert log[0]["event"] == "restored"
            assert (log[0]["cursor"], log[0]["workers"]) == (1000, 2)
        delivered = [r for r in log if r["event"] == "delivered"]
        assert [r["episode_id"] for r in delivered] == ids[start : stop + (0 if i else 8)]
        assert all((r["rows"], r["context"], r["targets"]) == (1024, 614, 410) for r in delivered)
        widths.extend(r["features"] for r in delivered[: stop - start])
        consumed = [r for r in log if r["event"] == "consumed"]
        assert [r["exposure"] for r in consumed] == list(range(start, stop))
        assert all(r["targets"] == 410 for r in consumed)
        seen.extend(r["key"] for r in consumed)
    assert seen == ids
    assert outcome["targets"] == 410 * len(ids)
    assert (min(widths), max(widths)) == (outcome["min_width"], outcome["max_width"])
    return ids, dict(
        first=first,
        bytes=receipt["occupied"],
        seconds=receipt["seconds"],
        min_width=min(widths),
        max_width=max(widths),
        packed=len(seen),
        targets=outcome["targets"],
        schedule=sha(path),
        sequence=outcome["sequence"],
        initial_events=fingerprints[0],
        resumed_events=fingerprints[1],
    )


def run(y, root, out):
    all_ids = set()
    rows = []
    for first in range(70, 86, 2):
        ids, r = pair(y, root, first)
        assert not all_ids.intersection(ids)
        all_ids.update(ids)
        rows.append(r)
    with out.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    run(*map(Path, sys.argv[1:]))
