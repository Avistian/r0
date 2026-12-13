"""Reconcile the 512 replay with the frozen 256 refusals and checkpoint events."""

import csv
import hashlib
import json
import sys
from pathlib import Path


def audit(old, replay, arm, first):
    name = f"check-{arm}-{first}"
    prior = json.loads((old / name / "check.json").read_bytes())
    folder = replay / name
    current = json.loads((folder / "check.json").read_bytes())
    record = current["record"]
    assert (record["arm"], record["first"]) == (arm, first)
    assert record["over256"] == (30 if arm == "history" else 0)
    assert record == dict(prior["record"], over256=record["over256"], packed=2016, refused=0)
    assert not current["refusals"]
    keys = []
    wide = []
    for i, size in enumerate((1000, 1016)):
        path = folder / str(i) / "events.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        if i:
            assert events[0]["event"] == "restored"
            assert (events[0]["cursor"], events[0]["workers"]) == (1000, 2)
        fetched = [e for e in events if e["event"] == "delivered"]
        consumed = [e for e in events if e["event"] == "consumed"]
        assert len(fetched) == size + (0 if i else 8)
        assert len(consumed) == size
        for item, event in zip(fetched[:size], consumed, strict=True):
            assert event["exposure"] == len(keys)
            assert event["targets"] == 410
            assert item["episode_id"] == event["key"] == event["task_id"]
            if item["features"] > 256:
                wide.append(dict(position=len(keys), identity=event["key"], width=item["features"]))
            keys.append(event["key"])
    assert len(set(keys)) == 2016
    assert hashlib.sha256(json.dumps(keys).encode()).hexdigest() == record["sequence"]
    assert len(wide) == record["over256"]
    assert wide == prior["refusals"]
    return record


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for this audit")
    old, replay = map(Path, sys.argv[1:])
    records = [
        audit(old, replay, arm, first)
        for arm in ("primary", "nine", "history")
        for first in range(48, 64, 2)
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
