"""Audit already saved CPU trajectories. No optimizer or generator runs here."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from check_refills import need
from graph_supply import stage_checkpoint
from graph_supply_audit.contexts import digest
from refill import write
from short_chain import COUNT, SIZE, SPLIT, checked
from verify_online import inventory


def run(inputs, root, out):
    series, _, tape = checked(inputs)
    raw = (root / "events.jsonl").read_bytes()
    log = list(map(json.loads, raw.splitlines()))
    saves = [i for i, r in enumerate(log) if r["section"] == "saved"]
    (restore,) = [i for i, r in enumerate(log) if r["section"] == "restored"]
    start, half, end, final = saves
    middle, total = SPLIT * SIZE, COUNT * SIZE
    need([log[i]["cursor"] for i in saves] == [0, middle, total, total], "wrong saves")
    need(
        restore == end + 1 and log[restore]["cursor"] == middle and log[restore]["previous"],
        "wrong restart",
    )
    need(log[half + 1 : end] == log[restore + 1 : final], "different updates or validations")
    need(final == len(log) - 1 and start == 2, "unexpected history")
    first = log[start + 1 : end]
    suffix = [r for r in log[restore + 1 : final] if r["section"] == "update"]
    need(sum(r["count"] for r in suffix) == total - middle, "missing repeated inputs")
    original = [r for r in first if r["section"] == "update"]
    need(sum(r["count"] for r in original) == total, "missing original inputs")
    need(len(original) == len(tape.order), "group count")
    pairs = []
    for name, i in (("stage-1.pt", half), ("intact-final.pt", end), ("stage-0.pt", final)):
        path = root / name
        need(digest(path) == log[i]["sha256"], "changed checkpoint bytes")
        data = torch.load(path, map_location="cpu", weights_only=True)
        record = data["journal"]
        prefix = b"".join(raw.splitlines(keepends=True)[:i])
        need(
            record["bytes"] == len(prefix)
            and record["sha256"] == hashlib.sha256(prefix).hexdigest(),
            "changed checkpoint journal",
        )
        need(data["cursor"] == record["prepared_tables"] == log[i]["cursor"], "cursor mismatch")
        pairs.append(data)
    parent, intact, resumed = pairs
    need(parent["identity"] == intact["identity"] == resumed["identity"], "different training plan")
    need(intact["step"] == resumed["step"], "changed optimizer clock")
    torch.testing.assert_close(intact["heads"], resumed["heads"], rtol=0, atol=0)
    trained = stage_checkpoint.replay_inputs(root, series, inventory=list(inventory(series)))
    need(
        tape.order == trained.order
        and all(tape.expected(g) == trained.expected(g) for g in tape.order),
        "wrong group order or values",
    )
    need(
        all(a.grants == b.grants for a, b in zip(tape.windows, trained.windows, strict=True)),
        "wrong ledger",
    )
    rows = []
    for key in ("classification", "regression"):
        head = key == "classification"
        scores = [
            r["scores"] for r in log if r["section"] == "validation" and r["classification"] == head
        ]
        need(len(scores) == 3 and scores[1] == scores[2], "wrong validation")
        state = resumed["heads"][key]
        need(
            state["tables"]
            == state["validated_tables"]
            == sum(r["count"] for r in original if r["classification"] == head),
            "wrong table count",
        )
        rows.append(
            dict(
                head=key,
                tables=state["tables"],
                updates=state["step"],
                repeated=sum(r["count"] for r in suffix if r["classification"] == head),
                replay_steps=sum(r["stepped"] for r in suffix if r["classification"] == head),
                initial=scores[0]["exp_negative_loss"],
                final=scores[1]["exp_negative_loss"],
                state_equal=True,
                events_equal=True,
                groups=len(tape.order),
                grants=len(tape.grants),
                input_sha256=digest(inputs / "events.jsonl"),
                journal_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    out.mkdir()
    write(out / "saved-pair.csv", rows)
    print("Verified", total, "inputs,", total - middle, "restored,", len(suffix), "repeated groups")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
