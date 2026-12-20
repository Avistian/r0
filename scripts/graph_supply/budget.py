"""Gross reservations for the single-container CPU qualification."""

import fcntl
import json
import os
from datetime import UTC, datetime
from decimal import Decimal

LEDGER = "graph-supply-cpu-reservations.jsonl"
MAXIMUM = Decimal("250")


def resources(phase):
    durations = {"profile": 780, "delivery": 780, "sprint": 430, "pace": 380, "soak": 3640}
    if phase not in durations:
        raise ValueError("unrecognized CPU phase")
    return dict(
        cpu=(64, 64),
        memory=(131072, 131072),
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        retries=0,
        timeout=durations[phase],
        startup_timeout=180,
        scaledown_window=2,
        single_use_containers=True,
        block_network=True,
    )


def maximum_usd(phase):
    opts = resources(phase)
    seconds = opts["timeout"] + opts["startup_timeout"] + opts["scaledown_window"] + 60
    rate = Decimal("0.0000131") * opts["cpu"][1] + Decimal("0.00000222") * (
        opts["memory"][1] // 1024
    )
    return rate * seconds + Decimal("0.14")


def reserve(prior, phase, revision, digest):
    """Charge the full envelope even on interruption. Never mutate the training ledger."""
    cost = maximum_usd(phase)
    if prior.name == LEDGER:
        raise ValueError("use the pre-existing training reservation ledger")
    cpu = prior.resolve().with_name(LEDGER)
    with prior.open("r") as base, cpu.open("a+") as stream:
        fcntl.flock(base, fcntl.LOCK_SH)
        fcntl.flock(stream, fcntl.LOCK_EX)
        entries = [json.loads(line) for line in base]
        if not entries or entries[-1]["cumulative_limit_usd"] != int(MAXIMUM):
            raise ValueError("unrecognized prior cap")
        previous = Decimal(entries[-1]["reserved_total_usd"])
        stream.seek(0)
        used = Decimal(0)
        for line in stream:
            record = json.loads(line)
            if Decimal(record["usd"]) != maximum_usd(record["phase"]):
                raise ValueError("unrecognized prior CPU reservation")
            used += Decimal(record["usd"])
        total = previous + used + cost
        if not previous.is_finite() or previous < 0 or total > MAXIMUM:
            raise ValueError("gross reservation cap exceeded")
        record = dict(
            utc=datetime.now(UTC).isoformat(),
            phase=phase,
            revision=revision,
            payload_sha256=digest,
            prior_usd=str(previous),
            usd=str(cost),
            gross_usd=str(total),
            resources=resources(phase),
        )
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        return record
