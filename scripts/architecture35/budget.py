"""An additional $50 screen. Prior ledgers remain read-only, including failed reservations."""

import fcntl
import hashlib
import json
import os
from contextlib import ExitStack
from datetime import UTC, datetime
from decimal import Decimal

PRIOR = Decimal("324.97814160")
HISTORY = {
    "issue367-paid-reservations.jsonl": (
        "065a5397edf4b9b197874f56a95dff12452ebfdcb8e1c40f31ae18c5412fdbe4"
    ),
    "graph-supply-cpu-reservations.jsonl": (
        "50b7779e69b08a2692da6201c32130774915c1da1c08d4024f8d70ea5a4cca70"
    ),
    "graph-supply-a100-reservations.jsonl": (
        "4ac0f659a9ab11a0e590012b2d471a4e66db756c2c6d8077befdb1e0650e063f"
    ),
}
LEDGER = "architecture35-reservations.jsonl"
TIMEOUTS = {"survey": 900, "train": 1650}
COST = Decimal("0.000747") + 4 * Decimal("0.0000131") + 24 * Decimal("0.00000222")


def resources(phase):
    return dict(
        gpu="A100-80GB",
        cpu=[4, 4],
        memory=[24576, 24576],
        timeout=TIMEOUTS[phase],
        startup_timeout=180,
        retries=0,
        scaledown_window=2,
        single_use_containers=True,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        block_network=True,
    )


def maximum(phase):
    limits = resources(phase)
    seconds = limits["timeout"] + limits["startup_timeout"] + limits["scaledown_window"] + 60
    total = COST * seconds + Decimal("0.32")
    if total >= 2:
        raise ValueError("single job cap exceeded")
    return total


def next_record(records, phase, packet):
    used = Decimal(0)
    for row in records:
        name = row["phase"]
        charge = maximum(name)
        used += charge
        if (
            row["resources"] != resources(name)
            or row["usd"] != str(charge)
            or row["screen_usd"] != str(used)
            or row["gross_usd"] != str(PRIOR + used)
        ):
            raise ValueError("inconsistent screen ledger")
    used += maximum(phase)
    if used > 50 or PRIOR + used > 375:
        raise ValueError("architecture screen cap exceeded")
    return dict(
        phase=phase,
        packet=packet,
        resources=resources(phase),
        usd=str(maximum(phase)),
        screen_usd=str(used),
        gross_usd=str(PRIOR + used),
        utc=datetime.now(UTC).isoformat(),
    )


def reserve(folder, phase, packet, *, dry=False):
    """Serialize submissions before app creation. Never reclaim a timed-out allocation."""
    with ExitStack() as stack:
        for name, digest in HISTORY.items():
            prior = folder / name
            if prior.is_symlink() or not prior.is_file():
                raise ValueError("missing prior reservation ledger")
            file = stack.enter_context(prior.open("rb"))
            fcntl.flock(file, fcntl.LOCK_SH)
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError("changed prior reservations")
        path = folder / LEDGER
        if path.is_symlink():
            raise ValueError("symlinked screen ledger")
        if dry and not path.exists():
            return next_record([], phase, packet)
        stream = stack.enter_context(path.open("r" if dry else "a+"))
        fcntl.flock(stream, fcntl.LOCK_SH if dry else fcntl.LOCK_EX)
        stream.seek(0)
        plan = next_record([json.loads(line) for line in stream], phase, packet)
        if not dry:
            stream.write(json.dumps(plan, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return plan
