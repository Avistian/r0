"""Separate $50 limits for the small screen and the longer medium-width experiment."""

import fcntl
import hashlib
import json
import os
from collections import Counter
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
SMALL_SHA = "afbc0e1ca23ab1cb5d2fb355c72a50f3baf10ad01da15bb18d9d8a6c837083a1"
MEDIUM_PRIOR = Decimal("364.96679448")
PARENT_COUNT = 13
PARENT_LEDGER = "d3e8dc4333b4411ade235a262110168433f7432fdacf3935db06bb245178a228"
LIMIT = Decimal(50)
TIMEOUTS = {"survey": 900, "train": 1650}
COST = Decimal("0.000747") + 4 * Decimal("0.0000131") + 24 * Decimal("0.00000222")


def ledger(profile):
    return "architecture35-medium-reservations.jsonl" if profile == "medium" else LEDGER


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


def pairing(records, phase, packet):
    """Keep the six-cell funding calculation current while holding the ledger lock."""
    booked = [r["packet"] for r in records if r["phase"] == "train"]
    if phase == "survey":
        if booked:
            raise ValueError("cannot replace the survey after training starts")
        return
    surveys = [r for r in records if r["phase"] == "survey"]
    if (
        not surveys
        or not packet.get("survey")
        or packet.get("funded_by") != surveys[-1]["utc"]
        or any(
            p["survey"] != packet["survey"] or p["funded_by"] != packet["funded_by"] for p in booked
        )
    ):
        raise ValueError("missing, stale or inconsistent survey funding")


def protect(records, packet, remaining):
    """Do not spend the outstanding pairs' allocation on excess retries for one model."""
    from . import continuation

    planned = packet.get("funding", {})
    if set(planned) != {arm for arm, _ in continuation.PARENTS} or any(
        type(n) is not int or n < 1 for n in planned.values()
    ):
        raise ValueError("incomplete paired funding")
    counts = Counter()
    for entry in [*(r["packet"] for r in records if r["phase"] == "train"), packet]:
        recipe = entry["recipe"]
        cell = (recipe["arm"], recipe["seed"])
        if cell not in continuation.PARENTS or entry.get("funding") != planned:
            raise ValueError("inconsistent paired funding")
        counts[cell] += 1
    outstanding = sum(
        max(0, planned[arm] - counts[arm, seed]) for arm, seed in continuation.PARENTS
    )
    if outstanding * maximum("train") > remaining:
        raise ValueError("insufficient remaining funds for the paired runs")


def next_record(records, phase, packet):
    medium = packet.get("profile") == "medium"
    if packet.get("extend"):
        prefix = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records[:PARENT_COUNT])
        if (
            not medium
            or hashlib.sha256(prefix.encode()).hexdigest() != PARENT_LEDGER
            or any(not r["packet"].get("extend") for r in records[PARENT_COUNT:])
        ):
            raise ValueError("unapproved continuation ledger")
    elif any(r["packet"].get("extend") for r in records):
        raise ValueError("the parent experiment is sealed")
    prior = MEDIUM_PRIOR if medium else PRIOR
    used = Decimal(0)
    for row in records:
        name = row["phase"]
        charge = maximum(name)
        used += charge
        if (
            (row["packet"].get("profile") == "medium") != medium
            or row["resources"] != resources(name)
            or row["usd"] != str(charge)
            or row["screen_usd"] != str(used)
            or row["gross_usd"] != str(prior + used)
        ):
            raise ValueError("inconsistent screen ledger")
    used += maximum(phase)
    if used > LIMIT or prior + used > (MEDIUM_PRIOR + LIMIT if medium else Decimal(375)):
        raise ValueError("architecture screen cap exceeded")
    if packet.get("extend"):
        pairing(records[PARENT_COUNT:], phase, packet)
        if phase == "train":
            protect(records[PARENT_COUNT:], packet, LIMIT - used)
    return dict(
        phase=phase,
        packet=packet,
        resources=resources(phase),
        usd=str(maximum(phase)),
        screen_usd=str(used),
        gross_usd=str(prior + used),
        utc=datetime.now(UTC).isoformat(),
    )


def reserve(folder, phase, packet, *, dry=False):
    """Serialize submissions before app creation. Never reclaim a timed-out allocation."""
    with ExitStack() as stack:
        profile = packet.get("profile")
        history = HISTORY if profile != "medium" else {**HISTORY, LEDGER: SMALL_SHA}
        for name, digest in history.items():
            prior = folder / name
            if prior.is_symlink() or not prior.is_file():
                raise ValueError("missing prior reservation ledger")
            file = stack.enter_context(prior.open("rb"))
            fcntl.flock(file, fcntl.LOCK_SH)
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError("changed prior reservations")
        path = folder / ledger(profile)
        if path.is_symlink():
            raise ValueError("symlinked screen ledger")
        if dry and not path.exists():
            return next_record([], phase, packet)
        stream = stack.enter_context(path.open("r" if dry else "a+"))
        fcntl.flock(stream, fcntl.LOCK_SH if dry else fcntl.LOCK_EX)
        if not dry and profile != "medium" and (folder / ledger("medium")).exists():
            raise ValueError("the earlier ledger is sealed")
        stream.seek(0)
        plan = next_record([json.loads(line) for line in stream], phase, packet)
        if not dry:
            stream.write(json.dumps(plan, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return plan
