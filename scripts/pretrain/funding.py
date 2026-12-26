"""An empty main ledger has no spend authority. Every submitted call books its maximum."""

import hashlib
import json
import os
from dataclasses import dataclass
from decimal import Decimal

from rehearsal import budget

from . import metered, plan

LIMIT = Decimal("1250")
METERED_LIMIT = Decimal("1500")
LEDGER = "pretrain-91-7-2-reservations.jsonl"
# The original metered pilot stopped above 72 GiB with no credited window.
# Only this exact prefix may fund a new source from the original initialization.
STOPPED_PILOT = "bdb7eb169003dcddb4e396a5db87e6fcdcc9e67a55f2ece892cf6214300c24b3"
PRIOR = Decimal("608.98769380")
SEALED = {
    **budget.SEALED,
    "rehearsal-1m": budget.PREVIOUS_SEAL,
    "rehearsal-rising": budget.STOPPED_SEAL,
    "rehearsal-rising-v2": budget.STOPPED_V2_SEAL,
    "rehearsal-rising-v3": budget.STOPPED_V3_SEAL,
    "rehearsal-rising-v4": "d6403d598a3c95efa4ab8b5df296218bd77bc8d4612aea4e4758f10c0e725fad",
}


def rate_card(packet):
    return metered.price if plan.metered(packet) else budget.maximum


def record(packet, total, utc):
    return budget.record(packet, total, utc, prior=PRIOR, price=rate_card(packet))


def identity(packet):
    selected = packet["campaign"]
    total = selected["total"]
    plan.allocation(total)
    if (
        packet["arm"] != "pretrain"
        or packet["cores"] != 64
        or selected["version"] != plan.VERSION
        or budget.RISING
    ):
        raise ValueError("unapproved training campaign")
    if "restart" in packet and (packet["restart"] != STOPPED_PILOT or not plan.metered(packet)):
        raise ValueError("unapproved pilot replacement")
    return total, packet["revision"], packet["source"], plan.metered(packet), packet.get("restart")


def limit(packet):
    return METERED_LIMIT if plan.metered(packet) else LIMIT


@dataclass(frozen=True)
class History:
    digest: str
    total: Decimal
    rows: tuple
    campaign: tuple
    stopped_weights: str | None = None


def history(ledgers, packet):
    key = identity(packet)
    total = Decimal(0)
    path = ledgers / LEDGER
    if path.is_symlink():
        raise ValueError("unexpected ledger link")
    with budget.locked_history(ledgers, SEALED):
        raw = path.read_bytes() if path.exists() else b""
    rows = []
    jobs = set()
    retired = None
    lines = raw.splitlines(keepends=True)
    if "restart" in packet:
        if not lines or hashlib.sha256(lines[0]).hexdigest() != STOPPED_PILOT:
            raise ValueError("missing or changed stopped pilot")
        retired = json.loads(lines[0])["packet"]
        if retired["campaign"] != packet["campaign"] or retired["source"] == packet["source"]:
            raise ValueError("invalid pilot replacement")
    for i, line in enumerate(lines):
        row = json.loads(line)
        p = row["packet"]
        stopped = i == 0 and retired is not None
        if not stopped and identity(p) != key:
            raise ValueError("training campaign or source changed")
        if (
            not line.endswith(b"\n")
            or p["job"] in jobs
            or record(p, total, row["utc"]) != row
            or Decimal(row["reserved_usd"]) > limit(p)
        ):
            raise ValueError("inconsistent main ledger")
        jobs.add(p["job"])
        total += Decimal(row["usd"])
        if not stopped:
            rows.append(row)
    weights = None if retired is None else retired["initial_weights"]
    return History(hashlib.sha256(raw).hexdigest(), total, tuple(rows), key, weights)


def check(packet, current, cap):
    if identity(packet) != current.campaign:
        raise ValueError("training campaign changed before booking")
    cost = rate_card(packet)(packet["cores"], packet["timeout"])
    if not cap.is_finite() or not (current.total + cost <= cap <= limit(packet)):
        raise ValueError("insufficient or unapproved main cap")
    if (
        current.stopped_weights is not None
        and not current.rows
        and (
            packet.get("initial_weights") != current.stopped_weights
            or packet.get("parents")
            or packet.get("approvals")
            or packet.get("previous_counts") is not None
            or packet.get("retry_of")
            or packet["job"] != "pretrain-45-0000-q2"
            or packet["stage"] != "A"
            or packet["cursor"] != 0
        )
    ):
        raise ValueError("replacement pilot must start from the original weights")
    if (
        packet["stage"] == "A"
        and packet["cursor"] == 0
        and (packet["windows"] != 1 or packet["tables"] != plan.PILOT or cost >= 2)
    ):
        raise ValueError("pilot must be a single 10k window below $2")


def reserve(ledgers, packet, current, cap):
    check(packet, current, cap)
    return budget.append_locked(
        ledgers,
        packet,
        sealed=SEALED,
        name=LEDGER,
        build=record,
        cap=cap,
        expected_ledger=current.digest,
    )


def confirm(ledgers, row):
    """Bind the single-use worker to the final, durably booked request."""
    packet = row["packet"]
    ledger = history(ledgers, packet)
    if not plan.metered(packet) or not ledger.rows or ledger.rows[-1] != row:
        raise ValueError("missing or different metered reservation")
    seal = hashlib.sha256(json.dumps(packet, sort_keys=True, allow_nan=False).encode()).hexdigest()
    # A provider lease handles container replay. This claim also survives a
    # client restart or two simultaneous dispatches with the same reservation.
    job = hashlib.sha256(packet["job"].encode()).hexdigest()
    with (ledgers / f".pretrain-issued-{job}").open("x") as claim:
        claim.write(seal + "\n")
        claim.flush()
        os.fsync(claim.fileno())
    fd = os.open(ledgers, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return seal
