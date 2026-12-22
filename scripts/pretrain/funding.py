"""An empty main ledger has no spend authority. Every submitted call books its maximum."""

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from functools import partial

from rehearsal import budget

from . import plan

LIMIT = Decimal("1250")
LEDGER = "pretrain-91-7-2-reservations.jsonl"
PRIOR = Decimal("608.98769380")
SEALED = {
    **budget.SEALED,
    "rehearsal-1m": budget.PREVIOUS_SEAL,
    "rehearsal-rising": budget.STOPPED_SEAL,
    "rehearsal-rising-v2": budget.STOPPED_V2_SEAL,
    "rehearsal-rising-v3": budget.STOPPED_V3_SEAL,
    "rehearsal-rising-v4": "d6403d598a3c95efa4ab8b5df296218bd77bc8d4612aea4e4758f10c0e725fad",
}
record = partial(budget.record, prior=PRIOR)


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
    return total, packet["revision"], packet["source"]


@dataclass(frozen=True)
class History:
    digest: str
    total: Decimal
    rows: tuple
    campaign: tuple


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
    for line in raw.splitlines(keepends=True):
        row = json.loads(line)
        p = row["packet"]
        if identity(p) != key:
            raise ValueError("training campaign or source changed")
        if (
            not line.endswith(b"\n")
            or p["job"] in jobs
            or record(p, total, row["utc"]) != row
            or Decimal(row["reserved_usd"]) > LIMIT
        ):
            raise ValueError("inconsistent main ledger")
        jobs.add(p["job"])
        total += Decimal(row["usd"])
        rows.append(row)
    return History(hashlib.sha256(raw).hexdigest(), total, tuple(rows), key)


def check(packet, current, cap):
    if identity(packet) != current.campaign:
        raise ValueError("training campaign changed before booking")
    cost = budget.maximum(packet["cores"], packet["timeout"])
    if not cap.is_finite() or not (current.total + cost <= cap <= LIMIT):
        raise ValueError("insufficient or unapproved main cap")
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
