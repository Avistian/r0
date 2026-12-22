"""Bind short checks to the exact closed rehearsal and book them on the same ledger."""

import hashlib
import json
from decimal import Decimal

from rehearsal import budget

from . import policy

# Closed control reservation prefix. Short checks can only append after this entry.
CONTROL = "eaaeda3b639112692b4fce87623f96e4a760330c37199465d3220dacb3b4408d"


def control_bytes(raw):
    """Return a reproducible view for the original report, including failed attempts."""
    rows = []
    after = False
    for line in raw.splitlines(keepends=True):
        packet = json.loads(line)["packet"]
        if packet.get("kind") == policy.KIND:
            if packet["control"] != CONTROL:
                raise ValueError("check belongs to another control")
            after = True
        elif after:
            raise ValueError("control after a check")
        else:
            rows.append(line)
    prefix = b"".join(rows)
    if not rows or hashlib.sha256(prefix).hexdigest() != CONTROL:
        raise ValueError("unexpected control reservations")
    return prefix


def history(raw):
    """Check all debits, including failed checks, before separating evidence."""
    prefix = control_bytes(raw)
    total = Decimal(0)
    names = set()
    checks = {}
    for line in raw.splitlines(keepends=True):
        row = json.loads(line)
        p = row["packet"]
        if (
            not line.endswith(b"\n")
            or p["job"] in names
            or row != budget.record(p, total, row["utc"])
            or Decimal(row["reserved_usd"]) > budget.LIMIT
        ):
            raise ValueError("inconsistent diagnostic history")
        total += Decimal(row["usd"])
        names.add(p["job"])
        if p.get("kind") == policy.KIND:
            checks[p["job"]] = row
    return prefix, checks


def reserve(ledgers, root, packet):
    if budget.RISING:
        raise ValueError("short checks use the control arm only")
    policy.validate(packet)
    raw = (ledgers / budget.LEDGER).read_bytes()
    prefix, _checks = history(raw)
    if packet["control"] != CONTROL:
        raise ValueError("wrong control")
    last = json.loads(prefix.splitlines()[-1])
    p = last["packet"]
    path = root / p["job"]
    result = path / "result.json"
    if (
        p["stage"] != "C"
        or p["cursor"] + p["tables"] != 2400
        or not result.is_file()
        or json.loads(result.read_bytes())["exit_code"] != 0
        or json.loads((path / "reservation.json").read_bytes()) != last
    ):
        raise ValueError("control has not completed")
    return budget.reserve(ledgers, packet, expected_ledger=hashlib.sha256(raw).hexdigest())
