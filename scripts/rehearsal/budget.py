"""Lock the historical ledgers and book the entire one-shot reservation before submission."""

import fcntl
import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from decimal import Decimal

SEALED = {
    "issue367-paid": "065a5397edf4b9b197874f56a95dff12452ebfdcb8e1c40f31ae18c5412fdbe4",
    "graph-supply-cpu": "50b7779e69b08a2692da6201c32130774915c1da1c08d4024f8d70ea5a4cca70",
    "graph-supply-a100": "4ac0f659a9ab11a0e590012b2d471a4e66db756c2c6d8077befdb1e0650e063f",
    "architecture35": "afbc0e1ca23ab1cb5d2fb355c72a50f3baf10ad01da15bb18d9d8a6c837083a1",
    "architecture35-medium": "9f66b3872f71de3cb70dd96d6382a9c6a9c77c0bb6637fe76cd798d242df20fd",
}
PRIOR = Decimal("408.15299736")
LEDGER = "rehearsal-1m-reservations.jsonl"
LIMIT = Decimal(75)
RAM = 48
ARM = os.environ.get("R0_REHEARSAL_ARM", "control")
if ARM not in ("control", "rising"):
    raise ValueError("unapproved rehearsal arm")
RISING = ARM == "rising"

# Closed control and short checks. A separate ledger funds the rising curriculum.
PREVIOUS_SEAL = "d6d7007133bcbb6369aa8812f1f05d02230a44b1f2a6e6da883f7f13dfec3d80"
PREVIOUS_RESERVED = Decimal("67.68893956")
# Three rising schedules halted in stage A. Charge all six reservations
# in full. The new stage A must start with the original tensors.
STOPPED_SEAL = "c867c2adae44b35ed2c7eaf70e46df5b40f26c1df73e7226ce76e87b64218fe8"
STOPPED_V2_SEAL = "1f65648d8908d37a170e6f7995f0c2ea0c170494332a64964979b4fe9d697365"
STOPPED_V3_SEAL = "798c2f937ffa6e7f3efaf3cb5810cf8438624b3f337a3491b30ac59a30c226fe"
STOPPED_RESERVED = Decimal("18.05217992")
if RISING:
    SEALED["rehearsal-1m"] = PREVIOUS_SEAL
    SEALED["rehearsal-rising"] = STOPPED_SEAL
    SEALED["rehearsal-rising-v2"] = STOPPED_V2_SEAL
    SEALED["rehearsal-rising-v3"] = STOPPED_V3_SEAL
    if not 0 < PREVIOUS_RESERVED <= 75 or not 0 < STOPPED_RESERVED < 150:
        raise ValueError("invalid prior reservations")
    LEDGER = "rehearsal-rising-v4-reservations.jsonl"
    LIMIT = Decimal(150) - STOPPED_RESERVED
    PRIOR += PREVIOUS_RESERVED + STOPPED_RESERVED


def main_packet(packet):
    """Either marker must exclude a packet from the historical submission path."""
    return "campaign" in packet or packet.get("arm") == "pretrain"


def require_campaign(packet):
    """Only matching markers identify a main worker or its returned checkpoint."""
    if packet.get("arm") != "pretrain" or "campaign" not in packet or RISING:
        raise ValueError("unapproved campaign identity")
    return packet["campaign"]


def resources(cores, timeout):
    if (
        type(cores) is not int
        or type(timeout) is not int
        or not (8 <= cores <= 64 and 300 <= timeout <= 12_000)
    ):
        raise ValueError("invalid rehearsal resources")
    return dict(
        gpu="A100-80GB",
        cpu=[cores, cores],
        memory=[RAM * 1024, RAM * 1024],
        startup_timeout=180,
        timeout=timeout,
        retries=0,
        scaledown_window=2,
        single_use_containers=True,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        block_network=True,
    )


def rate(cores):
    return Decimal("0.000747") + cores * Decimal("0.0000131") + RAM * Decimal("0.00000222")


def maximum(cores, timeout):
    limits = resources(cores, timeout)
    wall = timeout + limits["startup_timeout"] + limits["scaledown_window"] + 60
    return wall * rate(cores) + Decimal("0.16")


def record(packet, total, utc, *, prior=None, price=maximum):
    args = packet["cores"], packet["timeout"]
    cost = price(*args)
    return dict(
        packet=packet,
        utc=utc,
        resources=resources(*args),
        usd=str(cost),
        reserved_usd=str(total + cost),
        gross_usd=str((PRIOR if prior is None else prior) + total + cost),
    )


def reserve(ledgers, packet, *, expected_ledger=None):
    if (
        packet.get("arm", "control") != ARM
        or RISING
        and ("kind" in packet or not packet["job"].startswith("rise-"))
    ):
        raise ValueError("reservation belongs to a different arm")
    return append_locked(
        ledgers,
        packet,
        sealed=SEALED,
        name=LEDGER,
        build=record,
        cap=LIMIT,
        expected_ledger=expected_ledger,
    )


@contextmanager
def locked_history(ledgers, sealed):
    """Keep earlier campaigns read-locked while checking or reserving against them."""
    with ExitStack() as stack:
        for key, digest in sealed.items():
            path = ledgers / (key + "-reservations.jsonl")
            if path.is_symlink() or not path.is_file():
                raise ValueError("missing or linked prior ledger")
            f = stack.enter_context(path.open("rb"))
            fcntl.flock(f, fcntl.LOCK_SH)
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("prior ledger changed")
        yield


def append_locked(ledgers, packet, *, sealed, name, build, cap, expected_ledger):
    """Recheck history under the write lock, then charge one maximum without refunds."""
    with locked_history(ledgers, sealed):
        path = ledgers / name
        if path.is_symlink():
            raise ValueError("unexpected ledger link")
        with path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            total = Decimal(0)
            f.seek(0)
            if expected_ledger is not None:
                if hashlib.sha256(f.read().encode()).hexdigest() != expected_ledger:
                    raise ValueError("reservation history changed before booking")
                f.seek(0)
            ids = set()
            for line in f:
                row = json.loads(line)
                if row != build(row["packet"], total, row["utc"]) or not line.endswith("\n"):
                    raise ValueError("inconsistent reservation ledger")
                total += Decimal(row["usd"])
                ids.add(row["packet"]["job"])
            if packet["job"] in ids:
                raise ValueError("duplicate attempt")
            new = build(packet, total, datetime.now(UTC).isoformat())
            if Decimal(new["reserved_usd"]) > cap:
                raise ValueError("reservation cap exceeded")
            f.write(json.dumps(new, sort_keys=True, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            return new
