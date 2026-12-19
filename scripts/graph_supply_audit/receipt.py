"""Cross-check a local CPU receipt against the committed packet without API access."""

import hashlib
import json
import re
import subprocess
from collections import Counter
from decimal import Decimal

from graph_supply import budget
from graph_supply.modal_cpu import PAYLOAD, ROOT


def environment(phase, limits, host):
    locked = json.loads(json.dumps(budget.resources(phase)))
    if json.loads(json.dumps(limits)) != locked:
        raise ValueError("unexpected container resources")
    if (
        host["cuda"] is not None
        or not host["torch"].endswith("+cpu")
        or host["threads"] != 1
        or host["affinity"] != 64
        or not host["pools"]
        or any(n != 1 for _, n in host["pools"])
    ):
        raise ValueError("unexpected CPU, accelerator or thread count")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def packet(root, phase, policy, payload, *, expected_exit=0):
    def metadata(name):
        return json.loads((root / (name + ".json")).read_text())

    reservation = metadata("reservation")
    result = metadata("result")
    revision = result["revision"]
    if (
        expected_exit not in (0, 1)
        or result["exit_code"] != expected_exit
        or result["seconds"] <= 0
        or result["app"] != metadata("app")["id"]
        or result["call"] != metadata("call")["id"]
        or reservation["revision"] != revision
        or not re.fullmatch("[0-9a-f]{40}", revision)
        or result["phase"] != phase
        or reservation["phase"] != phase
    ):
        raise ValueError("invalid or incomplete result metadata")
    if Decimal(reservation["gross_usd"]) > policy.MAXIMUM or Decimal(
        reservation["usd"]
    ) != policy.maximum_usd(phase):
        raise ValueError("invalid reservation")
    source = subprocess.check_output(["git", "archive", revision, *payload], cwd=ROOT)
    if _digest(source) != reservation["payload_sha256"]:
        raise ValueError("source packet mismatch")
    data = (root / "measurements.jsonl").read_bytes()
    if _digest(data) != result["sha256"]:
        raise ValueError("report checksum mismatch")
    events = [json.loads(line) for line in data.splitlines()]
    receipt = dict(
        phase=phase,
        revision=revision,
        app=result["app"],
        call=result["call"],
        payload_sha256=reservation["payload_sha256"],
        measurements_sha256=result["sha256"],
        usd_reserved=reservation["usd"],
        gross_usd=reservation["gross_usd"],
        actual_usd=result["actual_usd"],
        wall_s=result["seconds"],
        platform=events[0]["platform"],
        isa=events[0]["instruction_set"],
        affinity=events[0]["affinity"],
        torch=events[0]["torch"],
        sklearn=events[0]["sklearn"],
        numpy=events[0]["numpy"],
    )
    return receipt, events, reservation


def read(root, phase):
    info, events, reservation = packet(root, phase, budget, PAYLOAD)
    counts = Counter(r["section"] for r in events)
    if (
        counts["host"] != 1
        or counts["end"] != 1
        or events[0]["section"] != "host"
        or events[-1]["section"] != "end"
        or events[0]["phase"] != phase
    ):
        raise ValueError("missing or duplicate host evidence")
    for host in (events[0], events[-1]):
        environment(phase, reservation["resources"], host)
    return info, events
