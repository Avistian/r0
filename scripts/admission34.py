"""Offline inspection and durable admission for preregistered comparisons. No launcher."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, cast


def known(value: object) -> bool:
    return isinstance(value, str) and value.strip().upper() not in (
        "",
        "PENDING",
        "UNKNOWN",
        "UNSET",
        "NOT_RUN",
        "TBD",
    )


def integer(value: object, minimum: int = 1) -> bool:
    return type(value) is int and value >= minimum


def verify(p: dict[str, Any], r: dict[str, Any]) -> int:
    names = (
        "comparison",
        "question",
        "hypothesis",
        "contrast",
        "source_version",
        "family_law",
        "environment",
        "checkpoint_rule",
        "analysis_version",
        "failure_policy",
        "stop_rule",
    )
    if (
        p["version"] != 1
        or not all(known(p[k]) for k in names)
        or not re.fullmatch("[0-9a-f]{40}", p["code"])
        or not re.fullmatch("[0-9a-f]{64}", p["protocol_sha256"])
        or p["classification"] not in ("exploratory", "confirmatory")
        or p["baseline_use"] != "descriptive-only"
        or not p["dataset_roles"]
        or not all(known(k) and known(v) for k, v in p["dataset_roles"].items())
    ):
        raise ValueError("unresolved identity")
    for key in ("training", "task", "evaluation"):
        seeds = p["seeds"].get(key)
        if (
            not isinstance(seeds, list)
            or not seeds
            or not all(integer(i, 0) for i in cast(list[object], seeds))
        ):
            raise ValueError("missing seed")
    if not all(
        integer(n)
        for n in (p["max_steps"], p["max_wall_minutes"], p["ceiling_cents"], r["cap_cents"])
    ) or not integer(p["max_retries"], 0):
        raise ValueError("unset limit")
    if p["gpu"] not in ("none", "T4", "L4", "A10", "A100", "H100"):
        raise ValueError("unknown device")
    if (
        not all(
            type(v) in (float, int) and math.isfinite(v) and v >= 0
            for v in (p["improvement"], p["acceptable_regression"])
        )
        or p["improvement"] == 0
    ):
        raise ValueError("threshold")
    exposure = p["exposure"]
    shapes = exposure["shapes"]
    if (
        not integer(exposure["tasks"])
        or not integer(exposure["query_targets"])
        or not all(known(k) and integer(n) for k, n in shapes.items())
        or sum(shapes.values()) != exposure["tasks"]
    ):
        raise ValueError("exposure")
    looks = p["looks"]
    if (
        not looks
        or not all(integer(v) and v <= exposure["tasks"] for v in looks)
        or looks != sorted(set(looks))
    ):
        raise ValueError("looks")
    if not isinstance(p["candidates"], list):
        raise ValueError("candidate identity")
    candidates = cast(list[str], p["candidates"])
    if (
        len(set(candidates)) != len(candidates)
        or len(candidates) < 2
        or not all(
            re.fullmatch("[a-z][a-z0-9-]{0,62}", name) and known(name) for name in candidates
        )
    ):
        raise ValueError("candidate identity")
    checks = r["checks"]
    expected = dict(
        source_fidelity="PASS",
        distribution_audit="PASS",
        functional="PASS",
        protocol_freeze="FROZEN",
        spend="AUTHORIZED",
        scientific_evidence="PASS" if p["classification"] == "confirmatory" else "EXPLORATORY",
    )
    for key, status in expected.items():
        check = checks.get(key, {})
        if check.get("status") != status or not known(check.get("reference")):
            raise ValueError(f"missing receipt: {key}")
    costs = p["estimate_cents"]
    if set(costs) != {
        "generation",
        "rejects",
        "training",
        "validation",
        "storage",
        "transfer",
    } or not all(integer(c, 0) for c in costs.values()):
        raise ValueError("incomplete cost estimate")
    estimate = sum(costs.values())
    if (
        not estimate
        or p["ceiling_cents"] > r["cap_cents"]
        or estimate * len(candidates) > p["ceiling_cents"]
    ):
        raise ValueError("comparison over ceiling")
    return estimate


def admit(
    root: Path,
    history: Path,
    pin: str,
    candidate: str,
    attempt: int,
    enabled: bool,
    *,
    execution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not enabled:
        raise ValueError("kill switch")
    data = (root / "receipt.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("untrusted receipt")
    receipt = json.loads(data)
    raw = (root / "packet.json").read_bytes()
    packet = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if (
        digest != receipt["packet_sha256"]
        or packet["protocol_sha256"] != receipt["protocol_sha256"]
    ):
        raise ValueError("changed packet or protocol")
    estimate = verify(packet, receipt)
    if execution is None:
        if receipt["approval"] != "fixture-only":
            raise ValueError("offline fixtures only")
    elif (
        receipt["approval"] != "guarded"
        or receipt["execution"] != execution
        or any(packet[k] != execution[k] for k in ("code", "gpu", "max_steps", "max_wall_minutes"))
        or execution["run"] != f"{candidate}-{attempt}"
    ):
        raise ValueError("unapproved configuration or run")
    if candidate not in packet["candidates"]:
        raise ValueError("candidate")
    if not integer(attempt) or attempt > 1 + packet["max_retries"]:
        raise ValueError("retry budget exhausted")
    history.mkdir(exist_ok=True, parents=True)
    with (history / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = history / f"{candidate}-{attempt}.json"
        if path.exists():
            raise ValueError("duplicate attempt or resume")
        prior = sorted(history.glob("*.json"))
        reserved = 0
        for item in prior:
            row = json.loads(item.read_bytes())
            if (
                row["packet_sha256"] != digest
                or row["reserved_cents"] != estimate
                or item.name != f"{row['candidate']}-{row['attempt']}.json"
            ):
                raise ValueError("inconsistent reservation history")
            reserved += estimate
        if attempt > 1:
            previous = history / f"{candidate}-{attempt - 1}.json"
            failure = receipt.get("failure", {})
            if (
                not previous.is_file()
                or failure.get("status") != "FAILED_INFRASTRUCTURE"
                or failure.get("claim_sha256") != hashlib.sha256(previous.read_bytes()).hexdigest()
                or not known(failure.get("reference"))
            ):
                raise ValueError("missing terminal failure receipt")
        if reserved + estimate > packet["ceiling_cents"]:
            raise ValueError("cumulative reservations over ceiling")
        claim = dict(
            reserved_cents=estimate,
            previous_cents=reserved,
            packet_sha256=digest,
            receipt_sha256=pin,
            candidate=candidate,
            attempt=attempt,
            exposure=packet["exposure"],
            question=packet["question"],
            ceiling_cents=packet["ceiling_cents"],
            stop_rule=packet["stop_rule"],
            approval=receipt["approval"],
        )
        with path.open("x") as stream:
            json.dump(claim, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(history, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return claim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--enabled", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(admit(**vars(args)), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
