"""Append and reconcile the two ADR 0009 indexes from immutable attempt files."""

import argparse
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from r0.modules.comparison import score

Row = dict[str, str]
BOARD = Path("results/leaderboard.csv")
LEDGER = Path("results/budget-ledger.csv")
CHARGES = ("generation", "rejects", "training", "validation", "storage", "transfer")
UNITS = ("runtime_seconds", "cpu_seconds", "gpu_seconds", "storage_byte_seconds")


def _hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _validate(record: dict[str, Any]) -> None:
    e = record["evidence"]
    usage = e["usage"]
    if (
        record["version"] != 1
        or e["kind"] not in ("fixture", "experiment")
        or e["status"] not in ("completed", "failed", "interrupted")
        or (e["status"] != "completed" and not e.get("error"))
        or not e["protocol"]
        or not usage["source"]
        or not usage["device"]
        or not all(
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", e[k]) for k in ("run_id", "attempt_id")
        )
        or datetime.fromisoformat(usage["timestamp_utc"]).utcoffset() != timedelta()
        or set(usage["charges_usd"]) != set(CHARGES)
    ):
        raise ValueError("invalid attempt receipt")
    for key in UNITS:
        value = usage[key]
        if value != "UNKNOWN" and (
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
        ):
            raise ValueError("invalid usage")
    charges = list(usage["charges_usd"].values())
    total = usage["settled_usd"]
    for amount in [*charges, usage["estimate_usd"], usage["reserved_usd"], total]:
        if amount != "UNKNOWN" and not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,12})?", amount):
            raise ValueError("invalid dollar amount")
    if total != "UNKNOWN" and (
        "UNKNOWN" in charges or sum(map(Decimal, charges)) != Decimal(total)
    ):
        raise ValueError("unreconciled settlement")


def _rows(path: Path) -> tuple[Row | None, Row]:
    if path.parent != Path("results/runs") or not re.fullmatch(r"[a-z0-9-]{3,80}\.json", path.name):
        raise ValueError("expected results/runs/<id>.json")
    data = path.read_bytes()
    record = json.loads(data)
    _validate(record)
    e = record["evidence"]
    usage = e["usage"]
    base = dict(
        record=str(path),
        record_sha256=hashlib.sha256(data).hexdigest(),
        run_id=e["run_id"],
        attempt_id=e["attempt_id"],
        kind=e["kind"],
        status=e["status"],
        protocol_sha256=_hash(e["protocol"]),
    )
    ledger = {
        **base,
        **{
            key: str(usage[key])
            for key in (
                "timestamp_utc",
                "source",
                "device",
                *UNITS,
                "estimate_usd",
                "reserved_usd",
                "settled_usd",
            )
        },
        **{key + "_usd": usage["charges_usd"][key] for key in CHARGES},
    }
    if e["status"] == "completed" and not re.fullmatch("[a-f0-9]{64}", e["checkpoint"]["sha256"]):
        raise ValueError("invalid checkpoint digest")
    if e["status"] in ("failed", "interrupted"):
        return None, ledger
    protocol = e["protocol"]
    metrics = score(
        protocol["task"],
        protocol["classes"],
        protocol["query_ids"],
        e["targets"],
        e["prediction_ids"],
        np.asarray(e["predictions"], dtype=np.float64),
    )
    if (
        record["protocol_sha256"] != base["protocol_sha256"]
        or record["predictions_sha256"] != _hash([e["prediction_ids"], e["predictions"]])
        or _hash(record["metrics"]) != _hash(metrics)
    ):
        raise ValueError("protocol, predictions or score mismatch")
    metric = protocol["metric"]
    return dict(
        **base,
        checkpoint_sha256=e["checkpoint"]["sha256"],
        predictions_sha256=record["predictions_sha256"],
        metric=metric,
        score=str(metrics[metric]),
    ), ledger


def _read(path: Path) -> list[Row]:
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        rows = list(reader)
        if not rows or len(set(reader.fieldnames or [])) != len(reader.fieldnames or []):
            raise ValueError("invalid index")
        seen: set[str] = set()
        for row in rows:
            board, ledger = _rows(Path(row["record"]))
            if row != (board if path == BOARD else ledger) or row["attempt_id"] in seen:
                raise ValueError("duplicate or changed index entry")
            seen.add(row["attempt_id"])
        return rows


def _append(path: Path, row: Row) -> None:
    existing = _read(path)
    if any(item["attempt_id"] == row["attempt_id"] for item in existing):
        raise ValueError("duplicate attempt")
    if existing and list(existing[0]) != list(row):
        raise ValueError("column order changed")
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
        if not existing:
            writer.writeheader()
        writer.writerow(row)


def results_command(args: list[str]) -> str:
    parser = argparse.ArgumentParser(prog=f"r0 {args[0]}", exit_on_error=False)
    if args[0] == "ledger":
        parser.add_argument("action", choices=["append"])
        parser.add_argument("--run", required=True)
        parser.add_argument("--trigger", required=True)
        parser.add_argument("--device", choices=["from-run-record"], required=True)
        options = parser.parse_args(args[1:])
        if not re.fullmatch("[a-z0-9-]{3,80}", options.run):
            raise ValueError("invalid run file")
        path = Path(f"results/runs/{options.run}.json")
    else:
        if args[0] == "leaderboard":
            parser.add_argument("action", choices=["record"])
        parser.add_argument("path", type=Path)
        path = parser.parse_args(args[1:]).path
    board, ledger = _rows(path)
    if args[0] == "leaderboard":
        if board:
            _append(BOARD, board)
    elif args[0] == "ledger":
        if board and board not in _read(BOARD):
            raise ValueError("missing leaderboard row")
        _append(LEDGER, ledger)
    else:
        entries = _read(LEDGER)
        scores = _read(BOARD)
        completed = {
            row["attempt_id"]: row["record_sha256"]
            for row in entries
            if row["status"] == "completed"
        }
        if ledger not in entries or completed != {
            row["attempt_id"]: row["record_sha256"] for row in scores
        }:
            raise ValueError("unreconciled result")
    return json.dumps(dict(result=board, usage=ledger), sort_keys=True)
