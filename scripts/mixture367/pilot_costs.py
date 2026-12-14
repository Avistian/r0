"""Read an immutable #34 budget index and reconcile one run including its retries."""

import csv
import io
import re
from decimal import Decimal
from pathlib import Path

from evidence367 import checked, number, parse, require
from substitute import fingerprint

CATEGORIES = ("generation", "rejects", "training", "validation", "storage", "transfer")


def usd(text):
    require(
        isinstance(text, str) and re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,12})?", text),
        "unknown or invalid measured charge",
    )
    return Decimal(text)


def reconcile(root, proof, receipt, measurement, config):
    ledger = Path(proof["budget_ledger"])
    require(
        ledger.name == "budget-ledger.csv" and ledger.parent.name == "results",
        "expected #34 budget ledger",
    )
    data = checked(root, ledger, proof["budget_ledger_sha256"]).decode()
    reader = csv.DictReader(io.StringIO(data), strict=True)
    require(
        reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
        "duplicate budget column",
    )
    attempts = measurement["attempts"]
    seen = set()
    charged = {}
    settled = True
    amounts = dict.fromkeys(CATEGORIES, Decimal(0))
    for row in reader:
        require(
            None not in row and None not in row.values() and row["attempt_id"] not in seen,
            "invalid or duplicate budget row",
        )
        attempt = row["attempt_id"]
        seen.add(attempt)
        if row["run_id"] != measurement["run_id"]:
            require(attempt not in attempts, "attempt reassigned to another run")
            continue
        require(
            re.fullmatch(r"results/runs/[a-z0-9-]{3,80}\.json", row["record"]),
            "invalid #34 record path",
        )
        record = parse(checked(root, ledger.parent.parent / row["record"], row["record_sha256"]))
        e = record["evidence"]
        require(
            record["version"] == 1
            and e["kind"] == "experiment"
            and all(row[k] == e[k] for k in ("kind", "run_id", "attempt_id", "status"))
            and row["protocol_sha256"] == fingerprint(e["protocol"]),
            "budget record identity mismatch",
        )
        if attempt == attempts[-1]:
            require(
                e["status"] == "completed"
                and record["protocol_sha256"] == row["protocol_sha256"]
                and e["seeds"]["training"] == measurement["seed"]
                and e["config"] == config
                and e["checkpoint"]["sha256"] == measurement["checkpoints"][-1]["manifest_sha256"],
                "budget final checkpoint mismatch",
            )
        elif attempt in attempts:
            require(e["status"] == "interrupted", "expected interrupted prefix attempt")
        else:
            require(e["status"] == "failed", "unmatched charged attempt")
        usage = e["usage"]
        fields = (
            "source",
            "device",
            "timestamp_utc",
            "runtime_seconds",
            "cpu_seconds",
            "gpu_seconds",
            "storage_byte_seconds",
            "estimate_usd",
            "reserved_usd",
            "settled_usd",
        )
        require(
            all(row[k] == str(usage[k]) for k in fields)
            and set(usage["charges_usd"]) == set(CATEGORIES),
            "inconsistent usage",
        )
        total = Decimal(0)
        for key in CATEGORIES:
            charge = usage["charges_usd"][key]
            require(charge == row[key + "_usd"], "budget category mismatch")
            value = usd(charge)
            amounts[key] += value
            total += value
        if usage["settled_usd"] == "UNKNOWN":
            settled = False
        else:
            require(usd(usage["settled_usd"]) == total, "unreconciled settlement")
        charged[attempt] = row["record_sha256"]
    observed = sum(amounts.values())
    require(
        set(attempts) <= charged.keys()
        and observed == Decimal(str(number(receipt["observed_usd"]))),
        "missing attempt or unreconciled measured cost",
    )
    return dict(
        ledger_sha256=proof["budget_ledger_sha256"],
        records=charged,
        charges_usd={k: str(v) for k, v in amounts.items()},
        settled_usd=str(observed) if settled else "UNKNOWN",
    )
