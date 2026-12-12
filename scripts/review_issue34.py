"""Reconstruct the synthetic control decision after the four #34 changes land."""

import csv
import hashlib
import json
import os
from io import StringIO
from pathlib import Path

from admission34 import admit

PIN = "70a1954a397e056dba8952abebbaf5a64743a831a5206ab19743a25ab6d67bfc"


def review(destination: Path) -> None:
    from r0.modules.cli import buffer_result, run
    from r0.modules.leaderboard import replay_record, save_record

    root = Path(__file__).resolve().parents[1]
    proposal = root / "docs/verification/issue34"
    packet = json.loads((proposal / "packet.json").read_bytes())
    original = json.loads((root / "results/runs/fixture-34.json").read_bytes())
    destination.mkdir(parents=True, exist_ok=False)
    os.chdir(destination)
    Path("results/runs").mkdir(parents=True)
    attempt = "control-1"
    checkpoint = Path("fixture-weights")
    checkpoint.write_bytes(b"fixture slope=2\n")
    claim = admit(proposal, Path("claims"), PIN, "control", 1, True)
    if packet["protocol_sha256"] != original["protocol_sha256"]:
        raise ValueError("fixture protocol mismatch")
    # One evaluation task follows the simulated training exposure. No optimizer runs.
    e = original["evidence"]
    e.update(
        attempt_id=attempt,
        admission=claim,
        environment=packet["environment"],
        consumed_training=packet["exposure"],
        source_version=packet["source_version"],
    )
    reserved = f"{claim['reserved_cents'] / 100:.2f}"
    e["usage"].update(estimate_usd=reserved, reserved_usd=reserved)
    path = Path(f"results/runs/{attempt}.json")
    pin = save_record(path, e, checkpoint)
    args = [
        ["leaderboard", "record", str(path)],
        [
            "ledger",
            "append",
            "--run",
            attempt,
            "--trigger",
            "offline",
            "--device",
            "from-run-record",
        ],
        ["summary", str(path)],
    ]
    for command in args:
        run(command, stdout=StringIO(), stderr=StringIO())
    with Path("results/leaderboard.csv").open(newline="") as stream:
        (row,) = list(csv.DictReader(stream))
    with Path("results/budget-ledger.csv").open(newline="") as stream:
        (ledger,) = list(csv.DictReader(stream))
    evidence = json.loads(Path(row["record"]).read_bytes())
    scores = replay_record(Path(row["record"]), row["record_sha256"], e["protocol"], checkpoint)
    summary = buffer_result(path, Path("spool"), entity="offline-fixture", deliver=False)
    retained = Path("claims/control-1.json").read_bytes()
    if (
        json.loads(retained) != evidence["evidence"]["admission"]
        or ledger["record_sha256"] != pin
        or summary["config"]["record_sha256"] != pin
        or scores != {"mae": 1.0, "rmse": 1.0}
        or ledger["reserved_usd"] != "0.07"
        or ledger["settled_usd"] != "UNKNOWN"
    ):
        raise ValueError("fixture did not reconcile")
    print(
        json.dumps(
            dict(
                record_sha256=pin,
                scores=scores,
                reserved_usd=reserved,
                settled_usd=ledger["settled_usd"],
                claim_sha256=hashlib.sha256(retained).hexdigest(),
                tracking_id=summary["id"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    review(parser.parse_args().destination)
