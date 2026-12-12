import hashlib
import json
from pathlib import Path

import pytest

from r0.modules.cli import buffer_result


def test_buffer_links_and_prevents_duplicate_delivery(tmp_path: Path) -> None:
    root = tmp_path / "results"
    path = root / "runs" / "run-a.json"
    path.parent.mkdir(parents=True)
    identity = "a" * 64
    evidence = dict(
        run_id="run",
        attempt_id="attempt",
        kind="experiment",
        status="completed",
        code="1" * 40,
        generator={"task": "linear", "version": "1"},
        config={"seed": 5},
        seeds={"training": 5},
        checkpoint={
            "location": "https://github.com/Avistian/r0/releases/download/v1/model",
            "sha256": identity,
        },
        predictions=[0.1],
    )
    path.write_text(
        json.dumps(
            dict(
                evidence=evidence,
                protocol_sha256=identity,
                predictions_sha256=identity,
                metrics={"rmse": 0.5},
            )
        )
    )
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ("leaderboard", "budget-ledger"):
        (root / f"{name}.csv").write_text(
            f"record,record_sha256,run_id,attempt_id\nresults/runs/run-a.json,{pin},run,attempt\n"
        )
    receipt = buffer_result(path, tmp_path / "spool", entity="operator", deliver=False)
    assert receipt["id"] == "result-attempt"
    assert receipt["config"]["checkpoint"]["sha256"] == identity
    assert "predictions" not in receipt["config"]
    assert receipt["config"]["record_sha256"] == pin
    with pytest.raises(FileExistsError):
        buffer_result(path, tmp_path / "spool", entity="operator", deliver=False)
