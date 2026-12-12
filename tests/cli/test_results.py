import csv
import json
from io import StringIO
from pathlib import Path

import pytest

from r0.modules.cli import run


def invoke(*args: str) -> str:
    stdout = StringIO()
    run(list(args), stdout=stdout, stderr=StringIO())
    return stdout.getvalue()


def setup_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = Path("results/runs/fixture-34.json").read_bytes()
    monkeypatch.chdir(tmp_path)
    path = Path("results/runs/fixture-34.json")
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    return path


def test_workflow_links_both_indexes_and_reconciles_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = setup_run(tmp_path, monkeypatch)
    invoke("leaderboard", "record", str(path))
    invoke(
        "ledger",
        "append",
        "--run",
        "fixture-34",
        "--trigger",
        "workflow_dispatch",
        "--device",
        "from-run-record",
    )
    assert "UNKNOWN" in invoke("summary", str(path))
    board = list(csv.DictReader(Path("results/leaderboard.csv").read_text().splitlines()))
    ledger = list(csv.DictReader(Path("results/budget-ledger.csv").read_text().splitlines()))
    assert board[0]["score"] == "1.0"
    assert ledger[0]["cpu_seconds"] == "6"
    assert ledger[0]["record_sha256"] == board[0]["record_sha256"]


@pytest.mark.parametrize("bad", ["-1", "NaN", "0.01", "Infinity"])
def test_settlement_needs_complete_charge_evidence(
    bad: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = setup_run(tmp_path, monkeypatch)
    doc = json.loads(path.read_bytes())
    doc["evidence"]["usage"]["settled_usd"] = bad
    path.write_text(json.dumps(doc))
    with pytest.raises(SystemExit):
        invoke("leaderboard", "record", str(path))
    assert not Path("results/leaderboard.csv").exists()


def test_failed_attempt_charged_once_and_changed_receipt_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = setup_run(tmp_path, monkeypatch)
    doc = json.loads(path.read_bytes())
    e = doc["evidence"]
    e.update(status="failed", error="timeout")
    path.write_text(json.dumps({"version": 1, "evidence": e}))
    args = (
        "ledger",
        "append",
        "--run",
        "fixture-34",
        "--trigger",
        "workflow_dispatch",
        "--device",
        "from-run-record",
    )
    invoke(*args)
    assert not Path("results/leaderboard.csv").exists()
    with pytest.raises(SystemExit):
        invoke(*args)
    ledger = Path("results/budget-ledger.csv")
    ledger.write_text(ledger.read_text() * 2)
    with pytest.raises(SystemExit):
        invoke("summary", str(path))


def test_committed_indexes_match_the_source() -> None:
    assert "fixture-meter-v1" in invoke("summary", "results/runs/fixture-34.json")


def test_changed_protocol_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = setup_run(tmp_path, monkeypatch)
    path.write_text(path.read_text().replace('"split": "fixture"', '"split": "test"'))
    with pytest.raises(SystemExit):
        invoke("leaderboard", "record", str(path))
