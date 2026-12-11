import json
from pathlib import Path

import pytest

from r0.modules.delivery import transfer_delivery_evidence


def test_transfer_requires_remaining_allowance(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "environment.json").write_text(json.dumps({"max_seconds": 1}))
    (source / "report.json").write_text(json.dumps({"seconds": 1}))
    with pytest.raises(ValueError, match="budget"):
        transfer_delivery_evidence(source, tmp_path / "destination")
    assert not (tmp_path / "destination").exists()


def test_transfer_reads_back_the_complete_packet(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "environment.json").write_text(json.dumps({"max_seconds": 30}))
    (source / "report.json").write_text(json.dumps({"seconds": 1}))
    (source / "raw.jsonl").write_text('{"event":"example"}\n')
    destination = tmp_path / "destination"
    result = transfer_delivery_evidence(source, destination)
    assert result["status"] == "COMPLETED"
    receipt = json.loads((destination / "transfer-receipt.json").read_text())
    assert receipt["status"] == "PASS"
    assert set(receipt["sha256"]) == {"environment.json", "report.json", "raw.jsonl"}
    assert (destination / "raw.jsonl").read_bytes() == (source / "raw.jsonl").read_bytes()
    with pytest.raises(ValueError, match="exists"):
        transfer_delivery_evidence(source, destination)


def test_restored_packet_keeps_previous_transfer_charges(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "environment.json").write_text(json.dumps({"max_seconds": 30}))
    (source / "report.json").write_text(json.dumps({"seconds": 1}))
    first = tmp_path / "first"
    transfer_delivery_evidence(source, first)
    custody = json.loads((first / "budget-custody.json").read_text())
    assert custody["charged_seconds"] > 1
    second = tmp_path / "second"
    result = transfer_delivery_evidence(first, second)
    assert result["reserved_seconds"] <= 30 - custody["charged_seconds"]
    next_custody = json.loads((second / "budget-custody.json").read_text())
    assert next_custody["charged_seconds"] >= custody["charged_seconds"] + result["seconds"]
