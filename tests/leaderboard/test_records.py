import json
from pathlib import Path

import pytest

from r0.modules import leaderboard as board


def test_replay_reorders_predictions_and_checks_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"fixture slope=2\n")
    evidence = json.loads(Path("results/runs/fixture-34.json").read_text())["evidence"]
    path = tmp_path / "run.json"
    digest = board.save_record(path, evidence, checkpoint)
    assert board.replay_record(path, digest, evidence["protocol"], checkpoint) == {
        "mae": 1.0,
        "rmse": 1.0,
    }


def test_missing_identity_is_not_a_replayable_result(tmp_path: Path) -> None:
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"fixture slope=2\n")
    evidence = json.loads(Path("results/runs/fixture-34.json").read_text())["evidence"]
    evidence["generator"]["version"] = "PENDING"
    with pytest.raises(ValueError, match="identity"):
        board.save_record(tmp_path / "run", evidence, checkpoint)


def test_external_pins_survive_tampering(tmp_path: Path) -> None:
    import hashlib

    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"fixture slope=2\n")
    path = tmp_path / "run.json"
    data = Path("results/runs/fixture-34.json").read_bytes()
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    protocol = json.loads(data)["evidence"]["protocol"]
    with pytest.raises(ValueError, match="protocol"):
        board.replay_record(path, digest, dict(protocol, split="other"), checkpoint)
    path.write_bytes(data.replace(b'"mae": 1.0', b'"mae": 0.0'))
    with pytest.raises(ValueError, match="record"):
        board.replay_record(path, digest, protocol, checkpoint)
    with pytest.raises(ValueError, match="score"):
        board.replay_record(
            path, hashlib.sha256(path.read_bytes()).hexdigest(), protocol, checkpoint
        )
    path.write_bytes(data)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        board.replay_record(path, digest, protocol, checkpoint)
