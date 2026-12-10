"""Versioned notebook documents route to the frozen shared verification packet."""

import json
from pathlib import Path

import pytest

from r0.modules.cli import train_document


def test_v2_document_runs_shared_cpu_verification(tmp_path: Path) -> None:
    config = Path(__file__).resolve().parents[2] / "configs/training/cpu-smoke-v2.toml"
    report = train_document(config, tmp_path / "run")
    assert report["status"] == "PASS"
    assert report["protocol"] == "v2-linear-cooldown"
    assert report["budget"]["updates"] == 211
    assert report["recovery"]["comparisons"][-1]["learning_rate"] == pytest.approx(0.0001)


@pytest.mark.parametrize(
    ("mode", "schedule"),
    [("cpu-smoke", "linear-cooldown"), ("cpu-smoke-v2", "constant")],
)
def test_frozen_protocol_cannot_silently_change_schedule(
    tmp_path: Path, mode: str, schedule: str
) -> None:
    config = tmp_path / "tampered.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "mode": mode,
                "training": {"learning_rate_schedule": schedule, "tracking": "disabled"},
            }
        )
    )
    with pytest.raises(ValueError, match="frozen"):
        train_document(config, tmp_path / "run")
    assert not (tmp_path / "run").exists()
