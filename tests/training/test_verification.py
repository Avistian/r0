"""CPU verification emits actual overfit and paired-recovery evidence."""

import json
from pathlib import Path

import pytest

from r0.modules.training import VerificationProfile, verify_training


@pytest.mark.parametrize("profile", ["cpu", "cpu-v2"])
def test_cpu_verification_preserves_learning_and_recovery_dispositions(
    tmp_path: Path, profile: VerificationProfile
) -> None:
    report = verify_training(tmp_path, profile=profile, tracking="disabled")
    if profile == "cpu-v2":
        assert report["protocol"] == "v2-linear-cooldown"
        assert report["recovery"]["comparisons"][-1]["learning_rate"] == pytest.approx(0.0001)
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        assert manifest["config"]["learning_rate_schedule"] == "linear-cooldown"
    assert report["status"] == "PASS"
    assert report["learning_acceptance"] == "NOT_RUN"
    assert report["recovery"]["status"] == "PASS"
    assert report["budget"]["updates"] == 211
    assert report["overfit"][0]["steps"] == 100
    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / "report.html").is_file()
    checkpoints = sorted((tmp_path / "overfit-3201" / "checkpoints").glob("step-*"))
    assert [int(path.name.split("-")[1]) for path in checkpoints] == [75, 100]
    for directory in (tmp_path / "recovery", tmp_path / "recovery" / "interrupted"):
        snapshots = sorted((directory / "checkpoints").glob("step-*"))
        assert [int(path.name.split("-")[1]) for path in snapshots] == [25, 50]
