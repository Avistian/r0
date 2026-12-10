"""CPU verification emits actual overfit and paired-recovery evidence."""

from pathlib import Path

from r0.modules.training import verify_training


def test_cpu_verification_preserves_learning_and_recovery_dispositions(tmp_path: Path) -> None:
    report = verify_training(tmp_path, profile="cpu", tracking="disabled")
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
