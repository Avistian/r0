"""Local subprocess and retained-artifact boundaries, with no hosted execution."""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def test_deadline_stops_local_command_and_preserves_its_log(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.supervision")
    with pytest.raises(TimeoutError, match="deadline"):
        module.run_command(
            [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"],
            cwd=tmp_path,
            log=tmp_path / "command.log",
            workspace=tmp_path,
            deadline=time.monotonic() + 0.3,
            max_bytes=1024,
            environment=dict(os.environ),
        )
    assert "started" in (tmp_path / "command.log").read_text()


def test_detached_descendant_cannot_survive_successful_command_leader_exit(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.supervision")
    code = (
        "import subprocess,sys,pathlib; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'], "
        "start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "pathlib.Path('child.pid').write_text(str(child.pid))"
    )
    with pytest.raises(RuntimeError, match="exited 125"):
        module.run_command(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            log=tmp_path / "command.log",
            workspace=tmp_path,
            deadline=time.monotonic() + 10,
            max_bytes=4096,
            environment=dict(os.environ),
        )
    pid = int((tmp_path / "child.pid").read_text())
    assert not Path(f"/proc/{pid}").exists()
    assert "descendants terminated" in (tmp_path / "command.log").read_text()


def test_snapshot_verification_detects_changed_content_and_extra_files(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.supervision")
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    (source / "raw.json").write_text("{}")
    receipt = module.snapshot(source, target, max_bytes=100, deadline=time.monotonic() + 10)
    module.verify_snapshot(target, receipt, deadline=time.monotonic() + 10)
    (target / "raw.json").write_text("[]")
    with pytest.raises(ValueError, match="hash mismatch"):
        module.verify_snapshot(target, receipt, deadline=time.monotonic() + 10)
    (target / "extra.txt").write_text("extra")
    with pytest.raises(ValueError, match="file set"):
        module.verify_snapshot(target, receipt, deadline=time.monotonic() + 10)


def test_composed_gpu_steps_keep_the_frozen_batch_and_run_document(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.steps")
    resources = {
        "mode": "sustained",
        "benchmark_seconds": 3600,
        "repetitions": 3,
        "minimum_datasets": 256,
    }
    steps = module.phase_steps("gpu", tmp_path, resources, {"batch_datasets": 17})
    supply = steps[0]["args"]
    assert supply[supply.index("--batch-sizes") + 1] == "17"
    assert steps[-1]["script"] == "prepared_training.py"
    assert steps[-1]["args"][0] == "rolling-train"
    assert all(
        str(tmp_path / "run.json") in step["args"]
        for step in steps
        if step["name"] in ("supply", "delivery", "train-replay", "train-compact", "train-rolling")
    )


@pytest.mark.parametrize(
    ("seconds", "expected"), [(59.9, "INSUFFICIENT_EVIDENCE"), (60, "MEASURED")]
)
def test_short_prepared_measurement_cannot_claim_sustained_qualification(
    tmp_path: Path,
    seconds: float,
    expected: str,
) -> None:
    module = importlib.import_module("modal_a100_qualification.steps")
    for mode in ("replay", "compact", "rolling"):
        folder = tmp_path / f"train-{mode}"
        folder.mkdir()
        (folder / "report.json").write_text(json.dumps({"status": "PASS"}))
        (folder / "prepared-supply.json").write_text(
            json.dumps(
                {
                    "status": "MEASURED",
                    "measured_updates": 8,
                    "seconds": seconds,
                }
            )
        )
    assert module.prepared_verdict(tmp_path, mode="sustained")["status"] == expected
    assert module.prepared_verdict(tmp_path, mode="smoke")["status"] == "SMOKE_ONLY"
