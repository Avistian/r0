"""Local subprocess and retained-artifact boundaries, with no hosted execution."""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import pytest
from test_modal_a100_packet import documents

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


def test_reaped_workers_and_spawn_tracker_allow_successful_exit(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.supervision")
    # Model rolling shutdown: the producer group dies together, leaving an
    # exited grandchild for the subreaper. The spawn tracker exits on pipe EOF.
    code = """
import multiprocessing, os, signal
multiprocessing.get_context("spawn").Lock()
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        os.killpg(os.getpgrp(), signal.SIGKILL)
    signal.pause()
os.wait()
"""
    result = module.run_command(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        log=tmp_path / "command.log",
        workspace=tmp_path,
        deadline=time.monotonic() + 10,
        max_bytes=4096,
        environment=dict(os.environ),
    )
    assert result["returncode"] == 0


@pytest.mark.parametrize("detached", [False, True])
def test_live_descendant_cannot_survive_successful_command_leader_exit(
    tmp_path: Path, detached: bool
) -> None:
    module = importlib.import_module("modal_a100_qualification.supervision")
    code = (
        "import subprocess,sys,pathlib; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'], "
        f"start_new_session={detached}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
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
    run, resources, _ = documents()
    run["batch_datasets"] = 17
    steps = module.phase_steps("gpu", tmp_path, resources, run)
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


def test_training_progress_visible_before_exit_without_echoing_other_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    module = importlib.import_module("modal_a100_qualification.supervision")
    line = "train step=2/4 loss=1.2 lr=0.001 grad=1 tasks=6 tasks/s=1 steps/s=2 attempt=deadbeef"
    code = f"""
import time, pathlib
print('unrelated worker output')
print({line!r},flush=True)
while not pathlib.Path('continue').exists():
    time.sleep(0.02)
"""
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            module.run_command,
            [sys.executable, "-c", code],
            cwd=tmp_path,
            log=tmp_path / "rolling.log",
            workspace=tmp_path,
            deadline=time.monotonic() + 8,
            max_bytes=4096,
            environment=dict(os.environ),
        )
        seen = ""
        end = time.monotonic() + 3
        while not seen and time.monotonic() < end:
            time.sleep(0.05)
            seen += capsys.readouterr().out
        (tmp_path / "continue").touch()
        assert future.result()["returncode"] == 0
    assert seen == f"[rolling] {line}\n"
    assert "unrelated" in (tmp_path / "rolling.log").read_text()
