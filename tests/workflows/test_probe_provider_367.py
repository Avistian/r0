"""Offline provider checks for recovery, local uploads and worker settings."""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
wrapper = importlib.import_module("mixture367.modal_probe")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("kind", ["pilot", "short", "segmented", "context"])
def test_deadline_recovers_same_call_and_restores_evidence(tmp_path: Path, kind: str) -> None:
    from unittest.mock import MagicMock, patch

    class Disconnected(Exception):
        pass

    provider = importlib.import_module("mixture367.probe_provider")
    plan = wrapper.plan_run(wrapper.arguments(["--full-run"]))
    plan.update(evidence_key="fixture", read_only={})
    if kind != "pilot":
        plan["app"] = "r0-367-tabicl-probe"
    if kind == "segmented":
        plan["segment"] = dict(start_step=0, end_step=2500, total_steps=10000)
    if kind == "context":
        plan["context_parent"] = dict(evidence_key="a" * 32)
    modal = MagicMock()
    modal.exception.ConnectionError = Disconnected
    app = modal.App.return_value
    app.app_id = "ap-test"
    run = app.function.return_value.return_value
    run.remote.side_effect = Disconnected("Deadline exceeded")
    call = run.spawn.return_value
    call.object_id = "fc-test"
    payload = b'{"status":"COMPLETED"}'
    manifest = {"measurement.json": digest(payload)}
    modal.Volume.from_name.return_value.read_file.return_value = [payload]

    def poll(*, timeout: float) -> dict[str, str]:
        assert 0 < timeout <= 20
        assert json.loads((tmp_path / "call.json").read_text())["call_id"] == "fc-test"
        if call.get.call_count == 1:
            raise TimeoutError
        if call.get.call_count == 2:
            raise Disconnected("Deadline exceeded")
        return manifest

    call.get.side_effect = poll
    with (
        patch.dict(sys.modules, {"modal": modal}),
        patch.object(provider, "_image"),
        patch.object(provider.time, "sleep"),
    ):
        provider.submit(plan, b"audit", tmp_path)
    run.remote.assert_not_called()
    app.run.assert_called_once_with(
        environment_name="r0-367", detach=kind in ("segmented", "context")
    )
    run.spawn.assert_called_once()
    assert call.get.call_count == 3
    assert app.function.call_args.kwargs["retries"] == 0
    assert (tmp_path / "measurement.json").read_bytes() == payload


def test_result_wait_stops_on_worker_errors_or_local_deadline() -> None:
    from unittest.mock import Mock, patch

    provider = importlib.import_module("mixture367.probe_provider")
    call = Mock(object_id="fc-offline")
    with patch.object(provider, "time") as clock:
        clock.monotonic.return_value = 0
        for error in (ValueError("worker"), TimeoutError("worker")):
            call.get.side_effect = error
            with pytest.raises(type(error), match="worker"):
                provider.wait_for_result(call, ConnectionError, 100)
        clock.sleep.assert_not_called()
        call.get.reset_mock()
        call.get.side_effect = ConnectionError("Deadline exceeded")
        clock.monotonic.side_effect = [0, 0, 1, 1, 2]
        with pytest.raises(TimeoutError, match="fc-offline"):
            provider.wait_for_result(call, ConnectionError, 2)
        assert call.get.call_count == 2
        assert [c.args[0] for c in clock.sleep.call_args_list] == [1, 1]


@pytest.mark.parametrize("busy", [False, True])
def test_local_upload_copy_released_after_spawn_before_polling(tmp_path: Path, busy: bool) -> None:
    from unittest.mock import MagicMock, patch

    provider = importlib.import_module("mixture367.probe_provider")
    typed = importlib.import_module("mixture367.typed_remote")
    src = tmp_path / "training.zip"
    src.write_bytes(b"synthetic archive")
    out = tmp_path / "result"
    out.mkdir()
    plan = wrapper.plan_run(wrapper.arguments(["--full-run"]))
    plan.update(
        app="r0-367-tabicl-probe",
        evidence_key="fixture",
        read_only={},
        segment=dict(start_step=0, end_step=5000, total_steps=10000),
        typed_archive_sha256=digest(src.read_bytes()),
    )
    modal = MagicMock()
    app = modal.App.return_value
    app.app_id = "ap-test"
    run = app.function.return_value.return_value
    call = MagicMock(object_id="fc-test")
    payload = b'{"status":"COMPLETED"}'
    modal.Volume.from_name.return_value.read_file.return_value = [payload]
    copies: list[Path] = []
    attempts: list[Path] = []
    original = Path.unlink

    reserve = MagicMock()

    def prepare_upload(archive: Path, scratch: Path, audit: object) -> Path:
        reserve.assert_not_called()
        assert audit == plan
        assert archive == src
        local = scratch / "graph.zip"
        local.write_bytes(archive.read_bytes())
        copies.append(local)
        return local

    def spawn(*args: object) -> object:
        reserve.assert_called_once_with()
        assert copies[0].read_bytes() == src.read_bytes()
        assert not (out / "call.json").exists()
        return call

    def remove(path: Path, missing_ok: bool = False) -> None:
        if copies and path == copies[0]:
            assert json.loads((out / "call.json").read_bytes()) == {"call_id": "fc-test"}
            attempts.append(path)
            if busy:
                raise PermissionError("busy scratch")
        original(path, missing_ok=missing_ok)

    def poll(*args: object) -> dict[str, str]:
        assert copies == attempts
        assert copies[0].exists() == busy
        assert (copies[0].parent / "source.tar").is_file()
        assert src.read_bytes() == b"synthetic archive"
        return {"measurement.json": digest(payload)}

    run.spawn.side_effect = spawn
    with (
        patch.dict(sys.modules, {"modal": modal}),
        patch.object(provider, "_image") as image,
        patch.object(typed, "prepare_upload", side_effect=prepare_upload),
        patch.object(Path, "unlink", remove),
        patch.object(provider, "wait_for_result", side_effect=poll),
    ):
        provider.submit(plan, b"audit", out, typed_archive=src, reserve=reserve)
        image.return_value.add_local_file.assert_called_once_with(
            copies[0], remote_path=typed.REMOTE
        )
    run.spawn.assert_called_once()
    assert not copies[0].exists()
    assert src.read_bytes() == b"synthetic archive"
    assert (out / "measurement.json").read_bytes() == payload


def test_worker_pins_existing_triton_fusion_default(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    provider = importlib.import_module("mixture367.probe_provider")
    modal = MagicMock()
    image = (
        modal.Image.debian_slim.return_value.apt_install.return_value.uv_pip_install.return_value
    )
    provider._image(modal, tmp_path / "source.tar")
    assert image.env.call_args.args[0]["TRITON_DEFAULT_FP_FUSION"] == "1"


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ([], "process_exited"),
        (["checkpoint.pt"], "checkpoint_only"),
        (["measurement.json"], "measurement_saved"),
        (["checkpoint.pt", "measurement.json"], "measurement_saved"),
    ],
)
def test_training_exit_reports_outputs_without_claiming_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    files: list[str],
    message: str,
) -> None:
    import shlex

    provider = importlib.import_module("mixture367.probe_provider")
    monkeypatch.chdir(tmp_path)
    script = (
        "import pathlib, sys\n"
        "run = pathlib.Path('run')\n"
        "run.mkdir()\n"
        "for name in sys.argv[1:]: (run / name).touch()"
    )
    provider.run_stages([shlex.join([sys.executable, "-c", script, *files])], None)
    assert capsys.readouterr().out.splitlines() == [
        "stage=training start",
        f"stage=training {message}",
    ]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux file leases")
def test_broken_read_lease_prevents_spawn_after_the_upload(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import os
    from unittest.mock import MagicMock, patch

    provider = importlib.import_module("mixture367.probe_provider")
    typed = importlib.import_module("mixture367.typed_remote")
    src = tmp_path / "training.zip"
    payload = b"synthetic tables"
    src.write_bytes(payload)
    src.chmod(0o400)
    out = tmp_path / "results"
    out.mkdir()
    fixed = dict(index="e" * 64, archive=digest(payload), size=len(payload))
    plan = wrapper.plan_run(wrapper.arguments(["--full-run"]))
    plan.update(
        app="r0-367-tabicl-probe",
        evidence_key="fixture",
        read_only={},
        spec={"graph_index": fixed["index"]},
        typed_archive_sha256=fixed["archive"],
        linked_readonly_archive=True,
        audit_sha256="b" * 64,
        revision=provider.subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=provider.ROOT, text=True
        ).strip(),
    )
    reserve = MagicMock()
    modal = MagicMock()
    app = modal.App.return_value
    app.app_id = "ap-test"

    def conflict() -> None:
        reserve.assert_called_once_with()
        src.chmod(0o600)
        with pytest.raises(BlockingIOError):
            os.close(os.open(src, os.O_WRONLY | os.O_NONBLOCK))
        src.chmod(0o400)

    app.run.return_value.__enter__.side_effect = conflict
    with (
        patch.dict(sys.modules, {"modal": modal}),
        patch.object(provider, "_image"),
        patch.object(typed, "publication", return_value=fixed),
        pytest.raises(ValueError, match="writer requested"),
    ):
        provider.submit(plan, b"audit", out, typed_archive=src, reserve=reserve, link_readonly=True)
    app.function.return_value.return_value.spawn.assert_not_called()
    assert src.read_bytes() == payload
    assert src.stat().st_nlink == 1
    assert not (out / "call.json").exists()
    guard = importlib.import_module("mixture367.reference_reservation")
    (out / "submission.json").write_text(json.dumps(plan))
    (out / "submit.log").write_text(capsys.readouterr().err)
    assert guard.failed_spawn(out, plan)
    (out / "call.json").write_text("{}")
    assert not guard.failed_spawn(out, plan)
    (out / "call.json").unlink()
    marker = out / "lease-refused.json"
    marker.write_text(json.dumps(dict(json.loads(marker.read_bytes()), audit_sha256="c" * 64)))
    assert not guard.failed_spawn(out, plan)
