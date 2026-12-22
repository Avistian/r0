"""An interrupted attempt costs its full reservation and credits no uncommitted tables."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def scenario(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    launch = import_module("pretrain.launch")
    selection = dict(total=40_000_000, version=launch.plan.VERSION, digests={})
    pilot = dict(stage="A", first=0, cursor=0, tables=10000, windows=1, timeout=800)
    following = dict(stage="A", first=10000, cursor=10000, tables=40000, windows=1, timeout=600)
    calls = [pilot, following]
    p = launch.request(selection, calls, 0, "a" * 40, "b" * 64)
    folder = tmp_path / p["job"]
    folder.mkdir()
    original = dict(packet=p)
    (folder / "reservation.json").write_text(json.dumps(original))
    (folder / "call.json").write_text(json.dumps(dict(id="test-call")))
    (folder / "app.json").write_text(json.dumps(dict(id="test-app")))
    return launch, selection, calls, original, folder


def test_recovery_names_a_fresh_attempt_and_never_credits_the_failed_segment(
    scenario: Any, tmp_path: Path
) -> None:
    launch, selected, calls, row, folder = scenario
    history = [row]
    packet = row["packet"]
    with pytest.raises(ValueError, match="sequence"):
        launch.sequence(selected, calls, 0, history, root=tmp_path)
    with pytest.raises(ValueError, match="interrupt"):
        launch.sequence(selected, calls, 0, history, root=tmp_path, retry_of=folder.name)
    (folder / "result.json").write_text(
        json.dumps(dict(app="test-app", call="test-call", exit_code=-9, files={}))
    )
    prior, failed = launch.sequence(
        selected, calls, 0, history, root=tmp_path, retry_of=folder.name
    )
    assert not prior
    assert failed == packet
    retry = launch.request(selected, calls, 0, "a" * 40, "b" * 64, failed=failed)
    assert retry["job"] == packet["job"] + "-a2"
    assert retry["retry_of"] == packet["job"]
    for key in ("first", "cursor", "stage", "tables", "source", "revision", "campaign"):
        assert retry[key] == packet[key]
    history.append(dict(packet=retry))
    effective, pending = launch.sequence(selected, calls, 1, history, root=tmp_path)
    assert effective == history[1:]
    assert pending is None
    assert json.loads((folder / "reservation.json").read_text()) == row
    with pytest.raises(ValueError, match="interrupt"):
        launch.sequence(selected, calls, 0, history, root=tmp_path, retry_of=folder.name)


@pytest.mark.parametrize(
    ("exit_code", "call", "stopped"),
    [
        (0, "test-call", False),
        (1, "test-call", False),
        (-9, "wrong", False),
        (-9, "test-call", True),
    ],
)
def test_success_unknown_failure_and_numerical_stop_cannot_enable_replay(
    scenario: Any, tmp_path: Path, exit_code: int, call: str, stopped: bool
) -> None:
    launch, selection, calls, row, folder = scenario
    data = dict(
        app="test-app",
        call=call,
        exit_code=exit_code,
        files={folder.name + "/stopped.json": "a" * 64} if stopped else {},
    )
    (folder / "result.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="interrupt"):
        launch.sequence(selection, calls, 0, [row], root=tmp_path, retry_of=folder.name)
