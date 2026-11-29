"""Adaptive round workflow and recovery after seal-before-publication interruption."""

import io
import json
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules.cli import run


def invoke(args: list[str]) -> dict[str, Any]:
    stdout, stderr = io.StringIO(), io.StringIO()
    run(args, stdout=stdout, stderr=stderr)
    assert not stderr.getvalue()
    return json.loads(stdout.getvalue())


def config_file(tmp_path: Path) -> Path:
    fixture = (
        Path(__file__).resolve().parents[2] / "configs/generation/adaptive-coverage-example.json"
    )
    config = tmp_path / "request.json"
    config.write_bytes(fixture.read_bytes())
    return config


def test_cli_round_resume_interrupted_advance_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from r0.modules.generation.lib import adaptive_runs

    config = config_file(tmp_path)
    state_file, next_file, output = (
        tmp_path / "state.json",
        tmp_path / "next.json",
        tmp_path / "round",
    )
    plan_args = ["plan-adaptive", "--config", str(config), "--out", str(state_file)]
    initial = invoke(plan_args)
    assert invoke(plan_args) == initial
    advance = [
        "advance-adaptive",
        "--config",
        str(state_file),
        "--source",
        str(output),
        "--out",
        str(next_file),
    ]
    with pytest.raises(SystemExit) as unfinished:
        invoke(advance)
    assert unfinished.value.code == 2
    assert not next_file.exists()
    for index in range(2):
        args = [
            "generate-adaptive",
            "--config",
            str(state_file),
            "--out",
            str(output),
            "--shard",
            str(index),
        ]
        assert invoke(args)["generated"] == 2
        assert invoke(args)["generated"] == 0
    report = invoke(["inspect-adaptive", "--config", str(state_file), "--out", str(output)])
    assert report["coverage"]["totals"]["committed"] == 4

    # Refuse successor publication inside the source tree before adding a seal.
    with pytest.raises(SystemExit) as misplaced:
        invoke([*advance[:-1], str(output / "next.json")])
    assert misplaced.value.code == 2
    assert not (output / "coverage-seal.json").exists()

    original = adaptive_runs.write_record

    def interrupted(path: Path, value: object) -> None:
        if path == next_file:
            raise OSError("simulated interruption after source seal")
        original(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(adaptive_runs, "write_record", interrupted)
        with pytest.raises(SystemExit) as error:
            invoke(advance)
        assert error.value.code == 2
    assert (output / "coverage-seal.json").exists()
    assert not next_file.exists()
    successor = invoke(advance)
    assert successor["round"] == 1
    assert successor["start"] == 4
    assert invoke(advance) == successor
    g.verify_adaptive_feedback(g.load_adaptive_coverage(next_file), (output,))
    assert (
        invoke(
            [
                "generate-adaptive",
                "--config",
                str(next_file),
                "--out",
                str(tmp_path / "round-1"),
                "--shard",
                "0",
            ]
        )["generated"]
        == 2
    )
    with pytest.raises(SystemExit) as sealed:
        invoke(
            ["generate-adaptive", "--config", str(state_file), "--out", str(output), "--shard", "0"]
        )
    assert sealed.value.code == 2


@pytest.mark.parametrize(
    "args",
    [
        ["advance-adaptive", "--config", "x", "--out", "y"],
        ["plan-adaptive", "--config", "x", "--out", "y", "--source", "z"],
        ["generate-adaptive", "--config", "x", "--out", "y"],
        ["inspect-adaptive", "--config", "x", "--out", "y", "--shard", "0"],
        ["advance-adaptive", "--config", "x", "--out", "y", "--source", "z", "--expected", "e"],
    ],
)
def test_invalid_adaptive_flags(args: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        invoke(args)
    assert error.value.code == 2


@pytest.mark.parametrize("mutation", ["version", "extra", "missing", "rate", "cap", "size"])
def test_bad_policy_request_does_not_publish(tmp_path: Path, mutation: str) -> None:
    config = config_file(tmp_path)
    raw = json.loads(config.read_text())
    if mutation == "version":
        raw["version"] = "unsupported"
    elif mutation == "extra":
        raw["policy"]["unknown"] = 1
    elif mutation == "missing":
        del raw["policy"]["max_updates"]
    elif mutation == "rate":
        raw["policy"]["exploration_ppm"] = True
    elif mutation == "cap":
        raw["policy"]["max_proposals"] = 1
    config.write_text(json.dumps(raw))
    if mutation == "size":
        config.write_bytes(b" " * (16 * 1024**2 + 1))
    output = tmp_path / "state.json"
    with pytest.raises(SystemExit) as error:
        invoke(["plan-adaptive", "--config", str(config), "--out", str(output)])
    assert error.value.code == 2
    assert not output.exists()


def test_quiet_and_no_overwrite_of_changed_policy(tmp_path: Path) -> None:
    config = config_file(tmp_path)
    output = tmp_path / "state.json"
    args = ["plan-adaptive", "--config", str(config), "--out", str(output), "--quiet"]
    stdout, stderr = io.StringIO(), io.StringIO()
    run(args, stdout=stdout, stderr=stderr)
    assert not stdout.getvalue()
    assert not stderr.getvalue()
    before = output.read_bytes()
    raw = json.loads(config.read_text())
    raw["policy"]["max_updates"] = 1
    config.write_text(json.dumps(raw))
    with pytest.raises(SystemExit) as error:
        run(args, stdout=stdout, stderr=stderr)
    assert error.value.code == 2
    assert output.read_bytes() == before
