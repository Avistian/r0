"""Interrupt local publication between any two visible files and recover one complete update."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


@pytest.fixture
def journal() -> ModuleType:
    return import_module("mixture367.training_attempt")


def state(step: int) -> dict[str, Any]:
    return dict(
        step=step,
        history=[dict(step=i, loss=1 / (i + 1)) for i in range(step + 1)],
        model={"scale": torch.tensor(step)},
        optimizer={"scheduled_step": step},
    )


def inspect(folder: Path, step: int) -> None:
    data = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")
    assert data == state(step)
    assert (
        list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))
        == data["history"]
    )


@pytest.mark.parametrize("target", ["checkpoint.pt", "metrics.jsonl"])
def test_cut_after_commit_is_recoverable_even_during_repair(
    journal: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    journal.save(run / "checkpoint.pt", state(1))
    original = Path.replace

    def interrupt(self: Path, dest: Path) -> Path:
        if dest == run / target:
            raise TimeoutError("interrupted install")
        return original(self, dest)

    with monkeypatch.context() as broken:
        broken.setattr(Path, "replace", interrupt)
        with pytest.raises(TimeoutError, match="install"):
            journal.save(run / "checkpoint.pt", state(2))
        with pytest.raises(TimeoutError, match="install"):
            journal.recover(run)
    journal.recover(run)
    journal.recover(run)
    inspect(run, 2)
    inspect(journal.previous(run), 1)
    journal.save(run / "checkpoint.pt", state(3))
    inspect(run, 3)
    inspect(journal.previous(run), 2)
    assert {p.name for p in run.iterdir()} == {"checkpoint.pt", "metrics.jsonl"}


def test_incomplete_serialize_does_not_replace_checkpoint(
    journal: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    journal.save(run / "checkpoint.pt", state(1))

    def fail(_data: object, path: Path) -> None:
        path.write_bytes(b"partial")
        raise OSError("no space")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="space"):
        journal.save(run / "checkpoint.pt", state(2))
    journal.recover(run)
    inspect(run, 1)


def test_wrong_history_fails_before_publication(journal: ModuleType, tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(ValueError, match="history"):
        journal.save(run / "checkpoint.pt", dict(state(1), step=2))
    assert not list(run.iterdir())


def test_each_local_resume_retains_the_exact_prior_attempt(
    journal: ModuleType, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    start = journal.begin(run, 0, resume=False)
    marker = run / "screen.json"
    marker.write_text("first")
    journal.save(run / "checkpoint.pt", state(1))
    second = journal.begin(run, 1, resume=True)
    marker.write_text("second")
    journal.save(run / "checkpoint.pt", state(2))
    third = journal.begin(run, 2, resume=True)
    assert len({start, second, third}) == 3
    for attempt, n in [(start, 1), (second, 2)]:
        inspect(attempt / "evidence", n)
    assert (start / "evidence" / "screen.json").read_text() == "first"
    assert (second / "evidence" / "screen.json").read_text() == "second"
    a, b, c = (json.loads((p / "attempt.json").read_bytes()) for p in [start, second, third])
    assert b["parent"] == a["attempt"]
    assert c["parent"] == b["attempt"]
    assert c["start_step"] == 2
    assert a["run"] == b["run"] == c["run"]
    assert b["checkpoint"] == journal.digest(start / "evidence" / "checkpoint.pt")


def test_legacy_checkpoint_archived_even_without_prior_metadata(
    journal: ModuleType, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    torch.save(dict(step=4), run / "checkpoint.pt")
    journal.recover(run)
    attempt = journal.begin(run, 4, resume=True)
    meta = json.loads((attempt / "attempt.json").read_bytes())
    original = attempt.parent / meta["parent"] / "evidence" / "checkpoint.pt"
    assert original.read_bytes() == (run / "checkpoint.pt").read_bytes()
    journal.save(run / "checkpoint.pt", dict(step=8))
    assert torch.load(original, weights_only=True)["step"] == 4
    assert not (run / "metrics.jsonl").exists()
