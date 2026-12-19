"""Local single-checkpoint training recovery and verification."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import model

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
trainer = import_module("mixture367.tabicl_train")
tasks = import_module("mixture367.context_tasks")


@pytest.mark.parametrize("init", [None, "labels"])
def test_native_trainer_restores_exact_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, init: str | None
) -> None:
    def inventory(pool: Path, seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        assert pool == tmp_path
        assert seed == 7
        records = [dict(identity=str(i), task_type="multiclass") for i in range(8)]
        return records[:6], records[6:]

    def sample(pool: Path, record: dict[str, str], context: int, queries: int) -> Any:
        return tasks.challenge("conditional", int(record["identity"]), context, queries)

    monkeypatch.setattr(trainer, "inventory", inventory)
    monkeypatch.setattr(trainer, "sample", sample)
    spec = dict(
        profile="cpu",
        task="shared",
        seed=7,
        context=32,
        queries=8,
        lr=0.001,
        batch=2,
        steps=3,
        interval=1,
        validation=2,
    )
    if init is not None:
        spec["init"] = init
    a, b = tmp_path / "a", tmp_path / "b"
    trainer.run(tmp_path, a, spec)
    trainer.run(tmp_path, b, spec, stop=1)
    partial_weights = (b / "checkpoint.pt").read_bytes()
    partial_log = (b / "metrics.jsonl").read_bytes()
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, b, dict(spec, lr=0.01), resume=True)
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, b, dict(spec, init="scaled"), resume=True)
    trainer.run(tmp_path, b, spec, resume=True)
    [original] = list((tmp_path / ".b.training" / "attempts").glob("*/evidence"))
    assert (original / "checkpoint.pt").read_bytes() == partial_weights
    assert (original / "metrics.jsonl").read_bytes() == partial_log
    first, second = (model.load_tabicl(p / "inference.npz") for p in (a, b))
    assert model.weight_fingerprint(first) == model.weight_fingerprint(second)
    history = [json.loads(line) for line in (b / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in history] == [0, 1, 2, 3]
    assert history[0]["metrics"] != history[-1]["metrics"]
    assert (a / "metrics.jsonl").read_bytes() == (b / "metrics.jsonl").read_bytes()
    if init is None:
        # A provider may stop at an interval boundary after both files are durable.
        partial = tmp_path / "partial"
        starts: list[int] = []

        def pause(completed: int) -> None:
            starts.append(completed)
            saved = torch.load(partial / "checkpoint.pt", map_location="cpu", weights_only=True)
            assert saved["step"] == completed
            log = (partial / "metrics.jsonl").read_text().splitlines()
            assert saved["history"] == list(map(json.loads, log))
            if completed == 2:
                raise TimeoutError("save time")

        with pytest.raises(TimeoutError, match="save time"):
            trainer.run(tmp_path, partial, spec, before_interval=pause)
        assert starts == [0, 1, 2]
        assert not (partial / "inference.npz").exists()
        trainer.run(tmp_path, partial, spec, resume=True, before_interval=starts.append)
        assert starts == [0, 1, 2, 2]
        assert (partial / "metrics.jsonl").read_bytes() == (a / "metrics.jsonl").read_bytes()
        loaded = model.load_tabicl(partial / "inference.npz")
        assert model.weight_fingerprint(loaded) == model.weight_fingerprint(first)
        # A paid segment holds its last checkpoint back until the export succeeds.
        boundary_run = tmp_path / "segment"
        with monkeypatch.context() as broken:

            def interrupted(*args: object) -> None:
                raise TimeoutError("during export")

            broken.setattr(trainer.tabicl_specialists, "export", interrupted)
            with pytest.raises(TimeoutError, match="during export"):
                trainer.run(tmp_path, boundary_run, spec, defer_boundary=True)
        trainer.training_attempt.recover(boundary_run)
        assert torch.load(boundary_run / "checkpoint.pt", weights_only=True)["step"] == 2
        last = trainer.run(tmp_path, boundary_run, spec, resume=True, defer_boundary=True)
        report = dict(steps=3, fingerprint=model.weight_fingerprint(last), spec=spec)
        trainer.training_attempt.complete(boundary_run, report)
        assert json.loads((boundary_run / "measurement.json").read_bytes()) == report
        assert (boundary_run / "metrics.jsonl").read_bytes() == (a / "metrics.jsonl").read_bytes()
        assert model.weight_fingerprint(first) == report["fingerprint"]
    example = Path(__file__).parents[2] / "docs/verification/issue367/tabicl/example.json"
    assert torch.isfinite(second(model.load_predictor_view(example)).values).all()

    # A new stage starts from the previous predictions with a fresh optimizer.
    stage = tmp_path / "long"
    initial = a / "inference.npz"
    if init is not None:
        with pytest.raises(ValueError, match="warm start"):
            trainer.run(tmp_path, stage, spec, initial=initial)
        del spec["init"]
    trainer.run(tmp_path, stage, spec, initial=initial, stop=1)
    boundary = json.loads((stage / "metrics.jsonl").read_text().splitlines()[0])
    assert boundary["metrics"] == history[-1]["metrics"]
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, stage, spec, resume=True)
    trainer.run(tmp_path, stage, spec, initial=initial, resume=True)
    third = model.load_tabicl(stage / "inference.npz")
    assert model.weight_fingerprint(third) != model.weight_fingerprint(first)
    other = model.TabICLv2(
        model.TabICLv2Config("regression", "cpu"), rng=torch.Generator().manual_seed(7)
    )
    with pytest.raises(ValueError, match="incompatible"):
        trainer.warm_start(other, initial)
