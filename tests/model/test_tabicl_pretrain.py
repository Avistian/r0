"""Resume the original TabICLv2 design with matrix and non-matrix parameter updates."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
train = import_module("mixture367.tabicl_train")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_muon_and_adamw_resume_with_both_task_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precision: str
) -> None:
    records = [
        dict(identity=str(i), arm="native", task_type="regression" if i % 2 else "binary")
        for i in range(10)
    ]

    def schedule(pool: Path, spec: dict[str, Any], *, progress: bool = False) -> Any:
        return dict(training=records[:8], validation=records[8:], test=[], publications={})

    def sample(pool: Path, row: dict[str, str], context: int, queries: int) -> Any:
        regression = row["task_type"] == "regression"
        rows = tuple(Row(str(i), (float(i % 5), float(i % 3))) for i in range(context + queries))
        y = tuple(float(i % 4) if regression else str(i % 2) for i in range(len(rows)))
        view = PredictorView(
            "regression" if regression else "binary",
            (Feature("x", "continuous"), Feature("z", "continuous")),
            rows[:context],
            y[:context],
            rows[context:],
            () if regression else ("0", "1"),
            None if regression else "fixture",
        )
        return view, y[context:]

    monkeypatch.setattr(train.mixture_schedule, "manifest", schedule)
    monkeypatch.setattr(train, "sample", sample)
    spec = dict(
        mixture="native",
        profile="cpu",
        task="shared",
        seed=36701,
        context=16,
        queries=4,
        batch=2,
        steps=4,
        validation=2,
        interval=1,
        lr=0.0008,
        init="labels",
        optimizer="muon",
        separate_tasks=True,
        precision=precision,
        checkpoint_activations=True,
    )
    expected = schedule(tmp_path, spec)
    full = train.run(tmp_path, tmp_path / "full", spec, expected_schedule=expected)
    changed = dict(expected, training=list(reversed(expected["training"])))
    with pytest.raises(ValueError, match="different remote training inputs"):
        train.run(tmp_path, tmp_path / "mismatch", spec, expected_schedule=changed)
    assert not (tmp_path / "mismatch").exists()
    resume = tmp_path / "resume"
    train.run(tmp_path, resume, spec, stop=2)
    replayed = train.run(tmp_path, resume, spec, resume=True)
    assert model.weight_fingerprint(full) == model.weight_fingerprint(replayed)
    state = torch.load(resume / "checkpoint.pt", weights_only=True, map_location="cpu")
    groups = state["optimizer"]
    assert set(groups) == {"muon", "adamw"}
    assert groups["muon"]["param_groups"][0]["adjust_lr_fn"] == "match_rms_adamw"
    assert all("momentum_buffer" in s for s in groups["muon"]["state"].values())
    assert all(s["step"].item() == 4 for s in groups["adamw"]["state"].values())
    assert sum(len(g["state"]) for g in groups.values()) == len(list(full.parameters()))
    events = list(map(json.loads, (resume / "metrics.jsonl").read_text().splitlines()))
    assert all(r["training_precision"] == precision for r in events)
    assert all(
        p.dtype == torch.float32 and bool(torch.isfinite(p).all()) for p in full.parameters()
    )
    assert events[0]["learning_rates"] == {"muon": 0, "adamw": 0}
    assert events[-1]["learning_rates"]["muon"] == pytest.approx(0.0008 * 4 / 10)
    assert events[-1]["learning_rates"]["adamw"] == pytest.approx(0.0001 * 4 / 10)
    with pytest.raises(ValueError, match="optimizer"):
        train.run(tmp_path, tmp_path / "invalid", dict(spec, optimizer="invalid"))
    with pytest.raises(ValueError, match="precision"):
        train.run(tmp_path, tmp_path / "bad", dict(spec, precision="invalid"))
