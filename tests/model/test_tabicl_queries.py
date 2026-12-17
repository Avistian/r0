"""Private diagnostics bind query identities, loss and uncertainty to a frozen model."""

import math
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import comparison, model
from r0.modules.episodes import Episode, Feature, PredictorView, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
queries = import_module("mixture367.tabicl_queries")


def table(did: int, regression: bool = False) -> comparison.ArenaTable:
    rows = tuple(Row(str(i), (float(i),)) for i in range(6))
    episode = Episode(
        f"source-{did}",
        f"split-{did}",
        "regression" if regression else "binary",
        (Feature("value", "continuous"),),
        rows[:4],
        (0.0, -1.0, 0.0, 1.0) if regression else ("0", "1", "1", "0"),
        rows[4:],
        (1.0, 4.0) if regression else ("0", "1"),
        () if regression else ("0", "1"),
        None if regression else "declared",
    )
    descriptor = comparison.ArenaDataset(did, 6, 1, len(episode.classes))
    return comparison.ArenaTable(descriptor, episode, False)


def predict(view: PredictorView) -> model.Prediction:
    assert not hasattr(view, "query_targets")
    values = torch.tensor([[2.0], [1.0]]) if not view.classes else torch.full((2, 2), 0.5)
    return model.Prediction(
        view.query_ids,
        view.classes,
        values,
        torch.zeros(2, 2),
        torch.tensor([[0.0, 1.0, 3.0], [0.0, 1.0, 3.0]]),
        (0.05, 0.5, 0.95),
    )


def test_known_calibration_loss_and_interval_coverage() -> None:
    result, private = queries.dataset(table(1), predict)
    assert result["accuracy"] == 0.5
    assert result["error"] == result["brier"] == 0.5
    assert result["ece"] == 0.5
    assert result["log_loss"] == pytest.approx(math.log(2))
    assert queries.dataset(table(1), None, saved=private)[0] == result
    assert set(private).isdisjoint({"targets", "context", "features"})
    with pytest.raises(ValueError, match="logits"):
        queries.dataset(table(1), None, saved=dict(private, logits=[[1.0, 0.0]] * 2))
    regression, record = queries.dataset(table(2, True), predict)
    assert regression["error"] == regression["rmse"] == pytest.approx(math.sqrt(5))
    assert regression["mae"] == 2.0
    assert regression["coverage90"] == 0.5
    with pytest.raises(ValueError, match="bounds"):
        queries.dataset(table(2, True), None, saved=dict(record, bounds=[[1.0, 0.0]] * 2))


@pytest.mark.parametrize("key", ["did", "source_sha256", "split_sha256", "classes", "query_ids"])
def test_query_replay_rejects_misalignment(key: str) -> None:
    _, saved = queries.dataset(table(12), predict)
    saved[key] = "changed"
    with pytest.raises(ValueError, match="unmatched"):
        queries.dataset(table(12), None, saved=saved)


def test_exclusive_replay_recalculates_all_scores_without_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def data(root: Path, spec: comparison.ArenaDataset) -> comparison.ArenaTable:
        assert root == tmp_path
        return table(spec.did, bool(spec.did % 2))

    path = tmp_path / "private.json"
    panel = [table(i, bool(i % 2)).spec for i in range(48)]
    monkeypatch.setattr(queries.comparison, "arena_table", data)
    metadata: dict[str, Any] = dict(fingerprint="a" * 64, spec=dict(seed=36701))
    args = (metadata, path)
    result = queries.measure_panel(panel, tmp_path, predict, *args)
    assert path.stat().st_mode & 0o077 == 0
    pin = result["private_sha256"]
    assert queries.measure_panel(panel, tmp_path, None, *args, replay=pin) == result
    with pytest.raises(FileExistsError):
        queries.measure_panel(panel, tmp_path, predict, *args)
    with pytest.raises(ValueError, match="incomplete"):
        queries.measure_panel(panel[:-1], tmp_path, None, *args, replay=pin)
    with pytest.raises(ValueError, match="different checkpoint"):
        queries.measure_panel(panel, tmp_path, None, {}, path, replay=pin)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest"):
        queries.measure_panel(panel, tmp_path, None, *args, replay=pin)
