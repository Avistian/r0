import importlib
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import delivery, model
from r0.modules.episodes import Episode, Feature, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
context = importlib.import_module("mixture367.pilot_context")


def test_capacity_is_not_task_cardinality(tmp_path: Path) -> None:
    episode = Episode(
        "sample",
        "sample",
        "multiclass",
        (Feature("x", "continuous"),),
        (Row("a", (1.0,)), Row("b", (2.0,))),
        ("2", "7"),
        (Row("q", (1.1,)),),
        ("2",),
        tuple(map(str, range(10))),
        "source capacity",
    )
    path = tmp_path / "sample.npz"
    delivery.write_episode(path, episode, available_bytes=2**20)
    for source in (episode, delivery.read_compact_episode(path)):
        actual = context.active_vocabulary(source)
        assert actual.classes == ("2", "7")
        assert actual.task_type == "binary"
        assert actual.query_targets == ("2",)
        assert len(source.classes) == 10
        with pytest.raises(ValueError, match="outside declared"):
            context.active_vocabulary(replace(source, query_targets=("9",)))


def test_pilot_context_checks_preserve_mode() -> None:
    pilot = importlib.import_module("mixture367.pilot")
    config = pilot.settings(36701, probe=True, seconds=1800, memory_gib=16)
    assert config.warmup_updates == 20
    learner = model.TinyLearner(config.model, rng=torch.Generator().manual_seed(config.seed))
    ratios = context.context_check(learner)
    assert learner.training
    assert ratios["binary"] < 1
    assert ratios["regression"] < 1
