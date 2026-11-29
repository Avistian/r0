"""Censoring composes with typed encoding, persistence and strict resume."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import record_matches


@pytest.mark.parametrize("other", [False, True])
@pytest.mark.parametrize("category", [False, True])
def test_censoring_guarded_replay_and_binding(tmp_path: Path, other: bool, category: bool) -> None:
    rule = p.MissingnessCensor(
        "categories" if category else "outside",
        (0.0, 2.0) if category else (-0.5, 0.5),
        driver=1 if other else None,
    )
    encoding = p.ColumnEncoding(
        1 if other else 0, "categorical", (-0.5, 0.5), ("low", "mid", "high")
    )
    observation = g.ObservationRequest(
        p.MissingnessPlan("censor", (0,), probability=1, censoring=rule),
        encodings=(encoding,) if category else (),
    )
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        27,
        2,
        60,
        8000000,
        observation=observation,
    )
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    result = g.run_guarded(request, tmp_path)
    assert result.returncode == 0, result.stderr
    for archive in tmp_path.rglob("data-*.zip"):
        for task in g.load_group(archive):
            source = p.restore_observation_source(task)
            x = source.inputs[:, 1 if other else 0]
            expected = ((x <= -0.5) if category else (x < -0.5)) | (x > 0.5)
            assert task.missing_mask is not None
            torch.testing.assert_close(task.missing_mask[:, 0], expected)
            assert not bool(task.missing_mask[:, 1].any())
            record = json.loads(task.recipe_json)
            assert record_matches(record, request, record["task_id"])
            changed = replace(
                request,
                observation=replace(observation, plan=replace(observation.plan, probability=0.5)),
            )
            assert not record_matches(record, changed, record["task_id"])
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
