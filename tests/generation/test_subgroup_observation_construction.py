"""Subgroup stage uses the public ordered saved and online generation paths."""

from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def test_subgroup_saved_online_identity_and_resume(tmp_path: Path):
    sequence = p.ObservationSequence(
        (
            p.SubgroupObservationStage(
                p.SubgroupObservationPlan(
                    column=2,
                    weights=(1, 4),
                    intercepts=(-1.0, 2.0),
                    projection_scale=0.25,
                    interaction_columns=(0,),
                    interaction_weights=((0.5,), (-0.5,)),
                    shock_scales=(0.0, 0.2),
                )
            ),
        )
    )
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=3, signal_features=2, active_features=2),
        count=2,
        group_size=1,
        seed=3,
        max_seconds=60,
        max_bytes=10000000,
        observation=g.OrderedObservationRequest.from_sequence(sequence, seed=7),
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 2
    assert result.failed == 0
    saved = [task for path in sorted(tmp_path.rglob("data-*.zip")) for task in g.load_group(path)]
    with g.OnlineDatasetStream(request) as stream:
        for task in saved:
            item = next(stream)
            torch.testing.assert_close(item.task.inputs, task.inputs, rtol=0, atol=0)
            torch.testing.assert_close(item.task.targets, task.targets, rtol=0, atol=0)
            assert item.task.recipe_json == task.recipe_json
            assert item.task.feature_schema[2].kind == "categorical"
            stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0
