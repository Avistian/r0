"""A compiled profile is an ordinary saved/online ordered-observation request."""

from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def test_realism_profile_archive_online_identity(tmp_path: Path):
    profile = p.RealismProfile(
        "HARD",
        missing_rate=(0.1, 0.1),
        tail_scale=(0.2, 0.2),
        confounding=(0.3, 0.3),
        shortcut_fraction=(1.0, 1.0),
        shortcut_strength=(0.5, 0.5),
        shift=(0.6, 0.6),
    )
    layout = p.RealismLayout(
        columns=(0,),
        shortcut_columns=(1,),
        student_df=3.0,
        query_multiplier=-0.5,
        shortcut_noise=0.1,
    )
    sequence, receipt = p.realize_realism_profile(profile, layout, seed=7, batch_index=2)
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=3,
        count=1,
        group_size=1,
        max_seconds=60,
        max_bytes=8000000,
        observation=g.OrderedObservationRequest.from_sequence(sequence, seed=7),
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    task = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    with g.OnlineDatasetStream(request) as stream:
        item = next(stream)
        torch.testing.assert_close(item.task.inputs, task.inputs, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(item.task.targets, task.targets, rtol=0, atol=0)
        stream.acknowledge(item.task_id, used_for_training=False)
    assert p.validate_realism_realization(receipt) == sequence
    assert g.run_generation(request, tmp_path).attempted == 0
