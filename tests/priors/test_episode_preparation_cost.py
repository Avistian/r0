"""Continuous episode conversion keeps validation without a Python decoder per cell."""

import cProfile
import pstats

import pytest

from r0.modules import priors as p


def test_continuous_episode_preparation_batches_numeric_decoding() -> None:
    task = p.generate_task(
        p.LinearRecipe(rows=128, context_rows=96, features=8), seed=33, task_id=0
    )
    profile = cProfile.Profile()
    with profile:
        episode = task.episode()
    assert len(episode.context) == 96
    assert len(episode.queries) == 32
    scalar_decodes = sum(
        int(entry.ncalls.split("/")[0])
        for name, entry in pstats.Stats(profile).get_stats_profile().func_profiles.items()
        if entry.file_name.endswith("training_features.py") and name == "decode"
    )
    assert scalar_decodes == 0
    task.inputs[0, 0] = float("nan")
    with pytest.raises(ValueError, match="observed numeric feature must be finite"):
        task.episode()
