"""The production row envelope is explicit and leaves the research version intact."""

from dataclasses import asdict

import pytest
import torch

from r0.modules import priors as p


def test_production_row_envelope_roundtrips_and_replays() -> None:
    with pytest.raises(ValueError, match="invalid sizes"):
        p.LinearRecipe(rows=60_000)
    recipe = p.LinearRecipe(
        version="linear-production-v1",
        rows=60_000,
        context_rows=48_000,
        features=256,
        signal_features=256,
        active_features=16,
    )
    restored = p.recipe_from_dict(asdict(recipe))
    assert isinstance(restored, p.LinearRecipe)
    assert restored == recipe
    task = p.generate_linear(recipe, seed=13, task_id=5)
    assert tuple(task.inputs.shape) == (60_000, 256)
    assert len(task.context_indices) == 48_000
    assert bool(torch.isfinite(task.inputs).all())
    assert bool(torch.isfinite(task.targets).all())
    replay = p.generate_linear(restored, seed=13, task_id=5)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)


def test_wide_rows_and_columns_require_explicit_v2() -> None:
    for version in ("linear-v1", "linear-production-v1", "tabicl-large-row-carrier-v1"):
        with pytest.raises(ValueError, match="invalid sizes"):
            p.LinearRecipe(version=version, features=257)
    for rows, features in ((60_001, 512), (60_000, 513)):
        with pytest.raises(ValueError, match="invalid sizes"):
            p.LinearRecipe(version="linear-production-v2", rows=rows, features=features)
