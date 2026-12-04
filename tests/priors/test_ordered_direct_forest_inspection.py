"""Ordered inspection accepts the direct forest's exact, intentionally minimal header."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def test_ordered_direct_forest_retains_original_rows_and_replays_archive(tmp_path: Path) -> None:
    request = g.load_request(Path("configs/generation/direct-forest-cpu.json"))
    assert type(request.recipe) is p.DirectForestRecipe
    recipe = replace(
        request.recipe, features=replace(request.recipe.features, categorical_fraction=(0.0, 0.0))
    )
    source = p.generate_task(recipe, seed=31, task_id=0)
    observed = p.observe_sequence(
        source,
        p.ObservationSequence(
            (
                p.MeasurementObservationStage(
                    (p.MeasurementStage("affine", (0,), (("scale", -2.0), ("shift", 3.0))),)
                ),
                p.MaskObservationStage(p.MissingnessPlan("mcar", (1,), probability=0.25)),
            )
        ),
        seed=103,
    )
    graph = p.explain_generation(observed, [7, 2])
    assert graph["rows"] == [7, 2]
    assert any(node["id"].startswith("source-") for node in graph["nodes"])
    path = tmp_path / "ordered-forest.zip"
    g.save_group(path, [(0, observed)], max_bytes=8_000_000)
    restored = next(g.load_group(path))
    assert p.explain_generation(restored, [7, 2]) == graph
    bad = observed.targets.clone()
    bad[15] = (bad[15] + 1) % len(observed.classes)
    with pytest.raises(ValueError, match="ordered observation output tensors or schema differ"):
        p.explain_generation(replace(observed, targets=bad), [7, 2])
    torch.testing.assert_close(source.targets, observed.targets, rtol=0, atol=0)
