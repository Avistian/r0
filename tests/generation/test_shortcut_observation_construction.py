"""Synthetic shortcuts uses the real shared saved and online construction path."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize(
    ("task_type", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 3)]
)
def test_shortcut_construction_saved_online_identity_and_resume(
    tmp_path: Path, task_type: str, classes: int
):
    root = Path(__file__).resolve().parents[2]
    request = g.load_request(root / "configs/generation/support-shortcuts-cpu.json")
    assert isinstance(request.recipe, p.LinearRecipe)
    request = replace(request, recipe=replace(request.recipe, task_type=task_type, classes=classes))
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
            stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0
