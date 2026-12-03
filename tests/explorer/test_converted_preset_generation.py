"""Published converter presets must construct and replay at the failing shared-choice seed."""

import json
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


@pytest.mark.parametrize(
    "name",
    [
        "Typed categorical converter pipelines",
        "Typed converters + innovations (r0 extension)",
    ],
)
def test_converter_picker_presets_generate_and_replay_seed17(tmp_path: Path, name: str) -> None:
    session = ExplorerSession(tmp_path)
    examples = session.request("construction_examples", {})["examples_json"]
    controls = json.loads(examples[name])
    source = g.GraphConstruction(json.dumps(controls), 17).build(p.CausalLimits())
    task = p.generate_task(source, seed=23, task_id=29)
    assert tuple(task.inputs.shape) == (64, 3)
    assert task.targets.shape[0] == 64
    assert torch.isfinite(task.inputs).all()
    record = json.loads(task.recipe_json)
    replay = p.generate_task(p.recipe_from_dict(record["recipe"]), seed=23, task_id=29)
    assert replay.episode_id == task.episode_id
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.targets, task.targets)
    assert not list(tmp_path.iterdir())
