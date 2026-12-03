"""Explorer random previews agree with the actual online generation stream."""

import json
from pathlib import Path

import pytest
import torch

from r0.modules.explorer import ExplorerSession
from r0.modules.generation import OnlineDatasetStream, load_group, load_request


def test_training_preview_matches_online_stream_and_saved_reopen(tmp_path: Path) -> None:
    session = ExplorerSession(tmp_path)
    defaults = session.request("training_defaults", {})
    assert defaults["request"] == json.loads(Path(defaults["source"]).read_text())
    result = session.request(
        "generate_training",
        {
            "request_json": json.dumps(defaults["request"]),
            "seed": "27",
            "task_id": "0",
            "max_seconds": 60,
        },
    )
    request_path = tmp_path / "training-request.json"
    request_path.write_text(result["training_request_json"])
    request = load_request(request_path)
    assert request.count == 1
    assert request.start == 0
    saved = next(iter(load_group(tmp_path / result["archive"])))
    with OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        assert item.task_id == 0
        assert item.task.recipe_json == saved.recipe_json
        assert torch.equal(item.task.inputs, saved.inputs)
        assert torch.equal(item.task.targets, saved.targets)
        assert torch.equal(item.task.scores, saved.scores)
        assert torch.equal(item.task.context_indices, saved.context_indices)
        assert torch.equal(item.task.query_indices, saved.query_indices)
        stream.acknowledge(item.task_id, used_for_training=False)
    reopened = ExplorerSession(tmp_path).request(
        "open", {"archive": result["archive"], "task_id": 0}
    )
    assert reopened["view"] == result["view"]
    with pytest.raises(ValueError, match="JSON object"):
        session.request("generate_training", {"request_json": "[]"})
    assert session.request("view", {})["view"]["episode_id"] == saved.episode_id
