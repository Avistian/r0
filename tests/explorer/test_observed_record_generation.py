"""Generate preserves ordered observation receipts instead of discarding them."""

import json
from pathlib import Path

import pytest
import torch

from r0.modules.explorer import ExplorerSession


def test_observed_record_generate_replays_and_rejects_tampered_receipt(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    case = session.request("learning_flows", {})["learning_flows"]["cases"]["affine_clip"]
    session.request("generate", {"record_json": case["record_json"], "max_seconds": 30})
    assert session.task is not None
    assert session.task.episode_id == case["episode_id"]
    assert torch.all(session.task.inputs[:, 1] == 3.0)
    assert json.loads(session.task.recipe_json) == json.loads(case["record_json"])
    previous = session.task
    record = json.loads(case["record_json"])
    record["observation"]["source_binding"] = "tampered"
    with pytest.raises(ValueError, match="observation receipt"):
        session.request("generate", {"record_json": json.dumps(record), "max_seconds": 30})
    assert session.task is previous
    for observation in (
        {"version": "legacy-observation"},
        {**json.loads(case["record_json"])["observation"], "latent_provenance": "driver"},
    ):
        record = {**json.loads(case["record_json"]), "observation": observation}
        with pytest.raises(ValueError, match="saved archive"):
            session.request("generate", {"record_json": json.dumps(record)})
        assert session.task is previous
    archive = session.archive
    session.request("open", {"archive": archive, "task_id": 23})
    assert session.task is not None
    assert session.task.episode_id == case["episode_id"]
    session.request("generate", {"record_json": case["record_json"], "max_seconds": 30})
    assert session.task.episode_id == case["episode_id"]
