"""Compiled snapshots stay replayable and retained soft topology is discoverable."""

import json
from pathlib import Path

import pytest

from r0.modules.explorer import ExplorerSession


def test_catalog_discloses_compiled_snapshots_without_changing_original_requests(tmp_path: Path):
    presets = ExplorerSession(tmp_path).request("request_presets", {})["presets"]
    for key in ("soft-oblique-tree-cpu", "sampled-tree-extension-cpu"):
        item = presets[key]
        assert "compiled network snapshot" in item["label"]
        assert "receipt backed soft tree" in item["inspection_note"]
        assert item["request_json"] == Path(f"configs/generation/{key}.json").read_text()
        assert item["request"]["recipe"]["version"] == "standalone-network-v1"
    soft = presets["receipt-backed-soft-tree-cpu"]
    assert "sampled source topology" in soft["label"]
    controls = json.loads(soft["request"]["construction"]["controls_json"])
    assert controls["topology"] == "tree-extension"
    assert controls["request"]["families"] == ["soft"]


def test_new_soft_choice_retains_receipt_and_source_mass_paths(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    preset = session.request("request_presets", {})["presets"]["receipt-backed-soft-tree-cpu"]
    created = session.request(
        "generate_training", {"request_json": preset["request_json"], "seed": 0, "task_id": 0}
    )
    assert session.task is not None
    episode = session.task.episode_id
    saved = json.loads(session.task.recipe_json)
    assert saved["construction"]["sampled"]["family"] == "soft"
    tree = session.request("tree_workbench", {"indices": [0, 3]})["tree_workbench"]
    assert len(tree["trees"]) == 1
    assert tree["trees"][0]["semantics"]["kind"] == "soft"
    assert tree["trees"][0]["flows"]
    components = session.request("tree_response", {"row": 0})["tree_response"]["components"]
    assert len(components) == 1
    session.request("open", {"archive": created["archive"], "task_id": 0})
    assert session.task.episode_id == episode
    assert session.request("tree_workbench", {"indices": [0, 3]})["tree_workbench"] == tree


def test_larger_caller_caps_admit_without_changing_retained_ensemble_identity(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    preset = session.request("request_presets", {})["presets"]["measured-tree-ensemble-cpu"]
    session.request(
        "generate_training", {"request_json": preset["request_json"], "seed": 0, "task_id": 0}
    )
    default = session.request("tree_workbench", {"indices": [0]})
    larger = session.request(
        "tree_workbench",
        {"indices": [0], "causal_limits": {"nodes": 4096, "working_bytes": 1024**3}},
    )
    assert larger == default
    with pytest.raises(ValueError, match="limit"):
        session.request("tree_workbench", {"indices": [0], "causal_limits": {"nodes": 1}})
