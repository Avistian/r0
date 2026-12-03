"""Saved example requests retain their original numerical JSON representation."""

import json
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def test_request_catalog_preserves_small_original_documents_and_groups(tmp_path: Path) -> None:
    presets = ExplorerSession(tmp_path).request("request_presets", {})["presets"]
    root = Path("configs/generation")
    files = set(root.glob("*tree*.json")) | set(root.glob("*forest*.json"))
    files |= set(root.glob("spatial-*.json"))
    observations = {
        path for path in root.glob("*.json") if json.loads(path.read_text()).get("observation")
    }
    files |= observations
    # The 60,000-row/900-second qualification request is not a quick-start preset.
    files = {path for path in files if path.name != "tabicl-large-tree-cpu.json"}
    assert set(presets) == {path.stem for path in files}
    for path in files:
        preset = presets[path.stem]
        expected_group = "Trees and forests"
        if path.name.startswith("spatial-"):
            expected_group = "Spatial tasks"
        elif path in observations and not any(word in path.name for word in ("tree", "forest")):
            expected_group = "Observations and missingness"
        assert preset["group"] == expected_group
        assert preset["source"] == str(path)
        assert preset["request_json"] == path.read_text()
        assert preset["request"] == json.loads(path.read_text())


def test_failed_preview_readout_keeps_previous_active_dataset(tmp_path: Path) -> None:
    class ReadoutFailure(ExplorerSession):
        fail = False

        def request(self, action: str, data: dict[str, Any]) -> dict[str, Any]:
            if action == "view" and self.fail:
                raise ValueError("readout failed")
            return super().request(action, data)

    session = ReadoutFailure(tmp_path)
    original = session.request(
        "generate", {"recipe": {"rows": 16, "context_rows": 8}, "seed": 2, "task_id": 0}
    )
    document = {
        "recipe": {"rows": 16, "context_rows": 8},
        "seed": 2,
        "count": 1,
        "max_seconds": 30,
        "max_bytes": 1000000,
    }
    session.fail = True
    with pytest.raises(ValueError, match="readout failed"):
        session.request(
            "generate_training", {"request_json": json.dumps(document), "seed": 3, "task_id": 1}
        )
    session.fail = False
    assert session.request("view", {}) == original


def test_coverage_receipt_preserves_large_browser_identities(tmp_path: Path) -> None:
    source_id = 2**53 + 4
    seed = 2**60 + 3
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8),
        27,
        1,
        30,
        2_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    plan = g.CoveragePlan(
        (g.CoverageStratum("only", request, weight=1),), total=3, start=source_id, shard_size=1
    )
    result = ExplorerSession(tmp_path).request(
        "generate_training", {"request_json": plan.to_json(), "seed": str(seed), "task_id": "0"}
    )
    receipt = result["coverage_preview"]
    assert receipt["source_seed"] == str(seed)
    assert receipt["seed_override"] == str(seed)
    assert receipt["task_id"] == str(source_id)
    assert receipt["allocations"][0]["start"] == str(source_id)
    effective = json.loads(result["training_request_json"])
    assert effective["seed"] == seed
    assert effective["start"] == source_id
