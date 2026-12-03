"""Population-fit responses retain original inputs and exact archived split tables."""

import json
from pathlib import Path

import numpy as np
import pytest

from r0.modules.explorer import ExplorerSession


@pytest.mark.parametrize(
    "preset", ["population-forest-resampling-cpu", "sampled-population-forest-cpu"]
)
def test_population_fit_response_uses_original_inputs_and_retained_trees(
    tmp_path: Path, preset: str
) -> None:
    session = ExplorerSession(tmp_path)
    generated = session.request(
        "generate_training",
        {
            "request_json": Path(f"configs/generation/{preset}.json").read_text(),
            "seed": 0,
            "task_id": 0,
        },
    )
    task = session.task
    assert task is not None
    retained = task.recipe_json
    source = json.loads(retained)["recipe"]
    output = source["nodes"][1]["function"]["outputs"][0]
    assert output["combiner"] == "mean"
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    for row in (0, 7):
        listing = session.request("tree_response", {"row": row})["tree_response"]
        assert listing["components"][0]["baseline_input"] == [
            float(value) for value in task.inputs[row]
        ]
        view = session.request(
            "tree_response",
            {
                "row": row,
                "component": "recipe.nodes[1].function",
                "axes": [{"index": 0, "low": -1.0, "high": 1.0}],
                "points": 3,
            },
        )["tree_response"]
        # Independent direct traversal of the archived float32 split tables.
        for point, actual in zip(view["grid"], view["outputs"], strict=True):
            leaves: list[float] = []
            for tree in output["trees"]:
                node = 0
                while tree["features"][node] >= 0:
                    feature = tree["features"][node]
                    side = (
                        "left"
                        if float(np.float32(point[feature])) <= tree["thresholds"][node]
                        else "right"
                    )
                    node = tree[side][node]
                leaves.append(tree["values"][node][0])
            assert actual[0] == pytest.approx(sum(leaves) / len(leaves))
        assert view["episode_id"] == generated["view"]["episode_id"]
    assert session.task is task
    assert task.recipe_json == retained
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    task.inputs[0, 0] += 1
    with pytest.raises(ValueError, match="replay"):
        session.request("tree_response", {"row": 7})
