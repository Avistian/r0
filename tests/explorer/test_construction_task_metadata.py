"""Preset sidebar geometry is available without sampling a mechanism."""

from pathlib import Path

from r0.modules.explorer import ExplorerSession


def test_catalog_task_metadata_uses_source_controls_and_marks_pending_targets(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    examples = session.request("construction_examples", {})
    literal = {
        "Explicit causal graph": (64, 2),
        "Typed categorical converter pipelines": (64, 3),
        "Topology hyperprior: authored linear": (16, 1),
        "Native mixed graph (sampled domains)": (64, 3),
        "Native heterogeneous vector graph": (64, 4),
    }
    for name, raw in examples["examples_json"].items():
        info = session.request("construction_task", {"controls_json": raw})
        task = info["task"]
        assert task["rows"] >= 16
        assert task["features"] >= 1
        if name in literal:
            assert (task["rows"], task["features"]) == literal[name]
        if examples["examples"][name]["topology"] in ("sampled-native", "sampled-native-vector"):
            assert info["target_pending"] is True
    assert session.task is None
    assert not list(tmp_path.iterdir())
