"""Local verification for scale_learning."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("scale_learning")


def test_only_verified_initial_state_can_justify_a_fresh_restart(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from unittest.mock import Mock

    root = tmp_path / "interrupted"
    root.mkdir()
    raw = b"input"
    manifest: dict[str, str] = {}
    files = ("checkpoint.pt", "audit.json", "metrics.jsonl", "schedule.json")
    for filename in files:
        p = root / filename
        p.write_bytes(raw)
        manifest[filename] = study.reference_resume.digest(p)
    (root / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "call.json").write_text(json.dumps({"call_id": "fc-123"}))
    verify = Mock(return_value="initial")
    monkeypatch.setattr(study.reference_resume, "check_state", verify)
    study.zero_restart(root, {}, raw, "initial")
    verify.assert_called_once_with(root, {}, 0)
    with pytest.raises(ValueError, match="initial"):
        study.zero_restart(root, {}, raw, "other")
    with pytest.raises(ValueError, match="initial"):
        study.zero_restart(root, {"continuation": {}}, raw, "initial")
    (root / "checkpoint.pt").write_bytes(b"edited")
    with pytest.raises(ValueError, match="initial"):
        study.zero_restart(root, {}, raw, "initial")
