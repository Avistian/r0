"""Local verification for course_proposal."""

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
    return import_module("course_proposal")


def test_class_chooses_one_candidate_before_opening_outcomes(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import json
    import runpy
    from collections import Counter

    source = study.HERE / "recipe-catalog"
    seal = hashlib.sha256((source / "sealed.json").read_bytes()).hexdigest()
    result = study.build(source, seal, tmp_path / "lesson")
    expected = import_module("matched_catalog").read_export(source, seal)
    work = tmp_path / "lesson"
    assert result == expected["sensitivity"]
    assert {p.name for p in work.iterdir()} == {
        "assignment.md",
        "candidates.jsonl",
        "proposal.ipynb",
        "proposal.py",
    }
    raw = (work / "candidates.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 72
    assert {r["key"] for r in rows} == set(expected["rows"])
    assert Counter(r["policy"]["graphs"] for r in rows) == {3500: 24, 5000: 24, 6500: 24}
    keys = {"key", "policy", "counts", "tasks", "pools", "coverage", "replacements"}
    for r in rows:
        assert set(r) == keys
        assert r == {k: expected["rows"][r["key"]][k] for k in keys}
    notebook = json.loads((work / "proposal.ipynb").read_bytes())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"]
            assert cell["execution_count"] is None
    monkeypatch.chdir(work)
    solved = runpy.run_path("proposal.py")
    assert solved["selection"] == result
    for p in work.iterdir():
        if p.suffix != ".jsonl":
            assert result["selected"] not in p.read_text(encoding="utf-8")
    (work / "candidates.jsonl").write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="digest"):
        runpy.run_path("proposal.py")
    with pytest.raises(FileExistsError):
        study.build(source, seal, work)


def test_wrong_decision_cannot_issue_the_student_files(study: ModuleType, tmp_path: Path) -> None:
    source = study.HERE / "recipe-catalog"
    dest = tmp_path / "lesson"
    with pytest.raises(ValueError, match="digest"):
        study.build(source, "0" * 64, dest)
    assert not dest.exists()
