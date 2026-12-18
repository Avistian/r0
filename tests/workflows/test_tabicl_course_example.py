"""Local verification for course_example."""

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
    return import_module("course_example")


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_a_new_rule_changes_only_the_known_answers(study: ModuleType, task: str) -> None:
    base = study.example(task)
    n = 6
    original = study.problem(base, n, False)
    changed = study.problem(base, n, True)
    assert changed.context == original.context == base.context[:n]
    assert original.context_targets == base.context_targets[:n]
    assert original.queries == changed.queries == base.queries
    assert changed.classes == original.classes == base.classes
    assert changed.context_targets == tuple(
        study.transform(t, base.classes) for t in original.context_targets
    )
    assert all(
        a != b for a, b in zip(original.context_targets, changed.context_targets, strict=True)
    )
    assert len(study.answers(changed, True)) == len(base.queries)


def test_wrong_context_size_and_unknown_query_values_are_rejected(study: ModuleType) -> None:
    base = study.example("binary")
    for n in (0, 7, 73):
        with pytest.raises(ValueError, match="context length"):
            study.problem(base, n, False)
    with pytest.raises(ValueError, match="unmatched"):
        study.check([[0.1, 0.9]], [[0.1, 0.8]])
    assert study.check([[0.25, 0.75]], [[0.25, 0.75]]) == 0.0


@pytest.mark.parametrize("fault", ["duplicate", "omission", "modified", "path", "alias"])
def test_verify_every_example_and_nested_program(
    study: ModuleType, tmp_path: Path, fault: str
) -> None:
    import hashlib
    import json

    state = {"condition": "v2-10000-a", "fingerprint": "123", "schedule_sha256": "abc"}
    report = {
        **state,
        "reservations": [{"fingerprint": state["fingerprint"], "planned": True, "end": 10000}],
        "steps": 10000,
    }
    names = ["predictor.json", "classification.npz", "regression.npz", "r0/model.py"]
    names.extend(f"{t}{s}.json" for t in study.TASKS for s in ("", "-expected"))
    lines: list[str] = []
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({**state, "diagnostic_only": True}))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}\n")
    manifest = tmp_path / "SHA256SUMS"
    manifest.write_text("".join(lines))
    assert study.verify_files(tmp_path, report) == {**state, "diagnostic_only": True}
    if fault == "duplicate":
        lines.append(lines[-1])
    elif fault == "omission":
        lines.pop()
    elif fault == "modified":
        (tmp_path / "r0/model.py").write_text("changed")
    elif fault == "path":
        lines.append(lines[-1].replace("  ", "  r0/../"))
    else:
        (tmp_path / "r0/model.py").unlink()
        (tmp_path / "r0/model.py").symlink_to(tmp_path / names[0])
    manifest.write_text("".join(lines))
    with pytest.raises(ValueError, match="example"):
        study.verify_files(tmp_path, report)
