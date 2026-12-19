"""Local verification for course_lab."""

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
    return import_module("course_lab")


def fixture(study: ModuleType, all_models: bool = True) -> bytes:
    import csv
    import io

    names = study.replay.NAMES if all_models else ("10000", "typed")
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    columns = [f"{k}_{n}" for k in names for n in "ab"]
    writer.writerow(["number", "task", "constant", "tree", "released", *columns])
    tasks = ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
    for i, task in enumerate(tasks):
        # The highest mean trades away too much regression performance.
        vals: list[float] = []
        for k in names:
            score = 0.1
            if k == "typed":
                score = 0.2
            if k == "search":
                score = 0.01 if task == "regression" else 0.45
            for letter in "ab":
                v = score + (0.002 if letter == "a" else -0.002) * (i % 7)
                vals.append((1 - v) / (1 + v))
        writer.writerow([i + 1, task, 1, 0.55, 0.25, *vals])
    return f.getvalue().encode()


def test_exercises_and_printable_script_reproduce_a_guarded_choice(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import json

    raw = fixture(study)
    digest = hashlib.sha256(raw).hexdigest()
    outputs = tmp_path / "lesson"
    study.build(raw, digest, outputs)
    text = (outputs / "workshop.py").read_text()
    notebook = json.loads((outputs / "workshop.ipynb").read_text())
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    assert len({c["id"] for c in cells}) == len(cells)
    monkeypatch.chdir(outputs)
    results = study.replay.analyze(raw)
    assert results["ranking"][0] == "search"
    assert results["choice"] == "typed"
    assert (outputs / "errors.csv").read_bytes() == raw
    for blocks in ([text], [c["source"] for c in cells if c["cell_type"] == "code"]):
        ns: dict[str, object] = {}
        for source in blocks:
            exec(compile(source, "workshop", "exec"), ns)
        assert ns["decision"] == results["choice"]
        assert ns["clear"] is False
        assert ns["ranking"] == results["ranking"]
        assert ns["omit_counts"] == results["omit"]
        assert ns["resample_counts"] == results["resample"]
    (outputs / "errors.csv").write_bytes(raw.replace(b"0.55", b"0.56"))
    with pytest.raises(ValueError, match="digest"):
        exec(compile(text, "workshop", "exec"), {})


def test_lesson_rejects_an_incomplete_study_or_unverified_matrix(
    study: ModuleType, tmp_path: Path
) -> None:
    import hashlib

    folder = tmp_path / "missing"
    raw = fixture(study, False)
    with pytest.raises(ValueError, match="digest"):
        study.build(raw, "0" * 64, folder)
    with pytest.raises(ValueError, match="six"):
        study.build(raw, hashlib.sha256(raw).hexdigest(), folder)
    assert not folder.exists()
