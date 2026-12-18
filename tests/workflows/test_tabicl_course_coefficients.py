"""Local verification for course_coefficients."""

import hashlib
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
    return import_module("course_coefficients")


def test_binary_and_multiclass_share_the_classification_divisor(study: ModuleType) -> None:
    assert study.terms("GBNMTRGB") == [("GB", 4), ("NM", 4), ("TR", 12), ("GB", 4)]
    assert study.terms("GRGREBNM") == [("GR", 6), ("GR", 6), ("EB", 6), ("NM", 6)]


def test_a_missing_predictor_receives_no_weight(study: ModuleType) -> None:
    out = study.tally(["GBNBHMTM", "TRTRGRER"])
    assert out["updates"] == {"classification": 1, "regression": 1}
    assert out["views"]["TR"] == 2
    assert out["twelfths"]["TR"] == 6
    assert out["twelfths"]["GB"] == 3


def test_batching_can_change_the_weights_with_no_change_to_tasks(study: ModuleType) -> None:
    first = study.tally(["GBNRTRHR", "NBHMTMGR"])
    second = study.tally(["NBNRTRHR", "GBHMTMGR"])
    assert first["views"] == second["views"]
    assert first["updates"] == second["updates"] == {"classification": 2, "regression": 2}
    assert first["twelfths"]["GB"] == 12
    assert second["twelfths"]["GB"] == 4


@pytest.mark.parametrize("line", ["", "GB", "GBNMTRGL", "XFGRGMGB", "GB NM TR HR", "GBNMTREBHR"])
def test_require_four_recognized_pairs(study: ModuleType, line: str) -> None:
    with pytest.raises(ValueError, match="four"):
        study.terms(line)


def test_matching_ignores_sources_and_checks_every_task_position(study: ModuleType) -> None:
    study.same_tasks(["GBGMGRGM", "NBTMHRNM"])
    with pytest.raises(ValueError, match="position"):
        study.same_tasks(["GBGMGRGM", "NMTBHRNM"])


def test_repeated_passes_cannot_change_composition(study: ModuleType) -> None:
    with pytest.raises(ValueError, match="pass"):
        study.audit(["NBHMTRER"] * 9999 + ["GBHMTRER"])
    with pytest.raises(ValueError, match="10,000"):
        study.audit(["NBHMTRER"] * 9999)


def test_six_complete_pairs_of_anonymous_batch_records(study: ModuleType) -> None:
    sequence = "GBGMGR" * 3333 + "GB"
    runs = [
        f"{name}-{letter}"
        for name in ("10000", "typed", "blend", "more", "pair", "search")
        for letter in "ab"
    ]
    lines = [",".join(["step", *runs])]
    for step in range(1, 10001):
        start = ((step - 1) % 2500) * 8
        code = sequence[start : start + 8]
        lines.append(",".join([str(step), *(["NBHMTRER"] * 2), *([code] * 10)]))
    data = "\n".join(lines).encode()
    result = study.analyze(data, hashlib.sha256(data).hexdigest())
    counts = result["runs"]["typed-a"]["views"]
    assert counts == {"GB": 13336, "GM": 13332, "GR": 13332}
    assert study.percent(counts, "G", "BM") == 100
    assert study.percent(counts, "T", "R") == 0
    with pytest.raises(ValueError, match="checksum"):
        study.analyze(data + b"\n", hashlib.sha256(data).hexdigest())
    mislabeled = data.replace(b"GBGMGRGB", b"GMGBGRGB", 1)
    with pytest.raises(ValueError, match="position"):
        study.analyze(mislabeled, hashlib.sha256(mislabeled).hexdigest())
