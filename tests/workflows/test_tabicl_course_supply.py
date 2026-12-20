"""Exercise the same offline evidence reader that students use."""

import shutil
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).parents[2]
EVIDENCE = ROOT / "docs/verification/graph-supply"


@pytest.fixture
def lesson(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(ROOT / "docs/verification/issue367/tabicl"), *sys.path])
    return import_module("course_supply")


def test_time_weighted_gate_and_linked_window(lesson: ModuleType) -> None:
    data = lesson.load(EVIDENCE, {})
    assert round(data["live"]["mfu"], 2) == 9.56
    assert round(data["live"]["wait"], 3) == 0.053
    assert round(data["resident"]["mfu"], 2) == 9.40
    assert data["live"]["tables"] == 508
    assert data["linked"]["tables"] == 12000
    assert data["linked"]["graphs"] == 8953
    assert len(data["sizes"]) == 9
    assert data["sizes"][-1]["width"] == 11
    assert data["parity"]["attempts"] == 5235
    assert data["parity"]["comparable"] == 4887
    assert data["parity"]["flips"] == 0
    assert data["parity"]["max_ks"] == pytest.approx(1 / 4096)
    assert len(data["mechanisms"]) == 100


def test_rejects_replaced_profile(lesson: ModuleType, tmp_path: Path) -> None:
    for name in lesson.SEALS:
        shutil.copyfile(EVIDENCE / name, tmp_path / name)
    item = tmp_path / "gate-summary.csv"
    item.write_bytes(item.read_bytes().replace(b"9.555599035", b"39.555599035"))
    with pytest.raises(ValueError, match="gate-summary.csv"):
        lesson.load(tmp_path, {})


def test_course_navigation_and_offline_sources(
    lesson: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    for rel in ("scripts", "scripts/mixture366", "scripts/mixture367"):
        monkeypatch.setattr(sys, "path", [str(ROOT / rel), *sys.path])
    book = import_module("course_book")
    html = book.build(book.HERE)
    assert 'href="#supply"' in html
    assert 'id="supply"' in html
    assert 'id="supplyShape"' in html
    assert 'id="supplyTarget"' in html
    assert all(digest in html for digest in lesson.SEALS.values())
    assert "fetch(" not in html
    assert "<script src=" not in html
