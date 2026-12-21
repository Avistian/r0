"""Reproduce the teaching calculation independently from the architecture analysis code."""

import csv
import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).parents[2] / "docs" / "verification"
DATA = ROOT / "issue35"


@pytest.fixture
def classroom(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(ROOT / "issue367/tabicl/course"), *sys.path])
    return import_module("paired_changes")


def test_first_medium_lead_and_omissions(classroom: ModuleType):
    first = DATA / "medium/errors-5000.csv"
    second = DATA / "medium/errors-10000.csv"
    expected = json.loads((DATA / "medium/decision.json").read_text())
    for arm, result in classroom.read(first, second, intervals=True).items():
        decision = expected["cells"][arm]
        assert result["score"] == pytest.approx(decision["skill"]["overall"], abs=1e-12)
        assert result["lead"] == pytest.approx(decision["vs_control"]["overall"], abs=1e-12)
        assert result["ci95"] == pytest.approx(decision["vs_control"]["ci95"], abs=1e-12)
        assert result["seed_leads"] == pytest.approx(decision["vs_control"]["per_seed"], abs=1e-12)
        if arm == "latent-row":
            assert result["low"][0] == 3
            assert result["low"][1] == pytest.approx(-0.00253, abs=0.000005)


def test_refuse_shifted_targets_and_missing_pairs(classroom: ModuleType, tmp_path: Path):
    first = DATA / "medium/errors-5000.csv"
    with first.open() as f:
        rows = list(csv.DictReader(f))
    path = tmp_path / "edit.csv"
    rows[0]["simple"] = "0.125"
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="paired"):
        classroom.read(first, path)
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[1:])
    with pytest.raises(ValueError, match="48"):
        classroom.read(first, path)


def test_continuation_differential_and_predeclared_adjustment(classroom: ModuleType):
    first = DATA / "medium/errors-10000.csv"
    second = DATA / "extended/errors-5000.csv"
    changes = json.loads((DATA / "extended/changes.json").read_text())["contrast"]
    expected = json.loads((DATA / "extended/decision.json").read_text())
    contrast = classroom.read(first, second, intervals=True)
    assert set(contrast) == {"axial", "latent-row"}
    for arm, result in contrast.items():
        cell = expected["cells"][arm]
        effect = cell["vs_control"]
        assert result["score"] == pytest.approx(cell["skill"]["overall"], abs=1e-12)
        for actual, field in (
            ("lead", "overall"),
            ("ci95", "ci95"),
            ("ci9875", "family_ci"),
            ("seed_leads", "per_seed"),
        ):
            assert result[actual] == pytest.approx(effect[field], abs=1e-12)
        for key in ("gain", "change_in_lead"):
            assert result[key] == pytest.approx(changes[arm][key]["overall"], abs=1e-12)
        sensitivity = changes[arm]["influence"]
        assert result["reversals"] == sensitivity["reversals"]
        for bound, name in (("low", "lowest"), ("high", "highest")):
            assert result[bound][0] == sensitivity[name]["number"]
            assert result[bound][1] == pytest.approx(sensitivity[name]["after_omission"], abs=1e-12)
