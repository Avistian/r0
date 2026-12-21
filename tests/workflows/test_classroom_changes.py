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
