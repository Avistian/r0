"""Local verification for matched_catalog."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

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
    return import_module("matched_catalog")


def challenger(k: int, shape: float = 0.6, *, narrow: int = 450) -> dict[str, Any]:
    matched_coverage = import_module("matched_coverage")

    full = {"shape": shape, "shape_q10": 0.5, "behavior": 0.8, "joint": 0.4}
    inputs = {
        "classification": {**full, "behavior": 0.7},
        "regression": {**full, "joint": 0.3},
    }
    profile = {
        "counts": dict(
            typed=6500,
            missing=1800,
            narrow=narrow,
            wide=800,
            imbalanced=1667,
            simple=166,
            two_levels=33,
            masked=0,
        ),
        "tasks": {t: {"hard": 250, "useful": 1667} for t in ("binary", "multiclass", "regression")},
        "pools": {"fresh": k, "history": 10000 - k},
    }
    return matched_coverage.compare(
        profile, inputs, dict(typed=1001, blend=1000, more=1000, pair=1000)
    )


def test_recover_weaker_component_and_each_guard(study: ModuleType) -> None:
    result = study.check(challenger(3500))
    assert tuple(result) == ("shape", "behavior", "joint", "shape_q10", "breadth")
    assert tuple(result.values()) == pytest.approx((0.6, 0.7, 0.3, 0.5, 1.0))
    altered = challenger(3500, narrow=149)
    assert study.check(altered)["breadth"] < 1
    altered["violations"] = []
    with pytest.raises(ValueError, match="different rule"):
        study.check(altered)
    for field in ("breadth", "score"):
        wrong = challenger(3500)
        wrong[field] -= 0.01
        with pytest.raises(ValueError, match="different rule"):
            study.check(wrong)


def test_weight_sensitivity_keeps_exclusions_and_names_the_closest_margin(
    study: ModuleType,
) -> None:
    grid = {
        "a": challenger(3500, shape=0.8),
        "b": challenger(3500, shape=0.9),
        "c": challenger(3500, shape=1.0, narrow=149),
    }
    summary = study.sensitivity(grid)
    assert summary["selected"] == "b"
    assert summary["margin"] == pytest.approx(0.035)
    assert summary["omit"]["shape"] == "a"
    assert set(summary["omit"].values()) == {"a", "b"}
    assert summary["failures"] == {"narrow": 1}
    with pytest.raises(ValueError, match="eligible"):
        study.sensitivity({"c": grid["c"]})


def test_split_rebuilds_the_exact_grid_and_rejects_reordering(
    study: ModuleType, tmp_path: Path
) -> None:
    import hashlib
    import json

    design = import_module("matched_design")
    source = tmp_path / "source"
    source.mkdir()
    rows: list[dict[str, Any]] = []
    for i, (name, policy) in enumerate(design.policies()):
        row = challenger(policy["graphs"], shape=0.5 + i / 200)
        rows.append(dict(row, key=name, policy=policy, index_sha256=f"{i:064x}"))
    raw = b"".join((json.dumps(r, sort_keys=True) + "\n").encode() for r in rows)
    (source / "grid.jsonl").write_bytes(raw)
    seal = {
        "diagnostic_only": True,
        "search": dict(
            selected=rows[-1],
            eligible=72,
            evaluated=72,
            grid_sha256=hashlib.sha256(raw).hexdigest(),
        ),
        "populations": {"search": {"index_sha256": rows[-1]["index_sha256"]}},
    }
    path = source / "sealed.json"
    path.write_text(json.dumps(seal))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    target = tmp_path / "copy"
    result = study.export(source, digest, target)
    actual = study.read_export(target, digest)
    assert actual == result
    assert len(actual["rows"]) == 72
    assert actual["sensitivity"]["selected"] == rows[-1]["key"]
    reader = import_module("course_book")
    rendered = reader.build(reader.HERE, catalog=target, seal=digest)
    for element in ("coverage", "recipes", "admission", "recipeScore", "hitCount"):
        assert rendered.count(f'id="{element}"') == 1
    assert 'href="#recipes"' in rendered
    assert digest in rendered
    part = next(target.glob("*.jsonl"))
    part.write_bytes(b"".join(reversed(part.read_bytes().splitlines(keepends=True))))
    with pytest.raises(ValueError, match="digest"):
        study.read_export(target, digest)
    with pytest.raises(ValueError, match="digest"):
        reader.build(reader.HERE, catalog=target, seal=digest)
