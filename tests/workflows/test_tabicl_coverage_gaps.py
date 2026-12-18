"""Local verification for coverage_gaps."""

import sys
from importlib import import_module
from itertools import combinations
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
    return import_module("coverage_gaps")


def test_rare_neighbors_and_structural_misses_are_distinct(study: ModuleType) -> None:
    import numpy as np

    anchor = np.array([[0.0], [1.0], [2.0], [3.0], [20.0]])
    pool = np.array([[0.0], [1.0], [2.0], [80.0], [80.0], [80.0], [80.0]])
    radius = np.array([3.0, 2.0, 2.0, 3.0, 18.0])
    got = study.reach(anchor, pool, radius)
    # Exhaust all 21 five-element samples. Include a point exactly on the boundary.
    direct = [
        np.min(abs(anchor - pool[list(ids)].T), axis=1) <= radius
        for ids in combinations(range(len(pool)), len(anchor))
    ]
    np.testing.assert_allclose(got["expected"], np.mean(direct, axis=0))
    assert got["full"].tolist() == [True] * 5
    assert got["expected"][-1] == pytest.approx(5 / 7)
    assert not study.reach(anchor, pool, radius - 0.01)["full"][-1]
    with pytest.raises(ValueError, match="population"):
        study.reach(anchor, pool[:4], radius)


def test_descriptor_omissions_recompute_the_anchor_radius(study: ModuleType) -> None:
    import numpy as np

    a = np.zeros((5, 8))
    a[:, 0] = [1, 2, 3, 5, 20]
    b = a.copy()
    b[:, 0] += 90
    measures = study.compare(a, {"native": a, "new": b})
    assert measures["new"]["primary"] == 0
    assert measures["new"]["omit"]["width"] == 1
    assert measures["new"]["omit"]["tail"] == 0
    assert measures["native"]["primary"] == 1
    for v in measures.values():
        assert v["expected"] == v["full"] == v["primary"]
    with pytest.raises(ValueError, match="nonfinite"):
        study.compare(a, {"new": b * np.nan})
    with pytest.raises(ValueError, match="anchor"):
        study.compare(a[:3], {"new": b})


def test_each_group_accounts_for_its_denominator(study: ModuleType) -> None:
    import numpy as np

    x = np.zeros((9, 8))
    x[:, 0] = [2, 4, 5, 16, 17, 64, 65, 66, 800]
    x[:, 2] = [0, 0.25, 0.5] * 3
    x[-1, 4] = 0.03
    g = study.groups(x)
    assert [int(g[k].sum()) for k in ("narrow", "small", "medium", "wide")] == [2, 2, 2, 3]
    assert [int(g[k].sum()) for k in ("none", "few", "many")] == [3, 3, 3]
    assert int(g["complete"].sum()) == 8
    assert int(g["missing"].sum()) == 1
    s = study.compare(x, {"native": x})
    assert s["native"]["groups"]["wide"] == [3, 3, 3]
    study.confirm(s, {"native": {"clf": 1.0}}, "clf")
    with pytest.raises(ValueError, match="replay"):
        study.confirm(s, {"native": {"clf": 0.8}}, "clf")
    with pytest.raises(ValueError, match="population"):
        study.confirm(s, {}, "clf")


def test_unequal_panels_use_panel_means_and_keep_pooled_counts(study: ModuleType) -> None:
    import numpy as np

    a = np.zeros((8, 8))
    b = a.copy()
    b[:, 0] = 18
    small = study.compare(a[:4], {"fixed": a})
    large = study.compare(b, {"fixed": a})
    results = [small, large] * 16
    got = study.summarize(results)["fixed"]
    assert got["primary"] == got["expected"] == got["full"] == 0.5
    assert got["groups"]["none"] == [192, 64, 64]
    assert got["groups"]["wide"] == [0, 0, 0]
    assert got["omit"]["width"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(results[1:])
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize([{}, *results[1:]])
