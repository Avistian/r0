"""Cross-check the shareable lesson against the three prepared schedules."""

import json
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[2]
ARTIFACT = ROOT / "docs" / "verification" / "pretrain"


@pytest.fixture
def lesson(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return runpy.run_path(str(ARTIFACT / "course.py"))


def test_scenarios_are_self_contained_and_bind_the_pricing_limit(lesson: dict[str, Any]) -> None:
    html: str = lesson["render"]()
    encoded = html.split('<script type="application/json" id="evidence">')[1].split("</script>")[0]
    data = json.loads(encoded)
    assert data["cap"] == 1250
    assert "Paid submission locked" in html
    assert "default-src 'none'" in html
    assert not any(
        token in html
        for token in ("@STYLE@", "@SCRIPT@", "@DATA@", "https://", "fetch(", "/home/", '.pt"')
    )
    items = data["plans"]
    assert [r["plan"]["tables"] for r in items] == [40000000, 45000000, 50000000]
    for i, record in enumerate(items):
        p = record["plan"]
        w = record["width"]
        assert p["status"] == "PLAN_ONLY"
        assert p["base_usd"] < float(p["planned_reservations_usd"])
        for scenario in ("original", "keep_anchors", "hard_256", "proportional_256"):
            assert (float(w[scenario]["maximum_usd"]) <= data["cap"]) == (i == 0)
        assert 0.006 < w["changed"] / p["tables"] < 0.007
        assert p["stages"][2]["exact"] == 200
        assert 420 < p["stages"][0]["per_second_at_peak"] * 0.30 < 435
    assert [s["datasets"] for s in data["reviews"]] == [9, 48]
    assert data["reviews"][1]["skill"] == pytest.approx(0.363588086)
    assert sum(r["tables"] for r in data["cpu"]) == 13600


def test_target_size_rises_as_the_specialist_rate_falls(lesson: dict[str, Any]) -> None:
    ticks = lesson["data"]()["ticks"]
    for phase in "ABC":
        stage = ticks[phase]
        path = stage["path"]
        assert len(path) == 101
        assert path[1][2] == max(x[2] for x in path) == stage["peak"]
        assert path[100][2] == pytest.approx(1e-7)
        for j in (0, 1):
            delta = path[-1][j] - path[0][j]
            assert (path[50][j] - path[0][j]) / delta == pytest.approx(0.0640625)
    assert ticks["B"]["path"][0][:2] == ticks["A"]["path"][-1][:2]
    assert ticks["C"]["path"][0][:2] == ticks["B"]["path"][-1][:2]
    assert ticks["C"]["height"] == 60000


def test_course_refuses_to_mix_different_size_evidence(
    lesson: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for source in ("plan-40.json", "width-45.json"):
        (tmp_path / source.replace("45", "40")).write_bytes((ARTIFACT / source).read_bytes())
    monkeypatch.setitem(lesson["candidate"].__globals__, "HERE", tmp_path)
    with pytest.raises(ValueError, match="inconsistent plan"):
        lesson["candidate"](40000000)


@pytest.mark.parametrize(
    ("total", "hours", "slower", "fast", "reviews"),
    [
        (40_000_000, 161.508, 184.817, 75, 7.821),
        (45_000_000, 181.938, 208.203, 84, 7.902),
        (50_000_000, 202.267, 231.469, 94, 7.992),
    ],
)
def test_worker_hours_are_separate_from_offline_scoring(
    lesson: dict[str, Any], total: int, hours: float, slower: float, fast: int, reviews: float
) -> None:
    candidate = lesson["candidate"](total)
    metrics = candidate["duration"]
    assert metrics["worker_h"] == pytest.approx(hours, abs=0.001)
    assert metrics["slower_h"] == pytest.approx(slower, abs=0.001)
    assert sum(metrics["stage_h"]) == pytest.approx(metrics["worker_h"])
    assert metrics["fast_checks"] == fast
    assert metrics["cpu_h"] == pytest.approx(reviews, abs=0.001)
    assert metrics["full_h"]["C"] == pytest.approx(6.058, abs=0.001)
    assert metrics["slower_h"] / metrics["worker_h"] == pytest.approx(
        candidate["plan"]["stress_usd"] / candidate["plan"]["base_usd"]
    )
    html = lesson["render"]()
    for control in ("gap", "calendar", "worker-hours", "cpu-hours"):
        assert f'id="{control}"' in html
