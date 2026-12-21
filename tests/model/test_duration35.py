"""Audit medium training exposure and Skill changes from the released numbers alone."""

import csv
import json
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from statistics import fmean
from typing import Any

import pytest

ROOT = Path(__file__).parents[2] / "docs" / "verification" / "issue35"
BASE = ROOT / "medium"
ARMS = ("tabicl", "axial", "latent-row")
SEEDS = (36701, 36702)
TASKS = ("binary", "multiclass", "regression")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def load(name: str) -> dict[str, Any]:
    return json.loads((BASE / name).read_text())


def test_medium_public_replay_and_comparators(architecture35_scripts: None) -> None:
    duration = import_module("architecture35.duration")
    figures = import_module("architecture35.plots")
    assert duration.analyze(ROOT) == load("duration.json")
    curves = load("curves.json")
    assert figures.calibration(curves) == (BASE / "calibration.svg").read_text()
    assert figures.residuals(curves) == (BASE / "residuals.svg").read_text()
    plot = figures.effects(load("decision.json"), steps=10000)
    assert plot == (BASE / "effects.svg").read_text()
    assert (
        load("survey.json")["data"] == json.loads((ROOT / "small/survey.json").read_text())["data"]
    )


def test_independent_medium_change_and_admission() -> None:
    score = load("progress.json")
    changes = load("duration.json")
    decision = load("decision.json")
    rows = {step: read_csv(BASE / f"errors-{step}.csv") for step in (0, 5000, 10000)}
    hardware = read_csv(BASE / "hardware.csv")
    assert len(hardware) == 12

    def mean(step: int, arm: str, seed: int, task: str) -> float:
        values: list[float] = []
        for r in rows[step]:
            if r["task"] == task:
                simple, loss = float(r["simple"]), float(r[f"{arm}_{seed}"])
                values.append((simple - loss) / (simple + loss) if simple + loss else 0)
        return fmean(values)

    eligible: set[str] = set()
    for arm in ARMS:
        for step in rows:
            assert len(rows[step]) == 48
            expected = fmean(mean(step, arm, seed, t) for t in TASKS for seed in SEEDS)
            assert score[str(step)][arm] == pytest.approx(expected)
        by_task: list[float] = []
        contrast: list[float] = []
        for task in TASKS:
            end = fmean(mean(10000, arm, seed, task) for seed in SEEDS)
            change = end - fmean(mean(5000, arm, seed, task) for seed in SEEDS)
            lead = end - fmean(mean(10000, "tabicl", seed, task) for seed in SEEDS)
            assert changes["halfway_to_end"][arm]["by_task"][task] == pytest.approx(change)
            assert decision["cells"][arm]["vs_control"]["by_task"][task] == pytest.approx(lead)
            by_task.append(change)
            contrast.append(lead)
        assert changes["halfway_to_end"][arm]["overall"] == pytest.approx(fmean(by_task))
        large = [r for r in hardware if r["arm"] == arm and r["rows"] == "10240"]
        assert {r["task"] for r in large} == {"classification", "regression"}
        peaks = [float(r[k]) for r in large for k in ("peak_gib", "inference_peak_gib")]
        if fmean(contrast) >= 0.01 and min(contrast) >= -0.02 and max(peaks) <= 64:
            eligible.add(arm)
    assert eligible == set(decision["eligible"])


def test_medium_views_match_the_frozen_first_half_and_all_segments() -> None:
    small = read_csv(ROOT / "small/losses.csv")
    medium = read_csv(BASE / "losses.csv")
    jobs = read_csv(BASE / "attempts.csv")
    runs = read_csv(BASE / "training.csv")
    assert len(runs) == 6
    assert {j["source"] for j in jobs} == {
        "aebcac6672d4923200603d344bdf891aaed74f25a9854f58c44fbf1f2d7f9e57"
    }
    for run in runs:
        assert int(run["views"]) == 40000
        assert int(run["steps"]) == 10000
        name = f"medium-muon-{run['arm']}-{run['seed']}-"
        steps = [r for r in jobs if r["attempt"].startswith(name) and r["status"] == "RETURNED"]
        assert len(steps) == int(run["calls"])
        assert [int(r["start"]) for r in steps] == [0, *(int(r["end"]) for r in steps[:-1])]
        assert int(steps[-1]["end"]) == 10000
        assert sum(float(r["worker_seconds"]) for r in steps) == pytest.approx(
            float(run["worker_s"])
        )
        assert sum(bool(r["midpoint_sha256"]) for r in steps) == 1
        for task in ("classification", "regression"):
            key = (run["arm"], run["seed"])
            old = [r[task] for r in small if (r["arm"], r["seed"]) == key]
            new = [r[task] for r in medium if (r["arm"], r["seed"]) == key]
            assert len(old) == 10
            assert len(new) == 20
            assert old == new[:10]
            assert sum(map(int, new)) == int(run[task])


def test_extension_charges_reconcile_independently() -> None:
    jobs = read_csv(BASE / "attempts.csv")
    used = Decimal(0)
    prior = Decimal(read_csv(ROOT / "attempts.csv")[-1]["gross_usd"])
    assert len({r["app"] for r in jobs}) == len(jobs)
    for job in jobs:
        maximum = Decimal(job["reserved_usd"])
        assert maximum == Decimal("1.29376056" if job["phase"] == "survey" else "1.93327056")
        used += maximum
        assert Decimal(job["screen_usd"]) == used
        assert Decimal(job["gross_usd"]) == prior + used
        if job["modeled_usd"]:
            assert Decimal(0) < Decimal(job["modeled_usd"]) < maximum
    assert 0 < used <= 50
    posted = load("posted.json")
    assert set(posted["usd"]) <= {r["attempt"] for r in jobs} | {"cache"}
    assert sum(Decimal(x) for x in posted["usd"].values()) == Decimal(posted["total"])
    assert posted["status"] == "NOT_SETTLED"
