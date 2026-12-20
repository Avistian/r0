"""Independently replay the published #35 comparison without a model or a network."""

import csv
import json
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from statistics import fmean
from typing import Any

import pytest

ROOT = Path(__file__).parents[2] / "docs" / "verification" / "issue35"
SMALL = ROOT / "small"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def test_public_comparison_matches_the_predeclared_rule(architecture35_scripts: None) -> None:
    evidence = import_module("architecture35.evidence")
    plots = import_module("architecture35.plots")
    scores, decision = evidence.replay(SMALL)
    assert list(scores) == ["0", "2500", "5000"]
    assert set(decision["cells"]) == set(evidence.train.ARMS)
    curves = load(SMALL / "curves.json")
    assert plots.calibration(curves) == (SMALL / "calibration.svg").read_text()
    assert plots.residuals(curves) == (SMALL / "residuals.svg").read_text()
    assert plots.effects(decision) == (SMALL / "effects.svg").read_text()
    original = read_rows(ROOT / "diagnostic" / "intervention.csv")
    repaired = read_rows(SMALL / "intervention.csv")
    expected = plots.intervention(original, repaired)
    assert (ROOT / "intervention.svg").read_text() == expected
    assert not (ROOT / "diagnostic" / "decision.json").exists()


def test_repeat_used_the_same_start_and_frozen_cache(architecture35_scripts: None) -> None:
    evidence = import_module("architecture35.evidence")
    starts: list[dict[tuple[str, int], str]] = []
    data: list[str] = []
    for path in (ROOT / "diagnostic", SMALL):
        metadata = load(path / "survey.json")
        data.append(metadata["data"])
        identities = read_rows(path / "identities.csv")
        assert len(identities) == 3 * len(evidence.KEYS)
        starts.append(
            {(r["arm"], int(r["seed"])): r["fingerprint"] for r in identities if r["step"] == "0"}
        )
        assert set(starts[-1]) == set(evidence.KEYS)
        steps = metadata["steps"]
        windows = read_rows(path / "losses.csv")
        records = read_rows(path / "training.csv")
        evidence.check_training(records, steps)
        for record in records:
            group = [w for w in windows if all(w[k] == record[k] for k in ("arm", "seed"))]
            assert [int(w["end"]) for w in group] == list(range(500, steps + 1, 500))
            for task in ("classification", "regression"):
                assert sum(int(w[task]) for w in group) == int(record[task])
    assert starts[0] == starts[1]
    assert data[0] == data[1]


def test_all_attempts_stay_within_the_screen_budget(architecture35_scripts: None) -> None:
    budget = import_module("architecture35.budget")
    attempts = read_rows(ROOT / "attempts.csv")
    cost = Decimal(0)
    for record in attempts:
        phase = "survey" if record["phase"] == "initial_cpu" else record["phase"]
        reservation = Decimal(record["reserved_usd"])
        assert reservation == budget.maximum(phase)
        assert reservation < 2
        cost += reservation
        assert cost == Decimal(record["screen_usd"])
        assert cost + budget.PRIOR == Decimal(record["gross_usd"])
        if record["modeled_usd"]:
            assert Decimal(record["modeled_usd"]) <= reservation
    assert 0 < cost <= 50
    assert cost + budget.PRIOR <= 375
    posted = load(ROOT / "posted.json")
    assert sum(Decimal(v) for v in posted["usd"].values()) == Decimal(posted["total"])
    assert set(posted["usd"]) <= {r["attempt"] for r in attempts} | {"cache"}


def test_independent_task_means_agree_with_the_selection() -> None:
    report = load(SMALL / "decision.json")
    rows = read_rows(SMALL / "errors-5000.csv")
    hardware = read_rows(SMALL / "hardware.csv")

    def relative(row: dict[str, str], arm: str, seed: int) -> float:
        reference, error = float(row["simple"]), float(row[f"{arm}_{seed}"])
        return (reference - error) / (reference + error) if reference + error else 0.0

    eligible: set[str] = set()
    for arm in ("tabicl", "axial", "latent-row", "induced-icl"):
        effects: list[float] = []
        for task in ("binary", "multiclass", "regression"):
            effect = fmean(
                relative(row, arm, seed) - relative(row, "tabicl", seed)
                for row in rows
                if row["task"] == task
                for seed in (36701, 36702)
            )
            effects.append(effect)
            assert report["cells"][arm]["vs_control"]["by_task"][task] == pytest.approx(effect)
        assert report["cells"][arm]["vs_control"]["overall"] == pytest.approx(fmean(effects))
        large = [r for r in hardware if r["arm"] == arm and r["rows"] == "10240"]
        assert {r["task"] for r in large} == {"classification", "regression"}
        peaks = [float(r[k]) for r in large for k in ("peak_gib", "inference_peak_gib")]
        if fmean(effects) >= 0.01 and min(effects) >= -0.02 and max(peaks) <= 64:
            eligible.add(arm)
    assert set(report["eligible"]) == eligible


def test_published_error_rows_follow_the_filtered_development_panel() -> None:
    panel = read_rows(ROOT.parent / "issue366" / "search" / "robust" / "tabarena.csv")
    retained = [d for d in panel if int(d["predictors"]) <= 256]
    assert len(retained) == 48
    for step in (0, 2500, 5000):
        rows = read_rows(SMALL / f"errors-{step}.csv")
        for descriptor, row in zip(retained, rows, strict=True):
            classes = int(descriptor["classes"])
            task = {0: "regression", 2: "binary"}.get(classes, "multiclass")
            assert row["task"] == task
            assert row["features"] == descriptor["predictors"]
            n = int(descriptor["rows"])
            used = 4096 if n >= 4096 else min(n, 2560)
            assert int(row["context"]) == (3072 if used == 4096 else used * 3 // 5)
            assert int(row["queries"]) + int(row["context"]) == used


def test_diagnostic_reports_cover_all_cells_and_reconcile_minority_recall() -> None:
    metrics = load(SMALL / "metrics.json")
    paired = read_rows(SMALL / "minority.csv")
    for arm, scores in metrics.items():
        for step in (0, 2500, 5000):
            group = [r for r in paired if r["arm"] == arm and int(r["step"]) == step]
            assert sorted(int(r["seed"]) for r in group) == [36701, 36702]
            for record in group:
                assert int(record["datasets"]) == 16
                assert 0 <= int(record["no_predictions"]) <= int(record["no_hits"]) <= 16
                for key in ("roc_auc", "average_precision", "prevalence", "predicted_rate"):
                    assert 0 <= float(record[key]) <= 1
            if step == 5000:
                summary = scores["imbalanced_binary"]
                for k, field in (
                    ("minority_recall", "recall"),
                    ("majority_recall", "majority_recall"),
                ):
                    assert fmean(float(r[field]) for r in group) == pytest.approx(summary[k])

    def near_constant(folder: Path, step: int) -> int:
        final = [
            row
            for row in read_rows(folder / "spread.csv")
            if row["task"] == "regression" and int(row["step"]) == step
        ]
        assert sum(int(r["datasets"]) for r in final) == 96
        return sum(int(r["below_0_001"]) for r in final)

    assert near_constant(ROOT / "diagnostic", 7500) == 84
    assert near_constant(SMALL, 5000) == 0


def test_paired_figure_includes_each_challenger_on_both_sides_of_zero(
    architecture35_scripts: None,
) -> None:
    from xml.etree import ElementTree

    plots = import_module("architecture35.plots")
    tasks = ("binary", "multiclass", "regression")
    effect = dict(
        overall=0.0123,
        ci95=[-0.0178, 0.0456],
        by_task=dict(zip(tasks, (-0.0098, 0.0203, 0.0264), strict=True)),
        task_ci95={t: [-0.025, 0.051] for t in tasks},
    )
    cells = {arm: dict(vs_control=effect) for arm in plots.ARMS}
    svg = plots.effects(dict(cells=cells))
    marks = ElementTree.fromstring(svg).findall(".//{*}g[@id='contrasts']/{*}g")
    assert len(marks) == 12
    for value in ("+0.0123", "-0.0098", "-0.0178", "+0.0456"):
        assert value in svg
    for bad in ([0.02, -0.01], [0.0, float("inf")]):
        with pytest.raises(ValueError, match="interval"):
            plots.effects(dict(cells=dict(cells, axial=dict(vs_control=dict(effect, ci95=bad)))))
