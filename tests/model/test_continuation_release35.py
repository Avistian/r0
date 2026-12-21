"""Cross-check the 15k publication against numbers independent of the report builder."""

import csv
import json
import sys
from decimal import Decimal
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Any

import pytest

ROOT = Path(__file__).parents[2] / "docs" / "verification" / "issue35"
BASE = ROOT / "medium"
FINAL = ROOT / "extended"
ARMS = ("tabicl", "axial", "latent-row")
SEEDS = (36701, 36702)
TASKS = ("binary", "multiclass", "regression")
CELLS = set(product(ARMS, SEEDS))


def rows(name: str, folder: Path = FINAL) -> list[dict[str, str]]:
    with (folder / name).open() as stream:
        return list(csv.DictReader(stream))


def load(name: str, folder: Path = FINAL) -> Any:
    return json.loads((folder / name).read_bytes())


def test_independent_continuation_inventory_and_openings() -> None:
    history = load("history.json")["archives"]
    assert history["same_source"] == 6654
    assert history["same_payload"] + sum(history["different_payload_same_source"].values()) == 6654
    data = load("draw.json")
    assert len(data["cells"]) == 51
    assert all(original == new for *_, original, new in data["cells"])
    assert data["selected"] == sum(c[-1] for c in data["cells"]) == 10000
    assert data["used_rows"] == {"2048": 10000}
    assert data["attempts"]["accepted"] == 3005
    assert sum(data["attempts"].values()) == 35309
    for name, count in (("parent", 40000), ("new", 20000), ("validation", 96)):
        content = data["content"][name]
        assert content["unique"] == [count] * 3
        assert content["queries"] == count * 256
    assert data["content"]["fixed_probe"]["unique"] == 256
    assert data["data"] == load("survey.json")["data"] != load("survey.json", BASE)["data"]
    assert (BASE / "errors-10000.csv").read_bytes() == (FINAL / "errors-0.csv").read_bytes()
    openings = load("continuity.json")
    assert len(openings) == len(CELLS)
    assert sum(r["queries"] for r in openings) == 245022
    for directory, step, key in (
        (BASE, "10000", "with_parent_metadata"),
        (FINAL, "0", "opening_sha256"),
    ):
        expected = {
            (r["arm"], int(r["seed"])): r["queries_sha256"]
            for r in rows("identities.csv", directory)
            if r["step"] == step
        }
        assert set(expected) == CELLS
        assert expected == {(r["arm"], r["seed"]): r[key] for r in openings}


def test_published_endpoints_and_monitoring_replay(architecture35_scripts: None) -> None:
    endpoints = import_module("architecture35.endpoints")
    plots = import_module("architecture35.plots")
    changes = load("changes.json")
    assert endpoints.compare(ROOT) == changes["contrast"]
    assert endpoints.checks(FINAL) == changes["monitoring"]
    assert plots.effects(load("decision.json"), steps=15000) == (FINAL / "effects.svg").read_text()
    assert {(r["arm"], r["seed"]) for r in changes["monitoring"]} == CELLS
    snapshots = rows("identities.csv")
    checkpoints = rows("recoveries.csv")
    for arm, seed in sorted(CELLS):

        def belongs(r: dict[str, Any], cell: tuple[str, int] = (arm, seed)) -> bool:
            return (r["arm"], int(r["seed"])) == cell

        saved = sorted((r for r in checkpoints if belongs(r)), key=lambda r: int(r["step"]))
        assert len({r["digest"] for r in saved}) == len(saved) >= 3
        assert saved[-1]["step"] == "5000"
        assert saved[-1]["file"] == "state.pt"
        assert all(int(r["reviews"]) == 1 + int(r["step"]) // 1000 for r in saved)
        assert all(int(r["matrices"]) > 0 for r in saved)
        assert [r["fingerprint"] for r in snapshots if belongs(r) and r["step"] == "5000"] == [
            saved[-1]["weights"]
        ]
        probes = load(f"probes-{arm}-{seed}.json")
        assert [p["step"] for p in probes] == list(range(0, 5001, 1000))
        losses: list[float] = []
        for step in (0, 5000, 10000, 15000):
            reports = load(f"fast-{step}.json", FINAL if step == 15000 else BASE)
            (record,) = (r["fast"] for r in reports if belongs(r))
            assert (record["context_cap"], record["datasets"], record["splits"]) == (2048, 9, 2)
            v = fmean(record["by_task"][t]["relative_loss"] for t in TASKS)
            assert v == pytest.approx(record["loss"])
            losses.append(v)
        assert not any(a < b < c for a, b, c in zip(losses, losses[1:], losses[2:], strict=False))


def test_width_512_timing_is_distinct_from_the_promotion_check() -> None:
    cases = rows("hardware.csv")
    extra = load("boundaries.json")
    assert len(cases) == len(extra) == 12
    assert {(r["arm"], int(r["rows"]), r["task"]) for r in cases} == set(
        product(ARMS, (4096, 10240), ("classification", "regression"))
    )
    assert {(r["arm"], r["rows"], r["classification"]) for r in extra} == set(
        product(ARMS, (25000, 60000), (True, False))
    )
    for row in extra:
        assert row["features"] == 512
        assert row["context"] == {25000: 18750, 60000: 48000}[row["rows"]]
        assert row["status"] == "MEASURED"
        assert row["mfu"] == pytest.approx(3 * row["forward_flops"] / row["training_s"] / 312e12)
    decision = load("decision.json")
    for arm in ARMS[1:]:
        data = decision["cells"][arm]
        effect = data["vs_control"]
        peak = max(
            float(r[k])
            for r in cases
            if r["arm"] == arm and r["rows"] == "10240"
            for k in ("peak_gib", "inference_peak_gib")
        )
        expected = dict(
            gain=effect["overall"] >= 0.01,
            task_floor=min(effect["by_task"].values()) >= -0.02,
            memory=0 < peak <= 64,
            both_seeds=min(effect["per_seed"]) > 0,
            adjusted_lower=effect["family_ci"][0] > 0,
        )
        assert expected == data["decision"]["checks"]
        assert (arm in decision["eligible"]) == all(expected.values())


def test_every_submission_charged_to_one_cap() -> None:
    original = rows("attempts.csv", BASE)
    more = rows("attempts.csv")
    total = Decimal(0)
    for r in [*original, *more]:
        total += Decimal(r["reserved_usd"])
        assert Decimal(r["screen_usd"]) == total <= 50
    assert sum(r["status"] == "NO_RESULT" for r in more) == 3
    assert len({r["app"] for r in [*original, *more]}) == len(original) + len(more)
    for r in more:
        if r["status"] == "NO_RESULT":
            assert not any(r[k] for k in ("call", "worker_seconds", "modeled_usd"))
            continue
        assert r["status"] == "RETURNED"
        assert r["call"]
        compute = Decimal(r["worker_seconds"]) * Decimal("0.00085268")
        assert Decimal(r["modeled_usd"]) == compute.quantize(Decimal("0.000001"))
    posted = load("posted.json")
    assert posted["status"] == "NOT_SETTLED"
    assert set(posted["usd"]) <= {r["attempt"] for r in more} | {"cache"}
    assert sum(map(Decimal, posted["usd"].values())) == Decimal(posted["total"])
    training = rows("training.csv")
    assert {(r["arm"], int(r["seed"])) for r in training} == CELLS
    assert sum(int(r["views"]) for r in training) == 120000
    assert sum(int(r["calls"]) for r in training) == sum(
        r["phase"] == "train" and r["status"] == "RETURNED" for r in more
    )


def test_independent_worker_timing_and_tampered_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [str(ROOT), *sys.path])
    clocks = import_module("worker_clocks")
    intervals = [r for seed in SEEDS for r in rows(f"intervals-{seed}.csv")]
    training = rows("training.csv")
    measures = clocks.summarize(intervals, training)
    assert {(r["arm"], r["seed"]) for r in measures} == CELLS
    for v in measures:
        assert 47 <= v["windows"] <= 49
        assert 0 < v["min_ms"] <= v["median_ms"] <= v["max_ms"]
        assert 0 < v["worker_tables_s"] < v["active_tables_s"]
    intervals[-1]["seconds"] = "0.001"
    with pytest.raises(ValueError, match="inconsistent compute"):
        clocks.summarize(intervals, training)
    intervals[-1]["step"] = "5001"
    with pytest.raises(ValueError, match="invalid update"):
        clocks.summarize(intervals, training)


def test_same_trained_control_used_at_three_caps(
    architecture35_scripts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", [str(ROOT), *sys.path])
    timing = import_module("review_timing")
    snapshots = rows("identities.csv")
    (control,) = [
        r for r in snapshots if (r["arm"], r["seed"], r["step"]) == ("tabicl", "36701", "5000")
    ]
    measurements = load("review-timing.json")
    timing.verify(measurements, control["fingerprint"])
    assert [r["scores"]["context_cap"] for r in measurements] == [4096, 10000, 60000]
    assert [sum(r["scores"]["full_length"].values()) for r in measurements] == [29, 21, 5]
    assert sum(r["scores"]["datasets"] * r["scores"]["splits"] for r in measurements) == 288
    with pytest.raises(ValueError, match="different control"):
        timing.verify(measurements, "another")
    measurements[1]["elapsed"] = 0.0
    with pytest.raises(ValueError, match="timing"):
        timing.verify(measurements, control["fingerprint"])


def test_query_isolation_and_matching_sensitivity_cover_all_six_pairs() -> None:
    checks = rows("isolation.csv")
    assert len(checks) == 18
    assert {(r["arm"], int(r["seed"]), r["task"]) for r in checks} == set(
        product(ARMS, SEEDS, TASKS)
    )
    for r in checks:
        assert float(r["erased"]) == 0
        assert 0 <= float(r["removed"]) < 1e-5

    original = load("unseen-dev.json", BASE)
    current = load("unseen-dev.json")
    assert current["counts"] == original["counts"]
    counts = current["counts"].values()
    assert sum(c["matched"] for c in counts) == 2390
    assert sum(c["unseen"] for c in counts) == 38447
    assert sum(c["fully_matched"] for c in counts) == 0

    def retained(results: list[dict[str, Any]], step: int) -> dict[tuple[str, int], float]:
        cells = [r for r in results if r["step"] == step]
        scores = {(r["arm"], int(r["seed"])): float(r["unseen"]) for r in cells}
        assert set(scores) == CELLS
        assert len(scores) == len(cells)
        return scores

    before = retained(original["results"], 10000)
    after = retained(current["results"], 5000)
    progress = load("progress.json")
    for step, arm in product([2500, 5000], ARMS):
        cells = [r for r in current["results"] if (r["step"], r["arm"]) == (step, arm)]
        assert sorted(int(c["seed"]) for c in cells) == list(SEEDS)
        assert fmean(c["all"] for c in cells) == pytest.approx(progress[str(step)][arm])
    for arm in ARMS:
        assert fmean(after[arm, s] - before[arm, s] for s in SEEDS) > 0

    health = load("unseen.json")
    assert {(r["arm"], int(r["seed"])) for r in health} == CELLS
    for cell in health:
        tasks = cell["metrics"]
        assert sum(tasks[t]["queries"] for t in TASKS) == 96 * 256 - 3458
        for subset, expected in (("unseen", 93), ("entirely_unseen", 74)):
            assert sum(tasks[t][subset]["count"] for t in TASKS) == expected
            for task in TASKS:
                errors = tasks[task][subset]
                assert 0 <= errors["error"] < min(errors["baseline"], errors["shuffled"])


def test_cutoffs_and_collapse_checks_agree_with_the_error_tables() -> None:
    cutoffs = rows("thresholds.csv")
    minority = rows("minority.csv")
    assert len(minority) == 18
    assert len(cutoffs) == 24
    summary = load("metrics.json")
    spread = rows("spread.csv")
    for arm, seed in sorted(CELLS):
        for step in (0, 2500, 5000):

            def matches(r: dict[str, str], key: tuple[str, int, int] = (arm, seed, step)) -> bool:
                return (r["arm"], int(r["seed"]), int(r["step"])) == key

            (reg,) = (r for r in spread if matches(r) and r["task"] == "regression")
            assert int(reg["datasets"]) == 12
            assert float(reg["minimum"]) >= 0.001
            assert int(reg["below_0_001"]) == 0
            (rank,) = (r for r in minority if matches(r))
            assert int(rank["datasets"]) == 16
            if not step:
                continue
            rules = {r["rule"]: r for r in cutoffs if matches(r)}
            assert set(rules) == {"default", "context"}
            default, context = rules["default"], rules["context"]
            assert default["no_hits"] == rank["no_hits"]
            assert float(default["recall"]) == pytest.approx(float(rank["recall"]))
            assert float(default["false_positive_rate"]) == pytest.approx(
                1 - float(rank["majority_recall"])
            )
            for rule in rules.values():
                recall = float(rule["recall"])
                fpr = float(rule["false_positive_rate"])
                assert float(rule["balanced_accuracy"]) == pytest.approx((1 + recall - fpr) / 2)
            for metric in ("recall", "false_positive_rate"):
                assert float(default[metric]) < float(context[metric])
    for arm in ARMS:
        records = [r for r in minority if r["arm"] == arm and r["step"] == "5000"]
        assert fmean(float(r["recall"]) for r in records) == pytest.approx(
            summary[arm]["imbalanced_binary"]["minority_recall"]
        )


def test_hand_scored_area_and_precision_with_mixed_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [str(ROOT), *sys.path])
    independent = import_module("score_audit")
    # Positive .9 beats both negatives. Positive .5 ties one and beats one.
    # Recall rises by 1/2 at precision 1, then by 1/2 at precision 2/3.
    expected = (7 / 8, 5 / 6)
    for targets in ((True, True, False, False), (True, False, True, False)):
        assert independent.ranking([0.9, 0.5, 0.5, 0.2], targets) == pytest.approx(expected)
        assert independent.ranking([0.1] * 4, targets) == (0.5, 0.5)
    with pytest.raises(ValueError, match="both labels"):
        independent.ranking([0.2, 0.3], [True, True])
    with pytest.raises(ValueError, match="probability"):
        independent.ranking([float("nan"), 0.3], [True, False])


def test_hand_scored_errors_and_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [str(ROOT), *sys.path])
    independent = import_module("score_audit")
    context = ["usual"] * 9 + ["rare"]
    truth = ["rare", "usual"]
    # The minority class is second, so it loses the tie for the first query.
    classes = ["usual", "rare"]
    values = [[0.5, 0.5], [0.9, 0.1]]
    error, baseline, diagnostics = independent.score(context, truth, classes, values)
    assert error == pytest.approx(0.26)
    assert baseline == pytest.approx(0.82)
    assert diagnostics["recall"] == 0
    assert diagnostics["majority_recall"] == 1
    assert diagnostics["roc_auc"] == 1
    assert diagnostics["average_precision"] == 1
    assert diagnostics["context_recall"] == 1
    assert diagnostics["context_fpr"] == 0
    assert independent.score([1, 3], [0, 4], [], [1, 3]) == (1, 2, None)
    with pytest.raises(ValueError, match="probability"):
        independent.score(context, truth, classes, [[0.5, 0.6], [0.9, 0.1]])
    with pytest.raises(ValueError, match="count"):
        independent.score(context, truth, classes, values[:1])
