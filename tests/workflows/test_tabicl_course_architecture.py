"""Numerical and privacy checks for the reader, independent of the cloud implementation."""

import json
import shutil
import sys
from importlib import import_module
from pathlib import Path
from statistics import mean
from types import ModuleType

import pytest

ROOT = Path(__file__).parents[2]
EVIDENCE = ROOT / "docs/verification/issue35"
COURSE = ROOT / "docs/verification/issue367/tabicl"


@pytest.fixture
def lesson(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    paths = [COURSE, ROOT / "scripts", ROOT / "scripts/mixture366", ROOT / "scripts/mixture367"]
    monkeypatch.setattr(sys, "path", [*map(str, paths), *sys.path])
    return import_module("course_architecture")


def test_offline_class_contains_linked_activities_and_only_public_outputs(lesson: ModuleType):
    book = import_module("course_book")
    html = book.build(book.HERE)
    assert 'href="#arch-study"' in html
    for target in ("study", "collapse", "repair", "inputs", "decision", "trade", "watch", "next"):
        assert html.count(f'id="arch-{target}"') == 1
    for target in (
        "Layout",
        "Shuffle",
        "Task",
        "Reuse",
        "Influence",
        "Specialist",
        "Scenario",
        "Cap",
        "LongArm",
        "CutoffStep",
        "CompareNext",
        "Checks",
    ):
        assert html.count(f'id="arch{target}"') == 1
    assert "fetch(" not in html
    assert "<script src=" not in html
    files: dict[str, str] = {}
    payload = json.dumps(lesson.load(EVIDENCE, files))
    assert len(files) == len(lesson.FILES)
    assert all(v in html for v in files.values())
    assert all(s not in payload for s in ("fc-", "ap-", "state.pt", "/home/", ".npz"))


def test_rejected_comparison_and_repair_are_separate_for_every_task(lesson: ModuleType):
    page = lesson.load(EVIDENCE, {})
    original = page["diagnostic"]
    assert original["collapsed"] == 84
    active = [
        (r["arm"], r["seed"])
        for r in original["rmse"]
        if abs(float(r["shuffled_error"]) - float(r["error"])) >= 0.000005
    ]
    assert active == [("axial", "36702")]
    assert original["pilot"]["muon"]["passed"]
    assert not original["pilot"]["scaled"]["passed"]
    assert page["phases"]["small"]["collapsed"] == 0
    assert page["phases"]["medium"]["collapsed"] == 0
    assert "induced-icl" in page["phases"]["small"]["results"]
    assert "induced-icl" not in page["phases"]["medium"]["results"]


def _change(r: dict[str, str]) -> float:
    b = float(r["simple"])
    # Difference of 2b/(b+error) - 1 for the two paired estimates.
    return mean(
        2 * b * (1 / (b + float(r[f"latent-row_{k}"])) - 1 / (b + float(r[f"tabicl_{k}"])))
        for k in (36701, 36702)
    )


def test_reweight_the_remaining_multiclass_datasets_after_an_omission(lesson: ModuleType):
    panel = lesson.load(EVIDENCE, {})["phases"]["medium"]
    rows = panel["rows"]
    third = next(r for r in rows if r["number"] == "3")
    assert _change(third) == pytest.approx(0.09430434, abs=1e-8)

    def estimate(omit: int) -> float:
        return mean(
            mean(_change(r) for r in rows if r["task"] == task and int(r["number"]) != omit)
            for task in ("binary", "multiclass", "regression")
        )

    full = estimate(0)
    assert full == pytest.approx(panel["results"]["latent-row"]["effect"]["overall"])
    assert full == pytest.approx(0.00233, abs=5e-6)
    assert estimate(3) == pytest.approx(-0.00253, abs=5e-6)
    assert max(range(1, 49), key=lambda k: abs(estimate(k) - full)) == 3
    assert panel["eligible"] == []


def test_independent_inputs_costs_and_confirmed_training_steps(lesson: ModuleType):
    lab = lesson.load(EVIDENCE, {})
    p = lab["projection"]
    assert (p["fresh"], p["reuse"], p["equal"]) == (38167812, 8643470, 3188718)
    assert p["fresh"] + p["reuse"] + p["equal"] == p["total"] == 50000000
    assert p["observed"]["tables"] == 120000
    assert p["observed"]["refused"] == 253975
    assert lab["distinct"]["features_only"]["unique"] == 40000
    assert sum(r["matched"] for r in lab["unseen"]["counts"].values()) == 2390
    assert lab["costs"]["medium"]["reserved"] == "24.49300728"
    assert lab["costs"]["medium"]["posted"] == "10.89583921"
    assert sum(int(r["views"]) for r in lab["phases"]["medium"]["training"]) == 240000


def test_reject_edited_data_even_when_rounding_hides_the_edit(lesson: ModuleType, tmp_path: Path):
    root = tmp_path / "issue35"
    root.mkdir()
    for name in lesson.FILES:
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(EVIDENCE / name, root / name)
    path = root / "medium/errors-10000.csv"
    path.write_bytes(path.read_bytes().replace(b"0.04346512", b"0.04346513", 1))
    with pytest.raises(ValueError, match="unexpected architecture"):
        lesson.load(root, {})


def test_same_grid_checks_both_seed_pairing_and_cpu_confirmation(lesson: ModuleType):
    raw = lesson.inputs(EVIDENCE, {})
    rows = raw["medium/errors-10000.csv"]
    for row in rows:
        a, b = ("latent-row_36701", "latent-row_36702")
        row[a], row[b] = row[b], row[a]
    with pytest.raises(ValueError, match="reduction"):
        lesson.phase(raw, "medium", 10000)
    raw = lesson.inputs(EVIDENCE, {})
    raw["medium/cpu-confirmation.json"].pop()
    with pytest.raises(ValueError, match="checks"):
        lesson.phase(raw, "medium", 10000)


def test_review_lab_checks_the_grid_and_only_counts_full_contexts(lesson: ModuleType):
    inputs = lesson.inputs(EVIDENCE, {})
    monitoring = lesson.monitoring(inputs)
    scopes = monitoring["scopes"]
    counts = [sum(r["full_length"].values()) for r in scopes]
    assert counts == [6, 29, 21, 5]
    assert not scopes[3]["full_length"].get("regression", 0)
    for history in zip(*monitoring["checks"], strict=True):
        prior = [r["fast"]["loss"] for r in history[:3]]
        assert prior[0] > prior[1] > prior[2]
        assert all(r["fast"]["panel"] == scopes[0]["panel"] for r in history)
    inputs["medium/fast-10000.json"][0]["fingerprint"] = "different"
    with pytest.raises(ValueError, match="weights"):
        lesson.monitoring(inputs)


def test_followup_reconstructs_exposure_and_all_synthetic_reviews(lesson: ModuleType):
    book = lesson.load(EVIDENCE, {})
    extended = book["next"]
    draw = extended["draw"]
    assert (draw["sources"], draw["views"]) == (10000, 20000)
    assert (draw["matches"], draw["queries"]) == (83431, 5120000)
    assert (draw["accepted"], draw["attempts"]) == (3005, 35309)
    assert len(extended["probes"]) == 6
    assert len(extended["boundaries"]) == 12
    assert len(extended["clocks"]) == 6
    assert len(book["monitoring"]["checks"]) == 4
    assert len(book["monitoring"]["timings"]) == 3
    for series in extended["probes"]:
        assert len(series["events"]) == 6
        assert [event["step"] for event in series["events"]] == list(range(0, 5001, 1000))
        for event in series["events"]:
            assert len(event["buckets"]) == 12
            assert sum(b["count"] for b in event["buckets"]) == 256
    assert sum(int(r["views"]) for r in book["phases"]["extended"]["training"]) == 120000


def test_reject_incomplete_or_contradictory_lesson_inputs(lesson: ModuleType):
    data = lesson.inputs(EVIDENCE, {})
    original = data["extended/probes-tabicl-36701.json"]
    record = data["extended/changes.json"]["monitoring"][0]
    event = original.pop()
    with pytest.raises(ValueError, match="missing scheduled"):
        lesson.probe_series(data, record)
    original.append(event)
    event["alerts"] = ["unsupported"]
    with pytest.raises(ValueError, match="synthetic alarms"):
        lesson.probe_series(data, record)
    data["extended/draw-receipts.json"][0]["counts"]["accepted"] += 1
    with pytest.raises(ValueError, match="classroom draw"):
        lesson.draw_counts(data)
    data["extended/intervals-36701.csv"].pop()
    with pytest.raises(ValueError, match="incomplete worker times"):
        lesson.worker_times(data, data["extended/training.csv"])
    timing = data["extended/review-timing.json"][0]
    duration = timing["elapsed"]
    timing["elapsed"] = 0
    with pytest.raises(ValueError, match="full review timing"):
        lesson.monitoring(data)
    timing["elapsed"] = duration
    data["extended/fast-15000.json"][1]["seed"] = 36701
    with pytest.raises(ValueError, match="development trajectory"):
        lesson.monitoring(data)


def test_minorities_at_two_fixed_endpoints(lesson: ModuleType):
    lab = lesson.load(EVIDENCE, {})
    for experiment, field, step in (
        ("medium", "thresholds", "10000"),
        ("extended", "after_cutoffs", "5000"),
    ):
        selected = [r for r in lab[field] if r["step"] == step]
        assert len(selected) == 12
        for row in lab["phases"][experiment]["minority"]:
            pair = {
                r["rule"]: r for r in selected if (r["arm"], r["seed"]) == (row["arm"], row["seed"])
            }
            assert set(pair) == {"default", "context"}
            assert all(int(r["datasets"]) == 16 for r in pair.values())
            assert float(pair["default"]["recall"]) == pytest.approx(float(row["recall"]))
            assert float(pair["default"]["false_positive_rate"]) == pytest.approx(
                1 - float(row["majority_recall"])
            )
