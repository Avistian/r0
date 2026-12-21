"""Checks for the longer paired follow-up on the retained models."""

from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.usefixtures("architecture35_scripts")


def test_extension_charges_every_attempt_and_locks_the_previous_book(tmp_path: Path) -> None:
    budget = import_module("architecture35.budget")
    train = dict(profile="medium", phase="train")
    survey = dict(profile="medium", phase="survey")
    with pytest.raises(ValueError, match="prior"):
        budget.reserve(tmp_path, "survey", survey)
    first = budget.next_record([], "survey", survey)
    assert first["screen_usd"] == "1.29376056"
    assert first["gross_usd"] == "366.26055504"
    assert budget.ledger("medium") != budget.LEDGER
    old = budget.next_record([], "train", {"profile": "small"})
    with pytest.raises(ValueError, match="ledger"):
        budget.next_record([old], "train", train)
    rows = [first]
    for _ in range(25):
        rows.append(budget.next_record(rows, "train", train))
    assert Decimal(rows[-1]["screen_usd"]) == Decimal("49.62552456")
    with pytest.raises(ValueError, match="cap"):
        budget.next_record(rows, "survey", survey)


def test_long_run_uses_all_three_surviving_layouts_and_only_full_passes() -> None:
    train = import_module("architecture35.train")
    assert train.arms("medium") == ("tabicl", "axial", "latent-row")
    for arm in train.arms("medium"):
        for steps in (7500, 10000):
            recipe = train.Recipe(arm, 36702, "medium", steps, "muon")
            assert train.Recipe.decode(recipe.record()) == recipe
            assert recipe.record()["version"] == "r0-35-v3"
            assert recipe.record()["optimizer"] == "muon-v2-fp32"
    for arm, steps, method in (
        ("tabicl", 5000, "muon"),
        ("tabicl", 10000, "original"),
        ("axial", 7500, "scaled"),
        ("induced-icl", 10000, "muon"),
    ):
        with pytest.raises(ValueError, match="recipe"):
            train.Recipe(arm, 36701, "medium", steps, method)
    with pytest.raises(ValueError, match="recipe"):
        train.Recipe("tabicl", 36701, "small", 10000, "muon")


def test_long_run_cannot_check_itself_on_fourth_training_windows(tmp_path: Path) -> None:
    stability = import_module("architecture35.stability")
    scores = {
        task: dict(error=0.15, baseline=0.6, shuffled=0.6, spread=0.24, count=32)
        for task in ("binary", "multiclass", "regression")
    }
    assert stability.passes(scores, profile="medium")
    assert not stability.passes(scores)
    scores["regression"]["count"] = 24
    assert not stability.passes(scores, profile="medium")
    scores["regression"].update(count=32, shuffled=0.15)
    assert not stability.passes(scores, profile="medium")
    monitors = import_module("architecture35.monitors")
    (tmp_path / "monitor.json").write_text("[]")
    (tmp_path / "monitor.bin").write_bytes(b"substitute")
    with pytest.raises(ValueError, match="monitor"):
        monitors.verify(tmp_path)
    (tmp_path / "index.json").write_text("[]")
    (tmp_path / "monitors.json").write_text("{}")
    with pytest.raises(ValueError, match="monitor"):
        monitors.prepare(tmp_path, tmp_path)


def test_monitor_source_table_cannot_enter_training_even_if_renamed() -> None:
    monitors = import_module("architecture35.monitors")
    train = [{"identity": "a", "source_sha256": "b", "sha256": "c"}]
    held = [{"identity": "d", "source_sha256": "e", "sha256": "f"}]
    monitors.disjoint(train, held)
    for k in train[0]:
        with pytest.raises(ValueError, match="overlap"):
            monitors.disjoint(train, [dict(held[0], **{k: train[0][k]})])
    with pytest.raises(ValueError, match="duplicate"):
        monitors.disjoint(train, held * 2)


def test_long_horizon_is_affordable_for_both_seeds_with_one_spare_segment() -> None:
    screen = import_module("architecture35.screen")
    speeds: dict[str, float] = {"tabicl": 0.40, "axial": 0.40, "latent-row": 0.40}
    assert screen.medium_horizon(speeds, Decimal("48.70")) == 10000
    assert screen.medium_horizon(speeds, Decimal("45")) == 7500
    assert screen.medium_horizon(speeds, Decimal("20")) == 0
    assert screen.medium_horizon(dict.fromkeys(speeds, 0.53), Decimal("48.70")) == 7500
    with pytest.raises(ValueError, match="survey"):
        screen.medium_horizon({"tabicl": 0.12}, Decimal("49"))
    with pytest.raises(ValueError, match="survey"):
        screen.medium_horizon(dict(speeds, axial=float("nan")), Decimal("49"))


def test_medium_packets_carry_checked_monitors_and_opening_state_fits(tmp_path: Path) -> None:
    import torch

    launch = import_module("architecture35.launch")
    request = launch.request("medium", None, None, None, 0, None)
    assert request["method"] == "muon"
    assert request["monitor"] == "49cb8652a00446711106bac146a589d31d329ac169bb4c0de9f01ba4d44d6018"
    start = launch.request("medium", "latent-row", 36702, 10000, 0, None, "muon")
    assert start["monitor"] == request["monitor"]
    recipe = launch.train.Recipe.decode(start["recipe"])
    net = launch.train.networks(recipe)
    path = tmp_path / "start.pt"
    torch.save(dict(weights=net.state_dict(), step=0, recipe=recipe.record()), path)
    assert 58 << 20 < path.stat().st_size <= launch.FILES["start.pt"]


def test_medium_admission_requires_evidence_for_both_heads_and_disjoint_monitors() -> None:
    audit = import_module("architecture35.audit")
    monitors = import_module("architecture35.monitors")
    cells: list[dict[str, object]] = []
    for arm in ("tabicl", "axial", "latent-row"):
        for n in (4096, 10240):
            for cls in (True, False):
                flops = audit.compute.forward("medium", arm, n, 512, 3 * n // 4, cls)
                cells.append(
                    dict(
                        stage="capacity",
                        classification=cls,
                        features=512,
                        rows=n,
                        arm=arm,
                        context=3 * n // 4,
                        forward_flops=flops,
                        training_s=2.0,
                        inference_s=0.1,
                        peak_gib=12,
                        inference_peak_gib=7,
                        mfu=audit.compute.rate(flops, 2.0),
                    )
                )
    assert audit.capacity(cells, "medium") == {"tabicl": 12, "axial": 12, "latent-row": 12}
    with pytest.raises(ValueError, match="capacity matrix"):
        audit.capacity(cells[:-1], "medium")
    recipe = audit.train.Recipe("tabicl", 36701, "medium", 10000, "muon")
    proof = dict(
        profile="medium",
        steps=10000,
        tree="tree",
        data="data",
        method="muon",
        monitor=monitors.DATA,
    )
    audit.qualify(proof, recipe, "tree", "data")
    for change in (dict(monitor=None), dict(steps=7500), dict(method="scaled")):
        with pytest.raises(ValueError, match="recipe"):
            audit.qualify(dict(proof, **change), recipe, "tree", "data")


def test_long_comparison_requires_six_disjoint_complete_checks_and_two_seeds() -> None:
    rank = import_module("architecture35.rank")
    confirm = import_module("architecture35.confirm")
    monitors = import_module("architecture35.monitors")
    cells: list[dict[str, Any]] = [
        dict(
            seed=s,
            arm=a,
            method="muon",
            step=10000,
            passed=True,
            monitor=monitors.DATA,
            metrics={
                t: dict(error=0.15, baseline=0.6, shuffled=0.6, spread=0.24, count=32)
                for t in monitors.COUNTS
            },
        )
        for a in rank.train.RETAINED
        for s in (36701, 36702)
    ]
    assert rank.ready(cells, "muon", profile="medium", steps=10000)
    assert not rank.ready(cells, "muon")
    assert not rank.ready(cells, "muon", profile="medium", steps=7500)
    assert not rank.ready(cells[:-1], "muon", profile="medium", steps=10000)
    gpu = cells[0]
    cpu = dict(gpu, fingerprint="exact", data="correct")
    confirm.check(gpu, cpu, "exact", "correct", profile="medium")
    for key, value in (
        ("monitor", None),
        ("arm", "induced-icl"),
        ("step", 5000),
        ("passed", False),
    ):
        mixed = [dict(gpu, **{key: value}), *cells[1:]]
        assert not rank.ready(mixed, "muon", profile="medium", steps=10000)
        with pytest.raises(ValueError, match="confirmation"):
            confirm.check(gpu, dict(cpu, **{key: value}), "exact", "correct", profile="medium")
    cells[-1]["metrics"]["regression"]["spread"] = 0.00001
    assert not rank.ready(cells, "muon", profile="medium", steps=10000)


def test_long_error_replay_rejects_mixing_the_original_and_retained_groups(tmp_path: Path) -> None:
    evidence = import_module("architecture35.evidence")
    rows = [
        dict(
            task=task,
            categorical=False,
            missing=False,
            imbalanced=False,
            features=12,
            context=500,
            queries=16,
            simple=1,
            error=0.25,
        )
        for task in ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
    ]
    reports = {
        (a, s): {"rows": rows} for a in ("tabicl", "axial", "latent-row") for s in (36701, 36702)
    }
    path = tmp_path / "medium.csv"
    evidence.write_errors(path, reports, profile="medium")
    _, values = evidence.read_errors(path, profile="medium")
    assert set(values) == {"tabicl", "axial", "latent-row"}
    assert values["latent-row"][1, 47] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="columns"):
        evidence.read_errors(path)
    del reports["tabicl", 36702]
    with pytest.raises(ValueError, match="unpaired"):
        evidence.write_errors(tmp_path / "short.csv", reports, profile="medium")


def test_long_plots_and_method_are_specific_to_the_qualified_screen() -> None:
    evidence = import_module("architecture35.evidence")
    plots = import_module("architecture35.plots")
    monitor = import_module("architecture35.monitors")
    q = dict(
        profile="medium",
        steps=10000,
        seconds=dict.fromkeys(evidence.train.RETAINED, 0.3),
        method="muon",
        remaining_usd="48",
        monitor=monitor.DATA,
    )
    evidence.verify_method(q, None)
    for k, v in (
        ("monitor", "training"),
        ("method", "scaled"),
        ("steps", 7500),
        ("remaining_usd", "12"),
    ):
        with pytest.raises(ValueError, match="qualification"):
            evidence.verify_method(dict(q, **{k: v}), None)
    effect = dict(
        overall=0.1,
        ci95=[-0.1, 0.2],
        by_task=dict.fromkeys(monitor.COUNTS, 0.1),
        task_ci95=dict.fromkeys(monitor.COUNTS, [-0.1, 0.2]),
    )
    decision = dict(cells=dict.fromkeys(evidence.train.RETAINED, dict(vs_control=effect)))
    svg = plots.effects(decision, steps=10000)
    assert "10,000 updates" in svg
    assert "Compressed context" not in svg
    assert svg.count("<circle ") == 8


def test_medium_midpoint_rejects_a_missing_or_collapsed_monitor() -> None:
    audit = import_module("architecture35.audit")
    monitors = import_module("architecture35.monitors")
    recipe = audit.train.Recipe("axial", 36702, "medium", 10000, "muon")

    def record(step: int, spread: float) -> dict[str, Any]:
        return dict(
            stage="monitor",
            step=step,
            arm="axial",
            seed=36702,
            method="muon",
            monitor=monitors.DATA,
            passed=spread >= 0.1,
            metrics={
                t: dict(count=32, spread=spread, error=0.1, baseline=0.4, shuffled=0.6)
                for t in monitors.COUNTS
            },
        )

    early, mid = record(1500, 0.0001), record(5000, 0.34)
    audit.monitor_history(recipe, [early, mid])
    for records in (
        [mid],
        [early, record(5000, 0.0001)],
        [early, early, mid],
        [early, dict(mid, monitor=None)],
        [early, dict(mid, passed=False)],
        [early, dict(mid, seed=36701)],
    ):
        with pytest.raises(ValueError, match="monitor"):
            audit.monitor_history(recipe, records)


def test_longer_training_uses_per_dataset_paired_changes_and_refuses_other_baselines() -> None:
    duration = import_module("architecture35.duration")
    root = Path("docs/verification/issue35")
    rows, _ = duration.evidence.read_errors(root / "small/errors-5000.csv")
    history = duration.references(root.parent / "issue367/tabicl", rows)
    tasks = [r["task"] for r in rows]
    paper = duration.trace(tasks, history["paper-10000"])
    assert paper["overall"] == pytest.approx(0.34911013683205316)
    change = duration.trace(tasks, history["paper-10000"] - history["paper-5000"])
    assert change["overall"] == pytest.approx(0.02072737516298193)
    assert change["per_seed"][0] > change["per_seed"][1] > 0
    assert duration.trace(tasks, history["released"])["overall"] == pytest.approx(0.4322540966)
    with pytest.raises(ValueError, match="baseline"):
        duration.references(root.parent / "issue367/tabicl", [dict(rows[0], simple=1.5), *rows[1:]])
    with pytest.raises(ValueError, match="order"):
        duration.references(root.parent / "issue367/tabicl", [rows[1], rows[0], *rows[2:]])


def test_public_replay_requires_whole_training_windows_and_every_checkpoint() -> None:
    import csv

    evidence = import_module("architecture35.evidence")

    def read(name: str) -> list[dict[str, str]]:
        with (Path("docs/verification/issue35/small") / name).open() as source:
            return list(csv.DictReader(source))

    training = read("training.csv")
    windows = read("losses.csv")
    snapshots = read("identities.csv")
    evidence.check_windows(training, windows, 5000)
    evidence.check_snapshots(snapshots, 5000, "small")
    # Change an arm's task exposures but preserve totals, so a totals-only check would pass.
    altered = [dict(r) for r in windows]
    for i, shift in [(0, 1), (1, -1)]:
        altered[i]["classification"] = str(int(altered[i]["classification"]) + shift)
    for invalid in (
        altered,
        windows[1:],
        [dict(windows[0], pinball="nan"), *windows[1:]],
        [dict(windows[0], end="250"), *windows[1:]],
    ):
        with pytest.raises(ValueError, match="loss|exposure"):
            evidence.check_windows(training, invalid, 5000)
    with pytest.raises(ValueError, match="totals"):
        evidence.check_windows([dict(training[0], regression="0"), *training[1:]], windows, 5000)
    for changed in (
        snapshots[1:],
        [snapshots[1], *snapshots[1:]],
        [dict(snapshots[0], fingerprint=""), *snapshots[1:]],
        [dict(snapshots[0], step="2500"), *snapshots[1:]],
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            evidence.check_snapshots(changed, 5000, "small")


def test_content_check_ignores_row_order_but_preserves_the_split_and_targets() -> None:
    import numpy as np

    distinct = import_module("architecture35.distinct")
    x = np.arange(1024 * 3, dtype="<f4").reshape(1024, 3)
    y = (np.arange(1024) % 2).astype("<f4")
    order = np.r_[np.arange(768)[::-1], np.arange(768, 1024)[::-1]]
    raw = x.tobytes() + y.tobytes()
    labeled, features = distinct.signatures(raw, 3, 2)
    assert (labeled, features) == distinct.signatures(x[order].tobytes() + y[order].tobytes(), 3, 2)
    flipped = distinct.signatures(x.tobytes() + (1 - y).tobytes(), 3, 2)
    assert labeled != flipped[0]
    assert features == flipped[1]
    assert distinct.signatures(raw, 3, 0)[1] == features
    moved = distinct.signatures(x[::-1].tobytes() + y[::-1].tobytes(), 3, 2)
    assert labeled != moved[0]
    assert features != moved[1]
    x[0, 0] = -0.0
    assert distinct.signatures(x.tobytes() + y.tobytes(), 3, 2) == (labeled, features)
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="payload"):
        distinct.signatures(x.tobytes() + y.tobytes(), 3, 2)


def test_content_check_counts_repeated_views_and_monitor_overlap() -> None:
    distinct = import_module("architecture35.distinct")
    a, b = (b"example1", b"inputs"), (b"example2", b"inputs")
    result = distinct.count([a, b, b], [a, a])
    assert result["training"] == 3
    assert result["monitors"] == 2
    assert result["with_targets"] == dict(unique=2, duplicates=1, unique_monitors=1, overlap=1)
    assert result["features_only"] == dict(unique=1, duplicates=2, unique_monitors=1, overlap=1)


def test_content_check_refuses_an_incomplete_or_unbound_file(tmp_path: Path) -> None:
    import hashlib

    distinct = import_module("architecture35.distinct")
    path = tmp_path / "short.bin"
    block = bytes(4 * 3 * 1024)
    path.write_bytes(block * 2)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    first, second = (0, 2, 0), (3072, 2, 0)
    a, b = distinct.read(path, [first, second], digest)
    assert a == b
    with pytest.raises(ValueError, match="noncontiguous"):
        distinct.read(path, [second], digest)
    with pytest.raises(ValueError, match="different prepared inputs"):
        distinct.read(path, [first], digest)
    with pytest.raises(ValueError, match="different prepared inputs"):
        distinct.read(path, [first, second], "unbound")
    with pytest.raises(ValueError, match="length"):
        distinct.read(path, [first, (3072, 3, 0)], digest)
