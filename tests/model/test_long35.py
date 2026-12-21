"""Checks for the longer paired follow-up on the retained models."""

from decimal import Decimal
from importlib import import_module
from pathlib import Path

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
