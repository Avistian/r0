"""Results must reproduce the registered comparison from anonymized paired observations."""

import csv
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def evidence(architecture35_scripts: None) -> Any:
    return import_module("architecture35.evidence")


def test_only_paired_errors_leave_the_private_folder(evidence: Any, tmp_path: Path) -> None:
    reports = {}
    for i, arm in enumerate(evidence.train.ARMS):
        for j, seed in enumerate(evidence.frozen.SCHEDULES):
            reports[arm, seed] = {
                "rows": [
                    dict(
                        did="hidden",
                        source_sha256="secret",
                        query_ids=["private"],
                        task=task,
                        categorical=k % 2 == 0,
                        missing=k % 3 == 0,
                        imbalanced=task == "binary" and k < 16,
                        features=k + 1,
                        context=32,
                        queries=16,
                        simple=1,
                        error=(1 + i + j) / 10,
                    )
                    for k, task in enumerate(
                        ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
                    )
                ]
            }
    path = tmp_path / "final.csv"
    evidence.write_errors(path, reports)
    assert all(v not in path.read_text() for v in ("private", "secret", "hidden"))
    rows, values = evidence.read_errors(path)
    assert len(rows) == 48
    assert all(a.shape == (2, 48) for a in values.values())
    assert np.allclose(values["axial"][1], (1 - 0.3) / (1 + 0.3))
    with path.open() as file:
        raw = list(csv.reader(file))
    raw[-1] = raw[1]
    with path.open("w") as file:
        csv.writer(file).writerows(raw)
    with pytest.raises(ValueError, match="order"):
        evidence.read_errors(path)


def test_architecture_speed_flags_do_not_change_selection(evidence: Any) -> None:
    assert evidence.flags(0.35, 0.40) == ["below_control", "below_target"]
    assert evidence.flags(0.10, 0.10) == ["below_floor", "below_target"]
    assert evidence.flags(0.50, 0.35) == []
    with pytest.raises(ValueError, match="utilization"):
        evidence.flags(float("nan"), 0.4)


def test_contrasts_disclose_seed_reversals(evidence: Any) -> None:
    tasks = ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
    scores = np.stack((np.full(48, -0.02), np.full(48, 0.04)))
    summary = evidence.rank.estimate(tasks, scores)
    assert summary["seed_reversal"] is True
    assert summary["opposite_datasets"] == 48
    assert summary["overall"] == pytest.approx(0.01)


def test_interrupted_worker_only_contributes_its_durable_prefix(
    evidence: Any, tmp_path: Path
) -> None:
    import json

    audit = evidence.audit
    plan = dict(phase="train", source="src", revision="rev", data="abc", profile="small")
    reservation = dict(
        phase="train",
        resources=audit.budget.resources("train"),
        usd=str(audit.budget.maximum("train")),
        packet=plan,
    )
    events = [
        dict(stage="setup", gpu="A100", source="src", revision="rev", profile="small"),
        dict(stage="verified", digest="abc"),
        dict(stage="open", step=0),
        dict(stage="training", step=1000),
        dict(stage="checkpoint", step=1000),
        dict(stage="training", step=1010),
    ]
    state = tmp_path / "state.pt"
    state.write_bytes(b"persisted")
    log = tmp_path / "events.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in events))
    result = dict(
        files={f.name: evidence.frozen.sha(f) for f in (state, log)},
        app="one",
        call="only",
        step=1000,
        exit_code=124,
    )
    for name, value in (
        ("app", dict(id="one")),
        ("call", dict(id="only")),
        ("reservation", reservation),
        ("result", result),
    ):
        evidence.write_json(tmp_path / f"{name}.json", value)
    with pytest.raises(ValueError, match="incomplete"):
        audit.receipt(tmp_path)
    assert audit.receipt(tmp_path, allow_partial=True)[2] == events[:-1]
    state.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="state"):
        audit.receipt(tmp_path, allow_partial=True)


def test_published_selection_cannot_choose_between_duplicate_terminal_jobs(evidence: Any) -> None:
    report = import_module("architecture35.report")
    jobs = [
        (Path("a"), 0, None, 1000, "sha1", 124),
        (Path("b"), 1000, "sha1", 2500, "sha2", 0),
    ]
    assert report.order(jobs, 2500) == [Path("a"), Path("b")]
    with pytest.raises(ValueError, match="checkpoint"):
        report.order(jobs[1:], 2500)
    with pytest.raises(ValueError, match="terminal"):
        report.order([*jobs, jobs[1]], 2500)


def test_every_reserved_attempt_counts_even_without_a_result(evidence: Any, tmp_path: Path) -> None:
    costs = import_module("architecture35.costs")
    budget = evidence.audit.budget
    entries: list[dict[str, Any]] = []
    for label, phase in (("interrupt", "survey"), ("train", "train")):
        folder = tmp_path / "cloud" / label
        folder.mkdir(parents=True)
        packet = dict(profile="small", phase=phase, source="x", tree="y", revision="z")
        reservation = budget.next_record(entries, phase, packet)
        entries.append(reservation)
        evidence.write_json(folder / "reservation.json", reservation)
    rows = costs.entries(tmp_path, entries)
    assert rows[-1]["screen_usd"] == str(budget.maximum("survey") + budget.maximum("train"))
    assert [r["status"] for r in rows] == ["NO_RESULT", "NO_RESULT"]
    assert rows[0]["worker_seconds"] is None
    tampered = [dict(entries[0], usd="0"), entries[1]]
    with pytest.raises(ValueError, match="ledger"):
        costs.entries(tmp_path, tampered)
    with pytest.raises(ValueError, match="ledger"):
        costs.entries(tmp_path, entries[1:])


def test_step_zero_cli_validates_the_uploaded_bundle_before_scoring(
    evidence: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    evaluate = import_module("architecture35.evaluate")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--out",
            str(tmp_path / "out"),
            "--tables",
            str(tmp_path),
            "--arm",
            "tabicl",
            "--seed",
            "36701",
            "--steps",
            "7500",
            "--step",
            "0",
            "--profile",
            "small",
            "--folder",
            str(tmp_path / "first"),
            "--starts",
            str(tmp_path / "init"),
        ],
    )
    with pytest.raises(FileNotFoundError, match="init/reservation.json"):
        evaluate.main()
    assert not (tmp_path / "out").exists()


def test_flat_predictions_are_distinct_from_large_query_errors(evidence: Any) -> None:
    curves = import_module("architecture35.diagnostics")
    # Identical errors against the labels can have different within-table spread.
    flat = curves.points([0.0, 2.0], [], [1.0, 1.0])
    varying = curves.points([0.0, 2.0], [], [-1.0, 3.0])
    assert np.array_equal(flat["squared"], varying["squared"])
    assert flat["spread"] == 0
    assert varying["spread"] == pytest.approx(2)
    classification = curves.points(["a", "b"], ["a", "b"], [[0.8, 0.2], [0.2, 0.8]])
    assert classification["spread"] == pytest.approx(0.3)


def test_label_diagnostic_refuses_reused_query_windows(evidence: Any) -> None:
    check = import_module("architecture35.probe")
    entries = [(i, 5, k) for i in range(48) for k in (0, 0, 2, 4)]
    meta: dict[str, Any] = dict(
        entries=entries,
        orders={str(s): list(range(len(entries))) for s in evidence.frozen.SCHEDULES},
    )
    selected = check.sample(meta, 36)
    assert len(set(selected)) == len(selected) == 48
    assert min(selected) >= 144
    tail = meta["orders"]["36702"]
    tail[-1], tail[0] = tail[0], tail[-1]
    with pytest.raises(ValueError, match="unused"):
        check.sample(meta, 36)


def test_controlled_permutation_preserves_the_multiset(evidence: Any) -> None:
    import torch

    check = import_module("architecture35.probe")
    y = torch.arange(37)[None] % 3
    shuffled = check.shuffle(y, 15)
    assert torch.equal(torch.sort(y).values, torch.sort(shuffled).values)
    assert torch.equal(check.shuffle(y, 15), shuffled)
    assert not torch.equal(y, shuffled)


def test_public_plots_distinguish_empty_bins_from_incorrect_predictions(
    evidence: Any, tmp_path: Path
) -> None:
    from xml.etree import ElementTree

    plots = import_module("architecture35.plots")
    bins = [None] * 5 + [dict(confidence=0.56, accuracy=0.0, mass=1.0)] + [None] * 4
    curves = dict.fromkeys(
        evidence.train.ARMS, dict(binary=bins, multiclass=bins, regression=[1 / 12] * 12)
    )
    plots.render(tmp_path, curves)
    calibration = ElementTree.parse(tmp_path / "calibration.svg")
    assert len(calibration.findall(".//{*}circle")) == 8
    residuals = ElementTree.parse(tmp_path / "residuals.svg")
    assert len(residuals.findall(".//{*}g[@id='bins']/{*}rect")) == 48
    with pytest.raises(ValueError, match="probability"):
        plots.render(
            tmp_path,
            dict.fromkeys(
                evidence.train.ARMS,
                dict(binary=[None] * 10, multiclass=bins, regression=[1 / 12] * 12),
            ),
        )


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_query_traces_must_recover_every_seed_and_error(evidence: Any, task: str) -> None:
    public = import_module("architecture35.diagnostics")
    rows: list[dict[str, Any]] = []
    changes = np.asarray([[0.2, -0.1], [0.1, -0.3]])
    scores = {"tabicl": np.zeros_like(changes), "axial": changes}
    order = ["axial", "tabicl"]
    for _ in range(2):
        data: dict[str, Any] = dict(task=task, queries=5)
        for seed in evidence.frozen.SCHEDULES:
            data[f"tabicl_{seed}"] = "0.4"
            data[f"axial_{seed}"] = "0.3"
        rows.append(data)
    _, expected = public.extremes(rows, scores, order)
    traces = list(expected.values())
    power = 2 if task == "regression" else 1
    for trace in traces:
        for seed in evidence.frozen.SCHEDULES:
            trace["per_seed"].append(
                dict(
                    seed=seed,
                    queries=5,
                    better=4,
                    worse=1,
                    equal=0,
                    baseline_squared_sum=5 * 0.4**power,
                    contender_squared_sum=5 * 0.3**power,
                )
            )
    public.check_traces(rows, scores, order, traces)
    with pytest.raises(ValueError, match="trace"):
        public.check_traces(rows, scores, order, traces[:1])
    record = traces[1]["per_seed"][0]
    for key in ("seed", "queries", "better", "baseline_squared_sum", "contender_squared_sum"):
        record[key] += 1
        with pytest.raises(ValueError, match="trace"):
            public.check_traces(rows, scores, order, traces)
        record[key] -= 1


def test_released_speed_and_mfu_use_paired_times_and_exposure(evidence: Any) -> None:
    budget = evidence.audit.budget
    rows: list[dict[str, str]] = []
    for arm, seed in evidence.KEYS:
        mfu = evidence.audit.compute.rate(1000000000, 1000)
        rows.append(
            dict(
                arm=arm,
                seed=str(seed),
                views="20000",
                steps="5000",
                train_s="1000",
                worker_s="1100",
                gpu="NVIDIA A100-SXM4-80GB",
                calls="1",
                peak_gib="8",
                tables_s="20",
                mfu=str(mfu),
                forward_flops="1000000000",
                flags="below_floor below_target",
                modeled_compute_usd=str(1100 * budget.COST),
            )
        )
    evidence.check_training(rows, 5000)
    for key in (
        "views",
        "steps",
        "train_s",
        "worker_s",
        "tables_s",
        "mfu",
        "flags",
        "gpu",
        "peak_gib",
    ):
        with pytest.raises(ValueError, match="training"):
            evidence.check_training([dict(rows[0], **{key: "0"}), *rows[1:]], 5000)
    with pytest.raises(ValueError, match="training"):
        evidence.check_training([rows[1], *rows[1:]], 5000)


def test_loss_curve_weights_only_steps_with_a_matching_specialist(evidence: Any) -> None:
    mixed = [(0, 5, classes) for classes in (2, 0, 0, 0)]
    classification = [mixed[0]] * 4
    regression = [mixed[1]] * 4
    entries = mixed + classification + regression + classification
    logs = [
        dict(step=2, updates=2, cross_entropy=0.75, pinball=0.5),
        dict(step=3, updates=1, pinball=0.1),
        dict(step=4, updates=1, cross_entropy=0.3),
    ]
    curve = evidence.audit.learning(entries, logs, period=4)
    assert len(curve) == 1
    assert curve[0]["end"] == 4
    assert curve[0]["classification"] == 3
    assert curve[0]["regression"] == 2
    assert curve[0]["pinball"] == pytest.approx(0.3)
    assert curve[0]["cross_entropy"] == pytest.approx(0.6)
    for wrong in (
        dict(logs[1], cross_entropy=1.0),
        dict(step=3, updates=1),
        dict(logs[1], pinball=float("inf")),
        dict(logs[1], step=5),
    ):
        with pytest.raises(ValueError, match="loss"):
            evidence.audit.learning(entries, [logs[0], wrong, logs[2]], period=4)


def test_median_response_does_not_hide_flat_datasets(evidence: Any) -> None:
    diagnostic = import_module("architecture35.diagnostics")
    row = diagnostic.variation_summary([0.000002, 0.0008, 0.34, 0.51, 0.72])
    assert row["datasets"] == 5
    assert row["median"] == 0.34
    assert row["minimum"] == 0.000002
    assert row["below_0_001"] == 2
    with pytest.raises(ValueError, match="spread"):
        diagnostic.variation_summary([float("nan"), 0.3])


def test_rare_class_rank_can_improve_without_any_minority_calls(evidence: Any) -> None:
    diagnostic = import_module("architecture35.diagnostics")
    # First label is rare in the context. Query frequencies reverse that order.
    context = ["x"] + ["y"] * 9
    truth = ["x", "x", "y"]
    record = dict(classes=["x", "y"], values=[[0.4, 0.6], [0.3, 0.7], [0.1, 0.9]])
    row = diagnostic.minority(context, truth, record)
    assert row["prevalence"] == pytest.approx(2 / 3)
    assert row["roc_auc"] == row["average_precision"] == 1
    assert row["predicted_rate"] == row["recall"] == 0
    assert row["majority_recall"] == 1
    tied = dict(classes=["y", "x"], values=[[0.5, 0.5]] * 3)
    row = diagnostic.minority(context, truth, tied)
    assert row["roc_auc"] == 0.5
    assert row["average_precision"] == pytest.approx(2 / 3)
    assert row["predicted_rate"] == 0
    for bad in (["x", "y"], ["x"] * 2 + ["y"] * 8):
        with pytest.raises(ValueError, match="minority"):
            diagnostic.minority(bad, truth, record)
    with pytest.raises(ValueError, match="minority"):
        diagnostic.minority(context, ["x"] * 3, record)


def test_intervention_plot_keeps_both_seeds_and_true_errors(evidence: Any) -> None:
    from xml.etree import ElementTree

    plots = import_module("architecture35.plots")
    rows = [
        dict(arm=arm, seed=seed, task="regression", tables=24, error=0.6789, shuffled_error=0.963)
        for arm, seed in evidence.KEYS
    ]
    newer = [dict(row, error=0.5123) for row in rows[::-1]]
    svg = plots.intervention(rows, newer)
    assert len(ElementTree.fromstring(svg).findall(".//{*}g[@id='effects']/{*}g")) == 16
    assert "0.679" in svg
    assert "0.512" in svg
    for invalid in (rows[:-1], [*rows, rows[1]], [dict(rows[0], tables=12), *rows[1:]]):
        with pytest.raises(ValueError, match="intervention"):
            plots.intervention(rows, invalid)
