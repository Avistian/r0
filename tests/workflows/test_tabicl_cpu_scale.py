"""Second-scale runs must use the exact same synthetic tables and targets."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def cpu_scale(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("scale_cpu")


def test_binary_exposure_uses_the_classifiers_per_update_denominator(
    cpu_scale: ModuleType,
) -> None:
    balance = import_module("batch_balance")
    tasks = ["binary", "regression", "regression", "regression"]
    tasks += ["binary", "multiclass", "multiclass", "multiclass"]
    tasks += ["regression"] * 4
    counts = balance.measure([{"task_type": t} for t in tasks])
    assert counts["views"] == {"binary": 2, "multiclass": 3, "regression": 7}
    assert counts["steps"] == {"classification": 2, "regression": 2}
    assert counts["binary_only_steps"] == 1
    assert counts["binary_with_multiclass_steps"] == 1
    assert counts["binary_share_of_classification_views"] == pytest.approx(2 / 5)
    assert counts["binary_share_of_classification_loss_weight"] == pytest.approx(1.25 / 2)
    declared = [dict(task_type="multiclass" if t == "binary" else t) for t in tasks]
    assert balance.measure(declared, tasks) == counts
    with pytest.raises(ValueError, match="routing"):
        balance.measure(declared, [*tasks[:1], "binary", *tasks[2:]])
    with pytest.raises(ValueError, match="complete"):
        balance.measure([{"task_type": t} for t in tasks[:-1]])
    with pytest.raises(ValueError, match="task"):
        balance.measure([{"task_type": t} for t in ["wrong", *tasks[1:]]])


@pytest.mark.parametrize("mix", ["10000", "native45", "history-nine"])
@pytest.mark.parametrize("letter", ["a", "b"])
def test_second_scale_preserves_task_optimization_and_rows(
    cpu_scale: ModuleType, mix: str, letter: str
) -> None:
    base = cpu_scale.modal_reference.spec(f"v2-{mix}-{letter}")
    spec = cpu_scale.settings(mix, letter)
    assert spec == dict(
        base,
        profile="cpu",
        precision="fp32",
        checkpoint_above=64,
        table_batch_columns=96,
        snapshot_step=5000,
    )
    assert cpu_scale.tabicl_train.tabicl_specialists.loss_modes(spec) == (True, False)
    assert spec["steps"] == 10_000
    assert spec["batch"] == 4


def test_second_scale_checks_the_original_plan_before_using_it(cpu_scale: ModuleType) -> None:
    record = dict(seed=36701, schedules={"10000": {"schedule": "a"}})
    with pytest.raises(ValueError, match="different schedule"):
        cpu_scale.checked_plan(record, "10000", "a", {"training": []})
    with pytest.raises(ValueError, match="different seed"):
        cpu_scale.checked_plan(record, "10000", "b", {"training": []})
    with pytest.raises(ValueError, match="prespecified"):
        cpu_scale.settings("binary", "a")


def test_typed_graph_coverage_uses_four_views_per_physical_table(
    cpu_scale: ModuleType,
) -> None:
    probe = import_module("graph_exposure")
    receipt = dict(
        tables=10000,
        features=123456,
        categorical_features=61234,
        categorical_tables=7500,
        binary_views=13336,
        multiclass_views=13332,
        regression_views=13332,
        context_rows=30720000,
        query_targets=10240000,
    )
    views = dict(
        tables=40000,
        features=493824,
        categorical_features=244936,
        categorical_tables=30000,
        binary=13336,
        multiclass=13332,
        regression=13332,
        wide_above_64=0,
        context_rows=30720000,
        queries=10240000,
        mixed_tables=29996,
    )
    probe.check_counts(receipt, views)
    for key in views.keys() - {"mixed_tables"}:
        with pytest.raises(ValueError, match="coverage"):
            probe.check_counts(receipt, {**views, key: views[key] + 1})


def test_second_scale_requires_two_distinct_verified_training_runs(cpu_scale: ModuleType) -> None:
    study = import_module("cpu_study")
    runs: dict[str, dict[str, object]] = {}
    for letter, seed in (("a", 36701), ("b", 36702)):
        control = cpu_scale.read(cpu_scale.DOC / f"mixture-plans-{letter}.json")
        runs[letter] = dict(
            diagnostic_only=True,
            seed=seed,
            spec=cpu_scale.settings("10000", letter),
            schedule=control["schedules"]["10000"]["schedule"],
            checkpoints={str(n): dict(fingerprint=letter + str(n)) for n in (0, 5000, 10000)},
        )
    a, b = runs.values()
    assert study.identities(runs, "10000") == {
        f"cpu-v2-10000-{k}": (k + "10000", v["schedule"]) for k, v in runs.items()
    }
    for invalid in (
        {"a": a},
        {"a": a, "b": a},
        {"a": a, "b": dict(b, schedule=a["schedule"])},
        {"a": a, "b": dict(b, checkpoints=a["checkpoints"])},
        {"a": a, "b": dict(b, spec=dict(cpu_scale.settings("10000", "b"), steps=9999))},
    ):
        with pytest.raises(ValueError, match="paired"):
            study.identities(invalid, "10000")


def test_codes_comparison_requires_same_rows_and_batch_counts(cpu_scale: ModuleType) -> None:
    study = import_module("source_effect")
    typed = {
        "seed": 36701,
        "training_counts": {"500": {"cross_entropy": 1200, "pinball_per_quantile": 800}},
        "training_order": "same four passes",
        "coverage": {"tables": 10000},
        "schedule_sha256": "typed",
        "diagnostic_only": True,
    }
    codes = dict(typed, schedule_sha256="codes")
    study.check_pair(typed, codes)
    for bad in (
        typed,
        dict(codes, training_counts={}),
        dict(codes, training_order="swapped"),
        dict(codes, coverage={}),
        dict(codes, seed=36702),
    ):
        with pytest.raises(ValueError, match="observation"):
            study.check_pair(typed, bad)
    with pytest.raises(ValueError, match="codes"):
        study.paired(None, None, "paper", "typed", control="codes")
    with pytest.raises(ValueError, match="codes"):
        study.paired(None, None, "cpu", "native45", control="codes")


def test_cross_scale_comparison_matches_initialization_and_training_schedule(
    cpu_scale: ModuleType,
) -> None:
    study = import_module("source_effect")
    spec = cpu_scale.settings("native45", "a")
    info = cpu_scale.read(cpu_scale.DOC / "mixture-plans-a.json")["schedules"]["native45"]
    steps = {
        str(step): dict(fingerprint=f"weight{step}", macro=step / 20000)
        for step in (0, 5000, 10000)
    }
    replay = dict(
        seed=36701,
        spec=spec,
        diagnostic_only=True,
        checkpoints=steps,
        schedule=info["schedule"],
        parameters=333921,
    )
    run = study.local(replay, "native45", "a", info["schedule"])
    assert run["initial"] == "weight0"
    assert run["exports"] == {5000: "weight5000", 10000: "weight10000"}
    for changed in (
        dict(replay, schedule="bad"),
        dict(replay, seed=36702),
        dict(replay, parameters=333920),
        dict(replay, spec=dict(spec, steps=5000)),
        dict(replay, checkpoints={"0": steps["0"], "10000": steps["10000"]}),
        dict(replay, checkpoints={**steps, "5000": steps["0"]}),
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            study.local(changed, "native45", "a", info["schedule"])
