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
