"""An audited context-only repeat keeps the original publication available and immutable."""

import hashlib
import json
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def remote(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.setattr(sys, "path", [str(scripts), *sys.path])
    return import_module("mixture367.typed_remote")


def test_only_a_distinct_audited_repeat_can_be_registered(
    remote: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = remote.blend_schedule.VERSIONS["search"]
    original = remote.pins(version)
    assert not remote.repeats(tmp_path)
    path = tmp_path / "search-repeat-pins.json"
    for alias in (original, dict(original, archive="1" * 64), dict(original, index="2" * 64)):
        path.write_text(json.dumps(alias))
        with pytest.raises(ValueError, match="distinct"):
            remote.repeats(tmp_path)
    valid = dict(original, index="2" * 64, archive="1" * 64)
    path.write_text(json.dumps(valid))
    with pytest.raises(ValueError, match="decision"):
        remote.repeats(tmp_path)
    record = dict(
        selected="search",
        original=original["index"],
        index=valid["index"],
        primary="3" * 64,
        errors="4" * 64,
        selection="5" * 64,
        replay="6" * 64,
        seal="7" * 64,
    )
    decision = tmp_path / "repeat-decision.json"
    expected = hashlib.sha256(json.dumps(record).encode()).hexdigest()
    monkeypatch.setattr(remote, "REPEAT_DECISION_SHA256", expected, raising=False)
    for changed in (
        dict(record, selected="more"),
        dict(record, original="0" * 64),
        dict(record, index="a" * 64),
        dict(record, primary=None),
        *(
            dict(record, **{k: "8" * 64})
            for k in ("primary", "errors", "selection", "replay", "seal")
        ),
    ):
        decision.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="decision"):
            remote.repeats(tmp_path)
    decision.write_text(json.dumps(record))
    assert remote.repeats(tmp_path) == {version: valid}
    (tmp_path / "pair-repeat-pins.json").write_text(json.dumps(valid))
    with pytest.raises(ValueError, match="single"):
        remote.repeats(tmp_path)


def test_repeat_preserves_spec_and_guards_for_each_seed(
    remote: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = import_module("mixture367.modal_reference")
    version = remote.blend_schedule.VERSIONS["search"]
    original = remote.pins(version)
    current = [probe.spec(f"v2-search-{k}") for k in "ab"]
    archive = tmp_path / "graph.zip"
    payload = b"input bytes for the second physical draw"
    archive.write_bytes(payload)
    extra = dict(
        archive=hashlib.sha256(payload).hexdigest(),
        index="9" * 64,
        size=len(payload),
        files=10160,
    )
    monkeypatch.setattr(remote, "REPEATS", {version: extra})
    repeat_conditions = remote.repeat_conditions(remote.REPEATS)
    assert repeat_conditions == {f"v2-search-repeat-{k}": f"v2-10000-{k}" for k in "ab"}
    monkeypatch.setattr(remote, "BASES", {**remote.BASES, **repeat_conditions})
    monkeypatch.setattr(probe, "CONDITIONS", tuple(set(probe.CONDITIONS) | set(repeat_conditions)))
    for k, expected in zip("ab", current, strict=True):
        name = f"v2-search-repeat-{k}"
        spec = probe.spec(name)
        assert spec == dict(expected, graph_index=extra["index"])
        assert probe.spec(f"v2-search-{k}") == expected
        remote.check(name, archive)
        with pytest.raises(ValueError, match="archive"):
            remote.check(f"v2-search-{k}", archive)
        for settings, publication in ((spec, extra), (expected, original)):
            refs = dict(typed=publication["index"], **remote.typed_schedule.MONITORS)
            schedule = dict(publications=refs)
            audit = dict(
                spec=settings,
                schedule=schedule,
                schedule_sha256="plan",
                distinct_training_tables=10000,
            )
            plan, _ = probe.plan_run(audit, "rev", False)
            assert plan.get("context_repeat", False) == (publication == extra)
            assert plan["typed_archive_sha256"] == publication["archive"]
            assert 0 < Decimal(plan["modeled_usd"]) < 2
            with pytest.raises(ValueError, match="publication"):
                remote.publication(schedule, dict(settings, graph_index="4" * 64))
        with pytest.raises(ValueError, match="publication"):
            remote.publication(
                dict(publications=dict(typed=original["index"], **remote.typed_schedule.MONITORS)),
                spec,
            )
