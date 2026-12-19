"""Paired source substitutions keep every task, output vocabulary and window in place."""

import hashlib
import json
import sys
from collections import Counter
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def match(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.setattr(sys, "path", [str(scripts), *sys.path])
    return import_module("mixture367.blend_schedule")


def fixture(match: ModuleType, name: str) -> list[dict[str, object]]:
    typed = import_module("mixture367.typed_schedule")
    origin = dict(N="native", H="history", T="nine-wide", E="equal-weight")
    remaining = {
        "common": [3034, 983, 983],
        "HHH": [75, 588, 587],
        "TTT": [75, 587, 588],
        "NNH": [75, 588, 587],
        "ENT": [60, 470, 470],
        "EET": [15, 117, 118],
    }
    column = ("blend", "more", "pair").index(name)
    records: list[dict[str, object]] = []
    for i, slot in enumerate(typed.addresses()):
        k = int(slot) % 3
        role = next(key for key, counts in remaining.items() if counts[k])
        remaining[role][k] -= 1
        arm = "fresh" if role == "common" else origin[role[column]]
        records.append(
            dict(
                identity=f"{i:064x}",
                source_sha256=f"{i + 10000:064x}",
                sha256=f"{i + 20000:064x}",
                vocabulary="declared",
                classes=typed.class_count(slot),
                task_type=("binary", "multiclass", "regression")[k],
                active=16,
                slot=slot,
                origin=arm,
                role=role,
                blend=match.VERSIONS[name],
            )
        )
    return records


def test_matched_schedules_preserve_every_update(match: ModuleType) -> None:
    typed = import_module("mixture367.typed_schedule")
    schedules = import_module("mixture367.mixture_schedule")
    totals = {
        "blend": (1250, 1250, 1250, 1250),
        "more": (2250, 1250, 1250, 250),
        "pair": (0, 2500, 2500, 0),
    }
    shared = None
    for name in totals:
        records = fixture(match, name)
        counts = Counter(r["origin"] for r in records)
        arms = ("native", "history", "nine-wide", "equal-weight")
        assert tuple(counts[k] for k in arms) == totals[name]
        plan = typed.training(
            records, schedules.digest(records), 36701, version=match.VERSIONS[name]
        )
        signature = [(r["slot"], r["task_type"], r.get("class_order"), r["window"]) for r in plan]
        if shared is None:
            shared = signature
        assert signature == shared
        assert len(plan) == 40000
        assert all("arm" not in r and r["vocabulary"] == "declared" for r in plan)
        with pytest.raises(ValueError, match="graph request"):
            typed.training(records, schedules.digest(records), 36701)


def test_wrong_draw_role_overlap_and_class_capacity_fail(match: ModuleType) -> None:
    typed = import_module("mixture367.typed_schedule")
    schedules = import_module("mixture367.mixture_schedule")
    records = fixture(match, "more")
    for field, value in {
        "origin": "native",
        "role": "NNH",
        "classes": 3,
        "active": True,
        "slot": 100000,
        "blend": match.VERSIONS["pair"],
        "source_sha256": records[1]["identity"],
        "archive": "unexpected",
    }.items():
        altered = [dict(records[0], **{field: value}), *records[1:]]
        with pytest.raises(ValueError, match="matched task|identity"):
            typed.training(
                altered, schedules.digest(altered), 36701, version=match.VERSIONS["more"]
            )
    with pytest.raises(ValueError, match="identity"):
        typed.training(
            records,
            schedules.digest(records),
            36701,
            version=match.VERSIONS["more"],
            exclude={records[0]["identity"]},
        )
    replaced = [dict(records[0], role="TTT", origin="nine-wide"), *records[1:]]
    with pytest.raises(ValueError, match="quota"):
        typed.training(replaced, schedules.digest(replaced), 36701, version=match.VERSIONS["more"])


def test_search_grid_preserves_class_capacity_and_rejects_relabeling(match: ModuleType) -> None:
    typed = import_module("mixture367.typed_schedule")
    scripts = import_module("mixture367.mixture_schedule")
    total = Counter(typed.class_count(n) for n in typed.addresses())
    quotas = [match.grid_counts(n, p) for n in match.GRAPHS for p in match.RATIOS]
    assert len(quotas) == 9
    for quota in quotas:
        assert sum(quota.values()) == 10000
        assert quota["common", 2] == 2950
        assert sum(v for (a, _), v in quota.items() if a == "common") in (3500, 5000, 6500)
        assert Counter(k for (_, k), v in quota.items() for _ in range(v)) == total
    version = match.VERSIONS["search"]
    rows = fixture(match, "more")
    counts = quotas[0].copy()
    for r in rows:
        k = r["classes"]
        label = next(a for (a, c), v in counts.items() if k == c and v)
        counts[label, k] -= 1
        r.update(origin="fresh" if label == "common" else label, role="search", blend=version)
    assert len(typed.training(rows, scripts.digest(rows), 36701, version=version)) == 40000
    rows[0]["origin"] = "native" if rows[0]["origin"] != "native" else "history"
    with pytest.raises(ValueError, match="quota"):
        typed.training(rows, scripts.digest(rows), 36701, version=version)


def test_matched_archive_cannot_cross_conditions(
    match: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = import_module("mixture367.typed_remote")
    typed = import_module("mixture367.typed_schedule")
    probe = import_module("mixture367.modal_reference")
    archive = tmp_path / "tables.zip"
    payload = b"synthetic tables"
    archive.write_bytes(payload)
    pins = dict(
        archive=hashlib.sha256(payload).hexdigest(),
        index="9" * 64,
        size=len(payload),
        files=10160,
    )
    version = match.VERSIONS["more"]
    monkeypatch.setattr(remote, "BLENDS", {**remote.BLENDS, version: pins})
    remote.check("v2-more-a", archive)
    for letter in "ab":
        spec = probe.spec(f"v2-more-{letter}")
        assert spec == dict(
            probe.spec(f"v2-10000-{letter}"),
            mixture=version,
            graph_index=pins["index"],
            segment_steps=5000,
        )
        inputs = dict(publications=dict(typed=pins["index"], **typed.MONITORS))
        audit = dict(
            spec=spec, schedule=inputs, schedule_sha256="plan", distinct_training_tables=10000
        )
        plan, raw = probe.plan_run(audit, "rev", False)
        assert plan["typed_archive_sha256"] == pins["archive"]
        assert not plan["read_only"]
        assert 0 < Decimal(plan["modeled_usd"]) < 2
        assert json.loads(raw) == audit
        wrong = dict(publications=dict(typed=remote.PINS["index"], **typed.MONITORS))
        with pytest.raises(ValueError, match="publication"):
            probe.plan_run(dict(audit, schedule=wrong), "rev", True)
    for other in ("typed", "10000", "blend", "pair", "search"):
        with pytest.raises(ValueError, match="archive"):
            remote.check(f"v2-{other}-a", archive)


def test_each_matched_pin_identifies_the_audited_views_for_both_seeds(match: ModuleType) -> None:
    probe = import_module("mixture367.modal_reference")
    remote = import_module("mixture367.typed_remote")
    doc = Path(__file__).parents[2] / "docs" / "verification" / "issue367" / "tabicl"
    populations = json.loads((doc / "matched-publication.json").read_bytes())["populations"]
    assert set(populations) == set(match.VERSIONS) == {"blend", "more", "pair", "search"}
    assert len({remote.pins(v)["archive"] for v in match.VERSIONS.values()}) == 4
    for name, version in match.VERSIONS.items():
        pin = remote.pins(version)
        assert pin["index"] == populations[name]["index_sha256"]
        for letter in "ab":
            condition = f"v2-{name}-{letter}"
            settings = probe.spec(condition)
            windows = json.loads((doc / f"paper-{condition}-windows.json").read_bytes())
            assert settings["mixture"] == version
            assert settings["graph_index"] == windows["index_sha256"] == pin["index"]
            assert settings["seed"] == windows["seed"]
            assert windows["coverage"] == populations[name]["views"]
