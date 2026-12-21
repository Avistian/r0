"""Exercise the fresh-data, checkpoint and cost boundaries of the 15k follow-up."""

import csv
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.usefixtures("architecture35_scripts")
ROOT = Path(__file__).parents[2] / "docs" / "verification" / "issue35"


def test_retain_exact_six_parent_weights_and_reject_any_other_recipe() -> None:
    train = import_module("architecture35.train")
    cont = import_module("architecture35.continuation")
    with (ROOT / "medium" / "attempts.csv").open() as stream:
        states = {
            r["attempt"]: r["state_sha256"] for r in csv.DictReader(stream) if r["end"] == "10000"
        }
    with (ROOT / "medium" / "identities.csv").open() as stream:
        identities = {
            (r["arm"], int(r["seed"])): r["fingerprint"]
            for r in csv.DictReader(stream)
            if r["step"] == "10000"
        }
    assert len(states) == len(cont.PARENTS) == len(identities) == 6
    for (arm, seed), fingerprint in identities.items():
        key = states[f"medium-muon-{arm}-{seed}-02"]
        assert cont.PARENTS[arm, seed] == (key, fingerprint)
        recipe = train.Recipe(arm, seed, "medium", 5000, "muon", extend=True)
        record = recipe.record()
        assert record["parent"] == key
        assert record["version"] == "r0-35-v4"
        assert record["lr"] == 0.0001
        assert record["cache"] == cont.MANIFEST
        assert record["schedule"] == cont.SCHEDULES[seed]
        assert train.Recipe.decode(record) == recipe
        with pytest.raises(ValueError, match="recipe"):
            train.Recipe.decode(dict(record, parent="wrong"))
        old = train.Recipe(arm, seed, "medium", 10000, "muon").record()
        assert old["cache"] != record["cache"]
        assert old["schedule"] != record["schedule"]
        assert old["lr"] == 0.0008
        assert "extend" not in old
    for profile, steps, method in (
        ("small", 5000, "muon"),
        ("medium", 10000, "muon"),
        ("medium", 5000, "scaled"),
    ):
        with pytest.raises(ValueError, match="recipe"):
            train.Recipe("tabicl", 36701, profile, steps, method, extend=True)


def test_parent_and_resume_are_distinct_modes(tmp_path: Path) -> None:
    launch = import_module("architecture35.launch")
    request = ("medium", "axial", 36702, 5000, 0, None, "muon")
    with pytest.raises(ValueError, match="parent"):
        launch.request(*request, extend=True)
    with pytest.raises(ValueError, match="parent"):
        launch.request(*request, extend=False, parent=tmp_path)
    with pytest.raises(ValueError, match="parent"):
        launch.request(
            "medium", "axial", 36702, 5000, 100, tmp_path, "muon", extend=True, parent=tmp_path
        )
    with pytest.raises(ValueError, match="medium"):
        launch.request("small", None, None, None, 0, None, extend=True)
    survey = launch.request("medium", None, None, None, 0, None, extend=True)
    assert survey["extend"] is True
    assert survey["monitor"]
    assert survey["method"] == "muon"


def test_full_pair_budget_has_no_additional_credit() -> None:
    budget = import_module("architecture35.budget")
    screen = import_module("architecture35.screen")
    remaining = Decimal("25.50699272") - budget.maximum("survey")
    per_segment = budget.maximum("train")
    assert Decimal(12) * per_segment < remaining < Decimal(13) * per_segment
    times = dict.fromkeys(("tabicl", "axial", "latent-row"), 0.35)
    overhead = dict.fromkeys(times, 12.0)
    assert screen.medium_horizon(times, remaining, extend=True, probes=overhead) == 5000
    assert (
        screen.medium_horizon(
            times, 12 * per_segment - Decimal(".01"), extend=True, probes=overhead
        )
        == 0
    )
    assert (
        screen.medium_horizon(times, remaining, extend=True, probes=dict.fromkeys(times, 100.0))
        == 0
    )
    with pytest.raises(ValueError, match="fixed probe"):
        screen.medium_horizon(times, remaining, extend=True)
    assert screen.medium_horizon(times, remaining) == 0
    with pytest.raises(ValueError, match="survey"):
        screen.medium_horizon({"axial": 0.2}, remaining, extend=True)
    with pytest.raises(ValueError, match="ledger"):
        budget.next_record([], "survey", dict(profile="medium", extend=True))


def test_untrusted_parent_refused_before_deserialization(tmp_path: Path) -> None:
    train = import_module("architecture35.train")
    recipe = train.Recipe("latent-row", 36701, "medium", 5000, "muon", extend=True)
    other = tmp_path / "weights.pt"
    other.write_bytes(b"not the approved checkpoint")
    with pytest.raises(ValueError, match="parent"):
        train.Run(recipe, "cpu").start_from(other)


def test_promotion_accounts_for_two_looks_and_two_challengers() -> None:
    import numpy as np

    rank = import_module("architecture35.rank")
    tasks = ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
    data = np.tile(np.linspace(-0.02, 0.04, 48), (2, 1))
    first = rank.estimate(tasks, data, profile="medium")
    next_look = rank.estimate(tasks, data, profile="medium", extend=True)
    assert first["ci95"] == next_look["ci95"]
    assert next_look["family_ci"][0] < first["family_ci"][0]
    assert first["family_ci"][1] < next_look["family_ci"][1]
    good = dict(
        overall=0.012,
        per_seed=[0.009, 0.015],
        by_task=dict.fromkeys(set(tasks), 0.012),
        family_ci=[0.001, 0.023],
    )
    assert rank.admission(good, 64, extend=True)["eligible"]
    assert rank.admission(dict(good, family_ci=[0, 0.022]), 64)["eligible"]
    for change in (
        dict(per_seed=[-0.01, 0.034]),
        dict(family_ci=[-0.001, 0.024]),
        dict(overall=0.009),
        dict(by_task={"binary": -0.03}),
    ):
        assert not rank.admission({**good, **change}, 64, extend=True)["eligible"]
    assert not rank.admission(good, 64.1, extend=True)["eligible"]


def test_new_phase_must_have_medium_survey_and_cannot_reuse_old_inputs(
    tmp_path: Path,
) -> None:
    import json

    audit = import_module("architecture35.audit")
    evidence = import_module("architecture35.evidence")
    frozen = import_module("architecture35.frozen")
    train = import_module("architecture35.train")
    parent = json.loads((ROOT / "medium" / "survey.json").read_text())
    recipe = train.Recipe("tabicl", 36701, "medium", 5000, "muon", extend=True)
    with pytest.raises(ValueError, match="survey"):
        audit.qualify(parent, recipe, parent["tree"], parent["data"])
    with pytest.raises(ValueError, match="continuation"):
        evidence.verify_method(dict(parent, extend=True, steps=5000), None)
    (tmp_path / "cache.json").write_text(json.dumps({"index": frozen.INDEX}))
    with pytest.raises(ValueError, match="manifest"):
        frozen.verify(tmp_path, extend=True)


def test_parent_cpu_replay_remains_unchanged() -> None:
    evidence = import_module("architecture35.evidence")
    progress, decision = evidence.replay(ROOT / "medium")
    assert set(progress) == {"0", "5000", "10000"}
    assert decision["eligible"] == []


def test_shared_ledger_seals_first_phase_and_charges_all_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import json

    budget = import_module("architecture35.budget")
    records: list[dict[str, Any]] = []
    for phase in ["survey", *(["train"] * 12)]:
        records.append(budget.next_record(records, phase, dict(phase=phase, profile="medium")))
    prefix = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    packet = dict(phase="survey", profile="medium", extend=True)
    with pytest.raises(ValueError, match="ledger"):
        budget.next_record(records, "survey", packet)
    monkeypatch.setattr(budget, "PARENT_LEDGER", hashlib.sha256(prefix.encode()).hexdigest())
    records.append(budget.next_record(records, "survey", packet))
    assert records[-1]["screen_usd"] == "25.78676784"
    with pytest.raises(ValueError, match="sealed"):
        budget.next_record(records, "train", dict(profile="medium"))
    training: dict[str, Any] = dict(
        packet, phase="train", survey="app", funded_by=records[-1]["utc"]
    )
    cells: list[tuple[str, int]] = list(import_module("architecture35.continuation").PARENTS)
    training["funding"] = dict.fromkeys([arm for arm, _ in cells], 2)
    for arm, seed in cells * 2:
        row = dict(training, recipe=dict(arm=arm, seed=seed))
        records.append(budget.next_record(records, "train", row))
    assert records[-1]["screen_usd"] == "48.98601456"
    assert records[-1]["gross_usd"] == "413.95280904"
    with pytest.raises(ValueError, match="cap"):
        budget.next_record(records, "survey", packet)


def test_new_validation_sequence_is_complete_and_flags_collapse() -> None:
    p = import_module("graph_supply.fixed_probe")
    audit = import_module("architecture35.audit")
    recipe = import_module("architecture35.train").Recipe(
        "axial", 36702, "medium", 5000, "muon", extend=True
    )
    records: list[dict[str, Any]] = [
        dict(
            stage="probe",
            seed=36702,
            arm="axial",
            step=i * 1000,
            scores=dict.fromkeys(p.TASKS, 0.5),
            alerts=[],
            panel=p.SEAL,
            seconds=1.5,
            buckets=[
                dict(rows=n, task=t, count=count, skill=0.5, loss=1, spread=0.5)
                for n, counts in p.COUNTS.items()
                for t, count in zip(p.TASKS, counts, strict=True)
            ],
        )
        for i in range(6)
    ]
    audit.probe_history(recipe, records)
    for bad in (records[1:], records[:-1], list(reversed(records))):
        with pytest.raises(ValueError, match="sequence"):
            audit.probe_history(recipe, bad)
    for b in records[2]["buckets"]:
        if b["task"] == "regression":
            b["spread"] = 0.0
    with pytest.raises(ValueError, match="collapsed"):
        audit.probe_history(recipe, records)


def test_operator_requires_all_fast_decisions_without_transmitting_them(tmp_path: Path) -> None:
    import json
    from shutil import copyfile

    w = import_module("architecture35.watch")
    summary = w.preflight()
    assert len(summary) == 6
    assert all(r["best_step"] == 10000 and not r["stop"] for r in summary)
    packet = import_module("architecture35.launch").PAYLOAD
    assert "scripts/graph_supply/fixed_probe.py" in packet
    private = (
        "dev_panel",
        "dev_worker",
        "watch.py",
        "fast-",
        "tabarena",
        "continuity.py",
        "comparison",
    )
    assert not any(term in name for term in private for name in packet)
    for filename in ["identities.csv", "fast-0.json", "fast-5000.json", "fast-10000.json"]:
        copyfile(w.PARENT / filename, tmp_path / filename)
    assert w.preflight(tmp_path) == summary
    file = tmp_path / "fast-5000.json"
    original = w.read(file)
    for field, value, reason in (
        ("fingerprint", "wrong", "weights"),
        ("step", 2500, "step"),
        ("seed", 36702, "repeated"),
        ("splits_sha256", "0" * 64, "historical"),
    ):
        changed = [dict(original[0], **{field: value}), *original[1:]]
        file.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=reason):
            w.preflight(tmp_path)
    file.write_text(json.dumps(original[1:]))
    with pytest.raises(ValueError, match="incomplete"):
        w.preflight(tmp_path)


def test_opening_proof_checks_every_query_and_the_public_errors(tmp_path: Path) -> None:
    import hashlib
    import json
    from shutil import copyfile

    queries = import_module("mixture367.tabicl_queries")
    proof = import_module("architecture35.continuity")
    data = [dict(values=[0.1, 0.9])]
    net = import_module("architecture35.train").Recipe("axial", 36702, "medium", 10000, "muon")
    parent = import_module("architecture35.continuation").PARENTS["axial", 36702]
    expected = hashlib.sha256(
        queries.encode(dict(step=10000, recipe=net.record(), fingerprint=parent[1]), data)
    ).hexdigest()
    assert proof.reencode("axial", 36702, data) == expected
    data[0]["values"].reverse()
    assert proof.reencode("axial", 36702, data) != expected
    folder = ROOT / "medium"
    copyfile(folder / "identities.csv", tmp_path / "identities.csv")
    copyfile(folder / "errors-10000.csv", tmp_path / "errors-0.csv")
    rows = [
        dict(
            arm=r["arm"],
            seed=int(r["seed"]),
            queries=40837,
            opening_sha256=s["queries_sha256"],
            with_parent_metadata=r["queries_sha256"],
        )
        for r, s in zip(proof.snapshots(folder, 10000), proof.snapshots(folder, 0), strict=True)
    ]
    linked = tmp_path / "continuity.json"
    linked.write_text(json.dumps(rows))
    proof.verify(tmp_path)
    linked.write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError, match="proof"):
        proof.verify(tmp_path)
    copyfile(folder / "errors-5000.csv", tmp_path / "errors-0.csv")
    with pytest.raises(ValueError, match="errors"):
        proof.verify(tmp_path)


def test_long_shape_diagnostics_keep_expired_and_oom_cases_explicit() -> None:
    import time

    limits = import_module("architecture35.boundaries")
    compute = import_module("architecture35.compute")
    rows: list[dict[str, Any]] = []

    def record(**values: Any) -> None:
        rows.append(values)

    limits.measure(time.monotonic(), record)
    assert len(rows) == 12
    assert {r["rows"] for r in rows} == {25000, 60000}
    assert {r["features"] for r in rows} == {512}
    assert {(r["rows"], r["context"]) for r in rows} == {(25000, 18750), (60000, 48000)}
    assert {r["status"] for r in rows} == {"NOT_RUN"}
    expired = limits.validate(rows)
    rows[0].update(status="OOM", peak_gib=78.4, reserved_gib=79.0)
    assert limits.validate(rows) != expired
    with pytest.raises(ValueError, match="incomplete"):
        limits.validate(rows[1:])
    rows[0].update(training_s=0.1)
    with pytest.raises(ValueError, match="OOM"):
        limits.validate(rows)
    with pytest.raises(ValueError, match="unmatched"):
        limits.validate(list(reversed(rows)))
    for row in rows:
        flops = compute.forward(
            "medium", row["arm"], row["rows"], 512, row["context"], row["classification"]
        )
        row.update(
            step=2,
            status="MEASURED",
            peak_gib=41.0,
            reserved_gib=44.0,
            grad_norm=2.0,
            inference_s=1.0,
            inference_peak_gib=30.0,
            forward_flops=flops,
            mfu=compute.rate(flops, 4.0),
            training_s=4.0,
        )
        row["cross_entropy" if row["classification"] else "pinball"] = 0.15
    assert len(limits.validate(rows)) == 64
    rows[-1]["mfu"] = 0.99
    with pytest.raises(ValueError, match="measurement"):
        limits.validate(rows)


def test_endpoint_influence_reproduces_the_known_10k_reversal() -> None:
    import numpy as np

    endpoints = import_module("architecture35.endpoints")
    release = import_module("architecture35.evidence")
    rows, values = release.read_errors(ROOT / "medium" / "errors-10000.csv", profile="medium")
    tasks = [r["task"] for r in rows]
    shifts = values["latent-row"] - values["tabicl"]
    result = endpoints.sensitivity(tasks, shifts)
    assert result["lowest"]["number"] == 3
    assert result["lowest"]["after_omission"] == pytest.approx(-0.00253, abs=0.000005)
    assert result["reversals"] >= 1
    with pytest.raises(ValueError, match="unpaired"):
        endpoints.sensitivity(tasks, np.zeros((1, 48)))
