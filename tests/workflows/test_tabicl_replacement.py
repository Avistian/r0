"""Exercise the distinct replacement inputs using the original weights and exact slot traces."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
launch = import_module("mixture367.modal_reference")
ctx = import_module("mixture367.context_training")
split = import_module("mixture367.mixture_schedule")
remote = import_module("mixture367.typed_remote")


@pytest.fixture
def fresh(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    study = import_module("mixture367.replacement")
    if not study.BUNDLE:
        monkeypatch.setattr(launch, "CONDITIONS", (*launch.CONDITIONS, *study.CONDITIONS))
    monkeypatch.setattr(
        study,
        "BUNDLE",
        dict(index="a" * 64, archive=hashlib.sha256(b"bytes").hexdigest(), size=5, files=10160),
    )
    monkeypatch.setattr(
        study,
        "PINS",
        {
            s: {
                k: hashlib.sha256(f"{s}-{k}".encode()).hexdigest()
                for k in (
                    "schedule",
                    "fixed",
                    "varied",
                    "queries",
                    "fixed_support",
                    "varied_support",
                )
            }
            for s in (36701, 36702)
        },
    )
    monkeypatch.setattr(
        study, "AUDITS", {n: hashlib.sha256(n.encode()).hexdigest() for n in study.CONDITIONS}
    )
    monkeypatch.setattr(study, "PARENTS", {}, raising=False)
    return study


def test_replacement_is_a_distinct_archive_with_the_same_four_starting_states(
    fresh: ModuleType, tmp_path: Path
) -> None:
    bundle = tmp_path / "archive"
    bundle.write_bytes(b"bytes")
    assert set(fresh.CONDITIONS) == {
        f"v2-new-{mode}-{letter}" for mode in ("fixed", "varied") for letter in "ab"
    }
    for name in fresh.CONDITIONS:
        settings = launch.spec(name)
        familiar = launch.spec(name.replace("-new-", "-context-"))
        assert settings == dict(
            familiar, training_bank=fresh.TAG, graph_index=fresh.BUNDLE["index"]
        )
        assert launch.checked_settings({"spec": settings}) == settings
        origin = launch.spec("v2-search-repeat-" + name[-1])
        assert ctx.parent_spec(settings) == origin
        assert settings["initial_fingerprint"] == ctx.PINS[origin["seed"]]["weights"]
        assert ctx.parent_spec(familiar) == origin
        intermediate = dict(origin, graph_index=fresh.BUNDLE["index"])
        assert ctx.draw_spec(settings) == intermediate
        assert ctx.draw_spec(familiar) == origin
        with pytest.raises(ValueError, match="archive"):
            remote.check("v2-search-repeat-" + name[-1], bundle)
        for changes in (
            dict(graph_index=familiar["graph_index"]),
            dict(training_bank="wrong"),
            dict(lr=0.001),
        ):
            altered = dict(settings, **changes)
            with pytest.raises(ValueError, match="context training spec"):
                ctx.parent_spec(altered)
            with pytest.raises(ValueError, match="probe settings"):
                launch.checked_settings({"spec": altered})
    bundle.write_bytes(b"other")
    with pytest.raises(ValueError, match="digest"):
        remote.check("v2-new-varied-b", bundle)
    assert not set(fresh.CONDITIONS).intersection(remote.BASES)


def test_offline_archive_verifies_the_published_index_and_each_member(
    fresh: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    pack = import_module("mixture367.typed_bundle")
    archive = tmp_path / "training.zip"
    original = [{"slot": 1}]
    meta = {"index.json": b'[{"slot":1}]', "monitors.json": b"{}"}
    member = "ready/" + "3" * 64 + ".npz"
    tables = {member: hashlib.sha256(b"table").hexdigest()}
    fresh.BUNDLE["index"] = split.digest(original)

    def metadata(rows: object, held: object, index: str) -> tuple[dict[str, bytes], dict[str, str]]:
        if split.digest(rows) != index or held != {}:
            raise ValueError("unmatched index")
        return meta, tables

    monkeypatch.setattr(pack, "metadata", metadata)
    for header, body, problem in (
        (meta["index.json"], b"table", None),
        (b'[{"slot":2}]', b"table", "index"),
        (meta["index.json"], b"wrong", "table"),
    ):
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("index.json", header)
            z.writestr("monitors.json", b"{}")
            z.writestr(member, body)
        fresh.BUNDLE.update(
            size=archive.stat().st_size, archive=hashlib.sha256(archive.read_bytes()).hexdigest()
        )
        if problem:
            with pytest.raises(ValueError, match=problem):
                remote.check("v2-new-fixed-a", archive)
        else:
            remote.check("v2-new-fixed-a", archive)
        assert list(tmp_path.iterdir()) == [archive]


def test_archive_is_bound_to_the_new_spec_and_pinned_10k_schedule(
    fresh: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = launch.spec("v2-new-fixed-a")
    original = launch.spec("v2-context-fixed-a")
    fixed = fresh.BUNDLE
    public = dict(typed=fixed["index"], **remote.typed_schedule.MONITORS)
    manifest: dict[str, Any] = {"publications": public, "training": []}
    assert remote.publication(manifest, settings) == fixed
    with pytest.raises(ValueError, match="publication"):
        remote.publication(manifest, original)
    with pytest.raises(ValueError, match="context training spec"):
        remote.publication(manifest, dict(settings, steps=250))
    with pytest.raises(ValueError, match="context training spec"):
        remote.publication(manifest, dict(settings, training_bank="unknown"))
    with pytest.raises(ValueError, match="publication"):
        remote.publication(manifest, ctx.draw_spec(settings))
    with pytest.raises(ValueError, match="publication"):
        remote.publication(dict(manifest, publications={"typed": fixed["index"]}), settings)
    with pytest.raises(ValueError, match="schedule"):
        ctx.redraw(manifest, ctx.draw_spec(settings), settings)
    monkeypatch.setitem(fresh.PINS[36701], "schedule", split.digest(manifest))

    def sources(rows: object, base: object) -> list[dict[str, int]]:
        return [dict(slot=i) for i in range(16)]

    monkeypatch.setattr(ctx.training_windows, "sources", sources)
    with pytest.raises(ValueError, match="order"):
        ctx.redraw(manifest, ctx.draw_spec(settings), settings)


def fixture_audit(study: ModuleType, name: str) -> dict[str, Any]:
    spec = launch.spec(name)
    policy = spec["context_policy"]
    seed = spec["seed"]
    values = study.PINS[seed]
    source = dict(
        revision=launch.context_probe.REVISION,
        schedule_sha256=ctx.PINS[seed]["schedule"],
        evidence_key=name[-1] * 32,
        audit_sha256="b" * 64,
    )
    study.PARENTS.setdefault(seed, split.digest(source))
    plan = dict(
        publications=dict(typed=study.BUNDLE["index"], **remote.typed_schedule.MONITORS),
        training=[{"task": 1}],
    )
    values[policy] = split.digest(plan)
    counts = dict(tables=10000, queries=2560000, context_rows=ctx.labeled_positions(spec))
    audit = dict(
        spec=spec,
        context_parent=source,
        query_sha256=values["queries"],
        support_sha256=values[policy + "_support"],
        distinct_training_tables=10000,
        training_views=counts,
        schedule_sha256=values[policy],
        schedule=plan,
    )
    study.AUDITS[name] = split.digest(audit)
    return audit


def test_every_audit_is_fixed_before_the_first_or_resumed_call(
    fresh: ModuleType, tmp_path: Path
) -> None:
    plans: dict[str, dict[str, Any]] = {}
    for name in fresh.CONDITIONS:
        audit = fixture_audit(fresh, name)
        plan, _ = launch.plan_run(audit, "c" * 40, False)
        assert plan["training_bank"] == fresh.TAG
        assert plan["typed_archive_sha256"] == fresh.BUNDLE["archive"]
        assert plan["modeled_usd"] == "1.98519224"
        assert plan["mode"] == "DRY_RUN"
        assert plan["seconds"] == 1800
        assert (
            launch.context_probe.check(dict(audit, continuation={"step": 250}))
            == audit["context_parent"]
        )
        for field in ("query_sha256", "support_sha256", "schedule_sha256", "context_parent"):
            empty: dict[str, str] = {}
            with pytest.raises(ValueError, match="context pass"):
                launch.context_probe.check(
                    dict(audit, **{field: empty if field == "context_parent" else "0" * 64})
                )
        plans[name] = plan
    selected = plans["v2-new-fixed-a"]
    for name, plan in plans.items():
        with pytest.raises(ValueError, match="missing"):
            launch.context_probe.paired_dry_runs(tmp_path, selected, launch.spec)
        (tmp_path / (name + ".json")).write_text(json.dumps(plan))
    assert launch.context_probe.paired_dry_runs(tmp_path, selected, launch.spec) == fresh.AUDITS
    for name in ("v2-new-fixed-b", "v2-new-varied-b"):
        altered = dict(plans[name]["context_parent"], evidence_key="f" * 32)
        (tmp_path / (name + ".json")).write_text(
            json.dumps(dict(plans[name], context_parent=altered))
        )
    with pytest.raises(ValueError, match="dry run"):
        launch.context_probe.paired_dry_runs(tmp_path, selected, launch.spec)
    for name, plan in plans.items():
        (tmp_path / (name + ".json")).write_text(json.dumps(plan))
    victim = "v2-new-varied-b"
    bad = dict(plans[victim], revision="4" * 40)
    (tmp_path / (victim + ".json")).write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="dry run"):
        launch.context_probe.paired_dry_runs(
            tmp_path, dict(selected, continuation={"step": 250}), launch.spec
        )


def test_command_reproduces_the_new_immutable_settings(
    fresh: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shlex
    from unittest.mock import Mock

    runner = import_module("mixture367.tabicl_train")
    reference = import_module("mixture367.tabicl_reference")
    fake = Mock()
    monkeypatch.setattr(runner, "run", fake)
    for name in fresh.CONDITIONS:
        settings = launch.spec(name)
        command = shlex.split(reference.command(dict(settings, resume=False)))
        monkeypatch.setattr(sys, "argv", command[2:])
        runner.main()
        assert fake.call_args.args[2] == settings
        assert fake.call_args.kwargs["initial"] == Path("$PARENT")


def study_plans(study: ModuleType) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    plans: dict[str, dict[str, Any]] = {}
    parents: list[dict[str, Any]] = []
    for i, name in enumerate(study.CONDITIONS):
        audit = fixture_audit(study, name)
        plan, _ = launch.plan_run(audit, "c" * 40, True)
        plan.update(evidence_key=f"{i + 1:032x}", cumulative_limit_usd=250)
        if audit["spec"]["context_policy"] == "fixed":
            parents.append(
                dict(
                    **audit["context_parent"],
                    spec=ctx.parent_spec(audit["spec"]),
                    app=plan["app"],
                    diagnostic_only=True,
                    probe=True,
                    cumulative_limit_usd=250,
                    context_repeat=True,
                    segment={"end_step": 10000},
                    spent_usd="232",
                    modeled_usd=plan["modeled_usd"],
                )
            )
        plans[name] = plan
    for value in plans.values():
        value["context_checks"] = dict(study.AUDITS)
        value["completed_new"] = {}
    return parents, plans


def bind_ledger(study: ModuleType, path: Path, mock: pytest.MonkeyPatch) -> None:
    raw = path.read_bytes()
    mock.setattr(study, "ledger_paths", lambda: [path], raising=False)
    mock.setattr(study, "LEDGER_PREFIX", (len(raw), hashlib.sha256(raw).hexdigest()), raising=False)


def test_ledger_copy_fork_bad_prefix_and_changed_second_parent_are_refused(
    fresh: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argparse import Namespace

    parents, plans = study_plans(fresh)
    path = tmp_path / "shared"
    copy = tmp_path / "copy"
    path.write_text("".join(json.dumps(r) + "\n" for r in parents))
    before = path.read_bytes()
    copy.write_bytes(before)
    options = Namespace(out=tmp_path / "run", spent_usd="97")
    plan = plans["v2-new-fixed-a"]
    bind_ledger(fresh, path, monkeypatch)
    with pytest.raises(ValueError, match="ledger"):
        launch.modal_probe.reserve(options, plan, ledger=copy)
    assert copy.read_bytes() == before
    with monkeypatch.context() as mixed:
        mixed.setattr(fresh, "ledger_paths", lambda: [path, copy])
        with pytest.raises(ValueError, match="ledger"):
            launch.modal_probe.reserve(options, plan, ledger=path)
    path.write_text("".join(json.dumps(r) + "\n" for r in parents[::-1]))
    with pytest.raises(ValueError, match="ledger"):
        launch.modal_probe.reserve(options, plan, ledger=path)
    parents[1]["audit_sha256"] = "f" * 64
    path.write_text("".join(json.dumps(r) + "\n" for r in parents))
    bind_ledger(fresh, path, monkeypatch)
    with pytest.raises(ValueError, match="parent"):
        launch.modal_probe.reserve(options, plan, ledger=path)
    assert not options.out.exists()


def test_new_study_counts_each_charged_attempt_and_never_relaxes_limits(
    fresh: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argparse import Namespace
    from decimal import Decimal

    guard = launch.modal_probe
    parents, plans = study_plans(fresh)
    first, second = (plans["v2-new-fixed-" + letter] for letter in "ab")
    path = tmp_path / "ledger"
    # Retain earlier reservations, including the old context study.
    prior = dict(parents[0])
    prior.pop("context_repeat")
    prior.update(
        context_parent=first["context_parent"],
        context_checks=ctx.AUDITS,
        evidence_key="f" * 32,
        spec=launch.spec("v2-context-fixed-a"),
        revision="9" * 40,
    )
    prior["spent_usd"] = "232"
    path.write_text("".join(json.dumps(r) + "\n" for r in [*parents, prior]))
    before = path.read_bytes()
    bind_ledger(fresh, path, monkeypatch)
    options = Namespace(out=tmp_path / "first", spent_usd="239")
    with pytest.raises(ValueError, match="room"):
        guard.reserve(options, first, ledger=path)
    options.spent_usd = "97"
    for edits, why in (
        (dict(training_bank="wrong"), "bank"),
        (dict(context_checks=ctx.AUDITS), "dry runs"),
        (dict(context_repeat=True), "parent"),
        (dict(typed_archive_sha256="b" * 64), "archive"),
        (dict(modeled_usd="2"), "cost"),
        (dict(cumulative_limit_usd=65), "65 USD"),
        (dict(schedule_sha256="a" * 64), "schedule"),
    ):
        with pytest.raises(ValueError, match=why):
            guard.reserve(options, dict(first, **edits), ledger=path)
    with pytest.raises(ValueError, match="fixed"):
        guard.reserve(options, plans["v2-new-varied-a"], ledger=path)
    assert path.read_bytes() == before
    assert not options.out.exists()
    guard.reserve(options, first, ledger=path)
    options.out = tmp_path / "second"
    with pytest.raises(ValueError, match="already"):
        guard.reserve(options, dict(first, evidence_key="f" * 32), ledger=path)
    with pytest.raises(ValueError, match="completed"):
        guard.reserve(options, second, ledger=path)
    second["completed_new"] = {"v2-new-fixed-a": first["evidence_key"]}
    with pytest.raises(ValueError, match="revision"):
        guard.reserve(options, dict(second, revision="a" * 40), ledger=path)
    guard.reserve(options, second, ledger=path)
    expected = Decimal("232") + 5 * Decimal("1.98519224")
    assert Decimal(json.loads(path.read_text().splitlines()[-1])["reserved_total_usd"]) == expected
    options.out = tmp_path / "third"
    varied = plans["v2-new-varied-a"]
    with pytest.raises(ValueError, match="completed"):
        guard.reserve(options, varied, ledger=path)
    varied["completed_new"] = {**second["completed_new"], "v2-new-fixed-b": second["evidence_key"]}
    with pytest.raises(ValueError, match="completed"):
        guard.reserve(
            options,
            dict(varied, completed_new={"v2-new-fixed-a": second["evidence_key"]}),
            ledger=path,
        )
    with pytest.raises(ValueError, match="completed|earlier"):
        guard.reserve(
            options, dict(first, continuation={"evidence_key": first["evidence_key"]}), ledger=path
        )
    guard.reserve(options, varied, ledger=path)
    options.out = tmp_path / "continued"
    wrong = dict(varied, continuation={"evidence_key": second["evidence_key"]})
    with pytest.raises(ValueError, match="continuation"):
        guard.reserve(options, wrong, ledger=path)
    more = dict(
        varied, continuation={"evidence_key": varied["evidence_key"]}, evidence_key="7" * 32
    )
    guard.reserve(options, more, ledger=path)
    next_varied = plans["v2-new-varied-b"]
    next_varied["completed_new"] = {
        **varied["completed_new"],
        "v2-new-varied-a": varied["evidence_key"],
    }
    with pytest.raises(ValueError, match="completed"):
        guard.reserve(options, next_varied, ledger=path)
    options.out = tmp_path / "duplicate"
    with pytest.raises(ValueError, match="already"):
        guard.reserve(options, more, ledger=path)
    entries = list(map(json.loads, path.read_text().splitlines()))
    reservations = import_module("mixture367.reference_reservation")
    with pytest.raises(ValueError, match="six"):
        reservations.check(options.out, first, entries + [more, more], Decimal("100"), 250)


def test_archive_and_policy_pins_fail_closed(
    fresh: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = fresh.BUNDLE
    for changes in (
        dict(index=fresh.PARENT_INDEX),
        dict(archive=remote.condition_pins("v2-search-repeat-a")["archive"]),
        dict(index=remote.PINS["index"]),
        dict(size=12 << 30),
        dict(files=10159),
        dict(archive="x" * 64),
    ):
        monkeypatch.setattr(fresh, "BUNDLE", dict(pin, **changes))
        with pytest.raises(ValueError, match="pin|bank"):
            launch.spec("v2-new-fixed-a")
    monkeypatch.setattr(fresh, "BUNDLE", {})
    with pytest.raises(ValueError, match="bank"):
        launch.spec("v2-new-varied-b")
