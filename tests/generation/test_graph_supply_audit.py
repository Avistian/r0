"""An apparently passing summary cannot conceal a missing, repeated or late table."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("graph_supply_audit.delivery")


@pytest.fixture
def tiny(audit: Any) -> list[dict[str, Any]]:
    case = import_module("graph_supply.delivery").Case(60000, 2, 1, 0.5, 25, 12, 3)
    plan = import_module("graph_supply.plan").Plan(case.rows, offset=case.offset)
    jobs = [plan.issue(i) for i in range(case.count)]
    rate = import_module("graph_supply.demand").tables_per_second(case.rows, 512, case.mfu)
    accepted = {"accepted": case.count}
    rows: list[dict[str, Any]] = [
        dict(section="case", **vars(case), prime_batches=2, memory=case.memory),
        *(
            dict(
                section="attempt",
                **vars(j),
                worker=i,
                spare=False,
                status="accepted",
                active=512,
                fit_rows=4096,
                oob="accepted",
                family="graph_scm",
                worker_wall=1.0,
                cpu=1.0,
                peak_kib=1234,
            )
            for i, j in enumerate(jobs)
        ),
        dict(section="cold", ready=2, cold_s=3.0, outcomes=accepted),
        *(
            dict(
                section="batch",
                number=i + 1,
                slots=[i],
                totals=[1, 2, 3],
                time=0.01 + i / rate,
                wait=0.0 if i else 0.01,
                input_wait=0.0 if i else 0.01,
            )
            for i in range(case.count)
        ),
    ]
    elapsed = case.count / rate + 0.01
    rows.extend(
        (
            dict(
                section="delivery",
                status="complete",
                elapsed=elapsed,
                rate=rate,
                received_tables=case.count,
                count=case.count,
                requested=case.count,
                wait_fraction=0.01 / elapsed,
                input_wait_fraction=0.01 / elapsed,
                nominal_s=case.count / rate,
                passed=True,
                max_prefetch_batches=1,
                groups={j.group: sum(x.group == j.group for x in jobs) for j in jobs},
                tasks={
                    k: n
                    for k, n in [
                        ("classification", sum(bool(j.classes) for j in jobs)),
                        ("regression", sum(not j.classes for j in jobs)),
                    ]
                    if n
                },
                outcomes={},
            ),
            dict(section="drain", outcomes=accepted, wall=elapsed + 3.1),
        )
    )
    return [dict(rows=case.rows, trial=case.name) | item for item in rows]


def test_measured_wait_and_roles_are_reconstructed(audit: Any, tiny: list[dict[str, Any]]) -> None:
    report = audit.verify_trial(tiny)
    assert report["passed"]
    assert report["delivered"] == 2
    tiny[-2]["elapsed"] += 1.0
    with pytest.raises(ValueError, match="wait"):
        audit.verify_trial(tiny)


def test_duplicate_read_or_lost_refusal_rejected(audit: Any, tiny: list[dict[str, Any]]) -> None:
    tiny[5]["slots"] = [0]
    with pytest.raises(ValueError, match="slot"):
        audit.verify_trial(tiny)
    tiny[5]["slots"] = [1]
    tiny[-1]["outcomes"] = dict(accepted=2, refused=1)
    with pytest.raises(ValueError, match="outcomes"):
        audit.verify_trial(tiny)


def test_unbounded_fit_invalidates_the_receipt(audit: Any, tiny: list[dict[str, Any]]) -> None:
    tiny[2]["fit_rows"] = 60000
    with pytest.raises(ValueError, match="fit"):
        audit.verify_trial(tiny)


def test_refusal_gets_a_new_address_and_keeps_its_slot(
    audit: Any, tiny: list[dict[str, Any]]
) -> None:
    rejected = tiny[1].copy()
    rejected.update(status="refused", reason="unpredictable")
    tiny[1]["address"] += 2
    tiny.insert(1, rejected)
    for r in tiny:
        if r["section"] in ("cold", "drain"):
            r["outcomes"] = dict(refused=1, accepted=2)
    assert audit.verify_trial(tiny)["refused"] == 1
    tiny[2]["address"] = rejected["address"]
    with pytest.raises(ValueError, match="address"):
        audit.verify_trial(tiny)


@pytest.fixture
def profile(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.profile")


def test_parity_recomputes_cutoffs_and_keeps_nonfinite_separate(profile: Any) -> None:
    pair = dict(
        status="ok",
        columns=512,
        max_ks=0.01,
        class_gap=0.01,
        target_ks=0,
        failed_columns=0,
        original=True,
        optimized=True,
        passed=True,
        identical=False,
        fit_rows=4096,
        pvalue=0.0,
        new_pvalue=0.0001,
    )
    failure = dict(
        status="ok",
        passed=False,
        before_refused="nonfinite graph",
        after_refused="nonfinite graph rows 0..4095",
    )
    report = profile.parity([pair, failure, dict(status="timeout")])
    assert (report["comparable"], report["both_refused"], report["incomplete"]) == (1, 1, 1)
    assert report["failed"] == 0
    assert report["baseline_pass"] == report["candidate_pass"] == 1
    for changes in (
        dict(max_ks=0.02),
        dict(class_gap=0.0101),
        dict(optimized=False),
        dict(raw_ks=0.03),
        dict(route_ok=False),
        dict(columns=511),
        dict(fit_rows=4097),
    ):
        assert profile.parity([pair | changes])["failed"] == 1
    assert profile.parity([failure | dict(after_refused=None)])["failed"] == 1


def test_equal_reports_raw_generation_separately_from_admission(profile: Any) -> None:
    case = dict(family="graph/gp", classes=2, rows=4096, width=512, peak_kib=512000, wall=7.0)
    rows: list[dict[str, Any]] = [
        case | dict(status="refused", reason="unsupported", wall=0.5),
        case | dict(status="ok", raw_s=1.0, shape=[4096, 512], outcome="unpredictable", wall=3.0),
        case
        | dict(status="ok", raw_s=2.0, shape=[4096, 512], packed=[4096, 512], outcome="accepted"),
    ]
    [summary] = profile.equal_weight(rows)
    assert (summary["attempts"], summary["generated"], summary["admitted"]) == (3, 2, 1)
    assert summary["admitted_s"] == 7
    assert summary["median_raw_s"] == 1.5
    rows[2]["packed"] = [4096, 64]
    with pytest.raises(ValueError, match="width"):
        profile.equal_weight(rows)


@pytest.fixture
def receipt(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.receipt")


def test_halved_cpu_limit_or_gpu_build_is_not_production(receipt: Any) -> None:
    limits = import_module("graph_supply.budget").resources("soak")
    host = dict(affinity=64, threads=1, pools=[["libgomp", 1]], cuda=None, torch="2.15.0+cpu")
    receipt.environment("soak", limits, host)
    for problem in (
        dict(cuda="13.2"),
        dict(threads=3),
        dict(affinity=32),
        dict(pools=[["libgomp", 10]]),
    ):
        with pytest.raises(ValueError, match="CPU"):
            receipt.environment("soak", limits, host | problem)
    for changes in (dict(gpu="A100"), dict(cpu=(64, 72)), dict(max_containers=2)):
        with pytest.raises(ValueError, match="resources"):
            receipt.environment("soak", limits | changes, host)


def test_failed_proposals_and_filter_rejections_stay_in_the_report(profile: Any) -> None:
    report = import_module("graph_supply_audit.report")
    rows = [
        dict(section="proposal", rows=60000, proposal=dict(status="refused", reason="target_copy")),
        dict(section="equal", rows=4096, status="ok", outcome="unpredictable"),
        dict(section="equal", rows=4096, status="ok", outcome="accepted"),
        dict(section="scheduled", rows=60000, status="timeout"),
        dict(section="attempt", trial="4096-mfu50", rows=4096, status="memory", reason="limit"),
    ]
    table = report.refusals(rows)
    assert sum(r["count"] for r in table) == 4
    assert {r["reason"] for r in table} == {"target_copy", "unpredictable", "timeout", "limit"}


def test_one_missing_case_invalidates_a_profile(profile: Any) -> None:
    with pytest.raises(ValueError, match="incomplete"):
        profile.verify_all([])


def test_replay_must_explain_the_same_timed_out_slot(profile: Any) -> None:
    report = import_module("graph_supply_audit.report")
    case = dict(
        section="scheduled",
        version="new",
        rows=60000,
        slot=2,
        address=10003,
        group="native",
        classes=0,
    )
    timed = case | dict(status="timeout")
    refusal = case | dict(
        status="ok",
        passed=False,
        before_refused="nonfinite graph",
        after_refused="nonfinite graph rows 0..4095",
        wall=31.0,
        peak_kib=21,
    )
    checked = report.recheck([timed], [refusal])
    assert checked[0]["outcome"] == "both_refused"
    for other in (
        [],
        [refusal, refusal],
        [refusal | dict(classes=2)],
        [refusal | dict(address=10004)],
    ):
        with pytest.raises(ValueError, match="address"):
            report.recheck([timed], other)
    with pytest.raises(ValueError, match="disagrees"):
        report.recheck([timed], [refusal | dict(after_refused=None)])


def test_repeated_addresses_do_not_erase_a_comparison(profile: Any) -> None:
    local = import_module("graph_supply_audit.local")
    case = dict(version="latest", mechanism="tree", rows=4096, seed=71000000, index=0, width=512)
    timed = case | dict(status="timeout")
    refused = case | dict(
        status="ok",
        passed=False,
        before_refused="nonfinite graph",
        after_refused="nonfinite graph rows 0..4095",
    )
    assert local.resolve([case], [timed], [refused]) == [refused]
    with pytest.raises(ValueError, match="repeat"):
        local.resolve([case], [refused], [refused])
    with pytest.raises(ValueError, match="missing"):
        local.resolve([case], [], [])
    with pytest.raises(ValueError, match="unexpected"):
        local.resolve([case], [timed], [refused | dict(version="other")])


def test_replay_preserves_seed_shape_and_prior_version(profile: Any) -> None:
    replay = import_module("graph_supply_audit.replay")
    graph = import_module("graph_supply.graph")
    job = dict(
        version=graph.VERSION,
        mechanism="prod",
        index=26,
        seed=71000026,
        rows=4096,
        width=512,
        status="error",
    )
    done = job | dict(status="ok")
    assert list(replay.cases([job, done])) == [("parity", ("prod", 4096, 71000026, 26))]
    for bad in (dict(version="other"), dict(rows=100), dict(width=128), dict(seed=7)):
        with pytest.raises(ValueError, match="address"):
            list(replay.cases([job | bad]))


def test_scheduled_parity_requires_raw_and_routing_evidence(profile: Any) -> None:
    raw: dict[str, Any] = dict(raw_pass=True, raw_ks=0.01, raw_class_gap=0, route_ok=True)
    job = dict(status="ok", slot=0, group="native")
    comparable = dict(
        **job,
        fit_rows=3072,
        columns=512,
        max_ks=0,
        target_ks=0,
        class_gap=0,
        failed_columns=0,
        original=True,
        optimized=True,
        passed=True,
        identical=True,
        pvalue=0,
        new_pvalue=0,
    )
    refused = dict(**job, passed=False, before_refused="empty", after_refused="empty")
    assert profile.parity([comparable | raw, refused, refused | raw])["both_refused"] == 2
    assert profile.parity([comparable])["failed"] == 1
    for case in (comparable, refused | dict(fit_rows=3072)):
        assert profile.parity([case | raw])["failed"] == 0
        for key in raw:
            partial = raw.copy()
            del partial[key]
            assert profile.parity([case | partial])["failed"] == 1
        for bad in (
            dict(raw_ks=0.02),
            dict(raw_class_gap=0.011),
            dict(route_ok=False),
            dict(raw_pass=False),
        ):
            assert profile.parity([case | raw | bad])["failed"] == 1
