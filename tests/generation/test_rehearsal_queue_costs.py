"""Count rejected proposals once and join only the accepted slots to the learner."""

import gzip
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def costs(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal/rising", *sys.path])
    return import_module("queue_costs")


def attempts() -> list[dict[str, Any]]:
    base = dict(
        section="attempt",
        slot=91,
        gid=0,
        attempt=0,
        classes=2,
        balance="rare",
        group="typed",
        rows=400,
        width=20,
        cpu=2.0,
        status="refused",
    )
    return [
        dict(section="host", instruction_set="AVX2", affinity=64),
        base,
        dict(base, gid=1, group="equal", classes=0, balance=None, cpu=1.5, status="accepted"),
        dict(base, section="extra-attempt", cpu=999),
        dict(base, attempt=1, cpu=1.0, status="accepted"),
        dict(section="update", gid=1, input_s=0.07, slots=[91], count=1, rows=400, width=20),
        dict(section="update", gid=0, input_s=0.08, slots=[91], count=1, rows=400, width=20),
    ]


def packet() -> dict[str, Any]:
    return dict(
        job="a-01",
        stage="A",
        start=0,
        end=2,
        tables=2,
        refused=1,
        tps=100,
        wait_fraction=0.25,
        active_mfu=0.10,
    )


def test_refusals_cost_the_slot_that_required_them(costs: Any) -> None:
    data = costs.Census()
    data.segment(iter(attempts()), packet())
    rows, jobs = data.report(
        [
            dict(stage="A", group=k, accepted=1, refused=r, cpu_s=c, refused_cpu_s=2 * r)
            for k, r, c in [("typed", 1, 3), ("equal", 0, 1.5)]
        ]
    )
    assert len(rows) == 2
    rare = next(q for q in rows if q["role"] == "typed-rare")
    assert rare["accepted"] == rare["refused"] == 1
    assert rare["cpu_s"] == rare["p99_s"] == rare["median_s"] == 3
    assert rare["refused_cpu_s"] == 2
    assert rare["cpu_fraction"] == pytest.approx(2 / 3)
    assert rare["share"] == 0.5
    assert jobs[0]["isa"] == "AVX2"
    assert jobs[0]["mean_cells"] == 8000
    assert jobs[0]["cpu_s"] == 4.5
    with pytest.raises(ValueError, match="producer"):
        data.report(
            [dict(stage="A", group="typed", accepted=1, refused=1, cpu_s=3, refused_cpu_s=2)]
        )


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (1, dict(cpu=-1)),
        (2, dict(gid=0)),
        (4, dict(attempt=2)),
        (4, dict(status="refused")),
        (4, dict(balance="other")),
        (4, dict(cpu=float("nan"))),
        (4, dict(width=21)),
        (5, dict(gid=0)),
        (6, dict(slots=[92])),
        (6, dict(rows=401)),
    ],
)
def test_incomplete_or_changed_slot_receipts(
    costs: Any, index: int, change: dict[str, Any]
) -> None:
    records = attempts()
    records[index].update(change)
    with pytest.raises(
        ValueError, match="invalid proposal sequence|slot histories differ|repeated training input"
    ):
        costs.Census().segment(iter(records), packet())


def test_trace_must_belong_to_the_successful_job(costs: Any, tmp_path: Path) -> None:
    job = tmp_path / "a-01"
    job.mkdir()
    raw = gzip.compress(b"".join(json.dumps(r).encode() + b"\n" for r in attempts()))
    path = job / "trace.jsonl.gz"
    path.write_bytes(raw)
    receipt = dict(
        app="app-1", exit_code=0, files={"a-01/trace.jsonl.gz": hashlib.sha256(raw).hexdigest()}
    )
    (job / "result.json").write_text(json.dumps(receipt))
    attempt = dict(job="a-01", stage="A", app="app-1", exit_code=0, delivered=2)
    assert list(costs.source(tmp_path, attempt, packet())) == attempts()
    for change in (
        dict(app="app-2"),
        dict(delivered=1),
        dict(stage="B"),
        dict(exit_code=1),
        dict(job="../escape"),
    ):
        with pytest.raises(ValueError, match="unmatched producer job|unverified producer journal"):
            list(costs.source(tmp_path, dict(attempt, **change), packet()))
    path.write_bytes(raw + b"x")
    with pytest.raises(ValueError, match="unverified producer journal"):
        list(costs.source(tmp_path, attempt, packet()))


def test_queue_wait_reduction_changes_both_denominators(costs: Any) -> None:
    data = costs.Census()
    data.segment(iter(attempts()), packet())
    windows = [dict(stage="A", tables=2, batches=2)]
    stage = dict(stage="A", tables=2, microbatches=2, active_s=1, wait_s=0.17, queue_s=0.15)
    (row,) = data.exposure(windows, [stage])
    assert row["last_s"] == pytest.approx(0.08)
    assert row["no_final_wait"] == pytest.approx(0.09 / 0.92)
    assert row["to_limit_s"] == pytest.approx(0.12 / 0.95)
    assert row["windows"] == 1
    # The last group in every window, even if a single job contains both.
    both = [dict(stage="A", tables=1, batches=1) for _ in range(2)]
    (row,) = data.exposure(both, [stage])
    assert row["last_s"] == pytest.approx(0.15)
    assert row["no_final_wait"] == pytest.approx(0.02 / 0.85)
    (row,) = data.exposure(both, [dict(stage, active_s=4)])
    assert row["to_limit_s"] == 0
    for bad in [
        dict(stage, tables=3),
        dict(stage, queue_s=0.1),
        dict(stage, microbatches=1),
        dict(stage, wait_s=0.01),
    ]:
        with pytest.raises(ValueError, match="changed learner wait measurements"):
            data.exposure(windows, [bad])
    with pytest.raises(ValueError, match="changed learner wait measurements"):
        data.exposure(both[1:], [stage])


def test_ramp_phase_totals_use_real_durations_and_per_worker_service(costs: Any) -> None:
    hosts: list[dict[str, int | str | float]] = []
    windows: list[dict[str, int | str | float]] = []
    for start, end in (
        (0, 10000),
        (10000, 250000),
        (250000, 490000),
        (490000, 730000),
        (730000, 900000),
    ):
        n = end - start
        wait = 0.25 if start == 0 else 0.1
        sec = n / 100 if start == 0 else n / 200
        hosts.append(dict(stage="A", start=start, end=end, tables=n, cpu_s=n / 2))
        windows.append(
            dict(
                stage="A",
                start=start,
                end=end,
                tables=n,
                active_s=sec,
                wait_fraction=wait,
                batches=10,
                fill_fraction=0.4 if start == 0 else 0.8,
                mean_rows=400,
                mean_width=25,
            )
        )
    result = costs.ramp_phases(hosts, windows, 61)
    assert [r["cap"] for r in result] == [160, 256, 512, None]
    first = result[0]
    assert first["wait_s"] == pytest.approx(145)
    assert first["wait_fraction"] == pytest.approx(145 / 1300)
    assert first["fill"] == pytest.approx(0.6)
    assert first["capacity"] == pytest.approx(122)
    assert first["learner"] == pytest.approx(250000 / (1300 - 145))
    assert first["share_of_wait"] == pytest.approx(145 / (145 + 120 + 120 + 85))
    for bad in ([hosts[0], *hosts], hosts[:-1], [dict(hosts[0], end=20000), *hosts[1:]]):
        with pytest.raises(ValueError, match="broken phase order|incomplete rising stage"):
            costs.ramp_phases(bad, windows, 61)
    with pytest.raises(ValueError, match="invalid learner window"):
        costs.ramp_phases(hosts, [dict(windows[0], wait_fraction=1), *windows[1:]], 61)
    with pytest.raises(ValueError, match="invalid number of producers"):
        costs.ramp_phases(hosts, windows, 0)
