import json
from pathlib import Path

from r0.modules.delivery import summarize_case


def test_failed_attempt_cost_is_included_in_per_target_accounting(tmp_path: Path) -> None:
    events = [
        {"event": "case_started", "manifest": "fixed"},
        {"event": "rejected", "cpu_seconds": 3, "seconds": 4},
        {"event": "accepted", "cpu_seconds": 2, "seconds": 3},
        {
            "event": "delivered",
            "key": "a",
            "task_id": "a",
            "episode_id": "episode-a",
            "content": "hash",
            "exposure": 0,
            "stratum": "small",
            "rows": 16,
            "features": 2,
            "context": 8,
            "targets": 8,
            "wait_seconds": 7,
        },
        {"event": "consumed", "key": "a", "exposure": 0, "task_id": "a", "targets": 8},
        {
            "event": "update",
            "step": 1,
            "task_ids": ["episode-a"],
            "targets": 8,
            "device_seconds": None,
        },
        {"event": "case_finished", "status": "COMPLETED", "seconds": 10},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    report = summarize_case(tmp_path)
    assert report["generation_cpu_seconds"] == 5
    assert report["generation_wall_work_seconds"] == 7
    assert report["targets_per_allocation_minute"] == 48
    assert report["counts"]["rejected"] == 1
    assert report["accounting_reconciled"]


def test_equal_event_counts_do_not_hide_wrong_consumed_targets(tmp_path: Path) -> None:
    events = [
        {"event": "case_started", "manifest": "fixed"},
        {
            "event": "delivered",
            "key": "a",
            "task_id": "task-a",
            "episode_id": "episode-a",
            "content": "hash",
            "exposure": 0,
            "stratum": "small",
            "rows": 16,
            "features": 2,
            "context": 8,
            "targets": 8,
            "wait_seconds": 1,
        },
        {"event": "consumed", "key": "a", "exposure": 0, "task_id": "task-a", "targets": 9},
        {
            "event": "update",
            "step": 1,
            "task_ids": ["episode-a"],
            "targets": 8,
            "device_seconds": None,
        },
        {"event": "case_finished", "status": "COMPLETED", "seconds": 2},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    assert not summarize_case(tmp_path)["accounting_reconciled"]
