from pathlib import Path

from r0.modules.delivery import run_delivery_experiment


def test_deadline_retains_startup_and_does_not_claim_a_comparison(tmp_path: Path) -> None:
    report = run_delivery_experiment(tmp_path / "run", max_seconds=1, repetitions=1)
    assert report["status"] == "INCOMPLETE"
    assert report["recommendation"] == "INSUFFICIENT_EVIDENCE"
    assert report["seconds"] > 0
    assert report["attempts"]
    assert report["attempts"][0]["seconds"] > 0


def test_host_limit_stops_all_later_attempts(tmp_path: Path) -> None:
    report = run_delivery_experiment(
        tmp_path / "limited", max_seconds=10, repetitions=1, memory_gib=0.001
    )
    assert len(report["attempts"]) == 1
    assert report["attempts"][0]["reason"] == "host-memory limit"
    assert report["status"] == "INCOMPLETE"
    assert any("aggregate" in x["reason"] for x in report["unsupported"])
