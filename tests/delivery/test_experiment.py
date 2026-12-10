from pathlib import Path

from r0.modules.delivery import run_delivery_experiment


def test_deadline_retains_startup_and_does_not_claim_a_comparison(tmp_path: Path) -> None:
    report = run_delivery_experiment(tmp_path / "run", max_seconds=1, repetitions=1)
    assert report["status"] == "INCOMPLETE"
    assert report["recommendation"] == "INSUFFICIENT_EVIDENCE"
    assert report["seconds"] > 0
    assert report["attempts"]
    assert report["attempts"][0]["seconds"] > 0
