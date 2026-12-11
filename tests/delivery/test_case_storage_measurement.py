from pathlib import Path

from r0.modules.delivery import run_delivery_experiment


def test_supervision_measures_case_files_separately_from_task_store(tmp_path: Path) -> None:
    report = run_delivery_experiment(tmp_path / "packet", max_seconds=1, repetitions=1)
    attempts = report["attempts"]
    assert attempts
    first = attempts[0]
    # Even an import-time timeout retains its input and log outside TaskStore.
    assert first["peak_case_storage_bytes"] > 0
    assert first["peak_storage_bytes"] >= first["peak_case_storage_bytes"]
    assert first["report"]["peak_case_storage_bytes"] == first["peak_case_storage_bytes"]
