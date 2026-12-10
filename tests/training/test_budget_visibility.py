"""Resume must not recreate a ledger when mounted storage has stale metadata."""

from pathlib import Path

import pytest

from r0.modules.training import Trainer, TrainingConfig


def test_resume_preserves_ledger_when_second_existence_check_is_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    trainer = Trainer(TrainingConfig(max_steps=2, tracking="disabled"), out)
    checkpoint = trainer.checkpoint()
    ledger_path = out / "budget.json"
    before = ledger_path.read_bytes()
    exists = Path.exists
    checks = 0

    def stale_exists(path: Path) -> bool:
        nonlocal checks
        if path == ledger_path:
            checks += 1
            if checks == 2:
                return False
        return exists(path)

    monkeypatch.setattr(Path, "exists", stale_exists)
    resumed = Trainer.resume(checkpoint, out)
    assert resumed.run_id == trainer.run_id
    assert ledger_path.read_bytes() == before
