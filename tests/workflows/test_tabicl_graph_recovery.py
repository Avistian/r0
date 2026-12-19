"""An overflowing numeric filter must consume one proposal and stay out of training."""

import hashlib
import json
import sys
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def recover(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("recover_graph")


def test_overflowing_regression_draw_gets_its_own_rejection(
    recover: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = import_module("typed_graph")
    req = trial.proposal(1361, 1)
    rng = np.random.default_rng(req.seed)
    x = np.stack(
        [rng.integers(k, size=4096) if k else rng.normal(size=4096) for k in req.levels],
        axis=1,
    ).astype(np.float32)
    y = (x[:, 0] + rng.normal(size=4096) * 0.2).astype(np.float32)
    values = y * np.float32(1e19)
    expected = hashlib.sha256(x.tobytes() + values.tobytes()).hexdigest()

    def generate(_: object):
        return x, values

    monkeypatch.setattr(trial, "generate", generate)
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="filter error arithmetic overflow"):
            trial.sample(req)
        record, episode = recover.guarded_sample(req)
    assert record["reason"] == "filter_overflow"
    assert record["source_sha256"] == expected
    assert record["request"]["seed"] == 604348417
    assert "sha256" not in record
    assert episode is None
    values = y
    same, admitted = recover.guarded_sample(req)
    assert admitted is not None
    assert same["reason"] == "accepted"
    assert same == trial.sample(req)[0]


def test_recovery_propagates_unrelated_failures(
    recover: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = import_module("typed_graph")

    def unexpected(_: object):
        raise ValueError("unexpected filter configuration")

    monkeypatch.setattr(trial, "sample", unexpected)
    with pytest.raises(ValueError, match="unexpected filter configuration"):
        recover.guarded_sample(trial.proposal(1361, 1))


def test_overflow_event_requires_the_exact_recovery_driver_and_no_payload(
    recover: ModuleType, tmp_path: Path
) -> None:
    audit = import_module("audit_typed_graph")
    trial = import_module("typed_graph")
    req = trial.proposal(1361, 0)
    header = dict(
        version=trial.VERSION,
        archive=audit.read(audit.DOC / "category-origins.json")["evidence"]["header"]["archive"],
        program=audit.sha(Path(str(trial.__file__)).read_bytes()),
        hash_seed=0,
        start=1361,
        stop=1362,
        attempts=1,
    )
    row = dict(
        request=asdict(req),
        source_sha256="b" * 64,
        max_context_abs=2.7e19,
        nonfinite_baseline_squares=12,
        reason="filter_overflow",
    )
    (tmp_path / "ready").mkdir()

    def replay() -> None:
        (tmp_path / "selection.jsonl").write_text(json.dumps(header) + "\n" + json.dumps(row))
        audit.stream(tmp_path)

    with pytest.raises(ValueError, match="recovery"):
        replay()
    header["overflow_driver"] = "0" * 64
    with pytest.raises(ValueError, match="recovery"):
        replay()
    header["overflow_driver"] = audit.sha(Path(str(recover.__file__)).read_bytes())
    replay()
    row["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="payload"):
        replay()
