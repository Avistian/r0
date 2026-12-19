"""All four local input checks must precede the first context reservation."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
launch = import_module("mixture367.modal_reference")
check = import_module("mixture367.context_probe")


def test_context_proof_binds_every_ordered_row_and_label() -> None:
    from types import SimpleNamespace

    view = SimpleNamespace(
        classes=("blue", "red"),
        row_ids=("c", "a", "b", "q1", "q2"),
        context_count=3,
        context_targets=("red", "red", "blue"),
        query_ids=("q1", "q2"),
    )
    queries, support = hashlib.sha256(), hashlib.sha256()
    check.update_hashes(queries, support, "table", view, ("blue", "red"))
    assert (
        queries.digest()
        == hashlib.sha256(b'["table",["blue","red"],["q1","q2"],["blue","red"]]').digest()
    )
    assert (
        support.digest() == hashlib.sha256(b'["table",["c","a","b"],["red","red","blue"]]').digest()
    )


def test_only_current_four_dry_runs_are_sufficient_before_spending(tmp_path: Path) -> None:
    reports: dict[str, dict[str, Any]] = {}
    for name in launch.context_training.CONDITIONS:
        spec = launch.spec(name)
        pin = launch.context_training.PINS[spec["seed"]]
        policy = spec["context_policy"]
        reports[name] = dict(
            mode="DRY_RUN",
            seed=spec["seed"],
            revision="d" * 40,
            spec=spec,
            schedule_sha256=pin[policy],
            query_sha256=pin["queries"],
            support_sha256=pin[policy + "_support"],
            audit_sha256=hashlib.sha256(name.encode()).hexdigest(),
            context_parent=dict(
                evidence_key=("a" if spec["seed"] == 36701 else "b") * 32,
                audit_sha256="e" * 64,
                schedule_sha256=pin["schedule"],
                revision=check.REVISION,
            ),
            typed_archive_sha256="f" * 64,
        )
    selected = "v2-context-fixed-a"
    plan = dict(reports[selected], mode="EXECUTE_REQUESTED")
    for name, row in reports.items():
        with pytest.raises(ValueError, match="missing"):
            check.paired_dry_runs(tmp_path, plan, launch.spec)
        (tmp_path / (name + ".json")).write_text(json.dumps(row))
    expected = {name: row["audit_sha256"] for name, row in reports.items()}
    assert check.paired_dry_runs(tmp_path, plan, launch.spec) == expected
    resume = dict(plan, audit_sha256="8" * 64, continuation={"step": 250})
    assert check.paired_dry_runs(tmp_path, resume, launch.spec) == expected
    with pytest.raises(ValueError, match="dry run"):
        check.paired_dry_runs(tmp_path, dict(plan, audit_sha256="8" * 64), launch.spec)
    last = "v2-context-varied-b"
    repaired = reports[last]
    for wrong in (
        dict(query_sha256="0" * 64),
        dict(support_sha256="0" * 64),
        dict(schedule_sha256="0" * 64),
        dict(mode="EXECUTE_REQUESTED"),
        dict(revision="3" * 40),
        dict(spec=reports[selected]["spec"]),
        dict(typed_archive_sha256="9" * 64),
        dict(continuation={"step": 500}),
        dict(context_parent=dict(repaired["context_parent"], evidence_key="f" * 32)),
    ):
        (tmp_path / (last + ".json")).write_text(json.dumps(dict(repaired, **wrong)))
        with pytest.raises(ValueError, match="dry run"):
            check.paired_dry_runs(tmp_path, plan, launch.spec)


def test_paid_context_run_requires_paired_proof_before_reading_any_archive(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="context-dry-runs"):
        launch.main(
            [
                "--condition",
                "v2-context-fixed-a",
                "--pool",
                str(tmp_path),
                "--ledger",
                str(tmp_path / "ledger"),
                "--start-from",
                str(tmp_path / "previous"),
                "--execute-paid-run",
            ]
        )
