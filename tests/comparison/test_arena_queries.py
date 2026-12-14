"""Private per-query evidence and independent score replay on authored CPU fixtures."""

import hashlib
import json
import runpy
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import comparison as c
from r0.modules import model


def fixture(tmp_path: Path, classes: int) -> c.ArenaTable:
    n = 150
    target = np.zeros(n)
    indices = np.random.default_rng(367).permutation(n)
    target[indices] = np.arange(n) % (classes or 2)
    if not classes:
        target = 100 + target * 20
        target[indices[90::2]] = 100
        target[indices[91::2]] = 110
    table = import_module("pyarrow").table({"private_name": target, "target": target})
    import_module("pyarrow.parquet").write_table(table, tmp_path / f"{classes}.parquet")
    return c.arena_table(tmp_path, c.ArenaDataset(classes, n, 1, classes))


def learner() -> model.TinyLearner:
    config = model.LearnerConfig(max_context=90, max_queries=60)
    model_ = model.TinyLearner(config, rng=torch.Generator().manual_seed(7)).eval()
    with torch.no_grad():
        for param in model_.parameters():
            param.zero_()
    return model_


def test_companions_are_original_unit_mae_and_equal_mass_top_label_ece(tmp_path: Path) -> None:
    regression = c.evaluate_arena_table(fixture(tmp_path, 0), learner())
    assert regression["r0"] == pytest.approx(50**0.5)
    assert regression["mae"] == pytest.approx(5.0)
    assert regression["ece"] is None
    classification = c.evaluate_arena_table(fixture(tmp_path, 3), learner())
    assert classification["mae"] is None
    # Uniform probabilities. Five 4-row bins have two correct, ten have one correct.
    assert classification["ece"] == pytest.approx((5 / 6 + 10 / 12) / 15)
    assert classification["accuracy"] == pytest.approx(1 / 3)
    binary = c.evaluate_arena_table(fixture(tmp_path, 2), learner())
    assert binary["ece"] == pytest.approx(0.0)
    assert binary["accuracy"] == pytest.approx(0.5)
    metrics = c.arena_summary([classification, binary])["overall"]
    assert metrics["mean_ece"] == pytest.approx(classification["ece"] / 2)


def save(tmp_path: Path, arm: str) -> tuple[Path, str, Path]:
    docs: list[dict[str, Any]] = []
    records = [
        c.evaluate_arena_table(fixture(tmp_path, k), learner(), query_records=docs)
        for k in (0, 2, 3)
    ]
    result = dict(
        **c.arena_summary(records),
        version="tabarena-v0.1-dev-367-v1",
        arm=arm,
        checkpoint_sha256=hashlib.sha256(arm.encode()).hexdigest(),
        weights_sha256=model.weight_fingerprint(learner()),
        status="INCOMPLETE",
        refusals=[],
        seed=367,
        target="target",
        training_seed=36701,
        step=625,
        run_id=arm,
    )
    result["primary"] = None
    queries = tmp_path / f"{arm}.queries.json"
    detail = c.write_arena_queries(queries, result, docs)
    report = tmp_path / f"{arm}.scores.json"
    report.write_text(json.dumps(dict(**result, query_evidence=detail)))
    return report, hashlib.sha256(report.read_bytes()).hexdigest(), queries


def test_private_query_file_and_explicit_result_binding(tmp_path: Path) -> None:
    report, _, path = save(tmp_path, "native")
    assert path.stat().st_mode & 0o077 == 0
    data = json.loads(path.read_bytes())
    summary = json.loads(report.read_bytes())
    assert summary["query_evidence"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert summary["query_evidence"]["queries"] == 180
    assert "private_name" not in path.read_text()
    assert "query_ids" not in report.read_text()
    assert "targets" not in report.read_text()
    assert data["training_seed"] == 36701
    item = data["datasets"][1]
    assert item["did"] == 2
    assert item["split_sha256"] == summary["datasets"][1]["split_sha256"]
    assert item["classes"] == ["0.0", "1.0"]
    assert item["targets"] == ["0.0", "1.0"] * 30
    assert len(set(item["query_ids"])) == 60
    assert item["r0"] == [[0.5, 0.5]] * 60
    assert data["datasets"][0]["r0"] == [110.0] * 60
    assert data["datasets"][0]["targets"] == [100.0, 110.0] * 30
    with pytest.raises(FileExistsError):
        c.write_arena_queries(path, summary, data["datasets"])


def test_local_pair_replays_and_detects_changes(tmp_path: Path) -> None:
    left = save(tmp_path, "native")
    right = save(tmp_path, "history")
    audit = c.audit_arena_pair(left, right)
    assert audit["matched_queries"] == 180
    assert audit["primary_delta"] is None
    assert audit["status"] == "INCOMPLETE"
    assert [row["loss_delta"] for row in audit["datasets"]] == [0.0, 0.0, 0.0]
    assert "targets" not in json.dumps(audit)
    assert "query_ids" not in json.dumps(audit)
    with pytest.raises(ValueError, match="digest"):
        c.audit_arena_pair(left, (right[0], right[1], left[2]))
    summary = json.loads(right[0].read_bytes())
    summary["step"] = 2500
    right[0].write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="digest"):
        c.audit_arena_pair(left, right)
    pin = hashlib.sha256(right[0].read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="identity"):
        c.audit_arena_pair(left, (right[0], pin, right[2]))


@pytest.mark.parametrize("change", ["targets", "query_ids", "r0"])
def test_even_repinned_records_must_match_score_and_split(tmp_path: Path, change: str) -> None:
    left = save(tmp_path, "native")
    score, _, path = save(tmp_path, "history")
    summary = json.loads(score.read_bytes())
    del summary["query_evidence"]
    docs = json.loads(path.read_bytes())["datasets"]
    if change == "targets":
        docs[0][change][0] += 1
    elif change == "r0":
        docs[2][change][0] = [0.0, 1.0, 0.0]
    else:
        docs[1][change].reverse()
    path.unlink()
    summary["query_evidence"] = c.write_arena_queries(path, summary, docs)
    score.write_text(json.dumps(summary))
    pin = hashlib.sha256(score.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="score|split"):
        c.audit_arena_pair(left, (score, pin, path))


def test_cli_opt_in_and_pair_audit_keep_query_values_private(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from r0.modules import training

    checkpoint = training.Trainer(
        training.TrainingConfig(
            tracking="disabled",
            seed=36701,
            model=model.LearnerConfig(max_context=512, max_queries=512),
        ),
        tmp_path / "train",
    ).checkpoint()
    labels = ["secret-negative", "secret-positive"] * 374
    table = import_module("pyarrow").table(
        {"x": labels, "y": labels, "w": labels, "z": labels, "target": labels}
    )
    import_module("pyarrow.parquet").write_table(table, tmp_path / "46913.parquet")
    cli = runpy.run_path("scripts/mixture367/evaluate_arena.py")
    report = tmp_path / "report.json"
    private = tmp_path / "queries.json"
    base = ["--checkpoint", str(checkpoint), "--tables", str(tmp_path), "--arm", "native"]
    assert cli["main"]([*base, "--out", str(report)]) == 1
    assert "query_evidence" not in json.loads(report.read_bytes())
    original = report.read_bytes()
    report.unlink()
    assert cli["main"]([*base, "--out", str(report), "--queries", str(private)]) == 1
    assert "secret-positive" in private.read_text()
    assert "secret-positive" not in report.read_text()
    doc = json.loads(report.read_bytes())
    del doc["query_evidence"]
    assert doc == json.loads(original)
    pin = hashlib.sha256(report.read_bytes()).hexdigest()
    audit = runpy.run_path("scripts/mixture367/audit_queries.py")
    out = tmp_path / "audit.json"
    args = [str(report), pin, str(private)]
    assert audit["main"](["--reference", *args, "--candidate", *args, "--out", str(out)]) == 1
    assert json.loads(out.read_bytes())["matched_queries"] == 300
    logs = capsys.readouterr()
    assert "secret-positive" not in logs.out + logs.err + out.read_text()


def test_sidecar_rejects_unexpected_fields_before_writing(tmp_path: Path) -> None:
    report, _, path = save(tmp_path, "native")
    summary = json.loads(report.read_bytes())
    del summary["query_evidence"]
    docs = json.loads(path.read_bytes())["datasets"]
    docs[0]["features"] = ["private"]
    dest = tmp_path / "unsafe.json"
    with pytest.raises(ValueError, match="fields"):
        c.write_arena_queries(dest, summary, docs)
    assert not dest.exists()
