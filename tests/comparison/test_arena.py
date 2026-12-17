"""Public CPU checks for the #367 development panel."""

import runpy
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import comparison as c
from r0.modules import delivery, model
from r0.modules.episodes import Episode, Feature, Row

PANEL = Path("docs/verification/issue366/search/robust/tabarena.csv")


def test_pinned_development_panel(tmp_path: Path) -> None:
    specs = c.arena_panel(PANEL)
    assert len(specs) == 48
    assert {s.did for s in specs}.isdisjoint({46912, 46933, 46953})
    assert Counter(s.task for s in specs) == {"binary": 29, "multiclass": 7, "regression": 12}
    changed = tmp_path / "panel.csv"
    changed.write_bytes(PANEL.read_bytes().replace(b"46913", b"46914"))
    with pytest.raises(ValueError, match="descriptor"):
        c.arena_panel(changed)


def _write(path: Path, columns: dict[str, object]) -> None:
    table = import_module("pyarrow").table(columns)
    import_module("pyarrow.parquet").write_table(table, path)


@pytest.mark.parametrize(
    ("n", "context", "queries", "first"),
    [
        (10, 6, 4, "4"),
        (3190, 1536, 1024, "2388"),
        (4096, 3072, 1024, "295"),
        (10_000, 3072, 1024, "784"),
    ],
)
def test_one_fixed_capped_split(
    tmp_path: Path, n: int, context: int, queries: int, first: str
) -> None:
    spec = c.ArenaDataset(1, n, 1, 0)
    _write(tmp_path / "1.parquet", {"x": list(range(n)), "target": list(range(n))})
    episode = c.arena_table(tmp_path, spec).episode
    assert (episode.context_count, len(episode.queries)) == (context, queries)
    assert episode.context[0].id == first
    assert episode.context_targets[0] == float(first)
    assert episode.query_targets == tuple(float(i) for i in episode.query_ids)
    assert episode == c.arena_table(tmp_path, spec).episode


def test_real_packing_matches_compact_synthetic_delivery(tmp_path: Path) -> None:
    _write(
        tmp_path / "2.parquet",
        {
            "constant": [3.0] * 10,
            "outlier": [1.0, 1.0, 1.0, 1e12, 1.0, 1.0, -1e12, 1.0, 1.0, 1.0],
            "gap": [None, 2.0, 2.0, None, 2.0, float("nan"), 2.0, 2.0, 2.0, 2.0],
            "category": ["A", "B", "A", "new", "A", "A", None, "B", "B", "A"],
            "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        },
    )
    local = c.arena_table(tmp_path, c.ArenaDataset(2, 10, 4, 2))
    assert local.missing
    ids = ("4", "5", "8", "2", "1", "0", "3", "9", "6", "7")
    rows = tuple(
        Row(i, (3.0, outlier, gap, category))
        for i, outlier, gap, category in zip(
            ids,
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e12, 1.0, -1e12, 1.0),
            (2.0, None, 2.0, 2.0, 2.0, None, None, 2.0, 2.0, 2.0),
            ("A", "A", "B", "A", "B", "A", "new", "A", None, "B"),
            strict=True,
        )
    )
    synthetic = Episode(
        "fixture",
        "split",
        "binary",
        (
            Feature("constant", "continuous"),
            Feature("outlier", "continuous"),
            Feature("gap", "continuous"),
            Feature("category", "categorical"),
        ),
        rows[:6],
        ("0", "1", "0", "0", "1", "0"),
        rows[6:],
        ("1", "1", "0", "1"),
        ("0", "1"),
        "fixture",
    )
    path = tmp_path / "synthetic"
    delivery.write_episode(path, synthetic, available_bytes=1024**2)
    config, device = model.LearnerConfig(), torch.device("cpu")
    compact = delivery.read_compact_episode(path).predictor_view()
    expected = model.pack_input(compact, config, device)
    actual = model.pack_input(local.episode.predictor_view(), config, device)
    for name in ("numeric", "category", "state", "kinds", "targets"):
        assert torch.equal(getattr(actual, name), getattr(expected, name))
    assert actual.record == expected.record
    assert torch.equal(actual.numeric[:, 0], torch.zeros(10))
    assert torch.equal(actual.numeric[6:, 1], torch.tensor([1e4, 0.0, -1e4, 0.0]))
    assert actual.category[6, 3].item() == 1
    assert actual.state[6, 2].item() == 1


def test_known_skill_task_weighting_and_nonpositive_denominators() -> None:
    result = c.arena_summary(
        [
            dict(
                did=1,
                task="binary",
                rows=10_000,
                predictors=64,
                missing=True,
                simple=0.5,
                boosted_tree=0.25,
                r0=0.0,
            ),
            dict(
                did=2,
                task="binary",
                rows=100,
                predictors=65,
                missing=False,
                simple=0.5,
                boosted_tree=0.25,
                r0=0.25,
            ),
            dict(
                did=3,
                task="multiclass",
                rows=200,
                predictors=65,
                missing=False,
                simple=0.75,
                boosted_tree=0.5,
                r0=0.75,
            ),
            dict(
                did=4,
                task="regression",
                rows=100,
                predictors=64,
                missing=False,
                simple=4.0,
                boosted_tree=2.0,
                r0=6.0,
            ),
            dict(
                did=5,
                task="regression",
                rows=100,
                predictors=64,
                missing=False,
                simple=2.0,
                boosted_tree=2.0,
                r0=1.0,
            ),
            dict(
                did=6,
                task="regression",
                rows=100,
                predictors=64,
                missing=False,
                simple=2.0,
                boosted_tree=3.0,
                r0=1.0,
            ),
        ]
    )
    assert result["primary"] == pytest.approx((1.5 + 0 - 1) / 3)
    assert result["overall"] == pytest.approx(
        dict(
            count=4,
            mean_skill=0.5,
            median_skill=0.5,
            win_rate_vs_simple=0.5,
            min_baseline_gap=0.25,
            mean_brier=1 / 3,
            mean_log_loss=None,
            mean_rmse=6.0,
            win_rate=0.25,
            mean_rank=(1 + 1.5 + 2.5 + 3) / 4,
        )
    )
    slices = result["slices"]
    assert slices["rows_ge_10000"]["mean_skill"] == 2.0
    assert slices["width_le_64"]["count"] == 2
    assert slices["width_gt_64"]["count"] == 2
    assert slices["missing"]["count"] == 1
    assert slices["complete"]["count"] == 3
    assert slices["binary"]["count"] == 2
    assert result["datasets"][4]["skill"] is None
    assert result["datasets"][5]["status"] == "NONPOSITIVE_DENOMINATOR"
    assert c.arena_summary(result["datasets"][:3])["primary"] is None


@pytest.mark.parametrize("classes", [0, 2, 3])
def test_local_evaluation_on_balanced_perfectly_separable_fixture(
    tmp_path: Path, classes: int
) -> None:
    labels = np.zeros(150, dtype=int)
    indices = np.random.default_rng(367).permutation(150)
    labels[indices] = np.arange(150) % (classes or 2)
    _write(tmp_path / "7.parquet", {"x": labels, "target": labels})
    table = c.arena_table(tmp_path, c.ArenaDataset(7, 150, 1, classes))
    config = model.LearnerConfig(max_context=90, max_queries=60)
    learner = model.TinyLearner(config, rng=torch.Generator().manual_seed(7)).eval()
    with torch.no_grad():
        for param in learner.parameters():
            param.zero_()
    record = c.evaluate_arena_table(table, learner)
    expected = 1 - 1 / classes if classes else 0.5
    assert record["r0"] == pytest.approx(expected)
    assert record["simple"] == pytest.approx(expected)
    assert record["boosted_tree"] < 0.05
    assert record["split_sha256"] == table.episode.episode_id
    assert record["metric"] == ("brier" if classes else "rmse")
    if classes:
        assert record["log_loss"] == pytest.approx(np.log(classes))
        assert c.arena_summary([record])["overall"]["mean_log_loss"] == pytest.approx(
            np.log(classes)
        )
    assert c.arena_summary([record])["datasets"][0]["skill"] == pytest.approx(0, abs=1e-6)


def test_incomplete_panel_cannot_produce_selection_score(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = model.LearnerConfig(max_context=512, max_queries=512)
    learner = model.TinyLearner(config, rng=torch.Generator().manual_seed(7)).eval()
    labels = [i % 2 for i in range(748)]
    _write(
        tmp_path / "46913.parquet",
        {
            "x": labels,
            "y": labels,
            "z": labels,
            "w": labels,
            "label": labels,
        },
    )
    _write(tmp_path / "46921.parquet", {"x": labels, "label": labels})
    cli = runpy.run_path("scripts/mixture367/evaluate_arena.py")
    report = cli["score_panel"](tmp_path, learner, "label", "history", 36701, 625)
    lines = capsys.readouterr().err.splitlines()
    assert len([line for line in lines if line.startswith("eval_dataset ")]) == 48
    assert all("arm=history seed=36701 step=625" in line for line in lines)
    assert "did=46913" in lines[0]
    assert "metric=brier" in lines[0]
    assert "status=REFUSED" in lines[1]
    assert "primary=NA" in lines[-1]
    assert "refused=47" in lines[-1]
    assert "mean_rank=" in lines[-1]
    assert "descriptor" not in "".join(lines)
    assert any("slice=binary" in line for line in lines)
    assert report["status"] == "INCOMPLETE"
    assert report["primary"] is None
    assert len(report["refusals"]) == 47
    assert report["refusals"][0]["did"] == 46921
    assert "descriptor" in report["refusals"][0]["reason"]
    assert report["datasets"][0]["did"] == 46913


def test_query_only_class_does_not_change_the_fitted_vocabulary(tmp_path: Path) -> None:
    labels = [0] * 10
    labels[3] = 1  # seed 367 places this row in the query split
    _write(tmp_path / "1.parquet", {"x": labels, "target": labels})
    with pytest.raises(ValueError, match="context does not cover"):
        c.arena_table(tmp_path, c.ArenaDataset(1, 10, 1, 2))


def test_missingness_slice_uses_even_unselected_rows(tmp_path: Path) -> None:
    n = 10_000
    unused = int(np.random.default_rng(367).permutation(n)[-1])
    values: list[int | None] = list(range(n))
    values[unused] = None
    _write(tmp_path / "1.parquet", {"x": values, "target": list(range(n))})
    table = c.arena_table(tmp_path, c.ArenaDataset(1, n, 1, 0))
    assert table.missing
    assert all(r.values[0] is not None for r in table.episode.context + table.episode.queries)


def test_robust_companion_for_nearly_tied_baselines() -> None:
    result = c.arena_summary(
        [
            dict(
                did=i,
                task="binary",
                rows=100,
                predictors=2,
                missing=False,
                simple=0.5,
                boosted_tree=tree,
                r0=loss,
            )
            for i, (tree, loss) in enumerate([(0.25, 0.25), (0.25, 0.375), (0.499999, 1.0)])
        ]
    )
    summary = result["overall"]
    assert summary["mean_skill"] < -10000
    assert summary["median_skill"] == 0.5
    assert summary["win_rate_vs_simple"] == pytest.approx(2 / 3)
    assert summary["min_baseline_gap"] == pytest.approx(1e-6)


def test_full_run_scores_initial_weights_and_keeps_incomplete_series(tmp_path: Path) -> None:
    import hashlib
    import json
    from dataclasses import asdict
    from typing import Any

    from r0.modules import training
    from r0.modules.training.lib.checkpoints import save_checkpoint

    config = model.LearnerConfig(
        max_context=512, max_queries=512, execution_profile="a100-context-v2"
    )
    learner = model.TinyLearner(config, rng=torch.Generator().manual_seed(36701))
    initial = model.weight_fingerprint(learner)
    labels = [i % 2 for i in range(748)]
    _write(tmp_path / "46913.parquet", dict(x=labels, y=labels, z=labels, w=labels, target=labels))
    cli = runpy.run_path("scripts/mixture367/evaluate_arena.py")
    args = ["--tables", str(tmp_path), "--run", str(tmp_path), "--arm", "native"]
    records: list[dict[str, Any]] = []
    steps = [0, 625, 1250, 1875, 2500]
    for step in steps:
        path = save_checkpoint(
            tmp_path / "training/checkpoints",
            dict(
                steps=step,
                tasks=4 * step,
                examples=4096 * step,
                run_id="fixture",
                model=learner.state_dict(),
                config=asdict(training.TrainingConfig(model=config, seed=36701, max_steps=2500)),
            ),
        )
        digest = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
        (path / "published.json").write_text(json.dumps(dict(step=step, manifest=digest)))
        records.append(
            dict(step=step, path="run/training/checkpoints/" + path.name, manifest_sha256=digest)
        )
        with torch.no_grad():
            learner.class_output.bias[0].add_(1)
    measurement = tmp_path / "measurement.json"
    run = dict(
        status="COMPLETED",
        probe=False,
        steps=2500,
        arm="native",
        run_id="fixture",
        execution_profile=config.execution_profile,
        checkpoints=records,
    )
    measurement.write_text(json.dumps(dict(run, checkpoints=records[1:])))
    with pytest.raises(ValueError, match="checkpoint series"):
        cli["main"](args)
    measurement.write_text(json.dumps(dict(run, run_id="different")))
    with pytest.raises(ValueError, match="measured run"):
        cli["main"](args)
    measurement.write_text(json.dumps(run))
    assert cli["main"](args) == 1
    reports = [json.loads((tmp_path / f"score-{step}.json").read_bytes()) for step in steps]
    assert [r["step"] for r in reports] == steps
    assert all(r["status"] == "INCOMPLETE" and r["overall"]["count"] == 1 for r in reports)
    assert reports[0]["weights_sha256"] == initial
    assert reports[0]["tasks"] == reports[0]["examples"] == 0
    assert reports[0]["weights_sha256"] != reports[-1]["weights_sha256"]
    with pytest.raises(FileExistsError):
        cli["main"](args)
