"""Public CPU fixtures for the experimental feature metric and its promotion rule."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
study = import_module("mixture367.similarity_screen")


def example(regression: bool) -> PredictorView:
    return PredictorView(
        "regression" if regression else "binary",
        (Feature("x", "continuous"), Feature("color", "categorical")),
        tuple(
            Row(str(i), x) for i, x in enumerate(((-1.0, "r"), (-0.9, "b"), (1.0, "r"), (1.1, "b")))
        ),
        (-4.0, -4.0, 2.0, 2.0) if regression else ("left", "left", "right", "right"),
        (Row("a", (-0.8, "b")), Row("b", (0.9, "r")), Row("c", (None, "unknown"))),
        () if regression else ("left", "right"),
        None if regression else "declared",
    )


@pytest.mark.parametrize("regression", [False, True])
def test_all_metrics_start_at_v2_without_residual(regression: bool) -> None:
    view = example(regression)
    config = replace(
        model.LearnerConfig.a100(scale="small", max_features=512),
        execution_profile="a100-context-v2",
    )
    old = model.TinyLearner(config, rng=torch.Generator().manual_seed(7)).eval()
    with torch.inference_mode():
        for layer in (old.class_output, old.regression_output):
            layer.weight.zero_()
            layer.bias.zero_()
        expected = old.forward(view).values
        for variant in study.VARIANTS:
            new = study.SimilarityLearner(variant, 36701)
            torch.testing.assert_close(new(view).values, expected)


@pytest.mark.parametrize("variant", ["feature", "transformer"])
def test_metric_learns_and_preserves_query_isolation_and_label_symmetry(variant: str) -> None:
    view = example(False)
    learner = study.SimilarityLearner(variant, 36701)
    opt = torch.optim.AdamW(learner.parameters(), lr=0.003)
    targets = ("left", "right", "left")
    start = float(study.error(learner(view), targets).detach())
    for _ in range(10):
        opt.zero_grad()
        loss = study.error(learner(view), targets)
        loss.backward()
        opt.step()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    assert float(study.error(learner(view), targets).detach()) < start
    if variant == "transformer":
        assert learner.blocks[0].v.weight.grad.abs().sum() > 0
    values = learner(view).values
    alone = replace(view, queries=view.queries[:1])
    torch.testing.assert_close(learner(alone).values, values[:1])
    flipped = replace(view, context_targets=view.context_targets[::-1])
    torch.testing.assert_close(learner(flipped).values, values.flip(-1))
    reordered = replace(
        view, context=view.context[::-1], context_targets=view.context_targets[::-1]
    )
    torch.testing.assert_close(learner(reordered).values, values)
    with pytest.raises(TypeError, match="predictor view"):
        learner(object())


def test_each_task_must_improve_even_when_average_is_good() -> None:
    rows: list[dict[str, Any]] = [
        dict(task=t, kernel=1.0, feature=0.8) for t in study.TASKS for _ in range(24)
    ]
    assert study.summarize(rows, "feature")["passed"]
    for row in rows:
        if row["task"] == "binary":
            row["feature"] = 1.01
    assert not study.summarize(rows, "feature")["passed"]
    with pytest.raises(ValueError, match="coverage"):
        study.summarize(rows[:24], "feature")


def test_screen_requires_paired_disjoint_tables_and_both_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    replay = import_module("mixture367.similarity_replay")
    monkeypatch.setattr(replay, "TEST", 60)
    monkeypatch.setattr(replay, "TRAIN", 1)
    results: dict[str, Any] = {}
    for seed in study.SEEDS:
        rows = [
            dict(
                identity=str(i),
                task=study.TASKS[i % 3],
                kernel=1.0,
                temperature=1.0,
                feature=0.8 if seed == 36701 else 1.0,
                transformer=1.0,
            )
            for i in range(60)
        ]
        results[str(seed)] = dict(summary={k: study.summarize(rows, k) for k in study.VARIANTS[1:]})
        (tmp_path / f"{seed}.json").write_text(json.dumps(dict(train=["train"], test=rows)))
    report = dict(
        publication=json.loads(study.PINS.read_bytes())["native"],
        seeds=results,
        qualified=["feature"],
        status="PASS",
    )
    (tmp_path / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="two-seed"):
        replay.candidates(tmp_path)
    rows = json.loads((tmp_path / "36702.json").read_bytes())["test"]
    (tmp_path / "36702.json").write_text(json.dumps(dict(train=["0"], test=rows)))
    with pytest.raises(ValueError, match="overlapping"):
        replay.candidates(tmp_path)


def test_weight_binding_and_replay(tmp_path: Path) -> None:
    import numpy as np

    replay = import_module("mixture367.similarity_replay")
    net = study.SimilarityLearner("transformer", 36701).eval()
    path = tmp_path / "net.npz"
    np.savez(path, **{k: v.numpy() for k, v in net.state_dict().items()})
    loaded = replay.load_net(path, 36702, "transformer", model.weight_fingerprint(net))
    torch.testing.assert_close(net(example(True)).values, loaded(example(True)).values)
    with pytest.raises(ValueError, match="weights"):
        replay.load_net(path, 36701, "transformer", "0" * 64)


def test_residual_probe_tracks_each_block_and_removes_hooks() -> None:
    probe = import_module("mixture367.residual_probe")
    config = replace(model.LearnerConfig(), execution_profile="a100-context-v2", icl_blocks=4)
    learner = model.TinyLearner(config, rng=torch.Generator().manual_seed(7)).eval()
    first = probe.measure(learner, example(False))
    saved = dict(first)
    assert first["before_icl"] > 0
    assert first["correction_sd"] > 0
    assert all(first[f"block_{i}"] > 0 for i in range(1, 5))
    probe.measure(learner, example(True))
    assert first == saved


def test_metric_downweights_noise_on_unseen_column_order() -> None:
    learner = study.SimilarityLearner("feature", 36701)
    opt = torch.optim.AdamW(learner.parameters(), lr=0.01)
    view = replace(example(False), queries=(Row("left", (-0.2, "r")), Row("right", (0.2, "b"))))
    targets = ("left", "right")
    for _ in range(12):
        opt.zero_grad()
        study.error(learner(view), targets).backward()
        opt.step()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub

    def reverse(row: Row) -> Row:
        return Row(row.id, row.values[::-1])

    other = replace(
        view,
        features=view.features[::-1],
        context=tuple(map(reverse, view.context)),
        queries=tuple(map(reverse, view.queries)),
    )
    kernel = study.SimilarityLearner("kernel", 36701)
    assert study.error(learner(other), targets) < study.error(kernel(other), targets)
    torch.testing.assert_close(learner(other).values, learner(view).values)


def test_real_comparison_keeps_brier_and_per_table_rmse_separate() -> None:
    replay = import_module("mixture367.similarity_replay")
    rows = [
        dict(task="binary", v2=0.4, boosted_tree=0.2, feature=0.3),
        dict(task="regression", v2=10.0, boosted_tree=9.0, feature=8.0),
        dict(task="regression", v2=1000.0, boosted_tree=800.0, feature=1000.0),
    ]
    stats = replay.matched_stats(rows, "feature")
    assert stats["mean_brier"] == pytest.approx(0.3)
    assert stats["median_rmse_gain_vs_v2"] == pytest.approx(0.1)
    assert stats["wins_vs_v2"] == 2
    assert stats["wins_vs_tree"] == 1


def test_confirmation_split_uses_fresh_tables_for_both_seeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    def validate_fixture(pool: Path, pin: str) -> None:
        assert pool == tmp_path
        assert pin

    monkeypatch.setattr(study, "validate", validate_fixture)
    with (tmp_path / "selection.jsonl").open("w") as stream:
        for i in range(10000):
            row = dict(slot=i, source_sha256=str(i), block=86 + i // 750)
            print(json.dumps(row), file=stream)
    held_out: set[int] = set()
    for seed in study.SEEDS:
        train, screen = study.split(tmp_path, seed)
        _, confirmation = study.split(tmp_path, seed, confirmation=True)
        assert max(r["block"] for r in train) < min(r["block"] for r in screen + confirmation)
        combined = {r["slot"] for r in screen + confirmation}
        assert len(combined) == study.TEST + study.CONFIRM
        assert not held_out or combined == held_out
        held_out = combined
