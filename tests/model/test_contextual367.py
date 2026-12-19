"""The local attention learner must transfer with no fitting on real tables."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules.episodes import Feature, PredictorView, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
train = import_module("mixture367.context_train")
inference = import_module("mixture367.context_predict")
tasks = import_module("mixture367.context_tasks")
check = import_module("mixture367.context_check")


def examples() -> PredictorView:
    return PredictorView(
        "multiclass",
        (
            Feature("value", "continuous"),
            Feature("color", "categorical"),
            Feature("empty", "continuous"),
        ),
        tuple(
            Row(str(i), (float(i), color, None))
            for i, color in enumerate(("a", "b", "a", "b", "c", "c"))
        ),
        ("y", "z", "x", "y", "x", "z"),
        (Row("p", (2.0, "c", 1.0)), Row("q", (None, "unseen", None)), Row("r", (2.5, None, None))),
        ("x", "y", "z"),
        "declared",
    )


@pytest.mark.parametrize("variant", ["query", "cell", "axial", "joint"])
def test_query_isolation_and_column_class_and_row_permutations(variant: str) -> None:
    net = train.ContextualLearner(variant)
    view = examples()
    result = net(view)
    expected = result.values
    assert result.query_ids == view.query_ids
    torch.testing.assert_close(expected.sum(1), torch.ones(3))
    single = replace(view, queries=view.queries[1:2])
    torch.testing.assert_close(net(single).values, expected[1:2])
    reorder = replace(
        view,
        classes=view.classes[::-1],
        context=view.context[::-1],
        context_targets=view.context_targets[::-1],
    )
    torch.testing.assert_close(net(reorder).values, expected.flip(1))

    def reverse(row: Row) -> Row:
        return Row(row.id, row.values[::-1])

    permuted = replace(
        view,
        features=view.features[::-1],
        context=tuple(map(reverse, view.context)),
        queries=tuple(map(reverse, view.queries)),
    )
    torch.testing.assert_close(net(permuted).values, expected)
    with pytest.raises(TypeError):
        net(object())


@pytest.mark.parametrize("variant", ["query", "cell", "axial", "joint"])
def test_each_architecture_has_a_learning_signal(variant: str) -> None:
    net = train.ContextualLearner(variant)
    view, targets = tasks.challenge("conditional", 73, context=128, queries=32)
    loss = train.error(net(view), targets)
    loss.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().max() > 0, name


def test_joint_attention_uses_context_pairs_even_with_weak_marginals() -> None:
    net = train.ContextualLearner("joint")
    view, targets = tasks.challenge("xor", 7183)
    assert train.error(net(view), targets) < 0.01
    opposite = replace(
        view, context_targets=tuple("b" if v == "a" else "a" for v in view.context_targets)
    )
    torch.testing.assert_close(net(opposite).values, net(view).values.flip(1))


def test_prediction_api_and_weight_integrity(tmp_path: Path) -> None:
    path = tmp_path / "inference.npz"
    net = train.ContextualLearner("joint", seed=55, width=32)
    inference.export(net, path)
    frozen = inference.restore(path)
    kwargs = dict(kinds=["continuous"], context=[[-1.0], [1.0]], queries=[[-1.0], [1.0]])
    out = inference.predict(frozen, **kwargs, targets=["a", "b"], classes=["b", "a"])
    assert out["classes"] == ["b", "a"]
    assert out["predictions"] == ["a", "b"]
    assert out == inference.predict(net, **kwargs, targets=["a", "b"], classes=["b", "a"])
    reg = inference.predict(frozen, **kwargs, targets=[-2.0, 4.0])
    signed = inference.predict(frozen, **kwargs, targets=[-10.0, 8.0])
    for y, z in zip(reg["predictions"], signed["predictions"], strict=True):
        assert z == pytest.approx(y * 3 - 4, abs=1e-5)
    assert inference.predict(frozen, **kwargs, targets=[7.0, 7.0])["predictions"] == pytest.approx(
        [7.0, 7.0]
    )
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["output.weight"] *= 0.0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="weights"):
        inference.restore(path)


def test_resume_reproduces_continuous_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [dict(identity=str(i), block=90) for i in range(12)]
    spec = train.configuration(rows, 36701, ["joint"], 12, 0.003, 16, 1)

    def synthetic(pool: Path, row: dict[str, Any], queries: int) -> Any:
        return tasks.challenge("conditional", int(row["identity"]), context=64, queries=queries)

    monkeypatch.setattr(train, "episode", synthetic)
    uninterrupted = train.train(tmp_path, tmp_path / "first", rows, spec, "cpu")
    partial = train.train(tmp_path, tmp_path / "other", rows, spec, "cpu", stop=1)
    original = (tmp_path / "other" / "checkpoint.pt").read_bytes()
    resumed = train.train(tmp_path, tmp_path / "other", rows, spec, "cpu", resume=True)
    [archived] = list((tmp_path / ".other.training" / "attempts").glob("*/evidence/checkpoint.pt"))
    assert archived.read_bytes() == original
    view = examples()
    assert not torch.equal(partial["joint"](view).values, resumed["joint"](view).values)
    for k, v in uninterrupted["joint"].state_dict().items():
        torch.testing.assert_close(v, resumed["joint"].state_dict()[k], rtol=0, atol=0)
    with pytest.raises(ValueError, match="schedule"):
        train.train(tmp_path, tmp_path / "other", rows[::-1], spec, "cpu", resume=True)
    with pytest.raises(ValueError, match="configuration"):
        train.configuration(
            [dict(identity=str(i), block=96) for i in range(4)], 36701, ["joint"], 12, 0.003, 16, 1
        )


def test_improvement_requires_each_task_to_beat_the_feature_model() -> None:
    rows = [
        dict(task=t, kernel=1.0, feature=0.8, joint=0.7)
        for t in ("binary", "multiclass", "regression")
        for _ in range(20)
    ]
    assert check.compare(rows, "joint")["improves"]
    for row in rows:
        if row["task"] == "binary":
            row["joint"] = 0.81
    assert not check.compare(rows, "joint")["improves"]


def test_command_line_train_resume_and_predict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    from collections.abc import Sequence

    def inventory(pool: Path, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        assert pool == tmp_path
        assert seed == 36701
        rows = [dict(identity=str(i), block=87) for i in range(4)]
        test = [
            dict(identity=str(i), block=99, task=task)
            for i, task in enumerate(["binary", "multiclass", "regression"] * 20, 4)
        ]
        return rows, test

    def fixture(
        pool: Path, row: dict[str, Any], queries: int
    ) -> tuple[PredictorView, Sequence[str | float]]:
        if row.get("task") == "regression":
            return replace(
                examples(),
                task_type="regression",
                context_targets=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
                classes=(),
                class_provenance=None,
            ), (2.0, 3.0, 4.0)
        if row.get("task") == "multiclass":
            return examples(), ("x", "y", "z")
        return tasks.challenge("noise", int(row["identity"]), context=24, queries=queries)

    screen = import_module("mixture367.similarity_screen")
    monkeypatch.setattr(train, "inventory", inventory)
    monkeypatch.setattr(train, "episode", fixture)
    monkeypatch.setattr(screen, "episode", fixture)
    folder = tmp_path / "run"
    args = [
        "train",
        "--pool",
        str(tmp_path),
        "--out",
        str(folder),
        "--seed",
        "36701",
        "--models",
        "joint",
        "--tables",
        "4",
        "--queries",
        "8",
    ]
    monkeypatch.setattr(sys, "argv", args)
    train.main()
    initial = json.loads((folder / "initial.json").read_bytes())
    final = json.loads((folder / "screen.json").read_bytes())
    assert initial["spec"] == final["spec"]
    assert initial["rows"] != final["rows"]
    assert final["launch_authorized"] is False
    monkeypatch.setattr(sys, "argv", [*args, "--resume"])
    train.main()
    assert json.loads((folder / "screen.json").read_bytes()) == final
    capsys.readouterr()
    example = Path(__file__).parents[2] / "docs/verification/issue367/context/example.json"
    monkeypatch.setattr(
        sys, "argv", ["predict", "--input", str(example), "--weights", str(folder / "joint.npz")]
    )
    inference.main()
    assert json.loads(capsys.readouterr().out)["predictions"] == ["low", "high"]


def test_ensemble_uses_equal_weights_in_prediction_space() -> None:
    nets = [train.ContextualLearner("joint", seed, width=8 + seed) for seed in (1, 2)]
    ensemble = inference.Average(nets)
    for view in (
        examples(),
        replace(
            examples(),
            task_type="regression",
            context_targets=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
            classes=(),
            class_provenance=None,
        ),
    ):
        a, b = (net(view).values for net in nets)
        prediction = ensemble(view)
        assert prediction.classes == view.classes
        assert prediction.query_ids == view.query_ids
        torch.testing.assert_close(prediction.values, (a + b) / 2)


def test_development_replay_requires_a_kernel_before_opening_data(tmp_path: Path) -> None:
    replay = import_module("mixture367.similarity_replay")
    with pytest.raises(ValueError, match="kernel"):
        replay.replay(
            dict(joint=train.ContextualLearner("joint")), tmp_path / "absent.json", tmp_path
        )
