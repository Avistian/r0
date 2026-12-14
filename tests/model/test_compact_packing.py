"""Array packing matches the untouched scalar public oracle, including mixed schemas."""

import json
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from r0.modules import delivery as d
from r0.modules import generation as g
from r0.modules import model as m
from r0.modules import priors as p
from r0.modules.episodes import CompactPredictorView, Episode, Feature, Row, TaskType
from r0.modules.training import query_loss


def _mixed(task_type: TaskType = "regression") -> Episode:
    features = (
        Feature("number", "continuous"),
        Feature("count", "count"),
        Feature("binary", "binary"),
        Feature("category", "categorical"),
        Feature("rank", "ordinal", ("low", "middle", "high")),
        Feature("clock", "timestamp", unit="ns", timezone="UTC"),
        Feature("empty", "continuous"),
    )
    categories = ("b", "a", "c", "b", "a", "d", None, None, "c", "new", None, "a")
    rows = tuple(
        Row(
            f"row-{i}",
            (
                None if i in (2, 10) else float(i - 3),
                None if i == 5 else i,
                None if i == 6 else i % 2,
                categories[i],
                None if i == 7 else ("low", "middle", "high")[i % 3],
                None if i == 4 else 10**30 + i,
                None if i < 8 or i == 10 else float(i),
            ),
        )
        for i in range(12)
    )
    classes = (
        ()
        if task_type == "regression"
        else ("no", "yes")
        if task_type == "binary"
        else ("a", "b", "c")
    )
    targets = (
        tuple(float(i * 3 - 4) for i in range(12))
        if not classes
        else tuple(classes[i % len(classes)] for i in range(12))
    )
    return Episode(
        "mixed-source",
        "mixed-episode",
        task_type,
        features,
        rows[:8],
        targets[:8],
        rows[8:],
        targets[8:],
        classes,
        None if not classes else "authored-fixture",
    )


def _config() -> m.LearnerConfig:
    return m.LearnerConfig(
        max_context=8, max_queries=4, max_features=7, max_classes=4, category_capacity=2
    )


def _compact(episode: Episode, path: Path):
    d.write_episode(path, episode, available_bytes=16 * 1024**2)
    assert d.read_episode(path) == episode
    return d.read_compact_episode(path)


def _bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert (
        actual.detach().cpu().contiguous().numpy().tobytes()
        == expected.detach().cpu().contiguous().numpy().tobytes()
    )


def _same_packed(actual: m.PackedInput, expected: m.PackedInput) -> None:
    for name in ("numeric", "category", "state", "kinds", "targets"):
        _bits(getattr(actual, name), getattr(expected, name))
    assert struct.pack("!dd", actual.location, actual.scale) == struct.pack(
        "!dd", expected.location, expected.scale
    )
    assert json.dumps(actual.record, sort_keys=True, allow_nan=False) == json.dumps(
        expected.record, sort_keys=True, allow_nan=False
    )


def _same_prediction(actual: m.Prediction, expected: m.Prediction) -> None:
    assert actual.query_ids == expected.query_ids
    assert actual.classes == expected.classes
    assert actual.levels == expected.levels
    assert (actual.target_location, actual.target_scale) == (
        expected.target_location,
        expected.target_scale,
    )
    _bits(actual.raw, expected.raw)
    _bits(actual.values, expected.values)
    if expected.quantiles is None:
        assert actual.quantiles is None
    else:
        assert actual.quantiles is not None
        _bits(actual.quantiles, expected.quantiles)


@pytest.mark.parametrize("task_type", ["regression", "binary", "multiclass"])
def test_mixed_compact_pack_is_bitwise_scalar_equivalent(
    tmp_path: Path, task_type: TaskType
) -> None:
    episode = _mixed(task_type)
    compact = _compact(episode, tmp_path / "mixed.npz")
    expected = m.pack_input(episode.predictor_view(), _config(), torch.device("cpu"))
    actual = m.pack_input(compact.predictor_view(), _config(), torch.device("cpu"))
    _same_packed(actual, expected)
    # Independent categorical tie/order and missingness assertions, not only path agreement.
    assert actual.category[:, 3].numpy().tolist() == [4, 3, 2, 4, 3, 2, 0, 0, 2, 1, 0, 3]
    assert actual.state[:, 6].numpy().tolist() == [1] * 8 + [2, 2, 1, 2]
    assert cast(list[dict[str, Any]], actual.record["features"])[5]["origin"] == 10**30


@pytest.mark.parametrize(
    ("context", "queries"),
    [
        ((-1e308, 1e308), (1e308, -1e308)),
        ((1e308, 1e308), (-1e308, 1e308)),
        ((-5e-324, 5e-324), (1e308, -1e308)),
        ((-0.0, 0.0), (-0.0, 0.0)),
        ((None, None), (1e308, None)),
    ],
)
def test_extreme_numeric_normalization_matches_scalar(
    tmp_path: Path, context: tuple[float | None, ...], queries: tuple[float | None, ...]
) -> None:
    episode = Episode(
        "extreme",
        "extreme",
        "regression",
        (Feature("value", "continuous"),),
        tuple(Row(f"c{i}", (value,)) for i, value in enumerate(context)),
        (0.0, 2.0),
        tuple(Row(f"q{i}", (value,)) for i, value in enumerate(queries)),
        (1.0, 3.0),
    )
    compact = _compact(episode, tmp_path / "extreme.npz")
    _same_packed(
        m.pack_input(compact.predictor_view(), _config(), torch.device("cpu")),
        m.pack_input(episode.predictor_view(), _config(), torch.device("cpu")),
    )


@pytest.mark.parametrize("task_type", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_compact_predictions_and_gradients_match_scalar_batch(
    tmp_path: Path, task_type: TaskType, batch_size: int
) -> None:
    episodes = [replace(_mixed(task_type), episode_id=f"episode-{i}") for i in range(batch_size)]
    compact = [_compact(episode, tmp_path / f"task-{i}.npz") for i, episode in enumerate(episodes)]
    learner = m.TinyLearner(_config(), rng=torch.Generator().manual_seed(7))
    expected = learner.forward_batch([episode.predictor_view() for episode in episodes])
    reference_loss = torch.stack(
        [
            query_loss(prediction, episode)
            for prediction, episode in zip(expected, episodes, strict=True)
        ]
    ).mean()
    reference_loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream Torch stub
    gradients = {
        name: parameter.grad.clone()
        for name, parameter in learner.named_parameters()
        if parameter.grad is not None
    }
    learner.zero_grad(set_to_none=True)
    actual = learner.forward_batch([episode.predictor_view() for episode in compact])
    for observed, reference in zip(actual, expected, strict=True):
        _same_prediction(observed, reference)
    loss = torch.stack(
        [
            query_loss(prediction, episode)
            for prediction, episode in zip(actual, compact, strict=True)
        ]
    ).mean()
    _bits(loss, reference_loss)
    loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream Torch stub
    for name, parameter in learner.named_parameters():
        if name in gradients:
            assert parameter.grad is not None
            _bits(parameter.grad, gradients[name])


def test_query_targets_are_excluded_and_cannot_change_packing_or_predictions(
    tmp_path: Path,
) -> None:
    episode = _mixed()
    original = _compact(episode, tmp_path / "original.npz")
    changed = _compact(
        replace(episode, query_targets=(1e100, -1e100, 8.0, 0.0)), tmp_path / "changed.npz"
    )
    left, right = original.predictor_view(), changed.predictor_view()
    assert not hasattr(left, "query_targets")
    assert not hasattr(right, "query_targets")
    _same_packed(
        m.pack_input(left, _config(), torch.device("cpu")),
        m.pack_input(right, _config(), torch.device("cpu")),
    )
    learner = m.TinyLearner(_config(), rng=torch.Generator().manual_seed(3))
    _same_prediction(learner.forward(left), learner.forward(right))
    with pytest.raises(TypeError, match="PredictorView"):
        learner.forward(cast(Any, original))


def test_compact_masks_preserve_context_fitted_statistics_and_query_ids(tmp_path: Path) -> None:
    episode = _mixed()
    compact = _compact(episode, tmp_path / "masked.npz")
    mask = m.InputMask(
        context=(True, False, True, True, True, False, True, True),
        queries=(True, False, True, True),
        features=(True, False, True, True, True, True, False),
    )
    learner = m.TinyLearner(_config(), rng=torch.Generator().manual_seed(11))
    _same_prediction(
        learner.forward(compact.predictor_view(), mask),
        learner.forward(episode.predictor_view(), mask),
    )
    expected = learner.forward_batch([episode.predictor_view()] * 2, [mask, mask])
    actual = learner.forward_batch([compact.predictor_view()] * 2, [mask, mask])
    for observed, reference in zip(actual, expected, strict=True):
        _same_prediction(observed, reference)
    with pytest.raises(ValueError, match="mask"):
        learner.forward(compact.predictor_view(), m.InputMask(features=(False,) * 7))


@pytest.mark.parametrize("family", tuple(g.production_family_components()))
def test_production_catalog_compact_pack_matches_scalar(tmp_path: Path, family: str) -> None:
    """Finite 48-family regression census; run separately from the tiny packing fixtures."""
    entry = g.production_family_components()[family]
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=3, max_features=3, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry.get("causal_limits", {})),
    )
    item = g.generate_requested_task(request, request.start)
    assert item.training_eligible
    episode = item.task.episode()
    compact = _compact(episode, tmp_path / "family.npz")
    config = m.LearnerConfig(max_context=16, max_queries=16, max_features=3)
    _same_packed(
        m.pack_input(compact.predictor_view(), config, torch.device("cpu")),
        m.pack_input(episode.predictor_view(), config, torch.device("cpu")),
    )


@pytest.mark.parametrize(
    "context",
    [
        (10**18, float(10**18), 10**18 + 1),
        (float(10**18), 10**18, 10**18 + 1),
        (10**18 + 1, float(10**18), 10**18 + 2),
        (-0.0, 0, 1.0),
        (0, -0.0, 1.0),
    ],
)
def test_timestamp_mixed_type_minimum_preserves_first_tie_and_exact_integer_arithmetic(
    tmp_path: Path, context: tuple[int | float, ...]
) -> None:
    episode = Episode(
        "timestamp",
        "timestamp",
        "regression",
        (Feature("clock", "timestamp", unit="ns", timezone="UTC"),),
        tuple(Row(f"c{i}", (value,)) for i, value in enumerate(context)),
        (0.0, 1.0, 2.0),
        (Row("q0", (context[0] + 1,)), Row("q1", (None,))),
        (3.0, 4.0),
    )
    compact = _compact(episode, tmp_path / "clock.npz")
    _same_packed(
        m.pack_input(compact.predictor_view(), _config(), torch.device("cpu")),
        m.pack_input(episode.predictor_view(), _config(), torch.device("cpu")),
    )


def test_aliased_dictionary_tokens_merge_category_frequencies(tmp_path: Path) -> None:
    episode = _mixed()
    compact = _compact(episode, tmp_path / "aliases.npz")
    view = compact.predictor_view()
    values = view.values.copy()
    # Two distinct codes denote the same context token; counts must combine.
    values[1, 3] = len(view.strings)
    changed = CompactPredictorView(
        task_type=view.task_type,
        features=view.features,
        values=values,
        tags=view.tags,
        strings=(*view.strings, "a"),
        row_ids=view.row_ids,
        context_count=view.context_count,
        context_targets=view.context_targets,
        classes=view.classes,
        class_provenance=view.class_provenance,
    )
    _same_packed(
        m.pack_input(changed, _config(), torch.device("cpu")),
        m.pack_input(episode.predictor_view(), _config(), torch.device("cpu")),
    )


def test_public_packing_rejects_full_episodes_with_privileged_query_labels(tmp_path: Path) -> None:
    episode = _mixed()
    compact = _compact(episode, tmp_path / "labels.npz")
    for full_task in (episode, compact):
        with pytest.raises(TypeError, match="PredictorView"):
            m.pack_input(cast(Any, full_task), _config(), torch.device("cpu"))


@pytest.mark.parametrize("width", [512, 513])
def test_wide_a100_packing_never_clips_columns(tmp_path: Path, width: int) -> None:
    config = m.LearnerConfig.a100(scale="small", max_features=512)
    features = tuple(Feature(f"x{i}", "continuous") for i in range(width))
    rows = tuple(Row(f"r{i}", (float(i),) * width) for i in range(3))
    episode = Episode(
        "wide",
        "wide-test",
        "regression",
        features,
        rows[:2],
        (0.0, 1.0),
        rows[2:],
        (2.0,),
        (),
        None,
    )
    compact = _compact(episode, tmp_path / "wide.npz")
    for view in (episode.predictor_view(), compact.predictor_view()):
        if width == 513:
            with pytest.raises(ValueError, match="feature caps"):
                m.pack_input(view, config, torch.device("cpu"))
        else:
            packed = m.pack_input(view, config, torch.device("cpu"))
            assert packed.numeric.shape == (3, 512)


def test_numeric_features_round_before_context_fit_and_saturate_only_outliers(
    tmp_path: Path,
) -> None:
    # Consecutive integers collapse at 2**24 in binary32. Both observed context
    # rows therefore yield a constant column, with unit fallback scale.
    base = 2**24
    episode = Episode(
        "rounding",
        "features",
        "regression",
        (Feature("float", "continuous"), Feature("integer", "count")),
        (
            Row("a", (float(base), base)),
            Row("b", (float(base + 1), base + 1)),
            Row("missing", (None, None)),
        ),
        (1.0, 2.0, 3.0),
        (Row("near", (float(base + 2), base + 2)), Row("far", (-1e12, 10**12))),
        (1.0, 2.0),
    )
    compact = _compact(episode, tmp_path / "rounding.npz")
    for view in (episode.predictor_view(), compact.predictor_view()):
        packed = m.pack_input(view, _config(), torch.device("cpu"))
        _bits(
            packed.numeric,
            torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [2.0, 2.0], [-1e4, 1e4]]),
        )
        assert packed.state[2].numpy().tolist() == [1, 1]
        for record in cast(list[dict[str, Any]], packed.record["features"]):
            assert (record["location"], record["scale"]) == (base, 1.0)
            assert record["saturated_rows"] == ["far"]


def test_regression_labels_round_to_fp32_before_context_scaling(tmp_path: Path) -> None:
    episode = replace(_mixed(), context_targets=(2**24, 2**24 + 1) * 4)
    compact = _compact(episode, tmp_path / "labels.npz")
    for view in (episode.predictor_view(), compact.predictor_view()):
        packed = m.pack_input(view, _config(), torch.device("cpu"))
        assert (packed.location, packed.scale) == (2**24, 1.0)
        _bits(packed.targets, torch.zeros((8, 1), dtype=torch.float32))


def test_mixed_timestamp_origin_preserves_integer_offsets_before_fp32(tmp_path: Path) -> None:
    base = 10**18
    episode = Episode(
        "timestamps",
        "mixed",
        "regression",
        (Feature("time", "timestamp", unit="ns", timezone="UTC"),),
        (Row("a", (float(base),)), Row("b", (base + 2,))),
        (1.0, 3.0),
        (Row("middle", (base + 1,)),),
        (2.0,),
    )
    compact = _compact(episode, tmp_path / "time.npz")
    for view in (episode.predictor_view(), compact.predictor_view()):
        packed = m.pack_input(view, _config(), torch.device("cpu"))
        _bits(packed.numeric[:, 0], torch.tensor([-1.0, 1.0, 0.0]))


def test_query_beyond_fp32_range_saturates_even_with_large_context_scale(tmp_path: Path) -> None:
    episode = Episode(
        "overflow",
        "query",
        "regression",
        (Feature("value", "continuous"),),
        (Row("a", (-1e38,)), Row("b", (1e38,))),
        (1.0, 3.0),
        (Row("high", (1e308,)), Row("low", (-1e308,))),
        (2.0, 3.0),
    )
    compact = _compact(episode, tmp_path / "overflow.npz")
    for view in (episode.predictor_view(), compact.predictor_view()):
        packed = m.pack_input(view, _config(), torch.device("cpu"))
        _bits(packed.numeric[:, 0], torch.tensor([-1.0, 1.0, 1e4, -1e4]))
        record = cast(list[dict[str, Any]], packed.record["features"])[0]
        assert record["saturated_rows"] == ["high", "low"]


def test_fp32_compact_pack_preserves_exact_cells_integer_offsets_and_legacy_replay(
    tmp_path: Path,
) -> None:
    episode = _mixed()
    reference = m.pack_input(episode.predictor_view(), _config(), torch.device("cpu"))
    new = _compact(episode, tmp_path / "fp32.npz")
    assert new.diagnostic_document()["version"] == "compact-episode-fp32-v1"
    assert new.predictor_view().values.dtype == np.float32
    assert not new.predictor_view().values.flags.writeable
    _same_packed(m.pack_input(new.predictor_view(), _config(), torch.device("cpu")), reference)

    legacy = tmp_path / "legacy.npz"
    d.write_episode(legacy, episode, available_bytes=1024**2, version="compact-episode-v1")
    assert d.read_episode(legacy) == episode
    old = d.read_compact_episode(legacy)
    assert old.diagnostic_document()["version"] == "compact-episode-v1"
    assert old.predictor_view().values.dtype == np.float64
    _same_packed(m.pack_input(old.predictor_view(), _config(), torch.device("cpu")), reference)


def test_pinned_fp32_transport_refuses_precision_loss_without_replacing_replay(
    tmp_path: Path,
) -> None:
    episode = _mixed()
    precise = replace(
        episode, context=(Row("a", (0.1, *episode.context[0].values[1:])), *episode.context[1:])
    )
    path = tmp_path / "precise.npz"
    compact = _compact(precise, path)
    assert compact.predictor_view().values.dtype == np.float64
    before = path.read_bytes()
    with pytest.raises(ValueError, match="lossless"):
        d.write_episode(path, precise, available_bytes=1024**2, version="compact-episode-fp32-v1")
    with pytest.raises(ValueError, match="version"):
        d.write_episode(path, episode, available_bytes=1024**2, version="compact-episode-v99")
    assert path.read_bytes() == before
    _same_packed(
        m.pack_input(d.read_compact_episode(path).predictor_view(), _config(), torch.device("cpu")),
        m.pack_input(precise.predictor_view(), _config(), torch.device("cpu")),
    )
