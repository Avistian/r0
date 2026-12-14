"""Compact inference transport preserves typed cells and immutable label separation."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules import delivery as d
from r0.modules import episodes as e


def fixture() -> e.Episode:
    return e.Episode(
        "source",
        "episode",
        "regression",
        (
            e.Feature("real", "continuous"),
            e.Feature("count", "count"),
            e.Feature("binary", "binary"),
            e.Feature("cat", "categorical"),
            e.Feature("order", "ordinal", ("low", "high")),
            e.Feature("time", "timestamp", unit="ns", timezone="UTC"),
        ),
        (e.Row("c", (1.25, 2**80, 1, "dog", "low", -(2**70))),),
        (2.0,),
        (e.Row("q", (None, 0, 0.0, "cat", "high", 3.5)),),
        (4.0,),
    )


def test_compact_decode_matches_scalar_cells_and_exact_dictionary_integers(tmp_path: Path) -> None:
    episode = fixture()
    path = tmp_path / "episode.npz"
    d.write_episode(path, episode, available_bytes=100000, version="compact-episode-v1")
    assert d.read_episode(path) == episode
    result = d.read_compact_episode(path)
    view = result.predictor_view()
    assert result.query_targets == episode.query_targets
    assert view.query_ids == ("q",)
    assert view.context_count == 1
    assert view.row_count == 2
    assert view.features == episode.features
    assert view.context_targets == episode.context_targets
    assert view.integer_values[int(view.values[0, 1])] == 2**80
    assert view.integer_values[int(view.values[0, 5])] == -(2**70)
    assert not hasattr(view, "query_targets")
    assert not hasattr(view, "episode_id")
    assert not hasattr(view, "source_task_id")
    assert view.values.dtype == np.float64
    assert view.tags.dtype == np.uint8
    for array in (view.values, view.tags):
        with pytest.raises(ValueError, match="WRITEABLE"):
            array.flags.writeable = True
    exposed = view.values
    exposed.shape = (12,)  # pyright: ignore[reportDeprecated]  # Deliberate mutation probe.
    exposed_tags = view.tags
    exposed_tags.shape = (12,)  # pyright: ignore[reportDeprecated]
    assert view.values.shape == (2, 6)
    assert view.tags.shape == (2, 6)
    assert result.diagnostic_document()["query_targets"] == [4.0]


def test_constructor_copies_arrays_and_rejects_bad_cell_semantics() -> None:
    values = np.array([[1.0], [0.0]])
    tags = np.ones((2, 1), dtype=np.uint8)
    kwargs: dict[str, Any] = dict(
        task_type="regression",
        features=(e.Feature("x", "binary"),),
        values=values,
        tags=tags,
        strings=(),
        row_ids=("a", "b"),
        context_count=1,
        context_targets=(0.0,),
    )
    view = e.CompactPredictorView(**kwargs)
    values[0, 0] = 9
    assert view.values[0, 0] == 1
    with pytest.raises(ValueError, match="binary"):
        e.CompactPredictorView(**kwargs)


@pytest.mark.parametrize("bad", [1.5, -1.0, 3.0])
def test_bad_dictionary_reference_rejected(tmp_path: Path, bad: float) -> None:
    import json

    path = tmp_path / "episode.npz"
    d.write_episode(path, fixture(), available_bytes=100000)
    with np.load(path, allow_pickle=False) as archive:
        values = archive["values"]
        tags = archive["tags"]
        metadata = json.loads(archive["metadata"].tobytes())
    metadata["strings"] = ["bad"]
    values[0, 1] = bad
    with path.open("wb") as handle:
        np.savez(
            handle,
            values=values,
            tags=tags,
            metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8),
        )
    with pytest.raises(ValueError, match="dictionary index"):
        d.read_compact_episode(path)


@pytest.mark.parametrize(
    "fault",
    [
        "nan",
        "unknown-tag",
        "negative-count",
        "fractional-count",
        "binary",
        "ordinal",
        "numeric-category",
        "string-numeric",
        "row-id",
        "duplicate-row",
        "duplicate-feature",
        "timestamp",
        "context-count",
        "context-targets",
        "query-targets",
        "target-type",
        "integer-token",
        "regression-classes",
    ],
)
def test_fast_decoder_rejects_every_scalar_semantic_fault(tmp_path: Path, fault: str) -> None:
    import json

    path = tmp_path / "episode.npz"
    d.write_episode(path, fixture(), available_bytes=100000)
    with np.load(path, allow_pickle=False) as archive:
        values = archive["values"]
        tags = archive["tags"]
        metadata: dict[str, Any] = json.loads(archive["metadata"].tobytes())
    if fault == "nan":
        values[0, 0] = float("nan")
    elif fault == "unknown-tag":
        tags[0, 0] = 4
    elif fault == "negative-count":
        values[1, 1] = -1
        tags[1, 1] = 1
    elif fault == "fractional-count":
        values[1, 1] = 0.5
        tags[1, 1] = 1
    elif fault == "binary":
        values[1, 2] = 2
    elif fault == "ordinal":
        metadata["features"][4]["order"] = ["other"]
    elif fault == "numeric-category":
        tags[0, 3] = 1
    elif fault == "string-numeric":
        tags[0, 1] = 3
    elif fault == "row-id":
        metadata["row_ids"][0] = ""
    elif fault == "duplicate-row":
        metadata["row_ids"][1] = metadata["row_ids"][0]
    elif fault == "duplicate-feature":
        metadata["features"][1]["name"] = "real"
    elif fault == "timestamp":
        metadata["features"][5]["timezone"] = "local"
    elif fault == "context-count":
        metadata["context_count"] = True
    elif fault == "context-targets":
        metadata["context_targets"] = []
    elif fault == "query-targets":
        metadata["query_targets"] = []
    elif fault == "target-type":
        metadata["query_targets"] = [True]
    elif fault == "integer-token":
        metadata["strings"][int(values[0, 1])] = "1.5"
    elif fault == "regression-classes":
        metadata["classes"] = ["a", "b"]
    with path.open("wb") as handle:
        np.savez(
            handle,
            values=values,
            tags=tags,
            metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8),
        )
    for decoder in (d.read_episode, d.read_compact_episode):
        with pytest.raises(ValueError, match="."):
            decoder(path)


def test_fast_decoder_never_constructs_scalar_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "episode.npz"
    d.write_episode(path, fixture(), available_bytes=100000)

    def fail(_self: e.Row) -> None:
        raise AssertionError("scalar row constructed")

    monkeypatch.setattr(e.Row, "__post_init__", fail)
    assert d.read_compact_episode(path).row_count == 2


@pytest.mark.parametrize(
    ("task_type", "classes", "context", "query"),
    [
        ("binary", ("no", "yes"), ("no",), ("yes",)),
        ("multiclass", ("red", "blue", "green"), ("red",), ("green",)),
    ],
)
def test_classification_targets_stay_out_of_inference_view(
    tmp_path: Path,
    task_type: e.TaskType,
    classes: tuple[str, ...],
    context: tuple[str, ...],
    query: tuple[str, ...],
) -> None:
    from dataclasses import replace

    episode = replace(
        fixture(),
        task_type=task_type,
        classes=classes,
        class_provenance="declared",
        context_targets=context,
        query_targets=query,
    )
    path = tmp_path / "episode.npz"
    d.write_episode(path, episode, available_bytes=100000)
    scalar = d.read_episode(path)
    compact = d.read_compact_episode(path)
    assert scalar.classes == compact.classes
    assert compact.predictor_view().context_targets == context
    assert compact.query_targets == query
    assert not hasattr(compact.predictor_view(), "query_targets")


@pytest.mark.parametrize(
    "fault",
    ["class-count", "duplicate-class", "class-type", "provenance", "context-label", "query-label"],
)
def test_classification_metadata_rejection_matches_scalar(tmp_path: Path, fault: str) -> None:
    import json
    from dataclasses import replace

    episode = replace(
        fixture(),
        task_type="binary",
        classes=("no", "yes"),
        class_provenance="declared",
        context_targets=("no",),
        query_targets=("yes",),
    )
    path = tmp_path / "episode.npz"
    d.write_episode(path, episode, available_bytes=100000)
    with np.load(path, allow_pickle=False) as archive:
        values, tags = archive["values"], archive["tags"]
        metadata: dict[str, Any] = json.loads(archive["metadata"].tobytes())
    if fault == "class-count":
        metadata["classes"] = ["no", "yes", "maybe"]
    elif fault == "duplicate-class":
        metadata["classes"] = ["no", "no"]
    elif fault == "class-type":
        metadata["classes"] = ["no", 1]
    elif fault == "provenance":
        metadata["class_provenance"] = ""
    elif fault == "context-label":
        metadata["context_targets"] = ["absent"]
    elif fault == "query-label":
        metadata["query_targets"] = ["absent"]
    with path.open("wb") as handle:
        np.savez(
            handle,
            values=values,
            tags=tags,
            metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8),
        )
    for decoder in (d.read_episode, d.read_compact_episode):
        with pytest.raises(ValueError, match="."):
            decoder(path)


def test_plain_float_schema_does_not_scan_unused_integer_dictionaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unused(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("unused integer dictionary scan")

    monkeypatch.setattr(np, "unique", unused)
    view = e.CompactPredictorView(
        task_type="regression",
        features=(e.Feature("x", "continuous"),),
        values=np.array([[1.0], [2.0]]),
        tags=np.ones((2, 1), dtype=np.uint8),
        strings=(),
        row_ids=("a", "b"),
        context_count=1,
        context_targets=(0.0,),
    )
    assert view.row_count == 2
