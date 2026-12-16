"""Lossless predictor data transport; no generation mechanism or pickle payload."""

import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from r0.modules.episodes import CompactEpisode, CompactPredictorView, Episode, Feature, Row, Value

_LEGACY = "compact-episode-v1"
_FP32 = "compact-episode-fp32-v1"


def write_episode(
    path: Path, episode: Episode, *, available_bytes: int, version: str | None = None
) -> None:
    """Use FP32 for losslessly representable cells, with exact legacy transport otherwise."""
    if version not in (None, _LEGACY, _FP32):
        raise ValueError("invalid compact episode version")
    rows = episode.context + episode.queries
    compact = version != _LEGACY
    values = np.zeros(
        (len(rows), len(episode.features)), dtype=np.float32 if compact else np.float64
    )
    tags = np.zeros(values.shape, dtype=np.uint8)
    strings: dict[str, int] = {}
    with np.errstate(over="ignore"):
        for i, row in enumerate(rows):
            for j, value in enumerate(row.values):
                if value is None:
                    continue
                if type(value) is float:
                    cell = value
                    tags[i, j] = 1
                else:
                    # Dictionary entries preserve integer timestamps and string types.
                    cell = strings.setdefault(str(value), len(strings))
                    tags[i, j] = 2 if type(value) is int else 3
                values[i, j] = cell
                if compact and float(values[i, j]) != cell:
                    if version == _FP32:
                        raise ValueError("lossless float32 storage impossible for this cell")
                    # All preceding cells passed the same exact round-trip check.
                    values = values.astype(np.float64)
                    values[i, j] = cell
                    compact = False
    metadata = {
        "version": _FP32 if compact else _LEGACY,
        "source_task_id": episode.source_task_id,
        "episode_id": episode.episode_id,
        "task_type": episode.task_type,
        "features": [asdict(feature) for feature in episode.features],
        "row_ids": [row.id for row in rows],
        "context_count": len(episode.context),
        "context_targets": episode.context_targets,
        "query_targets": episode.query_targets,
        "classes": episode.classes,
        "class_provenance": episode.class_provenance,
        "strings": list(strings),
    }
    encoded = np.frombuffer(json.dumps(metadata, ensure_ascii=True).encode(), dtype=np.uint8)
    # Three fixed-size NPY headers and ZIP records fit well inside this reserve.
    # Reserve staging before writing, including any previous complete file.
    if values.nbytes + tags.nbytes + encoded.nbytes + 8192 > available_bytes:
        raise ValueError("compact inventory exceeds storage allowance including staging")
    pending = path.with_suffix(".pending")
    try:
        with pending.open("wb") as handle:
            np.savez(handle, values=values, tags=tags, metadata=encoded)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _matches_version(metadata: dict[str, Any], dtype: np.dtype[Any]) -> bool:
    version = metadata.get("version")
    return (version == _LEGACY and dtype == np.float64) or (
        version == _FP32 and dtype == np.float32
    )


def read_episode(path: Path) -> Episode:
    with np.load(path, allow_pickle=False) as archive:
        values, tags = archive["values"], archive["tags"]
        metadata: dict[str, Any] = json.loads(archive["metadata"].tobytes())
    if (
        not _matches_version(metadata, values.dtype)
        or tags.dtype != np.uint8
        or values.ndim != 2
        or tags.shape != values.shape
        or values.shape != (len(metadata["row_ids"]), len(metadata["features"]))
        or not bool(np.isfinite(values).all())
        or not bool((tags <= 3).all())
    ):
        raise ValueError("invalid compact episode arrays")
    strings: list[str] = metadata["strings"]
    decoded: list[list[Value]] = values.tolist()
    # Numeric float cells already have the exact Python representation. Handle
    # only missing values, integer values and category dictionary references.
    for i, j in np.argwhere(tags != 1):
        tag, value = int(tags[i, j]), float(values[i, j])
        if tag == 0:
            decoded[i][j] = None
        else:
            index = int(value)
            if value != index or not 0 <= index < len(strings):
                raise ValueError("invalid compact episode dictionary index")
            decoded[i][j] = int(strings[index]) if tag == 2 else strings[index]
    rows = tuple(
        Row(identity, tuple(row))
        for identity, row in zip(metadata["row_ids"], decoded, strict=True)
    )
    context = metadata["context_count"]
    if type(context) is not int or not 0 < context < len(rows):
        raise ValueError("invalid compact episode context split")
    return Episode(
        source_task_id=metadata["source_task_id"],
        episode_id=metadata["episode_id"],
        task_type=metadata["task_type"],
        features=tuple(
            Feature(
                feature["name"],
                feature["kind"],
                tuple(feature["order"]),
                feature["unit"],
                feature["timezone"],
            )
            for feature in metadata["features"]
        ),
        context=rows[:context],
        context_targets=tuple(metadata["context_targets"]),
        queries=rows[context:],
        query_targets=tuple(metadata["query_targets"]),
        classes=tuple(metadata["classes"]),
        class_provenance=metadata["class_provenance"],
    )


def read_compact_episode(path: Path | BytesIO) -> CompactEpisode:
    """Decode immutable columnar data without constructing Python cells or Rows."""
    with np.load(path, allow_pickle=False) as archive:
        values, tags = archive["values"], archive["tags"]
        metadata: dict[str, Any] = json.loads(archive["metadata"].tobytes())
    if not _matches_version(metadata, values.dtype):
        raise ValueError("invalid compact episode version")
    view = CompactPredictorView(
        task_type=metadata["task_type"],
        features=tuple(
            Feature(f["name"], f["kind"], tuple(f["order"]), f["unit"], f["timezone"])
            for f in metadata["features"]
        ),
        values=values,
        tags=tags,
        strings=tuple(metadata["strings"]),
        row_ids=tuple(metadata["row_ids"]),
        context_count=metadata["context_count"],
        context_targets=tuple(metadata["context_targets"]),
        classes=tuple(metadata["classes"]),
        class_provenance=metadata["class_provenance"],
    )
    return CompactEpisode(
        metadata["source_task_id"], metadata["episode_id"], view, tuple(metadata["query_targets"])
    )
