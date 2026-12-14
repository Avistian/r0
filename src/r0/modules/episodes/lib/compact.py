"""Immutable columnar inference values without per-cell Python row objects."""

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from r0.modules.episodes.lib.schema import Feature, Target, TaskType


def _targets(task_type: TaskType, classes: tuple[str, ...], targets: tuple[Target, ...]) -> None:
    if task_type == "regression":
        if any(type(y) not in (float, int) or not math.isfinite(float(y)) for y in targets):
            raise ValueError("regression targets must be finite numbers")
    elif any(y not in classes for y in targets):
        raise ValueError("target outside declared class vocabulary")


@dataclass(frozen=True, slots=True, eq=False, init=False)
class CompactPredictorView:
    task_type: TaskType
    features: tuple[Feature, ...]
    _values: npt.NDArray[np.float32 | np.float64]
    _tags: npt.NDArray[np.uint8]
    strings: tuple[str, ...]
    row_ids: tuple[str, ...]
    context_count: int
    context_targets: tuple[Target, ...]
    classes: tuple[str, ...] = ()
    class_provenance: str | None = None
    integer_values: tuple[int | None, ...] = field(init=False, repr=False)

    def __init__(
        self,
        task_type: TaskType,
        features: tuple[Feature, ...],
        values: npt.NDArray[np.float32 | np.float64],
        tags: npt.NDArray[np.uint8],
        strings: tuple[str, ...],
        row_ids: tuple[str, ...],
        context_count: int,
        context_targets: tuple[Target, ...],
        classes: tuple[str, ...] = (),
        class_provenance: str | None = None,
    ) -> None:
        object.__setattr__(self, "task_type", task_type)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_tags", tags)
        object.__setattr__(self, "strings", strings)
        object.__setattr__(self, "row_ids", row_ids)
        object.__setattr__(self, "context_count", context_count)
        object.__setattr__(self, "context_targets", context_targets)
        object.__setattr__(self, "classes", classes)
        object.__setattr__(self, "class_provenance", class_provenance)
        self.__post_init__()

    @property
    def values(self) -> npt.NDArray[np.float32 | np.float64]:
        return self._values.view()

    @property
    def tags(self) -> npt.NDArray[np.uint8]:
        return self._tags.view()

    def __post_init__(self) -> None:
        if self.task_type not in ("regression", "binary", "multiclass"):
            raise ValueError("unsupported task type")
        for collection in (
            self.features,
            self.strings,
            self.row_ids,
            self.context_targets,
            self.classes,
        ):
            if type(collection) is not tuple:
                raise ValueError("episode collections must be immutable tuples")
        if not self.features or any(type(f) is not Feature for f in self.features):
            raise ValueError("episode requires frozen features")
        # Reconstruct each feature to validate even an externally altered frozen record.
        features = tuple(
            Feature(f.name, f.kind, f.order, f.unit, f.timezone) for f in self.features
        )
        object.__setattr__(self, "features", features)
        if len({f.name for f in features}) != len(features):
            raise ValueError("feature names must be unique")
        if any(type(s) is not str for s in self.strings):
            raise ValueError("compact dictionary must contain strings")
        if any(type(i) is not str or not i for i in self.row_ids):
            raise ValueError("row identity must be a nonempty string")
        if len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("context/query row identities must be unique and disjoint")
        if type(self.context_count) is not int or not 0 < self.context_count < len(self.row_ids):
            raise ValueError("invalid compact episode context split")
        if len(self.context_targets) != self.context_count:
            raise ValueError("every context row must have a target")
        if (
            type(self._values) is not np.ndarray
            or self.values.dtype not in (np.dtype(np.float32), np.dtype(np.float64))
            or self.values.shape != (len(self.row_ids), len(features))
            or type(self._tags) is not np.ndarray
            or self.tags.dtype != np.uint8
            or self.tags.shape != self.values.shape
        ):
            raise ValueError("invalid compact episode arrays")
        # Own immutable bytes, not a read-only flag on caller-owned mutable memory.
        values = np.frombuffer(self.values.tobytes(order="C"), dtype=self.values.dtype).reshape(
            self.values.shape
        )
        tags = np.frombuffer(self.tags.tobytes(order="C"), dtype=np.uint8).reshape(self.tags.shape)
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_tags", tags)
        if not bool(np.isfinite(values).all()) or not bool((tags <= 3).all()):
            raise ValueError("invalid compact episode arrays")
        integers: list[int | None] = [None] * len(self.strings)
        if self.strings:
            refs = values[tags >= 2]
            if bool(((refs < 0) | (refs >= len(self.strings)) | (refs != np.floor(refs))).any()):
                raise ValueError("invalid compact episode dictionary index")
            for index in np.unique(values[tags == 2]).astype(np.intp):
                integers[int(index)] = int(self.strings[int(index)])
        elif bool((tags >= 2).any()):
            raise ValueError("invalid compact episode dictionary index")
        object.__setattr__(self, "integer_values", tuple(integers))
        string_columns = (tags == 3).any(axis=0)
        for j, feature in enumerate(features):
            column_tags = tags[:, j]
            column = values[:, j]
            if feature.kind in ("categorical", "ordinal"):
                if bool(((column_tags != 0) & (column_tags != 3)).any()):
                    raise ValueError(f"{feature.name}: category values must be strings")
                if feature.kind == "ordinal":
                    used = np.unique(column[column_tags == 3]).astype(np.intp)
                    if any(self.strings[int(i)] not in feature.order for i in used):
                        raise ValueError(f"{feature.name}: value outside declared category order")
            else:
                if bool(string_columns[j]):
                    raise ValueError(f"{feature.name}: numeric feature requires a number")
                if feature.kind not in ("count", "binary"):
                    continue
                floats = column[column_tags == 1]
                used = np.unique(column[column_tags == 2]).astype(np.intp)
                if feature.kind == "count":
                    if bool(((floats < 0) | (floats != np.floor(floats))).any()) or any(
                        value is not None and value < 0
                        for i in used
                        for value in (integers[int(i)],)
                    ):
                        raise ValueError(f"{feature.name}: count must be a nonnegative integer")
                elif feature.kind == "binary" and (
                    bool(((floats != 0) & (floats != 1)).any())
                    or any(integers[int(i)] not in (0, 1) for i in used)
                ):
                    raise ValueError(f"{feature.name}: binary value must be zero or one")
        if self.task_type == "regression":
            if self.classes or self.class_provenance is not None:
                raise ValueError("regression must not declare a class vocabulary")
        else:
            if any(type(c) is not str or not c for c in self.classes):
                raise ValueError("class vocabulary must contain nonempty strings")
            minimum = 2 if self.task_type == "binary" else 3
            if len(self.classes) < minimum or len(set(self.classes)) != len(self.classes):
                raise ValueError("declare a unique class vocabulary of sufficient size")
            if self.task_type == "binary" and len(self.classes) != 2:
                raise ValueError("binary tasks require exactly two classes")
            if type(self.class_provenance) is not str or not self.class_provenance:
                raise ValueError("class vocabulary provenance is required")
        _targets(self.task_type, self.classes, self.context_targets)

    @property
    def query_ids(self) -> tuple[str, ...]:
        return self.row_ids[self.context_count :]

    @property
    def row_count(self) -> int:
        return len(self.row_ids)

    @property
    def feature_count(self) -> int:
        return len(self.features)


@dataclass(frozen=True, slots=True)
class CompactEpisode:
    source_task_id: str
    episode_id: str
    view: CompactPredictorView
    query_targets: tuple[Target, ...]

    def __post_init__(self) -> None:
        if any(type(v) is not str or not v for v in (self.source_task_id, self.episode_id)):
            raise ValueError("source task and episode identities must be nonempty strings")
        if type(self.view) is not CompactPredictorView:
            raise ValueError("compact episode requires an inference view")
        if type(self.query_targets) is not tuple or len(self.query_targets) != len(self.query_ids):
            raise ValueError("every scored row must have a target")
        _targets(self.task_type, self.classes, self.query_targets)

    def predictor_view(self) -> CompactPredictorView:
        return self.view

    @property
    def query_ids(self) -> tuple[str, ...]:
        return self.view.query_ids

    @property
    def context_count(self) -> int:
        return self.view.context_count

    @property
    def row_count(self) -> int:
        return self.view.row_count

    @property
    def features(self) -> tuple[Feature, ...]:
        return self.view.features

    @property
    def task_type(self) -> TaskType:
        return self.view.task_type

    @property
    def classes(self) -> tuple[str, ...]:
        return self.view.classes

    def diagnostic_document(self) -> dict[str, Any]:
        view = self.view
        return dict(
            version=(
                "compact-episode-fp32-v1"
                if view.values.dtype == np.float32
                else "compact-episode-v1"
            ),
            source_task_id=self.source_task_id,
            episode_id=self.episode_id,
            task_type=self.task_type,
            features=[asdict(f) for f in self.features],
            values=view.values.tolist(),
            tags=view.tags.tolist(),
            strings=list(view.strings),
            row_ids=list(view.row_ids),
            context_count=self.context_count,
            context_targets=list(view.context_targets),
            query_targets=list(self.query_targets),
            classes=list(self.classes),
            class_provenance=view.class_provenance,
        )
