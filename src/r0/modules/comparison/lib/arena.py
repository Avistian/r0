"""Local-only TabArena v0.1 development tables and inference views for #367."""

import csv
import hashlib
from dataclasses import dataclass
from importlib import import_module
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from r0.modules.episodes import Episode, Feature, Row, TaskType

from .storage import digest

DESCRIPTORS = "47cf502c2ba141e790eb60e886c135d364d7a2492c2acb6b1c21e5f31f026bb0"


@dataclass(frozen=True)
class ArenaDataset:
    did: int
    rows: int
    predictors: int
    classes: int

    @property
    def task(self) -> TaskType:
        if self.classes == 0:
            return "regression"
        return "binary" if self.classes == 2 else "multiclass"


def arena_panel(path: Path) -> tuple[ArenaDataset, ...]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DESCRIPTORS:
        raise ValueError("changed TabArena descriptors")
    return tuple(
        ArenaDataset(**{k: int(v) for k, v in row.items()})
        for row in csv.DictReader(data.decode().splitlines())
        if int(row["predictors"]) <= 256
    )


@dataclass(frozen=True)
class ArenaTable:
    spec: ArenaDataset
    episode: Episode
    missing: bool


def arena_table(root: Path, spec: ArenaDataset, *, target: str = "target") -> ArenaTable:
    """Load one local Parquet file. Seed 367 selects disjoint positional row IDs."""
    payload = (root / f"{spec.did}.parquet").read_bytes()
    count = 4096 if spec.rows >= 4096 else min(spec.rows, 2560)
    context = 3072 if count == 4096 else count * 3 // 5
    indices = np.random.default_rng(367).permutation(spec.rows)[:count].tolist()
    return _load(payload, spec, indices, context, target)


def arena_monitor(
    root: Path,
    spec: ArenaDataset,
    *,
    context_cap: int,
    split: int,
    expected_sha256: str,
    query_rng: np.random.Generator,
    support_rng: np.random.Generator,
) -> ArenaTable:
    """Keep 128 fixed queries per split and nest contexts across validation stages."""
    if (
        type(split) is not int
        or split not in (0, 1)
        or type(context_cap) is not int
        or context_cap not in (2048, 4096, 10000, 60000)
        or spec.rows <= 256
    ):
        raise ValueError("invalid development split")
    path = root / f"{spec.did}.parquet"
    if path.is_symlink() or not path.is_file():
        raise ValueError("development source must be a regular file")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("development source changed")
    queries = query_rng.permutation(spec.rows)
    held = queries[128 * split : 128 * (split + 1)]
    remaining = np.ones(spec.rows, dtype=bool)
    remaining[held] = False
    support = support_rng.permutation(np.flatnonzero(remaining))[:context_cap]
    return _load(payload, spec, [*support.tolist(), *held.tolist()], len(support), "target")


def _load(
    payload: bytes, spec: ArenaDataset, indices: list[int], context: int, target: str
) -> ArenaTable:
    table = import_module("pyarrow.parquet").read_table(BytesIO(payload), use_threads=False)
    if table.shape != (spec.rows, spec.predictors + 1) or target not in table.column_names:
        raise ValueError(f"{spec.did} does not match descriptor or target")
    subset: dict[str, list[Any]] = table.take(indices).to_pydict()
    kinds = import_module("pyarrow").types
    compute = import_module("pyarrow.compute")
    if len(table.column_names) != len(set(table.column_names)):
        raise ValueError("duplicate table column")
    features: list[Feature] = []
    missing = False
    for name in table.column_names:
        column = table[name]
        has_gap = column.null_count or (
            kinds.is_floating(column.type) and compute.any(compute.is_nan(column)).as_py()
        )
        if name == target:
            if has_gap:
                raise ValueError("missing target")
            continue
        missing = missing or bool(has_gap)
        categorical = (
            kinds.is_dictionary(column.type)
            or kinds.is_string(column.type)
            or kinds.is_large_string(column.type)
            or kinds.is_boolean(column.type)
        )
        if not (
            categorical
            or kinds.is_integer(column.type)
            or kinds.is_floating(column.type)
            or kinds.is_null(column.type)
        ):
            raise ValueError(f"unsupported feature type for {name}")
        features.append(Feature(name, "categorical" if categorical else "continuous"))
        subset[name] = [
            None
            if v is None or (isinstance(v, float) and np.isnan(v))
            else str(v)
            if categorical
            else v
            for v in subset[name]
        ]
    raw = subset.pop(target)
    labels = tuple(str(v) if spec.classes else float(v) for v in raw)
    classes = tuple(sorted(set(str(v) for v in labels[:context]))) if spec.classes else ()
    if len(classes) != spec.classes:
        raise ValueError("context does not cover declared classes")
    rows = tuple(
        Row(str(index), tuple(values))
        for index, values in zip(indices, zip(*subset.values(), strict=True), strict=True)
    )
    source = hashlib.sha256(payload).hexdigest()
    split = digest(dict(source=source, context=context, rows=indices, target=target))
    episode = Episode(
        source,
        split,
        spec.task,
        tuple(features),
        rows[:context],
        labels[:context],
        rows[context:],
        labels[context:],
        classes,
        "context" if classes else None,
    )
    return ArenaTable(spec, episode, missing)
