"""Frozen context-feature ranking for a complete revised-split inventory."""

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .mixture_table import MixtureTable, mixture_numeric

LIBRARY_SHA256 = "b65bf74b2c704c574e43f6454318f599f00093cddc7690cc26e5c69b7dfabfd4"
_LIBRARY_BYTES = 5249856
_SOURCES = 67200
_FLOORS = (1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001)
type Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class RankedDraw:
    address: int
    family: str
    operation: str
    table: MixtureTable

    @property
    def role(self) -> int:
        if self.family != "graph-augmented":
            return 2
        return 0 if self.operation == "native" else 1


def _library(path: Path) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(_LIBRARY_BYTES + 1)
    if hashlib.sha256(raw).hexdigest() != LIBRARY_SHA256:
        raise ValueError("unrecognized split ranking library")
    return raw


def verify_split_sources(library: Path, hashes: Sequence[str]) -> None:
    raw = _library(library)
    inputs = {bytes.fromhex(value) for value in hashes}
    if len(hashes) != 1200 or len(inputs) != 1200 or any(len(h) != 32 for h in inputs):
        raise ValueError("expected 1200 distinct synthetic source hashes")
    if any(raw[i : i + 32] in inputs for i in range(0, 32 * _SOURCES, 32)):
        raise ValueError("source overlaps the synthetic ranking library")


def _panels(raw: bytes, classification: bool) -> Iterator[Matrix]:
    offset = 32 * _SOURCES
    # Each historical cohort stores classification then regression. Matrices use
    # a little-endian uint32 row count followed by eight float64s per row.
    for i in range(112):
        n = int.from_bytes(raw[offset : offset + 4], "little")
        offset += 4
        if (i % 2 == 0) == classification:
            yield np.frombuffer(raw, dtype="<f8", count=8 * n, offset=offset).reshape(n, 8)
        offset += n * 8 * 8


def _features(table: MixtureTable) -> tuple[float, ...]:
    n = table.context
    x = table.x[:n]
    z = mixture_numeric(x, n)
    width = z.shape[1]
    ev: Matrix = np.maximum(np.linalg.eigvalsh(z.T @ z / n), 0)
    share: Matrix = ev / max(float(ev.sum()), 1e-12)
    unique = np.array([len(np.unique(c[np.isfinite(c)])) for c in x.T])
    return (
        width,
        float(np.exp(-float(np.sum(share * np.log(share + 1e-15)))) / width),
        float(np.mean(unique <= 10)),
        float(np.median(unique / n)),
        float(np.isnan(x).mean()),
        float(np.mean(np.abs(z) > 3)),
        float(np.median(abs(np.mean(z**3, axis=0)))),
        float(np.mean(np.abs(np.triu(z.T @ z / n, 1)))),
    )


def _distances(rows: Matrix, reference: Matrix) -> Matrix:
    # Accumulate in feature order without materializing a rows x columns x 8 tensor.
    result = np.zeros((len(rows), len(reference)), dtype=np.float64)
    for k in range(8):
        result += np.square(rows[:, None, k] - reference[:, k])
    return np.sqrt(result)


def _kernel(features: Matrix, panel: Matrix, width: float) -> Matrix:
    scale = np.maximum(panel.std(axis=0), _FLOORS)
    x = panel / scale
    # Third other neighbour, including self at distance zero.
    radius = np.partition(_distances(x, x), 3, axis=1)[:, 3]
    distance = _distances(features / scale, x) / np.maximum(radius, 1e-8)
    return np.clip((1.2 - distance / width) * 2.5, 0, 1)


def _greedy(
    rows: list[RankedDraw], panels: Iterator[Matrix], limits: tuple[int, ...], width: float
) -> list[RankedDraw]:
    """Greedy marginal support with a 0.5 decay and three immutable response quotas."""
    roles = np.array([r.role for r in rows], dtype=np.int64)
    remaining = np.array(limits, dtype=np.int64)
    if np.any(remaining < 0) or np.any(remaining > np.bincount(roles, minlength=3)):
        raise ValueError("insufficient accepted proposals for revised-split quotas")
    features = np.asarray([_features(r.table) for r in rows], dtype=np.float64)
    kernel = np.hstack([_kernel(features, panel, width) for panel in panels])
    # Store only non-zero affinities, ordered both by candidate and reference.
    candidate, column = np.nonzero(kernel)
    values = kernel[candidate, column]
    residual = np.ones(kernel.shape[1])
    del kernel
    counts = np.bincount(candidate, minlength=len(rows))
    indices = np.flatnonzero(counts)
    row_offsets = np.r_[0, counts.cumsum()]
    score = np.zeros(len(rows))
    if len(indices):
        score[indices] = np.add.reduceat(values, row_offsets[indices])
    by_column = np.argsort(column, kind="stable")
    col_offsets = np.r_[0, np.bincount(column, minlength=len(residual)).cumsum()]
    score[remaining[roles] == 0] = -np.inf
    chosen: list[RankedDraw] = []
    for _ in range(sum(limits)):
        i = int(score.argmax())
        chosen.append(rows[i])
        remaining[roles[i]] -= 1
        if remaining[roles[i]] == 0:
            score[roles == roles[i]] = -np.inf
        score[i] = -np.inf
        a, b = row_offsets[i : i + 2]
        ix = column[a:b]
        change = residual[ix] * values[a:b] * 0.5
        residual[ix] -= change
        for col, delta in zip(ix, change, strict=True):
            c, d = col_offsets[col : col + 2]
            hits = by_column[c:d]
            score[candidate[hits]] -= values[hits] * delta
    return chosen


def rank_split(draws: Sequence[RankedDraw], library: Path, feasible_wide: bool) -> tuple[int, ...]:
    """Rank 1,152 ordinary, 24 wide and 24 shaped proposals in their scheduled order."""
    raw = _library(library)
    if len(draws) != 1200 or len({r.address for r in draws}) != 1200:
        raise ValueError("revised split requires 1200 unique proposals")
    selected: list[RankedDraw] = []
    for classification in (True, False):
        eligible = {
            r.address
            for r in draws
            if r.table.accepted and r.table.classification == classification
        }
        base = sorted((r for r in draws[:1152] if r.address in eligible), key=lambda r: r.address)
        wide = sorted(
            (
                r
                for r in draws[1152:1176]
                if r.address in eligible
                and r.table.x.shape[1] > 64
                and (not feasible_wide or r.table.x.shape[1] <= 256)
            ),
            key=lambda r: (r.table.x.shape[1] > 128, r.address),
        )
        counts = (6, 2, 1, 3) if classification else (3, 1, 2, 3)
        quota = (264, 96, 294) if classification else (240, 0, 114)
        extra = wide[: counts[0]]
        for op, n in zip(("narrow", "masked", "tail"), counts[1:], strict=True):
            extra.extend(
                [r for r in draws[1176:] if r.address in eligible and r.operation == op][:n]
            )
        if len(extra) != sum(counts):
            raise ValueError("insufficient accepted shape reservations for revised split")
        if feasible_wide:
            # Try the frozen prefix first. Every later choice is in the same preference
            # order, limited to accepted wide rows of this task. Shape slots are fixed.
            fixed = extra[counts[0] :]
            capacity = tuple(sum(r.role == k for r in base) for k in range(3))
            for choice in combinations(wide, counts[0]):
                candidate = [*choice, *fixed]
                if all(
                    0 <= n - sum(r.role == k for r in candidate) <= capacity[k]
                    for k, n in enumerate(quota)
                ):
                    extra = candidate
                    break
            else:
                raise ValueError("insufficient accepted proposals for revised-split quotas")
        remaining = tuple(n - sum(r.role == k for r in extra) for k, n in enumerate(quota))
        selected.extend(extra)
        selected.extend(
            _greedy(base, _panels(raw, classification), remaining, 1.0 if classification else 1.12)
        )
    return tuple(sorted(r.address for r in selected))
