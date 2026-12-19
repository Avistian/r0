"""Context-only routing and fixed nonlinear responses for the revised split."""

import hashlib
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .mixture_table import Array, mixture_numeric, observe
from .split_ranking import RankedDraw, rank_split, verify_split_sources
from .split_requests import FAMILIES, RECIPE, SplitRequest

_CONTEXT = 614
_GRAPH = FAMILIES[0]
type Raw = tuple[Array, Array]


@dataclass(frozen=True)
class SplitInventory:
    """All proposals in request order and the admitted subset in ranking output order."""

    block: int
    draws: tuple[RankedDraw, ...]
    delivered_addresses: tuple[int, ...]
    source_hashes: tuple[str, ...]
    recipe: str = RECIPE

    @property
    def delivered(self) -> tuple[RankedDraw, ...]:
        index = {r.address: r for r in self.draws}
        return tuple(index[i] for i in self.delivered_addresses)


def _snapshot(request: SplitRequest, raw: Raw) -> Raw:
    x, y = raw
    if (
        x.ndim != 2
        or len(x) != 1024
        or not 1 <= x.shape[1] <= request.width
        or y.shape != (1024,)
        or x.dtype != np.float32
        or y.dtype != (np.int64 if request.classification else np.float32)
    ):
        raise ValueError(f"invalid upstream source at {request.address}")
    x, y = np.array(x, order="C", copy=True), np.array(y, order="C", copy=True)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"nonfinite upstream source at {request.address}")
    if request.classification and (np.any(y < 0) or np.any(y >= 10) or np.any(y != np.floor(y))):
        raise ValueError(f"invalid upstream labels at {request.address}")
    return x, y


def _signal(
    job: tuple[int, Raw], *, train: int = 410, context: int = _CONTEXT, fp32: bool = False
) -> tuple[int, float]:
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor  # pyright: ignore[reportMissingTypeStubs]

    i, (x, y) = job
    z = mixture_numeric(x[:context], train)
    labels = y[:context].astype(int if i % 3 else np.float32 if fp32 else float)
    if i % 3:
        baseline = np.bincount(labels[:train]).argmax()
        errors = np.count_nonzero(labels[train:] != baseline)
    else:
        errors = float(np.sum((labels[train:] - labels[:train].mean()) ** 2))
    if not errors:
        return i, -1.0
    model: Any = (ExtraTreesClassifier if i % 3 else ExtraTreesRegressor)(
        n_estimators=16, n_jobs=1, random_state=36831
    )
    pred: Array = model.fit(z[:train], labels[:train]).predict(z[train:])
    if fp32 and not i % 3:
        pred = pred.astype(np.float32)
    loss = (
        np.count_nonzero(pred != labels[train:]) if i % 3 else np.sum((labels[train:] - pred) ** 2)
    )
    if fp32:
        return i, float(1 - np.float32(loss) / np.float32(errors))
    return i, float(1 - loss / errors)


# Public name for a single bounded fit. Keep the pinned inventory API.
routing_signal = _signal


def _route(
    scores: dict[int, float], supplements: Sequence[SplitRequest]
) -> dict[int, tuple[str, str]]:
    if len(scores) != 1152 or not np.isfinite(list(scores.values())).all():
        raise ValueError("invalid routing scores")
    order = sorted(scores, key=lambda i: (-scores[i], i))
    clf = [i for i in order if i % 3]
    reg = [i for i in order if not i % 3]
    plan = {i: (_GRAPH, "native") for i in clf[:328] + reg[:245]}
    extra = 720 - sum(r.family == _GRAPH for r in supplements) - len(plan)
    rng = np.random.default_rng(37207)
    rest = [int(i) for i in rng.permutation(sorted(clf[328:]))]
    plan.update({i: (_GRAPH, "curved") for i in rest[:extra]})
    for group in (rest[extra:], [int(i) for i in rng.permutation(sorted(reg[245:]))]):
        for slot, i in enumerate(group):
            plan[i] = (FAMILIES[1 + slot % 6], "curved")
    for r in supplements:
        if r.family is None:
            raise ValueError("missing supplemental response")
        operation = r.shape
        if r.shape == "wide":
            operation = "native" if r.family == _GRAPH and not r.classification else "curved"
        plan[r.address] = (r.family, operation)
    return plan


def _shaped(x: Array, i: int, mode: str, *, context: int = _CONTEXT) -> Array:
    rng = np.random.default_rng([37205, i])
    x = x.astype(float, copy=True)
    cols = rng.permutation(x.shape[1])
    if mode == "narrow":
        return x[:, cols[: int(rng.integers(2, 5))]]
    z = mixture_numeric(x, context)
    if mode == "tail":
        for col in cols[: max(1, int(0.7 * len(cols)))]:
            if len(np.unique(x[:context, col])) > 10:
                x[:, col] = np.expm1(np.clip(z[:, col] * rng.uniform(0.5, 1.4), -6, 6))
    else:
        selected = cols[1 : 1 + max(1, len(cols) // 2)]
        risk = 1 + 0.8 * np.tanh(z[:, cols[0]])
        rate = rng.choice([0.012, 0.055, 0.18, 0.5])
        mask = rng.random((len(x), len(selected))) < np.minimum(0.95, risk[:, None] * rate)
        x[:, selected] = np.where(mask, np.nan, x[:, selected])
    return x


def _curved(x: Array, y: Array, i: int, family: str, binary: bool) -> Array:
    rng = np.random.default_rng([36711, i])
    z = np.tanh(mixture_numeric(x, _CONTEXT) * 0.8)
    spread = z[:_CONTEXT].std(0)
    pool = np.flatnonzero(spread >= np.median(spread))
    idx = rng.choice(pool, 4, replace=len(pool) < 4)
    terms = (z[:, idx] * rng.choice([-1, 1], 4)).astype(np.float64, copy=False).T
    a, b, c, d = terms[0], terms[1], terms[2], terms[3]
    if family == _GRAPH:
        nonlinear = rng.uniform(-1, 1, 10)[y.astype(int)] + 0.6 * b * c
    elif family == "additive":
        nonlinear = np.abs(a) + np.sin(2 * b) + 0.4 * d
    elif family == "quadratic":
        nonlinear = 1.5 * b * c - 0.8 * d**2
    elif family == "periodic":
        nonlinear = np.sin(rng.uniform(2, 6) * a + b)
    elif family == "soft-routing":
        nonlinear = np.tanh(5 * c) * (a - b)
    elif family == "partition":
        nonlinear = np.sign(d)
        np.copyto(nonlinear, np.sign(b), where=c > 0)
    elif family == "factor":
        nonlinear = np.tanh(a + b) * np.tanh(c + d)
    else:
        raise ValueError("unknown revised split family")
    signal = a + 0.55 * b + 0.3 * c + 0.1 * d + rng.uniform(0.25, 1.35) * nonlinear
    signal += rng.uniform(0.03, 0.22) * rng.normal(size=len(x))
    if not i % 3:
        return signal
    k = 2 if binary else int(rng.integers(2, 11))
    shares = 0.4 / k + 0.6 * rng.dirichlet(np.full(k, 1.5))
    edges = np.quantile(signal[:_CONTEXT], shares.cumsum()[:-1])
    return rng.permutation(k)[np.searchsorted(edges, signal)]


def _draw(job: tuple[SplitRequest, Raw, tuple[str, str]]) -> RankedDraw:
    request, (x, y), (family, operation) = job
    i = request.address
    if request.shape not in ("wide", "ordinary"):
        x = _shaped(x, i, request.shape)
    binary = request.shape == "wide" and request.classification and x.shape[1] > 64
    if operation != "native":
        y = _curved(x, y, i, family, binary)
    # Keep the original table identifiers for byte-identical paired delivery.
    identity = "a28ea738b12ae4aa99c4a4e6c901d36906020ce75361992ec85b4d358f841a2c"
    if request.shape == "wide":
        identity = "offline-wide-2-366" if binary else "offline-curved-width-366"
    table = observe(
        x=x,
        y=y,
        probabilities=None,
        context=_CONTEXT,
        categories=(),
        seed=366,
        index=i,
        classification=request.classification,
        class_count=10,
        transform="unchanged",
        temperature=None,
        identity=identity,
    )
    return RankedDraw(i, family, operation, table)


def build(
    block: int,
    requests: tuple[SplitRequest, ...],
    inputs: Mapping[int, Raw],
    library: Path,
    workers: int,
    feasible_wide: bool,
    recipe: str,
) -> SplitInventory:
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    if set(inputs) != {r.address for r in requests} or any(type(i) is not int for i in inputs):
        raise ValueError("expected all 1200 revised split source addresses")
    # Take each pair once so hashing, context routing and observation see the same inputs.
    source = {r.address: _snapshot(r, inputs[r.address]) for r in requests}
    hashes = tuple(
        hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() for x, y in source.values()
    )
    verify_split_sources(library, hashes)
    ordinary = [(r.address, source[r.address]) for r in requests[:1152]]
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        scores = dict(pool.map(_signal, ordinary, chunksize=8) if pool else map(_signal, ordinary))
        plan = _route(scores, requests[1152:])
        jobs = [(r, source[r.address], plan[r.address]) for r in requests]
        draws = tuple(pool.map(_draw, jobs, chunksize=4) if pool else map(_draw, jobs))
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    for r in draws:
        r.table.x.setflags(write=False)
        r.table.y.setflags(write=False)
    return SplitInventory(block, draws, rank_split(draws, library, feasible_wide), hashes, recipe)
