"""An addressed CPU-only adapter for the pinned #367 graph_scm source."""

import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from .demand import context_size

VERSION = "graph-scm-fp32-4096-v7"
SLAB = 4096
MECHANISMS = ("mlp", "tree", "gp", "disc", "em", "lin", "quad", "prod")
_BUSY = threading.Lock()
_PIN = None


@dataclass(frozen=True)
class _Prior:
    root: Path
    modules: tuple[ModuleType, ...]


@dataclass(frozen=True)
class Request:
    seed: int
    rows: int
    levels: tuple[int, ...]
    classes: int
    mechanism: str = "default"
    independent: bool = True

    def __post_init__(self):
        if (
            type(self.seed) is not int
            or not 0 <= self.seed < 2**32
            or type(self.rows) is not int
            or not 16 <= self.rows <= 60000
            or type(self.levels) is not tuple
            or not 1 <= len(self.levels) <= 512
            or any(type(n) is not int or n == 1 or not 0 <= n <= 320 for n in self.levels)
            or type(self.classes) is not int
            or self.classes not in (0, *range(2, 11))
            or self.mechanism not in ("default", *MECHANISMS)
            or type(self.independent) is not bool
            or (not self.independent and self.rows > SLAB)
        ):
            raise ValueError("invalid graph request")

    @property
    def context(self):
        return context_size(self.rows)

    @property
    def fit_rows(self):
        return min(SLAB, self.context)

    def slabs(self):
        for start in range(0, self.rows, SLAB):
            yield min(self.rows - start, SLAB)


def install(root):
    """Only import the caller's locally verified snapshot. Require a dedicated process."""
    from mixture366 import upstream

    from . import forest
    from .kernels import enable_simd

    global _PIN
    root = root.resolve()
    if _PIN is not None and root == _PIN.root:
        return
    if "tabicl" in sys.modules or _PIN is not None:
        raise RuntimeError("graph workers require a fresh process")
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.ignore_environment:
        raise ValueError("set PYTHONHASHSEED=0 before starting the graph worker")
    if torch.get_default_dtype() != torch.float32 or torch.get_default_device().type != "cpu":
        raise RuntimeError("expected FP32 CPU defaults")
    upstream.install(root)
    enable_simd()
    forest.install()
    # Resolve the sampler once from the source files verified by upstream.install.
    # No later import elsewhere in the worker should gain access to these streams.
    folder = root / "src/tabicl/prior/graph_lib"
    modules = tuple(
        import_module(f"tabicl.prior.graph_lib.{path.stem}")
        for path in sorted(folder.glob("_*.py"))
        if path.name != "__init__.py"
    )
    if not modules:
        raise RuntimeError("missing pinned graph modules")
    _PIN = _Prior(root, modules)


@contextmanager
def random_streams(seed, modules):
    """Inject per-draw generators into just the pinned prior's module bindings.

    It expects the legacy MT19937 integer/choice sequence as well as a PCG
    factory. Neither the host's generators nor unrelated modules are reseeded.
    """
    from contextlib import ExitStack
    from functools import partial
    from types import SimpleNamespace
    from unittest.mock import patch

    rng = torch.Generator(device="cpu").manual_seed(seed)
    torch_view = SimpleNamespace(**vars(torch))
    for name in ("rand", "randn", "randperm", "rand_like", "randn_like", "randint", "multinomial"):
        setattr(torch_view, name, partial(getattr(torch, name), generator=rng))
    legacy = np.random.RandomState(seed)  # noqa: NPY002 - the upstream pin requires MT19937
    numpy_view = SimpleNamespace(**vars(np))
    numpy_view.random = SimpleNamespace(
        default_rng=np.random.default_rng,
        **{
            name: getattr(legacy, name)
            for name in ("randint", "choice", "uniform", "standard_cauchy", "rand", "permutation")
        },
    )
    with ExitStack() as stack:
        for module in modules:
            if getattr(module, "torch", None) is torch:
                stack.enter_context(patch.object(module, "torch", torch_view))
            if getattr(module, "np", None) is np:
                stack.enter_context(patch.object(module, "np", numpy_view))
        yield rng


@contextmanager
def seeded(seed):
    if not _PIN:
        raise RuntimeError("install the pinned local graph archive before generation")
    if not _BUSY.acquire(blocking=False):
        raise RuntimeError("one graph per process at a time")
    try:
        if any(sys.modules.get(m.__name__) is not m for m in _PIN.modules):
            raise RuntimeError("pinned graph module changed")
        with random_streams(seed, _PIN.modules) as rng, torch.no_grad():
            yield rng
    finally:
        _BUSY.release()


@dataclass
class Draw:
    x: np.ndarray
    y: np.ndarray
    levels: tuple[int, ...]
    nodes: int
    disjoint_graphs: int


class Refused(ValueError):
    """A proposal outcome. It must remain in the denominator of the supply rate."""


class _Root:
    """Hold the *emission* root distribution across calls to a fitted graph.

    A stock RandomPoints.sample creates another random function at each call.
    Keep the pin's base family, covariance draw and fitted projection for this
    root. Only the iid rows and stochastic categorical decisions stay random.
    """

    def __init__(self, source, rng):
        self.rng = rng
        from tabicl.prior.graph_lib import _points as points
        from tabicl.prior.graph_lib._function import RandomFunction

        choices = [
            points.RandomUniformPoints,
            points.RandomCirclePoints,
            points.RandomGaussianPoints,
            points.RandomCovariancePoints,
        ]
        self.context = source.context
        self.family = source.sampler.choice("random_base_points", choices)
        self.covariance = None
        self.project = None
        self.constructor = RandomFunction

    def sample(self, count, width):
        from tabicl.prior.graph_lib import _points as points
        from tabicl.prior.graph_lib._weights import RandomWeights

        if self.project is None:
            self.project = self.constructor(self.context, width, width)
            if self.family is points.RandomCovariancePoints:
                basis = torch.randn(width, width, generator=self.rng)
                scales = RandomWeights(self.context).sample(1, width)
                self.covariance = (basis * scales).T
                self.family = self.context.sampler.choice(
                    "random_covariance_base_points",
                    [points.RandomUniformPoints, points.RandomGaussianPoints],
                )
        x = self.family(self.context).sample(count, width)
        if self.covariance is not None:
            x = x @ self.covariance
        return self.project(x)


def _freeze_emission(graph, rng):
    from functools import cache
    from types import SimpleNamespace

    for j, node in enumerate(graph.nodes_):
        if not graph.should_compute_[j]:
            continue
        if not node.fitted or node.config.add_gaussian_noise:
            raise RuntimeError("unsupported graph continuation")
        # Cache on the node only. Sharing this cache with another node would
        # tie their weight vectors and importance factors.
        node.random_weights_ = SimpleNamespace(sample=cache(node.random_weights_.sample))
        node.sampler = SimpleNamespace(numerical=cache(node.sampler.numerical))
        if not graph.dag[j]:
            # Delay construction until that root is reached in topological order.
            node.random_points_ = _LazyRoot(node.random_points_, rng)


class _LazyRoot:
    def __init__(self, source, rng):
        self.rng = rng
        self.source = source
        self.root = None

    def sample(self, count, width):
        if self.root is None:
            self.root = _Root(self.source, self.rng)
        return self.root.sample(count, width)


@contextmanager
def _capture(*, independent, optimized, rng, inspect_target=None):
    """Bound even the source's internal topology rejection loop and count it.

    These bindings live only in the single-caller CPU worker while sampling.
    The verified source and its on-disk files are never changed.
    """
    from contextlib import ExitStack
    from types import SimpleNamespace
    from unittest.mock import patch

    from tabicl.prior.graph_lib import (
        _converter,
        _dataset,
        _function,
        _multi_function,
        _node_function,
    )

    from .categorical import inspect_at_source, specialize
    from .kernels import (
        aggregate,
        evaluate_disc,
        evaluate_em,
        evaluate_neighbor,
        evaluate_tree,
        quadratic,
    )

    state = SimpleNamespace(graph=None, disjoint=0, inspecting=False)
    overlap = _dataset.check_x_y_ancestors_overlap
    create = _dataset.RandomGraphFunction
    transform = _node_function.RandomNodeFunction._transform

    def checked(node, inputs, n):
        if state.inspecting:
            return inspect_at_source(transform, inspect_target, node, inputs, n)
        return transform(node, inputs, n)

    def check(*args):
        ok = overlap(*args)
        if not ok:
            state.disjoint += 1
            if state.disjoint >= 128:
                raise Refused("128 disjoint graph proposals")
        return ok

    def capture(*args, **kwargs):
        graph = state.graph = create(*args, **kwargs)

        def call(n):
            if independent and graph.fitted:
                _freeze_emission(graph, rng)
            state.inspecting = (not independent or graph.fitted) and inspect_target is not None
            try:
                return graph(n)
            finally:
                state.inspecting = False

        return call

    with ExitStack() as stack:
        stack.enter_context(patch.object(_dataset, "check_x_y_ancestors_overlap", check))
        stack.enter_context(patch.object(_dataset, "RandomGraphFunction", capture))
        if inspect_target is not None:
            stack.enter_context(
                patch.object(_node_function.RandomNodeFunction, "_transform", checked)
            )
        if optimized:
            specialize(stack, rng)
            quad = _function.RandomQuadraticFunction
            stack.enter_context(patch.object(quad, "_transform", quadratic(quad._transform)))
            stack.enter_context(
                patch.object(
                    _multi_function.RandomAggregationMultiFunction, "_transform", aggregate
                )
            )
            stack.enter_context(
                patch.object(
                    _converter.CategoricalNeighborDiscretizer, "_transform", evaluate_neighbor
                )
            )
            stack.enter_context(
                patch.object(_function.RandomTreeFunction, "_transform", evaluate_tree)
            )
            stack.enter_context(
                patch.object(_function.RandomDiscretizationFunction, "_transform", evaluate_disc)
            )
            stack.enter_context(
                patch.object(_function.RandomEMAssignmentFunction, "_transform", evaluate_em)
            )
        yield state


def _properties(request, n):
    from tabicl.prior.graph_lib._base import DatasetProperties, FeatureSpec

    fields = {f"x{i}": FeatureSpec(group="x", cat_size=k) for i, k in enumerate(request.levels)}
    fields["y"] = FeatureSpec(group="y", cat_size=request.classes)
    c = min(request.context, 3 * n // 4)
    return DatasetProperties(n_train=c, n_test=n - c, feature_specs=fields)


def _source(request):
    from tabicl.prior.graph_lib._base import Context
    from tabicl.prior.graph_lib._config import PriorConfig
    from tabicl.prior.graph_lib._dataset import RandomDataset

    config = PriorConfig(
        fct_types=request.mechanism,
        filter_unpredictable_graphs=True,
        ensure_iid=request.independent,
    )
    return RandomDataset(Context(config=config, device="cpu"))


def draw(request, *, screen=None, inspect_target=None, optimized=True, stats=None):
    """Emit one table, releasing the graph before the caller resumes."""
    with fitted(request, inspect_target=inspect_target, optimized=optimized) as emit:
        return emit(screen=screen, stats=stats)


@contextmanager
def fitted(request, *, inspect_target=None, optimized=True):
    """Hold a single graph in a dedicated worker, never repeating its RNG stream.

    Only independent emissions can share a fit. The early target check applies
    during the initial upstream sample. Each draw must pass its own screen.
    A failed attempt consumes a draw and invalidates the generator.
    """
    if type(request) is not Request:
        raise TypeError("expected graph request")
    remaining = 4 if request.independent else 1
    closed = False

    def emit(*, screen=None, stats=None):
        nonlocal remaining, closed
        if closed:
            raise RuntimeError("graph closed")
        if not remaining:
            raise ValueError("graph draw limit reached")
        remaining -= 1
        closed = True
        table = _emit(request, state, screen, stats)
        closed = False
        return table

    with (
        seeded(request.seed) as rng,
        _capture(
            independent=request.independent,
            optimized=optimized,
            inspect_target=inspect_target,
            rng=rng,
        ) as state,
    ):
        try:
            yield emit
        finally:
            closed = True


def _emit(request, state, screen, stats):
    width = len(request.levels)
    x = np.empty((request.rows, width), dtype=np.float32)
    y = np.empty(request.rows, dtype=np.int64 if request.classes else np.float32)
    start = 0
    for n in request.slabs():
        if state.graph is None:
            try:
                data = _source(request).sample(_properties(request, n)).tensors
            finally:
                if stats is not None:
                    stats["disjoint"] = state.disjoint
        else:
            data = state.graph(n)
        block = slice(start, start + n)
        for i in range(width):
            x[block, i] = data[f"x{i}"].reshape(n).numpy()
        target = data["y"].reshape(n).numpy()
        if not np.isfinite(target).all():
            raise Refused(f"nonfinite graph rows {start}..{start + n - 1}")
        if request.classes and (
            target.min() < 0
            or target.max() >= request.classes
            or not np.array_equal(target, np.floor(target))
        ):
            raise Refused("invalid target codes")
        y[block] = target
        del data
        if not np.isfinite(x[block]).all() or not np.isfinite(y[block]).all():
            raise Refused(f"nonfinite graph rows {start}..{start + n - 1}")
        if start == 0 and screen is not None:
            m = request.fit_rows
            screen(x[:m], y[:m])
        start += n
    return Draw(x, y, request.levels, len(state.graph.dag), state.disjoint)
