"""Oracle for tables beyond the pinned prior's original 4,096-row envelope.

Run the original sampler, observing its calls without replacing any algorithms.
Then replay those parameters in a separate traversal of the original fitted
nodes. The oracle never imports the candidate assembly, kernels or slab loop.
"""

import sys
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .graph import Refused, seeded


@dataclass
class _Projection:
    transform: object
    distribution: object = None
    covariance: object = None

    def rows(self, n, width):
        x = self.distribution.sample(n, width)
        if self.covariance is not None:
            x = x @ self.covariance.T
        return self.transform(x)


class _Trace:
    """Observe only the second pass (the pinned sampler's first emitted slab).

    The local names below belong to the SHA-checked upstream pin. Record the
    actual objects selected by that code, including the already drawn covariance
    and importance weights. Fail closed if its call structure changes.
    """

    def __init__(self):
        self.passes = 0
        self.roots = {}
        self.weights = {}
        self.effects = {}

    @contextmanager
    def observe(self):
        from tabicl.prior.graph_lib import _base, _function, _points, _weights
        from tabicl.prior.graph_lib._graph_function import RandomGraphFunction
        from tabicl.prior.graph_lib._node_function import RandomNodeFunction

        graph = RandomGraphFunction._transform.__code__
        node = RandomNodeFunction._transform.__code__
        root = _points.RandomPoints.sample.__code__
        projection = _function.RandomFunction.__init__.__code__
        covariance = _points.RandomCovariancePoints.sample.__code__
        weights = _weights.RandomWeights.sample.__code__
        importance = _base.GlobalSampler.numerical.__code__
        relevant = {projection, covariance, weights, importance, root}
        current = None

        def observe(frame, event, result):
            nonlocal current
            code = frame.f_code
            if event == "call" and code is graph:
                self.passes += 1
                self.model = frame.f_locals["self"]
            if self.passes != 2 or event != "return" or code not in relevant:
                return
            parent = frame.f_back
            if parent.f_code is node:
                owner = parent.f_locals["self"]
                if code is weights:
                    self.weights[owner] = result
                if code is importance and frame.f_locals["name"] == "node_importance":
                    self.effects[owner] = result
                if code is root:
                    if current.covariance is None:
                        data = frame.f_locals
                        current.distribution = data["base_points"](data["self"].context)
                    self.roots[owner] = current
                    current = None
            elif parent.f_code is root:
                data = frame.f_locals
                if code is projection:
                    current = _Projection(data["self"])
                elif code is covariance:
                    current.covariance = data["matrix"]
                    current.distribution = data["base_points"](data["self"].context)

        previous = sys.getprofile()
        try:
            sys.setprofile(observe)
            yield
        finally:
            sys.setprofile(previous)
        if self.passes != 2 or not self.roots:
            raise RuntimeError("expected a calibration pass and an observed emission")

    def traverse(self, size):
        """Evaluate in the pin's topological order, with fresh row noise."""
        model = self.model
        latent, observed = {}, {}
        for index, node in enumerate(model.nodes_):
            if not model.should_compute_[index]:
                continue
            if not node.fitted or node.config.add_gaussian_noise:
                raise RuntimeError("unexpected reference node state")
            values = [latent[k] for k in model.dag[index]]
            params = {}
            if not values:
                params["random_points_"] = SimpleNamespace(sample=self.roots[node].rows)
            if node.config.use_node_feature_importance:
                params["random_weights_"] = _Constant(self.weights[node])
            if node.config.use_node_importance:
                params["sampler"] = _Constant(self.effects[node])
            with patch.multiple(node, **params) if params else nullcontext():
                latent[index], output = node(values, size)
            observed.update(output)
        return observed


class _Constant:
    def __init__(self, value):
        self.value = value

    def sample(self, *args):
        return self.value

    def numerical(self, name, *args, **kwargs):
        if name != "node_importance":
            raise ValueError("unexpected numerical draw during replay")
        return self.value


def _arrays(data, q):
    x = np.column_stack([data[f"x{i}"].reshape(-1).numpy() for i in range(len(q.levels))])
    y = data["y"].reshape(-1).numpy()
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise Refused("nonfinite graph")
    return x.astype(np.float32, copy=False), y.astype(np.int64 if q.classes else np.float32)


def original(q):
    from tabicl.prior.graph_lib._base import Context, DatasetProperties, FeatureSpec
    from tabicl.prior.graph_lib._config import PriorConfig
    from tabicl.prior.graph_lib._dataset import RandomDataset

    with seeded(q.seed):
        specs = {f"x{i}": FeatureSpec(group="x", cat_size=k) for i, k in enumerate(q.levels)}
        specs["y"] = FeatureSpec(group="y", cat_size=q.classes)
        config = PriorConfig(
            ensure_iid=q.independent, filter_unpredictable_graphs=True, fct_types=q.mechanism
        )
        n = min(4096, q.rows)
        shape = DatasetProperties(n_train=n * 3 // 4, n_test=n - n * 3 // 4, feature_specs=specs)
        trace = _Trace()
        with trace.observe() if n < q.rows else nullcontext():
            dataset = RandomDataset(Context(config=config, device="cpu")).sample(shape)
        first_x, first_y = _arrays(dataset.tensors, q)
        if n == q.rows:
            return first_x, first_y
        x = np.empty((q.rows, len(q.levels)), np.float32)
        y = np.empty(q.rows, first_y.dtype)
        x[:n], y[:n] = first_x, first_y
        cursor = n
        while cursor < q.rows:
            stop = min(cursor + 4096, q.rows)
            x[cursor:stop], y[cursor:stop] = _arrays(trace.traverse(stop - cursor), q)
            cursor = stop
        return x, y
