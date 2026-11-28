"""Source-shaped standalone trees with explicit batch-dependent classification."""

from dataclasses import dataclass

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_tree_plan import FittedTreePlan
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.representatives import record_fingerprint


def tabforest_stream(seed: int, task_id: int, role: str) -> np.random.Generator:
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("TabForest identities must be exact nonnegative integers below 2**63")
    return np.random.default_rng(
        int(record_fingerprint(("tabforest-r0-streams-v1", seed, task_id, role)), 16)
    )


@dataclass(frozen=True, slots=True)
class TabForestRecipe:
    rows: int = 10000
    context_rows: int = 5000
    min_features: int = 3
    max_features: int = 100
    max_classes: int = 10
    min_depth: int = 1
    max_depth: int = 25
    base_size: int = 1000
    categorical_x: bool = True
    estimators: int = 1
    split: int = 0
    limits: CausalLimits = CausalLimits()
    version: str = "tabforest-batch-request-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "tabforest-batch-request-r0-v1"
            or type(self.categorical_x) is not bool
            or type(self.limits) is not CausalLimits
            or any(
                type(v) is not int
                for v in (
                    self.rows,
                    self.context_rows,
                    self.min_features,
                    self.max_features,
                    self.max_classes,
                    self.min_depth,
                    self.max_depth,
                    self.base_size,
                    self.estimators,
                    self.split,
                )
            )
            or not 16 <= self.rows <= 20000
            or not 1 <= self.context_rows < self.rows
            or not 1 <= self.min_features <= self.max_features <= 256
            or not 3 <= self.max_classes <= 101
            or not 1 <= self.min_depth <= self.max_depth <= 25
            or not 32 <= self.base_size <= 10000
            or not 1 <= self.estimators <= 32
            or not 0 <= self.split < 2**63
        ):
            raise ValueError("invalid TabForest request bounds")
        self.admit()

    @property
    def task(self) -> LinearRecipe:
        raise ValueError("TabForest task dimensions require a realized source identity")

    def fit_plan(self, features: int, depth: int) -> FittedTreePlan:
        return FittedTreePlan(
            version="tabforest-sqrt-fitted-tree-plan-v1",
            input_width=features,
            rows=self.base_size,
            depth=depth,
            estimators=self.estimators,
            splitter="best",
        )

    def admit(self, limits: CausalLimits | None = None) -> dict[str, int]:
        limits = self.limits if limits is None else limits
        if type(limits) is not CausalLimits:
            raise ValueError("TabForest admission requires caller-owned CausalLimits")
        try:
            return self._admit(limits)
        except ValueError as error:
            raise GenerationResourceError(str(error)) from error

    def _admit(self, limits: CausalLimits) -> dict[str, int]:
        features = self.max_features - int(self.min_features != self.max_features)
        depth = self.max_depth - int(self.min_depth != self.max_depth)
        plan = self.fit_plan(features, depth)
        plan.admit(limits)
        return limits.admit_dimensions(
            (features, 1),
            ((), ()),
            rows=self.rows,
            calibration_rows=self.base_size,
            features=features,
            outputs=1,
            extra_parameters=5 * plan.nodes_per_tree_bound
            + 4 * self.base_size * (features + 1)
            + (features + 1) * (min(1000, self.rows) + 1024),
            extra_working_channels=4 * features,
        )


@dataclass(frozen=True, slots=True)
class TabForestShape:
    classes: int
    depth: int
    features: int
    categorical_fraction: float
    cardinalities: tuple[int, ...]


def sample_tabforest_shape(request: TabForestRecipe, rng: np.random.Generator) -> TabForestShape:
    classes = int(rng.integers(2, request.max_classes))
    fraction = float(rng.uniform()) if request.categorical_x else 0.0
    depth = (
        request.min_depth
        if request.min_depth == request.max_depth
        else int(rng.integers(request.min_depth, request.max_depth))
    )
    features = (
        request.min_features
        if request.min_features == request.max_features
        else int(rng.integers(request.min_features, request.max_features))
    )
    count = int(fraction * (features + 1))
    cardinalities = tuple(int(rng.geometric(0.5)) + 1 for _ in range(count))
    if any(c > 1024 for c in cardinalities):
        raise GenerationResourceError(
            "TabForest geometric cardinality exceeds 1024; not clipped or retried"
        )
    return TabForestShape(classes, depth, features, fraction, cardinalities)
