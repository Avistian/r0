"""Identity-bound tree fits and batch maps; validation never fits an estimator."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.priors.lib.batch_quantile_buckets import (
    BatchQuantileBuckets,
    fit_batch_quantile_buckets,
)
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.fitted_tree_evaluation import evaluate_fitted_tree
from r0.modules.priors.lib.fitted_tree_fitting import FittedTreeRealization, fit_fitted_tree
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.tabforest_recipe import (
    TabForestRecipe,
    TabForestShape,
    sample_tabforest_shape,
    tabforest_stream,
)


@dataclass(frozen=True, slots=True)
class RealizedTabForestRecipe:
    request: TabForestRecipe
    shape: TabForestShape
    fit: FittedTreeRealization
    columns: tuple[int, ...]
    feature_maps: tuple[BatchQuantileBuckets, ...]
    target_map: BatchQuantileBuckets
    seed: int
    task_id: int
    version: str = "tabforest-batch-realized-r0-v1"

    @property
    def task(self) -> LinearRecipe:
        return LinearRecipe(
            rows=self.request.rows,
            context_rows=self.request.context_rows,
            features=self.shape.features,
            signal_features=self.shape.features,
            active_features=self.shape.features,
            split=self.request.split,
            classes=self.shape.classes,
            task_type="binary" if self.shape.classes == 2 else "multiclass",
        )

    def __post_init__(self) -> None:
        if (
            self.version != "tabforest-batch-realized-r0-v1"
            or type(self.request) is not TabForestRecipe
            or type(self.shape) is not TabForestShape
            or type(self.fit) is not FittedTreeRealization
            or type(self.columns) is not tuple
            or any(type(c) is not int for c in self.columns)
            or type(self.feature_maps) is not tuple
            or any(type(m) is not BatchQuantileBuckets for m in self.feature_maps)
            or type(self.target_map) is not BatchQuantileBuckets
        ):
            raise ValueError("invalid realized TabForest record")
        self.request.admit()
        expected = sample_tabforest_shape(
            self.request, tabforest_stream(self.seed, self.task_id, "shape")
        )
        if not exact_frozen_equal(self.shape, expected) or not exact_frozen_equal(
            self.fit.plan, self.request.fit_plan(expected.features, expected.depth)
        ):
            raise ValueError("TabForest shape or fitting plan differs from source identity")
        self.fit.__post_init__()
        for role, initial in zip(
            ("fit-input", "fit-target", "backend"), self.fit.initial_rng, strict=True
        ):
            if initial != snapshot_generator(tabforest_stream(self.seed, self.task_id, role)):
                raise ValueError("TabForest fit stream differs from source identity")
        if self.fit.input_law != "iid-standard-normal":
            raise ValueError("TabForest fitting inputs must be independent Gaussian rows")
        expected_columns = tuple(
            int(c)
            for c in tabforest_stream(self.seed, self.task_id, "columns").choice(
                expected.features, size=len(expected.cardinalities), replace=False
            )
        )
        if self.columns != expected_columns or len(self.feature_maps) != len(self.columns):
            raise ValueError("TabForest categorical column selection differs")
        inputs = tabforest_inputs(self)
        for column, classes, mapping in zip(
            self.columns, expected.cardinalities, self.feature_maps, strict=True
        ):
            validate_batch_map(
                mapping,
                inputs[:, column],
                classes,
                self.seed,
                self.task_id,
                f"feature-cuts-{column}",
            )
            inputs[:, column] = mapping.apply(inputs[:, column])
        scores = evaluate_fitted_tree(
            self.fit.function, torch.tensor(inputs, dtype=torch.float64)
        ).numpy()[:, 0]
        validate_batch_map(
            self.target_map, scores, expected.classes, self.seed, self.task_id, "target-cuts"
        )


def tabforest_inputs(recipe: RealizedTabForestRecipe) -> NDArray[np.float64]:
    return tabforest_stream(recipe.seed, recipe.task_id, "fresh-input").normal(
        size=(recipe.request.rows, recipe.shape.features)
    )


def validate_batch_map(
    mapping: BatchQuantileBuckets,
    values: NDArray[np.float64],
    classes: int,
    seed: int,
    task_id: int,
    role: str,
) -> None:
    # Verify retained interpolation knots against the deterministic batch without
    # constructing/fitting sklearn, and bind bucket randomness to the source ID.
    references = np.linspace(0, 1, min(1000, len(values)))
    knots = np.maximum.accumulate(np.nanpercentile(values, references * 100))
    if (
        mapping.rows != len(values)
        or len(mapping.cuts) != classes
        or mapping.calibration_sha256
        != hashlib.sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()
        or not np.array_equal(np.asarray(mapping.quantiles), knots)
        or mapping.initial_rng != snapshot_generator(tabforest_stream(seed, task_id, role))
    ):
        raise ValueError("TabForest batch map differs from retained population or identity")
    mapping.__post_init__()


def realize_tabforest(
    request: TabForestRecipe, *, seed: int, task_id: int
) -> RealizedTabForestRecipe:
    request.admit()
    shape = sample_tabforest_shape(request, tabforest_stream(seed, task_id, "shape"))
    fit = fit_fitted_tree(
        request.fit_plan(shape.features, shape.depth),
        input_rng=tabforest_stream(seed, task_id, "fit-input"),
        target_rng=tabforest_stream(seed, task_id, "fit-target"),
        backend_rng=tabforest_stream(seed, task_id, "backend"),
        limits=request.limits,
    )
    inputs = tabforest_stream(seed, task_id, "fresh-input").normal(
        size=(request.rows, shape.features)
    )
    columns = tuple(
        int(c)
        for c in tabforest_stream(seed, task_id, "columns").choice(
            shape.features, size=len(shape.cardinalities), replace=False
        )
    )
    maps: list[BatchQuantileBuckets] = []
    for column, classes in zip(columns, shape.cardinalities, strict=True):
        mapping = fit_batch_quantile_buckets(
            inputs[:, column],
            classes=classes,
            rng=tabforest_stream(seed, task_id, f"feature-cuts-{column}"),
        )
        maps.append(mapping)
        inputs[:, column] = mapping.apply(inputs[:, column])
    scores = evaluate_fitted_tree(fit.function, torch.tensor(inputs, dtype=torch.float64)).numpy()[
        :, 0
    ]
    target_map = fit_batch_quantile_buckets(
        scores, classes=shape.classes, rng=tabforest_stream(seed, task_id, "target-cuts")
    )
    return RealizedTabForestRecipe(
        request, shape, fit, columns, tuple(maps), target_map, seed, task_id
    )
