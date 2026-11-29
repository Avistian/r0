"""Explicit draw ownership for finite-table TabICL conversion."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.tabicl_conversion_math import (
    balanced_binary,
    boundary_labels,
    permute_occupied_classes,
    source_outlier_clamp,
    source_standardize,
)
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions


def sample_tabicl_class_count(
    maximum: int, rng: np.random.Generator, capture: RawDrawLedger
) -> int:
    """Table-owned class choice; call before sampling the source mechanism."""
    if type(maximum) is not int or not 2 <= maximum <= 1024:
        raise ValueError("TabICL maximum class count must be between 2 and 1024")
    choice = capture.draw(
        rng, owner=("tabicl-class-count",), role="mixture", distribution="random", shape=()
    )
    if float(choice) > 0.5:
        return 2 + int(
            capture.draw(
                rng,
                owner=("tabicl-class-count",),
                role="uniform-classes",
                distribution="integers",
                shape=(),
                parameters=(("high", maximum - 1),),
            )
        )
    return 2


def admit_conversion_inputs(
    inputs: NDArray[np.float64], scores: NDArray[np.float64], options: TabICLConversionOptions
) -> tuple[int, int]:
    if (
        type(options) is not TabICLConversionOptions
        or type(inputs) is not np.ndarray
        or type(scores) is not np.ndarray
        or inputs.dtype != np.float64
        or scores.dtype != np.float64
        or inputs.ndim != 2
        or scores.shape != (inputs.shape[0], 1)
        or inputs.shape[0] < 1
        or not 1 <= inputs.shape[1] <= options.max_features
    ):
        raise ValueError("TabICL conversion requires finite float64 features and scalar scores")
    rows, width = inputs.shape
    if 128 * rows * (options.max_features + 1) > options.limits.working_bytes:
        raise ValueError("TabICL conversion working limit exceeded")

    if not np.isfinite(inputs).all() or not np.isfinite(scores).all():
        raise ValueError("TabICL conversion requires finite arrays")
    return rows, width


def realize_tabicl_conversion(
    inputs: NDArray[np.float64],
    scores: NDArray[np.float64],
    options: TabICLConversionOptions,
    rng: np.random.Generator,
    capture: RawDrawLedger,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | NDArray[np.int64]]:
    """Finite-input float64 adaptation; rejects caps without changing sampled laws."""
    rows, width = admit_conversion_inputs(inputs, scores, options)

    def draw(
        role: str,
        law: str = "random",
        shape: tuple[int, ...] = (),
        parameters: tuple[tuple[str, Any], ...] = (),
    ) -> NDArray[Any]:
        return capture.draw(
            rng,
            owner=("tabicl-conversion",),
            role=role,
            distribution=law,
            shape=shape,
            parameters=parameters,
        )

    def permute(labels: NDArray[np.int64], role: str) -> NDArray[np.int64]:
        count = len(np.unique(labels))
        if count <= 1:
            return labels.copy()
        permutation = draw(role, "permutation", (count,), (("count", count),)).astype(np.int64)
        return permute_occupied_classes(labels, permutation)

    def assign(
        values: NDArray[np.float64], classes: int, mode: str, ordered: float, role: str
    ) -> NDArray[np.int64]:
        if classes > options.category_limit:
            raise ValueError("TabICL sampled category count exceeds operational limit")
        if mode == "rank":
            indices = draw(
                role + "-boundary-rows", "integers", (classes - 1,), (("high", rows),)
            ).astype(np.int64)
            boundaries = values[indices]
        else:
            boundaries = draw(role + "-boundaries", "normal", (classes - 1,))
        labels = boundary_labels(values, boundaries)
        if float(draw(role + "-unordered")) > ordered:
            labels = permute(labels, role + "-permutation")
        if float(draw(role + "-reverse")) > 0.5:
            labels = classes - 1 - labels
        return labels

    features = inputs.copy()
    if float(draw("categorical-table")) < options.cat_prob:
        probability = float(draw("categorical-probability"))
        for column in range(width):
            role = f"feature-{column}"
            if float(draw(role + "-categorical")) < probability:
                raw_count = (
                    float(
                        draw(
                            role + "-category-count", "gamma", parameters=(("concentration", 1.0),)
                        )
                    )
                    * 10
                )
                if not np.isfinite(raw_count):
                    raise ValueError("nonfinite TabICL category count")
                count = max(round(raw_count), 2)
                if options.max_categories is not None:
                    count = min(count, options.max_categories)
                features[:, column] = assign(features[:, column], count, "rank", 0.3, role)
    features = source_standardize(source_outlier_clamp(features))
    if options.permute_features:
        order = draw("feature-permutation", "permutation", (width,), (("count", width),))
        features = features[:, order.astype(np.int64)]
    if options.scale_by_max_features:
        features *= options.max_features / width
    if width < options.max_features:
        features = np.pad(features, ((0, 0), (0, options.max_features - width)))
    normalized = source_standardize(source_outlier_clamp(scores))[:, 0]
    if options.classes == 0:
        return features, normalized
    labels = (
        balanced_binary(normalized)
        if options.balanced and options.classes == 2
        else assign(
            normalized,
            options.classes,
            options.multiclass_type,
            options.multiclass_ordered_prob,
            "target",
        )
    )
    if options.permute_labels:
        labels = permute(labels, "target-final-permutation")
    return features, labels
