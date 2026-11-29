"""Bounded optional-filter decoding without importing or fitting sklearn."""

from dataclasses import fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array
from r0.modules.priors.lib.fitted_tree_records import FittedSplitTable
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.tabicl_filter import (
    TabICLFilterOptions,
    TabICLFilterRecord,
    TabICLFilterStatistics,
)
from r0.modules.priors.lib.tabicl_filter_backend import TabICLFilterForest
from r0.modules.priors.lib.tabicl_postprocess import Targets

_DEFAULT = CausalLimits()


def tabicl_filter_from_dict(
    data: dict[str, Any],
    inputs: NDArray[np.float64],
    targets: Targets,
    *,
    limits: CausalLimits = _DEFAULT,
) -> TabICLFilterRecord:
    admit_function_metadata(data, limits)
    values = gp_fields(data, TabICLFilterRecord)
    settings = gp_fields(values["options"], TabICLFilterOptions)
    cap = CausalLimits(**gp_fields(settings["limits"], CausalLimits))
    if any(getattr(cap, f.name) > getattr(limits, f.name) for f in fields(limits)):
        raise ValueError("filter declared limits exceed caller cap")
    settings["limits"] = cap
    values["options"] = TabICLFilterOptions(**settings)
    if values["forest"] is not None:
        forest = gp_fields(values["forest"], TabICLFilterForest)
        trees: list[FittedSplitTable] = []
        for raw in fitted_array(forest["trees"], 25):
            tree = gp_fields(raw, FittedSplitTable)
            for name in ("features", "thresholds", "left", "right"):
                tree[name] = fitted_array(tree[name], 127)
            tree["values"] = tuple(
                fitted_array(row, cap.node_channels) for row in fitted_array(tree["values"], 127)
            )
            trees.append(FittedSplitTable(**tree))
        forest["trees"] = tuple(trees)
        forest["seeds"] = fitted_array(forest["seeds"], 25)
        forest["bootstrap_rows"] = tuple(
            fitted_array(row, len(inputs)) for row in fitted_array(forest["bootstrap_rows"], 25)
        )
        forest["oob"] = tuple(
            fitted_array(row, cap.node_channels) for row in fitted_array(forest["oob"], len(inputs))
        )
        values["forest"] = TabICLFilterForest(**forest)
    if values["statistics"] is not None:
        stats = gp_fields(values["statistics"], TabICLFilterStatistics)
        stats["valid_rows"] = fitted_array(stats["valid_rows"], len(inputs))
        values["statistics"] = TabICLFilterStatistics(**stats)
    result = TabICLFilterRecord(**values)
    result.validate_replay(inputs, targets)
    return result
