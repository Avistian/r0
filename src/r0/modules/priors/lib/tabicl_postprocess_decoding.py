"""Bounded replay decoder for constant-feature removal and split repair."""

from dataclasses import fields
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.tabicl_postprocess import (
    TabICLPostprocessOptions,
    TabICLPostprocessRecord,
    Targets,
    sample_tabicl_postprocess,
)

_DEFAULT = CausalLimits()


def tabicl_postprocess_from_dict(
    data: dict[str, Any],
    inputs: NDArray[np.float64],
    targets: Targets,
    *,
    limits: CausalLimits = _DEFAULT,
) -> TabICLPostprocessRecord:
    admit_function_metadata(data, limits)
    values = gp_fields(data, TabICLPostprocessRecord)
    raw_options = values["options"]
    if (
        type(raw_options) is dict
        and cast(dict[str, Any], raw_options).get("version")
        == "tabicl-postprocess-options-context-v2"
    ):
        settings = gp_fields(
            {**raw_options, "version": "tabicl-postprocess-options-v1"}, TabICLPostprocessOptions
        )
        settings["version"] = "tabicl-postprocess-options-context-v2"
    else:
        settings = gp_fields(raw_options, TabICLPostprocessOptions)
    cap = CausalLimits(**gp_fields(settings["limits"], CausalLimits))
    if any(getattr(cap, f.name) > getattr(limits, f.name) for f in fields(limits)):
        raise ValueError("postprocess declared limits exceed caller cap")
    settings["limits"] = cap
    settings["raw_limits"] = RawDrawLimits(**gp_fields(settings["raw_limits"], RawDrawLimits))
    options = TabICLPostprocessOptions(**settings)
    initial = GeneratorSnapshot(**gp_fields(values["initial"], GeneratorSnapshot))
    result = sample_tabicl_postprocess(
        inputs, targets, options, rng=initial.restore(byte_limit=options.raw_limits.state_bytes)
    )
    if not construction_matches(result, data):
        raise ValueError("postprocess archive differs from replay")
    return result
