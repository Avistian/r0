"""Replay conversion archives against externally retained source table values."""

from dataclasses import fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_tree_decoding import fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_conversion_record import (
    SampledTabICLConversion,
    sample_tabicl_conversion,
)

_DEFAULT = CausalLimits()


def tabicl_conversion_from_dict(
    data: dict[str, Any],
    inputs: NDArray[np.float64],
    scores: NDArray[np.float64],
    *,
    limits: CausalLimits = _DEFAULT,
) -> SampledTabICLConversion:
    admit_function_metadata(data, limits)
    try:
        raw = fitted_object(data, SampledTabICLConversion)
        options = fitted_object(raw["options"], TabICLConversionOptions)
        declared = CausalLimits(**fitted_object(options["limits"], CausalLimits))
        if any(getattr(declared, f.name) > getattr(limits, f.name) for f in fields(limits)):
            raise ValueError("TabICL conversion declared limits exceed caller limits")
        options["limits"] = declared
        options["raw_limits"] = RawDrawLimits(**fitted_object(options["raw_limits"], RawDrawLimits))
        request = TabICLConversionOptions(**options)
        initial = GeneratorSnapshot(**fitted_object(raw["initial"], GeneratorSnapshot))
        result = sample_tabicl_conversion(
            inputs,
            scores,
            request,
            rng=initial.restore(byte_limit=request.raw_limits.state_bytes),
        )
        if not construction_matches(result, data):
            raise ValueError("TabICL conversion archive differs from complete replay")
        return result
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed TabICL conversion archive") from error
