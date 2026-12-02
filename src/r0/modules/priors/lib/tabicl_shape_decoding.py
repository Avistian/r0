"""Strict bounded decoding of source shape outcomes and addressed stream custody."""

from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing, TabICLTaskAddress
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_shape_records import (
    TabICLFeatureShape,
    TabICLSequenceShape,
    TabICLShapeRecord,
)

_DEFAULT = CausalLimits()


def tabicl_shape_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLShapeRecord:
    admit_function_metadata(data, limits)
    try:
        values = gp_fields(data, TabICLShapeRecord)
        options = gp_fields(
            values["options"],
            TabICLShapeOptions,
            versions=("tabicl-9530bd6-shape-options-v1", "tabicl-9530bd6-shape-large-rows-v1"),
        )
        options["raw_limits"] = RawDrawLimits(**gp_fields(options["raw_limits"], RawDrawLimits))
        values["options"] = TabICLShapeOptions(**options)
        address = gp_fields(values["address"], TabICLTaskAddress)
        address["policy"] = TabICLAddressing(**gp_fields(address["policy"], TabICLAddressing))
        values["address"] = TabICLTaskAddress(**address)
        for key, kind, count in (
            ("sequence", TabICLSequenceShape, 4),
            ("subgroup", TabICLFeatureShape, 1),
        ):
            record = gp_fields(values[key], kind)
            for name in ("initial", "final"):
                record[name] = GeneratorSnapshot(**gp_fields(record[name], GeneratorSnapshot))
            record["raw"] = tuple(
                decode_fitted_raw_draw(r) for r in fitted_array(record["raw"], count)
            )
            values[key] = kind(**record)
        return TabICLShapeRecord(**values)
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed TabICL shape archive") from error
