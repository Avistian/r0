"""Frozen typed I2 reconstruction and identity-bound category emission."""

import json
from dataclasses import asdict, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_graph_decoding import converted_request_from_dict
from r0.modules.priors.lib.converted_graph_materialization import materialize_converted_tail
from r0.modules.priors.lib.converted_output import generate_converted
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_converted_frozen import FrozenConvertedFunctions
from r0.modules.priors.lib.i2_converted_geometry import (
    I2ConvertedGeometryRequest,
    SampledI2ConvertedGeometry,
    converted_i2_tail,
)
from r0.modules.priors.lib.i2_graph_proposal_decoding import (
    i2_graph_proposal_request_from_dict,
    i2_graph_proposals_from_dict,
)
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches

_LIMITS = CausalLimits()


def i2_converted_request_from_dict(data: dict[str, Any], *, limits: CausalLimits = _LIMITS):
    admit_function_metadata(data, limits)
    f = gp_fields(data, I2ConvertedGeometryRequest)
    return I2ConvertedGeometryRequest(
        i2_graph_proposal_request_from_dict(f["proposals"], limits=limits),
        converted_request_from_dict(f["geometry"], limits=limits),
        f["version"],
    )


def i2_converted_from_dict(data: dict[str, Any], *, limits: CausalLimits = _LIMITS):
    admit_function_metadata(data, limits)
    try:
        f = gp_fields(data, SampledI2ConvertedGeometry)
        if f["version"] != "sampled-i2-converted-geometry-v1":
            raise ValueError("unsupported typed I2 envelope version")
        request = i2_converted_request_from_dict(f["request"], limits=limits)
        proposals = i2_graph_proposals_from_dict(f["proposals"], limits=request.limits)
        if type(f["initial"]) not in (tuple, list) or len(f["initial"]) != 4:
            raise ValueError("typed I2 requires four initial streams")
        initial = tuple(GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)) for s in f["initial"])
        if proposals.request != request.proposals or proposals.initial != initial[:2]:
            raise ValueError("typed I2 proposal identity differs")
        if any(type(f[k]) is not int or not 0 <= f[k] < 2**63 for k in ("seed", "task_id")):
            raise ValueError("typed I2 requires exact task identity")
        final = (*proposals.final, *initial[2:])
        graph = None
        if proposals.accepted:
            converted, plan, registry, named_final = converted_i2_tail(request, proposals, initial)
            frozen = FrozenConvertedFunctions(f["graph"], converted, plan, registry)
            streams = {
                n: s.restore(byte_limit=request.proposals.raw_limits.state_bytes)
                for n, s in zip(
                    ("named", "raw", "calibration", "fit"), (named_final, *final[1:]), strict=True
                )
            }
            graph = materialize_converted_tail(
                converted, plan, registry, streams, final, frozen=frozen, enclosed=True
            )
            frozen.finish(graph, f["graph"])
            final = graph.final
        result = SampledI2ConvertedGeometry(
            request, proposals, graph, initial, final, f["seed"], f["task_id"], f["version"]
        )
        function_record_cost(result, request.limits)
        if not construction_matches(result, data):
            raise ValueError("typed I2 envelope differs from frozen reconstruction")
        return result
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed typed I2 envelope") from error


def generate_i2_converted(
    recipe: SampledI2ConvertedGeometry, *, seed: int, task_id: int, device: str = "cpu"
):
    if (
        device != "cpu"
        or any(type(v) is not int for v in (seed, task_id))
        or (seed, task_id) != (recipe.seed, recipe.task_id)
    ):
        raise ValueError("typed I2 emission requires exact seed/task identity and CPU")
    recipe.validate_custody()
    if recipe.graph is None:
        from r0.modules.priors.lib.i2_exhaustion import I2ProposalExhaustedError

        raise I2ProposalExhaustedError(recipe, seed=seed, task_id=task_id)
    task = generate_converted(recipe.graph.recipe, seed=seed, task_id=task_id, device=device)
    config = asdict(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    source = record_fingerprint((config, seed, task_id))
    return replace(
        task,
        source_task_id=source,
        episode_id=record_fingerprint((source, recipe.task.split, recipe.task.context_rows)),
        recipe_json=encode(record),
        mechanism_json=encode(
            {
                "version": recipe.version,
                "family": "i2_converted_geometry",
                "proposal_count": len(recipe.proposals.proposals),
                "qualification": (
                    "Shared proposal scope; authored typed converter calibration, "
                    "not complete source/checkpoint prior"
                ),
                "geometry": json.loads(task.mechanism_json),
            }
        ),
    )
