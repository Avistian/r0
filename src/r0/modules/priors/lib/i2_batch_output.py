"""Frozen first-population custody and explicitly continued I2 task output."""

from dataclasses import asdict, replace
from typing import Any

import torch

from r0.modules.priors.lib.batch_continuation import append_batch_pass
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.geometry_parent_request import GeometryParentRequest
from r0.modules.priors.lib.geometry_pipeline_request import GeometryPipelineRequest
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_batch_frozen import frozen_batch_from_dict
from r0.modules.priors.lib.i2_batch_geometry import I2BatchGeometryRequest, SampledI2BatchGeometry
from r0.modules.priors.lib.i2_geometry import plan_i2_geometry_tail
from r0.modules.priors.lib.i2_geometry_output import i2_geometry_request_from_dict
from r0.modules.priors.lib.i2_graph_proposal_decoding import i2_graph_proposals_from_dict
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.task_output import complete_task

_LIMITS = CausalLimits()


def i2_batch_request_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> I2BatchGeometryRequest:
    admit_function_metadata(data, limits)
    fields = gp_fields(data, I2BatchGeometryRequest)
    if type(fields["later_rows"]) not in (tuple, list):
        raise ValueError("I2 later rows must be an explicit bounded sequence")
    return I2BatchGeometryRequest(
        i2_geometry_request_from_dict(fields["source"], limits=limits),
        tuple(fields["later_rows"]),
        fields["version"],
    )


def i2_batch_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> SampledI2BatchGeometry:
    admit_function_metadata(data, limits)
    try:
        fields = gp_fields(data, SampledI2BatchGeometry)
        if fields["version"] != "sampled-i2-actual-batch-v1":
            raise ValueError("unsupported I2 actual-batch envelope version")
        request = i2_batch_request_from_dict(fields["request"], limits=limits)
        proposals = i2_graph_proposals_from_dict(fields["proposals"], limits=request.limits)
        if type(fields["initial"]) not in (tuple, list) or len(fields["initial"]) != 4:
            raise ValueError("I2 batch requires four initial streams")
        initial = tuple(
            GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)) for s in fields["initial"]
        )
        if proposals.request != request.source.proposals or proposals.initial != initial[:2]:
            raise ValueError("I2 batch proposal identity differs")
        if any(
            type(fields[k]) is not int or not 0 <= fields[k] < 2**63 for k in ("seed", "task_id")
        ):
            raise ValueError("I2 batch requires exact seed/task identity")
        first = None
        continuation = None
        if proposals.accepted:
            _, _, graph_request, plan, registry, named_final, pipelines = plan_i2_geometry_tail(
                request.source, proposals, initial
            )
            graph_request = replace(graph_request, noise=(), authored_pipelines=())
            geometry = request.source.geometry
            assert isinstance(geometry, GeometryPipelineRequest | GeometryParentRequest)
            assert geometry.pipeline_prior is not None
            first = frozen_batch_from_dict(
                fields["first"],
                request=graph_request,
                plan=plan,
                pipelines=pipelines,
                registry=registry,
                prior=geometry.pipeline_prior,
                composition=geometry.composition
                if isinstance(geometry, GeometryParentRequest)
                else None,
                initial=(*proposals.final, *initial[2:]),
                named_final=named_final,
            )
            # Later passes deliberately draw fresh root populations/parameters while
            # retaining descendant fits. This is the existing continuation law.
            for rows in request.later_rows:
                continuation = append_batch_pass(
                    first, continuation.passes if continuation else (), rows
                )
        result = SampledI2BatchGeometry(
            request,
            proposals,
            first,
            continuation,
            initial,
            fields["seed"],
            fields["task_id"],
            fields["version"],
        )
        function_record_cost(result, request.limits)
        if not construction_matches(result, data):
            raise ValueError("I2 actual-batch archive differs from frozen reconstruction")
        return result
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed I2 actual-batch archive") from error


def generate_i2_batch(
    recipe: SampledI2BatchGeometry, *, seed: int, task_id: int, device: str = "cpu"
):
    if (
        device != "cpu"
        or any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id))
        or (seed, task_id) != (recipe.seed, recipe.task_id)
    ):
        raise ValueError("I2 actual-batch emission requires its exact identity and CPU")
    recipe.validate_custody()
    if not recipe.accepted:
        from r0.modules.priors.lib.i2_exhaustion import I2ProposalExhaustedError

        raise I2ProposalExhaustedError(recipe, seed=seed, task_id=task_id)
    return complete_task(
        recipe.task,
        asdict(recipe),
        {
            "family": "i2_actual_batch",
            "version": recipe.version,
            "lifecycle": "actual-first-population-and-retained-fit-later-passes",
            "proposal_count": len(recipe.proposals.proposals),
            "later_rows": recipe.request.later_rows,
            "qualification": (
                "Shared I2 proposal scope; numeric actual-population calibration; "
                "not complete source/checkpoint prior"
            ),
        },
        torch.tensor(recipe.inputs, dtype=torch.float64),
        torch.tensor(recipe.scores, dtype=torch.float64),
        seed=seed,
        task_id=task_id,
        rng=lambda *keys: functional_rng(seed, task_id, "i2-actual-batch-task-v1", *keys),
    )
