"""Admit complete policy metadata before original fit or caller snapshot replay."""

import math
from typing import Any

from r0.modules.priors.lib.batch_graph_task import batch_graph_recipe_from_dict
from r0.modules.priors.lib.batch_intervention_decoding import admit_batch_intervention
from r0.modules.priors.lib.batch_policy_admission import admit_batch_policy_request
from r0.modules.priors.lib.batch_policy_records import (
    BatchInterventionPolicyRequest,
    BatchPolicyBounds,
    SampledBatchPolicy,
)
from r0.modules.priors.lib.batch_policy_sampling import sample_batch_intervention_policy
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.functional_causal_decoding import functional_array, functional_record
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_spec import RawDrawSpec
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.typed_batch_task import typed_batch_recipe_from_dict


def batch_policy_from_dict(data: Any, *, limits: CausalLimits):
    observation_metadata_cost(data, limits)
    try:
        raw = functional_record(data, SampledBatchPolicy)
        if raw["version"] != "sampled-batch-intervention-policy-v1":
            raise ValueError("unsupported sampled batch policy version")
        request, locations, eligible, count, cap, budget = admit_batch_policy_request(
            raw["request"], limits=limits
        )
        observation_metadata_cost(data, cap)
        selected = functional_array(raw["selected"])
        if (
            len(selected) != count
            or len(set(selected)) != count
            or any(type(i) is not int or i not in eligible for i in selected)
        ):
            raise ValueError("sampled batch selected count or addresses differ")
        snapshots: list[tuple[GeneratorSnapshot, ...]] = []
        for group in ("initial", "final"):
            items = tuple(
                GeneratorSnapshot(**functional_record(s, GeneratorSnapshot))
                for s in functional_array(raw[group])
            )
            if len(items) != 2:
                raise ValueError("batch policy requires two stream snapshots")
            for item in items:
                item.validate_metadata(byte_limit=budget.state_bytes)
            snapshots.append(items)
        initial, final = snapshots
        if any(a.engine != b.engine for a, b in zip(initial, final, strict=True)):
            raise ValueError("batch policy snapshot engine changed")
        expected = [i for i, a in enumerate(locations) if a.node in selected]
        bounds = functional_array(raw["bounds"])
        if len(bounds) != len(expected):
            raise ValueError("sampled batch bound count differs")
        for item, index in zip(bounds, expected, strict=True):
            bound = functional_record(item, BatchPolicyBounds)
            lo, hi = functional_array(bound["minimum"]), functional_array(bound["maximum"])
            stage = "readout" if locations[index].location == "readout" else "state"
            if (
                type(bound["location"]) is not int
                or bound["location"] != index
                or bound["reference_stage"] != stage
                or len(lo) != len(locations[index].channels)
                or len(hi) != len(lo)
                or any(type(v) is not float or not math.isfinite(v) for v in (*lo, *hi))
                or any(a > b for a, b in zip(lo, hi, strict=True))
            ):
                raise ValueError("sampled batch bound stage or geometry differs")
        records = tuple(decode_fitted_raw_draw(r) for r in functional_array(raw["raw"]))
        if len(records) != 1 + len(expected):
            raise ValueError("batch policy raw count differs")
        specs = tuple(
            RawDrawSpec(r.owner, r.role, r.distribution, r.shape, r.parameters) for r in records
        )
        RawDrawLedger(limits=budget).admit_specs(specs)
        reserved = 4 * budget.state_bytes + sum(
            s.retained_bytes(r.stream) for s, r in zip(specs, records, strict=True)
        )
        if reserved > min(budget.working_bytes, cap.working_bytes):
            raise ValueError("batch policy retained raw budget exceeded")
        tails = {name: s.digest for name, s in zip(("selection", "values"), initial, strict=True)}
        for sequence, record in enumerate(records):
            if (
                record.stream not in tails
                or record.sequence != sequence
                or record.state_before != tails[record.stream]
            ):
                raise ValueError("batch policy raw stream chain differs")
            owner_index = 0 if record.stream == "selection" else 1
            if record.generator != initial[owner_index].engine:
                raise ValueError("batch policy raw generator differs")
            tails[record.stream] = record.state_after
        if tuple(tails.values()) != tuple(s.digest for s in final):
            raise ValueError("batch policy final stream state differs")
        first = records[0]
        if (
            first.owner != ("batch-policy",)
            or first.role != "eligible-permutation"
            or first.stream != "selection"
            or first.distribution != "permutation"
            or first.shape != (len(eligible),)
            or set(first.values) != set(range(len(eligible)))
            or selected != tuple(eligible[int(v)] for v in first.values[:count])
        ):
            raise ValueError("batch policy selection receipt differs")
        for record, index in zip(records[1:], expected, strict=True):
            if (
                record.owner != ("batch-policy", f"location:{index}")
                or record.role != "bound-quantile"
                or record.stream != "values"
                or record.distribution != "random"
                or record.shape != (len(locations[index].channels),)
            ):
                raise ValueError("batch policy quantile receipt differs")
        admit_batch_intervention(
            {
                "source": request["source"],
                "interventions": raw["interventions"],
                "mode": "matched",
                "version": "matched-batch-graph-intervention-v1",
            },
            limits=cap,
        )
        decode = (
            typed_batch_recipe_from_dict
            if request["source"]["version"] == "actual-typed-batch-graph-recipe-v1"
            else batch_graph_recipe_from_dict
        )
        source = decode(request["source"], limits=cap)
        controls = BatchInterventionPolicyRequest(
            source,
            locations,
            functional_array(request["eligibility"]),
            request["count"],
            request["fraction"],
            CausalLimits(**request["limits"]),
            budget,
        )
        streams = tuple(s.restore(byte_limit=budget.state_bytes) for s in initial)
        result = sample_batch_intervention_policy(
            controls, selection_rng=streams[0], value_rng=streams[1]
        )
        if not construction_matches(result, data):
            raise ValueError("sampled batch policy differs from complete exact replay")
        return result
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError("malformed sampled batch policy") from error
