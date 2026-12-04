"""Reserve selection/value custody alongside the full original fitted population."""

import math
from dataclasses import asdict, fields, replace
from typing import Any

from r0.modules.priors.lib.batch_intervention_decoding import admit_batch_intervention
from r0.modules.priors.lib.batch_policy_records import BatchInterventionPolicyRequest
from r0.modules.priors.lib.causal_intervention_records import HardIntervention
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.functional_causal_decoding import functional_array, functional_record
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.typed_policy_locations import InterventionPolicyLocation


def admit_batch_policy_request(data: Any, *, limits: CausalLimits):
    observation_metadata_cost(data, limits)
    try:
        raw = functional_record(data, BatchInterventionPolicyRequest)
        declared = CausalLimits(**functional_record(raw["limits"], CausalLimits))
        cap = CausalLimits(
            **{
                f.name: min(getattr(limits, f.name), getattr(declared, f.name))
                for f in fields(CausalLimits)
            }
        )
        budget = RawDrawLimits(**functional_record(raw["raw_limits"], RawDrawLimits))
        locations: list[InterventionPolicyLocation] = []
        for item in functional_array(raw["locations"]):
            address = functional_record(item, InterventionPolicyLocation)
            for key in ("channels", "probabilities"):
                address[key] = functional_array(address[key])
            location = InterventionPolicyLocation(**address)
            if location.kind != "numerical":
                raise ValueError("batch sampling requires numerical state/readout locations")
            locations.append(location)
        eligible = functional_array(raw["eligibility"]) or tuple(
            dict.fromkeys(a.node for a in locations)
        )
        count, fraction = raw["count"], raw["fraction"]
        if (
            raw["version"] != "batch-intervention-policy-request-v1"
            or not locations
            or type(fraction) not in (int, float)
            or not math.isfinite(fraction)
            or not 0 < fraction <= 1
            or count is not None
            and (type(count) is not int or count < 1)
            or not eligible
            or len(set(eligible)) != len(eligible)
            or any(type(i) is not int or i not in {a.node for a in locations} for i in eligible)
        ):
            raise ValueError("invalid explicit batch policy selection law")
        selected_count = count if count is not None else math.ceil(fraction * len(eligible))
        if selected_count > len(eligible):
            raise ValueError("batch selected count exceeds eligible nodes")
        draws = 1 + len(locations)
        numbers = len(eligible) + sum(len(a.channels) for a in locations)
        if draws > budget.draws or numbers > budget.numbers:
            raise ValueError("batch selection/value raw draw budget exceeded")
        metadata, storage = observation_metadata_cost(raw, cap)
        extra_numbers = 4 * metadata + numbers
        extra_bytes = 4 * storage + 4 * budget.state_bytes + 512 * numbers
        if extra_numbers >= cap.parameters or extra_bytes >= min(
            cap.working_bytes, budget.working_bytes
        ):
            raise ValueError("batch policy aggregate receipt budget exceeded")
        remaining = replace(
            cap,
            parameters=cap.parameters - extra_numbers,
            working_bytes=cap.working_bytes - extra_bytes,
        )
        changes = tuple(
            asdict(
                HardIntervention(a.node, a.channels, (0.0,) * len(a.channels), location=a.location)
            )
            for a in locations
        )
        # Only metadata is evaluated here. Zero values validate addresses; actual
        # values are always sampled from the original verified state/readout bounds.
        admit_batch_intervention(
            {
                "source": raw["source"],
                "interventions": changes,
                "mode": "matched",
                "version": "matched-batch-graph-intervention-v1",
            },
            limits=remaining,
        )
        return raw, tuple(locations), eligible, selected_count, cap, budget
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError("malformed batch policy request") from error
