"""Combine actual-parent fit and policy budgets before any source snapshot restore."""

from copy import deepcopy
from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.sampled_population_xgboost_metadata import (
    preflight_population_parameters,
)
from r0.modules.priors.lib.typed_policy_planning import admit_typed_record
from r0.modules.priors.lib.typed_policy_preview import typed_policy_base_preview
from r0.modules.priors.lib.typed_policy_request_decoding import typed_request_metadata
from r0.modules.priors.lib.xgboost_population_graph import admit_xgboost_population_graph
from r0.modules.priors.lib.xgboost_population_graph_decoding import (
    preflight_xgboost_population_graph,
)
from r0.modules.priors.lib.xgboost_population_plan import PopulationXGBoostPlan
from r0.modules.priors.lib.xgboost_population_task import preflight_xgboost_population_generation


def admit_population_xgboost_policy(
    source: Any,
    request: Any,
    *,
    limits: CausalLimits,
) -> None:
    raw, cap = preflight_xgboost_population_graph(source, limits=limits)
    runtime = deepcopy(raw["base"])
    for fit in raw["fits"]:
        node = runtime["nodes"][fit["node"]]
        equation = node.get("equation", node)
        equation["function"] = fit["realization"]["function"]
    if type(request) is not dict:
        raise ValueError("population XGBoost policy requires an explicit request")
    request = cast(dict[str, Any], request)
    if encode(request.get("base")) != encode(runtime):
        raise ValueError("population XGBoost policy must retain its exact fitted runtime")
    if request.get("kind") == "hard":
        if (
            request.get("bounds_lifecycle") != "source-reference-population"
            or request.get("reference_rows") != runtime["task"]["rows"]
        ):
            raise ValueError("population XGBoost policies require a complete source reference")
        preflight_xgboost_population_generation(
            raw, seed=request.get("reference_seed"), task_id=request.get("reference_task_id")
        )
    typed_request_metadata(request, limits=limits)
    policy_report = admit_typed_record(request, limits)
    preview, _ = typed_policy_base_preview(raw["base"], cap)
    plans = tuple(
        (f["node"], PopulationXGBoostPlan(**f["realization"]["plan"])) for f in raw["fits"]
    )
    budget = RawDrawLimits(**raw["raw_limits"])
    reservation = (0, 0)
    if raw["version"] == "sampled-population-xgboost-graph-v1":
        reservation = preflight_population_parameters(raw, preview, plans, cap, budget)
    source_report = admit_xgboost_population_graph(
        preview,
        plans,
        raw["population"],
        raw["fit_seed"],
        raw["fit_task_id"],
        cap,
        budget,
        raw["fits"],
        parameter_reservation=reservation,
    )
    numbers, storage = observation_metadata_cost((source, request), limits)
    declared = CausalLimits(**request["limits"])
    if source_report["parameters"] + policy_report["parameters"] + numbers > min(
        limits.parameters, declared.parameters
    ) or source_report["estimated_working_bytes"] + policy_report[
        "estimated_working_bytes"
    ] + 4 * storage > min(limits.working_bytes, declared.working_bytes):
        raise ValueError("population XGBoost source and policy aggregate budget exceeded")
