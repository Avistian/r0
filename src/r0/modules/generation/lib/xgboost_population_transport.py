"""Population XGBoost run headers and producer custody before source replay."""

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, cast

from r0.modules.priors import (
    CausalLimits,
    LinearRecipe,
    PopulationXGBoostInterventionChain,
    SampledPopulationXGBoostPolicy,
    TrainingTask,
    XGBoostPopulationGraph,
)
from r0.modules.priors.lib.xgboost_population_task import (
    preflight_xgboost_population_generation,
    preflight_xgboost_population_record,
)

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest


def validate_xgboost_population_run(request: "RunRequest") -> None:
    if isinstance(
        request.recipe,
        (
            XGBoostPopulationGraph,
            SampledPopulationXGBoostPolicy,
            PopulationXGBoostInterventionChain,
        ),
    ):
        source = (
            request.recipe.source
            if isinstance(
                request.recipe, (SampledPopulationXGBoostPolicy, PopulationXGBoostInterventionChain)
            )
            else request.recipe
        )
        preflight_xgboost_population_generation(
            asdict(source),
            seed=request.seed,
            task_id=request.start,
            count=request.count,
            device=request.device,
        )
        if request.sampling is not None or request.construction is not None:
            raise ValueError("population XGBoost replay cannot sample or construct")


def preflight_xgboost_population_run(
    raw: Any, fields: dict[str, Any], limits: CausalLimits | None, construction: Any
) -> None:
    from r0.modules.generation.lib.requests import RunRequest

    if type(raw) is dict and cast(dict[str, Any], raw).get("version") in (
        "population-xgboost-graph-v1",
        "sampled-population-xgboost-graph-v1",
        "sampled-population-xgboost-policy-r0-v1",
        "population-xgboost-intervention-chain-r0-v1",
    ):
        source = cast(dict[str, Any], raw)
        if source["version"] in (
            "sampled-population-xgboost-policy-r0-v1",
            "population-xgboost-intervention-chain-r0-v1",
        ):
            source = source.get("source", {})
        preflight_xgboost_population_generation(
            source,
            seed=fields.get("seed"),
            task_id=fields.get("start", 0),
            count=fields.get("count"),
            device=fields.get("device", "cpu"),
        )
        if construction is not None or fields.get("sampling") is not None:
            raise ValueError("population XGBoost replay cannot sample or construct")
        RunRequest(LinearRecipe(), causal_limits=limits, **fields)


def xgboost_population_record_matches(
    record: dict[str, Any], request: "RunRequest", selected: Any, task_id: int
) -> bool | None:
    if not isinstance(
        selected,
        (
            XGBoostPopulationGraph,
            SampledPopulationXGBoostPolicy,
            PopulationXGBoostInterventionChain,
        ),
    ):
        return None
    if isinstance(selected, (SampledPopulationXGBoostPolicy, PopulationXGBoostInterventionChain)):
        preflight_xgboost_population_generation(
            record["recipe"].get("source", {}), seed=record["seed"], task_id=record["task_id"]
        )
    else:
        preflight_xgboost_population_record(record)
    return (
        json.dumps(record["recipe"], sort_keys=True, allow_nan=False)
        == json.dumps(asdict(selected), sort_keys=True, allow_nan=False)
        and record["seed"] == request.seed
        and record["task_id"] == task_id
    )


def validate_xgboost_population_source(
    record: dict[str, Any], task: TrainingTask, *, limits: CausalLimits
) -> None:
    """Validate loaded source buffers before accepting a saved run group."""
    version = record["recipe"].get("version")
    if version == "population-xgboost-intervention-chain-r0-v1":
        from r0.modules.priors.lib.population_xgboost_chain_output import (
            validate_population_xgboost_chain_task,
        )

        validate_population_xgboost_chain_task(task, limits=limits)
    if version == "sampled-population-xgboost-policy-r0-v1":
        from r0.modules.priors.lib.population_xgboost_policy_output import (
            validate_population_xgboost_policy_task,
        )

        validate_population_xgboost_policy_task(task, limits=limits)
    if version in ("population-xgboost-graph-v1", "sampled-population-xgboost-graph-v1"):
        from r0.modules.priors.lib.xgboost_population_task import validate_xgboost_population_task

        validate_xgboost_population_task(task, limits=limits)
