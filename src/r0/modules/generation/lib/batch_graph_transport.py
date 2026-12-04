"""Prevent relabeling one retained graph population as a multi-dataset campaign."""

import json
from typing import TYPE_CHECKING, Any, cast

from r0.modules.priors.lib.batch_graph_task import (
    BatchGraphRecipe,
    asdict_identity,
    preflight_batch_generation,
)
from r0.modules.priors.lib.batch_intervention_records import BatchGraphIntervention
from r0.modules.priors.lib.batch_policy_records import SampledBatchPolicy
from r0.modules.priors.lib.typed_batch_task import TypedBatchGraphRecipe
from r0.modules.priors.lib.warmup_batch_task import WarmupBatchRecipe

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest


def validate_batch_run(request: "RunRequest") -> None:
    if request.construction is not None:
        controls = json.loads(request.construction.controls_json)
        if controls.get("topology") in ("actual-batch-graph", "actual-typed-batch-graph") and (
            request.device != "cpu" or request.sampling is not None
        ):
            raise ValueError("batch graph construction requires CPU and no recipe sampling")
    if isinstance(request.recipe, (BatchGraphIntervention, SampledBatchPolicy)):
        preflight_batch_generation(
            {
                "version": request.recipe.source.version,
                "seed": request.recipe.source.seed,
                "task_id": request.recipe.source.task_id,
            },
            seed=request.seed,
            task_id=request.start,
            count=request.count,
            device=request.device,
        )
        if request.sampling is not None or request.construction is not None:
            raise ValueError(
                "matched batch policy cannot sample or reconstruct its original source"
            )
    if isinstance(request.recipe, (BatchGraphRecipe, TypedBatchGraphRecipe, WarmupBatchRecipe)):
        preflight_batch_generation(
            request.recipe.identity()
            if isinstance(request.recipe, (TypedBatchGraphRecipe, WarmupBatchRecipe))
            else asdict_identity(request.recipe),
            seed=request.seed,
            task_id=request.start,
            count=request.count,
            device=request.device,
        )
        if request.sampling is not None or request.construction is not None:
            raise ValueError("retained batch replay cannot sample or reconstruct its population")


def preflight_batch_run(raw: Any, fields: dict[str, Any], construction: Any) -> None:
    if type(raw) is not dict:
        return
    record = cast(dict[str, Any], raw)
    if record.get("version") == "sampled-batch-intervention-policy-v1":
        if fields.get("sampling") is not None or construction is not None:
            raise ValueError("sampled batch policy requires its explicit retained source")
        request_record = record.get("request")
        if type(request_record) is not dict:
            raise ValueError("sampled batch policy requires its request record")
        preflight_batch_run(cast(dict[str, Any], request_record).get("source"), fields, None)
        return
    if record.get("version") == "matched-batch-graph-intervention-v1":
        if fields.get("sampling") is not None or construction is not None:
            raise ValueError("matched batch policy requires its explicit retained source")
        preflight_batch_run(record.get("source"), fields, None)
        return
    if record.get("version") == "class-frequency-task-r0-v1":
        if fields.get("sampling") is not None or construction is not None:
            raise ValueError("class frequency wrapper requires an explicit source recipe")
        preflight_batch_run(record.get("base"), fields, None)
        return
    if record.get("version") in (
        "actual-batch-graph-recipe-v1",
        "actual-typed-batch-graph-recipe-v1",
        "warmup-batch-graph-recipe-v1",
    ):
        preflight_batch_generation(
            record,
            seed=fields.get("seed"),
            task_id=fields.get("start", 0),
            count=fields.get("count"),
            device=fields.get("device", "cpu"),
        )
        if fields.get("sampling") is not None or construction is not None:
            raise ValueError("retained batch replay cannot sample or reconstruct its population")


def validate_batch_policy_producer(task: Any, limits: Any) -> None:
    record = json.loads(task.recipe_json)
    if record["recipe"].get("version") == "sampled-batch-intervention-policy-v1":
        from r0.modules.priors.lib.batch_policy_output import validate_sampled_batch_task

        validate_sampled_batch_task(task, limits=limits)
    if record["recipe"].get("version") == "matched-batch-graph-intervention-v1":
        from r0.modules.priors.lib.batch_intervention_output import validate_batch_intervention_task

        validate_batch_intervention_task(task, limits=limits)
