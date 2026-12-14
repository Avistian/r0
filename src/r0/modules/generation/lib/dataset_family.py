"""Bind sampled dataset dimensions into existing, composable generator requests.

This layer owns no mechanism distributions. Its shape law is the existing pinned
TabICL law with r0 addressing; every mechanism retains its own prior controls.
"""

import json
from dataclasses import asdict, replace
from typing import Any, cast

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.probability_forest_recipe import ProbabilityForestRecipe
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_shape_sampling import sample_tabicl_shape

VERSION = "dataset-family-r0-v1"


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def is_dataset_family(request: Any) -> bool:
    return (
        request.construction is not None
        and json.loads(request.construction.controls_json).get("topology") == "dataset-family"
    )


def _bind(value: Any, task: p.LinearRecipe) -> Any:
    if isinstance(value, list):
        return [_bind(v, task) for v in cast(list[Any], value)]
    if not isinstance(value, dict):
        return value
    value = cast(dict[str, Any], value)
    if "$dimension" not in value:
        return {k: _bind(v, task) for k, v in value.items()}
    key = value["$dimension"]
    if not isinstance(key, str):
        raise ValueError("dataset dimension binding must be a string")
    outputs = task.classes if task.task_type == "multiclass" else 1
    scalar = {
        "task": asdict(task),
        "features": task.features,
        "outputs": outputs,
        "classes": task.classes,
        "classification-cap": max(2, task.classes),
        "prediction-kind": "regression" if task.task_type == "regression" else "classification",
        "rows": task.rows,
        "context_rows": task.context_rows,
        "split": task.split,
        "feature-indices": list(range(task.features)),
        "target-vocabulary": [f"class-{i}" for i in range(task.classes)],
    }
    if set(value) == {"$dimension", "regression", "classification"} and key == "task-choice":
        branch = "regression" if task.task_type == "regression" else "classification"
        return _bind(value[branch], task)
    if set(value) == {"$dimension", "pattern"} and key == "repeat-features":
        pattern = value["pattern"]
        if isinstance(pattern, list) and pattern:
            entries = cast(list[Any], pattern)
            return [_bind(entries[i % len(entries)], task) for i in range(task.features)]
        raise ValueError("repeat-features binding requires a nonempty pattern")
    if set(value) == {"$dimension"} and key in scalar:
        return scalar[key]
    if set(value) == {"$dimension", "node"} and key in ("feature-columns", "target-columns"):
        node = value["node"]
        if type(node) is int and node >= 0:
            return [
                [node, i] for i in range(task.features if key == "feature-columns" else outputs)
            ]
    raise ValueError(f"unknown or malformed dataset dimension binding: {value}")


def family_controls(request: Any) -> dict[str, Any]:
    if type(request.recipe) is not p.LinearRecipe:
        raise ValueError("dataset family requires a LinearRecipe task envelope")
    raw = json.loads(request.construction.controls_json)
    if set(raw) != {"topology", "version", "task", "shape", "mechanism", "addressing"} or (
        raw["topology"] != "dataset-family" or raw["version"] != VERSION
    ):
        raise ValueError("dataset family requires complete versioned controls")
    mechanism = raw["mechanism"]
    if not isinstance(mechanism, dict) or (
        set(cast(dict[str, Any], mechanism)) - {"observation"}
    ) not in (
        {"sampling"},
        {"construction"},
        {"recipe"},
    ):
        raise ValueError("family mechanism requires one existing sampling, construction or recipe")
    mechanism = cast(dict[str, Any], mechanism)
    if request.observation is not None and mechanism.get("observation") is not None:
        raise ValueError(
            "declare observations once; use an ordered observation request to compose stages"
        )
    shape_fields = dict(raw["shape"])
    shape_fields["raw_limits"] = RawDrawLimits(**shape_fields["raw_limits"])
    TabICLShapeOptions(**shape_fields)
    TabICLAddressing(**raw["addressing"])
    _bind(mechanism, request.recipe)
    return raw


def select_dataset_family(request: Any, task_id: int) -> tuple[Any, dict[str, Any]]:
    """Resolve one identity without drawing a mechanism or silently repairing a draw."""
    from r0.modules.generation.lib.requests import request_from_dict

    raw = family_controls(request)
    fields = dict(raw["shape"])
    fields["raw_limits"] = RawDrawLimits(**fields["raw_limits"])
    address = TabICLAddressing(**raw["addressing"]).address(task_id, episode_seed=request.seed)
    shape = sample_tabicl_shape(TabICLShapeOptions(**fields), address)
    task = replace(
        request.recipe,
        rows=shape.rows,
        context_rows=shape.context_rows,
        features=shape.features,
        signal_features=shape.features,
        active_features=shape.features,
    )
    mechanism = _bind(raw["mechanism"], task)
    recipe = mechanism.get("recipe")
    if isinstance(recipe, dict):
        fields = cast(dict[str, Any], recipe)
        if fields.get("version") in ("mitra-task-request-r0-v1", "mitra-fit128-request-r0-v1"):
            p.MitraRecipe.bind_precision(task, fields)
        elif fields.get("version") == "direct-forest-task-request-r0-v1":
            p.DirectForestRecipe.bind_precision(task, fields)
    if "construction" in mechanism:
        construction = mechanism["construction"]
        if set(construction) != {"controls", "seed"}:
            raise ValueError("family construction requires controls object and seed")
        controls = construction["controls"]
        if controls.get("topology") in (
            "dataset-family",
            "categorical-source",
            "source-quality-retry",
        ):
            raise ValueError(
                "wrap families in mixtures or retry policies, not inside family bindings"
            )
        mechanism["construction"] = {
            "controls_json": _json(controls),
            "seed": construction["seed"],
        }
    effective = request_from_dict(
        {
            **asdict(request),
            "recipe": asdict(task),
            "construction": None,
            "start": task_id,
            "count": 1,
            **mechanism,
        }
    )
    if (
        isinstance(effective.recipe, (p.MitraRecipe, p.DirectForestRecipe, ProbabilityForestRecipe))
        and effective.recipe.task != task
    ):
        raise ValueError("family task controls are not supported by this source recipe")
    receipt = {
        "version": VERSION,
        "policy": raw,
        "construction_seed": request.construction.seed,
        "seed": request.seed,
        "task_id": task_id,
        "shape": asdict(shape),
        "observation": None if request.observation is None else asdict(request.observation),
    }
    return effective, receipt


def generate_dataset_family(request: Any, task_id: int):
    from r0.modules.generation.lib.requests import generate_requested

    effective, receipt = select_dataset_family(request, task_id)
    task = generate_requested(effective, task_id)
    record = json.loads(task.recipe_json)
    record["family_sampling"] = receipt
    return replace(task, recipe_json=_json(record))


def dataset_family_request(
    *,
    task: p.LinearRecipe,
    shape: TabICLShapeOptions,
    mechanism: dict[str, Any],
    seed: int,
    count: int,
    start: int = 0,
    group_size: int = 1,
    max_seconds: float = 120,
    max_bytes: int = 256 * 1024**2,
    addressing: TabICLAddressing | None = None,
    causal_limits: p.CausalLimits | None = None,
):
    """Compose a shape law with any compatible existing request mechanism.

    Use {"$dimension": "task"}, "features", "outputs", "rows", or
    "context_rows" in the mechanism. Channel selectors additionally take a node.
    Construction blueprints use an object named controls instead of controls_json.
    Scalars without a declared prior remain fixed: no distribution is invented.
    Attach observations with dataclasses.replace; mix families with
    categorical_source_request. The default logical batch size of one gives each
    dataset its own shape; callers can explicitly request shared source groups.
    """
    from r0.modules.generation.lib.requests import RunRequest

    if type(task) is not p.LinearRecipe or type(shape) is not TabICLShapeOptions:
        raise ValueError("family requires a linear task envelope and TabICL shape options")
    controls = {
        "topology": "dataset-family",
        "version": VERSION,
        "task": asdict(task),
        "shape": asdict(shape),
        "mechanism": mechanism,
        "addressing": asdict(addressing or TabICLAddressing(0, logical_batch_size=1, group_size=1)),
    }
    return RunRequest(
        task,
        seed,
        count,
        max_seconds,
        max_bytes,
        start=start,
        group_size=group_size,
        causal_limits=causal_limits,
        construction=GraphConstruction(_json(controls), 0),
    )


def dataset_family_from_record(record: dict[str, Any], *, limits: p.CausalLimits | None = None):
    """Recover and authenticate a saved family request without losing its priors."""
    from r0.modules.generation.lib.requests import record_matches, request_from_dict

    receipt = record["family_sampling"]
    policy = receipt["policy"]
    request = request_from_dict(
        {
            "recipe": policy["task"],
            "seed": record["seed"],
            "start": record["task_id"],
            "count": 1,
            "group_size": 1,
            "max_seconds": 120,
            "max_bytes": 256 * 1024**2,
            "construction": {"controls_json": _json(policy), "seed": receipt["construction_seed"]},
            "observation": receipt["observation"],
            "causal_limits": None if limits is None else asdict(limits),
        }
    )
    if not record_matches(record, request, record["task_id"]):
        raise ValueError("dataset family record differs from its retained sampling request")
    return request


def dataset_family_source_task(task: p.TrainingTask, *, limits: p.CausalLimits | None = None):
    """Authenticate the family receipt before source-specific inspection."""
    record = json.loads(task.recipe_json)
    if "family_sampling" not in record:
        return task
    dataset_family_from_record(record, limits=limits)
    record.pop("family_sampling")
    return replace(task, recipe_json=_json(record))
