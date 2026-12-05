"""Lazy per-table generator selection using existing guarded groups and source requests."""

import hashlib
import json
from dataclasses import asdict, replace
from typing import Any, cast

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.outer_selection import MAX_SOURCE_COMPONENTS, source_selection

_VERSION = "categorical-source-mixture-r0-v1"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def categorical_controls(construction: GraphConstruction):
    raw = json.loads(construction.controls_json)
    from r0.modules.priors.lib.m2_outer_contract import VERSION, validate_contract

    qualified = raw.get("version") == VERSION
    if qualified:
        validate_contract(raw)
    expected_fields = {"topology", "version", "task", "components", "require_fresh"}
    if qualified:
        expected_fields.add("source_contract")
    if set(raw) != expected_fields or (
        raw["topology"] != "categorical-source"
        or raw["version"] not in (_VERSION, VERSION)
        or type(raw["require_fresh"]) is not bool
    ):
        raise ValueError("categorical source requires complete versioned controls")
    entries = raw["components"]
    if type(entries) is not list or not 1 <= len(cast(list[Any], entries)) <= MAX_SOURCE_COMPONENTS:
        raise ValueError(f"categorical source requires 1 to {MAX_SOURCE_COMPONENTS} components")
    for entry in cast(list[Any], entries):
        if type(entry) is not dict or set(cast(dict[str, Any], entry)) != {
            "key",
            "weight",
            "request",
        }:
            raise ValueError("categorical component requires key, weight and request")
        entry = cast(dict[str, Any], entry)
        request = entry["request"]
        if type(request) is not dict:
            raise ValueError("categorical component request must be an object")
        request = cast(dict[str, Any], request)
        controls = request.get("construction")
        if controls is not None:
            if (
                type(controls) is not dict
                or type(cast(dict[str, Any], controls).get("controls_json")) is not str
            ):
                raise ValueError("categorical component construction must be an object")
            nested = json.loads(cast(dict[str, Any], controls)["controls_json"])
            if type(nested) is not dict:
                raise ValueError("categorical component construction controls must be an object")
            if cast(dict[str, Any], nested).get("topology") == "categorical-source":
                raise ValueError("nested categorical source mixtures are not supported")
        if (
            type(request.get("start", 0)) is not int
            or request.get("start", 0) != 0
            or type(request.get("count")) is not int
            or request.get("count") != 1
        ):
            raise ValueError("categorical component template requires start zero and count one")
    # Validate keys, weights and deterministic selector without generating any source.
    policy_id = hashlib.sha256(_canonical(raw).encode()).hexdigest()
    source_selection(
        tuple((e["key"], e["weight"]) for e in cast(list[Any], entries)),
        policy_id=policy_id,
        construction_seed=construction.seed,
        seed=0,
        task_id=0,
    )
    return raw, policy_id


def component_request(parent: Any, raw: dict[str, Any], *, task_id: int):
    from r0.modules.generation.lib.requests import request_from_dict

    # Sources retain their own construction seeds; episode and operational controls
    # belong to the outer run. Validate the effective request, not ignored headers.
    fields = {
        **raw,
        "seed": parent.seed,
        "start": task_id,
        "count": 1,
        "group_size": parent.group_size,
        "max_seconds": parent.max_seconds,
        "max_bytes": parent.max_bytes,
        "device": parent.device,
        "causal_limits": None if parent.causal_limits is None else asdict(parent.causal_limits),
    }
    return request_from_dict(fields)


def validate_categorical_request(request: Any) -> None:
    from r0.modules.generation.lib.coverage import fresh_source_request

    if request.construction is None:
        return
    if json.loads(request.construction.controls_json).get("topology") != "categorical-source":
        return
    if request.observation is not None or request.sampling is not None:
        raise ValueError("categorical observations and sampling belong to each component")
    raw, _ = categorical_controls(request.construction)
    for entry in raw["components"]:
        component = component_request(request, entry["request"], task_id=request.start)
        if raw["require_fresh"] and entry["weight"] > 0 and not fresh_source_request(component):
            raise ValueError("categorical component must generate fresh source mechanisms")


def select_categorical_request(request: Any, task_id: int) -> tuple[Any, dict[str, Any]]:
    raw, policy_id = categorical_controls(request.construction)
    receipt = source_selection(
        tuple((e["key"], e["weight"]) for e in raw["components"]),
        policy_id=policy_id,
        construction_seed=request.construction.seed,
        seed=request.seed,
        task_id=task_id,
    )
    from r0.modules.priors.lib.m2_outer_contract import RECEIPT_VERSION, VERSION

    if raw["version"] == VERSION:
        receipt = {**receipt, "version": RECEIPT_VERSION, "policy": raw}
    chosen = next(e for e in raw["components"] if e["key"] == receipt["selected"])
    return component_request(request, chosen["request"], task_id=task_id), receipt


def generate_categorical(request: Any, task_id: int):
    from r0.modules.generation.lib.requests import generate_requested

    effective, receipt = select_categorical_request(request, task_id)
    from r0.modules.generation.lib.categorical_quality_failure import categorical_abort
    from r0.modules.generation.lib.quality_failure import QualityRetryAborted

    try:
        task = generate_requested(effective, task_id)
    except QualityRetryAborted as error:
        raise QualityRetryAborted(
            str(error), categorical_abort(error.evidence, request, task_id)
        ) from error
    record = json.loads(task.recipe_json)
    record["outer_selection"] = receipt
    return replace(task, recipe_json=_canonical(record))


def categorical_source_request(
    components: tuple[tuple[str, int, Any], ...],
    *,
    seed: int,
    count: int,
    selector_seed: int = 0,
    start: int = 0,
    group_size: int = 64,
    max_seconds: float = 60,
    max_bytes: int = 16 * 1024**2,
    causal_limits: p.CausalLimits | None = None,
    require_fresh: bool = True,
):
    from r0.modules.generation.lib.requests import RunRequest

    if (
        type(components) is not tuple
        or not components
        or any(
            type(e) is not tuple or len(e) != 3 or type(e[2]) is not RunRequest for e in components
        )
    ):
        raise ValueError("categorical components require key, integer weight and RunRequest")
    source_selection(
        tuple((key, weight) for key, weight, _ in components),
        policy_id="0" * 64,
        construction_seed=selector_seed,
        seed=seed,
        task_id=start,
    )
    # This header is transport-only; each source retains its actual task geometry.
    header = p.LinearRecipe()
    controls = {
        "topology": "categorical-source",
        "version": _VERSION,
        "task": asdict(header),
        "require_fresh": require_fresh,
        "components": [
            {"key": key, "weight": weight, "request": asdict(request)}
            for key, weight, request in sorted(components, key=lambda e: e[0])
        ],
    }
    return RunRequest(
        header,
        seed=seed,
        count=count,
        start=start,
        group_size=group_size,
        max_seconds=max_seconds,
        max_bytes=max_bytes,
        causal_limits=causal_limits,
        construction=GraphConstruction(_canonical(controls), selector_seed),
    )


def source_for_validation(task: p.TrainingTask, request: Any, task_id: int):
    from r0.modules.generation.lib.requests import is_categorical_request
    from r0.modules.priors.lib.outer_selection import unwrap_source_selection

    effective = (
        select_categorical_request(request, task_id)[0]
        if is_categorical_request(request)
        else request
    )
    source = unwrap_source_selection(task)
    from r0.modules.generation.lib.dataset_family import is_dataset_family, select_dataset_family

    if is_dataset_family(effective):
        effective, _ = select_dataset_family(effective, task_id)
        record = json.loads(source.recipe_json)
        record.pop("family_sampling")
        source = replace(source, recipe_json=_canonical(record))
    return (
        effective.observation.validate(source, effective.causal_limits or p.CausalLimits())
        if effective.observation is not None
        else source
    )


def is_categorical_request(request: Any) -> bool:
    return (
        request.construction is not None
        and json.loads(request.construction.controls_json).get("topology") == "categorical-source"
    )
