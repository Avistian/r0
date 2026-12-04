"""Apply declared sampled groups to the parent without replacing unrelated groups."""

import json
from dataclasses import asdict
from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.frozen_function_evaluation import FrozenFunction
from r0.modules.priors.lib.intervention_policy_function import finish_policy_function
from r0.modules.priors.lib.intervention_policy_laws import parameter_group


def current_path(source: Any, target: Any, path: tuple[str, ...]) -> tuple[str, ...]:
    result: list[str] = []
    for token in path:
        if (
            type(cast(object, source)) is dict
            and cast(dict[str, Any], source).get("version") == "frozen-feature-conv1d-r0-v1"
            and type(cast(object, target)) is dict
            and cast(dict[str, Any], target).get("version") == "sampled-feature-conv1d-r0-v1"
        ):
            # Admission against retained source custody uses the inverse of the
            # authored runtime path; it never edits the sampled envelope itself.
            result.append("function")
            target = cast(dict[str, Any], target)["function"]
        if (
            type(cast(object, source)) is dict
            and cast(dict[str, Any], source).get("version") == "sampled-feature-conv1d-r0-v1"
            and type(cast(object, target)) is dict
            and cast(dict[str, Any], target).get("version") == "frozen-feature-conv1d-r0-v1"
            and token == "function"
        ):
            source = cast(dict[str, Any], source)[token]
            continue
        result.append(token)
        source = (
            cast(list[Any], source)[int(token)]
            if type(source) is list
            else cast(dict[str, Any], source)[token]
        )
        target = (
            cast(list[Any], target)[int(token)]
            if type(target) is list
            else cast(dict[str, Any], target)[token]
        )
    return tuple(result)


def apply_policy_parameters(
    current: FrozenFunction,
    basis: FrozenFunction,
    sampled: FrozenFunction,
    paths: tuple[tuple[str, ...], ...],
    limits: CausalLimits,
) -> FrozenFunction:
    record = json.loads(json.dumps(asdict(current)))
    source = json.loads(json.dumps(asdict(basis)))
    revised = json.loads(json.dumps(asdict(sampled)))
    actual_paths: list[tuple[str, ...]] = []
    try:
        for path in paths:
            destination = current_path(source, record, path)
            sampled_path = current_path(source, revised, path)
            parent, key, _ = parameter_group(record, destination)
            parent[key] = parameter_group(revised, sampled_path)[2]
            actual_paths.append(destination)
    except (KeyError, AttributeError, IndexError, TypeError) as error:
        raise ValueError("chain parameter path no longer addresses the current function") from error
    return finish_policy_function(current, record, tuple(actual_paths), limits)
