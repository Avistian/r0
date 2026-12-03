"""Build row-population-aware policy drafts inside the existing guarded comparison worker."""

from dataclasses import MISSING, asdict, fields, is_dataclass
from typing import Any, cast

import numpy as np

from r0.modules import priors as p


def _identity(value: Any) -> int:
    if type(value) is str and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(
            "row-population policy identities require exact nonnegative decimal integers"
        )
    return value


def construct_population_intervention_policy(
    record: dict[str, Any], draft: dict[str, Any], *, limits: p.CausalLimits
) -> p.SampledPopulationPolicy:
    """Retain the complete row-population source; only its authored graph defines addresses."""
    controls = dict(draft)
    streams = controls.pop("streams", None)
    if type(streams) is not list or len(cast(list[Any], streams)) != 3:
        raise ValueError("row-population policy requires three exact stream seeds")
    seeds = [_identity(seed) for seed in cast(list[Any], streams)]
    if controls.get("profile") != "explicit-typed-policy-r0-v1":
        raise ValueError("row-population policies require the explicit typed r0 profile")
    if any(key in controls for key in ("base", "limits", "version")):
        raise ValueError(
            "row-population policy drafts cannot replace their retained source or limits"
        )
    source = p.recipe_from_dict(record["recipe"], limits=limits)
    if not isinstance(
        source,
        (p.RecursivePopulationGraph, p.CalibratedPopulationGraph, p.CalibratedPopulationQuery),
    ):
        raise ValueError(
            "Policy requires an original, calibrated or query-derived row-population source"
        )
    original = source if isinstance(source, p.RecursivePopulationGraph) else source.original
    base = asdict(original.request.base)
    target = base["target"]
    labels = (
        [target["node"]]
        if base["version"] == "converted-causal-v1"
        else [target[0]]
        if base["version"] in ("native-causal-v1", "native-vector-causal-v1")
        else sorted({node for node, _ in target})
    )
    defaults = {
        field.name: asdict(field.default)
        if is_dataclass(field.default) and not isinstance(field.default, type)
        else field.default
        for field in fields(p.TypedInterventionPolicyRequest)
        if field.default is not MISSING
    }
    defaults.update(
        base=base,
        label_nodes=labels,
        limits=asdict(source.limits),
        reference_seed=original.seed,
        reference_task_id=original.task_id,
    )
    if controls.get("bounds_lifecycle") == "source-reference-population":
        defaults["reference_rows"] = original.request.base.task.rows
    for key in ("reference_seed", "reference_task_id", "population"):
        if key in controls:
            controls[key] = _identity(controls[key])
    for key, kind in (
        ("locations", p.InterventionPolicyLocation),
        ("parameter_laws", p.InterventionParameterLaw),
    ):
        if key not in controls:
            continue
        if type(controls[key]) is not list:
            raise ValueError("row-population policy addresses and laws require arrays")
        normalized: list[dict[str, Any]] = []
        for item in cast(list[Any], controls[key]):
            if type(item) is not dict:
                raise ValueError("row-population policy addresses and laws require objects")
            values = dict(cast(dict[str, Any], item))
            for field in ("channels", "probabilities", "path", "choices"):
                if field in values and type(values[field]) is list:
                    values[field] = tuple(cast(list[Any], values[field]))
            normalized.append(asdict(kind(**values)))
        controls[key] = normalized
    request = p.typed_intervention_policy_request_from_dict({**defaults, **controls}, limits=limits)
    generators = [np.random.default_rng(seed) for seed in seeds]
    result = p.sample_population_intervention_policy(
        source,
        request,
        selection_rng=generators[0],
        value_rng=generators[1],
        calibration_rng=generators[2],
    )
    p.recipe_from_dict(asdict(result), limits=limits)
    return result
