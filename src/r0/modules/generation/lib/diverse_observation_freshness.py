"""Conservative no-draw freshness admission for sampled-network diversity selectors."""

import json
from typing import Any

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.network_decoding import decode_network_request


def _activation_widths(prior: p.NetworkSamplingRequest) -> tuple[int, ...]:
    # The last expert uses identity when output_activation is disabled. Gates
    # and skip projections also use identity, irrespective of this activation catalog.
    active = len(prior.widths) - int(not prior.output_activation)
    if prior.placement == "after":
        return prior.widths[:active]
    widths: set[int] = set()
    previous = (prior.input_width, *prior.widths)
    for index in range(active):
        if any(family != "irregular" for family in prior.families):
            widths.add(previous[index])
        if "irregular" in prior.families:
            parents = previous[: index + 1]
            if prior.skip_probability == 1:
                widths.add(sum(parents))
            else:
                # Every singleton is possible, and an empty selection falls back
                # to root width. uses_input distinguishes width one from larger
                # sums, so singleton widths plus the full sum cover that predicate.
                widths.update(parents)
                widths.add(sum(parents))
    return tuple(sorted(widths))


def _network(source: dict[str, Any], limits: p.CausalLimits) -> p.NetworkSamplingRequest | None:
    if source.get("topology") != "network" or set(source) - {
        "topology",
        "task",
        "root",
        "network_prior",
    }:
        return None
    prior = decode_network_request(source["network_prior"], limits)
    task = p.recipe_from_dict(source["task"], limits=limits)
    if type(task) is not p.LinearRecipe or prior.limits != limits:
        return None
    outputs = task.classes if task.task_type == "multiclass" else 1
    if prior.input_width != task.features or prior.widths[-1] != outputs:
        return None
    root = source.get("root")
    if root is not None:
        if root.get("family") not in ("gaussian", "uniform", "ball"):
            return None
        if p.JointRootBase(**root).width != prior.input_width:
            return None
    if prior.weight_scale <= 0 or prior.dropout >= 1:
        return None
    if any(
        not activation.uses_input(width)
        for activation in prior.activations
        for width in _activation_widths(prior)
    ):
        return None
    if "irregular" in prior.families and prior.skip_probability <= 0:
        return None
    return prior


def diverse_construction_is_fresh(
    construction: GraphConstruction, *, limits: p.CausalLimits
) -> bool:
    """Admit potential per-task mechanisms, not guaranteed output diversity.

    Frozen sources, root wrappers and hyperprior constructors require separate
    qualification. No mechanism sampling or calibration is run during planning.
    """
    try:
        controls = json.loads(construction.controls_json)
        if set(controls) != {"topology", "source", "task", "selector"}:
            return False
        if controls["topology"] != "diverse-network-observations":
            return False
        task = p.recipe_from_dict(controls["task"], limits=limits)
        if type(task) is not p.LinearRecipe:
            return False
        selector = p.DiversitySelectionPlan(**controls["selector"])
        source = controls["source"]
        innovation = None
        if source.get("topology") == "network-innovations":
            if set(source) != {"topology", "source", "statistics", "plan"}:
                return False
            if (source["statistics"] is None) == (source["plan"] is None):
                return False
            innovation, source = source, source["source"]
        prior = _network(source, limits)
        if prior is None:
            return False
        if innovation is not None:
            if innovation["statistics"] is not None:
                stats = p.network_innovation_request_from_dict(
                    innovation["statistics"], limits=limits
                )
                # Importance scaling can erase every candidate; leave such policies unqualified.
                if stats.importance is not None or stats.placement != "post-block":
                    return False
                scale = stats.scale
                if scale.family not in ("fixed", "uniform", "log-uniform", "choice"):
                    return False
                if (
                    min(scale.choices) if scale.family == "choice" else scale.low
                ) + scale.offset < 0:
                    return False
            else:
                plan = p.network_innovation_plan_from_dict(innovation["plan"], limits=limits)
                if len(plan.stages) != len(prior.widths) or plan.importance_gates:
                    return False
                if plan.importance and (
                    len(plan.importance) != prior.input_width or min(plan.importance) <= 0
                ):
                    return False
                if any(
                    stage is not None
                    and (stage.placement != "post-block" or len(stage.scales) != width)
                    for stage, width in zip(plan.stages, prior.widths, strict=True)
                ):
                    return False
        candidates = sum(prior.widths)
        outputs = task.classes if task.task_type == "multiclass" else 1
        selected = task.features + outputs
        cells = selector.calibration_rows * candidates
        return (
            task == p.recipe_from_dict(source["task"], limits=limits)
            and selected <= candidates <= 1024
            and cells <= 262144
            and cells * selected <= 16777216
        )
    except (TypeError, ValueError, KeyError, AttributeError):
        return False
