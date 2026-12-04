"""Preconstruction task controls, extracted without building generator mechanisms."""

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, cast

from r0.modules import priors

if TYPE_CHECKING:
    from r0.modules.generation.lib.construction import GraphConstruction


def construction_task_record(construction: "GraphConstruction") -> dict[str, Any]:
    """Return preconstruction task controls."""
    from r0.modules.generation.lib.construction import GraphConstruction

    controls = json.loads(construction.controls_json)
    if controls.get("topology") == "row-population-chain":
        parent = controls["parent_record"]["recipe"]
        source = parent["source"] if parent["version"] == "row-population-chain-r0-v1" else parent
        original = (
            source if source["version"] == "recursive-population-graph-v1" else source["original"]
        )
        return original["request"]["base"]["task"]
    if controls.get("topology") == "gp-intervention-chain":
        parent = controls["parent_record"]["recipe"]
        source = parent["source"] if parent["version"] == "gp-intervention-chain-r0-v1" else parent
        original = source if source["version"] == "gp-root-dag-v1" else source["original"]
        return original["base"]["task"]
    if controls.get("topology") == "intervention-chain":
        parent = controls["parent_record"]["recipe"]
        if parent["version"] == "population-xgboost-intervention-chain-r0-v1":
            parent = parent["source"]
        if parent["version"] in (
            "population-xgboost-graph-v1",
            "sampled-population-xgboost-graph-v1",
        ):
            return parent["base"]["task"]
        return parent.get("origin", parent)["task"]
    if controls.get("topology") == "full-hyperprior-intervention":
        return controls["base"]["task"]
    if controls.get("topology") in ("categorical-source", "source-quality-retry"):
        return controls["task"]
    if controls.get("topology") == "edge-innovations":
        return controls["source"]["task"]
    if controls.get("topology") == "gamma-converted":
        raw = controls["request"]
        request = priors.gamma_converted_request_from_dict(
            raw, limits=priors.CausalLimits(**raw["template"]["limits"])
        )
        return asdict(request.template.task())
    if controls.get("topology") == "class-frequency":
        from r0.modules.generation.lib.class_frequency_construction import frequency_task_record

        return frequency_task_record(construction)
    if controls.get("topology") == "per-task":
        from r0.modules.generation.lib.task_construction import task_construction_source

        return GraphConstruction(
            json.dumps(task_construction_source(construction)), construction.seed
        ).task_record()
    while controls.get("topology") in (
        "source-root-network",
        "network-innovations",
        "prototype-root-network",
    ):
        controls = controls["source"]
    if controls.get("topology") == "tree-ensemble":
        return controls["members"][0]["task"]
    if controls.get("topology") == "tree-extension":
        return controls["request"]["task"]
    if controls.get("topology") == "query-calibrated-gp-root":
        return controls["source"]["original"]["base"]["task"]
    if controls.get("topology") == "calibrate-gp-root":
        return controls["source"]["base"]["task"]
    if controls.get("topology") in ("gp-root-dag", "xgboost-population"):
        return controls["base"]["task"]
    if controls.get("topology") in ("calibrate-population", "calibrated-population-query"):
        source = controls["source"]
        original = source if controls["topology"] == "calibrate-population" else source["original"]
        return original["request"]["base"]["task"]
    if controls.get("topology") == "recursive-population-dag":
        return controls["request"]["base"]["task"]
    if controls.get("topology") in (
        "typed-topology-hyperprior",
        "joint-topology-hyperprior",
        "authored-topology-hyperprior",
    ):
        return controls["request"]["task"]
    if controls.get("topology") == "actual-typed-batch-graph":
        return asdict(
            priors.converted_request_from_dict(
                controls["request"],
                limits=priors.CausalLimits(**controls["request"].get("limits", {})),
            ).task()
        )
    if controls.get("topology") == "actual-batch-graph":
        return controls["request"]["task"]
    if controls.get("topology") == "sampled-converted":
        request = priors.converted_request_from_dict(
            controls["request"],
            limits=priors.CausalLimits(**controls["request"].get("limits", {})),
        )
        return asdict(request.task())
    if controls.get("topology") in (
        "fitted",
        "shared-population-fit",
        "xgboost-fitted",
        "sampled-xgboost-fitted",
        "feature-convolution",
        "sampled-fitted",
        "population-fitted",
        "sampled-population-fitted",
    ):
        return controls["skeleton"]["task"]
    if controls.get("topology") not in ("sampled-native", "sampled-native-vector"):
        return controls["task"]
    observed = controls["observed"]
    if type(observed) is not list:
        raise ValueError("sampled native observed channels must be an array")
    count = len(cast(list[Any], observed))
    return asdict(
        priors.LinearRecipe(
            rows=controls.get("rows", 64),
            context_rows=controls.get("context_rows", 48),
            split=controls.get("split", 0),
            features=count,
            signal_features=count,
            active_features=count,
        )
    )
