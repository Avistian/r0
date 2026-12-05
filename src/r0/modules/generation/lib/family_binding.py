"""Lift compatible construction controls into dimension-bound prior blueprints."""

import json
from typing import Any

from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.task_construction import per_task_construction


def construction_family_mechanism(controls: dict[str, Any]) -> dict[str, Any] | None:
    """Preserve declared priors; return None when dimensions lack a safe binding.

    This is structural compatibility, not evidence that every draw meets caller
    resource limits. Authored weight matrices and native domain assignments need
    their own explicit binding and are never silently resized or discarded.
    """
    source = json.loads(json.dumps(controls))
    if source.get("topology") == "per-task":
        source = source["source"]
    topology = source.get("topology")
    task = {"$dimension": "task"}
    features = {"$dimension": "features"}
    outputs = {"$dimension": "outputs"}
    if topology in ("geometry", "attachment-geometry", "motif-geometry", "chain-skip-geometry"):
        source["task"] = task
    elif topology in ("explicit", "cauchy"):
        observed, target = source.get("observed", []), source.get("target", [])
        if not observed or not target:
            return None
        root, last = observed[0][0], target[0][0]
        if root == last or any(v[0] != root for v in observed) or any(v[0] != last for v in target):
            return None
        # Only a complete single-node readout has unambiguous resize semantics.
        widths = source["widths"]
        if observed != [[root, i] for i in range(widths[root])] or target != [
            [last, i] for i in range(widths[last])
        ]:
            return None
        widths[root], widths[last] = features, outputs
        source.update(
            task=task,
            observed={"$dimension": "feature-columns", "node": root},
            target={"$dimension": "target-columns", "node": last},
        )
    elif topology in ("network", "network-hyperprior"):
        source["task"] = task
        prior = (
            source["network_prior"] if topology == "network" else source["hyperprior"]["template"]
        )
        prior["input_width"] = features
        prior["widths"][-1] = outputs
        if source.get("root") is not None:
            # Some roots retain a covariance or population, not just a width.
            if source["root"].get("family") not in ("gaussian", "uniform", "ball"):
                return None
            source["root"]["width"] = features
    elif topology in ("source-root-network", "prototype-root-network", "network-innovations"):
        nested = construction_family_mechanism(source["source"])
        if nested is None:
            return None
        source["source"] = nested["construction"]["controls"]["source"]
        if topology == "source-root-network":
            source["profile"]["width"] = features
            if source["profile"]["families"]:
                source["profile"]["families"] = {
                    "$dimension": "repeat-features",
                    "pattern": source["profile"]["families"],
                }
            source["modes"] = {"$dimension": "repeat-features", "pattern": source["modes"]}
            source["root_seed"] = "construction"
        elif topology == "prototype-root-network":
            if source["lifecycle"] != "frozen-independent-prototype-bank-r0-v1":
                return None
            source["bank_seed"] = "construction"
        elif source.get("plan") is not None:
            return None  # An authored stage plan has fixed channel geometry.
    elif topology in ("sampled-converted", "gamma-converted"):
        wrapper = source["request"]
        if topology == "gamma-converted" and wrapper.get("target_prior") is not None:
            return None  # The source owns target cardinality; no implicit fixed-class override.
        template = wrapper["template"] if topology == "gamma-converted" else wrapper
        for field in ("rows", "context_rows", "split"):
            template[field] = {"$dimension": field}
        template["vocabularies"] = {
            "$dimension": "repeat-features",
            "pattern": template["vocabularies"],
        }
        template["target_vocabulary"] = {"$dimension": "target-vocabulary"}
        if topology == "gamma-converted":
            wrapper["feature_priors"] = {
                "$dimension": "repeat-features",
                "pattern": wrapper["feature_priors"],
            }
    else:
        return None
    fresh = per_task_construction(GraphConstruction(json.dumps(source), 0))
    return {"construction": {"controls": json.loads(fresh.controls_json), "seed": 0}}
