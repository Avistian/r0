"""Composable starting controls built from implemented priors, not frozen draws."""

import json
from dataclasses import asdict
from typing import Any

from r0.modules import priors as p
from r0.modules.generation.lib.campaign_templates import ANALYTIC, FUNCTIONS, NETWORKS, TREES
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.task_construction import per_task_construction
from r0.modules.generation.lib.tree_ensemble_prior import TreeEnsemblePrior


def _construction(controls: dict[str, Any], *, fresh: bool = True) -> dict[str, Any]:
    if fresh:
        controls = json.loads(
            per_task_construction(GraphConstruction(json.dumps(controls), 0)).controls_json
        )
    return {"construction": {"controls": controls, "seed": 0}}


def dataset_family_components() -> dict[str, Any]:
    """Editable composition seeds with explicit law ownership and fixed controls.

    This inventory describes components and combinations, not a coverage metric.
    Any other compatible implemented constructor can be supplied to the public
    family API; this catalog is not an allowlist for generation.
    """
    task = {"$dimension": "task"}
    features = {"$dimension": "features"}
    outputs = {"$dimension": "outputs"}
    catalog: dict[str, Any] = {}

    def add(key: str, mechanism: dict[str, Any], sampled: list[str], fixed: list[str]):
        catalog[key] = {"mechanism": mechanism, "sampled": sampled, "fixed_or_missing_law": fixed}

    for name in ANALYTIC:
        add(
            "analytic/" + name,
            {"sampling": {"family": name, "profile": "broad-v1"}},
            ["Existing r0 broad-v1 parameter laws"],
            ["Task noise and separation"],
        )
    for name in ("forward", "layered", "redirection"):
        add(
            "causal/" + name,
            {"sampling": {"family": name, "profile": "causal-activated-v1"}},
            ["Existing causal-activated-v1 graph and activation laws"],
            ["Task noise and separation"],
        )
    function = asdict(p.JointFunctionPrior())
    for name in ("mixed", *FUNCTIONS):
        controls = {
            "topology": "geometry",
            "task": task,
            "nodes": 6,
            "offset": 0,
            "subsample": True,
            "width_prior": asdict(p.JointWidthPrior()),
            "calibration_rows": 64,
            "root_families": ["gaussian", "uniform", "ball", "covariance"],
            "function_prior": {**function, "functions": "default" if name == "mixed" else name},
            "mode": "meta",
        }
        add(
            "graph/" + name,
            _construction(controls),
            [
                "Cauchy edges",
                "Named latent-width prior",
                "Shared root/function preferences",
                "Function parameters",
            ],
            ["Node count, offset, calibration rows", "Function frequencies and discretization cap"],
        )
    geometry = catalog["graph/mixed"]["mechanism"]["construction"]["controls"]["source"]
    for name, topology in (
        ("attachment", p.AttachmentGraphPrior(6)),
        ("motif", p.MotifGraphPrior(2)),
    ):
        controls = {k: v for k, v in geometry.items() if k not in ("nodes", "offset")}
        controls.update(topology=name + "-geometry", topology_prior=asdict(topology))
        add(
            "graph/" + name,
            _construction(controls),
            ["Topology draws", "Named latent-width, root and function priors"],
            ["Topology hyperparameters have no default sampling law"],
        )
    for name in ("mixed", *NETWORKS):
        prior = asdict(
            p.NetworkSamplingRequest(
                2, (16, 16, 1), families=NETWORKS if name == "mixed" else (name,)
            )
        )
        prior.update(input_width=features, widths=[16, 16, outputs])
        controls = {
            "topology": "network",
            "task": task,
            "network_prior": prior,
            "root": {**asdict(p.JointRootBase("gaussian", 2)), "width": features},
        }
        add(
            "network/" + name,
            _construction(controls),
            ["Existing architecture, mask, weight and activation priors"],
            ["Layer widths fixed; choose hyperprior to sample depth/width", "Root family"],
        )
    hyper = asdict(p.NetworkHyperpriorRequest(p.NetworkSamplingRequest(2, (1,))))
    hyper["template"].update(input_width=features, widths=[outputs])
    add(
        "network/hyperprior",
        _construction(
            {
                "topology": "network-hyperprior",
                "task": task,
                "hyperprior": hyper,
                "root": {**asdict(p.JointRootBase("gaussian", 2)), "width": features},
            }
        ),
        ["Existing P1 depth, width and weight-scale hyperpriors", "Network parameter priors"],
        ["Explicit admission caps may refuse draws; no clipping or retry", "Root family"],
    )
    members: list[dict[str, Any]] = []
    for name in TREES:
        prior = asdict(p.TreeExtensionRequest(p.LinearRecipe(), families=(name,)))
        prior["task"] = task
        members.append(prior)
        add(
            "tree/" + name,
            _construction({"topology": "tree-extension", "request": prior}, fresh=False),
            ["Existing tree depth, split and leaf priors"],
            ["Tree prior bounds"],
        )
    add(
        "tree/ensemble",
        _construction(
            {
                "topology": "tree-ensemble",
                "members": members,
                "weights": [],
                "reduction": "mean",
                "prior": asdict(TreeEnsemblePrior(weight_law="dirichlet")),
            },
            fresh=False,
        ),
        ["Member count and selection", "Dirichlet weights", "Tree priors"],
        ["Count bounds and Dirichlet concentration"],
    )
    for source in ("tabiclv2", "mitra2", "extension"):
        add(
            "graph/parents-" + source,
            _construction(
                {**geometry, "composition": asdict(p.ParentCompositionPrior(source=source))}
            ),
            ["Graph/function priors", "Source-specific parent composition and reduction catalogs"],
            ["Mitra2 projection and neural-weight laws are r0 adaptations", "Topology bounds"],
        )
    add(
        "graph/pipeline",
        _construction({**geometry, "pipeline_prior": asdict(p.JointPipelinePrior())}),
        ["Graph/function priors", "Node and channel importance", "Numerical converter priors"],
        ["Pipeline switches", "Topology bounds"],
    )
    from r0.modules.priors.lib.i2_geometry import I2GeometryRequest
    from r0.modules.priors.lib.i2_graph_proposals import I2GraphProposalRequest

    proposals = I2GraphProposalRequest()
    source_geometry = p.GeometryGraphRequest(
        p.CauchyGraphPrior(32, 0.0),
        p.LinearRecipe(features=2, signal_features=2, active_features=2),
    )
    source = asdict(I2GeometryRequest(proposals, source_geometry))
    source["geometry"]["task"] = task
    source["proposals"]["groups"][0]["count"] = features
    source["proposals"]["groups"][1]["count"] = outputs
    add(
        "graph/source-i2",
        _construction(
            {
                "topology": "tabicl-i2-geometry",
                "version": "i2-geometry-construction-r0-v1",
                "task": task,
                "request": source,
                "engine": "PCG64",
            },
            fresh=False,
        ),
        ["I2 named node-count law", "Cauchy edges", "Geometry/root/function priors"],
        [
            "Downstream numerical geometry is an explicit assembly, not full GraphSCM equivalence",
            "Proposal cap and calibration rows",
        ],
    )
    from r0.modules.generation.lib.family_tree_components import family_tree_components

    catalog.update(family_tree_components())
    return catalog
