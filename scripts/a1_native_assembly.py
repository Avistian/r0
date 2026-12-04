"""Bounded authored A1 component composition, native Dirichlet arithmetic and delivery."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def request(kind):
    classes = 0 if kind == "regression" else 2 if kind == "binary" else 3
    domain = p.NativeDomainPrior(
        kinds=("categorical",),
        cardinalities=(3,),
        emissions=("softmax",),
        frequency_laws=("dirichlet",),
        concentration=(0.7, 0.7),
        temperature=(1.0, 1.0),
    )
    target = (
        p.NativeDomainPrior(kinds=("continuous",))
        if not classes
        else p.NativeDomainPrior(
            kinds=("binary",) if classes == 2 else ("categorical",),
            cardinalities=(classes,),
            emissions=("softmax",),
            frequency_laws=("dirichlet",),
            concentration=(0.7, 0.7),
            temperature=(1.0, 1.0),
        )
    )
    linear = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    topology = p.sample_cauchy_graph(p.CauchyGraphPrior(4, 0.0), rng=np.random.default_rng(31))
    continuous = p.NativeDomainPrior(kinds=("continuous",))
    source = p.NativeVectorGraphRequest(
        parents=topology.parents,
        domains=(
            (continuous, continuous),
            (domain, continuous),
            (continuous, continuous),
            (target, continuous),
        ),
        observed=((1, 0),),
        target=(3, 0),
        rows=32,
        context_rows=16,
        calibration_rows=8,
        function_prior=linear,
        root_prior=p.JointRootPrior(families=("gaussian",), function=linear),
        mode="local",
        categorical_policy="refresh",
    )
    graph = p.sample_native_vector_graph(
        source,
        named_rng=np.random.default_rng(32),
        raw_rng=np.random.default_rng(33),
        calibration_rng=np.random.default_rng(34),
        fit_rng=np.random.default_rng(35),
    )
    graph.validate_replay()
    return (
        {
            "recipe": asdict(graph.recipe),
            "seed": 19,
            "count": 2,
            "group_size": 1,
            "max_seconds": 180,
            "max_bytes": 32000000,
        },
        graph,
        topology,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for kind in ("regression", "binary", "multiclass"):
        raw, graph, topology = request(kind)
        (args.out / f"{kind}.json").write_text(json.dumps(raw, indent=2) + "\n")
        req = g.request_from_dict(raw)
        root = args.out / kind
        result = g.run_generation(req, root)
        assert result.completed == 2
        assert result.failed == 0
        with g.OnlineDatasetStream(req) as stream:
            for path in sorted(root.rglob("data-*.zip")):
                task = next(g.load_group(path))
                item = next(stream)
                torch.testing.assert_close(task.inputs, item.task.inputs, rtol=0, atol=0)
                torch.testing.assert_close(task.targets, item.task.targets, rtol=0, atol=0)
                assert task.recipe_json == item.task.recipe_json
                frozen = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
                runtime = frozen
                assert isinstance(runtime, p.NativeVectorRecipe)
                domain_rows = []
                for node_index, node in enumerate(runtime.nodes):
                    for variable, domain in enumerate(node.domains):
                        if not isinstance(domain, p.FrequencyVariableDomain):
                            continue
                        plan = graph.domains[node_index].variables[variable]
                        draw = next(
                            r
                            for r in graph.raw
                            if r.owner == plan.operation and r.role == "frequency"
                        )
                        values = np.asarray(draw.values)
                        expected = values / values.sum()
                        np.testing.assert_array_equal(expected, domain.frequencies)
                        domain_rows.append(
                            {
                                "node": node_index,
                                "variable": variable,
                                "gamma": values.tolist(),
                                "mass": list(domain.frequencies),
                                "declared_width": len(domain.vocabulary),
                            }
                        )
                card = json.loads(task.mechanism_json)
                probability_error = None
                label_match = None
                if kind != "regression":
                    n, v = runtime.target
                    domain = runtime.nodes[n].domains[v]
                    scores = task.scores.numpy()
                    mass = np.array(domain.frequencies)
                    unnormalized = (
                        np.exp((scores - scores.max(axis=1, keepdims=True)) / domain.temperature)
                        * mass
                    )
                    probability = unnormalized / unnormalized.sum(axis=1, keepdims=True)
                    np.testing.assert_allclose(
                        task.probabilities.numpy(), probability, rtol=1e-13, atol=1e-14
                    )
                    u = np.array(card["native_emissions"][f"{n}:{v}"]["uniforms"])
                    cdf = probability.cumsum(axis=1)
                    cdf[:, -1] = 1.0
                    labels = (u[:, None] >= cdf).sum(axis=1)
                    np.testing.assert_array_equal(task.targets.numpy(), labels)
                    probability_error = float(
                        np.max(np.abs(task.probabilities.numpy() - probability))
                    )
                    label_match = True
                row = {
                    "task_type": kind,
                    "task_id": item.task_id,
                    "domain_draws": domain_rows,
                    "topology_parents": topology.parents,
                    "construction_replay": "PASS",
                    "probability_max_error": probability_error,
                    "categorical_labels_match": label_match,
                    "observed_class_counts": None
                    if not task.classes
                    else np.bincount(task.targets.numpy(), minlength=len(task.classes)).tolist(),
                    "saved_online": "PASS",
                }
                rows.append(row)
                stream.acknowledge(item.task_id, used_for_training=False)
        assert g.run_generation(req, root).attempted == 0
    report = {
        "profile": "a1-native-components-r0-v1",
        "cases": rows,
        "source_equivalence": "NOT_VERIFIED",
        "frequency_semantics": (
            "Dirichlet masses are logit bias parameters; "
            "realized marginal counts need not equal them"
        ),
        "training": "NOT_RUN",
        "resume": "PASS",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Six native Dirichlet composition tasks and independent probability/label equations passed"
    )


if __name__ == "__main__":
    main()
