"""Actual-population typed graph cells, with explicit first/warm-up lifecycles."""

import json
from dataclasses import asdict

from r0.modules import priors as p
from r0.modules.generation.lib.campaign_templates import FUNCTIONS
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.requests import RunRequest


def batch_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    modes = (
        "neighbor_id",
        "neighbor_disc",
        "neighbor_func",
        "neighbor_int",
        "softmax_id",
        "softmax_disc",
        "softmax_int",
    )
    strata: list[CoverageStratum] = []
    for index, family in enumerate(FUNCTIONS):
        # These bounded explicit pilot sizes are not source hyperprior defaults.
        functions = p.JointFunctionPrior(
            functions=family,
            frequencies=8,
            max_discretization_cardinality=8,
            discretization_centers=4,
            matrix=p.JointMatrixPrior(families=("gaussian",)),
        )
        roots = p.JointRootPrior(families=("gaussian",), function=functions)
        for warmup in (False, True):
            lifecycle = "warmup" if warmup else "first"
            for task_type, classes in (("regression", 0), ("binary", 2), ("multiclass", 3)):
                source = p.ConvertedGraphRequest(
                    topology=p.CauchyGraphPrior(nodes=3, offset=0.0),
                    vocabularies=(("a", "b", "c"), ()),
                    target_vocabulary=tuple(str(i) for i in range(classes)),
                    rows=16,
                    context_rows=8,
                    calibration_rows=16,
                    width_prior=p.JointWidthPrior(low=1, high=2),
                    function_prior=functions,
                    root_prior=roots,
                    pipeline_prior=p.JointPipelinePrior(gaussian_noise=True),
                    converter_prior=p.CategoricalConverterPrior(
                        modes=(modes[index % len(modes)],),
                        function=functions,
                        embeddings=roots,
                    ),
                    limits=limits or p.CausalLimits(),
                )
                controls = {
                    "topology": "actual-typed-batch-graph",
                    "request": asdict(source),
                    "ensure_iid": warmup,
                }
                request = RunRequest(
                    source.task(),
                    seed=seed,
                    count=1,
                    group_size=1,
                    max_seconds=120,
                    max_bytes=256 * 1024**2,
                    causal_limits=limits,
                    construction=GraphConstruction(json.dumps(controls), seed=seed),
                )
                strata.append(
                    CoverageStratum(
                        f"actual-batch.{family}-{lifecycle}.{task_type}",
                        request,
                        minimum=minimum,
                        tags=(
                            ("campaign", version),
                            ("group", "actual-batch"),
                            ("family", f"{family}-{lifecycle}"),
                            ("shape", task_type),
                            ("task", task_type),
                            ("missingness", "none"),
                            ("provenance", "source-lifecycle-r0"),
                        ),
                    )
                )
    return tuple(strata)
