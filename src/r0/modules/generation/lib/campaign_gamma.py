"""Explicit Gamma vocabulary and independent-prototype campaign allocations."""

import json
from dataclasses import asdict

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.requests import RunRequest
from r0.modules.generation.lib.task_construction import per_task_construction

_MODES = (
    "neighbor_id",
    "neighbor_disc",
    "neighbor_func",
    "neighbor_int",
    "softmax_id",
    "softmax_disc",
    "softmax_int",
)
_LAWS = ("normal", "uniform", "laplace", "student_t")


def gamma_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    root = p.JointRootPrior(families=("gaussian",), function=functions)
    families = (
        *((mode, "", "") for mode in _MODES),
        *(
            (f"prototype-{center}-{embedding}", center, embedding)
            for center in _LAWS
            for embedding in _LAWS
        ),
    )
    cells: list[CoverageStratum] = []
    for family, center, embedding in families:
        for rounding in ("nearest-even", "floor", "ceil"):
            for classification in (False, True):
                for regime, rows, context, features, width, shape, rate, maximum in (
                    ("small", 32, 8, 2, 2, 1.0, 2.0, 16),
                    ("broad", 128, 32, 4, 4, 3.0, 0.75, 32),
                ):
                    prior = p.GammaCardinalityPrior(shape, rate, maximum, rounding)
                    converter = (
                        p.PrototypeConverterPrior(
                            width=width, center_law=center, embedding_law=embedding
                        )
                        if center
                        else p.CategoricalConverterPrior(
                            modes=(family,), function=functions, embeddings=root
                        )
                    )
                    template = p.ConvertedGraphRequest(
                        p.AttachmentGraphPrior(nodes=features),
                        tuple(("a", "b") if i % 2 == 0 else () for i in range(features)),
                        ("no", "yes") if classification else (),
                        rows=rows,
                        context_rows=context,
                        calibration_rows=32,
                        width_prior=p.JointWidthPrior(low=1, high=4),
                        function_prior=functions,
                        root_prior=root,
                        converter_prior=converter,
                        pipeline_prior=p.JointPipelinePrior(
                            channel_importance=False,
                            l2_normalization=False,
                            converter=p.JointNumericalConverterPrior(
                                allow_kumaraswamy=False, allow_activation=False
                            ),
                        ),
                        limits=limits or p.CausalLimits(),
                    )
                    request = p.GammaConvertedRequest(
                        template,
                        tuple(prior if i % 2 == 0 else None for i in range(features)),
                        prior if classification else None,
                    )
                    construction = per_task_construction(
                        GraphConstruction(
                            json.dumps(
                                {"topology": "gamma-converted", "request": asdict(request)},
                                sort_keys=True,
                            ),
                            seed,
                        )
                    )
                    task_kind = "sampled-classification" if classification else "regression"
                    shape_key = f"{regime}-{rounding}-{task_kind}"
                    cells.append(
                        CoverageStratum(
                            f"gamma.{family}.{shape_key}",
                            RunRequest(
                                template.task(),
                                seed,
                                1,
                                max_seconds=120,
                                max_bytes=256 * 1024**2,
                                group_size=8,
                                causal_limits=limits,
                                construction=construction,
                            ),
                            minimum=minimum,
                            tags=(
                                ("campaign", version),
                                ("group", "gamma"),
                                ("family", family),
                                ("shape", shape_key),
                                ("task", task_kind),
                                ("missingness", "none"),
                                ("provenance", "r0-gamma-prototype-portfolio"),
                            ),
                        )
                    )
    return tuple(cells)
