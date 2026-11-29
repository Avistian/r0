"""Explicit joint source/observation cells with independent per-task policy draws."""

import json
from dataclasses import asdict, replace

from r0.modules import priors as p
from r0.modules.generation.lib.campaign_templates import campaign_request
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.observation_sampling import SampledObservationRequest
from r0.modules.generation.lib.requests import RunRequest
from r0.modules.priors.lib.observation_hyperprior import (
    ObservationHyperprior,
    ObservationParameterPrior,
    ObservationRegime,
)
from r0.modules.priors.lib.simulator_driver import SimulatorDriver

_MODES = ("mcar", "block", "mar", "mnar-self")
_POPULATIONS = ("support-only", "batch-refit-reference", "mixed-independent")


def _source(
    family: str, task: p.LinearRecipe, seed: int, limits: p.CausalLimits | None
) -> RunRequest:
    if family in ("polynomial", "dense"):
        return campaign_request(
            "analytic" if family == "polynomial" else "network",
            family,
            task,
            seed=seed,
            variant=0,
            causal_limits=limits,
        )
    population = family.removeprefix("forest-")
    # An extra unobserved root coordinate supplies an actual hidden driver.
    width = task.features + 1
    identity = tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
    skeleton = p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(identity), p.JointRootBase("gaussian", width)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0,) * width,))),
        ),
        tuple((0, i) for i in range(task.features)),
        ((1, 0),),
        limits or p.CausalLimits(),
    )
    base = p.PopulationForestSamplingPlan(
        input_width=width,
        rows=task.context_rows
        if population == "support-only"
        else task.rows
        if population == "batch-refit-reference"
        else 32,
        depth=3,
        estimators=3,
    )
    law = p.FittedParameterLaw
    prior = p.PopulationForestSamplingParameterPrior(
        base=base,
        population=population,
        laws=(
            ("family", law(kind="categorical", values=("rf", "extra_trees"))),
            ("estimators", law(kind="integer-uniform", low=2, high=5)),
            ("max_samples", law(kind="uniform", low=0.25, high=1.0)),
            ("max_features", law(kind="categorical", values=(1, 0.5, "sqrt", "all"))),
        ),
    )
    controls = {
        "topology": "sampled-population-fitted",
        "skeleton": asdict(skeleton),
        "fits": [{"node": 1, "prior": asdict(prior)}],
        "population": population,
        "mixed": asdict(p.MixedFitPopulation(categorical_fraction=(0.0, 0.0)))
        if population == "mixed-independent"
        else None,
    }
    return RunRequest(
        task,
        seed,
        1,
        max_seconds=120,
        max_bytes=256 * 1024**2,
        group_size=8,
        causal_limits=limits,
        construction=GraphConstruction(json.dumps(controls, sort_keys=True), seed),
    )


def _regime(mode: str, task: p.LinearRecipe, seed: int) -> ObservationRegime:
    logistic = mode in ("mar", "mnar-self", "mnar-latent")
    columns = tuple(range(task.features - 1 if mode == "mar" else task.features))
    plan = p.MissingnessPlan(
        mode,
        columns,
        probability=None if logistic else 0.2,
        drivers=(task.features - 1,) if mode == "mar" else (),
        coefficients=(0.5,) if mode == "mar" else (),
        intercept=-1.5 if logistic else 0.0,
        block_rows=4 if mode == "block" else 1,
    )
    # Latent templates are compiled after the hidden simulator coordinate is bound.
    template = {
        "plan": asdict(plan),
        "seed": seed,
        "target_noise": asdict(p.TargetNoisePlan("gaussian", scale=0.1)),
    }
    if mode == "mnar-latent":
        template["simulator_driver"] = asdict(SimulatorDriver("root-0", task.features))
    path = (
        ("plan", "coefficients", 0)
        if mode == "mar"
        else ("plan", "slope")
        if logistic
        else ("plan", "probability")
    )
    parameter = ObservationParameterPrior(
        "severity",
        (path, ("target_noise", "scale")),
        p.NetworkScalarPrior(
            "uniform", low=0.2 if logistic else 0.05, high=2.0 if logistic else 0.4
        ),
    )
    return ObservationRegime(mode, json.dumps(template, sort_keys=True), (parameter,))


def observation_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    cells: list[CoverageStratum] = []
    for family in ("polynomial", "dense", *(f"forest-{mode}" for mode in _POPULATIONS)):
        for shape, rows, context, features in (("small", 32, 8, 2), ("broad", 128, 32, 4)):
            task = p.LinearRecipe(
                rows=rows,
                context_rows=context,
                features=features,
                signal_features=features,
                active_features=features,
            )
            source = _source(family, task, seed, limits)
            modes = (
                *_MODES,
                "sampled-mix",
                *(("mnar-latent",) if family.startswith("forest-") else ()),
            )
            for mode in modes:
                regimes = (
                    tuple(_regime(m, task, seed) for m in _MODES)
                    if mode == "sampled-mix"
                    else (_regime(mode, task, seed),)
                )
                weights = (0.4, 0.2, 0.2, 0.2) if mode == "sampled-mix" else (1.0,)
                observation = SampledObservationRequest(
                    ObservationHyperprior(regimes, weights), selection_seed=seed
                )
                shape_key = f"{shape}-{mode}"
                cells.append(
                    CoverageStratum(
                        f"observation-policy.{family}.{shape_key}",
                        replace(source, observation=observation),
                        minimum=minimum,
                        tags=(
                            ("campaign", version),
                            ("group", "observation-policy"),
                            ("family", family),
                            ("shape", shape_key),
                            ("task", "regression"),
                            ("missingness", mode),
                            ("provenance", "r0-joint-observation-portfolio"),
                        ),
                    )
                )
    return tuple(cells)
