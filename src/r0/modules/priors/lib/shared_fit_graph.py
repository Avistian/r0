"""Frozen sibling mechanisms fitted against one explicit shared synthetic table."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from r0.modules.priors.lib.fitted_tree_records import FrozenFittedTreeFunction
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.shared_fit_backend import (
    SharedFitFunction,
    SharedFitPlan,
    admit_shared_backend,
    fit_shared_backend,
    plan_contract,
    seed_width,
    validate_shared_backend,
)
from r0.modules.priors.lib.shared_fit_population import SharedFitPopulation
from r0.modules.priors.lib.shared_fit_resampling import (
    SharedFitResampling,
    SharedFitResamplingPrior,
)
from r0.modules.priors.lib.weight_geometry import Matrix, matrix_shape
from r0.modules.priors.lib.xgboost_vector import FrozenXGBoostVector


def shared_fit_parent_identity(recipe: FunctionalCausalRecipe, node: int) -> str:
    if (
        type(recipe) is not FunctionalCausalRecipe
        or type(node) is not int
        or not 0 < node < len(recipe.nodes)
    ):
        raise ValueError("shared fitting requires a functional skeleton and nonroot node")
    parents = recipe.nodes[node].parents
    if not parents:
        raise ValueError("shared fitting requires explicit parent channels")
    # The complete ancestor prefix binds recursively computed input meanings.
    return record_fingerprint(
        {
            "parents": parents,
            "prefix": [asdict(n) for n in recipe.nodes[: max(parents) + 1]],
            "channels": tuple(recipe.nodes[p].function.output_width for p in parents),
        }
    )


def _backend_seeds(seed: int, node: int, width: int) -> tuple[int, ...]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x534642, node]))
    return tuple(map(int, rng.integers(2**31, size=width)))


@dataclass(frozen=True, slots=True)
class SharedPopulationNodeFit:
    node: int
    plan: SharedFitPlan
    population_identity: str
    indices: tuple[int, ...]
    inputs: Matrix
    targets: Matrix
    function: SharedFitFunction
    backend_seeds: tuple[int, ...]
    backend_parameters: tuple[str, ...]
    backend_version: str
    model_json: str = ""


def _admit(
    recipe: FunctionalCausalRecipe,
    pool: SharedFitPopulation,
    plans: tuple[tuple[int, SharedFitPlan], ...],
) -> None:
    if type(recipe) is not FunctionalCausalRecipe or type(pool) is not SharedFitPopulation:
        raise ValueError("shared fitting requires explicit skeleton and population")
    admit_function_metadata(asdict(pool), recipe.limits)
    if type(plans) is not tuple or not 2 <= len(plans) <= 128:
        raise ValueError("shared fitting requires two to 128 compatible sibling nodes")
    indices = tuple(index for index, _ in plans)
    if any(
        type(i) is not int or not 0 < i < len(recipe.nodes) for i in indices
    ) or indices != tuple(sorted(set(indices))):
        raise ValueError("shared fitting nodes must be unique and ordered")
    parents = recipe.nodes[indices[0]].parents
    for index, plan in plans:
        contract = plan_contract(plan)
        node = recipe.nodes[index]
        if (
            node.parents != parents
            or any(p in indices for p in parents)
            or node.pipeline is not None
            or (node.function.input_width, node.function.output_width)
            != (plan.input_width, plan.output_width)
            or contract
            != (pool.plan.input_width, pool.plan.output_width, pool.plan.task, pool.plan.classes)
            or shared_fit_parent_identity(recipe, index) != pool.parent_identity
        ):
            raise ValueError(
                "shared population parent, schema, geometry or target contract differs"
            )
        admit_shared_backend(plan, recipe.limits)
    cells = pool.plan.rows * (pool.plan.input_width + pool.plan.output_width)
    cells += sum(p.rows * (p.input_width + plan_contract(p)[1]) for _, p in plans)
    recipe.limits.admit_dimensions(
        tuple(n.function.output_width for n in recipe.nodes),
        tuple(n.parents for n in recipe.nodes),
        rows=recipe.task.rows,
        calibration_rows=max(pool.plan.rows, *(p.rows for _, p in plans)),
        features=recipe.task.features,
        outputs=len(recipe.target),
        extra_parameters=recipe.admit()["parameters"]
        + 12 * cells
        + 1000 * len(plans)
        + sum(admit_shared_backend(p, recipe.limits) for _, p in plans),
    )


@dataclass(frozen=True, slots=True)
class SharedPopulationGraph:
    source: FunctionalCausalRecipe
    population: SharedFitPopulation
    resampling: SharedFitResampling
    fits: tuple[SharedPopulationNodeFit, ...]
    seed: int = 0
    resampling_prior: SharedFitResamplingPrior | None = None
    version: str = "shared-population-graph-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "shared-population-graph-r0-v1"
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**63
            or type(self.resampling) is not SharedFitResampling
            or type(self.fits) is not tuple
            or any(type(f) is not SharedPopulationNodeFit for f in self.fits)
        ):
            raise ValueError("invalid shared fitting envelope")
        if self.resampling_prior is not None and (
            type(self.resampling_prior) is not SharedFitResamplingPrior
            or self.resampling_prior.sample(self.resampling.seed) != self.resampling
        ):
            raise ValueError("resampling realization differs from retained prior")
        _admit(self.source, self.population, tuple((f.node, f.plan) for f in self.fits))
        for fit in self.fits:
            indices = self.resampling.indices(self.population.plan.rows, fit.node)
            if (
                fit.population_identity != self.population.identity
                or fit.plan.rows != self.resampling.rows
                or fit.indices != indices
                or type(fit.indices) is not tuple
                or any(type(i) is not int for i in fit.indices)
                or fit.inputs != tuple(self.population.inputs[i] for i in indices)
                or fit.targets != tuple(self.population.targets[i] for i in indices)
                or matrix_shape(fit.inputs) != (fit.plan.rows, fit.plan.input_width)
                or matrix_shape(fit.targets) != (fit.plan.rows, plan_contract(fit.plan)[1])
                or type(fit.backend_seeds) is not tuple
                or any(type(s) is not int for s in fit.backend_seeds)
                or fit.backend_seeds != _backend_seeds(self.seed, fit.node, seed_width(fit.plan))
                or type(fit.function) not in (FrozenFittedTreeFunction, FrozenXGBoostVector)
                or (fit.function.input_width, fit.function.output_width)
                != (fit.plan.input_width, fit.plan.output_width)
                or type(fit.backend_version) is not str
                or not fit.backend_version
                or type(fit.backend_parameters) is not tuple
                or len(fit.backend_parameters) != seed_width(fit.plan)
                or any(type(p) is not str for p in fit.backend_parameters)
            ):
                raise ValueError("shared fit receipt differs from retained population or streams")
            validate_shared_backend(
                fit.plan,
                fit.function,
                fit.backend_seeds,
                fit.backend_parameters,
                fit.targets,
                fit.backend_version,
                fit.model_json,
                self.source.limits,
            )
        admit_function_metadata(asdict(self), self.source.limits)
        self.runtime.admit()

    @property
    def task(self):
        return self.source.task

    @property
    def limits(self):
        return self.source.limits

    @property
    def runtime(self) -> FunctionalCausalRecipe:
        nodes = list(self.source.nodes)
        for fit in self.fits:
            nodes[fit.node] = replace(nodes[fit.node], function=fit.function)
        return replace(self.source, nodes=tuple(nodes))


def fit_shared_population_graph(
    recipe: FunctionalCausalRecipe,
    population: SharedFitPopulation,
    plans: tuple[tuple[int, SharedFitPlan], ...],
    *,
    resampling: SharedFitResampling,
    seed: int,
    resampling_prior: SharedFitResamplingPrior | None = None,
) -> SharedPopulationGraph:
    """Independent backend streams share tables, never a promised function value."""
    _admit(recipe, population, plans)
    if (
        type(seed) is not int
        or not 0 <= seed < 2**63
        or type(resampling) is not SharedFitResampling
    ):
        raise ValueError("shared fitting requires explicit bounded seeds and resampling")
    if resampling_prior is not None and (
        type(resampling_prior) is not SharedFitResamplingPrior
        or resampling_prior.sample(resampling.seed) != resampling
    ):
        raise ValueError("shared fitting resampling differs from retained prior")
    # Admit all row policies before any backend invocation.
    rows = [resampling.indices(population.plan.rows, index) for index, _ in plans]
    if any(plan.rows != resampling.rows for _, plan in plans):
        raise ValueError("shared fit plan rows differ from outer resampling")
    fits: list[SharedPopulationNodeFit] = []
    for (index, plan), indices in zip(plans, rows, strict=True):
        inputs = tuple(population.inputs[i] for i in indices)
        targets = tuple(population.targets[i] for i in indices)
        seeds = _backend_seeds(seed, index, seed_width(plan))
        function, parameters, backend_version, model_json = fit_shared_backend(
            plan, inputs, targets, seeds, recipe.limits
        )
        fits.append(
            SharedPopulationNodeFit(
                index,
                plan,
                population.identity,
                indices,
                inputs,
                targets,
                function,
                seeds,
                parameters,
                backend_version,
                model_json,
            )
        )
    return SharedPopulationGraph(
        recipe, population, resampling, tuple(fits), seed, resampling_prior
    )
