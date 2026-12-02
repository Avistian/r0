"""Source-shaped TabICL tree stages fitted on their actual incoming populations."""

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.sampled_population_xgboost import (
    SampledXGBoostPopulationGraph,
    sample_parameterized_xgboost_population_graph,
)
from r0.modules.priors.lib.tabicl_tree_architecture import (
    TabICLRoot,
    sample_tabicl_tree_architecture,
    validate_tabicl_tree_controls,
)
from r0.modules.priors.lib.xgboost_parameter_sampling import XGBoostParameterPrior
from r0.modules.priors.lib.xgboost_population_plan import PopulationXGBoostPlan

_DEFAULT = CausalLimits()
_RAW = RawDrawLimits()


def sample_tabicl_population_tree_graph(
    task: LinearRecipe,
    *,
    seed: int,
    task_id: int,
    architecture_rng: np.random.Generator,
    parameter_rng: np.random.Generator,
    target_rng: np.random.Generator,
    backend_rng: np.random.Generator,
    population: str = "batch-refit-reference",
    fit_rows: int | None = None,
    noise_std: float = 0.01,
    pre_sample_noise_std: bool = False,
    root: TabICLRoot | None = None,
    limits: CausalLimits = _DEFAULT,
    raw_limits: RawDrawLimits = _RAW,
) -> SampledXGBoostPopulationGraph:
    """Freeze one source-shaped realization at the given fitting identity.

    Batch and support modes generate only that identity; independent-ancestor
    mode requires a different query identity. Actual parents replace independent
    Gaussian fitting inputs. Architecture is retained as realized graph geometry.
    """
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("invalid TabICL fitting identity")
    with raw_transactions(
        dict(
            architecture=architecture_rng,
            parameters=parameter_rng,
            targets=target_rng,
            backend=backend_rng,
        ),
        None,
    ) as (streams, _):
        base, priors = tabicl_population_blueprint(
            task,
            architecture_rng=streams["architecture"],
            population=population,
            fit_rows=fit_rows,
            noise_std=noise_std,
            pre_sample_noise_std=pre_sample_noise_std,
            root=root,
            limits=limits,
            raw_limits=raw_limits,
        )
        return sample_parameterized_xgboost_population_graph(
            base,
            priors,
            population=population,
            seed=seed,
            task_id=task_id,
            parameter_rng=streams["parameters"],
            target_rng=streams["targets"],
            backend_rng=streams["backend"],
            limits=limits,
            raw_limits=raw_limits,
        )


def tabicl_population_blueprint(
    task: LinearRecipe,
    *,
    architecture_rng: np.random.Generator,
    population: str,
    fit_rows: int | None,
    noise_std: float,
    pre_sample_noise_std: bool,
    root: TabICLRoot | None,
    limits: CausalLimits,
    raw_limits: RawDrawLimits,
):
    """Sample architecture and declare node priors without fitting a backend."""
    validate_tabicl_tree_controls(task, noise_std, pre_sample_noise_std, root, limits)
    if (
        population not in ("support-only", "batch-refit-reference", "independent-ancestors")
        or type(raw_limits) is not RawDrawLimits
        or fit_rows is not None
        and type(fit_rows) is not int
    ):
        raise ValueError("invalid TabICL population, fitting identity or controls")
    actual_rows = (
        (128 if fit_rows is None else fit_rows)
        if population == "independent-ancestors"
        else task.context_rows
        if population == "support-only"
        else task.rows
    )
    if (
        fit_rows is not None
        and fit_rows != actual_rows
        or population == "independent-ancestors"
        and actual_rows < 16
    ):
        raise ValueError("TabICL fit rows differ from the selected population")
    outputs = task.classes if task.task_type == "multiclass" else 1
    plan_version = (
        "population-xgboost-hist-large-rows-v1"
        if task.version == "tabicl-large-row-carrier-v1"
        else "population-xgboost-hist-fit-plan-v1"
    )
    PopulationXGBoostPlan(
        input_width=task.features, output_width=outputs, rows=actual_rows, version=plan_version
    )
    base = sample_tabicl_tree_architecture(
        task,
        active=architecture_rng,
        fit_rows=actual_rows,
        noise_std=noise_std,
        pre_sample_noise_std=pre_sample_noise_std,
        root=root,
        limits=limits,
    )
    priors = tuple(
        (
            index,
            XGBoostParameterPrior(
                PopulationXGBoostPlan(
                    input_width=node.function.input_width,
                    output_width=node.function.output_width,
                    rows=actual_rows,
                    version=plan_version,
                ),
                raw_limits=raw_limits,
                version="population-xgboost-parameter-prior-v1",
            ),
        )
        for index, node in enumerate(base.nodes[1:], 1)
    )
    return base, priors
