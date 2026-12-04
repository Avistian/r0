"""Whole same-family mechanism redraws with explicit r0 hyperprior/calibration laws."""

import math
from dataclasses import dataclass

import numpy as np

from r0.modules.priors.lib.causal_intervention_records import (
    CausalInterventionRecipe,
    SoftIntervention,
)
from r0.modules.priors.lib.full_hyperprior_custody import validate_full_function_custody
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.joint_function_admission import (
    admit_discretization_function,
    admit_em_function,
    admit_matrix_function,
    admit_mlp_function,
    admit_product_function,
    admit_rff_function,
    admit_tree_function,
    function_record_cost,
)
from r0.modules.priors.lib.joint_function_plans import JointFunctionPlan
from r0.modules.priors.lib.joint_function_prior import JointFunctionPrior
from r0.modules.priors.lib.joint_function_realization import (
    JointMatrixFunctionRealization,
    JointProductFunctionRealization,
    JointRFFFunctionRealization,
    NonProductJointFunctionRealization,
    materialize_joint_function,
)
from r0.modules.priors.lib.joint_function_sampling import sample_joint_function
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord

type FullRealization = NonProductJointFunctionRealization | JointProductFunctionRealization

_FAMILIES = {
    "frozen-linear-function-v1": "lin",
    "frozen-quadratic-function-v1": "quad",
    "frozen-rff-function-v1": "gp",
    "frozen-oblivious-tree-function-v1": "tree",
    "frozen-discretization-function-v1": "disc",
    "frozen-em-function-v1": "em",
    "frozen-mlp-function-v1": "mlp",
    "frozen-product-function-v1": "prod",
    "frozen-kumo-product-function-v1": "prod",
}
_ADMIT = {
    "lin": admit_matrix_function,
    "quad": admit_matrix_function,
    "gp": admit_rff_function,
    "tree": admit_tree_function,
    "disc": admit_discretization_function,
    "em": admit_em_function,
    "mlp": admit_mlp_function,
    "prod": admit_product_function,
}


def _rng(seed: int, role: int, node: int = 0) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([0x54414653, seed, role, node]))


def _plan(
    base: FunctionalCausalRecipe,
    priors: tuple[JointFunctionPrior, ...],
    seed: int,
    calibration_rows: int,
    version: str,
) -> tuple[tuple[int, ...], tuple[JointFunctionPlan, ...], tuple[JointOperationRegistry, ...]]:
    if (
        type(base) is not FunctionalCausalRecipe
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or type(calibration_rows) is not int
        or not 2 <= calibration_rows <= 20000
        or type(priors) is not tuple
        or any(type(p) is not JointFunctionPrior for p in priors)
        or version
        not in ("full-hyperprior-intervention-r0-v1", "full-hyperprior-intervention-r0-v2")
        or version == "full-hyperprior-intervention-r0-v1"
        and (
            len({i for i, _ in base.target}) != 1
            or any(n.function.output_width != 1 or n.pipeline is not None for n in base.nodes)
        )
    ):
        raise ValueError(
            "full hyperprior policy requires explicit priors and supported version; "
            "v1 requires scalar graph, one label and no pipelines"
        )
    labels = {i for i, _ in base.target}
    eligible = tuple(i for i in range(len(base.nodes)) if i not in labels)
    if not eligible or len(priors) != len(eligible):
        raise ValueError("every non-label node requires its complete same-family prior")
    base.admit(evaluation_rows=max(base.task.rows, calibration_rows))
    function_record_cost((base, priors), base.limits)
    for node, prior in zip(eligible, priors, strict=True):
        family = _FAMILIES.get(base.nodes[node].function.version)
        choices = prior.request().choices
        if len(choices) != 1 or prior.family(choices[0]) != family:
            raise ValueError("whole hyperprior must retain each original mechanism family")
        if family == "prod" and prior.kumo_product != (
            base.nodes[node].function.version == "frozen-kumo-product-function-v1"
        ):
            raise ValueError("product child-family law must retain the original product family")
    order = _rng(seed, 0).permutation(len(eligible))
    selected = tuple(eligible[int(i)] for i in order[: math.ceil(0.05 * len(eligible))])
    plans_list: list[JointFunctionPlan] = []
    registries_list: list[JointOperationRegistry] = []
    for node in selected:
        context = JointSamplingContext(_rng(seed, 1, node), mode="global")
        plans_list.append(
            sample_joint_function(
                context,
                f"node-{node}",
                input_width=base.nodes[node].function.input_width,
                output_width=base.nodes[node].function.output_width,
                calibration_rows=calibration_rows,
                prior=priors[eligible.index(node)],
            )
        )
        registries_list.append(context.freeze_registry())
    plans, registries = tuple(plans_list), tuple(registries_list)
    reports = tuple(
        _ADMIT[p.family](p, r.decisions, base.limits)
        for p, r in zip(plans, registries, strict=True)
    )
    numbers, storage = function_record_cost((base, priors, plans, registries), base.limits)
    # Plan sampling consumes only private keyed streams. Admit the complete selected
    # construction before any matrices, fitted functions or calibration arrays exist.
    if (
        4 * numbers + 4 * sum(r["parameters"] for r in reports) > base.limits.parameters
        or 4 * storage
        + 4 * sum(r["estimated_working_bytes"] for r in reports)
        + base.admit()["estimated_working_bytes"]
        > base.limits.working_bytes
    ):
        raise ValueError("full hyperprior aggregate construction exceeds declared limits")
    return selected, plans, registries


@dataclass(frozen=True, slots=True)
class FullHyperpriorInterventionRecipe:
    base: FunctionalCausalRecipe
    priors: tuple[JointFunctionPrior, ...]
    seed: int
    calibration_rows: int
    selected: tuple[int, ...]
    registries: tuple[JointOperationRegistry, ...]
    realizations: tuple[FullRealization, ...]
    raw: tuple[tuple[RawDrawRecord, ...], ...]
    calibration_law: str = "independent-standard-normal-r0-v1"
    version: str = "full-hyperprior-intervention-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version
            not in ("full-hyperprior-intervention-r0-v1", "full-hyperprior-intervention-r0-v2")
            or self.calibration_law != "independent-standard-normal-r0-v1"
            or type(self.realizations) is not tuple
            or type(self.raw) is not tuple
            or len(self.raw) != len(self.realizations)
        ):
            raise ValueError(
                "full hyperprior receipt requires its explicit version and calibration law"
            )
        selected, plans, registries = _plan(
            self.base, self.priors, self.seed, self.calibration_rows, self.version
        )
        if (
            self.selected != selected
            or self.registries != registries
            or len(self.realizations) != len(plans)
        ):
            raise ValueError("full hyperprior selection or complete plans differ from keyed replay")
        for node, plan, realization, registry in zip(
            selected, plans, self.realizations, registries, strict=True
        ):
            if realization.plan != plan or type(realization.function) is not type(
                self.base.nodes[node].function
            ):
                raise ValueError(
                    "full hyperprior replacement changed family or sampled architecture"
                )
            realization.validate(registry.decisions)
            validate_full_function_custody(
                realization,
                self.raw[self.selected.index(node)],
                registry,
                streams={"raw": _rng(self.seed, 3, node), "fit": _rng(self.seed, 4, node)},
                limits=self.base.limits,
            )
            if not isinstance(
                realization, (JointMatrixFunctionRealization, JointRFFFunctionRealization)
            ):
                sample = realization.calibration
                if sample is not None:
                    expected = _rng(self.seed, 2, node).normal(
                        size=(self.calibration_rows, plan.input_width)
                    )
                    if sample.identity != f"full-hyperprior-node-{node}" or not np.array_equal(
                        np.asarray(sample.sample), expected
                    ):
                        raise ValueError(
                            "full hyperprior calibration differs from independent keyed population"
                        )
        self.runtime.admit()
        count, storage = function_record_cost(self, self.base.limits)
        report = self.runtime.admit()
        if (
            count + report["parameters"] > self.base.limits.parameters
            or 4 * storage + report["estimated_working_bytes"] > self.base.limits.working_bytes
        ):
            raise ValueError("full hyperprior retained envelope exceeds declared limits")

    @property
    def task(self):
        return self.base.task

    @property
    def runtime(self) -> CausalInterventionRecipe:
        return CausalInterventionRecipe(
            self.base,
            tuple(
                SoftIntervention(node, function=value.function)
                for node, value in zip(self.selected, self.realizations, strict=True)
            ),
            mode="population",
            population=1,
        )


def sample_full_hyperprior_intervention(
    base: FunctionalCausalRecipe,
    priors: tuple[JointFunctionPrior, ...],
    *,
    seed: int,
    calibration_rows: int = 16,
    version: str = "full-hyperprior-intervention-r0-v1",
) -> FullHyperpriorInterventionRecipe:
    """Resample complete family priors; never infer or preserve the old architecture.

    Priors are ordered by non-label node index. TAFFY specifies selection/family
    retention, but not these distributions: supplied JointFunctionPrior laws and
    independent Gaussian calibration are explicit r0 choices, not TAFFY replicas.
    Version one retains scalar, single-label, pipeline-free admission. Version two
    preserves each equation width and frozen pipeline and protects all target
    nodes. It changes only the same-family function, not pipeline calibration.
    No caller RNG is mutated. Refusals are final, with no retry or repair.
    """
    selected, plans, registries = _plan(base, priors, seed, calibration_rows, version)
    realized: list[FullRealization] = []
    raw: list[tuple[RawDrawRecord, ...]] = []
    remaining_numbers = base.limits.parameters
    remaining_bytes = base.limits.working_bytes
    for node, plan, registry in zip(selected, plans, registries, strict=True):
        ledger = RawDrawLedger(
            limits=RawDrawLimits(numbers=remaining_numbers, working_bytes=remaining_bytes)
        )
        with ledger.transactions({"raw": _rng(seed, 3, node), "fit": _rng(seed, 4, node)}) as (
            streams,
            capture,
        ):
            realized.append(
                materialize_joint_function(
                    plan,
                    registry.decisions,
                    rng=streams["raw"],
                    fit_rng=streams["fit"],
                    calibration=_rng(seed, 2, node).normal(
                        size=(calibration_rows, plan.input_width)
                    ),
                    calibration_id=f"full-hyperprior-node-{node}",
                    limits=base.limits,
                    capture=capture,
                )
            )
        draws = ledger.freeze()
        raw.append(draws)
        numbers, storage = function_record_cost(draws, base.limits)
        remaining_numbers -= numbers
        remaining_bytes -= storage
        if min(remaining_numbers, remaining_bytes) <= 0:
            raise ValueError("full hyperprior cumulative raw custody exceeds limits")
    return FullHyperpriorInterventionRecipe(
        base,
        priors,
        seed,
        calibration_rows,
        selected,
        registries,
        tuple(realized),
        tuple(raw),
        version=version,
    )
