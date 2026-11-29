"""Subgroup-bound TreeSCM with retained actual-table roots and scalar conversion.

Pinned geometry/laws, NumPy draws and the existing r0 CPU XGBoost settings are
explicit qualifications. No paper shape distribution, split repair or retries.
"""

from dataclasses import dataclass, replace

import numpy as np

from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.sampled_population_xgboost import admit_sampled_population_xgboost
from r0.modules.priors.lib.sampled_source_root_profile import (
    SampledSourceRootProfile,
    sample_source_root_profile,
)
from r0.modules.priors.lib.source_root_batch import SourceRootBatchReference
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_conversion_record import (
    SampledTabICLConversion,
    sample_tabicl_conversion,
)
from r0.modules.priors.lib.tabicl_group_prior import TabICLSubgroup
from r0.modules.priors.lib.tabicl_population_network import population_context
from r0.modules.priors.lib.tabicl_subgroup_tree_helpers import (
    admit_tree_context,
    tree_blueprint,
    tree_options,
    tree_parent_inputs,
    tree_root_profile,
    tree_root_rows,
)
from r0.modules.priors.lib.weight_geometry import Matrix
from r0.modules.priors.lib.xgboost_parameter_sampling import SampledXGBoostPlan, sample_xgboost_plan
from r0.modules.priors.lib.xgboost_population_fit import (
    PopulationXGBoostFit,
    fit_population_xgboost,
)
from r0.modules.priors.lib.xgboost_population_graph import replace_population_function
from r0.modules.priors.lib.xgboost_population_plan import PopulationXGBoostPlan

TREE_STREAMS = (
    "architecture",
    "root-model",
    "root-selection",
    "population",
    "parameters",
    "targets",
    "backend",
    "conversion",
)


@dataclass(frozen=True, slots=True)
class TabICLSubgroupTree:
    subgroup: TabICLSubgroup
    base: FunctionalCausalRecipe
    roots: SampledSourceRootProfile
    values: Matrix
    batch: SourceRootBatchReference
    root_raw: tuple[RawDrawRecord, ...]
    parameters: tuple[SampledXGBoostPlan, ...]
    fits: tuple[PopulationXGBoostFit, ...]
    seed: int
    task_id: int
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    conversion: SampledTabICLConversion
    version: str = "tabicl-subgroup-tree-v1"

    @property
    def limits(self):
        return self.base.limits

    @property
    def task(self):
        k = self.conversion.options.classes
        return replace(
            self.base.task,
            features=self.conversion.options.max_features,
            task_type="regression" if not k else "binary" if k == 2 else "multiclass",
            classes=k,
        )

    def context(self):
        return population_context(self.values, self.seed, self.task_id)

    @property
    def runtime(self) -> FunctionalCausalRecipe:
        nodes = list(self.base.nodes)
        for index, fit in enumerate(self.fits, 1):
            nodes[index] = replace(nodes[index], function=fit.function)
        return replace(self.base, nodes=tuple(nodes))

    def __post_init__(self) -> None:
        self.validate_custody()

    def validate_custody(self) -> None:
        if (
            self.version != "tabicl-subgroup-tree-v1"
            or type(self.subgroup) is not TabICLSubgroup
            or type(self.base) is not FunctionalCausalRecipe
            or type(self.roots) is not SampledSourceRootProfile
            or type(self.conversion) is not SampledTabICLConversion
            or any(type(v) is not int or not 0 <= v < 2**63 for v in (self.seed, self.task_id))
            or any(
                type(v) is not tuple
                or len(v) != 8
                or any(type(s) is not GeneratorSnapshot for s in v)
                for v in (self.initial, self.final)
            )
        ):
            raise ValueError("invalid subgroup tree custody")
        raw = self.subgroup.group.raw_limits
        profile = tree_root_profile(self.subgroup, self.base.task, raw)
        tree_options(self.subgroup, self.base.task, self.conversion.options)
        if self.conversion.options.limits != self.limits:
            raise ValueError("tree conversion limits differ")
        numbers, storage = function_record_cost(self, self.limits)
        cost = self.base.admit()
        if (
            numbers + cost["parameters"] > self.limits.parameters
            or 4 * (storage + cost["estimated_working_bytes"]) > self.limits.working_bytes
        ):
            raise ValueError("subgroup tree aggregate limits exceeded")
        streams = {
            name: state.restore(byte_limit=raw.state_bytes)
            for name, state in zip(TREE_STREAMS, self.initial, strict=True)
        }
        roots = sample_source_root_profile(
            profile,
            model_rng=streams["root-model"],
            selection_rng=streams["root-selection"],
            limits=self.limits,
        )
        if not exact_frozen_equal(roots, self.roots):
            raise ValueError("tree root selection differs from group replay")
        base, priors = tree_blueprint(
            self.subgroup, self.base.task, roots, streams["architecture"], self.limits, raw
        )
        if not exact_frozen_equal(base, self.base):
            raise ValueError("tree architecture differs from source replay")
        ledger = RawDrawLedger(limits=raw)
        values, batch = tree_root_rows(
            roots, self.base.task.rows, streams["population"], self.limits, ledger
        )
        if not exact_frozen_equal(
            (frozen_matrix(values), batch, ledger.freeze()),
            (self.values, self.batch, self.root_raw),
        ):
            raise ValueError("tree actual root population differs from replay")
        if (
            type(self.parameters) is not tuple
            or type(self.fits) is not tuple
            or len(self.parameters) != len(priors)
            or len(self.fits) != len(priors)
        ):
            raise ValueError("tree requires every sequential fit")
        runtime = base
        context = self.context()
        for (node, prior), sample, fit in zip(priors, self.parameters, self.fits, strict=True):
            expected = sample_xgboost_plan(prior, rng=streams["parameters"], limits=self.limits)
            if not exact_frozen_equal(expected, sample) or type(fit) is not PopulationXGBoostFit:
                raise ValueError("tree parameter replay differs")
            if (
                not exact_frozen_equal(sample.plan, fit.plan)
                or fit.population != "batch-refit-reference"
                or fit.limits != self.limits
                or fit.raw_limits != raw
                or not exact_frozen_equal(
                    fit.initial_rng,
                    (
                        snapshot_generator(streams["targets"]),
                        snapshot_generator(streams["backend"]),
                    ),
                )
            ):
                raise ValueError("tree fit controls or stream chain differ")
            fit.validate(
                limits=self.limits
            )  # Native JSON export and raw replay; never backend refit.
            inputs = tree_parent_inputs(runtime, node, context, self.seed, self.task_id)
            if not exact_frozen_equal(frozen_matrix(inputs), fit.inputs):
                raise ValueError("tree fit inputs differ from actual normalized parents")
            streams["targets"], streams["backend"] = (
                s.restore(byte_limit=raw.state_bytes) for s in fit.final_rng
            )
            updated = replace_population_function(runtime, node, fit.function)
            assert isinstance(updated, FunctionalCausalRecipe)
            runtime = updated
        original = generate_functional_causal(
            runtime, seed=self.seed, task_id=self.task_id, root_populations=context
        )
        self.conversion.validate_replay(original.inputs.numpy(), original.scores.numpy())
        if not exact_frozen_equal(
            self.conversion.initial, snapshot_generator(streams["conversion"])
        ):
            raise ValueError("tree conversion stream differs")
        streams["conversion"] = self.conversion.final.restore(byte_limit=raw.state_bytes)
        if not exact_frozen_equal(
            tuple(snapshot_generator(streams[n]) for n in TREE_STREAMS), self.final
        ):
            raise ValueError("tree final stream custody differs")
        _ = self.task


def sample_tabicl_subgroup_tree(
    subgroup: TabICLSubgroup,
    task: LinearRecipe,
    options: TabICLConversionOptions,
    *,
    seed: int,
    task_id: int,
    architecture_rng: np.random.Generator,
    root_model_rng: np.random.Generator,
    root_selection_rng: np.random.Generator,
    population_rng: np.random.Generator,
    parameter_rng: np.random.Generator,
    target_rng: np.random.Generator,
    backend_rng: np.random.Generator,
    conversion_rng: np.random.Generator,
) -> TabICLSubgroupTree:
    """Fit source per-table geometry on normalized actual roots; atomically own eight streams.

    Requested classes must already be table-owned (zero means regression). TreeSCM
    overrides the group's causal/depth/width switches, retaining noise/root controls.
    """
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("invalid tree table identity")
    if type(subgroup) is not TabICLSubgroup or type(options) is not TabICLConversionOptions:
        raise ValueError("tree requires subgroup and conversion options")
    raw, limits = subgroup.group.raw_limits, options.limits
    profile = tree_root_profile(subgroup, task, raw)
    tree_options(subgroup, task, options)
    owned: dict[str, np.random.Generator] = dict(
        zip(
            TREE_STREAMS,
            (
                architecture_rng,
                root_model_rng,
                root_selection_rng,
                population_rng,
                parameter_rng,
                target_rng,
                backend_rng,
                conversion_rng,
            ),
            strict=True,
        )
    )
    with raw_transactions(owned, None) as (streams, _):
        initial = tuple(
            snapshot_generator(streams[n], byte_limit=raw.state_bytes) for n in TREE_STREAMS
        )
        roots = sample_source_root_profile(
            profile,
            model_rng=streams["root-model"],
            selection_rng=streams["root-selection"],
            limits=limits,
        )
        base, priors = tree_blueprint(subgroup, task, roots, streams["architecture"], limits, raw)
        admit_sampled_population_xgboost(
            base, priors, "batch-refit-reference", seed, task_id, limits, raw
        )
        ledger = RawDrawLedger(limits=raw)
        values, batch = tree_root_rows(roots, task.rows, streams["population"], limits, ledger)
        frozen = frozen_matrix(values)
        context = population_context(frozen, seed, task_id)
        admit_tree_context(
            base,
            priors,
            (subgroup, roots, frozen, batch, ledger.freeze(), initial, options),
            options,
            seed,
            task_id,
        )
        parameters = tuple(
            sample_xgboost_plan(prior, rng=streams["parameters"], limits=limits)
            for _, prior in priors
        )
        runtime = base
        fits: list[PopulationXGBoostFit] = []
        for (node, _), sample in zip(priors, parameters, strict=True):
            assert isinstance(sample.plan, PopulationXGBoostPlan)
            inputs = tree_parent_inputs(runtime, node, context, seed, task_id)
            fit = fit_population_xgboost(
                sample.plan,
                inputs=inputs,
                population="batch-refit-reference",
                target_rng=streams["targets"],
                backend_rng=streams["backend"],
                limits=limits,
                raw_limits=raw,
            )
            fits.append(fit)
            updated = replace_population_function(runtime, node, fit.function)
            assert isinstance(updated, FunctionalCausalRecipe)
            runtime = updated
        original = generate_functional_causal(
            runtime, seed=seed, task_id=task_id, root_populations=context
        )
        conversion = sample_tabicl_conversion(
            original.inputs.numpy(), original.scores.numpy(), options, rng=streams["conversion"]
        )
        return TabICLSubgroupTree(
            subgroup,
            base,
            roots,
            frozen,
            batch,
            ledger.freeze(),
            parameters,
            tuple(fits),
            seed,
            task_id,
            initial,
            tuple(snapshot_generator(streams[n], byte_limit=raw.state_bytes) for n in TREE_STREAMS),
            conversion,
        )
