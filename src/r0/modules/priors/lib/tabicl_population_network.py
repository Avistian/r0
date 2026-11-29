"""A retained first-table MLP population, with independently replayable construction."""

from dataclasses import asdict, dataclass

import numpy as np

from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.network_innovation_plan import NetworkInnovationPlan
from r0.modules.priors.lib.network_recipe import NetworkRecipe
from r0.modules.priors.lib.network_sampling_records import SampledNetwork
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.root_populations import RootPopulations
from r0.modules.priors.lib.sampled_source_root_profile import SampledSourceRootProfile
from r0.modules.priors.lib.source_root_batch import (
    SourceRootBatchReference,
    draw_source_root_batch_reference,
)
from r0.modules.priors.lib.tabicl_activation_choice import TabICLActivationChoice
from r0.modules.priors.lib.tabicl_sequential import compile_tabicl_calibrated_network
from r0.modules.priors.lib.weight_geometry import Matrix


@dataclass(frozen=True, slots=True)
class TabICLActivationOptions:
    random_functions: bool = True
    scale: bool = True
    diverse: bool = True
    individual: bool = False
    profile: str = "pinned-code"

    def __post_init__(self) -> None:
        if any(
            type(v) is not bool
            for v in (self.random_functions, self.scale, self.diverse, self.individual)
        ) or self.profile not in ("pinned-code", "paper"):
            raise ValueError("invalid TabICL activation options")


def population_context(values: Matrix, seed: int, task_id: int) -> RootPopulations:
    return RootPopulations(
        ((0, values),),
        record_fingerprint(("tabicl-first-table-v1", seed, task_id, values)),
        tuple(range(len(values))),
        ((0, tuple(range(len(values[0])))),),
    )


def realize_population_network(
    source: NetworkRecipe,
    plan: NetworkInnovationPlan,
    roots: SampledSourceRootProfile,
    seed: int,
    task_id: int,
    options: TabICLActivationOptions,
    choice: TabICLActivationChoice | None,
    population_rng: np.random.Generator,
    activation_rng: np.random.Generator,
):
    if (
        type(source) is not NetworkRecipe
        or type(plan) is not NetworkInnovationPlan
        or type(roots) is not SampledSourceRootProfile
        or not roots.profile.selector.startswith("tabicl-code-")
        or roots.law.width != source.function.input_width
        or source.root is not None
        or type(options) is not TabICLActivationOptions
        or any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id))
    ):
        raise ValueError("invalid TabICL population network source or identity")
    count, storage = function_record_cost((source, plan, roots, options, choice), source.limits)
    elements = source.task.rows * roots.law.width
    widths = tuple(b.experts[0].input_width for b in source.function.blocks[1:])
    pipeline_parameters = sum(
        (4 * w + 2 if options.scale and options.random_functions else 2 * w + 1)
        + (2 * (w if options.individual else 1) + 2 if options.scale else 0)
        + (770 if options.random_functions else 0)
        for w in widths
    )
    identities = sum(w * w for w in widths) + sum(
        b.output_width**2
        for b, stage in zip(source.function.blocks, plan.stages, strict=True)
        if stage is not None
    )
    runtime = source.runtime.admit()
    # Include stored rows/raw draws, compiled identities, and simultaneous replay
    # before drawing the table. These are conservative admission estimates.
    if (
        4 * (count + pipeline_parameters + identities) + 8 * elements > source.limits.parameters
        or 4
        * (
            storage
            + runtime["estimated_working_bytes"]
            + 128 * elements
            + 512 * (pipeline_parameters + identities)
        )
        + 4 * roots.profile.raw_limits.state_bytes
        > source.limits.working_bytes
    ):
        raise ValueError("TabICL population construction aggregate limit exceeded")
    if isinstance(source.network, SampledNetwork):
        source.network.validate_replay()
    roots.validate_replay(limits=source.limits)
    modes = tuple(
        "standardize"
        if c.family == "categorical"
        else "center"
        if c.family == "zipf"
        else "identity"
        for c in roots.law.coordinates
    )
    capture = RawDrawLedger(limits=roots.profile.raw_limits)
    values, batch = draw_source_root_batch_reference(
        roots.law,
        modes=modes,
        rows=source.task.rows,
        rng=population_rng,
        capture=capture,
        limits=source.limits,
    )
    frozen = tuple(tuple(float(v) for v in row) for row in values)
    context = population_context(frozen, seed, task_id)
    base = compile_tabicl_calibrated_network(
        source,
        plan,
        calibration_seed=seed,
        calibration_task_id=task_id,
        calibration_rows=source.task.rows,
        rng=activation_rng,
        choice=choice,
        root_populations=context,
        calibration_lifecycle="first-population",
        **asdict(options),
    )
    return frozen, batch, capture.freeze(), base


@dataclass(frozen=True, slots=True)
class TabICLPopulationNetwork:
    source: NetworkRecipe
    plan: NetworkInnovationPlan
    roots: SampledSourceRootProfile
    seed: int
    task_id: int
    options: TabICLActivationOptions
    choice: TabICLActivationChoice | None
    values: Matrix
    batch: SourceRootBatchReference
    root_raw: tuple[RawDrawRecord, ...]
    initial_rng: tuple[GeneratorSnapshot, ...]
    final_rng: tuple[GeneratorSnapshot, ...]
    base: FunctionalCausalRecipe
    version: str = "tabicl-population-network-v1"

    @property
    def task(self):
        return self.source.task

    @property
    def limits(self):
        return self.source.limits

    def context(self) -> RootPopulations:
        return population_context(self.values, self.seed, self.task_id)

    def __post_init__(self) -> None:
        if (
            self.version != "tabicl-population-network-v1"
            or type(self.source) is not NetworkRecipe
            or type(self.base) is not FunctionalCausalRecipe
        ):
            raise ValueError("invalid retained TabICL population network")
        self.validate_custody()

    def validate_custody(self) -> None:
        count, storage = function_record_cost(self, self.limits)
        graph = self.base.admit()
        if (
            count + graph["parameters"] > self.limits.parameters
            or 4 * (storage + graph["estimated_working_bytes"]) > self.limits.working_bytes
        ):
            raise ValueError("retained TabICL population network exceeds aggregate limits")
        if any(
            type(s) is not tuple or len(s) != 2 or any(type(v) is not GeneratorSnapshot for v in s)
            for s in (self.initial_rng, self.final_rng)
        ):
            raise ValueError("TabICL population requires two construction snapshots")
        streams = tuple(s.restore() for s in self.initial_rng)
        actual = realize_population_network(
            self.source,
            self.plan,
            self.roots,
            self.seed,
            self.task_id,
            self.options,
            self.choice,
            *streams,
        )
        if not exact_frozen_equal(
            actual, (self.values, self.batch, self.root_raw, self.base)
        ) or not exact_frozen_equal(tuple(snapshot_generator(s) for s in streams), self.final_rng):
            raise ValueError("TabICL population construction differs from exact replay")


def sample_tabicl_population_network(
    source: NetworkRecipe,
    plan: NetworkInnovationPlan,
    roots: SampledSourceRootProfile,
    *,
    seed: int,
    task_id: int,
    population_rng: np.random.Generator,
    activation_rng: np.random.Generator,
    options: TabICLActivationOptions = TabICLActivationOptions(),
    choice: TabICLActivationChoice | None = None,
) -> TabICLPopulationNetwork:
    """Freeze normalized root rows and every layer's actual first-table calibration."""
    with raw_transactions({"population": population_rng, "activation": activation_rng}, None) as (
        streams,
        _,
    ):
        ordered = (streams["population"], streams["activation"])
        initial = tuple(snapshot_generator(s) for s in ordered)
        values, batch, raw, base = realize_population_network(
            source, plan, roots, seed, task_id, options, choice, *ordered
        )
        return TabICLPopulationNetwork(
            source,
            plan,
            roots,
            seed,
            task_id,
            options,
            choice,
            values,
            batch,
            raw,
            initial,
            tuple(snapshot_generator(s) for s in ordered),
            base,
        )
