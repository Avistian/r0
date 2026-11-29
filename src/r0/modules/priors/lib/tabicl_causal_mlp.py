"""Replay-bound causal TabICL MLPs with latent causes and converted hidden readouts."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.frozen_function_primitives import FrozenLinearFunction
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.functional_causal_node import FunctionalCausalNode
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.network_innovation_compile import compile_network_nodes
from r0.modules.priors.lib.network_innovation_plan import NetworkInnovationPlan
from r0.modules.priors.lib.network_sampling import sample_network
from r0.modules.priors.lib.network_sampling_records import SampledNetwork
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.sampled_source_root_profile import (
    SampledSourceRootProfile,
    sample_source_root_profile,
)
from r0.modules.priors.lib.source_root_base import SourceRootBase
from r0.modules.priors.lib.source_root_batch import SourceRootBatchReference
from r0.modules.priors.lib.source_root_profiles import SourceRootProfile
from r0.modules.priors.lib.tabicl_causal_geometry import (
    TabICLCausalReadout,
    causal_graph,
    causal_network_request,
    causal_noise_plan,
    causal_readout,
)
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_conversion_record import (
    SampledTabICLConversion,
    sample_tabicl_conversion,
)
from r0.modules.priors.lib.tabicl_group_prior import TabICLSubgroup
from r0.modules.priors.lib.tabicl_population_network import population_context
from r0.modules.priors.lib.tabicl_sequential import calibrate_tabicl_nodes
from r0.modules.priors.lib.tabicl_subgroup_tree_helpers import tree_root_rows
from r0.modules.priors.lib.weight_geometry import Matrix

CAUSAL_STREAMS = (
    "named",
    "weight",
    "noise",
    "root-model",
    "root-selection",
    "population",
    "activation",
    "readout",
    "conversion",
)


@dataclass(frozen=True, slots=True)
class CausalMLPRealization:
    network: SampledNetwork
    noise: NetworkInnovationPlan
    noise_raw: tuple[RawDrawRecord, ...]
    roots: SampledSourceRootProfile
    values: Matrix
    batch: SourceRootBatchReference
    root_raw: tuple[RawDrawRecord, ...]
    readout: TabICLCausalReadout
    readout_raw: tuple[RawDrawRecord, ...]
    base: FunctionalCausalRecipe
    conversion: SampledTabICLConversion


def realize_causal_mlp(
    subgroup: TabICLSubgroup,
    carrier: LinearRecipe,
    options: TabICLConversionOptions,
    seed: int,
    task_id: int,
    streams: dict[str, np.random.Generator],
) -> CausalMLPRealization:
    options.__post_init__()
    limits, raw = options.limits, options.raw_limits
    limits.__post_init__()
    raw.__post_init__()
    if type(carrier) is not LinearRecipe:
        raise ValueError("causal MLP requires a task carrier")
    carrier.__post_init__()
    request = causal_network_request(subgroup, carrier, limits, raw)
    if (
        options.multiclass_type != subgroup.group.switch("multiclass_type")
        or options.raw_limits != subgroup.group.raw_limits
        or not carrier.features <= options.max_features <= 256
        or options.classes > 100
    ):
        raise ValueError("causal conversion differs from group or carrier controls")
    network = sample_network(request, named_rng=streams["named"], raw_rng=streams["weight"])
    noise_ledger = RawDrawLedger(limits=raw)
    with noise_ledger.transactions({"noise": streams["noise"]}) as (owned_noise, capture):
        plan = causal_noise_plan(subgroup, request.widths, owned_noise["noise"], capture)
    roots = sample_source_root_profile(
        SourceRootProfile(
            request.input_width,
            selector="tabicl-code-" + str(subgroup.group.switch("sampling")),
            presample_gaussian=subgroup.group.switch("pre_sample_cause_stats") is True,
            raw_limits=raw,
        ),
        model_rng=streams["root-model"],
        selection_rng=streams["root-selection"],
        limits=limits,
    )
    width = request.input_width
    root = FunctionalCausalNode(
        (),
        FrozenLinearFunction(
            tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
        ),
        SourceRootBase(roots.law),
        version="functional-causal-node-v2",
    )
    original, outputs = compile_network_nodes(
        network.function,
        plan,
        root,
        limits,
        retained=(subgroup, network, plan, roots, options),
    )
    # Bound retained populations and calibration identities before drawing rows.
    count, storage = function_record_cost(
        (subgroup, network, plan, roots, original, options), limits
    )
    elements = carrier.rows * (width + sum(request.widths) + options.max_features + 1)
    if (
        count + 8 * carrier.rows * (width + options.max_features + 1) > limits.parameters
        or 4 * storage + 128 * elements > limits.working_bytes
    ):
        raise ValueError("causal population aggregate admission exceeded")
    root_ledger = RawDrawLedger(limits=raw)
    values, batch = tree_root_rows(roots, carrier.rows, streams["population"], limits, root_ledger)
    frozen = tuple(tuple(float(v) for v in row) for row in values)
    context = population_context(frozen, seed, task_id)
    nodes, mapped = calibrate_tabicl_nodes(
        original,
        outputs,
        limits,
        retained=(subgroup, network, plan, roots, options),
        calibration_seed=seed,
        calibration_task_id=task_id,
        calibration_rows=carrier.rows,
        rng=streams["activation"],
        choice=subgroup.group.activation_choice,
        root_populations=context,
        calibration_lifecycle="first-population",
        **asdict(subgroup.group.options),
    )
    readout_ledger = RawDrawLedger(limits=raw)
    with readout_ledger.transactions({"readout": streams["readout"]}) as (owned_readout, capture):
        readout = causal_readout(
            sum(request.widths[1:]),
            carrier.features,
            in_clique=subgroup.group.switch("in_clique") is True,
            y_is_effect=subgroup.group.switch("y_is_effect") is True,
            sort_features=subgroup.group.switch("sort_features") is True,
            rng=owned_readout["readout"],
            ledger=capture,
        )
    base = causal_graph(carrier, nodes, mapped, readout, limits)
    task = generate_functional_causal(base, seed=seed, task_id=task_id, root_populations=context)
    conversion = sample_tabicl_conversion(
        task.inputs.numpy(),
        task.scores.numpy(),
        options,
        rng=streams["conversion"],
    )
    return CausalMLPRealization(
        network,
        plan,
        noise_ledger.freeze(),
        roots,
        frozen,
        batch,
        root_ledger.freeze(),
        readout,
        readout_ledger.freeze(),
        base,
        conversion,
    )


@dataclass(frozen=True, slots=True)
class TabICLCausalMLP:
    subgroup: TabICLSubgroup
    carrier: LinearRecipe
    options: TabICLConversionOptions
    seed: int
    task_id: int
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    realization: CausalMLPRealization
    version: str = "tabicl-causal-mlp-v1"

    @property
    def limits(self):
        return self.options.limits

    @property
    def task(self):
        k = self.options.classes
        return replace(
            self.carrier,
            features=self.options.max_features,
            task_type="regression" if not k else "binary" if k == 2 else "multiclass",
            classes=k,
        )

    def context(self):
        return population_context(self.realization.values, self.seed, self.task_id)

    def __post_init__(self) -> None:
        self.validate_custody()

    def validate_custody(self) -> None:
        if (
            self.version != "tabicl-causal-mlp-v1"
            or type(self.realization) is not CausalMLPRealization
            or type(self.options) is not TabICLConversionOptions
            or any(type(v) is not int or not 0 <= v < 2**63 for v in (self.seed, self.task_id))
            or any(
                type(v) is not tuple
                or len(v) != len(CAUSAL_STREAMS)
                or any(type(s) is not GeneratorSnapshot for s in v)
                for v in (self.initial, self.final)
            )
        ):
            raise ValueError("invalid causal MLP custody")
        count, storage = function_record_cost(self, self.limits)
        graph = self.realization.base.admit()
        if (
            count + graph["parameters"] > self.limits.parameters
            or 4 * (storage + graph["estimated_working_bytes"]) > self.limits.working_bytes
        ):
            raise ValueError("causal MLP aggregate limits exceeded")
        streams = {
            name: state.restore(byte_limit=self.options.raw_limits.state_bytes)
            for name, state in zip(CAUSAL_STREAMS, self.initial, strict=True)
        }
        expected = realize_causal_mlp(
            self.subgroup, self.carrier, self.options, self.seed, self.task_id, streams
        )
        final = tuple(snapshot_generator(streams[n]) for n in CAUSAL_STREAMS)
        if not exact_frozen_equal((expected, final), (self.realization, self.final)):
            raise ValueError("causal MLP differs from retained construction replay")
        _ = self.task


def sample_tabicl_causal_mlp(
    subgroup: TabICLSubgroup,
    task: LinearRecipe,
    options: TabICLConversionOptions,
    *,
    seed: int,
    task_id: int,
    named_rng: np.random.Generator,
    weight_rng: np.random.Generator,
    noise_rng: np.random.Generator,
    root_model_rng: np.random.Generator,
    root_selection_rng: np.random.Generator,
    population_rng: np.random.Generator,
    activation_rng: np.random.Generator,
    readout_rng: np.random.Generator,
    conversion_rng: np.random.Generator,
) -> TabICLCausalMLP:
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("causal MLP requires exact table identity")
    if type(options) is not TabICLConversionOptions:
        raise ValueError("causal MLP requires conversion options")
    owned: dict[str, np.random.Generator] = dict(
        zip(
            CAUSAL_STREAMS,
            (
                named_rng,
                weight_rng,
                noise_rng,
                root_model_rng,
                root_selection_rng,
                population_rng,
                activation_rng,
                readout_rng,
                conversion_rng,
            ),
            strict=True,
        )
    )
    with raw_transactions(owned, None) as (streams, _):
        initial = tuple(
            snapshot_generator(streams[n], byte_limit=options.raw_limits.state_bytes)
            for n in CAUSAL_STREAMS
        )
        realization = realize_causal_mlp(subgroup, task, options, seed, task_id, streams)
        final = tuple(
            snapshot_generator(streams[n], byte_limit=options.raw_limits.state_bytes)
            for n in CAUSAL_STREAMS
        )
        return TabICLCausalMLP(subgroup, task, options, seed, task_id, initial, final, realization)
