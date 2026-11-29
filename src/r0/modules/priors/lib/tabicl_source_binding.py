"""Dynamic shape/group binding and family-owned streams with no source-law retries."""

from dataclasses import replace

import numpy as np

from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.network_sampling_records import SampledNetwork
from r0.modules.priors.lib.tabicl_addressing import TabICLTaskAddress
from r0.modules.priors.lib.tabicl_causal_mlp import (
    CAUSAL_STREAMS,
    TabICLCausalMLP,
    sample_tabicl_causal_mlp,
)
from r0.modules.priors.lib.tabicl_class_count import TabICLClassCount
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_converted_mlp import TabICLConvertedMLP, convert_tabicl_scalar_mlp
from r0.modules.priors.lib.tabicl_group_prior import (
    TabICLSubgroup,
    sample_tabicl_group_prior,
    sample_tabicl_subgroup,
)
from r0.modules.priors.lib.tabicl_scalar_mlp import sample_tabicl_scalar_mlp
from r0.modules.priors.lib.tabicl_scm_addressing import tabicl_tree_rng
from r0.modules.priors.lib.tabicl_shape_records import TabICLShapeRecord
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest
from r0.modules.priors.lib.tabicl_subgroup_tree import (
    TREE_STREAMS,
    TabICLSubgroupTree,
    sample_tabicl_subgroup_tree,
)

type SourceInner = TabICLCausalMLP | TabICLConvertedMLP | TabICLSubgroupTree


def source_rng(address: TabICLTaskAddress, role: str) -> np.random.Generator:
    if role != "readout":
        return address.rng(role)
    entropy = [0x53434D52, 1]
    for value in (address.policy.seed, address.episode_seed, address.task_id):
        entropy.extend((value & 0xFFFFFFFF, value >> 32))
    return np.random.Generator(
        getattr(np.random, address.policy.engine)(np.random.SeedSequence(entropy))
    )


def source_subgroup(request: TabICLSourceRequest, address: TabICLTaskAddress):
    group = sample_tabicl_group_prior(
        address.group_id,
        rng=address.rng("group"),
        options=request.activation_options,
        is_causal=request.is_causal,
        raw_limits=request.raw_limits,
    )
    return sample_tabicl_subgroup(
        group,
        address.coordinates[2],
        rng=address.rng("subgroup"),
        mechanism_policy=request.mechanism_policy,
    )


def source_conversion(
    request: TabICLSourceRequest,
    shape: TabICLShapeRecord,
    classes: TabICLClassCount,
    subgroup: TabICLSubgroup,
):
    count, storage = function_record_cost((request, shape, classes), request.limits)
    remaining_parameters = request.limits.parameters - 2 * count
    remaining_bytes = request.limits.working_bytes - 8 * storage
    if min(remaining_parameters, remaining_bytes) <= 0:
        raise ValueError("source envelope exhausts caller budget before mechanism construction")
    cap = replace(request.limits, parameters=remaining_parameters, working_bytes=remaining_bytes)
    return TabICLConversionOptions(
        shape.max_features,
        classes.classes,
        str(subgroup.group.switch("multiclass_type")),
        limits=cap,
        raw_limits=request.raw_limits,
    )


def inner_binding(inner: SourceInner, address: TabICLTaskAddress):
    """Return exact source controls, initial streams and runtime for outer binding."""
    if isinstance(inner, TabICLSubgroupTree):
        return (
            inner.subgroup,
            inner.base.task,
            inner.conversion.options,
            (inner.seed, inner.task_id),
            inner.initial,
            tuple(snapshot_generator(tabicl_tree_rng(address, role)) for role in TREE_STREAMS),
            inner.base,
        )
    if isinstance(inner, TabICLCausalMLP):
        return (
            inner.subgroup,
            inner.carrier,
            inner.options,
            (inner.seed, inner.task_id),
            inner.initial,
            tuple(snapshot_generator(source_rng(address, role)) for role in CAUSAL_STREAMS),
            inner.realization.base,
        )
    source = inner.source
    population = source.population
    network = population.source.network
    if type(network) is not SampledNetwork:
        raise ValueError("source MLP requires exact sampled network")
    initial = (
        *network.initial,
        source.innovations.initial,
        *population.roots.initial_rng,
        *population.initial_rng,
        inner.conversion.initial,
    )
    roles = (
        "named",
        "weight",
        "noise",
        "root-model",
        "root-selection",
        "population",
        "activation",
        "conversion",
    )
    return (
        source.subgroup,
        source.task,
        inner.conversion.options,
        (population.seed, population.task_id),
        initial,
        tuple(snapshot_generator(address.rng(role)) for role in roles),
        population.base,
    )


def sample_source_inner(
    subgroup: TabICLSubgroup,
    shape: TabICLShapeRecord,
    options: TabICLConversionOptions,
    address: TabICLTaskAddress,
) -> SourceInner:
    carrier = shape.carrier_task()
    seed, task_id = address.episode_seed, address.task_id
    if subgroup.mechanism == "tree":
        return sample_tabicl_subgroup_tree(
            subgroup,
            carrier,
            options,
            seed=seed,
            task_id=task_id,
            architecture_rng=tabicl_tree_rng(address, "architecture"),
            root_model_rng=tabicl_tree_rng(address, "root-model"),
            root_selection_rng=tabicl_tree_rng(address, "root-selection"),
            population_rng=tabicl_tree_rng(address, "population"),
            parameter_rng=tabicl_tree_rng(address, "parameters"),
            target_rng=tabicl_tree_rng(address, "targets"),
            backend_rng=tabicl_tree_rng(address, "backend"),
            conversion_rng=tabicl_tree_rng(address, "conversion"),
        )
    if subgroup.group.is_causal:
        return sample_tabicl_causal_mlp(
            subgroup,
            carrier,
            options,
            seed=seed,
            task_id=task_id,
            named_rng=address.rng("named"),
            weight_rng=address.rng("weight"),
            noise_rng=address.rng("noise"),
            root_model_rng=address.rng("root-model"),
            root_selection_rng=address.rng("root-selection"),
            population_rng=address.rng("population"),
            activation_rng=address.rng("activation"),
            readout_rng=source_rng(address, "readout"),
            conversion_rng=address.rng("conversion"),
        )
    source = sample_tabicl_scalar_mlp(
        subgroup,
        carrier,
        seed=seed,
        task_id=task_id,
        named_rng=address.rng("named"),
        weight_rng=address.rng("weight"),
        noise_rng=address.rng("noise"),
        root_model_rng=address.rng("root-model"),
        root_selection_rng=address.rng("root-selection"),
        population_rng=address.rng("population"),
        activation_rng=address.rng("activation"),
        limits=options.limits,
        raw_limits=options.raw_limits,
    )
    return convert_tabicl_scalar_mlp(source, options, rng=address.rng("conversion"))
