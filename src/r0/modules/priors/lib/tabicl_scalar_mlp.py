"""Subgroup-bound scalar MLP construction before TabICL target conversion."""

from dataclasses import dataclass, replace

import numpy as np

from r0.modules.priors.lib.causal_activations import CausalActivation
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.network_innovation_sampling import sample_innovation_record
from r0.modules.priors.lib.network_innovation_sampling_records import (
    SampledNetworkInnovations,
    network_source_innovations,
)
from r0.modules.priors.lib.network_recipe import NetworkRecipe
from r0.modules.priors.lib.network_sampling import sample_network
from r0.modules.priors.lib.network_sampling_records import NetworkSamplingRequest, SampledNetwork
from r0.modules.priors.lib.network_scalar_priors import NetworkScalarPrior
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.sampled_source_root_profile import sample_source_root_profile
from r0.modules.priors.lib.source_root_profiles import SourceRootProfile
from r0.modules.priors.lib.tabicl_group_prior import TabICLSubgroup
from r0.modules.priors.lib.tabicl_population_network import (
    TabICLPopulationNetwork,
    sample_tabicl_population_network,
)

_LIMITS = CausalLimits()
_RAW = RawDrawLimits()


def scalar_mlp_requests(
    subgroup: TabICLSubgroup,
    task: LinearRecipe,
    limits: CausalLimits,
    raw_limits: RawDrawLimits,
):
    """Bind source laws without drawing another hyperprior or clipping its dimensions."""
    if type(subgroup) is not TabICLSubgroup:
        raise ValueError("scalar MLP requires retained subgroup controls")
    subgroup.validate_replay()
    if subgroup.mechanism != "mlp" or subgroup.group.is_causal:
        raise ValueError("scalar MLP entry point requires a noncausal MLP subgroup")
    if type(task) is not LinearRecipe or task.task_type != "regression" or task.noise_ratio != 0:
        raise ValueError("scalar MLP requires a regression carrier without adapter noise")
    group = subgroup.group
    block = group.switch("block_wise_dropout")
    network = NetworkSamplingRequest(
        input_width=task.features,
        widths=(int(subgroup.value("hidden_dim")),) * int(subgroup.value("num_layers")) + (1,),
        families=("block-sparse",) if block else ("individual-sparse",),
        activations=(CausalActivation(),),
        placement="before",
        weight_scale=subgroup.value("init_std"),
        fan_in=False,
        dropout=subgroup.dropout,
        mask_profile="tabicl-block" if block else "tabicl-individual",
        limits=limits,
        raw_limits=raw_limits,
    )
    noise = subgroup.value("noise_std")
    innovations = replace(
        network_source_innovations(
            source="tabicl-9530bd6",
            pre_sample_scales=group.switch("pre_sample_noise_std") is True,
            scale=NetworkScalarPrior(low=noise, high=noise),
        ),
        raw_limits=raw_limits,
    )
    roots = SourceRootProfile(
        task.features,
        selector="tabicl-code-" + str(group.switch("sampling")),
        presample_gaussian=group.switch("pre_sample_cause_stats") is True,
        raw_limits=raw_limits,
    )
    return network, innovations, roots


@dataclass(frozen=True, slots=True)
class TabICLScalarMLP:
    subgroup: TabICLSubgroup
    population: TabICLPopulationNetwork
    innovations: SampledNetworkInnovations
    version: str = "tabicl-subgroup-scalar-mlp-v1"

    @property
    def task(self):
        return self.population.task

    @property
    def limits(self):
        return self.population.limits

    def __post_init__(self) -> None:
        self.validate_custody()

    def validate_custody(self) -> None:
        if (
            self.version != "tabicl-subgroup-scalar-mlp-v1"
            or type(self.population) is not TabICLPopulationNetwork
            or type(self.innovations) is not SampledNetworkInnovations
            or type(self.population.source.network) is not SampledNetwork
        ):
            raise ValueError("invalid subgroup-bound scalar MLP")
        population = self.population
        count, storage = function_record_cost(self, population.limits)
        graph = population.base.admit()
        if (
            count + graph["parameters"] > population.limits.parameters
            or 4 * (storage + graph["estimated_working_bytes"]) > population.limits.working_bytes
        ):
            raise ValueError("subgroup scalar MLP exceeds aggregate limits")
        assert isinstance(population.source.network, SampledNetwork)
        network, noise, roots = scalar_mlp_requests(
            self.subgroup,
            population.task,
            population.limits,
            population.source.network.request.raw_limits,
        )
        actual = (
            population.source.network.request,
            self.innovations.request,
            population.roots.profile,
            population.options,
            population.choice,
            population.plan,
        )
        expected = (
            network,
            noise,
            roots,
            self.subgroup.group.options,
            self.subgroup.group.activation_choice,
            self.innovations.plan,
        )
        if not exact_frozen_equal(actual, expected):
            raise ValueError("scalar MLP differs from its retained subgroup laws")
        self.innovations.validate_replay(population.source)
        population.validate_custody()


def sample_tabicl_scalar_mlp(
    subgroup: TabICLSubgroup,
    task: LinearRecipe,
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
    limits: CausalLimits = _LIMITS,
    raw_limits: RawDrawLimits = _RAW,
) -> TabICLScalarMLP:
    """Freeze all seven streams atomically; population scores precede Reg2Cls."""
    network, noise, roots = scalar_mlp_requests(subgroup, task, limits, raw_limits)
    with raw_transactions(
        dict(
            named=named_rng,
            weight=weight_rng,
            noise=noise_rng,
            root_model=root_model_rng,
            root_selection=root_selection_rng,
            population=population_rng,
            activation=activation_rng,
        ),
        None,
    ) as (streams, _):
        source = NetworkRecipe(
            task,
            sample_network(network, named_rng=streams["named"], raw_rng=streams["weight"]),
            limits=limits,
        )
        innovations = sample_innovation_record(source, noise, streams["noise"])
        sampled_roots = sample_source_root_profile(
            roots,
            model_rng=streams["root_model"],
            selection_rng=streams["root_selection"],
            limits=limits,
        )
        population = sample_tabicl_population_network(
            source,
            innovations.plan,
            sampled_roots,
            seed=seed,
            task_id=task_id,
            population_rng=streams["population"],
            activation_rng=streams["activation"],
            options=subgroup.group.options,
            choice=subgroup.group.activation_choice,
        )
        return TabICLScalarMLP(subgroup, population, innovations)
