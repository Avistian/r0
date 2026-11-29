"""Addressed fresh MLP construction with fixed declared table geometry."""

from dataclasses import dataclass

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.network_sampling_records import SampledNetwork
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing, TabICLTaskAddress
from r0.modules.priors.lib.tabicl_class_count import (
    TabICLClassCount,
    sample_tabicl_class_count_record,
)
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_converted_mlp import TabICLConvertedMLP, convert_tabicl_scalar_mlp
from r0.modules.priors.lib.tabicl_group_prior import (
    sample_tabicl_group_prior,
    sample_tabicl_subgroup,
)
from r0.modules.priors.lib.tabicl_population_network import TabICLActivationOptions
from r0.modules.priors.lib.tabicl_scalar_mlp import sample_tabicl_scalar_mlp
from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class TabICLFixedMLPRequest:
    addressing: TabICLAddressing
    task: LinearRecipe
    max_features: int
    max_classes: int = 10
    activation_options: TabICLActivationOptions = TabICLActivationOptions()
    limits: CausalLimits = CausalLimits()
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = "tabicl-fixed-shape-mlp-request-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "tabicl-fixed-shape-mlp-request-r0-v1"
            or type(self.addressing) is not TabICLAddressing
            or type(self.task) is not LinearRecipe
            or self.task.task_type != "regression"
            or self.task.noise_ratio != 0
            or type(self.max_features) is not int
            or not self.task.features <= self.max_features <= 256
            or type(self.max_classes) is not int
            or self.max_classes != 0
            and not 2 <= self.max_classes <= 100
            or type(self.activation_options) is not TabICLActivationOptions
            or type(self.limits) is not CausalLimits
            or type(self.raw_limits) is not RawDrawLimits
        ):
            raise ValueError("invalid fixed-shape TabICL MLP request")

    def conversion(self, classes: int, mode: str) -> TabICLConversionOptions:
        return TabICLConversionOptions(
            self.max_features, classes, mode, limits=self.limits, raw_limits=self.raw_limits
        )


@dataclass(frozen=True, slots=True)
class TabICLAddressedMLP:
    request: TabICLFixedMLPRequest
    task_id: int
    episode_seed: int
    class_count: TabICLClassCount
    recipe: TabICLConvertedMLP
    version: str = "tabicl-addressed-mlp-r0-v1"

    @property
    def address(self) -> TabICLTaskAddress:
        return self.request.addressing.address(self.task_id, episode_seed=self.episode_seed)

    @property
    def task(self):
        return self.recipe.task

    @property
    def limits(self):
        return self.request.limits

    def __post_init__(self) -> None:
        self.validate_custody()

    def validate_custody(self) -> None:
        self.validated_source_task()

    def validated_source_task(self) -> TrainingTask:
        """Validate this envelope and return only operation-local source tensors."""
        if (
            self.version != "tabicl-addressed-mlp-r0-v1"
            or type(self.request) is not TabICLFixedMLPRequest
            or type(self.class_count) is not TabICLClassCount
            or type(self.recipe) is not TabICLConvertedMLP
        ):
            raise ValueError("invalid addressed TabICL MLP")
        address = self.address
        source = self.recipe.source
        subgroup = source.subgroup
        population = source.population
        network = population.source.network
        if not isinstance(network, SampledNetwork):
            raise ValueError("addressed MLP requires sampled network custody")
        if (
            source.task != self.request.task
            or source.limits != self.limits
            or subgroup.group.group_id != address.group_id
            or subgroup.subgroup_id != address.coordinates[2]
            or subgroup.mechanism_policy != "mlp"
            or subgroup.group.is_causal
            or subgroup.group.options != self.request.activation_options
            or subgroup.group.raw_limits != self.request.raw_limits
            or self.class_count.maximum != self.request.max_classes
            or self.class_count.raw_limits != self.request.raw_limits
            or network.request.raw_limits != self.request.raw_limits
            or (population.seed, population.task_id) != (self.episode_seed, self.task_id)
            or self.recipe.conversion.options
            != self.request.conversion(
                self.class_count.classes, str(subgroup.group.switch("multiclass_type"))
            )
        ):
            raise ValueError("addressed MLP controls differ from fixed request")
        initial = {
            "group": subgroup.group.initial,
            "subgroup": subgroup.initial,
            "class-count": self.class_count.initial,
            "named": network.initial[0],
            "weight": network.initial[1],
            "noise": source.innovations.initial,
            "root-model": population.roots.initial_rng[0],
            "root-selection": population.roots.initial_rng[1],
            "population": population.initial_rng[0],
            "activation": population.initial_rng[1],
            "conversion": self.recipe.conversion.initial,
        }
        for role, actual in initial.items():
            if not exact_frozen_equal(actual, snapshot_generator(address.rng(role))):
                raise ValueError("addressed MLP construction stream differs from logical identity")
        count, storage = function_record_cost(self, self.limits)
        graph = population.base.admit()
        if (
            count + graph["parameters"] > self.limits.parameters
            or 4 * (storage + graph["estimated_working_bytes"]) > self.limits.working_bytes
        ):
            raise ValueError("addressed MLP exceeds aggregate limits")
        self.class_count.validate_replay()
        return self.recipe.validated_source_task()


def sample_tabicl_addressed_mlp(
    request: TabICLFixedMLPRequest, *, task_id: int, episode_seed: int
) -> TabICLAddressedMLP:
    if type(request) is not TabICLFixedMLPRequest:
        raise ValueError("fresh MLP construction requires its fixed request")
    address = request.addressing.address(task_id, episode_seed=episode_seed)
    group = sample_tabicl_group_prior(
        address.group_id,
        rng=address.rng("group"),
        options=request.activation_options,
        raw_limits=request.raw_limits,
    )
    subgroup = sample_tabicl_subgroup(
        group, address.coordinates[2], rng=address.rng("subgroup"), mechanism_policy="mlp"
    )
    # Class count belongs to this table and precedes every mechanism draw.
    classes = sample_tabicl_class_count_record(
        request.max_classes, rng=address.rng("class-count"), raw_limits=request.raw_limits
    )
    source = sample_tabicl_scalar_mlp(
        subgroup,
        request.task,
        seed=episode_seed,
        task_id=task_id,
        named_rng=address.rng("named"),
        weight_rng=address.rng("weight"),
        noise_rng=address.rng("noise"),
        root_model_rng=address.rng("root-model"),
        root_selection_rng=address.rng("root-selection"),
        population_rng=address.rng("population"),
        activation_rng=address.rng("activation"),
        limits=request.limits,
        raw_limits=request.raw_limits,
    )
    recipe = convert_tabicl_scalar_mlp(
        source,
        request.conversion(classes.classes, str(group.switch("multiclass_type"))),
        rng=address.rng("conversion"),
    )
    return TabICLAddressedMLP(request, task_id, episode_seed, classes, recipe)
