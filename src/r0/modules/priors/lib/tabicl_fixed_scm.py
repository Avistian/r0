"""Fixed-shape addressed tree/MLP selection with noncausal MLP qualification."""

from dataclasses import dataclass, fields

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_class_count import (
    TabICLClassCount,
    sample_tabicl_class_count_record,
)
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_converted_mlp import TabICLConvertedMLP, convert_tabicl_scalar_mlp
from r0.modules.priors.lib.tabicl_fixed_mlp import TabICLFixedMLPRequest
from r0.modules.priors.lib.tabicl_group_prior import (
    sample_tabicl_group_prior,
    sample_tabicl_subgroup,
)
from r0.modules.priors.lib.tabicl_population_network import TabICLActivationOptions
from r0.modules.priors.lib.tabicl_scalar_mlp import sample_tabicl_scalar_mlp
from r0.modules.priors.lib.tabicl_scm_addressing import tabicl_tree_rng
from r0.modules.priors.lib.tabicl_subgroup_tree import (
    TREE_STREAMS,
    TabICLSubgroupTree,
    sample_tabicl_subgroup_tree,
)


@dataclass(frozen=True, slots=True)
class TabICLFixedSCMRequest:
    addressing: TabICLAddressing
    task: LinearRecipe
    max_features: int
    max_classes: int = 10
    mechanism_policy: str = "mix"
    activation_options: TabICLActivationOptions = TabICLActivationOptions()
    limits: CausalLimits = CausalLimits()
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = "tabicl-fixed-shape-noncausal-scm-request-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "tabicl-fixed-shape-noncausal-scm-request-r0-v1"
            or type(self.mechanism_policy) is not str
            or self.mechanism_policy not in ("tree", "mix")
        ):
            raise ValueError("invalid noncausal fixed SCM request")
        # Reuse geometry/cap validation, without changing that published record.
        TabICLFixedMLPRequest(
            **{
                f.name: getattr(self, f.name)
                for f in fields(TabICLFixedMLPRequest)
                if f.name != "version"
            }
        )

        # Frozen shells are not proof that nested records remained unchanged.
        self.addressing.__post_init__()
        self.task.__post_init__()
        self.activation_options.__post_init__()
        self.limits.__post_init__()
        self.raw_limits.__post_init__()

    def conversion(self, classes: int, mode: str) -> TabICLConversionOptions:
        return TabICLConversionOptions(
            self.max_features, classes, mode, limits=self.limits, raw_limits=self.raw_limits
        )


def scm_subgroup(request: TabICLFixedSCMRequest, task_id: int, episode_seed: int):
    address = request.addressing.address(task_id, episode_seed=episode_seed)
    group = sample_tabicl_group_prior(
        address.group_id,
        rng=address.rng("group"),
        options=request.activation_options,
        raw_limits=request.raw_limits,
    )
    return sample_tabicl_subgroup(
        group,
        address.coordinates[2],
        rng=address.rng("subgroup"),
        mechanism_policy=request.mechanism_policy,
    )


@dataclass(frozen=True, slots=True)
class TabICLAddressedSCM:
    request: TabICLFixedSCMRequest
    task_id: int
    episode_seed: int
    class_count: TabICLClassCount
    recipe: TabICLConvertedMLP | TabICLSubgroupTree
    version: str = "tabicl-addressed-noncausal-scm-r0-v1"

    @property
    def address(self):
        return self.request.addressing.address(self.task_id, episode_seed=self.episode_seed)

    @property
    def task(self):
        return self.recipe.task

    @property
    def limits(self):
        return self.request.limits

    @property
    def mechanism(self) -> str:
        return "tree" if type(self.recipe) is TabICLSubgroupTree else "mlp"

    def __post_init__(self) -> None:
        self.validate_custody()

    def validate_custody(self) -> None:
        if (
            self.version != "tabicl-addressed-noncausal-scm-r0-v1"
            or type(self.request) is not TabICLFixedSCMRequest
            or type(self.class_count) is not TabICLClassCount
            or type(self.recipe) not in (TabICLConvertedMLP, TabICLSubgroupTree)
        ):
            raise ValueError("invalid addressed noncausal SCM custody")
        self.request.__post_init__()
        address = self.address
        expected = scm_subgroup(self.request, self.task_id, self.episode_seed)
        classes = sample_tabicl_class_count_record(
            self.request.max_classes,
            rng=address.rng("class-count"),
            raw_limits=self.request.raw_limits,
        )
        if not exact_frozen_equal(classes, self.class_count):
            raise ValueError("SCM class count differs from logical table identity")
        if expected.mechanism != self.mechanism:
            raise ValueError("SCM family differs from shared subgroup selection")
        if isinstance(self.recipe, TabICLSubgroupTree):
            source = self.recipe
            subgroup, carrier = source.subgroup, source.base.task
            identity = (source.seed, source.task_id)
            actual = source.initial
            wanted = tuple(
                snapshot_generator(tabicl_tree_rng(address, role)) for role in TREE_STREAMS
            )
            graph = source.base
            raw = source.roots.profile.raw_limits
        else:
            source = self.recipe.source
            population = source.population
            network = population.source.network
            # Scalar constructor custody admits an exact SampledNetwork.
            from r0.modules.priors.lib.network_sampling_records import SampledNetwork

            if type(network) is not SampledNetwork:
                raise ValueError("SCM MLP requires sampled network custody")
            subgroup, carrier = source.subgroup, source.task
            identity = (population.seed, population.task_id)
            actual = (
                *network.initial,
                source.innovations.initial,
                *population.roots.initial_rng,
                *population.initial_rng,
                self.recipe.conversion.initial,
            )
            wanted = tuple(
                snapshot_generator(address.rng(role))
                for role in (
                    "named",
                    "weight",
                    "noise",
                    "root-model",
                    "root-selection",
                    "population",
                    "activation",
                    "conversion",
                )
            )
            graph, raw = population.base, network.request.raw_limits
        if (
            not exact_frozen_equal(subgroup, expected)
            or carrier != self.request.task
            or identity != (self.episode_seed, self.task_id)
            or raw != self.request.raw_limits
            or self.recipe.limits != self.limits
            or not exact_frozen_equal(actual, wanted)
            or self.recipe.conversion.options
            != self.request.conversion(
                classes.classes, str(expected.group.switch("multiclass_type"))
            )
        ):
            raise ValueError("SCM construction differs from request or logical identity")
        count, storage = function_record_cost(self, self.limits)
        cost = graph.admit()
        if (
            count + cost["parameters"] > self.limits.parameters
            or 4 * (storage + cost["estimated_working_bytes"]) > self.limits.working_bytes
        ):
            raise ValueError("addressed SCM aggregate limits exceeded")
        self.recipe.validate_custody()


def sample_tabicl_addressed_scm(
    request: TabICLFixedSCMRequest, *, task_id: int, episode_seed: int
) -> TabICLAddressedSCM:
    if type(request) is not TabICLFixedSCMRequest:
        raise ValueError("fresh SCM requires its fixed request")
    request.__post_init__()
    address = request.addressing.address(task_id, episode_seed=episode_seed)
    subgroup = scm_subgroup(request, task_id, episode_seed)
    classes = sample_tabicl_class_count_record(
        request.max_classes, rng=address.rng("class-count"), raw_limits=request.raw_limits
    )
    options = request.conversion(classes.classes, str(subgroup.group.switch("multiclass_type")))
    recipe: TabICLConvertedMLP | TabICLSubgroupTree
    if subgroup.mechanism == "tree":
        recipe = sample_tabicl_subgroup_tree(
            subgroup,
            request.task,
            options,
            seed=episode_seed,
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
    else:
        scalar = sample_tabicl_scalar_mlp(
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
        recipe = convert_tabicl_scalar_mlp(scalar, options, rng=address.rng("conversion"))
    return TabICLAddressedSCM(request, task_id, episode_seed, classes, recipe)
