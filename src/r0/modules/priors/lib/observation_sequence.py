"""Typed ordered observation controls; legacy missing-observation recipes stay separate."""

from dataclasses import dataclass
from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.column_projection import ColumnProjectionPlan
from r0.modules.priors.lib.feature_rotation import FeatureRotationPlan
from r0.modules.priors.lib.imputation import ImputationSpec
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.kumo_coarsening import KumoCoarseningPlan
from r0.modules.priors.lib.kumo_high_cardinality import KumoHighCardinalityPlan
from r0.modules.priors.lib.kumo_relabel import KumoRelabelPlan
from r0.modules.priors.lib.latent_confounding import LatentConfoundingPlan
from r0.modules.priors.lib.measurement_pipeline import MeasurementStage
from r0.modules.priors.lib.missingness import MissingnessPlan
from r0.modules.priors.lib.observation_encoding import ColumnEncoding
from r0.modules.priors.lib.paper_categorization import PaperCategorizationPlan
from r0.modules.priors.lib.quantile_observation import QuantileColumnSpec
from r0.modules.priors.lib.query_shift import QueryShiftSpec
from r0.modules.priors.lib.sampled_bins import SampledBinsPlan
from r0.modules.priors.lib.subgroup_observation import SubgroupObservationPlan
from r0.modules.priors.lib.support_moments import SupportMomentSpec
from r0.modules.priors.lib.support_quantile_target import SupportQuantileTargetPlan
from r0.modules.priors.lib.support_shortcuts import SupportShortcutPlan
from r0.modules.priors.lib.target_mixture_noise import TargetMixtureNoisePlan
from r0.modules.priors.lib.target_noise import TargetNoisePlan
from r0.modules.priors.lib.target_transform import SupportTargetTransformPlan, TargetTransformPlan


class _Stage:
    def __post_init__(self) -> None:
        entry = _STAGES.get(type(self))
        if entry is None:
            raise ValueError("unknown exact observation stage type")
        _, field, allowed = entry
        value: Any = getattr(self, field)
        items = value if field == "specs" else (value,)
        if type(items) is not tuple or not 1 <= len(cast(tuple[Any, ...], items)) <= 256:
            raise ValueError("observation stage requires bounded frozen controls")
        for item in cast(tuple[Any, ...], items):
            if type(item) not in allowed:
                raise ValueError("observation stage control type differs")
            item.__post_init__()

    @property
    def kind(self) -> str:
        return _STAGES[type(self)][0]


@dataclass(frozen=True, slots=True)
class SampledBinsObservationStage(_Stage):
    plan: SampledBinsPlan


@dataclass(frozen=True, slots=True)
class KumoCoarseningObservationStage(_Stage):
    plan: KumoCoarseningPlan


@dataclass(frozen=True, slots=True)
class KumoHighCardinalityObservationStage(_Stage):
    plan: KumoHighCardinalityPlan


@dataclass(frozen=True, slots=True)
class FeatureRotationObservationStage(_Stage):
    plan: FeatureRotationPlan


@dataclass(frozen=True, slots=True)
class PaperCategorizationObservationStage(_Stage):
    plan: PaperCategorizationPlan


@dataclass(frozen=True, slots=True)
class ColumnProjectionObservationStage(_Stage):
    plan: ColumnProjectionPlan


@dataclass(frozen=True, slots=True)
class MomentObservationStage(_Stage):
    specs: tuple[SupportMomentSpec, ...]


@dataclass(frozen=True, slots=True)
class QuantileObservationStage(_Stage):
    specs: tuple[QuantileColumnSpec, ...]


@dataclass(frozen=True, slots=True)
class MeasurementObservationStage(_Stage):
    specs: tuple[MeasurementStage, ...]


@dataclass(frozen=True, slots=True)
class ConfoundingObservationStage(_Stage):
    plan: LatentConfoundingPlan


@dataclass(frozen=True, slots=True)
class SubgroupObservationStage(_Stage):
    plan: SubgroupObservationPlan


@dataclass(frozen=True, slots=True)
class SupportShortcutObservationStage(_Stage):
    plan: SupportShortcutPlan


@dataclass(frozen=True, slots=True)
class QueryShiftObservationStage(_Stage):
    specs: tuple[QueryShiftSpec, ...]


@dataclass(frozen=True, slots=True)
class EncodingObservationStage(_Stage):
    specs: tuple[ColumnEncoding, ...]


@dataclass(frozen=True, slots=True)
class TargetTransformObservationStage(_Stage):
    plan: TargetTransformPlan | SupportTargetTransformPlan | SupportQuantileTargetPlan


@dataclass(frozen=True, slots=True)
class KumoRelabelObservationStage(_Stage):
    plan: KumoRelabelPlan


@dataclass(frozen=True, slots=True)
class TargetNoiseObservationStage(_Stage):
    plan: TargetNoisePlan | TargetMixtureNoisePlan


@dataclass(frozen=True, slots=True)
class MaskObservationStage(_Stage):
    plan: MissingnessPlan


@dataclass(frozen=True, slots=True)
class ImputationObservationStage(_Stage):
    specs: tuple[ImputationSpec, ...]


type ObservationStage = (
    KumoHighCardinalityObservationStage
    | KumoCoarseningObservationStage
    | SampledBinsObservationStage
    | FeatureRotationObservationStage
    | PaperCategorizationObservationStage
    | ColumnProjectionObservationStage
    | MomentObservationStage
    | QuantileObservationStage
    | MeasurementObservationStage
    | ConfoundingObservationStage
    | SubgroupObservationStage
    | SupportShortcutObservationStage
    | QueryShiftObservationStage
    | EncodingObservationStage
    | TargetTransformObservationStage
    | KumoRelabelObservationStage
    | TargetNoiseObservationStage
    | MaskObservationStage
    | ImputationObservationStage
)

_STAGES: dict[type[_Stage], tuple[str, str, tuple[type[Any], ...]]] = {
    SampledBinsObservationStage: ("sampled-bins", "plan", (SampledBinsPlan,)),
    KumoCoarseningObservationStage: ("kumo-coarsening", "plan", (KumoCoarseningPlan,)),
    KumoHighCardinalityObservationStage: (
        "kumo-high-cardinality",
        "plan",
        (KumoHighCardinalityPlan,),
    ),
    FeatureRotationObservationStage: ("feature-rotation", "plan", (FeatureRotationPlan,)),
    PaperCategorizationObservationStage: (
        "paper-categorization",
        "plan",
        (PaperCategorizationPlan,),
    ),
    ColumnProjectionObservationStage: ("column-projection", "plan", (ColumnProjectionPlan,)),
    MomentObservationStage: ("moments", "specs", (SupportMomentSpec,)),
    QuantileObservationStage: ("quantiles", "specs", (QuantileColumnSpec,)),
    MeasurementObservationStage: ("measurements", "specs", (MeasurementStage,)),
    ConfoundingObservationStage: ("confounding", "plan", (LatentConfoundingPlan,)),
    SubgroupObservationStage: ("subgroup", "plan", (SubgroupObservationPlan,)),
    SupportShortcutObservationStage: ("support-shortcut", "plan", (SupportShortcutPlan,)),
    QueryShiftObservationStage: ("query-shifts", "specs", (QueryShiftSpec,)),
    EncodingObservationStage: ("encoding", "specs", (ColumnEncoding,)),
    TargetTransformObservationStage: (
        "target-transform",
        "plan",
        (TargetTransformPlan, SupportTargetTransformPlan, SupportQuantileTargetPlan),
    ),
    KumoRelabelObservationStage: ("kumo-relabel", "plan", (KumoRelabelPlan,)),
    TargetNoiseObservationStage: (
        "target-noise",
        "plan",
        (TargetNoisePlan, TargetMixtureNoisePlan),
    ),
    MaskObservationStage: ("mask", "plan", (MissingnessPlan,)),
    ImputationObservationStage: ("imputation", "specs", (ImputationSpec,)),
}


@dataclass(frozen=True, slots=True)
class ObservationSequence:
    stages: tuple[ObservationStage, ...]
    limits: CausalLimits = CausalLimits()
    version: str = "r0-observation-sequence-plan-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "r0-observation-sequence-plan-v1"
            or type(self.limits) is not CausalLimits
            or type(self.stages) is not tuple
            or not 1 <= len(self.stages) <= 64
            or any(type(stage) not in _STAGES for stage in self.stages)
        ):
            raise ValueError("invalid bounded typed observation sequence")
        self.limits.__post_init__()
        for stage in self.stages:
            stage.__post_init__()
        projections = [
            i for i, s in enumerate(self.stages) if type(s) is ColumnProjectionObservationStage
        ]
        if projections and projections != [len(self.stages) - 1]:
            raise ValueError("column projection must be one terminal observation stage")
        masks = [i for i, s in enumerate(self.stages) if type(s) is MaskObservationStage]
        fills = [i for i, s in enumerate(self.stages) if type(s) is ImputationObservationStage]
        if len(masks) > 1 or len(fills) > 1 or fills and (not masks or fills[0] != masks[0] + 1):
            raise ValueError("sequence permits at most one mask and optional immediate imputation")
        if (
            masks
            and not fills
            and any(
                not isinstance(
                    s,
                    (
                        TargetNoiseObservationStage,
                        TargetTransformObservationStage,
                        FeatureRotationObservationStage,
                        ColumnProjectionObservationStage,
                    ),
                )
                for s in self.stages[masks[0] + 1 :]
            )
        ):
            raise ValueError("feature stages after masking require complete immediate imputation")
        function_record_cost(self, self.limits)
