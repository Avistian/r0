"""Strict discriminated stage decoding and caller-bound sequence admission."""

from dataclasses import asdict, fields
from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.column_projection import ColumnProjectionPlan
from r0.modules.priors.lib.feature_rotation import FeatureRotationPlan
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.imputation import imputation_specs_from_dict
from r0.modules.priors.lib.kumo_coarsening import kumo_coarsening_from_dict
from r0.modules.priors.lib.kumo_high_cardinality import kumo_high_cardinality_from_dict
from r0.modules.priors.lib.kumo_relabel import kumo_relabel_from_dict
from r0.modules.priors.lib.latent_confounding import latent_confounding_from_dict
from r0.modules.priors.lib.measurement_observation import measurement_stages_from_dict
from r0.modules.priors.lib.missingness import missingness_plan_from_dict
from r0.modules.priors.lib.observation_encoding import column_encodings_from_dict
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.observation_sequence import (
    ColumnProjectionObservationStage,
    ConfoundingObservationStage,
    EncodingObservationStage,
    FeatureRotationObservationStage,
    ImputationObservationStage,
    KumoCoarseningObservationStage,
    KumoHighCardinalityObservationStage,
    KumoRelabelObservationStage,
    MaskObservationStage,
    MeasurementObservationStage,
    MomentObservationStage,
    ObservationSequence,
    ObservationStage,
    PaperCategorizationObservationStage,
    QuantileObservationStage,
    QueryShiftObservationStage,
    SampledBinsObservationStage,
    SubgroupObservationStage,
    SupportShortcutObservationStage,
    TargetNoiseObservationStage,
    TargetTransformObservationStage,
)
from r0.modules.priors.lib.paper_categorization import PaperCategorizationPlan
from r0.modules.priors.lib.quantile_observation import quantile_specs_from_dict
from r0.modules.priors.lib.query_shift import query_shift_specs_from_dict
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.sampled_bins import SampledBinsPlan
from r0.modules.priors.lib.subgroup_observation import subgroup_observation_from_dict
from r0.modules.priors.lib.support_moments import support_moment_specs_from_dict
from r0.modules.priors.lib.support_shortcuts import support_shortcut_from_dict
from r0.modules.priors.lib.target_noise import target_noise_from_dict
from r0.modules.priors.lib.target_transform import target_transform_from_dict


def observation_sequence_record(sequence: ObservationSequence) -> dict[str, Any]:
    return {
        "version": sequence.version,
        "limits": asdict(sequence.limits),
        "stages": [{"kind": s.kind, "controls": asdict(s)} for s in sequence.stages],
    }


_DEFAULT = CausalLimits()


def _decode_sequence(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> ObservationSequence:
    observation_metadata_cost(data, limits)
    values = gp_fields(data, ObservationSequence)
    cap = CausalLimits(**gp_fields(values["limits"], CausalLimits))
    if any(getattr(cap, f.name) > getattr(limits, f.name) for f in fields(limits)):
        raise ValueError("observation sequence exceeds caller limits")
    raw = values["stages"]
    if type(raw) not in (list, tuple) or not 1 <= len(raw) <= 64:
        raise ValueError("observation sequence stage limit exceeded")
    stages: list[ObservationStage] = []
    for item in raw:
        if type(item) is not dict or set(cast(dict[str, Any], item)) != {"kind", "controls"}:
            raise ValueError("observation stage fields differ")
        item = cast(dict[str, Any], item)
        kind, control = item["kind"], item["controls"]
        if type(control) is not dict:
            raise ValueError("observation stage controls must be object")
        control = cast(dict[str, Any], control)
        stage: ObservationStage
        if kind == "sampled-bins":
            options = gp_fields(control.get("plan"), SampledBinsPlan)
            options["columns"] = tuple(options["columns"])
            options["cardinalities"] = tuple(options["cardinalities"])
            stage = SampledBinsObservationStage(SampledBinsPlan(**options))
        elif kind == "feature-rotation":
            stage = FeatureRotationObservationStage(
                FeatureRotationPlan(**gp_fields(control.get("plan"), FeatureRotationPlan))
            )
        elif kind == "kumo-coarsening":
            stage = KumoCoarseningObservationStage(
                kumo_coarsening_from_dict(cast(dict[str, Any], control.get("plan")))
            )
        elif kind == "kumo-high-cardinality":
            stage = KumoHighCardinalityObservationStage(
                kumo_high_cardinality_from_dict(cast(dict[str, Any], control.get("plan")))
            )
        elif kind == "paper-categorization":
            plan = dict(control["plan"])
            for key in ("columns", "cardinalities", "fraction", "shuffle_fraction"):
                plan[key] = tuple(plan[key])
            stage = PaperCategorizationObservationStage(PaperCategorizationPlan(**plan))
        elif kind == "column-projection":
            projection = gp_fields(control.get("plan"), ColumnProjectionPlan)
            if type(projection["columns"]) not in (list, tuple):
                raise ValueError("projection columns must be an array")
            projection["columns"] = tuple(projection["columns"])
            stage = ColumnProjectionObservationStage(ColumnProjectionPlan(**projection))
        elif kind == "moments":
            stage = MomentObservationStage(support_moment_specs_from_dict(control.get("specs")))
        elif kind == "quantiles":
            stage = QuantileObservationStage(quantile_specs_from_dict(control.get("specs")))
        elif kind == "measurements":
            stage = MeasurementObservationStage(measurement_stages_from_dict(control.get("specs")))
        elif kind == "confounding":
            stage = ConfoundingObservationStage(latent_confounding_from_dict(control.get("plan")))
        elif kind == "support-shortcut":
            stage = SupportShortcutObservationStage(support_shortcut_from_dict(control.get("plan")))
        elif kind == "subgroup":
            stage = SubgroupObservationStage(subgroup_observation_from_dict(control.get("plan")))
        elif kind == "query-shifts":
            stage = QueryShiftObservationStage(query_shift_specs_from_dict(control.get("specs")))
        elif kind == "encoding":
            stage = EncodingObservationStage(column_encodings_from_dict(control.get("specs")))
        elif kind == "target-transform":
            stage = TargetTransformObservationStage(target_transform_from_dict(control.get("plan")))
        elif kind == "kumo-relabel":
            stage = KumoRelabelObservationStage(
                kumo_relabel_from_dict(cast(dict[str, Any], control.get("plan")))
            )
        elif kind == "target-noise":
            stage = TargetNoiseObservationStage(target_noise_from_dict(control.get("plan")))
        elif kind == "mask":
            stage = MaskObservationStage(
                missingness_plan_from_dict(cast(dict[str, Any], control.get("plan")))
            )
        elif kind == "imputation":
            stage = ImputationObservationStage(imputation_specs_from_dict(control.get("specs")))
        else:
            raise ValueError("unknown observation stage kind")
        if encode(asdict(stage)) != encode(control):
            raise ValueError("observation stage controls contain missing/unknown fields")
        stages.append(stage)
    return ObservationSequence(tuple(stages), cap, values["version"])


def observation_sequence_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> ObservationSequence:
    try:
        return _decode_sequence(data, limits=limits)
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed ordered observation controls") from error
