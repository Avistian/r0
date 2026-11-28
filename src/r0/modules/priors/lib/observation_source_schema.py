"""Strict restoration of the original typed observation schema."""

from typing import Any, cast

from r0.modules.priors.lib.training_features import TrainingFeature


def observation_source_schema(record: dict[str, Any]) -> tuple[TrainingFeature, ...]:
    raw = record["encoding"]["source_schema"]
    if type(raw) is not list or len(cast(list[Any], raw)) > 256:
        raise ValueError("encoding source schema must be a bounded array")
    features: list[TrainingFeature] = []
    for item in cast(list[Any], raw):
        if type(item) is not dict:
            raise ValueError("encoding source feature must be an object")
        fields = cast(dict[str, Any], item)
        if set(fields) != {"kind", "vocabulary"} or type(fields["vocabulary"]) is not list:
            raise ValueError("encoding source feature fields differ")
        features.append(
            TrainingFeature(fields["kind"], tuple(cast(list[Any], fields["vocabulary"])))
        )
    return tuple(features)
