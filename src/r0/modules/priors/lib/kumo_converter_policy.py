"""Versioned Kumo stage gate constants; unspecified converter laws stay caller-owned."""

from r0.modules.priors.lib.parameter_preferences import NumericalParameter

KUMO_PRIOR_VERSIONS = tuple(
    f"independent-category-kumo-stage-{stage}-prior-v1" for stage in (1, 2, 3)
)
ARGMAX_PLAN = "independent-category-kumo-argmax-plan-v1"
ARGMAX_CONVERTER = "categorical-converter-source-argmax-v1"


def kumo_stage(version: str) -> int | None:
    return KUMO_PRIOR_VERSIONS.index(version) + 1 if version in KUMO_PRIOR_VERSIONS else None


def kumo_gate_request(stage: int) -> NumericalParameter:
    if type(stage) is not int or stage not in (2, 3):
        raise ValueError("Kumo argmax gate applies only in stages2 and3")
    return NumericalParameter(f"kumo_argmax_gate_stage{stage}_v1", 0.0, 1.0, mode="local")
