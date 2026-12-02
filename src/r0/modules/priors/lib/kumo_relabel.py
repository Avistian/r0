"""Post-observation Kumo relabel structure with explicitly authored function priors."""

import math
from dataclasses import dataclass
from typing import Any

from r0.modules.priors.lib.gp_column_decoding import gp_fields


@dataclass(frozen=True, slots=True)
class KumoRelabelPlan:
    probability: float = 0.1
    training_stage: int = 2
    max_features: int = 4
    family_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    weight_scale: float = 1.0
    bias_scale: float = 1.0
    hidden_width: int = 16
    gp_length_scale: float = 1.0
    gp_amplitude: float = 1.0
    gp_nugget: float = 1e-6
    max_gp_rows: int = 1024
    class_concentration: float = 1.0
    rank_jitter: float = 0.0
    version: str = "kumo-relabel-authored-priors-r0-v1"

    def __post_init__(self) -> None:
        numeric = (
            self.probability,
            self.weight_scale,
            self.bias_scale,
            self.gp_length_scale,
            self.gp_amplitude,
            self.gp_nugget,
            self.class_concentration,
            self.rank_jitter,
        )
        if (
            self.version != "kumo-relabel-authored-priors-r0-v1"
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in numeric)
            or not 0 <= self.probability <= 1
            or min(self.weight_scale, self.bias_scale) < 0
            or min(
                self.gp_length_scale, self.gp_amplitude, self.gp_nugget, self.class_concentration
            )
            <= 0
            or not 0 <= self.rank_jitter <= 0.5
            or type(self.training_stage) is not int
            or self.training_stage not in (1, 2, 3)
            or type(self.max_features) is not int
            or not 1 <= self.max_features <= 4
            or type(self.hidden_width) is not int
            or not 1 <= self.hidden_width <= 127
            or type(self.max_gp_rows) is not int
            or not 2 <= self.max_gp_rows <= 4096
            or type(self.family_weights) is not tuple
            or len(self.family_weights) != 3
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or v < 0
                for v in self.family_weights
            )
            or max(self.family_weights) <= 0
        ):
            raise ValueError("invalid bounded Kumo relabel policy or authored function prior")


def kumo_relabel_from_dict(data: dict[str, Any]) -> KumoRelabelPlan:
    fields = gp_fields(data, KumoRelabelPlan)
    if type(fields["family_weights"]) not in (tuple, list):
        raise ValueError("Kumo relabel family weights require an explicit sequence")
    fields["family_weights"] = tuple(fields["family_weights"])
    return KumoRelabelPlan(**fields)
