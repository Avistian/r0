"""Source conversion choices, separated from operational resource limits."""

from dataclasses import dataclass

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits


@dataclass(frozen=True, slots=True)
class TabICLConversionOptions:
    max_features: int
    classes: int
    multiclass_type: str
    balanced: bool = False
    multiclass_ordered_prob: float = 0.0
    cat_prob: float = 0.2
    max_categories: int | None = None
    scale_by_max_features: bool = False
    permute_features: bool = True
    permute_labels: bool = True
    category_limit: int = 1024
    limits: CausalLimits = CausalLimits()
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = "tabicl-9530bd6-conversion-options-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "tabicl-9530bd6-conversion-options-v1"
            or type(self.max_features) is not int
            or not 1 <= self.max_features <= 1024
            or type(self.classes) is not int
            or self.classes != 0
            and not 2 <= self.classes <= 1024
            or self.multiclass_type not in ("value", "rank")
            or any(
                type(v) is not bool
                for v in (
                    self.balanced,
                    self.scale_by_max_features,
                    self.permute_features,
                    self.permute_labels,
                )
            )
            or any(
                not finite_number(v) or not 0 <= v <= 1
                for v in (self.multiclass_ordered_prob, self.cat_prob)
            )
            or self.max_categories is not None
            and (type(self.max_categories) is not int or self.max_categories < 2)
            or type(self.category_limit) is not int
            or not 2 <= self.category_limit <= 1_000_000
            or type(self.limits) is not CausalLimits
            or type(self.raw_limits) is not RawDrawLimits
        ):
            raise ValueError("invalid TabICL conversion options")
