"""Dynamic source controls; old fixed-shape request versions remain unchanged."""

from dataclasses import dataclass

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_population_network import TabICLActivationOptions
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions


@dataclass(frozen=True, slots=True)
class TabICLSourceRequest:
    addressing: TabICLAddressing
    shape_options: TabICLShapeOptions
    max_classes: int = 10
    mechanism_policy: str = "mlp"
    is_causal: bool = True
    activation_options: TabICLActivationOptions = TabICLActivationOptions()
    limits: CausalLimits = CausalLimits()
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = "tabicl-source-request-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "tabicl-source-request-r0-v1"
            or type(self.addressing) is not TabICLAddressing
            or type(self.shape_options) is not TabICLShapeOptions
            or type(self.max_classes) is not int
            or self.max_classes != 0
            and not 2 <= self.max_classes <= 100
            or type(self.mechanism_policy) is not str
            or self.mechanism_policy not in ("mlp", "tree", "mix")
            or type(self.is_causal) is not bool
            or type(self.activation_options) is not TabICLActivationOptions
            or type(self.limits) is not CausalLimits
            or type(self.raw_limits) is not RawDrawLimits
        ):
            raise ValueError("invalid dynamic TabICL source request")
        for record in (
            self.addressing,
            self.shape_options,
            self.activation_options,
            self.limits,
            self.raw_limits,
        ):
            record.__post_init__()
        if self.shape_options.raw_limits != self.raw_limits:
            raise ValueError("shape and mechanism raw budgets must agree")
