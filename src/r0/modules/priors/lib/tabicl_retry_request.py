"""Whole-table retry policy; reduced attempt caps are an explicit r0 extension."""

from dataclasses import dataclass

from r0.modules.priors.lib.tabicl_filter import TabICLFilterOptions
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest


@dataclass(frozen=True, slots=True)
class TabICLRetryRequest:
    source: TabICLSourceRequest
    max_attempts: int = 100
    exhaustion: str = "return-final"
    filters: TabICLFilterOptions | None = None
    version: str = "tabicl-retry-request-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version not in ("tabicl-retry-request-r0-v1", "tabicl-retry-request-context-v2")
            or type(self.source) is not TabICLSourceRequest
            or type(self.max_attempts) is not int
            or not 1 <= self.max_attempts <= 100
            or type(self.exhaustion) is not str
            or self.exhaustion not in ("return-final", "raise")
            or self.filters is not None
            and type(self.filters) is not TabICLFilterOptions
        ):
            raise ValueError("invalid TabICL retry request")
        self.source.__post_init__()
        if self.filters is not None:
            self.filters.__post_init__()
            if self.filters.limits != self.source.limits:
                raise ValueError("filter and source resource budgets must agree")

    @property
    def context_only(self) -> bool:
        return self.version == "tabicl-retry-request-context-v2"

    @property
    def postprocess_version(self) -> str:
        return (
            "tabicl-postprocess-options-context-v2"
            if self.context_only
            else "tabicl-postprocess-options-v1"
        )

    @property
    def filter_options(self) -> TabICLFilterOptions:
        return self.filters or TabICLFilterOptions(limits=self.source.limits)
