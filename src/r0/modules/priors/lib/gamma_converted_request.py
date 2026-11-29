"""Sample category vocabulary sizes before the existing typed graph constructor."""

from dataclasses import dataclass, replace

from r0.modules.priors.lib.converted_graph_request import ConvertedGraphRequest
from r0.modules.priors.lib.gamma_cardinality import GammaCardinalityPrior
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits


@dataclass(frozen=True, slots=True)
class GammaConvertedRequest:
    template: ConvertedGraphRequest
    feature_priors: tuple[GammaCardinalityPrior | None, ...]
    target_prior: GammaCardinalityPrior | None = None
    version: str = "gamma-converted-request-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "gamma-converted-request-r0-v1"
            or type(self.template) is not ConvertedGraphRequest
            or type(self.feature_priors) is not tuple
            or len(self.feature_priors) != len(self.template.vocabularies)
            or any(
                p is not None and type(p) is not GammaCardinalityPrior
                for p in (*self.feature_priors, self.target_prior)
            )
            or not any(p is not None for p in (*self.feature_priors, self.target_prior))
        ):
            raise ValueError("Gamma converted request requires aligned frozen cardinality priors")
        # Maximum is an operational rejection boundary, not a truncated Gamma law.
        # Validate downstream vocabulary/task geometry at that boundary before draws.
        self.resolve(tuple(p.maximum for p in self.priors))

    @property
    def priors(self) -> tuple[GammaCardinalityPrior, ...]:
        return tuple(p for p in (*self.feature_priors, self.target_prior) if p is not None)

    def resolve(self, counts: tuple[int, ...]) -> ConvertedGraphRequest:
        if len(counts) != len(self.priors) or any(
            type(k) is not int or not p.offset <= k <= p.maximum
            for k, p in zip(counts, self.priors, strict=True)
        ):
            raise ValueError("Gamma cardinalities differ from their declared bounds")
        limits = self.template.limits
        if sum(counts) > limits.parameters or 256 * sum(counts) > limits.working_bytes:
            raise ValueError("Gamma vocabulary allocation exceeds caller limits")
        chosen = iter(counts)
        vocabularies = tuple(
            original if prior is None else tuple(f"category-{i}" for i in range(next(chosen)))
            for original, prior in zip(self.template.vocabularies, self.feature_priors, strict=True)
        )
        target = (
            self.template.target_vocabulary
            if self.target_prior is None
            else tuple(f"category-{i}" for i in range(next(chosen)))
        )
        numbers, storage = function_record_cost((self, vocabularies, target), limits)
        # Reserve parent request, full scalar receipts and their snapshots, plus
        # the duplicated child request/recipe metadata in this envelope.
        reserved_numbers = 8 * numbers + 1024 * len(self.priors)
        reserved_bytes = (
            8 * storage
            + len(self.priors) * (4 * self.template.raw_limits.state_bytes + 32768)
            + 8 * 1024**2
        )
        if limits.parameters <= reserved_numbers or limits.working_bytes <= reserved_bytes:
            raise ValueError("Gamma converted envelope resource limit exceeded")
        raw = self.template.raw_limits
        if raw.draws <= len(self.priors) or raw.numbers <= len(self.priors):
            raise ValueError("Gamma converted combined raw draw limit exceeded")
        if raw.working_bytes <= reserved_bytes + 2 * raw.state_bytes:
            raise ValueError("Gamma converted combined raw storage limit exceeded")
        return replace(
            self.template,
            vocabularies=vocabularies,
            target_vocabulary=target,
            limits=replace(
                limits,
                parameters=limits.parameters - reserved_numbers,
                working_bytes=limits.working_bytes - reserved_bytes,
            ),
            raw_limits=RawDrawLimits(
                raw.draws - len(self.priors),
                raw.numbers - len(self.priors),
                raw.working_bytes - reserved_bytes,
                raw.state_bytes,
            ),
        )
