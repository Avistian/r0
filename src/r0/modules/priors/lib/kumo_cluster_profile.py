"""Explicit Kumo cluster norm and caller-declared log-width spread profiles."""

from dataclasses import dataclass

from r0.modules.priors.lib.activation_sampling import finite_number

_PREFIX = "kumo-em-v1:"


@dataclass(frozen=True, slots=True)
class KumoClusterSpec:
    distance_p: int
    spread_low: float
    spread_high: float
    distance_q: float

    def __post_init__(self) -> None:
        if (
            type(self.distance_p) is not int
            or self.distance_p not in (1, 2)
            or any(
                not finite_number(v) for v in (self.spread_low, self.spread_high, self.distance_q)
            )
            or not 0 <= self.spread_low <= self.spread_high <= 10
            or not 1 <= self.distance_q <= 2
        ):
            raise ValueError("Kumo cluster requires L1/L2, spread bounds in [0,10], and q in [1,2]")

    def token(self) -> str:
        return _PREFIX + ":".join(
            (
                str(self.distance_p),
                str(float(self.spread_low)),
                str(float(self.spread_high)),
                str(float(self.distance_q)),
            )
        )


def cluster_spec(token: str) -> KumoClusterSpec | None:
    if not token.startswith(_PREFIX):
        return None
    if len(token) > 128:
        raise ValueError("Kumo cluster token exceeds bounded profile encoding")
    try:
        p, low, high, q = token[len(_PREFIX) :].split(":")
        spec = KumoClusterSpec(int(p), float(low), float(high), float(q))
    except (TypeError, ValueError) as error:
        raise ValueError("invalid Kumo cluster profile") from error
    if spec.token() != token:
        raise ValueError("Kumo cluster profile requires canonical encoding")
    return spec
