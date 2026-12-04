"""MITRA-v2 conditional chain-backbone/independent-skip topology law."""

from dataclasses import dataclass

from r0.modules.priors.lib.activation_sampling import finite_number


@dataclass(frozen=True, slots=True)
class ChainSkipGraphPrior:
    """Fixed source-supported node count; other skip probabilities are controls.

    Section 2.3 specifies three through seven nodes and skip probability 0.4,
    but does not state the count distribution. No count law is invented here.
    """

    nodes: int
    skip_probability: float = 0.4
    version: str = "chain-skip-graph-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "chain-skip-graph-r0-v1"
            or type(self.nodes) is not int
            or not 3 <= self.nodes <= 7
            or not finite_number(self.skip_probability)
            or not 0 <= self.skip_probability <= 1
        ):
            raise ValueError("chain-skip prior requires 3–7 nodes and a finite probability")
