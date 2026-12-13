"""Restrict a sampled proposal before drawing any receiving mechanism."""

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.joint_graph_plans import validate_graph_geometry

VERSION = "geometry-graph-bounded-fanin-v1"
MAX_PARENTS = 2
MAX_CHANNELS = 512


def effective_parents(
    parents: tuple[tuple[int, ...], ...],
    widths: tuple[int, ...],
    calibration_rows: int,
    limits: CausalLimits,
) -> tuple[tuple[int, ...], ...]:
    """Retain the longest allowed suffix of each declared incoming edge list."""
    validate_graph_geometry(parents, widths, calibration_rows, limits)
    result: list[tuple[int, ...]] = []
    for receiver, incoming in enumerate(parents):
        selected = incoming[-MAX_PARENTS:]
        if selected and widths[selected[-1]] > MAX_CHANNELS:
            raise ValueError(
                f"bounded fan-in at node {receiver} requires parent {selected[-1]} "
                f"with {widths[selected[-1]]} channels, exceeding {MAX_CHANNELS}"
            )
        if sum(widths[parent] for parent in selected) > MAX_CHANNELS:
            selected = selected[-1:]
        result.append(selected)
    return tuple(result)
