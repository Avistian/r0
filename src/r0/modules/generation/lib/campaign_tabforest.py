"""Explicit standalone fitted-tree cells, including the source-size batch regime."""

from dataclasses import replace

from r0.modules import priors as p
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.requests import RunRequest


def tabforest_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    base = p.TabForestRecipe(limits=limits or p.CausalLimits())
    regimes = (
        (
            "small-context",
            replace(base, rows=32, context_rows=4, max_features=8, base_size=64, max_depth=8),
        ),
        (
            "binary",
            replace(base, rows=128, context_rows=64, max_features=16, max_classes=3),
        ),
        ("source-batch", base),
        (
            "paper-depth",
            replace(
                base,
                rows=256,
                context_rows=32,
                min_features=32,
                max_features=32,
                min_depth=25,
                max_depth=25,
                base_size=1024,
            ),
        ),
    )
    return tuple(
        CoverageStratum(
            f"fitted-tree.{family}.{shape}",
            RunRequest(
                replace(recipe, categorical_x=categorical),
                seed,
                1,
                max_seconds=120,
                max_bytes=2 * 1024**3 if shape == "source-batch" else 256 * 1024**2,
                group_size=8,
                causal_limits=limits,
            ),
            minimum=minimum,
            tags=(
                ("campaign", version),
                ("group", "fitted-tree"),
                ("family", family),
                ("shape", shape),
                ("task", "binary" if shape == "binary" else "sampled-classification"),
                ("missingness", "none"),
                ("provenance", "source-shaped-r0"),
            ),
        )
        for family, categorical in (("tabforest-numeric", False), ("tabforest-mixed", True))
        for shape, recipe in regimes
    )
