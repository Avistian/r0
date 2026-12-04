"""Finite authored cross-family requests; original config identity remains visible."""

from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

from r0.modules import generation as g
from r0.modules import priors as p

CONFIGS = (
    "smoke-cpu.toml",
    "polynomial-cpu.toml",
    "smooth-cpu.toml",
    "fourier-cpu.toml",
    "exact-gp-cpu.toml",
    "composite-cpu.toml",
    "dual-target-cpu.toml",
    "xavier-network-cpu.json",
)
PROFILES = ("affine", "mcar", "ordered-support")


def observation(profile: str):
    affine = p.MeasurementStage("affine", (0,), (("scale", -2.0), ("shift", 3.0)))
    if profile == "ordered-support":
        return g.OrderedObservationRequest.from_sequence(
            p.ObservationSequence(
                (
                    p.MeasurementObservationStage((affine,)),
                    p.MomentObservationStage((p.SupportMomentSpec(0),)),
                )
            ),
            seed=30,
        )
    return g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0.25 if profile == "mcar" else 0.0),
        measurements=(affine,) if profile == "affine" else (),
        seed=30,
    )


def cases(root: Path):
    for config in CONFIGS:
        base = g.load_request(root / "configs/generation" / config)
        variants = [(config.removesuffix(".toml").removesuffix(".json"), base)]
        if config == "smoke-cpu.toml":
            assert isinstance(base.recipe, p.LinearRecipe)
            variants.append(
                (
                    "linear-binary",
                    replace(
                        base,
                        recipe=replace(base.recipe, task_type="binary", classes=2, noise_ratio=0.0),
                    ),
                )
            )
        for name, run in variants:
            for seed in (27, 28):
                clean = replace(run, count=1, group_size=1, start=0, seed=seed, observation=None)
                for profile in PROFILES:
                    yield (
                        name,
                        config,
                        profile,
                        clean,
                        replace(clean, observation=observation(profile)),
                    )

    for config in (
        "sampled-observations-cpu.json",
        "simulator-mnar-cpu.json",
        "sampled-simulator-mnar-cpu.json",
        "ordered-observation-cpu.json",
    ):
        base = g.load_request(root / "configs/generation" / config)
        for seed in (27, 28):
            request = replace(base, count=1, group_size=1, start=0, seed=seed)
            yield (
                config.removesuffix(".json"),
                config,
                "configured",
                replace(request, observation=None),
                request,
            )


def public_recipe_types(value: Any = p.Recipe) -> set[str]:
    """Expand PEP695 and nested union aliases, failing closed on unknown members."""
    value = getattr(value, "__value__", value)
    members = get_args(value)
    if members:
        return set().union(*(public_recipe_types(member) for member in members))
    if isinstance(value, type):
        return {value.__name__}
    raise ValueError(f"unsupported recipe registry member: {value!r}")
