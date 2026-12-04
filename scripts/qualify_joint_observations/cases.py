"""Frozen finite factorial cells; no sampled survivor selection or paper-default claim."""

import json
from dataclasses import replace
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p

SEEDS = (31, 47)
PROFILES = (
    "identity",
    "affine",
    "heavy-noise-clip",
    "duplicates-block",
    "typed-self-mnar",
    "near-empty",
    "mar-outliers",
    "count-block",
    "target-corruption",
    "constant-target",
)


def sources(root: Path):
    controls = p.LinearRecipe(
        rows=64, context_rows=16, features=4, signal_features=4, active_features=2, noise_ratio=0.3
    )
    yield "linear", g.RunRequest(controls, seed=31, count=1, max_seconds=120, max_bytes=32_000_000)
    yield (
        "binary-rare",
        g.RunRequest(
            replace(
                controls,
                task_type="binary",
                classes=2,
                noise_ratio=0.0,
                class_offsets=(-4.0,),
                separation=0.5,
            ),
            seed=31,
            count=1,
            max_seconds=120,
            max_bytes=32_000_000,
        ),
    )
    yield (
        "multiclass-rare",
        g.RunRequest(
            replace(
                controls,
                task_type="multiclass",
                classes=4,
                noise_ratio=0.0,
                class_offsets=(0.0, -2.0, -4.0, -6.0),
                separation=0.5,
            ),
            seed=31,
            count=1,
            max_seconds=120,
            max_bytes=32_000_000,
        ),
    )
    yield (
        "wide-weak",
        g.RunRequest(
            replace(controls, features=128, context_rows=2, noise_ratio=100.0),
            seed=31,
            count=1,
            max_seconds=120,
            max_bytes=32_000_000,
        ),
    )
    for name in ("polynomial", "smooth", "fourier"):
        request = g.load_request(root / "configs" / "generation" / f"{name}-cpu.toml")
        recipe = replace(request.recipe, task=controls)
        if name == "smooth":
            recipe = replace(recipe, terms=8)
        if name == "fourier":
            recipe = replace(recipe, terms=16, calibration_rows=256)
        yield name, replace(request, recipe=recipe, count=1, group_size=1)
    for name, config in (
        ("forest", "direct-forest-cpu.json"),
        ("network", "xavier-network-cpu.json"),
    ):
        request = g.load_request(root / "configs" / "generation" / config)
        if name == "forest":
            request = replace(
                request,
                recipe=replace(
                    request.recipe,
                    features=replace(request.recipe.features, categorical_fraction=(0.0, 0.0)),
                ),
            )
        if name == "network":
            controls = json.loads(request.construction.controls_json)["source"]
            request = replace(request, construction=g.GraphConstruction(json.dumps(controls), 73))
        yield name, replace(request, count=1, group_size=1)
    controls = p.LinearRecipe(
        rows=64, context_rows=16, features=4, signal_features=4, active_features=2, noise_ratio=0.3
    )
    task = replace(
        controls,
        task_type="multiclass",
        classes=3,
        features=2,
        signal_features=2,
        active_features=2,
        noise_ratio=0,
    )
    roots = tuple(
        p.NativeCausalNode(
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            )
        )
        for _ in range(2)
    )
    target = p.NativeCausalNode(
        p.FunctionalCausalNode(
            (0, 1), p.FrozenLinearFunction(((0.2, 0.1), (-0.2, 0.1), (0.1, -0.2)))
        ),
        p.FrequencyVariableDomain(
            "categorical",
            ("common", "rare", "very-rare"),
            "softmax",
            frequencies=(0.95, 0.04, 0.01),
        ),
    )
    recipe = p.NativeCausalRecipe(task, (*roots, target), ((0, 0), (1, 0)), (2, 0))
    yield "native", g.RunRequest(recipe, seed=31, count=1, max_seconds=120, max_bytes=32_000_000)


def measure(kind, columns=(0,), **parameters):
    return p.MeasurementObservationStage(
        (p.MeasurementStage(kind, columns, tuple(parameters.items())),)
    )


def sequence(profile, task_type):
    if profile == "constant-target" and task_type != "regression":
        return None, "declared-regression-only-target-map"
    if profile == "identity":
        stages = (measure("affine"),)
    elif profile == "affine":
        stages = (measure("affine", scale=-2.0, shift=3.0),)
    elif profile == "heavy-noise-clip":
        stages = (
            measure("signed-power", power=3.0),
            measure("student-noise", df=1.5, scale=0.2),
            measure("clip", lower=-5.0, upper=5.0),
        )
    elif profile == "duplicates-block":
        stages = (
            measure("linear-mix", (0, 1), w_0_0=1.0, w_0_1=0.0, w_1_0=1.0, w_1_1=0.0),
            p.MaskObservationStage(
                p.MissingnessPlan("block", (0, 1), probability=0.6, block_rows=4)
            ),
        )
    elif profile == "typed-self-mnar":
        stages = (
            p.EncodingObservationStage(
                (
                    p.ColumnEncoding(
                        1, "ordinal", (-3.0, 0.0, 3.0), ("low-tail", "low", "high", "high-tail")
                    ),
                )
            ),
            p.MaskObservationStage(p.MissingnessPlan("mnar-self", (0,), intercept=-1.0, slope=2.0)),
        )
    elif profile == "near-empty":
        stages = (p.MaskObservationStage(p.MissingnessPlan("mcar", (0, 1), probability=0.98)),)
    elif profile == "mar-outliers":
        stages = (
            measure("outliers", (1,), probability=0.2, scale=8.0),
            p.MaskObservationStage(
                p.MissingnessPlan("mar", (0,), drivers=(1,), coefficients=(0.5,), intercept=-1.0)
            ),
        )
    elif profile == "count-block":
        stages = (
            measure("poisson-count", slope=0.2),
            p.EncodingObservationStage((p.ColumnEncoding(0, "count"),)),
            p.MaskObservationStage(
                p.MissingnessPlan("rectangle", (0, 1), probability=0.4, block_rows=4)
            ),
        )
    elif profile == "target-corruption":
        plan = (
            p.TargetNoisePlan("gaussian", scale=2.0)
            if task_type == "regression"
            else (p.TargetNoisePlan("uniform-replacement", probability=0.5))
        )
        stages = (p.TargetNoiseObservationStage(plan),)
    elif profile == "constant-target":
        stages = (
            p.TargetTransformObservationStage(
                p.TargetTransformPlan((p.MeasurementStage("affine", (0,), (("scale", 0.0),)),))
            ),
        )
    elif profile == "invalid-domain":
        stages = (measure("affine", scale=0.0, shift=-1.0), measure("log"))
    elif profile == "invalid-schema":
        stages = (
            p.EncodingObservationStage((p.ColumnEncoding(0, "binary", (0.0,), ("a", "b")),)),
            measure("affine"),
        )
    else:
        raise ValueError(profile)
    return p.ObservationSequence(stages), None


def cases(root: Path):
    for family, template in sources(root):
        for seed in SEEDS:
            request = replace(
                template,
                seed=seed,
                start=0,
                count=1,
                group_size=1,
                observation=None,
                max_bytes=32_000_000,
                max_seconds=120,
            )
            task_type = (
                request.recipe.task_type
                if type(request.recipe) is p.LinearRecipe
                else (request.recipe.task.task_type)
            )
            for profile in PROFILES:
                seq, exclusion = sequence(profile, task_type)
                yield family, profile, seed, request, seq, exclusion
    template = next(iter(sources(root)))[1]
    for profile in ("invalid-domain", "invalid-schema"):
        seq, _ = sequence(profile, "regression")
        yield "linear", profile, 31, template, seq, None
