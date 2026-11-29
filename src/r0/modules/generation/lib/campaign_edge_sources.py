"""Declared small reference graphs for edge-noise coverage, never fitted on task rows."""

import numpy as np

from r0.modules import priors as p


def edge_campaign_source(
    aggregation: str, *, typed: bool, task_type: str, broad: bool, limits: p.CausalLimits | None
) -> p.FunctionalCausalRecipe | p.ConvertedCausalRecipe:
    if task_type not in ("regression", "binary", "multiclass"):
        raise ValueError("edge campaign requires a supported task type")
    width = 3 if broad else 2
    classes = 0 if task_type == "regression" else 2 if task_type == "binary" else 3
    task = p.LinearRecipe(
        rows=128 if broad else 32,
        context_rows=32 if broad else 8,
        features=2,
        signal_features=2,
        active_features=2,
        task_type=task_type,
        classes=classes,
    )
    identity = tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
    first = p.FrozenLinearFunction(identity)
    second = p.FrozenLinearFunction(
        tuple(
            tuple((1.5 if i % 2 == 0 else -0.75) * v for v in row) for i, row in enumerate(identity)
        )
    )
    roots = (
        p.FunctionalCausalNode((), first, p.JointRootBase("gaussian", width)),
        p.FunctionalCausalNode(
            (), second, p.JointRootBase("uniform" if broad else "gaussian", width)
        ),
    )
    joint = (
        p.FrozenLinearFunction(
            tuple(
                tuple(0.25 * float(j % width == i) for j in range(2 * width)) for i in range(width)
            )
        )
        if broad
        else None
    )
    members = 3 if broad else 2
    reducer = None
    if aggregation == "mlp":
        # A fixed independent reference grid establishes the nonlinear wrapper.
        # No emitted/context/query rows enter this calibration.
        grid = np.linspace(-2.0, 2.0, 32 * width).reshape(32, width)
        activation = p.calibrate_source_activation(
            p.CausalActivation("tanh"),
            grid,
            rng=np.random.default_rng(309),
            scale=1.0,
            calibration_id=f"edge-campaign-reference-width-{width}",
            limits=limits or p.CausalLimits(),
        )
        linear = p.FrozenLinearFunction(
            tuple(
                tuple(
                    (j // width + 1) / members if j % width == i else 0.0
                    for j in range(members * width)
                )
                for i in range(width)
            )
        )
        reducer = p.FrozenMLPFunction((linear,), (activation,), end_activation=True)
    combined = p.FunctionalCausalNode(
        (0, 1),
        p.FrozenParentFunction(
            (first, second),
            aggregation,
            joint=joint,
            weights=((0.2, 0.3, 0.5) if broad else (0.25, 0.75))
            if aggregation == "weighted"
            else (),
            reducer=reducer,
        ),
    )
    outputs = classes if task_type == "multiclass" and not typed else 1
    readout = p.FunctionalCausalNode(
        (2,),
        p.FrozenLinearFunction(
            tuple(
                tuple((1.0 if j % outputs == i else -0.5) / (j + 1) for j in range(width))
                for i in range(outputs)
            )
        ),
    )
    if not typed:
        return p.FunctionalCausalRecipe(
            task,
            (*roots, combined, readout),
            ((0, 0), (1, 0)),
            tuple((3, i) for i in range(outputs)),
            limits=limits or p.CausalLimits(),
        )

    def converter(name: str, count: int) -> p.PrototypeCategoricalConverter:
        centers = tuple(
            tuple((i - (count - 1) / 2) * (1 if j % 2 == 0 else -1) for j in range(width))
            for i in range(count)
        )
        embeddings = tuple(
            tuple(
                (i + 1) * (j + 1) / count if (i + j) % 2 == 0 else -(i + 1) / (j + 1)
                for j in range(width)
            )
            for i in range(count)
        )
        return p.PrototypeCategoricalConverter(
            name,
            0,
            width,
            tuple(f"category-{i}" for i in range(count)),
            "prototype_embed",
            centers,
            embeddings=embeddings,
        )

    nodes = (
        p.ConvertedCausalNode(roots[0], (converter("kind", 3),)),
        p.ConvertedCausalNode(roots[1]),
        p.ConvertedCausalNode(combined, (converter("target", classes or 3),)),
        p.ConvertedCausalNode(readout),
    )
    return p.ConvertedCausalRecipe(
        task,
        nodes,
        (p.ConvertedReadout(0, capture="kind"), p.ConvertedReadout(1, channel=0)),
        p.ConvertedReadout(2, capture="target") if classes else p.ConvertedReadout(3, channel=0),
        limits=limits or p.CausalLimits(),
    )
