"""Mechanism checks using fresh, randomly permuted synthetic tables."""

import numpy as np
import torch

from r0.modules.episodes import Feature, PredictorView, Row

from .similarity_screen import error

CHALLENGES = ("xor", "conditional", "noise", "nonlinear", "categorical")


def challenge(name, seed, context=1024, queries=128):
    rng = np.random.default_rng(seed)
    n = context + queries
    f = 32 if name == "noise" else 12
    x = rng.standard_normal((n, f))
    cat = name == "categorical"
    if name == "xor":
        x[:, :2] = np.sign(x[:, :2])
        y = x[:, 0] * x[:, 1] < 0
    elif name == "conditional":
        y = np.where(x[:, 0] > 0, x[:, 1], x[:, 2]) > 0
    elif name == "noise":
        y = x[:, 0] > 0
    elif name == "nonlinear":
        y = np.abs(x[:, 0]) > 0.67
    elif cat:
        x[:, :2] = rng.integers(0, 3, size=(n, 2))
        y = x[:, 0] == x[:, 1]
    else:
        raise ValueError("unknown challenge")
    order = rng.permutation(f)
    features = tuple(
        Feature(str(i), "categorical" if cat and j < 2 else "continuous")
        for i, j in enumerate(order)
    )
    rows = tuple(
        Row(
            str(i),
            tuple(
                str(int(v)) if feature.kind == "categorical" else v
                for feature, v in zip(features, row, strict=True)
            ),
        )
        for i, row in enumerate(x[:, order].tolist())
    )
    labels = tuple("a" if t else "b" for t in y)
    return PredictorView(
        "binary", features, rows[:context], labels[:context], rows[context:], ("a", "b"), "declared"
    ), labels[context:]


@torch.inference_mode()
def diagnose(nets, repeats=12):
    result = {}
    for task in CHALLENGES:
        losses = {k: [] for k in nets}
        for seed in range(5000, 5000 + repeats):
            view, targets = challenge(task, seed)
            for k, net in nets.items():
                losses[k].append(float(error(net(view), targets)))
        result[task] = {k: sum(v) / len(v) for k, v in losses.items()}
        print(task, result[task], flush=True)
    return result
