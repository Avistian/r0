"""Fresh category lookups with balanced contexts, exact answers and random column placement."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from mixture367.mixture_validation import metric
from mixture367.tabicl_transfer import load_run

from r0.modules.episodes import Feature, PredictorView, Row


def task(seed, levels, width):
    rng = np.random.default_rng([84621, seed, levels, width])
    c, q = 256, 64
    indices = np.concatenate([rng.permutation(n) % levels for n in (c, q)])
    names = [f"k{x}" for x in rng.permutation(levels)]
    mapping = rng.permutation(levels) % 2
    j = int(rng.integers(width))
    features = tuple(
        Feature(str(i), "categorical" if i == j else "continuous") for i in range(width)
    )
    rows = []
    for i, (category, noise) in enumerate(
        zip(indices, rng.standard_normal((c + q, width)), strict=True)
    ):
        values = noise.tolist()
        values[j] = names[category]
        rows.append(Row(str(i), tuple(values)))
    y = tuple(str(v) for v in mapping[indices])
    view = PredictorView(
        "binary", features, tuple(rows[:c]), y[:c], tuple(rows[c:]), ("0", "1"), "declared"
    )
    # Oracle has only the designated context column and context labels.
    dictionary = {
        row.values[j]: label for row, label in zip(view.context, view.context_targets, strict=True)
    }
    assert len(dictionary) == levels
    assert tuple(dictionary[r.values[j]] for r in view.queries) == y[c:]
    assert y[:c].count("1") == c // 2
    assert y[c:].count("1") == q // 2
    return view, y[c:]


def flip(labels):
    return tuple("1" if k == "0" else "0" for k in labels)


@torch.inference_mode()
def measure(net, view, y):
    p = net(view)
    other = net(replace(view, context_targets=flip(view.context_targets)))
    assert p.query_ids == other.query_ids == view.query_ids
    assert p.classes == other.classes == view.classes
    truth = torch.tensor([int(k) for k in y])
    ok = p.values.argmax(1) == truth
    reverse = other.values.argmax(1) == (1 - truth)
    return dict(
        brier=(metric(p, y) + metric(other, flip(y))) / 2,
        accuracy=float((ok.float().mean() + reverse.float().mean()) / 2),
        both=float((ok & reverse).float().mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    net, _, metadata = load_run(args.run)
    results = {}
    for width in (1, 12):
        for levels in (4, 16, 64):
            rows = [measure(net, *task(i, levels, width)) for i in range(16)]
            result = {k: fmean(r[k] for r in rows) for k in rows[0]}
            results[f"{width}x{levels}"] = result
            print(width, levels, result, flush=True)
    with args.out.open("x") as stream:
        print(
            json.dumps(
                dict(fingerprint=metadata["fingerprint"], results=results),
                allow_nan=False,
                indent=2,
            ),
            file=stream,
        )


if __name__ == "__main__":
    main()
