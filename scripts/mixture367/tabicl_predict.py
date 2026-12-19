"""Predict a typed table using one TabICLv2 checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from r0.modules import model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, required=True, help="an NPZ file or a directory of task predictors"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--quantiles", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    view = model.load_predictor_view(args.input)
    path = args.weights
    if path.is_dir():
        path /= "classification.npz" if view.classes else "regression.npz"
    output = model.load_tabicl(path)(view)
    result = dict(query_ids=output.query_ids)
    if output.classes:
        if args.quantiles:
            parser.error("quantiles require a regression table")
        result.update(
            classes=output.classes,
            probabilities=output.values.tolist(),
            predictions=[output.classes[i] for i in output.values.argmax(-1).tolist()],
        )
    else:
        result.update(predictions=output.values[:, 0].tolist())
        if args.quantiles:
            result.update(levels=output.levels, quantiles=output.quantiles.tolist())
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
