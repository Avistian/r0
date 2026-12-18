"""Portable inference with frozen contextual weights and labeled rows from a new table."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row

from .contextual import ContextualLearner


def export(net, path):
    config = dict(
        format="context-1",
        variant=net.variant,
        width=net.width,
        fingerprint=model.weight_fingerprint(net),
    )
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        with stage.open("xb") as stream:
            np.savez(
                stream,
                config=json.dumps(config),
                **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
            )
        restore(stage)
        path.hardlink_to(stage)


def restore(path, device="cpu"):
    with np.load(path, allow_pickle=False) as archive:
        config = json.loads(archive["config"].item())
        if config["format"] != "context-1" or not 4 <= config["width"] <= 1024:
            raise ValueError("unsupported model format")
        net = ContextualLearner(config["variant"], width=config["width"])
        net.load_state_dict(
            {k: torch.from_numpy(archive[k]) for k in archive.files if k != "config"}, strict=True
        )
        if model.weight_fingerprint(net) != config["fingerprint"] or any(
            not p.isfinite().all() for p in net.parameters()
        ):
            raise ValueError("invalid inference weights")
    return net.to(device).eval()


class Average(torch.nn.Module):
    """Equal-weight mean in prediction space, with no table-specific fitting."""

    def __init__(self, models):
        super().__init__()
        self.members = torch.nn.ModuleList(models)
        if not self.members:
            raise ValueError("missing ensemble members")

    @torch.inference_mode()
    def forward(self, view):
        predictions = [net(view) for net in self.members]
        first = predictions[0]
        values = torch.stack([p.values for p in predictions]).mean(0)
        if first.classes:
            return model.Prediction(first.query_ids, first.classes, values, values.log())
        raw = torch.stack([p.raw for p in predictions]).mean(0)
        return model.Prediction(
            first.query_ids,
            (),
            values,
            raw,
            target_location=first.target_location,
            target_scale=first.target_scale,
        )


def rows(values, prefix):
    return tuple(Row(f"{prefix}{i}", tuple(v)) for i, v in enumerate(values))


@torch.inference_mode()
def predict(net, *, kinds, context, targets, queries, classes=()):
    """JSON-compatible inputs. Class order is explicit and determines probability columns."""
    vocabulary = tuple(classes)
    task = "regression" if not vocabulary else "binary" if len(vocabulary) == 2 else "multiclass"
    if any(kind not in ("continuous", "binary", "categorical", "count") for kind in kinds):
        raise ValueError("pass a PredictorView directly for ordinal and timestamp columns")
    view = PredictorView(
        task,
        tuple(Feature(str(i), k) for i, k in enumerate(kinds)),
        rows(context, "c"),
        tuple(targets),
        rows(queries, "q"),
        vocabulary,
        "declared" if vocabulary else None,
    )
    output = net(view).values.cpu()
    if not output.isfinite().all():
        raise ValueError("nonfinite predictions")
    if not vocabulary:
        return dict(predictions=output[:, 0].tolist())
    return dict(
        classes=list(vocabulary),
        probabilities=output.tolist(),
        predictions=[vocabulary[i] for i in output.argmax(-1).tolist()],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    models = Average(restore(path) for path in args.weights)
    result = predict(models, **json.loads(args.input.read_bytes()))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
