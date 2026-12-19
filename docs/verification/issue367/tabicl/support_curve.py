"""Evaluate a single frozen predictor at four nested synthetic context lengths, offline."""

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from mixture367 import context_training, modal_reference, tabicl_transfer
from mixture367 import tabicl_stress as stress
from mixture367.mixture_schedule import digest
from official_reference import no_network

from r0.modules import model

EARLIER = "96d0054d156141b822f9144c4d093cd5aa4f190dfff9910f0a0790c3e3b425ce"
EXTENDED = "81dd2d6f6bc4a2cdacb98e778665212ea0d0a67bb2bfb69e18a3ff5f113b4fa4"
ANCHOR = "8b4860dfe7f10faf4b62883962c69e5263f51889fd8168d670472b9495badfa6"
LENGTHS = (192, 768, 1536, 3072)
WEIGHTS = {
    "v2-search-repeat-a": context_training.PINS[36701]["weights"],
    "v2-search-repeat-b": context_training.PINS[36702]["weights"],
    "v2-context-fixed-a": "4f3cab13d3ed76d8fd8c34b92e0f51ad103f662643a7793db03f9811eb5071f8",
    "v2-context-fixed-b": "3db223715f0fabb64245a7b1ad3508d4d49512fb2858303aa77c9862089f592c",
    "v2-context-varied-a": "b2c2217544ea51c273f595237e3f1a5df53d7b1f6efcc1203f430f29fe4ebea0",
    "v2-context-varied-b": "128922ce194551e123eb9e54f608d64dd8620b5539687dd039d43f17f583eb60",
    "released": "55368be7e758c88c375019e57509c4babdd7539a7f356d627e8dccbb131df1f3",
}


def reference(root):
    raw = (root / "released-stress.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ANCHOR:
        raise ValueError("unverified earlier synthetic panel")
    previous = json.loads(raw)
    if (
        previous["fingerprint"] != WEIGHTS["released"]
        or previous["released_through_r0"] is not True
        or previous["panel_sha256"] != EARLIER
        or digest([r["identity"] for r in previous["rows"]]) != EARLIER
    ):
        raise ValueError("different earlier questions or weights")
    return previous["rows"]


def load(root, label):
    if label == "released":
        from check_released_panels import frozen

        net, fingerprint = frozen(root)
    else:
        folder = root.parent / ("paper-" + label)
        while (folder / "continuation").is_dir():
            folder = folder / "continuation"
        net, _, meta = tabicl_transfer.load_run(folder)
        if meta["spec"] != modal_reference.spec(label):
            raise ValueError("different model configuration")
        fingerprint = meta["fingerprint"]
    if fingerprint != WEIGHTS[label] or model.weight_fingerprint(net) != fingerprint:
        raise ValueError("different model weights")
    for key in ("classification", "regression"):
        predictor = getattr(net, key)
        if predictor.packing.category_capacity != 32 or predictor.support is not None:
            raise ValueError("different categorical preprocessing")
    return net.requires_grad_(False).eval()


def identity(view, truth):
    data = json.dumps([asdict(view), truth], sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def inputs(key, earlier):
    short, largest, y = stress.example(*key, blocks=4)
    if (
        largest.context_count != 3072
        or len(y) != 128
        or len(largest.queries) != 128
        or len({r.id for r in largest.context + largest.queries}) != 3200
    ):
        raise ValueError("different support or question size")
    views = [
        replace(largest, context=largest.context[:n], context_targets=largest.context_targets[:n])
        for n in LENGTHS
    ]
    original = views[1]
    unit = 1.0 if original.classes else float(np.std(original.context_targets))
    if (
        views[0] != short
        or unit <= 0
        or not math.isfinite(unit)
        or tuple(earlier[k] for k in ("task", "family", "draw")) != key
        or identity(original, y) != earlier["identity"]
        or stress.constant(short, y, unit) != earlier["short_constant"]
        or stress.constant(original, y, unit) != earlier["long_constant"]
    ):
        raise ValueError("changed earlier labels or questions")
    return views, y, unit, identity(largest, y)


def checked_loss(view, y, pred, unit):
    if pred.query_ids != view.query_ids or pred.classes != view.classes:
        raise ValueError("changed query order or classes")
    values = pred.values.double().cpu().numpy()
    if not np.isfinite(values).all() or values.shape != (len(y), len(view.classes) or 1):
        raise ValueError("invalid predictions")
    if pred.classes:
        if np.any(values < 0) or not np.allclose(values.sum(1), 1, rtol=0, atol=1e-5):
            raise ValueError("invalid predicted probabilities")
        labels = np.eye(len(view.classes))[[view.classes.index(v) for v in y]]
        expected = float(np.mean(np.sum((labels - values) ** 2, axis=1)))
        factor = 1.0
    else:
        expected = float(np.sqrt(np.mean(((values[:, 0] - np.asarray(y)) / unit) ** 2)))
        factor = pred.target_scale / unit
    loss = stress.metrics.metric(pred, y) * factor
    if not math.isclose(loss, expected, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError("different error scales")
    return loss


@torch.inference_mode()
def measure(net, key, anchor, check_released):
    views, y, unit, stamp = inputs(key, anchor)
    loss = []
    constant = []
    for view in views:
        pred = net(view)
        loss.append(checked_loss(view, y, pred, unit))
        constant.append(stress.constant(view, y, unit))
    if check_released and any(
        not math.isclose(loss[i], anchor[k], rel_tol=1e-6, abs_tol=1e-8)
        for i, k in enumerate(("short", "long"))
    ):
        raise ValueError("released weights did not reproduce the original scores")
    return dict(
        task=key[0], family=key[1], draw=key[2], identity=stamp, constant=constant, loss=loss
    )


def run(root, label, out):
    if out.exists() or out.is_symlink():
        raise ValueError("fresh output required")
    torch.set_num_threads(1)
    previous = reference(root)
    net = load(root, label)
    start = time.monotonic()
    rows = []
    for key, anchor in zip(stress.schedule(), previous, strict=True):
        rows.append(measure(net, key, anchor, label == "released"))
        n = len(rows)
        if n == 1 or n % 8 == 0:
            print(
                f"model={label} tables={n}/168 seconds={time.monotonic() - start:.1f}", flush=True
            )
    if (
        digest([r["identity"] for r in rows]) != EXTENDED
        or model.weight_fingerprint(net) != WEIGHTS[label]
    ):
        raise ValueError("different final panel or weights")
    report = dict(
        label=label,
        diagnostic_only=True,
        split="synthetic",
        original=EARLIER,
        panel=EXTENDED,
        lengths=LENGTHS,
        weights=WEIGHTS[label],
        rows=rows,
    )
    with out.open("x") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
    print("verified", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label", choices=WEIGHTS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
