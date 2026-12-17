"""One offline inference diagnostic with released parameters in r0. Never export the weights."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from check_backbone import example, translation, upstream
from compare_reference import IDENTITY, estimate, official
from context_study import read
from encoding_study import save, skill
from mixture367 import tabicl_queries as queries
from mixture367.evaluate_arena import PANEL
from official_reference import CLASS_OPTIONS, metadata, no_network, weights
from panel_study import development

from r0.modules import comparison, model
from r0.modules.model.lib.preprocessing import pack


@torch.inference_mode()
def load(root, role):
    task = "classification" if role == "classifier" else "regression"
    source = torch.load(weights(root, role), map_location="cpu", weights_only=True)["state_dict"]
    config = model.TabICLv2Config(v2_layout=True, task=task, profile="paper")
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(36728)).eval()
    local = dict(net.named_parameters())
    mapping = translation(net)
    rope = "row_interactor.tf_row.rope.freqs"
    if set(source) != set(mapping) | {rope}:
        raise ValueError("unexpected upstream parameter set")
    dim = config.dimensions[0] // config.dimensions[1]
    expected = 100000.0 ** (-torch.arange(0, dim, 2).float() / dim)
    torch.testing.assert_close(source[rope], expected)
    for name, targets in mapping.items():
        parts = torch.split(source[name], [len(local[k]) for k in targets])
        for key, part in zip(targets, parts, strict=True):
            if local[key].shape != part.shape:
                raise ValueError(f"mismatched parameter {key}")
            local[key].copy_(part)
    net.requires_grad_(False)
    oracle = upstream(config)
    oracle.load_state_dict(source, strict=True)
    oracle.requires_grad_(False)
    differences = []
    # The upstream raw-tensor path bypasses sklearn preprocessing and decoding.
    # This is a fixed fixture with gradients disabled and no optimizer.
    for width in (7, 37):
        view = example(task == "regression", width, 36728 + width)
        data = pack(view, net.packing, torch.device("cpu"))
        x = net._values(data).unsqueeze(0)
        y = data.targets.reshape(1, -1)
        reference = oracle(x, y, return_logits=True).squeeze(0)
        actual = net(view).raw
        err = (reference - actual).abs().max().item()
        print(f"task={task} width={width} max_difference={err:.8g}", flush=True)
        torch.testing.assert_close(reference, actual, rtol=1e-4, atol=1e-4)
        differences.append(err)
    info = dict(
        fingerprint=model.weight_fingerprint(net),
        parameters=sum(v.numel() for v in local.values()),
        max_abs_raw_difference=max(differences),
    )
    return net, info


def report(args, meta, records, base):
    official_rows, truth, identity = official(args.checkpoints / "single", base)
    local = queries.read(args.out / "private.json", meta, records["private_sha256"])
    paired = []
    for spec, row, detail, reference in zip(
        comparison.arena_panel(PANEL), records["rows"], local, truth, strict=True
    ):
        if any(detail[key] != reference[key] for key in IDENTITY):
            raise ValueError("different official queries or class order")
        table = comparison.arena_table(args.tables, spec)
        if queries.dataset(table, None, saved=detail)[0] != row:
            raise ValueError("the saved scores differ from the prediction replay")
        if detail["classes"]:
            scores = torch.tensor(detail["logits"]) / CLASS_OPTIONS["softmax_temperature"]
            detail = dict(detail, logits=scores.tolist(), values=scores.softmax(-1).tolist())
        paired.append(queries.dataset(table, None, saved=detail)[0])
    cases = dict(official=official_rows, native=records["rows"], native_at_09=paired)
    controls = base["rows"]
    values = {k: skill(rows, "dev", controls) for k, rows in cases.items()}
    for value in values.values():
        if not np.isfinite(value).all():
            raise ValueError("unscorable development prediction")
    return dict(
        diagnostic_only=True,
        split="development",
        model=meta,
        official_sha256=identity["sha256"],
        private_sha256=records["private_sha256"],
        queries=sum(row["queries"] for row in paired),
        scores={k: development(rows, controls) for k, rows in cases.items()},
        comparisons={
            key: estimate(official_rows, (values[key] - values["official"])[None])
            for key in ("native", "native_at_09")
        },
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sys.addaudithook(no_network)
    env = metadata()
    base = read(args.reference)
    if (
        env["versions"]["tabicl"] != "2.2.1"
        or base["panel_sha256"] != env["panel_sha256"]
        or base["frozen_primary"] is not None
    ):
        raise ValueError("wrong release or development panel")
    meta = {k: env[k] for k in ("release", "checkpoints", "panel_sha256", "versions")}
    nets = {}
    for key in ("classifier", "regressor"):
        nets[key], meta[key] = load(args.checkpoints, key)
    if args.check_only:
        return

    def predict(view):
        return nets["classifier" if view.classes else "regressor"](view)

    meta.update(pipeline="r0-v2-rank", temperature=1.0, comparison_temperature=0.9)
    path = args.out / "report.json"
    if args.verify:
        records = read(path)
    else:
        args.out.mkdir(mode=0o700, exist_ok=False)
        records = queries.measure_panel(
            comparison.arena_panel(PANEL), args.tables, predict, meta, args.out / "private.json"
        )
        with path.open("x") as stream:
            json.dump(records, stream, allow_nan=False)
    summary = report(args, meta, records, base)
    destination = args.out / "comparison.json"
    if args.verify:
        if summary != read(destination):
            raise ValueError("different released-weight comparison")
        print("verified all saved scores")
    else:
        with destination.open("x") as stream:
            json.dump(summary, stream, allow_nan=False)
        save(args.out / "compact.json", summary)
    for key, scores in summary["scores"].items():
        print(key, scores["macro"])


if __name__ == "__main__":
    main()
