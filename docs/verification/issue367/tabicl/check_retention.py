"""Separate a hard vocabulary limit from the ability to learn a categorical lookup."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import torch
from context_study import read
from encoding_study import save
from lookup_controls import relevant_only
from mixture367 import tabicl_panel as panel
from mixture367 import tabicl_specialists, tabicl_transfer
from mixture367.mixture_validation import constant_error, metric
from official_reference import no_network
from panel_study import checked

from r0.modules import model
from r0.modules.model.lib.preprocessing import pack


@torch.inference_mode()
def predict(net, view, keep_all):
    """Change one input to the existing packer. Never update the saved configuration."""
    if (
        net.training
        or not net.config.v2_layout
        or net.support is not None
        or net.readout is not None
        or net.packing.category_capacity != 32
        or len(view.classes) > 10
    ):
        raise ValueError("use the frozen v2 rank path")
    data = pack(view, net.packing, torch.device("cpu"), all_categories=keep_all)
    layers = net.classification if view.classes else net.regression
    rows, _, _ = net._encode(data, layers)
    raw = layers.head(rows).float()
    if not torch.isfinite(raw).all():
        raise ValueError("invalid predictions")
    return net._decode(data, raw), data.category


def table_identity(view, targets):
    raw = json.dumps([asdict(view), targets], sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def measure(net, row, released):
    task, family, draw = (row[k] for k in ("task", "family", "draw"))
    view, truth = panel.example(task, family, draw)
    if table_identity(view, truth) != row["identity"]:
        raise ValueError("lookup changed")
    only = relevant_only(view)
    oracle = {x.values[0]: y for x, y in zip(only.context, only.context_targets, strict=True)}
    levels = int(family.split("-")[1])
    if len(oracle) != levels or tuple(oracle[x.values[0]] for x in only.queries) != truth:
        raise ValueError("not a fully observed lookup")
    count = Counter()
    result = {}
    for inputs, columns in ((view, "original"), (only, "relevant")):
        for keep in (False, True) if levels == 320 else (False,):
            prediction, codes = predict(net.select(inputs), inputs, keep)
            if prediction.query_ids != view.query_ids or prediction.classes != view.classes:
                raise ValueError("ordering changed")
            retained = len(codes[codes >= 3].unique())
            if retained != (levels if keep else min(32, levels)):
                raise ValueError("unexpected context vocabulary")
            query = codes[panel.CONTEXT :]
            if int((query >= 2).sum()) != panel.QUERIES:
                raise ValueError("missing or novel lookup value")
            if columns == "original" and not keep:
                count.update(queries=panel.QUERIES, pooled=int((query == 2).sum()))
            loss = metric(prediction, truth)
            base = constant_error(inputs, truth, prediction)
            if base != row["constant"]:
                raise ValueError("unmatched constant")
            if not released and columns == "original" and not keep and loss != row["loss"]:
                raise ValueError("the default packing did not reproduce the original prediction")
            result[columns + ("_all" if keep else "_32")] = panel.relative_skill(loss, base)
    return dict(identity=row["identity"], task=task, family=family, scores=result, **count)


def evaluate(net, data, released):
    rows = []
    before = model.weight_fingerprint(net)
    for row in checked(data, data["fingerprint"] if released else before):
        if row["family"] not in ("lookup-8", "lookup-320"):
            continue
        rows.append(measure(net, row, released))
        if len(rows) % panel.DRAWS == 0:
            print(f"lookups={len(rows)}/48 family={row['family']} task={row['task']}", flush=True)
    if len(rows) != 48 or before != model.weight_fingerprint(net):
        raise ValueError("missing examples or modified weights")
    summary = {}
    for family in ("lookup-8", "lookup-320"):
        group = [r for r in rows if r["family"] == family]
        summary[family] = dict(
            queries=sum(r["queries"] for r in group),
            pooled=sum(r["pooled"] for r in group),
            means={key: fmean(r["scores"][key] for r in group) for key in group[0]["scores"]},
        )
    return dict(
        diagnostic_only=True,
        released_through_r0=released,
        fingerprint=before,
        panel_sha256=data["panel_sha256"],
        summary=summary,
        rows=rows,
    )


def main(args):
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    if args.released:
        from check_released_path import load

        classification, _ = load(args.released, "classifier")
        regression, _ = load(args.released, "regressor")
        net = tabicl_specialists.Specialists(classification, regression).eval()
    else:
        net, _, _ = tabicl_transfer.load_run(args.run)
    data = read(args.panel)
    if data["panel_sha256"] != read(Path(__file__).with_name("balance.json"))["panel_sha256"]:
        raise ValueError("unrecognized synthetic panel")
    result = evaluate(net, data, bool(args.released))
    print(result["summary"], flush=True)
    save(args.out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--released", type=Path)
    source.add_argument("--run", type=Path)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
