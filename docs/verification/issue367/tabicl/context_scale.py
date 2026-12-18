"""Hold the learned length feature at the training length during one offline prediction."""

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from compare_reference import IDENTITY, digest, matched, official
from context_study import read
from encoding_study import bootstrap, save, skill
from mixture367 import mixture_validation as metrics
from mixture367 import tabicl_queries as queries
from mixture367 import tabicl_stress as stress
from mixture367.evaluate_arena import PANEL
from mixture367.tabicl_transfer import load_run
from noisy_study import verify
from official_reference import no_network
from panel_study import development
from paper_learning import SEEDS, name
from paper_panels import measure
from retention_transfer import inputs

from r0.modules import comparison, model
from r0.modules.model.lib.tabicl_attention import QueryScale

DOC = Path(__file__).parent
TRAINING_LENGTH = 768


@contextmanager
def fixed_scales(net, length):
    """Cover every induced column summary and ICL block, including CPU column chunks."""
    if net.training or not net.config.v2_layout or net.config.encoding != "rank":
        raise ValueError("use a v2 model in evaluation mode")
    columns = [layer.summarize.scale for layer in net.column]
    readout = [layer.scale for layer in net.icl]
    counts = dict.fromkeys(columns + readout, 0)
    if (
        len(counts) != len(columns) + len(readout)
        or set(counts) != {m for m in net.modules() if isinstance(m, QueryScale)}
        or not columns
        or not readout
    ):
        raise ValueError("unexpected attention modules")

    def change(module, args):
        q, observed = args
        if observed != length:
            raise ValueError("unexpected context length")
        counts[module] += 1
        return q, TRAINING_LENGTH

    hooks = []
    try:
        for module in counts:
            hooks.append(module.register_forward_pre_hook(change))
        yield
        chunks = {counts[m] for m in columns}
        if len(chunks) != 1 or 0 in chunks or any(counts[m] != 1 for m in readout):
            raise ValueError("expected one complete forward pass")
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def fixed_length(net, view):
    with fixed_scales(net, view.context_count):
        return net(view)


def source(root, letter, part):
    label = name(10000, letter)
    path = root / f"{label}-{part}.json"
    original = read(path)
    pins = read(DOC / "retention-study.json")["reports"][letter]
    pin = digest(path)
    if original["fingerprint"] != pins["fingerprint"]:
        raise ValueError("unrecognized trained model")
    if part == "stress":
        if pin != read(DOC / "control-stress.json")["reports"][letter]:
            raise ValueError("different stress control")
        verify(original, read(root / "tree-stress.json"), pins["fingerprint"])
    else:
        spec = original["spec"]
        if (
            original["split"] != "development"
            or spec["seed"] != SEEDS[letter]
            or spec["context"] != TRAINING_LENGTH
            or spec["steps"] != 10000
            or spec["profile"] != "paper"
        ):
            raise ValueError("different training settings")
    marker = dict(
        diagnostic_only=True, length=TRAINING_LENGTH, control=pin, weights=pins["fingerprint"]
    )
    return original, marker, root / f"{label}-fixed-{part}.json"


def score(net, view, truth, scale):
    pred = fixed_length(net.select(view), view)
    if pred.query_ids != view.query_ids or pred.classes != view.classes:
        raise ValueError("different questions or classes")
    factor = 1.0 if view.classes else pred.target_scale / scale
    return metrics.metric(pred, truth) * factor


def noisy(net, original):
    rows = []
    for key, row in zip(stress.schedule(), original["rows"], strict=True):
        short, long, truth = stress.example(*key)
        identity = hashlib.sha256(
            json.dumps([asdict(long), truth], sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        scale = 1.0 if long.classes else float(np.std(np.asarray(long.context_targets)))
        if (
            identity != row["identity"]
            or short.context_count != 192
            or long.context_count != TRAINING_LENGTH
            or stress.constant(short, truth, scale) != row["short_constant"]
        ):
            raise ValueError("different paired tasks")
        # Repeat ordinary predictions at each length on one dense table per task.
        if key[1:] == ("dense", 0) and (
            stress.measure(net, key) != row or score(net, long, truth, scale) != row["long"]
        ):
            raise ValueError("control does not reproduce")
        rows.append(dict(row, short=score(net, short, truth, scale)))
        if len(rows) % 8 == 0:
            print(f"stress={len(rows)}/168 task={key[0]} family={key[1]}", flush=True)
    data = dict(original, rows=rows, scores=stress.summarize(rows))
    verify(data, original, original["fingerprint"])
    return data


def real(net, tables, original, private):
    rows, records = [], []
    for i, (spec, before, previous) in enumerate(
        zip(comparison.arena_panel(PANEL), original["rows"], private, strict=True)
    ):
        table = comparison.arena_table(tables, spec)
        if queries.dataset(table, None, saved=previous)[0] != before:
            raise ValueError("control does not replay")
        row, record = queries.dataset(table, lambda v: fixed_length(net.select(v), v))
        if queries.dataset(table, None, saved=record)[0] != row or any(
            previous[k] != record[k] for k in IDENTITY
        ):
            raise ValueError("different questions or predictions")
        rows.append(row)
        records.append(record)
        print(f"development={i + 1}/48 support={row['context']}", flush=True)
    return rows, records


@torch.inference_mode()
def evaluate(root, run, tables, letter, part):
    control, marker, path = source(root, letter, part)
    _, dev, meta, private, _ = inputs(root, letter)
    net, _, saved = load_run(run)
    net.eval()
    if saved != meta or marker["weights"] != model.weight_fingerprint(net):
        raise ValueError("weights changed")
    if part == "stress":
        data = noisy(net, control)
    else:
        rows, records = real(net, tables, dev, private)
        key = queries.write(path.with_suffix(".private.json"), marker, records)
        data = dict(rows=rows, private=key)
    if marker["weights"] != model.weight_fingerprint(net):
        raise ValueError("weights changed during evaluation")
    with path.open("x") as stream:
        json.dump(dict(marker=marker, data=data), stream, allow_nan=False)


def summarize(root, reference, part):
    scores, hashes, deltas = {}, {}, []
    if part == "dev":
        reference = read(reference)
        if reference["frozen_primary"] is not None:
            raise ValueError("development diagnostics only")
        _, raw, _ = official(root / "official/single", reference)
        baseline = reference["rows"]
    for letter in SEEDS:
        original, marker, path = source(root, letter, part)
        result = read(path)
        if result["marker"] != marker:
            raise ValueError("report did not use this control")
        data = result["data"]
        hashes[letter] = dict(**marker, modified=digest(path))
        if part == "stress":
            before = verify(original, original, marker["weights"])
            rows = verify(data, original, marker["weights"])
            if any(
                a["long"] != b["long"] for a, b in zip(original["rows"], data["rows"], strict=True)
            ):
                raise ValueError("long-context control changed")
            delta = measure(rows, "short", "short_constant") - measure(
                before, "short", "short_constant"
            )
            scores[letter] = dict(
                original=original["scores"]["short"], fixed=data["scores"]["short"]
            )
        else:
            before, _ = matched(root, name(10000, letter), reference, raw)
            rows = data["rows"]
            records = queries.read(path.with_suffix(".private.json"), marker, data["private"])
            for record, anchor, row, control in zip(records, raw, rows, before, strict=True):
                if any(record[k] != anchor[k] for k in IDENTITY) or any(
                    row[k] != control[k] for k in (*IDENTITY[:4], "context", "queries")
                ):
                    raise ValueError("different development questions")
            delta = skill(rows, "dev", baseline) - skill(before, "dev", baseline)
            scores[letter] = dict(
                original=development(before, baseline), fixed=development(rows, baseline)
            )
        deltas.append(delta)
    return dict(
        diagnostic_only=True,
        part=part,
        reports=hashes,
        scores=scores,
        difference=bootstrap(rows, np.stack(deltas), part),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--part", choices=["stress", "dev"], required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--letter", choices=SEEDS)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sys.addaudithook(no_network)
    if args.run and args.letter and not args.out and (args.tables or args.part == "stress"):
        evaluate(args.root, args.run, args.tables, args.letter, args.part)
    elif not args.run and args.out and (args.reference or args.part == "stress"):
        save(args.out, summarize(args.root, args.reference, args.part))
    else:
        parser.error("specify one evaluation run and seed or an aggregate output")
