"""Evaluate the effect of retaining every observed category with the same development weights."""

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from check_retention import predict
from compare_reference import IDENTITY, digest, estimate, matched, official
from context_study import read
from encoding_study import save, skill
from mixture367 import tabicl_queries as queries
from mixture367 import tabicl_specialists, tabicl_transfer
from mixture367.evaluate_arena import PANEL
from official_reference import no_network
from panel_study import development
from paper_learning import SEEDS, name

from r0.modules import comparison, model
from r0.modules.model.lib.preprocessing import pack

DOC = Path(__file__).parent


def audit_codes(view, config):
    if config.category_capacity != 32:
        raise ValueError("unexpected category capacity")
    columns = [i for i, f in enumerate(view.features) if f.kind == "categorical"]
    if not columns:
        return 0, 0
    device = torch.device("cpu")
    baseline = pack(view, config, device)
    complete = pack(view, config, device, all_categories=True)
    mask = baseline.category == 2
    if (
        not torch.equal(mask, baseline.category != complete.category)
        or (complete.category[mask] < 3).any()
        or not torch.equal(baseline.numeric, complete.numeric)
        or not torch.equal(baseline.targets, complete.targets)
    ):
        raise ValueError("changed more than pooled levels")
    size = view.context_count
    for j in columns:
        context = {r.values[j] for r in view.context} - {None}
        if int(complete.category[:size, j].clamp_min(2).max()) != len(context) + 2:
            raise ValueError("incomplete category vocabulary")
    return int(mask[:size].any(0).sum()), int(mask[size:].sum())


def inputs(root, letter):
    if letter == "released":
        local = root / "official" / "through-r0"
        source = local / "report.json"
        data = read(source)
        comparison = read(local / "comparison.json")
        pin = read(DOC / "released-path.json")
        meta = comparison["model"]
        if (
            data["private_sha256"] != pin["private_sha256"]
            or comparison["private_sha256"] != pin["private_sha256"]
            or comparison["official_sha256"] != pin["official_sha256"]
            or comparison["split"] != "development"
            or meta["pipeline"] != "r0-v2-rank"
            or meta["temperature"] != 1
        ):
            raise ValueError("unexpected released control")
        private = queries.read(local / "private.json", meta, pin["private_sha256"])
        weights = {k: meta[k]["fingerprint"] for k in ("classifier", "regressor")}
        marker = dict(policy="all-context-levels", control=digest(source), weights=weights)
        return "released-through-r0", data, meta, private, marker
    label = name(10000, letter)
    source = root / f"{label}-dev.json"
    data = read(source)
    if data["split"] != "development" or data["spec"]["seed"] != SEEDS[letter]:
        raise ValueError("unexpected development run")
    meta = {key: data[key] for key in ("spec", "fingerprint", "schedule_sha256", "extensions")}
    private = queries.read(root / f"{label}-private.json", meta, data["private_sha256"])
    return (
        label,
        data,
        meta,
        private,
        dict(policy="all-context-levels", control=digest(source), weights=data["fingerprint"]),
    )


@torch.inference_mode()
def measure(root, tables, run, letter):
    label, data, meta, private, marker = inputs(root, letter)
    if letter == "released":
        from check_released_path import load

        classification, _ = load(root / "official", "classifier")
        regression, _ = load(root / "official", "regressor")
        net = tabicl_specialists.Specialists(classification, regression).eval()
        if marker["weights"] != dict(
            classifier=model.weight_fingerprint(classification),
            regressor=model.weight_fingerprint(regression),
        ):
            raise ValueError("different released parameters")
    else:
        net, _, saved = tabicl_transfer.load_run(run)
        if saved != meta or model.weight_fingerprint(net) != marker["weights"]:
            raise ValueError("checkpoint differs from control")
    fingerprint = model.weight_fingerprint(net)
    predictions = []
    changes = []
    results = []
    for i, (spec, before, previous) in enumerate(
        zip(comparison.arena_panel(PANEL), data["rows"], private, strict=True)
    ):
        table = comparison.arena_table(tables, spec)
        if queries.dataset(table, None, saved=previous)[0] != before:
            raise ValueError("control does not replay")
        view = table.episode.predictor_view()
        n, cells = audit_codes(view, net.select(view).packing)
        if n:

            def complete(x):
                return predict(net.select(x), x, True)[0]

            row, record = queries.dataset(table, complete)
            changes.append(dict(index=i, columns=n, affected_query_cells=cells))
            print(f"seed={letter} development={i + 1}/48 affected={len(changes)}", flush=True)
        else:
            row, record = before, previous
        results.append(row)
        predictions.append(record)
    inventory = read(DOC / "evaluation-categories.json")["development"]
    if (
        len(results) != 48
        or len(changes) != inventory["tables_over_capacity"]
        or sum(r["columns"] for r in changes) != inventory["columns_over_capacity"]
        or sum(r["affected_query_cells"] for r in changes) != inventory["pooled"]
        or model.weight_fingerprint(net) != fingerprint
    ):
        raise ValueError("unexpected affected examples or weights")
    key = queries.write(root / f"{label}-all-private.json", marker, predictions)
    with (root / f"{label}-all.json").open("x") as stream:
        print(
            json.dumps(dict(**marker, changes=changes, private=key, rows=results), allow_nan=False),
            file=stream,
        )


def summarize(root, tables, reference):
    if reference["frozen_primary"] is not None:
        raise ValueError("development diagnostics only")
    ref, raw, _ = official(root / "official/single", reference)
    baseline = reference["rows"]
    comparisons = []
    summary = {}
    anchor = None
    for letter in (*SEEDS, "released"):
        label, data, _, original, marker = inputs(root, letter)
        if letter == "released":
            rows = data["rows"]
        else:
            rows, _ = matched(root, label, reference, raw)
        path = root / f"{label}-all.json"
        result = read(path)
        private = queries.read(root / f"{label}-all-private.json", marker, result["private"])
        if any(result[key] != value for key, value in marker.items()):
            raise ValueError("unmatched modified report")
        if anchor is None:
            anchor = result["changes"]
        affected = {r["index"] for r in anchor}
        if result["changes"] != anchor or len(affected) != 10:
            raise ValueError("different affected datasets")
        for i, (spec, first, second, check, before, truth) in enumerate(
            zip(
                comparison.arena_panel(PANEL),
                original,
                private,
                result["rows"],
                rows,
                raw,
                strict=True,
            )
        ):
            table = comparison.arena_table(tables, spec)
            if (
                any(first[k] != truth[k] or second[k] != truth[k] for k in IDENTITY)
                or (i not in affected and first != second)
                or queries.dataset(table, None, saved=first)[0] != before
                or queries.dataset(table, None, saved=second)[0] != check
            ):
                raise ValueError("changed unaffected prediction or result")
        delta = skill(result["rows"], "dev", baseline) - skill(rows, "dev", baseline)
        comparisons.append(delta)
        summary[label] = dict(
            control=development(rows, baseline),
            full=development(result["rows"], baseline),
            affected_mean_gain=fmean(delta[i] for i in sorted(affected)),
            affected_wins=sum(int(delta[i] > 0) for i in affected),
            report=digest(path),
            provenance=marker,
        )
    return dict(
        diagnostic_only=True,
        split="development",
        frozen_primary=None,
        panel_sha256=reference["panel_sha256"],
        runs=summary,
        effect=estimate(ref, np.stack(comparisons[:-1]), by_task=True),
        released_effect=estimate(ref, comparisons[-1][None], by_task=True),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--letter", choices=(*SEEDS, "released"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (
        args.letter
        and bool(args.run) == (args.letter in SEEDS)
        and not (args.out or args.reference)
    ):
        measure(args.root, args.tables, args.run, args.letter)
    elif args.reference and args.out and not (args.run or args.letter):
        save(args.out, summarize(args.root, args.tables, read(args.reference)))
    else:
        parser.error("use --letter and --run or --out and --reference")
