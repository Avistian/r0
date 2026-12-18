"""Recheck every query against local truth, then rank two-seed mixtures on development."""

import argparse
import math
import sys
from pathlib import Path

import check_reference
import course_errors
import matched_freeze as freeze
import matched_metrics
import matched_rank
import novel_queries
import numpy as np
import official_reference
from check_imbalance import fraction
from compare_reference import digest, estimate, matched, official
from context_study import read
from encoding_study import skill
from mixture367 import tabicl_queries as queries
from mixture367.evaluate_arena import PANEL
from official_reference import no_network
from panel_study import development
from paper_learning import SEEDS
from screen_readiness import paired_checks
from source_effect import STEPS, paper, record

from r0.modules import comparison

WINDOWS = dict(
    tables=40000,
    queries=10240000,
    context_rows=30720000,
    binary=13336,
    multiclass=13332,
    regression=13332,
)


def check_windows(plan, baseline, seed, index, proof):
    if (
        plan["seed"] != seed
        or plan["physical"] != 10000
        or plan["diagnostic_only"] is not True
        or plan["index_sha256"] != index
        or plan["publication_sha256"] != proof
        or plan["training_counts"] != baseline["training_counts"]
        or plan["steps_with_task"] != baseline["steps_with_task"]
        or any(plan["coverage"].get(k) != v for k, v in WINDOWS.items())
    ):
        raise ValueError("different schedule exposure, index or publication")


def training(root, seal, key, mix, letter, *, repeat=None):
    if mix == matched_rank.CONTROL:
        return record(root, "paper", mix, letter)
    source = root
    if mix.endswith("-repeat"):
        from context_population import certificate
        from matched_exposure import check_repeat

        if repeat is None:
            raise ValueError("the repeat requires its own publication")
        source, digest_key = repeat
        seal = certificate(source, seal, key, mix.removesuffix("-repeat"), digest_key)
        check_repeat(source, seal, mix.removesuffix("-repeat"), digest_key)
        key = digest_key
    label = f"paper-v2-{mix}-{letter}"
    plan = read(source / f"{label}-windows.json")
    witness = read(root / f"paper-v2-typed-{letter}-windows.json")
    if mix == "typed":
        index = seal["original_index"]
        receipt = root / "typed-10000/receipt.json"
    else:
        index = seal["populations"][mix]["index_sha256"]
        receipt = source / "selected" / mix / "receipt.json"
        if read(receipt)["seal"] != key:
            raise ValueError("different synthetic study")
    check_windows(plan, witness, SEEDS[letter], index, digest(receipt))
    path = root / f"{label}-learning-10000.json"
    run = paper(read(path), mix, letter, plan["schedule_sha256"])
    if run["spec"]["graph_index"] != index:
        raise ValueError("different source in the training report")
    return label, dict(run, report=digest(path))


def linked(meta, saved, replayed, run, step):
    if (
        saved != replayed
        or meta["spec"] != run["spec"]
        or meta["schedule_sha256"] != run["schedule"]
        or meta["fingerprint"] != run["exports"][step]
        or meta.get("step", 10000) != step
    ):
        raise ValueError("private query replay does not match the saved run")


def reference_data(root, reference):
    if reference["frozen_primary"] is not None or digest(PANEL) != reference["panel_sha256"]:
        raise ValueError("use only the development panel")
    return official(root / "official" / "single", reference)


def evidence(root, reference, seal, key, names, *, repeat=None):
    ref, raw, meta = reference_data(root, reference)
    initial = {}
    files = {"released": meta["sha256"]}
    facts = {}
    blocks = {}
    for mix in names:
        cases = {}
        for letter in SEEDS:
            label, run = training(root, seal, key, mix, letter, repeat=repeat)
            if initial.setdefault(letter, run["initial"]) != run["initial"]:
                raise ValueError("changed initialization")
            cases[label] = (run["exports"][10000], run["schedule"])
            files[label] = dict(training=run["report"])
            for step in STEPS:
                name = label if step == 10000 else f"{label}-step-{step}"
                rows, source = matched(root, name, reference, raw)
                data = read(root / f"{name}-dev.json")
                fields = ["spec", "fingerprint", "schedule_sha256", "extensions"]
                if "step" in data:
                    fields.append("step")
                descriptor = {k: data[k] for k in fields}
                private = queries.read(
                    root / f"{name}-private.json", descriptor, data["private_sha256"]
                )
                if len(private) != 48:
                    raise ValueError("incomplete private results")
                files[label][str(step)] = source["report_sha256"]
                blocks[mix, letter, step] = (data, rows, private, run)
        screen = paired_checks(root, reference, 10000, cases)
        for label in cases:
            if screen["reports"][label]["development"] != files[label]["10000"]:
                raise ValueError("development report changed")
            files[label]["panel"] = screen["reports"][label]["panel"]
        facts[mix] = dict(
            ready=screen["ready_for_pilot_screen"],
            checks=screen["positive"],
            mechanisms=screen["contrasts"]["permuted_labels"],
            panel=screen["mechanisms_sha256"],
        )
    if len(set(initial.values())) != 2 or len({v["panel"] for v in facts.values()}) != 1:
        raise ValueError("expected two initializations and a shared synthetic check")
    return ref, raw, blocks, files, facts


def check_constant(view, truth, saved):
    """Rebuild the denominator from labeled context and score it against local truth."""
    prediction = novel_queries.constant(view.context_targets, view.classes, len(truth))
    actual, _ = novel_queries.errors(
        truth, view.classes, prediction, np.ones(len(truth), dtype=bool)
    )
    if not math.isclose(actual, saved, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("constant error differs from local replay")


def replay(tables, reference, ref, raw, blocks, *, metrics=None):
    if reference.get("protocol") != "diagnostic-tree-tail-254-v1":
        raise ValueError("unexpected control protocol")
    rows = []
    actual = {k: [] for k in blocks}
    panel = comparison.arena_panel(PANEL)
    for i, (spec, saved, released, control) in enumerate(
        zip(panel, raw, ref, reference["rows"], strict=True)
    ):
        table = comparison.arena_table(tables, spec)
        view = table.episode.predictor_view()
        check_constant(view, table.episode.query_targets, control["simple"])
        if control != check_reference.controls(table):
            raise ValueError("development control or slice membership changed")
        row, _ = official_reference.dataset(table, None, saved)
        if row != released:
            raise ValueError("released prediction changed")
        if metrics is not None:
            metrics.setdefault("released", []).append(
                matched_metrics.describe(
                    table.episode.query_targets, view.context_targets, saved, row
                )
            )
        rows.append(dict(control, imbalanced=view.task_type == "binary" and fraction(view) < 0.2))
        for k, (_, _, private, _) in blocks.items():
            dataset, _ = queries.dataset(table, None, saved=private[i])
            actual[k].append(dataset)
            if metrics is not None and k[2] == 10000:
                metrics.setdefault(k[:2], []).append(
                    matched_metrics.describe(
                        table.episode.query_targets, view.context_targets, private[i], dataset
                    )
                )
        if (i + 1) % 8 == 0:
            print(f"verified {i + 1}/48 across {len(blocks)} scratch checkpoints", flush=True)
    development(ref, rows)
    for k, (meta, saved, _, run) in blocks.items():
        linked(meta, saved, actual[k], run, k[2])
        development(saved, rows)
    return rows, actual


def study(root, tables, reference, key, names, *, errors=None):
    seal = freeze.read_seal(root / "frozen", key)
    if (
        len(names) != len(set(names))
        or set(names).difference(matched_rank.NAMES)
        or matched_rank.CONTROL not in names
    ):
        raise ValueError("unknown or repeated condition, or missing control")
    ref, raw, blocks, files, facts = evidence(root, reference, seal, key, names)
    metrics = {}
    rows, actual = replay(tables, reference, ref, raw, blocks, metrics=metrics)
    values = {}
    reports = {}
    for step in STEPS:
        values[step] = {}
        for mix in names:
            scores = [skill(actual[mix, letter, step], "dev", rows) for letter in SEEDS]
            values[step][mix] = np.stack(scores)
    final = values[10000]
    decision = matched_rank.rank(rows, final)
    references = {
        "released": skill(ref, "dev", rows),
        "tree": skill([dict(error=r["boosted_tree"]) for r in rows], "dev", rows),
    }
    for mix in names:
        reports[mix] = dict(
            halfway=estimate(rows, values[5000][mix], by_task=True),
            second_half=estimate(rows, final[mix] - values[5000][mix], by_task=True),
            versus={k: estimate(rows, final[mix] - v, by_task=True) for k, v in references.items()},
        )
    result = dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        seal=key,
        panel_sha256=reference["panel_sha256"],
        seeds=list(SEEDS.values()),
        reports=files,
        checks=facts,
        references={k: estimate(rows, v[None, :], by_task=True) for k, v in references.items()},
        learning=reports,
        diagnostics=matched_metrics.summarize(rows, metrics, names, SEEDS),
        metric_differences=matched_metrics.differences(rows, metrics, names, SEEDS),
        decision=decision,
    )
    if errors is not None:
        result["errors_sha256"] = course_errors.publish(rows, ref, actual, names, result, errors)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--seal", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--errors", type=Path, help="write dataset-level losses without identifiers")
    ap.add_argument("--names", nargs="+", default=matched_rank.NAMES)
    args = ap.parse_args()
    sys.addaudithook(no_network)
    result = study(
        args.root, args.tables, read(args.reference), args.seal, args.names, errors=args.errors
    )
    # Keep full precision so the independent CSV calculation can reproduce every interval.
    freeze.write_new(args.out, result)
    print(result["decision"]["ranking"], result["decision"]["carry_forward"])
