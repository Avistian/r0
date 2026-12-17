"""Offline development comparison, keeping all real tables outside training."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np
import torch

from r0.modules import comparison, model

from .evaluate_arena import PANEL
from .similarity import VARIANTS, SimilarityLearner
from .similarity_screen import PINS, SEEDS, TASKS, TEST, TRAIN, summarize


def load_net(path, seed, variant, fingerprint):
    learner = SimilarityLearner(variant, seed)
    with np.load(path, allow_pickle=False) as archive:
        learner.load_state_dict(
            {k: torch.from_numpy(archive[k]) for k in archive.files}, strict=True
        )
    if model.weight_fingerprint(learner) != fingerprint:
        raise ValueError("changed similarity weights")
    return learner.eval()


def candidates(root):
    report = json.loads((root / "summary.json").read_bytes())
    if report["publication"] != json.loads(PINS.read_bytes())["native"]:
        raise ValueError("wrong Native publication")
    variants = list(VARIANTS[1:])
    shared = None
    for seed in SEEDS:
        evidence = json.loads((root / f"{seed}.json").read_bytes())
        train = set(evidence["train"])
        rows = evidence["test"]
        test = {r["identity"]: (r["task"], r["kernel"]) for r in rows}
        if (
            len(evidence["train"]) != TRAIN
            or len(train) != TRAIN
            or len(test) != TEST
            or len(rows) != TEST
            or train & test.keys()
            or (shared is not None and shared != test)
        ):
            raise ValueError("unpaired or overlapping screen")
        shared = test
        for variant in VARIANTS[1:]:
            summary = summarize(rows, variant)
            if summary != report["seeds"][str(seed)]["summary"][variant]:
                raise ValueError("changed screen results")
            if not summary["passed"] and variant in variants:
                variants.remove(variant)
    if not variants or variants != report["qualified"] or report["status"] != "PASS":
        raise ValueError("no verified two-seed qualification")
    nets = {"kernel": SimilarityLearner("kernel", 36701).eval()}
    for seed in SEEDS:
        for variant in variants:
            digest = report["seeds"][str(seed)]["weights"][variant]
            key = f"{seed}-{variant}"
            nets[key] = load_net(root / f"{key}.npz", seed, variant, digest)
    return nets


@torch.inference_mode()
def measure(episode, net):
    view = episode.predictor_view()
    p = net(view)
    if p.classes != view.classes:
        raise ValueError("class order changed")
    values = p.values.double().numpy()
    result = comparison.score(
        view.task_type,
        list(view.classes),
        list(view.query_ids),
        list(episode.query_targets),
        list(p.query_ids),
        values if view.classes else values[:, 0],
    )
    return result["brier" if view.classes else "rmse"]


def stats(rows, key):
    result = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        relative = [1 - r[key] / r["kernel"] for r in group if r["kernel"] > 0]
        result[task] = dict(
            count=len(group),
            mean_loss=fmean(r[key] for r in group),
            median_gain=median(relative) if relative else None,
            wins=sum(r[key] < r["kernel"] for r in group),
        )
    return result


def matched_stats(rows, key):
    classification = [r for r in rows if r["task"] != "regression"]
    regression = [r for r in rows if r["task"] == "regression"]
    if not classification or not regression or any(r["v2"] <= 0 for r in regression):
        raise ValueError("invalid matched reference")
    return dict(
        classification_count=len(classification),
        regression_count=len(regression),
        mean_brier=fmean(r[key] for r in classification),
        median_rmse_gain_vs_v2=median(1 - r[key] / r["v2"] for r in regression),
        wins_vs_v2=sum(r[key] < r["v2"] for r in rows),
        wins_vs_tree=sum(r[key] < r["boosted_tree"] for r in rows),
    )


def replay(nets, reference_path, tables):
    if "kernel" not in nets:
        raise ValueError("development replay requires the kernel baseline")
    raw = reference_path.read_bytes()
    reference = json.loads(raw)
    if (
        reference["arm"] != "native"
        or reference["step"] != 2500
        or reference["seed"] != 367
        or reference["training_seed"] != SEEDS[0]
        or reference["model"]["execution_profile"] != "a100-context-v2"
        or reference["descriptors_sha256"] != hashlib.sha256(PANEL.read_bytes()).hexdigest()
    ):
        raise ValueError("wrong comparison reference")
    scored = [r for r in reference["datasets"] if r["status"] == "SCORED"]
    existing = {r["did"]: r for r in scored}
    if len(scored) != len(existing):
        raise ValueError("duplicate comparison dataset")
    rows = []
    for spec in comparison.arena_panel(PANEL):
        table = comparison.arena_table(tables, spec, target=reference["target"])
        e = table.episode
        row = dict(
            did=spec.did,
            task=e.task_type,
            source_sha256=e.source_task_id,
            split_sha256=e.episode_id,
        )
        if spec.did in existing:
            ref = existing[spec.did]
            if any(row[k] != ref[k] for k in row):
                raise ValueError("changed reference split")
            row.update(v2=ref["r0"], boosted_tree=ref["boosted_tree"])
        for name, net in nets.items():
            row[name] = measure(e, net)
        rows.append(row)
        print(f"development={len(rows)}/48 did={spec.did}", flush=True)
    paired = [r for r in rows if "v2" in r]
    if len(paired) != len(existing) or len(rows) != 48:
        raise ValueError("unmatched development panel")
    summary = {
        name: dict(
            all_tables=stats(rows, name),
            matched=stats(paired, name),
        )
        for name in nets
    }
    return dict(
        status="DIAGNOSTIC_ONLY",
        launch_authorized=False,
        reference_sha256=hashlib.sha256(raw).hexdigest(),
        summary=summary,
        paired_comparison={k: matched_stats(paired, k) for k in (*nets, "v2", "boosted_tree")},
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path, help="Native v2 score-2500.json")
    parser.add_argument("--tables", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    nets = candidates(args.screen)
    report = replay(nets, args.reference, args.tables)
    report["screen_sha256"] = hashlib.sha256(
        (args.screen / "summary.json").read_bytes()
    ).hexdigest()
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
