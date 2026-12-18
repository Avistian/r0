"""Verify training and transfer on a second size, keeping all per-query data local."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from compare_reference import digest, estimate, matched, official
from context_study import read
from encoding_study import save, skill
from mixture367 import tabicl_train, tabicl_transfer
from official_reference import no_network
from panel_study import development
from paper_learning import SEEDS
from plan_mixtures import DRAWS
from scale_cpu import DOC, checked_plan, settings
from scale_learning import trajectory
from screen_readiness import paired_checks
from verify_capacity import replay

from r0.modules import model


def tag(mix, letter):
    return f"cpu-v2-{mix}-{letter}"


def identities(reports, mix):
    if set(reports) != set(SEEDS):
        raise ValueError("two paired seeds required")
    result = {}
    seen = set()
    for letter, seed in SEEDS.items():
        report = reports[letter]
        expected = read(DOC / f"mixture-plans-{letter}.json")["schedules"][mix]
        refs = report["checkpoints"]
        keys = {v["fingerprint"] for v in refs.values()}
        if (
            not report["diagnostic_only"]
            or report["seed"] != seed
            or report["spec"] != settings(mix, letter)
            or report["schedule"] != expected["schedule"]
            or set(refs) != {"0", "5000", "10000"}
            or len(keys) != 3
            or seen.intersection(keys)
        ):
            raise ValueError("inconsistent paired CPU run")
        seen.update(keys)
        result[tag(mix, letter)] = (refs["10000"]["fingerprint"], report["schedule"])
    return result


@torch.inference_mode()
def verify(root, pool, mix, letter):
    run = root.parent / tag(mix, letter)
    spec = settings(mix, letter)
    original = read(root / f"paper-v2-{mix}-{letter}-windows.json")
    plan = checked_plan(
        read(DOC / f"mixture-plans-{letter}.json"), mix, letter, read(run / "schedule.json")
    )
    return replay_local(run, pool, spec, plan, original)


@torch.inference_mode()
def replay_local(run, pool, spec, plan, original):
    """Recompute the saved metrics and match the actual task counts to an independent audit."""
    final, received, meta = tabicl_transfer.load_run(run)
    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    history = list(map(json.loads, (run / "metrics.jsonl").read_text().splitlines()))
    if (
        plan != received
        or meta["spec"] != spec
        or meta["extensions"]
        or meta["schedule_sha256"] != original["schedule_sha256"]
        or tabicl_train.training_order(plan["training"]) != original["training_order"]
        or state["history"] != history
        or history[0]["training_loss"] is not None
    ):
        raise ValueError("unexpected local checkpoint or training history")
    curve = trajectory(history, [], spec, original["training_counts"], spec["steps"])
    events = {e["step"]: e for e in history}
    first = tabicl_train.build(spec, "cpu").eval()
    middle, same, details = tabicl_transfer.load_run(run, step=5000)
    if same != plan or details["fingerprint"] != events[5000]["snapshot_fingerprint"]:
        raise ValueError("different snapshot")
    checks = {}
    for step, net in ((0, first), (5000, middle), (10000, final)):
        key = model.weight_fingerprint(net)
        result = replay(net, plan, spec, pool, events[step])
        if (
            model.weight_fingerprint(net) != key
            or result["cpu"] != events[step]["metrics"]
            or result["cpu_balanced"] != events[step]["balanced_validation"]
        ):
            raise ValueError("CPU results do not exactly reproduce training validation")
        checks[str(step)] = dict(fingerprint=key, macro=result["cpu_balanced"]["macro"])
    return dict(
        diagnostic_only=True,
        seed=spec["seed"],
        spec=spec,
        parameters=sum(v.numel() for v in final.parameters()),
        schedule=meta["schedule_sha256"],
        checkpoint_sha256=digest(run / "checkpoint.pt"),
        history_sha256=digest(run / "metrics.jsonl"),
        curve=curve,
        checkpoints=checks,
    )


def compare(root, reference, mix):
    reports = {k: read(root / f"{tag(mix, k)}-replay.json") for k in SEEDS}
    cases = identities(reports, mix)
    results = paired_checks(root, reference, 10000, cases)
    ref, raw, _ = official(root / "official" / "single", reference)
    data = reference["rows"]
    scores = {}
    differences = []
    for letter, report in reports.items():
        values = []
        for step, suffix in (("5000", "-step-5000"), ("10000", "")):
            label = tag(mix, letter) + suffix
            rows, info = matched(root, label, reference, raw)
            fingerprint = report["checkpoints"][step]["fingerprint"]
            if (
                info["weights"] != fingerprint
                or info["schedule"] != report["schedule"]
                or read(root / f"{label}-dev.json")["spec"] != report["spec"]
            ):
                raise ValueError("different evaluation checkpoint")
            scores[label] = dict(report=info["report_sha256"], **development(rows, data))
            values.append(skill(rows, "dev", data))
        differences.append(values[1] - values[0])
    return dict(
        split="development",
        scores=scores,
        gain_since_5000=estimate(ref, np.stack(differences), by_task=True),
        **results,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("replay requires assertions")
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mix", choices=DRAWS, required=True)
    parser.add_argument("--letter", choices=SEEDS)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.letter and args.pool and not args.reference:
        save(args.out, verify(args.root, args.pool, args.mix, args.letter))
    elif args.reference and not (args.letter or args.pool):
        save(args.out, compare(args.root, read(args.reference), args.mix))
    else:
        parser.error("use --letter and --pool or --reference")
