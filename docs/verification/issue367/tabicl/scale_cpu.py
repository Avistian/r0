"""Train the smaller v2 layout locally on a previously verified four-window schedule."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
from context_study import read
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, tabicl_train, training_windows
from official_reference import no_network
from paper_learning import SEEDS
from plan_mixtures import DRAWS

from r0.modules import model

DOC = Path(__file__).parent


def settings(mix, letter):
    if mix not in DRAWS or letter not in SEEDS:
        raise ValueError("use a prespecified source mix and seed")
    return dict(
        modal_reference.spec(f"v2-{mix}-{letter}"),
        profile="cpu",
        precision="fp32",
        checkpoint_above=64,
        table_batch_columns=96,
        snapshot_step=5000,
    )


def checked_plan(record, mix, letter, plan):
    spec = settings(mix, letter)
    if record["seed"] != SEEDS[letter] or record["seed"] != spec["seed"]:
        raise ValueError("different seed")
    expected = record["schedules"][mix]
    if schedules.digest(plan) != expected["schedule"]:
        raise ValueError("different schedule")
    rows = training_windows.sources(plan["training"], spec)
    if (
        not record["diagnostic_only"]
        or record["training_views"] != len(plan["training"])
        or len(rows) != len({r["source_sha256"] for r in rows})
        or len(rows) != 10000
        or Counter(r["arm"] for r in rows) != DRAWS[mix]
        or any(r["block"] not in range(86, 94) for r in rows)
        or schedules.digest(plan["balanced_validation"]) != record["balanced_validation"]
    ):
        raise ValueError("different physical sources or held-out tables")
    return plan


def train(pool, original, out, *, mix, letter, resume=False):
    spec = settings(mix, letter)
    plan = checked_plan(
        read(DOC / f"mixture-plans-{letter}.json"), mix, letter, read(original / "schedule.json")
    )
    if read(original / "audit.json")["spec"] != modal_reference.spec(f"v2-{mix}-{letter}"):
        raise ValueError("unexpected paper-size run")
    if resume != out.exists() or (resume and not (out / "checkpoint.pt").is_file()):
        raise ValueError("use a fresh directory or an existing local checkpoint with --resume")
    net = tabicl_train.build(spec, "cpu")
    parameters = sum(x.numel() for x in net.parameters())
    if parameters != 333921:
        raise ValueError("unexpected second-scale architecture")
    print(
        f"stage=local mix={mix} seed={spec['seed']} parameters={parameters} "
        f"initial={model.weight_fingerprint(net)} schedule={schedules.digest(plan)}",
        flush=True,
    )
    # A fresh run regenerates the schedule from the original synthetic pools
    # and compares it with this pinned witness before taking the first step.
    tabicl_train.run(pool, out, spec, device="cpu", resume=resume, expected_schedule=plan)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix", choices=DRAWS, required=True)
    parser.add_argument("--letter", choices=SEEDS, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(**vars(args))
