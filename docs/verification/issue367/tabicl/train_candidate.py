"""Train an offline second-scale predictor with a fresh typed synthetic graph publication."""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import torch
from context_study import read
from cpu_study import replay_local
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import tabicl_train, training_windows, typed_schedule
from official_reference import no_network
from paper_learning import SEEDS
from scale_cpu import settings

from r0.modules import model

PROGRAM = "507ed2c7178b3c8c638e51d51a7affcae96a87d4f4f03c9a7917f77b54147672"


def candidate_spec(receipt, letter, *, codes=False):
    if (
        receipt["split"] != "synthetic training"
        or receipt["diagnostic_only"] is not True
        or receipt["program"].get("program") != PROGRAM
        or receipt["program"].get("version") != typed_schedule.VERSION
        or receipt["assigned_sha256"] != schedules.digest(typed_schedule.addresses())
        or receipt["validation_sha256"] != typed_schedule.MONITORS
        or receipt["accepted"]["tables"] != 10000
        or receipt["accepted"]["query_targets"] != 10240000
        or not re.fullmatch("[0-9a-f]{64}", receipt["index_sha256"])
    ):
        raise ValueError("unrecognized synthetic candidate")
    return dict(
        settings("10000", letter),
        mixture=typed_schedule.VERSION,
        graph_index=receipt["index_sha256"],
        **({"observation": typed_schedule.CODES} if codes else {}),
    )


def audit(spec, plan, receipt):
    items = plan["training"]
    base = training_windows.sources(items, spec)
    checks = Counter(r["task_type"] for r in items)
    if (
        len(base) != 10000
        or len({r["source_sha256"] for r in base}) != len(base)
        or checks != dict(binary=13336, multiclass=13332, regression=13332)
        or any(receipt["accepted"][f"{task}_views"] != n for task, n in checks.items())
        or plan["test"]
    ):
        raise ValueError("incorrect effective graph draw")
    modes = [
        "pinball_per_quantile" if r["task_type"] == "regression" else "cross_entropy" for r in items
    ]
    size = spec["batch"] * spec["interval"]
    counts = {
        str(last // spec["batch"]): dict(Counter(modes[last - size : last]))
        for last in range(size, len(items) + 1, size)
    }
    return dict(
        diagnostic_only=True,
        seed=spec["seed"],
        schedule_sha256=schedules.digest(plan),
        training_order=tabicl_train.training_order(items),
        training_counts=counts,
        coverage=receipt["accepted"],
    )


def run(pool, out, letter, *, resume=False, verify=None, plan_only=None, codes=False):
    torch.set_num_threads(1)
    receipt = read(pool / "receipt.json")
    spec = candidate_spec(receipt, letter, codes=codes)
    plan = schedules.manifest(pool, spec)
    expected = audit(spec, plan, receipt)
    if plan_only:
        save(plan_only, expected)
        return
    if verify:
        verified = replay_local(out, pool, spec, plan, expected)
        save(verify, verified)
        return
    if out.exists() != resume or (resume and not (out / "checkpoint.pt").is_file()):
        raise ValueError(
            "a fresh run needs an empty destination and resume needs a saved checkpoint"
        )
    net = tabicl_train.build(spec, "cpu")
    if sum(p.numel() for p in net.parameters()) != 333921:
        raise ValueError("different small model")
    print(
        f"stage=local seed={spec['seed']} parameters=333921 "
        f"observation={spec.get('observation', 'typed')} "
        f"initial={model.weight_fingerprint(net)} "
        f"schedule={expected['schedule_sha256']} index={spec['graph_index']}",
        flush=True,
    )
    tabicl_train.run(pool, out, spec, device="cpu", resume=resume, expected_schedule=plan)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--letter", required=True, choices=SEEDS)
    parser.add_argument(
        "--codes", action="store_true", help="restore numeric codes in training only"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", action="store_true")
    action.add_argument("--plan-only", type=Path)
    action.add_argument("--verify", type=Path)
    run(**vars(parser.parse_args()))
