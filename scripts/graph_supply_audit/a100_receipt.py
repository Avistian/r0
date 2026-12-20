"""Verify the immutable A100 allocation and execution evidence."""

import json
import math
from collections import defaultdict
from decimal import Decimal

from graph_supply import a100, gpu_budget, modal_a100

from . import delivery, receipt
from .clocks import check


def load(root):
    phase = json.loads((root / "reservation.json").read_text())["phase"]
    info, events, bill = receipt.packet(root, phase, gpu_budget, modal_a100.PAYLOAD)
    groups = defaultdict(list)
    for event in events:
        groups[event["section"]].append(event)
    host = delivery._one(groups, "host")
    hardware = delivery._one(groups, "device")
    limit = gpu_budget.resources(phase)
    check(bill["resources"] == json.loads(json.dumps(limit)), "allocation")
    check(
        Decimal(bill["gpu_total_usd"]) <= gpu_budget.ADDITIONAL
        and Decimal(bill["prior_usd"]) + Decimal(bill["gpu_total_usd"])
        == Decimal(bill["gross_usd"]),
        "budget",
    )
    check(
        host["phase"] == phase
        and host["affinity"] == limit["cpu"][1]
        and host["threads"] == 1
        and host["pools"]
        and all(n == 1 for _, n in host["pools"]),
        "CPU",
    )
    a100.verify_device(
        hardware["count"], hardware["gpu"], hardware["bytes"], hardware["precision"] == "bf16"
    )
    check(
        host["cuda"]
        and hardware["peak"] == 312e12
        and hardware["layout"] == "v2"
        and hardware["profile"] == "paper"
        and hardware["optimizer"]
        == (
            "adamw-fused"
            if phase
            in (
                "sweep",
                "feeder",
                "gate",
                *gpu_budget.CHAINS,
                "law",
                "packed24",
                "queries",
                "candidate",
                *gpu_budget.STREAM,
                *gpu_budget.LONG,
            )
            else "muon-v2-fp32"
        ),
        "learner",
    )
    check(
        groups["warmup"]
        and all(
            w["dtype"] == "torch.bfloat16" and math.isfinite(w["loss"]) for w in groups["warmup"]
        ),
        "precision",
    )
    return dict(**info, gpu=hardware["gpu"]), groups
